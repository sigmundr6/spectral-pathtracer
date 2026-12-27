#include "backend.h"
#include "bvh.h"
#include "profile.h"
#include "shader_cache.h"
#include "film/simulation.h"
#include "export.h"
#include "pathtracer/pathtracer.h"
#include "pathtracer/bsdf.h"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace gpu {
namespace {
// Resolve the small driver/NVRTC subset at runtime so the CPU binary
// remains usable on workstations without a CUDA toolkit or driver.
class Library {
#ifdef _WIN32
    HMODULE handle;
#else
    void* handle;
#endif
public:
    explicit Library(const char* name) {
#ifdef _WIN32
        handle = LoadLibraryA(name);
#else
        handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
        if (!handle) throw std::runtime_error(std::string("Cannot load ") + name);
    }
    Library(const Library&) = delete;
    ~Library() {
#ifdef _WIN32
        FreeLibrary(handle);
#else
        dlclose(handle);
#endif
    }
    template<class... Args> int invoke(const char* name, Args... args) {
#ifdef _WIN32
        auto proc = GetProcAddress(handle, name);
#else
        auto proc = dlsym(handle, name);
#endif
        if (!proc) throw std::runtime_error(std::string("Missing CUDA entry point ") + name);
        return reinterpret_cast<int(*)(Args...)>(proc)(args...);
    }
    template<class... Args> void call(const char* name, Args... args) {
        int code = invoke(name, args...);
        if (code) throw std::runtime_error(std::string(name)+" returned "+std::to_string(code));
    }
};

std::string source(const char* file) {
    std::string path = std::string(CUDA_SOURCE_DIR) + "/" + file;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot read "+path);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

unsigned long long parseLaunchSamples() {
    const char* text = std::getenv("CS184_LAUNCH_SAMPLES");
    if (!text || !*text) return 0ull;
    for (const char* q = text; *q; ++q) {
        if (*q < '0' || *q > '9')
            throw std::runtime_error("Invalid CS184_LAUNCH_SAMPLES setting; expected integer in [1, 1000000]");
    }
    char* end = nullptr;
    unsigned long long value = std::strtoull(text, &end, 10);
    if (end == text || *end || value < 1ull || value > 1000000ull)
        throw std::runtime_error("Invalid CS184_LAUNCH_SAMPLES setting; expected integer in [1, 1000000]");
    return value;
}

float parseRoughSplit() {
    const char* text = std::getenv("CS184_ROUGH_SPLIT");
    if (!text || !*text) return 0.f;
    char* end = nullptr;
    errno = 0;
    double value = std::strtod(text, &end);
    if (end == text || *end || errno == ERANGE || !std::isfinite(value) || value < 0.05 || value > 0.5)
        throw std::runtime_error("Invalid CS184_ROUGH_SPLIT setting; expected number in [0.05, 0.5]");
    return float(value);
}

float parseOpticsSplit() {
    const char* text = std::getenv("CS184_OPTICS_SPLIT");
    if (!text || !*text) return 0.f;
    if (std::isspace(static_cast<unsigned char>(text[0])))
        throw std::runtime_error("Invalid CS184_OPTICS_SPLIT setting; expected number in [0.01, 0.5]");
    errno = 0;
    char* end = nullptr;
    double value = std::strtod(text, &end);
    if (end == text || *end || errno == ERANGE || !std::isfinite(value) || value < 0.01 || value > 0.5)
        throw std::runtime_error("Invalid CS184_OPTICS_SPLIT setting; expected number in [0.01, 0.5]");
    return float(value);
}

bool parsePolarization() {
    const char* text = std::getenv("CS184_POLARIZATION");
    if (!text || !*text || (text[0] == '0' && !text[1])) return false;
    if (text[0] == '1' && !text[1]) return true;
    throw std::runtime_error("Invalid CS184_POLARIZATION setting; expected 0 or 1");
}

bool parsePolarizer(float& cos2a, float& sin2a) {
    const char* text = std::getenv("CS184_POLARIZER");
    if (!text || !*text) return false;
    if (std::isspace(static_cast<unsigned char>(text[0])))
        throw std::runtime_error("Invalid CS184_POLARIZER setting; expected degrees in [0, 180)");
    errno = 0;
    char* end = nullptr;
    double value = std::strtod(text, &end);
    if (end == text || *end || errno == ERANGE || !std::isfinite(value) || value < 0.0 || value >= 180.0)
        throw std::runtime_error("Invalid CS184_POLARIZER setting; expected degrees in [0, 180)");
    constexpr double degToRad = 3.14159265358979323846 / 180.0;
    double twoA = 2.0 * value * degToRad;
    cos2a = float(std::cos(twoA));
    sin2a = float(std::sin(twoA));
    return true;
}

bool parseSkyPolarization(float& degree) {
    const char* text = std::getenv("CS184_SKY_POLARIZATION");
    if (!text || !*text) return false;
    if (std::isspace(static_cast<unsigned char>(text[0])))
        throw std::runtime_error("Invalid CS184_SKY_POLARIZATION setting; expected number in (0, 1]");
    errno = 0;
    char* end = nullptr;
    double value = std::strtod(text, &end);
    if (end == text || *end || errno == ERANGE || !std::isfinite(value) || value <= 0.0 || value > 1.0)
        throw std::runtime_error("Invalid CS184_SKY_POLARIZATION setting; expected number in (0, 1]");
    degree = float(value);
    return true;
}

bool parseLightPolarizer(Vec& axis) {
    const char* text = std::getenv("CS184_LIGHT_POLARIZER");
    if (!text || !*text) return false;
    if (std::isspace(static_cast<unsigned char>(text[0])))
        throw std::runtime_error("Invalid CS184_LIGHT_POLARIZER setting; expected x,y,z");
    const char* p = text;
    double v[3];
    for (int i = 0; i < 3; ++i) {
        if (i > 0) {
            if (*p != ',')
                throw std::runtime_error("Invalid CS184_LIGHT_POLARIZER setting; expected x,y,z");
            ++p;
            if (std::isspace(static_cast<unsigned char>(*p)))
                throw std::runtime_error("Invalid CS184_LIGHT_POLARIZER setting; expected x,y,z");
        }
        errno = 0;
        char* end = nullptr;
        v[i] = std::strtod(p, &end);
        if (end == p || errno == ERANGE || !std::isfinite(v[i]))
            throw std::runtime_error("Invalid CS184_LIGHT_POLARIZER setting; expected x,y,z");
        p = end;
    }
    if (*p)
        throw std::runtime_error("Invalid CS184_LIGHT_POLARIZER setting; expected x,y,z");
    double len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (!(len > 0.0) || !std::isfinite(len))
        throw std::runtime_error("Invalid CS184_LIGHT_POLARIZER setting; expected nonzero x,y,z");
    axis = {float(v[0] / len), float(v[1] / len), float(v[2] / len)};
    return true;
}

std::vector<char> compile(int arch, bool spectral, bool hasRough, bool hasSpill, bool hasCoating, bool roughSplit, bool hasOptics, bool hasScatter, bool checkRough, bool polarized, const char*& cacheStatus) {
#ifdef _WIN32
    const char* lib = "nvrtc64_120_0.dll";
#else
    const char* lib = "libnvrtc.so.12";
#endif
    if (const char* overridePath = std::getenv("CS184_NVRTC")) lib = overridePath;
    Library compiler(lib);
    std::string code = source("data.h")+"\n";
    code += source("../film/data.h")+"\n"+source("../film/lookup.h")+"\n";
    if (film::enabled()) code += source("../film/solver.cu")+"\n";
    if (film::model()=="inertial") code += source("../film/inertial.cu")+"\n";
    code += source("spill.h")+"\n";
    if (spectral) code += source("spectrum.h")+"\n";
    if (hasRough || hasOptics || polarized) code += source("rough.h")+"\n";
    code += source("trace.cu");
    if (std::getenv("CS184_CHECK_PERLIN"))
        code += R"(
extern "C" __global__ void checkFilm(gpu::Vec* points, gpu::Vec* normals, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = perlinThickness(0.f, points[i], normals[i]);
}
)";
    if (checkRough)
        code += R"(
extern "C" __global__ void checkRoughStack(gpu::Params p, int matIdx, int side, float* outR, float* outT) {
    static const float cosines[11] = {0.02f,0.1f,0.2f,0.3f,0.4f,0.5f,0.6f,0.7f,0.8f,0.9f,1.0f};
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 440) return;
    int cIdx = idx / 40;
    int band = idx % 40;
    const gpu::Material& m = p.materials[matIdx];
    Energy R, T; float nO, nI;
    roughStack(p, m, m.thickness, side == 0, cosines[cIdx], band, R, T, nO, nI);
    outR[idx] = R;
    outT[idx] = T;
}
extern "C" __global__ void checkRoughLobes(gpu::Params p, int matIdx, int side, int cIdx, float c, int band, int perThread, double* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const gpu::Material& m = p.materials[matIdx];
    bool outside = (side == 0);
    bool solid = !m.opaque && !m.freestanding;
    unsigned seed = ((unsigned(matIdx)*10007u + unsigned(side)*4099u + unsigned(cIdx)*997u + unsigned(band)*131u + 1u) * 2654435761u) ^ (unsigned(tid + 1) * 2246822519u);
    V wo = {sqrtf(fmaxf(0.f, 1.f - c*c)), 0.f, c};
    double cR=0.0, cT=0.0, cS=0.0;
    double sR=0.0, sT=0.0, sS=0.0;
    double spdfR=0.0, spdfT=0.0, svalR=0.0, svalT=0.0;
    double maxErr=0.0;
    for (int k = 0; k < perThread; ++k) {
        V wi; Energy w; float pdf; bool straight = false;
        if (roughSample(p, m, m.thickness, outside, wo, seed, band, wi, w, pdf, straight)) {
            if (straight) {
                cS += 1.0;
                sS += double(w);
            } else if (wi.z > 0.f) {
                cR += 1.0;
                sR += double(w);
                Energy evVal; float evPdf;
                roughEval(p, m, m.thickness, outside, wo, wi, band, evVal, evPdf);
                double denom = fmax(double(w), 1.e-3);
                double err = evPdf > 0.f ? fabs(double(evVal / evPdf) - double(w)) / denom : fabs(double(w)) / denom;
                if (err > maxErr) maxErr = err;
            } else if (wi.z < 0.f) {
                cT += 1.0;
                sT += double(w);
                Energy evVal; float evPdf;
                roughEval(p, m, m.thickness, outside, wo, wi, band, evVal, evPdf);
                double denom = fmax(double(w), 1.e-3);
                double err = evPdf > 0.f ? fabs(double(evVal / evPdf) - double(w)) / denom : fabs(double(w)) / denom;
                if (err > maxErr) maxErr = err;
            }
        }
        float z1 = uniform(seed), phi1 = 2.f * pi * uniform(seed), sr1 = sqrtf(fmaxf(0.f, 1.f - z1*z1));
        V wu = {sr1 * cosf(phi1), sr1 * sinf(phi1), z1};
        Energy evVal; float evPdf;
        roughEval(p, m, m.thickness, outside, wo, wu, band, evVal, evPdf);
        spdfR += double(evPdf);
        svalR += double(evVal);
        if (solid) {
            float z2 = uniform(seed), phi2 = 2.f * pi * uniform(seed), sr2 = sqrtf(fmaxf(0.f, 1.f - z2*z2));
            V wd = {sr2 * cosf(phi2), sr2 * sinf(phi2), -z2};
            roughEval(p, m, m.thickness, outside, wo, wd, band, evVal, evPdf);
            spdfT += double(evPdf);
            svalT += double(evVal);
        }
    }
    int base = tid * 11;
    out[base+0] = cR;
    out[base+1] = cT;
    out[base+2] = cS;
    out[base+3] = sR;
    out[base+4] = sT;
    out[base+5] = sS;
    out[base+6] = spdfR;
    out[base+7] = spdfT;
    out[base+8] = svalR;
    out[base+9] = svalT;
    out[base+10] = maxErr;
}
)";
    std::string target = "--gpu-architecture=compute_"+std::to_string(arch);
    std::vector<const char*> options;
    options.push_back(target.c_str());
    options.push_back("--std=c++17");
    if (spectral) options.push_back("-DSPECTRAL_FILM=1");
    if (hasRough) options.push_back("-DROUGH=1");
    if (hasSpill) options.push_back("-DSPILL=1");
    if (hasCoating) options.push_back("-DCOATING=1");
    if (roughSplit) options.push_back("-DROUGH_SPLIT=1");
    if (hasOptics) options.push_back("-DOPTICS=1");
    if (hasScatter) options.push_back("-DSCATTER=1");
    if (polarized) options.push_back("-DPOLARIZED=1");
    const int optionCount = int(options.size());
    int nvrtcMajor = 0, nvrtcMinor = 0;
    compiler.call("nvrtcVersion", &nvrtcMajor, &nvrtcMinor);
    std::string cacheKey = "nvrtc=" + std::to_string(nvrtcMajor) + "." + std::to_string(nvrtcMinor) + "\n";
    cacheKey += "options=";
    for (int i = 0; i < optionCount; ++i) {
        if (i) cacheKey += ' ';
        cacheKey += options[i];
    }
    cacheKey += "\n";
    cacheKey += code;
    const auto cacheDir = shader_cache::directory();
    if (cacheDir.empty()) {
        cacheStatus = "off";
    } else {
        auto cached = shader_cache::load(cacheDir, cacheKey);
        if (!cached.empty()) {
            cacheStatus = "hit";
            return cached;
        }
        cacheStatus = "miss";
    }
    void* program = nullptr;
    compiler.call("nvrtcCreateProgram", &program, code.c_str(), "trace.cu", 0,
                  (const char**)nullptr, (const char**)nullptr);
    struct Cleanup {
        Library& lib; void** program;
        ~Cleanup() { try { lib.invoke("nvrtcDestroyProgram",program); } catch (...) {} }
    } cleanup{compiler,&program};
    if (compiler.invoke("nvrtcCompileProgram",program,optionCount,options.data())) {
        size_t n = 0;
        compiler.call("nvrtcGetProgramLogSize",program,&n);
        std::vector<char> log(n+1);
        compiler.call("nvrtcGetProgramLog",program,log.data());
        throw std::runtime_error(log.data());
    }
    size_t bytes = 0;
    compiler.call("nvrtcGetPTXSize",program,&bytes);
    std::vector<char> ptx(bytes);
    compiler.call("nvrtcGetPTX",program,ptx.data());
    if (!cacheDir.empty()) shader_cache::store(cacheDir, cacheKey, ptx);
    return ptx;
}

struct Device {
#ifdef _WIN32
    Library driver{"nvcuda.dll"};
#else
    Library driver{"libcuda.so.1"};
#endif
    void* context = nullptr;
    // All allocations and the module belong to this private render context.
    ~Device() {
        if (context) {
            try { driver.call("cuCtxDestroy_v2",context); }
            catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); }
        }
    }
    template<class T> T* allocate(size_t n) {
        if (!n) return nullptr;
        unsigned long long address = 0;
        driver.call("cuMemAlloc_v2",&address,n*sizeof(T));
        return reinterpret_cast<T*>(address);
    }
    template<class T> T* upload(const std::vector<T>& data) {
        T* address = allocate<T>(data.size());
        if (address) driver.call("cuMemcpyHtoD_v2",reinterpret_cast<unsigned long long>(address),
                                 (const void*)data.data(),data.size()*sizeof(T));
        return address;
    }
    template<class T> void download(std::vector<T>& data, T* address) {
        driver.call("cuMemcpyDtoH_v2",(void*)data.data(),
                    reinterpret_cast<unsigned long long>(address),data.size()*sizeof(T));
    }
};
// Check the optimized device projections against the original 3D CPU noise.
void verifyFilm(Device& gpu, void* module) {
    constexpr unsigned count = 4096;
    std::vector<Vec> points(count), normals(count);
    std::vector<float> actual(count);
    std::vector<double> expected(count);
    CGL::ThinFilmBSDF film(1.33,0);
    for (unsigned i=0; i<count; ++i) {
        double y = 1.0 - 2.0*(i+0.5)/count, r = std::sqrt(1.0-y*y);
        Vec n{float(r*std::cos(2.39996323*i)),float(y),float(r*std::sin(2.39996323*i))};
        Vec v{1.7f*n.x,0.75f+n.y,0.4f*n.z-0.15f};
        points[i]=v;
        normals[i]=n;
        expected[i]=film.thickness_from_world({v.x,v.y,v.z},{n.x,n.y,n.z});
    }
    auto p=gpu.upload(points);
    auto n=gpu.upload(normals);
    auto result=gpu.allocate<float>(count);
    void* args[]={&p,&n,&result};
    void* fn=nullptr;
    gpu.driver.call("cuModuleGetFunction",&fn,module,"checkFilm");
    gpu.driver.call("cuLaunchKernel",fn,count/128,1u,1u,128u,1u,1u,0u,
                    (void*)nullptr,args,(void**)nullptr);
    gpu.download(actual,result);
    double peak=0;
    for (unsigned i=0; i<count; ++i) {
        double error=std::abs(actual[i]-expected[i])*1e9;
        if (!std::isfinite(error) || error>0.01)
            throw std::runtime_error("Perlin thickness differs from CPU");
        peak=(std::max)(peak,error);
    }
    std::printf("[CUDA] %u film checks, maximum error %.7f nm\n",count,peak);
}

void verifyRough(Device& gpu, void* module, const HostScene& scene, const Params& p, const char* path) {
    std::ofstream csv(path);
    if (!csv) throw std::runtime_error(std::string("Cannot open CS184_CHECK_ROUGH output ") + path);
    csv << "# S,material,side,cos,band,R,T\n";
    csv << "# L,material,side,cos,band,probR,probT,probS,meanR,meanT,meanS,pdfR,pdfT,valR,valT,maxErr\n";

    void* fnStack = nullptr;
    void* fnLobes = nullptr;
    gpu.driver.call("cuModuleGetFunction", &fnStack, module, "checkRoughStack");
    gpu.driver.call("cuModuleGetFunction", &fnLobes, module, "checkRoughLobes");

    static const float stackCos[11] = {0.02f,0.1f,0.2f,0.3f,0.4f,0.5f,0.6f,0.7f,0.8f,0.9f,1.0f};
    static const float lobeCos[4] = {0.1f,0.3f,0.6f,0.95f};
    static const int lobeBands[3] = {7,16,25};
    constexpr int threads = 1024;
    constexpr int perThread = 1024;
    constexpr double totalSamples = double(threads) * double(perThread); // 2^20
    constexpr double twoPi = 6.28318530717958647692;

    auto dR = gpu.allocate<float>(440);
    auto dT = gpu.allocate<float>(440);
    auto dOut = gpu.allocate<double>(size_t(threads) * 11u);
    std::vector<float> hR(440), hT(440);
    std::vector<double> hOut(size_t(threads) * 11u);

    for (size_t i = 0; i < scene.materials.size(); ++i) {
        const auto& m = scene.materials[i];
        if (m.type != Microfacet) continue;
        int matIdx = int(i);
        int sides = (!m.opaque && !m.freestanding) ? 2 : 1;
        for (int side = 0; side < sides; ++side) {
            Params ps = p;
            void* stackArgs[] = {&ps, &matIdx, &side, &dR, &dT};
            gpu.driver.call("cuLaunchKernel", fnStack, 4u, 1u, 1u, 128u, 1u, 1u, 0u,
                            (void*)nullptr, stackArgs, (void**)nullptr);
            gpu.driver.call("cuCtxSynchronize");
            gpu.download(hR, dR);
            gpu.download(hT, dT);
            for (int cIdx = 0; cIdx < 11; ++cIdx) {
                for (int band = 0; band < 40; ++band) {
                    int idx = cIdx * 40 + band;
                    char line[256];
                    std::snprintf(line, sizeof(line), "S,%d,%d,%.9g,%d,%.9g,%.9g\n",
                                  matIdx, side, stackCos[cIdx], band, hR[idx], hT[idx]);
                    csv << line;
                }
            }
            for (int cIdx = 0; cIdx < 4; ++cIdx) {
                float c = lobeCos[cIdx];
                for (int bIdx = 0; bIdx < 3; ++bIdx) {
                    int band = lobeBands[bIdx];
                    int ptCount = perThread;
                    void* lobeArgs[] = {&ps, &matIdx, &side, &cIdx, &c, &band, &ptCount, &dOut};
                    gpu.driver.call("cuLaunchKernel", fnLobes, unsigned(threads / 128), 1u, 1u, 128u, 1u, 1u, 0u,
                                    (void*)nullptr, lobeArgs, (void**)nullptr);
                    gpu.driver.call("cuCtxSynchronize");
                    gpu.download(hOut, dOut);
                    double acc[10] = {};
                    double maxErr = 0.0;
                    for (int t = 0; t < threads; ++t) {
                        int base = t * 11;
                        for (int k = 0; k < 10; ++k) acc[k] += hOut[base + k];
                        if (hOut[base + 10] > maxErr) maxErr = hOut[base + 10];
                    }
                    double probR = acc[0] / totalSamples;
                    double probT = acc[1] / totalSamples;
                    double probS = acc[2] / totalSamples;
                    double meanR = acc[3] / totalSamples;
                    double meanT = acc[4] / totalSamples;
                    double meanS = acc[5] / totalSamples;
                    double pdfR = acc[6] * (twoPi / totalSamples);
                    double pdfT = acc[7] * (twoPi / totalSamples);
                    double valR = acc[8] * (twoPi / totalSamples);
                    double valT = acc[9] * (twoPi / totalSamples);
                    char line[512];
                    std::snprintf(line, sizeof(line),
                                  "L,%d,%d,%.9g,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n",
                                  matIdx, side, c, band,
                                  probR, probT, probS,
                                  meanR, meanT, meanS,
                                  pdfR, pdfT, valR, valT, maxErr);
                    csv << line;
                }
            }
        }
    }
    csv.close();
    if (!csv) throw std::runtime_error(std::string("Error writing CS184_CHECK_ROUGH output ") + path);
    std::printf("[CUDA] wrote rough film check CSV to %s\n", path);
}

// NPY v1.0, little-endian float32, shape (height, width, channels).
std::ofstream openNpy(const char* filename, const char* label, int height, int width, int channels) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
        std::to_string(height) + ", " + std::to_string(width) + ", " + std::to_string(channels) + "), }";
    header.append((64-(11+header.size())%64)%64, ' ');
    header += '\n';
    std::ofstream file(filename, std::ios::binary);
    if (!file) throw std::runtime_error(std::string("Cannot open ")+label+" "+filename);
    file.write("\x93NUMPY\x01\x00",8);
    file.put(char(header.size() & 255));
    file.put(char(header.size() >> 8));
    file.write(header.data(), header.size());
    return file;
}

// Copy one row at a time so a large image needs no second host-side cube.
void saveBands(Device& device, const Params& p, const char* filename) {
    std::ofstream file = openNpy(filename, "spectral output", p.height, p.width, 40);
    std::vector<float> row(size_t(p.width)*40);
    for (int y=p.height-1; y>=0; --y) {
        device.download(row,p.bands+size_t(y)*row.size());
        file.write(reinterpret_cast<const char*>(row.data()),row.size()*sizeof(float));
    }
    file.close();
    if (!file) throw std::runtime_error(std::string("Error writing spectral output ")+filename);
}

// Linear RGB before display clamping or gamma, top scanline first like saveBands.
void saveHdr(const std::vector<Vec>& pixels, const Params& p, const char* filename) {
    static_assert(sizeof(Vec)==3*sizeof(float), "Vec must be tightly packed");
    std::ofstream file = openNpy(filename, "CS184_HDR_OUTPUT", p.height, p.width, 3);
    for (int y=p.height-1; y>=0; --y) {
        const Vec* row = pixels.data()+size_t(y)*size_t(p.width);
        file.write(reinterpret_cast<const char*>(row),size_t(p.width)*sizeof(Vec));
    }
    file.close();
    if (!file) throw std::runtime_error(std::string("Error writing CS184_HDR_OUTPUT ")+filename);
}
} // namespace

void render(CGL::PathTracer& pt, const std::atomic<bool>& running, bool spectral) {
    static_assert(sizeof(void*)==8, "CUDA requires a 64-bit build");
    const bool profiling = profileFlagEnabled();
    const unsigned long long fixedLaunchSamples = parseLaunchSamples();
    const float roughSplit = parseRoughSplit();
    profile().reset(profiling);
    const auto renderStart = profiling ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};
    ScopedTimer exportTimer("export");
    auto scene = export_scene(pt, spectral);
    exportTimer.stop();
    bool hasRough = false, hasSpill = false, hasCoating = false;
    bool hasOptics = !scene.picture.empty();
    bool hasScatter = scene.params.mistOffset != 0;
    for (const auto& m : scene.materials) {
        if (m.type == Microfacet) {
            hasRough = true;
            if (m.spillRadius > 0.f) hasSpill = true;
            if (m.layers > 0) hasCoating = true;
        } else if (m.type == Optic) {
            hasOptics = true;
        } else if (m.type == Haze) {
            hasScatter = true;
        }
    }
    if (!hasOptics) {
        for (const auto& prim : scene.primitives) {
            if (prim.sphere == LensCap) {
                hasOptics = true;
                break;
            }
        }
    }
    const float opticsSplit = parseOpticsSplit();
    const bool polarized = parsePolarization();
    const char* polarizerEnv = std::getenv("CS184_POLARIZER");
    const char* skyPolEnv = std::getenv("CS184_SKY_POLARIZATION");
    const char* lightPolEnv = std::getenv("CS184_LIGHT_POLARIZER");
    if (!polarized) {
        if (polarizerEnv && *polarizerEnv)
            throw std::runtime_error("CS184_POLARIZER requires CS184_POLARIZATION=1");
        if (skyPolEnv && *skyPolEnv)
            throw std::runtime_error("CS184_SKY_POLARIZATION requires CS184_POLARIZATION=1");
        if (lightPolEnv && *lightPolEnv)
            throw std::runtime_error("CS184_LIGHT_POLARIZER requires CS184_POLARIZATION=1");
    }
    if (polarized && !spectral)
        throw std::runtime_error("CS184_POLARIZATION requires CS184_RENDERER=spectral");
    const char* checkRoughPath = std::getenv("CS184_CHECK_ROUGH");
    const bool checkRough = checkRoughPath && *checkRoughPath;
    if (checkRough) {
        if (polarized)
            throw std::runtime_error("CS184_CHECK_ROUGH cannot be combined with CS184_POLARIZATION");
        if (!spectral)
            throw std::runtime_error("CS184_CHECK_ROUGH requires CS184_RENDERER=spectral");
        if (!hasRough)
            throw std::runtime_error("CS184_CHECK_ROUGH requires a scene with a rough material");
    }
    Params p = scene.params;
    p.roughSplit = roughSplit;
    p.opticsSplit = opticsSplit;
    p.polarizer = 0;
    p.polarizerCos = 0.f;
    p.polarizerSin = 0.f;
    p.skyMode = 0;
    p.skyDegree = 0.f;
    p.sheetAxis = {0.f, 0.f, 0.f};
    if (polarized) {
        float cos2a = 0.f, sin2a = 0.f;
        if (parsePolarizer(cos2a, sin2a)) {
            p.polarizer = 1;
            p.polarizerCos = cos2a;
            p.polarizerSin = sin2a;
        }
        float skyDegree = 0.f;
        Vec sheetAxis{0.f, 0.f, 0.f};
        bool hasSkyPol = parseSkyPolarization(skyDegree);
        bool hasLightPol = parseLightPolarizer(sheetAxis);
        if (hasSkyPol && hasLightPol)
            throw std::runtime_error("CS184_SKY_POLARIZATION cannot be combined with CS184_LIGHT_POLARIZER");
        if (hasSkyPol) {
            if (!p.sunOffset)
                throw std::runtime_error("CS184_SKY_POLARIZATION requires CS184_SUN");
            p.skyMode = 1;
            p.skyDegree = skyDegree;
        } else if (hasLightPol) {
            p.skyMode = 2;
            p.sheetAxis = sheetAxis;
        }
    }
    if (const char* seed = std::getenv("CS184_SEED"))
        p.seed = static_cast<unsigned>(std::stoul(seed));
    const size_t w = pt.sampleBuffer.w, h = pt.sampleBuffer.h;
    if (!w || !h || w > 2147483647u/h || scene.primitives.empty())
        throw std::runtime_error("Empty scene or unsupported frame size");
    p.width = int(w);
    p.height = int(h);
    ScopedTimer contextTimer("context");
    Device gpu;
    Library& driver = gpu.driver;
    driver.call("cuInit",0u);
    int device = 0, major = 0, minor = 0;
    driver.call("cuDeviceGet",&device,0);
    driver.call("cuDeviceComputeCapability",&major,&minor,device);
    driver.call("cuCtxCreate_v2",&gpu.context,0u,device);
    contextTimer.stop();
    ScopedTimer compileTimer("compile");
    const char* cacheStatus = "off";
    auto ptx = compile(major*10+minor,spectral,hasRough,hasSpill,hasCoating,hasRough && roughSplit>0.f,hasOptics,hasScatter,checkRough,polarized,cacheStatus);
    compileTimer.stop();
    ScopedTimer loadTimer("load");
    void *module = nullptr, *kernel = nullptr;
    driver.call("cuModuleLoadData",&module,(const void*)ptx.data());
    driver.call("cuModuleGetFunction",&kernel,module,"trace");
    loadTimer.stop();
    if (std::getenv("CS184_CHECK_PERLIN")) verifyFilm(gpu,module);
    ScopedTimer filmTimer("film");
    film::prepare(gpu,module,scene,p,running);
    filmTimer.stop();
    if (!running) return;
    ScopedTimer bvhTimer("bvh");
    auto bvh = buildBvh(scene.primitives);
    bvhTimer.stop();
    ScopedTimer uploadTimer("upload");
    p.wideNodes = gpu.upload(bvh.nodes);
    p.triangles = gpu.upload(bvh.triangles);
    p.primitives = gpu.upload(scene.primitives);
    p.materials = gpu.upload(scene.materials);
    p.lights = gpu.upload(scene.lights);
    p.env = gpu.upload(scene.env);
    p.picture = gpu.upload(scene.picture);
    p.spectra = gpu.upload(scene.spectra);
    if (checkRough) verifyRough(gpu, module, scene, p, checkRoughPath);
    const char* cube = spectral ? std::getenv("CS184_SPECTRAL_OUTPUT") : nullptr;
    if (cube && *cube) {
        p.bands = gpu.allocate<float>(w*h*40);
        driver.call("cuMemsetD32_v2",reinterpret_cast<unsigned long long>(p.bands),0u,w*h*40);
    }
    p.pixels = gpu.allocate<Vec>(w*h);
    p.counts = gpu.allocate<unsigned>(w*h);
    constexpr unsigned long long maxGroupTiles = 32768ull;
    const unsigned long long tilesX = (unsigned long long(w) + 7ull) / 8ull;
    const unsigned long long tilesY = (unsigned long long(h) + 3ull) / 4ull;
    unsigned long long totalTiles = tilesX * tilesY;
    int groups = int((totalTiles + maxGroupTiles - 1ull) / maxGroupTiles);
    const unsigned long long maxTilesPerGroup =
        (totalTiles + unsigned long long(groups) - 1ull) / unsigned long long(groups);
    PixelState* states = gpu.allocate<PixelState>(size_t(maxTilesPerGroup) * 32u);
    static_assert(sizeof(PixelState) % 4 == 0, "PixelState must be 4-byte aligned");
    std::vector<Vec> pixels(w*h);
    std::vector<unsigned> counts(w*h);
    uploadTimer.stop();
    const auto start = std::chrono::steady_clock::now();
    unsigned long long launchCount = 0;
    double longestLaunchMs = 0.0;
    double msPerSample = 0.0;
    // Converged pixels make late launches cheap, so a new group starts from
    // the slowest rate seen instead of the last one.
    double slowestMsPerSample = 0.0;
    bool haveRate = false;
    for (int g = 0; g < groups && running; ++g) {
        const unsigned long long groupTiles =
            (totalTiles - unsigned long long(g) + unsigned long long(groups) - 1ull) / unsigned long long(groups);
        const unsigned long long groupPixels = groupTiles * 32ull;
        const unsigned blocks = unsigned((groupTiles + 3ull) / 4ull);
        const size_t stateDwords = (size_t(groupPixels) * sizeof(PixelState)) / 4u;
        driver.call("cuMemsetD32_v2", reinterpret_cast<unsigned long long>(states), 0u, stateDwords);

        int samplesLeft = p.spp;
        int nextSamples = 0;
        if (fixedLaunchSamples) {
            nextSamples = int((std::min)(fixedLaunchSamples, unsigned long long(samplesLeft)));
        } else if (slowestMsPerSample > 0.0) {
            const double desired = 300.0 / slowestMsPerSample;
            nextSamples = (std::max)(1, (std::min)(samplesLeft, int(desired)));
        } else {
            const unsigned long long initial = 67108864ull / (std::max)(1ull, groupPixels);
            nextSamples = int((std::max)(1ull, (std::min)(256ull, initial)));
            nextSamples = (std::min)(nextSamples, samplesLeft);
        }

        while (samplesLeft > 0 && running) {
            int sampleBudget = (std::min)(nextSamples, samplesLeft);
            const auto launchStart = std::chrono::steady_clock::now();
            void* args[] = {&p, &states, &g, &groups, &totalTiles, &sampleBudget};
            driver.call("cuLaunchKernel", kernel, blocks, 1u, 1u,
                        128u, 1u, 1u, 0u, (void*)nullptr, args, (void**)nullptr);
            driver.call("cuCtxSynchronize");
            const double launchMs = std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now() - launchStart).count();
            ++launchCount;
            if (launchMs > longestLaunchMs) longestLaunchMs = launchMs;
            slowestMsPerSample = (std::max)(slowestMsPerSample, launchMs / double(sampleBudget));
            samplesLeft -= sampleBudget;
            if (samplesLeft <= 0) break;
            if (fixedLaunchSamples) {
                nextSamples = int((std::min)(fixedLaunchSamples, unsigned long long(samplesLeft)));
            } else {
                if (launchMs > 0.0) {
                    msPerSample = launchMs / double(sampleBudget);
                    haveRate = true;
                    const double desired = 300.0 / msPerSample;
                    const double maxGrow = double(sampleBudget) * 4.0;
                    const double clamped = (std::max)(1.0, (std::min)(desired, maxGrow));
                    nextSamples = (std::min)(samplesLeft, int(clamped));
                } else {
                    const unsigned long long grown = unsigned long long(sampleBudget) * 4ull;
                    nextSamples = int((std::min)(unsigned long long(samplesLeft), grown));
                }
                const int remainder = samplesLeft - nextSamples;
                if (remainder > 0 && remainder * 4 < nextSamples) {
                    if (!haveRate || double(samplesLeft) * msPerSample < 450.0) {
                        nextSamples = samplesLeft;
                    }
                }
            }
        }
    }
    if (!running) return;
    const auto end = std::chrono::steady_clock::now();
    const double traceMs = std::chrono::duration<double,std::milli>(end-start).count();
    if (profiling) profile().add("trace", traceMs);
    ScopedTimer readbackTimer("readback");
    gpu.download(pixels,p.pixels);
    gpu.download(counts,p.counts);
    for (size_t i=0; i<w*h; ++i) {
        const Vec c = pixels[i];
        if (!std::isfinite(c.x) || !std::isfinite(c.y) || !std::isfinite(c.z)
            || !counts[i] || counts[i] > unsigned(p.spp))
            throw std::runtime_error("Invalid CUDA pixel or sample count");
        // Out-of-gamut spectral colors can have negative linear RGB components.
        // Clamp only at the display boundary, before the fractional gamma power.
        pt.sampleBuffer.update_pixel(CGL::Vector3D((std::max)(0.f,c.x),
            (std::max)(0.f,c.y),(std::max)(0.f,c.z)),i%w,i/w);
        pt.sampleCountBuffer[i] = int(counts[i]);
    }
    if (p.bands) saveBands(gpu,p,cube);
    const char* hdr = std::getenv("CS184_HDR_OUTPUT");
    if (hdr && *hdr) saveHdr(pixels,p,hdr);
    readbackTimer.stop();
    std::fprintf(stdout,"[CUDA] %s %zu x %zu, up to %d spp, %zu primitives, %.2f ms tracing\n",
        spectral ? "spectral" : "RGB",
        w,h,p.spp,scene.primitives.size(),
        traceMs);
    if (profiling) {
        const double totalMs = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now() - renderStart).count();
        std::printf("[Launches] count=%llu longest_ms=%.3f\n", launchCount, longestLaunchMs);
        std::printf("[ShaderCache] %s\n", cacheStatus);
        profile().print(totalMs);
    }
}
} // namespace gpu
