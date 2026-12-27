#pragma once
#include "data.h"
#include "deform.h"
#include "droplets.h"
#include "rupture.h"
#include "stability.h"
#include "cuda/export.h"
#include "cuda/profile.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace film {
namespace surface {

inline bool parseBoolEnv(const char* key, bool fallback = false) {
    const char* value = std::getenv(key);
    if (!value || !*value) return fallback;
    std::string s = value;
    if (s == "0" || s == "off" || s == "false") return false;
    if (s == "1" || s == "on" || s == "true") return true;
    throw std::runtime_error(std::string("Invalid ") + key + " setting; expected 0, 1, on, off, true or false");
}

inline bool enabled() {
    return parseBoolEnv("CS184_FILM_SURFACE", false);
}

inline std::string startModeSetting() {
    const char* value = std::getenv("CS184_FILM_SURFACE_START");
    if (!value || !*value) return "settled";
    std::string s = value;
    if (s == "even" || s == "settled") return s;
    throw std::runtime_error("Invalid CS184_FILM_SURFACE_START setting; expected even or settled");
}

inline double doubleEnv(const char* key, double fallback, double low, double high) {
    const char* text = std::getenv(key);
    if (!text) return fallback;
    char* end = nullptr;
    double x = std::strtod(text, &end);
    if (end == text || *end || !std::isfinite(x) || x < low || x > high)
        throw std::runtime_error(std::string("Invalid film setting ") + key);
    return x;
}

inline float floatEnv(const char* key, float fallback, float low, float high) {
    const char* text = std::getenv(key);
    if (!text) return fallback;
    char* end = nullptr;
    float x = std::strtof(text, &end);
    if (end == text || *end || !std::isfinite(x) || x < low || x > high)
        throw std::runtime_error(std::string("Invalid film setting ") + key);
    return x;
}

inline uint64_t seedEnv() {
    const char* text = std::getenv("CS184_FILM_DROP_SEED");
    if (!text || !*text) return 1ULL;
    if (text[0] == '-' || text[0] == '+')
        throw std::runtime_error("Invalid film setting CS184_FILM_DROP_SEED; expected nonnegative integer");
    for (const char* p = text; *p; ++p) {
        if (*p < '0' || *p > '9')
            throw std::runtime_error("Invalid film setting CS184_FILM_DROP_SEED; expected nonnegative integer");
    }
    char* end = nullptr;
    unsigned long long val = std::strtoull(text, &end, 10);
    if (end == text || *end || val > droplets::kMaxSeed)
        throw std::runtime_error("Invalid film setting CS184_FILM_DROP_SEED; expected integer in [0, 2147483647]");
    return uint64_t(val);
}

struct Totals {
    double liquid = 0.0;
    double soap = 0.0;
    double area = 0.0;
    double moment = 0.0;
    double lo = std::numeric_limits<double>::infinity();
    double hi = 0.0;
};

inline Totals measureCells(const std::vector<Geo>& geo, const std::vector<Cell>& cells,
                           const char* envelopeHint = "Reduce CS184_FILM_SECONDS.") {
    Totals t;
    for (size_t i = 0; i < geo.size(); ++i) {
        const auto u = cells[i];
        if (!(u.h > 0.0 && u.h <= 2.e-6 && u.g >= 0.0 && u.g <= 2.0)) {
            throw std::runtime_error(
                std::string("Film dried out or exceeded the stability envelope. ") + envelopeHint);
        }
        const double a = double(geo[i].area);
        t.area += a;
        t.liquid += a * u.h;
        t.soap += a * u.g;
        t.moment += a * u.h * double(geo[i].y);
        t.lo = (std::min)(t.lo, u.h);
        t.hi = (std::max)(t.hi, u.h);
    }
    return t;
}

struct PosKey {
    uint32_t x, y, z;
    bool operator==(const PosKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct PosHash {
    size_t operator()(const PosKey& k) const {
        uint64_t h = uint64_t(k.x) * 0x9E3779B97F4A7C15ULL;
        h ^= uint64_t(k.y) * 0xBF58476D1CE4E5B9ULL + (h >> 27);
        h ^= uint64_t(k.z) * 0x94D049BB133111EBULL + (h >> 30);
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
        return size_t(h ^ (h >> 31));
    }
};

inline uint32_t floatBitsNormalized(float f) {
    if (f == 0.0f) f = 0.0f; // normalize -0.0f to +0.0f
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline uint64_t dirEdgeKey(int u, int v) {
    return (uint64_t(uint32_t(u)) << 32) | uint64_t(uint32_t(v));
}

struct ExtractedMesh {
    deform::Mesh mesh;
    deform::V3 midpoint{};
    double sceneHeight = 0.0;
    double bminY = 0.0;
    std::vector<bool> replaced;
    gpu::Material templateMat{};
    std::vector<std::array<int, 3>> faceAdj; // neighbor face per edge e in {0,1,2}
};

inline ExtractedMesh extractClosedMesh(const gpu::HostScene& scene) {
    ExtractedMesh out;
    out.replaced.assign(scene.primitives.size(), false);
    bool haveMat = false;

    std::unordered_map<PosKey, int, PosHash> weld;
    auto addVert = [&](const gpu::Vec& v) -> int {
        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z))
            throw std::runtime_error("CS184_FILM_SURFACE encountered non-finite thin-film vertex");
        PosKey k{floatBitsNormalized(v.x), floatBitsNormalized(v.y), floatBitsNormalized(v.z)};
        auto it = weld.find(k);
        if (it != weld.end()) return it->second;
        int idx = int(out.mesh.verts.size());
        out.mesh.verts.push_back({double(v.x), double(v.y), double(v.z)});
        weld.emplace(k, idx);
        return idx;
    };

    for (size_t pi = 0; pi < scene.primitives.size(); ++pi) {
        const auto& prim = scene.primitives[pi];
        const auto& mat = scene.materials[prim.material];
        if (mat.type != gpu::ThinFilm) continue;
        if (prim.sphere)
            throw std::runtime_error("CS184_FILM_SURFACE does not support thin-film spheres");
        if (!haveMat) {
            out.templateMat = mat;
            out.templateMat.filmCells = nullptr;
            haveMat = true;
        }
        int a = addVert(prim.a);
        int b = addVert(prim.b);
        int c = addVert(prim.c);
        if (a == b || b == c || c == a)
            throw std::runtime_error("CS184_FILM_SURFACE encountered a degenerate thin-film triangle");
        double area = deform::triAreaPts(out.mesh.verts[a], out.mesh.verts[b], out.mesh.verts[c]);
        if (!(area > 0.0) || !std::isfinite(area))
            throw std::runtime_error("CS184_FILM_SURFACE encountered a zero-area thin-film triangle");
        deform::Tri t;
        t.v[0] = a; t.v[1] = b; t.v[2] = c;
        t.h = 0.0; t.g = 1.0;
        out.mesh.tris.push_back(t);
        out.replaced[pi] = true;
    }

    if (!haveMat || out.mesh.tris.empty())
        throw std::runtime_error("CS184_FILM_SURFACE found no thin-film triangles in the scene");

    const size_t nf = out.mesh.tris.size();
    std::unordered_map<uint64_t, int> dirEdge;
    dirEdge.reserve(nf * 3);
    for (int fi = 0; fi < int(nf); ++fi) {
        const auto& t = out.mesh.tris[fi];
        for (int e = 0; e < 3; ++e) {
            uint64_t k = dirEdgeKey(t.v[e], t.v[(e + 1) % 3]);
            if (!dirEdge.emplace(k, fi).second) {
                throw std::runtime_error(
                    "CS184_FILM_SURFACE requires a closed consistently oriented 2-manifold mesh (duplicate directed edge)");
            }
        }
    }

    out.faceAdj.assign(nf, {{-1, -1, -1}});
    for (int fi = 0; fi < int(nf); ++fi) {
        const auto& t = out.mesh.tris[fi];
        for (int e = 0; e < 3; ++e) {
            uint64_t rk = dirEdgeKey(t.v[(e + 1) % 3], t.v[e]);
            auto it = dirEdge.find(rk);
            if (it == dirEdge.end()) {
                throw std::runtime_error(
                    "CS184_FILM_SURFACE requires a closed 2-manifold mesh (open boundary edge found)");
            }
            out.faceAdj[fi][e] = it->second;
        }
    }

    // Check single connected component via BFS over face adjacency.
    std::vector<uint8_t> seen(nf, 0);
    std::queue<int> q;
    seen[0] = 1;
    q.push(0);
    size_t visited = 1;
    while (!q.empty()) {
        int f = q.front();
        q.pop();
        for (int e = 0; e < 3; ++e) {
            int nb = out.faceAdj[f][e];
            if (!seen[nb]) {
                seen[nb] = 1;
                ++visited;
                q.push(nb);
            }
        }
    }
    if (visited != nf) {
        throw std::runtime_error(
            "CS184_FILM_SURFACE requires a single connected component (found multiple components)");
    }

    // Compute scene bounding box and shift vertices relative to midpoint.
    deform::V3 bmin = out.mesh.verts[0];
    deform::V3 bmax = out.mesh.verts[0];
    for (const auto& v : out.mesh.verts) {
        bmin.x = (std::min)(bmin.x, v.x);
        bmin.y = (std::min)(bmin.y, v.y);
        bmin.z = (std::min)(bmin.z, v.z);
        bmax.x = (std::max)(bmax.x, v.x);
        bmax.y = (std::max)(bmax.y, v.y);
        bmax.z = (std::max)(bmax.z, v.z);
    }
    out.midpoint = (bmin + bmax) * 0.5;
    out.sceneHeight = bmax.y - bmin.y;
    out.bminY = bmin.y;
    if (!(out.sceneHeight > 0.0) || !std::isfinite(out.sceneHeight))
        throw std::runtime_error("CS184_FILM_SURFACE mesh has zero vertical extent");

    for (auto& v : out.mesh.verts) {
        v = v - out.midpoint;
    }

    double vol = deform::signedVolume(out.mesh);
    if (!std::isfinite(vol) || vol == 0.0)
        throw std::runtime_error("CS184_FILM_SURFACE mesh has zero or invalid enclosed volume");
    if (vol < 0.0) {
        for (auto& t : out.mesh.tris) std::swap(t.v[1], t.v[2]);
        for (auto& adj : out.faceAdj) std::swap(adj[0], adj[2]);
        vol = -vol;
    }
    out.mesh.targetVolume = vol;

    double sumEdge = 0.0;
    size_t edgeCount = 0;
    for (int fi = 0; fi < int(nf); ++fi) {
        const auto& t = out.mesh.tris[fi];
        for (int e = 0; e < 3; ++e) {
            int nb = out.faceAdj[fi][e];
            if (fi < nb) {
                sumEdge += deform::norm(out.mesh.verts[t.v[(e + 1) % 3]] - out.mesh.verts[t.v[e]]);
                ++edgeCount;
            }
        }
    }
    out.mesh.targetEdge = edgeCount > 0 ? sumEdge / double(edgeCount) : 0.01;
    out.mesh.vel.assign(out.mesh.verts.size(), deform::V3{});
    return out;
}

inline std::vector<Geo> buildGeo(const deform::Mesh& mesh,
                                 const std::vector<std::array<int, 3>>& faceAdj,
                                 std::vector<deform::V3>& outCentroids,
                                 std::vector<double>& outAreas,
                                 int& outCappedEdges) {
    const int nf = int(mesh.tris.size());
    std::vector<Geo> geo(nf);
    outCentroids.resize(nf);
    outAreas.resize(nf);

    for (int i = 0; i < nf; ++i) {
        const auto& t = mesh.tris[i];
        const deform::V3& p0 = mesh.verts[t.v[0]];
        const deform::V3& p1 = mesh.verts[t.v[1]];
        const deform::V3& p2 = mesh.verts[t.v[2]];
        outCentroids[i] = (p0 + p1 + p2) / 3.0;
        outAreas[i] = deform::triAreaPts(p0, p1, p2);
        float aF = float(outAreas[i]);
        if (!(aF > 0.f) || !std::isfinite(aF))
            throw std::runtime_error("CS184_FILM_SURFACE triangle area underflowed float32");
        geo[i].y = float(outCentroids[i].y);
        geo[i].area = aF;
        for (int e = 0; e < 3; ++e) {
            geo[i].neighbor[e] = faceAdj[i][e];
            geo[i].length[e] = 0.f;
            geo[i].distance[e] = 1.f;
        }
        // Unused 4th slot: zero flux, nonzero distance to avoid division by zero.
        geo[i].neighbor[3] = i;
        geo[i].length[3] = 0.f;
        geo[i].distance[3] = 1.f;
    }

    auto findSlot = [&](int f, int nb) -> int {
        for (int e = 0; e < 3; ++e) {
            if (faceAdj[f][e] == nb) return e;
        }
        throw std::runtime_error("CS184_FILM_SURFACE reciprocal face adjacency missing");
    };

    for (int i = 0; i < nf; ++i) {
        const auto& t = mesh.tris[i];
        for (int e = 0; e < 3; ++e) {
            int j = faceAdj[i][e];
            if (i >= j) continue;
            int ej = findSlot(j, i);
            float len = float(deform::norm(mesh.verts[t.v[(e + 1) % 3]] - mesh.verts[t.v[e]]));
            float dist = float(deform::norm(outCentroids[j] - outCentroids[i]));
            if (!(len > 0.f) || !std::isfinite(len) || !(dist > 0.f) || !std::isfinite(dist))
                throw std::runtime_error("CS184_FILM_SURFACE invalid edge length or centroid distance");
            // Store bitwise-equal values on both faces so pairwise fluxes cancel exactly.
            geo[i].length[e] = geo[j].length[ej] = len;
            geo[i].distance[e] = geo[j].distance[ej] = dist;
        }
    }

    // Conductance cap: tiny triangles would force ~1e8 explicit steps.
    // Scaling each shared edge length by min(1, cap/row_i, cap/row_j) using the
    // exact same float on both sides preserves conservation and the steady state
    // (at rest every edge has zero flux regardless of its length). Only the
    // approach to rest in finely meshed regions is slower.
    std::vector<double> rows(nf, 0.0);
    for (int i = 0; i < nf; ++i) {
        double sum = 0.0;
        for (int e = 0; e < 3; ++e) {
            sum += double(geo[i].length[e]) / double(geo[i].distance[e]);
        }
        rows[i] = sum / double(geo[i].area);
    }
    std::vector<double> sortedRows = rows;
    size_t mid = size_t(nf) / 2;
    std::nth_element(sortedRows.begin(), sortedRows.begin() + mid, sortedRows.end());
    double cap = sortedRows[mid];
    if (nf % 2 == 0 && mid > 0) {
        double prev = *std::max_element(sortedRows.begin(), sortedRows.begin() + mid);
        cap = 0.5 * (prev + cap);
    }

    int capped = 0;
    for (int i = 0; i < nf; ++i) {
        for (int e = 0; e < 3; ++e) {
            int j = faceAdj[i][e];
            if (i >= j) continue;
            double scale = (std::min)({1.0, cap / rows[i], cap / rows[j]});
            if (scale < 1.0) {
                int ej = findSlot(j, i);
                float newLen = float(double(geo[i].length[e]) * scale);
                geo[i].length[e] = geo[j].length[ej] = newLen;
                ++capped;
            }
        }
    }
    outCappedEdges = capped;
    return geo;
}

inline void fnvUpdate(uint64_t& h, const void* data, size_t n) {
    const unsigned char* bytes = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= uint64_t(bytes[i]);
        h *= 1099511628211ULL;
    }
}

inline uint64_t computeStateHash(const deform::Mesh& mesh,
                                 double heightMm,
                                 const std::string& startMode,
                                 double mean,
                                 double variation,
                                 double seconds,
                                 double gravity,
                                 double viscosity,
                                 double tension,
                                 double elasticity,
                                 double diffusion,
                                 double evap) {
    uint64_t h = 14695981039346656037ULL;
    uint64_t nv = mesh.verts.size();
    uint64_t nf = mesh.tris.size();
    fnvUpdate(h, &nv, sizeof(nv));
    fnvUpdate(h, &nf, sizeof(nf));
    for (const auto& v : mesh.verts) {
        fnvUpdate(h, &v.x, sizeof(double));
        fnvUpdate(h, &v.y, sizeof(double));
        fnvUpdate(h, &v.z, sizeof(double));
    }
    for (const auto& t : mesh.tris) {
        fnvUpdate(h, t.v, sizeof(t.v));
    }
    fnvUpdate(h, &heightMm, sizeof(double));
    uint64_t sLen = startMode.size();
    fnvUpdate(h, &sLen, sizeof(sLen));
    fnvUpdate(h, startMode.data(), startMode.size());
    fnvUpdate(h, &mean, sizeof(double));
    fnvUpdate(h, &variation, sizeof(double));
    fnvUpdate(h, &seconds, sizeof(double));
    fnvUpdate(h, &gravity, sizeof(double));
    fnvUpdate(h, &viscosity, sizeof(double));
    fnvUpdate(h, &tension, sizeof(double));
    fnvUpdate(h, &elasticity, sizeof(double));
    fnvUpdate(h, &diffusion, sizeof(double));
    fnvUpdate(h, &evap, sizeof(double));
    return h;
}

struct StateHeader {
    char magic[8];
    uint32_t version;
    uint32_t faceCount;
    uint64_t hash;
    int32_t steps;
    int32_t cappedEdges;
    float dt;
    float pad;
    double meanYBefore;
    double waterError;
    double soapError;
};

inline bool tryLoadState(const std::string& path,
                         uint32_t faceCount,
                         uint64_t expectedHash,
                         StateHeader& outHdr,
                         std::vector<Cell>& outCells) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) return false;
    std::streamsize sz = in.tellg();
    std::streamsize expectedSize = std::streamsize(sizeof(StateHeader))
                                 + std::streamsize(faceCount) * std::streamsize(sizeof(Cell));
    if (sz != expectedSize) {
        throw std::runtime_error(
            "Surface film state file has unexpected size or face count; delete " + path + " to regenerate.");
    }
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(&outHdr), sizeof(StateHeader))) {
        throw std::runtime_error(
            "Failed to read surface film state header; delete " + path + " to regenerate.");
    }
    if (std::memcmp(outHdr.magic, "SFILMST1", 8) != 0 ||
        outHdr.version != 1u ||
        outHdr.faceCount != faceCount ||
        outHdr.hash != expectedHash) {
        throw std::runtime_error(
            "Surface film state file hash or format mismatch; delete " + path + " to regenerate.");
    }
    outCells.resize(faceCount);
    if (!in.read(reinterpret_cast<char*>(outCells.data()),
                 std::streamsize(faceCount) * std::streamsize(sizeof(Cell)))) {
        throw std::runtime_error(
            "Failed to read surface film state cells; delete " + path + " to regenerate.");
    }
    return true;
}

inline void saveState(const std::string& path,
                      const StateHeader& hdr,
                      const std::vector<Cell>& cells) {
    std::string tmpPath = path + ".tmp";
    {
        std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
        if (!out.is_open())
            throw std::runtime_error("Cannot open temporary state file for writing: " + tmpPath);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(StateHeader));
        out.write(reinterpret_cast<const char*>(cells.data()),
                  std::streamsize(cells.size()) * std::streamsize(sizeof(Cell)));
        out.flush();
        if (!out.good()) {
            out.close();
            std::remove(tmpPath.c_str());
            throw std::runtime_error("Failed writing temporary state file: " + tmpPath);
        }
    }
    std::remove(path.c_str());
    if (std::rename(tmpPath.c_str(), path.c_str()) != 0) {
        std::remove(tmpPath.c_str());
        throw std::runtime_error("Failed renaming temporary state file to: " + path);
    }
}

template<class Device>
void prepare(Device& device, void* module, gpu::HostScene& scene, gpu::Params& params,
             const std::atomic<bool>& running) {
    const double heightMm = doubleEnv("CS184_FILM_SURFACE_HEIGHT_MM", 45.0, 5.0, 500.0);
    const std::string startMode = startModeSetting();
    const char* stateEnv = std::getenv("CS184_FILM_SURFACE_STATE");
    const std::string statePath = (stateEnv && *stateEnv) ? std::string(stateEnv) : std::string();

    const float meanF = floatEnv("CS184_FILM_NM", 550.f, 100.f, 1000.f) * 1.e-9f;
    const double mean = double(meanF);
    const float variation = floatEnv("CS184_FILM_VARIATION", 0.35f, 0.f, 0.7f);
    const double time = doubleEnv("CS184_FILM_SECONDS", 30.0, 0.0, 600.0);
    const float gravity = floatEnv("CS184_FILM_GRAVITY", 9.81f, -20.f, 20.f);
    const float viscosity = floatEnv("CS184_FILM_VISCOSITY", 0.001f, 0.0001f, 1.f);
    const float tension = floatEnv("CS184_FILM_TENSION", 0.03f, 0.f, 0.1f);
    const float elasticity = floatEnv("CS184_FILM_ELASTICITY", 0.00007f, 0.f, 0.01f);
    const float diffusion = floatEnv("CS184_FILM_DIFFUSION", 1.e-9f, 0.f, 1.e-6f);
    const float evap = floatEnv("CS184_FILM_EVAP_NM_S", 1.f, 0.f, 100.f) * 1.e-9f;

    const bool wantRupture = parseBoolEnv("CS184_FILM_RUPTURE", false);
    const bool wantDroplets = parseBoolEnv("CS184_FILM_DROPLETS", false);
    const bool wantDropLog = parseBoolEnv("CS184_FILM_DROP_LOG", false);

    rupture::Params ruptureCfg;
    if (wantRupture) {
        ruptureCfg.enabled = true;
        ruptureCfg.multiLoop = true;
        ruptureCfg.elapsedMs = doubleEnv("CS184_FILM_RUPTURE_MS", 0.0, 0.0, 100000.0);
        ruptureCfg.seedDir = {
            doubleEnv("CS184_FILM_RUPTURE_X", 0.0, -1.e6, 1.e6),
            doubleEnv("CS184_FILM_RUPTURE_Y", 0.0, -1.e6, 1.e6),
            doubleEnv("CS184_FILM_RUPTURE_Z", 1.0, -1.e6, 1.e6)
        };
        if (deform::norm(ruptureCfg.seedDir) <= 1.e-12)
            throw std::runtime_error("CS184_FILM_RUPTURE_X/Y/Z must specify a non-zero direction vector");
    }

    droplets::Params dropletsCfg;
    if (wantDroplets) {
        dropletsCfg.enabled = true;
        dropletsCfg.logDrops = wantDropLog;
        dropletsCfg.fraction = doubleEnv("CS184_FILM_DROP_FRACTION", 0.12, 0.0, 0.5);
        dropletsCfg.seed = seedEnv();
        dropletsCfg.maxParticles = 400000;
    }

    gpu::ScopedTimer gridTimer("film.grid");
    ExtractedMesh ex = extractClosedMesh(scene);
    deform::Mesh& mesh = ex.mesh;
    const double R = (heightMm * 1.e-3) / ex.sceneHeight;
    const int nf = int(mesh.tris.size());
    const int nv = int(mesh.verts.size());

    std::vector<deform::V3> centroids;
    std::vector<double> faceAreas;
    int cappedEdges = 0;
    std::vector<Geo> geo = buildGeo(mesh, ex.faceAdj, centroids, faceAreas, cappedEdges);

    Config c{nf, float(R), 0.f, gravity, viscosity, tension, elasticity, diffusion, evap, 0.f, 0.f};

    const uint64_t stateHash = computeStateHash(
        mesh, heightMm, startMode, mean, double(variation), time,
        double(gravity), double(viscosity), double(tension),
        double(elasticity), double(diffusion), double(evap));

    std::vector<Cell> cells;
    int stepsDone = 0;
    float dtUsed = 0.f;
    double meanYBefore = 0.0;
    double waterError = 0.0;
    double soapError = 0.0;
    double solveMs = 0.0;
    const double yBase = ex.bminY - ex.midpoint.y;
    const double halfH = 0.5 * ex.sceneHeight;

    StateHeader loadedHdr{};
    bool loaded = !statePath.empty() && tryLoadState(statePath, uint32_t(nf), stateHash, loadedHdr, cells);
    Totals after;
    if (loaded) {
        stepsDone = loadedHdr.steps;
        cappedEdges = loadedHdr.cappedEdges;
        dtUsed = loadedHdr.dt;
        meanYBefore = loadedHdr.meanYBefore;
        waterError = loadedHdr.waterError;
        soapError = loadedHdr.soapError;
        after = measureCells(geo, cells, "Delete the state file and check CS184_FILM_ELASTICITY or CS184_FILM_SECONDS.");
        std::printf("[SurfaceState] loaded\n");
    } else {
        cells.resize(nf);
        double totalArea = 0.0;
        for (int i = 0; i < nf; ++i) totalArea += faceAreas[i];

        if (startMode == "even") {
            for (int i = 0; i < nf; ++i) {
                float sx = float(centroids[i].x / halfH);
                float sy = float(centroids[i].y / halfH);
                float sz = float(centroids[i].z / halfH);
                float wave = 0.55f * sinf(5.f * sx + 2.f * sy) * cosf(4.f * sz - 3.f * sy)
                           + 0.3f * cosf(7.f * sy - 4.f * sx + 2.f * sz)
                           + 0.15f * sinf(11.f * sz + 5.f * sx);
                cells[i] = {
                    mean * (1.0 + double(variation) * double(wave)),
                    1.0 + double(variation) * 0.08 * std::sin(4.0 * double(sz) + 3.0 * double(sx))
                };
            }
        } else {
            if (!(elasticity > 0.f) || gravity == 0.f) {
                throw std::runtime_error(
                    "CS184_FILM_SURFACE_START=settled requires nonzero CS184_FILM_ELASTICITY and CS184_FILM_GRAVITY");
            }
            std::vector<double> exps(nf);
            double eMax = -std::numeric_limits<double>::infinity();
            for (int i = 0; i < nf; ++i) {
                double yPhys = R * centroids[i].y;
                double e = -(1000.0 * double(gravity) * mean * yPhys) / (2.0 * double(elasticity));
                exps[i] = e;
                eMax = (std::max)(eMax, e);
            }
            std::vector<double> rawG(nf);
            double gSum = 0.0;
            for (int i = 0; i < nf; ++i) {
                rawG[i] = std::exp(exps[i] - eMax);
                gSum += faceAreas[i] * rawG[i];
            }
            double gMean = totalArea > 0.0 ? gSum / totalArea : 0.0;
            if (!(gMean > 0.0) || !std::isfinite(gMean)) {
                throw std::runtime_error(
                    "CS184_FILM_SURFACE_START=settled overflowed or vanished; increase CS184_FILM_ELASTICITY");
            }
            for (int i = 0; i < nf; ++i) {
                float sx = float(centroids[i].x / halfH);
                float sy = float(centroids[i].y / halfH);
                float sz = float(centroids[i].z / halfH);
                float wave = 0.55f * sinf(5.f * sx + 2.f * sy) * cosf(4.f * sz - 3.f * sy)
                           + 0.3f * cosf(7.f * sy - 4.f * sx + 2.f * sz)
                           + 0.15f * sinf(11.f * sz + 5.f * sx);
                double g = rawG[i] / gMean;
                double h = mean * g * (1.0 + double(variation) * double(wave));
                if (!(h > 0.0 && h <= 2.e-6 && g >= 0.0 && g <= 2.0)) {
                    throw std::runtime_error(
                        "CS184_FILM_SURFACE_START=settled left the stability envelope (0<h<=2um, 0<=g<=2); increase CS184_FILM_ELASTICITY");
                }
                cells[i] = {h, g};
            }
        }

        // Rescale h so the area-weighted mean is exactly mean.
        double hSum = 0.0;
        for (int i = 0; i < nf; ++i) hSum += faceAreas[i] * cells[i].h;
        double hMean = totalArea > 0.0 ? hSum / totalArea : 0.0;
        if (!(hMean > 0.0) || !std::isfinite(hMean))
            throw std::runtime_error("CS184_FILM_SURFACE initial film thickness mean is invalid");
        double hScale = mean / hMean;
        for (int i = 0; i < nf; ++i) cells[i].h *= hScale;

        const char* hint = (startMode == "settled")
            ? "Increase CS184_FILM_ELASTICITY or reduce CS184_FILM_SECONDS."
            : "Reduce CS184_FILM_SECONDS.";
        Totals before = measureCells(geo, cells, hint);
        meanYBefore = ((before.moment / before.liquid) - yBase) * R * 1000.0;

        double dt = stableStep(c, geo.data());
        double steps = std::ceil(time / dt);
        if (!std::isfinite(steps) || steps > 1000000.0)
            throw std::runtime_error("Film needs over a million steps. Reduce mesh size or elapsed time.");
        stepsDone = int(steps);
        dtUsed = stepsDone ? float(time / double(stepsDone)) : 0.f;
        c.dt = dtUsed;

        auto& driver = device.driver;
        void *laplace = nullptr, *step = nullptr;
        driver.call("cuModuleGetFunction", &laplace, module, "filmLaplace");
        driver.call("cuModuleGetFunction", &step, module, "filmStep");

        auto dGeo = device.upload(geo);
        auto dLap = device.template allocate<float>(nf);
        auto dIn = device.upload(cells);
        auto dOut = device.template allocate<Cell>(nf);
        void* args[] = {&c, &dGeo, &dIn, &dLap, &dOut};
        const unsigned blocks = unsigned((nf + 127) / 128);

        auto tStart = std::chrono::steady_clock::now();
        for (int j = 0; j < stepsDone; ++j) {
            if (!running) return;
            driver.call("cuLaunchKernel", laplace, blocks, 1u, 1u, 128u, 1u, 1u, 0u, (void*)nullptr, args, (void**)nullptr);
            driver.call("cuLaunchKernel", step, blocks, 1u, 1u, 128u, 1u, 1u, 0u, (void*)nullptr, args, (void**)nullptr);
            std::swap(dIn, dOut);
            if ((j + 1) % 1024 == 0) {
                device.download(cells, dIn);
                measureCells(geo, cells, hint);
            }
        }
        device.download(cells, dIn);
        after = measureCells(geo, cells, hint);
        solveMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tStart).count();

        waterError = (after.liquid - before.liquid + time * double(c.evaporation) * before.area) / before.liquid;
        soapError = after.soap / before.soap - 1.0;
        if (std::abs(waterError) > 0.001 || std::abs(soapError) > 0.001)
            throw std::runtime_error("Film conservation error exceeds 0.1 percent");

        if (!statePath.empty()) {
            StateHeader hdr{};
            std::memcpy(hdr.magic, "SFILMST1", 8);
            hdr.version = 1u;
            hdr.faceCount = uint32_t(nf);
            hdr.hash = stateHash;
            hdr.steps = stepsDone;
            hdr.cappedEdges = cappedEdges;
            hdr.dt = dtUsed;
            hdr.pad = 0.f;
            hdr.meanYBefore = meanYBefore;
            hdr.waterError = waterError;
            hdr.soapError = soapError;
            saveState(statePath, hdr, cells);
            std::printf("[SurfaceState] saved\n");
        }
    }

    const double meanYAfter = ((after.moment / after.liquid) - yBase) * R * 1000.0;
    const double areaM2 = after.area * R * R;
    std::printf("[SurfaceFilm] verts=%d faces=%d height_mm=%.4f area_m2=%.8g seconds=%.4f steps=%d dt=%.8g start=%s min_nm=%.3f max_nm=%.3f mean_nm=%.3f mean_y_before=%.6f mean_y_after=%.6f liquid_error=%.8g soap_error=%.8g capped_edges=%d ms=%.3f\n",
        nv, nf, heightMm, areaM2, time, stepsDone, double(dtUsed), startMode.c_str(),
        after.lo * 1e9, after.hi * 1e9, (after.liquid / after.area) * 1e9,
        meanYBefore, meanYAfter, waterError, soapError, cappedEdges, solveMs);

    for (int i = 0; i < nf; ++i) {
        mesh.tris[i].h = cells[i].h;
        mesh.tris[i].g = cells[i].g;
    }
    gridTimer.stop();

    params.filmResolution = 0;
    gpu::Material filmMat = ex.templateMat;
    filmMat.filmCells = nullptr;
    const int matId = int(scene.materials.size());
    scene.materials.push_back(filmMat);

    auto mapMeshPt = [&](const deform::V3& p) -> gpu::Vec {
        return {
            float(ex.midpoint.x + p.x),
            float(ex.midpoint.y + p.y),
            float(ex.midpoint.z + p.z)
        };
    };

    std::vector<gpu::Primitive> emitted;
    if (wantRupture) {
        mesh.shadeN = deform::vertexNormals(mesh);
        mesh.shadeH = deform::vertexThickness(mesh);

        ruptureCfg.radius = R;
        ruptureCfg.tension = double(c.tension);
        ruptureCfg.seedVertex = -1;

        std::vector<double> arrival;
        const std::vector<double>* arrivalPtr = nullptr;
        if (ruptureCfg.elapsedMs > 0.0) {
            int seedIdx = rupture::selectSeedVertex(mesh, ruptureCfg.seedDir);
            ruptureCfg.seedVertex = seedIdx;
            arrival = rupture::computeArrivalTimes(mesh, seedIdx, R, double(c.tension));
            arrivalPtr = &arrival;
        }

        gpu::ScopedTimer ruptureTimer("film.rupture");
        auto rr = rupture::apply(mesh, ruptureCfg, arrivalPtr);
        ruptureTimer.stop();

        droplets::Result dr;
        if (wantDroplets) {
            gpu::ScopedTimer dropletsTimer("film.droplets");
            dropletsCfg.radius = R;
            dropletsCfg.tension = double(c.tension);
            dropletsCfg.gravity = double(c.gravity);
            dr = droplets::apply(mesh, ruptureCfg, rr, dropletsCfg, 0, arrivalPtr);
            dropletsTimer.stop();
        }

        {
            gpu::ScopedTimer sceneTimer("film.scene");
            emitted.reserve(rr.film.tris.size() + rr.rim.tris.size() + dr.particles.size());
            for (const auto& t : rr.film.tris) {
                gpu::Primitive tri{};
                tri.sphere = 0;
                tri.material = matId;
                tri.a = mapMeshPt(rr.film.verts[t.v[0]]);
                tri.b = mapMeshPt(rr.film.verts[t.v[1]]);
                tri.c = mapMeshPt(rr.film.verts[t.v[2]]);
                const auto& n0 = rr.filmNormals[t.v[0]];
                const auto& n1 = rr.filmNormals[t.v[1]];
                const auto& n2 = rr.filmNormals[t.v[2]];
                tri.na = {float(n0.x), float(n0.y), float(n0.z)};
                tri.nb = {float(n1.x), float(n1.y), float(n1.z)};
                tri.nc = {float(n2.x), float(n2.y), float(n2.z)};
                tri.scale = {1.f, 1.f, 1.f};
                tri.filmHa = float(rr.filmOptH[t.v[0]]);
                tri.filmHb = float(rr.filmOptH[t.v[1]]);
                tri.filmHc = float(rr.filmOptH[t.v[2]]);
                emitted.push_back(tri);
            }
            if (!rr.rim.tris.empty() || !dr.particles.empty()) {
                gpu::Material rimMat{};
                rimMat.type = gpu::Glass;
                rimMat.reflectance = {1.f, 1.f, 1.f};
                rimMat.transmittance = {1.f, 1.f, 1.f};
                rimMat.ior = float(rupture::kRimWaterIor);
                rimMat.filmCells = nullptr;
                int rimMatId = int(scene.materials.size());
                scene.materials.push_back(rimMat);
                for (const auto& rt : rr.rim.tris) {
                    gpu::Primitive tri{};
                    tri.sphere = 0;
                    tri.material = rimMatId;
                    tri.a = mapMeshPt(rr.rim.verts[rt[0]]);
                    tri.b = mapMeshPt(rr.rim.verts[rt[1]]);
                    tri.c = mapMeshPt(rr.rim.verts[rt[2]]);
                    const auto& n0 = rr.rim.normals[rt[0]];
                    const auto& n1 = rr.rim.normals[rt[1]];
                    const auto& n2 = rr.rim.normals[rt[2]];
                    tri.na = {float(n0.x), float(n0.y), float(n0.z)};
                    tri.nb = {float(n1.x), float(n1.y), float(n1.z)};
                    tri.nc = {float(n2.x), float(n2.y), float(n2.z)};
                    tri.scale = {1.f, 1.f, 1.f};
                    tri.filmHa = tri.filmHb = tri.filmHc = 0.f;
                    emitted.push_back(tri);
                }
                for (const auto& drop : dr.particles) {
                    gpu::Primitive sp{};
                    sp.sphere = gpu::DropletSphere;
                    sp.material = rimMatId;
                    sp.a = {
                        float(ex.midpoint.x + drop.xM.x / R),
                        float(ex.midpoint.y + drop.xM.y / R),
                        float(ex.midpoint.z + drop.xM.z / R)
                    };
                    sp.scale = {1.f, 1.f, 1.f};
                    sp.radius = float(drop.radiusM / R);
                    sp.filmHa = sp.filmHb = sp.filmHc = 0.f;
                    emitted.push_back(sp);
                }
            }
        }

        const auto& rs = rr.stats;
        std::printf("[Rupture] sphere=0 radius_mm=%.4f rupture_ms=%.4f seed_idx=%d seed_x=%.6f seed_y=%.6f seed_z=%.6f boundary_verts=%d boundary_segs=%d boundary_loops=%d loops=%d max_arrival_ms=%.6f film_faces=%d rim_faces=%d removed_area_m2=%.10g perimeter_m=%.10g geodesic_m=%.10g rim_radius_m=%.10g rim_radius_mm=%.6f init_vol_m3=%.10g retained_vol_m3=%.10g rim_vol_m3=%.10g rim_tube_vol_m3=%.10g rim_mass_kg=%.10g init_soap=%.10g retained_soap=%.10g rim_soap=%.10g liquid_err=%.10g soap_err=%.10g tube_vol_err=%.10g speed_mean_ms=%.6f spatial_res_m=%.10g ms=%.3f\n",
            R * 1000.0, ruptureCfg.elapsedMs, rs.seedIdx, rs.seedPos.x, rs.seedPos.y, rs.seedPos.z,
            rs.boundaryVerts, rs.boundarySegs, rs.boundaryLoops, rs.boundaryLoops, rs.maxArrivalMs,
            rs.filmFaces, rs.rimFaces,
            rs.removedAreaM2, rs.perimeterM, rs.geodesicM, rs.rimRadiusM, rs.rimRadiusM * 1000.0,
            rs.initVolM3, rs.retainedVolM3, rs.rimVolM3, rs.rimTubeVolM3, rs.rimMassKg,
            rs.initSoap, rs.retainedSoap, rs.rimSoap,
            rs.liquidErr, rs.soapErr, rs.tubeVolErr, rs.speedMeanMs, rs.spatialResM, rs.ms);

        if (wantDroplets) {
            for (const auto& ev : dr.events) {
                std::printf("[DropEvent] sphere=0 tick=%d time_ms=%.4f perimeter_m=%.17g pre_vol_m3=%.17g rim_radius_m=%.17g growth=%.12g count=%d shed_vol_m3=%.17g shed_soap=%.17g\n",
                    ev.tick, ev.timeMs, ev.perimeterM, ev.preShedVolM3, ev.rimRadiusM,
                    ev.growth, ev.countN, ev.shedVolM3, ev.shedSoap);
            }
            const auto& ds = dr.stats;
            std::printf("[Droplets] sphere=0 time_ms=%.4f ticks=%d events=%d particles=%d last_birth_ms=%.4f fraction=%.6g seed=%llu shed_vol_m3=%.10g shed_vol_radii_m3=%.10g shed_mass_kg=%.10g shed_soap=%.10g liquid_err=%.10g soap_err=%.10g replay_ms=%.3f\n",
                ds.timeMs, ds.ticksEvaluated, ds.eventCount, ds.particleCount, ds.lastBirthMs,
                dropletsCfg.fraction, static_cast<unsigned long long>(dropletsCfg.seed),
                ds.shedVolM3, ds.shedVolFromRadiiM3, ds.shedMassKg, ds.shedSoap,
                ds.liquidErr, ds.soapErr, ds.replayMs);
            if (dropletsCfg.logDrops) {
                for (const auto& drop : dr.particles) {
                    std::printf("[Drop] sphere=0 id=%llu tick=%d site=%d birth_s=%.10g radius_m=%.10g vol_m3=%.10g soap=%.10g x0=%.12g,%.12g,%.12g v0=%.12g,%.12g,%.12g x=%.12g,%.12g,%.12g v=%.12g,%.12g,%.12g\n",
                        static_cast<unsigned long long>(drop.id), drop.tick, drop.site,
                        drop.birthS, drop.radiusM, drop.volM3, drop.soap,
                        drop.x0M.x, drop.x0M.y, drop.x0M.z,
                        drop.v0Ms.x, drop.v0Ms.y, drop.v0Ms.z,
                        drop.xM.x, drop.xM.y, drop.xM.z,
                        drop.vMs.x, drop.vMs.y, drop.vMs.z);
                }
            }
            if (std::abs(ds.liquidErr) > 1.e-6 || std::abs(ds.soapErr) > 1.e-6)
                throw std::runtime_error("Droplets liquid or surfactant conservation error exceeds tolerance");
        }
        if (ruptureCfg.elapsedMs > 0.0 && rs.boundaryLoops < 1)
            throw std::runtime_error("Rupture did not produce any closed boundary loop");
        if (std::abs(rs.liquidErr) > 1.e-6 || std::abs(rs.soapErr) > 1.e-6)
            throw std::runtime_error("Rupture liquid or surfactant conservation error exceeds tolerance");
        if (ruptureCfg.elapsedMs > 0.0 && std::abs(rs.tubeVolErr) > 1.e-6)
            throw std::runtime_error("Rupture rim tube volume error exceeds tolerance");
    } else {
        gpu::ScopedTimer sceneTimer("film.scene");
        auto vnorms = deform::vertexNormals(mesh);
        auto vh = deform::vertexThickness(mesh);
        emitted.reserve(mesh.tris.size());
        for (const auto& t : mesh.tris) {
            gpu::Primitive tri{};
            tri.sphere = 0;
            tri.material = matId;
            tri.a = mapMeshPt(mesh.verts[t.v[0]]);
            tri.b = mapMeshPt(mesh.verts[t.v[1]]);
            tri.c = mapMeshPt(mesh.verts[t.v[2]]);
            const auto& n0 = vnorms[t.v[0]];
            const auto& n1 = vnorms[t.v[1]];
            const auto& n2 = vnorms[t.v[2]];
            tri.na = {float(n0.x), float(n0.y), float(n0.z)};
            tri.nb = {float(n1.x), float(n1.y), float(n1.z)};
            tri.nc = {float(n2.x), float(n2.y), float(n2.z)};
            tri.scale = {1.f, 1.f, 1.f};
            tri.filmHa = float(vh[t.v[0]]);
            tri.filmHb = float(vh[t.v[1]]);
            tri.filmHc = float(vh[t.v[2]]);
            emitted.push_back(tri);
        }
    }

    gpu::ScopedTimer sceneTimer("film.scene");
    std::vector<gpu::Primitive> nextPrimitives;
    nextPrimitives.reserve(scene.primitives.size() + emitted.size());
    for (size_t pi = 0; pi < scene.primitives.size(); ++pi) {
        if (!ex.replaced[pi]) nextPrimitives.push_back(scene.primitives[pi]);
    }
    nextPrimitives.insert(nextPrimitives.end(), emitted.begin(), emitted.end());
    if (nextPrimitives.empty())
        throw std::runtime_error("CS184_FILM_SURFACE produced an empty scene primitive list");
    scene.primitives.swap(nextPrimitives);
    sceneTimer.stop();
    if (wantDroplets) {
        std::printf("[DropletsScene] primitives=%zu\n", scene.primitives.size());
    }
}

} // namespace surface
} // namespace film
