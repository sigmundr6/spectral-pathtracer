// Swirling flow in the film of an intact spherical soap bubble.
//
// Surfactant makes the film surface nearly incompressible, so the tangential
// velocity has a streamfunction. This drops the surface acoustic waves that
// force the engine's inertial solver to microsecond steps. Per unit area,
//   (rho H + m) Du/Dt = -grad P + rho h g_t - c (u - u_air) + viscosity
//   Dh/Dt = -evaporation
// H is the mean thickness, m and c are the mass and drag of the air layers of
// thickness `layer` on both sides. u_air is a prescribed breeze, not solved.
//
// Vorticity form on a latitude-longitude grid with poles on the vertical axis:
// semi-Lagrangian advection in Cartesian coordinates, FFT along longitude and
// a tridiagonal solve along latitude. SI units, unit sphere scaled by radius.
//
//   g++ -O3 -march=native -fopenmp -o film_swirl film_swirl.cpp
//   film_swirl out=DIR/film key=value ...      (keys: struct Config)
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using std::size_t;
using Field = std::vector<double>;
using Complex = std::complex<double>;
constexpr double pi = 3.14159265358979323846;

struct Vec { double x, y, z; };
static Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec operator*(Vec a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec unit(Vec a) { return a * (1 / std::sqrt(dot(a, a))); }

struct Config {
    std::string out;
    double lat = 512, grid = 512;          // latitudes, output cells per cube edge
    double radius = .02, thickness = 480;  // m, mean nm
    double slope = .5;       // relative thickness rise from the middle to the bottom
    double noise = .15;      // relative initial patchiness
    double gravity = 9.81, viscosity = 5e-6, layer = 1.2e-3, evaporation = 1;  // nm/s
    double wind = .08;       // rms breeze speed along the film, m/s
    double dt = .002, warmup = 1, fps = 25, frames = 1, seed = 1;
    double tilt = 0;         // test: initial stratification rotated about z, rad
    double spin = 0;         // test: initial solid rotation about z, rad/s
    double inviscid = 0;     // test: no drag or viscosity
};

struct Solver {
    Config c;
    int n, m;                // latitudes and longitudes
    double sigma, drag, buoyancy, step;
    std::vector<Vec> pos, vel, old;
    Field sint, h, zeta, psi;
    struct Wave { Vec k; double phase, omega, amplitude; };
    std::vector<Wave> waves;

    size_t at(int j, int i) const { return size_t(j) * m + i; }

    explicit Solver(const Config& cfg) : c(cfg), n(int(cfg.lat)), m(2 * n) {
        if (n < 16 || (m & (m - 1))) throw std::runtime_error("lat must be a power of two");
        const double film = 1000 * c.thickness * 1e-9;
        sigma = film + 2 * 1.2 * c.layer;
        drag = c.inviscid ? 0 : 2 * 1.8e-5 / c.layer / sigma;
        buoyancy = c.gravity * film / sigma;
        step = c.dt;
        const size_t count = size_t(n) * m;
        pos.resize(count); vel.resize(count);
        h.resize(count); zeta.assign(count, 0); psi.assign(count, 0);
        for (int j = 0; j < n; ++j) sint.push_back(std::sin(pi * (j + .5) / n));

        std::mt19937 rng(unsigned(c.seed));
        std::normal_distribution<double> normal;
        std::uniform_real_distribution<double> uniform(0, 2 * pi);
        auto direction = [&] { return unit({normal(rng), normal(rng), normal(rng)}); };
        std::vector<Wave> patches;
        for (int k = 0; k < 40; ++k) {
            const double q = 3 * std::pow(5., k / 39.);
            patches.push_back({direction() * q, uniform(rng), 0, std::pow(q, -.8)});
        }
        for (int k = 0; k < 10; ++k) {
            const double q = 2 + 3.5 * k / 9;
            waves.push_back({direction() * q, uniform(rng), 1.5 * normal(rng), 1 / (q * q)});
        }
        double sum = 0, mean = 0, area = 0;
        const Vec down{std::sin(c.tilt), -std::cos(c.tilt), 0};
        Field patch(count);
        for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) {
            const double phi = 2 * pi * i / m, y = std::cos(pi * (j + .5) / n);
            const Vec p = pos[at(j, i)] = {sint[j] * std::cos(phi), y, sint[j] * std::sin(phi)};
            for (const auto& w : patches) patch[at(j, i)] += w.amplitude * std::cos(dot(w.k, p) + w.phase);
            sum += sint[j] * patch[at(j, i)] * patch[at(j, i)];
            mean += sint[j] * patch[at(j, i)];
            area += sint[j];
            zeta[at(j, i)] = 2 * c.spin * p.z;
        }
        mean /= area;
        const double scale = c.noise / std::sqrt(sum / area - mean * mean);
        for (size_t k = 0; k < count; ++k)
            h[k] = std::max(.1, 1 + c.slope * dot(down, pos[k]) + scale * (patch[k] - mean));
        // Scale the breeze to the requested rms speed.
        const Field air = breeze(0);
        solve(air, psi, 0);
        velocity();
        double speed = 0;
        for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i)
            speed += sint[j] * dot(vel[at(j, i)], vel[at(j, i)]);
        for (auto& w : waves) w.amplitude *= c.wind / std::sqrt(speed / area);
        solve(zeta, psi, 0);
        velocity();
        old = vel;
    }

    // Surface Laplacian of a sum of plane waves, i.e. the vorticity of the breeze.
    Field breeze(double time) const {
        Field out(pos.size());
        #pragma omp parallel for
        for (long long q = 0; q < (long long)pos.size(); ++q)
            for (const auto& w : waves) {
                const double s = dot(w.k, pos[q]), a = s + w.phase + w.omega * time;
                out[q] += w.amplitude / c.radius *
                    (-(dot(w.k, w.k) - s * s) * std::cos(a) + 2 * s * std::sin(a));
            }
        return out;
    }

    static void fft(Complex* a, int size, bool inverse) {
        for (int i = 1, j = 0; i < size; ++i) {
            int bit = size >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        static thread_local std::vector<Complex> root;
        if (int(root.size()) != size / 2) {
            root.resize(size / 2);
            for (int k = 0; k < size / 2; ++k) root[k] = std::polar(1., -2 * pi * k / size);
        }
        for (int len = 2; len <= size; len <<= 1)
            for (int i = 0; i < size; i += len)
                for (int k = 0; k < len / 2; ++k) {
                    const Complex w = root[size_t(k) * (size / len)], b = a[i + k + len / 2];
                    const double wi = inverse ? -w.imag() : w.imag();
                    const Complex t(w.real() * b.real() - wi * b.imag(),
                                    w.real() * b.imag() + wi * b.real());
                    a[i + k + len / 2] = a[i + k] - t;
                    a[i + k] += t;
                }
    }

    // nu = 0 solves lap(out) = in. nu > 0 solves out - nu lap(out) = in.
    // lap is the Laplacian on the unit sphere.
    void solve(const Field& in, Field& out, double nu) const {
        std::vector<Complex> f(in.begin(), in.end());
        #pragma omp parallel for
        for (int j = 0; j < n; ++j) fft(&f[at(j, 0)], m, false);
        const double d = pi / n;
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < m; ++k) {
            const double wave = std::min(k, m - k);
            std::vector<double> upper(n);
            std::vector<Complex> rhs(n);
            for (int j = 0; j < n; ++j) {
                const double lo = std::sin(j * d) / (sint[j] * d * d);
                const double hi = std::sin((j + 1) * d) / (sint[j] * d * d);
                double a = lo, b = -(lo + hi) - wave * wave / (sint[j] * sint[j]), e = hi;
                Complex r = f[at(j, k)];
                if (nu > 0) { a *= -nu; b = 1 - nu * b; e *= -nu; }
                else if (k == 0 && j == 0) { a = e = 0; b = 1; r = 0; }  // fix the constant
                const double pivot = b - (j ? a * upper[j - 1] : 0);
                upper[j] = e / pivot;
                rhs[j] = (r - (j ? a * rhs[j - 1] : Complex())) / pivot;
            }
            for (int j = n - 2; j >= 0; --j) rhs[j] -= upper[j] * rhs[j + 1];
            for (int j = 0; j < n; ++j) f[at(j, k)] = rhs[j];
        }
        #pragma omp parallel for
        for (int j = 0; j < n; ++j) {
            fft(&f[at(j, 0)], m, true);
            for (int i = 0; i < m; ++i) out[at(j, i)] = f[at(j, i)].real() / m;
        }
    }

    // Value across a pole continues on the opposite meridian.
    double get(const Field& f, int j, int i) const {
        if (j < 0) { j = -1 - j; i += n; }
        else if (j >= n) { j = 2 * n - 1 - j; i += n; }
        return f[at(j, i & (m - 1))];
    }
    Vec gradient(const Field& f, int j, int i) const {   // unit sphere, Cartesian
        const double dt = (get(f, j + 1, i) - get(f, j - 1, i)) * n / (2 * pi);
        const double dp = (get(f, j, i + 1) - get(f, j, i - 1)) * m / (4 * pi * sint[j]);
        const Vec p = pos[at(j, i)];
        const double cp = p.x / sint[j], sp = p.z / sint[j];
        return Vec{p.y * cp, -sint[j], p.y * sp} * dt + Vec{-sp, 0, cp} * dp;
    }
    static Vec cross(Vec a, Vec b) {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    }
    // psi solves lap(psi) = zeta on the unit sphere, so u = R n x grad(psi).
    void velocity() {
        #pragma omp parallel for
        for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i)
            vel[at(j, i)] = cross(pos[at(j, i)], gradient(psi, j, i)) * c.radius;
    }

    void locate(Vec p, int& j, int& i, double& v, double& u) const {
        const double theta = std::atan2(std::hypot(p.x, p.z), p.y) * n / pi - .5;
        const double phi = std::atan2(p.z, p.x) * m / (2 * pi);
        const double fj = std::floor(theta), fi = std::floor(phi);
        j = int(fj); i = int(fi); v = theta - fj; u = phi - fi;
    }
    Vec linear(const std::vector<Vec>& f, Vec p) const {
        int j, i; double v, u;
        locate(p, j, i, v, u);
        auto g = [&](int a, int b) {
            if (a < 0) { a = -1 - a; b += n; } else if (a >= n) { a = 2 * n - 1 - a; b += n; }
            return f[at(a, b & (m - 1))];
        };
        return (g(j, i) * (1 - u) + g(j, i + 1) * u) * (1 - v)
             + (g(j + 1, i) * (1 - u) + g(j + 1, i + 1) * u) * v;
    }
    // Four-point Lagrange interpolation, limited to the surrounding cell values.
    double cubic(const Field& f, Vec p) const {
        int j, i; double v, u;
        locate(p, j, i, v, u);
        auto weights = [](double t, double* w) {
            w[0] = -t * (t - 1) * (t - 2) / 6; w[1] = (t + 1) * (t - 1) * (t - 2) / 2;
            w[2] = -(t + 1) * t * (t - 2) / 2; w[3] = (t + 1) * t * (t - 1) / 6;
        };
        double a[4], b[4], sum = 0, lo = 1e300, hi = -1e300;
        weights(v, a); weights(u, b);
        for (int s = 0; s < 4; ++s) for (int t = 0; t < 4; ++t) {
            const double x = get(f, j + s - 1, i + t - 1);
            sum += a[s] * b[t] * x;
            if ((s == 1 || s == 2) && (t == 1 || t == 2)) { lo = std::min(lo, x); hi = std::max(hi, x); }
        }
        return std::min(hi, std::max(lo, sum));
    }

    double total() const {
        double s = 0;
        for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) s += sint[j] * h[at(j, i)];
        return s;
    }

    double drift = 0;
    void advance(double time) {
        const double scale = step / c.radius, before = total();
        Field hn(h.size()), zn(h.size());
        const Field air = drag > 0 ? breeze(time + step) : Field(h.size());
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) {
            const size_t q = at(j, i);
            const Vec p = pos[q];
            // Midpoint trajectory with the velocity extrapolated to half time.
            const Vec half = unit(p + (vel[q] * 1.5 + old[q] * -.5) * (-.5 * scale));
            const Vec u = linear(vel, half) * 1.5 + linear(old, half) * -.5;
            const Vec from = unit(p + u * -scale);
            hn[q] = cubic(h, from);
            zn[q] = cubic(zeta, from);
        }
        // Advection by a solenoidal flow keeps the volume. Remove the small
        // interpolation drift and record it.
        h.swap(hn);
        const double after = total();
        drift += after / before - 1;
        const double dry = c.evaporation * step / c.thickness;
        for (auto& x : h) x = std::max(.01, x * before / after - dry);
        const double decay = 1 / (1 + step * drag);
        #pragma omp parallel for
        for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) {
            const size_t q = at(j, i);
            // curl(h g_t) = -g (grad h x grad y) . n
            const double torque = -buoyancy / c.radius *
                dot(cross(gradient(h, j, i), Vec{0, 1, 0}), pos[q]);
            zn[q] = (zn[q] + step * (torque + drag * air[q])) * decay;
        }
        if (c.inviscid) zeta.swap(zn);
        else solve(zn, zeta, c.viscosity * step / (c.radius * c.radius));
        solve(zeta, psi, 0);
        old.swap(vel);
        velocity();
    }

    void report(double time) const {
        double lo = 1e9, hi = 0, s = 0, area = 0, energy = 0, fast = 0, my = 0, mx = 0;
        for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) {
            const size_t q = at(j, i);
            lo = std::min(lo, h[q]); hi = std::max(hi, h[q]);
            s += sint[j] * h[q]; area += sint[j];
            my += sint[j] * h[q] * pos[q].y; mx += sint[j] * h[q] * pos[q].x;
            const double e = dot(vel[q], vel[q]);
            energy += sint[j] * e; fast = std::max(fast, e);
        }
        std::printf("[Swirl] t=%.5f min_nm=%.2f max_nm=%.2f mean_nm=%.4f rms_mm_s=%.3f max_mm_s=%.3f "
                    "tilt=%.6f volume_drift=%.3e\n", time, lo * c.thickness, hi * c.thickness,
                    s / area * c.thickness, 1000 * std::sqrt(energy / area), 1000 * std::sqrt(fast),
                    std::atan2(mx, -my), drift);
        std::fflush(stdout);
        if (!std::isfinite(energy)) throw std::runtime_error("Film flow became unstable");
    }

    // Same cell order as film::center in src/film/lookup.h.
    void save(const std::string& file) const {
        const int g = int(c.grid);
        std::vector<float> data(size_t(6) * g * g);
        #pragma omp parallel for
        for (int q = 0; q < int(data.size()); ++q) {
            const int face = q / (g * g);
            double u = double(2 * (q % g) + 1 - g) / g, v = double(2 * (q / g % g) + 1 - g) / g;
            double w = 1 / std::sqrt(1 + u * u + v * v);
            u *= w; v *= w;
            if (face & 1) w = -w;
            const Vec p = face < 2 ? Vec{w, u, v} : face < 4 ? Vec{v, w, u} : Vec{u, v, w};
            data[q] = float(cubic(h, p) * c.thickness);
        }
        std::string head = "{'descr': '<f4', 'fortran_order': False, 'shape': (6, " +
            std::to_string(g) + ", " + std::to_string(g) + "), }";
        head.append((64 - (11 + head.size()) % 64) % 64, ' ');
        head += '\n';
        std::ofstream f(file, std::ios::binary);
        f.write("\x93NUMPY\x01\x00", 8);
        f.put(char(head.size() & 255)); f.put(char(head.size() >> 8));
        f << head;
        f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
        f.close();
        if (!f) throw std::runtime_error("Cannot write " + file);
    }
};

int main(int argc, char** argv) try {
    Config c;
    std::map<std::string, double*> keys{
        {"lat", &c.lat}, {"grid", &c.grid}, {"radius", &c.radius}, {"thickness", &c.thickness},
        {"slope", &c.slope}, {"noise", &c.noise}, {"gravity", &c.gravity},
        {"viscosity", &c.viscosity}, {"layer", &c.layer}, {"evaporation", &c.evaporation},
        {"wind", &c.wind}, {"dt", &c.dt}, {"warmup", &c.warmup}, {"fps", &c.fps},
        {"frames", &c.frames}, {"seed", &c.seed}, {"tilt", &c.tilt}, {"spin", &c.spin},
        {"inviscid", &c.inviscid}};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const size_t e = a.find('=');
        const std::string key = a.substr(0, e);
        if (e != std::string::npos && key == "out") { c.out = a.substr(e + 1); continue; }
        if (e == std::string::npos || !keys.count(key)) throw std::runtime_error("Unknown option " + a);
        *keys[key] = std::stod(a.substr(e + 1));
    }
    Solver s(c);
    double time = -c.warmup;
    for (int frame = 0; frame < int(c.frames); ++frame) {
        const double target = frame / c.fps;
        const int steps = int(std::ceil((target - time) / c.dt - 1e-9));
        if (steps > 0) s.step = (target - time) / steps;
        for (int k = 0; k < steps; ++k) { s.advance(time); time += s.step; }
        time = target;
        s.report(time);
        char name[16];
        std::snprintf(name, sizeof name, "-%04d.npy", frame);
        if (!c.out.empty()) s.save(c.out + name);
    }
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
