#pragma once
#include "cuda/data.h"
#include "lookup.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace film {
namespace deform {

constexpr double kPi = 3.14159265358979323846;
constexpr double kLiquidDensity = 1000.0; // kg/m^3
constexpr double kMaxThicknessRatio = 20.0;
constexpr double kMinTriangleQuality = 0.01;
constexpr double kRemeshPhaseInterval = 0.25; // Remesh interval in units of 1 / omegaChar

struct V3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline V3 operator/(V3 a, double s) { return {a.x / s, a.y / s, a.z / s}; }
inline double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) {
    return {a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}
inline double norm2(V3 a) { return dot(a, a); }
inline double norm(V3 a) { return std::sqrt(norm2(a)); }
inline V3 normalized(V3 a) {
    double n = norm(a);
    return n > 1e-30 ? a / n : V3{0.0, 1.0, 0.0};
}

enum Mode { ModeLobe = 0, ModePear = 1, ModePeanut = 2 };

inline Mode parseMode(const char* text) {
    if (!text || !*text) return ModeLobe;
    std::string s = text;
    if (s == "lobe" || s == "0") return ModeLobe;
    if (s == "pear" || s == "1") return ModePear;
    if (s == "peanut" || s == "2") return ModePeanut;
    throw std::runtime_error("Invalid CS184_FILM_DEFORM_MODE; expected lobe, pear or peanut");
}

inline const char* modeName(Mode m) {
    switch (m) {
        case ModePear: return "pear";
        case ModePeanut: return "peanut";
        default: return "lobe";
    }
}

struct Params {
    bool enabled = false;
    double sourceLiquid = -1, sourceSoap = -1;
    int subdiv = 3;          // 2 -> 320 faces, 3 -> 1280 faces, 4 -> 5120 faces
    double amp = 0.35;       // Large non-ellipsoidal deformation amplitude (-0.6..0.6)
    Mode mode = ModeLobe;
    double damping = 0.05;   // Linear velocity damping ratio
    int remeshIters = 3;     // Max remesh passes per episode
    int substeps = 1;        // Multiplier on deformation time-loop step count (1..16)
    double radius = 0.015;   // Physical rest radius R0 (m)
    double thickness = 550e-9;
    double tension = 0.03;   // Single-interface sigma (N/m); film has 2*sigma
    double gasDensity = 1.2; // kg/m^3
};

struct Tri {
    int v[3] = {0, 0, 0};
    double h = 0.0; // Film thickness (m) = liquid volume / area
    double g = 1.0; // Relative surfactant concentration = soap / area
};

struct Stats {
    int verts = 0;
    int faces = 0;
    int edges = 0;
    int nonManifold = 0;
    int splits = 0;
    int collapses = 0;
    int flips = 0;
    double volumeRatio = 1.0;
    double volumeError = 0.0;
    double areaRatio = 1.0;
    double sphericity = 1.0;
    double nonEllipsoid = 0.0;
    double minEdge = 0.0;
    double maxEdge = 0.0;
    double minQuality = 0.0;
    double liquidError = 0.0;
    double soapError = 0.0;
    double minNm = 0.0;
    double maxNm = 0.0;
    double meanNm = 0.0;
    double ms = 0.0;
};

struct Mesh {
    std::vector<V3> verts;
    std::vector<V3> vel; // Physical velocity (m/s)
    std::vector<Tri> tris;
    double targetVolume = (4.0 / 3.0) * kPi;
    double targetEdge = 0.25;
    std::vector<V3> shadeN;
    std::vector<double> shadeH;
    std::vector<double> seedFanH;
};

inline uint64_t edgeKey(int a, int b) {
    uint32_t lo = uint32_t(a < b ? a : b);
    uint32_t hi = uint32_t(a < b ? b : a);
    return (uint64_t(lo) << 32) | uint64_t(hi);
}

inline double triArea(const Mesh& m, const Tri& t) {
    return 0.5 * norm(cross(m.verts[t.v[1]] - m.verts[t.v[0]],
                            m.verts[t.v[2]] - m.verts[t.v[0]]));
}

inline double triAreaPts(V3 a, V3 b, V3 c) {
    return 0.5 * norm(cross(b - a, c - a));
}

inline V3 triNormalPts(V3 a, V3 b, V3 c) {
    return normalized(cross(b - a, c - a));
}

inline double triQualityPts(V3 a, V3 b, V3 c) {
    double area = triAreaPts(a, b, c);
    double denom = norm2(b - a) + norm2(c - b) + norm2(a - c);
    if (denom <= 1e-30) return 0.0;
    return (4.0 * std::sqrt(3.0) * area) / denom;
}

inline double signedVolume(const Mesh& m, V3* outCentroid = nullptr) {
    double vol = 0.0;
    V3 cent{};
    for (const auto& t : m.tris) {
        const V3& a = m.verts[t.v[0]];
        const V3& b = m.verts[t.v[1]];
        const V3& c = m.verts[t.v[2]];
        double dv = dot(a, cross(b, c)) / 6.0;
        vol += dv;
        cent = cent + (a + b + c) * (0.25 * dv);
    }
    if (outCentroid) {
        *outCentroid = std::abs(vol) > 1e-30 ? cent / vol : V3{};
    }
    return vol;
}

inline double totalArea(const Mesh& m) {
    double a = 0.0;
    for (const auto& t : m.tris) a += triArea(m, t);
    return a;
}

inline void totalMass(const Mesh& m, double& liquid, double& soap, double& area) {
    liquid = 0.0;
    soap = 0.0;
    area = 0.0;
    for (const auto& t : m.tris) {
        double a = triArea(m, t);
        area += a;
        liquid += a * t.h;
        soap += a * t.g;
    }
}

// Project to exact enclosed volume about centroid while conserving extensive
// per-face liquid (A*h) and surfactant (A*g) identically.
inline void projectVolume(Mesh& m, bool recenter = true) {
    V3 c{};
    double v = signedVolume(m, &c);
    if (!(v > 1e-18))
        throw std::runtime_error("Deformable bubble mesh inverted or collapsed");
    double s = std::cbrt(m.targetVolume / v);
    double invS2 = 1.0 / (s * s);
    for (size_t i = 0; i < m.verts.size(); ++i) {
        V3 p = (m.verts[i] - c) * s;
        m.verts[i] = recenter ? p : (c + p);
    }
    for (auto& t : m.tris) {
        t.h *= invS2;
        t.g *= invS2;
    }
}

// Non-ellipsoidal unit-sphere radial basis function normalized roughly to [-1, 1].
inline double shapeBasis(V3 u, Mode mode) {
    double y = std::max(-1.0, std::min(1.0, u.y));
    double p2 = 0.5 * (3.0 * y * y - 1.0);
    double p3 = 0.5 * (5.0 * y * y * y - 3.0 * y);
    double p4 = 0.125 * (35.0 * y * y * y * y - 30.0 * y * y + 3.0);
    if (mode == ModePear) {
        return 0.35 * p2 + 0.65 * p3;
    }
    if (mode == ModePeanut) {
        return 0.70 * p2 + 0.45 * p4;
    }
    double rxy = std::max(0.0, 1.0 - y * y);
    double az = std::atan2(u.z, u.x);
    double lobe3 = std::sin(3.0 * az) * rxy * std::sqrt(rxy);
    return 0.55 * p2 + 0.35 * p3 + 0.35 * lobe3;
}

inline Mesh buildIcosphere(int subdiv) {
    Mesh m;
    const double phi = 0.5 * (1.0 + std::sqrt(5.0));
    const double raw[12][3] = {
        {-1,  phi, 0}, { 1,  phi, 0}, {-1, -phi, 0}, { 1, -phi, 0},
        { 0, -1,  phi}, { 0,  1,  phi}, { 0, -1, -phi}, { 0,  1, -phi},
        { phi, 0, -1}, { phi, 0,  1}, {-phi, 0, -1}, {-phi, 0,  1}
    };
    m.verts.reserve(12);
    for (int i = 0; i < 12; ++i) {
        m.verts.push_back(normalized({raw[i][0], raw[i][1], raw[i][2]}));
    }
    const int faces[20][3] = {
        {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11},
        {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
        {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9},
        {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}
    };
    m.tris.reserve(20);
    for (int i = 0; i < 20; ++i) {
        Tri t;
        t.v[0] = faces[i][0];
        t.v[1] = faces[i][1];
        t.v[2] = faces[i][2];
        V3 a = m.verts[t.v[0]], b = m.verts[t.v[1]], c = m.verts[t.v[2]];
        if (dot(cross(b - a, c - a), a + b + c) < 0.0) std::swap(t.v[1], t.v[2]);
        m.tris.push_back(t);
    }
    for (int s = 0; s < subdiv; ++s) {
        std::unordered_map<uint64_t, int> midCache;
        auto getMid = [&](int a, int b) -> int {
            uint64_t k = edgeKey(a, b);
            auto it = midCache.find(k);
            if (it != midCache.end()) return it->second;
            int idx = int(m.verts.size());
            m.verts.push_back(normalized(m.verts[a] + m.verts[b]));
            midCache.emplace(k, idx);
            return idx;
        };
        std::vector<Tri> next;
        next.reserve(m.tris.size() * 4);
        for (const auto& t : m.tris) {
            int a = t.v[0], b = t.v[1], c = t.v[2];
            int ab = getMid(a, b);
            int bc = getMid(b, c);
            int ca = getMid(c, a);
            next.push_back({{a, ab, ca}, 0.0, 1.0});
            next.push_back({{ab, b, bc}, 0.0, 1.0});
            next.push_back({{ca, bc, c}, 0.0, 1.0});
            next.push_back({{ab, bc, ca}, 0.0, 1.0});
        }
        m.tris.swap(next);
    }
    // Exact unit-sphere target volume and mean edge length baseline.
    m.targetVolume = (4.0 / 3.0) * kPi;
    double sumEdge = 0.0;
    int edgeCount = 0;
    for (const auto& t : m.tris) {
        for (int e = 0; e < 3; ++e) {
            int a = t.v[e], b = t.v[(e + 1) % 3];
            if (a < b) {
                sumEdge += norm(m.verts[b] - m.verts[a]);
                ++edgeCount;
            }
        }
    }
    m.targetEdge = edgeCount > 0 ? sumEdge / edgeCount : 0.25;
    m.vel.assign(m.verts.size(), V3{});
    projectVolume(m, true);
    return m;
}

// Compute smooth area-weighted vertex normals.
inline std::vector<V3> vertexNormals(const Mesh& m) {
    std::vector<V3> n(m.verts.size(), V3{});
    for (const auto& t : m.tris) {
        V3 a = m.verts[t.v[0]], b = m.verts[t.v[1]], c = m.verts[t.v[2]];
        V3 fn = cross(b - a, c - a); // Magnitude = 2 * area
        n[t.v[0]] = n[t.v[0]] + fn;
        n[t.v[1]] = n[t.v[1]] + fn;
        n[t.v[2]] = n[t.v[2]] + fn;
    }
    for (auto& v : n) v = normalized(v);
    return n;
}

// Compute area-weighted vertex film thickness for smooth optical rendering.
inline std::vector<double> vertexThickness(const Mesh& m) {
    std::vector<double> sumH(m.verts.size(), 0.0);
    std::vector<double> sumA(m.verts.size(), 0.0);
    for (const auto& t : m.tris) {
        double a = triArea(m, t);
        for (int k = 0; k < 3; ++k) {
            sumH[t.v[k]] += a * t.h;
            sumA[t.v[k]] += a;
        }
    }
    std::vector<double> out(m.verts.size(), 0.0);
    for (size_t i = 0; i < m.verts.size(); ++i) {
        out[i] = sumA[i] > 1e-30 ? sumH[i] / sumA[i] : 0.0;
    }
    return out;
}

// Exact deterministic 3x3 symmetric Jacobi eigensolver.
inline void jacobi3x3(double A[3][3], double V[3][3], double d[3]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            V[i][j] = (i == j) ? 1.0 : 0.0;
    for (int iter = 0; iter < 50; ++iter) {
        int p = 0, q = 1;
        double mx = std::abs(A[0][1]);
        if (std::abs(A[0][2]) > mx) { mx = std::abs(A[0][2]); p = 0; q = 2; }
        if (std::abs(A[1][2]) > mx) { mx = std::abs(A[1][2]); p = 1; q = 2; }
        if (mx < 1e-15) break;
        double diff = A[q][q] - A[p][p];
        double t;
        if (std::abs(diff) < 1e-30) {
            t = 1.0;
        } else {
            double phi = diff / (2.0 * A[p][q]);
            t = 1.0 / (std::abs(phi) + std::sqrt(phi * phi + 1.0));
            if (phi < 0.0) t = -t;
        }
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        A[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        A[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        A[p][q] = A[q][p] = 0.0;
        for (int r = 0; r < 3; ++r) {
            if (r == p || r == q) continue;
            double arp = A[r][p], arq = A[r][q];
            A[r][p] = A[p][r] = c * arp - s * arq;
            A[r][q] = A[q][r] = s * arp + c * arq;
        }
        for (int r = 0; r < 3; ++r) {
            double vrp = V[r][p], vrq = V[r][q];
            V[r][p] = c * vrp - s * vrq;
            V[r][q] = s * vrp + c * vrq;
        }
    }
    d[0] = A[0][0]; d[1] = A[1][1]; d[2] = A[2][2];
}

// Area-weighted RMS deviation from the best-fit principal-axis ellipsoid.
// Returns ~0 for a sphere or exact ellipsoid; grows for pear/peanut/lobe shapes.
inline double nonEllipsoidResidual(const Mesh& m) {
    double M[3][3] = {};
    double totalA = 0.0;
    for (const auto& t : m.tris) {
        double a = triArea(m, t);
        V3 c = (m.verts[t.v[0]] + m.verts[t.v[1]] + m.verts[t.v[2]]) / 3.0;
        double v[3] = {c.x, c.y, c.z};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                M[i][j] += a * v[i] * v[j];
        totalA += a;
    }
    if (totalA <= 1e-30) return 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            M[i][j] /= totalA;
    double eigVec[3][3], eigVal[3];
    jacobi3x3(M, eigVec, eigVal);
    double ax[3];
    for (int k = 0; k < 3; ++k) ax[k] = std::sqrt(std::max(1e-12, 3.0 * eigVal[k]));
    double sumSq = 0.0;
    for (const auto& t : m.tris) {
        double a = triArea(m, t);
        V3 p = (m.verts[t.v[0]] + m.verts[t.v[1]] + m.verts[t.v[2]]) / 3.0;
        double u[3] = {
            p.x * eigVec[0][0] + p.y * eigVec[1][0] + p.z * eigVec[2][0],
            p.x * eigVec[0][1] + p.y * eigVec[1][1] + p.z * eigVec[2][1],
            p.x * eigVec[0][2] + p.y * eigVec[1][2] + p.z * eigVec[2][2]
        };
        double q = (u[0] / ax[0]) * (u[0] / ax[0])
                 + (u[1] / ax[1]) * (u[1] / ax[1])
                 + (u[2] / ax[2]) * (u[2] / ax[2]);
        double res = (q > 1e-12) ? (1.0 - 1.0 / std::sqrt(q)) : 1.0;
        sumSq += a * res * res;
    }
    return std::sqrt(sumSq / totalA);
}

inline int countNonManifoldEdges(const Mesh& m, int* outEdges = nullptr) {
    std::unordered_map<uint64_t, int> counts;
    counts.reserve(m.tris.size() * 2);
    for (const auto& t : m.tris) {
        for (int e = 0; e < 3; ++e) {
            counts[edgeKey(t.v[e], t.v[(e + 1) % 3])] += 1;
        }
    }
    int bad = 0;
    for (const auto& kv : counts) {
        if (kv.second != 2) ++bad;
    }
    if (outEdges) *outEdges = int(counts.size());
    return bad;
}

inline void compactMesh(Mesh& m) {
    std::vector<int> remap(m.verts.size(), -1);
    std::vector<V3> newVerts;
    std::vector<V3> newVel;
    newVerts.reserve(m.verts.size());
    newVel.reserve(m.verts.size());
    for (auto& t : m.tris) {
        for (int k = 0; k < 3; ++k) {
            int old = t.v[k];
            if (remap[old] < 0) {
                remap[old] = int(newVerts.size());
                newVerts.push_back(m.verts[old]);
                newVel.push_back(old < int(m.vel.size()) ? m.vel[old] : V3{});
            }
            t.v[k] = remap[old];
        }
    }
    m.verts.swap(newVerts);
    m.vel.swap(newVel);
}

struct EdgeInc {
    int f0 = -1, f1 = -1;
    int opp0 = -1, opp1 = -1;
    int a = -1, b = -1; // Directed edge of f0: a -> b
    int count = 0;
};

inline std::unordered_map<uint64_t, EdgeInc> buildEdgeMap(const Mesh& m) {
    std::unordered_map<uint64_t, EdgeInc> em;
    em.reserve(m.tris.size() * 2);
    for (int fi = 0; fi < int(m.tris.size()); ++fi) {
        const auto& t = m.tris[fi];
        for (int e = 0; e < 3; ++e) {
            int a = t.v[e], b = t.v[(e + 1) % 3], c = t.v[(e + 2) % 3];
            uint64_t k = edgeKey(a, b);
            auto& inc = em[k];
            if (inc.count == 0) {
                inc.f0 = fi;
                inc.opp0 = c;
                inc.a = a;
                inc.b = b;
            } else if (inc.count == 1) {
                inc.f1 = fi;
                inc.opp1 = c;
            }
            ++inc.count;
        }
    }
    return em;
}

// Compute 2D intersection of segments (a,b) and (c,d) in tangent basis (u,v).
inline bool intersectSegments2D(V3 a, V3 b, V3 c, V3 d, V3 u, V3 v,
                                double& s, double& t, V3& pOut) {
    auto p2 = [&](V3 p) -> std::pair<double, double> {
        return {dot(p - a, u), dot(p - a, v)};
    };
    auto B = p2(b), C = p2(c), D = p2(d);
    double r1 = B.first, r2 = B.second;
    double q1 = D.first - C.first, q2 = D.second - C.second;
    double denom = r1 * q2 - r2 * q1;
    if (std::abs(denom) < 1e-18) return false;
    s = (C.first * q2 - C.second * q1) / denom;
    t = (C.first * r2 - C.second * r1) / denom;
    pOut = a + (b - a) * s;
    return true;
}

inline double area2d(V3 a, V3 b, V3 c, V3 u, V3 v) {
    double bx = dot(b - a, u), by = dot(b - a, v);
    double cx = dot(c - a, u), cy = dot(c - a, v);
    return 0.5 * std::abs(bx * cy - by * cx);
}

// Deterministic conservative tangential smoothing using upwind edge-swept
// fluxes. Keeps uniform fields uniform without creating new extremes, and
// rescales h and g globally so total liquid and soap match pre-smoothing totals.
// Vertex velocities stay with their vertices.
inline bool smoothTangential(Mesh& m, double lambda) {
    const size_t nv = m.verts.size();
    const size_t nf = m.tris.size();
    if (nv == 0 || nf == 0) return true;

    // 1. Build vertex normals, edge map, and sorted manifold edge keys.
    auto vn = vertexNormals(m);
    auto em = buildEdgeMap(m);
    std::vector<uint64_t> keys;
    keys.reserve(em.size());
    for (const auto& kv : em) {
        if (kv.second.count == 2) keys.push_back(kv.first);
    }
    std::sort(keys.begin(), keys.end());

    // 2. Tangential displacement clamped to 0.2 * smallest incident face altitude.
    std::vector<V3> avg(nv, V3{});
    std::vector<int> deg(nv, 0);
    for (uint64_t k : keys) {
        const auto& inc = em[k];
        avg[inc.a] = avg[inc.a] + m.verts[inc.b];
        ++deg[inc.a];
        avg[inc.b] = avg[inc.b] + m.verts[inc.a];
        ++deg[inc.b];
    }
    std::vector<double> minAlt(nv, std::numeric_limits<double>::infinity());
    for (const auto& t : m.tris) {
        V3 p0 = m.verts[t.v[0]], p1 = m.verts[t.v[1]], p2 = m.verts[t.v[2]];
        double a = triAreaPts(p0, p1, p2);
        double maxE = (std::max)({norm(p1 - p0), norm(p2 - p1), norm(p0 - p2)});
        double alt = maxE > 1e-30 ? (2.0 * a / maxE) : 0.0;
        for (int k = 0; k < 3; ++k) {
            minAlt[t.v[k]] = (std::min)(minAlt[t.v[k]], alt);
        }
    }
    std::vector<V3> disp(nv, V3{});
    std::vector<V3> nextVerts = m.verts;
    for (size_t i = 0; i < nv; ++i) {
        if (deg[i] == 0) continue;
        V3 delta = (avg[i] / double(deg[i])) - m.verts[i];
        V3 d = (delta - vn[i] * dot(delta, vn[i])) * lambda;
        double maxLen = std::isfinite(minAlt[i]) ? 0.2 * minAlt[i] : 0.0;
        double dLen = norm(d);
        if (dLen > maxLen && dLen > 1e-30) {
            d = d * (maxLen / dLen);
        }
        disp[i] = d;
        nextVerts[i] = m.verts[i] + d;
    }

    // 3. Reject if any face normal turns past dot(old, new) < 0.25 or new area <= 1e-12.
    std::vector<double> oldA(nf);
    std::vector<V3> oldN(nf);
    for (size_t i = 0; i < nf; ++i) {
        const auto& t = m.tris[i];
        V3 p0 = m.verts[t.v[0]], p1 = m.verts[t.v[1]], p2 = m.verts[t.v[2]];
        oldA[i] = triAreaPts(p0, p1, p2);
        oldN[i] = triNormalPts(p0, p1, p2);
        V3 q0 = nextVerts[t.v[0]], q1 = nextVerts[t.v[1]], q2 = nextVerts[t.v[2]];
        double an = triAreaPts(q0, q1, q2);
        if (!(an > 1e-12)) return false;
        V3 nn = triNormalPts(q0, q1, q2);
        if (!(dot(oldN[i], nn) >= 0.25)) return false;
    }

    // 4. Upwind edge-swept transfer of area, liquid, and soap using old h and g.
    std::vector<double> ap = oldA;
    std::vector<double> L(nf), S(nf);
    double totalL0 = 0.0, totalS0 = 0.0;
    for (size_t i = 0; i < nf; ++i) {
        L[i] = oldA[i] * m.tris[i].h;
        S[i] = oldA[i] * m.tris[i].g;
        totalL0 += L[i];
        totalS0 += S[i];
    }
    for (uint64_t k : keys) {
        const auto& inc = em[k];
        V3 n = normalized(oldN[inc.f0] + oldN[inc.f1]);
        V3 out = cross(m.verts[inc.b] - m.verts[inc.a], n);
        double sw = dot((disp[inc.a] + disp[inc.b]) * 0.5, out);
        int donor = sw > 0.0 ? inc.f1 : inc.f0;
        ap[inc.f0] += sw;
        ap[inc.f1] -= sw;
        double dL = sw * m.tris[donor].h;
        double dS = sw * m.tris[donor].g;
        L[inc.f0] += dL;
        L[inc.f1] -= dL;
        S[inc.f0] += dS;
        S[inc.f1] -= dS;
    }

    // 5. Reject if any predicted area is not above 0.1 * A.
    for (size_t i = 0; i < nf; ++i) {
        if (!(ap[i] > 0.1 * oldA[i])) return false;
    }

    // 6. Commit new positions, update h and g, and rescale to exact pre-smoothing totals.
    m.verts.swap(nextVerts);
    double totalL1 = 0.0, totalS1 = 0.0;
    for (size_t i = 0; i < nf; ++i) {
        m.tris[i].h = L[i] / ap[i];
        m.tris[i].g = S[i] / ap[i];
        double an = triArea(m, m.tris[i]);
        totalL1 += an * m.tris[i].h;
        totalS1 += an * m.tris[i].g;
    }
    double scaleL = totalL1 > 0.0 ? totalL0 / totalL1 : 1.0;
    double scaleS = totalS1 > 0.0 ? totalS0 / totalS1 : (totalS0 == 0.0 ? 0.0 : 1.0);
    for (size_t i = 0; i < nf; ++i) {
        m.tris[i].h *= scaleL;
        m.tris[i].g *= scaleS;
    }
    return true;
}

// Perform deterministic conservative remeshing: split long edges, collapse short
// edges, flip valence-improving edges, and gently smooth tangentially.
// Extensive liquid (A*h) and surfactant (A*g) are conserved strictly.
inline void remesh(Mesh& m, int passes, int& totalSplits, int& totalCollapses, int& totalFlips) {
    const double lMin = 0.65 * m.targetEdge;
    const double lMax = 1.35 * m.targetEdge;

    for (int pass = 0; pass < passes; ++pass) {
        int passOps = 0;

        // 1. Edge splits (longest first) with exact area-proportional conservation.
        {
            auto em = buildEdgeMap(m);
            std::vector<std::pair<double, uint64_t>> candidates;
            for (const auto& kv : em) {
                const auto& inc = kv.second;
                if (inc.count != 2) continue;
                double len = norm(m.verts[inc.b] - m.verts[inc.a]);
                if (len > lMax) candidates.push_back({len, kv.first});
            }
            std::sort(candidates.begin(), candidates.end(),
                      [](const auto& x, const auto& y) {
                          return x.first != y.first ? x.first > y.first : x.second < y.second;
                      });
            std::vector<bool> faceTouched(m.tris.size(), false);
            int maxSplits = std::max(8, int(m.tris.size()) / 8);
            int didSplits = 0;
            for (const auto& cand : candidates) {
                if (didSplits >= maxSplits) break;
                const auto& inc = em[cand.second];
                if (inc.f0 >= int(faceTouched.size()) || inc.f1 >= int(faceTouched.size())) continue;
                if (faceTouched[inc.f0] || faceTouched[inc.f1]) continue;

                int a = inc.a, b = inc.b, c = inc.opp0, d = inc.opp1;
                double a0 = triArea(m, m.tris[inc.f0]);
                double a1 = triArea(m, m.tris[inc.f1]);
                double L0 = a0 * m.tris[inc.f0].h, S0 = a0 * m.tris[inc.f0].g;
                double L1 = a1 * m.tris[inc.f1].h, S1 = a1 * m.tris[inc.f1].g;

                int mid = int(m.verts.size());
                m.verts.push_back((m.verts[a] + m.verts[b]) * 0.5);
                m.vel.push_back((m.vel[a] + m.vel[b]) * 0.5);

                Tri f0a{{a, mid, c}, 0.0, 0.0};
                Tri f0b{{mid, b, c}, 0.0, 0.0};
                Tri f1a{{b, mid, d}, 0.0, 0.0};
                Tri f1b{{mid, a, d}, 0.0, 0.0};
                double a0a = triArea(m, f0a), a0b = triArea(m, f0b);
                double a1a = triArea(m, f1a), a1b = triArea(m, f1b);
                if (a0a <= 1e-12 || a0b <= 1e-12 || a1a <= 1e-12 || a1b <= 1e-12) {
                    m.verts.pop_back();
                    m.vel.pop_back();
                    continue;
                }
                double h0 = L0 / (a0a + a0b), g0 = S0 / (a0a + a0b);
                double h1 = L1 / (a1a + a1b), g1 = S1 / (a1a + a1b);
                f0a.h = f0b.h = h0; f0a.g = f0b.g = g0;
                f1a.h = f1b.h = h1; f1a.g = f1b.g = g1;

                m.tris[inc.f0] = f0a;
                m.tris[inc.f1] = f1a;
                m.tris.push_back(f0b);
                m.tris.push_back(f1b);
                faceTouched[inc.f0] = faceTouched[inc.f1] = true;
                ++totalSplits;
                ++didSplits;
                ++passOps;
            }
        }

        // 2. Edge collapses (shortest first) with link condition and exact patch conservation.
        {
            auto em = buildEdgeMap(m);
            std::vector<std::vector<int>> vFaces(m.verts.size());
            std::vector<std::vector<int>> vNbrs(m.verts.size());
            for (int fi = 0; fi < int(m.tris.size()); ++fi) {
                for (int k = 0; k < 3; ++k) vFaces[m.tris[fi].v[k]].push_back(fi);
            }
            for (const auto& kv : em) {
                const auto& inc = kv.second;
                if (inc.count != 2) continue;
                vNbrs[inc.a].push_back(inc.b);
                vNbrs[inc.b].push_back(inc.a);
            }
            std::vector<std::pair<double, uint64_t>> candidates;
            for (const auto& kv : em) {
                const auto& inc = kv.second;
                if (inc.count != 2) continue;
                double len = norm(m.verts[inc.b] - m.verts[inc.a]);
                if (len < lMin) candidates.push_back({len, kv.first});
            }
            std::sort(candidates.begin(), candidates.end(),
                      [](const auto& x, const auto& y) {
                          return x.first != y.first ? x.first < y.first : x.second < y.second;
                      });

            std::vector<bool> deadFace(m.tris.size(), false);
            std::vector<bool> vertTouched(m.verts.size(), false);
            int maxCollapses = std::max(8, int(m.tris.size()) / 10);
            int didCollapses = 0;
            for (const auto& cand : candidates) {
                if (didCollapses >= maxCollapses) break;
                const auto& inc = em[cand.second];
                int a = inc.a, b = inc.b, c = inc.opp0, d = inc.opp1;
                if (vertTouched[a] || vertTouched[b] || vertTouched[c] || vertTouched[d]) continue;
                if (deadFace[inc.f0] || deadFace[inc.f1]) continue;

                // Link condition: neighbors(a) intersect neighbors(b) == {c, d}
                int common = 0;
                bool okLink = true;
                for (int na : vNbrs[a]) {
                    for (int nb : vNbrs[b]) {
                        if (na == nb) {
                            if (na != c && na != d) { okLink = false; break; }
                            ++common;
                        }
                    }
                    if (!okLink) break;
                }
                if (!okLink || common != 2) continue;

                // Collect surviving 1-ring faces of a and b.
                std::vector<int> ring;
                ring.reserve(vFaces[a].size() + vFaces[b].size());
                for (int fi : vFaces[a]) {
                    if (fi != inc.f0 && fi != inc.f1 && !deadFace[fi]) ring.push_back(fi);
                }
                for (int fi : vFaces[b]) {
                    if (fi != inc.f0 && fi != inc.f1 && !deadFace[fi]) ring.push_back(fi);
                }
                if (ring.empty()) continue;

                V3 midPos = (m.verts[a] + m.verts[b]) * 0.5;
                bool okGeom = true;
                double aNewSum = 0.0;
                std::vector<double> aOld(ring.size()), aNew(ring.size());
                for (size_t ri = 0; ri < ring.size(); ++ri) {
                    const auto& t = m.tris[ring[ri]];
                    V3 p0 = m.verts[t.v[0]], p1 = m.verts[t.v[1]], p2 = m.verts[t.v[2]];
                    V3 nOld = triNormalPts(p0, p1, p2);
                    aOld[ri] = triAreaPts(p0, p1, p2);
                    double qOld = triQualityPts(p0, p1, p2);
                    V3 q0 = (t.v[0] == a || t.v[0] == b) ? midPos : p0;
                    V3 q1 = (t.v[1] == a || t.v[1] == b) ? midPos : p1;
                    V3 q2 = (t.v[2] == a || t.v[2] == b) ? midPos : p2;
                    double an = triAreaPts(q0, q1, q2);
                    if (an <= 1e-12) { okGeom = false; break; }
                    V3 nNew = triNormalPts(q0, q1, q2);
                    if (dot(nNew, nOld) < 0.25) { okGeom = false; break; }
                    double maxE = std::max({norm(q1 - q0), norm(q2 - q1), norm(q0 - q2)});
                    if (maxE > 1.8 * lMax) { okGeom = false; break; }
                    double qNew = triQualityPts(q0, q1, q2);
                    if (qNew < (std::min)(0.3, qOld)) { okGeom = false; break; }
                    aNew[ri] = an;
                    aNewSum += an;
                }
                if (!okGeom || aNewSum <= 1e-12) continue;

                double a0 = triArea(m, m.tris[inc.f0]);
                double a1 = triArea(m, m.tris[inc.f1]);
                double Lrem = a0 * m.tris[inc.f0].h + a1 * m.tris[inc.f1].h;
                double Srem = a0 * m.tris[inc.f0].g + a1 * m.tris[inc.f1].g;

                m.verts[a] = midPos;
                m.vel[a] = (m.vel[a] + m.vel[b]) * 0.5;
                deadFace[inc.f0] = deadFace[inc.f1] = true;
                for (size_t ri = 0; ri < ring.size(); ++ri) {
                    auto& t = m.tris[ring[ri]];
                    for (int k = 0; k < 3; ++k) {
                        if (t.v[k] == b) t.v[k] = a;
                        vertTouched[t.v[k]] = true;
                    }
                    double Lf = aOld[ri] * t.h + Lrem * (aNew[ri] / aNewSum);
                    double Sf = aOld[ri] * t.g + Srem * (aNew[ri] / aNewSum);
                    t.h = Lf / aNew[ri];
                    t.g = Sf / aNew[ri];
                }
                vertTouched[a] = vertTouched[b] = vertTouched[c] = vertTouched[d] = true;
                ++totalCollapses;
                ++didCollapses;
                ++passOps;
            }
            if (didCollapses > 0) {
                std::vector<Tri> kept;
                kept.reserve(m.tris.size());
                for (size_t i = 0; i < m.tris.size(); ++i) {
                    if (!deadFace[i]) kept.push_back(m.tris[i]);
                }
                m.tris.swap(kept);
                compactMesh(m);
            }
        }

        // 3. Valence-improving edge flips with exact 2D quad-overlap conservative transfer.
        {
            auto em = buildEdgeMap(m);
            std::vector<int> val(m.verts.size(), 0);
            for (const auto& kv : em) {
                const auto& inc = kv.second;
                if (inc.count != 2) continue;
                ++val[inc.a];
                ++val[inc.b];
            }
            std::vector<uint64_t> keys;
            keys.reserve(em.size());
            for (const auto& kv : em) {
                if (kv.second.count == 2) keys.push_back(kv.first);
            }
            std::sort(keys.begin(), keys.end());
            std::vector<bool> faceTouched(m.tris.size(), false);
            std::unordered_set<uint64_t> createdEdges;
            for (uint64_t k : keys) {
                const auto& inc = em[k];
                if (faceTouched[inc.f0] || faceTouched[inc.f1]) continue;
                int a = inc.a, b = inc.b, c = inc.opp0, d = inc.opp1;
                if (c == d) continue;
                uint64_t newKey = edgeKey(c, d);
                if (em.find(newKey) != em.end() || createdEdges.count(newKey)) continue;

                auto dev = [](int v) { return (v - 6) * (v - 6); };
                int before = dev(val[a]) + dev(val[b]) + dev(val[c]) + dev(val[d]);
                int after = dev(val[a] - 1) + dev(val[b] - 1) + dev(val[c] + 1) + dev(val[d] + 1);
                if (after >= before) continue;

                V3 pa = m.verts[a], pb = m.verts[b], pc = m.verts[c], pd = m.verts[d];
                V3 n0 = triNormalPts(pa, pb, pc), n1 = triNormalPts(pb, pa, pd);
                V3 nAvg = normalized(n0 + n1);
                V3 ref = std::abs(nAvg.x) > 0.9 ? V3{0.0, 1.0, 0.0} : V3{1.0, 0.0, 0.0};
                V3 u = normalized(cross(nAvg, ref));
                V3 v = cross(nAvg, u);

                double s = 0.0, tParam = 0.0;
                V3 pInt{};
                if (!intersectSegments2D(pa, pb, pc, pd, u, v, s, tParam, pInt)) continue;
                if (s <= 0.05 || s >= 0.95 || tParam <= 0.05 || tParam >= 0.95) continue;

                Tri f0New{{d, b, c}, 0.0, 0.0};
                Tri f1New{{c, a, d}, 0.0, 0.0};
                double a0New = triArea(m, f0New), a1New = triArea(m, f1New);
                if (a0New <= 1e-12 || a1New <= 1e-12) continue;
                if (dot(triNormalPts(pd, pb, pc), nAvg) < 0.25 ||
                    dot(triNormalPts(pc, pa, pd), nAvg) < 0.25) continue;
                double qOldMin = (std::min)(triQualityPts(pa, pb, pc), triQualityPts(pb, pa, pd));
                double qNewMin = (std::min)(triQualityPts(pd, pb, pc), triQualityPts(pc, pa, pd));
                if (qNewMin < qOldMin && qNewMin < 0.5) continue;

                double a0Old = triArea(m, m.tris[inc.f0]);
                double a1Old = triArea(m, m.tris[inc.f1]);
                double L0 = a0Old * m.tris[inc.f0].h, S0 = a0Old * m.tris[inc.f0].g;
                double L1 = a1Old * m.tris[inc.f1].h, S1 = a1Old * m.tris[inc.f1].g;

                double tApc = area2d(pa, pInt, pc, u, v);
                double tCpb = area2d(pc, pInt, pb, u, v);
                double tBpd = area2d(pb, pInt, pd, u, v);
                double tDpa = area2d(pd, pInt, pa, u, v);
                double d0 = tApc + tCpb, d1 = tBpd + tDpa;
                double w0 = d0 > 1e-20 ? tCpb / d0 : 0.5;
                double w1 = d1 > 1e-20 ? tBpd / d1 : 0.5;

                double L0n = w0 * L0 + w1 * L1;
                double L1n = (1.0 - w0) * L0 + (1.0 - w1) * L1;
                double S0n = w0 * S0 + w1 * S1;
                double S1n = (1.0 - w0) * S0 + (1.0 - w1) * S1;
                f0New.h = L0n / a0New; f0New.g = S0n / a0New;
                f1New.h = L1n / a1New; f1New.g = S1n / a1New;

                m.tris[inc.f0] = f0New;
                m.tris[inc.f1] = f1New;
                --val[a]; --val[b]; ++val[c]; ++val[d];
                faceTouched[inc.f0] = faceTouched[inc.f1] = true;
                createdEdges.insert(newKey);
                ++totalFlips;
                ++passOps;
            }
        }

        // 4. Conservative tangential Laplacian smoothing via upwind edge fluxes.
        smoothTangential(m, 0.2);

        if (passOps == 0) break;
    }

    projectVolume(m, true);
}

// Compute triangle-level stats and verify closed manifold integrity.
inline Stats computeStats(const Mesh& m, double initLiquid, double initSoap,
                          int splits, int collapses, int flips, double ms) {
    Stats st;
    st.verts = int(m.verts.size());
    st.faces = int(m.tris.size());
    st.nonManifold = countNonManifoldEdges(m, &st.edges);
    st.splits = splits;
    st.collapses = collapses;
    st.flips = flips;
    double vol = signedVolume(m);
    double area = 0.0, liquid = 0.0, soap = 0.0;
    double minE = std::numeric_limits<double>::infinity();
    double maxE = 0.0;
    double minQ = 1.0;
    double minH = std::numeric_limits<double>::infinity();
    double maxH = 0.0;
    for (const auto& t : m.tris) {
        V3 a = m.verts[t.v[0]], b = m.verts[t.v[1]], c = m.verts[t.v[2]];
        double ta = triAreaPts(a, b, c);
        area += ta;
        liquid += ta * t.h;
        soap += ta * t.g;
        minH = (std::min)(minH, t.h);
        maxH = (std::max)(maxH, t.h);
        minE = (std::min)(minE, (std::min)({norm(b - a), norm(c - b), norm(a - c)}));
        maxE = (std::max)(maxE, (std::max)({norm(b - a), norm(c - b), norm(a - c)}));
        minQ = (std::min)(minQ, triQualityPts(a, b, c));
    }
    st.volumeRatio = vol / m.targetVolume;
    st.volumeError = st.volumeRatio - 1.0;
    st.areaRatio = area / (4.0 * kPi);
    st.sphericity = area > 1e-30
        ? std::cbrt(kPi) * std::pow(6.0 * vol, 2.0 / 3.0) / area
        : 0.0;
    st.nonEllipsoid = nonEllipsoidResidual(m);
    st.minEdge = std::isfinite(minE) ? minE : 0.0;
    st.maxEdge = maxE;
    st.minQuality = minQ;
    st.liquidError = initLiquid > 0.0 ? (liquid - initLiquid) / initLiquid : 0.0;
    st.soapError = initSoap > 0.0 ? (soap - initSoap) / initSoap : 0.0;
    st.minNm = std::isfinite(minH) ? minH * 1e9 : 0.0;
    st.maxNm = maxH * 1e9;
    st.meanNm = area > 1e-30 ? (liquid / area) * 1e9 : 0.0;
    st.ms = ms;
    return st;
}

// Reject degenerate, non-finite, extreme-thickness, or low-quality meshes.
// Read-only and linear in the face count.
inline void checkMeshHealth(const Mesh& m, double elapsedSeconds) {
    double area = 0.0;
    double liquid = 0.0;
    double maxH = 0.0;
    double minQ = m.tris.empty() ? 0.0 : 1.0;
    bool badArea = false;
    bool badFinite = false;
    for (const auto& t : m.tris) {
        const V3& a = m.verts[t.v[0]];
        const V3& b = m.verts[t.v[1]];
        const V3& c = m.verts[t.v[2]];
        double ta = triAreaPts(a, b, c);
        if (!std::isfinite(ta) || !(ta > 0.0)) {
            badArea = true;
            if (!std::isfinite(ta)) badFinite = true;
            continue;
        }
        if (!std::isfinite(t.h)) {
            badFinite = true;
            continue;
        }
        double q = triQualityPts(a, b, c);
        if (!std::isfinite(q)) {
            badFinite = true;
            continue;
        }
        area += ta;
        liquid += ta * t.h;
        if (t.h > maxH) maxH = t.h;
        if (q < minQ) minQ = q;
    }
    double meanH = (area > 0.0) ? (liquid / area) : 0.0;
    double ratio = (meanH > 0.0) ? (maxH / meanH) : std::numeric_limits<double>::infinity();
    if (!std::isfinite(area) || !std::isfinite(liquid) || !std::isfinite(meanH) ||
        !std::isfinite(maxH) || !std::isfinite(ratio) || !std::isfinite(minQ)) {
        badFinite = true;
    }
    if (m.tris.empty() || badArea || badFinite || !(area > 0.0) || !(meanH > 0.0) ||
        maxH > kMaxThicknessRatio * meanH || minQ < kMinTriangleQuality) {
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "Deformable bubble mesh broke down at %.3f ms (thickness_ratio=%.4g, min_quality=%.4g). "
            "Reduce CS184_FILM_SECONDS or CS184_FILM_DEFORM_AMP.",
            elapsedSeconds * 1000.0, ratio, minQ);
        throw std::runtime_error(buf);
    }
}

// Compute physical discrete surface-tension accelerations (in unit-radius/s^2)
// and integrate with explicit symplectic Euler + exact volume constraint + remeshing.
template<class SampleFn>
inline Mesh simulate(const Params& p, double seconds, SampleFn sampleFilm, Stats& outStats) {
    if (!(p.radius > 0.0 && p.thickness > 0.0))
        throw std::runtime_error("Deformable bubble requires positive radius and thickness");
    if (p.subdiv < 2 || p.subdiv > 4)
        throw std::runtime_error("CS184_FILM_DEFORM_SUBDIV must be between 2 and 4");
    if (p.substeps < 1 || p.substeps > 16)
        throw std::runtime_error("CS184_FILM_DEFORM_SUBSTEPS must be between 1 and 16");
    if (std::abs(p.amp) > 0.6 + 1e-6) // Settings arrive as float, so 0.6 reads slightly high.
        throw std::runtime_error("CS184_FILM_DEFORM_AMP must be in [-0.6, 0.6]");

    auto startTime = std::chrono::steady_clock::now();
    Mesh m = buildIcosphere(p.subdiv);

    // Initialize conserved face liquid and surfactant fields on the undeformed sphere.
    for (auto& t : m.tris) {
        V3 c = normalized((m.verts[t.v[0]] + m.verts[t.v[1]] + m.verts[t.v[2]]) / 3.0);
        double h = p.thickness;
        double g = 1.0;
        sampleFilm(float(c.x), float(c.y), float(c.z), h, g);
        t.h = std::max(1e-10, h);
        t.g = std::max(0.0, g);
    }

    // Correct quadrature mismatch when moving from cube cells to triangle centers.
    double initLiquid, initSoap, initArea;
    totalMass(m, initLiquid, initSoap, initArea);
    if (p.sourceLiquid > 0 && p.sourceSoap >= 0) {
        if (!(initLiquid > 0) || (p.sourceSoap > 0 && !(initSoap > 0)))
            throw std::runtime_error("Invalid sampled film mass");
        for (auto& t : m.tris) {
            t.h *= p.sourceLiquid / initLiquid;
            t.g *= initSoap > 0 ? p.sourceSoap / initSoap : 0;
        }
        initLiquid = p.sourceLiquid;
        initSoap = p.sourceSoap;
    }

    // Apply large non-ellipsoidal deformation while conserving exact liquid & soap.
    if (p.amp != 0.0) {
        std::vector<double> oldL(m.tris.size()), oldS(m.tris.size());
        for (size_t i = 0; i < m.tris.size(); ++i) {
            double a = triArea(m, m.tris[i]);
            oldL[i] = a * m.tris[i].h;
            oldS[i] = a * m.tris[i].g;
        }
        for (auto& v : m.verts) {
            double scale = 1.0 + p.amp * shapeBasis(v, p.mode);
            v = v * std::max(0.25, scale);
        }
        for (size_t i = 0; i < m.tris.size(); ++i) {
            double a = triArea(m, m.tris[i]);
            m.tris[i].h = oldL[i] / a;
            m.tris[i].g = oldS[i] / a;
        }
        projectVolume(m, true);
    }

    int splits = 0, collapses = 0, flips = 0;

    // Trigger initial remeshing if large deformation stretched/compressed edges.
    if (p.remeshIters > 0) {
        remesh(m, p.remeshIters, splits, collapses, flips);
    }
    checkMeshHealth(m, 0.0);

    // Dynamic evolution under discrete two-sided surface tension (2*sigma),
    // lumped shell + added gas inertia, linear damping, and exact volume constraint.
    if (seconds > 0.0) {
        const double R = p.radius;
        const double sigmaEff = kLiquidDensity * p.thickness + (5.0 / 6.0) * p.gasDensity * R;
        const double omegaChar = std::sqrt((8.0 * p.tension) / (sigmaEff * R * R));
        const double minEdgePhys = m.targetEdge * 0.5 * R;
        const double cWave = std::sqrt((2.0 * p.tension) / std::max(1e-9, sigmaEff));
        const double cflDt = 0.25 * minEdgePhys / std::max(1e-6, cWave);
        const double targetDt = std::min(cflDt, 0.05 / std::max(1e-6, omegaChar));
        const double rawSteps = std::ceil(seconds / targetDt);
        if (!std::isfinite(rawSteps) || rawSteps > 200000.0)
            throw std::runtime_error("Deformable mesh needs too many substeps. Reduce CS184_FILM_SECONDS or CS184_FILM_DEFORM_SUBDIV.");
        int steps = std::max(1, int(rawSteps));
        if (p.substeps > 1) {
            const double scaledSteps = double(steps) * double(p.substeps);
            if (!std::isfinite(scaledSteps) || scaledSteps > 200000.0)
                throw std::runtime_error("Deformable mesh needs too many substeps. Reduce CS184_FILM_SECONDS or CS184_FILM_DEFORM_SUBDIV.");
            steps = int(scaledSteps);
        }
        const double dt = seconds / steps;
        const double remeshSteps = std::ceil((kRemeshPhaseInterval / (std::max)(1e-6, omegaChar)) / dt);
        const int remeshEvery = remeshSteps < double(steps) ? (std::max)(1, int(remeshSteps)) : steps;
        const double gammaDamp = 2.0 * p.damping * omegaChar;

        std::vector<V3> force;
        std::vector<double> mass;
        for (int step = 0; step < steps; ++step) {
            const size_t nv = m.verts.size();
            force.assign(nv, V3{});
            mass.assign(nv, 0.0);

            // Exact surface-area gradient force: F_i = -2*sigma * dA/dv_i
            for (const auto& t : m.tris) {
                const V3& p0 = m.verts[t.v[0]];
                const V3& p1 = m.verts[t.v[1]];
                const V3& p2 = m.verts[t.v[2]];
                V3 e1 = p1 - p0, e2 = p2 - p0;
                V3 cr = cross(e1, e2);
                double dblA = norm(cr);
                if (dblA <= 1e-24) continue;
                V3 n = cr / dblA;
                double areaPhys = 0.5 * dblA * R * R;
                double mTri = areaPhys * (kLiquidDensity * t.h + (5.0 / 6.0) * p.gasDensity * R);
                double fScale = -p.tension * R; // -2*sigma * 0.5 * R
                force[t.v[0]] = force[t.v[0]] + cross(n, p2 - p1) * fScale;
                force[t.v[1]] = force[t.v[1]] + cross(n, p0 - p2) * fScale;
                force[t.v[2]] = force[t.v[2]] + cross(n, p1 - p0) * fScale;
                for (int k = 0; k < 3; ++k) mass[t.v[k]] += mTri / 3.0;
            }

            // Record face extensive quantities before moving vertices.
            std::vector<double> oldL(m.tris.size()), oldS(m.tris.size());
            for (size_t i = 0; i < m.tris.size(); ++i) {
                double a = triArea(m, m.tris[i]);
                oldL[i] = a * m.tris[i].h;
                oldS[i] = a * m.tris[i].g;
            }

            // Symplectic Euler velocity update (physical m/s) + damping.
            double dampFactor = std::exp(-gammaDamp * dt);
            for (size_t i = 0; i < nv; ++i) {
                if (mass[i] > 1e-30) {
                    m.vel[i] = (m.vel[i] + (force[i] / mass[i]) * dt) * dampFactor;
                }
            }
            // Project out net volume flux component of velocity.
            auto vn = vertexNormals(m);
            double flux = 0.0, areaSum = 0.0;
            std::vector<double> vArea(nv, 0.0);
            for (const auto& t : m.tris) {
                double a = triArea(m, t) / 3.0;
                for (int k = 0; k < 3; ++k) vArea[t.v[k]] += a;
            }
            for (size_t i = 0; i < nv; ++i) {
                flux += vArea[i] * dot(m.vel[i], vn[i]);
                areaSum += vArea[i];
            }
            double vCorr = areaSum > 1e-30 ? flux / areaSum : 0.0;
            for (size_t i = 0; i < nv; ++i) {
                m.vel[i] = m.vel[i] - vn[i] * vCorr;
                // Keep only normal motion: the discrete area gradient leaves a
                // small unresisted in-plane component that clusters vertices,
                // whereas surfactant elasticity resists in-plane stretching and
                // added gas mass applies only to normal motion.
                m.vel[i] = vn[i] * dot(m.vel[i], vn[i]);
                m.verts[i] = m.verts[i] + m.vel[i] * (dt / R);
            }

            // Conserve extensive liquid & surfactant on updated triangle areas.
            for (size_t i = 0; i < m.tris.size(); ++i) {
                double a = triArea(m, m.tris[i]);
                m.tris[i].h = oldL[i] / a;
                m.tris[i].g = oldS[i] / a;
            }
            projectVolume(m, true);

            if (p.remeshIters > 0 && ((step + 1) % remeshEvery == 0) && (step + 1 < steps)) {
                remesh(m, 1, splits, collapses, flips);
                checkMeshHealth(m, (step + 1) * dt);
            }
        }
    }
    checkMeshHealth(m, seconds);

    double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - startTime).count();
    outStats = computeStats(m, initLiquid, initSoap, splits, collapses, flips, ms);
    return m;
}

} // namespace deform
} // namespace film
