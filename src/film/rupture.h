#pragma once
#include "deform.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace film {
namespace rupture {

using deform::V3;
using deform::Mesh;
using deform::Tri;
using deform::kPi;
using deform::kLiquidDensity;

constexpr int kRimRadialSides = 16;
constexpr double kRimWaterIor = 1.333;

struct Params {
    bool enabled = false;
    double elapsedMs = 0.0;        // Time since seeding (ms), independent of pre-puncture clock
    V3 seedDir = {0.0, 0.0, 1.0};  // User-requested direction (normalized before seed lookup)
    int seedVertex = -1;           // Optional fixed seed vertex index (-1 = search by seedDir)
    double radius = 0.015;         // Physical rest radius R0 (m)
    double tension = 0.03;         // Single-interface surface tension sigma (N/m); film has 2*sigma
    bool multiLoop = false;        // Allow multiple disconnected boundary loops
};

struct RimMesh {
    std::vector<V3> verts;         // Positions in mesh (rest-radius) units
    std::vector<V3> normals;       // Outward unit normals
    std::vector<std::array<int, 3>> tris;
    double radiusPhys = 0.0;       // Tube radius sqrt(V / (pi * L)) in metres
    double tubeVolumePhys = 0.0;   // Volume summed over segment lengths: sum(pi * r^2 * l_i)
};

struct Stats {
    int seedIdx = -1;
    V3 seedPos{};
    int boundaryVerts = 0;
    int boundarySegs = 0;
    int boundaryLoops = 0;
    int filmFaces = 0;
    int rimFaces = 0;
    double removedAreaM2 = 0.0;
    double perimeterM = 0.0;
    double geodesicM = 0.0;        // R * acos(1 - A / (2 pi R^2))
    double rimRadiusM = 0.0;
    double initVolM3 = 0.0;
    double retainedVolM3 = 0.0;
    double rimVolM3 = 0.0;
    double rimTubeVolM3 = 0.0;
    double rimMassKg = 0.0;
    double initSoap = 0.0;
    double retainedSoap = 0.0;
    double rimSoap = 0.0;
    double liquidErr = 0.0;
    double soapErr = 0.0;
    double tubeVolErr = 0.0;
    double speedMeanMs = 0.0;
    double spatialResM = 0.0;      // Mean physical edge length of pre-cut mesh (m)
    double maxArrivalMs = 0.0;     // Maximum arrival time across mesh vertices (ms)
    double ms = 0.0;
};

struct Result {
    Mesh film;                     // Intact (t=0) or clipped mesh in rest-radius units
    std::vector<V3> filmNormals;   // Smooth unit normals per vertex of film
    std::vector<double> filmOptH;  // Optical thickness (m) per vertex of film
    std::vector<int> loop;         // Oriented closed boundary loop vertex indices (single-loop mode)
    std::vector<std::vector<int>> loops; // All oriented closed boundary loops
    std::vector<std::pair<int, int>> segs; // Directed boundary segments concatenated loop by loop
    RimMesh rim;                   // Empty when t=0 or buildRim=false
    Stats stats;
};

inline bool isFiniteV3(V3 p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

inline double taylorCulickSpeed(double tension, double thickness) {
    // Two air-liquid interfaces contribute factor 2: U = sqrt(2 * sigma / (rho * h)).
    return std::sqrt((2.0 * tension) / (kLiquidDensity * thickness));
}

// Validate pre-cut mesh integrity and finiteness, returning mean physical edge length.
inline double validatePreCutMesh(const Mesh& m, const Params& p) {
    if (m.verts.empty() || m.tris.empty())
        throw std::runtime_error("Rupture requires a non-empty closed bubble mesh");
    if (!(p.radius > 0.0) || !std::isfinite(p.radius))
        throw std::runtime_error("Rupture requires a finite positive bubble radius");
    if (!(p.tension > 0.0) || !std::isfinite(p.tension))
        throw std::runtime_error("Rupture requires a finite positive surface tension (CS184_FILM_TENSION > 0)");
    if (!std::isfinite(p.elapsedMs) || p.elapsedMs < 0.0)
        throw std::runtime_error("CS184_FILM_RUPTURE_MS must be finite and non-negative");
    if (!isFiniteV3(p.seedDir) || deform::norm(p.seedDir) <= 1e-12)
        throw std::runtime_error("Rupture seed direction (CS184_FILM_RUPTURE_X/Y/Z) must be a finite non-zero vector");

    for (const auto& v : m.verts) {
        if (!isFiniteV3(v))
            throw std::runtime_error("Rupture received non-finite mesh vertex coordinates");
    }
    int edgeCount = 0;
    int bad = deform::countNonManifoldEdges(m, &edgeCount);
    if (bad != 0)
        throw std::runtime_error("Rupture requires a closed 2-manifold pre-cut mesh");

    double sumEdge = 0.0;
    int uniqueEdges = 0;
    for (const auto& t : m.tris) {
        for (int k = 0; k < 3; ++k) {
            if (t.v[k] < 0 || t.v[k] >= int(m.verts.size()))
                throw std::runtime_error("Rupture received out-of-range triangle vertex index");
        }
        if (!(t.h > 0.0) || !std::isfinite(t.h))
            throw std::runtime_error("Rupture requires finite positive film thickness on all faces");
        if (!(t.g >= 0.0) || !std::isfinite(t.g))
            throw std::runtime_error("Rupture requires finite non-negative surfactant on all faces");
        double a = deform::triArea(m, t);
        if (!(a > 1e-24) || !std::isfinite(a))
            throw std::runtime_error("Rupture received degenerate zero-area triangle in pre-cut mesh");
        for (int e = 0; e < 3; ++e) {
            int i0 = t.v[e], i1 = t.v[(e + 1) % 3];
            if (i0 < i1) {
                sumEdge += deform::norm(m.verts[i1] - m.verts[i0]);
                ++uniqueEdges;
            }
        }
    }
    return uniqueEdges > 0 ? (sumEdge / uniqueEdges) * p.radius : 0.0;
}

// Deterministically select the mesh vertex best aligned with seedDir.
inline int selectSeedVertex(const Mesh& m, V3 rawDir) {
    V3 dir = deform::normalized(rawDir);
    V3 centroid{};
    deform::signedVolume(m, &centroid);
    int best = -1;
    double bestDot = -2.0;
    for (int i = 0; i < int(m.verts.size()); ++i) {
        V3 d = m.verts[i] - centroid;
        double n = deform::norm(d);
        if (n <= 1e-18) continue;
        double dp = deform::dot(d / n, dir);
        if (dp > bestDot) {
            bestDot = dp;
            best = i;
        }
    }
    if (best < 0)
        throw std::runtime_error("Rupture could not select a valid seed vertex");
    return best;
}

// Compute arrival time at vertex C of triangle (A, B, C) given known arrival times
// tA and tB and uniform triangle slowness s (s/m). All positions are multiplied by R.
inline double fmmTriangleUpdate(V3 pA, V3 pB, V3 pC, double tA, double tB,
                                double s, double R) {
    if (tA > tB) {
        std::swap(pA, pB);
        std::swap(tA, tB);
    }
    V3 ab = (pB - pA) * R;
    V3 ac = (pC - pA) * R;
    V3 bc = (pC - pB) * R;
    double lenAB = deform::norm(ab);
    double lenAC = deform::norm(ac);
    double lenBC = deform::norm(bc);
    double edgeFallback = (std::min)(tA + s * lenAC, tB + s * lenBC);
    if (lenAB <= 1e-18) return edgeFallback;

    double dt = tB - tA;
    if (dt >= s * lenAB) return edgeFallback;

    double gx = dt / lenAB;
    double gy2 = s * s - gx * gx;
    if (gy2 <= 0.0) return edgeFallback;
    double gy = std::sqrt(gy2);

    V3 eAB = ab / lenAB;
    double xc = deform::dot(ac, eAB);
    double yc2 = deform::norm2(ac) - xc * xc;
    if (yc2 <= 1e-24) return edgeFallback;
    double yc = std::sqrt(yc2);

    // Check that the characteristic ray from C back to edge AB hits inside [0, lenAB].
    if (gy * xc - gx * yc >= 0.0 && gy * (lenAB - xc) + gx * yc >= 0.0) {
        double tc = tA + gx * xc + gy * yc;
        return (std::min)(tc, edgeFallback);
    }
    return edgeFallback;
}

// Fast marching method on the triangulated surface with deterministic tie-breaking.
inline std::vector<double> computeArrivalTimes(const Mesh& m, int seedIdx,
                                               double radiusPhys, double tension) {
    const size_t nv = m.verts.size();
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> T(nv, inf);
    std::vector<bool> accepted(nv, false);

    std::vector<double> triSlowness(m.tris.size(), 0.0);
    std::vector<std::vector<int>> vTris(nv);
    for (int fi = 0; fi < int(m.tris.size()); ++fi) {
        const auto& t = m.tris[fi];
        double u = taylorCulickSpeed(tension, t.h);
        if (!(u > 0.0) || !std::isfinite(u))
            throw std::runtime_error("Rupture encountered invalid front speed on face");
        triSlowness[fi] = 1.0 / u;
        vTris[t.v[0]].push_back(fi);
        vTris[t.v[1]].push_back(fi);
        vTris[t.v[2]].push_back(fi);
    }

    struct Entry {
        double t;
        int v;
        bool operator>(const Entry& o) const {
            return t != o.t ? t > o.t : v > o.v;
        }
    };
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> pq;
    T[seedIdx] = 0.0;
    pq.push({0.0, seedIdx});
    if (m.seedFanH.size() == nv) {
        const V3 seedPos = m.verts[seedIdx];
        for (int i = 0; i < int(nv); ++i) {
            if (i == seedIdx || !(m.seedFanH[i] > 0.0)) continue;
            double u = taylorCulickSpeed(tension, m.seedFanH[i]);
            if (!(u > 0.0) || !std::isfinite(u))
                throw std::runtime_error("Rupture encountered invalid front speed in seed fan");
            double tInit = deform::norm(m.verts[i] - seedPos) * radiusPhys / u;
            T[i] = tInit;
            pq.push({tInit, i});
        }
    }

    while (!pq.empty()) {
        Entry cur = pq.top();
        pq.pop();
        if (accepted[cur.v]) continue;
        accepted[cur.v] = true;

        int v = cur.v;
        for (int fi : vTris[v]) {
            const auto& tri = m.tris[fi];
            double s = triSlowness[fi];
            // Find the other two vertices of tri.
            int a = -1, b = -1;
            for (int k = 0; k < 3; ++k) {
                if (tri.v[k] == v) {
                    a = tri.v[(k + 1) % 3];
                    b = tri.v[(k + 2) % 3];
                    break;
                }
            }
            if (!accepted[a]) {
                double cand = T[v] + s * deform::norm(m.verts[a] - m.verts[v]) * radiusPhys;
                if (std::isfinite(T[b])) {
                    cand = (std::min)(cand,
                        fmmTriangleUpdate(m.verts[v], m.verts[b], m.verts[a],
                                          T[v], T[b], s, radiusPhys));
                }
                if (cand < T[a]) {
                    T[a] = cand;
                    pq.push({cand, a});
                }
            }
            if (!accepted[b]) {
                double cand = T[v] + s * deform::norm(m.verts[b] - m.verts[v]) * radiusPhys;
                if (std::isfinite(T[a])) {
                    cand = (std::min)(cand,
                        fmmTriangleUpdate(m.verts[v], m.verts[a], m.verts[b],
                                          T[v], T[a], s, radiusPhys));
                }
                if (cand < T[b]) {
                    T[b] = cand;
                    pq.push({cand, b});
                }
            }
        }
    }

    for (size_t i = 0; i < nv; ++i) {
        if (!std::isfinite(T[i]))
            throw std::runtime_error("Rupture arrival-time solve failed to reach all mesh vertices (disconnected mesh?)");
    }
    return T;
}

struct ArrivalField {
    int seedIdx = -1;
    std::vector<double> times; // Arrival time per pre-cut vertex (s)
    double maxS = 0.0;         // Largest arrival time T over the mesh (s)
};

inline double maxArrivalTime(const std::vector<double>& arrival) {
    if (arrival.empty())
        throw std::runtime_error("Rupture arrival-time array is empty");
    double maxT = arrival[0];
    for (double t : arrival) maxT = (std::max)(maxT, t);
    return maxT;
}

inline ArrivalField computeArrivalField(const Mesh& m, int seedIdx,
                                        double radiusPhys, double tension) {
    ArrivalField f;
    f.seedIdx = seedIdx;
    f.times = computeArrivalTimes(m, seedIdx, radiusPhys, tension);
    f.maxS = maxArrivalTime(f.times);
    return f;
}

// Compute ordered closed boundary cycle from directed boundary edges emitted on surviving faces.
inline std::vector<int> extractAndValidateBoundaryLoop(
    const Mesh& film,
    const std::vector<std::pair<int, int>>& directedSegs,
    double radiusPhys,
    double& outPerimeterM) {
    if (directedSegs.size() < 3)
        throw std::runtime_error("Rupture cut produced fewer than 3 boundary segments; adjust CS184_FILM_RUPTURE_MS");

    std::unordered_map<int, std::vector<int>> outAdj;
    std::unordered_map<int, int> inDeg;
    outAdj.reserve(directedSegs.size());
    inDeg.reserve(directedSegs.size());

    for (const auto& seg : directedSegs) {
        int u = seg.first, v = seg.second;
        if (u == v)
            throw std::runtime_error("Rupture cut produced a degenerate zero-index boundary segment");
        double len = deform::norm(film.verts[v] - film.verts[u]) * radiusPhys;
        if (!(len > 1e-12) || !std::isfinite(len))
            throw std::runtime_error("Rupture cut produced a zero-length boundary segment");
        outAdj[u].push_back(v);
        inDeg[v] += 1;
        if (inDeg.find(u) == inDeg.end()) inDeg[u] = 0;
    }

    if (outAdj.size() != directedSegs.size() || inDeg.size() != directedSegs.size())
        throw std::runtime_error("Rupture front is non-manifold or disconnected; reduce CS184_FILM_RUPTURE_MS");

    int start = std::numeric_limits<int>::max();
    for (const auto& kv : outAdj) {
        if (kv.second.size() != 1 || inDeg[kv.first] != 1)
            throw std::runtime_error("Rupture boundary vertex does not have degree 2 (pinch or crack detected); reduce CS184_FILM_RUPTURE_MS");
        start = (std::min)(start, kv.first);
    }

    std::vector<int> loop;
    loop.reserve(directedSegs.size());
    int cur = start;
    double perimeter = 0.0;
    for (size_t step = 0; step < directedSegs.size(); ++step) {
        loop.push_back(cur);
        int nxt = outAdj[cur][0];
        perimeter += deform::norm(film.verts[nxt] - film.verts[cur]) * radiusPhys;
        cur = nxt;
        if (cur == start && step + 1 != directedSegs.size())
            throw std::runtime_error("Rupture produced multiple disconnected boundary loops; reduce CS184_FILM_RUPTURE_MS");
    }
    if (cur != start)
        throw std::runtime_error("Rupture boundary loop failed to close");

    // Independently check surviving mesh edge incidence: boundary loop edges must
    // appear exactly once, and all other edges must appear exactly twice.
    std::unordered_map<uint64_t, int> edgeCounts;
    edgeCounts.reserve(film.tris.size() * 2);
    for (const auto& t : film.tris) {
        for (int e = 0; e < 3; ++e) {
            edgeCounts[deform::edgeKey(t.v[e], t.v[(e + 1) % 3])] += 1;
        }
    }
    int boundaryEdgeCount = 0;
    for (const auto& kv : edgeCounts) {
        if (kv.second == 1) ++boundaryEdgeCount;
        else if (kv.second != 2)
            throw std::runtime_error("Rupture surviving film mesh contains a non-manifold edge");
    }
    if (boundaryEdgeCount != int(loop.size()))
        throw std::runtime_error("Rupture surviving film mesh contains interior cracks or unlinked boundary edges");
    for (size_t i = 0; i < loop.size(); ++i) {
        int a = loop[i], b = loop[(i + 1) % loop.size()];
        auto it = edgeCounts.find(deform::edgeKey(a, b));
        if (it == edgeCounts.end() || it->second != 1)
            throw std::runtime_error("Rupture boundary loop edge does not match surviving mesh boundary");
    }

    outPerimeterM = perimeter;
    return loop;
}

// Extract and validate one or more closed boundary cycles from directed boundary edges.
// The surviving film may consist of multiple disconnected components.
inline std::vector<std::vector<int>> extractAndValidateBoundaryLoops(
    const Mesh& film,
    const std::vector<std::pair<int, int>>& directedSegs,
    double radiusPhys,
    double& outPerimeterM) {
    if (directedSegs.size() < 3)
        throw std::runtime_error("Rupture cut produced fewer than 3 boundary segments; adjust CS184_FILM_RUPTURE_MS");

    std::unordered_map<int, std::vector<int>> outAdj;
    std::unordered_map<int, int> inDeg;
    outAdj.reserve(directedSegs.size());
    inDeg.reserve(directedSegs.size());

    for (const auto& seg : directedSegs) {
        int u = seg.first, v = seg.second;
        if (u == v)
            throw std::runtime_error("Rupture cut produced a degenerate zero-index boundary segment");
        double len = deform::norm(film.verts[v] - film.verts[u]) * radiusPhys;
        if (!(len > 1e-12) || !std::isfinite(len))
            throw std::runtime_error("Rupture cut produced a zero-length boundary segment");
        outAdj[u].push_back(v);
        inDeg[v] += 1;
        if (inDeg.find(u) == inDeg.end()) inDeg[u] = 0;
    }

    if (outAdj.size() != directedSegs.size() || inDeg.size() != directedSegs.size())
        throw std::runtime_error("Rupture front is non-manifold or disconnected; reduce CS184_FILM_RUPTURE_MS");

    std::vector<int> verts;
    verts.reserve(outAdj.size());
    for (const auto& kv : outAdj) {
        if (kv.second.size() != 1 || inDeg[kv.first] != 1)
            throw std::runtime_error("Rupture boundary vertex does not have degree 2 (pinch or crack detected); reduce CS184_FILM_RUPTURE_MS");
        verts.push_back(kv.first);
    }
    std::sort(verts.begin(), verts.end());

    std::unordered_map<int, bool> visited;
    visited.reserve(verts.size());
    std::vector<std::vector<int>> loops;
    size_t totalVisited = 0;
    double perimeter = 0.0;

    for (int start : verts) {
        if (visited[start]) continue;
        std::vector<int> loop;
        int cur = start;
        while (true) {
            if (visited[cur]) {
                if (cur == start) break;
                throw std::runtime_error("Rupture boundary loop failed to close cleanly");
            }
            visited[cur] = true;
            loop.push_back(cur);
            int nxt = outAdj[cur][0];
            perimeter += deform::norm(film.verts[nxt] - film.verts[cur]) * radiusPhys;
            cur = nxt;
            if (cur == start) break;
        }
        if (loop.size() < 3)
            throw std::runtime_error("Rupture boundary loop has fewer than 3 segments; adjust CS184_FILM_RUPTURE_MS");
        totalVisited += loop.size();
        loops.push_back(std::move(loop));
    }

    if (totalVisited != directedSegs.size())
        throw std::runtime_error("Rupture boundary loops did not cover all boundary segments");

    // Independently check surviving mesh edge incidence: boundary edges must
    // appear exactly once, and all other edges must appear exactly twice.
    std::unordered_map<uint64_t, int> edgeCounts;
    edgeCounts.reserve(film.tris.size() * 2);
    for (const auto& t : film.tris) {
        for (int e = 0; e < 3; ++e) {
            edgeCounts[deform::edgeKey(t.v[e], t.v[(e + 1) % 3])] += 1;
        }
    }
    int boundaryEdgeCount = 0;
    for (const auto& kv : edgeCounts) {
        if (kv.second == 1) ++boundaryEdgeCount;
        else if (kv.second != 2)
            throw std::runtime_error("Rupture surviving film mesh contains a non-manifold edge");
    }
    if (boundaryEdgeCount != int(directedSegs.size()))
        throw std::runtime_error("Rupture surviving film mesh contains interior cracks or unlinked boundary edges");

    std::unordered_map<uint64_t, int> loopEdgeOwner;
    loopEdgeOwner.reserve(directedSegs.size() * 2);
    for (size_t li = 0; li < loops.size(); ++li) {
        const auto& loop = loops[li];
        for (size_t i = 0; i < loop.size(); ++i) {
            int a = loop[i], b = loop[(i + 1) % loop.size()];
            uint64_t key = deform::edgeKey(a, b);
            auto it = edgeCounts.find(key);
            if (it == edgeCounts.end() || it->second != 1)
                throw std::runtime_error("Rupture boundary loop edge does not match surviving mesh boundary");
            auto ins = loopEdgeOwner.emplace(key, int(li));
            if (!ins.second)
                throw std::runtime_error("Rupture boundary edge belongs to more than one loop");
        }
    }
    if (int(loopEdgeOwner.size()) != boundaryEdgeCount)
        throw std::runtime_error("Rupture boundary loops do not match all surviving mesh boundary edges");

    outPerimeterM = perimeter;
    return loops;
}

// Build a continuous closed torus-like tube around the ordered boundary loop.
// Positions are in mesh (rest-radius) units; tube radius is physical r_rim / R0.
inline RimMesh buildRimTube(const Mesh& film,
                            const std::vector<V3>& filmNormals,
                            const std::vector<int>& loop,
                            double rimLiquidM3,
                            double perimeterM,
                            double radiusPhys) {
    RimMesh rim;
    const size_t M = loop.size();
    const int N = kRimRadialSides;
    if (M < 3 || !(rimLiquidM3 > 0.0) || !(perimeterM > 0.0)) return rim;

    rim.radiusPhys = std::sqrt(rimLiquidM3 / (kPi * perimeterM));
    if (!(rim.radiusPhys > 0.0) || !std::isfinite(rim.radiusPhys))
        throw std::runtime_error("Rupture computed invalid rim tube radius");
    const double rMesh = rim.radiusPhys / radiusPhys;

    // Accumulate independent tube volume from segment lengths.
    double segTubeVol = 0.0;
    for (size_t i = 0; i < M; ++i) {
        double lenPhys = deform::norm(film.verts[loop[(i + 1) % M]] - film.verts[loop[i]]) * radiusPhys;
        segTubeVol += kPi * rim.radiusPhys * rim.radiusPhys * lenPhys;
    }
    rim.tubeVolumePhys = segTubeVol;

    rim.verts.reserve(M * N);
    rim.normals.reserve(M * N);
    for (size_t i = 0; i < M; ++i) {
        int prevIdx = loop[(i + M - 1) % M];
        int curIdx = loop[i];
        int nextIdx = loop[(i + 1) % M];
        V3 P = film.verts[curIdx];
        V3 T = deform::normalized(film.verts[nextIdx] - film.verts[prevIdx]);
        V3 Nsurf = deform::normalized(filmNormals[curIdx]);
        V3 B = deform::cross(T, Nsurf);
        if (deform::norm(B) <= 1e-12) {
            V3 fallback = std::abs(T.x) > 0.9 ? V3{0.0, 1.0, 0.0} : V3{1.0, 0.0, 0.0};
            B = deform::cross(T, fallback);
        }
        B = deform::normalized(B);
        V3 U = deform::normalized(deform::cross(B, T));

        for (int j = 0; j < N; ++j) {
            double theta = (2.0 * kPi * double(j)) / double(N);
            V3 radial = deform::normalized(B * std::cos(theta) + U * std::sin(theta));
            rim.verts.push_back(P + radial * rMesh);
            rim.normals.push_back(radial);
        }
    }

    rim.tris.reserve(M * N * 2);
    for (size_t i = 0; i < M; ++i) {
        size_t iNext = (i + 1) % M;
        for (int j = 0; j < N; ++j) {
            int jNext = (j + 1) % N;
            int v00 = int(i * N + j);
            int v10 = int(iNext * N + j);
            int v11 = int(iNext * N + jNext);
            int v01 = int(i * N + jNext);
            rim.tris.push_back({v00, v10, v11});
            rim.tris.push_back({v00, v11, v01});
        }
    }
    return rim;
}

// Build one closed tube per boundary loop sharing a single rim radius
// r = sqrt(V / (pi * L)) (uniformly mixed liquid across total perimeter L).
inline RimMesh buildRimTubes(const Mesh& film,
                             const std::vector<V3>& filmNormals,
                             const std::vector<std::vector<int>>& loops,
                             double rimLiquidM3,
                             double perimeterM,
                             double radiusPhys) {
    RimMesh rim;
    const int N = kRimRadialSides;
    if (loops.empty() || !(rimLiquidM3 > 0.0) || !(perimeterM > 0.0)) return rim;

    rim.radiusPhys = std::sqrt(rimLiquidM3 / (kPi * perimeterM));
    if (!(rim.radiusPhys > 0.0) || !std::isfinite(rim.radiusPhys))
        throw std::runtime_error("Rupture computed invalid rim tube radius");
    const double rMesh = rim.radiusPhys / radiusPhys;

    size_t totalVerts = 0;
    for (const auto& loop : loops) {
        if (loop.size() >= 3) totalVerts += loop.size();
    }
    rim.verts.reserve(totalVerts * N);
    rim.normals.reserve(totalVerts * N);
    rim.tris.reserve(totalVerts * N * 2);

    double segTubeVol = 0.0;
    for (const auto& loop : loops) {
        const size_t M = loop.size();
        if (M < 3) continue;
        const int baseVert = int(rim.verts.size());

        for (size_t i = 0; i < M; ++i) {
            double lenPhys = deform::norm(film.verts[loop[(i + 1) % M]] - film.verts[loop[i]]) * radiusPhys;
            segTubeVol += kPi * rim.radiusPhys * rim.radiusPhys * lenPhys;
        }

        for (size_t i = 0; i < M; ++i) {
            int prevIdx = loop[(i + M - 1) % M];
            int curIdx = loop[i];
            int nextIdx = loop[(i + 1) % M];
            V3 P = film.verts[curIdx];
            V3 T = deform::normalized(film.verts[nextIdx] - film.verts[prevIdx]);
            V3 Nsurf = deform::normalized(filmNormals[curIdx]);
            V3 B = deform::cross(T, Nsurf);
            if (deform::norm(B) <= 1e-12) {
                V3 fallback = std::abs(T.x) > 0.9 ? V3{0.0, 1.0, 0.0} : V3{1.0, 0.0, 0.0};
                B = deform::cross(T, fallback);
            }
            B = deform::normalized(B);
            V3 U = deform::normalized(deform::cross(B, T));

            for (int j = 0; j < N; ++j) {
                double theta = (2.0 * kPi * double(j)) / double(N);
                V3 radial = deform::normalized(B * std::cos(theta) + U * std::sin(theta));
                rim.verts.push_back(P + radial * rMesh);
                rim.normals.push_back(radial);
            }
        }

        for (size_t i = 0; i < M; ++i) {
            size_t iNext = (i + 1) % M;
            for (int j = 0; j < N; ++j) {
                int jNext = (j + 1) % N;
                int v00 = baseVert + int(i * N + j);
                int v10 = baseVert + int(iNext * N + j);
                int v11 = baseVert + int(iNext * N + jNext);
                int v01 = baseVert + int(i * N + jNext);
                rim.tris.push_back({v00, v10, v11});
                rim.tris.push_back({v00, v11, v01});
            }
        }
    }
    rim.tubeVolumePhys = segTubeVol;
    return rim;
}

// Execute seeded rupture on a frozen deformed bubble mesh.
inline Result apply(const Mesh& input, const Params& p,
                    const std::vector<double>* cachedArrival = nullptr,
                    bool buildRim = true) {
    auto tStart = std::chrono::steady_clock::now();
    Result res;
    const double spatialResM = validatePreCutMesh(input, p);
    const double R = p.radius;
    const double R2 = R * R;

    // Pre-cut physical inventories.
    double initAreaM2 = 0.0, initVolM3 = 0.0, initSoap = 0.0;
    double sumSpeed = 0.0;
    for (const auto& t : input.tris) {
        double aM2 = deform::triArea(input, t) * R2;
        initAreaM2 += aM2;
        initVolM3 += aM2 * t.h;
        initSoap += aM2 * t.g;
        sumSpeed += aM2 * taylorCulickSpeed(p.tension, t.h);
    }
    const double speedMean = initAreaM2 > 0.0 ? sumSpeed / initAreaM2 : 0.0;
    int seedIdx = -1;
    if (p.seedVertex >= 0) {
        if (p.seedVertex >= int(input.verts.size()))
            throw std::runtime_error("Rupture seedVertex index is out of range for mesh");
        seedIdx = p.seedVertex;
    } else if (p.seedVertex < -1) {
        throw std::runtime_error("Rupture seedVertex index must be -1 or a valid vertex index");
    } else {
        seedIdx = selectSeedVertex(input, p.seedDir);
    }

    const bool hasShadeN = (input.shadeN.size() == input.verts.size());
    const bool hasShadeH = (input.shadeH.size() == input.verts.size());

    res.stats.seedIdx = seedIdx;
    res.stats.seedPos = input.verts[seedIdx];
    res.stats.initVolM3 = initVolM3;
    res.stats.initSoap = initSoap;
    res.stats.speedMeanMs = speedMean;
    res.stats.spatialResM = spatialResM;

    // At elapsed time == 0 return the exact intact mesh with zero rim.
    if (p.elapsedMs == 0.0) {
        res.film = input;
        res.film.shadeN.clear();
        res.film.shadeH.clear();
        res.film.seedFanH.clear();
        res.filmNormals = hasShadeN ? input.shadeN : deform::vertexNormals(input);
        res.filmOptH = hasShadeH ? input.shadeH : deform::vertexThickness(input);
        res.stats.filmFaces = int(input.tris.size());
        res.stats.retainedVolM3 = initVolM3;
        res.stats.retainedSoap = initSoap;
        res.stats.ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tStart).count();
        return res;
    }

    const double tCut = p.elapsedMs * 1e-3;
    std::vector<double> ownedArrival;
    const std::vector<double>* arrivalPtr = cachedArrival;
    if (arrivalPtr) {
        if (arrivalPtr->size() != input.verts.size())
            throw std::runtime_error("Rupture cached arrival-time size does not match mesh vertices");
    } else {
        ownedArrival = computeArrivalTimes(input, seedIdx, R, p.tension);
        arrivalPtr = &ownedArrival;
    }
    const std::vector<double>& arrival = *arrivalPtr;

    // Reject overrun before attempting to cut an empty or nearly vanished film.
    const double maxArrival = maxArrivalTime(arrival);
    if (tCut >= maxArrival) {
        throw std::runtime_error(
            "CS184_FILM_RUPTURE_MS exceeds full bubble retraction time (max="
            + std::to_string(maxArrival * 1e3) + " ms). Reduce CS184_FILM_RUPTURE_MS.");
    }
    res.stats.maxArrivalMs = maxArrival * 1e3;

    auto baseNormals = hasShadeN ? input.shadeN : deform::vertexNormals(input);
    auto baseOptH = hasShadeH ? input.shadeH : deform::vertexThickness(input);

    // Prepare output vertex arrays copied from input; cut vertices are appended.
    Mesh outFilm;
    outFilm.verts = input.verts;
    outFilm.vel = input.vel;
    outFilm.targetVolume = input.targetVolume;
    outFilm.targetEdge = input.targetEdge;
    std::vector<V3> outNormals = baseNormals;
    std::vector<double> outOptH = baseOptH;

    std::unordered_map<uint64_t, int> cutCache;
    auto getCutVertex = [&](int a, int b) -> int {
        uint64_t key = deform::edgeKey(a, b);
        auto it = cutCache.find(key);
        if (it != cutCache.end()) return it->second;
        int lo = a < b ? a : b;
        int hi = a < b ? b : a;
        double tLo = arrival[lo], tHi = arrival[hi];
        double denom = tHi - tLo;
        double alpha = std::abs(denom) > 1e-30 ? (tCut - tLo) / denom : 0.5;
        // Clamp away from exact endpoints to prevent zero-length segments and degree-4 pinches.
        alpha = std::max(1e-5, std::min(1.0 - 1e-5, alpha));
        int idx = int(outFilm.verts.size());
        outFilm.verts.push_back(outFilm.verts[lo] * (1.0 - alpha) + outFilm.verts[hi] * alpha);
        outFilm.vel.push_back(V3{});
        outNormals.push_back(deform::normalized(baseNormals[lo] * (1.0 - alpha) + baseNormals[hi] * alpha));
        outOptH.push_back(baseOptH[lo] * (1.0 - alpha) + baseOptH[hi] * alpha);
        cutCache.emplace(key, idx);
        return idx;
    };

    double retainedAreaM2 = 0.0, retainedVolM3 = 0.0, retainedSoap = 0.0;
    double removedAreaM2 = 0.0, removedVolM3 = 0.0, removedSoap = 0.0;
    std::vector<std::pair<int, int>> boundarySegs;

    outFilm.tris.reserve(input.tris.size());
    for (const auto& t : input.tris) {
        int v[3] = {t.v[0], t.v[1], t.v[2]};
        bool kept[3] = {arrival[v[0]] > tCut, arrival[v[1]] > tCut, arrival[v[2]] > tCut};
        int nKept = int(kept[0]) + int(kept[1]) + int(kept[2]);

        if (nKept == 0) {
            double aM2 = deform::triArea(input, t) * R2;
            removedAreaM2 += aM2;
            removedVolM3 += aM2 * t.h;
            removedSoap += aM2 * t.g;
        } else if (nKept == 3) {
            double aM2 = deform::triArea(input, t) * R2;
            retainedAreaM2 += aM2;
            retainedVolM3 += aM2 * t.h;
            retainedSoap += aM2 * t.g;
            outFilm.tris.push_back(t);
        } else if (nKept == 1) {
            int k = kept[0] ? 0 : (kept[1] ? 1 : 2);
            int vA = v[k];              // kept
            int vB = v[(k + 1) % 3];    // removed
            int vC = v[(k + 2) % 3];    // removed
            int cAB = getCutVertex(vA, vB);
            int cCA = getCutVertex(vC, vA);

            Tri s0{{vA, cAB, cCA}, t.h, t.g};
            outFilm.tris.push_back(s0);
            double aSurv = deform::triAreaPts(outFilm.verts[vA], outFilm.verts[cAB], outFilm.verts[cCA]) * R2;
            // Sum removed sub-triangles directly to avoid subtracting nearly equal totals.
            double aRem = (deform::triAreaPts(outFilm.verts[cAB], outFilm.verts[vB], outFilm.verts[vC])
                         + deform::triAreaPts(outFilm.verts[cAB], outFilm.verts[vC], outFilm.verts[cCA])) * R2;
            retainedAreaM2 += aSurv;
            retainedVolM3 += aSurv * t.h;
            retainedSoap += aSurv * t.g;
            removedAreaM2 += aRem;
            removedVolM3 += aRem * t.h;
            removedSoap += aRem * t.g;
            boundarySegs.push_back({cAB, cCA});
        } else { // nKept == 2
            int k = !kept[0] ? 0 : (!kept[1] ? 1 : 2);
            int vA = v[k];              // removed
            int vB = v[(k + 1) % 3];    // kept
            int vC = v[(k + 2) % 3];    // kept
            int cAB = getCutVertex(vA, vB);
            int cCA = getCutVertex(vC, vA);

            Tri s0{{cAB, vB, vC}, t.h, t.g};
            Tri s1{{cAB, vC, cCA}, t.h, t.g};
            outFilm.tris.push_back(s0);
            outFilm.tris.push_back(s1);
            double aSurv = (deform::triAreaPts(outFilm.verts[cAB], outFilm.verts[vB], outFilm.verts[vC])
                          + deform::triAreaPts(outFilm.verts[cAB], outFilm.verts[vC], outFilm.verts[cCA])) * R2;
            double aRem = deform::triAreaPts(outFilm.verts[vA], outFilm.verts[cAB], outFilm.verts[cCA]) * R2;
            retainedAreaM2 += aSurv;
            retainedVolM3 += aSurv * t.h;
            retainedSoap += aSurv * t.g;
            removedAreaM2 += aRem;
            removedVolM3 += aRem * t.h;
            removedSoap += aRem * t.g;
            boundarySegs.push_back({cCA, cAB});
        }
    }

    if (outFilm.tris.size() < 4)
        throw std::runtime_error("Rupture swept nearly the entire bubble; reduce CS184_FILM_RUPTURE_MS");

    // Compact surviving mesh vertices while preserving normals and optical thickness.
    std::vector<int> remap(outFilm.verts.size(), -1);
    std::vector<V3> newVerts, newVel, newNorms;
    std::vector<double> newOptH;
    newVerts.reserve(outFilm.verts.size());
    newVel.reserve(outFilm.verts.size());
    newNorms.reserve(outFilm.verts.size());
    newOptH.reserve(outFilm.verts.size());
    for (auto& t : outFilm.tris) {
        for (int k = 0; k < 3; ++k) {
            int old = t.v[k];
            if (remap[old] < 0) {
                remap[old] = int(newVerts.size());
                newVerts.push_back(outFilm.verts[old]);
                newVel.push_back(outFilm.vel[old]);
                newNorms.push_back(outNormals[old]);
                newOptH.push_back(outOptH[old]);
            }
            t.v[k] = remap[old];
        }
    }
    for (auto& seg : boundarySegs) {
        seg.first = remap[seg.first];
        seg.second = remap[seg.second];
    }
    outFilm.verts.swap(newVerts);
    outFilm.vel.swap(newVel);
    outNormals.swap(newNorms);
    outOptH.swap(newOptH);

    // Extract and validate boundary loop(s).
    double perimeterM = 0.0;
    double sumRimVolM3 = 0.0, sumRimSoap = 0.0;
    RimMesh rim;
    double rimRadiusM = 0.0;
    double rimTubeVolM3 = 0.0;
    double tubeVolErr = 0.0;
    double geodesicM = 0.0;
    int boundaryCount = 0;
    int loopCount = 0;

    if (p.multiLoop) {
        auto loops = extractAndValidateBoundaryLoops(outFilm, boundarySegs, R, perimeterM);
        std::vector<std::pair<int, int>> segs;
        segs.reserve(boundarySegs.size());
        for (const auto& lp : loops) {
            const size_t M = lp.size();
            for (size_t i = 0; i < M; ++i) {
                segs.push_back({lp[i], lp[(i + 1) % M]});
            }
        }
        // Allocate uniformly mixed rim inventory across all segments by arc length.
        for (const auto& seg : segs) {
            double segLen = deform::norm(outFilm.verts[seg.second] - outFilm.verts[seg.first]) * R;
            double frac = segLen / perimeterM;
            sumRimVolM3 += removedVolM3 * frac;
            sumRimSoap += removedSoap * frac;
        }
        if (buildRim) {
            rim = buildRimTubes(outFilm, outNormals, loops, sumRimVolM3, perimeterM, R);
            rimRadiusM = rim.radiusPhys;
            rimTubeVolM3 = rim.tubeVolumePhys;
            tubeVolErr = sumRimVolM3 > 0.0 ? (rim.tubeVolumePhys - sumRimVolM3) / sumRimVolM3 : 0.0;
        } else if (sumRimVolM3 > 0.0 && perimeterM > 0.0) {
            rimRadiusM = std::sqrt(sumRimVolM3 / (kPi * perimeterM));
            rimTubeVolM3 = kPi * rimRadiusM * rimRadiusM * perimeterM;
        }
        boundaryCount = int(segs.size());
        loopCount = int(loops.size());
        res.loops = std::move(loops);
        res.segs = std::move(segs);
    } else {
        auto loop = extractAndValidateBoundaryLoop(outFilm, boundarySegs, R, perimeterM);

        // Allocate uniformly mixed rim inventory across loop segments by arc length
        // and sum back independently to verify conservation.
        for (size_t i = 0; i < loop.size(); ++i) {
            double segLen = deform::norm(outFilm.verts[loop[(i + 1) % loop.size()]] - outFilm.verts[loop[i]]) * R;
            double frac = segLen / perimeterM;
            sumRimVolM3 += removedVolM3 * frac;
            sumRimSoap += removedSoap * frac;
        }

        // Build continuous closed tube around the boundary loop when requested.
        if (buildRim) {
            rim = buildRimTube(outFilm, outNormals, loop, sumRimVolM3, perimeterM, R);
            rimRadiusM = rim.radiusPhys;
            rimTubeVolM3 = rim.tubeVolumePhys;
            tubeVolErr = sumRimVolM3 > 0.0 ? (rim.tubeVolumePhys - sumRimVolM3) / sumRimVolM3 : 0.0;
        } else if (sumRimVolM3 > 0.0 && perimeterM > 0.0) {
            rimRadiusM = std::sqrt(sumRimVolM3 / (kPi * perimeterM));
            rimTubeVolM3 = kPi * rimRadiusM * rimRadiusM * perimeterM;
        }

        // Equivalent geodesic distance on a sphere of radius R from measured missing area.
        double cosArg = 1.0 - removedAreaM2 / (2.0 * kPi * R2);
        cosArg = std::max(-1.0, std::min(1.0, cosArg));
        geodesicM = R * std::acos(cosArg);

        boundaryCount = int(loop.size());
        loopCount = 1;
        std::vector<std::pair<int, int>> segs;
        segs.reserve(loop.size());
        for (size_t i = 0; i < loop.size(); ++i) {
            segs.push_back({loop[i], loop[(i + 1) % loop.size()]});
        }
        res.segs = std::move(segs);
        res.loops.push_back(loop);
        res.loop = std::move(loop);
    }

    double liquidErr = initVolM3 > 0.0 ? ((retainedVolM3 + sumRimVolM3) - initVolM3) / initVolM3 : 0.0;
    double soapErr = initSoap > 0.0 ? ((retainedSoap + sumRimSoap) - initSoap) / initSoap : 0.0;

    res.film = std::move(outFilm);
    res.filmNormals = std::move(outNormals);
    res.filmOptH = std::move(outOptH);
    res.rim = std::move(rim);
    res.stats.boundaryVerts = boundaryCount;
    res.stats.boundarySegs = boundaryCount;
    res.stats.boundaryLoops = loopCount;
    res.stats.filmFaces = int(res.film.tris.size());
    res.stats.rimFaces = int(res.rim.tris.size());
    res.stats.removedAreaM2 = removedAreaM2;
    res.stats.perimeterM = perimeterM;
    res.stats.geodesicM = geodesicM;
    res.stats.rimRadiusM = rimRadiusM;
    res.stats.retainedVolM3 = retainedVolM3;
    res.stats.rimVolM3 = sumRimVolM3;
    res.stats.rimTubeVolM3 = rimTubeVolM3;
    res.stats.rimMassKg = kLiquidDensity * sumRimVolM3;
    res.stats.retainedSoap = retainedSoap;
    res.stats.rimSoap = sumRimSoap;
    res.stats.liquidErr = liquidErr;
    res.stats.soapErr = soapErr;
    res.stats.tubeVolErr = tubeVolErr;
    res.stats.ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tStart).count();
    return res;
}

} // namespace rupture
} // namespace film
