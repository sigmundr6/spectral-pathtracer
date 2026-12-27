#pragma once
#include "rupture.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace film {
namespace refine {

using deform::V3;
using deform::Mesh;
using deform::Tri;

constexpr int kMaxLevel = 4;
constexpr int kMaxTris = 200000;
constexpr double kPatchFactor = 2.5;
constexpr double kConservationTol = 1e-10;

struct Stats {
    int level = 0;
    int seedIdx = -1;
    int valence = 0;
    int vertsBefore = 0;
    int vertsAfter = 0;
    int facesBefore = 0;
    int facesAfter = 0;
    double patchRadiusM = 0.0;
    double firstRingM = 0.0;
    double areaErr = 0.0;
    double volErr = 0.0;
    double liquidErr = 0.0;
    double soapErr = 0.0;
};

struct Result {
    Mesh mesh;
    Stats stats;
};

// Deterministically refine triangles within a fixed Euclidean patch around the
// rupture seed vertex without moving or reindexing the seed. Midpoints stay on
// flat parent edges, children inherit parent (h, g), and optional smooth shading
// arrays (shadeN, shadeH) are interpolated from the original mesh.
inline Result apply(const Mesh& input, V3 seedDir, double radiusM, int level) {
    if (level < 0 || level > kMaxLevel) {
        throw std::runtime_error(
            "Invalid CS184_FILM_RUPTURE_REFINE level " + std::to_string(level)
            + "; expected integer in [0, " + std::to_string(kMaxLevel) + "]");
    }
    if (input.verts.empty() || input.tris.empty())
        throw std::runtime_error("Refinement requires a non-empty closed bubble mesh");
    if (!(radiusM > 0.0) || !std::isfinite(radiusM))
        throw std::runtime_error("Refinement requires a finite positive bubble radius");
    if (!input.vel.empty() && input.vel.size() != input.verts.size())
        throw std::runtime_error("Refinement received mismatched vertex velocity array size");
    if (int(input.tris.size()) > kMaxTris) {
        throw std::runtime_error(
            "Refinement input exceeds triangle limit (" + std::to_string(kMaxTris)
            + "); reduce CS184_FILM_DEFORM_SUBDIV or CS184_FILM_RUPTURE_REFINE");
    }

    int edgeCount = 0;
    if (deform::countNonManifoldEdges(input, &edgeCount) != 0)
        throw std::runtime_error("Refinement requires a closed 2-manifold input mesh");

    const int seedIdx = rupture::selectSeedVertex(input, seedDir);
    const V3 seedPos = input.verts[seedIdx];

    // Measure seed valence and longest seed-incident edge on the original mesh.
    std::unordered_set<int> origNbrs;
    double maxSeedEdge = 0.0;
    for (const auto& t : input.tris) {
        for (int e = 0; e < 3; ++e) {
            int a = t.v[e];
            int b = t.v[(e + 1) % 3];
            if (a == seedIdx) {
                origNbrs.insert(b);
                maxSeedEdge = (std::max)(maxSeedEdge, deform::norm(input.verts[b] - seedPos));
            } else if (b == seedIdx) {
                origNbrs.insert(a);
                maxSeedEdge = (std::max)(maxSeedEdge, deform::norm(input.verts[a] - seedPos));
            }
        }
    }
    if (origNbrs.empty() || !(maxSeedEdge > 0.0) || !std::isfinite(maxSeedEdge))
        throw std::runtime_error("Refinement could not compute valid seed edge lengths");

    const double patchRadius = kPatchFactor * maxSeedEdge;

    double origArea = 0.0;
    double origLiquid = 0.0;
    double origSoap = 0.0;
    deform::totalMass(input, origLiquid, origSoap, origArea);
    const double origVol = deform::signedVolume(input);

    Result out;
    out.stats.level = level;
    out.stats.seedIdx = seedIdx;
    out.stats.valence = int(origNbrs.size());
    out.stats.vertsBefore = int(input.verts.size());
    out.stats.facesBefore = int(input.tris.size());
    out.stats.patchRadiusM = patchRadius * radiusM;

    Mesh cur;
    cur.verts = input.verts;
    cur.vel = input.vel.empty() ? std::vector<V3>(input.verts.size(), V3{}) : input.vel;
    cur.tris = input.tris;
    cur.targetVolume = input.targetVolume;
    cur.targetEdge = input.targetEdge;

    if (level == 0) {
        cur.shadeN.clear();
        cur.shadeH.clear();
        cur.seedFanH.clear();
        out.stats.vertsAfter = int(cur.verts.size());
        out.stats.facesAfter = int(cur.tris.size());
        out.stats.firstRingM = maxSeedEdge * radiusM;
        out.mesh = std::move(cur);
        return out;
    }

    cur.shadeN = deform::vertexNormals(input);
    cur.shadeH = deform::vertexThickness(input);

    // Flag original (level 0) facets incident to the seed; children inherit the flag.
    std::vector<uint8_t> triInSeedFan(cur.tris.size(), 0);
    for (size_t fi = 0; fi < cur.tris.size(); ++fi) {
        const auto& t = cur.tris[fi];
        if (t.v[0] == seedIdx || t.v[1] == seedIdx || t.v[2] == seedIdx)
            triInSeedFan[fi] = 1;
    }

    for (int lv = 0; lv < level; ++lv) {
        std::unordered_map<uint64_t, int> splitMap;
        splitMap.reserve(cur.tris.size());

        // Mark all three edges of every triangle with a vertex closer than D to the seed.
        for (const auto& t : cur.tris) {
            bool marked = false;
            for (int k = 0; k < 3; ++k) {
                if (deform::norm(cur.verts[t.v[k]] - seedPos) < patchRadius) {
                    marked = true;
                    break;
                }
            }
            if (marked) {
                splitMap.emplace(deform::edgeKey(t.v[0], t.v[1]), -1);
                splitMap.emplace(deform::edgeKey(t.v[1], t.v[2]), -1);
                splitMap.emplace(deform::edgeKey(t.v[2], t.v[0]), -1);
            }
        }

        if (splitMap.empty()) break;

        auto getOrCreateMid = [&](int a, int b) -> int {
            uint64_t key = deform::edgeKey(a, b);
            auto it = splitMap.find(key);
            if (it == splitMap.end()) return -1;
            if (it->second >= 0) return it->second;
            int lo = a < b ? a : b;
            int hi = a < b ? b : a;
            int idx = int(cur.verts.size());
            cur.verts.push_back((cur.verts[lo] + cur.verts[hi]) * 0.5);
            cur.vel.push_back((cur.vel[lo] + cur.vel[hi]) * 0.5);
            cur.shadeN.push_back(deform::normalized(cur.shadeN[lo] + cur.shadeN[hi]));
            cur.shadeH.push_back((cur.shadeH[lo] + cur.shadeH[hi]) * 0.5);
            it->second = idx;
            return idx;
        };

        std::vector<Tri> nextTris;
        nextTris.reserve(cur.tris.size() + splitMap.size() * 2);
        std::vector<uint8_t> nextInSeedFan;
        nextInSeedFan.reserve(cur.tris.size() + splitMap.size() * 2);

        auto emitTri = [&](int i0, int i1, int i2, double h, double g, uint8_t inFan) {
            if (int(nextTris.size()) >= kMaxTris) {
                throw std::runtime_error(
                    "Refinement exceeded maximum triangle count (" + std::to_string(kMaxTris)
                    + "); reduce CS184_FILM_RUPTURE_REFINE or CS184_FILM_DEFORM_SUBDIV");
            }
            double a = deform::triAreaPts(cur.verts[i0], cur.verts[i1], cur.verts[i2]);
            if (!(a > 1e-24) || !std::isfinite(a)) {
                throw std::runtime_error(
                    "Refinement produced a degenerate child triangle at level " + std::to_string(lv + 1)
                    + "; reduce CS184_FILM_RUPTURE_REFINE");
            }
            nextTris.push_back(Tri{{i0, i1, i2}, h, g});
            nextInSeedFan.push_back(inFan);
        };

        // Iterate triangles in index order and append midpoints in first-use order.
        for (size_t fi = 0; fi < cur.tris.size(); ++fi) {
            const auto& t = cur.tris[fi];
            const uint8_t inFan = triInSeedFan[fi];
            int v0 = t.v[0], v1 = t.v[1], v2 = t.v[2];
            int m01 = getOrCreateMid(v0, v1);
            int m12 = getOrCreateMid(v1, v2);
            int m20 = getOrCreateMid(v2, v0);
            int nSplit = (m01 >= 0 ? 1 : 0) + (m12 >= 0 ? 1 : 0) + (m20 >= 0 ? 1 : 0);

            if (nSplit == 0) {
                emitTri(v0, v1, v2, t.h, t.g, inFan);
            } else if (nSplit == 1) {
                int a, b, c, m;
                if (m01 >= 0) { a = v0; b = v1; c = v2; m = m01; }
                else if (m12 >= 0) { a = v1; b = v2; c = v0; m = m12; }
                else { a = v2; b = v0; c = v1; m = m20; }
                emitTri(a, m, c, t.h, t.g, inFan);
                emitTri(m, b, c, t.h, t.g, inFan);
            } else if (nSplit == 2) {
                int a, b, c, mAB, mCA;
                if (m12 < 0) { a = v0; b = v1; c = v2; mAB = m01; mCA = m20; }
                else if (m20 < 0) { a = v1; b = v2; c = v0; mAB = m12; mCA = m01; }
                else { a = v2; b = v0; c = v1; mAB = m20; mCA = m12; }
                emitTri(a, mAB, mCA, t.h, t.g, inFan);
                if (deform::norm2(cur.verts[b] - cur.verts[mCA]) < deform::norm2(cur.verts[mAB] - cur.verts[c])) {
                    emitTri(mAB, b, mCA, t.h, t.g, inFan);
                    emitTri(b, c, mCA, t.h, t.g, inFan);
                } else {
                    emitTri(mAB, b, c, t.h, t.g, inFan);
                    emitTri(mAB, c, mCA, t.h, t.g, inFan);
                }
            } else {
                emitTri(v0, m01, m20, t.h, t.g, inFan);
                emitTri(m01, v1, m12, t.h, t.g, inFan);
                emitTri(m20, m12, v2, t.h, t.g, inFan);
                emitTri(m01, m12, m20, t.h, t.g, inFan);
            }
        }

        cur.tris.swap(nextTris);
        triInSeedFan.swap(nextInSeedFan);
    }

    // Record exact-start thickness for every vertex lying on a flagged seed-fan facet.
    cur.seedFanH.assign(cur.verts.size(), 0.0);
    for (size_t fi = 0; fi < cur.tris.size(); ++fi) {
        if (!triInSeedFan[fi]) continue;
        const auto& t = cur.tris[fi];
        for (int k = 0; k < 3; ++k) {
            int vi = t.v[k];
            cur.seedFanH[vi] = (std::max)(cur.seedFanH[vi], t.h);
        }
    }

    int afterEdges = 0;
    if (deform::countNonManifoldEdges(cur, &afterEdges) != 0)
        throw std::runtime_error("Refinement produced a non-manifold or open mesh");

    // Measure final seed valence and longest seed-incident edge.
    std::unordered_set<int> finalNbrs;
    double finalMaxSeedEdge = 0.0;
    for (const auto& t : cur.tris) {
        for (int e = 0; e < 3; ++e) {
            int a = t.v[e];
            int b = t.v[(e + 1) % 3];
            if (a == seedIdx) {
                finalNbrs.insert(b);
                finalMaxSeedEdge = (std::max)(finalMaxSeedEdge, deform::norm(cur.verts[b] - cur.verts[seedIdx]));
            } else if (b == seedIdx) {
                finalNbrs.insert(a);
                finalMaxSeedEdge = (std::max)(finalMaxSeedEdge, deform::norm(cur.verts[a] - cur.verts[seedIdx]));
            }
        }
    }

    double finalArea = 0.0;
    double finalLiquid = 0.0;
    double finalSoap = 0.0;
    deform::totalMass(cur, finalLiquid, finalSoap, finalArea);
    const double finalVol = deform::signedVolume(cur);

    auto relErr = [](double got, double ref) {
        double denom = (std::max)(std::abs(ref), 1e-30);
        return (got - ref) / denom;
    };

    const double areaErr = relErr(finalArea, origArea);
    const double volErr = relErr(finalVol, origVol);
    const double liquidErr = relErr(finalLiquid, origLiquid);
    const double soapErr = relErr(finalSoap, origSoap);

    if (!std::isfinite(areaErr) || std::abs(areaErr) > kConservationTol
        || !std::isfinite(volErr) || std::abs(volErr) > kConservationTol
        || !std::isfinite(liquidErr) || std::abs(liquidErr) > kConservationTol
        || !std::isfinite(soapErr) || std::abs(soapErr) > kConservationTol) {
        throw std::runtime_error(
            "Refinement conservation error exceeded 1e-10 (area=" + std::to_string(areaErr)
            + ", vol=" + std::to_string(volErr)
            + ", liquid=" + std::to_string(liquidErr)
            + ", soap=" + std::to_string(soapErr) + ")");
    }

    out.stats.valence = int(finalNbrs.size());
    out.stats.vertsAfter = int(cur.verts.size());
    out.stats.facesAfter = int(cur.tris.size());
    out.stats.firstRingM = finalMaxSeedEdge * radiusM;
    out.stats.areaErr = areaErr;
    out.stats.volErr = volErr;
    out.stats.liquidErr = liquidErr;
    out.stats.soapErr = soapErr;
    out.mesh = std::move(cur);
    return out;
}

} // namespace refine
} // namespace film
