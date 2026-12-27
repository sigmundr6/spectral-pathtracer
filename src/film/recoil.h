#pragma once
#include "droplets.h"
#include "air.h"
#include "vent.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace film {
namespace recoil {

using deform::V3;
using deform::Mesh;
using deform::kLiquidDensity;

// Default finite-difference step for local attached first-moment derivative Qdot (s).
constexpr double kDefaultQdotStepS = 1e-6;

struct EventRecord {
    int tick = 0;
    double birthS = 0.0;
    int countN = 0;
    double oldMassKg = 0.0;
    double newMassKg = 0.0;
    V3 XbM{};
    V3 UbMs{};
    double jumpXM = 0.0;
    double jumpUMs = 0.0;
};

struct Stats {
    bool active = false;
    double timeS = 0.0;
    double totalMassKg = 0.0;
    double attachedMassKg = 0.0;
    double detachedMassKg = 0.0;
    double filmMassKg = 0.0;
    double rimMassKg = 0.0;
    double vCharMs = 0.0;
    V3 XM{};
    V3 UMs{};
    V3 Q0KgM{};
    V3 QKgM{};
    V3 QdotKgMs{};
    V3 attachedMomKgMs{};
    V3 detachedMomKgMs{};
    V3 targetMomKgMs{};
    V3 totalMomKgMs{};
    V3 targetFKgM{};
    V3 totalFKgM{};
    double momErrAbs = 0.0;
    double momErrNorm = 0.0;
    double fErrAbs = 0.0;
    double fErrNorm = 0.0;
    double qdotDtS = 0.0;
    std::string qdotStencil = "zero";
};

struct Result {
    std::vector<EventRecord> events;
    Stats stats;
};

inline bool isFiniteV3(V3 p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

// Compute original total liquid mass M (kg) and initial first moment Q0 (kg*m)
// directly from the pre-cut mesh triangles using conserved face thickness h.
inline void computeInitialMoment(const Mesh& preState, double radiusM,
                                 double& outMassKg, V3& outQ0KgM) {
    if (!(radiusM > 0.0) || !std::isfinite(radiusM))
        throw std::runtime_error("Recoil requires a finite positive bubble radius");
    const double R2 = radiusM * radiusM;
    double M = 0.0;
    V3 Q0{};
    for (const auto& t : preState.tris) {
        const V3& p0 = preState.verts[t.v[0]];
        const V3& p1 = preState.verts[t.v[1]];
        const V3& p2 = preState.verts[t.v[2]];
        double aM2 = deform::triAreaPts(p0, p1, p2) * R2;
        if (!(aM2 > 0.0) || !std::isfinite(aM2))
            throw std::runtime_error("Recoil encountered invalid pre-cut triangle area");
        if (!(t.h > 0.0) || !std::isfinite(t.h))
            throw std::runtime_error("Recoil encountered invalid pre-cut face thickness");
        double dm = kLiquidDensity * aM2 * t.h;
        V3 centroidM = ((p0 + p1 + p2) / 3.0) * radiusM;
        M += dm;
        Q0 = Q0 + centroidM * dm;
    }
    if (!(M > 0.0) || !std::isfinite(M) || !isFiniteV3(Q0))
        throw std::runtime_error("Recoil computed invalid initial liquid mass or first moment");
    outMassKg = M;
    outQ0KgM = Q0;
}

struct QSample {
    V3 Q{};
    double filmMassKg = 0.0;
    double rimMassKg = 0.0;
};

// Evaluate local attached liquid first moment Q(t, D) in kg*m at time tSec (s)
// holding cumulative already-shed mass D (kg) fixed. Uses rupture::apply with
// buildRim=false and the cached arrival-time field so raw swept mass is exact
// and never double-deducted.
inline QSample evalQ(const Mesh& preState,
                     const rupture::Params& baseCfg,
                     const std::vector<double>& arrival,
                     double tSec,
                     double shedMassKg,
                     double M,
                     const V3& Q0) {
    if (!(tSec >= 0.0) || !std::isfinite(tSec))
        throw std::runtime_error("Recoil received invalid query time");
    if (!(shedMassKg >= 0.0) || !std::isfinite(shedMassKg))
        throw std::runtime_error("Recoil received invalid shed mass");

    QSample out;
    if (tSec == 0.0) {
        if (shedMassKg > 0.0)
            throw std::runtime_error("Recoil cannot have shed mass at t=0");
        out.Q = Q0;
        out.filmMassKg = M;
        out.rimMassKg = 0.0;
        return out;
    }

    rupture::Params cfg = baseCfg;
    cfg.elapsedMs = tSec * 1e3;
    rupture::Result rr = rupture::apply(preState, cfg, &arrival, /*buildRim=*/false);

    const double R = cfg.radius;
    const double R2 = R * R;

    // 1. Surviving film first moment using conserved face thickness.
    double filmMass = 0.0;
    V3 Qfilm{};
    for (const auto& t : rr.film.tris) {
        const V3& p0 = rr.film.verts[t.v[0]];
        const V3& p1 = rr.film.verts[t.v[1]];
        const V3& p2 = rr.film.verts[t.v[2]];
        double aM2 = deform::triAreaPts(p0, p1, p2) * R2;
        double dm = kLiquidDensity * aM2 * t.h;
        V3 centroidM = ((p0 + p1 + p2) / 3.0) * R;
        filmMass += dm;
        Qfilm = Qfilm + centroidM * dm;
    }

    // 2. Attached rim first moment using arc-length-weighted segment midpoints.
    double rawRimMass = kLiquidDensity * rr.stats.rimVolM3;
    double rimMass = rawRimMass - shedMassKg;
    const double tol = 1e-12 * std::max(M, 1e-30);
    if (!std::isfinite(rawRimMass) || !std::isfinite(rimMass) || rimMass < -tol)
        throw std::runtime_error("Recoil encountered negative attached rim mass");
    if (rimMass < 0.0) rimMass = 0.0;

    V3 Qrim{};
    if (!rr.loop.empty() && rimMass > 0.0) {
        if (rr.loop.size() < 3)
            throw std::runtime_error("Recoil encountered degenerate boundary loop");
        double perimeter = 0.0;
        V3 weightedMid{};
        const size_t nLoop = rr.loop.size();
        for (size_t i = 0; i < nLoop; ++i) {
            V3 a = rr.film.verts[rr.loop[i]] * R;
            V3 b = rr.film.verts[rr.loop[(i + 1) % nLoop]] * R;
            double len = deform::norm(b - a);
            if (!(len > 0.0) || !std::isfinite(len))
                throw std::runtime_error("Recoil encountered zero-length rim segment");
            weightedMid = weightedMid + (a + b) * (0.5 * len);
            perimeter += len;
        }
        if (!(perimeter > 0.0) || !std::isfinite(perimeter))
            throw std::runtime_error("Recoil encountered non-positive rim perimeter");
        V3 rimCenter = weightedMid / perimeter;
        Qrim = rimCenter * rimMass;
    }

    out.Q = Qfilm + Qrim;
    out.filmMassKg = filmMass;
    out.rimMassKg = rimMass;
    if (!isFiniteV3(out.Q) || !std::isfinite(out.filmMassKg) || !std::isfinite(out.rimMassKg))
        throw std::runtime_error("Recoil computed non-finite local first moment");
    return out;
}

// Compute Q(t, D) and its time derivative Qdot(t, D) at fixed shed mass D.
// Away from births (preferForward == false), uses a 2nd-order backward stencil
// (BDF2) bounded by (t - tLower), falling back to forward if too close to tLower.
// At births (preferForward == true), uses a post-event forward stencil with D fixed
// so no finite difference crosses a discrete mass jump.
inline QSample evalQAndDot(const Mesh& preState,
                           const rupture::Params& baseCfg,
                           const std::vector<double>& arrival,
                           double maxArrivalS,
                           double tSec,
                           double tLowerS,
                           double shedMassKg,
                           double M,
                           const V3& Q0,
                           bool preferForward,
                           V3& outQdot,
                           double& outDtS,
                           std::string& outStencil) {
    QSample cur = evalQ(preState, baseCfg, arrival, tSec, shedMassKg, M, Q0);
    const double tUpperSafe = maxArrivalS - std::max(1e-7, 1e-4 * maxArrivalS);
    const double fwdSpan = std::max(0.0, tUpperSafe - tSec);
    const double bwdSpan = std::max(0.0, tSec - tLowerS);

    auto doForward = [&]() -> bool {
        double dt2 = std::min(kDefaultQdotStepS, 0.25 * fwdSpan);
        if (dt2 > 1e-11) {
            QSample q1 = evalQ(preState, baseCfg, arrival, tSec + dt2, shedMassKg, M, Q0);
            QSample q2 = evalQ(preState, baseCfg, arrival, tSec + 2.0 * dt2, shedMassKg, M, Q0);
            outQdot = (cur.Q * -3.0 + q1.Q * 4.0 - q2.Q) / (2.0 * dt2);
            outDtS = dt2;
            outStencil = "fwd2";
            return isFiniteV3(outQdot);
        }
        double dt1 = std::min(kDefaultQdotStepS, 0.5 * fwdSpan);
        if (dt1 > 1e-12) {
            QSample q1 = evalQ(preState, baseCfg, arrival, tSec + dt1, shedMassKg, M, Q0);
            outQdot = (q1.Q - cur.Q) / dt1;
            outDtS = dt1;
            outStencil = "fwd1";
            return isFiniteV3(outQdot);
        }
        return false;
    };

    auto doBackward = [&]() -> bool {
        double dt2 = std::min(kDefaultQdotStepS, 0.25 * bwdSpan);
        if (dt2 > 1e-11) {
            QSample q1 = evalQ(preState, baseCfg, arrival, tSec - dt2, shedMassKg, M, Q0);
            QSample q2 = evalQ(preState, baseCfg, arrival, tSec - 2.0 * dt2, shedMassKg, M, Q0);
            outQdot = (cur.Q * 3.0 - q1.Q * 4.0 + q2.Q) / (2.0 * dt2);
            outDtS = dt2;
            outStencil = "bwd2";
            return isFiniteV3(outQdot);
        }
        double dt1 = std::min(kDefaultQdotStepS, 0.5 * bwdSpan);
        if (dt1 > 1e-12) {
            QSample q1 = evalQ(preState, baseCfg, arrival, tSec - dt1, shedMassKg, M, Q0);
            outQdot = (cur.Q - q1.Q) / dt1;
            outDtS = dt1;
            outStencil = "bwd1";
            return isFiniteV3(outQdot);
        }
        return false;
    };

    bool ok = preferForward ? (doForward() || doBackward()) : (doBackward() || doForward());
    if (!ok)
        throw std::runtime_error("Recoil could not form a valid finite-difference stencil for Qdot");
    return cur;
}

// Solve per-bubble free-body translation constraint enforcing exact liquid linear
// momentum and first moment across all cohorts. Updates dr.particles in place
// from birth-relative (yi, wi) states to inertial (x0M, v0Ms, xM, vMs) states.
inline Result apply(const Mesh& preState,
                    const rupture::Params& ruptureCfg,
                    const rupture::Result& rawRupture,
                    droplets::Result& dr,
                    double gravity,
                    int sphereId,
                    const air::Params* airCfg = nullptr,
                    air::Result* airOut = nullptr,
                    const vent::Params* ventCfg = nullptr,
                    vent::Result* ventOut = nullptr) {
    Result res;
    if (!std::isfinite(gravity))
        throw std::runtime_error("Recoil requires finite CS184_FILM_GRAVITY");
    if (!std::isfinite(ruptureCfg.elapsedMs) || ruptureCfg.elapsedMs < 0.0)
        throw std::runtime_error("Recoil requires finite non-negative CS184_FILM_RUPTURE_MS");

    const bool airEnabled = airCfg && airCfg->enabled;
    const bool airActive = airEnabled && air::isActive(*airCfg);
    if (airEnabled) air::validateParams(*airCfg);
    if (airOut) {
        airOut->stats = air::Stats{};
        if (airEnabled) {
            airOut->stats.enabled = true;
            airOut->stats.active = airActive;
            airOut->stats.opening = airCfg->followOpening;
            airOut->stats.densityKgM3 = airCfg->densityKgM3;
            airOut->stats.cA = airCfg->followOpening ? 0.0 : airCfg->cA;
            airOut->stats.cD = airCfg->cD;
            airOut->stats.stepUs = airCfg->stepUs;
        }
    }

    const bool ventEnabled = ventCfg && ventCfg->enabled;
    const bool ventActive = ventEnabled && vent::isActive(*ventCfg);
    vent::State ventState{};
    if (ventEnabled) {
        ventState = vent::initState(*ventCfg, ruptureCfg.radius, ruptureCfg.tension);
    }
    if (ventOut) {
        ventOut->stats = vent::Stats{};
    }

    const double R = ruptureCfg.radius;
    const double tReqS = ruptureCfg.elapsedMs * 1e-3;
    const V3 gVec = {0.0, -gravity, 0.0};

    double M = 0.0;
    V3 Q0{};
    computeInitialMoment(preState, R, M, Q0);

    const double vChar = rawRupture.stats.speedMeanMs;
    if (!(vChar > 0.0) || !std::isfinite(vChar))
        throw std::runtime_error("Recoil requires finite positive characteristic speed");

    res.stats.active = true;
    res.stats.timeS = tReqS;
    res.stats.totalMassKg = M;
    res.stats.vCharMs = vChar;
    res.stats.Q0KgM = Q0;

    // Exact t = 0 state: zero displacement, zero velocity, zero residuals.
    if (tReqS == 0.0) {
        if (!dr.particles.empty())
            throw std::runtime_error("Recoil encountered unexpected droplets at t=0");
        res.stats.attachedMassKg = M;
        res.stats.detachedMassKg = 0.0;
        res.stats.filmMassKg = M;
        res.stats.rimMassKg = 0.0;
        res.stats.QKgM = Q0;
        res.stats.targetFKgM = Q0;
        res.stats.totalFKgM = Q0;
        res.stats.qdotStencil = "zero";
        if (airOut && airEnabled) {
            air::GeometrySample g0 = air::buildGeometry(preState, R, *airCfg, /*needElems=*/false, nullptr, 0.0);
            airOut->stats.areaM2 = g0.areaM2;
            airOut->stats.alphaRad = g0.alphaRad;
            airOut->stats.kAx = g0.kAx;
            airOut->stats.kTr = g0.kTr;
            airOut->stats.A = airActive ? g0.A : air::Mat3{};
        }
        if (ventOut && ventEnabled) {
            vent::fillFinalStats(ventOut->stats, *ventCfg, ventState, 0.0, V3{}, 0.0);
        }
        return res;
    }

    const int seedIdx = rawRupture.stats.seedIdx;
    if (seedIdx < 0 || seedIdx >= int(preState.verts.size()))
        throw std::runtime_error("Recoil received invalid rupture seed vertex index");
    const std::vector<double> arrival = rupture::computeArrivalTimes(
        preState, seedIdx, R, ruptureCfg.tension);
    double maxArrivalS = arrival[0];
    for (double a : arrival) maxArrivalS = (std::max)(maxArrivalS, a);

    const double airUncutAreaM2 = (airEnabled && airCfg->followOpening)
        ? air::computeArea(preState, R)
        : 0.0;

    // Optional air-loading and vent accumulator state (unused when disabled).
    const bool subActive = airActive || ventActive;
    V3 airJ{};
    V3 airB{};
    double airDragWork = 0.0;
    int subSteps = 0;
    double subTimeS = 0.0;
    int nextGridK = 1;
    QSample airCurQ{Q0, M, 0.0};
    double subStepS = 0.0;
    if (airActive && ventActive) {
        subStepS = (std::min)(airCfg->stepUs, ventCfg->stepUs) * 1e-6;
    } else if (airActive) {
        subStepS = airCfg->stepUs * 1e-6;
    } else if (ventActive) {
        subStepS = ventCfg->stepUs * 1e-6;
    }
    const int maxSubSteps = (airActive && ventActive)
        ? (std::min)(air::kMaxSteps, vent::kMaxSteps)
        : (airActive ? air::kMaxSteps : vent::kMaxSteps);

    // Partition particles into chronological cohorts sharing exact tick/birth time.
    std::vector<size_t> oldIndices;
    oldIndices.reserve(dr.particles.size());

    auto advanceSubstepTo = [&](double tTarget, double Dfixed, const QSample* knownEndQ) {
        if (!subActive) return;
        const double mFixed = M - Dfixed;
        if (airActive && (!(mFixed > 0.0) || !std::isfinite(mFixed)))
            throw std::runtime_error("Air integrator encountered non-positive attached mass");
        while (subTimeS < tTarget - 1e-15) {
            double tNext = tTarget;
            while (double(nextGridK) * subStepS <= subTimeS + 1e-15) ++nextGridK;
            const double gridT = double(nextGridK) * subStepS;
            if (gridT < tTarget - 1e-15) {
                tNext = gridT;
            }
            if (subSteps >= maxSubSteps) {
                if (ventActive) {
                    throw std::runtime_error(
                        "Vent/air integration exceeded maximum step budget ("
                        + std::to_string(maxSubSteps)
                        + "). Increase CS184_FILM_VENT_STEP_US/CS184_FILM_AIR_STEP_US or reduce CS184_FILM_RUPTURE_MS.");
                }
                throw std::runtime_error(
                    "Air integration exceeded maximum step budget ("
                    + std::to_string(air::kMaxSteps)
                    + "). Increase CS184_FILM_AIR_STEP_US or reduce CS184_FILM_RUPTURE_MS.");
            }
            const double dt = tNext - subTimeS;
            const double tMid = 0.5 * (subTimeS + tNext);

            if (!airActive) {
                // Vent-only path: skip clipped geometry completely once pressure is depleted.
                V3 sMid{};
                if (!ventState.depleted && tMid > 0.0) {
                    rupture::Params cfgMid = ruptureCfg;
                    cfgMid.elapsedMs = tMid * 1e3;
                    rupture::Result rrMid = rupture::apply(preState, cfgMid, &arrival, /*buildRim=*/false);
                    sMid = vent::computeOrientedArea(rrMid.film, R);
                }
                V3 ventHOld{};
                vent::advanceStep(ventState, *ventCfg, subTimeS, dt, sMid, ventHOld);
                subTimeS = tNext;
                ++subSteps;
                if (std::abs(tNext - gridT) <= 1e-15) ++nextGridK;
                continue;
            }

            QSample qEnd = (knownEndQ && std::abs(tNext - tTarget) <= 1e-15)
                ? *knownEndQ
                : evalQ(preState, ruptureCfg, arrival, tNext, Dfixed, M, Q0);
            const V3 QdotMean = (qEnd.Q - airCurQ.Q) / dt;

            V3 PoldMid{};
            for (size_t oi : oldIndices) {
                const auto& p = dr.particles[oi];
                double u = tMid - p.birthS;
                if (u < -1e-15)
                    throw std::runtime_error("Air integrator encountered negative age for older droplet");
                if (u < 0.0) u = 0.0;
                const V3 vi = p.v0Ms + gVec * u;
                PoldMid = PoldMid + vi * p.massKg;
            }

            const bool needElems = airCfg->cD > 0.0;
            V3 sMid{};
            const air::GeometrySample gMid = air::evalGeometry(
                preState, ruptureCfg, arrival, tMid, *airCfg, needElems,
                ventActive ? &sMid : nullptr, airUncutAreaM2);

            V3 rhsBase = gVec * (M * tMid) + airJ - PoldMid - QdotMean;
            if (ventActive) {
                V3 ventHOld{};
                const V3 K = vent::advanceStep(ventState, *ventCfg, subTimeS, dt, sMid, ventHOld);
                rhsBase = gVec * (M * tMid) + airJ + ventHOld + K * (1.0 / dt) - PoldMid - QdotMean;
            }
            V3 Dmid{};
            const V3 W = air::solveMidpointVelocity(
                gMid, mFixed, dt, rhsBase, M * vChar, *airCfg, Dmid);

            const V3 Jnew = airJ + Dmid * dt;
            const V3 Javg = (airJ + Jnew) * 0.5;
            airB = airB + (Javg - air::matVec(gMid.A, W)) * dt;
            airJ = Jnew;
            airDragWork += deform::dot(Dmid, W) * dt;
            if (!isFiniteV3(airJ) || !isFiniteV3(airB) || !std::isfinite(airDragWork))
                throw std::runtime_error("Air integrator produced non-finite impulse or work");

            subTimeS = tNext;
            airCurQ = qEnd;
            ++subSteps;
            if (std::abs(tNext - gridT) <= 1e-15) ++nextGridK;
        }
    };

    double Dold = 0.0;
    double prevBirthS = 0.0;
    double lastBirthS = 0.0;
    bool hasLastBirth = false;
    QSample lastBirthQ{};
    V3 lastBirthQdot{};
    double lastBirthDtS = 0.0;
    std::string lastBirthStencil;

    size_t idx = 0;
    while (idx < dr.particles.size()) {
        const int cohortTick = dr.particles[idx].tick;
        const double b = dr.particles[idx].birthS;
        if (!std::isfinite(b) || b <= 0.0 || b > tReqS + 1e-12)
            throw std::runtime_error("Recoil encountered particle with out-of-range birth time");
        if (hasLastBirth && b < lastBirthS - 1e-15)
            throw std::runtime_error("Recoil requires particles in chronological cohort order");

        size_t endIdx = idx + 1;
        while (endIdx < dr.particles.size() && dr.particles[endIdx].tick == cohortTick) {
            if (std::abs(dr.particles[endIdx].birthS - b) > 1e-15)
                throw std::runtime_error("Recoil cohort particles have inconsistent birth times");
            ++endIdx;
        }

        // 1. Evaluate all previously born droplets at exact cohort birth time b.
        V3 sumOldMX{};
        V3 sumOldMV{};
        for (size_t oi : oldIndices) {
            const auto& p = dr.particles[oi];
            double u = b - p.birthS;
            if (u < -1e-15)
                throw std::runtime_error("Recoil encountered negative age for older droplet");
            if (u < 0.0) u = 0.0;
            V3 xi = p.x0M + p.v0Ms * u + gVec * (0.5 * u * u);
            V3 vi = p.v0Ms + gVec * u;
            sumOldMX = sumOldMX + xi * p.massKg;
            sumOldMV = sumOldMV + vi * p.massKg;
        }

        // 2. Accumulate new cohort mass and relative birth states (yi, wi).
        double dNew = 0.0;
        V3 sumNewMY{};
        V3 sumNewMW{};
        for (size_t ni = idx; ni < endIdx; ++ni) {
            const auto& p = dr.particles[ni];
            if (!(p.massKg > 0.0) || !std::isfinite(p.massKg))
                throw std::runtime_error("Recoil encountered non-positive droplet mass");
            if (!isFiniteV3(p.x0M) || !isFiniteV3(p.v0Ms))
                throw std::runtime_error("Recoil encountered non-finite relative birth state");
            dNew += p.massKg;
            sumNewMY = sumNewMY + p.x0M * p.massKg;
            sumNewMW = sumNewMW + p.v0Ms * p.massKg;
        }
        const double Dplus = Dold + dNew;
        const double mPre = M - Dold;
        if (!(mPre > 0.0) || !std::isfinite(mPre) || !(M - Dplus > 0.0))
            throw std::runtime_error("Recoil encountered non-positive attached mass during birth");

        // 3. Advance air/vent loading up to birth time b holding Dold fixed (if active).
        advanceSubstepTo(b, Dold, nullptr);

        // Evaluate post-event local Q(b, Dplus) and forward Qdot(b, Dplus).
        V3 QdotB{};
        double dtB = 0.0;
        std::string stencilB;
        QSample Qb = evalQAndDot(preState, ruptureCfg, arrival, maxArrivalS,
                                 b, prevBirthS, Dplus, M, Q0,
                                 /*preferForward=*/true, QdotB, dtB, stencilB);

        const V3 Fb = subActive
            ? (Q0 + gVec * (0.5 * M * b * b)
               + (airActive ? airB : V3{})
               + (ventActive ? ventState.C : V3{}))
            : (Q0 + gVec * (0.5 * M * b * b));
        const V3 Pb = subActive
            ? (gVec * (M * b)
               + (airActive ? airJ : V3{})
               + (ventActive ? ventState.H : V3{}))
            : (gVec * (M * b));

        // Simultaneous linear solve: denominator includes newborns because their
        // inertial states inherit Xb and Ub.
        air::GeometrySample gBirth{};
        if (airActive) {
            gBirth = air::evalGeometry(preState, ruptureCfg, arrival, b, *airCfg,
                                       /*needElems=*/false, nullptr, airUncutAreaM2);
        }
        const V3 Xb = (Fb - sumOldMX - Qb.Q - sumNewMY) / mPre;
        const V3 Ub = airActive
            ? air::solveSPD(air::addDiag(gBirth.A, mPre), Pb - sumOldMV - QdotB - sumNewMW)
            : ((Pb - sumOldMV - QdotB - sumNewMW) / mPre);
        if (!isFiniteV3(Xb) || !isFiniteV3(Ub))
            throw std::runtime_error("Recoil computed non-finite birth-frame translation");

        // Quantify pre-to-post-event jump for diagnostics.
        double jumpX = 0.0, jumpU = 0.0;
        if (b > prevBirthS + 1e-12) {
            V3 QdotPre{};
            double dtPre = 0.0;
            std::string stencilPre;
            QSample Qpre = evalQAndDot(preState, ruptureCfg, arrival, maxArrivalS,
                                       b, prevBirthS, Dold, M, Q0,
                                       /*preferForward=*/false, QdotPre, dtPre, stencilPre);
            const V3 Xpre = (Fb - sumOldMX - Qpre.Q) / mPre;
            const V3 Upre = airActive
                ? air::solveSPD(air::addDiag(gBirth.A, mPre), Pb - sumOldMV - QdotPre)
                : ((Pb - sumOldMV - QdotPre) / mPre);
            if (isFiniteV3(Xpre) && isFiniteV3(Upre)) {
                jumpX = deform::norm(Xb - Xpre);
                jumpU = deform::norm(Ub - Upre);
            }
        }

        // 4. Override each newborn particle with its immutable inertial birth state.
        for (size_t ni = idx; ni < endIdx; ++ni) {
            auto& p = dr.particles[ni];
            const V3 yi = p.x0M;
            const V3 wi = p.v0Ms;
            p.x0M = Xb + yi;
            p.v0Ms = Ub + wi;
            oldIndices.push_back(ni);
        }

        res.events.push_back(EventRecord{
            cohortTick, b, int(endIdx - idx), mPre, dNew, Xb, Ub, jumpX, jumpU
        });

        Dold = Dplus;
        prevBirthS = b;
        lastBirthS = b;
        hasLastBirth = true;
        lastBirthQ = Qb;
        lastBirthQdot = QdotB;
        lastBirthDtS = dtB;
        lastBirthStencil = stencilB;
        if (airActive) airCurQ = Qb;
        idx = endIdx;
    }

    // 5. Evaluate final query time tReqS.
    const double Dfinal = Dold;
    const double mAttached = M - Dfinal;
    if (!(mAttached > 0.0) || !std::isfinite(mAttached))
        throw std::runtime_error("Recoil encountered non-positive attached mass at query time");

    QSample Qcur{};
    V3 QdotCur{};
    double qdotDtS = 0.0;
    std::string qdotStencil;
    const bool atLastBirth = hasLastBirth && std::abs(tReqS - lastBirthS) <= 1e-12;
    if (atLastBirth) {
        // Reuse the exact post-event derivative from the birth solve so diagnostics agree.
        Qcur = lastBirthQ;
        QdotCur = lastBirthQdot;
        qdotDtS = lastBirthDtS;
        qdotStencil = lastBirthStencil;
    } else {
        Qcur = evalQAndDot(preState, ruptureCfg, arrival, maxArrivalS,
                           tReqS, lastBirthS, Dfinal, M, Q0,
                           /*preferForward=*/false, QdotCur, qdotDtS, qdotStencil);
        advanceSubstepTo(tReqS, Dfinal, &Qcur);
    }

    // 6. Ballistically advance every particle to tReqS from its immutable birth state.
    double sumDropM = 0.0;
    V3 sumDropMX{};
    V3 sumDropMV{};
    for (auto& p : dr.particles) {
        double u = tReqS - p.birthS;
        if (u < -1e-12)
            throw std::runtime_error("Recoil encountered particle born after query time");
        if (u < 0.0) u = 0.0;
        p.xM = p.x0M + p.v0Ms * u + gVec * (0.5 * u * u);
        p.vMs = p.v0Ms + gVec * u;
        if (!isFiniteV3(p.xM) || !isFiniteV3(p.vMs))
            throw std::runtime_error("Recoil computed non-finite inertial particle state");
        sumDropM += p.massKg;
        sumDropMX = sumDropMX + p.xM * p.massKg;
        sumDropMV = sumDropMV + p.vMs * p.massKg;
    }

    air::GeometrySample gFinal{};
    V3 AU{};
    V3 dragFinal{};
    const V3 F = subActive
        ? (Q0 + gVec * (0.5 * M * tReqS * tReqS)
           + (airActive ? airB : V3{})
           + (ventActive ? ventState.C : V3{}))
        : (Q0 + gVec * (0.5 * M * tReqS * tReqS));
    const V3 PcombTarget = subActive
        ? (gVec * (M * tReqS)
           + (airActive ? airJ : V3{})
           + (ventActive ? ventState.H : V3{}))
        : (gVec * (M * tReqS));
    const V3 X = (F - sumDropMX - Qcur.Q) / mAttached;
    V3 U{};
    if (airActive) {
        gFinal = air::evalGeometry(preState, ruptureCfg, arrival, tReqS, *airCfg,
                                   airCfg->cD > 0.0, nullptr, airUncutAreaM2);
        U = air::solveSPD(air::addDiag(gFinal.A, mAttached), PcombTarget - sumDropMV - QdotCur);
        AU = air::matVec(gFinal.A, U);
        dragFinal = air::evalDrag(gFinal, U, *airCfg, nullptr);
        if (deform::dot(dragFinal, U) > 1e-24 * (std::max)(1.0, deform::norm(dragFinal) * deform::norm(U)))
            throw std::runtime_error("Air drag violated dissipation invariant at query time");
    } else {
        U = (PcombTarget - sumDropMV - QdotCur) / mAttached;
    }
    const V3 P = airActive ? (PcombTarget - AU) : PcombTarget;
    if (!isFiniteV3(X) || !isFiniteV3(U))
        throw std::runtime_error("Recoil computed non-finite substrate translation or velocity");

    // 7. Recompute totals and absolute/normalized residuals independently.
    const V3 attachedMom = QdotCur + U * mAttached;
    const V3 totalMom = attachedMom + sumDropMV;
    const V3 totalF = (Qcur.Q + X * mAttached) + sumDropMX;

    const double momErrAbs = deform::norm(totalMom - P);
    const double fErrAbs = deform::norm(totalF - F);
    const double momErrNorm = momErrAbs / (M * vChar);
    const double fErrNorm = fErrAbs / (M * R);
    if (!std::isfinite(momErrAbs) || !std::isfinite(momErrNorm)
        || !std::isfinite(fErrAbs) || !std::isfinite(fErrNorm))
        throw std::runtime_error("Recoil computed non-finite conservation residuals");

    const double combErrNorm = deform::norm((totalMom + AU) - PcombTarget) / (M * vChar);
    if (!std::isfinite(combErrNorm))
        throw std::runtime_error("Recoil computed non-finite combined momentum residual");

    if (airOut && airEnabled) {
        if (airActive) {
            airOut->stats.steps = subSteps;
            airOut->stats.areaM2 = gFinal.areaM2;
            airOut->stats.alphaRad = gFinal.alphaRad;
            airOut->stats.kAx = gFinal.kAx;
            airOut->stats.kTr = gFinal.kTr;
            airOut->stats.A = gFinal.A;
            airOut->stats.AUKgMs = AU;
            airOut->stats.dragN = dragFinal;
            airOut->stats.dragWorkJ = airDragWork;
            airOut->stats.JKgMs = airJ;
            airOut->stats.BKgM = airB;
            airOut->stats.momErrNorm = combErrNorm;
        } else {
            const air::GeometrySample gOff = air::evalGeometry(
                preState, ruptureCfg, arrival, tReqS, *airCfg,
                /*needElems=*/false, nullptr, airUncutAreaM2);
            airOut->stats.areaM2 = gOff.areaM2;
            airOut->stats.alphaRad = gOff.alphaRad;
            airOut->stats.kAx = gOff.kAx;
            airOut->stats.kTr = gOff.kTr;
            airOut->stats.momErrNorm = airActive ? combErrNorm : momErrNorm;
        }
    }

    if (ventOut && ventEnabled) {
        const V3 sFinal = vent::computeOrientedArea(rawRupture.film, R);
        vent::fillFinalStats(ventOut->stats, *ventCfg, ventState, tReqS, sFinal,
                             airActive ? combErrNorm : momErrNorm);
    }

    res.stats.attachedMassKg = mAttached;
    res.stats.detachedMassKg = sumDropM;
    res.stats.filmMassKg = Qcur.filmMassKg;
    res.stats.rimMassKg = Qcur.rimMassKg;
    res.stats.XM = X;
    res.stats.UMs = U;
    res.stats.QKgM = Qcur.Q;
    res.stats.QdotKgMs = QdotCur;
    res.stats.attachedMomKgMs = attachedMom;
    res.stats.detachedMomKgMs = sumDropMV;
    res.stats.targetMomKgMs = P;
    res.stats.totalMomKgMs = totalMom;
    res.stats.targetFKgM = F;
    res.stats.totalFKgM = totalF;
    res.stats.momErrAbs = momErrAbs;
    res.stats.momErrNorm = momErrNorm;
    res.stats.fErrAbs = fErrAbs;
    res.stats.fErrNorm = fErrNorm;
    res.stats.qdotDtS = qdotDtS;
    res.stats.qdotStencil = qdotStencil;
    (void)sphereId;
    return res;
}

} // namespace recoil
} // namespace film
