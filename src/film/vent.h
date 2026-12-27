#pragma once
#include "rupture.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace film {
namespace vent {

using deform::V3;
using deform::Mesh;
using deform::kPi;

// Independent internal reference gas constants (SI).
// Intentionally unlinked from CS184_FILM_GAS_DENSITY and CS184_FILM_AIR_DENSITY.
constexpr double kRefGasDensity = 1.2;    // kg/m^3
constexpr double kAmbientPa = 101325.0;   // Pa
constexpr double kGamma = 1.4;            // diatomic air heat capacity ratio
constexpr double kMaxPressureRatio = 0.05;// small q0/p regime bound
constexpr int kMaxSteps = 2048;

struct Params {
    bool enabled = false;
    double cD = 0.65;      // Assumed orifice discharge coefficient, [0.1, 1]
    double scale = 1.0;    // Multiplier on initial Laplace gauge pressure, [0, 2]
    double stepUs = 10.0;  // Deterministic integration step (us), [2, 100]
};

inline bool isActive(const Params& p) {
    return p.enabled && p.scale > 0.0;
}

inline void validateParams(const Params& p) {
    if (!std::isfinite(p.cD) || p.cD < 0.1 || p.cD > 1.0)
        throw std::runtime_error("CS184_FILM_VENT_CD must be finite and in [0.1, 1]");
    if (!std::isfinite(p.scale) || p.scale < 0.0 || p.scale > 2.0)
        throw std::runtime_error("CS184_FILM_VENT_SCALE must be finite and in [0, 2]");
    if (!std::isfinite(p.stepUs) || p.stepUs < 2.0 || p.stepUs > 100.0)
        throw std::runtime_error("CS184_FILM_VENT_STEP_US must be finite and in [2, 100]");
}

inline bool isFiniteV3(V3 p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

// Sum oriented physical triangle area vectors of surviving film using outward winding:
//   S = sum(0.5 * R^2 * cross(b - a, c - a))
// Aperture vector is -S; effective area is norm(S).
inline V3 computeOrientedArea(const Mesh& film, double radiusM) {
    if (!(radiusM > 0.0) || !std::isfinite(radiusM))
        throw std::runtime_error("Vent requires a finite positive bubble radius");
    const double scale = 0.5 * radiusM * radiusM;
    V3 S{};
    for (const auto& t : film.tris) {
        const V3& p0 = film.verts[t.v[0]];
        const V3& p1 = film.verts[t.v[1]];
        const V3& p2 = film.verts[t.v[2]];
        const V3 c = deform::cross(p1 - p0, p2 - p0);
        if (!isFiniteV3(c))
            throw std::runtime_error("Vent encountered non-finite triangle area vector");
        S = S + c * scale;
    }
    if (!isFiniteV3(S))
        throw std::runtime_error("Vent computed non-finite oriented area vector");
    return S;
}

struct State {
    double radiusM = 0.0;
    double volumeM3 = 0.0;
    double q0Pa = 0.0;
    double excessMassKg = 0.0;
    double totalGasMassKg = 0.0;
    double soundCrossingS = 0.0;
    double y = 0.0;                // sqrt(q) in Pa^(1/2)
    double dischargedMassKg = 0.0;
    double depletionS = -1.0;      // sentinel < 0 when not yet depleted
    bool depleted = false;
    V3 H{};                        // accumulated vent impulse (kg*m/s)
    V3 C{};                        // time integral of H (kg*m)
    int steps = 0;
};

inline State initState(const Params& p, double radiusM, double tensionNm) {
    validateParams(p);
    if (!(radiusM > 0.0) || !std::isfinite(radiusM))
        throw std::runtime_error("Vent requires a finite positive bubble rest radius");
    if (!(tensionNm >= 0.0) || !std::isfinite(tensionNm))
        throw std::runtime_error("Vent requires a finite non-negative surface tension");

    State st;
    st.radiusM = radiusM;
    st.volumeM3 = (4.0 / 3.0) * kPi * radiusM * radiusM * radiusM;
    st.q0Pa = p.scale * (4.0 * tensionNm / radiusM);
    if (!std::isfinite(st.q0Pa) || st.q0Pa < 0.0)
        throw std::runtime_error("Vent computed invalid initial gauge pressure q0");
    if (st.q0Pa / kAmbientPa > kMaxPressureRatio) {
        throw std::runtime_error(
            "Vent initial gauge pressure exceeds small q0/p regime limit (q0/p > "
            + std::to_string(kMaxPressureRatio)
            + "). Reduce CS184_FILM_VENT_SCALE, reduce CS184_FILM_TENSION, or increase CS184_FILM_RADIUS_MM.");
    }
    st.excessMassKg = (kRefGasDensity * st.volumeM3 * st.q0Pa) / (kGamma * kAmbientPa);
    st.totalGasMassKg = kRefGasDensity * st.volumeM3;
    const double cSound = std::sqrt((kGamma * kAmbientPa) / kRefGasDensity);
    st.soundCrossingS = radiusM / cSound;
    st.y = std::sqrt(st.q0Pa);
    st.depleted = !(st.y > 0.0);
    if (st.depleted && p.scale > 0.0 && tensionNm == 0.0) {
        st.depletionS = 0.0;
    }
    if (!std::isfinite(st.volumeM3) || !std::isfinite(st.excessMassKg)
        || !std::isfinite(st.totalGasMassKg) || !std::isfinite(st.soundCrossingS)
        || !std::isfinite(st.y)) {
        throw std::runtime_error("Vent initialization produced non-finite state");
    }
    return st;
}

// Advance reservoir pressure and impulse integrals across [tStart, tStart + dt]
// for a frozen midpoint oriented surviving film area vector S.
// Returns the impulse-moment increment K so the caller can form mean force H_old + K/dt.
inline V3 advanceStep(State& st, const Params& p, double tStart, double dt, V3 S, V3& outHOld) {
    outHOld = st.H;
    if (!(dt >= 0.0) || !std::isfinite(dt))
        throw std::runtime_error("Vent integrator received invalid time step");
    if (dt == 0.0) return V3{};

    if (st.depleted) {
        st.C = st.C + st.H * dt;
        ++st.steps;
        if (!isFiniteV3(st.C))
            throw std::runtime_error("Vent integrator produced non-finite C after depletion");
        return V3{};
    }

    if (!isFiniteV3(S))
        throw std::runtime_error("Vent integrator received non-finite oriented area vector");
    const double A = deform::norm(S);
    if (!std::isfinite(A) || A < 0.0)
        throw std::runtime_error("Vent integrator computed invalid effective aperture area");

    const double sqrt2Rho = std::sqrt(2.0 * kRefGasDensity);
    const double k = (kGamma * kAmbientPa * p.cD * A) / (st.volumeM3 * sqrt2Rho);
    if (!std::isfinite(k) || k < 0.0)
        throw std::runtime_error("Vent integrator computed invalid decay coefficient k");

    const double y = st.y;
    const double yEnd = (std::max)(0.0, y - k * dt);
    const double h = (k > 0.0) ? (std::min)(dt, y / k) : dt;

    // Exact integral of q(s) * S = (y - k s)^2 * S over s in [0, h].
    const double h2 = h * h;
    const double h3 = h2 * h;
    const double h4 = h3 * h;
    const double y2 = y * y;
    const double k2 = k * k;
    const double iCoeff = y2 * h - y * k * h2 + (k2 * h3) / 3.0;
    const double mCoeff = (y2 * h2) * 0.5 - (2.0 * y * k * h3) / 3.0 + (k2 * h4) * 0.25;

    const V3 I = S * iCoeff;
    const V3 K = I * dt - S * mCoeff;

    // Independently accumulate discharged gas mass over [0, h].
    const double dm = p.cD * A * sqrt2Rho * (y * h - (k * h2) * 0.5);
    if (!std::isfinite(dm) || dm < 0.0)
        throw std::runtime_error("Vent integrator computed negative or non-finite discharged mass increment");

    st.C = st.C + st.H * dt + K;
    st.H = st.H + I;
    st.dischargedMassKg += dm;
    st.y = yEnd;
    ++st.steps;

    if (!std::isfinite(st.y) || st.y < 0.0)
        throw std::runtime_error("Vent integrator produced negative or non-finite pressure");
    if (!std::isfinite(st.dischargedMassKg) || st.dischargedMassKg < 0.0)
        throw std::runtime_error("Vent integrator produced negative or non-finite discharged mass");
    const double massTol = 1e-11 * (std::max)(st.excessMassKg, 1e-30);
    if (st.dischargedMassKg > st.excessMassKg + massTol)
        throw std::runtime_error("Vent integrator overdrew excess gas mass");
    if (!isFiniteV3(st.H) || !isFiniteV3(st.C))
        throw std::runtime_error("Vent integrator produced non-finite impulse or moment integral");

    if (st.y == 0.0) {
        st.depleted = true;
        st.depletionS = tStart + h;
        if (!std::isfinite(st.depletionS) || st.depletionS < 0.0)
            throw std::runtime_error("Vent integrator computed invalid depletion time");
    }
    return K;
}

struct Stats {
    bool enabled = false;
    bool active = false;
    double scale = 0.0;
    double cD = 0.0;
    double stepUs = 0.0;
    int steps = 0;
    double radiusM = 0.0;
    double volumeM3 = 0.0;
    double q0Pa = 0.0;
    double qPa = 0.0;
    V3 S{};
    V3 aperture{};
    double areaM2 = 0.0;
    V3 forceN{};
    double flowKgS = 0.0;
    double excessMassKg = 0.0;
    double totalGasMassKg = 0.0;
    double dischargedMassKg = 0.0;
    bool depleted = false;
    double depletionS = -1.0;
    double soundCrossingS = 0.0;
    V3 H{};
    V3 C{};
    double momErrNorm = 0.0;
    double massErrNorm = 0.0;
};

struct Result {
    Stats stats;
};

inline void fillFinalStats(Stats& out, const Params& p, const State& st,
                           double tReqS, V3 S, double momErrNorm) {
    out.enabled = p.enabled;
    out.active = isActive(p);
    out.scale = p.scale;
    out.cD = p.cD;
    out.stepUs = p.stepUs;
    out.steps = st.steps;
    out.radiusM = st.radiusM;
    out.volumeM3 = st.volumeM3;
    out.q0Pa = st.q0Pa;
    const double qPa = st.y * st.y;
    out.qPa = qPa;
    out.S = (tReqS == 0.0) ? V3{} : S;
    out.aperture = out.S * -1.0;
    out.areaM2 = deform::norm(out.S);
    out.forceN = out.S * qPa;
    out.flowKgS = (st.depleted || tReqS == 0.0)
        ? 0.0
        : p.cD * out.areaM2 * std::sqrt(2.0 * kRefGasDensity * qPa);
    out.excessMassKg = st.excessMassKg;
    out.totalGasMassKg = st.totalGasMassKg;
    out.dischargedMassKg = st.dischargedMassKg;
    out.depleted = st.depleted;
    out.depletionS = st.depletionS;
    out.soundCrossingS = st.soundCrossingS;
    out.H = st.H;
    out.C = st.C;
    out.momErrNorm = momErrNorm;
    const double expectedDischarged =
        (kRefGasDensity * st.volumeM3 * (st.q0Pa - qPa)) / (kGamma * kAmbientPa);
    out.massErrNorm = std::abs(st.dischargedMassKg - expectedDischarged)
        / (std::max)(st.excessMassKg, 1e-30);
    if (!std::isfinite(out.massErrNorm) || !std::isfinite(out.momErrNorm))
        throw std::runtime_error("Vent computed non-finite diagnostic residuals");
}

} // namespace vent
} // namespace film
