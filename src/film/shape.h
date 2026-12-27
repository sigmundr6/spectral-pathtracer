#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace film {
namespace shape {

constexpr double kPi = 3.14159265358979323846;
constexpr double kLiquidDensity = 1000.0; // kg/m^3

struct Params {
    bool enabled = false;
    double radius = 0.015;       // Rest radius R0 (m)
    double thickness = 550e-9;   // Mean film thickness h0 (m)
    double tension = 0.03;       // Single-interface surface tension sigma (N/m); film has 2*sigma
    double gasDensity = 1.2;     // Gas density rho_g (kg/m^3); 0 gives pure thin-shell inertia
    double gasGamma = 1.4;       // Polytropic exponent gamma (1.0 isothermal, 1.4 adiabatic air)
    double ambientPa = 101325.0; // Ambient pressure P_atm (Pa)
    double damping = 0.0;        // Dimensionless damping ratio zeta for both modes
    double q0 = 0.0;             // Initial quadrupole amplitude q(0)
    double b0 = 0.0;             // Initial breathing amplitude b(0)
};

struct State {
    double b = 0.0, db = 0.0;
    double q = 0.0, dq = 0.0;
    double sx = 1.0, sy = 1.0, sz = 1.0;
    double volumeRatio = 1.0;
    double pressurePa = 101325.0;
    double restPressurePa = 101325.0;
    double omega0 = 0.0;
    double omega2 = 0.0;
    double energy = 0.0;
    double initialEnergy = 0.0;
    double energyError = 0.0;
};

// Exact volume-preserving axisymmetric quadrupole scale factors.
// V = (4/3) pi R0^3 sx^2 sy = (4/3) pi R0^3 (1 + b)^3 identically.
inline void axes(double b, double q, double& sPerp, double& sPar) {
    double lam = std::cbrt((1.0 + q) * (1.0 - 0.5 * q) * (1.0 - 0.5 * q));
    double scale = 1.0 + b;
    sPar = scale * (1.0 + q) / lam;
    sPerp = scale * (1.0 - 0.5 * q) / lam;
}

// Dimensionless area A / (4 pi R^2) for a volume-preserving spheroid of
// quadrupole amplitude q, where R = R0 * (1 + b).
inline double areaFactor(double q) {
    double lam = std::cbrt((1.0 + q) * (1.0 - 0.5 * q) * (1.0 - 0.5 * q));
    double ap = (1.0 + q) / lam;
    double ae = (1.0 - 0.5 * q) / lam;
    double r = ae / ap;
    double u = 1.0 - r * r;
    if (std::abs(u) < 1e-3) {
        double s = 1.0 + u * (1.0 / 6.0 + u * (3.0 / 40.0 + u * (5.0 / 112.0 +
                   u * (35.0 / 1152.0 + u * (63.0 / 2816.0)))));
        return 0.5 * ae * ae * (1.0 + s / r);
    }
    if (u > 0.0) {
        // Prolate spheroid (ap > ae)
        double e = std::sqrt(u);
        return 0.5 * ae * ae * (1.0 + std::asin(e) / (r * e));
    }
    // Oblate spheroid (ae > ap)
    double e = std::sqrt(1.0 - 1.0 / (r * r));
    return 0.5 * ae * ae * (1.0 + ((1.0 - e * e) / e) * std::atanh(e));
}

inline double areaFactorDeriv(double q) {
    if (q == 0.0) return 0.0; // Exact area minimum at fixed volume.
    constexpr double h = 1e-6;
    return (areaFactor(q + h) - areaFactor(q - h)) / (2.0 * h);
}

inline double restPressure(const Params& p) {
    // Young-Laplace equilibrium across the two air-film interfaces.
    return p.ambientPa + 4.0 * p.tension / p.radius;
}

inline double pressure(const Params& p, double b) {
    // Polytropic gas law: P * V^gamma = P0 * V0^gamma, with V/V0 = (1+b)^3.
    return restPressure(p) * std::pow(1.0 + b, -3.0 * p.gasGamma);
}

inline void frequencies(const Params& p, double& omega0, double& omega2,
                        double& mb, double& mq) {
    const double R = p.radius;
    const double sigma0 = kLiquidDensity * p.thickness + p.gasDensity * R;
    const double sigma2 = kLiquidDensity * p.thickness + (5.0 / 6.0) * p.gasDensity * R;
    mb = 4.0 * kPi * R * R * R * R * sigma0;
    mq = (4.0 * kPi / 5.0) * R * R * R * R * sigma2;
    const double p0 = restPressure(p);
    const double k0 = 3.0 * p.gasGamma * p0 - 4.0 * p.tension / R;
    omega0 = k0 > 0.0 ? std::sqrt(k0 / (sigma0 * R)) : 0.0;
    omega2 = std::sqrt((8.0 * p.tension) / (sigma2 * R * R));
}

inline double mechanicalEnergy(const Params& p, double b, double db,
                               double q, double dq) {
    double w0, w2, mb, mq;
    frequencies(p, w0, w2, mb, mq);
    const double R = p.radius;
    const double V0 = (4.0 / 3.0) * kPi * R * R * R;
    const double A0 = 4.0 * kPi * R * R;
    const double P0 = restPressure(p);
    const double scale = 1.0 + b;
    const double vr = scale * scale * scale;
    const double T = 0.5 * mb * db * db + 0.5 * mq * dq * dq;
    const double Usurf = 2.0 * p.tension * A0 * (scale * scale * areaFactor(q) - 1.0);
    double Ugas;
    if (std::abs(p.gasGamma - 1.0) < 1e-8) {
        Ugas = p.ambientPa * V0 * (vr - 1.0) - P0 * V0 * std::log(vr);
    } else {
        Ugas = p.ambientPa * V0 * (vr - 1.0)
             + (P0 * V0 / (p.gasGamma - 1.0)) * (std::pow(vr, 1.0 - p.gasGamma) - 1.0);
    }
    return T + Usurf + Ugas;
}

inline void accel(const Params& p, double mb, double mq, double w0, double w2,
                  double b, double db, double q, double dq,
                  double& ddb, double& ddq) {
    const double R = p.radius;
    const double scale = 1.0 + b;
    const double A0 = 4.0 * kPi * R * R;
    const double dVdb = 4.0 * kPi * R * R * R * scale * scale;
    const double P = pressure(p, b);
    const double fq = areaFactor(q);
    const double dfq = areaFactorDeriv(q);
    // -dU/db = (P - P_atm) * dV/db - 2*sigma * 2*(1+b)*A0*F(q)
    const double Fb = (P - p.ambientPa) * dVdb - 4.0 * p.tension * A0 * scale * fq;
    // -dU/dq = -2*sigma * (1+b)^2 * A0 * F'(q)
    const double Fq = -2.0 * p.tension * A0 * scale * scale * dfq;
    ddb = Fb / mb - 2.0 * p.damping * w0 * db;
    ddq = Fq / mq - 2.0 * p.damping * w2 * dq;
}

inline State integrate(const Params& p, double seconds) {
    if (!(p.radius > 0.0 && p.thickness > 0.0))
        throw std::runtime_error("Shape model requires positive radius and thickness");
    if (std::abs(p.q0) > 0.25 || std::abs(p.b0) > 0.05)
        throw std::runtime_error("Shape amplitude exceeds small-oscillation envelope");
    State s;
    s.b = p.b0;
    s.q = p.q0;
    s.restPressurePa = restPressure(p);
    double mb, mq;
    frequencies(p, s.omega0, s.omega2, mb, mq);
    s.initialEnergy = mechanicalEnergy(p, s.b, s.db, s.q, s.dq);

    if (seconds > 0.0 && (p.q0 != 0.0 || p.b0 != 0.0)) {
        // Resolve the stiffest active frequency cleanly with RK4.
        const double maxOmega = (std::max)(s.omega0, s.omega2);
        const double targetDt = maxOmega > 0.0 ? 0.1 / maxOmega : seconds;
        const double rawSteps = std::ceil(seconds / targetDt);
        if (!std::isfinite(rawSteps) || rawSteps > 5000000.0)
            throw std::runtime_error("Shape oscillator needs over 5M substeps. Reduce CS184_FILM_SECONDS or increase CS184_FILM_GAS_DENSITY.");
        const int steps = (std::max)(1, int(rawSteps));
        const double dt = seconds / steps;
        for (int i = 0; i < steps; ++i) {
            double k1b = s.db, k1q = s.dq, k1db, k1dq;
            accel(p, mb, mq, s.omega0, s.omega2, s.b, s.db, s.q, s.dq, k1db, k1dq);

            double b2 = s.b + 0.5 * dt * k1b, db2 = s.db + 0.5 * dt * k1db;
            double q2 = s.q + 0.5 * dt * k1q, dq2 = s.dq + 0.5 * dt * k1dq;
            double k2b = db2, k2q = dq2, k2db, k2dq;
            accel(p, mb, mq, s.omega0, s.omega2, b2, db2, q2, dq2, k2db, k2dq);

            double b3 = s.b + 0.5 * dt * k2b, db3 = s.db + 0.5 * dt * k2db;
            double q3 = s.q + 0.5 * dt * k2q, dq3 = s.dq + 0.5 * dt * k2dq;
            double k3b = db3, k3q = dq3, k3db, k3dq;
            accel(p, mb, mq, s.omega0, s.omega2, b3, db3, q3, dq3, k3db, k3dq);

            double b4 = s.b + dt * k3b, db4 = s.db + dt * k3db;
            double q4 = s.q + dt * k3q, dq4 = s.dq + dt * k3dq;
            double k4b = db4, k4q = dq4, k4db, k4dq;
            accel(p, mb, mq, s.omega0, s.omega2, b4, db4, q4, dq4, k4db, k4dq);

            s.b  += (dt / 6.0) * (k1b  + 2.0 * k2b  + 2.0 * k3b  + k4b);
            s.db += (dt / 6.0) * (k1db + 2.0 * k2db + 2.0 * k3db + k4db);
            s.q  += (dt / 6.0) * (k1q  + 2.0 * k2q  + 2.0 * k3q  + k4q);
            s.dq += (dt / 6.0) * (k1dq + 2.0 * k2dq + 2.0 * k3dq + k4dq);

            if (!std::isfinite(s.b) || !std::isfinite(s.q) ||
                std::abs(s.q) > 0.5 || std::abs(s.b) > 0.25)
                throw std::runtime_error("Shape oscillation left small-amplitude validity envelope");
        }
    }

    double sPerp, sPar;
    axes(s.b, s.q, sPerp, sPar);
    s.sx = sPerp;
    s.sy = sPar;
    s.sz = sPerp;
    s.volumeRatio = s.sx * s.sy * s.sz;
    s.pressurePa = pressure(p, s.b);
    s.energy = mechanicalEnergy(p, s.b, s.db, s.q, s.dq);
    s.energyError = s.initialEnergy > 0.0
        ? (s.energy - s.initialEnergy) / s.initialEnergy
        : 0.0;
    return s;
}

} // namespace shape
} // namespace film
