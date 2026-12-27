#pragma once
#include "rupture.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace film {
namespace air {

using deform::V3;
using deform::Mesh;

constexpr int kMaxSteps = 2048;

struct Params {
    bool enabled = false;
    bool followOpening = true;  // True: opening-dependent tensor (cA ignored); false: constant cA
    double densityKgM3 = 1.2;   // Ambient air density rho_air (kg/m^3), [0, 10]
    double cA = 0.5;            // Added-mass coefficient Ca, [0, 5] (used when !followOpening)
    double cD = 1.0;            // Normal drag coefficient Cd, [0, 5]
    double stepUs = 25.0;       // Deterministic integration step (us), [2, 100]
};

inline bool isActive(const Params& p) {
    return p.enabled && p.densityKgM3 > 0.0 && (p.followOpening || p.cA > 0.0 || p.cD > 0.0);
}

inline void validateParams(const Params& p) {
    if (!std::isfinite(p.densityKgM3) || p.densityKgM3 < 0.0 || p.densityKgM3 > 10.0)
        throw std::runtime_error("CS184_FILM_AIR_DENSITY must be finite and in [0, 10]");
    if (!p.followOpening && (!std::isfinite(p.cA) || p.cA < 0.0 || p.cA > 5.0))
        throw std::runtime_error("CS184_FILM_AIR_CA must be finite and in [0, 5]");
    if (!std::isfinite(p.cD) || p.cD < 0.0 || p.cD > 5.0)
        throw std::runtime_error("CS184_FILM_AIR_CD must be finite and in [0, 5]");
    if (!std::isfinite(p.stepUs) || p.stepUs < 2.0 || p.stepUs > 100.0)
        throw std::runtime_error("CS184_FILM_AIR_STEP_US must be finite and in [2, 100]");
}

inline bool isFiniteV3(V3 p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

// Symmetric 3x3 matrix storing upper triangle.
struct Mat3 {
    double xx = 0.0, xy = 0.0, xz = 0.0;
    double yy = 0.0, yz = 0.0;
    double zz = 0.0;
};

inline bool isFiniteMat3(const Mat3& m) {
    return std::isfinite(m.xx) && std::isfinite(m.xy) && std::isfinite(m.xz)
        && std::isfinite(m.yy) && std::isfinite(m.yz) && std::isfinite(m.zz);
}

inline V3 matVec(const Mat3& m, V3 v) {
    return {
        m.xx * v.x + m.xy * v.y + m.xz * v.z,
        m.xy * v.x + m.yy * v.y + m.yz * v.z,
        m.xz * v.x + m.yz * v.y + m.zz * v.z
    };
}

inline Mat3 addDiag(const Mat3& m, double d) {
    Mat3 out = m;
    out.xx += d;
    out.yy += d;
    out.zz += d;
    return out;
}

inline Mat3 addMat(const Mat3& a, const Mat3& b) {
    return {
        a.xx + b.xx, a.xy + b.xy, a.xz + b.xz,
        a.yy + b.yy, a.yz + b.yz,
        a.zz + b.zz
    };
}

inline Mat3 scaleMat(const Mat3& a, double s) {
    return {
        a.xx * s, a.xy * s, a.xz * s,
        a.yy * s, a.yz * s,
        a.zz * s
    };
}

// Stable 3x3 symmetric positive definite solve via Cholesky factorization (L L^T = K).
inline V3 solveSPD(const Mat3& K, V3 rhs) {
    if (!isFiniteMat3(K) || !isFiniteV3(rhs))
        throw std::runtime_error("Air SPD solve received non-finite matrix or right-hand side");
    if (!(K.xx > 0.0))
        throw std::runtime_error("Air SPD solve failed: non-positive leading diagonal");
    const double l00 = std::sqrt(K.xx);
    const double l10 = K.xy / l00;
    const double l20 = K.xz / l00;
    const double d1 = K.yy - l10 * l10;
    if (!(d1 > 0.0) || !std::isfinite(d1))
        throw std::runtime_error("Air SPD solve failed: matrix is not positive definite (row 1)");
    const double l11 = std::sqrt(d1);
    const double l21 = (K.yz - l20 * l10) / l11;
    const double d2 = K.zz - l20 * l20 - l21 * l21;
    if (!(d2 > 0.0) || !std::isfinite(d2))
        throw std::runtime_error("Air SPD solve failed: matrix is not positive definite (row 2)");
    const double l22 = std::sqrt(d2);

    // Forward substitution L y = rhs
    const double y0 = rhs.x / l00;
    const double y1 = (rhs.y - l10 * y0) / l11;
    const double y2 = (rhs.z - l20 * y0 - l21 * y1) / l22;

    // Back substitution L^T x = y
    const double x2 = y2 / l22;
    const double x1 = (y1 - l21 * x2) / l11;
    const double x0 = (y0 - l10 * x1 - l20 * x2) / l00;

    V3 x{x0, x1, x2};
    if (!isFiniteV3(x))
        throw std::runtime_error("Air SPD solve produced non-finite solution");
    return x;
}

struct FaceElem {
    double areaM2 = 0.0;
    V3 normal{};
};

// Axial added-mass factor k_ax(alpha) for a rigid open spherical shell; see tests/comparison/added_mass_reference.py.
inline double addedMassKAx(double alphaRad) {
    const double beta = (std::max)(0.0, (std::min)(deform::kPi, deform::kPi - alphaRad));
    if (beta <= 0.0) return 0.0;
    if (beta >= deform::kPi) return 1.5;
    if (beta < 0.05) return 2.0 * beta * beta * beta / deform::kPi;
    const double val = (1.5 * beta + 0.75 * std::sin(beta)
                        - 0.75 * std::sin(2.0 * beta) - 0.25 * std::sin(3.0 * beta)) / deform::kPi;
    return (std::max)(0.0, (std::min)(1.5, val));
}

// Transverse added-mass factor k_tr(alpha) tabulated every 5 deg; see tests/comparison/added_mass_reference.py.
inline double addedMassKTr(double alphaRad) {
    static constexpr double kTable[37] = {
        1.500000, 1.499199, 1.496114, 1.487502, 1.471097, 1.445158, 1.408467, 1.360409,
        1.300998, 1.230851, 1.151127, 1.063440, 0.969754, 0.872258, 0.773249, 0.675004,
        0.579670, 0.489168, 0.405109, 0.328747, 0.260941, 0.202147, 0.152437, 0.111534,
        0.078860, 0.053607, 0.034805, 0.021395, 0.012306, 0.006514, 0.003097, 0.001273,
        0.000425, 0.000102, 0.000014, 0.000000, 0.000000
    };
    constexpr double kStep = deform::kPi / 36.0;
    const double s = (std::max)(0.0, (std::min)(36.0, alphaRad / kStep));
    if (s <= 0.0) return kTable[0];
    if (s >= 36.0) return kTable[36];
    const int i = (std::min)(int(std::floor(s)), 35);
    const double t = s - double(i);
    const double p1 = kTable[i];
    const double p2 = kTable[i + 1];
    const double m1 = (i == 0) ? (p2 - p1) : 0.5 * (p2 - kTable[i - 1]);
    const double m2 = (i + 1 == 36) ? (p2 - p1) : 0.5 * (kTable[i + 2] - p1);
    const double t2 = t * t;
    const double t3 = t2 * t;
    const double val = (2.0 * t3 - 3.0 * t2 + 1.0) * p1
                     + (t3 - 2.0 * t2 + t) * m1
                     + (-2.0 * t3 + 3.0 * t2) * p2
                     + (t3 - t2) * m2;
    return (std::max)(0.0, (std::min)(1.5, val));
}

inline double computeArea(const Mesh& film, double radiusM) {
    if (!(radiusM > 0.0) || !std::isfinite(radiusM))
        throw std::runtime_error("Air loading requires a finite positive bubble radius");
    const double R2 = radiusM * radiusM;
    double areaSum = 0.0;
    for (const auto& t : film.tris) {
        const V3& p0 = film.verts[t.v[0]];
        const V3& p1 = film.verts[t.v[1]];
        const V3& p2 = film.verts[t.v[2]];
        const double cn = deform::norm(deform::cross(p1 - p0, p2 - p0));
        if (!(cn > 0.0) || !std::isfinite(cn))
            throw std::runtime_error("Air loading encountered degenerate or non-finite film triangle");
        areaSum += 0.5 * cn * R2;
    }
    if (!std::isfinite(areaSum))
        throw std::runtime_error("Air loading computed non-finite area");
    return areaSum;
}

struct GeometrySample {
    double areaM2 = 0.0;
    double alphaRad = 0.0;
    double kAx = 0.0;
    double kTr = 0.0;
    Mat3 A{};                    // Added-mass tensor (kg)
    std::vector<FaceElem> elems; // Surviving film elements for drag evaluation
};

// Assemble surviving film element data and added-mass tensor.
// When p.followOpening is true, uses the opening-dependent rigid-shell tensor
// (uncutAreaM2 == 0 means intact, alpha = 0). Otherwise uses the constant-Ca
// sum A = rho_air * Ca * R * sum(dS n n^T). Missing cap area is never included.
inline GeometrySample buildGeometry(const Mesh& film, double radiusM, const Params& p,
                                     bool needElems, V3* outOrientedArea = nullptr,
                                     double uncutAreaM2 = 0.0) {
    if (!(radiusM > 0.0) || !std::isfinite(radiusM))
        throw std::runtime_error("Air loading requires a finite positive bubble radius");
    if (!(uncutAreaM2 >= 0.0) || !std::isfinite(uncutAreaM2))
        throw std::runtime_error("Air loading requires a finite non-negative uncut area");
    GeometrySample g;
    if (needElems) g.elems.reserve(film.tris.size());

    const double R2 = radiusM * radiusM;
    const bool needOriented = (outOrientedArea != nullptr) || p.followOpening;
    Mat3 nnSum{};
    double areaSum = 0.0;
    V3 orientedSum{};

    for (const auto& t : film.tris) {
        const V3& p0 = film.verts[t.v[0]];
        const V3& p1 = film.verts[t.v[1]];
        const V3& p2 = film.verts[t.v[2]];
        const V3 c = deform::cross(p1 - p0, p2 - p0);
        const double cn = deform::norm(c);
        if (!(cn > 0.0) || !std::isfinite(cn))
            throw std::runtime_error("Air loading encountered degenerate or non-finite film triangle");
        const double dS = 0.5 * cn * R2;
        if (needOriented) orientedSum = orientedSum + c * (0.5 * R2);
        const V3 n = c / cn;
        areaSum += dS;
        if (!p.followOpening) {
            nnSum.xx += dS * n.x * n.x;
            nnSum.xy += dS * n.x * n.y;
            nnSum.xz += dS * n.x * n.z;
            nnSum.yy += dS * n.y * n.y;
            nnSum.yz += dS * n.y * n.z;
            nnSum.zz += dS * n.z * n.z;
        }
        if (needElems) {
            g.elems.push_back(FaceElem{dS, n});
        }
    }

    g.areaM2 = areaSum;
    if (p.followOpening) {
        double alpha = 0.0;
        if (uncutAreaM2 > 0.0) {
            const double f = (std::max)(0.0, (std::min)(1.0, 1.0 - areaSum / uncutAreaM2));
            const double c = (std::max)(-1.0, (std::min)(1.0, 1.0 - 2.0 * f));
            alpha = std::acos(c);
        }
        const double kAx = addedMassKAx(alpha);
        const double kTr = addedMassKTr(alpha);
        const double rhoV = p.densityKgM3 * (4.0 / 3.0) * deform::kPi * radiusM * radiusM * radiusM;
        g.alphaRad = alpha;
        g.kAx = kAx;
        g.kTr = kTr;
        const double sNorm = deform::norm(orientedSum);
        if (sNorm <= 1e-12 * R2) {
            g.A = addDiag(Mat3{}, rhoV * kAx);
        } else {
            const V3 a = orientedSum * (-1.0 / sNorm);
            const double dk = kAx - kTr;
            g.A = {
                rhoV * (kTr + dk * a.x * a.x),
                rhoV * (dk * a.x * a.y),
                rhoV * (dk * a.x * a.z),
                rhoV * (kTr + dk * a.y * a.y),
                rhoV * (dk * a.y * a.z),
                rhoV * (kTr + dk * a.z * a.z)
            };
        }
    } else {
        const double aScale = p.densityKgM3 * p.cA * radiusM;
        g.A = scaleMat(nnSum, aScale);
    }
    if (!std::isfinite(g.areaM2) || !isFiniteMat3(g.A)
        || !std::isfinite(g.alphaRad) || !std::isfinite(g.kAx) || !std::isfinite(g.kTr)
        || (needOriented && !isFiniteV3(orientedSum)))
        throw std::runtime_error("Air loading computed non-finite area or added-mass tensor");
    if (outOrientedArea) *outOrientedArea = orientedSum;
    return g;
}

// Evaluate clipped film geometry at tSec without building rim tubes.
inline GeometrySample evalGeometry(const Mesh& preState,
                                   const rupture::Params& baseCfg,
                                   const std::vector<double>& arrival,
                                   double tSec,
                                   const Params& p,
                                   bool needElems,
                                   V3* outOrientedArea = nullptr,
                                   double uncutAreaM2 = 0.0) {
    if (!(tSec >= 0.0) || !std::isfinite(tSec))
        throw std::runtime_error("Air loading received invalid sample time");
    if (tSec == 0.0) {
        GeometrySample g = buildGeometry(preState, baseCfg.radius, p, needElems, nullptr, 0.0);
        if (outOrientedArea) *outOrientedArea = V3{};
        return g;
    }
    rupture::Params cfg = baseCfg;
    cfg.elapsedMs = tSec * 1e3;
    rupture::Result rr = rupture::apply(preState, cfg, &arrival, /*buildRim=*/false);
    return buildGeometry(rr.film, cfg.radius, p, needElems, outOrientedArea, uncutAreaM2);
}

// Evaluate drag force D(U) = -0.5 * rho_air * Cd * sum(dS |n·U| (n·U) n) in N,
// and optionally its positive-semidefinite negative Jacobian d(-D)/dU.
inline V3 evalDrag(const GeometrySample& g, V3 U, const Params& p, Mat3* outNegJac = nullptr) {
    const double k = 0.5 * p.densityKgM3 * p.cD;
    V3 D{};
    Mat3 J{};
    if (k > 0.0) {
        for (const auto& e : g.elems) {
            const double un = deform::dot(e.normal, U);
            const double aun = std::abs(un);
            const double f = k * e.areaM2 * aun * un;
            D = D - e.normal * f;
            if (outNegJac) {
                const double w = 2.0 * k * e.areaM2 * aun;
                J.xx += w * e.normal.x * e.normal.x;
                J.xy += w * e.normal.x * e.normal.y;
                J.xz += w * e.normal.x * e.normal.z;
                J.yy += w * e.normal.y * e.normal.y;
                J.yz += w * e.normal.y * e.normal.z;
                J.zz += w * e.normal.z * e.normal.z;
            }
        }
    }
    if (!isFiniteV3(D) || (outNegJac && !isFiniteMat3(J)))
        throw std::runtime_error("Air drag evaluation produced non-finite values");
    if (outNegJac) *outNegJac = J;
    return D;
}

// Solve implicit midpoint velocity W:
//   (m I + A_mid) W - 0.5 * dt * D_mid(W) = rhsBase
// using damped Newton with exact positive-definite Jacobian and residual verification.
inline V3 solveMidpointVelocity(const GeometrySample& gMid,
                                double mAttached,
                                double dt,
                                V3 rhsBase,
                                double scaleRef,
                                const Params& p,
                                V3& outDragMid) {
    const Mat3 mI_plus_A = addDiag(gMid.A, mAttached);
    V3 W = solveSPD(mI_plus_A, rhsBase);
    if (p.cD <= 0.0 || p.densityKgM3 <= 0.0) {
        outDragMid = V3{};
        return W;
    }

    const double rScale = (std::max)(scaleRef, (std::max)(deform::norm(rhsBase), 1e-30));
    const double tol = 1e-12 * rScale;
    const double halfDt = 0.5 * dt;

    constexpr int kMaxIter = 40;
    bool converged = false;
    for (int iter = 0; iter < kMaxIter; ++iter) {
        Mat3 negJac{};
        const V3 D = evalDrag(gMid, W, p, &negJac);
        const V3 res = matVec(mI_plus_A, W) - D * halfDt - rhsBase;
        const double resNorm = deform::norm(res);
        if (!std::isfinite(resNorm))
            throw std::runtime_error("Air implicit midpoint solve encountered non-finite residual");
        if (resNorm <= tol) {
            outDragMid = D;
            converged = true;
            break;
        }
        const Mat3 K = addMat(mI_plus_A, scaleMat(negJac, halfDt));
        const V3 step = solveSPD(K, res * -1.0);

        double alpha = 1.0;
        bool accepted = false;
        V3 Wnext = W;
        for (int ls = 0; ls < 12; ++ls) {
            const V3 cand = W + step * alpha;
            if (isFiniteV3(cand)) {
                const V3 Dcand = evalDrag(gMid, cand, p, nullptr);
                const V3 Rcand = matVec(mI_plus_A, cand) - Dcand * halfDt - rhsBase;
                const double candNorm = deform::norm(Rcand);
                if (std::isfinite(candNorm) && (candNorm < resNorm || candNorm <= tol)) {
                    Wnext = cand;
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            if (resNorm <= 1e-10 * rScale) {
                outDragMid = D;
                converged = true;
                break;
            }
            throw std::runtime_error("Air implicit midpoint Newton line search failed to decrease residual");
        }
        W = Wnext;
    }

    if (!converged) {
        const V3 D = evalDrag(gMid, W, p, nullptr);
        const V3 res = matVec(mI_plus_A, W) - D * halfDt - rhsBase;
        if (deform::norm(res) <= 1e-10 * rScale) {
            outDragMid = D;
        } else {
            throw std::runtime_error("Air implicit midpoint solve failed to converge within iteration limit");
        }
    }

    if (deform::dot(outDragMid, W) > 1e-24 * (std::max)(1.0, deform::norm(outDragMid) * deform::norm(W)))
        throw std::runtime_error("Air drag violated dissipation invariant (D dot W > 0)");
    return W;
}

struct Stats {
    bool enabled = false;
    bool active = false;
    bool opening = false;
    double densityKgM3 = 0.0;
    double cA = 0.0;
    double cD = 0.0;
    double stepUs = 0.0;
    int steps = 0;
    double areaM2 = 0.0;
    double alphaRad = 0.0;
    double kAx = 0.0;
    double kTr = 0.0;
    Mat3 A{};
    V3 AUKgMs{};
    V3 dragN{};
    double dragWorkJ = 0.0;
    V3 JKgMs{};
    V3 BKgM{};
    double momErrNorm = 0.0;
};

struct Result {
    Stats stats;
};

} // namespace air
} // namespace film
