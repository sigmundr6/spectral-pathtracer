#pragma once
#ifdef __CUDACC_RTC__
#define FILM_FN __device__ inline
#else
#include <cmath>
#define FILM_FN inline
#endif

namespace rough {

struct Vec { float x, y, z; };
struct Cplx { float r, i; };
#ifdef POLARIZED
struct Mu { float s, p, gr, gi; };
struct RT { float r, t; Mu mr, mt; };
#else
struct RT { float r, t; };
#endif

constexpr float pi = 3.14159265358979323846f;

FILM_FN float dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FILM_FN Vec add(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
FILM_FN Vec sub(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
FILM_FN Vec scale(Vec a, float s) { return {a.x * s, a.y * s, a.z * s}; }
FILM_FN Vec norm(Vec v) {
    float l2 = dot(v, v);
    if (l2 <= 0.f) return {0.f, 0.f, 0.f};
    float inv = 1.f / sqrtf(l2);
    return {v.x * inv, v.y * inv, v.z * inv};
}

FILM_FN Cplx cadd(Cplx a, Cplx b) { return {a.r + b.r, a.i + b.i}; }
FILM_FN Cplx csub(Cplx a, Cplx b) { return {a.r - b.r, a.i - b.i}; }
FILM_FN Cplx cmul(Cplx a, Cplx b) { return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; }
FILM_FN float cnorm(Cplx a) { return a.r * a.r + a.i * a.i; }

FILM_FN Cplx cdiv(Cplx a, Cplx b) {
    float ar = fabsf(b.r), ai = fabsf(b.i);
    if (ar >= ai) {
        if (ar == 0.f) return {0.f, 0.f};
        float r = b.i / b.r;
        float d = b.r + b.i * r;
        return {(a.r + a.i * r) / d, (a.i - a.r * r) / d};
    }
    float r = b.r / b.i;
    float d = b.i + b.r * r;
    return {(a.r * r + a.i) / d, (a.i * r - a.r) / d};
}

FILM_FN float cabs(Cplx a) {
    float x = fabsf(a.r), y = fabsf(a.i);
    float hi = fmaxf(x, y), lo = fminf(x, y);
    if (hi == 0.f) return 0.f;
    float r = lo / hi;
    return hi * sqrtf(1.f + r * r);
}

// Principal square root with Im >= 0, and Re >= 0 when Im == 0.
FILM_FN Cplx csqrt(Cplx z) {
    float r = cabs(z);
    if (r == 0.f) return {0.f, 0.f};
    float u, v;
    if (z.r >= 0.f) {
        u = sqrtf(0.5f * (r + z.r));
        v = (z.i == 0.f) ? 0.f : z.i / (2.f * u);
    } else {
        v = sqrtf(0.5f * (r - z.r));
        if (z.i < 0.f) v = -v;
        u = (z.i == 0.f) ? 0.f : z.i / (2.f * v);
    }
    if (v < 0.f || (v == 0.f && u < 0.f)) {
        u = -u;
        v = -v;
    }
    return {u, v};
}

// Compute q = sqrt(N^2 - kx^2) with kx^2 = n0^2 - q0^2, avoiding cancellation
// both when n ~= n0 at grazing angles and when k is tiny.
FILM_FN Cplx kz(Cplx N, float n0, float q0) {
    if (N.i == 0.f && N.r == n0) return {q0, 0.f};
    float re = (N.r - n0) * (N.r + n0) + q0 * q0 - N.i * N.i;
    float im = 2.f * N.r * N.i;
    return csqrt({re, im});
}

// Unpolarised ambient(n0) / layer(N1, thickness) / substrate(N2) stack.
// Convention exp(-i w t), N = n + i k with k >= 0.
FILM_FN RT stack(float n0, Cplx N1, Cplx N2, float c, float thickness, float lambda, bool opaque) {
    if (!(c >= 1.e-6f) || !(n0 > 0.f) || !(lambda > 0.f)) {
#ifdef POLARIZED
        return {1.f, 0.f, {1.f, 1.f, 1.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#else
        return {1.f, 0.f};
#endif
    }
    if (c > 1.f) c = 1.f;
    float q0 = n0 * c;
    Cplx q0c = {q0, 0.f};
    Cplx q2 = kz(N2, n0, q0);
    Cplx a = {n0 * n0, 0.f};
    Cplx g = cmul(N2, N2);

    float Rs, Rp, Ts, Tp;
#ifdef POLARIZED
    Cplx rsOut, rpOut, tsOut, tpOut;
#endif
    if (thickness <= 0.f) {
        Cplx r02s = cdiv(csub(q0c, q2), cadd(q0c, q2));
        Cplx t02s = cdiv({2.f * q0, 0.f}, cadd(q0c, q2));
        Rs = cnorm(r02s);
        Ts = (q2.r / q0) * cnorm(t02s);

        Cplx gq0 = cmul(g, q0c);
        Cplx aq2 = cmul(a, q2);
        Cplx r02p = cdiv(csub(gq0, aq2), cadd(gq0, aq2));
        Cplx t02p = cdiv(cmul({2.f, 0.f}, gq0), cadd(gq0, aq2));
        Rp = cnorm(r02p);
        Tp = (cdiv(q2, g).r / (q0 / a.r)) * cnorm(t02p);
#ifdef POLARIZED
        rsOut = r02s; tsOut = t02s; rpOut = r02p; tpOut = t02p;
#endif
    } else {
        Cplx q1 = kz(N1, n0, q0);
        float ph = (2.f * pi) * (thickness / lambda);
        float amp = expf(-ph * q1.i);
        float phi = ph * q1.r;
        Cplx e1 = {amp * cosf(phi), amp * sinf(phi)};
        Cplx e2 = cmul(e1, e1);

        // s polarization
        Cplx r01s = cdiv(csub(q0c, q1), cadd(q0c, q1));
        Cplx r12s = cdiv(csub(q1, q2), cadd(q1, q2));
        Cplx t01s = cdiv({2.f * q0, 0.f}, cadd(q0c, q1));
        Cplx t12s = cdiv(cmul({2.f, 0.f}, q1), cadd(q1, q2));
        Cplx dens = cadd({1.f, 0.f}, cmul(cmul(r01s, r12s), e2));
        Cplx rs = cdiv(cadd(r01s, cmul(r12s, e2)), dens);
        Cplx ts = cdiv(cmul(cmul(t01s, t12s), e1), dens);
        Rs = cnorm(rs);
        Ts = (q2.r / q0) * cnorm(ts);

        // p polarization (written without dividing by q; tangential H field)
        Cplx b = cmul(N1, N1);
        Cplx bq0 = cmul(b, q0c);
        Cplx aq1 = cmul(a, q1);
        Cplx gq1 = cmul(g, q1);
        Cplx bq2 = cmul(b, q2);
        Cplx r01p = cdiv(csub(bq0, aq1), cadd(bq0, aq1));
        Cplx r12p = cdiv(csub(gq1, bq2), cadd(gq1, bq2));
        Cplx t01p = cdiv(cmul({2.f, 0.f}, bq0), cadd(bq0, aq1));
        Cplx t12p = cdiv(cmul({2.f, 0.f}, gq1), cadd(gq1, bq2));
        Cplx denp = cadd({1.f, 0.f}, cmul(cmul(r01p, r12p), e2));
        Cplx rp = cdiv(cadd(r01p, cmul(r12p, e2)), denp);
        Cplx tp = cdiv(cmul(cmul(t01p, t12p), e1), denp);
        Rp = cnorm(rp);
        Tp = (cdiv(q2, g).r / (q0 / a.r)) * cnorm(tp);
#ifdef POLARIZED
        rsOut = rs; tsOut = ts; rpOut = rp; tpOut = tp;
#endif
    }

    float R = 0.5f * (Rs + Rp);
    float T = opaque ? 0.f : 0.5f * (Ts + Tp);
    if (!(R >= 0.f)) R = 0.f;
    if (R > 1.f) R = 1.f;
    if (opaque || !(T >= 0.f)) T = 0.f;
    if (T > 1.f - R) T = 1.f - R;
#ifdef POLARIZED
    float mrs = Rs, mrp = Rp;
    if (!(mrs >= 0.f)) mrs = 0.f;
    if (mrs > 1.f) mrs = 1.f;
    if (!(mrp >= 0.f)) mrp = 0.f;
    if (mrp > 1.f) mrp = 1.f;
    Cplx gr = cmul(rsOut, {rpOut.r, -rpOut.i});
    float gm = cabs(gr), gmax = sqrtf(mrs * mrp);
    if (gm > gmax && gm > 0.f) gr = {gr.r * (gmax / gm), gr.i * (gmax / gm)};
    Mu mr = {mrs, mrp, gr.r, gr.i};
    Mu mt = {0.f, 0.f, 0.f, 0.f};
    if (!opaque) {
        float mts = Ts, mtp = Tp;
        if (!(mts >= 0.f)) mts = 0.f;
        if (mts > 1.f - mrs) mts = 1.f - mrs;
        if (!(mtp >= 0.f)) mtp = 0.f;
        if (mtp > 1.f - mrp) mtp = 1.f - mrp;
        Cplx gt = cmul(tsOut, {tpOut.r, -tpOut.i});
        float gtmag = cabs(gt);
        float tscale = sqrtf(mts * mtp);
        if (gtmag > 0.f) mt = {mts, mtp, gt.r * (tscale / gtmag), gt.i * (tscale / gtmag)};
    }
    return {R, T, mr, mt};
#else
    return {R, T};
#endif
}

// Unpolarised R and T of a lossless multilayer. Layers are listed from the air side.
// n points at count indices spaced by stride; nm holds the count thicknesses in nanometres.
// reverse: light arrives from the substrate, so walk the layers in the opposite order.
FILM_FN RT coating(float n0, float n2, const float* n, int stride, const float* nm,
                   int count, bool reverse, float c, float lambda_nm) {
    if (!(c >= 1.e-6f) || !(n0 > 0.f) || !(n2 > 0.f) || !(lambda_nm > 0.f)) {
#ifdef POLARIZED
        return {1.f, 0.f, {1.f, 1.f, 1.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#else
        return {1.f, 0.f};
#endif
    }
    if (c > 1.f) c = 1.f;
    float q0 = n0 * c;
    float nb = n2;
    Cplx qb = kz({nb, 0.f}, n0, q0);
#ifndef POLARIZED
    if (qb.r == 0.f) return {1.f, 0.f};
#endif

    float na = (count > 0) ? n[(reverse ? 0 : count - 1) * stride] : n0;
    Cplx qa = (count > 0) ? kz({na, 0.f}, n0, q0) : Cplx{q0, 0.f};
    float na2 = na * na, nb2 = nb * nb;
    Cplx rs = cdiv(csub(qa, qb), cadd(qa, qb));
    Cplx rp = cdiv(csub({nb2 * qa.r, nb2 * qa.i}, {na2 * qb.r, na2 * qb.i}),
                   cadd({nb2 * qa.r, nb2 * qa.i}, {na2 * qb.r, na2 * qb.i}));
#ifdef POLARIZED
    Cplx ts = cdiv({2.f * qa.r, 2.f * qa.i}, cadd(qa, qb));
    Cplx tp = cdiv({2.f * nb2 * qa.r, 2.f * nb2 * qa.i},
                   cadd({nb2 * qa.r, nb2 * qa.i}, {na2 * qb.r, na2 * qb.i}));
#endif

    for (int j = count; j >= 1; --j) {
        int idx = reverse ? (count - j) : (j - 1);
        float ph = (4.f * pi) * (nm[idx] / lambda_nm);
        float amp = expf(-ph * qa.i);
        float phi = ph * qa.r;
        Cplx e2 = {amp * cosf(phi), amp * sinf(phi)};

        float np;
        Cplx qp;
        if (j > 1) {
            int pidx = reverse ? (count - (j - 1)) : (j - 2);
            np = n[pidx * stride];
            qp = kz({np, 0.f}, n0, q0);
        } else {
            np = n0;
            qp = {q0, 0.f};
        }
        float np2 = np * np;
        Cplx r01s = cdiv(csub(qp, qa), cadd(qp, qa));
        Cplx r01p = cdiv(csub({na2 * qp.r, na2 * qp.i}, {np2 * qa.r, np2 * qa.i}),
                         cadd({na2 * qp.r, na2 * qp.i}, {np2 * qa.r, np2 * qa.i}));
        Cplx re2s = cmul(rs, e2);
#ifdef POLARIZED
        Cplx re2p = cmul(rp, e2);
        float ph1 = 0.5f * ph;
        float amp1 = expf(-ph1 * qa.i);
        float phi1 = ph1 * qa.r;
        Cplx e1 = {amp1 * cosf(phi1), amp1 * sinf(phi1)};
        Cplx dens = cadd({1.f, 0.f}, cmul(r01s, re2s));
        Cplx denp = cadd({1.f, 0.f}, cmul(r01p, re2p));
        Cplx t01s = cdiv({2.f * qp.r, 2.f * qp.i}, cadd(qp, qa));
        Cplx t01p = cdiv({2.f * na2 * qp.r, 2.f * na2 * qp.i},
                         cadd({na2 * qp.r, na2 * qp.i}, {np2 * qa.r, np2 * qa.i}));
        ts = cdiv(cmul(cmul(t01s, e1), ts), dens);
        tp = cdiv(cmul(cmul(t01p, e1), tp), denp);
        rs = cdiv(cadd(r01s, re2s), dens);
        rp = cdiv(cadd(r01p, re2p), denp);
#else
        rs = cdiv(cadd(r01s, re2s), cadd({1.f, 0.f}, cmul(r01s, re2s)));
        Cplx re2p = cmul(rp, e2);
        rp = cdiv(cadd(r01p, re2p), cadd({1.f, 0.f}, cmul(r01p, re2p)));
#endif
        na = np;
        na2 = np2;
        qa = qp;
    }

    float R = 0.5f * (cnorm(rs) + cnorm(rp));
    if (!(R >= 0.f)) R = 0.f;
    if (R > 1.f) R = 1.f;
#ifdef POLARIZED
    float mrs = cnorm(rs), mrp = cnorm(rp);
    if (!(mrs >= 0.f)) mrs = 0.f;
    if (mrs > 1.f) mrs = 1.f;
    if (!(mrp >= 0.f)) mrp = 0.f;
    if (mrp > 1.f) mrp = 1.f;
    Cplx gr = cmul(rs, {rp.r, -rp.i});
    float gm = cabs(gr), gmax = sqrtf(mrs * mrp);
    if (gm > gmax && gm > 0.f) gr = {gr.r * (gmax / gm), gr.i * (gmax / gm)};
    Mu mr = {mrs, mrp, gr.r, gr.i};
    Mu mt = {0.f, 0.f, 0.f, 0.f};
    if (qb.r != 0.f) {
        float mts = 1.f - mrs, mtp = 1.f - mrp;
        if (!(mts >= 0.f)) mts = 0.f;
        if (!(mtp >= 0.f)) mtp = 0.f;
        Cplx gt = cmul(ts, {tp.r, -tp.i});
        float gtmag = cabs(gt);
        float tscale = sqrtf(mts * mtp);
        if (gtmag > 0.f) mt = {mts, mtp, gt.r * (tscale / gtmag), gt.i * (tscale / gtmag)};
    } else {
        R = 1.f;
    }
    return {R, 1.f - R, mr, mt};
#else
    return {R, 1.f - R};
#endif
}

// Isotropic GGX normal distribution, stays accurate at small alpha.
FILM_FN float ggxD(Vec h, float alpha) {
    float a2 = alpha * alpha;
    float t = (h.x * h.x + h.y * h.y) / a2 + h.z * h.z;
    return 1.f / (pi * a2 * t * t);
}

// Smith GGX masking function Lambda(v), rationalised to avoid cancellation at small alpha.
FILM_FN float ggxLambda(Vec v, float alpha) {
    float vz = fabsf(v.z);
    if (vz <= 0.f) return 0.f;
    float a2 = alpha * alpha;
    float r2 = a2 * (v.x * v.x + v.y * v.y);
    if (vz <= 1.e-10f) return 0.5f * (sqrtf(vz * vz + r2) / vz - 1.f);
    float t2 = r2 / (vz * vz);
    return 0.5f * t2 / (sqrtf(1.f + t2) + 1.f);
}

FILM_FN float ggxG1(Vec v, float alpha) {
    if (v.z == 0.f) return 0.f;
    return 1.f / (1.f + ggxLambda(v, alpha));
}

FILM_FN float ggxG2(Vec wo, Vec wi, float alpha) {
    if (wo.z == 0.f || wi.z == 0.f) return 0.f;
    return 1.f / (1.f + ggxLambda(wo, alpha) + ggxLambda(wi, alpha));
}

// Visible GGX normal sampling (Dupuy and Benyoub 2023, spherical-cap method).
// Expects wo.z > 0 in local space where z is the macro normal.
FILM_FN Vec sampleVndf(Vec wo, float alpha, float u1, float u2) {
    Vec vh = norm({alpha * wo.x, alpha * wo.y, wo.z});
    float phi = 2.f * pi * u1;
    float z = (1.f - u2) * (1.f + vh.z) - vh.z;
    float sinTheta = sqrtf(fmaxf(0.f, 1.f - z * z));
    float x = sinTheta * cosf(phi);
    float y = sinTheta * sinf(phi);
    Vec hm = {x + vh.x, y + vh.y, z + vh.z};
    Vec h = norm({alpha * hm.x, alpha * hm.y, fmaxf(0.f, hm.z)});
    if (dot(h, h) <= 0.f) return {0.f, 0.f, 1.f};
    return h;
}

} // namespace rough
#undef FILM_FN
