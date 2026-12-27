#pragma once
#include "rupture.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace film {
namespace droplets {

using deform::V3;
using deform::Mesh;
using deform::kPi;
using deform::kLiquidDensity;

// Fixed reduced-order rim fragmentation modelling parameters.
// These define a deterministic scale model for partial rim shedding,
// not resolved neck pinch-off or validated instability theory for a
// stretching, attached rim.
constexpr double kWarmupMs = 0.3;             // First sample time (ms); growth initialized to 0
constexpr double kTickMs = 0.1;               // Fixed physical clock step (ms)
constexpr double kTimeTolTicks = 1e-9;        // Decimal rounding tolerance in tick units
constexpr double kRayleighWavenumber = 0.697; // Fastest inviscid cylinder k*a (MIT 18.357)
constexpr double kRayleighGrowthCoeff = 0.34; // Rounded cylinder growth rate coefficient (omega_max * tau)
constexpr double kGrowthThreshold = 4.0;      // Accumulated dimensionless growth proxy threshold
constexpr double kNormalLaunchCoeff = 0.25;   // Outward normal launch factor on sqrt(sigma / (rho * a))
constexpr int kMinSites = 3;                  // Minimum droplets emitted per cohort
constexpr int kDefaultMaxTicks = 512;         // Per-sphere replay tick budget
constexpr int kDefaultMaxParticles = 8192;    // Per-sphere particle budget
constexpr int kLastDropTick = 0xFFFFFF;       // Reserved tick field for final coalesced drop
constexpr int kLastDropSite = 0xFFFFFF;       // Reserved site field for final coalesced drop
constexpr uint64_t kMaxSeed = 2147483647ULL;  // Bounded nonnegative seed
constexpr double kDragAirDensity = 1.2;       // Still air density (kg/m^3)
constexpr double kDragAirViscosity = 1.81e-5; // Still air dynamic viscosity (Pa s)
constexpr double kDragMaxRe = 800.0;          // Schiller-Naumann validity ceiling
constexpr double kDragHighReCd = 0.44;        // Constant sphere Cd above Re=800 (last drop only)
constexpr double kDragMaxStepS = 20e-6;       // Maximum RK4 step (s)
constexpr int kDragMaxSteps = 100000;         // Per-particle RK4 step budget
constexpr double kLastDropSliceS = 0.25e-3;   // Fixed 0.25 ms transport slice for last drop
constexpr double kLastDropBisectTolS = 1e-6;  // 1 us landing-time bisection tolerance

struct RoomTri {
    V3 a{};
    V3 b{};
    V3 c{};
};

struct LastDropLanding {
    bool landed = false;
    double landMs = -1.0;
};

struct DragParams {
    bool enabled = false;
    double scale = 1.0;            // Multiplier on Schiller-Naumann drag force [0, 2]
};

struct DragStats {
    bool active = false;
    double scale = 1.0;
    int particles = 0;
    double maxRe = 0.0;
    double meanShortfallM = 0.0;
    double maxShortfallM = 0.0;
    double meanSpeedRatio = 1.0;
    V3 impulseKgMs{};
};

struct Params {
    bool enabled = false;
    bool logDrops = false;
    double fraction = 0.12;        // Dimensionless fraction of currently available rim shed per event [0, 0.5]
    uint64_t seed = 1;             // Nonnegative bounded integer for angular phase only
    double gravity = 9.81;         // Downward acceleration (m/s^2) along world -Y
    double radius = 0.015;         // Physical rest radius R0 (m)
    double tension = 0.03;         // Single-interface tension sigma (N/m)
    int maxTicks = kDefaultMaxTicks;
    int maxParticles = kDefaultMaxParticles;
};

struct Particle {
    uint64_t id = 0;               // Stable ID encoded from sphere, integer tick and site
    int sphere = 0;
    int tick = 0;
    int site = 0;
    double birthS = 0.0;           // Birth time since rupture seeding (s)
    double radiusM = 0.0;          // Physical droplet radius d = cbrt(3 v / (4 pi)) (m)
    double volM3 = 0.0;            // Liquid volume v (m^3)
    double soap = 0.0;             // Surfactant amount (m^2 * relative concentration)
    double massKg = 0.0;           // Liquid mass rho * v (kg)
    V3 x0M{};                      // Immutable birth position relative to bubble center (m)
    V3 v0Ms{};                     // Immutable birth velocity (m/s)
    V3 xM{};                       // Current position at requested t (m)
    V3 vMs{};                      // Current velocity at requested t (m/s)
};

struct EventRecord {
    int tick = 0;
    double timeMs = 0.0;
    double perimeterM = 0.0;
    double preShedVolM3 = 0.0;
    double rimRadiusM = 0.0;
    double growth = 0.0;
    int countN = 0;
    double shedVolM3 = 0.0;
    double shedSoap = 0.0;
};

struct Stats {
    bool active = false;           // True if >= 1 droplet was emitted and rim rebuilt
    double timeMs = 0.0;
    int ticksEvaluated = 0;
    int eventCount = 0;
    int particleCount = 0;
    double lastBirthMs = 0.0;
    double shedVolM3 = 0.0;
    double shedVolFromRadiiM3 = 0.0;
    double shedMassKg = 0.0;
    double shedSoap = 0.0;
    double liquidErr = 0.0;        // (retained + remaining_rim + sum(4/3 pi d^3) - init) / init
    double soapErr = 0.0;          // (retained + remaining_rim + sum(soap) - init) / init
    double replayMs = 0.0;
};

struct Result {
    std::vector<Particle> particles;
    std::vector<EventRecord> events;
    Stats stats;
};

inline bool isFiniteV3(V3 p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

// Pure stateless SplitMix64 mixing returning a deterministic uniform value in [0, 1).
inline double hashPhase(uint64_t seed, int sphereId, int tickIndex) {
    uint64_t z = seed * 0x9E3779B97F4A7C15ULL
               ^ (uint64_t(uint32_t(sphereId)) + 0x517CC1B727220A95ULL) * 0xBF58476D1CE4E5B9ULL
               ^ (uint64_t(uint32_t(tickIndex)) + 0x94D049BB133111EBULL) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return double(z >> 11) * (1.0 / 9007199254740992.0); // 53-bit mantissa -> [0, 1)
}

inline uint64_t encodeParticleId(int sphereId, int tickIndex, int siteIndex) {
    // Stable collision-free packing: 16 bits sphere | 24 bits tick | 24 bits site.
    return (uint64_t(uint32_t(sphereId) & 0xFFFFu) << 48)
         | (uint64_t(uint32_t(tickIndex) & 0xFFFFFFu) << 24)
         | uint64_t(uint32_t(siteIndex) & 0xFFFFFFu);
}

inline uint64_t encodeLastDropId(int sphereId) {
    return encodeParticleId(sphereId, kLastDropTick, kLastDropSite);
}

inline void advanceBallistic(Particle& drop, double tReqS, double gravity) {
    const V3 gVec = {0.0, -gravity, 0.0};
    const double ageS = tReqS - drop.birthS;
    if (ageS < -1e-12)
        throw std::runtime_error("Droplets encountered negative particle age");
    const double u = ageS > 0.0 ? ageS : 0.0;
    drop.xM = drop.x0M + drop.v0Ms * u + gVec * (0.5 * u * u);
    drop.vMs = drop.v0Ms + gVec * u;
    if (!isFiniteV3(drop.xM) || !isFiniteV3(drop.vMs))
        throw std::runtime_error("Droplets computed non-finite trajectory state");
}

inline void advanceAllBallistic(std::vector<Particle>& particles, double tReqS, double gravity) {
    if (!std::isfinite(tReqS) || tReqS < 0.0)
        throw std::runtime_error("Droplet transport requires finite non-negative query time");
    if (!std::isfinite(gravity))
        throw std::runtime_error("Droplet transport requires finite CS184_FILM_GRAVITY");
    for (auto& drop : particles) {
        advanceBallistic(drop, tReqS, gravity);
    }
}

inline void validateParams(const Params& p) {
    if (!std::isfinite(p.fraction) || p.fraction < 0.0 || p.fraction > 0.5)
        throw std::runtime_error("CS184_FILM_DROP_FRACTION must be finite and in [0, 0.5]");
    if (p.seed > kMaxSeed)
        throw std::runtime_error("CS184_FILM_DROP_SEED must be a nonnegative bounded integer <= 2147483647");
    if (!std::isfinite(p.gravity))
        throw std::runtime_error("CS184_FILM_GRAVITY must be finite for droplet transport");
    if (!(p.radius > 0.0) || !std::isfinite(p.radius))
        throw std::runtime_error("Droplets require a finite positive bubble radius");
    if (!(p.tension > 0.0) || !std::isfinite(p.tension))
        throw std::runtime_error("Droplets require a finite positive surface tension");
    if (p.maxTicks <= 0 || p.maxParticles <= 0)
        throw std::runtime_error("Droplets budget limits must be positive");
}

// Compute number of complete ticks up to elapsedMs using the documented rounding policy:
// Tick k lives at t_k = kWarmupMs + k * kTickMs. Values within 1e-9 tick below t_k
// round to tick k to absorb decimal floating-point representation noise; genuinely
// incomplete ticks never advance.
inline int completeTickCount(double elapsedMs, int maxTicks) {
    if (!std::isfinite(elapsedMs) || elapsedMs < 0.0)
        throw std::runtime_error("CS184_FILM_RUPTURE_MS must be finite and non-negative");
    if (elapsedMs + kTimeTolTicks * kTickMs < kWarmupMs)
        return 0;
    double raw = (elapsedMs - kWarmupMs) / kTickMs;
    int lastTick = int(std::floor(raw + kTimeTolTicks));
    if (lastTick < 0) return 0;
    int count = lastTick + 1;
    if (count > maxTicks) {
        throw std::runtime_error(
            "Droplet replay requires " + std::to_string(count)
            + " ticks, exceeding budget of " + std::to_string(maxTicks)
            + ". Reduce CS184_FILM_RUPTURE_MS.");
    }
    return count;
}

// Build a lookup from undirected boundary edge key to the centroid of its incident
// surviving triangle (used to guarantee inward tangent orientation toward surviving film).
inline std::unordered_map<uint64_t, V3> buildBoundaryTriCentroids(
    const Mesh& film, const std::vector<std::pair<int, int>>& segs) {
    std::unordered_map<uint64_t, V3> map;
    map.reserve(segs.size() * 2);
    for (const auto& seg : segs) {
        map.emplace(deform::edgeKey(seg.first, seg.second), V3{});
    }
    for (const auto& t : film.tris) {
        for (int e = 0; e < 3; ++e) {
            uint64_t key = deform::edgeKey(t.v[e], t.v[(e + 1) % 3]);
            auto it = map.find(key);
            if (it != map.end()) {
                it->second = (film.verts[t.v[0]] + film.verts[t.v[1]] + film.verts[t.v[2]]) / 3.0;
            }
        }
    }
    return map;
}

// Execute deterministic rim fragmentation and ballistic droplet replay on top of an
// immutable pre-puncture mesh and the already-computed raw rupture Result at elapsedMs.
// Updates rawRupture.rim and rawRupture.stats in place when at least one droplet is born.
inline Result apply(const Mesh& preState,
                    const rupture::Params& ruptureCfg,
                    rupture::Result& rawRupture,
                    const Params& p,
                    int sphereId,
                    const std::vector<double>* cachedArrival = nullptr) {
    auto tStart = std::chrono::steady_clock::now();
    Result out;
    out.stats.timeMs = ruptureCfg.elapsedMs;
    validateParams(p);

    if (!p.enabled || p.fraction == 0.0 || ruptureCfg.elapsedMs == 0.0) {
        out.stats.replayMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tStart).count();
        return out;
    }

    const int nTicks = completeTickCount(ruptureCfg.elapsedMs, p.maxTicks);
    if (nTicks <= 1) {
        // Before warm-up or only at the initial zero-growth sample: preserve geometry.
        out.stats.ticksEvaluated = nTicks;
        out.stats.replayMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tStart).count();
        return out;
    }

    // Cache the arrival-time field once on the immutable pre-puncture mesh.
    const int seedIdx = rawRupture.stats.seedIdx;
    if (seedIdx < 0 || seedIdx >= int(preState.verts.size()))
        throw std::runtime_error("Droplets received invalid rupture seed vertex index");
    std::vector<double> ownedArrival;
    const std::vector<double>* arrivalPtr = cachedArrival;
    if (arrivalPtr) {
        if (arrivalPtr->size() != preState.verts.size())
            throw std::runtime_error("Droplets cached arrival-time size does not match mesh vertices");
    } else {
        ownedArrival = rupture::computeArrivalTimes(preState, seedIdx, p.radius, p.tension);
        arrivalPtr = &ownedArrival;
    }
    const std::vector<double>& arrival = *arrivalPtr;

    const double dtS = kTickMs * 1e-3;
    const double tReqS = ruptureCfg.elapsedMs * 1e-3;
    const V3 gVec = {0.0, -p.gravity, 0.0};

    double growth = 0.0;
    double shedVolTotal = 0.0;
    double shedSoapTotal = 0.0;

    // Tick 0 (warm-up at kWarmupMs) sets growth = 0; subsequent complete ticks integrate.
    for (int k = 1; k < nTicks; ++k) {
        const double tickMs = kWarmupMs + double(k) * kTickMs;
        const double tickS = tickMs * 1e-3;
        rupture::Params tickCfg = ruptureCfg;
        tickCfg.elapsedMs = tickMs;
        rupture::Result rr = rupture::apply(preState, tickCfg, &arrival, /*buildRim=*/false);

        const auto& segs = rr.segs;
        const size_t M = segs.size();
        const double L = rr.stats.perimeterM;
        if (M < 3 || !(L > 0.0) || !std::isfinite(L))
            throw std::runtime_error("Droplets encountered invalid boundary loop during replay");

        const double vAvail = rr.stats.rimVolM3 - shedVolTotal;
        const double sAvail = rr.stats.rimSoap - shedSoapTotal;
        if (!(vAvail > 0.0) || !std::isfinite(vAvail) || !(sAvail >= 0.0) || !std::isfinite(sAvail))
            throw std::runtime_error("Droplets encountered insufficient rim inventory during replay");

        // Inviscid cylindrical Rayleigh-Plateau scale estimates.
        const double a = std::sqrt(vAvail / (kPi * L));
        if (!(a > 0.0) || !std::isfinite(a))
            throw std::runtime_error("Droplets computed invalid rim tube radius during replay");
        const double lambda = (2.0 * kPi * a) / kRayleighWavenumber;
        const double tau = std::sqrt((kLiquidDensity * a * a * a) / p.tension);
        if (!(lambda > 0.0) || !std::isfinite(lambda) || !(tau > 0.0) || !std::isfinite(tau))
            throw std::runtime_error("Droplets computed invalid Rayleigh-Plateau scale during replay");

        growth += (kRayleighGrowthCoeff * dtS) / tau;
        if (!std::isfinite(growth))
            throw std::runtime_error("Droplets growth proxy became non-finite");

        if (growth < kGrowthThreshold) continue;

        const double rawRatio = L / lambda;
        if (!std::isfinite(rawRatio))
            throw std::runtime_error("Droplets computed non-finite site count");
        const int N = (std::max)(kMinSites, int(std::llround(rawRatio)));
        if (out.particles.size() + size_t(N) > size_t(p.maxParticles)) {
            throw std::runtime_error(
                "Droplet count would exceed per-sphere budget of "
                + std::to_string(p.maxParticles)
                + " (need " + std::to_string(out.particles.size() + size_t(N))
                + "). Reduce CS184_FILM_RUPTURE_MS or adjust film thickness.");
        }

        const double vDrop = (p.fraction * vAvail) / double(N);
        const double sDrop = (p.fraction * sAvail) / double(N);
        if (!(vDrop > 0.0) || !std::isfinite(vDrop) || !(sDrop >= 0.0) || !std::isfinite(sDrop))
            throw std::runtime_error("Droplets computed invalid per-droplet inventory");

        const double mDrop = kLiquidDensity * vDrop;
        const double dDrop = std::cbrt((3.0 * vDrop) / (4.0 * kPi));
        if (!(dDrop > 0.0) || !std::isfinite(dDrop))
            throw std::runtime_error("Droplets computed invalid physical droplet radius");

        // Build cumulative physical arc-length table along the ordered segments.
        std::vector<double> cumArc(M + 1, 0.0);
        for (size_t i = 0; i < M; ++i) {
            double segLen = deform::norm(
                rr.film.verts[segs[i].second] - rr.film.verts[segs[i].first]) * p.radius;
            if (!(segLen > 0.0) || !std::isfinite(segLen))
                throw std::runtime_error("Droplets encountered degenerate boundary segment");
            cumArc[i + 1] = cumArc[i] + segLen;
        }
        const double totalArc = cumArc[M];
        auto triCentroids = buildBoundaryTriCentroids(rr.film, segs);

        const double phase = hashPhase(p.seed, sphereId, k);
        const double uCap = std::sqrt(p.tension / (kLiquidDensity * a));
        const double uNorm = kNormalLaunchCoeff * uCap;

        double eventShedVol = 0.0;
        double eventShedSoap = 0.0;
        size_t segIdx = 0;

        for (int j = 0; j < N; ++j) {
            double frac = (double(j) + phase) / double(N);
            if (frac >= 1.0) frac -= std::floor(frac);
            double sTarget = frac * totalArc;
            while (segIdx + 1 < M && cumArc[segIdx + 1] < sTarget) ++segIdx;
            if (segIdx >= M) segIdx = M - 1;
            const double s0 = cumArc[segIdx];
            const double segLen = cumArc[segIdx + 1] - s0;
            const double alpha = segLen > 0.0
                ? std::max(0.0, std::min(1.0, (sTarget - s0) / segLen))
                : 0.0;

            const int i0 = segs[segIdx].first;
            const int i1 = segs[segIdx].second;
            const V3 p0 = rr.film.verts[i0];
            const V3 p1 = rr.film.verts[i1];
            const V3 pMesh = p0 * (1.0 - alpha) + p1 * alpha;

            const V3 nRaw = rr.filmNormals[i0] * (1.0 - alpha) + rr.filmNormals[i1] * alpha;
            const double nLen = deform::norm(nRaw);
            if (!(nLen > 1e-12) || !std::isfinite(nLen))
                throw std::runtime_error("Droplets encountered zero surface normal at birth site");
            const V3 nSurf = nRaw / nLen;

            const V3 eVec = p1 - p0;
            const double eLen = deform::norm(eVec);
            if (!(eLen > 1e-12) || !std::isfinite(eLen))
                throw std::runtime_error("Droplets encountered zero loop edge at birth site");
            const V3 tEdge = eVec / eLen;

            // Surface tangent perpendicular to loop pointing toward surviving film.
            V3 bRaw = deform::cross(nSurf, tEdge);
            const double bLen = deform::norm(bRaw);
            if (!(bLen > 1e-12) || !std::isfinite(bLen))
                throw std::runtime_error("Droplets encountered degenerate tangent frame at birth site");
            V3 bDir = bRaw / bLen;
            auto cit = triCentroids.find(deform::edgeKey(i0, i1));
            if (cit != triCentroids.end()) {
                const V3 mid = (p0 + p1) * 0.5;
                if (deform::dot(bDir, cit->second - mid) < 0.0) {
                    bDir = bDir * -1.0;
                }
            }

            const double hOpt = rr.filmOptH[i0] * (1.0 - alpha) + rr.filmOptH[i1] * alpha;
            if (!(hOpt > 0.0) || !std::isfinite(hOpt))
                throw std::runtime_error("Droplets encountered invalid interpolated thickness at birth site");
            const double uTC = rupture::taylorCulickSpeed(p.tension, hOpt);

            const V3 v0 = bDir * uTC + nSurf * uNorm;
            const V3 x0 = pMesh * p.radius + nSurf * (a + dDrop);
            if (!isFiniteV3(x0) || !isFiniteV3(v0))
                throw std::runtime_error("Droplets computed non-finite birth state");

            const double ageS = tReqS - tickS;
            if (ageS < -1e-12)
                throw std::runtime_error("Droplets encountered negative particle age");
            const double u = ageS > 0.0 ? ageS : 0.0;
            const V3 xCur = x0 + v0 * u + gVec * (0.5 * u * u);
            const V3 vCur = v0 + gVec * u;
            if (!isFiniteV3(xCur) || !isFiniteV3(vCur))
                throw std::runtime_error("Droplets computed non-finite trajectory state");

            Particle drop;
            drop.id = encodeParticleId(sphereId, k, j);
            drop.sphere = sphereId;
            drop.tick = k;
            drop.site = j;
            drop.birthS = tickS;
            drop.radiusM = dDrop;
            drop.volM3 = vDrop;
            drop.soap = sDrop;
            drop.massKg = mDrop;
            drop.x0M = x0;
            drop.v0Ms = v0;
            drop.xM = xCur;
            drop.vMs = vCur;
            out.particles.push_back(drop);

            eventShedVol += vDrop;
            eventShedSoap += sDrop;
        }

        out.events.push_back(EventRecord{
            k, tickMs, L, vAvail, a, growth, N, eventShedVol, eventShedSoap
        });
        shedVolTotal += eventShedVol;
        shedSoapTotal += eventShedSoap;
        out.stats.lastBirthMs = tickMs;
        growth = 0.0;
    }

    out.stats.ticksEvaluated = nTicks;
    out.stats.eventCount = int(out.events.size());
    out.stats.particleCount = int(out.particles.size());

    if (out.particles.empty()) {
        // No cohort emitted before requested time: preserve exact milestone 5 state.
        out.stats.replayMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tStart).count();
        return out;
    }

    // Independently sum volumes from particle radii and soap from individual records.
    double sumDropVolFromRadii = 0.0;
    double sumDropSoap = 0.0;
    for (const auto& drop : out.particles) {
        const double d = drop.radiusM;
        sumDropVolFromRadii += (4.0 / 3.0) * kPi * d * d * d;
        sumDropSoap += drop.soap;
    }

    const double remVol = rawRupture.stats.rimVolM3 - sumDropVolFromRadii;
    const double remSoap = rawRupture.stats.rimSoap - sumDropSoap;
    if (!(remVol > 0.0) || !std::isfinite(remVol) || !(remSoap >= 0.0) || !std::isfinite(remSoap))
        throw std::runtime_error("Droplets exhausted remaining rim inventory at requested time");

    // Rebuild the rim tube(s) using only the remaining volume and total perimeter.
    rupture::RimMesh newRim = (rawRupture.stats.boundaryLoops > 1 || rawRupture.loop.empty())
        ? rupture::buildRimTubes(rawRupture.film, rawRupture.filmNormals, rawRupture.loops,
                                 remVol, rawRupture.stats.perimeterM, p.radius)
        : rupture::buildRimTube(rawRupture.film, rawRupture.filmNormals, rawRupture.loop,
                                remVol, rawRupture.stats.perimeterM, p.radius);

    const double initVol = rawRupture.stats.initVolM3;
    const double initSoap = rawRupture.stats.initSoap;
    const double retVol = rawRupture.stats.retainedVolM3;
    const double retSoap = rawRupture.stats.retainedSoap;

    const double liquidErr = initVol > 0.0
        ? ((retVol + remVol + sumDropVolFromRadii) - initVol) / initVol
        : 0.0;
    const double soapErr = initSoap > 0.0
        ? ((retSoap + remSoap + sumDropSoap) - initSoap) / initSoap
        : 0.0;
    const double tubeVolErr = remVol > 0.0
        ? (newRim.tubeVolumePhys - remVol) / remVol
        : 0.0;

    rawRupture.rim = std::move(newRim);
    rawRupture.stats.rimFaces = int(rawRupture.rim.tris.size());
    rawRupture.stats.rimRadiusM = rawRupture.rim.radiusPhys;
    rawRupture.stats.rimVolM3 = remVol;
    rawRupture.stats.rimTubeVolM3 = rawRupture.rim.tubeVolumePhys;
    rawRupture.stats.rimMassKg = kLiquidDensity * remVol;
    rawRupture.stats.rimSoap = remSoap;
    rawRupture.stats.liquidErr = liquidErr;
    rawRupture.stats.soapErr = soapErr;
    rawRupture.stats.tubeVolErr = tubeVolErr;

    out.stats.active = true;
    out.stats.shedVolM3 = shedVolTotal;
    out.stats.shedVolFromRadiiM3 = sumDropVolFromRadii;
    out.stats.shedMassKg = kLiquidDensity * sumDropVolFromRadii;
    out.stats.shedSoap = sumDropSoap;
    out.stats.liquidErr = liquidErr;
    out.stats.soapErr = soapErr;
    out.stats.replayMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tStart).count();
    return out;
}

inline void validateDragParams(const DragParams& p) {
    if (!std::isfinite(p.scale) || p.scale < 0.0 || p.scale > 2.0)
        throw std::runtime_error("CS184_FILM_DROP_DRAG_SCALE must be finite and in [0, 2]");
}

inline void integrateParticleDrag(Particle& drop,
                                  double tReqS,
                                  const V3& gVec,
                                  const DragParams& p,
                                  bool allowHighReCap,
                                  double& maxRe,
                                  double& sumShortfall,
                                  double& maxShortfall,
                                  double& sumSpeedRatio,
                                  V3& impulseKgMs) {
    auto dragCoeff = [&](double re, double r, double speed) -> double {
        if (allowHighReCap && re > kDragMaxRe) {
            // For the large final coalesced drop only, use Schiller-Naumann up
            // to Re=800 and a constant sphere drag coefficient Cd=0.44 above 800.
            return p.scale * 0.5 * kDragAirDensity * kDragHighReCd * kPi * r * r * speed;
        }
        return p.scale * 6.0 * kPi * kDragAirViscosity * r
             * (1.0 + 0.15 * std::pow(re, 0.687));
    };

    auto evalAccel = [&](V3 v, double r, double m) -> V3 {
        const double speed = deform::norm(v);
        const double re = (2.0 * kDragAirDensity * r * speed) / kDragAirViscosity;
        if (!std::isfinite(re) || (!allowHighReCap && re > kDragMaxRe)) {
            throw std::runtime_error(
                "Droplet air drag Reynolds number Re=" + std::to_string(re)
                + " exceeds Schiller-Naumann limit of 800. "
                + "Reduce CS184_FILM_RUPTURE_MS or disable CS184_FILM_DROP_DRAG.");
        }
        if (re > maxRe) maxRe = re;
        const double coeff = dragCoeff(re, r, speed);
        return gVec - v * (coeff / m);
    };

    if (!(drop.radiusM > 0.0) || !std::isfinite(drop.radiusM))
        throw std::runtime_error("Droplet air drag encountered invalid droplet radius");
    if (!(drop.massKg > 0.0) || !std::isfinite(drop.massKg))
        throw std::runtime_error("Droplet air drag encountered invalid droplet mass");
    if (!isFiniteV3(drop.x0M) || !isFiniteV3(drop.v0Ms))
        throw std::runtime_error("Droplet air drag encountered non-finite birth state");

    const double age = tReqS - drop.birthS;
    if (age < -1e-12)
        throw std::runtime_error("Droplet air drag encountered particle born after query time");
    const double u = age > 0.0 ? age : 0.0;

    const V3 xBal = drop.x0M + drop.v0Ms * u + gVec * (0.5 * u * u);
    const V3 vBal = drop.v0Ms + gVec * u;

    if (u == 0.0) {
        drop.xM = drop.x0M;
        drop.vMs = drop.v0Ms;
    } else {
        const double v0Speed = deform::norm(drop.v0Ms);
        const double re0 = (2.0 * kDragAirDensity * drop.radiusM * v0Speed) / kDragAirViscosity;
        if (!std::isfinite(re0) || (!allowHighReCap && re0 > kDragMaxRe)) {
            throw std::runtime_error(
                "Droplet air drag Reynolds number Re=" + std::to_string(re0)
                + " exceeds Schiller-Naumann limit of 800. "
                + "Reduce CS184_FILM_RUPTURE_MS or disable CS184_FILM_DROP_DRAG.");
        }
        if (re0 > maxRe) maxRe = re0;
        const double c0 = dragCoeff(re0, drop.radiusM, v0Speed);
        const double tau0 = drop.massKg / c0;
        const double hMax = (std::min)(kDragMaxStepS, 0.1 * tau0);
        if (!(hMax > 0.0) || !std::isfinite(hMax))
            throw std::runtime_error("Droplet air drag computed invalid RK4 step size");
        const double rawSteps = std::ceil(u / hMax);
        if (!std::isfinite(rawSteps) || rawSteps > double(kDragMaxSteps)) {
            throw std::runtime_error(
                "Droplet air drag requires over " + std::to_string(kDragMaxSteps)
                + " RK4 steps for one particle. Reduce CS184_FILM_RUPTURE_MS or disable CS184_FILM_DROP_DRAG.");
        }
        const int nSteps = (std::max)(1, int(rawSteps));
        const double dt = u / double(nSteps);

        V3 x = drop.x0M;
        V3 v = drop.v0Ms;
        for (int s = 0; s < nSteps; ++s) {
            const V3 k1v = evalAccel(v, drop.radiusM, drop.massKg);
            const V3 k1x = v;

            const V3 v2 = v + k1v * (0.5 * dt);
            const V3 k2v = evalAccel(v2, drop.radiusM, drop.massKg);
            const V3 k2x = v2;

            const V3 v3 = v + k2v * (0.5 * dt);
            const V3 k3v = evalAccel(v3, drop.radiusM, drop.massKg);
            const V3 k3x = v3;

            const V3 v4 = v + k3v * dt;
            const V3 k4v = evalAccel(v4, drop.radiusM, drop.massKg);
            const V3 k4x = v4;

            x = x + (k1x + k2x * 2.0 + k3x * 2.0 + k4x) * (dt / 6.0);
            v = v + (k1v + k2v * 2.0 + k3v * 2.0 + k4v) * (dt / 6.0);
        }
        if (!isFiniteV3(x) || !isFiniteV3(v))
            throw std::runtime_error("Droplet air drag computed non-finite trajectory state");
        drop.xM = x;
        drop.vMs = v;
    }

    const double shortfall = deform::norm(xBal - drop.xM);
    sumShortfall += shortfall;
    if (shortfall > maxShortfall) maxShortfall = shortfall;
    const double balSpeed = deform::norm(vBal);
    const double speedRatio = (balSpeed > 0.0) ? (deform::norm(drop.vMs) / balSpeed) : 1.0;
    sumSpeedRatio += speedRatio;
    impulseKgMs = impulseKgMs + (drop.vMs - vBal) * drop.massKg;
}

// Integrate detached droplets from immutable birth states (x0M, v0Ms at birthS)
// to tReqS under gravity and still-air Schiller-Naumann drag using classic RK4.
// Only xM and vMs are overwritten. Returns exact no-op stats when scale == 0.
inline DragStats applyDrag(std::vector<Particle>& particles,
                           double tReqS,
                           double gravity,
                           const DragParams& p) {
    validateDragParams(p);
    if (!std::isfinite(tReqS) || tReqS < 0.0)
        throw std::runtime_error("Droplet air drag requires finite non-negative query time");
    if (!std::isfinite(gravity))
        throw std::runtime_error("Droplet air drag requires finite CS184_FILM_GRAVITY");

    DragStats stats;
    stats.scale = p.scale;
    stats.particles = int(particles.size());
    if (!p.enabled || p.scale == 0.0 || particles.empty()) {
        return stats;
    }

    stats.active = true;
    const V3 gVec = {0.0, -gravity, 0.0};
    double sumShortfall = 0.0;
    double sumSpeedRatio = 0.0;

    for (auto& drop : particles) {
        integrateParticleDrag(drop, tReqS, gVec, p, /*allowHighReCap=*/false,
                              stats.maxRe, sumShortfall, stats.maxShortfallM,
                              sumSpeedRatio, stats.impulseKgMs);
    }

    stats.meanShortfallM = sumShortfall / double(particles.size());
    stats.meanSpeedRatio = sumSpeedRatio / double(particles.size());
    return stats;
}

// Closest point on triangle (a, b, c) to point p (Ericson, Real-Time Collision Detection).
inline V3 closestPointOnTriangle(const V3& p, const V3& a, const V3& b, const V3& c) {
    const V3 ab = b - a;
    const V3 ac = c - a;
    const V3 ap = p - a;
    const double d1 = deform::dot(ab, ap);
    const double d2 = deform::dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return a;

    const V3 bp = p - b;
    const double d3 = deform::dot(ab, bp);
    const double d4 = deform::dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return b;

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double v = d1 / (d1 - d3);
        return a + ab * v;
    }

    const V3 cp = p - c;
    const double d5 = deform::dot(ab, cp);
    const double d6 = deform::dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return c;

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double w = d2 / (d2 - d6);
        return a + ac * w;
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    const double denomSum = va + vb + vc;
    if (!(std::abs(denomSum) > 0.0) || !std::isfinite(denomSum)) return a;
    const double denom = 1.0 / denomSum;
    const double v = vb * denom;
    const double w = vc * denom;
    return a + ab * v + ac * w;
}

// Check if a sphere at pos moving with vel touches any room triangle (distance <= radius)
// while moving towards that triangle. Drops in contact moving away are not held.
inline bool checkLastDropContact(const V3& pos,
                                 const V3& vel,
                                 double radius,
                                 const std::vector<RoomTri>& tris,
                                 V3& outSnapPos) {
    bool hit = false;
    bool haveBest = false;
    double bestD2 = radius * radius;
    V3 bestQ{};
    V3 bestN{};
    for (const auto& tri : tris) {
        const V3 q = closestPointOnTriangle(pos, tri.a, tri.b, tri.c);
        const V3 diff = pos - q;
        const double d2 = deform::norm2(diff);
        if (d2 > radius * radius) continue;
        V3 n{};
        if (d2 > 1e-24) {
            n = diff / std::sqrt(d2);
            if (!(deform::dot(vel, n) < 0.0)) continue;
        } else {
            const V3 fn = deform::cross(tri.b - tri.a, tri.c - tri.a);
            const double fnLen = deform::norm(fn);
            if (!(fnLen > 1e-24)) continue;
            if (deform::norm2(vel) == 0.0) continue;
            n = fn / fnLen;
            if (deform::dot(vel, n) > 0.0) n = n * -1.0;
        }
        hit = true;
        if (!haveBest || d2 < bestD2) {
            haveBest = true;
            bestD2 = d2;
            bestQ = q;
            bestN = n;
        }
    }
    if (hit && haveBest) {
        const double d = std::sqrt(bestD2);
        outSnapPos = (d > 1e-12 && d < radius) ? (bestQ + bestN * radius) : pos;
    }
    return hit;
}

// Advance a last-drop state (x, v) by dt > 0 using either ballistic motion or the
// existing RK4 drag model (Schiller-Naumann up to Re=800, constant Cd=0.44 above).
inline void stepLastDropState(V3& x,
                              V3& v,
                              double dt,
                              double radiusM,
                              double massKg,
                              const V3& gVec,
                              const DragParams& p) {
    if (dt <= 0.0) return;
    if (!p.enabled || p.scale == 0.0) {
        x = x + v * dt + gVec * (0.5 * dt * dt);
        v = v + gVec * dt;
        if (!isFiniteV3(x) || !isFiniteV3(v))
            throw std::runtime_error("Last drop computed non-finite ballistic state");
        return;
    }

    auto dragCoeff = [&](double re, double r, double speed) -> double {
        if (re > kDragMaxRe) {
            return p.scale * 0.5 * kDragAirDensity * kDragHighReCd * kPi * r * r * speed;
        }
        return p.scale * 6.0 * kPi * kDragAirViscosity * r
             * (1.0 + 0.15 * std::pow(re, 0.687));
    };

    auto evalAccel = [&](V3 vel) -> V3 {
        const double speed = deform::norm(vel);
        const double re = (2.0 * kDragAirDensity * radiusM * speed) / kDragAirViscosity;
        if (!std::isfinite(re))
            throw std::runtime_error("Last drop air drag Reynolds number became non-finite");
        const double coeff = dragCoeff(re, radiusM, speed);
        return gVec - vel * (coeff / massKg);
    };

    const double v0Speed = deform::norm(v);
    const double re0 = (2.0 * kDragAirDensity * radiusM * v0Speed) / kDragAirViscosity;
    if (!std::isfinite(re0))
        throw std::runtime_error("Last drop air drag Reynolds number became non-finite");
    const double c0 = dragCoeff(re0, radiusM, v0Speed);
    const double tau0 = massKg / c0;
    const double hMax = (std::min)(kDragMaxStepS, 0.1 * tau0);
    if (!(hMax > 0.0) || !std::isfinite(hMax))
        throw std::runtime_error("Last drop air drag computed invalid RK4 step size");
    const double rawSteps = std::ceil(dt / hMax);
    if (!std::isfinite(rawSteps) || rawSteps > double(kDragMaxSteps))
        throw std::runtime_error("Last drop air drag exceeded RK4 step budget");
    const int nSteps = (std::max)(1, int(rawSteps));
    const double h = dt / double(nSteps);

    for (int s = 0; s < nSteps; ++s) {
        const V3 k1v = evalAccel(v);
        const V3 k1x = v;

        const V3 v2 = v + k1v * (0.5 * h);
        const V3 k2v = evalAccel(v2);
        const V3 k2x = v2;

        const V3 v3 = v + k2v * (0.5 * h);
        const V3 k3v = evalAccel(v3);
        const V3 k3x = v3;

        const V3 v4 = v + k3v * h;
        const V3 k4v = evalAccel(v4);
        const V3 k4x = v4;

        x = x + (k1x + k2x * 2.0 + k3x * 2.0 + k4x) * (h / 6.0);
        v = v + (k1v + k2v * 2.0 + k3v * 2.0 + k4v) * (h / 6.0);
    }
    if (!isFiniteV3(x) || !isFiniteV3(v))
        throw std::runtime_error("Last drop air drag computed non-finite trajectory state");
}

// Advance the final coalesced drop from birth in fixed 0.25 ms slices plus one
// partial slice to tReqS, stopping at the first room triangle it touches while
// moving towards it. Landing time within the slice is found by bisection to 1 us.
inline LastDropLanding advanceLastDrop(Particle& lastDrop,
                                       double tReqS,
                                       double gravity,
                                       const DragParams& p,
                                       const std::vector<RoomTri>& roomTris) {
    validateDragParams(p);
    if (!std::isfinite(tReqS) || tReqS < 0.0)
        throw std::runtime_error("Last drop transport requires finite non-negative query time");
    if (!std::isfinite(gravity))
        throw std::runtime_error("Last drop transport requires finite CS184_FILM_GRAVITY");
    if (!(lastDrop.radiusM > 0.0) || !std::isfinite(lastDrop.radiusM))
        throw std::runtime_error("Last drop transport encountered invalid drop radius");
    if (!(lastDrop.massKg > 0.0) || !std::isfinite(lastDrop.massKg))
        throw std::runtime_error("Last drop transport encountered invalid drop mass");
    if (!isFiniteV3(lastDrop.x0M) || !isFiniteV3(lastDrop.v0Ms))
        throw std::runtime_error("Last drop transport encountered non-finite birth state");

    const double age = tReqS - lastDrop.birthS;
    if (age < -1e-12)
        throw std::runtime_error("Last drop transport encountered negative particle age");
    const double u = age > 0.0 ? age : 0.0;

    LastDropLanding landing;
    V3 x = lastDrop.x0M;
    V3 v = lastDrop.v0Ms;

    V3 snapPos = x;
    if (!roomTris.empty() && checkLastDropContact(x, v, lastDrop.radiusM, roomTris, snapPos)) {
        lastDrop.xM = snapPos;
        lastDrop.vMs = V3{};
        landing.landed = true;
        landing.landMs = lastDrop.birthS * 1e3;
        return landing;
    }

    if (u <= 0.0) {
        lastDrop.xM = x;
        lastDrop.vMs = v;
        return landing;
    }

    const V3 gVec = {0.0, -gravity, 0.0};
    double tCur = 0.0;
    while (tCur < u) {
        const double rem = u - tCur;
        const double dt = (rem > kLastDropSliceS) ? kLastDropSliceS : rem;
        V3 xNext = x;
        V3 vNext = v;
        stepLastDropState(xNext, vNext, dt, lastDrop.radiusM, lastDrop.massKg, gVec, p);

        if (!roomTris.empty() && checkLastDropContact(xNext, vNext, lastDrop.radiusM, roomTris, snapPos)) {
            double lo = 0.0;
            double hi = dt;
            V3 hitSnap = snapPos;
            while (hi - lo > kLastDropBisectTolS) {
                const double mid = 0.5 * (lo + hi);
                V3 xm = x;
                V3 vm = v;
                stepLastDropState(xm, vm, mid, lastDrop.radiusM, lastDrop.massKg, gVec, p);
                V3 midSnap = xm;
                if (checkLastDropContact(xm, vm, lastDrop.radiusM, roomTris, midSnap)) {
                    hi = mid;
                    hitSnap = midSnap;
                } else {
                    lo = mid;
                }
            }
            lastDrop.xM = hitSnap;
            lastDrop.vMs = V3{};
            landing.landed = true;
            landing.landMs = (lastDrop.birthS + tCur + hi) * 1e3;
            return landing;
        }

        x = xNext;
        v = vNext;
        tCur += dt;
    }

    lastDrop.xM = x;
    lastDrop.vMs = v;
    return landing;
}

} // namespace droplets
} // namespace film
