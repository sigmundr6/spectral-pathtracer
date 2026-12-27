#include "optics/rays.h"
#include "optics/assembly_data.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace optics {
namespace {

constexpr int kRaysFormatVersion = 1;

double cleanZero(double v) {
  return v == 0.0 ? 0.0 : v;
}

std::string formatRoundTrip(double v) {
  if (!std::isfinite(v)) {
    throw std::runtime_error("Cannot format non-finite ray value");
  }
  std::ostringstream ss;
  ss.imbue(std::locale::classic());
  ss << std::setprecision(std::numeric_limits<double>::max_digits10) << cleanZero(v);
  return ss.str();
}

std::string sanitizeToken(const std::string& s) {
  if (s.empty()) {
    return "-";
  }
  for (char ch : s) {
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
      throw std::runtime_error("Ray token contains whitespace: '" + s + "'");
    }
  }
  return s;
}

void writeFileStrict(const std::string& path, const std::string& content) {
  if (path.empty()) {
    throw std::runtime_error("Ray output path must not be empty");
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("Cannot open ray output file for writing: " + path);
  }
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  out.flush();
  if (!out) {
    throw std::runtime_error("Failed writing ray output file: " + path);
  }
}

enum class PrimKind {
  None,
  Cap,
  Tri,
};

struct HitInfo {
  bool hit = false;
  double t = 0.0;
  Vec3 position;
  Vec3 normal; // Geometric normal oriented from back -> front
  PrimKind kind = PrimKind::None;
  size_t index = 0;
  std::string part;
  std::string surface;
};

bool intersectCap(const CapRecord& cap,
                  const Vec3& origin,
                  const Vec3& dir,
                  double minT,
                  double bestT,
                  HitInfo& out) {
  const Vec3 oc = origin - cap.center;
  const double b = dot(oc, dir);
  const double oc2 = dot(oc, oc);
  const double r2 = cap.radius * cap.radius;
  const double c = oc2 - r2;
  const double disc = b * b - c;
  if (disc < 0.0) {
    return false;
  }
  const double sq = std::sqrt(disc);
  double t0 = 0.0;
  double t1 = 0.0;
  if (b >= 0.0) {
    t0 = -b - sq;
    t1 = (t0 != 0.0) ? (c / t0) : 0.0;
  } else {
    t1 = -b + sq;
    t0 = (t1 != 0.0) ? (c / t1) : 0.0;
  }
  if (t0 > t1) {
    std::swap(t0, t1);
  }

  const double half2 = cap.half * cap.half;
  const double candidates[2] = {t0, t1};
  for (double t : candidates) {
    if (!std::isfinite(t) || t <= minT || t >= bestT) {
      continue;
    }
    const Vec3 p = origin + dir * t;
    const Vec3 rel = p - cap.center;
    const double proj = dot(rel, cap.axis);
    if (proj <= 0.0) {
      continue;
    }
    const Vec3 perp = rel - cap.axis * proj;
    if (dot(perp, perp) > half2) {
      continue;
    }
    const double len = norm(rel);
    if (!(len > 0.0) || !std::isfinite(len)) {
      continue;
    }
    out.hit = true;
    out.t = t;
    out.position = p;
    out.normal = rel * (1.0 / len);
    out.kind = PrimKind::Cap;
    out.part = cap.partName;
    out.surface = cap.surface;
    return true;
  }
  return false;
}

bool intersectTri(const TriRecord& tri,
                  const Vec3& origin,
                  const Vec3& dir,
                  double minT,
                  double bestT,
                  HitInfo& out) {
  constexpr double kDetEps = 1e-15;
  constexpr double kBaryEps = 1e-12;

  const Vec3 e1 = tri.v1 - tri.v0;
  const Vec3 e2 = tri.v2 - tri.v0;
  const Vec3 pvec = cross(dir, e2);
  const double det = dot(e1, pvec);
  if (!std::isfinite(det) || std::abs(det) < kDetEps) {
    return false;
  }
  const double invDet = 1.0 / det;
  const Vec3 tvec = origin - tri.v0;
  const double u = dot(tvec, pvec) * invDet;
  if (u < -kBaryEps || u > 1.0 + kBaryEps) {
    return false;
  }
  const Vec3 qvec = cross(tvec, e1);
  const double v = dot(dir, qvec) * invDet;
  if (v < -kBaryEps || u + v > 1.0 + kBaryEps) {
    return false;
  }
  const double t = dot(e2, qvec) * invDet;
  if (!std::isfinite(t) || t <= minT || t >= bestT) {
    return false;
  }
  const Vec3 rawN = cross(e1, e2);
  const double nLen = norm(rawN);
  if (!(nLen > kDetEps) || !std::isfinite(nLen)) {
    return false;
  }
  out.hit = true;
  out.t = t;
  out.position = origin + dir * t;
  out.normal = rawN * (1.0 / nLen);
  out.kind = PrimKind::Tri;
  out.part = tri.partName;
  out.surface = tri.surface;
  return true;
}

bool isFiniteVec(const Vec3& v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

double computeFrontZ(const Assembly& assembly,
                     const std::unordered_map<std::string, const DiffuseRecord*>& diffMap) {
  bool found = false;
  double maxZ = 0.0;
  auto consider = [&](double z) {
    if (!found || z > maxZ) {
      maxZ = z;
      found = true;
    }
  };

  for (const auto& cap : assembly.caps) {
    const Vec3 pole = cap.center + cap.axis * cap.radius;
    consider(pole.z);
  }
  for (const auto& tri : assembly.tris) {
    const bool isApertureStop =
        tri.partName == "housing_aperture_stop" ||
        tri.partName == "left_housing_aperture_stop" ||
        tri.partName == "right_housing_aperture_stop";
    if (!diffMap.count(tri.surface) || isApertureStop) {
      consider(tri.v0.z);
      consider(tri.v1.z);
      consider(tri.v2.z);
    }
  }
  if (!found) {
    for (const auto& tri : assembly.tris) {
      consider(tri.v0.z);
      consider(tri.v1.z);
      consider(tri.v2.z);
    }
  }
  return maxZ;
}

void validateAssemblyAndOptions(const Assembly& assembly, const RayTraceOptions& options) {
  if (options.bandIndex < 0 || options.bandIndex >= kNumBands ||
      options.bandIndex >= data::kNumBands) {
    throw std::runtime_error("Ray trace bandIndex out of range");
  }
  if (!std::isfinite(options.rayY) ||
      !std::isfinite(options.incidentLengthMm) || !(options.incidentLengthMm > 0.0) ||
      !std::isfinite(options.exitLengthMm) || !(options.exitLengthMm > 0.0) ||
      !std::isfinite(options.hitEpsilonMm) || !(options.hitEpsilonMm > 0.0) ||
      options.maxEvents < 1) {
    throw std::runtime_error("Invalid ray trace options");
  }
  for (double x : options.rayXs) {
    if (!std::isfinite(x)) {
      throw std::runtime_error("Ray starting x position must be finite");
    }
  }
  for (const auto& cap : assembly.caps) {
    if (!isFiniteVec(cap.center) || !isFiniteVec(cap.axis) ||
        !std::isfinite(cap.radius) || !(cap.radius > 0.0) ||
        !std::isfinite(cap.half) || !(cap.half > 0.0) || !(cap.half < cap.radius)) {
      throw std::runtime_error("Invalid spherical cap geometry in ray trace: " + cap.partName);
    }
  }
  for (const auto& tri : assembly.tris) {
    if (!isFiniteVec(tri.v0) || !isFiniteVec(tri.v1) || !isFiniteVec(tri.v2)) {
      throw std::runtime_error("Invalid triangle vertex in ray trace: " + tri.partName);
    }
  }
}

RayPath traceRayWithMaps(
    const Assembly& assembly,
    const std::unordered_map<std::string, const MaterialRecord*>& matMap,
    const std::unordered_map<std::string, const DiffuseRecord*>& diffMap,
    const std::unordered_map<std::string, const SurfaceRecord*>& surfMap,
    int index,
    const Vec3& startPosition,
    const Vec3& startDirection,
    const RayTraceOptions& options) {
  if (!isFiniteVec(startPosition) || !isFiniteVec(startDirection)) {
    throw std::runtime_error("Ray start position and direction must be finite");
  }
  const Vec3 startDir = normalized(startDirection);

  RayPath path;
  path.index = index;
  path.startPosition = startPosition;
  path.startDirection = startDir;
  path.points.push_back({path.startPosition, "start", "-", "-"});

  Vec3 origin = path.startPosition;
  Vec3 dir = startDir;
  bool finished = false;

  for (int step = 0; step < options.maxEvents; ++step) {
    HitInfo best;
    best.t = std::numeric_limits<double>::infinity();

    for (size_t ci = 0; ci < assembly.caps.size(); ++ci) {
      HitInfo candidate;
      if (intersectCap(assembly.caps[ci], origin, dir, options.hitEpsilonMm, best.t, candidate)) {
        candidate.index = ci;
        best = candidate;
      }
    }
    for (size_t ti = 0; ti < assembly.tris.size(); ++ti) {
      HitInfo candidate;
      if (intersectTri(assembly.tris[ti], origin, dir, options.hitEpsilonMm, best.t, candidate)) {
        candidate.index = ti;
        best = candidate;
      }
    }

    if (!best.hit) {
      const Vec3 exitPos = origin + dir * options.exitLengthMm;
      path.points.push_back({exitPos, "escape", "-", "-"});
      path.termination = "escape";
      finished = true;
      break;
    }

    if (diffMap.count(best.surface)) {
      path.points.push_back({best.position, "black", best.part, best.surface});
      path.termination = "black";
      finished = true;
      break;
    }

    auto surfIt = surfMap.find(best.surface);
    if (surfIt == surfMap.end()) {
      path.points.push_back({best.position, "invalid", best.part, best.surface});
      path.termination = "invalid";
      finished = true;
      break;
    }
    const SurfaceRecord& surf = *surfIt->second;

    const double dDotN = dot(dir, best.normal);
    if (!std::isfinite(dDotN) || std::abs(dDotN) < 1e-15) {
      path.points.push_back({best.position, "invalid", best.part, best.surface});
      path.termination = "invalid";
      finished = true;
      break;
    }

    const bool hittingFront = dDotN < 0.0;
    const std::string& m1Name = hittingFront ? surf.front : surf.back;
    const std::string& m2Name = hittingFront ? surf.back : surf.front;
    const Vec3 nIn = hittingFront ? best.normal : -best.normal;

    auto m1It = matMap.find(m1Name);
    auto m2It = matMap.find(m2Name);
    if (m1It == matMap.end() || m2It == matMap.end()) {
      path.points.push_back({best.position, "invalid", best.part, best.surface});
      path.termination = "invalid";
      finished = true;
      break;
    }
    const MaterialRecord& m1 = *m1It->second;
    const MaterialRecord& m2 = *m2It->second;

    Vec3 nextDir;
    std::string eventName;
    if (m1.isMetal || m2.isMetal) {
      const double dDotIn = dot(dir, nIn);
      nextDir = normalized(dir - nIn * (2.0 * dDotIn));
      eventName = "reflect";
      ++path.reflectionCount;
    } else {
      const double n1 = m1.n[options.bandIndex];
      const double n2 = m2.n[options.bandIndex];
      if (!std::isfinite(n1) || !std::isfinite(n2) || !(n1 > 0.0) || !(n2 > 0.0)) {
        path.points.push_back({best.position, "invalid", best.part, best.surface});
        path.termination = "invalid";
        finished = true;
        break;
      }
      const double cosI = std::clamp(-dot(dir, nIn), 0.0, 1.0);
      const double eta = n1 / n2;
      const double sin2T = eta * eta * (1.0 - cosI * cosI);
      if (sin2T >= 1.0) {
        const double dDotIn = dot(dir, nIn);
        nextDir = normalized(dir - nIn * (2.0 * dDotIn));
        eventName = "tir";
        ++path.reflectionCount;
      } else {
        const double cosT = std::sqrt(std::max(0.0, 1.0 - sin2T));
        nextDir = normalized(dir * eta + nIn * (eta * cosI - cosT));
        eventName = "refract";
        ++path.refractionCount;
      }
    }

    if (!isFiniteVec(nextDir)) {
      path.points.push_back({best.position, "invalid", best.part, best.surface});
      path.termination = "invalid";
      finished = true;
      break;
    }

    path.points.push_back({best.position, eventName, best.part, best.surface});
    origin = best.position;
    dir = nextDir;
  }

  if (!finished) {
    path.points.push_back({origin + dir * options.exitLengthMm, "limit", "-", "-"});
    path.termination = "limit";
  }

  return path;
}

} // namespace

double computeOpticalFrontZ(const Assembly& assembly) {
  std::unordered_map<std::string, const DiffuseRecord*> diffMap;
  for (const auto& diff : assembly.diffuses) {
    diffMap[diff.name] = &diff;
  }
  return computeFrontZ(assembly, diffMap);
}

RayPath traceSingleOpticalRay(const Assembly& assembly,
                              int index,
                              const Vec3& startPosition,
                              const Vec3& startDirection,
                              const RayTraceOptions& options) {
  validateAssemblyAndOptions(assembly, options);
  std::unordered_map<std::string, const MaterialRecord*> matMap;
  for (const auto& mat : assembly.materials) {
    matMap[mat.name] = &mat;
  }
  std::unordered_map<std::string, const DiffuseRecord*> diffMap;
  for (const auto& diff : assembly.diffuses) {
    diffMap[diff.name] = &diff;
  }
  std::unordered_map<std::string, const SurfaceRecord*> surfMap;
  for (const auto& surf : assembly.surfaces) {
    surfMap[surf.name] = &surf;
  }
  return traceRayWithMaps(
      assembly, matMap, diffMap, surfMap, index, startPosition, startDirection, options);
}

std::string RayBundle::format() const {
  if (version != kRaysFormatVersion) {
    throw std::runtime_error("Unsupported ray bundle version");
  }
  std::ostringstream ss;
  ss.imbue(std::locale::classic());
  ss << "optics_rays " << version << '\n';
  ss << "design " << designName(design) << '\n';
  ss << "wavelength_nm " << formatRoundTrip(wavelengthNm) << '\n';
  ss << "frame renderer_mm\n";
  ss << "ray_count " << rays.size() << '\n';

  for (const auto& ray : rays) {
    ss << "ray " << ray.index
       << ' ' << formatRoundTrip(ray.startPosition.x)
       << ' ' << formatRoundTrip(ray.startPosition.y)
       << ' ' << formatRoundTrip(ray.startPosition.z)
       << ' ' << formatRoundTrip(ray.startDirection.x)
       << ' ' << formatRoundTrip(ray.startDirection.y)
       << ' ' << formatRoundTrip(ray.startDirection.z) << '\n';
    for (size_t seq = 0; seq < ray.points.size(); ++seq) {
      const auto& pt = ray.points[seq];
      ss << "point " << ray.index << ' ' << seq
         << ' ' << formatRoundTrip(pt.position.x)
         << ' ' << formatRoundTrip(pt.position.y)
         << ' ' << formatRoundTrip(pt.position.z)
         << ' ' << sanitizeToken(pt.event)
         << ' ' << sanitizeToken(pt.part)
         << ' ' << sanitizeToken(pt.surface) << '\n';
    }
    ss << "end " << ray.index
       << ' ' << sanitizeToken(ray.termination)
       << ' ' << ray.refractionCount
       << ' ' << ray.reflectionCount << '\n';
  }
  return ss.str();
}

void RayBundle::write(const std::string& path) const {
  writeFileStrict(path, format());
}

RayBundle traceOpticalRays(const Assembly& assembly, const RayTraceOptions& options) {
  validateAssemblyAndOptions(assembly, options);

  RayBundle bundle;
  bundle.version = kRaysFormatVersion;
  bundle.design = assembly.design;
  bundle.wavelengthNm = data::kBandsUm[options.bandIndex] * 1000.0;

  // Empty builds must not emit stray rays.
  if (assembly.caps.empty() && assembly.tris.empty()) {
    return bundle;
  }

  std::unordered_map<std::string, const MaterialRecord*> matMap;
  for (const auto& mat : assembly.materials) {
    matMap[mat.name] = &mat;
  }
  std::unordered_map<std::string, const DiffuseRecord*> diffMap;
  for (const auto& diff : assembly.diffuses) {
    diffMap[diff.name] = &diff;
  }
  std::unordered_map<std::string, const SurfaceRecord*> surfMap;
  for (const auto& surf : assembly.surfaces) {
    surfMap[surf.name] = &surf;
  }

  const double startZ = computeFrontZ(assembly, diffMap) + options.incidentLengthMm;
  const Vec3 startDir = {0.0, 0.0, -1.0};

  bundle.rays.reserve(options.rayXs.size());
  for (size_t ri = 0; ri < options.rayXs.size(); ++ri) {
    const Vec3 startPos = {options.rayXs[ri], options.rayY, startZ};
    bundle.rays.push_back(traceRayWithMaps(
        assembly, matMap, diffMap, surfMap, static_cast<int>(ri), startPos, startDir, options));
  }

  return bundle;
}

} // namespace optics
