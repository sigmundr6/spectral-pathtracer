#include "optics/pair.h"
#include "optics/assembly_data.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace optics {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kArcminToRad = kPi / (180.0 * 60.0);
constexpr double kRadToArcmin = (180.0 * 60.0) / kPi;
constexpr double kPorroRollRad = kPi / 4.0; // +45 deg about world +Z
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;

// Finite-difference step and iteration limits for 2x2 Newton collimation solve.
constexpr double kNewtonFdStepArcmin = 0.05;
constexpr double kNewtonDetMin = 1e-9;
constexpr double kNewtonMaxStepArcmin = 25.0;
constexpr int kNewtonMaxIterations = 12;

// Incoming angle perturbation for image lean Jacobian measurement.
constexpr double kLeanProbeDeg = 0.25;

double cleanZero(double v) {
  return v == 0.0 ? 0.0 : v;
}

std::string formatCoord(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.12g", cleanZero(v));
  return std::string(buf);
}

std::string formatArcmin(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.6f", cleanZero(v));
  return std::string(buf);
}

Vec3 rotateZ(const Vec3& v, double angleRad) {
  const double c = std::cos(angleRad);
  const double s = std::sin(angleRad);
  return {
      c * v.x - s * v.y,
      s * v.x + c * v.y,
      v.z,
  };
}

// Right-handed rotation R(yaw, pitch) = Rx(pitch) * Ry(yaw) around world axes.
// Positive yaw rotates +Z toward +X (left) and -Z toward -X.
// Positive pitch rotates +Z toward -Y (down) and -Z toward +Y.
Vec3 rotateYawPitch(const Vec3& v, double yawArcmin, double pitchArcmin) {
  const double ry = yawArcmin * kArcminToRad;
  const double rx = pitchArcmin * kArcminToRad;
  const double cy = std::cos(ry);
  const double sy = std::sin(ry);
  const double cx = std::cos(rx);
  const double sx = std::sin(rx);

  // Ry(yaw)
  const double x1 = cy * v.x + sy * v.z;
  const double y1 = v.y;
  const double z1 = -sy * v.x + cy * v.z;

  // Rx(pitch)
  return {
      x1,
      cx * y1 - sx * z1,
      sx * y1 + cx * z1,
  };
}

Vec3 rotatePrismError(const Vec3& v, const InternalErrors& err) {
  return rotateYawPitch(
      rotateZ(v, err.prismClockArcmin * kArcminToRad),
      err.prismYawArcmin,
      err.prismPitchArcmin);
}

void applyInternalErrors(Assembly& asmObj,
                         const AssemblyConfig& cfg,
                         const std::string& sidePrefix,
                         const InternalErrors& err) {
  if (!err.any()) {
    return;
  }

  const bool hasPrismErr =
      err.prismClockArcmin != 0.0 || err.prismYawArcmin != 0.0 || err.prismPitchArcmin != 0.0;
  if (hasPrismErr) {
    const std::string targetPart =
        sidePrefix + (cfg.design == Design::Roof
                          ? "schmidt_prism"
                          : (cfg.design == Design::AbbeKoenig ? "abbe_koenig_prism" : "porro_prism_2"));
    bool hasBounds = false;
    Vec3 minV;
    Vec3 maxV;
    std::vector<size_t> prismTriIndices;
    auto consider = [&](const Vec3& v) {
      if (!hasBounds) {
        minV = v;
        maxV = v;
        hasBounds = true;
      } else {
        minV.x = std::min(minV.x, v.x);
        minV.y = std::min(minV.y, v.y);
        minV.z = std::min(minV.z, v.z);
        maxV.x = std::max(maxV.x, v.x);
        maxV.y = std::max(maxV.y, v.y);
        maxV.z = std::max(maxV.z, v.z);
      }
    };

    for (size_t i = 0; i < asmObj.tris.size(); ++i) {
      const auto& tri = asmObj.tris[i];
      if (tri.owner == Component::Prism && tri.partName == targetPart) {
        consider(tri.v0);
        consider(tri.v1);
        consider(tri.v2);
        prismTriIndices.push_back(i);
      }
    }

    if (prismTriIndices.empty()) {
      throw std::runtime_error("Internal prism error requested but target prism '" +
                               targetPart + "' has no geometry");
    }

    // For roof design, find the Pechan "window" face looking at the Schmidt prism
    // from the unrotated geometry before applying the rotation.
    bool hasGapPlane = false;
    Vec3 gapPoint;
    Vec3 gapNormal;
    if (cfg.design == Design::Roof) {
      const std::string pechanPart = sidePrefix + "pechan_prism";
      double bestMinDist = std::numeric_limits<double>::infinity();
      for (const auto& tri : asmObj.tris) {
        if (tri.owner != Component::Prism || tri.partName != pechanPart || tri.surface != "window") {
          continue;
        }
        const Vec3 rawN = cross(tri.v1 - tri.v0, tri.v2 - tri.v0);
        const double rawLen = norm(rawN);
        if (!(rawLen > 0.0) || !std::isfinite(rawLen)) {
          continue;
        }
        const Vec3 n = rawN * (1.0 / rawLen);
        double minDist = std::numeric_limits<double>::infinity();
        for (size_t idx : prismTriIndices) {
          const auto& sTri = asmObj.tris[idx];
          minDist = std::min(minDist, dot(sTri.v0 - tri.v0, n));
          minDist = std::min(minDist, dot(sTri.v1 - tri.v0, n));
          minDist = std::min(minDist, dot(sTri.v2 - tri.v0, n));
        }
        if (minDist > 0.0 && minDist < bestMinDist) {
          bestMinDist = minDist;
          gapPoint = tri.v0;
          gapNormal = n;
          hasGapPlane = true;
        }
      }
      if (!hasGapPlane) {
        throw std::runtime_error("Cannot verify roof prism air gap: missing Pechan window face");
      }
    }

    const Vec3 pivot = (minV + maxV) * 0.5;
    for (size_t idx : prismTriIndices) {
      auto& tri = asmObj.tris[idx];
      tri.v0 = pivot + rotatePrismError(tri.v0 - pivot, err);
      tri.v1 = pivot + rotatePrismError(tri.v1 - pivot, err);
      tri.v2 = pivot + rotatePrismError(tri.v2 - pivot, err);
    }

    if (hasGapPlane) {
      for (size_t idx : prismTriIndices) {
        const auto& tri = asmObj.tris[idx];
        for (const Vec3& v : {tri.v0, tri.v1, tri.v2}) {
          if (dot(v - gapPoint, gapNormal) <= 0.0) {
            throw std::runtime_error("prism errors close the roof prism air gap");
          }
        }
      }
    }
  }

  const bool hasObjErr = err.objectiveXmm != 0.0 || err.objectiveYmm != 0.0;
  if (hasObjErr) {
    const Vec3 delta{err.objectiveXmm, err.objectiveYmm, 0.0};
    for (auto& cap : asmObj.caps) {
      if (cap.owner == Component::Objective) {
        cap.center = cap.center + delta;
      }
    }
    for (auto& tri : asmObj.tris) {
      if (tri.owner == Component::Objective) {
        tri.v0 = tri.v0 + delta;
        tri.v1 = tri.v1 + delta;
        tri.v2 = tri.v2 + delta;
      }
    }
  }
}

void scaleAssembly(Assembly& asmObj, double scale) {
  if (scale == 1.0) {
    return;
  }
  asmObj.eye = asmObj.eye * scale;
  asmObj.barrelShift = asmObj.barrelShift * scale;
  for (auto& cap : asmObj.caps) {
    cap.center = cap.center * scale;
    cap.radius *= scale;
    cap.half *= scale;
    cap.vertex *= scale;
    cap.signedRadius *= scale;
    cap.shift = cap.shift * scale;
  }
  for (auto& tri : asmObj.tris) {
    tri.v0 = tri.v0 * scale;
    tri.v1 = tri.v1 * scale;
    tri.v2 = tri.v2 * scale;
  }
}

void rotateAssemblyZ(Assembly& asmObj, double angleRad) {
  asmObj.eye = rotateZ(asmObj.eye, angleRad);
  asmObj.barrelShift = rotateZ(asmObj.barrelShift, angleRad);
  for (auto& cap : asmObj.caps) {
    cap.center = rotateZ(cap.center, angleRad);
    cap.axis = normalized(rotateZ(cap.axis, angleRad));
    cap.shift = rotateZ(cap.shift, angleRad);
  }
  for (auto& tri : asmObj.tris) {
    tri.v0 = rotateZ(tri.v0, angleRad);
    tri.v1 = rotateZ(tri.v1, angleRad);
    tri.v2 = rotateZ(tri.v2, angleRad);
  }
}

void translateAssembly(Assembly& asmObj, const Vec3& offset) {
  asmObj.eye = asmObj.eye + offset;
  for (auto& cap : asmObj.caps) {
    cap.center = cap.center + offset;
  }
  for (auto& tri : asmObj.tris) {
    tri.v0 = tri.v0 + offset;
    tri.v1 = tri.v1 + offset;
    tri.v2 = tri.v2 + offset;
  }
}

void prefixPartNames(Assembly& asmObj, const std::string& prefix) {
  for (auto& cap : asmObj.caps) {
    cap.partName = prefix + cap.partName;
  }
  for (auto& tri : asmObj.tris) {
    tri.partName = prefix + tri.partName;
  }
}

// Mirror across the YZ plane (x -> -x). Reverses triangle winding to preserve
// oriented normals under the orientation-reversing reflection.
void mirrorAssemblyX(Assembly& asmObj) {
  asmObj.eye.x = -asmObj.eye.x;
  asmObj.barrelShift.x = -asmObj.barrelShift.x;
  for (auto& cap : asmObj.caps) {
    cap.center.x = -cap.center.x;
    cap.axis.x = -cap.axis.x;
    cap.shift.x = -cap.shift.x;
  }
  for (auto& tri : asmObj.tris) {
    tri.v0.x = -tri.v0.x;
    tri.v1.x = -tri.v1.x;
    tri.v2.x = -tri.v2.x;
    std::swap(tri.v1, tri.v2);
  }
}

void rotateAssemblyZAboutPivot(Assembly& asmObj, const Vec3& pivot, double angleRad) {
  if (angleRad == 0.0) {
    return;
  }
  asmObj.eye = pivot + rotateZ(asmObj.eye - pivot, angleRad);
  asmObj.barrelShift = rotateZ(asmObj.barrelShift, angleRad);
  for (auto& cap : asmObj.caps) {
    cap.center = pivot + rotateZ(cap.center - pivot, angleRad);
    cap.axis = normalized(rotateZ(cap.axis, angleRad));
    cap.shift = rotateZ(cap.shift, angleRad);
  }
  for (auto& tri : asmObj.tris) {
    tri.v0 = pivot + rotateZ(tri.v0 - pivot, angleRad);
    tri.v1 = pivot + rotateZ(tri.v1 - pivot, angleRad);
    tri.v2 = pivot + rotateZ(tri.v2 - pivot, angleRad);
  }
}

void tiltAssemblyInto(const Assembly& base,
                      const Vec3& pivot,
                      double yawArcmin,
                      double pitchArcmin,
                      Assembly& out) {
  if (out.caps.size() != base.caps.size() || out.tris.size() != base.tris.size()) {
    out = base;
  }
  if (yawArcmin == 0.0 && pitchArcmin == 0.0) {
    out.eye = base.eye;
    out.barrelShift = base.barrelShift;
    for (size_t i = 0; i < base.caps.size(); ++i) {
      out.caps[i].center = base.caps[i].center;
      out.caps[i].axis = base.caps[i].axis;
      out.caps[i].shift = base.caps[i].shift;
    }
    for (size_t i = 0; i < base.tris.size(); ++i) {
      out.tris[i].v0 = base.tris[i].v0;
      out.tris[i].v1 = base.tris[i].v1;
      out.tris[i].v2 = base.tris[i].v2;
    }
    return;
  }
  out.eye = pivot + rotateYawPitch(base.eye - pivot, yawArcmin, pitchArcmin);
  out.barrelShift = base.barrelShift;
  for (size_t i = 0; i < base.caps.size(); ++i) {
    out.caps[i].center = pivot + rotateYawPitch(base.caps[i].center - pivot, yawArcmin, pitchArcmin);
    out.caps[i].axis = normalized(rotateYawPitch(base.caps[i].axis, yawArcmin, pitchArcmin));
    out.caps[i].shift = rotateYawPitch(base.caps[i].shift, yawArcmin, pitchArcmin);
  }
  for (size_t i = 0; i < base.tris.size(); ++i) {
    out.tris[i].v0 = pivot + rotateYawPitch(base.tris[i].v0 - pivot, yawArcmin, pitchArcmin);
    out.tris[i].v1 = pivot + rotateYawPitch(base.tris[i].v1 - pivot, yawArcmin, pitchArcmin);
    out.tris[i].v2 = pivot + rotateYawPitch(base.tris[i].v2 - pivot, yawArcmin, pitchArcmin);
  }
}

RayPath rotateRayPathZ(const RayPath& src, double angleRad) {
  RayPath out = src;
  out.startPosition = rotateZ(src.startPosition, angleRad);
  out.startDirection = normalized(rotateZ(src.startDirection, angleRad));
  for (auto& pt : out.points) {
    pt.position = rotateZ(pt.position, angleRad);
  }
  return out;
}

double computeAssemblyOpticalFrontZ(const Assembly& right, const Assembly& left) {
  bool found = false;
  double maxZ = 0.0;
  auto consider = [&](double z) {
    if (!found || z > maxZ) {
      maxZ = z;
      found = true;
    }
  };
  auto isDiffuse = [](const Assembly& a, const std::string& surf) {
    for (const auto& d : a.diffuses) {
      if (d.name == surf) {
        return true;
      }
    }
    return false;
  };
  for (const Assembly* a : {&right, &left}) {
    for (const auto& cap : a->caps) {
      const Vec3 pole = cap.center + cap.axis * cap.radius;
      consider(pole.z);
    }
    for (const auto& tri : a->tris) {
      const bool isApertureStop =
          tri.partName == "housing_aperture_stop" ||
          tri.partName == "right_housing_aperture_stop" ||
          tri.partName == "left_housing_aperture_stop";
      if (!isDiffuse(*a, tri.surface) || isApertureStop) {
        consider(tri.v0.z);
        consider(tri.v1.z);
        consider(tri.v2.z);
      }
    }
  }
  if (!found) {
    for (const Assembly* a : {&right, &left}) {
      for (const auto& tri : a->tris) {
        consider(tri.v0.z);
        consider(tri.v1.z);
        consider(tri.v2.z);
      }
    }
  }
  return maxZ;
}

// Pivot assembly around a world-space point by R(yaw, pitch) = Rx(pitch) * Ry(yaw).
Assembly tiltAssemblyAboutPivot(const Assembly& base,
                                const Vec3& pivot,
                                double yawArcmin,
                                double pitchArcmin) {
  if (yawArcmin == 0.0 && pitchArcmin == 0.0) {
    return base;
  }
  Assembly out = base;
  out.eye = pivot + rotateYawPitch(out.eye - pivot, yawArcmin, pitchArcmin);
  for (auto& cap : out.caps) {
    cap.center = pivot + rotateYawPitch(cap.center - pivot, yawArcmin, pitchArcmin);
    cap.axis = normalized(rotateYawPitch(cap.axis, yawArcmin, pitchArcmin));
    cap.shift = rotateYawPitch(cap.shift, yawArcmin, pitchArcmin);
  }
  for (auto& tri : out.tris) {
    tri.v0 = pivot + rotateYawPitch(tri.v0 - pivot, yawArcmin, pitchArcmin);
    tri.v1 = pivot + rotateYawPitch(tri.v1 - pivot, yawArcmin, pitchArcmin);
    tri.v2 = pivot + rotateYawPitch(tri.v2 - pivot, yawArcmin, pitchArcmin);
  }
  return out;
}

Assembly mergePairAssemblies(const Assembly& right, const Assembly& left) {
  Assembly merged;
  merged.design = left.design;
  merged.turn = left.turn;
  merged.eye = left.eye;
  merged.barrelShift = left.barrelShift;
  // Shared materials, diffuses, and unprefixed surface identifiers.
  merged.materials = left.materials;
  merged.diffuses = left.diffuses;
  merged.surfaces = left.surfaces;

  merged.caps.reserve(right.caps.size() + left.caps.size());
  merged.caps.insert(merged.caps.end(), right.caps.begin(), right.caps.end());
  merged.caps.insert(merged.caps.end(), left.caps.begin(), left.caps.end());

  merged.tris.reserve(right.tris.size() + left.tris.size());
  merged.tris.insert(merged.tris.end(), right.tris.begin(), right.tris.end());
  merged.tris.insert(merged.tris.end(), left.tris.begin(), left.tris.end());
  return merged;
}

bool opticalConfigComplete(const AssemblyConfig& cfg, std::string& reasonOut) {
  std::vector<std::string> missing;
  if (!cfg.enabled.isEnabled(Component::Objective)) missing.push_back("objective");
  if (!cfg.enabled.isEnabled(Component::Prism)) missing.push_back("prism");
  if (!cfg.enabled.isEnabled(Component::Flattener)) missing.push_back("flattener");
  if (!cfg.enabled.isEnabled(Component::Eyepiece)) missing.push_back("eyepiece");
  if (!missing.empty()) {
    std::ostringstream ss;
    ss << "missing required optical component(s):";
    for (const auto& m : missing) {
      ss << ' ' << m;
    }
    reasonOut = ss.str();
    return false;
  }
  if (cfg.objective.empty() || cfg.flattener.empty() || cfg.eyepiece.empty()) {
    reasonOut = "empty lens group in prescription";
    return false;
  }
  return true;
}

bool rayStartsWith(const std::string& s, const std::string& prefix) {
  return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool isValidEscapedBarrelRay(const RayPath& ray,
                             const AssemblyConfig& cfg,
                             const std::string& sidePrefix,
                             Vec3& outDir) {
  if (ray.termination != "escape" || ray.points.size() < 3) {
    return false;
  }
  const Vec3& pPrev = ray.points[ray.points.size() - 2].position;
  const Vec3& pLast = ray.points[ray.points.size() - 1].position;
  const Vec3 seg = pLast - pPrev;
  const double len = norm(seg);
  if (!(len > 0.0) || !std::isfinite(len)) {
    return false;
  }
  const Vec3 d = seg * (1.0 / len);
  if (!(d.z < 0.0)) {
    return false;
  }

  const std::string objPrefix = sidePrefix + "objective_";
  const std::string flatPrefix = sidePrefix + "flattener_";
  const std::string eyePrefix = sidePrefix + "eyepiece_";
  const std::string eyeLastPart =
      sidePrefix + "eyepiece_" + std::to_string(cfg.eyepiece.size() - 1);
  const std::string prism1 =
      sidePrefix + (cfg.design == Design::Roof
                        ? "pechan_prism"
                        : (cfg.design == Design::AbbeKoenig ? "abbe_koenig_prism" : "porro_prism_1"));
  const std::string prism2 =
      sidePrefix + (cfg.design == Design::Roof
                        ? "schmidt_prism"
                        : (cfg.design == Design::AbbeKoenig ? "abbe_koenig_prism" : "porro_prism_2"));

  bool hitObjective = false;
  bool hitPrism1 = false;
  bool hitPrism2 = false;
  bool hitFlattener = false;
  bool hitEyepiece = false;
  bool hitEyepieceLast = false;

  for (size_t i = 1; i + 1 < ray.points.size(); ++i) {
    const RayPoint& pt = ray.points[i];
    if (pt.event == "black" || pt.event == "invalid" || pt.event == "limit") {
      return false;
    }
    if (pt.event != "refract" && pt.event != "reflect" && pt.event != "tir") {
      continue;
    }
    if (rayStartsWith(pt.part, objPrefix)) hitObjective = true;
    if (pt.part == prism1) hitPrism1 = true;
    if (pt.part == prism2) hitPrism2 = true;
    if (rayStartsWith(pt.part, flatPrefix)) hitFlattener = true;
    if (rayStartsWith(pt.part, eyePrefix)) hitEyepiece = true;
    if (pt.part == eyeLastPart) hitEyepieceLast = true;
  }

  if (!(hitObjective && hitPrism1 && hitPrism2 && hitFlattener && hitEyepiece && hitEyepieceLast)) {
    return false;
  }

  outDir = d;
  return true;
}

RayTraceOptions scaleRayOptions(const RayTraceOptions& opts, double scale) {
  RayTraceOptions scaled = opts;
  scaled.rayXs.clear();
  scaled.rayXs.reserve(opts.rayXs.size());
  for (double x : opts.rayXs) {
    scaled.rayXs.push_back(x * scale);
  }
  scaled.rayY = opts.rayY * scale;
  scaled.incidentLengthMm = opts.incidentLengthMm * scale;
  scaled.exitLengthMm = opts.exitLengthMm * scale;
  scaled.hitEpsilonMm = opts.hitEpsilonMm * scale;
  return scaled;
}

struct SideTraceResult {
  std::vector<RayPath> paths;
  int validCount = 0;
  bool hasMeanDir = false;
  Vec3 meanDir;
};

SideTraceResult traceSideRaysWithLaunch(const Assembly& sideAsm,
                                         const AssemblyConfig& cfg,
                                         const std::string& sidePrefix,
                                         const std::vector<Vec3>& launchPositions,
                                         int firstIndex,
                                         const RayTraceOptions& scaledOpts) {
  SideTraceResult res;
  res.paths.reserve(launchPositions.size());
  const Vec3 startDir = {0.0, 0.0, -1.0};
  Vec3 dirSum{0.0, 0.0, 0.0};

  for (size_t i = 0; i < launchPositions.size(); ++i) {
    RayPath path = traceSingleOpticalRay(
        sideAsm, firstIndex + static_cast<int>(i), launchPositions[i], startDir, scaledOpts);
    Vec3 outDir;
    if (isValidEscapedBarrelRay(path, cfg, sidePrefix, outDir)) {
      dirSum = dirSum + outDir;
      ++res.validCount;
    }
    res.paths.push_back(std::move(path));
  }

  if (res.validCount > 0) {
    const double len = norm(dirSum);
    if (len > 0.0 && std::isfinite(len)) {
      res.meanDir = dirSum * (1.0 / len);
      res.hasMeanDir = true;
    }
  }
  return res;
}

bool measureBarrelLean(const Assembly& sideAsm,
                       const AssemblyConfig& cfg,
                       const std::string& sidePrefix,
                       const std::vector<Vec3>& launchPositions,
                       int firstIndex,
                       const RayTraceOptions& scaledOpts,
                       double& leanArcminOut) {
  const int expected = static_cast<int>(launchPositions.size());
  if (expected == 0) {
    return false;
  }
  const double delta = kLeanProbeDeg * kDegToRad;
  const double s = std::sin(delta);
  const double c = std::cos(delta);

  auto traceMeanU = [&](const Vec3& startDir, double& uxOut, double& uyOut) -> bool {
    const Vec3 dir = normalized(startDir);
    if (!(dir.z < 0.0)) {
      return false;
    }
    Vec3 dirSum{0.0, 0.0, 0.0};
    int validCount = 0;
    for (size_t i = 0; i < launchPositions.size(); ++i) {
      const Vec3& base = launchPositions[i];
      const double t = base.z / (-dir.z);
      const Vec3 startPos{
          base.x - dir.x * t,
          base.y - dir.y * t,
          base.z,
      };
      RayPath path = traceSingleOpticalRay(
          sideAsm, firstIndex + static_cast<int>(i), startPos, dir, scaledOpts);
      Vec3 outDir;
      if (!isValidEscapedBarrelRay(path, cfg, sidePrefix, outDir)) {
        return false;
      }
      dirSum = dirSum + outDir;
      ++validCount;
    }
    if (validCount != expected) {
      return false;
    }
    const double len = norm(dirSum);
    if (!(len > 0.0) || !std::isfinite(len)) {
      return false;
    }
    const Vec3 meanDir = dirSum * (1.0 / len);
    if (!(meanDir.z < 0.0)) {
      return false;
    }
    uxOut = meanDir.x / (-meanDir.z);
    uyOut = meanDir.y / (-meanDir.z);
    return std::isfinite(uxOut) && std::isfinite(uyOut);
  };

  double uxPx = 0.0, uyPx = 0.0;
  double uxMx = 0.0, uyMx = 0.0;
  double uxPy = 0.0, uyPy = 0.0;
  double uxMy = 0.0, uyMy = 0.0;
  if (!traceMeanU({s, 0.0, -c}, uxPx, uyPx) ||
      !traceMeanU({-s, 0.0, -c}, uxMx, uyMx) ||
      !traceMeanU({0.0, s, -c}, uxPy, uyPy) ||
      !traceMeanU({0.0, -s, -c}, uxMy, uyMy)) {
    return false;
  }

  const double dUin = 2.0 * (s / c);
  const double j00 = (uxPx - uxMx) / dUin;
  const double j10 = (uyPx - uyMx) / dUin;
  const double j01 = (uxPy - uxMy) / dUin;
  const double j11 = (uyPy - uyMy) / dUin;
  const double lean = std::atan2(j10 - j01, j00 + j11) * kRadToArcmin;
  if (!std::isfinite(lean)) {
    return false;
  }
  leanArcminOut = cleanZero(lean);
  return true;
}

CollimationAngles measureBarrelAxis(const Vec3& meanDir) {
  return {
      std::atan2(meanDir.x, -meanDir.z) * kRadToArcmin,
      std::atan2(meanDir.y, -meanDir.z) * kRadToArcmin,
  };
}

CollimationAngles measureResidual(const Vec3& meanL, const Vec3& meanR) {
  const CollimationAngles aL = measureBarrelAxis(meanL);
  const CollimationAngles aR = measureBarrelAxis(meanR);
  return {
      aR.hArcmin - aL.hArcmin,
      aR.vArcmin - aL.vArcmin,
  };
}

double vecNormArcmin(const CollimationAngles& a) {
  return std::hypot(a.hArcmin, a.vArcmin);
}

double maxAbsResidual(const CollimationAngles& a) {
  return std::max(std::abs(a.hArcmin), std::abs(a.vArcmin));
}

bool meanExitDirFromPaths(const std::vector<RayPath>& paths,
                          const AssemblyConfig& cfg,
                          const std::string& sidePrefix,
                          int& validCountOut,
                          Vec3& meanDirOut) {
  validCountOut = 0;
  Vec3 dirSum{0.0, 0.0, 0.0};
  for (const auto& path : paths) {
    Vec3 outDir;
    if (isValidEscapedBarrelRay(path, cfg, sidePrefix, outDir)) {
      dirSum = dirSum + outDir;
      ++validCountOut;
    }
  }
  if (validCountOut == 0) {
    return false;
  }
  const double len = norm(dirSum);
  if (!(len > 0.0) || !std::isfinite(len)) {
    return false;
  }
  meanDirOut = dirSum * (1.0 / len);
  return true;
}

double hingeAngleRad(double ipdMm, double radiusMm) {
  return std::acos(std::clamp(ipdMm / (2.0 * radiusMm), -1.0, 1.0));
}

std::vector<double> collectHingeSweepIpds(double selectedIpdMm) {
  std::vector<double> ipds;
  ipds.reserve(17);
  for (int ipd = static_cast<int>(kPairMinIpdMm); ipd <= static_cast<int>(kPairMaxIpdMm); ++ipd) {
    ipds.push_back(static_cast<double>(ipd));
  }
  ipds.push_back(selectedIpdMm);
  std::sort(ipds.begin(), ipds.end());
  std::vector<double> uniqueIpds;
  uniqueIpds.reserve(ipds.size());
  for (double v : ipds) {
    if (uniqueIpds.empty() || std::abs(v - uniqueIpds.back()) > 1e-12) {
      uniqueIpds.push_back(v);
    }
  }
  return uniqueIpds;
}

HingePoseSample evaluateHingePoseSample(const std::vector<RayPath>& rightNeutralPaths,
                                        const std::vector<RayPath>& leftNeutralPaths,
                                        const AssemblyConfig& cfg,
                                        double ipdMm,
                                        double radiusMm) {
  const double theta = hingeAngleRad(ipdMm, radiusMm);
  std::vector<RayPath> posedRight;
  std::vector<RayPath> posedLeft;
  posedRight.reserve(rightNeutralPaths.size());
  posedLeft.reserve(leftNeutralPaths.size());
  for (const auto& p : rightNeutralPaths) {
    posedRight.push_back(rotateRayPathZ(p, theta));
  }
  for (const auto& p : leftNeutralPaths) {
    posedLeft.push_back(rotateRayPathZ(p, -theta));
  }
  int validL = 0;
  int validR = 0;
  Vec3 meanL;
  Vec3 meanR;
  const int expected = static_cast<int>(rightNeutralPaths.size());
  if (!meanExitDirFromPaths(posedRight, cfg, "right_", validL, meanL) ||
      !meanExitDirFromPaths(posedLeft, cfg, "left_", validR, meanR) ||
      validL != expected || validR != expected) {
    throw std::runtime_error("Lost valid ray coverage while validating hinge pose");
  }
  const CollimationAngles aL = measureBarrelAxis(meanL);
  const CollimationAngles aR = measureBarrelAxis(meanR);
  const CollimationAngles diff{aR.hArcmin - aL.hArcmin, aR.vArcmin - aL.vArcmin};
  return {
      ipdMm,
      vecNormArcmin(aL),
      vecNormArcmin(aR),
      vecNormArcmin(diff),
  };
}

void checkHingeClearanceAtIpd(const Assembly& rightTilted,
                              const Assembly& leftTilted,
                              double ipdMm,
                              double radiusMm) {
  const double theta = hingeAngleRad(ipdMm, radiusMm);
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  // Right rotates by +theta: x' = c*x - s*y must stay < 0.
  for (const auto& tri : rightTilted.tris) {
    for (Vec3 v : {tri.v0, tri.v1, tri.v2}) {
      if (c * v.x - s * v.y >= 0.0) {
        std::ostringstream ss;
        ss << "Insufficient barrel clearance in hinge mode at IPD "
           << formatCoord(ipdMm) << " mm (right barrel crosses center plane)";
        throw std::runtime_error(ss.str());
      }
    }
  }
  // Left rotates by -theta: x' = c*x + s*y must stay > 0.
  for (const auto& tri : leftTilted.tris) {
    for (Vec3 v : {tri.v0, tri.v1, tri.v2}) {
      if (c * v.x + s * v.y <= 0.0) {
        std::ostringstream ss;
        ss << "Insufficient barrel clearance in hinge mode at IPD "
           << formatCoord(ipdMm) << " mm (left barrel crosses center plane)";
        throw std::runtime_error(ss.str());
      }
    }
  }
}

void solveBarrelToNegZ(const Assembly& neutralAsm,
                       const Vec3& pivot,
                       const AssemblyConfig& cfg,
                       const std::string& sidePrefix,
                       const std::string& sideLabel,
                       const std::vector<Vec3>& launchPositions,
                       int firstIndex,
                       const RayTraceOptions& scaledOpts,
                       double inputYaw,
                       double inputPitch,
                       const SideTraceResult& initRes,
                       double& solvedYawOut,
                       double& solvedPitchOut,
                       int& iterationsOut,
                       Assembly& scratch) {
  const int expectedPerBarrel = static_cast<int>(launchPositions.size());
  auto evalAxis = [&](double yaw, double pitch, CollimationAngles& out) -> bool {
    tiltAssemblyInto(neutralAsm, pivot, yaw, pitch, scratch);
    const SideTraceResult res =
        traceSideRaysWithLaunch(scratch, cfg, sidePrefix, launchPositions, firstIndex, scaledOpts);
    if (res.validCount != expectedPerBarrel || !res.hasMeanDir) {
      return false;
    }
    out = measureBarrelAxis(res.meanDir);
    return std::isfinite(out.hArcmin) && std::isfinite(out.vArcmin);
  };

  double yaw = inputYaw;
  double pitch = inputPitch;
  CollimationAngles cur = measureBarrelAxis(initRes.meanDir);
  // Under a rigid rotation about Z, each axis' polar error is invariant.
  // Leave margin for opposite errors between samples across the entire sweep.
  constexpr double eyeTolerance = 0.25 * kCollimationResidualTolArcmin;
  bool converged = vecNormArcmin(cur) < eyeTolerance;
  int iter = 0;

  while (!converged && iter < kNewtonMaxIterations) {
    ++iter;
    CollimationAngles fyPlus, fyMinus, fpPlus, fpMinus;
    if (!evalAxis(yaw + kNewtonFdStepArcmin, pitch, fyPlus) ||
        !evalAxis(yaw - kNewtonFdStepArcmin, pitch, fyMinus) ||
        !evalAxis(yaw, pitch + kNewtonFdStepArcmin, fpPlus) ||
        !evalAxis(yaw, pitch - kNewtonFdStepArcmin, fpMinus)) {
      throw std::runtime_error("Cannot auto-collimate " + sideLabel +
                               " barrel: ray coverage lost during Jacobian evaluation");
    }

    const double denom = 2.0 * kNewtonFdStepArcmin;
    const double j00 = (fyPlus.hArcmin - fyMinus.hArcmin) / denom;
    const double j10 = (fyPlus.vArcmin - fyMinus.vArcmin) / denom;
    const double j01 = (fpPlus.hArcmin - fpMinus.hArcmin) / denom;
    const double j11 = (fpPlus.vArcmin - fpMinus.vArcmin) / denom;
    const double det = j00 * j11 - j01 * j10;
    if (!std::isfinite(det) || std::abs(det) < kNewtonDetMin) {
      throw std::runtime_error("Cannot auto-collimate " + sideLabel +
                               " barrel: singular collimation Jacobian");
    }

    const double dYaw = (-j11 * cur.hArcmin + j01 * cur.vArcmin) / det;
    const double dPitch = (j10 * cur.hArcmin - j00 * cur.vArcmin) / det;
    if (!std::isfinite(dYaw) || !std::isfinite(dPitch) ||
        std::max(std::abs(dYaw), std::abs(dPitch)) > kNewtonMaxStepArcmin) {
      throw std::runtime_error("Cannot auto-collimate " + sideLabel +
                               " barrel: unstable Newton step");
    }

    const double curNorm = vecNormArcmin(cur);
    bool accepted = false;
    double stepScale = 1.0;
    for (int ls = 0; ls < 8; ++ls) {
      const double candYaw = yaw + stepScale * dYaw;
      const double candPitch = pitch + stepScale * dPitch;
      CollimationAngles cand;
      if (evalAxis(candYaw, candPitch, cand) && vecNormArcmin(cand) < curNorm) {
        yaw = candYaw;
        pitch = candPitch;
        cur = cand;
        accepted = true;
        break;
      }
      stepScale *= 0.5;
    }
    if (!accepted) {
      throw std::runtime_error("Cannot auto-collimate " + sideLabel +
                               " barrel: Newton solve failed to improve residual");
    }
    converged = vecNormArcmin(cur) < eyeTolerance;
  }

  if (!converged) {
    std::ostringstream ss;
    ss << "Cannot auto-collimate " << sideLabel << " barrel: did not converge within "
       << kNewtonMaxIterations << " iterations (residual h=" << formatArcmin(cur.hArcmin)
       << " v=" << formatArcmin(cur.vArcmin) << " arcmin)";
    throw std::runtime_error(ss.str());
  }

  solvedYawOut = yaw;
  solvedPitchOut = pitch;
  iterationsOut = iter;
}

PairResult buildHingePairAssembly(const AssemblyConfig& cfg,
                                  const PairConfig& pairCfg,
                                  const PairModel& model,
                                  const RayTraceOptions& rayOpts) {
  const double scale = model.scale;
  const double radiusMm = model.hingeRadiusMm;
  const double clockDeg = model.hingeClockDeg;
  const double clockRad = clockDeg * kDegToRad;
  const double theta = hingeAngleRad(pairCfg.ipdMm, radiusMm);

  // 1. Build unscaled single-barrel assembly and fit housing before scaling/rolling.
  Assembly local = buildAssembly(cfg);
  if (cfg.enabled.isEnabled(Component::Housing)) {
    fitPairHousing(local, cfg);
  }
  scaleAssembly(local, scale);

  // 2. For Porro, roll +45 deg about +Z so eye-to-objective shift lies on X.
  Vec3 objCenterLocal = {0.0, 0.0, 0.0};
  if (cfg.design == Design::Porro) {
    rotateAssemblyZ(local, kPorroRollRad);
    objCenterLocal = rotateZ(objCenterLocal, kPorroRollRad);
  }

  // 3. Place left pupil at (radiusMm, 0, eyeZ) and apply fixed clock around left pupil.
  const Vec3 leftEyeNeutral = {radiusMm, 0.0, local.eye.z};
  const Vec3 leftOffset = leftEyeNeutral - local.eye;
  Assembly leftNeutral = local;
  translateAssembly(leftNeutral, leftOffset);
  const Vec3 leftObjBeforeClock = objCenterLocal + leftOffset;
  rotateAssemblyZAboutPivot(leftNeutral, leftEyeNeutral, clockRad);
  const Vec3 leftObjCenterNeutral =
      leftEyeNeutral + rotateZ(leftObjBeforeClock - leftEyeNeutral, clockRad);

  // 4. Mirror neutral left barrel across X to create neutral right barrel (reversing winding).
  //    Mirroring flips clocking around right pupil to -23 deg.
  Assembly rightNeutral = leftNeutral;
  mirrorAssemblyX(rightNeutral);
  const Vec3 rightEyeNeutral = rightNeutral.eye;
  const Vec3 rightObjCenterNeutral = {
      -leftObjCenterNeutral.x, leftObjCenterNeutral.y, leftObjCenterNeutral.z};

  prefixPartNames(rightNeutral, "right_");
  prefixPartNames(leftNeutral, "left_");

  // 5. Launch positions in each neutral barrel frame, clocked with the barrel so rays hit
  //    the known-good pupil offsets while keeping world -Z incoming direction.
  //    Use the perfect geometry before internal errors are applied.
  const RayTraceOptions scaledRayOpts = scaleRayOptions(rayOpts, scale);
  const double startZ = (rightNeutral.caps.empty() && rightNeutral.tris.empty() &&
                         leftNeutral.caps.empty() && leftNeutral.tris.empty())
      ? 0.0
      : (computeAssemblyOpticalFrontZ(rightNeutral, leftNeutral) + scaledRayOpts.incidentLengthMm);

  const int expectedPerBarrel = static_cast<int>(scaledRayOpts.rayXs.size());
  std::vector<Vec3> rightLaunch;
  std::vector<Vec3> leftLaunch;
  rightLaunch.reserve(scaledRayOpts.rayXs.size());
  leftLaunch.reserve(scaledRayOpts.rayXs.size());
  for (double rx : scaledRayOpts.rayXs) {
    const Vec3 rOff = rotateZ({rx, scaledRayOpts.rayY, 0.0}, clockRad);
    const Vec3 lOff = rotateZ({rx, scaledRayOpts.rayY, 0.0}, -clockRad);
    leftLaunch.push_back({leftObjCenterNeutral.x + rOff.x, leftObjCenterNeutral.y + rOff.y, startZ});
    rightLaunch.push_back({rightObjCenterNeutral.x + lOff.x, rightObjCenterNeutral.y + lOff.y, startZ});
  }

  // Apply internal errors after placement, clocking, mirroring, and launch setup,
  // and before any barrel tilt or hinge roll.
  applyInternalErrors(rightNeutral, cfg, "right_", pairCfg.rightInternal);
  applyInternalErrors(leftNeutral, cfg, "left_", pairCfg.leftInternal);

  // Reusable scratch assemblies avoid reallocating housing strings on every Newton eval.
  Assembly rightScratch = rightNeutral;
  Assembly leftScratch = leftNeutral;

  CollimationReport report;
  report.expectedPerBarrel = expectedPerBarrel;
  report.inputYawArcmin = pairCfg.yawArcmin;
  report.inputPitchArcmin = pairCfg.pitchArcmin;
  report.appliedYawArcmin = pairCfg.yawArcmin;
  report.appliedPitchArcmin = pairCfg.pitchArcmin;

  HingeReport hinge;
  hinge.enabled = true;
  hinge.radiusMm = radiusMm;
  hinge.angleDeg = theta * kRadToDeg;
  hinge.clockDeg = clockDeg;
  hinge.rightInputYawArcmin = pairCfg.rightYawArcmin;
  hinge.rightInputPitchArcmin = pairCfg.rightPitchArcmin;
  hinge.leftInputYawArcmin = pairCfg.yawArcmin;
  hinge.leftInputPitchArcmin = pairCfg.pitchArcmin;
  hinge.rightAppliedYawArcmin = pairCfg.rightYawArcmin;
  hinge.rightAppliedPitchArcmin = pairCfg.rightPitchArcmin;
  hinge.leftAppliedYawArcmin = pairCfg.yawArcmin;
  hinge.leftAppliedPitchArcmin = pairCfg.pitchArcmin;

  std::string incompleteReason;
  const bool complete = opticalConfigComplete(cfg, incompleteReason);

  SideTraceResult rightRes;
  SideTraceResult leftRes;
  const bool hasGeometry = !rightNeutral.caps.empty() || !rightNeutral.tris.empty() ||
                           !leftNeutral.caps.empty() || !leftNeutral.tris.empty();
  if (hasGeometry) {
    tiltAssemblyInto(rightNeutral, rightEyeNeutral, pairCfg.rightYawArcmin, pairCfg.rightPitchArcmin, rightScratch);
    tiltAssemblyInto(leftNeutral, leftEyeNeutral, pairCfg.yawArcmin, pairCfg.pitchArcmin, leftScratch);
    rightRes = traceSideRaysWithLaunch(rightScratch, cfg, "right_", rightLaunch, 0, scaledRayOpts);
    leftRes = traceSideRaysWithLaunch(
        leftScratch, cfg, "left_", leftLaunch, expectedPerBarrel, scaledRayOpts);
    report.rightValidCount = rightRes.validCount;
    report.leftValidCount = leftRes.validCount;
  }

  const bool wantLean =
      pairCfg.measureLean || pairCfg.rightInternal.any() || pairCfg.leftInternal.any();
  ImageLeanReport leanReport;
  leanReport.requested = wantLean;

  const std::vector<double> sweepIpds = collectHingeSweepIpds(pairCfg.ipdMm);

  if (!complete) {
    report.available = false;
    report.reason = incompleteReason;
    if (pairCfg.collimate) {
      throw std::runtime_error("Cannot auto-collimate: " + report.reason);
    }
  } else if (rightRes.validCount != expectedPerBarrel || leftRes.validCount != expectedPerBarrel ||
             !rightRes.hasMeanDir || !leftRes.hasMeanDir) {
    report.available = false;
    std::ostringstream ss;
    ss << "insufficient valid escaped rays (left=" << leftRes.validCount << '/' << expectedPerBarrel
       << ", right=" << rightRes.validCount << '/' << expectedPerBarrel << ')';
    report.reason = ss.str();
    if (pairCfg.collimate) {
      throw std::runtime_error("Cannot auto-collimate: " + report.reason);
    }
  } else {
    report.available = true;
    if (wantLean) {
      leanReport.available =
          measureBarrelLean(rightScratch, cfg, "right_", rightLaunch, 0, scaledRayOpts,
                            leanReport.initial.rightArcmin) &&
          measureBarrelLean(leftScratch, cfg, "left_", leftLaunch, expectedPerBarrel, scaledRayOpts,
                            leanReport.initial.leftArcmin);
      if (leanReport.available) {
        leanReport.final = leanReport.initial;
      }
    }
    std::vector<HingePoseSample> beforeSamples;
    beforeSamples.reserve(sweepIpds.size());
    for (double ipd : sweepIpds) {
      HingePoseSample s = evaluateHingePoseSample(rightRes.paths, leftRes.paths, cfg, ipd, radiusMm);
      hinge.beforeMaxRightArcmin = std::max(hinge.beforeMaxRightArcmin, s.rightErrArcmin);
      hinge.beforeMaxLeftArcmin = std::max(hinge.beforeMaxLeftArcmin, s.leftErrArcmin);
      hinge.beforeMaxPairArcmin = std::max(hinge.beforeMaxPairArcmin, s.pairErrArcmin);
      beforeSamples.push_back(s);
    }

    report.initialResidual = measureResidual(
        rotateZ(rightRes.meanDir, theta), rotateZ(leftRes.meanDir, -theta));
    report.finalResidual = report.initialResidual;

    if (pairCfg.collimate) {
      double solvedRightYaw = pairCfg.rightYawArcmin;
      double solvedRightPitch = pairCfg.rightPitchArcmin;
      double solvedLeftYaw = pairCfg.yawArcmin;
      double solvedLeftPitch = pairCfg.pitchArcmin;
      int rightIters = 0;
      int leftIters = 0;

      solveBarrelToNegZ(rightNeutral, rightEyeNeutral, cfg, "right_", "right",
                        rightLaunch, 0, scaledRayOpts,
                        pairCfg.rightYawArcmin, pairCfg.rightPitchArcmin,
                        rightRes, solvedRightYaw, solvedRightPitch, rightIters, rightScratch);
      solveBarrelToNegZ(leftNeutral, leftEyeNeutral, cfg, "left_", "left",
                        leftLaunch, expectedPerBarrel, scaledRayOpts,
                        pairCfg.yawArcmin, pairCfg.pitchArcmin,
                        leftRes, solvedLeftYaw, solvedLeftPitch, leftIters, leftScratch);

      hinge.rightAppliedYawArcmin = solvedRightYaw;
      hinge.rightAppliedPitchArcmin = solvedRightPitch;
      hinge.leftAppliedYawArcmin = solvedLeftYaw;
      hinge.leftAppliedPitchArcmin = solvedLeftPitch;
      hinge.rightCorrectionYawArcmin = solvedRightYaw - pairCfg.rightYawArcmin;
      hinge.rightCorrectionPitchArcmin = solvedRightPitch - pairCfg.rightPitchArcmin;
      hinge.leftCorrectionYawArcmin = solvedLeftYaw - pairCfg.yawArcmin;
      hinge.leftCorrectionPitchArcmin = solvedLeftPitch - pairCfg.pitchArcmin;
      hinge.rightIterations = rightIters;
      hinge.leftIterations = leftIters;

      // Re-trace neutral barrels at solved angles and verify every pose from real transformed rays.
      tiltAssemblyInto(rightNeutral, rightEyeNeutral, solvedRightYaw, solvedRightPitch, rightScratch);
      tiltAssemblyInto(leftNeutral, leftEyeNeutral, solvedLeftYaw, solvedLeftPitch, leftScratch);
      rightRes = traceSideRaysWithLaunch(rightScratch, cfg, "right_", rightLaunch, 0, scaledRayOpts);
      leftRes = traceSideRaysWithLaunch(
          leftScratch, cfg, "left_", leftLaunch, expectedPerBarrel, scaledRayOpts);
      report.rightValidCount = rightRes.validCount;
      report.leftValidCount = leftRes.validCount;
      if (rightRes.validCount != expectedPerBarrel || leftRes.validCount != expectedPerBarrel ||
          !rightRes.hasMeanDir || !leftRes.hasMeanDir) {
        throw std::runtime_error("Cannot auto-collimate: lost ray coverage at solved configuration");
      }

      hinge.samples.reserve(sweepIpds.size());
      for (double ipd : sweepIpds) {
        HingePoseSample s = evaluateHingePoseSample(rightRes.paths, leftRes.paths, cfg, ipd, radiusMm);
        if (s.rightErrArcmin >= kCollimationResidualTolArcmin ||
            s.leftErrArcmin >= kCollimationResidualTolArcmin ||
            s.pairErrArcmin >= kCollimationResidualTolArcmin) {
          std::ostringstream ss;
          ss << "Cannot auto-collimate: post-solve error exceeds "
             << formatArcmin(kCollimationResidualTolArcmin) << " arcmin at IPD "
             << formatCoord(ipd) << " mm (left=" << formatArcmin(s.leftErrArcmin)
             << " right=" << formatArcmin(s.rightErrArcmin)
             << " pair=" << formatArcmin(s.pairErrArcmin) << ')';
          throw std::runtime_error(ss.str());
        }
        hinge.afterMaxRightArcmin = std::max(hinge.afterMaxRightArcmin, s.rightErrArcmin);
        hinge.afterMaxLeftArcmin = std::max(hinge.afterMaxLeftArcmin, s.leftErrArcmin);
        hinge.afterMaxPairArcmin = std::max(hinge.afterMaxPairArcmin, s.pairErrArcmin);
        hinge.samples.push_back(s);
      }

      report.solved = true;
      report.appliedYawArcmin = solvedLeftYaw;
      report.appliedPitchArcmin = solvedLeftPitch;
      report.correctionYawArcmin = hinge.leftCorrectionYawArcmin;
      report.correctionPitchArcmin = hinge.leftCorrectionPitchArcmin;
      report.iterations = leftIters;
      report.finalResidual = measureResidual(
          rotateZ(rightRes.meanDir, theta), rotateZ(leftRes.meanDir, -theta));
      if (wantLean && leanReport.available) {
        leanReport.available =
            measureBarrelLean(rightScratch, cfg, "right_", rightLaunch, 0, scaledRayOpts,
                              leanReport.final.rightArcmin) &&
            measureBarrelLean(leftScratch, cfg, "left_", leftLaunch, expectedPerBarrel, scaledRayOpts,
                              leanReport.final.leftArcmin);
      }
    } else {
      hinge.samples = std::move(beforeSamples);
      hinge.afterMaxRightArcmin = hinge.beforeMaxRightArcmin;
      hinge.afterMaxLeftArcmin = hinge.beforeMaxLeftArcmin;
      hinge.afterMaxPairArcmin = hinge.beforeMaxPairArcmin;
    }
  }

  // Final tilted barrels in neutral frame (reusing scratch assemblies).
  tiltAssemblyInto(rightNeutral, rightEyeNeutral,
                   hinge.rightAppliedYawArcmin, hinge.rightAppliedPitchArcmin, rightScratch);
  tiltAssemblyInto(leftNeutral, leftEyeNeutral,
                   hinge.leftAppliedYawArcmin, hinge.leftAppliedPitchArcmin, leftScratch);

  // Verify clearance at all validation poses without copying the housing.
  for (double ipd : sweepIpds) {
    checkHingeClearanceAtIpd(rightScratch, leftScratch, ipd, radiusMm);
  }

  // Pose selected display assembly about world hinge axis (x=y=0, Z).
  rotateAssemblyZ(rightScratch, theta);
  rotateAssemblyZ(leftScratch, -theta);

  const Vec3 rightObjTilted = rightEyeNeutral + rotateYawPitch(
      rightObjCenterNeutral - rightEyeNeutral,
      hinge.rightAppliedYawArcmin, hinge.rightAppliedPitchArcmin);
  const Vec3 leftObjTilted = leftEyeNeutral + rotateYawPitch(
      leftObjCenterNeutral - leftEyeNeutral,
      hinge.leftAppliedYawArcmin, hinge.leftAppliedPitchArcmin);

  RayBundle finalBundle;
  finalBundle.version = 1;
  finalBundle.design = cfg.design;
  finalBundle.wavelengthNm = data::kBandsUm[rayOpts.bandIndex] * 1000.0;
  finalBundle.rays.reserve(rightRes.paths.size() + leftRes.paths.size());
  for (const auto& p : rightRes.paths) {
    finalBundle.rays.push_back(rotateRayPathZ(p, theta));
  }
  for (const auto& p : leftRes.paths) {
    finalBundle.rays.push_back(rotateRayPathZ(p, -theta));
  }

  PairResult result;
  result.assembly = mergePairAssemblies(rightScratch, leftScratch);
  if (cfg.enabled.isEnabled(Component::Housing)) {
    Assembly bridgeTmp;
    addPairBridge(bridgeTmp, cfg, scale, 2.0 * radiusMm);
    for (auto& tri : bridgeTmp.tris) {
      if (tri.partName == "right_housing_bridge") {
        tri.v0 = rotateZ(tri.v0, theta);
        tri.v1 = rotateZ(tri.v1, theta);
        tri.v2 = rotateZ(tri.v2, theta);
      } else if (tri.partName == "left_housing_bridge") {
        tri.v0 = rotateZ(tri.v0, -theta);
        tri.v1 = rotateZ(tri.v1, -theta);
        tri.v2 = rotateZ(tri.v2, -theta);
      }
      result.assembly.tris.push_back(std::move(tri));
    }
  }
  result.scale = scale;
  result.ipdMm = pairCfg.ipdMm;
  result.rightEye = rightScratch.eye;
  result.leftEye = leftScratch.eye;
  result.rightObjectiveCenter = rotateZ(rightObjTilted, theta);
  result.leftObjectiveCenter = rotateZ(leftObjTilted, -theta);
  result.collimation = report;
  result.hinge = std::move(hinge);
  result.rightInternal = pairCfg.rightInternal;
  result.leftInternal = pairCfg.leftInternal;
  result.lean = leanReport;
  result.rays = std::move(finalBundle);
  return result;
}

} // namespace

namespace {
void validateInternalErrors(const AssemblyConfig& cfg,
                            const InternalErrors& err,
                            const std::string& sideLabel) {
  auto checkAngle = [&](double v, const char* name) {
    if (!std::isfinite(v) || std::abs(v) > kPairMaxTiltArcmin) {
      throw std::runtime_error("--" + sideLabel + "-prism-arcmin " + name +
                               " must be a finite value in [-10, 10] arcmin");
    }
  };
  checkAngle(err.prismClockArcmin, "clock");
  checkAngle(err.prismYawArcmin, "yaw");
  checkAngle(err.prismPitchArcmin, "pitch");

  if (!std::isfinite(err.objectiveXmm) || !std::isfinite(err.objectiveYmm) ||
      std::hypot(err.objectiveXmm, err.objectiveYmm) > kPairMaxObjectiveOffsetMm) {
    throw std::runtime_error("--" + sideLabel +
                             "-objective-mm must be finite with hypot(x, y) <= 0.15 mm");
  }

  const bool hasPrismErr =
      err.prismClockArcmin != 0.0 || err.prismYawArcmin != 0.0 || err.prismPitchArcmin != 0.0;
  if (hasPrismErr && !cfg.enabled.isEnabled(Component::Prism)) {
    throw std::runtime_error("--" + sideLabel +
                             "-prism-arcmin cannot be nonzero when prism is disabled");
  }

  const bool hasObjErr = err.objectiveXmm != 0.0 || err.objectiveYmm != 0.0;
  if (hasObjErr && !cfg.enabled.isEnabled(Component::Objective)) {
    throw std::runtime_error("--" + sideLabel +
                             "-objective-mm cannot be nonzero when objective is disabled");
  }
}
} // namespace

PairModel pairModel(Design design, bool large, bool reverse) {
  if (design == Design::Roof) {
    return large ? PairModel{1.6, 46.0, 49.3, 0.0, 0.0}
                 : PairModel{1.0, 42.0, 23.0, 0.0, 0.0};
  }
  if (design == Design::AbbeKoenig) {
    return large ? PairModel{1.6, 42.0, 47.0, 0.0, 0.0}
                 : PairModel{1.0, 42.0, 47.0, 0.0, 0.0};
  }
  if (reverse) {
    return large ? PairModel{1.6, 60.0, 152.5, 92.5, 11.0}
                 : PairModel{1.0, 42.0, 149.0, 104.5, 0.0};
  }
  return large ? PairModel{1.6, 42.0, 23.0, 0.0, 0.0}
               : PairModel{1.0, 42.0, 23.0, 0.0, 0.0};
}

void validatePairConfig(const AssemblyConfig& cfg, const PairConfig& pairCfg) {
  if (!std::isfinite(pairCfg.ipdMm) ||
      pairCfg.ipdMm < kPairMinIpdMm || pairCfg.ipdMm > kPairMaxIpdMm) {
    throw std::runtime_error("IPD must be a finite value between 60 and 75 mm");
  }
  if (pairCfg.reverse && cfg.design != Design::Porro) {
    throw std::runtime_error("--reverse is only supported for --design porro in --pair mode");
  }
  if (!std::isfinite(pairCfg.yawArcmin) || std::abs(pairCfg.yawArcmin) > kPairMaxTiltArcmin) {
    throw std::runtime_error("--yaw-arcmin must be a finite value in [-10, 10] arcmin");
  }
  if (!std::isfinite(pairCfg.pitchArcmin) || std::abs(pairCfg.pitchArcmin) > kPairMaxTiltArcmin) {
    throw std::runtime_error("--pitch-arcmin must be a finite value in [-10, 10] arcmin");
  }
  if (!std::isfinite(pairCfg.rightYawArcmin) || std::abs(pairCfg.rightYawArcmin) > kPairMaxTiltArcmin) {
    throw std::runtime_error("--right-yaw-arcmin must be a finite value in [-10, 10] arcmin");
  }
  if (!std::isfinite(pairCfg.rightPitchArcmin) || std::abs(pairCfg.rightPitchArcmin) > kPairMaxTiltArcmin) {
    throw std::runtime_error("--right-pitch-arcmin must be a finite value in [-10, 10] arcmin");
  }
  if (!pairCfg.hinge && (pairCfg.rightYawArcmin != 0.0 || pairCfg.rightPitchArcmin != 0.0)) {
    throw std::runtime_error("--right-yaw-arcmin and --right-pitch-arcmin require --hinge");
  }
  validateInternalErrors(cfg, pairCfg.rightInternal, "right");
  validateInternalErrors(cfg, pairCfg.leftInternal, "left");
}

PairResult buildPairAssembly(const AssemblyConfig& cfgIn,
                             const PairConfig& pairCfg,
                             const RayTraceOptions& rayOpts) {
  validatePairConfig(cfgIn, pairCfg);
  if (rayOpts.bandIndex < 0 || rayOpts.bandIndex >= kNumBands ||
      rayOpts.bandIndex >= data::kNumBands) {
    throw std::runtime_error("Ray trace bandIndex out of range");
  }
  if (rayOpts.rayXs.empty()) {
    throw std::runtime_error("Pair ray trace requires at least one ray offset");
  }
  const PairModel model = pairModel(cfgIn.design, pairCfg.large, pairCfg.reverse);
  AssemblyConfig cfg = cfgIn;
  if (model.porroPrismA > 0.0) {
    cfg.porroPrism.a = model.porroPrismA;
  }
  if (pairCfg.hinge) {
    return buildHingePairAssembly(cfg, pairCfg, model, rayOpts);
  }

  const double scale = model.scale;
  const double rollRad = model.fixedRollDeg * kDegToRad;

  // 1. Build unscaled single-barrel assembly in original base mm.
  Assembly local = buildAssembly(cfg);

  // Fit the prism case in the local frame before scaling and rolling.
  if (cfg.enabled.isEnabled(Component::Housing)) {
    fitPairHousing(local, cfg);
  }

  // 3. Uniformly scale all lengths, coordinates, radii, apertures, pupil, paths, and housing.
  //    Spectral material and coating parameters remain unchanged.
  scaleAssembly(local, scale);

  // 4. For Porro, roll about +Z by +45 deg so eye shift (-s, +s) maps to (-sqrt(2)s, 0).
  Vec3 objCenterLocal = {0.0, 0.0, 0.0};
  if (cfg.design == Design::Porro) {
    rotateAssemblyZ(local, kPorroRollRad);
    objCenterLocal = rotateZ(objCenterLocal, kPorroRollRad);
  }

  // 5. Place left-eye barrel exit pupil at (+IPD/2, 0, scaledEye.z).
  const double halfIpd = 0.5 * pairCfg.ipdMm;
  const Vec3 leftEye = {halfIpd, 0.0, local.eye.z};
  const Vec3 leftOffset = leftEye - local.eye;
  Assembly leftNominal = local;
  translateAssembly(leftNominal, leftOffset);
  const Vec3 leftObjBeforeRoll = objCenterLocal + leftOffset;
  if (rollRad != 0.0) {
    rotateAssemblyZAboutPivot(leftNominal, leftEye, rollRad);
  }
  const Vec3 leftObjCenter = rollRad != 0.0
      ? (leftEye + rotateZ(leftObjBeforeRoll - leftEye, rollRad))
      : leftObjBeforeRoll;

  // 6. Mirror placed left barrel across X to create right barrel, reversing triangle winding.
  Assembly rightAsm = leftNominal;
  mirrorAssemblyX(rightAsm);
  const Vec3 rightEye = rightAsm.eye;
  const Vec3 rightObjCenter = {-leftObjCenter.x, leftObjCenter.y, leftObjCenter.z};

  // Prefix all partNames (not surface identifiers) with right_ / left_.
  prefixPartNames(rightAsm, "right_");
  prefixPartNames(leftNominal, "left_");

  // Shared invariant world launch plane from the nominal un-tilted pair.
  const RayTraceOptions scaledRayOpts = scaleRayOptions(rayOpts, scale);
  const Assembly nominalMerged = mergePairAssemblies(rightAsm, leftNominal);
  const double startZ = (nominalMerged.caps.empty() && nominalMerged.tris.empty())
      ? 0.0
      : (computeOpticalFrontZ(nominalMerged) + scaledRayOpts.incidentLengthMm);

  // Apply internal errors after placement, clocking, mirroring, and launch setup,
  // and before any barrel tilt.
  applyInternalErrors(rightAsm, cfg, "right_", pairCfg.rightInternal);
  applyInternalErrors(leftNominal, cfg, "left_", pairCfg.leftInternal);

  const int expectedPerBarrel = static_cast<int>(scaledRayOpts.rayXs.size());
  std::vector<Vec3> rightLaunch;
  std::vector<Vec3> leftLaunch;
  rightLaunch.reserve(scaledRayOpts.rayXs.size());
  leftLaunch.reserve(scaledRayOpts.rayXs.size());
  for (double x : scaledRayOpts.rayXs) {
    const Vec3 lOff = rollRad != 0.0 ? rotateZ({x, scaledRayOpts.rayY, 0.0}, rollRad)
                                     : Vec3{x, scaledRayOpts.rayY, 0.0};
    const Vec3 rOff = rollRad != 0.0 ? rotateZ({x, scaledRayOpts.rayY, 0.0}, -rollRad)
                                     : Vec3{x, scaledRayOpts.rayY, 0.0};
    rightLaunch.push_back({rightObjCenter.x + rOff.x, rightObjCenter.y + rOff.y, startZ});
    leftLaunch.push_back({leftObjCenter.x + lOff.x, leftObjCenter.y + lOff.y, startZ});
  }

  const bool wantLean =
      pairCfg.measureLean || pairCfg.rightInternal.any() || pairCfg.leftInternal.any();
  ImageLeanReport leanReport;
  leanReport.requested = wantLean;
  CollimationReport report;
  report.expectedPerBarrel = expectedPerBarrel;
  report.inputYawArcmin = pairCfg.yawArcmin;
  report.inputPitchArcmin = pairCfg.pitchArcmin;
  report.appliedYawArcmin = pairCfg.yawArcmin;
  report.appliedPitchArcmin = pairCfg.pitchArcmin;

  std::string incompleteReason;
  const bool complete = opticalConfigComplete(cfg, incompleteReason);

  auto makeEmptyBundle = [&]() {
    RayBundle bundle;
    bundle.version = 1;
    bundle.design = cfg.design;
    bundle.wavelengthNm = data::kBandsUm[rayOpts.bandIndex] * 1000.0;
    return bundle;
  };

  auto traceWithLeftTilt = [&](double yaw, double pitch, SideTraceResult& outL, SideTraceResult& outR) {
    const Assembly leftTilted = tiltAssemblyAboutPivot(leftNominal, leftEye, yaw, pitch);
    outL = traceSideRaysWithLaunch(rightAsm, cfg, "right_", rightLaunch, 0, scaledRayOpts);
    outR = traceSideRaysWithLaunch(
        leftTilted, cfg, "left_", leftLaunch, expectedPerBarrel, scaledRayOpts);
  };

  auto evalLeftResidual = [&](const SideTraceResult& rightRes,
                               double yaw,
                               double pitch,
                               CollimationAngles& residualOut) -> bool {
    const Assembly leftTilted = tiltAssemblyAboutPivot(leftNominal, leftEye, yaw, pitch);
    const SideTraceResult leftRes = traceSideRaysWithLaunch(
        leftTilted, cfg, "left_", leftLaunch, expectedPerBarrel, scaledRayOpts);
    if (rightRes.validCount != expectedPerBarrel || leftRes.validCount != expectedPerBarrel ||
        !rightRes.hasMeanDir || !leftRes.hasMeanDir) {
      return false;
    }
    residualOut = measureResidual(rightRes.meanDir, leftRes.meanDir);
    return std::isfinite(residualOut.hArcmin) && std::isfinite(residualOut.vArcmin);
  };

  // Always trace the input configuration once to measure initial coverage and residual.
  SideTraceResult rightRes;
  SideTraceResult leftRes;
  RayBundle finalBundle = makeEmptyBundle();

  if (!nominalMerged.caps.empty() || !nominalMerged.tris.empty()) {
    traceWithLeftTilt(pairCfg.yawArcmin, pairCfg.pitchArcmin, rightRes, leftRes);
    report.rightValidCount = rightRes.validCount;
    report.leftValidCount = leftRes.validCount;
  }

  if (!complete) {
    report.available = false;
    report.reason = incompleteReason;
    if (pairCfg.collimate) {
      throw std::runtime_error("Cannot auto-collimate: " + report.reason);
    }
  } else if (rightRes.validCount != expectedPerBarrel || leftRes.validCount != expectedPerBarrel ||
             !rightRes.hasMeanDir || !leftRes.hasMeanDir) {
    report.available = false;
    std::ostringstream ss;
    ss << "insufficient valid escaped rays (left=" << leftRes.validCount << '/' << expectedPerBarrel
       << ", right=" << rightRes.validCount << '/' << expectedPerBarrel << ')';
    report.reason = ss.str();
    if (pairCfg.collimate) {
      throw std::runtime_error("Cannot auto-collimate: " + report.reason);
    }
  } else {
    report.available = true;
    report.initialResidual = measureResidual(rightRes.meanDir, leftRes.meanDir);
    report.finalResidual = report.initialResidual;
    if (wantLean) {
      const Assembly leftInput = tiltAssemblyAboutPivot(
          leftNominal, leftEye, pairCfg.yawArcmin, pairCfg.pitchArcmin);
      leanReport.available =
          measureBarrelLean(rightAsm, cfg, "right_", rightLaunch, 0, scaledRayOpts,
                            leanReport.initial.rightArcmin) &&
          measureBarrelLean(leftInput, cfg, "left_", leftLaunch, expectedPerBarrel, scaledRayOpts,
                            leanReport.initial.leftArcmin);
      if (leanReport.available) {
        leanReport.final = leanReport.initial;
      }
    }

    if (pairCfg.collimate) {
      double yaw = pairCfg.yawArcmin;
      double pitch = pairCfg.pitchArcmin;
      CollimationAngles cur = report.initialResidual;
      bool converged = maxAbsResidual(cur) < kCollimationResidualTolArcmin;
      int iter = 0;

      while (!converged && iter < kNewtonMaxIterations) {
        ++iter;
        CollimationAngles fyPlus, fyMinus, fpPlus, fpMinus;
        if (!evalLeftResidual(rightRes, yaw + kNewtonFdStepArcmin, pitch, fyPlus) ||
            !evalLeftResidual(rightRes, yaw - kNewtonFdStepArcmin, pitch, fyMinus) ||
            !evalLeftResidual(rightRes, yaw, pitch + kNewtonFdStepArcmin, fpPlus) ||
            !evalLeftResidual(rightRes, yaw, pitch - kNewtonFdStepArcmin, fpMinus)) {
          throw std::runtime_error(
              "Cannot auto-collimate: ray coverage lost during Jacobian evaluation");
        }

        const double denom = 2.0 * kNewtonFdStepArcmin;
        const double j00 = (fyPlus.hArcmin - fyMinus.hArcmin) / denom;
        const double j10 = (fyPlus.vArcmin - fyMinus.vArcmin) / denom;
        const double j01 = (fpPlus.hArcmin - fpMinus.hArcmin) / denom;
        const double j11 = (fpPlus.vArcmin - fpMinus.vArcmin) / denom;
        const double det = j00 * j11 - j01 * j10;
        if (!std::isfinite(det) || std::abs(det) < kNewtonDetMin) {
          throw std::runtime_error("Cannot auto-collimate: singular collimation Jacobian");
        }

        const double dYaw = (-j11 * cur.hArcmin + j01 * cur.vArcmin) / det;
        const double dPitch = (j10 * cur.hArcmin - j00 * cur.vArcmin) / det;
        if (!std::isfinite(dYaw) || !std::isfinite(dPitch) ||
            std::max(std::abs(dYaw), std::abs(dPitch)) > kNewtonMaxStepArcmin) {
          throw std::runtime_error("Cannot auto-collimate: unstable Newton step");
        }

        // Backtracking line search to guarantee residual decrease and full ray coverage.
        const double curNorm = maxAbsResidual(cur);
        bool accepted = false;
        double stepScale = 1.0;
        for (int ls = 0; ls < 8; ++ls) {
          const double candYaw = yaw + stepScale * dYaw;
          const double candPitch = pitch + stepScale * dPitch;
          CollimationAngles cand;
          if (evalLeftResidual(rightRes, candYaw, candPitch, cand) &&
              maxAbsResidual(cand) < curNorm) {
            yaw = candYaw;
            pitch = candPitch;
            cur = cand;
            accepted = true;
            break;
          }
          stepScale *= 0.5;
        }
        if (!accepted) {
          throw std::runtime_error("Cannot auto-collimate: Newton solve failed to improve residual");
        }
        converged = maxAbsResidual(cur) < kCollimationResidualTolArcmin;
      }

      if (!converged) {
        std::ostringstream ss;
        ss << "Cannot auto-collimate: did not converge within " << kNewtonMaxIterations
           << " iterations (residual h=" << formatArcmin(cur.hArcmin)
           << " v=" << formatArcmin(cur.vArcmin) << " arcmin)";
        throw std::runtime_error(ss.str());
      }

      report.solved = true;
      report.iterations = iter;
      report.appliedYawArcmin = yaw;
      report.appliedPitchArcmin = pitch;
      report.correctionYawArcmin = yaw - pairCfg.yawArcmin;
      report.correctionPitchArcmin = pitch - pairCfg.pitchArcmin;
      report.finalResidual = cur;

      // Re-trace final bundle at solved geometry so ray paths match final output geometry.
      traceWithLeftTilt(yaw, pitch, rightRes, leftRes);
      report.rightValidCount = rightRes.validCount;
      report.leftValidCount = leftRes.validCount;
      if (rightRes.validCount != expectedPerBarrel || leftRes.validCount != expectedPerBarrel ||
          !rightRes.hasMeanDir || !leftRes.hasMeanDir) {
        throw std::runtime_error("Cannot auto-collimate: lost ray coverage at solved configuration");
      }
      report.finalResidual = measureResidual(rightRes.meanDir, leftRes.meanDir);
      if (wantLean && leanReport.available) {
        const Assembly leftSolved = tiltAssemblyAboutPivot(
            leftNominal, leftEye, yaw, pitch);
        leanReport.available =
            measureBarrelLean(rightAsm, cfg, "right_", rightLaunch, 0, scaledRayOpts,
                              leanReport.final.rightArcmin) &&
            measureBarrelLean(leftSolved, cfg, "left_", leftLaunch, expectedPerBarrel, scaledRayOpts,
                              leanReport.final.leftArcmin);
      }
    }
  }

  // Final left barrel assembly with applied (input or solved) yaw/pitch.
  const Assembly leftFinal = tiltAssemblyAboutPivot(
      leftNominal, leftEye, report.appliedYawArcmin, report.appliedPitchArcmin);

  // Keep each optical channel on its own side of the hinge plane. The
  // uniformly enlarged Porro prisms impose a tighter minimum IPD.
  for (const Assembly* side : {static_cast<const Assembly*>(&rightAsm), &leftFinal}) {
    for (const auto& tri : side->tris) {
      for (Vec3 vertex : {tri.v0, tri.v1, tri.v2}) {
        if ((side->eye.x < 0 ? -vertex.x : vertex.x) <= 0)
          throw std::runtime_error("Insufficient barrel clearance. Increase IPD (try 64 mm) or use 8x25.");
      }
    }
  }

  finalBundle.rays.reserve(rightRes.paths.size() + leftRes.paths.size());
  finalBundle.rays.insert(finalBundle.rays.end(), rightRes.paths.begin(), rightRes.paths.end());
  finalBundle.rays.insert(finalBundle.rays.end(), leftRes.paths.begin(), leftRes.paths.end());

  PairResult result;
  result.assembly = mergePairAssemblies(rightAsm, leftFinal);
  if (cfg.enabled.isEnabled(Component::Housing))
    addPairBridge(result.assembly, cfg, scale, pairCfg.ipdMm);
  result.scale = scale;
  result.ipdMm = pairCfg.ipdMm;
  result.rightEye = rightEye;
  result.leftEye = leftEye;
  result.rightObjectiveCenter = rightObjCenter;
  result.leftObjectiveCenter = leftEye + rotateYawPitch(
      leftObjCenter - leftEye, report.appliedYawArcmin, report.appliedPitchArcmin);
  result.collimation = report;
  result.rightInternal = pairCfg.rightInternal;
  result.leftInternal = pairCfg.leftInternal;
  result.lean = leanReport;
  result.rays = std::move(finalBundle);
  return result;
}

std::string formatPairReport(const PairResult& result) {
  std::ostringstream ss;
  const auto& c = result.collimation;
  ss << "left_eye: (" << formatCoord(result.leftEye.x) << ", "
     << formatCoord(result.leftEye.y) << ", "
     << formatCoord(result.leftEye.z) << ") mm\n";
  ss << "right_eye: (" << formatCoord(result.rightEye.x) << ", "
     << formatCoord(result.rightEye.y) << ", "
     << formatCoord(result.rightEye.z) << ") mm\n";
  ss << "left_objective: (" << formatCoord(result.leftObjectiveCenter.x) << ", "
     << formatCoord(result.leftObjectiveCenter.y) << ", "
     << formatCoord(result.leftObjectiveCenter.z) << ") mm\n";
  ss << "right_objective: (" << formatCoord(result.rightObjectiveCenter.x) << ", "
     << formatCoord(result.rightObjectiveCenter.y) << ", "
     << formatCoord(result.rightObjectiveCenter.z) << ") mm\n";
  const char* status = c.solved ? "solved" : (c.available ? "measured" : "unavailable");
  ss << "collimation_status: " << status << '\n';
  if (!c.available && !c.reason.empty()) {
    ss << "collimation_reason: " << c.reason << '\n';
  }
  ss << "collimation_valid: left=" << c.leftValidCount << '/' << c.expectedPerBarrel
     << " right=" << c.rightValidCount << '/' << c.expectedPerBarrel << '\n';
  ss << "collimation_input_arcmin: yaw=" << formatArcmin(c.inputYawArcmin)
     << " pitch=" << formatArcmin(c.inputPitchArcmin) << '\n';
  if (c.available) {
    ss << "collimation_initial_arcmin: h=" << formatArcmin(c.initialResidual.hArcmin)
       << " v=" << formatArcmin(c.initialResidual.vArcmin) << '\n';
    ss << "collimation_final_arcmin: h=" << formatArcmin(c.finalResidual.hArcmin)
       << " v=" << formatArcmin(c.finalResidual.vArcmin) << '\n';
    ss << "collimation_correction_arcmin: yaw=" << formatArcmin(c.correctionYawArcmin)
       << " pitch=" << formatArcmin(c.correctionPitchArcmin) << '\n';
  }
  ss << "collimation_applied_arcmin: yaw=" << formatArcmin(c.appliedYawArcmin)
     << " pitch=" << formatArcmin(c.appliedPitchArcmin) << '\n';
  if (c.solved) {
    ss << "collimation_iterations: " << c.iterations << '\n';
  }
  if (result.hinge.enabled) {
    const auto& h = result.hinge;
    ss << "hinge_radius_mm: " << formatCoord(h.radiusMm) << '\n';
    ss << "hinge_angle_deg: " << formatArcmin(h.angleDeg) << '\n';
    if (c.available) {
      ss << "hinge_left_correction_arcmin: yaw=" << formatArcmin(h.leftCorrectionYawArcmin)
         << " pitch=" << formatArcmin(h.leftCorrectionPitchArcmin) << '\n';
      ss << "hinge_right_correction_arcmin: yaw=" << formatArcmin(h.rightCorrectionYawArcmin)
         << " pitch=" << formatArcmin(h.rightCorrectionPitchArcmin) << '\n';
      ss << "hinge_before_arcmin: left=" << formatArcmin(h.beforeMaxLeftArcmin)
         << " right=" << formatArcmin(h.beforeMaxRightArcmin)
         << " pair=" << formatArcmin(h.beforeMaxPairArcmin) << '\n';
      ss << "hinge_after_arcmin: left=" << formatArcmin(h.afterMaxLeftArcmin)
         << " right=" << formatArcmin(h.afterMaxRightArcmin)
         << " pair=" << formatArcmin(h.afterMaxPairArcmin) << '\n';
      for (const auto& s : h.samples) {
        ss << "hinge_sample: ipd=" << formatCoord(s.ipdMm)
           << " left=" << formatArcmin(s.leftErrArcmin)
           << " right=" << formatArcmin(s.rightErrArcmin)
           << " pair=" << formatArcmin(s.pairErrArcmin) << '\n';
      }
    }
  }
  if (result.leftInternal.any() || result.rightInternal.any() || result.lean.requested) {
    const auto& li = result.leftInternal;
    const auto& ri = result.rightInternal;
    ss << "internal_left: clock=" << formatArcmin(li.prismClockArcmin)
       << " yaw=" << formatArcmin(li.prismYawArcmin)
       << " pitch=" << formatArcmin(li.prismPitchArcmin)
       << " x=" << formatArcmin(li.objectiveXmm)
       << " y=" << formatArcmin(li.objectiveYmm) << '\n';
    ss << "internal_right: clock=" << formatArcmin(ri.prismClockArcmin)
       << " yaw=" << formatArcmin(ri.prismYawArcmin)
       << " pitch=" << formatArcmin(ri.prismPitchArcmin)
       << " x=" << formatArcmin(ri.objectiveXmm)
       << " y=" << formatArcmin(ri.objectiveYmm) << '\n';
    ss << "image_lean_status: " << (result.lean.available ? "measured" : "unavailable") << '\n';
    if (result.lean.available) {
      const auto& init = result.lean.initial;
      const auto& fin = result.lean.final;
      ss << "image_lean_initial_arcmin: left=" << formatArcmin(init.leftArcmin)
         << " right=" << formatArcmin(init.rightArcmin)
         << " difference=" << formatArcmin(init.leftArcmin - init.rightArcmin) << '\n';
      ss << "image_lean_final_arcmin: left=" << formatArcmin(fin.leftArcmin)
         << " right=" << formatArcmin(fin.rightArcmin)
         << " difference=" << formatArcmin(fin.leftArcmin - fin.rightArcmin) << '\n';
    }
  }
  return ss.str();
}

} // namespace optics
