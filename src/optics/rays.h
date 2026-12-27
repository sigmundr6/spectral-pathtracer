#pragma once

#include "optics/assembly.h"

#include <string>
#include <vector>

namespace optics {

struct RayTraceOptions {
  // Index into optics::data::kBandsUm (17 -> 0.555 um / 555 nm green).
  int bandIndex = 17;
  // On-axis parallel ray starting x positions in renderer frame (mm).
  // Nonzero and symmetric across x = 0 so rays hit both sides of the roof ridge.
  std::vector<double> rayXs{-7.0, -3.0, 3.0, 7.0};
  double rayY = 0.0;
  double incidentLengthMm = 15.0;
  double exitLengthMm = 25.0;
  double hitEpsilonMm = 1e-6;
  int maxEvents = 64;
};

struct RayPoint {
  Vec3 position;
  std::string event;   // start, refract, reflect, tir, black, escape, limit, invalid
  std::string part;    // partName from Assembly, or "-" for non-surface points
  std::string surface; // surface name from Assembly, or "-" for non-surface points
};

struct RayPath {
  int index = 0;
  Vec3 startPosition;
  Vec3 startDirection;
  std::vector<RayPoint> points;
  std::string termination; // escape, black, limit, invalid
  int refractionCount = 0;
  int reflectionCount = 0;
};

struct RayBundle {
  int version = 1;
  Design design = Design::Roof;
  double wavelengthNm = 555.0;
  std::vector<RayPath> rays;

  std::string format() const;
  void write(const std::string& path) const;
};

double computeOpticalFrontZ(const Assembly& assembly);

RayPath traceSingleOpticalRay(const Assembly& assembly,
                              int index,
                              const Vec3& startPosition,
                              const Vec3& startDirection,
                              const RayTraceOptions& options = {});

RayBundle traceOpticalRays(const Assembly& assembly, const RayTraceOptions& options = {});

} // namespace optics
