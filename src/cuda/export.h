#pragma once
#include "data.h"
#include <vector>

namespace CGL { class PathTracer; }

namespace gpu {
// Snapshot of CPU state. Device pointers and render dimensions are set by the launcher.
struct HostScene {
  std::vector<Primitive> primitives;
  std::vector<Material> materials;
  std::vector<Light> lights;
  std::vector<Vec> env;
  std::vector<Vec> picture;
  std::vector<float> spectra;
  Params params{};
};
HostScene export_scene(CGL::PathTracer& pt, bool spectral = false);
} // namespace gpu
