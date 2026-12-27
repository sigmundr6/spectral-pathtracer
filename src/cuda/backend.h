#pragma once
#include <atomic>
namespace CGL { class PathTracer; }
namespace gpu {
void render(CGL::PathTracer& pt, const std::atomic<bool>& running, bool spectral);
}
