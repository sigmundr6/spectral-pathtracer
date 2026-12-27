#include "export.h"
#include "optics.h"
#include "pathtracer/pathtracer.h"
#include "pathtracer/camera.h"
#include "scene/light.h"
#include "scene/sphere.h"
#include "scene/triangle.h"

#include <cmath>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace gpu {
namespace {
namespace scene = CGL::SceneObjects;

int index32(size_t n) {
  if (n > INT_MAX) throw std::runtime_error("CUDA scene exceeds 32-bit indexing");
  return static_cast<int>(n);
}

Vec vec(const CGL::Vector3D& v) {
  return {float(v.x), float(v.y), float(v.z)};
}

Material material(const CGL::BSDF* b) {
  Material m{};
  if (auto p = dynamic_cast<const CGL::DiffuseBSDF*>(b)) {
    m.type = Diffuse;
    m.reflectance = vec(p->get_reflectance());
  } else if (auto p = dynamic_cast<const CGL::MirrorBSDF*>(b)) {
    m.type = Mirror;
    m.reflectance = vec(p->get_reflectance());
  } else if (auto p = dynamic_cast<const CGL::GlassBSDF*>(b)) {
    m.type = Glass;
    m.reflectance = vec(p->get_reflectance());
    m.transmittance = vec(p->get_transmittance());
    m.ior = float(p->get_ior());
  } else if (auto p = dynamic_cast<const CGL::RefractionBSDF*>(b)) {
    m.type = Refraction;
    m.transmittance = vec(p->get_transmittance());
    m.ior = float(p->get_ior());
  } else if (auto p = dynamic_cast<const CGL::MicrofacetBSDF*>(b)) {
    m.type = Microfacet;
    m.alpha = float(p->get_alpha());
    m.thickness = float(p->get_thickness());
    m.swing = float(p->get_swing());
    m.opaque = p->is_opaque() ? 1 : 0;
    m.freestanding = p->is_freestanding() ? 1 : 0;
    m.spillX = float(p->get_spill_x());
    m.spillZ = float(p->get_spill_z());
    m.spillRadius = float(p->get_spill_radius());
    m.spillSwirl = float(p->get_spill_swirl());
    const auto& coating = p->get_coating();
    if (coating.size() > 8)
      throw std::runtime_error("Coating layer count exceeds 8");
    m.layers = static_cast<int>(coating.size());
    for (size_t l = 0; l < coating.size(); ++l)
      m.layerNm[l] = float(coating[l].nm);
  } else if (auto p = dynamic_cast<const CGL::ThinFilmBSDF*>(b)) {
    m.type = ThinFilm;
    m.ior = float(p->film_ior());
    m.thickness = float(p->film_thickness());
  } else if (dynamic_cast<const CGL::EmissionBSDF*>(b)) {
    m.type = Emission;
    m.emission = vec(b->get_emission());
  } else {
    throw std::runtime_error("Unsupported or missing CUDA material");
  }
  return m;
}

struct Flatten {
  HostScene& out;
  std::unordered_map<const CGL::BSDF*, int> ids;
  std::vector<const CGL::MicrofacetBSDF*> microfacets;

  void append(const scene::Primitive* src) {
    Primitive p{};
    if (auto t = dynamic_cast<const scene::Triangle*>(src)) {
      p.a = vec(t->p1); p.b = vec(t->p2); p.c = vec(t->p3);
      p.na = vec(t->n1); p.nb = vec(t->n2); p.nc = vec(t->n3);
    } else if (auto s = dynamic_cast<const scene::Sphere*>(src)) {
      p.sphere = 1;
      p.a = vec(s->o);
      p.scale = {1.f, 1.f, 1.f};
      p.radius = float(s->r);
    } else {
      throw std::runtime_error("Unsupported CUDA primitive");
    }
    const auto* b = src->get_bsdf();
    auto id = ids.emplace(b, index32(out.materials.size()));
    if (id.second) {
      out.materials.push_back(material(b));
      microfacets.push_back(dynamic_cast<const CGL::MicrofacetBSDF*>(b));
    }
    p.material = id.first->second;
    out.primitives.push_back(p);
  }

  void visit(const scene::BVHNode* src, int depth) {
    if (!src || depth > 63) throw std::runtime_error("Invalid or too deep CUDA BVH");
    if (src->isLeaf()) {
      size_t first = out.primitives.size();
      for (auto it = src->start; it != src->end; ++it) append(*it);
      if (out.primitives.size() == first) throw std::runtime_error("Empty CUDA BVH leaf");
    } else {
      visit(src->l, depth + 1);
      visit(src->r, depth + 1);
    }
  }
};

void addLight(HostScene& out, const scene::SceneLight* src) {
  Light l{};
  if (auto p = dynamic_cast<const scene::AreaLight*>(src)) {
    l.type = Area;
    l.radiance = vec(p->radiance);
    l.position = vec(p->position);
    l.direction = vec(p->direction);
    l.dimX = vec(p->dim_x);
    l.dimY = vec(p->dim_y);
    l.area = float(p->area);
  } else if (auto p = dynamic_cast<const scene::PointLight*>(src)) {
    l.type = Point;
    l.position = vec(p->position);
    l.radiance = vec(p->radiance);
  } else if (auto p = dynamic_cast<const scene::DirectionalLight*>(src)) {
    l.type = Directional;
    CGL::Vector3D dir;
    double distance, pdf;
    l.radiance = vec(p->sample_L({}, &dir, &distance, &pdf));
    l.direction = vec(dir);
  } else if (auto p = dynamic_cast<const scene::InfiniteHemisphereLight*>(src)) {
    l.type = Hemisphere;
    l.radiance = vec(p->radiance);
  } else if (auto p = dynamic_cast<const scene::EnvironmentLight*>(src)) {
    l.type = Environment;
    const auto* map = p->image();
    if (!out.env.empty() || !map || !map->w || !map->h ||
        map->w > INT_MAX / map->h || map->data.size() != map->w * map->h)
      throw std::runtime_error("Expected one valid CUDA environment map");
    out.params.envWidth = index32(map->w);
    out.params.envHeight = index32(map->h);
    out.env.reserve(map->data.size());
    for (const auto& pixel : map->data) out.env.push_back(vec(pixel));
  } else {
    throw std::runtime_error("Unsupported CUDA light");
  }
  out.lights.push_back(l);
}

void listSpectra(const HostScene& out) {
  const char* lights[] = {"point", "directional", "area", "hemisphere", "environment"};
  const char* materials[] = {"diffuse", "mirror", "glass", "refraction",
                             "emission", "thin film", "microfacet"};
  for (size_t i = 0; i < out.lights.size(); ++i) {
    const auto& l = out.lights[i];
    std::cout << "[spectra] light " << i << " " << lights[l.type] << " RGB "
              << l.radiance.x << " " << l.radiance.y << " " << l.radiance.z << "\n";
  }
  for (size_t i = 0; i < out.materials.size(); ++i) {
    const auto& m = out.materials[i];
    const auto rgb = m.type == Emission ? m.emission :
                     m.type == Refraction ? m.transmittance : m.reflectance;
    std::cout << "[spectra] material " << i << " " << materials[m.type]
              << " RGB " << rgb.x << " " << rgb.y << " " << rgb.z
              << " IOR " << m.ior << "\n";
  }
  for (const auto& p : out.primitives)
    if (p.sphere)
      std::cout << "[spectra] sphere center " << p.a.x << " " << p.a.y << " "
                << p.a.z << " uses material " << p.material << "\n";
}

int* offsetFor(HostScene& out, const std::string& field, size_t index) {
  if (field == "light") {
    if (index >= out.lights.size() || out.lights[index].type == Environment)
      return nullptr;
    return &out.lights[index].radianceOffset;
  }
  if (index >= out.materials.size()) return nullptr;
  auto& m = out.materials[index];
  if (field == "reflectance" &&
      (m.type == Diffuse || m.type == Mirror || m.type == Glass))
    return &m.reflectanceOffset;
  if (field == "transmittance" && (m.type == Glass || m.type == Refraction))
    return &m.transmittanceOffset;
  if (field == "emission" && m.type == Emission) return &m.emissionOffset;
  if (field == "ior" &&
      (m.type == Glass || m.type == Refraction || m.type == ThinFilm))
    return &m.iorOffset;
  return nullptr;
}

void readSpectra(HostScene& out, const std::string& path) {
  if (path == "list") {
    listSpectra(out);
    return;
  }
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot open CS184_SPECTRA file " + path);
  out.spectra.push_back(0); // Offset zero requests reconstruction from RGB.
  std::string line;
  int number = 0;
  while (std::getline(file, line)) {
    ++number;
    std::istringstream row(line.substr(0, line.find('#')));
    std::string field;
    if (!(row >> field)) continue;
    const auto where = path + ":" + std::to_string(number) + ": ";
    int index;
    if (!(row >> index) || index < 0 || !std::isspace(row.peek()))
      throw std::runtime_error(where + "expected a nonnegative index");
    int* offset = offsetFor(out, field, index);
    if (!offset)
      throw std::runtime_error(where + "invalid spectral target, use CS184_SPECTRA=list");
    if (*offset) throw std::runtime_error(where + "duplicate spectrum");
    *offset = index32(out.spectra.size());
    const bool bounded = field == "reflectance" || field == "transmittance";
    for (int band = 0; band < 40; ++band) {
      float value;
      if (!(row >> value) || (!row.eof() && !std::isspace(row.peek())) ||
          !std::isfinite(value) || value < 0 ||
          (bounded && value > 1) || (field == "ior" && value == 0))
        throw std::runtime_error(where + "invalid or missing sample at " +
                                 std::to_string(385 + 10 * band) + " nm");
      out.spectra.push_back(value);
    }
    if (row >> field) throw std::runtime_error(where + "expected exactly 40 samples");
  }
  if (file.bad() || out.spectra.size() == 1)
    throw std::runtime_error("Empty or unreadable CS184_SPECTRA file " + path);
  index32(out.spectra.size());
  std::cout << "[spectra] loaded " << out.spectra.size() / 40
            << " spectra from " << path << "\n";
}
void readSun(HostScene& out, const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot open CS184_SUN file " + path);
  std::vector<double> values;
  double v;
  while (file >> v) {
    if (!std::isfinite(v))
      throw std::runtime_error("CS184_SUN contains non-finite value in " + path);
    values.push_back(v);
  }
  if (!file.eof() || values.size() != 44)
    throw std::runtime_error("CS184_SUN requires exactly 44 finite numbers in " + path);
  double dx = values[0], dy = values[1], dz = values[2];
  double len = std::sqrt(dx * dx + dy * dy + dz * dz);
  if (!(len > 0.0) || !std::isfinite(len))
    throw std::runtime_error("CS184_SUN direction must be nonzero in " + path);
  double deg = values[3];
  if (!(deg > 0.0 && deg <= 5.0))
    throw std::runtime_error("CS184_SUN angular radius must be in (0, 5] degrees in " + path);
  for (int band = 0; band < 40; ++band) {
    if (values[4 + band] < 0.0)
      throw std::runtime_error("CS184_SUN radiance must be non-negative at " +
                               std::to_string(385 + 10 * band) + " nm in " + path);
  }
  if (out.spectra.empty()) out.spectra.push_back(0); // Offset zero means none.
  out.params.sunOffset = index32(out.spectra.size());
  for (int band = 0; band < 40; ++band) out.spectra.push_back(float(values[4 + band]));
  index32(out.spectra.size());
  double halfAngle = 0.5 * deg * (PI / 180.0);
  double s = std::sin(halfAngle);
  double s2 = s * s;
  out.params.sunDirection = {float(dx / len), float(dy / len), float(dz / len)};
  out.params.sunChord2 = float(4.0 * s2);
  out.params.sunSolidAngle = float(4.0 * PI * s2);
}
} // namespace

HostScene export_scene(CGL::PathTracer& pt, bool spectral) {
  if (!pt.camera || !pt.scene || !pt.bvh)
    throw std::runtime_error("CUDA export requires camera, scene and BVH");
  HostScene out;
  Flatten flatten{out, {}, {}};
  flatten.visit(pt.bvh->get_root(), 0);
  for (auto light : pt.scene->lights) addLight(out, light);
  if (pt.envLight && out.env.empty()) addLight(out, pt.envLight);
  if (spectral) {
    const char* path = std::getenv("CS184_SPECTRA");
    if (path && *path) readSpectra(out, path);
  }
  for (size_t i = 0; i < out.materials.size(); ++i) {
    if (out.materials[i].type != Microfacet) continue;
    if (out.spectra.empty()) out.spectra.push_back(0.f); // Offset zero remains reserved.
    out.materials[i].opticsOffset = index32(out.spectra.size());
    const auto* mf = flatten.microfacets[i];
    const auto& layer = mf->get_layer();
    const auto& sub = mf->get_substrate();
    const auto& coating = mf->get_coating();
    const int nLayers = static_cast<int>(coating.size());
    const int count = spectral ? 40 : 3;
    static const double rgbLambda[3] = {620.0, 550.0, 460.0};
    const size_t base = out.spectra.size();
    out.spectra.resize(base + size_t((4 + nLayers) * count));
    for (int j = 0; j < count; ++j) {
      const double lambda = spectral ? double(385 + 10 * j) : rgbLambda[j];
      double n1 = 1.0, k1 = 0.0, n2, k2;
      if (nLayers == 0) layer.eval(lambda, n1, k1);
      sub.eval(lambda, n2, k2);
      out.spectra[base + j] = float(n1);
      out.spectra[base + count + j] = float(k1);
      out.spectra[base + 2 * count + j] = float(n2);
      out.spectra[base + 3 * count + j] = float(k2);
      for (int l = 0; l < nLayers; ++l) {
        double nl, kl;
        coating[l].index.eval(lambda, nl, kl);
        out.spectra[base + (4 + l) * count + j] = float(nl);
      }
    }
  }
  const char* sunPath = std::getenv("CS184_SUN");
  if (sunPath && *sunPath) {
    if (!spectral)
      throw std::runtime_error("CS184_SUN requires spectral renderer (CS184_RENDERER=spectral)");
    if (pt.direct_hemisphere_sample)
      throw std::runtime_error("CS184_SUN cannot be combined with hemisphere sampling (-H)");
    readSun(out, sunPath);
  }

  Params& p = out.params;
  p.numLights = index32(out.lights.size());
  p.spp = index32(pt.ns_aa);
  p.depth = index32(pt.max_ray_depth);
  p.areaSamples = index32(pt.ns_area_light);
  p.accumulate = pt.isAccumBounces != 0;
  p.hemisphere = pt.direct_hemisphere_sample;
  p.batch = index32(pt.samplesPerBatch);
  p.tolerance = float(pt.maxTolerance);
  const auto& c = *pt.camera;
  p.camera.origin = vec(c.position());
  p.camera.forward = vec(c.generate_ray(.5, .5).d);
  p.camera.right = vec(c.right_dir());
  p.camera.up = vec(c.up_dir());
  p.camera.tanX = float(std::tan(c.h_fov() * PI / 360.0));
  p.camera.tanY = float(std::tan(c.v_fov() * PI / 360.0));
  p.camera.lensRadius = float(c.lensRadius);
  p.camera.focalDistance = float(c.focalDistance);
  p.camera.nearClip = float(c.near_clip());
  p.camera.farClip = float(c.far_clip());
  const char* opticsPath = std::getenv("CS184_OPTICS");
  if (opticsPath && *opticsPath) {
    if (!spectral)
      throw std::runtime_error("CS184_OPTICS requires CS184_RENDERER=spectral");
    optics::load(out, opticsPath);
  }
  return out;
}
} // namespace gpu
