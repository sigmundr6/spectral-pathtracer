// Fitted mechanical shells for binoculars. Dimensions are in the unscaled
// barrel's renderer frame (light travels along -Z). Glass is never tessellated here.
#include "optics/pair.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace optics {
namespace {
constexpr double tau = 6.2831853071795864769;
using Ring = std::vector<Vec3>;

struct Shell {
  Assembly& model;
  const AssemblyConfig& cfg;
  Ring circle(Vec3 axis, double depth, double radius) const {
    Ring ring;
    for (int i = 0; i < cfg.housing.ringSegments; ++i) {
      double a = tau * i / cfg.housing.ringSegments;
      ring.push_back({axis.x + radius * std::cos(a), axis.y + radius * std::sin(a), -depth});
    }
    return ring;
  }
  void face(const char* part, Vec3 a, Vec3 b, Vec3 c) {
    model.tris.push_back({Component::Housing, std::nullopt, part, cfg.blackName, a, b, c});
  }
  void band(const char* part, const Ring& front, const Ring& back) {
    for (size_t i = 0; i < front.size(); ++i) {
      size_t j = (i + 1) % front.size();
      face(part, front[i], back[i], back[j]);
      face(part, front[i], back[j], front[j]);
    }
  }
  void profile(const char* part, Vec3 axis, std::vector<std::pair<double, double>> points) {
    auto last = circle(axis, points.front().first, points.front().second);
    for (size_t i = 1; i < points.size(); ++i) {
      auto next = circle(axis, points[i].first, points[i].second);
      band(part, last, next);
      last = std::move(next);
    }
  }

  // Join a circular bezel to an off-centre convex plate. Merge the two
  // angular sweeps so both boundaries share exact vertices with their walls.
  void plate(Ring outer, Vec3 axis, double depth, double radius, bool rear) {
    auto inner = circle(axis, depth, radius);
    auto angle = [&](Vec3 p) {
      double t = std::atan2(p.y - axis.y, p.x - axis.x);
      return t < 0 ? t + tau : t;
    };
    std::sort(outer.begin(), outer.end(), [&](Vec3 a, Vec3 b) { return angle(a) < angle(b); });
    size_t i = 0, j = 0;
    Vec3 a = inner.back(), b = outer.back();
    while (i < inner.size() || j < outer.size()) {
      bool advanceInner = j == outer.size() ||
                          (i < inner.size() && angle(inner[i]) < angle(outer[j]));
      Vec3 c = advanceInner ? inner[i++] : outer[j++];
      if (rear) face("housing_shoulder", a, c, b);
      else face("housing_shoulder", a, b, c);
      if (advanceInner) a = c;
      else b = c;
    }
  }
};
} // namespace

void fitPairHousing(Assembly& model, const AssemblyConfig& cfg) {
  const bool porro = cfg.design == Design::Porro;
  const bool ak = cfg.design == Design::AbbeKoenig;
  const Vec3 eye{model.eye.x, model.eye.y, 0};
  const double a = porro ? cfg.porroPrism.a : (ak ? cfg.abbeKoenigPrism.a : cfg.roofPrism.a);
  const double akEnd = ak ? cfg.abbeKoenigPrism.z0 + 4.0 * std::sqrt(3.0) * a : 0.0;
  const double front = porro ? cfg.porroPrism.z0 - cfg.porroPrism.gap - 2*a - 1.5
                             : (ak ? cfg.abbeKoenigPrism.z0 - 2.0 : cfg.roofPrism.z0 - 2);
  const double rear = porro ? cfg.porroPrism.z0 + 2*a + 1.5
                            : (ak ? akEnd + 2.0 : cfg.roofPrism.z0 + (2+std::sqrt(2.0))*a + 2);
  const double ro = std::max(cfg.halfObjective, cfg.aperture) + .15;
  const double re = std::max({cfg.halfEyepiece, cfg.halfFlattener, cfg.stopR}) + .25;
  const double maxR = porro ? a + 2.5 : (ak ? 13.4 : 14.5);
  if (ro > maxR || re > maxR)
    throw std::runtime_error("Lens radius exceeds the paired housing clearance");

  // Retain the original stop diameters, shelf holes and retaining lips.
  // Remove the wide test tube and trim the outside edges to the new seats.
  auto& tris = model.tris;
  tris.erase(std::remove_if(tris.begin(), tris.end(), [](const TriRecord& t) {
    return t.owner == Component::Housing && t.partName == "housing_barrel";
  }), tris.end());
  for (auto& t : tris) {
    if (t.owner != Component::Housing) continue;
    for (Vec3* v : {&t.v0, &t.v1, &t.v2}) {
      if (t.partName == "housing_prism_mount") {
        const double xLo = porro ? -3*a : -a-.8;
        const double xHi = porro ? a : a+.8;
        const double yLo = porro ? -a : (ak ? -(3.0*a + 0.8) : -a-.8);
        const double yHi = porro ? 3*a : a+.8;
        v->x = std::clamp(v->x, xLo, xHi);
        v->y = std::clamp(v->y, yLo, yHi);
      } else {
        bool obj = t.partName == "housing_aperture_stop" || t.partName == "housing_objective_rings";
        Vec3 center = obj ? Vec3{} : eye;
        double dx = v->x - center.x, dy = v->y - center.y;
        double limit = obj ? ro : re;
        double r = std::hypot(dx, dy);
        if (r > limit) {
          v->x = center.x + dx * limit / r;
          v->y = center.y + dy * limit / r;
        }
      }
    }
  }
  Shell shell{model, cfg};
  if (porro) {
    // Clip the shelf to the diagonal flat without changing any prism port.
    std::vector<TriRecord> clipped;
    for (const auto& t : tris) {
      if (t.partName != "housing_prism_mount") {
        clipped.push_back(t);
        continue;
      }
      Ring poly;
      Vec3 last = t.v2;
      for (Vec3 v : {t.v0,t.v1,t.v2}) {
        double u = last.x + last.y - (2*a+.6), w = v.x + v.y - (2*a+.6);
        if ((u>0) != (w>0)) poly.push_back(last + (v-last)*(u/(u-w)));
        if (w<=0) poly.push_back(v);
        last = v;
      }
      for (size_t j=2; j<poly.size(); ++j)
        clipped.push_back({t.owner,t.mountFor,t.partName,t.surface,poly[0],poly[j-1],poly[j]});
    }
    tris.swap(clipped);
  }
  // Prism body follows the actual glass footprint, with radiused corners.
  // At the front and rear plates the glass occupies only the central region.
  const double cx = porro ? -a : 0, cy = porro ? a : (1-std::sqrt(2.0))*a/2;
  const double pad = porro ? std::max(.78, ro + .9 - a) : .78;
  const double hx = porro ? 2*a+pad : 17.8;
  const double hy = porro ? 2*a+pad : (3+std::sqrt(2.0))*a/2+2.2;
  const double fillet = porro ? 1.2 : 5.;
  auto contour = [&](double z, double inset) {
    Ring ring;
    if (porro) {
      // The offset prisms occupy an L at the shelf. Moving away from
      // their hypotenuses, follow the two 45-degree legs conservatively.
      const double shelf = cfg.porroPrism.z0 - cfg.porroPrism.gap*.5;
      const double x0 = cx-hx+inset, y0 = cy-hy+inset;
      const double x1 = cx+hx-inset - .78*std::max(0., z-shelf);
      const double y1 = cy+hy-inset - .78*std::max(0., shelf-z);
      const double cut = 2*a + 1.6 - inset;
      Ring corners{{x1,y0,-z}, {x1,cut-x1,-z}, {cut-y1,y1,-z},
                   {x0,y1,-z}, {x0,y0,-z}};
      // Same vertex counts at all sections, so the side bands line up.
      for (size_t i=0; i<corners.size(); ++i) {
        Vec3 vertex = corners[i], next = corners[(i+1)%corners.size()];
        Vec3 prev = corners[(i+corners.size()-1)%corners.size()];
        double trim = .8 - inset;
        Vec3 p = vertex + normalized(prev-vertex)*trim;
        Vec3 q = vertex + normalized(next-vertex)*trim;
        Vec3 r = next + normalized(vertex-next)*trim;
        ring.push_back(p);
        for (int j=0; j<40; ++j) ring.push_back(q+(r-q)*(j/40.));
      }
      return ring;
    }
    if (ak) {
      const double rt2 = std::sqrt(2.0);
      const double w = std::max(a + 2.2, ro + 0.9) - inset;
      const double m = 2.2 - inset;
      const double t = m * (rt2 - 1.0);
      const double ySide = -3.0 * a - m * rt2 + w;
      const double yBot = -3.0 * a - m;
      Ring corners{{w, w, -z}, {-w, w, -z}, {-w, ySide, -z},
                   {-t, yBot, -z}, {t, yBot, -z}, {w, ySide, -z}};
      for (size_t i = 0; i < corners.size(); ++i) {
        Vec3 vertex = corners[i];
        Vec3 next = corners[(i + 1) % corners.size()];
        Vec3 prev = corners[(i + corners.size() - 1) % corners.size()];
        double trim = 1.2 - inset;
        Vec3 p = vertex + normalized(prev - vertex) * trim;
        Vec3 q = vertex + normalized(next - vertex) * trim;
        Vec3 r = next + normalized(vertex - next) * trim;
        ring.push_back(p);
        for (int j = 0; j < 32; ++j) ring.push_back(q + (r - q) * (j / 32.0));
      }
      return ring;
    }
    for (int k = 0; k < 4; ++k) {
      for (int j = 0; j <= 6; ++j) {
        double t = (k + j/6.) * tau/4;
        ring.push_back({cx + (k==0 || k==3 ? 1 : -1)*(hx-fillet) + (fillet-inset)*std::cos(t),
                        cy + (k<2 ? 1 : -1)*(hy-fillet) + (fillet-inset)*std::sin(t), -z});
      }
    }
    // Subdivide straight spans for a monotone triangulation even beside
    // the closest edges of an off-axis aperture.
    Ring dense;
    for (size_t i = 0; i < ring.size(); ++i) {
      Vec3 delta = ring[(i+1)%ring.size()] - ring[i];
      int n = static_cast<int>(std::ceil(norm(delta) / 1.5));
      for (int j = 0; j < n; ++j) dense.push_back(ring[i] + delta*(double(j)/n));
    }
    return dense;
  };
  const double bevel = porro ? .45 : 1.;
  auto f = contour(front, bevel), b = contour(rear, bevel);
  auto f1 = contour(front+bevel, 0), b1 = contour(rear-bevel, 0);
  shell.plate(f, {}, front, ro, false);
  shell.band("housing_case", f, f1);
  if (porro) {
    auto mid = contour(cfg.porroPrism.z0 - cfg.porroPrism.gap*.5, 0);
    shell.band("housing_case", f1, mid);
    shell.band("housing_case", mid, b1);
  } else {
    shell.band("housing_case", f1, b1);
  }
  shell.band("housing_case", b1, b);
  shell.plate(b, eye, rear, re, true);

  // Projecting objective bell and ocular cup. The optical openings remain
  // fixed by the aperture stop and the prescription, not by the size of the case.
  const double start = std::min(-10., cfg.objective.front().z-3.);
  const double end = cfg.eyepiece.back().z + model.barrelShift.z + 5.;
  if (end <= rear+12) throw std::runtime_error("Eyepiece inside paired prism housing");
  shell.profile("housing_objective_bell", {}, {
    {front,ro},{start,ro},{start,ro+1.5},{start+.7,ro+2.2},
    {start+2,ro+2.2},{start+2.35,ro+1.85},{front-1.5,ro+1.85},{front,ro+(porro||ak?.22:2.4)}});
  shell.profile("housing_eyecup", eye, {
    {rear,re+(porro||ak?.22:2.15)},{rear+1.5,re+1.7},{end-5,re+1.7},{end-4,re+2.5},
    {end-.7,re+2.5},{end,re+1.8},{end,re},{rear,re}});
  if (porro) {
    double shelf = cfg.porroPrism.z0 - cfg.porroPrism.gap*.5;
    if (ro > a - .1) {
      double zn = cfg.porroPrism.z0 - cfg.porroPrism.gap - a - 2.;
      shell.profile("housing_baffles", {}, {{shelf, a - .1}, {zn, a - .1}, {front, ro}});
    } else {
      shell.profile("housing_baffles", {}, {{shelf, ro}, {front, ro}});
    }
    if (re > a - .1) {
      double zn2 = cfg.porroPrism.z0 + a + 2.;
      shell.profile("housing_baffles", eye, {{rear, re}, {zn2, a - .1}, {shelf, a - .1}});
    } else {
      shell.profile("housing_baffles", eye, {{rear, re}, {shelf, re}});
    }
  }
  for (int i = 0; i < 6; ++i) {
    double d = start + 3. + 1.4*i;
    shell.profile("housing_grip", {}, {{d,ro+1.85},{d+.2,ro+2.16},
                                        {d+.8,ro+2.16},{d+1.,ro+1.85}});
    d = end - 7. - 1.3*i;
    shell.profile("housing_focus", eye, {{d,re+1.7},{d+.2,re+2.04},
                                         {d+.76,re+2.04},{d+.96,re+1.7}});
  }
}

// Fixed-IPD bridge and focus drum. Cosmetic parts do not move the pupils.
void addPairBridge(Assembly& pair, const AssemblyConfig& cfg, double scale, double ipd) {
  Shell shell{pair, cfg};
  const double d = cfg.design == Design::Porro
                       ? cfg.porroPrism.z0 + 2*cfg.porroPrism.a + 1.5
                       : (cfg.design == Design::AbbeKoenig
                              ? cfg.abbeKoenigPrism.z0 + 4.0*std::sqrt(3.0)*cfg.abbeKoenigPrism.a + 2.0
                              : cfg.roofPrism.z0 + (2+std::sqrt(2.0))*cfg.roofPrism.a + 2);
  const double z = (d+13.)*scale;
  const double x = ipd/2 - (std::max({cfg.halfEyepiece, cfg.halfFlattener, cfg.stopR})+1.)*scale;
  for (int side : {-1,1}) {
    const double l = side < 0 ? -x : 4.0, r = side < 0 ? -4.0 : x;
    const double h = 3.8;
    Ring outline{{l,-h,-z+5},{r,-h,-z+5},{r,h,-z+5},{l,h,-z+5}};
    Ring back = outline;
    for (auto& v : back) v.z -= 10;
    const char* name = side < 0 ? "right_housing_bridge" : "left_housing_bridge";
    shell.band(name, outline, back);
    for (int i : {1,2}) {
      shell.face(name,outline[0],outline[i],outline[i+1]);
      shell.face(name,back[0],back[i+1],back[i]);
    }
  }
  const double rad = std::min(9.,x-1.5);
  const char* drum = "housing_focus_drum";
  const double front = z-9, rear = z+16;
  shell.profile(drum, {}, {{front,5.5},{front+1,6.5},{z+5.2,6.5},
                           {z+6.5,rad},{rear-1,rad},{rear,rad-1}});
  for (int i = 0; i < 5; ++i) {
    double p = z+7.+i*1.55;
    shell.profile(drum, {}, {{p,rad},{p+.25,rad+.45},{p+.9,rad+.45},{p+1.15,rad}});
  }
  for (bool end : {false,true}) {
    double depth = end ? rear : front;
    Ring rim = shell.circle({},depth,end ? rad-1 : 5.5);
    if (end) std::reverse(rim.begin(),rim.end());
    for (size_t i = 0; i < rim.size(); ++i)
      shell.face(drum,{0,0,-depth},rim[i],rim[(i+1)%rim.size()]);
  }
}

} // namespace optics
