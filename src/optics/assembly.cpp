#include "optics/assembly.h"
#include "optics/assembly_data.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace optics {
namespace {

constexpr double kPi = 3.14159265358979323846;

double cleanZero(double v) {
  return v == 0.0 ? 0.0 : v;
}

double copysignOne(double v) {
  return std::copysign(1.0, v);
}

std::string formatNum(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.12g", cleanZero(v));
  return std::string(buf);
}

std::string formatRoundTrip(double v) {
  if (!std::isfinite(v)) {
    throw std::runtime_error("Cannot format non-finite prescription value");
  }
  std::ostringstream ss;
  ss.imbue(std::locale::classic());
  ss << std::setprecision(std::numeric_limits<double>::max_digits10) << cleanZero(v);
  return ss.str();
}

std::string trimLine(const std::string& s) {
  size_t start = 0;
  while (start < s.size() && (s[start] == ' ' || s[start] == '\t' || s[start] == '\r')) {
    ++start;
  }
  size_t end = s.size();
  while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r')) {
    --end;
  }
  return s.substr(start, end - start);
}

std::vector<std::string> splitWhitespaceStrict(const std::string& line) {
  std::vector<std::string> tokens;
  size_t i = 0;
  while (i < line.size()) {
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) {
      ++i;
    }
    if (i >= line.size()) {
      break;
    }
    size_t j = i;
    while (j < line.size() && line[j] != ' ' && line[j] != '\t') {
      ++j;
    }
    tokens.push_back(line.substr(i, j - i));
    i = j;
  }
  return tokens;
}

bool parseDoubleStrict(const std::string& token, double& out) {
  if (token.empty()) {
    return false;
  }
  size_t i = 0;
  if (token[i] == '+' || token[i] == '-') {
    ++i;
  }
  bool hasDigits = false;
  while (i < token.size() && token[i] >= '0' && token[i] <= '9') {
    hasDigits = true;
    ++i;
  }
  if (i < token.size() && token[i] == '.') {
    ++i;
    while (i < token.size() && token[i] >= '0' && token[i] <= '9') {
      hasDigits = true;
      ++i;
    }
  }
  if (!hasDigits) {
    return false;
  }
  if (i < token.size() && (token[i] == 'e' || token[i] == 'E')) {
    ++i;
    if (i < token.size() && (token[i] == '+' || token[i] == '-')) {
      ++i;
    }
    bool hasExp = false;
    while (i < token.size() && token[i] >= '0' && token[i] <= '9') {
      hasExp = true;
      ++i;
    }
    if (!hasExp) {
      return false;
    }
  }
  if (i != token.size()) {
    return false;
  }
  std::istringstream iss(token);
  iss.imbue(std::locale::classic());
  double v = 0.0;
  iss >> v;
  if (iss.fail() || !iss.eof() || !std::isfinite(v)) {
    return false;
  }
  out = cleanZero(v);
  return true;
}

bool parseIndexStrict(const std::string& token, size_t& out) {
  if (token.empty() || token.size() > 9) {
    return false;
  }
  if (token.size() > 1 && token[0] == '0') {
    return false;
  }
  size_t val = 0;
  for (char ch : token) {
    if (ch < '0' || ch > '9') {
      return false;
    }
    val = val * 10 + static_cast<size_t>(ch - '0');
  }
  out = val;
  return true;
}

constexpr int kPrescriptionVersion = 1;

enum class LensGroup {
  Objective = 0,
  Flattener = 1,
  Eyepiece = 2,
};

const char* lensGroupName(LensGroup g) {
  switch (g) {
    case LensGroup::Objective: return "objective";
    case LensGroup::Flattener: return "flattener";
    case LensGroup::Eyepiece: return "eyepiece";
  }
  throw std::runtime_error("Unknown lens group enum value");
}

bool parseLensGroup(const std::string& text, LensGroup& out) {
  if (text == "objective") { out = LensGroup::Objective; return true; }
  if (text == "flattener") { out = LensGroup::Flattener; return true; }
  if (text == "eyepiece") { out = LensGroup::Eyepiece; return true; }
  return false;
}

std::vector<LensRow>& groupRows(AssemblyConfig& cfg, LensGroup g) {
  switch (g) {
    case LensGroup::Objective: return cfg.objective;
    case LensGroup::Flattener: return cfg.flattener;
    case LensGroup::Eyepiece: return cfg.eyepiece;
  }
  throw std::runtime_error("Unknown lens group enum value");
}

const std::vector<LensRow>& groupRows(const AssemblyConfig& cfg, LensGroup g) {
  switch (g) {
    case LensGroup::Objective: return cfg.objective;
    case LensGroup::Flattener: return cfg.flattener;
    case LensGroup::Eyepiece: return cfg.eyepiece;
  }
  throw std::runtime_error("Unknown lens group enum value");
}

double& groupHalf(AssemblyConfig& cfg, LensGroup g) {
  switch (g) {
    case LensGroup::Objective: return cfg.halfObjective;
    case LensGroup::Flattener: return cfg.halfFlattener;
    case LensGroup::Eyepiece: return cfg.halfEyepiece;
  }
  throw std::runtime_error("Unknown lens group enum value");
}

double groupHalf(const AssemblyConfig& cfg, LensGroup g) {
  switch (g) {
    case LensGroup::Objective: return cfg.halfObjective;
    case LensGroup::Flattener: return cfg.halfFlattener;
    case LensGroup::Eyepiece: return cfg.halfEyepiece;
  }
  throw std::runtime_error("Unknown lens group enum value");
}

void writeFileStrict(const std::string& path, const std::string& content) {
  if (path.empty()) {
    throw std::runtime_error("Output path must not be empty");
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("Cannot open output file for writing: " + path);
  }
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  out.flush();
  if (!out) {
    throw std::runtime_error("Failed writing output file: " + path);
  }
}

std::vector<double> computeEdges(const std::vector<LensRow>& rows, double half) {
  if (!std::isfinite(half) || !(half > 0.0)) {
    throw std::runtime_error("Lens half-aperture must be finite and positive");
  }
  std::vector<double> edges;
  edges.reserve(rows.size());
  for (const auto& row : rows) {
    const double r = row.radius;
    if (!std::isfinite(row.z) || !std::isfinite(r) || r == 0.0) {
      throw std::runtime_error("Lens surface z and radius must be finite and radius must be non-zero");
    }
    if (!(half < std::abs(r))) {
      throw std::runtime_error("Lens half-aperture must satisfy 0 < half < |radius|");
    }
    double sag = 0.0;
    const double r2 = r * r;
    const double h2 = half * half;
    if (std::isfinite(r2) && std::isfinite(h2)) {
      sag = r - copysignOne(r) * std::sqrt(r2 - h2);
    } else {
      const double ratio = half / std::abs(r);
      sag = r - copysignOne(r) * (std::abs(r) * std::sqrt(1.0 - ratio * ratio));
    }
    const double edge = row.z + sag;
    if (!std::isfinite(sag) || !std::isfinite(edge)) {
      throw std::runtime_error("Computed lens edge position is not finite");
    }
    edges.push_back(edge);
  }
  return edges;
}

void validateLensGroup(const std::string& label,
                       const std::vector<LensRow>& rows,
                       double half,
                       std::vector<double>& edgesOut) {
  edgesOut = computeEdges(rows, half);
  for (size_t i = 0; i < rows.size(); ++i) {
    if (i > 0) {
      if (!(rows[i].z > rows[i - 1].z)) {
        std::ostringstream msg;
        msg << label << " axial vertices must be strictly increasing (surface "
            << (i - 1) << " z=" << formatRoundTrip(rows[i - 1].z)
            << ", surface " << i << " z=" << formatRoundTrip(rows[i].z) << ")";
        throw std::runtime_error(msg.str());
      }
      if (!(edgesOut[i] > edgesOut[i - 1])) {
        std::ostringstream msg;
        msg << label << " surface edges intersect or reverse order at semi-aperture "
            << formatRoundTrip(half) << " (surface " << (i - 1)
            << " edge=" << formatRoundTrip(edgesOut[i - 1])
            << ", surface " << i << " edge=" << formatRoundTrip(edgesOut[i]) << ")";
        throw std::runtime_error(msg.str());
      }
    }
  }
}

void validateLayers(const std::vector<Layer>& layers,
                    const std::unordered_set<std::string>& indexNames,
                    const std::string& label) {
  if (layers.size() > 8) {
    throw std::runtime_error(label + " exceeds renderer limit of 8 coating layers");
  }
  for (const auto& layer : layers) {
    if (!indexNames.count(layer.material)) {
      throw std::runtime_error(label + " references unknown dielectric material '" + layer.material + "'");
    }
    if (!std::isfinite(layer.thicknessNm) || layer.thicknessNm < 0.0 || layer.thicknessNm > 1000.0) {
      throw std::runtime_error(label + " has invalid layer thickness");
    }
  }
}

struct Plane {
  Vec3 p;
  Vec3 n;
};

struct Builder {
  const AssemblyConfig& cfg;
  Assembly& out;
  Vec3 shift{0.0, 0.0, 0.0};

  void addSurface(const std::string& name,
                  const std::string& front,
                  const std::string& back,
                  const std::vector<Layer>& layers = {}) {
    out.surfaces.push_back({name, front, back, layers});
  }

  void addTri(Component owner,
              std::optional<Component> mountFor,
              const std::string& partName,
              const std::string& surface,
              const Vec3& pIn,
              const Vec3& qIn,
              const Vec3& rIn,
              const std::optional<Vec3>& normalIn = std::nullopt) {
    Vec3 p = hadamard(pIn + shift, cfg.turn);
    Vec3 q = hadamard(qIn + shift, cfg.turn);
    Vec3 r = hadamard(rIn + shift, cfg.turn);
    if (normalIn.has_value()) {
      const Vec3 target = hadamard(*normalIn, cfg.turn);
      if (dot(cross(q - p, r - p), target) < 0.0) {
        std::swap(q, r);
      }
    }
    out.tris.push_back({owner, mountFor, partName, surface, p, q, r});
  }

  void addPolygon(Component owner,
                  std::optional<Component> mountFor,
                  const std::string& partName,
                  const std::string& surface,
                  const std::vector<Vec3>& pts,
                  const std::optional<Vec3>& normal = std::nullopt) {
    if (pts.size() < 3) {
      throw std::runtime_error("Polygon requires at least 3 vertices");
    }
    for (size_t i = 1; i + 1 < pts.size(); ++i) {
      addTri(owner, mountFor, partName, surface, pts[0], pts[i], pts[i + 1], normal);
    }
  }

  void addCap(Component owner,
              const std::string& partName,
              const std::string& surface,
              double vertex,
              double signedRadius,
              double half) {
    const Vec3 center = hadamard(Vec3{0.0, 0.0, vertex + signedRadius} + shift, cfg.turn);
    const Vec3 axis = normalized({0.0, 0.0, -copysignOne(signedRadius) * cfg.turn.z});
    out.caps.push_back({
        owner,
        partName,
        surface,
        center,
        std::abs(signedRadius),
        axis,
        half,
        vertex,
        signedRadius,
        shift,
    });
  }

  void addCone(Component owner,
               std::optional<Component> mountFor,
               const std::string& partName,
               const std::string& surface,
               double z0,
               double r0,
               double z1,
               double r1) {
    const int n = cfg.housing.ringSegments;
    auto ringPoint = [&](double z, double r, int i) -> Vec3 {
      if (i == n) {
        return {r, 0.0, z};
      }
      const double t = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(n);
      return {r * std::cos(t), r * std::sin(t), z};
    };
    for (int i = 0; i < n; ++i) {
      const Vec3 p0 = ringPoint(z0, r0, i);
      const Vec3 p1 = ringPoint(z0, r0, i + 1);
      const Vec3 q0 = ringPoint(z1, r1, i);
      const Vec3 q1 = ringPoint(z1, r1, i + 1);
      if (r0 != 0.0 && r1 != 0.0) {
        addPolygon(owner, mountFor, partName, surface, {p0, p1, q1, q0});
      } else if (r0 != 0.0) {
        addPolygon(owner, mountFor, partName, surface, {p0, p1, q0});
      } else if (r1 != 0.0) {
        addPolygon(owner, mountFor, partName, surface, {p0, q1, q0});
      }
    }
  }

  void addTube(Component owner,
               std::optional<Component> mountFor,
               const std::string& partName,
               const std::string& surface,
               double z0,
               double z1,
               double radius) {
    addCone(owner, mountFor, partName, surface, z0, radius, z1, radius);
  }

  void addRing(Component owner,
               std::optional<Component> mountFor,
               const std::string& partName,
               const std::string& surface,
               double z,
               double r0,
               double r1) {
    addCone(owner, mountFor, partName, surface, z, r0, z, r1);
  }

  void addLensGroup(Component owner,
                    const std::vector<LensRow>& rows,
                    const std::vector<double>& edges,
                    double half,
                    const std::string& tag) {
    std::string before = "air";
    std::vector<Layer> arRev(cfg.ar.rbegin(), cfg.ar.rend());
    for (size_t k = 0; k < rows.size(); ++k) {
      const auto& row = rows[k];
      std::vector<Layer> stack;
      if (before == "air") {
        stack = cfg.ar;
      } else if (row.glass == "air") {
        stack = arRev;
      }
      const std::string surfName = tag + std::to_string(k);
      const std::string partName = tag + "_" + std::to_string(k);
      if (row.radius > 0.0) {
        addSurface(surfName, before, row.glass, stack);
      } else {
        std::vector<Layer> stackRev(stack.rbegin(), stack.rend());
        addSurface(surfName, row.glass, before, stackRev);
      }
      addCap(owner, partName, surfName, row.z, row.radius, half);
      before = row.glass;
    }

    const std::string rimPart = tag + "_rim";
    const double rimRadius = half * cfg.housing.rimScale;
    for (size_t k = 0; k + 1 < rows.size(); ++k) {
      if (rows[k].glass != "air") {
        addTube(owner, std::nullopt, rimPart, cfg.blackName, edges[k], edges[k + 1], rimRadius);
      }
    }
  }

  void addRoofPrisms() {
    const auto& p = cfg.roofPrism;
    const double a = p.a;
    const double z0 = p.z0;
    const double gap = p.gap;
    const double rt2 = std::sqrt(2.0);
    const double q = 1.0 + rt2;
    const double r = std::sqrt(0.5);
    const double c8 = std::cos(kPi / 8.0);
    const double s8 = std::sin(kPi / 8.0);

    auto at = [&](double y, double z) -> Vec3 { return {0.0, y, z0 + z}; };
    auto moved = [&](double y, double z) -> Vec3 { return at(y + gap * (rt2 - 1.0), z + gap); };

    const Plane A{at(0.0, 0.0), {0.0, 0.0, -1.0}};
    const Plane B{at(a, 0.0), {0.0, r, r}};
    const Plane C{at(-a, 0.0), {0.0, -c8, -s8}};
    const Plane D{moved(a, 0.0), {0.0, -r, -r}};
    const Plane E{moved(0.0, q * a), {0.0, 0.0, 1.0}};
    const Plane R{moved(a, 0.0), {r, r * c8, -r * s8}};
    const Plane L{moved(a, 0.0), {-r, r * c8, -r * s8}};

    auto solveOn = [](const Plane& p1, const Plane& p2, double x) -> Vec3 {
      const double det = p1.n.y * p2.n.z - p1.n.z * p2.n.y;
      if (std::abs(det) < 1e-15) {
        throw std::runtime_error("Degenerate Schmidt-Pechan plane intersection");
      }
      const double rhs1 = dot(p1.n, p1.p) - p1.n.x * x;
      const double rhs2 = dot(p2.n, p2.p) - p2.n.x * x;
      const double y = (rhs1 * p2.n.z - rhs2 * p1.n.z) / det;
      const double z = (p1.n.y * rhs2 - p2.n.y * rhs1) / det;
      return {x, y, z};
    };

    const std::array<std::pair<double, double>, 3> pechan = {{
        {a, z0},
        {-a, z0},
        {-q * a, z0 + (q + 1.0) * a},
    }};
    const double sy = gap * (rt2 - 1.0);
    const double sz = z0 + gap;
    const std::array<std::pair<double, double>, 3> schmidt = {{
        {a + sy, sz},
        {-rt2 * a + sy, q * a + sz},
        {2.0 * a + sy, q * a + sz},
    }};

    addSurface("window", "air", p.glass, cfg.ar);
    addSurface("silvered", p.glass, p.mirror);
    addSurface("roof", p.glass, "air", p.phase);

    auto p3 = [](double x, const std::pair<double, double>& yz) -> Vec3 {
      return {x, yz.first, yz.second};
    };

    // Pechan prism: corners 0=A/B, 1=A/C, 2=B/C.
    const std::string pechanPart = "pechan_prism";
    addPolygon(Component::Prism, std::nullopt, pechanPart, "window",
               {p3(-a, pechan[0]), p3(a, pechan[0]), p3(a, pechan[1]), p3(-a, pechan[1])}, A.n);
    addPolygon(Component::Prism, std::nullopt, pechanPart, "window",
               {p3(-a, pechan[0]), p3(a, pechan[0]), p3(a, pechan[2]), p3(-a, pechan[2])}, B.n);
    addPolygon(Component::Prism, std::nullopt, pechanPart, "silvered",
               {p3(-a, pechan[1]), p3(a, pechan[1]), p3(a, pechan[2]), p3(-a, pechan[2])}, -C.n);
    for (double x : {-a, a}) {
      addPolygon(Component::Prism, std::nullopt, pechanPart, cfg.blackName,
                 {p3(x, pechan[0]), p3(x, pechan[1]), p3(x, pechan[2])}, Vec3{x, 0.0, 0.0});
    }

    // Schmidt prism: corners 0=D/ridge, 1=D/E, 2=E/ridge.
    const std::string schmidtPart = "schmidt_prism";
    const Vec3 d0 = p3(0.0, schmidt[0]);
    const Vec3 e0 = p3(0.0, schmidt[2]);
    const Vec3 dR = solveOn(R, D, a);
    const Vec3 eR = solveOn(R, E, a);
    const Vec3 dL = solveOn(L, D, -a);
    const Vec3 eL = solveOn(L, E, -a);

    addPolygon(Component::Prism, std::nullopt, schmidtPart, "roof", {d0, dR, eR, e0}, -R.n);
    addPolygon(Component::Prism, std::nullopt, schmidtPart, cfg.blackName,
               {dR, p3(a, schmidt[1]), eR}, Vec3{a, 0.0, 0.0});
    addPolygon(Component::Prism, std::nullopt, schmidtPart, "roof", {d0, dL, eL, e0}, -L.n);
    addPolygon(Component::Prism, std::nullopt, schmidtPart, cfg.blackName,
               {dL, p3(-a, schmidt[1]), eL}, Vec3{-a, 0.0, 0.0});

    addPolygon(Component::Prism, std::nullopt, schmidtPart, "window",
               {d0, dR, p3(a, schmidt[1]), p3(-a, schmidt[1]), dL}, D.n);
    addPolygon(Component::Prism, std::nullopt, schmidtPart, "window",
               {e0, eR, p3(a, schmidt[1]), p3(-a, schmidt[1]), eL}, E.n);
  }

  void addPorroPrisms() {
    const auto& p = cfg.porroPrism;
    const double a = p.a;
    const double z1 = p.z0;
    const double z2 = p.z0 - p.gap;
    const double q = std::sqrt(0.5);

    addSurface("window", "air", p.glass, cfg.ar);
    addSurface("leg", "air", p.glass);

    // Prism 1
    const std::string p1 = "porro_prism_1";
    addPolygon(Component::Prism, std::nullopt, p1, "window",
               {{-a, -a, z1}, {3.0 * a, -a, z1}, {3.0 * a, a, z1}, {-a, a, z1}},
               Vec3{0.0, 0.0, -1.0});
    addPolygon(Component::Prism, std::nullopt, p1, "leg",
               {{-a, -a, z1}, {a, -a, z1 + 2.0 * a}, {a, a, z1 + 2.0 * a}, {-a, a, z1}},
               Vec3{-q, 0.0, q});
    addPolygon(Component::Prism, std::nullopt, p1, "leg",
               {{a, -a, z1 + 2.0 * a}, {3.0 * a, -a, z1}, {3.0 * a, a, z1}, {a, a, z1 + 2.0 * a}},
               Vec3{q, 0.0, q});
    for (double y : {-a, a}) {
      addPolygon(Component::Prism, std::nullopt, p1, cfg.blackName,
                 {{-a, y, z1}, {3.0 * a, y, z1}, {a, y, z1 + 2.0 * a}},
                 Vec3{0.0, y / a, 0.0});
    }
    if (p.groove > 0.0) {
      const double d = p.groove;
      addPolygon(Component::Prism, std::nullopt, p1, cfg.blackName,
                 {{a, -a, z1}, {a, a, z1}, {a, a, z1 + d}, {a, -a, z1 + d}});
    }

    // Prism 2
    const std::string p2 = "porro_prism_2";
    addPolygon(Component::Prism, std::nullopt, p2, "window",
               {{a, -a, z2}, {3.0 * a, -a, z2}, {3.0 * a, 3.0 * a, z2}, {a, 3.0 * a, z2}},
               Vec3{0.0, 0.0, 1.0});
    addPolygon(Component::Prism, std::nullopt, p2, "leg",
               {{a, -a, z2}, {3.0 * a, -a, z2}, {3.0 * a, a, z2 - 2.0 * a}, {a, a, z2 - 2.0 * a}},
               Vec3{0.0, -q, -q});
    addPolygon(Component::Prism, std::nullopt, p2, "leg",
               {{a, a, z2 - 2.0 * a}, {3.0 * a, a, z2 - 2.0 * a}, {3.0 * a, 3.0 * a, z2}, {a, 3.0 * a, z2}},
               Vec3{0.0, q, -q});
    for (double x : {a, 3.0 * a}) {
      addPolygon(Component::Prism, std::nullopt, p2, cfg.blackName,
                 {{x, -a, z2}, {x, 3.0 * a, z2}, {x, a, z2 - 2.0 * a}},
                 Vec3{(x - 2.0 * a) / a, 0.0, 0.0});
    }
    if (p.groove > 0.0) {
      const double d = p.groove;
      addPolygon(Component::Prism, std::nullopt, p2, cfg.blackName,
                 {{a, a, z2}, {3.0 * a, a, z2}, {3.0 * a, a, z2 - d}, {a, a, z2 - d}});
    }
  }

  void addAbbeKoenigPrism() {
    const auto& p = cfg.abbeKoenigPrism;
    const double a = p.a;
    const double z0 = p.z0;
    const double z1 = z0 + 4.0 * std::sqrt(3.0) * a;
    const double foot = z0 + 2.0 * a;
    const double q = std::sqrt(3.0) / 2.0;

    addSurface("window", "air", p.glass, cfg.ar);
    addSurface("leg", "air", p.glass);
    addSurface("roof", p.glass, "air", p.phase);

    const std::pair<double, double> top0{a, z0};
    const std::pair<double, double> notch{-a, (z0 + z1) / 2.0};
    const std::pair<double, double> top1{a, z1};
    const std::pair<double, double> low1{-a, z1};
    const std::pair<double, double> foot1{-3.0 * a, z0 + z1 - foot};
    const std::pair<double, double> foot0{-3.0 * a, foot};
    const std::pair<double, double> low0{-a, z0};

    auto p3 = [](double x, const std::pair<double, double>& yz) -> Vec3 {
      return {x, yz.first, yz.second};
    };
    auto up = [&](const std::pair<double, double>& low, const std::pair<double, double>& ft) {
      return std::pair<double, double>{-2.0 * a, ft.second + (low.second - ft.second) / 2.0};
    };
    const auto side0 = up(low0, foot0);
    const auto side1 = up(low1, foot1);

    const std::string part = "abbe_koenig_prism";
    auto quad = [&](const std::string& surf,
                    const std::pair<double, double>& c,
                    const std::pair<double, double>& d,
                    const Vec3& n) {
      addPolygon(Component::Prism, std::nullopt, part, surf,
                 {p3(-a, c), p3(a, c), p3(a, d), p3(-a, d)}, n);
    };

    quad("window", low0, top0, {0.0, 0.0, -1.0});
    quad("leg", top0, notch, {0.0, q, 0.5});
    quad("leg", notch, top1, {0.0, q, -0.5});
    quad("window", top1, low1, {0.0, 0.0, 1.0});

    for (double s : {-1.0, 1.0}) {
      addPolygon(Component::Prism, std::nullopt, part, "roof",
                 {p3(0.0, foot0), p3(0.0, foot1), p3(s * a, side1), p3(s * a, side0)},
                 Vec3{-s, 1.0, 0.0});
      const double x = s * a;
      const std::pair<double, double> middle{-2.0 * a, notch.second};
      addPolygon(Component::Prism, std::nullopt, part, cfg.blackName,
                 {p3(x, top0), p3(x, notch), p3(x, middle), p3(x, side0), p3(x, low0)},
                 Vec3{s, 0.0, 0.0});
      addPolygon(Component::Prism, std::nullopt, part, cfg.blackName,
                 {p3(x, notch), p3(x, top1), p3(x, low1), p3(x, side1), p3(x, middle)},
                 Vec3{s, 0.0, 0.0});
    }

    addPolygon(Component::Prism, std::nullopt, part, cfg.blackName,
               {p3(-a, low0), p3(a, low0), p3(a, side0), p3(0.0, foot0), p3(-a, side0)},
               Vec3{0.0, -1.0, -1.0});
    addPolygon(Component::Prism, std::nullopt, part, cfg.blackName,
               {p3(-a, low1), p3(a, low1), p3(a, side1), p3(0.0, foot1), p3(-a, side1)},
               Vec3{0.0, -1.0, 1.0});
  }

  void addEyepieceHousingRings(const std::vector<double>& beforeEdges,
                               const std::vector<double>& backEdges,
                               double inner,
                               double outer) {
    const double tight = cfg.housing.tightScale;
    // Independent field stop ring: always kept when housing is enabled.
    addRing(Component::Housing, std::nullopt, "housing_field_stop", cfg.blackName,
            cfg.stopZ, cfg.stopR, inner);

    if (cfg.enabled.isEnabled(Component::Flattener) && !beforeEdges.empty()) {
      addRing(Component::Housing, Component::Flattener, "housing_flattener_rings", cfg.blackName,
              beforeEdges.front(), cfg.halfFlattener * tight, inner);
      if (std::abs(beforeEdges.back() - cfg.stopZ) > 1e-9) {
        addRing(Component::Housing, Component::Flattener, "housing_flattener_rings", cfg.blackName,
                beforeEdges.back(), cfg.halfFlattener * tight, inner);
      }
    }

    if (cfg.enabled.isEnabled(Component::Eyepiece) && !backEdges.empty()) {
      addRing(Component::Housing, Component::Eyepiece, "housing_eyepiece_rings", cfg.blackName,
              backEdges.front(), cfg.halfEyepiece * tight, inner);
      addRing(Component::Housing, Component::Eyepiece, "housing_eyepiece_rings", cfg.blackName,
              backEdges.back(), cfg.halfEyepiece * tight, outer);
    }
  }
};

Vec3 computePorroShift(const AssemblyConfig& cfg) {
  const auto& p = cfg.porroPrism;
  const double path = 8.0 * p.a;
  const double dz = cfg.fold - path - 2.0 * p.gap +
                    path * (1.0 / p.refGlassIndex550 - 1.0 / p.glassIndex550) +
                    (path - 8.0 * p.refA) * (1.0 - 1.0 / p.glassIndex550);
  return {2.0 * p.a, 2.0 * p.a, dz};
}

double roofPrismEnd(const RoofPrismConfig& p) {
  return p.z0 + p.gap + (1.0 + std::sqrt(2.0)) * p.a;
}

double abbeKoenigPrismEnd(const AbbeKoenigPrismConfig& p) {
  return p.z0 + 4.0 * std::sqrt(3.0) * p.a;
}

void buildOrthonormalBasis(const Vec3& axis, Vec3& u, Vec3& v) {
  const Vec3 ref = std::abs(axis.x) < 0.7 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
  v = normalized(cross(axis, ref));
  u = normalized(cross(v, axis));
}

} // namespace

const char* componentName(Component c) {
  switch (c) {
    case Component::Objective: return "objective";
    case Component::Prism: return "prism";
    case Component::Flattener: return "flattener";
    case Component::Eyepiece: return "eyepiece";
    case Component::Housing: return "housing";
  }
  throw std::runtime_error("Unknown component enum value");
}

const char* designName(Design d) {
  switch (d) {
    case Design::Roof: return "roof";
    case Design::Porro: return "porro";
    case Design::AbbeKoenig: return "abbe_koenig";
  }
  throw std::runtime_error("Unknown design enum value");
}

bool parseComponent(const std::string& text, Component& out) {
  if (text == "objective") { out = Component::Objective; return true; }
  if (text == "prism") { out = Component::Prism; return true; }
  if (text == "flattener") { out = Component::Flattener; return true; }
  if (text == "eyepiece") { out = Component::Eyepiece; return true; }
  if (text == "housing") { out = Component::Housing; return true; }
  return false;
}

bool parseDesign(const std::string& text, Design& out) {
  if (text == "roof") { out = Design::Roof; return true; }
  if (text == "porro") { out = Design::Porro; return true; }
  if (text == "abbe_koenig") { out = Design::AbbeKoenig; return true; }
  return false;
}

double norm(const Vec3& v) {
  return std::sqrt(dot(v, v));
}

Vec3 normalized(const Vec3& v) {
  const double len = norm(v);
  if (!(len > 0.0) || !std::isfinite(len)) {
    throw std::runtime_error("Cannot normalize zero or non-finite vector");
  }
  return v * (1.0 / len);
}

AssemblyConfig makeDefaultConfig(Design design) {
  AssemblyConfig cfg;
  cfg.design = design;
  cfg.enabled = ComponentSet::all();
  cfg.turn = {data::kTurn[0], data::kTurn[1], data::kTurn[2]};
  cfg.aperture = data::kAperture;
  cfg.halfObjective = data::kHalfObjective;
  cfg.fold = data::kFold;

  for (int i = 0; i < data::kObjectiveCount; ++i) {
    const auto& r = data::kObjective[i];
    cfg.objective.push_back({r.z, r.radius, r.glass});
  }
  for (int i = 0; i < data::kFlatBeforeCount; ++i) {
    const auto& r = data::kFlatBefore[i];
    cfg.flattener.push_back({r.z, r.radius, r.glass});
  }
  cfg.halfFlattener = data::kFlatHalfBefore;
  for (int i = 0; i < data::kFlatRowsCount; ++i) {
    const auto& r = data::kFlatRows[i];
    cfg.eyepiece.push_back({r.z, r.radius, r.glass});
  }
  cfg.halfEyepiece = data::kFlatHalf;
  cfg.stopZ = data::kFlatStopZ;
  cfg.stopR = data::kFlatStopR;
  cfg.eyeZ = data::kFlatEyeZ;

  for (int i = 0; i < data::kMgf2Count; ++i) {
    cfg.ar.push_back({data::kMgf2[i].material, data::kMgf2[i].thicknessNm});
  }

  cfg.roofPrism.a = data::kRoofPrism.a;
  cfg.roofPrism.z0 = data::kRoofPrism.z0;
  cfg.roofPrism.gap = data::kRoofPrism.gap;
  cfg.roofPrism.glass = data::kRoofPrism.glass;
  cfg.roofPrism.mirror = data::kRoofPrism.mirror;
  // Match binocular_scene.write(). The optional phase stack is opt-in.

  cfg.porroPrism.a = data::kPorroPrism.a;
  cfg.porroPrism.refA = data::kPorroPrism.a;
  cfg.porroPrism.z0 = data::kPorroPrism.z0;
  cfg.porroPrism.gap = data::kPorroPrism.gap;
  cfg.porroPrism.groove = data::kPorroPrism.groove;
  cfg.porroPrism.glass = data::kPorroPrism.glass;
  cfg.porroPrism.refGlassIndex550 = data::kPorroPrism.refGlassIndex550;
  cfg.porroPrism.glassIndex550 = data::kPorroPrism.glassIndex550;

  cfg.abbeKoenigPrism.a = data::kAbbeKoenigPrism.a;
  cfg.abbeKoenigPrism.z0 = data::kAbbeKoenigPrism.z0;
  cfg.abbeKoenigPrism.shiftZ = data::kAbbeKoenigPrism.shiftZ;
  cfg.abbeKoenigPrism.glass = data::kAbbeKoenigPrism.glass;
  // Optional phase stack is opt-in, matching roof.

  cfg.housing.tightScale = data::kHousing.tightScale;
  cfg.housing.rimScale = data::kHousing.rimScale;
  cfg.housing.ringSegments = data::kHousing.ringSegments;
  cfg.housing.apertureRingZ = data::kHousing.apertureRingZ;
  cfg.housing.roofWideFactor = data::kHousing.roofWideFactor;
  cfg.housing.roofTubeZ0 = data::kHousing.roofTubeZ0;
  cfg.housing.roofFrontRingMargin = data::kHousing.roofFrontRingMargin;
  cfg.housing.roofMountZMargin = data::kHousing.roofMountZMargin;
  cfg.housing.roofMountHalfScale = data::kHousing.roofMountHalfScale;
  cfg.housing.roofMountOuterScale = data::kHousing.roofMountOuterScale;
  cfg.housing.porroWideFactor = data::kHousing.porroWideFactor;
  cfg.housing.porroInnerRadius = data::kHousing.porroInnerRadius;
  cfg.housing.porroShelfHoleScale = data::kHousing.porroShelfHoleScale;

  cfg.blackReflectance = data::kHousing.blackReflectance;
  for (int i = 0; i < data::kMaterialCount; ++i) {
    const auto& src = data::kMaterials[i];
    MaterialRecord m;
    m.name = src.name;
    m.isMetal = src.isMetal;
    for (int b = 0; b < kNumBands; ++b) {
      m.n[b] = src.n[b];
      m.k[b] = src.k[b];
    }
    cfg.materials.push_back(std::move(m));
  }
  return cfg;
}

std::vector<std::string> allowedLensGlasses(const AssemblyConfig& cfg) {
  std::vector<std::string> glasses;
  std::unordered_set<std::string> seen;
  for (const auto& m : cfg.materials) {
    if (!m.isMetal && m.name != "air" && seen.insert(m.name).second) {
      glasses.push_back(m.name);
    }
  }
  return glasses;
}

std::string formatPrescription(const AssemblyConfig& cfg) {
  const std::vector<std::string> glasses = allowedLensGlasses(cfg);
  if (glasses.empty()) {
    throw std::runtime_error("Material table contains no lens glasses");
  }

  std::ostringstream ss;
  ss.imbue(std::locale::classic());
  ss << "optics_prescription " << kPrescriptionVersion << '\n';
  ss << "design " << designName(cfg.design) << '\n';
  ss << "glasses";
  for (const auto& g : glasses) {
    ss << ' ' << g;
  }
  ss << '\n';

  const std::array<LensGroup, 3> groups = {
      LensGroup::Objective,
      LensGroup::Flattener,
      LensGroup::Eyepiece,
  };
  for (LensGroup g : groups) {
    ss << "semi_aperture " << lensGroupName(g) << ' ' << formatRoundTrip(groupHalf(cfg, g)) << '\n';
  }
  for (LensGroup g : groups) {
    const auto& rows = groupRows(cfg, g);
    for (size_t i = 0; i < rows.size(); ++i) {
      ss << "surface " << lensGroupName(g) << ' ' << i
         << ' ' << formatRoundTrip(rows[i].z)
         << ' ' << formatRoundTrip(rows[i].radius)
         << ' ' << rows[i].glass << '\n';
    }
  }
  return ss.str();
}

AssemblyConfig parsePrescriptionText(const std::string& text, Design expectedDesign) {
  const AssemblyConfig defaults = makeDefaultConfig(expectedDesign);
  AssemblyConfig cfg = defaults;

  const std::vector<std::string> allowedVec = allowedLensGlasses(defaults);
  const std::unordered_set<std::string> allowedSet(allowedVec.begin(), allowedVec.end());

  const std::array<LensGroup, 3> groups = {
      LensGroup::Objective,
      LensGroup::Flattener,
      LensGroup::Eyepiece,
  };

  bool hasHeader = false;
  bool hasDesign = false;
  bool hasGlasses = false;
  std::array<bool, 3> hasSemi = {false, false, false};
  std::array<size_t, 3> seenSurfaceCount = {0, 0, 0};
  size_t currentGroupIdx = 0;
  bool startedSurfaces = false;

  std::istringstream input(text);
  std::string rawLine;
  size_t lineNo = 0;

  auto failAt = [&](const std::string& msg) -> void {
    std::ostringstream err;
    err << "Invalid prescription at line " << lineNo << ": " << msg;
    throw std::runtime_error(err.str());
  };

  while (std::getline(input, rawLine)) {
    ++lineNo;
    const std::string line = trimLine(rawLine);
    if (line.empty() || line[0] == '#') {
      continue;
    }
    const std::vector<std::string> toks = splitWhitespaceStrict(line);
    const std::string& cmd = toks[0];

    if (!hasHeader) {
      if (cmd != "optics_prescription" || toks.size() != 2) {
        failAt("expected header 'optics_prescription " + std::to_string(kPrescriptionVersion) + "'");
      }
      if (toks[1] != std::to_string(kPrescriptionVersion)) {
        failAt("unsupported prescription version '" + toks[1] + "' (expected '" +
               std::to_string(kPrescriptionVersion) + "')");
      }
      hasHeader = true;
      continue;
    }

    if (cmd == "optics_prescription") {
      failAt("duplicate optics_prescription header");
    } else if (cmd == "design") {
      if (startedSurfaces) {
        failAt("'design' must appear before 'surface' entries");
      }
      if (hasDesign) {
        failAt("duplicate 'design' directive");
      }
      if (toks.size() != 2) {
        failAt("expected 'design <roof|porro|abbe_koenig>'");
      }
      Design parsedDesign = Design::Roof;
      if (!parseDesign(toks[1], parsedDesign)) {
        failAt("unknown design '" + toks[1] + "' (expected 'roof', 'porro', or 'abbe_koenig')");
      }
      if (parsedDesign != expectedDesign) {
        failAt(std::string("prescription design '") + designName(parsedDesign) +
               "' does not match --design '" + designName(expectedDesign) + "'");
      }
      hasDesign = true;
    } else if (cmd == "glasses") {
      if (startedSurfaces) {
        failAt("'glasses' must appear before 'surface' entries");
      }
      if (hasGlasses) {
        failAt("duplicate 'glasses' directive");
      }
      if (toks.size() < 2) {
        failAt("'glasses' must list at least one glass material");
      }
      std::unordered_set<std::string> listed;
      for (size_t i = 1; i < toks.size(); ++i) {
        const std::string& g = toks[i];
        if (!listed.insert(g).second) {
          failAt("duplicate glass '" + g + "' in 'glasses' directive");
        }
        if (!allowedSet.count(g)) {
          failAt("disallowed or unknown glass '" + g + "' in 'glasses' directive");
        }
      }
      if (listed.size() != allowedSet.size()) {
        failAt("'glasses' list does not match the C++ material table");
      }
      hasGlasses = true;
    } else if (cmd == "semi_aperture") {
      if (startedSurfaces) {
        failAt("'semi_aperture' must appear before 'surface' entries");
      }
      if (toks.size() != 3) {
        failAt("expected 'semi_aperture <objective|flattener|eyepiece> <value>'");
      }
      LensGroup g = LensGroup::Objective;
      if (!parseLensGroup(toks[1], g)) {
        failAt("unknown lens group '" + toks[1] + "' in 'semi_aperture'");
      }
      const size_t gi = static_cast<size_t>(g);
      if (hasSemi[gi]) {
        failAt("duplicate 'semi_aperture' for group '" + toks[1] + "'");
      }
      double half = 0.0;
      if (!parseDoubleStrict(toks[2], half) || !(half > 0.0)) {
        failAt("semi-aperture for '" + toks[1] + "' must be a finite positive number");
      }
      groupHalf(cfg, g) = half;
      hasSemi[gi] = true;
    } else if (cmd == "surface") {
      startedSurfaces = true;
      if (toks.size() != 6) {
        failAt("expected 'surface <group> <index> <z> <radius> <glass>'");
      }
      LensGroup g = LensGroup::Objective;
      if (!parseLensGroup(toks[1], g)) {
        failAt("unknown lens group '" + toks[1] + "' in 'surface'");
      }
      const size_t gi = static_cast<size_t>(g);
      while (currentGroupIdx < groups.size() &&
             seenSurfaceCount[currentGroupIdx] == groupRows(defaults, groups[currentGroupIdx]).size()) {
        ++currentGroupIdx;
      }
      if (currentGroupIdx >= groups.size()) {
        failAt("unexpected extra surface for group '" + toks[1] + "'");
      }
      if (gi != currentGroupIdx) {
        failAt(std::string("surface entries must be in fixed order; expected group '") +
               lensGroupName(groups[currentGroupIdx]) + "' index " +
               std::to_string(seenSurfaceCount[currentGroupIdx]) + ", got '" + toks[1] + "'");
      }
      size_t idx = 0;
      if (!parseIndexStrict(toks[2], idx)) {
        failAt("invalid surface index '" + toks[2] + "'");
      }
      const size_t expectedIdx = seenSurfaceCount[gi];
      const auto& defRows = groupRows(defaults, g);
      if (idx >= defRows.size()) {
        failAt("surface index " + std::to_string(idx) + " out of range for group '" + toks[1] +
               "' (expected " + std::to_string(defRows.size()) + " surfaces)");
      }
      if (idx != expectedIdx) {
        failAt("surface entries must be in fixed order; expected index " +
               std::to_string(expectedIdx) + " for group '" + toks[1] + "', got " +
               std::to_string(idx));
      }
      double z = 0.0;
      if (!parseDoubleStrict(toks[3], z)) {
        failAt("invalid non-finite axial vertex z '" + toks[3] + "'");
      }
      double radius = 0.0;
      if (!parseDoubleStrict(toks[4], radius) || radius == 0.0) {
        failAt("invalid radius '" + toks[4] + "' (must be finite and non-zero)");
      }
      const std::string& glass = toks[5];
      const std::string& defaultGlass = defRows[idx].glass;
      if (defaultGlass == "air") {
        if (glass != "air") {
          failAt(std::string("surface ") + toks[1] + " " + toks[2] +
                 " is a fixed air boundary and must keep glass 'air'");
        }
      } else {
        if (glass == "air") {
          failAt(std::string("surface ") + toks[1] + " " + toks[2] +
                 " is a lens glass surface and cannot use 'air'");
        }
        if (!allowedSet.count(glass)) {
          failAt("unknown or disallowed glass '" + glass + "' on surface " +
                 toks[1] + " " + toks[2]);
        }
      }
      groupRows(cfg, g)[idx] = {z, radius, glass};
      ++seenSurfaceCount[gi];
    } else {
      failAt("unknown directive '" + cmd + "'");
    }
  }

  if (!hasHeader) {
    throw std::runtime_error("Invalid prescription: missing 'optics_prescription " +
                             std::to_string(kPrescriptionVersion) + "' header");
  }
  if (!hasDesign) {
    throw std::runtime_error("Invalid prescription: missing 'design' directive");
  }
  if (!hasGlasses) {
    throw std::runtime_error("Invalid prescription: missing 'glasses' directive");
  }
  for (size_t gi = 0; gi < groups.size(); ++gi) {
    const std::string name = lensGroupName(groups[gi]);
    if (!hasSemi[gi]) {
      throw std::runtime_error("Invalid prescription: missing 'semi_aperture " + name + "'");
    }
    const size_t expectedCount = groupRows(defaults, groups[gi]).size();
    if (seenSurfaceCount[gi] != expectedCount) {
      throw std::runtime_error("Invalid prescription: incomplete group '" + name + "' (got " +
                               std::to_string(seenSurfaceCount[gi]) + " surfaces, expected " +
                               std::to_string(expectedCount) + ")");
    }
  }

  // Validate axial ordering, edge clearance, and semi-aperture < |radius| for every group.
  for (LensGroup g : groups) {
    std::vector<double> edges;
    validateLensGroup(lensGroupName(g), groupRows(cfg, g), groupHalf(cfg, g), edges);
  }
  return cfg;
}

AssemblyConfig loadPrescriptionFile(const std::string& path, Design expectedDesign) {
  if (path.empty()) {
    throw std::runtime_error("Prescription file path must not be empty");
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Cannot open prescription file for reading: " + path);
  }
  std::ostringstream buffer;
  buffer << in.rdbuf();
  if (!in.eof() && in.fail()) {
    throw std::runtime_error("Failed reading prescription file: " + path);
  }
  return parsePrescriptionText(buffer.str(), expectedDesign);
}

Assembly buildAssembly(const AssemblyConfig& cfg) {
  if (cfg.turn.x == 0.0 || cfg.turn.y == 0.0 || cfg.turn.z == 0.0 ||
      !std::isfinite(cfg.turn.x) || !std::isfinite(cfg.turn.y) || !std::isfinite(cfg.turn.z)) {
    throw std::runtime_error("Coordinate turn components must be finite and non-zero");
  }
  if (cfg.housing.ringSegments < 3) {
    throw std::runtime_error("housing.ringSegments must be at least 3");
  }

  std::unordered_set<std::string> indexNames;
  std::unordered_set<std::string> metalNames;
  for (const auto& m : cfg.materials) {
    if (m.isMetal) {
      metalNames.insert(m.name);
    } else {
      indexNames.insert(m.name);
    }
  }
  if (!indexNames.count("air")) {
    throw std::runtime_error("Material table must include dielectric 'air'");
  }
  validateLayers(cfg.ar, indexNames, "AR coating");
  if (cfg.design == Design::Roof) {
    if (!indexNames.count(cfg.roofPrism.glass)) {
      throw std::runtime_error("Unknown roof prism glass '" + cfg.roofPrism.glass + "'");
    }
    if (!metalNames.count(cfg.roofPrism.mirror) && !indexNames.count(cfg.roofPrism.mirror)) {
      throw std::runtime_error("Unknown roof prism mirror material '" + cfg.roofPrism.mirror + "'");
    }
    validateLayers(cfg.roofPrism.phase, indexNames, "Roof phase coating");
    if (!(cfg.roofPrism.a > 0.0)) {
      throw std::runtime_error("Roof prism dimension 'a' must be positive");
    }
  } else if (cfg.design == Design::Porro) {
    if (!indexNames.count(cfg.porroPrism.glass)) {
      throw std::runtime_error("Unknown Porro prism glass '" + cfg.porroPrism.glass + "'");
    }
    if (!(cfg.porroPrism.a > 0.0) || !(cfg.porroPrism.refGlassIndex550 > 0.0) ||
        !(cfg.porroPrism.glassIndex550 > 0.0)) {
      throw std::runtime_error("Invalid Porro prism dimensions or reference indices");
    }
  } else {
    if (!indexNames.count(cfg.abbeKoenigPrism.glass)) {
      throw std::runtime_error("Unknown Abbe-Koenig prism glass '" + cfg.abbeKoenigPrism.glass + "'");
    }
    validateLayers(cfg.abbeKoenigPrism.phase, indexNames, "Abbe-Koenig phase coating");
    if (!(cfg.abbeKoenigPrism.a > 0.0) || !std::isfinite(cfg.abbeKoenigPrism.z0) ||
        !std::isfinite(cfg.abbeKoenigPrism.shiftZ)) {
      throw std::runtime_error("Invalid Abbe-Koenig prism dimensions or shift");
    }
  }

  for (const auto& row : cfg.objective) {
    if (!indexNames.count(row.glass)) {
      throw std::runtime_error("Unknown objective glass '" + row.glass + "'");
    }
  }
  for (const auto& row : cfg.flattener) {
    if (!indexNames.count(row.glass)) {
      throw std::runtime_error("Unknown flattener glass '" + row.glass + "'");
    }
  }
  for (const auto& row : cfg.eyepiece) {
    if (!indexNames.count(row.glass)) {
      throw std::runtime_error("Unknown eyepiece glass '" + row.glass + "'");
    }
  }

  // Compute prescription edge positions unconditionally so disabling a group
  // never alters or refocuses any other group.
  std::vector<double> frontEdges;
  std::vector<double> beforeEdges;
  std::vector<double> backEdges;
  validateLensGroup("objective", cfg.objective, cfg.halfObjective, frontEdges);
  if (!cfg.flattener.empty()) {
    validateLensGroup("flattener", cfg.flattener, cfg.halfFlattener, beforeEdges);
  }
  validateLensGroup("eyepiece", cfg.eyepiece, cfg.halfEyepiece, backEdges);

  const Vec3 barrelShift =
      cfg.design == Design::Porro
          ? computePorroShift(cfg)
          : (cfg.design == Design::AbbeKoenig
                 ? Vec3{0.0, 0.0, cfg.abbeKoenigPrism.shiftZ}
                 : Vec3{0.0, 0.0, 0.0});

  Assembly out;
  out.design = cfg.design;
  out.turn = cfg.turn;
  out.barrelShift = barrelShift;
  out.eye = hadamard(barrelShift + Vec3{0.0, 0.0, cfg.eyeZ}, cfg.turn);
  out.materials = cfg.materials;
  out.diffuses.push_back({cfg.blackName, cfg.blackReflectance});

  Builder b{cfg, out};

  // Objective
  if (cfg.enabled.isEnabled(Component::Objective)) {
    b.shift = {0.0, 0.0, 0.0};
    b.addLensGroup(Component::Objective, cfg.objective, frontEdges, cfg.halfObjective, "objective");
  }

  // Flattener & Eyepiece (in Porro barrel shift frame)
  b.shift = barrelShift;
  if (cfg.enabled.isEnabled(Component::Flattener) && !cfg.flattener.empty()) {
    b.addLensGroup(Component::Flattener, cfg.flattener, beforeEdges, cfg.halfFlattener, "flattener");
  }
  if (cfg.enabled.isEnabled(Component::Eyepiece)) {
    b.addLensGroup(Component::Eyepiece, cfg.eyepiece, backEdges, cfg.halfEyepiece, "eyepiece");
  }

  // Prism pair (in objective frame)
  b.shift = {0.0, 0.0, 0.0};
  if (cfg.enabled.isEnabled(Component::Prism)) {
    if (cfg.design == Design::Roof) {
      b.addRoofPrisms();
    } else if (cfg.design == Design::Porro) {
      b.addPorroPrisms();
    } else {
      b.addAbbeKoenigPrism();
    }
  }

  // Housing, stops, and dedicated mounts
  if (cfg.enabled.isEnabled(Component::Housing)) {
    const double ho = cfg.halfObjective;
    const double tight = cfg.housing.tightScale;

    if (cfg.design == Design::Roof || cfg.design == Design::AbbeKoenig) {
      const bool ak = cfg.design == Design::AbbeKoenig;
      const double a = ak ? cfg.abbeKoenigPrism.a : cfg.roofPrism.a;
      const double wide = (ak ? 4.0 : cfg.housing.roofWideFactor) * a;
      const double zBack = backEdges.back() + barrelShift.z;

      if (cfg.enabled.isEnabled(Component::Objective) && !frontEdges.empty()) {
        b.addRing(Component::Housing, Component::Objective, "housing_objective_rings",
                  cfg.blackName, frontEdges.front(), ho * tight, wide);
        b.addRing(Component::Housing, Component::Objective, "housing_objective_rings",
                  cfg.blackName, frontEdges.back(), ho * tight, wide);
      }

      // Independent entrance aperture stop
      b.addRing(Component::Housing, std::nullopt, "housing_aperture_stop",
                cfg.blackName, cfg.housing.apertureRingZ, cfg.aperture, wide);

      b.shift = barrelShift;
      b.addEyepieceHousingRings(beforeEdges, backEdges, wide, wide);
      b.shift = {0.0, 0.0, 0.0};

      b.addTube(Component::Housing, std::nullopt, "housing_barrel",
                cfg.blackName, cfg.housing.roofTubeZ0, zBack, wide);
      b.addRing(Component::Housing, std::nullopt, "housing_barrel",
                cfg.blackName, cfg.housing.roofTubeZ0, ho + cfg.housing.roofFrontRingMargin, wide);

      if (cfg.enabled.isEnabled(Component::Prism)) {
        const double z0 = ak ? cfg.abbeKoenigPrism.z0 : cfg.roofPrism.z0;
        const double zEnd = ak ? abbeKoenigPrismEnd(cfg.abbeKoenigPrism) : roofPrismEnd(cfg.roofPrism);
        const std::array<std::pair<double, double>, 4> square = {{
            {-a, -a}, {a, -a}, {a, a}, {-a, a},
        }};
        const double s = cfg.housing.roofMountHalfScale;
        const double w = wide * cfg.housing.roofMountOuterScale / a;
        const std::array<double, 2> mountZs = {
            z0 - cfg.housing.roofMountZMargin,
            zEnd + cfg.housing.roofMountZMargin,
        };
        for (double z : mountZs) {
          for (size_t i = 0; i < 4; ++i) {
            const auto& p0 = square[i];
            const auto& p1 = square[(i + 1) % 4];
            b.addPolygon(Component::Housing, Component::Prism, "housing_prism_mount",
                         cfg.blackName,
                         {
                             {p0.first * s, p0.second * s, z},
                             {p1.first * s, p1.second * s, z},
                             {p1.first * w, p1.second * w, z},
                             {p0.first * w, p0.second * w, z},
                         });
          }
        }
      }
    } else {
      const double a = cfg.porroPrism.a;
      const double wide = cfg.housing.porroWideFactor * a;
      const double inner = cfg.housing.porroInnerRadius;
      const double zShelf = cfg.porroPrism.z0 - cfg.porroPrism.gap * 0.5;
      const double zBack = backEdges.back() + barrelShift.z;

      b.shift = {0.0, 0.0, 0.0};
      if (cfg.enabled.isEnabled(Component::Objective) && !frontEdges.empty()) {
        b.addRing(Component::Housing, Component::Objective, "housing_objective_rings",
                  cfg.blackName, frontEdges.front(), ho * tight, wide);
        b.addRing(Component::Housing, Component::Objective, "housing_objective_rings",
                  cfg.blackName, frontEdges.back(), ho * tight, inner);
      }

      // Independent entrance aperture stop
      b.addRing(Component::Housing, std::nullopt, "housing_aperture_stop",
                cfg.blackName, cfg.housing.apertureRingZ, cfg.aperture, wide);
      b.addTube(Component::Housing, std::nullopt, "housing_barrel",
                cfg.blackName, cfg.housing.apertureRingZ, zShelf, inner);

      // Dedicated Porro shelf plate with three square prism apertures
      if (cfg.enabled.isEnabled(Component::Prism)) {
        const double h = cfg.housing.porroShelfHoleScale * a;
        const std::array<double, 6> cuts = {
            a - wide, -h, h, 2.0 * a - h, 2.0 * a + h, a + wide,
        };
        auto isHole = [](int i, int j) {
          return (i == 1 && j == 1) || (i == 3 && j == 1) || (i == 3 && j == 3);
        };
        for (int i = 0; i < 5; ++i) {
          for (int j = 0; j < 5; ++j) {
            if (!isHole(i, j)) {
              const double x0 = cuts[i];
              const double x1 = cuts[i + 1];
              const double y0 = cuts[j];
              const double y1 = cuts[j + 1];
              b.addPolygon(Component::Housing, Component::Prism, "housing_prism_mount",
                           cfg.blackName,
                           {{x0, y0, zShelf}, {x1, y0, zShelf}, {x1, y1, zShelf}, {x0, y1, zShelf}});
            }
          }
        }
      }

      b.shift = {2.0 * a, 2.0 * a, 0.0};
      b.addTube(Component::Housing, std::nullopt, "housing_barrel",
                cfg.blackName, zShelf, zBack, inner);

      b.shift = barrelShift;
      b.addEyepieceHousingRings(beforeEdges, backEdges, inner, wide);

      b.shift = {a, a, 0.0};
      b.addTube(Component::Housing, std::nullopt, "housing_barrel",
                cfg.blackName, cfg.housing.apertureRingZ, zBack, 4.0 * a);
      b.shift = {0.0, 0.0, 0.0};
    }
  }

  return out;
}

std::string Assembly::formatOptics() const {
  std::ostringstream ss;
  for (const auto& m : materials) {
    if (m.isMetal) {
      ss << "metal " << m.name;
      for (double v : m.n) ss << ' ' << formatNum(v);
      for (double v : m.k) ss << ' ' << formatNum(v);
      ss << '\n';
    } else {
      ss << "index " << m.name;
      for (double v : m.n) ss << ' ' << formatNum(v);
      ss << '\n';
    }
  }
  for (const auto& d : diffuses) {
    ss << "diffuse " << d.name << ' ' << formatNum(d.reflectance) << '\n';
  }
  for (const auto& s : surfaces) {
    ss << "surface " << s.name << ' ' << s.front << ' ' << s.back;
    for (const auto& l : s.layers) {
      ss << ' ' << l.material << ' ' << formatNum(l.thicknessNm);
    }
    ss << '\n';
  }
  for (const auto& c : caps) {
    ss << "cap " << c.surface
       << ' ' << formatNum(c.center.x)
       << ' ' << formatNum(c.center.y)
       << ' ' << formatNum(c.center.z)
       << ' ' << formatNum(c.radius)
       << ' ' << formatNum(c.axis.x)
       << ' ' << formatNum(c.axis.y)
       << ' ' << formatNum(c.axis.z)
       << ' ' << formatNum(c.half) << '\n';
  }
  for (const auto& t : tris) {
    ss << "tri " << t.surface
       << ' ' << formatNum(t.v0.x) << ' ' << formatNum(t.v0.y) << ' ' << formatNum(t.v0.z)
       << ' ' << formatNum(t.v1.x) << ' ' << formatNum(t.v1.y) << ' ' << formatNum(t.v1.z)
       << ' ' << formatNum(t.v2.x) << ' ' << formatNum(t.v2.y) << ' ' << formatNum(t.v2.z)
       << '\n';
  }
  return ss.str();
}

std::string Assembly::formatObj(const ObjOptions& options) const {
  if (options.capRings < 1 || options.capSectors < 3) {
    throw std::runtime_error("OBJ cap tessellation requires capRings >= 1 and capSectors >= 3");
  }

  std::ostringstream ss;
  ss << "# Modular binocular preview mesh (Blender preview only; not used for optical tracing)\n";
  ss << "# Design: " << designName(design) << "\n";
  ss << "# Units: millimetres (mm)\n";
  ss << "# Frame: renderer frame (-x_barrel, y_barrel, -z_barrel); +z toward world, +y up, -z toward eye\n";
  ss << "# Eye position (mm): " << formatNum(eye.x) << ' ' << formatNum(eye.y) << ' ' << formatNum(eye.z) << "\n\n";

  // Preserve deterministic part order by first appearance.
  std::vector<std::string> partOrder;
  std::map<std::string, std::vector<const CapRecord*>> capsByPart;
  std::map<std::string, std::vector<const TriRecord*>> trisByPart;

  auto registerPart = [&](const std::string& name) {
    if (!capsByPart.count(name) && !trisByPart.count(name)) {
      partOrder.push_back(name);
    }
  };

  for (const auto& c : caps) {
    registerPart(c.partName);
    capsByPart[c.partName].push_back(&c);
  }
  for (const auto& t : tris) {
    registerPart(t.partName);
    trisByPart[t.partName].push_back(&t);
  }

  size_t vOffset = 1;
  size_t vnOffset = 1;

  auto emitV = [&](const Vec3& p) {
    ss << "v " << formatNum(p.x) << ' ' << formatNum(p.y) << ' ' << formatNum(p.z) << '\n';
  };
  auto emitVn = [&](const Vec3& n) {
    ss << "vn " << formatNum(n.x) << ' ' << formatNum(n.y) << ' ' << formatNum(n.z) << '\n';
  };

  for (const auto& part : partOrder) {
    ss << "o " << part << '\n';
    ss << "g " << part << '\n';

    auto capIt = capsByPart.find(part);
    if (capIt != capsByPart.end()) {
      for (const CapRecord* cap : capIt->second) {
        const int rings = options.capRings;
        const int sectors = options.capSectors;
        const double thetaMax = std::asin(std::clamp(cap->half / cap->radius, 0.0, 1.0));
        Vec3 u, v;
        buildOrthonormalBasis(cap->axis, u, v);

        const size_t poleIdx = vOffset;
        const size_t poleVn = vnOffset;
        emitV(cap->center + cap->axis * cap->radius);
        emitVn(cap->axis);
        ++vOffset;
        ++vnOffset;

        const size_t ringStart = vOffset;
        for (int ir = 1; ir <= rings; ++ir) {
          const double theta = thetaMax * static_cast<double>(ir) / static_cast<double>(rings);
          const double st = std::sin(theta);
          const double ct = std::cos(theta);
          for (int is = 0; is < sectors; ++is) {
            const double phi = 2.0 * kPi * static_cast<double>(is) / static_cast<double>(sectors);
            const Vec3 dir = (u * std::cos(phi) + v * std::sin(phi)) * st + cap->axis * ct;
            const Vec3 n = normalized(dir);
            emitV(cap->center + n * cap->radius);
            emitVn(n);
            ++vOffset;
            ++vnOffset;
          }
        }

        // Fan from pole to ring 1.
        for (int is = 0; is < sectors; ++is) {
          const int next = (is + 1) % sectors;
          const size_t a = ringStart + static_cast<size_t>(is);
          const size_t b = ringStart + static_cast<size_t>(next);
          ss << "f " << poleIdx << "//" << poleVn
             << ' ' << a << "//" << a
             << ' ' << b << "//" << b << '\n';
        }
        // Quads split into triangles between subsequent rings.
        for (int ir = 1; ir < rings; ++ir) {
          const size_t r0 = ringStart + static_cast<size_t>(ir - 1) * static_cast<size_t>(sectors);
          const size_t r1 = ringStart + static_cast<size_t>(ir) * static_cast<size_t>(sectors);
          for (int is = 0; is < sectors; ++is) {
            const int next = (is + 1) % sectors;
            const size_t a0 = r0 + static_cast<size_t>(is);
            const size_t a1 = r0 + static_cast<size_t>(next);
            const size_t b0 = r1 + static_cast<size_t>(is);
            const size_t b1 = r1 + static_cast<size_t>(next);
            ss << "f " << a0 << "//" << a0
               << ' ' << b0 << "//" << b0
               << ' ' << b1 << "//" << b1 << '\n';
            ss << "f " << a0 << "//" << a0
               << ' ' << b1 << "//" << b1
               << ' ' << a1 << "//" << a1 << '\n';
          }
        }
      }
    }

    auto triIt = trisByPart.find(part);
    if (triIt != trisByPart.end()) {
      for (const TriRecord* tri : triIt->second) {
        const Vec3 n = normalized(cross(tri->v1 - tri->v0, tri->v2 - tri->v0));
        const size_t i0 = vOffset;
        const size_t ni = vnOffset;
        emitV(tri->v0);
        emitV(tri->v1);
        emitV(tri->v2);
        emitVn(n);
        ss << "f " << i0 << "//" << ni
           << ' ' << (i0 + 1) << "//" << ni
           << ' ' << (i0 + 2) << "//" << ni << '\n';
        vOffset += 3;
        vnOffset += 1;
      }
    }
    ss << '\n';
  }

  return ss.str();
}

void Assembly::writeOptics(const std::string& path) const {
  writeFileStrict(path, formatOptics());
}

void Assembly::writeObj(const std::string& path, const ObjOptions& options) const {
  writeFileStrict(path, formatObj(options));
}

} // namespace optics
