#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace optics {

constexpr int kNumBands = 40;
constexpr int kComponentCount = 5;

enum class Design {
  Roof,
  Porro,
  AbbeKoenig,
};

enum class Component {
  Objective = 0,
  Prism = 1,
  Flattener = 2,
  Eyepiece = 3,
  Housing = 4,
};

const char* componentName(Component c);
const char* designName(Design d);
bool parseComponent(const std::string& text, Component& out);
bool parseDesign(const std::string& text, Design& out);

struct ComponentSet {
  std::array<bool, kComponentCount> flags{true, true, true, true, true};

  static ComponentSet all() { return ComponentSet{}; }
  static ComponentSet none() {
    ComponentSet s;
    s.flags.fill(false);
    return s;
  }

  bool isEnabled(Component c) const {
    return flags[static_cast<size_t>(c)];
  }
  void setEnabled(Component c, bool enabled) {
    flags[static_cast<size_t>(c)] = enabled;
  }
};

struct Vec3 {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline Vec3 operator-(const Vec3& a, const Vec3& b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline Vec3 operator-(const Vec3& a) {
  return {-a.x, -a.y, -a.z};
}
inline Vec3 operator*(const Vec3& a, double s) {
  return {a.x * s, a.y * s, a.z * s};
}
inline Vec3 operator*(double s, const Vec3& a) {
  return a * s;
}
inline Vec3 hadamard(const Vec3& a, const Vec3& b) {
  return {a.x * b.x, a.y * b.y, a.z * b.z};
}
inline double dot(const Vec3& a, const Vec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}
double norm(const Vec3& v);
Vec3 normalized(const Vec3& v);

struct Layer {
  std::string material;
  double thicknessNm = 0.0;
};

struct LensRow {
  double z = 0.0;
  double radius = 0.0;
  std::string glass;
};

struct MaterialRecord {
  std::string name;
  bool isMetal = false;
  std::array<double, kNumBands> n{};
  std::array<double, kNumBands> k{};
};

struct DiffuseRecord {
  std::string name;
  double reflectance = 0.0;
};

struct SurfaceRecord {
  std::string name;
  std::string front;
  std::string back;
  std::vector<Layer> layers;
};

struct CapRecord {
  Component owner = Component::Objective;
  std::string partName;
  std::string surface;
  Vec3 center;
  double radius = 0.0;
  Vec3 axis;
  double half = 0.0;
  double vertex = 0.0;
  double signedRadius = 0.0;
  Vec3 shift;
};

struct TriRecord {
  Component owner = Component::Housing;
  std::optional<Component> mountFor;
  std::string partName;
  std::string surface;
  Vec3 v0;
  Vec3 v1;
  Vec3 v2;
};

struct RoofPrismConfig {
  double a = 11.5;
  double z0 = 30.0;
  double gap = 0.05;
  std::string glass = "bak4";
  std::string mirror = "silver";
  std::vector<Layer> phase;
};

struct PorroPrismConfig {
  double a = 0.0;
  double refA = 0.0;
  double z0 = 34.0;
  double gap = 2.0;
  double groove = 3.0;
  std::string glass = "bak4";
  double refGlassIndex550 = 1.0;
  double glassIndex550 = 1.0;
};

struct AbbeKoenigPrismConfig {
  double a = 10.5;
  double z0 = 50.0;
  double shiftZ = 0.0;
  std::string glass = "bak4";
  std::vector<Layer> phase;
};

struct HousingConfig {
  double tightScale = 0.996;
  double rimScale = 0.998;
  int ringSegments = 96;
  double apertureRingZ = -0.5;
  double roofWideFactor = 2.8;
  double roofTubeZ0 = -12.0;
  double roofFrontRingMargin = 2.0;
  double roofMountZMargin = 0.01;
  double roofMountHalfScale = 0.995;
  double roofMountOuterScale = 1.45;
  double porroWideFactor = 6.0;
  double porroInnerRadius = 13.15;
  double porroShelfHoleScale = 0.995;
};

struct ObjOptions {
  int capRings = 12;
  int capSectors = 48;
};

struct AssemblyConfig {
  Design design = Design::Roof;
  ComponentSet enabled = ComponentSet::all();
  Vec3 turn{-1.0, 1.0, -1.0};

  double aperture = 12.5;
  double halfObjective = 13.0;
  double fold = 0.0;

  std::vector<LensRow> objective;
  std::vector<LensRow> flattener;
  double halfFlattener = 0.0;
  std::vector<LensRow> eyepiece;
  double halfEyepiece = 0.0;
  double stopZ = 0.0;
  double stopR = 0.0;
  double eyeZ = 0.0;

  std::vector<Layer> ar;
  RoofPrismConfig roofPrism;
  PorroPrismConfig porroPrism;
  AbbeKoenigPrismConfig abbeKoenigPrism;
  HousingConfig housing;

  std::vector<MaterialRecord> materials;
  std::string blackName = "black";
  double blackReflectance = 0.03;
};

struct Assembly {
  Design design = Design::Roof;
  Vec3 turn{-1.0, 1.0, -1.0};
  Vec3 eye;
  Vec3 barrelShift;

  std::vector<MaterialRecord> materials;
  std::vector<DiffuseRecord> diffuses;
  std::vector<SurfaceRecord> surfaces;
  std::vector<CapRecord> caps;
  std::vector<TriRecord> tris;

  std::string formatOptics() const;
  std::string formatObj(const ObjOptions& options = {}) const;
  void writeOptics(const std::string& path) const;
  void writeObj(const std::string& path, const ObjOptions& options = {}) const;
};

AssemblyConfig makeDefaultConfig(Design design);
std::vector<std::string> allowedLensGlasses(const AssemblyConfig& config);
std::string formatPrescription(const AssemblyConfig& config);
AssemblyConfig parsePrescriptionText(const std::string& text, Design expectedDesign);
AssemblyConfig loadPrescriptionFile(const std::string& path, Design expectedDesign);
Assembly buildAssembly(const AssemblyConfig& config);

} // namespace optics
