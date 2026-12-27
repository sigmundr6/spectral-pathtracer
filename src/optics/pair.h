#pragma once

#include "optics/assembly.h"
#include "optics/rays.h"

#include <string>
#include <vector>

namespace optics {

// Mechanical geometry in src/optics/pair_housing.cpp.
// Called on the unscaled single-barrel Assembly when housing is enabled in pair
// mode, BEFORE uniform scaling, Porro roll, mirroring, or placement. Replaces
// oversized housing only while preserving optical stops.
void fitPairHousing(Assembly& local, const AssemblyConfig& cfg);
void addPairBridge(Assembly& pair, const AssemblyConfig& cfg, double scale, double ipd);

struct InternalErrors {           // all zero = perfect barrel
  double prismClockArcmin = 0.0;  // about +Z, right-handed
  double prismYawArcmin = 0.0;    // same signs as R(yaw,pitch)=Rx(pitch)*Ry(yaw)
  double prismPitchArcmin = 0.0;
  double objectiveXmm = 0.0;      // final millimetres (after --large-porro scaling)
  double objectiveYmm = 0.0;
  bool any() const {
    return prismClockArcmin != 0.0 || prismYawArcmin != 0.0 ||
           prismPitchArcmin != 0.0 || objectiveXmm != 0.0 || objectiveYmm != 0.0;
  }
};

struct ImageLeanPair {
  double rightArcmin = 0.0;
  double leftArcmin = 0.0;
};

struct ImageLeanReport {
  bool requested = false;
  bool available = false;
  ImageLeanPair initial;
  ImageLeanPair final;
};

struct PairModel {
  double scale = 1.0;
  double hingeRadiusMm = 42.0;
  double hingeClockDeg = 23.0;
  double fixedRollDeg = 0.0;
  double porroPrismA = 0.0; // 0 = prescription default
};

PairModel pairModel(Design design, bool large, bool reverse);

struct PairConfig {
  // Interpupillary distance in mm (exit pupil spacing along world X). Range [60, 75].
  double ipdMm = 64.0;
  // Uniformly scale paired geometry by 1.6 for 8x40 (40 mm objective clear diameter).
  bool large = false;
  // Reverse Porro layout (objectives between the eyepieces). Porro only.
  bool reverse = false;
  // Mechanical angular error of the left barrel relative to the right, pivoted around
  // the left exit pupil (+IPD/2, 0, eyeZ). Right-handed renderer frame (+X left,
  // +Y up, +Z toward world, -Z toward eye):
  //   R(yaw, pitch) = Rx(pitch) * Ry(yaw)
  //   +yaw rotates objective (+Z) toward +X (left) and exit ray (-Z) toward -X.
  //   +pitch rotates objective (+Z) toward -Y (down) and exit ray (-Z) toward +Y.
  // Valid input range: finite [-10, +10] arcmin.
  double yawArcmin = 0.0;
  double pitchArcmin = 0.0;
  // When true, solve for corrective mechanical left yaw/pitch adjustments via
  // iterative finite-difference 2x2 Newton iterations to bring residual < 0.01 arcmin.
  bool collimate = false;
  // Opt-in rigid hinge kinematics centered at world (x=0, y=0) along Z with
  // pivot-to-eye radius from pairModel and theta = acos(ipd / (2 * radius)).
  bool hinge = false;
  // Mechanical angular error of the right barrel in hinge mode, pivoted around
  // the right exit pupil at neutral pose before hinge roll. Finite [-10, +10] arcmin.
  double rightYawArcmin = 0.0;
  double rightPitchArcmin = 0.0;
  // Opt-in internal misalignments fixed to each barrel (second prism tilt/clock
  // and objective decenter in final mm).
  InternalErrors rightInternal;
  InternalErrors leftInternal;
  // Request image lean measurement even when all internal errors are zero.
  bool measureLean = false;
};

struct CollimationAngles {
  // Signed outgoing direction angles (left minus right) in arcminutes:
  //   hArcmin = (atan2(meanR.x, -meanR.z) - atan2(meanL.x, -meanL.z)) * (180*60/pi)
  //   vArcmin = (atan2(meanR.y, -meanR.z) - atan2(meanL.y, -meanL.z)) * (180*60/pi)
  double hArcmin = 0.0;
  double vArcmin = 0.0;
};

struct CollimationReport {
  bool available = false;
  bool solved = false;
  std::string reason;
  int rightValidCount = 0;
  int leftValidCount = 0;
  int expectedPerBarrel = 4;
  CollimationAngles initialResidual;
  CollimationAngles finalResidual;
  double inputYawArcmin = 0.0;
  double inputPitchArcmin = 0.0;
  double correctionYawArcmin = 0.0;
  double correctionPitchArcmin = 0.0;
  double appliedYawArcmin = 0.0;
  double appliedPitchArcmin = 0.0;
  int iterations = 0;
};

struct HingePoseSample {
  double ipdMm = 64.0;
  double rightErrArcmin = 0.0;
  double leftErrArcmin = 0.0;
  double pairErrArcmin = 0.0;
};

struct HingeReport {
  bool enabled = false;
  double radiusMm = 42.0;
  double angleDeg = 0.0;
  double clockDeg = 23.0;
  double rightInputYawArcmin = 0.0;
  double rightInputPitchArcmin = 0.0;
  double leftInputYawArcmin = 0.0;
  double leftInputPitchArcmin = 0.0;
  double rightCorrectionYawArcmin = 0.0;
  double rightCorrectionPitchArcmin = 0.0;
  double leftCorrectionYawArcmin = 0.0;
  double leftCorrectionPitchArcmin = 0.0;
  double rightAppliedYawArcmin = 0.0;
  double rightAppliedPitchArcmin = 0.0;
  double leftAppliedYawArcmin = 0.0;
  double leftAppliedPitchArcmin = 0.0;
  int rightIterations = 0;
  int leftIterations = 0;
  double beforeMaxRightArcmin = 0.0;
  double beforeMaxLeftArcmin = 0.0;
  double beforeMaxPairArcmin = 0.0;
  double afterMaxRightArcmin = 0.0;
  double afterMaxLeftArcmin = 0.0;
  double afterMaxPairArcmin = 0.0;
  std::vector<HingePoseSample> samples;
};

struct PairResult {
  Assembly assembly;
  double scale = 1.0;
  double ipdMm = 64.0;
  Vec3 rightEye;
  Vec3 leftEye;
  Vec3 rightObjectiveCenter;
  Vec3 leftObjectiveCenter;
  CollimationReport collimation;
  HingeReport hinge;
  InternalErrors rightInternal;
  InternalErrors leftInternal;
  ImageLeanReport lean;
  RayBundle rays;
};

constexpr double kPairMinIpdMm = 60.0;
constexpr double kPairMaxIpdMm = 75.0;
constexpr double kPairDefaultIpdMm = 64.0;
constexpr double kPairMaxTiltArcmin = 10.0;
constexpr double kPairMaxObjectiveOffsetMm = 0.15;
constexpr double kLargePorroScale = 1.6;
constexpr double kCollimationResidualTolArcmin = 0.01;
constexpr double kHingeRadiusMm = 42.0;
constexpr double kHingeClockDeg = 23.0;

void validatePairConfig(const AssemblyConfig& cfg, const PairConfig& pairCfg);

PairResult buildPairAssembly(const AssemblyConfig& cfg,
                             const PairConfig& pairCfg,
                             const RayTraceOptions& rayOpts = {});

std::string formatPairReport(const PairResult& result);

} // namespace optics
