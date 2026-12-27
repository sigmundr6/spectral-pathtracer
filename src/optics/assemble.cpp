#include "optics/assembly.h"
#include "optics/pair.h"
#include "optics/rays.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <locale>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

void printUsage(std::ostream& out) {
  out << "Usage:\n"
      << "  optics_assemble --design <roof|porro|abbe_koenig> --defaults\n"
      << "  optics_assemble --design <roof|porro|abbe_koenig> --out <file.optics> [--obj <file.obj>]\n"
      << "                  [--rays <file.rays>] [--prescription <file>]\n"
      << "                  [--without <comp[,comp...]> ...]\n"
      << "                  [--pair [--ipd <mm>] [--large | --large-porro] [--reverse]\n"
      << "                          [--hinge [--right-yaw-arcmin <arcmin>] [--right-pitch-arcmin <arcmin>]]\n"
      << "                          [--yaw-arcmin <arcmin>] [--pitch-arcmin <arcmin>]\n"
      << "                          [--left-prism-arcmin <clock,yaw,pitch>]\n"
      << "                          [--right-prism-arcmin <clock,yaw,pitch>]\n"
      << "                          [--left-objective-mm <x,y>] [--right-objective-mm <x,y>]\n"
      << "                          [--lean] [--collimate]]\n"
      << "\n"
      << "Options:\n"
      << "  --design <roof|porro|abbe_koenig> Binocular barrel design (required)\n"
      << "  --defaults                  Print the versioned default prescription to stdout\n"
      << "  --prescription <file>       Load and strictly validate a versioned prescription file\n"
      << "  --out <file.optics>         Output CS184_OPTICS file path (required unless --defaults)\n"
      << "  --obj <file.obj>            Optional grouped OBJ preview for Blender (mm, preview only)\n"
      << "  --rays <file.rays>          Optional versioned CPU ray-path sidecar (mm, 555 nm)\n"
      << "  --without <components>      Disable one or more components (repeatable or comma-separated):\n"
      << "                              objective, prism, flattener, eyepiece, housing\n"
      << "  --pair                      Build paired binocular assembly (left_ / right_ parts)\n"
      << "  --ipd <mm>                  Exit pupil spacing for --pair (default 64, range 60..75 mm)\n"
      << "  --large                     Scale paired assembly by 1.6x for 8x40 (any design, --pair only)\n"
      << "  --large-porro               Scale paired Porro by 1.6x for 8x40 (Porro + --pair only)\n"
      << "  --reverse                   Reverse Porro layout with objectives inside (Porro + --pair only)\n"
      << "  --hinge                     Enable rigid hinge kinematics (42 to 60 mm radius by model, --pair only)\n"
      << "  --right-yaw-arcmin <arcmin> Right barrel mechanical yaw error, finite [-10, 10] (--hinge only)\n"
      << "  --right-pitch-arcmin <arcmin> Right barrel mechanical pitch error, finite [-10, 10] (--hinge only)\n"
      << "  --yaw-arcmin <arcmin>       Left barrel mechanical yaw error, finite [-10, 10] arcmin\n"
      << "  --pitch-arcmin <arcmin>     Left barrel mechanical pitch error, finite [-10, 10] arcmin\n"
      << "  --left-prism-arcmin <c,y,p> Left second-prism clock,yaw,pitch error, each [-10, 10] arcmin\n"
      << "  --right-prism-arcmin <c,y,p> Right second-prism clock,yaw,pitch error, each [-10, 10] arcmin\n"
      << "  --left-objective-mm <x,y>   Left objective decenter (final mm), hypot(x,y) <= 0.15 mm\n"
      << "  --right-objective-mm <x,y>  Right objective decenter (final mm), hypot(x,y) <= 0.15 mm\n"
      << "  --lean                      Measure and report image lean in arcmin (--pair only)\n"
      << "  --collimate                 Solve left yaw/pitch (or both barrels in --hinge) to <0.01 arcmin\n"
      << "  -h, --help                  Show this help message and exit\n";
}

bool parseStrictDouble(const std::string& token, double& out) {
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
  out = v == 0.0 ? 0.0 : v;
  return true;
}

bool parseStrictDoubleTuple(const std::string& token, size_t expectedCount, std::vector<double>& out) {
  out.clear();
  if (token.empty()) {
    return false;
  }
  size_t pos = 0;
  while (true) {
    const size_t comma = token.find(',', pos);
    const std::string part =
        comma == std::string::npos ? token.substr(pos) : token.substr(pos, comma - pos);
    double v = 0.0;
    if (part.empty() || !parseStrictDouble(part, v)) {
      out.clear();
      return false;
    }
    out.push_back(v);
    if (comma == std::string::npos) {
      break;
    }
    pos = comma + 1;
  }
  if (out.size() != expectedCount) {
    out.clear();
    return false;
  }
  return true;
}

bool splitAndDisable(const std::string& spec,
                     optics::ComponentSet& enabled,
                     std::vector<std::string>& disabledNames,
                     std::string& error) {
  if (spec.empty()) {
    error = "--without requires at least one component name";
    return false;
  }
  size_t pos = 0;
  while (true) {
    const size_t comma = spec.find(',', pos);
    const std::string token =
        comma == std::string::npos ? spec.substr(pos) : spec.substr(pos, comma - pos);
    if (token.empty()) {
      error = "Empty component name in --without '" + spec + "'";
      return false;
    }
    optics::Component comp;
    if (!optics::parseComponent(token, comp)) {
      error = "Unknown component '" + token +
              "' (expected one of: objective, prism, flattener, eyepiece, housing)";
      return false;
    }
    if (enabled.isEnabled(comp)) {
      enabled.setEnabled(comp, false);
      disabledNames.push_back(optics::componentName(comp));
    }
    if (comma == std::string::npos) {
      break;
    }
    pos = comma + 1;
  }
  return true;
}

std::string formatCoord(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.12g", v == 0.0 ? 0.0 : v);
  return std::string(buf);
}

std::string canonicalPathKey(const std::string& raw) {
  std::error_code ec;
  std::filesystem::path p = std::filesystem::weakly_canonical(std::filesystem::path(raw), ec);
  if (ec) {
    ec.clear();
    p = std::filesystem::absolute(std::filesystem::path(raw), ec).lexically_normal();
  }
  std::string s = ec ? std::filesystem::path(raw).lexically_normal().string() : p.string();
#ifdef _WIN32
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char ch) {
    return static_cast<char>(std::tolower(ch));
  });
#endif
  return s;
}

bool checkPathCollisions(const std::vector<std::pair<std::string, std::string>>& labeledPaths,
                         std::string& error) {
  for (size_t i = 0; i < labeledPaths.size(); ++i) {
    const std::string keyI = canonicalPathKey(labeledPaths[i].second);
    for (size_t j = i + 1; j < labeledPaths.size(); ++j) {
      if (keyI == canonicalPathKey(labeledPaths[j].second)) {
        error = "path collision between " + labeledPaths[i].first + " and " +
                labeledPaths[j].first + " ('" + labeledPaths[i].second + "')";
        return false;
      }
    }
  }
  return true;
}

} // namespace

int main(int argc, char** argv) {
  try {
    bool hasDesign = false;
    bool hasDefaults = false;
    bool hasPrescription = false;
    bool hasOut = false;
    bool hasObj = false;
    bool hasRays = false;
    bool hasWithout = false;
    bool hasPair = false;
    bool hasIpd = false;
    bool hasLarge = false;
    bool hasLargePorro = false;
    bool hasReverse = false;
    bool hasHinge = false;
    bool hasRightYaw = false;
    bool hasRightPitch = false;
    bool hasYaw = false;
    bool hasPitch = false;
    bool hasLeftPrism = false;
    bool hasRightPrism = false;
    bool hasLeftObjective = false;
    bool hasRightObjective = false;
    bool hasLean = false;
    bool hasCollimate = false;
    optics::Design design = optics::Design::Roof;
    std::string prescriptionPath;
    std::string outPath;
    std::string objPath;
    std::string raysPath;
    optics::ComponentSet enabled = optics::ComponentSet::all();
    std::vector<std::string> disabledNames;
    optics::PairConfig pairCfg;

    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "-h" || arg == "--help") {
        printUsage(std::cout);
        return 0;
      } else if (arg == "--design") {
        if (hasDesign) {
          std::cerr << "Error: duplicate --design option\n";
          return 1;
        }
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --design\n";
          return 1;
        }
        const std::string val = argv[++i];
        if (!optics::parseDesign(val, design)) {
          std::cerr << "Error: unknown design '" << val << "' (expected 'roof', 'porro', or 'abbe_koenig')\n";
          return 1;
        }
        hasDesign = true;
      } else if (arg == "--defaults") {
        if (hasDefaults) {
          std::cerr << "Error: duplicate --defaults option\n";
          return 1;
        }
        hasDefaults = true;
      } else if (arg == "--prescription") {
        if (hasPrescription) {
          std::cerr << "Error: duplicate --prescription option\n";
          return 1;
        }
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --prescription\n";
          return 1;
        }
        prescriptionPath = argv[++i];
        if (prescriptionPath.empty()) {
          std::cerr << "Error: --prescription path must not be empty\n";
          return 1;
        }
        hasPrescription = true;
      } else if (arg == "--out") {
        if (hasOut) {
          std::cerr << "Error: duplicate --out option\n";
          return 1;
        }
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --out\n";
          return 1;
        }
        outPath = argv[++i];
        if (outPath.empty()) {
          std::cerr << "Error: --out path must not be empty\n";
          return 1;
        }
        hasOut = true;
      } else if (arg == "--obj") {
        if (hasObj) {
          std::cerr << "Error: duplicate --obj option\n";
          return 1;
        }
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --obj\n";
          return 1;
        }
        objPath = argv[++i];
        if (objPath.empty()) {
          std::cerr << "Error: --obj path must not be empty\n";
          return 1;
        }
        hasObj = true;
      } else if (arg == "--rays") {
        if (hasRays) {
          std::cerr << "Error: duplicate --rays option\n";
          return 1;
        }
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --rays\n";
          return 1;
        }
        raysPath = argv[++i];
        if (raysPath.empty()) {
          std::cerr << "Error: --rays path must not be empty\n";
          return 1;
        }
        hasRays = true;
      } else if (arg == "--without") {
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --without\n";
          return 1;
        }
        std::string err;
        if (!splitAndDisable(argv[++i], enabled, disabledNames, err)) {
          std::cerr << "Error: " << err << "\n";
          return 1;
        }
        hasWithout = true;
      } else if (arg == "--pair") {
        if (hasPair) {
          std::cerr << "Error: duplicate --pair option\n";
          return 1;
        }
        hasPair = true;
      } else if (arg == "--ipd") {
        if (hasIpd) {
          std::cerr << "Error: duplicate --ipd option\n";
          return 1;
        }
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --ipd\n";
          return 1;
        }
        const std::string val = argv[++i];
        if (!parseStrictDouble(val, pairCfg.ipdMm)) {
          std::cerr << "Error: invalid numeric value for --ipd '" << val << "'\n";
          return 1;
        }
        hasIpd = true;
      } else if (arg == "--large") {
        if (hasLarge) {
          std::cerr << "Error: duplicate --large option\n";
          return 1;
        }
        pairCfg.large = true;
        hasLarge = true;
      } else if (arg == "--large-porro") {
        if (hasLargePorro) {
          std::cerr << "Error: duplicate --large-porro option\n";
          return 1;
        }
        pairCfg.large = true;
        hasLargePorro = true;
      } else if (arg == "--reverse") {
        if (hasReverse) {
          std::cerr << "Error: duplicate --reverse option\n";
          return 1;
        }
        pairCfg.reverse = true;
        hasReverse = true;
      } else if (arg == "--hinge") {
        if (hasHinge) {
          std::cerr << "Error: duplicate --hinge option\n";
          return 1;
        }
        pairCfg.hinge = true;
        hasHinge = true;
      } else if (arg == "--right-yaw-arcmin") {
        if (hasRightYaw) {
          std::cerr << "Error: duplicate --right-yaw-arcmin option\n";
          return 1;
        }
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --right-yaw-arcmin\n";
          return 1;
        }
        const std::string val = argv[++i];
        if (!parseStrictDouble(val, pairCfg.rightYawArcmin)) {
          std::cerr << "Error: invalid numeric value for --right-yaw-arcmin '" << val << "'\n";
          return 1;
        }
        hasRightYaw = true;
      } else if (arg == "--right-pitch-arcmin") {
        if (hasRightPitch) {
          std::cerr << "Error: duplicate --right-pitch-arcmin option\n";
          return 1;
        }
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --right-pitch-arcmin\n";
          return 1;
        }
        const std::string val = argv[++i];
        if (!parseStrictDouble(val, pairCfg.rightPitchArcmin)) {
          std::cerr << "Error: invalid numeric value for --right-pitch-arcmin '" << val << "'\n";
          return 1;
        }
        hasRightPitch = true;
      } else if (arg == "--yaw-arcmin") {
        if (hasYaw) {
          std::cerr << "Error: duplicate --yaw-arcmin option\n";
          return 1;
        }
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --yaw-arcmin\n";
          return 1;
        }
        const std::string val = argv[++i];
        if (!parseStrictDouble(val, pairCfg.yawArcmin)) {
          std::cerr << "Error: invalid numeric value for --yaw-arcmin '" << val << "'\n";
          return 1;
        }
        hasYaw = true;
      } else if (arg == "--pitch-arcmin") {
        if (hasPitch) {
          std::cerr << "Error: duplicate --pitch-arcmin option\n";
          return 1;
        }
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --pitch-arcmin\n";
          return 1;
        }
        const std::string val = argv[++i];
        if (!parseStrictDouble(val, pairCfg.pitchArcmin)) {
          std::cerr << "Error: invalid numeric value for --pitch-arcmin '" << val << "'\n";
          return 1;
        }
        hasPitch = true;
      } else if (arg == "--left-prism-arcmin") {
        if (hasLeftPrism) {
          std::cerr << "Error: duplicate --left-prism-arcmin option\n";
          return 1;
        }
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --left-prism-arcmin\n";
          return 1;
        }
        const std::string val = argv[++i];
        std::vector<double> vals;
        if (!parseStrictDoubleTuple(val, 3, vals)) {
          std::cerr << "Error: invalid value for --left-prism-arcmin '" << val
                    << "' (expected clock,yaw,pitch)\n";
          return 1;
        }
        pairCfg.leftInternal.prismClockArcmin = vals[0];
        pairCfg.leftInternal.prismYawArcmin = vals[1];
        pairCfg.leftInternal.prismPitchArcmin = vals[2];
        hasLeftPrism = true;
      } else if (arg == "--right-prism-arcmin") {
        if (hasRightPrism) {
          std::cerr << "Error: duplicate --right-prism-arcmin option\n";
          return 1;
        }
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --right-prism-arcmin\n";
          return 1;
        }
        const std::string val = argv[++i];
        std::vector<double> vals;
        if (!parseStrictDoubleTuple(val, 3, vals)) {
          std::cerr << "Error: invalid value for --right-prism-arcmin '" << val
                    << "' (expected clock,yaw,pitch)\n";
          return 1;
        }
        pairCfg.rightInternal.prismClockArcmin = vals[0];
        pairCfg.rightInternal.prismYawArcmin = vals[1];
        pairCfg.rightInternal.prismPitchArcmin = vals[2];
        hasRightPrism = true;
      } else if (arg == "--left-objective-mm") {
        if (hasLeftObjective) {
          std::cerr << "Error: duplicate --left-objective-mm option\n";
          return 1;
        }
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --left-objective-mm\n";
          return 1;
        }
        const std::string val = argv[++i];
        std::vector<double> vals;
        if (!parseStrictDoubleTuple(val, 2, vals)) {
          std::cerr << "Error: invalid value for --left-objective-mm '" << val
                    << "' (expected x,y)\n";
          return 1;
        }
        pairCfg.leftInternal.objectiveXmm = vals[0];
        pairCfg.leftInternal.objectiveYmm = vals[1];
        hasLeftObjective = true;
      } else if (arg == "--right-objective-mm") {
        if (hasRightObjective) {
          std::cerr << "Error: duplicate --right-objective-mm option\n";
          return 1;
        }
        if (i + 1 >= argc) {
          std::cerr << "Error: missing value for --right-objective-mm\n";
          return 1;
        }
        const std::string val = argv[++i];
        std::vector<double> vals;
        if (!parseStrictDoubleTuple(val, 2, vals)) {
          std::cerr << "Error: invalid value for --right-objective-mm '" << val
                    << "' (expected x,y)\n";
          return 1;
        }
        pairCfg.rightInternal.objectiveXmm = vals[0];
        pairCfg.rightInternal.objectiveYmm = vals[1];
        hasRightObjective = true;
      } else if (arg == "--lean") {
        if (hasLean) {
          std::cerr << "Error: duplicate --lean option\n";
          return 1;
        }
        pairCfg.measureLean = true;
        hasLean = true;
      } else if (arg == "--collimate") {
        if (hasCollimate) {
          std::cerr << "Error: duplicate --collimate option\n";
          return 1;
        }
        pairCfg.collimate = true;
        hasCollimate = true;
      } else {
        std::cerr << "Error: unknown option or unexpected argument '" << arg << "'\n";
        printUsage(std::cerr);
        return 1;
      }
    }

    const bool hasAnyPairSubOption =
        hasIpd || hasLarge || hasLargePorro || hasReverse || hasHinge || hasRightYaw || hasRightPitch ||
        hasYaw || hasPitch || hasLeftPrism || hasRightPrism ||
        hasLeftObjective || hasRightObjective || hasLean || hasCollimate;

    if (hasDefaults) {
      if (!hasDesign) {
        std::cerr << "Error: --defaults requires --design\n";
        printUsage(std::cerr);
        return 1;
      }
      if (hasOut || hasObj || hasRays || hasPrescription || hasWithout ||
          hasPair || hasAnyPairSubOption) {
        std::cerr << "Error: --defaults cannot be combined with --out, --obj, --rays, --prescription, --without, or pair options\n";
        printUsage(std::cerr);
        return 1;
      }
      std::cout << optics::formatPrescription(optics::makeDefaultConfig(design));
      return 0;
    }

    if (!hasPair && hasAnyPairSubOption) {
      std::cerr << "Error: --ipd, --large, --large-porro, --reverse, --hinge, --right-yaw-arcmin, --right-pitch-arcmin, --yaw-arcmin, --pitch-arcmin, --left-prism-arcmin, --right-prism-arcmin, --left-objective-mm, --right-objective-mm, --lean, and --collimate require --pair\n";
      printUsage(std::cerr);
      return 1;
    }

    if (hasLarge && hasLargePorro) {
      std::cerr << "Error: --large and --large-porro cannot be combined\n";
      return 1;
    }

    if (hasLargePorro && design != optics::Design::Porro) {
      std::cerr << "Error: --large-porro is only supported for --design porro in --pair mode\n";
      return 1;
    }

    if (!hasHinge && (hasRightYaw || hasRightPitch)) {
      std::cerr << "Error: --right-yaw-arcmin and --right-pitch-arcmin require --hinge\n";
      printUsage(std::cerr);
      return 1;
    }

    if (!hasDesign || !hasOut) {
      std::cerr << "Error: --design and --out are required\n";
      printUsage(std::cerr);
      return 1;
    }

    std::vector<std::pair<std::string, std::string>> usedPaths;
    usedPaths.emplace_back("--out", outPath);
    if (hasObj) {
      usedPaths.emplace_back("--obj", objPath);
    }
    if (hasRays) {
      usedPaths.emplace_back("--rays", raysPath);
    }
    if (hasPrescription) {
      usedPaths.emplace_back("--prescription", prescriptionPath);
    }
    std::string collisionErr;
    if (!checkPathCollisions(usedPaths, collisionErr)) {
      std::cerr << "Error: " << collisionErr << '\n';
      return 1;
    }

    optics::AssemblyConfig cfg = hasPrescription
        ? optics::loadPrescriptionFile(prescriptionPath, design)
        : optics::makeDefaultConfig(design);
    cfg.enabled = enabled;

    if (hasPair) {
      const optics::PairResult pairOut = optics::buildPairAssembly(cfg, pairCfg);
      pairOut.assembly.writeOptics(outPath);
      if (hasObj) {
        pairOut.assembly.writeObj(objPath);
      }
      if (hasRays) {
        pairOut.rays.write(raysPath);
      }

      std::cout << "mode: pair\n";
      std::cout << "design: " << optics::designName(pairOut.assembly.design) << '\n';
      std::cout << "scale: " << formatCoord(pairOut.scale) << '\n';
      if (pairCfg.reverse) {
        std::cout << "layout: reverse\n";
      }
      std::cout << "ipd_mm: " << formatCoord(pairOut.ipdMm) << '\n';
      std::cout << "disabled:";
      if (disabledNames.empty()) {
        std::cout << " none\n";
      } else {
        for (const auto& name : disabledNames) {
          std::cout << ' ' << name;
        }
        std::cout << '\n';
      }
      std::cout << "caps: " << pairOut.assembly.caps.size()
                << " tris: " << pairOut.assembly.tris.size() << '\n';
      std::cout << "optics: " << outPath << '\n';
      if (hasObj) {
        std::cout << "obj: " << objPath << '\n';
      }
      if (hasRays) {
        std::cout << "rays: " << raysPath << " (" << pairOut.rays.rays.size() << " rays)\n";
      }
      std::cout << optics::formatPairReport(pairOut);
      return 0;
    }

    const optics::Assembly asmOut = optics::buildAssembly(cfg);
    optics::RayBundle rayBundle;
    if (hasRays) {
      rayBundle = optics::traceOpticalRays(asmOut);
    }
    asmOut.writeOptics(outPath);
    if (hasObj) {
      asmOut.writeObj(objPath);
    }
    if (hasRays) {
      rayBundle.write(raysPath);
    }

    std::cout << "design: " << optics::designName(asmOut.design) << '\n';
    std::cout << "disabled:";
    if (disabledNames.empty()) {
      std::cout << " none\n";
    } else {
      for (const auto& name : disabledNames) {
        std::cout << ' ' << name;
      }
      std::cout << '\n';
    }
    std::cout << "caps: " << asmOut.caps.size() << " tris: " << asmOut.tris.size() << '\n';
    std::cout << "optics: " << outPath << '\n';
    if (hasObj) {
      std::cout << "obj: " << objPath << '\n';
    }
    if (hasRays) {
      std::cout << "rays: " << raysPath << " (" << rayBundle.rays.size() << " rays)\n";
    }
    std::cout << "eye: (" << formatCoord(asmOut.eye.x) << ", "
              << formatCoord(asmOut.eye.y) << ", "
              << formatCoord(asmOut.eye.z) << ") mm\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }
}
