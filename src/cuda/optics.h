#pragma once
#include "export.h"
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gpu {
namespace optics {

namespace detail {

inline int index32(size_t n) {
  if (n > size_t((std::numeric_limits<int>::max)()))
    throw std::runtime_error("CUDA scene exceeds 32-bit indexing");
  return static_cast<int>(n);
}

inline double parseDouble(const std::string& tok, const std::string& where, const char* what) {
  if (tok.empty() || std::isspace(static_cast<unsigned char>(tok[0])))
    throw std::runtime_error(where + "expected " + what);
  errno = 0;
  char* end = nullptr;
  double v = std::strtod(tok.c_str(), &end);
  if (end == tok.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v))
    throw std::runtime_error(where + "invalid " + what + " '" + tok + "'");
  return v;
}

inline bool readToken(std::istringstream& row, std::string& tok) {
  return static_cast<bool>(row >> tok);
}

inline double readDouble(std::istringstream& row, const std::string& where, const char* what) {
  std::string tok;
  if (!readToken(row, tok))
    throw std::runtime_error(where + "missing " + what);
  return parseDouble(tok, where, what);
}

inline void expectEnd(std::istringstream& row, const std::string& where) {
  std::string extra;
  if (row >> extra)
    throw std::runtime_error(where + "unexpected trailing text '" + extra + "'");
}

inline size_t readScatterTable(std::istringstream& row,
                               std::vector<float>& spectra,
                               const std::string& where,
                               const char* leadWhat,
                               double leadMax,
                               const char* leadRange) {
  float lead[40];
  for (int b = 0; b < 40; ++b) {
    double v = readDouble(row, where, leadWhat);
    if (v < 0.0 || v > leadMax)
      throw std::runtime_error(where + leadWhat + " out of range " + leadRange);
    lead[b] = static_cast<float>(v);
  }
  float w[40 * 65];
  for (int b = 0; b < 40; ++b) {
    double prev = -1.0;
    for (int k = 0; k < 65; ++k) {
      double v = readDouble(row, where, "scattering table entry");
      if (v < 0.0 || v > 2.0)
        throw std::runtime_error(where + "scattering table entry out of range [0, 2]");
      if (k > 0 && v < prev)
        throw std::runtime_error(where + "scattering table must be non-decreasing within each band");
      prev = v;
      w[b * 65 + k] = static_cast<float>(v);
    }
  }
  expectEnd(row, where);
  if (spectra.empty()) spectra.push_back(0.f); // Offset 0 remains reserved.
  const size_t base = spectra.size();
  spectra.resize(base + 40 + 40 * 65);
  std::memcpy(spectra.data() + base, lead, sizeof(lead));
  std::memcpy(spectra.data() + base + 40, w, sizeof(w));
  return base;
}

inline bool isLittleEndianHost() {
  uint16_t v = 1;
  uint8_t b = 0;
  std::memcpy(&b, &v, 1);
  return b == 1;
}

inline void readPfm(HostScene& out,
                    const std::string& opticsPath,
                    const std::string& fileToken,
                    double tanX,
                    double tanY,
                    const std::string& where) {
  namespace fs = std::filesystem;
  fs::path p = fs::path(fileToken);
  if (p.is_relative()) {
    fs::path base = fs::path(opticsPath).parent_path();
    if (!base.empty()) p = base / p;
  }
  const std::string pStr = p.string();
  std::ifstream in(p, std::ios::binary);
  if (!in)
    throw std::runtime_error(where + "cannot open picture file '" + pStr + "'");

  std::string magic;
  long long width = 0, height = 0;
  std::string wTok, hTok, sTok;
  if (!(in >> magic >> wTok >> hTok >> sTok))
    throw std::runtime_error(where + "invalid or truncated PFM header in '" + pStr + "'");
  if (magic != "PF")
    throw std::runtime_error(where + "expected colour PFM ('PF') in '" + pStr + "'");

  auto parsePosInt = [&](const std::string& tok, const char* label) -> long long {
    if (tok.empty()) throw std::runtime_error(where + "invalid PFM " + label);
    for (char ch : tok) {
      if (ch < '0' || ch > '9')
        throw std::runtime_error(where + "invalid PFM " + label + " '" + tok + "'");
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long val = std::strtoull(tok.c_str(), &end, 10);
    if (end == tok.c_str() || *end != '\0' || errno == ERANGE || val == 0 ||
        val > static_cast<unsigned long long>(INT_MAX))
      throw std::runtime_error(where + "invalid PFM " + label + " '" + tok + "'");
    return static_cast<long long>(val);
  };

  width = parsePosInt(wTok, "width");
  height = parsePosInt(hTok, "height");
  if (width > INT_MAX / height)
    throw std::runtime_error(where + "PFM image dimensions overflow int");

  double scale = parseDouble(sTok, where, "PFM scale");
  if (!(scale < 0.0))
    throw std::runtime_error(where + "PFM scale must be negative (little endian)");

  int sep = in.get();
  if (sep == '\r' && in.peek() == '\n') {
    in.get();
  } else if (sep != '\n' && sep != '\r' && sep != ' ' && sep != '\t') {
    throw std::runtime_error(where + "invalid PFM header terminator in '" + pStr + "'");
  }

  const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
  if (pixels > std::numeric_limits<size_t>::max() / (3u * sizeof(float)))
    throw std::runtime_error(where + "PFM byte size overflow");
  const size_t totalFloats = pixels * 3u;
  const size_t totalBytes = totalFloats * sizeof(float);
  std::vector<unsigned char> raw(totalBytes);
  in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(totalBytes));
  if (static_cast<size_t>(in.gcount()) != totalBytes)
    throw std::runtime_error(where + "truncated PFM pixel data in '" + pStr + "'");

  const float scaleMul = static_cast<float>(-scale);
  if (!std::isfinite(scaleMul) || !(scaleMul > 0.f))
    throw std::runtime_error(where + "PFM scale magnitude out of float range");

  const bool hostLE = isLittleEndianHost();
  auto readFloatLE = [&](size_t idx) -> float {
    const unsigned char* ptr = raw.data() + idx * 4u;
    uint32_t bits = 0;
    if (hostLE) {
      std::memcpy(&bits, ptr, 4u);
    } else {
      bits = uint32_t(ptr[0]) | (uint32_t(ptr[1]) << 8) |
             (uint32_t(ptr[2]) << 16) | (uint32_t(ptr[3]) << 24);
    }
    float f = 0.f;
    std::memcpy(&f, &bits, 4u);
    return f;
  };

  out.picture.resize(pixels);
  for (size_t i = 0; i < pixels; ++i) {
    float r = readFloatLE(i * 3u + 0u) * scaleMul;
    float g = readFloatLE(i * 3u + 1u) * scaleMul;
    float b = readFloatLE(i * 3u + 2u) * scaleMul;
    if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) ||
        r < 0.f || g < 0.f || b < 0.f)
      throw std::runtime_error(where + "negative or non-finite pixel value in '" + pStr + "'");
    out.picture[i] = {r, g, b};
  }
  out.params.pictureWidth = static_cast<int>(width);
  out.params.pictureHeight = static_cast<int>(height);
  out.params.pictureTanX = static_cast<float>(tanX);
  out.params.pictureTanY = static_cast<float>(tanY);
}

} // namespace detail

inline void load(HostScene& out, const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot open CS184_OPTICS file " + path);

  struct IndexData { float n[40]; };
  struct MetalData { float n[40]; float k[40]; };

  std::unordered_set<std::string> usedNames;
  std::unordered_map<std::string, IndexData> indices;
  std::unordered_map<std::string, MetalData> metals;
  std::unordered_map<std::string, int> surfaces; // maps surface or diffuse name -> material id
  bool hasPicture = false;
  bool hasMist = false;
  bool hasHaze = false;

  auto claimName = [&](const std::string& name, const std::string& where) {
    if (!usedNames.insert(name).second)
      throw std::runtime_error(where + "duplicate name '" + name + "'");
  };

  std::string line;
  int lineNo = 0;
  while (std::getline(file, line)) {
    ++lineNo;
    std::istringstream row(line.substr(0, line.find('#')));
    std::string cmd;
    if (!(row >> cmd)) continue;
    const std::string where = path + ":" + std::to_string(lineNo) + ": ";

    if (cmd == "index") {
      std::string name;
      if (!detail::readToken(row, name))
        throw std::runtime_error(where + "missing index name");
      claimName(name, where);
      IndexData d{};
      for (int b = 0; b < 40; ++b) {
        double v = detail::readDouble(row, where, "refractive index");
        if (v < 1.0 || v > 5.0)
          throw std::runtime_error(where + "index value out of range [1, 5]");
        d.n[b] = static_cast<float>(v);
      }
      detail::expectEnd(row, where);
      indices.emplace(std::move(name), d);
    } else if (cmd == "metal") {
      std::string name;
      if (!detail::readToken(row, name))
        throw std::runtime_error(where + "missing metal name");
      claimName(name, where);
      MetalData d{};
      for (int b = 0; b < 40; ++b) {
        double v = detail::readDouble(row, where, "metal n");
        if (!(v > 0.0) || v > 20.0)
          throw std::runtime_error(where + "metal n out of range (0, 20]");
        d.n[b] = static_cast<float>(v);
      }
      for (int b = 0; b < 40; ++b) {
        double v = detail::readDouble(row, where, "metal k");
        if (v < 0.0 || v > 20.0)
          throw std::runtime_error(where + "metal k out of range [0, 20]");
        d.k[b] = static_cast<float>(v);
      }
      detail::expectEnd(row, where);
      metals.emplace(std::move(name), d);
    } else if (cmd == "surface") {
      std::string name, frontName, backName;
      if (!detail::readToken(row, name))
        throw std::runtime_error(where + "missing surface name");
      if (!detail::readToken(row, frontName))
        throw std::runtime_error(where + "missing front medium name");
      if (!detail::readToken(row, backName))
        throw std::runtime_error(where + "missing back medium name");
      claimName(name, where);

      auto frontIt = indices.find(frontName);
      if (frontIt == indices.end())
        throw std::runtime_error(where + "unknown or non-index front medium '" + frontName + "'");

      bool backIsMetal = false;
      auto backIdxIt = indices.find(backName);
      auto backMetIt = metals.find(backName);
      if (backIdxIt != indices.end()) {
        backIsMetal = false;
      } else if (backMetIt != metals.end()) {
        backIsMetal = true;
      } else {
        throw std::runtime_error(where + "unknown back medium '" + backName + "'");
      }

      std::vector<const IndexData*> layerRefs;
      std::vector<float> layerNm;
      std::string layerName;
      while (detail::readToken(row, layerName)) {
        if (backIsMetal)
          throw std::runtime_error(where + "coating layers are not allowed with a metal back");
        if (layerRefs.size() >= 8)
          throw std::runtime_error(where + "surface coating exceeds 8 layers");
        auto lit = indices.find(layerName);
        if (lit == indices.end())
          throw std::runtime_error(where + "unknown or non-index coating layer '" + layerName + "'");
        double nm = detail::readDouble(row, where, "coating thickness");
        if (nm < 0.0 || nm > 1000.0)
          throw std::runtime_error(where + "coating thickness out of range [0, 1000]");
        layerRefs.push_back(&lit->second);
        layerNm.push_back(static_cast<float>(nm));
      }

      if (out.spectra.empty()) out.spectra.push_back(0.f); // Offset 0 remains reserved.
      const size_t base = out.spectra.size();
      const int nLayers = static_cast<int>(layerRefs.size());
      out.spectra.resize(base + size_t((3 + nLayers) * 40), 0.f);
      for (int b = 0; b < 40; ++b) {
        out.spectra[base + b] = frontIt->second.n[b];
        if (backIsMetal) {
          out.spectra[base + 40 + b] = backMetIt->second.n[b];
          out.spectra[base + 80 + b] = backMetIt->second.k[b];
        } else {
          out.spectra[base + 40 + b] = backIdxIt->second.n[b];
          out.spectra[base + 80 + b] = 0.f;
        }
        for (int l = 0; l < nLayers; ++l)
          out.spectra[base + (3 + l) * 40 + b] = layerRefs[l]->n[b];
      }

      Material m{};
      m.type = Optic;
      m.opticsOffset = detail::index32(base);
      m.layers = nLayers;
      m.opaque = backIsMetal ? 1 : 0;
      for (int l = 0; l < nLayers; ++l) m.layerNm[l] = layerNm[l];
      const int matId = detail::index32(out.materials.size());
      out.materials.push_back(m);
      surfaces.emplace(std::move(name), matId);
    } else if (cmd == "haze") {
      std::string name;
      if (!detail::readToken(row, name))
        throw std::runtime_error(where + "missing haze name");
      claimName(name, where);
      const size_t base = detail::readScatterTable(row, out.spectra, where, "haze direct", 1.0, "[0, 1]");
      Material m{};
      m.type = Haze;
      m.opticsOffset = detail::index32(base);
      const int matId = detail::index32(out.materials.size());
      out.materials.push_back(m);
      surfaces.emplace(std::move(name), matId);
      hasHaze = true;
    } else if (cmd == "mist") {
      if (hasMist)
        throw std::runtime_error(where + "duplicate mist statement");
      double z0 = detail::readDouble(row, where, "mist z0");
      double z1 = detail::readDouble(row, where, "mist z1");
      if (!(z0 < z1))
        throw std::runtime_error(where + "mist z0 must be less than z1");
      const size_t base = detail::readScatterTable(row, out.spectra, where, "mist sigma", 1000.0, "[0, 1000]");
      out.params.mistOffset = detail::index32(base);
      out.params.mistLow = static_cast<float>(z0);
      out.params.mistHigh = static_cast<float>(z1);
      hasMist = true;
    } else if (cmd == "diffuse") {
      std::string name;
      if (!detail::readToken(row, name))
        throw std::runtime_error(where + "missing diffuse name");
      claimName(name, where);
      double r = detail::readDouble(row, where, "diffuse reflectance");
      if (r < 0.0 || r > 1.0)
        throw std::runtime_error(where + "diffuse reflectance out of range [0, 1]");
      detail::expectEnd(row, where);
      Material m{};
      m.type = Diffuse;
      float rf = static_cast<float>(r);
      m.reflectance = {rf, rf, rf};
      const int matId = detail::index32(out.materials.size());
      out.materials.push_back(m);
      surfaces.emplace(std::move(name), matId);
    } else if (cmd == "cap") {
      std::string surfName;
      if (!detail::readToken(row, surfName))
        throw std::runtime_error(where + "missing cap surface name");
      auto sit = surfaces.find(surfName);
      if (sit == surfaces.end())
        throw std::runtime_error(where + "unknown surface '" + surfName + "'");
      double cx = detail::readDouble(row, where, "cap cx");
      double cy = detail::readDouble(row, where, "cap cy");
      double cz = detail::readDouble(row, where, "cap cz");
      double R = detail::readDouble(row, where, "cap radius");
      double ax = detail::readDouble(row, where, "cap ax");
      double ay = detail::readDouble(row, where, "cap ay");
      double az = detail::readDouble(row, where, "cap az");
      double half = detail::readDouble(row, where, "cap half");
      detail::expectEnd(row, where);

      if (!(R > 0.0))
        throw std::runtime_error(where + "cap radius must be positive");
      double len2 = ax * ax + ay * ay + az * az;
      if (!(len2 > 0.0) || !std::isfinite(len2))
        throw std::runtime_error(where + "cap axis must be non-zero");
      double invLen = 1.0 / std::sqrt(len2);
      if (!(half > 0.0) || !(half < R))
        throw std::runtime_error(where + "cap half must satisfy 0 < half < R");

      Primitive p{};
      p.sphere = LensCap;
      p.material = sit->second;
      p.a = {static_cast<float>(cx), static_cast<float>(cy), static_cast<float>(cz)};
      p.b = {static_cast<float>(ax * invLen), static_cast<float>(ay * invLen), static_cast<float>(az * invLen)};
      p.c = {static_cast<float>(half), 0.f, 0.f};
      p.scale = {1.f, 1.f, 1.f};
      p.radius = static_cast<float>(R);
      out.primitives.push_back(p);
    } else if (cmd == "tri") {
      std::string surfName;
      if (!detail::readToken(row, surfName))
        throw std::runtime_error(where + "missing tri surface name");
      auto sit = surfaces.find(surfName);
      if (sit == surfaces.end())
        throw std::runtime_error(where + "unknown surface '" + surfName + "'");
      double v[9];
      for (int k = 0; k < 9; ++k)
        v[k] = detail::readDouble(row, where, "triangle vertex coordinate");
      detail::expectEnd(row, where);

      double ex = v[3] - v[0], ey = v[4] - v[1], ez = v[5] - v[2];
      double fx = v[6] - v[0], fy = v[7] - v[1], fz = v[8] - v[2];
      double nx = ey * fz - ez * fy;
      double ny = ez * fx - ex * fz;
      double nz = ex * fy - ey * fx;
      double nlen2 = nx * nx + ny * ny + nz * nz;
      if (!(nlen2 > 0.0) || !std::isfinite(nlen2))
        throw std::runtime_error(where + "triangle has zero area");
      double invN = 1.0 / std::sqrt(nlen2);
      Vec n = {static_cast<float>(nx * invN), static_cast<float>(ny * invN), static_cast<float>(nz * invN)};

      Primitive p{};
      p.sphere = 0;
      p.material = sit->second;
      p.a = {static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])};
      p.b = {static_cast<float>(v[3]), static_cast<float>(v[4]), static_cast<float>(v[5])};
      p.c = {static_cast<float>(v[6]), static_cast<float>(v[7]), static_cast<float>(v[8])};
      p.na = n;
      p.nb = n;
      p.nc = n;
      out.primitives.push_back(p);
    } else if (cmd == "picture") {
      if (hasPicture)
        throw std::runtime_error(where + "duplicate picture statement");
      std::string fileToken;
      if (!detail::readToken(row, fileToken))
        throw std::runtime_error(where + "missing picture file path");
      double tanX = detail::readDouble(row, where, "picture tanx");
      double tanY = detail::readDouble(row, where, "picture tany");
      detail::expectEnd(row, where);
      if (!(tanX > 0.0) || !(tanY > 0.0))
        throw std::runtime_error(where + "picture tanx and tany must be positive");
      detail::readPfm(out, path, fileToken, tanX, tanY, where);
      hasPicture = true;
    } else {
      throw std::runtime_error(where + "unknown statement '" + cmd + "'");
    }
  }
  if (file.bad())
    throw std::runtime_error("Error reading CS184_OPTICS file " + path);
  if (hasHaze || hasMist) {
    bool hasOpticsTrigger = hasPicture;
    for (const auto& m : out.materials)
      if (m.type == Optic) hasOpticsTrigger = true;
    for (const auto& pr : out.primitives)
      if (pr.sphere == LensCap) hasOpticsTrigger = true;
    if (!hasOpticsTrigger)
      throw std::runtime_error(path + ": haze and mist need a picture, a cap or an optical surface");
  }
  detail::index32(out.spectra.size());
  detail::index32(out.materials.size());
  detail::index32(out.primitives.size());
}

} // namespace optics
} // namespace gpu
