#pragma once
#include "rupture.h"
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace film {
namespace schedule {

using deform::V3;

constexpr const char* kEnvName = "CS184_FILM_RUPTURE_LIST";
constexpr double kMaxStartMs = 100000.0;
constexpr int kCloseMinPct = 50;
constexpr int kCloseMaxPct = 98;

struct Entry {
    int sphere = -1;
    V3 dir{};
    double startMs = 0.0;
};

struct Config {
    bool enabled = false;
    std::vector<Entry> entries;
};

inline bool isSet() {
    return std::getenv(kEnvName) != nullptr;
}

inline bool hasLegacyDirectionEnv() {
    return std::getenv("CS184_FILM_RUPTURE_X") != nullptr
        || std::getenv("CS184_FILM_RUPTURE_Y") != nullptr
        || std::getenv("CS184_FILM_RUPTURE_Z") != nullptr;
}

inline std::vector<std::string> splitExact(const std::string& s, char delim) {
    std::vector<std::string> parts;
    size_t start = 0;
    while (true) {
        size_t pos = s.find(delim, start);
        if (pos == std::string::npos) {
            parts.push_back(s.substr(start));
            break;
        }
        parts.push_back(s.substr(start, pos - start));
        start = pos + 1;
    }
    return parts;
}

inline int parseStrictIndex(const std::string& s) {
    if (s.empty())
        throw std::runtime_error("Invalid CS184_FILM_RUPTURE_LIST: empty sphere index");
    for (char ch : s) {
        if (ch < '0' || ch > '9')
            throw std::runtime_error("Invalid CS184_FILM_RUPTURE_LIST: invalid sphere index '" + s + "'");
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long val = std::strtoull(s.c_str(), &end, 10);
    if (errno == ERANGE || end != s.c_str() + s.size() || val > static_cast<unsigned long long>(INT_MAX))
        throw std::runtime_error("Invalid CS184_FILM_RUPTURE_LIST: sphere index out of range '" + s + "'");
    return int(val);
}

inline double parseStrictDouble(const std::string& s, const char* fieldName) {
    if (s.empty())
        throw std::runtime_error(std::string("Invalid CS184_FILM_RUPTURE_LIST: empty ") + fieldName);
    for (unsigned char ch : s) {
        if (std::isspace(ch))
            throw std::runtime_error(std::string("Invalid CS184_FILM_RUPTURE_LIST: unexpected whitespace in ") + fieldName + " '" + s + "'");
    }
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
        throw std::runtime_error(std::string("Invalid CS184_FILM_RUPTURE_LIST: hex float not allowed in ") + fieldName + " '" + s + "'");
    if (s.size() >= 3 && (s[0] == '+' || s[0] == '-') && s[1] == '0' && (s[2] == 'x' || s[2] == 'X'))
        throw std::runtime_error(std::string("Invalid CS184_FILM_RUPTURE_LIST: hex float not allowed in ") + fieldName + " '" + s + "'");
    errno = 0;
    char* end = nullptr;
    double val = std::strtod(s.c_str(), &end);
    if (end != s.c_str() + s.size() || !std::isfinite(val))
        throw std::runtime_error(std::string("Invalid CS184_FILM_RUPTURE_LIST: invalid finite number for ") + fieldName + " '" + s + "'");
    if (errno == ERANGE && std::abs(val) > 1.0)
        throw std::runtime_error(std::string("Invalid CS184_FILM_RUPTURE_LIST: number out of range for ") + fieldName + " '" + s + "'");
    return val;
}

inline Config parse(const char* raw) {
    Config cfg;
    if (!raw) return cfg;
    cfg.enabled = true;
    std::string text(raw);
    if (text.empty())
        throw std::runtime_error("Invalid CS184_FILM_RUPTURE_LIST: empty list");

    std::unordered_set<int> seen;
    const auto items = splitExact(text, ';');
    cfg.entries.reserve(items.size());
    for (const auto& item : items) {
        if (item.empty())
            throw std::runtime_error("Invalid CS184_FILM_RUPTURE_LIST: empty entry");
        const auto fields = splitExact(item, ':');
        if (fields.size() != 3)
            throw std::runtime_error("Invalid CS184_FILM_RUPTURE_LIST: expected index:x,y,z:start_ms in '" + item + "'");

        Entry e;
        e.sphere = parseStrictIndex(fields[0]);
        if (!seen.insert(e.sphere).second)
            throw std::runtime_error("Invalid CS184_FILM_RUPTURE_LIST: repeated sphere index " + std::to_string(e.sphere));

        const auto dirParts = splitExact(fields[1], ',');
        if (dirParts.size() != 3)
            throw std::runtime_error("Invalid CS184_FILM_RUPTURE_LIST: expected x,y,z direction in '" + fields[1] + "'");
        e.dir.x = parseStrictDouble(dirParts[0], "direction x");
        e.dir.y = parseStrictDouble(dirParts[1], "direction y");
        e.dir.z = parseStrictDouble(dirParts[2], "direction z");
        if (!(deform::norm(e.dir) > 1e-12))
            throw std::runtime_error("Invalid CS184_FILM_RUPTURE_LIST: zero direction vector for sphere " + std::to_string(e.sphere));

        e.startMs = parseStrictDouble(fields[2], "start_ms");
        if (e.startMs < 0.0 || e.startMs > kMaxStartMs)
            throw std::runtime_error("Invalid CS184_FILM_RUPTURE_LIST: start_ms must be in [0, 100000] for sphere " + std::to_string(e.sphere));

        cfg.entries.push_back(e);
    }
    return cfg;
}

inline Config parseFromEnv() {
    const char* raw = std::getenv(kEnvName);
    if (!raw) return Config{};
    if (hasLegacyDirectionEnv())
        throw std::runtime_error("CS184_FILM_RUPTURE_LIST cannot be combined with CS184_FILM_RUPTURE_X/Y/Z");
    return parse(raw);
}

inline void validateIndices(const Config& cfg, int sphereCount) {
    if (!cfg.enabled) return;
    for (const auto& e : cfg.entries) {
        if (e.sphere < 0 || e.sphere >= sphereCount) {
            throw std::runtime_error(
                "Invalid CS184_FILM_RUPTURE_LIST: sphere index " + std::to_string(e.sphere)
                + " has no bubble (found " + std::to_string(sphereCount) + ")");
        }
    }
}

inline const Entry* find(const Config& cfg, int sphereId) {
    if (!cfg.enabled) return nullptr;
    for (const auto& e : cfg.entries) {
        if (e.sphere == sphereId) return &e;
    }
    return nullptr;
}

// Find close_ms in [0.50*T, 0.98*T] at 0.01*T steps using cached arrival times
// and without building the rim mesh. Depends only on the bubble and its settings,
// never on the scene clock. Rethrows if 0.50*T already fails.
inline double findCloseMs(const deform::Mesh& preState,
                          const rupture::Params& baseCfg,
                          const rupture::ArrivalField& arrival) {
    const double tMaxMs = arrival.maxS * 1e3;
    if (!(tMaxMs > 0.0) || !std::isfinite(tMaxMs))
        throw std::runtime_error("Schedule close_ms search received invalid front arrival time T");
    double lastOkMs = 0.0;
    bool haveOk = false;
    for (int pct = kCloseMinPct; pct <= kCloseMaxPct; ++pct) {
        const double candMs = tMaxMs * (double(pct) / 100.0);
        rupture::Params testCfg = baseCfg;
        testCfg.elapsedMs = candMs;
        try {
            (void)rupture::apply(preState, testCfg, &arrival.times, /*buildRim=*/false);
            lastOkMs = candMs;
            haveOk = true;
        } catch (const std::exception&) {
            if (pct == kCloseMinPct) throw;
            break;
        }
    }
    if (!haveOk)
        throw std::runtime_error("Schedule close_ms search failed at 0.50*T");
    return lastOkMs;
}

} // namespace schedule
} // namespace film
