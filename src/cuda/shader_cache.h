#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace gpu {
namespace shader_cache {

constexpr const char* kMagic = "CS184_PTX_CACHE";
constexpr int kFormatVersion = 1;
constexpr const char* kExt = ".ptxcache";
constexpr size_t kMaxFiles = 32;

inline uint64_t fnv1a64(const void* data, size_t size) {
    const auto* p = static_cast<const unsigned char*>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < size; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

inline std::string hex64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

inline std::filesystem::path directory() {
    try {
        if (const char* overrideDir = std::getenv("CS184_SHADER_CACHE")) {
            if (*overrideDir) {
                std::string s = overrideDir;
                if (s == "0" || s == "off") return {};
                return std::filesystem::path(s);
            }
        }
#ifdef _WIN32
        if (const char* local = std::getenv("LOCALAPPDATA")) {
            if (*local) {
                return std::filesystem::path(local) / "cs184-pathtracer" / "shaders";
            }
        }
#else
        if (const char* xdg = std::getenv("XDG_CACHE_HOME")) {
            if (*xdg) {
                return std::filesystem::path(xdg) / "cs184-pathtracer" / "shaders";
            }
        }
        if (const char* home = std::getenv("HOME")) {
            if (*home) {
                return std::filesystem::path(home) / ".cache" / "cs184-pathtracer" / "shaders";
            }
        }
#endif
    } catch (...) {
    }
    return {};
}

inline std::filesystem::path entryPath(const std::filesystem::path& dir, const std::string& key) {
    return dir / (hex64(fnv1a64(key.data(), key.size())) + kExt);
}

inline std::vector<char> load(const std::filesystem::path& dir, const std::string& key) {
    if (dir.empty()) return {};
    try {
        const auto path = entryPath(dir, key);
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) return {};
        std::streamoff totalSize = in.tellg();
        if (totalSize <= 0) return {};
        in.seekg(0, std::ios::beg);

        std::string header;
        if (!std::getline(in, header)) return {};
        std::streamoff payloadStart = in.tellg();
        if (payloadStart < 0) return {};

        std::istringstream hs(header);
        std::string magic;
        int version = 0;
        uint64_t keyLen = 0, ptxLen = 0, storedHash = 0;
        std::string trailing;
        if (!(hs >> magic >> version >> keyLen >> ptxLen >> std::hex >> storedHash))
            return {};
        if (hs >> trailing) return {};
        if (magic != kMagic || version != kFormatVersion) return {};
        if (keyLen != uint64_t(key.size()) || ptxLen == 0) return {};

        const uint64_t expectedTotal = uint64_t(payloadStart) + keyLen + ptxLen;
        if (uint64_t(totalSize) != expectedTotal) return {};

        std::string fileKey(size_t(keyLen), '\0');
        if (!in.read(&fileKey[0], std::streamsize(keyLen))) return {};
        if (fileKey != key) return {};

        std::vector<char> ptx(static_cast<size_t>(ptxLen));
        if (!in.read(ptx.data(), std::streamsize(ptxLen))) return {};
        if (ptx.back() != '\0') return {};

        if (fnv1a64(ptx.data(), ptx.size()) != storedHash) return {};
        return ptx;
    } catch (...) {
        return {};
    }
}

inline void prune(const std::filesystem::path& dir) {
    try {
        struct Entry {
            std::filesystem::path path;
            std::filesystem::file_time_type mtime;
        };
        std::vector<Entry> files;
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
            if (ec) break;
            std::error_code statusEc;
            if (!de.is_regular_file(statusEc) || statusEc) continue;
            if (de.path().extension() != kExt) continue;
            auto t = de.last_write_time(statusEc);
            if (statusEc) continue;
            files.push_back({de.path(), t});
        }
        if (files.size() <= kMaxFiles) return;
        std::sort(files.begin(), files.end(), [](const Entry& a, const Entry& b) {
            return a.mtime < b.mtime;
        });
        const size_t removeCount = files.size() - kMaxFiles;
        for (size_t i = 0; i < removeCount; ++i) {
            std::error_code rmEc;
            std::filesystem::remove(files[i].path, rmEc);
        }
    } catch (...) {
    }
}

inline void store(const std::filesystem::path& dir,
                  const std::string& key,
                  const std::vector<char>& ptx) {
    if (dir.empty() || ptx.empty()) return;
    try {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) return;

        static std::atomic<uint64_t> counter{0};
        const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
        const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
#else
        const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
        const auto dst = entryPath(dir, key);
        const auto stamp = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const auto tmp = dir / (dst.filename().string() + "." + std::to_string(pid) + "." +
                                std::to_string(stamp) + "." + std::to_string(seq) + ".tmp");

        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) return;
            const std::string ptxHash = hex64(fnv1a64(ptx.data(), ptx.size()));
            const std::string header = std::string(kMagic) + " " +
                std::to_string(kFormatVersion) + " " +
                std::to_string(key.size()) + " " +
                std::to_string(ptx.size()) + " " +
                ptxHash + "\n";
            out.write(header.data(), std::streamsize(header.size()));
            out.write(key.data(), std::streamsize(key.size()));
            out.write(ptx.data(), std::streamsize(ptx.size()));
            out.close();
            if (!out) {
                std::error_code rmEc;
                std::filesystem::remove(tmp, rmEc);
                return;
            }
        }

#ifdef _WIN32
        if (!MoveFileExA(tmp.string().c_str(), dst.string().c_str(),
                         MOVEFILE_REPLACE_EXISTING)) {
            std::error_code rmEc;
            std::filesystem::remove(tmp, rmEc);
            return;
        }
#else
        if (std::rename(tmp.c_str(), dst.c_str()) != 0) {
            std::error_code rmEc;
            std::filesystem::remove(tmp, rmEc);
            return;
        }
#endif
        prune(dir);
    } catch (...) {
    }
}

} // namespace shader_cache
} // namespace gpu
