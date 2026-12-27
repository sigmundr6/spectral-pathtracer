#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpu {

inline bool profileFlagEnabled() {
    const char* value = std::getenv("CS184_PROFILE");
    if (!value || !*value) return false;
    std::string s = value;
    if (s == "0" || s == "off") return false;
    if (s == "1" || s == "on") return true;
    throw std::runtime_error("Invalid CS184_PROFILE setting; expected 0, off, 1 or on");
}

class Profile {
public:
    struct Stage {
        std::string name;
        double ms = 0.0;
    };

    void reset(bool enable) {
        enabled_ = enable;
        stages_.clear();
    }

    bool enabled() const { return enabled_; }

    void ensure(const char* name) {
        if (!enabled_) return;
        for (const auto& s : stages_) {
            if (s.name == name) return;
        }
        stages_.push_back({name, 0.0});
    }

    void add(const char* name, double ms) {
        if (!enabled_) return;
        for (auto& s : stages_) {
            if (s.name == name) {
                s.ms += ms;
                return;
            }
        }
        stages_.push_back({name, ms});
    }

    double get(const char* name) const {
        for (const auto& s : stages_) {
            if (s.name == name) return s.ms;
        }
        return 0.0;
    }

    const std::vector<Stage>& stages() const { return stages_; }

    void print(double totalMs) const {
        if (!enabled_) return;
        static constexpr const char* kTopStages[] = {
            "export", "context", "compile", "load",
            "film", "bvh", "upload", "trace", "readback"
        };
        static constexpr const char* kFilmStages[] = {
            "film.grid", "film.deform", "film.refine", "film.rupture",
            "film.droplets", "film.recoil", "film.drag", "film.scene"
        };
        double topSum = 0.0;
        for (const char* name : kTopStages) topSum += get(name);
        double filmMs = get("film");
        double filmSum = 0.0;
        for (const char* name : kFilmStages) filmSum += get(name);
        double otherMs = totalMs - topSum;
        double filmOtherMs = filmMs - filmSum;

        std::printf("[Profile] total=%.3f", totalMs);
        for (const char* name : kTopStages) {
            std::printf(" %s=%.3f", name, get(name));
        }
        std::printf(" other=%.3f", otherMs);
        for (const char* name : kFilmStages) {
            std::printf(" %s=%.3f", name, get(name));
        }
        std::printf(" film.other=%.3f\n", filmOtherMs);
    }

private:
    bool enabled_ = false;
    std::vector<Stage> stages_;
};

inline Profile& profile() {
    static Profile instance;
    return instance;
}

class ScopedTimer {
public:
    explicit ScopedTimer(const char* name)
        : name_(name), active_(profile().enabled()) {
        if (active_) {
            start_ = std::chrono::steady_clock::now();
        }
    }

    ~ScopedTimer() {
        stop();
    }

    void stop() {
        if (active_) {
            auto end = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(end - start_).count();
            profile().add(name_, ms);
            active_ = false;
        }
    }

    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;

private:
    const char* name_;
    bool active_;
    std::chrono::steady_clock::time_point start_;
};

} // namespace gpu
