// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/machine_stats.cpp - see include/strata/core/machine_stats.hpp.
#include "strata/core/machine_stats.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dirent.h>
#  include <fstream>
#  include <sstream>
#  if defined(STRATA_NVML)
#    include <dlfcn.h>
#  endif
#endif

namespace strata::core {
namespace {

struct Json {
    std::string s = "{";
    void num(const char* key, double v, int digits = 0) {
        char b[64];
        std::snprintf(b, sizeof b, "%s\"%s\":%.*f", s.size() > 1 ? "," : "", key, digits, v);
        s += b;
    }
    void text(const char* key, const std::string& v) {
        s += s.size() > 1 ? ",\"" : "\"";
        s += key;
        s += "\":\"";
        for (const char c : v) {
            if (c == '"' || c == '\\') { s += '\\'; s += c; }
            else if ((unsigned char) c >= 0x20) s += c;
        }
        s += '"';
    }
    std::string done() { return s + "}"; }
};

/// The processor's busy and total time counters (any unit): their change between two calls is its load.
bool cpu_times(uint64_t& busy, uint64_t& total) {
#if defined(_WIN32)
    FILETIME idle, kernel, user;
    if (!GetSystemTimes(&idle, &kernel, &user)) return false;
    const auto u = [](const FILETIME& f) { return ((uint64_t) f.dwHighDateTime << 32) | f.dwLowDateTime; };
    total = u(kernel) + u(user);   // the kernel's time includes the idle time
    busy = total - u(idle);
    return true;
#else
    std::ifstream f("/proc/stat");
    std::string cpu;
    uint64_t v[8] = {};
    if (!(f >> cpu) || cpu != "cpu") return false;
    for (uint64_t& x : v) if (!(f >> x)) return false;
    const uint64_t idle = v[3] + v[4];   // idle, iowait
    total = 0;
    for (const uint64_t x : v) total += x;
    busy = total - idle;
    return true;
#endif
}

bool ram(uint64_t& used, uint64_t& total) {
#if defined(_WIN32)
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    if (!GlobalMemoryStatusEx(&m)) return false;
    total = m.ullTotalPhys;
    used = m.ullTotalPhys - m.ullAvailPhys;
    return true;
#else
    std::ifstream f("/proc/meminfo");
    std::string key, unit;
    uint64_t kb = 0, t = 0, avail = 0;
    while (f >> key >> kb) {
        std::getline(f, unit);
        if (key == "MemTotal:") t = kb;
        else if (key == "MemAvailable:") avail = kb;
    }
    if (t == 0) return false;
    total = t << 10;
    used = (t - std::min(t, avail)) << 10;
    return true;
#endif
}

#if !defined(_WIN32)
bool read_u64(const std::string& path, uint64_t& out) {
    std::ifstream f(path);
    return static_cast<bool>(f >> out);
}

/// The first hwmon folder of the device (amdgpu and xe give one per GPU).
std::string hwmon_of(const std::string& dev) {
    DIR* d = opendir((dev + "/hwmon").c_str());
    if (d == nullptr) return "";
    std::string found;
    while (const dirent* e = readdir(d))
        if (std::string(e->d_name).rfind("hwmon", 0) == 0) { found = dev + "/hwmon/" + e->d_name; break; }
    closedir(d);
    return found;
}

void sysfs_gpu(const std::string& pci, Json& j) {
    const std::string dev = "/sys/bus/pci/devices/" + pci;
    uint64_t v = 0, t = 0;
    if (read_u64(dev + "/gpu_busy_percent", v)) j.num("gpu_util", (double) v);           // amdgpu
    if (read_u64(dev + "/mem_info_vram_used", v) && read_u64(dev + "/mem_info_vram_total", t) && t > 0) {
        j.num("vram_used", (double) v);
        j.num("vram_total", (double) t);
    }
    const std::string hw = hwmon_of(dev);
    if (hw.empty()) return;
    if (read_u64(hw + "/temp1_input", v)) j.num("gpu_temp", (double) v / 1000.0);       // millidegrees
    if (read_u64(hw + "/power1_average", v) || read_u64(hw + "/power1_input", v))
        j.num("gpu_power", (double) v / 1e6, 1);                                          // microwatts
}

#  if defined(STRATA_NVML)
void nvml_gpu(const std::string& pci, Json& j) {
    struct Util { unsigned int gpu, memory; };
    struct Mem { unsigned long long total, free, used; };
    struct Api {
        int (*init)() = nullptr;
        int (*handle)(const char*, void**) = nullptr;
        int (*util)(void*, Util*) = nullptr;
        int (*temp)(void*, int, unsigned int*) = nullptr;
        int (*power)(void*, unsigned int*) = nullptr;
        int (*mem)(void*, Mem*) = nullptr;
        bool ok = false;
        Api() {
            void* lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (lib == nullptr) return;
            init = reinterpret_cast<decltype(init)>(dlsym(lib, "nvmlInit_v2"));
            handle = reinterpret_cast<decltype(handle)>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
            util = reinterpret_cast<decltype(util)>(dlsym(lib, "nvmlDeviceGetUtilizationRates"));
            temp = reinterpret_cast<decltype(temp)>(dlsym(lib, "nvmlDeviceGetTemperature"));
            power = reinterpret_cast<decltype(power)>(dlsym(lib, "nvmlDeviceGetPowerUsage"));
            mem = reinterpret_cast<decltype(mem)>(dlsym(lib, "nvmlDeviceGetMemoryInfo"));
            ok = init != nullptr && handle != nullptr && init() == 0;
        }
    };
    static const Api api;
    void* d = nullptr;
    if (!api.ok || api.handle(pci.c_str(), &d) != 0) return;
    Util u{};
    if (api.util != nullptr && api.util(d, &u) == 0) j.num("gpu_util", (double) u.gpu);
    Mem m{};
    if (api.mem != nullptr && api.mem(d, &m) == 0 && m.total > 0) {
        j.num("vram_used", (double) m.used);
        j.num("vram_total", (double) m.total);
    }
    unsigned int t = 0, mw = 0;
    if (api.temp != nullptr && api.temp(d, 0 /* NVML_TEMPERATURE_GPU */, &t) == 0) j.num("gpu_temp", (double) t);
    if (api.power != nullptr && api.power(d, &mw) == 0) j.num("gpu_power", (double) mw / 1000.0, 1);   // milliwatts
}
#  endif
#endif

}  // namespace

std::string machine_stats_json(const std::string& gpu_pci, const std::string& gpu_name) {
    static uint64_t last_busy = 0, last_total = 0;
    Json j;
    uint64_t busy = 0, total = 0;
    if (cpu_times(busy, total)) {
        if (last_total == 0) {   // the first call: a short sample, so the first answer has a load too
            last_busy = busy;
            last_total = total;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            cpu_times(busy, total);
        }
        if (total > last_total) j.num("cpu_pct", 100.0 * (double) (busy - last_busy) / (double) (total - last_total));
        last_busy = busy;
        last_total = total;
    }
    uint64_t used = 0, all = 0;
    if (ram(used, all)) {
        j.num("ram_used", (double) used);
        j.num("ram_total", (double) all);
    }
    if (!gpu_name.empty()) j.text("gpu_name", gpu_name);
#if !defined(_WIN32)
    if (!gpu_pci.empty() && gpu_pci != "?") {
#  if defined(STRATA_NVML)
        nvml_gpu(gpu_pci, j);
#  endif
        if (j.s.find("\"gpu_util\"") == std::string::npos) sysfs_gpu(gpu_pci, j);
    }
#else
    (void) gpu_pci;
#endif
    return j.done();
}

}  // namespace strata::core
