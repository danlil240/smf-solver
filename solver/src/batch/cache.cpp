#include "batch/cache.hpp"

#include <algorithm>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <fstream>
#include <map>
#include <sched.h>
#include <string>
#include <unistd.h>
#elif defined(__APPLE__)
#include <cstdint>
#include <sys/sysctl.h>
#endif

namespace smf::batch {

namespace {

/// Sizes of the separate last-level caches that this process may run on.
std::vector<std::size_t> last_level_caches() {
    std::vector<std::size_t> sizes;
#if defined(_WIN32)
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationCache, nullptr, &length);
    std::vector<unsigned char> data(length);
    if (!length ||
        !GetLogicalProcessorInformationEx(
            RelationCache, reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(data.data()), &length))
        return sizes;
    DWORD_PTR process = 0, system = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system)) process = 0;
    if (process == system) process = 0; // all processors, in all groups
    int level = 0;
    for (DWORD at = 0; at < length;) {
        const auto *info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(data.data() + at);
        at += info->Size;
        const CACHE_RELATIONSHIP &c = info->Cache;
        if (c.Type == CacheInstruction || c.Level < level || (process && !(c.GroupMask.Mask & process))) continue;
        if (c.Level > level) sizes.clear();
        level = c.Level;
        sizes.push_back(c.CacheSize);
    }
#elif defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) return sizes;
    std::map<std::string, std::size_t> caches; // by the processors that share them
    int top = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        for (int index = 0; index < 8; ++index) {
            const std::string folder =
                "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/index" + std::to_string(index) + "/";
            const auto read = [&](const char *name) {
                std::ifstream in(folder + name);
                std::string s;
                in >> s;
                return s;
            };
            int level = 0;
            std::size_t size = 0; // "32768K"
            if (!(std::ifstream(folder + "level") >> level)) break;
            if (level < top || read("type") == "Instruction" || !(std::ifstream(folder + "size") >> size)) continue;
            if (level > top) caches.clear();
            top = level;
            caches[read("shared_cpu_list")] = size * 1024;
        }
    }
    for (const auto &[shared, size] : caches) sizes.push_back(size);
#if defined(_SC_LEVEL3_CACHE_SIZE)
    if (sizes.empty() && sysconf(_SC_LEVEL3_CACHE_SIZE) > 0)
        sizes.push_back(static_cast<std::size_t>(sysconf(_SC_LEVEL3_CACHE_SIZE)));
#endif
#elif defined(__APPLE__)
    // The second level is the last one that belongs to the cores; perflevel0 are the fast ones.
    const auto read = [](const char *name) {
        std::int64_t value = 0;
        std::size_t size = sizeof value;
        return sysctlbyname(name, &value, &size, nullptr, 0) == 0 ? value : std::int64_t{0};
    };
    const std::int64_t size = read("hw.perflevel0.l2cachesize"), cores = read("hw.perflevel0.physicalcpu"),
                       sharing = read("hw.perflevel0.cpusperl2");
    if (size > 0 && sharing > 0)
        sizes.assign(static_cast<std::size_t>(std::max<std::int64_t>(cores / sharing, 1)),
                     static_cast<std::size_t>(size));
#endif
    return sizes;
}

} // namespace

std::size_t cache_per_thread(int threads) {
    const std::vector<std::size_t> sizes = last_level_caches();
    std::size_t sum = 0, largest = 0;
    for (const std::size_t s : sizes) {
        sum += s;
        largest = std::max(largest, s);
    }
    return std::min(largest, sum / static_cast<std::size_t>(std::max(threads, 1)));
}

int choose_lanes(std::span<const int> available, std::size_t bytes_per_lane, std::size_t cache) {
    const auto limit = [&](int w) { return w > 4 ? cache / 4 * 3 : w == 2 ? 2 * cache : cache; };
    int lanes = available.front();
    for (const int w : available)
        if (!cache || static_cast<std::size_t>(w) * bytes_per_lane <= limit(w)) lanes = w;
    return lanes;
}

} // namespace smf::batch
