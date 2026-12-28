#pragma once
// Fresh memory for arrays that are filled right away.

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace smf {

// Backs the whole pages of [p, p + bytes) with memory in one system call
// where the kernel can (Linux 5.14), instead of one page fault per 4 KiB at
// the first write: about 0.6x the time of writing a fresh array on a 12th
// generation Intel CPU. A hint: the contents do not change and failure is
// harmless.
inline void prefault(void *p, std::size_t bytes) {
#if defined(__linux__)
    constexpr std::size_t kMinBytes = 64 * 1024;
    constexpr int kPopulateWrite = 23; // MADV_POPULATE_WRITE
    if (bytes < kMinBytes) return;
    static const auto page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
    const auto b = (reinterpret_cast<std::uintptr_t>(p) + page - 1) / page * page;
    const auto e = (reinterpret_cast<std::uintptr_t>(p) + bytes) / page * page;
    if (e <= b) return;
    const int saved = errno;
    (void)madvise(reinterpret_cast<void *>(b), e - b, kPopulateWrite);
    errno = saved;
#else
    (void)p;
    (void)bytes;
#endif
}

// v.reserve(n) with the memory behind it.
template <class T> void reserve_prefaulted(std::vector<T> &v, std::size_t n) {
    if (v.capacity() >= n) return;
    v.reserve(n);
    prefault(v.data(), n * sizeof(T));
}

} // namespace smf
