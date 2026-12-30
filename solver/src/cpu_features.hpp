#pragma once
// What the processor and the operating system support, read with cpuid and xgetbv: for code that is compiled for
// several instruction sets and chosen at run time. x86-64 with GCC or Clang (clang-cl too, which has no
// __builtin_cpu_supports). Do not include it in a file that is compiled for a chosen instruction set.

namespace smf::cpu {

inline void cpuid(unsigned leaf, unsigned sub, unsigned r[4]) {
    __asm__ __volatile__("cpuid" : "=a"(r[0]), "=b"(r[1]), "=c"(r[2]), "=d"(r[3]) : "a"(leaf), "c"(sub));
}

/// The register states that the system saves (XCR0). Only when cpuid reports OSXSAVE.
inline unsigned long long saved_states() {
    unsigned lo = 0, hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return static_cast<unsigned long long>(hi) << 32 | lo;
}

inline bool bit(unsigned word, int i) { return (word >> i & 1u) != 0; }

/// AVX2 and FMA, and a system that saves the YMM registers.
inline bool has_avx2_fma() {
    unsigned r[4];
    cpuid(0, 0, r);
    if (r[0] < 7) return false;
    cpuid(1, 0, r);
    const bool fma = bit(r[2], 12), osxsave = bit(r[2], 27), avx = bit(r[2], 28);
    if (!fma || !osxsave || !avx) return false;
    if ((saved_states() & 0x6) != 0x6) return false; // the XMM and YMM registers
    cpuid(7, 0, r);
    return bit(r[1], 5);
}

} // namespace smf::cpu
