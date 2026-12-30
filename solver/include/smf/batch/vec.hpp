#pragma once
// Vec<W>: W doubles side by side (W = 1, 2, 4 or 8), the number type of block functions. One type for AVX-512, AVX2 +
// FMA, SSE2, 64-bit ARM and plain scalar code: a width the instruction set has no register for is a pair of the next
// smaller one.
//
// The elementary functions below are the same code for every width and every compiler, so a lane's result does not
// depend on how many lanes there are. sin, cos, tan, atan, atan2, exp and log run in all lanes at once; the others call
// the C++ library once per lane.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

// The instruction set. smf_batch's own sources name one with SMF_BATCH_TARGET_AVX512, _AVX2, _SSE2 or _NATIVE (that of
// the compiler's options): the library compiles its lane solver for several and picks one at run time. Code for a named
// instruction set lives in a namespace of that name (SMF_BATCH_ISA_BEGIN), and SMF_BATCH_TARGET_BEGIN gives the
// functions defined up to SMF_BATCH_TARGET_END that instruction set. Headers include all they need before
// SMF_BATCH_TARGET_BEGIN, so that functions of the standard library keep the instruction set of the build: the linker
// keeps one copy of each, which has to run on every machine. Functions that the compiler writes, such as implicit
// constructors, do not get the instruction set: a class that sets vectors in its constructor writes the constructor.
// Other code, such as block functions, uses the instruction set of its compiler's options.
#if defined(SMF_BATCH_TARGET_AVX512)
#define SMF_BATCH_AVX512 1
#define SMF_BATCH_AVX2 1
#define SMF_BATCH_ISA avx512
#define SMF_BATCH_TARGET_FEATURES "avx512f,avx512dq,avx512cd,avx512bw,avx512vl,avx2,fma"
#elif defined(SMF_BATCH_TARGET_AVX2)
#define SMF_BATCH_AVX2 1
#define SMF_BATCH_ISA avx2
#define SMF_BATCH_TARGET_FEATURES "avx2,fma"
#elif defined(SMF_BATCH_TARGET_SSE2)
#define SMF_BATCH_ISA sse2
#else
#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define SMF_BATCH_AVX512 1
#endif
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define SMF_BATCH_AVX2 1
#endif
#if defined(SMF_BATCH_TARGET_NATIVE)
#define SMF_BATCH_ISA native
#endif
#endif
#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
#define SMF_BATCH_SSE2 1
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#define SMF_BATCH_NEON 1
#include <arm_neon.h>
#endif

// SMF_BATCH_REGCALL: a call that passes vectors in registers, which MSVC does not do on its own.
#if defined(_MSC_VER) && defined(SMF_BATCH_SSE2)
#define SMF_BATCH_REGCALL __vectorcall
#else
#define SMF_BATCH_REGCALL
#endif

#if defined(SMF_BATCH_ISA)
#define SMF_BATCH_ISA_BEGIN namespace SMF_BATCH_ISA {
#define SMF_BATCH_ISA_END }
#else
#define SMF_BATCH_ISA_BEGIN
#define SMF_BATCH_ISA_END
#endif
#define SMF_BATCH_PRAGMA(x) _Pragma(#x)
#if !defined(SMF_BATCH_TARGET_FEATURES)
#define SMF_BATCH_TARGET_BEGIN
#define SMF_BATCH_TARGET_END
#elif defined(__clang__)
#define SMF_BATCH_TARGET_BEGIN_(f) \
    SMF_BATCH_PRAGMA(clang attribute push(__attribute__((target(f))), apply_to = function))
#define SMF_BATCH_TARGET_BEGIN SMF_BATCH_TARGET_BEGIN_(SMF_BATCH_TARGET_FEATURES)
#define SMF_BATCH_TARGET_END SMF_BATCH_PRAGMA(clang attribute pop)
#elif defined(__GNUC__)
#define SMF_BATCH_TARGET_BEGIN_(f) SMF_BATCH_PRAGMA(GCC push_options) SMF_BATCH_PRAGMA(GCC target(f))
#define SMF_BATCH_TARGET_BEGIN SMF_BATCH_TARGET_BEGIN_(SMF_BATCH_TARGET_FEATURES)
#define SMF_BATCH_TARGET_END SMF_BATCH_PRAGMA(GCC pop_options)
#else
#error "smf_batch: code for a chosen instruction set needs GCC or Clang"
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define SMF_BATCH_INLINE __forceinline
#define SMF_BATCH_NOINLINE __declspec(noinline)
#define SMF_BATCH_INLINE_LAMBDA [[msvc::forceinline]]
#else
#define SMF_BATCH_INLINE inline __attribute__((always_inline))
#define SMF_BATCH_NOINLINE __attribute__((noinline))
#define SMF_BATCH_INLINE_LAMBDA __attribute__((always_inline))
#endif

SMF_BATCH_TARGET_BEGIN
namespace smf::batch {
SMF_BATCH_ISA_BEGIN

/// Lanes that fill one register of the instruction set this file is compiled for.
#if defined(SMF_BATCH_AVX512)
inline constexpr int kNativeLanes = 8;
#elif defined(SMF_BATCH_AVX2)
inline constexpr int kNativeLanes = 4;
#else
inline constexpr int kNativeLanes = 2;
#endif

/// One truth value per lane.
template <int W> struct Mask {
    Mask<W / 2> lo, hi;
    static SMF_BATCH_INLINE Mask from(const bool *b) { return {Mask<W / 2>::from(b), Mask<W / 2>::from(b + W / 2)}; }
    friend SMF_BATCH_INLINE Mask operator&(Mask a, Mask b) { return {a.lo & b.lo, a.hi & b.hi}; }
    friend SMF_BATCH_INLINE Mask operator|(Mask a, Mask b) { return {a.lo | b.lo, a.hi | b.hi}; }
    friend SMF_BATCH_INLINE bool all(Mask a) { return all(a.lo) && all(a.hi); }
};

/// W doubles. load and store take addresses aligned to W doubles. min and max return the second argument when one of
/// the two is NaN.
template <int W> struct Vec {
    static_assert(W == 2 || W == 4 || W == 8, "a Vec has 1, 2, 4 or 8 lanes");
    using Half = Vec<W / 2>;
    Half lo, hi;
    Vec() = default;
    SMF_BATCH_INLINE Vec(Half a, Half b) : lo(a), hi(b) {}
    SMF_BATCH_INLINE Vec(double x) : lo(x), hi(x) {}
    static SMF_BATCH_INLINE Vec load(const double *p) { return {Half::load(p), Half::load(p + W / 2)}; }
    SMF_BATCH_INLINE void store(double *p) const {
        lo.store(p);
        hi.store(p + W / 2);
    }
    friend SMF_BATCH_INLINE Vec operator+(Vec a, Vec b) { return {a.lo + b.lo, a.hi + b.hi}; }
    friend SMF_BATCH_INLINE Vec operator-(Vec a, Vec b) { return {a.lo - b.lo, a.hi - b.hi}; }
    friend SMF_BATCH_INLINE Vec operator*(Vec a, Vec b) { return {a.lo * b.lo, a.hi * b.hi}; }
    friend SMF_BATCH_INLINE Vec operator/(Vec a, Vec b) { return {a.lo / b.lo, a.hi / b.hi}; }
    friend SMF_BATCH_INLINE Vec operator-(Vec a) { return {-a.lo, -a.hi}; }
    friend SMF_BATCH_INLINE Mask<W> operator<(Vec a, Vec b) { return {a.lo < b.lo, a.hi < b.hi}; }
    friend SMF_BATCH_INLINE Mask<W> operator==(Vec a, Vec b) { return {a.lo == b.lo, a.hi == b.hi}; }
    /// a * b + c and c - a * b, rounded once where the instruction set can.
    friend SMF_BATCH_INLINE Vec fma(Vec a, Vec b, Vec c) { return {fma(a.lo, b.lo, c.lo), fma(a.hi, b.hi, c.hi)}; }
    friend SMF_BATCH_INLINE Vec fnma(Vec a, Vec b, Vec c) { return {fnma(a.lo, b.lo, c.lo), fnma(a.hi, b.hi, c.hi)}; }
    friend SMF_BATCH_INLINE Vec min(Vec a, Vec b) { return {min(a.lo, b.lo), min(a.hi, b.hi)}; }
    friend SMF_BATCH_INLINE Vec max(Vec a, Vec b) { return {max(a.lo, b.lo), max(a.hi, b.hi)}; }
    friend SMF_BATCH_INLINE Vec abs(Vec a) { return {abs(a.lo), abs(a.hi)}; }
    friend SMF_BATCH_INLINE Vec sqrt(Vec a) { return {sqrt(a.lo), sqrt(a.hi)}; }
    /// The size of a with the sign of b.
    friend SMF_BATCH_INLINE Vec copysign(Vec a, Vec b) { return {copysign(a.lo, b.lo), copysign(a.hi, b.hi)}; }
    /// m ? a : b in every lane.
    friend SMF_BATCH_INLINE Vec select(Mask<W> m, Vec a, Vec b) {
        return {select(m.lo, a.lo, b.lo), select(m.hi, a.hi, b.hi)};
    }
    /// For positive normal numbers x = mantissa(x) * 2^exponent(x) with 1 <= mantissa(x) < 2.
    friend SMF_BATCH_INLINE Vec mantissa(Vec a) { return {mantissa(a.lo), mantissa(a.hi)}; }
    friend SMF_BATCH_INLINE Vec exponent(Vec a) { return {exponent(a.lo), exponent(a.hi)}; }
    /// 2^n for whole numbers -1022 <= n <= 1023.
    friend SMF_BATCH_INLINE Vec exp2_int(Vec n) { return {exp2_int(n.lo), exp2_int(n.hi)}; }
};

namespace detail {
inline constexpr std::uint64_t kMantissaBits = 0x000FFFFFFFFFFFFFull, kOneBits = 0x3FF0000000000000ull;
inline constexpr std::uint64_t kTwo52Bits = 0x4330000000000000ull; // 2^52: a small whole number can be or-ed into it
inline constexpr double kTwo52 = 4503599627370496.0, kShift = 6755399441055744.0 /* 1.5 * 2^52 */;
/// std::bit_cast, which libstdc++ has only since GCC 11.
template <class To, class From> SMF_BATCH_INLINE To bit_cast(const From &from) {
    static_assert(sizeof(To) == sizeof(From));
    To to;
    std::memcpy(&to, &from, sizeof(To));
    return to;
}
} // namespace detail

template <> struct Mask<1> {
    bool a;
    static SMF_BATCH_INLINE Mask from(const bool *b) { return {*b}; }
    friend SMF_BATCH_INLINE Mask operator&(Mask x, Mask y) { return {x.a && y.a}; }
    friend SMF_BATCH_INLINE Mask operator|(Mask x, Mask y) { return {x.a || y.a}; }
    friend SMF_BATCH_INLINE bool all(Mask x) { return x.a; }
};
template <> struct Vec<1> {
    double a;
    Vec() = default;
    SMF_BATCH_INLINE Vec(double x) : a(x) {}
    static SMF_BATCH_INLINE Vec load(const double *p) { return *p; }
    SMF_BATCH_INLINE void store(double *p) const { *p = a; }
    friend SMF_BATCH_INLINE Vec operator+(Vec x, Vec y) { return x.a + y.a; }
    friend SMF_BATCH_INLINE Vec operator-(Vec x, Vec y) { return x.a - y.a; }
    friend SMF_BATCH_INLINE Vec operator*(Vec x, Vec y) { return x.a * y.a; }
    friend SMF_BATCH_INLINE Vec operator/(Vec x, Vec y) { return x.a / y.a; }
    friend SMF_BATCH_INLINE Vec operator-(Vec x) { return -x.a; }
    friend SMF_BATCH_INLINE Mask<1> operator<(Vec x, Vec y) { return {x.a < y.a}; }
    friend SMF_BATCH_INLINE Mask<1> operator==(Vec x, Vec y) { return {x.a == y.a}; }
#if defined(SMF_BATCH_AVX2)
    friend SMF_BATCH_INLINE Vec fma(Vec x, Vec y, Vec z) {
        return _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(x.a), _mm_set_sd(y.a), _mm_set_sd(z.a)));
    }
    friend SMF_BATCH_INLINE Vec fnma(Vec x, Vec y, Vec z) {
        return _mm_cvtsd_f64(_mm_fnmadd_sd(_mm_set_sd(x.a), _mm_set_sd(y.a), _mm_set_sd(z.a)));
    }
#elif defined(SMF_BATCH_NEON)
    friend SMF_BATCH_INLINE Vec fma(Vec x, Vec y, Vec z) { return std::fma(x.a, y.a, z.a); }
    friend SMF_BATCH_INLINE Vec fnma(Vec x, Vec y, Vec z) { return std::fma(-x.a, y.a, z.a); }
#else
    friend SMF_BATCH_INLINE Vec fma(Vec x, Vec y, Vec z) { return z.a + x.a * y.a; }
    friend SMF_BATCH_INLINE Vec fnma(Vec x, Vec y, Vec z) { return z.a - x.a * y.a; }
#endif
    friend SMF_BATCH_INLINE Vec min(Vec x, Vec y) { return x.a < y.a ? x.a : y.a; }
    friend SMF_BATCH_INLINE Vec max(Vec x, Vec y) { return x.a > y.a ? x.a : y.a; }
    friend SMF_BATCH_INLINE Vec abs(Vec x) { return std::fabs(x.a); }
    friend SMF_BATCH_INLINE Vec sqrt(Vec x) { return std::sqrt(x.a); }
    friend SMF_BATCH_INLINE Vec copysign(Vec x, Vec y) { return std::copysign(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec select(Mask<1> m, Vec x, Vec y) { return m.a ? x : y; }
    friend SMF_BATCH_INLINE Vec mantissa(Vec x) {
        return detail::bit_cast<double>((detail::bit_cast<std::uint64_t>(x.a) & detail::kMantissaBits) | detail::kOneBits);
    }
    friend SMF_BATCH_INLINE Vec exponent(Vec x) {
        return detail::bit_cast<double>((detail::bit_cast<std::uint64_t>(x.a) >> 52) | detail::kTwo52Bits) -
               (detail::kTwo52 + 1023.0);
    }
    friend SMF_BATCH_INLINE Vec exp2_int(Vec n) {
        return detail::bit_cast<double>(detail::bit_cast<std::uint64_t>(n.a + (detail::kTwo52 + 1023.0)) << 52);
    }
};

#if defined(SMF_BATCH_SSE2)
template <> struct Mask<2> {
    __m128d a;
    static SMF_BATCH_INLINE Mask from(const bool *b) {
        return {_mm_castsi128_pd(_mm_set_epi64x(-static_cast<long long>(b[1]), -static_cast<long long>(b[0])))};
    }
    friend SMF_BATCH_INLINE Mask operator&(Mask x, Mask y) { return {_mm_and_pd(x.a, y.a)}; }
    friend SMF_BATCH_INLINE Mask operator|(Mask x, Mask y) { return {_mm_or_pd(x.a, y.a)}; }
    friend SMF_BATCH_INLINE bool all(Mask x) { return _mm_movemask_pd(x.a) == 3; }
};
template <> struct Vec<2> {
    __m128d a;
    Vec() = default;
    SMF_BATCH_INLINE Vec(__m128d x) : a(x) {}
    SMF_BATCH_INLINE Vec(double x) : a(_mm_set1_pd(x)) {}
    static SMF_BATCH_INLINE Vec load(const double *p) { return _mm_load_pd(p); }
    SMF_BATCH_INLINE void store(double *p) const { _mm_store_pd(p, a); }
    friend SMF_BATCH_INLINE Vec operator+(Vec x, Vec y) { return _mm_add_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator-(Vec x, Vec y) { return _mm_sub_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator*(Vec x, Vec y) { return _mm_mul_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator/(Vec x, Vec y) { return _mm_div_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator-(Vec x) { return _mm_xor_pd(x.a, _mm_set1_pd(-0.0)); }
    friend SMF_BATCH_INLINE Mask<2> operator<(Vec x, Vec y) { return {_mm_cmplt_pd(x.a, y.a)}; }
    friend SMF_BATCH_INLINE Mask<2> operator==(Vec x, Vec y) { return {_mm_cmpeq_pd(x.a, y.a)}; }
#if defined(SMF_BATCH_AVX2)
    friend SMF_BATCH_INLINE Vec fma(Vec x, Vec y, Vec z) { return _mm_fmadd_pd(x.a, y.a, z.a); }
    friend SMF_BATCH_INLINE Vec fnma(Vec x, Vec y, Vec z) { return _mm_fnmadd_pd(x.a, y.a, z.a); }
#else
    friend SMF_BATCH_INLINE Vec fma(Vec x, Vec y, Vec z) { return _mm_add_pd(z.a, _mm_mul_pd(x.a, y.a)); }
    friend SMF_BATCH_INLINE Vec fnma(Vec x, Vec y, Vec z) { return _mm_sub_pd(z.a, _mm_mul_pd(x.a, y.a)); }
#endif
    friend SMF_BATCH_INLINE Vec min(Vec x, Vec y) { return _mm_min_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec max(Vec x, Vec y) { return _mm_max_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec abs(Vec x) { return _mm_andnot_pd(_mm_set1_pd(-0.0), x.a); }
    friend SMF_BATCH_INLINE Vec sqrt(Vec x) { return _mm_sqrt_pd(x.a); }
    friend SMF_BATCH_INLINE Vec copysign(Vec x, Vec y) {
        const __m128d s = _mm_set1_pd(-0.0);
        return _mm_or_pd(_mm_andnot_pd(s, x.a), _mm_and_pd(s, y.a));
    }
    friend SMF_BATCH_INLINE Vec select(Mask<2> m, Vec x, Vec y) {
        return _mm_or_pd(_mm_and_pd(m.a, x.a), _mm_andnot_pd(m.a, y.a));
    }
    friend SMF_BATCH_INLINE Vec mantissa(Vec x) {
        const __m128d keep = _mm_castsi128_pd(_mm_set1_epi64x(static_cast<long long>(detail::kMantissaBits)));
        return _mm_or_pd(_mm_and_pd(x.a, keep), _mm_set1_pd(1.0));
    }
    friend SMF_BATCH_INLINE Vec exponent(Vec x) {
        const __m128d e = _mm_castsi128_pd(_mm_srli_epi64(_mm_castpd_si128(x.a), 52));
        return _mm_sub_pd(_mm_or_pd(e, _mm_set1_pd(detail::kTwo52)), _mm_set1_pd(detail::kTwo52 + 1023.0));
    }
    friend SMF_BATCH_INLINE Vec exp2_int(Vec n) {
        const __m128d t = _mm_add_pd(n.a, _mm_set1_pd(detail::kTwo52 + 1023.0));
        return _mm_castsi128_pd(_mm_slli_epi64(_mm_castpd_si128(t), 52));
    }
};
#endif

#if defined(SMF_BATCH_AVX2)
template <> struct Mask<4> {
    __m256d a;
    static SMF_BATCH_INLINE Mask from(const bool *b) {
        return {_mm256_castsi256_pd(_mm256_set_epi64x(-static_cast<long long>(b[3]), -static_cast<long long>(b[2]),
                                                      -static_cast<long long>(b[1]), -static_cast<long long>(b[0])))};
    }
    friend SMF_BATCH_INLINE Mask operator&(Mask x, Mask y) { return {_mm256_and_pd(x.a, y.a)}; }
    friend SMF_BATCH_INLINE Mask operator|(Mask x, Mask y) { return {_mm256_or_pd(x.a, y.a)}; }
    friend SMF_BATCH_INLINE bool all(Mask x) { return _mm256_movemask_pd(x.a) == 15; }
};
template <> struct Vec<4> {
    __m256d a;
    Vec() = default;
    SMF_BATCH_INLINE Vec(__m256d x) : a(x) {}
    SMF_BATCH_INLINE Vec(double x) : a(_mm256_set1_pd(x)) {}
    static SMF_BATCH_INLINE Vec load(const double *p) { return _mm256_load_pd(p); }
    SMF_BATCH_INLINE void store(double *p) const { _mm256_store_pd(p, a); }
    friend SMF_BATCH_INLINE Vec operator+(Vec x, Vec y) { return _mm256_add_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator-(Vec x, Vec y) { return _mm256_sub_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator*(Vec x, Vec y) { return _mm256_mul_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator/(Vec x, Vec y) { return _mm256_div_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator-(Vec x) { return _mm256_xor_pd(x.a, _mm256_set1_pd(-0.0)); }
    friend SMF_BATCH_INLINE Mask<4> operator<(Vec x, Vec y) { return {_mm256_cmp_pd(x.a, y.a, _CMP_LT_OQ)}; }
    friend SMF_BATCH_INLINE Mask<4> operator==(Vec x, Vec y) { return {_mm256_cmp_pd(x.a, y.a, _CMP_EQ_OQ)}; }
    friend SMF_BATCH_INLINE Vec fma(Vec x, Vec y, Vec z) { return _mm256_fmadd_pd(x.a, y.a, z.a); }
    friend SMF_BATCH_INLINE Vec fnma(Vec x, Vec y, Vec z) { return _mm256_fnmadd_pd(x.a, y.a, z.a); }
    friend SMF_BATCH_INLINE Vec min(Vec x, Vec y) { return _mm256_min_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec max(Vec x, Vec y) { return _mm256_max_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec abs(Vec x) { return _mm256_andnot_pd(_mm256_set1_pd(-0.0), x.a); }
    friend SMF_BATCH_INLINE Vec sqrt(Vec x) { return _mm256_sqrt_pd(x.a); }
    friend SMF_BATCH_INLINE Vec copysign(Vec x, Vec y) {
        const __m256d s = _mm256_set1_pd(-0.0);
        return _mm256_or_pd(_mm256_andnot_pd(s, x.a), _mm256_and_pd(s, y.a));
    }
    friend SMF_BATCH_INLINE Vec select(Mask<4> m, Vec x, Vec y) { return _mm256_blendv_pd(y.a, x.a, m.a); }
    friend SMF_BATCH_INLINE Vec mantissa(Vec x) {
        const __m256d keep = _mm256_castsi256_pd(_mm256_set1_epi64x(static_cast<long long>(detail::kMantissaBits)));
        return _mm256_or_pd(_mm256_and_pd(x.a, keep), _mm256_set1_pd(1.0));
    }
    friend SMF_BATCH_INLINE Vec exponent(Vec x) {
        const __m256d e = _mm256_castsi256_pd(_mm256_srli_epi64(_mm256_castpd_si256(x.a), 52));
        return _mm256_sub_pd(_mm256_or_pd(e, _mm256_set1_pd(detail::kTwo52)), _mm256_set1_pd(detail::kTwo52 + 1023.0));
    }
    friend SMF_BATCH_INLINE Vec exp2_int(Vec n) {
        const __m256d t = _mm256_add_pd(n.a, _mm256_set1_pd(detail::kTwo52 + 1023.0));
        return _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_castpd_si256(t), 52));
    }
};
#endif

#if defined(SMF_BATCH_AVX512)
template <> struct Mask<8> {
    __mmask8 a;
    static SMF_BATCH_INLINE Mask from(const bool *b) {
        unsigned r = 0;
        for (int i = 0; i < 8; ++i) r |= static_cast<unsigned>(b[i]) << i;
        return {static_cast<__mmask8>(r)};
    }
    friend SMF_BATCH_INLINE Mask operator&(Mask x, Mask y) { return {static_cast<__mmask8>(x.a & y.a)}; }
    friend SMF_BATCH_INLINE Mask operator|(Mask x, Mask y) { return {static_cast<__mmask8>(x.a | y.a)}; }
    friend SMF_BATCH_INLINE bool all(Mask x) { return x.a == 0xFF; }
};
template <> struct Vec<8> {
    __m512d a;
    Vec() = default;
    SMF_BATCH_INLINE Vec(__m512d x) : a(x) {}
    SMF_BATCH_INLINE Vec(double x) : a(_mm512_set1_pd(x)) {}
    static SMF_BATCH_INLINE Vec load(const double *p) { return _mm512_load_pd(p); }
    SMF_BATCH_INLINE void store(double *p) const { _mm512_store_pd(p, a); }
    friend SMF_BATCH_INLINE Vec operator+(Vec x, Vec y) { return _mm512_add_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator-(Vec x, Vec y) { return _mm512_sub_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator*(Vec x, Vec y) { return _mm512_mul_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator/(Vec x, Vec y) { return _mm512_div_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator-(Vec x) { return _mm512_xor_pd(x.a, _mm512_set1_pd(-0.0)); }
    friend SMF_BATCH_INLINE Mask<8> operator<(Vec x, Vec y) { return {_mm512_cmp_pd_mask(x.a, y.a, _CMP_LT_OQ)}; }
    friend SMF_BATCH_INLINE Mask<8> operator==(Vec x, Vec y) { return {_mm512_cmp_pd_mask(x.a, y.a, _CMP_EQ_OQ)}; }
    friend SMF_BATCH_INLINE Vec fma(Vec x, Vec y, Vec z) { return _mm512_fmadd_pd(x.a, y.a, z.a); }
    friend SMF_BATCH_INLINE Vec fnma(Vec x, Vec y, Vec z) { return _mm512_fnmadd_pd(x.a, y.a, z.a); }
    friend SMF_BATCH_INLINE Vec min(Vec x, Vec y) { return _mm512_min_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec max(Vec x, Vec y) { return _mm512_max_pd(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec abs(Vec x) { return _mm512_andnot_pd(_mm512_set1_pd(-0.0), x.a); }
    friend SMF_BATCH_INLINE Vec sqrt(Vec x) { return _mm512_sqrt_pd(x.a); }
    friend SMF_BATCH_INLINE Vec copysign(Vec x, Vec y) {
        const __m512d s = _mm512_set1_pd(-0.0);
        return _mm512_or_pd(_mm512_andnot_pd(s, x.a), _mm512_and_pd(s, y.a));
    }
    friend SMF_BATCH_INLINE Vec select(Mask<8> m, Vec x, Vec y) { return _mm512_mask_blend_pd(m.a, y.a, x.a); }
    friend SMF_BATCH_INLINE Vec mantissa(Vec x) {
        const __m512d keep = _mm512_castsi512_pd(_mm512_set1_epi64(static_cast<long long>(detail::kMantissaBits)));
        return _mm512_or_pd(_mm512_and_pd(x.a, keep), _mm512_set1_pd(1.0));
    }
    friend SMF_BATCH_INLINE Vec exponent(Vec x) {
        const __m512d e = _mm512_castsi512_pd(_mm512_srli_epi64(_mm512_castpd_si512(x.a), 52));
        return _mm512_sub_pd(_mm512_or_pd(e, _mm512_set1_pd(detail::kTwo52)), _mm512_set1_pd(detail::kTwo52 + 1023.0));
    }
    friend SMF_BATCH_INLINE Vec exp2_int(Vec n) {
        const __m512d t = _mm512_add_pd(n.a, _mm512_set1_pd(detail::kTwo52 + 1023.0));
        return _mm512_castsi512_pd(_mm512_slli_epi64(_mm512_castpd_si512(t), 52));
    }
};
#endif

#if defined(SMF_BATCH_NEON)
template <> struct Mask<2> {
    uint64x2_t a;
    static SMF_BATCH_INLINE Mask from(const bool *b) {
        const std::uint64_t v[2] = {b[0] ? ~std::uint64_t{0} : 0, b[1] ? ~std::uint64_t{0} : 0};
        return {vld1q_u64(v)};
    }
    friend SMF_BATCH_INLINE Mask operator&(Mask x, Mask y) { return {vandq_u64(x.a, y.a)}; }
    friend SMF_BATCH_INLINE Mask operator|(Mask x, Mask y) { return {vorrq_u64(x.a, y.a)}; }
    friend SMF_BATCH_INLINE bool all(Mask x) { return (vgetq_lane_u64(x.a, 0) & vgetq_lane_u64(x.a, 1)) != 0; }
};
template <> struct Vec<2> {
    float64x2_t a;
    Vec() = default;
    SMF_BATCH_INLINE Vec(float64x2_t x) : a(x) {}
    SMF_BATCH_INLINE Vec(double x) : a(vdupq_n_f64(x)) {}
    static SMF_BATCH_INLINE Vec load(const double *p) { return vld1q_f64(p); }
    SMF_BATCH_INLINE void store(double *p) const { vst1q_f64(p, a); }
    friend SMF_BATCH_INLINE Vec operator+(Vec x, Vec y) { return vaddq_f64(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator-(Vec x, Vec y) { return vsubq_f64(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator*(Vec x, Vec y) { return vmulq_f64(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator/(Vec x, Vec y) { return vdivq_f64(x.a, y.a); }
    friend SMF_BATCH_INLINE Vec operator-(Vec x) { return vnegq_f64(x.a); }
    friend SMF_BATCH_INLINE Mask<2> operator<(Vec x, Vec y) { return {vcltq_f64(x.a, y.a)}; }
    friend SMF_BATCH_INLINE Mask<2> operator==(Vec x, Vec y) { return {vceqq_f64(x.a, y.a)}; }
    friend SMF_BATCH_INLINE Vec fma(Vec x, Vec y, Vec z) { return vfmaq_f64(z.a, x.a, y.a); }
    friend SMF_BATCH_INLINE Vec fnma(Vec x, Vec y, Vec z) { return vfmsq_f64(z.a, x.a, y.a); }
    friend SMF_BATCH_INLINE Vec min(Vec x, Vec y) { return vbslq_f64(vcltq_f64(x.a, y.a), x.a, y.a); }
    friend SMF_BATCH_INLINE Vec max(Vec x, Vec y) { return vbslq_f64(vcgtq_f64(x.a, y.a), x.a, y.a); }
    friend SMF_BATCH_INLINE Vec abs(Vec x) { return vabsq_f64(x.a); }
    friend SMF_BATCH_INLINE Vec sqrt(Vec x) { return vsqrtq_f64(x.a); }
    friend SMF_BATCH_INLINE Vec copysign(Vec x, Vec y) {
        return vbslq_f64(vdupq_n_u64(std::uint64_t{1} << 63), y.a, x.a);
    }
    friend SMF_BATCH_INLINE Vec select(Mask<2> m, Vec x, Vec y) { return vbslq_f64(m.a, x.a, y.a); }
    friend SMF_BATCH_INLINE Vec mantissa(Vec x) {
        const uint64x2_t m = vandq_u64(vreinterpretq_u64_f64(x.a), vdupq_n_u64(detail::kMantissaBits));
        return vreinterpretq_f64_u64(vorrq_u64(m, vdupq_n_u64(detail::kOneBits)));
    }
    friend SMF_BATCH_INLINE Vec exponent(Vec x) {
        const uint64x2_t e = vshrq_n_u64(vreinterpretq_u64_f64(x.a), 52);
        return vsubq_f64(vreinterpretq_f64_u64(vorrq_u64(e, vdupq_n_u64(detail::kTwo52Bits))),
                         vdupq_n_f64(detail::kTwo52 + 1023.0));
    }
    friend SMF_BATCH_INLINE Vec exp2_int(Vec n) {
        const float64x2_t t = vaddq_f64(n.a, vdupq_n_f64(detail::kTwo52 + 1023.0));
        return vreinterpretq_f64_u64(vshlq_n_u64(vreinterpretq_u64_f64(t), 52));
    }
};
#endif

#define SMF_BATCH_ASSIGN(op)                                                                              \
    template <int W> SMF_BATCH_INLINE Vec<W> &operator op##=(Vec<W> &a, std::type_identity_t<Vec<W>> b) { \
        return a = a op b;                                                                                \
    }
SMF_BATCH_ASSIGN(+)
SMF_BATCH_ASSIGN(-)
SMF_BATCH_ASSIGN(*)
SMF_BATCH_ASSIGN(/)
#undef SMF_BATCH_ASSIGN

// Keeps MSVC from calling its own vector versions of library functions, whose results differ from the scalar ones.
#if defined(_MSC_VER) && !defined(__clang__)
#define SMF_BATCH_SCALAR_LOOP __pragma(loop(no_vector))
#else
#define SMF_BATCH_SCALAR_LOOP
#endif

/// f once per lane, for functions without a version that runs in all lanes at once.
template <int W, class F> SMF_BATCH_NOINLINE Vec<W> map_lanes(Vec<W> x, F f) {
    alignas(64) double v[W];
    x.store(v);
    SMF_BATCH_SCALAR_LOOP
    for (int w = 0; w < W; ++w) v[w] = f(v[w]);
    return Vec<W>::load(v);
}
template <int W, class F> SMF_BATCH_NOINLINE Vec<W> map_lanes(Vec<W> x, Vec<W> y, F f) {
    alignas(64) double v[W], u[W];
    x.store(v);
    y.store(u);
    SMF_BATCH_SCALAR_LOOP
    for (int w = 0; w < W; ++w) v[w] = f(v[w], u[w]);
    return Vec<W>::load(v);
}

/// The nearest whole number, for |x| < 2^51.
template <int W> SMF_BATCH_INLINE Vec<W> round_small(Vec<W> x) {
    return (x + Vec<W>(detail::kShift)) - Vec<W>(detail::kShift);
}

/// Sine and cosine. The argument is reduced with a three-part pi/2 and the polynomials are those of the Cephes library;
/// lanes with arguments beyond 1e5, infinities and NaN use the C++ library.
template <int W> SMF_BATCH_INLINE void sincos(Vec<W> x, Vec<W> &s, Vec<W> &c) {
    using T = Vec<W>;
    const T j = round_small(x * T(0.63661977236758134308));
    const T r =
        fnma(j, T(5.390302858158119e-15), fnma(j, T(7.54978941586159635336e-8), fnma(j, T(1.57079625129699707031), x)));
    const T z = r * r;
    T p = fma(z, T(1.58962301576546568060e-10), T(-2.50507477628578072866e-8));
    p = fma(z, p, T(2.75573136213857245213e-6));
    p = fma(z, p, T(-1.98412698295895385996e-4));
    p = fma(z, p, T(8.33333333332211858878e-3));
    p = fma(z, p, T(-1.66666666666666307295e-1));
    const T sr = fma(r * z, p, r);
    T q = fma(z, T(-1.13585365213876817300e-11), T(2.08757008419747316778e-9));
    q = fma(z, q, T(-2.75573141792967388112e-7));
    q = fma(z, q, T(2.48015872888517045348e-5));
    q = fma(z, q, T(-1.38888888888730564116e-3));
    q = fma(z, q, T(4.16666666666665929218e-2));
    const T cr = fma(z * z, q, fnma(T(0.5), z, T(1.0)));
    // x = r + (quarter + 4 n) pi/2 with quarter in -2 .. 2.
    const T quarter = fnma(T(4.0), round_small(j * T(0.25)), j), size = abs(quarter);
    const Mask<W> swap = (T(0.5) < size) & (size < T(1.5)), half = T(1.5) < size;
    const T a = select(swap, cr, sr), b = select(swap, sr, cr);
    s = select((quarter < T(-0.5)) | half, -a, a);
    c = select((T(0.5) < quarter) | half, -b, b);
    const Mask<W> in_range = abs(x) < T(1e5);
    if (!all(in_range)) [[unlikely]] {
        s = select(in_range, s, map_lanes(x, [](double v) { return std::sin(v); }));
        c = select(in_range, c, map_lanes(x, [](double v) { return std::cos(v); }));
    }
}
template <int W> SMF_BATCH_INLINE Vec<W> sin(Vec<W> x) {
    Vec<W> s, c;
    sincos(x, s, c);
    return s;
}
template <int W> SMF_BATCH_INLINE Vec<W> cos(Vec<W> x) {
    Vec<W> s, c;
    sincos(x, s, c);
    return c;
}
template <int W> SMF_BATCH_INLINE Vec<W> tan(Vec<W> x) {
    Vec<W> s, c;
    sincos(x, s, c);
    return s / c;
}

/// Arc tangent (Cephes' rational approximation).
template <int W> SMF_BATCH_INLINE Vec<W> atan(Vec<W> x) {
    using T = Vec<W>;
    const T a = abs(x), one = 1.0;
    const Mask<W> big = T(2.41421356237309504880) < a, mid = T(0.66) < a;
    const T r = select(big, T(-1.0) / a, select(mid, (a - one) / (a + one), a));
    const T base = select(big, T(1.57079632679489661923), select(mid, T(0.78539816339744830962), T(0.0)));
    const T rest = select(big, T(6.123233995736765886130e-17), select(mid, T(3.061616997868382943065e-17), T(0.0)));
    const T z = r * r;
    T p = fma(z, T(-8.750608600031904122785e-1), T(-1.615753718733365076637e1));
    p = fma(z, p, T(-7.500855792314704667340e1));
    p = fma(z, p, T(-1.228866684490136173410e2));
    p = fma(z, p, T(-6.485021904942025371773e1));
    T q = z + T(2.485846490142306297962e1);
    q = fma(z, q, T(1.650270098316988542046e2));
    q = fma(z, q, T(4.328810604912902668951e2));
    q = fma(z, q, T(4.853903996359136964868e2));
    q = fma(z, q, T(1.945506571482613964425e2));
    return copysign(base + (fma(r, z * p / q, r) + rest), x);
}
/// Angle of the point (x, y). Zero for x = y = 0.
template <int W> SMF_BATCH_INLINE Vec<W> atan2(Vec<W> y, Vec<W> x) {
    using T = Vec<W>;
    const T a = abs(y), b = abs(x);
    const Mask<W> steep = b < a;
    const T t = atan(select(steep, b, a) / max(select(steep, a, b), T(std::numeric_limits<double>::min())));
    const T u = select(steep, (T(1.57079632679489661923) - t) + T(6.123233995736765886130e-17), t);
    return copysign(select(x < T(0.0), (T(3.14159265358979323846) - u) + T(1.224646799147353177226e-16), u), y);
}

/// Exponential function (Cephes' rational approximation).
template <int W> SMF_BATCH_INLINE Vec<W> exp(Vec<W> x0) {
    using T = Vec<W>;
    const T x = max(T(-760.0), min(T(760.0), x0)); // NaN stays
    const T n = round_small(x * T(1.4426950408889634073599));
    const T r = fnma(n, T(1.42860682030941723212e-6), fnma(n, T(6.93145751953125e-1), x)), z = r * r;
    const T p =
        r * fma(z, fma(z, T(1.26177193074810590878e-4), T(3.02994407707441961300e-2)), T(9.99999999999999999910e-1));
    const T q =
        fma(z, fma(z, fma(z, T(3.00198505138664455042e-6), T(2.52448340349684104192e-3)), T(2.27265548208155028766e-1)),
            T(2.0));
    const T y = fma(T(2.0), p / (q - p), T(1.0));
    const T half = round_small(n * T(0.5)); // in two steps, so that the result can be subnormal
    return (y * exp2_int(half)) * exp2_int(n - half);
}

/// Natural logarithm (Cephes' rational approximation).
template <int W> SMF_BATCH_INLINE Vec<W> log(Vec<W> x) {
    using T = Vec<W>;
    const T one = 1.0, tiny = std::numeric_limits<double>::min(), inf = std::numeric_limits<double>::infinity();
    const Mask<W> sub = x < tiny;
    const T v = select(sub, x * T(18014398509481984.0), x); // 2^54
    T m = mantissa(v), e = exponent(v) - select(sub, T(54.0), T(0.0));
    const Mask<W> upper = T(1.41421356237309504880) < m;
    m = select(upper, m * T(0.5), m) - one;
    e = select(upper, e + one, e);
    const T z = m * m;
    T p = fma(m, T(1.01875663804580931796e-4), T(4.97494994976747001425e-1));
    p = fma(m, p, T(4.70579119878881725854e0));
    p = fma(m, p, T(1.44989225341610930846e1));
    p = fma(m, p, T(1.79368678507819816313e1));
    p = fma(m, p, T(7.70838733755885391666e0));
    T q = m + T(1.12873587189167450590e1);
    q = fma(m, q, T(4.52279145837532221105e1));
    q = fma(m, q, T(8.29875266912776603211e1));
    q = fma(m, q, T(7.11544750618563894466e1));
    q = fma(m, q, T(2.31251620126765340583e1));
    T y = m * (z * p / q);
    y = fnma(e, T(2.121944400546905827679e-4), y);
    y = fnma(T(0.5), z, y);
    const T r = fma(e, T(0.693359375), m + y);
    const T edge =
        select(x < T(0.0), T(std::numeric_limits<double>::quiet_NaN()), select(x < tiny, -inf, x)); // unless x > 0
    return select((T(0.0) < x) & (x < inf), r, select(T(0.0) < x, x, edge));
}

#define SMF_BATCH_PER_LANE(fn)                                    \
    template <int W> inline Vec<W> fn(Vec<W> x) {                 \
        return map_lanes(x, [](double v) { return std::fn(v); }); \
    }
SMF_BATCH_PER_LANE(asin)
SMF_BATCH_PER_LANE(acos)
SMF_BATCH_PER_LANE(sinh)
SMF_BATCH_PER_LANE(cosh)
SMF_BATCH_PER_LANE(tanh)
SMF_BATCH_PER_LANE(asinh)
SMF_BATCH_PER_LANE(acosh)
SMF_BATCH_PER_LANE(atanh)
SMF_BATCH_PER_LANE(expm1)
SMF_BATCH_PER_LANE(log1p)
#undef SMF_BATCH_PER_LANE
template <int W> inline Vec<W> pow(Vec<W> x, Vec<W> y) {
    return map_lanes(x, y, [](double a, double b) { return std::pow(a, b); });
}
template <int W> inline Vec<W> pow(Vec<W> x, double y) { return pow(x, Vec<W>(y)); }
template <int W> inline Vec<W> hypot(Vec<W> x, Vec<W> y) {
    return map_lanes(x, y, [](double a, double b) { return std::hypot(a, b); });
}

SMF_BATCH_ISA_END
} // namespace smf::batch
SMF_BATCH_TARGET_END
