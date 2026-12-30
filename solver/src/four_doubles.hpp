#pragma once
// Four doubles at once for the copies of small fronts, which are too short for
// a library call each: one AVX2 vector in a build that has it, else two of
// SSE2, which every x86-64 processor has. SMF_FOUR_DOUBLES is 0 elsewhere.

#if defined(__AVX2__)
#define SMF_FOUR_DOUBLES 1
#include <immintrin.h>
#elif defined(__SSE2__) || (defined(_M_X64) && !defined(_M_ARM64EC))
#define SMF_FOUR_DOUBLES 1
#include <emmintrin.h>
#else
#define SMF_FOUR_DOUBLES 0
#endif

#if SMF_FOUR_DOUBLES

// load, store and the masks: on a boundary of 32 bytes.
namespace smf::four {

#if defined(__AVX2__)

using Doubles = __m256d;
inline Doubles zeros() { return _mm256_setzero_pd(); }
inline Doubles load(const double *p) { return _mm256_load_pd(p); }
inline Doubles loadu(const double *p) { return _mm256_loadu_pd(p); }
inline void store(double *p, Doubles v) { _mm256_store_pd(p, v); }
inline void storeu(double *p, Doubles v) { _mm256_storeu_pd(p, v); }
/// v where the mask is all ones, zero where it is zero.
inline Doubles masked(const long long *mask, Doubles v) {
  return _mm256_and_pd(_mm256_castsi256_pd(_mm256_load_si256(reinterpret_cast<const __m256i *>(mask))), v);
}

#else

struct Doubles {
  __m128d lo, hi;
};
inline Doubles zeros() { return {_mm_setzero_pd(), _mm_setzero_pd()}; }
inline Doubles load(const double *p) { return {_mm_load_pd(p), _mm_load_pd(p + 2)}; }
inline Doubles loadu(const double *p) { return {_mm_loadu_pd(p), _mm_loadu_pd(p + 2)}; }
inline void store(double *p, const Doubles &v) {
  _mm_store_pd(p, v.lo);
  _mm_store_pd(p + 2, v.hi);
}
inline void storeu(double *p, const Doubles &v) {
  _mm_storeu_pd(p, v.lo);
  _mm_storeu_pd(p + 2, v.hi);
}
inline Doubles masked(const long long *mask, const Doubles &v) {
  const __m128i *const m = reinterpret_cast<const __m128i *>(mask);
  return {_mm_and_pd(_mm_castsi128_pd(_mm_load_si128(m)), v.lo),
          _mm_and_pd(_mm_castsi128_pd(_mm_load_si128(m + 1)), v.hi)};
}

#endif

} // namespace smf::four

#endif // SMF_FOUR_DOUBLES
