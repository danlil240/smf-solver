#pragma once
// One front of a triangular solve with one right-hand side, for the fronts of
// a few to a few dozen pivots that KKT trees consist of (indefinite factor:
// L11 unit lower, D^-1 from FactorKeep::dinv). The front's rows below its
// pivots are updated in place in x; `io` says where the pivots' values come
// from and go to: take(r) and give(r, v) for row r.
//
// A front of up to 4 pivots keeps its pivot values in registers and goes over
// its extended rows once, four rows at a time with all pivots' columns; a
// wider one gathers its rows once and takes its columns four at a time. The
// loops have no scalar remainder: the last vector of a front, 1 to 4 rows, is
// loaded with a mask, and its unused lanes repeat the front's last row. The
// lengths of these fronts change from one to the next, so a remainder loop
// costs a branch miss each, as much as the arithmetic.
//
// Nothing outside the front's own rows and entries is read or written:
// fronts of other subtrees may run at the same time.
//
// There is no version without AVX2. A library that chooses its kernels at run
// time (kernel_isa.hpp) holds these too: a function that calls them stands
// between SMF_AVX2_BEGIN and SMF_AVX2_END and runs only when
// front_kernels_supported() says so.

#include "kernel_isa.hpp"
#include "smf/factor_posdef.hpp"
#include "smf/types.hpp"
#include "smf/workspace.hpp"
#include <cstddef>
#include <vector>

#if SMF_KERNEL_VARIANTS || (defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER)))
#define SMF_SOLVE_KERNELS 1
#include <immintrin.h>
#else
#define SMF_SOLVE_KERNELS 0
#endif

namespace smf {

/// True when these kernels can take this factor: indefinite, D^-1 precomputed
/// for every pivot, no cached inverses of the pivot blocks, and AVX2 and FMA in
/// the build or, chosen at run time, in the processor.
bool front_kernels_supported(const FactorKeep &fkeep, int n);

SMF_AVX2_BEGIN
/// x := L^-T D^-1 L^-1 x, x in elimination order, on this thread. Needs
/// front_kernels_supported().
void solve_in_order(const FactorKeep &fkeep, double *x, SolveWorkspace &ws);
SMF_AVX2_END

} // namespace smf

#if SMF_SOLVE_KERNELS

namespace smf::solve_kernels {

#if defined(_MSC_VER)
#define SMF_SOLVE_INLINE __forceinline
#else
#define SMF_SOLVE_INLINE inline __attribute__((always_inline))
#endif

// Entries the gathered-row buffer needs past a front's rows.
inline constexpr std::size_t kPad = 8;

// That buffer for a front of f rows.
inline double *scratch(std::vector<double> &v, int f) {
  const std::size_t need = static_cast<std::size_t>(f) + kPad;
  if (v.size() < need) v.resize(need);
  return v.data();
}

} // namespace smf::solve_kernels

SMF_AVX2_BEGIN
namespace smf::solve_kernels {

alignas(32) inline constexpr long long kMaskTable[8] = {-1, -1, -1, -1, 0, 0, 0, 0};

// The first r of four lanes, r = 1 to 4.
SMF_SOLVE_INLINE __m256i lanes(int r) {
  return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kMaskTable + 4 - r));
}

struct Rows4 {
  std::ptrdiff_t a, b, c, d;
};
SMF_SOLVE_INLINE Rows4 rows4(const Int *r) { return {r[0], r[1], r[2], r[3]}; }
// The last r = 1 to 4 rows of a list; lanes past them repeat the last one.
SMF_SOLVE_INLINE Rows4 last_rows(const Int *rows, int r) {
  return {rows[0], rows[r > 1 ? 1 : 0], rows[r > 2 ? 2 : r - 1], rows[r - 1]};
}

SMF_SOLVE_INLINE __m256d gather(const double *x, const Rows4 &r) {
  const __m128d lo = _mm_loadh_pd(_mm_load_sd(x + r.a), x + r.b);
  const __m128d hi = _mm_loadh_pd(_mm_load_sd(x + r.c), x + r.d);
  return _mm256_insertf128_pd(_mm256_castpd128_pd256(lo), hi, 1);
}
// From the last lane to the first: of last_rows' repeated row the lane that
// holds its result is stored last.
SMF_SOLVE_INLINE void scatter(double *x, const Rows4 &r, __m256d v) {
  const __m128d hi = _mm256_extractf128_pd(v, 1), lo = _mm256_castpd256_pd128(v);
  _mm_storeh_pd(x + r.d, hi);
  _mm_storel_pd(x + r.c, hi);
  _mm_storeh_pd(x + r.b, lo);
  _mm_storel_pd(x + r.a, lo);
}

// a - b c
SMF_SOLVE_INLINE double fnma(double a, double b, double c) {
  return _mm_cvtsd_f64(_mm_fnmadd_sd(_mm_set_sd(b), _mm_set_sd(c), _mm_set_sd(a)));
}

SMF_SOLVE_INLINE __m256d sums(const __m256d (&a)[4]) {
  const __m256d h01 = _mm256_hadd_pd(a[0], a[1]), h23 = _mm256_hadd_pd(a[2], a[3]);
  return _mm256_add_pd(_mm256_permute2f128_pd(h01, h23, 0x20), _mm256_permute2f128_pd(h01, h23, 0x31));
}

// D^-1 v for a front's p pivots (FactorKeep::dinv) without a branch on the
// pivots' kinds: entry 1 couples a pivot to the next one, and is zero for a
// 1x1 pivot and for the second one of a 2x2 block.
SMF_SOLVE_INLINE void apply_dinv(double *v, int p, const double *d) {
  double before = 0.0, coupling = 0.0;
  for (int c = 0; c + 1 < p; ++c, d += 3) {
    const double u = v[c];
    v[c] = d[0] * u + d[1] * v[c + 1] + coupling * before;
    before = u;
    coupling = d[1];
  }
  v[p - 1] = d[0] * v[p - 1] + coupling * before;
}

// L^-1, P = 1 to 4 pivots, f rows.
template <int P, class Io>
SMF_SOLVE_INLINE void forward_narrow(const double *L, std::ptrdiff_t f, const Int *rows, double *x, const Io &io) {
  double v[P];
  for (int j = 0; j < P; ++j) {
    v[j] = io.take(rows[j]);
    for (int i = 0; i < j; ++i) v[j] = fnma(v[j], L[i * f + j], v[i]);
    io.give(rows[j], v[j]);
  }
  int q = static_cast<int>(f) - P;
  if (q <= 0) return;
  __m256d b[P];
  for (int j = 0; j < P; ++j) b[j] = _mm256_set1_pd(v[j]);
  const double *l = L + P;
  const Int *r = rows + P;
  for (; q > 4; q -= 4, l += 4, r += 4) {
    const Rows4 at = rows4(r);
    __m256d w = gather(x, at);
    for (int j = 0; j < P; ++j) w = _mm256_fnmadd_pd(_mm256_loadu_pd(l + j * f), b[j], w);
    scatter(x, at, w);
  }
  const Rows4 at = last_rows(r, q);
  const __m256i m = lanes(q);
  __m256d w = gather(x, at);
  for (int j = 0; j < P; ++j) w = _mm256_fnmadd_pd(_mm256_maskload_pd(l + j * f, m), b[j], w);
  scatter(x, at, w);
}

// D^-1 L^-T, P = 1 to 4 pivots.
template <int P, class Io>
SMF_SOLVE_INLINE void backward_narrow(const double *L, std::ptrdiff_t f, const Int *rows, const double *dinv,
                                      const double *x, const Io &io) {
  double v[P];
  for (int j = 0; j < P; ++j) v[j] = io.take(rows[j]);
  apply_dinv(v, P, dinv);
  int q = static_cast<int>(f) - P;
  if (q > 0) {
    __m256d a[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
    const double *l = L + P;
    const Int *r = rows + P;
    for (; q > 4; q -= 4, l += 4, r += 4) {
      const __m256d w = gather(x, rows4(r));
      for (int j = 0; j < P; ++j) a[j] = _mm256_fmadd_pd(_mm256_loadu_pd(l + j * f), w, a[j]);
    }
    const __m256i m = lanes(q);
    const __m256d w = gather(x, last_rows(r, q));
    for (int j = 0; j < P; ++j) a[j] = _mm256_fmadd_pd(_mm256_maskload_pd(l + j * f, m), w, a[j]);
    alignas(32) double s[4];
    _mm256_store_pd(s, sums(a));
    for (int j = 0; j < P; ++j) v[j] -= s[j];
  }
  for (int j = P - 1; j >= 0; --j) {
    for (int i = j + 1; i < P; ++i) v[j] = fnma(v[j], L[j * f + i], v[i]);
    io.give(rows[j], v[j]);
  }
}

// Distance, in bytes, at which the wide kernels fetch the factor in the
// direction of their pass.
inline constexpr std::ptrdiff_t kAhead = 4096;

// w[0, m) -= l b for C columns; whole vectors, so up to 3 entries past m are
// rewritten unchanged.
template <int C, bool Far>
SMF_SOLVE_INLINE void sub_columns(const double *l, std::ptrdiff_t f, double *w, int m, const double *v) {
  __m256d b[C];
  for (int j = 0; j < C; ++j) b[j] = _mm256_set1_pd(v[j]);
  for (; m > 8; m -= 8, l += 8, w += 8) {
    __m256d t = _mm256_loadu_pd(w), u = _mm256_loadu_pd(w + 4);
    for (int j = 0; j < C; ++j) {
      t = _mm256_fnmadd_pd(_mm256_loadu_pd(l + j * f), b[j], t);
      u = _mm256_fnmadd_pd(_mm256_loadu_pd(l + j * f + 4), b[j], u);
      if constexpr (Far) _mm_prefetch(reinterpret_cast<const char *>(l + j * f) + kAhead, _MM_HINT_T0);
    }
    _mm256_storeu_pd(w, t);
    _mm256_storeu_pd(w + 4, u);
  }
  for (; m > 4; m -= 4, l += 4, w += 4) {
    __m256d t = _mm256_loadu_pd(w);
    for (int j = 0; j < C; ++j) t = _mm256_fnmadd_pd(_mm256_loadu_pd(l + j * f), b[j], t);
    _mm256_storeu_pd(w, t);
  }
  if (m <= 0) return;
  const __m256i mask = lanes(m);
  __m256d t = _mm256_loadu_pd(w);
  for (int j = 0; j < C; ++j) t = _mm256_fnmadd_pd(_mm256_maskload_pd(l + j * f, mask), b[j], t);
  _mm256_storeu_pd(w, t);
}

// v[0, C) -= l^T w for C columns of m entries.
template <int C, bool Far>
SMF_SOLVE_INLINE void sub_products(const double *l, std::ptrdiff_t f, const double *w, int m, double *v) {
  if (m <= 0) return;
  __m256d a[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
  if (m > 8) {
    __m256d c[C];
    for (int j = 0; j < C; ++j) c[j] = _mm256_setzero_pd();
    for (; m > 8; m -= 8, l += 8, w += 8) {
      const __m256d t = _mm256_loadu_pd(w), u = _mm256_loadu_pd(w + 4);
      for (int j = 0; j < C; ++j) {
        a[j] = _mm256_fmadd_pd(_mm256_loadu_pd(l + j * f), t, a[j]);
        c[j] = _mm256_fmadd_pd(_mm256_loadu_pd(l + j * f + 4), u, c[j]);
        if constexpr (Far) _mm_prefetch(reinterpret_cast<const char *>(l + j * f) - kAhead, _MM_HINT_T0);
      }
    }
    for (int j = 0; j < C; ++j) a[j] = _mm256_add_pd(a[j], c[j]);
  }
  for (; m > 4; m -= 4, l += 4, w += 4) {
    const __m256d t = _mm256_loadu_pd(w);
    for (int j = 0; j < C; ++j) a[j] = _mm256_fmadd_pd(_mm256_loadu_pd(l + j * f), t, a[j]);
  }
  // Of w too only the m entries: past them it has what an earlier front or
  // solve left, and zero times a value that is not finite is not zero.
  const __m256i mask = lanes(m);
  const __m256d t = _mm256_maskload_pd(w, mask);
  for (int j = 0; j < C; ++j) a[j] = _mm256_fmadd_pd(_mm256_maskload_pd(l + j * f, mask), t, a[j]);
  alignas(32) double s[4];
  _mm256_store_pd(s, sums(a));
  for (int j = 0; j < C; ++j) v[j] -= s[j];
}

// The C pivots at T (diagonal block T, m rows below them) of L^-1 on w.
template <int C, bool Far>
SMF_SOLVE_INLINE void forward_columns(const double *T, std::ptrdiff_t f, double *w, int m) {
  for (int j = 1; j < C; ++j)
    for (int i = 0; i < j; ++i) w[j] = fnma(w[j], T[i * f + j], w[i]);
  sub_columns<C, Far>(T + C, f, w + C, m, w);
}
template <int C, bool Far>
SMF_SOLVE_INLINE void backward_columns(const double *T, std::ptrdiff_t f, double *w, int m) {
  sub_products<C, Far>(T + C, f, w + C, m, w);
  for (int j = C - 1; j >= 0; --j)
    for (int i = C - 1; i > j; --i) w[j] = fnma(w[j], T[j * f + i], w[i]);
}

SMF_SOLVE_INLINE void gather_rows(const double *x, const Int *rows, int f, double *w) {
  for (; f > 4; f -= 4, rows += 4, w += 4) _mm256_storeu_pd(w, gather(x, rows4(rows)));
  _mm256_storeu_pd(w, gather(x, last_rows(rows, f)));
}
SMF_SOLVE_INLINE void scatter_rows(const double *w, const Int *rows, int f, double *x) {
  for (; f > 4; f -= 4, rows += 4, w += 4) scatter(x, rows4(rows), _mm256_loadu_pd(w));
  scatter(x, last_rows(rows, f), _mm256_loadu_pd(w));
}

// w: f + kPad entries of scratch.
template <class Io>
inline void forward_wide(const double *L, std::ptrdiff_t f, int p, const Int *rows, double *x, double *w,
                         const Io &io) {
  const int rows_f = static_cast<int>(f);
  if (rows_f > p) gather_rows(x, rows + p, rows_f - p, w + p);
  for (int j = 0; j < p; ++j) w[j] = io.take(rows[j]);
  int j = 0;
  for (; j + 4 <= p; j += 4) forward_columns<4, true>(L + j * f + j, f, w + j, rows_f - j - 4);
  const double *T = L + j * f + j;
  switch (p - j) {
  case 1: forward_columns<1, false>(T, f, w + j, rows_f - j - 1); break;
  case 2: forward_columns<2, false>(T, f, w + j, rows_f - j - 2); break;
  case 3: forward_columns<3, false>(T, f, w + j, rows_f - j - 3); break;
  default: break;
  }
  for (j = 0; j < p; ++j) io.give(rows[j], w[j]);
  if (rows_f > p) scatter_rows(w + p, rows + p, rows_f - p, x);
}
template <class Io>
inline void backward_wide(const double *L, std::ptrdiff_t f, int p, const Int *rows, const double *dinv,
                          const double *x, double *w, const Io &io) {
  const int rows_f = static_cast<int>(f);
  if (rows_f > p) gather_rows(x, rows + p, rows_f - p, w + p);
  for (int j = 0; j < p; ++j) w[j] = io.take(rows[j]);
  apply_dinv(w, p, dinv);
  int j = p & ~3;
  const double *T = L + j * f + j;
  switch (p - j) {
  case 1: backward_columns<1, false>(T, f, w + j, rows_f - j - 1); break;
  case 2: backward_columns<2, false>(T, f, w + j, rows_f - j - 2); break;
  case 3: backward_columns<3, false>(T, f, w + j, rows_f - j - 3); break;
  default: break;
  }
  for (j -= 4; j >= 0; j -= 4) backward_columns<4, true>(L + j * f + j, f, w + j, rows_f - j - 4);
  for (j = 0; j < p; ++j) io.give(rows[j], w[j]);
}

// Pivots' values from and to the vector the front updates.
struct InPlace {
  double *x;
  double take(Int r) const { return x[r]; }
  void give(Int r, double v) const { x[r] = v; }
};

// L^-1 of one front.
template <class Io>
inline void forward(const double *L, int p, int f, const Int *rows, double *x, double *w, const Io &io) {
  switch (p) {
  case 1: forward_narrow<1>(L, f, rows, x, io); break;
  case 2: forward_narrow<2>(L, f, rows, x, io); break;
  case 3: forward_narrow<3>(L, f, rows, x, io); break;
  case 4: forward_narrow<4>(L, f, rows, x, io); break;
  default: forward_wide(L, f, p, rows, x, w, io);
  }
}
// L^-T D^-1 of one front.
template <class Io>
inline void backward(const double *L, int p, int f, const Int *rows, const double *dinv, const double *x, double *w,
                     const Io &io) {
  switch (p) {
  case 1: backward_narrow<1>(L, f, rows, dinv, x, io); break;
  case 2: backward_narrow<2>(L, f, rows, dinv, x, io); break;
  case 3: backward_narrow<3>(L, f, rows, dinv, x, io); break;
  case 4: backward_narrow<4>(L, f, rows, dinv, x, io); break;
  default: backward_wide(L, f, p, rows, dinv, x, w, io);
  }
}

#undef SMF_SOLVE_INLINE

} // namespace smf::solve_kernels
SMF_AVX2_END

#endif // SMF_SOLVE_KERNELS
