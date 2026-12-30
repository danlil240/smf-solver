#include "smf/ldlt_kernel.hpp"
#include "smf/blas_thread_guard.hpp"
#include "smf/dense_kernel.hpp"

#include "kernel_isa.hpp"
#include "parallel/tile_tasks.hpp"
#include "phase_trace.hpp"

#include <chrono>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

// ldlt_kernel_avx2.cpp compiles this file again with SMF_KERNEL_AVX2_COPY where the library holds the kernels for two
// instruction sets (kernel_isa.hpp). Both copies give the same factor, bit for bit.
#if SMF_KERNEL_VARIANTS && defined(SMF_KERNEL_AVX2_COPY)
#define SMF_KERNEL_NAMESPACE avx2
#define SMF_KERNEL_AVX2 1
#elif SMF_KERNEL_VARIANTS
#define SMF_KERNEL_NAMESPACE baseline
#define SMF_KERNEL_AVX2 0
#elif defined(__AVX2__)
#define SMF_KERNEL_AVX2 1
#else
#define SMF_KERNEL_AVX2 0
#endif

#if SMF_KERNEL_AVX2
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#if SMF_KERNEL_AVX2
SMF_AVX2_BEGIN
#endif

namespace smf {
#if SMF_KERNEL_VARIANTS
namespace SMF_KERNEL_NAMESPACE {
#endif

namespace {

// Partition columns [0, m) whose column j has height M - j (M >= m > 0) into
// up to max_strips equal-area column strips.
inline int equal_area_strips(int m, int M, int max_strips, int bounds[65]) noexcept {
    const int nstrips = std::min({max_strips, 64, std::max(1, m / 8)});
    bounds[0] = 0;
    if (nstrips <= 1) {
        bounds[1] = m;
        return 1;
    }
    const double Md = static_cast<double>(M) + 0.5;
    const double total = static_cast<double>(m) * static_cast<double>(M) -
                         0.5 * static_cast<double>(m) * static_cast<double>(m - 1);
    const double Md2 = Md * Md;
    for (int b = 1; b < nstrips; ++b) {
        const double target = total * static_cast<double>(b) / static_cast<double>(nstrips);
        const double disc = std::max(0.0, Md2 - 2.0 * target);
        int c = static_cast<int>(Md - std::sqrt(disc) + 0.5);
        c = std::clamp(c, bounds[b - 1] + 1, m - (nstrips - b));
        bounds[b] = c;
    }
    bounds[nstrips] = m;
    return nstrips;
}

#if defined(_OPENMP)
// Runs strips [0, nstrips) on the current OpenMP team; call it inside the
// parallel region. The team can be smaller than the num_threads(nstrips)
// request (a nested region with nesting off, OMP_DYNAMIC, a thread limit), so
// each thread takes every team-size-th strip: none is skipped.
template <class Fn> inline void run_team_strips(int nstrips, const Fn &fn) {
    const int nth = omp_get_num_threads();
    for (int s = omp_get_thread_num(); s < nstrips; s += nth) fn(s);
}
#endif

// std::max({a, b, c}) without the initializer_list (MSVC lowers that to a
// vectorized max_element call): same result, NaN handling included.
inline double max3(double a, double b, double c) noexcept {
    double m = a;
    if (m < b) m = b;
    if (m < c) m = c;
    return m;
}

struct PivotChoice {
    int kind = 0; // 0 = none, 1 = 1x1 at a, 2 = 2x2 at (a, b)
    int a = -1;
    int b = -1;
};

// Weak 1x1 pivots: see kWeakPivotRatio (ldlt_kernel.hpp).

// Element (i, j) of the symmetric front from its lower-triangle storage.
inline double sym_at(const double *F, std::size_t ld, int i, int j) noexcept {
    return (i >= j) ? F[static_cast<std::size_t>(j) * ld + i]
                    : F[static_cast<std::size_t>(i) * ld + j];
}

// Largest |x[i]| of i in [0, n), 0 if there is none; NaNs are skipped.
inline double abs_max(const double *x, int n) noexcept {
#if SMF_KERNEL_AVX2
    if (n >= 4) {
        const __m256d sign = _mm256_set1_pd(-0.0);
        __m256d v0 = _mm256_setzero_pd();
        __m256d v1 = _mm256_setzero_pd();
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            v0 = _mm256_max_pd(_mm256_andnot_pd(sign, _mm256_loadu_pd(x + i)), v0);
            v1 = _mm256_max_pd(_mm256_andnot_pd(sign, _mm256_loadu_pd(x + i + 4)), v1);
        }
        if (i + 4 <= n) v0 = _mm256_max_pd(_mm256_andnot_pd(sign, _mm256_loadu_pd(x + i)), v0);
        // The last four, some of them a second time.
        v1 = _mm256_max_pd(_mm256_andnot_pd(sign, _mm256_loadu_pd(x + n - 4)), v1);
        v0 = _mm256_max_pd(v0, v1);
        const __m128d h = _mm_max_pd(_mm256_castpd256_pd128(v0), _mm256_extractf128_pd(v0, 1));
        return _mm_cvtsd_f64(_mm_max_sd(_mm_unpackhi_pd(h, h), h));
    }
#endif
    double m = 0.0;
    for (int i = 0; i < n; ++i) m = std::max(m, std::abs(x[i]));
    return m;
}

#if SMF_KERNEL_AVX2
// All ones in the elements [r & 3, 4): the rows of an aligned 4-row block
// from row r on.
inline __m256d rows_from(int r) noexcept {
    alignas(32) static constexpr std::int64_t kMask[8] = {0, 0, 0, 0, -1, -1, -1, -1};
    return _mm256_castsi256_pd(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kMask + 4 - (r & 3))));
}
#endif

// Largest |col[i]| of the rows [r0, f) of a front column. LD > 0: the
// small-front layout, whose padding rows are zero.
template <int LD>
inline double col_abs_max(const double *col, int r0, int f) noexcept {
#if SMF_KERNEL_AVX2
    if constexpr (LD > 0) {
        if (r0 >= f) return 0.0;
        const __m256d sign = _mm256_set1_pd(-0.0);
        int i = r0 & ~3;
        __m256d v = _mm256_max_pd(
            _mm256_and_pd(_mm256_andnot_pd(sign, _mm256_load_pd(col + i)), rows_from(r0)),
            _mm256_setzero_pd());
        for (i += 4; i < f; i += 4)
            v = _mm256_max_pd(_mm256_andnot_pd(sign, _mm256_load_pd(col + i)), v);
        const __m128d h = _mm_max_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
        return _mm_cvtsd_f64(_mm_max_sd(_mm_unpackhi_pd(h, h), h));
    }
#endif
    return abs_max(col + r0, f - r0);
}

// The largest entry seen, its first index, and the largest of the others.
struct TopTwo {
    double m1 = 0.0;
    double m2 = 0.0;
    int r = -1;
    void add(double v, int i) noexcept {
        const bool gt = v > m1;
        const double second = v > m2 ? v : m2;
        m2 = gt ? m1 : second;
        r = gt ? i : r;
        m1 = gt ? v : m1;
    }
    // |col[i]| of the rows [i0, i1).
    void add_rows(const double *col, int i0, int i1) noexcept {
        constexpr int kScalar = 12;
        if (i1 - i0 <= kScalar) {
            for (int i = i0; i < i1; ++i) add(std::abs(col[i]), i);
            return;
        }
        const double top = abs_max(col + i0, i1 - i0);
        if (!(top > m1)) {
            m2 = std::max(m2, top);
            return;
        }
        int i = i0;
        while (std::abs(col[i]) != top) ++i;
        m2 = std::max(m1, std::max(abs_max(col + i0, i - i0), abs_max(col + i + 1, i1 - i - 1)));
        m1 = top;
        r = i;
    }
};

// A 2x2 pivot block scaled by its largest entry s: [a b; b c] and its
// determinant, as the threshold test computes them and the inertia count and
// the elimination use them again.
struct ScaledBlock {
    double s, a, b, c, det;
};

// Threshold test of the 2x2 pivot [d00 d10; d10 d11]: a scaled determinant
// above small_pivot and the growth bound u * max(|D^-1| * off-diagonal
// maxima) <= |det|. off0 and off1 are the largest entries of its two columns
// outside the block.
//
// On success, `growth` receives the pivot's growth bound
// max(bound0, bound1) / |det|: the largest entry it can put into L relative
// to the off-diagonal entries, comparable to a 1x1's max|a(i, c)| / |a_cc|.
inline bool two_by_two_ok(double d00, double d10, double d11, double off0, double off1,
                          const LdltKernelParams &prm, ScaledBlock &sb, double &growth) noexcept {
    sb.s = max3(std::abs(d00), std::abs(d10), std::abs(d11));
    if (!(sb.s >= prm.eff_small) || !is_finite_fast(sb.s)) return false;
    sb.a = d00 / sb.s;
    sb.b = d10 / sb.s;
    sb.c = d11 / sb.s;
    sb.det = sb.a * sb.c - sb.b * sb.b;
    if (!(std::abs(sb.det) > prm.small_pivot)) return false;
    growth = 0.0;
    if (off0 > 0.0 || off1 > 0.0) {
        const double bound0 = (std::abs(sb.c) * off0 + std::abs(sb.b) * off1) / sb.s;
        const double bound1 = (std::abs(sb.b) * off0 + std::abs(sb.a) * off1) / sb.s;
        const double bound = std::max(bound0, bound1);
        if (prm.u * bound > std::abs(sb.det)) return false;
        growth = bound / std::abs(sb.det);
    }
    return true;
}

// Candidates that select_pivot still tries once it holds a pivot whose growth
// is above prm.pivot_search_growth: a panel's width, and a bound on the work
// where the candidates are all remaining columns of a front.
constexpr int kPivotSearchTries = 32;

// Threshold pivot selection over candidates [k, limit). Partners for the
// secondary 1x1 / 2x2 tests must also lie in [k, limit) so that every column
// touched by the chosen pivot is up to date. LD > 0: the small-front layout.
// `sb` receives the scaled block of a 2x2 choice.
//
// The first pivot that passes the test on u is taken if its growth is at most
// prm.pivot_search_growth. At a small u (IPOPT's 1e-8 and 1e-6) that test
// admits growth up to 1/u, and a chain of such pivots leaves a factor too
// inaccurate for refinement, so the search then goes on and takes the pivot
// of least growth. A tiny column's 2x2 (below) is taken at once.
template <int LD = 0>
PivotChoice select_pivot(const double *F, std::size_t ld, int f, int k, int num_elig,
                         int limit, const LdltKernelParams &prm, ScaledBlock &sb) noexcept {
    const std::size_t sf = LD > 0 ? static_cast<std::size_t>(LD) : ld;
    if (prm.posdef) {
        const double d = F[static_cast<std::size_t>(k) * sf + k];
        if (d > 0.0 && d <= std::numeric_limits<double>::max()) return {1, k, -1};
        return {};
    }
    if (prm.min_abs_pivot > 0.0) {
        // In order, no search: column k or nothing (then the static path).
        const double d = F[static_cast<std::size_t>(k) * sf + k];
        if (is_finite_fast(d) && std::abs(d) >= prm.min_abs_pivot) return {1, k, -1};
        return {};
    }
    const bool search = prm.pivot_search_growth > 0.0 && prm.u * prm.pivot_search_growth < 1.0;
    PivotChoice best{};
    ScaledBlock best_sb{};
    double best_growth = std::numeric_limits<double>::infinity();
    // Keeps the pivot of least growth; true if it can be taken at once.
    const auto offer = [&](PivotChoice pc, double growth) noexcept {
        if (growth < best_growth) {
            best = pc;
            best_growth = growth;
            if (pc.kind == 2) best_sb = sb;
        }
        return growth <= prm.pivot_search_growth;
    };
    // Fast path for cand = k: whenever |a(k,k)| satisfies the threshold test,
    // the non-weak 1x1 guard and the growth limit over the full column
    // [k+1, f), select_pivot is guaranteed to pick {1, k, -1} without needing
    // m1/m2/r_best tracking.
    if (k < limit) {
        const double *col0 = F + static_cast<std::size_t>(k) * sf;
        const double a0 = std::abs(col0[k]);
        if (a0 >= prm.eff_small) {
            const double colmax = col_abs_max<LD>(col0, k + 1, f);
            if (!(prm.u * colmax > a0) && !(a0 < kWeakPivotRatio * colmax) &&
                (!search || colmax <= prm.pivot_search_growth * a0))
                return {1, k, -1};
        }
    }
    int tries = kPivotSearchTries;
    for (int cand = k; cand < limit; ++cand) {
        if (best.kind != 0 && tries-- == 0) break;
        const double *col = F + static_cast<std::size_t>(cand) * sf;
        const double a_cand = std::abs(col[cand]);

        // One pass over the eligible rows of column cand: largest entry (the
        // 2x2 partner) and second largest (its off-diagonal bound).
        TopTwo top;
        for (int i = k; i < cand; ++i)
            top.add(std::abs(F[static_cast<std::size_t>(i) * sf + cand]), i);
        top.add_rows(col, cand + 1, num_elig);
        const double m1 = top.m1;
        const int r_best = top.r;
        // The non-eligible rows, for the tests that need them.
        const int ext0 = std::max(num_elig, cand + 1);
        double ext = -1.0;

        // 1x1 on cand: a_cand >= u * max|a(i, cand)|. A weak 1x1 (below) is
        // kept in hand while the 2x2 with the partner is tried.
        bool weak_1x1 = false;
        double weak_growth = 0.0;
        if (a_cand >= prm.eff_small && !(prm.u * m1 > a_cand)) {
            ext = col_abs_max<LD>(col, ext0, f);
            const double colmax = std::max(m1, ext);
            if (!(prm.u * colmax > a_cand) && search) {
                if (offer({1, cand, -1}, colmax / a_cand)) return best;
            } else if (!(prm.u * colmax > a_cand)) {
                if (!(a_cand < kWeakPivotRatio * colmax)) return {1, cand, -1};
                weak_1x1 = true;
                weak_growth = colmax / a_cand;
            }
        }

        if (r_best < k || r_best >= limit || m1 <= 0.0) {
            if (weak_1x1) return {1, cand, -1};
            continue;
        }

        if (ext < 0.0) ext = col_abs_max<LD>(col, ext0, f);
        // The largest entry of column r_best outside the block: the 2x2
        // bound. With the block's own off-diagonal, |a(cand, r_best)| = m1,
        // it is the 1x1 bound of the partner.
        const double *col_r = F + static_cast<std::size_t>(r_best) * sf;
        double off1 = 0.0;
        for (int i = k; i < r_best; ++i) {
            if (i != cand)
                off1 = std::max(off1, std::abs(F[static_cast<std::size_t>(i) * sf + r_best]));
        }
        if (cand > r_best) {
            off1 = std::max(off1, abs_max(col_r + r_best + 1, cand - r_best - 1));
            off1 = std::max(off1, col_abs_max<LD>(col_r, cand + 1, f));
        } else {
            off1 = std::max(off1, col_abs_max<LD>(col_r, r_best + 1, f));
        }
        // The 2x2 (cand, r_best) is tried before a 1x1 on the partner, as in
        // MA27: at a tiny u (IPOPT's 1e-8) a near-null partner diagonal passes
        // the 1x1 test and puts entries up to 1/u into L, where the 2x2 would
        // have been stable.
        // A weak 1x1 on cand gives way to the 2x2 when that pivot's growth
        // bound is smaller (case500_goc at u = 1e-8: a 1x1 with |d| ~ 5e-8
        // of its column left a row with omega ~ 1 that 3 refinement steps
        // could not repair; MA27 pivots that column in a 2x2).
        double growth2 = 0.0;
        if (k + 1 < limit &&
            two_by_two_ok(col[cand], sym_at(F, sf, r_best, cand), col_r[r_best],
                          std::max(top.m2, ext), off1, prm, sb, growth2) &&
            (!weak_1x1 || growth2 < weak_growth)) {
            if (!search || offer({2, cand, r_best}, growth2)) return {2, cand, r_best};
            // A column whose diagonal and squared entries are all below
            // eff_small never becomes a 1x1 pivot: no elimination lifts its
            // diagonal above that. Without this 2x2 it would be left over
            // and count as a zero pivot of a regular matrix.
            if (a_cand < prm.eff_small && m1 * m1 < prm.eff_small) {
                const double colmax = std::max(m1, ext);
                if (colmax * colmax < prm.eff_small) return {2, cand, r_best};
            }
        }
        if (weak_1x1) return {1, cand, -1};

        const double om2 = std::max(off1, m1);
        const double a_r = std::abs(col_r[r_best]);
        if (a_r >= prm.eff_small && a_r >= prm.u * om2) {
            if (!search || offer({1, r_best, -1}, om2 / a_r)) return {1, r_best, -1};
        }
    }
    if (best.kind == 2) sb = best_sb;
    return best;
}

// Static pivoting, when no threshold pivot exists among [k, num_elig) (all
// columns current): take the column whose diagonal is largest relative to
// its column as a 1x1 pivot, so the growth in L stays as small as it can,
// and lift |d| to prm.static_pivot (keeping its sign) if it is smaller.
// With prm.min_abs_pivot > 0 (in-order mode) it takes column k as it is.
// `raised`: 0 = taken as it is, 1 = |d| raised from a nonzero value, 2 =
// raised from an exact zero (original |d| below prm.eff_small, or not
// finite: what inertia_1x1 would have counted as zero).
PivotChoice force_static_pivot(double *F, std::size_t ld, int f, int k, int num_elig,
                               const LdltKernelParams &prm,
                               LdltKernelResult &res, int &raised) noexcept {
    const std::size_t sf = ld;
    int best = k;
    double best_ratio = -1.0;
    double best_colmax = 0.0;
    // In-order mode (prm.min_abs_pivot): column k itself, no search.
    const int search_end = prm.min_abs_pivot > 0.0 ? k : num_elig;
    for (int cand = k; cand < search_end; ++cand) {
        const double *col = F + static_cast<std::size_t>(cand) * sf;
        double colmax = 0.0;
        for (int i = k; i < cand; ++i)
            colmax = std::max(colmax, std::abs(F[static_cast<std::size_t>(i) * sf + cand]));
        for (int i = cand + 1; i < f; ++i) colmax = std::max(colmax, std::abs(col[i]));
        const double a = std::abs(col[cand]);
        const double ratio = (colmax > 0.0) ? a / colmax : a;
        if (ratio > best_ratio) {
            best_ratio = ratio;
            best = cand;
            best_colmax = colmax;
        }
    }
    double &d = F[static_cast<std::size_t>(best) * sf + best];
    raised = 0;
    if (!(std::abs(d) >= prm.static_pivot)) {
        raised = (is_finite_fast(d) && std::abs(d) >= prm.eff_small) ? 1 : 2;
        d = (d < 0.0) ? -prm.static_pivot : prm.static_pivot;
        ++res.static_pivots;
    }
    // The growth this pivot lets into L (threshold pivoting bounds it by
    // 1 / u): its column's largest entry over the |d| it is taken with.
    if (best_colmax > 0.0 && std::abs(d) > 0.0)
        res.max_growth = std::max(res.max_growth, best_colmax / std::abs(d));
    return {1, best, -1};
}

// Whether a forced pivot (force_static_pivot's `raised`) counts as a zero
// eigenvalue: every raised one with prm.static_pivots_as_zero, else only one
// raised from an exact zero with prm.static_zero_stays_zero.
inline bool static_counts_as_zero(int raised, const LdltKernelParams &prm) noexcept {
    if (raised == 0) return false;
    return prm.static_pivots_as_zero || (raised == 2 && prm.static_zero_stays_zero);
}

// Symmetric swap of positions p < q in the lower-stored front. Columns
// [0, p) (already-eliminated L) swap rows p and q too. W rows follow when
// w_cols > 0.
void sym_swap(double *F, std::size_t ld, int f, int p, int q, Int *rows, double *W,
              int w_cols) noexcept {
    if (p == q) return;
    if (p > q) std::swap(p, q);
    const std::size_t sf = ld;
    const std::size_t wf = static_cast<std::size_t>(f);
    std::swap(F[p * sf + p], F[q * sf + q]);
    for (int m = 0; m < p; ++m) std::swap(F[m * sf + p], F[m * sf + q]);
    for (int m = p + 1; m < q; ++m) std::swap(F[p * sf + m], F[m * sf + q]);
    for (int m = q + 1; m < f; ++m) std::swap(F[p * sf + m], F[q * sf + m]);
    std::swap(rows[p], rows[q]);
    for (int c = 0; c < w_cols; ++c) std::swap(W[c * wf + p], W[c * wf + q]);
}

// Eliminate a 1x1 pivot at k. Columns (k, ucol_end) receive the rank-1
// update immediately; when W is given, the unscaled column is saved at W
// column w_col for a deferred BLAS-3 update of the remaining columns.
void eliminate_1x1(double *F, int f, int k, int ucol_end, double *W, int w_col) noexcept {
    const std::size_t sf = static_cast<std::size_t>(f);
    double *ck = F + k * sf;
    const double inv_d = 1.0 / ck[k];
    if (W != nullptr) {
        double *w = W + static_cast<std::size_t>(w_col) * sf;
        if (k + 1 < f) {
            std::memcpy(w + (k + 1), ck + (k + 1),
                        static_cast<std::size_t>(f - (k + 1)) * sizeof(double));
        }
    }
    int j = k + 1;
    while (j < ucol_end) {
        int jc[4];
        double jl[4];
        int nc = 0;
        while (j < ucol_end && nc < 4) {
            const double lj = ck[j] * inv_d;
            if (lj != 0.0) {
                jc[nc] = j;
                jl[nc] = lj;
                ++nc;
            }
            ++j;
        }
        if (nc == 0) break;
        if (nc == 4) {
            const int j0 = jc[0], j1 = jc[1], j2 = jc[2], j3 = jc[3];
            double *c0 = F + static_cast<std::size_t>(j0) * sf;
            double *c1 = F + static_cast<std::size_t>(j1) * sf;
            double *c2 = F + static_cast<std::size_t>(j2) * sf;
            double *c3 = F + static_cast<std::size_t>(j3) * sf;
            const double l0 = jl[0], l1 = jl[1], l2 = jl[2], l3 = jl[3];
            for (int i = j0; i < j3; ++i) c0[i] -= ck[i] * l0;
            for (int i = j1; i < j3; ++i) c1[i] -= ck[i] * l1;
            for (int i = j2; i < j3; ++i) c2[i] -= ck[i] * l2;
            int i = j3;
#if SMF_KERNEL_AVX2
            const __m256d vl0 = _mm256_set1_pd(l0);
            const __m256d vl1 = _mm256_set1_pd(l1);
            const __m256d vl2 = _mm256_set1_pd(l2);
            const __m256d vl3 = _mm256_set1_pd(l3);
            for (; i + 4 <= f; i += 4) {
                const __m256d vk = _mm256_loadu_pd(ck + i);
                _mm256_storeu_pd(c0 + i, _mm256_sub_pd(_mm256_loadu_pd(c0 + i), _mm256_mul_pd(vk, vl0)));
                _mm256_storeu_pd(c1 + i, _mm256_sub_pd(_mm256_loadu_pd(c1 + i), _mm256_mul_pd(vk, vl1)));
                _mm256_storeu_pd(c2 + i, _mm256_sub_pd(_mm256_loadu_pd(c2 + i), _mm256_mul_pd(vk, vl2)));
                _mm256_storeu_pd(c3 + i, _mm256_sub_pd(_mm256_loadu_pd(c3 + i), _mm256_mul_pd(vk, vl3)));
            }
#endif
            for (; i < f; ++i) {
                const double vk = ck[i];
                c0[i] -= vk * l0;
                c1[i] -= vk * l1;
                c2[i] -= vk * l2;
                c3[i] -= vk * l3;
            }
        } else {
            for (int t = 0; t < nc; ++t) {
                const int jt = jc[t];
                const double lt = jl[t];
                double *ct = F + static_cast<std::size_t>(jt) * sf;
                int i = jt;
#if SMF_KERNEL_AVX2
                const __m256d vlt = _mm256_set1_pd(lt);
                for (; i + 4 <= f; i += 4) {
                    const __m256d vk = _mm256_loadu_pd(ck + i);
                    _mm256_storeu_pd(ct + i, _mm256_sub_pd(_mm256_loadu_pd(ct + i), _mm256_mul_pd(vk, vlt)));
                }
#endif
                for (; i < f; ++i) ct[i] -= ck[i] * lt;
            }
        }
    }
    int i = k + 1;
#if SMF_KERNEL_AVX2
    const __m256d vs = _mm256_set1_pd(inv_d);
    for (; i + 4 <= f; i += 4) {
        _mm256_storeu_pd(ck + i, _mm256_mul_pd(_mm256_loadu_pd(ck + i), vs));
    }
#endif
    for (; i < f; ++i) ck[i] *= inv_d;
}

// Inverse [i00 i10; i10 i11] of a 2x2 pivot.
inline void inverse_2x2(const ScaledBlock &sb, double &i00, double &i10, double &i11) noexcept {
    const double inv = 1.0 / (sb.det * sb.s);
    i00 = sb.c * inv;
    i10 = -sb.b * inv;
    i11 = sb.a * inv;
}

// Eliminate a 2x2 pivot at (k, k+1); same deferred-update contract as 1x1.
void eliminate_2x2(double *F, int f, int k, const ScaledBlock &sb, int ucol_end, double *W,
                   int w_col) noexcept {
    const std::size_t sf = static_cast<std::size_t>(f);
    double *c0 = F + k * sf;
    double *c1 = F + (k + 1) * sf;
    double i00, i10, i11;
    inverse_2x2(sb, i00, i10, i11);
    if (W != nullptr) {
        double *w0 = W + static_cast<std::size_t>(w_col) * sf;
        double *w1 = w0 + sf;
        if (k + 2 < f) {
            const std::size_t nb_bytes = static_cast<std::size_t>(f - (k + 2)) * sizeof(double);
            std::memcpy(w0 + (k + 2), c0 + (k + 2), nb_bytes);
            std::memcpy(w1 + (k + 2), c1 + (k + 2), nb_bytes);
        }
    }
    int j = k + 2;
    while (j < ucol_end) {
        int jc[2];
        double jl0[2], jl1[2];
        int nc = 0;
        while (j < ucol_end && nc < 2) {
            const double a0 = c0[j];
            const double a1 = c1[j];
            const double l0 = i00 * a0 + i10 * a1;
            const double l1 = i10 * a0 + i11 * a1;
            if (l0 != 0.0 || l1 != 0.0) {
                jc[nc] = j;
                jl0[nc] = l0;
                jl1[nc] = l1;
                ++nc;
            }
            ++j;
        }
        if (nc == 0) break;
        if (nc == 2) {
            const int j0 = jc[0], j1 = jc[1];
            double *d0 = F + static_cast<std::size_t>(j0) * sf;
            double *d1 = F + static_cast<std::size_t>(j1) * sf;
            const double l00 = jl0[0], l01 = jl1[0];
            const double l10 = jl0[1], l11 = jl1[1];
            for (int i = j0; i < j1; ++i) d0[i] -= c0[i] * l00 + c1[i] * l01;
            int i = j1;
#if SMF_KERNEL_AVX2
            const __m256d v00 = _mm256_set1_pd(l00);
            const __m256d v01 = _mm256_set1_pd(l01);
            const __m256d v10 = _mm256_set1_pd(l10);
            const __m256d v11 = _mm256_set1_pd(l11);
            for (; i + 4 <= f; i += 4) {
                const __m256d vc0 = _mm256_loadu_pd(c0 + i);
                const __m256d vc1 = _mm256_loadu_pd(c1 + i);
                const __m256d t0 = _mm256_add_pd(_mm256_mul_pd(vc0, v00), _mm256_mul_pd(vc1, v01));
                const __m256d t1 = _mm256_add_pd(_mm256_mul_pd(vc0, v10), _mm256_mul_pd(vc1, v11));
                _mm256_storeu_pd(d0 + i, _mm256_sub_pd(_mm256_loadu_pd(d0 + i), t0));
                _mm256_storeu_pd(d1 + i, _mm256_sub_pd(_mm256_loadu_pd(d1 + i), t1));
            }
#endif
            for (; i < f; ++i) {
                const double vc0 = c0[i], vc1 = c1[i];
                d0[i] -= vc0 * l00 + vc1 * l01;
                d1[i] -= vc0 * l10 + vc1 * l11;
            }
        } else {
            const int j0 = jc[0];
            double *d0 = F + static_cast<std::size_t>(j0) * sf;
            const double l0 = jl0[0], l1 = jl1[0];
            int i = j0;
#if SMF_KERNEL_AVX2
            const __m256d v0 = _mm256_set1_pd(l0);
            const __m256d v1 = _mm256_set1_pd(l1);
            for (; i + 4 <= f; i += 4) {
                const __m256d t = _mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(c0 + i), v0),
                                                _mm256_mul_pd(_mm256_loadu_pd(c1 + i), v1));
                _mm256_storeu_pd(d0 + i, _mm256_sub_pd(_mm256_loadu_pd(d0 + i), t));
            }
#endif
            for (; i < f; ++i) d0[i] -= c0[i] * l0 + c1[i] * l1;
        }
    }
    int i = k + 2;
#if SMF_KERNEL_AVX2
    const __m256d w00 = _mm256_set1_pd(i00);
    const __m256d w10 = _mm256_set1_pd(i10);
    const __m256d w11 = _mm256_set1_pd(i11);
    for (; i + 4 <= f; i += 4) {
        const __m256d a0 = _mm256_loadu_pd(c0 + i);
        const __m256d a1 = _mm256_loadu_pd(c1 + i);
        _mm256_storeu_pd(c0 + i, _mm256_add_pd(_mm256_mul_pd(w00, a0), _mm256_mul_pd(w10, a1)));
        _mm256_storeu_pd(c1 + i, _mm256_add_pd(_mm256_mul_pd(w10, a0), _mm256_mul_pd(w11, a1)));
    }
#endif
    for (; i < f; ++i) {
        const double a0 = c0[i];
        const double a1 = c1[i];
        c0[i] = i00 * a0 + i10 * a1;
        c1[i] = i10 * a0 + i11 * a1;
    }
}

// ---------------------------------------------------------------------------
// Small-front microkernels (ldlt_factor_small_front): the front lives in a
// 32-byte aligned buffer with a fixed leading dimension LD in {4, 8, 16, 32},
// its rows padded with zeros to fe = f rounded up to 4. Every column update
// then runs over whole aligned 4-row blocks, from the block holding its
// diagonal to fe: the rows above the diagonal it also writes are the unused
// upper triangle, the padding rows stay zero (0 - 0 * l) and are never read
// as front entries. Each entry gets exactly the operations of
// eliminate_1x1 / eliminate_2x2 in the same order (multiply, then add or
// subtract; no FMA), so the factor is the generic kernel's, bit for bit.

// The pivots update the eligible columns [0, e) only and leave their unscaled
// columns in W (leading dimension LD); trailing_update then takes them off
// each column of the contribution block in one pass, pivot after pivot, which
// are again the same operations in the same order.

// Rows [r0, f) of the trailing columns [j, j + NC) in NR vectors a row block:
// the pivots [c0, c1) with columns w0 + (c - c0) * wld (unscaled) and rows
// l0 + c * ld of L.
#if SMF_KERNEL_AVX2
template <int NC, int NR>
inline void trailing_block(double *C, std::size_t ld, const double *w, std::size_t wld,
                           const double *l, int c0, int c1, const int8_t *tags,
                           const __m256d *keep = nullptr) noexcept {
    __m256d x[NC][NR];
    for (int t = 0; t < NC; ++t)
        for (int r = 0; r < NR; ++r) x[t][r] = _mm256_loadu_pd(C + static_cast<std::size_t>(t) * ld + 4 * r);
    int c = c0;
    while (c < c1) {
        if (tags[c] == 2) {
            const double *w1 = w + wld;
            const double *l1 = l + ld;
            for (int t = 0; t < NC; ++t) {
                const __m256d y0 = _mm256_broadcast_sd(l + t);
                const __m256d y1 = _mm256_broadcast_sd(l1 + t);
                for (int r = 0; r < NR; ++r)
                    x[t][r] = _mm256_sub_pd(
                        x[t][r], _mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(w + 4 * r), y0),
                                               _mm256_mul_pd(_mm256_loadu_pd(w1 + 4 * r), y1)));
            }
            w = w1 + wld;
            l = l1 + ld;
            c += 2;
        } else {
            for (int t = 0; t < NC; ++t) {
                const __m256d y = _mm256_broadcast_sd(l + t);
                for (int r = 0; r < NR; ++r)
                    x[t][r] = _mm256_sub_pd(x[t][r], _mm256_mul_pd(_mm256_loadu_pd(w + 4 * r), y));
            }
            w += wld;
            l += ld;
            ++c;
        }
    }
    for (int t = 0; t < NC; ++t)
        for (int r = 0; r < NR; ++r) {
            double *to = C + static_cast<std::size_t>(t) * ld + 4 * r;
            if (keep != nullptr) x[t][r] = _mm256_blendv_pd(_mm256_loadu_pd(to), x[t][r], keep[t]);
            _mm256_storeu_pd(to, x[t][r]);
        }
}

// Small-front layout: columns [j, j + NC) of one aligned group of four.
template <int LD, int NC>
inline void small_trailing_cols(double *F, int fe, int j, int p, const double *W,
                                const int8_t *tags) noexcept {
    int i = j & ~3;
    for (; i + 8 <= fe; i += 8)
        trailing_block<NC, 2>(F + j * LD + i, LD, W + i, LD, F + j, 0, p, tags);
    if (i < fe) trailing_block<NC, 1>(F + j * LD + i, LD, W + i, LD, F + j, 0, p, tags);
}

template <int LD>
inline void small_trailing_update(double *F, int f, int e, int p, const double *W,
                                  const int8_t *tags) noexcept {
    if (p == 0) return;
    const int fe = (f + 3) & ~3;
    for (int j = e; j < f;) {
        const int nc = std::min(4 - (j & 3), f - j);
        switch (nc) {
        case 1: small_trailing_cols<LD, 1>(F, fe, j, p, W, tags); break;
        case 2: small_trailing_cols<LD, 2>(F, fe, j, p, W, tags); break;
        case 3: small_trailing_cols<LD, 3>(F, fe, j, p, W, tags); break;
        default: small_trailing_cols<LD, 4>(F, fe, j, p, W, tags); break;
        }
        j += nc;
    }
}
#endif

template <int LD>
void small_eliminate_1x1(double *F, int f, int k, int e, [[maybe_unused]] double *W) noexcept {
    double *ck = F + k * LD;
    const double inv_d = 1.0 / ck[k];
#if SMF_KERNEL_AVX2
    const int fe = (f + 3) & ~3;
    for (int j = k + 1; j < e; ++j) {
        const double lj = ck[j] * inv_d;
        if (lj == 0.0) continue;
        double *cj = F + j * LD;
        const __m256d vl = _mm256_set1_pd(lj);
        for (int i = j & ~3; i < fe; i += 4) {
            const __m256d prod = _mm256_mul_pd(_mm256_load_pd(ck + i), vl);
            _mm256_store_pd(cj + i, _mm256_sub_pd(_mm256_load_pd(cj + i), prod));
        }
    }
    // Scale the rows below the pivot, and keep them unscaled in W.
    double *w = W + k * LD;
    const __m256d vs = _mm256_set1_pd(inv_d);
    int i = (k + 1) & ~3;
    if (i < fe) {
        const __m256d v = _mm256_load_pd(ck + i);
        _mm256_store_pd(w + i, v);
        _mm256_store_pd(ck + i, _mm256_blendv_pd(v, _mm256_mul_pd(v, vs), rows_from(k + 1)));
    }
    for (i += 4; i < fe; i += 4) {
        const __m256d v = _mm256_load_pd(ck + i);
        _mm256_store_pd(w + i, v);
        _mm256_store_pd(ck + i, _mm256_mul_pd(v, vs));
    }
#else
    (void)e;
    for (int j = k + 1; j < f; ++j) {
        const double lj = ck[j] * inv_d;
        if (lj == 0.0) continue;
        double *cj = F + j * LD;
        for (int i = j; i < f; ++i) cj[i] -= ck[i] * lj;
    }
    for (int i = k + 1; i < f; ++i) ck[i] *= inv_d;
#endif
}

template <int LD>
void small_eliminate_2x2(double *F, int f, int k, const ScaledBlock &sb, int e,
                         [[maybe_unused]] double *W) noexcept {
    double *c0 = F + k * LD;
    double *c1 = c0 + LD;
    double i00, i10, i11;
    inverse_2x2(sb, i00, i10, i11);
#if SMF_KERNEL_AVX2
    const int fe = (f + 3) & ~3;
    for (int j = k + 2; j < e; ++j) {
        const double a0 = c0[j];
        const double a1 = c1[j];
        const double l0 = i00 * a0 + i10 * a1;
        const double l1 = i10 * a0 + i11 * a1;
        if (l0 == 0.0 && l1 == 0.0) continue;
        double *cj = F + j * LD;
        const __m256d v0 = _mm256_set1_pd(l0);
        const __m256d v1 = _mm256_set1_pd(l1);
        for (int i = j & ~3; i < fe; i += 4) {
            const __m256d t = _mm256_add_pd(_mm256_mul_pd(_mm256_load_pd(c0 + i), v0),
                                            _mm256_mul_pd(_mm256_load_pd(c1 + i), v1));
            _mm256_store_pd(cj + i, _mm256_sub_pd(_mm256_load_pd(cj + i), t));
        }
    }
    double *w0 = W + k * LD;
    double *w1 = w0 + LD;
    const __m256d w00 = _mm256_set1_pd(i00);
    const __m256d w10 = _mm256_set1_pd(i10);
    const __m256d w11 = _mm256_set1_pd(i11);
    __m256d below = rows_from(k + 2);
    const __m256d all = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    for (int i = (k + 2) & ~3; i < fe; i += 4) {
        const __m256d a0 = _mm256_load_pd(c0 + i);
        const __m256d a1 = _mm256_load_pd(c1 + i);
        _mm256_store_pd(w0 + i, a0);
        _mm256_store_pd(w1 + i, a1);
        const __m256d l0 = _mm256_add_pd(_mm256_mul_pd(w00, a0), _mm256_mul_pd(w10, a1));
        const __m256d l1 = _mm256_add_pd(_mm256_mul_pd(w10, a0), _mm256_mul_pd(w11, a1));
        _mm256_store_pd(c0 + i, _mm256_blendv_pd(a0, l0, below));
        _mm256_store_pd(c1 + i, _mm256_blendv_pd(a1, l1, below));
        below = all;
    }
#else
    (void)e;
    for (int j = k + 2; j < f; ++j) {
        const double a0 = c0[j];
        const double a1 = c1[j];
        const double l0 = i00 * a0 + i10 * a1;
        const double l1 = i10 * a0 + i11 * a1;
        if (l0 == 0.0 && l1 == 0.0) continue;
        double *cj = F + j * LD;
        for (int i = j; i < f; ++i) cj[i] -= c0[i] * l0 + c1[i] * l1;
    }
    for (int i = k + 2; i < f; ++i) {
        const double a0 = c0[i];
        const double a1 = c1[i];
        c0[i] = i00 * a0 + i10 * a1;
        c1[i] = i10 * a0 + i11 * a1;
    }
#endif
}

// Unblocked fronts of the plain layout (leading dimension f): the unscaled
// columns of the pivots whose update of the trailing columns [e, f) is still
// due. Held in rows [base, f), whole vectors that end with the front's last
// row; up to three rows above e come along and are not used.
class TrailingPivots {
  public:
    TrailingPivots(int f, int e, int first) noexcept
        : f_(f), e_(e), rows_((f - e + 3) & ~3), base_(f - rows_), first_(first), next_(first),
          room_(rows_ > 0 ? kDoubles / rows_ : 0) {}

#if SMF_KERNEL_AVX2
    static constexpr bool kOn = true;
#else
    static constexpr bool kOn = false;
#endif
    // Off without trailing columns, and where a 2x2 pivot does not fit: a front
    // that large gets here only with nb = 1 or a raised blocked_min_front.
    bool on() const noexcept { return kOn && room_ >= 2; }

    // Before the elimination scales columns [k, k + kind).
    void save(const double *F, int k, int kind) noexcept {
        for (int c = k; c < k + kind; ++c) {
            double *w = w_ + static_cast<std::size_t>(c - first_) * static_cast<std::size_t>(rows_);
            const double *col = F + static_cast<std::size_t>(c) * static_cast<std::size_t>(f_);
            int i = base_;
            for (; i < 0; ++i) *w++ = 0.0;
            std::memcpy(w, col + i, static_cast<std::size_t>(f_ - i) * sizeof(double));
        }
        next_ = k + kind;
    }
    bool full() const noexcept { return next_ - first_ + 2 > room_; }

    void flush(double *F, const int8_t *tags) noexcept;

  private:
    // Enough for every pivot of a front below the default blocked_min_front.
    static constexpr int kDoubles = 2560;
    int f_, e_, rows_, base_, first_, next_, room_;
    alignas(32) double w_[kDoubles];
};

#if SMF_KERNEL_AVX2
template <int NC>
inline void trailing_cols(double *F, std::size_t sf, int f, int j, const double *W, int base,
                          std::size_t wld, int c0, int c1, const int8_t *tags) noexcept {
    double *C = F + static_cast<std::size_t>(j) * sf;
    const double *l = F + static_cast<std::size_t>(c0) * sf + j;
    int i = f - ((f - j + 3) & ~3);
    // Row blocks that reach above a column's diagonal: those entries stay.
    for (; i < j + NC - 1 && i < f; i += 4) {
        __m256d keep[NC];
        const __m256d row = _mm256_add_pd(_mm256_set1_pd(i), _mm256_set_pd(3.0, 2.0, 1.0, 0.0));
        for (int t = 0; t < NC; ++t) keep[t] = _mm256_cmp_pd(row, _mm256_set1_pd(j + t), _CMP_GE_OQ);
        trailing_block<NC, 1>(C + i, sf, W + (i - base), wld, l, c0, c1, tags, keep);
    }
    for (; i + 8 <= f; i += 8)
        trailing_block<NC, 2>(C + i, sf, W + (i - base), wld, l, c0, c1, tags);
    if (i < f) trailing_block<NC, 1>(C + i, sf, W + (i - base), wld, l, c0, c1, tags);
}
#endif

void TrailingPivots::flush([[maybe_unused]] double *F, [[maybe_unused]] const int8_t *tags) noexcept {
#if SMF_KERNEL_AVX2
    if (next_ > first_) {
        const std::size_t sf = static_cast<std::size_t>(f_);
        const std::size_t wld = static_cast<std::size_t>(rows_);
        int j = e_;
        for (; j + 4 <= f_; j += 4) trailing_cols<4>(F, sf, f_, j, w_, base_, wld, first_, next_, tags);
        switch (f_ - j) {
        case 1: trailing_cols<1>(F, sf, f_, j, w_, base_, wld, first_, next_, tags); break;
        case 2: trailing_cols<2>(F, sf, f_, j, w_, base_, wld, first_, next_, tags); break;
        case 3: trailing_cols<3>(F, sf, f_, j, w_, base_, wld, first_, next_, tags); break;
        default: break;
        }
    }
#endif
    first_ = next_;
}

inline void inertia_1x1(double d, double small, InertiaCounts &out) noexcept {
    if (!is_finite_fast(d) || std::abs(d) < small) ++out.zero;
    else if (d > 0.0) ++out.positive;
    else ++out.negative;
}

// Accept the chosen pivot at position k: swap it into place, record its
// tag / inertia, and eliminate it. `as_zero` (a 1x1 static pivot, see
// static_counts_as_zero) counts it as a zero eigenvalue.
// LD > 0: the small-front layout (leading dimension LD, microkernels).
// `sb`: the scaled block of a 2x2 choice (select_pivot). `trail`: takes the
// unscaled pivot columns of an unblocked front for the trailing columns.
template <int LD = 0>
void apply_pivot(const PivotChoice &pc, const ScaledBlock &sb, double *F, int f, int &k, Int *rows,
                 int8_t *tags, double *W, int w_cols, int ucol_end,
                 const LdltKernelParams &prm, LdltKernelResult &res,
                 bool as_zero = false, TrailingPivots *trail = nullptr) noexcept {
    const std::size_t sf = LD > 0 ? static_cast<std::size_t>(LD) : static_cast<std::size_t>(f);
    if (pc.kind == 1) {
        sym_swap(F, sf, f, k, pc.a, rows, LD > 0 ? nullptr : W, LD > 0 ? 0 : w_cols);
        if (as_zero) ++res.inertia.zero;
        else inertia_1x1(F[k * sf + k], prm.eff_small, res.inertia);
        tags[k] = 1;
        if constexpr (LD > 0) {
            small_eliminate_1x1<LD>(F, f, k, ucol_end, W);
        } else {
            if (trail != nullptr) trail->save(F, k, 1);
            eliminate_1x1(F, f, k, ucol_end, W, w_cols);
        }
        const double rem = static_cast<double>(f - (k + 1));
        res.flops += rem + rem * (rem + 1.0);
        ++k;
        return;
    }
    int partner = pc.b;
    if (pc.a != k) {
        sym_swap(F, sf, f, k, pc.a, rows, LD > 0 ? nullptr : W, LD > 0 ? 0 : w_cols);
        if (partner == k) partner = pc.a;
    }
    if (partner != k + 1)
        sym_swap(F, sf, f, k + 1, partner, rows, LD > 0 ? nullptr : W, LD > 0 ? 0 : w_cols);
    // add_inertia_2x2 of an accepted block: |det| > small_pivot, d10 != 0.
    if (sb.det < 0.0) {
        ++res.inertia.positive;
        ++res.inertia.negative;
    } else if (sb.a + sb.c > 0.0) {
        res.inertia.positive += 2;
    } else {
        res.inertia.negative += 2;
    }
    tags[k] = 2;
    tags[k + 1] = -1;
    if constexpr (LD > 0) {
        small_eliminate_2x2<LD>(F, f, k, sb, ucol_end, W);
    } else {
        if (trail != nullptr) trail->save(F, k, 2);
        eliminate_2x2(F, f, k, sb, ucol_end, W, w_cols);
    }
    const double rem = static_cast<double>(f - (k + 2));
    res.flops += 6.0 * rem + 2.0 * rem * (rem + 1.0);
    k += 2;
}

// Panel update of the eligible columns only: F[c0:f, c0:e] -= L[c0:f, p0:p1]
// * W[c0:e, 0:(p1-p0)]^T (lower part), as a lower GEMM on the [c0, e)
// square and a GEMM for the rows below it. Pivot selection reads only these
// columns; the trailing block [e, f) gets one rank-p update at the end
// (schur_update) instead of streaming through memory once per panel.
void deferred_update(double *F, int f, int p0, int p1, int c0, int e, const double *W) {
    const int jb = p1 - p0;
    const int m = e - c0;
    if (jb <= 0 || m <= 0) return;
    const std::size_t sf = static_cast<std::size_t>(f);
    {
        const int nt = blas_current_share();
        const int M = f - c0;
        if (nt >= 2 && m >= 24 && static_cast<long long>(M) * m * jb >= 65536LL) {
            int bounds[65];
            const int nstrips = equal_area_strips(m, M, nt, bounds);
            if (nstrips >= 2) {
                const auto run_strip = [&](int s) {
                    const int j0 = bounds[s];
                    const int j1 = bounds[s + 1];
                    const int w = j1 - j0;
                    const int col = c0 + j0;
                    const int H = f - col;
                    double *C = F + static_cast<std::size_t>(col) * sf + col;
                    const double *A = F + static_cast<std::size_t>(p0) * sf + col;
                    const double *B = W + col;
                    if (2 * w < H) {
                        smf_dgemm_nt_seq(C, H, w, jb, A, f, B, f, f, -1.0, 1.0);
                    } else {
                        smf_dgemmt_lower_nt_sub_seq(C, w, jb, A, f, B, f, f);
                        if (H > w) {
                            smf_dgemm_nt_seq(C + w, H - w, w, jb, A + w, f, B, f, f, -1.0, 1.0);
                        }
                    }
                };
#if !(defined(SMF_USE_MKL) && (SMF_USE_MKL))
                if (TileHelpers *h = current_top_helpers()) {
                    BlasSerialPinScope pin_blas;
                    const int prev_blas = blas_local_set_seq();
                    parallel_for_helpers(nstrips, nstrips, h, run_strip);
                    blas_local_restore(prev_blas);
                    return;
                }
#endif
#if defined(_OPENMP)
                BlasSerialPinScope pin_blas;
#pragma omp parallel num_threads(nstrips)
                {
                    const int prev_blas = blas_local_set_seq();
                    run_team_strips(nstrips, run_strip);
                    blas_local_restore(prev_blas);
                }
                return;
#endif
            }
        }
    }
    smf_dgemmt_lower_nt_sub(F + c0 * sf + c0, m, jb, F + p0 * sf + c0, f, W + c0, f, f);
    const int r = f - e;
    if (r > 0)
        smf_dgemm_nt(F + c0 * sf + e, r, m, jb, F + p0 * sf + e, f, W + c0, f, f, -1.0, 1.0);
}

// Fill one contiguous column of LD (length q) for pivot column c in [c0, c1).
inline void fill_ld_column(const double *F, std::size_t sf, int e, int q,
                           const int8_t *tags, int c, double *dst) noexcept {
    const double *Lc = F + static_cast<std::size_t>(c) * sf;
    const int8_t tag = tags[c];
    if (tag == 1) {
        const double d = Lc[c];
        const double *src = Lc + e;
        int i = 0;
#if SMF_KERNEL_AVX2
        const __m256d vd = _mm256_set1_pd(d);
        for (; i + 4 <= q; i += 4) {
            _mm256_storeu_pd(dst + i, _mm256_mul_pd(_mm256_loadu_pd(src + i), vd));
        }
#endif
        for (; i < q; ++i) dst[i] = src[i] * d;
    } else if (tag == 2) {
        const double *Lc1 = Lc + sf;
        const double d00 = Lc[c];
        const double d10 = Lc[c + 1];
        const double *s0 = Lc + e;
        const double *s1 = Lc1 + e;
        int i = 0;
#if SMF_KERNEL_AVX2
        const __m256d v0 = _mm256_set1_pd(d00);
        const __m256d v1 = _mm256_set1_pd(d10);
        for (; i + 4 <= q; i += 4) {
            const __m256d t = _mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(s0 + i), v0),
                                            _mm256_mul_pd(_mm256_loadu_pd(s1 + i), v1));
            _mm256_storeu_pd(dst + i, t);
        }
#endif
        for (; i < q; ++i) dst[i] = s0[i] * d00 + s1[i] * d10;
    } else if (tag == -1) {
        const double *Lc0 = Lc - sf;
        const double d10 = Lc0[c];
        const double d11 = Lc[c];
        const double *s0 = Lc0 + e;
        const double *s1 = Lc + e;
        int i = 0;
#if SMF_KERNEL_AVX2
        const __m256d v0 = _mm256_set1_pd(d10);
        const __m256d v1 = _mm256_set1_pd(d11);
        for (; i + 4 <= q; i += 4) {
            const __m256d t = _mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(s0 + i), v0),
                                            _mm256_mul_pd(_mm256_loadu_pd(s1 + i), v1));
            _mm256_storeu_pd(dst + i, t);
        }
#endif
        for (; i < q; ++i) dst[i] = s0[i] * d10 + s1[i] * d11;
    } else {
        std::fill_n(dst, q, 0.0);
    }
}

// Schur complement of the rows below the eligible block, once and at rank
// p - p0: F[e:f, e:f] -= L[e:f, p0:p] D L[e:f, p0:p]^T (lower).
void schur_update(double *F, int f, int p0, int p, int e, const int8_t *tags,
                  double *buf, std::size_t buf_cap) {
    const int q = f - e;
    if (p <= p0 || q <= 0) return;
    const std::size_t sf = static_cast<std::size_t>(f);
    if (buf == nullptr || buf_cap < static_cast<std::size_t>(q) * 2u) {
        for (int c = p0; c < p; ++c) {
            const double *Lc = F + static_cast<std::size_t>(c) * sf;
            if (tags[c] == 2) {
                const double *Lc1 = Lc + sf;
                const double d00 = Lc[c], d10 = Lc[c + 1], d11 = Lc1[c + 1];
                for (int i = e; i < f; ++i) {
                    double *row = F + static_cast<std::size_t>(i) * sf;
                    row[c] = Lc[i] * d00 + Lc1[i] * d10;
                    row[c + 1] = Lc[i] * d10 + Lc1[i] * d11;
                }
                ++c;
            } else {
                const double d = Lc[c];
                for (int i = e; i < f; ++i) F[static_cast<std::size_t>(i) * sf + c] = Lc[i] * d;
            }
        }
        smf_dgemmt_lower_nn_sub(F + e * sf + e, q, p - p0, F + p0 * sf + e, f, F + e * sf + p0, f, f);
        return;
    }

    const std::size_t sq = static_cast<std::size_t>(q);
    const int max_cols = static_cast<int>(std::min<std::size_t>(
        static_cast<std::size_t>(p - p0), buf_cap / sq));
    int c0 = p0;
    while (c0 < p) {
        int c1 = std::min(p, c0 + max_cols);
        if (c1 < p && tags[c1 - 1] == 2) {
            if (c1 - 1 > c0) --c1;
            else ++c1;
        }
        const int kc = c1 - c0;
        {
            const int nt = blas_current_share();
            if (nt >= 2 && q >= 64 && static_cast<long long>(q) * q * kc >= 262144LL) {
                int bounds[65];
                const int nstrips = equal_area_strips(q, q, nt, bounds);
                if (nstrips >= 2) {
                    const auto run_strip = [&](int s) {
                        const int j0 = bounds[s];
                        const int j1 = bounds[s + 1];
                        const int w = j1 - j0;
                        const int H = q - j0;
                        double *C = F + static_cast<std::size_t>(e + j0) * sf + (e + j0);
                        const double *A = F + static_cast<std::size_t>(c0) * sf + (e + j0);
                        const double *B = buf + j0;
                        if (2 * w < H) {
                            smf_dgemm_nt_seq(C, H, w, kc, A, f, B, q, f, -1.0, 1.0);
                        } else {
                            smf_dgemmt_lower_nt_sub_seq(C, w, kc, A, f, B, q, f);
                            if (H > w) {
                                smf_dgemm_nt_seq(C + w, H - w, w, kc, A + w, f, B, q, f, -1.0, 1.0);
                            }
                        }
                    };
#if !(defined(SMF_USE_MKL) && (SMF_USE_MKL))
                    if (TileHelpers *h = current_top_helpers()) {
                        BlasSerialPinScope pin_blas;
                        if (static_cast<long long>(kc) * q >= 16384LL && kc >= 8) {
                            const int nfill = std::min(nstrips, kc);
                            parallel_for_helpers(nfill, nfill, h, [&](int s) {
                                const int t0 = (kc * s) / nfill;
                                const int t1 = (kc * (s + 1)) / nfill;
                                for (int t = t0; t < t1; ++t) {
                                    fill_ld_column(F, sf, e, q, tags, c0 + t,
                                                   buf + static_cast<std::size_t>(t) * sq);
                                }
                            });
                        } else {
                            for (int t = 0; t < kc; ++t) {
                                fill_ld_column(F, sf, e, q, tags, c0 + t,
                                               buf + static_cast<std::size_t>(t) * sq);
                            }
                        }
                        const int prev_blas = blas_local_set_seq();
                        parallel_for_helpers(nstrips, nstrips, h, run_strip);
                        blas_local_restore(prev_blas);
                        c0 = c1;
                        continue;
                    }
#endif
#if defined(_OPENMP)
                    BlasSerialPinScope pin_blas;
#pragma omp parallel num_threads(nstrips)
                    {
                        const int prev_blas = blas_local_set_seq();
#pragma omp for schedule(static)
                        for (int t = 0; t < kc; ++t) {
                            fill_ld_column(F, sf, e, q, tags, c0 + t,
                                           buf + static_cast<std::size_t>(t) * sq);
                        }
                        run_team_strips(nstrips, run_strip);
                        blas_local_restore(prev_blas);
                    }
                    c0 = c1;
                    continue;
#endif
                }
            }
        }
        for (int t = 0; t < kc; ++t) {
            fill_ld_column(F, sf, e, q, tags, c0 + t,
                           buf + static_cast<std::size_t>(t) * sq);
        }
        smf_dgemmt_lower_nt_sub(F + static_cast<std::size_t>(e) * sf + e, q, kc,
                                F + static_cast<std::size_t>(c0) * sf + e, f, buf, q, f);
        c0 = c1;
    }
}

// ldlt_factor_front's unblocked loop on the small-front layout.
template <int LD>
LdltKernelResult small_front_factor(double *F, int f, int num_elig, Int *rows,
                                    const LdltKernelParams &prm, int8_t *tags) noexcept {
    LdltKernelResult res;
    int k = 0;
    alignas(32) double W[LD * LD];
    ScaledBlock sb{};
    while (k < num_elig) {
        PivotChoice pc = select_pivot<LD>(F, LD, f, k, num_elig, num_elig, prm, sb);
        bool as_zero = false;
        if (pc.kind == 0) {
            if (!(prm.static_pivot > 0.0)) break;
            int raised = 0;
            pc = force_static_pivot(F, LD, f, k, num_elig, prm, res, raised);
            as_zero = static_counts_as_zero(raised, prm);
        }
        apply_pivot<LD>(pc, sb, F, f, k, rows, tags, W, 0, num_elig, prm, res, as_zero);
    }
#if SMF_KERNEL_AVX2
    small_trailing_update<LD>(F, f, num_elig, k, W, tags);
#endif
    res.num_accepted = k;
    return res;
}

} // namespace

int ldlt_collect_zero_columns(double *F, int ld, int f, int p, int num_elig, Int *rows,
                              double small) noexcept {
    const std::size_t sf = static_cast<std::size_t>(ld);
    int z = 0;
    for (int c = p; c < num_elig; ++c) {
        // Most columns fail at their first entries. A NaN is not zero.
        const double *col = F + static_cast<std::size_t>(c) * sf;
        int i = c;
        while (i < f && std::abs(col[i]) < small) ++i;
        if (i < f) continue;
        i = p;
        while (i < c && std::abs(F[static_cast<std::size_t>(i) * sf + c]) < small) ++i;
        if (i < c) continue;
        sym_swap(F, sf, f, p + z, c, rows, nullptr, 0);
        ++z;
    }
    return z;
}

LdltKernelResult ldlt_factor_small_front(double *F, int ld, int f, int num_elig, Int *rows,
                                         const LdltKernelParams &prm, int8_t *tags) {
    assert(f >= 1 && f <= kSmallFrontMax && ld == small_front_ld(f));
    assert(reinterpret_cast<std::uintptr_t>(F) % 32 == 0);
    switch (ld) {
    case 4: return small_front_factor<4>(F, f, num_elig, rows, prm, tags);
    case 8: return small_front_factor<8>(F, f, num_elig, rows, prm, tags);
    case 16: return small_front_factor<16>(F, f, num_elig, rows, prm, tags);
    default: return small_front_factor<kSmallFrontMax>(F, f, num_elig, rows, prm, tags);
    }
}

LdltKernelResult ldlt_factor_front(double *F, int f, int num_elig, Int *rows,
                                   const LdltKernelParams &prm, int8_t *tags,
                                   double *work, int first,
                                   std::size_t work_cap) {
    LdltKernelResult res;
    int k = first;
    ScaledBlock sb{};

    if (f - first < prm.blocked_min_front || prm.nb <= 1) {
        // Unblocked right-looking: every pivot updates the eligible columns,
        // and the trailing columns take all pivots in one pass. No BLAS calls;
        // fronts this small live in L1/L2.
        TrailingPivots trail(f, num_elig, first);
        TrailingPivots *const tp = trail.on() ? &trail : nullptr;
        const int ucol_end = tp != nullptr ? num_elig : f;
        while (k < num_elig) {
            PivotChoice pc = select_pivot(F, static_cast<std::size_t>(f), f, k, num_elig, num_elig, prm, sb);
            bool as_zero = false;
            if (pc.kind == 0) {
                if (!(prm.static_pivot > 0.0)) break;
                int raised = 0;
                pc = force_static_pivot(F, static_cast<std::size_t>(f), f, k, num_elig, prm, res, raised);
                as_zero = static_counts_as_zero(raised, prm);
            }
            apply_pivot(pc, sb, F, f, k, rows, tags, nullptr, 0, ucol_end, prm, res, as_zero, tp);
            if (tp != nullptr && tp->full()) tp->flush(F, tags);
        }
        if (tp != nullptr) tp->flush(F, tags);
        res.num_accepted = k;
        return res;
    }

    // Blocked: pivots within an nb-wide panel update only the panel columns
    // and are saved (unscaled) in W; the trailing triangle is then updated
    // with one lower-only GEMM per panel.
    double *W = work;
    // SMF_BENCH_PHASE_TRACE=2 on a top front: time since the last lap goes to
    // a kernel sum (top_panel / top_defer / top_schur).
    const bool lap_on = phase_in_top_front();
    auto lap_t = lap_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto lap = [&](PhaseSum slot) {
        if (!lap_on) return;
        const auto t = std::chrono::steady_clock::now();
        phase_sum_add(slot, std::chrono::duration<double>(t - lap_t).count());
        lap_t = t;
    };
    // Plain threshold pivoting first passes over the columns once, without
    // searching outside the panel. The children's delayed columns come
    // first in the front and mostly fail again; searching every remaining
    // column for each pivot (the loop below) costs a scan of each failed
    // column per pivot and a rank-1 update of the whole eligible block per
    // pivot (ncvxqp9 at u = 0.01: half its factor time). A panel that stalls
    // (every eligible column current then) instead
    // - pulls in partners: each failed column whose largest entry lies
    //   outside the panel gets that column next to it, and the next panel
    //   starts on these pairs (the 2x2 the search would have found, or the
    //   partner's 1x1). Without them a far partner pivots alone first and
    //   the failed column later on what is left (cops_polygon_200 at
    //   u = 0.01: backward error 1e-14 -> 1.4e-8, ncvxqp7 at 1e-8: 2e-16 ->
    //   6e-11). Again only once a pivot was taken since the last pairs;
    // - else moves its failed columns behind the untried ones, to
    //   [live, num_elig), and the next panel starts on fresh columns.
    // The loop below then tries the moved columns again, all current.
    // In-order, static-pivot and SPD fronts keep their order (they pivot or
    // stop at the first failure).
    if (!prm.posdef && prm.static_pivot == 0.0 && prm.min_abs_pivot == 0.0) {
        const std::size_t sf = static_cast<std::size_t>(f);
        int live = num_elig;
        int k_paired = -1;
        while (k < live) {
            const int ps = k;
            const int pl = std::min(live, ps + prm.nb);
            bool stalled = false;
            while (k < pl) {
                const PivotChoice pc = select_pivot(F, sf, f, k, num_elig, pl, prm, sb);
                if (pc.kind == 0) {
                    stalled = true;
                    break;
                }
                apply_pivot(pc, sb, F, f, k, rows, tags, W, k - ps, pl, prm, res);
            }
            lap(PhaseSum::TopPanel);
            deferred_update(F, f, ps, k, pl, num_elig, W);
            lap(PhaseSum::TopDefer);
            if (stalled && k != k_paired) {
                // order: (failed column, partner) row ids, distinct partners.
                Int order[128];
                int np = 0;
                const int max_pairs = std::min(prm.nb / 2, 64);
                for (int pos = k; pos < pl && np / 2 < max_pairs; ++pos) {
                    const double *col = F + static_cast<std::size_t>(pos) * sf;
                    double in_max = 0.0;
                    for (int i = k; i < pos; ++i) in_max = std::max(in_max, std::abs(F[static_cast<std::size_t>(i) * sf + pos]));
                    for (int i = pos + 1; i < pl; ++i) in_max = std::max(in_max, std::abs(col[i]));
                    double out_max = 0.0;
                    int r = -1;
                    for (int i = pl; i < num_elig; ++i) {
                        const double v = std::abs(col[i]);
                        if (v > out_max) {
                            out_max = v;
                            r = i;
                        }
                    }
                    // The search tried the partners inside the panel.
                    if (r < 0 || !(out_max > in_max)) continue;
                    bool taken = false;
                    for (int t = 1; t < np; t += 2) taken = taken || order[t] == rows[r];
                    if (taken) continue;
                    order[np++] = rows[pos];
                    order[np++] = rows[r];
                }
                if (np > 0) {
                    // Each swap fixes position k + t; the column it displaces
                    // moves further back (row ids are distinct).
                    for (int t = 0; t < np; ++t) {
                        int q = k + t;
                        while (rows[q] != order[t]) ++q;
                        sym_swap(F, sf, f, k + t, q, rows, nullptr, 0);
                    }
                    live = std::max(live, k + np);
                    k_paired = k;
                    continue;
                }
            }
            if (stalled) {
                // The m failed columns [k, pl) trade places with the last
                // mv untried ones (all of [pl, live) when fewer remain).
                const int m = pl - k;
                const int mv = std::min(m, live - pl);
                for (int t = 0; t < mv; ++t)
                    sym_swap(F, sf, f, k + t, live - mv + t, rows, nullptr, 0);
                live -= m;
            }
            lap(PhaseSum::TopPanel);
        }
    }
    while (k < num_elig) {
        const int ps = k;
        const int pl = std::min(num_elig, ps + prm.nb);
        bool stalled = false;
        while (k < pl) {
            const PivotChoice pc = select_pivot(F, static_cast<std::size_t>(f), f, k, num_elig, pl, prm, sb);
            if (pc.kind == 0) {
                stalled = true;
                break;
            }
            apply_pivot(pc, sb, F, f, k, rows, tags, W, k - ps, pl, prm, res);
        }
        lap(PhaseSum::TopPanel);
        deferred_update(F, f, ps, k, pl, num_elig, W);
        lap(PhaseSum::TopDefer);

        if (stalled && k < num_elig) {
            // The whole trailing matrix is current now: search every
            // remaining eligible column (handles cross-panel 2x2 pivots).
            const int ss = k;
            PivotChoice pc = select_pivot(F, static_cast<std::size_t>(f), f, k, num_elig, num_elig, prm, sb);
            bool as_zero = false;
            if (pc.kind == 0) {
                if (!(prm.static_pivot > 0.0)) break;
                int raised = 0;
                pc = force_static_pivot(F, static_cast<std::size_t>(f), f, k, num_elig, prm, res, raised);
                as_zero = static_counts_as_zero(raised, prm);
            }
            apply_pivot(pc, sb, F, f, k, rows, tags, W, 0, ss, prm, res, as_zero);
            lap(PhaseSum::TopPanel);
            deferred_update(F, f, ss, k, k, num_elig, W);
            lap(PhaseSum::TopDefer);
        }
    }
    lap(PhaseSum::TopPanel);
    const std::size_t eff_cap = work_cap > 0 ? work_cap : ldlt_work_size(f, prm);
    schur_update(F, f, first, k, num_elig, tags, work, eff_cap);
    lap(PhaseSum::TopSchur);
    res.num_accepted = k;
    return res;
}

#if !(defined(SMF_USE_MKL) && (SMF_USE_MKL))
namespace {
void posdef_dtrsm_omp(double *B, int n_rows, int k, const double *L, int ldl, int ldb, int nt) {
    if (n_rows <= 0 || k <= 0) return;
    if (nt >= 2 && n_rows >= 64 && static_cast<long long>(n_rows) * k * k >= 65536LL) {
        const int nstrips = std::min({nt, 64, std::max(1, n_rows / 16)});
        if (nstrips >= 2) {
            const auto run_strip = [&](int s) {
                const int r0 = (n_rows * s) / nstrips;
                const int r1 = (n_rows * (s + 1)) / nstrips;
                if (r1 > r0) {
                    smf_dtrsm_right_lower_transpose_seq(B + r0, r1 - r0, k, L, ldl, ldb);
                }
            };
            if (TileHelpers *h = current_top_helpers()) {
                BlasSerialPinScope pin_blas;
                const int prev_blas = blas_local_set_seq();
                parallel_for_helpers(nstrips, nstrips, h, run_strip);
                blas_local_restore(prev_blas);
                return;
            }
#if defined(_OPENMP)
            BlasSerialPinScope pin_blas;
#pragma omp parallel num_threads(nstrips)
            {
                const int prev_blas = blas_local_set_seq();
                run_team_strips(nstrips, run_strip);
                blas_local_restore(prev_blas);
            }
            return;
#endif
        }
    }
    smf_dtrsm_right_lower_transpose(B, n_rows, k, L, ldl, ldb);
}

void posdef_dsyrk_omp(double *C, int m, const double *A, int k, int lda, int ldc, int nt) {
    if (m <= 0 || k <= 0) return;
    if (nt >= 2 && m >= 64 && static_cast<long long>(m) * m * k >= 262144LL) {
        int bounds[65];
        const int nstrips = equal_area_strips(m, m, nt, bounds);
        if (nstrips >= 2) {
            const std::size_t sldc = static_cast<std::size_t>(ldc);
            const auto run_strip = [&](int s) {
                const int j0 = bounds[s];
                const int j1 = bounds[s + 1];
                const int w = j1 - j0;
                const int H = m - j0;
                double *Cj = C + static_cast<std::size_t>(j0) * sldc + j0;
                const double *Aj = A + j0;
                smf_dsyrk_lower_seq(Cj, w, Aj, k, lda, ldc);
                if (H > w) {
                    smf_dgemm_nt_seq(Cj + w, H - w, w, k, Aj + w, lda, Aj, lda, ldc, -1.0, 1.0);
                }
            };
            if (TileHelpers *h = current_top_helpers()) {
                BlasSerialPinScope pin_blas;
                const int prev_blas = blas_local_set_seq();
                parallel_for_helpers(nstrips, nstrips, h, run_strip);
                blas_local_restore(prev_blas);
                return;
            }
#if defined(_OPENMP)
            BlasSerialPinScope pin_blas;
#pragma omp parallel num_threads(nstrips)
            {
                const int prev_blas = blas_local_set_seq();
                run_team_strips(nstrips, run_strip);
                blas_local_restore(prev_blas);
            }
            return;
#endif
        }
    }
    smf_dsyrk_lower(C, m, A, k, lda, ldc);
}

int posdef_dpotrf_omp(double *A, int n, int lda, int nt) {
#if defined(_OPENMP)
    const bool have_strip_parallel = true;
#else
    const bool have_strip_parallel = (current_top_helpers() != nullptr);
#endif
    if (nt < 2 || n < 256 || !have_strip_parallel) return smf_dpotrf_lower(A, n, lda);
    constexpr int kNb = 128;
    const std::size_t slda = static_cast<std::size_t>(lda);
    BlasSerialPinScope pin_blas;
    for (int j = 0; j < n; j += kNb) {
        const int jb = std::min(kNb, n - j);
        double *Ajj = A + static_cast<std::size_t>(j) * slda + j;
        const int info = smf_dpotrf_lower(Ajj, jb, lda);
        if (info != 0) return info > 0 ? j + info : info;
        const int rem = n - (j + jb);
        if (rem > 0) {
            double *A21 = Ajj + jb;
            double *A22 = A + static_cast<std::size_t>(j + jb) * slda + (j + jb);
            posdef_dtrsm_omp(A21, rem, jb, Ajj, lda, lda, nt);
            posdef_dsyrk_omp(A22, rem, A21, jb, lda, lda, nt);
        }
    }
    return 0;
}
} // namespace
#endif

LdltKernelResult posdef_factor_front_lapack(double *F, int f, int num_elig, int8_t *tags) {
    LdltKernelResult res;
    const int p = num_elig;
    if (p <= 0) return res;
    const std::size_t sf = static_cast<std::size_t>(f);
#if !(defined(SMF_USE_MKL) && (SMF_USE_MKL))
    const int nt = blas_current_share();
    const int info = posdef_dpotrf_omp(F, p, f, nt);
#else
    // dpotrf stops at the first leading minor whose pivot is not > 0 (or is
    // NaN); info = that column + 1. The columns before it are factored.
    const int info = smf_dpotrf_lower(F, p, f);
#endif
    int ok = info == 0 ? p : (info > 0 ? info - 1 : 0);
    // ldlt_factor_front also rejects an infinite pivot, which dpotrf takes
    // (sqrt(inf) = inf); the pivots before it are finite and positive.
    for (int c = 0; c < ok; ++c) {
        if (!is_finite_fast(F[static_cast<std::size_t>(c) * sf + c])) {
            ok = c;
            break;
        }
    }
    for (int c = 0; c < ok; ++c) {
        tags[c] = 1;
        const double rem = static_cast<double>(f - (c + 1));
        res.flops += rem + rem * (rem + 1.0);
    }
    res.inertia.positive = ok;
    res.num_accepted = ok;
    if (ok < p) return res;
    const int q = f - p;
    if (q > 0) {
        // L21 = A21 L11^-T, then S = A22 - L21 L21^T (lower).
#if !(defined(SMF_USE_MKL) && (SMF_USE_MKL))
        const int nt2 = blas_current_share();
        posdef_dtrsm_omp(F + p, q, p, F, f, f, nt2);
        posdef_dsyrk_omp(F + static_cast<std::size_t>(p) * sf + p, q, F + p, p, f, f, nt2);
#else
        smf_dtrsm_right_lower_transpose(F + p, q, p, F, f, f);
        smf_dsyrk_lower(F + static_cast<std::size_t>(p) * sf + p, q, F + p, p, f, f);
#endif
    }
    return res;
}

#if SMF_KERNEL_VARIANTS
extern const LdltKernels ldlt_kernels; // declared for the external linkage
const LdltKernels ldlt_kernels{ldlt_collect_zero_columns, ldlt_factor_small_front, ldlt_factor_front,
                               posdef_factor_front_lapack};
} // namespace SMF_KERNEL_NAMESPACE
#endif
} // namespace smf

#if SMF_KERNEL_AVX2
SMF_AVX2_END
#endif
