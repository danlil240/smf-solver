#pragma once

#include "smf/dense_indef.hpp"
#include "smf/types.hpp"

#include <cstdint>

namespace smf {

struct LdltKernelParams {
    double u = 0.01;            ///< threshold pivoting parameter
    /// A pivot that passes the test on u is taken at once if its growth (the
    /// largest |l_ij| it can give) is at most this; otherwise the search goes
    /// on through the block and takes the pivot of least growth. No effect at
    /// u >= 1 / pivot_search_growth, where the test on u already ensures it.
    /// 0 = off: the first pivot that passes the test on u is taken.
    double pivot_search_growth = 100.0;
    double eff_small = 1e-20;   ///< absolute 1x1 / 2x2-scale pivot threshold
    double small_pivot = 1e-20; ///< scaled 2x2 determinant threshold
    int nb = 32;                ///< panel width for the blocked (BLAS-3) path
    int blocked_min_front = 96; ///< fronts smaller than this use the unblocked path
    bool posdef = false;        ///< no pivoting: accept a(k,k) > 0 in order, stop otherwise
    double static_pivot = 0.0;  ///< > 0: never stop; force a 1x1 with |d| >= static_pivot
    bool static_pivots_as_zero = false; ///< a forced pivot whose |d| was raised counts in inertia.zero
    /// Hybrid accounting: a forced pivot raised from an exact zero (original
    /// |d| < eff_small or not finite) counts in inertia.zero; one raised from
    /// a nonzero |d| keeps its sign. Set on fallback fronts.
    bool static_zero_stays_zero = false;
    /// > 0 (with static_pivot > 0): no pivot search. Column k is the pivot;
    /// a 1x1 with finite |d| >= min_abs_pivot is accepted as it is, any other
    /// goes to the static path, which raises it to static_pivot.
    double min_abs_pivot = 0.0;
};

struct LdltKernelResult {
    int num_accepted = 0;
    int static_pivots = 0;      ///< forced pivots whose |d| was raised
    double max_growth = 0.0;    ///< largest |l_ij| below a forced (static path) pivot
    InertiaCounts inertia{};
    double flops = 0.0;
};

/// In-place LDL^T of the leading `num_elig` (fully summed) columns of a
/// symmetric front with threshold 1x1 / 2x2 pivoting.
///
/// F is f x f, column-major with leading dimension f; only the lower triangle
/// is read or written. `rows` (length f) is permuted in sync with every
/// symmetric swap. Pivot acceptance follows the classic MA27-style tests also
/// used by factor_front_reference / factor_front_blocked.
///
/// On return, with p = num_accepted:
///  - columns [0, p) hold L strictly below the pivot blocks (unscaled D on
///    the diagonal, and the 2x2 off-diagonal at (c+1, c) for 2x2 pivots);
///  - tags[c] is 1 (1x1), 2 (first of 2x2) or -1 (second of 2x2) for c < p;
///  - the lower triangle of F[p:f, p:f] is the Schur complement, with the
///    unaccepted eligible columns in positions [p, num_elig).
///
/// With prm.posdef the columns are taken in order without any search and the
/// factorization stops at the first non-positive (or non-finite) pivot.
///
/// `first` > 0 continues a partial factorization: columns [0, first) are
/// already eliminated (L, D and tags in the layout above) and F[first:f,
/// first:f] holds their Schur complement, as ldlt_aptp_front leaves it. The
/// search starts at column `first`; a symmetric swap also permutes the rows
/// of the earlier L columns. num_accepted is then the end of the eliminated
/// columns (first plus this call's pivots), while inertia, static_pivots and
/// flops count this call's pivots only.
///
/// `work` must hold at least f * (prm.nb + 2) doubles. When `work_cap` is
/// larger (see ldlt_schur_work_size), schur_update uses it for contiguous
/// column-major L * D storage.
LdltKernelResult ldlt_factor_front(double *F, int f, int num_elig, Int *rows,
                                   const LdltKernelParams &prm, int8_t *tags,
                                   double *work, int first = 0,
                                   std::size_t work_cap = 0);

/// SPD front by LAPACK-style blocks (Control::posdef_front_kernel = Lapack):
/// dpotrf on the leading num_elig x num_elig block, dtrsm for the rows below
/// it, dsyrk for the Schur complement. BLAS / LAPACK run on the calling
/// thread's BLAS thread count (the front's share).
///
/// F as ldlt_factor_front (f x f, leading dimension f, lower triangle). On
/// return, with p = num_accepted:
///  - p == num_elig: columns [0, p) hold the Cholesky factor L (A = L L^T;
///    sqrt(d) on the diagonal, the rows below scaled by it), i.e. what
///    ldlt_factor_front(prm.posdef) leaves after its D is folded into L
///    (multifrontal_serial's SPD store), and the lower triangle of
///    F[p:f, p:f] is the Schur complement;
///  - p < num_elig: column p is the first one ldlt_factor_front(prm.posdef)
///    would reject as well, up to rounding (its pivot not > 0 or not
///    finite: dpotrf info = p + 1, or an infinite diagonal dpotrf took); the
///    front is then left part-factored, as the caller fails with
///    NotPositiveDefinite.
/// tags[c] = 1 for c < p; inertia = (p, 0, 0) and flops count the pivots as
/// ldlt_factor_front does. The strict upper triangle of F[0:p, 0:p] is not
/// referenced.
LdltKernelResult posdef_factor_front_lapack(double *F, int f, int num_elig, int8_t *tags);

/// A 1x1 pivot that passes the threshold test with |d| below this fraction
/// of its column's largest off-diagonal entry is "weak": it puts entries
/// above 1 / kWeakPivotRatio into L. The TPP and small-front kernels reject
/// it in favour of a 2x2 / delay (select_pivot); only IPOPT's tiny u (1e-8)
/// admits such pivots, for u >= kWeakPivotRatio the rule never fires. It is
/// the rule of LdltKernelParams::pivot_search_growth = 0; the search that is
/// on by default covers these pivots and compares more candidates. The
/// APTP / tile kernels have no such rule, so the top-of-tree tiles
/// (Control::top_tiles) are off below this u.
inline constexpr double kWeakPivotRatio = 1e-6;

/// Largest front the small-front kernels (ldlt_factor_small_front) take.
inline constexpr int kSmallFrontMax = 32;

/// Leading dimension of the small-front layout for a front of size
/// 1 <= f <= kSmallFrontMax: 4, 8, 16 or 32.
inline constexpr int small_front_ld(int f) noexcept {
    return f <= 4 ? 4 : (f <= 8 ? 8 : (f <= 16 ? 16 : kSmallFrontMax));
}

/// ldlt_factor_front (first = 0) on a front of size f <= kSmallFrontMax
/// stored in the small-front layout: column-major with leading dimension
/// ld = small_front_ld(f), F 32-byte aligned, and rows [f, fe) of every
/// column zero, fe = f rounded up to a multiple of 4. The update kernels are
/// AVX2 microkernels over whole aligned 4-row blocks; they also write the
/// rows of each column above its diagonal down to the 4-row boundary (the
/// unused upper triangle; keep it finite, zero is best) and keep the padding
/// rows zero. Pivot sequence, tags, rows, inertia, static pivots and flops
/// are those of ldlt_factor_front, and the factor and Schur complement the
/// same values (the same operations per entry, in the same order).
LdltKernelResult ldlt_factor_small_front(double *F, int ld, int f, int num_elig, Int *rows,
                                         const LdltKernelParams &prm, int8_t *tags);

/// Zero pivots among the columns a kernel left unaccepted: every column of
/// [p, num_elig) whose entries in the Schur complement F[p:f, p:f] are all
/// below `small` in magnitude moves to the front of that range (symmetric
/// swap, rows in sync). Returns how many there are, z: columns [p, p + z) are
/// zero pivots, [p + z, num_elig) stay unaccepted. A fully summed column gets
/// no further contributions, so delaying a zero one cannot make it a pivot.
/// `ld` is the leading dimension: f, or small_front_ld(f) in that layout.
int ldlt_collect_zero_columns(double *F, int ld, int f, int p, int num_elig, Int *rows,
                              double small) noexcept;

/// Number of doubles ldlt_factor_front needs in `work` for a front of size f.
inline std::size_t ldlt_work_size(int f, const LdltKernelParams &prm) {
    return static_cast<std::size_t>(f) * static_cast<std::size_t>(prm.nb + 2);
}

/// Cap on contiguous L*D scratch in schur_update (doubles, 4 MiB) so giant
/// fronts chunk in L3 while medium/large KKT fronts run in one chunk.
inline constexpr std::size_t kSchurLdMaxDoubles = 512u * 1024u;

/// Workspace doubles for ldlt_factor_front including contiguous L*D scratch.
inline std::size_t ldlt_schur_work_size(int f, int num_elig, const LdltKernelParams &prm) {
    const std::size_t base = ldlt_work_size(f, prm);
    const int q = f - num_elig;
    if (q <= 0 || num_elig <= 0 || f < prm.blocked_min_front || prm.nb <= 1) return base;
    const std::size_t sq = static_cast<std::size_t>(q);
    const std::size_t full = sq * static_cast<std::size_t>(num_elig);
    if (full <= kSchurLdMaxDoubles) return base > full ? base : full;
    const std::size_t min_cols = static_cast<std::size_t>(num_elig < 64 ? num_elig : 64);
    const std::size_t chunk = sq * min_cols;
    const std::size_t schur = kSchurLdMaxDoubles > chunk ? kSchurLdMaxDoubles : chunk;
    return base > schur ? base : schur;
}

} // namespace smf
