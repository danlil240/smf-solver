#include "smf/solve_backward.hpp"
#include "smf/solve_interleaved.hpp"
#include "smf/blas_thread_guard.hpp"
#include "smf/dense_kernel.hpp"
#include "smf/determinism.hpp"
#include "smf/factor_indef.hpp"
#include "smf/ldlt_kernel.hpp"
#include "smf/scalar_ldlt.hpp"
#include "smf/scaling.hpp"
#include "smf/scaling_matching.hpp"
#include "smf/slack_elimination.hpp"
#include "smf/solve_diag.hpp"
#include "smf/solve_forward.hpp"
#include "smf/solve_pool.hpp"
#include "smf/solver.hpp"
#include "smf/workspace.hpp"
#include "parallel/tree_solve.hpp"
#include "solve_kernels.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <system_error>
#include <vector>

namespace smf {

namespace {

// MatchingTrigger::RealizedDelays fires when a factorization delays more
// than this share of n pivots (IPOPT's MA97 od_hd_reuse threshold).
constexpr double kRealizedDelayShare = 0.05;

// Control::scale_on_delay_reuse_tol: a factor with a kept scale stands only
// if its accuracy probe's backward error is at most kReuseOmegaFactor times
// the one measured when the scale was fresh, and at most kReuseOmegaMax. On
// the tuning split kept factors that stayed accurate probed at most 5x their
// fresh error, the ones that lost accuracy 39x - 3800x; fresh errors reach
// 1.1e-10 on large PGLib cases (1e-10 outright would reject every reuse
// there), 1e-9 keeps 10x of headroom to the 1e-8 accuracy gate.
constexpr double kReuseOmegaFactor = 10.0;
constexpr double kReuseOmegaMax = 1e-9;
// The fresh error the relative test compares with is at least this: below
// about 100 eps the probe measures rounding (one reuse of slightly
// different values can move it 10x), not a stale scale.
constexpr double kReuseOmegaFloor = 1e-14;

// A fresh scale's own probe can fail the cap: degenerate LP KKTs probe
// 1e-7 to 5e-7 with the scale of their own matching. With a fresh error in
// this range the cap is replaced by the relative test alone, or every
// factorization would fail its probe and be redone with a new matching.
// Errors just past the cap keep it: PGLib OPF reaches 2e-9 to 5e-9 on some
// steps, and the matching of the next one probes 1e-10 again.
constexpr double kReuseOmegaFreshMin = 1e-8;
constexpr double kReuseOmegaFreshMax = 1e-6;

// No new probe of a kept scale while every row's largest scaled entry stays
// within this factor of what it was when a probe passed.
constexpr double kReuseNoProbeFactor = 1.25;

// `values` in the cleaned entry order of ak.
std::vector<double> cleaned_values(const AnalysisKeep &ak, const FactorValues &values) {
  if (!values.original_layout || ak.orig_to_clean_idx.empty()) {
    std::vector<double> same(values.data, values.data + values.size);
    for (double &v : same) v = 0.0 + v;  // -0.0 becomes 0.0, as in the sums below
    return same;
  }
  if (values.size != ak.orig_to_clean_idx.size()) return {};
  std::vector<double> cv(ak.cleaned.row_idx.size(), 0.0);
  for (std::size_t k = 0; k < values.size; ++k) {
    const Int c = ak.orig_to_clean_idx[k];
    if (c >= 0) cv[static_cast<std::size_t>(c)] += values.data[k];
  }
  return cv;
}

// ak's pattern re-analysed (its matching taken on `cv`, cleaned order), wired
// to accept the same value layouts as ak: the original input pattern and the
// cleaned one. Null when the analysis did not end with the matching ordering:
// `c2.ordering` Matching: it cannot be used (structurally singular); auto: the
// matching trial did not adopt it either; `rejected_scale` then takes the
// scale of the exact matching it rejected (empty when it had none).
std::shared_ptr<AnalysisKeep> matching_reanalysis(const AnalysisKeep &ak, std::vector<double> cv,
                                                  Control c2, std::vector<double> *rejected_scale = nullptr) {
  CscLower C;
  C.n = ak.n;
  C.col_ptr = ak.cleaned.col_ptr;
  C.row_idx = ak.cleaned.row_idx;
  C.values = std::move(cv);
  c2.check_input = false;  // the cleaned pattern is clean
  Solver s;
  Info i2;
  std::unique_ptr<AnalysisKeep> re = s.analyse(C, c2, i2);
  if (!re || i2.status != ErrorCode::Success) return nullptr;
  if (i2.ordering_used != static_cast<int>(OrderingMethod::Matching)) {
    if (rejected_scale != nullptr) *rejected_scale = std::move(re->rejected_matching_scale);
    return nullptr;
  }
  // Original-layout values reach the new permuted pattern through ak's
  // cleaning map, then the new clean-to-permuted map.
  const std::vector<Int> &c2p = re->orig_to_perm_idx;  // empty: identity
  std::vector<Int> direct(ak.orig_to_clean_idx.size(), -1);
  for (std::size_t k = 0; k < direct.size(); ++k) {
    const Int c = ak.orig_to_clean_idx[k];
    if (c >= 0) direct[k] = c2p.empty() ? c : c2p[static_cast<std::size_t>(c)];
  }
  re->orig_to_perm_direct = std::move(direct);
  re->orig_col_ptr = ak.orig_col_ptr;
  re->orig_row_idx = ak.orig_row_idx;
  re->orig_to_clean_idx = ak.orig_to_clean_idx;
  re->input_clean = ak.input_clean;
  re->cleaned.values = ak.cleaned.values;  // what factor(ak, ctrl, ...) factors
  return std::shared_ptr<AnalysisKeep>(std::move(re));
}

// Control::scale_on_delay_ratio applies: ScalingMethod::Auto, plain
// threshold pivoting at u >= kWeakPivotRatio (never IPOPT's 1e-8), no
// static pivoting or delay budget, no max_negative_pivots (its stop would
// race the work limit's on the subtree engine, so the outcome kept in the
// FactorKeep would depend on thread timing), and not the legacy
// tree_parallel engine (it cannot stop early).
// The conditions of scale_on_delay_armed other than its ratio and pivot
// threshold.
bool scale_on_delay_possible(const Control &ctrl) {
  return ctrl.scaling == ScalingMethod::Auto &&
         ctrl.matrix_type == MatrixType::RealSymmetricIndefinite &&
         ctrl.static_pivot_tol == 0.0 && ctrl.fallback_static_pivot_tol == 0.0 &&
         ctrl.delay_budget < 0 && ctrl.max_negative_pivots < 0 &&
         !(ctrl.tree_parallel && ctrl.num_threads > 1 && !deterministic_mode(ctrl));
}

bool scale_on_delay_applies(const AnalysisKeep &ak, const Control &ctrl) {
  return ak.n > 0 && scale_on_delay_possible(ctrl);
}

bool scale_on_delay_armed(const AnalysisKeep &ak, const Control &ctrl) {
  return ctrl.scale_on_delay_ratio >= 0.0 && ctrl.pivot_u >= kWeakPivotRatio &&
         scale_on_delay_applies(ak, ctrl);
}

// Control::static_fallback_after_cascade keeps a static-path factor only up
// to this pivot growth (FactorKeep::pivot_growth): past it eps * growth is
// above 1e-6, more than refinement reliably recovers. pde_control rec, the
// cascades it is kept on, measured 1.3e6 and 5.6e6.
constexpr double kStaticMaxGrowth = 1e10;

// The static path (Control::static_fallback_after_cascade, Pivoting::Static):
// the delay budget spent from the first front, so every front static-pivots
// (no delays; a column with no threshold pivot is taken as the best 1x1, |d|
// raised to kDelayBudgetStaticTol * max|A| if smaller) on the budget's fixed
// partition. A pivot raised from an exact zero still counts as a zero
// eigenvalue (hybrid accounting, as on fallback fronts). Never on the legacy
// tree_parallel engine, which ignores the delay budget (it would threshold-
// pivot and delay while static_path reports otherwise): the default
// subtree engine at the same num_threads.
Control static_path_control(const Control &ctrl) {
  Control c = ctrl;
  c.delay_budget = 0;
  c.static_zero_stays_zero = true;
  c.tree_parallel = false;
  return c;
}

// The skip-trial gate's safety net (Control::skip_trial_rescue_ratio): an
// analysis whose auto matching trial the gate skipped arms the rescue at
// any pivot threshold, also below kWeakPivotRatio, where
// scale_on_delay_armed never holds, under the same other conditions.
bool skip_trial_rescue_armed(const AnalysisKeep &ak, const Control &ctrl) {
  return ak.matching_trial_skipped && ctrl.skip_trial_rescue_ratio >= 0.0 &&
         scale_on_delay_applies(ak, ctrl);
}

// The scale-on-delay rescue's matching (matching_scale_of) ends its searches
// once at most this share of the columns is free, and scales by that
// partial matching's duals. The searches that complete a matching are its
// dearest and change the rescued factor little: ncvxqp9 at u = 0.01, 25 ->
// 11.6 ms for the matching, 3588 -> 3989 delays; on PGLib OPF the full
// matchings took 70-370 ms per rescue. The analysis keeps an initial
// matching's scale up to the same share (stokes128, 1% free).
constexpr double kRescueMaxFree = 0.02;

// The scale of a rescue matching; empty when it has none.
std::vector<double> usable_scale(MatchingResult &&mr, Int n) {
  if (mr.status != ErrorCode::Success || mr.scale.size() != static_cast<std::size_t>(n)) return {};
  for (const double s : mr.scale)
    if (!(s > 0.0) || !std::isfinite(s)) return {};
  return std::move(mr.scale);
}

// The columns of values `cv` of ak's pattern (cleaned order) that are not
// all zero, the entries of their rows included.
std::vector<Int> nonzero_columns(const AnalysisKeep &ak, const std::vector<double> &cv) {
  std::vector<char> used(static_cast<std::size_t>(ak.n), 0);
  for (std::size_t j = 0; j < used.size(); ++j)
    for (Int p = ak.cleaned.col_ptr[j]; p < ak.cleaned.col_ptr[j + 1]; ++p)
      if (cv[static_cast<std::size_t>(p)] != 0.0)
        used[j] = used[static_cast<std::size_t>(ak.cleaned.row_idx[static_cast<std::size_t>(p)])] = 1;
  std::vector<Int> kept;
  kept.reserve(used.size());
  for (std::size_t j = 0; j < used.size(); ++j)
    if (used[j]) kept.push_back(static_cast<Int>(j));
  return kept;
}

// The rescue matching's scale of the submatrix of the columns `kept`
// (increasing, all others zero), 1 for the others.
std::vector<double> matching_scale_of_columns(const AnalysisKeep &ak, const std::vector<double> &cv,
                                              const std::vector<Int> &kept, int num_threads) {
  if (kept.empty()) return {};
  const std::size_t n = static_cast<std::size_t>(ak.n);
  std::vector<Int> index(n, 0);
  for (std::size_t k = 0; k < kept.size(); ++k) index[static_cast<std::size_t>(kept[k])] = static_cast<Int>(k);
  CscLower C;
  C.n = static_cast<Int>(kept.size());
  C.col_ptr.reserve(kept.size() + 1);
  C.col_ptr.assign(1, 0);
  C.row_idx.reserve(cv.size());
  C.values.reserve(cv.size());
  for (const Int j : kept) {
    for (Int p = ak.cleaned.col_ptr[static_cast<std::size_t>(j)]; p < ak.cleaned.col_ptr[static_cast<std::size_t>(j) + 1];
         ++p) {
      const double v = cv[static_cast<std::size_t>(p)];
      if (v == 0.0) continue;
      C.row_idx.push_back(index[static_cast<std::size_t>(ak.cleaned.row_idx[static_cast<std::size_t>(p)])]);
      C.values.push_back(v);
    }
    C.col_ptr.push_back(static_cast<Int>(C.values.size()));
  }
  const std::vector<double> sub = usable_scale(compute_rescue_matching_scale(C, kRescueMaxFree, num_threads), C.n);
  if (sub.empty()) return {};
  std::vector<double> scale(n, 1.0);
  for (std::size_t k = 0; k < kept.size(); ++k) scale[static_cast<std::size_t>(kept[k])] = sub[k];
  return scale;
}

// The matching scaling of values `cv` of ak's pattern (cleaned order) for
// the scale-on-delay rescue: the analysis' own matching scale, adopted or
// rejected, when they are the analysed values, else a matching's that may
// leave kRescueMaxFree of the columns free. Empty when there is none
// (structurally singular: an all-zero column, or more unmatched columns
// than that share). With `exact` the matching is complete, or there is
// none. With `skip_empty` all-zero columns are left out of the matching, with
// scale 1. cv is borrowed (moved in and back), not copied.
std::vector<double> matching_scale_of(const AnalysisKeep &ak, std::vector<double> &cv,
                                      int num_threads, bool exact = false, bool skip_empty = false) {
  if (cv.size() != ak.cleaned.row_idx.size()) return {};
  const std::vector<double> &analysed =
      !ak.matching_scale.empty() && !ak.matching_scale_partial ? ak.matching_scale
                                                               : ak.rejected_matching_scale;
  if (!analysed.empty() && cv == ak.cleaned.values) return analysed;
  if (skip_empty) {
    const std::vector<Int> kept = nonzero_columns(ak, cv);
    if (kept.size() < static_cast<std::size_t>(ak.n)) return matching_scale_of_columns(ak, cv, kept, num_threads);
  }
  CscLower C;
  C.n = ak.n;
  C.col_ptr = ak.cleaned.col_ptr;
  C.row_idx = ak.cleaned.row_idx;
  C.values = std::move(cv);
  MatchingResult mr =
      exact ? compute_symmetric_matching(C) : compute_rescue_matching_scale(C, kRescueMaxFree, num_threads);
  cv = std::move(C.values);
  return usable_scale(std::move(mr), ak.n);
}

// Every row's largest scaled entry m_i = max_j |s_i a_ij s_j| of values cv
// (cleaned order). A matching scaling s of cv has m_i = 1 in every row (all
// entries at most 1, the matched one exactly 1).
std::vector<double> scaled_row_max(const AnalysisKeep &ak, const std::vector<double> &cv,
                                   const std::vector<double> &s) {
  const std::size_t n = static_cast<std::size_t>(ak.n);
  std::vector<double> m(n, 0.0);
  for (std::size_t j = 0; j < n; ++j) {
    const double sj = s[j];
    double mj = 0.0;
    for (Int p = ak.cleaned.col_ptr[j]; p < ak.cleaned.col_ptr[j + 1]; ++p) {
      const std::size_t i = static_cast<std::size_t>(ak.cleaned.row_idx[static_cast<std::size_t>(p)]);
      const double a = std::abs(cv[static_cast<std::size_t>(p)]) * s[i] * sj;
      m[i] = std::max(m[i], a);
      mj = std::max(mj, a);
    }
    m[j] = std::max(m[j], mj);
  }
  return m;
}

// Whether a kept scale still fits, given its scaled_row_max on the new
// values: the 90th percentile over rows of |log10 m_i| is at most tol (rows
// without a nonzero left out; false when there is no other).
bool kept_scale_fits(const std::vector<double> &m, double tol) {
  // Counting the rows outside the bounds needs no logarithms and no order.
  const double hi = std::pow(10.0, tol), lo = std::pow(10.0, -tol);
  std::size_t rows = 0, off = 0;
  for (const double v : m) {
    rows += v > 0.0 ? 1 : 0;
    off += v > hi || (v > 0.0 && v < lo) ? 1 : 0;
  }
  // The percentile is the value at position (rows - 1) * 9 / 10 in order.
  return rows > 0 && off <= rows - 1 - (rows - 1) * 9 / 10;
}

// Whether every row's largest scaled entry is within kReuseNoProbeFactor of
// what it was (`was` empty: nothing to compare with).
bool rows_unchanged(const std::vector<double> &m, const std::vector<double> &was) {
  if (m.size() != was.size()) return false;
  bool same = true;
  for (std::size_t i = 0; i < m.size(); ++i)
    same &= m[i] <= kReuseNoProbeFactor * was[i] && was[i] <= kReuseNoProbeFactor * m[i];
  return same;
}

} // namespace

bool skip_trial_fallback_possible(const Control &ctrl) {
  return ctrl.skip_trial_fallback && ctrl.pivoting == Pivoting::Threshold && scale_on_delay_possible(ctrl) &&
         (ctrl.pivot_u >= kWeakPivotRatio ? ctrl.scale_on_delay_ratio : ctrl.skip_trial_rescue_ratio) >= 0.0;
}

bool scale_on_delay_reuse_passes(double probe_omega, double fresh_omega) {
  const double base = fresh_omega >= 0.0 ? std::max(fresh_omega, kReuseOmegaFloor)
                                         : std::numeric_limits<double>::infinity();
  const bool fresh_past_cap = fresh_omega > kReuseOmegaFreshMin && fresh_omega <= kReuseOmegaFreshMax;
  return probe_omega <= kReuseOmegaFactor * base && (probe_omega <= kReuseOmegaMax || fresh_past_cap);
}

double scale_on_delay_probe(const AnalysisKeep &ak, std::span<const double> cv,
                            const FactorKeep &fkeep, const Control &ctrl) {
  const std::size_t n = static_cast<std::size_t>(ak.n);
  if (cv.size() != ak.cleaned.row_idx.size()) return std::numeric_limits<double>::infinity();
  const auto &cp = ak.cleaned.col_ptr;
  const auto &ri = ak.cleaned.row_idx;
  std::vector<double> b(n, 0.0);
  // A fixed pseudo-random right-hand side (xorshift64, entries of either
  // sign with magnitudes in [0.5, 1.5)): b = A 1 was tried and measured
  // 1e-8 - 1e-6 already with a fresh scale on PGLib (no room to see a stale
  // one), b = 1 is the benchmark's own right-hand side.
  std::uint64_t z = 0x9e3779b97f4a7c15ull;
  for (std::size_t i = 0; i < n; ++i) {
    z ^= z << 13;
    z ^= z >> 7;
    z ^= z << 17;
    const double u = static_cast<double>(z >> 11) * 0x1.0p-53;
    b[i] = (u < 0.5 ? -1.0 : 1.0) * (0.5 + u);
  }
  std::vector<double> x = b;
  Control sc = ctrl;
  sc.num_threads = deterministic_mode(ctrl) ? 1 : ctrl.num_threads;
  Info si;
  Solver solver;
  if (solver.solve(fkeep, sc, si, x.data(), static_cast<int>(n), 1) != 0)
    return std::numeric_limits<double>::infinity();
  std::vector<double> r = b, d(n, 0.0);
  for (std::size_t j = 0; j < n; ++j)
    for (Int p = cp[j]; p < cp[j + 1]; ++p) {
      const std::size_t i = static_cast<std::size_t>(ri[static_cast<std::size_t>(p)]);
      const double v = cv[static_cast<std::size_t>(p)];
      r[i] -= v * x[j];
      d[i] += std::abs(v * x[j]);
      if (i != j) {
        r[j] -= v * x[i];
        d[j] += std::abs(v * x[i]);
      }
    }
  double omega = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double den = d[i] + std::abs(b[i]);
    const double e = den > 0.0 ? std::abs(r[i]) / den
                               : (r[i] == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
    // Any non-finite row (an overflowed or NaN solution) fails the probe.
    if (!std::isfinite(e)) return std::numeric_limits<double>::infinity();
    omega = std::max(omega, e);
  }
  return omega;
}

namespace {

// Positions (and count) of the exactly zero or non-finite values of cv:
// whether a matching scaling exists depends on nothing else.
std::uint64_t zero_signature(const std::vector<double> &cv) {
  std::uint64_t h = 1469598103934665603ull;  // FNV-1a over the positions
  std::uint64_t count = 0;
  for (std::size_t k = 0; k < cv.size(); ++k)
    if (cv[k] == 0.0 || !std::isfinite(cv[k])) {
      ++count;
      for (int byte = 0; byte < 8; ++byte) {
        h ^= (static_cast<std::uint64_t>(k) >> (8 * byte)) & 0xffu;
        h *= 1099511628211ull;
      }
    }
  return h ^ (count * 0x9e3779b97f4a7c15ull);
}

// A hash of the values, bit by bit (Control::skip_trial_fallback: whether
// confirmed zero pivots were confirmed on these values).
std::uint64_t value_signature(const std::vector<double> &cv) {
  std::uint64_t h = 1469598103934665603ull ^ cv.size();
  for (const double v : cv) {
    h = (h ^ smf::bit_cast<std::uint64_t>(v)) * 0x9e3779b97f4a7c15ull;
    h ^= h >> 32;
  }
  return h;
}

// Scale on delay (Control::scale_on_delay_ratio): `run(keep, ctrl, limit)`
// factors with a front-work limit. A first factorization runs as Auto
// resolves it (the analysis' matching scale with the matching ordering,
// else none) and stops once its front work exceeds the ratio times the
// delay-free one; it is then redone with the matching scaling of its
// values, which the FactorKeep keeps for this analysis together with the
// backward error of a probe solve. A later factorization of that analysis
// into that FactorKeep starts from the kept scale when it still fits the
// new values (Control::scale_on_delay_reuse_tol), under the same limit; it
// keeps that factor only if its probe's backward error is within
// kReuseOmegaFactor of the kept one and at most kReuseOmegaMax. Otherwise
// (no fit, the limit trips, or the probe fails) it computes a new matching
// scaling. All-zero columns are left out of the matching. Without a matching
// scaling (structurally singular values) the factorization is redone once
// more under the limit with pivot_u = kWeakPivotRatio, and stands if it finds
// zero pivots (GHS_indef/dtoc: at u = 0.01 a null space of 4999 is delayed
// up to a dense root of 18,000 columns; at 1e-6 351 delays); later ones of
// that zero pattern start there. Otherwise it runs as Auto resolves it, to
// the end. A first try let
// through past Control::scale_on_delay_next_ratio leaves the next one to
// run under that ratio as its limit (Control::scale_on_delay_carry: rescaled
// without a try, as after a limit trip). A first try under the full limit may
// stop earlier, at the early ratio's crossing, when its inflation so far
// projects past Control::scale_on_delay_early_proj (EarlyWorkStop); that
// stop takes the limit trip's path. Only a factorization that ran to the
// end updates the FactorKeep.
// With `retry` (Control::skip_trial_fallback) a factorization that ends with
// zero pivots is also redone with the matching scaling, and the rescaled one
// runs under a limit when retry->ratio sets one (while the trial can still
// be run); RescaleRetry says what the caller does next.
struct RescaleRetry {
  /// Limit of the rescaled factorization over the delay-free front work;
  /// negative: none.
  double ratio = -1.0;
  /// EarlyWorkStop::ratio of that factorization, with `ratio` as the
  /// projection; negative: off.
  double early_ratio = -1.0;
  /// Out: the values (cleaned order) are to be analysed again.
  bool reanalyse = false;
  /// In and out: the number of zero pivots left under an exact matching
  /// scaling, or that structurally singular values had (-1: none yet), and
  /// value_signature of those values. A factor of the same values with that
  /// many stands, and one of other values under a kept scale that fits them.
  int confirmed_zeros = -1;
  std::uint64_t confirmed_values = 0;
  /// Out, with reanalyse: whether the FactorKeep holds a finished factor
  /// (zero pivots); if not, the rescaled one was stopped and `scale` is the
  /// matching scaling it ran with.
  bool finished = false;
  std::vector<double> scale;
};
template <class Values, class Run>
FactorStatus factor_scale_on_delay(const AnalysisKeep &ak, const Control &ctrl, Info &info,
                                   FactorKeep &fkeep, Values &&values, Run &&run,
                                   RescaleRetry *retry = nullptr) {
  const auto ran = [&](FactorStatus st) {
    return st == FactorStatus::Success ||
           (st == FactorStatus::Singular && info.status == ErrorCode::SingularMatrix);
  };
  const auto now = [] { return std::chrono::steady_clock::now(); };
  const auto secs = [](auto t0, auto t1) { return std::chrono::duration<double>(t1 - t0).count(); };
  const bool reuse_on = ctrl.scale_on_delay_reuse_tol >= 0.0;
  const bool ours = fkeep.delay_analysis == ak.serial;
  const bool next = ours && fkeep.delay_next;
  std::vector<double> kept;
  double kept_omega = std::numeric_limits<double>::infinity();
  std::vector<double> kept_row_max;
  // A factor with the kept scale failed its probe.
  bool probe_failed = false;
  std::uint64_t no_matching_signature = 0;
  bool weak_pivots = false;
  // Control::static_fallback_after_cascade: an earlier factorization of
  // this analysis into this FactorKeep cascaded, so this one takes the
  // static path with no try.
  const bool fallback = ctrl.static_fallback_after_cascade;
  const bool go_static = ours && fallback && fkeep.delay_static;
  const bool no_matching = ours && !next && !go_static && fkeep.delay_scale.empty();
  const bool first_try = !ours || no_matching || next;
  if (ours) {
    kept = std::move(fkeep.delay_scale);
    kept_omega = fkeep.delay_omega;
    kept_row_max = std::move(fkeep.delay_row_max);
    no_matching_signature = fkeep.delay_signature;
    weak_pivots = fkeep.delay_weak_pivots;
  }
  fkeep.delay_weak_pivots = false;
  fkeep.delay_analysis = 0;
  fkeep.delay_next = false;
  fkeep.delay_static = false;
  fkeep.delay_scale.clear();
  fkeep.delay_row_max.clear();
  // Work outside factor_indef (value copies, the fit test, probes,
  // matchings, stopped tries): added to factor_seconds on every return.
  double extra_seconds = 0.0;
  const auto finish = [&](FactorStatus st) {
    info.factor_seconds += extra_seconds;
    return st;
  };
  std::vector<double> cv;
  bool have_cv = false;
  const auto get_values = [&] {
    if (!have_cv) {
      const auto t0 = now();
      cv = values();
      have_cv = true;
      extra_seconds += secs(t0, now());
    }
  };
  const double free_work = delay_free_front_work(ak);
  const double limit = std::floor(ctrl.scale_on_delay_ratio * free_work);
  // RescaleRetry: the zero pivots of the factor to be redone, else -1.
  int zeros = -1;
  const auto confirmed = [&](bool kept_scale) {
    if (info.num_zero != retry->confirmed_zeros) return false;
    if (kept_scale) return true;
    get_values();
    return value_signature(cv) == retry->confirmed_values;
  };
  const auto redo_zeros = [&](FactorStatus st, bool kept_scale) {
    if (retry == nullptr || st != FactorStatus::Singular || !ran(st) || info.num_zero <= 0 || confirmed(kept_scale))
      return false;
    zeros = info.num_zero;
    extra_seconds += info.factor_seconds;
    info.delay_try_seconds += info.factor_seconds;
    return true;
  };
  // Control::static_fallback_after_cascade: a static-path factorization of
  // these values, scaled as Auto resolves it (never with a rescue's matching
  // scale: on pde_control_120 rec at 8T the tripped factor's scale on the
  // later values took 627 perturbed pivots and an unrefined omega of 5e-2;
  // unscaled, none and 7e-11). It is kept only when it perturbed no pivot
  // and its growth stays within kStaticMaxGrowth: unscaled static pivoting
  // of a badly scaled KKT perturbs hundreds to tens of thousands of pivots
  // (PGLib OPF, COPS catmix / glider / pinene / rocket: singular or
  // inaccurate), which only the matching scaling avoids. A rejected one is
  // spent work (a stopped try) and the rescue follows; the sequence then
  // goes on from that rescue's kept scale, never static again.
  // Returns true when st is final: the static factor kept, or a hard error
  // (allocation, invalid values) that the rescue would only repeat.
  const auto try_static = [&](FactorStatus &st) {
    st = run(ak, static_path_control(ctrl), -1.0);
    if (!ran(st)) return true;
    if (st == FactorStatus::Success && info.static_pivots == 0 &&
        info.pivot_growth <= kStaticMaxGrowth) {
      fkeep.static_path = true;
      info.static_fallback = 1;
      fkeep.delay_analysis = ak.serial;
      fkeep.delay_static = true;
      return true;
    }
    extra_seconds += info.factor_seconds;
    info.delay_try_seconds += info.factor_seconds;
    info.delay_stops = 1;
    info.static_rejects = 1;
    // Never again for this analysis and FactorKeep, whatever follows (also
    // when the rescue finds no matching scaling and re-arms the tries).
    fkeep.static_rejected_analysis = ak.serial;
    return false;
  };
  // Values without a matching scaling are singular, whatever the threshold:
  // a looser one costs only the accuracy of a solve with that singular factor
  // (Control::continue_on_singular). True when it found zero pivots within
  // the limit: the factor stands.
  const auto try_weak_pivots = [&](FactorStatus &st) {
    Control c = ctrl;
    c.pivot_u = kWeakPivotRatio;
    st = run(ak, c, limit);
    if (st == FactorStatus::Singular && ran(st) && info.num_zero > 0) {
      fkeep.delay_analysis = ak.serial;
      fkeep.delay_signature = zero_signature(cv);
      fkeep.delay_weak_pivots = true;
      return true;
    }
    extra_seconds += info.factor_seconds;
    info.delay_try_seconds += info.factor_seconds;
    info.delay_stops = 1;
    return false;
  };
  if (no_matching) {
    // These values' zero pattern had no matching scaling: while it is the
    // same there is still none, so no early stop and no check of the zero
    // pivots, only the limit (other values of that pattern may cascade).
    get_values();
    if (zero_signature(cv) == no_matching_signature) {
      if (weak_pivots && ctrl.pivot_u > kWeakPivotRatio) {
        FactorStatus st;
        if (try_weak_pivots(st)) return finish(st);
      }
      const FactorStatus st = run(ak, ctrl, limit);
      if (st != FactorStatus::MaxPivotDelays) {
        if (ran(st)) {
          fkeep.delay_analysis = ak.serial;
          fkeep.delay_signature = no_matching_signature;
        }
        return finish(st);
      }
      extra_seconds += info.factor_seconds;
      info.delay_try_seconds += info.factor_seconds;
      info.delay_stops = 1;
      goto rescale;
    }
  }
  if (go_static) {
    FactorStatus st;
    if (try_static(st)) return finish(st);
    goto rescale;
  }
  if (!first_try && reuse_on) {
    // Start from the kept scale while it still fits the new values.
    get_values();
    const auto t0 = now();
    std::vector<double> row_max;
    if (cv.size() == ak.cleaned.row_idx.size()) row_max = scaled_row_max(ak, cv, kept);
    const bool fits = kept_scale_fits(row_max, ctrl.scale_on_delay_reuse_tol);
    extra_seconds += secs(t0, now());
    if (fits) {
      Control c = ctrl;
      c.scaling = ScalingMethod::UserSupplied;
      c.user_scale = kept.data();
      const FactorStatus st = run(ak, c, limit);
      if (st != FactorStatus::MaxPivotDelays && !ran(st)) return finish(st);
      if (redo_zeros(st, true)) goto rescale;
      if (st != FactorStatus::MaxPivotDelays) {
        // A factor with zero pivots (Singular) has no solve to probe: it
        // stands on the fit test and the work limit. Otherwise the probe's
        // error must stay within kReuseOmegaFactor of the fresh one (no
        // fresh one recorded: only the cap applies) and under the cap,
        // unless the fresh one was above it. The scaled matrix a probe
        // passed on stands for the later ones close to it.
        bool pass = st == FactorStatus::Singular || rows_unchanged(row_max, kept_row_max);
        if (!pass) {
          const auto tp = now();
          const double omega = scale_on_delay_probe(ak, cv, fkeep, ctrl);
          extra_seconds += secs(tp, now());
          pass = scale_on_delay_reuse_passes(omega, kept_omega);
          probe_failed = !pass;
          if (pass) kept_row_max = std::move(row_max);
        }
        if (pass) {
          info.scaling_used = static_cast<int>(ScalingMethod::Matching);
          fkeep.delay_analysis = ak.serial;
          fkeep.delay_scale = std::move(kept);
          fkeep.delay_omega = kept_omega;
          fkeep.delay_row_max = std::move(kept_row_max);
          return finish(st);
        }
      }
      // The limit tripped or the probe failed: this try is spent.
      extra_seconds += info.factor_seconds;
      info.delay_try_seconds += info.factor_seconds;
      info.delay_stops = 1;
    }
  } else if (first_try || !reuse_on) {
    if (first_try) {
      // Control::scale_on_delay_carry: after a costly let-through (and while
      // the next limit is on) no next try; the matching scaling of these
      // values follows directly, as after a limit trip.
      if (next && ctrl.scale_on_delay_carry && ctrl.scale_on_delay_next_ratio >= 0.0)
        goto rescale;
      // First try: as Auto resolves it, under the work limit (the tighter
      // one after a costly factorization, Control::scale_on_delay_next_ratio).
      const double try_limit =
          next && ctrl.scale_on_delay_next_ratio >= 0.0
              ? std::min(limit, std::floor(ctrl.scale_on_delay_next_ratio * free_work))
              : limit;
      // Control::scale_on_delay_early_ratio: a try whose limit is above
      // the early ratio may stop at its crossing (EarlyWorkStop), as a
      // limit trip. A next try (FactorKeep::delay_next) uses
      // Control::scale_on_delay_next_early_ratio instead (off by default).
      EarlyWorkStop early;
      if (!next && ctrl.scale_on_delay_early_ratio >= 0.0 &&
          try_limit > std::floor(ctrl.scale_on_delay_early_ratio * free_work))
        early = {free_work, ctrl.scale_on_delay_early_ratio, ctrl.scale_on_delay_early_proj};
      if (next && ctrl.scale_on_delay_next_early_ratio >= 0.0 &&
          try_limit > std::floor(ctrl.scale_on_delay_next_early_ratio * free_work))
        early = {free_work, ctrl.scale_on_delay_next_early_ratio,
                 ctrl.scale_on_delay_next_early_proj};
      const FactorStatus st = run(ak, ctrl, try_limit, early);
      if (redo_zeros(st, false)) goto rescale;
      if (st != FactorStatus::MaxPivotDelays) {
        // Let through, but costly: the next one runs under the tighter limit.
        if (ran(st) && ctrl.scale_on_delay_next_ratio >= 0.0 &&
            info.front_work > ctrl.scale_on_delay_next_ratio * free_work) {
          // A partial matching's scale (AnalysisKeep::matching_scale_partial)
          // is not the values' own matching scaling: the next one stays armed.
          bool own_scale = false;
          if (info.scaling_used == static_cast<int>(ScalingMethod::Matching) &&
              !ak.matching_scale_partial) {
            get_values();
            own_scale = cv == ak.cleaned.values;
          }
          if (!own_scale) {
            fkeep.delay_analysis = ak.serial;
            // Control::static_fallback_after_cascade: the later ones take
            // the static path instead of a next try or a carried rescale.
            const bool to_static = fallback && fkeep.static_rejected_analysis != ak.serial;
            (to_static ? fkeep.delay_static : fkeep.delay_next) = true;
          }
        }
        return finish(st);
      }
      extra_seconds += info.factor_seconds;
      info.delay_try_seconds += info.factor_seconds;
      info.delay_stops = 1;
      // A limit trip counts the front past the limit; within it, the early
      // crossing stopped the try.
      if (early.on() && info.front_work <= try_limit) info.delay_early_stops = 1;
      // Control::static_fallback_after_cascade: the factor that tripped is
      // redone on the static path, and so are the later ones, while it
      // holds (try_static). (Finishing it with the rescue instead cost
      // pde_control_120 rec at 8T 4 ms of matching and a 10 ms scaled
      // refactor against a 7 ms static one.)
      if (fallback && fkeep.static_rejected_analysis != ak.serial) {
        FactorStatus st;
        if (try_static(st)) return finish(st);
      }
    }
  }
rescale:
  // A new matching scaling of these values.
  get_values();
  const auto t0 = now();
  std::vector<double> scale =
      matching_scale_of(ak, cv, deterministic_mode(ctrl) ? 1 : ctrl.num_threads, false, zeros < 0);
  info.delay_matching_seconds = secs(t0, now());
  extra_seconds += info.delay_matching_seconds;
  FactorStatus st;
  if (scale.empty() && zeros >= 0) {  // structurally singular: the zero-pivot factor stands
    fkeep.delay_analysis = ak.serial;
    fkeep.delay_signature = zero_signature(cv);
    retry->confirmed_zeros = zeros;
    retry->confirmed_values = value_signature(cv);
    info.factor_seconds = 0.0;  // extra_seconds has it
    return finish(FactorStatus::Singular);
  }
  if (scale.empty()) {
    if (ctrl.pivot_u > kWeakPivotRatio && try_weak_pivots(st)) return finish(st);
    st = run(ak, ctrl, -1.0);
    if (ran(st)) {  // no matching scaling: unarmed while the zero pattern holds
      fkeep.delay_analysis = ak.serial;
      fkeep.delay_signature = zero_signature(cv);
    }
  } else {
    Control c = ctrl;
    c.scaling = ScalingMethod::UserSupplied;
    c.user_scale = scale.data();
    if (retry != nullptr && retry->ratio >= 0.0) {
      EarlyWorkStop early;
      if (retry->early_ratio >= 0.0 && retry->early_ratio < retry->ratio)
        early = {free_work, retry->early_ratio, retry->ratio};
      st = run(ak, c, std::floor(retry->ratio * free_work), early);
    } else {
      st = run(ak, c, -1.0);
    }
    info.delay_rescales = 1;
    // A stop at Control::cascade_stop_ratio alone is the caller's: final.
    const bool own_stop = retry != nullptr && st == FactorStatus::MaxPivotDelays && retry->ratio >= 0.0 &&
                          (info.cascade_stop == 0 || info.front_work > std::floor(retry->ratio * free_work));
    if (own_stop) {
      retry->reanalyse = true;
      retry->scale = std::move(scale);
      info.delay_stops = 1;
      info.delay_try_seconds += info.factor_seconds;
      return finish(st);
    }
    // Zero pivots under the scale of a matching that may leave columns free
    // do not show that the matrix is singular (cops_pinene_400 at u = 0.01:
    // 2 of them, none under the exact matching's scale).
    if (retry != nullptr && st == FactorStatus::Singular && ran(st) && info.num_zero > 0 && !confirmed(false))
      retry->reanalyse = retry->finished = true;
    if (ran(st)) {
      info.scaling_used = static_cast<int>(ScalingMethod::Matching);
      // Do not run an eager probe on a fresh matching: a later reuse checks
      // its own probe against kReuseOmegaMax (scale_on_delay_reuse_passes with
      // fresh_omega = -1), avoiding wasted probes on cold solves and on steps
      // whose scale fails staleness on the next factorization.
      fkeep.delay_analysis = ak.serial;
      fkeep.delay_scale = std::move(scale);
      fkeep.delay_omega = -1.0;
      // After a failed probe the fresh scale is probed too. When it is well
      // past the cap as well (kReuseOmegaFreshMin), the matrix is the cause
      // and not the kept scale: later probes compare with this error.
      if (probe_failed && st == FactorStatus::Success) {
        const auto tp = now();
        const double omega = scale_on_delay_probe(ak, cv, fkeep, ctrl);
        extra_seconds += secs(tp, now());
        if (omega > kReuseOmegaFreshMin && omega <= kReuseOmegaFreshMax) {
          fkeep.delay_omega = omega;
          fkeep.delay_row_max = scaled_row_max(ak, cv, fkeep.delay_scale);
        }
      }
    }
  }
  return finish(st);
}

// The values `cv` of ak's pattern (cleaned order) analysed as ak would have
// been had the gate not skipped its matching trial (Control::
// skip_trial_fallback). Null unless the trial adopts its matching ordering.
// Its matching scale belongs to cv, not to the analysed values it carries: if
// they differ it is marked partial (applied, with the rescue armed).
// `rejected_scale`: see matching_reanalysis.
std::shared_ptr<AnalysisKeep> trial_reanalysis(const AnalysisKeep &ak, std::vector<double> cv, const Control &ctrl,
                                               std::vector<double> &rejected_scale) {
  const bool analysed_values = cv == ak.cleaned.values;
  Control c = ak.skip_fallback->control;
  if (deterministic_mode(ctrl)) {
    c.deterministic = true;
    c.num_threads = ctrl.num_threads;
  }
  c.skip_trial_gate = false;
  c.slack_elimination = SlackElimination::Off;
  c.scalar_ldlt = false;
  std::shared_ptr<AnalysisKeep> re = matching_reanalysis(ak, std::move(cv), c, &rejected_scale);
  if (re && !analysed_values) re->matching_scale_partial = true;
  return re;
}

// Where the decision of Control::skip_trial_fallback on `ak` is kept.
SkipTrialFallback &fallback_state(const AnalysisKeep &ak, const Control &ctrl, FactorKeep &fkeep) {
  if (!deterministic_mode(ctrl)) return *ak.skip_fallback;
  if (!fkeep.skip_fallback || fkeep.skip_fallback_analysis != ak.serial) {
    fkeep.skip_fallback = std::make_shared<SkipTrialFallback>();
    fkeep.skip_fallback_analysis = ak.serial;
  }
  return *fkeep.skip_fallback;
}

// The rescue a skipped trial leaves armed: the plain one where it holds, else
// the gate's own (Control::skip_trial_rescue_ratio): no early stop, no
// tightened next limit, no static fallback; only a delay cascade past that
// limit pays for a matching.
template <class Values, class Run>
FactorStatus factor_rescue(const AnalysisKeep &ak, const Control &ctrl, Info &info, FactorKeep &fkeep,
                           Values &&values, Run &&run, RescaleRetry *retry = nullptr) {
  if (scale_on_delay_armed(ak, ctrl)) return factor_scale_on_delay(ak, ctrl, info, fkeep, values, run, retry);
  Control c = ctrl;
  c.scale_on_delay_ratio = ctrl.skip_trial_rescue_ratio;
  c.scale_on_delay_early_ratio = -1.0;
  c.scale_on_delay_next_ratio = -1.0;
  c.static_fallback_after_cascade = false;
  const FactorStatus st = factor_scale_on_delay(ak, c, info, fkeep, values, run, retry);
  info.skip_trial_rescues = info.delay_rescales;
  return st;
}

// Control::skip_trial_fallback on an analysis whose trial was skipped: the
// rescue, then at most once per analysis a new one with the trial.
template <class Values, class Run>
FactorStatus factor_with_trial_fallback(const AnalysisKeep &ak, const Control &ctrl, Info &info, FactorKeep &fkeep,
                                        Values &&values, Run &&run) {
  SkipTrialFallback &fb = fallback_state(ak, ctrl, fkeep);
  // An analysis with the trial's ordering is factored as if analyse() had
  // returned it.
  const auto run_reanalysed = [&](const AnalysisKeep &re) {
    const FactorStatus st = scale_on_delay_armed(re, ctrl)
                                ? factor_scale_on_delay(re, ctrl, info, fkeep, values, run)
                                : run(re, ctrl, -1.0);
    info.ordering_used = static_cast<int>(OrderingMethod::Matching);
    return st;
  };
  std::shared_ptr<const AnalysisKeep> re;
  RescaleRetry retry;
  bool decided;
  {
    std::lock_guard<std::mutex> lock(fb.mutex);
    decided = fb.decided;
    re = fb.analysis;
    retry.confirmed_zeros = fb.confirmed_zeros;
    retry.confirmed_values = fb.confirmed_values;
  }
  if (re) return run_reanalysed(*re);
  // Decided for the base ordering: only the check of zero pivots is left.
  if (!decided) {
    retry.ratio = ctrl.skip_trial_fallback_ratio;
    retry.early_ratio = ctrl.skip_trial_fallback_early_ratio;
  }
  const FactorStatus st = factor_rescue(ak, ctrl, info, fkeep, values, run, &retry);
  const auto confirm_zeros = [&](int zeros, std::uint64_t signature) {
    std::lock_guard<std::mutex> lock(fb.mutex);
    fb.confirmed_zeros = zeros;
    fb.confirmed_values = signature;
  };
  if (!retry.reanalyse) {
    if (st == FactorStatus::Singular && info.num_zero == retry.confirmed_zeros)
      confirm_zeros(retry.confirmed_zeros, retry.confirmed_values);
    return st;
  }
  const auto now = [] { return std::chrono::steady_clock::now(); };
  const auto since = [&](auto t0) { return std::chrono::duration<double>(now() - t0).count(); };
  const int rescues = info.skip_trial_rescues;
  double seconds = info.factor_seconds;
  FactorStatus st2 = st;
  std::vector<double> cv = values();
  const auto singular = [&] {
    return st2 == FactorStatus::Singular && info.status == ErrorCode::SingularMatrix && info.num_zero > 0;
  };
  // The base ordering with the given scale, to the end.
  const auto run_scaled = [&](std::vector<double> scale) {
    Control c = ctrl;
    c.scaling = ScalingMethod::UserSupplied;
    c.user_scale = scale.data();
    st2 = run(ak, c, -1.0);
    seconds += info.factor_seconds;
    if (st2 != FactorStatus::Success && st2 != FactorStatus::Singular) return;
    info.scaling_used = static_cast<int>(ScalingMethod::Matching);
    fkeep.delay_analysis = ak.serial;
    fkeep.delay_scale = std::move(scale);
    fkeep.delay_omega = -1.0;
    fkeep.delay_row_max.clear();
  };
  // Zero pivots under the rescue's scale: the scale of an exact matching.
  // False when there is none (structurally singular: the factor stands).
  bool exact = false;
  const auto run_exact = [&] {
    const auto t0 = now();
    std::vector<double> scale = matching_scale_of(ak, cv, 1, true);
    seconds += since(t0);
    exact = true;
    if (scale.empty()) return false;
    run_scaled(std::move(scale));
    return true;
  };
  bool analyse = !retry.finished;
  if (retry.finished) analyse = run_exact() && singular() && !decided;
  if (analyse) {
    const auto t0 = now();
    std::vector<double> trial_scale;
    {
      // A factorization of the same analysis on another thread waits here
      // and takes what this one finds.
      std::lock_guard<std::mutex> lock(fb.mutex);
      if (!fb.decided) {
        fb.analysis = trial_reanalysis(ak, cv, ctrl, trial_scale);
        fb.decided = true;
        info.skip_trial_fallbacks = 1;
      }
      re = fb.analysis;
    }
    seconds += since(t0);
    if (re) {
      const double matching_seconds = info.delay_matching_seconds;
      info.delay_matching_seconds = 0.0;
      st2 = run_reanalysed(*re);
      info.delay_matching_seconds += matching_seconds;
      seconds += info.factor_seconds;
    } else if (!retry.finished) {
      // The trial keeps the base ordering: the stopped factorization, with
      // the trial's scale when its matching is exact.
      exact = !trial_scale.empty();
      run_scaled(exact ? std::move(trial_scale) : std::move(retry.scale));
      if (singular() && !exact) run_exact();
    }
  }
  if (!re && singular()) confirm_zeros(info.num_zero, value_signature(cv));
  info.factor_seconds = seconds;
  info.delay_rescales = 1;
  if (!retry.finished) info.delay_stops = 1;
  info.skip_trial_rescues = rescues;
  return st2;
}

// The analysis to use for a factorization that cannot run the fallback, on an
// analysis whose trial was skipped only because of it
// (SkipTrialFallback::owed): the trial runs now, if nothing has decided yet.
// Null when the base ordering stands. `ran`: this call ran it. Values that
// cannot be factored (wrong size, not finite) decide nothing: the
// factorization reports them.
template <class Values>
std::shared_ptr<const AnalysisKeep> owed_trial(const AnalysisKeep &ak, const Control &ctrl, FactorKeep &fkeep,
                                               Values &&values, bool &ran) {
  SkipTrialFallback &fb = fallback_state(ak, ctrl, fkeep);
  std::lock_guard<std::mutex> lock(fb.mutex);
  if (!fb.decided && ak.skip_fallback->owed) {
    std::vector<double> cv = values();
    if (cv.size() != ak.cleaned.row_idx.size() ||
        !std::all_of(cv.begin(), cv.end(), [](double v) { return std::isfinite(v); }))
      return nullptr;
    std::vector<double> rejected_scale;
    fb.analysis = trial_reanalysis(ak, std::move(cv), ctrl, rejected_scale);
    fb.decided = true;
    ran = true;
  }
  return fb.analysis;
}

// Indefinite factor() with the realized-delay matching trigger and the
// scale-on-delay trigger: `run(keep, ctrl, work_limit)` factors with a
// given analysis. A keep that already holds a matching re-analysis factors
// with it; otherwise, under RealizedDelays, a factor that delays more than
// kRealizedDelayShare * n pivots re-analyses once with the matching ordering
// and factors again. When the RealizedDelays trigger is not pending,
// Control::scale_on_delay_ratio may apply (factor_scale_on_delay). `values`
// (called only when a trigger fires) gives the factored values in cleaned
// order. The normal path adds no work.
template <class Values, class Run>
FactorStatus factor_without_fallback(const AnalysisKeep &ak, const Control &ctrl,
                                     Info &info, FactorKeep &fkeep, Values &&values,
                                     Run &&run) {
  // Control::pivoting = Static (the fast mode): every factorization on the
  // static path, no rescue. Unlike the cascade fallback's static path, a
  // pivot raised from an exact zero counts by the sign of its perturbed
  // value (+), as PARDISO counts it: a zero-diagonal KKT (PGLib, COPS,
  // stokes) raises one per zero diagonal block entry it meets first, and
  // static_zero_stays_zero would report every such factor Singular. Only the
  // inertia accounting differs; the factor's values are the same. The
  // caller's own static_zero_stays_zero is kept (false by default; IpmSession's
  // regularized mode sets it, and its accounting stays its own), and so are
  // fallback fronts' hybrid accounting (fallback_static_pivot_tol > 0).
  if (ctrl.pivoting == Pivoting::Static) {
    const AnalysisKeep &k = ak.matching_reanalysis ? *ak.matching_reanalysis : ak;
    Control sc = static_path_control(ctrl);
    sc.static_zero_stays_zero = ctrl.static_zero_stays_zero;
    const FactorStatus st = run(k, sc, -1.0);
    if (ak.matching_reanalysis) info.ordering_used = static_cast<int>(OrderingMethod::Matching);
    // No rescue state survives a static factorization.
    fkeep.delay_analysis = 0;
    fkeep.delay_next = false;
    fkeep.delay_static = false;
    fkeep.delay_scale.clear();
    if (st == FactorStatus::Success || st == FactorStatus::Singular) {
      fkeep.static_path = true;
      info.static_fallback = 1;
    }
    return st;
  }
  if (ak.matching_reanalysis) {
    const FactorStatus st = run(*ak.matching_reanalysis, ctrl, -1.0);
    info.ordering_used = static_cast<int>(OrderingMethod::Matching);
    return st;
  }
  const bool realized_pending = ctrl.matching_trigger == MatchingTrigger::RealizedDelays &&
                                ak.matching_trigger_eligible && !ak.matching_reanalysis_tried;
  if (!realized_pending && scale_on_delay_armed(ak, ctrl))
    return factor_scale_on_delay(ak, ctrl, info, fkeep, values, run);
  // The skip-trial gate's safety net.
  if (!realized_pending && skip_trial_rescue_armed(ak, ctrl))
    return factor_rescue(ak, ctrl, info, fkeep, values, run);
  // delayed_pivots is reset at the start of a factorization: an input error
  // returns before that (status != Success), so only a factorization that
  // ran to the end (Success, or Singular reported as SingularMatrix; an
  // input or allocation error reports its own ErrorCode) may fire it.
  info.delayed_pivots = 0;
  info.aptp_failed_columns = 0;
  const FactorStatus st = run(ak, ctrl, -1.0);
  const bool ran = st == FactorStatus::Success ||
                   (st == FactorStatus::Singular && info.status == ErrorCode::SingularMatrix);
  if (!realized_pending || !ran ||
      static_cast<double>(info.delayed_pivots) <= kRealizedDelayShare * static_cast<double>(ak.n))
    return st;
  ak.matching_reanalysis_tried = true;
  const double first_seconds = info.factor_seconds;
  const auto t0 = std::chrono::steady_clock::now();
  Control mc = ctrl;
  mc.ordering = OrderingMethod::Matching;
  std::shared_ptr<AnalysisKeep> re = matching_reanalysis(ak, values(), mc);
  const double analyse_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (!re) return st;
  ak.matching_reanalysis = std::move(re);
  const FactorStatus st2 = run(*ak.matching_reanalysis, ctrl, -1.0);
  // factor_seconds covers the whole call: both factorizations and the
  // re-analysis between them.
  info.factor_seconds += first_seconds + analyse_seconds;
  info.matching_reanalyses = 1;
  info.ordering_used = static_cast<int>(OrderingMethod::Matching);
  return st2;
}

// Every trigger of an indefinite factor(): Control::skip_trial_fallback on an
// analysis whose trial was skipped under it, else factor_without_fallback.
template <class Values, class Run>
FactorStatus factor_with_matching_trigger(const AnalysisKeep &ak, const Control &ctrl,
                                          Info &info, FactorKeep &fkeep, Values &&values,
                                          Run &&run) {
  info.matching_reanalyses = 0;
  info.skip_trial_rescues = 0;
  info.skip_trial_fallbacks = 0;
  // A FactorKeep that moves to another analysis gives up its own re-analysis
  // (fallback_state): it must not point there when this factorization fails.
  struct Release {
    FactorKeep &fkeep;
    std::shared_ptr<SkipTrialFallback> old;
    ~Release() {
      if (old && old != fkeep.skip_fallback && old->analysis && fkeep.analysis == old->analysis.get())
        fkeep.analysis = nullptr;
    }
  } release{fkeep, fkeep.skip_fallback};
  if (ak.skip_fallback && !skip_trial_fallback_possible(ctrl)) {
    const auto t0 = std::chrono::steady_clock::now();
    bool trial = false;
    const std::shared_ptr<const AnalysisKeep> re = owed_trial(ak, ctrl, fkeep, values, trial);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // Neither is marked as skipped with a fallback: no further recursion.
    const FactorStatus st = re ? factor_with_matching_trigger(*re, ctrl, info, fkeep, values, run)
                               : factor_without_fallback(ak, ctrl, info, fkeep, values, run);
    if (re) info.ordering_used = static_cast<int>(OrderingMethod::Matching);
    if (trial) {
      info.skip_trial_fallbacks = 1;
      info.factor_seconds += seconds;
    }
    return st;
  }
  if (ak.skip_fallback && !ak.matching_reanalysis)
    return factor_with_trial_fallback(ak, ctrl, info, fkeep, values, run);
  return factor_without_fallback(ak, ctrl, info, fkeep, values, run);
}

} // namespace

// Control::slack_elimination: factor through the analysis' slack plan
// (slack_elimination.hpp), the cleaned values `cv`. False when it does not
// run (not armed, the plan given up on, a pair's pivot failing, or the
// reduced factorization not succeeding cleanly): the caller factors the full
// matrix as without the plan.
static bool factor_slack(const Solver &solver, const AnalysisKeep &ak, std::vector<double> cv,
                         const Control &ctrl, Info &info, FactorKeep &fkeep, NumericWorkspace &ws,
                         FactorStatus &st) {
  if (!slack_armed(ak, ctrl) || ak.slack_fallbacks_in_row >= kSlackMaxFallbacks) return false;
  const SlackPlan &plan = *ak.slack;
  if (cv.size() != ak.cleaned.row_idx.size()) return false;
  auto sf = std::make_shared<SlackFactor>();
  sf->plan = ak.slack;
  int pos = 0, neg = 0;
  const bool passed = slack_pair_pass(plan, cv.data(), ctrl, ws.slack_values, *sf, pos, neg);
  if (const char *tr = std::getenv("SMF_SLACK_TRACE"); tr != nullptr)
    std::fprintf(stderr, "[slack] pairs %zu fails %d max_growth %.3e max_slack %.3e%s\n", plan.pairs.size(),
                 sf->fails, sf->max_growth, sf->max_slack, passed ? "" : " -> full matrix");
  if (!passed) {
    ++ak.slack_fallbacks_in_row;
    info.slack_fallbacks = 1;
    return false;
  }
  Control rc = ctrl;
  rc.slack_elimination = SlackElimination::Off;
  if (!ws.slack_ws) ws.slack_ws = std::make_shared<NumericWorkspace>();
  const Info before = info;
  // One pool for both workspaces while both matrices take the same number of
  // threads, else each keeps its own (ensure_pool() replaces only the pointer
  // of the workspace that factors).
  NumericWorkspace &rws = *ws.slack_ws;
  if (!rws.pool) rws.pool = ws.pool;
  st = solver.factor(*plan.reduced, std::span<const double>(ws.slack_values), rc, info, fkeep, rws);
  if (!ws.pool) ws.pool = rws.pool;
  // The full matrix needs more memory still.
  if (st != FactorStatus::Success && info.status == ErrorCode::AllocationError) return true;
  // Only a clean factorization of the reduced matrix stands: the pairs'
  // accumulated updates can make it numerically singular (or fail it
  // otherwise) where the full matrix factors cleanly, so any other outcome
  // takes the full matrix, as a pair failing the guard does.
  // The inertia guard: a reduced pivot at the rounding level of the update
  // magnitude accumulated on its rows (SlackFactor::acc) has an untrustworthy
  // sign (the updates can bury a small eigenvalue of the states' block), so
  // the factorization takes the full matrix. The pivots are the reduced
  // factor's D (of its scaled matrix: acc scales by s_i^2). A D entry's rows
  // are pivot indices of the factor's own final order, which fkeep.perm maps
  // to reduced rows on every engine (the lean engines: the analysis order;
  // the legacy tree-parallel one: its numerical order; a matching
  // re-analysis: its own order).
  int buried = 0;
  if (st == FactorStatus::Success && info.num_zero == 0) {
    const double eps = std::numeric_limits<double>::epsilon();
    const bool scaled = fkeep.scale.size() == static_cast<std::size_t>(plan.nr);
    const auto noise = [&](Int piv) -> double {
      if (piv < 0 || static_cast<std::size_t>(piv) >= fkeep.perm.size()) return std::numeric_limits<double>::infinity();
      const Int r = fkeep.perm[static_cast<std::size_t>(piv)];
      if (r < 0 || r >= plan.nr) return std::numeric_limits<double>::infinity();
      const double s = scaled ? fkeep.scale[static_cast<std::size_t>(r)] : 1.0;
      return kSlackPivotNoise * eps * sf->acc[static_cast<std::size_t>(r)] * s * s;
    };
    Int covered = 0;
    for (const DiagSolveEntry &e : fkeep.diag()) {
      if (e.tag == 2) {
        covered += 2;
        // Its smaller eigenvalue |det| / lambda_max, from the block normalized by
        // its largest entry (no under- or overflow of the products).
        const double m = std::max({std::abs(e.d00), std::abs(e.d10), std::abs(e.d11)});
        const double a = m > 0.0 ? e.d00 / m : 0.0, c = m > 0.0 ? e.d11 / m : 0.0, b = m > 0.0 ? e.d10 / m : 0.0;
        const double lmax = 0.5 * std::abs(a + c) + std::hypot(0.5 * (a - c), b);
        const double lmin = lmax > 0.0 ? m * (std::abs(a * c - b * b) / lmax) : 0.0;
        if (!(lmin > std::max(noise(e.row0), noise(e.row1)))) ++buried;
      } else {
        covered += 1;
        if (!(std::abs(e.d00) > noise(e.row0))) ++buried;
      }
    }
    if (covered != plan.nr) buried = std::max(buried, 1);  // pivots not all visible: no certificate
  }
  if (st != FactorStatus::Success || info.num_zero != 0 || buried != 0) {
    if (std::getenv("SMF_SLACK_TRACE") != nullptr)
      std::fprintf(stderr, "[slack] reduced factor status %d zero %d buried %d -> full matrix\n",
                   static_cast<int>(st), info.num_zero, buried);
    info = before;
    ++ak.slack_fallbacks_in_row;
    info.slack_fallbacks = 1;
    return false;
  }
  ak.slack_fallbacks_in_row = 0;
  // The full matrix, for the solve's accuracy check (Control::slack_omega_target).
  if (ctrl.slack_omega_target > 0.0 && plan.clean_ptr.size() == static_cast<std::size_t>(plan.n_full) + 1) {
    sf->cv = std::move(cv);
    sf->ctrl = ctrl;
    sf->ctrl.slack_elimination = SlackElimination::Off;
  }
  fkeep.slack = std::move(sf);
  info.num_positive += pos;
  info.num_negative += neg;
  info.numerical_rank += pos + neg;
  info.slack_pairs = static_cast<int>(plan.pairs.size());
  return true;
}

namespace {

// Control::scalar_ldlt: factor `values` (null: the analysed matrix's own)
// with the analysis' scalar factorization. True when it produced fkeep's
// factor (st is then Success); false to run the multifrontal path, after a
// pivot it could not take (info.scalar_fallbacks) or when it does not apply.
bool factor_scalar(const AnalysisKeep &ak, const FactorValues *values, const Control &ctrl,
                   Info &info, FactorKeep &fkeep, FactorStatus &st) {
  fkeep.scalar_active = false;
  const std::size_t nnz = ak.cleaned.row_idx.size();
  const bool mapped = values && values->original_layout && !ak.orig_to_clean_idx.empty();
  // Diagonal regularization is the multifrontal factorization's (it adds
  // to the values after its scaling).
  if (!ctrl.scalar_ldlt || !ak.scalar || ctrl.max_negative_pivots >= 0 ||
      ctrl.reg_diag_sign != nullptr || fkeep.scalar_rejected_analysis == ak.serial ||
      (values ? (values->data == nullptr ||
                 values->size != (mapped ? ak.orig_to_clean_idx.size() : nnz))
              : ak.cleaned.values.size() != nnz)) {
    if (fkeep.scalar && fkeep.scalar_analysis != ak.serial) fkeep.scalar.reset();
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  // Refactorizations write into this FactorKeep's own numbers; a copy of
  // the FactorKeep shares them until one of the two factors again.
  if (!fkeep.scalar || fkeep.scalar_analysis != ak.serial || fkeep.scalar.use_count() > 1) {
    auto sf = std::make_shared<ScalarFactor>();
    sf->ldlt = *ak.scalar;
    fkeep.scalar = std::move(sf);
    fkeep.scalar_analysis = ak.serial;
  }
  ScalarLdlt &f = fkeep.scalar->ldlt;
  // The values in the cleaned entry order: the caller's array when it is
  // already in that order, else summed into the factor's own copy.
  std::span<const double> cv;
  if (!values) {
    cv = ak.cleaned.values;
  } else if (!mapped) {
    cv = std::span<const double>(values->data, values->size);
  } else {
    std::vector<double> &own = fkeep.scalar->values;
    own.assign(nnz, 0.0);
    for (std::size_t k = 0; k < values->size; ++k) {
      const Int c = ak.orig_to_clean_idx[k];
      if (c >= 0) own[static_cast<std::size_t>(c)] += values->data[k];
    }
    cv = own;
  }
  const bool posdef = ctrl.matrix_type == MatrixType::RealSymmetricPositiveDefinite;
  if (f.factor(cv) != ErrorCode::Success || (posdef && f.num_negative() > 0)) {
    fkeep.scalar.reset();
    fkeep.scalar_rejected_analysis = ak.serial;
    info.scalar_fallbacks = 1;
    return false;
  }
  const Int n = ak.n;
  fkeep.scalar_active = true;
  fkeep.n = n;
  fkeep.analysis = &ak;
  fkeep.status = FactorStatus::Success;
  fkeep.perm.assign(ak.perm.begin(), ak.perm.end());
  fkeep.iperm.assign(ak.iperm.begin(), ak.iperm.end());
  // Nothing of an earlier multifrontal factor in here is current any more.
  fkeep.setup_analysis = 0;
  fkeep.is_posdef = false;
  fkeep.use_banded_spd = false;
  fkeep.inline_d = false;
  fkeep.static_pivots = 0;
  fkeep.static_path = false;
  fkeep.pivot_growth = 0.0;
  fkeep.scale.clear();
  fkeep.solve_steps.clear();
  fkeep.diag_entries.clear();
  fkeep.diag_merge.reset();
  fkeep.inv_diag.clear();
  fkeep.inv_diag_offset.clear();
  fkeep.dinv.clear();
  fkeep.dinv_kind.clear();
  fkeep.dinv_offset.clear();
  fkeep.solve_small_fronts = false;
  fkeep.solve_threads = 1;
  fkeep.solve_speedup = 1.0;
  info.scalar_path = 1;
  info.num_negative = f.num_negative();
  info.num_positive = n - f.num_negative();
  info.num_zero = 0;
  info.numerical_rank = n;
  info.delayed_pivots = 0;
  info.static_pivots = 0;
  info.two_by_two_pivots = 0;
  info.actual_factor_entries = f.factor_entries() + n;
  info.threads_used = 1;
  info.status = ErrorCode::Success;
  info.factor_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  st = FactorStatus::Success;
  return true;
}

// The solve with a scalar factor: full solves only, a right-hand side at a
// time.
int scalar_solve(const FactorKeep &fkeep, const Control &ctrl, Info &info, double *b, int n,
                 int nrhs, int ldb, SolveWorkspace &ws, SolveJob job) {
  const ScalarLdlt &f = fkeep.scalar->ldlt;
  if (n <= 0 || nrhs <= 0 || b == nullptr || ldb < n || n != static_cast<int>(f.order())) {
    info.status = ErrorCode::IllegalValue;
    return static_cast<int>(ErrorCode::IllegalValue);
  }
  if (job != SolveJob::Full) {
    info.status = ErrorCode::FeatureNotAvailable;
    return static_cast<int>(ErrorCode::FeatureNotAvailable);
  }
  if (fkeep.status != FactorStatus::Success || !f.factored()) {
    info.status = ErrorCode::SingularMatrix;
    return static_cast<int>(ErrorCode::SingularMatrix);
  }
  (void)ctrl;
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < nrhs; ++r) f.solve(b + static_cast<std::ptrdiff_t>(r) * ldb, ws.tmp);
  info.solve_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  info.status = ErrorCode::Success;
  return 0;
}

// A factorization that ran out of memory: gives the memory back (the
// workspace's buffers, which the caller may need to go on) and leaves no
// factor and nothing half-built for the next factorization to reuse.
// Allocates nothing.
FactorStatus out_of_memory(Info &info, FactorKeep &fkeep, NumericWorkspace *ws) {
  if (ws) *ws = NumericWorkspace{};
  fkeep.slack.reset();
  fkeep.scalar.reset();
  fkeep.scalar_active = false;
  fkeep.scalar_analysis = 0;
  fkeep.analysis = nullptr;
  fkeep.setup_analysis = 0;
  fkeep.top_layout_gen = 0;
  fkeep.delay_analysis = 0;
  fkeep.delay_next = false;
  fkeep.delay_static = false;
  fkeep.delay_scale.clear();
  fkeep.delay_row_max.clear();
  fkeep.use_banded_spd = false;
  fkeep.band_factor.clear();
  fkeep.factor_values.clear();
  fkeep.solve_row_indices.clear();
  fkeep.solve_steps.clear();
  fkeep.solve_subtrees.clear();
  fkeep.solve_threads = 1;
  fkeep.solve_speedup = 1.0;
  fkeep.diag_entries.clear();
  fkeep.diag_merge.reset();
  fkeep.inv_diag.clear();
  fkeep.inv_diag_offset.clear();
  fkeep.dinv.clear();
  fkeep.dinv_kind.clear();
  fkeep.dinv_offset.clear();
  fkeep.status = FactorStatus::Singular;
  info.status = ErrorCode::AllocationError;
  info.factor_status = FactorStatus::Singular;
  return FactorStatus::Singular;
}

} // namespace

FactorStatus Solver::factor(const AnalysisKeep &ak_in, const Control &ctrl,
                            Info &info, FactorKeep &fkeep) const try {
  info.status = ErrorCode::Success;
  info.scaling_used = 0;
  info.delay_rescales = 0;
  info.skip_trial_rescues = 0;
  info.skip_trial_fallbacks = 0;
  info.delay_early_stops = 0;
  info.delay_stops = 0;
  info.cascade_stop = 0;
  info.delay_try_seconds = 0.0;
  info.delay_matching_seconds = 0.0;
  info.static_fallback = 0;
  info.static_rejects = 0;
  info.pivot_growth = 0.0;
  FactorStatus st;
  fkeep.slack.reset();
  fkeep.scalar_active = false;
  info.slack_pairs = 0;
  info.slack_fallbacks = 0;
  info.scalar_path = 0;
  info.scalar_fallbacks = 0;
  if (ak_in.slack) {
    NumericWorkspace ws;
    if (factor_slack(*this, ak_in, ak_in.cleaned.values, ctrl, info, fkeep, ws, st)) return st;
  }
  if (!ak_in.slack && factor_scalar(ak_in, nullptr, ctrl, info, fkeep, st)) return st;
  // A factorization off the slack plan takes the full matrix's own analysis.
  const AnalysisKeep &ak = slack_full_analysis(ak_in);
  if (ctrl.matrix_type == MatrixType::RealSymmetricPositiveDefinite) {
    st = factor_posdef(ak, ctrl, info, fkeep);
  } else {
    st = factor_with_matching_trigger(ak, ctrl, info, fkeep, [&] { return ak.cleaned.values; },
                                      [&](const AnalysisKeep &k, const Control &c, double limit,
                                          const EarlyWorkStop &early = {}) {
      return factor_indef(k, c, info, fkeep, limit, early);
    });
  }
  if (st != FactorStatus::Success && info.status == ErrorCode::AllocationError)
    return out_of_memory(info, fkeep, nullptr);
  build_inverse_diag(fkeep, ctrl, info);
  return st;
} catch (const std::bad_alloc &) {
  return out_of_memory(info, fkeep, nullptr);
} catch (const std::system_error &) {  // no memory for a thread's stack
  return out_of_memory(info, fkeep, nullptr);
}

FactorStatus Solver::factor(const AnalysisKeep &ak_in, const CscLower &updated,
                            const Control &ctrl, Info &info,
                            FactorKeep &fkeep, NumericWorkspace &ws) const try {
  info.status = ErrorCode::Success;
  info.scaling_used = 0;
  info.delay_rescales = 0;
  info.skip_trial_rescues = 0;
  info.skip_trial_fallbacks = 0;
  info.delay_early_stops = 0;
  info.delay_stops = 0;
  info.cascade_stop = 0;
  info.delay_try_seconds = 0.0;
  info.delay_matching_seconds = 0.0;
  info.static_fallback = 0;
  info.static_rejects = 0;
  info.pivot_growth = 0.0;
  FactorStatus st;
  fkeep.slack.reset();
  fkeep.scalar_active = false;
  info.slack_pairs = 0;
  info.slack_fallbacks = 0;
  info.scalar_path = 0;
  info.scalar_fallbacks = 0;
  if (ak_in.slack) {
    FactorValues fv;
    if (factor_slack(*this, ak_in, resolve_factor_values(ak_in, updated, fv) ? cleaned_values(ak_in, fv) : std::vector<double>{},
                     ctrl, info, fkeep, ws, st))
      return st;
  }
  if (!ak_in.slack && ctrl.scalar_ldlt && ak_in.scalar) {
    FactorValues fv;
    if (resolve_factor_values(ak_in, updated, fv) && factor_scalar(ak_in, &fv, ctrl, info, fkeep, st))
      return st;
  }
  // A factorization off the slack plan takes the full matrix's own analysis.
  const AnalysisKeep &ak = slack_full_analysis(ak_in);
  if (ctrl.matrix_type == MatrixType::RealSymmetricPositiveDefinite) {
    st = factor_posdef(ak, updated, ctrl, info, fkeep, ws);
  } else {
    const auto values = [&] {
      FactorValues fv;
      return resolve_factor_values(ak, updated, fv) ? cleaned_values(ak, fv)
                                                    : std::vector<double>{};
    };
    st = factor_with_matching_trigger(ak, ctrl, info, fkeep, values,
                                      [&](const AnalysisKeep &k, const Control &c, double limit,
                                          const EarlyWorkStop &early = {}) {
      return factor_indef(k, updated, c, info, fkeep, ws, limit, early);
    });
  }
  if (st != FactorStatus::Success && info.status == ErrorCode::AllocationError)
    return out_of_memory(info, fkeep, &ws);
  build_inverse_diag(fkeep, ctrl, info);
  return st;
} catch (const std::bad_alloc &) {
  return out_of_memory(info, fkeep, &ws);
} catch (const std::system_error &) {  // no memory for a thread's stack
  return out_of_memory(info, fkeep, &ws);
}

FactorStatus Solver::factor(const AnalysisKeep &ak_in, std::span<const double> values,
                            const Control &ctrl, Info &info,
                            FactorKeep &fkeep, NumericWorkspace &ws) const try {
  const FactorValues fv{values.data(), values.size(), true};
  info.status = ErrorCode::Success;
  info.scaling_used = 0;
  info.delay_rescales = 0;
  info.skip_trial_rescues = 0;
  info.skip_trial_fallbacks = 0;
  info.delay_early_stops = 0;
  info.delay_stops = 0;
  info.cascade_stop = 0;
  info.delay_try_seconds = 0.0;
  info.delay_matching_seconds = 0.0;
  info.static_fallback = 0;
  info.static_rejects = 0;
  info.pivot_growth = 0.0;
  FactorStatus st;
  fkeep.slack.reset();
  fkeep.scalar_active = false;
  info.slack_pairs = 0;
  info.slack_fallbacks = 0;
  info.scalar_path = 0;
  info.scalar_fallbacks = 0;
  if (ak_in.slack && factor_slack(*this, ak_in, cleaned_values(ak_in, fv), ctrl, info, fkeep, ws, st)) return st;
  if (!ak_in.slack && factor_scalar(ak_in, &fv, ctrl, info, fkeep, st)) return st;
  // A factorization off the slack plan takes the full matrix's own analysis.
  const AnalysisKeep &ak = slack_full_analysis(ak_in);
  if (ctrl.matrix_type == MatrixType::RealSymmetricPositiveDefinite) {
    st = factor_posdef(ak, fv, ctrl, info, fkeep, ws);
  } else {
    st = factor_with_matching_trigger(ak, ctrl, info, fkeep,
                                      [&] { return cleaned_values(ak, fv); },
                                      [&](const AnalysisKeep &k, const Control &c, double limit,
                                          const EarlyWorkStop &early = {}) {
      return factor_indef(k, fv, c, info, fkeep, ws, limit, early);
    });
  }
  if (st != FactorStatus::Success && info.status == ErrorCode::AllocationError)
    return out_of_memory(info, fkeep, &ws);
  build_inverse_diag(fkeep, ctrl, info);
  return st;
} catch (const std::bad_alloc &) {
  return out_of_memory(info, fkeep, &ws);
} catch (const std::system_error &) {  // no memory for a thread's stack
  return out_of_memory(info, fkeep, &ws);
}

namespace {

// Columns per block when a solve of nrhs right-hand sides is split over
// threads; 0: not split. One column each while there are threads for them,
// then the interleaved kernels' full widths (4, 8 and multiples of 8), which
// cost the same for fewer columns. Splitting keeps the whole tree in every block, so it scales
// with the columns; the tree-parallel solve takes them one at a time and wins
// only for a few of them, when its speed-up exceeds their number.
int column_block(const FactorKeep &fkeep, const Control &ctrl, int nrhs, SolveJob job) {
  if (nrhs < 2 || ctrl.num_threads < 2 || job == SolveJob::DiagOnly || deterministic_mode(ctrl))
    return 0;
  const auto entries = static_cast<int64_t>(fkeep.use_banded_spd ? fkeep.band_factor.size()
                                                                 : fkeep.factor_values.used());
  // Enough work to pay for waking sleeping threads, or for starting them in a
  // solve without a workspace (about 0.2 ms).
  if (entries * nrhs < 8 * ctrl.solve_parallel_min_entries)
    return 0;
  // Threads that each run through the factor share the memory bandwidth: a
  // column takes about 1.3 times as long as alone.
  constexpr double kSharedBandwidth = 1.3;
  const int tree_threads = std::min(ctrl.num_threads, fkeep.solve_threads);
  if (entries >= ctrl.solve_parallel_min_entries && tree_threads > 1 &&
      nrhs < kSharedBandwidth * std::min(fkeep.solve_speedup, static_cast<double>(tree_threads)))
    return 0;
  const int per_thread = (nrhs + ctrl.num_threads - 1) / ctrl.num_threads;
  if (per_thread <= 4)
    return per_thread == 1 ? 1 : 4;
  const int groups = (per_thread + kInterleavedMaxRhs - 1) / kInterleavedMaxRhs;
  return std::min(groups * kInterleavedMaxRhs, kInterleavedPassRhs);
}

// The solve with column stride ldb >= n. Only the full non-banded solve
// reads and writes b with stride ldb (its gather and scatter); the other
// paths need ldb == n (Solver::solve packs B for them).
int solve_core(const FactorKeep &fkeep, const Control &ctrl, Info &info,
               double *b, int n, int nrhs, int ldb, SolveWorkspace &ws,
               SolveJob job) {
  auto t0 = std::chrono::steady_clock::now();

  const int expected_n =
      (fkeep.n > 0) ? static_cast<int>(fkeep.n)
                    : (fkeep.use_banded_spd ? fkeep.band_n
                                            : static_cast<int>(fkeep.perm.size()));

  if (n <= 0 || nrhs <= 0 || b == nullptr ||
      (expected_n > 0 && n != expected_n) ||
      static_cast<int>(fkeep.perm.size()) != n ||
      static_cast<int>(fkeep.iperm.size()) != n) {
    info.status = ErrorCode::IllegalValue;
    return static_cast<int>(ErrorCode::IllegalValue);
  }

  switch (job) {
  case SolveJob::Full:
  case SolveJob::Forward:
  case SolveJob::DiagOnly:
  case SolveJob::Backward:
  case SolveJob::DiagBack:
    break;
  default:
    info.status = ErrorCode::IllegalValue;
    return static_cast<int>(ErrorCode::IllegalValue);
  }

  // An aborted factorization is incomplete: never solve with it.
  if (fkeep.status == FactorStatus::InertiaExceeded) {
    info.status = ErrorCode::InertiaExceeded;
    return static_cast<int>(ErrorCode::InertiaExceeded);
  }
  // Stopped at a work limit (factor_indef's work_limit): no factor values.
  if (fkeep.status == FactorStatus::MaxPivotDelays) {
    info.status = ErrorCode::WorkLimitExceeded;
    return static_cast<int>(ErrorCode::WorkLimitExceeded);
  }
  // continue_on_singular: with a finished factor that has zero pivots. One
  // that stopped with an error (scaling, not positive definite) has no values,
  // and may still have the steps and scale of an earlier factorization.
  if (fkeep.status != FactorStatus::Success &&
      (!ctrl.continue_on_singular || fkeep.factor_values.empty())) {
    info.status = (fkeep.status == FactorStatus::NotPositiveDefinite)
                      ? ErrorCode::NotPositiveDefinite
                      : ErrorCode::SingularMatrix;
    return static_cast<int>(info.status);
  }

  // Many right-hand sides: blocks of columns, each a serial solve on one
  // thread. The blocks do not depend on which thread takes them.
  if (const int block = column_block(fkeep, ctrl, nrhs, job); block > 0) {
    const int blocks = (nrhs + block - 1) / block;
    const int workers = std::min(ctrl.num_threads, blocks);
    // On the tree-parallel solve's pool when its size fits, so a workspace
    // that sees both kinds of solve keeps one set of threads.
    const bool own_pool = ws.pool && ws.pool->size() != ctrl.num_threads;
    if (own_pool && (!ws.column_pool || ws.column_pool->size() != ctrl.num_threads))
      ws.column_pool = std::make_shared<SolvePool>(ctrl.num_threads);
    SolvePool &pool = own_pool ? *ws.column_pool : ws.ensure_pool(ctrl.num_threads);
    if (ws.column_ws.size() < static_cast<std::size_t>(workers))
      ws.column_ws.resize(static_cast<std::size_t>(workers));
    Control serial = ctrl;
    serial.num_threads = 0;  // no guard: the pool's threads run serial BLAS
    std::atomic<int> next{0};
    std::atomic<int> failed{0};  // first failing block's return code, and its status
    std::atomic<ErrorCode> status{ErrorCode::Success};
    {
      BlasSerialGuard serial_blas;  // the caller is thread 0
      run_may_throw(pool, [&](int tid) {
        if (tid >= workers) return;
        SolveWorkspace &own = ws.column_ws[static_cast<std::size_t>(tid)];
        for (int k; (k = next.fetch_add(1, std::memory_order_relaxed)) < blocks;) {
          const int first = k * block;
          Info block_info;
          const int rc = solve_core(fkeep, serial, block_info,
                                    b + static_cast<std::ptrdiff_t>(first) * ldb, n,
                                    std::min(block, nrhs - first), ldb, own, job);
          int none = 0;
          if (rc != 0 && failed.compare_exchange_strong(none, rc)) status = block_info.status;
        }
      });
    }
    info.solve_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    info.status = status;
    return failed.load();
  }

  ws.ensure_capacity(n, 0, 0, nrhs);

  const bool has_scale =
      (!fkeep.scale.empty() &&
       static_cast<int>(fkeep.scale.size()) == n);

  // The solve's BLAS runs at most num_threads threads, whatever the caller's
  // BLAS runs (the banded solve's DPBTRS included): num_threads = 1 is one
  // BLAS thread, num_threads = N lets a solve that was not split into blocks
  // of columns above (GEMM / TRSM per front) use N. Deterministic mode pins
  // it to one,
  // so the nrhs > 1 blocked solve's results do not depend on the BLAS
  // thread count (as the factor's kernels run serial BLAS in this mode).
  // num_threads <= 0: the caller's setting (CallBlasGuard).
  const bool det = deterministic_mode(ctrl);
  if (det) enable_blas_reproducibility();
  const CallBlasGuard call_blas(ctrl);

  if (fkeep.use_banded_spd) {
    if (n != fkeep.band_n) {
      info.status = ErrorCode::IllegalValue;
      return static_cast<int>(ErrorCode::IllegalValue);
    }

    switch (job) {
    case SolveJob::Full: {
      if (has_scale) {
        apply_scale_to_rhs(b, n, nrhs, fkeep.scale);
      }

      for (int rhs = 0; rhs < nrhs; ++rhs) {
        const double *src = b + static_cast<std::ptrdiff_t>(rhs) * n;
        double *dst = ws.rhs_perm.data() + static_cast<std::ptrdiff_t>(rhs) * n;
        for (int j = 0; j < n; ++j) {
          dst[static_cast<std::size_t>(
              fkeep.iperm[static_cast<std::size_t>(j)])] = src[j];
        }
      }

      const int rc = smf_dpbtrs_lower(ws.rhs_perm.data(), n, fkeep.band_kd, nrhs,
                                      fkeep.band_factor.data(),
                                      fkeep.band_kd + 1, n);
      if (rc != 0) {
        info.status = ErrorCode::SingularMatrix;
        return rc;
      }

      for (int rhs = 0; rhs < nrhs; ++rhs) {
        const double *src =
            ws.rhs_perm.data() + static_cast<std::ptrdiff_t>(rhs) * n;
        double *dst = b + static_cast<std::ptrdiff_t>(rhs) * n;
        for (int new_i = 0; new_i < n; ++new_i) {
          dst[static_cast<std::size_t>(
              fkeep.perm[static_cast<std::size_t>(new_i)])] =
              src[new_i];
        }
      }

      if (has_scale) {
        apply_scale_to_solution(b, n, nrhs, fkeep.scale);
      }
      break;
    }
    case SolveJob::Forward:
      if (has_scale) {
        apply_scale_to_rhs(b, n, nrhs, fkeep.scale);
      }
      solve_forward(fkeep, b, n, nrhs, ws, 1, /*permute=*/true);
      break;
    case SolveJob::DiagOnly:
      // SPD Cholesky: D = I.
      break;
    case SolveJob::Backward:
    case SolveJob::DiagBack:
      solve_backward(fkeep, b, n, nrhs, ws, 1, /*apply_diag=*/false, /*permute=*/true);
      if (has_scale) {
        apply_scale_to_solution(b, n, nrhs, fkeep.scale);
      }
      break;
    }

    auto t1 = std::chrono::steady_clock::now();
    info.solve_seconds += std::chrono::duration<double>(t1 - t0).count();
    info.status = ErrorCode::Success;
    return 0;
  }

  // Subtree-parallel triangular solves once the factor is big enough to
  // repay waking the pool (needs a tree-parallel factorization's layout).
  // Deterministic mode: one thread, the factor's steps in order (postorder).
  const int threads =
      (ctrl.num_threads > 1 && !det &&
       static_cast<int64_t>(fkeep.factor_values.used()) >= ctrl.solve_parallel_min_entries)
          ? ctrl.num_threads
          : 1;

  // D then L^T: with D inline the backward pass applies it front by front.
  const auto diag_back = [&](double *y, bool permute) {
    const bool fused = backward_applies_diag(fkeep);
    if (!fused)
      for (int j = 0; j < nrhs; ++j)
        solve_diag(fkeep, y + j * n, n);
    solve_backward(fkeep, y, n, nrhs, ws, threads, fused, permute);
  };

  switch (job) {
  case SolveJob::Full: {
    // The threads that this factor's layout has work for.
    const int team = std::min(threads, fkeep.solve_threads);
    if (ctrl.small_solve_kernels && team > 1 && tree_solve_supported(fkeep, n)) {
      for (int r = 0; r < nrhs; ++r)
        tree_solve(fkeep, b + static_cast<std::ptrdiff_t>(r) * ldb, n, team, ws);
      break;
    }
    // Serial solves of several right-hand sides, and any serial solve of a
    // factor of small fronts only (one right-hand side there runs in place,
    // without gathering each front): interleaved, each factor entry loaded
    // once for up to kInterleavedMaxRhs of them.
    if (ctrl.small_solve_kernels && team <= 1 && interleaved_solve_supported(fkeep) &&
        (fkeep.solve_small_fronts || nrhs > 1)) {
      solve_full_interleaved(fkeep, b, n, nrhs, ldb, ws);
      break;
    }
    // One gather (P^T S b) into the work vector and one scatter (S P y) at
    // the end, instead of a scaling pass, a permute-and-copy pass in each
    // triangular solve and a scaling pass again.
    double *w = ws.rhs_perm.data();
    const int *perm = fkeep.perm.data();
    const double *s = has_scale ? fkeep.scale.data() : nullptr;
    for (int r = 0; r < nrhs; ++r) {
      const double *src = b + static_cast<std::ptrdiff_t>(r) * ldb;
      double *dst = w + static_cast<std::ptrdiff_t>(r) * n;
      if (s)
        for (int i = 0; i < n; ++i)
          dst[i] = src[perm[i]] * s[perm[i]];
      else
        for (int i = 0; i < n; ++i)
          dst[i] = src[perm[i]];
    }
    if (ctrl.small_solve_kernels && team <= 1 && nrhs == 1 && front_kernels_supported(fkeep, n)) {
      solve_in_order(fkeep, w, ws);
    } else {
      solve_forward(fkeep, w, n, nrhs, ws, threads, /*permute=*/false);
      diag_back(w, /*permute=*/false);
    }
    for (int r = 0; r < nrhs; ++r) {
      const double *src = w + static_cast<std::ptrdiff_t>(r) * n;
      double *dst = b + static_cast<std::ptrdiff_t>(r) * ldb;
      if (s)
        for (int i = 0; i < n; ++i)
          dst[perm[i]] = src[i] * s[perm[i]];
      else
        for (int i = 0; i < n; ++i)
          dst[perm[i]] = src[i];
    }
    break;
  }
  case SolveJob::Forward:
    if (has_scale)
      apply_scale_to_rhs(b, n, nrhs, fkeep.scale);
    solve_forward(fkeep, b, n, nrhs, ws, threads);
    break;
  case SolveJob::DiagOnly:
    for (int j = 0; j < nrhs; ++j)
      solve_diag(fkeep, b + j * n, n);
    break;
  case SolveJob::Backward:
    solve_backward(fkeep, b, n, nrhs, ws, threads);
    if (has_scale)
      apply_scale_to_solution(b, n, nrhs, fkeep.scale);
    break;
  case SolveJob::DiagBack:
    diag_back(b, /*permute=*/true);
    if (has_scale)
      apply_scale_to_solution(b, n, nrhs, fkeep.scale);
    break;
  }

  auto t1 = std::chrono::steady_clock::now();
  info.solve_seconds += std::chrono::duration<double>(t1 - t0).count();
  info.status = ErrorCode::Success;
  return 0;
}

// A solve through a slack factor (slack_elimination.hpp): b (n x nrhs,
// column stride ldb, original order) is gathered into the reduced right-hand
// sides with the pairs' forward elimination, solved with the reduced factor
// (fkeep's own arrays), and the pairs substituted back. The factorization's
// first pivots are the pairs: A = L1 diag(P, A_r) L1^T with L1 = [I 0; B P^-1 I],
// so every SolveJob splits into the pairs' part and the reduced job.
int slack_substitute(const FactorKeep &fkeep, const Control &ctrl, Info &info, double *b, int n, int nrhs,
                     int ldb, SolveWorkspace &ws, SolveJob job) {
  const SlackFactor &sf = *fkeep.slack;
  const SlackPlan &plan = *sf.plan;
  const int nr = static_cast<int>(plan.nr);
  if (n != plan.n_full || nrhs <= 0 || b == nullptr || ldb < n) {
    info.status = ErrorCode::IllegalValue;
    return static_cast<int>(ErrorCode::IllegalValue);
  }
  const bool forward = job == SolveJob::Full || job == SolveJob::Forward;
  ws.slack_r.resize(static_cast<std::size_t>(nr) * static_cast<std::size_t>(nrhs));
  const std::size_t np = plan.pairs.size();
  for (int j = 0; j < nrhs; ++j) {
    const double *bj = b + static_cast<std::ptrdiff_t>(j) * ldb;
    double *r = ws.slack_r.data() + static_cast<std::ptrdiff_t>(j) * nr;
    for (int i = 0; i < nr; ++i) r[i] = bj[plan.red_to_full[static_cast<std::size_t>(i)]];
    if (!forward) continue;
    // r_r -= B P^-1 b_p: only the multiplier row of B is nonzero.
    for (std::size_t q = 0; q < np; ++q) {
      const SlackPair &pr = plan.pairs[q];
      const double zy = sf.pinv[3 * q + 1] * bj[pr.s] + sf.pinv[3 * q + 2] * bj[pr.y];
      if (zy == 0.0) continue;
      for (Int t = 0; t < pr.nb; ++t)
        r[plan.b_row[static_cast<std::size_t>(pr.b0 + t)]] -= sf.bval[static_cast<std::size_t>(pr.b0 + t)] * zy;
    }
  }
  const int rc = solve_core(fkeep, ctrl, info, ws.slack_r.data(), nr, nrhs, nr, ws, job);
  if (rc != 0) return rc;
  for (int j = 0; j < nrhs; ++j) {
    double *bj = b + static_cast<std::ptrdiff_t>(j) * ldb;
    const double *r = ws.slack_r.data() + static_cast<std::ptrdiff_t>(j) * nr;
    for (int i = 0; i < nr; ++i) bj[plan.red_to_full[static_cast<std::size_t>(i)]] = r[i];
    if (job == SolveJob::Forward) continue;  // L1^-1 leaves the pairs' rows as they are
    for (std::size_t q = 0; q < np; ++q) {
      const SlackPair &pr = plan.pairs[q];
      const double iss = sf.pinv[3 * q], isy = sf.pinv[3 * q + 1], iyy = sf.pinv[3 * q + 2];
      double bs = bj[pr.s], by = bj[pr.y];
      if (job != SolveJob::Backward) {  // P^-1 on the pairs' rows
        const double ts = iss * bs + isy * by;
        by = isy * bs + iyy * by;
        bs = ts;
      }
      if (job != SolveJob::DiagOnly) {  // L1^-T: x_p -= P^-1 B^T x_r
        double t = 0.0;
        for (Int k = 0; k < pr.nb; ++k)
          t += sf.bval[static_cast<std::size_t>(pr.b0 + k)] * r[plan.b_row[static_cast<std::size_t>(pr.b0 + k)]];
        bs -= isy * t;
        by -= iyy * t;
      }
      bj[pr.s] = bs;
      bj[pr.y] = by;
    }
  }
  return 0;
}

// The componentwise (Oettli-Prager) backward error of x for right-hand side b
// on the slack factor's full matrix: max_i |b - A x|_i / (|A| |x| + |b|)_i.
// Each row is judged on its own: a row with a zero denominator is accurate
// only when its residual is exactly zero, and a residual or denominator that
// is not finite (overflow) counts as inaccurate. r becomes b - A x; d is
// scratch.
double slack_omega(const SlackFactor &sf, const double *b, const double *x, double *r, double *d, int n) {
  const SlackPlan &plan = *sf.plan;
  for (int i = 0; i < n; ++i) {
    r[i] = b[i];
    d[i] = std::abs(b[i]);
  }
  const LongInt *cp = plan.clean_ptr.data();
  const Int *ri_ = plan.clean_row.data();
  const double *cv = sf.cv.data();
  for (Int j = 0; j < plan.n_full; ++j) {
    const double xj = x[j], axj = std::abs(xj);
    double rj = 0.0, dj = 0.0;
    for (LongInt p = cp[j]; p < cp[j + 1]; ++p) {
      const Int i = ri_[p];
      const double v = cv[p], av = std::abs(v);
      r[i] -= v * xj;
      d[i] += av * axj;
      if (i != j) {
        rj -= v * x[i];
        dj += av * std::abs(x[i]);
      }
    }
    r[j] += rj;
    d[j] += dj;
  }
  // The ratios themselves (a cross-multiplied comparison overflows or
  // underflows with the right-hand side's scale), with no floor shared
  // between rows (a large row must not hide an inaccurate one).
  constexpr double kMax = std::numeric_limits<double>::max();
  double w = 0.0;
  for (int i = 0; i < n; ++i) {
    const double den = d[i], ai = std::abs(r[i]);
    if (!(ai <= kMax) || !(den <= kMax)) return std::numeric_limits<double>::infinity();
    if (den > 0.0) {
      w = std::max(w, ai / den);
    } else if (ai > 0.0) {
      return std::numeric_limits<double>::infinity();
    }
  }
  return w;
}

// A solve through a slack factor. A full solve is checked on the full matrix
// (Control::slack_omega_target): when a column's componentwise backward error
// is above it, up to kSlackRefineSteps refinement steps with the reduced
// factor follow; if one still is, the full matrix is factored with its own
// analysis (once per factor) and the right-hand sides solved with that, as
// are the factor's later solves.
int slack_solve(const FactorKeep &fkeep, const Control &ctrl, Info &info, double *b, int n, int nrhs,
                int ldb, SolveWorkspace &ws, SolveJob job) {
  const SlackFactor &sf = *fkeep.slack;
  info.slack_refine_steps = 0;
  info.slack_solve_fallbacks = 0;
  if (n != sf.plan->n_full || nrhs <= 0 || b == nullptr || ldb < n) {
    info.status = ErrorCode::IllegalValue;
    return static_cast<int>(ErrorCode::IllegalValue);
  }
  // The factor's one gate: once a solve has refactored the full matrix, every
  // later solve of this factor (any job, any overload: all reach a slack
  // factor here) goes through that factor, whose own status check decides
  // as on the full path (a failed factor is refused unless
  // Control::continue_on_singular); a refactor that could not run at all
  // leaves its error, returned as is.
  std::shared_ptr<FactorKeep> full;
  ErrorCode full_error = ErrorCode::Success;
  {
    std::lock_guard<std::mutex> lock(sf.full_mu);
    full = sf.full;
    full_error = sf.full_error;
  }
  if (full) {
    info.slack_solve_fallbacks = 1;
    return solve_core(*full, ctrl, info, b, n, nrhs, ldb, ws, job);
  }
  if (full_error != ErrorCode::Success) {
    info.slack_solve_fallbacks = 1;
    info.status = full_error;
    return static_cast<int>(full_error);
  }
  if (job != SolveJob::Full || !(ctrl.slack_omega_target > 0.0) || sf.cv.empty() || n != sf.plan->n_full)
    return slack_substitute(fkeep, ctrl, info, b, n, nrhs, ldb, ws, job);
  const std::size_t sn = static_cast<std::size_t>(n);
  ws.slack_b.resize(sn * static_cast<std::size_t>(nrhs));
  for (int j = 0; j < nrhs; ++j)
    std::copy_n(b + static_cast<std::ptrdiff_t>(j) * ldb, n, ws.slack_b.data() + static_cast<std::ptrdiff_t>(j) * n);
  int rc = slack_substitute(fkeep, ctrl, info, b, n, nrhs, ldb, ws, job);
  if (rc != 0) return rc;
  ws.slack_res.resize(sn);
  ws.slack_den.resize(sn);
  bool accurate = true;
  double worst = 0.0;
  int steps = 0;
  for (int j = 0; j < nrhs; ++j) {
    double *x = b + static_cast<std::ptrdiff_t>(j) * ldb;
    const double *bj = ws.slack_b.data() + static_cast<std::ptrdiff_t>(j) * n;
    double w = slack_omega(sf, bj, x, ws.slack_res.data(), ws.slack_den.data(), n);
    for (int it = 0; it < kSlackRefineSteps && w > ctrl.slack_omega_target; ++it) {
      rc = slack_substitute(fkeep, ctrl, info, ws.slack_res.data(), n, 1, n, ws, SolveJob::Full);
      if (rc != 0) return rc;
      for (int i = 0; i < n; ++i) x[i] += ws.slack_res[static_cast<std::size_t>(i)];
      ++steps;
      w = slack_omega(sf, bj, x, ws.slack_res.data(), ws.slack_den.data(), n);
    }
    worst = std::max(worst, w);
    if (w > ctrl.slack_omega_target) accurate = false;
  }
  info.slack_refine_steps = steps;
  if (accurate) {
    if (steps > 0 && std::getenv("SMF_SLACK_TRACE") != nullptr)
      std::fprintf(stderr, "[slack] solve refined in %d steps (omega %.3e)\n", steps, worst);
    return 0;
  }
  {
    std::lock_guard<std::mutex> lock(sf.full_mu);
    if (!sf.full && sf.full_error == ErrorCode::Success) {  // tried once per factor
      if (const AnalysisKeep *fa = slack_plan_full_analysis(*sf.plan)) {
        auto fk = std::make_shared<FactorKeep>();
        NumericWorkspace nws;
        Info fi;
        // The cleaned values in the cleaned pattern (the full analysis'
        // own, as the plan's: the same input), which factor() takes as is.
        const SlackPlan &plan = *sf.plan;
        CscLower C;
        C.n = plan.n_full;
        C.col_ptr.assign(plan.clean_ptr.begin(), plan.clean_ptr.end());
        C.row_idx = plan.clean_row;
        C.values = sf.cv;
        Solver().factor(*fa, C, sf.ctrl, fi, *fk, nws);
        if (detail::slack_force_full_refactor_failure.load()) fk->status = FactorStatus::Singular;  // test seam
        // Kept whatever its status: its solves then answer as the full path's
        // would (solve_core refuses a failed factor unless
        // continue_on_singular), for this and the factor's later solves.
        sf.full = std::move(fk);
      } else {
        sf.full_error = ErrorCode::IllegalValue;
      }
    }
    full = sf.full;
  }
  if (const char *tr = std::getenv("SMF_SLACK_TRACE"); tr != nullptr)
    std::fprintf(stderr, "[slack] solve omega %.3e after %d refinement steps -> full matrix factor (status %d)\n",
                 worst, steps, full ? static_cast<int>(full->status) : -1);
  info.slack_solve_fallbacks = 1;
  if (!full) {
    // No full factor could be made: its error, the refined solution left in b.
    info.status = sf.full_error;
    return static_cast<int>(sf.full_error);
  }
  // The right-hand sides back for the full factor's solve, unless its status
  // check will refuse it (then the refined solution stays in b).
  const bool proceeds = full->status == FactorStatus::Success ||
                        (full->status != FactorStatus::MaxPivotDelays && ctrl.continue_on_singular &&
                         !full->factor_values.empty());
  if (proceeds)
    for (int j = 0; j < nrhs; ++j)
      std::copy_n(ws.slack_b.data() + static_cast<std::ptrdiff_t>(j) * n, n, b + static_cast<std::ptrdiff_t>(j) * ldb);
  return solve_core(*full, ctrl, info, b, n, nrhs, ldb, ws, job);
}

int solve_impl(const FactorKeep &fkeep, const Control &ctrl, Info &info, double *b, int n, int nrhs,
               int ldb, SolveWorkspace &ws, SolveJob job) {
  if (fkeep.slack) return slack_solve(fkeep, ctrl, info, b, n, nrhs, ldb, ws, job);
  if (fkeep.scalar_active && fkeep.scalar) return scalar_solve(fkeep, ctrl, info, b, n, nrhs, ldb, ws, job);
  return solve_core(fkeep, ctrl, info, b, n, nrhs, ldb, ws, job);
}

} // namespace

int Solver::solve(const FactorKeep &fkeep, const Control &ctrl, Info &info,
                  double *b, int n, int nrhs, SolveWorkspace &ws,
                  SolveJob job) const {
  return solve_impl(fkeep, ctrl, info, b, n, nrhs, n, ws, job);
}

int Solver::solve(const FactorKeep &fkeep, const Control &ctrl, Info &info,
                  std::span<double> B, int nrhs, int ldb, SolveWorkspace &ws,
                  SolveJob job) const {
  const int n = fkeep.slack ? static_cast<int>(fkeep.slack->plan->n_full)
                : fkeep.use_banded_spd ? fkeep.band_n : static_cast<int>(fkeep.perm.size());
  if (n <= 0 || nrhs <= 0 || ldb < n ||
      B.size() < static_cast<std::size_t>(ldb) * static_cast<std::size_t>(nrhs - 1) +
                     static_cast<std::size_t>(n)) {
    info.status = ErrorCode::IllegalValue;
    return static_cast<int>(ErrorCode::IllegalValue);
  }
  if (ldb == n || (job == SolveJob::Full && !fkeep.use_banded_spd))
    return solve_impl(fkeep, ctrl, info, B.data(), n, nrhs, ldb, ws, job);
  // Partial jobs and the banded path take packed columns.
  std::vector<double> packed(static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs));
  for (int r = 0; r < nrhs; ++r)
    std::copy_n(B.data() + static_cast<std::ptrdiff_t>(r) * ldb, n,
                packed.data() + static_cast<std::ptrdiff_t>(r) * n);
  const int rc = solve_impl(fkeep, ctrl, info, packed.data(), n, nrhs, n, ws, job);
  if (rc == 0)
    for (int r = 0; r < nrhs; ++r)
      std::copy_n(packed.data() + static_cast<std::ptrdiff_t>(r) * n, n,
                  B.data() + static_cast<std::ptrdiff_t>(r) * ldb);
  return rc;
}

int Solver::solve(const FactorKeep &fkeep, const Control &ctrl, Info &info,
                  double *b, int n, int nrhs, SolveJob job) const {
  SolveWorkspace ws;
  return solve(fkeep, ctrl, info, b, n, nrhs, ws, job);
}

} // namespace smf
