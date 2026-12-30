#pragma once
#include "smf/control.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/factor_indef.hpp"
#include "smf/factor_posdef.hpp"
#include "smf/info.hpp"
#include "smf/types.hpp"
#include "smf/workspace.hpp"
#include <memory>
#include <span>

namespace smf {

struct AnalysisKeep; // forward declaration (full definition via
                     // factor_posdef.hpp)

/// The scale-on-delay trigger's accuracy probe (Control::
/// scale_on_delay_reuse_tol) of a factor of the values `cleaned_values`
/// (ak.cleaned's entry order): one serial solve with a fixed pseudo-random
/// right-hand side, returning its componentwise backward error
/// max_i |b - A x|_i / (|A| |x| + |b|)_i. Infinity when the solve fails or
/// any row's error is not finite.
double scale_on_delay_probe(const AnalysisKeep &ak, std::span<const double> cleaned_values,
                            const FactorKeep &fkeep, const Control &ctrl);

/// Whether a factor with a kept scale stands, given its probe error and the
/// one recorded when the scale was fresh (negative: none recorded): at most
/// 10x the fresh error (taken as at least 1e-14, below which the probe
/// measures rounding) and, unless the fresh error itself lies in
/// (1e-8, 1e-6], at most 1e-9. A NaN fails.
bool scale_on_delay_reuse_passes(double probe_omega, double fresh_omega);

/// Main solver class.
class Solver {
public:
  Solver() = default;
  ~Solver() = default;

  // Non-copyable, movable
  Solver(const Solver &) = delete;
  Solver &operator=(const Solver &) = delete;
  Solver(Solver &&) = default;
  Solver &operator=(Solver &&) = default;

  /// Run symbolic analysis on the given lower-triangular CSC matrix.
  ///
  /// Ordering policy (documented here — follows MA97 convention):
  ///   AutoSerial   → AMD (always)
  ///   AutoParallel → METIS if n >= 5000 and SMF_HAS_METIS, else AMD
  ///   AMD          → AMD (regardless of n)
  ///   METIS        → METIS (fallback to AMD if SMF_HAS_METIS not compiled in)
  ///   UserSupplied → control.user_perm (perm[new] = old) used as given; no
  ///   matching, METIS or identity-band detection, no matching scaling.
  ///   Null or not a permutation → ErrorCode::IllegalValue. Optional 2x2
  ///   pairs (control.user_pair_first / user_num_pairs) must be adjacent
  ///   in it (else IllegalValue) and are kept in one supernode when the
  ///   later is the etree parent of the earlier; the rest are counted in
  ///   info.pairs_split.
  ///
  /// On success: fills info, returns a valid AnalysisHandle.
  /// On failure: sets info.status and returns nullptr.
  ///
  /// @param A        lower-triangular CSC input (need not be clean)
  /// @param control  solver options
  /// @param info     output statistics
  /// @returns        opaque handle owning the AnalysisKeep; nullptr on error
  std::unique_ptr<AnalysisKeep> analyse(const CscLower &A,
                                        const Control &control, Info &info);

  /// Factor the matrix A using the symbolic analysis from a prior analyse()
  /// call.
  /// @param ak     the AnalysisKeep from analyse()
  /// @param ctrl   solver control
  /// @param info   output: updated with factor statistics
  /// @param fkeep  output: factorization result
  /// @returns FactorStatus::Success, NotPositiveDefinite, or Singular;
  ///          InertiaExceeded when ctrl.max_negative_pivots was exceeded
  ///          (the factor is then unusable and solve() refuses it). Out of
  ///          memory: Singular with info.status == ErrorCode::AllocationError;
  ///          fkeep then holds no factor, and the workspace's memory is freed.
  ///          Both can be used again.
  FactorStatus factor(const AnalysisKeep &ak, const Control &ctrl, Info &info,
                      FactorKeep &fkeep) const;

  FactorStatus factor(const AnalysisKeep &ak, const CscLower &updated,
                      const Control &ctrl, Info &info, FactorKeep &fkeep,
                      NumericWorkspace &ws) const;

  /// Refactor with new values in the entry order of the matrix passed to
  /// analyse() (same pattern): nothing to copy into a CscLower, and no
  /// pattern comparison.
  FactorStatus factor(const AnalysisKeep &ak, std::span<const double> values,
                      const Control &ctrl, Info &info, FactorKeep &fkeep,
                      NumericWorkspace &ws) const;

  /// Solve A x = b for a single or multiple RHS.
  /// @param fkeep  from a prior factor() call
  /// @param ctrl   solver control
  /// @param info   output: updated with solve statistics
  /// @param b      in-place RHS / solution buffer, n × nrhs column-major
  /// @param n      matrix order
  /// @param nrhs   number of right-hand sides
  /// @param job    SolveJob::Full (default) or partial
  /// @returns 0 on success
  /// Out of memory: throws std::bad_alloc, or std::system_error when a
  /// thread cannot be started. b is then undefined; fkeep and the workspace
  /// can be used again.
  int solve(const FactorKeep &fkeep, const Control &ctrl, Info &info, double *b,
            int n, int nrhs = 1, SolveJob job = SolveJob::Full) const;

  int solve(const FactorKeep &fkeep, const Control &ctrl, Info &info, double *b,
            int n, int nrhs, SolveWorkspace &ws,
            SolveJob job = SolveJob::Full) const;

  /// Solve A X = B for nrhs right-hand sides at once, column-major with
  /// leading dimension ldb >= n (n = the factor's order; B.size() >=
  /// ldb * (nrhs - 1) + n). The serial solve takes the fronts once for all
  /// columns (BLAS-3 per front); rows [n, ldb) of each column are untouched.
  int solve(const FactorKeep &fkeep, const Control &ctrl, Info &info,
            std::span<double> B, int nrhs, int ldb, SolveWorkspace &ws,
            SolveJob job = SolveJob::Full) const;

  /// Combined analyse + factor + solve in a single call.
  /// Solves A x = b in-place; returns the FactorKeep for inspection.
  /// @param A      lower-triangular CSC input
  /// @param ctrl   solver control
  /// @param info   output: updated with all phase statistics
  /// @param b      in-place RHS / solution buffer, n × nrhs column-major
  /// @param n      matrix order
  /// @param nrhs   number of right-hand sides
  /// @returns FactorKeep on success; nullptr if analysis or factorization fails
  std::unique_ptr<FactorKeep> factor_solve(const CscLower &A,
                                           const Control &ctrl, Info &info,
                                           double *b, int n, int nrhs = 1);

private:
  /// Matching-ordering workspace, reused by successive analyse() calls.
  std::vector<Int> analyse_scratch_;
  /// The same for the matching trial's worker thread (num_threads > 1).
  std::vector<Int> analyse_scratch_worker_;
  /// The analyse arena: one block, reused by successive analyse() calls,
  /// for every analysis temporary (adjacency, AMD's arrays, etree and
  /// counts, amalgamation, assembly tree). Never zero-filled: each user
  /// initialises what it reads.
  std::unique_ptr<Int[]> analyse_arena_;
  std::size_t analyse_arena_size_ = 0;
};

} // namespace smf
