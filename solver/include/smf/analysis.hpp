#pragma once
#include "smf/types.hpp"
#include "smf/control.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/etree.hpp"
#include "smf/supernode.hpp"
#include "smf/assembly_tree.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace smf {

/// A process-unique, nonzero number for each AnalysisKeep constructed.
inline std::uint64_t next_analysis_serial() noexcept {
    static std::atomic<std::uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

/// All symbolic analysis outputs needed by the factorization phase.
struct SlackPlan;  // slack_elimination.hpp
class ScalarLdlt;  // scalar_ldlt.hpp

struct SkipTrialFallback;

struct AnalysisKeep {
    /// Identifies this analysis (a copy is the same analysis): FactorKeep
    /// state tied to an analysis (FactorKeep::delay_analysis) compares it,
    /// never an address that a later analysis could reuse.
    std::uint64_t            serial = next_analysis_serial();
    CscLower                 cleaned;           ///< cleaned input (from check_matrix)
    // The orig_* arrays are empty when input_clean: the input then has the
    // layout of cleaned, and orig_to_perm_idx maps its entries.
    std::vector<Int>         orig_col_ptr;      ///< original input col_ptr for pattern validation
    std::vector<Int>         orig_row_idx;      ///< original input row_idx for pattern validation
    std::vector<Int>         orig_to_clean_idx; ///< map: original entry k -> slot in cleaned (-1 if out of range)
    std::vector<Int>         orig_to_perm_direct; ///< map: original entry k -> slot in permuted matrix (-1 if out of range)
    bool                     input_clean = false; ///< input had sorted, unique, in-range rows (re-analyses of this pattern may pass Control::check_input = false)
    std::vector<Int>         perm_col_ptr;      ///< col_ptr of permuted matrix (pattern only, for fast value permutation); empty when ordering is identity
    std::vector<Int>         perm_row_idx;      ///< row_idx of permuted matrix (pattern only, for fast value permutation); empty when ordering is identity
    std::vector<Int>         orig_to_perm_idx;  ///< scatter map: clean entry k → slot in permuted matrix (O(nnz) value permutation); empty when ordering is identity
    std::vector<Int>         perm;              ///< perm[new] = old (fill-reducing)
    std::vector<Int>         iperm;             ///< iperm[old] = new
    EliminationTree          etree;             ///< elimination tree of the permuted matrix
    std::vector<Supernode>   supernodes;        ///< amalgamated supernodes (postorder; tree via parent and children())
    // Supernode tree in flat CSR form (no per-supernode heap storage).
    std::vector<Int>         child_ptr;         ///< nsn + 1 offsets into child_idx
    std::vector<Int>         child_idx;         ///< children of each supernode, descending postorder
    std::vector<Int>         front_row_ptr;     ///< nsn + 1 offsets into front_row_idx
    std::vector<Int>         front_row_idx;     ///< rows of each front, sorted ascending
    /// Optional parent-row scatter maps, one per child slot t = child_ptr[s] + k:
    /// cpr_idx[cpr_ptr[t] .. cpr_ptr[t+1]) gives, for child k's i-th extension
    /// row, its position in front s. Both empty when not stored (analyse does
    /// not store them; factorization computes the map on demand); otherwise
    /// cpr_ptr has child_idx.size() + 1 entries.
    std::vector<Int>         cpr_ptr;
    std::vector<Int>         cpr_idx;
    std::vector<Int>         postorder;         ///< supernode postorder: postorder[i] = s means supernode s is i-th in children-before-parents order
    std::vector<Int>         solve_postorder;   ///< supernode postorder reused by triangular solves
    std::vector<double>      matching_scale;    ///< Matching ordering: its matching's scaling of the analysed values (else empty)
    /// matching_scale is a partial matching's (Info::matching_trial
    /// Diagonal: the dense columns unmatched; RejectedInitial: a nearly
    /// complete initial matching), not the optimal matching's scaling of
    /// the analysed values: ScalingMethod::Auto applies it, but the
    /// scale-on-delay trigger stays armed and computes the full matching's,
    /// and ScalingMethod::Matching never reuses it.
    bool                     matching_scale_partial = false;
    /// The auto ordering computed the matching ordering (a KKT-like matrix)
    /// and kept AMD or METIS: the matching's scaling would not pay off
    /// without its ordering (ScalingMethod::Auto applies none). False for a
    /// diagonal trial (MatchingTrial::Diagonal), which keeps a scale.
    bool                     matching_rejected = false;
    /// matching_rejected with the exact matching computed (Info::
    /// matching_trial Exact or ResumedExact): its scaling of the analysed
    /// values, which ScalingMethod::Auto does not apply; the scale-on-delay
    /// trigger (Control::scale_on_delay_ratio) reuses it when it factors
    /// those same values. Else empty.
    std::vector<double>      rejected_matching_scale;
    Int                      n = 0;             ///< matrix order (= cleaned.n)
    /// Auto ordering of an indefinite matrix with values that did not end
    /// up with the matching ordering: factor() may re-analyse with it
    /// (Control::matching_trigger = RealizedDelays).
    bool                     matching_trigger_eligible = false;
    /// Control::skip_trial_gate skipped the auto matching trial
    /// (Info::matching_trial_skipped): factor() may arm the scale-on-delay
    /// rescue below kWeakPivotRatio (Control::skip_trial_rescue_ratio).
    bool                     matching_trial_skipped = false;
    /// Control::skip_trial_fallback: set when the trial was skipped under
    /// it, null otherwise. Shared by copies of this keep.
    std::shared_ptr<SkipTrialFallback> skip_fallback;
  /// A matching trial given up while its worker thread was inside a step
  /// that cannot be interrupted (num_threads > 1): the worker finishes the
  /// step on memory of its own and ends. Joined by the destructor.
  std::shared_ptr<void> abandoned_trial;
    /// The base AMD flops per row the gate decided on (Info::
    /// matching_gate_flops_per_row); 0 when it was not evaluated.
    double                   matching_gate_flops_per_row = 0.0;
    /// RealizedDelays: the matching-ordering analysis of this pattern that
    /// factor() made once a factorization delayed more than 5% of n pivots;
    /// every later factor() of this keep uses it. Set at most once
    /// (matching_reanalysis_tried); mutable because factor() takes the keep
    /// const, so one keep must not be factored from two threads at once.
    mutable std::shared_ptr<AnalysisKeep> matching_reanalysis;
    mutable bool             matching_reanalysis_tried = false;
    /// Control::slack_elimination: the pairs and the reduced matrix's
    /// analysis (slack_elimination.hpp); null when the reduction does not
    /// apply. This keep's own analysis is the full matrix's, kept for the
    /// factorizations that take it.
    std::shared_ptr<const SlackPlan> slack;
    /// Control::scalar_ldlt: the scalar factorization's analysis of
    /// `cleaned` in this analysis' order (perm); a FactorKeep's scalar
    /// factor starts as a copy. Null when not asked for.
    std::shared_ptr<const ScalarLdlt> scalar;
    /// Factorizations in a row that took the full matrix because a pair's
    /// pivot failed; from kSlackMaxFallbacks on, factor() stops trying the
    /// plan (mutable for the same reason as matching_reanalysis).
    mutable int              slack_fallbacks_in_row = 0;

    /// Number of supernodes (= supernodes.size()).
    Int num_supernodes() const { return static_cast<Int>(supernodes.size()); }

    /// Children of supernode s in descending postorder.
    std::span<const Int> children(Int s) const {
        const auto i = static_cast<std::size_t>(s);
        return std::span<const Int>(child_idx).subspan(
            static_cast<std::size_t>(child_ptr[i]),
            static_cast<std::size_t>(child_ptr[i + 1] - child_ptr[i]));
    }

    /// Row indices of supernode s's front, sorted ascending (the first
    /// width() of them are its pivot columns).
    std::span<const Int> front_rows(Int s) const {
        const auto i = static_cast<std::size_t>(s);
        return std::span<const Int>(front_row_idx).subspan(
            static_cast<std::size_t>(front_row_ptr[i]),
            static_cast<std::size_t>(front_row_ptr[i + 1] - front_row_ptr[i]));
    }

    /// Number of rows of supernode s's front.
    Int front_size(Int s) const {
        const auto i = static_cast<std::size_t>(s);
        return front_row_ptr[i + 1] - front_row_ptr[i];
    }

    /// True when the per-child parent-row maps are stored (cpr_ptr non-empty).
    bool has_child_parent_rows() const { return !cpr_ptr.empty(); }

    /// Positions in front s of child k's extension rows (k indexes children(s)).
    /// Empty when has_child_parent_rows() is false: callers then compute the
    /// map themselves.
    std::span<const Int> child_parent_rows(Int s, Int k) const {
        if (cpr_ptr.empty()) return {};
        const auto t = static_cast<std::size_t>(child_ptr[static_cast<std::size_t>(s)] + k);
        return std::span<const Int>(cpr_idx).subspan(
            static_cast<std::size_t>(cpr_ptr[t]),
            static_cast<std::size_t>(cpr_ptr[t + 1] - cpr_ptr[t]));
    }
};

/// What factor() found out about an analysis whose matching trial was
/// skipped (Control::skip_trial_fallback): decided at most once. The
/// analysis' own (AnalysisKeep::skip_fallback) serves every factorization of
/// it; in deterministic mode each FactorKeep has one (its `owed` and
/// `control` unused), so that no result depends on which came first.
struct SkipTrialFallback {
    std::mutex mutex;
    bool decided = false;
    int  confirmed_zeros = -1;  // zero pivots left under an exact matching scaling; -1: none
    std::uint64_t confirmed_values = 0;  // a hash of the values they were found on
    /// The fallback alone allowed the skip (pivot_u or the flops per row lie
    /// outside the plain gate's bounds): a factor() that cannot run it makes
    /// up for the trial first.
    bool owed = false;
    Control control;  // the analysis' own, for the new analysis
    /// The analysis with the trial's matching ordering; null while not
    /// decided, or when the trial kept the base ordering.
    std::shared_ptr<const AnalysisKeep> analysis;
};

} // namespace smf
