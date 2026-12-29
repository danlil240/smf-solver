#pragma once
#include "smf/types.hpp"
#include "smf/error.hpp"

namespace smf {

/// Wall time of each analyse phase (seconds). The phases partition
/// Info::analyse_seconds: matching covers the maximum-product matching
/// ordering/scaling work (including the auto-matching trial), ordering the
/// rest of the ordering choice (AMD/METIS/identity), etree_counts the
/// elimination tree and column counts, amalgamate the postorder relabelling
/// and relaxed amalgamation, assembly_tree the permuted pattern plus
/// assembly tree, keep_build the AnalysisKeep assembly.
struct AnalysePhaseSeconds {
    double check         = 0.0;
    double ordering      = 0.0;
    double matching      = 0.0;
    double etree_counts  = 0.0;
    double amalgamate    = 0.0;
    double assembly_tree = 0.0;
    double keep_build    = 0.0;
};

struct Info {
    // Top-level status
    ErrorCode    status              = ErrorCode::Success;
    FactorStatus factor_status       = FactorStatus::Success;

    // Matrix input diagnostics
    int          matrix_duplicates   = 0;
    int          matrix_missing_diag = 0;
    int          matrix_out_of_range = 0;

    // Rank information
    int          structural_rank     = 0;
    int          numerical_rank      = 0;

    // Ordering used (value matches OrderingMethod enum)
    int          ordering_used       = 0;
    /// OrderingMethod::UserSupplied: user pairs that could not be kept in
    /// one supernode because the second is not the etree parent of the first.
    int          pairs_split         = 0;
    /// 1 when this factor() re-analysed with the matching ordering
    /// (Control::matching_trigger = RealizedDelays: the first factorization
    /// delayed more than 5% of n pivots), else 0.
    int          matching_reanalyses = 0;
    /// How analyse() decided the auto matching trial.
    MatchingTrial matching_trial     = MatchingTrial::None;
    /// The trial's predicted factor flops (sum of squared column counts) of
    /// the matching ordering over the base (AMD/METIS) ordering's, built
    /// from the matching's initial phase (its compressed AMD ordering, only
    /// when the searches exceeded the budget and the base ordering's factor
    /// was not dear enough to resume them outright) and from the exact
    /// matching. 0 when not computed.
    /// matching_initial_ratio is set as soon as the initial ordering is
    /// compared, so it stays set when the resumed exact matching then
    /// fails (matching_trial None, matching_exact_ratio 0); a trial
    /// rejected on the initial ordering (RejectedInitial) has no exact
    /// ratio, and one whose searches stayed within the budget (Exact) no
    /// initial ratio.
    double       matching_initial_ratio = 0.0;
    double       matching_exact_ratio   = 0.0;
    /// Control::skip_trial_gate: true when analyse() skipped the auto
    /// matching trial (matching_trial then None, the base AMD ordering kept).
    bool         matching_trial_skipped = false;
    /// Control::skip_trial_gate: the base AMD ordering's predicted flops per
    /// row the gate decided on (sum of squared column counts / n); 0 when
    /// the gate was not evaluated (off, pivot_u above its bound where
    /// Control::skip_trial_fallback cannot run, no trial, or a diagonal one).
    double       matching_gate_flops_per_row = 0.0;
    /// 1 when this factor() computed a scale-on-delay matching scaling
    /// (delay_rescales) under the rescue that only the skip-trial gate armed
    /// (Control::skip_trial_rescue_ratio), else 0.
    int          skip_trial_rescues  = 0;
    /// 1 when this factor() analysed its values again with the skipped trial
    /// (Control::skip_trial_fallback), whatever that trial decided, else 0.
    int          skip_trial_fallbacks = 0;
    /// Indefinite factor(): the scaling the returned factor was computed
    /// with (a ScalingMethod value; Auto reports what it resolved to: None,
    /// or Matching for the analysis' or the scale-on-delay matching scale).
    int          scaling_used        = 0;
    /// 1 when this factor() computed a new matching scaling of its values
    /// for the scale-on-delay trigger (Control::scale_on_delay_ratio): after
    /// a factorization stopped at the threshold, or when the scale kept from
    /// an earlier one no longer fit (Control::scale_on_delay_reuse_tol);
    /// else 0.
    int          delay_rescales      = 0;
    /// Slack-pair elimination (Control::slack_elimination): analyse() the
    /// pairs its plan eliminates (0: none, the full matrix only); factor()
    /// the pairs this factorization eliminated, and 1 in slack_fallbacks when
    /// a pair's pivot failed and it took the full matrix.
    int          slack_pairs         = 0;
    int          slack_fallbacks     = 0;
    /// Control::scalar_ldlt: factor() sets scalar_path to 1 when the scalar
    /// factorization produced this factor, scalar_fallbacks to 1 when it
    /// stopped at a pivot and the multifrontal path took over.
    int          scalar_path         = 0;
    int          scalar_fallbacks    = 0;
    /// Solve: refinement steps the slack path's accuracy check took, and 1
    /// when it then solved with the full matrix's factor instead.
    int          slack_refine_steps  = 0;
    int          slack_solve_fallbacks = 0;
    /// 1 when this factor() stopped a factorization at the scale-on-delay
    /// work limit, or threw away a factor whose kept scale failed the
    /// accuracy probe (that work was spent), else 0.
    int          delay_stops         = 0;
    /// 1 when the factorization stopped at Control::cascade_stop_ratio (no
    /// factor: FactorStatus::MaxPivotDelays), else 0.
    int          cascade_stop        = 0;
    /// 1 when the try delay_stops counts stopped at the early crossing
    /// (Control::scale_on_delay_early_ratio), not at the work limit, else 0.
    int          delay_early_stops   = 0;
    /// Seconds of the stopped or failed try that delay_stops counts (the
    /// part of factor_seconds folded in from it); 0 when no try was spent.
    double       delay_try_seconds   = 0.0;
    /// Seconds inside the rescue's matching scaling (part of
    /// factor_seconds); 0 when no matching ran.
    double       delay_matching_seconds = 0.0;
    /// 1 when this factor() took the static path (Control::static_fallback_
    /// after_cascade after an earlier cascade of this analysis, or
    /// Pivoting::Static), else 0.
    int          static_fallback     = 0;
    /// 1 when this factor() tried the static path of Control::static_
    /// fallback_after_cascade and threw it away (it perturbed pivots, or its
    /// growth was too large), the rescue's matching scaling following; its
    /// time is in delay_try_seconds. Else 0.
    int          static_rejects      = 0;
    /// FactorKeep::pivot_growth of this factor (0: no forced pivot).
    double       pivot_growth        = 0.0;

    // Inertia
    int          num_negative        = 0;   // negative eigenvalues
    int          num_zero            = 0;   // zero eigenvalues
    int          num_positive        = 0;   // positive eigenvalues

    // Factorization counts
    LongInt      actual_factor_entries  = 0;
    LongInt      predicted_factor_entries = 0;
    double       predicted_flops        = 0.0;
    /// analyse(): the merge rule was too generous for
    /// Control::max_factor_entries: 1 = Amalgamation::Smf used instead, 2 =
    /// no merges. 0: Control::amalgamation as asked (also when nothing fits).
    int          amalgamation_reduced   = 0;
    double       actual_flops           = 0.0;
    /// Indefinite factor(): sum over fronts of (fully summed columns) x
    /// (rows)^2 as factored, delayed columns included; without delays it is
    /// predicted_flops. The scale-on-delay trigger's work measure
    /// (Control::scale_on_delay_ratio).
    double       front_work             = 0.0;
    int          delayed_pivots         = 0;
    /// Pivots perturbed by static pivoting, or raised from rounding level in
    /// a positive definite factorization (Control::posdef_pivot_tol).
    int          static_pivots          = 0;
    /// False iff this factorization perturbed a pivot by static pivoting
    /// (static_pivots > 0: Control::delay_budget, static_pivot_tol,
    /// fallback_static_pivot_tol, posdef_pivot_tol): the inertia counts are then those of a
    /// perturbed matrix, not necessarily of A.
    bool         inertia_exact          = true;
    /// Control::delay_budget: fronts factored a second time, with the static
    /// path, because their delays would have taken the count past the budget.
    int          delay_budget_retries   = 0;
    /// Fully summed columns the APTP front kernel failed (summed over
    /// fronts, before the TPP fallback; Control::front_kernel, and the tile
    /// fronts of Control::top_tiles whatever the kernel). Those the
    /// fallback could not pivot either are also in delayed_pivots.
    int          aptp_failed_columns    = 0;
    /// Subtree ranges factored concurrently (0 = serial): delay-budget
    /// regions, else tasks of adjacent light subtrees merged (thread_plan.hpp,
    /// partition_tasks).
    int          parallel_subtrees      = 0;
    /// Fronts factored as 2D tile tasks at the top of the tree
    /// (Control::top_tiles).
    int          top_tile_fronts        = 0;
    /// SPD fronts factored with dpotrf + dtrsm + dsyrk
    /// (Control::posdef_front_kernel = Lapack); 0 with the Ldlt kernel.
    int          posdef_lapack_fronts   = 0;
    /// Subtree-parallel engine (parallel_subtrees > 0): fronts of the top
    /// of the tree factored, after the subtrees (also after a stop).
    int          top_part_fronts        = 0;
    /// Of those, the fronts taken from the top-part scheduler's shared
    /// ready list; the others were continued by the thread that factored
    /// their last child (a chain runs on one thread).
    int          top_part_queue_pops    = 0;
    /// Control::parallel_front_assembly: top fronts assembled in column
    /// blocks on several threads.
    int          parallel_assembly_fronts = 0;
    /// Fronts outside the top phase that ran their BLAS on more than one
    /// thread (Control::front_team_min_work).
    int          blas_team_fronts = 0;
    /// Control::top_critical_shares: 1 when this factorization's top-front
    /// priorities came from realized front sizes (an earlier factorization of
    /// this analysis), 0 from the symbolic sizes.
    int          top_priority_from_realized = 0;
    /// Threads the factorization ran on (1 = serial).
    int          threads_used           = 1;
    /// Control::thread_plan_front_costs: 1 when this factorization's thread
    /// plan was rebuilt from the previous factorization's realized front sizes
    /// (delays included), its total having moved more than 10% from the plan's.
    int          plan_from_realized     = 0;
    /// Control::factor_in_place: 1 when a slice outgrew its reservation (or
    /// none could be reserved) and the factor was gathered into one array.
    int          factor_store_regathers = 0;
    /// 2x2 pivot blocks of the factorization (the count of tag-2 D entries).
    int          two_by_two_pivots      = 0;
    /// Control::zero_pivot_tol: 1 when the matrix was factored a second time
    /// with its rounding-error pivots taken as zero.
    int          roundoff_refactors     = 0;
    /// Control::cached_solve_layout: 1 when the solve's top layout (tree, row
    /// map, thread count) was reused from the previous factorization.
    int          solve_layout_reused    = 0;
    /// Subtree-parallel engine (parallel_subtrees > 0), wall seconds of its
    /// phases, 0 when serial: the subtrees, the top part, and the gather of
    /// the per-thread factors into one array.
    double       subtree_seconds        = 0.0;
    double       top_seconds            = 0.0;
    double       gather_seconds         = 0.0;
    /// Contribution blocks of small fronts handed to their parent in a
    /// small-front buffer instead of the stack (Control::small_front_kernels).
    int          small_front_handovers  = 0;
    /// Small fronts taken with the row positions the analysis fixes
    /// (small_front_maps.hpp): no child delayed a column. 0 in the first
    /// factorization of an analysis, which has no maps yet.
    int          small_static_fronts    = 0;
    /// After FactorStatus::InertiaExceeded: predicted flops (sum of p f^2,
    /// as predicted_flops) of the fronts that were not factored.
    double       aborted_flops_skipped  = 0.0;

    // Assembly tree stats
    int          max_front_size         = 0;
    int          max_supernode_size     = 0;
    int          max_tree_depth         = 0;

    // Timings (seconds)
    double       analyse_seconds        = 0.0;
    AnalysePhaseSeconds analyse_phases;
    double       factor_seconds         = 0.0;
    /// Control::cache_inverse_diag: fronts whose L11^-1 the last factor()
    /// cached, and the time that took (included in factor_seconds).
    int          inverse_diag_fronts    = 0;
    double       inverse_diag_seconds   = 0.0;
    double       solve_seconds          = 0.0;
    double       refinement_seconds     = 0.0;
    int          refinement_iterations  = 0;

    // Arena memory diagnostics
    long         arena_peak_bytes       = 0;
    int          arena_growths          = 0;
};

} // namespace smf
