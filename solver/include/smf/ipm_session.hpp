#pragma once
#include "smf/analysis.hpp"
#include "smf/control.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/dense_indef.hpp"
#include "smf/error.hpp"
#include "smf/factor_posdef.hpp"
#include "smf/info.hpp"
#include "smf/refinement.hpp"
#include "smf/scalar_ldlt.hpp"
#include "smf/solver.hpp"
#include "smf/types.hpp"
#include "smf/solve_pool.hpp"
#include "smf/workspace.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace smf {

enum class StaticMode { Off, Fallback, Regularized };

/// Feature 5, whether the session refines its full solves (IpmSession).
/// Auto: unless the caller is seen to refine them itself. Matching: as Auto,
/// but only solves whose factor carries a matching scale that can spoil them
/// (scale_amplifies).
enum class IpmRefine { Off, Matching, Auto, On };

/// Interior-point options of an IpmSession.
///
/// abort_on_wrong_inertia and reanalyse default to false. The original
/// design had abort_on_wrong_inertia = true, and reanalyse (added beside it)
/// was true until the gates ran. Both features failed their gates on the IPOPT tuning
/// and held-out models (docs/performance/2026-10-26-ipm-mode.md), so the
/// measured decision is off and a caller opts in explicitly.
struct IpmControl {
  bool       learn_inertia          = true;  // infer the expected #neg from accepted factors
  bool       abort_on_wrong_inertia = false; // stop once #neg exceeds the expectation (gate failed: off)
  bool       reanalyse              = false; // Feature 2: re-analysis from the realized order (gate failed: off)
  double     reanalyse_delay_frac   = 0.01;  // delays > frac * n -> try realized-order re-analysis
  double     reanalyse_flops_ratio  = 1.0;   // adopt only if predicted flops <= ratio * last actual
  int        reanalyse_min_gap      = 5;     // factorizations between re-analysis attempts
  StaticMode static_mode            = StaticMode::Off;
  // Static modes: every pivot raised by static pivoting counts as a zero
  // eigenvalue (Control::static_pivots_as_zero). Off by default, where only
  // a pivot raised from an exact zero counts as zero and one raised from a
  // nonzero value keeps its sign: with all of them zero, IPOPT's delta_c
  // cannot lift pivots raised relative to a max|A| that grows with delta_x
  // (cops_elec_200 fails).
  bool       static_as_zero         = false;
  double     reg_rho                = 1e-8;  // Regularized: rho relative to max|A| after scaling
  // Feature 4, the shifted scalar path (off at 0): an absolute diagonal shift,
  // + on primal and - on constraint rows; see IpmSession.
  double     scalar_shift           = 0.0;
  double     scalar_refine_tol      = 1e-6;  // residual ratio a scalar solve must reach (IPOPT refines further)
  int        scalar_refine_max      = 5;     // refinement steps it gets for that
  int        scalar_confirm         = 2;     // wrong counts checked by the exact factorization first
  int        scalar_confirm_every   = 5;     // and then this many in a row are checked once
  int        scalar_max_failures    = 3;     // failures before the pattern stays multifrontal
  double     scalar_max_work        = 5e7;   // ScalarLdlt::factor_work() above which it is not used
  // Feature 5, refined solves; see IpmSession. The tolerance and the step
  // limit are IPOPT's (residual_ratio_max, max_refinement_steps), the raised
  // threshold is what IPOPT makes of ma97_u = 1e-8 after a failed refinement.
  IpmRefine  refine                 = IpmRefine::Off;
  double     refine_tol             = 1e-10; // residual ratio a solve must reach
  int        refine_max_steps       = 10;    // refinement steps it gets for that
  double     refine_pivot_u         = 1e-6;  // Control::pivot_u from the first stalled refinement on
  // Feature 6, equilibration scaling where unscaled pivoting breaks down; see
  // IpmSession. Independent of refine.
  bool       rescue_scaling         = false;
  // Feature 7, Control::pivot_search_growth only where the caller does not
  // vouch for the solves itself; see IpmSession. False: every factorization
  // uses the value it was given.
  bool       search_on_demand       = false;
  // Feature 8, the matching ordering after all where the delays of the kept
  // one cost more than it would; see IpmSession.
  bool       rescue_ordering        = false;
  double     rescue_ordering_work   = 4.0;   // front work over the delay-free work that asks for it
  double     rescue_ordering_mean   = 2.0;   // and the mean flops so far, over the delay-free ones
  double     rescue_ordering_flops  = 0.8;   // adopt only if predicted flops <= ratio * that mean
  // Feature 9, nested dissection of AMD's core in a session longer than the
  // analysis planned for; see IpmSession.
  bool       dissect_core           = false;
  double     dissect_core_after     = 2.0;   // not before this many times Control::expected_refactors
  double     dissect_core_share     = 0.04;  // nor before it is estimated at this share of the time so far
  double     dissect_core_flops     = 0.7;   // adopt only if predicted flops <= ratio * AMD's
};

enum class IpmFactorStatus { Ok, WrongInertia, Singular, Error };

struct IpmStats {
  int factorizations = 0, accepted = 0, aborted = 0;
  int reanalyses_tried = 0, reanalyses_adopted = 0, reanalyses_reverted = 0;
  long static_pivots = 0;  // Info::static_pivots summed over the complete factorizations
  double flops_avoided = 0.0;  // predicted flops of the fronts skipped by aborts
  double reanalyse_seconds = 0.0;  // wall time of the re-analyses (inside factor())
  // Feature 4. Every factorization is either kept on the scalar path or run
  // by the multifrontal one.
  int scalar_kept = 0;             // scalar factors reported to the caller
  int scalar_breakdowns = 0;       // an unusable pivot
  int scalar_wrong_inertia = 0;    // negative count not the constraint rows'
  int scalar_checked = 0;          // of those, decided by the multifrontal factorization
  int scalar_stalled = 0;          // a solve whose refinement missed the target: refactored
  int scalar_contradicted = 0;     // refactored for a solve, with another inertia than factor() reported
  long scalar_refine_steps = 0;
  // Feature 5.
  bool refine_active = false;      // the session refines its solves (Auto: as decided so far)
  long refine_steps = 0;
  int refine_raised = 0;           // 1 after a stall raised the pivoting (once per history)
  int refine_undone = 0;           // 1 when the raised pivoting left no usable factor
  int refine_contradicted = 0;     // the raised factor has another inertia than factor() reported
  long refine_checked = 0;         // IpmRefine::Matching: solves whose residual was looked at
  long refine_missed = 0;          // IpmRefine::Matching: solves that stayed above refine_tol
  long refine_equilibrated = 0;    // factorizations equilibrated because the caller raised pivot_u
  int cascade_retried = 0;         // a cascade stop factored again with equilibration (once per history)
  int cascade_rescued = 0;         // 1 when that gave a factor
  // Feature 7.
  int searched = 0;                // factorizations that looked for better pivots (all without search_on_demand)
  // Feature 8 (its time counts in reanalyse_seconds).
  int orderings_tried = 0, orderings_adopted = 0, orderings_reverted = 0;
  // Feature 9 (its time too).
  int cores_tried = 0, cores_adopted = 0, cores_reverted = 0;
};

/// One KKT pattern factorized repeatedly by an interior-point method.
///
/// The session owns the Solver, the AnalysisKeep, the FactorKeep and the
/// workspaces, and reuses them across refactorizations.
///
/// Feature 1, inertia learning and early abort (IpmControl::learn_inertia,
/// abort_on_wrong_inertia): an interior-point method accepts a factor only
/// with one fixed number of negative pivots per pattern. The session learns
/// it from the last factor followed by a successful solve (or takes it from
/// factor()'s `expected_negatives`) and stops a later factorization as soon
/// as it has more negative pivots (IpmFactorStatus::WrongInertia). A solve
/// after such an abort first completes the factorization, so a wrong
/// expectation costs time, never correctness.
///
/// Feature 2, re-analysis from the realized pivot order (IpmControl::
/// reanalyse): when an accepted factor (one followed by a successful solve)
/// delayed more than reanalyse_delay_frac * n pivots (Info::delayed_pivots)
/// and at least reanalyse_min_gap factorizations separate this attempt from
/// the last one, the next factor() first analyses the pattern again from
/// that factor's realized elimination order and 2x2 pairs
/// (realized_pivot_order, OrderingMethod::UserSupplied). It adopts the new
/// analysis only if its predicted flops, counted as the factorization kernel
/// counts Info::actual_flops (sum over the fronts' pivots of r^2 + 2r, r the
/// rows below the pivot; not Info::predicted_flops' p f^2), are at most
/// reanalyse_flops_ratio x the accepted factor's actual flops. An empty
/// realized order or a failed analysis is a rejected attempt. The previous
/// analysis is kept while the adopted one is on probation: its first
/// complete factorization. If that delays more pivots than the accepted
/// factor did, the session reverts to the previous analysis at the next
/// factor() (the probation factor, which points at the new analysis, stays
/// usable for solves until then) and never re-analyses this pattern again.
/// analyse() starts a new history.
///
/// Feature 3, IpmControl::static_mode. Fallback: threshold pivoting with
/// delays, static pivots only where delaying fails (root fronts and fronts
/// over their delay budget). Both static modes factor with the serial
/// engine (Control::tree_parallel is forced off: the task-parallel engine
/// ignores the fallback, static and in-order settings). Regularized, the
/// quasidefinite mode:
///  - analyse() adds every structurally missing diagonal entry to the
///    pattern (values keep the input entry order and count) and analyses
///    with AMD (no matching ordering);
///  - the first factor() after analyse() classifies the rows, then they stay
///    fixed: a zero or missing diagonal is a constraint row, anything else
///    (negative included) a primal row (row_is_constraint());
///  - every factor() adds +rho to the primal and -rho to the constraint
///    diagonal, rho = reg_rho x max|A| after scaling, and factors with 1x1
///    pivots in order (no search, no delays); a pivot with |d| < rho is
///    raised to rho and counted in Info::static_pivots (IpmStats sums them);
///  - a raised pivot counts as a zero eigenvalue if it was raised from an
///    exact zero, else by its sign (hybrid), or always as a zero with
///    IpmControl::static_as_zero;
///  - every full solve is refined against the unregularized matrix, up to
///    Control::refinement_max_iters classical steps (RefineMethod::Classical
///    whatever Control::refine_method says: the plugin's semantics stay
///    those of the refinement before FGMRES).
///
/// Feature 4, IpmControl::scalar_shift > 0: small KKT systems are factored by
/// the scalar LDL^T (scalar_ldlt.hpp) of A + shift * S, S = +1 on primal and
/// -1 on constraint rows, instead of the multifrontal path. The rows are
/// classified at the first factor() after analyse(): a zero, missing or
/// negative diagonal is a constraint. The shifted factor is never trusted
/// on its own:
///  - an unusable pivot runs the multifrontal factorization of the same
///    values;
///  - its inertia is taken as it is when its negative pivots are as many as
///    the constraint rows, the count an interior-point method accepts. Any
///    other count is checked by the multifrontal factorization, whose
///    inertia is then reported, until scalar_confirm checks of the pattern
///    agreed that the inertia is wrong; after that only every
///    scalar_confirm_every-th wrong count in a row is (a caller that keeps
///    raising its regularization gets the exact answer);
///  - every full solve is refined against A until |b - A x| / (min(|x|,
///    1e6 |b|) + |b|) <= scalar_refine_tol (inf norms). The default is
///    loose: IPOPT refines every step itself, against its full system, to
///    1e-10, and each of its steps gains this factor again. A caller without
///    its own refinement sets a smaller one. When the refinement
///    stalls, the same values are factored by the multifrontal path and
///    the solve is repeated with that factor. Partial solves do the same.
///    The exact inertia may then differ from the one factor() reported (an
///    eigenvalue smaller than the shift). The solve still succeeds, as it
///    solves the caller's system, but the factor is not accepted or learned
///    from, IpmStats::scalar_contradicted counts it, and inertia() is the
///    exact one from then on: a caller that can still reject the step
///    compares it after solve().
/// A breakdown, a stall, and a negative count the multifrontal factor does
/// not confirm are failures; after scalar_max_failures of them the pattern
/// stays on the multifrontal path. Not used for positive definite matrices,
/// with a scaling to be computed, diagonal regularization (Control::
/// reg_diag_sign), a slack plan, re-analysis or a static mode. A scale passed
/// for reuse is not applied to the scalar factor.
///
/// Feature 5, IpmControl::refine: full solves refined for a caller that does
/// not do it. IPOPT normally refines every step against its full system and,
/// when that stalls, asks for a higher pivot threshold; with its option
/// fast_step_computation it does neither, and an inaccurate step goes
/// unnoticed. When active:
///  - every full solve is refined against the factored values until |b - A x|
///    / (min(|x|, 1e6 |b|) + |b|) <= refine_tol (inf norms, FP64), at most
///    refine_max_steps steps and only while a step halves the ratio. A solve
///    that meets it at once costs one residual;
///  - the first solve that stalls above refine_tol raises the pivoting: the
///    same values are factored again with pivot_u at least refine_pivot_u and
///    equilibration scaling, the solve is repeated, and the better solution
///    is returned. All later factorizations of the history keep both. The
///    scaling belongs to the threshold: without it the higher one runs into
///    delay cascades on badly scaled KKT systems. The inertia may then differ
///    from the one factor() reported: handled as for a contradicted scalar
///    factor (Feature 4).
/// IpmRefine::Auto starts like On and decides once, from the right-hand sides
/// of the first factors. A caller that refines follows every solve with one
/// for its residual on the same factor, which after a refined solve is tiny.
/// kRefineFollowed solved factors in a row with such a follow-up: the caller
/// refines, and the session stops refining and gives up the raised pivoting
/// for the rest of the history. kRefineUnfollowed in a row without: it does
/// not, and the session goes on. (One is no evidence: IPOPT does not refine
/// its first solve, the initial multipliers.) Waiting passively for that
/// evidence instead loses the gain: the first steps count most. A caller that
/// refines pays for the first few solves.
/// IpmRefine::Matching refines only solves whose factor carries a matching
/// scale: one computed by its own factorization (ScalingMethod::Matching) or
/// passed back for reuse (set_user_scale). On a KKT system whose entries span
/// many orders of magnitude so does that scale, and a factor that is accurate
/// for the scaled matrix can give solves that are wrong for the original one.
/// Scales that cannot take all digits (scale_amplifies) are left alone: the
/// solves with them are then not even checked.
/// Mostly one step repairs them. A solve that stalls keeps its factor
/// (IpmStats::refine_missed): raising the pivoting would replace the scale.
/// It watches the caller like Auto, and leaves the solves to one that refines.
/// Not used for positive definite matrices, in the static modes or on the
/// scalar path.
///
/// Control::pivoting = Pivoting::Static (the opt-in fast mode, any static
/// mode): every full solve with a static-path factor (FactorKeep::
/// static_path) is refined the same way, against the factored values, to
/// Control::refine_omega_target (the backward-error trigger).
///
/// Feature 6, IpmControl::rescue_scaling: equilibration scaling where
/// pivoting without it breaks down. It is independent of Feature 5 and does
/// nothing to a history that meets neither case:
///  - a caller that raises Control::pivot_u above the one the history began
///    with gets the scaling too (IPOPT raises ma97_u after a refinement that
///    fails, and leaves the scaling as it was);
///  - a factorization that stops at Control::cascade_stop_ratio is run once
///    more with the scaling before it is reported singular: the delays often
///    come from the scaling, and the shift a caller adds to a singular matrix
///    does not help then. If that gives a factor, the history keeps the
///    scaling. If it stops too (a matrix with a large null space), no later
///    stop of the history is retried.
/// Not for positive definite matrices or in the static modes.
///
/// Feature 7, IpmControl::search_on_demand: the search for better pivots
/// (Control::pivot_search_growth) costs time in every factorization, and what
/// it prevents, a solve that refinement cannot repair, a caller like IPOPT
/// finds out: it refines every step and asks for a higher pivot threshold
/// when that fails. The search then runs
///  - from the start of a history until the caller is seen to refine
///    (kRefineFollowed solved factors in a row, as for IpmRefine::Auto). A
///    caller that is never seen to do so (IPOPT with fast_step_computation)
///    keeps it for the whole history;
///  - in the factorization after one the caller did not solve with: an
///    inaccurate factor can have the wrong inertia, which refused it;
///  - in all later ones once the caller raised Control::pivot_u above the
///    history's first value, or Feature 5 did;
///  - in every one on an ordering that Feature 8 adopted, in a later history
///    on the kept analysis (restart()) too. That ordering puts a variable and
///    its constraint next to each other, and where the first ordering delayed
///    the variable's tiny pivot, a loose threshold can now take it alone. The
///    search finds the pair, at about no extra time there.
///
/// Feature 8, IpmControl::rescue_ordering: the choice between the base
/// ordering and the matching ordering, made again from the work done. The
/// analysis skips the matching ordering (Control::skip_trial_gate) or rejects
/// it on predicted flops (AnalysisKeep::matching_rejected), and a prediction
/// knows nothing of delayed pivots: these can make the base ordering's factor
/// many times as dear. After a factorization whose front work reaches
/// rescue_ordering_work times the delay-free one, and once the history's
/// factorizations took rescue_ordering_mean times the delay-free flops on
/// average, the next factor() analyses its values with the matching ordering.
/// That is adopted if its predicted flops (counted as for Feature 2) are at
/// most rescue_ordering_flops times that average. A few dear factorizations
/// among many cheap ones thus neither change the ordering nor pay for the
/// analysis. After a rejection the next try waits until the average has grown
/// enough, and there are at most kOrderingTries. An adopted ordering is on
/// probation like Feature 2's: it is reverted, for good, if its first
/// complete factorization delays more pivots than the one that asked for it.
///
/// Feature 9, IpmControl::dissect_core: the analysis plans for
/// Control::expected_refactors factorizations, which repay METIS only where a
/// factor is dear. A session that goes on for dissect_core_after times as many
/// has more to gain. Where AMD's ordering was the automatic choice for an
/// indefinite matrix of more than 8192 rows, and its factor can gain from
/// another one (core_may_pay), the next factor() then dissects the core of
/// that ordering (order_core), a few times cheaper than the whole graph, once
/// it is estimated to cost at most dissect_core_share of the factorizations so
/// far: CoreOrdering::cost, times 1 + log2(threads) / 3 because a factorization
/// gains more from threads than the dissection does (not in deterministic mode).
/// That happens once per history, and depends on the pattern, the ordering, the
/// threads and the number of factorizations, not on a clock. The result is
/// adopted if it has at most dissect_core_flops of AMD's predicted flops, and
/// reverted, for good, if its first complete factorization takes more than
/// kCoreMaxActualFlops of the actual flops of the last one before. Shorter
/// sessions do not change in any way.
class IpmSession {
 public:
  /// Store the pattern (lower CSC; its own values are ignored) and start a
  /// new history: stats() is zeroed and the previous analysis and factor are
  /// dropped. With `values` (in the pattern's entry order, size nnz) the
  /// analysis runs now; with an empty span it runs inside the first factor(),
  /// which has values (the analysis needs them to recognise saddle points).
  ErrorCode analyse(const CscLower& pattern, std::span<const double> values,
                    const Control& ctrl, const IpmControl& ipm);

  /// Start a new history on the analysed pattern, as analyse() would for the
  /// same pattern and IpmControl, but keep the analysis, the scalar path's
  /// analysis and the workspaces. For a caller that solves one problem of
  /// this structure after another (replanning): the analysis was made from
  /// an earlier problem's values, so its value-dependent choices (ordering,
  /// matching) are that problem's. Everything learned from values (stats(),
  /// the expected inertia, the scalar path's row classes and failures, a
  /// re-analysis history) starts again; the factor is gone. Returns false,
  /// changing nothing, when there is no analysis to keep.
  bool restart(const Control& ctrl);

  /// Keeps the factorization's threads awake while the result lives, when the
  /// last factorization ran on several. factor() does so itself; a caller
  /// that prepares the values first can start it before that, so that waking
  /// the threads overlaps with its own work.
  PoolHold hold_threads() const { return PoolHold(factor_pool()); }

  /// The session's own values, in the order of analyse()'s pattern, for a
  /// caller that gathers them from elsewhere: it writes them here and hands
  /// this span to factor(), which then copies nothing. Empty when factor()
  /// must place them itself (rows without a diagonal entry got one).
  std::span<double> value_buffer() {
    return entry_map_.empty() ? std::span<double>(mat_.values) : std::span<double>();
  }
  /// to[k] = values[from[k]] for the caller above, on the factorization's
  /// threads when the last one ran on several and the matrix is large
  /// (Control::parallel_value_prep). Starts no thread and does not throw.
  void gather_values(const double* values, std::span<const int> from, std::span<double> to);

  /// Free the factor and the workspaces (they grow again at the next
  /// factor() and solve()); the analysis stays.
  void release_workspaces();
  /// An estimate of the memory the session holds: its analyses (the slack
  /// plan's and the scalar path's included), the factor and the workspaces.
  std::size_t memory_bytes() const;

  /// Factor new values in the pattern's entry order with the current
  /// Control (set_control / set_user_scale). Ok also covers
  /// FactorStatus::MaxPivotDelays; Singular is an indefinite factor with
  /// zero pivots (ErrorCode::SingularMatrix). A positive definite
  /// factorization of a matrix that is singular to working precision
  /// (Control::posdef_pivot_tol) is Ok, with inertia().zero > 0 and a usable
  /// factor; a matrix that is not positive definite is Error. Every other
  /// failure, including a failed deferred analysis (then analysis_keep() is
  /// null), is Error.
  /// info().factor_status is the engine's FactorStatus of this call.
  /// info().inertia_exact is false whenever a pivot was static-pivoted
  /// (the static modes, Control::static_pivot_tol or delay_budget) or raised
  /// from rounding level (Control::posdef_pivot_tol); the
  /// session reports it and does not act on it (the MA97 plugin turns it
  /// into a failure outside its own static modes).
  ///
  /// WrongInertia: the factorization stopped once its negative pivots
  /// exceeded the expectation (`expected_negatives` when given, else the
  /// learned one; armed only with IpmControl::abort_on_wrong_inertia and an
  /// indefinite matrix). inertia() / info().num_negative then hold the
  /// partial counts, num_negative > the expectation.
  IpmFactorStatus factor(std::span<const double> values,
                         std::optional<int> expected_negatives = {});

  /// Solve with the last factor, in place (b: n x nrhs, column-major).
  /// Returns 0 on success, nonzero (ErrorCode::NotInitialised) when there
  /// is no factor to solve with: none yet, a failed one, or a Singular one
  /// the engine never ran (a failure before it, e.g. the matching scaling
  /// finding no matching), which leaves no factor of these values; such a
  /// solve neither accepts the factor nor learns its inertia. A successful
  /// solve marks the last factor "accepted" (and, with learn_inertia, its
  /// negative count becomes the expectation). `job` selects a partial solve (MA97 jobs 1-4). The solve
  /// options come from the current Control. After a WrongInertia factor the
  /// stored values are first factorized in full, with the Control and user
  /// scale of that factor() call and no negative-pivot limit.
  int solve(double* b, int n, int nrhs, SolveJob job = SolveJob::Full);

  /// Inertia of the last factor. A successful SPD factor has no negative
  /// eigenvalue; its raised pivots (Control::posdef_pivot_tol) count as zero.
  InertiaCounts inertia() const;
  /// Statistics of the analysis and the last factor (solves keep their own).
  /// analyse_seconds is the analysis' wall time, also when it ran inside
  /// factor().
  const Info& info() const { return info_; }
  const IpmStats& stats() const { return stats_; }
  /// The learned expectation: the negative count of the most recent factor
  /// followed by a successful solve; unset before one, and after analyse().
  std::optional<int> expected_negatives() const { return expected_neg_; }
  /// Increases on every analyse() and factor() call (never reset): a caller
  /// holding several handles to one session (the MA97 plugin's fkeeps)
  /// records it at factor time to tell whether the session's factor is
  /// still the one its handle was given.
  std::uint64_t factor_generation() const { return factor_generation_; }

  /// Replace the Control used by the next factor and solve (an MA97 caller
  /// passes a control block on every call: pivot threshold, matrix type,
  /// scaling and solve options may change between factorizations). It does
  /// not change the last factor: factor() keeps its own copy of the Control
  /// (and of the user scale) for completing an aborted factorization.
  void set_control(const Control& ctrl);
  /// Control::user_scale for the next factor only (cleared after it): the
  /// MA97 "reuse" scaling. Call after set_control. factor() copies the n
  /// values, so the buffer need only live until factor() returns.
  /// `amplifies`: an earlier matching scaling computed it, and
  /// scale_amplifies() holds for it (for IpmRefine::Matching; the caller tests
  /// a scale once, not once per reuse).
  void set_user_scale(const double* scale, bool amplifies = false);

  /// Feature 3b (StaticMode::Regularized): whether row i is a constraint row
  /// (regularized by -rho). Decided at the first factorization after
  /// analyse() and then fixed; false before it, out of range, or in another
  /// mode.
  bool row_is_constraint(Int i) const;

  const FactorKeep& factor_keep() const { return fk_; }
  /// Whether factor_access.hpp's functions can read factor_keep(): a complete
  /// factor of the last values, not slack-reduced.
  bool factor_accessible() const;
  /// set_pivots() on the last factor. Until the next factor(), solves use the
  /// new D and are not refined (the factor is no longer that of the values).
  bool set_factor_pivots(std::span<const double> d);
  /// The current analysis; null before it has run or after it failed.
  const AnalysisKeep* analysis_keep() const { return ak_.get(); }
  /// Feature 2: the analysis kept while an adopted one is on probation, or
  /// until a revert takes effect; null otherwise. factor_keep().analysis is
  /// always analysis_keep(), this one, or null.
  const AnalysisKeep* previous_analysis_keep() const { return prev_ak_.get(); }

 private:
  ErrorCode run_analysis();  // analyse mat_ with ctrl_; times it in info_.analyse_seconds
  // One engine factorization of mat_ with factor_ctrl_ and the given
  // negative-pivot limit (-1 off); sets the factor state, settles a
  // probation and returns the IpmFactorStatus.
  IpmFactorStatus run_factor(int max_negative_pivots);
  // Feature 2. After an accepted factor: arm a re-analysis for the next
  // factor() if this one delayed enough and the gap allows it.
  void consider_reanalysis();
  // At the start of factor(): carry out a pending revert or re-analysis.
  void prepare_analysis();
  // Make `nak` the current analysis, on probation: its first complete
  // factorization may delay at most `delays` pivots.
  void adopt_analysis(std::unique_ptr<AnalysisKeep> nak, const Info& ainfo, int delays);
  // Feature 8. After a factorization that ran: count its work and arm the
  // matching ordering for the next factor(). prepare_ordering: analyse with
  // it; true when it is adopted.
  static constexpr int kOrderingTries = 2;
  void consider_ordering();
  bool prepare_ordering();
  void reset_ordering();
  bool ordering_armed_ = false;
  bool ordering_probation_ = false;    // the analysis on probation is Feature 8's
  int ordering_delays_ = 0;            // delays of the factorization that armed it
  double ordering_flops_ = 0.0;        // predicted flops of the last one rejected
  double work_flops_ = 0.0;            // actual flops of the history's factorizations
  int work_factors_ = 0;               // and their number
  std::uint64_t reordered_serial_ = 0; // AnalysisKeep::serial of the ordering last adopted; 0: none
  std::uint64_t free_serial_ = 0;      // AnalysisKeep::serial that the next two belong to; 0: none
  double free_work_ = 0.0;             // its delay-free front work
  double free_flops_ = 0.0;            // and kernel flops
  // Feature 9: dissect the core when due, and adopt its ordering if it pays.
  static constexpr Int kCoreMinN = 8192;  // as for METIS in the analysis
  static constexpr double kCoreMaxActualFlops = 0.8;
  // Below so many flops per row the time goes with the rows, and a factor that
  // is mostly one dense front has it in any ordering. Of 140 KKT matrices over
  // kCoreMinN the dissection is due within 100 factorizations on 15; these two
  // leave out 4 of them, none that would switch.
  static constexpr double kCoreMinFlopsPerRow = 2000.0;
  static constexpr double kCoreMaxDenseShare = 0.7;
  bool core_may_pay() const;
  void prepare_core();
  double core_from_ = 0.0;             // factorizations to wait for; negative: no more tries
  double last_flops_ = 0.0;            // actual flops of the last complete factorization
  double probation_flops_ = 0.0;       // those an ordering of Feature 9 is judged on; 0: another feature's
  // Free prev_ak_ after a passed probation (kept if fk_ still points at it).
  void drop_previous_analysis();
  // Copy input values (input entry order) into mat_ (through entry_map_).
  void load_values(std::span<const double> values);
  // Feature 4. try_scalar: factor mat_'s values on the scalar path; true when
  // the factor is kept. scalar_solve: solve and refine nrhs right-hand sides
  // in place; false (b untouched) when a refinement stalled.
  bool try_scalar();
  bool scalar_solve(double* b, int nrhs);
  void scalar_failure();
  // Feature 5. watch_factor: at the start of factor(), count the last factor
  // for or against a caller that refines. follows_up: whether a right-hand
  // side of norm bn is one for the last solve's residual. refine_column:
  // refine one solution in place, return its residual ratio. refine_full:
  // refine nrhs solutions x of refine_rhs_, raising the pivoting on a stall.
  static constexpr int kRefineFollowed = 2;
  static constexpr int kRefineUnfollowed = 3;
  void reset_refinement();
  void watch_factor();
  bool follows_up(double bn) const;
  double refine_column(const double* rhs, double* x);
  double refine_columns(double* x, int nrhs);
  void refine_full(double* x, int nrhs);
  void raise_pivoting(Control& ctrl) const;
  static void equilibrate(Control& ctrl);
  bool may_equilibrate() const;
  bool refine_active_ = false;
  bool refine_raised_ = false;         // factor() raises the pivoting
  bool refine_raise_tried_ = false;    // never again in this history
  bool refine_watching_ = false;       // Auto, not decided yet
  double refine_first_u_ = -1.0;       // Control::pivot_u of the history's first factor
  bool cascade_retried_ = false;       // a cascade stop was factored again, equilibrated
  bool cascade_equilibrate_ = false;   // and that helped: factor() equilibrates from now on
  bool watch_solved_ = false;          // the last factor was solved with
  bool watch_followed_ = false;        // and one solve was a refinement
  int watch_run_ = 0;                  // solved factors in a row: > 0 with, < 0 without one
  double watch_b_ = 0.0, watch_x_ = 0.0;  // norms of the last solve with it
  bool caller_refines_ = false;        // watched and seen to refine its solves
  bool amplifying_scale();             // the last factor carries a matching scale with scale_amplifies()
  bool factor_solved_ = false;         // the caller solved with the last factor
  std::vector<double> refine_x_, refine_r_, refine_kept_;
  ScalarLdlt scalar_;                  // analysed on ak_->cleaned's pattern
  bool scalar_analysed_ = false;       // scalar_ holds this pattern's analysis
  bool scalar_unusable_ = false;       // its analysis failed or is too large: off for every history
  bool scalar_off_ = false;            // given up for this pattern
  bool scalar_active_ = false;         // the last factor() kept a scalar factor
  bool scalar_unconfirmed_ = false;    // wrong count: judge by the multifrontal inertia
  int scalar_agreed_ = 0;              // checks that agreed, since the last one that did not
  int scalar_wrong_in_row_ = 0;        // wrong counts since the last right one
  int scalar_failures_ = 0;
  int scalar_constraints_ = 0;
  std::vector<double> scalar_diag_;    // +-shift per row
  std::vector<double> scalar_values_;  // the values in ak_->cleaned's order
  std::vector<double> scalar_x_, scalar_r_, scalar_work_;

  bool regularized() const { return ipm_.static_mode == StaticMode::Regularized; }

  // Feature 3b state (StaticMode::Regularized). mat_ is the input pattern
  // with every missing diagonal entry added (value 0) at the head of its
  // column; entry_map_[k] is input entry k's slot in it (empty: none added,
  // the identity). reg_sign_: per row, +1 primal / -1 constraint, set at the
  // first factorization after analyse() (empty before).
  std::vector<Int> entry_map_;
  std::size_t input_nnz_ = 0;
  std::vector<int8_t> reg_sign_;
  std::vector<double> refine_rhs_;  // the right-hand sides of the solve being refined
  // The unregularized matrix refinement checks against: mat_'s canonical
  // pattern, built once per analyse(); values set on every factor().
  RefineMatrix refine_mat_;

  // Feature 2 state.
  std::unique_ptr<AnalysisKeep> prev_ak_;  // the analysis before an adoption (probation)
  Info prev_info_;                         // info_ when prev_ak_ was the current analysis
  std::vector<Int> order_perm_;            // realized order armed for the next factor()
  std::vector<Int> order_pairs_;
  bool reanalyse_armed_ = false;
  int trigger_delays_ = 0;        // delays of the accepted factor that armed it
  double trigger_flops_ = 0.0;    // its actual flops
  int last_attempt_ = -1;         // stats_.factorizations index of the last attempt
  bool probation_ = false;        // adopted analysis not yet judged
  int probation_delays_ = 0;      // the delays it must not exceed
  bool revert_pending_ = false;   // switch back to prev_ak_ at the next factor()
  bool reanalyse_stopped_ = false;  // reverted once: never again for this pattern

  Solver solver_;
  Control ctrl_;         // current Control: next factor, and every solve's options
  Control factor_ctrl_;  // the last factor()'s Control; user_scale -> factor_scale_
  std::vector<double> factor_scale_;  // copy of the last factor()'s user scale
  bool factor_scale_amplifies_ = false;  // and set_user_scale's `amplifies`
  bool computed_scale_amplifies_ = false;  // scale_amplifies() of the matching scale of ...
  std::uint64_t computed_scale_generation_ = ~std::uint64_t{0};  // ... this factor_generation_
  IpmControl ipm_;
  CscLower mat_;  // pattern + the values being factored
  std::unique_ptr<AnalysisKeep> ak_;
  FactorKeep fk_;
  NumericWorkspace nws_;
  /// The pool the last factorization ran on; null when it ran on one thread
  /// or the pool is gone.
  std::shared_ptr<SolvePool> factor_pool() const {
    const NumericWorkspace& ws = fk_.slack && nws_.slack_ws ? *nws_.slack_ws : nws_;
    return info_.threads_used > 1 && ws.pool && ws.pool->size() == info_.threads_used ? ws.pool : nullptr;
  }
  SolveWorkspace sws_;
  Info info_;
  Info solve_info_;
  IpmStats stats_;
  std::optional<int> expected_neg_;
  std::uint64_t factor_generation_ = 0;
  // factor_generation_ whose values refine_mat_ holds for a static-path
  // factor's refinement (the fast mode; the regularized mode sets them in
  // factor()).
  std::uint64_t refine_values_generation_ = ~std::uint64_t{0};
  bool user_scale_once_ = false;
  bool user_scale_amplifies_ = false;    // set_user_scale's `amplifies`, for the next factor
  bool solvable_ = false;        // last factor Ok or Singular
  bool pivots_replaced_ = false; // set_factor_pivots() since the last factor()
  bool aborted_ = false;         // last factor WrongInertia: complete it before solving
  bool pending_accept_ = false;  // last factor usable and not yet solved with
  bool last_spd_ok_ = false;     // last factor a successful SPD one
};

} // namespace smf
