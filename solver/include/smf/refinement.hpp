#pragma once

#include "smf/analysis.hpp"
#include "smf/control.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/error.hpp"
#include "smf/factor_posdef.hpp"
#include "smf/workspace.hpp"

#include <limits>
#include <span>
#include <vector>

namespace smf {

struct RefinementResult {
    ErrorCode status = ErrorCode::Success;
    int iterations = 0;
    double eta_inf = 0.0;
    double omega = 0.0;
    /// Classical unless FGMRES ran (RefineMethod::Fgmres, or Auto escalated).
    RefineMethod method_used = RefineMethod::Classical;
    /// omega of x as passed in (before any step); infinity when not computed.
    double omega_start = std::numeric_limits<double>::infinity();
};

/// Whether a solve with fkeep should be refined: its factor perturbed pivots
/// (static_pivots > 0), or came from the static path (FactorKeep::
/// static_path) and forced a pivot there (pivot_growth > 0), so that its
/// growth is not bounded by threshold pivoting. A static-path factor that
/// forced no pivot took only pivots that pass pivot_u: a threshold
/// factorization, with nothing for refinement to do. refine() stops a
/// static-path factor's refinement at Control::refine_omega_target.
inline bool refinement_advised(const FactorKeep &fkeep) noexcept {
    return fkeep.static_pivots > 0 || (fkeep.static_path && fkeep.pivot_growth > 0.0);
}

/// Refine x (n x nrhs, column-major) towards A x = b, A the original
/// (unscaled) matrix and fkeep its factor (possibly of a perturbed matrix:
/// static pivots, regularization). Success when both backward errors meet
/// the accuracy gate on every column: normwise eta = ||b - A x||inf /
/// (||A||inf ||x||inf + ||b||inf) <= 1e-10 and componentwise omega =
/// max_i |b - A x|_i / (|A||x| + |b|)_i <= 1e-8 (residuals in extended
/// precision). Otherwise MaxIterations (IllegalValue on bad input); x is
/// always left at the best iterate found. Control::refinement_max_iters = 0
/// disables refinement for every method (MaxIterations if x misses the gate).
///
/// Control::refine_method:
///  - Classical: x += M^-1 r, at most refinement_max_iters steps; stops after
///    two steps that contract max(eta / 1e-10, omega / 1e-8) by less than
///    0.85, or one that does not reduce it. Bit-identical to the refinement
///    before FGMRES existed.
///  - Fgmres: right-preconditioned FGMRES(fgmres_restart) in FP64 with the
///    factor as preconditioner (one solve per iteration), modified
///    Gram-Schmidt, restarted from the best iterate with its extended-
///    precision residual; at most refine_max_steps iterations. Every
///    iteration forms the iterate and stops once both measures meet the gate.
///    An iterate more than 1e8 times larger (inf-norm) than max(||x||,
///    ||b|| / ||A||) at the start is rejected (singular, inconsistent systems).
///  - Auto (default): Classical with at most min(refinement_max_iters,
///    refine_max_steps) steps, escalating to FGMRES when a step contracts the
///    measure by less than 0.5 (or does not improve it), or when the factor
///    has static pivots (FactorKeep::static_pivots > 0) and the gate is still
///    not met after min(3, that cap) steps. Until it escalates it takes the
///    Classical steps exactly, so a run whose steps each contract by at
///    least 0.5 (within 3 steps with static pivots) is the Classical run.
/// Budget (Fgmres, Auto): classical steps and FGMRES iterations together never
/// exceed refine_max_steps; FGMRES gets what classical refinement left, and
/// when a full restart cycle does not fit it simply runs up to the remaining
/// budget. With nrhs > 1 each column that misses the gate runs its own FGMRES
/// on that budget; iterations reports the classical steps plus the most
/// FGMRES iterations any column used.
/// RefinementResult::method_used is Fgmres when FGMRES ran, else Classical.
RefinementResult refine(const CscLower &original,
                        const FactorKeep &fkeep,
                        const Control &ctrl,
                        std::span<const double> b,
                        std::span<double> x,
                        int nrhs,
                        SolveWorkspace &ws);

/// One entry (row >= col) of a canonical symmetric matrix: sorted by
/// (col, row), duplicates summed.
struct RefineEntry {
    Int row = 0;
    Int col = 0;
    long double val = 0.0L;
};

/// The matrix refine() checks residuals against, prepared once per pattern
/// so that repeated refinements neither copy nor sort it.
struct RefineMatrix {
    Int n = 0;
    std::vector<RefineEntry> entries;  ///< canonical entries
    std::vector<Int> slot;             ///< input entry k -> its canonical entry
    long double norm_inf = 0.0L;       ///< ||A||_inf of the current values
    bool finite = false;               ///< current values set and all finite
};

/// Build the canonical pattern of A (lower CSC; its values are ignored).
ErrorCode prepare_refine_matrix(const CscLower &A, RefineMatrix &m);
/// Set the values, in A's entry order (duplicates summed in input order),
/// and ||A||_inf. O(nnz), no sorting.
void set_refine_values(std::span<const double> values, RefineMatrix &m);
/// refine() against a prepared matrix: the same iteration as the CscLower
/// overload (which builds its canonical entries on every call).
RefinementResult refine(const RefineMatrix &original,
                        const FactorKeep &fkeep,
                        const Control &ctrl,
                        std::span<const double> b,
                        std::span<double> x,
                        int nrhs,
                        SolveWorkspace &ws);

/// `values` (the entry order of the matrix given to analyse()) in the order of
/// ak.cleaned's pattern, duplicates summed. False when the sizes do not fit.
bool cleaned_values(const AnalysisKeep &ak, std::span<const double> values, std::vector<double> &out);

/// Both backward errors of one computed solution (definitions: refine()).
struct BackwardError {
    double eta_inf = 0.0;  ///< normwise; an upper bound when ||A||inf overflows
    double omega = 0.0;    ///< componentwise
    /// omega with the safeguard of Arioli, Demmel and Duff (1989) for rows
    /// whose denominator is roundoff itself: where (|A||x| + |b|)_i <=
    /// 1000 n eps (||A_i||_1 ||x||inf + |b_i|), the denominator is (|A||x|)_i
    /// + ||A_i||_1 ||x||inf. Computed when omega misses 1e-8, else omega.
    double omega_safeguarded = 0.0;
};

/// The backward errors of x (one right-hand side) in FP64, from one pass over
/// the matrix as stored: the pattern of A (A.values is not read), `values` in
/// its entry order, every position at most once (duplicates would be taken as
/// separate entries of |A|: pass AnalysisKeep::cleaned and cleaned_values()
/// for such input). FP64 moves omega by at most about 1e-16 times the entries of a row, far below
/// the 1e-8 it is compared with. Infinite when x, b or a product is not
/// finite, or when A is not a valid lower-triangular pattern. Leaves b - A x in ws.check_rd (residual, denominator pairs).
BackwardError backward_error(const CscLower &A,
                             std::span<const double> values,
                             std::span<const double> b,
                             std::span<const double> x,
                             SolveWorkspace &ws);

/// The accuracy check of a full solve (Control::check_solution): x (n x nrhs)
/// solves A x = b with fkeep, b the right-hand sides from before the solve
/// (which overwrites them: keep a copy); A and `values` as for
/// backward_error(), IllegalValue when A has a row outside the lower
/// triangle. Every column is checked on its own
/// against refine()'s accuracy gate, and one that meets it is left as it is,
/// bit for bit, at the cost of one pass over the matrix. A column that misses
/// takes classical steps on the residual the check just computed, each checked
/// the same way, while they at least halve the error, then FGMRES on the same
/// one-pass residuals (Control::refine_method: Auto; Classical stops there,
/// and Fgmres starts with it). Several columns are checked in groups of up to
/// eight, on ctrl.num_threads threads, and the ones that miss take their
/// classical steps in one solve. FP64 residuals reach omega near 1e-15, enough
/// for the gate, so the matrix is never copied or sorted. The step budget is
/// refine()'s; Control::refinement_max_iters = 0 checks only.
///
/// omega compares each row's residual with that row's own terms. With a very
/// sparse right-hand side a row can hold nothing but roundoff, and its omega
/// is then near 1 however good x is: on kkt_nsct 28 of 40 unit vectors missed
/// 1e-8 for that reason alone. A column whose omega is still above 1e-2 after
/// its classical steps is therefore judged by BackwardError::
/// omega_safeguarded: it passes when that meets 1e-8, and FGMRES runs only
/// when it does not, and until it does. Every other column has to meet 1e-8
/// with the plain omega, and so does this one with Control::check_safeguard
/// = false. FGMRES also stops after two iterations that reduce its residual by less
/// than 1e-4 each (a singular system with an inconsistent right-hand side).
/// The most a column costs is refine_max_steps further solves, each with a
/// pass over the matrix.
///
/// The result holds the worst column's values; iterations is the most steps a
/// column took (0: every column passed, or nothing could be done), eta_inf an
/// upper bound when x passed, omega the plain one (above 1e-8 with status
/// Success when only the safeguarded one passes). x is left at the best iterate found.
RefinementResult check_and_refine(const CscLower &A,
                                  std::span<const double> values,
                                  const FactorKeep &fkeep,
                                  const Control &ctrl,
                                  std::span<const double> b,
                                  std::span<double> x,
                                  int nrhs,
                                  SolveWorkspace &ws);

/// The same on the pattern of an analysis, which needs no validation: `cleaned`
/// holds the values in the order of ak.cleaned (cleaned_values(); for input
/// with AnalysisKeep::input_clean the values as given).
RefinementResult check_and_refine(const AnalysisKeep &ak,
                                  std::span<const double> cleaned,
                                  const FactorKeep &fkeep,
                                  const Control &ctrl,
                                  std::span<const double> b,
                                  std::span<double> x,
                                  int nrhs,
                                  SolveWorkspace &ws);

} // namespace smf
