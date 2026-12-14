#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>
#include <type_traits>

namespace smf {

using Int     = int32_t;
using LongInt = int64_t;

inline constexpr LongInt kMaxFactorStorageEntries = (LongInt{1} << 29); // ~4 GiB of doubles

/// std::bit_cast, which libstdc++ has only since GCC 11.
template <class To, class From>
inline To bit_cast(const From &from) noexcept {
    static_assert(sizeof(To) == sizeof(From));
    static_assert(std::is_trivially_copyable_v<To> && std::is_trivially_copyable_v<From>);
    To to;
    std::memcpy(&to, &from, sizeof(To));
    return to;
}

/// std::isfinite without the out-of-line classification call MSVC emits:
/// finite iff the exponent bits are not all ones.
inline bool is_finite_fast(double v) noexcept {
    const auto bits = smf::bit_cast<std::uint64_t>(v);
    return (bits & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

inline bool checked_add_i64(LongInt a, LongInt b, LongInt &out) noexcept {
    if (a < 0 || b < 0) return false;
    if (a > std::numeric_limits<LongInt>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_i64(LongInt a, LongInt b, LongInt &out) noexcept {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<LongInt>::max() / b) return false;
    out = a * b;
    return true;
}

inline bool checked_storage_elements(LongInt rows, LongInt cols, LongInt &out,
                                     LongInt max_entries = kMaxFactorStorageEntries) noexcept {
    if (!checked_mul_i64(rows, cols, out)) return false;
    return out <= max_entries;
}

enum class MatrixType {
    RealSymmetricPositiveDefinite = 3,
    RealSymmetricIndefinite       = 4
};

enum class OrderingMethod {
    AutoSerial   = 0,
    AutoParallel = 1,
    AMD          = 2,
    METIS        = 3,
    UserSupplied = 4,
    Matching     = 5    // matching-based compressed AMD (indefinite, needs values)
};

// When an auto ordering of an indefinite matrix switches to the matching
// ordering (OrderingMethod::Matching).
//   Predicted      - in analyse(), when the matching ordering's predicted
//                    flops are within a constant factor of AMD's.
//   RealizedDelays - analyse() keeps AMD; a factor() that delays more than
//                    5% of n pivots re-analyses once with the matching
//                    ordering, and later factor() calls with that analysis
//                    use it (IPOPT's MA97 od_hd_reuse rule).
// Relaxed-amalgamation merge rule (analyse).
//   Smf             - nemin plus the bounded-zeros rule (16 free zeros or
//                     <= 30% zeros).
//   SmfPlusCholmod  - the SMF rule, or CHOLMOD's defaults (which ignore
//                     nemin): merged pivots <= 4, no new zeros, <= 16 with
//                     zero share < 0.8, <= 48 with < 0.1, or any size with
//                     < 0.05. Collapses chains of thin top fronts.
//   CostModel       - the SMF rule, or a merge whose saved contribution-
//                     block traffic (copy out, zeroing, extend-add of a
//                     block of at least 128 rows) outweighs the padding
//                     flops it adds (independent of nemin; nemin 1 still
//                     means no amalgamation). Merges the narrow fronts
//                     with large blocks of hard KKT trees. Not across a
//                     front that receives a certain delay (a single-column
//                     leaf with a zero diagonal in the analysed values).
enum class Amalgamation {
    Smf            = 0,
    SmfPlusCholmod = 1,
    CostModel      = 2
};

enum class MatchingTrigger {
    Predicted      = 0,
    RealizedDelays = 1
};

// How analyse() decided the auto matching trial (Info::matching_trial; see
// Control::matching_search_budget).
//   None            - no trial (not an auto ordering of a KKT-like matrix),
//                     or the trial failed: structurally singular matrix, or
//                     the matching ordering could not be built.
//   Exact           - the exact matching decided; its searches stayed
//                     within the budget.
//   RejectedInitial - the searches exceeded the budget, and the matching
//                     ordering of the matching's initial phase was clearly
//                     too dear (past a guard band above the 1.5 flops rule):
//                     AMD/METIS kept, no exact matching.
//   ResumedExact    - the searches exceeded the budget, the initial phase's
//                     matching ordering was not clearly too dear (or the
//                     base ordering's factor was dear enough not to ask),
//                     so the searches resumed and the exact matching
//                     decided.
//   Diagonal        - the matching's initial phase matched every sparse
//                     column to its own diagonal, the dense ones aside: the
//                     searches left are one per dense column, so the exact
//                     matching pairs at most that many columns and its
//                     ordering is the base ordering up to them. The trial
//                     was skipped; the base ordering is kept with the
//                     partial matching's scaling (dense columns unmatched,
//                     scaled by their duals; AnalysisKeep::
//                     matching_scale_partial), under which a delay cascade
//                     still triggers the scale-on-delay rescue.
enum class MatchingTrial {
    None            = 0,
    Exact           = 1,
    RejectedInitial = 2,
    ResumedExact    = 3,
    Diagonal        = 4
};

// The engine of SymmetricMatcher's sparse part (phase 1).
//   ShortestPath - one shortest augmenting path search per free column
//                  (MC64 job 5).
//   Hybrid       - ShortestPath searches until their work passes
//                  AuctionOptions::switch_passes, then an epsilon-scaling
//                  auction (warm from the searches' exact duals) on the free
//                  columns left, an exact repair (the duals made feasible,
//                  the matched edges left loose unmatched), the remaining
//                  searches and canonical duals. Same optimum; the matching
//                  may differ on ties. Bitwise ShortestPath when phase 1 ends
//                  before the switch.
// (Value 1 was a pure auction engine, removed; nothing persists the value.)
enum class MatchingAlgorithm { ShortestPath = 0, Hybrid = 2 };

// Dense kernel for the fully summed columns of an indefinite front.
//   Tpp  - threshold partial pivoting (ldlt_factor_front), blocked BLAS-3,
//          on every front.
//   Aptp - a posteriori threshold pivoting (ldlt_aptp_front, SSIDS-style)
//          on every front, whatever its size (aptp_min_elig is ignored),
//          with ldlt_factor_front as a fallback on the columns APTP fails;
//          what still fails is delayed to the parent as with Tpp.
//   Auto - aptp_min_elig = 0 (the default): never APTP, i.e. Tpp. Serially
//          APTP measured slower on the tuning split and did not reduce
//          delays overall (it is meant to pay off with parallel tiles).
//          aptp_min_elig > 0: Aptp on fronts with at least that many fully
//          summed columns, Tpp below.
// Fronts that static-pivot (static_pivot_tol, a fallback front, the
// in-order quasidefinite mode) or are SPD always use Tpp: APTP has no
// static-pivot mode. Only the lean engine honours front_kernel: the legacy
// task-parallel engine (Control::tree_parallel) always uses its own TPP
// front kernel.
// Iterative refinement method (Control::refine_method, refine()).
//  Classical: x += M^-1 (b - A x) with the factor M, at most
//             Control::refinement_max_iters steps.
//  Fgmres:    right-preconditioned FGMRES(Control::fgmres_restart) with M as
//             the preconditioner, at most Control::refine_max_steps iterations.
//  Auto:      Classical, escalating to Fgmres on stagnation or on a
//             statically pivoted factor that classical refinement has not
//             brought to the gate within 3 steps (see refinement.hpp).
enum class RefineMethod {
    Classical = 0,
    Fgmres    = 1,
    Auto      = 2
};

// Indefinite pivoting policy (Control::pivoting; see there for the full
// contract).
//  Threshold: the default and the accurate mode. Threshold 1x1 / 2x2
//             pivoting (pivot_u) with delayed pivots and the scale-on-delay
//             rescue.
//  Static:    the opt-in fast mode, PARDISO-like static pivoting. Every front
//             on the static path: no delays; the best available pivot, |d|
//             below 1e-8 * max|A| raised. Accuracy is not guaranteed on hard
//             indefinite systems, and when a pivot is perturbed the reported
//             inertia is that of the perturbed matrix (raised pivots by
//             their perturbed sign, exact zeros as +).
enum class Pivoting {
    Threshold = 0,
    Static    = 1
};

// "threshold" / "static" (exact, lower case) to a Pivoting; false (and `out`
// untouched) for anything else, null included. The library reads no
// environment: the IPOPT plugin (SMF_PIVOTING) and the benchmark harness
// parse with this.
inline bool parse_pivoting(const char *s, Pivoting &out) noexcept {
    if (s == nullptr) return false;
    const std::string_view v(s);
    if (v == "threshold") { out = Pivoting::Threshold; return true; }
    if (v == "static") { out = Pivoting::Static; return true; }
    return false;
}

enum class FrontKernel {
    Tpp  = 0,
    Aptp = 1,
    Auto = 2
};

// Front kernel of SPD fronts (Control::posdef_front_kernel), lean engine.
//  Ldlt:   ldlt_factor_front with prm.posdef (in-order LDL^T, panel width
//          Control::indef_panel_size, rank-nb updates), D folded into L
//          afterwards (L = L_unit sqrt(D)).
//  Lapack: dpotrf on the fully summed block, dtrsm for the rows below it and
//          dsyrk for the contribution block (posdef_factor_front_lapack), on
//          the fronts that would take ldlt_factor_front's blocked path
//          (f >= Control::posdef_lapack_min_front, default 64); smaller fronts keep
//          Ldlt. The same factor (L L^T), up to rounding. Deterministic mode
//          (determinism.hpp) always uses Ldlt.
enum class PosdefFrontKernel {
    Ldlt   = 0,
    Lapack = 1
};

enum class ScalingMethod {
    None         = 0,
    Equilibration = 1,
    Matching     = 2,
    UserSupplied = 3,
    Auto         = 4    // matching scaling from the analysis when it computed one (else none)
};

enum class FactorStatus {
    Success             = 0,
    NotPositiveDefinite = 1,
    Singular            = 2,
    MaxPivotDelays      = 3,
    // More negative pivots than Control::max_negative_pivots: the
    // factorization stopped early and the factor is unusable.
    InertiaExceeded     = 4
};

// Control::slack_elimination: IPOPT's inequality slack/multiplier pairs
// eliminated as 2x2 blocks before the multifrontal factorization
// (slack_elimination.hpp). Off: never; Auto: when the pairs are at least
// Control::slack_min_share of the rows; On: whenever there are pairs.
enum class SlackElimination {
    Off  = 0,
    Auto = 1,
    On   = 2
};

enum class SolveJob {
    Full     = 0,   // AX = B
    Forward  = 1,   // PLX = SB
    DiagOnly = 2,   // DX = B (indef)
    Backward = 3,   // (PL)^T S^{-1} X = B
    DiagBack = 4    // D(PL)^T S^{-1} X = B (indef)
};

} // namespace smf
