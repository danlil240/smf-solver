#pragma once

#include "smf/analysis.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/error.hpp"
#include "smf/numeric_front.hpp"
#include "smf/types.hpp"
#include "smf/utils/memory.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace smf {

class SolvePool;

/// An array of zeros whose memory is only taken where it is written to.
class ZeroedArray {
public:
    /// `n` entries: zeros at the first call and after a change of n, then as
    /// the caller left them.
    double *zeros(std::size_t n);
    double *data() const { return data_.get(); }

private:
    struct Free {
        void operator()(double *p) const noexcept;
    };
    std::unique_ptr<double[], Free> data_;
    std::size_t n_ = 0;
};

struct SolveWorkspace {
    std::vector<double> tmp;
    std::vector<double> slack_r;  ///< slack-pair elimination: the reduced right-hand sides
    std::vector<double> slack_b;    ///< slack path: the right-hand sides, for the accuracy check
    std::vector<double> slack_res;  ///< its residuals / corrections
    std::vector<double> slack_den;  ///< its componentwise denominators
    std::vector<double> loc;
    std::vector<double> ext;
    std::vector<double> rhs_perm;
    std::vector<double> refine_r;
    std::vector<double> refine_dx;
    std::vector<double> refine_best_x;
    std::vector<double> check_rd;  ///< backward_error(): (residual, denominator) of every row
    // solve_full_interleaved: the right-hand sides, row-interleaved.
    std::vector<double> ilv;

    // Parallel solves: the worker pool (kept between solves) and each
    // thread's front scratch plus its buffer of updates to top-part rows.
    struct ThreadScratch {
        std::vector<double> loc;
        std::vector<double> ext;
        std::vector<double> top;
        ZeroedArray updates;  ///< tree_solve: all zero between solves
    };
    std::shared_ptr<SolvePool> pool;
    std::vector<ThreadScratch> threads;
    /// The factorization's threads, when its workspace is at hand
    /// (IpmSession): tree_solve runs on them, if they are enough, instead of
    /// on a pool of its own. They are still awake after a factorization, and
    /// their caches hold the parts of the factor they made.
    std::shared_ptr<SolvePool> factor_pool;
    /// Many right-hand sides split over threads: each thread solves its
    /// columns in a workspace of its own, on `pool`, or on `column_pool` when
    /// `pool` has another size.
    std::shared_ptr<SolvePool> column_pool;
    std::vector<SolveWorkspace> column_ws;

    void ensure_capacity(int n, int max_p, int max_q, int nrhs = 1);
    /// The pool with `nthreads` threads (re-created when the count changes).
    SolvePool &ensure_pool(int nthreads);
};

struct TreeParallelBuffers; // multifrontal_serial.cpp
struct SmallFrontMaps;      // small_front_maps.hpp

struct NumericWorkspace {
    /// Slack-pair elimination: the reduced matrix's workspace, and its values.
    /// Its pool is this one's while both factor on the same number of threads.
    std::shared_ptr<NumericWorkspace> slack_ws;
    std::vector<double> slack_values;
    std::vector<double> clean_values;
    /// The cleaned pattern of `scaling_analysis`, for the scalings that read
    /// the matrix; clean_values stands in for its values while they run.
    CscLower scaling_matrix;
    std::uint64_t scaling_analysis = 0;
    std::vector<double> perm_values;
    /// Control::zero_pivot_tol: the factorization reports the fronts with a
    /// pivot below this in SerialFactorStats::tiny_pivot_fronts; 0: off.
    double tiny_pivot_below = 0.0;
    /// Control::parallel_value_prep: whether the analysis' original-to-
    /// cleaned map hits every cleaned slot at most once (no duplicate input
    /// entries), so its scatter can run over ranges; checked once per analysis,
    /// and only when cleaning dropped or merged entries.
    std::uint64_t orig_clean_injective_analysis = 0;
    bool orig_clean_injective = false;
    std::vector<double> front_scratch;
    std::vector<Int> row_map_scratch;
    std::vector<FrontResult> node_results;
    std::vector<std::vector<double>> contrib_pool;
    std::size_t contrib_pool_bytes = 0;
    std::unique_ptr<AlignedArena> serial_arena;

    // Lean serial multifrontal engine state (sized on first use, reused by
    // every refactorization of the same analysis).
    std::vector<Int> row_pos;          ///< global row -> front-local index, -1 when unused
    std::vector<Int> front_rows;       ///< row ids of the current front
    std::vector<Int> child_map;        ///< child contribution row -> parent-local index
    std::vector<double> kernel_work;   ///< W panel scratch for the blocked kernel
    std::vector<int8_t> pivot_tags;    ///< per-front pivot tags from the kernel
    std::vector<double> cb_values;     ///< LIFO stack of packed lower contribution blocks
    std::vector<Int> cb_rows;          ///< LIFO stack of contribution row ids
    std::vector<LongInt> cb_value_off; ///< per-supernode offset into cb_values
    std::vector<LongInt> cb_row_off;   ///< per-supernode offset into cb_rows
    std::vector<Int> cb_size;          ///< per-supernode contribution order q
    std::vector<Int> cb_delayed;       ///< per-supernode delayed columns (leading rows of its block)
    std::vector<int> cb_owner;         ///< per-supernode pass whose stack holds its block (0 = serial)
    std::shared_ptr<TreeParallelBuffers> tree_par; ///< per-thread buffers of the tree-parallel factorization
    std::shared_ptr<SolvePool> pool;               ///< worker threads of the tree-parallel factorization
    /// Control::auto_threads: the last thread count the cost model chose
    /// (multifrontal_serial.cpp) with every input it depends on, so
    /// refactorizations of the same analysis skip the model. analysis 0:
    /// none yet (AnalysisKeep::serial is never 0).
    struct ThreadPlanCache {
        std::uint64_t analysis = 0;   ///< AnalysisKeep::serial
        int num_threads = 0;
        double per_thread = 0.0;      ///< Control::thread_cost_per_thread
        double per_top_front = 0.0;   ///< Control::thread_cost_per_top_front
        double per_split_front_thread = 0.0;  ///< Control::thread_cost_per_split_front_thread
        int split_cap = 0;            ///< Control::thread_split_scaling_cap
        bool tiles_on = false;        ///< top_tiles_on(): which fronts are split
        bool blas_parallel = false;   ///< plan_blas_parallel(): untiled fronts' BLAS threads
        int tile_min = 0;             ///< top_tile_min_front(): tiled fronts' minimum rows
        bool front_costs = false;     ///< Control::thread_plan_front_costs
        double per_front_entry = 0.0; ///< Control::thread_cost_per_front_entry (when front_costs)
        double per_front = 0.0;       ///< Control::thread_cost_per_front (when front_costs)
        double planned_total = 0.0;   ///< the plan's tree total (its view's work units)
        bool from_realized = false;   ///< planned from realized_rows / realized_pivots
        int threads = 1;              ///< the plan
    };
    ThreadPlanCache thread_plan;
    /// Control::thread_plan_front_costs: each front's rows (delayed rows
    /// included) and accepted pivots in the last factorization, and that
    /// factorization's tree total priced as the plan prices it. Valid only
    /// after a factorization of `realized_analysis` that succeeded.
    std::vector<Int> realized_rows;
    std::vector<Int> realized_pivots;
    double realized_total = 0.0;
    std::uint64_t realized_analysis = 0;
    bool realized_valid = false;
    /// What realized_total was priced from: a fingerprint of the fronts' sizes
    /// (tree-parallel; 0: none) and the two costs.
    std::uint64_t realized_print = 0;
    double realized_per_front_entry = 0.0;
    double realized_per_front = 0.0;

    /// What a factorization reads off the assembly tree alone before its first
    /// front: the storage check, the delay-free front work, and the sizes the
    /// engine reserves, with every input they depend on. Refactorizations of
    /// the same analysis skip these passes over the supernodes. analysis 0:
    /// none yet (AnalysisKeep::serial is never 0).
    struct SymbolicPlanCache {
        std::uint64_t checked_analysis = 0;  ///< passed the storage check; free_work is its
        LongInt checked_max_entries = 0;     ///< the check's limit (Control::max_factor_entries)
        double free_work = 0.0;              ///< delay_free_front_work
        std::uint64_t analysis = 0;          ///< the fields below
        int nb = 0;
        int blocked_min_front = 0;
        int aptp_nb = 0;                     ///< 0: no APTP fronts
        int aptp_ib = 0;
        int aptp_min_elig = 0;
        bool front_costs = false;
        double per_front_entry = 0.0;
        double per_front = 0.0;
        std::size_t max_front = 1;
        std::size_t max_work = 1;
        std::size_t factor_entries = 0;
        std::size_t factor_rows = 0;
        std::size_t stack_values = 0;        ///< peak of the contribution stack without delays
        std::size_t stack_rows = 0;
        double tree_work = 0.0;
        double tree_cost = 0.0;
    };
    SymbolicPlanCache symbolic_plan;

    /// Row positions of the small fronts (small_front_maps.hpp) of the analysis
    /// `small_maps_analysis`: built by its second factorization, so an
    /// analysis factored once does not pay for them. Null: not built (or the
    /// pattern does not allow them).
    std::shared_ptr<const SmallFrontMaps> small_maps;
    std::uint64_t small_maps_analysis = 0;
    bool small_maps_built = false;

    int warmup_calls = 0;
    int64_t front_heap_allocations_last_call = 0;
    int64_t capacity_growths_last_call = 0;
    std::size_t peak_pool_bytes = 0;

    void prepare_for_analysis(const AnalysisKeep &ak);
    /// The pool with `nthreads` threads (re-created when the count changes).
    SolvePool &ensure_pool(int nthreads);
    std::vector<double> acquire_contrib(std::size_t elems, bool &allocated_new);
    void release_contrib(std::vector<double> &&buf);
};

/// Values to factor, in the entry order of the matrix given to analyse()
/// (`original_layout`) or of its cleaned pattern.
struct FactorValues {
    const double *data = nullptr;
    std::size_t size = 0;
    bool original_layout = true;
};

/// The layout of `updated` (its pattern compared with the analysis'); false
/// when it matches neither.
bool resolve_factor_values(const AnalysisKeep &ak, const CscLower &updated,
                           FactorValues &out);

/// Scatter values into ws.perm_values (permuted pattern) and, when
/// `need_clean`, ws.clean_values. Rejects non-finite values and a size that
/// does not fit the layout; `max_abs` (optional) receives max |value|.
/// `perm_later` (with need_clean): the caller rebuilds ws.perm_values from
/// ws.clean_values (the scaled factorizations), so it is only sized here.
/// `threads` > 1 (Control::parallel_value_prep): the passes whose every entry
/// goes to one slot run over ranges on ws's pool (the finiteness and max pass,
/// the plain copy, a one-to-one store or scatter); the result is bit-for-bit
/// the serial one. Scatters that may sum duplicates stay serial.
ErrorCode map_values_to_permuted(const AnalysisKeep &ak, const FactorValues &values,
                                 NumericWorkspace &ws, bool need_clean = true,
                                 double *max_abs = nullptr, bool perm_later = false,
                                 int threads = 1);

/// Scatter `updated` values (original or cleaned pattern) into
/// ws.perm_values (permuted pattern) and, when `need_clean`, ws.clean_values.
/// Rejects non-finite values; `max_abs` (optional) receives max |value|.
ErrorCode map_updated_values_to_permuted(const AnalysisKeep &ak,
                                         const CscLower &updated,
                                         NumericWorkspace &ws,
                                         bool need_clean = true,
                                         double *max_abs = nullptr);

} // namespace smf
