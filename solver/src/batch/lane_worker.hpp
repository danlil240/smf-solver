#pragma once
#include "batch/condensed_kkt.hpp"
#include "batch/model.hpp"
#include "smf/batch/batch_solver.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace smf::batch {

/// The problems of one call of BatchSolver::solve, shared by its workers.
struct Work {
    std::span<const Problem> problems;
    std::vector<int> order; ///< the valid ones
    std::vector<Result> *results = nullptr;
    int lanes_per_worker = 1; ///< lanes a worker fills with different problems
    std::atomic<std::size_t> next{0};
    std::atomic<long> solved{0}, solved_iterations{0};
    bool timed = false; ///< Options::max_seconds is finite
    std::chrono::steady_clock::time_point deadline;

    /// The next problem nobody has started, -1 when there is none.
    int take() {
        const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
        return i < order.size() ? order[i] : -1;
    }
    bool empty() const { return next.load(std::memory_order_relaxed) >= order.size(); }
    bool out_of_time() const { return timed && std::chrono::steady_clock::now() >= deadline; }
};

/// The result of a problem that Options::max_seconds left no time to begin (Status::TimeLimit).
Result not_begun(const Problem &problem);

/// One thread's solver. `stats` is that of the last run; `lanes_busy` counts lane rounds there.
class LaneWorker {
public:
    virtual ~LaneWorker() = default;
    /// Solve problems until there are none left.
    virtual void run(Work &work) = 0;
    Stats stats;
};

/// For options.lanes lanes, compiled for the instruction set of this machine (instruction_set.cpp). Both references
/// must outlive the worker.
std::unique_ptr<LaneWorker> make_lane_worker(const Model &model, const CondensedKkt &kkt, const Options &options);

/// For tests: solvers built from now on use instruction set `name` ("sse2", "avx2" or "avx512"), or again the one of
/// this machine for "". False, and no change, when the build or the machine does not have it.
bool use_instruction_set(std::string_view name);

} // namespace smf::batch
