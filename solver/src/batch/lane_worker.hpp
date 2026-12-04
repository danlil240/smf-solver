#pragma once
#include "batch/condensed_kkt.hpp"
#include "batch/model.hpp"
#include "smf/batch/batch_solver.hpp"

#include <atomic>
#include <cstddef>
#include <memory>
#include <span>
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

    /// The next problem nobody has started, -1 when there is none.
    int take() {
        const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
        return i < order.size() ? order[i] : -1;
    }
    bool empty() const { return next.load(std::memory_order_relaxed) >= order.size(); }
};

/// One thread's solver. `stats` is that of the last run; `lanes_busy` counts lane rounds there.
class LaneWorker {
public:
    virtual ~LaneWorker() = default;
    /// Solve problems until there are none left.
    virtual void run(Work &work) = 0;
    Stats stats;
};

/// For the number of lanes in the model. Both references must outlive the worker.
std::unique_ptr<LaneWorker> make_lane_worker(const Model &model, const CondensedKkt &kkt, const Options &options);

template <int W>
std::unique_ptr<LaneWorker> make_lane_worker_of(const Model &model, const CondensedKkt &kkt, const Options &options);

} // namespace smf::batch
