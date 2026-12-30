#include "tree_solve.hpp"

#include "../solve_kernels.hpp"
#include "smf/solve_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <vector>

namespace smf {

#if SMF_SOLVE_KERNELS

namespace {

SMF_AVX2_BEGIN

// Where the fronts find a solve's vectors, all in elimination order but b.
struct Vectors {
  double *b;            // the right-hand side, then the solution
  double *x;            // the solution of each pass
  const int *perm;      // elimination order -> b
  const double *scale;  // as b; null: none
  double rhs(Int r) const {
    const int at = perm[r];
    return scale ? b[at] * scale[at] : b[at];
  }
};

// The forward pass' pivots: their right-hand side and the updates to it, whose
// entry is zero again afterwards.
struct ForwardIo {
  const Vectors &v;
  double *updates;
  double take(Int r) const {
    const double t = updates[r] + v.rhs(r);
    updates[r] = 0.0;
    return t;
  }
  void give(Int r, double t) const { v.x[r] = t; }
};

// The backward pass' pivots.
struct BackwardIo {
  const Vectors &v;
  double take(Int r) const { return v.x[r]; }
  void give(Int r, double t) const {
    v.x[r] = t;
    const int at = v.perm[r];
    v.b[at] = v.scale ? t * v.scale[at] : t;
  }
};

// The forward pass of the steps [begin, end) of the factor.
void forward_steps(const FactorKeep &fkeep, std::size_t begin, std::size_t end, const Vectors &v,
                   SolveWorkspace::ThreadScratch &s) {
  double *const updates = s.updates.data();
  for (std::size_t k = begin; k < end; ++k)
    if (const SolveStep &st = fkeep.solve_steps[k]; st.p > 0)
      solve_kernels::forward(fkeep.factor_values.data() + st.factor_offset, st.p, st.f,
                             fkeep.solve_row_indices.data() + st.row_offset, updates,
                             solve_kernels::scratch(s.ext, st.f), ForwardIo{v, updates});
}

// The backward pass of the same steps, from the last to the first.
void backward_steps(const FactorKeep &fkeep, std::size_t begin, std::size_t end, const Vectors &v,
                    SolveWorkspace::ThreadScratch &s) {
  for (std::size_t k = end; k-- > begin;)
    if (const SolveStep &st = fkeep.solve_steps[k]; st.p > 0)
      solve_kernels::backward(fkeep.factor_values.data() + st.factor_offset, st.p, st.f,
                              fkeep.solve_row_indices.data() + st.row_offset,
                              fkeep.dinv.data() + 3 * fkeep.dinv_offset[k], v.x,
                              solve_kernels::scratch(s.ext, st.f), BackwardIo{v});
}

SMF_AVX2_END

// The task graph of a solve on several threads. The constructor takes all
// memory: nothing on the threads can fail.
class TreeSolve {
public:
  TreeSolve(const FactorKeep &fkeep, const Vectors &v, int n, int threads, SolveWorkspace &ws, SolvePool &pool);
  void work(int tid);

private:
  Int parent(int task) const {
    return task < nsub_ ? fk_.solve_subtree_parent[static_cast<std::size_t>(task)]
                        : fk_.solve_top_parent[static_cast<std::size_t>(task - nsub_)];
  }
  bool claim(int subtree) {
    auto &c = claimed_[static_cast<std::size_t>(subtree)];
    if (c.load(std::memory_order_relaxed) || c.exchange(true, std::memory_order_relaxed)) return false;
    unclaimed_.fetch_sub(1, std::memory_order_relaxed);
    return true;
  }
  void collect_updates(const SolveStep &st, int tid);
  int up(int task, int tid);
  void down(int task, int tid);
  int take(int tid);

  const FactorKeep &fk_;
  const Vectors &v_;
  SolveWorkspace &ws_;
  SolvePool &pool_;
  const int threads_, nsub_, tasks_;  // task i: subtree i below nsub_, then top step i - nsub_
  const std::size_t top_begin_;
  std::vector<int> child_ptr_, child_;     // of each top step: top steps, then subtrees, these heaviest first
  std::vector<std::atomic<int>> pending_;  // of each top step: children whose forward pass is not done
  std::vector<int> leaf_tops_;
  std::vector<std::atomic<bool>> claimed_;    // of each subtree, by the forward pass
  std::atomic<int> unclaimed_;
  std::vector<int> owner_;                    // of each subtree: its thread in the forward pass
  std::vector<std::atomic<bool>> took_part_;  // of each thread
  std::atomic<int> next_leaf_{0};
  std::atomic<int> left_;     // tasks whose backward pass is not done
  std::atomic<int> waiting_{0};  // ready_.size(), for threads that poll
  std::mutex mtx_;
  std::vector<int> ready_;  // tasks whose backward pass can start; under mtx_
};

TreeSolve::TreeSolve(const FactorKeep &fkeep, const Vectors &v, int n, int threads, SolveWorkspace &ws,
                     SolvePool &pool)
    : fk_(fkeep), v_(v), ws_(ws), pool_(pool), threads_(threads), nsub_(static_cast<int>(fkeep.solve_subtrees.size())),
      tasks_(nsub_ + static_cast<int>(fkeep.solve_top_parent.size())),
      top_begin_(static_cast<std::size_t>(fkeep.solve_top_begin)), child_ptr_(fkeep.solve_top_parent.size() + 1, 0),
      child_(static_cast<std::size_t>(tasks_)), pending_(fkeep.solve_top_parent.size()),
      claimed_(static_cast<std::size_t>(nsub_)), unclaimed_(nsub_), owner_(static_cast<std::size_t>(nsub_), -1),
      took_part_(static_cast<std::size_t>(threads)), left_(tasks_) {
  for (int i = 0; i < tasks_; ++i)
    if (const Int p = parent(i); p >= 0) ++child_ptr_[static_cast<std::size_t>(p) + 1];
  for (std::size_t i = 0; i < pending_.size(); ++i) {
    const int children = child_ptr_[i + 1];
    pending_[i].store(children, std::memory_order_relaxed);
    if (children == 0) leaf_tops_.push_back(nsub_ + static_cast<int>(i));
    child_ptr_[i + 1] += child_ptr_[i];
  }
  std::vector<int> at(child_ptr_.begin(), child_ptr_.end() - 1);
  const auto place = [&](int i) {
    if (const Int p = parent(i); p >= 0) child_[static_cast<std::size_t>(at[static_cast<std::size_t>(p)]++)] = i;
  };
  for (int i = nsub_; i < tasks_; ++i) place(i);
  for (int i = 0; i < nsub_; ++i) place(i);
  ready_.reserve(static_cast<std::size_t>(tasks_));
  if (ws.threads.size() < static_cast<std::size_t>(threads)) ws.threads.resize(static_cast<std::size_t>(threads));
  for (int t = 0; t < threads; ++t) {
    auto &s = ws.threads[static_cast<std::size_t>(t)];
    s.updates.zeros(static_cast<std::size_t>(n));
    solve_kernels::scratch(s.ext, fkeep.solve_max_front);
  }
}

// The other threads' updates to a top front's pivots, onto this thread's. All
// of them are in: every front that updates these rows is below this one.
void TreeSolve::collect_updates(const SolveStep &st, int tid) {
  const Int *const rows = fk_.solve_row_indices.data() + st.row_offset;
  double *const own = ws_.threads[static_cast<std::size_t>(tid)].updates.data();
  for (int t = 0; t < threads_; ++t) {
    if (t == tid || !took_part_[static_cast<std::size_t>(t)].load(std::memory_order_relaxed)) continue;
    double *const other = ws_.threads[static_cast<std::size_t>(t)].updates.data();
    for (int j = 0; j < st.p; ++j)
      if (const double u = other[rows[j]]; u != 0.0) {
        own[rows[j]] += u;
        other[rows[j]] = 0.0;
      }
  }
}

// The forward pass of a task, and of its ancestors as far as it was their last
// child. Returns the root it reached, or -1.
int TreeSolve::up(int task, int tid) {
  auto &s = ws_.threads[static_cast<std::size_t>(tid)];
  for (;;) {
    if (task < nsub_) {
      const auto [begin, end] = fk_.solve_subtrees[static_cast<std::size_t>(task)];
      forward_steps(fk_, static_cast<std::size_t>(begin), static_cast<std::size_t>(end), v_, s);
      owner_[static_cast<std::size_t>(task)] = tid;
    } else {
      const std::size_t k = top_begin_ + static_cast<std::size_t>(task - nsub_);
      collect_updates(fk_.solve_steps[k], tid);
      forward_steps(fk_, k, k + 1, v_, s);
    }
    const Int p = parent(task);
    if (p < 0) return task;
    if (pending_[static_cast<std::size_t>(p)].fetch_sub(1, std::memory_order_acq_rel) != 1) return -1;
    task = nsub_ + static_cast<int>(p);
  }
}

// The backward pass of a task (-1: none), then of its first child that is a top
// step; the other children are for whoever has nothing to do.
void TreeSolve::down(int task, int tid) {
  auto &s = ws_.threads[static_cast<std::size_t>(tid)];
  while (task >= 0) {
    int then = -1;
    if (task < nsub_) {
      const auto [begin, end] = fk_.solve_subtrees[static_cast<std::size_t>(task)];
      backward_steps(fk_, static_cast<std::size_t>(begin), static_cast<std::size_t>(end), v_, s);
    } else {
      const auto i = static_cast<std::size_t>(task - nsub_);
      backward_steps(fk_, top_begin_ + i, top_begin_ + i + 1, v_, s);
      int c = child_ptr_[i];
      const int end = child_ptr_[i + 1];
      if (c < end && child_[static_cast<std::size_t>(c)] >= nsub_) then = child_[static_cast<std::size_t>(c++)];
      if (c < end) {
        std::lock_guard<std::mutex> lk(mtx_);
        ready_.insert(ready_.end(), child_.begin() + c, child_.begin() + end);
        waiting_.fetch_add(end - c, std::memory_order_release);
      }
      if (c < end) pool_.call_workers();
    }
    left_.fetch_sub(1, std::memory_order_acq_rel);
    task = then;
  }
}

// A ready task, or -1. Top steps first, since they release others; then a
// subtree whose factor this thread's cache may still hold; then the heaviest.
int TreeSolve::take(int tid) {
  std::lock_guard<std::mutex> lk(mtx_);
  std::size_t best = ready_.size();
  int rank = tasks_;
  for (std::size_t i = 0; i < ready_.size(); ++i) {
    const int t = ready_[i];
    const int r = t >= nsub_ ? -2 : owner_[static_cast<std::size_t>(t)] == tid ? -1 : t;
    if (r < rank) rank = r, best = i;
  }
  if (best == ready_.size()) return -1;
  const int task = ready_[best];
  ready_[best] = ready_.back();
  ready_.pop_back();
  waiting_.fetch_sub(1, std::memory_order_relaxed);
  return task;
}

// A worker leaves when nothing is ready (SolvePool::run_open calls it again
// when something is); the caller stays until all is done.
void TreeSolve::work(int tid) {
  took_part_[static_cast<std::size_t>(tid)].store(true, std::memory_order_relaxed);
  if (unclaimed_.load(std::memory_order_relaxed) > 0) {
    // First the subtrees this thread factored, when the pool is the
    // factorization's.
    for (int i = 0; i < nsub_; ++i)
      if (fk_.solve_subtree_thread[static_cast<std::size_t>(i)] == tid && claim(i)) down(up(i, tid), tid);
    for (int i = 0; i < nsub_; ++i)
      if (claim(i)) down(up(i, tid), tid);
  }
  const int leaves = static_cast<int>(leaf_tops_.size());
  while (next_leaf_.load(std::memory_order_relaxed) < leaves)
    if (const int i = next_leaf_.fetch_add(1, std::memory_order_relaxed); i < leaves)
      down(up(leaf_tops_[static_cast<std::size_t>(i)], tid), tid);
  for (unsigned look = 1;; ++look) {
    if (waiting_.load(std::memory_order_acquire) > 0)
      down(take(tid), tid);
    else if (tid != 0 || left_.load(std::memory_order_acquire) == 0)
      return;
    else
      solve_pool_idle(look);
  }
}

} // namespace

bool tree_solve_supported(const FactorKeep &fkeep, int n) {
  const std::size_t nsub = fkeep.solve_subtrees.size();
  return front_kernels_supported(fkeep, n) && nsub >= 2 && fkeep.solve_subtree_parent.size() == nsub &&
         fkeep.solve_subtree_thread.size() == nsub && fkeep.solve_top_begin >= 0 &&
         fkeep.solve_top_parent.size() + static_cast<std::size_t>(fkeep.solve_top_begin) == fkeep.solve_steps.size();
}

void tree_solve(const FactorKeep &fkeep, double *b, int n, int threads, SolveWorkspace &ws) {
  const auto rows = static_cast<std::size_t>(n);
  if (ws.rhs_perm.size() < rows) ws.rhs_perm.resize(rows);
  SolvePool &pool = ws.factor_pool && ws.factor_pool->size() >= threads ? *ws.factor_pool : ws.ensure_pool(threads);
  const Vectors v{b, ws.rhs_perm.data(), fkeep.perm.data(), fkeep.scale.size() == rows ? fkeep.scale.data() : nullptr};
  TreeSolve solve(fkeep, v, n, threads, ws, pool);
  pool.run_open([&](int tid) { solve.work(tid); }, threads);
}

#else

bool tree_solve_supported(const FactorKeep &, int) { return false; }
void tree_solve(const FactorKeep &, double *, int, int, SolveWorkspace &) {}

#endif

} // namespace smf
