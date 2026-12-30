// Top-part scheduler (see top_scheduler.hpp).

#include "top_scheduler.hpp"

#include "smf/solve_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>

namespace smf {

namespace {
// Store only a change: the spinning workers keep their copy of the line.
template <class T> void set_hint(std::atomic<T> &a, T v) {
  if (a.load(std::memory_order_relaxed) != v) a.store(v, std::memory_order_release);
}
} // namespace

TopScheduler::Driver &TopScheduler::driver() {
  thread_local Driver d;
  return d;
}

TopScheduler::TopScheduler(std::vector<Int> parent, int threads, std::vector<double> priority)
    : parent_(std::move(parent)), pending_(parent_.size(), 0), share_(parent_.size()),
      offers_(static_cast<std::size_t>(std::max(1, threads))) {
  const std::size_t n = parent_.size();
  if (priority.size() == n) prio_ = std::move(priority);
  for (std::size_t i = 0; i < n; ++i)
    if (parent_[i] >= 0) ++pending_[static_cast<std::size_t>(parent_[i])];
  for (std::size_t i = 0; i < n; ++i)
    if (pending_[i] == 0) push_ready(static_cast<Int>(i));
  threads_ = std::max(1, threads);
  // All the room the run needs: its calls allocate nothing, so none of them
  // can fail while other threads depend on it. At most `threads` nodes run at
  // once, each with one offer.
  completed_.reserve(n);
  running_.reserve(static_cast<std::size_t>(threads_));
  free_ = threads_;
  remaining_ = static_cast<int>(n);
  publish();
}

namespace {
// Max-heap order on (priority, id).
struct ByPriority {
  const std::vector<double> *p;
  bool operator()(Int a, Int b) const {
    const double pa = (*p)[static_cast<std::size_t>(a)], pb = (*p)[static_cast<std::size_t>(b)];
    return pa < pb || (pa == pb && a < b);
  }
};
} // namespace

void TopScheduler::push_ready(Int v) {
  ready_.push_back(v);
  if (prio_.empty()) return;
  ready_prio_ += prio_[static_cast<std::size_t>(v)];
  std::push_heap(ready_.begin(), ready_.end(), ByPriority{&prio_});
}

Int TopScheduler::pop_ready() {
  if (!prio_.empty()) std::pop_heap(ready_.begin(), ready_.end(), ByPriority{&prio_});
  const Int v = ready_.back();
  ready_.pop_back();
  if (!prio_.empty()) {
    ready_prio_ -= prio_[static_cast<std::size_t>(v)];
    if (ready_.empty()) ready_prio_ = 0.0;  // no drift
  }
  return v;
}

int TopScheduler::start_share(double p) const {
  const int k = static_cast<int>(ready_.size());  // the others still listed
  const int cap = std::max(1, free_ - k);
  const double total = p + ready_prio_;
  int s = total > 0.0 ? static_cast<int>(std::floor(static_cast<double>(free_) * p / total))
                      : free_ / (k + 1);
  return std::clamp(s, 1, cap);
}

void TopScheduler::grant_free() {
  if (prio_.empty() || free_ <= 0 || !ready_.empty() || running_.empty()) return;
  Int best = running_.front();
  for (const Int v : running_)
    if (prio_[static_cast<std::size_t>(v)] > prio_[static_cast<std::size_t>(best)] ||
        (prio_[static_cast<std::size_t>(v)] == prio_[static_cast<std::size_t>(best)] && v > best))
      best = v;
  share_[static_cast<std::size_t>(best)].fetch_add(free_, std::memory_order_release);
  free_ = 0;
}

int TopScheduler::shares_in_use() {
  std::lock_guard<std::mutex> lk(mtx_);
  return threads_ - free_;
}

void TopScheduler::publish() {
  set_hint(hints_.can_start, !ready_.empty() && free_ > 0);
  set_hint(hints_.done, remaining_ == 0);
}

bool TopScheduler::runnable() const {
  return (!ready_.empty() && free_ > 0) || remaining_ == 0 || stopped_.load(std::memory_order_acquire);
}

// One sleeper per thing to take: a worker that takes something passes the
// wake-up on if more is left (acquire), so a burst of work wakes the
// sleepers one after another rather than all at once to fight for one node.
void TopScheduler::wake_one_if_runnable() {
  if (sleepers_.load(std::memory_order_relaxed) > 0 && !ready_.empty() && free_ > 0) cv_.notify_one();
}

bool TopScheduler::offers_open() const {
  for (const Offer &o : offers_)
    if (o.places.load(std::memory_order_seq_cst) > 0) return true;
  return false;
}

HelperJob *TopScheduler::join_offer(int tid) {
  // From the next thread's offer on, so that the helpers spread out.
  const std::size_t n = offers_.size();
  for (std::size_t i = 1; i <= n; ++i) {
    Offer &o = offers_[(static_cast<std::size_t>(tid) + i) % n];
    int p = o.places.load(std::memory_order_relaxed);
    while (p > 0) {
      if (!o.places.compare_exchange_weak(p, p - 1, std::memory_order_acq_rel, std::memory_order_relaxed)) continue;
      // The job stays until its front has seen every taker join (withdraw).
      HelperJob *const job = o.job;
      job->add_helper();
      o.joined.fetch_add(1, std::memory_order_release);
      return job;
    }
  }
  return nullptr;
}

TopScheduler::Task TopScheduler::acquire(int tid) {
  Task t;
  // Poll first: the next node or offer usually appears within microseconds,
  // well before a sleep / wake-up round trip would complete.
  auto since = std::chrono::steady_clock::now();
  const auto spin = pool_spin(threads_);
  for (unsigned i = 1;; ++i) {
    if (hints_.done.load(std::memory_order_acquire) || stopped_.load(std::memory_order_acquire)) return t;
    if (hints_.can_start.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lk(mtx_);
      if (stopped_.load(std::memory_order_acquire) || remaining_ == 0) return t;
      if (!ready_.empty() && free_ > 0) {
        t.node = pop_ready();
        if (prio_.empty()) {
          t.threads = std::max(1, free_ / static_cast<int>(ready_.size() + 1));
        } else {
          t.threads = start_share(prio_[static_cast<std::size_t>(t.node)]);
          running_.push_back(t.node);
        }
        share_[static_cast<std::size_t>(t.node)].store(t.threads, std::memory_order_release);
        free_ -= t.threads;
        grant_free();
        ++queue_pops_;
        publish();
        wake_one_if_runnable();
        return t;
      }
    }
    if ((t.job = join_offer(tid)) != nullptr) return t;
    solve_pool_relax();
    if ((i & 63u) != 0) continue;
    // The thread that runs the next front may be waiting for this core.
    std::this_thread::yield();
    if (std::chrono::steady_clock::now() - since <= spin) continue;
    std::unique_lock<std::mutex> lk(mtx_);
    // Counted before the last look at the offers, which a front opens before
    // it reads the count: one of the two sees the other. Every other producer
    // holds the lock when it checks sleepers_.
    sleepers_.fetch_add(1, std::memory_order_seq_cst);
    cv_.wait(lk, [&] { return runnable() || offers_open(); });
    sleepers_.fetch_sub(1, std::memory_order_relaxed);
    since = std::chrono::steady_clock::now();
  }
}

Int TopScheduler::finish(Int node, int tid, bool ok, int &threads) {
  // Visible to spinning and locking workers at once; no node is handed out
  // after this store (acquire and the continuation below check it under
  // the lock).
  if (!ok) stopped_.store(true, std::memory_order_release);
  std::lock_guard<std::mutex> lk(mtx_);
  if (prio_.empty()) {
    free_ += threads;
  } else {
    // Its current share: grants may have grown it since it started.
    free_ += share_[static_cast<std::size_t>(node)].load(std::memory_order_acquire);
    running_.erase(std::find(running_.begin(), running_.end(), node));
  }
  Int next = -1;
  if (!ok) {
    publish();
    cv_.notify_all();
    return next;
  }
  completed_.emplace_back(node, tid);
  --remaining_;
  if (remaining_ == 0) {
    publish();
    cv_.notify_all();
    return next;
  }
  // After another thread's stop: its notify_all has woken the sleepers.
  if (stopped_.load(std::memory_order_acquire)) return next;
  const Int p = parent_[static_cast<std::size_t>(node)];
  if (p >= 0 && --pending_[static_cast<std::size_t>(p)] == 0) {
    // Continuation: the parent's share is computed as if it were taken from
    // the list, among the nodes ready there.
    next = p;
    if (prio_.empty()) {
      threads = std::max(1, free_ / static_cast<int>(ready_.size() + 1));
    } else {
      threads = start_share(prio_[static_cast<std::size_t>(p)]);
      running_.push_back(p);
    }
    share_[static_cast<std::size_t>(p)].store(threads, std::memory_order_release);
    free_ -= threads;
  }
  grant_free();
  publish();
  // The threads this node released may let a sleeper take a listed node.
  wake_one_if_runnable();
  return next;
}

void TopScheduler::offer(TileRunner &job, int slots) {
  offer_helper(job, slots);
}

void TopScheduler::withdraw(TileRunner &job) {
  withdraw_helper(job);
}

TopScheduler::Offer *TopScheduler::own_offer() {
  const Driver &d = driver();
  if (d.sched != this || d.tid < 0 || static_cast<std::size_t>(d.tid) >= offers_.size()) return nullptr;
  return &offers_[static_cast<std::size_t>(d.tid)];
}

void TopScheduler::offer_helper(HelperJob &job, int slots) {
  Offer *const o = own_offer();
  if (slots <= 0 || o == nullptr) return;
  o->job = &job;
  o->offered = slots;
  o->joined.store(0, std::memory_order_relaxed);
  o->places.store(slots, std::memory_order_seq_cst);
  if (sleepers_.load(std::memory_order_seq_cst) == 0) return;
  std::lock_guard<std::mutex> lk(mtx_);
  if (slots > 1) cv_.notify_all();
  else cv_.notify_one();
}

void TopScheduler::withdraw_helper(HelperJob &) {
  Offer *const o = own_offer();
  if (o == nullptr || o->offered == 0) return;
  const int taken = std::exchange(o->offered, 0) - o->places.exchange(0, std::memory_order_acq_rel);
  for (unsigned i = 1; o->joined.load(std::memory_order_acquire) < taken; ++i) solve_pool_relax(i);
}

PassLanes::PassLanes(int lanes) : busy_(static_cast<std::size_t>(std::max(1, lanes)), 0) {}

void PassLanes::release(int lane) {
  if (lane < 0) return;
  std::lock_guard<std::mutex> lk(mtx_);
  busy_[static_cast<std::size_t>(lane)] = 0;
}

} // namespace smf
