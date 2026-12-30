#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#elif defined(_M_ARM64)
#include <intrin.h>
#endif

namespace smf {

/// One spin-wait step: a pause instruction, not a scheduler call.
inline void solve_pool_relax() {
#if defined(_M_X64) || defined(__x86_64__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(_M_ARM64)
    __yield();
#else
    std::this_thread::yield();
#endif
}

/// Step i of a wait that another running thread ends within microseconds. A
/// yield now and then lets that thread run when it shares this one's core.
inline void solve_pool_relax(unsigned i) {
    if ((i & 1023u) == 0) std::this_thread::yield();
    else solve_pool_relax();
}

/// Look i (from 1) of a thread that has nothing to do and polls for work. It
/// gives its core away now and then, for a thread it waits for may need it.
inline void solve_pool_idle(unsigned i) {
    if ((i & 255u) == 0) std::this_thread::yield();
    else solve_pool_relax();
}

/// How long a thread of a running factorization polls for work before it
/// sleeps, with `threads` of them: 500 us, which bridges the serial parts and
/// the fronts that need no help (waking a thread takes tens of microseconds
/// for the waker as well), or 50 us when they are more than the cores this
/// process may use, where a polling thread takes the time of a working one.
std::chrono::microseconds pool_spin(int threads);

/// Persistent worker threads for the parallel triangular solves. A solve
/// takes milliseconds, so starting threads per call (tens of microseconds
/// each on Windows) would eat the gain; workers spin briefly after a job
/// before sleeping, since IPOPT-style callers solve several times in a row.
/// std::thread, not OpenMP, for the same reason as the factorization.
class SolvePool {
public:
    explicit SolvePool(int threads);
    ~SolvePool();
    SolvePool(const SolvePool &) = delete;
    SolvePool &operator=(const SolvePool &) = delete;

    int size() const { return extra_ + 1; }  // not workers_: a worker may ask while the last ones start

    /// Worker threads created by every SolvePool in the process so far
    /// (tests use the difference to check that a pool is reused).
    static long long threads_started();

    /// Runs fn(share) once for each share 0 .. size() - 1 and returns when
    /// every call has finished. Share 0 runs on the calling thread, share t on
    /// worker t, or on the calling thread too, after share 0, when that worker
    /// has not started by then (its core may be busy with another program). So
    /// what belongs to a share goes by its number, not by the thread, and no
    /// share may wait for one that has not started. A worker counts one BLAS
    /// thread while it runs fn (BlasSerialGuard accounting), unless
    /// `workers_count_blas` is false: then it counts none beyond the guards
    /// fn sets itself (the factorization's jobs, whose threads wait inside fn).
    /// An exception that leaves fn ends the process: see run_may_throw().
    void run(const std::function<void(int)> &fn, bool workers_count_blas = true);

    /// Runs fn(0) on the calling thread and, as long as that takes, fn(t) on
    /// worker t for t = 1 .. team - 1; returns when no call runs any more. For
    /// a job whose threads share out its work as they come: fn(0) returns when
    /// all of it is done, fn(t) as soon as it finds nothing to do, and worker t
    /// then waits as between two jobs. call_workers() makes them call fn again.
    /// So the caller waits for threads that have work, never for one that wakes
    /// up late or that gave its core away while it had nothing to do. fn must
    /// not call BLAS.
    void run_open(const std::function<void(int)> &fn, int team);

    /// In a job of run_open(), from any of its threads: there is more work.
    /// What this thread wrote before is visible to the calls that follow.
    void call_workers();

    /// Between hold() and release() the workers poll for the next job for
    /// pool_spin() instead of 50 us; hold() wakes the ones that sleep. For a
    /// caller with several jobs in a row and serial work in between. Counted.
    /// Called, as run(), by one thread at a time.
    void hold();
    void release() { held_.fetch_sub(1, std::memory_order_relaxed); }

    /// From now on the workers poll for pool_spin() after every job: for a
    /// caller that comes back again and again, as an optimizer does with its
    /// factorizations, solves and residuals, some hundred microseconds apart.
    void stay_awake() { stay_awake_.store(true, std::memory_order_relaxed); }

    /// Tests: called by worker t between its look at a share that is still
    /// open and its try to take it (null: nothing).
    static void set_test_before_take(void (*hook)(int t));
    /// Tests: while on, a new pool gets no thread, as when the system refuses
    /// one (std::system_error).
    static void set_test_refuse_threads(bool on);

private:
    /// What a worker shares with the caller, on its own cache lines.
    struct alignas(64) Worker {
        /// Its share of the last job: twice the job's number, plus one while
        /// nobody has taken it. Whoever changes odd to even runs it.
        std::atomic<unsigned> share{0};
        std::atomic<bool> asleep{false};  // cleared by who wakes it
        std::mutex mtx;
        std::condition_variable wake;
    };
    Worker &state(int tid) { return state_[static_cast<std::size_t>(tid - 1)]; }
    void wake(int tid);  // that worker, if there is one and it sleeps
    bool take(int tid, bool by_worker);
    bool put_back(int tid);  // after a call of an open job; false: its caller waits for it
    bool wait_for_share(int tid, unsigned &signal_seen);  // false: stop
    void open_shares(const std::function<void(int)> &fn, bool workers_count_blas, int workers);
    void wait_for_workers();
    std::chrono::microseconds spin() const;  // how long to poll now
    void worker(int tid);
    void stop_workers();

    std::vector<std::thread> workers_;
    int extra_ = 0;  // workers
    std::unique_ptr<Worker[]> state_;  // per worker
    std::mutex mtx_;
    std::condition_variable done_;
    // The job, read only by who has taken a share of it: run() does not
    // return, and so nobody writes these, while a taken share runs.
    const std::function<void(int)> *job_ = nullptr;
    bool job_counts_blas_ = true;
    unsigned job_number_ = 0;
    std::atomic<int> held_{0};
    std::atomic<bool> stay_awake_{false};
    std::atomic<bool> open_{false};  // the job is one of run_open() whose fn(0) still runs
    std::atomic<int> called_{0};     // the last signal is for workers 1 .. called_
    alignas(64) std::atomic<unsigned> signal_{0};
    alignas(64) std::atomic<int> pending_{0};  // shares of the workers not finished
    std::atomic<bool> stop_{false};
};

/// Holds a pool (null, or without workers: nothing) while it lives.
class PoolHold {
public:
    explicit PoolHold(std::shared_ptr<SolvePool> pool) : pool_(std::move(pool)) {
        if (pool_ && pool_->size() > 1) pool_->hold();
        else pool_.reset();
    }
    ~PoolHold() {
        if (pool_) pool_->release();
    }
    PoolHold(const PoolHold &) = delete;
    PoolHold &operator=(const PoolHold &) = delete;

private:
    std::shared_ptr<SolvePool> pool_;
};

/// pool.run(fn) for a job that may throw, e.g. std::bad_alloc from its scratch
/// memory: the first exception leaves on the calling thread, once every call
/// has ended. Only for jobs whose threads do not wait for each other: they
/// would wait forever for the one that threw.
template <class Fn>
void run_may_throw(SolvePool &pool, const Fn &fn) {
    std::exception_ptr error;
    std::atomic<bool> thrown{false};
    pool.run([&](int tid) {
        try {
            fn(tid);
        } catch (...) {
            if (!thrown.exchange(true)) error = std::current_exception();
        }
    });
    if (error) std::rethrow_exception(error);
}

/// Runs `count` DAG nodes on the pool, starting from `ready`:
/// process(i, tid, release) handles node i, calls release(j) for successors
/// it makes ready, and returns one more ready successor to run next on the
/// same thread (or -1). Continuing along a chain keeps its data in one
/// core's cache and keeps tiny fronts off the shared queue. Idle threads
/// poll (a solve's DAG is a few hundred fronts over milliseconds), and give
/// their core away now and then, for the thread they wait for may need it.
/// When process throws, no thread takes another node, and the exception leaves
/// run_dag().
template <class Process>
void run_dag(SolvePool &pool, int count, std::vector<int> ready, Process process) {
    std::mutex mtx;
    std::atomic<int> remaining{count};
    // Idle threads poll this count, not the mutex, so they do not contend
    // with the threads releasing work.
    std::atomic<int> nready{static_cast<int>(ready.size())};
    std::atomic<bool> stop{false};
    run_may_throw(pool, [&](int tid) {
        const auto release = [&](int j) {
            std::lock_guard<std::mutex> lk(mtx);
            ready.push_back(j);
            nready.fetch_add(1, std::memory_order_release);
        };
        for (unsigned idle = 0; !stop.load(std::memory_order_relaxed);) {
            if (nready.load(std::memory_order_acquire) == 0) {
                if (remaining.load(std::memory_order_acquire) == 0) return;
                solve_pool_idle(++idle);
                continue;
            }
            int i = -1;
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (!ready.empty()) {
                    i = ready.back();
                    ready.pop_back();
                    nready.fetch_sub(1, std::memory_order_relaxed);
                }
            }
            try {
                while (i >= 0) {
                    const int next = process(i, tid, release);
                    remaining.fetch_sub(1, std::memory_order_acq_rel);
                    i = next;
                }
            } catch (...) {
                stop.store(true, std::memory_order_relaxed);
                throw;
            }
        }
    });
}

} // namespace smf
