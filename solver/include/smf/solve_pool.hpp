#pragma once

#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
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

    int size() const { return static_cast<int>(workers_.size()) + 1; }

    /// Worker threads created by every SolvePool in the process so far
    /// (tests use the difference to check that a pool is reused).
    static long long threads_started();

    /// Runs fn(tid) for tid = 0 .. size() - 1, tid 0 on the calling thread,
    /// and returns when every call has finished. A worker counts one BLAS
    /// thread while it runs fn (BlasSerialGuard accounting), unless
    /// `workers_count_blas` is false: then it counts none beyond the guards
    /// fn sets itself (the factorization's jobs, whose threads wait inside fn).
    /// An exception that leaves fn ends the process: see run_may_throw().
    void run(const std::function<void(int)> &fn, bool workers_count_blas = true);

private:
    void worker(int tid);
    void stop_workers();

    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable wake_;
    std::condition_variable done_;
    const std::function<void(int)> *job_ = nullptr;
    bool job_counts_blas_ = true;
    std::atomic<unsigned> generation_{0};
    std::atomic<int> pending_{0};
    bool stop_ = false;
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
/// spin (a solve's DAG is a few hundred fronts over milliseconds). When
/// process throws, no thread takes another node, and the exception leaves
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
        while (!stop.load(std::memory_order_relaxed)) {
            if (nready.load(std::memory_order_acquire) == 0) {
                if (remaining.load(std::memory_order_acquire) == 0) return;
                solve_pool_relax();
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
