#include "smf/solve_pool.hpp"

#include "smf/blas_thread_guard.hpp"
#include "smf/threading.hpp"

#include <chrono>
#include <exception>

namespace smf {

namespace {
// Poll this long before a worker or the caller blocks.
constexpr auto kSpin = std::chrono::microseconds(50);

inline void cpu_relax() { solve_pool_relax(); }

std::atomic<long long> g_threads_started{0};

// Runs one thread's share of a job. A job that can fail catches its own
// exceptions (the factorization's do) and tells the other threads. One that
// escapes a job cannot propagate: the other threads still run the job on the
// caller's stack (and wait on its mutexes), which unwinding would destroy.
// Fail fast, as an exception escaping a plain std::thread did before the pool.
inline void run_share(const std::function<void(int)> &job, int tid) noexcept {
    try {
        job(tid);
    } catch (...) {
        std::terminate();
    }
}

// Spins until ready() or limit() elapses; true when ready() held.
template <class Pred, class Limit> bool spin_until(Pred ready, Limit limit) {
    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned i = 1;; ++i) {
        if (ready()) return true;
        cpu_relax();
        if ((i & 255u) == 0 && std::chrono::steady_clock::now() - t0 > limit()) return ready();
    }
}
} // namespace

std::chrono::microseconds pool_spin(int threads) {
    return threads <= physical_core_count() ? std::chrono::microseconds(2000) : kSpin;
}

// Waking a sleeping thread costs the waking one a system call of several
// microseconds (tens on a virtual machine). So each worker that sees a signal,
// asleep before or not, wakes the two after it in a binary tree. No job waits
// for a hold(): its caller wakes the first worker only.
void SolvePool::hold() {
    held_.fetch_add(1, std::memory_order_relaxed);
    signal_.fetch_add(1, std::memory_order_seq_cst);
    wake(1);
}

void SolvePool::wake(int tid) {
    if (tid > extra_) return;
    Sleeper &s = sleepers_[static_cast<std::size_t>(tid - 1)];
    // Whoever wakes has changed (or seen the change of) signal_ before this
    // look; the worker looks at signal_ once more after it has set the flag:
    // one of the two sees the other.
    if (!s.asleep.load(std::memory_order_seq_cst) || !s.asleep.exchange(false, std::memory_order_seq_cst)) return;
    { std::lock_guard<std::mutex> lk(s.mtx); }
    s.wake.notify_one();
}

// Until there is a job newer than `job_seen`: polls, then sleeps. A signal
// that brings no job (hold()) starts the polling again.
void SolvePool::wait_for_job(int tid, unsigned &signal_seen, unsigned &job_seen) {
    const auto signalled = [&] { return signal_.load(std::memory_order_seq_cst) != signal_seen; };
    const auto limit = [&] {
        return held_.load(std::memory_order_relaxed) > 0 ? pool_spin(size()) : std::chrono::microseconds(kSpin);
    };
    Sleeper &me = sleepers_[static_cast<std::size_t>(tid - 1)];
    for (;;) {
        if (!spin_until(signalled, limit)) {
            std::unique_lock<std::mutex> lk(me.mtx);
            for (;;) {
                me.asleep.store(true, std::memory_order_seq_cst);
                if (signalled()) break;
                me.wake.wait(lk);
                if (signalled()) break;
            }
            me.asleep.store(false, std::memory_order_relaxed);
        }
        signal_seen = signal_.load(std::memory_order_seq_cst);
        wake(2 * tid);
        wake(2 * tid + 1);
        if (stop_.load(std::memory_order_acquire)) return;
        // A worker still busy with a hold()'s signal may see the next job
        // before that job's own signal: it takes the job with the signal, so
        // that the workers behind it are woken for it too.
        const unsigned at = job_at_.load(std::memory_order_acquire);
        if (at != job_seen && static_cast<int>(at - signal_seen) <= 0) {
            job_seen = at;
            return;
        }
    }
}

SolvePool::SolvePool(int threads) {
    extra_ = threads > 1 ? threads - 1 : 0;
    sleepers_ = std::make_unique<Sleeper[]>(static_cast<std::size_t>(extra_));
    workers_.reserve(static_cast<std::size_t>(extra_));
    try {
        for (int t = 1; t <= extra_; ++t) {
            workers_.emplace_back(&SolvePool::worker, this, t);
            g_threads_started.fetch_add(1, std::memory_order_relaxed);
        }
    } catch (...) {
        // No memory (or no thread) for all of them: end the started ones, or
        // destroying their std::thread objects would end the process.
        stop_workers();
        throw;
    }
}

long long SolvePool::threads_started() { return g_threads_started.load(std::memory_order_relaxed); }

SolvePool::~SolvePool() { stop_workers(); }

void SolvePool::stop_workers() {
    stop_.store(true, std::memory_order_release);
    signal_.fetch_add(1, std::memory_order_seq_cst);
    // Not through the tree: a constructor that failed has started some only.
    for (int t = 1; t <= extra_; ++t) wake(t);
    for (auto &w : workers_) w.join();
}

void SolvePool::run(const std::function<void(int)> &fn, bool workers_count_blas) {
    if (workers_.empty()) {
        fn(0);
        return;
    }
    BlasSerialPinScope pin_blas;
    // Read by the workers once they see the signal. They are all done with the
    // last job (this function waited for them), so no lock: seven workers
    // taking one at the same moment put some to sleep.
    job_ = &fn;
    job_counts_blas_ = workers_count_blas;
    pending_.store(extra_, std::memory_order_relaxed);
    job_at_.store(signal_.load(std::memory_order_relaxed) + 1, std::memory_order_release);
    signal_.fetch_add(1, std::memory_order_seq_cst);
    // run() returns when the last worker is done, so the caller helps to wake
    // them: whoever comes to a sleeper first wakes it.
    for (int t = 1; t <= extra_; ++t) wake(t);
    run_share(fn, 0);
    if (spin_until([&] { return pending_.load(std::memory_order_acquire) == 0; },
                   [&] { return held_.load(std::memory_order_relaxed) > 0 ? pool_spin(size()) : std::chrono::microseconds(kSpin); }))
        return;
    std::unique_lock<std::mutex> lk(mtx_);
    done_.wait(lk, [&] { return pending_.load(std::memory_order_acquire) == 0; });
}

void SolvePool::worker(int tid) {
    // Kernels inside a parallel solve run on serial BLAS.
#if (defined(SMF_USE_MKL) && SMF_USE_MKL) || (defined(SMF_HAS_ACCELERATE) && SMF_HAS_ACCELERATE)
    BlasSerialGuard serial_blas;
#else
    BlasWorkerSerialScope serial_blas;
#endif
    unsigned signal_seen = 0, job_seen = 0;
    const auto finish = [&] {
        if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(mtx_);
            done_.notify_one();
        }
    };
    for (;;) {
        const std::function<void(int)> *job = nullptr;
        {
            // Waiting for a job counts no BLAS threads; a job counts what its
            // own guards set (1 from the guard above by default). A job that
            // sets its own guards runs in this scope, and the worker stays in
            // it until a job that does not arrives: leaving it counts the
            // worker's thread, which must not happen while the caller may be
            // using BLAS threads.
            BlasIdleScope idle;
            for (;;) {
                wait_for_job(tid, signal_seen, job_seen);
                if (stop_.load(std::memory_order_acquire)) return;
                job = job_;
                if (job_counts_blas_) break;
                run_share(*job, tid);
                finish();
            }
        }
        run_share(*job, tid);
        finish();
    }
}

} // namespace smf
