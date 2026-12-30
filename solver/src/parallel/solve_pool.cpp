#include "smf/solve_pool.hpp"

#include "smf/blas_thread_guard.hpp"
#include "smf/threading.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <system_error>

namespace smf {

namespace {
// Poll this long before a worker or the caller blocks: between the jobs of a
// held pool or one that stays awake and in a factorization, and otherwise.
constexpr auto kHeldSpin = std::chrono::microseconds(500);
constexpr auto kSpin = std::chrono::microseconds(50);

inline void cpu_relax() { solve_pool_relax(); }

std::atomic<long long> g_threads_started{0};
std::atomic<void (*)(int)> g_test_before_take{nullptr};
std::atomic<bool> g_test_refuse_threads{false};

// Runs one thread's share of a job. A job that can fail catches its own
// exceptions (the factorization's do) and tells the other threads. One that
// escapes a job cannot propagate: the other threads still run the job on the
// caller's stack (and wait on its mutexes), which unwinding would destroy.
// Fail fast, as an exception escaping a plain std::thread did before the pool.
// run_may_throw() catches the exceptions of a job whose threads are independent.
inline void run_share(const std::function<void(int)> &job, int tid) noexcept {
    try {
        job(tid);
    } catch (...) {
        std::terminate();
    }
}

// Polls until ready() or limit() elapses; true when ready() held. Gives its core
// away now and then: a thread with nothing to do must not keep the one that all
// wait for, or another program, off it.
template <class Pred, class Limit> bool spin_until(Pred ready, Limit limit) {
    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned i = 1;; ++i) {
        if (ready()) return true;
        cpu_relax();
        if ((i & 255u) != 0) continue;
        std::this_thread::yield();
        if (std::chrono::steady_clock::now() - t0 > limit()) return ready();
    }
}
} // namespace

std::chrono::microseconds pool_spin(int threads) {
    return threads <= physical_core_count() ? kHeldSpin : kSpin;
}

std::chrono::microseconds SolvePool::spin() const {
    const bool longer = held_.load(std::memory_order_relaxed) > 0 || stay_awake_.load(std::memory_order_relaxed);
    return longer ? pool_spin(size()) : std::chrono::microseconds(kSpin);
}

// Waking a sleeping thread costs the waking one a system call of several
// microseconds (tens on a virtual machine). So each worker that sees a signal,
// asleep before or not, wakes the two after it in a binary tree. No job waits
// for a hold(): its caller wakes the first worker only.
void SolvePool::hold() {
    held_.fetch_add(1, std::memory_order_relaxed);
    called_.store(extra_, std::memory_order_relaxed);
    signal_.fetch_add(1, std::memory_order_seq_cst);
    wake(1);
}

void SolvePool::wake(int tid) {
    if (tid > extra_) return;
    Worker &s = state(tid);
    // Whoever wakes has changed (or seen the change of) signal_ before this
    // look; the worker looks at signal_ once more after it has set the flag:
    // one of the two sees the other.
    if (!s.asleep.load(std::memory_order_seq_cst) || !s.asleep.exchange(false, std::memory_order_seq_cst)) return;
    { std::lock_guard<std::mutex> lk(s.mtx); }
    s.wake.notify_one();
}

// Takes worker tid's share if it is still open. The word holds the job's number
// too, so a thread held up between the look and the exchange cannot take a
// share of another job than the one it saw. (The number wraps around: the
// thread would have to be held up for exactly 2^31 jobs.)
bool SolvePool::take(int tid, bool by_worker) {
    std::atomic<unsigned> &share = state(tid).share;
    unsigned seen = share.load(std::memory_order_relaxed);
    if ((seen & 1u) == 0) return false;
    if (by_worker)
        if (const auto hook = g_test_before_take.load(std::memory_order_relaxed)) hook(tid);
    return share.compare_exchange_strong(seen, seen - 1, std::memory_order_acq_rel, std::memory_order_relaxed);
}

void SolvePool::set_test_before_take(void (*hook)(int)) { g_test_before_take.store(hook); }
void SolvePool::set_test_refuse_threads(bool on) { g_test_refuse_threads.store(on); }

// Until the worker has taken its share of a job: polls, then sleeps. A signal
// without a share for it (hold(), or a job whose caller has run the share
// itself) starts the polling again. The look at the share follows the one at
// the signal, which a job raises after it has opened its shares: a share missed
// here comes with a new signal.
bool SolvePool::wait_for_share(int tid, unsigned &signal_seen) {
    const auto signalled = [&] { return signal_.load(std::memory_order_seq_cst) != signal_seen; };
    Worker &me = state(tid);
    for (;;) {
        if (!spin_until(signalled, [&] { return spin(); })) {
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
        const int called = called_.load(std::memory_order_relaxed);
        for (int t = 2 * tid; t <= 2 * tid + 1 && t <= called; ++t) wake(t);
        if (stop_.load(std::memory_order_acquire)) return false;
        if (take(tid, true)) return true;
    }
}

SolvePool::SolvePool(int threads) {
    extra_ = threads > 1 ? threads - 1 : 0;
    state_ = std::make_unique<Worker[]>(static_cast<std::size_t>(extra_));
    workers_.reserve(static_cast<std::size_t>(extra_));
    try {
        for (int t = 1; t <= extra_; ++t) {
            if (g_test_refuse_threads.load(std::memory_order_relaxed))
                throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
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
    open_shares(fn, workers_count_blas, extra_);
    run_share(fn, 0);
    // A share whose worker has not come by now: on a core that another program
    // uses, that worker may be a time slice (milliseconds) away. The last ones
    // first, they are woken last.
    for (int t = extra_; t >= 1; --t)
        if (take(t, false)) {
            run_share(fn, t);
            pending_.fetch_sub(1, std::memory_order_relaxed);
        }
    wait_for_workers();
}

// A job's shares 1 .. workers. All shares of the last job are finished (its
// caller waited), so no lock: seven workers taking one at the same moment put
// some to sleep.
void SolvePool::open_shares(const std::function<void(int)> &fn, bool workers_count_blas, int workers) {
    job_ = &fn;
    job_counts_blas_ = workers_count_blas;
    pending_.store(workers, std::memory_order_relaxed);
    ++job_number_;
    for (int t = 1; t <= workers; ++t) state(t).share.store(2 * job_number_ + 1, std::memory_order_release);
    called_.store(workers, std::memory_order_relaxed);
    signal_.fetch_add(1, std::memory_order_seq_cst);
    // The caller helps to wake them: whoever comes to a sleeper first wakes it.
    for (int t = 1; t <= workers; ++t) wake(t);
}

void SolvePool::run_open(const std::function<void(int)> &fn, int team) {
    const int workers = std::min(team - 1, extra_);
    if (workers <= 0) {
        fn(0);
        return;
    }
    // A worker waits a few microseconds for the next call, not for the next job.
    held_.fetch_add(1, std::memory_order_relaxed);
    open_.store(true, std::memory_order_relaxed);
    open_shares(fn, /*workers_count_blas=*/false, workers);
    run_share(fn, 0);
    // The shares nobody has now are this thread's: no call starts any more. A
    // worker that puts one back at this moment sees open_ (see put_back) or
    // this look sees its share: one of the two counts it.
    open_.store(false, std::memory_order_seq_cst);
    for (int t = 1; t <= workers; ++t)
        if ((state(t).share.load(std::memory_order_seq_cst) & 1u) != 0 && take(t, false))
            pending_.fetch_sub(1, std::memory_order_relaxed);
    wait_for_workers();
    held_.fetch_sub(1, std::memory_order_relaxed);
}

void SolvePool::call_workers() {
    const int workers = called_.load(std::memory_order_relaxed);
    signal_.fetch_add(1, std::memory_order_seq_cst);
    for (int t = 1; t <= workers; ++t) wake(t);
}

// Opens worker tid's share again. True: that is all, a call or the end of the
// job takes it. False: the job was ending and this thread has it still.
bool SolvePool::put_back(int tid) {
    if (!open_.load(std::memory_order_relaxed)) return false;
    std::atomic<unsigned> &share = state(tid).share;
    unsigned open = share.load(std::memory_order_relaxed) + 1;
    share.store(open, std::memory_order_seq_cst);
    if (open_.load(std::memory_order_seq_cst)) return true;
    // The number is this job's: a later job's share is never taken here.
    return !share.compare_exchange_strong(open, open - 1, std::memory_order_acq_rel, std::memory_order_relaxed);
}

// Until every share a worker has taken is finished. Only the caller waits here,
// so what it subtracts itself needs no notification: with the last share its
// own, the first look below ends the wait. That look also sees all that the
// workers wrote, whoever subtracted last (each subtraction reads the one before).
void SolvePool::wait_for_workers() {
    if (spin_until([&] { return pending_.load(std::memory_order_acquire) == 0; }, [&] { return spin(); }))
        return;
    std::unique_lock<std::mutex> lk(mtx_);
    done_.wait(lk, [&] { return pending_.load(std::memory_order_acquire) == 0; });
}

void SolvePool::worker(int tid) {
    // Kernels inside a parallel solve run on serial BLAS. The caller does not
    // wait for a worker that is still starting: until it is idle it counts
    // nothing.
    blas_pause_counting();
#if (defined(SMF_USE_MKL) && SMF_USE_MKL) || (defined(SMF_HAS_ACCELERATE) && SMF_HAS_ACCELERATE)
    BlasSerialGuard serial_blas;
#else
    BlasWorkerSerialScope serial_blas;
#endif
    unsigned signal_seen = 0;
    const auto finish = [&] {
        if (put_back(tid)) return;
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
            blas_resume_counting();
            for (;;) {
                if (!wait_for_share(tid, signal_seen)) {
                    blas_pause_counting();
                    return;
                }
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
