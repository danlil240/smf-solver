#include "smf/blas_thread_guard.hpp"
#include "smf/control.hpp"
#include "smf/determinism.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>

#if (defined(SMF_USE_MKL) && SMF_USE_MKL) || \
    (!(defined(SMF_HAS_ACCELERATE) && SMF_HAS_ACCELERATE) && \
     !(defined(SMF_HAS_OPENBLAS) && SMF_HAS_OPENBLAS) && \
     !(defined(SMF_BLAS_REFERENCE) && SMF_BLAS_REFERENCE))
#  if defined(_WIN32)
#    ifndef NOMINMAX
#      define NOMINMAX
#    endif
#    include <windows.h>
#  else
#    include <dlfcn.h>
#  endif
#endif

#if defined(SMF_USE_MKL) && SMF_USE_MKL
#  include <mkl.h>
static int  blas_get_num_threads()        { return MKL_Get_Max_Threads(); }
// This thread's local setting: returns the previous local one (0: none,
// the global mkl_set_num_threads value applies), which blas_restore puts
// back, so a guard never turns the global value into a local override.
static int  blas_set_num_threads(int n)   { return MKL_Set_Num_Threads_Local(n); }
static void blas_restore(int prev)        { MKL_Set_Num_Threads_Local(prev); }
#  define SMF_BLAS_THREAD_API 1
#  define SMF_BLAS_THREAD_LOCAL 1

#elif defined(SMF_HAS_ACCELERATE) && SMF_HAS_ACCELERATE
#  ifndef ACCELERATE_NEW_LAPACK
#    define ACCELERATE_NEW_LAPACK 1
#  endif
#  include <Accelerate/Accelerate.h>
#  if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
// Apple Accelerate (macOS 15+) exposes a per-thread BLAS_THREADING toggle
// (single-threaded vs multi-threaded). Track the logical thread count on the
// calling thread so nested guards and BlasShareScope report and restore exact
// values while actually switching Accelerate between single- and multi-threaded.
static thread_local int tl_accel_threads = 0;  // 0: OS default (no active guard)
static int blas_get_num_threads() {
    if (__builtin_available(macOS 15.0, *)) {
        if (BLASGetThreading() == BLAS_THREADING_SINGLE_THREADED) return 1;
        return tl_accel_threads > 1 ? tl_accel_threads : 2;
    }
    return 1;
}
static int blas_set_num_threads(int n) {
    if (__builtin_available(macOS 15.0, *)) {
        const BLAS_THREADING prev_mode = BLASGetThreading();
        const int prev_token =
            (tl_accel_threads > 0)
                ? tl_accel_threads
                : (prev_mode == BLAS_THREADING_SINGLE_THREADED ? -1 : -2);
        const int want_n = n > 0 ? n : 1;
        const BLAS_THREADING want_mode =
            (want_n <= 1) ? BLAS_THREADING_SINGLE_THREADED : BLAS_THREADING_MULTI_THREADED;
        if (prev_mode != want_mode) BLASSetThreading(want_mode);
        tl_accel_threads = want_n;
        return prev_token;
    }
    return 0;
}
static void blas_restore(int prev_token) {
    if (__builtin_available(macOS 15.0, *)) {
        if (prev_token == -1) {
            tl_accel_threads = 0;
            if (BLASGetThreading() != BLAS_THREADING_SINGLE_THREADED)
                BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
        } else if (prev_token == -2) {
            tl_accel_threads = 0;
            if (BLASGetThreading() != BLAS_THREADING_MULTI_THREADED)
                BLASSetThreading(BLAS_THREADING_MULTI_THREADED);
        } else if (prev_token > 0) {
            tl_accel_threads = prev_token;
            const BLAS_THREADING want_mode =
                (prev_token <= 1) ? BLAS_THREADING_SINGLE_THREADED : BLAS_THREADING_MULTI_THREADED;
            if (BLASGetThreading() != want_mode) BLASSetThreading(want_mode);
        }
    }
}
#    define SMF_BLAS_THREAD_API 1
#    define SMF_BLAS_THREAD_LOCAL 1
#  else
static int  blas_get_num_threads()        { return 1; }
static int  blas_set_num_threads(int /*n*/) { return 0; }
static void blas_restore(int /*prev*/)    {}
#    define SMF_BLAS_THREAD_API 0
#    define SMF_BLAS_THREAD_LOCAL 1
#  endif

#elif defined(SMF_HAS_OPENBLAS) && SMF_HAS_OPENBLAS
#  include <cblas.h>
static int  blas_get_num_threads()        { return openblas_get_num_threads(); }
// Process-wide (OpenBLAS has no per-thread setting): restores the count.
// Written only when it changes, so guards of the count already in effect
// (e.g. num_threads = 1 calls in an application on one OpenBLAS thread)
// never touch the shared setting. Guards of different counts from
// concurrent callers still race on it: OpenBLAS builds are not safe for
// concurrent smf calls that need different BLAS thread counts.
static int  blas_set_num_threads(int n)   { const int prev = openblas_get_num_threads(); if (prev != n) openblas_set_num_threads(n); return prev; }
static void blas_restore(int prev)        { const int want = prev > 0 ? prev : 1; if (openblas_get_num_threads() != want) openblas_set_num_threads(want); }
#  define SMF_BLAS_THREAD_API 1
#  define SMF_BLAS_THREAD_LOCAL 0

#elif !(defined(SMF_BLAS_REFERENCE) && SMF_BLAS_REFERENCE)
// Generic / runtime-dispatched BLAS (e.g. conda-forge libblas, FlexiBLAS):
// lazily probe already-loaded libraries for OpenBLAS or MKL thread controls
// so multi-threaded smf regions don't oversubscribe the runtime BLAS backend.
namespace {
struct RuntimeBlasThreadApi {
    int (*get_fn)() = nullptr;
    void (*set_fn)(int) = nullptr;
};

#if !defined(_WIN32)
template <class Fn>
Fn load_fn_ptr(void *sym) noexcept {
    Fn fn = nullptr;
    if (sym) {
        static_assert(sizeof(fn) == sizeof(sym));
        std::memcpy(&fn, &sym, sizeof(fn));
    }
    return fn;
}
#endif

const RuntimeBlasThreadApi &runtime_blas_thread_api() noexcept {
    static const RuntimeBlasThreadApi api = []() {
        RuntimeBlasThreadApi r;
#if defined(_WIN32)
        constexpr const char *kOpenBlasMods[] = {
            "libopenblas.dll", "openblas.dll", "blas.dll", "libblas.dll"
        };
        for (const char *mod : kOpenBlasMods) {
            if (HMODULE h = GetModuleHandleA(mod)) {
                auto g = reinterpret_cast<int (*)()>(
                    reinterpret_cast<void *>(GetProcAddress(h, "openblas_get_num_threads")));
                auto s = reinterpret_cast<void (*)(int)>(
                    reinterpret_cast<void *>(GetProcAddress(h, "openblas_set_num_threads")));
                if (g && s) { r.get_fn = g; r.set_fn = s; return r; }
            }
        }
        constexpr const char *kMklMods[] = { "mkl_rt.2.dll", "mkl_rt.dll", "blas.dll" };
        for (const char *mod : kMklMods) {
            if (HMODULE h = GetModuleHandleA(mod)) {
                auto g = reinterpret_cast<int (*)()>(
                    reinterpret_cast<void *>(GetProcAddress(h, "MKL_Get_Max_Threads")));
                auto s = reinterpret_cast<void (*)(int)>(
                    reinterpret_cast<void *>(GetProcAddress(h, "MKL_Set_Num_Threads")));
                if (g && s) { r.get_fn = g; r.set_fn = s; return r; }
            }
        }
#else
        if (void *g = dlsym(RTLD_DEFAULT, "openblas_get_num_threads")) {
            if (void *s = dlsym(RTLD_DEFAULT, "openblas_set_num_threads")) {
                r.get_fn = load_fn_ptr<int (*)()>(g);
                r.set_fn = load_fn_ptr<void (*)(int)>(s);
                return r;
            }
        }
        if (void *g = dlsym(RTLD_DEFAULT, "MKL_Get_Max_Threads")) {
            if (void *s = dlsym(RTLD_DEFAULT, "MKL_Set_Num_Threads")) {
                r.get_fn = load_fn_ptr<int (*)()>(g);
                r.set_fn = load_fn_ptr<void (*)(int)>(s);
                return r;
            }
        }
#endif
        return r;
    }();
    return api;
}
} // namespace

static int blas_get_num_threads() {
    const auto &api = runtime_blas_thread_api();
    return api.get_fn ? api.get_fn() : 1;
}
static int blas_set_num_threads(int n) {
    const auto &api = runtime_blas_thread_api();
    if (!api.get_fn || !api.set_fn) return 0;
    const int prev = api.get_fn();
    if (prev != n) api.set_fn(n);
    return prev;
}
static void blas_restore(int prev) {
    const auto &api = runtime_blas_thread_api();
    if (!api.get_fn || !api.set_fn) return;
    const int want = prev > 0 ? prev : 1;
    if (api.get_fn() != want) api.set_fn(want);
}
#  define SMF_BLAS_THREAD_API 1
#  define SMF_BLAS_THREAD_LOCAL 0

#else
static int  blas_get_num_threads()        { return 1; }
static int  blas_set_num_threads(int /*n*/) { return 0; }
static void blas_restore(int /*prev*/)    {}
#  define SMF_BLAS_THREAD_API 0
#  define SMF_BLAS_THREAD_LOCAL 0
#endif

namespace smf {

namespace {
// ---- Intel OpenMP runtime blocktime (see blas_thread_guard.hpp) ----------
struct BlocktimeApi {
    void (*set_fn)(int) = nullptr;
    int (*get_fn)() = nullptr;
    explicit operator bool() const { return set_fn && get_fn; }
};

#if defined(SMF_USE_MKL) && SMF_USE_MKL
BlocktimeApi resolve_blocktime_api() noexcept {
    BlocktimeApi api;
#  if defined(_WIN32)
    // Only a module that is already loaded: never LoadLibrary it.
    if (HMODULE h = GetModuleHandleA("libiomp5md.dll")) {
        api.set_fn = reinterpret_cast<void (*)(int)>(
            reinterpret_cast<void *>(GetProcAddress(h, "kmp_set_blocktime")));
        api.get_fn = reinterpret_cast<int (*)()>(
            reinterpret_cast<void *>(GetProcAddress(h, "kmp_get_blocktime")));
    }
#  else
    // RTLD_NOLOAD: succeeds only when libiomp5 is already mapped. Not
    // dlsym(RTLD_DEFAULT): LLVM libomp exports the same kmp_* names.
    if (void *h = dlopen("libiomp5.so", RTLD_LAZY | RTLD_NOLOAD)) {
        api.set_fn = reinterpret_cast<void (*)(int)>(dlsym(h, "kmp_set_blocktime"));
        api.get_fn = reinterpret_cast<int (*)()>(dlsym(h, "kmp_get_blocktime"));
    }
#  endif
    if (!api) api = BlocktimeApi{};
    return api;
}
#endif

std::atomic<void (*)(int)> g_bt_set{nullptr};   // the real runtime, once found
std::atomic<int (*)()> g_bt_get{nullptr};
std::atomic<bool> g_bt_found{false};            // a hit is cached for good
std::atomic<bool> g_bt_hooked{false};           // test seam: fake runtime
std::atomic<void (*)(int)> g_hook_set{nullptr};
std::atomic<int (*)()> g_hook_get{nullptr};
std::atomic<long long> g_bt_applied{0};

// A miss can mean "the threading layer is not loaded yet" (mkl_rt loads it
// lazily; the plugin may probe early), so a miss is never final: the lookup
// is retried, throttled to one attempt per interval per process. A hit is
// cached forever. Time is a steady_clock tick count in an atomic; the thread
// that wins the compare-exchange does the lookup, the others report "absent"
// for this call.
using Resolver = bool (*)(void (**set_fn)(int), int (**get_fn)());
constexpr long long kRetryIntervalNs = 100LL * 1000 * 1000;   // ~100 ms
std::atomic<Resolver> g_resolver{nullptr};                    // test seam: fake lookup
std::atomic<long long> g_retry_ns{kRetryIntervalNs};
std::atomic<long long> g_next_try_ns{std::numeric_limits<long long>::min()};   // never tried

long long steady_now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

BlocktimeApi run_lookup() noexcept {
    if (const Resolver r = g_resolver.load(std::memory_order_acquire)) {
        BlocktimeApi api;
        if (r(&api.set_fn, &api.get_fn) && api) return api;
        return {};
    }
#if defined(SMF_USE_MKL) && SMF_USE_MKL
    return resolve_blocktime_api();
#else
    return {};
#endif
}

BlocktimeApi blocktime_api() noexcept {
    if (g_bt_hooked.load(std::memory_order_acquire))
        return {g_hook_set.load(std::memory_order_relaxed), g_hook_get.load(std::memory_order_relaxed)};
    if (g_bt_found.load(std::memory_order_acquire))
        return {g_bt_set.load(std::memory_order_relaxed), g_bt_get.load(std::memory_order_relaxed)};
#if !(defined(SMF_USE_MKL) && SMF_USE_MKL)
    if (!g_resolver.load(std::memory_order_acquire)) return {};   // no MKL: nothing to find
#endif
    const long long now = steady_now_ns();
    long long next = g_next_try_ns.load(std::memory_order_relaxed);
    if (now < next) return {};   // throttled
    if (!g_next_try_ns.compare_exchange_strong(next, now + g_retry_ns.load(std::memory_order_relaxed),
                                               std::memory_order_relaxed))
        return {};               // another thread is probing
    const BlocktimeApi api = run_lookup();
    if (api) {
        g_bt_set.store(api.set_fn, std::memory_order_relaxed);
        g_bt_get.store(api.get_fn, std::memory_order_relaxed);
        g_bt_found.store(true, std::memory_order_release);
    }
    return api;
}

std::mutex &blas_guard_mutex() {
    static std::mutex mtx;
    return mtx;
}

// BLAS-thread accounting (blas_threads_active): this thread's count, the
// sum over threads, and its peak.
thread_local int tl_counted = 0;
thread_local bool tl_count_paused = false;
// BlasShareScope: the share this thread's BLAS calls follow, and the count
// last set from it (0: none yet).
thread_local const std::atomic<int> *tl_share = nullptr;
thread_local int tl_share_set = 0;
std::atomic<int> g_active{0};
std::atomic<int> g_peak{0};
#if !SMF_BLAS_THREAD_LOCAL
std::atomic<int> g_serial_pin_depth{0};
int g_serial_pin_saved = 1;

// Process-wide BLAS thread count: smf lowers it but never raises it above the
// application's own setting, the count in effect when the first live guard or
// pin was taken. Raising it would undo OPENBLAS_NUM_THREADS=1, and the BLAS
// workers started for it then spin between calls on the cores that smf's
// threads need. All of this is guarded by blas_guard_mutex().
int g_process_live = 0;     // guards and pins that hold the count
int g_process_ceiling = 1;  // the application's setting while any is live

int process_threads_enter(int n) noexcept {
    if (g_process_live++ == 0) g_process_ceiling = std::max(1, blas_get_num_threads());
    return blas_set_num_threads(std::min(n, g_process_ceiling));
}

// The last one out puts the application's setting back whatever it saved
// itself: with overlapping calls that may be the other call's lowered count.
void process_threads_leave(int prev) noexcept {
    blas_restore(--g_process_live == 0 ? g_process_ceiling : prev);
}
#endif

void count_change(int delta) noexcept {
    if (tl_count_paused) return;
    const int now = g_active.fetch_add(delta, std::memory_order_relaxed) + delta;
    int peak = g_peak.load(std::memory_order_relaxed);
    while (now > peak && !g_peak.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {
    }
}
} // namespace

bool blas_is_pinned_serial() noexcept
{
#if SMF_BLAS_THREAD_LOCAL
    return false;
#else
    return g_serial_pin_depth.load(std::memory_order_acquire) > 0;
#endif
}

BlasSerialPinScope::BlasSerialPinScope() noexcept
{
#if !SMF_BLAS_THREAD_LOCAL
    // Inside another pin (a front's shared update inside a pool job, on
    // several threads at once): only the count, without the lock. The pin
    // that raises it from 0 has set BLAS to one thread before.
    for (int d = g_serial_pin_depth.load(std::memory_order_acquire); d > 0;)
        if (g_serial_pin_depth.compare_exchange_weak(d, d + 1, std::memory_order_acq_rel, std::memory_order_acquire))
            return;
    std::lock_guard<std::mutex> lock(blas_guard_mutex());
    if (g_serial_pin_depth.load(std::memory_order_acquire) == 0) g_serial_pin_saved = process_threads_enter(1);
    g_serial_pin_depth.fetch_add(1, std::memory_order_acq_rel);
#endif
}

BlasSerialPinScope::~BlasSerialPinScope() noexcept
{
#if !SMF_BLAS_THREAD_LOCAL
    for (int d = g_serial_pin_depth.load(std::memory_order_acquire); d > 1;)
        if (g_serial_pin_depth.compare_exchange_weak(d, d - 1, std::memory_order_acq_rel, std::memory_order_acquire))
            return;
    std::lock_guard<std::mutex> lock(blas_guard_mutex());
    if (g_serial_pin_depth.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        process_threads_leave(g_serial_pin_saved);
    }
#endif
}

BlasWorkerSerialScope::BlasWorkerSerialScope() noexcept : prev_counted_(tl_counted)
{
    tl_counted = 1;
    count_change(1 - prev_counted_);
}

BlasWorkerSerialScope::~BlasWorkerSerialScope() noexcept
{
    count_change(prev_counted_ - tl_counted);
    tl_counted = prev_counted_;
}

BlasThreadGuard::BlasThreadGuard(int n_threads) noexcept
    : BlasThreadGuard(n_threads, -1)
{
}

BlasThreadGuard::BlasThreadGuard(int n_threads, int blocktime_ms) noexcept
    : saved_threads_(1), prev_setting_(0), prev_counted_(tl_counted),
      prev_share_(tl_share), prev_share_set_(tl_share_set)
{
    // A nested guard suspends the enclosing BlasShareScope.
    tl_share = nullptr;
    tl_share_set = 0;
    const int requested = (n_threads > 0) ? n_threads : 1;
#if SMF_BLAS_THREAD_LOCAL
    {
        std::lock_guard<std::mutex> lock(blas_guard_mutex());
        saved_threads_ = blas_get_num_threads();
        if (saved_threads_ <= 0) saved_threads_ = 1;
        prev_setting_ = blas_set_num_threads(requested);
        touched_blas_ = true;
    }
#else
    if (!blas_is_pinned_serial()) {
        std::lock_guard<std::mutex> lock(blas_guard_mutex());
        if (!blas_is_pinned_serial()) {
            saved_threads_ = blas_get_num_threads();
            if (saved_threads_ <= 0) saved_threads_ = 1;
            prev_setting_ = process_threads_enter(requested);
            touched_blas_ = true;
        }
    }
#endif
    tl_counted = requested;
    count_change(requested - prev_counted_);
    // After the first MKL call above, so the Intel runtime is loaded.
    if (blocktime_ms >= 0) {
        const int prev = mkl_blocktime_get();
        if (prev >= 0 && prev != blocktime_ms) {
            mkl_blocktime_set(blocktime_ms);
            prev_blocktime_ = prev;
        }
    }
}

BlasThreadGuard::~BlasThreadGuard() noexcept
{
    if (prev_blocktime_ >= 0) mkl_blocktime_set(prev_blocktime_);
    if (touched_blas_) {
        std::lock_guard<std::mutex> lock(blas_guard_mutex());
#if !SMF_BLAS_THREAD_LOCAL
        // Set before another thread's BlasSerialPinScope began: restoring now
        // would un-pin the process-wide BLAS under that pin's strip workers.
        // Hand the restore to the pin instead; it applies it when it ends.
        if (blas_is_pinned_serial()) {
            g_serial_pin_saved = prev_setting_;
            --g_process_live;  // the pin is still live
        } else {
            process_threads_leave(prev_setting_);
        }
#else
        blas_restore(prev_setting_);
#endif
    }
    count_change(prev_counted_ - tl_counted);
    tl_counted = prev_counted_;
    tl_share = prev_share_;
    tl_share_set = prev_share_set_;
}

BlasShareScope::BlasShareScope(const std::atomic<int> *share) noexcept
    : prev_share_(tl_share), prev_set_(tl_share_set)
{
    tl_share = share;
    tl_share_set = share != nullptr ? tl_counted : 0;
}

BlasShareScope::~BlasShareScope() noexcept
{
    tl_share = prev_share_;
    tl_share_set = prev_set_;
}

void blas_follow_share() noexcept
{
    const std::atomic<int> *s = tl_share;
    if (s == nullptr) return;
    const int v = s->load(std::memory_order_acquire);
    if (v <= 0 || v == tl_share_set) return;
#if SMF_BLAS_THREAD_LOCAL
    {
        std::lock_guard<std::mutex> lock(blas_guard_mutex());
        blas_set_num_threads(v);
    }
#else
    if (!blas_is_pinned_serial()) {
        std::lock_guard<std::mutex> lock(blas_guard_mutex());
        if (!blas_is_pinned_serial() && g_process_live > 0) {
            blas_set_num_threads(std::min(v, g_process_ceiling));
        }
    }
#endif
    tl_share_set = v;
    count_change(v - tl_counted);
    tl_counted = v;
}

int blas_current_share() noexcept
{
    blas_follow_share();
    return tl_counted > 0 ? tl_counted : 1;
}

int blas_local_set_seq() noexcept
{
#if SMF_BLAS_THREAD_LOCAL
    return blas_set_num_threads(1);
#else
    return 0;
#endif
}

void blas_local_restore(int prev) noexcept
{
#if SMF_BLAS_THREAD_LOCAL
    blas_restore(prev);
#else
    (void)prev;
#endif
}

BlasIdleScope::BlasIdleScope() noexcept : prev_counted_(tl_counted)
{
    tl_counted = 0;
    count_change(-prev_counted_);
}

BlasIdleScope::~BlasIdleScope() noexcept
{
    count_change(prev_counted_ - tl_counted);
    tl_counted = prev_counted_;
}

void blas_pause_counting() noexcept { tl_count_paused = true; }
void blas_resume_counting() noexcept { tl_count_paused = false; }

int blas_max_threads() noexcept { return blas_get_num_threads(); }

bool blas_threads_process_wide() noexcept
{
#if SMF_BLAS_THREAD_LOCAL
    return false;
#else
    return true;
#endif
}

BlasCallerThreadsForTest::BlasCallerThreadsForTest(int n) noexcept
    : prev_(blas_set_num_threads(n > 0 ? n : 1))
{
}

BlasCallerThreadsForTest::~BlasCallerThreadsForTest() noexcept { blas_restore(prev_); }

int call_blas_threads(const Control &ctrl) noexcept {
    if (deterministic_mode(ctrl)) return 1;
    return ctrl.num_threads >= 1 ? ctrl.num_threads : 0;
}

CallBlasGuard::CallBlasGuard(const Control &ctrl) noexcept {
    if (deterministic_mode(ctrl)) pin_.emplace();
    const int n = call_blas_threads(ctrl);
    if (n > 0) guard_.emplace(n, n > 1 ? ctrl.mkl_blocktime_ms : -1);
}

bool mkl_blocktime_supported() noexcept { return static_cast<bool>(blocktime_api()); }

int mkl_blocktime_get() noexcept {
    const BlocktimeApi api = blocktime_api();
    return api ? api.get_fn() : -1;
}

int mkl_blocktime_set(int ms) noexcept {
    if (ms < 0) return -1;
    const BlocktimeApi api = blocktime_api();
    if (!api) return -1;
    const int prev = api.get_fn();
    api.set_fn(ms);
    g_bt_applied.fetch_add(1, std::memory_order_relaxed);
    return prev;
}

long long mkl_blocktime_apply_count() noexcept { return g_bt_applied.load(std::memory_order_relaxed); }

void mkl_blocktime_set_hooks_for_test(void (*set_fn)(int), int (*get_fn)()) noexcept {
    g_hook_set.store(set_fn, std::memory_order_relaxed);
    g_hook_get.store(get_fn, std::memory_order_relaxed);
    g_bt_hooked.store(true, std::memory_order_release);
}

void mkl_blocktime_reset_hooks_for_test() noexcept { g_bt_hooked.store(false, std::memory_order_release); }

void mkl_blocktime_set_resolver_for_test(bool (*resolver)(void (**set_fn)(int), int (**get_fn)()),
                                         int retry_interval_ms) noexcept {
    g_resolver.store(resolver, std::memory_order_release);
    g_retry_ns.store(static_cast<long long>(retry_interval_ms < 0 ? 0 : retry_interval_ms) * 1000000LL,
                     std::memory_order_relaxed);
    g_next_try_ns.store(std::numeric_limits<long long>::min(), std::memory_order_relaxed);
    g_bt_found.store(false, std::memory_order_release);
}

void mkl_blocktime_reset_resolver_for_test() noexcept {
    g_resolver.store(nullptr, std::memory_order_release);
    g_retry_ns.store(kRetryIntervalNs, std::memory_order_relaxed);
    g_next_try_ns.store(std::numeric_limits<long long>::min(), std::memory_order_relaxed);
    g_bt_found.store(false, std::memory_order_release);
}

int blas_threads_active() noexcept { return g_active.load(std::memory_order_relaxed); }
int blas_threads_peak() noexcept { return g_peak.load(std::memory_order_relaxed); }
void blas_threads_reset_peak() noexcept {
    g_peak.store(g_active.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

} // namespace smf
