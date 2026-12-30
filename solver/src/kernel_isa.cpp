// Which kernels run (kernel_isa.hpp).
#include "kernel_isa.hpp"

#if SMF_KERNEL_VARIANTS
#include "cpu_features.hpp"

#include <atomic>
#include <cstdlib>
#endif

namespace smf {

#if SMF_KERNEL_VARIANTS

namespace baseline {
extern const LdltKernels ldlt_kernels;
}
namespace avx2 {
extern const LdltKernels ldlt_kernels;
}

namespace {

const LdltKernels *chosen() {
    const char *env = std::getenv("SMF_KERNEL_ISA");
    const bool allowed = env == nullptr || std::string_view(env) != "baseline";
    return allowed && cpu::has_avx2_fma() ? &avx2::ldlt_kernels : &baseline::ldlt_kernels;
}

extern const LdltKernels first_use;

// Leads to first_use until the first call has chosen. The forwarding functions below then need no check: they are a
// load and a jump, which counts for a front of one or two pivots.
constinit std::atomic<const LdltKernels *> g_kernels{&first_use};

const LdltKernels &choose() {
    const LdltKernels *now = &first_use, *k = chosen();
    // The first caller's choice stays, also when the environment changes in between.
    return g_kernels.compare_exchange_strong(now, k, std::memory_order_relaxed) ? *k : *now;
}

const LdltKernels &kernels() { return *g_kernels.load(std::memory_order_relaxed); }

/// Chooses, then calls that entry of the choice.
template <auto Entry, class F> struct FirstUse;
template <auto Entry, class R, bool N, class... A> struct FirstUse<Entry, R (*)(A...) noexcept(N)> {
    static R call(A... a) noexcept(N) { return (choose().*Entry)(a...); }
};
#define SMF_FIRST_USE(entry) FirstUse<&LdltKernels::entry, decltype(LdltKernels::entry)>::call
constinit const LdltKernels first_use{SMF_FIRST_USE(collect_zero_columns), SMF_FIRST_USE(factor_small_front),
                                      SMF_FIRST_USE(factor_front), SMF_FIRST_USE(posdef_factor_front)};
#undef SMF_FIRST_USE

} // namespace

bool avx2_kernels() {
    const LdltKernels *k = &kernels();
    return (k == &first_use ? &choose() : k) == &avx2::ldlt_kernels;
}

bool use_kernel_isa(std::string_view name) {
    const LdltKernels *k = name.empty() ? chosen()
                           : name == "baseline" ? &baseline::ldlt_kernels
                           : name == "avx2" && cpu::has_avx2_fma() ? &avx2::ldlt_kernels
                                                                   : nullptr;
    if (k != nullptr) g_kernels.store(k, std::memory_order_relaxed);
    return k != nullptr;
}

int ldlt_collect_zero_columns(double *F, int ld, int f, int p, int num_elig, Int *rows, double small) noexcept {
    return kernels().collect_zero_columns(F, ld, f, p, num_elig, rows, small);
}

LdltKernelResult ldlt_factor_small_front(double *F, int ld, int f, int num_elig, Int *rows,
                                         const LdltKernelParams &prm, int8_t *tags) {
    return kernels().factor_small_front(F, ld, f, num_elig, rows, prm, tags);
}

LdltKernelResult ldlt_factor_front(double *F, int f, int num_elig, Int *rows, const LdltKernelParams &prm,
                                   int8_t *tags, double *work, int first, std::size_t work_cap) {
    return kernels().factor_front(F, f, num_elig, rows, prm, tags, work, first, work_cap);
}

LdltKernelResult posdef_factor_front_lapack(double *F, int f, int num_elig, int8_t *tags) {
    return kernels().posdef_factor_front(F, f, num_elig, tags);
}

#else

bool avx2_kernels() {
#if defined(__AVX2__)
    return true;
#else
    return false;
#endif
}

bool use_kernel_isa(std::string_view name) { return name.empty() || name == kernel_isa(); }

#endif

const char *kernel_isa() { return avx2_kernels() ? "avx2" : "baseline"; }

} // namespace smf
