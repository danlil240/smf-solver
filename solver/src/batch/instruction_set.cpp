// The lane solver of the instruction set of this machine. CMake compiles lane_solver.cpp once for each number of lanes
// and each instruction set: with SMF_BATCH_DISPATCH for SSE2, AVX2 and AVX-512 (x86-64, GCC or Clang), otherwise for
// that of the compiler's options only.

#include "batch/lane_worker.hpp"
#include "smf/batch/batch_solver.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <string_view>

#if !defined(SMF_BATCH_DISPATCH)
#include "smf/batch/vec.hpp"
#else
#include "cpu_features.hpp"
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

namespace smf::batch {

#define SMF_BATCH_LANE_SOLVERS(isa)                                                              \
    namespace isa {                                                                              \
    template <int W>                                                                             \
    std::unique_ptr<LaneWorker> make_lane_worker_of(const Model &model, const CondensedKkt &kkt, \
                                                    const Options &options);                     \
    }
#define SMF_BATCH_MAKERS(isa) \
    {isa::make_lane_worker_of<1>, isa::make_lane_worker_of<2>, isa::make_lane_worker_of<4>, isa::make_lane_worker_of<8>}

namespace {
using Make = std::unique_ptr<LaneWorker> (*)(const Model &, const CondensedKkt &, const Options &);
} // namespace

#if defined(SMF_BATCH_DISPATCH)

SMF_BATCH_LANE_SOLVERS(sse2)
SMF_BATCH_LANE_SOLVERS(avx2)
SMF_BATCH_LANE_SOLVERS(avx512)

namespace {

enum class Isa { Sse2, Avx2, Avx512 };

/// The widest instruction set that the processor and the system support.
Isa supported() {
    if (!cpu::has_avx2_fma()) return Isa::Sse2;
    unsigned r[4];
    cpu::cpuid(7, 0, r);
    for (const int b : {16, 17, 28, 30, 31}) // AVX-512 F, DQ, CD, BW and VL, as in x86-64-v4
        if (!cpu::bit(r[1], b)) return Isa::Avx2;
#if defined(__APPLE__)
    // macOS saves the AVX-512 registers of a thread from its first use on, so XCR0 does not tell yet.
    int on = 0;
    std::size_t size = sizeof on;
    const bool saved = sysctlbyname("hw.optional.avx512f", &on, &size, nullptr, 0) == 0 && on != 0;
#else
    const bool saved = (cpu::saved_states() & 0xE0) == 0xE0; // the mask registers and both halves of ZMM0-31
#endif
    return saved ? Isa::Avx512 : Isa::Avx2;
}

/// The instruction set of that name, Avx512 for any other.
Isa named(std::string_view name) { return name == "sse2" ? Isa::Sse2 : name == "avx2" ? Isa::Avx2 : Isa::Avx512; }

/// supported(), or less if SMF_BATCH_ISA asks for less.
Isa chosen() {
    const char *env = std::getenv("SMF_BATCH_ISA");
    return std::min(named(env ? env : ""), supported());
}

std::atomic<int> g_forced{-1}; ///< use_instruction_set()

Isa isa() {
    static const Isa value = chosen();
    const int forced = g_forced.load(std::memory_order_relaxed);
    return forced < 0 ? value : static_cast<Isa>(forced);
}

constexpr Make kMakers[3][4] = {SMF_BATCH_MAKERS(sse2), SMF_BATCH_MAKERS(avx2), SMF_BATCH_MAKERS(avx512)};

} // namespace

bool use_instruction_set(std::string_view name) {
    if (name.empty()) {
        g_forced.store(-1, std::memory_order_relaxed);
        return true;
    }
    if (name != "sse2" && name != "avx2" && name != "avx512") return false;
    const Isa want = named(name);
    if (want > supported()) return false;
    g_forced.store(static_cast<int>(want), std::memory_order_relaxed);
    return true;
}

int native_lanes() { return 2 << static_cast<int>(isa()); }

const char *instruction_set() {
    switch (isa()) {
    case Isa::Sse2: return "sse2";
    case Isa::Avx2: return "avx2";
    case Isa::Avx512: return "avx512";
    }
    return "sse2";
}

std::unique_ptr<LaneWorker> make_lane_worker(const Model &model, const CondensedKkt &kkt, const Options &options) {
    const Make make = kMakers[static_cast<int>(isa())][std::countr_zero(static_cast<unsigned>(options.lanes))];
    return make(model, kkt, options);
}

#else

SMF_BATCH_LANE_SOLVERS(native)

bool use_instruction_set(std::string_view name) { return name.empty(); }

int native_lanes() { return kNativeLanes; }

const char *instruction_set() {
#if defined(SMF_BATCH_AVX512)
    return "avx512";
#elif defined(SMF_BATCH_AVX2)
    return "avx2";
#elif defined(SMF_BATCH_SSE2)
    return "sse2";
#elif defined(SMF_BATCH_NEON)
    return "neon";
#else
    return "scalar";
#endif
}

std::unique_ptr<LaneWorker> make_lane_worker(const Model &model, const CondensedKkt &kkt, const Options &options) {
    constexpr Make kMakers[4] = SMF_BATCH_MAKERS(native);
    return kMakers[std::countr_zero(static_cast<unsigned>(options.lanes))](model, kkt, options);
}

#endif

} // namespace smf::batch
