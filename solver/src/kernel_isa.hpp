#pragma once
// The instruction set of the dense kernels. A library built for every x86-64 processor (SMF_MARCH=none, an empty
// SMF_MSVC_ARCH) holds its factor kernels twice, as compiled for that baseline and for AVX2 with FMA, and its AVX2
// solve kernels, and chooses once, at its first use. A build that has AVX2 anyway, one for another processor and one
// with a compiler that cannot do it hold what the compiler's options give, and nothing here changes their code.
//
// ldlt_kernel_avx2.cpp compiles ldlt_kernel.cpp a second time. Each copy lives in a namespace of its own, and only
// what stands between SMF_AVX2_BEGIN and SMF_AVX2_END gets AVX2. Headers are included before: the linker keeps one
// copy of an inline function or a template of the standard library, which has to run on every processor.

#include "smf/ldlt_kernel.hpp"
#include "smf/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

// SMF_KERNEL_VARIANTS: both versions are there and the processor decides (CMake: SMF_KERNEL_DISPATCH). Not with
// MinGW, whose GCC does not align the stack for 32-byte vectors on 64-bit Windows.
#if defined(SMF_KERNEL_DISPATCH) && (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(__MINGW32__) && !(defined(__AVX2__) && defined(__FMA__))
#define SMF_KERNEL_VARIANTS 1
#else
#define SMF_KERNEL_VARIANTS 0
#endif

#if !SMF_KERNEL_VARIANTS
#define SMF_AVX2_BEGIN
#define SMF_AVX2_END
#elif defined(__clang__)
#define SMF_AVX2_BEGIN _Pragma("clang attribute push(__attribute__((target(\"avx2,fma\"))), apply_to = function)")
#define SMF_AVX2_END _Pragma("clang attribute pop")
#else
#define SMF_AVX2_BEGIN _Pragma("GCC push_options") _Pragma("GCC target(\"avx2,fma\")")
#define SMF_AVX2_END _Pragma("GCC pop_options")
#endif

namespace smf {

/// The entry points of ldlt_kernel.hpp.
struct LdltKernels {
    decltype(&ldlt_collect_zero_columns) collect_zero_columns;
    decltype(&ldlt_factor_small_front) factor_small_front;
    decltype(&ldlt_factor_front) factor_front;
    decltype(&posdef_factor_front_lapack) posdef_factor_front;
};

/// The kernels in use: "avx2" or "baseline" (what the compiler's options give, where that is not AVX2). The
/// environment variable SMF_KERNEL_ISA=baseline keeps a library that could choose AVX2 from doing so.
const char *kernel_isa();

/// For tests: uses the kernels of that name from now on, those chosen at the start if it is empty. False, and no
/// change, if the library or the processor does not have them. Not while another thread factors or solves.
bool use_kernel_isa(std::string_view name);

/// True when the AVX2 kernels are in use.
bool avx2_kernels();

} // namespace smf
