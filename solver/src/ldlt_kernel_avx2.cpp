// The factor kernels once more, for AVX2 and FMA, where the library chooses at run time (kernel_isa.hpp).
#include "kernel_isa.hpp"
#if SMF_KERNEL_VARIANTS
#define SMF_KERNEL_AVX2_COPY 1
#include "ldlt_kernel.cpp"
#endif
