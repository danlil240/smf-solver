# Building

You need CMake 3.20 or later, a C++20 compiler (MSVC 2022 or clang-cl, GCC 10+ or Clang 14+), BLAS and LAPACK (MKL or OpenBLAS), and GoogleTest for the tests. smf includes the sources of METIS and AMD, which its ordering policy relies on. It uses the system's SuiteSparse AMD instead where it finds one.

```bash
cmake -S solver -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
ctest --test-dir build --output-on-failure
```

With a multi-threaded OpenBLAS, run with `OPENBLAS_NUM_THREADS=1`: smf splits large fronts on its own threads, and OpenBLAS's idle threads only take cores from them. smf never raises OpenBLAS's thread count above your setting. MKL needs no such setting.

The options most people touch:

| Option | Default | What it does |
|---|---|---|
| `SMF_USE_MKL` | platform dependent | Use Intel MKL instead of OpenBLAS |
| `SMF_USE_METIS` | ON | METIS nested dissection ordering |
| `SMF_USE_SUITESPARSE_AMD` | ON | Use the system's SuiteSparse AMD where found |
| `SMF_VENDORED_AMD` | ON | Build the vendored AMD where the system's is not used |
| `SMF_DETERMINISTIC` | OFF | Reproducible factors at every thread count |
| `SMF_BUILD_MA97_PLUGIN` | ON | Build `libsmf_ma97` for IPOPT's dynamic loader |
| `SMF_BUILD_IPOPT_ADAPTER` | OFF | Build the IPOPT `TSymLinearSolver` adapter |
| `SMF_BUILD_C_API` | ON | Build shared C ABI library (`libsmf_c`, `smf_c.h`) and `pkg-config` (`smf-solver.pc`) |
| `SMF_BUILD_BENCHMARKS` | ON | Build the benchmark drivers in `solver/benchmarks/` |
| `SMF_BUILD_BATCH` | OFF | Build `smf_batch`, an interior-point solver for batches of similar problems ([batch.md](batch.md)) |
| `SMF_BATCH_DISPATCH` | ON on x86-64 with GCC or Clang unless `SMF_MARCH=native` | Compile `smf_batch` for SSE2, AVX2 and AVX-512 and use the widest the processor runs |
| `SMF_KERNEL_DISPATCH` | ON | A build for every x86-64 processor (`SMF_MARCH=none`, or clang-cl with an empty `SMF_MSVC_ARCH`) also holds the dense kernels for AVX2 and FMA and uses them where the processor has both. `SMF_KERNEL_ISA=baseline` in the environment keeps it from doing so. No effect on other builds, with MSVC's `cl` and with MinGW |
| `SMF_SANITIZE` | OFF | Build with address and UB sanitizers |
| `SMF_MARCH` | `native` | GCC/Clang `-march=` value. `native` needs the build machine's CPU at run time; use `none` for binaries that run on every x86-64 processor and still use AVX2 where it is there (`SMF_KERNEL_DISPATCH`), as in most of the Python wheels, or `x86-64-v3` if they may require AVX2 and FMA. GCC 10 makes a slower library with `none`: it splits unaligned AVX2 loads and stores in two. `-DCMAKE_CXX_FLAGS=-mtune=haswell` stops that and recovers about half of the loss |

`solver/README.md` has the full option list and dependency notes.
