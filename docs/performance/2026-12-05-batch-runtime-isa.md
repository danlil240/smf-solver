# smf_batch: the instruction set chosen at run time (2026-12-05)

`smf_batch` keeps one problem per SIMD lane, so it is only as fast as the registers it is compiled for. A package built
for a baseline (the Linux wheels for x86-64-v3, the Windows wheels and the conda packages for plain x86-64) would get
4 lanes at best, or 2. With `SMF_BATCH_DISPATCH` (on by default for x86-64 with GCC or Clang, clang-cl included,
unless `SMF_MARCH=native`) the library holds the lane solver three times, for SSE2, AVX2 and AVX-512, and uses the
widest one the processor and the system support. A library built this way is as fast as one built with
`-march=native`, and gives the same results.

## How

- `lane_solver.cpp` is compiled once for each instruction set and number of lanes (1, 2, 4, 8): twelve object files.
  Each puts its code in its own namespace (`smf::batch::sse2`, `avx2`, `avx512`) and gives only its own functions the
  instruction set, with `#pragma clang attribute` or `#pragma GCC target` (AVX-512: F, DQ, CD, BW and VL, the
  x86-64-v4 set; AVX2: AVX2 and FMA). Functions of the standard library keep the build's baseline, so the one copy of
  each that the linker keeps runs on every processor.
- `instruction_set.cpp` reads `cpuid` and `xgetbv` once (on macOS, `sysctl` for AVX-512) and picks the factory of the
  widest set; `native_lanes()` and the choice of lanes per thread follow it.
- `SMF_BATCH_ISA=sse2|avx2|avx512` lowers the choice; `smf::batch::instruction_set()`, `smf_batch_instruction_set()`
  and `smf_solver.batch.instruction_set()` name it.
- Without dispatch (MSVC's `cl`, `SMF_MARCH=native`, other processors) there is one copy, for the build's instruction
  set, as before.

## Results are the same

Multiplications and additions are not contracted in `smf_batch`, and both AVX2 and AVX-512 have fused multiply-add,
so the AVX2 and AVX-512 solvers give the same result, bit for bit, for the same number of lanes
(`BatchSolver.InstructionSets` checks this on 12 problems at 1, 2, 4 and 8 lanes). SSE2 has no fused multiply-add;
its results differ in the last bits, as those of a build for SSE2 do. On every set below, the dispatching library,
the `-march=native` library and the `x86-64-v3` library took the same iterations.

## Speed

i9-12900K (it chooses AVX2, 4 lanes), Linux, GCC 15; `benchmarks/robotics/batch_python.py`, the same blocks for all
three libraries, best time, no races. Time of the library divided by the time of a `-march=native` build:

| set | 1 thread, dispatch | 1 thread, x86-64-v3 | 8 threads, dispatch | 8 threads, x86-64-v3 |
|---|---:|---:|---:|---:|
| car N=50 | 0.996 | 1.000 | 0.997 | 0.984 |
| quad N=50 | 0.998 | 1.000 | 1.009 | 1.007 |
| drone N=50 | 0.997 | 0.983 | 0.995 | 0.999 |
| truck N=50 | 0.996 | 1.001 | 0.965 | 0.987 |

Ryzen 9 9950X3D (AVX-512, 8 lanes; 4 lanes per thread for drone at 8 threads), Windows, clang-cl: dispatch against a
build for AVX-512 (`/arch:AVX512`), car, quad and drone N=50 at 1 and 8 threads, same iterations. The ratios lay
between 0.92 and 1.11 and changed sides between repeated runs: that desktop's runs of under a second vary by about 7%,
so it shows parity within that, not better.

An earlier version gave the AVX-512 solver only F and DQ; drone at 8 threads (4 lanes per thread, 256-bit code) was
then 8-11% slower than the AVX-512 build in repeated runs, as without VL the compiler cannot use the AVX-512 forms of
256-bit instructions. With the full x86-64-v4 set that gap is gone.

## Cost

The lane solver is compiled three times as often; on the i9-12900K, `smf_batch_c` with the tests builds in 40-55 s at
8 jobs, and the stripped `libsmf_batch_c` is about 3 MB.

## Packages

`pyproject.toml` now builds `smf_batch` (`-DSMF_BUILD_BATCH=ON`) into every wheel, and the conda recipe builds it
too. In the layout of a Linux wheel (x86-64-v3) the Python tests pass, also with `SMF_BATCH_ISA=sse2`; on Windows
with clang-cl and an empty `SMF_MSVC_ARCH`, as the Windows wheels are built, they pass too, and the library picks
AVX-512. The block functions that `batch.compile` builds are cached per instruction set as well, so a cache shared by
machines of different processors keeps one library for each.
