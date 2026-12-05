# smf_batch from Python (2026-12-05)

`smf_solver.batch` solves the batches of `bench_batch_planners` as fast as the C++ program does: the time it spends in
Python is 3-26 ms per batch of 512 problems, at most 0.6% of the batch. With the same compiler flags for the blocks, its
results are those of C++: the same iterations on every set checked.

i9-12900K (AVX2, 4 lanes), Linux, GCC 15, smf built with `-march=native`. C++: `bench_batch_planners`; Python:
`benchmarks/robotics/batch_python.py` on the same data files. Both times include the analysis. One thread is pinned to
one core, eight threads to eight P-cores, one per core.

## Cold starts, 512 problems per set (best of 5)

| set | 1 thread C++ | 1 thread Python | ratio | 8 threads C++ | 8 threads Python | ratio | Python's own time |
|---|---:|---:|---:|---:|---:|---:|---:|
| car N=50 | 6.87 s | 6.38 s | 0.93 | 0.960 s | 0.967 s | 1.01 | 5-7 ms |
| car N=100 | 17.71 s | 16.50 s | 0.93 | 3.163 s | 3.164 s | 1.00 | 7-16 ms |
| drone N=50 | 9.26 s | 9.22 s | 1.00 | 1.741 s | 1.761 s | 1.01 | 6-11 ms |
| drone N=100 | 28.36 s | 26.78 s | 0.94 | 6.332 s | 6.473 s | 1.02 | 12-26 ms |
| quad N=50 | 14.07 s | 13.80 s | 0.98 | 1.804 s | 2.003 s | 1.11 | 3-6 ms |
| quad N=100 | 37.65 s | 38.39 s | 1.02 | 6.203 s | 6.436 s | 1.04 | 5-9 ms |

"Python's own time" is the wall time of `Solver.solve` minus the solver's own (`Results.stats["seconds"]`): building the
pointer arrays and the result arrays (mostly filling them with NaN first). The ratios differ from 1 because the
iteration counts do, by up to 1.3% (car N=50: 19,698 in C++, 19,660 in Python). `batch.compile` builds blocks with
`-ffp-contract=off`, so that a result does not depend on the number of lanes; GCC contracts multiplications and
additions by default in C++, and `bench_batch_planners` was built so. The truck sets were not timed (one batch of 512
takes 4 minutes on one core).

## The same flags, the same results

With `batch.compile(..., flags=["-O3", "-march=native"])`, the flags of the C++ program, 128 problems, 8 threads, 4
lanes, no races:

| set | C++ | Python | iterations (both) |
|---|---:|---:|---:|
| car N=50 | 0.331 s | 0.339 s | 4,815 |
| quad N=50 | 0.514 s | 0.513 s | 13,711 |
| drone N=50 | 0.462 s | 0.476 s | 3,413 |

## Warm starts, 128 replans (best of 3)

| set | 1 thread C++ | 1 thread Python | 8 threads C++ | 8 threads Python | iterations C++ / Python |
|---|---:|---:|---:|---:|---:|
| car N=50, obstacles moved | 0.360 s | 0.359 s | 0.059 s | 0.061 s | 923 / 924 |
| drone N=50, state moved | 0.791 s | 0.787 s | 0.155 s | 0.159 s | 973 / 973 |

Python's own time per batch of replans: under 3 ms.

## Compiling the blocks

The first `batch.compile` of a planner's blocks (GCC 15, `-O3`): car 1.5 s, truck 1.9 s, drone 2.5 s, quad 3.3 s. The
library is then kept in the cache and loaded in about 0.01 s by every later run.
