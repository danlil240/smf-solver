# Batch solver against IPOPT on planner batches

Date: 2026-12-04
Code: `smf_batch` (`SMF_BUILD_BATCH=ON`), measured with `bench_batch_planners`
Machines:

- AMD Ryzen 9 9950X3D: 16 cores, 96 MB of L3 cache for eight of them and 32 MB for the other eight. Windows 11, MSVC 2022, AVX-512.
- Intel i9-12900K: 8 P-cores and 8 E-cores, 30 MB of L3 cache for all. Ubuntu 26.04, GCC 15.2, `x86-64-v3` (AVX2).

## Summary

`smf_batch` solves many nonlinear programs of one structure at a time, with one problem in each SIMD lane. On batches of robot planning problems it solved, as a geometric mean over eight sets, this many times the problems per second of IPOPT with smf as its linear solver:

| Cores | Ryzen, AVX-512 (lowest set) | i9-12900K, AVX2 (lowest set) |
|---:|---:|---:|
| 1 | 6.0x (5.0x) | 3.6x (2.7x) |
| 8 | 5.0x (3.2x) | 3.2x (1.7x) |
| 16 | 3.7x (2.4x) | 3.2x (1.7x) |

It solved all 4,096 problems on both machines. Up to 8 cores the throughput grows 5.9 times (Ryzen) and 5.3 times (12900K); beyond that, memory limits it.

## What was measured

Four planners of the robotics suite (`benchmarks/robotics/`), each with N = 50 and N = 100 intervals and 512 instances (seeds 1000 to 1511). The instances of a set have the same structure and differ in their obstacles, curvature, start or goal.

| Set | Variables | Rows | Unknowns of the condensed system | Factor entries | Median iterations |
|---|---:|---:|---:|---:|---:|
| car 50 (`p_car_track`) | 1,507 | 1,419 | 2,914 | 81,660 | 36 |
| quadrotor 50 (`p_quad_forest`) | 813 | 1,776 | 1,398 | 28,859 | 101 |
| drones 50 (`p_drone_swap`) | 2,436 | 2,094 | 4,191 | 167,609 | 26 |
| truck 50 (`p_truck_trailer`) | 407 | 9,106 | 707 | 8,642 | 279 |
| car 100 | 3,007 | 2,831 | 5,814 | 162,760 | 42 |
| quadrotor 100 | 1,613 | 3,576 | 2,798 | 58,159 | 129 |
| drones 100 | 4,836 | 4,194 | 8,391 | 341,709 | 31 |
| truck 100 | 807 | 18,206 | 1,407 | 17,242 | 533 |

- **smf_batch:** default options (tolerance 1e-8). The library chooses the number of lanes.
- **IPOPT:** default options and the MA97 plugin of the same build, with `SMF_SLACK_ELIM=auto`. On one core every set ran with `SMF_IPM_SCALAR` off and on, and the faster run counts. On several cores it was on for the car and the drones, and off for the quadrotor and the truck, where it makes little difference. Several cores run one process each, and their problems per second are added up.
- **Both** call the same compiled functions, so no CasADi interpreter is in the times. The time of `smf_batch` includes its analysis.
- Threads and processes were pinned to one hardware thread per core. 16 cores of the 12900K are its 8 P-cores and its 8 E-cores.
- One core: the first 64 problems of each set, best of 3 for `smf_batch`, one run for IPOPT. 8 and 16 cores: all 512, one run.

## Problems per second against IPOPT

Ryzen 9 9950X3D (AVX-512):

| Set | 1 core: batch | IPOPT | ratio | 8 cores: batch | IPOPT | ratio | 16 cores: batch | IPOPT | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| car 50 | 132 | 22.7 | 5.8x | 777 | 164 | 4.7x | 1062 | 307 | 3.5x |
| quadrotor 50 | 45.6 | 8.5 | 5.4x | 386 | 68.6 | 5.6x | 382 | 130 | 2.9x |
| drones 50 | 109 | 13.3 | 8.1x | 553 | 100 | 5.5x | 611 | 182 | 3.4x |
| truck 50 | 14.3 | 2.0 | 7.0x | 91.7 | 13.5 | 6.8x | 125 | 19.2 | 6.5x |
| car 100 | 48.1 | 9.7 | 5.0x | 283 | 68.2 | 4.1x | 328 | 122 | 2.7x |
| quadrotor 100 | 20.1 | 3.5 | 5.8x | 125 | 28.2 | 4.4x | 165 | 48.1 | 3.4x |
| drones 100 | 33.6 | 5.6 | 6.0x | 124 | 39.3 | 3.2x | 163 | 66.7 | 2.4x |
| truck 100 | 2.6 | 0.5 | 5.2x | 16.5 | 2.3 | 7.2x | 20.1 | 2.6 | 7.7x |
| **Geometric mean** | | | **6.0x** | | | **5.0x** | | | **3.7x** |

i9-12900K (AVX2):

| Set | 1 core: batch | IPOPT | ratio | 8 cores: batch | IPOPT | ratio | 16 cores: batch | IPOPT | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| car 50 | 70.4 | 22.8 | 3.1x | 405 | 159 | 2.5x | 480 | 213 | 2.3x |
| quadrotor 50 | 31.5 | 7.7 | 4.1x | 243 | 64.2 | 3.8x | 290 | 78.5 | 3.7x |
| drones 50 | 39.1 | 12.1 | 3.2x | 216 | 87.5 | 2.5x | 226 | 120 | 1.9x |
| truck 50 | 8.9 | 2.0 | 4.4x | 52.9 | 8.4 | 6.3x | 67.1 | 7.4 | 9.0x |
| car 100 | 27.0 | 9.9 | 2.7x | 122 | 61.8 | 2.0x | 147 | 70.8 | 2.1x |
| quadrotor 100 | 11.0 | 3.6 | 3.0x | 72.9 | 22.5 | 3.2x | 73.9 | 22.8 | 3.2x |
| drones 100 | 16.4 | 4.8 | 3.5x | 52.5 | 31.4 | 1.7x | 69.8 | 40.6 | 1.7x |
| truck 100 | 2.1 | 0.35 | 5.9x | 11.0 | 1.5 | 7.5x | 8.8 | 1.4 | 6.2x |
| **Geometric mean** | | | **3.6x** | | | **3.2x** | | | **3.2x** |

IPOPT did not solve every problem: 8 of truck 100 failed on the Ryzen, and 5 of truck 100, 1 of truck 50 and 3 of quadrotor 50 on the 12900K. They count as solved in its problems per second.

## Cores and lanes

All 512 problems of each set, problems per second. The number of lanes per thread that the library chose is in parentheses.

Ryzen 9 9950X3D:

| Set | 1 core | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| car 50 | 123 (8) | 257 (8) | 452 (8) | 777 (8) | 1062 (4) |
| quadrotor 50 | 54.6 (8) | 107 (8) | 208 (8) | 386 (8) | 382 (8) |
| drones 50 | 109 (8) | 214 (8) | 366 (8) | 553 (4) | 611 (2) |
| truck 50 | 11.9 (8) | 24.2 (8) | 42.7 (8) | 91.7 (4) | 125 (2) |
| car 100 | 46.6 (8) | 96.9 (8) | 169 (8) | 283 (4) | 328 (2) |
| quadrotor 100 | 20.6 (8) | 40.2 (8) | 76.7 (8) | 125 (4) | 165 (4) |
| drones 100 | 33.6 (8) | 59.7 (8) | 99.5 (4) | 124 (2) | 163 (2) |
| truck 100 | 2.6 (8) | 4.7 (8) | 11.2 (4) | 16.5 (2) | 20.1 (2) |
| **Speed-up, geometric mean** | 1.0x | 2.0x | 3.6x | 5.9x | 7.2x |

i9-12900K:

| Set | 1 core | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| car 50 | 66.6 (4) | 133 (4) | 257 (4) | 405 (2) | 480 (2) |
| quadrotor 50 | 32.6 (4) | 66.1 (4) | 129 (4) | 243 (4) | 290 (2) |
| drones 50 | 50.4 (4) | 94.1 (4) | 137 (2) | 216 (2) | 226 (1) |
| truck 50 | 9.1 (4) | 17.8 (4) | 30.4 (2) | 52.9 (2) | 67.1 (1) |
| car 100 | 26.1 (4) | 48.8 (4) | 77.2 (2) | 122 (2) | 147 (1) |
| quadrotor 100 | 11.8 (4) | 23.6 (4) | 42.3 (4) | 72.9 (2) | 73.9 (2) |
| drones 100 | 15.5 (4) | 24.3 (2) | 40.7 (2) | 52.5 (1) | 69.8 (1) |
| truck 100 | 2.0 (4) | 3.6 (2) | 6.2 (2) | 11.0 (1) | 8.8 (1) |
| **Speed-up, geometric mean** | 1.0x | 1.9x | 3.2x | 5.3x | 5.9x |

A thread goes through all numbers of its lanes in every round: the matrices, the factor and the vectors. With 8 lanes, a thread uses 10 MB (quadrotor 50) to 59 MB (truck 100). As soon as it does not fit into the thread's share of the last-level cache, the cores wait for memory, and more lanes make it slower. Examples, in problems per second:

| | 8 lanes | 4 lanes | 2 lanes | 1 lane |
|---|---:|---:|---:|---:|
| Ryzen, car 50, 8 cores | 760 | 794 | 515 | |
| Ryzen, car 50, 16 cores | 662 | 1,100 | 887 | |
| Ryzen, truck 50, 8 cores | 31.9 | 95.5 | 74.3 | |
| Ryzen, truck 50, 16 cores | 25.1 | 99.5 | 125 | |
| 12900K, car 50, 16 cores | | 221 | 482 | 394 |
| 12900K, truck 50, 16 cores | | 15.0 | 31.8 | 67.8 |

So the library takes the most lanes whose numbers fit into the thread's share of the cache, and two lanes until they need twice that share. The rule was set with these measurements. Over all sets and 1, 4, 8 and 16 cores, the choice was the fastest one in 28 of 32 cases on the Ryzen (1.5% slower than the best on average, 21% at worst) and in 29 of 32 on the 12900K (0.5% and 7%). `Options::lanes` overrides it.

## Solutions

The first 128 problems of each set were solved with both (Ryzen). On the 1,021 that IPOPT also solved, the objective of `smf_batch` was the same for 868 (within 1e-4, relative), lower for 78 and higher for 75. All differences are on the quadrotor and the truck, which have many local optima: any change in rounding can lead to another one. The car and the drones gave the same objective for every problem.

Of the 4,096 problems, 4,094 reached the tolerance of 1e-8 and 2 IPOPT's acceptable level. The largest violation of a bound or a constraint was 2.4e-7. 16 problems needed a second start or were raced by an idle lane.

## Limits

- These are four planners from one suite. Other problem classes were not measured.
- There is no warm start, so this says nothing about replanning from the last solution.
- The lanes need sparse problems: a factor with large dense fronts fills the cache with one problem already.
- The 12900K gains less than the Ryzen on one core as well. Its registers hold 4 numbers instead of 8.

## How to repeat it

```bash
cmake -S solver -B build -DSMF_BUILD_BATCH=ON -DSMF_BUILD_IPOPT_BENCHMARK=ON -DPython3_EXECUTABLE=<a Python 3 with CasADi and NumPy>
cmake --build build --config Release --target bench_batch_planners smf_ma97

python benchmarks/robotics/batch_planners.py data car_50.bin car 50 512 1000     # planner, N, problems, first seed
bench_batch_planners car_50.bin --count 64 --reps 3                              # one core
bench_batch_planners car_50.bin --threads 8                                      # add --lanes 4 to set the lanes
SMF_SLACK_ELIM=auto SMF_IPM_SCALAR=1 bench_batch_planners car_50.bin --solver ipopt --hsllib <smf_ma97 library> --count 64
```

For several cores with IPOPT, start one process per core with `--skip` and `--count`, and set `OMP_NUM_THREADS=1` (and the same for the BLAS library).
