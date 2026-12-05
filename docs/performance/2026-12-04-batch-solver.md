# Batch solver against IPOPT on planner batches

Date: 2026-12-05
Code: `smf_batch` (`SMF_BUILD_BATCH=ON`), measured with `bench_batch_planners`
Machines:

- AMD Ryzen 9 9950X3D: 16 cores, 96 MB of L3 cache for eight of them and 32 MB for the other eight. Windows 11, MSVC 2022, AVX-512.
- Intel i9-12900K: 8 P-cores and 8 E-cores, 30 MB of L3 cache for all. Ubuntu 26.04, GCC 15.2, `x86-64-v3` (AVX2).

## Summary

`smf_batch` solves many nonlinear programs of one structure at a time, with one problem in each SIMD lane. On batches of robot planning problems it solved, as a geometric mean over eight sets, this many times the problems per second of IPOPT with smf as its linear solver:

| Cores | Ryzen, AVX-512 (lowest set) | i9-12900K, AVX2 (lowest set) |
|---:|---:|---:|
| 1 | 6.4x (5.4x) | 4.3x (3.1x) |
| 8 | 5.4x (3.3x) | 3.9x (2.6x) |
| 16 | 4.6x (3.1x) | 4.1x (2.0x) |

It solved all 4,096 problems on both machines. Eight cores solve 6.0 times as many problems per second as one on the Ryzen and 5.8 times on the 12900K, 16 cores 8.5 and 6.8 times; memory limits it.

## What was measured

Four planners of the robotics suite (`benchmarks/robotics/`), each with N = 50 and N = 100 intervals and 512 instances (seeds 1000 to 1511). The instances of a set have the same structure and differ in their obstacles, curvature, start or goal.

| Set | Variables | Rows | Unknowns of the condensed system | Factor entries | MB per lane | Median iterations |
|---|---:|---:|---:|---:|---:|---:|
| car 50 (`p_car_track`) | 1,507 | 1,419 | 2,914 | 61,341 | 0.9 | 36 |
| quadrotor 50 (`p_quad_forest`) | 813 | 1,776 | 1,398 | 21,242 | 0.5 | 102 |
| drones 50 (`p_drone_swap`) | 2,436 | 2,094 | 4,191 | 133,286 | 1.8 | 26 |
| truck 50 (`p_truck_trailer`) | 407 | 9,106 | 707 | 7,179 | 1.3 | 278 |
| car 100 | 3,007 | 2,831 | 5,814 | 123,091 | 1.8 | 42 |
| quadrotor 100 | 1,613 | 3,576 | 2,798 | 42,967 | 1.1 | 132 |
| drones 100 | 4,836 | 4,194 | 8,391 | 274,419 | 3.6 | 31 |
| truck 100 | 807 | 18,206 | 1,407 | 14,429 | 2.6 | 534 |

- **smf_batch:** default options (tolerance 1e-8). The library chooses the number of lanes.
- **IPOPT:** default options and the MA97 plugin of the same build, with `SMF_SLACK_ELIM=auto`. On one core every set ran with `SMF_IPM_SCALAR` off and on, and the faster run counts. On several cores it was on for the car and the drones, and off for the quadrotor and the truck, where it makes little difference. Several cores run one process each, and their problems per second are added up.
- **Both** call the same compiled functions, so no CasADi interpreter is in the times. The time of `smf_batch` includes its analysis.
- Threads and processes were pinned to one hardware thread per core. 16 cores of the 12900K are its 8 P-cores and its 8 E-cores.
- One core: the first 64 problems of each set, best of 3 for `smf_batch`, one run for IPOPT. 8 and 16 cores: all 512, one run.

## Problems per second against IPOPT

Ryzen 9 9950X3D (AVX-512):

| Set | 1 core: batch | IPOPT | ratio | 8 cores: batch | IPOPT | ratio | 16 cores: batch | IPOPT | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| car 50 | 143 | 22.7 | 6.3x | 962 | 164 | 5.9x | 1304 | 307 | 4.3x |
| quadrotor 50 | 54.9 | 8.5 | 6.5x | 367 | 68.6 | 5.4x | 496 | 130 | 3.8x |
| drones 50 | 119 | 13.3 | 8.9x | 660 | 100 | 6.6x | 891 | 182 | 4.9x |
| truck 50 | 13.1 | 2.0 | 6.4x | 89.7 | 13.5 | 6.6x | 120 | 19.2 | 6.3x |
| car 100 | 52.8 | 9.7 | 5.5x | 312 | 68.2 | 4.6x | 410 | 122 | 3.4x |
| quadrotor 100 | 20.1 | 3.5 | 5.8x | 144 | 28.2 | 5.1x | 209 | 48.1 | 4.3x |
| drones 100 | 36.2 | 5.6 | 6.5x | 130 | 39.3 | 3.3x | 206 | 66.7 | 3.1x |
| truck 100 | 2.7 | 0.5 | 5.4x | 15.5 | 2.3 | 6.7x | 23.8 | 2.6 | 9.1x |
| **Geometric mean** | | | **6.4x** | | | **5.4x** | | | **4.6x** |

i9-12900K (AVX2):

| Set | 1 core: batch | IPOPT | ratio | 8 cores: batch | IPOPT | ratio | 16 cores: batch | IPOPT | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| car 50 | 77.8 | 23.2 | 3.3x | 530 | 159 | 3.3x | 605 | 213 | 2.8x |
| quadrotor 50 | 36.1 | 7.9 | 4.6x | 279 | 64.2 | 4.3x | 306 | 78.5 | 3.9x |
| drones 50 | 55.3 | 12.5 | 4.4x | 287 | 87.5 | 3.3x | 318 | 120 | 2.7x |
| truck 50 | 10.8 | 2.0 | 5.4x | 61.2 | 8.4 | 7.3x | 68.4 | 7.4 | 9.2x |
| car 100 | 30.3 | 9.9 | 3.1x | 161 | 61.8 | 2.6x | 176 | 70.8 | 2.5x |
| quadrotor 100 | 13.4 | 3.6 | 3.7x | 83.1 | 22.5 | 3.7x | 114 | 22.8 | 5.0x |
| drones 100 | 18.6 | 4.8 | 3.9x | 80.0 | 31.4 | 2.6x | 81.8 | 40.6 | 2.0x |
| truck 100 | 2.7 | 0.35 | 7.7x | 9.3 | 1.5 | 6.3x | 15.1 | 1.4 | 10.8x |
| **Geometric mean** | | | **4.3x** | | | **3.9x** | | | **4.1x** |

IPOPT did not solve every problem: 8 of truck 100 failed on the Ryzen, and 5 of truck 100, 1 of truck 50 and 3 of quadrotor 50 on the 12900K. They count as solved in its problems per second.

## Cores and lanes

All 512 problems of each set, problems per second. The number of lanes per thread that the library chose is in parentheses.

Ryzen 9 9950X3D:

| Set | 1 core | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| car 50 | 141 (8) | 282 (8) | 543 (8) | 962 (8) | 1304 (4) |
| quadrotor 50 | 50.1 (8) | 98.4 (8) | 194 (8) | 367 (8) | 496 (8) |
| drones 50 | 121 (8) | 237 (8) | 458 (8) | 660 (4) | 891 (4) |
| truck 50 | 12.5 (8) | 24.2 (8) | 45.8 (8) | 89.7 (4) | 120 (4) |
| car 100 | 54.1 (8) | 106 (8) | 202 (8) | 312 (4) | 410 (4) |
| quadrotor 100 | 21.7 (8) | 43.2 (8) | 83.2 (8) | 144 (8) | 209 (4) |
| drones 100 | 34.0 (8) | 70.0 (8) | 111 (4) | 130 (2) | 206 (2) |
| truck 100 | 2.6 (8) | 5.0 (8) | 11.6 (4) | 15.5 (4) | 23.8 (2) |
| **Speed-up, geometric mean** | 1.0x | 2.0x | 3.8x | 6.0x | 8.5x |

i9-12900K:

| Set | 1 core | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| car 50 | 74.2 (4) | 148 (4) | 294 (4) | 530 (4) | 605 (2) |
| quadrotor 50 | 36.0 (4) | 70.6 (4) | 144 (4) | 279 (4) | 306 (2) |
| drones 50 | 55.2 (4) | 110 (4) | 192 (4) | 287 (2) | 318 (2) |
| truck 50 | 9.5 (4) | 18.7 (4) | 34.3 (4) | 61.2 (2) | 68.4 (2) |
| car 100 | 28.7 (4) | 59.6 (4) | 98.3 (4) | 161 (2) | 176 (2) |
| quadrotor 100 | 13.6 (4) | 27.3 (4) | 55.3 (4) | 83.1 (2) | 114 (2) |
| drones 100 | 17.5 (4) | 30.3 (4) | 50.1 (2) | 80.0 (2) | 81.8 (1) |
| truck 100 | 2.2 (4) | 3.8 (4) | 7.3 (2) | 9.3 (2) | 15.1 (1) |
| **Speed-up, geometric mean** | 1.0x | 1.9x | 3.6x | 5.8x | 6.8x |

A thread goes through all numbers of its lanes in every round: the matrices, the factor and the vectors. With 8 lanes, these are 4 MB (quadrotor 50) to 29 MB (drones 100). As soon as they do not fit into the thread's share of the last-level cache, the cores wait for memory, and more lanes make it slower. Examples, in problems per second:

| | 8 lanes | 4 lanes | 2 lanes | 1 lane |
|---|---:|---:|---:|---:|
| Ryzen, car 50, 8 cores | 955 | 826 | 504 | |
| Ryzen, car 50, 16 cores | 984 | 1,292 | 917 | |
| Ryzen, truck 50, 8 cores | 57.6 | 94.2 | 67.3 | |
| Ryzen, truck 50, 16 cores | 41.5 | 129 | 119 | |
| 12900K, car 50, 16 cores | | 384 | 592 | 402 |
| 12900K, truck 50, 16 cores | | 19.3 | 62.6 | 56.3 |

So the library takes the most lanes whose numbers fit into the thread's share of the cache. Two lanes may need twice that share, because they do nearly twice the work of one, and eight have to leave a quarter of it free, because they gain the least over four. The limits were set with these measurements. Over all sets and 4, 8 and 16 cores, the choice was the fastest one in 21 of 24 cases on the Ryzen (1.7% slower than the best on average, 19% at worst) and in 20 of 24 on the 12900K (0.7% and 6%). `Options::lanes` overrides it.

For the same reason the solver keeps few numbers per lane. The factorization assembles each front directly from the Hessian, the Jacobian and the diagonals, without a copy of the condensed matrix. Fronts with up to four pivots and no children have no Schur complement of their own. Whatever one operation gives from other numbers, such as the distances to the bounds, is computed where it is needed.

## Solutions

The first 128 problems of each set were solved with both (Ryzen). On the 1,021 that IPOPT also solved, the objective of `smf_batch` was the same for 854 (within 1e-4, relative), lower for 93 and higher for 74. All differences are on the quadrotor and the truck, which have many local optima: any change in rounding can lead to another one. The car and the drones gave the same objective for every problem.

Of the 4,096 problems, 4,095 reached the tolerance of 1e-8 and one IPOPT's acceptable level. The largest violation of a bound or a constraint was 1.1e-7. 14 problems needed a second start or were raced by an idle lane.

## Limits

- These are four planners from one suite. Other problem classes were not measured.
- These are cold starts. Replanning from the last solution is measured in `2026-12-05-batch-warm-start.md`.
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
