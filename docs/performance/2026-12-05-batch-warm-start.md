# Warm starts of the batch solver on replans

Date: 2026-12-05
Code: `smf_batch` with `Problem::row_mult`, `x_lower_mult` and `x_upper_mult`, measured with `bench_batch_planners --change` and `--warm`
Machines: the two of `2026-12-04-batch-solver.md` (Ryzen 9 9950X3D with AVX-512, i9-12900K with AVX2)

## Summary

A robot that has moved plans again, and the plan it has is a good start for the new one. `smf_batch` can now start a problem from the solution and the multipliers of a similar one. On 14 sets of such replans of four robot planners, one core, it solved this many times the replans per second of IPOPT with smf, which was warm-started too and had the best of four barrier values for each set. Geometric means over the sets, the lowest set in parentheses:

| | Against warm IPOPT | Without IPOPT's set-up per call | Against a cold start of `smf_batch` |
|---|---:|---:|---:|
| Ryzen 9 9950X3D, AVX-512 | 5.7x (2.5x) | 4.2x (2.0x) | 5.2x (2.6x) |
| i9-12900K, AVX2 | 4.1x (2.2x) | 3.1x (1.9x) | 5.7x (2.8x) |

One replan at a time, in one lane, took 2.7 times less time than with IPOPT on the Ryzen and 2.4 times less on the 12900K (geometric means over the seven sets with N = 50).

All 672 replans that were compared reached the tolerance of 1e-8 on both machines, and none needed a cold start. Their objectives were the same as those of warm IPOPT for 656, lower for 4 and higher for 12.

## What a warm start does

The caller gives the old solution as `start` and its multipliers (`Result::row_mult`, `x_lower_mult` and `x_upper_mult`) in the `Problem`. The solver then:

- moves the start only by 1e-6 times max(1, |bound|), and at most by 1e-6 times the distance between two bounds, to get inside the bounds, where a cold start uses 1e-2;
- takes the multipliers, at least 1e-6, instead of computing least-squares multipliers; the slacks of the rows get theirs from the row multipliers;
- begins with the barrier parameter 1e-7 instead of 0.1.

These are IPOPT's `warm_start_bound_push`, `warm_start_bound_frac`, `warm_start_mult_bound_push` and `mu_init`, with values chosen on these replans. The best barrier value to begin with depends on how far the solution has moved. On 30 sets of replans (the 14 kinds below, the same changes of 0.3% and 5% for N = 50, and obstacle changes of the quadrotor and the truck), with 128 replans each, the best fixed value of a set ranged from 1e-7 (the car, the drones, small changes of the state) to 1e-3 (the truck and the quadrotor after a step along the plan). Any one fixed value needed 1.63 times or more the iterations of the best value of each set, as a geometric mean over the sets.

So a warm start that has not converged after 20 iterations begins again from the same point with 1e-4, and after 40 more with 1e-3; the iterations of every try count. Computed from the runs with fixed values, this needs 1.29 times the iterations of the best fixed value of each set (2.0 times for the worst set). If the last try fails as well, the second attempt (`Options::attempts`) is a cold start from near `start`. `Stats::warm_retries` counts the new beginnings.

Problems without multipliers are solved as before, bit for bit.

## The replans

`bench_batch_planners --change` makes them from the problems of the cold measurements (N = 50 and 100, seeds from 1000 on): it solves each problem, changes it and keeps the old solution. The changes, with a size of 1.5%:

- **state**: every component of the initial state moves by up to 1.5% of its range over the old plan.
- **advance**: the robot has followed the old plan for one interval. The old solution is resampled on the time that is left: the quadrotor and the truck, which choose their final time, start from 1 - 1/N times the old one, and the time step of the drones shrinks by 1/N. The initial state and the obstacles then move as for `state` and `obstacles`.
- **obstacles**: every obstacle coordinate moves by up to 0.015 m. The car is a periodic lap without an initial state, so it only has this change, with the side offsets of its four obstacles moving by up to 1.5% of the half width of the track.

How they were solved:

- **smf_batch:** default options, the library chooses the lanes. 128 replans per set, best of 3 runs for the warm start, one run for the cold start. The time includes the analysis.
- **IPOPT:** `warm_start_init_point yes`, its warm start pushes and fractions at 1e-6, and `mu_init` 1e-3, 1e-4, 1e-6 and 1e-7, with the MA97 plugin of the same build, `SMF_SLACK_ELIM=auto`, and `SMF_IPM_SCALAR` on for the car and the drones. 48 replans per set and value, one run each; the value with the most replans per second counts (among those with the fewest failures).
- **IPOPT's set-up:** every call of IPOPT has a cost that does not depend on the iterations: its own set-up, and the analysis of the linear solver, which it repeats for every problem. A straight line through the time of each replan against its iterations, over the four values of `mu_init`, gives that cost. "Without IPOPT's set-up" subtracts it.
- One core, pinned, `OMP_NUM_THREADS=1` and the same for the BLAS library.

## Replans per second

Ryzen 9 9950X3D (AVX-512):

| Set | Warm smf_batch, replans/s | Iterations | Cold smf_batch | Warm IPOPT | Iterations | Its best mu_init | Ratio | Without IPOPT's set-up | Warm against cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| quadrotor 50, state | 628 | 9.6 | 34.7 | 81.8 | 9.3 | 1e-7 | 7.7x | 5.5x | 18.1x |
| quadrotor 50, advance | 137 | 36.0 | 52.8 | 46.4 | 21.9 | 1e-3 | 2.9x | 2.8x | 2.6x |
| truck 50, state | 79.5 | 19.6 | 11.6 | 31.8 | 13.0 | 1e-4 | 2.5x | 2.0x | 6.8x |
| truck 50, advance | 42.2 | 33.1 | 12.1 | 17.0 | 30.8 | 1e-3 | 2.5x | 2.5x | 3.5x |
| drones 50, state | 312 | 7.6 | 107 | 23.4 | 7.0 | 1e-7 | 13.3x | 6.6x | 2.9x |
| drones 50, advance | 252 | 8.7 | 89.2 | 20.0 | 9.1 | 1e-7 | 12.6x | 6.6x | 2.8x |
| car 50, obstacles | 596 | 7.2 | 129 | 59.3 | 7.2 | 1e-7 | 10.1x | 5.5x | 4.6x |
| quadrotor 100, state | 161 | 14.7 | 15.7 | 27.7 | 15.6 | 1e-6 | 5.8x | 4.9x | 10.2x |
| quadrotor 100, advance | 70.9 | 33.3 | 19.4 | 21.5 | 22.7 | 1e-4 | 3.3x | 3.1x | 3.7x |
| truck 100, state | 42.1 | 20.4 | 2.69 | 16.2 | 14.2 | 1e-4 | 2.6x | 2.0x | 15.7x |
| truck 100, advance | 33.6 | 22.6 | 3.97 | 11.3 | 22.0 | 1e-4 | 3.0x | 2.4x | 8.5x |
| drones 100, state | 101 | 9.7 | 33.5 | 9.95 | 11.1 | 1e-7 | 10.2x | 7.9x | 3.0x |
| drones 100, advance | 111 | 9.2 | 34.3 | 9.70 | 11.8 | 1e-7 | 11.4x | 8.9x | 3.2x |
| car 100, obstacles | 282 | 8.2 | 52.4 | 28.8 | 8.5 | 1e-7 | 9.8x | 5.8x | 5.4x |
| **Geometric mean** | | | | | | | **5.7x** | **4.2x** | **5.2x** |

i9-12900K (AVX2):

| Set | Warm smf_batch, replans/s | Iterations | Cold smf_batch | Warm IPOPT | Iterations | Its best mu_init | Ratio | Without IPOPT's set-up | Warm against cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| quadrotor 50, state | 476 | 9.6 | 27.8 | 94.7 | 9.3 | 1e-7 | 5.0x | 3.9x | 17.1x |
| quadrotor 50, advance | 110 | 36.0 | 34.5 | 50.0 | 21.9 | 1e-3 | 2.2x | 2.1x | 3.2x |
| truck 50, state | 82.5 | 19.6 | 10.6 | 35.1 | 13.0 | 1e-4 | 2.3x | 1.9x | 7.8x |
| truck 50, advance | 40.5 | 33.2 | 10.4 | 18.5 | 30.8 | 1e-3 | 2.2x | 2.2x | 3.9x |
| drones 50, state | 164 | 7.6 | 54.5 | 22.1 | 6.9 | 1e-7 | 7.4x | 3.8x | 3.0x |
| drones 50, advance | 145 | 8.7 | 52.8 | 17.8 | 9.3 | 1e-7 | 8.2x | 4.5x | 2.8x |
| car 50, obstacles | 361 | 7.2 | 73.5 | 59.1 | 7.2 | 1e-7 | 6.1x | 3.5x | 4.9x |
| quadrotor 100, state | 141 | 14.7 | 12.7 | 30.3 | 15.6 | 1e-6 | 4.7x | 4.1x | 11.1x |
| quadrotor 100, advance | 52.3 | 33.3 | 12.6 | 22.7 | 22.7 | 1e-4 | 2.3x | 2.3x | 4.2x |
| truck 100, state | 39.7 | 20.4 | 2.54 | 16.6 | 14.2 | 1e-4 | 2.4x | 1.9x | 15.6x |
| truck 100, advance | 29.4 | 22.7 | 2.88 | 10.8 | 22.7 | 1e-4 | 2.7x | 2.3x | 10.2x |
| drones 100, state | 57.3 | 9.7 | 17.0 | 8.47 | 11.2 | 1e-7 | 6.8x | 5.3x | 3.4x |
| drones 100, advance | 61.6 | 9.2 | 17.7 | 8.34 | 11.8 | 1e-7 | 7.4x | 6.0x | 3.5x |
| car 100, obstacles | 167 | 8.2 | 28.1 | 29.2 | 8.4 | 1e-7 | 5.7x | 3.6x | 6.0x |
| **Geometric mean** | | | | | | | **4.1x** | **3.1x** | **5.7x** |

Iterations are per replan. Both solvers needed about the same number where the barrier value 1e-7 suits the change: the car, the drones, and the quadrotor's state changes, with 7 to 15 iterations. The truck and the quadrotor after a step along the plan gain least. Their old solution is further from the new one, so many replans need the second or third try, and IPOPT with the best fixed value for the set needs fewer iterations (22 against 36 for quadrotor 50, advance). There `smf_batch` is faster only because its iterations are cheaper.

"Without IPOPT's set-up" is an estimate from a straight line. It ranged from about 0 (truck 50, advance) to 25 ms per call (the drones).

## One replan at a time

A robot that plans again usually has one problem, not a batch. With `--single`, `smf_batch` solves one replan after the other in one lane, each timed without the analysis, which is done once for all. Milliseconds per replan, N = 50:

| Set | Ryzen: smf_batch mean | median | 95th percentile | IPOPT mean | ratio of means | 12900K: smf_batch mean | median | 95th percentile | IPOPT mean | ratio of means |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| quadrotor 50, state | 4.09 | 2.53 | 16.0 | 12.2 | 3.0x | 3.90 | 2.42 | 15.1 | 10.6 | 2.7x |
| quadrotor 50, advance | 16.9 | 18.0 | 35.3 | 21.5 | 1.3x | 16.1 | 17.1 | 33.2 | 20.0 | 1.2x |
| truck 50, state | 14.7 | 6.04 | 41.3 | 31.5 | 2.1x | 14.7 | 6.01 | 41.0 | 28.4 | 1.9x |
| truck 50, advance | 33.3 | 33.1 | 73.3 | 58.8 | 1.8x | 33.0 | 32.6 | 74.1 | 54.1 | 1.6x |
| drones 50, state | 10.4 | 9.36 | 15.7 | 42.8 | 4.1x | 13.1 | 11.8 | 19.7 | 45.4 | 3.5x |
| drones 50, advance | 12.2 | 11.9 | 14.7 | 50.0 | 4.1x | 15.4 | 15.1 | 18.4 | 56.2 | 3.7x |
| car 50, obstacles | 4.32 | 3.81 | 6.9 | 16.9 | 3.9x | 4.47 | 3.93 | 7.4 | 16.9 | 3.8x |
| **Geometric mean** | | | | | **2.7x** | | | | | **2.4x** |

48 replans per set, one run; IPOPT with its best `mu_init` for the set, including its set-up. A batch of replans is cheaper per replan than one at a time, because one lane leaves most of the SIMD width unused: on the Ryzen, 1.7 ms against 4.3 ms per replan of the car, 3.2 against 10.4 for the drones. The 95th percentile is several times the median for the quadrotor and the truck, where some replans need the second or third try.

## Solutions

The first 48 replans of every set, 672 in all, were solved warm with `smf_batch` (4 threads), cold with `smf_batch`, and warm with IPOPT at its best `mu_init` for the set. Every warm replan of `smf_batch` reached the tolerance of 1e-8 on both machines, none needed the cold second attempt, and the largest violation of a bound or a constraint was 1.0e-7. IPOPT solved all of them too.

Objectives of the warm `smf_batch` (the same: within 1e-4, relative):

| Against | Same | Lower | Higher |
|---|---:|---:|---:|
| warm IPOPT (both machines) | 656 | 4 | 12 |
| cold `smf_batch`, Ryzen | 504 | 82 | 86 |
| cold `smf_batch`, 12900K | 502 | 88 | 82 |

The car and the drones gave the same objective in all three for every replan. The differences from warm IPOPT are on the quadrotor, and on truck 100 after a step along the plan. The differences from the cold start are larger, because the quadrotor and the truck have many local optima: the warm start stays near the old plan, the cold one starts from the planner's own initial guess and often ends in another optimum. Neither is better on balance.

## Limits

- One size of change (1.5%) was measured for the tables. The choice of the barrier values used 0.3% and 5% as well.
- IPOPT had the best of four barrier values for each set, `smf_batch` one rule for all. IPOPT's other options were its defaults, except for the warm start pushes and fractions (1e-6, as in `smf_batch`).
- Part of IPOPT's set-up per call is the analysis of the linear solver, repeated for every problem.
- A warm start stays near the old plan, which can be a different local optimum than the one a cold start finds (the quadrotor and the truck).
- Only one core was measured. On several cores the cache limits both, as in `2026-12-04-batch-solver.md`.

## How to repeat it

```bash
python benchmarks/robotics/batch_planners.py data quad_50.bin quad 50 128 1000
bench_batch_planners quad_50.bin --change state --size 0.015 --out quad_50_state.bin       # or advance, obstacles
bench_batch_planners quad_50_state.bin --warm --count 128 --reps 3                         # warm smf_batch
bench_batch_planners quad_50_state.bin --count 128                                         # cold smf_batch
bench_batch_planners quad_50_state.bin --warm --single --lanes 1 --count 48 --reps 3       # one at a time
SMF_SLACK_ELIM=auto bench_batch_planners quad_50_state.bin --solver ipopt --hsllib <smf_ma97 library> --warm \
    --ipopt-mu 1e-4 --count 48 --csv ipopt.csv                                             # SMF_IPM_SCALAR=1 for car, drones
```
