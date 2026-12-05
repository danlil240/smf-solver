# smf_batch with a time limit per solve (2026-12-05)

A robot that replans on a clock needs each plan by a deadline. Without a bound, the loops of
`2026-12-05-batch-mpc.md` had a few replans of the quadrotor and the truck that took seconds, with either solver.
`Options::max_seconds` now bounds the wall time of one call of `BatchSolver::solve`. When it has passed, every problem
still running stops after its current iteration, at its last accepted point, with `Status::TimeLimit` (or
`Status::Acceptable` at the last point of the acceptable level, if it got there). Problems not begun come back as they
came: their start, the multipliers of their warm start, no iterations. No restart or race begins after the deadline.
The C ABI has it as `smf_batch_options_t::max_seconds` and `SMF_BATCH_TIME_LIMIT`, Python as
`Solver(max_seconds=...)` and the status `"time_limit"`.

The same loops, with a limit on every replan: i9-12900K (AVX2, 4 lanes), one core, Linux, GCC 15, OpenBLAS; IPOPT
3.14 with smf's MA97 plugin from the same build, its `max_wall_time` set to the same limit, and for each set the
`mu_init` with which it did best in the loop without a limit (`SMF_SLACK_ELIM=auto`, `SMF_IPM_SCALAR` on for the car
and the drones). A robot whose replan misses the limit follows its old plan, as one whose replan fails. First plans
(cold) have no limit.

## Results

400 replans per set and limit (16 robots x 25 steps at N = 50, 8 x 50 at N = 100). Missed: replans that did not
finish in time (for IPOPT, a few that failed otherwise are added: 1 in quad 50 at 50 ms, 2 at 100 ms, 3 in quad 100
at 200 ms). Longest run: the most replans in a row that one robot missed.

| set | limit | smf_batch mean / 95th / max (ms) | missed | robots with a miss | longest run | IPOPT mean / 95th / max (ms) | missed | robots with a miss | longest run |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|
| car 50 | 10 ms | 4.7 / 7.0 / 11.3 | 10 | 2 of 16 | 8 | 11.1 / 11.9 / 14.2 | 397 | 16 | 25 |
| drone 50 | 20 ms | 12.8 / 16.5 / 20.1 | 0 | 0 | 0 | 23.7 / 27.0 / 31.3 | 400 | 16 | 25 |
| car 100 | 20 ms | 11.0 / 17.1 / 21.1 | 1 | 1 of 8 | 1 | 22.2 / 24.9 / 27.3 | 399 | 8 | 50 |
| drone 100 | 50 ms | 31.5 / 41.9 / 50.2 | 1 | 1 of 8 | 1 | 56.7 / 58.4 / 71.4 | 400 | 8 | 50 |
| quadrotor 50 | 50 ms | 16.7 / 50.1 / 50.7 | 32 | 10 of 16 | 5 | 29.5 / 51.3 / 51.8 | 110 | 13 | 24 |
| quadrotor 50 | 100 ms | 17.6 / 64.2 / 100.5 | 10 | 5 of 16 | 3 | 31.1 / 100.7 / 101.6 | 25 | 9 | 6 |
| truck 50 | 50 ms | 22.1 / 50.5 / 51.8 | 44 | 13 of 16 | 4 | 25.3 / 52.3 / 53.9 | 43 | 14 | 5 |
| truck 50 | 100 ms | 23.5 / 100.1 / 101.9 | 22 | 10 of 16 | 4 | 27.9 / 101.7 / 103.9 | 36 | 13 | 4 |
| quadrotor 100 | 100 ms | 37.4 / 100.6 / 101.5 | 56 | 5 of 8 | 19 | 44.0 / 101.9 / 104.4 | 58 | 6 | 20 |
| quadrotor 100 | 200 ms | 42.3 / 200.3 / 200.9 | 22 | 4 of 8 | 3 | 59.0 / 201.7 / 203.4 | 45 | 6 | 20 |
| truck 100 | 100 ms | 37.0 / 100.4 / 102.2 | 27 | 7 of 8 | 5 | 48.3 / 102.0 / 106.3 | 26 | 7 | 5 |
| truck 100 | 200 ms | 42.5 / 200.3 / 201.7 | 24 | 7 of 8 | 5 | 96.0 / 203.9 / 213.1 | 26 | 7 | 5 |

- **The limit holds.** `smf_batch` returned at most 2.3 ms after the limit (one iteration). IPOPT overshot by up to
  13 ms at 200 ms and 21 ms on the drones at 50 ms, where one of its iterations is long.
- **Car and drones:** at limits of 10-50 ms, `smf_batch` missed 12 of 1,600 replans (10 of them by one car robot
  at 10 ms) and IPOPT 1,596: on these limits it needs 15-97 ms per replan on average.
- **Quadrotor and truck:** the limit turns the tails of seconds into replans that are skipped: 10-56 of 400 with
  `smf_batch`. Without a limit the same loops had 5-10 failed replans per set, but some took 0.4-8.6 s
  (`2026-12-05-batch-mpc.md`). At equal limits `smf_batch` missed fewer replans than IPOPT on the quadrotor (32 vs
  110, 10 vs 25, 22 vs 45; 56 vs 58 at 100 ms, N = 100) and on the truck at N = 50 and 100 ms (22 vs 36); about as
  many on the truck otherwise (44 vs 43, 27 vs 26, 24 vs 26).
- **Misses come in short runs, mostly.** Most are single replans or two in a row. One quadrotor robot at N = 100 and
  100 ms missed 19 in a row (IPOPT 20): once its plan is old, its replans start further from their solution and miss
  again. At 200 ms its longest run was 3 with `smf_batch` and still 20 with IPOPT.
- **The point a late replan stops at is no plan.** On the quadrotor and the truck the median of its largest violation
  was 0.02-0.1 per set; at most 2 of a set's misses were feasible to 1e-6 with `smf_batch` (6 with IPOPT). Keeping
  the old plan is the better choice there.

## Limits

- One core, one size of change (1.5%), the shrinking horizon of `2026-12-05-batch-mpc.md`. The loop does not
  simulate what a robot does with an old plan; a skipped replan only means its next replan starts from that plan.
- Each solver follows its own plans, so after a miss the solvers solve different problems; compare counts, not single
  replans.
- The time is checked between iterations. A solve whose single iteration takes longer than the limit (large
  problems, many lanes on one thread) returns that much later.

## How to repeat it

```bash
bench_batch_planners quad_50.bin --mpc 25 --count 16 --max-seconds 0.05 --csv loop.csv           # smf_batch
bench_batch_planners quad_50.bin --mpc 25 --count 16 --max-seconds 0.05 --solver ipopt \
    --hsllib libsmf_ma97.so --ipopt-mu 1e-7                                                       # IPOPT + smf
```

Pin each run to its own core, with one thread for OpenMP and the BLAS library. The CSV has one line per replan
(status 3: out of time).
