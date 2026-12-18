# Failed replans of the batch solver and `Options::attempts`

Date: 2026-12-18
Code: `smf_batch` at main `5a13c53`, measured with `bench_batch_planners --mpc` and `--attempts 1` or `2`
Machine: i9-12900K with AVX2, one core per loop, one thread for OpenMP and BLAS

## Summary

After `2026-12-18-batch-warm-chain.md`, one replanning loop was still slower with `smf_batch` than with IPOPT: the
quadrotor at N = 100 with a receding horizon (0.87x of IPOPT's speed). Not because of the replans it solves: on the
361 replans that both solvers solved, `smf_batch` took 42.6 ms on average and IPOPT 51.3 ms. The difference is in the 39
replans that both solvers fail (the same robot and step for both). `smf_batch` took 542 ms on each of them, IPOPT
341 ms.

A failed replan is solved twice by default. `Options::attempts` is 2, and the second start of a warm start is a cold
start. In these loops a replan that fails from the last plan ends locally infeasible after its three warm tries, and
its cold start takes about as long again (about 295 iterations on the quadrotor). It rarely helps: of 145 failed warm
starts in eight loops of the quadrotor and the truck, the cold start solved 9, all in shrinking loops (8 of the truck,
1 of the quadrotor), and in the truck's at N = 100 the cold starts ran for about 1,850 iterations each. A robot that has to replan every few tens of milliseconds keeps its last plan in either
case.

With `attempts = 1` (Python: `attempts=1`), mean time per replan, IPOPT's time divided by `smf_batch`'s:

| set | loop | attempts = 2 | attempts = 1 |
|---|---|---:|---:|
| quadrotor 50 | receding | 1.08x | 1.68x |
| quadrotor 50 | shrinking | 1.85x | 2.04x |
| truck 50 | receding | 1.78x | 2.21x |
| truck 50 | shrinking | 2.05x | 2.24x |
| quadrotor 100 | receding | 0.87x | 1.18x |
| quadrotor 100 | shrinking | 1.15x | 1.29x |
| truck 100 | receding | 1.74x | 1.95x |
| truck 100 | shrinking | 1.30x | 2.03x |
| drones 100 | receding | 3.09x | 3.10x |
| drones 100 | shrinking | 3.31x | 3.31x |
| **geometric mean** | | **1.67x** | **2.00x** |

`smf_batch` is then faster than IPOPT in every loop. The cost is more failed replans in the truck's shrinking loops,
where the cold start had rescued some: 13 instead of 5 of 400 at N = 100 (IPOPT 5) and 9 instead of 4 at N = 50
(IPOPT 6); the quadrotor's shrinking loop at N = 100 fails 10 instead of 9 (IPOPT 8). Every other loop fails the same
replans.

The default stays 2: for a batch of independent problems, such as many start states of one planner, a second start
is cheap insurance. The documentation of `Options::attempts` now recommends 1 for loops that replan.

## Times

Milliseconds per replan, solved or not, best of two runs by the mean (the runs agree within 2%, the truck's shrinking loop at N = 50
within 6%; one run of the truck at N = 100, receding, with one attempt, was 26% slower throughout, median included,
and is left out).
N = 50: 16 robots x 25 steps, N = 100: 8 robots x 50 steps, changes of 1.5%, as in
`2026-12-06-batch-receding-horizon.md`. IPOPT with smf ran with the `mu_init` of that note for each set.

| set | loop | attempts = 2 | attempts = 1 | IPOPT | failed: 2 | 1 | IPOPT |
|---|---|---:|---:|---:|---:|---:|---:|
| quadrotor 50 | receding | 47.5 | 30.6 | 51.4 | 54 | 54 | 41 |
| quadrotor 50 | shrinking | 20.2 | 18.3 | 37.3 | 7 | 7 | 7 |
| truck 50 | receding | 15.9 | 12.8 | 28.3 | 9 | 9 | 9 |
| truck 50 | shrinking | 32.2 | 29.5 | 66.1 | 4 | 9 | 6 |
| quadrotor 100 | receding | 91.3 | 67.3 | 79.6 | 39 | 39 | 39 |
| quadrotor 100 | shrinking | 62.5 | 55.7 | 71.6 | 9 | 10 | 8 |
| truck 100 | receding | 35.4 | 31.7 | 61.6 | 9 | 9 | 9 |
| truck 100 | shrinking | 125.8 | 80.9 | 163.9 | 5 | 13 | 5 |
| drones 100 | receding | 45.7 | 45.6 | 141.3 | 0 | 0 | 0 |
| drones 100 | shrinking | 31.7 | 31.7 | 104.9 | 0 | 0 | 0 |

The 95th percentile of the quadrotor at N = 100, receding, falls from 444 to 238 ms (IPOPT 341), and at N = 50 from
257 to 103 ms (IPOPT 140). Failed replans of the quadrotor at N = 100 now take 295 ms each, against IPOPT's 341.

## Where a failed replan spends its time

On the quadrotor at N = 100, receding, with two attempts, a failed replan took about 322 iterations from its warm
start and about 295 from its cold start; IPOPT gave up after 175. In the warm start, the first two tries (barrier
parameters 1e-7 and 1e-4) end at their iteration budgets; in the third (1e-3) the multipliers grow to 1e4-1e5 while
the violation stays near 0.3, and the solver goes in and out of the restoration phase until it converges to a point
that minimizes the violation locally (status `Infeasible`). Both attempts end there.

Two other changes were tried on these loops and dropped:

- Choosing the first barrier parameter of a warm start from the complementarity at its start (c times the largest
  deviation, c = 1e-2 to 1e-4, between 1e-7 and 1e-3): more iterations on the quadrotor at N = 100 for every c, and
  on the drones, the car and the truck for the larger ones.
- Stopping the cold start after a failed warm start inside the library: the same effect as `attempts = 1` in these
  loops, but it changes what the option means for every caller.

## Limits

- One machine, one change size, the loops of the earlier notes.
- A failed replan that keeps the last plan is only as good as that plan; the loops do not simulate the robot between
  replans.

## Reproduce

```
bench_batch_planners quad_100.bin --mpc 50 --count 8 --receding --attempts 1 --csv loop.csv   # smf_batch, one start
```
