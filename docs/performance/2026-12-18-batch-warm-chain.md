# Warm starts of the batch solver in replanning loops

Date: 2026-12-18
Code: `smf_batch` (`lane_solver_linear.hpp`, `lane_solver_round.hpp`), measured with `bench_batch_planners --mpc`
Machine: i9-12900K with AVX2, one core per loop, one thread for OpenMP and BLAS

## Summary

In the receding-horizon loops of `2026-12-06-batch-receding-horizon.md`, IPOPT was faster than `smf_batch` on the
quadrotor and the truck at N = 100 (0.55x and 0.53x of its time per replan). Nearly all of `smf_batch`'s extra
iterations were warm-start retries. Two changes, both only in warm starts, remove most of them:

- **Refinement goes on while it helps.** In a warm start after a full step, iterative refinement of the linear system
  continues while its residual falls by 5% per pass, where it stopped before as soon as a pass did not halve it.
- **A try that is converging gets its last iterations.** A try past its iteration budget whose optimality error is
  below 1e-2 of the error it began with gets up to 10 more iterations before the solver begins again with a larger
  barrier parameter.

Mean time per replan, IPOPT's time divided by `smf_batch`'s (higher is better for `smf_batch`):

| set | loop | before | after |
|---|---|---:|---:|
| drones 100 | receding | 3.08x | 3.06x |
| quadrotor 50 | receding | 1.08x | 1.09x |
| truck 50 | receding | 1.47x | 1.83x |
| quadrotor 100 | receding | 0.55x | 0.87x |
| truck 100 | receding | 0.53x | 1.75x |
| quadrotor 100 | shrinking | 1.22x | 1.15x |
| truck 100 | shrinking | 1.23x | 1.41x |
| **geometric mean** | | **1.11x** | **1.47x** |
| truck 100, no random moves | receding | 0.61x | 2.08x |
| quadrotor 100, no random moves | receding | 1.75x | 1.69x |

The truck at N = 100 now beats IPOPT in the receding loop. The quadrotor at N = 100 still loses (0.87x): its replans
are still retried often (290 retries in 400 replans), and its failed replans, which both solvers fail, cost
`smf_batch` two attempts each. Cold starts are not changed: the cold sets take the same iterations as before.

## Why the first try failed

On the truck's receding loop without random moves (`--size 0`), the first try of a replan (barrier parameter 1e-7)
often reached an error of about 1e-6 by its 20th iteration and was still falling when the budget ran out. Its last
iterations converged only linearly, with full steps: the largest violation of the rows fell by a factor of about 0.3
per iteration where Newton's method gives far more.

The steps were inexact. The solver factorizes the condensed system with 1e-8 added to the diagonal and refines
against the system without it. On active inequality rows with large multipliers that shift is not small next to the
row's own term, and refinement converges slowly there: the residual falls by 10-30% per pass, not by half. The old
rule stopped after 2-4 passes. Refining to 10 passes or the target made the same first tries converge in 15-19
iterations (truck, 12 replans: 47 iterations per replan before, 24 after).

Refining further everywhere costs time elsewhere: on cold solves of the truck at N = 100 it took 1.5 times as long
(more passes on every iteration, no fewer iterations). A rule on the relative residual of each block of the system
(rows, the rest) did not find the inexact steps either. The rule kept is therefore narrow: only warm starts, only
after a full step, where a fast end is expected and an inexact step costs most.

On the quadrotor the first try is cut for a second reason: some tries wander at the small barrier parameter (the
error rises from 1e-5 to 1e-2 and falls again) and reach the tolerance at iteration 19-21. The extension lets a try
finish when its error is already 100 times below where it began.

## Counts

Iterations per replan, the same loops (N = 50: 16 robots x 25 steps, N = 100: 8 robots x 50 steps, change size 1.5%
unless noted), counted in separate runs:

| set | loop | before | refinement only | both changes | IPOPT |
|---|---|---:|---:|---:|---:|
| quadrotor 50 | receding | 68.7 | 68.1 | 58.8 | 51.4 |
| truck 50 | receding | 36.1 | 21.6 | 19.6 | 14.3 |
| quadrotor 100 | receding | 100.5 | 81.6 | 74.4 | 42.0 |
| truck 100 | receding | 112.9 | 28.9 | 20.1 | 14.2 |
| quadrotor 100 | shrinking | 53.0 | 55.1 | 46.4 | 37.2 |
| truck 100 | shrinking | 83.8 | 69.5 | 74.2 | 32.2 |
| truck 100, no random moves | receding | 76.8 | 17.4 | 14.7 | 10.9 |
| quadrotor 100, no random moves | receding | 17.2 | 15.8 | 16.9 | 11.2 |

Warm-start retries on the truck at N = 100, receding: 486 before, 35 after (no random moves: 296 and 13). Failed
replans: the same numbers within one or two per set; they need the random moves and belong to the problems, as in the
earlier note. The car and the drones take the same iterations within 1%.

Two other variants were counted and dropped: beginning again only after three steps in a row that were not full (no
gain on the quadrotor), and an extension of 20 iterations or at 1e-3 of the first error (the same or worse than 10
at 1e-2).

## Latency

Milliseconds per replan, solved or not, first of two runs (the two runs agree within 3% on the means). IPOPT ran with
the `mu_init` of the earlier note for each set (1e-7 for the drones, 1e-4 for the quadrotor at N = 50 and both
shrinking loops, 1e-6 otherwise), with smf as its linear solver.

| set | loop | solver | mean | median | 95th | 99th | max |
|---|---|---|---:|---:|---:|---:|---:|
| truck 100 | receding | before | 107 | 116 | 232 | 443 | 748 |
| truck 100 | receding | after | 32.8 | 20.4 | 39.9 | 468 | 762 |
| truck 100 | receding | IPOPT | 57.5 | 37.7 | 97.9 | 657 | 1352 |
| quadrotor 100 | receding | before | 144 | 23.9 | 830 | 2097 | 4136 |
| quadrotor 100 | receding | after | 91.2 | 16.2 | 440 | 1099 | 1878 |
| quadrotor 100 | receding | IPOPT | 79.5 | 36.9 | 342 | 516 | 560 |
| truck 50 | receding | before | 19.3 | 7.0 | 64.6 | 276 | 407 |
| truck 50 | receding | after | 15.5 | 8.2 | 20.4 | 281 | 432 |
| truck 50 | receding | IPOPT | 28.3 | 18.7 | 70.7 | 263 | 489 |
| quadrotor 100 | shrinking | before | 58.9 | 27.0 | 192 | 751 | 2271 |
| quadrotor 100 | shrinking | after | 62.4 | 20.7 | 171 | 802 | 4407 |
| quadrotor 100 | shrinking | IPOPT | 71.6 | 29.9 | 269 | 1003 | 1793 |
| truck 100 | shrinking | before | 143 | 33.6 | 172 | 4902 | 8531 |
| truck 100 | shrinking | after | 124 | 33.3 | 182 | 3620 | 5290 |
| truck 100 | shrinking | IPOPT | 175 | 42.0 | 449 | 2498 | 22223 |

The quadrotor's shrinking loop has a lower median and 95th percentile after the change, and a higher mean: one
failed replan took 4.4 s instead of 2.3 s. The 99th percentiles and the maxima of all sets are failed replans.

## Limits

- One machine, one change size, the loops of the earlier note. The values 0.95, 1e-2 and 10 were chosen on these
  loops.
- The quadrotor at N = 100 still needs more iterations per replan than IPOPT; its retries are not explained by
  inexact steps alone.

## Reproduce

```
bench_batch_planners truck_100.bin --mpc 50 --count 8 --receding --csv loop.csv                  # smf_batch
bench_batch_planners truck_100.bin --mpc 50 --count 8 --receding --solver ipopt \
    --hsllib libsmf_ma97.so --ipopt-mu 1e-6 --csv loop.csv                                       # IPOPT + smf
```
