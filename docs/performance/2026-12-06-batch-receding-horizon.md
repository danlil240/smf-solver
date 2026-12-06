# smf_batch for robots with a receding horizon (2026-12-06)

In the loops of `2026-12-05-batch-mpc.md` every replan ended at the goal: the robot planned to the end of its task, and
the time left became shorter at every step. The quadrotor and the truck had long tails there, with either solver. This
note measures the other common kind of loop, a horizon of fixed length that moves on by one interval at every step, to
see whether those tails came from the shrinking time.

The short answer: **the tails are not an effect of the shrinking horizon.** With a fixed horizon the quadrotor fails
more replans than before and the truck as many, both solvers fail on the same robot and step, and the same loops
without the random moves fail no replan at all: the failures come from replans after a disturbance, not from the
shape of either loop.
`smf_batch` keeps its lead on the drones (3.1x IPOPT's mean latency) and on replans taken one at a time from the first
plans (4.7x, 4.2x and 4.1x IPOPT's replans per second on 1, 8 and 16 cores), but in the receding loops of the quadrotor
and the truck at N = 100 IPOPT is faster: there `smf_batch` needs 2.4-8 times IPOPT's iterations per replan,
nearly all of them in warm starts that begin again twice with a larger barrier parameter.

i9-12900K (AVX2, 4 lanes), Linux, GCC 15, OpenBLAS; IPOPT 3.14 with smf's MA97 plugin from the same build
(`SMF_SLACK_ELIM=auto`, `SMF_IPM_SCALAR` on for the car and the drones). One core per run, one thread for OpenMP and the
BLAS library. Both loops ran from the same binary in one job, one after the other for each set.

## The receding loop

`bench_batch_planners --mpc steps --receding` (new). As before, each problem of a cold set is a robot: it plans (a cold
start), follows the plan for one interval, is moved off it by up to 1.5% of each state's range (the obstacles by up to
1.5 cm) and plans again, warm from its last plan; a robot whose replan fails keeps its last plan. What changes is the
step from one plan to the next (`change()` with `shift`):

- The time step stays. The plan and its multipliers move by one stage; the last stage repeats the old last state and
  input. (The shrinking loop stretches the rest of the old plan over the time that is left and shortens the time step.)
- The drones keep their 6 s horizon, so the goal stays 6 s ahead and the drones have more time for it at every step.
- The quadrotor and the truck have their final time as a variable and minimise it. Here it is fixed at the robot's
  first plan, so the goal stays at the end of a horizon of that length, and the objective keeps only its effort terms
  (quadrotor: thrust away from hover; truck: acceleration and steering rate). This is the change that makes their
  loops comparable with a fixed horizon, but it also makes them different problems: they no longer minimise time.
- The car plans a periodic lap in arc length, with its obstacle rows tied to the nodes, and has no initial state. It
  cannot be moved by one interval without changing the structure, and its loop never shrank (only the obstacles move).
  It runs as before and serves as the control.

Steps, robots and limits are those of the earlier runs: N = 50: 16 robots x 25 steps; N = 100: 8 robots x 50 steps;
400 replans per set and solver. IPOPT ran with `mu_init` 1e-3, 1e-4, 1e-6 and 1e-7 in each receding loop; the tables
show the value with the fewest failures, then the lowest mean (1e-7 for the drones, 1e-4 for the quadrotor at N = 50,
1e-6 otherwise). In the shrinking loop IPOPT ran with its best value from the earlier runs. `smf_batch` ran with its
defaults.

## Do the tails survive?

Failed replans, and the robots they belong to:

| set | loop | smf_batch failed | robots | IPOPT failed | robots | same robot and step in both |
|---|---|---:|---:|---:|---:|---:|
| quadrotor 50 | shrinking | 8 | 4 of 16 | 7 | 5 of 16 | 4 |
| quadrotor 50 | receding | 54 | 13 of 16 | 41 | 12 of 16 | 40 |
| truck 50 | shrinking | 7 | 7 of 16 | 6 | 6 of 16 | 6 |
| truck 50 | receding | 9 | 8 of 16 | 9 | 8 of 16 | 9 |
| quadrotor 100 | shrinking | 10 | 3 of 8 | 8 | 3 of 8 | 6 |
| quadrotor 100 | receding | 39 | 5 of 8 | 39 | 5 of 8 | 35 |
| truck 100 | shrinking | 5 | 5 of 8 | 5 | 5 of 8 | 3 |
| truck 100 | receding | 9 | 5 of 8 | 9 | 5 of 8 | 9 |

- **They do.** With a fixed horizon a failed replan hits most of the quadrotor's robots: 13 of 16 with `smf_batch`
  and 12 with IPOPT at N = 50 (shrinking: 4 and 5), 5 of 8 with both at N = 100 (shrinking: 3). Counted in replans
  that is 4-7 times as many, because a robot that fails tends to fail again (below). The truck fails about as often
  as before. Car and drones fail none, in either loop.
- **The failures belong to the problems, not to a solver.** In the receding loops both solvers fail on the same robot
  and step: all 9 of the truck's at N = 50 and at N = 100, 40 of IPOPT's 41 on the quadrotor at N = 50, 35 of 39 at
  N = 100 (in the shrinking loops, where a failure sends the solvers' paths apart earlier, 3-6 per set). A failed replan
  ends 0.03-0.07 from feasible (median of the largest violation) with either solver.
- **They come late and in runs.** No receding replan of the truck failed before step 12 of 25 (N = 50) or step 27 of 50
  (N = 100). The quadrotor's first failures spread over the loop (step 3 to 25 at N = 50). On the quadrotor at N = 50,
  28 of `smf_batch`'s 54 failures and 18 of IPOPT's 41 follow a failure of the same robot, and one robot at N = 100
  failed 30 (IPOPT: 31) of its 50 replans. A robot that keeps its old plan starts its next replan from the same
  point of that plan, with new random moves, so a hard replan is in effect tried again.
- **They need the disturbances.** The same loops with `--size 0` (the robot follows its plan exactly, the obstacles
  stay) fail no replan, in either loop, with either solver, on all four sets: 1,600 replans per loop and solver.

Fixing the final time takes away the quadrotor's and the truck's freedom to take longer after a disturbance, which can
make a replan harder. It also gives them an interval of spare time at every step, which makes later replans easier.
The counts above are what the two effects add up to.

## Latency

Milliseconds per replan, solved or not. The shrinking loop, rerun with the same binary, failed the same numbers of
replans as in the earlier runs, and its means are within 10% of them (a single replan of seconds moves the mean of the
truck's sets).

| set | loop | solver | mean | median | 95th | 99th | max | iterations | within 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| drones 50 | shrinking | smf_batch | 12.9 | 12.9 | 16.5 | 18.9 | 20.4 | 8.1 | 6% | 100% | 100% | 100% |
| drones 50 | shrinking | IPOPT, 1e-7 | 46.5 | 46.4 | 59.8 | 65.3 | 89.2 | 8.9 | 0% | 0% | 78% | 100% |
| drones 50 | receding | smf_batch | 19.0 | 18.8 | 23.3 | 26.2 | 33.5 | 11.0 | 0% | 72% | 100% | 100% |
| drones 50 | receding | IPOPT, 1e-7 | 59.0 | 58.0 | 79.9 | 97.2 | 103 | 12.0 | 0% | 0% | 21% | 100% |
| quadrotor 50 | shrinking | smf_batch | 20.9 | 11.3 | 62.3 | 232 | 374 | 38.7 | 48% | 72% | 93% | 98% |
| quadrotor 50 | shrinking | IPOPT, 1e-7 | 37.0 | 20.3 | 103 | 190 | 1410 | 36.2 | 17% | 49% | 84% | 95% |
| quadrotor 50 | receding | smf_batch | 47.1 | 5.6 | 270 | 681 | 1246 | 68.7 | 58% | 70% | 83% | 88% |
| quadrotor 50 | receding | IPOPT, 1e-4 | 51.1 | 16.9 | 139 | 993 | 3479 | 51.4 | 19% | 58% | 89% | 94% |
| truck 50 | shrinking | smf_batch | 39.3 | 16.9 | 108 | 409 | 2969 | 34.4 | 31% | 58% | 90% | 95% |
| truck 50 | shrinking | IPOPT, 1e-4 | 59.7 | 18.4 | 285 | 1140 | 1323 | 29.6 | 0% | 61% | 91% | 92% |
| truck 50 | receding | smf_batch | 19.3 | 6.9 | 64.7 | 273 | 404 | 36.1 | 76% | 84% | 88% | 98% |
| truck 50 | receding | IPOPT, 1e-6 | 28.1 | 18.8 | 70.4 | 262 | 486 | 14.3 | 0% | 59% | 93% | 97% |
| drones 100 | shrinking | smf_batch | 29.1 | 28.3 | 38.6 | 43.7 | 61.2 | 9.2 | 0% | 2% | 100% | 100% |
| drones 100 | shrinking | IPOPT, 1e-7 | 103 | 100 | 137 | 156 | 177 | 11.2 | 0% | 0% | 0% | 50% |
| drones 100 | receding | smf_batch | 45.2 | 42.6 | 55.9 | 198 | 222 | 12.5 | 0% | 0% | 85% | 99% |
| drones 100 | receding | IPOPT, 1e-7 | 139 | 134 | 190 | 232 | 298 | 15.1 | 0% | 0% | 0% | 10% |
| quadrotor 100 | shrinking | smf_batch | 57.8 | 26.4 | 187 | 732 | 2245 | 53.0 | 27% | 45% | 79% | 90% |
| quadrotor 100 | shrinking | IPOPT, 1e-4 | 66.1 | 27.7 | 247 | 925 | 1623 | 37.2 | 0% | 13% | 79% | 90% |
| quadrotor 100 | receding | smf_batch | 141 | 23.8 | 820 | 2059 | 4051 | 100.5 | 38% | 50% | 66% | 75% |
| quadrotor 100 | receding | IPOPT, 1e-6 | 80.2 | 37.8 | 344 | 517 | 560 | 42.0 | 0% | 27% | 62% | 78% |
| truck 100 | shrinking | smf_batch | 136 | 31.6 | 166 | 4792 | 7940 | 83.8 | 29% | 39% | 78% | 94% |
| truck 100 | shrinking | IPOPT, 1e-4 | 173 | 41.7 | 441 | 2456 | 21839 | 32.2 | 0% | 0% | 81% | 93% |
| truck 100 | receding | smf_batch | 107 | 116 | 233 | 437 | 740 | 112.9 | 1% | 34% | 44% | 44% |
| truck 100 | receding | IPOPT, 1e-6 | 60.5 | 39.8 | 100 | 676 | 1394 | 14.2 | 0% | 0% | 75% | 95% |

The car (shrinking only): 4.5 ms with `smf_batch` against 15.5 ms with IPOPT at N = 50, 11.1 against 33.6 ms at
N = 100, no failure.

IPOPT's time divided by `smf_batch`'s, over the six sets that have both loops:

| set | shrinking: mean | 95th | max | receding: mean | 95th | max |
|---|---:|---:|---:|---:|---:|---:|
| drones 50 | 3.59x | 3.62x | 4.37x | 3.11x | 3.43x | 3.07x |
| quadrotor 50 | 1.77x | 1.65x | 3.77x | 1.08x | 0.51x | 2.79x |
| truck 50 | 1.52x | 2.65x | 0.45x | 1.46x | 1.09x | 1.20x |
| drones 100 | 3.55x | 3.56x | 2.88x | 3.07x | 3.40x | 1.34x |
| quadrotor 100 | 1.14x | 1.32x | 0.72x | 0.57x | 0.42x | 0.14x |
| truck 100 | 1.27x | 2.67x | 2.75x | 0.56x | 0.43x | 1.88x |
| **geometric mean** | **1.92x** | **2.41x** | **1.86x** | **1.30x** | **1.03x** | **1.24x** |

- **The drones** keep a narrow spread and `smf_batch`'s lead (3.1x). Their receding replans take more iterations
  (11-15 against 8-11) than the shrinking ones, for both solvers: a horizon that moves on asks for a new last
  interval at every step, while the shrinking loop's resampled plan is already close to the next solution.
- **The quadrotor at N = 50 and the truck at N = 50**: `smf_batch` has the lower median and mean, IPOPT the lower
  95th percentile on the quadrotor. Every replan of `smf_batch` that took more than 100 ms here was a failed one,
  which it tries twice before it gives up (47 on the quadrotor, 9 on the truck).
- **The quadrotor and the truck at N = 100: IPOPT is faster** (0.57x and 0.56x). `smf_batch` needs 100 and 113
  iterations per replan against IPOPT's 42 and 14, and the gap grows along the loop: on the truck `smf_batch` needs 45
  iterations per replan in the first fifth of the loop and 86-174 later, IPOPT 10-18 throughout. On the truck 215 of 391
  solved replans took `smf_batch` more than 100 iterations and IPOPT none. **Nearly all of the extra iterations are in
  `smf_batch`'s warm-start retries.** It begins a warm start with the barrier parameter at 1e-7, begins again at 1e-4 if
  that has not converged after 20 iterations, and at 1e-3 after 40 more. On the receding truck at N = 100, 215 of the
  391 solved replans went through both retries and then took 184 iterations on average; the 138 that converged in the
  first try took 18 (IPOPT, with `mu_init` 1e-6: 14 per replan). On the quadrotor at N = 100: 86 replans with both
  retries, 163 iterations each; 200 without, 11 each. The retries grow along the loop, and they do not need the
  disturbances: without random moves the truck's receding loop still takes `smf_batch` 77 iterations per replan (127
  replans with both retries) against IPOPT's 11. Why the first try fails is not known yet: starting at 1e-7 is not wrong
  in itself, since IPOPT with `mu_init` 1e-7 solves the same loop with 9 failures and 65 ms per replan on average. In
  the shrinking loop only 18 of the truck's replans needed both retries. The same replans one at a time from the first
  plans (below) do not show it: it builds up when every replan starts from a replan.
- Plan quality: every replan kept met the bounds and rows within 2.4e-7, for both solvers in both loops. The mean
  objectives of the two solvers agree within 0.004% on the drones and the truck; on the quadrotor the solvers' paths
  part after a few steps, and they differ by 0.1% (N = 50) and 3% (N = 100).

## With a time limit per replan

The limits of `2026-12-05-batch-time-limit.md`; a replan that misses it is skipped and the robot keeps its last plan.
Missed: replans that returned no plan in time, or failed before the limit (a few, up to 20, on the quadrotor).
Acceptable: plans `smf_batch` returned at its acceptable level when the time was up (they count as kept; IPOPT has no
such answer and reports the limit).

| set | limit | loop | smf_batch mean / 95th / max (ms) | missed | acceptable | robots with a miss | longest run | IPOPT mean / 95th / max (ms) | missed | robots with a miss | longest run |
|---|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| drones 50 | 20 ms | shrinking | 13.0 / 16.6 / 20.2 | 0 | 1 | 0 of 16 | 0 | 23.4 / 26.8 / 31.0 | 400 | 16 of 16 | 25 |
| drones 50 | 20 ms | receding | 18.6 / 21.3 / 21.9 | 0 | 97 | 0 of 16 | 0 | 22.9 / 26.7 / 34.2 | 400 | 16 of 16 | 25 |
| quadrotor 50 | 50 ms | shrinking | 16.5 / 50.1 / 50.6 | 30 | 1 | 10 of 16 | 4 | 29.4 / 51.3 / 51.8 | 110 | 13 of 16 | 24 |
| quadrotor 50 | 50 ms | receding | 15.7 / 50.2 / 50.6 | 66 | 0 | 14 of 16 | 6 | 22.0 / 51.2 / 54.5 | 58 | 12 of 16 | 6 |
| quadrotor 50 | 100 ms | shrinking | 17.6 / 62.3 / 100.5 | 10 | 0 | 5 of 16 | 3 | 31.0 / 100.6 / 101.8 | 25 | 9 of 16 | 6 |
| quadrotor 50 | 100 ms | receding | 23.6 / 100.2 / 100.9 | 54 | 0 | 13 of 16 | 8 | 26.0 / 100.8 / 101.8 | 43 | 12 of 16 | 6 |
| truck 50 | 50 ms | shrinking | 22.1 / 50.6 / 52.2 | 44 | 0 | 13 of 16 | 4 | 25.2 / 52.1 / 53.7 | 43 | 14 of 16 | 5 |
| truck 50 | 50 ms | receding | 17.3 / 50.4 / 50.8 | 79 | 2 | 16 of 16 | 12 | 24.6 / 51.9 / 55.8 | 39 | 16 of 16 | 3 |
| truck 50 | 100 ms | shrinking | 23.4 / 100.1 / 101.6 | 22 | 1 | 10 of 16 | 4 | 27.7 / 101.9 / 104.7 | 35 | 13 of 16 | 4 |
| truck 50 | 100 ms | receding | 15.5 / 64.8 / 100.5 | 9 | 1 | 8 of 16 | 2 | 22.6 / 64.0 / 102.8 | 9 | 8 of 16 | 2 |
| drones 100 | 50 ms | shrinking | 31.4 / 41.7 / 53.2 | 1 | 0 | 1 of 8 | 1 | 56.0 / 57.5 / 70.2 | 400 | 8 of 8 | 50 |
| drones 100 | 50 ms | receding | 42.9 / 51.9 / 57.6 | 4 | 42 | 3 of 8 | 1 | 55.6 / 57.8 / 64.7 | 400 | 8 of 8 | 50 |
| quadrotor 100 | 100 ms | shrinking | 37.0 / 100.6 / 101.6 | 54 | 1 | 5 of 8 | 19 | 44.2 / 101.7 / 103.2 | 60 | 6 of 8 | 20 |
| quadrotor 100 | 100 ms | receding | 45.1 / 100.5 / 100.9 | 117 | 2 | 6 of 8 | 19 | 52.9 / 102.1 / 103.4 | 103 | 7 of 8 | 20 |
| quadrotor 100 | 200 ms | shrinking | 41.3 / 200.2 / 201.1 | 22 | 1 | 4 of 8 | 3 | 54.5 / 201.4 / 202.7 | 34 | 6 of 8 | 7 |
| quadrotor 100 | 200 ms | receding | 58.2 / 200.3 / 201.1 | 44 | 0 | 5 of 8 | 29 | 65.3 / 201.5 / 203.3 | 52 | 7 of 8 | 7 |
| truck 100 | 100 ms | shrinking | 36.0 / 100.4 / 103.0 | 25 | 0 | 7 of 8 | 5 | 46.2 / 101.9 / 107.6 | 26 | 7 of 8 | 5 |
| truck 100 | 100 ms | receding | 63.8 / 100.9 / 101.8 | 211 | 7 | 8 of 8 | 16 | 43.2 / 89.1 / 105.7 | 18 | 6 of 8 | 4 |
| truck 100 | 200 ms | shrinking | 40.2 / 200.3 / 201.4 | 24 | 0 | 7 of 8 | 5 | 49.1 / 202.1 / 208.1 | 25 | 7 of 8 | 5 |
| truck 100 | 200 ms | receding | 118.4 / 200.8 / 201.2 | 108 | 21 | 8 of 8 | 17 | 49.6 / 101.2 / 209.1 | 9 | 5 of 8 | 3 |

The car, shrinking only: 10 of 400 missed at 10 ms (N = 50) and 1 of 400 at 20 ms (N = 100), IPOPT 393 and 398.

- **The drones** stay within their limits with `smf_batch` (0 and 4 misses), and IPOPT misses every replan, as in the
  shrinking loop. In the receding loop many of `smf_batch`'s answers at the limit are at its acceptable level (97 of
  400 at 20 ms, 42 at 50 ms; none in the loops without a limit): feasible to 2.2e-7, but less converged. The mean
  objective of the plans kept is within 0.004% of the loop without a limit at N = 50 (0.3% lower at N = 100, where
  the paths part). IPOPT's answers at the limit were feasible to
  1e-6 in 0 of 400 (N = 50) and 130 of 400 (N = 100) replans, which IPOPT does not report as plans.
- **The quadrotor** misses more replans with a fixed horizon, with both solvers (`smf_batch` 44-117, IPOPT 43-103),
  and `smf_batch` misses a few more than IPOPT at three of four limits, where in the shrinking loop it missed fewer at
  all four.
- **The truck at N = 100** shows the iteration gap above: `smf_batch` misses 211 replans at 100 ms against IPOPT's 18.
  The truck's late iterates are close to feasible here (median violation 2e-5 at 100 ms, 8e-6 at 200 ms; 42 and 33
  of them feasible to 1e-6), unlike the quadrotor's (0.007-0.055) and unlike the shrinking loop's (0.02-0.1).
- The limit held to within about one iteration: `smf_batch` returned at most 3.2 ms late, except 7.6 ms on the
  drones at N = 100 in the receding loop, where one of its iterations takes about that long; IPOPT up to 20 ms.

## Many replans on 1, 8 and 16 cores

Throughput, as in section 1 of `2026-12-05-batch-mpc.md`: 512 replans of each kind, each one step of the receding loop
from a first plan (`bench_batch_planners --change shift`), so the iteration build-up of the loop is not in them.
`smf_batch` with 1, 8 and 16 threads, IPOPT warm as one process per core with its best `mu_init` for each set on one
core. Replans per second; on one core `smf_batch` solved 128 replans (best of 2 runs) and IPOPT 64, on 8 and 16 cores
both all 512 (`smf_batch` best of 2). No replan failed.

| set | IPOPT mu_init | 1 core: smf_batch | IPOPT | ratio | 8 cores: smf_batch | IPOPT x8 | ratio | 16 cores: smf_batch | IPOPT x16 | ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| quadrotor 50 | 1e-6 | 260 | 69.2 | 3.8x | 2062 | 529 | 3.9x | 2186 | 697 | 3.1x |
| truck 50 | 1e-4 | 78 | 25.6 | 3.1x | 442 | 129 | 3.4x | 487 | 121 | 4.0x |
| drones 50 | 1e-6 | 102 | 15.7 | 6.5x | 567 | 115 | 4.9x | 652 | 165 | 4.0x |
| quadrotor 100 | 1e-4 | 117 | 32.6 | 3.6x | 713 | 220 | 3.2x | 980 | 259 | 3.8x |
| truck 100 | 1e-3 | 41 | 7.4 | 5.5x | 199 | 40.8 | 4.9x | 249 | 37.6 | 6.6x |
| drones 100 | 1e-7 | 52 | 6.8 | 7.6x | 232 | 46.6 | 5.0x | 253 | 62.7 | 4.0x |
| **geometric mean** | | | | **4.7x** | | | **4.2x** | | | **4.1x** |

## Limits

- One size of change (1.5%), one machine, one core per loop. A robot that misses or fails a replan starts its next
  one from the same point of its old plan with new random moves, as in the earlier loops; the loop does not simulate
  what it does in between.
- The loops without random moves and the reruns that count the warm-start retries ran as a job for counts, not for
  timing; only their counts are quoted.
- The quadrotor's and the truck's receding problems minimise effort over a fixed time, not time. A receding horizon
  that keeps a time objective needs a cost on the distance to the goal at the end of the horizon, a new block type,
  which this run does not have.
- Each solver follows its own plans, so after a failure the solvers solve different problems; compare counts and
  tails, not single replans.
- IPOPT had the best of four `mu_init` values per set; `smf_batch` its one rule.

## How to repeat it

```bash
bench_batch_planners quad_50.bin --mpc 25 --count 16 --receding --csv loop.csv                     # smf_batch
bench_batch_planners quad_50.bin --mpc 25 --count 16 --receding --solver ipopt \
    --hsllib libsmf_ma97.so --ipopt-mu 1e-4 --csv loop.csv                                       # IPOPT + smf
bench_batch_planners quad_50.bin --mpc 25 --count 16 --receding --max-seconds 0.05               # with a limit
bench_batch_planners quad_50.bin --threads 16 --change shift --size 0.015 --count 512 --out quad_50_shift.bin
bench_batch_planners quad_50_shift.bin --warm --threads 8 --reps 2
```

Pin each run or process to its own core, with one thread for OpenMP and the BLAS library. The CSV has one line per
replan, with `smf_batch`'s warm-start retries in its last column. A summary line per run of these measurements (the
loops with and without a limit, the loops without random moves, and the reruns that count the warm-start retries) is in
`benchmarks/robotics/results/batch_receding.csv`, the throughput runs in `batch_receding_cores.csv` next to it.
