# Refined solves for IPOPT with `fast_step_computation=yes`

Date: 2026-12-28
Code: `IpmControl::refine` (`ipm_session.hpp`), `SMF_IPM_REFINE` in the MA97 plugin
Machine: 4 cores of a 2.3 GHz Xeon (cloud VM), one thread per run, OpenBLAS, IPOPT 3.14 from the CasADi 3.8.2 wheel

## Summary

With `fast_step_computation=yes` IPOPT neither refines its steps nor asks for a higher pivot threshold when a step is
inaccurate. The plugin now does both itself, and stops when it sees that IPOPT does them. "Before" is the same build
with `SMF_IPM_REFINE=off`.

Minimum-time quadcopter flip (AeroSandbox 4.5.0, which sets the option), 16 starts whose initial final time differs by
at most 1e-7:

| points | IPOPT's check | iterations before (median) | after | solved before | after |
|---:|---|---:|---:|---:|---:|
| 5,000 | off | 194 | 100 | 15 | 16 |
| 2,000 | off | 110 | 96 | 16 | 16 |

The drop at 5,000 points is clear (permutation test on the means, p = 0.001). IPOPT's median CPU time went from
10.2 s to 6.6 s, but the times spread widely and the change of their mean is within chance (p = 0.29). At 2,000 points
no change is measurable.

Robotics suite (`benchmarks/robotics`), option set to `yes`, total iterations of 4 seeds, every run solved:

| problem | N | before | after | IPOPT's own check |
|---|---:|---:|---:|---:|
| drone swap | 50 | 360 | 104 | 104 |
| car track | 150 | 313 | 226 | 223 |
| car track | 50 | 134 | 125 | 125 |
| truck and trailer | 50 | 1643 | 1480 | 1138 |
| truck and trailer | 150 | 3394 | 3394 | 2368 |
| drone swap | 150 | 141 | 139 | 139 |
| quadrotor in a forest | 50 | 330 | 330 | 341 |
| quadrotor in a forest | 150 | 499 | 499 | 495 |
| 7-joint arm | 50 | 331 | 331 | 331 |

On the truck IPOPT's own check is better. Why was not looked into. One difference is that IPOPT refines against its
full system and the plugin only sees the reduced one.

Where it does not save iterations it costs time. Five cases with equal iterations, option set to `yes`, one run at a
time, best of 5:

| problem | N | linear solver | IPOPT total |
|---|---:|---:|---:|
| drone swap | 150 | +22% | +10% |
| truck and trailer | 50 | +6% | +6% |
| quadrotor in a forest | 50 | +4% | 0% |
| quadrotor in a forest | 150 | -9% | -7% |
| 7-joint arm | 50 | -5% | -6% |

The negative values are noise: the plugin does strictly more work there.

## IPOPT with its check on (the default)

The plugin refines the first few solves and then stops. On the robotics suite 35 of 36 runs took the same iterations
as before, one took one more. Seven cases timed one run at a time, best of 5: linear solver +0.1%, total time -0.9%
(-10% to +6% per case, which is noise on runs of 0.1 to 1.6 s). On the flip at 2,000 points, 190 further starts took
107 iterations on average before and 111 after (p = 0.33), with 187 and 189 solved.

## What the design rests on

- **Both parts are needed.** At 5,000 points a prototype with refinement alone had a median of 148 iterations and
  `ma97_u=1e-6` alone 129.
- **Equilibration goes with the higher threshold.** At 1e-6 without scaling some factorizations ran into delay
  cascades (up to 920,000 delayed pivots, 0.8 to 1.7 s each).
- **Refine first, decide later.** A version that waited for three unrefined factors before it started lost the gain
  (median 241 iterations on 13 starts). The first steps count most.
- **The decision is safe early and only early.** While the plugin refined, IPOPT with its check on followed every
  factor from the second on with a right-hand side below 1e-6 of the last solve (16 runs). Without the check none of
  the first 50 factors had one, but in two of 16 runs later ones did, so the plugin decides once.

## Limits

- The iteration count of the flip is close to chaotic: rounding alone moves it between 79 and 316. Only distributions
  can be compared.
- Not measured: PGLib and Mittelmann models. With several threads only three starts were run.
- The native interface (`linear_solver=smf`) and the C API do not use it.
