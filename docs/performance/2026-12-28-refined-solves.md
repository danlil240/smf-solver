# Refined solves for IPOPT with `fast_step_computation=yes`

Date: 2026-12-28
Code: `IpmControl::refine` and `rescue_scaling` (`ipm_session.hpp`), `SMF_IPM_REFINE` and `SMF_IPM_RESCALE` in the MA97 plugin
Machine: 4 cores of a 2.3 GHz Xeon (cloud VM), one thread per run, OpenBLAS, IPOPT 3.14 from the CasADi 3.8.2 wheel

## Decision

The refinement is off by default (`SMF_IPM_REFINE=auto` turns it on). Since 2026-12-31 solves under IPOPT's MC64
scaling are the exception ([results](2026-12-31-mc64-solves.md)). The scaling rules further down are on
(`SMF_IPM_RESCALE=off` turns them off). Both were one switch, on by default, when the numbers below were measured, so
"after" means `auto` with the scaling.

What decided it is a larger test by the maintainer of AeroSandbox (#143): `main` at 7a22ef9 on AeroSandbox 5.0, option
set to `yes`, one thread, 16 to 144 starts per problem. With `auto` the same problems were solved, but the time per
iteration rose by 3 to 7% on climb and solar problems, 16 to 21% on a point-mass trajectory, 24 to 27% on the flip at
2,000 points and 1.6 to 2.1 times on the flip at 5,000 points. There the iterations fell, but the median CPU time over
144 starts was 22% higher than with 0.3.5. The 16 starts below were too few to see that.

Their second test, on 4235c96, still had the refinement on. The time per iteration was 6 to 13% higher than with 0.3.5 on
the climb, solar and point-mass problems, 25% higher on the flip at 2,000 points and 1.9 times as high at 5,000 points,
where the total time came out about the same. That does not change the decision.

In 0.3.6 the pivot search (#155) does on the flip what the refinement was for. Released wheels, option set to `yes`,
12 starts at 5,000 points: a median of 188 iterations with 0.3.5 and 96 with 0.3.6, and 188 again with
`SMF_PIVOT_SEARCH=off`. In a second run on the same 12 starts, `SMF_IPM_REFINE=auto` on top of 0.3.6 gave 101 iterations
and 6.1 s of median CPU time, against 96 and 5.0 s without it.

The scaling rules stay on because they remove most of the slow factorizations on the flip, and on 53 PGLib and
Mittelmann models they change the total time by 0.2% at most. One of these models, `NARX_CFy`, failed more often with them.
The cause was the pivot search, not the scaling, and is fixed (see "PGLib and Mittelmann models" below).

With `no`, the rule for a raised threshold did what it should on that machine too: starts of the flip at 5,000 points
with "singular" reports went from 29 to 2 of 144, and the median CPU time from 10.6 s to 8.8 s.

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

Small problems hardly notice it. The test suite of AeroSandbox 4.5.0 (without `aero_3D` and `weights`) solves 739
problems, most of them tiny (median 2 variables, at most 12,000). Each was solved 7 times per setting in alternation. The
same 702 were solved with the same iterations, and IPOPT's time changed by +0.4% in the geometric mean (+1.5% on the 77
problems with 50 to 499 variables, +8% on the 3 larger ones).

## IPOPT with its check on (the default)

The plugin refines the first few solves and then stops. On the robotics suite 35 of 36 runs took the same iterations
as before, one took one more. Seven cases timed one run at a time, best of 5: linear solver +0.1%, total time -0.9%
(-10% to +6% per case, which is noise on runs of 0.1 to 1.6 s). On the flip at 2,000 points, 190 further starts took
107 iterations on average before and 111 after (p = 0.33), with 187 and 189 solved. (These numbers are without the
scaling of the next section.)

### When IPOPT raises the threshold itself

After a refinement that fails, IPOPT raises `ma97_u` from 1e-8 to 1e-6 and leaves the scaling as it was. On the flip
this could start delay cascades: the plugin stops them and reports the matrix as singular, IPOPT shifts it and tries
again, and each try takes seconds. The plugin now also equilibrates while the threshold is above its first value.

The same 190 starts of the flip at 2,000 points, IPOPT's check on:

| | before | after |
|---|---:|---:|
| factorizations over 0.2 s | 295 | 4 |
| starts with one | 33 | 3 |
| time in them, all starts | 280 s | 3 s |
| mean iterations | 107 | 107 |
| solved | 187 | 189 |

IPOPT's mean CPU time went from 3.5 s to 2.9 s (p = 0.11, measured in separate batches), its median from 2.2 s to
2.4 s. On the robotics suite 12 of 36 runs reach this, and the iterations stay as reported above.

### A cascade at the first threshold

The rule above needs a threshold that rose. A user of smf also saw the "singular" reports with
`fast_step_computation=yes` (#143), on a problem that is not public, so the threshold there is not known. The plugin now
also tries a factorization that stops at the cascade limit once more with equilibration, before it reports it as
singular. If that gives a factor, the rest of the solve keeps the scaling. If not, later stops are not retried.

The flip has no such stop at IPOPT's default threshold (96 starts, option `yes`), so it was provoked with
`ma97_u=1e-6` from the start. 24 starts per row, 2,000 points, four runs at a time:

| IPOPT's check | | stops | starts with one | factorizations over 0.2 s | mean CPU time | longest |
|---|---|---:|---:|---:|---:|---:|
| off (`yes`) | before | 118 | 12 | 194 (219 s) | 12.2 s | 34.3 s |
| | after | 0 | 0 | 27 (28 s) | 3.9 s | 7.8 s |
| on (`no`) | before | 56 | 10 | 134 (135 s) | 9.1 s | 31.3 s |
| | after | 0 | 0 | 12 (12 s) | 3.3 s | 6.2 s |

All 96 runs were solved. At the default threshold 26 of 26 starts take the same iterations with and without the change.

The same test without the refinement (today's default), option `yes`, 60 further starts: 272 stops with
`SMF_IPM_RESCALE=off` and none with it on, mean CPU time 9.0 s and 2.7 s, 59 of 60 solved either way.

- The first cascade is still paid for: about a second here before it stops.
- A matrix that is singular whatever the scaling (a zero Hessian) costs one more stopped factorization per solve.
- A cascade that stays below the limit is slow but not retried.

### Time at 2,000 points

80 more starts with `yes`: 100 iterations on average with `SMF_IPM_REFINE=off` and 109 with `auto` (p = 0.11), and
IPOPT's CPU time rises from 1.6 s to 2.0 s (p = 0.002). At 5,000 points (16 starts) it is 195 and 113 iterations, 8.3 s
and 7.0 s (p = 0.33).

## PGLib and Mittelmann models

2026-12-29, `d300d23`: do the scaling rules stay on by default? 8 PGLib models and 45 of Mittelmann's AMPL-NLP benchmark,
8 threads, 600 s limit, IPOPT 3.14.20, OpenBLAS, on two machines. "On" is the default, "off" sets `SMF_IPM_RESCALE=off`.
The rule was fixed before the runs: the scaling stays on if it loses no problem and the time is at most 1.02 times the
other's. Time is the shifted geometric mean (10 s) of IPOPT's wall time over the problems both solve.

Every model ran once per setting. Models whose result or time differed ran up to three more times; their time is the
median of the runs that were solved. "Solved" counts models solved in at least one run.

| `fast_step_computation` | machine | solved off / on / 0.3.5 | time, on / off | time, on / 0.3.5 |
|---|---|---:|---:|---:|
| `no` (default) | i9-12900K | 48 / 48 / 48 | 0.999 | 0.996 |
| `no` (default) | Ryzen 9 9950X3D | 47 / 47 / 47 | 0.999 | 0.991 |
| `yes` | i9-12900K | 45 / 46 / 45 | 0.998 | 0.994 |
| `yes` | Ryzen 9 9950X3D | 46 / 46 / 45 | 0.999 | 0.997 |

By the rule the scaling stays on. The rules act on 5 of the 53 models. A retry after a cascade happened only in the
four runs of `NARX_CFy` with `yes` on the i9.
The additional model solved with `yes` is `cont5_2_4_l`, which ends close to the time limit.

**`NARX_CFy` was less reliable with the scaling.** On the i9 IPOPT raises the threshold after two factorizations, so nearly
the whole solve is scaled. Three of the four runs with it then reached the iteration limit (3,000), and none of the eight
without it (off and 0.3.5) did. A second test with 8 new runs each, in which four more failures were to count as a loss,
gave 2 failures with the scaling and none without. Together that is 5 of 12 against 0 of 16 runs, too many to put down to
chance. The times above leave the failed runs out. On the Ryzen IPOPT does not raise the threshold on this model, and all
runs are solved.

**Cause and fix (2026-12-30, #155).** At IPOPT's threshold smf took the first pivot that passed the test, even when a far
better one was in the same block. The first step was then wrong and could not be refined. 0.3.5 has the same code; the
scaling only changed which pivots were taken. smf now looks for the better pivot (`SMF_PIVOT_SEARCH`). On the i9, with the
scaling on, `NARX_CFy` is solved in 19 of 19 runs, and in 10 of 11 with the search off. With `fast_step_computation=yes`
it is 9 of 9 runs, and 0 of 14 without the search (4 of them with 0.3.5).

All settings ran with `OPENBLAS_NUM_THREADS=8` and a multi-threaded OpenBLAS, whose idle threads take cores from smf. In a
separate test on the i9 (23 of these models, 8 threads) whole IPOPT runs took about 1.5 times as long as with
`OPENBLAS_NUM_THREADS=1`, the setting [recommended for smf](../ipopt.md). The ratios in the table hold for the setting
used, and small differences may be hidden by it.

The times in the table were measured without the search. At 1 thread it adds 1.9% to a whole IPOPT run (36 models,
geometric mean), and 9.3% with `fast_step_computation=yes`.

IPOPT ran without the fix for its MA97 interface ([`tools/ipopt/ma97-numneg.patch`](../../tools/ipopt/ma97-numneg.patch)).
The 16 runs of the second `NARX_CFy` test were checked, and none was exposed to that bug.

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
- The refinement was not measured on PGLib and Mittelmann models. With several threads only three starts of the flip
  were run.
- The native interface (`linear_solver=smf`) and the C API do not use it.
