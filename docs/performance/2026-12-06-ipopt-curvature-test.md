# IPOPT's inertia-free curvature test with smf (2026-12-06)

**Question:** IPOPT can stop trusting the linear solver's inertia. With `neg_curv_test_tol > 0` it accepts a
factorization whose inertia is wrong as long as the step it gives has enough positive curvature (Zavala and
Chiang, 2014), and only adds Hessian regularization when the curvature test fails. Does that save enough
factorizations to make IPOPT+smf faster on the Mittelmann AMPL-NLP and PGLib sets, and does it change anything
for robot_a/b/c?

Kill rule set before the run: stop if the geomean is not below 0.97x, or if any problem is lost.

**Verdict: no-go.** Of the 32 problems run, the test loses six that the default solves (elec_400, clnlbeam,
NARX_CFy, henon_120, lane_emden_120, dirichlet_120). It makes steering_12800 60 times slower and svanberg 8 times
slower. The geomean over the 23 problems both settings solve is **2.14x** (slower). It does not help robot_a/b/c
either. The verdict holds for `neg_curv_test_reg=no` too, checked on four of the decisive problems (below).

It also found an smf bug that is not about the test: on two of the lost problems, IPOPT+smf was killed by the
kernel's out-of-memory killer at about 30 GB during IPOPT's restoration phase. IPOPT+MA57 with the same options
went through its own restoration phase on both and ran to the time limit (below).

## Setup

- IPOPT 3.14.20 + ASL, smf v0.3.0 plugin (`linear_solver=ma97`, `hsllib=libsmf_ma97.so`), 8 threads on 8 P-cores,
  `max_wall_time=600`, Linux, i9-12900K.
- Two arms, alternating order per problem:
  - `off`: IPOPT's default (inertia check).
  - `nct`: `neg_curv_test_tol=1e-12` (the low end of the range IPOPT's option text recommends, 1e-12 to 1e-11) and
    `neg_curv_test_reg=yes` (the default: the test counts the primal regularization).
- `print_user_options=yes` confirms that IPOPT used both options in every `nct` run.
- Times are IPOPT's `OverallAlgorithm` wall column. The factorization count is the plugin's (`SMF_PLUGIN_STATS=1`).
- Problems ran smallest first: 8 PGLib cases, then the 45 Mittelmann problems of run `nlpm3`. The run stopped
  after 27 problems (robot_a/b/c among them), when the kill rule had fired twice. Five of the 26 problems left
  were then run on purpose: those where inertia corrections cost the most in the v0.3.0 run (NARX_CFy, henon_120,
  lane_emden_120 and dirichlet_120 spend more than half of their factorizations on retries; svanberg a third). The
  21 never run include the qcqp family, WM_CFy, dtoc1nd and bearing_400, which spend under a quarter of their
  time in the linear solver.
- The problems whose path changed were run a second time with the arm order reversed.

Records: `benchmarks/results/nct/records.jsonl` and `records_noreg.jsonl` (runner `nct_nlp.py`, table
`nct_score.py` in the same folder).

## Result

| | `off` | `nct` |
|---|---|---|
| Solved (of 32) | 29 | 23 |
| Lost against `off` | | elec_400, clnlbeam, NARX_CFy (3000-iteration cap); henon_120 (no output for 9 minutes in restoration, killed by the runner at 700 s; cause not established); lane_emden_120, dirichlet_120 (smf out of memory) |
| Shifted geomean (10 s) of wall, 23 solved by both | 1.46 s | 3.13 s (**2.14x**) |
| Plugin factorizations, 23 solved by both | 2318 | 4534 |
| Same iteration count | 13 of 23 | |

Where the path changes, it mostly gets worse:

| Problem | Iterations `off` -> `nct` | Factorizations | Wall (s) |
|---|---|---|---|
| steering_12800 | 23 -> 1195 | 29 -> 1830 | 0.93 -> 56.5 |
| svanberg | 34 -> 314 | 52 -> 406 | 3.25 -> 26.4 |
| elec_400 | 126 -> 3000 (cap) | 305 -> 3308 | 17.7 -> 568 |
| clnlbeam | 2586 -> 3000 (cap) | 2648 -> 4908 | 57.7 -> 119 |
| NARX_CFy | 369 -> 3000 (cap, 163 restoration iterations) | 914 -> 3822 | 23.2 -> 169 |
| henon_120 | 266 -> no output after restoration iteration 38 | 645 -> | 43.1 -> killed at 700 |
| lane_emden_120 | 84 -> restoration, out of memory | 183 -> | 25.3 -> killed at 125 |
| dirichlet_120 | 56 -> restoration, out of memory | 119 -> | 21.7 -> killed at 266 |
| robot_1600 | 35 -> 60 | 41 -> 73 | 0.64 -> 1.57 |
| gasoil_3200 | 14 -> 21 | 18 -> 27 | 0.62 -> 0.97 |
| pglib_opf_case2000_goc__sad | 53 -> 68 | 70 -> 71 | 1.60 -> 2.22 |
| qcqp1000-1nc | 177 -> 222, **another local optimum** (objective -1.72e7 instead of -2.66e7) | 300 -> 288 | 11.2 -> 14.4 |
| arki0003 | 328 -> 474 | 464 -> 512 | 0.54 -> 0.65 |
| rocket_12800 | 30 -> 33 | 35 -> 38 | 1.51 -> 1.73 |
| optmass | 28 -> 26 | 42 -> 36 | 0.59 -> 0.56 |
| arki0009 | 319 -> 329 | 344 -> 330 | 1.09 -> 1.07 |

On the 13 problems whose path does not change, the factorization counts are identical. None of them needed an
inertia correction in the first place. Their wall time is 0.97x on the six with more than 0.5 s in the linear
solver. That cannot come from the test, which changed no factorization there. These are runs of under 6 s,
where this is the size of run-to-run noise.

**Reproduced.** The second run of the changed problems (arm order reversed) gave the same picture: elec_400 and
clnlbeam lost again, steering_12800 again 23 -> 1195 iterations, and qcqp1000-1nc again at the other optimum.
robot_1600 took 85 iterations with the test (35 without), case2000 63 (53), arki0003 661 (289). The exact counts
move between runs, but the direction does not. The `off` arm moves too (arki0003: 328, then 289 iterations). This
IPOPT is stock 3.14.20, whose MA97 interface reads an uninitialised inertia count before the first accepted
factorization (`docs/ipopt-ma97-interface-numneg.md`). That count is only read on the inertia-check path, so it
can move the `off` arm but not the `nct` arm.

**Why it loses:** the test accepts steps that IPOPT would have regularized. With `nct`, regularized iterations drop
on several problems, for example 94 -> 24 on arki0003 and 11 -> 1 on case2000. But the steps it accepts are worse,
so IPOPT needs more iterations, and on steering_12800, elec_400 and clnlbeam it then needs many more
regularizations later (2 -> 414, 119 -> 198, 41 -> 1251 regularized iterations). On NARX_CFy, henon_120,
lane_emden_120 and dirichlet_120, the problems with the most inertia corrections, it ends in IPOPT's restoration
phase and never comes out. The factorizations the test saves are the cheap part. The iterations it costs are not.

**Without the primal regularization in the test** (`neg_curv_test_reg=no`, IPOPT's original form), on four of the
problems that decided the verdict:

| Problem | `off` | `nct`, `reg=yes` | `nct`, `reg=no` |
|---|---|---|---|
| elec_400 | 126 iterations, 17.6 s | 3000 (cap) | **lost**: "Error in step computation" after 2229 iterations |
| clnlbeam | 2586, 57.6 s | 3000 (cap) | **lost**: 3000 (cap) |
| steering_12800 | 23, 0.93 s | 1195, 56.5 s | 23, 0.94 s |
| svanberg | 34, 3.29 s | 314, 26.4 s | 55, 4.81 s |

`reg=no` avoids the steering_12800 blow-up but still loses elec_400 and clnlbeam, so it fails the same kill rule.

## smf runs out of memory where MA57 does not

lane_emden_120 and dirichlet_120 with the test were killed by the kernel's out-of-memory killer. henon_120 may be
the same problem short of the limit: its last iteration did not return for 9 minutes. That was not checked. The kernel log has
three kills of `ipopt` (lane_emden_120 once, dirichlet_120 twice), each at about 29.5 GB resident on a 32 GB machine,
all during IPOPT's restoration phase. A rerun with line-buffered output and the exit code: dirichlet_120 with smf
was killed again (signal 9, at restoration iteration 37). With CoinHSL MA57 and the same options, both problems
ran to the 600 s wall limit (lane_emden_120 136 iterations, 4 of them in restoration; dirichlet_120 264, 106 in
restoration). MA57's path differs from smf's, so it did not factor the same matrices; it shows only that the
restoration phase of these problems does not have to blow up. lane_emden_120 with
smf took another path in that rerun and also ran to 600 s (2311 iterations), so the blow-up depends on the matrix
reached.

With IPOPT's default settings smf solves both problems (`nlpm3`, and the v0.3.0 run), so these matrices are only
reached through the test so far. But a factorization that grows to 30 GB where MA57 stays small is an smf
robustness bug. The cause is not known yet. A delayed-pivot cascade on a restoration-phase KKT, like the
qcqp1500-1c case in `2026-11-11-qcqp1500-delay-cascade.md`, is the first thing to check. It needs the matrix captured (`SMF_KKT_DUMP_DIR`) and replayed. That is
separate work.

## robot_a, robot_b, robot_c

All three still stop at 3000 iterations in both arms. The test removes some factorizations (robot_a 5418 -> 3196,
robot_b 5668 -> 3781, robot_c 3891 -> 5186, so not even consistently), but the crawl is unchanged. After iteration 30
the median step is 1e-4 to 1e-3 with 8-10 line-search backtracks per iteration in both arms. That is the
`theta_max` cap described in `2026-11-11-robot-theta-max.md`, and inertia handling does not touch it.

## What this leaves

Nothing to build for the test. IPOPT's inertia check, and smf's exact inertia that feeds it, is worth keeping. The
cost of inertia corrections on NARX_CFy, henon_120 and lane_emden_120 (more than half of their factorizations are
retries in the v0.3.0 run) would have to be cut on the linear-solver side, for example by cheaper retries, not by
turning the check off. The out-of-memory case above is the one actionable result.
