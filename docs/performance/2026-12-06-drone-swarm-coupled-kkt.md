# Drone swarms: a KKT that couples every robot at every node (2026-12-06)

**Question:** the robotics problems measured so far are one robot, or three drones. A swarm planned as one
problem, with a collision constraint between every pair of drones at every node, couples all the drones' blocks
of the KKT at each time step. Do smf's ordering and threading still hold up, or is there a new loss against MA57
and MUMPS?

**Verdict: smf holds up, with one small loss.**
- **Large swarms (12 and 24 drones):** smf is the fastest solver. Per factorization it beats MA57 1.2-1.7x on one
  core, and 3.4-8.8x with 8 cores against MA57's best. CasADi's bundled MUMPS (IPOPT's default MUMPS
  settings) does not solve any swarm of six or more drones, at 8 threads or at 1.
- **New loss, small swarms on one core:** at 6 drones IPOPT+smf spends more time in the linear solver than
  IPOPT+MA57 (1.53 s against 1.06 s at N = 100). The cause is the back-solve, not the factorization, and all of it
  is the plugin's slack-pair elimination (`SMF_SLACK_ELIM=auto`), which arms on these problems. With elimination
  off, smf is faster than MA57 in the linear solver there too (0.99 s against 1.06 s). The one cell where smf's
  linear solver stays slower is the original 3-drone problem at N = 100 on one core (0.30 s against 0.26 s; a
  KKT of 9,579 rows, the size where multifrontal overhead shows).

## The problem

`benchmarks/robotics/p_drone_swap.py` takes a drone count (`build(N, seed, n_drones)`; 3 is the default and gives
exactly the problem used before). D quadrotors (12 states, 4 rotor thrusts, RK4 multiple shooting) start on a
circle and fly to the opposite point around a central pillar, at minimum energy. Every node keeps every pair of
drones at least 0.8 m apart: D(D-1)/2 constraints per node, each tying two drones' positions. Where neighbours
would start closer than 1.5 x 0.8 m, the circle widens (24 drones: radius 4.6 m instead of 3 m), and the horizon
grows with the radius to keep the same speeds.

| Drones | N | KKT order | KKT nonzeros (lower) |
|---:|---:|---:|---:|
| 3 | 50 / 100 | 4,779 / 9,579 | 32,604 / 65,604 |
| 6 | 50 / 100 | 10,440 / 20,940 | 70,500 / 141,900 |
| 12 | 50 / 100 | 24,408 / 49,008 | 162,168 / 326,568 |
| 24 | 50 / 100 | 62,928 / 126,528 | 409,008 / 824,208 |

Every solve that converged ended at the same objective for all solvers (to 6 digits) with every pair at least
0.8 m apart.

## Setup

- i9-12900K, Linux. CasADi 3.8.2's IPOPT 3.14 with: the smf v0.3.0 plugin (`linear_solver=ma97`), CoinHSL
  2024.05.15 MA57 (OpenBLAS), and CasADi's bundled MUMPS.
- 8 threads on the 8 P-cores, and 1 thread on one P-core. IPOPT options as in the robotics suite
  (`tol=1e-8`, `max_iter=3000`, `max_cpu_time=600`). The smf runs use the suite's default, `SMF_SLACK_ELIM=auto`,
  unless a row says `off`.
- At 8 threads, smf and MA57 ran 3 times per cell (median shown; repeats agree within 1-3%), MUMPS once. At 1
  thread, one run (MUMPS only at D = 6 and 12, N = 50).
- The linear solver's time is IPOPT's `PDSystemSolverTotal` (factorization, back-solves and IPOPT's own work
  around them). Factorization time is IPOPT's `LinearSystemFactorization`, which IPOPT's MUMPS interface does not
  fill in. "Trials" is IPOPT's count of factorizations, inertia corrections included.

Records: `benchmarks/robotics/results/swarm_8t.jsonl`, `swarm_1t.jsonl` and `swarm_slack_off.jsonl` (the
`slack_elim` field); runner `benchmarks/robotics/multi_agent.py`.

## Result

Factorization time per factorization (ms), and the linear solver's total (s):

| D | N | smf 1T | MA57 1T | smf 8T | MA57 8T | smf 8T vs best MA57 | linear solver 8T: smf / best MA57 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 50 | 2.7 | 3.0 | 1.7 | 3.0 | **1.73x** | 0.074 / 0.107 s |
| 3 | 100 | 6.8 | 5.7 | 4.1 | 5.6 | **1.37x** | 0.277 / 0.256 s (smf 34 iterations, MA57 27) |
| 6 | 50 | 5.3 | 7.1 | 3.7 | 7.0 | **1.90x** | 0.322 / 0.386 s |
| 6 | 100 | 11.7 | 14.2 | 6.4 | 15.2 | **2.21x** | 0.662 / 1.062 s |
| 12 | 50 | 22.5 | 27.2 | 7.0 | 25.3 | **3.60x** | 0.740 / 1.914 s |
| 12 | 100 | 87.9 | 105.5 | 27.3 | 111.9 | **3.87x** | 3.12 / 9.88 s |
| 24 | 50 | 116.7 | 144.7 | 35.7 | 120.5 | **3.38x** | 15.2 / 49.9 s |
| 24 | 100 | 429.6 | 741.2 | 84.6 | 715.1* | **8.76x** | 19.9 / 134.4 s |

\* MA57 at 8 threads on D = 24, N = 100 stopped at IPOPT's `max_cpu_time` (600 s of CPU over its BLAS threads,
133 s of wall) after 104 iterations, so the table uses its 1-thread run as the best MA57 for that row.

- **Ordering:** on one core smf factors 1.2-1.7x faster than MA57 from 6 drones up, the gap growing with the
  swarm (D = 24, N = 100: 1.73x). The pairwise coupling does not hurt smf's ordering. The 3-drone, N = 100 cell is
  the one place smf's factorization is slower on one core (6.8 against 5.7 ms).
- **Threads:** smf's factorization gains 5.1x from 1 to 8 threads at D = 24, N = 100 and 3.2-3.3x at D = 12 and
  D = 24, N = 50. MA57 gains nothing from 8 BLAS threads (D = 24, N = 100: 741 -> 715 ms).
- **Same paths:** smf and MA57 take the same number of iterations, or one apart, in 13 of the 16 smf/MA57 cell
  pairs (the others: D = 3, N = 100 at 8 threads, 34 against 27; D = 24, N = 100, 131 against 116 at 1 thread and
  the capped MA57 run at 8). The D = 24 cells ask for about two factorizations per iteration (inertia corrections) with
  either solver, so this is the problem, not a solver.
- **MUMPS** (CasADi's bundled build, IPOPT's default MUMPS options) solves the 3-drone swarm (slowest of the
  three), and fails everything from 6 drones up: IPOPT wanders for 350-2900 iterations until the CPU limit (D = 6,
  12). At 1 thread, so without the CPU limit counting 8 threads, it does the same: D = 6, N = 50 stops at 3000
  iterations and D = 12, N = 50 at the CPU limit after 1401. At 8 threads on D = 24 it manages 63 iterations (N = 50)
  and 5 (N = 100) before the limit.

## The back-solve loss on small swarms

| Cell | smf back-solve | MA57 back-solve | smf factor | MA57 factor | linear solver: smf / MA57 |
|---|---:|---:|---:|---:|---:|
| D = 6, N = 50, 1T | 0.200 s | 0.044 s | 0.252 s | 0.339 s | 0.462 / 0.392 s |
| D = 6, N = 100, 1T | 0.703 s | 0.094 s | 0.797 s | 0.951 s | 1.532 / 1.062 s |
| D = 12, N = 50, 1T | 0.740 s | 0.177 s | 1.574 s | 1.852 s | 2.052 / 2.049 s |
| D = 12, N = 100, 8T | 0.687 s (`off`: 0.432) | 0.649 s | 2.400 s (`off`: 2.359) | 9.846 s | 3.118 (`off`: 2.790) / 10.54 s |
| D = 24, N = 100, 8T (MA57: 1T) | 4.050 s (`off`: 1.935) | 4.322 s | 15.41 s (`off`: 16.29) | 130.5 s | 19.89 (`off`: 18.49) / 134.4 s |

The swarm's collision and pillar constraints are inequalities, so IPOPT adds a slack for each, and the plugin's
`auto` rule eliminates the slack pairs when they are at least a fifth of the rows. Here that saves at most 5% of
the factorization and makes the back-solve 1.6-2.1x slower at 8 threads and up to 7.6x slower on one core. With elimination off, the linear solver is 7-11% faster at D = 12 and
D = 24 (8 threads).

On one core, elimination off against `auto` (linear solver total; MA57 for reference):

| Cell, 1T | smf `auto` | smf `off` | MA57 |
|---|---:|---:|---:|
| D = 3, N = 50 | 0.104 s | 0.106 s | 0.108 s |
| D = 3, N = 100 | 0.301 s | 0.299 s | 0.259 s |
| D = 6, N = 50 | 0.462 s | 0.332 s (38 iterations, `auto` 34) | 0.392 s |
| D = 6, N = 100 | 1.532 s | 0.993 s | 1.062 s |
| D = 12, N = 50 | 2.052 s | 1.797 s | 2.049 s |
| D = 12, N = 100 | 8.486 s | 8.336 s | 9.883 s |
| D = 24, N = 50 | 44.78 s (170 iterations) | 16.44 s (85 iterations) | 52.62 s (169 iterations) |
| D = 24, N = 100 | **85.69 s** | 90.74 s | 134.35 s |

The elimination pays only on the largest swarm on one core (5.5%, from a 10% cheaper factorization); everywhere
else it costs up to 1.5x. At D = 24, N = 50 the path changed with the setting (85 against 170 iterations), so that
row says nothing about either setting's cost per iteration.

## What this leaves

- No ordering or threading work is needed for coupled multi-robot problems. smf's lead grows with the coupling.
- The `SMF_SLACK_ELIM=auto` rule picks elimination on swarms, where it mostly loses: it saves at most 10% of the
  factorization and multiplies the back-solve by up to 7.6x. In the robotics suite it armed on truck_trailer only.
  A rule that also prices the back-solve would remove the small-swarm loss. That is a follow-up, not part of this
  probe.
