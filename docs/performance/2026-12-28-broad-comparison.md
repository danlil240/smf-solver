# smf against seven solvers on 699 matrices

Over 1,250 systems from 699 matrices, smf gives an accurate answer within twice the fastest solver's time on 93% of them, at 1 and at 8 threads. The next best solver, MA57, does so on 71% at 1 thread and 58% at 8.

smf is also faster than the best of the seven others picked afterwards for each system: it takes 0.93 of that pick's time at 1 thread and 0.84 at 8. The pick still wins on systems under 1,000 unknowns, as the table under [By size](#by-size) shows, and on the [QP systems](#where-smf-does-not-lead).

These are times of the development version after release 0.3.5. The version before this change (`c1b1a50`) took 1.22 times as long at 1 thread and 1.25 times at 8 on the same systems, mostly because its analysis took longer.

## 1 thread

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/solver-profile-1t-dark.svg">
  <img alt="Share of systems solved accurately within a time factor of the fastest solver, 1 thread" src="../images/solver-profile-1t-light.svg">
</picture>

| | fastest | within 2× | within 5× | accurate |
|---|---:|---:|---:|---:|
| **smf** | **56.8%** | **92.9%** | **96.6%** | **96.6%** |
| MA57 | 17.1% | 71.4% | 86.2% | 90.2% |
| MA97 | 3.5% | 66.8% | 82.2% | 88.6% |
| MA27 | 17.1% | 55.3% | 71.8% | 87.0% |
| MUMPS | 1.0% | 21.3% | 62.5% | 91.4% |
| MKL PARDISO | 0.3% | 9.5% | 54.2% | 82.9% |
| SSIDS | 0.3% | 9.0% | 30.0% | 93.5% |

## 8 threads

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/solver-profile-8t-dark.svg">
  <img alt="Share of systems solved accurately within a time factor of the fastest solver, 8 threads" src="../images/solver-profile-8t-light.svg">
</picture>

| | fastest | within 2× | within 5× | accurate |
|---|---:|---:|---:|---:|
| **smf** | **65.7%** | **92.9%** | **96.9%** | **96.9%** |
| MA57 (1 thread) | 12.5% | 58.2% | 79.5% | 90.2% |
| MA97 | 1.1% | 54.6% | 79.0% | 89.4% |
| MA27 (1 thread) | 15.2% | 50.2% | 68.2% | 87.0% |
| MUMPS | 0.4% | 5.8% | 37.1% | 91.5% |
| MKL PARDISO | 1.5% | 11.0% | 59.9% | 82.3% |
| SSIDS | 0.1% | 3.0% | 25.0% | 93.5% |

CHOLMOD ran on the 148 positive definite matrices only. It has no curve, but it counts when the fastest solver is picked.

## By size

smf's time divided by the time of the fastest accurate other solver on each system, geometric mean. Below 1 smf is faster. Only systems that smf and at least one other solver solve accurately count; the number is for 1 thread, and at 8 threads it is 2 more.

| unknowns | systems | 1 thread | 8 threads | 1 thread, 10 ms shift | 8 threads, 10 ms shift |
|---|---:|---:|---:|---:|---:|
| under 1,000 | 278 | 1.12 | 1.11 | 1.00 | 1.00 |
| 1,000 to 10,000 | 415 | 0.92 | 0.82 | 0.96 | 0.94 |
| 10,000 to 50,000 | 306 | 0.92 | 0.81 | 0.91 | 0.83 |
| 50,000 to 150,000 | 125 | 0.78 | 0.64 | 0.80 | 0.67 |
| 150,000 and more | 57 | 0.72 | 0.53 | 0.72 | 0.54 |
| all | 1,181 | 0.93 | 0.84 | 0.93 | 0.87 |

The shifted columns add 10 ms to both times before dividing, as our other boards do. That gives little weight to systems that take only a few milliseconds, where the plain ratio counts every system the same.

## Where smf does not lead

- **Systems under 1,000 unknowns.** smf takes 1.12 times the time of the best other solver at 1 thread and 1.11 times at 8. MA27 is within twice the fastest time on 88% of them and smf on 86%.
- **QP systems.** smf takes 1.08 times the time of the best other solver at 1 thread and 1.04 times at 8, and at 1 thread MA27 is the fastest on 41% of them against 35% for smf.
- **Single matrices.** smf takes more than twice the time of the best other solver on 47 systems at 1 thread and 50 at 8. On one, `uni_chimera_i1` at 8 threads, MUMPS gets an accurate answer and smf runs out of its memory limit.
- **Many factorizations with one analysis.** These times are mostly of one analysis, one factorization and one solve, and a short analysis is a large part of smf's lead. A program that analyses once and factors many times gains less. For IPOPT, see [the times inside IPOPT](2026-12-03-ipopt-ampl-nlp.md).

## Tuning

The changes that shorten smf's analysis were tuned on 469 of these 699 matrices. The other 230 come from problem families that we kept apart. They are not a perfectly clean test: a few of them were looked at late in this work, and 24 are also in our 78-matrix board, which we have used for a long time. On those 230:

| | smf within 2× | MA57 within 2× | smf's time (best other solver = 1) |
|---|---:|---:|---:|
| 1 thread | 88% | 69% | 0.95 |
| 8 threads | 88% | 57% | 0.84 |

## Setup

- **Matrices:** 379 symmetric matrices from SuiteSparse, 138 QPs (Maros-Meszaros), 104 LPs (Netlib, Meszaros, Mittelmann), 33 systems recorded from IPOPT and control problems, and 45 hard matrices from our own board.
- **QP and LP systems** use the real problem matrices with a made-up interior-point diagonal, because no solver run was recorded for them.
- **Systems:** each indefinite matrix runs with two pivot tolerances, 0.01 and IPOPT's 1e-8. Positive definite matrices run once. That gives 1,250 systems.
- **Time:** analysis, factorization, solve and refinement, median of three runs, or of one run if it took over 40 s. The 33 recorded systems time one analysis and five steps with new values.
- **Refinement:** with IPOPT's tolerance the benchmark refines every solver's answer in the same way, with up to three steps. With 0.01 it does not refine. On top of that, smf checks each answer itself at both settings and refines the ones that are not accurate enough: 51 of 699 systems with 0.01 and 188 of 551 with IPOPT's tolerance, at 1 thread. MKL PARDISO keeps its own automatic steps. All of this time is included.
- **Accurate** means a normwise backward error of at most 1e-10 and a componentwise one of at most 1e-8 in every run. Runs over 120 s or 16 GB count as not solved; for smf at 8 threads the limit was 14 GB on all but two matrices.
- **Machine:** Core i9-12900K, Linux, one run at a time on its performance cores. The other solvers ran on 27 December 2026 and smf on 28 December. An older smf build that ran on both days took the same time within 0.5% on average.
- **Versions:** smf from pull request [#148](https://github.com/danlil240/smf-solver/pull/148) at `39cd473` (after v0.3.5) with OpenBLAS; MA27, MA57 and MA97 from CoinHSL 2024.5.15, MKL PARDISO 2026.2, MUMPS 5.8.2 and CHOLMOD 5.4.0 with MKL; SSIDS 2025.09.18 with OpenBLAS. MA27 and MA57 have no threads of their own, so their 1-thread times count at 8 threads too.
- **Singular matrices:** smf runs with `continue_on_singular` on and `exact_zero_pivots` off. 21 singular matrices were run again for MA27 and MUMPS with their answers checked, because the benchmark first counted the report "singular" as a failure for them.

This is a different set from the 78-matrix board in [benchmarks.md](../benchmarks.md), which holds only hard and IPOPT-type matrices and where smf's lead is larger (0.67 at 1 thread, 0.50 at 8).

## Reproduce it

The time or failure of every solver on every system is in [`benchmarks/results/broad_20261228/times.csv`](../../benchmarks/results/broad_20261228/times.csv), in milliseconds. `python benchmarks/plot_readme.py` draws the charts and prints the tables from it.
