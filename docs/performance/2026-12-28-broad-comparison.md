# smf against seven solvers on 699 matrices

Over 1,250 systems from 699 matrices, smf gives an accurate answer within twice the fastest solver's time on 93% of them, at 1 and at 8 threads. The next best solver, MA57, does so on 70% at 1 thread and 55% at 8.

smf is also faster than the best of the seven others picked afterwards for each system: it takes 0.92 of that pick's time at 1 thread and 0.80 at 8. The pick still wins on systems under 1,000 unknowns, as the table under [By size](#by-size) shows, and on the [QP systems](#where-smf-does-not-lead).

These are times of the development version of 30 December (`f5e2a1b`), which is part of release 0.3.7. The release itself was not measured. The code this page showed first, measured on 28 December and close to release 0.3.6, took 1.02 times as long at 1 thread and 1.04 times at 8. A version from before that (`c1b1a50`) took 1.24 and 1.30 times as long, mostly because its analysis took longer.

## Average times

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/solver-times-dark.svg">
  <img alt="Average time of six solvers relative to smf with the same number of threads" src="../images/solver-times-light.svg">
</picture>

Each solver's time divided by smf's time with the same number of threads, geometric mean over the systems that both solve accurately (their number in brackets):

| | 1 thread | 8 threads | 1 thread, 10,000 or more unknowns | 8 threads, 10,000 or more unknowns |
|---|---:|---:|---:|---:|
| MA57 | 1.46 (1,127) | | 1.83 (459) | |
| MA97 | 1.65 (1,107) | 2.08 (1,118) | 1.79 (435) | 2.51 (444) |
| MA27 | 2.13 (1,087) | | 3.83 (403) | |
| MUMPS | 3.00 (1,142) | 7.25 (1,143) | 3.96 (472) | 5.49 (476) |
| MKL PARDISO | 3.68 (1,036) | 3.80 (1,029) | 3.56 (393) | 2.88 (397) |
| SSIDS | 8.90 (1,169) | 10.97 (1,169) | 4.21 (484) | 5.33 (484) |

MA57 and MA27 have no threads of their own, so they have no 8-thread number. On small systems the times are mostly overhead, which is large for SSIDS, and for MUMPS with 8 threads. The right half of the table leaves those systems out. A system that one of the two solvers fails on does not count here; the tables below show how often that happens.

## 1 thread

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/solver-profile-1t-dark.svg">
  <img alt="Share of systems solved accurately within a time factor of the fastest solver, 1 thread" src="../images/solver-profile-1t-light.svg">
</picture>

| | fastest | within 2× | within 5× | accurate |
|---|---:|---:|---:|---:|
| **smf** | **59.5%** | **93.2%** | **96.6%** | **96.6%** |
| MA57 | 15.6% | 70.5% | 85.9% | 90.2% |
| MA97 | 2.9% | 66.6% | 81.9% | 88.6% |
| MA27 | 16.2% | 53.9% | 71.7% | 87.0% |
| MUMPS | 1.3% | 29.5% | 66.6% | 91.4% |
| MKL PARDISO | 0.3% | 9.3% | 54.3% | 82.9% |
| SSIDS | 0.3% | 8.6% | 28.6% | 93.5% |

## 8 threads

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/solver-profile-8t-dark.svg">
  <img alt="Share of systems solved accurately within a time factor of the fastest solver, 8 threads" src="../images/solver-profile-8t-light.svg">
</picture>

| | fastest | within 2× | within 5× | accurate |
|---|---:|---:|---:|---:|
| **smf** | **69.4%** | **93.0%** | **96.8%** | **96.8%** |
| MA57 (1 thread) | 9.8% | 55.2% | 79.3% | 90.2% |
| MA97 | 1.0% | 52.6% | 78.6% | 89.4% |
| MA27 (1 thread) | 14.6% | 47.8% | 67.2% | 87.0% |
| MUMPS | 0.4% | 4.9% | 36.0% | 91.5% |
| MKL PARDISO | 1.1% | 10.5% | 58.0% | 82.3% |
| SSIDS | 0.1% | 2.6% | 24.1% | 93.5% |

CHOLMOD ran on the 148 positive definite matrices only. It has no curve, but it counts when the fastest solver is picked. Where both are accurate, it takes 1.19 times as long as smf at 1 thread (144 matrices) and 1.73 times at 8 (146), geometric means.

## By size

smf's time divided by the time of the fastest accurate other solver on each system, geometric mean. Below 1 smf is faster. Only systems that smf and at least one other solver solve accurately count; the number is for 1 thread, and at 8 threads it is 2 more.

| unknowns | systems | 1 thread | 8 threads | 1 thread, 10 ms shift | 8 threads, 10 ms shift |
|---|---:|---:|---:|---:|---:|
| under 1,000 | 278 | 1.11 | 1.09 | 1.00 | 0.99 |
| 1,000 to 10,000 | 415 | 0.91 | 0.79 | 0.96 | 0.93 |
| 10,000 to 50,000 | 306 | 0.90 | 0.76 | 0.90 | 0.81 |
| 50,000 to 150,000 | 125 | 0.77 | 0.62 | 0.78 | 0.65 |
| 150,000 and more | 57 | 0.71 | 0.51 | 0.72 | 0.52 |
| all | 1,181 | 0.92 | 0.80 | 0.92 | 0.85 |

The shifted columns add 10 ms to both times before dividing, as our other boards do. That gives little weight to systems that take only a few milliseconds, where the plain ratio counts every system the same.

## Where smf does not lead

- **Systems under 1,000 unknowns.** smf takes 1.11 times the time of the best other solver at 1 thread and 1.09 times at 8. MA27 and smf are each within twice the fastest time on 87% of them.
- **QP systems.** smf takes 1.07 times the time of the best other solver at 1 thread and 1.01 times at 8, and at 1 thread MA27 is the fastest on 39% of them, about as many as smf.
- **Single matrices.** smf takes more than twice the time of the best other solver on 43 systems at 1 thread and 47 at 8. On one, `uni_chimera_i1` at 8 threads, MUMPS gets an accurate answer and smf runs out of its memory limit.
- **Many factorizations with one analysis.** These times are mostly of one analysis, one factorization and one solve, and a short analysis is a large part of smf's lead. A program that analyses once and factors many times gains less. For IPOPT, see [the times inside IPOPT](2026-12-03-ipopt-ampl-nlp.md).

## Tuning

The changes that shorten smf's analysis were tuned on 469 of these 699 matrices. The other 230 come from problem families that we kept apart. They are not a perfectly clean test: a few of them were looked at late in this work, and 24 are also in our 78-matrix board, which we have used for a long time. On those 230:

| | smf within 2× | MA57 within 2× | smf's time (best other solver = 1) |
|---|---:|---:|---:|
| 1 thread | 88% | 68% | 0.94 |
| 8 threads | 89% | 54% | 0.82 |

## Setup

- **Matrices:** 379 symmetric matrices from SuiteSparse, 138 QPs (Maros-Meszaros), 104 LPs (Netlib, Meszaros, Mittelmann), 33 systems recorded from IPOPT and control problems, and 45 hard matrices from our own board.
- **QP and LP systems** use the real problem matrices with a made-up interior-point diagonal, because no solver run was recorded for them.
- **Systems:** each indefinite matrix runs with two pivot tolerances, 0.01 and IPOPT's 1e-8. Positive definite matrices run once. That gives 1,250 systems.
- **Time:** analysis, factorization, solve and refinement, median of three runs, or of one run if it took over 40 s. The 33 recorded systems time one analysis and five steps with new values.
- **Refinement:** with IPOPT's tolerance the benchmark refines every solver's answer in the same way, with up to three steps. With 0.01 it does not refine. On top of that, smf checks each answer itself at both settings and refines the ones that are not accurate enough: 51 of 699 systems with 0.01 and 153 of 551 with IPOPT's tolerance, at 1 thread. MKL PARDISO keeps its own automatic steps. All of this time is included.
- **Accurate** means a normwise backward error of at most 1e-10 and a componentwise one of at most 1e-8 in every run. Runs over 120 s or 16 GB count as not solved; for smf the limit was 14 GB, except on two matrices at 8 threads.
- **Machine:** Core i9-12900K, Linux, one run at a time on its performance cores. The other solvers ran on 27 December 2026, smf on 30 December, and MUMPS and MKL PARDISO again on 31 December for their 1-thread times. An older smf build that ran on 27 and 28 December took the same time within 0.5% on average; it was not run again on 30 December.
- **Versions:** smf at `f5e2a1b` (after v0.3.6) with OpenBLAS; MA27, MA57 and MA97 from CoinHSL 2024.5.15, MKL PARDISO 2026.2, MUMPS 5.8.2 and CHOLMOD 5.4.0 with MKL; SSIDS 2025.09.18 with OpenBLAS. MA27 and MA57 have no threads of their own, so their 1-thread times count at 8 threads too.
- **OpenMP library:** MUMPS and MKL PARDISO first ran with GNU's library. With LLVM's, MUMPS takes 11% less time at 1 thread and PARDISO 3% less, so this page uses LLVM's for the 1-thread times of both. At 8 threads a check on 40 of the matrices showed no gain from it (MUMPS is about 5% faster with GNU's), so those times are the first ones.
- **Two systems updated:** `bloweybl` and `dtoc` with 0.01 ran over 120 s at `f5e2a1b`. With [#170](https://github.com/danlil240/smf-solver/pull/170) smf finishes the factorization of both in about 10 ms or less (checked on a Ryzen 9 9950X3D), so the table lists them as inaccurate and no longer as a timeout. No solver gives an accurate answer on either, so no other number on this page changes.
- **Singular matrices:** smf runs with `continue_on_singular` on and `exact_zero_pivots` off. 21 singular matrices were run again for MA27 and MUMPS with their answers checked, because the benchmark first counted the report "singular" as a failure for them. Those runs of MUMPS used GNU's OpenMP library.

This is a different set from the 78-matrix board in [benchmarks.md](../benchmarks.md), which holds only hard and IPOPT-type matrices and where smf's lead is larger (0.67 at 1 thread, 0.50 at 8).

## Reproduce it

The time or failure of every solver on every system is in [`benchmarks/results/broad_20261230/times.csv`](../../benchmarks/results/broad_20261230/times.csv), in milliseconds. `python benchmarks/plot_readme.py` prints the shares in the first two tables from it and draws the charts with [Spectra](https://github.com/danlil240/Spectra). With `--numbers-only` it draws nothing and needs only the Python standard library.
