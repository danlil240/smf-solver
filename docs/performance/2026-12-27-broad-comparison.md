# smf against seven solvers on 699 matrices

Over 1,250 systems from 699 matrices, smf gives an accurate answer within twice the fastest solver's time on 84% of them, at 1 and at 8 threads. The next best solver, MA57, does so on 75% at 1 thread and 65% at 8.

No single other solver is that good, but the best of the seven, picked afterwards for each system, is a harder rival: smf takes 1.14 times its time at 1 thread and 1.05 times at 8. smf is slower than it on small systems and faster on large ones, as the table under [By size](#by-size) shows.

## 1 thread

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/solver-profile-1t-dark.svg">
  <img alt="Share of systems solved accurately within a time factor of the fastest solver, 1 thread" src="../images/solver-profile-1t-light.svg">
</picture>

| | fastest | within 2× | within 5× | accurate |
|---|---:|---:|---:|---:|
| **smf** | **34.9%** | **84.2%** | **93.4%** | **93.8%** |
| MA57 | 26.6% | 75.1% | 87.4% | 90.2% |
| MA97 | 9.0% | 69.1% | 82.8% | 88.6% |
| MA27 | 21.1% | 58.7% | 72.7% | 87.0% |
| MUMPS | 1.1% | 27.4% | 64.5% | 91.4% |
| MKL PARDISO | 0.7% | 11.6% | 60.7% | 82.9% |
| SSIDS | 0.6% | 10.1% | 34.9% | 93.5% |

## 8 threads

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/solver-profile-8t-dark.svg">
  <img alt="Share of systems solved accurately within a time factor of the fastest solver, 8 threads" src="../images/solver-profile-8t-light.svg">
</picture>

| | fastest | within 2× | within 5× | accurate |
|---|---:|---:|---:|---:|
| **smf** | **44.2%** | **84.0%** | **93.3%** | **93.7%** |
| MA57 (1 thread) | 21.6% | 64.6% | 82.0% | 90.2% |
| MA97 | 6.6% | 59.6% | 80.6% | 89.4% |
| MA27 (1 thread) | 19.4% | 55.4% | 69.9% | 87.0% |
| MUMPS | 0.6% | 9.0% | 42.7% | 91.5% |
| MKL PARDISO | 1.9% | 16.3% | 65.1% | 82.3% |
| SSIDS | 0.2% | 4.4% | 31.9% | 93.5% |

CHOLMOD ran on the 148 positive definite matrices only. It has no curve, but it counts when the fastest solver is picked.

## By size

smf's time divided by the time of the fastest accurate other solver on each system, geometric mean. Below 1 smf is faster. Only systems that smf and at least one other solver solve accurately count.

| unknowns | systems | 1 thread | 8 threads | 1 thread, 10 ms shift | 8 threads, 10 ms shift |
|---|---:|---:|---:|---:|---:|
| under 1,000 | 277 | 1.28 | 1.30 | 1.00 | 1.00 |
| 1,000 to 10,000 | 413 | 1.08 | 1.01 | 1.00 | 0.99 |
| 10,000 to 50,000 | 304 | 1.25 | 1.11 | 1.07 | 0.98 |
| 50,000 to 150,000 | 121 | 0.93 | 0.77 | 0.92 | 0.77 |
| 150,000 and more | 55 | 0.83 | 0.65 | 0.83 | 0.65 |
| all | 1,170 | 1.14 | 1.05 | 1.00 | 0.95 |

The shifted columns add 10 ms to both times before dividing, as our other boards do. That gives little weight to systems that take only a few milliseconds, where the plain ratio counts every system the same.

## Where smf does not lead

- On systems under 50,000 unknowns, picking the best other solver for each system beats smf at 1 thread.
- With the IPOPT pivoting setting at 1 thread, MA57 is the fastest solver on 45% of the systems and smf on 28%. Within twice the fastest time smf leads, 89% to 80%.
- On the QP and LP systems at 1 thread, MA57 is slightly ahead within twice the fastest time (78.1% to 77.1%), and MA27 and MA57 are the fastest more often than smf at both thread counts.
- smf's losses are mostly in the analysis: on matrices of 10,000 to 50,000 unknowns it spends more time on choosing an ordering and a scaling than the best other solver does.

## Setup

- **Matrices:** 379 symmetric matrices from SuiteSparse, 138 QPs (Maros-Meszaros), 104 LPs (Netlib, Meszaros, Mittelmann), 33 systems recorded from IPOPT and control problems, and 45 hard matrices from our own board. We use part of the last two sets, 78 matrices, to tune smf.
- **QP and LP systems** use the real problem matrices with a made-up interior-point diagonal, because no solver run was recorded for them.
- **Systems:** each indefinite matrix runs with two pivot tolerances, 0.01 and IPOPT's 1e-8. Positive definite matrices run once. That gives 1,250 systems.
- **Time:** analysis, factorization, solve and refinement, median of three runs, or of one run if it took over 40 s. The 33 recorded systems time one analysis and five steps with new values.
- **Refinement:** with IPOPT's tolerance every solver gets the same refinement of up to three steps. With 0.01 none is added, and MKL PARDISO keeps its own automatic steps; smf did not refine in any of these runs.
- **Accurate** means a normwise backward error of at most 1e-10 and a componentwise one of at most 1e-8 in every run. Runs over 120 s or 16 GB count as not solved.
- **Machine:** Core i9-12900K, Linux, one run at a time on its performance cores.
- **Versions:** smf from the main branch at `c1b1a50` (after v0.3.5) with OpenBLAS; MA27, MA57 and MA97 from CoinHSL 2024.5.15, MKL PARDISO 2026.2, MUMPS 5.8.2 and CHOLMOD 5.4.0 with MKL; SSIDS 2025.09.18 with OpenBLAS. MA27 and MA57 have no threads of their own, so their 1-thread times count at 8 threads too.
- 21 singular matrices were run again for smf, MA27 and MUMPS with their answers checked, because the benchmark first counted the report "singular" as a failure for these three.

This is a different set from the 78-matrix board in [benchmarks.md](../benchmarks.md), which holds only hard and IPOPT-type matrices and where smf's lead is larger (0.67 at 1 thread, 0.50 at 8).

## Reproduce it

The time or failure of every solver on every system is in [`benchmarks/results/broad_20261227/times.csv`](../../benchmarks/results/broad_20261227/times.csv), in milliseconds. `python benchmarks/plot_readme.py` draws the charts and prints the tables from it.
