# IPOPT with smf and with six other solvers on the AMPL-NLP benchmark problems

With MUMPS, the solver that most IPOPT packages ship, IPOPT takes 2.6 times as long as with smf at 1 thread each and 3.2 times at 8. With the other five solvers it takes 1.5 to 5.3 times as long. No solver solves a problem that smf does not.

These are our own runs of 45 problems from [Mittelmann's AMPL-NLP benchmark](https://plato.asu.edu/ftp/ampl-nlp.html), not results from that benchmark's site. They ran on a Core i9-12900K with Linux on 30 December 2026 to 1 January 2027, with the smf code of shortly before release 0.3.7.

## Average times

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/ipopt-solvers-dark.svg">
  <img alt="Average time of an IPOPT run with six solvers relative to smf with the same number of threads" src="../images/ipopt-solvers-light.svg">
</picture>

Wall time of the whole IPOPT run with each solver, divided by the time with smf at the same number of threads. Geometric mean over the problems that both solve:

| | threads | mean | without its most extreme problem | median | smf faster on | solved by smf only |
|---|---:|---:|---:|---:|---:|---|
| MA97 | 1 | 1.46 | 1.39 | 1.21 | 33 of 42 | |
| | 8 | 1.65 | 1.58 | 1.32 | 35 of 41 | WM_CFy |
| MKL PARDISO | 1 | 2.16 | 1.96 | 1.62 | 32 of 35 | 7 problems |
| | 8 | 1.92 | 1.73 | 1.36 | 31 of 36 | 6 problems |
| MA57 | 1 | 2.23 | 2.03 | 1.68 | 38 of 41 | clnlbeam |
| MUMPS | 1 | 2.57 | 2.22 | 2.45 | 38 of 42 | |
| | 8 | 3.18 | 2.76 | 2.24 | 39 of 41 | qcqp1500-1nc |
| MA27 | 1 | 2.63 | 2.45 | 1.87 | 36 of 40 | dtoc2, qcqp1500-1nc |
| SSIDS | 1 | 4.07 | 3.77 | 3.74 | 39 of 39 | optmass, qcqp1500-1nc, steering_12800 |
| | 8 | 5.33 | 4.60 | 4.86 | 41 of 41 | steering_12800 |

smf solves 42 of the 45 problems. On the other three (robot_a, robot_b, robot_c) IPOPT stops at 3000 iterations with every solver. PARDISO fails on corkscrw, marine_1600, NARX_CFy, pinene_3200, robot_1600 and steering_12800, and with 1 thread on WM_CFy too.

Not every failure is a wrong answer of the solver:

- **Memory limit:** MA97 at 8 threads fails on WM_CFy because of our limit of 13 GB. With 19 GB it got past that point and used 14 GB; we stopped that check after 7 minutes, so we do not know whether it would have finished within the hour. At 1 thread it used 8 GB and solved the problem.
- **Crash:** SSIDS fails on steering_12800 in the first factorization, also without a memory limit. At 8 threads it had used 21 GB by then.
- **Time limit:** MA27 on dtoc2 and qcqp1500-1nc, SSIDS at 1 thread on optmass and qcqp1500-1nc.
- **IPOPT gives up** (3000 iterations, a failed step or a diverging run): all failures of PARDISO, MUMPS at 8 threads on qcqp1500-1nc, MA57 on clnlbeam.

MA57 and MA27 have no threads of their own, so they have no 8-thread number.

## What to read into it

- **dtoc2 is extreme for MUMPS.** IPOPT takes the same 5 iterations with every solver that finishes it, but 2,410 s with MUMPS at 1 thread and 1,598 s at 8, against 2.5 s and 1.7 s with smf. MUMPS asks for more memory three times there and uses 6.4 GB. That one problem moves MUMPS's mean from 2.2 to 2.6 (1 thread) and from 2.8 to 3.2 (8 threads). gasoil_3200 and optmass are as extreme for some other solvers, which is why the table has a column without them.
- **Where smf is slower.** WM_CFy takes 2.9 times MA57's time, because IPOPT needs 851 iterations with smf and 250 with MA57. At 8 threads qcqp1500-1nc takes 1.6 times the time of MA97 and of PARDISO. All other losses are 5% or less.
- **Ties.** On several qcqp problems almost all of the time goes into function evaluations, so every solver takes about the same.
- **Small problems are missing.** Most of these problems are large. For a small one the linear solver is a small part of the time, and the gain is smaller.

## Setup

- **IPOPT:** 3.14.20 with its default options for each solver, except MA57, which has the options Mittelmann publishes. Limits: 3600 s and 13 GB per run. smf and MA57 ran first, with a limit of 7200 s and no memory limit; they are held to 3600 s here and used at most 1.6 GB.
- **Versions:** smf `7eabd87` with OpenBLAS, through IPOPT's MA97 interface; MA27, MA57 and MA97 from CoinHSL 2024.05.15; MUMPS 5.8.2; MKL PARDISO 2026.2; SSIDS 2025.09.18.
- **MUMPS** ran with the fastest of four combinations (OpenBLAS or MKL, GNU's or LLVM's OpenMP library), chosen on four of the problems: MKL with LLVM's. The MUMPS in your IPOPT package may be slower or faster than this.
- **Runs:** one, and two more when the first took less than 20 s; the median counts. The short problems with smf and MA57 ran three times. A problem counts as solved when IPOPT reports an optimal or acceptable point in every run.
- **Same speed on both days:** 32 problems ran again with smf together with the other solvers. They took 0.4% less time on average than in the first run.
- **Same answers:** the objectives agree to 1e-4 on every problem except WM_CFy, where the solvers end in different points (1.220 to 1.234).

The comparison with MA57 alone, also on a second machine, is in [this older page](2026-12-03-ipopt-ampl-nlp.md).

## Reproduce it

Times, iterations and exit messages of every solver on every problem are in [`benchmarks/results/ampl_nlp/all_solvers.csv`](../../benchmarks/results/ampl_nlp/all_solvers.csv). `python benchmarks/plot_readme.py --numbers-only` computes the table from it.
