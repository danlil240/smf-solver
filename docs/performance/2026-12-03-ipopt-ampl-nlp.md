# IPOPT with smf and with MA57 on the AMPL-NLP benchmark problems

IPOPT solves these problems 1.5 to 1.8 times faster with smf than with MA57 by the means below, and solves as many of them or one more. Counting every problem equally, it is 2.2 times faster on the i9 with 1 thread each, and faster on 38 of 41 problems. [Another page](2027-01-01-ipopt-all-solvers.md) compares smf with MUMPS and four more solvers on the same problems.

The problems are the 45 publicly available ones of [Mittelmann's AMPL-NLP benchmark](https://plato.asu.edu/ftp/ampl-nlp.html), all but nql180 and qssp180. These are our own runs, not results from that benchmark's site. The i9 was measured on 30 December on Linux, shortly before release 0.3.7, and the Ryzen on 3 December on Windows with an older version of smf. Compare the solvers within a machine, not the machines with each other.

Mean wall time in seconds (shifted geometric mean, 10 s shift):

| Machine | Linear solver | Solved, of 45 | Mean, a failure counted as 7200 s | Mean over the problems all three solve |
|---|---|---:|---:|---:|
| Ryzen 9 9950X3D | MA57 | 42 | 45.9 | 29.5 |
| | smf, 1 thread | 42 | 30.7 | 18.1 |
| | smf, 8 threads | 42 | 29.0 | 16.8 |
| Core i9-12900K | MA57 | 41 | 51.3 | 28.5 |
| | smf, 1 thread | 42 | 30.8 | 18.4 |
| | smf, 8 threads | 42 | 27.1 | 15.5 |

All three solve 42 problems on the Ryzen and 41 on the i9.

Where smf is not faster:

- **WM_CFy on the i9:** 2.9 times MA57's time with 1 thread and 2.6 times with 8. IPOPT needed 851 and 695 iterations with smf and 250 with MA57, and most of the time goes into function evaluations. On the Ryzen it was the other way round (408 iterations with smf on 1 thread, 556 with MA57), and smf was faster.
- **qcqp1500-1nc:** 1.05 times MA57's time with 1 thread and 1.4 times with 8 on the i9, and 1.5 times with 1 thread on the Ryzen. The iterations differ here too.
- **Ties on the i9:** on dtoc1nd, qcqp500-3c, qcqp500-3nc, qcqp750-2c and qcqp750-2nc the times are within about 1%, because almost all of the time goes into function evaluations and other work outside the linear solver. On dtoc1nd MA57 is ahead by 1%.
- **qcqp1000-1nc on the Ryzen:** slightly slower with 1 thread.

The average is not carried by one problem: without gasoil_3200 (98 times faster) it is 2.0. On the 38 problems where the iteration counts are within 10% of each other it is 2.4.

## Setup and limits

- IPOPT 3.14.20 with a limit of 7200 s. smf was loaded through IPOPT's MA97 interface.
- **i9:** Linux, smf `7eabd87`, OpenBLAS 0.3.32 for smf and MA57.
- **Ryzen:** Windows, smf `aade99b` with Intel MKL.
- MA57 came from CoinHSL 2024.5.15 with the options Mittelmann publishes and its OpenBLAS held to one thread. With OpenBLAS's default threads it was slower (51.7 s on the Ryzen and 84.7 s on the i9, on 3 December on Windows).
- robot_a, robot_b and robot_c stop at 3000 iterations with every linear solver. clnlbeam does so with MA57 on the i9 only.
- On the i9 the 32 short problems ran three times and the median counts; the 13 long ones ran once. On the Ryzen each run was made once. On a few problems (WM_CFy, clnlbeam, qcqp1500-1nc) the number of iterations changes with the linear solver and the machine, so part of a ratio there is luck.
- This page first showed i9 times of 3 December, on Windows with MKL. There smf with 1 thread was 2.5 times faster on average and faster on 40 of 41 problems. System, BLAS, MA57 build and smf version all changed since, so the two runs do not show how smf itself changed.

## Reproduce it

The times, iterations and exit messages per problem are in [`benchmarks/results/ampl_nlp/per_problem.csv`](../../benchmarks/results/ampl_nlp/per_problem.csv), and `score.py` next to it computes the table. [`packaging/mittelmann/`](../../packaging/mittelmann/) builds IPOPT with smf on Linux and runs a folder of `.nl` files. That build uses the native interface, and we have not timed this set with it.
