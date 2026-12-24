# IPOPT with smf and with MA57 on the AMPL-NLP benchmark problems

IPOPT solves these problems 1.6 to 2.0 times faster with smf than with MA57, and solves as many of them or one more.

The problems are the 45 publicly available ones of [Mittelmann's AMPL-NLP benchmark](https://plato.asu.edu/ftp/ampl-nlp.html), all but nql180 and qssp180. These are our own runs, not results from that benchmark's site.

Mean wall time in seconds (shifted geometric mean, 10 s shift):

| Machine | Linear solver | Solved, of 45 | Mean, a failure counted as 7200 s | Mean over the problems all three solve |
|---|---|---:|---:|---:|
| Ryzen 9 9950X3D | MA57 | 42 | 45.9 | 29.5 |
| | smf, 1 thread | 42 | 30.7 | 18.1 |
| | smf, 8 threads | 42 | 29.0 | 16.8 |
| Core i9-12900K | MA57 | 41 | 62.6 | 36.3 |
| | smf, 1 thread | 42 | 33.9 | 20.7 |
| | smf, 8 threads | 42 | 32.0 | 18.4 |

All three solve 42 problems on the Ryzen and 41 on the i9.

With 8 threads smf was faster than MA57 on every problem that all three solve and that takes more than a second. With 1 thread it was slower on qcqp1500-1nc on both machines (1.4 and 1.5 times MA57's time) and slightly on qcqp1000-1nc on the Ryzen.

## Setup and limits

- IPOPT 3.14.20 on Windows with a limit of 7200 s. smf used Intel MKL and was loaded through IPOPT's MA97 interface.
- MA57 came from CoinHSL 2024.5.15 with the options Mittelmann publishes and its OpenBLAS held to one thread. With OpenBLAS's default threads it was slower (51.7 s on the Ryzen and 84.7 s on the i9).
- robot_a, robot_b and robot_c stop at 3000 iterations with every linear solver. clnlbeam does so with MA57 on the i9 only.
- Each run was made once. On a few problems (WM_CFy, clnlbeam, qcqp1500-1nc) the number of iterations changes with the linear solver and the machine, so part of a ratio there is luck.

## Reproduce it

The times, iterations and exit messages per problem are in [`benchmarks/results/ampl_nlp/per_problem.csv`](../../benchmarks/results/ampl_nlp/per_problem.csv), and `score.py` next to it computes the table. [`packaging/mittelmann/`](../../packaging/mittelmann/) builds IPOPT with smf on Linux and runs a folder of `.nl` files. That build uses OpenBLAS and the native interface, and we have not timed this set with it.
