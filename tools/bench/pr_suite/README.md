# Pre-PR suite

Compares two versions of smf, the base (usually `main`) and the head (the branch), inside the programs that use it. It answers
PASS or FAIL before a change of the solver becomes a pull request. Other linear solvers are not part of it.

| part | problems | tests |
|---|---|---|
| `ipopt1`, `ipopt8` | 42 Mittelmann AMPL-NLP models, 1 and 8 threads | the plugin `libsmf_ma97` in IPOPT, default options |
| `uno1` | 13 models, 1 thread | the C interface in Uno, smf built with Uno's options (no SuiteSparse AMD) |
| `asb1` | 8 AeroSandbox problems, each from 32 to 300 starts | IPOPT with `fast_step_computation=yes`, where nobody repairs a poor solve |
| `mat1`, `mat8` | the 699 matrices of `docs/performance/2026-12-28-broad-comparison.md` (1,250 systems), 1 and 8 threads | `bench_replay`: one analysis, factorization and solve |
| `session1` | 312 of these matrices (LPs, QPs, `c-*`), 1 thread | the C interface with Uno's options: one analysis, 25 factorizations and solves (5 run, the rest extrapolated) |

The lists are in `problems.json`. `robot_a`, `robot_b` and `robot_c` are left out: IPOPT with smf reaches its iteration limit on them. Both versions run in the same job: at 1 thread side by side on neighbouring cores, at 8 threads one
after the other. Times of earlier runs are never used. Problems under 20 s run three times, the others once.
A problem whose result would fail the check, or that is solved only sometimes, runs again before it counts: up to five times under 20 s, three times
under 10 minutes, twice above. The next section has the differences for matrices.

## Rules

FAIL if any of these holds, for a part:

1. A problem that the base solves is not solved by the head in any repeat, or has no result.
2. The objective differs by more than 1e-4 (relative above 1; wider for two models whose path to the solution is chaotic, see `problems.json`).
3. The average time (geometric mean of the ratios) is above 1.02.
4. One problem takes more than 1.10 of the time, outside the times of the base, and the loss is over 0.1 s.
5. The average number of iterations is above 1.05.
6. In IPOPT, rules 3 and 4 also hold for the time in smf alone (analysis, factorizations and solves, from IPOPT's own timing; one problem from a loss of 50 ms).
   Function evaluations take most of the time in many of these models, over 99% in some, and would hide a slower smf.
7. AeroSandbox: more starts lost than gained, with a chance below 1% for equal versions, in one problem or in all; or a planned start has no result.
   Rule 2 holds for each start where the base finds the same objective from all starts. The airfoil problems have many local optima, and any change of the
   rounding errors moves some starts to another one: there the head fails if its objective is more often worse than better, with the same 1%.

Where the iteration counts differ, times are compared per iteration; rule 5 covers the iterations. Problems that neither version solves
still count for the time.

Matrices are judged by the same rules, with these differences. "Solves" means an accurate answer: normwise backward error at most 1e-10
and, in `mat1` and `mat8`, componentwise at most 1e-8. The times are small, so rule 4 starts at a loss of 20 ms (`session1`: 0.1 s), and 10 ms
are added to both times. One process runs at a time, the two versions in random order, three times; systems that take over 40 s run once.
A system over a limit runs up to seven times before it counts; then one outlier of each version is ignored. The report lists only the systems that stand out.

`session1` is there because `mat1` cannot see everything: it runs one factorization per analysis with SuiteSparse's AMD, so it misses a worse
ordering choice for many factorizations, or in the build without AMD.

## Run

Linux, with IPOPT (AMPL version), `uno_ampl` linked to a shared `libsmf_c`, the `.nl` models and a Python with `aerosandbox`, `neuralfoil` and `casadi`.
A JSON file says where they are:

```json
{"ipopt": "~/ipopt/bin/ipopt", "uno": "~/uno", "python": "~/asb/bin/python", "libraries": "~/sys/lib",
 "models": ["~/models/mittelmann", "~/models/pglib"], "cores": [0, 2, 4, 6, 8, 10, 12, 14], "single_cores": 6,
 "matrices": "~/matrices/list.json", "memory_gb": 14}
```

`matrices` is a list of `{"name": ..., "path": ..., "mtype": "spd" or "indefinite"}`, for recorded sequences also `"mode": "warm_sequence"` and
`"seq"`, the file with the values. A process over `memory_gb` is stopped and counts as not solved.
Optional: `between`, a shell command that runs between two measurements while nothing is timed, for example to let a job queue run short jobs.

`uno` is a folder with `uno_ampl`, `uno_mittelmann.opt` and `lib/`. `libraries` holds OpenBLAS and SuiteSparse AMD, with their headers in `../include`.
`cores` are one CPU number per physical core. `single_cores` of them run the 1-thread part, two per problem.

```bash
mkdir -p run/base/src run/head/src
git archive main solver | tar x -C run/base/src
git archive HEAD solver | tar x -C run/head/src
python3 run.py build run --config config.json
python3 run.py bench run --config config.json    # several hours; run it again to continue after a stop
python3 run.py score run                          # writes run/REPORT.md
```

`--parts ipopt1,uno1 --problems cont5_1_l,clnlbeam` runs a subset while you work on a change; its verdict covers only that subset.
