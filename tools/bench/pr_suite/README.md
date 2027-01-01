# Pre-PR suite

Compares two versions of smf, the base (usually `main`) and the head (the branch), inside the programs that use it. It answers
PASS or FAIL before a change of the solver becomes a pull request. Other linear solvers are not part of it.

| part | problems | tests |
|---|---|---|
| `ipopt1`, `ipopt8` | 42 Mittelmann AMPL-NLP models, 1 and 8 threads | the plugin `libsmf_ma97` in IPOPT, default options |
| `uno1` | 13 models, 1 thread | the C interface in Uno, smf built with Uno's options (no SuiteSparse AMD) |
| `asb1` | 8 AeroSandbox problems, each from 32 to 300 starts | IPOPT with `fast_step_computation=yes`, where nobody repairs a poor solve |

The lists are in `problems.json`. `robot_a`, `robot_b` and `robot_c` are left out: IPOPT with smf reaches its iteration limit on them. Both versions run in the same job: at 1 thread side by side on neighbouring cores, at 8 threads one
after the other. Times of earlier runs are never used. Problems under 20 s run three times, and so do those under 10 minutes that only
one version solves.

## Rules

FAIL if any of these holds, for a part:

1. A problem that the base solves is not solved by the head in any repeat, or has no result.
2. The objective differs by more than 1e-4 (relative above 1; wider for two models whose path to the solution is chaotic, see `problems.json`).
3. The average time (geometric mean of the ratios) is above 1.02.
4. One problem takes more than 1.10 of the time, outside the times of the base, and the loss is over 0.1 s.
5. The average number of iterations is above 1.05.
6. AeroSandbox: more starts lost than gained, with a chance below 1% for equal versions, in one problem or in all.

Where the iteration counts differ, times are compared per iteration; rule 5 covers the iterations. Problems that neither version solves
still count for the time.

## Run

Linux, with IPOPT (AMPL version), `uno_ampl` linked to a shared `libsmf_c`, the `.nl` models and a Python with `aerosandbox`, `neuralfoil` and `casadi`.
A JSON file says where they are:

```json
{"ipopt": "~/ipopt/bin/ipopt", "uno": "~/uno", "python": "~/asb/bin/python", "libraries": "~/sys/lib",
 "models": ["~/models/mittelmann", "~/models/pglib"], "cores": [0, 2, 4, 6, 8, 10, 12, 14], "single_cores": 6}
```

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

The suite does not test single large matrices, such as the KKT systems of large linear programs: use `tools/bench/run.py` for those.
