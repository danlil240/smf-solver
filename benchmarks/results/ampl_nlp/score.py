"""Scores per_problem.csv: python score.py

Mean: shifted geometric mean of the wall time with a 10 s shift. A failed run counts as 7200 s in the first mean; the
second covers only the problems that every solver solved.
"""
import csv
import math
import pathlib

SOLVERS = ["MA57 (BLAS 1 thread)", "smf 1 thread", "smf 8 threads"]


def mean(times):
    return math.exp(sum(math.log(t + 10) for t in times) / len(times)) - 10


rows = list(csv.DictReader(open(pathlib.Path(__file__).with_name("per_problem.csv"))))
for machine in sorted({r["machine"] for r in rows}):
    runs = {(r["problem"], r["linear_solver"]): r for r in rows if r["machine"] == machine}
    problems = sorted({p for p, _ in runs})
    solved = {k: r["solved"] == "yes" for k, r in runs.items()}
    common = [p for p in problems if all(solved[p, s] for s in SOLVERS)]
    print(f"{machine}: {len(problems)} problems, {len(common)} solved by all")
    for s in SOLVERS:
        time = {p: float(runs[p, s]["wall_s"]) for p in problems}
        everything = mean([time[p] if solved[p, s] else 7200 for p in problems])
        print(f"  {s:21s} solved {sum(solved[p, s] for p in problems)}  all {everything:5.1f} s  "
              f"solved by all {mean([time[p] for p in common]):5.1f} s")
