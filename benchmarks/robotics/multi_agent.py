"""Drone swarms that swap places: p_drone_swap with D drones, every pair of
drones constrained at every node, so the KKT blocks of the drones are coupled
node by node. Times the linear solvers inside IPOPT as the swarm grows.

  python multi_agent.py one <drones> <N> <seed> <solver> <threads>
  python multi_agent.py suite --out runs.jsonl --drones 3,6,12,24 --sizes 50,100 \\
      --solvers smf,ma57,mumps --threads 8 [--reps 1]

`one` solves once and prints a JSON line prefixed MA: IPOPT's timing
statistics (wall column), its iteration-table counts (regularised and
restoration iterations), the trial factorizations it reports at
file_print_level 6, the KKT order and nonzeros, the problem's own check, and
for smf the plugin's factorization count and time (SMF_PLUGIN_STATS=1, read
from stderr). `suite` runs `one` in a child per cell, in the thread
environment of common.runner_env (SMF_SLACK_ELIM=auto unless set), and
appends the records to --out; cells already there are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent


def one(D: int, N: int, seed: int, solver: str, threads: int) -> None:
    import casadi as ca
    import numpy as np

    import common
    import p_drone_swap
    from diag_one import iteration_stats

    common.ensure_runner_env(threads)
    t_build = time.perf_counter()
    prob = p_drone_swap.build(N, seed, n_drones=D)
    fd, out_file = tempfile.mkstemp(prefix="ipopt_swarm_", suffix=".txt")
    os.close(fd)
    opts = common.nlp_options(solver, out_file)
    opts["ipopt.file_print_level"] = 6  # "Number of trial factorizations performed" per iteration
    S = ca.nlpsol("S", "ipopt", {"x": prob.x, "f": prob.f, "g": prob.g}, opts)
    t_build = time.perf_counter() - t_build
    hess_diag = common.hessian_diagonal(S, prob.lbx, prob.ubx)
    t0 = time.perf_counter()
    r = S(x0=prob.x0, lbx=prob.lbx, ubx=prob.ubx, lbg=prob.lbg, ubg=prob.ubg)
    wall = time.perf_counter() - t0
    st = S.stats()
    del S
    import gc
    gc.collect()
    text = pathlib.Path(out_file).read_text(errors="replace")
    os.remove(out_file)
    info = common.parse_ipopt_output(text)
    n, nnz = common.kkt_size(info, hess_diag)
    xs = np.array(r["x"]).ravel()
    gval = np.array(r["g"]).ravel()
    viol = float(max(0.0, np.max(np.r_[prob.lbg - gval, gval - prob.ubg, prob.lbx - xs, xs - prob.ubx, 0.0])))
    rec = {"problem": "drone_swarm", "drones": D, "N": N, "seed": seed, "solver": solver, "threads": threads,
           "slack_elim": os.environ.get("SMF_SLACK_ELIM") if solver == "smf" else None,
           "status": st.get("return_status"), "success": bool(st.get("success")), "iter": st.get("iter_count"),
           "obj": float(r["f"]), "max_viol": viol, "wall_s": wall, "build_s": t_build,
           "kkt_n": n, "kkt_nnz": nnz, **{f"ipopt_{k}": v for k, v in info.items()}, **iteration_stats(text),
           "trial_factorizations": sum(int(v) for v in
                                       re.findall(r"Number of trial factorizations performed: (\d+)", text)),
           "check": prob.check(xs)}
    print("MA " + json.dumps(rec, default=float), flush=True)


def parse_plugin(err: str) -> dict:
    m = re.search(r"\[smf_ma97\] threads=\d+.*?factors=(\d+) \(([\d.]+) s\).*?solves=(\d+)", err)
    if not m:
        return {}
    return {"plugin_factors": int(m.group(1)), "plugin_factor_s": float(m.group(2)), "plugin_solves": int(m.group(3))}


def suite(a: argparse.Namespace) -> None:
    sys.path.insert(0, str(HERE))
    import common

    out = pathlib.Path(a.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["drones"], r["N"], r["seed"], r["solver"], r["threads"], r.get("rep", 0)))
    cells = [(D, N, s, a.seed) for N in map(int, a.sizes.split(",")) for D in map(int, a.drones.split(","))
             for s in a.solvers.split(",")]
    for rep in range(a.reps):
        for D, N, solver, seed in cells:
            if (D, N, seed, solver, a.threads, rep) in done:
                continue
            env = common.runner_env(a.threads)
            env["SMF_PLUGIN_STATS"] = "1"
            argv = [sys.executable, str(HERE / "multi_agent.py"), "one", str(D), str(N), str(seed), solver,
                    str(a.threads)]
            if a.taskset:
                argv = ["taskset", "-c", a.taskset, *argv]
            cell = {"drones": D, "N": N, "seed": seed, "solver": solver, "threads": a.threads}
            try:
                p = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=a.timeout)
            except subprocess.TimeoutExpired:
                rec = {**cell, "status": "timeout"}
            else:
                line = next((l for l in p.stdout.splitlines() if l.startswith("MA ")), None)
                if line is None:
                    rec = {**cell, "status": f"crashed rc={p.returncode}", "stderr_tail": p.stderr[-2000:]}
                else:
                    rec = json.loads(line[3:])
                    rec.update(parse_plugin(p.stderr))
            rec["rep"] = rep
            with out.open("a") as f:
                f.write(json.dumps(rec, default=float) + "\n")
            print(f"D={D:3} N={N:4} {solver:6} T={a.threads} rep={rep} {rec.get('status')} it={rec.get('iter')} "
                  f"wall={rec.get('wall_s', 0):.2f} factor={rec.get('ipopt_factor')} "
                  f"trials={rec.get('trial_factorizations')} kkt_n={rec.get('kkt_n')}", flush=True)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        D, N, seed, solver, threads = sys.argv[2:7]
        one(int(D), int(N), int(seed), solver, int(threads))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["suite"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--drones", default="3,6,12,24")
    ap.add_argument("--sizes", default="50,100")
    ap.add_argument("--solvers", default="smf,ma57,mumps")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--taskset", default="", help="CPU list for taskset (Linux)")
    ap.add_argument("--timeout", type=float, default=1200)
    suite(ap.parse_args())


if __name__ == "__main__":
    main()
