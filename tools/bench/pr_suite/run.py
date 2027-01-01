"""Pre-PR suite: two versions of smf inside IPOPT, Uno and AeroSandbox. See README.md.

  run.py build DIR     compile DIR/base/src and DIR/head/src (source trees of smf)
  run.py bench DIR     all runs; continues where a stopped run ended
  run.py score DIR     verdict and DIR/REPORT.md; exit code 0 = PASS, 1 = FAIL

--config FILE names the places of IPOPT, Uno, the models and the Python with AeroSandbox on this machine.
--parts and --problems run a subset; the score then covers that subset only and says so.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time

from score import render, score

HERE = pathlib.Path(__file__).resolve().parent
PROBLEMS = json.loads((HERE / "problems.json").read_text())
PARTS = ("ipopt1", "ipopt8", "uno1", "asb1")
ARMS = ("base", "head")
LIMIT_S = {"ipopt": 7200, "uno": 600}
REPS, REPEAT_BELOW_S, SETTLE_BELOW_S = 3, 20, 600
SOLVED = ("Optimal Solution Found.", "Solved To Acceptable Level.", "Success")

COMMON = ["-DCMAKE_BUILD_TYPE=Release", "-DBLA_VENDOR=OpenBLAS", "-DSMF_USE_MKL=OFF", "-DSMF_BUILD_TESTS=OFF",
          "-DSMF_BUILD_BENCHMARKS=OFF"]
BUILDS = {  # library: CMake options and target
    "libsmf_ma97.so": ["-DSMF_MARCH=x86-64-v3", "-DSMF_BUILD_MA97_PLUGIN=ON", "-DSMF_BUILD_C_API=OFF"],
    # as Uno builds smf: no SuiteSparse, generic code
    "libsmf_c.so.1": ["-DSMF_MARCH=none", "-DSMF_BUILD_MA97_PLUGIN=OFF", "-DSMF_BUILD_C_API=ON", "-DSMF_USE_SUITESPARSE_AMD=OFF"],
}


def build(run, cfg, jobs):
    env = dict(os.environ, LD_LIBRARY_PATH=cfg["libraries"], LIBRARY_PATH=cfg["libraries"])

    def one(arm, lib):
        tree, log = run / arm / f"build-{lib.split('.')[0]}", run / arm / f"{lib}.log"
        prefix = str(pathlib.Path(cfg["libraries"]).parent)
        steps = (["cmake", "-G", "Ninja", "-S", str(run / arm / "src/solver"), "-B", str(tree), f"-DCMAKE_PREFIX_PATH={prefix}", *COMMON, *BUILDS[lib]],
                 ["cmake", "--build", str(tree), "-j", str(max(1, jobs // 4))])
        with open(log, "w") as f:
            for s in steps:
                if subprocess.run(s, env=env, stdout=f, stderr=subprocess.STDOUT).returncode:
                    return f"{arm} {lib}: build failed, see {log}"
        found = [p for p in tree.rglob(lib) if p.is_file()]
        if not found:
            return f"{arm} {lib}: not built, see {log}"
        shutil.copyfile(found[0].resolve(), run / arm / lib)
        return None

    with cf.ThreadPoolExecutor(4) as pool:
        errors = [e for e in pool.map(lambda x: one(*x), [(a, l) for a in ARMS for l in BUILDS]) if e]
    print("\n".join(errors) or "built")
    return 1 if errors else 0


def find(pattern, text, kind=float):
    m = re.search(pattern, text)
    return kind(m.group(1)) if m else None


def parse(tool, text):
    if tool == "ipopt":
        status = find(r"EXIT: (.*)", text, str)
        r = dict(iters=find(r"Number of Iterations\.+:\s*(\d+)", text, int), obj=find(r"Objective\.+:\s*\S+\s+(\S+)", text),
                 t=find(r"OverallAlgorithm\.+:.*?wall:\s*([\d.]+)", text))
    else:
        status = find(r"Optimization status:\s*(.*)", text, str)
        if find(r"Solution status:\s*(.*)", text, str) not in ("Feasible KKT point", None):
            status = "not a KKT point"
        r = dict(iters=find(r"\nIterations:\s*(\d+)", text, int), obj=find(r"Objective value:\s*(\S+)", text),
                 t=find(r"Solve time:\s*([\d.e+-]+)", text))
    status = (status or "no result: " + " ".join(text[-200:].split())).strip()
    return dict(r, status=status, ok=status in SOLVED and r["obj"] is not None)


def solve(run, cfg, part, name, arm, rep, cpus):
    tool, threads = part[:-1], part[-1]
    model = next(p for d in cfg["models"] if (p := pathlib.Path(d) / f"{name}.nl").exists())
    work = run / "work" / f"{part}-{name}-{arm}"  # the solvers write their .sol file next to the model
    work.mkdir(parents=True, exist_ok=True)
    if not (work / model.name).exists():
        (work / model.name).symlink_to(model)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SMF_", "OMP_", "OPENBLAS_", "MKL_", "LD_"))}
    env.update(OMP_NUM_THREADS=threads, SMF_NUM_THREADS=threads, OPENBLAS_NUM_THREADS="1", LD_LIBRARY_PATH=cfg["libraries"])
    if tool == "ipopt":
        command = [cfg["ipopt"], str(work / name), "-AMPL", "linear_solver=ma97", f"hsllib={run / arm / 'libsmf_ma97.so'}",
                   "print_timing_statistics=yes", f"max_wall_time={LIMIT_S[tool]}"]
    else:
        uno = pathlib.Path(cfg["uno"])
        env["LD_LIBRARY_PATH"] = f"{run / arm}:{uno / 'lib'}:{cfg['libraries']}"
        command = [str(uno / "uno_ampl"), model.name, f"option_file={uno / 'uno_mittelmann.opt'}", "linear_solver=SMF",
                   f"time_limit={LIMIT_S[tool]}"]
    log = run / "logs" / f"{part}-{name}-{arm}-{rep}.log"
    log.parent.mkdir(exist_ok=True)
    with open(log, "w") as f:
        try:
            subprocess.run(["taskset", "-c", ",".join(map(str, cpus)), *command], cwd=work, env=env, stdout=f,
                           stderr=subprocess.STDOUT, timeout=LIMIT_S[tool] + 300)
        except subprocess.TimeoutExpired:
            pass
    return dict(part=part, problem=name, arm=arm, rep=rep, cpus=cpus, **parse(tool, log.read_text(errors="replace")))


class Records:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()
        self.all = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []

    def add(self, r):
        with self.lock, open(self.path, "a") as f:
            self.all.append(r)
            f.write(json.dumps(r) + "\n")

    def of(self, part, name, arm):
        with self.lock:
            return [r for r in self.all if (r["part"], r["problem"], r["arm"]) == (part, name, arm)]


def wanted(b, h):
    """How many repeats a problem needs after these runs: short ones three, and all whose outcome is in doubt."""
    if not b or not h:
        return 1
    longest = max((r["t"] or LIMIT_S["ipopt"]) for r in b + h)
    doubt = any(r["ok"] for r in b) != any(r["ok"] for r in h) or not all(r["ok"] for r in b + h) and any(r["ok"] for r in b + h)
    return REPS if longest < REPEAT_BELOW_S or (doubt and longest < SETTLE_BELOW_S) else 1


def let_others_through():
    """Inside a job queue that asks for it: let short waiting jobs run between two measurements."""
    flag, command = os.environ.get("JOBQ_YIELD"), os.path.expanduser("~/tools/jobq/jobq")
    if flag and os.path.exists(flag) and os.path.exists(command):
        subprocess.run([command, "yield"])


def bench(run, cfg, parts, names):
    rec, cores = Records(run / "runs.jsonl"), cfg["cores"]
    sizes = lambda n: -next(((pathlib.Path(d) / f"{n}.nl").stat().st_size for d in cfg["models"] if (pathlib.Path(d) / f"{n}.nl").exists()), 0)
    slow = {n: i for i, n in enumerate(cfg.get("longest_first", []))}

    def problem(part, name, lanes):
        """lanes: the CPUs of each version. Two lanes: both versions at the same time. One: one after the other."""
        for rep in range(REPS):
            have = {a: rec.of(part, name, a) for a in ARMS}
            if rep >= wanted(have["base"], have["head"]):
                break
            order = ARMS if rep % 2 == 0 else ARMS[::-1]
            todo = [(a, lanes[i % len(lanes)]) for i, a in enumerate(order) if not any(r["rep"] == rep for r in have[a])]
            with cf.ThreadPoolExecutor(len(lanes)) as pool:
                for r in pool.map(lambda x: solve(run, cfg, part, name, x[0], rep, x[1]), todo):
                    rec.add(r)
        b, h = ([r["t"] for r in rec.of(part, name, a) if r["t"]] for a in ARMS)
        print(f"{time.strftime('%H:%M:%S')} {part} {name}: base {min(b, default=-1):.2f} s, head {min(h, default=-1):.2f} s", flush=True)

    # 1 thread: several problems at once, each with both versions side by side on neighbouring cores
    single = [(p, n) for p in ("ipopt1", "uno1") if p in parts for n in names[p]]
    single.sort(key=lambda x: (slow.get(x[1], 99) if x[0] == "ipopt1" else 99, sizes(x[1])))
    pairs, lock = [cores[i:i + 2] for i in range(0, min(len(cores), cfg.get("single_cores", 6)) - 1, 2)], threading.Lock()

    def lane(pair):
        while True:
            with lock:
                if not single:
                    return
                part, name = single.pop(0)
            problem(part, name, [[pair[0]], [pair[1]]])

    with cf.ThreadPoolExecutor(len(pairs)) as pool:
        list(pool.map(lane, pairs))
    if "ipopt8" in parts:
        for name in names["ipopt8"]:
            let_others_through()
            problem("ipopt8", name, [cores[:8]])
    if "asb1" in parts:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SMF_", "OMP_", "OPENBLAS_", "LD_"))}
        # the plugin's BLAS and nothing else: CasADi brings its own copies of other libraries
        env["LD_LIBRARY_PATH"] = cfg["libraries"]
        plan = [f"{n}={PROBLEMS['asb'][n]}" for n in names["asb1"]]
        subprocess.run(["taskset", "-c", ",".join(map(str, cores)), cfg["python"], str(HERE / "asb_problems.py"), str(run / "asb.jsonl"),
                        str(len(cores)), *(str(run / a / "libsmf_ma97.so") for a in ARMS), *plan], env=env, check=True)
    return 0


def report(run, parts, names, whole):
    records = [json.loads(l) for f in ("runs.jsonl", "asb.jsonl") if (run / f).exists() for l in (run / f).read_text().splitlines()]
    result = score(records, {p: names[p] for p in parts}, PROBLEMS["objective_tolerance"])
    info = (run / "VERSIONS").read_text().strip() if (run / "VERSIONS").exists() else ""
    text = render(result, ("" if whole else "(a part of the suite only) ") + info.replace("\n", ", "))
    (run / "REPORT.md").write_text(text)
    (run / "result.json").write_text(json.dumps(result, indent=1))
    print(text)
    return 0 if result["verdict"] == "PASS" else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("build", "bench", "score"))
    ap.add_argument("dir", type=pathlib.Path)
    ap.add_argument("--config", default=os.environ.get("SMF_PR_SUITE_CONFIG"))
    ap.add_argument("--parts", default=",".join(PARTS))
    ap.add_argument("--problems", help="comma separated; default: all")
    ap.add_argument("-j", type=int, default=8, help="threads of the build")
    a = ap.parse_args()
    run, parts = a.dir.expanduser().resolve(), a.parts.split(",")
    if set(parts) - set(PARTS):
        ap.error(f"parts are {', '.join(PARTS)}")
    chosen = a.problems.split(",") if a.problems else None
    names = {p: [n for n in PROBLEMS[p[:-1]] if not chosen or n in chosen] for p in PARTS}
    if chosen and (bad := set(chosen) - {n for p in parts for n in names[p]}):
        ap.error(f"not in these parts: {', '.join(sorted(bad))}")
    parts = [p for p in parts if names[p]]
    if a.action == "score":
        return report(run, parts, names, not chosen and len(parts) == len(PARTS))
    if not a.config:
        ap.error("--config or SMF_PR_SUITE_CONFIG is needed")
    cfg = {k: os.path.expanduser(v) if isinstance(v, str) else v for k, v in json.loads(pathlib.Path(a.config).expanduser().read_text()).items()}
    cfg["models"] = [os.path.expanduser(d) for d in cfg["models"]]
    return build(run, cfg, a.j) if a.action == "build" else bench(run, cfg, parts, names)


if __name__ == "__main__":
    sys.exit(main())
