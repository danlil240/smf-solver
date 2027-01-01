"""The matrix parts of the pre-PR suite: single linear systems, one process at a time, both versions in turn. See README.md.

mat1, mat8   bench_replay of each version: one analysis, factorization and solve (a few steps for recorded sequences)
session1     session_replay.cpp on each version's libsmf_c: one analysis and several factorizations, as Uno uses smf
"""
from __future__ import annotations

import json
import os
import pathlib
import random
import subprocess
import time

from score import score_runs

ARMS = ("base", "head")
REPS, RECHECK_REPS, MAX_RECHECKS = 3, 7, 40
SLOW_S = 40                       # a process over this runs once, and RECHECK_SLOW times if its result is in doubt
RECHECK_SLOW = 3
LIMIT_S = 120
ETA, OMEGA = 1e-10, 1e-8          # an accurate answer: normwise and componentwise backward error
STEPS, STEPS_LIMIT_S, FACTORIZATIONS = 5, 8, 25


def resident_gb(pid):
    try:
        return int(pathlib.Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (OSError, IndexError, ValueError):
        return 0.0


def limited(command, env, memory_gb, out):
    """Runs the command with a limit on its time and on the memory it really uses. Returns why it was stopped, or None."""
    with open(out, "w") as f:
        p, start = subprocess.Popen(command, env=env, stdout=f, stderr=subprocess.STDOUT), time.time()
        while True:
            try:
                p.wait(0.03 if time.time() - start < 1 else 0.2)
                return None if p.returncode == 0 else f"exit code {p.returncode}"
            except subprocess.TimeoutExpired:
                why = "Memory" if resident_gb(p.pid) > memory_gb else "Timeout" if time.time() - start > LIMIT_S else None
                if why:
                    p.kill()
                    p.wait()
                    return why


def read_replay(text):
    """The JSON line of bench_replay -> (accurate, status, seconds)."""
    r = json.loads(text.splitlines()[-1])
    v = r.get("validation") or {}
    eta, omega = v.get("eta_inf"), v.get("omega")
    accurate = eta is not None and omega is not None and eta <= ETA and omega <= OMEGA
    status = r["outcome"] if r["outcome"] != "Success" or accurate else f"inaccurate (omega {omega if omega is None else format(omega, '.1e')})"
    return r["outcome"] == "Success" and accurate, status, r["wall_ms"] / 1e3 if r.get("wall_ms") else None


def read_session(text):
    """The JSON line of session_replay -> (accurate, status, seconds of an analysis and 25 factorizations with solves)."""
    r = json.loads(text.splitlines()[-1])
    steps = r["steps"]
    if not steps:
        return False, f"analysis failed ({r['analyse_rc']})", None
    times = [s["factor_s"] + s["solve_s"] for s in steps]
    later = times[1:] or times
    accurate = all(0 <= s["error"] <= ETA for s in steps)
    return (accurate, "Success" if accurate else f"inaccurate ({max(s['error'] for s in steps):.1e})",
            r["analyse_s"] + times[0] + (FACTORIZATIONS - 1) * sum(later) / len(later))


def run_cell(run, cfg, cases, part, name, arm, rep):
    matrix, _, track = name.partition(":")
    case, threads, out = cases[matrix], part[-1], run / "work" / f"{part}.out"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SMF_", "OMP_", "OPENBLAS_", "MKL_", "LD_"))}
    env.update(OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS="1", LD_LIBRARY_PATH=f"{run / arm}:{cfg['libraries']}")
    command = ["taskset", "-c", ",".join(map(str, cfg["cores"][:8]))]
    if part.startswith("mat"):
        result, read = run / "work" / f"{part}.json", read_replay
        result.unlink(missing_ok=True)
        command += [str(run / arm / "bench_replay"), "--case", matrix, "--mtx", case["path"], "--mtype", case["mtype"], "--solver", "smf",
                    "--mode", case.get("mode", "cold"), "--track", track, "--threads", threads, "--trial", str(rep), "--nrhs", "1",
                    "--JsonlOut", str(result)]
        if case.get("seq"):
            command += ["--seq-values", case["seq"]]
    else:
        result, read = out, read_session
        command += [str(run / arm / "session_replay"), case["path"], case["mtype"], threads, str(STEPS), str(STEPS_LIMIT_S)]
    start = time.time()
    why = limited(command, env, cfg.get("memory_gb", 14), out)
    took = round(time.time() - start, 2)
    try:
        ok, status, t = (False, why, None) if why in ("Timeout", "Memory") else read(result.read_text())
    except (OSError, ValueError, IndexError, KeyError):
        ok, status, t = False, f"no result ({why}): " + " ".join(out.read_text(errors="replace")[-200:].split()), None
    # no iterations and no objective here: constants, so that the rules of the other parts apply as they are
    return dict(part=part, problem=name, arm=arm, rep=rep, ok=ok, status=status, t=t, iters=1, obj=0.0, process_s=took)


def in_doubt(part, name, runs):
    """Does this cell break a rule with the runs so far, or could it with more runs?"""
    fails = []
    score_runs(part, {name: runs}, {}, fails, [], suspect=True)
    return bool(fails)


def bench(run, cfg, parts, names, rec, pause):
    cases = {c["name"]: c for c in json.loads(pathlib.Path(cfg["matrices"]).expanduser().read_text())}
    (run / "work").mkdir(exist_ok=True)

    def measure(part, name, rep):
        have = {a: rec.of(part, name, a) for a in ARMS}
        arms = list(ARMS)
        random.Random(f"{part}{name}{rep}").shuffle(arms)
        for a in arms:
            if not any(r["rep"] == rep for r in have[a]):
                rec.add(run_cell(run, cfg, cases, part, name, a, rep))

    def slow(part, name):
        return max(r["process_s"] for a in ARMS for r in rec.of(part, name, a)) > SLOW_S

    for part in parts:
        for n in names[part]:
            if n.partition(":")[0] not in cases:
                print(f"{part} {n}: not in the list of this machine", flush=True)
        todo = [n for n in names[part] if n.partition(":")[0] in cases]
        for rep in range(REPS):
            pause()
            for n in todo:
                if rep == 0 or not slow(part, n):
                    measure(part, n, rep)
            print(f"{time.strftime('%H:%M:%S')} {part}: {len(todo)} systems, round {rep + 1} of {REPS}", flush=True)
        doubtful = [n for n in todo if in_doubt(part, n, {a: rec.of(part, n, a) for a in ARMS})]
        print(f"{part}: {len(doubtful)} systems in doubt" + (f", {MAX_RECHECKS} of them run again" if len(doubtful) > MAX_RECHECKS else ""), flush=True)
        for n in doubtful[:MAX_RECHECKS]:
            for rep in range(1, RECHECK_SLOW if slow(part, n) else RECHECK_REPS):
                measure(part, n, rep)
