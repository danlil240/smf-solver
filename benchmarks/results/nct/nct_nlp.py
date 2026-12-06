"""nct_nlp.py <out dir> <budget s> [rep] [threads]: IPOPT 3.14.20 + smf v0.3.0 plugin, inertia check (off)
vs IPOPT's inertia-free curvature test (nct: neg_curv_test_tol=1e-12, neg_curv_test_reg=yes).

8 PGLib + 45 Mittelmann problems (robots included), smallest first, one run per (problem, arm, rep), arm order
alternating per problem. max_wall_time 600 s. Resumable; stops starting new problems after <budget> s.
ONLY="a b" restricts the problem list (for reruns). Paths come from NCT_IPOPT, NCT_PLUGIN, NCT_NL_PGLIB and
NCT_NL_MITTELMANN; the plugin's BLAS must be on LD_LIBRARY_PATH."""
import json, os, pathlib, re, subprocess, sys, time

W = pathlib.Path(sys.argv[1]).resolve(); W.mkdir(parents=True, exist_ok=True)
BUDGET = float(sys.argv[2]); REP = int(sys.argv[3]) if len(sys.argv) > 3 else 0
T = sys.argv[4] if len(sys.argv) > 4 else "8"
E = os.environ
IPOPT = E["NCT_IPOPT"]                      # ipopt AMPL executable (3.14.20 + ASL)
PLUGIN = E["NCT_PLUGIN"]                    # libsmf_ma97.so (v0.3.0)
NL_PGLIB, NL_MITTELMANN = pathlib.Path(E["NCT_NL_PGLIB"]), pathlib.Path(E["NCT_NL_MITTELMANN"])
ARMS = {"off": [], "nct": ["neg_curv_test_tol=1e-12", "neg_curv_test_reg=yes"]}
CPUS = {"1": "2", "8": "0,2,4,6,8,10,12,14"}[T]
out = W / "records.jsonl"; logs = W / "logs"; logs.mkdir(exist_ok=True)
work = W / "stubs"; work.mkdir(exist_ok=True)
ONLY = set(os.environ.get("ONLY", "").split())
probs = [("pglib", p) for p in NL_PGLIB.glob("*.nl")]
probs += [("mittelmann", p) for p in NL_MITTELMANN.glob("*.nl")]
if ONLY: probs = [x for x in probs if x[1].stem in ONLY]
probs.sort(key=lambda x: x[1].stat().st_size)
for _, p in probs:
    l = work / p.name
    if not l.exists(): l.symlink_to(p)
done = set()
if out.exists():
    for line in out.read_text().splitlines():
        r = json.loads(line); done.add((r["problem"], r["arm"], r["rep"]))

def g(pat, t, f=float):
    m = re.search(pat, t); return f(m.group(1)) if m else None

t_start = time.time()
for i, (suite, p) in enumerate(probs):
    n = p.stem
    order = list(ARMS) if (i + REP) % 2 == 0 else list(ARMS)[::-1]
    if all((n, a, REP) in done for a in order): continue
    if time.time() - t_start > BUDGET:
        print(f"budget reached before {n}", flush=True); sys.exit(0)
    for arm in order:
        if (n, arm, REP) in done: continue
        env = dict(os.environ, SMF_PLUGIN_STATS="1", SMF_NUM_THREADS=T, OMP_NUM_THREADS=T, OPENBLAS_NUM_THREADS=T,
                   )
        for k in ("SMF_SLACK_ELIM", "SMF_IPM_SCALAR", "SMF_ANALYSIS_CACHE"): env.pop(k, None)
        argv = ["taskset", "-c", CPUS, IPOPT, str(work / n), "-AMPL", "linear_solver=ma97",
                f"hsllib={PLUGIN}", "print_timing_statistics=yes", "print_user_options=yes", "max_wall_time=600",
                *ARMS[arm]]
        t0 = time.perf_counter()
        with open(work / "cur.log", "w") as lf:
            q = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=work)
            try: q.wait(timeout=700)
            except subprocess.TimeoutExpired: q.kill(); q.wait()
        wall = time.perf_counter() - t0
        t = (work / "cur.log").read_text(errors="replace")
        (logs / f"{n}.{arm}.{REP}.log").write_text(t)
        m = re.search(r"Objective\.+:\s*(\S+)\s+(\S+)", t)
        it_lines = re.findall(r"^\s*(\d+)(r?)\s+\S+\s+\S+\s+\S+\s+\S+\s+\S+\s+(\S+)\s+\S+\s+\S+\s*\S*$", t, re.M)
        r = dict(suite=suite, problem=n, arm=arm, rep=REP, threads=T, wall=wall, exit=g(r"EXIT: (.*)", t, str),
                 iters=g(r"Number of Iterations\.+:\s*(\d+)", t, int), obj=float(m.group(2)) if m else None,
                 overall=g(r"OverallAlgorithm\.+:.*?wall:\s*([\d.]+)", t),
                 linsys=g(r"PDSystemSolverTotal\.+:.*?wall:\s*([\d.]+)", t),
                 funcs=g(r"Function Evaluations\.+:.*?wall:\s*([\d.]+)", t),
                 factors=g(r"\[smf_ma97\] threads.*?factors=(\d+)", t, int),
                 t_factor=g(r"\[smf_ma97\] threads.*?factors=\d+ \(([\d.]+) s\)", t),
                 reg_iters=sum(1 for x in it_lines if x[2] != "-"), resto=sum(1 for x in it_lines if x[1] == "r"),
                 nct_used=bool(re.search(r"neg_curv_test_tol\s*=\s*1e-12\s+yes", t)))
        with out.open("a") as f: f.write(json.dumps(r) + "\n")
        print(f"{n:34} {arm:3} {wall:9.2f} it={r['iters']} fac={r['factors']} reg={r['reg_iters']} "
              f"resto={r['resto']} used={r['nct_used']} {r['exit']}", flush=True)
print("all done", flush=True)
