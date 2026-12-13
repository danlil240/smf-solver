"""nct_score.py <records.jsonl> [rep]: off vs nct per problem, and the gate numbers."""
import json, math, sys
from collections import defaultdict

recs = [json.loads(l) for l in open(sys.argv[1])]
rep = int(sys.argv[2]) if len(sys.argv) > 2 else None
by = defaultdict(dict)
for r in recs:
    if rep is None or r["rep"] == rep:
        by[r["problem"]][r["arm"]] = r
OK = ("Optimal Solution Found.", "Solved To Acceptable Level.")
def ok(r): return r["exit"] in OK
def sgm(xs, s=10.0): return math.exp(sum(math.log(x + s) for x in xs) / len(xs)) - s
def gm(xs): return math.exp(sum(math.log(x) for x in xs) / len(xs))

rows, lost, gained, both_fail, diff_obj = [], [], [], [], []
for n, a in sorted(by.items(), key=lambda kv: kv[1].get("off", {}).get("overall") or 0):
    if "off" not in a or "nct" not in a: continue
    o, c = a["off"], a["nct"]
    if ok(o) and not ok(c): lost.append(n)
    if ok(c) and not ok(o): gained.append(n)
    if not ok(o) and not ok(c): both_fail.append(n)
    rel = None
    if ok(o) and ok(c) and o["obj"] is not None and c["obj"] is not None:
        rel = abs(o["obj"] - c["obj"]) / max(1.0, abs(o["obj"]))
        if rel > 1e-6: diff_obj.append((n, o["obj"], c["obj"]))
    rows.append((n, o, c, rel))
    print(f"{n:28} {o['iters']!s:>5} {c['iters']!s:>5} | fac {o['factors']!s:>5} {c['factors']!s:>5} | reg {o['reg_iters']:4} {c['reg_iters']:4}"
          f" | lin {o['linsys'] or 0:8.2f} {c['linsys'] or 0:8.2f} | wall {o['overall'] or 0:8.2f} {c['overall'] or 0:8.2f}"
          f" | {'' if ok(o) else 'OFF:' + str(o['exit'])} {'' if ok(c) else 'NCT:' + str(c['exit'])} {'' if rel is None or rel <= 1e-6 else f'obj {rel:.1e}'}")

both = [(n, o, c) for n, o, c, _ in rows if ok(o) and ok(c)]
print(f"\nproblems {len(rows)}; solved both {len(both)}; lost {lost}; gained {gained}; failed both {both_fail}")
print(f"different objectives (rel > 1e-6): {diff_obj}")
so, sc = sgm([o["overall"] for _, o, _ in both]), sgm([c["overall"] for _, _, c in both])
print(f"shifted geomean (10 s) OverallAlgorithm wall, solved both: off {so:.3f} nct {sc:.3f} ratio {sc / so:.3f}")
eq = [(n, o, c) for n, o, c in both if o["iters"] == c["iters"]]
print(f"equal iterations: {len(eq)} of {len(both)}")
big = [(n, o, c) for n, o, c in eq if (o["linsys"] or 0) > 0.5]
if big:
    print(f"  equal-iteration, linsys > 0.5 s ({len(big)}): factors {gm([c['factors'] / o['factors'] for _, o, c in big]):.3f}"
          f" linsys {gm([c['linsys'] / o['linsys'] for _, o, c in big]):.3f} wall {gm([c['overall'] / o['overall'] for _, o, c in big]):.3f}")
ch = [(n, o, c) for n, o, c in both if o["iters"] != c["iters"] or o["factors"] != c["factors"]]
print("changed paths (iterations or factorizations differ):")
for n, o, c in ch:
    print(f"  {n:28} it {o['iters']}->{c['iters']} fac {o['factors']}->{c['factors']} wall {o['overall']:.2f}->{c['overall']:.2f}")
tf = [(n, o, c) for n, o, c in both if o["factors"] and c["factors"]]
print(f"factorizations total, solved both: off {sum(o['factors'] for _, o, _ in tf)} nct {sum(c['factors'] for _, _, c in tf)}")
