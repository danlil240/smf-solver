"""Pass rules of the pre-PR suite: base and head records in, a verdict and a table out. See README.md.

A record is a dict: part ("ipopt1", "ipopt8", "uno1", "asb1", "mat1", "mat8" or "session1"), problem, arm ("base" or "head"), rep (asb: the start),
ok, status, iters, obj, t (seconds) and, where the solver tells it, smf: the seconds of these spent in smf.
"""
from __future__ import annotations

import collections
import math
import statistics

PART_LIMIT = 1.02      # geometric mean of the time ratios of a part
ITER_LIMIT = 1.05      # geometric mean of the iteration ratios of a part
PROBLEM_LIMIT = 1.10   # one problem, if its times also lie outside those of the base
# (SHIFT_S, MIN_LOSS_S): added to both times, so that the shortest runs do not decide; a smaller loss on one problem is scatter
LIMITS_S = {"mat": (0.010, 0.020), "session": (0.010, 0.1)}
DEFAULT_LIMITS_S = (0.1, 0.1)
IN_SMF_LIMITS_S = (0.020, 0.050)  # for the time in smf alone: it does not scatter with the function evaluations
SHOWN = 40             # rows of a matrix part in the report; result.json has all
OBJ_TOL = 1e-4
SIGN_P = 0.01          # asb: chance of so many more failed starts, or starts with a worse objective, with equal versions


def sign_test(lost: int, gained: int) -> float:
    """One-sided probability of at least `lost` losses among the starts that only one version solves."""
    n = lost + gained
    return sum(math.comb(n, k) for k in range(lost, n + 1)) / 2**n if n else 1.0


def geomean(x):
    return math.exp(sum(map(math.log, x)) / len(x)) if x else float("nan")


def limits_s(part):
    return LIMITS_S.get(part.rstrip("0123456789"), DEFAULT_LIMITS_S)


def time_ratio(base, head, shift=DEFAULT_LIMITS_S[0], key="t"):
    """(ratio of the times, ratio of the iterations). Times are per iteration where the iterations differ."""
    tb, th = (statistics.median(r[key] for r in x) for x in (base, head))
    ib, ih = (statistics.median(r["iters"] for r in x) for x in (base, head))
    iters = ih / ib if ib and ih else 1.0
    return (th / iters + shift) / (tb + shift), iters


def outside(base, head, key="t"):
    """Are the head's times above those of the base? From five runs each on, one outlier of each version is left out."""
    b, h = (sorted(r[key] / r["iters"] for r in x) for x in (base, head))
    k = 1 if min(len(b), len(h)) >= 5 else 0
    return h[k] > b[-1 - k]


def differs(a, b, tol):
    return abs(a - b) > tol * max(1.0, abs(b))


def score_runs(part, runs, tolerance, fails, rows, suspect=False):
    """IPOPT, Uno and matrices: a few repeats of one start. suspect: report a slower problem also while its times overlap the base's."""
    shift, min_loss = limits_s(part)
    for name, arms in runs.items():
        base, head = arms["base"], arms["head"]
        bo, ho = [r for r in base if r["ok"]], [r for r in head if r["ok"]]
        row = dict(part=part, problem=name, base=f"{len(bo)}/{len(base)}", head=f"{len(ho)}/{len(head)}", note="")
        rows.append(row)
        if bo and not ho:
            row["note"] = f"LOST: {head[0]['status']}"
            fails.append(f"{part} {name}: lost ({head[0]['status']})")
            continue
        if ho and not bo:
            row["note"] = "gained"
            continue
        if ho:
            tol = tolerance.get(name, OBJ_TOL)
            if all(differs(h["obj"], b["obj"], tol) for h in ho for b in bo):
                row["note"] = f"objective {ho[0]['obj']:.9g}, base {bo[0]['obj']:.9g}"
                fails.append(f"{part} {name}: {row['note']}")
        b, h = (bo, ho) if ho else (base, head)
        if any(r["t"] is None or not r["iters"] for r in b + h):
            row["note"] += " no time"
            if ho or not all(r["t"] is None for r in b):
                fails.append(f"{part} {name}: a run without a time")
            continue
        row["ratio"], row["iters"] = time_ratio(b, h, shift)
        row["tb"], row["th"] = (statistics.median(r["t"] for r in x) for x in (b, h))
        loss = row["tb"] * (row["ratio"] - 1)
        if row["ratio"] > PROBLEM_LIMIT and (suspect or outside(b, h)) and loss > min_loss:
            row["note"] += " SLOWER"
            fails.append(f"{part} {name}: {row['ratio']:.2f} of the time")
        if all(r.get("smf") is not None for r in b + h):
            smf_shift, smf_min_loss = IN_SMF_LIMITS_S
            row["smf"] = time_ratio(b, h, smf_shift, "smf")[0]
            loss = (statistics.median(r["smf"] for r in b) + smf_shift) * (row["smf"] - 1)
            if row["smf"] > PROBLEM_LIMIT and (suspect or outside(b, h, "smf")) and loss > smf_min_loss:
                row["note"] += " SLOWER in smf"
                fails.append(f"{part} {name}: {row['smf']:.2f} of the time in smf")


def in_doubt(part, name, runs, tolerance=None):
    """Does this problem break a rule with the runs so far, or could it with more runs?"""
    fails = []
    score_runs(part, {name: runs}, tolerance or {}, fails, [], suspect=True)
    return bool(fails)


def compare_objectives(b, h, tol):
    """What is wrong with the head's objectives of the starts that both versions solve, or None. b, h: {start: objective}, all minimized.

    Where the base finds one objective from all its starts, the head has to find it too. Problems with several local optima
    often end in another one after any change of the rounding errors, so there only the direction counts.
    """
    other = [s for s in b if differs(h[s], b[s], tol)]
    worse = sum(h[s] > b[s] for s in other)
    first = next(iter(b.values()), 0.0)
    if not any(differs(x, first, tol) for x in b.values()):
        return f"{len(other)} starts with another objective" if other else None
    if sign_test(worse, len(other) - worse) < SIGN_P:
        return f"{worse} starts with a worse objective, {len(other) - worse} with a better one"
    return None


def score_starts(part, runs, tolerance, fails, rows, starts=None):
    """AeroSandbox: one run each from many starts, paired by start. starts: {problem: how many there should be}."""
    total = [0, 0]
    for name, arms in runs.items():
        b, h = ({r["rep"]: r for r in arms[a]} for a in ("base", "head"))
        both = sorted(b.keys() & h.keys())
        planned = (starts or {}).get(name, len(b.keys() | h.keys()))
        if len(both) < planned:
            fails.append(f"{part} {name}: {planned - len(both)} of {planned} starts not run")
        lost = sum(b[s]["ok"] and not h[s]["ok"] for s in both)
        gained = sum(h[s]["ok"] and not b[s]["ok"] for s in both)
        total[0] += lost
        total[1] += gained
        row = dict(part=part, problem=name, base=f"{sum(r['ok'] for r in b.values())}/{len(b)}",
                   head=f"{sum(r['ok'] for r in h.values())}/{len(h)}", note="")
        rows.append(row)
        if sign_test(lost, gained) < SIGN_P:
            row["note"] = f"{lost} starts lost, {gained} gained"
            fails.append(f"{part} {name}: {row['note']}")
        solved = [s for s in both if b[s]["ok"] and h[s]["ok"]]
        if wrong := compare_objectives({s: b[s]["obj"] for s in solved}, {s: h[s]["obj"] for s in solved}, tolerance.get(name, OBJ_TOL)):
            row["note"] += f" {wrong}"
            fails.append(f"{part} {name}: {wrong}")
        ok = [s for s in both if b[s]["ok"] and h[s]["ok"] and b[s]["iters"] and h[s]["iters"]]
        if ok:
            pairs = [time_ratio([b[s]], [h[s]]) for s in ok]
            row["ratio"], row["iters"] = geomean([p[0] for p in pairs]), geomean([p[1] for p in pairs])
            row["tb"], row["th"] = (statistics.median(x[s]["t"] for s in ok) for x in (b, h))
            if row["ratio"] > PROBLEM_LIMIT:
                row["note"] += " SLOWER"
                fails.append(f"{part} {name}: {row['ratio']:.2f} of the time")
    if sign_test(*total) < SIGN_P:
        fails.append(f"{part}: {total[0]} starts lost, {total[1]} gained in all")


def score(records, expected, tolerance=None, starts=None):
    """expected: {part: [problem, ...]}, starts: {AeroSandbox problem: number}. What has no records of both versions is a failure, not a pass."""
    tolerance = tolerance or {}
    runs = collections.defaultdict(lambda: collections.defaultdict(lambda: {"base": [], "head": []}))
    for r in records:
        runs[r["part"]][r["problem"]][r["arm"]].append(r)
    fails, rows, parts = [], [], {}
    for part, names in expected.items():
        have = {n: runs[part][n] for n in names if runs[part][n]["base"] and runs[part][n]["head"]}
        fails += [f"{part} {n}: not run" for n in names if n not in have]
        first = len(rows)
        if part.startswith("asb"):
            score_starts(part, have, tolerance, fails, rows, starts)
        else:
            score_runs(part, have, tolerance, fails, rows)
        timed = [r for r in rows[first:] if "ratio" in r]
        t, i = geomean([r["ratio"] for r in timed]), geomean([r["iters"] for r in timed])
        parts[part] = dict(problems=len(names), timed=len(timed), time=t, iterations=i)
        if t > PART_LIMIT:
            fails.append(f"{part}: {t:.3f} of the time on average")
        if in_smf := [r["smf"] for r in timed if "smf" in r]:
            parts[part]["smf"] = geomean(in_smf)
            if parts[part]["smf"] > PART_LIMIT:
                fails.append(f"{part}: {parts[part]['smf']:.3f} of the time in smf on average")
        if i > ITER_LIMIT:
            fails.append(f"{part}: {i:.3f} of the iterations on average")
    return dict(verdict="FAIL" if fails else "PASS", fails=fails, parts=parts, rows=rows)


def render(result, title=""):
    out = [f"# {result['verdict']} {title}".rstrip(), ""]
    out += [f"- {f}" for f in result["fails"]] + [""] * bool(result["fails"])
    out += ["| part | problems | timed | time, head/base | time in smf | iterations, head/base |", "|---|---:|---:|---:|---:|---:|"]
    out += [f"| {p} | {v['problems']} | {v['timed']} | {v['time']:.3f} | {format(v['smf'], '.3f') if 'smf' in v else ''} | {v['iterations']:.3f} |" for p, v in result["parts"].items()]
    out += ["", "| part | problem | solved base | solved head | base s | head s | time | in smf | iterations | |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    shown = collections.Counter()
    for r in sorted(result["rows"], key=lambda r: (r["part"], not r["note"], -r.get("ratio", 9))):
        shown[r["part"]] += 1
        if r["part"].rstrip("0123456789") in LIMITS_S and (shown[r["part"]] > SHOWN or not r["note"] and r.get("ratio", 9) < PROBLEM_LIMIT):
            continue
        num = [f"{r[k]:.3f}" if k in r else "" for k in ("tb", "th", "ratio", "smf", "iters")]
        out.append("| " + " | ".join([r["part"], r["problem"], r["base"], r["head"], *num, r["note"].strip()]) + " |")
    return "\n".join(out) + "\n"
