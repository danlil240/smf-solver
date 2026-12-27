#!/usr/bin/env python3
"""Join broad benchmark screen JSONL files with case metadata into one Markdown report.

Input record formats (auto-detected per line by presence of the "cfg" key):
  A) screen (screen_broad.py / hunt screen.py): bench_replay record plus cfg/trial/rc/group/tag
  B) board  (run.py records.jsonl): solver_id/trial_id/warmup, no cfg; warmup records skipped,
     group falls back to "board".

Usage:
  python tools/bench/aggregate_broad.py --screens "GLOB[,GLOB...]" --cases CASES.json \
      --out REPORT.md [--title TEXT] [--threads 1,8]

Stdlib only. Light local tool: no builds, no subprocesses.
"""
import argparse
import glob
import json
import math
import statistics
from pathlib import Path

ETA_TOL = 1e-10
OMEGA_TOL = 1e-8
SHIFT_MS = 10.0          # shifted-geomean: (smf+10)/(best+10)
WIN_RATIO = 0.9
LOSS_RATIO = 1.1
SMF_PREFIX = "smf"
MEM_THREADS = 8
BIG_RSS_BYTES = 2 * 1024 ** 3

# Master table solver columns: (record cfg/solver_id, header label).
COL_1T = [("smf_ob", "smf_ob"), ("smf_mkl", "smf_mkl"), ("ma27", "ma27"), ("ma57", "ma57"),
          ("ma97", "ma97"), ("mkl_pardiso", "pardiso"), ("mumps", "mumps"), ("cholmod", "cholmod")]
COL_8T = [("smf", "smf"), ("ma97", "ma97"), ("mkl_pardiso", "pardiso"), ("mumps", "mumps")]

OUT_ABBR = {"Timeout": "OUT", "OutOfMemory": "OOM", "Inaccurate": "INACC",
            "Singular": "SING", "Unavailable": "UNAV", "Failed": "FAIL", "Crash": "CRASH"}
MISS = "MISS"


def is_smf(col):
    return col is not None and col.startswith(SMF_PREFIX)


def trial_key(t):
    return t if isinstance(t, (int, float)) and not isinstance(t, bool) else -1


def gate(rec, screen):
    """Accuracy gate: outcome Success, finite validation, eta_inf/omega tolerances,
    and (screen format only) rc == 0. Returns (ok, why)."""
    if rec.get("outcome") != "Success":
        return False, "outcome=" + str(rec.get("outcome"))
    if screen and rec.get("rc") != 0:
        return False, "rc=%r" % (rec.get("rc"),)
    v = rec.get("validation")
    if v is None:
        return True, ""
    if not v.get("finite", True):
        return False, "finite=false"
    eta = v.get("eta_inf")
    if eta is None or eta > ETA_TOL:
        return False, "eta_inf=%r" % (eta,)
    om = v.get("omega")
    if om is not None and om > OMEGA_TOL:
        return False, "omega=%r" % (om,)
    return True, ""


def load_records(files, threads_wanted):
    """Read all JSONL files; dedup identical (matrix,track,threads,solver,trial) keeping first."""
    recs, seen = [], set()
    for path in files:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            screen = "cfg" in r
            if screen:
                col, trial, group = r.get("cfg"), r.get("trial"), r.get("group")
            else:
                if r.get("warmup") is True:
                    continue
                col, trial, group = r.get("solver_id"), r.get("trial_id"), r.get("group")
            matrix, track, threads = r.get("matrix_id"), r.get("track"), r.get("threads")
            if col is None or matrix is None or threads not in threads_wanted:
                continue
            key = (matrix, track, threads, col, trial)
            if key in seen:
                continue
            seen.add(key)
            ok, why = gate(r, screen)
            recs.append({"matrix": matrix, "track": track, "threads": threads, "col": col,
                         "trial": trial, "outcome": r.get("outcome"), "reason": r.get("reason"),
                         "wall": r.get("wall_ms"), "rss": r.get("peak_rss_bytes"),
                         "n": r.get("n"), "nnz": r.get("nnz"), "group": group or "board",
                         "ok": ok, "why": why})
    return recs


def aggregate_cells(recs):
    """(matrix,track,threads,col) -> median wall over accurate runs, last failure record."""
    cells = {}
    for r in recs:
        k = (r["matrix"], r["track"], r["threads"], r["col"])
        c = cells.setdefault(k, {"walls": [], "last": None})
        if r["ok"] and r["wall"] is not None:
            c["walls"].append(r["wall"])
        if c["last"] is None or trial_key(r["trial"]) >= trial_key(c["last"]["trial"]):
            c["last"] = r
    for c in cells.values():
        c["median"] = statistics.median(c["walls"]) if c["walls"] else None
    return cells


def compute_ratios(cells):
    """Per (matrix,track,threads): smf_best = min accurate smf wall, best_rival = min
    accurate rival wall, ratio = smf_best/best_rival."""
    by = {}
    for (matrix, track, threads, col), c in cells.items():
        by.setdefault((matrix, track, threads), {})[col] = c
    out = {}
    for key, cols in by.items():
        smf_w = [c["median"] for col, c in cols.items() if is_smf(col) and c["median"] is not None]
        riv_w = [c["median"] for col, c in cols.items() if not is_smf(col) and c["median"] is not None]
        smf_best = min(smf_w) if smf_w else None
        best_rival = min(riv_w) if riv_w else None
        ratio = smf_best / best_rival if smf_best is not None and best_rival is not None else None
        out[key] = {"smf_best": smf_best, "best_rival": best_rival, "ratio": ratio,
                    "smf_measured": any(is_smf(col) for col in cols)}
    return out


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def fmt(x, nd=1):
    return ("{:." + str(nd) + "f}").format(x) if x is not None else "-"


def cell_text(c):
    if c is None:
        return MISS
    if c["median"] is not None:
        return fmt(c["median"])
    oc = c["last"]["outcome"] if c["last"] else None
    return OUT_ABBR.get(oc, oc or MISS)


def family_cell(cells, matrix, track, threads):
    """Merge all smf* columns at one threads value into a pseudo-cell (min accurate wall)."""
    fam = [c for (m, t, th, col), c in cells.items()
           if m == matrix and t == track and th == threads and is_smf(col)]
    if not fam:
        return None
    walls = [c["median"] for c in fam if c["median"] is not None]
    if walls:
        return {"median": min(walls), "last": None}
    return {"median": None, "last": max((c["last"] for c in fam), key=lambda r: trial_key(r["trial"]))}


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return out


def md_section(header, rows):
    return md_table(header, rows) if rows else ["(none)"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--screens", required=True, help="comma-separated globs of screen JSONL files")
    ap.add_argument("--cases", help="optional JSON list of {name, group?, mtype?, n?, nnz?}")
    ap.add_argument("--out", required=True, help="report Markdown path")
    ap.add_argument("--title", default="Broad benchmark report")
    ap.add_argument("--threads", default="1,8", help="comma-separated thread counts to include")
    args = ap.parse_args()

    threads_wanted = {int(x) for x in args.threads.split(",") if x.strip()}
    files = sorted({f for pat in args.screens.split(",") if pat.strip() for f in glob.glob(pat.strip())})
    if not files:
        raise SystemExit("no files match --screens: " + args.screens)

    meta = {}
    if args.cases:
        for c in json.loads(Path(args.cases).read_text(encoding="utf-8")):
            if c.get("name"):
                meta[c["name"]] = c

    recs = load_records(files, threads_wanted)
    if not recs:
        raise SystemExit("no usable records in %d file(s)" % len(files))
    cells = aggregate_cells(recs)
    ratios = compute_ratios(cells)

    # Per-matrix metadata (cases win over record fields).
    def mfield(matrix, field, default):
        c = meta.get(matrix)
        if c and c.get(field) is not None:
            return c[field]
        for r in recs:
            if r["matrix"] == matrix and r.get(field) is not None:
                return r[field]
        return default

    matrices = sorted({r["matrix"] for r in recs})
    tracks = sorted({r["track"] for r in recs if r["track"] is not None})

    # Master rows: one per (matrix, track).
    rows = []
    for matrix in matrices:
        for track in tracks:
            r1 = ratios.get((matrix, track, 1))
            r8 = ratios.get((matrix, track, 8))
            if r1 is None and r8 is None and not any(
                    k[0] == matrix and k[1] == track for k in cells):
                continue
            flags = []
            for rr in (r1, r8):
                if not rr:
                    continue
                if rr["ratio"] is not None:
                    if rr["ratio"] < WIN_RATIO and "W" not in flags:
                        flags.append("W")
                    elif rr["ratio"] > LOSS_RATIO and "L" not in flags:
                        flags.append("L")
                if rr["best_rival"] is not None:
                    if not rr["smf_measured"] and "smf-miss" not in flags:
                        flags.append("smf-miss")
                    elif rr["smf_best"] is None and "smf-inacc" not in flags:
                        flags.append("smf-inacc")
            row = {"matrix": matrix, "track": track,
                   "group": mfield(matrix, "group", "board"),
                   "mtype": mfield(matrix, "mtype", "unknown"),
                   "n": mfield(matrix, "n", None), "nnz": mfield(matrix, "nnz", None),
                   "ratio1": r1["ratio"] if r1 else None, "ratio8": r8["ratio"] if r8 else None,
                   "flags": flags}
            rows.append(row)

    header = (["matrix", "group", "n", "nnz", "mtype", "track"]
              + [lbl + " 1T" for _, lbl in COL_1T]
              + [lbl + " 8T" for _, lbl in COL_8T]
              + ["best rival 1T", "ratio 1T", "ratio 8T", "flags"])

    def row_line(row):
        matrix, track = row["matrix"], row["track"]
        vals = [matrix, row["group"], row["n"] if row["n"] is not None else "-",
                row["nnz"] if row["nnz"] is not None else "-", row["mtype"], track]
        for col, _ in COL_1T:
            vals.append(cell_text(cells.get((matrix, track, 1, col))))
        for col, _ in COL_8T:
            if col == "smf":
                vals.append(cell_text(family_cell(cells, matrix, track, 8)))
            else:
                vals.append(cell_text(cells.get((matrix, track, 8, col))))
        r1 = ratios.get((matrix, track, 1))
        vals.append(fmt(r1["best_rival"]) if r1 else MISS)
        vals.append(fmt(row["ratio1"], 3))
        vals.append(fmt(row["ratio8"], 3))
        vals.append(",".join(row["flags"]) or "-")
        return vals

    rows.sort(key=lambda r: r["ratio1"] if r["ratio1"] is not None else float("-inf"), reverse=True)

    out_path = Path(args.out)
    master_rows = rows
    if len(rows) > 400:
        best = sorted((r for r in rows if r["ratio1"] is not None),
                      key=lambda r: r["ratio1"])[:20]
        worst = rows[:60]
        keep = list(worst)
        keep += [r for r in best if r not in keep]
        full_path = out_path.with_suffix(out_path.suffix + ".full.md")
        full_lines = ["# " + args.title + " (full master table)", ""] + md_table(header, [row_line(r) for r in rows])
        full_path.write_text("\n".join(full_lines) + "\n", encoding="utf-8")
        master_rows = keep

    lines = ["# " + args.title, "",
             "%d record(s) from %d file(s); threads: %s." % (len(recs), len(files),
                                                              ",".join(str(t) for t in sorted(threads_wanted))),
             "", "## Master table", ""]
    lines += md_table(header, [row_line(r) for r in master_rows])
    if len(rows) > 400:
        lines += ["", "Full table (%d rows): %s" % (len(rows), full_path.name)]

    # Summaries: shifted geomean per (group, mtype, track, threads) + overall per (track, threads).
    summ = {}
    for (matrix, track, th), rr in ratios.items():
        if rr["ratio"] is None:
            continue
        g, m = mfield(matrix, "group", "board"), mfield(matrix, "mtype", "unknown")
        shifted = (rr["smf_best"] + SHIFT_MS) / (rr["best_rival"] + SHIFT_MS)
        for key in ((g, m, track, th), ("all", "all", track, th)):
            d = summ.setdefault(key, {"xs": [], "wins": 0, "losses": 0})
            d["xs"].append(shifted)
            if rr["ratio"] < WIN_RATIO:
                d["wins"] += 1
            elif rr["ratio"] > LOSS_RATIO:
                d["losses"] += 1
    lines += ["", "## Summary (shifted geomean of wall ratios, +%.0f ms shift)" % SHIFT_MS, ""]
    srows = []
    for (g, m, track, th) in sorted(summ):
        d = summ[(g, m, track, th)]
        srows.append([g, m, track, th, len(d["xs"]), fmt(geomean(d["xs"]), 3), d["wins"], d["losses"]])
    lines += md_table(["group", "mtype", "track", "threads", "cells", "geomean", "wins", "losses"], srows)

    # Loss / win lists.
    loss_rows, win_rows = [], []
    for (matrix, track, th), rr in sorted(ratios.items()):
        if rr["ratio"] is None:
            continue
        entry = [matrix, track, th, fmt(rr["smf_best"]), fmt(rr["best_rival"]), fmt(rr["ratio"], 3)]
        if rr["ratio"] > LOSS_RATIO:
            loss_rows.append(entry)
        elif rr["ratio"] < WIN_RATIO:
            win_rows.append(entry)
    loss_rows.sort(key=lambda e: float(e[5]), reverse=True)
    win_rows.sort(key=lambda e: float(e[5]))
    lines += ["", "## Losses (ratio > %.1f)" % LOSS_RATIO, ""]
    lines += md_section(["matrix", "track", "threads", "smf ms", "best rival ms", "ratio"], loss_rows)
    lines += ["", "## Wins (ratio < %.1f)" % WIN_RATIO, ""]
    lines += md_section(["matrix", "track", "threads", "smf ms", "best rival ms", "ratio"], win_rows)

    # Memory comparison at threads=8 (max peak RSS per solver column; smf = max over smf builds).
    mem = {}
    for r in recs:
        if r["threads"] == MEM_THREADS and r["rss"] is not None:
            k = (r["matrix"], r["col"])
            mem[k] = max(mem.get(k, 0), r["rss"])
    mrows = []
    for matrix in matrices:
        smf_rss = max((mem.get((matrix, col), 0) for col, _ in COL_1T if is_smf(col)), default=None)
        smf_rss = smf_rss if smf_rss else None
        par = mem.get((matrix, "mkl_pardiso"))
        if not smf_rss or not par:
            continue
        ratio = smf_rss / par
        if ratio > 1.5 or smf_rss > BIG_RSS_BYTES:
            mrows.append([matrix, fmt(smf_rss / 1024 ** 3, 2), fmt(par / 1024 ** 3, 2), fmt(ratio, 2)])
    lines += ["", "## Memory (threads=%d, max peak RSS, GB)" % MEM_THREADS, ""]
    lines += md_section(["matrix", "smf", "pardiso", "smf/pardiso"], mrows)

    # Accuracy-gate misses: outcome Success but gate failed.
    grows = [[r["matrix"], r["track"], r["threads"], r["col"], r["trial"], r["why"]]
             for r in recs if r["outcome"] == "Success" and not r["ok"]]
    grows.sort(key=lambda e: (str(e[0]), str(e[1])))
    lines += ["", "## Accuracy-gate misses (%d)" % len(grows), ""]
    lines += md_section(["matrix", "track", "threads", "solver", "trial", "why"], grows)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote %s (%d master rows, %d records, %d files)" % (out_path, len(rows), len(recs), len(files)))


if __name__ == "__main__":
    main()
