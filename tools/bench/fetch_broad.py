#!/usr/bin/env python3
"""Fetch a broad curated set of real-symmetric square matrices from the
SuiteSparse Matrix Collection (sparse.tamu.edu) into a flat output directory
and write a JSON case list consumable by a benchmark screen script.

This complements fetch_suitesparse.py (which pins a small recommended set).
Here we sweep whole groups, pre-filter by size, sample large groups
deterministically, download each matrix archive, validate the Matrix Market
header (real / symmetric / coordinate, not complex / integer / binary /
pattern / skew, square), and record a flat case list.

Usage:
  python tools/bench/fetch_broad.py --out DIR --json PATH
      [--groups LIST|all] [--only NAMES] [--max-rows N] [--max-nnz N]
      [--dedup-json PATH] [--cache-pages] [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
from html.parser import HTMLParser

# Mirror templates for a matrix archive, tried in order.
MIRRORS = [
    "https://www.cise.ufl.edu/research/sparse/MM/{group}/{name}.tar.gz",
    "https://sparse.tamu.edu/MM/{group}/{name}.tar.gz",
]

# Group -> max_count to keep after pre-filters (None = "full", keep all).
GROUPS: dict[str, int | None] = {
    # Full sets.
    "GHS_indef": None, "GHS_psdef": None, "Schenk": None, "Schenk_IBMNA": None,
    "Schenk_AFE": None, "DNVS": None, "Dattorro": None, "Rucci": None,
    "Hardesty": None, "QLi": None, "QY": None, "Zaoui": None, "ANSYS": None,
    "NYPA": None, "Gupta": None, "Qaplib": None, "Mulvey": None,
    "Stevenson": None, "Morandini": None, "Watson": None, "Zitney": None,
    "VanVelzen": None, "Mallya": None, "FlowIPM22": None, "TSOPF": None,
    "LeGresley": None, "IPSO": None, "HVDC": None, "YCheng": None,
    "PowerSystem": None, "TAMU_SmartGridCenter": None, "ND": None, "AMD": None,
    "Schmid": None, "UTEP": None, "Rothberg": None, "Pothen": None,
    "TKK": None, "Cylshell": None, "Chen": None, "VDOL": None, "Gset": None,
    "Bai": None, "HB": None, "JGD_Margulies": None, "Hollinger": None,
    # Sampled sets.
    "Meszaros": 40, "LPnetlib": 40, "Mittelmann": 30, "Grund": 12,
    "PARSEC": 12, "Nasa": 10, "Rommes": 12, "Oberwolfach": 15,
    "Boeing": 16, "ML_Graph": 15,
}

# Groups whose matrices are treated as positive definite in the case list.
SPD_GROUPS = {"GHS_psdef", "DNVS"}
# Collections flag these as positive definite; group-based mtype alone would
# mislabel them indefinite (safe but slow). Provenance: fetch_suitesparse.py CATALOG.
SPD_NAMES = {
    "finan512", "cfd2", "pwtk", "af_shell7", "G3_circuit", "nd24k",
    "thermal1", "thermal2", "Dubcova3", "oilpan", "bmwcra_1", "apache2",
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(group: str, name: str, dest: pathlib.Path) -> str:
    last_err = ""
    for tmpl in MIRRORS:
        url = tmpl.format(group=group, name=name)
        req = urllib.request.Request(url, headers={"User-Agent": "smf-bench/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r, dest.open("wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            with dest.open("rb") as f:
                if f.read(2) != b"\x1f\x8b":
                    raise ValueError("not a gzip archive")
            return url
        except Exception as exc:  # try the next mirror
            last_err = f"{url}: {exc}"
            dest.unlink(missing_ok=True)
    raise RuntimeError(last_err)


def read_header(mtx: pathlib.Path) -> tuple[str, int, int, int]:
    with mtx.open("r", encoding="ascii", errors="replace") as f:
        banner = f.readline().strip()
        line = f.readline()
        while line.startswith("%"):
            line = f.readline()
        rows, cols, nnz = (int(t) for t in line.split()[:3])
    return banner, rows, cols, nnz


class GroupTableParser(HTMLParser):
    """Collect matrix table rows keyed by cell CSS class (column-name,
    column-num_rows, column-num_cols, column-nonzeros, column-kind, ...).
    The group page's matrix table has id='matrices'; a row is identified by
    the presence of a column-name cell, so the group-description and other
    tables are ignored. (The site's name link href is /{group}/{name}, not
    /matrices/{group}/{name}, so class-based parsing is used.)"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[dict[str, str]] = []
        self._cells: dict[str, str] | None = None
        self._cur_class: str | None = None
        self._cur_text: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._cells = {}
        elif tag == "td" and self._cells is not None:
            cls = (dict(attrs).get("class") or "").split()
            self._cur_class = next((c for c in cls if c.startswith("column-")), None)
            self._cur_text = []
        elif tag == "th":
            self._cur_text = None  # header cell: not data

    def handle_endtag(self, tag: str) -> None:
        if tag == "td" and self._cells is not None and self._cur_text is not None:
            if self._cur_class:
                self._cells[self._cur_class] = "".join(self._cur_text).strip()
            self._cur_class = None
            self._cur_text = None
        elif tag == "tr" and self._cells is not None:
            if self._cells:
                self.rows.append(self._cells)
            self._cells = None

    def handle_data(self, data: str) -> None:
        if self._cur_text is not None:
            self._cur_text.append(data)


def fetch_group_page(group: str, cache: pathlib.Path | None) -> str:
    """Fetch a group index page; cache it under `cache` when given."""
    if cache is not None:
        cf = cache / f"{group}.html"
        if cf.exists():
            return cf.read_text(encoding="utf-8", errors="replace")
    url = f"https://sparse.tamu.edu/{group}?per_page=All"
    req = urllib.request.Request(url, headers={"User-Agent": "smf-bench/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        html = r.read().decode("utf-8", errors="replace")
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        (cache / f"{group}.html").write_text(html, encoding="utf-8")
    return html


def parse_group_rows(html: str) -> list[dict[str, object]]:
    """Extract {name, rows, cols, nnz, kind} from every matrix table row."""
    p = GroupTableParser()
    p.feed(html)
    out: list[dict[str, object]] = []
    for cells in p.rows:
        name = cells.get("column-name", "").strip()
        if not name:
            continue
        try:
            rows = int(cells["column-num_rows"].replace(",", "").strip())
            cols = int(cells["column-num_cols"].replace(",", "").strip())
            nnz = int(cells["column-nonzeros"].replace(",", "").strip())
        except (KeyError, ValueError):
            continue
        out.append({"name": name, "rows": rows, "cols": cols,
                    "nnz": nnz, "kind": cells.get("column-kind")})
    return out


def sample(cands: list[dict[str, object]], max_count: int) -> list[dict[str, object]]:
    """Evenly spaced subset by (nnz, name); deterministic, no RNG."""
    if len(cands) <= max_count:
        return cands
    cands = sorted(cands, key=lambda c: (c["nnz"], c["name"]))
    n = len(cands)
    if max_count <= 1:
        idxs = [0]
    else:
        idxs = [round(i * (n - 1) / (max_count - 1)) for i in range(max_count)]
    seen: set[int] = set()
    result = []
    for i in idxs:
        if i not in seen:
            seen.add(i)
            result.append(cands[i])
    return result


def extract_mtx(archive: pathlib.Path, name: str, out: pathlib.Path) -> None:
    """Extract <name>.mtx from the archive into the flat output dir."""
    with tarfile.open(archive, "r:gz") as tf:
        mtx_members = [m for m in tf.getmembers()
                       if m.isfile() and m.name.endswith(".mtx")]
        member = next((m for m in mtx_members
                       if m.name.endswith(f"/{name}.mtx")), None)
        if member is None and len(mtx_members) == 1:
            member = mtx_members[0]
        if member is None:
            raise RuntimeError(f"no .mtx member for {name} in {archive.name}")
        member.name = f"{name}.mtx"
        if sys.version_info >= (3, 12):
            tf.extract(member, out, filter="data")
        else:  # older Python: no filter kwarg; write the member bytes directly
            src = tf.extractfile(member)
            if src is None:
                raise RuntimeError(f"cannot read member {member.name}")
            with src, (out / f"{name}.mtx").open("wb") as dst:
                shutil.copyfileobj(src, dst)


def validate_mtx(mtx: pathlib.Path) -> tuple[bool, str, int, int]:
    """Check the Matrix Market header; return (ok, reason, n, nnz)."""
    banner, rows, cols, nnz = read_header(mtx)
    b = banner.lower()
    for bad in ("complex", "integer", "binary", "pattern", "skew"):
        if bad in b:
            return False, f"banner contains '{bad}'", rows, nnz
    for need in ("coordinate", "symmetric", "real"):
        if need not in b:
            return False, f"banner missing '{need}'", rows, nnz
    if rows != cols:
        return False, f"not square {rows}x{cols}", rows, nnz
    return True, "", rows, nnz


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default="", help="case-list output path (required unless --dry-run)")
    ap.add_argument("--groups", default="all",
                    help="comma-separated group names, or 'all'")
    ap.add_argument("--only", default="",
                    help="comma-separated matrix names to restrict to")
    ap.add_argument("--max-rows", type=int, default=100000)
    ap.add_argument("--max-nnz", type=int, default=1500000)
    ap.add_argument("--dedup-json", default="")
    ap.add_argument("--cache-pages", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    if not args.dry_run and not args.json:
        ap.error("--json is required unless --dry-run")
    json_path = pathlib.Path(args.json) if args.json else None
    only = {s for s in args.only.split(",") if s}
    dedup: set[str] = set()
    if args.dedup_json:
        try:
            dedup = {c["name"] for c in
                     json.loads(pathlib.Path(args.dedup_json).read_text(encoding="utf-8"))}
        except Exception as exc:
            print(f"warning: cannot read --dedup-json {args.dedup_json}: {exc}")

    if args.groups.strip().lower() == "all":
        groups = list(GROUPS)
    else:
        groups = [s for s in args.groups.split(",") if s]
        for g in groups:
            if g not in GROUPS:
                print(f"warning: unknown group '{g}', skipping", flush=True)
        groups = [g for g in groups if g in GROUPS]

    cache = pathlib.Path(tempfile.gettempdir()) / "fetch_broad_pages" if args.cache_pages else None
    existing: list[dict] = []
    if json_path is not None and json_path.exists():
        try:
            existing = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"warning: cannot read existing --json {json_path}: {exc}")

    # Select candidates per group: parse page, pre-filter, then sample.
    selected: list[tuple[str, dict]] = []
    per_group: dict[str, int] = {}
    raw_per_group: dict[str, int] = {}
    page_failures: list[str] = []
    for group in groups:
        try:
            html = fetch_group_page(group, cache)
            rows = parse_group_rows(html)
        except Exception as exc:
            page_failures.append(f"{group}: {exc}")
            print(f"FAILED page {group}: {exc}", flush=True)
            per_group[group] = 0
            raw_per_group[group] = 0
            continue
        if not rows:
            page_failures.append(f"{group}: 0 rows parsed")
            print(f"FAILED page {group}: 0 rows parsed", flush=True)
            per_group[group] = 0
            raw_per_group[group] = 0
            continue
        raw_per_group[group] = len(rows)
        cands = [r for r in rows
                 if r["rows"] == r["cols"] and r["rows"] <= args.max_rows
                 and r["nnz"] <= args.max_nnz and r["name"] not in dedup]
        if only:
            cands = [r for r in cands if r["name"] in only]
        else:
            max_count = GROUPS[group]
            if max_count is not None:
                cands = sample(cands, max_count)
        per_group[group] = len(cands)
        selected.extend((group, r) for r in cands)
        print(f"{group}: {len(rows)} matrices parsed, {len(cands)} candidates", flush=True)

    if args.dry_run:
        print("matrices parsed per group: "
              + ", ".join(f"{g}={raw_per_group[g]}" for g in groups))
        print(f"total candidates: {len(selected)}")
        if page_failures:
            print("page failures:\n  " + "\n  ".join(page_failures))
        return 0

    out.mkdir(parents=True, exist_ok=True)
    cases: list[dict] = []
    fetched_names: set[str] = set()
    n_fetched = n_invalid = 0
    failures = list(page_failures)
    downloaded = False

    def persist() -> None:
        merged = [e for e in existing if e.get("name") not in fetched_names]
        merged.extend(cases)
        merged.sort(key=lambda c: (c.get("group", ""), c.get("name", "")))
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

    for group, r in selected:
        name = str(r["name"])
        mtx = out / f"{name}.mtx"
        try:
            if mtx.exists():
                ok, reason, n, nnz = validate_mtx(mtx)
                if ok:
                    mtype = "spd" if (group in SPD_GROUPS or name in SPD_NAMES) else "indefinite"
                    cases.append({"name": name, "group": group, "mtype": mtype,
                                  "mode": "cold", "n": n, "nnz": nnz, "note": "",
                                  "path": (out / f"{name}.mtx").resolve().as_posix(),
                                  "source": f"SuiteSparse {group}/{name}"})
                    fetched_names.add(name)
                    n_fetched += 1
                    print(f"present {group}/{name} n={n} nnz={nnz}", flush=True)
                    continue
                mtx.unlink()
                n_invalid += 1
                print(f"skip {group}/{name}: {reason}", flush=True)
                continue
            if downloaded:
                time.sleep(0.1)
            downloaded = True
            archive = out / f"{name}.tar.gz"
            try:
                download(group, name, archive)
                extract_mtx(archive, name, out)
            finally:
                archive.unlink(missing_ok=True)
            ok, reason, n, nnz = validate_mtx(mtx)
            if not ok:
                mtx.unlink()
                n_invalid += 1
                print(f"skip {group}/{name}: {reason}", flush=True)
                continue
            mtype = "spd" if (group in SPD_GROUPS or name in SPD_NAMES) else "indefinite"
            cases.append({"name": name, "group": group, "mtype": mtype,
                          "mode": "cold", "n": n, "nnz": nnz, "note": "",
                          "path": (out / f"{name}.mtx").resolve().as_posix(),
                          "source": f"SuiteSparse {group}/{name}"})
            fetched_names.add(name)
            n_fetched += 1
            print(f"fetched {group}/{name} n={n} nnz={nnz} {mtype}", flush=True)
            if n_fetched % 25 == 0:
                persist()
        except Exception as exc:
            failures.append(f"{group}/{name}: {exc}")
            print(f"FAILED {group}/{name}: {exc}", flush=True)

    persist()
    print(f"fetched={n_fetched} skipped-invalid={n_invalid} failed={len(failures) - len(page_failures)}")
    print("candidates per group: " + ", ".join(f"{g}={per_group[g]}" for g in groups))
    if failures:
        print("failures:\n  " + "\n  ".join(failures))
    print(f"wrote {json_path} with {len(cases) + len([e for e in existing if e.get('name') not in fetched_names])} entries")
    return 0 if n_fetched >= 1 else 1


if __name__ == "__main__":
    sys.exit(main())
