"""The batches of bench_batch_planners, solved from Python with smf_solver.batch.

    python batch_python.py car_50.bin [--threads n] [--lanes n] [--reps n] [--count n] [--no-race] [--warm]

reads a file of batch_planners.py (or of bench_batch_planners --change, for --warm), compiles the planner's blocks with
smf_solver.batch.compile, and prints the same line as bench_batch_planners: the time includes the analysis. It also
prints how long compiling took and the time spent in Python around the solver.
"""
import argparse
import pathlib
import struct
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "packaging" / "python")]
import numpy as np
from smf_solver import batch

import batch_planners


def read(path):
    """The named arrays of a data file."""
    data, raw = {}, pathlib.Path(path).read_bytes()
    (count,), at = struct.unpack_from("<i", raw), 4
    for _ in range(count):
        (n,) = struct.unpack_from("<i", raw, at)
        key = raw[at + 4:at + 4 + n].decode()
        kind = raw[at + 4 + n:at + 5 + n]
        (size,) = struct.unpack_from("<q", raw, at + 5 + n)
        at += 13 + n
        dtype = np.int32 if kind == b"i" else np.float64
        data[key] = np.frombuffer(raw, dtype=dtype, count=size, offset=at)
        at += size * dtype().itemsize
    return data


def structure(d, blocks, names):
    nv, ng, npar, _, _, nuse = (int(v) for v in d["dims"][:6])
    s = batch.Structure(nv, ng, npar)
    types = [blocks[n] for n in names]
    kind = d["inst_type"]
    sizes = np.array([[t.num_vars, t.num_rows, t.num_params] for t in types])[kind]
    starts = np.vstack([np.zeros((1, 3), int), np.cumsum(sizes, axis=0)[:-1]])
    for k, t in enumerate(types):
        uses = np.flatnonzero(kind == k)
        if not len(uses):
            continue
        pick = lambda a, j, w: a[starts[uses, j][:, None] + np.arange(w)] if w else None
        s.add(t, vars=pick(d["inst_var"], 0, t.num_vars), rows=pick(d["inst_row"], 1, t.num_rows),
              params=pick(d["inst_par"], 2, t.num_params))
    return s


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("file")
    a.add_argument("--threads", type=int, default=1)
    a.add_argument("--lanes", type=int, default=0)
    a.add_argument("--reps", type=int, default=1)
    a.add_argument("--count", type=int, default=1 << 30)
    a.add_argument("--no-race", action="store_true")
    a.add_argument("--warm", action="store_true")
    a.add_argument("--flags", help="compiler flags instead of the defaults of smf_solver.batch.compile")
    args = a.parse_args()

    d = read(args.file)
    name = bytes(d["planner"].astype(np.uint8)).decode()
    nv, ng, npar, count = (int(v) for v in d["dims"][:4])
    count = min(count, args.count)
    types = batch_planners.PLANNERS[name].types()
    begin = time.perf_counter()
    blocks = batch.compile(types, flags=args.flags.split() if args.flags else None)
    compiled = time.perf_counter() - begin
    rows = lambda key, n: d[key][:count * n].reshape(count, n)
    problems = dict(start=rows("x0", nv), params=rows("p", npar), x_lower=rows("lbx", nv), x_upper=rows("ubx", nv),
                    row_lower=rows("lbg", ng), row_upper=rows("ubg", ng))
    warm = None
    if args.warm:  # the solutions of the problems before the change
        warm = dict(x=rows("old_x", nv), row_mult=rows("old_mult", ng), x_lower_mult=rows("old_zl", nv),
                    x_upper_mult=rows("old_zu", nv))
        problems["start"] = warm["x"]
    print(f"{name} N={int(d['dims'][7])}: {count} problems, {nv} variables, {ng} rows; blocks compiled or loaded in "
          f"{compiled:.2f} s")
    for _ in range(args.reps):
        begin = time.perf_counter()
        s = structure(d, blocks, [t.name for t in types])
        built = time.perf_counter()
        solver = batch.Solver(s, problems["x_lower"][0], problems["x_upper"][0], problems["row_lower"][0],
                              problems["row_upper"][0], threads=args.threads, lanes=args.lanes, race=not args.no_race)
        analysed = time.perf_counter()
        r = solver.solve(**problems, warm=warm)
        end = time.perf_counter()
        failed = int(np.sum(~r.ok))
        total = end - built  # as in bench_batch_planners: analysis and solve
        print(f"batch, {args.threads} threads: {total:.4f} s, {count / total:.2f} problems/s, "
              f"{int(r.iterations.sum())} iterations, {failed} failed")
        print(f"  structure {1e3 * (built - begin):.1f} ms, analysis {1e3 * (analysed - built):.1f} ms, solve "
              f"{end - analysed:.4f} s of which the solver {r.stats['seconds']:.4f} s: Python "
              f"{1e3 * (end - analysed - r.stats['seconds']):.2f} ms, {solver.lanes} lanes ({batch.instruction_set()})", flush=True)


if __name__ == "__main__":
    main()
