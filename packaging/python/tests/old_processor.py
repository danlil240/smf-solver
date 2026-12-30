"""The installed wheel on the processor this runs on: the C library, IPOPT with the plugin, and smf_batch.

    QEMU_CPU=Nehalem qemu-x86_64 python old_processor.py --openblas Nehalem --batch sse2

An instruction that the processor does not have ends the program. The options name the kernels that OpenBLAS and
smf_batch should choose there. Not collected by pytest: qemu-x86_64 emulates one program, not those it starts.
"""

from __future__ import annotations

import argparse
import ctypes
import pathlib
import random

import smf_solver


class Csc(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int), ("col_ptr", ctypes.POINTER(ctypes.c_int)),
                ("row_idx", ctypes.POINTER(ctypes.c_int)), ("values", ctypes.POINTER(ctypes.c_double))]


class Inertia(ctypes.Structure):
    _fields_ = [("pos", ctypes.c_int), ("neg", ctypes.c_int), ("zero", ctypes.c_int)]


def saddle_point(n: int, m: int, reach: int) -> list[dict[int, float]]:
    """Lower triangle by columns of [H B'; B 0]: n rows of H, coupled up to `reach` apart, and m constraints."""
    rng = random.Random(1)
    columns: list[dict[int, float]] = [{} for _ in range(n + m)]
    for j in range(n):
        columns[j][j] = 2.0 * reach
        for i in range(j + 1, min(n, j + reach + 1)):
            columns[j][i] = rng.uniform(-1, 1)
    for k in range(m):
        for j in rng.sample(range(n), 3):
            columns[j][n + k] = rng.uniform(1, 2)
    return columns


def solve(lib: ctypes.CDLL, name: str, columns: list[dict[int, float]], negative: int) -> None:
    n = len(columns)
    pointers = [0]
    for c in columns:
        pointers.append(pointers[-1] + len(c))
    rows = [i for c in columns for i in sorted(c)]
    values = (ctypes.c_double * len(rows))(*(c[i] for c in columns for i in sorted(c)))
    matrix = Csc(n, (ctypes.c_int * (n + 1))(*pointers), (ctypes.c_int * len(rows))(*rows), values)
    analysis, factor, inertia = ctypes.c_void_p(), ctypes.c_void_p(), Inertia()
    assert lib.smf_analyse(ctypes.byref(matrix), ctypes.byref(analysis)) == 0
    assert lib.smf_factor(analysis, values, 1, ctypes.byref(factor)) == 0
    assert lib.smf_inertia(factor, ctypes.byref(inertia)) == 0
    x = (ctypes.c_double * n)(*([1.0] * n))
    assert lib.smf_solve(analysis, factor, 1, x, 0) == 0
    residual = [-1.0] * n
    for j, c in enumerate(columns):
        for i, v in c.items():
            residual[i] += v * x[j]
            if i != j:
                residual[j] += v * x[i]
    worst = max(map(abs, residual))
    print(f"{name}: n = {n}, inertia {inertia.pos} {inertia.neg} {inertia.zero}, residual {worst:.1e}", flush=True)
    assert (inertia.pos, inertia.neg, inertia.zero) == (n - negative, negative, 0)
    assert worst < 1e-8
    lib.smf_free_factor(ctypes.byref(factor))
    lib.smf_free_analysis(ctypes.byref(analysis))


def check_library() -> None:
    lib = ctypes.CDLL(smf_solver.c_library_path())
    lib.smf_factor.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_void_p]
    lib.smf_solve.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
                              ctypes.c_int]
    lib.smf_inertia.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    print("smf", smf_solver.version(), flush=True)
    solve(lib, "small fronts", saddle_point(3000, 600, 4), 600)
    solve(lib, "one large front, with OpenBLAS", saddle_point(500, 100, 500), 100)


def openblas_core() -> str:
    path, = (pathlib.Path(smf_solver.__file__).parents[1] / "smf_solver.libs").glob("*openblas*")
    lib = ctypes.CDLL(str(path))
    lib.openblas_get_corename.restype = ctypes.c_char_p
    return lib.openblas_get_corename().decode()


def check_ipopt() -> None:
    import casadi as ca
    x = ca.SX.sym("x", 200)
    f = ca.sumsqr(x[1:] - x[:-1] ** 2) + ca.sumsqr(1 - x)
    g = x[2:] + x[1:-1] * x[:-2]
    options = smf_solver.casadi_options(native=False, extra_ipopt={"print_level": 0})
    options["print_time"] = False
    solver = ca.nlpsol("s", "ipopt", {"x": x, "f": f, "g": g}, options)
    solution = solver(x0=0.5, lbx=-2, ubx=2, lbg=0, ubg=1.5)
    print("IPOPT:", solver.stats()["return_status"], float(solution["f"]), flush=True)
    assert solver.stats()["success"]


def check_batch() -> str:
    import casadi as ca
    import numpy as np
    from smf_solver import batch
    z, p = ca.SX.sym("z", 2), ca.SX.sym("p", 1)
    # The compiler is a program of its own and would take the "native" processor for the real one.
    blocks = batch.compile([batch.Block("b", z, p, objective=ca.sumsqr(z - p), rows=z[0] * z[1])], flags=["-O2"])
    structure = batch.Structure(2, 1, 1)
    structure.add(blocks.b, vars=[[0, 1]], rows=[[0]], params=[[0]])
    solver = batch.Solver(structure, np.full(2, -10.0), np.full(2, 10.0), np.ones(1), np.full(1, 4.0))
    r = solver.solve(np.ones((9, 2)), np.linspace(1.2, 1.8, 9)[:, None])
    print("smf_batch:", batch.instruction_set(), r.status_names, flush=True)
    assert np.all(r.ok)
    np.testing.assert_allclose(r.x, np.linspace(1.2, 1.8, 9)[:, None] * [1, 1], atol=1e-5)
    return batch.instruction_set()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--openblas", help="the kernels OpenBLAS should choose")
    parser.add_argument("--batch", help="the instruction set smf_batch should choose")
    args = parser.parse_args()
    check_library()
    core = openblas_core()
    print("OpenBLAS:", core, flush=True)
    assert args.openblas in (None, core)
    check_ipopt()
    chosen = check_batch()
    assert args.batch in (None, chosen)
    print("all passed")
