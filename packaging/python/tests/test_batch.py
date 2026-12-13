"""smf_solver.batch on a small trajectory problem, against CasADi's IPOPT.

Needs libsmf_batch_c (smf built with -DSMF_BUILD_BATCH=ON; SMF_LIB_DIR or SMF_BATCH_LIB says where), CasADi and a C++
compiler; skipped otherwise, or an error with SMF_REQUIRE_BATCH=1 (as in the wheel builds).
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

try:
    import casadi as ca
    import numpy as np

    from smf_solver import batch
except ImportError as e:  # pragma: no cover
    MISSING = str(e)
else:
    MISSING = ""

N = 20      # time steps
NX, NU = 4, 2


def _available() -> str:
    if MISSING:
        return MISSING
    try:
        batch._library()
    except OSError as e:
        return str(e)
    return ""


SKIP = _available()
if SKIP and os.environ.get("SMF_REQUIRE_BATCH") == "1":
    raise RuntimeError(f"the smf_batch tests cannot run: {SKIP}")


def _blocks():
    z, p = ca.SX.sym("z", 2 * NX + NU), ca.SX.sym("p", 1)  # [state, control, next state], [time step]
    x, u, xn, h = z[:NX], z[NX:NX + NU], z[NX + NU:], p[0]
    a = ca.vertcat(x[2], x[3], u[0], u[1] - 0.5 * x[3] ** 2 * ca.sin(x[0]))
    step = batch.Block("step", z, p, objective=h * ca.sumsqr(u), rows=x + h * a - xn)
    q, o = ca.SX.sym("q", 2), ca.SX.sym("o", 3)  # position, obstacle [x, y, radius]
    avoid = batch.Block("avoid", q, o, rows=ca.sumsqr(q - o[:2]) - o[2] ** 2)
    return [step, avoid]


class Trajectory:
    """Move a point from (0, 0) to (1, 1) past a round obstacle; variables are N + 1 states and N controls."""

    def __init__(self, blocks):
        self.num_vars = (N + 1) * NX + N * NU
        self.state = lambda k: np.arange(NX) + k * (NX + NU)
        self.control = lambda k: np.arange(NU) + k * (NX + NU) + NX
        s = batch.Structure(self.num_vars, N * NX + (N - 1), 4)
        k = np.arange(N)
        s.add(blocks.step, vars=np.stack([np.concatenate([self.state(i), self.control(i), self.state(i + 1)]) for i in k]),
              rows=np.stack([np.arange(NX) + i * NX for i in k]), params=np.zeros((N, 1), int))
        s.add(blocks.avoid, vars=np.stack([self.state(i)[:2] for i in range(1, N)]),
              rows=N * NX + np.arange(N - 1)[:, None], params=np.tile([1, 2, 3], (N - 1, 1)))
        self.structure = s
        lo, hi = np.full(self.num_vars, -np.inf), np.full(self.num_vars, np.inf)
        for k in range(N):
            lo[self.control(k)], hi[self.control(k)] = -6.0, 6.0
        lo[self.state(0)] = hi[self.state(0)] = [0, 0, 0, 0]
        lo[self.state(N)] = hi[self.state(N)] = [1, 1, 0, 0]
        self.x_lower, self.x_upper = lo, hi
        self.row_lower = np.concatenate([np.zeros(N * NX), np.zeros(N - 1)])
        self.row_upper = np.concatenate([np.zeros(N * NX), np.full(N - 1, np.inf)])

    def params(self, obstacles):
        """One row per problem: time step, obstacle x, y, radius."""
        obstacles = np.atleast_2d(obstacles)
        return np.column_stack([np.full(len(obstacles), 1.0 / N), obstacles])

    def start(self, count):
        """Straight lines from start to goal, bent a little below the diagonal."""
        x = np.zeros((count, self.num_vars))
        for k in range(N + 1):
            t = k / N
            x[:, self.state(k)[:2]] = [t, t - 0.25 * np.sin(np.pi * t)]
        return x

    def casadi(self, blocks_py):
        """f and g of the whole problem as CasADi functions of x and the parameters."""
        step, avoid = blocks_py
        x, p = ca.SX.sym("x", self.num_vars), ca.SX.sym("p", 4)
        f, g = 0, []
        for k in range(N):
            fk, gk = step.values(ca.vertcat(x[self.state(k)], x[self.control(k)], x[self.state(k + 1)]), p[0])
            f += fk
            g.append(gk)
        for k in range(1, N):
            g.append(avoid.values(x[self.state(k)[:2]], p[1:])[1])
        return x, p, f, ca.vertcat(*g)


@unittest.skipIf(SKIP, SKIP)
class BatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cache = tempfile.mkdtemp(prefix="smf_blocks_")
        os.environ["SMF_BLOCKS_CACHE"] = cls.cache
        cls.blocks_py = _blocks()
        begin = time.perf_counter()
        cls.blocks = batch.compile(cls.blocks_py)
        cls.compile_seconds = time.perf_counter() - begin
        cls.t = Trajectory(cls.blocks)
        rng = np.random.default_rng(3)
        cls.obstacles = np.column_stack([0.5 + 0.05 * rng.standard_normal(12), 0.5 + 0.05 * rng.standard_normal(12),
                                         np.full(12, 0.2)])

    def solver(self, **options) -> batch.Solver:
        t = self.t
        return batch.Solver(t.structure, t.x_lower, t.x_upper, t.row_lower, t.row_upper, **options)

    def test_instruction_set(self) -> None:
        lanes = {"avx512": 8, "avx2": 4, "sse2": 2, "neon": 2, "scalar": 2}
        self.assertIn(batch.instruction_set(), lanes)
        self.assertEqual(batch.native_lanes(), lanes[batch.instruction_set()])
        self.assertLessEqual(self.solver().lanes, batch.native_lanes())

    def test_derivatives(self) -> None:
        rng = np.random.default_rng(0)
        for b in self.blocks:
            error = b.derivative_error(rng.standard_normal(b.num_vars), rng.uniform(0.1, 1, b.num_params))
            self.assertLess(error, 1e-6, b.name)

    def test_solutions_are_ipopt_solutions(self) -> None:
        t = self.t
        solver = self.solver(threads=2)
        r = solver.solve(t.start(len(self.obstacles)), t.params(self.obstacles))
        self.assertTrue(np.all(r.status == batch.SOLVED), r.status_names)
        self.assertEqual(r.x.shape, (len(self.obstacles), t.num_vars))
        x, p, f, g = t.casadi(self.blocks_py)
        nlp = ca.nlpsol("ipopt", "ipopt", {"x": x, "p": p, "f": f, "g": g},
                        {"print_time": False, "ipopt": {"print_level": 0, "tol": 1e-10}})
        for k in range(len(self.obstacles)):
            # IPOPT started at smf's solution stays there.
            sol = nlp(x0=r.x[k], p=t.params(self.obstacles[k])[0], lbx=t.x_lower, ubx=t.x_upper, lbg=t.row_lower,
                      ubg=t.row_upper, lam_g0=r.row_mult[k], lam_x0=r.x_upper_mult[k] - r.x_lower_mult[k])
            self.assertTrue(nlp.stats()["success"])
            self.assertAlmostEqual(float(sol["f"]), r.objective[k], delta=1e-6 * (1 + abs(r.objective[k])))
            self.assertLess(np.max(np.abs(np.array(sol["x"]).ravel() - r.x[k])), 1e-4)
            self.assertLess(np.max(np.abs(np.array(sol["lam_g"]).ravel() - r.row_mult[k])), 1e-3)
        self.assertLess(np.max(r.violation), 1e-7)
        self.assertGreater(r.stats["rounds"], 0)

    def test_warm_start(self) -> None:
        t = self.t
        solver = self.solver()
        n = len(self.obstacles)
        cold = solver.solve(t.start(n), t.params(self.obstacles))
        moved = self.obstacles + [0.01, -0.01, 0.0]
        warm = solver.solve(params=t.params(moved), warm=cold)
        again = solver.solve(t.start(n), t.params(moved))
        self.assertTrue(np.all(warm.ok) and np.all(again.ok))
        self.assertLess(warm.iterations.sum(), 0.7 * again.iterations.sum())
        np.testing.assert_allclose(warm.objective, again.objective, rtol=1e-6)
        # One set of results starts every problem.
        one = solver.solve(params=t.params(moved), warm=solver.solve(t.start(1), t.params(self.obstacles[0])))
        self.assertEqual(len(one), n)
        self.assertTrue(np.all(one.ok))

    def test_shared_arrays_count_and_invalid_problems(self) -> None:
        t = self.t
        solver = self.solver()
        r = solver.solve(t.start(1)[0], t.params(self.obstacles[0])[0], count=3)
        self.assertEqual(len(r), 3)
        self.assertTrue(np.all(r.ok))
        np.testing.assert_array_equal(r.x[0], r.x[2])

        lower = np.tile(t.x_lower, (3, 1))
        lower[1, t.control(2)[0]] = -np.inf  # another kind of bound
        r = solver.solve(t.start(3), t.params(self.obstacles[:3]), x_lower=lower)
        self.assertEqual(list(r.status), [batch.SOLVED, batch.INVALID_PROBLEM, batch.SOLVED])
        self.assertIn("variable", r.message[1])
        self.assertTrue(np.all(np.isnan(r.x[1])))
        with self.assertRaises(ValueError):
            solver.solve(t.start(3), t.params(self.obstacles[:2]))
        with self.assertRaises(ValueError):
            solver.solve(t.start(1)[:, :5], t.params(self.obstacles[:1]))

    def test_time_limit(self) -> None:
        t = self.t
        n = len(self.obstacles)
        start, params = t.start(n), t.params(self.obstacles)
        free = self.solver(lanes=2, race=False).solve(start, params)
        timed = self.solver(lanes=2, race=False, max_seconds=100.0).solve(start, params)
        np.testing.assert_array_equal(free.x, timed.x)
        none = self.solver(max_seconds=1e-9).solve(start, params, warm=free)
        self.assertEqual(none.status_names, ["time_limit"] * n)
        np.testing.assert_array_equal(none.iterations, 0)
        np.testing.assert_array_equal(none.x, start)
        np.testing.assert_array_equal(none.row_mult, free.row_mult)
        self.assertTrue(np.all(np.isinf(none.violation)))
        self.assertFalse(np.any(none.ok))
        with self.assertRaises(ValueError):
            self.solver(max_seconds=0.0)

    def test_same_results_for_any_threads_without_race(self) -> None:
        t = self.t
        n = len(self.obstacles)
        first = self.solver(lanes=2, race=False).solve(t.start(n), t.params(self.obstacles))
        second = self.solver(lanes=2, race=False, threads=3).solve(t.start(n), t.params(self.obstacles))
        np.testing.assert_array_equal(first.x, second.x)
        np.testing.assert_array_equal(first.row_mult, second.row_mult)
        np.testing.assert_array_equal(first.iterations, second.iterations)

    def test_structure_errors(self) -> None:
        s = batch.Structure(self.t.num_vars, N * NX + N, 4)  # the last row has no block
        with self.assertRaises(ValueError):
            s.add(self.blocks.avoid, vars=[[0, 1, 2]], rows=[[0]], params=[[1, 2, 3]])
        with self.assertRaises(ValueError):
            batch.Solver(s)
        s.add(self.blocks.avoid, vars=[0, 1], rows=[0], params=[1, 2, 3])
        with self.assertRaises(ValueError):
            batch.Solver(s)

    def test_cache_and_sources(self) -> None:
        begin = time.perf_counter()
        again = batch.compile(self.blocks_py)
        self.assertEqual(again.path, self.blocks.path)
        self.assertLess(time.perf_counter() - begin, max(1.0, 0.5 * self.compile_seconds))
        with tempfile.TemporaryDirectory() as d:
            source = batch.write_sources(d, self.blocks_py, namespace="mine")
            self.assertIn("mine::step<>()", source.read_text())
            self.assertTrue((pathlib.Path(d) / "blocks.hpp").is_file())
            for name in ("blocks.hpp", "blocks.cpp"):
                self.assertNotIn(b"\r", (pathlib.Path(d) / name).read_bytes())

    def test_native_flags_belong_to_one_processor(self) -> None:
        native, fixed = ["-O3", "-march=native"], ["-O3", "-march=x86-64-v3"]
        with mock.patch.object(batch, "_processor", return_value="one"):
            one = batch._target_machine(native), batch._target_machine(fixed)
        with mock.patch.object(batch, "_processor", return_value="another"):
            another = batch._target_machine(native), batch._target_machine(fixed)
        self.assertNotEqual(one[0], another[0])
        self.assertEqual(one[1], another[1])
        self.assertTrue(batch._processor())


if __name__ == "__main__":
    unittest.main()
