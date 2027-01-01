"""Tests of smf_solver.solve and smf_solver.factorize (smf_solver/linalg.py).

They need numpy, scipy and the built libsmf_c (SMF_LIB_DIR or the wheel) and are skipped without them, unless
SMF_REQUIRE_LINALG=1 (as in the wheel builds).
"""

from __future__ import annotations

import gc
import os
import pathlib
import sys
import threading
import unittest
import warnings
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import smf_solver

REQUIRED = os.environ.get("SMF_REQUIRE_LINALG") == "1"
try:
    import numpy as np
    import scipy.sparse as sp
    from smf_solver import linalg

    linalg._library()
    MISSING = ""
except (ImportError, OSError) as e:
    if REQUIRED:
        raise
    MISSING = str(e)


def poisson(m):
    t = sp.diags([-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1)], [-1, 0, 1])
    e = sp.identity(m)
    return sp.csc_matrix(sp.kron(t, e) + sp.kron(e, t))


def kkt(n=60, m=25, seed=0):
    """[H J'; J 0] with H positive definite and J of full rank: inertia (n, m, 0)."""
    rng = np.random.default_rng(seed)
    h = sp.diags(rng.uniform(1, 10, n))
    j = sp.csc_matrix(np.hstack([np.eye(m), rng.standard_normal((m, n - m)) * (rng.random((m, n - m)) < 0.1)]))
    return sp.csc_matrix(sp.bmat([[h, j.T], [j, None]]))


@unittest.skipIf(MISSING, MISSING)
class LinalgTest(unittest.TestCase):
    def check(self, a, x, b):
        r = np.abs(a @ x - b).max()
        self.assertLessEqual(r, 1e-10 * (np.abs(a).sum(axis=1).max() * np.abs(x).max() + np.abs(b).max()))

    # ---- solve

    def test_positive_definite(self):
        a = poisson(20)
        b = np.arange(400.0)
        for posdef in (False, True):
            x = smf_solver.solve(a, b, posdef=posdef)
            self.assertEqual(x.shape, (400,))
            self.check(a, x, b)

    def test_indefinite(self):
        a = kkt()
        b = np.sin(np.arange(a.shape[0]))
        self.check(a, smf_solver.solve(a, b), b)

    def test_zero_diagonal(self):
        x = smf_solver.solve(sp.csc_matrix([[0.0, 2.0], [2.0, 0.0]]), [4.0, 6.0])
        np.testing.assert_allclose(x, [3.0, 2.0])

    def test_every_format_gives_the_same(self):
        a = kkt()
        b = np.ones(a.shape[0])
        x = smf_solver.solve(a, b)
        others = [a.tocsr(), a.tocoo(), a.tolil(), a.todok(), a.tobsr(), a.todia(), a.toarray()]
        if hasattr(sp, "csr_array"):
            others.append(sp.csr_array(a))
        for other in others:
            np.testing.assert_array_equal(smf_solver.solve(other, b), x, str(type(other)))

    def test_duplicates_are_summed_and_the_input_is_unchanged(self):
        a = sp.coo_matrix(([1.0, 3.0, 1.0, 1.0, 3.0], ([0, 0, 1, 0, 1], [0, 0, 0, 1, 1])), shape=(2, 2))
        np.testing.assert_allclose(smf_solver.solve(a, [5.0, 4.0]), [1.0, 1.0])
        self.assertEqual(a.nnz, 5)
        # a CSC matrix with unsorted rows and a duplicate
        data, rows, cols = np.array([1.0, 1.0, 3.0, 3.0, 1.0]), np.array([1, 0, 0, 1, 0]), np.array([0, 3, 5])
        c = sp.csc_matrix((data, rows, cols), shape=(2, 2))
        np.testing.assert_allclose(smf_solver.solve(c, [5.0, 4.0]), [1.0, 1.0])
        np.testing.assert_array_equal(c.indices, [1, 0, 0, 1, 0])
        np.testing.assert_array_equal(c.data, [1.0, 1.0, 3.0, 3.0, 1.0])

    def test_duplicates_of_small_types_do_not_overflow(self):
        rows, cols = [0, 0, 1], [0, 0, 1]
        for make in (sp.coo_matrix, sp.csc_matrix, sp.csr_matrix):
            a = make((np.array([100, 100, 1], np.int8), (rows, cols)), shape=(2, 2))
            if make is not sp.coo_matrix:  # these sum when they are made: give them the duplicates as they are
                a = make((np.array([100, 100, 1], np.int8), np.array(rows), np.array([0, 2, 3])), shape=(2, 2))
            np.testing.assert_allclose(smf_solver.solve(a, [200.0, 3.0]), [1.0, 3.0], err_msg=str(make))
        a = sp.coo_matrix((np.array([True, True, True]), (rows, cols)), shape=(2, 2))
        np.testing.assert_allclose(smf_solver.solve(a, [2.0, 3.0]), [1.0, 3.0])

    def test_the_other_triangle_may_hold_anything(self):
        for value in (np.nan, np.inf):
            a = np.array([[2.0, value], [1.0, 2.0]])
            for matrix, triangle, other in ((a, "lower", "upper"), (a.T, "upper", "lower")):
                np.testing.assert_allclose(smf_solver.solve(sp.csc_matrix(matrix), [3.0, 3.0], triangle=triangle), [1, 1])
                for used in (other, "full"):
                    with self.assertRaisesRegex(ValueError, "not a number"):
                        smf_solver.solve(sp.csc_matrix(matrix), [3.0, 3.0], triangle=used)

    def test_integer_and_64_bit_index_input(self):
        a = sp.csc_matrix(np.array([[4, 1], [1, 3]]))
        a.indices, a.indptr = a.indices.astype(np.int64), a.indptr.astype(np.int64)
        x = smf_solver.solve(a, [5, 4])
        np.testing.assert_allclose(x, [1.0, 1.0])
        self.assertEqual(x.dtype, np.float64)

    def test_one_triangle(self):
        a = kkt()
        b = np.ones(a.shape[0])
        x = smf_solver.solve(a, b)
        np.testing.assert_array_equal(smf_solver.solve(sp.tril(a), b, triangle="lower"), x)
        np.testing.assert_array_equal(smf_solver.solve(sp.triu(a), b, triangle="upper"), x)
        np.testing.assert_array_equal(smf_solver.solve(a, b, triangle="lower"), x)  # the other one is not read
        with self.assertRaises(ValueError):
            smf_solver.solve(a, b, triangle="left")

    def test_unsymmetric_is_refused(self):
        for a in ([[2.0, 1.0], [0.0, 2.0]], [[2.0, 1.0], [1.5, 2.0]]):
            with self.assertRaisesRegex(ValueError, "symmetric"):
                smf_solver.solve(sp.csc_matrix(a), [1.0, 1.0])
        # a difference that only the other, large row could hide
        with self.assertRaisesRegex(ValueError, "symmetric"):
            smf_solver.solve(sp.csc_matrix([[1e20, 1.0], [2.0, 1.0]]), [1.0, 1.0])

    def test_rounding_differences_are_accepted(self):
        a = poisson(5).tolil()
        a[1, 0] *= 1 + 1e-15
        b = np.ones(25)
        self.check(a.tocsc(), smf_solver.solve(a, b), b)

    def test_right_hand_sides(self):
        a = poisson(8)
        for order in "CF":
            b = np.array(np.random.default_rng(1).standard_normal((64, 3)), order=order)
            keep = b.copy()
            x = smf_solver.solve(a, b)
            self.assertEqual(x.shape, (64, 3))
            np.testing.assert_array_equal(b, keep)
            self.check(a, x, b)
        b = np.ones(64)
        smf_solver.solve(a, b)
        np.testing.assert_array_equal(b, np.ones(64))
        self.assertEqual(smf_solver.solve(a, np.ones((64, 1))).shape, (64, 1))
        self.assertEqual(smf_solver.solve(a, np.ones((64, 0))).shape, (64, 0))

    def test_empty(self):
        a = sp.csc_matrix((0, 0))
        self.assertEqual(smf_solver.solve(a, np.zeros(0)).shape, (0,))
        self.assertEqual(smf_solver.factorize(a).inertia, (0, 0, 0))

    def test_bad_input(self):
        a = poisson(3)
        b = np.ones(9)
        bad = [(ValueError, sp.csc_matrix((2, 3)), np.ones(2)), (ValueError, a, np.ones(8)),
               (ValueError, a, np.ones((1, 9))), (ValueError, a, np.ones((9, 1, 1))), (TypeError, a * 1j, b),
               (TypeError, a, b * 1j), (ValueError, a, np.full(9, np.nan)), (TypeError, a, sp.csc_matrix(np.ones((9, 1)))),
               (ValueError, np.ones(3), np.ones(3))]
        for value in (np.nan, np.inf):
            c = a.copy()
            c.data[0] = value
            bad.append((ValueError, c, b))
        for error, matrix, rhs in bad:
            with self.subTest(error=error.__name__, shape=matrix.shape), self.assertRaises(error):
                smf_solver.solve(matrix, rhs)
        with self.assertRaises(ValueError):
            smf_solver.solve(a, b, num_threads=-1)

    def test_singular(self):
        for a in (np.zeros((2, 2)), [[1.0, 1.0], [1.0, 1.0]], [[1.0, 0.0], [0.0, 0.0]]):
            for posdef in (False, True):
                with self.subTest(a=a, posdef=posdef), self.assertRaises(np.linalg.LinAlgError):
                    smf_solver.solve(sp.csc_matrix(a), [1.0, 1.0], posdef=posdef)
        with self.assertRaisesRegex(np.linalg.LinAlgError, "positive definite"):
            smf_solver.solve(sp.csc_matrix([[1.0, 2.0], [2.0, 1.0]]), [1.0, 1.0], posdef=True)

    def test_threads(self):
        a = poisson(120)
        b = np.ones(a.shape[0])
        for threads in (0, 1, 4):
            for posdef in (False, True):
                self.check(a, smf_solver.solve(a, b, posdef=posdef, num_threads=threads), b)

    # ---- factorize

    def test_factor_solves_many_times(self):
        a = kkt()
        f = smf_solver.factorize(a)
        self.assertEqual(f.shape, a.shape)
        self.assertEqual(f.inertia, (60, 25, 0))
        for k in range(3):
            b = np.cos(k + np.arange(85.0))
            self.check(a, f.solve(b), b)
        self.assertEqual(smf_solver.factorize(poisson(4), posdef=True).inertia, (16, 0, 0))

    def test_factor_keeps_its_own_values(self):
        a = poisson(6)
        f = smf_solver.factorize(a)
        b = np.ones(36)
        x = f.solve(b)
        a.data[:] = 0.0
        gc.collect()
        np.testing.assert_array_equal(f.solve(b), x)

    def test_refactor(self):
        b = np.ones(85)
        f = smf_solver.factorize(kkt())
        h = f
        for scale in (2.0, 0.5):
            a = kkt() * scale
            self.assertIsNone(f.refactor(a))
            self.assertIs(h, f)
            self.check(a, f.solve(b), b)
        f.refactor(a.tocoo())  # another format of the same pattern
        self.check(a, f.solve(b), b)

    def test_refactor_pattern(self):
        a = poisson(4)
        b = np.ones(16)
        f = smf_solver.factorize(a)
        x = f.solve(b)
        # entries that became zero and that scipy dropped are fine
        c = a.tolil()
        c[1, 0] = c[0, 1] = 0.0
        c = c.tocsc()
        c.eliminate_zeros()
        self.assertLess(c.nnz, a.nnz)
        f.refactor(c)
        self.check(c, f.solve(b), b)
        # new entries are not, and leave the factor as it was
        f.refactor(a)
        d = a.tolil()
        d[15, 0] = d[0, 15] = 1.0
        with self.assertRaisesRegex(ValueError, "pattern"):
            f.refactor(d)
        with self.assertRaises(ValueError):
            f.refactor(poisson(3))
        np.testing.assert_array_equal(f.solve(b), x)

    def test_failed_refactor_leaves_no_old_factor(self):
        a = sp.csc_matrix([[2.0, 1.0], [1.0, 2.0]])
        f = smf_solver.factorize(a)
        with self.assertRaises(np.linalg.LinAlgError):
            f.refactor(sp.csc_matrix([[1.0, 1.0], [1.0, 1.0]]))
        with self.assertRaisesRegex(RuntimeError, "refactor"):
            f.solve([1.0, 1.0])
        with self.assertRaisesRegex(RuntimeError, "refactor"):
            f.inertia
        f.refactor(a)
        np.testing.assert_allclose(f.solve([3.0, 3.0]), [1.0, 1.0])

    def test_solve_while_another_thread_refactors(self):
        a = poisson(25)
        b = np.ones(625)
        f = smf_solver.factorize(a)
        answers = [smf_solver.solve(a, b), smf_solver.solve(2 * a, b)]
        errors = []

        def refactor():
            for k in range(20):
                f.refactor(a * (1 + k % 2))

        def solve():
            for _ in range(60):
                x = f.solve(b)
                if min(np.abs(x - y).max() for y in answers) > 1e-9:
                    errors.append("wrong solution")

        def run(target):
            try:
                target()
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

        workers = [threading.Thread(target=run, args=(t,)) for t in (refactor, solve, solve, refactor)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        self.assertEqual(errors, [])

    def test_no_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            smf_solver.factorize(kkt()).refactor(kkt())


class WithoutTheParts(unittest.TestCase):
    def test_import_of_the_package_does_not_import_scipy(self):
        import subprocess
        code = "import sys, smf_solver; assert 'numpy' not in sys.modules and 'scipy' not in sys.modules"
        root = str(pathlib.Path(smf_solver.__file__).resolve().parents[1])
        subprocess.run([sys.executable, "-c", code], check=True, cwd=root)

    def test_without_scipy_the_error_names_the_extra(self):
        with mock.patch.dict(sys.modules, {"scipy": None, "scipy.sparse": None}):
            sys.modules.pop("smf_solver.linalg", None)
            with self.assertRaisesRegex(ImportError, r"smf-solver\[scipy\]"):
                smf_solver.solve

    def test_unknown_attribute(self):
        with self.assertRaises(AttributeError):
            smf_solver.no_such_name

    @unittest.skipIf(MISSING, MISSING)
    def test_old_library(self):
        class Old:
            def __getattr__(self, name):
                if name == "smf_analyse_threads":
                    raise AttributeError(name)
                return mock.MagicMock()

        with mock.patch.object(linalg, "_LIB", None), mock.patch.object(linalg, "_load_c_lib", return_value=Old()):
            with self.assertRaisesRegex(OSError, "too old"):
                linalg._library()


if __name__ == "__main__":
    unittest.main()
