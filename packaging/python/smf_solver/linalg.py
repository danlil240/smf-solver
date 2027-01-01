"""Direct solution of sparse symmetric linear systems A x = b, for NumPy and SciPy.

    import smf_solver

    x = smf_solver.solve(A, b)                 # one system; b may have several columns

    f = smf_solver.factorize(A)                # or keep the factorization
    x1, x2 = f.solve(b1), f.solve(b2)
    f.refactor(A2)                             # new values, the same pattern: skips the analysis
    x3 = f.solve(b3)

A is a real symmetric matrix, positive definite or indefinite: any scipy.sparse format or a 2-D array. Each solution is
checked against A and refined when it is not accurate. Needs NumPy and SciPy (pip install "smf-solver[scipy]").
"""

from __future__ import annotations

import ctypes
import threading
import weakref
from typing import Any, Optional

try:
    import numpy as np
    import scipy.sparse as sp
except ModuleNotFoundError as e:
    if (e.name or "").partition(".")[0] not in ("numpy", "scipy"):
        raise
    raise ModuleNotFoundError(
        "smf_solver.solve and smf_solver.factorize need NumPy and SciPy; install them with "
        "pip install \"smf-solver[scipy]\" or pip install numpy scipy", name=e.name) from e

from . import _load_c_lib, c_library_path

__all__ = ["solve", "factorize", "Factor"]

_INT_MAX = 2**31 - 1
_SYMMETRY_TOLERANCE = 1e-10  # of the smaller of the largest entries of the two rows
_POSDEF, _INDEF = 0, 1
_SOLVE_FULL = 0
_ERR_INVALID_ARG, _ERR_SINGULAR = 1, 2


class _Csc(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int), ("col_ptr", ctypes.c_void_p), ("row_idx", ctypes.c_void_p),
                ("values", ctypes.c_void_p)]


class _Inertia(ctypes.Structure):
    _fields_ = [("pos", ctypes.c_int), ("neg", ctypes.c_int), ("zero", ctypes.c_int)]


_LIB: Optional[ctypes.CDLL] = None


def _library() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = _load_c_lib()
    i, vp, handle = ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    signatures = {
        "smf_analyse_threads": (i, [ctypes.POINTER(_Csc), i, i, handle]),
        "smf_factor": (i, [vp, vp, i, handle]),
        "smf_solve": (i, [vp, vp, i, vp, i]),
        "smf_inertia": (i, [vp, ctypes.POINTER(_Inertia)]),
        "smf_free_analysis": (None, [handle]),
        "smf_free_factor": (None, [handle]),
    }
    for name, (restype, argtypes) in signatures.items():
        try:
            f = getattr(lib, name)
        except AttributeError as e:
            raise OSError(f"{c_library_path()} is too old for smf_solver.solve: it has no {name}. Use the library of "
                          "this version of smf (SMF_LIB_DIR and SMF_C_LIB say where it is looked for)") from e
        f.restype, f.argtypes = restype, argtypes
    _LIB = lib
    return lib


class _Handle:
    """Owns a handle of the C library and frees it with the last reference, so that a solve in one thread can finish
    while another thread replaces the factor."""

    def __init__(self, pointer: ctypes.c_void_p, free: Any):
        self.pointer = pointer
        weakref.finalize(self, free, ctypes.byref(pointer)).atexit = False


def _check(code: int, posdef: bool = False) -> None:
    if code == 0:
        return
    if code == _ERR_SINGULAR:
        raise np.linalg.LinAlgError("the matrix is not positive definite" if posdef else "the matrix is singular")
    if code == _ERR_INVALID_ARG:
        raise ValueError("smf refused the input")
    raise RuntimeError(f"smf failed (error {code}), most likely because there was not enough memory")


def _real(a: Any, name: str) -> None:
    if a.dtype.kind not in "biuf":
        raise TypeError(f"{name} must hold real numbers, not {a.dtype}")


def _lower_triangle(A: Any, triangle: str) -> sp.csc_matrix:
    """The lower triangle of A as CSC in float64, sorted and without duplicates; never A's own arrays."""
    if triangle not in ("full", "lower", "upper"):
        raise ValueError(f'triangle must be "full", "lower" or "upper", not {triangle!r}')
    if not sp.issparse(A):
        A = np.asarray(A)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be a square matrix, not of shape {A.shape}")
    _real(A, "A")
    if max(A.shape[0], A.nnz if sp.issparse(A) else np.count_nonzero(A)) > _INT_MAX:
        raise ValueError("A is too large: smf counts rows and entries in 32 bits")
    # float64 before the conversion, which sums duplicates in the type of A
    A = sp.csc_matrix(A.astype(np.float64), copy=True)
    A.sum_duplicates()
    L = A if triangle == "full" else sp.csc_matrix(sp.tril(A) if triangle == "lower" else sp.triu(A).T)
    if not np.isfinite(L.data).all():
        raise ValueError("A has entries that are infinite or not a number")
    if triangle == "full":
        D = (A - A.T).tocoo()
        if D.nnz:
            size = np.zeros(A.shape[0])
            np.maximum.at(size, A.indices, np.abs(A.data))
            if (np.abs(D.data) > _SYMMETRY_TOLERANCE * np.minimum(size[D.row], size[D.col])).any():
                raise ValueError('A is not symmetric. For a matrix that holds one triangle only, pass triangle="lower" '
                                 'or triangle="upper"')
        L = sp.csc_matrix(sp.tril(A))
    L.sort_indices()
    return L


def _positions(L: sp.csc_matrix) -> np.ndarray:
    """One increasing number per entry of a sorted CSC matrix."""
    n = L.shape[0]
    return np.repeat(np.arange(n, dtype=np.int64), np.diff(L.indptr)) * n + L.indices


class Factor:
    """The factorization of a symmetric matrix, made by factorize().

    Threads may call solve() of one Factor at the same time. A solve that starts during a refactor() waits for it; one
    that runs already finishes with the old matrix.
    """

    def __init__(self, A: Any, *, posdef: bool = False, triangle: str = "full", num_threads: int = 0):
        if num_threads < 0:
            raise ValueError("num_threads must be 0 (automatic) or more")
        self._posdef, self._triangle = bool(posdef), triangle
        self._lock = threading.Lock()
        self._factor: Optional[tuple[_Handle, tuple[int, int, int]]] = None
        L = _lower_triangle(A, triangle)
        self.shape = (int(L.shape[0]), int(L.shape[0]))
        self._indptr, self._indices = L.indptr.astype(np.int32), L.indices.astype(np.int32)
        if not L.shape[0]:
            return
        lib = _library()
        csc = _Csc(L.shape[0], self._indptr.ctypes.data, self._indices.ctypes.data, L.data.ctypes.data)
        pointer = ctypes.c_void_p()
        _check(lib.smf_analyse_threads(ctypes.byref(csc), _POSDEF if self._posdef else _INDEF, int(num_threads),
                                       ctypes.byref(pointer)))
        self._analysis = _Handle(pointer, lib.smf_free_analysis)
        self._factorize(L.data)

    def _factorize(self, values: np.ndarray) -> None:
        lib = _library()
        self._factor = None  # frees the old factor before the new one is made
        pointer = ctypes.c_void_p()
        _check(lib.smf_factor(self._analysis.pointer, values.ctypes.data, _POSDEF if self._posdef else _INDEF,
                              ctypes.byref(pointer)), self._posdef)
        factor = _Handle(pointer, lib.smf_free_factor)
        inertia = _Inertia()
        _check(lib.smf_inertia(pointer, ctypes.byref(inertia)))
        if inertia.zero:
            raise np.linalg.LinAlgError("the matrix is singular")
        self._factor = factor, (inertia.pos, inertia.neg, inertia.zero)

    def _current(self) -> tuple[_Handle, tuple[int, int, int]]:
        with self._lock:
            factor = self._factor
        if factor is None:
            raise RuntimeError("no factorization: the last refactor() failed")
        return factor

    def refactor(self, A: Any) -> None:
        """Factor a matrix with new values and the pattern of the first one, without a new analysis.

        Entries of the pattern that A does not have are zero; an entry outside the pattern is a ValueError and leaves
        the factorization as it was. When the factorization itself fails, there is none until the next refactor() that
        works.
        """
        L = _lower_triangle(A, self._triangle)
        if L.shape != self.shape:
            raise ValueError(f"A has the shape {L.shape}, the factorized matrix {self.shape}")
        if not self.shape[0]:
            return
        values = L.data
        if not (np.array_equal(L.indptr, self._indptr) and np.array_equal(L.indices, self._indices)):
            pattern = _positions(sp.csc_matrix((np.empty(self._indices.size), self._indices, self._indptr), self.shape))
            entries = _positions(L)
            where = np.searchsorted(pattern, entries)
            if entries.size and (where[-1] == pattern.size or (pattern[where] != entries).any()):
                raise ValueError("A has entries outside the pattern of the factorized matrix; call factorize() for it")
            values = np.zeros(pattern.size)
            values[where] = L.data
        with self._lock:
            self._factorize(values)

    def solve(self, b: Any) -> np.ndarray:
        """The solution x of A x = b as a new array of b's shape: (n,), or (n, k) for k right-hand sides."""
        if sp.issparse(b):
            raise TypeError("b must be a dense array; use b.toarray()")
        b = np.asarray(b)
        _real(b, "b")
        n = self.shape[0]
        if b.ndim not in (1, 2) or b.shape[0] != n:
            raise ValueError(f"b must have the shape ({n},) or ({n}, k), not {b.shape}")
        x = np.array(b, dtype=np.float64, order="F")
        if not np.isfinite(x).all():
            raise ValueError("b has entries that are infinite or not a number")
        if not x.size:
            return x
        nrhs = 1 if x.ndim == 1 else x.shape[1]
        if nrhs > _INT_MAX:
            raise ValueError("b has too many columns")
        factor, _ = self._current()
        _check(_library().smf_solve(self._analysis.pointer, factor.pointer, nrhs, x.ctypes.data, _SOLVE_FULL))
        return x

    @property
    def inertia(self) -> tuple[int, int, int]:
        """The numbers of positive, negative and zero eigenvalues."""
        return self._current()[1] if self.shape[0] else (0, 0, 0)

    def __repr__(self) -> str:
        kind = "positive definite" if self._posdef else "indefinite"
        return f"<smf_solver.Factor: {self.shape[0]} x {self.shape[1]}, {kind}>"


def factorize(A: Any, *, posdef: bool = False, triangle: str = "full", num_threads: int = 0) -> Factor:
    """Factorize a sparse symmetric matrix; the result solves systems with it.

    Args:
        A: real symmetric matrix: any scipy.sparse format or a 2-D array.
        posdef: True when A is positive definite: a Cholesky factorization, usually a little faster. Any other matrix then
            raises numpy.linalg.LinAlgError.
        triangle: "full": A holds both triangles, and a ValueError says when they differ by more than rounding.
            "lower" or "upper": only that triangle is read, without a check.
        num_threads: most threads to use; 0 is automatic (SMF_NUM_THREADS, OMP_NUM_THREADS, or the performance cores).

    Raises numpy.linalg.LinAlgError for a singular matrix. A matrix that is singular only up to rounding may pass.
    """
    return Factor(A, posdef=posdef, triangle=triangle, num_threads=num_threads)


def solve(A: Any, b: Any, *, posdef: bool = False, triangle: str = "full", num_threads: int = 0) -> np.ndarray:
    """Solve A x = b for a sparse symmetric matrix A. b has the shape (n,) or (n, k).

    The keyword arguments are those of factorize(), which is faster for several systems with one matrix or one pattern.
    """
    return factorize(A, posdef=posdef, triangle=triangle, num_threads=num_threads).solve(b)
