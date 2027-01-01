"""smf next to other packages that bring LLVM's or Intel's OpenMP runtime, which ends the program if two copies start.

Needs cyipopt from conda-forge (with its NumPy and MUMPS), or PyTorch and CasADi on Windows; skipped otherwise, or an
error with SMF_REQUIRE_SHARED_OPENMP=conda or =torch (as in the wheel builds).
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess
import sys
import unittest

REQUIRED = os.environ.get("SMF_REQUIRE_SHARED_OPENMP")
CONDA = (pathlib.Path(sys.prefix) / "conda-meta").is_dir()


def _installed(*names: str) -> bool:
    return all(importlib.util.find_spec(n) for n in names)


# Large enough that smf starts its threads. The solution is x = 1.
SMF_IN_CYIPOPT = """
import cyipopt, numpy as np, smf_solver
n = 20000
k = np.arange(n - 1)
class Chain:
    def objective(self, x): return float(((x - 1) ** 2).sum())
    def gradient(self, x): return 2 * (x - 1)
    def constraints(self, x): return x[1:] + 0.1 * x[:-1] ** 2
    def jacobianstructure(self): return np.r_[k, k], np.r_[k, k + 1]
    def jacobian(self, x): return np.r_[0.2 * x[:-1], np.ones(n - 1)]
p = cyipopt.Problem(n=n, m=n - 1, problem_obj=Chain(), lb=[-5] * n, ub=[5] * n, cl=[1.1] * (n - 1), cu=[1.1] * (n - 1))
for key, value in smf_solver.ipopt_options(native=False).items(): p.add_option(key, value)
p.add_option("print_level", 0)
x, info = p.solve(np.full(n, 0.5))
assert info["status"] == 0, info["status_msg"]
"""
SMF_IN_CASADI = """
import casadi as ca, smf_solver
x = ca.SX.sym("x", 20000)
opts = smf_solver.casadi_options(native=False, extra_ipopt={"print_level": 0})
solver = ca.nlpsol("s", "ipopt", {"x": x, "f": ca.sumsqr(x - 1), "g": x[1:] + 0.1 * x[:-1] ** 2}, opts)
solver(x0=0.5, lbx=-5, ubx=5, lbg=1.1, ubg=1.1)
assert solver.stats()["success"], solver.stats()["return_status"]
"""
NUMPY = "import numpy as np; a = np.random.rand(1500, 1500); a @ a\n"
LOAD_SMF = "import ctypes, smf_solver; smf_solver.ipopt_options(native=False); ctypes.CDLL(smf_solver.ma97_plugin_path())\n"
TORCH = "import torch; a = torch.rand(1500, 1500); a @ a\n"


class SharedOpenMPTest(unittest.TestCase):
    def run_code(self, code: str) -> None:
        env = {k: v for k, v in os.environ.items() if k != "KMP_DUPLICATE_LIB_OK"}
        # Not in packaging/python, where smf_solver is the source folder without the libraries.
        r = subprocess.run([sys.executable, "-c", code], env=env, cwd=pathlib.Path(__file__).resolve().parent,
                           capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])

    @unittest.skipUnless(REQUIRED == "conda" or CONDA and _installed("cyipopt", "numpy"),
                         "needs a conda environment with cyipopt")
    def test_conda(self) -> None:
        for first, code in {"ipopt": SMF_IN_CYIPOPT + NUMPY, "numpy": NUMPY + SMF_IN_CYIPOPT,
                            "smf": LOAD_SMF + NUMPY + SMF_IN_CYIPOPT}.items():
            with self.subTest(loaded_first=first):
                self.run_code(code)

    @unittest.skipUnless(REQUIRED == "torch" or sys.platform == "win32" and _installed("torch", "casadi"),
                         "needs PyTorch and CasADi on Windows")
    def test_torch(self) -> None:
        # PyTorch has to load its own runtime first: its libraries use functions that LLVM's runtime does not have.
        for imported_first, code in {"torch": "", "smf_solver": "import smf_solver\n"}.items():
            with self.subTest(imported_first=imported_first):
                self.run_code(code + TORCH + SMF_IN_CASADI + TORCH)


if __name__ == "__main__":
    unittest.main()
