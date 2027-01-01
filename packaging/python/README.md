# `smf-solver`

A free sparse linear solver that makes IPOPT faster. It replaces the linear solver inside the IPOPT you already have in CasADi or cyipopt, with two options and no HSL licence. The [project page](https://github.com/danlil240/smf-solver) has benchmarks and an [example](https://github.com/danlil240/smf-solver/blob/main/examples/drone.py) that times it against the default solver on your machine.

These are prebuilt wheels of [smf](https://github.com/danlil240/smf-solver), a C++20 sparse symmetric multifrontal direct solver (Cholesky and LDLᵀ with exact inertia). Each wheel contains `libsmf_ma97`, which stock IPOPT builds load through their `hsllib` option (PyPI `casadi`, conda-forge `cyipopt`), and `libsmf_c`, the C library behind the native `linear_solver="smf"`. The licence is MIT, and Apache-2.0 for the bundled METIS. The other libraries in the wheels (OpenBLAS, SuiteSparse AMD, compiler runtimes) keep their own licences: see `THIRD_PARTY_NOTICES.txt` in the wheel's `.dist-info/licenses/`.

## Installation

```bash
pip install smf-solver
```

There are wheels for these systems, and pip picks the one that fits:

| System | Wheel | BLAS |
|---|---|---|
| Linux x86-64 and ARM, glibc 2.27 or later | `manylinux_2_27`, `manylinux_2_28` | OpenBLAS |
| Linux x86-64 and ARM, glibc 2.17 to 2.26 | `manylinux2014` | OpenBLAS |
| macOS 14 or later, Apple silicon | `macosx_14_0_arm64` | Accelerate |
| macOS 11 to 13, Apple silicon | `macosx_11_0_arm64` | OpenBLAS |
| macOS 11 or later, Intel | `macosx_11_0_x86_64` | OpenBLAS |
| Windows x86-64 | `win_amd64` | OpenBLAS |

The wheels for x86-64 use AVX2 and FMA where the processor has them (Intel since Haswell, 2013; AMD since Excavator, 2015) and also run without AVX. Only `manylinux2014_x86_64` needs both.

## Usage with `CasADi`

With stock PyPI `casadi` wheels (uses `libsmf_ma97` via IPOPT's `hsllib` loader — no HSL license required):

```python
import casadi as ca
import smf_solver

opts = smf_solver.casadi_options(native=False)
solver = ca.nlpsol("solver", "ipopt", nlp, opts)
```

With an IPOPT build that includes native `linear_solver="smf"`:

```python
opts = smf_solver.casadi_options(native=True, num_threads=0)
solver = ca.nlpsol("solver", "ipopt", nlp, opts)
```

## Usage with `cyipopt`

PyPI only has a source distribution of `cyipopt`, so the usual binary install is conda-forge, with `smf-solver` added by pip in the same environment:

```bash
conda install -c conda-forge cyipopt
pip install smf-solver
```

```python
import cyipopt
import smf_solver

nlp = cyipopt.Problem(...)

# Stock conda-forge cyipopt / IPOPT:
for k, v in smf_solver.ipopt_options(native=False).items():
    nlp.add_option(k, v)

# IPOPT built with native linear_solver="smf":
for k, v in smf_solver.ipopt_options(native=True, num_threads=0).items():
    nlp.add_option(k, v)
```

Set `SMF_NUM_THREADS` (or `OMP_NUM_THREADS`) to control thread count, and `SMF_PLUGIN_STATS=1` to confirm `smf` is serving factorizations.

## Solving `A x = b` directly

`smf_solver.solve` solves a sparse symmetric system, positive definite or indefinite, from any `scipy.sparse` matrix:

```bash
pip install "smf-solver[scipy]"
```

```python
import numpy as np
import scipy.sparse as sp
import smf_solver

n = 1000
A = sp.diags([-np.ones(n - 1), 2.1 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocsc()
b = np.ones(n)

x = smf_solver.solve(A, b)       # b may have several columns

f = smf_solver.factorize(A)      # keep the factorization for more right-hand sides
x1, x2 = f.solve(b), f.solve(2 * b)
f.refactor(3 * A)                # new values, the same pattern: skips the analysis
x3 = f.solve(b)
print(f.inertia)                 # numbers of positive, negative and zero eigenvalues
```

- `posdef=True` uses Cholesky, for a positive definite matrix. Any other matrix is then an error.
- `A` holds both triangles, and a matrix that is not symmetric is an error. If yours holds one triangle, pass `triangle="lower"` or `triangle="upper"`.
- `num_threads=0`, the default, takes `SMF_NUM_THREADS`, `OMP_NUM_THREADS` or the performance cores.
- A singular matrix raises `numpy.linalg.LinAlgError`. One that is singular only up to rounding may pass, with a very large solution.
- Each solution is checked against `A` and refined when it is not accurate.

Complex and unsymmetric matrices are not supported.

## Together with PyTorch and other packages that use OpenMP

On Windows and macOS, versions up to 0.3.8 could end Python with `OMP: Error #15` in a conda environment, and on Windows also next to PyTorch, because the wheel loaded a second copy of the OpenMP runtime. Newer wheels share the copy that is already loaded. On Windows, import PyTorch before the first solve with smf: PyTorch cannot use the runtime in this wheel.

## Batches of similar problems (`smf_solver.batch`)

`smf_batch` solves many nonlinear programs of one structure at once, one per SIMD lane: a robot's planner for many
start states or obstacle layouts, or replans from the last solution. The functions are written in CasADi as sums of
small blocks; `batch.compile` turns them into C++ for several problems at once and builds them with the system's C++
compiler (GCC or Clang, or Visual Studio found with `vswhere`), and keeps the library in a cache for the next run.

```python
import casadi as ca
import numpy as np
from smf_solver import batch

N = 40                                            # angles 0..N, rates 0..N-1
z, p = ca.SX.sym("z", 3), ca.SX.sym("p", 1)       # [angle, rate, next angle], [time step]
step = batch.Block("step", z, p, objective=p[0] * z[1] ** 2, rows=z[0] + p[0] * z[1] - z[2])
blocks = batch.compile([step])

s = batch.Structure(num_vars=2 * N + 1, num_rows=N, num_params=1)
k = np.arange(N)
s.add(blocks.step, vars=np.stack([k, N + 1 + k, k + 1], axis=1), rows=k, params=np.zeros(N, int))

lower, upper = np.full(2 * N + 1, -np.inf), np.full(2 * N + 1, np.inf)
lower[0] = upper[0] = 0.0                         # fixed first and last angle
lower[N] = upper[N] = 1.0
solver = batch.Solver(s, lower, upper, row_lower=np.zeros(N), row_upper=np.zeros(N), threads=8)

goals = np.linspace(0.5, 2.0, 64)                 # 64 problems: one row of bounds per problem
x_lower, x_upper = np.tile(lower, (64, 1)), np.tile(upper, (64, 1))
x_lower[:, N] = x_upper[:, N] = goals
r = solver.solve(start=np.zeros(2 * N + 1), params=[1.0 / N], x_lower=x_lower, x_upper=x_upper)
print(r.status_names[:3], r.objective[:3])        # one entry (or row, as in r.x) per problem

x_lower[:, N] = x_upper[:, N] = goals + 0.01      # the goals moved a little: start from r
r2 = solver.solve(params=[1.0 / N], x_lower=x_lower, x_upper=x_upper, warm=r)
```

In a loop that replans, pass `attempts=1` to `Solver`: a replan that fails from the last solution seldom succeeds
from the cold second start, which takes about as long again, and the robot can keep its last plan.

Arrays have one row for all problems or one per problem. `Solver` analyses the structure once; its bounds tell which
variables are fixed, which rows are equalities and which bounds are finite, and every problem must have bounds of the
same kinds. `batch.write_sources` writes the C++ for a build of your own, and `batch.load` loads that library.

On x86-64 the library holds the solver for SSE2, AVX2 and AVX-512 and uses the widest the processor runs:
`batch.instruction_set()` and `batch.native_lanes()` say which, and the environment variable `SMF_BATCH_ISA` (`sse2`,
`avx2` or `avx512`, set before the first use) lowers the choice.

The wheels on PyPI contain `smf_batch` since 0.3.0. It needs NumPy, and CasADi for `batch.compile`; the extra `batch`
brings both: `pip install "smf-solver[batch]>=0.3.1"` (with 0.3.0, `pip install "smf-solver==0.3.0" numpy casadi`).
To use a build of your own, install the package from this tree:

```bash
pip install "./packaging/python[batch]"
```

or point `SMF_LIB_DIR` at a build of smf configured with `-DSMF_BUILD_BATCH=ON` (`libsmf_batch_c`).

## Building from source

```bash
pip install ./packaging/python
```

For Linux x86_64 wheels that run on other machines, pass `-DSMF_MARCH=none`. The library then also holds kernels for AVX2 and uses them where the processor has it:

```bash
CMAKE_ARGS="-DSMF_MARCH=none" pip wheel ./packaging/python -w dist/
```
