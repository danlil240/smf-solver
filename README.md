# smf

[![PyPI](https://img.shields.io/pypi/v/smf-solver)](https://pypi.org/project/smf-solver/)
[![CI](https://github.com/danlil240/smf-solver/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/danlil240/smf-solver/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

<p align="center">
<a href="docs/images/smf-poster.jpg"><img width="100%" alt="Poster: a green contour map with the letters smf as a blue lake at the bottom of the valley. An orange route runs from Initial Guess in the mountains on the left down into the lake, between places named Inertia Pass, Fill-in Hill and Pivot Peak. The slogan reads: All paths lead down to smf." src="docs/images/smf-poster.jpg"></a>
<br>
<sub>The orange route is a real IPOPT run on this terrain, with smf as its linear solver.</sub>
</p>

smf is a free, fast solver for sparse symmetric linear systems. Its main use today is to make IPOPT faster, and it also works [on its own](#not-only-for-ipopt) from Python, C++ and C.

IPOPT spends much of its time solving linear systems, and smf takes over that part from the solver that ships with it (usually MUMPS). It works with the IPOPT you already have in CasADi, cyipopt and JuMP, with no HSL licence.

```bash
pip install smf-solver
```

<a href="docs/performance/2027-01-01-ipopt-all-solvers.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ipopt-solvers-dark.svg">
  <img alt="Average time of a whole IPOPT run with six other solvers, relative to smf with the same number of threads, on 45 AMPL-NLP problems. 1 thread: MA97 1.5 times, PARDISO 2.2, MA57 2.2, MUMPS 2.6, MA27 2.6, SSIDS 4.1. 8 threads: MA97 1.7, PARDISO 1.9, MUMPS 3.2, SSIDS 5.3" src="docs/images/ipopt-solvers-light.svg">
</picture>
</a>

How much you gain depends on your problem: the more of IPOPT's time goes into the linear solver, the larger the gain. [How it compares](#how-it-compares) also shows where smf is not the fastest.

## Quick start

A complete example with CasADi:

```python
import casadi as ca
import smf_solver

x = ca.SX.sym("x", 2)
nlp = {"x": x, "f": (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2, "g": x[0]**2 + x[1]**2}

solver = ca.nlpsol("solver", "ipopt", nlp, smf_solver.casadi_options(native=False))
result = solver(x0=[0, 0], ubg=1)
print(result["x"])
```

In your own program only the options change, not the model. Keep `native=False` with the IPOPT you get from pip or conda. `native=True` is for an IPOPT [built with smf's own interface](docs/ipopt.md).

[`examples/drone.py`](examples/drone.py) solves a drone trajectory with both solvers so you can compare them on your machine. On a cloud virtual machine with one thread it printed:

```
9006 variables, 26020 constraints
MUMPS   13.52 s  83 iterations  objective 25.552628  Solve_Succeeded
smf      8.97 s  83 iterations  objective 25.552628  Solve_Succeeded
smf took 0.66 of the time
```

**Threads:** smf uses the processor's performance cores unless `SMF_NUM_THREADS` or `OMP_NUM_THREADS` is set. If several threads are slower than one, try `OPENBLAS_NUM_THREADS=1`. The Linux wheels do not need it, and [docs/ipopt.md](docs/ipopt.md) explains why other builds may.

## Installing

- **CasADi:** as above. Wheels cover Linux (x86-64 and ARM, glibc 2.17 or later), macOS 11 or later (Apple silicon and Intel), and Windows, for Python 3.9 and later.
- **cyipopt:** install cyipopt from conda-forge and `smf-solver` with pip in the same environment, then pass each item of `smf_solver.ipopt_options(native=False)` to `add_option`. See [`packaging/python/`](packaging/python/).
- **Julia (`JuMP` / `Ipopt.jl`, Julia ≥ 1.11, 18 platforms; the package can be older than the one on PyPI):**

  ```julia
  import Pkg
  Pkg.add(["JuMP", "Ipopt", "smf_jll"])

  using JuMP, Ipopt
  import smf_jll
  model = Model(Ipopt.Optimizer)
  set_attribute(model, "linear_solver", "ma97")
  set_attribute(model, "hsllib", smf_jll.libsmf_ma97_path)
  ```
- **Any other program that uses IPOPT** (C++, MATLAB, AMPL): set `linear_solver` to `ma97` and `hsllib` to the path that `python -c "import smf_solver; print(smf_solver.ma97_plugin_path())"` prints. On Windows, also add the folder `smf_solver.libs`, next to the `smf_solver` package, to `PATH`.
- **From source:** see [docs/building.md](docs/building.md).

An IPOPT that was built with the complete HSL library cannot load smf this way. [docs/ipopt.md](docs/ipopt.md) explains why and what to do instead. To check that smf is in use, set the environment variable `SMF_PLUGIN_STATS=1`; smf then prints its call counts to stderr.

## Not only for IPOPT

smf solves any sparse linear system with a real symmetric matrix, positive definite or indefinite. IPOPT is where most people meet it, because there it replaces the built-in solver with two options. The same library also fits finite elements, least squares, and your own interior-point or Newton method. Of the 699 matrices in [the comparison below](#the-linear-solver-alone), 379 come from the public SuiteSparse collection, which covers many fields. On the 148 positive definite ones of the 699, CHOLMOD takes 1.2 times as long as smf at 1 thread and 1.7 times at 8.

In Python, with SciPy matrices (from version 0.3.9):

```python
import smf_solver                 # pip install "smf-solver[scipy]"

x = smf_solver.solve(A, b)        # A: symmetric scipy.sparse matrix

f = smf_solver.factorize(A)       # or keep the factorization
x1 = f.solve(b1)
f.refactor(A2)                    # new values, the same pattern
x2 = f.solve(b2)
```

The [package page](packaging/python/README.md#solving-a-x--b-directly) has the options. The C++ API follows the MA97 split into analyse, factor and solve. The analysis is reused for every refactor with the same pattern.

```cpp
#include "smf/solver.hpp"

smf::Solver solver;
smf::Control ctrl;
smf::Info info;

auto ak = solver.analyse(A, ctrl, info);         // A is lower-triangular CSC
smf::FactorKeep fkeep;
solver.factor(*ak, ctrl, info, fkeep);
solver.solve(fkeep, ctrl, info, b.data(), n);    // b is overwritten with x
```

The C interface is `smf/smf_c.h` in `libsmf_c`. CMake finds smf with `find_package(smf)`, and `pkg-config` under the name `smf-solver`. C++ and C need a [build from source](docs/building.md).

Other ways to use it:

- **Without IPOPT, for many similar problems:** [`smf_solver.batch`](docs/batch.md) is a complete nonlinear solver.
- **Uno:** the [interface for this nonlinear solver](https://github.com/cvanaret/Uno/pull/1149) is in its development branch, not in a release yet.

Not supported: complex numbers and unsymmetric matrices.

## How it compares

All times here are our own runs on a Core i9-12900K. Except for the 78 hard matrices, they were measured on Linux, shortly before release 0.3.7.

### Inside IPOPT

The chart at the top is from 45 of the 47 problems of Mittelmann's AMPL-NLP benchmark; the other two are not public. IPOPT solves 42 of them with smf, and no other solver gets one that smf does not. Against MUMPS, smf is faster on 38 of 42 problems with 1 thread and at most 1% slower on the other four. The [write-up](docs/performance/2027-01-01-ipopt-all-solvers.md) has every solver, the setup and the outliers.

MA57, from the licensed HSL library, is a widely used solver for IPOPT. Problem by problem, on the 41 that IPOPT solves with both:

<a href="docs/performance/2026-12-03-ipopt-ampl-nlp.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ipopt-speedup-dark.svg">
  <img alt="How many times faster IPOPT is with smf than with MA57, for each of 41 benchmark problems: 2.2 times faster on average (geometric mean), faster on 38 of them, up to 98 times, and 2.9 times slower on WM_CFy" src="docs/images/ipopt-speedup-light.svg">
</picture>
</a>

### The linear solver alone

These 699 matrices come from SuiteSparse, QPs, LPs, IPOPT runs and our own hard set. Most of them run with two pivot tolerances, which makes 1,250 systems.

<a href="docs/performance/2026-12-28-broad-comparison.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/solver-times-dark.svg">
  <img alt="Average time of six solvers relative to smf with the same number of threads, on 699 matrices. 1 thread: MA57 1.5 times, MA97 1.7, MA27 2.1, MUMPS 3.0, PARDISO 3.7, SSIDS 8.9. 8 threads: MA97 2.1, MUMPS 7.2, PARDISO 3.8, SSIDS 11" src="docs/images/solver-times-light.svg">
</picture>
</a>

This chart counts how often each solver is close to the fastest. A curve further up and to the left is better:

<a href="docs/performance/2026-12-28-broad-comparison.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/solver-profile-1t-dark.svg">
  <img alt="Share of 1,250 systems each solver solves accurately within a given factor of the fastest solver's time, 1 thread: smf has the highest curve everywhere, with 93% within twice the fastest time against 70% for MA57" src="docs/images/solver-profile-1t-light.svg">
</picture>
</a>

The [write-up](docs/performance/2026-12-28-broad-comparison.md) has the 8-thread chart, the method and which matrices we tuned smf on.

On 78 hard matrices, each with two pivoting settings, smf took 0.67 of the time of the fastest accurate other solver at 1 thread and 0.50 at 8 (version of 20 November 2026 with Intel MKL; we also use part of these matrices to tune smf). Accurate answers out of 144 runs at 1 thread: smf 139, MA57 117, MUMPS 105, MA97 103, MKL PARDISO 88. [docs/benchmarks.md](docs/benchmarks.md) has the details.

### Where smf is slower

- **Small systems:** under 1,000 unknowns it takes about 1.1 times the time of the best other solver, often MA27.
- **Single matrices:** about 4% of the 1,250 systems take more than twice the time of the best other solver.
- **WM_CFy inside IPOPT:** 2.9 times MA57's time, because IPOPT needs 851 iterations with smf and 250 with MA57.
- **qcqp1500-1nc inside IPOPT, 8 threads:** 1.6 times the time with MA97 or PARDISO.

## What else it does

- **Repeated solves:** a program that solves the same problem structure again and again, such as a robot that replans, reuses the analysis of the earlier solve automatically.
- **[Many similar problems at once](docs/batch.md):** `smf_solver.batch` is a complete nonlinear solver for batches. On four robot planners it solved 4 to 6 times the problems per second of IPOPT with smf.
- **[Modes to switch on](docs/options.md)** for problems with many inactive inequalities, and a fast mode that trades accuracy for speed.
- **Reproducible results:** a deterministic mode gives bitwise-identical solutions at every thread count.

## How it works

smf factors positive-definite matrices with Cholesky and indefinite matrices with LDLᵀ, using the multifrontal method. Its design follows HSL_MA97: an analysis picks an ordering, a scaling and an assembly tree, a numeric factorization runs over that tree with threshold pivoting and delayed pivots, and the solves use iterative refinement. On top of that it chooses between AMD and nested dissection per matrix, applies matching-based scaling only where it pays, and runs the tree in parallel on a persistent pool of threads. The write-ups are in [`docs/performance/`](docs/performance/).

## Help and feedback

Please open an [issue](https://github.com/danlil240/smf-solver/issues) if smf fails, is slower than your current solver, or gives IPOPT a different result. A matrix or a small model that shows it helps most.

## Acknowledgements

The charts on this page are made with [Spectra](https://github.com/danlil240/Spectra).

The benchmarks in this repository would not be possible without the solvers smf is compared with. The authors of these ask for a citation:

- **HSL (MA27, MA57, MA97):** HSL, a collection of Fortran codes for large-scale scientific computation. See https://www.hsl.rl.ac.uk
- **MUMPS:**
  - P. R. Amestoy, I. S. Duff, J. Koster and J.-Y. L'Excellent, "A fully asynchronous multifrontal solver using distributed dynamic scheduling", SIAM Journal on Matrix Analysis and Applications 23(1), 15-41, 2001.
  - P. R. Amestoy, A. Buttari, J.-Y. L'Excellent and T. Mary, "Performance and scalability of the block low-rank multifrontal factorization on multicore architectures", ACM Transactions on Mathematical Software 45(1), 2:1-2:26, 2019.
- **Panua PARDISO:**
  - O. Schenk and K. Gärtner, "Solving unsymmetric sparse systems of linear equations with PARDISO", Future Generation Computer Systems 20(3), 475-487, 2004.
  - O. Schenk, K. Gärtner and W. Fichtner, "Efficient sparse LU factorization with left-right looking strategy on shared memory multiprocessors", BIT 40(1), 158-176, 2000.

## License

MIT, see `LICENSE`. The vendored METIS 5.2.1 and GKlib in `solver/third_party/`
(built into smf by default) keep their own licence, Apache-2.0, plus a few
BSD-style headers. The vendored AMD there (built in when the system has none)
is BSD 3-clause. See `solver/third_party/README.md`.
The MA97 plugin's C interface follows STFC's BSD-licensed header `hsl_ma97d.h`
(`solver/third_party/LICENSE-hsl_ma97d.txt`); smf contains no HSL solver code.
