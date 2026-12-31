# smf

<p align="center">
<a href="docs/images/smf-poster.jpg"><img width="380" alt="Poster: a green contour map with the letters smf as a blue lake at the bottom of the valley. An orange route runs from Initial Guess in the mountains down into the lake, between places named Saddle Point, Pivot Peak, Fill-in Hill and Mount Infeasible. The slogan reads: All paths lead down to smf." src="docs/images/smf-poster.jpg"></a>
<br>
<sub>The orange route is a real IPOPT run on this terrain, with smf as its linear solver.</sub>
</p>

smf is a free sparse linear solver that makes IPOPT faster. IPOPT spends much of its time solving linear systems, and smf takes over that part from the solver that ships with it (usually MUMPS). It works with the IPOPT you already have in CasADi, cyipopt and JuMP, and it needs no HSL licence.

<a href="docs/performance/2026-12-28-broad-comparison.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/solver-times-dark.svg">
  <img alt="Average time of six solvers relative to smf with the same number of threads, on 699 matrices. 1 thread: MA57 1.5 times, MA97 1.7, MA27 2.1, MUMPS 3.0, PARDISO 3.7, SSIDS 8.9. 8 threads: MA97 2.1, MUMPS 7.2, PARDISO 3.8, SSIDS 11" src="docs/images/solver-times-light.svg">
</picture>
</a>

This is the linear solver alone, measured shortly before release 0.3.7, which includes this code. [How it compares](#how-it-compares) has the times inside IPOPT and shows where smf is not the fastest.

```bash
pip install smf-solver
```

```python
import casadi as ca
import smf_solver

solver = ca.nlpsol("solver", "ipopt", nlp, smf_solver.casadi_options(native=False))
```

Nothing else in your model changes. [`examples/drone.py`](examples/drone.py) solves a drone trajectory with both solvers so you can compare them on your machine. On a cloud virtual machine with one thread it printed:

```
9006 variables, 26020 constraints
MUMPS   13.52 s  83 iterations  objective 25.552628  Solve_Succeeded
smf      8.97 s  83 iterations  objective 25.552628  Solve_Succeeded
smf took 0.66 of the time
```

How much you gain depends on your problem: the more of IPOPT's time goes into factorizations, the larger the gain.

## Installing

- **CasADi:** as above. Wheels cover Linux (x86-64 and ARM, glibc 2.17 or later), macOS 11 or later (Apple silicon and Intel), and Windows, for Python 3.9 and later.
- **cyipopt:** install cyipopt from conda-forge and `smf-solver` with pip in the same environment, then pass each item of `smf_solver.ipopt_options(native=False)` to `add_option`. See [`packaging/python/`](packaging/python/).
- **Julia (`JuMP` / `Ipopt.jl`, Julia ≥ 1.11, 18 platforms):**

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

## How it compares

**Inside IPOPT:** smf against MA57, a widely used solver for IPOPT from the licensed HSL library, on Mittelmann's AMPL-NLP benchmark (our own runs, on 45 of the 47 problems):

<a href="docs/performance/2026-12-03-ipopt-ampl-nlp.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ipopt-speedup-dark.svg">
  <img alt="How many times faster IPOPT is with smf than with MA57, for each of 41 benchmark problems: 2.2 times faster on average (geometric mean), faster on 38 of them, up to 98 times, and 2.9 times slower on WM_CFy" src="docs/images/ipopt-speedup-light.svg">
</picture>
</a>

Mean solve time over the problems that IPOPT solves with both:

| | MA57, 1 thread | smf, 1 thread | smf, 8 threads |
|---|---:|---:|---:|
| Core i9-12900K, Linux, 30 December | 28.5 s | 18.4 s | 15.5 s |
| Ryzen 9 9950X3D, Windows, 3 December | 29.5 s | 18.1 s | 16.8 s |

MA57 has no threads of its own, and it was slower when its BLAS used several. The [write-up](docs/performance/2026-12-03-ipopt-ampl-nlp.md) has the setup, the time of every problem and what limits these numbers. These means use a 10 s shift, so short problems count less: on the i9 with 1 thread they give 1.5 times faster. The 2.2 times in the chart counts every problem equally. On WM_CFy, the one clear loss with 1 thread, IPOPT needed 851 iterations with smf and 250 with MA57. The i9 times were measured shortly before release 0.3.7, which includes this code; the Ryzen times are of an older version.

**The linear solver alone, on 699 matrices:** matrices from SuiteSparse, QPs, LPs, IPOPT runs and our own hard set, against MA27, MA57, MA97, MKL PARDISO, MUMPS and SSIDS. The chart at the top has the average times; this one counts how often each solver is close to the fastest. A curve further up and to the left is better:

<a href="docs/performance/2026-12-28-broad-comparison.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/solver-profile-1t-dark.svg">
  <img alt="Share of 1,250 systems each solver solves accurately within a given factor of the fastest solver's time, 1 thread: smf has the highest curve everywhere, with 93% within twice the fastest time against 70% for MA57" src="docs/images/solver-profile-1t-light.svg">
</picture>
</a>

smf also beats the best other solver picked for each matrix: it takes 0.92 of that pick's time at 1 thread and 0.80 at 8 (geometric mean over all systems that both solve accurately). From 50,000 unknowns up it takes 0.75 and 0.58. Under 1,000 unknowns the pick is faster: smf takes 1.11 and 1.09 times its time. These times were measured shortly before release 0.3.7, which includes this code. The code measured two days earlier, close to 0.3.6, took 2% longer at 1 thread and 4% longer at 8. The [write-up](docs/performance/2026-12-28-broad-comparison.md) has the 8-thread chart, the method, which matrices we tuned smf on and where it does not lead.

The charts on this page are made with [Spectra](https://github.com/danlil240/Spectra).

**On the hard ones:** time on 78 matrices from optimization problems and other hard cases, part of which we also use to tune smf, each run with two pivoting settings, against the fastest other solver that got an accurate answer on the same matrix (MA57, MA97, MKL PARDISO or MUMPS), on an i9-12900K:

| | smf's time (fastest other solver = 1), geometric mean with a 10 ms shift |
|---|---:|
| 1 thread | 0.67 |
| 8 threads (MA57 not run) | 0.50 |

Accurate answers, out of 144 runs at 1 thread:

| smf | MA57 | MUMPS | MA97 | MKL PARDISO |
|---:|---:|---:|---:|---:|
| 139 | 117 | 105 | 103 | 88 |

smf does not win everywhere. MA27 is still faster on many small systems. A few of these 78 matrices run up to 1.6 times slower than with the best other solver, and about 4% of the systems in the larger set take more than twice its time. [docs/benchmarks.md](docs/benchmarks.md) has the method, the losses and the history.

## What else it does

- **Repeated solves:** a program that solves the same problem structure again and again, such as a robot that replans, reuses the analysis of the earlier solve automatically.
- **[Many similar problems at once](docs/batch.md):** `smf_solver.batch` is a complete nonlinear solver for batches. On four robot planners it solved 4 to 6 times the problems per second of IPOPT with smf.
- **[Modes to switch on](docs/options.md)** for problems with many inactive inequalities, and a fast mode that trades accuracy for speed.
- **Reproducible results:** a deterministic mode gives bitwise-identical solutions at every thread count.

## From C++ and C

The C++ API follows the MA97 split into analyse, factor and solve. The analysis is reused for every refactor with the same pattern.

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

The C interface is `smf/smf_c.h` in `libsmf_c`, with a `pkg-config` file named `smf-solver`. [`solver/README.md`](solver/README.md) covers the library in more detail.

## How it works

smf factors positive-definite matrices with Cholesky and indefinite matrices with LDLᵀ, using the multifrontal method. Its design follows HSL_MA97: an analysis picks an ordering, a scaling and an assembly tree, a numeric factorization runs over that tree with threshold pivoting and delayed pivots, and the solves use iterative refinement. On top of that it chooses between AMD and nested dissection per matrix, applies matching-based scaling only where it pays, and runs the tree in parallel on a persistent pool of threads. The write-ups are in [`docs/performance/`](docs/performance/) and the plans in [docs/roadmap.md](docs/roadmap.md).

## Help and feedback

Please open an [issue](https://github.com/danlil240/smf-solver/issues) if smf fails, is slower than your current solver, or gives IPOPT a different result. A matrix or a small model that shows it helps most.

## Acknowledgements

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
BSD-style headers. See `solver/third_party/README.md`.
The MA97 plugin's C interface follows STFC's BSD-licensed header `hsl_ma97d.h`
(`solver/third_party/LICENSE-hsl_ma97d.txt`); smf contains no HSL solver code.
