# smf

smf is a sparse symmetric multifrontal direct solver written in C++20. It factors positive-definite matrices with Cholesky and indefinite matrices with LDLᵀ, and it is built to be the linear-algebra engine inside an interior-point (barrier) optimizer such as IPOPT. Its design follows HSL_MA97: a symbolic analysis that picks an ordering, an optional matching-based scaling and an assembly tree, then a numeric factorization over that tree with threshold pivoting and delayed pivots, then forward and backward solves with iterative refinement.

What it adds on top of that design:

- An analysis that chooses between AMD and METIS nested dissection per matrix, with a parallel nested dissection for large SPD cases.
- A matching trial during analysis that decides whether max-product matching scaling is worth its cost, and a scale-on-delay rescue that applies the scaling only when an unscaled factor delays too many pivots.
- A cost-model amalgamation of the assembly tree.
- Tree-level parallelism on a persistent worker pool, with tile tasks inside the largest fronts, and a deterministic mode that gives bitwise-identical orderings, inertia, factors and solutions at every thread count. "Identical factors" means each supernode's block of L and D: the flat `FactorKeep::factor_values` buffer stores the blocks in an order that follows the tree partition, so its raw layout can differ between thread counts.
- An interior-point mode (`smf::IpmSession`) that can reuse pivot sequences and the symbolic analysis across IPOPT iterations. Its features are built and gated but stay off by default.
- A drop-in `libsmf_ma97` plugin that IPOPT loads in place of HSL MA97, an IPOPT `TSymLinearSolver` adapter and a C API.

The code lives in `solver/`. Benchmark tooling is in `tools/bench/` and `benchmarks/`, the IPOPT integration in `tools/ipopt/`, packaging recipes in `packaging/`, and performance write-ups in `docs/performance/`.

## Installing

Prebuilt binaries are available for Python and Julia (MIT / Apache-2.0, no HSL licence required):

- **Python (`CasADi` / `cyipopt`, Linux x86_64, macOS Apple Silicon, Windows x64):**

  ```bash
  pip install smf-solver
  ```

  ```python
  import casadi as ca
  import smf_solver

  opts = smf_solver.casadi_options(native=False)
  solver = ca.nlpsol("solver", "ipopt", nlp, opts)
  ```

  For `cyipopt`, install it from conda-forge (PyPI only has a source distribution of it), then pass `smf_solver.ipopt_options(native=False)` to `add_option`; see [`packaging/python/`](packaging/python/).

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

## Building

You need CMake 3.20 or later, a C++20 compiler (MSVC 2022 or clang-cl, GCC 11+ or Clang 14+), BLAS and LAPACK (MKL or OpenBLAS), and GoogleTest for the tests. SuiteSparse AMD and METIS 5 are optional but recommended, since the ordering policy relies on both.

```bash
cmake -S solver -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
ctest --test-dir build --output-on-failure
```

The options most people touch:

| Option | Default | What it does |
|---|---|---|
| `SMF_USE_MKL` | platform dependent | Use Intel MKL instead of OpenBLAS |
| `SMF_USE_METIS` | ON | METIS nested dissection ordering |
| `SMF_USE_SUITESPARSE_AMD` | ON | SuiteSparse AMD ordering |
| `SMF_DETERMINISTIC` | OFF | Reproducible factors at every thread count |
| `SMF_BUILD_MA97_PLUGIN` | ON | Build `libsmf_ma97` for IPOPT's dynamic loader |
| `SMF_BUILD_IPOPT_ADAPTER` | OFF | Build the IPOPT `TSymLinearSolver` adapter |
| `SMF_BUILD_C_API` | ON | Build shared C ABI library (`libsmf_c`, `smf_c.h`) and `pkg-config` (`smf-solver.pc`) |
| `SMF_BUILD_BENCHMARKS` | ON | Build the benchmark drivers in `solver/benchmarks/` |
| `SMF_BUILD_BATCH` | OFF | Build `smf_batch`, an interior-point solver for batches of similar problems ([below](#batches-of-similar-problems-opt-in)) |
| `SMF_BATCH_DISPATCH` | ON on x86-64 with GCC or Clang unless `SMF_MARCH=native` | Compile `smf_batch` for SSE2, AVX2 and AVX-512 and use the widest the processor runs |
| `SMF_SANITIZE` | OFF | Build with address and UB sanitizers |
| `SMF_MARCH` | `native` | GCC/Clang `-march=` value. `native` needs the build machine's CPU at run time; use `x86-64-v3` (AVX2 + FMA) for portable x86-64 binaries, or `none` to let the toolchain control target flags |

`solver/README.md` has the full option list and dependency notes.

## Using it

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

### Using smf from IPOPT, cyipopt, CasADi, and Julia

- **Native `linear_solver=smf` (recommended):** [`tools/ipopt/smf-linear-solver/`](tools/ipopt/smf-linear-solver/) provides `IpSmfSolverInterface` and a patch for IPOPT 3.14.19 / 3.14.20 backed by `libsmf_c` (`pkg-config smf-solver`). It supports both compile-time linking (`IPOPT_HAS_SMF`, making `smf` a built-in default solver) and runtime loading via `smflib`, works cleanly alongside full CoinHSL (no `hsllib` conflict), initializes `numneg_` properly (immune to `coin-or/Ipopt#870`), and credits `smf` in IPOPT logs.
- **Stock IPOPT drop-in (`ma97` shim):** Point IPOPT's `hsllib` option at `libsmf_ma97` (`smf_ma97.dll` on Windows) with `linear_solver ma97`. Note that stock IPOPT 3.14.19 / 3.14.20's `Ma97SolverInterface` has an uninitialized `numneg_` bug affecting both HSL MA97 and the shim; see [`docs/ipopt-ma97-interface-numneg.md`](docs/ipopt-ma97-interface-numneg.md).
- **Packaging & benchmark kits:** Ready-to-use recipes live under [`packaging/conda-forge/`](packaging/conda-forge/) (`libsmf` + `ipopt-feedstock`), [`packaging/ipopt_jll/`](packaging/ipopt_jll/) (`smf_jll` / `Ipopt_jll` BinaryBuilder), [`packaging/python/`](packaging/python/) (`smf-solver` for `cyipopt` and `CasADi`), and [`packaging/mittelmann/`](packaging/mittelmann/) (one-command reproducible Linux IPOPT 3.14.20 + ASL + `smf v0.2.3` AMPL-NLP build & run kit).

#### The stock IPOPT drop-in in detail

Stock IPOPT has no plugin interface for third-party linear solvers, but it can load the HSL solvers from a shared library at run time. `libsmf_ma97` (`smf_ma97.dll` on Windows) exports the MA97 C interface, so an unmodified IPOPT loads it in place of HSL MA97. That includes the IPOPT inside CasADi. No HSL licence is needed.

> **This does not work with an IPOPT that has the full HSL library compiled in.** If your IPOPT was built against a complete CoinHSL, it has no `hsllib` option and cannot load the plugin. Use the native `linear_solver=smf` interface above, or see [IPOPT with the full HSL library](#ipopt-with-the-full-hsl-library) below.

1. Build and install smf. The plugin is built by default (`SMF_BUILD_MA97_PLUGIN=ON`) and installed next to the library.
2. Set two IPOPT options: `linear_solver` to `ma97` and `hsllib` to the plugin. Give `hsllib` a full path, or a bare name that the loader can find (`LD_LIBRARY_PATH` on Linux, `PATH` on Windows).

In an `ipopt.opt` file:

```
linear_solver ma97
hsllib /usr/local/lib/libsmf_ma97.so
```

From C++:

```cpp
app->Options()->SetStringValue("linear_solver", "ma97");
app->Options()->SetStringValue("hsllib", "/usr/local/lib/libsmf_ma97.so");
```

From CasADi (Python; the C++ and MATLAB option dictionaries take the same keys):

```python
solver = casadi.nlpsol("solver", "ipopt", nlp, {
    "ipopt.linear_solver": "ma97",
    "ipopt.hsllib": "/usr/local/lib/libsmf_ma97.so",
})
```

To check that smf is the solver in use, run with the environment variable `SMF_PLUGIN_STATS=1`. The plugin then prints its call counts and times to stderr, on lines that start with `[smf_ma97]`.

Plugin settings come from environment variables, each read once per process:

| Variable | What it does |
|---|---|
| `SMF_NUM_THREADS` | Thread count. Unset: `OMP_NUM_THREADS`, else the machine's performance cores |
| `SMF_PIVOTING=static` | Fast mode, see below |
| `SMF_SLACK_ELIM=on` | Slack-pair elimination, see below |
| `SMF_IPM_SCALAR=auto` | Shifted scalar factorization for small, very sparse problems (`1`: always try it), see below |
| `SMF_PLUGIN_STATS=1` | Call statistics on stderr (`2`: one line per factorization) |
| `SMF_ANALYSIS_CACHE=0` | No analysis cache, see below (`k`: keep at most `k` analyses; default 4) |
| `SMF_ANALYSIS_CACHE_MB` | Memory the analysis cache may keep, in MiB (default 256) |

IPOPT's `ma97_*` options (ordering, scaling, pivot threshold) reach smf as they would reach MA97.

#### IPOPT with the full HSL library

The plugin cannot be loaded by an IPOPT that was built against a complete CoinHSL, that is, with MA27, MA57, MA77, MA86, MA97 and MC68 all compiled in. The solve stops before it starts with:

```
No such IPOPT option: hsllib
```

The reason is in IPOPT, not in smf:

- IPOPT decides at build time which HSL solvers are linked in. For a linked solver it calls the linked code directly and never looks for a library.
- The `hsllib` option, and the run-time loader behind it, exist only when at least one HSL solver is missing from the build. With every solver linked, IPOPT does not register the option at all.
- So with the full library `linear_solver ma97` always means the HSL MA97 inside that IPOPT, and there is no option that points it elsewhere.

Seen with IPOPT 3.14.19 built from source against CoinHSL 2024.05.15 on Ubuntu 22.04.

Which IPOPT builds load the plugin:

| IPOPT build | Loads `libsmf_ma97` |
|---|---|
| Without HSL (for example the IPOPT in the CasADi wheels, which comes with MUMPS) | yes |
| With part of HSL, for example MA27 alone | yes |
| With the full CoinHSL | no (use the native interface) |

If you want both the full HSL and smf in one IPOPT, patch IPOPT with the native interface ([`tools/ipopt/smf-linear-solver/`](tools/ipopt/smf-linear-solver/)): it does not go through `hsllib`. To stay on an unpatched IPOPT, build CoinHSL for IPOPT with MA27 only (remove the other solvers' directories from the CoinHSL source before building it) and link IPOPT against that. MA27 is then built in, the plugin loads through `hsllib`, and the real HSL MA97 can still be used by pointing `hsllib` at a separately built full `libcoinhsl`. That is the setup this project's Linux comparison of smf, MA27 and HSL MA97 ran on. From IPOPT's source, leaving out any one HSL solver should be enough to keep `hsllib`; only the MA27-only build was tested.

#### Run-to-run differences

Stock IPOPT (3.14.19 and its master branch) has a bug in its MA97 interface: at the start of a solve it can read an uninitialised value and then pick its strategy by chance, so the same problem can take a different number of iterations from one run to the next. It affects HSL MA97 and the plugin alike; the native interface does not go through that code. [`docs/ipopt-ma97-interface-numneg.md`](docs/ipopt-ma97-interface-numneg.md) has the details and a two-line patch for IPOPT.

### Fast mode (opt-in static pivoting)

The default is threshold pivoting (`smf::Pivoting::Threshold`): delayed pivots, the scale-on-delay rescue and exact inertia. That default is the accurate mode, and every number under "Where it stands" is measured with it.

smf also has an opt-in fast mode, `smf::Pivoting::Static`. It does PARDISO-like static pivoting: no pivot is ever delayed, and a pivot smaller than 1e-8 × max|A| is raised to that value (a perturbed pivot). It can be much faster where threshold pivoting cascades delays. On the pde_control KKT systems at 8 threads it takes 0.82-0.89 of PARDISO's time. It gives up guarantees to get there:

- **Accuracy is not guaranteed on hard indefinite systems.** With perturbed pivots the factor is of a perturbed matrix, and pivot growth is not bounded, so a solve can miss the accuracy gate even after refinement. Badly scaled KKT systems (OPF, COPS-like) can come out inaccurate where the default succeeds. A singular matrix is not reported as singular for its raised zero pivots: the factor succeeds, and only `Info::inertia_exact == false` (with `Info::static_pivots > 0`) tells you.
- **The reported inertia is that of the perturbed matrix** when any pivot was perturbed (`Info::inertia_exact` is then false). Each raised pivot counts by the sign of its perturbed value, and one raised from an exact zero counts as positive, as PARDISO counts it, so a KKT system with zero diagonal entries is not reported singular for them. That can mislead an interior-point method's inertia correction. The IPOPT plugin keeps its guard in fast mode: a factor with a perturbed pivot is reported to IPOPT as singular (MA97 flag 7), so IPOPT regularizes and refactors. On a KKT system that static pivoting keeps perturbing whatever the regularization, IPOPT can then raise the regularization until it gives up, so in fast mode an inaccurate factor can become a failed IPOPT solve.
- **The delay and scale-on-delay rescue is disabled.** There are no delays to rescue.
- **Solves are refined when a pivot was forced.** Each static factor sets `FactorKeep::static_path`. If it forced or perturbed any pivot (`pivot_growth > 0` or `static_pivots > 0`), full solves through `Solver::factor_solve`, `IpmSession`, the C API and the plugin are refined to a componentwise backward error of 1e-10 (`Control::refine_omega_target`). A static factor that forced no pivot is a plain threshold factorization and is solved without refinement. After a plain `Solver::factor` and `Solver::solve`, call `smf::refine()` when `smf::refinement_advised(fkeep)` is true. (A forced step on high pivot growth, `Control::refine_growth_threshold`, is opt-in and off by default.)

**Where to use it:** fast mode helps on systems where threshold pivoting cascades delays but static pivoting perturbs few or no pivots, such as pde_control-like PDE-constrained KKT systems. It does not help on PGLib OPF, COPS and other KKT systems with zero diagonal blocks: there it often comes out inaccurate or reports the wrong inertia. Use the default threshold mode for those.

How to turn it on:

| Interface | Setting |
|---|---|
| C++ | `ctrl.pivoting = smf::Pivoting::Static;` |
| C API | `smf_set_pivoting(analysis, SMF_PIVOTING_STATIC);` before `smf_factor()` |
| IPOPT plugin | environment `SMF_PIVOTING=static`, read once per process (`threshold` or unset: the default) |
| Benchmark harness | `SMF_PIVOTING=static` (or `SMF_BENCH_PIVOTING`) on every track |

The library itself reads no environment variables. Only the plugin and the harness do. Fast-mode benchmark results are reported apart from the headline numbers.

### Opt-in slack-pair elimination

`Control::slack_elimination` (default `Off`) eliminates IPOPT's inequality slack/multiplier pairs as 2x2 blocks before the factorization and factors only the reduced matrix. It runs only at IPOPT's pivot thresholds (`pivot_u <= 1e-6`) with an automatic ordering. A factorization it cannot take, because the guard trips or because of static pivoting or a scale IPOPT keeps, uses the full matrix's own analysis, exactly as without it. Turn it on for trajectory planners and similar problems: many inequality constraints, most of them inactive, solved over hundreds of IPOPT iterations. On a truck-trailer planner (N = 200) it halves IPOPT's wall time, 13.6 s to 6.9 s. Leave it off for short factorization sequences and for problems whose reduced matrix factors no cheaper, such as PGLib AC-OPF, which runs 30-60% slower with it on.

| Interface | Setting |
|---|---|
| C++ | `ctrl.slack_elimination = smf::SlackElimination::On;` (`Auto`: only when pairs are at least `slack_min_share` of the rows) |
| IPOPT plugin | environment `SMF_SLACK_ELIM=on` (or `auto`; `off` or unset: the default), read once per process |
| Benchmark harness | `SMF_SLACK_ELIM=on` on every track (it runs only on the ipopt tracks' thresholds) |

The C API keeps the default threshold `pivot_u = 0.01`, where the elimination never runs.

### Opt-in shifted scalar factorization

For small, very sparse KKT systems, smf can try a scalar LDLᵀ without fronts or pivoting first. It shifts the diagonal by 1e-8, up on primal rows and down on constraint rows, and refines each solution against the unshifted matrix. A pivot breakdown, a refinement that stalls, or an inertia that the multifrontal factorization contradicts falls back to multifrontal. After three such failures the pattern stays multifrontal. The scalar path does not run while slack-pair elimination is active. It is off by default.

| Interface | Setting |
|---|---|
| IPOPT, `linear_solver=smf` | option `smf_scalar_ldlt auto` (or `on`) |
| IPOPT plugin (`ma97`) | environment `SMF_IPM_SCALAR=auto` (or `1`) |
| C API | `ctrl.scalar = SMF_SCALAR_AUTO;` (or `SMF_SCALAR_ON`) before `smf_ipm_analyse` |
| C++ | `IpmControl::scalar_shift = 1e-8`, `IpmControl::scalar_auto = true` |

If you turn it on, use `auto`, and check it on your own problems first: it can make a problem that solves normally fail (see below). It leaves the scalar path off when inequality slack pairs make up at least 20% of the rows (`slack_min_share`), whether slack elimination is on or not. On 27 runs of five robotics planners (i9-12900K, 1 thread, `ma97` plugin, slack elimination off, KKT systems of 6k to 73k unknowns, all solved), `auto` took IPOPT's total time to 0.86x as a geometric mean: 0.65x on a car on a track, 0.78x on a drone swap, and the same iterations as off on the other three. Always on, the mean was 0.87x, but IPOPT took other paths on those three and the truck-trailer planner needed 1.14x the time.

On 8 PGLib AC-OPF cases and 31 of the smaller Mittelmann AMPL-NLP problems (i9-12900K, 1 thread, OpenBLAS, `ma97` plugin), `auto` is not safe enough to be the default:

- `rocket_12800` fails. It solves in 30 iterations and 1.7 s with the path off. With `auto` IPOPT takes another path from the first iteration and ends in a multifrontal factorization with so many delayed pivots that the run was stopped after 120 s. IPOPT's time limit cannot interrupt that factorization, and the rule does not exclude the problem because it has no inequality slacks.
- The other 38 problems all solve to the same objective, in 0.98x the time as a geometric mean. `auto` used the scalar path on 9 of them (0.92x; best 0.81x, worst 1.03x) and on none of the PGLib cases.
- Always on, the PGLib cases took 1.60x the time.

The solutions are less exact than the default's, so IPOPT can take another path and, on nonconvex problems, reach another local solution. The shifted factor can also miss a negative eigenvalue smaller than the shift. When the first solve after the factorization uncovers that, `linear_solver=smf` rejects the step. Through the `ma97` plugin, or when a later refinement solve uncovers it, IPOPT can still use that one step.

### Analysis cache for repeated solves

IPOPT makes a new linear solver for every solve, so an application that solves one problem structure after another, such as a robot that replans, had smf analyse every problem anew. smf now keeps the analysis of a finished solve (at most 4, and at most 256 MiB) and a later solve with the same pattern and settings takes it instead of analysing. This works through the MA97 plugin and through the C API, and so through IPOPT's native `linear_solver=smf`. On 14 sets of warm-started robot replans, one core, it took the replan time to 0.90x (Ryzen 9 9950X3D) and 0.92x (i9-12900K) as geometric means, with every set faster.

The kept analysis was made from an earlier problem's values, so its value-dependent choices (matching, ordering) are that problem's; a first factorization with another set of zero diagonal entries or other scaling settings analyses again. A different analysis can change rounding and so IPOPT's path. `SMF_ANALYSIS_CACHE=0` turns the cache off. Details: [docs/performance/2026-12-05-analysis-cache.md](docs/performance/2026-12-05-analysis-cache.md).

### Batches of similar problems (opt-in)

`SMF_BUILD_BATCH=ON` also builds `smf_batch`, a complete nonlinear solver for many problems that share one structure, such as the scenarios or the start points of one trajectory planner. It takes IPOPT's place for such batches; it is not a linear solver for IPOPT.

It runs IPOPT's default algorithm with one problem in each SIMD lane: up to 8 at a time with AVX-512, 4 with AVX2, 2 otherwise. Every lane is at its own iteration, and a lane that is done takes the next problem. All lanes share one pass over the functions and one factorization, so the registers are full even where the matrices only have tiny dense blocks.

The objective and the constraints are given as a sum of small blocks. A block can be a C++ template, which the library differentiates:

```cpp
#include "smf/batch/block_function.hpp"
using namespace smf::batch;

// The point closest to (p0, p1) outside the unit circle.
struct Closest {
    static constexpr int num_vars = 2, num_params = 2, num_rows = 1;
    template <class T, class P> static void eval(const T *x, const P *p, T &objective, T *row) {
        objective = (x[0] - p[0]) * (x[0] - p[0]) + (x[1] - p[1]) * (x[1] - p[1]);
        row[0] = x[0] * x[0] + x[1] * x[1];
    }
};

// 2 variables, 1 row, 2 parameters; one block that uses all of them.
Structure structure{2, 1, 2, {block_type<Closest>()}, {{0, {0, 1}, {0}, {0, 1}}}};

const std::vector<double> start{2, 2}, lower{-1e20, -1e20}, upper{1e20, 1e20}, row_lower{1}, row_upper{1e20};
std::vector<Problem> problems;
for (const std::vector<double> &target : targets) problems.push_back({start, lower, upper, row_lower, row_upper, target});

BatchSolver solver(structure, problems[0], {.threads = 8});
for (const Result &r : solver.solve(problems))
    if (r.ok()) std::printf("%g %g\n", r.x[0], r.x[1]);
```

For larger blocks, such as the dynamics of a vehicle over one time step, `packaging/python/smf_solver/casadi_blocks.py` writes the functions and their derivatives from CasADi expressions. The interface is in `include/smf/batch/batch_solver.hpp`; link to `smf::smf_batch`. A C interface, `include/smf/smf_batch_c.h` in `libsmf_batch_c`, is built with it.

On 512 instances each of four robot planners (N = 50 and 100), `smf_batch` solved this many times the problems per second of IPOPT with smf, as a geometric mean over the eight sets. Both used the same compiled functions, and IPOPT ran one process per core:

| | 1 core | 8 cores | 16 cores |
|---|---:|---:|---:|
| Ryzen 9 9950X3D, AVX-512 | 6.4x | 5.4x | 4.6x |
| i9-12900K, AVX2 | 4.3x | 3.9x | 4.1x |

It solved all 4,096 problems, with objectives as good as IPOPT's on balance. The numbers per set and how they were measured are in `docs/performance/2026-12-04-batch-solver.md`.

A problem can also start from the solution of a similar one, as when a robot plans again after it has moved. Give the old solution as `start`, and its multipliers:

```cpp
const std::vector<Result> old = solver.solve(problems);
// ... the robot has moved: new bounds or parameters in problems ...
for (std::size_t i = 0; i < problems.size(); ++i) {
    problems[i].start = old[i].x;
    problems[i].row_mult = old[i].row_mult;
    problems[i].x_lower_mult = old[i].x_lower_mult;
    problems[i].x_upper_mult = old[i].x_upper_mult;
}
const std::vector<Result> replans = solver.solve(problems);
```

On 14 sets of such replans of the same planners, on one core, it solved 5.7 times the replans per second of IPOPT with smf on the Ryzen and 4.1 times on the i9-12900K (geometric means). IPOPT was warm-started too, with the best of four barrier values for each set. One replan at a time took 2.7 and 2.4 times less time than with IPOPT. Details are in `docs/performance/2026-12-05-batch-warm-start.md`.

On 8 and 16 cores the warm replans keep most of that lead (3.1x and 3.0x IPOPT with smf as one process per core, on the 12900K). A robot that replans in a loop, one replan after the other from its last plan, waits 2.2 times less per replan on average: 4.5 ms for the car and 12.5 ms for the drones at N = 50, against 15.5 and 46.8 ms. The quadrotor and the truck have long tails with either solver, from a few hard replans late in the loop. Details are in `docs/performance/2026-12-05-batch-mpc.md`. `Options::max_seconds` (Python: `max_seconds=`) bounds the time of a solve: a robot then skips the replans that do not make it and follows its last plan. With 100 ms per replan, `smf_batch` skipped 10 of 400 replans of the quadrotor and 22 of the truck at N = 50 (IPOPT with the same limit 25 and 36), and at limits of 10-50 ms it skipped only 12 of the 1,600 replans of the car and the drones, where IPOPT skipped nearly all. Details are in `docs/performance/2026-12-05-batch-time-limit.md`.

What to know before using it:

- The problems need the same functions, the same sparsity and the same kinds of bounds. Parameters, bound values and starting points can differ.
- It factors without pivoting and keeps every number once per lane. That suits sparse problems with up to some thousands of unknowns, not large ones with big dense fronts.
- The cache limits how far it scales with the number of threads. The library therefore chooses the lanes per thread from the thread's share of the last-level cache (`Options::lanes` sets them).
- On x86-64 with GCC or Clang (clang-cl too), the library holds the solver for SSE2, AVX2 and AVX-512 and uses the widest the processor runs, so a build for a baseline (`SMF_MARCH=none` or `x86-64-v3`, as in the packages) still gets 8 lanes on AVX-512. `smf::batch::instruction_set()` names the choice; the environment variable `SMF_BATCH_ISA` (`sse2`, `avx2` or `avx512`) lowers it. AVX2 and AVX-512 give the same results for the same number of lanes; SSE2 has no fused multiply-add, so its results differ in the last bits. With `SMF_MARCH=native`, or with MSVC's `cl`, the solver is compiled for the build's instruction set only (`SMF_BATCH_DISPATCH=OFF`).
- `Options::race` (on by default) lets lanes that run out of work restart slow problems from a slightly shifted point. With `race = false` and a fixed number of `lanes`, every result is the same bit for bit, whatever the batch and the number of threads.

#### From Python

`smf_solver.batch` (in `packaging/python`) takes the blocks as CasADi expressions, compiles them with the system's C++ compiler (cached, so the next run only loads them) and solves batches given as NumPy arrays, with one row per problem:

```python
import casadi as ca
import numpy as np
from smf_solver import batch

z, p = ca.SX.sym("z", 3), ca.SX.sym("p", 1)       # [angle, rate, next angle], [time step]
step = batch.Block("step", z, p, objective=p[0] * z[1] ** 2, rows=z[0] + p[0] * z[1] - z[2])
blocks = batch.compile([step])

s = batch.Structure(num_vars=2 * N + 1, num_rows=N, num_params=1)
s.add(blocks.step, vars=V, rows=R, params=P)      # one row of indices per use of the block
solver = batch.Solver(s, x_lower, x_upper, row_lower, row_upper, threads=8)
r = solver.solve(start=X0, params=params)         # r.x, r.status, r.objective, ... one row or entry per problem
r2 = solver.solve(params=new_params, warm=r)      # replans from r's solutions and multipliers
```

On the planner batches above it is as fast as the C++ program: Python's own time is 3-26 ms per batch of 512 problems (at most 0.6%), and with the same compiler flags the results are the same. Compiling a planner's blocks takes 1.5-3.3 s the first time. Details: `docs/performance/2026-12-05-batch-python.md`.

The wheels on PyPI contain it since 0.3.0 (`pip install "smf-solver>=0.3" numpy casadi`; it needs NumPy, and CasADi to compile the blocks). From a source tree, install it with `pip install "./packaging/python[batch]"`, or set `SMF_LIB_DIR` to a build of smf with `-DSMF_BUILD_BATCH=ON`. `packaging/python/README.md` has a complete example.

## Where it stands

The reference board is the front-tier manifest: 144 case-tracks (78 matrices) of KKT, hard indefinite and SPD matrices, each replayed with the "recommended" and "ipopt" pivoting settings, split into tuning and held-out sets. Scores are smf's time divided by the other solver's, as a shifted geometric mean with a 10 ms shift, so below 1 means smf is faster. A case only counts when both solvers pass the accuracy gate (eta ≤ 1e-10, omega ≤ 1e-8), so the headline geomeans below cover fewer than 144 case-tracks: per thread count, the 5 that smf fails and the cases where no rival is accurate drop out.

Against the fastest accurate other solver on each case, smf scores **0.67 at 1 thread and 0.50 at 8 threads** with Intel MKL (0.667 over 132 of the 144 case-tracks at 1 thread and 0.502 over 125 at 8 threads), and **0.66 at 1 thread and 0.52 at 8 threads** with OpenBLAS (0.656 at 1 thread and 0.521 at 8 threads, Linux GCC 15 + OpenBLAS 0.3.32, `-march=x86-64-v3`, on the same CPU). The remaining case-tracks are the 5 smf fails, plus 7 at 1 thread and 14 at 8 threads where no rival is accurate.

That is the November 20 board on an i9-12900K, main `cb69131`. Both smf builds were measured fresh (3 trials plus 1 warmup) against the rival records of the November 3-4 fair board on the same machine, where all four rivals were rerun: MA57 at 1 thread only, MA97, MKL PARDISO and MUMPS. SSIDS does not run on that machine. Directly comparing smf's two backends across all 139 accurate case-tracks on the same CPU, Linux OpenBLAS runs at **0.943x** MKL's wall time at 1 thread and **1.027x** at 8 threads (0 accuracy flips). The earlier Ryzen boards, which also include SSIDS and CHOLMOD, gave 0.80 at 1 thread and 0.56 at 16 threads. MA27 and cuDSS are measured as reference columns only.

**The earlier boards flattered smf.** The previous 12900K board (0.63 at 1 thread, 0.45 at 8 threads) ran MKL PARDISO in 1x1-only pivoting mode and MA57 with automatic scaling on the ipopt track. PR #34 fixed both. PARDISO now uses Bunch-Kaufman pivoting, perturbation 1e-8 and MKL's default parallel METIS ordering, and MA57 on the ipopt track uses IPOPT's own defaults (no automatic scaling). The scores of 0.63 and 0.45 should not be compared with the fair-board numbers (0.72 and 0.61 with PR #36, 0.68 and 0.56 on November 5, 0.67 and 0.50 now) as a regression; the rivals are simply measured correctly now.

Head to head at 1 thread (October 30 board, Ryzen), smf against each solver: MA57 0.60, MA97 0.62, MKL PARDISO 0.58, SSIDS 0.37, MUMPS 0.26. smf also solves more case-tracks accurately than any of them. The one pairing it still loses is MA27 on small KKT systems, where MA27's low overhead wins.

smf fails 5 of the 144 case-tracks at each thread count: d_pretok (both tracks), turon_m (both tracks) and robot_arm_8k (recommended). No other solver solves those 5 accurately either.

Accuracy per thread count, counted on all 144 case-tracks of the board. A case-track counts as accurate for a solver when every measured trial (warmup excluded) passes the accuracy gate; a case-track a solver did not finish (timeout, out of memory, singular) counts as not accurate:

| solver | accurate at 1 thread | accurate at 8 threads |
|---|---:|---:|
| smf | 139 / 144 | 139 / 144 |
| MA57 (1 thread only) | 117 / 144 | not run |
| MUMPS | 105 / 144 | 105 / 144 |
| MA97 | 103 / 144 | 105 / 144 |
| MKL PARDISO | 88 / 144 | 88 / 144 |

Case-tracks that only smf solves accurately: 7 at 1 thread and 14 at 8 threads (21 in total over both thread counts; at 8 threads MA57 is not run, so more cases have no accurate rival). Case-tracks no solver solves accurately: 5 at each thread count (the 5 above).

Inertia against the reference factorisation, as wrong counts per thread count: smf 0 and MUMPS 0 at both; MA57 4 (1 thread); MA97 5 at 1 thread and 4 at 8; PARDISO 10 at each. Every wrong inertia was on an inaccurate run.

What changed since the November 3-4 fair board (PR #36, 0.718 / 0.611), measured against the same rival records:

- PRs #37-#53 brought smf to **0.678 / 0.561** (November 5): the skip-trial gate, SPD fronts on `dpotrf`, the hybrid matcher switching to auction after 4 passes, parallel METIS separators, and the opt-in fast mode (off by default).
- PRs #66-#75 (the 8-thread refactorization engine) and #79 (vectorized TPP panel + OpenMP equal-area column-strip deferred/Schur updates) cut 8-thread factorization time by a further **26%** (0.738x factor / 0.877x wall geomean vs November 5), bringing MKL to **0.667 / 0.502** and winning **8 of 8** long-refactor KKT probe cases against MKL PARDISO at both 1 and 8 threads.
- PR #80 brought OpenBLAS to MKL parity (**0.656 / 0.521** on the full 144-case board, 0.943x / 1.027x vs MKL) via recursive triangle-split `dgemmt`, serial BLAS pinning, and cooperative `StripJob` dispatch on `TopScheduler`.
- smf's accuracy (139 of 144 per thread count) and inertia (0 wrong) are unchanged throughout.

What still loses by more than 1.1x (November 20 MKL board):

- **At 1 thread (7 case-tracks):**
  - Factor time: ncvxqp9 rec (1.35x against MA97), pde_control_250 and pde_control_120 rec (1.23x and 1.10x against PARDISO), cops_polygon_200 ipopt (1.17x against MA57), cops_chain_800 rec (1.10x against MA97).
  - Analysis overhead: blockqp1 ipopt (1.14x against MA57), cfd2 rec (1.11x against PARDISO).
- **At 8 threads (4 case-tracks, down from 11 on November 5):**
  - pde_control_120 and pde_control_250 rec (1.62x and 1.12x against PARDISO).
  - cfd2 rec (1.23x ordering against PARDISO).
  - ncvxqp9 rec (1.17x factor against MA97).
  - `acopf_grid_80`, `acopf_grid_160`, `helm3d01`, `G3_circuit`, `bratu3d`, and `ncvxqp5` all flipped from losses to wins.

The OpenBLAS parity write-up is `docs/performance/2026-11-20-openblas-parity.md`. Earlier write-ups include `docs/performance/2026-11-02-auction-matching.md`, `docs/performance/2026-11-02-factor-side-delays.md`, and the full Ryzen scoreboard with every rival in `docs/performance/2026-10-30-scoreboard.md`.

## Roadmap

The long-term plan is in `docs/roadmap.md`: win the CPU KKT niche, then a GPU mixed-precision path, then prove it on public end-to-end benchmarks. The next steps:

- **Rescue cost.** The rescue reuses the matcher the analysis already built instead of rebuilding it, and cheapens or skips the unscaled first try after an initial rejection.
- **Auction matching.** An epsilon-scaling auction for the analysis' max-product matching, with the same verdicts and accuracy, aimed at the matching-dominated losses above.
- **IPOPT end to end.** A reproducible public board of IPOPT with smf against MA27, MA57, MA97 and MUMPS on CUTEst, COPS 3.0 and PGLib-OPF, with the instance list and scoring frozen before the first run.
- **Intra-front parallelism.** Tile Cholesky and outer-blocked TPP kernels so that large SPD and TPP fronts run as tile tasks and scale past 8 threads.
- **SPD ordering cost.** Cheaper nested dissection on large SPD matrices through METIS options, compression and a thread-safe METIS build, without losing fill.
- **GPU mixed precision.** Factor the large root fronts in FP32, recover FP64 accuracy with GMRES refinement, and offload them to an RTX 5080, measured against cuDSS. It starts with a CPU go/no-go gate.

## License

MIT, see `LICENSE`. The vendored METIS 5.2.1 and GKlib in `solver/third_party/`
(built into smf by default) keep their own licence, Apache-2.0, plus a few
BSD-style headers. See `solver/third_party/README.md`.
