# Batches of similar problems (opt-in)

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

On 8 and 16 cores the warm replans keep most of that lead (3.1x and 3.0x IPOPT with smf as one process per core, on the 12900K). A robot that replans in a loop, one replan after the other from its last plan, waits 2.2 times less per replan on average: 4.5 ms for the car and 12.5 ms for the drones at N = 50, against 15.5 and 46.8 ms. The quadrotor and the truck have long tails with either solver, from a few hard replans late in the loop. Details are in `docs/performance/2026-12-05-batch-mpc.md`. `Options::max_seconds` (Python: `max_seconds=`) bounds the time of a solve: a robot then skips the replans that do not make it and follows its last plan. With 100 ms per replan, `smf_batch` skipped 10 of 400 replans of the quadrotor and 22 of the truck at N = 50 (IPOPT with the same limit 25 and 36), and at limits of 10-50 ms it skipped only 12 of the 1,600 replans of the car and the drones, where IPOPT skipped nearly all. Details are in `docs/performance/2026-12-05-batch-time-limit.md`. With a horizon of fixed length that moves on at every step, the quadrotor and the truck still have their failed and slow replans, on the same robot and step with both solvers, so they come from the replans after a disturbance and not from a shrinking horizon. Details are in `docs/performance/2026-12-06-batch-receding-horizon.md`. Warm starts now refine their linear steps further and give a try that is converging its last iterations (`docs/performance/2026-12-18-batch-warm-chain.md`). In a loop that replans, set `Options::attempts` to 1 (Python: `attempts=1`): a replan that fails from the last plan seldom succeeds from the cold second start, which takes about as long again. With that, `smf_batch` is faster than IPOPT with smf in all ten loops of the quadrotor, the truck and the drones, by 2.0x as a geometric mean (1.18x to 3.3x), and fails as many replans as with two starts except in the shrinking loops: the truck 13 and 9 of 400 instead of 5 and 4 (IPOPT 5 and 6), the quadrotor at N = 100 one more. Details are in `docs/performance/2026-12-18-batch-loop-attempts.md`.

What to know before using it:

- The problems need the same functions, the same sparsity and the same kinds of bounds. Parameters, bound values and starting points can differ.
- It factors without pivoting and keeps every number once per lane. That suits sparse problems with up to some thousands of unknowns, not large ones with big dense fronts.
- The cache limits how far it scales with the number of threads. The library therefore chooses the lanes per thread from the thread's share of the last-level cache (`Options::lanes` sets them).
- On x86-64 with GCC or Clang (clang-cl too), the library holds the solver for SSE2, AVX2 and AVX-512 and uses the widest the processor runs, so a build for a baseline (`SMF_MARCH=none`, as in most of the packages, or `x86-64-v3`) still gets 8 lanes on AVX-512. `smf::batch::instruction_set()` names the choice; the environment variable `SMF_BATCH_ISA` (`sse2`, `avx2` or `avx512`) lowers it. AVX2 and AVX-512 give the same results for the same number of lanes; SSE2 has no fused multiply-add, so its results differ in the last bits. With `SMF_MARCH=native`, or with MSVC's `cl`, the solver is compiled for the build's instruction set only (`SMF_BATCH_DISPATCH=OFF`).
- `Options::race` (on by default) lets lanes that run out of work restart slow problems from a slightly shifted point. With `race = false` and a fixed number of `lanes`, every result is the same bit for bit, whatever the batch and the number of threads.

## From Python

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

The wheels on PyPI contain it since 0.3.0. It needs NumPy, and CasADi to compile the blocks; the extra `batch` brings both (`pip install "smf-solver[batch]>=0.3.1"`). From a source tree, install it with `pip install "./packaging/python[batch]"`, or set `SMF_LIB_DIR` to a build of smf with `-DSMF_BUILD_BATCH=ON`. `packaging/python/README.md` has a complete example.
