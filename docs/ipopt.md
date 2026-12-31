# Using smf from IPOPT, cyipopt, CasADi, and Julia

- **Native `linear_solver=smf` (recommended):** [`tools/ipopt/smf-linear-solver/`](../tools/ipopt/smf-linear-solver/) provides `IpSmfSolverInterface` and a patch for IPOPT 3.14.19 / 3.14.20 backed by `libsmf_c` (`pkg-config smf-solver`). It supports both compile-time linking (`IPOPT_HAS_SMF`, making `smf` a built-in default solver) and runtime loading via `smflib`, works cleanly alongside full CoinHSL (no `hsllib` conflict), initializes `numneg_` properly (immune to `coin-or/Ipopt#870`), and credits `smf` in IPOPT logs.
- **Stock IPOPT drop-in (`ma97` shim):** Point IPOPT's `hsllib` option at `libsmf_ma97` (`smf_ma97.dll` on Windows) with `linear_solver ma97`. Note that stock IPOPT 3.14.19 / 3.14.20's `Ma97SolverInterface` has an uninitialized `numneg_` bug affecting both HSL MA97 and the shim; see [`ipopt-ma97-interface-numneg.md`](ipopt-ma97-interface-numneg.md).
- **Packaging & benchmark kits:** Ready-to-use recipes live under [`packaging/conda-forge/`](../packaging/conda-forge/) (`libsmf` + `ipopt-feedstock`), [`packaging/ipopt_jll/`](../packaging/ipopt_jll/) (`smf_jll` / `Ipopt_jll` BinaryBuilder), [`packaging/python/`](../packaging/python/) (`smf-solver` for `cyipopt` and `CasADi`), and [`packaging/mittelmann/`](../packaging/mittelmann/) (one-command reproducible Linux IPOPT 3.14.20 + ASL + `smf v0.2.3` AMPL-NLP build & run kit).

## The stock IPOPT drop-in in detail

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
| `SMF_PIVOT_SEARCH` | `off`: take the first pivot that passes IPOPT's threshold, as smf did up to 0.3.5. By default smf looks for a better one in the same block when that pivot is weak, in the factorizations where IPOPT's own check does not cover it, see below. `always`: in all of them |
| `SMF_SLACK_ELIM=on` | Slack-pair elimination, see below |
| `SMF_IPM_SCALAR=1` | Shifted scalar factorization for small, very sparse problems, see below |
| `SMF_IPM_REFINE` | Refined solves, see below. Default `matching`: when IPOPT does not refine them (`fast_step_computation=yes`), and only under an extreme MC64 scale; `auto`: the same for all solves; `on`: always; `off`: never |
| `SMF_IPM_RESCALE` | `off`: no extra scaling when pivoting breaks down, see below. On by default |
| `SMF_IPM_REORDER` | `off`: keep the first ordering when delayed pivots multiply the work, see below. On by default |
| `SMF_KERNEL_ISA=baseline` | Packages for every x86-64 processor: do not use the AVX2 kernels ([building.md](building.md), `SMF_KERNEL_DISPATCH`) |
| `SMF_PLUGIN_STATS=1` | Call statistics on stderr (`2`: one line per factorization) |
| `SMF_PLUGIN_CASCADE_STOP` | A factorization whose delayed pivots would take its work past this many times the work without them (and past 1e11) stops and is reported to IPOPT as singular, so IPOPT shifts the matrix. Default 32; `off`: never stop |
| `SMF_ANALYSIS_CACHE=0` | No analysis cache, see below (`k`: keep at most `k` analyses; default 4) |
| `SMF_ANALYSIS_CACHE_MB` | Memory the analysis cache may keep, in MiB (default 256) |

If IPOPT or smf uses a multi-threaded OpenBLAS (Ubuntu's `libopenblas-pthread`, for example), also set `OPENBLAS_NUM_THREADS=1`. smf splits the work on its own threads. OpenBLAS's idle threads keep spinning for a while after each use and take cores from them, which can make 8 threads slower than 1 on small problems. smf never raises OpenBLAS's thread count above your setting. The PyPI wheels for Linux ship a single-threaded OpenBLAS inside and do not need this for smf itself.

IPOPT's `ma97_*` options (ordering, scaling, pivot threshold) reach smf as they would reach MA97.

## IPOPT with the full HSL library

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

If you want both the full HSL and smf in one IPOPT, patch IPOPT with the native interface ([`tools/ipopt/smf-linear-solver/`](../tools/ipopt/smf-linear-solver/)): it does not go through `hsllib`. To stay on an unpatched IPOPT, build CoinHSL for IPOPT with MA27 only (remove the other solvers' directories from the CoinHSL source before building it) and link IPOPT against that. MA27 is then built in, the plugin loads through `hsllib`, and the real HSL MA97 can still be used by pointing `hsllib` at a separately built full `libcoinhsl`. That is the setup this project's Linux comparison of smf, MA27 and HSL MA97 ran on. From IPOPT's source, leaving out any one HSL solver should be enough to keep `hsllib`; only the MA27-only build was tested.

## IPOPT without its step check (`fast_step_computation=yes`)

By default IPOPT checks each step against its linear system and refines it. When that does not reach the tolerance, it asks the linear solver for a more careful factorization. With `fast_step_computation=yes` (AeroSandbox sets it, for example) IPOPT does neither, and an inaccurate step goes unnoticed.

In one case this can end a whole solve, and there the plugin refines by default. When many pivots are delayed, IPOPT asks the linear solver for MC64 scaling and keeps the scale for later factorizations. On a problem whose KKT entries span many orders of magnitude, a factor that is accurate for the scaled matrix can give steps that are wrong for the original one, and IPOPT then ends with `Restoration_Failed`, for example. Once a scale factor is below 1.5e-8 (the square root of the machine precision), the plugin checks each solve and refines it when it misses the tolerance (1e-10), unless it has seen that IPOPT does so. All other solves are left as they are, at no cost. `SMF_IPM_REFINE=off` turns it off. [Test results](performance/2026-12-31-mc64-solves.md).

With `SMF_IPM_REFINE=auto` the plugin does this for all solves: it refines every solve to the same tolerance (1e-10), and when a refinement stalls it raises the pivot threshold to 1e-6 with equilibration scaling for the rest of the solve. It finds out from the first few factorizations whether IPOPT refines, and if so it stops.

`auto` is not the default, because on most problems it costs more time than it saves. On a minimum-time quadcopter flip with 5,000 points it halved the iterations of smf 0.3.5, at about the same total time. Since 0.3.6 the search for better pivots (next section) does that without it, and the refinement only adds time there. See [the results](performance/2026-12-28-refined-solves.md).

## Weak pivots

At IPOPT's pivot threshold (1e-8) a factorization may take a pivot that costs many digits although a far better one is in the same block. smf then looks for the better one. That search takes time (about 1.2x per factorization on 12 problems at 1 thread), and in most solves IPOPT finds out by itself that a step is inaccurate. So the plugin searches only

- in the first factorizations of a solve, until it has seen that IPOPT refines its steps (usually three). With `fast_step_computation=yes` IPOPT does not, and the search stays on;
- in the factorization after one that IPOPT refused, for its inertia for example;
- in all later ones once IPOPT raised the pivot threshold;
- in all of them once the plugin has changed the ordering because of delayed pivots (see below). The new ordering puts a variable and its constraint next to each other, and IPOPT's threshold then accepts the variable's tiny diagonal entry as a pivot, although the pair is far better.

IPOPT raises the threshold up to `ma97_umax` (1e-4). If you set `ma97_u` to that value, or `ma97_umax` down to `ma97_u`, IPOPT cannot raise it, and a step that it cannot refine does not bring the search back. Use `SMF_PIVOT_SEARCH=always` then.

`SMF_PIVOT_SEARCH=always` searches in every factorization, `off` in none.

## Slow factorizations and "Singular system, estimated rank 0"

On a badly scaled system, very many pivots can fail the threshold test. The factorization then takes seconds, and the plugin stops it and reports the matrix as singular. Two rules avoid most of this, whatever `SMF_IPM_REFINE` says:

- When IPOPT raises the pivot threshold (after a refinement that failed, for example), the plugin adds equilibration scaling.
- A factorization that is stopped is tried once more with that scaling before it is reported as singular. If that works, the rest of the solve keeps the scaling.

`SMF_IPM_RESCALE=off` turns both off. Try it when a problem needs many more iterations than with smf 0.3.5 ([test results](performance/2026-12-28-refined-solves.md)).

There is a milder form of the same trouble: the factorizations succeed, but delayed pivots make them several times as much work as the analysis predicted. It can cost accuracy too. When that is so on average (at least twice the predicted flops) and in the last factorization (at least four times the predicted work), the plugin analyses the matrix once more with an ordering that keeps matched pivot pairs together, and switches to it if it is cheaper than the factorizations so far. On the control problem `cont5_2_4_l` this takes IPOPT from 20 s to 4.4 s (1 thread, medians of 4 runs), and from 19 iterations to 14: with the first ordering some factorizations there count one to four negative eigenvalues too many, and IPOPT regularizes for nothing. Where the delays end by themselves after a few factorizations it saves little, and with 8 threads the new ordering can then be the slower one: 5 to 9% more factorization time on `ex4_2_160`. `SMF_IPM_REORDER=off` turns it off.

This section and the one above apply to the MA97 plugin, not to the native interface (`linear_solver=smf`).

## Run-to-run differences

Stock IPOPT (3.14.19 and its master branch) has a bug in its MA97 interface: at the start of a solve it can read an uninitialised value and then pick its strategy by chance, so the same problem can take a different number of iterations from one run to the next. It affects HSL MA97 and the plugin alike; the native interface does not go through that code. [`ipopt-ma97-interface-numneg.md`](ipopt-ma97-interface-numneg.md) has the details and a two-line patch for IPOPT.

Two machines with different CPUs can also take different paths, even with one thread. OpenBLAS picks its kernels by CPU type, they round differently, and on a nonconvex problem that is enough for another path. To compare runs across CPUs, set the same kernels on all of them before the program starts:

```bash
export OPENBLAS_CORETYPE=Zen
```

If the model itself uses NumPy, turn off its AVX-512 code too:

```bash
export NPY_DISABLE_CPU_FEATURES=X86_V4
```

A user found this on AMD EPYC 7J13 and 9J14 ([#143](https://github.com/danlil240/smf-solver/issues/143)). With the first setting, 4 starts of the flip above took the same path on both. A model with a neural network evaluated in NumPy needed the second one as well (1 start checked). Both settings keep AVX-512 code from being used, so they can cost speed. Use them for comparisons, not by default. In a package for every x86-64 processor (conda-forge, Julia) smf's own kernels also depend on the CPU, but only on whether it has AVX2 and FMA; `SMF_KERNEL_ISA=baseline` gives all CPUs the same ones.
