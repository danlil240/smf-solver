# Keeping the analysis between IPOPT solves of one structure

Date: 2026-12-05
Code: `smf::IpmSessionCache` (`solver/include/smf/ipm_session_cache.hpp`), `IpmSession::restart`, used by the MA97 plugin (`libsmf_ma97`) and the C API (`smf_ipm_*`, behind IPOPT's native `linear_solver=smf`)
Machines: Ryzen 9 9950X3D (Windows, MKL, AVX-512) and i9-12900K (Ubuntu, OpenBLAS, AVX2)

## Summary

A robot that replans calls IPOPT again and again on problems of one structure. IPOPT makes a new linear solver for every solve, so smf analysed every problem anew: it built the pattern, ran the matching trial and the ordering, and set up the symbolic factorization and the workspaces of every replan. On 14 sets of warm-started replans of four robot planners, one core, this set-up was 5% to 14% of a replan's time.

smf now keeps the analysis of a solve that IPOPT frees, and a later solve of the same pattern with the same settings takes it instead of analysing. On the same replans, one core, 48 replans per set, three rounds:

| | Replan time with the cache ÷ without (geometric mean over 14 sets) | Range over the sets |
|---|---:|---:|
| i9-12900K | 0.918 | 0.836 to 0.954 |
| Ryzen 9 9950X3D | 0.899 | 0.832 to 0.955 |

Every set became faster on both machines, and every replan was solved, with and without the cache. On the 12900K every replan took the same iterations to the same objective. On the Ryzen one replan of 672 took 6 iterations instead of 7, and one objective differed in the twelfth digit; why is explained below.

The cache is on by default. `SMF_ANALYSIS_CACHE=0` turns it off.

## Where the time went

IPOPT passes no values when it analyses (`ma97_analyse_d` with `val = NULL`), so smf defers the analysis into the first factorization, where the values are known: it needs them for the matching trial, the ordering choice and the saddle-point structure. For each IPOPT solve, the plugin then does:

1. `ma97_analyse_d`: sort and check the pattern (the caller's arrays to smf's lower CSC, with a map for duplicate entries).
2. The first `ma97_factor_d`: the analysis (matching trial, ordering, symbolic factorization), and a first factorization that allocates the factor and the workspaces.
3. `ma97_finalise_d`: free all of it.

With timers around these steps (`SMF_PLUGIN_STATS=1`; 12900K, best `mu_init` of each set), the analysis, the first factorization's excess over a later one, and the calls before and after came to this share of a replan:

| Set | Share | Set | Share |
|---|---:|---|---:|
| car, N = 100 | 12.4% | quadrotor advance, N = 100 | 5.4% |
| car, N = 50 | 12.7% | quadrotor state, N = 100 | 6.9% |
| drone advance, N = 100 | 8.1% | quadrotor advance, N = 50 | 6.5% |
| drone state, N = 100 | 8.3% | quadrotor state, N = 50 | 11.6% |
| drone advance, N = 50 | 7.6% | truck advance, N = 100 | 8.8% |
| drone state, N = 50 | 8.2% | truck state, N = 100 | 12.8% |
| | | truck advance, N = 50 | 7.3% |
| | | truck state, N = 50 | 13.8% |

The replans are those of `2026-12-05-batch-warm-start.md`: warm-started IPOPT with `SMF_SLACK_ELIM=auto`, and `SMF_IPM_SCALAR=1` for the car and the drones. The truck's analysis is the largest part (its slack plan); for the car and the drones it is the first factorization, which also analyses the scalar path.

The measured gains are somewhat larger than these shares on some sets (truck state, N = 50: 16% against 14%). The timers do not see everything a fresh analysis costs, for example the page faults of new workspaces in the later factorizations.

## What is kept and what starts again

`IpmSession::restart` keeps what depends on the pattern:

- the ordering, the elimination tree and the symbolic factorization;
- the slack-elimination plan;
- the scalar path's analysis (its ordering and symbolic structure).

It starts everything else from scratch, as a new session would:

- the numeric factorization, the scaling, the inertia expected from earlier factorizations, the regularization history;
- scale-on-delay and the other factorization-to-factorization state;
- the scalar path's row classification and its failure count;
- the statistics.

While a session waits in the cache, its factor and workspaces are freed; only the analysis is kept. The first factorization of a reused session makes the same scaling decision as that of a fresh session, which at that point has no analysis yet.

## When an analysis is reused

A solve takes a cached analysis only if all of these hold:

- Its analysis call has no values, as IPOPT's has. An analysis made from the caller's values is never cached.
- The caller's pattern is the same: the dimension, and the column pointers and row indices compared in full, so a pattern that differs in one entry analyses itself. Duplicate entries are kept as they came.
- The settings of the analysis call are the same: the MA97 control block (`ma97_*` options), the array base, or, through the C API, the `smf_ipm_control_t` settings the analysis depends on.
- The first factorization has the same settings (matrix type, the scaling IPOPT asks for, a caller's scale vector or not) and the same set of zero diagonal entries as the one the analysis was made with. If not, that factorization analyses again, with its own values.

The kept analysis was made from an earlier problem's values. Its value-dependent choices, whether to use the matching and which ordering to take, are that problem's. For the replans, whose values change little from one problem to the next, this changed one iteration count of 672 on the Ryzen (MKL) and none on the 12900K (OpenBLAS): a different but equally valid analysis gives other rounding, and IPOPT can then take another path. Applications that solve very different problems on one pattern can turn the cache off.

## Memory and threads

The cache keeps at most 4 analyses and at most 256 MiB, by `IpmSession::memory_bytes()`, an estimate of the analysis and the session's own arrays. The least recently used goes first, and an analysis larger than the whole budget is not kept. One kept analysis of the planners with N = 100 is 5 MiB (car, quadrotor) to 13 MiB (truck). `SMF_ANALYSIS_CACHE=k` keeps up to `k` analyses (0: off) and `SMF_ANALYSIS_CACHE_MB=m` up to `m` MiB.

A solve takes its analysis out of the cache, so concurrent IPOPT instances in one process never share one. The cache's list is guarded by a mutex; restarting and freeing sessions happen outside it.

The MA97 plugin keeps itself loaded for the life of the process, so its cache lives as long. `libsmf_c` does the same once the cache is on: IPOPT's `smflib` option loads it per solve and unloads it after each. With `SMF_PLUGIN_UNLOAD=1`, where the plugin unloads after each solve, the cache is off. The cache is never destroyed: analyses in it at process exit are left to the operating system.

## Other IPOPT runs

The cache must not slow down solves that never reuse an analysis. On 8 PGLib cases and 31 Mittelmann problems (12900K, one thread, IPOPT 3.14.20 through the MA97 plugin, three runs of each, cache off and on alternating):

- All 39 problems were solved with the same iterations and the same objectives, cache off and on.
- IPOPT's own time (`OverallAlgorithm`, the best of three runs) with the cache ÷ without: 1.006 as a geometric mean (Mittelmann 1.006, PGLib 1.007), from 0.940 to 1.061 per problem.
- The four problems above 1.03 ran again ten times each, alternating: 0.996 to 1.000 (geometric mean 0.998). The spread of the first runs was noise.

No problem analysed a pattern twice in its process. IPOPT reduces the systems of its restoration phase to those of the original problem and solves them with the same linear solver, so even problems with restoration phases had one analysis. These runs therefore measure only the cache's bookkeeping: a copy of the pattern per analysis and the release of the session at the end.

## Tests

- `IpmSession.RestartKeepsTheAnalysis`, `RestartOnReplayMatchesAFreshAnalysis` (recorded IPOPT systems of an AC-OPF and a PDE-control problem), `RestartKeepsTheScalarAnalysis`, `ReleaseWorkspacesKeepsTheAnalysis`: after a restart the session factors and solves bit for bit as a fresh session analysed from the same values.
- `IpmSessionCache.*`: a different dimension, row index or setting is never taken, an analysis is taken once, unfinished and empty sessions are not kept, least-recently-used eviction, the memory bound, the first-factorization settings, the zero-diagonal signature, and four threads taking and returning sessions (clean under ThreadSanitizer).
- `CApiTest.IpmSessionReusesTheAnalysisOfAFreedSession` and `Ma97PluginRuntime.RepeatedSolvesOfOnePatternAndAnother`: repeated solves of one pattern and of another with the same counts through the C API and the plugin, each with the right inertia and solution.
- The full suite passes on Ubuntu (GCC 15), and the cache tests and the C API tests under AddressSanitizer.

## How it was measured

Replans: `bench_batch_planners <set>.bin --solver ipopt --hsllib <plugin> --count 48 --warm --ipopt-mu <best of four for the set>`, one core, `SMF_SLACK_ELIM=auto`, `SMF_IPM_SCALAR=1` for the car and the drones, one plugin binary with `SMF_ANALYSIS_CACHE=0` and without, alternating per set, three rounds; the table gives the ratio of the medians. Windows: MSVC 17.14, MKL sequential, AVX-512. Ubuntu: GCC 15, OpenBLAS, `-march=x86-64-v3`.
