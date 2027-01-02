# Opt-in modes, the accuracy check and the analysis cache

## Fast mode (opt-in static pivoting)

The default is threshold pivoting (`smf::Pivoting::Threshold`): delayed pivots, the scale-on-delay rescue and exact inertia. That default is the accurate mode, and every number in [benchmarks.md](benchmarks.md) is measured with it.

smf also has an opt-in fast mode, `smf::Pivoting::Static`. It does PARDISO-like static pivoting: no pivot is ever delayed, and a pivot smaller than 1e-8 × max|A| is raised to that value (a perturbed pivot). It can be much faster where threshold pivoting cascades delays. On the pde_control KKT systems at 8 threads it takes 0.82-0.89 of PARDISO's time. It gives up guarantees to get there:

- **Accuracy is not guaranteed on hard indefinite systems.** With perturbed pivots the factor is of a perturbed matrix, and pivot growth is not bounded, so a solve can miss the accuracy gate even after refinement. Badly scaled KKT systems (OPF, COPS-like) can come out inaccurate where the default succeeds. A singular matrix is not reported as singular for its raised zero pivots: the factor succeeds, and only `Info::inertia_exact == false` (with `Info::static_pivots > 0`) tells you.
- **The reported inertia is that of the perturbed matrix** when any pivot was perturbed (`Info::inertia_exact` is then false). Each raised pivot counts by the sign of its perturbed value, and one raised from an exact zero counts as positive, as PARDISO counts it, so a KKT system with zero diagonal entries is not reported singular for them. That can mislead an interior-point method's inertia correction. The IPOPT plugin keeps its guard in fast mode: a factor with a perturbed pivot is reported to IPOPT as singular (MA97 flag 7), so IPOPT regularizes and refactors. On a KKT system that static pivoting keeps perturbing whatever the regularization, IPOPT can then raise the regularization until it gives up, so in fast mode an inaccurate factor can become a failed IPOPT solve.
- **The delay and scale-on-delay rescue is disabled.** There are no delays to rescue.
- **Solves are refined when a pivot was forced.** Each static factor sets `FactorKeep::static_path`. If it forced or perturbed any pivot (`pivot_growth > 0` or `static_pivots > 0`), full solves through `Solver::factor_solve`, `IpmSession`, the C API and the plugin are refined to a componentwise backward error of 1e-10 (`Control::refine_omega_target`). A static factor that forced no pivot is a plain threshold factorization and gets only the accuracy check below. After a plain `Solver::factor` and `Solver::solve`, call `smf::refine()` when `smf::refinement_advised(fkeep)` is true. (A forced step on high pivot growth, `Control::refine_growth_threshold`, is opt-in and off by default.)

**Where to use it:** fast mode helps on systems where threshold pivoting cascades delays but static pivoting perturbs few or no pivots, such as pde_control-like PDE-constrained KKT systems. It does not help on PGLib OPF, COPS and other KKT systems with zero diagonal blocks: there it often comes out inaccurate or reports the wrong inertia. Use the default threshold mode for those.

How to turn it on:

| Interface | Setting |
|---|---|
| C++ | `ctrl.pivoting = smf::Pivoting::Static;` |
| C API | `smf_set_pivoting(analysis, SMF_PIVOTING_STATIC);` before `smf_factor()` |
| IPOPT plugin | environment `SMF_PIVOTING=static`, read once per process (`threshold` or unset: the default) |
| Benchmark harness | `SMF_PIVOTING=static` (or `SMF_BENCH_PIVOTING`) on every track |

Apart from switches for tests and traces, the library itself reads one environment variable, `SMF_KERNEL_ISA` ([building.md](building.md)). The others are for the plugin and the harness. Fast-mode benchmark results are reported apart from the headline numbers.

## Accuracy check of full solves

A full solve through `Solver::factor_solve` or the C API's `smf_solve(SMF_SOLVE_FULL)` is checked: one pass over the matrix gives the normwise and componentwise backward errors of every right-hand side's solution. A solution that misses normwise 1e-10 or componentwise 1e-8 is refined with the same factor; one that meets them is returned bit for bit as the solve left it. With several right-hand sides each is judged on its own, and the ones that miss are refined together. The check costs about one product with the matrix per right-hand side: about 1% of a whole solve with one right-hand side on average, up to 7% on a few matrices. It can double the time of the solve phase itself, which shows with many right-hand sides. The C API keeps a copy of the values in the factor for this, and `smf_solve` copies the right-hand sides (`n * nrhs` doubles) on every checked solve. If there is no memory for the copies or the check, the check is skipped and the solution stands.

A right-hand side that misses costs more: at most `refine_max_steps` (10) further solves, each with another pass over the matrix, and again on every solve that misses. Most misses need one step. Refinement stops early when it makes no progress, for example on a singular matrix with an inconsistent right-hand side, but a factor too poor to correct with can use all 10 steps. The C API returns `SMF_OK` even then, with the best solution found.

With a very sparse right-hand side some rows hold nothing but roundoff, and their componentwise error is near 1 however good the solution is. A solution whose componentwise error is still above 1e-2 after its plain steps is therefore judged with the safeguard of Arioli, Demmel and Duff: a row whose `(|A||x| + |b|)_i` is below `1000 n eps (||A_i||_1 ||x|| + |b_i|)` is compared with `(|A||x|)_i + ||A_i||_1 ||x||` instead. Such a solve usually costs one or two extra steps instead of all ten. `ctrl.check_safeguard = false` turns the safeguard off.

A caller that refines the solutions itself should turn the check off (`smf_set_solve_check(analysis, 0)`), or pass `SMF_SOLVE_FULL_UNCHECKED` for its correction solves. Otherwise every correction is checked and refined as a solution of its own, which made one refinement loop 1.5 times as slow.

`Solver::solve` has no matrix, so it does not check. To check it, keep a copy of the right-hand sides (the solve overwrites them) and call `smf::check_and_refine(*ak, values, fkeep, ctrl, b, x, nrhs, ws)` after it, with the analysis `ak` and the values from `smf::cleaned_values(*ak, A.values, values)`, which sums duplicate entries and drops entries outside the lower triangle. The IPOPT plugin does not check either, because IPOPT refines its solves itself.

| Interface | To turn it off |
|---|---|
| C++ | `ctrl.check_solution = false;` (`factor_solve` then runs `refine()` on every solve, `refinement_max_iters = 0` turns that off too) |
| C API | `smf_set_solve_check(analysis, 0);` before `smf_factor()`, or `SMF_SOLVE_FULL_UNCHECKED` for one `smf_solve()` |
| Benchmark harness | `SMF_BENCH_SOLVE_CHECK=0` |

## Threads in the C API

`smf_analyse()` and everything made from its analysis run on one thread. `smf_analyse_threads(&csc, mtype, num_threads, &analysis)` sets the number of threads for the analysis, its factorizations and their solves. 0 is automatic: `SMF_NUM_THREADS`, else `OMP_NUM_THREADS`, else the number of performance cores. `mtype` is the `SMF_POSDEF` or `SMF_INDEF` that `smf_factor()` will get.

## Opt-in slack-pair elimination

`Control::slack_elimination` (default `Off`) eliminates IPOPT's inequality slack/multiplier pairs as 2x2 blocks before the factorization and factors only the reduced matrix. It runs only at IPOPT's pivot thresholds (`pivot_u <= 1e-6`) with an automatic ordering. A factorization it cannot take, because the guard trips or because of static pivoting or a scale IPOPT keeps, uses the full matrix's own analysis, exactly as without it. Turn it on for trajectory planners and similar problems: many inequality constraints, most of them inactive, solved over hundreds of IPOPT iterations. On a truck-trailer planner (N = 200) it halves IPOPT's wall time, 13.6 s to 6.9 s. Leave it off for short factorization sequences and for problems whose reduced matrix factors no cheaper, such as PGLib AC-OPF, which runs 30-60% slower with it on.

| Interface | Setting |
|---|---|
| C++ | `ctrl.slack_elimination = smf::SlackElimination::On;` (`Auto`: only when pairs are at least `slack_min_share` of the rows) |
| IPOPT plugin | environment `SMF_SLACK_ELIM=on` (or `auto`; `off` or unset: the default), read once per process |
| Benchmark harness | `SMF_SLACK_ELIM=on` on every track (it runs only on the ipopt tracks' thresholds) |

The C API keeps the default threshold `pivot_u = 0.01`, where the elimination never runs.

## Opt-in shifted scalar factorization

`SMF_IPM_SCALAR=1` (in C++, `IpmControl::scalar_shift = 1e-8`; off by default) makes the IPOPT plugin try a scalar LDLᵀ without fronts or pivoting first. It shifts the diagonal by 1e-8, up on primal rows and down on constraint rows, and refines each solution against the unshifted matrix. A pivot breakdown, a refinement that stalls, or an inertia that the multifrontal factorization contradicts falls back to multifrontal. After three such failures the pattern stays multifrontal. The scalar path does not run while slack-pair elimination is active.

Use it together with `SMF_SLACK_ELIM=auto`. On 27 held-out runs of five robotics planners (1 thread, KKT systems of 6k to 73k unknowns), adding it to that setting took IPOPT's total time to 0.83x as a geometric mean, with all runs solved. The gain came from the two planners where slack elimination does not apply (0.66x on each); the other three did not change. With slack elimination off the mean was 0.81x, but one planner (quadrotor in a forest) needed 1.33x the iterations and 1.19x the time. The solutions are less exact than the default's, so IPOPT can take another path and, on nonconvex problems, reach another local solution.

## Refined solves

`IpmControl::refine` (C++; the IPOPT plugin reads it from `SMF_IPM_REFINE=off|matching|auto|on`) makes an `IpmSession` refine its full solves until the residual ratio is at most `refine_tol` (1e-10). The first solve that stalls above it is repeated with a factor of the same values at `pivot_u` of at least `refine_pivot_u` (1e-6) and equilibration scaling, and later factorizations keep both. `Auto` stops after a few factors when the caller refines its solves itself. `Matching` does too, and refines only solves whose factor carries a matching scale with a factor below sqrt(eps), about 1.5e-8 (`ScalingMethod::Matching`, or one passed back with `set_user_scale(scale, scale_amplifies(scale))`); it never raises the threshold. The default is `Off` in the library and `Matching` in the IPOPT plugin. When it helps: [`ipopt.md`](ipopt.md).

`IpmControl::rescue_scaling` (C++; on in the IPOPT plugin unless `SMF_IPM_RESCALE=off`, off in the library) gives a caller that raises `pivot_u` above the first value of a history the equilibration scaling too, and tries a factorization stopped by `cascade_stop_ratio` once more with it. It does not depend on `refine`.

`IpmControl::search_on_demand` (C++; on in the IPOPT plugin unless `SMF_PIVOT_SEARCH=always`, off in the library) keeps the search for better pivots (`pivot_search_growth`) to the factorizations that the caller does not check itself: the first ones, until the caller is seen to refine its solves, the one after a factor the caller did not solve with, all later ones once it raised `pivot_u`, and all on an ordering that `rescue_ordering` adopted. In the IPOPT plugin, `SMF_PIVOT_SEARCH=always` searches in every factorization and `SMF_PIVOT_SEARCH=off` in none (`pivot_search_growth = 0`). More in the [IPOPT guide](ipopt.md#weak-pivots).

`IpmControl::rescue_ordering` (C++; on in the IPOPT plugin unless `SMF_IPM_REORDER=off`, off in the library) lets an `IpmSession` replace the ordering when delayed pivots make it dear. The analysis picks between the fill-reducing and the matching ordering by predicted flops, and a prediction does not see delays. Once a factorization does `rescue_ordering_work` (4) times the predicted work and the average so far is `rescue_ordering_mean` (2) times the predicted flops, the next one is analysed with the matching ordering, which is adopted if its flops are at most `rescue_ordering_flops` (0.8) of that average. If its first factor delays more pivots than before, the old ordering comes back.

`IpmControl::dissect_core` (C++; on in the sessions of the C interface, off in the library and the IPOPT plugin) looks for a cheaper ordering once in a session that runs longer than its analysis planned for. Where the analysis kept AMD, METIS orders what AMD's cheap columns leave (`order_core`), which takes a fraction of the time of ordering the whole matrix. It does so after twice `Control::expected_refactors` factorizations (50 in the C interface) and when that is estimated to cost at most 4 % of them (measured at 1 and 8 threads: mostly up to 6 %, 10 % at worst), and switches if the factor's predicted flops fall to 70 % or less. It tries nothing where another ordering can gain little: under 2000 flops per row, or with more than 70 % of the flops in one dense front. The moment depends on the pattern, the number of factorizations and the thread count (not in deterministic mode), not on a clock, so runs stay reproducible.

## Analysis cache for repeated solves

IPOPT makes a new linear solver for every solve, so an application that solves one problem structure after another, such as a robot that replans, had smf analyse every problem anew. smf now keeps the analysis of a finished solve (at most 4, and at most 256 MiB) and a later solve with the same pattern and settings takes it instead of analysing. This works through the MA97 plugin and through the C API, and so through IPOPT's native `linear_solver=smf`. On 14 sets of warm-started robot replans, one core, it took the replan time to 0.90x (Ryzen 9 9950X3D) and 0.92x (i9-12900K) as geometric means, with every set faster.

The kept analysis was made from an earlier problem's values, so its value-dependent choices (matching, ordering) are that problem's; a first factorization with another set of zero diagonal entries or other scaling settings analyses again. A different analysis can change rounding and so IPOPT's path. `SMF_ANALYSIS_CACHE=0` turns the cache off. Details: [docs/performance/2026-12-05-analysis-cache.md](performance/2026-12-05-analysis-cache.md).
