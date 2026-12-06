# A zero Hessian after restoration, and a factorization that does not fit in memory

Date: 2026-12-06
Code: the IPOPT plugin `libsmf_ma97` of v0.3.0 (main fd5f29f; the change rebased on v0.3.1), IPOPT 3.14.20, `bench_replay` on KKT matrices dumped with `SMF_KKT_DUMP_DIR`
Machine: i9-12900K, 8 threads (some replays on 1), every run under a memory limit of 8-12 GB

## Summary

With `neg_curv_test_tol=1e-12`, IPOPT with smf ran out of memory on dirichlet_120 (killed at about 29.5 GB) and lane_emden_120, and stalled on henon_120. The cause is not a leak. It is one KKT matrix:

- These problems have a linear objective and no bounds on the variables. When IPOPT returns from its restoration phase it sets the constraint multipliers to zero (`constr_mult_reset_threshold` = 0). The Hessian of the Lagrangian is then exactly zero, and with no bounds the diagonal of the x block is zero too.
- The KKT matrix is then `[0 0 Jᵀ; 0 Σ −I; J −I 0]`. For dirichlet_120 it has 54,363 rows and, with 241 constraints, rank at most 723. No front can accept an x pivot, all of them are delayed to the root, and the root front heads for 54k by 54k (about 23 GB of doubles).
- MA57 and MA97 delay the same columns. Replayed under a 10 GB limit, both passed it (MA57 after 3.5 minutes, MA97 after 3 seconds). In the full runs MA57 met such a matrix too, when IPOPT left restoration, and finished it: its factor storage grew to 2.0e9 reals on dirichlet_120 and 1.8e9 on lane_emden_120 (about 16 and 14 GB). It got through because nothing limited its memory and 16 GB was free; smf on 8 threads reached 29.5 GB and was killed.

The fix, in the plugin only: a factorization stops, without a factor, before the front work passes 32 times the work it would have without delays, and never below 1e11 (a dense front of about 4,600 rows). The plugin reports this as singular (flag 7). IPOPT then does what it does for any singular matrix: it first adds the constraint shift δ_c, which leaves the x block zero, so the factorization stops a second time; then it adds the Hessian shift δ_w. With δ_w > 0 the matrix factors with no delays (on henon_120, 0.016 s after two stops of 0.11 and 0.07 s).

With the fix, the three runs with `neg_curv_test_tol=1e-12` (8 threads, 600 s limit, 12 GB memory limit):

| | before | stops | peak memory | end |
|---|---|---:|---:|---|
| dirichlet_120 | killed at about 29.5 GB | 6 | 3.4 GB | time limit, 1,197 iterations |
| lane_emden_120 | killed | 2 | 3.0 GB | time limit, 1,705 iterations |
| henon_120 | no progress for 9 minutes | 4 | 1.6 GB | time limit, 2,063 iterations |

The stops come in pairs (above), and after each pair IPOPT goes on with δ_w > 0. None of the three converges in 600 s, and neither does MA57 with this option (dirichlet_120: time limit after 264 iterations; lane_emden_120: after 136 iterations and 946 s). Most of the iterations are in IPOPT's restoration phase (523, 1,580 and 1,511). That is how IPOPT does with this option on these problems, not a property of the linear solver. With the default `neg_curv_test_tol` all three solve, and no factorization comes near the limit (below).

Replayed alone with the final code, factor 243 of dirichlet_120 now stops and is reported singular after 3.6 s in 0.68 GB on one thread, and after 5.0 s in 1.9 GB on eight. (The three full runs above used a build from before the last edits, which reset `Info::cascade_stop` in all paths and check the status with it in the plugin; the stop itself is the same.)

## The matrix

The dump (243 factorizations, n = 54,363, 422,675 nonzeros) of the run on dirichlet_120 shows:

- factors 241 and 242 (restoration iterations 142r-144r): a nonzero x diagonal, no delays, 17.7 million entries in L, 1.0e10 flops, 0.05-0.09 s each;
- factor 243 (the first after restoration): all 53,881 diagonal entries of the x block and all 206,311 entries below it are exactly zero. The Jacobian has 161,760 nonzeros (largest 99.5), the slack diagonal Σ ranges from 1.76e-6 to 74.2, and the y diagonal is −0.

Replayed alone, factor 243 passes 8 GB after 11 s on 8 threads and 21 s on one. A trace of the fronts shows them accept no pivots and pass every column up. Near the root a front of 5,593 rows carries 4,535 delayed columns; its parent has 8,014 rows, 6,664 of them delayed, and accepts 723 (the rank). The largest number of delayed columns seen in one front was 10,813, and the root was still to come.

lane_emden_120 has the same structure. henon_120 has 32k rows: its root front (about 8 GB) fits, but its O(n³) factorization with a search for pivots takes long enough to look like a stall.

## What else was tried

- smf's static pivoting (`--ipm-static fallback`) finishes the same matrix in 0.84 GB, but takes 254 s: it reports the matrix singular (52,599 static pivots) and spends 103 s on one front of 4,529 rows, because its search for a static pivot is O(eligible² × front) and runs at 0.3 GFLOP/s. That search is a separate problem.
- The rule of #75 (honour the matching after a cascade of 16 times the delay-free work) does not help: here the matching cannot create pivots that the matrix does not have.

## Choosing the limit

The limit is on the work of the fronts, checked before each front is assembled, so the front that would pass it is never allocated. Two numbers are needed: a ratio to the delay-free work, and a floor in absolute work so that small matrices with a large ratio but a small cost are left alone.

On factor 243 (delay-free front work about 1e10), with a floor of 1e10:

| ratio | 1 thread: RSS, time | 8 threads: RSS, time |
|---:|---|---|
| 64 | 0.68 GB, 3.6 s | 2.0 GB, 14.8 s |
| 256 | 5.2 GB, 34.6 s | 8.0 GB, 22.8 s |
| 1000, 4000 | over 10 GB | over 10 GB |

On the 53 problems of the NLP board (8 PGLib, 45 Mittelmann, default IPOPT options, no limit), the largest ratios of front work to delay-free work were 138 (qcqp1000-2c, 2 factorizations over 16), 27 (qcqp1500-1c), 24 (cont5_2_4_l, 13 over 16) and 21 (rocket_12800); every other problem stayed below 10. In absolute front work the largest were 4.8e10 (qcqp1000-2c), 3.2e10 (qcqp1500-1c) and 1.9e10 (cont5_2_4_l). These cascades end in a factor and IPOPT solves the problems, so the limit must let them through.

A ratio of 32 with a floor of 1e11 does: every factorization of the board stays under its limit, by twice or more. On factor 243 the limit is about 3.2e11. Run again with the limit on, the four problems with the largest ratios solve with no stop and the same results (qcqp1000-2c, qcqp1500-1c and rocket_12800 in the same iterations). cont5_2_4_l takes a different number of iterations from one run to the next on 8 threads, with or without the limit: 16, 17 and 17 with it, 12, 16 and 20 without it, and 19 and 20 with v0.3.0; no run stops.

## The change

- `Control::cascade_stop_ratio` (off by default, −1) and `Control::cascade_stop_min_work` (1e11). When on, an indefinite factorization stops once its front work would pass max(ratio × delay-free work, min work), returns `FactorStatus::MaxPivotDelays` and sets `Info::cascade_stop` = 1. There is no factor, and a solve is refused.
- The work test in `process_front` moved before the front's buffers grow.
- `IpmSession` reports such a stop as singular instead of as a success.
- The IPOPT plugin turns the limit on with a ratio of 32 and reports a stop as flag 7 (singular), with no inertia. `SMF_PLUGIN_CASCADE_STOP` sets the ratio (`off` turns it off) and `SMF_PLUGIN_CASCADE_STOP_MIN_WORK` the floor.
- The library default does not change: outside the plugin a factorization still runs to the end.

A test (`Ma97PluginRuntime.ZeroHessianCascadeStopsAsSingular`) builds a smaller KKT of the same form (a 64 × 64 grid of 4,096 variables, 8 constraints and their slacks, 4,112 rows) and checks that with H = 0 the plugin reports flag 7 and refuses a solve, and that with the Laplacian or with δ_w = 1e-4 it factors without delays and the inertia is right. Without the limit the zero-Hessian case factors into a root of 4,107 rows of rank 622 and the test fails.

## Left open

- The limit bounds the factorization by work, and the memory follows the work only loosely: a matrix whose delay-free factorization is itself large can still use much memory before the limit is reached.
- The search for static pivots is O(eligible² × front) (above). Making it linear would make `--ipm-static` usable on such matrices.
- The limit was chosen on the board with default IPOPT options. The board was not run with `neg_curv_test_tol=1e-12`, so other problems may stop there.
- A stop counts as a delay cascade for the rule of #75: the next MC64 request of IPOPT is honoured. With `SMF_PLUGIN_MC64=never`, qcqp1500-1c used to run through a cascade of about 6e11 front work (497 times the delay-free work, 3.5 GB); by the numbers of that replay it would now stop (not run).
- IPOPT might not build this matrix with `constr_mult_reset_threshold` > 0, which keeps its least-squares multipliers after restoration when they are small enough. That was not tried.
