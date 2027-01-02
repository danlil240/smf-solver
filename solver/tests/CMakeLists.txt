add_executable(test_hello test_hello.cpp)
target_link_libraries(test_hello PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME Smoke.Hello COMMAND test_hello)

add_executable(test_types test_types.cpp)
target_link_libraries(test_types PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME Types COMMAND test_types)

# --- pg:1 test targets ---

add_executable(test_matrix_check test_matrix_check.cpp)
target_link_libraries(test_matrix_check PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME MatrixCheck COMMAND test_matrix_check)

add_executable(test_blas_wrap test_blas_wrap.cpp)
target_link_libraries(test_blas_wrap PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME BlasWrap COMMAND test_blas_wrap)

add_executable(test_arena test_arena.cpp)
target_link_libraries(test_arena PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME Arena COMMAND test_arena)

add_executable(test_cholesky_dense test_cholesky_dense.cpp)
target_link_libraries(test_cholesky_dense PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME CholeskyDense COMMAND test_cholesky_dense)

add_executable(test_ldlt_dense test_ldlt_dense.cpp)
target_link_libraries(test_ldlt_dense PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME LDLTDense COMMAND test_ldlt_dense)

add_executable(test_inertia_dense test_inertia_dense.cpp)
target_link_libraries(test_inertia_dense PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME InertiaDense COMMAND test_inertia_dense)

# --- pg:2 test targets ---

add_executable(test_ordering_amd test_ordering_amd.cpp)
target_link_libraries(test_ordering_amd PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME OrderingAMD COMMAND test_ordering_amd)

add_executable(test_ordering_metis test_ordering_metis.cpp)
target_link_libraries(test_ordering_metis PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME OrderingMETIS COMMAND test_ordering_metis)

add_executable(test_sym_graph test_sym_graph.cpp)
target_link_libraries(test_sym_graph PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME SymGraph COMMAND test_sym_graph)

# --- M2.S1 test target ---

add_executable(test_etree test_etree.cpp)
target_link_libraries(test_etree PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME ETree COMMAND test_etree)

# --- M2.S2 test target ---

add_executable(test_supernode test_supernode.cpp)
target_link_libraries(test_supernode PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME Supernode COMMAND test_supernode)

# --- M2.S3 test target ---

add_executable(test_assembly_tree test_assembly_tree.cpp ../benchmarks/common/validation.cpp)
target_link_libraries(test_assembly_tree PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME AssemblyTree COMMAND test_assembly_tree)

# --- M2.S4 test target ---

add_executable(test_symbolic test_symbolic.cpp)
target_link_libraries(test_symbolic PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME Symbolic COMMAND test_symbolic)

add_executable(test_matching_trial test_matching_trial.cpp)
target_link_libraries(test_matching_trial PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME MatchingTrial COMMAND test_matching_trial)

add_executable(test_auction_matching test_auction_matching.cpp)
target_link_libraries(test_auction_matching PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME AuctionMatching COMMAND test_auction_matching)

add_executable(test_indexed_min_heap test_indexed_min_heap.cpp)
target_link_libraries(test_indexed_min_heap PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME IndexedMinHeap COMMAND test_indexed_min_heap)

add_executable(test_parallel_nd test_parallel_nd.cpp)
target_link_libraries(test_parallel_nd PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME ParallelNd COMMAND test_parallel_nd)

add_executable(test_ordering_core test_ordering_core.cpp)
target_link_libraries(test_ordering_core PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME OrderingCore COMMAND test_ordering_core)

# --- pg:3a test targets ---

add_executable(test_frontal_matrix test_frontal_matrix.cpp)
target_link_libraries(test_frontal_matrix PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME FrontalMatrix COMMAND test_frontal_matrix)

# --- M3.B1 test target ---

add_executable(test_factor_stack test_factor_stack.cpp)
target_link_libraries(test_factor_stack PRIVATE smf GTest::gtest_main)
add_test(NAME FactorStack COMMAND test_factor_stack)

add_executable(test_pivoting test_pivoting.cpp)
target_link_libraries(test_pivoting PRIVATE smf GTest::GTest GTest::Main)
add_test(NAME Pivoting COMMAND test_pivoting)

add_executable(test_factor_posdef test_factor_posdef.cpp)
target_link_libraries(test_factor_posdef PRIVATE smf GTest::gtest_main)
add_test(NAME FactorPosdef COMMAND test_factor_posdef)

add_executable(test_factor_indef test_factor_indef.cpp ../benchmarks/common/validation.cpp)
target_link_libraries(test_factor_indef PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_factor_indef PRIVATE psapi)
endif()
add_test(NAME FactorIndef COMMAND test_factor_indef)

add_executable(test_diagnostics test_diagnostics.cpp)
target_link_libraries(test_diagnostics PRIVATE smf GTest::gtest_main)
add_test(NAME Diagnostics COMMAND test_diagnostics)

add_executable(test_solve_residual test_solve_residual.cpp)
target_link_libraries(test_solve_residual PRIVATE smf GTest::gtest_main)
add_test(NAME SolveResidual COMMAND test_solve_residual)

add_executable(test_solve_forward test_solve_forward.cpp)
target_link_libraries(test_solve_forward PRIVATE smf GTest::gtest_main)
add_test(NAME SolveForward COMMAND test_solve_forward)

add_executable(test_solve_backward test_solve_backward.cpp)
target_link_libraries(test_solve_backward PRIVATE smf GTest::gtest_main)
add_test(NAME SolveBackward COMMAND test_solve_backward)

add_executable(test_solve_diag test_solve_diag.cpp)
target_link_libraries(test_solve_diag PRIVATE smf GTest::gtest_main)
add_test(NAME SolveDiag COMMAND test_solve_diag)

add_executable(test_solve_end_to_end test_solve_end_to_end.cpp)
target_link_libraries(test_solve_end_to_end PRIVATE smf GTest::gtest_main)
add_test(NAME SolveEndToEnd COMMAND test_solve_end_to_end)

add_executable(test_solve_interleaved test_solve_interleaved.cpp)
target_link_libraries(test_solve_interleaved PRIVATE smf GTest::gtest_main)
add_test(NAME SolveInterleaved COMMAND test_solve_interleaved)

# --- M4.S2 test target ---

add_executable(test_factor_solve test_factor_solve.cpp)
target_link_libraries(test_factor_solve PRIVATE smf GTest::gtest_main)
add_test(NAME FactorSolve COMMAND test_factor_solve)

# --- M5.S1 test target ---

add_executable(test_repeated_factor test_repeated_factor.cpp)
target_link_libraries(test_repeated_factor PRIVATE smf GTest::gtest_main)
add_test(NAME RepeatedFactor COMMAND test_repeated_factor)

# --- M5.S2 test target ---

add_executable(test_singular test_singular.cpp)
target_link_libraries(test_singular PRIVATE smf GTest::gtest_main)
add_test(NAME Singular COMMAND test_singular)

# --- Definition-of-done regression tests ---

add_executable(test_dod_regression test_dod_regression.cpp)
target_link_libraries(test_dod_regression PRIVATE smf GTest::gtest_main)
add_test(NAME DodRegression COMMAND test_dod_regression)
set_tests_properties(DodRegression PROPERTIES LABELS "dod_regression")

# --- M7.A1 test target ---

add_executable(test_scaling_equilib test_scaling_equilib.cpp)
target_link_libraries(test_scaling_equilib PRIVATE smf GTest::gtest_main)
add_test(NAME ScalingEquilib COMMAND test_scaling_equilib)


# --- M6.A1 test target ---

add_executable(test_parallel_factor test_parallel_factor.cpp)
target_link_libraries(test_parallel_factor PRIVATE smf GTest::gtest_main)
add_test(NAME ParallelFactor COMMAND test_parallel_factor)

# --- M6.B1 test target ---

add_executable(test_blas_thread_guard test_blas_thread_guard.cpp)
target_link_libraries(test_blas_thread_guard PRIVATE smf GTest::gtest_main)
add_test(NAME BlasThreadGuard COMMAND test_blas_thread_guard)

# --- M6.G1 test target ---

add_executable(test_parallel_determinism test_parallel_determinism.cpp)
target_link_libraries(test_parallel_determinism PRIVATE smf GTest::gtest_main)
# Threaded MKL: the bitwise tests then run against a BLAS that honours its
# thread count (what deterministic mode must pin), and must say so. The
# sequential build cannot exercise that; run the suite in both builds.
if(SMF_USE_MKL AND SMF_MKL_THREADING STREQUAL "intel")
    target_compile_definitions(test_parallel_determinism PRIVATE SMF_EXPECT_THREADED_BLAS=1)
endif()
add_test(NAME ParallelDeterminism COMMAND test_parallel_determinism)
set_tests_properties(ParallelDeterminism PROPERTIES LABELS "determinism")

# --- M8.S1 IPOPT adapter test (gated) ---

if(SMF_BUILD_IPOPT_ADAPTER)
    add_executable(test_ipopt_adapter test_ipopt_adapter.cpp)
    target_link_libraries(test_ipopt_adapter PRIVATE smf GTest::GTest GTest::Main)
    add_test(NAME IpoptAdapter COMMAND test_ipopt_adapter)
endif()

# --- M9.S1 COO input test ---

add_executable(test_coo_input test_coo_input.cpp)
target_link_libraries(test_coo_input PRIVATE smf GTest::gtest_main)
add_test(NAME CooInput COMMAND test_coo_input)

# --- M9.S3 Sparse forward solve test ---

add_executable(test_sparse_fwd_solve test_sparse_fwd_solve.cpp)
target_link_libraries(test_sparse_fwd_solve PRIVATE smf GTest::gtest_main)
add_test(NAME SparseFwdSolve COMMAND test_sparse_fwd_solve)

# --- M10.S1 CHOLMOD comparison tests (gated) ---

if(SMF_BUILD_CHOLMOD_COMPARE AND SMF_HAS_CHOLMOD)
    add_executable(test_cholmod_compare test_cholmod_compare.cpp)
    target_link_libraries(test_cholmod_compare PRIVATE smf GTest::gtest_main CHOLMOD::CHOLMOD)
    target_include_directories(test_cholmod_compare PRIVATE ${CHOLMOD_INCLUDE_DIRS})
    add_test(NAME CholmodCompare COMMAND test_cholmod_compare)
endif()

# --- OCP KKT regression test (always built) ---

add_executable(test_ocp_kkt_regression test_ocp_kkt_regression.cpp)
target_link_libraries(test_ocp_kkt_regression PRIVATE smf GTest::gtest_main)
add_test(NAME OcpKktRegression COMMAND test_ocp_kkt_regression)

# --- M10.S3 Matrix Market reader tests (always built) ---

add_executable(test_suite_sparse_matrix_market test_suite_sparse_matrix_market.cpp)
target_link_libraries(test_suite_sparse_matrix_market PRIVATE smf GTest::gtest_main)
add_test(NAME MatrixMarketTest COMMAND test_suite_sparse_matrix_market)

# --- BugFix.AssemblyTree: 2D Poisson fill-propagation regression test ---

add_executable(test_poisson_2d test_poisson_2d.cpp)
target_link_libraries(test_poisson_2d PRIVATE smf GTest::gtest_main)
add_test(NAME Poisson2D COMMAND test_poisson_2d)

# --- BugFix.IndefFactor: larger indefinite factorization regression tests ---

add_executable(test_indef_larger test_indef_larger.cpp)
target_link_libraries(test_indef_larger PRIVATE smf GTest::gtest_main)
add_test(NAME IndefLarger COMMAND test_indef_larger)

# --- Benchmark validation tests ---

add_executable(test_benchmark_validation
    test_benchmark_validation.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_benchmark_validation PRIVATE smf GTest::gtest_main)
add_test(NAME BenchmarkValidation COMMAND test_benchmark_validation)

# --- Indefinite adversarial & factor identity tests ---

add_executable(test_indef_adversarial
    test_indef_adversarial.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_indef_adversarial PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_indef_adversarial PRIVATE psapi)
endif()
add_test(NAME IndefAdversarial COMMAND test_indef_adversarial)

add_executable(test_factor_identity test_factor_identity.cpp)
target_link_libraries(test_factor_identity PRIVATE smf GTest::gtest_main)
add_test(NAME FactorIdentity COMMAND test_factor_identity)

# --- Delayed pivots and full-front stability tests ---

add_executable(test_delayed_pivots
    test_delayed_pivots.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_delayed_pivots PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_delayed_pivots PRIVATE psapi)
endif()
add_test(NAME DelayedPivots COMMAND test_delayed_pivots)

# --- NumericWorkspace and SolveWorkspace tests ---

add_executable(test_numeric_workspace
    test_numeric_workspace.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_numeric_workspace PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_numeric_workspace PRIVATE psapi)
endif()
add_test(NAME NumericWorkspace COMMAND test_numeric_workspace)

# --- Refinement and symmetric matching tests ---

add_executable(test_refinement
    test_refinement.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_refinement PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_refinement PRIVATE psapi)
endif()
add_test(NAME Refinement COMMAND test_refinement --gtest_filter=Refinement.*)
add_test(NAME Matching COMMAND test_refinement --gtest_filter=Matching.*)
add_test(NAME Scaling COMMAND test_refinement --gtest_filter=Scaling.*)
add_test(NAME StaticPivoting COMMAND test_refinement --gtest_filter=StaticPivoting.*)

add_executable(test_tree_parallel
    test_tree_parallel.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_tree_parallel PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_tree_parallel PRIVATE psapi)
endif()
add_test(NAME TreeParallel COMMAND test_tree_parallel)

# The solve kernels of one front, against plain loops.
add_executable(test_solve_kernels test_solve_kernels.cpp)
target_include_directories(test_solve_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_compile_definitions(test_solve_kernels PRIVATE $<$<BOOL:${SMF_KERNEL_DISPATCH}>:SMF_KERNEL_DISPATCH=1>)
target_link_libraries(test_solve_kernels PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_solve_kernels PRIVATE psapi)
endif()
add_test(NAME SolveKernels COMMAND test_solve_kernels)

# The threaded solve of one right-hand side.
add_executable(test_tree_solve
    test_tree_solve.cpp
    ../benchmarks/common/validation.cpp
)
target_include_directories(test_tree_solve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_compile_definitions(test_tree_solve PRIVATE $<$<BOOL:${SMF_KERNEL_DISPATCH}>:SMF_KERNEL_DISPATCH=1>)
target_link_libraries(test_tree_solve PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_tree_solve PRIVATE psapi)
endif()
add_test(NAME TreeSolve COMMAND test_tree_solve)

# The kernels chosen at run time. Tests of the factor and the solve run a second
# time with the kernels of the baseline; a build that has AVX2 anyway, or not at
# all, holds one version only and ignores the variable.
add_executable(test_kernel_isa test_kernel_isa.cpp)
target_include_directories(test_kernel_isa PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_kernel_isa PRIVATE smf GTest::gtest_main)
add_test(NAME KernelIsa COMMAND test_kernel_isa)
if(SMF_KERNEL_DISPATCH)
    foreach(_test KernelIsa:kernel_isa LDLTDense:ldlt_dense SolveDiag:solve_diag IpmSession:ipm_session)
        string(REPLACE ":" ";" _test "${_test}")
        list(GET _test 0 _name)
        list(GET _test 1 _program)
        add_test(NAME ${_name}_baseline COMMAND test_${_program})
        set_tests_properties(${_name}_baseline PROPERTIES ENVIRONMENT SMF_KERNEL_ISA=baseline)
    endforeach()
endif()

# Top-part scheduler of the subtree-parallel factorization (src/parallel).
add_executable(test_top_scheduler test_top_scheduler.cpp)
target_include_directories(test_top_scheduler PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_top_scheduler PRIVATE smf GTest::gtest_main)
add_test(NAME TopScheduler COMMAND test_top_scheduler)
set_tests_properties(TopScheduler PROPERTIES TIMEOUT 120)

# Column-block assembly of a front (8T engine Part 5).
add_executable(test_front_assembly test_front_assembly.cpp)
target_include_directories(test_front_assembly PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_front_assembly PRIVATE smf GTest::gtest_main)
add_test(NAME FrontAssembly COMMAND test_front_assembly)

# Thread-count model and tree partition of the subtree-parallel factorization.
add_executable(test_thread_plan test_thread_plan.cpp)
target_include_directories(test_thread_plan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_thread_plan PRIVATE smf GTest::gtest_main)
add_test(NAME ThreadPlan COMMAND test_thread_plan)

# Per-thread slices of one reserved range (the factor written in place).
add_executable(test_factor_store test_factor_store.cpp)
target_link_libraries(test_factor_store PRIVATE smf GTest::gtest_main)
add_test(NAME FactorStore COMMAND test_factor_store)
add_executable(test_factor_store_engine test_factor_store_engine.cpp)
target_link_libraries(test_factor_store_engine PRIVATE smf GTest::gtest_main)
add_test(NAME FactorStoreEngine COMMAND test_factor_store_engine)

# A warm refactorization allocates no matrix-sized buffer (replaces the
# global operator new: its own executable).
add_executable(test_refactor_allocations test_refactor_allocations.cpp)
target_link_libraries(test_refactor_allocations PRIVATE smf GTest::gtest_main)
add_test(NAME RefactorAllocations COMMAND test_refactor_allocations)

# A factorization that runs out of memory returns an error (replaces the
# global operator new: its own executable).
add_executable(test_out_of_memory test_out_of_memory.cpp)
target_include_directories(test_out_of_memory PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_compile_definitions(test_out_of_memory PRIVATE $<$<BOOL:${SMF_KERNEL_DISPATCH}>:SMF_KERNEL_DISPATCH=1>)
target_link_libraries(test_out_of_memory PRIVATE smf GTest::gtest_main)
add_test(NAME OutOfMemory COMMAND test_out_of_memory)

# --- IPM mode: engine hooks (max_negative_pivots) ---

add_executable(test_ipm_hooks
    test_ipm_hooks.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_ipm_hooks PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_ipm_hooks PRIVATE psapi)
endif()
add_test(NAME IpmHooks COMMAND test_ipm_hooks)
set_tests_properties(IpmHooks PROPERTIES TIMEOUT 30)

# --- IPM mode: IpmSession (pass-through to Solver; Feature 1 inertia learning and early abort) ---

add_executable(test_ipm_session
    test_ipm_session.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_ipm_session PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_ipm_session PRIVATE psapi)
endif()
add_test(NAME IpmSession COMMAND test_ipm_session)
set_tests_properties(IpmSession PROPERTIES TIMEOUT 60)

# --- IpmSessionCache: analysed sessions kept between solves of one structure ---

add_executable(test_ipm_session_cache test_ipm_session_cache.cpp)
target_link_libraries(test_ipm_session_cache PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_ipm_session_cache PRIVATE psapi)
endif()
add_test(NAME IpmSessionCache COMMAND test_ipm_session_cache)
set_tests_properties(IpmSessionCache PROPERTIES TIMEOUT 60)

# --- IPM mode Feature 3b: IpmSession Regularized (quasidefinite) mode ---

add_executable(test_ipm_regularized
    test_ipm_regularized.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_ipm_regularized PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_ipm_regularized PRIVATE psapi)
endif()
add_test(NAME IpmRegularized COMMAND test_ipm_regularized)
set_tests_properties(IpmRegularized PROPERTIES TIMEOUT 60)

# --- IpmSession shifted scalar path ---

add_executable(test_ipm_scalar test_ipm_scalar.cpp)
target_link_libraries(test_ipm_scalar PRIVATE smf GTest::gtest_main)
add_test(NAME IpmScalar COMMAND test_ipm_scalar)

add_executable(test_ipm_refine test_ipm_refine.cpp)
target_link_libraries(test_ipm_refine PRIVATE smf GTest::gtest_main)
add_test(NAME IpmRefine COMMAND test_ipm_refine)

add_executable(test_pivot_search test_pivot_search.cpp)
target_link_libraries(test_pivot_search PRIVATE smf GTest::gtest_main)
add_test(NAME PivotSearch COMMAND test_pivot_search)
set_tests_properties(IpmScalar PROPERTIES TIMEOUT 60)

# --- Benchmark adapters tests ---

add_executable(test_benchmark_adapters
    test_benchmark_adapters.cpp
    ../benchmarks/common/validation.cpp
    ../benchmarks/adapters/hsl.cpp
    ../benchmarks/adapters/hsl_dynamic.cpp
    ../benchmarks/adapters/spral.cpp
    ../benchmarks/adapters/mumps.cpp
    ../benchmarks/adapters/pardiso.cpp
    ../benchmarks/adapters/cholmod.cpp
    ../benchmarks/adapters/cudss_adapter.cpp
)
target_link_libraries(test_benchmark_adapters PRIVATE
    smf smf_bench_baselines GTest::gtest_main ${CMAKE_DL_LIBS})
if(WIN32)
    target_link_libraries(test_benchmark_adapters PRIVATE psapi)
endif()
smf_stage_runtime_dlls(test_benchmark_adapters)
add_test(NAME BenchmarkAdapters COMMAND test_benchmark_adapters)

# --- Blocked indefinite frontal kernel tests ---

add_executable(test_blocked_indef
    test_blocked_indef.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_blocked_indef PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_blocked_indef PRIVATE psapi)
endif()
add_test(NAME BlockedIndef COMMAND test_blocked_indef)

# --- Task budget and memory-aware parallel scheduling tests ---

add_executable(test_task_budget
    test_task_budget.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_task_budget PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_task_budget PRIVATE psapi)
endif()
add_test(NAME TaskBudget COMMAND test_task_budget)

# --- MA97 plugin ABI and runtime tests ---

add_executable(test_ma97_plugin_abi test_ma97_plugin_abi.cpp)
target_link_libraries(test_ma97_plugin_abi PRIVATE smf GTest::gtest_main)
add_test(NAME Ma97PluginAbi COMMAND test_ma97_plugin_abi)
if(SMF_BUILD_MA97_PLUGIN)
    # InexactInertiaReportsFailure loads the plugin.
    if(UNIX AND NOT APPLE)
        target_link_libraries(test_ma97_plugin_abi PRIVATE dl)
    endif()
    add_dependencies(test_ma97_plugin_abi smf_ma97)
    target_compile_definitions(test_ma97_plugin_abi PRIVATE
        SMF_MA97_PLUGIN_PATH="$<TARGET_FILE:smf_ma97>")
endif()

if(SMF_BUILD_MA97_PLUGIN)
    add_executable(test_ipopt_plugin_runtime test_ipopt_plugin_runtime.cpp)
    target_link_libraries(test_ipopt_plugin_runtime PRIVATE smf GTest::gtest_main)
    if(UNIX AND NOT APPLE)
        target_link_libraries(test_ipopt_plugin_runtime PRIVATE dl)
    endif()
    add_dependencies(test_ipopt_plugin_runtime smf_ma97)
    target_compile_definitions(test_ipopt_plugin_runtime PRIVATE
        SMF_MA97_PLUGIN_PATH="$<TARGET_FILE:smf_ma97>")
    add_test(NAME Ma97PluginRuntime COMMAND test_ipopt_plugin_runtime --gtest_filter=Ma97PluginRuntime.*)
    # PGLib IPOPT captures replayed through the plugin (skips without fixtures).
    add_test(NAME IpoptPluginRuntime COMMAND test_ipopt_plugin_runtime --gtest_filter=IpoptPluginRuntime.*)
    # Several MA97 sessions in one process: per-session trace state, process totals.
    add_test(NAME Ma97PluginSessions COMMAND test_ipopt_plugin_runtime --gtest_filter=Ma97PluginSessions.*)
endif()

# --- Native portfolio dispatch policy tests ---

add_executable(test_dispatch_policy
    test_dispatch_policy.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_dispatch_policy PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_dispatch_policy PRIVATE psapi)
endif()
add_test(NAME DispatchPolicy COMMAND test_dispatch_policy)

add_executable(test_scalar_ldlt test_scalar_ldlt.cpp)
target_link_libraries(test_scalar_ldlt PRIVATE smf GTest::gtest_main)
add_test(NAME ScalarLdlt COMMAND test_scalar_ldlt)

add_executable(test_lean_engine test_lean_engine.cpp)
target_link_libraries(test_lean_engine PRIVATE smf GTest::gtest_main)
add_test(NAME LeanEngine COMMAND test_lean_engine)

add_executable(test_ldlt_aptp test_ldlt_aptp.cpp)
target_link_libraries(test_ldlt_aptp PRIVATE smf GTest::gtest_main)
add_test(NAME LdltAptp COMMAND test_ldlt_aptp)

add_executable(test_posdef_front_kernel test_posdef_front_kernel.cpp)
target_link_libraries(test_posdef_front_kernel PRIVATE smf GTest::gtest_main)
add_test(NAME PosdefFrontKernel COMMAND test_posdef_front_kernel)

add_executable(test_posdef_semidefinite test_posdef_semidefinite.cpp)
target_link_libraries(test_posdef_semidefinite PRIVATE smf GTest::gtest_main)
add_test(NAME PosdefSemidefinite COMMAND test_posdef_semidefinite)

# --- Scale on delay (Control::scale_on_delay_ratio) ---

add_executable(test_scale_on_delay
    test_scale_on_delay.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_scale_on_delay PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_scale_on_delay PRIVATE psapi)
endif()
add_test(NAME ScaleOnDelay COMMAND test_scale_on_delay)

# --- Fast mode (Control::pivoting = Pivoting::Static) ---

add_executable(test_fast_mode
    test_fast_mode.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_fast_mode PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_fast_mode PRIVATE psapi)
endif()
add_test(NAME FastMode COMMAND test_fast_mode)

# --- Skip-trial gate (Control::skip_trial_gate) ---

add_executable(test_skip_trial_gate
    test_skip_trial_gate.cpp
    ../benchmarks/common/validation.cpp
)
target_link_libraries(test_skip_trial_gate PRIVATE smf GTest::gtest_main)
if(WIN32)
    target_link_libraries(test_skip_trial_gate PRIVATE psapi)
endif()
add_test(NAME SkipTrialGate COMMAND test_skip_trial_gate)

# --- factor_values reuse across refactorizations (factor_indef) ---

add_executable(test_factor_values_reuse test_factor_values_reuse.cpp)
target_link_libraries(test_factor_values_reuse PRIVATE smf GTest::gtest_main)
add_test(NAME FactorValuesReuse COMMAND test_factor_values_reuse)

# --- Scaled factorizations' one-pass value preparation (factor_indef) ---

add_executable(test_scaled_value_prep test_scaled_value_prep.cpp)
target_link_libraries(test_scaled_value_prep PRIVATE smf GTest::gtest_main)
add_test(NAME ScaledValuePrep COMMAND test_scaled_value_prep)

# SMF_BENCH_PHASE_TRACE marks (own executable: the environment is read once).
add_executable(test_phase_trace test_phase_trace.cpp)
target_include_directories(test_phase_trace PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_phase_trace PRIVATE smf GTest::gtest_main)
add_test(NAME PhaseTrace COMMAND test_phase_trace)

# --- Slack-pair elimination (Control::slack_elimination) ---

add_executable(test_slack_elimination test_slack_elimination.cpp)
target_link_libraries(test_slack_elimination PRIVATE smf GTest::gtest_main)
add_test(NAME SlackElimination COMMAND test_slack_elimination)

# --- Batch solver (SMF_BUILD_BATCH) ---

if(SMF_BUILD_BATCH)
    foreach(_test math ldlt solver)
        add_executable(test_batch_${_test} test_batch_${_test}.cpp)
        target_include_directories(test_batch_${_test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
        target_compile_options(test_batch_${_test} PRIVATE ${SMF_BATCH_NO_CONTRACTION})
        target_link_libraries(test_batch_${_test} PRIVATE smf_batch GTest::gtest_main)
    endforeach()
    add_test(NAME BatchMath COMMAND test_batch_math)
    add_test(NAME BatchLdlt COMMAND test_batch_ldlt)
    add_test(NAME BatchSolver COMMAND test_batch_solver)
    if(SMF_BATCH_DISPATCH)
        # All of it in the narrower instruction sets too (SMF_BATCH_ISA lowers the choice).
        foreach(_isa sse2 avx2)
            add_test(NAME BatchSolver_${_isa} COMMAND test_batch_solver)
            set_tests_properties(BatchSolver_${_isa} PROPERTIES ENVIRONMENT SMF_BATCH_ISA=${_isa})
        endforeach()
    endif()

    # The C ABI (libsmf_batch_c) against the C++ solver.
    add_executable(test_batch_c_api test_batch_c_api.cpp)
    target_compile_options(test_batch_c_api PRIVATE ${SMF_BATCH_NO_CONTRACTION})
    target_link_libraries(test_batch_c_api PRIVATE smf_batch_c smf_batch GTest::gtest_main)
    if(WIN32)
        add_custom_command(TARGET test_batch_c_api POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:smf_batch_c> $<TARGET_FILE_DIR:test_batch_c_api>
            VERBATIM)
    endif()
    add_test(NAME BatchCApi COMMAND test_batch_c_api)

    # Generated block functions: needs Python with CasADi at build time.
    set(_blocks_py ${PROJECT_SOURCE_DIR}/../tools/batch)
    if(SMF_PYTHON_HAS_CASADI AND EXISTS ${_blocks_py}/casadi_blocks.py)
        set(_blocks_hpp ${CMAKE_CURRENT_BINARY_DIR}/generated/generated_blocks.hpp)
        add_custom_command(OUTPUT ${_blocks_hpp}
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/batch_casadi_blocks.py ${_blocks_py} ${_blocks_hpp}
            DEPENDS batch_casadi_blocks.py ${_blocks_py}/casadi_blocks.py
                ${PROJECT_SOURCE_DIR}/../packaging/python/smf_solver/casadi_blocks.py
            VERBATIM)
        add_executable(test_batch_casadi test_batch_casadi.cpp ${_blocks_hpp})
        target_include_directories(test_batch_casadi PRIVATE
            ${CMAKE_CURRENT_BINARY_DIR}/generated ${CMAKE_CURRENT_SOURCE_DIR}/../src)
        target_link_libraries(test_batch_casadi PRIVATE smf_batch GTest::gtest_main)
        add_test(NAME BatchCasadi COMMAND test_batch_casadi)
    endif()

    # smf_batch orders with AMD only, and throws without it.
    if(NOT SMF_HAS_AMD)
        foreach(_test BatchLdlt BatchSolver BatchSolver_sse2 BatchSolver_avx2 BatchCApi BatchCasadi)
            if(TEST ${_test})
                set_tests_properties(${_test} PROPERTIES DISABLED TRUE)
            endif()
        endforeach()
    endif()
endif()
