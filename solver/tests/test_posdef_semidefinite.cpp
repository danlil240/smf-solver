// test_posdef_semidefinite.cpp - Control::posdef_pivot_tol: positive definite
// factorization of matrices that are singular to working precision, whose
// (nearly) zero pivots come out with either sign.
//
// The staircase matrices A(i, j) = g(min(i, j)) factorize without rounding
// error when the steps d(k) = g(k) - g(k - 1) are 0 or 1: L is all ones below
// the diagonal and d(k) are the pivots. So a zero pivot is exactly zero with
// every kernel, and no test depends on the sign of a rounding error.

#include "smf/ipm_session.hpp"
#include "smf/solver.hpp"
#include "smf/workspace.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace smf;

namespace {

CscLower staircase(const std::vector<double> &steps) {
    const Int n = static_cast<Int>(steps.size());
    CscLower A;
    A.n = n;
    A.col_ptr.push_back(0);
    double g = 0.0;
    for (Int j = 0; j < n; ++j) {
        g += steps[static_cast<std::size_t>(j)];
        for (Int i = j; i < n; ++i) {
            A.row_idx.push_back(i);
            A.values.push_back(g);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// Laplacian of an m x m x m grid graph with edge weights between 0.01 and 1, or
// all 0.1 (seed 0): singular (constant vectors), up to the rounding of the
// diagonal sums.
CscLower grid_laplacian(int m, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> weight(0.01, 1.0);
    const auto id = [m](int x, int y, int z) { return x + m * (y + m * z); };
    const std::size_t n = static_cast<std::size_t>(m) * m * m;
    std::vector<std::vector<std::pair<Int, double>>> below(n);
    std::vector<double> diag(n, 0.0);
    const auto edge = [&](int a, int b) {
        const double w = seed == 0 ? 0.1 : weight(rng);
        below[static_cast<std::size_t>(a)].push_back({b, -w});
        diag[static_cast<std::size_t>(a)] += w;
        diag[static_cast<std::size_t>(b)] += w;
    };
    for (int z = 0; z < m; ++z)
        for (int y = 0; y < m; ++y)
            for (int x = 0; x < m; ++x) {
                if (x + 1 < m) edge(id(x, y, z), id(x + 1, y, z));
                if (y + 1 < m) edge(id(x, y, z), id(x, y + 1, z));
                if (z + 1 < m) edge(id(x, y, z), id(x, y, z + 1));
            }
    CscLower A;
    A.n = static_cast<Int>(n);
    A.col_ptr.push_back(0);
    for (std::size_t j = 0; j < n; ++j) {
        A.row_idx.push_back(static_cast<Int>(j));
        A.values.push_back(diag[j]);
        for (const auto &[i, v] : below[j]) {
            A.row_idx.push_back(i);
            A.values.push_back(v);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// ||b - A x|| / (||A|| ||x|| + ||b||), max norms.
double residual(const CscLower &A, const std::vector<double> &x, const std::vector<double> &b) {
    std::vector<double> r(b);
    double an = 0.0, rn = 0.0, xn = 0.0, bn = 0.0;
    for (std::size_t j = 0; j < x.size(); ++j)
        for (Int k = A.col_ptr[j]; k < A.col_ptr[j + 1]; ++k) {
            const std::size_t i = static_cast<std::size_t>(A.row_idx[static_cast<std::size_t>(k)]);
            const double v = A.values[static_cast<std::size_t>(k)];
            an = std::max(an, std::abs(v));
            r[i] -= v * x[j];
            if (i != j) r[j] -= v * x[i];
        }
    for (std::size_t i = 0; i < x.size(); ++i) {
        rn = std::max(rn, std::abs(r[i]));
        xn = std::max(xn, std::abs(x[i]));
        bn = std::max(bn, std::abs(b[i]));
    }
    return rn / (an * xn + bn);
}

struct FactorRun {
    FactorStatus status = FactorStatus::Success;
    Info info;
    std::vector<double> x;
    double resid = 0.0;
};

Control posdef_control(PosdefFrontKernel kernel, int threads) {
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricPositiveDefinite;
    ctrl.posdef_front_kernel = kernel;
    ctrl.num_threads = threads;
    ctrl.auto_threads = false;
    ctrl.scaling = ScalingMethod::None;
    return ctrl;
}

FactorRun run(const CscLower &A, const Control &ctrl) {
    FactorRun r;
    Solver solver;
    auto ak = solver.analyse(A, ctrl, r.info);
    EXPECT_NE(ak.get(), nullptr);
    if (!ak) return r;
    FactorKeep fk;
    NumericWorkspace ws;
    r.status = solver.factor(*ak, A, ctrl, r.info, fk, ws);
    if (r.status != FactorStatus::Success) return r;
    const int n = static_cast<int>(A.n);
    std::vector<double> b(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = std::sin(0.7 * static_cast<double>(i)) + 0.5;
    r.x = b;
    SolveWorkspace sws;
    EXPECT_EQ(solver.solve(fk, ctrl, r.info, r.x.data(), n, 1, sws), 0);
    r.resid = residual(A, r.x, b);
    return r;
}

// Runs the matrix in its own order.
FactorRun run_in_order(const CscLower &A, Control ctrl) {
    std::vector<Int> perm(static_cast<std::size_t>(A.n));
    std::iota(perm.begin(), perm.end(), Int{0});
    ctrl.ordering = OrderingMethod::UserSupplied;
    ctrl.user_perm = perm.data();
    return run(A, ctrl);
}

constexpr PosdefFrontKernel kKernels[] = {PosdefFrontKernel::Ldlt, PosdefFrontKernel::Lapack};

} // namespace

// Zero pivots at the start of a panel, inside one, next to each other and at
// the end of the root, in a small front, an unblocked and a blocked one.
TEST(PosdefSemidefinite, ZeroPivotsAreRaised) {
    for (const int n : {5, 24, 80, 150}) {
        std::vector<double> steps(static_cast<std::size_t>(n), 1.0);
        std::vector<int> zeros = {n - 1};
        if (n >= 80) zeros = {16, 37, 38, n - 1};
        for (const int z : zeros) steps[static_cast<std::size_t>(z)] = 0.0;
        const CscLower A = staircase(steps);
        for (const PosdefFrontKernel kernel : kKernels)
            for (const int threads : {1, 8}) {
                SCOPED_TRACE("n=" + std::to_string(n) + " kernel=" + std::to_string(static_cast<int>(kernel)) +
                             " threads=" + std::to_string(threads));
                Control ctrl = posdef_control(kernel, threads);
                const FactorRun r = run_in_order(A, ctrl);
                ASSERT_EQ(r.status, FactorStatus::Success);
                EXPECT_EQ(r.info.static_pivots, static_cast<int>(zeros.size()));
                EXPECT_FALSE(r.info.inertia_exact);
                EXPECT_LT(r.resid, 1e-13);

                ctrl.posdef_pivot_tol = 0.0;
                const FactorRun strict = run_in_order(A, ctrl);
                EXPECT_EQ(strict.status, FactorStatus::NotPositiveDefinite);
                EXPECT_EQ(strict.info.status, ErrorCode::NotPositiveDefinite);
            }
    }
}

// The decision does not depend on a symmetric diagonal scaling.
TEST(PosdefSemidefinite, ScaledMatrix) {
    std::vector<double> steps(90, 1.0);
    steps[40] = steps[89] = 0.0;
    CscLower A = staircase(steps);
    const auto s = [](Int i) { return std::ldexp(1.0, static_cast<int>(i * 7 % 41) - 20); };
    for (Int j = 0; j < A.n; ++j)
        for (Int k = A.col_ptr[static_cast<std::size_t>(j)]; k < A.col_ptr[static_cast<std::size_t>(j) + 1]; ++k)
            A.values[static_cast<std::size_t>(k)] *= s(j) * s(A.row_idx[static_cast<std::size_t>(k)]);
    for (const PosdefFrontKernel kernel : kKernels) {
        const FactorRun r = run_in_order(A, posdef_control(kernel, 1));
        ASSERT_EQ(r.status, FactorStatus::Success);
        EXPECT_EQ(r.info.static_pivots, 2);
        EXPECT_LT(r.resid, 1e-13);
    }
}

// A negative pivot above rounding level and a zero pivot with a nonzero column
// still mean "not positive definite".
TEST(PosdefSemidefinite, IndefiniteMatricesStillFail) {
    for (const int n : {24, 150})
        for (const int at : {n / 2, n - 1}) {
            std::vector<double> steps(static_cast<std::size_t>(n), 1.0);
            steps[static_cast<std::size_t>(at)] = -std::ldexp(1.0, -30);
            const CscLower A = staircase(steps);
            for (const PosdefFrontKernel kernel : kKernels)
                for (const int threads : {1, 8})
                    EXPECT_EQ(run_in_order(A, posdef_control(kernel, threads)).status,
                              FactorStatus::NotPositiveDefinite)
                        << "n=" << n << " at=" << at << " threads=" << threads;
        }

    CscLower B; // [1 1 0; 1 1 1; 0 1 1]: the second pivot is 0, its column 1
    B.n = 3;
    B.col_ptr = {0, 2, 4, 5};
    B.row_idx = {0, 1, 1, 2, 2};
    B.values = {1.0, 1.0, 1.0, 1.0, 1.0};
    EXPECT_EQ(run_in_order(B, posdef_control(PosdefFrontKernel::Lapack, 1)).status,
              FactorStatus::NotPositiveDefinite);

    CscLower Z; // [0 1; 1 0]
    Z.n = 2;
    Z.col_ptr = {0, 2, 3};
    Z.row_idx = {0, 1, 1};
    Z.values = {0.0, 1.0, 0.0};
    EXPECT_EQ(run_in_order(Z, posdef_control(PosdefFrontKernel::Lapack, 1)).status,
              FactorStatus::NotPositiveDefinite);
}

// Graph Laplacians: whether the last pivot comes out positive or negative,
// every kernel, engine and thread count factorizes them accurately. With equal
// weights of 0.1 the diagonal sums are all rounded the same way, and the last
// pivot is usually negative; its sign depends on the BLAS, so the test
// only prints how many were raised.
TEST(PosdefSemidefinite, GraphLaplacians) {
    int raised = 0;
    for (unsigned seed = 0; seed <= 5; ++seed) {
        const CscLower A = grid_laplacian(14, seed);
        for (const PosdefFrontKernel kernel : kKernels)
            for (const int threads : {1, 8})
                for (const bool legacy : {false, true}) {
                    if (legacy && threads == 1) continue;
                    SCOPED_TRACE("seed=" + std::to_string(seed) + " kernel=" +
                                 std::to_string(static_cast<int>(kernel)) + " threads=" +
                                 std::to_string(threads) + (legacy ? " tree_parallel" : ""));
                    Control ctrl = posdef_control(kernel, threads);
                    ctrl.tree_parallel = legacy;
                    const FactorRun r = run(A, ctrl);
                    ASSERT_EQ(r.status, FactorStatus::Success);
                    EXPECT_LE(r.info.static_pivots, 1);
                    EXPECT_LT(r.resid, 1e-11);
                    raised += r.info.static_pivots;
                }
    }
    std::printf("[GraphLaplacians] pivots raised in %d of 36 factorizations\n", raised);
}

// The older task-parallel engine hands such a matrix to the default one.
TEST(PosdefSemidefinite, TreeParallelEngine) {
    std::vector<double> steps(100, 1.0);
    steps[99] = 0.0;
    Control ctrl = posdef_control(PosdefFrontKernel::Lapack, 4);
    ctrl.tree_parallel = true;
    const FactorRun r = run_in_order(staircase(steps), ctrl);
    ASSERT_EQ(r.status, FactorStatus::Success);
    EXPECT_EQ(r.info.static_pivots, 1);
    EXPECT_LT(r.resid, 1e-13);
}

// Later factorizations into the same FactorKeep: again one that changes the
// engine, then a positive definite one that does not.
TEST(PosdefSemidefinite, TreeParallelEngineRefactors) {
    std::vector<double> steps(100, 1.0);
    const CscLower good = staircase(steps);
    steps[60] = steps[99] = 0.0;
    const CscLower semi = staircase(steps);
    Control ctrl = posdef_control(PosdefFrontKernel::Lapack, 4);
    ctrl.tree_parallel = true;
    std::vector<Int> perm(100);
    std::iota(perm.begin(), perm.end(), Int{0});
    ctrl.ordering = OrderingMethod::UserSupplied;
    ctrl.user_perm = perm.data();
    Info info;
    Solver solver;
    auto ak = solver.analyse(semi, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    FactorKeep fk;
    NumericWorkspace ws;
    SolveWorkspace sws;
    for (const CscLower *A : {&semi, &semi, &good, &semi}) {
        const int raised = A == &semi ? 2 : 0;
        ASSERT_EQ(solver.factor(*ak, *A, ctrl, info, fk, ws), FactorStatus::Success);
        EXPECT_EQ(info.static_pivots, raised);
        EXPECT_EQ(info.num_positive, 100 - raised);
        EXPECT_EQ(info.num_zero, raised);
        EXPECT_EQ(info.numerical_rank, 100 - raised);
        EXPECT_EQ(info.inertia_exact, raised == 0);
        std::vector<double> b(100);
        for (std::size_t i = 0; i < b.size(); ++i) b[i] = std::sin(0.7 * static_cast<double>(i)) + 0.5;
        std::vector<double> x(b);
        ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), 100, 1, sws), 0);
        EXPECT_LT(residual(*A, x, b), 1e-12);
    }
}

// Diagonal entries that overflow when duplicates are summed: rejected, as
// without pivot raising.
TEST(PosdefSemidefinite, OverflowingDiagonal) {
    CscLower one;
    one.n = 1;
    one.col_ptr = {0, 2};
    one.row_idx = {0, 0};
    one.values = {1e308, 1e308};

    // Tridiagonal, the third diagonal entry given twice.
    CscLower tri;
    tri.n = 5;
    tri.col_ptr = {0, 2, 4, 7, 9, 10};
    tri.row_idx = {0, 1, 1, 2, 2, 2, 3, 3, 4, 4};
    tri.values = {4.0, -1.0, 4.0, -1.0, 1e308, 1e308, -1.0, 4.0, -1.0, 4.0};

    for (const CscLower *A : {&one, &tri})
        for (const PosdefFrontKernel kernel : kKernels) {
            SCOPED_TRACE("n=" + std::to_string(A->n) + " kernel=" + std::to_string(static_cast<int>(kernel)));
            Control ctrl = posdef_control(kernel, 1);
            EXPECT_EQ(run_in_order(*A, ctrl).status, FactorStatus::NotPositiveDefinite);
            ctrl.posdef_pivot_tol = 0.0;
            EXPECT_EQ(run_in_order(*A, ctrl).status, FactorStatus::NotPositiveDefinite);
        }
}

// Deterministic mode: the same solution bit for bit at 1 and 8 threads, with
// one zero pivot in each of 64 independent blocks (light enough to be spread
// over the threads).
TEST(PosdefSemidefinite, Deterministic) {
    std::vector<double> steps(130, 1.0);
    steps[129] = 0.0;
    const CscLower block = staircase(steps);
    CscLower A;
    A.n = 0;
    A.col_ptr.push_back(0);
    for (int c = 0; c < 64; ++c) {
        for (const Int i : block.row_idx) A.row_idx.push_back(i + A.n);
        A.values.insert(A.values.end(), block.values.begin(), block.values.end());
        const Int start = A.col_ptr.back();
        for (std::size_t j = 1; j < block.col_ptr.size(); ++j) A.col_ptr.push_back(start + block.col_ptr[j]);
        A.n += block.n;
    }
    Control ctrl = posdef_control(PosdefFrontKernel::Lapack, 1);
    ctrl.deterministic = true;
    const FactorRun a = run_in_order(A, ctrl);
    ctrl.num_threads = 8;
    const FactorRun b = run_in_order(A, ctrl);
    ASSERT_EQ(a.status, FactorStatus::Success);
    ASSERT_EQ(b.status, FactorStatus::Success);
    EXPECT_EQ(a.info.static_pivots, 64);
    EXPECT_EQ(b.info.static_pivots, 64);
    EXPECT_GT(b.info.threads_used, 1);
    EXPECT_LT(a.resid, 1e-12);
    EXPECT_TRUE(a.x == b.x);
}

// Raised pivots are reported as zero eigenvalues, and a factorization of a
// positive definite matrix into the same session afterwards has none.
TEST(PosdefSemidefinite, SessionInertia) {
    std::vector<double> steps(100, 1.0);
    const CscLower good = staircase(steps);
    steps[99] = 0.0;
    const CscLower A = staircase(steps);
    Control ctrl = posdef_control(PosdefFrontKernel::Lapack, 1);
    IpmControl ipm;
    ipm.learn_inertia = false;
    ipm.abort_on_wrong_inertia = false;
    ipm.reanalyse = false;
    ipm.static_mode = StaticMode::Off;
    IpmSession s;
    std::vector<Int> perm(100);
    std::iota(perm.begin(), perm.end(), Int{0});
    ctrl.ordering = OrderingMethod::UserSupplied;
    ctrl.user_perm = perm.data();
    ASSERT_EQ(s.analyse(A, {}, ctrl, ipm), ErrorCode::Success);
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    EXPECT_EQ(s.inertia().positive, 99);
    EXPECT_EQ(s.inertia().negative, 0);
    EXPECT_EQ(s.inertia().zero, 1);
    EXPECT_FALSE(s.info().inertia_exact);
    ASSERT_EQ(s.factor(good.values), IpmFactorStatus::Ok);
    EXPECT_EQ(s.inertia().positive, 100);
    EXPECT_EQ(s.inertia().zero, 0);
    EXPECT_TRUE(s.info().inertia_exact);
}
