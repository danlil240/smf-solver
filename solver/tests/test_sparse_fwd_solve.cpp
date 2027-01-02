// test_sparse_fwd_solve.cpp — Tests for sparse forward solve (M9.S3).
//
// Tests verify that solve_sparse_forward() produces bit-identical results
// to the dense Solver::solve(SolveJob::Forward, ...) path, while only
// processing the minimal set of supernodes (the "reach" of the RHS
// non-zero pattern).

#include "smf/control.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/factor_access.hpp"
#include "smf/factor_posdef.hpp"
#include "smf/info.hpp"
#include "smf/solve_forward.hpp"
#include "smf/solve_sparse_fwd.hpp"
#include "smf/solver.hpp"
#include "smf/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

using namespace smf;

// ===========================================================================
// Matrix helpers
// ===========================================================================

/// Build an n×n tridiagonal SPD lower-CSC matrix: diag=4, sub-diag=-1.
static CscLower make_tridiag(int n) {
    CscLower A;
    A.n = n;
    A.col_ptr.resize(static_cast<std::size_t>(n + 1));
    // Each interior column has 2 entries (diagonal + subdiagonal); last col 1.
    A.col_ptr[0] = 0;
    for (int j = 0; j < n; ++j)
        A.col_ptr[static_cast<std::size_t>(j + 1)] =
            A.col_ptr[static_cast<std::size_t>(j)] + (j < n - 1 ? 2 : 1);

    const int nnz = A.col_ptr[static_cast<std::size_t>(n)];
    A.row_idx.resize(static_cast<std::size_t>(nnz));
    A.values.resize(static_cast<std::size_t>(nnz));

    int idx = 0;
    for (int j = 0; j < n; ++j) {
        A.row_idx[static_cast<std::size_t>(idx)] = j;
        A.values[static_cast<std::size_t>(idx)] = 4.0;
        ++idx;
        if (j < n - 1) {
            A.row_idx[static_cast<std::size_t>(idx)] = j + 1;
            A.values[static_cast<std::size_t>(idx)] = -1.0;
            ++idx;
        }
    }
    return A;
}

/// Build a block-diagonal n×n lower-CSC matrix.
/// n must be divisible by block_size.  Each block is an SPD tridiagonal:
///   diag = 6.0, sub-diag = -1.0.
static CscLower make_block_diag(int n, int block_size) {
    CscLower A;
    A.n = n;
    A.col_ptr.resize(static_cast<std::size_t>(n + 1));
    A.col_ptr[0] = 0;

    // Count entries per column (same as tridiag within each block).
    for (int j = 0; j < n; ++j) {
        const int pos_in_block = j % block_size;
        const int entries = (pos_in_block < block_size - 1) ? 2 : 1;
        A.col_ptr[static_cast<std::size_t>(j + 1)] =
            A.col_ptr[static_cast<std::size_t>(j)] + entries;
    }

    const int nnz = A.col_ptr[static_cast<std::size_t>(n)];
    A.row_idx.resize(static_cast<std::size_t>(nnz));
    A.values.resize(static_cast<std::size_t>(nnz));

    int idx = 0;
    for (int j = 0; j < n; ++j) {
        const int pos_in_block = j % block_size;
        A.row_idx[static_cast<std::size_t>(idx)] = j;          // diagonal
        A.values[static_cast<std::size_t>(idx)] = 6.0;
        ++idx;
        if (pos_in_block < block_size - 1) {
            A.row_idx[static_cast<std::size_t>(idx)] = j + 1;  // sub-diagonal
            A.values[static_cast<std::size_t>(idx)] = -1.0;
            ++idx;
        }
    }
    return A;
}

// ===========================================================================
// Helper: run the dense forward solve via Solver::solve(SolveJob::Forward)
// and return the resulting vector.
// ===========================================================================
static std::vector<double>
dense_fwd(const FactorKeep &fkeep, const std::vector<double> &b) {
    const int n = static_cast<int>(b.size());
    std::vector<double> x(b);
    // Use the low-level solve_forward directly (same as SolveJob::Forward).
    solve_forward(fkeep, x.data(), n, 1);
    return x;
}

// ===========================================================================
// Utility: infinity norm of a vector.
// ===========================================================================
static double inf_norm(const std::vector<double> &v) {
    double m = 0.0;
    for (double d : v)
        m = std::max(m, std::abs(d));
    return m;
}

// ===========================================================================
// Fixture: build analysis + factor for a given matrix.
// ===========================================================================
struct SpdSetup {
    std::unique_ptr<AnalysisKeep> ak;
    FactorKeep                    fk;
    int                           n = 0;

    bool build(const CscLower &A) {
        Control ctrl;
        ctrl.matrix_type = MatrixType::RealSymmetricPositiveDefinite;
        Info info;
        Solver s;
        ak = s.analyse(A, ctrl, info);
        if (!ak) return false;
        n = ak->n;
        if (s.factor(*ak, ctrl, info, fk) != FactorStatus::Success)
            return false;
        return true;
    }
};

// ===========================================================================
// Test 1 — DenseRHSMatchesDensePath
//
// 10×10 tridiagonal SPD, dense RHS (all-ones).
// solve_sparse_forward must give x_sparse == x_dense (inf-norm diff < 1e-14
// * ‖x_dense‖_∞).
// ===========================================================================
TEST(SparseFwdSolve, DenseRHSMatchesDensePath) {
    SpdSetup setup;
    ASSERT_TRUE(setup.build(make_tridiag(10)));
    const int n = setup.n;

    std::vector<double> b(static_cast<std::size_t>(n), 1.0);

    // Dense path.
    const std::vector<double> x_dense = dense_fwd(setup.fk, b);

    // Sparse path.
    std::vector<int>    reach;
    std::vector<double> x_sparse;
    solve_sparse_forward(*setup.ak, setup.fk, b, reach, x_sparse);

    ASSERT_EQ(static_cast<int>(x_sparse.size()), n);

    const double norm_dense = inf_norm(x_dense);
    const double tol = 1e-14 * std::max(norm_dense, 1.0);
    for (int i = 0; i < n; ++i) {
        EXPECT_NEAR(x_sparse[static_cast<std::size_t>(i)],
                    x_dense[static_cast<std::size_t>(i)], tol)
            << "mismatch at index " << i;
    }
}

// ===========================================================================
// Test 2 — SparseRHSMatchesDensePath
//
// 10×10 tridiagonal SPD, sparse RHS = e_3 (unit vector at position 3).
// Both paths must give identical results.
// ===========================================================================
TEST(SparseFwdSolve, SparseRHSMatchesDensePath) {
    SpdSetup setup;
    ASSERT_TRUE(setup.build(make_tridiag(10)));
    const int n = setup.n;

    std::vector<double> b(static_cast<std::size_t>(n), 0.0);
    b[3] = 1.0;  // e_3

    const std::vector<double> x_dense = dense_fwd(setup.fk, b);

    std::vector<int>    reach;
    std::vector<double> x_sparse;
    solve_sparse_forward(*setup.ak, setup.fk, b, reach, x_sparse);

    ASSERT_EQ(static_cast<int>(x_sparse.size()), n);

    const double norm_dense = inf_norm(x_dense);
    const double tol = 1e-14 * std::max(norm_dense, 1.0);
    for (int i = 0; i < n; ++i) {
        EXPECT_NEAR(x_sparse[static_cast<std::size_t>(i)],
                    x_dense[static_cast<std::size_t>(i)], tol)
            << "mismatch at index " << i;
    }
}

// ===========================================================================
// Test 3 — ReachSizeSmall
//
// 100×100 BLOCK-DIAGONAL matrix (10 blocks of 10×10 tridiagonal SPD),
// RHS = e_0 (only first entry nonzero).
//
// The block-diagonal structure ensures that the reach is confined to the
// supernodes belonging to block 0.  With ≤10 columns per block and the
// assembler merging columns into supernodes, at most ~block_size supernodes
// are needed — well below n/10 = 10.
//
// Correctness: x_sparse == x_dense.
// ===========================================================================
TEST(SparseFwdSolve, ReachSizeSmall) {
    const int n = 100;
    const int block_size = 10;

    SpdSetup setup;
    ASSERT_TRUE(setup.build(make_block_diag(n, block_size)));

    std::vector<double> b(static_cast<std::size_t>(n), 0.0);
    b[0] = 1.0;  // e_0

    const std::vector<double> x_dense = dense_fwd(setup.fk, b);

    std::vector<int>    reach;
    std::vector<double> x_sparse;
    solve_sparse_forward(*setup.ak, setup.fk, b, reach, x_sparse);

    // Correctness.
    ASSERT_EQ(static_cast<int>(x_sparse.size()), n);
    const double norm_dense = inf_norm(x_dense);
    const double tol = 1e-14 * std::max(norm_dense, 1.0);
    for (int i = 0; i < n; ++i) {
        EXPECT_NEAR(x_sparse[static_cast<std::size_t>(i)],
                    x_dense[static_cast<std::size_t>(i)], tol)
            << "mismatch at index " << i;
    }

    // Sparsity: only the supernodes in block 0 should be processed.
    // block 0 has block_size = 10 columns so at most block_size supernodes.
    EXPECT_LE(static_cast<int>(reach.size()), n / 10)
        << "reach.size()=" << reach.size()
        << " expected <= " << n / 10
        << " for block-diagonal matrix with sparse RHS e_0";
}

// ===========================================================================
// Test 3b — BandedSpdAutoParallelMatchesDenseAndKeepsSmallReach
//
// Under AutoParallel, narrow-band SPD matrices (n >= 100, bw <= 128) take the
// LAPACK dpbtrf banded path where factor_values / factor_col_ptr are empty.
// Both solve_forward() and solve_sparse_forward() must handle this path
// cleanly (no crash), agree to machine precision, and preserve sparse reach.
// Covers both narrow (kd <= 16) and wider (kd > 16) bands.
// ===========================================================================
TEST(SparseFwdSolve, BandedSpdAutoParallelMatchesDenseAndKeepsSmallReach) {
    auto build_banded_auto = [](const CscLower &A, std::unique_ptr<AnalysisKeep> &ak,
                                FactorKeep &fk) {
        Control ctrl;
        ctrl.matrix_type = MatrixType::RealSymmetricPositiveDefinite;
        ctrl.ordering = OrderingMethod::AutoParallel;
        Info info;
        Solver s;
        ak = s.analyse(A, ctrl, info);
        ASSERT_NE(ak.get(), nullptr);
        ASSERT_EQ(s.factor(*ak, ctrl, info, fk), FactorStatus::Success);
        ASSERT_TRUE(fk.use_banded_spd) << "premise: narrow-band SPD under AutoParallel takes banded path";
    };

    // Case 1: block-diagonal tridiagonal (n=120, kd=1 <= 16), sparse RHS e_0 & dense RHS.
    {
        const int n = 120;
        const int block_size = 10;
        std::unique_ptr<AnalysisKeep> ak;
        FactorKeep fk;
        build_banded_auto(make_block_diag(n, block_size), ak, fk);

        std::vector<double> b_sparse(static_cast<std::size_t>(n), 0.0);
        b_sparse[0] = 1.0;
        const std::vector<double> x_dense = dense_fwd(fk, b_sparse);

        std::vector<int> reach;
        std::vector<double> x_sparse;
        solve_sparse_forward(*ak, fk, b_sparse, reach, x_sparse);

        ASSERT_EQ(static_cast<int>(x_sparse.size()), n);
        const double tol = 1e-14 * std::max(inf_norm(x_dense), 1.0);
        for (int i = 0; i < n; ++i) {
            EXPECT_NEAR(x_sparse[static_cast<std::size_t>(i)],
                        x_dense[static_cast<std::size_t>(i)], tol)
                << "sparse RHS mismatch at " << i;
        }
        EXPECT_GT(reach.size(), 0u);
        EXPECT_LE(static_cast<int>(reach.size()), block_size);

        // Dense all-ones RHS as well.
        std::vector<double> b_all(static_cast<std::size_t>(n), 1.0);
        const std::vector<double> x_dense_all = dense_fwd(fk, b_all);
        solve_sparse_forward(*ak, fk, b_all, reach, x_sparse);
        const double tol_all = 1e-14 * std::max(inf_norm(x_dense_all), 1.0);
        for (int i = 0; i < n; ++i) {
            EXPECT_NEAR(x_sparse[static_cast<std::size_t>(i)],
                        x_dense_all[static_cast<std::size_t>(i)], tol_all)
                << "dense RHS mismatch at " << i;
        }
    }

    // Case 2: wider band (n=150, kd=20 > 16) exercises BLAS dtbsv path too.
    {
        const int n = 150;
        const int bw = 20;
        CscLower A;
        A.n = n;
        A.col_ptr.resize(static_cast<std::size_t>(n + 1), 0);
        for (int j = 0; j < n; ++j) {
            A.row_idx.push_back(j);
            A.values.push_back(40.0);
            for (int d : {1, 7, bw}) {
                if (j + d < n) {
                    A.row_idx.push_back(j + d);
                    A.values.push_back(-0.5);
                }
            }
            A.col_ptr[static_cast<std::size_t>(j + 1)] = static_cast<Int>(A.row_idx.size());
        }
        std::unique_ptr<AnalysisKeep> ak;
        FactorKeep fk;
        build_banded_auto(A, ak, fk);

        std::vector<double> b(static_cast<std::size_t>(n), 0.0);
        b[12] = 2.5;
        b[85] = -1.25;
        const std::vector<double> x_dense = dense_fwd(fk, b);
        std::vector<int> reach;
        std::vector<double> x_sparse;
        solve_sparse_forward(*ak, fk, b, reach, x_sparse);

        ASSERT_EQ(static_cast<int>(x_sparse.size()), n);
        const double tol = 1e-13 * std::max(inf_norm(x_dense), 1.0);
        for (int i = 0; i < n; ++i) {
            EXPECT_NEAR(x_sparse[static_cast<std::size_t>(i)],
                        x_dense[static_cast<std::size_t>(i)], tol)
                << "kd=20 mismatch at " << i;
        }
    }
}

// ===========================================================================
// Test 3c — BandedSpdSolveForwardSparseVisitsOnlyItsReach
//
// The banded factor of independent 2x2 blocks: solve_forward_sparse matches the
// dense solve and does not look at the columns of the other blocks. Each of
// those gets a mark in the work vector, which a scan would pick up.
// ===========================================================================
TEST(SparseFwdSolve, BandedSpdSolveForwardSparseVisitsOnlyItsReach) {
    const int n = 1000;
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricPositiveDefinite;
    ctrl.ordering = OrderingMethod::AutoParallel;
    Info info;
    Solver s;
    FactorKeep fk;
    const auto ak = s.analyse(make_block_diag(n, 2), ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    ASSERT_EQ(s.factor(*ak, ctrl, info, fk), FactorStatus::Success);
    ASSERT_TRUE(fk.use_banded_spd) << "premise: takes the banded path";

    SparseForwardWork work;
    std::vector<Int> slot(static_cast<std::size_t>(n));
    std::vector<double> val(static_cast<std::size_t>(n));
    solve_forward_sparse(fk, work, {}, {}, slot, val); // sizes the work vector

    // Row r twice, the last row twice as well, and a row far from both.
    for (int r = 0; r < n; ++r) {
        const std::vector<Int> rows = {r, n - 1, r, (r + n / 2) % n, n - 1};
        const std::vector<double> b_val = {1.0, 3.0, 0.5, -2.0, 1.0};
        std::vector<double> b(static_cast<std::size_t>(n), 0.0);
        for (std::size_t t = 0; t < rows.size(); ++t) b[static_cast<std::size_t>(rows[t])] += b_val[t];
        const std::vector<double> x = dense_fwd(fk, b);

        for (std::size_t i = 0; i < x.size(); ++i)
            if (x[i] == 0.0) work.x[i] = 1.0;
        const Int nx = solve_forward_sparse(fk, work, rows, b_val, slot, val);
        ASSERT_EQ(nx, static_cast<Int>(std::count_if(x.begin(), x.end(), [](double v) { return v != 0.0; }))) << r;
        for (std::size_t k = 0; k < static_cast<std::size_t>(nx); ++k)
            EXPECT_NEAR(val[k], x[static_cast<std::size_t>(slot[k])], 1e-14) << r;
        for (std::size_t i = 0; i < x.size(); ++i) {
            ASSERT_EQ(work.x[i], x[i] == 0.0 ? 1.0 : 0.0) << r << ", slot " << i;
            work.x[i] = 0.0;
        }
    }
}

// ===========================================================================
// Test 3d — SolveForwardSparseSumsDuplicatesBeforeScaling
//
// Two entries of one row that cancel, and that the row's scale factor alone
// would take to infinity, leave the result as if they were not there.
// ===========================================================================
TEST(SparseFwdSolve, SolveForwardSparseSumsDuplicatesBeforeScaling) {
    const int n = 60;
    CscLower A = make_tridiag(n);
    for (double &v : A.values) v *= 0.01;
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.scaling = ScalingMethod::Equilibration;
    Info info;
    Solver s;
    FactorKeep fk;
    const auto ak = s.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    ASSERT_EQ(s.factor(*ak, ctrl, info, fk), FactorStatus::Success);
    ASSERT_FALSE(fk.solve_steps.empty());
    ASSERT_EQ(fk.scale.size(), static_cast<std::size_t>(n));

    SparseForwardWork work;
    std::vector<Int> slot(static_cast<std::size_t>(n)), slot1 = slot;
    std::vector<double> val(static_cast<std::size_t>(n)), val1 = val;
    for (int r = 0; r < n; ++r) {
        ASSERT_GT(fk.scale[static_cast<std::size_t>(r)], 2.0) << "premise: scaling 1e308 overflows";
        const Int q = (r + 7) % n;
        const Int nx1 = solve_forward_sparse(fk, work, std::vector<Int>{q}, std::vector<double>{1.0}, slot1, val1);
        const Int nx = solve_forward_sparse(fk, work, std::vector<Int>{r, q, r}, std::vector<double>{1e308, 1.0, -1e308},
                                            slot, val);
        ASSERT_EQ(nx, nx1) << r;
        for (std::size_t k = 0; k < static_cast<std::size_t>(nx); ++k) {
            EXPECT_EQ(slot[k], slot1[k]) << r;
            EXPECT_DOUBLE_EQ(val[k], val1[k]) << r;
        }
    }
}

// ===========================================================================
// Test 4 — ZeroRHS
//
// Any matrix, RHS = all-zeros → x_out = all-zeros, reach empty.
// ===========================================================================
TEST(SparseFwdSolve, ZeroRHS) {
    SpdSetup setup;
    ASSERT_TRUE(setup.build(make_tridiag(10)));
    const int n = setup.n;

    const std::vector<double> b(static_cast<std::size_t>(n), 0.0);

    std::vector<int>    reach;
    std::vector<double> x_out;
    solve_sparse_forward(*setup.ak, setup.fk, b, reach, x_out);

    ASSERT_EQ(static_cast<int>(x_out.size()), n);
    EXPECT_TRUE(reach.empty()) << "reach should be empty for zero RHS";
    for (int i = 0; i < n; ++i)
        EXPECT_EQ(x_out[static_cast<std::size_t>(i)], 0.0)
            << "x_out[" << i << "] should be 0 for zero RHS";
}

// ===========================================================================
// Test 5 — AllNonzeroRHS
//
// 10×10 tridiagonal SPD, RHS = all-ones.
// Reach covers all supernodes; result matches dense forward solve.
// ===========================================================================
TEST(SparseFwdSolve, AllNonzeroRHS) {
    SpdSetup setup;
    ASSERT_TRUE(setup.build(make_tridiag(10)));
    const int n = setup.n;
    const int ns = static_cast<int>(setup.ak->supernodes.size());

    std::vector<double> b(static_cast<std::size_t>(n), 1.0);

    const std::vector<double> x_dense = dense_fwd(setup.fk, b);

    std::vector<int>    reach;
    std::vector<double> x_sparse;
    solve_sparse_forward(*setup.ak, setup.fk, b, reach, x_sparse);

    // All supernodes in reach.
    EXPECT_EQ(static_cast<int>(reach.size()), ns)
        << "all " << ns << " supernodes should be in reach for all-nonzero RHS";

    // Correctness.
    const double norm_dense = inf_norm(x_dense);
    const double tol = 1e-14 * std::max(norm_dense, 1.0);
    for (int i = 0; i < n; ++i) {
        EXPECT_NEAR(x_sparse[static_cast<std::size_t>(i)],
                    x_dense[static_cast<std::size_t>(i)], tol)
            << "mismatch at index " << i;
    }
}
