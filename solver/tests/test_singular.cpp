/// test_singular.cpp  — M5.S2 acceptance tests for singular / near-singular
/// handling in factor_indef.
///
/// Tests:
///   Singular.ZeroRow            – matrix with a structurally zero row/column
///   Singular.RankDeficientKKT   – deliberately rank-deficient KKT block
///   Singular.NearZeroPivot      – diagonal pivot below ctrl.small_pivot
///   Singular.ContinueOnSingular – factorisation completes and returns Singular
///                                  when ctrl.continue_on_singular = true
///   Singular.NoSolveAfterStoppedFactor – a factorisation that stops before it
///                                  has a factor leaves nothing to solve with

#include "smf/control.hpp"
#include "smf/factor_indef.hpp"
#include "smf/info.hpp"
#include "smf/solver.hpp"
#include "smf/types.hpp"
#include "smf/workspace.hpp"
#include <cmath>
#include <gtest/gtest.h>

using namespace smf;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Build a CscLower from explicit triplet lists (lower-triangle only).
/// Entries must be given in CSC order (col-major, rows increasing within col).
static CscLower make_csc(int n,
                          const std::vector<int> &col_ptr,
                          const std::vector<int> &row_idx,
                          const std::vector<double> &values) {
    CscLower A;
    A.n       = n;
    A.col_ptr = col_ptr;
    A.row_idx = row_idx;
    A.values  = values;
    return A;
}

// ---------------------------------------------------------------------------
// Singular.ZeroRow
//
//  A = [ 2   0   0 ]
//      [ 0   0   0 ]   ← row / col 1 is entirely zero
//      [ 0   0   3 ]
//
//  Lower CSC:
//    col 0: (0,2)
//    col 1: (empty)
//    col 2: (2,3)
// ---------------------------------------------------------------------------
TEST(Singular, ZeroRow) {
    CscLower A = make_csc(3,
        /*col_ptr*/ {0, 1, 1, 2},
        /*row_idx*/ {0,       2},
        /*values */ {2.0,     3.0});

    Control ctrl;
    ctrl.matrix_type       = MatrixType::RealSymmetricIndefinite;
    ctrl.small_pivot       = 1e-20;
    ctrl.continue_on_singular = false;

    Info     info;
    Solver   solver;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr) << "analyse failed";

    FactorKeep fk;
    FactorStatus st = solver.factor(*ak, ctrl, info, fk);

    EXPECT_EQ(st, FactorStatus::Singular)      << "expected Singular for zero row";
    EXPECT_GE(info.num_zero, 1)                << "expected at least one zero pivot";
    EXPECT_LT(info.numerical_rank, ak->n)      << "numerical_rank must be < n";
}

// ---------------------------------------------------------------------------
// Singular.RankDeficientKKT
//
//  Saddle-point / KKT matrix (n=4, m=2):
//
//    K = [ H   B^T ]   H = diag(1, 1)  (2×2)
//        [ B    0  ]   B = [[1,0],[0,0]] (2×2, rank 1)
//
//  Full 4×4 symmetric:
//    [ 1  0  1  0 ]
//    [ 0  1  0  0 ]
//    [ 1  0  0  0 ]
//    [ 0  0  0  0 ]   ← row/col 3 is zero → rank deficiency
//
//  Lower CSC (rows >= col):
//    col 0: (0,1), (2,1)
//    col 1: (1,1)
//    col 2: (2,0)
//    col 3: (empty)
// ---------------------------------------------------------------------------
TEST(Singular, RankDeficientKKT) {
    CscLower A = make_csc(4,
        /*col_ptr*/ {0, 2, 3, 4, 4},
        /*row_idx*/ {0, 2, 1, 2},
        /*values */ {1.0, 1.0, 1.0, 0.0});
    // Note: value 0.0 at (2,2) — the (2,2) diagonal of this block is zero.
    // Row/col 3 entirely missing → treated as all-zero.

    Control ctrl;
    ctrl.matrix_type          = MatrixType::RealSymmetricIndefinite;
    ctrl.small_pivot          = 1e-20;
    ctrl.continue_on_singular = false;

    Info   info;
    Solver solver;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);

    FactorKeep fk;
    FactorStatus st = solver.factor(*ak, ctrl, info, fk);

    EXPECT_EQ(st, FactorStatus::Singular);
    EXPECT_LT(info.numerical_rank, ak->n);
}

// ---------------------------------------------------------------------------
// Singular.NearZeroPivot
//
//  2×2 matrix whose only acceptable 1×1 diagonal is way below small_pivot:
//    A = [ ε   0 ]    ε = small_pivot / 10  (definitely zero)
//        [ 0   1 ]
//
//  Since ε < small_pivot, choose_pivot returns Reject for col 0.
//  Col 1 is processed normally.
// ---------------------------------------------------------------------------
TEST(Singular, NearZeroPivot) {
    Control ctrl;
    ctrl.matrix_type          = MatrixType::RealSymmetricIndefinite;
    ctrl.small_pivot          = 1e-10;   // use a generous threshold
    ctrl.continue_on_singular = false;

    const double eps = ctrl.small_pivot / 10.0;  // definitely below threshold

    //  lower CSC:  col 0: (0, eps)   col 1: (1, 1.0)
    CscLower A = make_csc(2,
        /*col_ptr*/ {0, 1, 2},
        /*row_idx*/ {0, 1},
        /*values */ {eps, 1.0});

    Info   info;
    Solver solver;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);

    FactorKeep fk;
    FactorStatus st = solver.factor(*ak, ctrl, info, fk);

    EXPECT_EQ(st, FactorStatus::Singular)  << "near-zero pivot must be detected";
    EXPECT_GE(info.num_zero, 1)            << "zero pivot count must be >= 1";
    EXPECT_LT(info.numerical_rank, ak->n)  << "numerical_rank < n";
}

// ---------------------------------------------------------------------------
// Singular.ContinueOnSingular
//
//  Same zero-row matrix as ZeroRow, but with continue_on_singular = true.
//  Expected: status == Singular, factorisation completes (fkeep is populated),
//  and a (degraded) solve can be attempted without crashing.
// ---------------------------------------------------------------------------
TEST(Singular, ContinueOnSingular) {
    //  3×3 with a zero row/col at index 1
    CscLower A = make_csc(3,
        /*col_ptr*/ {0, 1, 1, 2},
        /*row_idx*/ {0,       2},
        /*values */ {2.0,     3.0});

    Control ctrl;
    ctrl.matrix_type          = MatrixType::RealSymmetricIndefinite;
    ctrl.small_pivot          = 1e-20;
    ctrl.continue_on_singular = true;   // ← key flag

    Info   info;
    Solver solver;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);

    FactorKeep fk;
    FactorStatus st = solver.factor(*ak, ctrl, info, fk);

    // Status must still be Singular
    EXPECT_EQ(st, FactorStatus::Singular)
        << "continue_on_singular does not suppress Singular status";

    // num_zero and numerical_rank must be consistent
    EXPECT_GE(info.num_zero,       1)     << "at least one zero pivot";
    EXPECT_LT(info.numerical_rank, ak->n) << "numerical_rank < n";

    // Factor storage must be non-empty (factorisation did complete)
    EXPECT_FALSE(fk.factor_values.empty())
        << "factor storage must be populated even for singular matrix";

    // Attempt a solve — should not crash (result may be garbage for the
    // singular variable, but the call must return without error)
    double rhs[3] = {1.0, 0.0, 1.0};
    int solve_status = solver.solve(fk, ctrl, info, rhs, 3);
    EXPECT_EQ(solve_status, 0) << "solve must not return an error code";
}

// ---------------------------------------------------------------------------
// Singular.NoSolveAfterStoppedFactor
//
//  continue_on_singular lets a solve go on with a finished factor that has
//  zero pivots. A factorisation that stops with an error (a scaling that finds
//  no matching, a matrix that is not positive definite) has no factor, also
//  when the same FactorKeep held one of other values before: the solve must
//  return an error and leave the right-hand sides alone.
// ---------------------------------------------------------------------------
namespace {

// Tridiagonal, n x n, off-diagonal entries 1.
CscLower tridiagonal(const std::vector<double> &diagonal) {
    const int n = static_cast<int>(diagonal.size());
    CscLower A;
    A.n = n;
    A.col_ptr.push_back(0);
    for (int j = 0; j < n; ++j) {
        A.row_idx.push_back(j);
        A.values.push_back(diagonal[static_cast<std::size_t>(j)]);
        if (j + 1 < n) {
            A.row_idx.push_back(j + 1);
            A.values.push_back(1.0);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

void expect_no_solve(const CscLower &good, const CscLower &bad, const Control &ctrl,
                     FactorStatus status, ErrorCode error) {
    for (const bool used : {false, true}) {
        SCOPED_TRACE(used ? "after a factor of other values" : "new FactorKeep");
        Solver solver;
        Info info;
        const auto ak = solver.analyse(good, ctrl, info);
        ASSERT_NE(ak.get(), nullptr);
        FactorKeep fk;
        NumericWorkspace ws;
        if (used) {
            ASSERT_EQ(solver.factor(*ak, good, ctrl, info, fk, ws), FactorStatus::Success);
        }
        ASSERT_EQ(solver.factor(*ak, bad, ctrl, info, fk, ws), status);
        ASSERT_EQ(info.status, error);
        ASSERT_TRUE(fk.factor_values.empty()) << "premise: no factor";
        for (const int nrhs : {1, 3}) {
            const std::vector<double> b(static_cast<std::size_t>(good.n * nrhs), 1.0);
            std::vector<double> x = b;
            SolveWorkspace sws;
            EXPECT_NE(solver.solve(fk, ctrl, info, x.data(), static_cast<int>(good.n), nrhs, sws), 0);
            EXPECT_NE(info.status, ErrorCode::Success);
            EXPECT_EQ(x, b);
        }
    }
}

} // namespace

TEST(Singular, NoSolveAfterStoppedFactor) {
    Control ctrl;
    ctrl.continue_on_singular = true;

    // Row and column 3 all zero: no matching to scale with.
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.scaling     = ScalingMethod::Matching;
    ctrl.matching_required = true;
    const CscLower good = tridiagonal({4.0, -4.0, 4.0, -4.0, 4.0, -4.0});
    CscLower       bad  = good;
    for (Int j = 0; j < bad.n; ++j)
        for (Int p = bad.col_ptr[static_cast<std::size_t>(j)]; p < bad.col_ptr[static_cast<std::size_t>(j) + 1]; ++p)
            if (j == 3 || bad.row_idx[static_cast<std::size_t>(p)] == 3) bad.values[static_cast<std::size_t>(p)] = 0.0;
    {
        SCOPED_TRACE("no matching");
        expect_no_solve(good, bad, ctrl, FactorStatus::Singular, ErrorCode::SingularMatrix);
    }

    ctrl.matrix_type = MatrixType::RealSymmetricPositiveDefinite;
    ctrl.scaling     = ScalingMethod::None;
    {
        SCOPED_TRACE("not positive definite");
        expect_no_solve(tridiagonal({4.0, 4.0, 4.0, 4.0, 4.0, 4.0}), tridiagonal({4.0, 4.0, 4.0, -4.0, 4.0, 4.0}), ctrl,
                        FactorStatus::NotPositiveDefinite, ErrorCode::NotPositiveDefinite);
    }
}

// A positive semidefinite matrix with an empty row, scaled by a matching: a
// factor with one zero eigenvalue, as without scaling.
TEST(Singular, SemidefiniteEmptyRowWithMatchingScaling) {
    CscLower A = tridiagonal({4.0, 4.0, 4.0, 0.0, 4.0, 4.0});
    for (Int j = 0; j < A.n; ++j)
        for (Int p = A.col_ptr[static_cast<std::size_t>(j)]; p < A.col_ptr[static_cast<std::size_t>(j) + 1]; ++p)
            if (j == 3 || A.row_idx[static_cast<std::size_t>(p)] == 3) A.values[static_cast<std::size_t>(p)] = 0.0;
    std::vector<FactorStatus> status;
    std::vector<int> raised;
    for (const ScalingMethod scaling : {ScalingMethod::None, ScalingMethod::Matching}) {
        Control ctrl;
        ctrl.matrix_type = MatrixType::RealSymmetricPositiveDefinite;
        ctrl.scaling     = scaling;
        Solver solver;
        Info info;
        const auto ak = solver.analyse(A, ctrl, info);
        ASSERT_NE(ak.get(), nullptr);
        FactorKeep fk;
        NumericWorkspace ws;
        status.push_back(solver.factor(*ak, A, ctrl, info, fk, ws));
        raised.push_back(info.static_pivots);
    }
    EXPECT_EQ(status[1], status[0]);
    EXPECT_EQ(raised[1], raised[0]);
}
