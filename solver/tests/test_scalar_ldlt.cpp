#include "optional_libraries.hpp"
#include "smf/scalar_ldlt.hpp"
#include "smf/analysis.hpp"
#include "smf/diagnostics.hpp"
#include "smf/pivot_order.hpp"
#include "smf/solver.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <utility>
#include <vector>

namespace smf {
namespace {

// Lower CSC from (row, col) -> value with row >= col.
CscLower from_map(Int n, const std::map<std::pair<Int, Int>, double> &colrow) {
    CscLower A;
    A.n = n;
    A.col_ptr.assign(static_cast<std::size_t>(n) + 1, 0);
    for (const auto &[cr, v] : colrow) {
        (void)v;
        ++A.col_ptr[static_cast<std::size_t>(cr.first) + 1];
    }
    for (Int j = 0; j < n; ++j)
        A.col_ptr[static_cast<std::size_t>(j) + 1] += A.col_ptr[static_cast<std::size_t>(j)];
    for (const auto &[cr, v] : colrow) { // ordered by column, then row
        A.row_idx.push_back(cr.second);
        A.values.push_back(v);
    }
    return A;
}

// Quasi-definite [H A^T; A -D]: H diagonally dominant with a random sparse
// pattern, A random, D a positive diagonal.
CscLower quasi_definite(Int nx, Int m, unsigned seed, double dual_diag = 1e-2) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> val(-1.0, 1.0);
    std::uniform_int_distribution<Int> col(0, nx - 1);
    std::map<std::pair<Int, Int>, double> e; // (col, row)
    std::vector<double> rowsum(static_cast<std::size_t>(nx), 0.0);
    for (Int k = 0; k < 2 * nx; ++k) {
        Int i = col(gen), j = col(gen);
        if (i == j) continue;
        if (i < j) std::swap(i, j);
        if (e.count({j, i})) continue;
        const double v = val(gen);
        e[{j, i}] = v;
        rowsum[static_cast<std::size_t>(i)] += std::abs(v);
        rowsum[static_cast<std::size_t>(j)] += std::abs(v);
    }
    for (Int i = 0; i < nx; ++i) e[{i, i}] = rowsum[static_cast<std::size_t>(i)] + 1.0;
    for (Int r = 0; r < m; ++r) {
        for (int k = 0; k < 3; ++k) e[{col(gen), nx + r}] = val(gen);
        e[{nx + r, nx + r}] = -dual_diag;
    }
    return from_map(nx + m, e);
}

std::vector<double> multiply(const CscLower &A, const std::vector<double> &x) {
    std::vector<double> y(x.size(), 0.0);
    for (Int c = 0; c < A.n; ++c)
        for (Int p = A.col_ptr[static_cast<std::size_t>(c)]; p < A.col_ptr[static_cast<std::size_t>(c) + 1]; ++p) {
            const Int r = A.row_idx[static_cast<std::size_t>(p)];
            const double v = A.values[static_cast<std::size_t>(p)];
            y[static_cast<std::size_t>(r)] += v * x[static_cast<std::size_t>(c)];
            if (r != c) y[static_cast<std::size_t>(c)] += v * x[static_cast<std::size_t>(r)];
        }
    return y;
}

double solve_error(const CscLower &A, const ScalarLdlt &f) {
    std::vector<double> x(static_cast<std::size_t>(A.n));
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = 1.0 + 0.01 * static_cast<double>(i % 17);
    std::vector<double> b = multiply(A, x), work;
    f.solve(b.data(), work);
    double err = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) err = std::max(err, std::abs(b[i] - x[i]));
    return err;
}

TEST(ScalarLdlt, TridiagonalPositiveDefinite) {
    SMF_NEEDS_AMD();
    const Int n = 50;
    std::map<std::pair<Int, Int>, double> e;
    for (Int i = 0; i < n; ++i) {
        e[{i, i}] = 4.0;
        if (i + 1 < n) e[{i, i + 1}] = -1.0;
    }
    const CscLower A = from_map(n, e);
    ScalarLdlt f;
    ASSERT_EQ(f.analyse(A), ErrorCode::Success);
    ASSERT_EQ(f.factor(A.values), ErrorCode::Success);
    EXPECT_EQ(f.num_negative(), 0);
    EXPECT_EQ(f.zero_pivot(), -1);
    EXPECT_EQ(f.factor_entries(), n - 1); // no fill in any elimination order AMD picks for a path
    EXPECT_LT(solve_error(A, f), 1e-12);
}

TEST(ScalarLdlt, QuasiDefiniteInertiaAndSolve) {
    SMF_NEEDS_AMD();
    for (unsigned seed = 1; seed <= 5; ++seed) {
        const Int nx = 120, m = 70;
        const CscLower A = quasi_definite(nx, m, seed);
        ScalarLdlt f;
        ASSERT_EQ(f.analyse(A), ErrorCode::Success);
        ASSERT_EQ(f.factor(A.values), ErrorCode::Success);
        EXPECT_EQ(f.num_negative(), m) << "seed " << seed;
        EXPECT_LT(solve_error(A, f), 1e-9) << "seed " << seed;
        Int neg = 0;
        for (double d : f.diagonal()) neg += d < 0.0 ? 1 : 0;
        EXPECT_EQ(neg, m);
    }
}

TEST(ScalarLdlt, RefactorReusesTheAnalysis) {
    SMF_NEEDS_AMD();
    CscLower A = quasi_definite(80, 40, 7);
    ScalarLdlt f;
    ASSERT_EQ(f.analyse(A), ErrorCode::Success);
    ASSERT_EQ(f.factor(A.values), ErrorCode::Success);
    const LongInt entries = f.factor_entries();
    for (int round = 0; round < 3; ++round) {
        // Scale the diagonals as an interior-point iteration would.
        for (Int c = 0; c < A.n; ++c) {
            const Int p = A.col_ptr[static_cast<std::size_t>(c)];
            A.values[static_cast<std::size_t>(p)] *= (c < 80 ? 10.0 : 0.1);
        }
        ASSERT_EQ(f.factor(A.values), ErrorCode::Success);
        EXPECT_EQ(f.factor_entries(), entries);
        EXPECT_EQ(f.num_negative(), 40);
        EXPECT_LT(solve_error(A, f), 1e-7) << "round " << round;
    }
}

TEST(ScalarLdlt, MissingDiagonalEntriesAreZeros) {
    SMF_NEEDS_AMD();
    // [2 1; 1 0] with the (1,1) entry not stored: pivots 2 and -1/2.
    const CscLower A = from_map(2, {{{0, 0}, 2.0}, {{0, 1}, 1.0}});
    ScalarLdlt f;
    ASSERT_EQ(f.analyse(A), ErrorCode::Success);
    ASSERT_EQ(f.factor(A.values), ErrorCode::Success);
    EXPECT_EQ(f.num_negative(), 1);
    EXPECT_LT(solve_error(A, f), 1e-14);
}

TEST(ScalarLdlt, ZeroPivotStopsTheFactorization) {
    SMF_NEEDS_AMD();
    // [0 1; 1 0] needs a 2x2 pivot.
    const CscLower A = from_map(2, {{{0, 0}, 0.0}, {{0, 1}, 1.0}, {{1, 1}, 0.0}});
    ScalarLdlt f;
    ASSERT_EQ(f.analyse(A), ErrorCode::Success);
    EXPECT_EQ(f.factor(A.values), ErrorCode::SingularMatrix);
    EXPECT_GE(f.zero_pivot(), 0);
    EXPECT_LT(f.zero_pivot(), 2);
    // A later factorization with usable values succeeds.
    std::vector<double> v = {3.0, 1.0, -2.0};
    ASSERT_EQ(f.factor(v), ErrorCode::Success);
    EXPECT_EQ(f.zero_pivot(), -1);
    EXPECT_EQ(f.num_negative(), 1);
}

TEST(ScalarLdlt, PivotWithOverflowingReciprocalStops) {
    SMF_NEEDS_AMD();
    const CscLower A = from_map(1, {{{0, 0}, 1e-310}});
    ScalarLdlt f;
    ASSERT_EQ(f.analyse(A), ErrorCode::Success);
    EXPECT_EQ(f.factor(A.values), ErrorCode::SingularMatrix);
    EXPECT_EQ(f.zero_pivot(), 0);
}

TEST(ScalarLdlt, RejectsBadInput) {
    SMF_NEEDS_AMD();
    ScalarLdlt f;
    std::vector<double> none;
    EXPECT_EQ(f.factor(none), ErrorCode::NotInitialised);
    CscLower A = from_map(3, {{{0, 0}, 1.0}, {{0, 1}, 1.0}, {{0, 2}, 1.0}, {{1, 1}, 1.0}, {{2, 2}, 1.0}});
    std::swap(A.row_idx[1], A.row_idx[2]); // rows of column 0 out of order
    EXPECT_EQ(f.analyse(A), ErrorCode::IllegalValue);
}

TEST(ScalarLdlt, EmptyMatrix) {
    CscLower A;
    A.col_ptr = {0};
    ScalarLdlt f;
    ASSERT_EQ(f.analyse(A), ErrorCode::Success);
    std::vector<double> none, work;
    EXPECT_EQ(f.factor(none), ErrorCode::Success);
    f.solve(nullptr, work);
    EXPECT_EQ(f.factor_entries(), 0);
}

// ---- through Solver (Control::scalar_ldlt)

Control scalar_control() {
    Control c;
    c.ordering = OrderingMethod::AMD;
    c.scalar_ldlt = true;
    return c;
}

double solver_error(const Solver &solver, const CscLower &A, const FactorKeep &fk, const Control &c) {
    std::vector<double> x(static_cast<std::size_t>(A.n));
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = 1.0 + 0.01 * static_cast<double>(i % 17);
    std::vector<double> b = multiply(A, x);
    Info info;
    SolveWorkspace sws;
    if (solver.solve(fk, c, info, b.data(), static_cast<int>(A.n), 1, sws) != 0) return 1e300;
    double err = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) err = std::max(err, std::abs(b[i] - x[i]));
    return err;
}

TEST(ScalarLdltSolver, FactorTakesTheScalarPath) {
    const Int nx = 150, m = 90;
    CscLower A = quasi_definite(nx, m, 11);
    const Control c = scalar_control();
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, c, info);
    ASSERT_TRUE(ak);
    ASSERT_TRUE(ak->scalar);
    FactorKeep fk;
    NumericWorkspace nws;
    for (int round = 0; round < 3; ++round) {
        ASSERT_EQ(solver.factor(*ak, std::span<const double>(A.values), c, info, fk, nws), FactorStatus::Success);
        EXPECT_EQ(info.scalar_path, 1);
        EXPECT_EQ(info.scalar_fallbacks, 0);
        EXPECT_EQ(info.num_negative, m);
        EXPECT_EQ(info.num_positive, nx);
        EXPECT_EQ(info.delayed_pivots, 0);
        EXPECT_TRUE(fk.scalar_active);
        EXPECT_GT(count_factor_entries(fk), 0);
        EXPECT_LT(solver_error(solver, A, fk, c), 1e-9);
        EXPECT_EQ(realized_pivot_order(*ak, fk).perm.size(), static_cast<std::size_t>(A.n));
        for (Int col = 0; col < A.n; ++col)
            A.values[static_cast<std::size_t>(A.col_ptr[static_cast<std::size_t>(col)])] *= (col < nx ? 3.0 : 0.5);
    }
    // The matrix-update overload and the analysed values themselves.
    ASSERT_EQ(solver.factor(*ak, A, c, info, fk, nws), FactorStatus::Success);
    EXPECT_EQ(info.scalar_path, 1);
    EXPECT_LT(solver_error(solver, A, fk, c), 1e-9);
    FactorKeep fk0;
    ASSERT_EQ(solver.factor(*ak, c, info, fk0), FactorStatus::Success);
    EXPECT_EQ(info.scalar_path, 1);

    // Several right-hand sides with a leading dimension above n.
    const int n = static_cast<int>(A.n), ldb = n + 3;
    std::vector<double> x(static_cast<std::size_t>(n), 0.0), B(static_cast<std::size_t>(ldb) * 2, -7.0);
    for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(i)] = std::sin(0.1 * i);
    const std::vector<double> b = multiply(A, x);
    for (int r = 0; r < 2; ++r)
        for (int i = 0; i < n; ++i) B[static_cast<std::size_t>(r * ldb + i)] = (r + 1) * b[static_cast<std::size_t>(i)];
    SolveWorkspace sws;
    ASSERT_EQ(solver.solve(fk, c, info, std::span<double>(B), 2, ldb, sws), 0);
    for (int r = 0; r < 2; ++r) {
        for (int i = 0; i < n; ++i)
            EXPECT_NEAR(B[static_cast<std::size_t>(r * ldb + i)], (r + 1) * x[static_cast<std::size_t>(i)], 1e-9);
        EXPECT_EQ(B[static_cast<std::size_t>(r * ldb + n)], -7.0);
    }
    // Partial solves are the multifrontal factor's.
    std::vector<double> y = b;
    EXPECT_EQ(solver.solve(fk, c, info, y.data(), n, 1, sws, SolveJob::Forward),
              static_cast<int>(ErrorCode::FeatureNotAvailable));
}

TEST(ScalarLdltSolver, SameAnswerAsTheMultifrontalPath) {
    const CscLower A = quasi_definite(200, 120, 23);
    Control c = scalar_control();
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, c, info);
    ASSERT_TRUE(ak);
    FactorKeep fk;
    NumericWorkspace nws;
    ASSERT_EQ(solver.factor(*ak, std::span<const double>(A.values), c, info, fk, nws), FactorStatus::Success);
    ASSERT_EQ(info.scalar_path, 1);
    const int neg = info.num_negative;
    EXPECT_LT(solver_error(solver, A, fk, c), 1e-9);
    // The same FactorKeep, switch off: the multifrontal factor replaces it.
    c.scalar_ldlt = false;
    ASSERT_EQ(solver.factor(*ak, std::span<const double>(A.values), c, info, fk, nws), FactorStatus::Success);
    EXPECT_EQ(info.scalar_path, 0);
    EXPECT_FALSE(fk.scalar_active);
    EXPECT_EQ(info.num_negative, neg);
    EXPECT_LT(solver_error(solver, A, fk, c), 1e-9);
    // And back.
    c.scalar_ldlt = true;
    ASSERT_EQ(solver.factor(*ak, std::span<const double>(A.values), c, info, fk, nws), FactorStatus::Success);
    EXPECT_EQ(info.scalar_path, 1);
    EXPECT_LT(solver_error(solver, A, fk, c), 1e-9);
}

TEST(ScalarLdltSolver, FallsBackAtAZeroPivotAndStaysThere) {
    // Saddle point with a zero (2,2) block: no order of 1x1 pivots works
    // for every row, the multifrontal path takes 2x2 pivots.
    const Int nx = 6, m = 6;
    std::map<std::pair<Int, Int>, double> e;
    for (Int i = 0; i < nx; ++i) e[{i, i}] = 0.0;
    for (Int r = 0; r < m; ++r) {
        e[{r, nx + r}] = 1.0 + 0.1 * r;
        e[{nx + r, nx + r}] = 0.0;
    }
    const CscLower A = from_map(nx + m, e);
    const Control c = scalar_control();
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, c, info);
    ASSERT_TRUE(ak);
    FactorKeep fk;
    NumericWorkspace nws;
    ASSERT_EQ(solver.factor(*ak, std::span<const double>(A.values), c, info, fk, nws), FactorStatus::Success);
    EXPECT_EQ(info.scalar_path, 0);
    EXPECT_EQ(info.scalar_fallbacks, 1);
    EXPECT_FALSE(fk.scalar_active);
    EXPECT_EQ(info.num_negative, m);
    EXPECT_LT(solver_error(solver, A, fk, c), 1e-12);
    // The next factorization of this analysis does not try again.
    ASSERT_EQ(solver.factor(*ak, std::span<const double>(A.values), c, info, fk, nws), FactorStatus::Success);
    EXPECT_EQ(info.scalar_path, 0);
    EXPECT_EQ(info.scalar_fallbacks, 0);
    EXPECT_LT(solver_error(solver, A, fk, c), 1e-12);
}

TEST(ScalarLdltSolver, DuplicateAndUnsortedInputEntries) {
    // The caller's pattern has column 0's rows out of order and (1,1) twice.
    CscLower A;
    A.n = 3;
    A.col_ptr = {0, 3, 6, 7};
    A.row_idx = {2, 0, 1, 1, 2, 1, 2};
    A.values = {0.5, 4.0, 1.0, 2.0, 0.25, 1.0, -1.0};
    const CscLower clean =
        from_map(3, {{{0, 0}, 4.0}, {{0, 1}, 1.0}, {{0, 2}, 0.5}, {{1, 1}, 3.0}, {{1, 2}, 0.25}, {{2, 2}, -1.0}});
    const Control c = scalar_control();
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, c, info);
    ASSERT_TRUE(ak);
    FactorKeep fk;
    NumericWorkspace nws;
    ASSERT_EQ(solver.factor(*ak, std::span<const double>(A.values), c, info, fk, nws), FactorStatus::Success);
    EXPECT_EQ(info.scalar_path, 1);
    EXPECT_EQ(info.num_negative, 1);
    EXPECT_LT(solver_error(solver, clean, fk, c), 1e-13);
}

TEST(ScalarLdltSolver, CopiedFactorKeepStaysValid) {
    CscLower A = quasi_definite(60, 30, 5);
    const Control c = scalar_control();
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, c, info);
    ASSERT_TRUE(ak);
    FactorKeep fk;
    NumericWorkspace nws;
    ASSERT_EQ(solver.factor(*ak, std::span<const double>(A.values), c, info, fk, nws), FactorStatus::Success);
    const FactorKeep old = fk;
    const CscLower A0 = A;
    for (Int col = 0; col < A.n; ++col)
        A.values[static_cast<std::size_t>(A.col_ptr[static_cast<std::size_t>(col)])] *= 5.0;
    ASSERT_EQ(solver.factor(*ak, std::span<const double>(A.values), c, info, fk, nws), FactorStatus::Success);
    EXPECT_LT(solver_error(solver, A0, old, c), 1e-9);
    EXPECT_LT(solver_error(solver, A, fk, c), 1e-9);
}

TEST(ScalarLdltSolver, DiagonalRegularizationTakesTheMultifrontalPath) {
    // [[2,1],[1,-2]] with signs (+,-) and tolerance 0.5 (max|A| = 2) is
    // [[3,1],[1,-3]]: the right-hand side (4,-2) gives (1,1).
    const CscLower A = from_map(2, {{{0, 0}, 2.0}, {{0, 1}, 1.0}, {{1, 1}, -2.0}});
    const std::vector<int8_t> signs = {1, -1};
    Control c = scalar_control();
    c.scaling = ScalingMethod::None;
    c.reg_diag_sign = signs.data();
    c.reg_diag_tol = 0.5;
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, c, info);
    ASSERT_TRUE(ak);
    FactorKeep fk;
    NumericWorkspace nws;
    ASSERT_EQ(solver.factor(*ak, std::span<const double>(A.values), c, info, fk, nws), FactorStatus::Success);
    EXPECT_EQ(info.scalar_path, 0);
    EXPECT_EQ(info.scalar_fallbacks, 0);
    std::vector<double> b = {4.0, -2.0};
    SolveWorkspace sws;
    ASSERT_EQ(solver.solve(fk, c, info, b.data(), 2, 1, sws), 0);
    EXPECT_NEAR(b[0], 1.0, 1e-12);
    EXPECT_NEAR(b[1], 1.0, 1e-12);
}

TEST(ScalarLdltSolver, TimingsAreRecorded) {
    const CscLower A = quasi_definite(60, 30, 9);
    const Control c = scalar_control();
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, c, info);
    ASSERT_TRUE(ak);
    FactorKeep fk;
    NumericWorkspace nws;
    info.factor_seconds = 1e9; // a stale value from another factorization
    ASSERT_EQ(solver.factor(*ak, std::span<const double>(A.values), c, info, fk, nws), FactorStatus::Success);
    ASSERT_EQ(info.scalar_path, 1);
    EXPECT_GE(info.factor_seconds, 0.0);
    EXPECT_LT(info.factor_seconds, 1e3);
    info.solve_seconds = 5.0; // solves accumulate
    std::vector<double> b(static_cast<std::size_t>(A.n), 1.0);
    SolveWorkspace sws;
    ASSERT_EQ(solver.solve(fk, c, info, b.data(), static_cast<int>(A.n), 1, sws), 0);
    EXPECT_GE(info.solve_seconds, 5.0);
    EXPECT_LT(info.solve_seconds, 6.0);
}

TEST(ScalarLdltSolver, OffByDefault) {
    const CscLower A = quasi_definite(40, 20, 3);
    Control c;
    c.ordering = OrderingMethod::AMD;
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, c, info);
    ASSERT_TRUE(ak);
    EXPECT_FALSE(ak->scalar);
    FactorKeep fk;
    NumericWorkspace nws;
    ASSERT_EQ(solver.factor(*ak, std::span<const double>(A.values), c, info, fk, nws), FactorStatus::Success);
    EXPECT_EQ(info.scalar_path, 0);
    EXPECT_FALSE(fk.scalar_active);
}

} // namespace
} // namespace smf
