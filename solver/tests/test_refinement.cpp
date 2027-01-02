#include "optional_libraries.hpp"
#include "../benchmarks/common/replay_refine.hpp"
#include "../benchmarks/common/validation.hpp"
#include "smf/analysis.hpp"
#include "smf/control.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/info.hpp"
#include "smf/matrix_market.hpp"
#include "smf/refinement.hpp"
#include "smf/scaling.hpp"
#include "smf/scaling_matching.hpp"
#include "smf/solver.hpp"
#include "smf/workspace.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

using namespace smf;

namespace {

// Badly scaled 4x4 indefinite KKT-like matrix with scales spanning 1e-6 to 1e6:
CscLower make_badly_scaled_indef(double scale_factor = 1e6) {
    CscLower A;
    A.n = 4;
    A.col_ptr = {0, 3, 6, 8, 9};
    A.row_idx = {
        0, 1, 2,
        1, 2, 3,
        2, 3,
        3
    };
    const double s = scale_factor;
    const double inv_s = 1.0 / scale_factor;
    // Let D_scale = diag(s, inv_s, s, inv_s), and base matrix B = [[4, 1, 2, 0], [1, -3, 0.5, 1], [2, 0.5, 0, 2], [0, 1, 2, -1]]
    // A_ij = d_i * B_ij * d_j
    const double d[4] = {s, inv_s, s, inv_s};
    A.values = {
        d[0] * 4.0 * d[0], d[1] * 1.0 * d[0], d[2] * 2.0 * d[0],
        d[1] * (-3.0) * d[1], d[2] * 0.5 * d[1], d[3] * 1.0 * d[1],
        d[2] * 0.0 * d[2], d[3] * 2.0 * d[2],
        d[3] * (-1.0) * d[3]
    };
    return A;
}

} // namespace

TEST(Refinement, OriginalSystemAfterScaling) {
    CscLower A = make_badly_scaled_indef(1e7);
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.scaling = ScalingMethod::Equilibration;
    ctrl.refinement_max_iters = 5;

    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);

    NumericWorkspace nws;
    SolveWorkspace sws;
    FactorKeep fk;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, nws), FactorStatus::Success);
    ASSERT_EQ(fk.scale.size(), 4u);
    for (double s : fk.scale) {
        EXPECT_GT(s, 0.0);
        EXPECT_TRUE(std::isfinite(s));
    }

    // Manufactured solution x_true = [1e-7, 1e7, -2e-7, 3e7]
    std::vector<double> x_true = {1e-7, 1e7, -2e-7, 3e7};
    std::vector<double> b(4, 0.0);
    for (int j = 0; j < 4; ++j) {
        for (Int p = A.col_ptr[j]; p < A.col_ptr[j + 1]; ++p) {
            int i = A.row_idx[p];
            double v = A.values[p];
            b[i] += v * x_true[j];
            if (i != j) b[j] += v * x_true[i];
        }
    }

    // Perturb initial x slightly so refinement must run at least 1 iteration and converge
    std::vector<double> x = b;
    ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), 4, 1, sws), 0);
    std::vector<double> x_perturbed = x;
    x_perturbed[0] *= (1.0 + 1e-6);
    x_perturbed[1] *= (1.0 - 1e-6);

    RefinementResult rr = refine(A, fk, ctrl, b, x_perturbed, 1, sws);
    EXPECT_EQ(rr.status, ErrorCode::Success);
    EXPECT_GE(rr.iterations, 1);
    EXPECT_LE(rr.eta_inf, 1e-10);
    EXPECT_LE(rr.omega, 1e-8);

    auto val = smf::bench::validate(A, b, x_perturbed, 1);
    EXPECT_TRUE(smf::bench::is_qualified_validation(val));
}

namespace {

// n x n symmetric matrix with a full diagonal and about `per_col` entries
// below it in each column, |a_ij| = 10^U(-span, span).
CscLower random_symmetric(int n, int per_col, double span, std::mt19937 &rng) {
    std::uniform_real_distribution<double> exponent(-span, span);
    std::uniform_int_distribution<int> coin(0, 1);
    CscLower A;
    A.n = n;
    A.col_ptr = {0};
    for (int j = 0; j < n; ++j) {
        std::vector<int> rows{j};
        for (int k = 0; k < per_col && j + 1 < n; ++k)
            rows.push_back(std::uniform_int_distribution<int>(j + 1, n - 1)(rng));
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        for (int i : rows) {
            A.row_idx.push_back(i);
            A.values.push_back((coin(rng) ? 1.0 : -1.0) * std::pow(10.0, exponent(rng)));
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// The definitions on the dense matrix, in extended precision.
BackwardError dense_backward_error(const CscLower &A, const std::vector<double> &b,
                                   const std::vector<double> &x) {
    const int n = static_cast<int>(A.n);
    std::vector<long double> D(static_cast<std::size_t>(n) * n, 0.0L);
    for (int j = 0; j < n; ++j)
        for (Int p = A.col_ptr[j]; p < A.col_ptr[j + 1]; ++p)
            D[static_cast<std::size_t>(j) * n + A.row_idx[p]] = D[static_cast<std::size_t>(A.row_idx[p]) * n + j] =
                A.values[p];
    long double r_inf = 0, a_inf = 0, x_inf = 0, b_inf = 0, omega = 0;
    for (int i = 0; i < n; ++i) {
        long double r = b[i], den = std::fabs(static_cast<long double>(b[i])), row = 0;
        for (int j = 0; j < n; ++j) {
            const long double a = D[static_cast<std::size_t>(i) * n + j];
            r -= a * x[j];
            den += std::fabs(a * x[j]);
            row += std::fabs(a);
        }
        r_inf = std::max(r_inf, std::fabs(r));
        a_inf = std::max(a_inf, row);
        x_inf = std::max(x_inf, std::fabs(static_cast<long double>(x[i])));
        b_inf = std::max(b_inf, std::fabs(static_cast<long double>(b[i])));
        if (den > 0) omega = std::max(omega, std::fabs(r) / den);
    }
    const long double den = a_inf * x_inf + b_inf;
    return {static_cast<double>(den > 0 ? r_inf / den : 0.0L), static_cast<double>(omega)};
}

} // namespace

namespace {

struct Factored {
    CscLower A;
    Control ctrl;
    std::unique_ptr<AnalysisKeep> ak;
    FactorKeep fk;
};

void factor_indefinite(const CscLower &A, Factored &f) {
    f.A = A;
    f.ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    Solver solver;
    Info info;
    NumericWorkspace nws;
    f.ak = solver.analyse(f.A, f.ctrl, info);
    ASSERT_NE(f.ak.get(), nullptr);
    ASSERT_EQ(solver.factor(*f.ak, f.A, f.ctrl, info, f.fk, nws), FactorStatus::Success);
}

} // namespace

// The one-pass FP64 backward errors against the definitions on the dense
// matrix, for solutions perturbed by 1e-12 ... 1e-2.
TEST(Refinement, BackwardErrorMatchesDenseReference) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    SolveWorkspace ws;
    for (int n : {1, 2, 7, 40}) {
        for (double noise : {1e-12, 1e-9, 1e-6, 1e-2}) {
            SCOPED_TRACE("n " + std::to_string(n) + ", noise " + std::to_string(noise));
            const CscLower A = random_symmetric(n, 4, 4.0, rng);
            std::vector<double> x(static_cast<std::size_t>(n)), b(static_cast<std::size_t>(n));
            for (double &v : x) v = unit(rng) * std::pow(10.0, 3.0 * unit(rng));
            smf::bench::sym_matvec(A, A.values, x.data(), b.data());
            for (double &v : x) v *= 1.0 + noise * unit(rng);
            const BackwardError ref = dense_backward_error(A, b, x);
            const BackwardError got = backward_error(A, A.values, b, x, ws);
            EXPECT_NEAR(got.omega, ref.omega, 1e-14 + 1e-10 * ref.omega);
            EXPECT_NEAR(got.eta_inf, ref.eta_inf, 1e-14 + 1e-10 * ref.eta_inf);
            EXPECT_LE(got.eta_inf, got.omega * (1.0 + 1e-10));
            const auto val = smf::bench::validate(A, b, x, 1);
            EXPECT_NEAR(got.omega, val.omega, 1e-14 + 1e-10 * val.omega);
            EXPECT_NEAR(got.eta_inf, val.eta_inf, 1e-14 + 1e-10 * val.eta_inf);
        }
    }
}

TEST(Refinement, BackwardErrorSpecialCases) {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    SolveWorkspace ws;
    // Row and column 2 are empty.
    CscLower A;
    A.n = 3;
    A.col_ptr = {0, 2, 3, 3};
    A.row_idx = {0, 1, 1};
    A.values = {2.0, 1.0, 3.0};
    // Zero right-hand side, zero solution: no error, not 0 / 0.
    BackwardError e = backward_error(A, A.values, std::vector<double>(3, 0.0), std::vector<double>(3, 0.0), ws);
    EXPECT_EQ(e.omega, 0.0);
    EXPECT_EQ(e.eta_inf, 0.0);
    // Zero right-hand side, wrong solution: row 0 is off by its whole size.
    e = backward_error(A, A.values, std::vector<double>(3, 0.0), std::vector<double>{1.0, 0.0, 0.0}, ws);
    EXPECT_EQ(e.omega, 1.0);
    // A right-hand side that the empty row cannot produce.
    e = backward_error(A, A.values, std::vector<double>{2.0, 1.0, 5.0}, std::vector<double>{1.0, 0.0, 0.0}, ws);
    EXPECT_EQ(e.omega, 1.0);
    // Not finite anywhere, the empty column included.
    const std::vector<double> good{2.0, 1.0, 0.0};
    for (double bad : {nan, inf, -inf}) {
        for (int i = 0; i < 3; ++i) {
            std::vector<double> x{1.0, 0.0, 0.0};
            x[static_cast<std::size_t>(i)] = bad;
            EXPECT_EQ(backward_error(A, A.values, good, x, ws).omega, inf);
        }
        std::vector<double> v = A.values;
        v[0] = bad;
        EXPECT_EQ(backward_error(A, v, good, std::vector<double>{1.0, 0.0, 0.0}, ws).omega, inf);
    }
    // The values are the ones given, not the matrix' own.
    CscLower pattern = A;
    pattern.values.clear();
    EXPECT_EQ(backward_error(pattern, A.values, good, std::vector<double>{1.0, 0.0, 0.0}, ws).omega, 0.0);
    // Rows outside the lower triangle.
    for (Int row : {Int{-1}, Int{0}, Int{3}}) {
        pattern = A;
        pattern.row_idx[2] = row;
        EXPECT_EQ(backward_error(pattern, A.values, good, std::vector<double>{1.0, 0.0, 0.0}, ws).omega, inf);
        FactorKeep none;
        std::vector<double> x{1.0, 0.0, 0.0};
        EXPECT_EQ(check_and_refine(pattern, A.values, none, Control{}, good, x, 1, ws).status, ErrorCode::IllegalValue);
        EXPECT_EQ(x, (std::vector<double>{1.0, 0.0, 0.0}));
    }
}

// A product that overflows in a row after one with an error of its own: the
// residual and the denominator are both infinite there.
TEST(Refinement, OverflowInALaterRowIsNotAccurate) {
    const double inf = std::numeric_limits<double>::infinity();
    CscLower A;
    A.n = 2;
    A.col_ptr = {0, 1, 2};
    A.row_idx = {0, 1};
    A.values = {1.0, 1e200};
    const std::vector<double> b{1.0, 1.0, 1.0, 1.0};
    std::vector<double> x{1.0 + 1e-15, 1e200, 1.0 + 1e-15, 1e-200};
    SolveWorkspace ws;
    EXPECT_EQ(backward_error(A, A.values, std::span(b).first(2), std::span(x).first(2), ws).omega, inf);
    Control only;
    only.refinement_max_iters = 0;
    FactorKeep none;
    for (int nrhs : {1, 2}) {
        SCOPED_TRACE(nrhs);
        const RefinementResult rr = check_and_refine(A, A.values, none, only, b, x, nrhs, ws);
        EXPECT_EQ(rr.status, ErrorCode::MaxIterations);
        EXPECT_EQ(rr.omega, inf);
    }
}

// ||A|| ||x|| + ||b|| overflows while every row stays finite. The normwise
// error is still the one of the definition, not r / inf = 0. omega passes in
// both systems, so only the normwise error can fail them.
TEST(Refinement, LargeValuesDoNotHideTheNormwiseError) {
    struct Case {
        const char *name;
        std::vector<Int> col_ptr, row_idx;
        std::vector<double> values, b, x;
        double eta_min, eta_max;
    };
    const Case cases[] = {
        {"product", {0, 1, 2}, {0, 1}, {1e308, 1.0}, {5e307, 2.0}, {0.500000005, 2.0}, 1.999e-9, 2.001e-9},
        // ||A|| = 2e308 is itself out of range: eta (2.5e-9) may come out larger.
        {"norm", {0, 2, 3}, {0, 1, 1}, {1e308, 1e308, -1e308}, {2e307, 0.0}, {0.1 * (1.0 + 1e-8), 0.1}, 2.499e-9, 3e-9},
    };
    Control only;
    only.refinement_max_iters = 0;
    const FactorKeep none;
    SolveWorkspace ws;
    for (const Case &c : cases) {
        SCOPED_TRACE(c.name);
        CscLower A;
        A.n = 2;
        A.col_ptr = c.col_ptr;
        A.row_idx = c.row_idx;
        A.values = c.values;
        const BackwardError e = backward_error(A, A.values, c.b, c.x, ws);
        EXPECT_GT(e.eta_inf, c.eta_min);
        EXPECT_LT(e.eta_inf, c.eta_max);
        EXPECT_LE(e.omega, 1e-8);
        for (int nrhs : {1, 2}) {
            std::vector<double> b = c.b, x = c.x;
            if (nrhs == 2) {
                b.insert(b.end(), c.b.begin(), c.b.end());
                x.insert(x.end(), c.x.begin(), c.x.end());
            }
            const RefinementResult rr = check_and_refine(A, A.values, none, only, b, x, nrhs, ws);
            EXPECT_EQ(rr.status, ErrorCode::MaxIterations);
            EXPECT_GT(rr.eta_inf, c.eta_min);
            const RefinementResult ext = refine(A, none, only, b, x, nrhs, ws);
            EXPECT_EQ(ext.status, ErrorCode::MaxIterations);
            EXPECT_GT(ext.eta_inf, c.eta_min);
        }
        // With steps allowed the solution is repaired. (The second matrix has
        // a pivot of -2e308.)
        if (c.values.size() > 2) continue;
        Factored f;
        ASSERT_NO_FATAL_FAILURE(factor_indefinite(A, f));
        std::vector<double> x = c.x;
        const RefinementResult rr = check_and_refine(A, A.values, f.fk, f.ctrl, c.b, x, 1, ws);
        EXPECT_EQ(rr.status, ErrorCode::Success);
        EXPECT_GE(rr.iterations, 1);
        EXPECT_LE(backward_error(A, A.values, c.b, x, ws).eta_inf, 1e-10);
    }
}

// The safeguard excuses rows that are small next to ||A_i|| ||x|| + |b_i|,
// also when that sum overflows.
TEST(Refinement, SafeguardKeepsRoundoffRowsNextToOverflow) {
    const double big = std::numeric_limits<double>::max();
    CscLower A;
    A.n = 2;
    A.col_ptr = {0, 1, 2};
    A.row_idx = {0, 1};
    A.values = {big, 1.0};
    const std::vector<double> b{1e293, 1.0}; // x_0 = 5.6e-16 came out as 0
    std::vector<double> x{0.0, 1.0};
    ASSERT_TRUE(std::isinf(big + b[0]));
    SolveWorkspace ws;
    const BackwardError e = backward_error(A, A.values, b, x, ws);
    EXPECT_EQ(e.omega, 1.0);
    EXPECT_LT(e.omega_safeguarded, 1e-15);
    EXPECT_LT(e.eta_inf, 1e-15);
}

// The bound of a row of subnormal numbers underflows to 0: not excused.
TEST(Refinement, SafeguardDoesNotExcuseRowsByUnderflow) {
    CscLower A;
    A.n = 2;
    A.col_ptr = {0, 1, 2};
    A.row_idx = {0, 1};
    A.values = {1e-315, 1.0};
    const std::vector<double> b{std::numeric_limits<double>::denorm_min(), 1.0};
    std::vector<double> x{0.0, 1.0};
    SolveWorkspace ws;
    const BackwardError e = backward_error(A, A.values, b, x, ws);
    EXPECT_EQ(e.omega, 1.0);
    EXPECT_EQ(e.omega_safeguarded, 1.0);
}

TEST(Refinement, SafeguardDoesNotExcuseRowsByOverflow) {
    CscLower A;
    A.n = 2;
    A.col_ptr = {0, 1, 2};
    A.row_idx = {0, 1};
    A.values = {1e308, 1.0};
    const std::vector<double> b{5e307, 1.5};
    std::vector<double> x{0.75, 1.5}; // x_0 = 0.5 is the solution
    SolveWorkspace ws;
    const BackwardError e = backward_error(A, A.values, b, x, ws);
    EXPECT_NEAR(e.omega, 0.2, 1e-12);
    EXPECT_EQ(e.omega_safeguarded, e.omega);
    EXPECT_NEAR(e.eta_inf, 0.125, 1e-12);
    Control only;
    only.refinement_max_iters = 0;
    const FactorKeep none;
    EXPECT_EQ(check_and_refine(A, A.values, none, only, b, x, 1, ws).status, ErrorCode::MaxIterations);
}

// A row that holds only roundoff: b_i = 0, and x_i, exactly 0, came out as
// 1e-17 next to entries of size 1. Its plain omega is 1, the safeguarded one
// 1e-17, and there is nothing to refine. An error of 1e-6 in the same place
// is not excused.
TEST(Refinement, RowsOfRoundoffAreNotRefined) {
    CscLower A;
    A.n = 3;
    A.col_ptr = {0, 2, 3, 4};
    A.row_idx = {0, 1, 1, 2};
    A.values = {2.0, 1.0, 2.0, 1.0};
    Factored f;
    ASSERT_NO_FATAL_FAILURE(factor_indefinite(A, f));
    const std::vector<double> b{3.0, 3.0, 0.0};
    SolveWorkspace ws;
    for (double error : {1e-17, 1e-6}) {
        SCOPED_TRACE(error);
        const bool noise = error < 1e-10;
        std::vector<double> x{1.0, 1.0, error};
        const BackwardError e = backward_error(A, A.values, b, x, ws);
        EXPECT_EQ(e.omega, 1.0);
        EXPECT_NEAR(e.omega_safeguarded, noise ? error : 1.0, 1e-20);
        Control c = f.ctrl;
        c.refine_method = RefineMethod::Fgmres;
        const RefinementResult rr = check_and_refine(A, A.values, f.fk, c, b, x, 1, ws);
        EXPECT_EQ(rr.status, ErrorCode::Success);
        EXPECT_EQ(rr.iterations == 0, noise);
        EXPECT_EQ(rr.omega_start, 1.0);
        c.check_safeguard = false;
        x[2] = error;
        EXPECT_GE(check_and_refine(A, A.values, f.fk, c, b, x, 1, ws).iterations, 1);
        if (!noise) EXPECT_LE(rr.omega, 1e-8);
    }
}

// A singular matrix, a right-hand side out of its range and the factor of a
// regular neighbour: FGMRES cannot reduce the residual below the part out of
// range, and stops before the step budget instead of trying on.
TEST(Refinement, HopelessColumnStopsEarly) {
    std::mt19937 rng(41);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    CscLower A = random_symmetric(60, 3, 0.5, rng);
    A.n = 62;
    for (Int row : {60, 61, 61}) A.row_idx.push_back(row);
    A.values.insert(A.values.end(), {1.0, 1.0, 1.0});
    A.col_ptr.push_back(A.col_ptr.back() + 2);
    A.col_ptr.push_back(A.col_ptr.back() + 1);
    CscLower E = A;
    E.values.back() = 3.0;
    Factored f;
    ASSERT_NO_FATAL_FAILURE(factor_indefinite(E, f));
    std::vector<double> b(62);
    for (double &v : b) v = unit(rng);
    b[60] = 1.0;
    b[61] = -1.0;
    std::vector<double> x = b;
    Solver solver;
    Info info;
    SolveWorkspace ws;
    ASSERT_EQ(solver.solve(f.fk, f.ctrl, info, x.data(), 62, 1, ws), 0);
    const RefinementResult rr = check_and_refine(A, A.values, f.fk, f.ctrl, b, x, 1, ws);
    EXPECT_EQ(rr.status, ErrorCode::MaxIterations);
    EXPECT_EQ(rr.method_used, RefineMethod::Fgmres);
    EXPECT_LE(rr.iterations, 6);
    EXPECT_LE(rr.omega, rr.omega_start);
}

// Several right-hand sides: each column is judged on its own. Columns that
// pass keep their solution bit for bit, a zero right-hand side included; the
// one that misses is refined.
TEST(Refinement, CheckRefinesOnlyTheColumnsThatMiss) {
    std::mt19937 rng(11);
    Factored f;
    ASSERT_NO_FATAL_FAILURE(factor_indefinite(random_symmetric(60, 3, 1.0, rng), f));
    const std::size_t n = 60;
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    std::vector<double> b(4 * n);
    for (double &v : b) v = unit(rng);
    std::fill(b.begin() + n, b.begin() + 2 * n, 0.0);
    std::vector<double> x = b;
    Solver solver;
    Info info;
    SolveWorkspace ws;
    ASSERT_EQ(solver.solve(f.fk, f.ctrl, info, x.data(), 60, 4, ws), 0);
    const std::vector<double> solved = x;

    RefinementResult rr = check_and_refine(f.A, f.A.values, f.fk, f.ctrl, b, x, 4, ws);
    EXPECT_EQ(rr.status, ErrorCode::Success);
    EXPECT_EQ(rr.iterations, 0);
    EXPECT_EQ(x, solved);
    EXPECT_LE(rr.omega, 1e-8);
    EXPECT_EQ(rr.omega, rr.omega_start);

    for (std::size_t i = 2 * n; i < 3 * n; ++i) x[i] *= 1.0 + 1e-4 * unit(rng);
    // Checked only: the miss is reported and x left alone.
    Control only = f.ctrl;
    only.refinement_max_iters = 0;
    const std::vector<double> corrupted = x;
    rr = check_and_refine(f.A, f.A.values, f.fk, only, b, x, 4, ws);
    EXPECT_EQ(rr.status, ErrorCode::MaxIterations);
    EXPECT_EQ(rr.iterations, 0);
    EXPECT_GT(rr.omega, 1e-8);
    EXPECT_EQ(x, corrupted);

    for (RefineMethod method : {RefineMethod::Auto, RefineMethod::Classical, RefineMethod::Fgmres}) {
        Control c = f.ctrl;
        c.refine_method = method;
        x = corrupted;
        rr = check_and_refine(f.A, f.A.values, f.fk, c, b, x, 4, ws);
        EXPECT_EQ(rr.status, ErrorCode::Success);
        EXPECT_GE(rr.iterations, 1);
        EXPECT_GT(rr.omega_start, 1e-8);
        for (std::size_t c2 : {0, 1, 3})
            EXPECT_TRUE(std::equal(x.begin() + c2 * n, x.begin() + (c2 + 1) * n, solved.begin() + c2 * n));
        EXPECT_TRUE(smf::bench::is_qualified_validation(smf::bench::validate(f.A, b, x, 4)));
    }
}

// Groups of columns, on one thread and on several: the same bits in x, the
// columns that pass stay untouched, the others are refined, and a column that
// is not finite does not disturb its group. 64 columns are enough work for
// the check to use its threads.
TEST(Refinement, CheckGroupsColumns) {
    constexpr int n = 3000;
    std::mt19937 rng(23);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    Factored f;
    ASSERT_NO_FATAL_FAILURE(factor_indefinite(random_symmetric(n, 2, 2.0, rng), f));
    for (int nrhs : {2, 3, 7, 15, 64}) {
        SCOPED_TRACE(nrhs);
        std::vector<double> b(static_cast<std::size_t>(n) * nrhs);
        for (double &v : b) v = unit(rng);
        std::vector<double> x = b;
        Solver solver;
        Info info;
        SolveWorkspace ws;
        ASSERT_EQ(solver.solve(f.fk, f.ctrl, info, x.data(), n, nrhs, ws), 0);
        const auto corrupted = [&](int c) { return c % 3 == 1; };
        const int broken = nrhs > 7 ? 5 : -1;
        for (int c = 0; c < nrhs; ++c)
            for (std::size_t i = 0; i < n; ++i) {
                double &v = x[static_cast<std::size_t>(c) * n + i];
                if (corrupted(c)) v *= 1.0 + 1e-3 * unit(rng);
                if (c == broken && i == 17) v = std::numeric_limits<double>::quiet_NaN();
            }
        const std::vector<double> start = x;
        // One column at a time, checked only.
        std::vector<double> omega(static_cast<std::size_t>(nrhs));
        double worst = 0.0;
        for (int c = 0; c < nrhs; ++c) {
            const std::size_t off = static_cast<std::size_t>(c) * n;
            omega[static_cast<std::size_t>(c)] =
                backward_error(f.A, f.A.values, std::span(b).subspan(off, n), std::span(x).subspan(off, n), ws).omega;
            worst = std::max(worst, omega[static_cast<std::size_t>(c)]);
            if (c != broken) EXPECT_EQ(omega[static_cast<std::size_t>(c)] > 1e-8, corrupted(c)) << c;
        }
        std::vector<double> serial;
        for (int threads : {1, 4}) {
            SCOPED_TRACE(threads);
            Control c4 = f.ctrl;
            c4.num_threads = threads;
            c4.deterministic = true;  // else the correction solves split the columns by thread count
            Control only = c4;
            only.refinement_max_iters = 0;
            SolveWorkspace fresh;
            const RefinementResult checked = check_and_refine(f.A, f.A.values, f.fk, only, b, x = start, nrhs, fresh);
            EXPECT_EQ(checked.omega, worst);
            EXPECT_EQ(fresh.column_ws.size(), threads == 4 && nrhs == 64 ? 4u : 0u);
            x = start;
            const RefinementResult rr = check_and_refine(f.A, f.A.values, f.fk, c4, b, x, nrhs, ws);
            EXPECT_EQ(rr.status, broken < 0 ? ErrorCode::Success : ErrorCode::MaxIterations);
            EXPECT_GE(rr.iterations, 1);
            if (threads == 1) serial = x;
            EXPECT_EQ(std::memcmp(x.data(), serial.data(), x.size() * sizeof(double)), 0);
            for (int c = 0; c < nrhs; ++c) {
                const std::size_t off = static_cast<std::size_t>(c) * n;
                const std::vector<double> xc(x.begin() + off, x.begin() + off + n);
                const std::vector<double> bc(b.begin() + off, b.begin() + off + n);
                if (c == broken) {
                    EXPECT_TRUE(std::isnan(xc[17]));
                    continue;
                }
                EXPECT_EQ(std::equal(xc.begin(), xc.end(), start.begin() + off), !corrupted(c)) << c;
                EXPECT_TRUE(smf::bench::is_qualified_validation(smf::bench::validate(f.A, bc, xc, 1))) << c;
            }
        }
    }
}

// Input with every entry split in two parts of opposite sign and the rows of
// a column in reverse order is checked on the analysis' cleaned pattern, with
// the parts summed: taken separately they would make |A| five times as large.
TEST(Refinement, CheckSumsDuplicateEntries) {
    std::mt19937 rng(31);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    const CscLower A = random_symmetric(70, 3, 1.0, rng);
    CscLower D;
    D.n = A.n;
    D.col_ptr.push_back(0);
    for (Int j = 0; j < A.n; ++j) {
        for (Int p = A.col_ptr[j + 1]; p-- > A.col_ptr[j];)
            for (double part : {3.0, -2.0}) {
                D.row_idx.push_back(A.row_idx[p]);
                D.values.push_back(part * A.values[p]);
            }
        D.col_ptr.push_back(static_cast<Int>(D.row_idx.size()));
    }
    Factored f;
    ASSERT_NO_FATAL_FAILURE(factor_indefinite(D, f));
    ASSERT_FALSE(f.ak->input_clean);
    std::vector<double> values;
    ASSERT_TRUE(cleaned_values(*f.ak, D.values, values));
    EXPECT_EQ(f.ak->cleaned.row_idx, A.row_idx);
    ASSERT_EQ(values.size(), A.values.size());
    for (std::size_t k = 0; k < values.size(); ++k) EXPECT_NEAR(values[k], A.values[k], 1e-15 * std::fabs(A.values[k]));
    const std::vector<double> summed = values;
    values.pop_back();
    EXPECT_FALSE(cleaned_values(*f.ak, values, values));

    std::vector<double> b(70);
    for (double &v : b) v = unit(rng);
    std::vector<double> x = b;
    Solver solver;
    Info info;
    ASSERT_NE(solver.factor_solve(D, f.ctrl, info, x.data(), 70, 1), nullptr);
    // The solve passes the check, so nothing is refined.
    EXPECT_EQ(info.refinement_iterations, 0);
    EXPECT_TRUE(smf::bench::is_qualified_validation(smf::bench::validate(A, b, x, 1)));

    // An error that the parts taken separately would report differently: the
    // omega is the one of the summed matrix.
    for (double &v : x) v *= 1.0 + 1e-3 * unit(rng);
    SolveWorkspace ws;
    const double omega = backward_error(A, summed, b, x, ws).omega;
    EXPECT_NE(backward_error(D, D.values, b, x, ws).omega, omega);
    const RefinementResult rr = check_and_refine(*f.ak, summed, f.fk, f.ctrl, b, x, 1, ws);
    EXPECT_EQ(rr.omega_start, omega);
    EXPECT_EQ(rr.status, ErrorCode::Success);
}

// A factor of another matrix, so bad that plain steps contract slowly or not
// at all: the check goes on with FGMRES, stays within the step budget and
// never leaves x worse than it was.
TEST(Refinement, CheckFallsBackToFgmres) {
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    bool fgmres = false;
    for (double change : {1e-3, 0.3, 3.0}) {
        SCOPED_TRACE(change);
        const CscLower A = random_symmetric(80, 3, 0.5, rng);
        CscLower E = A;
        for (double &v : E.values) v *= 1.0 + change * unit(rng);
        Factored f;
        ASSERT_NO_FATAL_FAILURE(factor_indefinite(E, f));
        std::vector<double> b(80);
        for (double &v : b) v = unit(rng);
        std::vector<double> x = b;
        Solver solver;
        Info info;
        SolveWorkspace ws;
        ASSERT_EQ(solver.solve(f.fk, f.ctrl, info, x.data(), 80, 1, ws), 0);
        const RefinementResult rr = check_and_refine(A, A.values, f.fk, f.ctrl, b, x, 1, ws);
        const auto val = smf::bench::validate(A, b, x, 1);
        EXPECT_GE(rr.iterations, 1);
        EXPECT_LE(rr.iterations, f.ctrl.refine_max_steps);
        EXPECT_LE(val.omega, rr.omega_start * (1.0 + 1e-10));
        EXPECT_EQ(rr.status == ErrorCode::Success, smf::bench::is_qualified_validation(val));
        if (change == 1e-3) EXPECT_EQ(rr.status, ErrorCode::Success);
        fgmres = fgmres || rr.method_used == RefineMethod::Fgmres;
    }
    EXPECT_TRUE(fgmres) << "the test needs a factor that plain steps cannot use";
}

TEST(Refinement, StagnationIsNotSuccess) {
    CscLower A = make_badly_scaled_indef(1.0);
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.refinement_max_iters = 0; // 0 iterations allowed on a corrupted x -> must fail qualification!

    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);

    FactorKeep fk;
    ASSERT_EQ(solver.factor(*ak, ctrl, info, fk), FactorStatus::Success);

    std::vector<double> b = {1.0, 2.0, 3.0, 4.0};
    std::vector<double> x_corrupted = {100.0, -50.0, 25.0, 10.0};
    SolveWorkspace sws;

    RefinementResult rr = refine(A, fk, ctrl, b, x_corrupted, 1, sws);
    EXPECT_NE(rr.status, ErrorCode::Success);
    EXPECT_GT(rr.eta_inf, 1e-10);

    // Also test stagnation when FactorKeep is deliberately corrupted so solve corrections do not improve x:
    FactorKeep fk_bad = fk;
    (void)fk_bad.diag();  // merge a pending lazy merge before editing the entries
    for (auto &de : fk_bad.diag_entries) {
        de.d00 = 1e20;
        de.d10 = 0.0;
        de.d11 = 1e20;
    }
    // The lean engine keeps D inline in the factor too (FactorKeep::inline_d).
    for (double &v : fk_bad.factor_values) v *= 1e20;
    Control ctrl_iters = ctrl;
    ctrl_iters.refinement_max_iters = 5;
    RefinementResult rr_stag = refine(A, fk_bad, ctrl_iters, b, x_corrupted, 1, sws);
    EXPECT_NE(rr_stag.status, ErrorCode::Success);
}

TEST(Refinement, EveryRhs) {
    CscLower A = make_badly_scaled_indef(1e5);
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.scaling = ScalingMethod::Equilibration;
    ctrl.refinement_max_iters = 5;

    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);

    NumericWorkspace nws;
    SolveWorkspace sws;
    FactorKeep fk;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, nws), FactorStatus::Success);

    // 3 RHS columns; corrupt the 3rd RHS column before calling refine()
    std::vector<double> b = {
        1.0, 2.0, 3.0, 4.0,
        -1.0, 0.5, 2.5, -3.0,
        4.0, -2.0, 1.0, 0.5
    };
    std::vector<double> x = b;
    ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), 4, 3, sws), 0);
    // Corrupt 3rd RHS column (offset 8..11)
    x[8] *= 1.01;
    x[9] *= 0.99;

    RefinementResult rr = refine(A, fk, ctrl, b, x, 3, sws);
    EXPECT_EQ(rr.status, ErrorCode::Success);
    EXPECT_GE(rr.iterations, 1);
    auto val = smf::bench::validate(A, b, x, 3);
    EXPECT_TRUE(smf::bench::is_qualified_validation(val));
}

TEST(Refinement, RepeatedValuesSubstantialScalingChange) {
    CscLower base = make_badly_scaled_indef(1.0);
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.scaling = ScalingMethod::Equilibration;

    Solver solver;
    Info info;
    auto ak = solver.analyse(base, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);

    NumericWorkspace nws;
    SolveWorkspace sws;
    FactorKeep fk;

    for (double scale : {1.0, 1e3, 1e6, 1e9, 1e-4, 1e8}) {
        CscLower updated = make_badly_scaled_indef(scale);
        Info info_f;
        ASSERT_EQ(solver.factor(*ak, updated, ctrl, info_f, fk, nws), FactorStatus::Success);
        std::vector<double> b = {1.0, -1.0, 2.0, -2.0};
        std::vector<double> x = b;
        Info info_s;
        ASSERT_EQ(solver.solve(fk, ctrl, info_s, x.data(), 4, 1, sws), 0);
        RefinementResult rr = refine(updated, fk, ctrl, b, x, 1, sws);
        EXPECT_EQ(rr.status, ErrorCode::Success) << "scale=" << scale;
        auto val = smf::bench::validate(updated, b, x, 1);
        EXPECT_TRUE(smf::bench::is_qualified_validation(val))
            << "scale=" << scale << " eta_inf=" << val.eta_inf << " omega=" << val.omega;
    }
}

TEST(Matching, SymmetryAndInertiaPreserved) {
    CscLower A = make_badly_scaled_indef(1e6);

    MatchingResult mr = compute_symmetric_matching(A);
    ASSERT_EQ(mr.status, ErrorCode::Success);
    ASSERT_EQ(mr.matched_rank, 4);
    ASSERT_EQ(mr.scale.size(), 4u);
    for (double s : mr.scale) {
        EXPECT_GT(s, 0.0);
        EXPECT_TRUE(std::isfinite(s));
    }

    // Solve with ScalingMethod::Matching and verify inertia matches unscaled B
    Control ctrl_unscaled;
    ctrl_unscaled.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl_unscaled.scaling = ScalingMethod::None;
    CscLower B = make_badly_scaled_indef(1.0);
    Solver solver;
    Info info_b;
    auto ak_b = solver.analyse(B, ctrl_unscaled, info_b);
    FactorKeep fk_b;
    ASSERT_EQ(solver.factor(*ak_b, ctrl_unscaled, info_b, fk_b), FactorStatus::Success);

    Control ctrl_match;
    ctrl_match.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl_match.scaling = ScalingMethod::Matching;
    Info info_m;
    auto ak_m = solver.analyse(A, ctrl_match, info_m);
    ASSERT_NE(ak_m.get(), nullptr);
    NumericWorkspace nws;
    SolveWorkspace sws;
    FactorKeep fk_m;
    ASSERT_EQ(solver.factor(*ak_m, A, ctrl_match, info_m, fk_m, nws), FactorStatus::Success);
    EXPECT_EQ(info_m.num_positive, info_b.num_positive);
    EXPECT_EQ(info_m.num_negative, info_b.num_negative);
    EXPECT_EQ(info_m.num_zero, info_b.num_zero);

    std::vector<double> b = {1.0, -2.0, 3.0, -4.0};
    std::vector<double> x = b;
    ASSERT_EQ(solver.solve(fk_m, ctrl_match, info_m, x.data(), 4, 1, sws), 0);
    RefinementResult rr = refine(A, fk_m, ctrl_match, b, x, 1, sws);
    EXPECT_EQ(rr.status, ErrorCode::Success);
    auto val = smf::bench::validate(A, b, x, 1);
    EXPECT_TRUE(smf::bench::is_qualified_validation(val));
}

TEST(Matching, StructurallySingular) {
    // 3x3 matrix where row/col 1 has no non-zero entries
    CscLower A;
    A.n = 3;
    A.col_ptr = {0, 1, 1, 2};
    A.row_idx = {0, 2};
    A.values = {4.0, 5.0};

    MatchingResult mr = compute_symmetric_matching(A);
    EXPECT_EQ(mr.status, ErrorCode::SingularMatrix);
    EXPECT_LT(mr.matched_rank, 3);

    std::vector<double> scale;
    EXPECT_EQ(compute_matching_scale(A, scale, 0), ErrorCode::SingularMatrix);
}

// compute_matching_scale_any_rank on random sparse matrices, most of them
// structurally singular: entries at most 1, the largest of every row that is
// not empty 1, and the plain scale when there is a perfect matching.
TEST(Matching, AnyRankScalesStructurallySingularMatrices) {
    int singular = 0, regular = 0;
    for (unsigned seed = 0; seed < 400; ++seed) {
        std::mt19937 rng(seed);
        const int n = 2 + static_cast<int>(seed % 23);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        const double density = (0.5 + 3.0 * uni(rng)) / n;
        CscLower A;
        A.n = n;
        A.col_ptr.push_back(0);
        for (int j = 0; j < n; ++j) {
            for (int i = j; i < n; ++i) {
                if (uni(rng) >= density) continue;
                A.row_idx.push_back(i);
                A.values.push_back(uni(rng) < 0.1 ? 0.0 : std::pow(10.0, 12.0 * uni(rng) - 6.0) * (uni(rng) < 0.5 ? -1 : 1));
            }
            A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
        }
        std::vector<double> plain, s;
        const ErrorCode ec = compute_matching_scale(A, plain, 0);
        ASSERT_EQ(compute_matching_scale_any_rank(A, s, 0), ErrorCode::Success) << "seed=" << seed;
        ASSERT_EQ(s.size(), static_cast<std::size_t>(n));
        if (ec == ErrorCode::Success) {
            ++regular;
            EXPECT_EQ(s, plain) << "seed=" << seed;
        } else {
            ++singular;
        }
        std::vector<double> peak(static_cast<std::size_t>(n), 0.0);
        for (int j = 0; j < n; ++j)
            for (Int p = A.col_ptr[static_cast<std::size_t>(j)]; p < A.col_ptr[static_cast<std::size_t>(j) + 1]; ++p) {
                const std::size_t i = static_cast<std::size_t>(A.row_idx[static_cast<std::size_t>(p)]);
                const double v = std::abs(A.values[static_cast<std::size_t>(p)]) * s[i] * s[static_cast<std::size_t>(j)];
                peak[i] = std::max(peak[i], v);
                peak[static_cast<std::size_t>(j)] = std::max(peak[static_cast<std::size_t>(j)], v);
            }
        for (int i = 0; i < n; ++i) {
            const double m = peak[static_cast<std::size_t>(i)];
            EXPECT_TRUE(m == 0.0 || std::abs(m - 1.0) < 1e-9) << "seed=" << seed << " row " << i << " peak " << m;
            if (m == 0.0) EXPECT_EQ(s[static_cast<std::size_t>(i)], 1.0) << "seed=" << seed;
        }
    }
    EXPECT_GT(singular, 100);
    EXPECT_GT(regular, 50);
}

TEST(Matching, ExplicitZerosKeepLaterEntries) {
    // [[0 1 0] [1 0 1] [0 1 1]] with explicit zeros at (0,0) and (2,0), as
    // IPOPT passes them. Dropping column 0's zeros used to leave stale slots
    // that made (2,1) and (2,2) look like duplicates, so the nonsingular
    // matrix was reported structurally singular (robot_arm KKT: 40k columns).
    CscLower A;
    A.n = 3;
    A.col_ptr = {0, 3, 4, 5};
    A.row_idx = {0, 1, 2, 2, 2};
    A.values = {0.0, 1.0, 0.0, 1.0, 1.0};

    MatchingResult mr = compute_symmetric_matching(A);
    ASSERT_EQ(mr.status, ErrorCode::Success);
    EXPECT_EQ(mr.matched_rank, 3);
    EXPECT_EQ(mr.col_to_row[0], 1);
    EXPECT_EQ(mr.col_to_row[1], 0);
    EXPECT_EQ(mr.col_to_row[2], 2);
}

TEST(Matching, ScaledKktSequenceWithDelayedPivots) {
    // Indefinite KKT sequence where leaf node 0 has 0 diagonal (must delay to parent)
    // and scaling varies by 1e7 across primal/dual blocks:
    CscLower A;
    A.n = 4;
    A.col_ptr = {0, 2, 4, 6, 7};
    A.row_idx = {
        0, 3,    // col 0: A(0,0)=0, A(3,0)=1e7
        1, 2,    // col 1: A(1,1)=0, A(2,1)=1e-7
        2, 3,    // col 2: A(2,2)=1e-14, A(3,2)=1.0
        3        // col 3: A(3,3)=-1e14
    };
    A.values = {
        0.0, 1e7,
        0.0, 1e-7,
        1e-14, 1.0,
        -1e14
    };

    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.nemin = 1;
    ctrl.scaling = ScalingMethod::Matching;
    ctrl.pivot_u = 0.01;

    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);

    NumericWorkspace nws;
    SolveWorkspace sws;
    FactorKeep fk;

    for (int step = 0; step < 5; ++step) {
        CscLower As = A;
        const double mult = 1.0 + 0.5 * step;
        As.values[1] = 1e7 * mult;
        As.values[3] = 1e-7 / mult;
        As.values[6] = -1e14 * mult;

        ASSERT_EQ(solver.factor(*ak, As, ctrl, info, fk, nws), FactorStatus::Success);
        EXPECT_GT(info.delayed_pivots, 0);
        EXPECT_EQ(info.num_zero, 0);

        std::vector<double> b = {1e7, 1e-7, -2e-7, 3e7};
        std::vector<double> x = b;
        ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), 4, 1, sws), 0);
        RefinementResult rr = refine(As, fk, ctrl, b, x, 1, sws);
        EXPECT_EQ(rr.status, ErrorCode::Success);
        auto val = smf::bench::validate(As, b, x, 1);
        EXPECT_TRUE(smf::bench::is_qualified_validation(val))
            << "step=" << step << " eta_inf=" << val.eta_inf << " omega=" << val.omega;
    }
}

namespace {

// Random symmetric matrix in lower CSC form: each lower entry is present with
// probability `density`, magnitude log-uniform in [1e-4, 1e4], random sign.
CscLower make_random_sym(int n, double density, bool with_diag, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    CscLower A;
    A.n = n;
    A.col_ptr.push_back(0);
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
            if ((i == j && with_diag) || (i != j && unif(rng) < density)) {
                const double mag = std::pow(10.0, -4.0 + 8.0 * unif(rng));
                A.row_idx.push_back(i);
                A.values.push_back(unif(rng) < 0.5 ? -mag : mag);
            }
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// KKT-structured matrix [H J^T; J 0]: tridiagonal H on nv variables, nc
// constraint rows with `per_row` entries each, absent (2,2) block.
CscLower make_random_kkt(int nv, int nc, int per_row, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::uniform_int_distribution<int> pick(0, nv - 1);
    const auto value = [&] {
        const double mag = std::pow(10.0, -4.0 + 8.0 * unif(rng));
        return unif(rng) < 0.5 ? -mag : mag;
    };
    std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(nv + nc));
    for (int j = 0; j < nv; ++j) {
        cols[static_cast<std::size_t>(j)].push_back({j, value()});
        if (j + 1 < nv) cols[static_cast<std::size_t>(j)].push_back({j + 1, value()});
    }
    for (int r = 0; r < nc; ++r) {
        for (int k = 0; k < per_row; ++k) {
            cols[static_cast<std::size_t>(pick(rng))].push_back({nv + r, value()});
        }
    }
    CscLower A;
    A.n = nv + nc;
    A.col_ptr.push_back(0);
    for (auto &c : cols) {
        std::sort(c.begin(), c.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        for (const auto &[i, v] : c) {
            A.row_idx.push_back(i);
            A.values.push_back(v);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// Dense full symmetric |A| (row-major), duplicates summed.
std::vector<double> dense_abs(const CscLower &A) {
    const int n = static_cast<int>(A.n);
    std::vector<double> d(static_cast<std::size_t>(n) * n, 0.0);
    for (int j = 0; j < n; ++j) {
        for (Int p = A.col_ptr[static_cast<std::size_t>(j)]; p < A.col_ptr[static_cast<std::size_t>(j) + 1]; ++p) {
            const int i = A.row_idx[static_cast<std::size_t>(p)];
            d[static_cast<std::size_t>(i) * n + j] += A.values[static_cast<std::size_t>(p)];
            if (i != j) d[static_cast<std::size_t>(j) * n + i] += A.values[static_cast<std::size_t>(p)];
        }
    }
    for (double &x : d) x = std::abs(x);
    return d;
}

} // namespace

TEST(Matching, OptimalAgainstBruteForce) {
    int compared = 0;
    for (unsigned seed = 1; seed <= 60; ++seed) {
        const int n = 3 + static_cast<int>(seed % 5);  // 3..7
        CscLower A = make_random_sym(n, 0.45, seed % 3 == 0, seed);
        const std::vector<double> d = dense_abs(A);
        std::vector<double> cmax(static_cast<std::size_t>(n), 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                cmax[static_cast<std::size_t>(j)] =
                    std::max(cmax[static_cast<std::size_t>(j)], d[static_cast<std::size_t>(i) * n + j]);
        const auto cost = [&](int i, int j) {
            return std::log(cmax[static_cast<std::size_t>(j)]) - std::log(d[static_cast<std::size_t>(i) * n + j]);
        };

        // Brute force over perm[j] = row matched to column j.
        std::vector<int> perm(static_cast<std::size_t>(n));
        std::iota(perm.begin(), perm.end(), 0);
        const double inf = std::numeric_limits<double>::infinity();
        double best = inf;
        do {
            double c = 0.0;
            for (int j = 0; j < n && c < inf; ++j) {
                const int i = perm[static_cast<std::size_t>(j)];
                c = d[static_cast<std::size_t>(i) * n + j] > 0.0 ? c + cost(i, j) : inf;
            }
            best = std::min(best, c);
        } while (std::next_permutation(perm.begin(), perm.end()));

        MatchingResult mr = compute_symmetric_matching(A);
        if (best == inf) {
            EXPECT_EQ(mr.status, ErrorCode::SingularMatrix) << "seed=" << seed;
            continue;
        }
        ASSERT_EQ(mr.status, ErrorCode::Success) << "seed=" << seed;
        ASSERT_EQ(mr.matched_rank, n);
        double got = 0.0;
        for (int j = 0; j < n; ++j) {
            const int i = mr.col_to_row[static_cast<std::size_t>(j)];
            ASSERT_GE(i, 0);
            ASSERT_EQ(mr.row_to_col[static_cast<std::size_t>(i)], j);
            ASSERT_GT(d[static_cast<std::size_t>(i) * n + j], 0.0);
            got += cost(i, j);
        }
        EXPECT_NEAR(got, best, 1e-9 * (1.0 + std::abs(best))) << "seed=" << seed << " n=" << n;
        ++compared;
    }
    EXPECT_GT(compared, 30);
}

TEST(Matching, DenseRowsStayOptimal) {
    // KKT with a few dense constraint rows (the boyd1 shape): the matching
    // sets dense rows aside first. Its cost must equal a dense O(n^3)
    // Hungarian reference on the same costs.
    for (unsigned seed = 1; seed <= 3; ++seed) {
        // ~194 entries per constraint row > 10 sqrt(210) = 145: dense.
        const int nv = 200, nc = 10, n = nv + nc;
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        const auto value = [&] { return std::pow(10.0, -3.0 + 9.0 * unif(rng)) * (unif(rng) < 0.5 ? -1 : 1); };
        CscLower A;
        A.n = n;
        A.col_ptr.push_back(0);
        for (int j = 0; j < n; ++j) {
            if (j < nv) {
                A.row_idx.push_back(j);
                A.values.push_back(value());
                if (j + 1 < nv) {
                    A.row_idx.push_back(j + 1);
                    A.values.push_back(value());
                }
                for (int r = nv; r < n; ++r) {
                    if (unif(rng) < 0.97) {
                        A.row_idx.push_back(r);
                        A.values.push_back(value());
                    }
                }
            }
            A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
        }

        const std::vector<double> d = dense_abs(A);
        std::vector<double> cmax(static_cast<std::size_t>(n), 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                cmax[static_cast<std::size_t>(j)] =
                    std::max(cmax[static_cast<std::size_t>(j)], d[static_cast<std::size_t>(i) * n + j]);
        const double forbid = 1e9;
        const auto cost = [&](int i, int j) {
            const double a = d[static_cast<std::size_t>(i) * n + j];
            return a > 0.0 ? std::log(cmax[static_cast<std::size_t>(j)]) - std::log(a) : forbid;
        };

        // Hungarian (rows 1..n assigned to columns 1..n), O(n^3).
        const double inf = std::numeric_limits<double>::infinity();
        std::vector<double> hu(static_cast<std::size_t>(n) + 1, 0.0), hv(static_cast<std::size_t>(n) + 1, 0.0);
        std::vector<int> p(static_cast<std::size_t>(n) + 1, 0), way(static_cast<std::size_t>(n) + 1, 0);
        for (int i = 1; i <= n; ++i) {
            p[0] = i;
            int j0 = 0;
            std::vector<double> minv(static_cast<std::size_t>(n) + 1, inf);
            std::vector<char> used(static_cast<std::size_t>(n) + 1, 0);
            do {
                used[static_cast<std::size_t>(j0)] = 1;
                const int i0 = p[static_cast<std::size_t>(j0)];
                double delta = inf;
                int j1 = 0;
                for (int j = 1; j <= n; ++j) {
                    if (used[static_cast<std::size_t>(j)]) continue;
                    const double cur = cost(i0 - 1, j - 1) - hu[static_cast<std::size_t>(i0)] - hv[static_cast<std::size_t>(j)];
                    if (cur < minv[static_cast<std::size_t>(j)]) {
                        minv[static_cast<std::size_t>(j)] = cur;
                        way[static_cast<std::size_t>(j)] = j0;
                    }
                    if (minv[static_cast<std::size_t>(j)] < delta) {
                        delta = minv[static_cast<std::size_t>(j)];
                        j1 = j;
                    }
                }
                for (int j = 0; j <= n; ++j) {
                    if (used[static_cast<std::size_t>(j)]) {
                        hu[static_cast<std::size_t>(p[static_cast<std::size_t>(j)])] += delta;
                        hv[static_cast<std::size_t>(j)] -= delta;
                    } else {
                        minv[static_cast<std::size_t>(j)] -= delta;
                    }
                }
                j0 = j1;
            } while (p[static_cast<std::size_t>(j0)] != 0);
            do {
                const int j1 = way[static_cast<std::size_t>(j0)];
                p[static_cast<std::size_t>(j0)] = p[static_cast<std::size_t>(j1)];
                j0 = j1;
            } while (j0 != 0);
        }
        double best = 0.0;
        for (int j = 1; j <= n; ++j) best += cost(p[static_cast<std::size_t>(j)] - 1, j - 1);
        ASSERT_LT(best, forbid) << "seed=" << seed;

        MatchingResult mr = compute_symmetric_matching(A);
        ASSERT_EQ(mr.status, ErrorCode::Success) << "seed=" << seed;
        ASSERT_EQ(mr.matched_rank, n);
        double got = 0.0;
        for (int j = 0; j < n; ++j) got += cost(mr.col_to_row[static_cast<std::size_t>(j)], j);
        EXPECT_NEAR(got, best, 1e-8 * (1.0 + std::abs(best))) << "seed=" << seed;
    }
}

TEST(Matching, KktScalingBoundsEntries) {
    // Dual feasibility of the matching makes every |s_i a_ij s_j| <= 1.
    for (unsigned seed = 1; seed <= 4; ++seed) {
        CscLower A = make_random_kkt(1500, 600, 3, seed);
        MatchingResult mr = compute_symmetric_matching(A);
        ASSERT_EQ(mr.status, ErrorCode::Success) << "seed=" << seed;
        ASSERT_EQ(mr.matched_rank, A.n);
        double max_scaled = 0.0;
        for (int j = 0; j < A.n; ++j) {
            Int p = A.col_ptr[static_cast<std::size_t>(j)];
            const Int pend = A.col_ptr[static_cast<std::size_t>(j) + 1];
            while (p < pend) {
                const int i = A.row_idx[static_cast<std::size_t>(p)];
                double v = 0.0;
                while (p < pend && A.row_idx[static_cast<std::size_t>(p)] == i) {
                    v += A.values[static_cast<std::size_t>(p)];
                    ++p;
                }
                max_scaled = std::max(max_scaled, std::abs(mr.scale[static_cast<std::size_t>(i)] *
                                                           v *
                                                           mr.scale[static_cast<std::size_t>(j)]));
            }
        }
        EXPECT_LE(max_scaled, 1.0 + 1e-9) << "seed=" << seed << " max_scaled=" << max_scaled;
        EXPECT_GT(max_scaled, 0.5) << "seed=" << seed << " max_scaled=" << max_scaled;
    }
}

// The searches stop at a work budget and resume where they stopped, so a
// matching computed in many budgeted steps (and its scaling) is bitwise the
// one-shot matching, also with dense rows (phases 1-3).
TEST(Matching, ResumedSearchesMatchOneShot) {
    std::vector<CscLower> cases;
    for (unsigned seed = 1; seed <= 3; ++seed) cases.push_back(make_random_kkt(1500, 600, 3, seed));
    {
        // A few dense constraint rows (> 10 sqrt(n) entries each).
        const int nv = 200, nc = 10;
        CscLower A;
        A.n = nv + nc;
        A.col_ptr.push_back(0);
        for (int j = 0; j < A.n; ++j) {
            if (j < nv) {
                A.row_idx.push_back(j);
                A.values.push_back(1.0 + 0.01 * j);
                if (j + 1 < nv) {
                    A.row_idx.push_back(j + 1);
                    A.values.push_back(0.3 * std::sin(0.7 * j));
                }
                for (int r = nv; r < A.n; ++r) {
                    A.row_idx.push_back(r);
                    A.values.push_back(std::cos(0.13 * j + r));
                }
            }
            A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
        }
        cases.push_back(std::move(A));
    }
    for (std::size_t c = 0; c < cases.size(); ++c) {
        const CscLower &A = cases[c];
        const MatchingResult one = compute_symmetric_matching(A);
        ASSERT_EQ(one.status, ErrorCode::Success) << "case " << c;
        SymmetricMatcher m(A);
        ASSERT_EQ(m.status(), ErrorCode::Success);
        int pauses = 0;
        for (long long budget = 0; !m.advance(budget); budget = m.work() + 50) ++pauses;
        EXPECT_GT(pauses, 1) << "case " << c;
        const MatchingResult res = m.current();
        EXPECT_EQ(res.status, ErrorCode::Success) << "case " << c;
        EXPECT_EQ(res.matched_rank, one.matched_rank) << "case " << c;
        EXPECT_EQ(res.col_to_row, one.col_to_row) << "case " << c;
        EXPECT_EQ(res.row_to_col, one.row_to_col) << "case " << c;
        EXPECT_EQ(res.scale, one.scale) << "case " << c;
    }
}

// The initial phase (greedy matching plus length-2 augmentations) leaves a
// partial matching of entries of A with a positive scaling; the searches that
// follow do not change it.
TEST(Matching, InitialMatchingIsPartialAndKept) {
    const CscLower A = make_random_kkt(1500, 600, 3, 1);
    const std::vector<double> d = dense_abs(A);
    SymmetricMatcher m(A);
    ASSERT_EQ(m.status(), ErrorCode::Success);
    const MatchingResult init = m.initial();
    EXPECT_GT(init.matched_rank, 0);
    EXPECT_LT(init.matched_rank, A.n) << "fixture must leave work for the searches";
    int matched = 0;
    for (Int j = 0; j < A.n; ++j) {
        const Int i = init.col_to_row[static_cast<std::size_t>(j)];
        if (i < 0) continue;
        ++matched;
        EXPECT_EQ(init.row_to_col[static_cast<std::size_t>(i)], j);
        EXPECT_GT(d[static_cast<std::size_t>(i) * static_cast<std::size_t>(A.n) + static_cast<std::size_t>(j)], 0.0);
    }
    EXPECT_EQ(matched, init.matched_rank);
    for (double s : init.scale) {
        EXPECT_TRUE(std::isfinite(s));
        EXPECT_GT(s, 0.0);
    }
    ASSERT_TRUE(m.advance(-1));
    EXPECT_EQ(m.current().matched_rank, A.n);
    const MatchingResult again = m.initial();
    EXPECT_EQ(again.col_to_row, init.col_to_row);
    EXPECT_EQ(again.scale, init.scale);
}

// set_stop_free: the searches end once at most max_free columns are free.
// The partial matching uses entries of A, its scaling is positive and keeps
// every scaled entry at most 1 (the duals stay feasible), and a matcher with
// max_free 0 ends where one without a stop does.
TEST(Matching, StopFreeLeavesAPartialMatching) {
    const CscLower A = make_random_kkt(1500, 600, 3, 1);
    const std::vector<double> d = dense_abs(A);
    const MatchingResult full = compute_symmetric_matching(A);
    ASSERT_EQ(full.status, ErrorCode::Success);
    const int init_free = static_cast<int>(A.n) - SymmetricMatcher(A).initial().matched_rank;
    const int max_free = init_free / 4;
    ASSERT_GT(max_free, 0) << "fixture must leave work for the searches";
    SymmetricMatcher m(A);
    m.set_stop_free(max_free);
    EXPECT_TRUE(m.advance(-1));
    const MatchingResult part = m.current();
    EXPECT_EQ(part.status, ErrorCode::Success);
    EXPECT_GE(static_cast<int>(A.n) - part.matched_rank, max_free - 1);
    EXPECT_LE(static_cast<int>(A.n) - part.matched_rank, max_free);
    const std::size_t n = static_cast<std::size_t>(A.n);
    for (std::size_t j = 0; j < n; ++j) {
        const Int i = part.col_to_row[j];
        if (i >= 0) EXPECT_GT(d[static_cast<std::size_t>(i) * n + j], 0.0);
        EXPECT_TRUE(std::isfinite(part.scale[j]));
        EXPECT_GT(part.scale[j], 0.0);
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            worst = std::max(worst, d[i * n + j] * part.scale[i] * part.scale[j]);
    EXPECT_LE(worst, 1.0 + 1e-10);

    SymmetricMatcher z(A);
    z.set_stop_free(0);
    EXPECT_TRUE(z.advance(-1));
    const MatchingResult zres = z.current();
    EXPECT_EQ(zres.col_to_row, full.col_to_row);
    EXPECT_EQ(zres.scale, full.scale);
}

TEST(Matching, StructurallySingularFailsAfterSearches) {
    // Row/column 1 is empty: the construction already fails.
    CscLower A;
    A.n = 3;
    A.col_ptr = {0, 1, 1, 2};
    A.row_idx = {0, 2};
    A.values = {4.0, 5.0};
    SymmetricMatcher m(A);
    EXPECT_TRUE(m.advance(-1));
    EXPECT_EQ(m.status(), ErrorCode::SingularMatrix);

    // Columns 0 and 1 only reach row 2: a search fails.
    CscLower B;
    B.n = 3;
    B.col_ptr = {0, 1, 2, 3};
    B.row_idx = {2, 2, 2};
    B.values = {1.0, 1.0, 1.0};
    SymmetricMatcher mb(B);
    EXPECT_TRUE(mb.advance(-1));
    EXPECT_EQ(mb.status(), ErrorCode::SingularMatrix);
    EXPECT_EQ(mb.current().status, ErrorCode::SingularMatrix);
    EXPECT_LT(mb.current().matched_rank, 3);
}

TEST(Matching, AutoPolicyScalesSaddlePointsOnly) {
    SMF_NEEDS_AMD();
    // Default Control (auto ordering, ScalingMethod::Auto): a KKT matrix
    // (zero diagonals) gets the analysis' matching scaling in its factor when
    // the matching ordering is adopted, and no scaling when AMD is kept (the
    // scaling without its 2x2-pair ordering degrades accuracy); a matrix with
    // a full nonzero diagonal gets no scaling.
    const auto solve_accurately = [](const CscLower &A, const Control &ctrl, FactorKeep &fk,
                                     std::unique_ptr<AnalysisKeep> &ak) {
        Solver solver;
        Info info;
        ak = solver.analyse(A, ctrl, info);
        ASSERT_NE(ak.get(), nullptr);
        NumericWorkspace nws;
        SolveWorkspace sws;
        ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, nws), FactorStatus::Success);
        std::vector<double> b(static_cast<std::size_t>(A.n));
        for (std::size_t i = 0; i < b.size(); ++i) b[i] = std::sin(0.37 * static_cast<double>(i)) + 1.5;
        std::vector<double> x = b;
        ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), static_cast<int>(A.n), 1, sws), 0);
        refine(A, fk, ctrl, b, x, 1, sws);
        EXPECT_TRUE(smf::bench::is_qualified_validation(smf::bench::validate(A, b, x, 1)));
    };

    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    // The auto policy starts at n = 10000.
    {
        // This KKT's matching ordering costs more than the auto policy
        // allows, so AMD is kept and the matching scaling is not applied.
        // (Its unscaled factorization delays enough to fire the
        // scale-on-delay trigger, which then adds the matching scaling of
        // its values after the fact: off here, see test_scale_on_delay.)
        CscLower kkt = make_random_kkt(8000, 3000, 3, 7);
        FactorKeep fk;
        std::unique_ptr<AnalysisKeep> ak;
        Control no_trigger = ctrl;
        no_trigger.scale_on_delay_ratio = -1.0;
        solve_accurately(kkt, no_trigger, fk, ak);
        EXPECT_TRUE(ak->matching_scale.empty());
        EXPECT_TRUE(fk.scale.empty());
    }
    {
        // With the trigger the same KKT is factored again with the matching
        // scaling of its values: here the analysed ones, so the analysis'
        // rejected trial matching (searched in degree order, see
        // MatchingSearchOrder), a maximum-product matching's as ScalingMethod::
        // Matching's (column order) is. The trigger at a ratio of 8: the
        // unscaled factor takes 13.9x its delay-free work, under the default.
        CscLower kkt = make_random_kkt(8000, 3000, 3, 7);
        FactorKeep fk;
        std::unique_ptr<AnalysisKeep> ak;
        Control trigger = ctrl;
        trigger.scale_on_delay_ratio = 8.0;
        trigger.static_fallback_after_cascade = false;  // the rescue itself
        solve_accurately(kkt, trigger, fk, ak);
        EXPECT_TRUE(ak->matching_scale.empty());
        ASSERT_FALSE(ak->rejected_matching_scale.empty());
        EXPECT_EQ(fk.scale, ak->rejected_matching_scale);
        EXPECT_EQ(fk.delay_analysis, ak->serial);
        EXPECT_EQ(fk.delay_scale, ak->rejected_matching_scale);
        // The trial's own engine (Control::matching_algorithm, Hybrid by default).
        SymmetricMatcher trial(ak->cleaned, MatchingSearchOrder::Degree, trigger.matching_algorithm);
        ASSERT_TRUE(trial.advance());
        const MatchingResult mr = trial.current();
        ASSERT_EQ(mr.status, ErrorCode::Success);
        EXPECT_EQ(mr.scale, ak->rejected_matching_scale);
    }
    {
        // Indefinite tridiagonal with a dominant diagonal of alternating sign.
        CscLower full_diag;
        full_diag.n = 12000;
        full_diag.col_ptr.push_back(0);
        for (Int j = 0; j < full_diag.n; ++j) {
            full_diag.row_idx.push_back(j);
            full_diag.values.push_back((j % 2 == 0) ? 1e5 : -1e5);
            if (j + 1 < full_diag.n) {
                full_diag.row_idx.push_back(j + 1);
                full_diag.values.push_back(1e4 * std::sin(0.1 * j));
            }
            full_diag.col_ptr.push_back(static_cast<Int>(full_diag.row_idx.size()));
        }
        FactorKeep fk;
        std::unique_ptr<AnalysisKeep> ak;
        solve_accurately(full_diag, ctrl, fk, ak);
        EXPECT_TRUE(ak->matching_scale.empty());
        EXPECT_TRUE(fk.scale.empty());
    }
    {
        // Explicit matching ordering.
        Control mc = ctrl;
        mc.ordering = OrderingMethod::Matching;
        CscLower kkt = make_random_kkt(8000, 3000, 3, 8);
        Solver solver;
        Info info;
        auto ak = solver.analyse(kkt, mc, info);
        ASSERT_NE(ak.get(), nullptr);
        EXPECT_EQ(info.ordering_used, static_cast<int>(OrderingMethod::Matching));
        FactorKeep fk;
        std::unique_ptr<AnalysisKeep> ak2;
        solve_accurately(kkt, mc, fk, ak2);
        // With its ordering, the matching's scaling is kept and applied.
        ASSERT_FALSE(ak2->matching_scale.empty());
        EXPECT_EQ(fk.scale, ak2->matching_scale);
    }
}

TEST(StaticPivoting, NeverDelaysAndRefinesToAccuracy) {
    // Zero-diagonal KKT blocks force delays under threshold pivoting. With
    // static pivoting on the matching ordering (the combination that solves
    // GHS_indef's cvxqp3 / ncvxqp3) the fronts accept every column,
    // perturbing the ones with no acceptable pivot, and refinement recovers
    // full accuracy.
    CscLower A = make_random_kkt(1500, 600, 3, 5);
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.ordering = OrderingMethod::AMD;
    ctrl.scaling = ScalingMethod::Matching;
    Solver solver;
    NumericWorkspace nws;
    SolveWorkspace sws;

    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    FactorKeep fk_delay;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk_delay, nws), FactorStatus::Success);
    ASSERT_GT(info.delayed_pivots, 0) << "matrix must exercise delays";
    EXPECT_EQ(info.static_pivots, 0);

    ctrl.ordering = OrderingMethod::Matching;
    ctrl.static_pivot_tol = 1e-10;
    auto akm = solver.analyse(A, ctrl, info);
    ASSERT_NE(akm.get(), nullptr);
    FactorKeep fk;
    ASSERT_EQ(solver.factor(*akm, A, ctrl, info, fk, nws), FactorStatus::Success);
    EXPECT_EQ(info.delayed_pivots, 0);
    EXPECT_EQ(info.num_zero, 0);

    std::vector<double> b(static_cast<std::size_t>(A.n));
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = std::cos(0.21 * static_cast<double>(i));
    std::vector<double> x = b;
    ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), static_cast<int>(A.n), 1, sws), 0);
    const RefinementResult rr = refine(A, fk, ctrl, b, x, 1, sws);
    EXPECT_EQ(rr.status, ErrorCode::Success) << "static_pivots=" << info.static_pivots
                                             << " eta=" << rr.eta_inf << " omega=" << rr.omega;
    EXPECT_TRUE(smf::bench::is_qualified_validation(smf::bench::validate(A, b, x, 1)));
}

TEST(StaticPivoting, ForcedPivotsAreCountedAndRefined) {
    // A 2x2 block [[0, 1], [1, 0]] behind tiny couplings: in the leaf front
    // the zero-diagonal column has no partner, so threshold pivoting delays
    // it; static pivoting must accept it as a perturbed 1x1 instead.
    CscLower A;
    A.n = 3;
    A.col_ptr = {0, 2, 4, 5};
    A.row_idx = {0, 2, 1, 2, 2};
    A.values = {0.0, 1.0, 4.0, 1.0, 0.0};
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.ordering = OrderingMethod::AMD;
    ctrl.scaling = ScalingMethod::None;
    ctrl.nemin = 1;
    ctrl.static_pivot_tol = 1e-8;
    Solver solver;
    NumericWorkspace nws;
    SolveWorkspace sws;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    FactorKeep fk;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, nws), FactorStatus::Success);
    EXPECT_EQ(info.delayed_pivots, 0);
    EXPECT_GT(info.static_pivots, 0);

    // x = [1, 2, 3]: b = A x.
    std::vector<double> b = {3.0, 8.0 + 3.0, 1.0 + 2.0};
    std::vector<double> x = b;
    ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), 3, 1, sws), 0);
    refine(A, fk, ctrl, b, x, 1, sws);
    EXPECT_NEAR(x[0], 1.0, 1e-10);
    EXPECT_NEAR(x[1], 2.0, 1e-10);
    EXPECT_NEAR(x[2], 3.0, 1e-10);
}

TEST(Scaling, UserSuppliedScaleIsApplied) {
    CscLower A = make_badly_scaled_indef(1e6);
    std::vector<double> s;
    ASSERT_EQ(compute_matching_scale(A, s, 0), ErrorCode::Success);

    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.scaling = ScalingMethod::UserSupplied;
    ctrl.user_scale = s.data();
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    NumericWorkspace nws;
    SolveWorkspace sws;
    FactorKeep fk;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, nws), FactorStatus::Success);
    EXPECT_EQ(fk.scale, s);

    std::vector<double> b = {1.0, -2.0, 3.0, -4.0};
    std::vector<double> x = b;
    ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), 4, 1, sws), 0);
    RefinementResult rr = refine(A, fk, ctrl, b, x, 1, sws);
    EXPECT_EQ(rr.status, ErrorCode::Success);
    EXPECT_TRUE(smf::bench::is_qualified_validation(smf::bench::validate(A, b, x, 1)));

    // A missing or non-positive user scale is rejected.
    ctrl.user_scale = nullptr;
    FactorKeep fk_bad;
    EXPECT_NE(solver.factor(*ak, A, ctrl, info, fk_bad, nws), FactorStatus::Success);
    std::vector<double> bad = s;
    bad[2] = 0.0;
    ctrl.user_scale = bad.data();
    EXPECT_NE(solver.factor(*ak, A, ctrl, info, fk_bad, nws), FactorStatus::Success);
}

// acopf_grid_160 (recorded IPOPT KKT sequence, max|A| ~ 3e11 on the last
// step): the replay harness's refinement stopped on a normwise criterion
// (eta <= 1e-14) that is met with a huge margin by ||A|| alone, so it never
// corrected a componentwise backward error of ~1e-6 in rows whose own entries
// are small. One more refinement sweep brings omega to ~1e-15.
TEST(Refinement, Acopf160) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(__FILE__).parent_path() / ".." / ".." / "benchmarks" /
                         "fixtures" / "ipopt_kkt" / "acopf_grid_160";
    const fs::path mtx = dir / "acopf_grid_160.mtx";
    const fs::path vals = dir / "acopf_grid_160.mtx.vals";
    std::error_code ec;
    if (!fs::exists(mtx, ec) || !fs::exists(vals, ec)) {
        GTEST_SKIP() << "fixture not present: " << mtx.string();
    }
    auto mm = read_matrix_market(mtx.string());
    ASSERT_TRUE(mm.ok) << mm.error_message;
    CscLower A = std::move(mm.matrix);

    // Last recorded factorization's values.
    const std::size_t step_bytes = A.values.size() * sizeof(double);
    std::ifstream in(vals, std::ios::binary | std::ios::ate);
    ASSERT_TRUE(in.good());
    const std::size_t nsteps = static_cast<std::size_t>(in.tellg()) / step_bytes;
    ASSERT_GE(nsteps, 1u);
    std::vector<double> last(A.values.size());
    in.seekg(static_cast<std::streamoff>((nsteps - 1) * step_bytes));
    in.read(reinterpret_cast<char *>(last.data()), static_cast<std::streamsize>(step_bytes));
    ASSERT_TRUE(in.good());

    // IPOPT track: u = 1e-8, single thread, auto ordering/scaling.
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.num_threads = 1;
    ctrl.auto_threads = false;  // small test trees
    ctrl.pivot_u = 1e-8;
    Info info;
    Solver solver;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    FactorKeep fk;
    NumericWorkspace nws;
    SolveWorkspace sws;
    ASSERT_EQ(solver.factor(*ak, last, ctrl, info, fk, nws), FactorStatus::Success);

    const int n = static_cast<int>(A.n);
    const std::vector<double> b(static_cast<std::size_t>(n), 1.0);
    std::vector<double> x = b;
    ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), n, 1, sws), 0);

    // The harness's refinement: up to 3 correction solves.
    bench::refine_solution(
        [&](std::vector<double> &r) {
            return solver.solve(fk, ctrl, info, r.data(), n, 1, sws) == 0;
        },
        A, last, b, x, 3);

    CscLower A_last = A;
    A_last.values = last;
    const auto v = bench::validate(A_last, b, x, 1);
    EXPECT_TRUE(bench::is_qualified_validation(v))
        << "eta_inf=" << v.eta_inf << " omega=" << v.omega;
}

// ---------------------------------------------------------------------------
// FGMRES escalation (RefineMethod::Auto)
// ---------------------------------------------------------------------------

namespace {

// Saddle point [[K, G^T], [G, 0]] with a pressure null space: velocities live
// on the edges of a w x w pressure grid, G is the edge-node incidence
// (gradient) so every column of G sums to zero and [0; 1] spans the null
// space. K = 4 I with -0.5 couplings between consecutive edges (SPD).
CscLower make_singular_stokes(int w) {
    const int np = w * w;
    std::vector<std::pair<int, int>> edges;  // (tail, head) pressure nodes
    for (int r = 0; r < w; ++r) {
        for (int c = 0; c < w; ++c) {
            const int p = r * w + c;
            if (c + 1 < w) edges.push_back({p, p + 1});
            if (r + 1 < w) edges.push_back({p, p + w});
        }
    }
    const int ne = static_cast<int>(edges.size());
    std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(ne + np));
    for (int e = 0; e < ne; ++e) {
        auto &col = cols[static_cast<std::size_t>(e)];
        col.push_back({e, 4.0});
        if (e + 1 < ne) col.push_back({e + 1, -0.5});
        col.push_back({ne + edges[static_cast<std::size_t>(e)].first, -1.0});
        col.push_back({ne + edges[static_cast<std::size_t>(e)].second, 1.0});
    }
    CscLower A;
    A.n = ne + np;
    A.col_ptr.push_back(0);
    for (auto &c : cols) {
        std::sort(c.begin(), c.end());
        for (const auto &[i, v] : c) {
            A.row_idx.push_back(i);
            A.values.push_back(v);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// Well-conditioned SPD: 2D 5-point stencil on a g x g grid, diagonal 8.
CscLower make_spd_laplacian(int g) {
    CscLower A;
    A.n = g * g;
    A.col_ptr.push_back(0);
    for (int j = 0; j < g * g; ++j) {
        A.row_idx.push_back(j);
        A.values.push_back(8.0);
        if ((j % g) + 1 < g) {
            A.row_idx.push_back(j + 1);
            A.values.push_back(-1.0);
        }
        if (j + g < g * g) {
            A.row_idx.push_back(j + g);
            A.values.push_back(-1.0);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// Classical refinement steps on ClassicalPathUnchanged's system, recorded
// with the refinement as it was before FGMRES existed.
constexpr int kClassicalStepsBeforeFgmres = 1;

// Nonconvex KKT [H J^T; J 0]: H is a tridiagonal (4, -1) block on nv
// variables plus one 3-variable nonconvex block [[0, 0, 1], [0, 4, 1],
// [1, 1, -3000]] (which sets max|A| = 3000); J has nc rows with two
// entries -1 / +1 on distinct variables.
CscLower make_ncvx_kkt(int nv, int nc, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> pick(0, nv - 1);
    const int nb = 3;
    const int n = nb + nv + nc;
    std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(n));
    cols[0] = {{0, 0.0}, {2, 1.0}};
    cols[1] = {{1, 4.0}, {2, 1.0}};
    cols[2] = {{2, -3000.0}};
    for (int j = 0; j < nv; ++j) {
        cols[static_cast<std::size_t>(nb + j)].push_back({nb + j, 4.0});
        if (j + 1 < nv) cols[static_cast<std::size_t>(nb + j)].push_back({nb + j + 1, -1.0});
    }
    for (int r = 0; r < nc; ++r) {
        const int j0 = pick(rng);
        const int j1 = (j0 + 1 + pick(rng) % (nv - 1)) % nv;
        cols[static_cast<std::size_t>(nb + j0)].push_back({nb + nv + r, -1.0});
        cols[static_cast<std::size_t>(nb + j1)].push_back({nb + nv + r, 1.0});
    }
    CscLower A;
    A.n = n;
    A.col_ptr.push_back(0);
    for (auto &col : cols) {
        std::sort(col.begin(), col.end());
        for (const auto &[i, v] : col) {
            A.row_idx.push_back(i);
            A.values.push_back(v);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

} // namespace

TEST(Refinement, FgmresRecoversStaticPivots) {
    // Static pivoting with a deliberately large tolerance and no scaling: the
    // zero pivots (every constraint row, the nonconvex block's free variable)
    // are raised to 1e-6 max|A| = 3e-3 against O(1) constraint entries, too
    // far for classical refinement to recover.
    CscLower A = make_ncvx_kkt(400, 150, 3);
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.ordering = OrderingMethod::AMD;
    ctrl.scaling = ScalingMethod::None;
    ctrl.nemin = 1;
    ctrl.static_pivot_tol = 1e-6;
    EXPECT_EQ(ctrl.refine_method, RefineMethod::Auto);
    EXPECT_EQ(ctrl.refine_max_steps, 10);
    EXPECT_EQ(ctrl.fgmres_restart, 20);
    Solver solver;
    NumericWorkspace nws;
    SolveWorkspace sws;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    FactorKeep fk;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, nws), FactorStatus::Success);
    ASSERT_GT(info.static_pivots, 0);
    EXPECT_EQ(fk.static_pivots, info.static_pivots);

    const int n = static_cast<int>(A.n);
    std::vector<double> b(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = std::cos(0.21 * static_cast<double>(i));
    std::vector<double> x0 = b;
    ASSERT_EQ(solver.solve(fk, ctrl, info, x0.data(), n, 1, sws), 0);

    Control classical = ctrl;
    classical.refine_method = RefineMethod::Classical;
    std::vector<double> xc = x0;
    const RefinementResult rc = refine(A, fk, classical, b, xc, 1, sws);
    ASSERT_NE(rc.status, ErrorCode::Success)
        << "classical refinement must stagnate here: eta=" << rc.eta_inf << " omega=" << rc.omega;
    EXPECT_EQ(rc.method_used, RefineMethod::Classical);

    std::vector<double> x = x0;
    const RefinementResult ra = refine(A, fk, ctrl, b, x, 1, sws);
    EXPECT_EQ(ra.status, ErrorCode::Success)
        << "iters=" << ra.iterations << " eta=" << ra.eta_inf << " omega=" << ra.omega;
    EXPECT_EQ(ra.method_used, RefineMethod::Fgmres);
    EXPECT_LE(ra.iterations, ctrl.refine_max_steps);
    EXPECT_LE(ra.eta_inf, 1e-10);
    EXPECT_LE(ra.omega, 1e-8);
    EXPECT_TRUE(smf::bench::is_qualified_validation(smf::bench::validate(A, b, x, 1)));

    // Fgmres from the start reaches the gate as well.
    Control fg = ctrl;
    fg.refine_method = RefineMethod::Fgmres;
    std::vector<double> xf = x0;
    const RefinementResult rf = refine(A, fk, fg, b, xf, 1, sws);
    EXPECT_EQ(rf.status, ErrorCode::Success) << "eta=" << rf.eta_inf << " omega=" << rf.omega;
    EXPECT_EQ(rf.method_used, RefineMethod::Fgmres);
    EXPECT_LE(rf.iterations, fg.refine_max_steps);
}

namespace {

// Factor a singular saddle point with static pivoting (so the factor exists)
// and refine an inconsistent right-hand side: no x meets the gate.
void expect_singular_terminates(const CscLower &A, const std::vector<double> &b) {
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.static_pivot_tol = 1e-8;
    Solver solver;
    NumericWorkspace nws;
    SolveWorkspace sws;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    FactorKeep fk;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, nws), FactorStatus::Success);
    const int n = static_cast<int>(A.n);
    std::vector<double> x0 = b;
    ASSERT_EQ(solver.solve(fk, ctrl, info, x0.data(), n, 1, sws), 0);
    for (RefineMethod m : {RefineMethod::Auto, RefineMethod::Fgmres, RefineMethod::Classical}) {
        Control c = ctrl;
        c.refine_method = m;
        std::vector<double> x = x0;
        const RefinementResult rr = refine(A, fk, c, b, x, 1, sws);
        EXPECT_NE(rr.status, ErrorCode::Success) << "method " << static_cast<int>(m);
        EXPECT_LE(rr.iterations, c.refine_max_steps) << "method " << static_cast<int>(m);
        if (m == RefineMethod::Fgmres) EXPECT_EQ(rr.method_used, RefineMethod::Fgmres);
        if (m == RefineMethod::Classical) EXPECT_EQ(rr.method_used, RefineMethod::Classical);
        bool finite = true;
        for (double v : x) finite = finite && std::isfinite(v);
        EXPECT_TRUE(finite) << "method " << static_cast<int>(m);
    }
}

} // namespace

TEST(Refinement, SingularDoesNotLoop) {
    // Generated pressure-null-space Stokes; b has a component along [0; 1].
    CscLower A = make_singular_stokes(20);
    std::vector<double> b(static_cast<std::size_t>(A.n), 1.0);
    expect_singular_terminates(A, b);
}

TEST(Refinement, SingularDoesNotLoopTuronM) {
    namespace fs = std::filesystem;
    const fs::path mtx = fs::path(__FILE__).parent_path() / ".." / ".." / "benchmarks" / "fixtures" /
                         "large" / "turon_m" / "turon_m.mtx";
    std::error_code ec;
    if (!fs::exists(mtx, ec)) GTEST_SKIP() << "fixture not present: " << mtx.string();
    auto mm = read_matrix_market(mtx.string());
    ASSERT_TRUE(mm.ok) << mm.error_message;
    std::vector<double> b(static_cast<std::size_t>(mm.matrix.n), 1.0);
    expect_singular_terminates(mm.matrix, b);
}

TEST(Refinement, ClassicalPathUnchanged) {
    // Well-conditioned SPD: Auto never escalates and takes exactly the steps
    // classical refinement took before FGMRES existed.
    CscLower A = make_spd_laplacian(30);
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricPositiveDefinite;
    Solver solver;
    NumericWorkspace nws;
    SolveWorkspace sws;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    FactorKeep fk;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, nws), FactorStatus::Success);
    const int n = static_cast<int>(A.n);
    std::vector<double> b(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) b[static_cast<std::size_t>(i)] = std::sin(0.37 * i) + 0.5;
    std::vector<double> x0 = b;
    ASSERT_EQ(solver.solve(fk, ctrl, info, x0.data(), n, 1, sws), 0);
    // Perturb so that refinement has to take steps.
    for (int i = 0; i < n; ++i) x0[static_cast<std::size_t>(i)] *= 1.0 + 1e-6 * std::cos(1.3 * i);

    Control classical = ctrl;
    classical.refine_method = RefineMethod::Classical;
    std::vector<double> xc = x0;
    const RefinementResult rc = refine(A, fk, classical, b, xc, 1, sws);
    std::vector<double> xa = x0;
    const RefinementResult ra = refine(A, fk, ctrl, b, xa, 1, sws);

    EXPECT_EQ(rc.status, ErrorCode::Success);
    EXPECT_EQ(ra.status, ErrorCode::Success);
    EXPECT_EQ(rc.method_used, RefineMethod::Classical);
    EXPECT_EQ(ra.method_used, RefineMethod::Classical);
    EXPECT_EQ(rc.iterations, kClassicalStepsBeforeFgmres);
    EXPECT_EQ(ra.iterations, rc.iterations);
    EXPECT_EQ(xa, xc);  // bit-identical iterates
}
