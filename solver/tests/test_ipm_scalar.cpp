// Feature 4: IpmSession's shifted scalar path (IpmControl::scalar_shift).

#include "smf/ipm_session.hpp"
#include "smf/scalar_ldlt.hpp"
#include "smf/slack_elimination.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <utility>
#include <vector>

using namespace smf;

namespace {

// [H J^T; J 0], H diagonal plus a few couplings, J with an entry of size
// `jac` in its own column per row and two random ones.
CscLower saddle(Int nx, Int m, unsigned seed, double jac = 1.0, double first_h = 0.0, Int stride = 3) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> val(-1.0, 1.0);
    std::uniform_int_distribution<Int> col(0, nx - 1);
    std::map<std::pair<Int, Int>, double> e; // (col, row)
    for (Int j = 0; j < nx; ++j) e[{j, j}] = 4.0 + val(gen);
    for (Int j = 0; j + 1 < nx; j += stride) e[{j, j + 1}] = val(gen);
    if (first_h != 0.0) e[{0, 0}] = first_h;
    for (Int i = 0; i < m; ++i) {
        for (int k = 0; k < 2; ++k) e[{col(gen), nx + i}] = 0.3 * jac * val(gen);
        e[{i, nx + i}] = 2.0 * jac;
    }
    CscLower A;
    A.n = nx + m;
    A.col_ptr.assign(static_cast<std::size_t>(A.n) + 1, 0);
    for (const auto &kv : e) {
        ++A.col_ptr[static_cast<std::size_t>(kv.first.first) + 1];
        A.row_idx.push_back(kv.first.second);
        A.values.push_back(kv.second);
    }
    for (std::size_t j = 0; j < static_cast<std::size_t>(A.n); ++j) A.col_ptr[j + 1] += A.col_ptr[j];
    return A;
}

std::vector<double> times(const CscLower &A, const std::vector<double> &x) {
    std::vector<double> y(x.size(), 0.0);
    for (std::size_t c = 0; c < x.size(); ++c)
        for (Int p = A.col_ptr[c]; p < A.col_ptr[c + 1]; ++p) {
            const std::size_t r = static_cast<std::size_t>(A.row_idx[static_cast<std::size_t>(p)]);
            y[r] += A.values[static_cast<std::size_t>(p)] * x[c];
            if (r != c) y[c] += A.values[static_cast<std::size_t>(p)] * x[r];
        }
    return y;
}

double max_diff(const std::vector<double> &a, const std::vector<double> &b) {
    double d = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
    return d;
}

std::vector<double> random_vector(std::size_t n, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> val(-1.0, 1.0);
    std::vector<double> x(n);
    for (auto &v : x) v = val(gen);
    return x;
}

Control ipopt_like() {
    Control c;
    c.matrix_type = MatrixType::RealSymmetricIndefinite;
    c.scaling = ScalingMethod::None;
    c.pivot_u = 1e-8;
    return c;
}

IpmControl scalar_on() {
    IpmControl ipm;
    ipm.scalar_shift = 1e-8;
    ipm.scalar_refine_tol = 1e-10;
    return ipm;
}

constexpr Int kNx = 60, kM = 25;

} // namespace

TEST(ScalarShift, FactorsASaddlePointTheUnshiftedPathCannot) {
    const CscLower A = saddle(kNx, kM, 1);
    ScalarLdlt f;
    // Constraints first: their zero diagonal is the first pivot.
    std::vector<Int> perm;
    for (Int i = 0; i < A.n; ++i) perm.push_back((i + kNx) % A.n);
    ASSERT_EQ(f.analyse(A, perm), ErrorCode::Success);
    EXPECT_EQ(f.factor(A.values), ErrorCode::SingularMatrix);
    std::vector<double> shift(static_cast<std::size_t>(A.n), 1e-8);
    std::fill(shift.begin() + kNx, shift.end(), -1e-8);
    ASSERT_EQ(f.factor(A.values, shift), ErrorCode::Success);
    EXPECT_EQ(f.num_negative(), kM);
    EXPECT_EQ(f.factor(A.values, std::span<const double>(shift).first(3)), ErrorCode::IllegalValue);
}

TEST(IpmScalar, OffByDefault) {
    const CscLower A = saddle(kNx, kM, 2);
    IpmSession s;
    ASSERT_EQ(s.analyse(A, A.values, ipopt_like(), IpmControl{}), ErrorCode::Success);
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    EXPECT_EQ(s.stats().scalar_kept, 0);
    EXPECT_EQ(s.info().scalar_path, 0);
}

TEST(IpmScalar, KeepsTheFactorAndSolvesTheUnshiftedSystem) {
    CscLower A = saddle(kNx, kM, 3);
    const std::size_t n = static_cast<std::size_t>(A.n);
    IpmSession s;
    ASSERT_EQ(s.analyse(A, {}, ipopt_like(), scalar_on()), ErrorCode::Success);
    for (int step = 0; step < 4; ++step) {
        for (Int j = 0; j < kNx; ++j) A.values[static_cast<std::size_t>(A.col_ptr[static_cast<std::size_t>(j)])] *= 1.5;
        ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
        EXPECT_EQ(s.info().scalar_path, 1);
        EXPECT_EQ(s.inertia().negative, kM);
        EXPECT_EQ(s.inertia().positive, kNx);
        const std::vector<double> x1 = random_vector(n, 10u + static_cast<unsigned>(step));
        const std::vector<double> x2 = random_vector(n, 20u + static_cast<unsigned>(step));
        std::vector<double> b = times(A, x1);
        const std::vector<double> b2 = times(A, x2);
        b.insert(b.end(), b2.begin(), b2.end());
        ASSERT_EQ(s.solve(b.data(), A.n, 2), 0);
        EXPECT_LT(max_diff(std::vector<double>(b.begin(), b.begin() + A.n), x1), 1e-7);
        EXPECT_LT(max_diff(std::vector<double>(b.begin() + A.n, b.end()), x2), 1e-7);
    }
    EXPECT_EQ(s.stats().scalar_kept, 4);
    EXPECT_EQ(s.stats().scalar_stalled, 0);
    EXPECT_EQ(s.stats().accepted, 4);
}

TEST(IpmScalar, ZeroRightHandSide) {
    const CscLower A = saddle(kNx, kM, 4);
    IpmSession s;
    ASSERT_EQ(s.analyse(A, {}, ipopt_like(), scalar_on()), ErrorCode::Success);
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    std::vector<double> b(static_cast<std::size_t>(A.n), 0.0);
    ASSERT_EQ(s.solve(b.data(), A.n, 1), 0);
    for (double v : b) EXPECT_EQ(v, 0.0);
    EXPECT_EQ(s.stats().scalar_stalled, 0);
}

TEST(IpmScalar, WrongInertiaIsTheExactFactorizations) {
    // Classified on a convex first step; then variable kNx - 1, in no
    // constraint's own column, gets a strongly negative Hessian entry.
    CscLower A = saddle(kNx, kM, 5);
    IpmSession s, ref;
    ASSERT_EQ(s.analyse(A, {}, ipopt_like(), scalar_on()), ErrorCode::Success);
    ASSERT_EQ(ref.analyse(A, {}, ipopt_like(), IpmControl{}), ErrorCode::Success);
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    A.values[static_cast<std::size_t>(A.col_ptr[kNx - 1])] = -1e4;
    for (int k = 0; k < 10; ++k) {
        ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
        ASSERT_EQ(ref.factor(A.values), IpmFactorStatus::Ok);
        // Checked: the first two, then every fifth in a row.
        EXPECT_EQ(s.info().scalar_path, k < 2 || k % 5 == 4 ? 0 : 1);
        EXPECT_EQ(s.inertia().negative, ref.inertia().negative);
        EXPECT_GT(s.inertia().negative, kM);
    }
    EXPECT_EQ(s.stats().scalar_wrong_inertia, 10);
    EXPECT_EQ(s.stats().scalar_checked, 4);
    // Genuine wrong inertia is no failure of the path: it is used again.
    A.values[static_cast<std::size_t>(A.col_ptr[kNx - 1])] = 5.0;
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    EXPECT_EQ(s.info().scalar_path, 1);
}

TEST(IpmScalar, StalledRefinementRefactorsThenGivesUp) {
    // J H^-1 J^T is far below the shift, so the shifted factor is a useless
    // preconditioner for the multipliers.
    const CscLower A = saddle(kNx, kM, 6, 1e-6);
    const std::size_t n = static_cast<std::size_t>(A.n);
    IpmSession s;
    ASSERT_EQ(s.analyse(A, {}, ipopt_like(), scalar_on()), ErrorCode::Success);
    for (int step = 0; step < 5; ++step) {
        ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
        EXPECT_EQ(s.info().scalar_path, step < 3 ? 1 : 0);
        const std::vector<double> x = random_vector(n, 30);
        std::vector<double> b(n, 1.0);
        const std::vector<double> rhs = b;
        ASSERT_EQ(s.solve(b.data(), A.n, 1), 0);
        EXPECT_EQ(s.info().scalar_path, 0);
        EXPECT_EQ(s.inertia().negative, kM);
        const std::vector<double> r = times(A, b);
        double xmax = 0.0;
        for (double v : b) xmax = std::max(xmax, std::fabs(v));
        EXPECT_LT(max_diff(r, rhs) / xmax, 1e-12);
        // A second solve uses the multifrontal factor directly.
        std::vector<double> b2 = rhs;
        ASSERT_EQ(s.solve(b2.data(), A.n, 1), 0);
        EXPECT_EQ(b2, b);
    }
    EXPECT_EQ(s.stats().scalar_stalled, 3);
    EXPECT_EQ(s.stats().scalar_kept, 3);
    // A new analysis starts over.
    ASSERT_EQ(s.analyse(A, {}, ipopt_like(), scalar_on()), ErrorCode::Success);
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    EXPECT_EQ(s.info().scalar_path, 1);
}

TEST(IpmScalar, ContradictedInertiaIsNotAccepted) {
    // The second matrix' first eigenvalue is negative, but smaller than the
    // shift that makes its pivot positive.
    CscLower A;
    A.n = 2;
    A.col_ptr = {0, 1, 2};
    A.row_idx = {0, 1};
    A.values = {1.0, -1.0};
    IpmSession s;
    ASSERT_EQ(s.analyse(A, {}, ipopt_like(), scalar_on()), ErrorCode::Success);
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    std::vector<double> b{1.0, 1.0};
    ASSERT_EQ(s.solve(b.data(), 2, 1), 0);
    EXPECT_EQ(s.stats().accepted, 1);
    A.values[0] = -1e-10;
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    ASSERT_EQ(s.info().scalar_path, 1);
    EXPECT_EQ(s.inertia().negative, 1);
    b = {1.0, 1.0};
    ASSERT_EQ(s.solve(b.data(), 2, 1), 0);
    EXPECT_NEAR(b[0] * 1e-10, -1.0, 1e-12);
    EXPECT_NEAR(b[1], -1.0, 1e-12);
    EXPECT_EQ(s.inertia().negative, 2);
    EXPECT_EQ(s.stats().scalar_contradicted, 1);
    EXPECT_EQ(s.stats().accepted, 1);
    EXPECT_EQ(s.expected_negatives(), 1);
}

TEST(IpmScalar, NotWithDiagonalRegularization) {
    CscLower A;
    A.n = 2;
    A.col_ptr = {0, 1, 2};
    A.row_idx = {0, 1};
    A.values = {1.0, -1.0};
    const std::vector<int8_t> sign{1, -1};
    Control c = ipopt_like();
    c.reg_diag_sign = sign.data();
    c.reg_diag_tol = 1.0;
    IpmSession s;
    ASSERT_EQ(s.analyse(A, {}, c, scalar_on()), ErrorCode::Success);
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    EXPECT_EQ(s.info().scalar_path, 0);
    std::vector<double> b{1.0, 1.0};
    ASSERT_EQ(s.solve(b.data(), 2, 1), 0);
    EXPECT_NEAR(b[0], 0.5, 1e-12);
    EXPECT_NEAR(b[1], -0.5, 1e-12);
}

// saddle() with a slack/multiplier pair for the first `pairs` variables:
// rows n + 2k (slack) and n + 2k + 1 (multiplier of x_k - s_k).
CscLower with_slacks(Int nx, Int m, Int pairs, unsigned seed) {
    // Every variable coupled: one in a single constraint is a pair too.
    const CscLower K = saddle(nx, m, seed, 1.0, 0.0, 1);
    CscLower A;
    A.n = K.n + 2 * pairs;
    A.col_ptr.push_back(0);
    const auto add = [&](Int r, double v) {
        A.row_idx.push_back(r);
        A.values.push_back(v);
    };
    for (Int c = 0; c < A.n; ++c) {
        if (c < K.n) {
            for (Int p = K.col_ptr[static_cast<std::size_t>(c)]; p < K.col_ptr[static_cast<std::size_t>(c) + 1]; ++p)
                add(K.row_idx[static_cast<std::size_t>(p)], K.values[static_cast<std::size_t>(p)]);
            if (c < pairs) add(K.n + 2 * c + 1, 1.0);
        } else if ((c - K.n) % 2 == 0) {
            add(c, 2.0);
            add(c + 1, -1.0);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

TEST(IpmScalar, AutoStaysOffWhereSlackPairsAreMany) {
    const CscLower few = with_slacks(kNx, kM, 5, 11), many = with_slacks(kNx, kM, 30, 12);
    EXPECT_FALSE(slack_pairs_reach(few, 0.2));
    EXPECT_TRUE(slack_pairs_reach(few, 0.1));
    EXPECT_TRUE(slack_pairs_reach(many, 0.2));
    EXPECT_FALSE(slack_pairs_reach(with_slacks(kNx, kM, 0, 11), 0.1));
    IpmControl on = scalar_on(), automatic = scalar_on();
    automatic.scalar_auto = true;
    const auto path = [](const CscLower &A, const IpmControl &ipm) {
        IpmSession s;
        EXPECT_EQ(s.analyse(A, {}, ipopt_like(), ipm), ErrorCode::Success);
        EXPECT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
        EXPECT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
        return s.info().scalar_path;
    };
    EXPECT_EQ(path(few, on), 1);
    EXPECT_EQ(path(few, automatic), 1);
    EXPECT_EQ(path(many, on), 1);
    EXPECT_EQ(path(many, automatic), 0);
}

TEST(IpmScalar, PartialSolvesUseTheMultifrontalFactor) {
    const CscLower A = saddle(kNx, kM, 7);
    const std::size_t n = static_cast<std::size_t>(A.n);
    IpmSession s;
    ASSERT_EQ(s.analyse(A, {}, ipopt_like(), scalar_on()), ErrorCode::Success);
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    ASSERT_EQ(s.info().scalar_path, 1);
    const std::vector<double> x = random_vector(n, 40);
    std::vector<double> b = times(A, x);
    ASSERT_EQ(s.solve(b.data(), A.n, 1, SolveJob::Forward), 0);
    ASSERT_EQ(s.solve(b.data(), A.n, 1, SolveJob::DiagOnly), 0);
    ASSERT_EQ(s.solve(b.data(), A.n, 1, SolveJob::Backward), 0);
    EXPECT_LT(max_diff(b, x), 1e-9);
    EXPECT_EQ(s.stats().scalar_stalled, 0);
}

TEST(IpmScalar, NotWithAScalingToComputeNorAboveTheWorkLimit) {
    const CscLower A = saddle(kNx, kM, 8);
    Control c = ipopt_like();
    c.scaling = ScalingMethod::Equilibration;
    IpmSession s;
    ASSERT_EQ(s.analyse(A, {}, c, scalar_on()), ErrorCode::Success);
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    EXPECT_EQ(s.info().scalar_path, 0);
    s.set_control(ipopt_like());
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    EXPECT_EQ(s.info().scalar_path, 1);

    IpmControl ipm = scalar_on();
    ipm.scalar_max_work = 1.0;
    ASSERT_EQ(s.analyse(A, {}, ipopt_like(), ipm), ErrorCode::Success);
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    EXPECT_EQ(s.info().scalar_path, 0);
}

TEST(IpmScalar, DuplicateEntriesAreSummed) {
    // Every diagonal entry of H split in two.
    const CscLower A = saddle(kNx, kM, 9);
    CscLower D;
    D.n = A.n;
    D.col_ptr.push_back(0);
    for (Int c = 0; c < A.n; ++c) {
        for (Int p = A.col_ptr[static_cast<std::size_t>(c)]; p < A.col_ptr[static_cast<std::size_t>(c) + 1]; ++p) {
            const Int r = A.row_idx[static_cast<std::size_t>(p)];
            const double v = A.values[static_cast<std::size_t>(p)];
            const int parts = r == c ? 2 : 1;
            for (int k = 0; k < parts; ++k) {
                D.row_idx.push_back(r);
                D.values.push_back(v / parts);
            }
        }
        D.col_ptr.push_back(static_cast<Int>(D.row_idx.size()));
    }
    IpmSession s;
    ASSERT_EQ(s.analyse(D, {}, ipopt_like(), scalar_on()), ErrorCode::Success);
    ASSERT_EQ(s.factor(D.values), IpmFactorStatus::Ok);
    EXPECT_EQ(s.info().scalar_path, 1);
    const std::vector<double> x = random_vector(static_cast<std::size_t>(A.n), 50);
    std::vector<double> b = times(A, x);
    ASSERT_EQ(s.solve(b.data(), A.n, 1), 0);
    EXPECT_LT(max_diff(b, x), 1e-7);
}
