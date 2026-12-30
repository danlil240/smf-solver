#include "optional_libraries.hpp"
#include "../benchmarks/common/validation.hpp"
#include "smf/control.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/info.hpp"
#include "smf/numeric_front.hpp"
#include "smf/refinement.hpp"
#include "smf/solver.hpp"
#include "smf/workspace.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <span>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace smf;

TEST(DelayedPivots, CrossFrontNonsingular) {
    // 1. Single cross-front delay:
    // 3x3 matrix with nemin=1 and OrderingMethod detail:
    // Node 0 has A(0,0) = 0.0, connects to node 2 with A(2,0) = 1.0.
    // Node 1 has A(1,1) = 4.0, connects to node 2 with A(2,1) = 1.0.
    // Node 2 has A(2,2) = 2.0.
    // Supernode 0 has 1 eligible column {0} with zero diagonal and extension row {2}.
    // Column 0 MUST be delayed from supernode 0 into its parent (supernode 2),
    // where it meets A(2,0) = 1.0 and is factored nonsingularly!
    {
        CscLower A;
        A.n = 3;
        A.col_ptr = {0, 2, 4, 5};
        A.row_idx = {0, 2, 1, 2, 2};
        A.values = {0.0, 1.0, 4.0, 1.0, 2.0};

        Control ctrl;
        ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
        ctrl.nemin = 1;
        ctrl.pivot_u = 0.01;

        Info info;
        Solver solver;
        auto ak = solver.analyse(A, ctrl, info);
        ASSERT_NE(ak.get(), nullptr);
        ASSERT_GE(ak->supernodes.size(), 2u);

        FactorKeep fk;
        FactorStatus st = solver.factor(*ak, ctrl, info, fk);
        ASSERT_EQ(st, FactorStatus::Success);
        EXPECT_GT(info.delayed_pivots, 0);
        EXPECT_EQ(info.num_zero, 0);
        EXPECT_EQ(info.numerical_rank, 3);
        // Eigenvalues of [[0,0,1],[0,4,1],[1,1,2]]: det = -4 < 0, trace = 6 > 0 -> 2 pos, 1 neg
        EXPECT_EQ(info.num_positive, 2);
        EXPECT_EQ(info.num_negative, 1);

        std::vector<double> b = {3.0, 5.0, 4.0};
        std::vector<double> x = b;
        ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), 3, 1), 0);
        auto val = smf::bench::validate(A, b, x, 1);
        EXPECT_TRUE(smf::bench::is_qualified_validation(val))
            << "eta_inf=" << val.eta_inf << " omega=" << val.omega;
    }

    // 2. Multiple children delaying into the same parent:
    // Both leaf 0 (A(0,0)=0, A(3,0)=2) and leaf 1 (A(1,1)=0, A(2,1)=3) delay into ancestors!
    {
        CscLower A;
        A.n = 4;
        A.col_ptr = {0, 2, 4, 6, 7};
        A.row_idx = {
            0, 3,    // col 0: A(0,0)=0, A(3,0)=2
            1, 2,    // col 1: A(1,1)=0, A(2,1)=3
            2, 3,    // col 2: A(2,2)=1, A(3,2)=0.5
            3        // col 3: A(3,3)=-1
        };
        A.values = {
            0.0, 2.0,
            0.0, 3.0,
            1.0, 0.5,
            -1.0
        };

        Control ctrl;
        ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
        ctrl.nemin = 1;
        ctrl.pivot_u = 0.01;

        Info info;
        Solver solver;
        auto ak = solver.analyse(A, ctrl, info);
        ASSERT_NE(ak.get(), nullptr);

        FactorKeep fk;
        ASSERT_EQ(solver.factor(*ak, ctrl, info, fk), FactorStatus::Success);
        EXPECT_GE(info.delayed_pivots, 1);
        EXPECT_EQ(info.num_zero, 0);
        EXPECT_EQ(info.numerical_rank, 4);
        EXPECT_EQ(info.num_positive, 2);
        EXPECT_EQ(info.num_negative, 2);

        std::vector<double> b = {2.0, -3.0, 1.0, 4.0};
        std::vector<double> x = b;
        ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), 4, 1), 0);
        auto val = smf::bench::validate(A, b, x, 1);
        EXPECT_TRUE(smf::bench::is_qualified_validation(val));
    }

    // 3. Multi-level delay: leaf 0 has A(0,0)=0, A(1,0)=0 (structural), A(2,0)=2.0;
    // middle node 1 has A(1,1)=5.0, A(2,1)=1.0; root 2 has A(2,2)=0.0.
    // Column 0 is delayed from node 0 -> node 1 (where A(1,0)=0 so it STILL cannot pivot!) -> root 2 (where it pivots with 2)!
    {
        CscLower A;
        A.n = 3;
        A.col_ptr = {0, 3, 5, 6};
        A.row_idx = {0, 1, 2, 1, 2, 2};
        A.values = {0.0, 0.0, 2.0, 5.0, 1.0, 0.0};

        Control ctrl;
        ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
        ctrl.nemin = 1;
        ctrl.pivot_u = 0.05;

        Info info;
        Solver solver;
        auto ak = solver.analyse(A, ctrl, info);
        ASSERT_NE(ak.get(), nullptr);

        FactorKeep fk;
        ASSERT_EQ(solver.factor(*ak, ctrl, info, fk), FactorStatus::Success);
        EXPECT_EQ(info.num_zero, 0);
        EXPECT_EQ(info.numerical_rank, 3);
        EXPECT_EQ(info.num_positive, 2);
        EXPECT_EQ(info.num_negative, 1);

        std::vector<double> b = {4.0, 6.0, -2.0};
        std::vector<double> x = b;
        ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), 3, 1), 0);
        auto val = smf::bench::validate(A, b, x, 1);
        EXPECT_TRUE(smf::bench::is_qualified_validation(val));
    }

    // 4. Genuinely singular root after delay:
    // Column 0 has A(0,0)=0, A(2,0)=0 (stored structurally), so it delays to root 2 and is still zero at root!
    {
        CscLower A;
        A.n = 3;
        A.col_ptr = {0, 2, 4, 5};
        A.row_idx = {0, 2, 1, 2, 2};
        A.values = {0.0, 0.0, 4.0, 1.0, 3.0};

        Control ctrl;
        ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
        ctrl.nemin = 1;
        ctrl.pivot_u = 0.01;

        Info info;
        Solver solver;
        auto ak = solver.analyse(A, ctrl, info);
        ASSERT_NE(ak.get(), nullptr);

        FactorKeep fk;
        EXPECT_EQ(solver.factor(*ak, ctrl, info, fk), FactorStatus::Singular);
        EXPECT_GE(info.num_zero, 1);
        EXPECT_EQ(info.numerical_rank, 2);
    }
}

TEST(DelayedPivots, ExtensionRowGrowth) {
    // Direct NumericFront test:
    // 1 eligible column (row 0) with tiny diagonal F(0,0) = 1e-6,
    // and 1 extension row (row 1) with large coupling F(1,0) = 10.0.
    // With pivot_u = 0.01, |F(0,0)| = 1e-6 < u * |F(1,0)| = 0.1,
    // so column 0 MUST fail the full-column stability check and be delayed!
    {
        NumericFront front({0, 1}, 1);
        front.at(0, 0) = 1e-6;
        front.at(1, 0) = 10.0;
        front.at(1, 1) = 0.0;

        Control ctrl;
        ctrl.pivot_u = 0.01;
        ctrl.small_pivot = 1e-20;

        FrontResult res = factor_front_reference(front, ctrl, ctrl.small_pivot, false);
        EXPECT_EQ(res.status, ErrorCode::Success);
        EXPECT_EQ(res.num_accepted, 0);
        EXPECT_EQ(res.delayed_count, 1);
        ASSERT_EQ(res.delayed_col_ids.size(), 1u);
        EXPECT_EQ(res.delayed_col_ids[0], 0);
    }

    // End-to-end Solver test where an ill-conditioned local diagonal (1e-8) with large
    // extension coupling (10.0) must be delayed to its parent rather than causing 1e8 element growth!
    {
        CscLower A;
        A.n = 3;
        A.col_ptr = {0, 2, 4, 5};
        A.row_idx = {0, 2, 1, 2, 2};
        A.values = {1e-8, 10.0, 5.0, 1.0, 2.0};

        Control ctrl;
        ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
        ctrl.nemin = 1;
        ctrl.pivot_u = 0.01;

        Info info;
        Solver solver;
        auto ak = solver.analyse(A, ctrl, info);
        ASSERT_NE(ak.get(), nullptr);

        FactorKeep fk;
        ASSERT_EQ(solver.factor(*ak, ctrl, info, fk), FactorStatus::Success);
        EXPECT_GT(info.delayed_pivots, 0);
        EXPECT_EQ(info.num_zero, 0);

        std::vector<double> b = {10.0, 6.0, 13.0};
        std::vector<double> x = b;
        ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), 3, 1), 0);
        auto val = smf::bench::validate(A, b, x, 1);
        EXPECT_TRUE(smf::bench::is_qualified_validation(val))
            << "eta_inf=" << val.eta_inf << " omega=" << val.omega;
    }
}

TEST(DelayedPivots, ParallelThreadsConsistency) {
    CscLower A;
    A.n = 4;
    A.col_ptr = {0, 2, 4, 6, 7};
    A.row_idx = {0, 3, 1, 2, 2, 3, 3};
    A.values = {0.0, 2.0, 0.0, 3.0, 1.0, 0.5, -1.0};

    std::vector<double> b = {2.0, -3.0, 1.0, 4.0};
    std::vector<double> x_ref;

    for (int threads : {1, 2, 4}) {
        Control ctrl;
        ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
        ctrl.nemin = 1;
        ctrl.pivot_u = 0.01;
        ctrl.num_threads = threads;
        ctrl.auto_threads = false;  // small test trees
        ctrl.deterministic = true;

        Info info;
        Solver solver;
        auto ak = solver.analyse(A, ctrl, info);
        ASSERT_NE(ak.get(), nullptr);
        FactorKeep fk;
        ASSERT_EQ(solver.factor(*ak, ctrl, info, fk), FactorStatus::Success)
            << "threads=" << threads;
        EXPECT_EQ(info.num_positive, 2);
        EXPECT_EQ(info.num_negative, 2);
        EXPECT_EQ(info.num_zero, 0);

        std::vector<double> x = b;
        ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), 4, 1), 0);
        auto val = smf::bench::validate(A, b, x, 1);
        EXPECT_TRUE(smf::bench::is_qualified_validation(val));
        if (threads == 1) {
            x_ref = x;
        } else {
            for (std::size_t i = 0; i < x.size(); ++i) {
                EXPECT_DOUBLE_EQ(x[i], x_ref[i]) << "Thread mismatch at i=" << i;
            }
        }
    }
}

namespace {

// KKT [H B^T; B 0] (H: 5-point Laplacian of a g x g grid with diagonal
// hdiag; m zero-diagonal constraint rows, row c coupling variables
// 3c, 3c+1, 3c+2 mod g^2). AMD eliminates the degree-3 constraint rows
// early, where they cannot pivot, so its factorization delays them.
CscLower delayed_kkt(int g, int m, double hdiag)
{
    const int nx = g * g, n = nx + m;
    std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(n));
    for (int y = 0; y < g; ++y)
        for (int x = 0; x < g; ++x) {
            const int j = y * g + x;
            auto &c = cols[static_cast<std::size_t>(j)];
            c.push_back({j, hdiag});
            if (x + 1 < g) c.push_back({j + 1, -1.0});
            if (y + 1 < g) c.push_back({j + g, -1.0});
        }
    const double coef[3] = {1.0, -0.5, 0.25};
    for (int k = 0; k < m; ++k) {
        const int row = nx + k;
        for (int t = 0; t < 3; ++t)
            cols[static_cast<std::size_t>((3 * k + t) % nx)].push_back({row, coef[t]});
        cols[static_cast<std::size_t>(row)].push_back({row, 0.0});
    }
    CscLower A;
    A.n = n;
    A.col_ptr.assign(1, 0);
    for (auto &c : cols) {
        std::sort(c.begin(), c.end());
        for (auto [i, v] : c) {
            A.row_idx.push_back(i);
            A.values.push_back(v);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

} // namespace

TEST(DelayedPivots, RealizedDelayTriggerReanalysesOnce) {
    SMF_NEEDS_AMD();
    const int g = 30, m = 300;
    const CscLower A = delayed_kkt(g, m, 4.0);
    const int n = A.n;

    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.nemin = 1;  // no amalgamation: a constraint row keeps its own front

    // Precondition: the AMD factorization delays more than 5% of n.
    {
        Solver s0;
        Info i0;
        Control c0 = ctrl;
        c0.ordering = OrderingMethod::AMD;
        auto a0 = s0.analyse(A, c0, i0);
        ASSERT_NE(a0.get(), nullptr);
        FactorKeep f0;
        ASSERT_EQ(s0.factor(*a0, c0, i0, f0), FactorStatus::Success);
        std::printf("[RealizedDelay] AMD factor: %d delays, n = %d\n", i0.delayed_pivots, n);
        ASSERT_GT(i0.delayed_pivots, n / 20);
    }

    ctrl.matching_trigger = MatchingTrigger::RealizedDelays;
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    EXPECT_EQ(info.ordering_used, static_cast<int>(OrderingMethod::AMD));

    // First factor: delays > 5% of n, so it re-analyses with the matching
    // ordering and factors again.
    NumericWorkspace ws;
    FactorKeep fk;
    Info i1;
    ASSERT_EQ(solver.factor(*ak, std::span<const double>(A.values), ctrl, i1, fk, ws),
              FactorStatus::Success);
    std::printf("[RealizedDelay] after re-analysis: %d delays\n", i1.delayed_pivots);
    EXPECT_EQ(i1.matching_reanalyses, 1);
    EXPECT_EQ(i1.ordering_used, static_cast<int>(OrderingMethod::Matching));
    EXPECT_LE(i1.delayed_pivots, n / 20);
    EXPECT_EQ(i1.num_positive, g * g);
    EXPECT_EQ(i1.num_negative, m);
    {
        std::vector<double> b(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) b[static_cast<std::size_t>(i)] = 1.0 + 0.01 * i;
        std::vector<double> x = b;
        ASSERT_EQ(solver.solve(fk, ctrl, i1, x.data(), n, 1), 0);
        auto val = smf::bench::validate(A, b, x, 1);
        EXPECT_TRUE(smf::bench::is_qualified_validation(val))
            << "eta_inf=" << val.eta_inf << " omega=" << val.omega;
    }

    // Second factor, new values (same pattern): keeps the matching analysis,
    // no further re-analysis.
    const CscLower A2 = delayed_kkt(g, m, 5.0);
    Info i2;
    FactorKeep fk2;
    ASSERT_EQ(solver.factor(*ak, A2, ctrl, i2, fk2, ws), FactorStatus::Success);
    EXPECT_EQ(i2.matching_reanalyses, 0);
    EXPECT_EQ(i2.ordering_used, static_cast<int>(OrderingMethod::Matching));
    EXPECT_LE(i2.delayed_pivots, n / 20);
    {
        std::vector<double> b(static_cast<std::size_t>(n), 1.0);
        std::vector<double> x = b;
        ASSERT_EQ(solver.solve(fk2, ctrl, i2, x.data(), n, 1), 0);
        auto val = smf::bench::validate(A2, b, x, 1);
        EXPECT_TRUE(smf::bench::is_qualified_validation(val))
            << "eta_inf=" << val.eta_inf << " omega=" << val.omega;
    }

    // Predicted (the default) never re-analyses inside factor().
    Control pc;
    pc.matrix_type = MatrixType::RealSymmetricIndefinite;
    Solver ps;
    Info pi;
    auto pak = ps.analyse(A, pc, pi);
    ASSERT_NE(pak.get(), nullptr);
    FactorKeep pfk;
    ASSERT_EQ(ps.factor(*pak, pc, pi, pfk), FactorStatus::Success);
    EXPECT_EQ(pi.matching_reanalyses, 0);
}

namespace {

// Two children A = [0, E) and B = [E, 2E) under a root C = [2E, 2E + R),
// in identity order: A11 and B11 structurally dense, every A / B column
// coupled to every C row. With `nasty`, four columns of A are numerically
// zero inside A11 (diagonal included):
//  - a = 5 and b = 200 (different 128-wide APTP tiles) see only A(b, a) = 1:
//    each fails its own tile, so APTP fails both; the TPP fallback takes
//    them as the 2x2 [[0, 1], [1, 0]].
//  - z = 7 and z2 = 250 see only C rows (A(2E, z) = A(2E + 1, z2) = 1):
//    no eligible pivot exists for them in A, so they fail APTP and TPP both
//    and are delayed to C, where they pivot against those rows.
// Without `nasty` every diagonal is large: nothing fails or delays.
CscLower aptp_fallback_matrix(bool nasty) {
    const Int E = 300, R = 20, n = 2 * E + R;
    const Int a = 5, b = 200, z = 7, z2 = 250;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    const auto special = [&](Int j) { return nasty && (j == a || j == b || j == z || j == z2); };
    CscLower A;
    A.n = n;
    A.col_ptr.assign(static_cast<std::size_t>(n) + 1, 0);
    for (Int j = 0; j < n; ++j) {
        const bool in_c = j >= 2 * E;
        const Int blk_end = in_c ? n : (j < E ? E : 2 * E);
        for (Int i = j; i < blk_end; ++i) {
            double v;
            if (i == j) v = (j % 2 == 0 ? 1.0 : -1.0) * (10.0 + uni(rng));
            else v = 0.05 * uni(rng);
            if (special(i) || special(j)) v = 0.0;
            if (nasty && j == a && i == b) v = 1.0;
            A.row_idx.push_back(i);
            A.values.push_back(v);
        }
        if (!in_c) {
            for (Int i = 2 * E; i < n; ++i) {
                double v = special(j) ? 0.0 : 0.01 * uni(rng);
                if (nasty && j == z && i == 2 * E) v = 1.0;
                if (nasty && j == z2 && i == 2 * E + 1) v = 1.0;
                A.row_idx.push_back(i);
                A.values.push_back(v);
            }
        }
        A.col_ptr[static_cast<std::size_t>(j) + 1] = static_cast<Int>(A.row_idx.size());
    }
    return A;
}

Control aptp_fallback_control(std::vector<Int> &perm, Int n) {
    perm.resize(static_cast<std::size_t>(n));
    std::iota(perm.begin(), perm.end(), Int{0});
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.ordering = OrderingMethod::UserSupplied;
    ctrl.user_perm = perm.data();
    ctrl.scaling = ScalingMethod::None;
    ctrl.front_kernel = FrontKernel::Aptp;
    return ctrl;
}

} // namespace

// Columns that fail APTP but pass the TPP fallback, and columns that fail
// both and are delayed to the parent.
TEST(DelayedPivots, AptpFallbackThenDelay) {
    const CscLower A = aptp_fallback_matrix(true);
    std::vector<Int> perm;
    const Control ctrl = aptp_fallback_control(perm, A.n);
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    ASSERT_GE(ak->supernodes.size(), 3u);
    FactorKeep fk;
    NumericWorkspace ws;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, ws), FactorStatus::Success);
    EXPECT_GE(info.aptp_failed_columns, 4);
    EXPECT_EQ(info.delayed_pivots, 2);
    EXPECT_EQ(info.num_zero, 0);
    std::vector<double> b(static_cast<std::size_t>(A.n));
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = std::cos(0.1 * static_cast<double>(i));
    std::vector<double> x = b;
    ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), static_cast<int>(A.n), 1), 0);
    const auto val = smf::bench::validate(A, b, x, 1);
    EXPECT_TRUE(smf::bench::is_qualified_validation(val))
        << "eta_inf=" << val.eta_inf << " omega=" << val.omega;

    // The TPP engine agrees on inertia (and delays the same two columns).
    Control tc = ctrl;
    tc.front_kernel = FrontKernel::Tpp;
    Info ti;
    FactorKeep tfk;
    NumericWorkspace tws;
    ASSERT_EQ(solver.factor(*ak, A, tc, ti, tfk, tws), FactorStatus::Success);
    EXPECT_EQ(ti.aptp_failed_columns, 0);
    EXPECT_EQ(ti.delayed_pivots, 2);
    EXPECT_EQ(ti.num_positive, info.num_positive);
    EXPECT_EQ(ti.num_negative, info.num_negative);

    // Auto is Tpp by default (aptp_min_elig = 0); with a cutoff the 300-column
    // front of A (and of B) takes APTP.
    Control ac = ctrl;
    ac.front_kernel = FrontKernel::Auto;
    Info ai;
    ASSERT_EQ(solver.factor(*ak, A, ac, ai, tfk, tws), FactorStatus::Success);
    EXPECT_EQ(ai.aptp_failed_columns, 0);
    ac.aptp_min_elig = 128;
    ASSERT_EQ(solver.factor(*ak, A, ac, ai, tfk, tws), FactorStatus::Success);
    EXPECT_EQ(ai.aptp_failed_columns, info.aptp_failed_columns);
    EXPECT_EQ(ai.delayed_pivots, 2);
    ac.aptp_min_elig = 301;
    ASSERT_EQ(solver.factor(*ak, A, ac, ai, tfk, tws), FactorStatus::Success);
    EXPECT_EQ(ai.aptp_failed_columns, 0);
}

// A refactorization with benign values starts from clean counters: no
// APTP failures and no delays left over from the previous factor().
TEST(DelayedPivots, AptpRefactorStartsClean) {
    const CscLower A = aptp_fallback_matrix(true);
    const CscLower A2 = aptp_fallback_matrix(false);
    std::vector<Int> perm;
    const Control ctrl = aptp_fallback_control(perm, A.n);
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    FactorKeep fk;
    NumericWorkspace ws;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, ws), FactorStatus::Success);
    ASSERT_GT(info.aptp_failed_columns, 0);
    ASSERT_GT(info.delayed_pivots, 0);
    ASSERT_EQ(solver.factor(*ak, A2, ctrl, info, fk, ws), FactorStatus::Success);
    EXPECT_EQ(info.aptp_failed_columns, 0);
    EXPECT_EQ(info.delayed_pivots, 0);
    std::vector<double> b(static_cast<std::size_t>(A2.n), 1.0);
    std::vector<double> x = b;
    ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), static_cast<int>(A2.n), 1), 0);
    const auto val = smf::bench::validate(A2, b, x, 1);
    EXPECT_TRUE(smf::bench::is_qualified_validation(val))
        << "eta_inf=" << val.eta_inf << " omega=" << val.omega;
}

namespace {

// delayed_kkt with every constraint diagonal set to `cdiag` (same pattern).
CscLower delayed_kkt_cdiag(int g, int m, double hdiag, double cdiag)
{
    CscLower A = delayed_kkt(g, m, hdiag);
    const int nx = g * g;
    for (Int j = nx; j < A.n; ++j)
        for (Int p = A.col_ptr[static_cast<std::size_t>(j)]; p < A.col_ptr[static_cast<std::size_t>(j) + 1]; ++p)
            if (A.row_idx[static_cast<std::size_t>(p)] == j) A.values[static_cast<std::size_t>(p)] = cdiag;
    return A;
}

// As delayed_kkt on a g x g x g grid (7-point Laplacian, diagonal hdiag):
// enough front work for the tree-parallel engine.
CscLower delayed_kkt3d(int g, int m, double hdiag)
{
    const int nx = g * g * g, n = nx + m;
    std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(n));
    for (int z = 0; z < g; ++z)
        for (int y = 0; y < g; ++y)
            for (int x = 0; x < g; ++x) {
                const int j = (z * g + y) * g + x;
                auto &c = cols[static_cast<std::size_t>(j)];
                c.push_back({j, hdiag});
                if (x + 1 < g) c.push_back({j + 1, -1.0});
                if (y + 1 < g) c.push_back({j + g, -1.0});
                if (z + 1 < g) c.push_back({j + g * g, -1.0});
            }
    const double coef[3] = {1.0, -0.5, 0.25};
    for (int k = 0; k < m; ++k) {
        const int row = nx + k;
        for (int t = 0; t < 3; ++t)
            cols[static_cast<std::size_t>((7 * k + 3 * t) % nx)].push_back({row, coef[t]});
        cols[static_cast<std::size_t>(row)].push_back({row, 0.0});
    }
    CscLower A;
    A.n = n;
    A.col_ptr.assign(1, 0);
    for (auto &c : cols) {
        std::sort(c.begin(), c.end());
        for (auto [i, v] : c) {
            A.row_idx.push_back(i);
            A.values.push_back(v);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

Control budget_control()
{
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.nemin = 1;
    ctrl.ordering = OrderingMethod::AMD;  // delays the constraint rows (see delayed_kkt)
    ctrl.scaling = ScalingMethod::None;
    ctrl.pivot_u = 0.01;
    return ctrl;
}

} // namespace

// Control::delay_budget: once the running delayed count reaches the budget
// the remaining fronts static-pivot (static_pivot_tol = 1e-8), so a KKT that
// delays more than 5% of n stops delaying at the budget, reports
// inertia_exact = false, and still solves accurately with refinement.
TEST(DelayedPivots, BudgetSwitchesToStatic) {
    const int g = 30, m = 300;
    const CscLower A = delayed_kkt(g, m, 4.0);
    const int n = A.n;
    Control ctrl = budget_control();
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);

    // Precondition (default budget -1 = unlimited): > 5% of n delayed, exact.
    NumericWorkspace ws;
    FactorKeep f0;
    Info i0;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, i0, f0, ws), FactorStatus::Success);
    ASSERT_GT(i0.delayed_pivots, n / 20);
    EXPECT_EQ(i0.static_pivots, 0);
    EXPECT_TRUE(i0.inertia_exact);

    ctrl.delay_budget = 10;
    FactorKeep fk;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, ws), FactorStatus::Success);
    std::printf("[Budget] unlimited: %d delays; budget 10: %d delays, %d static\n",
                i0.delayed_pivots, info.delayed_pivots, info.static_pivots);
    EXPECT_LE(info.delayed_pivots, 10);
    EXPECT_GT(info.static_pivots, 0);
    EXPECT_FALSE(info.inertia_exact);
    EXPECT_EQ(info.num_positive + info.num_negative + info.num_zero, n);

    std::vector<double> b(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) b[static_cast<std::size_t>(i)] = 1.0 + 0.01 * i;
    std::vector<double> x = b;
    SolveWorkspace sws;
    ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), n, 1, sws), 0);
    const RefinementResult rr = refine(A, fk, ctrl, b, x, 1, sws);
    const auto val = smf::bench::validate(A, b, x, 1);
    std::printf("[Budget] refinement: %d iterations, eta_inf=%.3e omega=%.3e\n", rr.iterations,
                val.eta_inf, val.omega);
    EXPECT_TRUE(smf::bench::is_qualified_validation(val))
        << "eta_inf=" << val.eta_inf << " omega=" << val.omega;

    // Budget 0: every front static-pivots from the start, no delays at all.
    ctrl.delay_budget = 0;
    Info iz;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, iz, fk, ws), FactorStatus::Success);
    EXPECT_EQ(iz.delayed_pivots, 0);
    EXPECT_GT(iz.static_pivots, 0);
    EXPECT_FALSE(iz.inertia_exact);
}

// A refactorization starts its budget afresh: well-conditioned values on the
// same pattern (and the same Info) give no static pivots and exact inertia.
TEST(DelayedPivots, BudgetResetsOnRefactor) {
    const int g = 30, m = 300;
    const CscLower A = delayed_kkt(g, m, 4.0);
    const CscLower A2 = delayed_kkt_cdiag(g, m, 4.0, -1.0);
    const int n = A.n;
    Control ctrl = budget_control();
    ctrl.delay_budget = 10;
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    NumericWorkspace ws;
    FactorKeep fk;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, ws), FactorStatus::Success);
    ASSERT_GT(info.static_pivots, 0);
    ASSERT_FALSE(info.inertia_exact);

    ASSERT_EQ(solver.factor(*ak, A2, ctrl, info, fk, ws), FactorStatus::Success);
    EXPECT_EQ(info.static_pivots, 0);
    EXPECT_TRUE(info.inertia_exact);
    EXPECT_LE(info.delayed_pivots, 10);
    EXPECT_EQ(info.num_positive, g * g);
    EXPECT_EQ(info.num_negative, m);
    std::vector<double> b(static_cast<std::size_t>(n), 1.0);
    std::vector<double> x = b;
    ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), n, 1), 0);
    const auto val = smf::bench::validate(A2, b, x, 1);
    EXPECT_TRUE(smf::bench::is_qualified_validation(val))
        << "eta_inf=" << val.eta_inf << " omega=" << val.omega;
}

// The budget counts per region of a tree partition fixed by the tree alone
// (each subtree from zero over its postorder; a top front from its
// children's end states), for every num_threads, 1 included: 1, 2 and 8
// threads make the same static/threshold choice on every front.
TEST(DelayedPivots, BudgetDeterministicUnderThreads) {
    const CscLower A = delayed_kkt3d(22, 1000, 8.0);
    const int n = A.n;
    Control ctrl = budget_control();
    ctrl.delay_budget = 25;
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    std::vector<double> b(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) b[static_cast<std::size_t>(i)] = std::sin(0.01 * i) + 1.0;
    std::vector<double> x_ref;
    Info ref;
    for (int threads : {1, 2, 8, 2}) {
        ctrl.num_threads = threads;
        ctrl.auto_threads = false;  // small test trees
        NumericWorkspace ws;
        FactorKeep fk;
        Info ri;
        ASSERT_EQ(solver.factor(*ak, A, ctrl, ri, fk, ws), FactorStatus::Success);
        std::printf("[Budget threads] %d threads: subtrees=%d delays=%d static=%d retries=%d neg=%d\n",
                    threads, ri.parallel_subtrees, ri.delayed_pivots, ri.static_pivots,
                    ri.delay_budget_retries, ri.num_negative);
        if (threads > 1) EXPECT_GT(ri.parallel_subtrees, 0);
        EXPECT_GT(ri.static_pivots, 0);
        EXPECT_FALSE(ri.inertia_exact);
        std::vector<double> x = b;
        ASSERT_EQ(solver.solve(fk, ctrl, ri, x.data(), n, 1), 0);
        SolveWorkspace sws;
        refine(A, fk, ctrl, b, x, 1, sws);
        const auto val = smf::bench::validate(A, b, x, 1);
        EXPECT_TRUE(smf::bench::is_qualified_validation(val))
            << "eta_inf=" << val.eta_inf << " omega=" << val.omega;
        if (x_ref.empty()) {
            x_ref = x;
            ref = ri;
            continue;
        }
        EXPECT_EQ(ri.delayed_pivots, ref.delayed_pivots) << threads;
        EXPECT_EQ(ri.static_pivots, ref.static_pivots) << threads;
        EXPECT_EQ(ri.delay_budget_retries, ref.delay_budget_retries) << threads;
        EXPECT_EQ(ri.num_positive, ref.num_positive) << threads;
        EXPECT_EQ(ri.num_negative, ref.num_negative) << threads;
        EXPECT_EQ(ri.num_zero, ref.num_zero) << threads;
        // Same factor up to BLAS rounding (threaded in the top part).
        double diff = 0.0, mag = 0.0;
        for (int i = 0; i < n; ++i) {
            diff = std::max(diff, std::abs(x[static_cast<std::size_t>(i)] - x_ref[static_cast<std::size_t>(i)]));
            mag = std::max(mag, std::abs(x_ref[static_cast<std::size_t>(i)]));
        }
        EXPECT_LE(diff, 1e-10 * mag) << threads;
    }
}

namespace {

// Children A = [0, 4) and B = [4, 8) of a root C = [8, 10), identity order,
// each block structurally dense, every A / B column coupled to both C rows.
// In A, columns 0 and 1 have d = 0.01, no coupling inside A and a 1.0 to C
// row 8 / 9: at u = 0.1 no 1x1 or 2x2 pivot accepts them, so A's kernel
// pivots columns 2 and 3 first (permuting the front's rows) and delays 0
// and 1. As 1x1 pivots they are harmless (|d| = 0.01, L = 100).
CscLower overshoot_matrix() {
    const Int n = 10;
    CscLower A;
    A.n = n;
    A.col_ptr.assign(1, 0);
    const auto add = [&](Int i, double v) {
        A.row_idx.push_back(i);
        A.values.push_back(v);
    };
    for (Int j = 0; j < n; ++j) {
        if (j < 8) {
            const Int blk_end = j < 4 ? 4 : 8;
            for (Int i = j; i < blk_end; ++i) {
                double v;
                if (i == j) v = (j == 0 || j == 1) ? 0.01 : (j % 2 == 0 ? 4.0 : -3.0) + 0.1 * j;
                else v = (j < 2 || i < 2) ? 0.0 : 0.5;
                add(i, v);
            }
            add(8, j == 0 ? 1.0 : (j == 1 ? 0.0 : 0.1 * (j + 1)));
            add(9, j == 1 ? 1.0 : (j == 0 ? 0.0 : -0.05 * (j + 1)));
        } else {
            add(j, j == 8 ? 5.0 : -6.0);
            if (j == 8) add(9, 0.3);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

} // namespace

// The overshoot retry: the front that would take the count past the budget
// is assembled again and static-pivoted. Its first attempt left the front's
// rows in the kernel's pivot order; the retry must label the reassembled
// rows correctly (an exact factor: no pivot is raised, so the solve is
// qualified without refinement).
TEST(DelayedPivots, BudgetOvershootRetryKeepsRowLabels) {
    const CscLower A = overshoot_matrix();
    std::vector<Int> perm(static_cast<std::size_t>(A.n));
    std::iota(perm.begin(), perm.end(), Int{0});
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.ordering = OrderingMethod::UserSupplied;
    ctrl.user_perm = perm.data();
    ctrl.scaling = ScalingMethod::None;
    ctrl.nemin = 1;
    ctrl.pivot_u = 0.1;
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    ASSERT_GE(ak->supernodes.size(), 3u);
    NumericWorkspace ws;
    FactorKeep fk;
    std::vector<double> b(static_cast<std::size_t>(A.n));
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = 1.0 + 0.3 * static_cast<double>(i);

    // Unlimited: A delays its two columns to C.
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, ws), FactorStatus::Success);
    ASSERT_EQ(info.delayed_pivots, 2);
    const int pos_ref = info.num_positive, neg_ref = info.num_negative;

    ctrl.delay_budget = 1;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, ws), FactorStatus::Success);
    EXPECT_EQ(info.delay_budget_retries, 1);
    EXPECT_LE(info.delayed_pivots, 1);
    EXPECT_EQ(info.static_pivots, 0);  // |d| = 0.01 is above the static tolerance
    EXPECT_TRUE(info.inertia_exact);
    EXPECT_EQ(info.num_positive, pos_ref);
    EXPECT_EQ(info.num_negative, neg_ref);
    std::vector<double> x = b;
    ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), static_cast<int>(A.n), 1), 0);
    const auto val = smf::bench::validate(A, b, x, 1);
    EXPECT_TRUE(smf::bench::is_qualified_validation(val))
        << "eta_inf=" << val.eta_inf << " omega=" << val.omega;
}

namespace {

// Leaf B = [0, 4) under C = [4, 6), and C and the leaf E = [6, 8) under the
// root D = [8, 10); identity order, each block structurally dense. B is well
// conditioned and couples weakly (0.01) to C. C's columns have d = 0.01 and
// couple to each other only through B's update and to D with 1.0: at
// u = 0.1 neither a 1x1 nor the 2x2 passes, two delays against a budget of
// 1, so C is assembled again (a retry) while B's contribution block, B being
// the front just before its parent C, is held in a small-front buffer.
CscLower held_retry_matrix() {
    const Int n = 10;
    std::vector<std::vector<std::pair<Int, double>>> cols(static_cast<std::size_t>(n));
    const auto add = [&](Int i, Int j, double v) { cols[static_cast<std::size_t>(j)].push_back({i, v}); };
    for (Int j = 0; j < 4; ++j) {
        add(j, j, 4.0);
        for (Int i = j + 1; i < 4; ++i) add(i, j, 0.1);
        add(4, j, 0.01);
        add(5, j, -0.01);
    }
    add(4, 4, 0.01);
    add(5, 4, 0.0);
    add(5, 5, 0.01);
    for (Int j = 4; j < 6; ++j) {
        add(8, j, 1.0);
        add(9, j, j == 4 ? 1.0 : -1.0);
    }
    add(6, 6, 4.0);
    add(7, 6, 0.1);
    add(7, 7, 4.0);
    for (Int j = 6; j < 8; ++j) {
        add(8, j, 0.2);
        add(9, j, 0.2);
    }
    add(8, 8, 4.0);
    add(9, 8, 0.1);
    add(9, 9, 4.0);
    CscLower A;
    A.n = n;
    A.col_ptr.assign(1, 0);
    for (auto &c : cols) {
        std::sort(c.begin(), c.end());
        for (auto [i, v] : c) {
            A.row_idx.push_back(i);
            A.values.push_back(v);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

} // namespace

// Control::small_front_kernels: fronts of <= 32 rows assembled and factored
// in the small-front buffers (microkernels; a block handed to the parent in
// the buffer when it is next) give the generic path's factor bit for bit:
// delays, static pivots and delay-budget retries included (a retried parent
// assembles again from a child block held in a buffer), at 1 thread and in
// deterministic mode at 2 threads.
TEST(DelayedPivots, SmallFrontPathMatchesGeneric) {
    struct Config {
        int g, m;
        int budget;
        int threads;
        double fallback;
    };
    const Config configs[] = {
        {12, 40, -1, 1, 0.0}, {30, 300, -1, 1, 0.0}, {30, 300, 10, 1, 0.0},
        {30, 300, 0, 1, 0.0}, {30, 300, -1, 1, 1e-8}, {30, 300, 10, 2, 0.0},
    };
    int retries = 0;
    for (const Config &c : configs) {
        const CscLower A = delayed_kkt(c.g, c.m, 4.0);
        const int n = A.n;
        Control on = budget_control();
        on.delay_budget = c.budget;
        on.num_threads = c.threads;
        on.auto_threads = false;  // small test trees
        on.deterministic = c.threads > 1;
        on.fallback_static_pivot_tol = c.fallback;
        Control off = on;
        off.small_front_kernels = false;
        ASSERT_TRUE(on.small_front_kernels);
        Solver solver;
        Info info;
        auto ak = solver.analyse(A, on, info);
        ASSERT_NE(ak.get(), nullptr);
        std::vector<double> b(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) b[static_cast<std::size_t>(i)] = std::cos(0.03 * i) + 0.5;

        NumericWorkspace ws_on, ws_off;
        FactorKeep fk_on, fk_off;
        Info i_on, i_off;
        // Twice each: the second factorization reuses the warmed workspace.
        for (int rep = 0; rep < 2; ++rep) {
            const FactorStatus s_off = solver.factor(*ak, A, off, i_off, fk_off, ws_off);
            const FactorStatus s_on = solver.factor(*ak, A, on, i_on, fk_on, ws_on);
            ASSERT_EQ(s_off, FactorStatus::Success);
            ASSERT_EQ(s_on, FactorStatus::Success);
        }
        SCOPED_TRACE("g=" + std::to_string(c.g) + " budget=" + std::to_string(c.budget) +
                     " threads=" + std::to_string(c.threads));
        EXPECT_EQ(i_on.delayed_pivots, i_off.delayed_pivots);
        EXPECT_EQ(i_on.static_pivots, i_off.static_pivots);
        EXPECT_EQ(i_on.delay_budget_retries, i_off.delay_budget_retries);
        EXPECT_EQ(i_on.num_positive, i_off.num_positive);
        EXPECT_EQ(i_on.num_negative, i_off.num_negative);
        EXPECT_EQ(i_on.num_zero, i_off.num_zero);
        retries += i_on.delay_budget_retries;
        ASSERT_EQ(fk_on.factor_values.size(), fk_off.factor_values.size());
        EXPECT_EQ(std::memcmp(fk_on.factor_values.data(), fk_off.factor_values.data(),
                              fk_on.factor_values.size() * sizeof(double)),
                  0);
        std::vector<double> x_on = b, x_off = b;
        ASSERT_EQ(solver.solve(fk_on, on, i_on, x_on.data(), n, 1), 0);
        ASSERT_EQ(solver.solve(fk_off, off, i_off, x_off.data(), n, 1), 0);
        EXPECT_EQ(std::memcmp(x_on.data(), x_off.data(), x_on.size() * sizeof(double)), 0);
        std::printf("[SmallFront] g=%d budget=%d threads=%d: delays=%d static=%d retries=%d\n",
                    c.g, c.budget, c.threads, i_on.delayed_pivots, i_on.static_pivots,
                    i_on.delay_budget_retries);
    }

    // A retried parent whose last child's block is held in a buffer.
    {
        const CscLower A = held_retry_matrix();
        std::vector<Int> perm(static_cast<std::size_t>(A.n));
        std::iota(perm.begin(), perm.end(), Int{0});
        Control on;
        on.matrix_type = MatrixType::RealSymmetricIndefinite;
        on.ordering = OrderingMethod::UserSupplied;
        on.user_perm = perm.data();
        on.scaling = ScalingMethod::None;
        on.nemin = 1;
        on.pivot_u = 0.1;
        on.delay_budget = 1;
        Control off = on;
        off.small_front_kernels = false;
        Solver solver;
        Info info;
        auto ak = solver.analyse(A, on, info);
        ASSERT_NE(ak.get(), nullptr);
        std::printf("[SmallFront] held-retry tree: %zu supernodes\n", ak->supernodes.size());
        NumericWorkspace ws_on, ws_off;
        FactorKeep fk_on, fk_off;
        Info i_on, i_off;
        ASSERT_EQ(solver.factor(*ak, A, off, i_off, fk_off, ws_off), FactorStatus::Success);
        ASSERT_EQ(solver.factor(*ak, A, on, i_on, fk_on, ws_on), FactorStatus::Success);
        EXPECT_EQ(i_on.delay_budget_retries, 1);
        EXPECT_GT(i_on.small_front_handovers, 0);  // B's block, read twice by C
        EXPECT_EQ(i_off.small_front_handovers, 0);
        EXPECT_EQ(i_on.delay_budget_retries, i_off.delay_budget_retries);
        EXPECT_EQ(i_on.delayed_pivots, i_off.delayed_pivots);
        EXPECT_EQ(i_on.static_pivots, i_off.static_pivots);
        EXPECT_EQ(i_on.num_positive, i_off.num_positive);
        EXPECT_EQ(i_on.num_negative, i_off.num_negative);
        retries += i_on.delay_budget_retries;
        ASSERT_EQ(fk_on.factor_values.size(), fk_off.factor_values.size());
        EXPECT_EQ(std::memcmp(fk_on.factor_values.data(), fk_off.factor_values.data(),
                              fk_on.factor_values.size() * sizeof(double)),
                  0);
        std::vector<double> b(static_cast<std::size_t>(A.n));
        for (std::size_t i = 0; i < b.size(); ++i) b[i] = 1.0 - 0.2 * static_cast<double>(i);
        std::vector<double> x = b;
        ASSERT_EQ(solver.solve(fk_on, on, i_on, x.data(), static_cast<int>(A.n), 1), 0);
        const auto val = smf::bench::validate(A, b, x, 1);
        EXPECT_TRUE(smf::bench::is_qualified_validation(val))
            << "eta_inf=" << val.eta_inf << " omega=" << val.omega;
    }
    EXPECT_GT(retries, 0);
}


// Control::parallel_front_assembly (8T engine Part 5) with a delay budget: a
// front whose delays overshoot the budget is assembled again and refactored
// static; with parallel assembly the factor and solution are bit for bit
// those without it (deterministic mode, 8 threads).
TEST(TreeParallel, ParallelAssemblyWithDelayBudget) {
    const CscLower A = delayed_kkt3d(22, 1000, 8.0);
    struct Run {
        std::vector<double> factor, x;
        int negative = 0, retries = 0, asm_fronts = 0, statics = 0;
    };
    const auto run = [&](bool on) {
        Control c = budget_control();
        c.delay_budget = 25;
        c.deterministic = true;
        c.num_threads = 8;
        c.auto_threads = false;
        c.parallel_front_assembly = on;
        c.parallel_assembly_min_front = 64;
        Solver s;
        Info info;
        auto ak = s.analyse(A, c, info);
        Run r;
        if (!ak) return r;
        FactorKeep fk;
        NumericWorkspace ws;
        if (s.factor(*ak, A, c, info, fk, ws) != FactorStatus::Success) return r;
        for (const SolveStep &st : fk.solve_steps) {
            const double *p = fk.factor_values.data() + st.factor_offset;
            r.factor.insert(r.factor.end(), p, p + static_cast<std::ptrdiff_t>(st.p) * st.f);
        }
        r.negative = info.num_negative;
        r.retries = info.delay_budget_retries;
        r.statics = info.static_pivots;
        r.asm_fronts = info.parallel_assembly_fronts;
        r.x.resize(static_cast<std::size_t>(A.n));
        for (std::size_t i = 0; i < r.x.size(); ++i) r.x[i] = std::sin(0.01 * static_cast<double>(i)) + 1.0;
        EXPECT_EQ(s.solve(fk, c, info, r.x.data(), static_cast<int>(A.n), 1), 0);
        return r;
    };
    const Run off = run(false);
    const Run on = run(true);
    ASSERT_FALSE(off.factor.empty());
    ASSERT_FALSE(on.factor.empty());
    EXPECT_GT(on.asm_fronts, 0) << "premise: parallel assembly ran";
    EXPECT_GT(on.retries + on.statics, 0) << "premise: the budget acted";
    EXPECT_EQ(on.retries, off.retries);
    EXPECT_EQ(on.negative, off.negative);
    ASSERT_EQ(on.factor.size(), off.factor.size());
    EXPECT_EQ(std::memcmp(on.factor.data(), off.factor.data(), on.factor.size() * sizeof(double)), 0);
    ASSERT_EQ(on.x.size(), off.x.size());
    EXPECT_EQ(std::memcmp(on.x.data(), off.x.data(), on.x.size() * sizeof(double)), 0);
}

namespace {

// KKT matrix of a PDE-constrained control problem on a k x k grid (states,
// controls, constraints: H = diag(1, 2^-10), constraint rows [L, -I] with L the
// 5-point Laplacian), plus a copy of the first `copies` constraint rows. `bump`
// is added to each copy's diagonal entry of L: 0 leaves the matrix singular by
// exactly `copies`, any other value makes the copies independent.
CscLower kkt_with_repeated_rows(int k, int copies, double bump) {
    const int m = k * k;
    const int n = 3 * m + copies;
    std::vector<std::vector<std::pair<int, double>>> col(static_cast<std::size_t>(n));
    const auto put = [&](int r, int c, double v) { col[static_cast<std::size_t>(c)].push_back({r, v}); };
    for (int i = 0; i < m; ++i) {
        put(i, i, 1.0);
        put(m + i, m + i, 1.0 / 1024.0);
        for (int t = 0; t < (i < copies ? 2 : 1); ++t) {
            const int row = t == 0 ? 2 * m + i : 3 * m + i;
            const int x = i % k, y = i / k;
            put(row, i, 4.0 + (t == 0 ? 0.0 : bump));
            if (x > 0) put(row, i - 1, -1.0);
            if (x + 1 < k) put(row, i + 1, -1.0);
            if (y > 0) put(row, i - k, -1.0);
            if (y + 1 < k) put(row, i + k, -1.0);
            put(row, m + i, -1.0);
            put(row, row, 0.0);
        }
    }
    CscLower A;
    A.n = n;
    A.col_ptr.push_back(0);
    for (auto &c : col) {
        std::sort(c.begin(), c.end());
        for (const auto &[r, v] : c) {
            A.row_idx.push_back(r);
            A.values.push_back(v);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// The same KKT matrix with `copies` more constraints that are mixtures of two
// others, 0.7 row i + 0.3 row i + 1: linearly dependent, but their pivots
// cancel to rounding errors, not to exact zeros. All values times `factor`.
CscLower kkt_with_mixed_rows(int k, int copies, double factor) {
    const int m = k * k;
    const int n = 3 * m + copies;
    std::vector<std::map<int, double>> col(static_cast<std::size_t>(n));
    const auto add = [&](int row, int i, double w) {
        const int x = i % k, y = i / k;
        const auto put = [&](int c, double v) { col[static_cast<std::size_t>(c)][row] += w * v; };
        put(i, 4.0 + 0.1 * std::sin(1.0 + i));
        if (x > 0) put(i - 1, -1.0);
        if (x + 1 < k) put(i + 1, -1.0);
        if (y > 0) put(i - k, -1.0);
        if (y + 1 < k) put(i + k, -1.0);
        put(m + i, -1.0);
    };
    for (int i = 0; i < m; ++i) {
        col[static_cast<std::size_t>(i)][i] = 1.0 + 0.3 * std::cos(1.0 + i);
        col[static_cast<std::size_t>(m + i)][m + i] = 1e-3;
        add(2 * m + i, i, 1.0);
    }
    for (int i = 0; i < copies; ++i) {
        add(3 * m + i, i, 0.7);
        add(3 * m + i, i + 1, 0.3);
    }
    for (int j = 2 * m; j < n; ++j) col[static_cast<std::size_t>(j)][j] = 0.0;
    CscLower A;
    A.n = n;
    A.col_ptr.push_back(0);
    for (const auto &c : col) {
        for (const auto &[r, v] : c) {
            A.row_idx.push_back(r);
            A.values.push_back(factor * v);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

std::vector<double> row_sums(const CscLower &A) {  // A * ones
    std::vector<double> b(static_cast<std::size_t>(A.n), 0.0);
    for (Int j = 0; j < A.n; ++j)
        for (Int p = A.col_ptr[static_cast<std::size_t>(j)]; p < A.col_ptr[static_cast<std::size_t>(j) + 1]; ++p) {
            const Int i = A.row_idx[static_cast<std::size_t>(p)];
            b[static_cast<std::size_t>(i)] += A.values[static_cast<std::size_t>(p)];
            if (i != j) b[static_cast<std::size_t>(j)] += A.values[static_cast<std::size_t>(p)];
        }
    return b;
}

} // namespace

// Repeated constraint rows leave columns that are zero as soon as they are
// fully summed. They are zero pivots of that front: delaying each of them to
// the root made the factor of such a matrix 50 to 100 times larger.
TEST(DelayedPivots, ZeroColumnsAreNotDelayed) {
    const int k = 40, m = k * k;
    for (const int copies : {1, m / 10, m}) {
        const CscLower A = kkt_with_repeated_rows(k, copies, 0.0);
        const std::vector<double> b = row_sums(A);
        for (const double u : {0.01, 1e-8})
            for (const int threads : {1, 8})
                for (const bool small : {true, false}) {
                    SCOPED_TRACE("copies=" + std::to_string(copies) + " u=" + std::to_string(u) +
                                 " threads=" + std::to_string(threads) + " small_front_kernels=" + std::to_string(small));
                    Control ctrl;
                    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
                    ctrl.pivot_u = u;
                    ctrl.num_threads = threads;
                    ctrl.auto_threads = false;  // small test tree
                    ctrl.small_front_kernels = small;
                    ctrl.continue_on_singular = true;
                    Solver solver;
                    Info info;
                    auto ak = solver.analyse(A, ctrl, info);
                    ASSERT_NE(ak.get(), nullptr);
                    FactorKeep fk;
                    EXPECT_EQ(solver.factor(*ak, ctrl, info, fk), FactorStatus::Singular);
                    EXPECT_EQ(info.num_zero, copies);
                    EXPECT_EQ(info.num_positive, 2 * m);
                    EXPECT_EQ(info.num_negative, m);
                    EXPECT_LT(info.delayed_pivots, m / 4 + copies);
                    std::vector<double> x = b;
                    ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), A.n, 1), 0);
                    const auto val = smf::bench::validate(A, b, x, 1);
                    EXPECT_TRUE(smf::bench::is_qualified_validation(val))
                        << "eta_inf=" << val.eta_inf << " omega=" << val.omega;
                }
    }
}

// Refactoring into the same factor while zero pivots come and go: nothing of
// the previous factorization (a 2x2 pivot beside what is now a zero pivot, a
// front's old width) may survive. Checked against a factor built from scratch.
TEST(DelayedPivots, ZeroPivotsComeAndGoAcrossRefactors) {
    const int k = 40, m = k * k, copies = m / 2;
    const CscLower repeated = kkt_with_repeated_rows(k, copies, 0.0);
    const CscLower distinct = kkt_with_repeated_rows(k, copies, 1e-3);
    ASSERT_EQ(repeated.row_idx, distinct.row_idx);
    for (const double u : {0.01, 1e-8})
        for (const int threads : {1, 8})
            for (const int nrhs : {1, 64}) {
                Control ctrl;
                ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
                ctrl.pivot_u = u;
                ctrl.num_threads = threads;
                ctrl.auto_threads = false;
                ctrl.continue_on_singular = true;
                Solver solver;
                Info ai;
                auto ak = solver.analyse(repeated, ctrl, ai);
                ASSERT_NE(ak.get(), nullptr);
                FactorKeep reused;
                NumericWorkspace ws;
                int step = 0;
                for (const CscLower *A : {&repeated, &distinct, &repeated, &repeated, &distinct}) {
                    SCOPED_TRACE("u=" + std::to_string(u) + " threads=" + std::to_string(threads) +
                                 " nrhs=" + std::to_string(nrhs) + " step=" + std::to_string(step++));
                    const bool singular = A == &repeated;
                    FactorKeep fresh;
                    NumericWorkspace fresh_ws;
                    Info fi, ri;
                    const FactorStatus want = singular ? FactorStatus::Singular : FactorStatus::Success;
                    EXPECT_EQ(solver.factor(*ak, *A, ctrl, fi, fresh, fresh_ws), want);
                    EXPECT_EQ(solver.factor(*ak, *A, ctrl, ri, reused, ws), want);
                    EXPECT_EQ(ri.num_zero, singular ? copies : 0);
                    EXPECT_EQ(ri.num_zero, fi.num_zero);
                    EXPECT_EQ(ri.num_positive, fi.num_positive);
                    EXPECT_EQ(ri.num_negative, fi.num_negative);
                    EXPECT_EQ(ri.delayed_pivots, fi.delayed_pivots);
                    const std::vector<double> b1 = row_sums(*A);
                    std::vector<double> b;
                    for (int r = 0; r < nrhs; ++r)
                        for (const double v : b1) b.push_back(v * (1.0 + r));
                    for (FactorKeep *fk : {&fresh, &reused}) {
                        std::vector<double> x = b;
                        ASSERT_EQ(solver.solve(*fk, ctrl, ri, x.data(), A->n, nrhs), 0);
                        SolveWorkspace sws;
                        if (!singular) refine(*A, *fk, ctrl, b, x, nrhs, sws);
                        const auto val = smf::bench::validate(*A, b, x, nrhs);
                        EXPECT_TRUE(smf::bench::is_qualified_validation(val))
                            << (fk == &reused ? "reused" : "fresh") << " eta_inf=" << val.eta_inf
                            << " omega=" << val.omega;
                    }
                }
            }
}

// A small but nonzero column is still a real pivot: only delaying it is right.
TEST(DelayedPivots, NearlyRepeatedRowsKeepTheirPivots) {
    const int k = 40, m = k * k, copies = m / 10;
    const CscLower A = kkt_with_repeated_rows(k, copies, 1e-5);
    const std::vector<double> b = row_sums(A);
    for (const int threads : {1, 8}) {
        SCOPED_TRACE(threads);
        Control ctrl;
        ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
        ctrl.num_threads = threads;
        ctrl.auto_threads = false;
        Solver solver;
        Info info;
        auto ak = solver.analyse(A, ctrl, info);
        ASSERT_NE(ak.get(), nullptr);
        FactorKeep fk;
        ASSERT_EQ(solver.factor(*ak, ctrl, info, fk), FactorStatus::Success);
        EXPECT_EQ(info.num_zero, 0);
        EXPECT_EQ(info.num_negative, m + copies);
        std::vector<double> x = b;
        ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), A.n, 1), 0);
        SolveWorkspace sws;
        refine(A, fk, ctrl, b, x, 1, sws);
        const auto val = smf::bench::validate(A, b, x, 1);
        EXPECT_TRUE(smf::bench::is_qualified_validation(val)) << "eta_inf=" << val.eta_inf << " omega=" << val.omega;
    }
}

// Constraints that are mixtures of others leave pivots of rounding errors.
// They are zero pivots, at any size of the values and with any scaling. One at
// the edge of the tolerance may stay a pivot: up to 1% of them (at least one).
TEST(DelayedPivots, RoundoffPivotsAreZeroPivots) {
    const int k = 40, m = k * k;
    for (const int copies : {m / 100, m / 10, m / 2})
        for (const double factor : {1.0, 1e-10, 1e10}) {
            const CscLower A = kkt_with_mixed_rows(k, copies, factor);
            const std::vector<double> b = row_sums(A);
            for (const ScalingMethod scaling : {ScalingMethod::Auto, ScalingMethod::None, ScalingMethod::Matching})
                for (const int threads : {1, 8}) {
                    SCOPED_TRACE("copies=" + std::to_string(copies) + " log10(factor)=" +
                                 std::to_string(std::log10(factor)) + " scaling=" +
                                 std::to_string(static_cast<int>(scaling)) + " threads=" + std::to_string(threads));
                    Control ctrl;
                    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
                    ctrl.scaling = scaling;
                    ctrl.num_threads = threads;
                    ctrl.auto_threads = false;
                    ctrl.continue_on_singular = true;
                    Solver solver;
                    Info info;
                    auto ak = solver.analyse(A, ctrl, info);
                    ASSERT_NE(ak.get(), nullptr);
                    FactorKeep fk;
                    EXPECT_EQ(solver.factor(*ak, ctrl, info, fk), FactorStatus::Singular);
                    EXPECT_LE(info.num_zero, copies);
                    EXPECT_GE(info.num_zero, copies - std::max(1, copies / 100));
                    EXPECT_GE(info.num_positive, 2 * m);
                    EXPECT_GE(info.num_negative, m);
                    EXPECT_EQ(info.num_positive + info.num_negative + info.num_zero, A.n);
                    std::vector<double> x = b;
                    ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), A.n, 1), 0);
                    const auto val = smf::bench::validate(A, b, x, 1);
                    EXPECT_TRUE(smf::bench::is_qualified_validation(val))
                        << "eta_inf=" << val.eta_inf << " omega=" << val.omega;
                }
        }
}

// exact_zero_pivots off: the second factorization only where the first factor
// does not solve, so every system is still solved, with fewer factorizations.
TEST(DelayedPivots, RoundoffPivotsWithoutExactCount) {
    const int k = 40, m = k * k;
    int kept = 0;
    for (const double u : {0.01, 1e-8})
        for (const int copies : {m / 10, m / 2})
            for (const ScalingMethod scaling : {ScalingMethod::None, ScalingMethod::Matching}) {
                SCOPED_TRACE("u=" + std::to_string(u) + " copies=" + std::to_string(copies) +
                             " scaling=" + std::to_string(static_cast<int>(scaling)));
                const CscLower A = kkt_with_mixed_rows(k, copies, 1.0);
                const std::vector<double> b = row_sums(A);
                Control ctrl;
                ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
                ctrl.pivot_u = u;
                ctrl.scaling = scaling;
                ctrl.continue_on_singular = true;
                int refactors[2] = {0, 0}, zeros[2] = {0, 0};
                for (const bool exact : {false, true}) {
                    ctrl.exact_zero_pivots = exact;
                    Solver solver;
                    Info info;
                    auto ak = solver.analyse(A, ctrl, info);
                    ASSERT_NE(ak.get(), nullptr);
                    FactorKeep fk;
                    solver.factor(*ak, ctrl, info, fk);
                    refactors[exact] = info.roundoff_refactors;
                    zeros[exact] = info.num_zero;
                    std::vector<double> x = b;
                    ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), A.n, 1), 0);
                    const auto val = smf::bench::validate(A, b, x, 1);
                    EXPECT_TRUE(smf::bench::is_qualified_validation(val))
                        << "exact=" << exact << " eta_inf=" << val.eta_inf << " omega=" << val.omega;
                }
                EXPECT_LE(refactors[0], refactors[1]);
                EXPECT_LE(zeros[0], copies);
                kept += refactors[1] - refactors[0];
            }
    EXPECT_GT(kept, 0);
}

// With continue_on_singular off, such a matrix is either solved accurately or
// reported singular: no wrong solution, and no error where the factor works.
TEST(DelayedPivots, RoundoffPivotsWithoutContinueOnSingular) {
    const int k = 40, m = k * k;
    for (const int copies : {1, m / 100, m / 10, m / 2}) {
        SCOPED_TRACE("copies=" + std::to_string(copies));
        const CscLower A = kkt_with_mixed_rows(k, copies, 1.0);
        const std::vector<double> b = row_sums(A);
        Control ctrl;
        ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
        const auto solves = [&](double tol, FactorStatus &st) {
            ctrl.zero_pivot_tol = tol;
            Solver solver;
            Info info;
            auto ak = solver.analyse(A, ctrl, info);
            FactorKeep fk;
            st = solver.factor(*ak, ctrl, info, fk);
            if (st != FactorStatus::Success) return false;
            std::vector<double> x = b;
            return solver.solve(fk, ctrl, info, x.data(), A.n, 1) == 0 &&
                   smf::bench::is_qualified_validation(smf::bench::validate(A, b, x, 1));
        };
        FactorStatus off, on;
        const bool works = solves(0.0, off);
        const bool solved = solves(Control{}.zero_pivot_tol, on);
        EXPECT_TRUE(solved || on == FactorStatus::Singular);
        if (works) EXPECT_TRUE(solved);
    }
}

// A rounding error inside a 2x2 pivot that stays regular without it is not
// worth a second factorization: it would end with the same pivots, not with a
// zero (kkt_nsct at u = 1e-8 took twice the factor time for that). Column 0
// leaves 2^-10 of 2^40 in a_11, below the tolerance, and the 2x2 pivot of
// columns 1 and 2 has a determinant of 1e-16 relative to its largest entry;
// but eliminating that entry leaves 3e-3, far above the zero threshold.
// Only the weak pivot in column 0 (growth 2^20) leads there, so the search for
// a better one is off: with it, as at u = 1e-6 and above, column 1 comes first and
// the 3e-15 left in column 0 counts as zero.
TEST(DelayedPivots, RoundoffInsideRegularPivotIsNotFactoredAgain) {
    CscLower A;
    A.n = 3;
    A.col_ptr = {0, 2, 4, 5};
    A.row_idx = {0, 1, 1, 2, 2};
    A.values = {1.0, std::ldexp(1.0, 20), std::ldexp(1.0, 40) + std::ldexp(1.0, -10), std::ldexp(1.0, 17),
                -std::ldexp(1.0, 43)};
    const Int order[] = {0, 1, 2};
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.ordering = OrderingMethod::UserSupplied;
    ctrl.user_perm = order;
    ctrl.scaling = ScalingMethod::None;
    ctrl.pivot_u = 1e-8;
    ctrl.pivot_search_growth = 0.0;
    ctrl.continue_on_singular = true;
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    FactorKeep fk;
    EXPECT_EQ(solver.factor(*ak, ctrl, info, fk), FactorStatus::Success);
    EXPECT_EQ(info.roundoff_refactors, 0);
    EXPECT_EQ(info.num_zero, 0);
    ASSERT_EQ(fk.diag().size(), 2u);
    EXPECT_EQ(fk.diag()[1].tag, 2);
    EXPECT_EQ(fk.diag()[1].d00, std::ldexp(1.0, -10));
}

// The tolerance follows the smallest column, not the largest value: a column
// of small values beside huge ones is not zero.
TEST(DelayedPivots, SmallColumnsBesideHugeOnesAreNotZero) {
    CscLower A;
    A.n = 4;  // diag(1e12, [1e-4 2e-4; 2e-4 1e-4], 3e-4)
    A.col_ptr = {0, 1, 3, 4, 5};
    A.row_idx = {0, 1, 2, 2, 3};
    A.values = {1e12, 1e-4, 2e-4, 1e-4, 3e-4};
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.scaling = ScalingMethod::None;
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    FactorKeep fk;
    EXPECT_EQ(solver.factor(*ak, ctrl, info, fk), FactorStatus::Success);
    EXPECT_EQ(info.num_zero, 0);
    EXPECT_EQ(info.num_positive, 3);
    EXPECT_EQ(info.num_negative, 1);
}
