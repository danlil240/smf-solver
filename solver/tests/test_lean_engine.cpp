/// @file test_lean_engine.cpp
/// Randomized end-to-end checks of the serial multifrontal engine
/// (multifrontal_factor_serial) and the relaxed-amalgamation analysis.
///
///   - LeanEngine.KktInertiaAndResidual : saddle-point matrices with a zero
///     (2,2) block — the delayed-pivot / 2x2-pivot path. Inertia must be
///     exactly (n_primal, n_dual, 0) and the backward error tiny.
///   - LeanEngine.RandomIndefinite      : random-sign diagonals, threshold
///     pivoting across several pivot_u / nemin settings.
///   - LeanEngine.RandomSpd              : diagonally dominant SPD through the
///     posdef (Cholesky-layout) path.
///   - LeanEngine.RefactorReusesWorkspace : value-only refactorizations on a
///     warmed NumericWorkspace stay accurate and allocate nothing new.

#include "smf/ldlt_kernel.hpp"
#include "smf/solver.hpp"
#include "smf/workspace.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

using namespace smf;

namespace {

/// Lower-CSC from (row, col) -> value with row >= col.
CscLower to_lower_csc(int n, const std::map<std::pair<int, int>, double> &entries) {
    CscLower A;
    A.n = n;
    A.col_ptr.assign(static_cast<std::size_t>(n) + 1, 0);
    for (const auto &e : entries) ++A.col_ptr[static_cast<std::size_t>(e.first.second) + 1];
    for (int j = 0; j < n; ++j) A.col_ptr[static_cast<std::size_t>(j) + 1] += A.col_ptr[static_cast<std::size_t>(j)];
    A.row_idx.resize(entries.size());
    A.values.resize(entries.size());
    std::vector<Int> head(A.col_ptr.begin(), A.col_ptr.end() - 1);
    // std::map orders by (row, col); emit column-major with sorted rows.
    std::vector<std::pair<std::pair<int, int>, double>> v(entries.begin(), entries.end());
    std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) {
        return a.first.second != b.first.second ? a.first.second < b.first.second
                                                : a.first.first < b.first.first;
    });
    for (const auto &e : v) {
        const Int slot = head[static_cast<std::size_t>(e.first.second)]++;
        A.row_idx[static_cast<std::size_t>(slot)] = e.first.first;
        A.values[static_cast<std::size_t>(slot)] = e.second;
    }
    return A;
}

/// y = A x for a symmetric matrix stored as lower CSC.
std::vector<double> sym_matvec(const CscLower &A, const std::vector<double> &x) {
    std::vector<double> y(static_cast<std::size_t>(A.n), 0.0);
    for (Int j = 0; j < A.n; ++j) {
        for (Int k = A.col_ptr[static_cast<std::size_t>(j)]; k < A.col_ptr[static_cast<std::size_t>(j) + 1]; ++k) {
            const Int i = A.row_idx[static_cast<std::size_t>(k)];
            const double a = A.values[static_cast<std::size_t>(k)];
            y[static_cast<std::size_t>(i)] += a * x[static_cast<std::size_t>(j)];
            if (i != j) y[static_cast<std::size_t>(j)] += a * x[static_cast<std::size_t>(i)];
        }
    }
    return y;
}

/// Normwise backward error ||b - A x||_inf / (||A||_inf ||x||_inf + ||b||_inf).
double backward_error(const CscLower &A, const std::vector<double> &x, const std::vector<double> &b) {
    const auto Ax = sym_matvec(A, x);
    std::vector<double> rowsum(static_cast<std::size_t>(A.n), 0.0);
    for (Int j = 0; j < A.n; ++j) {
        for (Int k = A.col_ptr[static_cast<std::size_t>(j)]; k < A.col_ptr[static_cast<std::size_t>(j) + 1]; ++k) {
            const Int i = A.row_idx[static_cast<std::size_t>(k)];
            const double a = std::abs(A.values[static_cast<std::size_t>(k)]);
            rowsum[static_cast<std::size_t>(i)] += a;
            if (i != j) rowsum[static_cast<std::size_t>(j)] += a;
        }
    }
    double r = 0.0, an = 0.0, xn = 0.0, bn = 0.0;
    for (Int i = 0; i < A.n; ++i) {
        const auto si = static_cast<std::size_t>(i);
        r = std::max(r, std::abs(b[si] - Ax[si]));
        an = std::max(an, rowsum[si]);
        xn = std::max(xn, std::abs(x[si]));
        bn = std::max(bn, std::abs(b[si]));
    }
    return r / (an * xn + bn);
}

/// [H A^T; A 0] with H diagonally dominant SPD (n1 x n1) and A (m x n1)
/// having a dense "identity-like" part so it has full row rank.
CscLower make_kkt(int n1, int m, double density, std::mt19937 &rng) {
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::uniform_real_distribution<double> p01(0.0, 1.0);
    std::map<std::pair<int, int>, double> e;
    std::vector<double> rowabs(static_cast<std::size_t>(n1), 0.0);
    for (int j = 0; j < n1; ++j)
        for (int i = j + 1; i < n1; ++i)
            if (p01(rng) < density) {
                const double v = u(rng);
                e[{i, j}] = v;
                rowabs[static_cast<std::size_t>(i)] += std::abs(v);
                rowabs[static_cast<std::size_t>(j)] += std::abs(v);
            }
    for (int j = 0; j < n1; ++j) e[{j, j}] = 1.0 + rowabs[static_cast<std::size_t>(j)] + p01(rng);
    for (int r = 0; r < m; ++r) {
        const int row = n1 + r;
        e[{row, r % n1}] = 2.0 + p01(rng); // full row rank anchor
        for (int j = 0; j < n1; ++j)
            if (j != r % n1 && p01(rng) < density) e[{row, j}] = u(rng);
        // Explicit zero diagonal: the pattern a KKT assembler hands over.
        e[{row, row}] = 0.0;
    }
    return to_lower_csc(n1 + m, e);
}

CscLower make_random_sym(int n, double density, bool spd, std::mt19937 &rng) {
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::uniform_real_distribution<double> p01(0.0, 1.0);
    std::map<std::pair<int, int>, double> e;
    std::vector<double> rowabs(static_cast<std::size_t>(n), 0.0);
    for (int j = 0; j < n; ++j)
        for (int i = j + 1; i < n; ++i)
            if (p01(rng) < density) {
                const double v = u(rng);
                e[{i, j}] = v;
                rowabs[static_cast<std::size_t>(i)] += std::abs(v);
                rowabs[static_cast<std::size_t>(j)] += std::abs(v);
            }
    for (int j = 0; j < n; ++j) {
        double d = spd ? 0.5 + rowabs[static_cast<std::size_t>(j)] : u(rng) * 0.5;
        if (!spd && p01(rng) < 0.2) d = 0.0; // forces delayed / 2x2 pivots
        e[{j, j}] = d;
    }
    return to_lower_csc(n, e);
}

struct RunResult {
    FactorStatus status;
    Info info;
    double berr = 0.0;
};

RunResult factor_and_solve(const CscLower &A, const Control &ctrl, std::mt19937 &rng) {
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    EXPECT_NE(ak, nullptr);
    FactorKeep fk;
    NumericWorkspace ws;
    RunResult rr;
    rr.status = solver.factor(*ak, A, ctrl, rr.info, fk, ws);
    if (rr.status != FactorStatus::Success) return rr;
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> b(static_cast<std::size_t>(A.n));
    for (auto &v : b) v = u(rng);
    std::vector<double> x = b;
    Info sinfo;
    EXPECT_EQ(solver.solve(fk, ctrl, sinfo, x.data(), static_cast<int>(A.n)), 0);
    rr.berr = backward_error(A, x, b);
    return rr;
}

} // namespace

TEST(LeanEngine, KktInertiaAndResidual) {
    std::mt19937 rng(12345);
    const int shapes[][2] = {{4, 2}, {10, 5}, {30, 12}, {60, 40}, {150, 60}, {300, 200}};
    for (const auto &sh : shapes) {
        for (int nemin : {1, 8, 32}) {
            const CscLower A = make_kkt(sh[0], sh[1], 0.05, rng);
            Control ctrl;
            ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
            ctrl.nemin = nemin;
            const RunResult rr = factor_and_solve(A, ctrl, rng);
            ASSERT_EQ(rr.status, FactorStatus::Success) << "n1=" << sh[0] << " m=" << sh[1] << " nemin=" << nemin;
            EXPECT_EQ(rr.info.num_positive, sh[0]);
            EXPECT_EQ(rr.info.num_negative, sh[1]);
            EXPECT_EQ(rr.info.num_zero, 0);
            EXPECT_LT(rr.berr, 1e-13) << "n1=" << sh[0] << " m=" << sh[1] << " nemin=" << nemin;
        }
    }
}

TEST(LeanEngine, RandomIndefinite) {
    std::mt19937 rng(777);
    for (int n : {3, 17, 64, 200, 450}) {
        for (double pu : {0.01, 0.1, 0.5}) {
            for (int nemin : {1, 8}) {
                const CscLower A = make_random_sym(n, 6.0 / n, false, rng);
                Control ctrl;
                ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
                ctrl.pivot_u = pu;
                ctrl.nemin = nemin;
                const RunResult rr = factor_and_solve(A, ctrl, rng);
                if (rr.status != FactorStatus::Success) continue; // genuinely singular draw
                EXPECT_EQ(rr.info.num_positive + rr.info.num_negative, n);
                EXPECT_LT(rr.berr, 1e-11) << "n=" << n << " u=" << pu << " nemin=" << nemin;
            }
        }
    }
}

TEST(LeanEngine, RandomSpd) {
    std::mt19937 rng(4242);
    for (int n : {1, 9, 50, 300, 800}) {
        for (int nemin : {1, 8, 32}) {
            const CscLower A = make_random_sym(n, std::min(1.0, 8.0 / n), true, rng);
            Control ctrl;
            ctrl.matrix_type = MatrixType::RealSymmetricPositiveDefinite;
            ctrl.nemin = nemin;
            const RunResult rr = factor_and_solve(A, ctrl, rng);
            ASSERT_EQ(rr.status, FactorStatus::Success) << "n=" << n;
            EXPECT_LT(rr.berr, 1e-14) << "n=" << n << " nemin=" << nemin;
        }
    }
}

TEST(LeanEngine, RefactorReusesWorkspace) {
    std::mt19937 rng(99);
    std::uniform_real_distribution<double> scale(0.8, 1.2);
    const CscLower A0 = make_kkt(120, 50, 0.04, rng);
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    Solver solver;
    Info info;
    auto ak = solver.analyse(A0, ctrl, info);
    ASSERT_NE(ak, nullptr);
    FactorKeep fk;
    NumericWorkspace ws;
    ASSERT_EQ(solver.factor(*ak, A0, ctrl, info, fk, ws), FactorStatus::Success);
    for (int it = 0; it < 5; ++it) {
        CscLower A = A0;
        for (Int j = 0; j < A.n; ++j) {
            const Int k = A.col_ptr[static_cast<std::size_t>(j)];
            if (A.row_idx[static_cast<std::size_t>(k)] == j && A.values[static_cast<std::size_t>(k)] != 0.0)
                A.values[static_cast<std::size_t>(k)] *= scale(rng);
        }
        Info finfo;
        ASSERT_EQ(solver.factor(*ak, A, ctrl, finfo, fk, ws), FactorStatus::Success);
        EXPECT_EQ(ws.front_heap_allocations_last_call, 0) << "iter " << it;
        std::vector<double> b(static_cast<std::size_t>(A.n), 1.0), x = b;
        Info sinfo;
        ASSERT_EQ(solver.solve(fk, ctrl, sinfo, x.data(), static_cast<int>(A.n)), 0);
        EXPECT_LT(backward_error(A, x, b), 1e-13) << "iter " << it;
        EXPECT_EQ(finfo.num_negative, 50);
    }
}

// The same with the APTP front kernel on every front (plus its TPP
// fallback): the planned workspace covers it, so neither the first factor
// nor a refactorization grows a buffer.
TEST(LeanEngine, AptpRefactorReusesWorkspace) {
    std::mt19937 rng(99);
    std::uniform_real_distribution<double> scale(0.8, 1.2);
    const CscLower A0 = make_kkt(120, 50, 0.04, rng);
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.front_kernel = FrontKernel::Aptp;
    Solver solver;
    Info info;
    auto ak = solver.analyse(A0, ctrl, info);
    ASSERT_NE(ak, nullptr);
    FactorKeep fk;
    NumericWorkspace ws;
    // The zero-diagonal constraint rows of this KKT delay, so the first
    // factorization grows past the symbolic plan; the refactorizations below
    // reuse what it grew.
    ASSERT_EQ(solver.factor(*ak, A0, ctrl, info, fk, ws), FactorStatus::Success);
    ASSERT_GT(info.delayed_pivots, 0);
    {
        // Quasidefinite values on the same pattern (constraint diagonals -1):
        // no delays, so a first factorization in a fresh workspace grows
        // exactly what the Tpp engine grows (the in-place front assembly
        // extends past the planned factor size on both): the symbolic plan
        // covers the APTP work buffer.
        CscLower Q = A0;
        for (Int j = 0; j < Q.n; ++j) {
            const Int k = Q.col_ptr[static_cast<std::size_t>(j)];
            if (Q.row_idx[static_cast<std::size_t>(k)] == j && Q.values[static_cast<std::size_t>(k)] == 0.0)
                Q.values[static_cast<std::size_t>(k)] = -1.0;
        }
        Control tc = ctrl;
        tc.front_kernel = FrontKernel::Tpp;
        Info qa, qt;
        FactorKeep fa, ft;
        NumericWorkspace wa, wt;
        ASSERT_EQ(solver.factor(*ak, Q, ctrl, qa, fa, wa), FactorStatus::Success);
        ASSERT_EQ(solver.factor(*ak, Q, tc, qt, ft, wt), FactorStatus::Success);
        ASSERT_EQ(qa.delayed_pivots, 0);
        ASSERT_EQ(qt.delayed_pivots, 0);
        EXPECT_EQ(wa.capacity_growths_last_call, wt.capacity_growths_last_call);
        EXPECT_EQ(wa.front_heap_allocations_last_call, wt.front_heap_allocations_last_call);
    }
    for (int it = 0; it < 5; ++it) {
        CscLower A = A0;
        for (Int j = 0; j < A.n; ++j) {
            const Int k = A.col_ptr[static_cast<std::size_t>(j)];
            if (A.row_idx[static_cast<std::size_t>(k)] == j && A.values[static_cast<std::size_t>(k)] != 0.0)
                A.values[static_cast<std::size_t>(k)] *= scale(rng);
        }
        Info finfo;
        ASSERT_EQ(solver.factor(*ak, A, ctrl, finfo, fk, ws), FactorStatus::Success);
        EXPECT_EQ(ws.front_heap_allocations_last_call, 0) << "iter " << it;
        EXPECT_EQ(ws.capacity_growths_last_call, 0) << "iter " << it;
        std::vector<double> b(static_cast<std::size_t>(A.n), 1.0), x = b;
        Info sinfo;
        ASSERT_EQ(solver.solve(fk, ctrl, sinfo, x.data(), static_cast<int>(A.n)), 0);
        EXPECT_LT(backward_error(A, x, b), 1e-13) << "iter " << it;
        EXPECT_EQ(finfo.num_negative, 50);
    }
}

namespace {

// Largest |L| entry of a lean indefinite factor: each front stores p columns
// of height f; below the diagonal is unit-L (D sits on the diagonal and a 2x2
// off-diagonal in the strictly upper slot, which this scan never reads).
double max_abs_l(const FactorKeep &fk) {
    double m = 0.0;
    for (const SolveStep &st : fk.solve_steps) {
        const double *F = fk.factor_values.data() + st.factor_offset;
        const std::size_t sf = static_cast<std::size_t>(st.f);
        for (int c = 0; c < st.p; ++c)
            for (int i = c + 1; i < st.f; ++i) m = std::max(m, std::abs(F[static_cast<std::size_t>(c) * sf + i]));
    }
    return m;
}

// Componentwise backward error max_i |b - Ax|_i / (|A||x| + |b|)_i.
double componentwise_error(const CscLower &A, const std::vector<double> &x, const std::vector<double> &b) {
    const auto Ax = sym_matvec(A, x);
    std::vector<double> ax(static_cast<std::size_t>(A.n), 0.0);
    for (Int j = 0; j < A.n; ++j) {
        for (Int k = A.col_ptr[static_cast<std::size_t>(j)]; k < A.col_ptr[static_cast<std::size_t>(j) + 1]; ++k) {
            const Int i = A.row_idx[static_cast<std::size_t>(k)];
            const double a = std::abs(A.values[static_cast<std::size_t>(k)]);
            ax[static_cast<std::size_t>(i)] += a * std::abs(x[static_cast<std::size_t>(j)]);
            if (i != j) ax[static_cast<std::size_t>(j)] += a * std::abs(x[static_cast<std::size_t>(i)]);
        }
    }
    double w = 0.0;
    for (Int i = 0; i < A.n; ++i) {
        const auto si = static_cast<std::size_t>(i);
        const double den = ax[si] + std::abs(b[si]);
        if (den > 0.0) w = std::max(w, std::abs(b[si] - Ax[si]) / den);
    }
    return w;
}

} // namespace

// IPOPT runs at u = 1e-8. When column k (a constraint, zero diagonal) fails,
// its partner r (a primal with tiny curvature) also passes a 1x1 test at that
// threshold. Taking it puts L = J / h ~ 1e8 into the factor; the stable 2x2
// (k, r) must be tried first (MA27's order). pglib case9241 failed the replay
// accuracy gate on 72 of 73 steps through this.
TEST(LeanEngine, TinyUPrefers2x2OverNearNullPartner) {
    // Kernel level: one 3x3 front, unblocked path.
    {
        const int f = 3;
        std::vector<double> F = {0.0, 1.0, 0.0,  0.0, 2e-6, 100.0,  0.0, 0.0, 1.0};
        std::vector<Int> rows = {0, 1, 2};
        std::vector<int8_t> tags(3, 0);
        LdltKernelParams prm;
        prm.u = 1e-8;
        prm.eff_small = 1e-20;
        prm.small_pivot = 1e-20;
        std::vector<double> work(ldlt_work_size(f, prm));
        const LdltKernelResult r = ldlt_factor_front(F.data(), f, f, rows.data(), prm, tags.data(), work.data());
        ASSERT_EQ(r.num_accepted, 3);
        EXPECT_EQ(tags[0], 2);
        EXPECT_EQ(tags[1], -1);
        double lmax = 0.0;
        for (int c = 0; c < f; ++c)
            for (int i = c + 1; i < f; ++i) {
                if (tags[c] == 2 && i == c + 1) continue; // 2x2 off-diagonal of D
                lmax = std::max(lmax, std::abs(F[static_cast<std::size_t>(c) * f + i]));
            }
        EXPECT_LE(lmax, 1e3);
        EXPECT_EQ(r.inertia.positive, 2);
        EXPECT_EQ(r.inertia.negative, 1);
        EXPECT_EQ(r.inertia.zero, 0);
    }

    // End to end: 500 independent (c, p, q, b) blocks ordered as given, so
    // each constraint c is eliminated ahead of its primal partner p.
    const int nb = 500;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::map<std::pair<int, int>, double> e;
    for (int t = 0; t < nb; ++t) {
        const int c = 4 * t, p = c + 1, q = c + 2, b = c + 3;
        e[{c, c}] = 0.0;
        e[{p, c}] = 1.0 + u01(rng);
        e[{p, p}] = std::pow(10.0, -7.0 + 2.0 * u01(rng));
        e[{q, p}] = std::pow(10.0, 3.0 * u01(rng));
        e[{q, q}] = 1.0 + u01(rng);
        e[{b, q}] = std::pow(10.0, 2.0 * u01(rng));
        e[{b, b}] = 1e10 * (1.0 + u01(rng));
    }
    const CscLower A = to_lower_csc(4 * nb, e);
    std::vector<Int> ident(static_cast<std::size_t>(A.n));
    std::iota(ident.begin(), ident.end(), Int{0});

    Control ctrl;
    ctrl.pivot_u = 1e-8;
    ctrl.scaling = ScalingMethod::None;
    ctrl.ordering = OrderingMethod::UserSupplied;
    ctrl.user_perm = ident.data();
    Solver solver;
    Info info;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak, nullptr);
    FactorKeep fk;
    NumericWorkspace ws;
    ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, ws), FactorStatus::Success);
    EXPECT_EQ(info.num_positive, 3 * nb);
    EXPECT_EQ(info.num_negative, nb);
    EXPECT_EQ(info.num_zero, 0);
    EXPECT_LE(max_abs_l(fk), 1e4);

    std::vector<double> b(static_cast<std::size_t>(A.n));
    for (auto &v : b) v = u01(rng) - 0.5;
    std::vector<double> x = b;
    Info sinfo;
    ASSERT_EQ(solver.solve(fk, ctrl, sinfo, x.data(), static_cast<int>(A.n)), 0);
    EXPECT_LE(componentwise_error(A, x, b), 1e-12);
}

namespace {

/// 7-point Laplacian of a g x g x g grid plus `shift` on the diagonal
/// (SPD), optionally bordered by m constraint rows [H A^T; A 0]: row r
/// anchors grid node 2r (coefficient 2 + u, full row rank) and couples its
/// x- and y-neighbours. Separators of hundreds of rows give the large
/// contribution blocks the CostModel amalgamation rule is about.
CscLower grid_kkt(int g, int m, double shift, std::mt19937 &rng) {
    std::uniform_real_distribution<double> u(-0.5, 0.5);
    const int n1 = g * g * g;
    std::map<std::pair<int, int>, double> e;
    const auto id = [g](int x, int y, int z) { return (z * g + y) * g + x; };
    for (int z = 0; z < g; ++z)
        for (int y = 0; y < g; ++y)
            for (int x = 0; x < g; ++x) {
                const int k = id(x, y, z);
                e[{k, k}] = 6.0 + shift;
                if (x + 1 < g) e[{id(x + 1, y, z), k}] = -1.0;
                if (y + 1 < g) e[{id(x, y + 1, z), k}] = -1.0;
                if (z + 1 < g) e[{id(x, y, z + 1), k}] = -1.0;
            }
    for (int r = 0; r < m; ++r) {
        const int row = n1 + r, a = 2 * r;
        e[{row, a}] = 2.0 + u(rng);
        if (a + 1 < n1) e[{row, a + 1}] = u(rng);
        if (a + g < n1) e[{row, a + g}] = u(rng);
        e[{row, row}] = 0.0;
    }
    return to_lower_csc(n1 + m, e);
}

} // namespace

// Amalgamation::CostModel merges narrow fronts into their parents where the
// contribution block traffic saved outweighs the padding flops; the factor
// stays exact: KKT inertia (n1, m, 0), backward error at roundoff, and fewer
// supernodes than the Smf rule on a grid whose separators carry large blocks.
TEST(LeanEngine, CostModelAmalgamationExact) {
    std::mt19937 rng(2026);
    const int g = 18, m = 900;
    const CscLower K = grid_kkt(g, m, 0.0, rng);
    const CscLower S = grid_kkt(g, 0, 0.1, rng);
    for (const CscLower *A : {&K, &S}) {
        const bool spd = A == &S;
        Int nsn[2] = {0, 0};
        for (const Amalgamation rule : {Amalgamation::Smf, Amalgamation::CostModel}) {
            Control ctrl;
            ctrl.matrix_type = spd ? MatrixType::RealSymmetricPositiveDefinite
                                   : MatrixType::RealSymmetricIndefinite;
            ctrl.amalgamation = rule;
            Solver solver;
            Info info;
            auto ak = solver.analyse(*A, ctrl, info);
            ASSERT_NE(ak, nullptr);
            nsn[rule == Amalgamation::CostModel] = ak->num_supernodes();
            const RunResult rr = factor_and_solve(*A, ctrl, rng);
            ASSERT_EQ(rr.status, FactorStatus::Success) << "spd=" << spd;
            if (!spd) {
                EXPECT_EQ(rr.info.num_positive, g * g * g);
                EXPECT_EQ(rr.info.num_negative, m);
                EXPECT_EQ(rr.info.num_zero, 0);
            }
            EXPECT_LT(rr.berr, 1e-13) << "spd=" << spd << " rule=" << static_cast<int>(rule);
        }
        EXPECT_LT(nsn[1], nsn[0]) << "spd=" << spd;
    }
}

// Control::max_factor_entries: where the merge rule's zeros take the factor
// over the limit, analyse() keeps the first stricter tree that fits, and the
// factor stays exact. A limit nothing fits leaves the requested tree and
// factor() returns AllocationError, as without the retries.
TEST(LeanEngine, AmalgamationReducedToFitStorageLimit) {
    std::mt19937 rng(2027);
    const int g = 18, m = 900;
    const CscLower K = grid_kkt(g, m, 0.0, rng);
    struct Tree {
        std::vector<Int> starts;
        LongInt entries = 0;
        int reduced = -1;
    };
    const auto tree = [](const CscLower &A, const Control &ctrl) {
        Solver solver;
        Info info;
        const auto ak = solver.analyse(A, ctrl, info);
        Tree t;
        if (!ak) return t;
        t.reduced = info.amalgamation_reduced;
        for (Int s = 0; s < ak->num_supernodes(); ++s) {
            const Supernode &sn = ak->supernodes[static_cast<std::size_t>(s)];
            t.starts.push_back(sn.col_start);
            t.entries += static_cast<LongInt>(sn.width()) * ak->front_size(s);
        }
        return t;
    };
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.ordering = OrderingMethod::AMD;
    const Tree cost = tree(K, ctrl);
    Control c = ctrl;
    c.amalgamation = Amalgamation::Smf;
    const Tree smf_rule = tree(K, c);
    c.nemin = 1;
    const Tree none = tree(K, c);
    ASSERT_GT(cost.entries, smf_rule.entries);
    ASSERT_GT(smf_rule.entries, none.entries);
    EXPECT_EQ(cost.reduced, 0);

    struct Case { LongInt limit; int reduced; const Tree *tree; };
    for (const Case &k : {Case{cost.entries, 0, &cost}, Case{cost.entries - 1, 1, &smf_rule},
                          Case{smf_rule.entries, 1, &smf_rule},
                          Case{smf_rule.entries - 1, 2, &none}, Case{none.entries, 2, &none}}) {
        c = ctrl;
        c.max_factor_entries = k.limit;
        const Tree t = tree(K, c);
        EXPECT_EQ(t.reduced, k.reduced) << "limit " << k.limit;
        EXPECT_EQ(t.starts, k.tree->starts) << "limit " << k.limit;
        EXPECT_EQ(t.entries, k.tree->entries) << "limit " << k.limit;
        for (const int threads : {1, 4}) {
            c.num_threads = threads;
            const RunResult rr = factor_and_solve(K, c, rng);
            ASSERT_EQ(rr.status, FactorStatus::Success) << "limit " << k.limit;
            EXPECT_EQ(rr.info.num_positive, g * g * g);
            EXPECT_EQ(rr.info.num_negative, m);
            EXPECT_LT(rr.berr, 1e-13) << "limit " << k.limit;
        }
    }

    c = ctrl;
    c.max_factor_entries = none.entries - 1;
    const Tree t = tree(K, c);
    EXPECT_EQ(t.reduced, 0);
    EXPECT_EQ(t.starts, cost.starts);
    const RunResult rr = factor_and_solve(K, c, rng);
    EXPECT_NE(rr.status, FactorStatus::Success);
    EXPECT_EQ(rr.info.status, ErrorCode::AllocationError);

    // The positive definite factorization has no such limit.
    const CscLower S = grid_kkt(g, 0, 0.1, rng);
    c.matrix_type = MatrixType::RealSymmetricPositiveDefinite;
    c.max_factor_entries = 1;
    EXPECT_EQ(tree(S, c).reduced, 0);
    EXPECT_EQ(factor_and_solve(S, c, rng).status, FactorStatus::Success);
}
