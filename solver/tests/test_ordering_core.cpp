// Nested dissection of the core that AMD's cheap columns leave
// (ordering_core.cpp), and the session that switches to it (IpmSession's
// Feature 9).
#include <gtest/gtest.h>

#include "optional_libraries.hpp"
#include "smf/determinism.hpp"
#include "smf/ipm_session.hpp"
#include "smf/ordering_core.hpp"
#include "smf/solver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

using namespace smf;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// KKT matrix [D A'; A 0] of a flow on a k x k x nz grid: a variable per edge, a
// balance per node but the first. The variables are usable pivots with two
// neighbours each; what they leave is the grid.
CscLower grid_flow_kkt(Int k, double diagonal = 1.0, Int nz = 0) {
    if (nz == 0) nz = k;
    std::vector<std::pair<Int, Int>> edges;
    const auto at = [k](Int x, Int y, Int z) { return x + k * (y + k * z); };
    for (Int z = 0; z < nz; ++z)
        for (Int y = 0; y < k; ++y)
            for (Int x = 0; x < k; ++x) {
                if (x + 1 < k) edges.emplace_back(at(x, y, z), at(x + 1, y, z));
                if (y + 1 < k) edges.emplace_back(at(x, y, z), at(x, y + 1, z));
                if (z + 1 < nz) edges.emplace_back(at(x, y, z), at(x, y, z + 1));
            }
    const Int ne = static_cast<Int>(edges.size());
    CscLower A;
    A.n = ne + k * k * nz - 1;
    A.col_ptr.assign(1, 0);
    for (Int j = 0; j < A.n; ++j) {
        A.row_idx.push_back(j);
        A.values.push_back(j < ne ? diagonal * (1.0 + 0.1 * (j % 7)) : 0.0);
        if (j < ne) {
            const auto [from, to] = edges[static_cast<std::size_t>(j)];
            if (from > 0) {
                A.row_idx.push_back(ne + from - 1);
                A.values.push_back(1.0);
            }
            A.row_idx.push_back(ne + to - 1);
            A.values.push_back(-1.0);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

Int balances(Int k) { return k * k * k - 1; }

Control session_control() {
    Control c;
    c.matrix_type = MatrixType::RealSymmetricIndefinite;
    c.ordering = OrderingMethod::AutoParallel;
    c.pivot_u = 1e-8;
    c.num_threads = 1;
    c.expected_refactors = 2;
    c.weigh_blocked_pivots = true;
    return c;
}

// As the C interface has it, but due after 2 x 2 factorizations whatever it
// costs.
IpmControl dissecting() {
    IpmControl ipm;
    ipm.dissect_core = true;
    ipm.dissect_core_share = kInf;
    ipm.dissect_core_flops = 0.8;
    return ipm;
}
constexpr int kDue = 4;

std::vector<double> factor_and_solve(IpmSession &s, const CscLower &A) {
    EXPECT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    std::vector<double> x(static_cast<std::size_t>(A.n), 1.0);
    EXPECT_EQ(s.solve(x.data(), static_cast<int>(A.n), 1), 0);
    return x;
}

double residual(const CscLower &A, const std::vector<double> &x) {
    std::vector<double> r(x.size(), 1.0);
    for (Int j = 0; j < A.n; ++j)
        for (Int q = A.col_ptr[j]; q < A.col_ptr[j + 1]; ++q) {
            const Int i = A.row_idx[q];
            r[static_cast<std::size_t>(i)] -= A.values[q] * x[static_cast<std::size_t>(j)];
            if (i != j) r[static_cast<std::size_t>(j)] -= A.values[q] * x[static_cast<std::size_t>(i)];
        }
    double m = 0.0;
    for (const double v : r) m = std::max(m, std::abs(v));
    return m;
}

std::vector<Int> amd_order(const CscLower &A) {
    Control c = session_control();
    c.ordering = OrderingMethod::AMD;
    Info info;
    Solver solver;
    const auto ak = solver.analyse(A, c, info);
    return ak ? ak->perm : std::vector<Int>();
}

}  // namespace

TEST(OrderCore, OrdersWhatTheCheapColumnsLeave) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_THREADSAFE_METIS();
    const CscLower A = grid_flow_kkt(16);
    const std::vector<Int> amd = amd_order(A);
    CoreOrdering core;
    ASSERT_TRUE(order_core(A, amd, kInf, 1, core));
    ASSERT_EQ(core.perm.size(), amd.size());
    std::vector<Int> sorted = core.perm;
    std::sort(sorted.begin(), sorted.end());
    for (Int i = 0; i < A.n; ++i) ASSERT_EQ(sorted[static_cast<std::size_t>(i)], i);
    EXPECT_LT(core.flops, 0.8 * core.flops_before);
    // The cheap columns, here nearly all variables, stay in front in AMD's order.
    const Int variables = A.n - balances(16);
    std::vector<Int> place(amd.size());
    for (std::size_t i = 0; i < amd.size(); ++i) place[static_cast<std::size_t>(amd[i])] = static_cast<Int>(i);
    for (Int i = 1; i < variables / 2; ++i)
        ASSERT_LT(place[static_cast<std::size_t>(core.perm[static_cast<std::size_t>(i) - 1])],
                  place[static_cast<std::size_t>(core.perm[static_cast<std::size_t>(i)])]);
    // The factor has the flops the ordering promises.
    const auto flops_of = [&](const std::vector<Int> &perm) {
        Control c = session_control();
        c.ordering = OrderingMethod::UserSupplied;
        c.user_perm = perm.data();
        Info info;
        Solver solver;
        FactorKeep fk;
        const auto ak = solver.analyse(A, c, info);
        EXPECT_TRUE(ak && solver.factor(*ak, c, info, fk) == FactorStatus::Success);
        EXPECT_EQ(info.num_negative, balances(16));
        return static_cast<double>(info.actual_flops);
    };
    EXPECT_LT(flops_of(core.perm), 0.85 * flops_of(amd));
}

TEST(OrderCore, TheResultDoesNotDependOnTheThreads) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_THREADSAFE_METIS();
    const CscLower A = grid_flow_kkt(14);
    const std::vector<Int> amd = amd_order(A);
    CoreOrdering one, eight;
    ASSERT_TRUE(order_core(A, amd, kInf, 1, one));
    ASSERT_TRUE(order_core(A, amd, kInf, 8, eight));
    EXPECT_EQ(one.perm, eight.perm);
    EXPECT_EQ(one.flops, eight.flops);
}

TEST(OrderCore, LeavesACoreThatIsTooLarge) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_THREADSAFE_METIS();
    const CscLower A = grid_flow_kkt(14);
    const std::vector<Int> amd = amd_order(A);
    CoreOrdering all, none;
    ASSERT_TRUE(order_core(A, amd, kInf, 1, all));
    ASSERT_GT(all.cost, 0.0);
    EXPECT_FALSE(order_core(A, amd, 0.99 * all.cost, 1, none));
    EXPECT_TRUE(none.perm.empty());
    EXPECT_EQ(none.cost, all.cost);
    EXPECT_TRUE(order_core(A, amd, 1.01 * all.cost, 1, none));
    EXPECT_EQ(none.perm, all.perm);
    // Nothing is left of a matrix whose columns are all cheap.
    CscLower T;
    T.n = 10000;
    T.col_ptr.assign(1, 0);
    for (Int j = 0; j < T.n; ++j) {
        T.row_idx.push_back(j);
        T.values.push_back(4.0);
        if (j + 1 < T.n) {
            T.row_idx.push_back(j + 1);
            T.values.push_back(-1.0);
        }
        T.col_ptr.push_back(static_cast<Int>(T.row_idx.size()));
    }
    EXPECT_FALSE(order_core(T, amd_order(T), kInf, 1, none));
}

// Bitwise the session without it until the moment, then the cheaper factor.
TEST(DissectCore, ALongSessionSwitches) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_THREADSAFE_METIS();
    const CscLower A = grid_flow_kkt(16);
    IpmSession off, s;
    ASSERT_EQ(off.analyse(A, {}, session_control(), IpmControl{}), ErrorCode::Success);
    ASSERT_EQ(s.analyse(A, {}, session_control(), dissecting()), ErrorCode::Success);
    std::vector<double> kept;
    for (int k = 0; k < kDue; ++k) {
        kept = factor_and_solve(off, A);
        ASSERT_EQ(factor_and_solve(s, A), kept) << k;
    }
    ASSERT_EQ(s.info().ordering_used, static_cast<int>(OrderingMethod::AMD));
    EXPECT_EQ(s.stats().cores_tried, 0);
    for (int k = 0; k < 4; ++k) {
        const std::vector<double> x = factor_and_solve(s, A);
        EXPECT_LE(residual(A, x), 1e-8);
        EXPECT_EQ(s.info().num_negative, balances(16));
        EXPECT_LT(s.info().actual_flops, 0.8 * off.info().actual_flops);
        EXPECT_EQ(s.info().ordering_used, static_cast<int>(OrderingMethod::METIS));
    }
    EXPECT_EQ(s.stats().cores_tried, 1);
    EXPECT_EQ(s.stats().cores_adopted, 1);
    EXPECT_EQ(s.stats().cores_reverted, 0);
    EXPECT_EQ(s.previous_analysis_keep(), nullptr);
    EXPECT_GT(s.stats().reanalyse_seconds, 0.0);
    // A new history on this analysis keeps the ordering.
    const AnalysisKeep *adopted = s.analysis_keep();
    ASSERT_TRUE(s.restart(session_control()));
    for (int k = 0; k < kDue + 2; ++k) factor_and_solve(s, A);
    EXPECT_EQ(s.analysis_keep(), adopted);
    EXPECT_EQ(s.stats().cores_tried, 0);
}

TEST(DissectCore, ARejectedOrderingChangesNothing) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_THREADSAFE_METIS();
    const CscLower A = grid_flow_kkt(14);
    IpmControl ipm = dissecting();
    ipm.dissect_core_flops = 0.01;
    IpmSession off, s;
    ASSERT_EQ(off.analyse(A, {}, session_control(), IpmControl{}), ErrorCode::Success);
    ASSERT_EQ(s.analyse(A, {}, session_control(), ipm), ErrorCode::Success);
    for (int k = 0; k < 2 * kDue; ++k) ASSERT_EQ(factor_and_solve(s, A), factor_and_solve(off, A)) << k;
    EXPECT_EQ(s.stats().cores_tried, 1);
    EXPECT_EQ(s.stats().cores_adopted, 0);
}

// Too dear for the work done so far: it waits for as many factorizations as
// the flops ask for.
TEST(DissectCore, WaitsUntilTheWorkDonePaysForIt) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_THREADSAFE_METIS();
    const CscLower A = grid_flow_kkt(16);
    CoreOrdering core;
    ASSERT_TRUE(order_core(A, amd_order(A), kInf, 1, core));
    IpmControl ipm = dissecting();
    ipm.dissect_core_share = core.cost / (2 * kDue - 0.5);
    // Eight threads double the estimate, but not in deterministic mode.
    for (const auto [threads, deterministic] : {std::pair{1, false}, std::pair{8, false}, std::pair{8, true}}) {
        Control c = session_control();
        c.num_threads = threads;
        c.deterministic = deterministic;
        const int due = threads == 1 || deterministic_mode(c) ? 2 * kDue : 4 * kDue - 1;
        IpmSession s;
        ASSERT_EQ(s.analyse(A, {}, c, ipm), ErrorCode::Success);
        for (int k = 0; k < due; ++k) factor_and_solve(s, A);
        EXPECT_EQ(s.stats().cores_tried, 0) << threads << ' ' << deterministic;
        factor_and_solve(s, A);
        EXPECT_EQ(s.stats().cores_adopted, 1) << threads << ' ' << deterministic;
    }
}

// The first factorization with the new ordering takes no fewer flops than the
// last one before: back to the first ordering, for good.
TEST(DissectCore, RevertsWhereTheFlopsDoNotFall) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_THREADSAFE_METIS();
    // The threshold takes every variable of the first as a pivot before its
    // balances, and none of the second.
    const CscLower A = grid_flow_kkt(16, 3.0), hard = grid_flow_kkt(16, 0.1);
    Control c = session_control();
    c.pivot_u = 0.5;
    c.scaling = ScalingMethod::None;
    IpmSession off, s;
    ASSERT_EQ(off.analyse(A, {}, c, IpmControl{}), ErrorCode::Success);
    ASSERT_EQ(s.analyse(A, {}, c, dissecting()), ErrorCode::Success);
    for (int k = 0; k < kDue; ++k) factor_and_solve(s, A);
    const std::vector<double> kept = factor_and_solve(off, A);
    const AnalysisKeep *first = s.analysis_keep();
    const double flops = s.info().actual_flops;
    EXPECT_LE(residual(hard, factor_and_solve(s, hard)), 1e-8);
    ASSERT_GT(s.info().actual_flops, flops) << "the values do not delay enough";
    EXPECT_EQ(s.stats().cores_adopted, 1);
    EXPECT_EQ(s.stats().cores_reverted, 1);
    for (int k = 0; k < kDue + 2; ++k) EXPECT_EQ(factor_and_solve(s, A), kept);
    EXPECT_EQ(s.analysis_keep(), first);
    EXPECT_EQ(s.stats().cores_tried, 1);
}

// Nothing is tried, not even the symbolic part, where a cheaper ordering
// cannot pay: a flat grid has few flops per row, and a dense border puts nearly
// all of them in one front.
TEST(DissectCore, LeavesAFactorThatCannotGain) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_THREADSAFE_METIS();
    CscLower flat = grid_flow_kkt(70, 1.0, 1);
    CscLower bordered;  // the grid, then 600 dense rows
    {
        const CscLower A = grid_flow_kkt(14);
        const Int border = 600;
        bordered.n = A.n + border;
        bordered.col_ptr.assign(1, 0);
        for (Int j = 0; j < bordered.n; ++j) {
            if (j < A.n) {
                for (Int q = A.col_ptr[j]; q < A.col_ptr[j + 1]; ++q) {
                    bordered.row_idx.push_back(A.row_idx[q]);
                    bordered.values.push_back(A.values[q]);
                }
            } else {
                for (Int i = j; i < bordered.n; ++i) {
                    bordered.row_idx.push_back(i);
                    bordered.values.push_back(i == j ? 1000.0 : 1.0);
                }
            }
            bordered.col_ptr.push_back(static_cast<Int>(bordered.row_idx.size()));
        }
    }
    for (CscLower *A : {&flat, &bordered}) {
        IpmSession s;
        ASSERT_EQ(s.analyse(*A, {}, session_control(), dissecting()), ErrorCode::Success);
        for (int k = 0; k < kDue + 2; ++k) factor_and_solve(s, *A);
        ASSERT_EQ(s.info().ordering_used, static_cast<int>(OrderingMethod::AMD));
        EXPECT_EQ(s.stats().cores_tried, 0);
        EXPECT_EQ(s.stats().reanalyse_seconds, 0.0);
    }
}

// Only the automatic choice is changed.
TEST(DissectCore, LeavesAChosenOrderingAlone) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_THREADSAFE_METIS();
    const CscLower A = grid_flow_kkt(14);
    Control c = session_control();
    c.ordering = OrderingMethod::AMD;
    IpmSession s;
    ASSERT_EQ(s.analyse(A, {}, c, dissecting()), ErrorCode::Success);
    for (int k = 0; k < kDue + 2; ++k) factor_and_solve(s, A);
    EXPECT_EQ(s.stats().cores_tried, 0);
    EXPECT_FALSE(IpmControl{}.dissect_core);
}
