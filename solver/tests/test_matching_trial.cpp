// Control::matching_search_budget: analyse()'s auto matching trial past its
// search budget (MatchingTrial), against the exact trial (budget -1).

#include "optional_libraries.hpp"
#include "smf/analysis.hpp"
#include "smf/control.hpp"
#include "smf/determinism.hpp"
#include "smf/info.hpp"
#include "smf/matrix_market.hpp"
#include "smf/scaling_matching.hpp"
#include "smf/solver.hpp"
#include "smf/types.hpp"
#include "kkt_test_matrices.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace smf {
namespace {

// Too small for the trial.
CscLower diagonal5() {
    CscLower A;
    A.n = 5;
    A.col_ptr = {0, 1, 2, 3, 4, 5};
    A.row_idx = {0, 1, 2, 3, 4};
    A.values = {1, 1, 1, 1, 1};
    return A;
}

// A boyd1-like KKT: a tridiagonal block (diagonal 4, off-diagonals -1)
// over n_x variables and k dense constraint rows (zero diagonal), row r
// holding every variable j with j % k == r (n_x / k entries, past the
// matcher's 10 sqrt(n) dense threshold).
CscLower diagonal_kkt(Int n_x, Int k) {
    CscLower A;
    A.n = n_x + k;
    A.col_ptr.push_back(0);
    for (Int j = 0; j < n_x; ++j) {
        A.row_idx.push_back(j);
        A.values.push_back(4.0);
        if (j + 1 < n_x) {
            A.row_idx.push_back(j + 1);
            A.values.push_back(-1.0);
        }
        A.row_idx.push_back(n_x + j % k);
        A.values.push_back(1.0);
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    for (Int r = 0; r < k; ++r) A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    return A;
}

} // namespace

// A matrix whose matching matches every sparse column to its own diagonal
// (the dense constraint columns aside) skips the trial: the searches could
// only match the dense columns, so the matching ordering would be AMD's.
// The analysis keeps AMD with the matching's scaling (dense columns scaled
// by their duals); the factor has the KKT inertia and solves accurately,
// serially and with threads.
TEST(MatchingTrial, DiagonalMatchingSkipsTheTrial) {
    const Int n_x = 10000, k = 3;
    const CscLower A = diagonal_kkt(n_x, k);
    const int n = static_cast<int>(A.n);
    // b = A * ones (A symmetric, lower triangle stored).
    std::vector<double> b(static_cast<std::size_t>(n), 0.0);
    for (Int j = 0; j < A.n; ++j) {
        for (Int q = A.col_ptr[j]; q < A.col_ptr[j + 1]; ++q) {
            const Int i = A.row_idx[q];
            b[static_cast<std::size_t>(i)] += A.values[q];
            if (i != j) b[static_cast<std::size_t>(j)] += A.values[q];
        }
    }
    std::vector<double> serial_scale;
    for (int threads : {1, 4}) {
        Control c;
        c.skip_trial_fallback = false;  // the trial always runs
        c.matrix_type = MatrixType::RealSymmetricIndefinite;
        c.ordering = OrderingMethod::AutoSerial;
        c.num_threads = threads;
        c.auto_threads = false;  // small test trees
        Solver s;
        Info i;
        auto a = s.analyse(A, c, i);
        ASSERT_NE(a, nullptr) << "threads " << threads;
        EXPECT_EQ(i.matching_trial, MatchingTrial::Diagonal) << "threads " << threads;
        EXPECT_EQ(i.ordering_used, static_cast<int>(OrderingMethod::AMD)) << "threads " << threads;
        EXPECT_FALSE(a->matching_rejected) << "threads " << threads;
        EXPECT_TRUE(a->matching_scale_partial) << "threads " << threads;
        ASSERT_EQ(a->matching_scale.size(), static_cast<std::size_t>(n)) << "threads " << threads;
        for (double v : a->matching_scale) EXPECT_TRUE(std::isfinite(v) && v > 0.0) << "threads " << threads;
        // The concurrent trial decides as the serial one does.
        if (threads == 1) serial_scale = a->matching_scale;
        else EXPECT_EQ(a->matching_scale, serial_scale);

        FactorKeep f;
        ASSERT_EQ(s.factor(*a, c, i, f), FactorStatus::Success) << "threads " << threads;
        EXPECT_EQ(i.num_positive, n_x) << "threads " << threads;
        EXPECT_EQ(i.num_negative, k) << "threads " << threads;
        EXPECT_EQ(i.num_zero, 0) << "threads " << threads;
        std::vector<double> x = b;
        ASSERT_EQ(s.solve(f, c, i, x.data(), n), 0) << "threads " << threads;
        double err = 0.0;
        for (double v : x) err = std::max(err, std::abs(v - 1.0));
        EXPECT_LT(err, 1e-10) << "threads " << threads;
    }
}

// MatchingSearchOrder: column order is compute_symmetric_matching (the API
// contract: same code path, so this is no check of the pre-change loop);
// degree order reaches a matching of the same (maximum) product, and its
// scaling still has unit matched entries and no entry above 1.
TEST(MatchingTrial, DegreeSearchOrderIsAMaximumProductMatching) {
    const auto entry = [](const CscLower &A, Int r, Int c) {
        const Int lo = std::min(r, c), hi = std::max(r, c);
        for (Int q = A.col_ptr[lo]; q < A.col_ptr[lo + 1]; ++q)
            if (A.row_idx[q] == hi) return A.values[q];
        return 0.0;
    };
    int differ = 0;  // seeds whose two orders reach different optimal matchings or duals
    for (unsigned seed : {1u, 2u, 3u}) {
        const CscLower A = scaled_opf_kkt(3000, 1200, seed, 4.0);
        SymmetricMatcher col(A, MatchingSearchOrder::Column), deg(A, MatchingSearchOrder::Degree);
        ASSERT_TRUE(col.advance());
        ASSERT_TRUE(deg.advance());
        const MatchingResult mc = col.current(), md = deg.current();
        const MatchingResult ref = compute_symmetric_matching(A);
        EXPECT_EQ(mc.col_to_row, ref.col_to_row) << "seed " << seed;
        EXPECT_EQ(mc.scale, ref.scale) << "seed " << seed;
        ASSERT_EQ(md.status, ErrorCode::Success) << "seed " << seed;
        ASSERT_EQ(md.matched_rank, A.n) << "seed " << seed;
        double log_c = 0.0, log_d = 0.0;
        for (Int j = 0; j < A.n; ++j) {
            log_c += std::log(std::abs(entry(A, mc.col_to_row[j], j)));
            log_d += std::log(std::abs(entry(A, md.col_to_row[j], j)));
        }
        EXPECT_NEAR(log_d, log_c, 1e-9 * std::abs(log_c) + 1e-9) << "seed " << seed;
        differ += (md.col_to_row != mc.col_to_row || md.scale != mc.scale) ? 1 : 0;
        for (Int j = 0; j < A.n; ++j) {
            const Int r = md.col_to_row[j];
            EXPECT_NEAR(std::abs(md.scale[r] * entry(A, r, j) * md.scale[j]), 1.0, 1e-10) << "seed " << seed;
            for (Int q = A.col_ptr[j]; q < A.col_ptr[j + 1]; ++q)
                EXPECT_LE(std::abs(md.scale[A.row_idx[q]] * A.values[q] * md.scale[j]), 1.0 + 1e-10);
        }
    }
    // The orders search differently here: the product check is not vacuous.
    EXPECT_GT(differ, 0);
}

// Auto applying the partial scale of a diagonal trial to the analysed values
// is not their own matching scaling: a costly factorization past
// Control::scale_on_delay_next_ratio still leaves the next one the tighter
// limit (FactorKeep::delay_next), as an unscaled one does.
TEST(MatchingTrial, PartialScaleKeepsTheNextLimitArmed) {
    const CscLower A = diagonal_kkt(10000, 3);
    Control c;
    c.skip_trial_fallback = false;  // the trial always runs
    c.matrix_type = MatrixType::RealSymmetricIndefinite;
    c.ordering = OrderingMethod::AutoSerial;
    c.num_threads = 1;
    c.auto_threads = false;  // small test trees
    c.scale_on_delay_next_ratio = 0.0;  // any factorization is costly
    c.static_fallback_after_cascade = false;  // else delay_static, not delay_next
    Solver s;
    Info i;
    auto a = s.analyse(A, c, i);
    ASSERT_NE(a, nullptr);
    ASSERT_TRUE(a->matching_scale_partial);
    FactorKeep f;
    ASSERT_EQ(s.factor(*a, c, i, f), FactorStatus::Success);
    ASSERT_EQ(i.scaling_used, static_cast<int>(ScalingMethod::Matching));
    EXPECT_TRUE(f.delay_next);
    EXPECT_EQ(f.delay_analysis, a->serial);
}

// One sparse column whose diagonal the max-product matching does not take
// makes the matching not diagonal: the trial runs.
TEST(MatchingTrial, OffDiagonalSparseColumnRunsTheTrial) {
    SMF_NEEDS_AMD();
    CscLower A = diagonal_kkt(10000, 3);
    // Column 0: diagonal 4 -> 1e-3, far below its sub-diagonal |-1|, so
    // the max-product matching takes (1, 0) and (0, 1) instead.
    ASSERT_EQ(A.row_idx[0], 0);
    A.values[0] = 1e-3;
    Control c;
    c.skip_trial_fallback = false;  // the trial always runs
    c.matrix_type = MatrixType::RealSymmetricIndefinite;
    c.ordering = OrderingMethod::AutoSerial;
    c.num_threads = 1;
    c.auto_threads = false;  // small test trees
    Solver s;
    Info i;
    auto a = s.analyse(A, c, i);
    ASSERT_NE(a, nullptr);
    EXPECT_NE(i.matching_trial, MatchingTrial::Diagonal);
    EXPECT_NE(i.matching_trial, MatchingTrial::None);
    EXPECT_FALSE(a->matching_scale_partial);
}

// The auto matching trial's searches have a work budget (default: about two
// passes over the matrix's symmetric graph). Past it, the trial first orders
// the matching's initial phase and, that ordering being far too dear,
// rejects on it without the exact matching; the analysis is the exact
// trial's (AMD kept, no matching scale).
TEST(MatchingTrial, RejectsOnInitialMatchingPastBudget) {
    SMF_NEEDS_AMD();
    EXPECT_DOUBLE_EQ(Control{}.matching_search_budget, 2.0);
    const CscLower A = opf_like_kkt(6000, 5000, 7);
    Control exact;
    exact.skip_trial_fallback = false;  // the trial always runs
    exact.matrix_type = MatrixType::RealSymmetricIndefinite;
    exact.ordering = OrderingMethod::AutoSerial;
    exact.matching_search_budget = -1.0;
    Control budgeted = exact;
    budgeted.matching_search_budget = 0.0;
    Solver s1, s2;
    Info i1, i2;
    auto a1 = s1.analyse(A, exact, i1);
    auto a2 = s2.analyse(A, budgeted, i2);
    ASSERT_NE(a1, nullptr);
    ASSERT_NE(a2, nullptr);
    EXPECT_EQ(i1.matching_trial, MatchingTrial::Exact);
    EXPECT_EQ(i2.matching_trial, MatchingTrial::RejectedInitial);
    EXPECT_EQ(i1.ordering_used, static_cast<int>(OrderingMethod::AMD));
    EXPECT_EQ(i2.ordering_used, static_cast<int>(OrderingMethod::AMD));
    EXPECT_EQ(a2->perm, a1->perm);
    EXPECT_TRUE(a2->matching_rejected);
    EXPECT_TRUE(a2->matching_scale.empty());
}

// The trial records the flop ratios it decided on, so the initial phase's
// margin to the rule is observable: the exact trial its exact ratio only,
// a trial rejected on the initial matching its initial ratio only.
TEST(MatchingTrial, RecordsFlopRatios) {
    SMF_NEEDS_AMD();
    const CscLower A = opf_like_kkt(6000, 5000, 7);
    Control exact;
    exact.skip_trial_fallback = false;  // the trial always runs
    exact.matrix_type = MatrixType::RealSymmetricIndefinite;
    exact.ordering = OrderingMethod::AutoSerial;
    exact.matching_search_budget = -1.0;
    Control budgeted = exact;
    budgeted.matching_search_budget = 0.0;
    Solver s1, s2;
    Info i1, i2;
    ASSERT_NE(s1.analyse(A, exact, i1), nullptr);
    ASSERT_NE(s2.analyse(A, budgeted, i2), nullptr);
    EXPECT_GT(i1.matching_exact_ratio, 1.5);
    EXPECT_EQ(i1.matching_initial_ratio, 0.0);
    ASSERT_EQ(i2.matching_trial, MatchingTrial::RejectedInitial);
    EXPECT_GT(i2.matching_initial_ratio, 2.4);  // past the guard band
    EXPECT_EQ(i2.matching_exact_ratio, 0.0);
    // No trial: nothing recorded.
    Solver s3;
    Info i3;
    ASSERT_NE(s3.analyse(diagonal5(), exact, i3), nullptr);
    EXPECT_EQ(i3.matching_trial, MatchingTrial::None);
    EXPECT_EQ(i3.matching_initial_ratio, 0.0);
    EXPECT_EQ(i3.matching_exact_ratio, 0.0);
}

// Two analyses of A that must agree: the exact trial's and a budgeted one's.
static void expect_same_analysis(const AnalysisKeep &exact, const AnalysisKeep &budgeted, const Info &ie,
                                 const Info &ib) {
    EXPECT_EQ(ib.ordering_used, ie.ordering_used);
    EXPECT_EQ(budgeted.perm, exact.perm);
    EXPECT_EQ(budgeted.matching_scale, exact.matching_scale);
    EXPECT_EQ(budgeted.matching_rejected, exact.matching_rejected);
    EXPECT_EQ(ib.matching_exact_ratio, ie.matching_exact_ratio);
}

// The ResumedExact path on a synthetic KKT (no fixture): budget 0 decides on
// the initial matching first, which passes, so the searches resume and the
// exact matching is adopted. The analysis is bitwise the exact trial's.
TEST(MatchingTrial, ResumesOnSyntheticKkt) {
    SMF_NEEDS_AMD();
    const CscLower A = opf_like_kkt(10000, 1000, 7);
    Control exact;
    exact.skip_trial_fallback = false;  // the trial always runs
    exact.matrix_type = MatrixType::RealSymmetricIndefinite;
    exact.ordering = OrderingMethod::AutoSerial;
    exact.matching_search_budget = -1.0;
    Control budgeted = exact;
    budgeted.matching_search_budget = 0.0;
    Solver s1, s2;
    Info i1, i2;
    auto a1 = s1.analyse(A, exact, i1);
    auto a2 = s2.analyse(A, budgeted, i2);
    ASSERT_NE(a1, nullptr);
    ASSERT_NE(a2, nullptr);
    EXPECT_EQ(i1.matching_trial, MatchingTrial::Exact);
    EXPECT_EQ(i2.matching_trial, MatchingTrial::ResumedExact);
    EXPECT_EQ(i1.ordering_used, static_cast<int>(OrderingMethod::Matching));
    ASSERT_FALSE(a1->matching_scale.empty());
    EXPECT_FALSE(a2->matching_rejected);
    expect_same_analysis(*a1, *a2, i1, i2);
    EXPECT_GT(i2.matching_initial_ratio, 0.0);
    EXPECT_LE(i2.matching_initial_ratio, 1.5);
}

// Guard band: an initial matching ordering a little above the 1.5 rule is
// not final (the exact one may still pass: corpus turon_m, 2.27 initial vs
// 1.35 exact). The searches resume and the exact matching decides; here it
// rejects too, and the analysis is the exact trial's.
TEST(MatchingTrial, ResumesInsideGuardBand) {
    SMF_NEEDS_AMD();
    const CscLower A = opf_like_kkt(8000, 2000, 1);
    Control exact;
    exact.skip_trial_fallback = false;  // the trial always runs
    exact.matrix_type = MatrixType::RealSymmetricIndefinite;
    exact.ordering = OrderingMethod::AutoSerial;
    exact.matching_search_budget = -1.0;
    Control budgeted = exact;
    budgeted.matching_search_budget = 0.0;
    Solver s1, s2;
    Info i1, i2;
    auto a1 = s1.analyse(A, exact, i1);
    auto a2 = s2.analyse(A, budgeted, i2);
    ASSERT_NE(a1, nullptr);
    ASSERT_NE(a2, nullptr);
    ASSERT_GT(i2.matching_initial_ratio, 1.5);
    ASSERT_LT(i2.matching_initial_ratio, 2.4) << "fixture must lie inside the guard band";
    EXPECT_EQ(i1.matching_trial, MatchingTrial::Exact);
    EXPECT_EQ(i2.matching_trial, MatchingTrial::ResumedExact);
    EXPECT_EQ(i1.ordering_used, static_cast<int>(OrderingMethod::AMD));
    EXPECT_TRUE(a2->matching_rejected);
    EXPECT_TRUE(a2->matching_scale.empty());
    expect_same_analysis(*a1, *a2, i1, i2);
}

// Guard band, the other way: the initial matching ordering sits above the
// 1.5 rule (1.64 here) but inside the 2.4 guard band, so it is not rejected;
// the resumed exact matching (1.44) passes and is adopted, with the same
// ordering and matching scale as the exact trial (budget -1). Corpus
// analogue: turon_m (2.27 initial, 1.35 exact). The matrix was found by a
// sweep (scaled_opf_kkt), so the test checks its own band first.
TEST(MatchingTrial, ResumesInsideGuardBandAndAdopts) {
    SMF_NEEDS_AMD();
    const CscLower A = scaled_opf_kkt(9000, 2000, 6, 1.0);
    Control exact;
    exact.skip_trial_fallback = false;  // the trial always runs
    exact.matrix_type = MatrixType::RealSymmetricIndefinite;
    exact.ordering = OrderingMethod::AutoSerial;
    exact.matching_search_budget = -1.0;
    Control budgeted = exact;
    budgeted.matching_search_budget = 0.0;
    Solver s1, s2;
    Info i1, i2;
    auto a1 = s1.analyse(A, exact, i1);
    auto a2 = s2.analyse(A, budgeted, i2);
    ASSERT_NE(a1, nullptr);
    ASSERT_NE(a2, nullptr);
    ASSERT_GT(i2.matching_initial_ratio, 1.5) << "fixture must start above the rule";
    ASSERT_LE(i2.matching_initial_ratio, 2.4) << "fixture must lie inside the guard band";
    ASSERT_LE(i1.matching_exact_ratio, 1.5) << "fixture must pass on the exact matching";
    EXPECT_EQ(i1.matching_trial, MatchingTrial::Exact);
    EXPECT_EQ(i2.matching_trial, MatchingTrial::ResumedExact);
    EXPECT_EQ(i1.ordering_used, static_cast<int>(OrderingMethod::Matching));
    EXPECT_EQ(i2.ordering_used, static_cast<int>(OrderingMethod::Matching));
    EXPECT_FALSE(a1->matching_rejected);
    EXPECT_FALSE(a2->matching_rejected);
    ASSERT_FALSE(a1->matching_scale.empty());
    expect_same_analysis(*a1, *a2, i1, i2);
}

// A NaN, infinite or huge budget means no budget: the exact trial. The
// analysis (trial verdict, ratios, ordering, matching scale) and the
// factorization it feeds (inertia, delays, factor size, solution) are
// bitwise those of budget -1.
TEST(MatchingTrial, NonFiniteBudgetIsNoBudget) {
    SMF_NEEDS_AMD();
    const CscLower A = opf_like_kkt(10000, 1000, 7);
    const int n = static_cast<int>(A.n);
    Control ref;
    ref.skip_trial_fallback = false;  // the trial always runs
    ref.matrix_type = MatrixType::RealSymmetricIndefinite;
    ref.ordering = OrderingMethod::AutoSerial;
    ref.num_threads = 1;
    ref.auto_threads = false;  // small test trees
    ref.matching_search_budget = -1.0;
    Solver sr;
    Info ir;
    auto ar = sr.analyse(A, ref, ir);
    ASSERT_NE(ar, nullptr);
    ASSERT_EQ(ir.matching_trial, MatchingTrial::Exact);
    ASSERT_EQ(ir.ordering_used, static_cast<int>(OrderingMethod::Matching));
    ASSERT_FALSE(ar->matching_scale.empty());
    FactorKeep fr;
    ASSERT_EQ(sr.factor(*ar, ref, ir, fr), FactorStatus::Success);
    std::vector<double> xr(static_cast<std::size_t>(n), 1.0);
    ASSERT_EQ(sr.solve(fr, ref, ir, xr.data(), n), 0);

    for (double b : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), 1e300}) {
        Control c = ref;
        c.matching_search_budget = b;
        Solver s;
        Info i;
        auto a = s.analyse(A, c, i);
        ASSERT_NE(a, nullptr) << "budget " << b;
        EXPECT_EQ(i.matching_trial, MatchingTrial::Exact) << "budget " << b;
        EXPECT_EQ(i.matching_initial_ratio, 0.0) << "budget " << b;  // never paused
        EXPECT_EQ(i.matching_exact_ratio, ir.matching_exact_ratio) << "budget " << b;
        EXPECT_EQ(i.ordering_used, ir.ordering_used) << "budget " << b;
        EXPECT_EQ(a->perm, ar->perm) << "budget " << b;
        EXPECT_FALSE(a->matching_rejected) << "budget " << b;
        EXPECT_EQ(a->matching_scale, ar->matching_scale) << "budget " << b;

        FactorKeep f;
        ASSERT_EQ(s.factor(*a, c, i, f), FactorStatus::Success) << "budget " << b;
        EXPECT_EQ(i.num_negative, ir.num_negative) << "budget " << b;
        EXPECT_EQ(i.num_zero, ir.num_zero) << "budget " << b;
        EXPECT_EQ(i.num_positive, ir.num_positive) << "budget " << b;
        EXPECT_EQ(i.delayed_pivots, ir.delayed_pivots) << "budget " << b;
        EXPECT_EQ(i.actual_factor_entries, ir.actual_factor_entries) << "budget " << b;
        std::vector<double> x(static_cast<std::size_t>(n), 1.0);
        ASSERT_EQ(s.solve(f, c, i, x.data(), n), 0) << "budget " << b;
        EXPECT_EQ(x, xr) << "budget " << b;
    }
}

// The budget counts edges scanned by serial searches, so how the trial is
// decided does not depend on the thread count (AutoSerial: the base
// ordering does not either).
TEST(MatchingTrial, DecisionDoesNotDependOnThreads) {
    SMF_NEEDS_AMD();
    for (const CscLower &A : {opf_like_kkt(10000, 1000, 7), opf_like_kkt(8000, 2000, 1),
                              opf_like_kkt(6000, 5000, 7)}) {
        Control c1;
        c1.skip_trial_fallback = false;  // the trial always runs
        c1.matrix_type = MatrixType::RealSymmetricIndefinite;
        c1.ordering = OrderingMethod::AutoSerial;
        c1.matching_search_budget = 0.0;
        c1.num_threads = 1;
        c1.auto_threads = false;  // small test trees
        Control c4 = c1;
        c4.num_threads = 4;
        c4.auto_threads = false;  // small test trees
        Solver s1, s4;
        Info i1, i4;
        auto a1 = s1.analyse(A, c1, i1);
        auto a4 = s4.analyse(A, c4, i4);
        ASSERT_NE(a1, nullptr);
        ASSERT_NE(a4, nullptr);
        EXPECT_NE(i1.matching_trial, MatchingTrial::None);
        EXPECT_EQ(i4.matching_trial, i1.matching_trial);
        EXPECT_EQ(i4.matching_initial_ratio, i1.matching_initial_ratio);
        EXPECT_EQ(a4->perm, a1->perm);
    }
}

// A dear base factor (predicted flops times expected_refactors at least
// 4.5e5 per row) resumes the paused searches without the initial
// matching's verdict: no initial ratio, and the analysis is the exact
// trial's. Here the many expected refactors make a cheap factor dear, and
// the matrix is one whose initial matching rejects otherwise (see
// RejectsOnInitialMatchingPastBudget), so the exact matching decides
// instead; serially and with threads.
TEST(MatchingTrial, DearBaseFactorResumesWithoutInitialVerdict) {
    SMF_NEEDS_AMD();
    const CscLower A = opf_like_kkt(6000, 5000, 7);
    for (int threads : {1, 4}) {
        Control exact;
        exact.skip_trial_fallback = false;  // the trial always runs
        exact.matrix_type = MatrixType::RealSymmetricIndefinite;
        exact.ordering = OrderingMethod::AutoSerial;
        exact.matching_search_budget = -1.0;
        exact.num_threads = threads;
        exact.auto_threads = false;  // small test trees
        Control budgeted = exact;
        budgeted.matching_search_budget = 0.0;
        Control cheap = budgeted;
        exact.expected_refactors = 1000000;
        budgeted.expected_refactors = 1000000;
        Solver s1, s2, s3;
        Info i1, i2, i3;
        auto a1 = s1.analyse(A, exact, i1);
        auto a2 = s2.analyse(A, budgeted, i2);
        auto a3 = s3.analyse(A, cheap, i3);
        ASSERT_NE(a1, nullptr);
        ASSERT_NE(a2, nullptr);
        ASSERT_NE(a3, nullptr);
        EXPECT_EQ(i3.matching_trial, MatchingTrial::RejectedInitial) << "threads " << threads;
        EXPECT_EQ(i1.matching_trial, MatchingTrial::Exact) << "threads " << threads;
        EXPECT_EQ(i2.matching_trial, MatchingTrial::ResumedExact) << "threads " << threads;
        EXPECT_EQ(i2.matching_initial_ratio, 0.0) << "threads " << threads;
        EXPECT_EQ(a2->rejected_matching_scale, a1->rejected_matching_scale) << "threads " << threads;
        expect_same_analysis(*a1, *a2, i1, i2);
    }
}

// With threads the trial runs on a worker thread, concurrently with the base
// ordering (and stopped once the initial matching rejects). Every budget
// path (exact within the budget, resumed, rejected on the initial matching,
// guard band) gives the serial analysis: verdict, both ratios, ordering,
// matching scales and rejected flag.
TEST(MatchingTrial, ConcurrentTrialIsTheSerialOne) {
    SMF_NEEDS_AMD();
    const CscLower mats[] = {opf_like_kkt(10000, 1000, 7), opf_like_kkt(8000, 2000, 1),
                             opf_like_kkt(6000, 5000, 7), scaled_opf_kkt(9000, 2000, 6, 1.0)};
    for (const CscLower &A : mats) {
        for (double budget : {-1.0, 0.0, 2.0}) {
            Control c1;
            c1.skip_trial_fallback = false;  // the trial always runs
            c1.matrix_type = MatrixType::RealSymmetricIndefinite;
            c1.ordering = OrderingMethod::AutoSerial;
            c1.matching_search_budget = budget;
            c1.num_threads = 1;
            c1.auto_threads = false;  // small test trees
            Control c4 = c1;
            c4.num_threads = 4;
            c4.auto_threads = false;  // small test trees
            Solver s1, s4;
            Info i1, i4;
            auto a1 = s1.analyse(A, c1, i1);
            ASSERT_NE(a1, nullptr);
            ASSERT_NE(i1.matching_trial, MatchingTrial::None);
            for (int rep = 0; rep < 2; ++rep) {  // the second reuses s4's buffers
                auto a4 = s4.analyse(A, c4, i4);
                ASSERT_NE(a4, nullptr);
                EXPECT_EQ(i4.matching_trial, i1.matching_trial) << "budget " << budget;
                EXPECT_EQ(i4.matching_initial_ratio, i1.matching_initial_ratio) << "budget " << budget;
                EXPECT_EQ(i4.matching_exact_ratio, i1.matching_exact_ratio) << "budget " << budget;
                EXPECT_EQ(i4.ordering_used, i1.ordering_used) << "budget " << budget;
                EXPECT_EQ(a4->perm, a1->perm) << "budget " << budget;
                EXPECT_EQ(a4->matching_scale, a1->matching_scale) << "budget " << budget;
                EXPECT_EQ(a4->rejected_matching_scale, a1->rejected_matching_scale) << "budget " << budget;
                EXPECT_EQ(a4->matching_rejected, a1->matching_rejected) << "budget " << budget;
            }
        }
    }
}

namespace {

Control hybrid_test_control(double budget, MatchingAlgorithm alg, int threads) {
    Control c;
    c.skip_trial_fallback = false;  // the trial always runs
    c.matrix_type = MatrixType::RealSymmetricIndefinite;
    c.ordering = OrderingMethod::AutoSerial;
    c.matching_search_budget = budget;
    // Hybrid is the default (AuctionMatching.HybridDefaults checks it): the
    // Hybrid runs leave the field alone, so they test the default.
    if (alg != MatchingAlgorithm::Hybrid) c.matching_algorithm = alg;
    c.num_threads = threads;
    c.auto_threads = false;  // small test trees
    return c;
}

// The trial's matcher under Hybrid run to the end on the matrix analyse()
// matched (AnalysisKeep::cleaned).
bool hybrid_switches(const CscLower &C) {
    SymmetricMatcher m(C, MatchingSearchOrder::Degree, MatchingAlgorithm::Hybrid);
    m.advance(-1);
    return m.switched();
}

double matched_log_product(const CscLower &A, const std::vector<Int> &col_to_row) {
    double p = 0.0;
    for (Int j = 0; j < A.n; ++j) {
        const Int r = col_to_row[static_cast<std::size_t>(j)];
        const Int lo = std::min(r, j), hi = std::max(r, j);
        for (Int q = A.col_ptr[lo]; q < A.col_ptr[lo + 1]; ++q)
            if (A.row_idx[q] == hi) p += std::log(std::abs(A.values[q]));
    }
    return p;
}

// The verdict of two analyses of one matrix: equal, and the initial ratio
// bitwise equal (both are 0 when unset).
void expect_same_verdict(const AnalysisKeep &a, const Info &ia, const AnalysisKeep &b, const Info &ib) {
    EXPECT_EQ(ib.matching_trial, ia.matching_trial);
    EXPECT_EQ(ib.ordering_used, ia.ordering_used);
    EXPECT_EQ(b.matching_rejected, a.matching_rejected);
    EXPECT_EQ(std::memcmp(&ib.matching_initial_ratio, &ia.matching_initial_ratio, sizeof(double)), 0)
        << ib.matching_initial_ratio << " vs " << ia.matching_initial_ratio;
}

} // namespace

// Control::matching_algorithm = Hybrid runs the trial's searches under the
// hybrid engine. It switches to the auction only past 4 passes of search
// work (AuctionOptions::switch_passes) and is ShortestPath bitwise before
// that; the default budget (2 passes) pauses earlier, so no verdict can
// move. On matrices whose searches stay below 4 passes the whole analysis
// is bitwise ShortestPath's. On three that switch inside analyse()
// (opf_like_kkt(20000, 18000, 1): 43.9 passes, full rank; opf_like_kkt(10000,
// 9200, 3): 44.7 passes, structurally singular; opf_like_kkt(6000, 5000, 7):
// past 4 passes, quiet under the earlier 40-pass default) the verdict is the same and
// the matching is again a maximum-product one (same status, same log
// product); when the standalone matchers also give the same matching and
// scale, the analysis is bitwise ShortestPath's (otherwise the max-product
// matching is not unique, and perm may differ).
TEST(MatchingTrial, HybridTrialKeepsVerdicts) {
    SMF_NEEDS_AMD();
    const double budgets[] = {-1.0, 0.0, Control{}.matching_search_budget};
    const CscLower quiet[] = {scaled_opf_kkt(3000, 1200, 1, 4.0), opf_like_kkt(10000, 1000, 7),
                              diagonal_kkt(10000, 3)};
    int k = 0;
    for (const CscLower &A : quiet) {
        for (double budget : budgets) {
            SCOPED_TRACE("matrix " + std::to_string(k) + " budget " + std::to_string(budget));
            Solver ss, sh;
            Info is, ih;
            auto as = ss.analyse(A, hybrid_test_control(budget, MatchingAlgorithm::ShortestPath, 1), is);
            auto ah = sh.analyse(A, hybrid_test_control(budget, MatchingAlgorithm::Hybrid, 1), ih);
            ASSERT_NE(as, nullptr);
            ASSERT_NE(ah, nullptr);
            ASSERT_FALSE(hybrid_switches(ah->cleaned)) << "fixture must stay below the switch";
            expect_same_verdict(*as, is, *ah, ih);
            EXPECT_EQ(ih.matching_exact_ratio, is.matching_exact_ratio);
            EXPECT_EQ(ah->perm, as->perm);
            EXPECT_EQ(ah->matching_scale, as->matching_scale);
            EXPECT_EQ(ah->rejected_matching_scale, as->rejected_matching_scale);
            EXPECT_EQ(ah->matching_scale_partial, as->matching_scale_partial);
        }
        ++k;
    }

    const CscLower switching[] = {opf_like_kkt(20000, 18000, 1), opf_like_kkt(10000, 9200, 3),
                                  opf_like_kkt(6000, 5000, 7)};
    int switched = 0, success = 0, same = 0;
    k = 0;
    for (const CscLower &A : switching) {
        bool same_matching = false;
        for (double budget : budgets) {
            SCOPED_TRACE("switching matrix " + std::to_string(k) + " budget " + std::to_string(budget));
            Solver ss, sh;
            Info is, ih;
            auto as = ss.analyse(A, hybrid_test_control(budget, MatchingAlgorithm::ShortestPath, 1), is);
            auto ah = sh.analyse(A, hybrid_test_control(budget, MatchingAlgorithm::Hybrid, 1), ih);
            ASSERT_NE(as, nullptr);
            ASSERT_NE(ah, nullptr);
            if (budget == budgets[0]) {
                // The hybrid path really runs inside this analyse(): the
                // exact trial's matcher, on its own cleaned matrix, switches.
                const CscLower &C = ah->cleaned;
                SymmetricMatcher ms(C, MatchingSearchOrder::Degree);
                SymmetricMatcher mh(C, MatchingSearchOrder::Degree, MatchingAlgorithm::Hybrid);
                ms.advance(-1);
                mh.advance(-1);
                ASSERT_TRUE(mh.switched());
                ++switched;
                ASSERT_EQ(mh.status(), ms.status());
                if (ms.status() == ErrorCode::Success) {
                    ++success;
                    const MatchingResult rs = ms.current(), rh = mh.current();
                    const double ps = matched_log_product(C, rs.col_to_row);
                    EXPECT_NEAR(matched_log_product(C, rh.col_to_row), ps, 1e-9 * std::abs(ps) + 1e-9);
                    // The matchings coincide here; the scales differ in
                    // rounding only since the canonical duals (31323 of
                    // 38000 indices, max |dlog| 1.2e-14; 5.6 without them).
                    // That rounding is what makes the plumbing check below
                    // (each analysis keeps its own matcher's scale)
                    // observable; it is not asserted, since a compiler or FP
                    // flag change could make the scales bitwise equal on a
                    // correct build.
                    if (rh.scale == rs.scale)
                        std::printf("[ hybrid ] note: Hybrid and ShortestPath scales are bitwise equal here; "
                                    "the kept-scale plumbing check is not observable\n");
                    for (std::size_t i = 0; i < rs.scale.size(); ++i) {
                        const double ls = std::log(rs.scale[i]);
                        ASSERT_NEAR(std::log(rh.scale[i]), ls, 1e-12 * std::max(1.0, std::abs(ls))) << "i=" << i;
                    }
                    same_matching = rs.col_to_row == rh.col_to_row && rs.scale == rh.scale;
                    same += same_matching ? 1 : 0;
                    // Each analysis kept its own matcher's exact scale
                    // (adopted, or recorded as rejected).
                    const auto kept = [](const AnalysisKeep &a) -> const std::vector<double> & {
                        return a.matching_scale.empty() ? a.rejected_matching_scale : a.matching_scale;
                    };
                    EXPECT_EQ(kept(*as), rs.scale);
                    EXPECT_EQ(kept(*ah), rh.scale);
                }
            }
            expect_same_verdict(*as, is, *ah, ih);
            if (same_matching) {
                EXPECT_EQ(ah->perm, as->perm);
                EXPECT_EQ(ah->matching_scale, as->matching_scale);
            }
        }
        ++k;
    }
    EXPECT_EQ(switched, 3);
    EXPECT_EQ(success, 2);
    std::printf("[ hybrid ] switching matrices with the ShortestPath matching and scale: %d of %d\n", same, success);
}

// ConcurrentTrialIsTheSerialOne under Hybrid, plus a matrix whose searches
// switch to the auction (43.9 passes): the concurrent trial's one-pass slices
// pause the hybrid engine around its switch and auction, and 1 vs 4 threads
// still give the same perm, scales, rejected flag and verdict. The candidate's
// METIS stays serial at 4 threads (candidate_parallel_nd off): the last
// matrix's compressed AMD is dear enough to try METIS, whose parallel ND
// (the default with threads) would move the exact ratio, not the trial.
TEST(MatchingTrial, HybridConcurrentTrialIsTheSerialOne) {
    SMF_NEEDS_AMD();
    const CscLower mats[] = {opf_like_kkt(10000, 1000, 7), opf_like_kkt(8000, 2000, 1),
                             opf_like_kkt(6000, 5000, 7), scaled_opf_kkt(9000, 2000, 6, 1.0),
                             opf_like_kkt(20000, 18000, 1)};
    for (const CscLower &A : mats) {
        for (double budget : {-1.0, 0.0, 2.0}) {
            SCOPED_TRACE("n " + std::to_string(A.n) + " budget " + std::to_string(budget));
            Control c1 = hybrid_test_control(budget, MatchingAlgorithm::Hybrid, 1);
            c1.candidate_parallel_nd = false;  // as c4 (deterministic builds too)
            Control c4 = hybrid_test_control(budget, MatchingAlgorithm::Hybrid, 4);
            c4.candidate_parallel_nd = false;
            Solver s1, s4;
            Info i1, i4;
            auto a1 = s1.analyse(A, c1, i1);
            ASSERT_NE(a1, nullptr);
            ASSERT_NE(i1.matching_trial, MatchingTrial::None);
            // Premise: the last matrix really switches (and so runs the
            // auction, the repair and the canonical duals inside the trial).
            if (&A == &mats[std::size(mats) - 1]) ASSERT_TRUE(hybrid_switches(a1->cleaned));
            for (int rep = 0; rep < 2; ++rep) {  // the second reuses s4's buffers
                auto a4 = s4.analyse(A, c4, i4);
                ASSERT_NE(a4, nullptr);
                EXPECT_EQ(i4.matching_trial, i1.matching_trial);
                EXPECT_EQ(i4.matching_initial_ratio, i1.matching_initial_ratio);
                EXPECT_EQ(i4.matching_exact_ratio, i1.matching_exact_ratio);
                EXPECT_EQ(i4.ordering_used, i1.ordering_used);
                EXPECT_EQ(a4->perm, a1->perm);
                EXPECT_EQ(a4->matching_scale, a1->matching_scale);
                EXPECT_EQ(a4->rejected_matching_scale, a1->rejected_matching_scale);
                EXPECT_EQ(a4->matching_rejected, a1->matching_rejected);
            }
            if (budget < 0.0) {
                // The exact trial kept the Hybrid matcher's scale (adopted,
                // or recorded as rejected), on both thread counts.
                SymmetricMatcher mh(a1->cleaned, MatchingSearchOrder::Degree, MatchingAlgorithm::Hybrid);
                ASSERT_TRUE(mh.advance(-1));
                const std::vector<double> &kept =
                    a1->matching_scale.empty() ? a1->rejected_matching_scale : a1->matching_scale;
                EXPECT_EQ(kept, mh.current().scale);
            }
        }
    }
}

// The same under AutoParallel (the IPOPT plugin's ordering). Its base
// ordering can come from a thread-count dependent path (serial METIS at 1
// thread, parallel nested dissection above), so the flop ratios and the
// verdict are thread independent only where that path is not taken. These
// synthetic KKTs have AMD factors too cheap to try METIS, which this test
// pins.
TEST(MatchingTrial, DecisionDoesNotDependOnThreadsAutoParallel) {
    SMF_NEEDS_AMD();
    for (const CscLower &A : {opf_like_kkt(10000, 1000, 7), opf_like_kkt(8000, 2000, 1),
                              opf_like_kkt(6000, 5000, 7)}) {
        Control c1;
        c1.skip_trial_fallback = false;  // the trial always runs
        c1.matrix_type = MatrixType::RealSymmetricIndefinite;
        c1.ordering = OrderingMethod::AutoParallel;
        c1.matching_search_budget = 0.0;
        c1.num_threads = 1;
        c1.auto_threads = false;  // small test trees
        Control c4 = c1;
        c4.num_threads = 4;
        c4.auto_threads = false;  // small test trees
        Solver s1, s4;
        Info i1, i4;
        auto a1 = s1.analyse(A, c1, i1);
        auto a4 = s4.analyse(A, c4, i4);
        ASSERT_NE(a1, nullptr);
        ASSERT_NE(a4, nullptr);
        EXPECT_NE(i1.matching_trial, MatchingTrial::None);
        EXPECT_EQ(i4.matching_trial, i1.matching_trial);
        EXPECT_EQ(i4.matching_initial_ratio, i1.matching_initial_ratio);
        EXPECT_EQ(i4.matching_exact_ratio, i1.matching_exact_ratio);
        EXPECT_EQ(i4.ordering_used, i1.ordering_used);
        EXPECT_EQ(a4->perm, a1->perm);
    }
}

// The matching trial is judged against AMD's predicted flops in every auto
// ordering mode, and AutoParallel's METIS trial runs only when the matching
// ordering was not adopted. TSOPF_FS_b300's AMD factor is dear enough for the
// METIS rule, and METIS's predicted flops are far below AMD's: judged against
// METIS, as it was while METIS ran first, the matching ordering was rejected
// (ratio 1.85 to METIS, 0.014 to AMD), which left 16k delays instead of 3.6k
// and an inaccurate solve at IPOPT's pivot threshold. AutoParallel must give
// AutoSerial's analysis here.
TEST(MatchingTrial, AutoParallelAdoptsTheMatchingOrderingWhereAutoSerialDoes) {
    namespace fs = std::filesystem;
    const fs::path mtx = fs::path(__FILE__).parent_path() / ".." / ".." / "benchmarks" / "fixtures" /
                         "large" / "TSOPF_FS_b300" / "TSOPF_FS_b300.mtx";
    std::error_code ec;
    if (!fs::exists(mtx, ec)) GTEST_SKIP() << "fixture not present: " << mtx.string();
    auto mm = read_matrix_market(mtx.string());
    ASSERT_TRUE(mm.ok) << mm.error_message;
    Control serial;
    serial.skip_trial_fallback = false;  // the trial always runs
    serial.matrix_type = MatrixType::RealSymmetricIndefinite;
    serial.ordering = OrderingMethod::AutoSerial;
    Control parallel = serial;
    parallel.ordering = OrderingMethod::AutoParallel;
    Solver s1, s2;
    Info i1, i2;
    auto a1 = s1.analyse(mm.matrix, serial, i1);
    auto a2 = s2.analyse(mm.matrix, parallel, i2);
    ASSERT_NE(a1, nullptr);
    ASSERT_NE(a2, nullptr);
    ASSERT_EQ(i1.ordering_used, static_cast<int>(OrderingMethod::Matching));
    EXPECT_LT(i1.matching_exact_ratio, 0.1);  // against AMD
    EXPECT_EQ(i2.matching_trial, i1.matching_trial);
    expect_same_analysis(*a1, *a2, i1, i2);
    ASSERT_FALSE(a2->matching_scale.empty());
}

// TSOPF_FS_b162_c1 adopts the matching ordering, and its searches exceed the
// default budget: the initial matching passes, the searches resume, and the
// analysis is bitwise the exact trial's.
TEST(MatchingTrial, ResumesWhenInitialMatchingPasses) {
    namespace fs = std::filesystem;
    const fs::path mtx = fs::path(__FILE__).parent_path() / ".." / ".." / "benchmarks" / "fixtures" /
                         "large" / "TSOPF_FS_b162_c1" / "TSOPF_FS_b162_c1.mtx";
    std::error_code ec;
    if (!fs::exists(mtx, ec)) GTEST_SKIP() << "fixture not present: " << mtx.string();
    auto mm = read_matrix_market(mtx.string());
    ASSERT_TRUE(mm.ok) << mm.error_message;
    Control def;
    def.skip_trial_fallback = false;  // the trial always runs
    def.matrix_type = MatrixType::RealSymmetricIndefinite;
    def.ordering = OrderingMethod::AutoParallel;
    Control exact = def;
    exact.matching_search_budget = -1.0;
    Solver s1, s2;
    Info i1, i2;
    auto a1 = s1.analyse(mm.matrix, exact, i1);
    auto a2 = s2.analyse(mm.matrix, def, i2);
    ASSERT_NE(a1, nullptr);
    ASSERT_NE(a2, nullptr);
    EXPECT_EQ(i1.matching_trial, MatchingTrial::Exact);
    EXPECT_EQ(i2.matching_trial, MatchingTrial::ResumedExact);
    EXPECT_EQ(i1.ordering_used, static_cast<int>(OrderingMethod::Matching));
    EXPECT_EQ(i2.ordering_used, static_cast<int>(OrderingMethod::Matching));
    EXPECT_EQ(a2->perm, a1->perm);
    ASSERT_FALSE(a1->matching_scale.empty());
    EXPECT_EQ(a2->matching_scale, a1->matching_scale);
    EXPECT_FALSE(a2->matching_rejected);
}


// Control::candidate_parallel_nd. Many expected refactors make the matching
// candidate's compressed AMD dear, so its Auto rule tries METIS (and the
// base factor counts as dear, so the speculative METIS may run beside AMD).
// At 1 thread (outside deterministic mode) the analysis is bitwise the one
// with the switch off (serial METIS_NodeND, as before it); with threads the
// candidate's METIS is parallel ND, whose order is the same at 2, 4 and 8
// threads and across repeats on the same Solver; off, threads give the 1
// thread analysis (as before). Deterministic mode takes parallel ND at every
// thread count, 1 included.
TEST(MatchingTrial, CandidateParallelNdThreadIndependence) {
    SMF_NEEDS_AMD();
    for (const CscLower &A : {opf_like_kkt(10000, 1000, 7), opf_like_kkt(6000, 5000, 7)}) {
        Control base;
        base.skip_trial_fallback = false;  // the trial always runs
        base.matrix_type = MatrixType::RealSymmetricIndefinite;
        base.ordering = OrderingMethod::AutoSerial;
        base.matching_search_budget = -1.0;
        base.expected_refactors = 1000000;
        base.auto_threads = false;  // small test trees
        const auto run = [&](Solver &s, int threads, bool on, bool det, Info &info) {
            Control c = base;
            c.num_threads = threads;
            c.candidate_parallel_nd = on;
            c.deterministic = det;
            auto a = s.analyse(A, c, info);
            EXPECT_NE(a, nullptr);
            return a;
        };
        Solver s_on1, s_off1, s_off4;
        Info i_on1, i_off1, i_off4;
        auto on1 = run(s_on1, 1, true, false, i_on1);
        auto off1 = run(s_off1, 1, false, false, i_off1);
        auto off4 = run(s_off4, 4, false, false, i_off4);
        ASSERT_TRUE(on1 && off1 && off4);
        EXPECT_EQ(i_on1.matching_trial, MatchingTrial::Exact);
        if (!deterministic_mode(Control{})) {  // an SMF_DETERMINISTIC build takes parallel ND at 1 thread
            EXPECT_EQ(on1->perm, off1->perm);
            EXPECT_EQ(i_on1.matching_exact_ratio, i_off1.matching_exact_ratio);
            EXPECT_EQ(i_on1.ordering_used, i_off1.ordering_used);
        }
        EXPECT_EQ(off4->perm, off1->perm);
        EXPECT_EQ(i_off4.matching_exact_ratio, i_off1.matching_exact_ratio);

        Solver s2;
        Info i2;
        auto ref = run(s2, 2, true, false, i2);
        ASSERT_TRUE(ref);
        EXPECT_EQ(i2.matching_trial, MatchingTrial::Exact);
        for (int threads : {2, 4, 8}) {
            Solver s;
            for (int rep = 0; rep < 2; ++rep) {
                Info i;
                auto a = run(s, threads, true, false, i);
                ASSERT_TRUE(a);
                EXPECT_EQ(a->perm, ref->perm) << "threads " << threads << " rep " << rep;
                EXPECT_EQ(i.matching_trial, i2.matching_trial) << "threads " << threads;
                EXPECT_EQ(i.matching_exact_ratio, i2.matching_exact_ratio) << "threads " << threads;
                EXPECT_EQ(i.ordering_used, i2.ordering_used) << "threads " << threads;
            }
        }

        Solver sd1, sd4;
        Info id1, id4;
        auto d1 = run(sd1, 1, true, true, id1);
        auto d4 = run(sd4, 4, true, true, id4);
        ASSERT_TRUE(d1 && d4);
        EXPECT_EQ(d1->perm, d4->perm);
        EXPECT_EQ(id1.matching_exact_ratio, id4.matching_exact_ratio);
        EXPECT_EQ(d4->perm, ref->perm);  // AutoSerial base: the same candidate as without deterministic mode
    }
}

} // namespace smf
