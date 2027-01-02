// Control::skip_trial_gate: analyse() skips the auto matching trial at
// IPOPT-style pivot thresholds when the base AMD factor's predicted flops
// per row lie in the gate's band, and the scale-on-delay rescue is then
// armed below kWeakPivotRatio as its safety net
// (Control::skip_trial_rescue_ratio).

#include "optional_libraries.hpp"
#include "../benchmarks/common/validation.hpp"
#include "smf/analysis.hpp"
#include "smf/control.hpp"
#include "smf/determinism.hpp"
#include "smf/factor_indef.hpp"
#include "smf/info.hpp"
#include "smf/ipm_session.hpp"
#include "smf/scaling_matching.hpp"
#include "smf/solver.hpp"
#include "smf/types.hpp"
#include "kkt_test_matrices.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <random>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace smf {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// A boyd1-like KKT whose matcher's initial phase is diagonal
// (test_matching_trial.cpp's diagonal_kkt).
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

// test_scale_on_delay.cpp's badly scaled regularized KKT D [H B^T; B creg I] D
// (H: 5-point Laplacian of a g x g grid; m constraint rows of three
// variables; D_i = 10^U(-spread, spread)). With creg < 0 its inertia is g^2
// positive, m negative whatever D. Unscaled threshold pivoting delays most
// columns.
CscLower scaled_kkt(int g, int m, double hdiag, double spread, double creg, unsigned seed = 7) {
    const int nx = g * g, n = nx + m;
    std::mt19937 rng(7);
    std::mt19937 drng(seed);
    std::uniform_int_distribution<int> var(0, nx - 1);
    std::uniform_real_distribution<double> expo(-spread, spread);
    std::vector<double> d(static_cast<std::size_t>(n));
    for (double &v : d) v = std::pow(10.0, expo(drng));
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
        int v[3] = {var(rng), var(rng), var(rng)};
        while (v[1] == v[0]) v[1] = var(rng);
        while (v[2] == v[0] || v[2] == v[1]) v[2] = var(rng);
        for (int t = 0; t < 3; ++t) cols[static_cast<std::size_t>(v[t])].push_back({row, coef[t]});
        cols[static_cast<std::size_t>(row)].push_back({row, creg});
    }
    CscLower A;
    A.n = n;
    A.col_ptr.assign(1, 0);
    for (int j = 0; j < n; ++j) {
        auto &c = cols[static_cast<std::size_t>(j)];
        std::sort(c.begin(), c.end());
        for (auto [i, v] : c) {
            A.row_idx.push_back(i);
            A.values.push_back(d[static_cast<std::size_t>(i)] * v * d[static_cast<std::size_t>(j)]);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// IPOPT's setting (the bench's ipopt track): u = 1e-8.
Control ipopt_control(int threads) {
    Control c;
    c.matrix_type = MatrixType::RealSymmetricIndefinite;
    c.ordering = OrderingMethod::AutoSerial;
    c.pivot_u = 1e-8;
    c.skip_trial_gate = false;  // gate_on() arms it
    c.skip_trial_fallback = false;  // fallback_control() turns it on
    c.num_threads = threads;
    c.auto_threads = false;  // small test trees
    // Bitwise comparisons with threads: deterministic mode (multi-threaded
    // factorizations otherwise vary run to run at ~1e-14).
    c.deterministic = threads > 1;
    return c;
}

Control gate_on(Control c, double lo, double hi) {
    c.skip_trial_gate = true;
    c.skip_trial_min_flops_per_row = lo;
    c.skip_trial_max_flops_per_row = hi;
    return c;
}

std::vector<double> rhs_ones(const CscLower &A) {
    std::vector<double> b(static_cast<std::size_t>(A.n), 0.0);
    for (Int j = 0; j < A.n; ++j)
        for (Int q = A.col_ptr[j]; q < A.col_ptr[j + 1]; ++q) {
            const Int i = A.row_idx[q];
            b[static_cast<std::size_t>(i)] += A.values[q];
            if (i != j) b[static_cast<std::size_t>(j)] += A.values[q];
        }
    return b;
}

struct RunResult {
    std::unique_ptr<AnalysisKeep> ak;
    Info ia, ifac;
    FactorStatus st = FactorStatus::Success;
    FactorKeep fk;
    std::vector<double> x;
};

RunResult run(const CscLower &A, const Control &c) {
    RunResult r;
    Solver s;
    r.ak = s.analyse(A, c, r.ia);
    EXPECT_NE(r.ak, nullptr);
    if (!r.ak) return r;
    r.st = s.factor(*r.ak, c, r.ifac, r.fk);
    r.x = rhs_ones(A);
    if (r.st == FactorStatus::Success) {
        Info si;
        EXPECT_EQ(s.solve(r.fk, c, si, r.x.data(), static_cast<int>(A.n)), 0);
    }
    return r;
}

// The factor's values front by front, in solve-step order (postorder in
// deterministic mode): independent of where each thread's slice landed in
// the array, which varies with the dynamic task assignment.
std::vector<double> factor_by_steps(const FactorKeep &fk) {
    std::vector<double> v;
    for (const SolveStep &st : fk.solve_steps) {
        const double *p = fk.factor_values.data() + st.factor_offset;
        v.insert(v.end(), p, p + static_cast<std::ptrdiff_t>(st.p) * st.f);
    }
    return v;
}

// Bitwise the same analysis and factorization.
void expect_same(const RunResult &a, const RunResult &b, const char *what) {
    EXPECT_EQ(b.ia.matching_trial, a.ia.matching_trial) << what;
    EXPECT_EQ(b.ia.matching_initial_ratio, a.ia.matching_initial_ratio) << what;
    EXPECT_EQ(b.ia.matching_exact_ratio, a.ia.matching_exact_ratio) << what;
    EXPECT_EQ(b.ia.ordering_used, a.ia.ordering_used) << what;
    EXPECT_FALSE(b.ia.matching_trial_skipped) << what;
    EXPECT_EQ(b.ak->perm, a.ak->perm) << what;
    EXPECT_EQ(b.ak->matching_scale, a.ak->matching_scale) << what;
    EXPECT_EQ(b.ak->matching_scale_partial, a.ak->matching_scale_partial) << what;
    EXPECT_EQ(b.ak->rejected_matching_scale, a.ak->rejected_matching_scale) << what;
    EXPECT_EQ(b.ak->matching_rejected, a.ak->matching_rejected) << what;
    EXPECT_FALSE(b.ak->matching_trial_skipped) << what;
    EXPECT_EQ(b.st, a.st) << what;
    EXPECT_EQ(b.ifac.delayed_pivots, a.ifac.delayed_pivots) << what;
    EXPECT_EQ(b.ifac.num_negative, a.ifac.num_negative) << what;
    EXPECT_EQ(b.ifac.num_zero, a.ifac.num_zero) << what;
    EXPECT_EQ(b.ifac.delay_rescales, a.ifac.delay_rescales) << what;
    EXPECT_EQ(factor_by_steps(b.fk), factor_by_steps(a.fk)) << what;
    EXPECT_EQ(b.x, a.x) << what;
}

std::vector<CscLower> trial_matrices() {
    // Exact adopt, guard band reject, initial reject, guard band adopt
    // (test_matching_trial.cpp), and a badly scaled KKT.
    return {opf_like_kkt(10000, 1000, 7), opf_like_kkt(8000, 2000, 1), opf_like_kkt(6000, 5000, 7),
            scaled_opf_kkt(9000, 2000, 6, 1.0), scaled_kkt(100, 1500, 4.1, 3.0, -0.1)};
}

} // namespace

// The default Control has the gate on, with the fitted band, at IPOPT's
// threshold only; the IPOPT plugin's Control inherits it.
TEST(SkipTrialGate, DefaultIsOn) {
    const Control c;
    EXPECT_TRUE(c.skip_trial_gate);
    EXPECT_EQ(c.skip_trial_max_pivot_u, 1e-6);
    EXPECT_EQ(c.skip_trial_min_flops_per_row, 20.0);
    EXPECT_EQ(c.skip_trial_max_flops_per_row, 8e3);
    EXPECT_EQ(c.skip_trial_rescue_ratio, 16.0);
    EXPECT_GT(c.pivot_u, c.skip_trial_max_pivot_u) << "default pivot_u: armed by the fallback only";
    EXPECT_TRUE(c.skip_trial_fallback);
    EXPECT_EQ(c.skip_trial_fallback_ratio, 7.0);
    EXPECT_EQ(c.skip_trial_fallback_early_ratio, 1.0);
}

// Gate off, gate on but not armed (pivot_u above its bound), and gate armed
// with a band no matrix falls in (the deferred serial trial, the sliced
// concurrent one) all give the same analysis and factorization, bitwise:
// serially and with threads, at every budget path.
TEST(SkipTrialGate, OffOrOutsideTheBandIsBitwiseUnchanged) {
    SMF_NEEDS_AMD();
    for (const CscLower &A : trial_matrices()) {
        for (int threads : {1, 4}) {
            for (double budget : {-1.0, 0.0, 2.0}) {
                Control off = ipopt_control(threads);
                off.matching_search_budget = budget;
                const RunResult ref = run(A, off);
                ASSERT_NE(ref.ak, nullptr);
                ASSERT_NE(ref.ia.matching_trial, MatchingTrial::None) << "premise: the trial runs";
                EXPECT_EQ(ref.ia.matching_gate_flops_per_row, 0.0);

                Control strong = gate_on(off, 0.0, kInf);
                strong.pivot_u = 0.01;  // above skip_trial_max_pivot_u: not armed
                Control strong_off = off;
                strong_off.pivot_u = 0.01;
                const RunResult rs = run(A, strong_off);
                const RunResult gs = run(A, strong);
                expect_same(rs, gs, "pivot_u above the gate's bound");
                EXPECT_EQ(gs.ia.matching_gate_flops_per_row, 0.0);

                for (auto [lo, hi] : {std::pair{kInf, kInf}, std::pair{0.0, 0.0}}) {
                    const RunResult g = run(A, gate_on(off, lo, hi));
                    expect_same(ref, g, "armed, outside the band");
                    EXPECT_GT(g.ia.matching_gate_flops_per_row, 0.0);
                    EXPECT_EQ(g.ifac.skip_trial_rescues, 0);
                }
            }
        }
    }
}

// Inside the band the trial is skipped: no verdict, the base AMD ordering
// (that of OrderingMethod::AMD), no matching scale, matching_rejected set
// as after a rejection; the factor has the matrix's inertia and solves.
// Just outside it (the band ending below or starting above the matrix's
// flops per row) the trial runs.
TEST(SkipTrialGate, InsideTheBandSkipsTheTrial) {
    SMF_NEEDS_AMD();
    for (const CscLower &A : trial_matrices()) {
        for (int threads : {1, 4}) {
            const Control off = ipopt_control(threads);
            const RunResult ref = run(A, off);
            const RunResult probe = run(A, gate_on(off, kInf, kInf));
            const double flr = probe.ia.matching_gate_flops_per_row;
            ASSERT_GT(flr, 0.0);

            const RunResult g = run(A, gate_on(off, flr, flr));
            ASSERT_NE(g.ak, nullptr);
            EXPECT_TRUE(g.ia.matching_trial_skipped) << "threads " << threads;
            EXPECT_TRUE(g.ak->matching_trial_skipped);
            EXPECT_EQ(g.ia.matching_gate_flops_per_row, flr);
            EXPECT_EQ(g.ak->matching_gate_flops_per_row, flr);
            EXPECT_EQ(g.ia.matching_trial, MatchingTrial::None);
            EXPECT_EQ(g.ia.matching_initial_ratio, 0.0);
            EXPECT_EQ(g.ia.matching_exact_ratio, 0.0);
            EXPECT_EQ(g.ia.ordering_used, static_cast<int>(OrderingMethod::AMD));
            EXPECT_TRUE(g.ak->matching_scale.empty());
            EXPECT_TRUE(g.ak->rejected_matching_scale.empty());
            EXPECT_TRUE(g.ak->matching_rejected);

            Control amd = off;
            amd.ordering = OrderingMethod::AMD;
            Solver sa;
            Info ia;
            auto aa = sa.analyse(A, amd, ia);
            ASSERT_NE(aa, nullptr);
            EXPECT_EQ(g.ak->perm, aa->perm) << "the base AMD ordering";

            ASSERT_EQ(g.st, FactorStatus::Success);
            EXPECT_EQ(g.ifac.num_negative, ref.ifac.num_negative);
            EXPECT_EQ(g.ifac.num_zero, ref.ifac.num_zero);
            EXPECT_EQ(g.ifac.num_positive, ref.ifac.num_positive);
            double err = 0.0;
            for (double v : g.x) err = std::max(err, std::abs(v - 1.0));
            EXPECT_LT(err, 1e-6) << "threads " << threads;

            // Band below or above the matrix: the trial runs as with the gate off.
            expect_same(ref, run(A, gate_on(off, 0.0, std::nextafter(flr, 0.0))), "band below");
            expect_same(ref, run(A, gate_on(off, std::nextafter(flr, kInf), kInf)), "band above");
        }
    }
}

// The diagonal verdict and its partial scale are kept whatever the band
// (the gate only skips the searches of a non-diagonal trial).
TEST(SkipTrialGate, DiagonalTrialIsKept) {
    const CscLower A = diagonal_kkt(10000, 3);
    for (int threads : {1, 4}) {
        const Control off = ipopt_control(threads);
        const RunResult ref = run(A, off);
        ASSERT_EQ(ref.ia.matching_trial, MatchingTrial::Diagonal);
        const RunResult g = run(A, gate_on(off, 0.0, kInf));
        expect_same(ref, g, "diagonal");
        EXPECT_EQ(g.ia.matching_gate_flops_per_row, 0.0);
        EXPECT_TRUE(g.ak->matching_scale_partial);
        EXPECT_FALSE(g.ak->matching_scale.empty());
    }
}

// Control::weigh_blocked_pivots: a METIS ordering cheaper than AMD's that
// blocks few columns spares the matching trial, at every thread count.
TEST(SkipTrialGate, ACheaperMetisOrderingSparesTheTrial) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_METIS();
    const CscLower A = multicommodity_kkt(24, 12);
    Control c = gate_on(ipopt_control(1), kInf, kInf);  // skips nothing by itself
    c.ordering = OrderingMethod::AutoParallel;
    c.expected_refactors = 25;
    Info amd_info, trial;
    Solver solver;
    Control amd = c;
    amd.ordering = OrderingMethod::AMD;
    ASSERT_NE(solver.analyse(A, amd, amd_info), nullptr);
    ASSERT_NE(solver.analyse(A, c, trial), nullptr);
    ASSERT_NE(trial.matching_trial, MatchingTrial::None) << "no trial to spare";
    c.weigh_blocked_pivots = true;
    std::vector<Int> order;
    for (const int threads : {1, 4}) {
        c.num_threads = threads;
        c.deterministic = threads > 1;
        Info info;
        const auto ak = solver.analyse(A, c, info);
        ASSERT_NE(ak, nullptr);
        EXPECT_EQ(info.ordering_used, static_cast<int>(OrderingMethod::METIS)) << threads;
        EXPECT_EQ(info.matching_trial, MatchingTrial::None) << threads;
        EXPECT_TRUE(info.matching_trial_skipped) << threads;
        EXPECT_LT(info.predicted_flops, amd_info.predicted_flops) << threads;
        if (threads == 1) order = ak->perm;
        EXPECT_EQ(ak->perm, order) << threads;
        const RunResult r = run(A, c);
        ASSERT_EQ(r.st, FactorStatus::Success);
        for (const double x : r.x) ASSERT_NEAR(x, 1.0, 1e-6) << threads;
    }
    // Without the gate the trial runs, whatever the thread count.
    c.skip_trial_gate = false;
    for (const int threads : {1, 4}) {
        c.num_threads = threads;
        c.deterministic = true;
        Info info;
        const auto ak = solver.analyse(A, c, info);
        ASSERT_NE(ak, nullptr);
        EXPECT_NE(info.matching_trial, MatchingTrial::None) << threads;
        EXPECT_FALSE(info.matching_trial_skipped) << threads;
        if (threads == 1) order = ak->perm;
        EXPECT_EQ(ak->perm, order) << threads;
    }
}

// The safety net: a badly scaled KKT (D_i = 10^U(-6, 6)) whose skipped
// trial leaves the base AMD ordering unscaled, so even at u = 1e-8 its
// delays inflate the front work past the rescue's ratio (86x on the Smf
// rule's tree; the trial's matching ordering and scale factor it with no
// delay). Without the net (ratio < 0) nothing stops it;
// with it the try stops and is redone with the matching scaling of the
// values: one rescue, far fewer delays, the KKT inertia, an accurate solve.
// A later factorization of the same values reuses the kept scale.
TEST(SkipTrialGate, SafetyNetRescuesASkippedTrialThatNeededMatching) {
    SMF_NEEDS_AMD();
    const CscLower A = scaled_kkt(100, 1500, 4.0, 6.0, -0.1);
    const Int nx = 100 * 100, m = 1500;
    Control base = ipopt_control(1);
    base.amalgamation = Amalgamation::Smf;  // as test_scale_on_delay.cpp: narrower fronts, larger ratios
    Control on = gate_on(base, 0.0, kInf);
    Control bare = on;
    bare.skip_trial_rescue_ratio = -1.0;

    const RunResult ref = run(A, base);
    std::printf("[SkipTrialGate] trial: %d delays, front work %.3g\n", ref.ifac.delayed_pivots,
                ref.ifac.front_work);
    const RunResult b = run(A, bare);
    ASSERT_TRUE(b.ia.matching_trial_skipped);
    const double free_work = delay_free_front_work(*b.ak);
    const double ratio = b.ifac.front_work / free_work;
    std::printf("[SkipTrialGate] skipped, no net: %d delays, work ratio %.1f\n", b.ifac.delayed_pivots, ratio);
    ASSERT_GT(ratio, on.skip_trial_rescue_ratio) << "premise: the skip lets the delays cascade";
    EXPECT_EQ(b.ifac.delay_rescales, 0);
    EXPECT_EQ(b.ifac.skip_trial_rescues, 0);

    Solver s;
    Info ia, i1, i2;
    auto ak = s.analyse(A, on, ia);
    ASSERT_NE(ak, nullptr);
    ASSERT_TRUE(ia.matching_trial_skipped);
    FactorKeep fk;
    ASSERT_EQ(s.factor(*ak, on, i1, fk), FactorStatus::Success);
    std::printf("[SkipTrialGate] skipped, net: %d delays, rescues %d\n", i1.delayed_pivots, i1.skip_trial_rescues);
    EXPECT_EQ(i1.delay_rescales, 1);
    EXPECT_EQ(i1.skip_trial_rescues, 1);
    EXPECT_EQ(i1.delay_stops, 1);
    EXPECT_EQ(i1.delay_early_stops, 0) << "the gate's rescue has no early stop";
    EXPECT_EQ(i1.scaling_used, static_cast<int>(ScalingMethod::Matching));
    EXPECT_LT(i1.delayed_pivots, b.ifac.delayed_pivots / 4);
    EXPECT_EQ(i1.num_positive, nx);
    EXPECT_EQ(i1.num_negative, m);
    EXPECT_EQ(i1.num_zero, 0);
    std::vector<double> b1 = rhs_ones(A), x = b1;
    Info si;
    ASSERT_EQ(s.solve(fk, on, si, x.data(), static_cast<int>(A.n)), 0);
    // As accurate as the trial's factor (both unrefined; the scaling spans
    // 24 orders of magnitude).
    const auto val = smf::bench::validate(A, b1, x, 1);
    const auto val_ref = smf::bench::validate(A, b1, ref.x, 1);
    std::printf("[SkipTrialGate] eta_inf %.3g omega %.3g (trial: %.3g, %.3g)\n", val.eta_inf, val.omega,
                val_ref.eta_inf, val_ref.omega);
    EXPECT_LE(val.eta_inf, 1e-10);
    EXPECT_LE(val.omega, 10.0 * val_ref.omega);

    // The next factorization starts from the kept scale: no new rescue.
    ASSERT_EQ(s.factor(*ak, on, i2, fk), FactorStatus::Success);
    EXPECT_EQ(i2.delay_rescales, 0);
    EXPECT_EQ(i2.skip_trial_rescues, 0);
    EXPECT_EQ(i2.scaling_used, static_cast<int>(ScalingMethod::Matching));
    EXPECT_EQ(i2.delayed_pivots, i1.delayed_pivots);

    // Not armed without a skip: the same matrix with the gate off never
    // rescues at u = 1e-8 (scale_on_delay_armed needs u >= 1e-6).
    EXPECT_EQ(ref.ifac.delay_rescales, 0);
    EXPECT_EQ(ref.ifac.skip_trial_rescues, 0);
    // Nor under ScalingMethod::None (the IPOPT plugin's MA97 scaling 0).
    Control none = on;
    none.scaling = ScalingMethod::None;
    const RunResult nn = run(A, none);
    EXPECT_TRUE(nn.ia.matching_trial_skipped);
    EXPECT_EQ(nn.ifac.delay_rescales, 0);
    EXPECT_EQ(nn.ifac.skip_trial_rescues, 0);
}

// The gate decides on AMD's ordering, the same at every thread count, and
// the rescue's decision is the finished count's: in deterministic mode the
// skip, the gate's flops per row, the ordering, the rescue and the solution
// are identical at 1, 2 and 4 threads, AutoSerial and AutoParallel.
TEST(SkipTrialGate, DeterministicAcrossThreadCounts) {
    SMF_NEEDS_AMD();
    // The last one fires the safety net (SafetyNetRescuesASkippedTrialThatNeededMatching).
    const std::vector<CscLower> mats = {opf_like_kkt(10000, 1000, 7), opf_like_kkt(6000, 5000, 7),
                                        scaled_kkt(100, 1500, 4.0, 6.0, -0.1)};
    for (const CscLower &A : mats) {
        for (OrderingMethod ord : {OrderingMethod::AutoSerial, OrderingMethod::AutoParallel}) {
            RunResult first;
            bool have = false;
            for (int threads : {1, 2, 4}) {
                Control c = gate_on(ipopt_control(threads), 0.0, kInf);
                c.ordering = ord;
                c.amalgamation = Amalgamation::Smf;
                c.deterministic = true;
                RunResult r = run(A, c);
                ASSERT_NE(r.ak, nullptr);
                EXPECT_TRUE(r.ia.matching_trial_skipped) << "threads " << threads;
                if (!have) {
                    first = std::move(r);
                    have = true;
                    continue;
                }
                EXPECT_EQ(r.ia.matching_gate_flops_per_row, first.ia.matching_gate_flops_per_row);
                EXPECT_EQ(r.ak->perm, first.ak->perm) << "threads " << threads;
                EXPECT_EQ(r.st, first.st);
                EXPECT_EQ(r.ifac.skip_trial_rescues, first.ifac.skip_trial_rescues) << "threads " << threads;
                EXPECT_EQ(r.ifac.delayed_pivots, first.ifac.delayed_pivots) << "threads " << threads;
                EXPECT_EQ(r.ifac.num_negative, first.ifac.num_negative);
                EXPECT_EQ(r.x, first.x) << "threads " << threads;
            }
        }
    }
}

// ---- Control::skip_trial_fallback ----

namespace {

// The default track (u = 0.01) with the fallback on.
Control fallback_control(int threads) {
    Control c = ipopt_control(threads);
    c.pivot_u = 0.01;
    c.skip_trial_gate = true;
    c.skip_trial_max_flops_per_row = kInf;
    c.skip_trial_fallback = true;
    return c;
}

// KKT of a control problem on a g x g grid, [M K; K 0]: a state and a
// constraint per grid point, K the 5-point operator (diagonal kdiag), M the
// weight h of the states. With h tiny neither block can be pivoted alone: a
// state and its constraint must be eliminated together, whatever the scaling.
CscLower control_kkt(int g, double kdiag, double h) {
    const Int nx = g * g;
    CscLower A;
    A.n = 2 * nx;
    A.col_ptr.push_back(0);
    for (Int j = 0; j < nx; ++j) {
        const Int x = j % g, y = j / g;
        const auto put = [&](Int i, double v) {
            A.row_idx.push_back(i);
            A.values.push_back(v);
        };
        put(j, h);
        if (y > 0) put(nx + j - g, -1.0);
        if (x > 0) put(nx + j - 1, -1.0);
        put(nx + j, kdiag);
        if (x + 1 < g) put(nx + j + 1, -1.0);
        if (y + 1 < g) put(nx + j + g, -1.0);
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    for (Int j = 0; j < nx; ++j) {
        A.row_idx.push_back(nx + j);
        A.values.push_back(0.0);
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// A with rows and columns `first`, first + step, ... scaled by d.
CscLower with_scaled_rows(CscLower A, Int first, Int step, double d) {
    const auto f = [&](Int i) { return i >= first && (i - first) % step == 0 ? d : 1.0; };
    for (Int j = 0; j < A.n; ++j)
        for (Int q = A.col_ptr[j]; q < A.col_ptr[j + 1]; ++q) A.values[q] *= f(A.row_idx[q]) * f(j);
    return A;
}

// opf_like_kkt with constraint row n_x + 1 made a copy of row n_x: singular.
CscLower repeated_constraint_kkt(int n_x, int m) {
    const CscLower K = opf_like_kkt(n_x, m, 7);
    CscLower A;
    A.n = K.n;
    A.col_ptr.push_back(0);
    for (Int j = 0; j < K.n; ++j) {
        for (Int q = K.col_ptr[j]; q < K.col_ptr[j + 1]; ++q) {
            const Int i = K.row_idx[q];
            if (i == n_x + 1 && j < n_x) continue;
            A.row_idx.push_back(i);
            A.values.push_back(K.values[q]);
            if (i == n_x && j < n_x) {
                A.row_idx.push_back(n_x + 1);
                A.values.push_back(K.values[q]);
            }
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// Where the decision of a factorization into fk is kept.
const SkipTrialFallback &fallback_of(const AnalysisKeep &ak, const FactorKeep &fk, const Control &c) {
    return deterministic_mode(c) ? *fk.skip_fallback : *ak.skip_fallback;
}

double omega_of(const CscLower &A, const std::vector<double> &x) {
    return smf::bench::validate(A, rhs_ones(A), x, 1).omega;
}

} // namespace

TEST(SkipTrialFallback, OnlyWhereItCanRun) {
    SMF_NEEDS_AMD();
    Control c = fallback_control(1);
    EXPECT_TRUE(skip_trial_fallback_possible(c));
    const CscLower A = opf_like_kkt(10000, 1000, 7);
    EXPECT_TRUE(run(A, c).ia.matching_trial_skipped);

    std::vector<Control> no(6, c);
    no[0].scaling = ScalingMethod::None;  // the IPOPT plugin's
    no[1].pivoting = Pivoting::Static;
    no[2].static_pivot_tol = 1e-8;
    no[3].max_negative_pivots = 5000;
    no[4].scale_on_delay_ratio = -1.0;
    no[5].skip_trial_fallback = false;
    for (std::size_t k = 0; k < no.size(); ++k) {
        EXPECT_FALSE(skip_trial_fallback_possible(no[k])) << k;
        Info ia;
        Solver s;
        const auto ak = s.analyse(A, no[k], ia);
        ASSERT_NE(ak, nullptr);
        EXPECT_FALSE(ia.matching_trial_skipped) << k;
        EXPECT_NE(ia.matching_trial, MatchingTrial::None) << k;
    }
    // IpmSession keeps its own analysis: never there.
    IpmSession ses;
    ASSERT_EQ(ses.analyse(A, A.values, c, IpmControl{}), ErrorCode::Success);
    (void)ses.factor(A.values);
    ASSERT_NE(ses.analysis_keep(), nullptr);
    EXPECT_FALSE(ses.analysis_keep()->matching_trial_skipped);
}

// A factorization under a Control that cannot run the fallback, on a skip
// that only the fallback allowed: the trial runs first, and the result is
// that of an analysis that had not skipped it.
TEST(SkipTrialFallback, AFactorizationThatCannotFallBackGetsTheTrial) {
    SMF_NEEDS_AMD();
    const CscLower cascade = control_kkt(80, 4.1, 1e-9);
    const CscLower zeros = with_scaled_rows(opf_like_kkt(10000, 1000, 7), 0, 500, 1e-11);
    for (const CscLower *A : {&cascade, &zeros}) {
        const Control on = fallback_control(1);
        Control gate_off = on;
        gate_off.skip_trial_gate = false;
        std::vector<Control> no(6, on);
        no[0].scaling = ScalingMethod::Matching;
        no[1].pivoting = Pivoting::Static;
        no[2].static_pivot_tol = 1e-8;
        no[3].max_negative_pivots = A->n;
        no[4].scale_on_delay_ratio = -1.0;
        no[5].skip_trial_fallback = false;
        Solver s;
        Info ir;
        const auto ref = s.analyse(*A, gate_off, ir);
        ASSERT_NE(ref, nullptr);
        const RunResult alone = run(*A, on);
        for (std::size_t k = 0; k < no.size(); ++k) {
            Info ia, i1, i2, i3, j1;
            const auto ak = s.analyse(*A, on, ia);
            ASSERT_NE(ak, nullptr);
            ASSERT_TRUE(ia.matching_trial_skipped);
            EXPECT_TRUE(ak->skip_fallback->owed);
            FactorKeep f1, f2, g1;
            const FactorStatus want = s.factor(*ref, no[k], j1, g1);
            EXPECT_EQ(s.factor(*ak, no[k], i1, f1), want) << k;
            EXPECT_EQ(i1.skip_trial_fallbacks, 1) << k;
            EXPECT_EQ(i1.ordering_used, ir.ordering_used) << k;
            EXPECT_EQ(i1.num_negative, j1.num_negative) << k;
            EXPECT_EQ(i1.num_zero, j1.num_zero) << k;
            EXPECT_EQ(i1.delayed_pivots, j1.delayed_pivots) << k;
            EXPECT_EQ(factor_by_steps(f1), factor_by_steps(g1)) << k;
            // Once per analysis; a factorization that can fall back takes it too.
            // Deterministic mode: once per FactorKeep, and another one decides
            // for itself, as if it were the analysis' first.
            EXPECT_EQ(s.factor(*ak, on, i2, f2), FactorStatus::Success) << k;
            EXPECT_EQ(i2.skip_trial_fallbacks, deterministic_mode(on) ? alone.ifac.skip_trial_fallbacks : 0) << k;
            EXPECT_EQ(i2.num_zero, 0) << k;
            if (deterministic_mode(on)) {
                EXPECT_EQ(factor_by_steps(f2), factor_by_steps(alone.fk)) << k;
            }
            EXPECT_EQ(s.factor(*ak, on, i3, f1), FactorStatus::Success) << k;
            EXPECT_EQ(i3.skip_trial_fallbacks, 0) << k;
        }
    }
    // A skip the plain gate makes too: nothing is owed.
    Control ipopt = fallback_control(1);
    ipopt.pivot_u = 1e-8;
    ipopt.skip_trial_min_flops_per_row = 0.0;
    Solver s;
    Info ia, i1;
    const auto ak = s.analyse(cascade, ipopt, ia);
    ASSERT_NE(ak, nullptr);
    ASSERT_TRUE(ia.matching_trial_skipped);
    EXPECT_FALSE(ak->skip_fallback->owed);
    ipopt.skip_trial_fallback = false;
    FactorKeep f1;
    (void)s.factor(*ak, ipopt, i1, f1);
    EXPECT_EQ(i1.skip_trial_fallbacks, 0);
}

// A skip that stands: no rescue, no new analysis, the trial's inertia.
TEST(SkipTrialFallback, ASkipThatNeedsNothingStands) {
    SMF_NEEDS_AMD();
    const CscLower A = opf_like_kkt(10000, 1000, 7);
    for (int threads : {1, 4}) {
        const Control on = fallback_control(threads);
        Control off = on;
        off.skip_trial_gate = false;
        const RunResult ref = run(A, off), r = run(A, on);
        ASSERT_TRUE(r.ia.matching_trial_skipped);
        EXPECT_EQ(r.st, FactorStatus::Success);
        EXPECT_EQ(r.ifac.skip_trial_fallbacks, 0);
        EXPECT_EQ(r.ifac.delay_rescales, 0);
        EXPECT_EQ(r.fk.analysis, r.ak.get());
        EXPECT_FALSE(fallback_of(*r.ak, r.fk, on).decided);
        EXPECT_EQ(r.ifac.num_negative, ref.ifac.num_negative);
        EXPECT_LE(omega_of(A, r.x), 1e-10);
    }
}

// A delay cascade that the matching scaling does not cure: the first try and
// the rescaled factorization stop on their front work, the values are
// analysed again and the trial's ordering is used from then on, also by a
// factorization of other values into another FactorKeep.
TEST(SkipTrialFallback, CascadeFallsBackToTheTrialsOrdering) {
    SMF_NEEDS_AMD();
    const CscLower A = control_kkt(80, 4.1, 1e-9);
    for (int threads : {1, 4}) {
        const Control on = fallback_control(threads);
        Control off = on, bare = on;
        off.skip_trial_gate = false;
        bare.skip_trial_fallback_ratio = -1.0;
        const RunResult ref = run(A, off), b = run(A, bare);
        std::printf("[SkipTrialFallback] trial: %d delays, work %.3g; rescaled only: %d delays, work %.3g (%.1fx)\n",
                    ref.ifac.delayed_pivots, ref.ifac.front_work, b.ifac.delayed_pivots, b.ifac.front_work,
                    b.ifac.front_work / delay_free_front_work(*b.ak));
        ASSERT_EQ(ref.ia.ordering_used, static_cast<int>(OrderingMethod::Matching));
        ASSERT_GT(b.ifac.front_work, on.skip_trial_fallback_ratio * delay_free_front_work(*b.ak));

        const RunResult r = run(A, on);
        ASSERT_TRUE(r.ia.matching_trial_skipped);
        EXPECT_EQ(r.st, FactorStatus::Success);
        EXPECT_EQ(r.ifac.skip_trial_fallbacks, 1);
        EXPECT_EQ(r.ifac.ordering_used, static_cast<int>(OrderingMethod::Matching));
        ASSERT_NE(fallback_of(*r.ak, r.fk, on).analysis, nullptr);
        EXPECT_EQ(r.fk.analysis, fallback_of(*r.ak, r.fk, on).analysis.get());
        EXPECT_EQ(r.fk.analysis->perm, ref.ak->perm);
        EXPECT_EQ(r.ifac.delayed_pivots, ref.ifac.delayed_pivots);
        EXPECT_EQ(r.ifac.num_negative, ref.ifac.num_negative);
        EXPECT_EQ(r.ifac.num_zero, 0);
        EXPECT_EQ(factor_by_steps(r.fk), factor_by_steps(ref.fk));
        EXPECT_EQ(r.x, ref.x);
        EXPECT_GE(r.ifac.factor_seconds, r.ifac.delay_try_seconds + r.ifac.delay_matching_seconds);

        CscLower A2 = A;
        for (double &v : A2.values) v *= 1.5;
        Solver s;
        Info i2, si;
        FactorKeep fk2;
        NumericWorkspace ws;
        ASSERT_EQ(s.factor(*r.ak, std::span<const double>(A2.values), on, i2, fk2, ws), FactorStatus::Success);
        // Deterministic mode: each FactorKeep decides for itself.
        EXPECT_EQ(i2.skip_trial_fallbacks, deterministic_mode(on) ? 1 : 0);
        EXPECT_EQ(fk2.analysis == r.fk.analysis, !deterministic_mode(on));
        EXPECT_EQ(fk2.analysis->perm, r.fk.analysis->perm);
        EXPECT_EQ(s.factor(*r.ak, std::span<const double>(A2.values), on, i2, fk2, ws), FactorStatus::Success);
        EXPECT_EQ(i2.skip_trial_fallbacks, 0);
        EXPECT_EQ(i2.num_negative, ref.ifac.num_negative);
        std::vector<double> x = rhs_ones(A2);
        ASSERT_EQ(s.solve(fk2, on, si, x.data(), static_cast<int>(A.n)), 0);
        EXPECT_LE(omega_of(A2, x), 1e-8);
    }
}

// IpmControl::rescue_ordering. The IPOPT plugin's setting: no scaling, so the
// library's own rescues of a skipped trial never arm.
Control session_control() {
    Control c = ipopt_control(1);
    c.skip_trial_gate = true;
    c.skip_trial_max_pivot_u = 0.01;
    c.skip_trial_min_flops_per_row = 0.0;
    c.skip_trial_max_flops_per_row = kInf;
    c.pivot_u = 0.01;
    c.scaling = ScalingMethod::None;
    return c;
}

IpmControl reordering() {
    IpmControl ipm;
    ipm.rescue_ordering = true;
    return ipm;
}

// control_kkt's pattern with a dominant diagonal: nothing is delayed.
CscLower easy_control_kkt(const CscLower &A) {
    CscLower E = A;
    for (Int j = 0; j < A.n; ++j) E.values[E.col_ptr[j]] = j < A.n / 2 ? 10.0 : -10.0;
    return E;
}

void factor_and_check(IpmSession &s, const CscLower &A) {
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    EXPECT_EQ(s.info().num_negative, A.n / 2);
    EXPECT_EQ(s.info().num_zero, 0);
    EXPECT_EQ(s.factor_keep().analysis, s.analysis_keep());
    std::vector<double> x = rhs_ones(A);
    ASSERT_EQ(s.solve(x.data(), static_cast<int>(A.n), 1), 0);
    EXPECT_LE(omega_of(A, x), 1e-8);
}

// As IPOPT does it: a solve, and one more for the residual.
void solve_and_refine(IpmSession &s, const CscLower &A) {
    std::vector<double> r = rhs_ones(A), x = r;
    ASSERT_EQ(s.solve(x.data(), static_cast<int>(A.n), 1), 0);
    for (Int j = 0; j < A.n; ++j)
        for (Int q = A.col_ptr[j]; q < A.col_ptr[j + 1]; ++q) {
            const Int i = A.row_idx[q];
            r[static_cast<std::size_t>(i)] -= A.values[q] * x[static_cast<std::size_t>(j)];
            if (i != j) r[static_cast<std::size_t>(j)] -= A.values[q] * x[static_cast<std::size_t>(i)];
        }
    ASSERT_EQ(s.solve(r.data(), static_cast<int>(A.n), 1), 0);
}

// A cascade on the kept ordering: the next factorization has the matching
// ordering, and so have all later ones.
TEST(RescueOrdering, ACascadeGetsTheMatchingOrdering) {
    SMF_NEEDS_AMD();
    const CscLower A = control_kkt(80, 4.1, 1e-9);
    IpmSession off, s;
    ASSERT_EQ(off.analyse(A, {}, session_control(), IpmControl{}), ErrorCode::Success);
    ASSERT_EQ(s.analyse(A, {}, session_control(), reordering()), ErrorCode::Success);
    factor_and_check(off, A);
    factor_and_check(s, A);
    ASSERT_TRUE(s.analysis_keep()->matching_rejected);
    const double first_work = s.info().front_work;
    const int first_delays = s.info().delayed_pivots;
    EXPECT_EQ(first_work, off.info().front_work);
    ASSERT_GE(first_work, 4.0 * delay_free_front_work(*s.analysis_keep()));
    EXPECT_EQ(s.stats().orderings_tried, 0);

    factor_and_check(off, A);
    EXPECT_EQ(off.info().front_work, first_work);
    EXPECT_EQ(off.stats().orderings_tried, 0);
    factor_and_check(s, A);
    std::printf("[RescueOrdering] delays %d -> %d, work %.3g -> %.3g\n", first_delays, s.info().delayed_pivots,
                first_work, s.info().front_work);
    EXPECT_EQ(s.stats().orderings_tried, 1);
    EXPECT_EQ(s.stats().orderings_adopted, 1);
    EXPECT_EQ(s.stats().orderings_reverted, 0);
    EXPECT_EQ(s.info().ordering_used, static_cast<int>(OrderingMethod::Matching));
    EXPECT_FALSE(s.analysis_keep()->matching_rejected);
    EXPECT_LT(s.info().delayed_pivots, first_delays);
    EXPECT_LT(s.info().front_work, 0.5 * first_work);
    EXPECT_EQ(s.previous_analysis_keep(), nullptr);

    const AnalysisKeep *adopted = s.analysis_keep();
    for (int k = 0; k < 2; ++k) factor_and_check(s, A);
    EXPECT_EQ(s.analysis_keep(), adopted);
    EXPECT_EQ(s.stats().orderings_tried, 1);

    // A new history on this analysis keeps the ordering.
    ASSERT_TRUE(s.restart(session_control()));
    factor_and_check(s, A);
    EXPECT_EQ(s.analysis_keep(), adopted);
    EXPECT_EQ(s.stats().orderings_tried, 0);
}

// The adopted ordering has each state next to its constraint, and IPOPT's
// threshold takes the state's diagonal, 4e4 times smaller, alone. The search
// for better pivots stays on there although the caller refines its solves.
TEST(RescueOrdering, TheAdoptedOrderingKeepsThePivotSearch) {
    SMF_NEEDS_AMD();
    const CscLower A = control_kkt(80, 4.1, 1e-9), B = control_kkt(80, 4.1, 1e-4);
    Control c = session_control();
    c.pivot_u = 1e-8;
    Control never = c;
    never.pivot_search_growth = 0.0;
    IpmControl on_demand = reordering();
    on_demand.search_on_demand = true;
    IpmSession s, always, off;
    ASSERT_EQ(s.analyse(A, {}, c, on_demand), ErrorCode::Success);
    ASSERT_EQ(always.analyse(A, {}, c, reordering()), ErrorCode::Success);
    ASSERT_EQ(off.analyse(A, {}, never, on_demand), ErrorCode::Success);
    const auto run = [&](int k, const CscLower &K) {
        for (IpmSession *t : {&s, &always, &off}) {
            ASSERT_EQ(t->factor(K.values), IpmFactorStatus::Ok);
            EXPECT_EQ(t->info().num_negative, K.n / 2);
            solve_and_refine(*t, K);
        }
        EXPECT_EQ(s.stats().searched, k);
        EXPECT_EQ(off.stats().searched, 0); // switched off stays off
        const std::vector<double> with = factor_by_steps(always.factor_keep());
        EXPECT_EQ(factor_by_steps(s.factor_keep()), with) << k;
        if (&K == &B) {
            EXPECT_NE(factor_by_steps(off.factor_keep()), with) << k; // there are weak pivots
        }
    };
    run(1, A);
    for (int k = 2; k <= 8; ++k) run(k, B);
    for (IpmSession *t : {&s, &always, &off}) {
        ASSERT_EQ(t->stats().orderings_adopted, 1);
        ASSERT_EQ(t->stats().orderings_reverted, 0);
        ASSERT_EQ(t->info().ordering_used, static_cast<int>(OrderingMethod::Matching));
    }
    // A new history on this analysis, as from the plugin's cache.
    for (IpmSession *t : {&s, &always, &off}) ASSERT_TRUE(t->restart(t == &off ? never : c));
    for (int k = 1; k <= 6; ++k) run(k, B);
    // A new analysis, and nothing is delayed: only the first factorizations
    // search.
    const CscLower easy = easy_control_kkt(A);
    ASSERT_EQ(s.analyse(easy, {}, c, on_demand), ErrorCode::Success);
    for (int k = 0; k < 6; ++k) {
        ASSERT_EQ(s.factor(easy.values), IpmFactorStatus::Ok);
        solve_and_refine(s, easy);
    }
    EXPECT_EQ(s.stats().orderings_tried, 0);
    EXPECT_EQ(s.stats().searched, 2);
}

// The matching ordering from the start: nothing was adopted, the search ends.
TEST(RescueOrdering, TheAnalysisOwnMatchingOrderingDoesNotKeepThePivotSearch) {
    SMF_NEEDS_AMD();
    const CscLower B = control_kkt(80, 4.1, 1e-4);
    Control c = session_control();
    c.pivot_u = 1e-8;
    c.ordering = OrderingMethod::Matching;
    IpmControl ipm = reordering();
    ipm.search_on_demand = true;
    IpmSession s;
    ASSERT_EQ(s.analyse(B, {}, c, ipm), ErrorCode::Success);
    for (int k = 0; k < 6; ++k) {
        ASSERT_EQ(s.factor(B.values), IpmFactorStatus::Ok);
        ASSERT_EQ(s.info().ordering_used, static_cast<int>(OrderingMethod::Matching));
        solve_and_refine(s, B);
    }
    EXPECT_EQ(s.stats().searched, 2);
}

// Dearer than what was done so far: the kept ordering stays, and the same
// average does not pay for another analysis.
TEST(RescueOrdering, ADearerOrderingIsRejectedOnce) {
    SMF_NEEDS_AMD();
    const CscLower A = control_kkt(80, 4.1, 1e-9);
    IpmControl ipm = reordering();
    ipm.rescue_ordering_flops = 1e-3;
    IpmSession s;
    ASSERT_EQ(s.analyse(A, {}, session_control(), ipm), ErrorCode::Success);
    factor_and_check(s, A);
    const AnalysisKeep *kept = s.analysis_keep();
    for (int k = 0; k < 3; ++k) {
        factor_and_check(s, A);
        EXPECT_EQ(s.analysis_keep(), kept);
        EXPECT_EQ(s.stats().orderings_tried, 1);
        EXPECT_EQ(s.stats().orderings_adopted, 0);
    }
}

// One cascade after many cheap factorizations: no analysis is paid for. The
// cheap ones are the same factor as without the feature.
TEST(RescueOrdering, AShortCascadeChangesNothing) {
    SMF_NEEDS_AMD();
    const CscLower A = control_kkt(80, 4.1, 1e-9), easy = easy_control_kkt(A);
    // Analysed on A: on the easy values the matching is diagonal, and the
    // ordering question does not arise.
    IpmSession off, s;
    ASSERT_EQ(off.analyse(A, A.values, session_control(), IpmControl{}), ErrorCode::Success);
    ASSERT_EQ(s.analyse(A, A.values, session_control(), reordering()), ErrorCode::Success);
    ASSERT_TRUE(s.analysis_keep()->matching_rejected);
    ASSERT_EQ(s.factor(easy.values), IpmFactorStatus::Ok);
    const double cheap = s.info().actual_flops;
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    ASSERT_GE(s.info().front_work, 4.0 * delay_free_front_work(*s.analysis_keep()));
    const int enough = 1 + static_cast<int>(s.info().actual_flops / cheap);
    ASSERT_EQ(s.analyse(A, A.values, session_control(), reordering()), ErrorCode::Success);
    for (int k = 0; k <= enough + 1; ++k) {
        const CscLower &B = k == enough ? A : easy;
        ASSERT_EQ(off.factor(B.values), IpmFactorStatus::Ok);
        ASSERT_EQ(s.factor(B.values), IpmFactorStatus::Ok);
        EXPECT_EQ(s.info().delayed_pivots, off.info().delayed_pivots);
        EXPECT_EQ(factor_by_steps(s.factor_keep()), factor_by_steps(off.factor_keep()));
    }
    EXPECT_EQ(s.stats().orderings_tried, 0);
}

// The adopted ordering delays more than the one it replaced did: back, for
// good, and the pivot search with it to the factorizations that need it.
TEST(RescueOrdering, RevertsWhenDelaysGrow) {
    SMF_NEEDS_AMD();
    // Without scaling this delays on any ordering; with a dominant diagonal
    // nothing does.
    const Int nx = 100 * 100, m = 2000;
    const CscLower A = scaled_kkt(100, m, 4.1, 3.0, -1e-3);
    CscLower easy = A;
    for (Int j = 0; j < A.n; ++j)
        for (Int q = A.col_ptr[j]; q < A.col_ptr[j + 1]; ++q)
            easy.values[q] = A.row_idx[q] != j ? 0.01 : j < nx ? 10.0 : -10.0;
    // Any factorization asks for the matching ordering, whatever it costs.
    IpmControl ipm = reordering();
    ipm.rescue_ordering_work = 0.0;
    ipm.rescue_ordering_mean = 0.0;
    ipm.rescue_ordering_flops = kInf;
    ipm.search_on_demand = true;
    IpmSession s;
    ASSERT_EQ(s.analyse(A, A.values, session_control(), ipm), ErrorCode::Success);
    ASSERT_TRUE(s.analysis_keep()->matching_rejected);
    ASSERT_EQ(s.factor(easy.values), IpmFactorStatus::Ok);
    const AnalysisKeep *kept = s.analysis_keep();
    ASSERT_EQ(s.info().delayed_pivots, 0);
    solve_and_refine(s, easy);

    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    EXPECT_EQ(s.info().num_negative, m);
    ASSERT_GT(s.info().delayed_pivots, 0);
    EXPECT_EQ(s.info().ordering_used, static_cast<int>(OrderingMethod::Matching));
    EXPECT_NE(s.analysis_keep(), kept);
    EXPECT_EQ(s.previous_analysis_keep(), kept);
    EXPECT_EQ(s.stats().orderings_adopted, 1);
    EXPECT_EQ(s.stats().orderings_reverted, 1);
    // The factor that was judged still solves.
    solve_and_refine(s, A);

    for (const CscLower *B : std::initializer_list<const CscLower *>{&easy, &A, &easy}) {
        ASSERT_EQ(s.factor(B->values), IpmFactorStatus::Ok);
        EXPECT_EQ(s.info().num_negative, m);
        EXPECT_EQ(s.analysis_keep(), kept);
        EXPECT_EQ(s.factor_keep().analysis, kept);
        solve_and_refine(s, *B);
    }
    EXPECT_EQ(s.stats().searched, 2);
    EXPECT_EQ(s.stats().orderings_tried, 1);
    EXPECT_EQ(s.stats().orderings_reverted, 1);
    EXPECT_EQ(s.stats().reanalyses_reverted, 0);
}

// The new analysis is of the factored values when they are not the analysed
// ones; its scale is then not taken for the analysed values' own.
TEST(SkipTrialFallback, FallsBackOnLaterValues) {
    SMF_NEEDS_AMD();
    const CscLower A = control_kkt(80, 4.1, 1e-9);
    CscLower easy = A;
    for (Int j = 0; j < A.n; ++j) easy.values[easy.col_ptr[j]] = j < A.n / 2 ? 10.0 : -1e-9;
    const Control on = fallback_control(1);
    Solver s;
    Info ia, i1, i2, si;
    const auto ak = s.analyse(easy, on, ia);
    ASSERT_NE(ak, nullptr);
    ASSERT_TRUE(ia.matching_trial_skipped);
    FactorKeep fk;
    NumericWorkspace ws;
    ASSERT_EQ(s.factor(*ak, std::span<const double>(A.values), on, i1, fk, ws), FactorStatus::Success);
    EXPECT_EQ(i1.skip_trial_fallbacks, 1);
    ASSERT_NE(fallback_of(*ak, fk, on).analysis, nullptr);
    EXPECT_TRUE(fallback_of(*ak, fk, on).analysis->matching_scale_partial);
    EXPECT_EQ(i1.num_negative, A.n / 2);
    std::vector<double> x = rhs_ones(A);
    ASSERT_EQ(s.solve(fk, on, si, x.data(), static_cast<int>(A.n)), 0);
    EXPECT_LE(omega_of(A, x), 1e-8);
    // The analysed values, through the overload that reads them from the keep.
    ASSERT_EQ(s.factor(*ak, on, i2, fk), FactorStatus::Success);
    x = rhs_ones(easy);
    ASSERT_EQ(s.solve(fk, on, si, x.data(), static_cast<int>(A.n)), 0);
    EXPECT_LE(omega_of(easy, x), 1e-8);
}

// Zero pivots that only the missing scaling makes: rows small enough that
// their pivots fall below Control::small_pivot.
TEST(SkipTrialFallback, FalseZeroPivotsAreRedone) {
    SMF_NEEDS_AMD();
    const CscLower A = with_scaled_rows(opf_like_kkt(10000, 1000, 7), 0, 500, 1e-11);
    const Int m = 1000;
    for (double u : {0.01, 1e-8}) {
        Control on = fallback_control(1);
        on.pivot_u = u;
        Control bare = on;
        bare.skip_trial_fallback = false;
        bare.skip_trial_max_pivot_u = 1.0;
        bare.skip_trial_min_flops_per_row = 0.0;
        const RunResult b = run(A, bare);
        ASSERT_TRUE(b.ia.matching_trial_skipped);
        ASSERT_EQ(b.st, FactorStatus::Singular) << "premise: zero pivots without the fallback, u = " << u;
        ASSERT_EQ(b.ifac.delay_rescales, 0);
        const RunResult r = run(A, on);
        ASSERT_TRUE(r.ia.matching_trial_skipped);
        EXPECT_EQ(r.st, FactorStatus::Success) << u;
        EXPECT_EQ(r.ifac.num_zero, 0);
        EXPECT_EQ(r.ifac.num_negative, m);
        EXPECT_EQ(r.ifac.delay_rescales, 1);
        EXPECT_EQ(r.ifac.skip_trial_fallbacks, 0);
        // Another FactorKeep of the same analysis gets the check too.
        Solver s;
        Info i2;
        FactorKeep fk2;
        EXPECT_EQ(s.factor(*r.ak, on, i2, fk2), FactorStatus::Success) << u;
        EXPECT_EQ(i2.num_negative, m);
        EXPECT_LE(smf::bench::validate(A, rhs_ones(A), r.x, 1).eta_inf, 1e-10);
    }
}

// A singular matrix stays singular, with the trial's inertia, and pays for
// the check once: also where the trial has already kept the base ordering.
TEST(SkipTrialFallback, ASingularMatrixIsCheckedOnce) {
    SMF_NEEDS_AMD();
    const CscLower A = repeated_constraint_kkt(10000, 1000);
    const Control on = fallback_control(1);
    Control off = on;
    off.skip_trial_gate = false;
    const RunResult ref = run(A, off);
    ASSERT_EQ(ref.st, FactorStatus::Singular);
    RunResult r = run(A, on);
    ASSERT_TRUE(r.ia.matching_trial_skipped);
    EXPECT_EQ(r.st, FactorStatus::Singular);
    EXPECT_EQ(r.ifac.num_zero, ref.ifac.num_zero);
    EXPECT_EQ(r.ifac.num_negative, ref.ifac.num_negative);
    EXPECT_EQ(r.ifac.skip_trial_fallbacks, 1);
    EXPECT_TRUE(fallback_of(*r.ak, r.fk, on).decided);
    if (deterministic_mode(on)) return;  // an SMF_DETERMINISTIC build: no state in the analysis

    Solver s;
    Info ia;
    const auto ak = s.analyse(A, on, ia);
    ASSERT_NE(ak, nullptr);
    ASSERT_TRUE(ia.matching_trial_skipped);
    ak->skip_fallback->decided = true;
    for (int k = 0; k < 2; ++k) {
        Info i;
        FactorKeep fk;
        EXPECT_EQ(s.factor(*ak, on, i, fk), FactorStatus::Singular) << k;
        EXPECT_EQ(i.num_zero, ref.ifac.num_zero) << k;
        EXPECT_EQ(i.num_negative, ref.ifac.num_negative) << k;
        EXPECT_EQ(i.skip_trial_fallbacks, 0) << k;
        EXPECT_EQ(i.delay_rescales, k == 0 ? 1 : 0) << k;
        EXPECT_EQ(ak->skip_fallback->confirmed_zeros, ref.ifac.num_zero) << k;
    }
}

// Confirmed zero pivots are those of the confirmed values: other values of
// the same analysis with as many false ones are checked again.
TEST(SkipTrialFallback, ConfirmedZerosBelongToTheirValues) {
    SMF_NEEDS_AMD();
    const CscLower A = repeated_constraint_kkt(10000, 1000);
    const Control on = fallback_control(1);
    if (deterministic_mode(on)) return;
    Solver s;
    Info ia, i1, i2;
    const auto ak = s.analyse(A, on, ia);
    ASSERT_NE(ak, nullptr);
    ASSERT_TRUE(ia.matching_trial_skipped);
    ak->skip_fallback->decided = true;
    NumericWorkspace ws;
    FactorKeep f1, f2;
    ASSERT_EQ(s.factor(*ak, on, i1, f1), FactorStatus::Singular);
    ASSERT_EQ(i1.num_zero, 1);
    ASSERT_EQ(ak->skip_fallback->confirmed_zeros, 1);

    // The repeated constraint made independent, and row 0 scaled down.
    CscLower B = A;
    bool changed = false;
    for (Int j = 0; j < 10000 && !changed; ++j)
        for (Int q = B.col_ptr[j]; q < B.col_ptr[j + 1]; ++q)
            if (B.row_idx[q] == 10001) {
                B.values[q] *= 3.0;
                changed = true;
                break;
            }
    ASSERT_TRUE(changed);
    B = with_scaled_rows(std::move(B), 0, B.n, 1e-11);
    Control bare = on;
    bare.skip_trial_fallback = false;  // decided: goes without the check
    Info ib;
    FactorKeep fb;
    ASSERT_EQ(s.factor(*ak, std::span<const double>(B.values), bare, ib, fb, ws), FactorStatus::Singular);
    ASSERT_EQ(ib.num_zero, 1) << "premise: as many false zero pivots as confirmed ones";
    EXPECT_EQ(s.factor(*ak, std::span<const double>(B.values), on, i2, f2, ws), FactorStatus::Success);
    EXPECT_EQ(i2.num_zero, 0);
    EXPECT_EQ(i2.num_negative, 1000);
}

// A trial that keeps the base ordering: the stopped factorization is run to
// the end, with the exact matching's scale if the trial has one (search
// budget -1), else the rescue's (budget 0: rejected on the initial matching).
TEST(SkipTrialFallback, ARejectingTrialKeepsTheBaseOrdering) {
    SMF_NEEDS_AMD();
    const CscLower A = opf_like_kkt(6000, 5000, 7);
    for (double budget : {-1.0, 0.0}) {
        std::vector<double> x1;
        for (int threads : {1, 2, 4}) {
            Control on = fallback_control(threads);
            on.deterministic = true;
            on.matching_search_budget = budget;
            Control off = on;
            off.skip_trial_gate = false;
            const RunResult ref = run(A, off);
            ASSERT_EQ(ref.ia.matching_trial, budget < 0.0 ? MatchingTrial::Exact : MatchingTrial::RejectedInitial);
            ASSERT_TRUE(ref.ak->matching_rejected);
            on.scale_on_delay_ratio = 1e-3;  // both limits trip at once
            on.skip_trial_fallback_ratio = 1e-3;
            const RunResult r = run(A, on);
            ASSERT_TRUE(r.ia.matching_trial_skipped);
            EXPECT_EQ(r.st, FactorStatus::Success);
            EXPECT_EQ(r.ifac.skip_trial_fallbacks, 1);
            EXPECT_TRUE(fallback_of(*r.ak, r.fk, on).decided);
            EXPECT_EQ(fallback_of(*r.ak, r.fk, on).analysis, nullptr);
            EXPECT_EQ(r.fk.analysis, r.ak.get());
            EXPECT_EQ(r.ifac.scaling_used, static_cast<int>(ScalingMethod::Matching));
            EXPECT_EQ(r.ifac.num_negative, ref.ifac.num_negative);
            EXPECT_EQ(r.ifac.num_zero, 0);
            EXPECT_GE(r.ifac.factor_seconds, r.ifac.delay_try_seconds + r.ifac.delay_matching_seconds);
            EXPECT_LE(omega_of(A, r.x), 1e-8);
            if (threads == 1)
                x1 = r.x;
            else
                EXPECT_EQ(r.x, x1) << threads;
        }
    }
}

// Two threads that factor one analysis share what the first fallback finds.
TEST(SkipTrialFallback, ConcurrentFactorizationsOfOneAnalysis) {
    SMF_NEEDS_AMD();
    const CscLower A = control_kkt(80, 4.1, 1e-9);
    const Control on = fallback_control(1);
    if (deterministic_mode(on)) return;
    Solver s;
    Info ia;
    const auto ak = s.analyse(A, on, ia);
    ASSERT_NE(ak, nullptr);
    Info inf[2];
    FactorKeep fk[2];
    FactorStatus st[2];
    {
        std::vector<std::thread> th;
        for (int t = 0; t < 2; ++t)
            th.emplace_back([&, t] { st[t] = Solver().factor(*ak, on, inf[t], fk[t]); });
        for (auto &t : th) t.join();
    }
    EXPECT_EQ(inf[0].skip_trial_fallbacks + inf[1].skip_trial_fallbacks, 1);
    for (int t = 0; t < 2; ++t) {
        EXPECT_EQ(st[t], FactorStatus::Success);
        EXPECT_EQ(fk[t].analysis, ak->skip_fallback->analysis.get());
        EXPECT_EQ(inf[t].num_negative, A.n / 2);
    }
}

// Two threads that factor one analysis with different values: correct in any
// order; in deterministic mode also bitwise what each gives alone.
TEST(SkipTrialFallback, ConcurrentFactorizationsOfDifferentValues) {
    const CscLower hard = control_kkt(80, 4.1, 1e-9);
    CscLower easy = hard;
    for (Int j = 0; j < hard.n; ++j) easy.values[easy.col_ptr[j]] = j < hard.n / 2 ? 10.0 : -1e-9;
    const CscLower *const mats[2] = {&hard, &easy};
    for (bool det : {false, true}) {
        Control on = fallback_control(1);
        on.deterministic = det;
        Solver s;
        std::vector<double> alone[2];
        for (int t = 0; t < 2; ++t) {
            Info ia, i, si;
            const auto ak = s.analyse(hard, on, ia);
            ASSERT_NE(ak, nullptr);
            FactorKeep fk;
            NumericWorkspace ws;
            ASSERT_EQ(s.factor(*ak, std::span<const double>(mats[t]->values), on, i, fk, ws), FactorStatus::Success);
            alone[t] = rhs_ones(*mats[t]);
            ASSERT_EQ(s.solve(fk, on, si, alone[t].data(), static_cast<int>(hard.n)), 0);
        }
        for (int order = 0; order < 3; ++order) {  // together, then one after the other both ways
            Info ia, inf[2];
            const auto ak = s.analyse(hard, on, ia);
            ASSERT_NE(ak, nullptr);
            FactorKeep fk[2];
            FactorStatus st[2];
            const auto one = [&](int t) {
                NumericWorkspace ws;
                st[t] = Solver().factor(*ak, std::span<const double>(mats[t]->values), on, inf[t], fk[t], ws);
            };
            if (order == 0) {
                std::thread a(one, 0), b(one, 1);
                a.join();
                b.join();
            } else {
                one(order - 1);
                one(2 - order);
            }
            for (int t = 0; t < 2; ++t) {
                ASSERT_EQ(st[t], FactorStatus::Success) << order;
                EXPECT_EQ(inf[t].num_negative, hard.n / 2) << order;
                Info si;
                std::vector<double> x = rhs_ones(*mats[t]);
                ASSERT_EQ(s.solve(fk[t], on, si, x.data(), static_cast<int>(hard.n)), 0);
                EXPECT_LE(omega_of(*mats[t], x), 1e-8) << order;
                if (det) {
                    EXPECT_EQ(x, alone[t]) << "order " << order << " matrix " << t;
                }
            }
        }
    }
}

// A FactorKeep that owns a new analysis (deterministic mode) and moves to
// another matrix's analysis, first with values that cannot be factored.
TEST(SkipTrialFallback, AFactorKeepMovesToAnotherAnalysis) {
    SMF_NEEDS_AMD();
    const CscLower A = control_kkt(80, 4.1, 1e-9), B = opf_like_kkt(10000, 1000, 7);
    Control on = fallback_control(1);
    on.deterministic = true;
    RunResult r = run(A, on);
    ASSERT_EQ(r.ifac.skip_trial_fallbacks, 1);
    ASSERT_EQ(r.fk.analysis, r.fk.skip_fallback->analysis.get());
    Solver s;
    Info ia, i1, i2, si;
    const auto ak = s.analyse(B, on, ia);
    ASSERT_NE(ak, nullptr);
    ASSERT_NE(ak->skip_fallback, nullptr);
    std::vector<double> bad = B.values;
    bad[3] = std::numeric_limits<double>::quiet_NaN();
    NumericWorkspace ws;
    EXPECT_NE(s.factor(*ak, std::span<const double>(bad), on, i1, r.fk, ws), FactorStatus::Success);
    EXPECT_TRUE(r.fk.analysis == nullptr || r.fk.analysis == ak.get());
    ASSERT_EQ(s.factor(*ak, on, i2, r.fk), FactorStatus::Success);
    EXPECT_EQ(r.fk.analysis, ak.get());
    std::vector<double> x = rhs_ones(B);
    ASSERT_EQ(s.solve(r.fk, on, si, x.data(), static_cast<int>(B.n)), 0);
    EXPECT_LE(omega_of(B, x), 1e-10);
}

// Values that cannot be factored do not use up the trial a skip owes.
TEST(SkipTrialFallback, BadValuesDecideNothing) {
    SMF_NEEDS_AMD();
    const CscLower A = control_kkt(80, 4.1, 1e-9);
    const Control on = fallback_control(1);
    Control fixed = on;
    fixed.pivoting = Pivoting::Static;
    Solver s;
    Info ia;
    const auto ak = s.analyse(A, on, ia);
    ASSERT_NE(ak, nullptr);
    ASSERT_TRUE(ia.matching_trial_skipped);
    FactorKeep fk;
    NumericWorkspace ws;
    for (double v : {std::numeric_limits<double>::quiet_NaN(), kInf}) {
        std::vector<double> bad = A.values;
        bad[5] = v;
        Info i;
        EXPECT_NE(s.factor(*ak, std::span<const double>(bad), fixed, i, fk, ws), FactorStatus::Success);
        EXPECT_NE(i.status, ErrorCode::Success);
        EXPECT_EQ(i.skip_trial_fallbacks, 0);
        EXPECT_FALSE(fallback_of(*ak, fk, on).decided);
    }
    Info is, ig;
    EXPECT_NE(s.factor(*ak, std::span<const double>(A.values.data(), 7), fixed, is, fk, ws), FactorStatus::Success);
    EXPECT_FALSE(fallback_of(*ak, fk, on).decided);
    EXPECT_EQ(s.factor(*ak, std::span<const double>(A.values), fixed, ig, fk, ws), FactorStatus::Success);
    EXPECT_EQ(ig.skip_trial_fallbacks, 1);
    ASSERT_NE(fallback_of(*ak, fk, on).analysis, nullptr);
    EXPECT_EQ(ig.num_negative, A.n / 2);
}

// A stop at the caller's Control::cascade_stop_ratio is not the fallback's:
// it is final where the fallback set no limit of its own.
TEST(SkipTrialFallback, ACascadeStopOfTheCallerIsFinal) {
    SMF_NEEDS_AMD();
    const CscLower A = control_kkt(80, 4.1, 1e-9);
    Control on = fallback_control(1);
    on.cascade_stop_ratio = 3.0;
    on.cascade_stop_min_work = 0.0;
    Control unlimited = on;
    unlimited.skip_trial_fallback_ratio = -1.0;
    Solver s;
    Info ia;
    const auto ak = s.analyse(A, unlimited, ia);
    ASSERT_NE(ak, nullptr);
    ASSERT_TRUE(ia.matching_trial_skipped);
    FactorKeep fk;
    for (int k = 0; k < 2; ++k) {
        Info i;
        EXPECT_EQ(s.factor(*ak, unlimited, i, fk), FactorStatus::MaxPivotDelays) << k;
        EXPECT_EQ(i.cascade_stop, 1) << k;
        EXPECT_EQ(i.skip_trial_fallbacks, 0) << k;
        EXPECT_FALSE(fallback_of(*ak, fk, on).decided) << k;
    }
    // Nor once the trial has kept the base ordering.
    if (!deterministic_mode(on)) {
        const auto decided = s.analyse(A, on, ia);
        ASSERT_NE(decided, nullptr);
        decided->skip_fallback->decided = true;
        FactorKeep fk2;
        for (int k = 0; k < 2; ++k) {
            Info i;
            EXPECT_EQ(s.factor(*decided, on, i, fk2), FactorStatus::MaxPivotDelays) << k;
            EXPECT_EQ(i.cascade_stop, 1) << k;
            EXPECT_EQ(i.skip_trial_fallbacks, 0) << k;
        }
        EXPECT_EQ(decided->skip_fallback->analysis, nullptr);
    }
    // The fallback's own stop still leads to the trial.
    const RunResult r = run(A, on);
    EXPECT_EQ(r.st, FactorStatus::Success);
    EXPECT_EQ(r.ifac.skip_trial_fallbacks, 1);
    EXPECT_EQ(r.ifac.cascade_stop, 0);
}

// The default Control as shipped: u = 0.01, at most 8e3 flops per row.
TEST(SkipTrialFallback, TheDefaultBandAtTheDefaultPivotThreshold) {
    SMF_NEEDS_AMD();
    Control c;
    c.matrix_type = MatrixType::RealSymmetricIndefinite;
    c.num_threads = 1;
    ASSERT_EQ(c.pivot_u, 0.01);
    // Inside: a skip that stands, and one that falls back.
    const CscLower easy = opf_like_kkt(10000, 1000, 7), cascade = control_kkt(80, 4.1, 1e-9);
    for (const CscLower *A : {&easy, &cascade}) {
        const RunResult r = run(*A, c);
        EXPECT_TRUE(r.ia.matching_trial_skipped);
        EXPECT_GT(r.ia.matching_gate_flops_per_row, 0.0);
        EXPECT_LE(r.ia.matching_gate_flops_per_row, 8e3);
        EXPECT_EQ(r.st, FactorStatus::Success);
        EXPECT_EQ(r.ifac.skip_trial_fallbacks, A == &cascade ? 1 : 0);
        EXPECT_EQ(r.ifac.num_negative, A == &cascade ? A->n / 2 : 1000);
        EXPECT_LE(omega_of(*A, r.x), 1e-8);
    }
    // Above the band: the trial runs.
    Solver s;
    Info ia;
    const auto ak = s.analyse(control_kkt(200, 4.1, 1e-9), c, ia);
    ASSERT_NE(ak, nullptr);
    EXPECT_GT(ia.matching_gate_flops_per_row, 8e3);
    EXPECT_FALSE(ia.matching_trial_skipped);
    EXPECT_NE(ia.matching_trial, MatchingTrial::None);
    EXPECT_EQ(ak->skip_fallback, nullptr);
}

// In deterministic mode the stops, the new analysis and the solution do not
// depend on the thread count.
TEST(SkipTrialFallback, DeterministicAcrossThreadCounts) {
    for (const CscLower &A : {control_kkt(80, 4.1, 1e-9), scaled_kkt(100, 1500, 4.0, 6.0, -0.1)}) {
        for (double u : {0.01, 1e-8}) {
            RunResult first;
            for (int threads : {1, 2, 4}) {
                Control c = fallback_control(threads);
                c.pivot_u = u;
                c.deterministic = true;
                RunResult r = run(A, c);
                ASSERT_EQ(r.st, FactorStatus::Success);
                if (threads == 1) {
                    first = std::move(r);
                    continue;
                }
                EXPECT_EQ(r.ifac.skip_trial_fallbacks, first.ifac.skip_trial_fallbacks) << threads;
                EXPECT_EQ(r.ifac.delay_rescales, first.ifac.delay_rescales) << threads;
                EXPECT_EQ(r.ifac.delay_early_stops, first.ifac.delay_early_stops) << threads;
                EXPECT_EQ(r.ifac.delayed_pivots, first.ifac.delayed_pivots) << threads;
                EXPECT_EQ(r.fk.analysis->perm, first.fk.analysis->perm) << threads;
                EXPECT_EQ(r.x, first.x) << threads;
            }
        }
    }
}

// Column 0 is stored in full with two nonzeros: sparse for the matcher, so
// sparse for the proof. It holds row 1's largest scaled entry (the largest
// of columns 1 and 2 are in the last row, which is dense for both); without
// it a(2, 1) would seem to beat column 2's diagonal.
TEST(SkipTrialGate, NotDiagonalProofCountsNonzerosOnly) {
    const Int n = 200;
    CscLower A;
    A.n = n;
    A.col_ptr.push_back(0);
    const auto put = [&](Int i, double v) {
        A.row_idx.push_back(i);
        A.values.push_back(v);
    };
    for (Int j = 0; j < n; ++j) {
        if (j == 0) {
            for (Int i = 0; i < n; ++i) put(i, i == 0 ? 2.0 : i == 1 ? 1.0 : 0.0);
        } else {
            put(j, j == n - 1 ? 100.0 : 1.0);
            if (j == 1) put(2, 0.5);
            if (j == 2) put(3, 0.3);
            if (j < n - 1) put(n - 1, j <= 2 ? 10.0 : 0.1);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    ASSERT_TRUE(SymmetricMatcher(A).diagonal());
    EXPECT_FALSE(provably_not_diagonal(A));
}

// With threads a skip leaves the trial's worker behind when it is in a step
// that cannot be interrupted: the analysis is the serial one whenever that
// happens, and the worker outlives the Solver, the input and the arena.
TEST(SkipTrialGate, ASkipWithThreadsDoesNotDependOnTheWorker) {
    SMF_NEEDS_AMD();
    const CscLower mats[] = {opf_like_kkt(10000, 1000, 7), control_kkt(80, 4.1, 1e-9), opf_like_kkt(30000, 9000, 3)};
    for (const CscLower &A : mats) {
        Control c;
        c.matrix_type = MatrixType::RealSymmetricIndefinite;
        c.auto_threads = false;
        c.num_threads = 1;
        Info i1;
        const auto a1 = Solver().analyse(A, c, i1);
        ASSERT_NE(a1, nullptr);
        ASSERT_TRUE(i1.matching_trial_skipped);
        c.num_threads = 4;
        std::vector<std::unique_ptr<AnalysisKeep>> kept;
        auto s = std::make_unique<Solver>();
        for (int rep = 0; rep < 12; ++rep) {
            Info i4;
            auto copy = std::make_unique<CscLower>(A);
            auto a4 = s->analyse(*copy, c, i4);
            copy.reset();
            if (rep % 3 == 1) s = std::make_unique<Solver>();
            ASSERT_NE(a4, nullptr);
            EXPECT_TRUE(i4.matching_trial_skipped);
            EXPECT_EQ(a4->perm, a1->perm);
            EXPECT_EQ(a4->front_row_idx, a1->front_row_idx);
            if (rep % 2 == 0) kept.push_back(std::move(a4));
        }
        s.reset();
        Info inf;
        FactorKeep fk;
        EXPECT_EQ(Solver().factor(*kept.back(), c, inf, fk), FactorStatus::Success);
    }
}

// provably_not_diagonal() only ever claims what the matcher finds: random
// matrices from diagonally dominant to not, with dense columns, zero
// diagonals and wide ranges.
TEST(SkipTrialGate, NotDiagonalProofAgreesWithTheMatcher) {
    std::mt19937 rng(11);
    const auto unit = [&rng] { return std::ldexp(static_cast<double>(rng() >> 5), -27); };
    int diagonal = 0, proven = 0, missed = 0;
    for (int k = 0; k < 6000; ++k) {
        // From 3000 on: column 0 stored in full, but with so many zeros that
        // its nonzeros are around the matcher's bound for a dense column.
        const bool stored_zeros = k >= 3000;
        const int n = stored_zeros ? 150 + static_cast<int>(rng() % 50) : 2 + static_cast<int>(rng() % 200);
        const double dom = std::pow(10.0, 4.0 * unit() - 2.0), spread = k % 3 == 0 ? 0.0 : 12.0 * unit();
        const bool exact_ties = k % 4 == 0;
        std::vector<double> d(static_cast<std::size_t>(n));
        for (double &v : d) v = std::pow(10.0, spread * (unit() - 0.5));
        const int zero_diag = k % 5 == 0 ? static_cast<int>(rng() % static_cast<unsigned>(n)) : -1;
        const bool dense_col = stored_zeros || k % 7 == 0;
        const double fill = stored_zeros ? 0.5 + 0.5 * unit() : 1.0;
        CscLower A;
        A.n = n;
        A.col_ptr.push_back(0);
        for (int j = 0; j < n; ++j) {
            A.row_idx.push_back(j);
            A.values.push_back(j == zero_diag ? 0.0 : dom * d[static_cast<std::size_t>(j)] * d[static_cast<std::size_t>(j)]);
            for (int i = j + 1; i < n; ++i) {
                if (!(dense_col && j == 0) && rng() % static_cast<unsigned>(n) >= 2) continue;
                A.row_idx.push_back(i);
                if (stored_zeros && j == 0 && unit() > fill) {
                    A.values.push_back(0.0);
                    continue;
                }
                A.values.push_back((exact_ties ? 1.0 : 0.1 + unit()) * d[static_cast<std::size_t>(i)] * d[static_cast<std::size_t>(j)]);
            }
            A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
        }
        const bool diag = SymmetricMatcher(A).diagonal();
        const bool proof = provably_not_diagonal(A);
        EXPECT_FALSE(diag && proof) << "matrix " << k;
        diagonal += diag;
        proven += proof;
        missed += !diag && !proof;
    }
    std::printf("[SkipTrialGate] %d diagonal, %d proven not, %d not proven\n", diagonal, proven, missed);
    EXPECT_GT(diagonal, 100);
    EXPECT_GT(proven, 100);
}

} // namespace smf
