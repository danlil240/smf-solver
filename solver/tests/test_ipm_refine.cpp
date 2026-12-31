// IpmControl::refine (Feature 5): full solves refined by the session when the
// caller does not refine them itself (IPOPT with fast_step_computation), and
// the raised pivoting after a refinement that stalls.

#include <gtest/gtest.h>

#include "smf/ipm_session.hpp"
#include "smf/ipopt_plugin_control.hpp"
#include "smf/scaling.hpp"
#include "kkt_test_matrices.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

using namespace smf;

namespace {

/// Refinement is enough / it stalls and needs the raised threshold.
CscLower refinable(unsigned seed) { return inaccurate_kkt(200, -6.0, 6.0, seed); }
CscLower stalling(unsigned seed) { return inaccurate_kkt(400, -10.0, 0.0, seed); }

double norm(const std::vector<double> &v) {
    double m = 0.0;
    for (const double x : v) m = std::max(m, std::fabs(x));
    return m;
}

std::vector<double> residual(const CscLower &A, const std::vector<double> &b, const std::vector<double> &x) {
    std::vector<double> r = b;
    for (std::size_t c = 0; c < x.size(); ++c)
        for (Int p = A.col_ptr[c]; p < A.col_ptr[c + 1]; ++p) {
            const std::size_t i = static_cast<std::size_t>(A.row_idx[static_cast<std::size_t>(p)]);
            r[i] -= A.values[static_cast<std::size_t>(p)] * x[c];
            if (i != c) r[c] -= A.values[static_cast<std::size_t>(p)] * x[i];
        }
    return r;
}

double residual_ratio(const CscLower &A, const std::vector<double> &b, const std::vector<double> &x) {
    return norm(residual(A, b, x)) / (std::min(norm(x), 1e6 * norm(b)) + norm(b));
}

/// Every small pivot is taken: no threshold to speak of, no search for a better
/// one, no scaling, and an elimination in AMD's order.
Control careless() {
    Control c;
    c.matrix_type = MatrixType::RealSymmetricIndefinite;
    c.ordering = OrderingMethod::AMD;
    c.scaling = ScalingMethod::None;
    c.pivot_u = 1e-15;
    c.pivot_search_growth = 0.0;
    c.small_pivot = 1e-20;
    c.num_threads = 1;
    return c;
}

IpmControl refining(IpmRefine mode) {
    IpmControl ipm;
    ipm.refine = mode;
    return ipm;
}

std::vector<double> ones(const CscLower &A) { return std::vector<double>(static_cast<std::size_t>(A.n), 1.0); }

} // namespace

// The scaling fixes without the refinement: the plugin's default.
IpmControl rescuing(bool on) {
    IpmControl ipm;
    ipm.rescue_scaling = on;
    return ipm;
}

void set_env(const char *name, const char *value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// Two independent switches. The library has both off; the plugin refines
// solves with matching-scaled factors.
TEST(IpmRefine, Defaults) {
    set_env("SMF_IPM_REFINE", "");
    set_env("SMF_IPM_RESCALE", "");
    EXPECT_EQ(IpmControl{}.refine, IpmRefine::Off);
    EXPECT_FALSE(IpmControl{}.rescue_scaling);
    EXPECT_EQ(ipopt_plugin_ipm_control().refine, IpmRefine::Matching);
    EXPECT_TRUE(ipopt_plugin_ipm_control().rescue_scaling);
    set_env("SMF_IPM_REFINE", "matching");
    EXPECT_EQ(ipopt_plugin_ipm_control().refine, IpmRefine::Matching);
    set_env("SMF_IPM_REFINE", "auto");
    EXPECT_EQ(ipopt_plugin_ipm_control().refine, IpmRefine::Auto);
    set_env("SMF_IPM_REFINE", "on");
    EXPECT_EQ(ipopt_plugin_ipm_control().refine, IpmRefine::On);
    set_env("SMF_IPM_REFINE", "off");
    EXPECT_EQ(ipopt_plugin_ipm_control().refine, IpmRefine::Off);
    EXPECT_TRUE(ipopt_plugin_ipm_control().rescue_scaling);
    set_env("SMF_IPM_RESCALE", "off");
    EXPECT_FALSE(ipopt_plugin_ipm_control().rescue_scaling);
    set_env("SMF_IPM_REFINE", "");
    set_env("SMF_IPM_RESCALE", "");
}

// The matching ordering after a cascade: on in the plugin only.
TEST(IpmRefine, ReorderDefaults) {
    set_env("SMF_IPM_REORDER", "");
    EXPECT_FALSE(IpmControl{}.rescue_ordering);
    EXPECT_TRUE(ipopt_plugin_ipm_control().rescue_ordering);
    set_env("SMF_IPM_REORDER", "off");
    EXPECT_FALSE(ipopt_plugin_ipm_control().rescue_ordering);
    set_env("SMF_IPM_REORDER", "");
}

// Nothing refines the solves: the session does, from the first one on.
TEST(IpmRefine, AutoRefinesWhenTheCallerDoesNot) {
    const CscLower A = refinable(1);
    IpmSession off, s;
    ASSERT_EQ(off.analyse(A, A.values, careless(), refining(IpmRefine::Off)), ErrorCode::Success);
    ASSERT_EQ(s.analyse(A, A.values, careless(), refining(IpmRefine::Auto)), ErrorCode::Success);
    for (int k = 0; k < 6; ++k) {
        CscLower B = A;
        for (double &v : B.values) v *= 1.0 + 0.01 * k;
        const std::vector<double> b = ones(A);
        std::vector<double> x = b, y = b;
        ASSERT_EQ(off.factor(B.values), IpmFactorStatus::Ok);
        ASSERT_EQ(s.factor(B.values), IpmFactorStatus::Ok);
        ASSERT_EQ(off.solve(x.data(), A.n, 1), 0);
        ASSERT_EQ(s.solve(y.data(), A.n, 1), 0);
        EXPECT_GT(residual_ratio(B, b, x), 1e-10) << k; // the case needs refinement
        EXPECT_LE(residual_ratio(B, b, y), 1e-10) << k;
    }
    EXPECT_TRUE(s.stats().refine_active);
    EXPECT_GT(s.stats().refine_steps, 0);
    EXPECT_EQ(off.stats().refine_steps, 0);
}

// As IPOPT does it: the first factor's solve (the initial multipliers) is not
// refined, every later one is followed by one for its residual. The session
// stops after two of those, and is then bit-identical to one without.
TEST(IpmRefine, AutoStopsWhenTheCallerRefines) {
    for (const CscLower &A : {refinable(1), stalling(1)}) {
        IpmSession off, s;
        ASSERT_EQ(off.analyse(A, A.values, careless(), refining(IpmRefine::Off)), ErrorCode::Success);
        ASSERT_EQ(s.analyse(A, A.values, careless(), refining(IpmRefine::Auto)), ErrorCode::Success);
        long steps = 0;
        for (int k = 0; k < 8; ++k) {
            const std::vector<double> b = ones(A);
            std::vector<double> x = b, y = b;
            ASSERT_EQ(off.factor(A.values), IpmFactorStatus::Ok);
            ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
            EXPECT_EQ(s.stats().refine_active, k < 3) << k;
            ASSERT_EQ(off.solve(x.data(), A.n, 1), 0);
            ASSERT_EQ(s.solve(y.data(), A.n, 1), 0);
            if (k == 0) continue;
            if (k == 2) steps = s.stats().refine_steps;
            if (k >= 3) EXPECT_EQ(x, y) << k;
            std::vector<double> r = residual(A, b, y);
            ASSERT_EQ(s.solve(r.data(), A.n, 1), 0);
        }
        EXPECT_EQ(s.stats().refine_steps, steps); // none for the caller's own
    }
}

// The decision is made once: a small right-hand side later, as IPOPT's
// adaptive barrier strategy can have, does not end the refinement. Nor does a
// second right-hand side of the same size count as one at the start.
TEST(IpmRefine, AutoDecidesOnce) {
    const CscLower A = refinable(1);
    IpmSession s;
    ASSERT_EQ(s.analyse(A, A.values, careless(), refining(IpmRefine::Auto)), ErrorCode::Success);
    for (int k = 0; k < 10; ++k) {
        ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
        for (const double scale : {1.0, k < 4 ? 0.2 : 1e-12}) {
            std::vector<double> x(static_cast<std::size_t>(A.n), scale);
            ASSERT_EQ(s.solve(x.data(), A.n, 1), 0);
        }
        EXPECT_TRUE(s.stats().refine_active) << k;
    }
}

// Refinement stalls, the values are factored again with the raised threshold, and later factors keep it.
TEST(IpmRefine, AStallRaisesThePivotingOnce) {
    const CscLower A = stalling(1);
    IpmSession off, s;
    ASSERT_EQ(off.analyse(A, A.values, careless(), refining(IpmRefine::Off)), ErrorCode::Success);
    ASSERT_EQ(s.analyse(A, A.values, careless(), refining(IpmRefine::On)), ErrorCode::Success);
    const std::vector<double> b = ones(A);
    std::vector<double> x = b;
    ASSERT_EQ(off.factor(A.values), IpmFactorStatus::Ok);
    ASSERT_EQ(off.solve(x.data(), A.n, 1), 0);
    ASSERT_GT(residual_ratio(A, b, x), 1e-6);
    ASSERT_NE(off.inertia().negative, 400); // and its inertia is wrong
    for (int k = 0; k < 3; ++k) {
        std::vector<double> y = b;
        ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
        ASSERT_EQ(s.solve(y.data(), A.n, 1), 0);
        EXPECT_LE(residual_ratio(A, b, y), 1e-10) << k;
        EXPECT_EQ(s.stats().refine_raised, 1) << k;
        EXPECT_EQ(s.inertia().negative, 400) << k;
    }
    EXPECT_EQ(s.stats().refine_contradicted, 1);
    EXPECT_EQ(s.stats().refine_undone, 0);
    // A new history starts without it.
    ASSERT_TRUE(s.restart(careless()));
    EXPECT_EQ(s.stats().refine_raised, 0);
    EXPECT_TRUE(s.stats().refine_active); // On
}

TEST(IpmRefine, SeveralRightHandSidesEachMeetTheTolerance) {
    const CscLower A = refinable(1);
    const std::size_t n = static_cast<std::size_t>(A.n);
    IpmSession s;
    ASSERT_EQ(s.analyse(A, A.values, careless(), refining(IpmRefine::On)), ErrorCode::Success);
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    std::vector<double> b(3 * n);
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = std::sin(static_cast<double>(i)) * (i < n ? 1.0 : 1e-5);
    std::vector<double> x = b;
    ASSERT_EQ(s.solve(x.data(), A.n, 3), 0);
    for (std::size_t k = 0; k < 3; ++k) {
        const auto col = [&](const std::vector<double> &v) {
            return std::vector<double>(v.begin() + static_cast<std::ptrdiff_t>(k * n),
                                       v.begin() + static_cast<std::ptrdiff_t>((k + 1) * n));
        };
        EXPECT_LE(residual_ratio(A, col(b), col(x)), 1e-10) << k;
    }
}

// An accurate factor costs one residual and changes nothing; a right-hand side
// that is not finite does not raise the pivoting.
TEST(IpmRefine, NothingToDo) {
    const CscLower A = inaccurate_kkt(40, 0.0, 0.0, 1);
    Control c = careless();
    c.pivot_u = 0.01;
    IpmSession off, s;
    ASSERT_EQ(off.analyse(A, A.values, c, refining(IpmRefine::Off)), ErrorCode::Success);
    ASSERT_EQ(s.analyse(A, A.values, c, refining(IpmRefine::On)), ErrorCode::Success);
    ASSERT_EQ(off.factor(A.values), IpmFactorStatus::Ok);
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    std::vector<double> x = ones(A), y = x;
    ASSERT_EQ(off.solve(x.data(), A.n, 1), 0);
    ASSERT_EQ(s.solve(y.data(), A.n, 1), 0);
    EXPECT_EQ(x, y);
    std::vector<double> bad = ones(A);
    bad[0] = std::nan("");
    EXPECT_EQ(s.solve(bad.data(), A.n, 1), 0);
    EXPECT_EQ(s.stats().refine_steps, 0);
    EXPECT_EQ(s.stats().refine_raised, 0);
}

// When the raised pivoting leaves no factor (here: its delays pass the cascade
// stop) the session goes back to the one it had, and does not try again. Which
// limits stop only the raised one depends on the ordering: try a range.
TEST(IpmRefine, AnUnusableRaisedFactorIsUndone) {
    const CscLower A = stalling(1);
    IpmControl ipm = refining(IpmRefine::On);
    ipm.refine_pivot_u = 0.5;
    int undone = 0;
    for (double limit = 1.01; limit < 20.0; limit *= 1.1) {
        Control c = careless();
        c.cascade_stop_ratio = limit;
        c.cascade_stop_min_work = 1.0;
        IpmSession s;
        ASSERT_EQ(s.analyse(A, A.values, c, ipm), ErrorCode::Success);
        if (s.factor(A.values) != IpmFactorStatus::Ok) continue; // stopped already
        const int negative = s.inertia().negative;
        std::vector<double> x = ones(A), y = x;
        ASSERT_EQ(s.solve(x.data(), A.n, 1), 0) << limit;
        EXPECT_EQ(s.stats().refine_raised, 1) << limit;
        if (s.stats().refine_undone == 0) continue;
        ++undone;
        EXPECT_EQ(s.inertia().negative, negative) << limit;
        EXPECT_LT(residual_ratio(A, ones(A), x), 1.0) << limit;
        ASSERT_EQ(s.solve(y.data(), A.n, 1), 0) << limit;
        EXPECT_EQ(x, y) << limit; // the same factor again
        ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok) << limit;
        ASSERT_EQ(s.solve(y.data(), A.n, 1), 0) << limit;
        EXPECT_EQ(s.stats().refine_raised, 1) << limit;
    }
    EXPECT_GT(undone, 0);
}

// Slack diagonals of 1e12 under a matching scaling: each multiplier is
// eliminated right after its slack, which leaves H + J^T Sigma J, and the
// solution loses about as many digits as Sigma has.
// The matrix is multiplied by `unit`: 2^20 takes the scale factors of the same
// problem below sqrt(eps), with 1 they stay above it.
struct MatchingScaled {
    SlackKkt kkt{30, 200};
    double unit;
    Control ctrl;
    explicit MatchingScaled(double unit_ = 0x1p20) : unit(unit_) {
        for (double &v : kkt.val) v *= unit;
        kkt.set_sigma(1e12 * unit, 60);
        ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
        ctrl.ordering = OrderingMethod::AMD;
        ctrl.scaling = ScalingMethod::Matching;
        ctrl.pivot_u = 1e-8;
        ctrl.num_threads = 1;
    }
    CscLower matrix() const {
        CscLower A;
        A.n = kkt.n;
        A.col_ptr.assign(kkt.ptr.begin(), kkt.ptr.end());
        A.row_idx.assign(kkt.row.begin(), kkt.row.end());
        A.values = kkt.val;
        return A;
    }
    /// What IPOPT does after its MC64 request: the scale of the first factor
    /// passed back for all later ones.
    void reuse(IpmSession &s, const std::vector<double> &scale, bool matching) const {
        Control c = ctrl;
        c.scaling = ScalingMethod::UserSupplied;
        s.set_control(c);
        s.set_user_scale(scale.data(), matching);
    }
};

// Solves with a matching-scaled factor are refined, whether the factorization
// computed the scale or got an earlier one back for other values.
TEST(IpmRefine, MatchingScaledSolvesAreRefined) {
    MatchingScaled m;
    IpmSession off, s;
    const CscLower first = m.matrix();
    ASSERT_EQ(off.analyse(first, first.values, m.ctrl, refining(IpmRefine::Off)), ErrorCode::Success);
    ASSERT_EQ(s.analyse(first, first.values, m.ctrl, refining(IpmRefine::Matching)), ErrorCode::Success);
    std::vector<double> scale;
    for (int k = 0; k < 6; ++k) {
        m.kkt.set_sigma(1e12 * m.unit * (1.0 + 0.5 * k), 60);
        const CscLower A = m.matrix();
        if (k > 0) {
            m.reuse(off, scale, true);
            m.reuse(s, scale, true);
        }
        const std::vector<double> b = ones(A);
        std::vector<double> x = b, y = b;
        ASSERT_EQ(off.factor(A.values), IpmFactorStatus::Ok);
        ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
        if (k == 0) scale = s.factor_keep().scale;
        ASSERT_EQ(scale.size(), b.size());
        ASSERT_EQ(off.solve(x.data(), A.n, 1), 0);
        ASSERT_EQ(s.solve(y.data(), A.n, 1), 0);
        EXPECT_GT(residual_ratio(A, b, x), 1e-10) << k; // the case needs refinement
        EXPECT_LE(residual_ratio(A, b, y), 1e-10) << k;
    }
    EXPECT_GT(s.stats().refine_steps, 0);
    EXPECT_EQ(s.stats().refine_missed, 0);
    EXPECT_EQ(off.stats().refine_steps, 0);
}

// A matching scale whose factors all stay above sqrt(eps) cannot take all
// digits of a solve: those are not even checked, computed or reused.
TEST(IpmRefine, MildMatchingScalesAreLeftAlone) {
    const MatchingScaled m(1.0);
    IpmSession off, s;
    const CscLower A = m.matrix();
    ASSERT_EQ(off.analyse(A, A.values, m.ctrl, refining(IpmRefine::Off)), ErrorCode::Success);
    ASSERT_EQ(s.analyse(A, A.values, m.ctrl, refining(IpmRefine::Matching)), ErrorCode::Success);
    std::vector<double> scale;
    for (int k = 0; k < 3; ++k) {
        if (k > 0) {
            m.reuse(off, scale, scale_amplifies(scale));
            m.reuse(s, scale, scale_amplifies(scale));
        }
        std::vector<double> x = ones(A), y = x;
        ASSERT_EQ(off.factor(A.values), IpmFactorStatus::Ok);
        ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
        if (k == 0) scale = s.factor_keep().scale;
        ASSERT_EQ(scale.size(), x.size());
        EXPECT_LT(*std::min_element(scale.begin(), scale.end()), 1e-5); // not a unit scale
        ASSERT_EQ(off.solve(x.data(), A.n, 1), 0);
        ASSERT_EQ(s.solve(y.data(), A.n, 1), 0);
        EXPECT_EQ(x, y) << k;
        EXPECT_EQ(s.stats().refine_checked, 0) << k;
    }
}

// Every other factor is solved with as without the mode: unscaled,
// equilibrated, or with a scale that no matching computed.
TEST(IpmRefine, MatchingLeavesOtherFactorsAlone) {
    const MatchingScaled m;
    const CscLower A = m.matrix(), B = refinable(1);
    const std::vector<double> twos(static_cast<std::size_t>(A.n), 2.0);
    for (int k = 0; k < 3; ++k) {
        const CscLower &C = k == 0 ? B : A;
        Control c = k == 0 ? careless() : m.ctrl;
        if (k == 1) c.scaling = ScalingMethod::Equilibration;
        IpmSession off, s;
        ASSERT_EQ(off.analyse(C, C.values, c, refining(IpmRefine::Off)), ErrorCode::Success);
        ASSERT_EQ(s.analyse(C, C.values, c, refining(IpmRefine::Matching)), ErrorCode::Success);
        if (k == 2) {
            m.reuse(off, twos, false);
            m.reuse(s, twos, false);
        }
        const std::vector<double> b = ones(C);
        std::vector<double> x = b, y = b;
        ASSERT_EQ(off.factor(C.values), IpmFactorStatus::Ok) << k;
        ASSERT_EQ(s.factor(C.values), IpmFactorStatus::Ok) << k;
        ASSERT_EQ(off.solve(x.data(), C.n, 1), 0);
        ASSERT_EQ(s.solve(y.data(), C.n, 1), 0);
        EXPECT_EQ(x, y) << k;
        EXPECT_EQ(s.stats().refine_checked, 0) << k;
    }
}

// A caller that refines is left to it: never a step for its own residuals, and
// after two factors with one the session is bit-identical to one without.
TEST(IpmRefine, MatchingStopsWhenTheCallerRefines) {
    const MatchingScaled m;
    const CscLower A = m.matrix();
    IpmSession off, s;
    ASSERT_EQ(off.analyse(A, A.values, m.ctrl, refining(IpmRefine::Off)), ErrorCode::Success);
    ASSERT_EQ(s.analyse(A, A.values, m.ctrl, refining(IpmRefine::Matching)), ErrorCode::Success);
    for (int k = 0; k < 6; ++k) {
        const std::vector<double> b = ones(A);
        std::vector<double> x = b, y = b;
        ASSERT_EQ(off.factor(A.values), IpmFactorStatus::Ok);
        ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
        ASSERT_EQ(off.solve(x.data(), A.n, 1), 0);
        long steps = s.stats().refine_steps;
        ASSERT_EQ(s.solve(y.data(), A.n, 1), 0);
        if (k < 2) {
            EXPECT_GT(s.stats().refine_steps, steps) << k;
        } else {
            EXPECT_EQ(x, y) << k;
        }
        steps = s.stats().refine_steps;
        std::vector<double> r = residual(A, b, y);
        ASSERT_EQ(s.solve(r.data(), A.n, 1), 0);
        EXPECT_EQ(s.stats().refine_steps, steps) << k;
    }
}

// A solve that stays above the tolerance (here: no steps allowed) keeps its
// factor. Raising the pivoting, as Auto does, would drop the caller's scale.
TEST(IpmRefine, MatchingNeverRaisesThePivoting) {
    const MatchingScaled m;
    const CscLower A = m.matrix();
    IpmControl ipm = refining(IpmRefine::Matching);
    ipm.refine_max_steps = 0;
    IpmSession s;
    ASSERT_EQ(s.analyse(A, A.values, m.ctrl, ipm), ErrorCode::Success);
    for (int k = 0; k < 3; ++k) {
        ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
        const std::uint64_t generation = s.factor_generation();
        std::vector<double> x = ones(A);
        ASSERT_EQ(s.solve(x.data(), A.n, 1), 0);
        EXPECT_EQ(s.factor_generation(), generation) << k;
        EXPECT_EQ(s.stats().refine_missed, k + 1) << k;
        EXPECT_EQ(s.stats().refine_raised, 0) << k;
    }
}

// A caller that raises the threshold itself (IPOPT after a refinement that
// failed) gets the scaling that belongs to it with rescue_scaling, whether the
// session refines or not. Not for a threshold that never rose.
TEST(IpmRefine, ACallersHigherThresholdIsEquilibrated) {
    CscLower A = refinable(1);
    // Badly scaled rows and columns: equilibration is visible in the factor.
    for (std::size_t c = 0; c < static_cast<std::size_t>(A.n); ++c)
        for (Int p = A.col_ptr[c]; p < A.col_ptr[c + 1]; ++p)
            A.values[static_cast<std::size_t>(p)] *=
                std::pow(4.0, static_cast<double>(c % 5) + static_cast<double>(A.row_idx[static_cast<std::size_t>(p)] % 5));
    for (const bool rescue : {false, true})
    for (const IpmRefine mode : {IpmRefine::Off, IpmRefine::Auto, IpmRefine::On}) {
        IpmControl ipm = refining(mode);
        ipm.rescue_scaling = rescue;
        IpmSession s;
        ASSERT_EQ(s.analyse(A, A.values, careless(), ipm), ErrorCode::Success);
        for (int k = 0; k < 6; ++k) {
            Control c = careless();
            if (k >= 4) c.pivot_u = 1e-6;
            s.set_control(c);
            ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
            const std::vector<double> b = ones(A);
            std::vector<double> x = b;
            ASSERT_EQ(s.solve(x.data(), A.n, 1), 0);
            std::vector<double> r = residual(A, b, x);
            ASSERT_EQ(s.solve(r.data(), A.n, 1), 0); // the caller refines
            const bool raised = k >= 4 && rescue;
            if (mode != IpmRefine::On) EXPECT_EQ(!s.factor_keep().scale.empty(), raised) << k;
            EXPECT_EQ(s.stats().refine_equilibrated, raised ? k - 3 : 0) << k;
        }
        ASSERT_TRUE(s.restart(careless()));
        ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
        EXPECT_EQ(s.stats().refine_equilibrated, 0);
    }
}

// A factorization that stops at the cascade limit is tried once more with
// equilibration scaling (rescue_scaling) before the caller hears "singular". Here the delays
// come from the scaling alone: D A D of a matrix that has none.
TEST(IpmRefine, ACascadeIsRetriedEquilibrated) {
    CscLower A = inaccurate_kkt(400, 0.0, 0.0, 1);
    const auto d = [](std::size_t i) { return std::pow(10.0, static_cast<double>((i * 7919) % 9) - 4.0); };
    for (std::size_t c = 0; c < static_cast<std::size_t>(A.n); ++c)
        for (Int p = A.col_ptr[c]; p < A.col_ptr[c + 1]; ++p)
            A.values[static_cast<std::size_t>(p)] *= d(c) * d(static_cast<std::size_t>(A.row_idx[static_cast<std::size_t>(p)]));
    Control c = careless();
    c.pivot_u = 0.1;
    IpmSession free_run;
    ASSERT_EQ(free_run.analyse(A, A.values, c, rescuing(false)), ErrorCode::Success);
    ASSERT_EQ(free_run.factor(A.values), IpmFactorStatus::Ok);
    const auto right = free_run.inertia();
    int rescued = 0;
    for (double limit = 1.01; limit < 20.0; limit *= 1.1) {
        c.cascade_stop_ratio = limit;
        c.cascade_stop_min_work = 1.0;
        IpmSession off, s;
        ASSERT_EQ(off.analyse(A, A.values, c, rescuing(false)), ErrorCode::Success);
        ASSERT_EQ(s.analyse(A, A.values, c, rescuing(true)), ErrorCode::Success);
        const IpmFactorStatus plain = off.factor(A.values);
        EXPECT_EQ(off.stats().cascade_retried, 0) << limit;
        const IpmFactorStatus got = s.factor(A.values);
        if (plain == IpmFactorStatus::Ok) {
            EXPECT_EQ(got, IpmFactorStatus::Ok) << limit;
            EXPECT_EQ(s.stats().cascade_retried, 0) << limit;
            continue;
        }
        ASSERT_EQ(off.info().cascade_stop, 1) << limit;
        EXPECT_EQ(s.stats().cascade_retried, 1) << limit;
        if (got != IpmFactorStatus::Ok) continue; // too tight a limit for any scaling
        ++rescued;
        EXPECT_EQ(s.info().cascade_stop, 0) << limit;
        EXPECT_EQ(s.inertia().negative, right.negative) << limit;
        EXPECT_EQ(s.inertia().zero, 0) << limit;
        std::vector<double> x = ones(A);
        ASSERT_EQ(s.solve(x.data(), A.n, 1), 0) << limit;
        EXPECT_LT(residual_ratio(A, ones(A), x), 1e-10) << limit;
        // The history keeps the scaling: no second cascade to run into.
        ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok) << limit;
        EXPECT_EQ(s.stats().cascade_retried, 1) << limit;
        EXPECT_EQ(s.stats().cascade_rescued, 1) << limit;
        // A new history starts without it.
        ASSERT_TRUE(s.restart(c));
        ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok) << limit;
        EXPECT_EQ(s.stats().cascade_retried, 1) << limit;
    }
    EXPECT_GT(rescued, 0);
}

// When the retry stops too, the matrix is reported singular, and the history
// does not pay for a second attempt.
TEST(IpmRefine, ACascadeThatScalingDoesNotStopIsRetriedOnce) {
    const CscLower A = stalling(1);
    Control c = careless();
    c.pivot_u = 0.5;
    c.cascade_stop_ratio = 1e-3; // nothing passes it
    c.cascade_stop_min_work = 1.0;
    IpmSession s;
    ASSERT_EQ(s.analyse(A, A.values, c, rescuing(true)), ErrorCode::Success);
    for (int k = 0; k < 3; ++k) {
        EXPECT_EQ(s.factor(A.values), IpmFactorStatus::Singular) << k;
        EXPECT_EQ(s.info().cascade_stop, 1) << k;
        EXPECT_EQ(s.stats().cascade_retried, 1) << k;
        EXPECT_EQ(s.stats().cascade_rescued, 0) << k;
        std::vector<double> x = ones(A);
        EXPECT_NE(s.solve(x.data(), A.n, 1), 0) << k;
    }
    // Without the limit the same history factors again, with its own scaling.
    c.cascade_stop_ratio = -1.0;
    s.set_control(c);
    EXPECT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    EXPECT_TRUE(s.factor_keep().scale.empty());
}
