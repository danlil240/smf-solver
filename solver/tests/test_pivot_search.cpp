// Control::pivot_search_growth: at IPOPT's loose thresholds the search for a
// pivot of less growth reaches the kernel from Control and from the IPOPT
// plugin's switch (the search itself: test_ldlt_dense.cpp), and
// IpmControl::search_on_demand keeps it to the factorizations that need it.
#include "kkt_test_matrices.hpp"
#include "smf/control.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/ipm_session.hpp"
#include "smf/ipopt_plugin_control.hpp"
#include "smf/solver.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

using namespace smf;

namespace {

void set_env(const char *name, const char *value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if (*value) setenv(name, value, 1); else unsetenv(name);
#endif
}

// Largest pivot of a 4 x 4 matrix whose first column has a 1x1 pivot of
// growth 1e5 and whose second has one of growth 0.25.
double largest_pivot(double search_growth) {
    CscLower A;
    A.n = 4;
    A.col_ptr = {0, 4, 7, 9, 10};
    A.row_idx = {0, 1, 2, 3, 1, 2, 3, 2, 3, 3};
    A.values = {1e-5, 0.5, 1.0, 0.2, 2.0, 0.3, 0.1, 4.0, 0.3, -5.0};
    Control c;
    c.matrix_type = MatrixType::RealSymmetricIndefinite;
    const Int order[] = {0, 1, 2, 3};
    c.ordering = OrderingMethod::UserSupplied;
    c.user_perm = order;
    c.scaling = ScalingMethod::None;
    c.num_threads = 1;
    c.pivot_u = 1e-6;
    c.pivot_search_growth = search_growth;
    Solver s;
    Info info;
    const auto keep = s.analyse(A, c, info);
    EXPECT_NE(keep, nullptr);
    FactorKeep fk;
    NumericWorkspace ws;
    EXPECT_EQ(s.factor(*keep, A.values, c, info, fk, ws), FactorStatus::Success);
    double d = 0.0;
    for (const auto &e : fk.diag_entries) d = std::max({d, std::abs(e.d00), std::abs(e.d10), std::abs(e.d11)});
    return d;
}

Control loose(double search_growth, double u = 1e-8) {
    Control c;
    c.matrix_type = MatrixType::RealSymmetricIndefinite;
    c.ordering = OrderingMethod::AMD;
    c.scaling = ScalingMethod::None;
    c.num_threads = 1;
    c.pivot_u = u;
    c.pivot_search_growth = search_growth;
    return c;
}

IpmControl on_demand(bool on) {
    IpmControl ipm;
    ipm.search_on_demand = on;
    return ipm;
}

/// Solve with a right-hand side of ones, and once more for the residual when
/// `refine`, as IPOPT does.
std::vector<double> solve_ones(IpmSession &s, const CscLower &A, bool refine) {
    std::vector<double> x(static_cast<std::size_t>(A.n), 1.0), r = x;
    EXPECT_EQ(s.solve(x.data(), A.n, 1), 0);
    if (!refine) return x;
    for (std::size_t c = 0; c < x.size(); ++c)
        for (Int p = A.col_ptr[c]; p < A.col_ptr[c + 1]; ++p) {
            const std::size_t i = static_cast<std::size_t>(A.row_idx[static_cast<std::size_t>(p)]);
            r[i] -= A.values[static_cast<std::size_t>(p)] * x[c];
            if (i != c) r[c] -= A.values[static_cast<std::size_t>(p)] * x[i];
        }
    EXPECT_EQ(s.solve(r.data(), A.n, 1), 0);
    return x;
}

} // namespace

TEST(PivotSearch, ControlReachesTheKernel) {
    EXPECT_GE(largest_pivot(0.0), 1e4);
    EXPECT_LE(largest_pivot(Control{}.pivot_search_growth), 100.0);
}

TEST(PivotSearch, PluginSwitch) {
    set_env("SMF_PIVOT_SEARCH", "");
    EXPECT_GT(Control{}.pivot_search_growth, 0.0);
    EXPECT_EQ(ipopt_plugin_control(Ma97Options{}, -1, 1)->pivot_search_growth, Control{}.pivot_search_growth);
    set_env("SMF_PIVOT_SEARCH", "off");
    EXPECT_EQ(ipopt_plugin_control(Ma97Options{}, -1, 1)->pivot_search_growth, 0.0);
    set_env("SMF_PIVOT_SEARCH", "always");
    EXPECT_EQ(ipopt_plugin_control(Ma97Options{}, -1, 1)->pivot_search_growth, Control{}.pivot_search_growth);
    EXPECT_FALSE(ipopt_plugin_ipm_control().search_on_demand);
    set_env("SMF_PIVOT_SEARCH", "");
    EXPECT_TRUE(ipopt_plugin_ipm_control().search_on_demand);
    EXPECT_FALSE(IpmControl{}.search_on_demand);
}

// As IPOPT does it: the first factor's solve is not refined, every later one
// is. The search ends after two of those. It comes back for the factorization
// after a refused one, and for good with a raised threshold.
TEST(PivotSearch, OnDemandForACallerThatRefines) {
    const CscLower A = inaccurate_kkt(200, -5.0, 5.0, 1);
    IpmSession s, off, on;
    ASSERT_EQ(s.analyse(A, A.values, loose(100.0), on_demand(true)), ErrorCode::Success);
    ASSERT_EQ(off.analyse(A, A.values, loose(0.0), on_demand(false)), ErrorCode::Success);
    ASSERT_EQ(on.analyse(A, A.values, loose(100.0), on_demand(false)), ErrorCode::Success);
    int factors = 0, searched = 0;
    // One factorization of all three; the session's is the one with or without the search.
    const auto step = [&](bool search, bool solve) {
        for (IpmSession *t : {&s, &off, &on}) ASSERT_EQ(t->factor(A.values), IpmFactorStatus::Ok);
        searched += search ? 1 : 0;
        EXPECT_EQ(s.stats().searched, searched) << factors;
        EXPECT_EQ(on.stats().searched, ++factors);
        EXPECT_EQ(off.stats().searched, 0);
        const std::vector<double> with = factor_in_step_order(on.factor_keep()), without = factor_in_step_order(off.factor_keep());
        ASSERT_TRUE(with != without); // the matrix has weak pivots
        EXPECT_TRUE(factor_in_step_order(s.factor_keep()) == (search ? with : without)) << factors;
        if (solve) solve_ones(s, A, factors > 1);
    };
    for (int k = 0; k < 3; ++k) step(true, true);
    for (int k = 0; k < 3; ++k) step(false, true);
    step(false, false); // refused
    step(true, false);  // refused again
    step(true, true);
    step(false, true);
    for (IpmSession *t : {&s, &off, &on}) t->set_control(loose(t == &off ? 0.0 : 100.0, 1e-7));
    for (int k = 0; k < 3; ++k) step(true, true);
    // A new history starts with the search.
    ASSERT_TRUE(s.restart(loose(100.0)));
    ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
    EXPECT_EQ(s.stats().searched, 1);
}

// IPOPT with fast_step_computation: nothing checks the solves, the search stays.
TEST(PivotSearch, StaysForACallerThatDoesNotRefine) {
    const CscLower A = inaccurate_kkt(200, -5.0, 5.0, 1);
    IpmSession s;
    ASSERT_EQ(s.analyse(A, A.values, loose(100.0), on_demand(true)), ErrorCode::Success);
    for (int k = 1; k <= 10; ++k) {
        ASSERT_EQ(s.factor(A.values), IpmFactorStatus::Ok);
        EXPECT_EQ(s.stats().searched, k);
        solve_ones(s, A, false);
    }
}
