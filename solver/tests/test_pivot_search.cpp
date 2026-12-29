// Control::pivot_search_growth: at IPOPT's loose thresholds the search for a
// pivot of less growth reaches the kernel from Control and from the IPOPT
// plugin's switch (the search itself: test_ldlt_dense.cpp).
#include "smf/control.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/ipopt_plugin_control.hpp"
#include "smf/solver.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>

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
    set_env("SMF_PIVOT_SEARCH", "");
}
