// Block functions generated from CasADi expressions (tools/batch/casadi_blocks.py) against CasADi's own results.
#include "generated_blocks.hpp" // written by batch_casadi_blocks.py at build time

#include "batch/aligned_array.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace smf::batch {
namespace {

/// `values` in all lanes, shifted by 1e-3 * w in lane w.
AlignedArray in_lanes(const std::vector<double> &values, std::size_t lanes, double shift = 0.0) {
    AlignedArray a((values.size() + 1) * lanes);
    for (std::size_t k = 0; k < values.size(); ++k)
        for (std::size_t w = 0; w < lanes; ++w) a.data()[k * lanes + w] = values[k] + shift * static_cast<double>(w);
    return a;
}

/// The larger one; infinite when e is not a number.
double larger(double worst, double e) {
    return std::isnan(e) ? std::numeric_limits<double>::infinity() : std::max(worst, e);
}

double difference(const AlignedArray &a, const std::vector<double> &want, std::size_t lanes) {
    double worst = 0.0;
    for (std::size_t k = 0; k < want.size(); ++k) {
        const double e = std::fabs(a.data()[k * lanes] - want[k]) / (1.0 + std::fabs(want[k]));
        worst = larger(worst, e);
    }
    return worst;
}

TEST(BatchCasadi, FunctionsAgreeWithCasadi) {
    for (const generated::Expected &e : generated::expected()) {
        std::vector<double> one_lane; // everything the one-lane version computes
        const BlockType t = e.type();
        EXPECT_EQ(static_cast<std::size_t>(t.num_vars), e.x.size());
        EXPECT_EQ(static_cast<std::size_t>(t.num_params), e.p.size());
        EXPECT_EQ(static_cast<std::size_t>(t.num_rows), e.rows.size());
        EXPECT_EQ(t.jac_row.size(), e.jac.size());
        EXPECT_EQ(t.hess_row.size(), e.hess.size());
        EXPECT_LT(derivative_error(t, e.x, e.p), 1e-6);
        for (const std::size_t W : {1, 2, 4, 8}) {
            if (W > static_cast<std::size_t>(kNativeLanes)) continue;
            const BlockFunctions &functions = t.with_lanes(static_cast<int>(W));
            const AlignedArray x = in_lanes(e.x, W, 1e-3), p = in_lanes(e.p, W), weight = in_lanes(e.weight, W),
                               mult = in_lanes(e.mult, W);
            AlignedArray f(W), g((e.rows.size() + 1) * W), gradient(e.x.size() * W), jac((e.jac.size() + 1) * W),
                hess((e.hess.size() + 1) * W);
            const double *arg[4] = {x.data(), p.data(), weight.data(), mult.data()};
            double *value[2] = {f.data(), g.data()}, *derivative[3] = {gradient.data(), jac.data(), hess.data()};
            functions.values(arg, value);
            functions.derivatives(arg, derivative);
            EXPECT_LT(difference(f, e.objective, W), 1e-13);
            EXPECT_LT(difference(g, e.rows, W), 1e-13);
            EXPECT_LT(difference(gradient, e.gradient, W), 1e-12);
            EXPECT_LT(difference(jac, e.jac, W), 1e-12);
            EXPECT_LT(difference(hess, e.hess, W), 1e-11);

            std::vector<double> first; // lane 0, which has the same point in every width
            for (const auto &[a, n] : {std::pair{&f, std::size_t{1}},
                                       {&g, e.rows.size()},
                                       {&gradient, e.x.size()},
                                       {&jac, e.jac.size()},
                                       {&hess, e.hess.size()}})
                for (std::size_t k = 0; k < n; ++k) first.push_back(a->data()[k * W]);
            if (one_lane.empty()) one_lane = first;
            double worst = 0.0;
            for (std::size_t k = 0; k < first.size(); ++k)
                worst = larger(worst, std::fabs(first[k] - one_lane[k]) / (1.0 + std::fabs(one_lane[k])));
            EXPECT_LT(worst, 1e-12);
        }
    }
}

TEST(BatchCasadi, SolvesAGeneratedProblem) {
    const Structure s{4, 2, 0, {generated::hs071()}, {{0, {0, 1, 2, 3}, {0, 1}, {}}}};
    const std::vector<double> start = {1, 5, 5, 1}, lower(4, 1.0), upper(4, 5.0), row_lower = {25, 40},
                              row_upper = {1e20, 40};
    const Problem p{start, lower, upper, row_lower, row_upper, {}};
    BatchSolver solver(s, p);
    const Result r = solver.solve({&p, 1})[0];
    EXPECT_TRUE(r.ok());
    EXPECT_NEAR(r.objective, 17.0140172891520, 1e-6);
}

} // namespace
} // namespace smf::batch
