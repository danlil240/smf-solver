// The factorization of W matrices with one pattern in SIMD lanes.
#include "batch/lane_ldlt.hpp"
#include "smf/scalar_ldlt.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <utility>
#include <vector>

namespace smf::batch {
namespace {

struct Pattern {
    CscLower lower;   ///< without values
    int negative = 0; ///< rows with a negative diagonal
    ScalarLdlt analysis;
};

using Entries = std::map<std::pair<int, int>, int>; ///< keys: (col, row) of the lower triangle

/// [H A'; A -D] of size nx + m with these entries.
Pattern analysed(int nx, int m, const Entries &e) {
    Pattern p;
    p.negative = m;
    p.lower.n = nx + m;
    p.lower.col_ptr.assign(static_cast<std::size_t>(p.lower.n) + 1, 0);
    for (const auto &[cr, v] : e) {
        ++p.lower.col_ptr[static_cast<std::size_t>(cr.first) + 1];
        p.lower.row_idx.push_back(cr.second);
    }
    for (std::size_t j = 0; j < static_cast<std::size_t>(p.lower.n); ++j) p.lower.col_ptr[j + 1] += p.lower.col_ptr[j];
    p.lower.values.assign(p.lower.row_idx.size(), 1.0);
    EXPECT_EQ(p.analysis.analyse(p.lower), ErrorCode::Success);
    return p;
}

/// Quasi-definite, with a chain in H (long supernodes) and random entries.
Pattern pattern(int nx, int m, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> col(0, nx - 1);
    Entries e;
    for (int i = 0; i < nx; ++i)
        for (int j = i; j < std::min(nx, i + 4); ++j) e[{i, j}] = 0;
    for (int k = 0; k < nx / 4; ++k) {
        const int i = col(gen), j = col(gen);
        e[{std::min(i, j), std::max(i, j)}] = 0;
    }
    for (int r = 0; r < m; ++r) {
        for (int k = 0; k < 3; ++k) e[{col(gen), nx + r}] = 0;
        e[{nx + r, nx + r}] = 0;
    }
    return analysed(nx, m, e);
}

/// Dense blocks of these sizes, all coupled with every one of the last `border` rows, which are coupled with each
/// other.
Pattern blocks(const std::vector<int> &sizes, int border) {
    Entries e;
    int n = 0;
    for (const int size : sizes) n += size;
    const int end = n + border;
    int first = 0;
    const auto dense = [&](int size) {
        for (int i = first; i < first + size; ++i) {
            for (int j = i; j < first + size; ++j) e[{i, j}] = 0;
            for (int j = std::max(n, i); j < end; ++j) e[{i, j}] = 0;
        }
        first += size;
    };
    for (const int size : sizes) dense(size);
    dense(border);
    return analysed(end, 0, e);
}

/// Values of one lane: random, with a diagonal that makes both blocks definite.
std::vector<double> values(const Pattern &p, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> val(-1.0, 1.0);
    const int nx = p.lower.n - p.negative;
    std::vector<double> v(p.lower.row_idx.size()), sum(static_cast<std::size_t>(p.lower.n), 0.5);
    std::vector<std::size_t> diagonal(sum.size());
    for (std::size_t c = 0; c < sum.size(); ++c)
        for (auto k = static_cast<std::size_t>(p.lower.col_ptr[c]);
             k < static_cast<std::size_t>(p.lower.col_ptr[c + 1]); ++k) {
            const auto r = static_cast<std::size_t>(p.lower.row_idx[k]);
            if (r == c) {
                diagonal[c] = k;
                continue;
            }
            v[k] = val(gen);
            if (static_cast<int>(r) < nx) {
                sum[r] += std::fabs(v[k]);
                sum[c] += std::fabs(v[k]);
            }
        }
    for (std::size_t c = 0; c < sum.size(); ++c) v[diagonal[c]] = static_cast<int>(c) < nx ? sum[c] : -0.01;
    return v;
}

/// Solutions of every lane for right-hand sides A * (1, 1.01, 1.02, ...), and the largest error.
template <int W> struct Solution {
    std::vector<std::vector<double>> x; ///< by lanes
    double error = 0.0;
    int wrong_inertia = 0, not_finite = 0;

    Solution(const Pattern &p, const std::vector<std::vector<double>> &a) : x(W) {
        const LaneSymbolic s(p.analysis.symbolic());
        LaneLdlt<W> f(s);
        const auto n = static_cast<std::size_t>(p.lower.n);
        AlignedArray A(p.lower.row_idx.size() * W), b(n * W), work(n * W);
        std::vector<double> want(n);
        for (std::size_t i = 0; i < n; ++i) want[i] = 1.0 + 0.01 * static_cast<double>(i % 17);
        for (std::size_t w = 0; w < W; ++w)
            for (std::size_t c = 0; c < n; ++c)
                for (auto k = static_cast<std::size_t>(p.lower.col_ptr[c]);
                     k < static_cast<std::size_t>(p.lower.col_ptr[c + 1]); ++k) {
                    const auto r = static_cast<std::size_t>(p.lower.row_idx[k]);
                    A.data()[k * W + w] = a[w][k];
                    b.data()[r * W + w] += a[w][k] * want[c];
                    if (r != c) b.data()[c * W + w] += a[w][k] * want[r];
                }
        for (int repeat = 0; repeat < 2; ++repeat) f.factor(A.data()); // the second one finds used storage
        f.solve(b.data(), work.data());
        for (std::size_t w = 0; w < W; ++w) {
            wrong_inertia += f.negative(static_cast<int>(w)) != p.negative;
            not_finite += !f.finite(static_cast<int>(w));
            for (std::size_t i = 0; i < n; ++i) {
                x[w].push_back(b.data()[i * W + w]);
                const double e = std::fabs(x[w][i] - want[i]);
                if (f.finite(static_cast<int>(w)))
                    error = std::isnan(e) ? std::numeric_limits<double>::infinity() : std::max(error, e);
            }
        }
    }
};

TEST(BatchLdlt, SolvesInEveryWidth) {
    std::vector<Pattern> patterns;
    for (const auto &[nx, m] :
         {std::pair{1, 0}, std::pair{6, 2}, std::pair{40, 0}, std::pair{90, 35}, std::pair{400, 150}})
        patterns.push_back(pattern(nx, m, static_cast<unsigned>(nx)));
    // Small leaves of the elimination tree, and small systems without any.
    for (const int border : {0, 1, 3, 9}) {
        for (int size = 1; size <= 5; ++size) {
            patterns.push_back(blocks({size}, border));
            patterns.push_back(blocks(std::vector<int>(12, size), border));
        }
        patterns.push_back(blocks({4, 1, 3, 9, 2, 2, 4, 1, 6, 3}, border));
    }
    for (const Pattern &p : patterns) {
        std::vector<std::vector<double>> a;
        for (unsigned w = 0; w < 8; ++w) a.push_back(values(p, 100 + w));
        const Solution<8> r8(p, a);
        const Solution<4> r4(p, a);
        const Solution<2> r2(p, a);
        const Solution<1> r1(p, a);
        EXPECT_LT(std::max({r8.error, r4.error, r2.error, r1.error}), 1e-9);
        EXPECT_EQ(r8.wrong_inertia + r4.wrong_inertia + r2.wrong_inertia + r1.wrong_inertia, 0);
        EXPECT_EQ(r8.not_finite + r4.not_finite + r2.not_finite + r1.not_finite, 0);
        // A lane does not notice how many others there are.
        EXPECT_TRUE(r8.x[0] == r1.x[0]);
        EXPECT_TRUE(r8.x[1] == r2.x[1]);
        EXPECT_TRUE(r8.x[3] == r4.x[3]);
    }
}

TEST(BatchLdlt, ABrokenLaneStaysAlone) {
    const Pattern p = pattern(60, 20, 3);
    std::vector<std::vector<double>> a;
    for (unsigned w = 0; w < 8; ++w) a.push_back(values(p, w));
    const Solution<8> good(p, a);
    EXPECT_EQ(good.not_finite, 0);
    for (const double bad : {0.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        std::vector<std::vector<double>> b = a;
        std::fill(b[5].begin(), b[5].end(), bad);
        const Solution<8> r(p, b);
        EXPECT_EQ(r.not_finite, 1);
        for (const std::size_t w : {0, 1, 2, 3, 4, 6, 7}) EXPECT_TRUE(r.x[w] == good.x[w]);
    }
}

TEST(BatchLdlt, CountsNegativePivots) {
    const Pattern p = pattern(30, 10, 4);
    std::vector<std::vector<double>> a;
    for (unsigned w = 0; w < 4; ++w) a.push_back(values(p, w));
    for (double &v : a[2]) v = -v; // the signs of all pivots change
    const LaneSymbolic s(p.analysis.symbolic());
    LaneLdlt<4> f(s);
    AlignedArray A(a[0].size() * 4);
    for (std::size_t k = 0; k < a[0].size(); ++k)
        for (std::size_t w = 0; w < 4; ++w) A.data()[k * 4 + w] = a[w][k];
    f.factor(A.data());
    EXPECT_EQ(f.negative(0), 10);
    EXPECT_EQ(f.negative(1), 10);
    EXPECT_EQ(f.negative(2), 30);
    EXPECT_EQ(f.negative(3), 10);
}

} // namespace
} // namespace smf::batch
