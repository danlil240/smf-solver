// Vec's elementary functions against the C++ library, the same in every width, and the derivatives of templated blocks.
#include "smf/batch/block_function.hpp"
#include "smf/batch/registers.hpp"
#include "smf/types.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace smf::batch {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
const double kNaN = std::numeric_limits<double>::quiet_NaN();

bool same(double a, double b) {
    return (std::isnan(a) && std::isnan(b)) || smf::bit_cast<std::uint64_t>(a) == smf::bit_cast<std::uint64_t>(b);
}

/// f(Vec, Vec) at every pair of x and y, W at a time.
template <int W, class F>
std::vector<double> in_lanes(F f, const std::vector<double> &x, const std::vector<double> &y) {
    std::vector<double> out(x.size());
    for (std::size_t i = 0; i < x.size(); i += W) {
        alignas(64) double a[W], b[W], r[W];
        for (std::size_t w = 0; w < W; ++w) {
            a[w] = x[(i + w) % x.size()];
            b[w] = y[(i + w) % x.size()];
        }
        f(Vec<W>::load(a), Vec<W>::load(b)).store(r);
        for (std::size_t w = 0; w < W && i + w < x.size(); ++w) out[i + w] = r[w];
    }
    return out;
}

/// The larger one; infinite when e is not a number.
double larger(double worst, double e) {
    return std::isnan(e) ? std::numeric_limits<double>::infinity() : std::max(worst, e);
}

struct Accuracy {
    double absolute = 0.0, relative = 0.0;
};

/// Compares with `exact` and checks that all widths give the same bits.
template <class F, class G>
Accuracy accuracy(F f, G exact, const std::vector<double> &x, const std::vector<double> &y) {
    const std::vector<double> r = in_lanes<1>(f, x, y), r2 = in_lanes<2>(f, x, y), r4 = in_lanes<4>(f, x, y),
                              r8 = in_lanes<8>(f, x, y);
    Accuracy worst;
    int different = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        different += !same(r[i], r2[i]) || !same(r[i], r4[i]) || !same(r[i], r8[i]);
        const double e = exact(x[i], y[i]);
        if (same(r[i], e) || r[i] == e) continue;
        const double err = std::fabs(r[i] - e);
        worst.absolute = larger(worst.absolute, err);
        worst.relative = larger(worst.relative, err / std::fabs(e));
    }
    EXPECT_EQ(different, 0);
    return worst;
}

std::vector<double> uniform(double a, double b, std::size_t n = 20000) {
    std::mt19937 gen(5);
    std::uniform_real_distribution<double> d(a, b);
    std::vector<double> x(n);
    for (double &v : x) v = d(gen);
    return x;
}
std::vector<double> powers(double from, double to, std::size_t n = 20000) { // even in the exponent
    std::vector<double> x = uniform(std::log2(from), std::log2(to), n);
    for (double &v : x) v = std::exp2(v);
    return x;
}

TEST(BatchMath, SineAndCosine) {
    const auto s = [](auto a, auto) { return sin(a); };
    const auto c = [](auto a, auto) { return cos(a); };
    const auto es = [](double a, double) { return std::sin(a); };
    const auto ec = [](double a, double) { return std::cos(a); };
    for (const double range : {1.0, 30.0, 9.9e4, 1e12}) { // the last one is left to the C++ library
        const std::vector<double> x = uniform(-range, range);
        EXPECT_LT(accuracy(s, es, x, x).absolute, 4e-16);
        EXPECT_LT(accuracy(c, ec, x, x).absolute, 4e-16);
    }
    // One lane beyond the range of the polynomials leaves the others as they are.
    const std::vector<double> x = {0.5, 1e9, -2.0, kInf, 3.0, kNaN, 1e-300, -7.0};
    EXPECT_LT(accuracy(s, es, x, x).absolute, 4e-16);
    EXPECT_LT(accuracy(c, ec, x, x).absolute, 4e-16);
    // Near multiples of pi/2 the small one of the two keeps its relative accuracy.
    std::vector<double> near;
    for (int k = -100; k <= 100; ++k) near.push_back(k * 1.57079632679489661923);
    EXPECT_LT(accuracy(s, es, near, near).absolute, 4e-16);
    EXPECT_LT(accuracy(c, ec, near, near).absolute, 4e-16);
}

TEST(BatchMath, ArcTangent) {
    const auto f = [](auto a, auto) { return atan(a); };
    const auto e = [](double a, double) { return std::atan(a); };
    for (const std::vector<double> &x :
         {uniform(-5.0, 5.0), powers(1e-300, 1e300), std::vector<double>{0.0, kInf, -kInf, kNaN}})
        EXPECT_LT(accuracy(f, e, x, x).relative, 6e-16);

    const auto f2 = [](auto a, auto b) { return atan2(a, b); };
    const auto e2 = [](double a, double b) { return std::atan2(a, b); };
    std::vector<double> y = uniform(-3.0, 3.0), x = y;
    std::reverse(x.begin(), x.end());
    EXPECT_LT(accuracy(f2, e2, y, x).relative, 8e-16);
    EXPECT_LT(accuracy(f2, e2, {0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0}, {1.0, 0.0, 0.0, -1.0, -1.0, -1.0, 0.0}).relative,
              8e-16);
}

TEST(BatchMath, ExponentialAndLogarithm) {
    const auto ex = [](auto a, auto) { return exp(a); };
    const auto ee = [](double a, double) { return std::exp(a); };
    for (const std::vector<double> &x :
         {uniform(-1.0, 1.0), uniform(-700.0, 709.0), std::vector<double>{0.0, 1000.0, -1000.0, kInf, -kInf, kNaN}})
        EXPECT_LT(accuracy(ex, ee, x, x).relative, 8e-16);
    const std::vector<double> tiny = uniform(-745.0, -708.0); // subnormal results
    EXPECT_LT(accuracy(ex, ee, tiny, tiny).absolute, 1e-322);

    const auto lg = [](auto a, auto) { return log(a); };
    const auto el = [](double a, double) { return std::log(a); };
    for (const std::vector<double> &x :
         {uniform(0.5, 2.0), powers(1e-320, 1e308), std::vector<double>{0.0, 1.0, -1.0, 5e-324, kInf, -kInf, kNaN}})
        EXPECT_LT(accuracy(lg, el, x, x).relative, 8e-16);
}

TEST(BatchMath, LibraryFunctionsPerLane) {
    const std::vector<double> x = uniform(-0.99, 0.99, 64), y = uniform(0.1, 4.0, 64);
#define SMF_CHECK(fn) \
    EXPECT_EQ(        \
        accuracy([](auto a, auto) { return fn(a); }, [](double a, double) { return std::fn(a); }, x, x).absolute, 0.0)
    SMF_CHECK(asin);
    SMF_CHECK(acos);
    SMF_CHECK(sinh);
    SMF_CHECK(cosh);
    SMF_CHECK(tanh);
    SMF_CHECK(asinh);
    SMF_CHECK(atanh);
    SMF_CHECK(expm1);
    SMF_CHECK(log1p);
#undef SMF_CHECK
    EXPECT_EQ(
        accuracy([](auto a, auto b) { return pow(a, b); }, [](double a, double b) { return std::pow(a, b); }, y, x)
            .absolute,
        0.0);
    EXPECT_EQ(
        accuracy([](auto a, auto b) { return hypot(a, b); }, [](double a, double b) { return std::hypot(a, b); }, y, x)
            .absolute,
        0.0);
}

TEST(BatchMath, Arithmetic) {
    const std::vector<double> x = uniform(-9.0, 9.0, 257), y = powers(1e-3, 1e3, 257);
    const auto check = [&](auto f, auto g) { EXPECT_EQ(accuracy(f, g, x, y).absolute, 0.0); };
    check([](auto a, auto b) { return a + b; }, [](double a, double b) { return a + b; });
    check([](auto a, auto b) { return a - b; }, [](double a, double b) { return a - b; });
    check([](auto a, auto b) { return a * b; }, [](double a, double b) { return a * b; });
    check([](auto a, auto b) { return a / b; }, [](double a, double b) { return a / b; });
    check([](auto a, auto) { return -a; }, [](double a, double) { return -a; });
    check([](auto a, auto) { return abs(a); }, [](double a, double) { return std::fabs(a); });
    check([](auto, auto b) { return sqrt(b); }, [](double, double b) { return std::sqrt(b); });
    check([](auto a, auto b) { return min(a, b); }, [](double a, double b) { return std::min(a, b); });
    check([](auto a, auto b) { return max(a, b); }, [](double a, double b) { return std::max(a, b); });
    check([](auto a, auto b) { return copysign(b, a); }, [](double a, double b) { return std::copysign(b, a); });
    check([](auto a, auto b) { return select(a < b, a, b * a); }, [](double a, double b) { return a < b ? a : b * a; });
    check([](auto, auto b) { return mantissa(b); },
          [](double, double b) {
              int e;
              return 2.0 * std::frexp(b, &e);
          });
    check([](auto, auto b) { return exponent(b); }, [](double, double b) { return std::floor(std::log2(b)); });
}

template <int W> void masks() {
    for (unsigned bits = 0; bits < 1u << W; ++bits) {
        bool b[W];
        for (int w = 0; w < W; ++w) b[w] = bits >> w & 1;
        alignas(64) double r[W];
        select(Mask<W>::from(b), Vec<W>(1.0), Vec<W>(2.0)).store(r);
        int wrong = 0;
        for (int w = 0; w < W; ++w) wrong += r[w] != (b[w] ? 1.0 : 2.0);
        EXPECT_EQ(wrong, 0);
        EXPECT_EQ(all(Mask<W>::from(b)), bits == (1u << W) - 1);
    }
}
TEST(BatchMath, Masks) {
    masks<1>();
    masks<2>();
    masks<4>();
    masks<8>();
}

/// The functions that generated code calls give the same as those of Vec.
template <int W> void registers_agree() {
    namespace r = registers;
    alignas(64) double a[W], b[W], u[W], v[W];
    for (int w = 0; w < W; ++w) {
        a[w] = 0.3 * w - 0.8;
        b[w] = 1.5 - 0.25 * w;
    }
    const auto check = [&](r::Register<W> got, Vec<W> want) {
        r::store(u, got);
        want.store(v);
        int wrong = 0;
        for (int w = 0; w < W; ++w) wrong += !same(u[w], v[w]);
        EXPECT_EQ(wrong, 0);
    };
    const r::Register<W> x = r::load<W>(a), y = r::load<W>(b);
    const Vec<W> p = Vec<W>::load(a), q = Vec<W>::load(b);
    check(r::add(x, y), p + q);
    check(r::sub(x, y), p - q);
    check(r::mul(x, y), p * q);
    check(r::div(x, y), p / q);
    check(r::neg(x), -p);
    check(r::set<W>(0.1), Vec<W>(0.1));
    check(r::sqrt(r::abs(y)), sqrt(abs(q)));
    check(r::min(x, y), min(p, q));
    check(r::max(x, y), max(p, q));
    check(r::sign(x), select(Vec<W>(0.0) < p, Vec<W>(1.0), select(p < Vec<W>(0.0), Vec<W>(-1.0), Vec<W>(0.0))));
    const Vec<W> one = 1.0, zero = 0.0;
    check(r::lt(x, y), select(p < q, one, zero));
    check(r::le(x, x), one);
    check(r::eq(x, y), select((p < q) | (q < p), zero, one));
    check(r::ne(x, r::set<W>(a[0])), select(Vec<W>(a[0]) < p, one, zero)); // the first lane has the smallest value
    check(r::logic_not(r::lt(x, y)), select(p < q, zero, one));
    check(r::logic_and(x, r::set<W>(2.0)), one);
    check(r::logic_and(x, r::set<W>(0.0)), zero);
    check(r::logic_or(r::set<W>(0.0), r::lt(y, x)), select(q < p, one, zero));
    check(r::logic_or(x, y), one);
    check(r::if_else_zero(r::lt(x, y), x), select(p < q, p, zero));
    r::Register<W> s, c;
    r::sincos(x, s, c);
    check(s, sin(p));
    check(c, cos(p));
    check(r::tan(x), tan(p));
    check(r::atan(x), atan(p));
    check(r::atan2(x, y), atan2(p, q));
    check(r::exp(x), exp(p));
    check(r::log(y), log(q));
    check(r::tanh(x), tanh(p));
    check(r::pow(r::abs(y), x), pow(abs(q), p));
    check(r::hypot(x, y), hypot(p, q));
}
TEST(BatchMath, Registers) {
    registers_agree<1>();
    registers_agree<2>();
    registers_agree<4>();
    registers_agree<8>();
}

// Every function a templated block can use.
struct Everything {
    static constexpr int num_vars = 4, num_params = 2, num_rows = 9;
    template <class T, class P> static void eval(const T *x, const P *p, T &f, T *g) {
        f = x[0] * x[1] * x[2] + p[0] * x[3] * x[3] - 2.0 / x[0] + exp(x[1] * 0.5);
        g[0] = sin(x[0]) * cos(x[1] + p[1]);
        g[1] = tan(x[2] * 0.3) - atan(x[0] / x[1]);
        g[2] = atan2(x[0] - 2.0, x[3] * x[1]);
        g[3] = sqrt(x[0] * x[0] + x[1] * x[1] + 0.5);
        g[4] = log(1.0 + x[2] * x[2]) - 3.0;
        g[5] = asin(0.3 * x[2]) + acos(0.2 * x[3]);
        g[6] = sinh(x[0]) - cosh(x[1]) * tanh(x[2]);
        g[7] = pow(x[0], 2.5) / (p[1] - x[3]);
        g[8] = x[0] + 2.0 * x[3] - p[0];
        g[8] += x[1];
        g[8] *= 0.5;
    }
};

TEST(BatchMath, TemplatedBlock) {
    const std::vector<double> x = {0.8, 1.3, -0.7, 0.4}, p = {1.7, 2.9};
    const BlockType t = block_type<Everything, 8>(), narrow = block_type<Everything, 2>();
    EXPECT_LT(derivative_error(t, x, p), 1e-8); // in every width
    for (const int w : {1, 2, 4, 8}) {
        EXPECT_TRUE(t.with_lanes(w).values && t.with_lanes(w).derivatives);
        EXPECT_EQ(narrow.with_lanes(w).values != nullptr, w <= 2);
    }
    int linear = 0; // row 8 is linear in x0, x1, x3 and does not depend on x2
    for (std::size_t e = 0; e < t.jac_row.size(); ++e) linear += t.jac_row[e] == 8;
    EXPECT_EQ(linear, 3);
}

struct Powers { // exponents whose derivatives are zero times infinity at x = 0 by the general rule
    static constexpr int num_vars = 2, num_params = 0, num_rows = 3;
    template <class T, class P> static void eval(const T *x, const P *, T &f, T *g) {
        f = pow(x[0], 2.0) * x[1];
        g[0] = pow(x[0], 0.0) * x[1];
        g[1] = pow(x[0], 1.0) * x[1];
        g[2] = pow(x[0] * x[1], 1.0) + pow(x[0] * x[1], 0.0);
    }
};

TEST(BatchMath, PowersAtZero) {
    const BlockType t = block_type<Powers, 8>();
    EXPECT_LT(derivative_error(t, std::vector<double>{0.0, 0.7}, {}), 1e-8);
    EXPECT_LT(derivative_error(t, std::vector<double>{-1.3, 0.7}, {}), 1e-8);
}

struct OneRow { // linear: no Hessian
    static constexpr int num_vars = 2, num_params = 0, num_rows = 1;
    template <class T, class P> static void eval(const T *x, const P *, T &, T *g) { g[0] = 3.0 * x[0] - x[1]; }
};

TEST(BatchMath, WrongDerivativesAreFound) {
    const BlockType good = block_type<OneRow>();
    EXPECT_TRUE(good.hess_row.empty());
    const std::vector<double> x = {0.4, -1.1};
    EXPECT_LT(derivative_error(good, x, {}), 1e-9);

    BlockType wrong = good;
    wrong.with_lanes(2).derivatives = [](const double *const *, double *const *res) {
        for (int w = 0; w < 2; ++w) {
            res[0][w] = res[0][2 + w] = 0.0;
            res[1][w] = 3.0;
            res[1][2 + w] = 1.0;
        }
    };
    EXPECT_GT(derivative_error(wrong, x, {}), 0.5);
    wrong.with_lanes(2).derivatives = [](const double *const *, double *const *res) {
        for (int w = 0; w < 2; ++w) {
            res[0][w] = res[0][2 + w] = 0.0;
            res[1][w] = kNaN;
            res[1][2 + w] = -1.0;
        }
    };
    EXPECT_EQ(derivative_error(wrong, x, {}), kInf);

    BlockType missing = block_type<Everything>(); // an entry of the Jacobian that is not in the pattern
    missing.jac_col[0] = (missing.jac_col[0] + 2) % 4;
    const std::vector<double> y = {0.8, 1.3, -0.7, 0.4}, p = {1.7, 2.9};
    EXPECT_GT(derivative_error(missing, y, p), 0.01);

    EXPECT_THROW(derivative_error(good, p, p), std::invalid_argument);
    BlockType empty = good;
    empty.functions = {};
    EXPECT_THROW(derivative_error(empty, x, {}), std::invalid_argument);
}

} // namespace
} // namespace smf::batch
