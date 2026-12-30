// The batch solver on small problems with known solutions, and on trajectories that avoid obstacles.
#include "smf/batch/batch_solver.hpp"
#include "batch/cache.hpp"
#include "batch/lane_worker.hpp"
#include "smf/batch/block_function.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace smf::batch {
namespace {

constexpr double kInf = 1e20;

/// The numbers of one problem, and the Problem that refers to them.
struct Data {
    std::vector<double> start, x_lower, x_upper, row_lower, row_upper, params;
    operator Problem() const { return {start, x_lower, x_upper, row_lower, row_upper, params}; }
};
template <class D = Data> std::vector<Problem> problems(const std::vector<D> &d) { return {d.begin(), d.end()}; }

/// A problem that starts from the solution of a similar one.
struct Warm : Data {
    std::vector<double> row_mult, x_lower_mult, x_upper_mult;
    Warm(const Data &d, const Result &r)
        : Data(d), row_mult(r.row_mult), x_lower_mult(r.x_lower_mult), x_upper_mult(r.x_upper_mult) {
        start = r.x;
    }
    operator Problem() const {
        Problem p = static_cast<const Data &>(*this);
        p.row_mult = row_mult;
        p.x_lower_mult = x_lower_mult;
        p.x_upper_mult = x_upper_mult;
        return p;
    }
};

std::vector<int> count(int from, int n) {
    std::vector<int> v;
    for (int k = 0; k < n; ++k) v.push_back(from + k);
    return v;
}

/// One block of type F on all variables, rows and parameters, for up to 8 lanes in every build.
template <class F> Structure single() {
    return {F::num_vars,
            F::num_rows,
            F::num_params,
            {block_type<F, 8>()},
            {{0, count(0, F::num_vars), count(0, F::num_rows), count(0, F::num_params)}}};
}

/// Largest violation of the optimality conditions by x and the multipliers of a result, computed from the blocks.
double kkt_error(const Structure &s, const Data &d, const Result &r) {
    std::vector<double> stationarity(r.x.size()), rows(r.row_mult.size());
    struct Array { // on a 64-byte boundary
        std::vector<double> room;
        double *p;
        explicit Array(std::size_t n) : room(n + 8) {
            p = room.data();
            while (reinterpret_cast<std::uintptr_t>(p) % 64) ++p;
        }
    };
    for (const Block &b : s.blocks) {
        const BlockType &t = s.types[static_cast<std::size_t>(b.type)];
        Array x(b.vars.size()), p(b.params.size()), one(1), l(b.rows.size()), f(1), g(b.rows.size());
        Array gf(b.vars.size()), jac(t.jac_row.size()), hess(t.hess_row.size());
        for (std::size_t k = 0; k < b.vars.size(); ++k) x.p[k] = r.x[static_cast<std::size_t>(b.vars[k])];
        for (std::size_t k = 0; k < b.params.size(); ++k) p.p[k] = d.params[static_cast<std::size_t>(b.params[k])];
        one.p[0] = 1.0;
        const double *arg[4] = {x.p, p.p, one.p, l.p};
        double *value[2] = {f.p, g.p}, *derivative[3] = {gf.p, jac.p, hess.p};
        t.with_lanes(1).values(arg, value);
        t.with_lanes(1).derivatives(arg, derivative);
        for (std::size_t k = 0; k < b.rows.size(); ++k) rows[static_cast<std::size_t>(b.rows[k])] = g.p[k];
        for (std::size_t k = 0; k < b.vars.size(); ++k) stationarity[static_cast<std::size_t>(b.vars[k])] += gf.p[k];
        for (std::size_t e = 0; e < t.jac_row.size(); ++e)
            stationarity[static_cast<std::size_t>(b.vars[static_cast<std::size_t>(t.jac_col[e])])] +=
                jac.p[e] * r.row_mult[static_cast<std::size_t>(b.rows[static_cast<std::size_t>(t.jac_row[e])])];
    }
    double worst = 0.0;
    const auto at_most_zero = [&](double v) { worst = std::isnan(v) ? kInf : std::max(worst, v); };
    const auto bound = [&](double v, double lower, double upper, double mult_lower, double mult_upper) {
        at_most_zero(lower - v);
        at_most_zero(v - upper);
        at_most_zero(-mult_lower);
        at_most_zero(-mult_upper);
        if (lower < upper) {
            at_most_zero(lower > -1e19 ? mult_lower * (v - lower) : mult_lower);
            at_most_zero(upper < 1e19 ? mult_upper * (upper - v) : mult_upper);
        }
    };
    for (std::size_t k = 0; k < r.x.size(); ++k) {
        bound(r.x[k], d.x_lower[k], d.x_upper[k], r.x_lower_mult[k], r.x_upper_mult[k]);
        if (d.x_lower[k] < d.x_upper[k])
            at_most_zero(std::fabs(stationarity[k] - r.x_lower_mult[k] + r.x_upper_mult[k]));
    }
    for (std::size_t k = 0; k < rows.size(); ++k)
        bound(rows[k], d.row_lower[k], d.row_upper[k], std::max(-r.row_mult[k], 0.0), std::max(r.row_mult[k], 0.0));
    return worst;
}

void expect_same(const Result &a, const Result &b) { // bit for bit
    EXPECT_EQ(static_cast<int>(a.status), static_cast<int>(b.status));
    EXPECT_EQ(a.iterations, b.iterations);
    EXPECT_EQ(a.factorizations, b.factorizations);
    EXPECT_EQ(a.objective, b.objective);
    EXPECT_TRUE(a.x == b.x);
    EXPECT_TRUE(a.row_mult == b.row_mult);
    EXPECT_TRUE(a.x_lower_mult == b.x_lower_mult);
    EXPECT_TRUE(a.x_upper_mult == b.x_upper_mult);
}

// ---- Problems 71, 43, 100 and 2 of Hock and Schittkowski's collection ----

struct Hs071 {
    static constexpr int num_vars = 4, num_params = 0, num_rows = 2;
    template <class T, class P> static void eval(const T *x, const P *, T &f, T *g) {
        f = x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2];
        g[0] = x[0] * x[1] * x[2] * x[3];
        g[1] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    }
    static Data data() { return {{1, 5, 5, 1}, {1, 1, 1, 1}, {5, 5, 5, 5}, {25, 40}, {kInf, 40}, {}}; }
};

struct Hs043 {
    static constexpr int num_vars = 4, num_params = 0, num_rows = 3;
    template <class T, class P> static void eval(const T *x, const P *, T &f, T *g) {
        const T a = x[0] * x[0], b = x[1] * x[1], c = x[2] * x[2], d = x[3] * x[3];
        f = a + b + 2.0 * c + d - 5.0 * x[0] - 5.0 * x[1] - 21.0 * x[2] + 7.0 * x[3];
        g[0] = a + b + c + d + x[0] - x[1] + x[2] - x[3];
        g[1] = a + 2.0 * b + c + 2.0 * d - x[0] - x[3];
        g[2] = 2.0 * a + b + c + 2.0 * x[0] - x[1] - x[3];
    }
    static Data data() {
        return {{0, 0, 0, 0},
                std::vector<double>(4, -kInf),
                std::vector<double>(4, kInf),
                std::vector<double>(3, -kInf),
                {8, 10, 5},
                {}};
    }
};

struct Hs100 {
    static constexpr int num_vars = 7, num_params = 0, num_rows = 4;
    template <class T, class P> static void eval(const T *x, const P *, T &f, T *g) {
        const auto sq = [](const T &v) { return v * v; };
        f = sq(x[0] - 10.0) + 5.0 * sq(x[1] - 12.0) + sq(sq(x[2])) + 3.0 * sq(x[3] - 11.0) +
            10.0 * sq(x[4]) * sq(sq(x[4])) + 7.0 * sq(x[5]) + sq(sq(x[6])) - 4.0 * x[5] * x[6] - 10.0 * x[5] -
            8.0 * x[6];
        g[0] = 2.0 * sq(x[0]) + 3.0 * sq(sq(x[1])) + x[2] + 4.0 * sq(x[3]) + 5.0 * x[4];
        g[1] = 7.0 * x[0] + 3.0 * x[1] + 10.0 * sq(x[2]) + x[3] - x[4];
        g[2] = 23.0 * x[0] + sq(x[1]) + 6.0 * sq(x[5]) - 8.0 * x[6];
        g[3] = 4.0 * sq(x[0]) + sq(x[1]) - 3.0 * x[0] * x[1] + 2.0 * sq(x[2]) + 5.0 * x[5] - 11.0 * x[6];
    }
    static Data data() {
        return {{1, 2, 0, 4, 0, 1, 1},        std::vector<double>(7, -kInf),
                std::vector<double>(7, kInf), std::vector<double>(4, -kInf),
                {127, 282, 196, 0},           {}};
    }
};

struct Rosenbrock { // bounds only
    static constexpr int num_vars = 2, num_params = 1, num_rows = 0;
    template <class T, class P> static void eval(const T *x, const P *p, T &f, T *) {
        const T a = x[1] - x[0] * x[0], b = 1.0 - x[0];
        f = p[0] * a * a + b * b;
    }
    static Data data(double lower) { return {{-2, 1}, {-kInf, lower}, {kInf, kInf}, {}, {}, {100}}; }
};

void known_solutions(int lanes) {
    const auto check = [lanes](const Structure &s, const Data &d, double objective, double tol) {
        Options o;
        o.lanes = lanes;
        BatchSolver solver(s, d, o);
        EXPECT_EQ(solver.lanes(), lanes);
        const Problem p = d;
        const std::vector<Result> r = solver.solve({&p, 1});
        EXPECT_EQ(r.size(), std::size_t{1});
        EXPECT_EQ(std::string(to_string(r[0].status)), std::string(to_string(Status::Solved)));
        EXPECT_NEAR(r[0].objective, objective, tol);
        EXPECT_LT(r[0].violation, 2e-6); // bounds are relaxed by 1e-8 of their size, as in IPOPT
        EXPECT_LT(kkt_error(s, d, r[0]), 2e-6);
        EXPECT_EQ(r[0].starts, 1);
        EXPECT_GE(r[0].factorizations, r[0].iterations);
        return r[0];
    };
    const Result r = check(single<Hs071>(), Hs071::data(), 17.0140172891520, 1e-6);
    const double x[] = {1.0, 4.74299963, 3.82114998, 1.37940829}, lambda[] = {-0.55229366, 0.16146856},
                 z[] = {1.08787121, 0.0, 0.0, 0.0};
    for (std::size_t k = 0; k < 4; ++k) EXPECT_NEAR(r.x[k], x[k], 1e-6);
    for (std::size_t k = 0; k < 2; ++k) EXPECT_NEAR(r.row_mult[k], lambda[k], 1e-6);
    for (std::size_t k = 0; k < 4; ++k) EXPECT_NEAR(r.x_lower_mult[k], z[k], 1e-6);
    EXPECT_LT(r.iterations, 12);

    check(single<Hs043>(), Hs043::data(), -44.0, 1e-5);
    check(single<Hs100>(), Hs100::data(), 680.6300573, 1e-5);
    check(single<Rosenbrock>(), Rosenbrock::data(-1.5), 0.0, 1e-8); // problem 1
    check(single<Rosenbrock>(), Rosenbrock::data(1.5), 4.9412293,
          1e-6); // problem 2: the local minimum on the start's side
}
TEST(BatchSolver, KnownSolutions) {
    for (const int lanes : {1, 2, 4, 8}) known_solutions(lanes);
}

TEST(BatchSolver, FixedVariablesAndFreeRows) {
    const Structure s = single<Hs071>();
    Data d = Hs071::data();
    d.x_lower[0] = d.x_upper[0] = 1.0; // the value in the solution
    d.start[0] = 3.0;                  // ignored
    BatchSolver solver(s, d);
    const Problem p = d;
    const Result r = solver.solve({&p, 1})[0];
    EXPECT_TRUE(r.ok());
    EXPECT_NEAR(r.objective, 17.0140172891520, 1e-6);
    EXPECT_EQ(r.x[0], 1.0);
    EXPECT_EQ(r.x_lower_mult[0], 0.0);
    EXPECT_EQ(r.x_upper_mult[0], 0.0);
    EXPECT_LT(kkt_error(s, d, r), 2e-6);

    Data free = Hs071::data();
    free.row_lower[0] = -kInf; // now both sides are infinite
    BatchSolver other(s, free);
    const Problem q = free;
    const Result u = other.solve({&q, 1})[0];
    EXPECT_TRUE(u.ok());
    EXPECT_LT(u.objective, 17.0);
    EXPECT_NEAR(u.row_mult[0], 0.0, 1e-7);
    EXPECT_LT(kkt_error(s, free, u), 2e-6);
}

TEST(BatchSolver, DependentEqualityRows) {
    Structure s = single<Hs071>();
    s.num_rows = 4;
    s.blocks.push_back({0, {0, 1, 2, 3}, {2, 3}, {}}); // the same functions again: twice the objective and the rows
    Data d = Hs071::data();
    d.row_lower = {25, 40, 25, 40};
    d.row_upper = {kInf, 40, kInf, 40};
    BatchSolver solver(s, d);
    const Problem p = d;
    const Result r = solver.solve({&p, 1})[0];
    EXPECT_TRUE(r.ok());
    EXPECT_NEAR(r.objective, 2 * 17.0140172891520, 1e-5);
    EXPECT_LT(kkt_error(s, d, r), 1e-5);
}

struct CircleAndLine { // x^2 + y^2 = 1 and x + y >= p
    static constexpr int num_vars = 2, num_params = 1, num_rows = 2;
    template <class T, class P> static void eval(const T *x, const P *p, T &f, T *g) {
        f = x[0] * p[0];
        g[0] = x[0] * x[0] + x[1] * x[1];
        g[1] = x[0] + x[1] - p[0];
    }
    static Data data(double p) { return {{0.5, 0.5}, {-10, -10}, {10, 10}, {1, 0}, {1, kInf}, {p}}; }
};

TEST(BatchSolver, InfeasibleProblem) {
    const std::vector<Data> d = {CircleAndLine::data(1.2), CircleAndLine::data(3.0), CircleAndLine::data(0.3)};
    BatchSolver solver(single<CircleAndLine>(), d[0]);
    const std::vector<Result> r = solver.solve(problems(d));
    EXPECT_TRUE(r[0].ok());
    EXPECT_TRUE(r[2].ok());
    EXPECT_EQ(std::string(to_string(r[1].status)), std::string(to_string(Status::Infeasible)));
    EXPECT_GT(r[1].violation, 0.1);
    EXPECT_EQ(r[1].starts, 2);
    EXPECT_FALSE(r[1].ok());
    EXPECT_EQ(solver.stats().restarts, 1);
}

struct NoSolution { // x^2 + p = 0
    static constexpr int num_vars = 1, num_params = 1, num_rows = 1;
    template <class T, class P> static void eval(const T *x, const P *p, T &f, T *g) {
        f = x[0] * x[0];
        g[0] = x[0] * x[0] + p[0];
    }
};

TEST(BatchSolver, InfeasibleByFar) {
    std::vector<Data> d;
    for (const double p : {1.0, 1e3, 1e5, 1e7}) d.push_back({{3}, {-kInf}, {kInf}, {0}, {0}, {p}});
    Options o;
    o.attempts = 1;
    BatchSolver solver(single<NoSolution>(), d[0], o);
    const std::vector<Result> r = solver.solve(problems(d));
    for (std::size_t i = 0; i < d.size(); ++i) {
        EXPECT_EQ(std::string(to_string(r[i].status)), std::string(to_string(Status::Infeasible)));
        EXPECT_NEAR(r[i].x[0], 0.0, 1e-2);
        EXPECT_NEAR(r[i].violation / d[i].params[0], 1.0, 1e-3);
    }
}

struct Wachter { // Wächter and Biegler's example on which line search methods without a restoration phase fail
    static constexpr int num_vars = 3, num_params = 0, num_rows = 2;
    template <class T, class P> static void eval(const T *x, const P *, T &f, T *g) {
        f = x[0] + 0.0;
        g[0] = x[0] * x[0] - x[1] - 1.0;
        g[1] = x[0] - x[2] - 0.5;
    }
    static Data data() { return {{-4, 1, 1}, {-kInf, 0, 0}, {kInf, kInf, kInf}, {0, 0}, {0, 0}, {}}; }
};

TEST(BatchSolver, RestorationPhase) {
    const Structure s = single<Wachter>();
    const Data d = Wachter::data();
    BatchSolver solver(s, d);
    const Problem p = d;
    const Result r = solver.solve({&p, 1})[0];
    EXPECT_TRUE(r.ok());
    EXPECT_NEAR(r.objective, 1.0, 1e-6);
    EXPECT_LT(kkt_error(s, d, r), 1e-5);
}

struct FarBounds { // x[0] and the row end on their bounds
    static constexpr int num_vars = 3, num_params = 1, num_rows = 1;
    template <class T, class P> static void eval(const T *x, const P *, T &f, T *g) {
        const T a = x[2] - 1.0;
        f = 2.0 * x[0] + 3.0 * x[1] + a * a;
        g[0] = x[1] + x[2];
    }
    static Data data(double bound) {
        return {{bound + 5.0, bound + 5.0, 0}, {bound, -kInf, -kInf}, {kInf, kInf, kInf}, {bound}, {kInf}, {0}};
    }
};

// Close to the solution, the distance to a large bound is less than the spacing of the numbers there.
TEST(BatchSolver, DistancesLostToRounding) {
    std::vector<Data> d;
    for (const double bound : {1.0, 1e4, 1e6, 1e7, -1e7, 1e8, -1e8, 1e9}) d.push_back(FarBounds::data(bound));
    for (const int lanes : {1, 4}) {
        Options o;
        o.lanes = lanes;
        o.race = false;
        BatchSolver solver(single<FarBounds>(), d[0], o);
        const std::vector<Result> r = solver.solve(problems(d));
        for (std::size_t i = 0; i < d.size(); ++i) {
            const double bound = d[i].x_lower[0];
            EXPECT_TRUE(r[i].ok());
            EXPECT_EQ(r[i].starts, 1);
            EXPECT_NEAR(r[i].x[0], bound, 2e-4);
            EXPECT_NEAR(r[i].x[1] + r[i].x[2], bound, 2e-4);
            EXPECT_NEAR(r[i].x_lower_mult[0], 2.0, 1e-6);
            EXPECT_NEAR(r[i].row_mult[0], -3.0, 1e-6);
            if (std::fabs(bound) < 5e7) { // beyond, the spacing times the multiplier is more than the tolerance
                EXPECT_EQ(std::string(to_string(r[i].status)), std::string(to_string(Status::Solved)));
            }
        }
    }
}

struct Logarithm {
    static constexpr int num_vars = 1, num_params = 1, num_rows = 1;
    template <class T, class P> static void eval(const T *x, const P *p, T &f, T *g) {
        f = x[0] - log(x[0]);
        g[0] = sqrt(p[0]) * x[0];
    }
};

TEST(BatchSolver, InvalidNumbersStayInTheirLane) {
    Data good{{2}, {-kInf}, {kInf}, {-kInf}, {10}, {1}}, start = good, param = good;
    start.start[0] = -1.0;
    param.params[0] = -1.0;
    BatchSolver solver(single<Logarithm>(), good);
    const std::vector<Result> r = solver.solve(problems({good, start, good, param, good}));
    EXPECT_EQ(std::string(to_string(r[1].status)), std::string(to_string(Status::InvalidNumber)));
    EXPECT_EQ(std::string(to_string(r[3].status)), std::string(to_string(Status::InvalidNumber)));
    EXPECT_EQ(r[3].violation, std::numeric_limits<double>::infinity());
    for (const std::size_t i : {0, 2, 4}) {
        EXPECT_TRUE(r[i].ok());
        EXPECT_NEAR(r[i].x[0], 1.0, 1e-6);
        expect_same(r[i], r[0]);
    }
}

// ---- A vehicle (position, heading; speed and turn rate) that avoids circles ----

struct Step {
    static constexpr int num_vars = 8, num_params = 1, num_rows = 3; // state, controls, next state; time step
    template <class T, class P> static void eval(const T *x, const P *p, T &f, T *g) {
        const T mid = x[2] + 0.5 * p[0] * x[4];
        f = p[0] * (x[3] * x[3] + 0.5 * x[4] * x[4]);
        g[0] = x[0] + p[0] * x[3] * cos(mid) - x[5];
        g[1] = x[1] + p[0] * x[3] * sin(mid) - x[6];
        g[2] = x[2] + p[0] * x[4] - x[7];
    }
};
struct Circle {
    static constexpr int num_vars = 2, num_params = 2, num_rows = 1;
    template <class T, class P> static void eval(const T *x, const P *p, T &, T *g) {
        const T dx = x[0] - p[0], dy = x[1] - p[1];
        g[0] = dx * dx + dy * dy;
    }
};

constexpr int kSteps = 20, kCircles = 3, kVars = 5 * kSteps + 3, kRows = 3 * kSteps + kCircles * (kSteps - 1);

Structure vehicle() {
    Structure s{kVars, kRows, 1 + 2 * kCircles, {block_type<Step, 8>(), block_type<Circle, 8>()}, {}};
    for (int k = 0; k < kSteps; ++k) s.blocks.push_back({0, count(5 * k, 8), count(3 * k, 3), {0}});
    for (int k = 1, row = 3 * kSteps; k < kSteps; ++k)
        for (int c = 0; c < kCircles; ++c, ++row)
            s.blocks.push_back({1, {5 * k, 5 * k + 1}, {row}, {1 + 2 * c, 2 + 2 * c}});
    return s;
}
Data vehicle_data(unsigned seed) {
    std::mt19937 gen(seed);
    const auto uniform = [&](double a, double b) { return a + (b - a) * static_cast<double>(gen()) / 4294967296.0; };
    Data d{{},
           std::vector<double>(kVars, -kInf),
           std::vector<double>(kVars, kInf),
           std::vector<double>(kRows, 0.0),
           std::vector<double>(kRows, 0.0),
           {4.0 / kSteps}};
    for (int c = 0; c < kCircles; ++c) {
        d.params.push_back(1.2 + 1.3 * c + uniform(-0.2, 0.2));
        d.params.push_back(uniform(-0.5, 0.5));
    }
    for (int k = 0; k < kVars; ++k) d.start.push_back(k % 5 == 0 ? 5.0 * (k / 5) / kSteps : k % 5 == 3 ? 1.0 : 0.0);
    for (std::size_t k = 0; k < kSteps; ++k) {
        d.x_lower[5 * k + 3] = 0.0;
        d.x_upper[5 * k + 3] = 3.0;
        d.x_lower[5 * k + 4] = -3.0;
        d.x_upper[5 * k + 4] = 3.0;
    }
    for (std::size_t k = 0; k < 3; ++k) d.x_lower[k] = d.x_upper[k] = 0.0;
    const std::size_t end = 5 * kSteps;
    d.x_lower[end] = d.x_upper[end] = 5.0;
    d.x_lower[end + 1] = d.x_upper[end + 1] = uniform(-0.5, 0.5);
    for (std::size_t r = 3 * kSteps; r < kRows; ++r) {
        d.row_lower[r] = 0.4 * 0.4;
        d.row_upper[r] = kInf;
    }
    return d;
}
std::vector<Data> vehicles(unsigned n) {
    std::vector<Data> d;
    for (unsigned i = 0; i < n; ++i) d.push_back(vehicle_data(i));
    return d;
}

TEST(BatchSolver, Trajectories) {
    const std::vector<Data> d = vehicles(40);
    const Structure s = vehicle();
    BatchSolver solver(s, d[0]);
    EXPECT_EQ(solver.system_size(), kVars - 5 + 3 * kSteps);
    EXPECT_GT(solver.factor_entries(), 0);
    const std::vector<Result> r = solver.solve(problems(d));
    for (std::size_t i = 0; i < d.size(); ++i) {
        SCOPED_TRACE(std::to_string(i));
        EXPECT_TRUE(r[i].ok());
        EXPECT_LT(r[i].violation, 1e-7);
        EXPECT_LT(kkt_error(s, d[i], r[i]), 1e-5);
    }
    const Stats &t = solver.stats();
    EXPECT_GT(t.rounds, 0);
    EXPECT_GT(t.lanes_busy, 0.3);
    EXPECT_LE(t.lanes_busy, 1.0);
    EXPECT_GT(t.seconds, 0.0);
    EXPECT_LE(t.evaluate + t.assemble + t.factor + t.solve + t.line_search + t.other, 1.01 * t.seconds);
}

TEST(BatchSolver, RacesForAProblemWithoutASolutionEnd) {
    // The last vehicle would have to go faster than it can. Its copies in idle lanes fail as well, one after the other.
    std::vector<Data> d = vehicles(24);
    for (std::vector<double> *end : {&d.back().x_lower, &d.back().x_upper}) (*end)[5 * kSteps] = 13.0;
    for (const int lanes : {2, 4, 8})
        for (const int attempts : {1, 2}) {
            SCOPED_TRACE(std::to_string(lanes) + " lanes, " + std::to_string(attempts) + " attempts");
            Options o;
            o.lanes = lanes;
            o.attempts = attempts;
            o.max_seconds = 10.0; // so that a race without end fails here and does not hang
            BatchSolver solver(vehicle(), d[0], o);
            const std::vector<Result> r = solver.solve(problems(d));
            for (std::size_t i = 0; i + 1 < d.size(); ++i) EXPECT_TRUE(r[i].ok());
            EXPECT_EQ(std::string(to_string(r.back().status)), std::string(to_string(Status::Infeasible)));
            EXPECT_GT(solver.stats().races, 0);
            EXPECT_LE(solver.stats().races, 3 * attempts); // no other vehicle is slow
            EXPECT_LE(r.back().starts, 4 * attempts);
        }
}

TEST(BatchSolver, ResultsDoNotDependOnTheBatch) {
    const std::vector<Data> d = vehicles(30);
    Options o;
    o.race = false;
    BatchSolver solver(vehicle(), d[0], o);
    const std::vector<Result> all = solver.solve(problems(d));
    // Alone, in another order, and in a solver that has solved others before.
    for (const std::size_t i : {0, 7, 29}) {
        const Problem p = d[i];
        expect_same(solver.solve({&p, 1})[0], all[i]);
    }
    std::vector<Data> reversed(d.rbegin(), d.rend());
    const std::vector<Result> back = solver.solve(problems(reversed));
    for (std::size_t i = 0; i < d.size(); ++i) expect_same(back[d.size() - 1 - i], all[i]);
    // In any width and with several threads.
    const auto with = [&](int lanes, int threads) {
        Options q = o;
        q.lanes = lanes;
        q.threads = threads;
        BatchSolver other(vehicle(), d[0], q);
        const std::vector<Result> r = other.solve(problems(d));
        for (std::size_t i = 0; i < d.size(); ++i) expect_same(r[i], all[i]);
    };
    with(0, 4);
    with(1, 3);
    with(2, 1);
    with(4, 2);
    with(8, 1);
}

TEST(BatchSolver, InstructionSets) {
    // A library built for several instruction sets: each one that the machine runs solves the problems in every width,
    // and AVX2 and AVX-512 give the same results, for both fuse multiplications and additions.
    const std::string_view machine = instruction_set();
    EXPECT_TRUE(machine == "avx512" || machine == "avx2" || machine == "sse2" || machine == "neon" ||
                machine == "scalar");
    EXPECT_EQ(native_lanes(), machine == "avx512" ? 8 : machine == "avx2" ? 4 : 2);
    const std::vector<Data> d = vehicles(12);
    Options o;
    o.race = false;
    std::vector<std::vector<Result>> fused;
    for (const std::string_view name : {"sse2", "avx2", "avx512"}) {
        if (!use_instruction_set(name)) continue;
        SCOPED_TRACE(std::string(name));
        EXPECT_EQ(instruction_set(), name);
        EXPECT_EQ(native_lanes(), name == "sse2" ? 2 : name == "avx2" ? 4 : 8);
        EXPECT_EQ(BatchSolver(vehicle(), d[0], o).lanes(), native_lanes());
        std::vector<Result> first;
        for (const int lanes : {1, 2, 4, 8}) {
            Options q = o;
            q.lanes = lanes;
            const std::vector<Result> r = BatchSolver(vehicle(), d[0], q).solve(problems(d));
            for (std::size_t i = 0; i < d.size(); ++i) {
                EXPECT_TRUE(r[i].ok());
                if (!first.empty()) expect_same(r[i], first[i]);
            }
            if (first.empty()) first = r;
        }
        if (name != "sse2") fused.push_back(first);
    }
    EXPECT_TRUE(use_instruction_set(""));
    EXPECT_EQ(instruction_set(), machine);
    EXPECT_FALSE(use_instruction_set("avx1024"));
    if (fused.size() == 2)
        for (std::size_t i = 0; i < d.size(); ++i) expect_same(fused[1][i], fused[0][i]);
}

TEST(BatchSolver, LanesThatSuitTheCache) {
    const int all[] = {1, 2, 4, 8}, only_wide[] = {4, 8};
    EXPECT_EQ(choose_lanes(all, 100, 0), 8); // unknown cache
    EXPECT_EQ(choose_lanes(all, 100, 1068), 8);
    EXPECT_EQ(choose_lanes(all, 100, 1064), 4);
    EXPECT_EQ(choose_lanes(all, 100, 400), 4);
    EXPECT_EQ(choose_lanes(all, 100, 399), 2);
    EXPECT_EQ(choose_lanes(all, 100, 100), 2);
    EXPECT_EQ(choose_lanes(all, 100, 99), 1);
    EXPECT_EQ(choose_lanes(only_wide, 100, 99), 4);
    EXPECT_GT(cache_per_thread(1) + 1, cache_per_thread(4));
}

TEST(BatchSolver, ChoosesTheNumberOfLanes) {
    const Data d = vehicle_data(0);
    // Small problems fit into any cache, so they get the widest registers.
    EXPECT_EQ(BatchSolver(vehicle(), d).lanes(), native_lanes());
    Structure s = vehicle();
    s.types[1] = block_type<Circle, 2>();
    EXPECT_EQ(BatchSolver(s, d).lanes(), 2);
    s.types[0].with_lanes(2) = {};
    EXPECT_EQ(BatchSolver(s, d).lanes(), 1);
    Options o;
    o.lanes = 2;
    EXPECT_THROW(BatchSolver(s, d, o), std::invalid_argument);
    EXPECT_EQ(BatchSolver(vehicle(), d, o).lanes(), 2);
}

TEST(BatchSolver, SeveralThreads) {
    const std::vector<Data> d = vehicles(50);
    const Structure s = vehicle();
    Options o;
    o.threads = 4;
    BatchSolver solver(s, d[0], o);
    for (const std::size_t n : {50, 3, 1, 0}) {
        const std::vector<Data> part(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(n));
        const std::vector<Result> r = solver.solve(problems(part));
        EXPECT_EQ(r.size(), n);
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_TRUE(r[i].ok());
            EXPECT_LT(kkt_error(s, d[i], r[i]), 1e-5);
        }
    }
}

TEST(BatchSolver, IterationLimit) {
    const std::vector<Data> d = vehicles(3);
    Options o;
    o.max_iterations = 2;
    o.attempts = 1;
    BatchSolver solver(vehicle(), d[0], o);
    for (const Result &r : solver.solve(problems(d))) {
        EXPECT_EQ(static_cast<int>(r.status), static_cast<int>(Status::MaxIterations));
        EXPECT_EQ(r.iterations, 2);
        EXPECT_EQ(r.x.size(), static_cast<std::size_t>(kVars));
    }
}

/// Derivatives of F that take at least 2 milliseconds, by the clock: rounds of known least length on any machine.
template <class F, int W> void slow_derivatives(const double *const *arg, double *const *res) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
    while (std::chrono::steady_clock::now() < until) {}
    detail::block_derivatives<F, W>(arg, res);
}

/// Derivatives of F that use up a time limit at a chosen call and are fast before it, so that how far a solve gets
/// does not depend on the machine's speed.
struct LimitSpent {
    static inline int calls_left = 0; ///< calls before the one that waits
    static inline double seconds = 0; ///< how long that call takes
    template <class F, int W> static void derivatives(const double *const *arg, double *const *res) {
        if (calls_left-- == 0) std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
        detail::block_derivatives<F, W>(arg, res);
    }
};

TEST(BatchSolver, TimeLimit) {
    const std::vector<Data> d = vehicles(3);
    Structure slow = vehicle();
    BlockType &step = slow.types[0];
    step.functions[0].derivatives = &LimitSpent::derivatives<Step, 1>; // 20 steps: 20 calls per round
    Options o;
    o.lanes = 1;
    // The first round only computes the scaling factors, and the limit must not pass in it. The fast rounds take well
    // under a millisecond, so only a pause of the machine of about two seconds could do that. The third round waits.
    o.max_seconds = 2.0;
    LimitSpent::calls_left = 2 * kSteps;
    LimitSpent::seconds = o.max_seconds;
    BatchSolver solver(slow, d[0], o);
    const std::vector<Result> r = solver.solve(problems(d));
    ASSERT_EQ(r.size(), 3u);
    // The first stops where it is, after three rounds; the others never begin.
    EXPECT_EQ(static_cast<int>(r[0].status), static_cast<int>(Status::TimeLimit));
    EXPECT_LE(r[0].iterations, 5); // each needs derivatives at a new point
    EXPECT_EQ(r[0].x.size(), static_cast<std::size_t>(kVars));
    EXPECT_TRUE(std::isfinite(r[0].violation));
    for (std::size_t i = 1; i < 3; ++i) {
        EXPECT_EQ(static_cast<int>(r[i].status), static_cast<int>(Status::TimeLimit));
        EXPECT_EQ(r[i].iterations, 0);
        EXPECT_EQ(r[i].x, d[i].start);
        EXPECT_EQ(r[i].row_mult, std::vector<double>(kRows, 0.0));
        EXPECT_TRUE(std::isinf(r[i].violation));
    }
    EXPECT_LT(solver.stats().seconds, 4.0); // the limit and one round; much more where the machine is busy

    // A warm start that has no time to begin comes back with its multipliers.
    const Result cold = BatchSolver(vehicle(), d[0]).solve(problems(std::vector<Data>{d[0]}))[0];
    ASSERT_TRUE(cold.ok());
    o.max_seconds = 1e-9;
    const Warm w(d[0], cold);
    const Result none = BatchSolver(slow, d[0], o).solve(problems(std::vector<Warm>{w}))[0];
    EXPECT_EQ(static_cast<int>(none.status), static_cast<int>(Status::TimeLimit));
    EXPECT_EQ(none.x, cold.x);
    EXPECT_EQ(none.row_mult, cold.row_mult);
    EXPECT_EQ(none.x_upper_mult, cold.x_upper_mult);
}

TEST(BatchSolver, TimeLimitBeforeTheFirstValues) {
    // The limit passes in the round that computes the scaling factors, before f and g have been evaluated.
    const std::vector<Data> d = vehicles(1);
    Structure slow = vehicle();
    slow.types[0].functions[0].derivatives = &slow_derivatives<Step, 1>; // 20 steps: 40 ms or more per round
    Options o;
    o.lanes = 1;
    o.max_seconds = 0.001;
    const Result r = BatchSolver(slow, d[0], o).solve(problems(d))[0];
    EXPECT_EQ(static_cast<int>(r.status), static_cast<int>(Status::TimeLimit));
    EXPECT_EQ(r.iterations, 0);
    EXPECT_EQ(r.x, d[0].start);
    EXPECT_TRUE(std::isnan(r.objective));
    EXPECT_TRUE(std::isinf(r.violation));
}

TEST(BatchSolver, TimeLimitThatIsNotReached) {
    const std::vector<Data> d = vehicles(12);
    Options o;
    o.threads = 2;
    o.race = false;
    o.lanes = 2;
    const std::vector<Result> free = BatchSolver(vehicle(), d[0], o).solve(problems(d));
    o.max_seconds = 100.0;
    const std::vector<Result> timed = BatchSolver(vehicle(), d[0], o).solve(problems(d));
    for (std::size_t i = 0; i < d.size(); ++i) {
        EXPECT_TRUE(timed[i].ok());
        EXPECT_EQ(timed[i].x, free[i].x);
        EXPECT_EQ(timed[i].iterations, free[i].iterations);
    }
    for (const double bad : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
        o.max_seconds = bad;
        EXPECT_THROW(BatchSolver(vehicle(), d[0], o), std::invalid_argument);
    }
}

// ---- Warm starts ----

/// The vehicles' problems after they have moved a little: the circles and the end, by up to `size`.
std::vector<Data> moved(std::vector<Data> d, double size) {
    std::mt19937 gen(7);
    const auto uniform = [&]() { return size * (2.0 * static_cast<double>(gen()) / 4294967296.0 - 1.0); };
    for (Data &q : d) {
        for (std::size_t k = 1; k < q.params.size(); ++k) q.params[k] += uniform();
        q.x_lower[5 * kSteps + 1] = q.x_upper[5 * kSteps + 1] += uniform();
    }
    return d;
}

std::vector<Warm> warm(const std::vector<Data> &d, const std::vector<Result> &from) {
    std::vector<Warm> w;
    for (std::size_t i = 0; i < d.size(); ++i) w.emplace_back(d[i], from[i]);
    return w;
}

TEST(BatchSolver, WarmStartAtTheSolution) {
    const std::vector<Data> d = vehicles(16);
    const Structure s = vehicle();
    BatchSolver solver(s, d[0]);
    const std::vector<Result> cold = solver.solve(problems(d)), r = solver.solve(problems(warm(d, cold)));
    for (std::size_t i = 0; i < d.size(); ++i) {
        SCOPED_TRACE(std::to_string(i));
        EXPECT_EQ(static_cast<int>(r[i].status), static_cast<int>(Status::Solved));
        EXPECT_LE(r[i].iterations, 4);
        EXPECT_EQ(r[i].starts, 1);
        EXPECT_NEAR(r[i].objective, cold[i].objective, 1e-7 * (1.0 + std::fabs(cold[i].objective)));
        for (std::size_t k = 0; k < r[i].x.size(); ++k) EXPECT_NEAR(r[i].x[k], cold[i].x[k], 1e-5);
        EXPECT_LT(kkt_error(s, d[i], r[i]), 1e-5);
    }
    EXPECT_EQ(solver.stats().warm_retries, 0);
}

TEST(BatchSolver, WarmStartAfterAChange) {
    const std::vector<Data> before = vehicles(40), after = moved(before, 0.03);
    const Structure s = vehicle();
    Options o;
    o.race = false;
    BatchSolver solver(s, before[0], o);
    const std::vector<Result> old = solver.solve(problems(before)), cold = solver.solve(problems(after)),
                              r = solver.solve(problems(warm(after, old)));
    long warm_iterations = 0, cold_iterations = 0;
    std::size_t same = 0;
    for (std::size_t i = 0; i < after.size(); ++i) {
        SCOPED_TRACE(std::to_string(i));
        EXPECT_EQ(static_cast<int>(r[i].status), static_cast<int>(Status::Solved));
        EXPECT_LT(r[i].violation, 1e-7);
        EXPECT_LT(kkt_error(s, after[i], r[i]), 1e-5);
        // A warm start stays near the old path, which can pass a circle on the other side than the cold one.
        same += std::fabs(r[i].objective - cold[i].objective) <= 1e-6 * (1.0 + std::fabs(cold[i].objective));
        warm_iterations += r[i].iterations;
        cold_iterations += cold[i].iterations;
    }
    EXPECT_GE(10 * same, 8 * after.size());
    EXPECT_LT(2 * warm_iterations, cold_iterations);
}

TEST(BatchSolver, WarmStartFromAPoorPoint) {
    // Multipliers of another problem, and the cold start as the point: the first tries take long, and the solver
    // begins again with larger barrier parameters.
    const std::vector<Data> d = vehicles(12);
    const Structure s = vehicle();
    Options o;
    o.race = false;
    BatchSolver solver(s, d[0], o);
    const std::vector<Result> cold = solver.solve(problems(d));
    std::vector<Warm> w = warm(d, std::vector<Result>(cold.rbegin(), cold.rend()));
    for (std::size_t i = 0; i < d.size(); ++i) w[i].start = d[i].start;
    const std::vector<Result> r = solver.solve(problems(w));
    for (std::size_t i = 0; i < d.size(); ++i) {
        SCOPED_TRACE(std::to_string(i));
        EXPECT_TRUE(r[i].ok());
        EXPECT_LT(kkt_error(s, d[i], r[i]), 1e-5);
    }
    EXPECT_GT(solver.stats().warm_retries, 0);
}

TEST(BatchSolver, WarmStartAtTheIterationLimit) {
    // The limit falls where a warm start would begin again: the point reached is reported, not the start.
    const std::vector<Data> d = vehicles(12);
    Options o;
    o.race = false;
    o.attempts = 1;
    BatchSolver free(vehicle(), d[0], o);
    const std::vector<Result> cold = free.solve(problems(d));
    std::vector<Warm> w = warm(d, std::vector<Result>(cold.rbegin(), cold.rend()));
    for (std::size_t i = 0; i < d.size(); ++i) w[i].start = d[i].start;
    o.max_iterations = 20;
    BatchSolver solver(vehicle(), d[0], o);
    const std::vector<Result> r = solver.solve(problems(w));
    int stopped = 0;
    for (std::size_t i = 0; i < d.size(); ++i) {
        if (r[i].status != Status::MaxIterations) continue;
        SCOPED_TRACE(std::to_string(i));
        ++stopped;
        EXPECT_EQ(r[i].iterations, 20);
        double moved_by = 0.0;
        for (std::size_t k = 0; k < r[i].x.size(); ++k)
            if (d[i].x_lower[k] < d[i].x_upper[k]) moved_by = std::max(moved_by, std::fabs(r[i].x[k] - d[i].start[k]));
        EXPECT_GT(moved_by, 1e-3);
    }
    EXPECT_GT(stopped, 0);
    EXPECT_EQ(solver.stats().warm_retries, 0);
}

TEST(BatchSolver, WarmStartsDoNotDependOnTheBatch) {
    const std::vector<Data> before = vehicles(20), after = moved(before, 0.03);
    Options o;
    o.race = false;
    BatchSolver solver(vehicle(), before[0], o);
    const std::vector<Warm> w = warm(after, solver.solve(problems(before)));
    const std::vector<Result> all = solver.solve(problems(w));
    for (const std::size_t i : {0, 13}) {
        const Problem p = w[i];
        expect_same(solver.solve({&p, 1})[0], all[i]);
    }
    for (const int lanes : {1, 8}) {
        Options q = o;
        q.lanes = lanes;
        q.threads = 2;
        const std::vector<Result> r = BatchSolver(vehicle(), before[0], q).solve(problems(w));
        for (std::size_t i = 0; i < w.size(); ++i) expect_same(r[i], all[i]);
    }
}

TEST(BatchSolver, InvalidWarmStarts) {
    const std::vector<Data> d = vehicles(2);
    BatchSolver solver(vehicle(), d[0]);
    const std::vector<Result> cold = solver.solve(problems(d));
    std::vector<Warm> w = warm(d, cold);
    w[0].x_upper_mult.clear(); // not all three
    w[1].row_mult.pop_back();
    Warm nan = warm(d, cold)[0];
    nan.x_lower_mult[3] = std::numeric_limits<double>::quiet_NaN();
    w.push_back(nan);
    for (const Result &r : solver.solve(problems(w))) {
        EXPECT_EQ(static_cast<int>(r.status), static_cast<int>(Status::InvalidProblem));
        EXPECT_FALSE(r.message.empty());
    }
}

TEST(BatchSolver, InvalidProblems) {
    const std::vector<Data> good = vehicles(5);
    std::vector<Data> d = good;
    d[1].params[0] = std::numeric_limits<double>::quiet_NaN();
    d[2].x_lower[0] = -1.0;      // the first state is fixed in the structure
    d[3].row_upper.back() = 1.0; // this row has no upper bound there
    Options o;
    o.race = false;
    BatchSolver solver(vehicle(), good[0], o);
    d.push_back(good[1]);
    d[5].params.pop_back();
    const std::vector<Result> r = solver.solve(problems(d)), all = solver.solve(problems(good));
    for (const std::size_t i : {1, 2, 3, 5}) {
        EXPECT_EQ(static_cast<int>(r[i].status), static_cast<int>(Status::InvalidProblem));
        EXPECT_FALSE(r[i].message.empty());
    }
    for (const Result &a : all) EXPECT_TRUE(a.message.empty());
    expect_same(r[0], all[0]);
    expect_same(r[4], all[4]);

    Data crossed = good[0]; // lower above upper
    crossed.x_lower[8] = 5.0;
    const Problem p = crossed;
    EXPECT_EQ(static_cast<int>(solver.solve({&p, 1})[0].status), static_cast<int>(Status::InvalidProblem));
}

TEST(BatchSolver, InvalidStructures) {
    const Data d = Hs071::data();
    const auto refused = [&](auto change) {
        Structure s = single<Hs071>();
        Data q = d;
        Options o;
        change(s, q, o);
        EXPECT_THROW(BatchSolver(s, q, o), std::invalid_argument);
    };
    refused([](Structure &s, Data &, Options &) { s.blocks[0].vars.pop_back(); });
    refused([](Structure &s, Data &, Options &) { s.blocks[0].vars[0] = 4; });
    refused([](Structure &s, Data &, Options &) { s.blocks[0].vars[0] = 1; }); // the same variable twice
    refused([](Structure &s, Data &, Options &) { s.blocks[0].rows[0] = 1; }); // row 0 in no block, row 1 twice
    refused([](Structure &s, Data &, Options &) { s.blocks[0].type = 1; });
    refused([](Structure &s, Data &, Options &) { s.blocks.push_back(s.blocks[0]); });
    refused([](Structure &s, Data &, Options &) { s.types[0].with_lanes(1).values = nullptr; });
    refused([](Structure &s, Data &, Options &) { s.types[0].functions = {}; });
    refused([](Structure &s, Data &, Options &) { std::swap(s.types[0].hess_row, s.types[0].hess_col); });
    refused([](Structure &s, Data &, Options &) { s.types[0].jac_col[0] = 9; });
    refused([](Structure &s, Data &, Options &) { // no number of lanes in common
        s.types.push_back(block_type<Hs043, 1>());
        s.types[0].with_lanes(1) = {};
    });
    refused([](Structure &, Data &q, Options &) { q.start.pop_back(); });
    refused([](Structure &, Data &q, Options &) { q.row_lower[1] = 41.0; });
    refused([](Structure &, Data &, Options &o) { o.threads = 0; });
    refused([](Structure &, Data &, Options &o) { o.lanes = 3; });
    refused([](Structure &, Data &, Options &o) { o.tolerance = 0.0; });
}

TEST(BatchSolver, EmptyBatch) {
    BatchSolver solver(single<Hs071>(), Hs071::data());
    EXPECT_TRUE(solver.solve({}).empty());
    EXPECT_EQ(solver.stats().rounds, 0);
}

} // namespace
} // namespace smf::batch
