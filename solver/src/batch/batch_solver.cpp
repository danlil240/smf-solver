#include "smf/batch/batch_solver.hpp"

#include "batch/aligned_array.hpp"
#include "batch/cache.hpp"
#include "batch/condensed_kkt.hpp"
#include "batch/lane_worker.hpp"
#include "batch/model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>

namespace smf::batch {

const char *to_string(Status status) {
    switch (status) {
    case Status::Solved: return "solved";
    case Status::Acceptable: return "solved to the acceptable level";
    case Status::MaxIterations: return "maximum number of iterations";
    case Status::Infeasible: return "converged to a point of local infeasibility";
    case Status::RestorationFailed: return "restoration failed";
    case Status::StepFailed: return "no usable factorization";
    case Status::TinyStep: return "steps became too small";
    case Status::InvalidNumber: return "a function returned an invalid number";
    case Status::InvalidProblem: return "invalid problem";
    case Status::TimeLimit: return "time limit";
    }
    return "unknown";
}

Result not_begun(const Problem &problem) {
    Result r;
    r.status = Status::TimeLimit;
    r.objective = std::numeric_limits<double>::quiet_NaN();
    r.violation = std::numeric_limits<double>::infinity();
    r.x.assign(problem.start.begin(), problem.start.end());
    const auto mult = [](std::span<const double> warm, std::size_t size) {
        return warm.empty() ? std::vector<double>(size, 0.0) : std::vector<double>(warm.begin(), warm.end());
    };
    r.row_mult = mult(problem.row_mult, problem.row_lower.size());
    r.x_lower_mult = mult(problem.x_lower_mult, problem.start.size());
    r.x_upper_mult = mult(problem.x_upper_mult, problem.start.size());
    return r;
}

namespace {

/// Bytes that a worker uses per lane in every round: the arrays of LaneSolver without those of the restoration phase,
/// and the factor.
std::size_t bytes_per_lane(const Model &m, const CondensedKkt &kkt) {
    const auto z = [](int n) { return static_cast<std::size_t>(n); };
    const std::size_t vectors = 7 * z(m.num_free) + 6 * z(m.num_ineq) + 5 * z(m.num_rows) + z(m.num_eq) +
                                2 * z(m.num_bounds()) + z(m.num_params) + 3 * z(kkt.size());
    return sizeof(double) * (vectors + z(m.num_jac) + z(m.num_hess) + kkt.sums() + kkt.symbolic().panel_size +
                             kkt.symbolic().schur_size);
}

int lanes_of(const Model &m, const CondensedKkt &kkt, const Options &o) {
    if (o.lanes) {
        if (std::find(m.lanes.begin(), m.lanes.end(), o.lanes) == m.lanes.end())
            throw std::invalid_argument("smf::batch: the blocks have no functions for this number of lanes");
        return o.lanes;
    }
    const auto native = std::find_if(m.lanes.begin() + 1, m.lanes.end(), [](int w) { return w > native_lanes(); });
    return choose_lanes({m.lanes.begin(), native}, bytes_per_lane(m, kkt), cache_per_thread(o.threads));
}

} // namespace

struct BatchSolver::Impl {
    Model model;
    CondensedKkt kkt;
    Options options;
    std::vector<std::unique_ptr<LaneWorker>> workers;
    Stats stats;

    Impl(const Structure &structure, const Problem &pattern, const Options &o)
        : model(structure, pattern), kkt(model), options(o) {
        if (!(o.tolerance > 0) || o.max_iterations < 0 || !(o.max_seconds > 0) || o.threads < 1 || o.attempts < 1)
            throw std::invalid_argument("smf::batch: invalid options");
        options.lanes = lanes_of(model, kkt, o);
        workers.resize(static_cast<std::size_t>(o.threads));
    }
};

BatchSolver::BatchSolver(const Structure &structure, const Problem &pattern, const Options &options)
    : impl_(std::make_unique<Impl>(structure, pattern, options)) {}
BatchSolver::~BatchSolver() = default;
BatchSolver::BatchSolver(BatchSolver &&) noexcept = default;
BatchSolver &BatchSolver::operator=(BatchSolver &&) noexcept = default;

const Stats &BatchSolver::stats() const { return impl_->stats; }
int BatchSolver::lanes() const { return impl_->options.lanes; }
int BatchSolver::system_size() const { return impl_->kkt.size(); }
long BatchSolver::factor_entries() const { return static_cast<long>(impl_->kkt.symbolic().panel_size); }

std::vector<Result> BatchSolver::solve(std::span<const Problem> problems) {
    const auto begin = std::chrono::steady_clock::now();
    Impl &q = *impl_;
    std::vector<Result> results(problems.size());
    Work work;
    work.problems = problems;
    work.results = &results;
    for (std::size_t i = 0; i < problems.size(); ++i) {
        results[i].message = q.model.mismatch(problems[i]);
        if (results[i].message.empty()) work.order.push_back(static_cast<int>(i));
    }
    q.stats = Stats();
    if (work.order.empty()) return results;
    if (q.options.max_seconds < 1e9) { // longer counts as no limit
        work.timed = true;
        work.deadline = begin + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                    std::chrono::duration<double>(q.options.max_seconds));
    }

    const std::size_t threads = std::min(q.workers.size(), work.order.size());
    work.lanes_per_worker = static_cast<int>(
        std::min<std::size_t>(static_cast<std::size_t>(q.options.lanes), (work.order.size() + threads - 1) / threads));
    for (const std::unique_ptr<LaneWorker> &w : q.workers)
        if (w) w->stats = Stats();
    std::vector<std::exception_ptr> errors(threads);
    const auto run = [&](std::size_t t) {
        try {
            // Built by the thread that uses it, so that its memory is near that thread's core.
            if (!q.workers[t]) q.workers[t] = make_lane_worker(q.model, q.kkt, q.options);
            q.workers[t]->run(work);
        } catch (...) {
            errors[t] = std::current_exception();
            q.workers[t].reset();
        }
    };
    std::vector<std::thread> others;
    others.reserve(threads - 1);
    try {
        for (std::size_t t = 1; t < threads; ++t) others.emplace_back(run, t);
    } catch (const std::exception &) {
        // No more threads to be had: the ones there are solve everything.
    }
    run(0);
    for (std::thread &t : others) t.join();
    for (const std::exception_ptr &e : errors)
        if (e) std::rethrow_exception(e);
    if (work.timed)
        for (const int i : work.order) {
            Result &r = results[static_cast<std::size_t>(i)];
            if (r.status == Status::InvalidProblem) r = not_begun(problems[static_cast<std::size_t>(i)]);
        }

    double busy = 0.0;
    for (std::size_t t = 0; t < threads; ++t) {
        if (!q.workers[t]) continue;
        const Stats &s = q.workers[t]->stats;
        q.stats.evaluate += s.evaluate;
        q.stats.assemble += s.assemble;
        q.stats.factor += s.factor;
        q.stats.solve += s.solve;
        q.stats.line_search += s.line_search;
        q.stats.other += s.other;
        q.stats.rounds += s.rounds;
        q.stats.restarts += s.restarts;
        q.stats.races += s.races;
        q.stats.warm_retries += s.warm_retries;
        busy += s.lanes_busy;
    }
    if (q.stats.rounds) q.stats.lanes_busy = busy / (static_cast<double>(q.stats.rounds) * q.options.lanes);
    q.stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    return results;
}

namespace {

double derivative_error_of(const BlockType &t, const BlockFunctions &functions, std::size_t lanes,
                           std::span<const double> vars, std::span<const double> params) {
    const std::size_t nv = vars.size(), np = params.size(), nr = static_cast<std::size_t>(t.num_rows);
    AlignedArray x(nv * lanes), p(np * lanes), weight(lanes), mult(nr * lanes), f(lanes), g(nr * lanes),
        grad(nv * lanes), jac(t.jac_row.size() * lanes), hess(t.hess_row.size() * lanes);
    const auto fill = [&](const AlignedArray &a, std::size_t k, double v) {
        std::fill_n(a.data() + k * lanes, lanes, v);
    };
    for (std::size_t k = 0; k < nv; ++k) fill(x, k, vars[k]);
    for (std::size_t k = 0; k < np; ++k) fill(p, k, params[k]);
    fill(weight, 0, 0.75);
    for (std::size_t k = 0; k < nr; ++k) fill(mult, k, std::cos(static_cast<double>(k + 1))); // arbitrary
    const double *arg[4] = {x.data(), p.data(), weight.data(), mult.data()};
    double *value[2] = {f.data(), g.data()}, *derivative[3] = {grad.data(), jac.data(), hess.data()};

    // Dense, by columns of the variable: gradient and Jacobian as rows 0 .. nr, and the Hessian of the weighted sum.
    const std::size_t rows = nr + 1;
    const auto first = [&] { // gradient and Jacobian at x, and the gradient of the weighted sum in the last row
        functions.derivatives(arg, derivative);
        std::vector<double> d((rows + 1) * nv, 0.0);
        for (std::size_t v = 0; v < nv; ++v) {
            d[v * (rows + 1)] = grad.data()[v * lanes];
            d[v * (rows + 1) + rows] = 0.75 * grad.data()[v * lanes];
        }
        for (std::size_t e = 0; e < t.jac_row.size(); ++e) {
            const auto r = static_cast<std::size_t>(t.jac_row[e]), v = static_cast<std::size_t>(t.jac_col[e]);
            d[v * (rows + 1) + 1 + r] = jac.data()[e * lanes];
            d[v * (rows + 1) + rows] += mult.data()[r * lanes] * jac.data()[e * lanes];
        }
        return d;
    };
    const std::vector<double> at = first();
    std::vector<double> second(nv * nv, 0.0);
    for (std::size_t e = 0; e < t.hess_row.size(); ++e) {
        const auto r = static_cast<std::size_t>(t.hess_row[e]), c = static_cast<std::size_t>(t.hess_col[e]);
        second[r * nv + c] = second[c * nv + r] = hess.data()[e * lanes];
    }
    const auto values = [&] {
        functions.values(arg, value);
        std::vector<double> v(rows);
        v[0] = f.data()[0];
        for (std::size_t r = 0; r < nr; ++r) v[r + 1] = g.data()[r * lanes];
        return v;
    };
    double worst = 0.0;
    const auto compare = [&](double exact, double difference) {
        const double e = std::fabs(exact - difference) / (1.0 + std::fabs(exact));
        worst = std::isnan(e) ? std::numeric_limits<double>::infinity() : std::max(worst, e);
    };
    for (std::size_t v = 0; v < nv; ++v) {
        const double h = 6e-6 * std::max(1.0, std::fabs(vars[v])); // cube root of the rounding error
        fill(x, v, vars[v] + h);
        const std::vector<double> v1 = values(), d1 = first();
        fill(x, v, vars[v] - h);
        const std::vector<double> v0 = values(), d0 = first();
        fill(x, v, vars[v]);
        for (std::size_t r = 0; r < rows; ++r) compare(at[v * (rows + 1) + r], (v1[r] - v0[r]) / (2.0 * h));
        for (std::size_t u = 0; u < nv; ++u)
            compare(second[v * nv + u], (d1[u * (rows + 1) + rows] - d0[u * (rows + 1) + rows]) / (2.0 * h));
    }
    return worst;
}

} // namespace

double derivative_error(const BlockType &type, std::span<const double> vars, std::span<const double> params) {
    if (vars.size() != static_cast<std::size_t>(type.num_vars) ||
        params.size() != static_cast<std::size_t>(type.num_params))
        throw std::invalid_argument("smf::batch: derivative_error: wrong sizes");
    double worst = -1.0;
    for (const int lanes : {1, 2, 4, 8}) {
        const BlockFunctions &f = type.with_lanes(lanes);
        if (f.values && f.derivatives)
            worst = std::max(worst, derivative_error_of(type, f, static_cast<std::size_t>(lanes), vars, params));
    }
    if (worst < 0.0) throw std::invalid_argument("smf::batch: derivative_error: the block type has no functions");
    return worst;
}

} // namespace smf::batch
