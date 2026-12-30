#pragma once
// LaneSolver: problems in and out of a lane. Included by lane_solver.hpp.

SMF_BATCH_TARGET_BEGIN
namespace smf::batch {
SMF_BATCH_ISA_BEGIN

template <int W>
LaneSolver<W>::LaneSolver(const Model &model, const CondensedKkt &kkt, const Options &options)
    : m_(model), kkt_(kkt), options_(options), functions_(model), ldlt_(kkt.symbolic()), nx(model.num_free),
      nc(model.num_eq), nd(model.num_ineq), nr(model.num_rows), nj(model.num_jac), nh(model.num_hess) {
    const auto allocate = [](int size, std::initializer_list<Array *> arrays) {
        for (Array *a : arrays) a->allocate(static_cast<std::size_t>(size) * W);
    };
    allocate(m_.num_vars, {&x, &trial_x, &grad, &phi_x, &test_grad});
    allocate(nx, {&rhs_x, &sigma_x, &step_x, &cor_x, &ref_x, &ref_weight});
    allocate(nd, {&s, &rhs_s, &sigma_s, &row_inverse, &step_s, &cor_s, &trial_s});
    allocate(nc, {&eq_value});
    allocate(nr, {&y, &g, &row_scale, &step_y, &cor_y, &trial_g, &cor_rhs, &test_mult});
    allocate(nr, {&n, &p, &zn, &zp, &step_n, &step_p, &cor_n, &cor_p, &trial_n, &trial_p, &rhs_n, &rhs_p, &inv_n,
                  &inv_p, &elastic, &row_diag});
    allocate(count(m_.x_lower), {&zxl, &bxl});
    allocate(count(m_.x_upper), {&zxu, &bxu});
    allocate(count(m_.s_lower), {&zsl, &bsl});
    allocate(count(m_.s_upper), {&zsu, &bsu});
    allocate(1, {&f, &f_scale, &trial_f, &f_weight, &test_weight});
    allocate(nj + 1, {&jac, &test_jac});
    allocate(nh + 1, {&hess});
    allocate(m_.num_params, {&params});
    allocate(static_cast<int>(kkt.sums()), {&sums});
    allocate(kkt.size(), {&reduced, &reduced_next, &work});
    // Lanes without a problem compute too, so nothing may be zero where the code divides.
    for (const Array *a : {&zxl, &zxu, &zsl, &zsu, &f_scale, &row_scale}) std::fill_n(a->data(), a->size(), 1.0);
    for (int w = 0; w < W; ++w) {
        mu_[w] = 0.1;
        alpha_[w] = z_ratio_[w] = trial_theta_[w] = 0.0;
        largest_unscale_[w] = 1.0;
        reset_np(w);
    }
    x_segments_ = segments(nx, m_.x_lower, m_.x_upper);
    s_segments_ = segments(nd, m_.s_lower, m_.s_upper);
    error_x_.resize(static_cast<std::size_t>(nx));
    error_s_.resize(static_cast<std::size_t>(nd));
}

template <int W>
std::vector<typename LaneSolver<W>::Segment> LaneSolver<W>::segments(int size, const std::vector<int> &lower,
                                                                     const std::vector<int> &upper) {
    std::vector<Segment> out;
    int a = 0, b = 0;
    for (int i = 0; i < size; ++i) {
        const int l = a < count(lower) && lower[static_cast<std::size_t>(a)] == i ? a++ : -1;
        const int u = b < count(upper) && upper[static_cast<std::size_t>(b)] == i ? b++ : -1;
        if (out.empty() || (out.back().lower < 0) != (l < 0) || (out.back().upper < 0) != (u < 0))
            out.push_back({i, i, l, u});
        out.back().end = i + 1;
    }
    return out;
}

template <int W> void LaneSolver<W>::run(Work &todo) {
    const auto begin = Clock::now();
    stats = Stats();
    work_ = &todo;
    const std::size_t problems = todo.problems.size();
    solved_.assign(problems, 0);
    tries_.assign(problems, 0);
    starts_.assign(problems, 0);
    copies_.assign(problems, 0);
    again_.clear();
    for (Lane &l : lanes_) l = Lane();
    for (int w = 0; w < std::min(W, todo.lanes_per_worker); ++w) take(w);
    while (true) {
        const bool out_of_time = todo.out_of_time();
        if (out_of_time) stop();
        for (int w = 0; w < W; ++w)
            if (lanes_[w].cancelled) take(w);
        if (options_.race && !out_of_time && todo.empty() && again_.empty())
            for (int w = 0; w < W; ++w)
                if (lanes_[w].phase == Phase::Empty) race(w);
        if (std::all_of(lanes_, lanes_ + W, [](const Lane &l) { return l.phase == Phase::Empty; })) break;
        round();
    }
    work_ = nullptr;
    stats.seconds = seconds(begin, Clock::now());
}

/// Lane w without a problem. It keeps the room it has for saved points.
template <int W> void LaneSolver<W>::clear(int w) {
    Lane &l = lanes_[w];
    Lane empty;
    empty.watchdog.data = std::move(l.watchdog.data);
    empty.outer.data = std::move(l.outer.data);
    empty.kept.data = std::move(l.kept.data);
    l = std::move(empty);
    mu_[w] = l.mu;
    reset_np(w);
}

/// The next problem for lane w: a new one, or a failed one from another start.
template <int W> void LaneSolver<W>::take(int w) {
    clear(w);
    if (work_->out_of_time()) return;
    int problem = work_->take();
    if (problem < 0 && !again_.empty()) {
        problem = again_.back();
        again_.pop_back();
    }
    if (problem < 0) return;
    start(w, problem);
    ++tries_[static_cast<std::size_t>(problem)];
    copies_[static_cast<std::size_t>(problem)] = 1;
}

/// Idle lane w joins the problem that has used the most iterations, if that is more than usual. Copies that have failed
/// count too: on a problem without a solution, new ones would replace them forever.
template <int W> void LaneSolver<W>::race(int w) {
    const long solved = work_->solved.load(std::memory_order_relaxed);
    if (solved < 4) return;
    const double usual =
        static_cast<double>(work_->solved_iterations.load(std::memory_order_relaxed)) / static_cast<double>(solved);
    int best = -1, most = 0;
    for (const Lane &l : lanes_) {
        if (l.phase == Phase::Empty || l.cancelled) continue;
        if (copies_[static_cast<std::size_t>(l.problem)] < kCopies && l.result.iterations > 2.0 * usual &&
            l.result.iterations > most) {
            most = l.result.iterations;
            best = l.problem;
        }
    }
    if (best < 0) return;
    start(w, best);
    ++copies_[static_cast<std::size_t>(best)];
    ++stats.races;
}

/// Options::max_seconds has passed: every problem ends where it is. Of several copies of one problem, the one with the
/// most iterations reports it.
template <int W> void LaneSolver<W>::stop() {
    bool report[W] = {};
    for (int w = 0; w < W; ++w) {
        const Lane &l = lanes_[w];
        if (l.phase == Phase::Empty || l.cancelled) continue;
        report[w] = true;
        for (int v = 0; v < W; ++v) {
            const Lane &o = lanes_[v];
            if (v != w && o.phase != Phase::Empty && !o.cancelled && o.problem == l.problem &&
                (o.result.iterations > l.result.iterations || (o.result.iterations == l.result.iterations && v < w)))
                report[w] = false;
        }
    }
    for (int w = 0; w < W; ++w) {
        Lane &l = lanes_[w];
        if (!report[w]) {
            if (l.phase != Phase::Empty) l.cancelled = true;
            continue;
        }
        const auto problem = static_cast<std::size_t>(l.problem);
        // Still at its start, where f and g may not have been evaluated (a new start, or a warm start begun again).
        if (l.phase == Phase::Scale || l.phase == Phase::Multipliers) {
            Result r = not_begun(work_->problems[problem]);
            r.iterations = l.result.iterations;
            r.restoration_iterations = l.result.restoration_iterations;
            r.factorizations = l.result.factorizations;
            r.starts = starts_[problem];
            (*work_->results)[problem] = std::move(r);
            l.cancelled = true;
        } else {
            finish(w, Status::TimeLimit);
        }
    }
}

/// Loads a problem into lane w. A warm start is warm only the first time; warm_try > 0 begins it again.
template <int W> void LaneSolver<W>::start(int w, int problem, int warm_try) {
    Lane &l = lanes_[w];
    l.problem = problem;
    l.phase = Phase::Scale;
    l.tolerance = options_.tolerance;
    const int before = warm_try > 0 ? 0 : starts_[static_cast<std::size_t>(problem)]++;
    const Problem &q = work_->problems[static_cast<std::size_t>(problem)];
    l.warm = !q.x_lower_mult.empty() && before == 0; // a problem has variables, but maybe no rows
    l.warm_try = warm_try;
    for (int k = 0; k < m_.num_vars; ++k) {
        const auto v = static_cast<std::size_t>(m_.old_var[static_cast<std::size_t>(k)]);
        double value = k < nx ? q.start[v] : q.x_lower[v];
        if (before && k < nx)
            value += 1e-4 * std::max(1.0, std::fabs(value)) * std::sin(12.9898 * (k + 1) + 78.233 * before);
        at(x, k, w) = at(trial_x, k, w) = value;
    }
    for (int k = 0; k < m_.num_params; ++k) at(params, k, w) = q.params[static_cast<std::size_t>(k)];
    for (int k = 0; k < nr; ++k) {
        at(row_scale, k, w) = 1.0;
        at(y, k, w) = 0.0;
    }
    for (int k = 0; k < nc; ++k) at(eq_value, k, w) = 0.0;
    largest_unscale_[w] = 1.0;
    for (int i = 0; i < nd; ++i) at(s, i, w) = 0.0;
    at(f_scale, 0, w) = 1.0;
    for (const Array *a : {&zxl, &zxu, &zsl, &zsu})
        for (std::size_t i = static_cast<std::size_t>(w); i < a->size(); i += W) a->data()[i] = 1.0;
}

/// A warm start that has had its iterations: the same start with the next barrier parameter. Its iterations count on.
template <int W> void LaneSolver<W>::start_again(int w) {
    Lane &l = lanes_[w];
    const int problem = l.problem, next = l.warm_try + 1;
    Result result = std::move(l.result);
    clear(w);
    start(w, problem, next);
    l.result = std::move(result);
    l.try_begin = l.result.iterations;
    ++stats.warm_retries;
}

/// Saves the lane's point, or goes back to the saved one to report it.
template <int W> void LaneSolver<W>::keep_point(int w, bool save) {
    Lane &l = lanes_[w];
    copy_lane(w, save, l.kept.data, {&x, &y, &zxl, &zxu, &g});
    if (save) {
        l.kept.f = at(f, 0, w);
        l.kept.any = true;
    } else {
        at(f, 0, w) = l.kept.f;
        l.restoration = false;
    }
}

template <int W> void LaneSolver<W>::finish(int w, Status status) {
    const Lane &l = lanes_[w];
    const auto problem = static_cast<std::size_t>(l.problem);
    if (!solved_[problem]) {
        const bool no_way_on = status == Status::RestorationFailed || status == Status::TinyStep ||
                               status == Status::StepFailed || status == Status::TimeLimit;
        if (no_way_on && l.kept.any) {
            keep_point(w, false);
            status = Status::Acceptable;
        }
        write_result(w, status);
        const auto each_copy = [&](auto &&fn) { // the other lanes with this problem
            if constexpr (W > 1)
                for (int v = 0; v < W; ++v)
                    if (v != w && lanes_[v].phase != Phase::Empty && lanes_[v].problem == l.problem) fn(lanes_[v]);
        };
        if (status == Status::Solved || status == Status::Acceptable) {
            solved_[problem] = 1;
            work_->solved.fetch_add(1, std::memory_order_relaxed);
            work_->solved_iterations.fetch_add(l.result.iterations, std::memory_order_relaxed);
            each_copy([](Lane &o) { o.cancelled = true; });
        } else {
            bool running = false;
            each_copy([&](Lane &) { running = true; });
            if (!running && tries_[problem] < options_.attempts) {
                again_.push_back(l.problem);
                ++stats.restarts;
            }
        }
    }
    take(w);
}

template <int W> void LaneSolver<W>::write_result(int w, Status status) {
    Lane &l = lanes_[w];
    const Problem &q = work_->problems[static_cast<std::size_t>(l.problem)];
    Result r = std::move(l.result);
    l.result.iterations = r.iterations;
    r.status = status;
    r.starts = starts_[static_cast<std::size_t>(l.problem)];
    const double unscale = 1.0 / at(f_scale, 0, w);
    const auto within = [&](double v, double lower, double upper) {
        if (std::isnan(v)) r.violation = std::numeric_limits<double>::infinity();
        r.violation = std::max({r.violation, lower - v, v - upper});
    };
    r.objective = at(f, 0, w) * unscale;
    r.x.resize(static_cast<std::size_t>(m_.num_vars));
    for (int k = 0; k < m_.num_vars; ++k) {
        const auto v = static_cast<std::size_t>(m_.old_var[static_cast<std::size_t>(k)]);
        r.x[v] = at(x, k, w);
        within(r.x[v], q.x_lower[v], q.x_upper[v]);
    }
    for (int k = 0; k < nr; ++k) {
        const auto v = static_cast<std::size_t>(m_.old_row[static_cast<std::size_t>(k)]);
        const double np = l.restoration ? at(p, k, w) - at(n, k, w) : 0.0,
                     value = (at(g, k, w) + np + (k < nc ? at(eq_value, k, w) : 0.0)) * (1.0 / at(row_scale, k, w));
        within(value, q.row_lower[v], q.row_upper[v]);
    }
    // In the restoration phase the multipliers belong to another problem.
    r.row_mult.assign(static_cast<std::size_t>(nr), 0.0);
    r.x_lower_mult.assign(r.x.size(), 0.0);
    r.x_upper_mult.assign(r.x.size(), 0.0);
    if (!l.restoration) {
        for (int k = 0; k < nr; ++k)
            r.row_mult[static_cast<std::size_t>(m_.old_row[static_cast<std::size_t>(k)])] =
                at(y, k, w) * at(row_scale, k, w) * unscale;
        const auto bounds = [&](const std::vector<int> &vars, const Array &z, std::vector<double> &to) {
            for (int k = 0; k < count(vars); ++k)
                to[static_cast<std::size_t>(m_.old_var[static_cast<std::size_t>(vars[static_cast<std::size_t>(k)])])] =
                    at(z, k, w) * unscale;
        };
        bounds(m_.x_lower, zxl, r.x_lower_mult);
        bounds(m_.x_upper, zxu, r.x_upper_mult);
    }
    (*work_->results)[static_cast<std::size_t>(l.problem)] = std::move(r);
}

/// Gradient-based scaling at the given starting point. Then the bounds are moved outwards slightly, and the point is
/// pushed off them.
template <int W> void LaneSolver<W>::scale(int w) {
    const auto factor = [](double largest) { return largest > 100.0 ? std::max(100.0 / largest, 1e-8) : 1.0; };
    double largest = 0.0;
    for (int k = 0; k < nx; ++k) largest = std::max(largest, std::fabs(at(grad, k, w)));
    at(f_scale, 0, w) = factor(largest);
    for (int k = 0; k < nr; ++k) at(row_scale, k, w) = 0.0;
    for (int e = 0; e < nj; ++e) {
        double &v = at(row_scale, m_.jac_row[static_cast<std::size_t>(e)], w);
        v = std::max(v, std::fabs(at(jac, e, w)));
    }
    largest_unscale_[w] = 1.0;
    for (int k = 0; k < nr; ++k) {
        double &v = at(row_scale, k, w);
        v = factor(v);
        largest_unscale_[w] = std::max(largest_unscale_[w], 1.0 / v);
    }
    const Problem &q = work_->problems[static_cast<std::size_t>(lanes_[w].problem)];
    const auto row_bound = [&](std::span<const double> b, int k) {
        return b[static_cast<std::size_t>(m_.old_row[static_cast<std::size_t>(k)])] * at(row_scale, k, w);
    };
    const auto var_bound = [&](std::span<const double> b, int k) {
        return b[static_cast<std::size_t>(m_.old_var[static_cast<std::size_t>(k)])];
    };
    const auto relax = [](double b, double sign) {
        return b + sign * std::min(1e-4, 1e-8 * std::max(1.0, std::fabs(b)));
    };
    for (int k = 0; k < nc; ++k) at(eq_value, k, w) = row_bound(q.row_lower, k);
    for (int k = 0; k < count(m_.x_lower); ++k)
        at(bxl, k, w) = relax(var_bound(q.x_lower, m_.x_lower[static_cast<std::size_t>(k)]), -1.0);
    for (int k = 0; k < count(m_.x_upper); ++k)
        at(bxu, k, w) = relax(var_bound(q.x_upper, m_.x_upper[static_cast<std::size_t>(k)]), 1.0);
    for (int k = 0; k < count(m_.s_lower); ++k)
        at(bsl, k, w) = relax(row_bound(q.row_lower, nc + m_.s_lower[static_cast<std::size_t>(k)]), -1.0);
    for (int k = 0; k < count(m_.s_upper); ++k)
        at(bsu, k, w) = relax(row_bound(q.row_upper, nc + m_.s_upper[static_cast<std::size_t>(k)]), 1.0);
    const bool warm = lanes_[w].warm;
    push_inside(x, bxl, bxu, m_.x_lower, m_.x_upper, w, warm ? kWarmPush : kPush);
    if (warm) warm_multipliers(w);
}

/// The barrier parameter of a warm start, and its multipliers, scaled like the problem. Bound multipliers are at least
/// kWarmPush.
template <int W> void LaneSolver<W>::warm_multipliers(int w) {
    Lane &l = lanes_[w];
    l.mu = mu_[w] = kWarmBarrier[l.warm_try];
    l.tau = std::max(0.99, 1.0 - l.mu);
    const Problem &q = work_->problems[static_cast<std::size_t>(l.problem)];
    const double weight = at(f_scale, 0, w);
    for (int k = 0; k < nr; ++k)
        at(y, k, w) = q.row_mult[static_cast<std::size_t>(m_.old_row[static_cast<std::size_t>(k)])] * weight /
                      at(row_scale, k, w);
    const auto bounds = [&](const std::vector<int> &vars, std::span<const double> mult, const Array &z) {
        for (int k = 0; k < count(vars); ++k) {
            const auto v = m_.old_var[static_cast<std::size_t>(vars[static_cast<std::size_t>(k)])];
            at(z, k, w) = std::max(mult[static_cast<std::size_t>(v)] * weight, kWarmPush);
        }
    };
    bounds(m_.x_lower, q.x_lower_mult, zxl);
    bounds(m_.x_upper, q.x_upper_mult, zxu);
}

/// Multipliers of the slacks' bounds at a warm start: those that the rows' multipliers ask for, at least kWarmPush.
template <int W> void LaneSolver<W>::warm_slacks(int w) {
    for (int k = 0; k < count(m_.s_lower); ++k)
        at(zsl, k, w) = std::max(-at(y, nc + m_.s_lower[static_cast<std::size_t>(k)], w), kWarmPush);
    for (int k = 0; k < count(m_.s_upper); ++k)
        at(zsu, k, w) = std::max(at(y, nc + m_.s_upper[static_cast<std::size_t>(k)], w), kWarmPush);
}

/// il, iu: which entries of v have the lower and upper bounds. push: least distance, relative to the bound and to the
/// width between the bounds.
template <int W>
void LaneSolver<W>::push_inside(const Array &v, const Array &lower, const Array &upper, const std::vector<int> &il,
                                const std::vector<int> &iu, int w, double push) {
    const auto margin = [push](double bound, double width) {
        return std::min(push * std::max(1.0, std::fabs(bound)), push * width);
    };
    const double inf = std::numeric_limits<double>::infinity();
    std::size_t b = 0;
    for (std::size_t a = 0; a < il.size(); ++a) {
        while (b < iu.size() && iu[b] < il[a]) ++b;
        const double lo = at(lower, static_cast<int>(a), w);
        const double width = b < iu.size() && iu[b] == il[a] ? at(upper, static_cast<int>(b), w) - lo : inf;
        at(v, il[a], w) = std::max(at(v, il[a], w), lo + margin(lo, width));
    }
    std::size_t a = 0;
    for (b = 0; b < iu.size(); ++b) {
        while (a < il.size() && il[a] < iu[b]) ++a;
        const double up = at(upper, static_cast<int>(b), w);
        const double width = a < il.size() && il[a] == iu[b] ? up - at(lower, static_cast<int>(a), w) : inf;
        at(v, iu[b], w) = std::min(at(v, iu[b], w), up - margin(up, width));
    }
}

template <int W> template <class F> void LaneSolver<W>::each_bound(int w, F &&fn, const double *distances) {
    const auto go = [&](const Array &z, const Array &v, const Array &step, const Array &trial, const Array &bound,
                        const std::vector<int> &index, double sign) {
        for (int k = 0; k < count(index); ++k) {
            const int i = index[static_cast<std::size_t>(k)];
            const double b = at(bound, k, w), distance = distances ? *distances++ : sign * (at(v, i, w) - b);
            fn(at(z, k, w), distance, sign * at(step, i, w), sign * (at(trial, i, w) - b));
        }
    };
    go(zxl, x, step_x, trial_x, bxl, m_.x_lower, 1.0);
    go(zxu, x, step_x, trial_x, bxu, m_.x_upper, -1.0);
    go(zsl, s, step_s, trial_s, bsl, m_.s_lower, 1.0);
    go(zsu, s, step_s, trial_s, bsu, m_.s_upper, -1.0);
    if (!lanes_[w].restoration) return;
    for (int k = 0; k < nr; ++k) {
        fn(at(zn, k, w), at(n, k, w), at(step_n, k, w), at(trial_n, k, w));
        fn(at(zp, k, w), at(p, k, w), at(step_p, k, w), at(trial_p, k, w));
    }
}

template <int W>
std::size_t LaneSolver<W>::copy_lane(int w, bool save, std::vector<double> &to,
                                     std::initializer_list<const Array *> arrays, std::size_t pos) {
    for (const Array *a : arrays) {
        if (save && to.size() < pos + a->size() / W) to.resize(pos + a->size() / W);
        for (std::size_t i = static_cast<std::size_t>(w); i < a->size(); i += W) {
            if (save)
                to[pos++] = a->data()[i];
            else
                a->data()[i] = to[pos++];
        }
    }
    return pos;
}

SMF_BATCH_ISA_END
} // namespace smf::batch
SMF_BATCH_TARGET_END
