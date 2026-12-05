#pragma once
// LaneSolver: what happens when the line search finds nothing. Included by lane_solver.hpp.

SMF_BATCH_TARGET_BEGIN
namespace smf::batch {
SMF_BATCH_ISA_BEGIN

/// n, p and all that belongs to them for a lane outside the restoration phase.
template <int W> void LaneSolver<W>::reset_np(int w) {
    for (int k = 0; k < nr; ++k) {
        at(n, k, w) = at(p, k, w) = at(trial_n, k, w) = at(trial_p, k, w) = 1.0;
        for (const Array *a : {&zn, &zp, &step_n, &step_p, &cor_n, &cor_p, &rhs_n, &rhs_p, &inv_n, &inv_p, &elastic})
            at(*a, k, w) = 0.0;
    }
    for (int k = 0; k < nx; ++k) at(ref_x, k, w) = at(ref_weight, k, w) = 0.0;
}

/// No acceptable step: one that reduces the primal-dual error, and if there is none, the restoration phase.
template <int W> void LaneSolver<W>::no_step(int w) {
    Lane &l = lanes_[w];
    const bool soft = l.soft;
    if (!soft) add_to_filter(l);
    if ((!soft || ++l.soft_steps <= 10) && soft_step(w)) return;
    l.soft = false;
    l.soft_steps = 0;
    const bool stationary = l.restoration && l.acceptable > 0 && terms_[w].raw_violation > 1e2 * options_.tolerance;
    const Status failed = stationary ? Status::Infeasible : Status::RestorationFailed;
    if (l.acceptable > 0 && !l.restored) {
        finish(w, l.restoration ? failed : Status::Acceptable);
        return;
    }
    if (l.theta <= 1e-2 * l.tolerance) {
        finish(w, failed);
        return;
    }
    if (!l.restoration) {
        enter_restoration(w);
        return;
    }
    // No acceptable step inside the restoration phase: only n and p move.
    for (int k = 0; k < nr; ++k) at(g, k, w) += at(p, k, w) - at(n, k, w);
    best_np(w, l.mu);
    for (int k = 0; k < nr; ++k) {
        clamp_multiplier(at(zn, k, w), l.mu, at(n, k, w));
        clamp_multiplier(at(zp, k, w), l.mu, at(p, k, w));
    }
    l.watchdog.short_steps = 0;
    ++l.result.iterations;
    ++l.result.restoration_iterations;
    l.phase = Phase::Iterate;
}

/// IPOPT's soft restoration step: the same step length for all variables, taken if it is acceptable after all or if the
/// primal-dual error gets smaller.
template <int W> bool LaneSolver<W>::soft_step(int w) {
    Lane &l = lanes_[w];
    if (l.restored) {
        alignas(64) double longest[W];
        max_step(step_x, step_s, step_n, step_p, longest);
        l.alpha_max = longest[w];
    }
    const double mu = l.mu;
    const auto step_z = [&](double z, double distance, double step) { return mu / distance - z - z / distance * step; };
    double ratio = 0.0;
    each_bound(w, [&](double &z, double distance, double step, double) {
        ratio = std::max(ratio, -step_z(z, distance, step) / z);
    });
    const double alpha_z = ratio > l.tau ? l.tau / ratio : 1.0, alpha = std::min(l.alpha_max, alpha_z);
    for (int k = 0; k < nx; ++k) at(trial_x, k, w) = at(x, k, w) + alpha * at(step_x, k, w);
    for (int i = 0; i < nd; ++i) at(trial_s, i, w) = at(s, i, w) + alpha * at(step_s, i, w);
    for (int k = 0; l.restoration && k < nr; ++k) {
        at(trial_n, k, w) = at(n, k, w) + alpha * at(step_n, k, w);
        at(trial_p, k, w) = at(p, k, w) + alpha * at(step_p, k, w);
    }
    if (any_restoration_)
        trial_values<true, false, false>(0.0, M::from(in_restoration_));
    else
        trial_values<false, false, false>(0.0, M::from(in_restoration_));
    const double theta = trial_theta_[w], phi = phi_of(l, at(trial_f, 0, w), trial_terms_[w]);
    if (!std::isfinite(theta) || !std::isfinite(phi)) return false;
    const bool ok = acceptable(l, 0.0, theta, phi), primal_only = ok && l.soft;
    const double before = ok ? 0.0 : primal_dual_error(w), step_of_z = primal_only ? alpha_z : alpha;
    const std::initializer_list<const Array *> point = {&x, &s, &y, &zxl, &zxu, &zsl, &zsu, &g, &n, &p, &zn, &zp};
    copy_lane(w, true, saved_, point);
    each_bound(w, [&](double &z, double distance, double step, double) { z += step_of_z * step_z(z, distance, step); });
    for (int k = 0; k < nr; ++k) {
        if (!primal_only) at(y, k, w) += alpha * at(step_y, k, w);
        at(g, k, w) = at(trial_g, k, w);
    }
    for (int k = 0; k < nx; ++k) at(x, k, w) = at(trial_x, k, w);
    for (int i = 0; i < nd; ++i) at(s, i, w) = at(trial_s, i, w);
    for (int k = 0; l.restoration && k < nr; ++k) {
        at(n, k, w) = at(trial_n, k, w);
        at(p, k, w) = at(trial_p, k, w);
    }
    if (!ok && !(primal_dual_error(w) <= 0.9999 * before)) {
        copy_lane(w, false, saved_, point);
        return false;
    }
    each_bound(w, [&](double &z, double, double, double distance) { clamp_multiplier(z, mu, distance); });
    at(f, 0, w) = at(trial_f, 0, w);
    terms_[w] = trial_terms_[w];
    l.soft = !ok;
    if (ok) l.soft_steps = l.watchdog.short_steps = 0;
    l.alpha = alpha;
    ++l.result.iterations;
    l.result.restoration_iterations += l.restoration;
    l.phase = Phase::Iterate;
    if (l.restoration) leave_restoration(w);
    return true;
}

/// IPOPT's primal-dual system error of lane w at its current point.
template <int W> double LaneSolver<W>::primal_dual_error(int w) {
    Lap lap;
    functions_.derivatives(x.data(), params.data(), row_scale.data(), test_weight.data(), test_mult.data(),
                           test_grad.data(), test_jac.data(), nullptr);
    lap(stats.evaluate);
    const Lane &l = lanes_[w];
    const double mu = l.mu, scale = at(f_scale, 0, w), prox = std::sqrt(mu);
    for (int k = 0; k < nx; ++k)
        error_x_[static_cast<std::size_t>(k)] =
            l.restoration ? prox * at(ref_weight, k, w) * (at(x, k, w) - at(ref_x, k, w)) : scale * at(test_grad, k, w);
    for (int e = 0; e < nj; ++e)
        error_x_[static_cast<std::size_t>(m_.jac_col[static_cast<std::size_t>(e)])] +=
            at(test_jac, e, w) * at(y, m_.jac_row[static_cast<std::size_t>(e)], w);
    for (int i = 0; i < nd; ++i) error_s_[static_cast<std::size_t>(i)] = -at(y, nc + i, w);
    double dual = 0.0, primal = 0.0, complementarity = 0.0;
    const auto side = [&](const Array &z, const Array &v, const Array &bound, const std::vector<int> &index,
                          std::vector<double> &error, double sign) {
        for (int k = 0; k < count(index); ++k) {
            const int i = index[static_cast<std::size_t>(k)];
            error[static_cast<std::size_t>(i)] -= sign * at(z, k, w);
            complementarity += std::fabs(at(z, k, w) * sign * (at(v, i, w) - at(bound, k, w)) - mu);
        }
    };
    side(zxl, x, bxl, m_.x_lower, error_x_, 1.0);
    side(zxu, x, bxu, m_.x_upper, error_x_, -1.0);
    side(zsl, s, bsl, m_.s_lower, error_s_, 1.0);
    side(zsu, s, bsu, m_.s_upper, error_s_, -1.0);
    for (const double v : error_x_) dual += std::fabs(v);
    for (const double v : error_s_) dual += std::fabs(v);
    for (int k = 0; k < nc; ++k) primal += std::fabs(at(g, k, w));
    for (int i = 0; i < nd; ++i) primal += std::fabs(at(g, nc + i, w) - at(s, i, w));
    double bounds = m_.num_bounds(), variables = nx + nd;
    if (l.restoration) {
        for (int k = 0; k < nr; ++k) {
            const double yk = at(y, k, w), a = at(zn, k, w), b = at(zp, k, w);
            dual += std::fabs(kRho + yk - a) + std::fabs(kRho - yk - b);
            complementarity += std::fabs(a * at(n, k, w) - mu) + std::fabs(b * at(p, k, w) - mu);
        }
        bounds += 2.0 * nr;
        variables += 2.0 * nr;
    }
    return dual / variables + primal / std::max(nr, 1) + complementarity / std::max(bounds, 1.0);
}

/// Best n and p for the point (minimum of the restoration barrier function). g holds the regular values before it.
template <int W> void LaneSolver<W>::best_np(int w, double mu) {
    double sum = 0.0, logs = 0.0, theta = 0.0, violation = 0.0;
    const double h = mu / (2.0 * kRho);
    const auto root = [&](double c) { // of a^2 + (c - 2 h) a - c h = 0, without cancellation
        const double u = h - 0.5 * c, r = std::sqrt(h * h + 0.25 * c * c);
        return u >= 0.0 ? u + r : c * h / (r - u);
    };
    for (int k = 0; k < nr; ++k) {
        const double c = at(g, k, w) - (k < nc ? 0.0 : at(s, k - nc, w)), a = root(c), b = root(-c); // b - a = c
        at(n, k, w) = at(trial_n, k, w) = a;
        at(p, k, w) = at(trial_p, k, w) = b;
        sum += a + b;
        logs += std::log(std::max(a, kTiny)) + std::log(std::max(b, kTiny));
        theta += std::fabs(c);
        violation = std::max(violation, std::fabs(c));
        at(g, k, w) += a - b;
    }
    for (int k = 0; k < nx; ++k) at(trial_x, k, w) = at(x, k, w);
    for (int i = 0; i < nd; ++i) at(trial_s, i, w) = at(s, i, w);
    terms_[w].np_sum = sum;
    terms_[w].np_logs = logs;
    terms_[w].raw_theta = theta;
    terms_[w].raw_violation = violation;
}

/// Start the restoration phase from the current point.
template <int W> void LaneSolver<W>::enter_restoration(int w) {
    Lane &l = lanes_[w];
    Outer &o = l.outer;
    double violation = 0.0;
    for (int k = 0; k < nr; ++k)
        violation = std::max(violation, std::fabs(at(g, k, w) - (k < nc ? 0.0 : at(s, k - nc, w))));
    o.mu = l.mu;
    o.tau = l.tau;
    o.dw_last = l.dw > 0 ? l.dw : l.dw_last;
    o.theta_max = l.theta_max;
    o.theta_min = l.theta_min;
    o.theta = l.theta;
    o.phi = l.phi;
    o.violation = violation;
    o.filter = std::move(l.filter);
    o.filter_resets = l.filter_resets;
    o.filter_rejections = l.filter_rejections;
    o.acceptable = l.acceptable;
    o.last_by_filter = l.last_by_filter;
    copy_lane(w, true, o.data, {&zxl, &zxu, &zsl, &zsu});
    o.distances.clear();
    each_bound(w, [&](double, double distance, double, double) { o.distances.push_back(distance); });
    l.filter.clear();
    l.restoration = l.first_restoration = true;
    l.mu = mu_[w] = std::max(l.mu, violation);
    l.tau = 0.99;
    l.tolerance = options_.tolerance;
    l.dw = l.dw_last = 0.0;
    l.theta_max = l.theta_min = -1;
    l.filter_resets = l.filter_rejections = l.acceptable = l.watchdog.short_steps = 0;
    l.last_by_filter = l.tiny_last = l.tiny_twice = l.watchdog.on = false;
    for (int k = 0; k < nx; ++k) {
        const double v = at(x, k, w), d = 1.0 / std::max(1.0, std::fabs(v));
        at(ref_x, k, w) = v;
        at(ref_weight, k, w) = d * d;
    }
    best_np(w, l.mu);
    terms_[w].prox = 0.0;
    for (const Array *a : {&zxl, &zxu, &zsl, &zsu})
        for (std::size_t i = static_cast<std::size_t>(w); i < a->size(); i += W)
            a->data()[i] = std::min(a->data()[i], kRho);
    for (int k = 0; k < nr; ++k) {
        at(zn, k, w) = l.mu / at(n, k, w);
        at(zp, k, w) = l.mu / at(p, k, w);
        at(y, k, w) = 0.0;
    }
    ++l.result.iterations;
    l.phase = Phase::Iterate;
}

/// Back to the regular problem if its filter takes the point.
template <int W> void LaneSolver<W>::leave_restoration(int w) {
    Lane &l = lanes_[w];
    Outer &o = l.outer;
    if (terms_[w].raw_violation > std::max(0.9 * o.violation, std::min(options_.tolerance, 1e-4))) return;
    const double phi = regular_phi(o.mu, at(f, 0, w), terms_[w]), theta = terms_[w].raw_theta;
    for (const FilterEntry &e : o.filter)
        if (!at_most(phi, e.phi, e.phi) && !at_most(theta, e.theta, e.theta)) return;
    if (!at_most(theta, (1.0 - kGammaTheta) * o.theta, o.theta) && !at_most(phi - o.phi, -kGammaPhi * o.theta, o.phi))
        return;
    for (int k = 0; k < nr; ++k) {
        at(g, k, w) += at(p, k, w) - at(n, k, w);
        at(y, k, w) = 0.0;
    }
    l.restoration = false;
    l.mu = mu_[w] = o.mu;
    l.tau = o.tau;
    l.dw = 0.0;
    l.dw_last = o.dw_last;
    l.theta_max = o.theta_max;
    l.theta_min = o.theta_min;
    l.filter = std::move(o.filter);
    l.filter_resets = o.filter_resets;
    l.filter_rejections = o.filter_rejections;
    l.acceptable = o.acceptable;
    l.last_by_filter = o.last_by_filter;
    l.tolerance = options_.tolerance;
    l.watchdog.on = l.soft = l.tiny_last = l.tiny_twice = false;
    l.watchdog.short_steps = l.soft_steps = 0;
    reset_np(w);
    // Bound multipliers: as if the whole restoration had been one Newton step from where it started.
    copy_lane(w, false, o.data, {&zxl, &zxu, &zsl, &zsu});
    const double *const start = o.distances.data();
    for (int k = 0; k < nx; ++k) at(trial_x, k, w) = at(x, k, w);
    for (int i = 0; i < nd; ++i) at(trial_s, i, w) = at(s, i, w);
    const auto step_z = [&](double z, double before, double now) { return (l.mu + (before - now) * z) / before - z; };
    double ratio = 0.0, largest = 0.0;
    each_bound(
        w, [&](double &z, double before, double, double now) { ratio = std::max(ratio, -step_z(z, before, now) / z); },
        start);
    const double alpha = ratio > l.tau ? l.tau / ratio : 1.0;
    each_bound(
        w,
        [&](double &z, double before, double, double now) {
            z += alpha * step_z(z, before, now);
            largest = std::max(largest, z);
        },
        start);
    if (largest > 1000.0) each_bound(w, [](double &z, double, double, double) { z = 1.0; });
    each_bound(w, [&](double &z, double, double, double now) { clamp_multiplier(z, l.mu, now); });
}

SMF_BATCH_ISA_END
} // namespace smf::batch
SMF_BATCH_TARGET_END
