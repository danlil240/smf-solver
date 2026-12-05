#pragma once
// LaneSolver: filter line search with second-order corrections and watchdog. Included by lane_solver.hpp.

SMF_BATCH_TARGET_BEGIN
namespace smf::batch {
SMF_BATCH_ISA_BEGIN

template <int W> void LaneSolver<W>::line_search(const bool *on) {
    bool done[W];
    longest_steps(on, done);
    bool overwritten = false; // the trial points, by a solve
    while (!std::all_of(done, done + W, [](bool d) { return d; })) {
        bool want[W] = {}, first[W] = {};
        try_points(on, done, want, first);
        overwritten = std::any_of(want, want + W, [](bool b) { return b; });
        if (overwritten) correct(want, first, done);
    }
    bool accepted[W], corrected[W], any = false;
    for (int w = 0; w < W; ++w) {
        accepted[w] = on[w] && lanes_[w].accepted;
        corrected[w] = accepted[w] && lanes_[w].correcting;
        any |= accepted[w];
    }
    if (overwritten && any) trial_points(on);
    commit(corrected);
    accept(accepted);
    for (int w = 0; w < W; ++w) {
        if (accepted[w] && lanes_[w].restoration) leave_restoration(w);
        if (on[w] && !accepted[w]) no_step(w);
    }
}

/// Slope of the barrier function, violation, the longest steps that keep the fraction tau of every distance, and from
/// them the start of each lane's line search.
template <int W> void LaneSolver<W>::longest_steps(const bool *on, bool *done) {
    alignas(64) double slope[W], theta[W], longest[W], large[W], tau[W];
    const T eps = 10.0 * kEpsilon, one = 1.0, mu = T::load(mu_);
    T dot = 0.0, size = -1.0, violation = 0.0; // size: positive when the step changes a variable noticeably
    T ratio = 0.0, z_ratio = 0.0;              // largest decrease of a distance and of a multiplier, relative to it
    const auto bound = [&](T d, T q, T z) {    // step of the distance, distance, multiplier
        const T inv = one / (q * z);
        ratio = max(ratio, -(d * z) * inv);
        z_ratio = max(z_ratio, (z * (q + d) - mu) * inv);
    };
    each(x_segments_, [&]<bool LOWER, bool UPPER>(int i, int l, int u) {
        const T d = get(step_x, i), xi = get(x, i);
        dot = fma(get(phi_x, i), d, dot);
        size = max(size, fnma(eps, abs(xi) + one, abs(d)));
        if constexpr (LOWER) bound(d, xi - get(bxl, l), get(zxl, l));
        if constexpr (UPPER) bound(-d, get(bxu, u) - xi, get(zxu, u));
    });
    for (int k = 0; k < nc; ++k) violation = violation + abs(get(g, k));
    each(s_segments_, [&]<bool LOWER, bool UPPER>(int i, int l, int u) {
        const T d = get(step_s, i), si = get(s, i);
        dot = fma(phi_s(i), d, dot);
        size = max(size, fnma(eps, abs(si) + one, abs(d)));
        violation = violation + abs(get(g, nc + i) - si);
        if constexpr (LOWER) bound(d, si - get(bsl, l), get(zsl, l));
        if constexpr (UPPER) bound(-d, get(bsu, u) - si, get(zsu, u));
    });
    if (any_restoration_) {
        const M rm = M::from(in_restoration_);
        const T cost = T(kRho) + T(kDamping) * mu;
        T dot2 = dot, size2 = size, r1 = ratio, r2 = z_ratio;
        for (int k = 0; k < nr; ++k) {
            const T a = get(step_n, k), b = get(step_p, k), u = get(n, k), v = get(p, k), zu = get(zn, k),
                    zv = get(zp, k);
            const T iu = one / (u * zu), iv = one / (v * zv);
            dot2 = dot2 + (cost - mu * zu * iu) * a + (cost - mu * zv * iv) * b;
            size2 = max(size2, max(fnma(eps, u + one, abs(a)), fnma(eps, v + one, abs(b))));
            r1 = max(r1, max(-(a * zu) * iu, -(b * zv) * iv));
            r2 = max(r2, max((zu * (u + a) - mu) * iu, (zv * (v + b) - mu) * iv));
        }
        dot = select(rm, dot2, dot);
        size = select(rm, size2, size);
        ratio = select(rm, r1, ratio);
        z_ratio = select(rm, r2, z_ratio);
    }
    dot.store(slope);
    size.store(large);
    violation.store(theta);
    z_ratio.store(z_ratio_);
    for (int w = 0; w < W; ++w) tau[w] = lanes_[w].tau;
    const T ta = T::load(tau);
    select(ta < ratio, ta / ratio, one).store(longest);

    for (int w = 0; w < W; ++w) {
        Lane &l = lanes_[w];
        Watchdog &dog = l.watchdog;
        done[w] = !on[w];
        l.accepted = l.correcting = l.tiny = l.restored = l.new_direction = false;
        if (!on[w]) continue;
        l.phase = Phase::Iterate;
        l.steps = l.corrections = 0;
        const double phi = phi_of(l, at(f, 0, w), terms_[w]);
        l.tiny = large[w] <= 0.0 && theta[w] <= 1e-4;
        if (dog.on && l.tiny) {
            dog.on = l.tiny = false;
            go_back(w, 1.0);
            continue;
        }
        if (!dog.on && !l.tiny && !l.soft && dog.short_steps >= 10) {
            dog.on = true;
            dog.trials = 0;
            dog.alpha = longest[w];
            dog.theta = theta[w];
            dog.phi = phi;
            dog.slope = slope[w];
            dog.f = at(f, 0, w);
            dog.terms = terms_[w];
            snapshot(w, true);
        }
        l.theta = dog.on ? dog.theta : theta[w];
        l.phi = dog.on ? dog.phi : phi;
        l.slope = dog.on ? dog.slope : slope[w];
        set_theta_limits(l);
        l.alpha = l.alpha_max = longest[w];
        l.alpha_test = dog.on ? dog.alpha : l.alpha; // the step that theta, phi and slope belong to
        l.alpha_min = dog.on ? l.alpha_max : smallest_step(l, l.slope);
        if (l.tiny) continue;
        l.tiny_last = false;
        if (l.soft) done[w] = true; // the soft restoration phase goes on in no_step()
    }
}

/// Evaluates one trial point per lane; lanes that are done repeat theirs.
template <int W> void LaneSolver<W>::trial_points(const bool *on) {
    bool correcting[W], any = false;
    for (int w = 0; w < W; ++w) {
        any |= correcting[w] = lanes_[w].correcting;
        alpha_[w] = !on[w] ? 0.0 : correcting[w] ? lanes_[w].alpha_correction : lanes_[w].alpha;
    }
    const M cm = M::from(correcting);
    const T alpha = T::load(alpha_);
    if (any_restoration_)
        trial_values<true, true, true>(alpha, cm);
    else if (any)
        trial_values<false, true, true>(alpha, cm);
    else
        trial_values<false, true, false>(alpha, cm);
}

/// One trial point per lane. want: the lane asks for a second-order correction, `first` the first one of this search.
template <int W> void LaneSolver<W>::try_points(const bool *on, bool *done, bool *want, bool *first) {
    trial_points(on);
    for (int w = 0; w < W; ++w) {
        if (done[w]) continue;
        Lane &l = lanes_[w];
        Watchdog &dog = l.watchdog;
        const double theta = trial_theta_[w], phi = phi_of(l, at(trial_f, 0, w), trial_terms_[w]);
        const bool finite = std::isfinite(phi) && std::isfinite(theta);
        if (l.tiny) {
            if (finite) {
                double largest = 0.0;
                for (int k = 0; k < nr; ++k) largest = std::max(largest, std::fabs(at(step_y, k, w)));
                if (l.tiny_last) l.tiny_twice = true;
                l.tiny_last = largest < 1e-2;
                l.accepted = true;
                dog.short_steps = 0;
            }
            done[w] = true;
            continue;
        }
        if (acceptable(l, l.alpha_test, theta, phi)) {
            dog.on = false;
            if (!switching(l, l.alpha_test) || !armijo(l, l.alpha_test, phi)) add_to_filter(l);
            l.accepted = done[w] = true;
            dog.short_steps = l.steps == 0 ? 0 : dog.short_steps + 1;
            continue;
        }
        if (l.correcting) {
            if (++l.corrections < 4 && finite && theta <= 0.99 * l.correction_theta) {
                want[w] = true;
                l.correction_theta = theta;
            } else {
                l.correcting = false;
                backtrack(w, done);
            }
            continue;
        }
        if (dog.on) {
            if (finite && ++dog.trials <= 3) {
                l.accepted = done[w] = true;
            } else {
                dog.on = false;
                go_back(w, 0.5);
            }
            continue;
        }
        if (l.steps == 0 && finite && theta >= l.theta && l.alpha == l.alpha_max && !l.restored) {
            want[w] = first[w] = true;
            l.correction_theta = theta;
            l.corrections = 0;
            l.alpha_correction = l.alpha;
            continue;
        }
        backtrack(w, done);
    }
}

/// Second-order corrections: the trial's constraint values on top of the last right-hand side.
template <int W> void LaneSolver<W>::correct(const bool *want, const bool *first, bool *done) {
    alignas(64) double last[W];
    for (int w = 0; w < W; ++w) last[w] = lanes_[w].alpha_correction;
    const T alpha = T::load(last);
    const M wm = M::from(want), fm = M::from(first), none = M::from(first_multipliers_);
    const auto update = [&](int k, T start, T violation) {
        const T c = get(cor_rhs, k);
        put(cor_rhs, k, select(wm, alpha * select(fm, start, c) - violation, c));
    };
    for (int k = 0; k < nc; ++k) update(k, row_rhs<false, Rows::Violation, false>(k, none), get(trial_g, k));
    for (int i = 0; i < nd; ++i)
        update(nc + i, row_rhs<false, Rows::Violation, true>(nc + i, none), get(trial_g, nc + i) - get(trial_s, i));
    // solve() overwrites all second-order directions, so a lane that keeps its own takes it as its direction now.
    bool keep[W];
    for (int w = 0; w < W; ++w) keep[w] = lanes_[w].correcting && !want[w];
    commit(keep);
    double ratio[W];
    alignas(64) double longest[W];
    solve(want, false, Rows::Correction, cor_x, cor_s, cor_y, cor_n, cor_p, ratio);
    max_step(cor_x, cor_s, cor_n, cor_p, longest);
    for (int w = 0; w < W; ++w) {
        if (!want[w]) continue;
        lanes_[w].correcting = ratio[w] <= kRefineLimit;
        if (lanes_[w].correcting)
            lanes_[w].alpha_correction = longest[w];
        else
            backtrack(w, done);
    }
}

/// The trial points' variables, and their part of the barrier terms.
template <int W>
template <bool STEP, bool CORRECTION>
void LaneSolver<W>::trial_variables(T alpha, M correcting, LogSum<W> &logs_, T &single_) {
    LogSum<W> logs = logs_;
    T single = single_;
    const T tiny = kTiny;
    each(x_segments_, [&]<bool LOWER, bool UPPER>(int i, int l, int u) {
        T q;
        if constexpr (STEP) {
            T d = get(step_x, i);
            if constexpr (CORRECTION) d = select(correcting, get(cor_x, i), d);
            q = fma(alpha, d, get(x, i));
            put(trial_x, i, q);
        } else {
            q = get(trial_x, i);
        }
        if constexpr (LOWER) {
            const T d = q - get(bxl, l);
            logs.add(max(d, tiny));
            if constexpr (!UPPER) single = single + d;
        }
        if constexpr (UPPER) {
            const T d = get(bxu, u) - q;
            logs.add(max(d, tiny));
            if constexpr (!LOWER) single = single + d;
        }
    });
    logs_ = logs;
    single_ = single;
}

/// Functions at the trial points: scaled values, violation and barrier terms; for lanes in restoration those of both
/// problems. STEP: the trial points are computed here, otherwise they are there already; CORRECTION: some with the
/// second-order direction.
template <int W>
template <bool RESTORATION, bool STEP, bool CORRECTION>
void LaneSolver<W>::trial_values(T alpha, M correcting) {
    T single = 0.0, theta = 0.0, raw_theta = 0.0, raw_violation = 0.0, np_sum = 0.0;
    LogSum<W> logs, np_logs;
    trial_variables<STEP, CORRECTION>(alpha, correcting, logs, single);
    Lap lap;
    functions_.values(trial_x.data(), params.data(), row_scale.data(), trial_f.data(), trial_g.data());
    put(trial_f, 0, get(trial_f, 0) * get(f_scale, 0));
    lap(stats.evaluate);
    const M rm = M::from(in_restoration_);
    const T tiny = kTiny, zero = 0.0;
    const auto slack = [&](int k, T violation) { // n - p of row k
        T a, b;
        if constexpr (STEP) {
            a = fma(alpha, select(correcting, get(cor_n, k), get(step_n, k)), get(n, k));
            b = fma(alpha, select(correcting, get(cor_p, k), get(step_p, k)), get(p, k));
            put(trial_n, k, a);
            put(trial_p, k, b);
        } else {
            a = get(trial_n, k);
            b = get(trial_p, k);
        }
        raw_theta = raw_theta + abs(violation);
        raw_violation = max(raw_violation, abs(violation));
        np_sum = np_sum + a + b;
        np_logs.add(max(a, tiny));
        np_logs.add(max(b, tiny));
        return select(rm, a - b, zero);
    };
    for (int k = 0; k < nc; ++k) {
        T v = get(trial_g, k) - get(eq_value, k);
        if constexpr (RESTORATION) v = v + slack(k, v);
        put(trial_g, k, v);
        theta = theta + abs(v);
    }
    each(s_segments_, [&]<bool LOWER, bool UPPER>(int i, int l, int u) {
        T v = get(trial_g, nc + i), q;
        if constexpr (STEP) {
            T d = get(step_s, i);
            if constexpr (CORRECTION) d = select(correcting, get(cor_s, i), d);
            q = fma(alpha, d, get(s, i));
            put(trial_s, i, q);
        } else {
            q = get(trial_s, i);
        }
        if constexpr (RESTORATION) {
            v = v + slack(nc + i, v - q);
            put(trial_g, nc + i, v);
        }
        theta = theta + abs(v - q);
        if constexpr (LOWER) {
            const T d = q - get(bsl, l);
            logs.add(max(d, tiny));
            if constexpr (!UPPER) single = single + d;
        }
        if constexpr (UPPER) {
            const T d = get(bsu, u) - q;
            logs.add(max(d, tiny));
            if constexpr (!LOWER) single = single + d;
        }
    });
    theta.store(trial_theta_);
    const auto each = [](T v, auto &&set) {
        alignas(64) double q[W];
        v.store(q);
        for (int w = 0; w < W; ++w) set(w, q[w]);
    };
    each(logs.get(), [&](int w, double v) { trial_terms_[w].logs = v; });
    each(single, [&](int w, double v) { trial_terms_[w].single = v; });
    if constexpr (RESTORATION) {
        T prox = 0.0;
        for (int k = 0; k < nx; ++k) {
            const T d = get(trial_x, k) - get(ref_x, k);
            prox = fma(get(ref_weight, k) * d, d, prox);
        }
        each(raw_theta, [&](int w, double v) { trial_terms_[w].raw_theta = v; });
        each(raw_violation, [&](int w, double v) { trial_terms_[w].raw_violation = v; });
        each(np_sum, [&](int w, double v) { trial_terms_[w].np_sum = v; });
        each(T(0.5) * prox, [&](int w, double v) { trial_terms_[w].prox = v; });
        each(np_logs.get(), [&](int w, double v) { trial_terms_[w].np_logs = v; });
    }
}

/// Longest steps of the variables, at most 1, that leave the fraction 1 - tau of every distance.
template <int W>
void LaneSolver<W>::max_step(const Array &px, const Array &ps, const Array &pn, const Array &pp, double *alpha) const {
    alignas(64) double tau[W];
    for (int w = 0; w < W; ++w) tau[w] = lanes_[w].tau;
    const T ta = T::load(tau);
    T r = 0.0; // largest -step / distance
    const auto add = [&](const Array &step, const Array &v, const std::vector<int> &index, const Array &bound, T sign) {
        for (int k = 0; k < count(index); ++k) {
            const int i = index[static_cast<std::size_t>(k)];
            r = max(r, sign * get(step, i) / (sign * (get(bound, k) - get(v, i))));
        }
    };
    add(px, x, m_.x_lower, bxl, -1.0);
    add(px, x, m_.x_upper, bxu, 1.0);
    add(ps, s, m_.s_lower, bsl, -1.0);
    add(ps, s, m_.s_upper, bsu, 1.0);
    if (any_restoration_) {
        T q = r;
        for (int k = 0; k < nr; ++k) q = max(max(q, -get(pn, k) / get(n, k)), -get(pp, k) / get(p, k));
        r = select(M::from(in_restoration_), q, r);
    }
    select(ta < r, ta / r, T(1.0)).store(alpha);
}

/// Filter acceptance of a trial point with violation theta and barrier function phi.
template <int W> bool LaneSolver<W>::acceptable(Lane &l, double alpha, double theta, double phi) {
    if (!std::isfinite(theta) || !std::isfinite(phi)) return false;
    set_theta_limits(l);
    if (theta > l.theta_max) return false;
    bool ok;
    if (alpha > 0 && switching(l, alpha) && l.theta <= l.theta_min) {
        ok = armijo(l, alpha, phi);
    } else {
        if (phi > l.phi) { // not when phi grows by more than five orders of magnitude
            const double base = std::fabs(l.phi) > 10.0 ? std::log10(std::fabs(l.phi)) : 1.0;
            if (std::log10(phi - l.phi) > 5.0 + base) {
                l.last_by_filter = false;
                return false;
            }
        }
        ok =
            at_most(theta, (1.0 - kGammaTheta) * l.theta, l.theta) || at_most(phi - l.phi, -kGammaPhi * l.theta, l.phi);
    }
    if (!ok) {
        l.last_by_filter = false;
        return false;
    }
    for (const FilterEntry &e : l.filter) {
        if (at_most(phi, e.phi, e.phi) || at_most(theta, e.theta, e.theta)) continue;
        l.last_by_filter = true;
        return false;
    }
    // IPOPT's filter reset heuristic.
    if (l.filter_resets < 5) {
        if (!l.last_by_filter) {
            l.filter_rejections = 0;
        } else if (++l.filter_rejections >= 5) {
            l.filter.clear();
            ++l.filter_resets;
            l.filter_rejections = 0;
        }
    }
    l.last_by_filter = false;
    return true;
}

template <int W> double LaneSolver<W>::smallest_step(const Lane &l, double slope) const {
    double a = kGammaTheta;
    if (slope < 0) {
        a = std::min(a, kGammaPhi * l.theta / -slope);
        if (l.theta <= l.theta_min) a = std::min(a, std::pow(l.theta, kThetaPower) / std::pow(-slope, kPhiPower));
    }
    return 0.05 * a;
}

template <int W> void LaneSolver<W>::snapshot(int w, bool save) {
    std::vector<double> &data = lanes_[w].watchdog.data;
    const std::size_t pos = copy_lane(
        w, save, data,
        {&x, &s, &y, &zxl, &zxu, &zsl, &zsu, &g, &phi_x, &rhs_s, &step_x, &step_s, &step_y, &bxl, &bxu, &bsl, &bsu});
    if (lanes_[w].restoration) copy_lane(w, save, data, {&n, &p, &zn, &zp, &step_n, &step_p}, pos);
}

/// The second-order direction of these lanes becomes their direction.
template <int W> void LaneSolver<W>::commit(const bool *lanes) {
    bool any = false;
    for (int w = 0; w < W; ++w) {
        if (!lanes[w]) continue;
        any = lanes_[w].new_direction = true;
        lanes_[w].alpha = lanes_[w].alpha_correction;
        lanes_[w].correcting = false;
    }
    if (!any) return;
    take_steps(lanes);
}

/// cor_* to step_* in these lanes.
template <int W> void LaneSolver<W>::take_steps(const bool *lanes) {
    const M mask = M::from(lanes);
    const auto copy = [&](const Array &to, const Array &from, int size) {
        for (int k = 0; k < size; ++k) put(to, k, select(mask, get(from, k), get(to, k)));
    };
    copy(step_x, cor_x, nx);
    copy(step_s, cor_s, nd);
    copy(step_y, cor_y, nr);
    if (!any_restoration_) return;
    copy(step_n, cor_n, nr);
    copy(step_p, cor_p, nr);
}

template <int W> void LaneSolver<W>::backtrack(int w, bool *done) {
    Lane &l = lanes_[w];
    l.alpha *= 0.5;
    l.alpha_test = l.alpha;
    ++l.steps;
    if (l.alpha <= l.alpha_min) done[w] = true; // nothing acceptable: see no_step()
}

/// The watchdog gave up: back to the point and direction it started from, usually skipping the full step.
template <int W> void LaneSolver<W>::go_back(int w, double shorter) {
    Lane &l = lanes_[w];
    const Watchdog &dog = l.watchdog;
    const auto keep = [&](std::vector<double> &to, const Array &a, int size) {
        to.resize(static_cast<std::size_t>(size));
        for (int k = 0; k < size; ++k) to[static_cast<std::size_t>(k)] = at(a, k, w);
    };
    keep(keep_x_, step_x, nx);
    keep(keep_s_, step_s, nd);
    if (l.restoration) {
        keep(keep_n_, step_n, nr);
        keep(keep_p_, step_p, nr);
    }
    snapshot(w, false);
    at(f, 0, w) = dog.f;
    terms_[w] = dog.terms;
    l.restored = l.new_direction = true;
    l.theta = dog.theta;
    l.phi = dog.phi;
    l.slope = dog.slope;
    l.alpha_max = dog.alpha;
    l.alpha = l.alpha_test = shorter * dog.alpha;
    l.steps = 0;
    // IPOPT computes the smallest step from the restored gradient and the latest direction.
    double slope = 0.0;
    for (int k = 0; k < nx; ++k) slope += at(phi_x, k, w) * keep_x_[static_cast<std::size_t>(k)];
    for (int i = 0; i < nd; ++i) slope += (at(y, nc + i, w) - at(rhs_s, i, w)) * keep_s_[static_cast<std::size_t>(i)];
    if (l.restoration) {
        const double cost = kRho + kDamping * l.mu;
        for (int k = 0; k < nr; ++k)
            slope += (cost - l.mu / at(n, k, w)) * keep_n_[static_cast<std::size_t>(k)] +
                     (cost - l.mu / at(p, k, w)) * keep_p_[static_cast<std::size_t>(k)];
    }
    l.alpha_min = smallest_step(l, slope);
    l.watchdog.short_steps = 0;
}

/// Moves the accepted lanes to their trial points.
template <int W> void LaneSolver<W>::accept(const bool *accepted) {
    bool changed = false;
    alignas(64) double tau[W];
    for (int w = 0; w < W; ++w) {
        alpha_[w] = accepted[w] ? lanes_[w].alpha : 0.0;
        tau[w] = lanes_[w].tau;
        changed |= accepted[w] && lanes_[w].new_direction;
    }
    const M am = M::from(accepted), rm = M::from(in_restoration_);
    const T alpha = T::load(alpha_), mu = T::load(mu_), zero = 0.0, one = 1.0, ta = T::load(tau);
    // Longest step of the bound multipliers, from the point before the step. longest_steps() has computed it for the
    // first direction of the search. It is the same code for the lanes whose direction has not changed, up to rounding,
    // so those keep their value.
    T ratio = T::load(z_ratio_);
    if (changed) {
        T longest = 0.0;
        const auto add = [&](const Array &z, const Array &v, const Array &bound, const Array &step,
                             const std::vector<int> &index, T sign) {
            for (int k = 0; k < count(index); ++k) {
                const int i = index[static_cast<std::size_t>(k)];
                const T zk = get(z, k), q = sign * (get(v, i) - get(bound, k));
                longest = max(longest, (zk * (q + sign * get(step, i)) - mu) / (q * zk));
            }
        };
        add(zxl, x, bxl, step_x, m_.x_lower, one);
        add(zxu, x, bxu, step_x, m_.x_upper, -one);
        add(zsl, s, bsl, step_s, m_.s_lower, one);
        add(zsu, s, bsu, step_s, m_.s_upper, -one);
        if (any_restoration_) {
            T q = longest;
            for (int k = 0; k < nr; ++k) {
                const T a = get(zn, k), b = get(zp, k), u = get(n, k), v = get(p, k);
                q = max(q, max((a * (u + get(step_n, k)) - mu) / (u * a), (b * (v + get(step_p, k)) - mu) / (v * b)));
            }
            longest = select(rm, q, longest);
        }
        bool renewed[W];
        for (int w = 0; w < W; ++w) renewed[w] = lanes_[w].new_direction;
        ratio = select(M::from(renewed), longest, ratio);
    }
    const T alpha_z = select(am, select(ta < ratio, ta / ratio, one), zero), lowest = 1.0 / kSigma, highest = kSigma,
            least = T(kEpsilon) * min(one, mu);
    const auto next = [&](T z, T distance, T step, T new_distance) SMF_BATCH_INLINE_LAMBDA {
        const T z1 = fma(alpha_z, (mu - z * (distance + step)) / distance, z), c = mu / new_distance;
        return select(am, select(new_distance < least, z1, min(max(z1, c * lowest), c * highest)), z);
    };
    each(x_segments_, [&]<bool LOWER, bool UPPER>(int i, int l, int u) {
        const T q = get(trial_x, i), d = get(step_x, i), before = get(x, i);
        put(x, i, select(am, q, before));
        if constexpr (LOWER) put(zxl, l, next(get(zxl, l), before - get(bxl, l), d, q - get(bxl, l)));
        if constexpr (UPPER) put(zxu, u, next(get(zxu, u), get(bxu, u) - before, -d, get(bxu, u) - q));
    });
    if (any_restoration_) {
        for (int k = 0; k < nr; ++k) {
            const T a = get(trial_n, k), b = get(trial_p, k), u = get(n, k), v = get(p, k), z1 = get(zn, k),
                    z2 = get(zp, k);
            put(zn, k, select(rm, next(z1, u, get(step_n, k), a), z1));
            put(zp, k, select(rm, next(z2, v, get(step_p, k), b), z2));
            put(n, k, select(rm, select(am, a, u), u));
            put(p, k, select(rm, select(am, b, v), v));
        }
    }
    const auto row = [&](int k) {
        const T yk = get(y, k);
        put(y, k, select(am, fma(alpha, get(step_y, k), yk), yk));
        put(g, k, select(am, get(trial_g, k), get(g, k)));
    };
    for (int k = 0; k < nc; ++k) row(k);
    each(s_segments_, [&]<bool LOWER, bool UPPER>(int i, int l, int u) {
        const T q = get(trial_s, i), d = get(step_s, i), before = get(s, i);
        row(nc + i);
        put(s, i, select(am, q, before));
        if constexpr (LOWER) put(zsl, l, next(get(zsl, l), before - get(bsl, l), d, q - get(bsl, l)));
        if constexpr (UPPER) put(zsu, u, next(get(zsu, u), get(bsu, u) - before, -d, get(bsu, u) - q));
    });
    put(f, 0, select(am, get(trial_f, 0), get(f, 0)));
    for (int w = 0; w < W; ++w) {
        if (!accepted[w]) continue;
        Lane &l = lanes_[w];
        terms_[w] = trial_terms_[w];
        ++l.result.iterations;
        l.result.restoration_iterations += l.restoration;
        l.phase = Phase::Iterate;
    }
}

SMF_BATCH_ISA_END
} // namespace smf::batch
SMF_BATCH_TARGET_END
