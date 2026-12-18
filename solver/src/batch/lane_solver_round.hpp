#pragma once
// LaneSolver: one round of all lanes. Included by lane_solver.hpp.

SMF_BATCH_TARGET_BEGIN
namespace smf::batch {
SMF_BATCH_ISA_BEGIN

template <int W> void LaneSolver<W>::round() {
    Lap lap;
    ++stats.rounds;
    bool starting = false;
    any_restoration_ = any_elastic_ = false;
    for (int w = 0; w < W; ++w) {
        Lane &l = lanes_[w];
        l.fresh = false;
        stats.lanes_busy += l.phase != Phase::Empty;
        starting |= l.phase == Phase::Multipliers;
        in_restoration_[w] = l.restoration;
        any_restoration_ |= l.restoration;
        at(f_weight, 0, w) = l.restoration ? 0.0 : at(f_scale, 0, w);
    }
    evaluate(starting);
    lap(stats.evaluate);

    // Slacks of new problems: the rows' values, pushed inside their bounds.
    for (int w = 0; w < W; ++w) {
        if (lanes_[w].phase != Phase::Multipliers) continue;
        double sum = at(f, 0, w); // not finite when one of the values is not
        for (int k = 0; k < nr; ++k) sum += 0.0 * at(g, k, w);
        if (!std::isfinite(sum)) {
            finish(w, Status::InvalidNumber);
            continue;
        }
        for (int i = 0; i < nd; ++i) at(s, i, w) = at(g, nc + i, w);
        const bool warm = lanes_[w].warm;
        push_inside(s, bsl, bsu, m_.s_lower, m_.s_upper, w, warm ? kWarmPush : kPush);
        if (warm) warm_slacks(w);
    }
    Errors e;
    optimality(e);
    if (starting) terms_at_start();
    for (Lane &l : lanes_) // a warm start has its multipliers
        if (l.phase == Phase::Multipliers && l.warm) l.phase = Phase::Iterate;
    check(e);
    for (const Lane &l : lanes_) any_elastic_ |= l.restoration || l.relaxed;
    any_elastic_ |= any_restoration_;
    // When every lane has just been given its problem, or none, no lane needs a linear system.
    if (std::any_of(lanes_, lanes_ + W,
                    [](const Lane &l) { return l.phase != Phase::Empty && l.phase != Phase::Scale; })) {
        build_system();
        lap(stats.other);
        if (any_elastic_)
            factorize<true>(lap);
        else
            factorize<false>(lap);
    }

    bool on[W], any = false;
    for (int w = 0; w < W; ++w) {
        Lane &l = lanes_[w];
        on[w] = false;
        if (l.phase == Phase::Empty || l.phase == Phase::Scale) continue;
        ++l.result.factorizations;
        on[w] = ldlt_.finite(w) && ldlt_.negative(w) == nc;
        if (!on[w]) regularize(w);
        any |= on[w];
    }
    if (any) {
        double ratio[W];
        solve(on, true, Rows::Violation, step_x, step_s, step_y, step_n, step_p, ratio);
        relax_rows(on, ratio);
        for (int w = 0; w < W; ++w) {
            if (!on[w] || ratio[w] <= kRefineLimit) continue;
            if (lanes_[w].phase == Phase::Multipliers) {
                for (int k = 0; k < nr; ++k) at(step_y, k, w) = 0.0;
            } else {
                on[w] = false;
                regularize(w);
            }
        }
    }
    lap(stats.solve);

    any = false;
    for (int w = 0; w < W; ++w) {
        Lane &l = lanes_[w];
        if (l.phase == Phase::Multipliers && on[w]) {
            double largest = 0.0;
            for (int k = 0; k < nr; ++k) largest = std::max(largest, std::fabs(at(step_y, k, w)));
            const bool use = std::isfinite(largest) && largest <= 1000.0;
            for (int k = 0; k < nr; ++k) at(y, k, w) = use ? at(step_y, k, w) : 0.0;
            for (int k = 0; k < nx; ++k) at(step_x, k, w) = 0.0;
            for (int i = 0; i < nd; ++i) at(step_s, i, w) = 0.0;
            for (int k = 0; k < nr; ++k) at(step_y, k, w) = 0.0;
            l.phase = Phase::Iterate;
            on[w] = false;
        } else if (l.phase == Phase::Scale && !l.fresh) {
            scale(w);
            l.phase = Phase::Multipliers;
        }
        any |= on[w];
    }
    if (any) {
        const double before = stats.evaluate;
        line_search(on);
        lap(stats.line_search);
        stats.line_search -= stats.evaluate - before; // the trial points' functions count as evaluation
    }
}

/// The condensed matrix of all lanes and its factorization. Completes the condensed right-hand side.
template <int W> template <bool ELASTIC> void LaneSolver<W>::factorize(Lap &lap) {
    add_products<W>(
        kkt_, m_, hess.data(), jac.data(), sigma_x.data(), kShift,
        [&](auto &&add) SMF_BATCH_INLINE_LAMBDA { build_rows<ELASTIC>(add); }, sums.data(), reduced.data());
    lap(stats.assemble);
    const auto delta = [&]([[maybe_unused]] int k) {
        if constexpr (ELASTIC)
            return get(row_diag, k);
        else
            return T(kShift);
    };
    ldlt_.factor_with(
        [&](int node, double *panel) {
            put_entries<W>(kkt_, node, hess.data(), jac.data(), sigma_x.data(), kShift, delta, sums.data(), panel);
        },
        reduced.data(), work.data());
    lap(stats.factor);
}

/// Dependent equality rows can leave no solution. The lanes that found none then solve J dx - kShift dy = -c instead,
/// with the same factorization.
template <int W> void LaneSolver<W>::relax_rows(const bool *on, double *ratio) {
    bool relax[W], any = false;
    for (int w = 0; w < W; ++w) {
        relax[w] = on[w] && nc > 0 && lanes_[w].phase != Phase::Multipliers && !lanes_[w].relaxed &&
                   !(ratio[w] <= kRefineLimit);
        any |= relax[w];
    }
    if (!any) return;
    if (!any_elastic_) {
        any_elastic_ = true;
        const T zero = 0.0;
        for (int k = 0; k < nr; ++k) {
            for (const Array *a : {&elastic, &inv_n, &inv_p, &rhs_n, &rhs_p}) put(*a, k, zero);
            put(row_diag, k, kShift);
        }
    }
    for (int w = 0; w < W; ++w) {
        if (!relax[w]) continue;
        lanes_[w].relaxed = true;
        ++lanes_[w].relaxed_steps;
        for (int k = 0; k < nc; ++k) at(elastic, k, w) += kShift;
    }
    double second[W];
    solve(relax, false, Rows::Violation, cor_x, cor_s, cor_y, cor_n, cor_p, second);
    for (int w = 0; w < W; ++w)
        if (relax[w]) ratio[w] = second[w];
    take_steps(relax);
}

/// Derivatives in all lanes, and f and g in those that have none yet.
template <int W> void LaneSolver<W>::evaluate(bool starting) {
    if (starting) {
        bool now[W];
        for (int w = 0; w < W; ++w) now[w] = lanes_[w].phase == Phase::Multipliers;
        const M mask = M::from(now);
        functions_.values(x.data(), params.data(), row_scale.data(), trial_f.data(), trial_g.data());
        put(f, 0, select(mask, get(trial_f, 0) * get(f_scale, 0), get(f, 0)));
        for (int k = 0; k < nc; ++k) put(g, k, select(mask, get(trial_g, k) - get(eq_value, k), get(g, k)));
        for (int k = nc; k < nr; ++k) put(g, k, select(mask, get(trial_g, k), get(g, k)));
    }
    functions_.derivatives(x.data(), params.data(), row_scale.data(), f_weight.data(), y.data(), grad.data(),
                           jac.data(), hess.data(), phi_x.data());
    const T scale = get(f_scale, 0);
    for (int k = 0; k < nx; ++k) put(grad, k, get(grad, k) * scale);
    if (!any_restoration_) return;
    const M rm = M::from(in_restoration_);
    alignas(64) double eta[W];
    for (int w = 0; w < W; ++w) eta[w] = std::sqrt(lanes_[w].mu);
    const T weight = T::load(eta);
    for (int k = 0; k < nx; ++k)
        put(grad, k, select(rm, weight * get(ref_weight, k) * (get(x, k) - get(ref_x, k)), get(grad, k)));
}

/// Optimality errors.
template <int W> void LaneSolver<W>::optimality(Errors &e) {
    T z_sum, cmax, cmin, dual, primal, y_sum, nan;
    for (int pass = 0; pass < 2; ++pass) {
        T smallest = 1.0, zs = 0.0, c1 = 0.0, c0 = std::numeric_limits<double>::infinity(), du = 0.0, pr = 0.0,
          ys = 0.0;
        T bad = 0.0;                       // stays zero unless a derivative is not finite
        const auto bound = [&](T q, T z) { // distance, multiplier
            const T c = z * q;
            zs = zs + z;
            c1 = max(c1, c);
            c0 = min(c0, c);
            smallest = min(q, smallest);
        };
        each(s_segments_, [&]<bool LOWER, bool UPPER>(int i, int l, int u) {
            const T si = get(s, i), yi = get(y, nc + i), v = abs(get(g, nc + i) - si);
            T r = -yi;
            if constexpr (LOWER) {
                const T z = get(zsl, l);
                r = r - z;
                bound(si - get(bsl, l), z);
            }
            if constexpr (UPPER) {
                const T z = get(zsu, u);
                r = r + z;
                bound(get(bsu, u) - si, z);
            }
            du = max(du, abs(r));
            pr = max(pr, v);
            ys = ys + abs(yi);
        });
        each(x_segments_, [&]<bool LOWER, bool UPPER>(int i, int l, int u) {
            const T xi = get(x, i);
            T r = get(grad, i) + get(phi_x, i);
            if constexpr (LOWER) {
                const T z = get(zxl, l);
                r = r - z;
                bound(xi - get(bxl, l), z);
            }
            if constexpr (UPPER) {
                const T z = get(zxu, u);
                r = r + z;
                bound(get(bxu, u) - xi, z);
            }
            du = max(du, abs(r));
            bad = bad + (r - r);
        });
        z_sum = zs;
        cmax = c1;
        cmin = c0;
        dual = du;
        primal = pr;
        y_sum = ys;
        nan = bad;
        if (pass || !move_bounds(smallest)) break;
    }
    for (int k = 0; k < nc; ++k) {
        primal = max(primal, abs(get(g, k)));
        y_sum = y_sum + abs(get(y, k));
    }
    if (any_restoration_) {
        const M rm = M::from(in_restoration_);
        T d2 = dual, z2 = z_sum, c1 = cmax, c0 = cmin;
        const T rho = kRho;
        for (int k = 0; k < nr; ++k) {
            const T yk = get(y, k), a = get(zn, k), b = get(zp, k), ca = a * get(n, k), cb = b * get(p, k);
            d2 = max(d2, max(abs(rho + yk - a), abs(rho - yk - b)));
            z2 = z2 + a + b;
            c1 = max(c1, max(ca, cb));
            c0 = min(c0, min(ca, cb));
        }
        dual = select(rm, d2, dual);
        z_sum = select(rm, z2, z_sum);
        cmax = select(rm, c1, cmax);
        cmin = select(rm, c0, cmin);
    }
    e = {dual + nan, primal, y_sum, z_sum, cmax, cmin};
}

/// Is the largest violation in the caller's units at most `limit`? scaled: the largest scaled one. In the restoration
/// phase that is the one which counts.
template <int W> bool LaneSolver<W>::violation_at_most(int w, double limit, double scaled) const {
    if (lanes_[w].restoration) return scaled <= limit;
    if (scaled * largest_unscale_[w] <= limit) return true;
    for (int k = 0; k < nr; ++k)
        if (!(std::fabs(at(g, k, w) - (k < nc ? 0.0 : at(s, k - nc, w))) * (1.0 / at(row_scale, k, w)) <= limit))
            return false;
    return true;
}

/// A distance lost to rounding moves the bound, as in IPOPT, but at least to the next number. Returns whether one did.
template <int W> bool LaneSolver<W>::move_bounds(T smallest) {
    alignas(64) double v[W];
    smallest.store(v);
    bool moved = false;
    for (int w = 0; w < W; ++w) {
        const double least = least_distance(mu_[w]);
        if (v[w] >= least || (lanes_[w].phase != Phase::Iterate && lanes_[w].phase != Phase::Refactor)) continue;
        moved = true;
        const auto fix = [&](const Array &v_, const std::vector<int> &index, const Array &bound, const Array &z,
                             double sign) {
            for (int k = 0; k < count(index); ++k) {
                double &b = at(bound, k, w);
                const double value = at(v_, index[static_cast<std::size_t>(k)], w), q = sign * (b - value);
                if (q >= least) continue;
                const double room = std::pow(kEpsilon, 0.75) * std::max(1.0, std::fabs(b)) + std::max(q, 0.0);
                const double wanted = std::min(std::max(mu_[w] / at(z, k, w), least), room);
                b += sign * (wanted - q);
                if (sign * (b - value) < least)
                    b = std::nextafter(value, sign * std::numeric_limits<double>::infinity());
            }
        };
        fix(x, m_.x_lower, bxl, zxl, -1.0);
        fix(x, m_.x_upper, bxu, zxu, 1.0);
        fix(s, m_.s_lower, bsl, zsl, -1.0);
        fix(s, m_.s_upper, bsu, zsu, 1.0);
    }
    return moved;
}

/// Barrier terms of problems at their start.
template <int W> void LaneSolver<W>::terms_at_start() {
    T single = 0.0;
    LogSum<W> logs;
    const auto add = [&](const std::vector<Segment> &segments, const Array &v, const Array &lower, const Array &upper) {
        each(segments, [&]<bool LOWER, bool UPPER>(int i, int l, int u) {
            const T q = get(v, i);
            if constexpr (LOWER) {
                const T d = q - get(lower, l);
                logs.add(max(d, T(kTiny)));
                if constexpr (!UPPER) single = single + d;
            }
            if constexpr (UPPER) {
                const T d = get(upper, u) - q;
                logs.add(max(d, T(kTiny)));
                if constexpr (!LOWER) single = single + d;
            }
        });
    };
    add(x_segments_, x, bxl, bxu);
    add(s_segments_, s, bsl, bsu);
    alignas(64) double a[W], b[W];
    logs.get().store(a);
    single.store(b);
    for (int w = 0; w < W; ++w)
        if (lanes_[w].phase == Phase::Multipliers) {
            terms_[w].logs = a[w];
            terms_[w].single = b[w];
        }
}

/// Is the lane done? If not, the barrier parameter and the perturbation for its next step.
template <int W> void LaneSolver<W>::check(const Errors &e) {
    alignas(64) double dual[W], primal[W], y_sum[W], z_sum[W], cmax[W], cmin[W];
    e.dual.store(dual);
    e.primal.store(primal);
    e.y_sum.store(y_sum);
    e.z_sum.store(z_sum);
    e.compl_max.store(cmax);
    e.compl_min.store(cmin);
    for (int w = 0; w < W; ++w) {
        Lane &l = lanes_[w];
        if (l.phase != Phase::Iterate) continue;
        const double bounds = m_.num_bounds() + (l.restoration ? 2.0 * nr : 0.0);
        const double dual_scale = std::max(100.0, (y_sum[w] + z_sum[w]) / std::max(nr + bounds, 1.0)) / 100.0;
        const double compl_scale = std::max(100.0, z_sum[w] / std::max(bounds, 1.0)) / 100.0;
        const double unscale = l.restoration ? 1.0 : 1.0 / at(f_scale, 0, w);
        const double error = std::max({dual[w] / dual_scale, primal[w], cmax[w] / compl_scale});
        if (!std::isfinite(error)) {
            finish(w, Status::InvalidNumber);
            continue;
        }
        if (l.result.iterations == l.try_begin) l.try_error = error;
        const bool solved = error <= l.tolerance && dual[w] * unscale <= 1.0 && cmax[w] * unscale <= 1e-4 &&
                            violation_at_most(w, 1e-4, primal[w]);
        if (solved && !l.restoration) {
            finish(w, Status::Solved);
            continue;
        }
        l.acceptable = error <= kAcceptable && cmax[w] * unscale <= 1e-2 && violation_at_most(w, 1e-2, primal[w])
                           ? l.acceptable + 1
                           : 0;
        if (l.acceptable > 0 && !l.restoration) keep_point(w, true);
        if (l.restoration && (solved || l.acceptable >= kAcceptableCount)) {
            // Optimal for the restoration problem, but the regular filter does not take the point.
            if (terms_[w].raw_violation > 1e2 * l.tolerance) {
                finish(w, Status::Infeasible);
                continue;
            }
            if (l.tolerance <= 0.1 * options_.tolerance) {
                finish(w, Status::RestorationFailed);
                continue;
            }
            l.tolerance *= 1e-2;
        } else if (l.acceptable >= kAcceptableCount) {
            finish(w, Status::Acceptable);
            continue;
        }
        if (l.result.iterations >= options_.max_iterations) { // first: a warm start begun again loses its point
            finish(w, Status::MaxIterations);
            continue;
        }
        const int used = l.result.iterations - l.try_begin;
        if (l.warm && l.warm_try < static_cast<int>(std::size(kWarmIterations)) &&
            used >= kWarmIterations[l.warm_try] &&
            (error > kWarmNear * l.try_error || used >= kWarmIterations[l.warm_try] + kWarmExtra)) {
            start_again(w);
            continue;
        }

        const auto barrier_error = [&](double mu) {
            return std::max({dual[w] / dual_scale, primal[w], std::max(cmax[w] - mu, mu - cmin[w]) / compl_scale});
        };
        bool changed = false, stuck = false;
        while (!l.first_restoration && (barrier_error(l.mu) <= 10.0 * l.mu || l.tiny_twice)) {
            const double next = std::max(std::min(0.2 * l.mu, std::pow(l.mu, 1.5)), std::min(l.tolerance, 1e-4) / 11.0);
            if (next == l.mu) {
                stuck = l.tiny_twice;
                break;
            }
            l.mu = next;
            l.tau = std::max(0.99, 1.0 - next);
            l.tiny_twice = false;
            changed = true;
        }
        l.first_restoration = false;
        if (stuck) {
            finish(w, !l.restoration                                ? Status::TinyStep
                      : terms_[w].raw_violation > 1e2 * l.tolerance ? Status::Infeasible
                                                                    : Status::RestorationFailed);
            continue;
        }
        if (changed) {
            l.filter.clear();
            l.filter_rejections = 0;
            l.last_by_filter = l.watchdog.on = l.soft = false;
            l.watchdog.short_steps = l.soft_steps = 0;
            mu_[w] = l.mu;
        }
        if (l.dw > 0) l.dw_last = l.dw;
        l.dw = 0.0;
        l.relaxed = l.relaxed_steps >= 3; // from then on, the rows count as dependent
    }
}

/// Right-hand sides and diagonal terms. The exact system carries the perturbation dw, the factorized one dw + kShift.
template <int W> void LaneSolver<W>::build_system() {
    for (int w = 0; w < W; ++w) dw_[w] = lanes_[w].phase == Phase::Multipliers ? 0.0 : lanes_[w].dw;
    const T mu = T::load(mu_), damping = T(kDamping) * mu, dw = T::load(dw_);
    each(x_segments_, [&]<bool LOWER, bool UPPER>(int i, int l, int u) {
        const T xi = get(x, i), gradient = get(grad, i) + get(phi_x, i);
        T b = gradient, sigma = dw;
        if constexpr (LOWER) {
            const T inv = T(1.0) / (xi - get(bxl, l));
            b = b - mu * inv;
            sigma = fma(get(zxl, l), inv, sigma);
            if constexpr (!UPPER) b = b + damping;
        }
        if constexpr (UPPER) {
            const T inv = T(1.0) / (get(bxu, u) - xi);
            b = b + mu * inv;
            sigma = fma(get(zxu, u), inv, sigma);
            if constexpr (!LOWER) b = b - damping;
        }
        put(phi_x, i, b - gradient + get(grad, i)); // now of the barrier function
        put(rhs_x, i, -b);
        put(reduced, i, -b);
        put(sigma_x, i, sigma);
    });
    if (any_elastic_) {
        const M rm = M::from(in_restoration_);
        const T rho = kRho, zero = 0.0, one = 1.0, shift = kShift;
        alignas(64) double eta[W], relax[W];
        for (int w = 0; w < W; ++w) {
            eta[w] = in_restoration_[w] ? std::sqrt(lanes_[w].mu) : 0.0;
            relax[w] = lanes_[w].relaxed ? kShift : 0.0;
        }
        const T prox = T::load(eta), soft = T::load(relax);
        for (int k = 0; k < nr; ++k) {
            const T yk = get(y, k), a = one / get(n, k), b = one / get(p, k);
            const T c = select(rm, one / fma(get(zn, k), a, dw), zero),
                    d = select(rm, one / fma(get(zp, k), b, dw), zero);
            put(rhs_n, k, mu * a - rho - yk - damping);
            put(rhs_p, k, mu * b - rho + yk - damping);
            put(inv_n, k, c);
            put(inv_p, k, d);
            put(elastic, k, k < nc ? c + d + soft : c + d);
            put(row_diag, k, shift + c + d);
        }
        for (int k = 0; k < nx; ++k) put(sigma_x, k, fma(prox, get(ref_weight, k), get(sigma_x, k)));
    }
    for (int w = 0; w < W; ++w) {
        first_multipliers_[w] = lanes_[w].phase == Phase::Multipliers;
        if (first_multipliers_[w]) multiplier_system(w);
    }
    const M none = M::from(first_multipliers_);
    if (any_elastic_)
        for (int k = 0; k < nc; ++k) put(reduced, nx + k, row_rhs<true, Rows::Violation, false>(k, none));
    else
        for (int k = 0; k < nc; ++k) put(reduced, nx + k, row_rhs<false, Rows::Violation, false>(k, none));
}

/// The inequality rows' part of build_system(). add(row, weight, q): see add_products().
template <int W> template <bool ELASTIC, class Add> SMF_BATCH_INLINE void LaneSolver<W>::build_rows(Add &&add) {
    const T one = 1.0, zero = 0.0, shift = kShift, mu = T::load(mu_), dw = T::load(dw_), damping = T(kDamping) * mu;
    const M none = M::from(first_multipliers_);
    each(s_segments_, [&]<bool LOWER, bool UPPER>(int i, int l, int u) {
        const T yi = get(y, nc + i), si = get(s, i);
        T b = -yi, sigma = dw, z = zero; // z: multipliers of the bounds
        if constexpr (LOWER) {
            const T inv = one / (si - get(bsl, l));
            b = b - mu * inv;
            z = z + get(zsl, l);
            sigma = fma(get(zsl, l), inv, sigma);
            if constexpr (!UPPER) b = b + damping;
        }
        if constexpr (UPPER) {
            const T inv = one / (get(bsu, u) - si);
            b = b + mu * inv;
            z = z - get(zsu, u);
            sigma = fma(get(zsu, u), inv, sigma);
            if constexpr (!LOWER) b = b - damping;
        }
        sigma = select(none, one, sigma);
        const T d = ELASTIC ? get(row_diag, nc + i) : shift, rhs = select(none, z, -b),
                inverse = one / fma(d, sigma + shift, one), weight = (sigma + shift) * inverse;
        put(rhs_s, i, rhs);
        put(sigma_s, i, sigma);
        put(row_inverse, i, inverse);
        add(i, weight, fma(inverse, rhs, weight * row_rhs<ELASTIC, Rows::Violation, true>(nc + i, none)));
    });
}

/// System of the least-squares multipliers for lane w: identity instead of the Hessian and the bound terms. Its rows
/// are those of build_rows().
template <int W> void LaneSolver<W>::multiplier_system(int w) {
    for (int e = 0; e < nh; ++e) at(hess, e, w) = 0.0;
    for (int k = 0; k < nx; ++k) {
        at(sigma_x, k, w) = 1.0;
        at(rhs_x, k, w) = -at(grad, k, w);
    }
    const auto add = [&](const Array &to, const Array &z, const std::vector<int> &index, double sign) {
        for (int k = 0; k < count(index); ++k) at(to, index[static_cast<std::size_t>(k)], w) += sign * at(z, k, w);
    };
    add(rhs_x, zxl, m_.x_lower, 1.0);
    add(rhs_x, zxu, m_.x_upper, -1.0);
    for (int k = 0; k < nx; ++k) at(reduced, k, w) = at(rhs_x, k, w);
}

/// IPOPT's rule for the perturbation of the Hessian after a factorization with the wrong inertia.
template <int W> void LaneSolver<W>::regularize(int w) {
    Lane &l = lanes_[w];
    if (l.phase == Phase::Multipliers) { // none from this system: start with zeros
        for (int k = 0; k < nr; ++k) at(y, k, w) = 0.0;
        l.phase = Phase::Iterate;
        return;
    }
    if (l.dw == 0.0)
        l.dw = l.dw_last == 0.0 ? 1e-4 : std::max(1e-20, l.dw_last / 3.0);
    else
        l.dw *= l.dw_last == 0.0 || 1e5 * l.dw_last < l.dw ? 100.0 : 8.0;
    l.phase = Phase::Refactor;
    if (l.dw <= 1e20) return;
    double sum = 0.0;
    for (int e = 0; e < nh; ++e) sum += 0.0 * at(hess, e, w);
    finish(w, std::isfinite(sum) ? Status::StepFailed : Status::InvalidNumber);
}

SMF_BATCH_ISA_END
} // namespace smf::batch
SMF_BATCH_TARGET_END
