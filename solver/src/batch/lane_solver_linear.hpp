#pragma once
// LaneSolver: solution of the KKT system by refinement with the condensed, shifted factorization. Included by
// lane_solver.hpp.

SMF_BATCH_TARGET_BEGIN
namespace smf::batch {
SMF_BATCH_ISA_BEGIN

/// Solves for the lanes in `on` with the right-hand side (rhs_x, rhs_s, rows), and rhs_n, rhs_p in restoration, into
/// (px, ps, py, pn, pp); the other lanes get zeros. ready: factorize() has begun the first solution.
/// ratio: residual of the exact system relative to the solution and the right-hand side. Overwrites the trial point.
template <int W>
void LaneSolver<W>::solve(const bool *on, bool ready, Rows rows, const Array &px, const Array &ps, const Array &py,
                          const Array &pn, const Array &pp, double *ratio) {
    if (rows == Rows::Correction) {
        if (any_elastic_)
            solve_with<true, Rows::Correction>(on, ready, px, ps, py, pn, pp, ratio);
        else
            solve_with<false, Rows::Correction>(on, ready, px, ps, py, pn, pp, ratio);
    } else {
        if (any_elastic_)
            solve_with<true, Rows::Violation>(on, ready, px, ps, py, pn, pp, ratio);
        else
            solve_with<false, Rows::Violation>(on, ready, px, ps, py, pn, pp, ratio);
    }
}

template <int W>
template <bool ELASTIC, typename LaneSolver<W>::Rows ROWS>
void LaneSolver<W>::solve_with(const bool *on, bool ready, const Array &px, const Array &ps, const Array &py,
                               const Array &pn, const Array &pp, double *ratio) {
    if (!ready) {
        const int *const ptr = m_.ineq_ptr.data(), *const col = m_.jac_col.data();
        const M none = M::from(first_multipliers_);
        for (int k = 0; k < nx; ++k) put(reduced, k, get(rhs_x, k));
        for (int k = 0; k < nc; ++k) put(reduced, nx + k, row_rhs<ELASTIC, ROWS, false>(k, none));
        for (int i = 0; i < nd; ++i) {
            const T q =
                fma(row_weight(i), row_rhs<ELASTIC, ROWS, true>(nc + i, none), get(row_inverse, i) * get(rhs_s, i));
            for (int e = ptr[i], end = ptr[i + 1]; e < end; ++e)
                put(reduced, col[e], fma(get(jac, e), q, get(reduced, col[e])));
        }
    }
    bool go[W];
    double before[W];
    for (int w = 0; w < W; ++w) {
        go[w] = on[w];
        before[w] = std::numeric_limits<double>::infinity();
    }
    T largest = 0.0;
    for (int pass = 0;; ++pass) {
        if (ready && pass == 0)
            ldlt_.solve_rest(reduced.data(), work.data());
        else
            ldlt_.solve(reduced.data(), work.data());
        if (pass == 0)
            refine<ELASTIC, true, ROWS>(go, px, ps, py, largest, ratio);
        else
            refine<ELASTIC, false, ROWS>(go, px, ps, py, largest, ratio);
        bool any = false;
        for (int w = 0; w < W; ++w) {
            if (!go[w]) continue;
            // At least one refinement, then until the target is reached or the residual stops falling: by half, or
            // by kSlowFall in a warm start after a full step.
            const Lane &l = lanes_[w];
            const double fall = l.warm && l.alpha >= 1.0 ? kSlowFall : 0.5;
            go[w] = pass < kMaxRefinements && std::isfinite(ratio[w]) &&
                    (pass == 0 || (ratio[w] > kRefineTarget && ratio[w] < fall * before[w]));
            before[w] = ratio[w];
            any |= go[w];
        }
        if (!any) break;
    }
    if constexpr (ELASTIC) {
        const M mask = M::from(on);
        for (int k = 0; k < nr; ++k) {
            const T yk = get(py, k);
            put(pn, k, select(mask, get(inv_n, k) * (get(rhs_n, k) - yk), get(pn, k)));
            put(pp, k, select(mask, get(inv_p, k) * (get(rhs_p, k) + yk), get(pp, k)));
        }
    }
}

/// reduced: solution of the condensed system. Adds the step it stands for to (px, ps, py) in the lanes `go`, updates
/// the residual of the exact system (FIRST: starts from the right-hand side), and leaves the condensed right-hand side
/// for that residual in `reduced`. One pass over the inequality rows does all of it for them.
template <int W>
template <bool ELASTIC, bool FIRST, typename LaneSolver<W>::Rows ROWS>
void LaneSolver<W>::refine(const bool *go, const Array &px, const Array &ps, const Array &py, T &largest_,
                           double *ratio) {
    const int *const ptr = m_.ineq_ptr.data(), *const col = m_.jac_col.data(), *const row = m_.jac_row.data();
    const int *const hr = m_.hess_row.data(), *const hc = m_.hess_col.data();
    const M gm = M::from(go), none = M::from(first_multipliers_);
    const T zero = 0.0, shift = kShift;
    T residual = 0.0, solution = 0.0, nan = 0.0, largest = largest_; // nan: zero, or NaN when a residual is not finite
    for (int k = 0; k < nx; ++k) {
        const T q = select(gm, get(reduced, k), zero), r = get(FIRST ? rhs_x : res_x, k);
        T sum = q;
        if constexpr (FIRST)
            largest = max(largest, abs(r));
        else
            sum = sum + get(px, k);
        put(reduced, k, q);
        put(px, k, sum);
        put(res_x, k, fnma(get(sigma_x, k), q, r));
        put(reduced_next, k, zero);
        solution = max(solution, abs(sum));
    }
    for (int e = 0; e < nh; ++e) {
        const T h = get(hess, e);
        put(res_x, hr[e], fnma(h, get(reduced, hc[e]), get(res_x, hr[e])));
        if (hr[e] != hc[e]) put(res_x, hc[e], fnma(h, get(reduced, hr[e]), get(res_x, hc[e])));
    }
    for (int k = 0; k < nc; ++k) {
        const T q = select(gm, get(reduced, nx + k), zero);
        T sum = q, r;
        if constexpr (FIRST)
            r = row_rhs<ELASTIC, ROWS, false>(k, none);
        else
            r = get(res_y, k);
        if constexpr (FIRST)
            largest = max(largest, abs(r));
        else
            sum = sum + get(py, k);
        if constexpr (ELASTIC) r = fma(get(elastic, k), q, r);
        put(reduced, nx + k, q);
        put(py, k, sum);
        put(res_y, k, r);
        solution = max(solution, abs(sum));
    }
    for (int e = 0; e < m_.num_jac_eq; ++e) {
        const T v = get(jac, e);
        put(res_x, col[e], fnma(v, get(reduced, nx + row[e]), get(res_x, col[e])));
        put(res_y, row[e], fnma(v, get(reduced, col[e]), get(res_y, row[e])));
    }
    for (int i = 0; i < nd; ++i) {
        const int begin = ptr[i], end = ptr[i + 1];
        T r;
        if constexpr (FIRST)
            r = row_rhs<ELASTIC, ROWS, true>(nc + i, none);
        else
            r = get(res_y, nc + i);
        const T u = get(FIRST ? rhs_s : res_s, i), sigma = get(sigma_s, i), inverse = get(row_inverse, i),
                weight = (sigma + shift) * inverse;
        if constexpr (FIRST) largest = max(largest, max(abs(r), abs(u)));
        T jx = 0.0;
        for (int e = begin; e < end; ++e) jx = fma(get(jac, e), get(reduced, col[e]), jx);
        const T q = jx - r, dy = select(gm, weight * q - inverse * u, zero);
        T ds, r1;
        if constexpr (ELASTIC) {
            ds = select(gm, fnma(get(row_diag, nc + i), dy, q), zero);
            r1 = fma(get(elastic, nc + i), dy, r - jx + ds);
        } else {
            ds = select(gm, fnma(shift, dy, q), zero);
            r1 = r - jx + ds;
        }
        const T u1 = fnma(sigma, ds, u) + dy, next = fma(weight, r1, inverse * u1);
        T sum_s = ds, sum_y = dy;
        if constexpr (!FIRST) {
            sum_s = sum_s + get(ps, i);
            sum_y = sum_y + get(py, nc + i);
        }
        put(res_y, nc + i, r1);
        put(res_s, i, u1);
        put(ps, i, sum_s);
        put(py, nc + i, sum_y);
        solution = max(solution, max(abs(sum_s), abs(sum_y)));
        residual = max(residual, max(abs(r1), abs(u1)));
        nan = nan + (u1 - u1) + (r1 - r1);
        for (int e = begin; e < end; ++e) {
            const T v = get(jac, e);
            put(res_x, col[e], fnma(v, dy, get(res_x, col[e])));
            put(reduced_next, col[e], fma(v, next, get(reduced_next, col[e])));
        }
    }
    for (int k = 0; k < nx; ++k) {
        const T q = get(res_x, k);
        residual = max(residual, abs(q));
        nan = nan + (q - q);
        put(reduced_next, k, get(reduced_next, k) + q);
    }
    for (int k = 0; k < nc; ++k) {
        const T q = get(res_y, k);
        residual = max(residual, abs(q));
        nan = nan + (q - q);
        put(reduced_next, nx + k, q);
    }
    reduced.swap(reduced_next);
    largest_ = largest;
    const T size = min(solution, T(1e6) * largest) + largest;
    alignas(64) double out[W];
    (nan + residual / max(size, T(kTiny))).store(out);
    std::copy_n(out, W, ratio);
}

SMF_BATCH_ISA_END
} // namespace smf::batch
SMF_BATCH_TARGET_END
