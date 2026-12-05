#pragma once
#include "batch/aligned_array.hpp"
#include "batch/model.hpp"
#include "smf/batch/vec.hpp"

#include <algorithm>
#include <cstring>

SMF_BATCH_TARGET_BEGIN
namespace smf::batch {
SMF_BATCH_ISA_BEGIN

/// Functions and derivatives of W problems at once, from the blocks. Entry k of lane w is at [k * W + w] everywhere.
/// Not shared between threads: it owns the blocks' scratch arrays.
template <int W> class Evaluator {
public:
    explicit Evaluator(const Model &m) : m_(m) {
        std::size_t vars = 1, params = 1, rows = 1, jac = 1, hess = 1;
        for (const BlockType &t : m.types) {
            vars = std::max(vars, static_cast<std::size_t>(t.num_vars));
            params = std::max(params, static_cast<std::size_t>(t.num_params));
            rows = std::max(rows, static_cast<std::size_t>(t.num_rows));
            jac = std::max(jac, t.jac_row.size());
            hess = std::max(hess, t.hess_row.size());
        }
        vars_.allocate(vars * W);
        params_.allocate(params * W);
        rows_.allocate(rows * W);
        objective_.allocate(W);
        gradient_.allocate(vars * W);
        jac_.allocate(jac * W);
        hess_.allocate(hess * W);
    }

    /// f and g at x (all variables). scale: factors of the rows.
    void values(const double *x, const double *params, const double *scale, double *f, double *g) {
        const double *arg[2] = {vars_.data(), params_.data()};
        double *res[2] = {objective_.data(), rows_.data()};
        T sum = 0.0;
        for (const Model::Use &u : m_.uses) {
            const BlockType &t = m_.types[static_cast<std::size_t>(u.type)];
            gather(u, t, x, params);
            t.with_lanes(W).values(arg, res);
            sum = sum + T::load(objective_.data());
            const int *const row = m_.row_at.data() + u.rows;
            for (int k = 0; k < t.num_rows; ++k) put(g, row[k], get(rows_.data(), k) * get(scale, row[k]));
        }
        sum.store(f);
    }

    /// Gradient of f (all variables), Jacobian of the scaled rows, and Hessian of weight * f + sum mult_i * scaled row
    /// i. The last entry of J and H collects what belongs to fixed variables. adjoint: J' mult, for all variables.
    /// H and adjoint may be null.
    void derivatives(const double *x, const double *params, const double *scale, const double *weight,
                     const double *mult, double *gradient, double *J, double *H, double *adjoint = nullptr) {
        const double *arg[4] = {vars_.data(), params_.data(), weight, rows_.data()};
        double *res[3] = {gradient_.data(), jac_.data(), hess_.data()};
        std::memset(gradient, 0, static_cast<std::size_t>(m_.num_vars) * W * sizeof(double));
        if (adjoint) std::memset(adjoint, 0, static_cast<std::size_t>(m_.num_vars) * W * sizeof(double));
        if (H) std::memset(H, 0, static_cast<std::size_t>(m_.num_hess + 1) * W * sizeof(double));
        for (const Model::Use &u : m_.uses) {
            const BlockType &t = m_.types[static_cast<std::size_t>(u.type)];
            gather(u, t, x, params);
            const int *const row = m_.row_at.data() + u.rows, *const var = m_.var_at.data() + u.vars;
            for (int k = 0; k < t.num_rows; ++k) put(rows_.data(), k, get(mult, row[k]) * get(scale, row[k]));
            t.with_lanes(W).derivatives(arg, res);
            for (int k = 0; k < t.num_vars; ++k)
                put(gradient, var[k], get(gradient, var[k]) + get(gradient_.data(), k));
            const int *const ja = m_.jac_at.data() + u.jac, *const jr = t.jac_row.data();
            for (int e = 0, n = static_cast<int>(t.jac_row.size()); e < n; ++e)
                put(J, ja[e], get(jac_.data(), e) * get(scale, row[jr[e]]));
            if (adjoint) { // entries of one column mostly follow each other
                const int *const jc = t.jac_col.data();
                for (int e = 0, n = static_cast<int>(t.jac_row.size()); e < n;) {
                    const int c = jc[e];
                    T sum = get(adjoint, var[c]);
                    for (; e < n && jc[e] == c; ++e) sum = fma(get(jac_.data(), e), get(rows_.data(), jr[e]), sum);
                    put(adjoint, var[c], sum);
                }
            }
            if (!H) continue;
            const int *const ha = m_.hess_at.data() + u.hess;
            for (int e = 0, n = static_cast<int>(t.hess_row.size()); e < n; ++e)
                put(H, ha[e], get(H, ha[e]) + get(hess_.data(), e));
        }
    }

private:
    using T = Vec<W>;
    static SMF_BATCH_INLINE T get(const double *a, int k) { return T::load(a + static_cast<std::size_t>(k) * W); }
    static SMF_BATCH_INLINE void put(double *a, int k, T v) { v.store(a + static_cast<std::size_t>(k) * W); }
    void gather(const Model::Use &u, const BlockType &t, const double *x, const double *params) {
        const int *const var = m_.var_at.data() + u.vars, *const par = m_.param_at.data() + u.params;
        for (int k = 0; k < t.num_vars; ++k) put(vars_.data(), k, get(x, var[k]));
        for (int k = 0; k < t.num_params; ++k) put(params_.data(), k, get(params, par[k]));
    }

    const Model &m_;
    AlignedArray vars_, params_, rows_, objective_, gradient_, jac_, hess_;
};

SMF_BATCH_ISA_END
} // namespace smf::batch
SMF_BATCH_TARGET_END
