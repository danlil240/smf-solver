#pragma once
#include "batch/lane_ldlt.hpp"
#include "batch/model.hpp"
#include "smf/batch/vec.hpp"

#include <vector>

namespace smf::batch {

/// The KKT system after elimination of the slacks and of the inequality multipliers:
///
///   [ H + Sx + shift + Jd' w Jd    Jc' ]
///   [ Jc                        -delta ]
///
/// Jc and Jd are the equality and inequality rows of the Jacobian. The shifts make the matrix quasi-definite once the
/// inertia is right, so it needs no pivoting; the solver refines every solution against the system without them.
class CondensedKkt {
public:
    /// Throws std::runtime_error when there is no ordering (smf without AMD).
    explicit CondensedKkt(const Model &m);

    int size() const { return symbolic_.n; }
    std::size_t entries() const { return entries_; }
    const LaneSymbolic &symbolic() const { return symbolic_; }

    /// sx: diagonal of the variables without the shift, w: weights of the inequality rows, delta: diagonal of the
    /// equality rows. Writes the matrix to `out` and adds Jd' rq to the right-hand side `rhs`.
    template <int W>
    void assemble(const Model &m, const double *H, const double *J, const double *sx, double shift, const double *w,
                  const double *delta, const double *rq, double *out, double *rhs) const;

private:
    struct Built {
        std::vector<int> hess, jac, diag_x, diag_c, product, only_products;
        std::size_t entries = 0;
        ScalarLdlt analysis;
    };
    static Built build(const Model &m);
    explicit CondensedKkt(Built &&b);

    std::vector<int> hess_, jac_, diag_x_, diag_c_; ///< places of H, of the equality rows' entries and of the diagonals
    std::vector<int> product_;                      ///< row by row, where the product of entries a <= b goes
    std::vector<int> only_products_;                ///< entries that nothing but products is added to
    std::size_t entries_ = 0;
    LaneSymbolic symbolic_;
};

template <int W>
void CondensedKkt::assemble(const Model &m, const double *H, const double *J, const double *sx, double shift,
                            const double *w, const double *delta, const double *rq, double *out, double *rhs) const {
    using T = Vec<W>;
    const auto get = [](const double *a, int k) { return T::load(a + static_cast<std::size_t>(k) * W); };
    const auto put = [](double *a, int k, T v) { v.store(a + static_cast<std::size_t>(k) * W); };
    const int *const hess = hess_.data(), *const jac = jac_.data(), *const dx = diag_x_.data(),
                     *const dc = diag_c_.data();
    for (const int p : only_products_) put(out, p, 0.0);
    for (int e = 0; e < m.num_hess; ++e) put(out, hess[e], get(H, e));
    for (int e = 0; e < m.num_jac_eq; ++e) put(out, jac[e], get(J, e));
    for (int k = 0; k < m.num_free; ++k) put(out, dx[k], get(out, dx[k]) + (get(sx, k) + T(shift)));
    for (int k = 0; k < m.num_eq; ++k) put(out, dc[k], -get(delta, k));
    const int *to = product_.data();
    const int *const col = m.jac_col.data(), *const ptr = m.ineq_ptr.data();
    for (int i = 0; i < m.num_ineq; ++i) {
        const T wi = get(w, i), qi = get(rq, i);
        for (int a = ptr[i], end = ptr[i + 1]; a < end; ++a) {
            const T ja = get(J, a), t = wi * ja;
            put(rhs, col[a], fma(ja, qi, get(rhs, col[a])));
            for (int b = a; b < end; ++b, ++to) put(out, *to, fma(t, get(J, b), get(out, *to)));
        }
    }
}

} // namespace smf::batch
