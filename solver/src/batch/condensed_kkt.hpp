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
    const LaneSymbolic &symbolic() const { return symbolic_; }

    /// Entries of the matrix that inequality rows add to.
    std::size_t sums() const { return num_sums_; }

    /// Those entries, complete: H, the diagonal sx + shift of the variables, and the products. each_row(add) calls
    /// add(i, w, q) for every inequality row i in turn, with its weight w and the value q of which Jd' q is added to
    /// the right-hand side `rhs`.
    template <int W, class EachRow>
    void add_products(const Model &m, const double *H, const double *J, const double *sx, double shift,
                      EachRow &&each_row, double *sums, double *rhs) const;
    /// All entries of a supernode, for LaneLdlt::factor_with(). delta(k): diagonal of equality row k.
    template <int W, class Delta>
    void put_entries(int node, const double *H, const double *J, const double *sx, double shift, Delta &&delta,
                     const double *sums, double *panel) const;

private:
    struct Place {
        int from, to;
    };
    struct Built {
        std::vector<int> hess, jac, diag_x, diag_c, product; ///< places in the pattern
        std::size_t entries = 0;
        ScalarLdlt analysis;
    };
    static Built build(const Model &m);
    explicit CondensedKkt(Built &&b);

    LaneSymbolic symbolic_;
    std::size_t num_sums_ = 0;
    std::vector<int> product_;  ///< row by row, the sum that the product of entries a <= b goes to
    std::vector<int> sum_zero_; ///< sums without an entry of H
    std::vector<Place> sum_hess_, sum_diag_;
    /// Where the sources of each supernode's entries begin: H, equality rows of J, diagonals, sums.
    struct Sources {
        int hess, jac, diag_x, diag_c, sum;
    };
    std::vector<Sources> sources_; ///< one more than there are supernodes
    std::vector<Place> hess_, jac_, diag_x_, diag_c_, sum_;
};

template <int W, class EachRow>
void CondensedKkt::add_products(const Model &m, const double *H, const double *J, const double *sx, double shift,
                                EachRow &&each_row, double *sums, double *rhs) const {
    using T = Vec<W>;
    const auto get = [](const double *a, int k) { return T::load(a + static_cast<std::size_t>(k) * W); };
    const auto put = [](double *a, int k, T v) { v.store(a + static_cast<std::size_t>(k) * W); };
    for (const int p : sum_zero_) put(sums, p, 0.0);
    for (const Place &p : sum_hess_) put(sums, p.to, get(H, p.from));
    for (const Place &p : sum_diag_) put(sums, p.to, get(sums, p.to) + (get(sx, p.from) + T(shift)));
    const int *to = product_.data();
    const int *const col = m.jac_col.data(), *const ptr = m.ineq_ptr.data();
    each_row([&](int i, T weight, T q) SMF_BATCH_INLINE_LAMBDA {
        const int *p = to;
        for (int a = ptr[i], end = ptr[i + 1]; a < end; ++a) {
            const T ja = get(J, a), t = weight * ja;
            put(rhs, col[a], fma(ja, q, get(rhs, col[a])));
            for (int b = a; b < end; ++b, ++p) put(sums, *p, fma(t, get(J, b), get(sums, *p)));
        }
        to = p;
    });
}

template <int W, class Delta>
void CondensedKkt::put_entries(int node, const double *H, const double *J, const double *sx, double shift,
                               Delta &&delta, const double *sums, double *panel) const {
    using T = Vec<W>;
    const auto get = [](const double *a, int k) { return T::load(a + static_cast<std::size_t>(k) * W); };
    const auto put = [](double *a, int k, T v) { v.store(a + static_cast<std::size_t>(k) * W); };
    const Sources &s = sources_[static_cast<std::size_t>(node)], &e = sources_[static_cast<std::size_t>(node) + 1];
    for (const Place *p = hess_.data() + s.hess, *end = hess_.data() + e.hess; p < end; ++p)
        put(panel, p->to, get(H, p->from));
    for (const Place *p = jac_.data() + s.jac, *end = jac_.data() + e.jac; p < end; ++p)
        put(panel, p->to, get(J, p->from));
    for (const Place *p = diag_x_.data() + s.diag_x, *end = diag_x_.data() + e.diag_x; p < end; ++p)
        put(panel, p->to, get(panel, p->to) + (get(sx, p->from) + T(shift)));
    for (const Place *p = diag_c_.data() + s.diag_c, *end = diag_c_.data() + e.diag_c; p < end; ++p)
        put(panel, p->to, -delta(p->from));
    for (const Place *p = sum_.data() + s.sum, *end = sum_.data() + e.sum; p < end; ++p)
        put(panel, p->to, get(sums, p->from));
}

} // namespace smf::batch
