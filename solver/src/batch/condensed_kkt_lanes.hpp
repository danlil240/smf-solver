#pragma once
// The entries of CondensedKkt's matrix for W lanes.
#include "batch/condensed_kkt.hpp"
#include "batch/model.hpp"
#include "smf/batch/vec.hpp"

#include <cstddef>

SMF_BATCH_TARGET_BEGIN
namespace smf::batch {
SMF_BATCH_ISA_BEGIN

/// The entries of the matrix that inequality rows add to, complete: H, the diagonal sx + shift of the variables, and
/// the products. each_row(add) calls add(i, w, q) for every inequality row i in turn, with its weight w and the value q
/// of which Jd' q is added to the right-hand side `rhs`.
template <int W, class EachRow>
void add_products(const CondensedKkt &kkt, const Model &m, const double *H, const double *J, const double *sx,
                  double shift, EachRow &&each_row, double *sums, double *rhs) {
    const CondensedKkt::Tables &tab = kkt.tables();
    using Place = CondensedKkt::Place;
    using T = Vec<W>;
    const auto get = [](const double *a, int k) { return T::load(a + static_cast<std::size_t>(k) * W); };
    const auto put = [](double *a, int k, T v) { v.store(a + static_cast<std::size_t>(k) * W); };
    for (const int p : tab.sum_zero) put(sums, p, 0.0);
    for (const Place &p : tab.sum_hess) put(sums, p.to, get(H, p.from));
    for (const Place &p : tab.sum_diag) put(sums, p.to, get(sums, p.to) + (get(sx, p.from) + T(shift)));
    const int *to = tab.product.data();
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

/// All entries of a supernode, for LaneLdlt::factor_with(). delta(k): diagonal of equality row k.
template <int W, class Delta>
void put_entries(const CondensedKkt &kkt, int node, const double *H, const double *J, const double *sx, double shift,
                 Delta &&delta, const double *sums, double *panel) {
    const CondensedKkt::Tables &tab = kkt.tables();
    using Place = CondensedKkt::Place;
    using T = Vec<W>;
    const auto get = [](const double *a, int k) { return T::load(a + static_cast<std::size_t>(k) * W); };
    const auto put = [](double *a, int k, T v) { v.store(a + static_cast<std::size_t>(k) * W); };
    const auto n = static_cast<std::size_t>(node);
    const CondensedKkt::Sources &s = tab.sources[n], &e = tab.sources[n + 1];
    for (const Place *p = tab.hess.data() + s.hess, *end = tab.hess.data() + e.hess; p < end; ++p)
        put(panel, p->to, get(H, p->from));
    for (const Place *p = tab.jac.data() + s.jac, *end = tab.jac.data() + e.jac; p < end; ++p)
        put(panel, p->to, get(J, p->from));
    for (const Place *p = tab.diag_x.data() + s.diag_x, *end = tab.diag_x.data() + e.diag_x; p < end; ++p)
        put(panel, p->to, get(panel, p->to) + (get(sx, p->from) + T(shift)));
    for (const Place *p = tab.diag_c.data() + s.diag_c, *end = tab.diag_c.data() + e.diag_c; p < end; ++p)
        put(panel, p->to, -delta(p->from));
    for (const Place *p = tab.sum.data() + s.sum, *end = tab.sum.data() + e.sum; p < end; ++p)
        put(panel, p->to, get(sums, p->from));
}

SMF_BATCH_ISA_END
} // namespace smf::batch
SMF_BATCH_TARGET_END
