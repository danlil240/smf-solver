#include "batch/condensed_kkt.hpp"

#include "smf/csc_matrix.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace smf::batch {

namespace {
inline std::size_t z(int v) { return static_cast<std::size_t>(v); }
} // namespace

CondensedKkt::Built CondensedKkt::build(const Model &m) {
    Built b;
    const int nx = m.num_free, n = nx + m.num_eq;
    std::vector<std::vector<int>> cols(z(n)); // rows of every column, lower triangle
    for (int k = 0; k < n; ++k) cols[z(k)].push_back(k);
    for (int e = 0; e < m.num_hess; ++e) cols[z(m.hess_col[z(e)])].push_back(m.hess_row[z(e)]);
    for (int e = 0; e < m.num_jac_eq; ++e) cols[z(m.jac_col[z(e)])].push_back(nx + m.jac_row[z(e)]);
    for (int i = 0; i < m.num_ineq; ++i)
        for (int p = m.ineq_ptr[z(i)]; p < m.ineq_ptr[z(i) + 1]; ++p)
            for (int q = p; q < m.ineq_ptr[z(i) + 1]; ++q) cols[z(m.jac_col[z(p)])].push_back(m.jac_col[z(q)]);
    CscLower P;
    P.n = n;
    P.col_ptr.push_back(0);
    for (std::vector<int> &c : cols) {
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        P.row_idx.insert(P.row_idx.end(), c.begin(), c.end());
        P.col_ptr.push_back(static_cast<Int>(P.row_idx.size()));
        std::vector<int>().swap(c);
    }
    P.values.assign(P.row_idx.size(), 0.0);
    b.entries = P.row_idx.size();

    const auto place = [&](int row, int col) {
        const auto first = P.row_idx.begin() + P.col_ptr[z(col)], last = P.row_idx.begin() + P.col_ptr[z(col) + 1];
        return static_cast<int>(std::lower_bound(first, last, row) - P.row_idx.begin());
    };
    for (int e = 0; e < m.num_hess; ++e) b.hess.push_back(place(m.hess_row[z(e)], m.hess_col[z(e)]));
    for (int e = 0; e < m.num_jac_eq; ++e) b.jac.push_back(place(nx + m.jac_row[z(e)], m.jac_col[z(e)]));
    for (int k = 0; k < nx; ++k) b.diag_x.push_back(place(k, k));
    for (int k = nx; k < n; ++k) b.diag_c.push_back(place(k, k));
    for (int i = 0; i < m.num_ineq; ++i)
        for (int p = m.ineq_ptr[z(i)]; p < m.ineq_ptr[z(i) + 1]; ++p)
            for (int q = p; q < m.ineq_ptr[z(i) + 1]; ++q) b.product.push_back(place(m.jac_col[z(q)], m.jac_col[z(p)]));

    const ErrorCode rc = b.analysis.analyse(P);
    if (rc == ErrorCode::OrderingFailed) throw std::runtime_error("smf::batch: no ordering; smf was built without AMD");
    if (rc != ErrorCode::Success) throw std::runtime_error("smf::batch: the analysis of the KKT system failed");
    return b;
}

CondensedKkt::CondensedKkt(Built &&b) : symbolic_(b.analysis.symbolic()) {
    // The entries that products are added to get a place of their own.
    std::vector<int> sum(b.entries, -1);
    for (const int p : b.product)
        if (sum[z(p)] < 0) sum[z(p)] = static_cast<int>(num_sums_++);
    for (const int p : b.product) tables_.product.push_back(sum[z(p)]);
    std::vector<char> in_hess(num_sums_, 0);
    const auto sources = [&](const std::vector<int> &places, std::vector<Place> &to_sums) {
        std::vector<int> of(b.entries, -1); // the others: source of each entry of the pattern
        for (std::size_t k = 0; k < places.size(); ++k) {
            const int s = sum[z(places[k])];
            if (s < 0)
                of[z(places[k])] = static_cast<int>(k);
            else
                to_sums.push_back({static_cast<int>(k), s});
        }
        return of;
    };
    std::vector<Place> none;
    const std::vector<int> hess = sources(b.hess, tables_.sum_hess), jac = sources(b.jac, none),
                           diag_x = sources(b.diag_x, tables_.sum_diag), diag_c = sources(b.diag_c, none);
    for (const Place &p : tables_.sum_hess) in_hess[z(p.to)] = 1;
    for (std::size_t p = 0; p < num_sums_; ++p)
        if (!in_hess[p]) tables_.sum_zero.push_back(static_cast<int>(p));

    const auto begin = [&] {
        const auto size = [](const std::vector<Place> &v) { return static_cast<int>(v.size()); };
        tables_.sources.push_back(
            {size(tables_.hess), size(tables_.jac), size(tables_.diag_x), size(tables_.diag_c), size(tables_.sum)});
    };
    for (const LaneSymbolic::Node &s : symbolic_.nodes) {
        begin();
        for (int e = s.entry; e < s.entry_end; ++e) {
            const std::size_t p = z(symbolic_.entry_from[z(e)]);
            const int to = symbolic_.entry_to[z(e)];
            if (sum[p] >= 0) tables_.sum.push_back({sum[p], to});
            if (hess[p] >= 0) tables_.hess.push_back({hess[p], to});
            if (jac[p] >= 0) tables_.jac.push_back({jac[p], to});
            if (diag_x[p] >= 0) tables_.diag_x.push_back({diag_x[p], to});
            if (diag_c[p] >= 0) tables_.diag_c.push_back({diag_c[p], to});
        }
    }
    begin();
}

CondensedKkt::CondensedKkt(const Model &m) : CondensedKkt(build(m)) {}

} // namespace smf::batch
