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
    std::vector<char> written(b.entries, 0);
    const auto add = [&](std::vector<int> &to, int row, int col) {
        to.push_back(place(row, col));
        written[z(to.back())] = 1;
    };
    for (int e = 0; e < m.num_hess; ++e) add(b.hess, m.hess_row[z(e)], m.hess_col[z(e)]);
    for (int e = 0; e < m.num_jac_eq; ++e) add(b.jac, nx + m.jac_row[z(e)], m.jac_col[z(e)]);
    for (int k = 0; k < m.num_eq; ++k) add(b.diag_c, nx + k, nx + k);
    for (int k = 0; k < nx; ++k) b.diag_x.push_back(place(k, k)); // added to what is there
    for (int i = 0; i < m.num_ineq; ++i)
        for (int p = m.ineq_ptr[z(i)]; p < m.ineq_ptr[z(i) + 1]; ++p)
            for (int q = p; q < m.ineq_ptr[z(i) + 1]; ++q) b.product.push_back(place(m.jac_col[z(q)], m.jac_col[z(p)]));
    for (std::size_t p = 0; p < written.size(); ++p)
        if (!written[p]) b.only_products.push_back(static_cast<int>(p));

    const ErrorCode rc = b.analysis.analyse(P);
    if (rc == ErrorCode::OrderingFailed) throw std::runtime_error("smf::batch: no ordering; smf was built without AMD");
    if (rc != ErrorCode::Success) throw std::runtime_error("smf::batch: the analysis of the KKT system failed");
    return b;
}

CondensedKkt::CondensedKkt(Built &&b)
    : hess_(std::move(b.hess)), jac_(std::move(b.jac)), diag_x_(std::move(b.diag_x)), diag_c_(std::move(b.diag_c)),
      product_(std::move(b.product)), only_products_(std::move(b.only_products)), entries_(b.entries),
      symbolic_(b.analysis.symbolic()) {}

CondensedKkt::CondensedKkt(const Model &m) : CondensedKkt(build(m)) {}

} // namespace smf::batch
