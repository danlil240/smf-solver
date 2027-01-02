#include "smf/ordering_core.hpp"
#include "smf/ordering.hpp"
#include "smf/ordering_parallel_nd.hpp"
#include "smf/supernode.hpp"

#include <algorithm>
#include <utility>

namespace smf {

bool order_core(const CscLower& A, const std::vector<Int>& perm, double max_cost, int num_threads,
                CoreOrdering& out)
{
    out = CoreOrdering{};
    const Int n = A.n;
    const auto sn = static_cast<std::size_t>(std::max<Int>(n, 0));
    if (n <= 2 || perm.size() != sn) return false;

    std::vector<Int> xadj(sn + 1), adj(lower_csc_adjacency_size(n, A.col_ptr.data(), A.row_idx.data()));
    lower_csc_adjacency(n, A.col_ptr.data(), A.row_idx.data(), xadj.data(), adj.data());
    std::vector<Int> iperm(sn), tree(7 * sn), work(symbolic_tree_counts_work_size(n, adj.size()));
    const SymbolicTree t{tree.data(),          tree.data() + sn,     tree.data() + 2 * sn, tree.data() + 3 * sn,
                         tree.data() + 4 * sn, tree.data() + 5 * sn, tree.data() + 6 * sn};
    const auto flops_of = [&](const std::vector<Int>& p) {
        for (std::size_t i = 0; i < sn; ++i) iperm[static_cast<std::size_t>(p[i])] = static_cast<Int>(i);
        symbolic_tree_counts(n, xadj.data(), adj.data(), p.data(), iperm.data(), t, work.data());
        double f = 0.0;
        for (std::size_t j = 0; j < sn; ++j) f += static_cast<double>(t.colcount[j]) * t.colcount[j];
        return f;
    };
    out.flops_before = flops_of(perm);

    // Below, a column is its position in perm. local: its number in the core,
    // -1 for an early one. The core is closed upwards.
    double factor_entries = 0.0;
    for (std::size_t j = 0; j < sn; ++j) factor_entries += static_cast<double>(t.colcount[j]);
    const Int* const parent = t.parent;
    const Int* const count = t.colcount;
    std::vector<Int> local(sn, -1), core;
    for (Int j = 0; j < n; ++j) {
        if (count[j] > kCoreMaxCount) local[j] = 0;
        if (local[j] == 0 && parent[j] >= 0) local[parent[j]] = 0;
    }
    double edges = 0.0;  // at most: the cliques may share some
    for (Int j = 0; j < n; ++j) {
        if (local[j] == 0) {
            local[j] = static_cast<Int>(core.size());
            core.push_back(j);
            const Int v = perm[static_cast<std::size_t>(j)];
            edges += static_cast<double>(xadj[v + 1] - xadj[v]);
        } else if (parent[j] >= 0 && local[parent[j]] >= 0) {
            edges += static_cast<double>(count[j] - 1) * (count[j] - 2);
        }
    }
    const auto m = static_cast<Int>(core.size());
    out.cost = (kCoreNsPerRow * n + kCoreNsPerVertex * m + kCoreNsPerEdge * edges) /
               (kStepNsPerFlop * out.flops_before + kStepNsPerEntry * factor_entries + kStepNsPerRow * n);
    if (m <= 2 || out.cost > max_cost) return false;

    // The rows below the diagonal of every early column, its children's
    // merged. An early subtree connects the rows of its root: a clique of the
    // core.
    std::vector<Int> mark(sn, -1), child(sn, -1), sibling(sn, -1), start(sn, 0), rows;
    std::vector<std::pair<Int, Int>> cliques;
    for (Int j = 0; j < n; ++j) {
        if (local[j] >= 0) continue;
        start[j] = static_cast<Int>(rows.size());
        const auto add = [&](Int i) {
            if (i > j && mark[i] != j) {
                mark[i] = j;
                rows.push_back(i);
            }
        };
        const Int v = perm[static_cast<std::size_t>(j)];
        for (Int p = xadj[v]; p < xadj[v + 1]; ++p) add(iperm[adj[p]]);
        for (Int c = child[j]; c >= 0; c = sibling[c])
            for (Int k = start[c], end = start[c] + count[c] - 1; k < end; ++k) add(rows[static_cast<std::size_t>(k)]);
        const Int up = parent[j];
        if (up < 0) continue;
        if (local[up] >= 0) {
            cliques.emplace_back(start[j], static_cast<Int>(rows.size()));
        } else {
            sibling[j] = child[up];
            child[up] = j;
        }
    }

    // The cliques of each core vertex, then its neighbours.
    const auto sm = static_cast<std::size_t>(m);
    std::vector<Int> cptr(sm + 1, 0);
    for (const auto& [b, e] : cliques)
        for (Int k = b; k < e; ++k) ++cptr[static_cast<std::size_t>(local[rows[k]]) + 1];
    for (std::size_t i = 0; i < sm; ++i) cptr[i + 1] += cptr[i];
    std::vector<Int> cidx(static_cast<std::size_t>(cptr[sm])), fill(cptr.begin(), cptr.end() - 1);
    for (std::size_t q = 0; q < cliques.size(); ++q)
        for (Int k = cliques[q].first; k < cliques[q].second; ++k)
            cidx[static_cast<std::size_t>(fill[local[rows[k]]]++)] = static_cast<Int>(q);
    std::vector<Int> cxadj(sm + 1, 0), cadj;
    std::fill(mark.begin(), mark.end(), -1);
    for (Int i = 0; i < m; ++i) {
        mark[i] = i;
        const auto add = [&](Int k) {
            if (k >= 0 && mark[k] != i) {
                mark[k] = i;
                cadj.push_back(k);
            }
        };
        const Int v = perm[static_cast<std::size_t>(core[i])];
        for (Int p = xadj[v]; p < xadj[v + 1]; ++p) add(local[iperm[adj[p]]]);
        for (Int q = cptr[i]; q < cptr[i + 1]; ++q)
            for (Int k = cliques[cidx[q]].first; k < cliques[cidx[q]].second; ++k) add(local[rows[k]]);
        std::sort(cadj.begin() + cxadj[i], cadj.end());
        cxadj[static_cast<std::size_t>(i) + 1] = static_cast<Int>(cadj.size());
    }

    std::vector<Int> cperm(sm);
    if (!parallel_nd_order(m, cxadj.data(), cadj.data(), nullptr, std::max(1, num_threads), cperm.data()))
        return false;
    std::vector<Int> order;
    order.reserve(sn);
    for (Int j = 0; j < n; ++j)
        if (local[j] < 0) order.push_back(perm[static_cast<std::size_t>(j)]);
    for (const Int k : cperm) order.push_back(perm[static_cast<std::size_t>(core[k])]);
    out.flops = flops_of(order);
    out.perm = std::move(order);
    return true;
}

} // namespace smf
