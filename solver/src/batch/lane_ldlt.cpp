#include "batch/lane_ldlt.hpp"

#include <algorithm>
#include <utility>

namespace smf::batch {

namespace {

inline std::size_t z(int v) { return static_cast<std::size_t>(v); }

// Columns that are eliminated together.
struct Group {
    std::vector<int> cols, children;
    int below = 0, parent = -1;
    double entries = 0; // of L, with the diagonal
    bool merged = false;
};

// Share of explicit zeros that merging a child into its parent may bring in, for a supernode of `pivots` columns. Small
// fronts cost more to handle than to compute, so they take more.
double zero_share(double pivots) { return pivots <= 4 ? 0.5 : pivots <= 16 ? 0.25 : 0.1; }

void merge_children(std::vector<Group> &groups, std::size_t p) {
    while (true) {
        int best = -1;
        double best_share = 1.0;
        for (const int c : groups[p].children) {
            const Group &q = groups[z(c)];
            const double k = static_cast<double>(q.cols.size() + groups[p].cols.size());
            const double share = 1.0 - (q.entries + groups[p].entries) / (k * (k + 1) / 2 + k * groups[p].below);
            if (share <= zero_share(k) && share < best_share) {
                best_share = share;
                best = c;
            }
        }
        if (best < 0) return;
        Group &q = groups[z(best)], &g = groups[p];
        q.merged = true;
        g.cols.insert(g.cols.end(), q.cols.begin(), q.cols.end());
        g.entries += q.entries;
        g.children.erase(std::find(g.children.begin(), g.children.end(), best));
        for (const int c : q.children) {
            g.children.push_back(c);
            groups[z(c)].parent = static_cast<int>(p);
        }
    }
}

// Children before parents.
std::vector<int> postorder(const std::vector<Group> &groups) {
    std::vector<int> order, stack;
    std::vector<char> open(groups.size(), 0);
    for (std::size_t i = groups.size(); i-- > 0;)
        if (!groups[i].merged && groups[i].parent < 0) stack.push_back(static_cast<int>(i));
    while (!stack.empty()) {
        const int i = stack.back();
        if (open[z(i)]) {
            order.push_back(i);
            stack.pop_back();
            continue;
        }
        open[z(i)] = 1;
        for (const int c : groups[z(i)].children) stack.push_back(c);
    }
    return order;
}

} // namespace

LaneSymbolic::LaneSymbolic(const ScalarLdlt::Symbolic &A) : n(A.n) {
    // Elimination tree and column counts, from the columns of L.
    std::vector<int> parent(z(n), -1), count(z(n));
    for (int j = 0; j < n; ++j) {
        count[z(j)] = A.lp[z(j) + 1] - A.lp[z(j)];
        if (count[z(j)]) parent[z(j)] = A.li[z(A.lp[z(j)])];
    }
    // Fundamental supernodes, then merging from the leaves up.
    std::vector<Group> groups;
    std::vector<int> group_of(z(n));
    for (int j = 0; j < n; ++j) {
        if (j == 0 || parent[z(j - 1)] != j || count[z(j - 1)] != count[z(j)] + 1) groups.emplace_back();
        group_of[z(j)] = static_cast<int>(groups.size()) - 1;
        groups.back().cols.push_back(j);
        groups.back().entries += count[z(j)] + 1;
    }
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const int last = groups[i].cols.back();
        groups[i].below = count[z(last)];
        if (parent[z(last)] < 0) continue;
        groups[i].parent = group_of[z(parent[z(last)])];
        groups[z(groups[i].parent)].children.push_back(static_cast<int>(i));
    }
    for (std::size_t p = 0; p < groups.size(); ++p) merge_children(groups, p);

    // New numbers: the supernodes' columns one after the other.
    const std::vector<int> order = postorder(groups);
    std::vector<int> new_col(z(n)), node_of(z(n)), node_id(groups.size(), -1);
    for (std::size_t t = 0; t < order.size(); ++t) {
        Group &g = groups[z(order[t])];
        std::sort(g.cols.begin(), g.cols.end());
        Node s;
        s.first = static_cast<int>(perm.size());
        s.pivots = static_cast<int>(g.cols.size());
        s.below = g.below;
        node_id[z(order[t])] = static_cast<int>(t);
        for (const int c : g.cols) {
            new_col[z(c)] = static_cast<int>(perm.size());
            node_of[perm.size()] = static_cast<int>(t);
            perm.push_back(A.perm[z(c)]);
        }
        nodes.push_back(s);
    }
    // Rows, panels and children. Merging makes the last column's rows those of the whole supernode.
    std::vector<int> up(nodes.size(), -1);
    for (std::size_t t = 0; t < nodes.size(); ++t) {
        Node &s = nodes[t];
        const Group &g = groups[z(order[t])];
        const int last = g.cols.back();
        s.rows = static_cast<int>(rows.size());
        for (int p = A.lp[z(last)]; p < A.lp[z(last) + 1]; ++p) rows.push_back(new_col[z(A.li[z(p)])]);
        std::sort(rows.begin() + s.rows, rows.end());
        if (g.parent >= 0) up[t] = node_id[z(g.parent)];
        s.panel = panel_size;
        const std::size_t size = z(s.pivots + s.below) * z(s.pivots);
        panel_size += size;
        largest_panel = std::max(largest_panel, size);
        s.child = static_cast<int>(children.size());
        for (const int c : g.children) children.push_back(node_id[z(c)]);
        s.child_end = static_cast<int>(children.size());
    }
    const auto place = [&](const Node &s, int row) { // of a row in the front of s
        if (row < s.first + s.pivots) return row - s.first;
        const auto b = rows.begin() + s.rows;
        return s.pivots + static_cast<int>(std::lower_bound(b, b + s.below, row) - b);
    };
    parent_row.assign(rows.size(), 0);
    for (std::size_t t = 0; t < nodes.size(); ++t)
        if (up[t] >= 0)
            for (int i = nodes[t].rows; i < nodes[t].rows + nodes[t].below; ++i)
                parent_row[z(i)] = place(nodes[z(up[t])], rows[z(i)]);

    // Where the matrix entries go.
    std::vector<std::vector<std::pair<int, int>>> entries(nodes.size());
    const auto put = [&](int row, int col, int from) {
        if (from < 0) return;
        int r = new_col[z(row)], c = new_col[z(col)];
        if (r < c) std::swap(r, c);
        const Node &s = nodes[z(node_of[z(c)])];
        entries[z(node_of[z(c)])].emplace_back(from, place(s, r) * s.pivots + c - s.first);
    };
    for (int r = 0; r < n; ++r) {
        put(r, r, A.adiag[z(r)]);
        for (int q = A.ap[z(r)]; q < A.ap[z(r) + 1]; ++q) put(r, A.ac[z(q)], A.asrc[z(q)]);
    }
    // Schur complements share one array: first fit, and free again once the parent is done.
    struct Part {
        std::size_t begin, size;
    };
    std::vector<Part> used; // ascending
    for (std::size_t t = 0; t < nodes.size(); ++t) {
        Node &s = nodes[t];
        s.entry = static_cast<int>(entry_from.size());
        for (const auto &[from, to] : entries[t]) {
            entry_from.push_back(from);
            entry_to.push_back(to);
        }
        s.entry_end = static_cast<int>(entry_from.size());
        const std::size_t need = z(s.below) * z(s.below);
        if (need) {
            std::size_t begin = 0, i = 0;
            for (; i < used.size() && used[i].begin < begin + need; ++i) begin = used[i].begin + used[i].size;
            used.insert(used.begin() + static_cast<std::ptrdiff_t>(i), {begin, need});
            s.schur = begin;
            schur_size = std::max(schur_size, begin + need);
        }
        for (int c = s.child; c < s.child_end; ++c) {
            const Node &q = nodes[z(children[z(c)])];
            if (q.below)
                used.erase(std::find_if(used.begin(), used.end(), [&](const Part &p) { return p.begin == q.schur; }));
        }
    }
}

} // namespace smf::batch
