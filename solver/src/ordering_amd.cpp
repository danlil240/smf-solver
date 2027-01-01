#include "smf/ordering.hpp"
#if defined(SMF_HAS_AMD) && SMF_HAS_AMD
#if defined(SMF_VENDORED_AMD) && SMF_VENDORED_AMD
#include "../third_party/amd/amd.h"
#else
#include <suitesparse/amd.h>
#endif
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace smf {

namespace {
#if defined(SMF_HAS_AMD) && SMF_HAS_AMD
// AMD's dense-row threshold: a row of degree above max(16, alpha sqrt(n)) is
// set aside and ordered last. The library's alpha = 10 leaves quasi-dense
// rows in the graph, where every elimination next to one recomputes its
// approximate degree: cops_polygon_200's 400 rows of degree 600 (3 sqrt(n))
// cost 15 ms of AMD for a factor of 180k entries, 0.5 ms set aside (exact
// flops +2.8%). Across the 108 benchmark matrices alpha = 2 changes the
// ordering of 8 only (polygon, case39, boyd2, TSOPF_FS_b39_*/b162_c4:
// flops -3% to +8.5%, analyse up to 3x faster), the rest bitwise the same.
// Only graphs of at least kAmdDenseMinN vertices: on small ones (nested
// dissection leaves of a few hundred vertices, where 2 sqrt(n) falls to the
// 16-entry floor and would set most rows of an FE graph aside) the library
// default stays, unless the caller orders a whole matrix (below).
constexpr double kAmdDenseAlpha = 2.0;
constexpr Int kAmdDenseMinN = 10000;

// Whole matrices below kAmdDenseMinN (AmdDenseRows::WholeMatrix). The rows
// that slow AMD down lie below 10 sqrt(n) here too: kkt_slptsk
// (n = 6208, 146 rows of degree 250-890) took 41 ms, 0.3 ms with 1.5
// sqrt(n), and qp_PRIMAL4 (n = 1564, 75 rows of degree 180-240) 3.9 ms,
// 0.02 ms. But a threshold that low on every small graph sets rows of FE
// meshes and of matrices with a large dense block aside, whose factors then
// grow (nasa2910 +49% entries, qp_Q25FV47 +22%). So the lowest of these
// thresholds is taken whose rows
//  - cost AMD much: an elimination next to a row reads its list, about
//    degree^2 over the ordering; their sum is at least kSmallDenseMinWork
//    per adjacency entry (otherwise the ordering is cheap as it is). Rows
//    above the library's threshold do not count, it sets them aside too,
//  - are few: the trailing block they form, k^2 entries, is at most
//    kSmallDenseMaxBlock of the adjacency,
//  - stand out: the threshold is at least kSmallDenseContrast times the
//    median degree;
// the library default if none passes. Measured on 221 matrices with
// n < 10000: 33 orderings change, AMD's summed time drops from 194 to 109
// ms, factor flops of the changed ones by 4% (geometric mean; worst +15%).
constexpr std::array<double, 3> kSmallDenseAlphas{1.5, 3.0, 5.0};
constexpr double kSmallDenseMinWork = 15.0;
constexpr double kSmallDenseMaxBlock = 0.6;
constexpr double kSmallDenseContrast = 4.0;

double small_matrix_dense_alpha(Int n, const Int *degree, std::size_t nz)
{
    const double entries = static_cast<double>(nz);
    const double root = std::sqrt(static_cast<double>(n));
    const double default_cut = std::max(16.0, AMD_DEFAULT_DENSE * root);
    for (const double alpha : kSmallDenseAlphas) {
        // AMD's own threshold.
        const double cut = std::max(16.0, alpha * root);
        double rows = 0.0, work = 0.0;
        Int bulk = 0;  // vertices the threshold stands out from
        for (Int i = 0; i < n; ++i) {
            const double d = static_cast<double>(degree[i]);
            if (d > cut) {
                rows += 1.0;
                work += d <= default_cut ? d * d : 0.0;
            }
            bulk += (kSmallDenseContrast * d <= cut) ? 1 : 0;
        }
        if (work >= kSmallDenseMinWork * entries && rows * rows <= kSmallDenseMaxBlock * entries &&
            2 * bulk >= n)
            return alpha;
    }
    return AMD_DEFAULT_DENSE;
}

// amd_2's Control for a graph with these degrees and nz adjacency entries.
std::array<double, AMD_CONTROL> amd_control(Int n, const Int *degree, std::size_t nz, AmdDenseRows dense)
{
    std::array<double, AMD_CONTROL> c{};
    amd_defaults(c.data());
    if (n >= kAmdDenseMinN)
        c[AMD_DENSE] = kAmdDenseAlpha;
    else if (dense == AmdDenseRows::WholeMatrix)
        c[AMD_DENSE] = small_matrix_dense_alpha(n, degree, nz);
    return c;
}
#endif

#if !(defined(SMF_HAS_AMD) && SMF_HAS_AMD)
// Minimum degree on the quotient graph, with the approximate degrees of
// Amestoy, Davis and Duff (1996): an eliminated vertex becomes an element,
// the list of its neighbours, instead of the clique between them. No
// supervariables and no dense rows, so AMD is still faster.
std::vector<Int> fallback_minimum_degree_ordering(
    Int n,
    const std::vector<Int>& xadj,
    const std::vector<Int>& adjncy)
{
    std::vector<Int> perm;
    if (n <= 0) return perm;
    const auto sn = static_cast<std::size_t>(n);
    perm.reserve(sn);
    if (adjncy.empty() || xadj.size() < sn + 1) {
        perm.resize(sn);
        std::iota(perm.begin(), perm.end(), 0);
        return perm;
    }

    const auto z = [](Int v) { return static_cast<std::size_t>(v); };
    std::vector<std::vector<Int>> vars(sn);    // neighbours no element covers yet
    std::vector<std::vector<Int>> elems(sn);   // elements next to a vertex
    std::vector<std::vector<Int>> members(sn); // vertices of an element
    // Vertices by degree, in doubly linked lists.
    std::vector<Int> degree(sn), head(sn, -1), next(sn, -1), prev(sn, -1);
    const auto insert = [&](Int v) {
        const Int first = head[z(degree[z(v)])];
        next[z(v)] = first;
        prev[z(v)] = -1;
        if (first >= 0) prev[z(first)] = v;
        head[z(degree[z(v)])] = v;
    };
    const auto remove = [&](Int v) {
        if (prev[z(v)] >= 0) next[z(prev[z(v)])] = next[z(v)];
        else head[z(degree[z(v)])] = next[z(v)];
        if (next[z(v)] >= 0) prev[z(next[z(v)])] = prev[z(v)];
    };
    for (Int v = n - 1; v >= 0; --v) {
        vars[z(v)].assign(adjncy.begin() + xadj[z(v)], adjncy.begin() + xadj[z(v) + 1]);
        degree[z(v)] = std::min(xadj[z(v) + 1] - xadj[z(v)], n - 1);
        insert(v);
    }

    std::vector<uint8_t> eliminated(sn, 0);
    std::vector<Int> mark(sn, -1);        // the last pivot whose element holds the vertex
    std::vector<Int> seen(sn, -1);        // the last pivot that `outside` belongs to
    std::vector<Int> outside(sn, 0);      // members of an element outside the pivot's
    Int low = 0;                          // no vertex has a smaller degree
    for (Int step = 0; step < n; ++step) {
        while (head[z(low)] < 0) ++low;
        const Int left = n - step;
        if (low >= left - 1) {
            // The rest is a clique: any order.
            for (Int v = 0; v < n; ++v)
                if (!eliminated[z(v)]) perm.push_back(v);
            break;
        }
        const Int p = head[z(low)];
        remove(p);
        eliminated[z(p)] = 1;
        perm.push_back(p);

        // The new element: the neighbours of p, directly or in an element,
        // which it absorbs.
        std::vector<Int>& lp = members[z(p)];
        mark[z(p)] = p;
        const auto add = [&](Int u) {
            if (mark[z(u)] == p || eliminated[z(u)]) return;
            mark[z(u)] = p;
            lp.push_back(u);
        };
        for (Int u : vars[z(p)]) add(u);
        for (Int e : elems[z(p)]) {
            for (Int u : members[z(e)]) add(u);
            std::vector<Int>().swap(members[z(e)]);
        }
        std::vector<Int>().swap(vars[z(p)]);
        std::vector<Int>().swap(elems[z(p)]);

        for (Int v : lp)
            for (Int e : elems[z(v)]) {
                if (seen[z(e)] != p) {
                    seen[z(e)] = p;
                    outside[z(e)] = static_cast<Int>(members[z(e)].size());
                }
                --outside[z(e)];
            }
        const auto others = static_cast<std::int64_t>(lp.size()) - 1;
        for (Int v : lp) {
            // Neighbours in the new element, and elements inside it, are
            // covered by it. An absorbed element has no members left.
            std::erase_if(vars[z(v)], [&](Int u) { return mark[z(u)] == p || eliminated[z(u)]; });
            std::erase_if(elems[z(v)], [&](Int e) { return outside[z(e)] <= 0; });
            std::int64_t d = others + static_cast<std::int64_t>(vars[z(v)].size());
            for (Int e : elems[z(v)]) d += outside[z(e)];
            d = std::min({d, static_cast<std::int64_t>(degree[z(v)]) + others, static_cast<std::int64_t>(left) - 2});
            remove(v);
            degree[z(v)] = static_cast<Int>(d);
            insert(v);
            low = std::min(low, degree[z(v)]);
            elems[z(v)].push_back(p);
        }
    }
    return perm;
}
#endif
} // anonymous namespace

// Build symmetric CSR (no self-loops) from lower-CSC.
// For each off-diagonal entry (i,j) with i>j in the lower CSC:
//   add edge j->i and edge i->j to the symmetric graph.
// Sort each row's adjacency.
std::pair<std::vector<Int>, std::vector<Int>>
build_symmetric_csr(Int n,
                    const std::vector<Int>& col_ptr,
                    const std::vector<Int>& row_idx)
{
    // Count degree of each node (excluding self-loops)
    std::vector<Int> deg(static_cast<std::size_t>(n), 0);
    for (Int j = 0; j < n; ++j) {
        for (Int k = col_ptr[static_cast<std::size_t>(j)];
             k < col_ptr[static_cast<std::size_t>(j) + 1]; ++k) {
            Int i = row_idx[static_cast<std::size_t>(k)];
            if (i != j) {
                ++deg[static_cast<std::size_t>(j)];
                ++deg[static_cast<std::size_t>(i)];
            }
        }
    }
    // Build xadj
    std::vector<Int> xadj(static_cast<std::size_t>(n) + 1, 0);
    for (Int i = 0; i < n; ++i)
        xadj[static_cast<std::size_t>(i) + 1] =
            xadj[static_cast<std::size_t>(i)] + deg[static_cast<std::size_t>(i)];
    // Fill adjncy
    std::vector<Int> adjncy(static_cast<std::size_t>(xadj[static_cast<std::size_t>(n)]));
    // current fill position per row
    std::vector<Int> pos(xadj.begin(), xadj.begin() + n);
    for (Int j = 0; j < n; ++j) {
        for (Int k = col_ptr[static_cast<std::size_t>(j)];
             k < col_ptr[static_cast<std::size_t>(j) + 1]; ++k) {
            Int i = row_idx[static_cast<std::size_t>(k)];
            if (i != j) {
                adjncy[static_cast<std::size_t>(pos[static_cast<std::size_t>(j)]++)] = i;
                adjncy[static_cast<std::size_t>(pos[static_cast<std::size_t>(i)]++)] = j;
            }
        }
    }
    // Sort each row's adjacency
    for (Int i = 0; i < n; ++i)
        std::sort(adjncy.begin() + xadj[static_cast<std::size_t>(i)],
                  adjncy.begin() + xadj[static_cast<std::size_t>(i) + 1]);
    return {xadj, adjncy};
}

bool amd_order_lower_csc(Int n,
                         const std::vector<Int>& col_ptr,
                         const std::vector<Int>& row_idx,
                         std::vector<Int>& perm,
                         std::vector<Int>& work,
                         AmdDenseRows dense)
{
#if defined(SMF_HAS_AMD) && SMF_HAS_AMD
    const auto sn = static_cast<std::size_t>(n);
    perm.resize(sn);
    if (n == 0) return true;

    // amd_2 consumes the symmetric pattern (no diagonal) in its own Pe/Len/Iw
    // form with elbow room, plus nine size-n work arrays. Building that form
    // directly, in a caller-owned buffer, skips amd_order's validation,
    // A+A^T reconstruction and per-call allocation.
    std::size_t nz = 0;
    for (Int j = 0; j < n; ++j)
        for (Int k = col_ptr[static_cast<std::size_t>(j)];
             k < col_ptr[static_cast<std::size_t>(j) + 1]; ++k)
            if (row_idx[static_cast<std::size_t>(k)] != j) nz += 2;
    if (nz == 0) {
        std::iota(perm.begin(), perm.end(), 0);
        return true;
    }
    const std::size_t iwlen = nz + nz / 5 + sn;
    if (work.size() < 9 * sn + iwlen) work.resize(9 * sn + iwlen);
    Int *Pe = work.data();
    Int *Len = Pe + sn;
    Int *Nv = Len + sn;
    Int *Next = Nv + sn;
    Int *Last = Next + sn;
    Int *Head = Last + sn;
    Int *Elen = Head + sn;
    Int *Degree = Elen + sn;
    Int *W = Degree + sn;
    Int *Iw = W + sn;

    std::fill(Len, Len + sn, 0);
    for (Int j = 0; j < n; ++j)
        for (Int k = col_ptr[static_cast<std::size_t>(j)];
             k < col_ptr[static_cast<std::size_t>(j) + 1]; ++k) {
            const Int i = row_idx[static_cast<std::size_t>(k)];
            if (i != j) {
                ++Len[j];
                ++Len[i];
            }
        }
    Int p = 0;
    for (Int i = 0; i < n; ++i) {
        Pe[i] = p;
        W[i] = p;
        p += Len[i];
    }
    for (Int j = 0; j < n; ++j)
        for (Int k = col_ptr[static_cast<std::size_t>(j)];
             k < col_ptr[static_cast<std::size_t>(j) + 1]; ++k) {
            const Int i = row_idx[static_cast<std::size_t>(k)];
            if (i != j) {
                Iw[W[j]++] = i;
                Iw[W[i]++] = j;
            }
        }
    auto control = amd_control(n, Len, nz, dense);
    amd_2(static_cast<int>(n), Pe, Iw, Len, static_cast<int>(iwlen),
          static_cast<int>(nz), Nv, Next, Last, Head, Elen, Degree, W,
          control.data(), nullptr);
    std::copy(Last, Last + sn, perm.begin());
    return true;
#else
    (void)n; (void)col_ptr; (void)row_idx; (void)perm; (void)work; (void)dense;
    return false;
#endif
}

std::size_t lower_csc_adjacency_size(Int n, const Int *col_ptr, const Int *row_idx)
{
    // Cleaned columns: sorted rows >= j, so a diagonal is the first entry.
    std::size_t diag = 0;
    for (Int j = 0; j < n; ++j)
        diag += (col_ptr[j + 1] > col_ptr[j] && row_idx[col_ptr[j]] == j) ? 1 : 0;
    return 2 * (static_cast<std::size_t>(col_ptr[n]) - diag);
}

void lower_csc_adjacency(Int n, const Int *col_ptr, const Int *row_idx, Int *xadj, Int *adj)
{
    // The interleaved fill of amd_order_lower_csc (entry (i, j) appends i to
    // j's list and j to i's, columns in increasing order) leaves vertex v's
    // list as its lower-triangle row (columns j < v) then its column below
    // the diagonal, both ascending: the order amd_2 is fed today. Degrees are
    // counted into xadj[v], turned into starts, used as fill cursors (each
    // ends at the next vertex's start) and shifted back into place.
    std::fill(xadj, xadj + n + 1, 0);
    for (Int j = 0; j < n; ++j) {
        Int k = col_ptr[j];
        const Int k1 = col_ptr[j + 1];
        if (k < k1 && row_idx[k] == j) ++k;
        xadj[j] += k1 - k;
        for (; k < k1; ++k) ++xadj[row_idx[k]];
    }
    Int start = 0;
    for (Int v = 0; v < n; ++v) {
        const Int d = xadj[v];
        xadj[v] = start;
        start += d;
    }
    xadj[n] = start;
    for (Int j = 0; j < n; ++j) {
        Int k = col_ptr[j];
        const Int k1 = col_ptr[j + 1];
        if (k < k1 && row_idx[k] == j) ++k;
        Int own = xadj[j];  // no later column writes to j's list
        for (; k < k1; ++k) {
            const Int i = row_idx[k];
            adj[own++] = i;
            adj[xadj[i]++] = j;
        }
        xadj[j] = own;
    }
    std::copy_backward(xadj, xadj + n, xadj + n + 1);
    xadj[0] = 0;
}

std::size_t amd_adjacency_work_size(Int n, std::size_t nz)
{
    const auto sn = static_cast<std::size_t>(n);
    return 9 * sn + nz + nz / 5 + sn;
}

bool amd_order_adjacency(Int n, const Int *xadj, const Int *adj, Int *perm, Int *work,
                         AmdDenseRows dense)
{
#if defined(SMF_HAS_AMD) && SMF_HAS_AMD
    if (n == 0) return true;
    const auto sn = static_cast<std::size_t>(n);
    const auto nz = static_cast<std::size_t>(xadj[n]);
    if (nz == 0) {
        std::iota(perm, perm + n, 0);
        return true;
    }
    const std::size_t iwlen = nz + nz / 5 + sn;
    Int *Pe = work;
    Int *Len = Pe + sn;
    Int *Nv = Len + sn;
    Int *Next = Nv + sn;
    Int *Last = Next + sn;
    Int *Head = Last + sn;
    Int *Elen = Head + sn;
    Int *Degree = Elen + sn;
    Int *W = Degree + sn;
    Int *Iw = W + sn;
    for (Int i = 0; i < n; ++i) {
        Pe[i] = xadj[i];
        Len[i] = xadj[i + 1] - xadj[i];
    }
    std::copy(adj, adj + nz, Iw);
    auto control = amd_control(n, Len, nz, dense);
    amd_2(static_cast<int>(n), Pe, Iw, Len, static_cast<int>(iwlen),
          static_cast<int>(nz), Nv, Next, Last, Head, Elen, Degree, W,
          control.data(), nullptr);
    std::copy(Last, Last + sn, perm);
    return true;
#else
    (void)n; (void)xadj; (void)adj; (void)perm; (void)work; (void)dense;
    return false;
#endif
}

std::vector<Int> AmdOrdering::compute_ordering(
    Int n,
    const std::vector<Int>& xadj,
    const std::vector<Int>& adjncy)
{
    std::vector<Int> perm(static_cast<std::size_t>(n));
    // Handle empty adjacency (diagonal-only matrix): AMD returns AMD_INVALID when
    // adjncy.data() is nullptr (empty vector). Return identity permutation instead.
    if (adjncy.empty()) {
        std::iota(perm.begin(), perm.end(), 0);
        return perm;
    }
#if defined(SMF_HAS_AMD) && SMF_HAS_AMD
    // amd_order takes (n, Ap, Ai, P, Control, Info)
    // Ap and Ai are const int* — our Int is int32_t = int, so direct cast is fine.
    int result = amd_order(
        static_cast<int>(n),
        xadj.data(),
        adjncy.data(),
        perm.data(),
        nullptr,   // use default AMD control
        nullptr    // don't capture AMD info
    );
    if (result != AMD_OK && result != AMD_OK_BUT_JUMBLED) {
        throw std::runtime_error("amd_order failed with code " + std::to_string(result));
    }
    return perm;
#else
    return fallback_minimum_degree_ordering(n, xadj, adjncy);
#endif
}

} // namespace smf
