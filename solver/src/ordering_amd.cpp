#include "smf/ordering.hpp"
#if defined(SMF_HAS_AMD) && SMF_HAS_AMD
#include <suitesparse/amd.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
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
std::vector<Int> fallback_minimum_degree_ordering(
    Int n,
    const std::vector<Int>& xadj,
    const std::vector<Int>& adjncy)
{
    std::vector<Int> perm;
    perm.reserve(static_cast<std::size_t>(n));
    if (n <= 0) return perm;
    if (adjncy.empty() || static_cast<Int>(xadj.size()) < n + 1) {
        perm.resize(static_cast<std::size_t>(n));
        std::iota(perm.begin(), perm.end(), 0);
        return perm;
    }

    std::vector<std::vector<Int>> adj(static_cast<std::size_t>(n));
    std::vector<uint8_t> eliminated(static_cast<std::size_t>(n), 0);
    std::vector<Int> deg(static_cast<std::size_t>(n), 0);
    for (Int i = 0; i < n; ++i) {
        const Int start = xadj[static_cast<std::size_t>(i)];
        const Int end   = xadj[static_cast<std::size_t>(i) + 1];
        adj[static_cast<std::size_t>(i)].assign(
            adjncy.begin() + start, adjncy.begin() + end);
        deg[static_cast<std::size_t>(i)] = end - start;
    }

    for (Int step = 0; step < n; ++step) {
        Int pivot = -1;
        Int best_deg = n + 1;
        for (Int v = 0; v < n; ++v) {
            if (!eliminated[static_cast<std::size_t>(v)] &&
                deg[static_cast<std::size_t>(v)] < best_deg) {
                best_deg = deg[static_cast<std::size_t>(v)];
                pivot = v;
                if (best_deg == 0) break;
            }
        }
        if (pivot < 0) break;
        eliminated[static_cast<std::size_t>(pivot)] = 1;
        perm.push_back(pivot);

        std::vector<Int> nbrs;
        for (Int u : adj[static_cast<std::size_t>(pivot)]) {
            if (!eliminated[static_cast<std::size_t>(u)]) {
                nbrs.push_back(u);
            }
        }
        adj[static_cast<std::size_t>(pivot)].clear();

        for (std::size_t a = 0; a < nbrs.size(); ++a) {
            const Int u = nbrs[a];
            auto& list_u = adj[static_cast<std::size_t>(u)];
            list_u.erase(
                std::remove_if(list_u.begin(), list_u.end(), [&](Int w) {
                    return eliminated[static_cast<std::size_t>(w)] != 0;
                }),
                list_u.end());
            for (std::size_t b = 0; b < nbrs.size(); ++b) {
                if (a == b) continue;
                const Int w = nbrs[b];
                if (!std::binary_search(list_u.begin(), list_u.end(), w)) {
                    list_u.insert(
                        std::lower_bound(list_u.begin(), list_u.end(), w), w);
                }
            }
            deg[static_cast<std::size_t>(u)] = static_cast<Int>(list_u.size());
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
