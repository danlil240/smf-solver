#pragma once
#include "batch/aligned_array.hpp"
#include "smf/batch/vec.hpp"
#include "smf/scalar_ldlt.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

namespace smf::batch {

/// The lower triangle of a matrix of n rows, by rows. Four rows at a time are as wide as the last one of them.
struct Lower {
    static int width(int i, int n) { return std::min((i & ~3) + 4, n); }
    /// Place of row i. The size is row(n, n).
    static std::size_t row(int i, int n) {
        const auto q = static_cast<std::size_t>(i / 4);
        return 8 * q * (q + 1) + static_cast<std::size_t>(i % 4) * static_cast<std::size_t>(width(i, n));
    }
};

/// Supernodes and storage of L for a pattern that ScalarLdlt has analysed.
struct LaneSymbolic {
    struct Node {
        int first = 0;                    ///< first pivot column
        int pivots = 0, below = 0;        ///< columns, and rows below them
        int rows = 0;                     ///< place in `rows` and `parent_row`
        int entry = 0, entry_end = 0;     ///< entries of the matrix: entry_from[..] -> entry_to[..]
        int child = 0, child_end = 0;     ///< places in `children`
        std::size_t panel = 0, schur = 0; ///< places of the panel and of the Schur complement
        bool leaf = false;                ///< few pivots and no children: L * D is kept instead of the Schur complement
        /// Place of row i of the front in the panel.
        std::size_t row(int i) const {
            return i <= pivots ? Lower::row(i, pivots)
                               : Lower::row(pivots, pivots) +
                                     static_cast<std::size_t>(i - pivots) * static_cast<std::size_t>(pivots);
        }
    };
    int n = 0;
    std::vector<int> perm;       ///< perm[new] = old
    std::vector<Node> nodes;     ///< children before parents
    std::vector<int> rows;       ///< rows below the pivots, ascending
    std::vector<int> parent_row; ///< where each of them is in the parent's front
    std::vector<int> children;
    std::vector<int> entry_from, entry_to;
    std::size_t panel_size = 0, schur_size = 0, largest_panel = 0;

    explicit LaneSymbolic(const ScalarLdlt::Symbolic &scalar);
};

namespace detail {

/// out(MR x NR) = (ADD ? out : 0) - sum over p < count of a(i, p) * b(j, p), where a, b and out are rows `sa`, `sb` and
/// `so` doubles apart. All MR * NR sums stay in registers.
template <int W, int MR, int NR, bool ADD>
SMF_BATCH_NOINLINE void lane_kernel(const double *a, std::size_t sa, const double *b, std::size_t sb, int count,
                                    double *out, std::size_t so) {
    using T = Vec<W>;
    T c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0, c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
    T c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0, c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;
// Written out: compilers keep an array of 16 vectors in memory.
#define SMF_BATCH_ROW(F, i)       \
    F(i, 0)                       \
    if constexpr (NR > 1) F(i, 1) \
    if constexpr (NR > 2) F(i, 2) \
    if constexpr (NR > 3) F(i, 3)
#define SMF_BATCH_EACH(F)                         \
    SMF_BATCH_ROW(F, 0)                           \
    if constexpr (MR > 1) { SMF_BATCH_ROW(F, 1) } \
    if constexpr (MR > 2) { SMF_BATCH_ROW(F, 2) } \
    if constexpr (MR > 3) { SMF_BATCH_ROW(F, 3) }
#define SMF_BATCH_GET(i, j) \
    { c##i##j = T::load(out + i * so + j * W); }
#define SMF_BATCH_PUT(i, j) \
    { c##i##j.store(out + i * so + j * W); }
#define SMF_BATCH_SUB(i, j) \
    { c##i##j = fnma(a##i, b##j, c##i##j); }
    if constexpr (ADD) { SMF_BATCH_EACH(SMF_BATCH_GET) }
    for (int p = 0; p < count; ++p) {
        const T b0 = T::load(b), b1 = NR > 1 ? T::load(b + sb) : b0, b2 = NR > 2 ? T::load(b + 2 * sb) : b0,
                b3 = NR > 3 ? T::load(b + 3 * sb) : b0;
        const T a0 = T::load(a), a1 = MR > 1 ? T::load(a + sa) : a0, a2 = MR > 2 ? T::load(a + 2 * sa) : a0,
                a3 = MR > 3 ? T::load(a + 3 * sa) : a0;
        SMF_BATCH_EACH(SMF_BATCH_SUB)
        a += W;
        b += W;
    }
    SMF_BATCH_EACH(SMF_BATCH_PUT)
#undef SMF_BATCH_ROW
#undef SMF_BATCH_EACH
#undef SMF_BATCH_GET
#undef SMF_BATCH_PUT
#undef SMF_BATCH_SUB
}

} // namespace detail

/// L D L^T without pivoting of W matrices with one pattern, multifrontal over supernodes. Every number is W wide, so
/// even fronts of a few rows run in full registers. A supernode's panel (pivot rows, then the rows below) is stored by
/// rows; its Schur complement is kept until the parent has taken it. Small leaves update the parent directly. Both
/// triangles are stored as in Lower; the diagonal holds 1 / D. A zero or non-finite pivot spoils its own lane only.
template <int W> class LaneLdlt {
public:
    explicit LaneLdlt(const LaneSymbolic &s)
        : s_(s), panels_(s.panel_size * W), schur_(s.schur_size * W), ld_(s.largest_panel * W), counts_(2 * W) {
        fill_kernels<1>();
        fill_kernels<2>();
        fill_kernels<3>();
        fill_kernels<4>();
    }

    /// put(node, panel) sets the entries of the matrix in the panel of that node, which is zero. Also does the first
    /// half of solve(x, work), while the panels are in the cache; solve_rest() does the other one.
    template <class Put> void factor_with(Put &&put, const double *x, double *work);
    /// Factor the entries `a` of the analysed pattern.
    void factor(const double *a) {
        factor_with(
            [&](int node, double *panel) {
                const LaneSymbolic::Node &s = s_.nodes[static_cast<std::size_t>(node)];
                for (int e = s.entry; e < s.entry_end; ++e)
                    get(a + at(s_.entry_from[static_cast<std::size_t>(e)]))
                        .store(panel + at(s_.entry_to[static_cast<std::size_t>(e)]));
            },
            nullptr, nullptr);
    }
    /// Solve in place; `work` holds n * W doubles.
    void solve(double *x, double *work) const;
    void solve_rest(double *x, double *work) const;

    /// Negative pivots of the last factorization, and whether all of them were finite and not zero.
    int negative(int lane) const { return static_cast<int>(counts_.data()[lane]); }
    bool finite(int lane) const { return counts_.data()[W + lane] == 0.0; }

private:
    using T = Vec<W>;
    using Kernel = void (*)(const double *, std::size_t, const double *, std::size_t, int, double *, std::size_t);
    static constexpr int kBlock = 4;
    static SMF_BATCH_INLINE T get(const double *p) { return T::load(p); }
    static constexpr std::size_t at(int k) { return static_cast<std::size_t>(k) * W; }
    static constexpr std::size_t at(std::size_t k) { return k * W; }

    template <int MR> void fill_kernels() {
        subtract_[MR - 1][0] = &detail::lane_kernel<W, MR, 1, true>;
        subtract_[MR - 1][1] = &detail::lane_kernel<W, MR, 2, true>;
        subtract_[MR - 1][2] = &detail::lane_kernel<W, MR, 3, true>;
        subtract_[MR - 1][3] = &detail::lane_kernel<W, MR, 4, true>;
        negate_[MR - 1][0] = &detail::lane_kernel<W, MR, 1, false>;
        negate_[MR - 1][1] = &detail::lane_kernel<W, MR, 2, false>;
        negate_[MR - 1][2] = &detail::lane_kernel<W, MR, 3, false>;
        negate_[MR - 1][3] = &detail::lane_kernel<W, MR, 4, false>;
    }
    void add_children(const LaneSymbolic::Node &s, bool to_panel);
    template <int K>
    void subtract_leaf(const LaneSymbolic::Node &s, const LaneSymbolic::Node &q, int split, bool to_panel);
    void eliminate(const LaneSymbolic::Node &s, double *G);
    template <int NB> void eliminate_block(const LaneSymbolic::Node &s, int j0, double *G, T &negative, T &bad);
    template <int NB> static void factor_pivots(double *L, double *G, std::size_t wide, T *dinv, T &negative, T &bad);
    template <int NB>
    static void divide_rows(double *L, double *G, std::size_t row, int rows, const double *g, std::size_t wide,
                            const T *dinv);
    void forward(const LaneSymbolic::Node &s, double *work) const;

    const LaneSymbolic &s_;
    AlignedArray panels_, schur_, ld_; ///< ld_: L * D of the current panel
    AlignedArray counts_;              ///< per lane: negative pivots, then zero or NaN when a pivot is not finite
    Kernel subtract_[kBlock][kBlock], negate_[kBlock][kBlock];
};

/// Adds the children's Schur complements to the panel of s, or to its Schur complement.
template <int W> void LaneLdlt<W>::add_children(const LaneSymbolic::Node &s, bool to_panel) {
    const int k = s.pivots;
    double *const L = panels_.data() + at(s.panel), *const C = schur_.data() + at(s.schur);
    for (int c = s.child; c < s.child_end; ++c) {
        const LaneSymbolic::Node &q = s_.nodes[static_cast<std::size_t>(s_.children[static_cast<std::size_t>(c)])];
        const int *const row = s_.parent_row.data() + q.rows;
        const double *const from = schur_.data() + at(q.schur);
        int split = 0; // rows of the child that are pivots here
        while (split < q.below && row[split] < k) ++split;
        if (q.leaf) {
            switch (q.pivots) {
            case 1: subtract_leaf<1>(s, q, split, to_panel); break;
            case 2: subtract_leaf<2>(s, q, split, to_panel); break;
            case 3: subtract_leaf<3>(s, q, split, to_panel); break;
            default: subtract_leaf<4>(s, q, split, to_panel);
            }
            continue;
        }
        for (int a = to_panel ? 0 : split; a < q.below; ++a) {
            const double *const f = from + at(Lower::row(a, q.below));
            double *const t = !to_panel ? C + at(Lower::row(row[a] - k, s.below)) : L + at(s.row(row[a]));
            const int b0 = to_panel ? 0 : split, b1 = to_panel ? std::min(split, a + 1) : a + 1,
                      shift = to_panel ? 0 : k;
            for (int b = b0; b < b1; ++b) {
                double *const u = t + at(row[b] - shift);
                (get(u) + get(f + at(b))).store(u);
            }
        }
    }
}

/// The same for a child q that is a leaf with K pivots. split: its rows that are pivots of s.
template <int W>
template <int K>
void LaneLdlt<W>::subtract_leaf(const LaneSymbolic::Node &s, const LaneSymbolic::Node &q, int split, bool to_panel) {
    const int *const row = s_.parent_row.data() + q.rows;
    const std::size_t below = at(q.row(K));
    const double *const L = panels_.data() + at(q.panel) + below, *const G = schur_.data() + at(q.schur) + below;
    for (int a = to_panel ? 0 : split; a < q.below; ++a) {
        T l[K];
        for (int p = 0; p < K; ++p) l[p] = get(L + at(a * K + p));
        double *const t = to_panel ? panels_.data() + at(s.panel) + at(s.row(row[a]))
                                   : schur_.data() + at(s.schur) + at(Lower::row(row[a] - s.pivots, s.below));
        const int b0 = to_panel ? 0 : split, b1 = to_panel ? std::min(split, a + 1) : a + 1,
                  shift = to_panel ? 0 : s.pivots;
        for (int b = b0; b < b1; ++b) {
            double *const u = t + at(row[b] - shift);
            T v = get(u);
            for (int p = 0; p < K; ++p) v = fnma(l[p], get(G + at(b * K + p)), v);
            v.store(u);
        }
    }
}

/// Factorizes the pivots' own NB rows. The diagonal of L becomes 1 / D.
template <int W>
template <int NB>
SMF_BATCH_INLINE void LaneLdlt<W>::factor_pivots(double *L, double *G, std::size_t wide, T *dinv, T &negative_,
                                                 T &bad_) {
    T negative = negative_, bad = bad_;
    const auto pivot = [&](int q, T d) SMF_BATCH_INLINE_LAMBDA {
        const T inv = T(1.0) / d;
        dinv[q] = inv;
        inv.store(L + static_cast<std::size_t>(q) * wide + at(q));
        negative = negative + select(d < T(0.0), T(1.0), T(0.0));
        bad = bad + (d + inv) * T(0.0);
        return inv;
    };
    const auto put = [&](int r, int c, T v, T l) SMF_BATCH_INLINE_LAMBDA {
        const std::size_t place = static_cast<std::size_t>(r) * wide + at(c);
        v.store(G + place);
        l.store(L + place);
    };
    const T d0 = pivot(0, get(L));
    if constexpr (NB > 1) {
        const double *const L1 = L + wide;
        const T v10 = get(L1), l10 = v10 * d0;
        put(1, 0, v10, l10);
        const T d1 = pivot(1, fnma(l10, v10, get(L1 + at(1))));
        if constexpr (NB > 2) {
            const double *const L2 = L1 + wide;
            const T v20 = get(L2), l20 = v20 * d0;
            put(2, 0, v20, l20);
            const T v21 = fnma(l20, v10, get(L2 + at(1))), l21 = v21 * d1;
            put(2, 1, v21, l21);
            const T d2 = pivot(2, fnma(l21, v21, fnma(l20, v20, get(L2 + at(2)))));
            if constexpr (NB > 3) {
                const double *const L3 = L2 + wide;
                const T v30 = get(L3), l30 = v30 * d0;
                put(3, 0, v30, l30);
                const T v31 = fnma(l30, v10, get(L3 + at(1))), l31 = v31 * d1;
                put(3, 1, v31, l31);
                const T v32 = fnma(l31, v21, fnma(l30, v20, get(L3 + at(2)))), l32 = v32 * d2;
                put(3, 2, v32, l32);
                pivot(3, fnma(l32, v32, fnma(l31, v31, fnma(l30, v30, get(L3 + at(3))))));
            }
        }
    }
    negative_ = negative;
    bad_ = bad;
}

/// Rows of L and G = L * D for NB pivots, from what is left of the matrix in the place of L. g: the pivots' own rows
/// of G.
template <int W>
template <int NB>
SMF_BATCH_INLINE void LaneLdlt<W>::divide_rows(double *L, double *G, std::size_t row, int rows, const double *g,
                                               std::size_t wide, const T *dinv) {
    const T d0 = dinv[0], d1 = NB > 1 ? dinv[1] : d0, d2 = NB > 2 ? dinv[2] : d0, d3 = NB > 3 ? dinv[3] : d0;
    const T g10 = NB > 1 ? get(g + wide) : d0, g20 = NB > 2 ? get(g + 2 * wide) : d0,
            g21 = NB > 2 ? get(g + 2 * wide + at(1)) : d0, g30 = NB > 3 ? get(g + 3 * wide) : d0,
            g31 = NB > 3 ? get(g + 3 * wide + at(1)) : d0, g32 = NB > 3 ? get(g + 3 * wide + at(2)) : d0;
    for (int r = 0; r < rows; ++r, L += row, G += row) {
        const T v0 = get(L), l0 = v0 * d0;
        v0.store(G);
        l0.store(L);
        if constexpr (NB > 1) {
            const T v1 = fnma(l0, g10, get(L + at(1))), l1 = v1 * d1;
            v1.store(G + at(1));
            l1.store(L + at(1));
            if constexpr (NB > 2) {
                const T v2 = fnma(l1, g21, fnma(l0, g20, get(L + at(2)))), l2 = v2 * d2;
                v2.store(G + at(2));
                l2.store(L + at(2));
                if constexpr (NB > 3) {
                    const T v3 = fnma(l2, g32, fnma(l1, g31, fnma(l0, g30, get(L + at(3))))), l3 = v3 * d3;
                    v3.store(G + at(3));
                    l3.store(L + at(3));
                }
            }
        }
    }
}

/// Pivot columns j0 .. j0 + NB of the panel, once the ones before are done.
template <int W>
template <int NB>
void LaneLdlt<W>::eliminate_block(const LaneSymbolic::Node &s, int j0, double *G, T &negative, T &bad) {
    const int k = s.pivots;
    const std::size_t o = at(j0), wide = at(j0 + NB);
    double *const L = panels_.data() + at(s.panel), *const Ld = L + at(s.row(j0)), *const Gd = G + at(s.row(j0));
    T dinv[NB];
    if (j0) subtract_[NB - 1][NB - 1](Ld, wide, Gd, wide, j0, Ld + o, wide);
    factor_pivots<NB>(Ld + o, Gd + o, wide, dinv, negative, bad);
    const auto update = [&](int rows, std::size_t place, std::size_t row) { // `rows` rows from `place` on
        const int step = j0 ? kBlock : rows;
        for (int r = 0; r < rows; r += step) {
            const int mr = std::min(step, rows - r);
            const std::size_t from = at(place) + static_cast<std::size_t>(r) * row;
            if (j0) subtract_[mr - 1][NB - 1](L + from, row, Gd, wide, j0, L + from + o, row);
            divide_rows<NB>(L + from + o, G + from + o, row, mr, Gd + o, wide, dinv);
        }
    };
    for (int i = j0 + NB; i < k; i += kBlock) update(std::min(kBlock, k - i), s.row(i), at(Lower::width(i, k)));
    update(s.below, s.row(k), at(k));
}

/// All pivot columns of the panel. G: L * D, with the same places as in the panel.
template <int W> void LaneLdlt<W>::eliminate(const LaneSymbolic::Node &s, double *G) {
    T negative = get(counts_.data()), bad = get(counts_.data() + W);
    for (int j = 0; j < s.pivots; j += kBlock) {
        switch (s.pivots - j) {
        case 1: eliminate_block<1>(s, j, G, negative, bad); break;
        case 2: eliminate_block<2>(s, j, G, negative, bad); break;
        case 3: eliminate_block<3>(s, j, G, negative, bad); break;
        default: eliminate_block<kBlock>(s, j, G, negative, bad);
        }
    }
    negative.store(counts_.data());
    bad.store(counts_.data() + W);
}

template <int W> template <class Put> void LaneLdlt<W>::factor_with(Put &&put, const double *x, double *work) {
    if (x)
        for (int k = 0; k < s_.n; ++k) get(x + at(s_.perm[static_cast<std::size_t>(k)])).store(work + at(k));
    std::fill_n(counts_.data(), 2 * W, 0.0);
    int node = 0;
    for (const LaneSymbolic::Node &s : s_.nodes) {
        const int k = s.pivots, m = s.below;
        const std::size_t row = at(k), below = at(s.row(k));
        double *const L = panels_.data() + at(s.panel), *const C = schur_.data() + at(s.schur);
        std::memset(L, 0, at(s.row(k + m)) * sizeof(double));
        put(node++, L);
        add_children(s, true);
        eliminate(s, s.leaf ? C : ld_.data());
        for (int i = 0; !s.leaf && i < m; i += kBlock) {
            const int mr = std::min(kBlock, m - i);
            const std::size_t wide = at(Lower::width(i, m));
            double *const Ci = C + at(Lower::row(i, m));
            for (int j = 0; j <= i; j += kBlock)
                negate_[mr - 1][std::min(kBlock, m - j) - 1](L + below + static_cast<std::size_t>(i) * row, row,
                                                             ld_.data() + below + static_cast<std::size_t>(j) * row,
                                                             row, k, Ci + at(j), wide);
        }
        if (!s.leaf) add_children(s, false);
        if (x) forward(s, work);
    }
}

/// The node's part of L y = b, for y in `work` in the order of the elimination.
template <int W> void LaneLdlt<W>::forward(const LaneSymbolic::Node &s, double *work) const {
    const int k = s.pivots;
    const std::size_t row = at(k);
    const double *L = panels_.data() + at(s.panel);
    double *const y = work + at(s.first);
    for (int i = 1; i < k; ++i) {
        T v = get(y + at(i));
        const double *const r = L + at(Lower::row(i, k));
        for (int j = 0; j < i; ++j) v = fnma(get(r + at(j)), get(y + at(j)), v);
        v.store(y + at(i));
    }
    L += at(s.row(k));
    const int *const r = s_.rows.data() + s.rows;
    int i = 0;
    for (; i + 4 <= s.below; i += 4, L += 4 * row) {
        double *const t0 = work + at(r[i]), *const t1 = work + at(r[i + 1]), *const t2 = work + at(r[i + 2]),
                      *const t3 = work + at(r[i + 3]);
        T v0 = get(t0), v1 = get(t1), v2 = get(t2), v3 = get(t3);
        for (int j = 0; j < k; ++j) {
            const T q = get(y + at(j));
            v0 = fnma(get(L + at(j)), q, v0);
            v1 = fnma(get(L + row + at(j)), q, v1);
            v2 = fnma(get(L + 2 * row + at(j)), q, v2);
            v3 = fnma(get(L + 3 * row + at(j)), q, v3);
        }
        v0.store(t0);
        v1.store(t1);
        v2.store(t2);
        v3.store(t3);
    }
    for (; i < s.below; ++i, L += row) {
        double *const t = work + at(r[i]);
        T v = get(t);
        for (int j = 0; j < k; ++j) v = fnma(get(L + at(j)), get(y + at(j)), v);
        v.store(t);
    }
}

template <int W> void LaneLdlt<W>::solve(double *x, double *work) const {
    for (int k = 0; k < s_.n; ++k) get(x + at(s_.perm[static_cast<std::size_t>(k)])).store(work + at(k));
    for (const LaneSymbolic::Node &s : s_.nodes) forward(s, work);
    solve_rest(x, work);
}

template <int W> void LaneLdlt<W>::solve_rest(double *x, double *work) const {
    // D L' x = y
    for (std::size_t u = s_.nodes.size(); u-- > 0;) {
        const LaneSymbolic::Node &s = s_.nodes[u];
        const int k = s.pivots;
        const std::size_t row = at(k);
        const double *const top = panels_.data() + at(s.panel), *const L = top + at(s.row(k));
        const auto dinv = [&](int j) { return get(top + at(Lower::row(j, k)) + at(j)); };
        double *const y = work + at(s.first);
        const int *const r = s_.rows.data() + s.rows;
        int j = 0;
        for (; j + 4 <= k; j += 4) {
            T v0 = get(y + at(j)) * dinv(j), v1 = get(y + at(j + 1)) * dinv(j + 1);
            T v2 = get(y + at(j + 2)) * dinv(j + 2), v3 = get(y + at(j + 3)) * dinv(j + 3);
            const double *q = L + at(j);
            for (int i = 0; i < s.below; ++i, q += row) {
                const T v = get(work + at(r[i]));
                v0 = fnma(get(q), v, v0);
                v1 = fnma(get(q + W), v, v1);
                v2 = fnma(get(q + 2 * W), v, v2);
                v3 = fnma(get(q + 3 * W), v, v3);
            }
            v0.store(y + at(j));
            v1.store(y + at(j + 1));
            v2.store(y + at(j + 2));
            v3.store(y + at(j + 3));
        }
        for (; j < k; ++j) {
            T v = get(y + at(j)) * dinv(j);
            const double *q = L + at(j);
            for (int i = 0; i < s.below; ++i, q += row) v = fnma(get(q), get(work + at(r[i])), v);
            v.store(y + at(j));
        }
        for (int i = k - 1; i > 0; --i) {
            const T v = get(y + at(i));
            const double *const q = top + at(Lower::row(i, k));
            for (int c = 0; c < i; ++c) fnma(get(q + at(c)), v, get(y + at(c))).store(y + at(c));
        }
    }
    for (int k = 0; k < s_.n; ++k) get(work + at(k)).store(x + at(s_.perm[static_cast<std::size_t>(k)]));
}

} // namespace smf::batch
