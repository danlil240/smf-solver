#pragma once
#include "batch/aligned_array.hpp"
#include "smf/batch/vec.hpp"
#include "smf/scalar_ldlt.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

namespace smf::batch {

/// Supernodes and storage of L for a pattern that ScalarLdlt has analysed.
struct LaneSymbolic {
    struct Node {
        int first = 0;                    ///< first pivot column
        int pivots = 0, below = 0;        ///< columns, and rows below them
        int rows = 0;                     ///< place in `rows` and `parent_row`
        int entry = 0, entry_end = 0;     ///< entries of the matrix: entry_from[..] -> entry_to[..]
        int child = 0, child_end = 0;     ///< places in `children`
        std::size_t panel = 0, schur = 0; ///< places of the panel and of the Schur complement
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
/// rows; its Schur complement is kept until the parent has taken it. A zero or non-finite pivot spoils its own lane
/// only.
template <int W> class LaneLdlt {
public:
    explicit LaneLdlt(const LaneSymbolic &s)
        : s_(s), panels_(s.panel_size * W), schur_(s.schur_size * W), d_(static_cast<std::size_t>(s.n) * W),
          dinv_(static_cast<std::size_t>(s.n) * W), ld_(s.largest_panel * W) {
        fill_kernels<1>();
        fill_kernels<2>();
        fill_kernels<3>();
        fill_kernels<4>();
    }

    /// Factor the entries `a` of the analysed pattern.
    void factor(const double *a);
    /// Solve in place; `work` holds n * W doubles.
    void solve(double *x, double *work) const;

    /// Negative pivots of the last factorization, and whether all of them were finite and not zero.
    int negative(int lane) const { return negative_[lane]; }
    bool finite(int lane) const { return finite_[lane]; }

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
    void eliminate(const LaneSymbolic::Node &s);

    const LaneSymbolic &s_;
    AlignedArray panels_, schur_, d_, dinv_, ld_; ///< ld_: L * D of the current panel
    int negative_[W] = {};
    bool finite_[W] = {};
    Kernel subtract_[kBlock][kBlock], negate_[kBlock][kBlock];
};

/// Adds the children's Schur complements to the panel of s, or to its Schur complement.
template <int W> void LaneLdlt<W>::add_children(const LaneSymbolic::Node &s, bool to_panel) {
    const int k = s.pivots;
    const std::size_t stride = at(to_panel ? k : s.below);
    for (int c = s.child; c < s.child_end; ++c) {
        const LaneSymbolic::Node &q = s_.nodes[static_cast<std::size_t>(s_.children[static_cast<std::size_t>(c)])];
        const int *const row = s_.parent_row.data() + q.rows;
        const double *from = schur_.data() + at(q.schur);
        int split = 0; // rows of the child that are pivots here
        while (split < q.below && row[split] < k) ++split;
        for (int a = to_panel ? 0 : split; a < q.below; ++a) {
            const double *const f = from + at(a) * static_cast<std::size_t>(q.below);
            double *const t = to_panel ? panels_.data() + at(s.panel) + static_cast<std::size_t>(row[a]) * stride
                                       : schur_.data() + at(s.schur) + static_cast<std::size_t>(row[a] - k) * stride;
            const int b0 = to_panel ? 0 : split, b1 = to_panel ? std::min(split, a + 1) : a + 1,
                      shift = to_panel ? 0 : k;
            for (int b = b0; b < b1; ++b) {
                double *const u = t + at(row[b] - shift);
                (get(u) + get(f + at(b))).store(u);
            }
        }
    }
}

/// Pivot columns of the panel, four at a time.
template <int W> void LaneLdlt<W>::eliminate(const LaneSymbolic::Node &s) {
    const int k = s.pivots, rows = k + s.below;
    const std::size_t row = at(k);
    double *const L = panels_.data() + at(s.panel), *const G = ld_.data(); // G = L * D
    double *const D = d_.data() + at(s.first), *const Dinv = dinv_.data() + at(s.first);
    for (int j0 = 0; j0 < k; j0 += kBlock) {
        const int nb = std::min(kBlock, k - j0);
        const std::size_t o = at(j0);
        double *const Ld = L + static_cast<std::size_t>(j0) * row, *const Gd = G + static_cast<std::size_t>(j0) * row;
        if (j0) subtract_[nb - 1][nb - 1](Ld, row, Gd, row, j0, Ld + o, row);
        for (int q = 0; q < nb; ++q) {
            const T d = get(Ld + static_cast<std::size_t>(q) * row + o + at(q)), inv = T(1.0) / d;
            d.store(D + o + at(q));
            inv.store(Dinv + o + at(q));
            for (int r = q + 1; r < nb; ++r) {
                double *const f = Ld + static_cast<std::size_t>(r) * row + o, *const g =
                                                                                  Gd +
                                                                                  static_cast<std::size_t>(r) * row + o;
                const T v = get(f + at(q)), l = v * inv;
                v.store(g + at(q));
                l.store(f + at(q));
                for (int t = q + 1; t <= r; ++t)
                    fnma(l, get(Gd + static_cast<std::size_t>(t) * row + o + at(q)), get(f + at(t))).store(f + at(t));
            }
        }
        for (int i = j0 + nb; i < rows; i += kBlock) {
            const int mr = std::min(kBlock, rows - i);
            double *const Li = L + static_cast<std::size_t>(i) * row, *const Gi = G + static_cast<std::size_t>(i) * row;
            if (j0) subtract_[mr - 1][nb - 1](Li, row, Gd, row, j0, Li + o, row);
            for (int r = 0; r < mr; ++r) {
                double *const f = Li + static_cast<std::size_t>(r) * row + o, *const g =
                                                                                  Gi +
                                                                                  static_cast<std::size_t>(r) * row + o;
                T l[kBlock];
                for (int q = 0; q < nb; ++q) {
                    T v = get(f + at(q));
                    for (int t = 0; t < q; ++t)
                        v = fnma(l[t], get(Gd + static_cast<std::size_t>(q) * row + o + at(t)), v);
                    l[q] = v * get(Dinv + o + at(q));
                    v.store(g + at(q));
                    l[q].store(f + at(q));
                }
            }
        }
    }
}

template <int W> void LaneLdlt<W>::factor(const double *a) {
    for (const LaneSymbolic::Node &s : s_.nodes) {
        const int k = s.pivots, m = s.below;
        const std::size_t row = at(k), schur_row = at(m);
        double *const L = panels_.data() + at(s.panel), *const C = schur_.data() + at(s.schur);
        std::memset(L, 0, static_cast<std::size_t>(k + m) * row * sizeof(double));
        for (int e = s.entry; e < s.entry_end; ++e)
            get(a + at(s_.entry_from[static_cast<std::size_t>(e)]))
                .store(L + at(s_.entry_to[static_cast<std::size_t>(e)]));
        add_children(s, true);
        eliminate(s);
        for (int j = 0; j < m; j += kBlock) {
            const int nr = std::min(kBlock, m - j);
            for (int i = j; i < m; i += kBlock)
                negate_[std::min(kBlock, m - i) - 1][nr - 1](
                    L + static_cast<std::size_t>(k + i) * row, row, ld_.data() + static_cast<std::size_t>(k + j) * row,
                    row, k, C + static_cast<std::size_t>(i) * schur_row + at(j), schur_row);
        }
        add_children(s, false);
    }
    double bad[W] = {};
    for (int w = 0; w < W; ++w) negative_[w] = 0;
    for (int k = 0; k < s_.n; ++k)
        for (int w = 0; w < W; ++w) {
            const std::size_t i = at(k) + static_cast<std::size_t>(w);
            negative_[w] += d_.data()[i] < 0.0;
            bad[w] += (d_.data()[i] + dinv_.data()[i]) * 0.0; // NaN when the pivot or its reciprocal is not finite
        }
    for (int w = 0; w < W; ++w) finite_[w] = bad[w] == 0.0;
}

template <int W> void LaneLdlt<W>::solve(double *x, double *work) const {
    for (int k = 0; k < s_.n; ++k) get(x + at(s_.perm[static_cast<std::size_t>(k)])).store(work + at(k));
    // L y = b
    for (const LaneSymbolic::Node &s : s_.nodes) {
        const int k = s.pivots;
        const std::size_t row = at(k);
        const double *L = panels_.data() + at(s.panel);
        double *const y = work + at(s.first);
        for (int i = 1; i < k; ++i) {
            T v = get(y + at(i));
            const double *const r = L + static_cast<std::size_t>(i) * row;
            for (int j = 0; j < i; ++j) v = fnma(get(r + at(j)), get(y + at(j)), v);
            v.store(y + at(i));
        }
        L += static_cast<std::size_t>(k) * row;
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
    // D L' x = y
    for (std::size_t u = s_.nodes.size(); u-- > 0;) {
        const LaneSymbolic::Node &s = s_.nodes[u];
        const int k = s.pivots;
        const std::size_t row = at(k);
        const double *const top = panels_.data() + at(s.panel), *const L = top + static_cast<std::size_t>(k) * row,
                            *const Dinv = dinv_.data() + at(s.first);
        double *const y = work + at(s.first);
        const int *const r = s_.rows.data() + s.rows;
        int j = 0;
        for (; j + 4 <= k; j += 4) {
            T v0 = get(y + at(j)) * get(Dinv + at(j)), v1 = get(y + at(j + 1)) * get(Dinv + at(j + 1));
            T v2 = get(y + at(j + 2)) * get(Dinv + at(j + 2)), v3 = get(y + at(j + 3)) * get(Dinv + at(j + 3));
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
            T v = get(y + at(j)) * get(Dinv + at(j));
            const double *q = L + at(j);
            for (int i = 0; i < s.below; ++i, q += row) v = fnma(get(q), get(work + at(r[i])), v);
            v.store(y + at(j));
        }
        for (int i = k - 1; i > 0; --i) {
            const T v = get(y + at(i));
            const double *const q = top + static_cast<std::size_t>(i) * row;
            for (int c = 0; c < i; ++c) fnma(get(q + at(c)), v, get(y + at(c))).store(y + at(c));
        }
    }
    for (int k = 0; k < s_.n; ++k) get(work + at(k)).store(x + at(s_.perm[static_cast<std::size_t>(k)]));
}

} // namespace smf::batch
