#include "smf/solver.hpp"
#include "smf/analysis.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/control.hpp"
#include "smf/info.hpp"
#include "smf/ipopt_plugin_control.hpp"
#include "smf/types.hpp"
#include "smf/check_matrix.hpp"
#include "smf/etree.hpp"
#include "smf/matrix_market.hpp"
#include "smf/ordering.hpp"
#include "smf/supernode.hpp"
#include "optional_libraries.hpp"
#include "kkt_test_matrices.hpp"
#include "smf/workspace.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <numeric>
#include <filesystem>
#include <random>
#include <string>
#include <utility>

namespace smf {

// Build a 50x50 SPD banded lower CSC (bandwidth 3)
static CscLower make_spd50() {
    const Int n = 50;
    const Int bw = 3;
    CscLower A;
    A.n = n;
    A.col_ptr.resize(n + 1, 0);
    for (Int j = 0; j < n; ++j) {
        Int cnt = 1; // diagonal
        for (Int k = 1; k <= bw && j + k < n; ++k) ++cnt;
        A.col_ptr[j + 1] = A.col_ptr[j] + cnt;
    }
    A.row_idx.reserve(A.col_ptr[n]);
    A.values.reserve(A.col_ptr[n]);
    for (Int j = 0; j < n; ++j) {
        A.row_idx.push_back(j);          // diagonal
        A.values.push_back(10.0 + bw);   // dominant diagonal
        for (Int k = 1; k <= bw && j + k < n; ++k) {
            A.row_idx.push_back(j + k);
            A.values.push_back(-1.0);
        }
    }
    return A;
}

// End-to-end: analyse a 50x50 SPD matrix, check all predictions populated
TEST(Symbolic, Analyse50x50) {
    Solver solver;
    CscLower A = make_spd50();
    Control ctrl{};
    Info info{};

    auto keep = solver.analyse(A, ctrl, info);

    ASSERT_NE(keep.get(), nullptr) << "analyse returned nullptr";
    EXPECT_EQ(info.status, ErrorCode::Success);
    EXPECT_EQ(keep->n, 50);

    // Permutation vectors should be valid
    ASSERT_EQ((Int)keep->perm.size(), 50);
    ASSERT_EQ((Int)keep->iperm.size(), 50);
    // perm and iperm are inverses
    for (Int i = 0; i < 50; ++i) {
        EXPECT_EQ(keep->iperm[keep->perm[i]], i) << "i=" << i;
    }

    // Predictions should be positive
    EXPECT_GT(info.predicted_factor_entries, 0);
    EXPECT_GT(info.predicted_flops, 0.0);
    EXPECT_GT(info.max_front_size, 0);
    EXPECT_GT(info.max_supernode_size, 0);

    // Timing should be non-negative
    EXPECT_GE(info.analyse_seconds, 0.0);
}

// n=0 edge case
TEST(Symbolic, AnalyseEmpty) {
    Solver solver;
    CscLower A;
    A.n = 0;
    A.col_ptr = {0};
    Control ctrl{};
    Info info{};
    auto keep = solver.analyse(A, ctrl, info);
    ASSERT_NE(keep.get(), nullptr);
    EXPECT_EQ(keep->n, 0);
    EXPECT_EQ(info.status, ErrorCode::Success);
}

// Diagonal 5x5 matrix (no off-diagonal entries)
TEST(Symbolic, AnalyseDiagonal5) {
    Solver solver;
    CscLower A;
    A.n = 5;
    A.col_ptr = {0, 1, 2, 3, 4, 5};
    A.row_idx = {0, 1, 2, 3, 4};
    A.values  = {1, 1, 1, 1, 1};
    Control ctrl{};
    Info info{};
    auto keep = solver.analyse(A, ctrl, info);
    ASSERT_NE(keep.get(), nullptr);
    EXPECT_EQ(keep->n, 5);
    EXPECT_EQ(info.status, ErrorCode::Success);
    EXPECT_GT(info.predicted_factor_entries, 0);
}

} // namespace smf

namespace smf {

// ScalingMethod::Auto applies the analysis' matching scaling. That scaling
// only helps together with the matching ordering that keeps 2x2 pairs
// adjacent; with AMD kept it degrades accuracy (pglib case9241 failed the
// replay accuracy gate on 17 of 73 steps through it). An analysis that kept
// AMD must therefore carry no matching scale.
TEST(Symbolic, AutoMatchingScaleOnlyWithMatchingOrdering) {
    const CscLower A = opf_like_kkt(6000, 5000, 7);
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.ordering = OrderingMethod::AutoSerial;
    Info info;
    Solver solver;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak, nullptr);
    ASSERT_EQ(info.ordering_used, static_cast<int>(OrderingMethod::AMD))
        << "fixture must make the auto policy keep AMD";
    EXPECT_TRUE(ak->matching_scale.empty());
}

// Per-step analyse timing: every phase is non-negative, ordering is measured,
// and the phases account for (nearly) all of analyse_seconds.
TEST(Symbolic, AnalysePhasesSumToTotal) {
    const Int g = 60, n = g * g;
    CscLower A;
    A.n = n;
    A.col_ptr.assign(1, 0);
    for (Int j = 0; j < n; ++j) {
        const Int x = j % g, y = j / g;
        A.row_idx.push_back(j);
        A.values.push_back(4.0);
        if (x + 1 < g) { A.row_idx.push_back(j + 1); A.values.push_back(-1.0); }
        if (y + 1 < g) { A.row_idx.push_back(j + g); A.values.push_back(-1.0); }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricPositiveDefinite;
    ctrl.ordering = OrderingMethod::AMD;
    Info info;
    Solver solver;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak, nullptr);
    const AnalysePhaseSeconds &p = info.analyse_phases;
    EXPECT_GE(p.check, 0.0);
    EXPECT_GT(p.ordering, 0.0);
    EXPECT_GE(p.matching, 0.0);
    EXPECT_GE(p.etree_counts, 0.0);
    EXPECT_GE(p.amalgamate, 0.0);
    EXPECT_GE(p.assembly_tree, 0.0);
    EXPECT_GE(p.keep_build, 0.0);
    const double sum = p.check + p.ordering + p.matching + p.etree_counts +
                       p.amalgamate + p.assembly_tree + p.keep_build;
    ASSERT_GT(info.analyse_seconds, 0.0);
    EXPECT_LE(sum, info.analyse_seconds * 1.0000001);
    EXPECT_GE(sum, 0.8 * info.analyse_seconds);
}

} // namespace smf

// ---------------------------------------------------------------------------
// Small-n analyse fast path: it must reproduce the reference symbolic
// pipeline exactly (same AMD permutation, etree, column counts, supernode
// partition), and Control::check_input = false must not change the result on
// clean input.
namespace smf {
namespace {

bool load_optim20(const char *name, CscLower &A) {
    const std::filesystem::path mtx = std::filesystem::path(__FILE__).parent_path() / ".." / ".." /
                                      "benchmarks" / "fixtures" / "optim20" / (std::string(name) + ".mtx");
    std::error_code ec;
    if (!std::filesystem::exists(mtx, ec)) return false;
    auto mm = read_matrix_market(mtx.string());
    if (!mm.ok) return false;
    A = std::move(mm.matrix);
    return true;
}

// Random sparse SPD pattern: diagonal plus up to 3 random rows below it per
// column.
CscLower random_spd(Int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<Int> pick(0, n - 1);
    CscLower A;
    A.n = n;
    A.col_ptr.assign(1, 0);
    for (Int j = 0; j < n; ++j) {
        std::vector<Int> rows{j};
        for (int t = 0; t < 3; ++t) {
            const Int i = pick(rng);
            if (i > j) rows.push_back(i);
        }
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        for (Int i : rows) {
            A.row_idx.push_back(i);
            A.values.push_back(i == j ? 10.0 : -1.0);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// Lower triangle of P C P^T by rows (iperm[old] = new).
void row_form(const CscLower &C, const std::vector<Int> &iperm, std::vector<Int> &rp,
              std::vector<Int> &rc) {
    const Int n = C.n;
    rp.assign(static_cast<std::size_t>(n) + 1, 0);
    for (Int j = 0; j < n; ++j)
        for (Int k = C.col_ptr[j]; k < C.col_ptr[j + 1]; ++k)
            ++rp[static_cast<std::size_t>(std::max(iperm[C.row_idx[k]], iperm[j])) + 1];
    for (Int r = 0; r < n; ++r) rp[r + 1] += rp[r];
    rc.assign(static_cast<std::size_t>(rp[n]), 0);
    std::vector<Int> head(rp.begin(), rp.end() - 1);
    for (Int j = 0; j < n; ++j)
        for (Int k = C.col_ptr[j]; k < C.col_ptr[j + 1]; ++k) {
            const Int a = iperm[C.row_idx[k]], b = iperm[j];
            rc[static_cast<std::size_t>(head[std::max(a, b)]++)] = std::min(a, b);
        }
}

struct RefSymbolic {
    std::vector<Int> perm, parent;
    std::vector<Supernode> snodes;
};

// The reference pipeline (analyse before the fast path) for the auto/AMD
// orderings: identity for banded matrices, else AMD on the lower CSC; etree
// and counts from the row form; postorder relabel; relaxed amalgamation
// with `rule`. `dense`: AMD's dense rows.
RefSymbolic reference_symbolic(const CscLower &C, Int nemin, Amalgamation rule, AmdDenseRows dense) {
    const Int n = C.n;
    Int bw = 0;
    for (Int j = 0; j < n; ++j)
        if (C.col_ptr[j + 1] > C.col_ptr[j]) bw = std::max(bw, C.row_idx[C.col_ptr[j + 1] - 1] - j);
    const LongInt nnz = C.col_ptr[n];
    const bool dense_band = static_cast<LongInt>(bw + 1) * n <= 2 * nnz;
    std::vector<Int> perm(static_cast<std::size_t>(n));
    std::vector<Int> work;
    if (bw <= 64 && (dense_band || n <= 2048))
        std::iota(perm.begin(), perm.end(), 0);
    else
        EXPECT_TRUE(amd_order_lower_csc(n, C.col_ptr, C.row_idx, perm, work, dense));
    std::vector<Int> iperm(perm.size()), rp, rc;
    for (Int k = 0; k < n; ++k) iperm[perm[k]] = k;
    row_form(C, iperm, rp, rc);
    const EliminationTree et = build_elimination_tree_from_rows(n, rp.data(), rc.data());
    const std::vector<Int> cc = filled_column_counts_from_rows(n, rp.data(), rc.data(), et);
    std::vector<Int> inv_po(perm.size()), parent1(perm.size()), cc1(perm.size());
    for (Int k = 0; k < n; ++k) inv_po[et.postorder[k]] = k;
    for (Int k = 0; k < n; ++k) {
        const Int old = et.postorder[k];
        parent1[k] = et.parent[old] >= 0 ? inv_po[et.parent[old]] : -1;
        cc1[k] = cc[old];
    }
    RefSymbolic ref;
    std::vector<Int> order;
    amalgamate_relaxed(n, parent1.data(), cc1.data(), nemin, order, ref.snodes, nullptr, nullptr,
                       rule);
    std::vector<Int> inv_order(perm.size());
    for (Int k = 0; k < n; ++k) inv_order[order[k]] = k;
    ref.perm.resize(perm.size());
    ref.parent.resize(perm.size());
    for (Int k = 0; k < n; ++k) {
        const Int k1 = order[k];
        ref.parent[k] = parent1[k1] >= 0 ? inv_order[parent1[k1]] : -1;
        ref.perm[k] = perm[et.postorder[k1]];
    }
    return ref;
}

void expect_pattern_and_fronts(const CscLower &A, const CscLower &C, const AnalysisKeep &ak,
                               const Info &info) {
    const Int n = C.n;
    CscLower P = C;
    std::vector<Int> to_perm(C.row_idx.size());
    std::iota(to_perm.begin(), to_perm.end(), 0);
    if (!ak.perm_col_ptr.empty()) {
        std::vector<std::vector<std::pair<Int, Int>>> cols(static_cast<std::size_t>(n));
        for (Int j = 0; j < n; ++j)
            for (Int k = C.col_ptr[j]; k < C.col_ptr[j + 1]; ++k) {
                const Int a = ak.iperm[C.row_idx[k]], b = ak.iperm[j];
                cols[static_cast<std::size_t>(std::min(a, b))].emplace_back(std::max(a, b), k);
            }
        Int slot = 0;
        for (Int c = 0; c < n; ++c) {
            auto &col = cols[static_cast<std::size_t>(c)];
            std::sort(col.begin(), col.end());
            for (const auto &[r, k] : col) {
                P.row_idx[slot] = r;
                to_perm[k] = slot++;
            }
            P.col_ptr[c + 1] = slot;
        }
        EXPECT_EQ(ak.perm_col_ptr, P.col_ptr);
        EXPECT_EQ(ak.perm_row_idx, P.row_idx);
        EXPECT_EQ(ak.orig_to_perm_idx, to_perm);
    }
    if (ak.input_clean) {
        // The input has the cleaned layout: no maps of its own.
        EXPECT_EQ(ak.cleaned.col_ptr, A.col_ptr);
        EXPECT_EQ(ak.cleaned.row_idx, A.row_idx);
        EXPECT_TRUE(ak.orig_col_ptr.empty() && ak.orig_row_idx.empty());
        EXPECT_TRUE(ak.orig_to_clean_idx.empty() && ak.orig_to_perm_direct.empty());
    } else {
        EXPECT_EQ(ak.orig_col_ptr, A.col_ptr);
        EXPECT_EQ(ak.orig_row_idx, A.row_idx);
        ASSERT_EQ(ak.orig_to_perm_direct.size(), A.row_idx.size());
        for (std::size_t k = 0; k < A.row_idx.size(); ++k) {
            const Int c = ak.orig_to_clean_idx[k];
            ASSERT_EQ(ak.orig_to_perm_direct[k], c >= 0 ? to_perm[c] : -1) << "k=" << k;
        }
    }
    std::vector<Int> child_ptr, child_idx, row_ptr, row_idx;
    build_children_csr(ak.supernodes, child_ptr, child_idx);
    Info ref;
    build_assembly_tree(P, ak.supernodes, child_ptr, child_idx, row_ptr, row_idx, ref);
    EXPECT_EQ(ak.child_ptr, child_ptr);
    EXPECT_EQ(ak.child_idx, child_idx);
    EXPECT_EQ(ak.front_row_ptr, row_ptr);
    EXPECT_EQ(ak.front_row_idx, row_idx);
    EXPECT_EQ(info.predicted_factor_entries, ref.predicted_factor_entries);
    EXPECT_EQ(info.predicted_flops, ref.predicted_flops);
    EXPECT_EQ(info.max_front_size, ref.max_front_size);
    EXPECT_EQ(info.max_supernode_size, ref.max_supernode_size);
    EXPECT_EQ(info.max_tree_depth, ref.max_tree_depth);
}

void expect_fast_path_matches(const CscLower &A, MatrixType type, int refactors = 1,
                              AmdDenseRows dense = AmdDenseRows::WholeMatrix) {
    Info cinfo;
    const CscLower C = clean_lower_csc(A, cinfo).clean;
    const Int n = C.n;
    const auto sn = static_cast<std::size_t>(n);

    // Adjacency built in one fill pass, then AMD on it: same permutation as
    // AMD on the lower CSC.
    std::vector<Int> xadj(sn + 1);
    std::vector<Int> adj(lower_csc_adjacency_size(n, C.col_ptr.data(), C.row_idx.data()));
    lower_csc_adjacency(n, C.col_ptr.data(), C.row_idx.data(), xadj.data(), adj.data());
    ASSERT_EQ(static_cast<std::size_t>(xadj[sn]), adj.size());
    std::vector<Int> p_ref(sn), p_new(sn), amd_work;
    ASSERT_TRUE(amd_order_lower_csc(n, C.col_ptr, C.row_idx, p_ref, amd_work, dense));
    std::vector<Int> work(amd_adjacency_work_size(n, adj.size()));
    ASSERT_TRUE(amd_order_adjacency(n, xadj.data(), adj.data(), p_new.data(), work.data(), dense));
    EXPECT_EQ(p_new, p_ref);

    // Etree, postorder and column counts from the adjacency, for that
    // permutation: the same as from the row form.
    std::vector<Int> iperm(sn), rp, rc;
    for (Int k = 0; k < n; ++k) iperm[p_ref[k]] = k;
    row_form(C, iperm, rp, rc);
    const EliminationTree et = build_elimination_tree_from_rows(n, rp.data(), rc.data());
    const std::vector<Int> cc = filled_column_counts_from_rows(n, rp.data(), rc.data(), et);
    std::vector<Int> parent(sn), post(sn), cnt(sn), w(4 * sn + 1);
    etree_from_adjacency(n, xadj.data(), adj.data(), p_ref.data(), iperm.data(), parent.data(),
                         w.data());
    const Int depth = etree_postorder(n, parent.data(), post.data(), w.data());
    filled_column_counts_from_adjacency(n, xadj.data(), adj.data(), p_ref.data(), iperm.data(),
                                        parent.data(), post.data(), cnt.data(), w.data());
    EXPECT_EQ(parent, et.parent);
    EXPECT_EQ(post, et.postorder);
    EXPECT_EQ(depth, et.max_depth);
    EXPECT_EQ(cnt, cc);

    // The same from the combined routine, with the relabelling by the
    // postorder and the entries below the diagonal of each column.
    std::vector<Int> parent_c(sn), post_c(sn), cnt_c(sn), above(sn), inv_c(sn), par_po(sn), cnt_po(sn);
    std::vector<Int> wc(symbolic_tree_counts_work_size(n, adj.size()));
    const Int depth_c = symbolic_tree_counts(
        n, xadj.data(), adj.data(), p_ref.data(), iperm.data(),
        {parent_c.data(), post_c.data(), cnt_c.data(), above.data(), inv_c.data(), par_po.data(), cnt_po.data()},
        wc.data());
    EXPECT_EQ(depth_c, et.max_depth);
    EXPECT_EQ(parent_c, et.parent);
    EXPECT_EQ(post_c, et.postorder);
    EXPECT_EQ(cnt_c, cc);
    std::vector<Int> above_ref(sn, 0);
    for (Int k = 0; k < n; ++k)
        for (Int t = rp[k]; t < rp[k + 1]; ++t)
            if (rc[t] != k) ++above_ref[rc[t]];
    EXPECT_EQ(above, above_ref);
    for (Int k = 0; k < n; ++k) {
        const Int j = et.postorder[k];
        ASSERT_EQ(inv_c[j], k);
        ASSERT_EQ(par_po[k], et.parent[j] >= 0 ? inv_c[et.parent[j]] : -1);
        ASSERT_EQ(cnt_po[k], cc[j]);
    }

    // End to end: analyse's permutation, etree and supernode partition.
    Control ctrl;
    ctrl.matrix_type = type;
    ctrl.expected_refactors = refactors;
    Info info;
    Solver solver;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak, nullptr);
    const RefSymbolic ref = reference_symbolic(C, static_cast<Int>(ctrl.nemin), ctrl.amalgamation, dense);
    EXPECT_EQ(ak->perm, ref.perm);
    EXPECT_EQ(ak->etree.parent, ref.parent);
    ASSERT_EQ(ak->supernodes.size(), ref.snodes.size());
    for (std::size_t s = 0; s < ref.snodes.size(); ++s) {
        EXPECT_EQ(ak->supernodes[s].col_start, ref.snodes[s].col_start) << "s=" << s;
        EXPECT_EQ(ak->supernodes[s].col_end, ref.snodes[s].col_end) << "s=" << s;
        EXPECT_EQ(ak->supernodes[s].parent, ref.snodes[s].parent) << "s=" << s;
    }

    // Permuted pattern (sorted columns), the maps into it, and the front
    // rows and predictions build_assembly_tree computes from it.
    expect_pattern_and_fronts(A, C, *ak, info);
}

void expect_same_keep(const AnalysisKeep &a, const AnalysisKeep &b) {
    EXPECT_EQ(a.n, b.n);
    EXPECT_EQ(a.cleaned.col_ptr, b.cleaned.col_ptr);
    EXPECT_EQ(a.cleaned.row_idx, b.cleaned.row_idx);
    EXPECT_EQ(a.cleaned.values, b.cleaned.values);
    EXPECT_EQ(a.orig_col_ptr, b.orig_col_ptr);
    EXPECT_EQ(a.orig_row_idx, b.orig_row_idx);
    EXPECT_EQ(a.orig_to_clean_idx, b.orig_to_clean_idx);
    EXPECT_EQ(a.orig_to_perm_direct, b.orig_to_perm_direct);
    EXPECT_EQ(a.perm_col_ptr, b.perm_col_ptr);
    EXPECT_EQ(a.perm_row_idx, b.perm_row_idx);
    EXPECT_EQ(a.orig_to_perm_idx, b.orig_to_perm_idx);
    EXPECT_EQ(a.perm, b.perm);
    EXPECT_EQ(a.iperm, b.iperm);
    EXPECT_EQ(a.etree.parent, b.etree.parent);
    EXPECT_EQ(a.etree.postorder, b.etree.postorder);
    EXPECT_EQ(a.etree.max_depth, b.etree.max_depth);
    ASSERT_EQ(a.supernodes.size(), b.supernodes.size());
    for (std::size_t s = 0; s < a.supernodes.size(); ++s) {
        EXPECT_EQ(a.supernodes[s].col_start, b.supernodes[s].col_start);
        EXPECT_EQ(a.supernodes[s].col_end, b.supernodes[s].col_end);
        EXPECT_EQ(a.supernodes[s].parent, b.supernodes[s].parent);
    }
    EXPECT_EQ(a.child_ptr, b.child_ptr);
    EXPECT_EQ(a.child_idx, b.child_idx);
    EXPECT_EQ(a.front_row_ptr, b.front_row_ptr);
    EXPECT_EQ(a.front_row_idx, b.front_row_idx);
    EXPECT_EQ(a.postorder, b.postorder);
    EXPECT_EQ(a.solve_postorder, b.solve_postorder);
    EXPECT_EQ(a.matching_scale, b.matching_scale);
    EXPECT_EQ(a.input_clean, b.input_clean);
}

// Lower CSC of a symmetric pattern given by its edges, unit off-diagonals
// and diagonal 4.
CscLower from_edges(Int n, std::vector<std::pair<Int, Int>> edges) {
    for (auto &[i, j] : edges)
        if (i < j) std::swap(i, j);
    std::sort(edges.begin(), edges.end(),
              [](const auto &a, const auto &b) { return std::pair(a.second, a.first) < std::pair(b.second, b.first); });
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    CscLower A;
    A.n = n;
    A.col_ptr.assign(1, 0);
    std::size_t e = 0;
    for (Int j = 0; j < n; ++j) {
        A.row_idx.push_back(j);
        A.values.push_back(4.0);
        for (; e < edges.size() && edges[e].second == j; ++e) {
            if (edges[e].first == j) continue;
            A.row_idx.push_back(edges[e].first);
            A.values.push_back(1.0);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// A KKT pattern: nv variables in a chain and `rows` constraints on `deg`
// random variables each, numbered last.
CscLower long_row_kkt(Int nv, Int rows, Int deg) {
    std::mt19937 rng(11);
    std::uniform_int_distribution<Int> var(0, nv - 1);
    std::vector<std::pair<Int, Int>> edges;
    for (Int v = 1; v < nv; ++v) edges.emplace_back(v, v - 1);
    for (Int r = 0; r < rows; ++r)
        for (Int k = 0; k < deg; ++k) edges.emplace_back(nv + r, var(rng));
    return from_edges(nv + rows, std::move(edges));
}

std::vector<Int> amd_perm(const CscLower &A, AmdDenseRows dense) {
    std::vector<Int> perm, work;
    EXPECT_TRUE(amd_order_lower_csc(A.n, A.col_ptr, A.row_idx, perm, work, dense));
    return perm;
}

const char *const kA1Cases[] = {"spd_barrier_800",    "kkt_network_flow", "kkt_auglag",
                                "indef_helmholtz_50", "spd_mrf_2500",     "spd_poisson2d_60"};

MatrixType a1_type(const std::string &name) {
    return name.rfind("spd_", 0) == 0 ? MatrixType::RealSymmetricPositiveDefinite
                                      : MatrixType::RealSymmetricIndefinite;
}

} // namespace

TEST(Symbolic, FastPathMatchesReference) {
    SMF_NEEDS_AMD();
    for (const char *name : kA1Cases) {
        CscLower A;
        ASSERT_TRUE(load_optim20(name, A)) << "fixture " << name << " missing";
        SCOPED_TRACE(name);
        expect_fast_path_matches(A, a1_type(name));
    }
    SCOPED_TRACE("random_spd seed 7");
    expect_fast_path_matches(random_spd(3000, 7), MatrixType::RealSymmetricPositiveDefinite);
}

// 40 constraint rows of degree about 200 in n = 3040: under AMD's default
// dense-row threshold (551), above the 1.5 sqrt(n) (83) of whole matrices.
TEST(Symbolic, AmdSetsFewLongRowsAside) {
    SMF_NEEDS_AMD();
    const Int nv = 3000, rows = 40;
    const CscLower A = long_row_kkt(nv, rows, 200);
    const std::vector<Int> perm = amd_perm(A, AmdDenseRows::WholeMatrix);
    std::vector<Int> last(perm.end() - rows, perm.end()), expected(static_cast<std::size_t>(rows));
    std::sort(last.begin(), last.end());
    std::iota(expected.begin(), expected.end(), nv);
    EXPECT_EQ(last, expected);
    EXPECT_NE(perm, amd_perm(A, AmdDenseRows::BySize));
    // analyse() orders the whole matrix that way.
    expect_fast_path_matches(A, MatrixType::RealSymmetricPositiveDefinite);
}

// Setting long rows aside can cost fill, which every factorization pays:
// analyse() does it for a few expected factorizations only, not for the
// IPOPT plugin's.
TEST(Symbolic, AmdKeepsTheDefaultThresholdForManyRefactors) {
    SMF_NEEDS_AMD();
    const CscLower A = long_row_kkt(3000, 40, 200);
    const auto type = MatrixType::RealSymmetricPositiveDefinite;
    ASSERT_NE(amd_perm(A, AmdDenseRows::WholeMatrix), amd_perm(A, AmdDenseRows::BySize));
    expect_fast_path_matches(A, type, 1, AmdDenseRows::WholeMatrix);
    expect_fast_path_matches(A, type, kIpoptExpectedRefactors, AmdDenseRows::BySize);
    const auto analysed_perm = [&](int refactors) {
        Control ctrl;
        ctrl.matrix_type = type;
        ctrl.expected_refactors = refactors;
        Info info;
        Solver solver;
        const auto ak = solver.analyse(A, ctrl, info);
        return ak ? ak->perm : std::vector<Int>{};
    };
    EXPECT_NE(analysed_perm(1), analysed_perm(kIpoptExpectedRefactors));
}

TEST(Symbolic, AmdKeepsTheDefaultThresholdElsewhere) {
    SMF_NEEDS_AMD();
    const auto expect_default = [](const CscLower &A, const char *what) {
        EXPECT_EQ(amd_perm(A, AmdDenseRows::WholeMatrix), amd_perm(A, AmdDenseRows::BySize)) << what;
    };
    // Even degrees: a 9-point grid.
    const Int m = 50;
    std::vector<std::pair<Int, Int>> grid;
    for (Int y = 0; y < m; ++y)
        for (Int x = 0; x < m; ++x)
            for (Int dy = 0; dy <= 1; ++dy)
                for (Int dx = -1; dx <= 1; ++dx)
                    if (y + dy < m && x + dx >= 0 && x + dx < m && (dy > 0 || dx > 0))
                        grid.emplace_back(y * m + x, (y + dy) * m + x + dx);
    expect_default(from_edges(m * m, std::move(grid)), "grid");
    // Many long rows: a dense block of 300 in n = 2500.
    std::vector<std::pair<Int, Int>> block;
    for (Int v = 1; v < 2500; ++v) block.emplace_back(v, v - 1);
    for (Int i = 0; i < 300; ++i)
        for (Int j = 0; j < i; ++j) block.emplace_back(8 * i, 8 * j);
    expect_default(from_edges(2500, std::move(block)), "dense block");
    // From 10000 vertices up both use the same threshold.
    expect_default(long_row_kkt(12000, 40, 500), "n >= 10000");
}

// Missing diagonal entries, unsorted columns, duplicates, entries outside
// the lower triangle, empty columns and several trees.
TEST(Symbolic, FastPathMatchesReferenceOnRaggedInput) {
    SMF_NEEDS_AMD();
    for (unsigned seed = 1; seed <= 6; ++seed) {
        SCOPED_TRACE(seed);
        std::mt19937 rng(seed);
        const Int n = seed % 2 ? 2600 : 300; // identity ordering is for n <= 2048
        std::uniform_int_distribution<Int> any(0, n - 1), degree(0, 3);
        CscLower A;
        A.n = n;
        A.col_ptr.assign(1, 0);
        for (Int j = 0; j < n; ++j) {
            const bool diag = degree(rng) != 0;
            for (Int d = degree(rng); d > 0; --d) {
                const Int i = any(rng); // above the diagonal: discarded
                A.row_idx.push_back(i);
                A.values.push_back(1.0);
                if (d == 2) { // twice the same entry
                    A.row_idx.push_back(i);
                    A.values.push_back(0.5);
                }
            }
            if (diag) {
                A.row_idx.push_back(j);
                A.values.push_back(8.0);
            }
            A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
        }
        expect_fast_path_matches(A, MatrixType::RealSymmetricIndefinite);
        // The cleaned matrix takes the already-clean path.
        Info info;
        expect_fast_path_matches(clean_lower_csc(A, info).clean, MatrixType::RealSymmetricIndefinite);
    }
}

// With threads, the keep's copy of a clean input and the permuted pattern's
// memory are made beside the ordering: the keep is the serial one's.
TEST(Symbolic, CopiesOnAThreadGiveTheSerialKeep) {
    const Int m = 130; // 5-point grid, 50440 entries
    CscLower A;
    A.n = m * m;
    A.col_ptr.push_back(0);
    for (Int j = 0; j < A.n; ++j) {
        const auto put = [&A](Int i, double v) {
            A.row_idx.push_back(i);
            A.values.push_back(v);
        };
        put(j, 4.0 + 1e-3 * (j % 7));
        if ((j + 1) % m != 0) put(j + 1, -1.0);
        if (j + m < A.n) put(j + m, -1.0);
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    for (const bool unsorted : {false, true}) {
        // A column's rows out of order: the input is cleaned, not copied.
        if (unsorted) std::swap(A.row_idx[1], A.row_idx[2]);
        Control ctrl;
        ctrl.matrix_type = MatrixType::RealSymmetricPositiveDefinite;
        ctrl.ordering = OrderingMethod::AMD;
        Info i1, i8;
        Solver s1, s8;
        ctrl.num_threads = 1;
        const auto a = s1.analyse(A, ctrl, i1);
        ctrl.num_threads = 8;
        const auto b = s8.analyse(A, ctrl, i8);
        ASSERT_NE(a, nullptr);
        ASSERT_NE(b, nullptr);
        EXPECT_EQ(b->input_clean, !unsorted);
        EXPECT_EQ(b->cleaned.n, A.n);
        expect_same_keep(*a, *b);
    }
}

// A clean input carries no maps of its own (orig_* empty). Its values still
// reach the factorization with the bits of a zero-fill and add, as those of
// an input with maps do: a stored -0.0 becomes 0.0.
TEST(Symbolic, CleanInputValuesMapLikeZeroFillAndAdd) {
    const auto bits = [](const std::vector<double> &v) {
        std::vector<std::uint64_t> b;
        for (const double x : v) b.push_back(smf::bit_cast<std::uint64_t>(x));
        return b;
    };
    for (const bool identity : {false, true}) {
        // Tridiagonal (kept in its order) or a 5-point grid (permuted).
        const Int n = 3600, step = identity ? 1 : 60;
        CscLower A;
        A.n = n;
        A.col_ptr.push_back(0);
        for (Int j = 0; j < n; ++j) {
            const auto put = [&A](Int i, double v) {
                A.row_idx.push_back(i);
                A.values.push_back(A.values.size() % 7 == 3 ? -0.0 : v);
            };
            put(j, j % 3 == 0 ? -4.5 : 4.0);
            if (j + 1 < n && (identity || (j + 1) % step != 0)) put(j + 1, -1.0);
            if (!identity && j + step < n) put(j + step, -1.0);
            A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
        }
        Control ctrl;
        ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
        Info info;
        Solver solver;
        const auto ak = solver.analyse(A, ctrl, info);
        ASSERT_NE(ak, nullptr);
        ASSERT_TRUE(ak->input_clean);
        ASSERT_TRUE(ak->orig_to_clean_idx.empty());
        ASSERT_EQ(ak->orig_to_perm_idx.empty(), identity);
        const std::size_t nnz = A.values.size();
        std::vector<double> clean(nnz, 0.0), perm(nnz, 0.0);
        for (std::size_t k = 0; k < nnz; ++k) {
            clean[k] += A.values[k];
            perm[identity ? k : static_cast<std::size_t>(ak->orig_to_perm_idx[k])] += A.values[k];
        }
        ASSERT_NE(bits(clean), bits(A.values)) << "premise: the input stores -0.0";
        for (const bool original : {true, false})
            for (const int threads : {1, 3}) {
                const FactorValues v{A.values.data(), nnz, original};
                NumericWorkspace ws;
                double m = 0.0;
                ASSERT_EQ(map_values_to_permuted(*ak, v, ws, false, &m, false, threads), ErrorCode::Success);
                EXPECT_EQ(bits(ws.perm_values), bits(perm)) << "identity " << identity;
                EXPECT_EQ(m, 4.5);
                ASSERT_EQ(map_values_to_permuted(*ak, v, ws, true, &m, false, threads), ErrorCode::Success);
                EXPECT_EQ(bits(ws.perm_values), bits(perm)) << "identity " << identity;
                EXPECT_EQ(bits(ws.clean_values), bits(clean)) << "identity " << identity;
                ASSERT_EQ(map_values_to_permuted(*ak, v, ws, true, &m, true, threads), ErrorCode::Success);
                EXPECT_EQ(bits(ws.clean_values), bits(clean)) << "identity " << identity;
            }
    }
}

TEST(Symbolic, CheckInputFalseOnCleanInput) {
    std::vector<std::pair<std::string, CscLower>> mats;
    for (const char *name : kA1Cases) {
        CscLower A;
        ASSERT_TRUE(load_optim20(name, A)) << "fixture " << name << " missing";
        mats.emplace_back(name, std::move(A));
    }
    mats.emplace_back("random_spd seed 7", random_spd(3000, 7));
    for (const auto &[name, A] : mats) {
        SCOPED_TRACE(name);
        Control on;
        on.matrix_type = a1_type(name);
        Control off = on;
        off.check_input = false;
        Info info_on, info_off;
        Solver s_on, s_off;
        auto k_on = s_on.analyse(A, on, info_on);
        auto k_off = s_off.analyse(A, off, info_off);
        ASSERT_NE(k_on, nullptr);
        ASSERT_NE(k_off, nullptr);
        EXPECT_TRUE(k_on->input_clean);
        expect_same_keep(*k_on, *k_off);
        EXPECT_EQ(info_on.matrix_missing_diag, info_off.matrix_missing_diag);
        EXPECT_EQ(info_on.matrix_duplicates, info_off.matrix_duplicates);
        EXPECT_EQ(info_on.matrix_out_of_range, info_off.matrix_out_of_range);
        EXPECT_EQ(info_on.predicted_factor_entries, info_off.predicted_factor_entries);
        EXPECT_EQ(info_on.predicted_flops, info_off.predicted_flops);
    }
}

// Unsorted input is not clean, and the analysis says so (a caller must not
// re-analyse it with check_input = false).
TEST(Symbolic, InputCleanFlagFalseOnUnsortedInput) {
    CscLower A;
    A.n = 3;
    A.col_ptr = {0, 3, 4, 5};
    A.row_idx = {0, 2, 1, 1, 2};
    A.values = {4, 1, 1, 4, 4};
    Control ctrl;
    Info info;
    Solver solver;
    auto ak = solver.analyse(A, ctrl, info);
    ASSERT_NE(ak, nullptr);
    EXPECT_FALSE(ak->input_clean);
}

} // namespace smf
