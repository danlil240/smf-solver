// A scaled factorization prepares its values (S A S, permuted, max |S A S|)
// in one pass (factor_indef); the result must be bitwise the factorization
// of the pre-scaled values with no scaling: every supernode's L and D, the
// inertia and the delays, on KKTs that delay (threshold pivoting) and that
// do not, through both value layouts (the matrix analysed, and new values
// of its pattern).
#include "kkt_test_matrices.hpp"
#include "smf/control.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/info.hpp"
#include "smf/solver.hpp"
#include "smf/workspace.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <vector>

using namespace smf;

namespace {

struct Factored {
    FactorStatus status = FactorStatus::Success;
    int pos = 0, neg = 0, zero = 0, delays = 0;
    std::vector<std::vector<double>> nodes;  // each supernode's stored L columns with D
};

Factored factor(const Solver &s, const AnalysisKeep &ak, const std::vector<double> &values,
                const Control &ctrl) {
    FactorKeep fk;
    NumericWorkspace ws;
    Info i;
    Factored r;
    r.status = s.factor(ak, std::span<const double>(values), ctrl, i, fk, ws);
    r.pos = i.num_positive;
    r.neg = i.num_negative;
    r.zero = i.num_zero;
    r.delays = i.delayed_pivots;
    std::map<LongInt, const SolveStep *> by_offset;
    for (const SolveStep &st : fk.solve_steps)
        if (st.p > 0) by_offset[st.factor_offset] = &st;
    r.nodes.resize(fk.pivot_types.size());
    for (std::size_t sn = 0; sn < fk.pivot_types.size(); ++sn) {
        const auto it = by_offset.find(fk.factor_col_ptr[sn]);
        if (fk.pivot_types[sn].empty() || it == by_offset.end()) continue;
        const auto vb = fk.factor_values.begin() + static_cast<std::ptrdiff_t>(it->second->factor_offset);
        r.nodes[sn].assign(vb, vb + static_cast<std::ptrdiff_t>(it->second->f) * it->second->p);
    }
    return r;
}

// S A S of the cleaned lower values, as factor_indef forms it:
// a_ij * (s_i * s_j).
std::vector<double> prescaled(const CscLower &A, const std::vector<double> &s) {
    std::vector<double> v = A.values;
    for (Int j = 0; j < A.n; ++j)
        for (Int p = A.col_ptr[static_cast<std::size_t>(j)]; p < A.col_ptr[static_cast<std::size_t>(j) + 1]; ++p) {
            const std::size_t sp = static_cast<std::size_t>(p);
            v[sp] = A.values[sp] * (s[static_cast<std::size_t>(A.row_idx[sp])] * s[static_cast<std::size_t>(j)]);
        }
    return v;
}

void expect_same(const Factored &a, const Factored &b) {
    EXPECT_EQ(a.status, b.status);
    EXPECT_EQ(a.pos, b.pos);
    EXPECT_EQ(a.neg, b.neg);
    EXPECT_EQ(a.zero, b.zero);
    EXPECT_EQ(a.delays, b.delays);
    ASSERT_EQ(a.nodes.size(), b.nodes.size());
    int bad = 0;
    for (std::size_t sn = 0; sn < a.nodes.size(); ++sn) {
        const auto &x = a.nodes[sn], &y = b.nodes[sn];
        if (x.size() != y.size() || (!x.empty() && std::memcmp(x.data(), y.data(), x.size() * sizeof(double)) != 0))
            ++bad;
    }
    EXPECT_EQ(bad, 0) << "supernodes whose factor differs";
}

void run(double spread, double pivot_u, const char *name) {
    // Pattern and values from cascade_kkt; a second value set of the same
    // pattern (another seed of the scaling) exercises new values.
    const CscLower A = cascade_kkt(40, 400, 2.5, spread);
    const CscLower B = cascade_kkt(40, 400, 2.5, spread, -0.1, 11);
    std::vector<double> s(static_cast<std::size_t>(A.n));
    for (std::size_t i = 0; i < s.size(); ++i) s[i] = std::ldexp(1.0 + 0.37 * static_cast<double>(i % 7), -static_cast<int>(i % 5));
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.pivot_u = pivot_u;
    ctrl.scale_on_delay_ratio = -1.0;
    Solver solver;
    Control an = ctrl;
    an.scaling = ScalingMethod::None;
    Info ia;
    auto ak = solver.analyse(A, an, ia);
    ASSERT_NE(ak.get(), nullptr);
    Control scaled = ctrl;
    scaled.scaling = ScalingMethod::UserSupplied;
    scaled.user_scale = s.data();
    Control plain = ctrl;
    plain.scaling = ScalingMethod::None;
    for (const CscLower *M : {&A, &B}) {
        SCOPED_TRACE(M == &A ? "analysed values" : "new values");
        const Factored fs = factor(solver, *ak, M->values, scaled);
        const Factored fp = factor(solver, *ak, prescaled(*M, s), plain);
        std::printf("[ScaledValuePrep] %s: %d delays, inertia %d/%d/%d\n", name, fs.delays, fs.pos, fs.neg, fs.zero);
        expect_same(fs, fp);
    }
}

} // namespace

TEST(ScaledValuePrep, ThresholdDelaying) { run(1.5, 0.01, "threshold, delaying"); }
TEST(ScaledValuePrep, IpoptPivotTolerance) { run(0.0, 1e-8, "u = 1e-8, no delays"); }

// Control::parallel_value_prep: mapping the values to the permuted pattern and
// scaling them run over ranges on the factorization's pool. Every value is
// computed exactly as by the serial pass and lands in exactly one slot, so the
// prepared arrays, the scaling and the factorization are bit-for-bit those of
// one thread.
namespace {
CscLower grid_indefinite(int m) {  // 5-point stencil with a sign-alternating diagonal
    CscLower A;
    A.n = m * m;
    A.col_ptr.push_back(0);
    for (int j = 0; j < A.n; ++j) {
        A.row_idx.push_back(j);
        A.values.push_back((j % 3 == 0) ? -4.5 : 4.0 + 0.001 * (j % 17));
        if ((j % m) + 1 < m) {
            A.row_idx.push_back(j + 1);
            A.values.push_back(-1.0 - 0.01 * (j % 5));
        }
        if (j + m < A.n) {
            A.row_idx.push_back(j + m);
            A.values.push_back(-1.0 + 0.02 * (j % 7));
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

struct Prepared {
    std::vector<double> perm, clean, scale, x;
    int neg = 0;
};

Prepared prepare(const CscLower &A, ScalingMethod scaling, bool original_layout, int threads) {
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    ctrl.scaling = scaling;
    ctrl.num_threads = threads;
    ctrl.auto_threads = false;
    ctrl.parallel_value_prep = threads > 1;
    ctrl.parallel_value_prep_min_entries = 0;
    Solver s;
    Info info;
    auto ak = s.analyse(A, ctrl, info);
    EXPECT_NE(ak.get(), nullptr);
    FactorKeep fk;
    NumericWorkspace ws;
    const FactorStatus st = original_layout
                                ? s.factor(*ak, std::span<const double>(A.values), ctrl, info, fk, ws)
                                : s.factor(*ak, A, ctrl, info, fk, ws);
    EXPECT_EQ(st, FactorStatus::Success);
    Prepared p;
    p.perm = ws.perm_values;
    p.clean = ws.clean_values;
    p.scale = fk.scale;
    p.neg = info.num_negative;
    p.x.assign(static_cast<std::size_t>(A.n), 1.0);
    SolveWorkspace sws;
    EXPECT_EQ(s.solve(fk, ctrl, info, p.x.data(), static_cast<int>(A.n), 1, sws), 0);
    return p;
}

bool same_bits(const std::vector<double> &a, const std::vector<double> &b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}
}  // namespace

TEST(ScaledValuePrep, ParallelPrepBitwiseEqualsSerial) {
    const CscLower mats[] = {opf_like_kkt(3000, 1200, 1), grid_indefinite(370)};
    for (const CscLower &A : mats) {
        for (const ScalingMethod sc : {ScalingMethod::Matching, ScalingMethod::None}) {
            for (const bool orig : {false, true}) {
                const Prepared one = prepare(A, sc, orig, 1);
                for (const int t : {2, 8}) {
                    const Prepared par = prepare(A, sc, orig, t);
                    const std::string what = "n " + std::to_string(A.n) + " scaling " +
                                             std::to_string(static_cast<int>(sc)) + " orig " +
                                             std::to_string(orig) + " threads " + std::to_string(t);
                    EXPECT_TRUE(same_bits(one.perm, par.perm)) << what;
                    EXPECT_TRUE(same_bits(one.clean, par.clean)) << what;
                    EXPECT_TRUE(same_bits(one.scale, par.scale)) << what;
                    EXPECT_EQ(one.neg, par.neg) << what;
                }
            }
        }
    }
}

// map_values_to_permuted against a plain zero-fill and add through the
// analysis' maps, bit for bit: a clean pattern (one entry per slot, stored in
// the pass that checks the values), one with entries out of range and one with
// duplicates (which must be summed).
TEST(ScaledValuePrep, MapEqualsZeroFillAndAdd) {
    const CscLower clean = grid_indefinite(60);
    CscLower dropped = clean, summed = clean, both = clean;
    const auto insert = [](CscLower &A, Int j, Int row, double v) {
        const auto at = A.col_ptr[static_cast<std::size_t>(j) + 1];
        A.row_idx.insert(A.row_idx.begin() + at, row);
        A.values.insert(A.values.begin() + at, v);
        for (std::size_t c = static_cast<std::size_t>(j) + 1; c < A.col_ptr.size(); ++c) ++A.col_ptr[c];
    };
    insert(dropped, 100, 3, 9.0);
    insert(summed, 100, 100, 0.1);
    insert(both, 100, 100, 0.1);
    insert(both, 200, 3, 9.0);
    for (CscLower A : {clean, dropped, summed, both}) {
        for (std::size_t k = 0; k < A.values.size(); k += 7) A.values[k] = -0.0;
        Control ctrl;
        ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
        Solver s;
        Info info;
        auto ak = s.analyse(A, ctrl, info);
        ASSERT_NE(ak.get(), nullptr);
        ASSERT_FALSE(ak->orig_to_perm_idx.empty()) << "premise: a permuted pattern";
        double vmax = 0.0;
        for (const double v : A.values) vmax = std::max(vmax, std::abs(v));
        const std::size_t slots = ak->cleaned.row_idx.size();
        std::vector<double> perm(slots, 0.0), cleaned(slots, 0.0), from_clean(slots, 0.0);
        // A clean input has no maps of its own: its entries are the cleaned ones.
        const bool mapped = !ak->orig_to_clean_idx.empty();
        for (std::size_t k = 0; k < A.values.size(); ++k) {
            const Int c = mapped ? ak->orig_to_clean_idx[k] : static_cast<Int>(k);
            if (c < 0) continue;
            cleaned[static_cast<std::size_t>(c)] += A.values[k];
            const Int slot = mapped ? ak->orig_to_perm_direct[k] : ak->orig_to_perm_idx[k];
            perm[static_cast<std::size_t>(slot)] += A.values[k];
        }
        for (std::size_t k = 0; k < slots; ++k)
            from_clean[static_cast<std::size_t>(ak->orig_to_perm_idx[k])] += cleaned[k];
        for (const int threads : {1, 3}) {
            NumericWorkspace ws;
            ws.perm_values.assign(slots, 5.0);
            ws.clean_values.assign(slots, 5.0);
            double m = -1.0;
            const FactorValues orig{A.values.data(), A.values.size(), true};
            ASSERT_EQ(map_values_to_permuted(*ak, orig, ws, false, &m, false, threads), ErrorCode::Success);
            EXPECT_TRUE(same_bits(perm, ws.perm_values));
            EXPECT_EQ(m, vmax);
            ASSERT_EQ(map_values_to_permuted(*ak, orig, ws, true, &m, true, threads), ErrorCode::Success);
            EXPECT_TRUE(same_bits(cleaned, ws.clean_values));
            EXPECT_EQ(m, vmax);
            const FactorValues cl{cleaned.data(), cleaned.size(), false};
            ASSERT_EQ(map_values_to_permuted(*ak, cl, ws, false, &m, false, threads), ErrorCode::Success);
            EXPECT_TRUE(same_bits(from_clean, ws.perm_values));
            ws.clean_values.assign(slots, 5.0);
            ASSERT_EQ(map_values_to_permuted(*ak, cl, ws, true, &m, true, threads), ErrorCode::Success);
            EXPECT_TRUE(same_bits(cleaned, ws.clean_values));
        }
    }
}

// NaN and infinities are rejected wherever they stand (vector lanes, the
// scalar tail); the largest finite value is not.
TEST(ScaledValuePrep, MapRejectsNonFiniteAnywhere) {
    const CscLower A = grid_indefinite(8);
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    Solver s;
    Info info;
    auto ak = s.analyse(A, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    NumericWorkspace ws;
    for (std::size_t k = 0; k < A.values.size(); ++k) {
        for (const double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                                 -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::max()}) {
            std::vector<double> v = A.values;
            v[k] = bad;
            double m = 0.0;
            const ErrorCode want =
                bad == -std::numeric_limits<double>::max() ? ErrorCode::Success : ErrorCode::IllegalValue;
            EXPECT_EQ(map_values_to_permuted(*ak, FactorValues{v.data(), v.size(), true}, ws, false, &m), want) << k;
            if (want == ErrorCode::Success) {
                EXPECT_EQ(m, std::numeric_limits<double>::max());
            }
        }
    }
}
