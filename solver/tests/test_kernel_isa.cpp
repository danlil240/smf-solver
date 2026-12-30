// The kernels chosen at run time (kernel_isa.hpp): a library for every x86-64 processor holds them for its baseline
// and for AVX2. Both give the same factor.

#include "kernel_isa.hpp"
#include "kkt_test_matrices.hpp"
#include "smf/solver.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace smf;

namespace {

// Uses the kernels of one instruction set while it lives.
class Kernels {
  public:
    explicit Kernels(std::string_view name) : there_(use_kernel_isa(name)) {}
    ~Kernels() { use_kernel_isa(""); }
    Kernels(const Kernels &) = delete;
    Kernels &operator=(const Kernels &) = delete;
    bool there() const { return there_; }

  private:
    bool there_;
};

// True for a library with both versions on a processor that runs both.
bool can_choose() { return Kernels("baseline").there() && Kernels("avx2").there(); }

// Equal values; zeros of either sign are equal, and so are NaNs.
bool same(double a, double b) { return a == b || (std::isnan(a) && std::isnan(b)); }

std::vector<double> random_front(int f, int kind, std::mt19937 &rng) {
    std::uniform_real_distribution<double> u(-1.0, 1.0), p(0.0, 1.0);
    std::vector<double> a(static_cast<std::size_t>(f) * static_cast<std::size_t>(f), 0.0);
    for (int j = 0; j < f; ++j)
        for (int i = j; i < f; ++i) {
            double v = u(rng);
            if (kind == 1 && p(rng) < (i == j ? 0.4 : 0.6)) v = 0.0;                  // 2x2 pivots, delays
            if (kind == 2) v *= std::pow(10.0, 12.0 * p(rng) - 6.0);                  // a wide range
            if (kind == 3) v = i == j ? 2.0 * f + p(rng) : v;                         // positive definite
            a[static_cast<std::size_t>(j) * static_cast<std::size_t>(f) + static_cast<std::size_t>(i)] = v;
        }
    return a;
}

struct Result {
    LdltKernelResult r;
    std::vector<double> front; // lower triangle, by columns
    std::vector<Int> rows;
    std::vector<int8_t> tags;
};

// One front with the kernels in use: 0 the general one, 1 the one of small fronts, 2 LAPACK's Cholesky.
Result factor(const std::vector<double> &a, int f, int eligible, int kernel, const LdltKernelParams &prm) {
    const int ld = kernel == 1 ? small_front_ld(f) : f;
    const auto n = static_cast<std::size_t>(f), s = static_cast<std::size_t>(ld);
    alignas(32) double small[kSmallFrontMax * kSmallFrontMax] = {};
    std::vector<double> large(kernel == 1 ? 0 : a.size());
    double *const F = kernel == 1 ? small : large.data();
    for (std::size_t j = 0; j < n; ++j) std::copy_n(a.data() + j * n, n, F + j * s);
    Result x{{}, {}, std::vector<Int>(n), std::vector<int8_t>(n, 0)};
    std::iota(x.rows.begin(), x.rows.end(), Int{0});
    std::vector<double> work(ldlt_schur_work_size(f, eligible, prm));
    x.r = kernel == 1   ? ldlt_factor_small_front(F, ld, f, eligible, x.rows.data(), prm, x.tags.data())
          : kernel == 2 ? posdef_factor_front_lapack(F, f, eligible, x.tags.data())
                        : ldlt_factor_front(F, f, eligible, x.rows.data(), prm, x.tags.data(), work.data(), 0, work.size());
    if (kernel != 2)
        ldlt_collect_zero_columns(F, ld, f, x.r.num_accepted, eligible, x.rows.data(), prm.eff_small);
    for (std::size_t j = 0; j < n; ++j) x.front.insert(x.front.end(), F + j * s + j, F + j * s + n);
    return x;
}

// Every front in the order of the solve: its rows, L (what lies above the diagonal is scratch space of the kernels)
// and D^-1. The place of a front in the arrays depends on the thread that factored it.
std::vector<std::vector<double>> fronts_of(const FactorKeep &fk) {
    std::vector<std::vector<double>> fronts;
    for (std::size_t k = 0; k < fk.solve_steps.size(); ++k) {
        const SolveStep &st = fk.solve_steps[k];
        const Int *rows = fk.solve_row_indices.data() + st.row_offset;
        std::vector<double> v(rows, rows + st.f);
        for (std::ptrdiff_t j = 0; j < st.p; ++j) {
            const double *column = fk.factor_values.data() + st.factor_offset + j * st.f;
            v.insert(v.end(), column + j, column + st.f);
        }
        const double *d = fk.dinv.data() + 3 * fk.dinv_offset[k];
        v.insert(v.end(), d, d + 3 * static_cast<std::ptrdiff_t>(st.p));
        fronts.push_back(std::move(v));
    }
    return fronts;
}

} // namespace

TEST(KernelIsa, Choice) {
    const std::string chosen = kernel_isa();
    EXPECT_TRUE(chosen == "avx2" || chosen == "baseline") << chosen;
    EXPECT_EQ(avx2_kernels(), chosen == "avx2");
    const char *env = std::getenv("SMF_KERNEL_ISA");
    if (can_choose()) EXPECT_EQ(chosen, env != nullptr && std::string_view(env) == "baseline" ? "baseline" : "avx2");
    EXPECT_FALSE(use_kernel_isa("avx1024"));
    EXPECT_EQ(kernel_isa(), chosen);
    for (const char *name : {"baseline", "avx2"})
        if (const Kernels k(name); k.there()) EXPECT_EQ(std::string(kernel_isa()), name);
    EXPECT_EQ(kernel_isa(), chosen);
}

// Sizes on both sides of the limits: small fronts, unblocked and blocked ones.
TEST(KernelIsa, FrontsAreEqual) {
    if (!can_choose()) GTEST_SKIP() << "one version only";
    std::mt19937 rng(5);
    int delayed = 0, blocks = 0;
    for (int t = 0; t < 600; ++t) {
        const int f = t < 400 ? 1 + t % kSmallFrontMax : 33 + static_cast<int>(rng() % 160);
        const int eligible = 1 + static_cast<int>(rng() % static_cast<unsigned>(f)), kind = t % 4;
        const std::vector<double> a = random_front(f, kind, rng);
        LdltKernelParams prm;
        prm.u = t % 3 == 0 ? 0.01 : 1e-8;
        prm.posdef = kind == 3 && t % 8 == 3;
        for (int kernel = 0; kernel < 3; ++kernel) {
            if ((kernel == 1 && f > kSmallFrontMax) || (kernel == 2 && kind != 3)) continue;
            SCOPED_TRACE("front " + std::to_string(t) + ", f " + std::to_string(f) + ", eligible " +
                         std::to_string(eligible) + ", kernel " + std::to_string(kernel));
            Result x[2];
            for (int v = 0; v < 2; ++v) {
                const Kernels k(v == 0 ? "baseline" : "avx2");
                x[v] = factor(a, f, eligible, kernel, prm);
            }
            ASSERT_EQ(x[0].r.num_accepted, x[1].r.num_accepted);
            ASSERT_EQ(x[0].r.inertia.positive, x[1].r.inertia.positive);
            ASSERT_EQ(x[0].r.inertia.negative, x[1].r.inertia.negative);
            ASSERT_EQ(x[0].r.inertia.zero, x[1].r.inertia.zero);
            ASSERT_EQ(x[0].r.flops, x[1].r.flops);
            ASSERT_EQ(x[0].rows, x[1].rows);
            const auto p = static_cast<std::ptrdiff_t>(x[0].r.num_accepted);
            ASSERT_TRUE(std::equal(x[0].tags.begin(), x[0].tags.begin() + p, x[1].tags.begin()));
            for (std::size_t i = 0; i < x[0].front.size(); ++i)
                ASSERT_TRUE(same(x[0].front[i], x[1].front[i])) << i << ": " << x[0].front[i] << " " << x[1].front[i];
            delayed += p < eligible;
            blocks += static_cast<int>(std::count(x[0].tags.begin(), x[0].tags.begin() + p, int8_t{2}));
        }
    }
    EXPECT_GT(delayed, 50);
    EXPECT_GT(blocks, 500);
}

// The whole solver: equal factors, and a good solution from either version's solve.
TEST(KernelIsa, SolverGivesEqualFactors) {
    if (!can_choose()) GTEST_SKIP() << "one version only";
    const CscLower matrices[] = {opf_like_kkt(6000, 2400, 3), cascade_kkt(60, 200, 2.5, 1.5)};
    for (const int threads : {1, 8})
        for (const CscLower &A : matrices) {
            SCOPED_TRACE(std::to_string(threads) + " threads, n " + std::to_string(A.n));
            std::vector<std::vector<double>> factors[2];
            for (int v = 0; v < 2; ++v) {
                const Kernels k(v == 0 ? "baseline" : "avx2");
                Control c;
                c.matrix_type = MatrixType::RealSymmetricIndefinite;
                c.num_threads = threads;
                c.deterministic = true;
                Solver s;
                Info info;
                const auto keep = s.analyse(A, c, info);
                ASSERT_NE(keep.get(), nullptr);
                FactorKeep fk;
                NumericWorkspace ws;
                ASSERT_EQ(s.factor(*keep, A, c, info, fk, ws), FactorStatus::Success);
                ASSERT_EQ(fk.dinv_offset.size(), fk.solve_steps.size());
                factors[v] = fronts_of(fk);
                const auto n = static_cast<std::size_t>(A.n);
                std::vector<double> x(n, 1.0), r(n, 1.0), size(n, 1.0);
                SolveWorkspace sws;
                ASSERT_EQ(s.solve(fk, c, info, x.data(), static_cast<int>(A.n), 1, sws), 0);
                for (std::size_t j = 0; j < n; ++j)
                    for (auto q = A.col_ptr[j]; q < A.col_ptr[j + 1]; ++q) {
                        const auto i = static_cast<std::size_t>(A.row_idx[static_cast<std::size_t>(q)]);
                        const double a = A.values[static_cast<std::size_t>(q)];
                        r[i] -= a * x[j];
                        size[i] += std::abs(a * x[j]);
                        if (i != j) {
                            r[j] -= a * x[i];
                            size[j] += std::abs(a * x[i]);
                        }
                    }
                double worst = 0.0;
                for (std::size_t i = 0; i < n; ++i) worst = std::max(worst, std::abs(r[i]) / size[i]);
                EXPECT_LT(worst, 1e-9) << kernel_isa();
            }
            ASSERT_EQ(factors[0].size(), factors[1].size());
            for (std::size_t k = 0; k < factors[0].size(); ++k) {
                const std::vector<double> &a = factors[0][k], &b = factors[1][k];
                ASSERT_EQ(a.size(), b.size()) << "front " << k;
                for (std::size_t i = 0; i < a.size(); ++i)
                    ASSERT_TRUE(same(a[i], b[i])) << "front " << k << " of " << factors[0].size() << ", value " << i
                                                  << " of " << a.size() << ": " << a[i] << " " << b[i];
            }
        }
}
