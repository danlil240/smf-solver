#include "smf/dense_indef.hpp"
#include "smf/blas_thread_guard.hpp"
#include "smf/ldlt_kernel.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace smf;

TEST(LDLT, SPD2x2) {
    // A = [[4,2],[2,3]], SPD, expect 1x1 pivots, inertia (2,0,0)
    double A[4]={4,2, 2,3}; // col-major
    std::vector<Pivot> piv; InertiaCounts in;
    auto s=dense_ldlt_indef(A,2,2,0.01,1e-20,piv,in);
    EXPECT_EQ(s,FactorStatus::Success);
    EXPECT_EQ(in.positive,2); EXPECT_EQ(in.negative,0); EXPECT_EQ(in.zero,0);
}
TEST(LDLT, Indefinite3x3) {
    // A = [[2,1,0],[1,0,1],[0,1,2]] col-major lower: A[0]=2,A[1]=1,A[2]=0,A[3]=0,A[4]=0,A[5]=1,A[6]=0,A[7]=0,A[8]=2
    // lower col-major: col0=[2,1,0], col1=[_,0,1], col2=[_,_,2]
    double A[9]={2,1,0, 0,0,1, 0,0,2};
    std::vector<Pivot> piv; InertiaCounts in;
    dense_ldlt_indef(A,3,3,0.01,1e-20,piv,in);
    // Should produce pivots without crashing; total inertia sums to 3
    EXPECT_EQ(in.positive+in.negative+in.zero, 3);
    // Matrix det = 2*(0*2-1)-1*(1*2-0) = -2-2 = -4 < 0, so 1 neg 2 pos or vice versa
    // Actual: eigenvalues of [[2,1,0],[1,0,1],[0,1,2]]: sum=4>0, so at least 1 pos
    EXPECT_GE(in.positive,1);
}
TEST(LDLT, NearSingular) {
    double A[4]={1e-25,0,0,1.0};
    std::vector<Pivot> piv; InertiaCounts in;
    // Should not crash; singular status expected since |A[0,0]| < small=1e-20
    EXPECT_NO_THROW(dense_ldlt_indef(A,2,2,0.1,1e-20,piv,in));
}
TEST(LDLT, AllNegative2x2) {
    double A[4]={-4,-2, -2,-3};
    std::vector<Pivot> piv; InertiaCounts in;
    dense_ldlt_indef(A,2,2,0.01,1e-20,piv,in);
    EXPECT_EQ(in.negative,2); EXPECT_EQ(in.positive,0);
}
// Random indefinite front of size f, lower triangle, column-major (ld f).
// kind 0: dense; 1: sparse with zero diagonals (2x2 pivots, delays);
// 2: permuted KKT [[H, J^T], [J, 0]]; 3: entries over 12 orders of magnitude;
// 4: diagonally dominant SPD.
static std::vector<double> small_random_front(int f, int kind, std::mt19937 &rng) {
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    std::uniform_real_distribution<double> P(0.0, 1.0);
    std::vector<double> A(static_cast<std::size_t>(f) * f, 0.0);
    auto at = [&](int i, int j) -> double & { return A[static_cast<std::size_t>(j) * f + i]; };
    if (kind == 2) {
        const int np = std::max(1, (2 * f) / 3);
        std::vector<int> perm(f);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int j = 0; j < f; ++j)
            for (int i = j; i < f; ++i) {
                const int a = std::max(perm[i], perm[j]), b = std::min(perm[i], perm[j]);
                double v = 0.0;
                if (a < np) v = (a == b) ? 1e-3 + P(rng) : (P(rng) < 0.3 ? 0.1 * U(rng) : 0.0);
                else if (b < np) v = P(rng) < 0.5 ? U(rng) : 0.0;
                at(i, j) = v;
            }
        return A;
    }
    for (int j = 0; j < f; ++j)
        for (int i = j; i < f; ++i) {
            double v = U(rng);
            if (kind == 1) {
                if (i == j ? P(rng) < 0.4 : P(rng) < 0.6) v = 0.0;
            } else if (kind == 3) {
                v *= std::pow(10.0, 12.0 * P(rng) - 6.0);
            } else if (kind == 4) {
                v = (i == j) ? 2.0 * f + P(rng) : U(rng);
            }
            at(i, j) = v;
        }
    return A;
}

TEST(LdltDense, SmallFrontKernelsMatchGeneric) {
    std::mt19937 rng(20261027);
    constexpr int kFronts = 1000;
    int fronts_2x2 = 0, fronts_static = 0, fronts_delay = 0;
    long long entries = 0, not_bitwise = 0;
    alignas(32) double buf[kSmallFrontMax * kSmallFrontMax];
    for (int t = 0; t < kFronts; ++t) {
        const int f = 1 + static_cast<int>(rng() % kSmallFrontMax);
        const int num_elig = 1 + static_cast<int>(rng() % f);
        const int kind = t % 5;
        const std::vector<double> A = small_random_front(f, kind, rng);

        LdltKernelParams prm;
        const double us[] = {0.01, 1e-8, 0.1, 0.5};
        prm.u = us[(t / 5) % 4];
        if (kind == 4) {
            prm.posdef = (t % 2) == 0;
        } else if (t % 7 == 3) {
            prm.static_pivot = 1e-6;
            prm.static_zero_stays_zero = (t % 3) == 0;
            if (t % 11 == 5) prm.min_abs_pivot = prm.static_pivot;
        }
        SCOPED_TRACE("front " + std::to_string(t) + " f=" + std::to_string(f) +
                     " elig=" + std::to_string(num_elig) + " kind=" + std::to_string(kind));

        // Generic unblocked kernel, in place with leading dimension f.
        std::vector<double> G = A;
        std::vector<Int> grows(f);
        std::iota(grows.begin(), grows.end(), Int{0});
        std::vector<int8_t> gtags(f, 0);
        std::vector<double> work(ldlt_work_size(f, prm));
        const LdltKernelResult gr =
            ldlt_factor_front(G.data(), f, num_elig, grows.data(), prm, gtags.data(), work.data());

        // Small-front kernel on the padded layout; the upper triangle holds
        // junk it must not read.
        const int ld = small_front_ld(f);
        const int fe = (f + 3) & ~3;
        std::fill(std::begin(buf), std::end(buf), 0.0);
        for (int j = 0; j < f; ++j) {
            for (int i = 0; i < j; ++i) buf[j * ld + i] = 3.25 + i - j;
            for (int i = j; i < f; ++i) buf[j * ld + i] = A[static_cast<std::size_t>(j) * f + i];
            for (int i = f; i < fe; ++i) buf[j * ld + i] = 0.0;
        }
        std::vector<Int> srows(f);
        std::iota(srows.begin(), srows.end(), Int{0});
        std::vector<int8_t> stags(f, 0);
        const LdltKernelResult sr =
            ldlt_factor_small_front(buf, ld, f, num_elig, srows.data(), prm, stags.data());

        ASSERT_EQ(sr.num_accepted, gr.num_accepted);
        ASSERT_EQ(sr.static_pivots, gr.static_pivots);
        ASSERT_EQ(sr.inertia.positive, gr.inertia.positive);
        ASSERT_EQ(sr.inertia.negative, gr.inertia.negative);
        ASSERT_EQ(sr.inertia.zero, gr.inertia.zero);
        ASSERT_EQ(sr.flops, gr.flops);
        const int p = gr.num_accepted;
        for (int c = 0; c < p; ++c) ASSERT_EQ(stags[c], gtags[c]) << "tag " << c;
        for (int i = 0; i < f; ++i) ASSERT_EQ(srows[i], grows[i]) << "row " << i;
        if (std::any_of(gtags.begin(), gtags.begin() + p, [](int8_t g) { return g == 2; })) ++fronts_2x2;
        if (gr.static_pivots > 0) ++fronts_static;
        if (p < num_elig) ++fronts_delay;

        // L and D (columns [0, p)) and the Schur complement: lower triangle.
        for (int j = 0; j < f; ++j)
            for (int i = j; i < f; ++i) {
                const double g = G[static_cast<std::size_t>(j) * f + i];
                const double s = buf[j * ld + i];
                ++entries;
                if (std::memcmp(&g, &s, sizeof(double)) != 0) ++not_bitwise;
                if (std::isfinite(g)) {
                    ASSERT_LE(std::abs(s - g), 1e-14 * std::max(1.0, std::abs(g)))
                        << "entry (" << i << ", " << j << ")";
                } else {
                    ASSERT_EQ(std::isnan(s), std::isnan(g));
                }
            }
        // Padding rows stay zero.
        for (int j = 0; j < f; ++j)
            for (int i = f; i < fe; ++i) ASSERT_EQ(buf[j * ld + i], 0.0);
    }
    std::printf("[ small fronts ] %d fronts: %d with 2x2 pivots, %d static, %d delaying; "
                "%lld of %lld entries not bitwise equal\n",
                kFronts, fronts_2x2, fronts_static, fronts_delay, not_bitwise, entries);
    // Coverage of the pivot paths the kernels share with the generic one.
    EXPECT_GT(fronts_2x2, 50);
    EXPECT_GT(fronts_static, 10);
    EXPECT_GT(fronts_delay, 50);
}

// Factors the 4x4 front A (column-major, lower triangle) with both the
// generic unblocked kernel and the small-front kernel, all columns eligible,
// checks that they agree, and returns the pivot tags.
static std::vector<int8_t> weak_front_tags(const std::vector<double> &A, double u, double search_growth) {
    constexpr int f = 4;
    LdltKernelParams prm;
    prm.u = u;
    prm.pivot_search_growth = search_growth;
    std::vector<double> G = A;
    std::vector<Int> grows(f);
    std::iota(grows.begin(), grows.end(), Int{0});
    std::vector<int8_t> gtags(f, 0);
    std::vector<double> work(ldlt_work_size(f, prm));
    const LdltKernelResult gr = ldlt_factor_front(G.data(), f, f, grows.data(), prm, gtags.data(), work.data());
    EXPECT_EQ(gr.num_accepted, f);

    alignas(32) double buf[kSmallFrontMax * kSmallFrontMax] = {};
    const int ld = small_front_ld(f);
    for (int j = 0; j < f; ++j)
        for (int i = j; i < f; ++i) buf[j * ld + i] = A[static_cast<std::size_t>(j) * f + i];
    std::vector<Int> srows(f);
    std::iota(srows.begin(), srows.end(), Int{0});
    std::vector<int8_t> stags(f, 0);
    const LdltKernelResult sr = ldlt_factor_small_front(buf, ld, f, f, srows.data(), prm, stags.data());
    EXPECT_EQ(sr.num_accepted, gr.num_accepted);
    EXPECT_EQ(sr.inertia.negative, gr.inertia.negative);
    EXPECT_EQ(stags, gtags) << "small-front and generic kernels disagree";
    EXPECT_EQ(srows, grows);
    return gtags;
}

// A front whose column 0 has a tiny diagonal d00 against a unit coupling to
// row 1 (its 2x2 partner), small entries elsewhere, and a(2, 1) = a21 in the
// partner's column.
static std::vector<double> weak_front(double d00, double a21) {
    constexpr int f = 4;
    std::vector<double> A(f * f, 0.0);
    const auto at = [&](int i, int j) -> double & { return A[static_cast<std::size_t>(j) * f + i]; };
    at(0, 0) = d00;
    at(1, 0) = 1.0;
    at(2, 0) = 0.1;
    at(3, 0) = 0.05;
    at(1, 1) = 1e-3;
    at(2, 1) = a21;
    at(3, 1) = 0.1;
    at(2, 2) = 4.0;
    at(3, 2) = 0.3;
    at(3, 3) = -5.0;
    return A;
}

// select_pivot's weak 1x1 rule: at IPOPT's u = 1e-8, a 1x1 that passes the
// threshold test with |d| below 1e-6 of its column maximum gives way to the
// 2x2 with its partner when the 2x2's growth bound is smaller. Cases (a) and
// (c) hold with the search for a pivot of less growth as well; in (b) that
// search finds a better pivot than either.
TEST(LdltDense, WeakOneByOneGivesWayToStableTwoByTwo) {
    // (a) |a00| = 5e-8 of its column (1x1 growth 2e7) and a well-conditioned
    // 2x2 (0, 1) with growth bound 0.2: the 2x2 is taken.
    for (double growth : {0.0, 100.0}) {
        SCOPED_TRACE("(a) weak 1x1, stable 2x2, search growth " + std::to_string(growth));
        const std::vector<int8_t> t = weak_front_tags(weak_front(5e-8, 0.2), 1e-8, growth);
        EXPECT_EQ(t[0], 2);
        EXPECT_EQ(t[1], -1);
    }
    // (b) The same weak 1x1, but a(2, 1) = 3e7 gives the 2x2 a growth bound
    // of 3e7 (still within 1/u), larger than the 1x1's 2e7: the 1x1 stays.
    {
        SCOPED_TRACE("(b) weak 1x1, 2x2 with larger growth");
        const std::vector<int8_t> t = weak_front_tags(weak_front(5e-8, 3e7), 1e-8, 0.0);
        EXPECT_EQ(t[0], 1);
    }
    // (c) u = 0.01 (and u = 1e-8 with a 1x1 that is not weak, ratio 0.05):
    // the rule never fires and the 1x1 on column 0 is taken as before.
    for (double u : {0.01, 1e-8}) {
        SCOPED_TRACE("(c) not weak, u = " + std::to_string(u));
        for (double growth : {0.0, 100.0}) EXPECT_EQ(weak_front_tags(weak_front(0.05, 0.2), u, growth)[0], 1);
    }
    // At u = 0.01 the weak diagonal of (a) fails the 1x1 test outright: the
    // 2x2, as before the rule.
    {
        SCOPED_TRACE("(c) u = 0.01, failing 1x1");
        const std::vector<int8_t> t = weak_front_tags(weak_front(5e-8, 0.2), 0.01, 100.0);
        EXPECT_EQ(t[0], 2);
        EXPECT_EQ(t[1], -1);
    }
}

// Largest |l_ij| that the kernels leave on a front (column-major, lower
// triangle, the first num_elig columns eligible), with every eligible column
// accepted. Generic and small-front kernel must agree on it.
static double largest_multiplier(const std::vector<double> &A, int f, int num_elig, const LdltKernelParams &prm) {
    std::vector<double> G = A;
    std::vector<Int> rows(f);
    std::iota(rows.begin(), rows.end(), Int{0});
    std::vector<int8_t> tags(f, 0);
    std::vector<double> work(ldlt_work_size(f, prm));
    const LdltKernelResult gr = ldlt_factor_front(G.data(), f, num_elig, rows.data(), prm, tags.data(), work.data());
    EXPECT_EQ(gr.num_accepted, num_elig);

    alignas(32) double buf[kSmallFrontMax * kSmallFrontMax] = {};
    const int ld = small_front_ld(f);
    for (int j = 0; j < f; ++j)
        for (int i = j; i < f; ++i) buf[j * ld + i] = A[static_cast<std::size_t>(j) * f + i];
    std::vector<Int> srows(f);
    std::iota(srows.begin(), srows.end(), Int{0});
    std::vector<int8_t> stags(f, 0);
    ldlt_factor_small_front(buf, ld, f, num_elig, srows.data(), prm, stags.data());
    EXPECT_EQ(stags, tags) << "small-front and generic kernels disagree";
    EXPECT_EQ(srows, rows);

    double lmax = 0.0;
    for (int c = 0; c < gr.num_accepted; ++c)
        for (int i = c + (tags[c] == 2 ? 2 : 1); i < f; ++i)
            lmax = std::max(lmax, std::abs(G[static_cast<std::size_t>(c) * f + i]));
    return lmax;
}

// A front with a 1x1 on column 0 of growth 1e5, within 1/u at IPOPT's
// thresholds, although column 1 is a pivot of growth 0.25 that also repairs
// column 0.
static std::vector<double> weak_1x1_front() {
    return {1e-5, 0.5, 1.0, 0.2, //
            0.0,  2.0, 0.3, 0.1, //
            0.0,  0.0, 4.0, 0.3, //
            0.0,  0.0, 0.0, -5.0};
}

// The same with a 2x2: columns 0 and 1 have zero diagonals and a unit
// coupling, a pivot of growth 1e5 because of a(2, 1); column 2 is a 1x1 of
// growth 1 after which (0, 1) is a clean 2x2.
static std::vector<double> weak_2x2_front() {
    return {0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1e5, 0.5, //
            0.0, 0.0, 1e5, 0.5, //
            0.0, 0.0, 0.0, 1.0};
}

// At a loose threshold, a pivot of large growth must not be taken while a
// much better one is among the candidates.
TEST(LdltDense, WeakPivotGivesWayToABetterOneInTheBlock) {
    for (double u : {1e-6, 1e-8}) {
        SCOPED_TRACE("u = " + std::to_string(u * 1e8) + "e-8");
        LdltKernelParams prm;
        prm.u = u;
        EXPECT_LE(largest_multiplier(weak_1x1_front(), 4, 2, prm), 100.0) << "weak 1x1";
        EXPECT_LE(largest_multiplier(weak_2x2_front(), 4, 3, prm), 100.0) << "weak 2x2";
    }
}

// pivot_search_growth = 0 takes the first pivot that passes the test on u.
TEST(LdltDense, WeakPivotIsTakenWithTheSearchOff) {
    LdltKernelParams prm;
    prm.u = 1e-6;
    prm.pivot_search_growth = 0.0;
    EXPECT_GE(largest_multiplier(weak_1x1_front(), 4, 2, prm), 9e4);
    EXPECT_GE(largest_multiplier(weak_2x2_front(), 4, 3, prm), 9e4);
}

// At u >= 0.01 the test on u already limits the growth to 100: the search
// changes no bit of the factor. At IPOPT's 1e-8 it does.
TEST(LdltDense, PivotSearchChangesNothingAtTheDefaultThreshold) {
    std::mt19937 rng(20261229);
    int changed_at_small_u = 0;
    for (int t = 0; t < 600; ++t) {
        const int f = 2 + static_cast<int>(rng() % 150);
        const int num_elig = 1 + static_cast<int>(rng() % f);
        const std::vector<double> A = small_random_front(f, t % 4, rng);
        const double u = std::vector<double>{0.01, 0.1, 1e-8}[t % 3];
        std::vector<double> F[2];
        std::vector<Int> rows[2];
        int accepted[2];
        for (int on = 0; on < 2; ++on) {
            LdltKernelParams prm;
            prm.u = u;
            prm.pivot_search_growth = on ? 100.0 : 0.0;
            F[on] = A;
            rows[on].resize(f);
            std::iota(rows[on].begin(), rows[on].end(), Int{0});
            std::vector<int8_t> tags(f, 0);
            std::vector<double> work(ldlt_work_size(f, prm));
            accepted[on] =
                ldlt_factor_front(F[on].data(), f, num_elig, rows[on].data(), prm, tags.data(), work.data())
                    .num_accepted;
        }
        const bool same = accepted[0] == accepted[1] && rows[0] == rows[1] &&
                          std::memcmp(F[0].data(), F[1].data(), F[0].size() * sizeof(double)) == 0;
        if (u >= 0.01)
            ASSERT_TRUE(same) << "front " << t << ", u = " << u;
        else if (!same)
            ++changed_at_small_u;
    }
    EXPECT_GT(changed_at_small_u, 20);
}

// Without a better candidate the weak pivot is taken, not delayed.
TEST(LdltDense, WeakPivotIsTakenWhenNothingIsBetter) {
    LdltKernelParams prm;
    prm.u = 1e-6;
    const std::vector<double> A = {1e-5, 1.0, 0.0, 2.0};
    EXPECT_NEAR(largest_multiplier(A, 2, 1, prm), 1e5, 1.0);
}

// P A P^T = L D L^T + S entry by entry, for fronts above the small-front size on
// the unblocked path: its trailing columns take every pivot of the call in one
// pass. Also with columns eliminated by an earlier call (`first`), with more
// pivots than that pass has room for at once (f > 96, blocked path off), and
// with fronts so large that it has no room for a 2x2 pivot (nb = 1).
TEST(LdltDense, UnblockedFrontsReconstruct) {
    std::mt19937 rng(20261230);
    int two_by_twos = 0, delays = 0, continued = 0;
    for (int t = 0; t < 248; ++t) {
        const bool large = t >= 240;
        const int f = large        ? (t % 2 == 0 ? 2600 : 1400)
                      : t % 4 == 3 ? 97 + static_cast<int>(rng() % 60)
                                   : 33 + static_cast<int>(rng() % 63);
        const int e = large ? 4 : 1 + static_cast<int>(rng() % f);
        const std::vector<double> A = small_random_front(f, t % 5, rng);
        const std::size_t sf = static_cast<std::size_t>(f);
        LdltKernelParams prm;
        prm.u = t % 2 == 0 ? 0.01 : 0.1;
        prm.posdef = t % 5 == 4;
        prm.blocked_min_front = 1000;
        if (large) prm.nb = 1;
        SCOPED_TRACE("front " + std::to_string(t) + " f=" + std::to_string(f) + " elig=" + std::to_string(e));

        std::vector<double> F = A;
        std::vector<Int> rows(sf);
        std::iota(rows.begin(), rows.end(), Int{0});
        std::vector<int8_t> tags(sf, 0);
        std::vector<double> work(ldlt_work_size(f, prm));
        int first = 0;
        if (t % 3 == 0 && e > 1) {
            first = ldlt_factor_front(F.data(), f, e / 2, rows.data(), prm, tags.data(), work.data()).num_accepted;
            ++continued;
        }
        const int p = ldlt_factor_front(F.data(), f, e, rows.data(), prm, tags.data(), work.data(), first).num_accepted;
        ASSERT_GE(p, first);
        if (p < e) ++delays;

        // B = P A P^T - L D L^T and the size of its terms, pivot by pivot.
        std::vector<double> B(sf * sf), M(sf * sf);
        for (int j = 0; j < f; ++j)
            for (int i = j; i < f; ++i) {
                const std::size_t r = static_cast<std::size_t>(std::max(rows[i], rows[j]));
                const std::size_t c = static_cast<std::size_t>(std::min(rows[i], rows[j]));
                B[j * sf + i] = A[c * sf + r];
                M[j * sf + i] = std::abs(A[c * sf + r]);
            }
        for (int k = 0; k < p;) {
            const int kind = tags[k];
            ASSERT_TRUE(kind == 1 || kind == 2);
            if (kind == 2) ++two_by_twos;
            const auto l = [&](int i, int c) { return i == c ? 1.0 : (i < k + kind ? 0.0 : F[c * sf + i]); };
            const double d00 = F[k * sf + k], d10 = kind == 2 ? F[k * sf + k + 1] : 0.0;
            const double d11 = kind == 2 ? F[(k + 1) * sf + k + 1] : 0.0;
            for (int j = k; j < f; ++j) {
                const double lj0 = l(j, k), lj1 = kind == 2 ? l(j, k + 1) : 0.0;
                const double x0 = d00 * lj0 + d10 * lj1, x1 = d10 * lj0 + d11 * lj1;
                const double m0 = std::abs(d00 * lj0) + std::abs(d10 * lj1), m1 = std::abs(d10 * lj0) + std::abs(d11 * lj1);
                for (int i = j; i < f; ++i) {
                    const double li0 = l(i, k), li1 = kind == 2 ? l(i, k + 1) : 0.0;
                    B[j * sf + i] -= li0 * x0 + li1 * x1;
                    M[j * sf + i] += std::abs(li0) * m0 + std::abs(li1) * m1;
                }
            }
            k += kind;
        }
        double worst = 0.0;
        for (int j = 0; j < f; ++j)
            for (int i = j; i < f; ++i) {
                const double s = j < p ? 0.0 : F[j * sf + i];
                const double size = M[j * sf + i] + std::abs(s);
                if (size > 0.0) worst = std::max(worst, std::abs(B[j * sf + i] - s) / size);
            }
        ASSERT_LT(worst, 1e-13);
    }
    EXPECT_GT(two_by_twos, 100);
    EXPECT_GT(delays, 5);
    EXPECT_GT(continued, 50);
}

// Column 0 is regular but tiny: its diagonal is below eff_small (1e-20) and no
// elimination can lift it above, so only a 2x2 pivot can take it. That pair
// has a growth of 5e3, and its partner alone is a 1x1 of growth 8. The pair is
// taken all the same: column 0 alone would be left over as a zero pivot
// (kineticBatchReactor_3: one false zero, reported to IPOPT as singular).
TEST(LdltDense, TinyColumnKeepsItsPartner) {
    constexpr int f = 4;
    std::vector<double> A(f * f, 0.0);
    const auto at = [&](int i, int j) -> double & { return A[static_cast<std::size_t>(j) * f + i]; };
    at(0, 0) = -8e-24;
    at(1, 0) = 5e-21;
    at(1, 1) = -1.3e-4;
    at(2, 1) = 1e-3;
    at(2, 2) = 25.0;
    at(3, 3) = -5.0;
    for (double growth : {0.0, 100.0}) {
        SCOPED_TRACE("search growth " + std::to_string(growth));
        const std::vector<int8_t> t = weak_front_tags(A, 1e-8, growth);  // checks that all 4 are taken
        EXPECT_EQ(t[0], 2);
        EXPECT_EQ(t[1], -1);
    }
}

// The blocked kernel's first pass on a KKT-like front whose leading eligible
// columns have no pivot of their own, like the delayed columns a front
// receives: m constraint columns c (zero diagonal) coupled only to variable
// columns at least kFar past them (outside their panel), then nv variable
// columns (an SPD block), then q non-eligible rows. A panel over constraint
// columns stalls and pulls each one's largest partner next to it, and the
// next panel takes those 2x2 pivots. Every eligible column is accepted, the
// inertia is the block's, and the Schur complement of the rows below matches
// a dense reference.
TEST(LdltDense, StalledPanelsPullInPartners) {
    constexpr int m = 40, nv = 120, q = 40, e = m + nv, f = e + q, kFar = 100;
    std::mt19937 rng(20261102);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    std::vector<double> A(static_cast<std::size_t>(f) * f, 0.0);
    const auto at = [&](int i, int j) -> double & { return A[static_cast<std::size_t>(j) * f + i]; };
    for (int c = 0; c < m; ++c)
        for (int t = 0; t < 3; ++t) at(kFar + (c * 3 + t) % (e - kFar) , c) += 1.0 + 0.5 * U(rng);
    for (int j = m; j < e; ++j) {
        at(j, j) = 4.0 + U(rng);
        for (int i = j + 1; i < f; ++i)
            if (rng() % 8 == 0) at(i, j) = 0.3 * U(rng);
    }
    for (int j = e; j < f; ++j)
        for (int i = j; i < f; ++i) at(i, j) = (i == j ? 2.0 : 0.1 * U(rng));

    LdltKernelParams prm;
    prm.u = 0.01;
    ASSERT_GE(f, prm.blocked_min_front);
    std::vector<double> F = A;
    std::vector<Int> rows(f);
    std::iota(rows.begin(), rows.end(), Int{0});
    std::vector<int8_t> tags(f, 0);
    std::vector<double> work(ldlt_work_size(f, prm));
    const LdltKernelResult r = ldlt_factor_front(F.data(), f, e, rows.data(), prm, tags.data(), work.data());
    EXPECT_EQ(r.num_accepted, e);
    EXPECT_EQ(r.inertia.positive, nv);
    EXPECT_EQ(r.inertia.negative, m);
    EXPECT_EQ(r.inertia.zero, 0);
    // The first pivot pairs constraint column 0 with a variable past kFar.
    EXPECT_EQ(tags[0], 2);
    EXPECT_EQ(rows[0], 0);
    EXPECT_GE(rows[1], kFar);
    // Non-eligible rows keep their positions.
    for (int i = e; i < f; ++i) EXPECT_EQ(rows[i], i);

    // Reference Schur complement S = A22 - A21 A11^-1 A12 (Gaussian
    // elimination with partial pivoting on the full symmetric A11).
    std::vector<double> M(static_cast<std::size_t>(e) * (e + q), 0.0);  // [A11 | A12], row-major
    const auto sym = [&](int i, int j) { return i >= j ? at(i, j) : at(j, i); };
    for (int i = 0; i < e; ++i)
        for (int j = 0; j < e + q; ++j) M[static_cast<std::size_t>(i) * (e + q) + j] = sym(i, j);
    for (int k = 0; k < e; ++k) {
        int p = k;
        for (int i = k + 1; i < e; ++i)
            if (std::abs(M[static_cast<std::size_t>(i) * (e + q) + k]) > std::abs(M[static_cast<std::size_t>(p) * (e + q) + k])) p = i;
        if (p != k)
            for (int j = 0; j < e + q; ++j)
                std::swap(M[static_cast<std::size_t>(k) * (e + q) + j], M[static_cast<std::size_t>(p) * (e + q) + j]);
        const double d = M[static_cast<std::size_t>(k) * (e + q) + k];
        ASSERT_NE(d, 0.0);
        for (int i = k + 1; i < e; ++i) {
            const double l = M[static_cast<std::size_t>(i) * (e + q) + k] / d;
            if (l == 0.0) continue;
            for (int j = k; j < e + q; ++j)
                M[static_cast<std::size_t>(i) * (e + q) + j] -= l * M[static_cast<std::size_t>(k) * (e + q) + j];
        }
    }
    // X = A11^-1 A12 by back substitution, then S.
    std::vector<double> X(static_cast<std::size_t>(e) * q, 0.0);
    for (int c = 0; c < q; ++c)
        for (int i = e - 1; i >= 0; --i) {
            double s = M[static_cast<std::size_t>(i) * (e + q) + e + c];
            for (int j = i + 1; j < e; ++j) s -= M[static_cast<std::size_t>(i) * (e + q) + j] * X[static_cast<std::size_t>(j) * q + c];
            X[static_cast<std::size_t>(i) * q + c] = s / M[static_cast<std::size_t>(i) * (e + q) + i];
        }
    double worst = 0.0;
    for (int j = e; j < f; ++j)
        for (int i = j; i < f; ++i) {
            double s = at(i, j);
            for (int k = 0; k < e; ++k) s -= sym(i, k) * X[static_cast<std::size_t>(k) * q + (j - e)];
            worst = std::max(worst, std::abs(F[static_cast<std::size_t>(j) * f + i] - s));
        }
    EXPECT_LT(worst, 1e-10);
}


#ifdef _OPENMP
namespace {

// Symmetric front, column-major f x f, lower triangle set; diagonal of size
// ~f with mixed signs, so every pivot is a clear in-order 1x1 (the threaded
// and serial runs then take the same pivots and differ only by rounding).
std::vector<double> dominant_indefinite_front(int f, bool posdef, std::mt19937 &rng) {
    std::uniform_real_distribution<double> off(-1.0, 1.0);
    std::vector<double> F(static_cast<std::size_t>(f) * f, 0.0);
    for (int j = 0; j < f; ++j) {
        const double sign = (posdef || j % 3 != 1) ? 1.0 : -1.0;
        F[static_cast<std::size_t>(j) * f + j] = sign * (2.0 * f + j);
        for (int i = j + 1; i < f; ++i) F[static_cast<std::size_t>(j) * f + i] = off(rng);
    }
    return F;
}

// Runs fn on one thread of an outer OpenMP team with nesting off, so every
// omp parallel region inside fn gets a team of 1 whatever num_threads asks.
template <class Fn> void run_inside_outer_team(const Fn &fn) {
#if _OPENMP >= 200805
    const int prev_levels = omp_get_max_active_levels();
    omp_set_max_active_levels(1);
#else
    const int prev_nested = omp_get_nested();
    omp_set_nested(0);
#endif
    int inner_team = -1;
#pragma omp parallel num_threads(2)
    {
#pragma omp single
        {
#pragma omp parallel num_threads(4)
            {
#pragma omp single
                inner_team = omp_get_num_threads();
            }
            fn();
        }
    }
#if _OPENMP >= 200805
    omp_set_max_active_levels(prev_levels);
#else
    omp_set_nested(prev_nested);
#endif
    EXPECT_EQ(inner_team, 1) << "nested team not shrunk: the test does not cover the case";
}

double max_lower_diff(const std::vector<double> &a, const std::vector<double> &b, int f) {
    double worst = 0.0;
    for (int j = 0; j < f; ++j)
        for (int i = j; i < f; ++i) {
            const std::size_t k = static_cast<std::size_t>(j) * f + i;
            worst = std::max(worst, std::abs(a[k] - b[k]));
        }
    return worst;
}

} // namespace

// The column-strip deferred / Schur updates (and the SPD TRSM / SYRK strips)
// ask OpenMP for one thread per strip. Called from inside the application's
// own parallel region, the team is smaller than asked; every strip must still
// be applied, or the factor is silently wrong.
TEST(LdltDense, StripUpdatesSurviveASmallerOpenMPTeam) {
    std::mt19937 rng(20261120);
    for (const bool posdef : {false, true}) {
        SCOPED_TRACE(posdef ? "posdef" : "indefinite");
        const int f = 420;
        const int num_elig = 300;
        const std::vector<double> A = dominant_indefinite_front(f, posdef, rng);
        LdltKernelParams prm;
        prm.posdef = posdef;

        const auto factor = [&](std::vector<double> &F, std::vector<int8_t> &tags) {
            std::vector<Int> rows(static_cast<std::size_t>(f));
            std::iota(rows.begin(), rows.end(), Int{0});
            tags.assign(static_cast<std::size_t>(f), 0);
            if (posdef) return posdef_factor_front_lapack(F.data(), f, num_elig, tags.data());
            std::vector<double> work(ldlt_schur_work_size(f, num_elig, prm));
            return ldlt_factor_front(F.data(), f, num_elig, rows.data(), prm, tags.data(),
                                     work.data(), 0, work.size());
        };

        // Reference: one BLAS thread, so no strip path runs.
        std::vector<double> R = A;
        std::vector<int8_t> rtags;
        LdltKernelResult rr;
        {
            const BlasThreadGuard g(1);
            rr = factor(R, rtags);
        }
        ASSERT_EQ(rr.num_accepted, num_elig);

        // Threaded share of 8 inside an outer team: strips on a team of 1.
        std::vector<double> T = A;
        std::vector<int8_t> ttags;
        LdltKernelResult tr;
        run_inside_outer_team([&] {
            const BlasThreadGuard g(8);
            tr = factor(T, ttags);
        });
        EXPECT_EQ(tr.num_accepted, rr.num_accepted);
        EXPECT_EQ(ttags, rtags);
        EXPECT_LT(max_lower_diff(T, R, f), 1e-9);
    }
}
#endif

namespace {

// The pivot choice written out as one plain loop over all candidates and all
// rows: what the kernel must pick whatever scans it saves. Returns {kind, a, b}.
struct PlainChoice {
    int kind = 0, a = -1, b = -1;
};

PlainChoice plain_first_pivot(const std::vector<double> &F, int f, int num_elig, const LdltKernelParams &prm) {
    const auto at = [&](int i, int j) {
        return std::abs(F[static_cast<std::size_t>(std::min(i, j)) * static_cast<std::size_t>(f) + static_cast<std::size_t>(std::max(i, j))]);
    };
    const auto val = [&](int i, int j) {
        return F[static_cast<std::size_t>(std::min(i, j)) * static_cast<std::size_t>(f) + static_cast<std::size_t>(std::max(i, j))];
    };
    const auto col_max = [&](int c, int skip) {
        double m = 0.0;
        for (int i = 0; i < f; ++i)
            if (i != c && i != skip) m = std::max(m, at(i, c));
        return m;
    };
    const bool search = prm.pivot_search_growth > 0.0 && prm.u * prm.pivot_search_growth < 1.0;
    PlainChoice best;
    double best_growth = std::numeric_limits<double>::infinity();
    const auto offer = [&](PlainChoice c, double growth) {
        if (growth < best_growth) {
            best = c;
            best_growth = growth;
        }
        return growth <= prm.pivot_search_growth;
    };
    int tries = 32;
    for (int c = 0; c < num_elig; ++c) {
        if (best.kind != 0 && tries-- == 0) break;
        const double d = at(c, c), cmax = col_max(c, -1);
        int r = -1;
        double m1 = 0.0;
        for (int i = 0; i < num_elig; ++i)
            if (i != c && at(i, c) > m1) {
                m1 = at(i, c);
                r = i;
            }
        bool weak = false;
        double weak_growth = 0.0;
        if (d >= prm.eff_small && !(prm.u * cmax > d)) {
            if (search) {
                if (offer({1, c, -1}, cmax / d)) return best;
            } else {
                if (!(d < kWeakPivotRatio * cmax)) return {1, c, -1};
                weak = true;
                weak_growth = cmax / d;
            }
        }
        if (r < 0) {
            if (weak) return {1, c, -1};
            continue;
        }
        const double off0 = col_max(c, r), off1 = col_max(r, c), s = std::max({d, m1, at(r, r)});
        if (num_elig > 1 && s >= prm.eff_small) {
            const double a = val(c, c) / s, b = val(r, c) / s, e = val(r, r) / s, det = std::abs(a * e - b * b);
            const double bound = std::max((std::abs(e) * off0 + std::abs(b) * off1) / s, (std::abs(b) * off0 + std::abs(a) * off1) / s);
            if (det > prm.small_pivot && !(prm.u * bound > det) && (!weak || bound / det < weak_growth)) {
                if (!search || offer({2, c, r}, bound / det)) return {2, c, r};
                if (d < prm.eff_small && cmax * cmax < prm.eff_small) return {2, c, r};
            }
        }
        if (weak) return {1, c, -1};
        const double rmax = col_max(r, -1);
        if (at(r, r) >= prm.eff_small && at(r, r) >= prm.u * rmax)
            if (!search || offer({1, r, -1}, rmax / at(r, r))) return {1, r, -1};
    }
    return best;
}

} // namespace

// The scans that the kernel vectorises or skips leave the choice as it is:
// fronts of all sizes and layouts with weak diagonals, zeros, equal entries
// and tiny columns.
TEST(LdltDense, PivotChoiceMatchesThePlainSearch) {
    std::mt19937 rng(12);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    int kinds[3] = {0, 0, 0}, moved = 0, small = 0;
    for (int trial = 0; trial < 20000; ++trial) {
        const int f = 1 + static_cast<int>(U(rng) * 90), num_elig = 1 + static_cast<int>(U(rng) * f);
        const bool ties = U(rng) < 0.3;
        const double weak = -10.0 * U(rng), zeros = 0.5 * U(rng);
        // Large entries in the rows that are not eligible: every pivot is weak,
        // so the search goes on and compares many.
        const double below = U(rng) < 0.5 ? std::pow(10.0, 6.0 * U(rng)) : 1.0;
        // Badly scaled rows and columns: the second largest entry decides too.
        std::vector<double> scale(static_cast<std::size_t>(f), 1.0);
        if (U(rng) < 0.5)
            for (double &s : scale) s = std::pow(10.0, 4.0 * U(rng) - 2.0);
        std::vector<double> F(static_cast<std::size_t>(f) * static_cast<std::size_t>(f), 0.0);
        for (int j = 0; j < f; ++j)
            for (int i = j; i < f; ++i) {
                double v = ties ? std::ldexp(1.0, -static_cast<int>(4 * U(rng))) : std::pow(10.0, -3.0 * U(rng));
                if (i == j) v *= std::pow(10.0, weak * U(rng));
                v *= scale[static_cast<std::size_t>(i)] * scale[static_cast<std::size_t>(j)];
                if (i >= num_elig) v *= below;
                if (U(rng) < zeros) v = 0.0;
                F[static_cast<std::size_t>(j) * static_cast<std::size_t>(f) + static_cast<std::size_t>(i)] = U(rng) < 0.5 ? v : -v;
            }
        if (U(rng) < 0.1) // a tiny first column
            for (int i = 0; i < f; ++i) F[static_cast<std::size_t>(i)] *= 1e-12;
        LdltKernelParams prm;
        prm.u = std::array{1e-8, 1e-6, 0.01, 0.0}[static_cast<std::size_t>(trial % 4)];
        prm.pivot_search_growth = trial % 8 < 4 ? 100.0 : 0.0;
        const PlainChoice want = plain_first_pivot(F, f, num_elig, prm);
        ++kinds[want.kind];
        moved += want.a > 0;

        std::vector<Int> rows(static_cast<std::size_t>(f));
        std::vector<int8_t> tags(static_cast<std::size_t>(f), 0);
        const auto matches = [&](const LdltKernelResult &got) {
            if (want.kind == 0 || got.num_accepted == 0) return want.kind == 0 && got.num_accepted == 0;
            if (static_cast<int>(tags[0]) != want.kind) return false;
            if (want.kind == 1) return rows[0] == want.a;
            return std::min(rows[0], rows[1]) == std::min(want.a, want.b) && std::max(rows[0], rows[1]) == std::max(want.a, want.b);
        };
        if (f <= kSmallFrontMax) { // the padded layout has its own scans
            const int ld = small_front_ld(f);
            alignas(32) double S[kSmallFrontMax * kSmallFrontMax] = {};
            for (int j = 0; j < f; ++j)
                for (int i = j; i < f; ++i) S[j * ld + i] = F[static_cast<std::size_t>(j) * static_cast<std::size_t>(f) + static_cast<std::size_t>(i)];
            std::iota(rows.begin(), rows.end(), 0);
            ASSERT_TRUE(matches(ldlt_factor_small_front(S, ld, f, num_elig, rows.data(), prm, tags.data()))) << trial;
            std::fill(tags.begin(), tags.end(), int8_t{0});
            ++small;
        }
        std::iota(rows.begin(), rows.end(), 0);
        std::vector<double> work(static_cast<std::size_t>(f) * static_cast<std::size_t>(prm.nb + 2));
        ASSERT_TRUE(matches(ldlt_factor_front(F.data(), f, num_elig, rows.data(), prm, tags.data(), work.data()))) << trial;
    }
    EXPECT_GT(kinds[1], 1000);
    EXPECT_GT(kinds[2], 1000);
    EXPECT_GT(moved, 1000);
    EXPECT_GT(small, 1000);
}

int main(int argc,char**argv){testing::InitGoogleTest(&argc,argv);return RUN_ALL_TESTS();}
