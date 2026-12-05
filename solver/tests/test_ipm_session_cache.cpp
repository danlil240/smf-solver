// IpmSessionCache: analysed IpmSessions kept between interior-point solves of
// one structure, keyed by the caller's pattern and options.

#include "smf/control.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/ipm_session.hpp"
#include "smf/ipm_session_cache.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace smf;

namespace {

// A saddle point matrix [[D, J^T], [J, 0]], D = diag(2, 3, ...), with k
// primal and m constraint rows; J couples constraint i to primal i and i + 1.
CscLower saddle(int k, int m) {
    CscLower A;
    A.n = k + m;
    A.col_ptr.push_back(0);
    for (int j = 0; j < k; ++j) {
        A.row_idx.push_back(j);
        A.values.push_back(2.0 + j);
        for (int i = 0; i < m; ++i)
            if (j == i || j == i + 1) {
                A.row_idx.push_back(k + i);
                A.values.push_back(1.0 + 0.1 * (i + j));
            }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    for (int i = 0; i < m; ++i) A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    return A;
}

Control control() {
    Control c;
    c.matrix_type = MatrixType::RealSymmetricIndefinite;
    c.ordering = OrderingMethod::AutoParallel;
    c.num_threads = 1;
    c.auto_threads = false;
    return c;
}

// The caller's view of a pattern: the int arrays a key keeps.
struct Pattern {
    int n = 0;
    std::vector<int> cp, ri;
    explicit Pattern(const CscLower &A) : n(static_cast<int>(A.n)) {
        cp.assign(A.col_ptr.begin(), A.col_ptr.end());
        ri.assign(A.row_idx.begin(), A.row_idx.end());
    }
};

// A finished solve of A: a session analysed from A's values and its complete key.
IpmSessionCache::Taken finished(const CscLower &A, const std::string &options, bool factored = true) {
    IpmSessionCache::Taken t;
    t.session = std::make_unique<IpmSession>();
    EXPECT_EQ(t.session->analyse(A, {}, control(), IpmControl{}), ErrorCode::Success);
    EXPECT_EQ(t.session->factor(A.values), IpmFactorStatus::Ok);
    t.key = std::make_shared<IpmCacheKey>();
    const Pattern p(A);
    t.key->n = p.n;
    t.key->col_ptr = p.cp;
    t.key->row_idx = p.ri;
    t.key->analyse_options = options;
    t.key->pattern = A;
    t.key->pattern.values.clear();
    if (factored) t.key->first_factorization("f");
    return t;
}

} // namespace

TEST(IpmSessionCache, TakesOnlyTheSameCall) {
    const CscLower A = saddle(6, 3);
    const Pattern p(A);
    IpmSessionCache cache(4, std::size_t{1} << 30);
    EXPECT_FALSE(cache.take(p.n, p.cp.data(), p.ri.data(), "o").session);

    auto t = finished(A, "o");
    const AnalysisKeep *analysis = t.session->analysis_keep();
    cache.put(t.key, std::move(t.session));
    EXPECT_EQ(cache.size(), 1u);
    EXPECT_GT(cache.bytes(), 0u);

    // Another option string, another order, one row index changed, n changed.
    EXPECT_FALSE(cache.take(p.n, p.cp.data(), p.ri.data(), "other").session);
    Pattern q = p;
    q.ri[1] = q.ri[1] + 1; // same counts, other pattern
    EXPECT_FALSE(cache.take(q.n, q.cp.data(), q.ri.data(), "o").session);
    const CscLower B = saddle(7, 3);
    const Pattern pb(B);
    EXPECT_FALSE(cache.take(pb.n, pb.cp.data(), pb.ri.data(), "o").session);
    EXPECT_EQ(cache.size(), 1u);

    auto hit = cache.take(p.n, p.cp.data(), p.ri.data(), "o");
    ASSERT_TRUE(hit.session);
    EXPECT_EQ(hit.session->analysis_keep(), analysis);
    EXPECT_EQ(cache.size(), 0u);
    EXPECT_EQ(cache.bytes(), 0u);
    // Taken means gone: a second caller analyses itself.
    EXPECT_FALSE(cache.take(p.n, p.cp.data(), p.ri.data(), "o").session);

    // The taken session is restarted and factors again.
    ASSERT_TRUE(hit.session->restart(control()));
    EXPECT_EQ(hit.session->factor(A.values), IpmFactorStatus::Ok);
}

TEST(IpmSessionCache, KeepsOnlyCompleteAnalysedSessions) {
    const CscLower A = saddle(6, 3);
    IpmSessionCache cache(4, std::size_t{1} << 30);
    auto unfactored = finished(A, "o", false); // the key misses its first factorization
    cache.put(unfactored.key, std::move(unfactored.session));
    EXPECT_EQ(cache.size(), 0u);

    auto key = finished(A, "o").key;
    cache.put(key, std::make_unique<IpmSession>()); // nothing analysed
    EXPECT_EQ(cache.size(), 0u);

    IpmSessionCache off(0, std::size_t{1} << 30);
    EXPECT_FALSE(off.enabled());
    auto t = finished(A, "o");
    off.put(t.key, std::move(t.session));
    EXPECT_EQ(off.size(), 0u);
}

TEST(IpmSessionCache, LeastRecentGoesFirst) {
    IpmSessionCache cache(2, std::size_t{1} << 30);
    const CscLower A = saddle(5, 2), B = saddle(6, 2), C = saddle(7, 2);
    for (const CscLower *M : {&A, &B, &C}) {
        auto t = finished(*M, "o");
        cache.put(t.key, std::move(t.session));
    }
    EXPECT_EQ(cache.size(), 2u);
    const Pattern pa(A), pb(B), pc(C);
    EXPECT_FALSE(cache.take(pa.n, pa.cp.data(), pa.ri.data(), "o").session);
    EXPECT_TRUE(cache.take(pc.n, pc.cp.data(), pc.ri.data(), "o").session);
    EXPECT_TRUE(cache.take(pb.n, pb.cp.data(), pb.ri.data(), "o").session);
}

TEST(IpmSessionCache, BoundedByBytes) {
    const CscLower A = saddle(40, 20);
    auto probe = finished(A, "o");
    IpmSessionCache big(8, std::size_t{1} << 30);
    big.put(probe.key, std::move(probe.session));
    const std::size_t one = big.bytes();
    ASSERT_GT(one, 0u);

    // Room for one: the second pushes the first out; a session larger than
    // the whole budget is not kept.
    IpmSessionCache cache(8, one + one / 2);
    for (int k = 0; k < 2; ++k) {
        auto t = finished(A, "o" + std::to_string(k));
        cache.put(t.key, std::move(t.session));
        EXPECT_EQ(cache.size(), 1u);
        EXPECT_LE(cache.bytes(), one + one / 2);
    }
    const Pattern p(A);
    EXPECT_TRUE(cache.take(p.n, p.cp.data(), p.ri.data(), "o1").session);
    IpmSessionCache tiny(8, one / 2);
    auto t = finished(A, "o");
    tiny.put(t.key, std::move(t.session));
    EXPECT_EQ(tiny.size(), 0u);
}

TEST(IpmSessionCache, FirstFactorizationOptions) {
    IpmCacheKey key;
    EXPECT_TRUE(key.first_factorization("a")); // a fresh analysis serves any
    EXPECT_TRUE(key.factored);
    EXPECT_TRUE(key.first_factorization("a"));
    EXPECT_FALSE(key.first_factorization("b")); // analysed under "a": analyse again
    EXPECT_EQ(key.factor_options, "b");
    EXPECT_TRUE(key.first_factorization("b"));
}

TEST(IpmSessionCache, ZeroDiagonalSignature) {
    CscLower A;
    A.n = 10;
    // Columns 0..9; column 1 has a zero diagonal, column 3 none, column 9 two
    // entries that sum to zero.
    A.col_ptr = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11};
    A.row_idx = {0, 1, 2, 4, 4, 5, 6, 7, 8, 9, 9};
    A.values = {1, 0, 1, 1, 1, 1, 1, 1, 1, 2, -2};
    const std::string s = zero_diagonal_signature(A);
    ASSERT_EQ(s.size(), 2u);
    EXPECT_EQ(static_cast<unsigned char>(s[0]), (1u << 1) | (1u << 3));
    EXPECT_EQ(static_cast<unsigned char>(s[1]), 1u << 1);
    CscLower B = A;
    B.values[1] = 1e-300;
    EXPECT_NE(zero_diagonal_signature(B), s);
}

TEST(IpmSessionCache, ConcurrentTakeAndPut) {
    const CscLower A = saddle(8, 4);
    const Pattern p(A);
    IpmSessionCache cache(3, std::size_t{1} << 30);
    std::atomic<int> hits{0}, bad{0};
    auto worker = [&] {
        for (int it = 0; it < 50; ++it) {
            auto t = cache.take(p.n, p.cp.data(), p.ri.data(), "o");
            if (t.session) {
                ++hits;
                if (!t.session->restart(control()) || t.session->factor(A.values) != IpmFactorStatus::Ok) ++bad;
            } else {
                t = finished(A, "o");
            }
            cache.put(t.key, std::move(t.session));
        }
    };
    std::vector<std::thread> threads;
    for (int k = 0; k < 4; ++k) threads.emplace_back(worker);
    for (auto &t : threads) t.join();
    EXPECT_EQ(bad.load(), 0);
    EXPECT_GT(hits.load(), 0);
    EXPECT_LE(cache.size(), 3u);
}

TEST(IpmSessionCache, SizeFromEnvironmentDefaults) {
    // Unset in the test environment: the defaults come back.
    if (std::getenv("SMF_ANALYSIS_CACHE") == nullptr) { EXPECT_EQ(IpmSessionCache::sessions_from_environment(7), 7u); }
    if (std::getenv("SMF_ANALYSIS_CACHE_MB") == nullptr) {
        EXPECT_EQ(IpmSessionCache::bytes_from_environment(123), 123u);
    }
}
