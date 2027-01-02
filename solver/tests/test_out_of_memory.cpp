// A factorization that runs out of memory returns ErrorCode::AllocationError,
// at one thread and inside the tree-parallel phases, and leaves the
// FactorKeep and the workspace fit for the next factorization. A solve that
// runs out of memory throws std::bad_alloc, at every thread count.
//
// The global operator new is replaced in this executable (smf links
// statically): while armed, allocations fail from the k-th one on, or the
// k-th one alone.

#include "kernel_isa.hpp"
#include "kkt_test_matrices.hpp"
#include "smf/control.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/determinism.hpp"
#include "smf/info.hpp"
#include "smf/solve_pool.hpp"
#include "smf/solver.hpp"
#include "smf/workspace.hpp"
#include "solve_kernels.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace {

std::atomic<bool> g_armed{false};
std::atomic<long> g_count{0};
std::atomic<long> g_fail_from{0};
std::atomic<bool> g_fail_one{false};  // the k-th one alone

void *test_alloc(std::size_t bytes) {
    if (g_armed.load(std::memory_order_relaxed)) {
        const long k = g_count.fetch_add(1, std::memory_order_relaxed);
        const long from = g_fail_from.load(std::memory_order_relaxed);
        if (g_fail_one.load(std::memory_order_relaxed) ? k == from : k >= from) throw std::bad_alloc();
    }
    if (void *p = std::malloc(bytes != 0 ? bytes : 1)) return p;
    throw std::bad_alloc();
}

} // namespace

void *operator new(std::size_t bytes) { return test_alloc(bytes); }
void *operator new[](std::size_t bytes) { return test_alloc(bytes); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

using namespace smf;

namespace {

// 5-point Laplacian of an m x m grid, shifted to be well conditioned.
CscLower laplacian_2d(int m) {
    CscLower A;
    A.n = m * m;
    A.col_ptr.push_back(0);
    for (int j = 0; j < A.n; ++j) {
        A.row_idx.push_back(j);
        A.values.push_back(4.5);
        if ((j % m) + 1 < m) { A.row_idx.push_back(j + 1); A.values.push_back(-1.0); }
        if (j + m < A.n) { A.row_idx.push_back(j + m); A.values.push_back(-1.0); }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

Control control(MatrixType type, int threads, bool in_place) {
    Control c;
    c.matrix_type = type;
    c.num_threads = threads;
    c.auto_threads = false;
    c.deterministic = true;  // the same bits at every thread count
    c.factor_in_place = in_place;
    return c;
}

// ||b - A x||_inf / (||A||_max ||x||_inf + ||b||_inf) for solution()'s b.
double residual(const CscLower &A, const std::vector<double> &x) {
    std::vector<double> r(x.size());
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = std::sin(0.017 * static_cast<double>(i)) + 0.5;
    double amax = 0.0, xmax = 0.0, rmax = 0.0;
    for (std::size_t j = 0; j < x.size(); ++j) {
        xmax = std::max(xmax, std::abs(x[j]));
        for (Int p = A.col_ptr[j]; p < A.col_ptr[j + 1]; ++p) {
            const auto i = static_cast<std::size_t>(A.row_idx[static_cast<std::size_t>(p)]);
            const double v = A.values[static_cast<std::size_t>(p)];
            amax = std::max(amax, std::abs(v));
            r[i] -= v * x[j];
            if (i != j) r[j] -= v * x[i];
        }
    }
    for (const double v : r) rmax = std::max(rmax, std::abs(v));
    return rmax / (amax * xmax + 1.5);
}

std::vector<double> solution(const Solver &s, const FactorKeep &fk, const Control &c, Int n) {
    std::vector<double> x(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.017 * static_cast<double>(i)) + 0.5;
    Info info;
    SolveWorkspace sws;
    EXPECT_EQ(s.solve(fk, c, info, x.data(), static_cast<int>(n), 1, sws), 0);
    return x;
}

// Fails the allocations of a factorization from the k-th on, for k over the
// first ones and evenly over the rest, on new and on used storage.
void sweep(const CscLower &A, const Control &c, bool used, bool tiled = false) {
    Solver s;
    Info info;
    const auto ak = s.analyse(A, c, info);
    ASSERT_NE(ak.get(), nullptr);

    std::vector<double> expected;
    long total = 0;
    {
        FactorKeep fk;
        NumericWorkspace ws;
        g_count.store(0);
        g_fail_from.store(std::numeric_limits<long>::max());
        g_armed.store(true);
        const FactorStatus st = s.factor(*ak, A, c, info, fk, ws);
        g_armed.store(false);
        total = g_count.load();
        ASSERT_EQ(st, FactorStatus::Success);
        if (c.num_threads > 1 && !c.tree_parallel) {  // the older engines do not report it
            ASSERT_GT(info.threads_used, 1) << "premise: tree-parallel";
        }
        if (tiled) {
            ASSERT_GT(info.top_tile_fronts, 0) << "premise: a front as tile tasks";
        }
        expected = solution(s, fk, c, A.n);
    }

    int failures = 0;
    const long step = std::max<long>(1, total / 25);
    for (long k = 0; k < total; k += k < 20 ? 1 : step) {
        const std::string at = "allocations fail from " + std::to_string(k) + " of " + std::to_string(total);
        SCOPED_TRACE(at.c_str());
        FactorKeep fk;
        NumericWorkspace ws;
        info = Info{};
        if (used) {
            // One thread's storage, so that the armed run still allocates.
            Control one = c;
            one.num_threads = 1;
            ASSERT_EQ(s.factor(*ak, A, one, info, fk, ws), FactorStatus::Success);
        }
        g_count.store(0);
        g_fail_from.store(k);
        g_armed.store(true);
        FactorStatus st = FactorStatus::Success;
        bool threw = false;
        try {
            st = s.factor(*ak, A, c, info, fk, ws);
        } catch (const std::bad_alloc &) {
            threw = true;
        }
        g_armed.store(false);
        EXPECT_FALSE(threw) << "the failure left factor() as an exception";
        if (threw) return;
        if (st != FactorStatus::Success) {
            ++failures;
            EXPECT_EQ(info.status, ErrorCode::AllocationError);
            // No factor to solve with.
            std::vector<double> x(static_cast<std::size_t>(A.n), 1.0);
            SolveWorkspace sws;
            Info si;
            EXPECT_NE(s.solve(fk, c, si, x.data(), static_cast<int>(A.n), 1, sws), 0);
        }
        // Memory is back: the same storage factors as new storage does, and
        // the failure does not stay in info.
        ASSERT_EQ(s.factor(*ak, A, c, info, fk, ws), FactorStatus::Success);
        EXPECT_EQ(info.status, ErrorCode::Success);
        const std::vector<double> x = solution(s, fk, c, A.n);
        if (c.deterministic) {
            ASSERT_EQ(std::memcmp(x.data(), expected.data(), x.size() * sizeof(double)), 0);
        } else {
            ASSERT_LT(residual(A, x), 1e-10);
        }
    }
    EXPECT_GT(failures, 0);
}

// The same for the allocations of a solve with a new workspace: the failure
// leaves solve() as std::bad_alloc, also from a thread of the pool, and the
// workspace then solves.
void sweep_solve(const CscLower &A, const Control &c, int nrhs) {
    Solver s;
    Info info;
    const auto ak = s.analyse(A, c, info);
    ASSERT_NE(ak.get(), nullptr);
    FactorKeep fk;
    NumericWorkspace ws;
    ASSERT_EQ(s.factor(*ak, A, c, info, fk, ws), FactorStatus::Success);

    const auto n = static_cast<std::size_t>(A.n);
    std::vector<double> b(n * static_cast<std::size_t>(nrhs));
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = std::sin(0.017 * static_cast<double>(i % n)) + 0.5;
    std::vector<double> x = b;

    long total = 0;
    {
        SolveWorkspace sws;
        g_count.store(0);
        g_fail_from.store(std::numeric_limits<long>::max());
        g_armed.store(true);
        const int rc = s.solve(fk, c, info, x.data(), static_cast<int>(n), nrhs, sws);
        g_armed.store(false);
        total = g_count.load();
        ASSERT_EQ(rc, 0);
        // Deterministic mode solves on one thread, whatever num_threads.
        ASSERT_EQ(sws.pool != nullptr, c.num_threads > 1 && !deterministic_mode(c)) << "premise: solved on the pool";
    }

    int failures = 0;
    const long step = std::max<long>(1, total / 60);
    for (const bool one : {false, true})
        for (long k = 0; k < total; k += step) {
            const std::string at = (one ? "allocation " : "allocations from ") + std::to_string(k) + " of " +
                                   std::to_string(total) + (one ? " fails" : " fail");
            SCOPED_TRACE(at.c_str());
            SolveWorkspace sws;
            x = b;
            g_count.store(0);
            g_fail_from.store(k);
            g_fail_one.store(one);
            g_armed.store(true);
            try {
                s.solve(fk, c, info, x.data(), static_cast<int>(n), nrhs, sws);
            } catch (const std::bad_alloc &) {
                ++failures;
            }
            g_armed.store(false);
            g_fail_one.store(false);
            x = b;
            ASSERT_EQ(s.solve(fk, c, info, x.data(), static_cast<int>(n), nrhs, sws), 0);
            for (int r = 0; r < nrhs; ++r) {
                const auto col = x.begin() + static_cast<std::ptrdiff_t>(n) * r;
                ASSERT_LT(residual(A, std::vector<double>(col, col + static_cast<std::ptrdiff_t>(n))), 1e-10);
            }
        }
    EXPECT_GT(failures, 0);
}

} // namespace

TEST(OutOfMemory, IndefiniteSerial) {
    sweep(opf_like_kkt(6000, 2400, 1), control(MatrixType::RealSymmetricIndefinite, 1, true), false);
}

TEST(OutOfMemory, IndefiniteTreeParallel) {
    const CscLower A = opf_like_kkt(20000, 8000, 1);
    for (const bool in_place : {true, false})
        for (const bool used : {false, true}) {
            const std::string at = std::string(in_place ? "in place" : "gathered") + (used ? ", used storage" : "");
            SCOPED_TRACE(at.c_str());
            sweep(A, control(MatrixType::RealSymmetricIndefinite, 8, in_place), used);
        }
}

// The default mode, whose threads share the top fronts' work by what is free.
TEST(OutOfMemory, IndefiniteNotDeterministic) {
    Control c = control(MatrixType::RealSymmetricIndefinite, 8, true);
    c.deterministic = false;
    sweep(opf_like_kkt(20000, 8000, 1), c, false);
}

// The top fronts as tile tasks, which borrow the other fronts' threads.
TEST(OutOfMemory, IndefiniteTiledFronts) {
    Control c = control(MatrixType::RealSymmetricIndefinite, 8, true);
    c.top_tile_min_rows = 64;
    c.top_tile_nb = 32;
    sweep(opf_like_kkt(20000, 8000, 1), c, false, true);
}

// The factor's own memory, which is not from operator new: without address
// space to reserve (a limit on it) every thread keeps its part in a private
// block, and the parts are gathered into one at the end. Blocks above a size
// fail: from the gathered factor's alone down to the threads' first ones.
TEST(OutOfMemory, FactorStorage) {
    const auto env = [](const char *name, const std::string &value) {
#ifdef _WIN32
        _putenv_s(name, value.c_str());
#else
        if (!value.empty()) setenv(name, value.c_str(), 1);
        else unsetenv(name);
#endif
    };
    const CscLower A = opf_like_kkt(20000, 8000, 1);
    env("SMF_TEST_STORE_FAIL_RESERVE", "1");
    for (const int threads : {1, 8}) {
        const Control c = control(MatrixType::RealSymmetricIndefinite, threads, true);
        Solver s;
        Info info;
        const auto ak = s.analyse(A, c, info);
        ASSERT_NE(ak.get(), nullptr);
        std::vector<double> expected;
        double bytes = 0.0;
        {
            FactorKeep fk;
            NumericWorkspace ws;
            ASSERT_EQ(s.factor(*ak, A, c, info, fk, ws), FactorStatus::Success);
            expected = solution(s, fk, c, A.n);
            bytes = 8.0 * static_cast<double>(fk.factor_values.used());
        }
        int failures = 0;
        for (double limit = 2.0 * bytes; limit > 1024.0; limit *= 0.7) {
            env("SMF_TEST_STORE_FAIL_PRIVATE", std::to_string(static_cast<long long>(limit)));
            SCOPED_TRACE(std::to_string(static_cast<long long>(limit)).c_str());
            FactorKeep fk;
            NumericWorkspace ws;
            info = Info{};
            const FactorStatus st = s.factor(*ak, A, c, info, fk, ws);
            env("SMF_TEST_STORE_FAIL_PRIVATE", "");
            if (st != FactorStatus::Success) {
                ++failures;
                EXPECT_EQ(info.status, ErrorCode::AllocationError);
            }
            ASSERT_EQ(s.factor(*ak, A, c, info, fk, ws), FactorStatus::Success);
            EXPECT_EQ(info.status, ErrorCode::Success);
            const std::vector<double> x = solution(s, fk, c, A.n);
            EXPECT_EQ(std::memcmp(x.data(), expected.data(), x.size() * sizeof(double)), 0);
        }
        EXPECT_GT(failures, 5);
    }
    env("SMF_TEST_STORE_FAIL_RESERVE", "");
}

// A threaded solve that is refused memory or a thread, at any point: it throws
// on the calling thread, and the workspace is fit for the next solve. With the
// kernels of solve_kernels.hpp it takes all of it before it begins, so the
// right-hand side is as it was. Without them (`kernels` false, or a processor
// that has none) its threads take their scratch as they go.
static void sweep_threaded_solve(bool kernels) {
    const CscLower A = opf_like_kkt(20000, 8000, 1);
    Control c = control(MatrixType::RealSymmetricIndefinite, 4, true);
    c.deterministic = false;
    c.solve_parallel_min_entries = 0;
    c.small_solve_kernels = kernels;
    Control two = c;
    two.num_threads = 2;
    Solver s;
    Info info;
    const auto ak = s.analyse(A, c, info);
    ASSERT_NE(ak.get(), nullptr);
    FactorKeep fk;
    NumericWorkspace nws;
    ASSERT_EQ(s.factor(*ak, A, c, info, fk, nws), FactorStatus::Success);
    ASSERT_GE(fk.solve_threads, 4) << "premise: a solve on several threads";
    const std::size_t n = static_cast<std::size_t>(A.n);
    std::vector<double> b(n);
    for (std::size_t i = 0; i < n; ++i) b[i] = std::sin(0.017 * static_cast<double>(i)) + 0.5;  // residual()'s

    // Whether tree_solve ran, and that it left its vectors as it needs them.
    bool tree = false;
    const auto check_updates = [&](const SolveWorkspace &ws) {
        for (const auto &t : ws.threads)
            if (const double *const u = t.updates.data()) {
                tree = true;
                EXPECT_EQ(std::count_if(u, u + n, [](double v) { return v != 0.0; }), 0);
            }
    };
    // Whether the solve was refused.
    const auto solve = [&](std::vector<double> &x, const Control &ctrl, SolveWorkspace &ws, long fail_from) {
        bool refused = false;
        g_count.store(0);
        g_fail_from.store(fail_from);
        g_armed.store(true);
        int rc = 0;
        try {
            rc = s.solve(fk, ctrl, info, x.data(), static_cast<int>(n), 1, ws);
        } catch (const std::exception &) {  // bad_alloc, or system_error for a thread
            refused = true;
        }
        g_armed.store(false);
        EXPECT_EQ(rc, 0);
        return refused;
    };
    constexpr long kNever = std::numeric_limits<long>::max();
    for (const bool used : {false, true}) {  // a workspace that has solved on fewer threads
        SCOPED_TRACE(used ? "used workspace" : "new workspace");
        int failures = 0;
        for (long k = 0, total = 1; k < total; ++k) {
            SCOPED_TRACE(("allocations fail from " + std::to_string(k)).c_str());
            SolveWorkspace ws;
            std::vector<double> x = b;
            if (used) { ASSERT_FALSE(solve(x, two, ws, kNever)); }
            x = b;
            const bool refused = solve(x, c, ws, k);
            check_updates(ws);
            failures += refused;
            if (refused && tree) { ASSERT_EQ(std::memcmp(x.data(), b.data(), n * sizeof(double)), 0); }
            x = b;
            ASSERT_FALSE(solve(x, c, ws, kNever));
            check_updates(ws);
            ASSERT_LT(residual(A, x), 1e-10);
            if (k == 0) {  // how many there are
                SolveWorkspace other;
                x = b;
                if (used) { ASSERT_FALSE(solve(x, two, other, kNever)); }
                x = b;
                ASSERT_FALSE(solve(x, c, other, kNever));
                total = g_count.load();
            }
        }
        EXPECT_GT(failures, 5);
        SolveWorkspace ws;
        std::vector<double> x = b;
        SolvePool::set_test_refuse_threads(true);
        EXPECT_TRUE(solve(x, c, ws, kNever));
        SolvePool::set_test_refuse_threads(false);
        if (tree) { EXPECT_EQ(std::memcmp(x.data(), b.data(), n * sizeof(double)), 0); }
        x = b;
        ASSERT_FALSE(solve(x, c, ws, kNever));
        EXPECT_LT(residual(A, x), 1e-10);
    }
    EXPECT_EQ(tree, kernels && SMF_SOLVE_KERNELS != 0 && (!SMF_KERNEL_VARIANTS || avx2_kernels()))
        << "premise: which of the two solves this was, the threaded one of the kernels: " << tree;
}

TEST(OutOfMemory, ThreadedSolve) {
    if (deterministic_mode(Control{})) GTEST_SKIP() << "an SMF_DETERMINISTIC build solves on one thread";
    for (const bool kernels : {true, false}) {
        SCOPED_TRACE(kernels ? "solve kernels" : "without the solve kernels");
        sweep_threaded_solve(kernels);
    }
}

// The same solve on a processor without AVX2.
TEST(OutOfMemory, ThreadedSolveBaselineKernels) {
    if (deterministic_mode(Control{})) GTEST_SKIP() << "an SMF_DETERMINISTIC build solves on one thread";
    if (!use_kernel_isa("baseline")) GTEST_SKIP() << "a build that has AVX2 anyway";
    sweep_threaded_solve(true);
    use_kernel_isa("");
}

// The older tree-parallel engines (Control::tree_parallel).
TEST(OutOfMemory, TaskTreeEngines) {
    Control c = control(MatrixType::RealSymmetricIndefinite, 4, true);
    c.deterministic = false;
    c.tree_parallel = true;
    sweep(laplacian_2d(60), c, false);
    c.matrix_type = MatrixType::RealSymmetricPositiveDefinite;
    sweep(laplacian_2d(60), c, false);
}

TEST(OutOfMemory, PosdefTreeParallel) {
    sweep(laplacian_2d(120), control(MatrixType::RealSymmetricPositiveDefinite, 8, true), false);
}

// The status is that of the last factorization: a matrix that is not positive
// definite is reported as such after one that ran out of memory.
TEST(OutOfMemory, StatusIsPerFactorization) {
    CscLower A = laplacian_2d(60);
    const Control c = control(MatrixType::RealSymmetricPositiveDefinite, 1, true);
    Solver s;
    Info info;
    const auto ak = s.analyse(A, c, info);
    ASSERT_NE(ak.get(), nullptr);
    FactorKeep fk;
    NumericWorkspace ws;
    g_count.store(0);
    g_fail_from.store(0);
    g_armed.store(true);
    const FactorStatus st = s.factor(*ak, A, c, info, fk, ws);
    g_armed.store(false);
    ASSERT_NE(st, FactorStatus::Success);
    ASSERT_EQ(info.status, ErrorCode::AllocationError);
    for (double &v : A.values) v = -v;
    EXPECT_EQ(s.factor(*ak, A, c, info, fk, ws), FactorStatus::NotPositiveDefinite);
    EXPECT_NE(info.status, ErrorCode::AllocationError);
}

// One right-hand side: the subtrees, then the top of the tree front by front.
// Many: a block of columns per thread.
TEST(OutOfMemory, Solve) {
    const CscLower A = opf_like_kkt(20000, 8000, 1);
    for (const int threads : {1, 8})
        for (const int nrhs : {1, 32}) {
            const std::string at = std::to_string(threads) + " threads, " + std::to_string(nrhs) + " right-hand sides";
            SCOPED_TRACE(at.c_str());
            Control c = control(MatrixType::RealSymmetricIndefinite, threads, true);
            c.deterministic = false;  // that mode solves on one thread
            c.solve_parallel_min_entries = 0;
            sweep_solve(A, c, nrhs);
        }
}
