// The threaded solve of one right-hand side (tree_solve) and the pool job it
// runs in.

#include "../benchmarks/common/validation.hpp"
#include "kkt_test_matrices.hpp"
#include "optional_libraries.hpp"
#include "parallel/tree_solve.hpp"
#include "smf/control.hpp"
#include "smf/determinism.hpp"
#include "smf/info.hpp"
#include "smf/ipm_session.hpp"
#include "smf/solve_pool.hpp"
#include "smf/solver.hpp"
#include "smf/workspace.hpp"
#include "solve_kernels.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

using namespace smf;

// Every piece of an open job's work is done once, no call is left when the job
// returns, and jobs of the other kind in between are not disturbed. The pieces
// are so small that workers put their shares back while the job ends.
TEST(SolvePool, OpenJobsAndPlainJobsInTurn) {
  SolvePool pool(6);
  for (int rep = 0; rep < 3000; ++rep) {
    const int team = 1 + rep % 7;  // of 7: more than the pool has
    std::vector<std::atomic<int>> runs(rep % 2 == 0 ? 64 : 3);
    const int pieces = static_cast<int>(runs.size());
    std::atomic<int> next{0}, left{pieces}, inside{0}, outsiders{0}, callers{0};
    pool.run_open([&](int t) {
      inside.fetch_add(1);
      if (t >= team) outsiders.fetch_add(1);
      if (t == 0) callers.fetch_add(1);
      for (int i; (i = next.fetch_add(1)) < pieces;) {
        runs[static_cast<std::size_t>(i)].fetch_add(1);
        left.fetch_sub(1);
        if (rep % 5 == 0) pool.call_workers();
      }
      while (t == 0 && left.load() > 0) std::this_thread::yield();
      inside.fetch_sub(1);
    }, team);
    ASSERT_EQ(inside.load(), 0);
    ASSERT_EQ(outsiders.load(), 0);
    ASSERT_EQ(callers.load(), 1);
    for (const auto &r : runs) ASSERT_EQ(r.load(), 1);
    if (rep % 3 == 0) {
      std::atomic<int> all{0};
      pool.run([&](int) { all.fetch_add(1); });
      ASSERT_EQ(all.load(), 6);
    }
  }
}

// Workers that found nothing to do, and have fallen asleep since, come back
// when there is work again.
TEST(SolvePool, OpenJobCallsItsWorkersAgain) {
  SolvePool pool(4);
  for (const int pause_us : {0, 100, 3000}) {
    SCOPED_TRACE("pause of " + std::to_string(pause_us) + " us");
    std::atomic<int> offered{0}, done{0};
    pool.run_open([&](int t) {
      if (t != 0) {
        for (int n = offered.load(); n > 0;)
          if (offered.compare_exchange_weak(n, n - 1)) done.fetch_add(1);
        return;
      }
      for (int round = 1; round <= 20; ++round) {
        std::this_thread::sleep_for(std::chrono::microseconds(pause_us));
        offered.fetch_add(3);  // only the workers do it
        pool.call_workers();
        while (done.load() < 3 * round) std::this_thread::yield();
      }
    }, 4);
    EXPECT_EQ(done.load(), 60);
  }
}

// Jobs after pauses in which the workers still poll, and after longer ones.
TEST(SolvePool, AwakePoolRunsEveryShare) {
  SolvePool pool(4);
  pool.stay_awake();
  for (const int pause_us : {0, 200, 3000})
    for (int rep = 0; rep < 20; ++rep) {
      std::this_thread::sleep_for(std::chrono::microseconds(pause_us));
      std::atomic<int> all{0};
      if (rep % 2 == 0) {
        pool.run([&](int) { all.fetch_add(1); });
        ASSERT_EQ(all.load(), 4);
      } else {
        pool.run_open([&](int t) { if (t == 0) all.fetch_add(1); }, 4);
        ASSERT_EQ(all.load(), 1);
      }
    }
}

// No worker comes while the job runs: it returns without them, and when they
// come they take nothing of it, nor of the next job without running that.
TEST(SolvePool, OpenJobDoesNotWaitForLateWorkers) {
  static std::atomic<bool> hold;
  static std::atomic<int> tries;
  struct LetGo {
    ~LetGo() {
      hold = false;
      SolvePool::set_test_before_take(nullptr);
    }
  };
  SolvePool pool(4);
  const LetGo let_go;  // before the pool ends
  hold = true;
  tries = 0;
  SolvePool::set_test_before_take([](int) {
    tries.fetch_add(1);
    while (hold.load()) std::this_thread::sleep_for(std::chrono::microseconds(100));
  });
  std::atomic<int> late{0};
  pool.run_open([&](int t) {
    if (t != 0) late.fetch_add(1);
    // Every worker is at the door.
    while (t == 0 && tries.load() < 3) std::this_thread::yield();
  }, 4);
  EXPECT_EQ(late.load(), 0);
  hold = false;
  SolvePool::set_test_before_take(nullptr);
  for (int rep = 0; rep < 100; ++rep) {
    std::atomic<int> all{0};
    pool.run([&](int) { all.fetch_add(1); });
    ASSERT_EQ(all.load(), 4);
  }
  EXPECT_EQ(late.load(), 0);
}

#if SMF_SOLVE_KERNELS

namespace {

// x := the solution on `threads` threads: tree_solve on several. Deterministic
// mode's factors have no layout for it, and Solver::solve takes one thread.
void solve_on(const Solver &solver, const FactorKeep &fk, Control ctrl, std::vector<double> &x, int threads,
              SolveWorkspace &sws) {
  const int n = static_cast<int>(x.size());
  if (threads > 1 && !deterministic_mode(ctrl)) {
    tree_solve(fk, x.data(), n, threads, sws);
    return;
  }
  ctrl.num_threads = threads;
  Info info;
  ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), n, 1, sws), 0);
  if (deterministic_mode(ctrl)) { EXPECT_EQ(sws.pool, nullptr) << threads << " threads"; }
}

}  // namespace

// On one thread and on several, against the matrix and against a solve with
// two right-hand sides, which takes other kernels.
TEST(TreeSolve, SolvesLikeTheOtherKernels) {
  if (SMF_KERNEL_VARIANTS && !avx2_kernels()) GTEST_SKIP() << "the processor has no AVX2 and FMA";
  const CscLower V0 = cascade_kkt(90, 300, 2.5, 0.0), V1 = cascade_kkt(90, 300, 2.5, 1.5);  // the second with delayed pivots
  const CscLower O = opf_like_kkt(20000, 8000, 3);
  const std::vector<std::vector<const CscLower *>> runs = {{&V0, &V1, &V0}, {&O}};
  for (const bool scaled : {false, true})
    for (const auto &run : runs) {
      Control ctrl;
      ctrl.num_threads = 4;
      ctrl.auto_threads = false;  // small test trees
      ctrl.scaling = scaled ? ScalingMethod::Equilibration : ScalingMethod::None;
      ctrl.solve_parallel_min_entries = 0;
      Solver solver;
      Info info;
      const auto ak = solver.analyse(*run[0], ctrl, info);
      ASSERT_NE(ak.get(), nullptr);
      NumericWorkspace nws;
      SolveWorkspace sws;
      FactorKeep fk;
      for (const CscLower *A : run) {
        ASSERT_EQ(solver.factor(*ak, *A, ctrl, info, fk, nws), FactorStatus::Success);
        const int n = static_cast<int>(A->n);
        ASSERT_EQ(tree_solve_supported(fk, n), !deterministic_mode(ctrl));
        for (int rep = 0; rep < 4; ++rep) {
          std::vector<double> b(static_cast<std::size_t>(n));
          for (std::size_t i = 0; i < b.size(); ++i) b[i] = std::sin(0.013 * static_cast<double>(i) + rep) + 0.5;
          std::vector<double> x = b, other = b;
          other.insert(other.end(), b.begin(), b.end());
          Control one = ctrl;
          one.num_threads = 1;
          solve_on(solver, fk, ctrl, x, 1 + rep, sws);
          SolveWorkspace own;
          ASSERT_EQ(solver.solve(fk, one, info, other.data(), n, 2, own), 0);
          EXPECT_LT(bench::validate(*A, b, x, 1).eta_inf, 1e-12);
          double diff = 0.0, size = 0.0;
          for (std::size_t i = 0; i < x.size(); ++i) {
            diff = std::max(diff, std::abs(x[i] - other[i]));
            size = std::max(size, std::abs(other[i]));
          }
          EXPECT_LT(diff, 1e-9 * size);
        }
      }
    }
}

// Columns that a subtree delays into the top part, and factorizations whose
// small fronts take the analysis' row positions (from the second one on): the
// layout the solve reads covers those fronts too, on every number of threads.
TEST(TreeSolve, DelaysOutOfSubtreesAndMappedFronts) {
  SMF_NEEDS_AMD();
  if (deterministic_mode(Control{})) GTEST_SKIP() << "an SMF_DETERMINISTIC build has no parallel solve layout";
  if (SMF_KERNEL_VARIANTS && !avx2_kernels()) GTEST_SKIP() << "the processor has no AVX2 and FMA";
  const CscLower easy = cascade_kkt(90, 300, 2.5, 0.0), hard = cascade_kkt(90, 300, 2.5, 1.5);
  int delayed_out = 0;
  for (const int threads : {2, 4, 8}) {
    Control ctrl;
    ctrl.num_threads = threads;
    ctrl.auto_threads = false;  // small test trees
    ctrl.scaling = ScalingMethod::None;
    ctrl.scale_on_delay_ratio = -1.0;
    ctrl.solve_parallel_min_entries = 0;
    Solver solver;
    Info info;
    const auto ak = solver.analyse(easy, ctrl, info);
    ASSERT_NE(ak.get(), nullptr);
    NumericWorkspace nws;
    SolveWorkspace sws;
    FactorKeep fk;
    int round = 0;
    for (const CscLower *A : {&easy, &hard, &hard, &easy, &hard}) {
      SCOPED_TRACE(std::to_string(threads) + " threads, factorization " + std::to_string(round));
      ASSERT_EQ(solver.factor(*ak, *A, ctrl, info, fk, nws), FactorStatus::Success);
      const int n = static_cast<int>(A->n);
      if (round++ > 0) { EXPECT_GT(info.small_mapped_fronts, 100); }
      ASSERT_TRUE(tree_solve_supported(fk, n));
      // A task's unused D^-1 columns are those it delayed out of its subtree.
      const bool out = fk.dinv.size() > 3 * static_cast<std::size_t>(n);
      EXPECT_EQ(out, A == &hard);
      delayed_out += out;
      int max_f = 0;
      for (const SolveStep &st : fk.solve_steps) max_f = std::max(max_f, static_cast<int>(st.f));
      EXPECT_EQ(fk.solve_max_front, max_f);
      for (std::size_t i = 0; i < fk.solve_subtrees.size(); ++i) {
        EXPECT_GE(fk.solve_subtree_thread[i], 0);
        EXPECT_LT(fk.solve_subtree_thread[i], threads);
        // The parent holds the rows that the subtree's last front updates first.
        const SolveStep &root = fk.solve_steps[static_cast<std::size_t>(fk.solve_subtrees[i].second - 1)];
        const Int parent = fk.solve_subtree_parent[i];
        ASSERT_EQ(parent < 0, root.f == root.p);
        if (parent < 0) continue;
        const SolveStep &up = fk.solve_steps[static_cast<std::size_t>(fk.solve_top_begin + parent)];
        const Int *const rows = fk.solve_row_indices.data() + up.row_offset;
        for (int r = root.p; r < root.f; ++r)
          ASSERT_NE(std::find(rows, rows + up.f, fk.solve_row_indices.data()[root.row_offset + r]), rows + up.f);
      }
      std::vector<double> b(static_cast<std::size_t>(n));
      for (std::size_t i = 0; i < b.size(); ++i) b[i] = std::sin(0.013 * static_cast<double>(i)) + 0.5;
      std::vector<double> two = b;
      two.insert(two.end(), b.begin(), b.end());
      SolveWorkspace own;
      Control serial = ctrl;
      serial.num_threads = 1;
      ASSERT_EQ(solver.solve(fk, serial, info, two.data(), n, 2, own), 0);
      for (int rep = 0; rep < 20; ++rep) {
        std::vector<double> x = b;
        tree_solve(fk, x.data(), n, threads, sws);
        EXPECT_LT(bench::validate(*A, b, x, 1).eta_inf, 1e-12);
        double diff = 0.0, size = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
          diff = std::max(diff, std::abs(x[i] - two[i]));
          size = std::max(size, std::abs(two[i]));
        }
        ASSERT_LT(diff, 1e-9 * size);
      }
    }
  }
  EXPECT_GT(delayed_out, 0);
}

// A caller with several threads gets the one-thread solve, bit for bit, of a
// factor whose plan has no use for more than one.
TEST(TreeSolve, SerialPlanSolvesAsOneThread) {
  if (SMF_KERNEL_VARIANTS && !avx2_kernels()) GTEST_SKIP() << "the processor has no AVX2 and FMA";
  const CscLower A = cascade_kkt(90, 300, 2.5, 0.0);
  Control ctrl;
  ctrl.num_threads = 4;
  ctrl.solve_parallel_min_entries = 0;
  Solver solver;
  Info info;
  const auto ak = solver.analyse(A, ctrl, info);
  ASSERT_NE(ak.get(), nullptr);
  NumericWorkspace nws;
  FactorKeep fk;
  ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, nws), FactorStatus::Success);
  fk.solve_threads = 1;
  const int n = static_cast<int>(A.n);
  std::vector<double> x(static_cast<std::size_t>(n)), y;
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::cos(0.7 * static_cast<double>(i));
  y = x;
  SolveWorkspace several, single;
  ASSERT_EQ(solver.solve(fk, ctrl, info, x.data(), n, 1, several), 0);
  EXPECT_EQ(several.pool, nullptr);
  ctrl.num_threads = 1;
  ASSERT_EQ(solver.solve(fk, ctrl, info, y.data(), n, 1, single), 0);
  EXPECT_EQ(x, y);
}

// Inside an IpmSession the solve starts no threads of its own.
TEST(TreeSolve, SessionSolvesOnTheFactorizationsThreads) {
  if (SMF_KERNEL_VARIANTS && !avx2_kernels()) GTEST_SKIP() << "the processor has no AVX2 and FMA";
  const CscLower A = opf_like_kkt(20000, 8000, 3);
  Control ctrl;
  ctrl.num_threads = 4;
  ctrl.auto_threads = false;
  ctrl.solve_parallel_min_entries = 0;
  IpmSession session;
  ASSERT_EQ(session.analyse(A, {}, ctrl, IpmControl{}), ErrorCode::Success);
  ASSERT_EQ(session.factor(A.values), IpmFactorStatus::Ok);
  const int n = static_cast<int>(A.n);
  ASSERT_EQ(tree_solve_supported(session.factor_keep(), n), !deterministic_mode(ctrl));
  const long long before = SolvePool::threads_started();
  for (int rep = 0; rep < 3; ++rep) {
    std::vector<double> b(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = std::sin(0.31 * static_cast<double>(i) + rep);
    std::vector<double> x = b;
    ASSERT_EQ(session.solve(x.data(), n, 1, SolveJob::Full), 0);
    EXPECT_LT(bench::validate(A, b, x, 1).eta_inf, 1e-12);
  }
  EXPECT_EQ(SolvePool::threads_started(), before);
}

// Nothing of a right-hand side that is not finite reaches the next solve: the
// updates between threads are zero again, and what is left in the other
// scratch, on one thread too, is not used.
TEST(TreeSolve, NonFiniteRightHandSideLeavesNothingBehind) {
  if (SMF_KERNEL_VARIANTS && !avx2_kernels()) GTEST_SKIP() << "the processor has no AVX2 and FMA";
  const CscLower A = opf_like_kkt(20000, 8000, 3);
  Control ctrl;
  ctrl.num_threads = 4;
  ctrl.auto_threads = false;
  Solver solver;
  Info info;
  const auto ak = solver.analyse(A, ctrl, info);
  ASSERT_NE(ak.get(), nullptr);
  NumericWorkspace nws;
  SolveWorkspace sws;
  FactorKeep fk;
  ASSERT_EQ(solver.factor(*ak, A, ctrl, info, fk, nws), FactorStatus::Success);
  const int n = static_cast<int>(A.n);
  ASSERT_EQ(tree_solve_supported(fk, n), !deterministic_mode(ctrl));
  const std::vector<double> b(static_cast<std::size_t>(n), 1.0);
  for (const int threads : {1, 2, 4, 8})
    for (int rep = 0; rep < 12; ++rep) {
      SCOPED_TRACE(std::to_string(threads) + " threads");
      const double values[] = {std::nan(""), HUGE_VAL, 1e308};  // the last one's solution overflows
      std::vector<double> x = b;
      for (std::size_t i = 0; i < x.size(); i += 97) x[i] = values[rep % 3];
      solve_on(solver, fk, ctrl, x, threads, sws);
      for (const auto &t : sws.threads)
        if (const double *const u = t.updates.data()) {
          ASSERT_EQ(std::count_if(u, u + n, [](double v) { return v != 0.0; }), 0);
        }
      x = b;
      solve_on(solver, fk, ctrl, x, threads, sws);
      ASSERT_LT(bench::validate(A, b, x, 1).eta_inf, 1e-12);
    }
}

#endif  // SMF_SOLVE_KERNELS
