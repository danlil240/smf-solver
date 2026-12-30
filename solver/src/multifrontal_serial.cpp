#include "smf/multifrontal_serial.hpp"
#include "smf/solve_diag.hpp"
#include "smf/blas_thread_guard.hpp"
#include "smf/determinism.hpp"
#include "smf/ldlt_aptp.hpp"
#include "smf/ldlt_kernel.hpp"
#include "smf/solve_pool.hpp"
#include "parallel/chunk_arena.hpp"
#include "parallel/tile_tasks.hpp"
#include "parallel/thread_plan.hpp"
#include "front_assembly.hpp"
#include "small_front_maps.hpp"
#include "phase_trace.hpp"
#include "parallel/par_for.hpp"
#include "parallel/top_scheduler.hpp"

#include <algorithm>
#include <limits>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <thread>
#include <utility>
#include <span>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace smf {

namespace {
// Blocks taken from the root arenas by every factorization in the process
// (root_arena_blocks_taken).
std::atomic<long long> g_root_arena_blocks{0};
// Tests (set_late_phase1_thread_for_test): the pool thread whose subtree
// phase starts late, -1 for none; and the dealt tasks other threads took.
std::atomic<int> g_late_phase1_thread{-1};
std::atomic<long long> g_dealt_tasks_taken_over{0};
} // namespace

// Per-thread output and scratch of the tree-parallel path, kept in the
// NumericWorkspace so refactorizations reuse it.
// A contribution block outside the passes' stacks: a top front's, from the
// pool (given back once its parent read it), or a subtree root's, in the
// root arenas (values null, rows unused).
struct NodeBlock {
  std::unique_ptr<double[]> values;
  std::size_t cap = 0;
  std::vector<Int> rows;
  const double *v = nullptr;  // the block's values
  const Int *r = nullptr;     // and row ids
};

struct TreeParallelBuffers {
  // Reusable, uninitialised contribution-block buffers for the top of the
  // tree: a fresh zero-filled multi-MB allocation per front cost more than
  // the front itself (page faults), so a parent hands its children's
  // buffers back as soon as it has assembled them.
  struct BlockPool {
    std::mutex mtx;
    std::vector<std::pair<std::size_t, std::unique_ptr<double[]>>> free;
    std::unique_ptr<double[]> acquire(std::size_t need, std::size_t &cap) {
      std::unique_ptr<double[]> outgrown;
      {
        std::lock_guard<std::mutex> lk(mtx);
        std::size_t best = free.size(), largest = free.size();
        for (std::size_t i = 0; i < free.size(); ++i) {
          if (free[i].first >= need && (best == free.size() || free[i].first < free[best].first))
            best = i;
          if (largest == free.size() || free[i].first > free[largest].first) largest = i;
        }
        if (best < free.size()) {
          cap = free[best].first;
          auto buf = std::move(free[best].second);
          free.erase(free.begin() + static_cast<std::ptrdiff_t>(best));
          return buf;
        }
        // None is large enough: the largest one goes before the new one
        // comes, so there are never more buffers than blocks live at once.
        // Up the tree blocks grow, and every smaller buffer kept would stay
        // unused for the rest of the factorization.
        if (largest < free.size()) {
          outgrown = std::move(free[largest].second);
          free.erase(free.begin() + static_cast<std::ptrdiff_t>(largest));
        }
      }
      outgrown.reset();  // outside the lock: returning pages takes time
      cap = need;
      return std::unique_ptr<double[]>(new double[need]);
    }
    void release(std::unique_ptr<double[]> buf, std::size_t cap) {
      if (!buf) return;
      std::lock_guard<std::mutex> lk(mtx);
      free.emplace_back(cap, std::move(buf));
    }
  };
  BlockPool pool;
  // Subtree roots' contribution blocks (kRootBlockMinEntries): values and
  // row ids, reset by each factorization's phase 1.
  ChunkArena<double> root_values;
  ChunkArena<Int> root_rows;
  // EarlyGate on the subtree engine: each supernode's reported front work
  // (-1: not yet), reset per armed factorization; grown, never shrunk.
  std::unique_ptr<std::atomic<long long>[]> early_works;
  std::size_t early_works_cap = 0;
  struct Thread {
    // This thread's factor values and row ids (one slice each), gathered into
    // the FactorKeep after the factorization.
    FactorStore<double> fv;
    FactorStore<Int> sri;
    std::vector<double> cbv, work;
    std::vector<Int> cbr, pos, rows, cmap;
    std::vector<int8_t> tags;
    std::vector<SolveStep> steps;
    std::vector<DiagSolveEntry> diag;
    std::vector<std::pair<Int, std::size_t>> marks;
    TileWorkspace tiles;
  };
  std::vector<Thread> threads;
  // Deterministic mode, serial path: tile-task scratch of the main pass.
  TileWorkspace serial_tiles;
  // The last partition of the tree (partition_subtrees with a delay budget,
  // else partition_tasks) with what it depends on: the analysis, the
  // thread count and which of the two. Refactorizations of an analysis
  // reuse it instead of walking the tree again.
  struct Partition {
    // Kept between calls (and across refactorizations): O(ns) memory.
    std::uint64_t analysis = 0;  // AnalysisKeep::serial; 0: none
    std::size_t ns = 0;
    int threads = 0;
    bool budget = false;
    bool front_costs = false;  // Control::thread_plan_front_costs of the task partition
    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    std::vector<std::uint8_t> top;
    // Control::top_critical_shares: each top front's remaining path cost to
    // the root (local top order), rebuilt with the partition or when the
    // plan re-plans from realized sizes.
    std::vector<double> top_priority;
    bool priority_ok = false;
    bool priority_realized = false;  // built from realized front sizes
    double priority_total = 0.0;     // their realized total (0: symbolic)
    // Where every front's solve step goes: the tasks' fronts task by task,
    // each task's in postorder, then the top fronts in postorder (a
    // topological order). Filled for the first tree-parallel factorization.
    bool places_ok = false;
    std::vector<std::size_t> task_step;  // per task: the fronts of the tasks before it
    std::vector<Int> task_parent;        // per task: its root's parent as a top step, from top_begin on (-1: none)
    std::vector<LongInt> task_col;       // per task: their columns
    LongInt task_cols = 0;               // the columns of all tasks' fronts,
    LongInt all_cols = 0;                // and of all fronts
    std::size_t top_begin = 0;           // the first top front's step
    std::vector<Int> top_nodes;          // local index -> supernode
    std::vector<Int> top_parent;         // local index -> its parent's (-1: a root)
    std::vector<std::size_t> top_step;   // local index -> its step, from top_begin on
    std::vector<Int> step_parent;        // the same tree over the top steps
  };
  Partition partition;
  // The tree walks of the thread plan and the partition (tree_view's
  // arrays, subtree_sums), refilled in place for each new analysis: fresh
  // O(ns) buffers page-faulted on every cold call (about 1 ms of plan and
  // partition on boyd2, ns ~ 93k). Both share one view and one set of sums.
  std::vector<Int> view_parent;
  std::vector<double> view_work;
  std::vector<std::uint8_t> view_split;
  SubtreeSums sums;
  // With Control::thread_plan_front_costs the plan's view prices fronts in
  // time; the delay-budget regions keep this flops-only view (they decide
  // numerics).
  std::vector<Int> budget_view_parent;
  std::vector<double> budget_view_work;
  std::vector<std::uint8_t> budget_view_split;
  SubtreeSums budget_sums;
  // The tree-parallel path's per-supernode contribution blocks outside the
  // passes' stacks, kept between factorizations (a block is read only once
  // this factorization has written it: cb_owner, reset per call, says so).
  std::vector<NodeBlock> node_blocks;
  // Each supernode's position in the postorder, for the analysis it was
  // built for (a function of the analysis alone).
  // Shared with the factors whose D entries still wait for their merge.
  std::shared_ptr<const std::vector<std::size_t>> post_pos;
  std::uint64_t post_pos_analysis = 0;
  // Control::cached_solve_layout: the last tree-parallel solve layout's top
  // tree, every front's solve step size (p, f), the top steps' rows, and what
  // was derived from them. analysis 0: none. The sizes are kept as an
  // order-independent 64-bit fingerprint of every (supernode, p, f)
  // (FrontPass::pf_hash, summed): one comparison instead of an O(ns) array.
  struct SolveLayoutCache {
    std::uint64_t analysis = 0;
    int threads = 0;
    std::uint64_t gen = 0;
    std::vector<Int> top_parent;
    std::uint64_t pf_hash = 0;
    std::vector<Int> top_rows;
    int solve_threads = 1;
    double solve_speedup = 1.0;
    bool rows_valid = false;
  };
  SolveLayoutCache layout;
};

namespace {

// One pass over a sequence of fronts: where it writes and its scratch. The
// serial path is a single pass bound to the FactorKeep and the workspace;
// the tree-parallel path runs one pass per thread over whole subtrees, then
// the serial pass over the top of the tree.
struct FrontPass {
  FrontPass() {}  // user-provided: a vector of passes would zero the buffers below first
  FactorSlice<double> *fv = nullptr;   // factor values; fronts are assembled in place here
  FactorSlice<Int> *sri = nullptr;     // solve row indices
  std::vector<SolveStep> *steps = nullptr;
  std::vector<DiagSolveEntry> *diag = nullptr;
  // Tree-parallel only: (front, end offset in *diag) after each front this
  // pass factored, so the passes' D entries can be merged in elimination order.
  std::vector<std::pair<Int, std::size_t>> *diag_marks = nullptr;
  std::vector<double> *cbv = nullptr;  // contribution stack: packed lower blocks
  std::vector<Int> *cbr = nullptr;     // contribution stack: row ids
  std::vector<Int> *rows = nullptr;
  std::vector<Int> *cmap = nullptr;
  std::vector<AssemblyChild> asm_kids;  // parallel assembly: the children's blocks
  std::vector<int8_t> *tags = nullptr;
  std::vector<double> *work = nullptr;
  Int *pos = nullptr;        // row -> front position, -1 between fronts
  TileWorkspace *tiles = nullptr; // tile-task scratch (top of the tree only)
  std::size_t fo = 0, ro = 0, cv_top = 0, cr_top = 0;
  SerialFactorStats st;
  // Tree-parallel under a work limit: how much of st.front_work the threads'
  // shared count (FactorContext::work_shared) already holds.
  long long work_counted = 0;
  int64_t growths = 0;
  // Tree-parallel: over the fronts this pass factored, the sum of their size
  // fingerprints (front_print), their pivots and the most of one front.
  std::uint64_t pf_hash = 0;
  LongInt pivots = 0;
  int max_p = 0;
  // Small-front buffers (Control::small_front_kernels): a front of at most
  // kSmallFrontMax rows is assembled and factored in one of these, in the
  // small-front layout (ldlt_factor_small_front), and only its L columns are
  // copied to the factor. When its parent is the next front this pass
  // processes, its contribution block stays in the buffer (node = the front)
  // and the parent assembles straight from it, with no stack copy. The
  // parent itself uses the other buffer, so a delay-budget retry can
  // assemble it again from the intact child block.
  struct SmallBuf {
    alignas(64) double v[kSmallFrontMax * kSmallFrontMax];
    Int rows[kSmallFrontMax];  // the held block's row ids
    Int node = -1;             // supernode whose contribution block is held, or -1
    int ld = 0;                // leading dimension of v while held
    int off = 0;               // the held block starts at row and column off
  };
  SmallBuf sbuf[2];
  // Row positions of the small fronts (small_front_maps.hpp), or null: every
  // front builds its row list and maps (process_front).
  const SmallFrontMaps *small_maps = nullptr;
};

// A front's size (p pivots of f rows) as 64 mixed bits: summed over the
// fronts, a fingerprint that does not depend on which thread ran which.
std::uint64_t front_print(Int s, int p, int f) {
  std::uint64_t x = static_cast<std::uint64_t>(static_cast<std::uint32_t>(s)) * 0x9E3779B97F4A7C15ull ^
                    (static_cast<std::uint64_t>(static_cast<std::uint32_t>(p)) << 32 | static_cast<std::uint32_t>(f));
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  return x;
}

// The conditional early stop of a work-limited factorization
// (EarlyWorkStop, Control::scale_on_delay_early_ratio), decided over the
// fronts in postorder whatever order they run in. Each front reports its
// work w before it runs (reach); a cursor walks the postorder over the
// works reported so far, summing them (done) and the fronts' delay-free
// work (free_done, the front included); at the front where done <= at <
// done + w it decides once: stop iff (done + w) / free_done > proj. The
// works are those of the finished factorization, so the decision is a
// function of the factor alone: the same at every thread count in
// deterministic mode. The serial engine reaches the fronts in postorder
// (the cursor is the front itself). On the subtree engine the threads
// store their fronts' works (`works`, per supernode) and add them to a
// shared total; while the total is at most `at` no postorder prefix can
// have crossed (a prefix's sum is at most the total reported), so the
// report returns without the lock. The last front of the crossing prefix
// to report finds the total past `at` and walks the cursor under the lock
// (the acq_rel adds publish the works stored before them), so a reached
// crossing is always decided. The front whose report makes it stop is not
// factored (any front, on the subtree engine). At > 1 thread a crossing
// inside a phase-1 subtree that comes after a top front in postorder is
// decided only once phase 2 has reported that top front.
class EarlyGate {
 public:
  // `works`: the subtree engine's per-supernode slots (null: serial or unordered).
  // `unordered`: when true (threads > 1, non-deterministic), decide directly from
  // the running totals of reported fronts instead of waiting on a postorder prefix
  // (which stalls on the first top front during Phase 1).
  EarlyGate(const AnalysisKeep &keep, const EarlyWorkStop &e, long long at,
            std::atomic<long long> *works, bool unordered = false)
      : keep_(keep), at_(at), proj_(e.proj), works_(works), unordered_(unordered) {
    if (works_ != nullptr && !unordered_)
      for (std::size_t s = 0; s < keep.supernodes.size(); ++s)
        works_[s].store(-1, std::memory_order_relaxed);
  }

  // Supernode s, about to run with work w: true = stop the factorization.
  bool reach(Int s, long long w) {
    if (verdict_.load(std::memory_order_acquire) != kOpen) return stopped();
    if (unordered_) {
      const long long f = static_cast<long long>(keep_.front_size(s));
      const long long wf =
          static_cast<long long>(keep_.supernodes[static_cast<std::size_t>(s)].width()) * f * f;
      const long long tf = total_free_.fetch_add(wf, std::memory_order_relaxed) + wf;
      const long long tw = total_.fetch_add(w, std::memory_order_relaxed) + w;
      if (tw > at_ && static_cast<double>(tw) > proj_ * static_cast<double>(tf)) {
        verdict_.store(kStop, std::memory_order_release);
        return true;
      }
      return stopped();
    }
    if (works_ == nullptr) {  // the serial engine: s is the cursor's front
      assert(keep_.postorder[cursor_] == s);
      step(w);
      return stopped();
    }
    works_[static_cast<std::size_t>(s)].store(w, std::memory_order_relaxed);
    if (total_.fetch_add(w, std::memory_order_acq_rel) + w <= at_) return false;
    std::lock_guard<std::mutex> lock(mu_);
    const std::size_t ns = keep_.postorder.size();
    while (verdict_.load(std::memory_order_relaxed) == kOpen && cursor_ < ns) {
      const long long wk =
          works_[static_cast<std::size_t>(keep_.postorder[cursor_])].load(std::memory_order_relaxed);
      if (wk < 0) break;
      step(wk);
    }
    return stopped();
  }

 private:
  static constexpr int kOpen = 0, kStop = 2;
  bool stopped() const { return verdict_.load(std::memory_order_acquire) == kStop; }
  // The front at the cursor, with work w.
  void step(long long w) {
    const Int s = keep_.postorder[cursor_];
    const double f = static_cast<double>(keep_.front_size(s));
    free_done_ += static_cast<double>(keep_.supernodes[static_cast<std::size_t>(s)].width()) * f * f;
    done_ += w;
    if (done_ > at_ && static_cast<double>(done_) > proj_ * free_done_) {
      verdict_.store(kStop, std::memory_order_release);
    }
    ++cursor_;
  }

  const AnalysisKeep &keep_;
  long long at_;
  double proj_;
  std::atomic<long long> *works_;     // subtree engine (det): reported works, -1 none yet
  bool unordered_ = false;
  std::atomic<long long> total_{0};   // subtree engine: sum of the reported works
  std::atomic<long long> total_free_{0};  // unordered mode: sum of delay-free works of reported fronts
  std::mutex mu_;
  std::size_t cursor_ = 0;  // postorder index of the next front to account
  long long done_ = 0;
  double free_done_ = 0.0;
  std::atomic<int> verdict_{kOpen};
};

struct FactorContext {
  const AnalysisKeep &keep;
  const Int *acp;
  const Int *ari;
  const double *av;
  const LdltKernelParams &prm;
  bool posdef;
  FactorKeep &fkeep;
  NumericWorkspace &ws;
  FrontPass *const *passes; // indexed by ws.cb_owner (>= 0)
  int *front_pass;          // per supernode: the pass that factored it
  // Contribution blocks kept per node (ws.cb_owner == -1): used where
  // stacks are not popped in order, so that no reader's block can move.
  std::vector<NodeBlock> *node_blocks;
  TreeParallelBuffers::BlockPool *pool;
  // Fallback static pivot (absolute; 0 = off): replaces prm.static_pivot in
  // a root front and in a front receiving more delays than its width.
  double fallback_static = 0.0;
  // APTP front kernel (Control::front_kernel): null = off. Used on fronts
  // that pivot with prm itself (not a fallback static front) and have at
  // least aptp_min_elig fully summed columns.
  const AptpParams *aprm = nullptr;
  int aptp_min_elig = 0;
  // Control::delay_budget (-1 = off) and the absolute static pivot of the
  // fronts that run after the budget is spent.
  int delay_budget = -1;
  double budget_static = 0.0;
  // Control::top_tiles: APTP parameters of the 2D tile tasks (null = off),
  // used on plain threshold fronts of >= tile_min rows processed
  // with a TileCtx (the top of the tree).
  const AptpParams *tile_aprm = nullptr;
  // Control::small_front_kernels: FrontPass::sbuf path for small fronts.
  bool small_fronts = false;
  // Work limit (scale on delay; -1 = off): a front whose own work would take
  // the count past it is not factored. work_shared: the threads' shared
  // count (null: the pass's own, the serial engine). A pass adds its work to
  // it in batches, so it can run behind by less than a batch per pass; the
  // passes' rest is added when the threads have joined.
  long long work_cap = -1;
  const std::atomic<long long> *work_shared = nullptr;
  // Tree-parallel: the top-part flags per supernode (null: the serial
  // engine), and the arenas where a phase-1 front whose parent is a top
  // front puts a contribution block of at least kRootBlockMinEntries.
  const std::uint8_t *top = nullptr;
  ChunkArena<double> *root_values = nullptr;
  ChunkArena<Int> *root_rows = nullptr;
  // The conditional early stop under the work limit (null: off).
  EarlyGate *early = nullptr;
  // Control::posdef_front_kernel = Lapack (SPD, not deterministic): fronts
  // of at least this many rows (Control::posdef_lapack_min_front) go to
  // posdef_factor_front_lapack instead; 0 = off.
  int posdef_lapack = 0;
  // Control::posdef_pivot_tol * n * eps (SPD; 0 = off): see raised_posdef_pivot.
  double posdef_tol = 0.0;
  // Tiled fronts' minimum rows (top_tile_min_front).
  int tile_min = kTopTileMinFront;
  // deterministic_mode(ctrl).
  bool det = false;
  // Control::parallel_front_assembly: top fronts of at least this many rows
  // with a share of 2 or more threads assemble in column blocks; 0 = off.
  int parallel_asm_min = 0;
  // Control::front_team_min_work: outside the top phase, a front of less work
  // (eligible columns x rows^2) runs its BLAS on one thread; 0 = off.
  double team_min_work = 0.0;
};

// The contribution block of a subtree root (its parent is in the top part)
// lives until the top phase reads it. On its pass's stack it would stay
// under every later task's fronts, so a pass's stack would grow to the sum
// of the root blocks of the tasks its thread took: on TSOPF_FS_b300_c3,
// 6203 roots, 1.9 GB in all, 280-450 MB per pass, and a pass grown again
// (a reallocation with a copy, then fresh pages) whenever a factorization
// deals the tasks differently, which stalled phase 1 by 30-50 ms. A root
// block of at least this many entries (32 KB) goes to the root arenas
// instead, whose size is the factorization's total whatever the deal;
// smaller ones stay on the stack (an arena block costs a lock, and trees
// of tens of thousands of tiny subtrees exist).
constexpr std::size_t kRootBlockMinEntries = std::size_t{1} << 12;

// Control::posdef_pivot_tol: the value that replaces the rejected pivot
// F(k, k) of an SPD front whose columns [0, k) are eliminated, or 0 when the
// matrix is not positive definite. With tol = rel_tol * A(k, k) (finite: an
// overflowed diagonal has no rounding level), a pivot in
// [-tol, 0] is rounding error if what is left of its column is too: in a
// semidefinite matrix a zero pivot has a zero column. The new value is the
// size of that error (the largest of |F(k, k)|, eps * A(k, k) and the
// column's entries scaled as sqrt(A(k, k) / A(i, i))), so the entries of L
// below it are at most 1 in the scaled matrix and the later pivots change by
// no more than the error did. Scaling A symmetrically does not change the
// decision.
double raised_posdef_pivot(const FactorContext &cx, const double *F, int f, int k, const Int *rows,
                           double rel_tol) {
  const auto diagonal = [&cx](Int j) {
    double d = 0.0;
    for (Int t = cx.acp[j]; t < cx.acp[j + 1]; ++t)
      if (cx.ari[t] == j) d += cx.av[t];
    return d;
  };
  const double *const col = F + static_cast<std::size_t>(k) * static_cast<std::size_t>(f);
  const double akk = diagonal(rows[k]);
  const double tol = rel_tol * akk;
  if (!(tol > 0.0) || !std::isfinite(tol) || !(col[k] >= -tol && col[k] <= 0.0))
    return 0.0;  // a NaN pivot too
  double v = std::max(-col[k], std::numeric_limits<double>::epsilon() * akk);
  for (int i = k + 1; i < f; ++i) {
    if (col[i] == 0.0) continue;
    const double aii = diagonal(rows[i]);
    if (!(aii > 0.0)) return 0.0;
    const double e = std::abs(col[i]) * std::sqrt(akk / aii);
    if (!(e <= tol)) return 0.0;
    v = std::max(v, e);
  }
  return v <= tol ? v : 0.0;
}

// Threads of a front at the top of the tree: its share of the BLAS-thread
// budget, and the pool's idle threads to recruit for its tile tasks.
struct TileCtx {
  int nthreads = 1;
  TileHelpers *helpers = nullptr;
};

// Running delay budget state (Control::delay_budget) of a sequence of
// fronts: the delays counted so far and whether the budget is spent (the
// count reached it, or a front would have taken it past it). Once spent,
// every further front of the sequence static-pivots.
struct BudgetState {
  int count = 0;
  bool spent = false;
};

// Written one past the APTP kernel's declared workspace and checked after
// it: a kernel that writes beyond aptp_work_size() fails the factorization
// with ErrorCode::InternalError (and an assert in debug builds).
constexpr double kWorkCanary = -1.2345678901234567e-300;

// dst[0, n) = src[0, n) for the short columns of small fronts, inline: a
// memmove call per column costs more than the copy.
inline void copy_short(const double *src, double *dst, std::size_t n) noexcept {
  std::size_t i = 0;
#if defined(__AVX2__)
  for (; i + 4 <= n; i += 4) _mm256_storeu_pd(dst + i, _mm256_loadu_pd(src + i));
#endif
  for (; i < n; ++i) dst[i] = src[i];
}

// The same for a front's row ids: a memmove call per front is a measurable
// share of a factorization made of small fronts. Long lists keep the library
// copy.
constexpr std::size_t kInlineCopyMax = 64;
inline void copy_ids(const Int *src, Int *dst, std::size_t n) noexcept {
  if (n > kInlineCopyMax) {
    std::copy(src, src + n, dst);
    return;
  }
  std::size_t i = 0;
#if defined(__AVX2__)
  static_assert(sizeof(Int) == 4);
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i)));
#endif
  for (; i < n; ++i) dst[i] = src[i];
}

// Kernel workspace (doubles) of a front: ldlt_factor_front's, or with APTP
// the larger of APTP's plus its canary and the TPP fallback's.
std::size_t front_work_need(int f, int num_elig, const LdltKernelParams &prm,
                            const AptpParams *aprm) {
  const std::size_t tpp = ldlt_schur_work_size(f, num_elig, prm);
  if (aprm == nullptr) return tpp;
  return std::max(tpp, aptp_work_size(f, num_elig, *aprm) + 1);
}

// Size-as-high-water-mark growth: only the excess beyond the previous size
// is value-initialised, and capacity grows geometrically.
template <class Vec> void grow(Vec &vec, std::size_t need, int64_t &growths) {
  if (vec.size() >= need) return;
  if (vec.capacity() < need) {
    ++growths;
    vec.reserve(std::max(need, vec.capacity() + vec.capacity() / 2));
  }
  vec.resize(need);
}

// A factor slice never shrinks here (its size past the pass's fill is the room
// the next front assembles in); it counts a growth when it moves to private
// memory (out of its reservation).
template <class T> void grow(FactorSlice<T> &s, std::size_t need, int64_t &growths) {
  if (s.size() >= need) return;
  const bool was = s.detached();
  if (!s.grow(need)) throw std::bad_alloc();
  if (s.detached() && (!was || s.size() > need)) ++growths;
}

// The front work counted so far, against FactorContext::work_cap: the pass's
// own, or the threads' shared count and what this pass has not added to it.
inline long long work_done(const FactorContext &cx, const FrontPass &P) {
  if (cx.work_shared == nullptr) return P.st.front_work;
  return cx.work_shared->load(std::memory_order_relaxed) + (P.st.front_work - P.work_counted);
}

inline void add_front_stats(SerialFactorStats &st, const LdltKernelResult &kr, long long front_work, int f) {
  st.inertia.positive += kr.inertia.positive;
  st.inertia.negative += kr.inertia.negative;
  st.inertia.zero += kr.inertia.zero;
  st.static_pivots += kr.static_pivots;
  st.max_growth = std::max(st.max_growth, kr.max_growth);
  st.flops += kr.flops;
  st.front_work += front_work;
  st.max_front = std::max(st.max_front, f);
}

// SerialFactorStats::tiny_pivot_fronts: s, when a pivot stored since entry
// diag0 vanishes (NumericWorkspace::tiny_pivot_below).
inline void note_tiny_pivots(const FactorContext &cx, FrontPass &P, Int s, std::size_t diag0) {
  const double below = cx.ws.tiny_pivot_below;
  if (below > 0.0 && std::any_of(P.diag->begin() + static_cast<std::ptrdiff_t>(diag0), P.diag->end(),
                                 [below](const DiagSolveEntry &e) { return vanishing_pivot(e, below); }))
    P.st.tiny_pivot_fronts.push_back(s);
}

inline void put_diag(DiagSolveEntry *e, int8_t tag, int8_t was_zero, Int row0, Int row1, double d00,
                     double d10, double d11) {
  e->tag = tag;
  e->was_zero = was_zero;
  e->row0 = row0;
  e->row1 = row1;
  e->d00 = d00;
  e->d10 = d10;
  e->d11 = d11;
}

// Stores the pivot columns [0, p_store) of the small front s (Fa, leading
// dimension lda, the small-front layout) at F (leading dimension f), one pass
// per column: L below the diagonal, D as FactorKeep::inline_d keeps it, zeros
// above, and one DiagSolveEntry per pivot. Returns whether D is finite. The
// same values as process_front's loops for the larger fronts.
bool store_small_pivots(const FactorContext &cx, FrontPass &P, Int s, const double *Fa, std::size_t lda,
                        double *F, int f, int p_store, const Int *rows, const int8_t *tags) {
  const std::size_t uf = static_cast<std::size_t>(f);
  std::vector<DiagSolveEntry> &diag = *P.diag;
  const std::size_t diag0 = diag.size();
  diag.resize(diag0 + static_cast<std::size_t>(p_store));
  DiagSolveEntry *de = diag.data() + diag0;
  bool finite = true;
  double d10 = 0.0;
#if defined(__AVX2__)
  alignas(32) static constexpr long long kKeepFrom[4][4] = {
      {-1, -1, -1, -1}, {0, -1, -1, -1}, {0, 0, -1, -1}, {0, 0, 0, -1}};
#endif
  for (int c = 0; c < p_store; ++c) {
    const std::size_t uc = static_cast<std::size_t>(c);
    const double *const src = Fa + uc * lda;
    double *const dst = F + uc * uf;
    const int8_t tag = tags[c];
    if (tag == 0) {
      put_diag(de++, 1, 1, rows[c], 0, 0.0, 0.0, 0.0);
      std::fill_n(dst, uf, 0.0);
      continue;
    }
#if defined(__AVX2__)
    // Whole vectors: up to 3 doubles past the column's end, which the next
    // column's store overwrites (or, after the last one, the front's dead
    // trailing block). The last column of a square L has no room there.
    if (uc + 1 < uf) {
      const std::size_t r0 = uc & ~std::size_t{3};
      std::size_t r = 0;
      for (; r < r0; r += 4) _mm256_storeu_pd(dst + r, _mm256_setzero_pd());
      const __m256d from_diagonal =
          _mm256_castsi256_pd(_mm256_load_si256(reinterpret_cast<const __m256i *>(kKeepFrom[uc & 3])));
      _mm256_storeu_pd(dst + r, _mm256_and_pd(from_diagonal, _mm256_load_pd(src + r)));
      for (r += 4; r < uf; r += 4) _mm256_storeu_pd(dst + r, _mm256_load_pd(src + r));
    } else {
      std::fill_n(dst, uc, 0.0);
      dst[uc] = src[uc];
    }
#else
    std::fill_n(dst, uc, 0.0);
    std::copy(src + uc, src + uf, dst + uc);
#endif
    if (tag == 1) {
      put_diag(de++, 1, 0, rows[c], 0, src[uc], 0.0, 0.0);
      finite = finite && is_finite_fast(src[uc]);
    } else if (tag == 2) {
      d10 = src[uc + 1];
      const double d11 = src[lda + uc + 1];
      put_diag(de++, 2, 0, rows[c], rows[c + 1], src[uc], d10, d11);
      ++P.st.two_by_two_pivots;
      finite = finite && is_finite_fast(src[uc]) && is_finite_fast(d10) && is_finite_fast(d11);
      dst[uc + 1] = 0.0;
    } else {  // the second column of a 2x2 block
      dst[uc - 1] = d10;
    }
  }
  diag.resize(static_cast<std::size_t>(de - diag.data()));
  note_tiny_pivots(cx, P, s, diag0);
  return finite;
}

// Contribution blocks of at least this many rows are copied out on the
// front's team when it assembled in parallel; smaller ones cost less than
// waking the team.
constexpr int kParallelBlockCopyMin = 128;

// Hands the Schur complement of the front s (rows and columns [p_store, f) of
// Fa, delayed columns first) to its parent: in the small-front buffer `sb`
// (-1: not a small front) when the parent is next, on P's stack, or in its own
// node buffer when stacks are not popped. `threads`: the team that assembled
// the front.
void push_contribution(const FactorContext &cx, FrontPass &P, int me, Int s, bool pop, Int next, int sb,
                       const double *Fa, std::size_t lda, const Int *rows, int f, int p_store,
                       int num_elig, int threads) {
  NumericWorkspace &ws = cx.ws;
  SerialFactorStats &st = P.st;
  const std::size_t si = static_cast<std::size_t>(s);
  const Supernode &sn = cx.keep.supernodes[si];
  const bool is_root = sn.parent == -1;
  const bool small = sb >= 0;
  const int q = f - p_store;
  if (!is_root && q > 0 && small && pop && next == sn.parent) {
    // The parent is next: it assembles the block from the buffer.
    FrontPass::SmallBuf &h = P.sbuf[sb];
    h.node = s;
    h.ld = static_cast<int>(lda);
    h.off = p_store;
    copy_ids(rows + p_store, h.rows, static_cast<std::size_t>(q));
    ws.cb_owner[si] = me;
    ws.cb_value_off[si] = static_cast<LongInt>(P.cv_top);
    ws.cb_row_off[si] = static_cast<LongInt>(P.cr_top);
    ws.cb_size[si] = q;
    ws.cb_delayed[si] = num_elig - p_store;
    st.delayed += num_elig - p_store;
    ++st.small_front_handovers;
  } else if (!is_root && q > 0) {
    const std::size_t sq = static_cast<std::size_t>(q);
    double *dst;
    Int *dst_rows;
    const bool root_block = pop && cx.top != nullptr &&
                            cx.top[static_cast<std::size_t>(sn.parent)] != 0 &&
                            sq * (sq + 1) / 2 >= kRootBlockMinEntries;
    if (pop && !root_block) {
      grow(*P.cbv, P.cv_top + sq * (sq + 1) / 2, P.growths);
      grow(*P.cbr, P.cr_top + sq, P.growths);
      dst = P.cbv->data() + P.cv_top;
      dst_rows = P.cbr->data() + P.cr_top;
      ws.cb_owner[si] = me;
      ws.cb_value_off[si] = static_cast<LongInt>(P.cv_top);
      ws.cb_row_off[si] = static_cast<LongInt>(P.cr_top);
      P.cv_top += sq * (sq + 1) / 2;
      P.cr_top += sq;
    } else {
      NodeBlock &nb = (*cx.node_blocks)[si];
      if (root_block) {
        dst = cx.root_values->take(sq * (sq + 1) / 2);
        dst_rows = cx.root_rows->take(sq);
        g_root_arena_blocks.fetch_add(1, std::memory_order_relaxed);
      } else {
        nb.values = cx.pool->acquire(sq * (sq + 1) / 2, nb.cap);
        nb.rows.resize(sq);
        dst = nb.values.get();
        dst_rows = nb.rows.data();
      }
      nb.v = dst;
      nb.r = dst_rows;
      ws.cb_owner[si] = -1;
      ws.cb_value_off[si] = 0;
      ws.cb_row_off[si] = 0;
    }
    if (small) {
      for (int jj = 0; jj < q; ++jj) {
        const double *src = Fa + static_cast<std::size_t>(p_store + jj) * lda + (p_store + jj);
        copy_short(src, dst, static_cast<std::size_t>(q - jj));
        dst += q - jj;
      }
    } else {
      // A front assembled in parallel copies its block out on the same
      // team (front_assembly.hpp), when the block is worth splitting.
      const int copy_threads = q >= kParallelBlockCopyMin ? threads : 1;
      const std::size_t sp = static_cast<std::size_t>(p_store);
      copy_contribution_block(dst, Fa + sp * lda + sp, lda, q,
                              copy_threads);
      dst += sq * (sq + 1) / 2;
    }
    copy_ids(rows + p_store, dst_rows, sq);
    ws.cb_size[si] = q;
    ws.cb_delayed[si] = num_elig - p_store;
    st.delayed += num_elig - p_store;
  } else {
    ws.cb_size[si] = 0;
    ws.cb_delayed[si] = 0;
  }
}

// The front s when it is small and its children's blocks have the analysis'
// rows (else nothing happens and *done stays false: process_front takes it):
// its rows are the columns its children delayed, then the analysis' own, and
// P.small_maps knows where every entry and child row goes among those. The
// same factor as process_front's general path, bit for bit.
ErrorCode process_small_mapped_front(const FactorContext &cx, FrontPass &P, int me, Int s, Int next, bool *done) {
  const AnalysisKeep &keep = cx.keep;
  NumericWorkspace &ws = cx.ws;
  const SmallFrontMaps &maps = *P.small_maps;
  const std::size_t si = static_cast<std::size_t>(s);
  const std::span<const Int> frows = keep.front_rows(s);
  if (frows.size() > static_cast<std::size_t>(kSmallFrontMax)) return ErrorCode::Success;  // no maps
  const std::span<const Int> kids = keep.children(s);
  Int nd = 0;  // columns the children delayed: this front's first
  for (const Int c : kids) {
    const std::size_t ci = static_cast<std::size_t>(c);
    if (ws.cb_size[ci] - ws.cb_delayed[ci] != maps.blocks[ci].q) return ErrorCode::Success;
    nd += ws.cb_delayed[ci];
  }
  const std::size_t und = static_cast<std::size_t>(nd);
  const std::size_t sf = und + frows.size();
  if (sf > static_cast<std::size_t>(kSmallFrontMax)) return ErrorCode::Success;
  const Supernode &sn = keep.supernodes[si];
  const int f = static_cast<int>(sf);
  const int num_elig = nd + static_cast<int>(sn.width());
  const long long front_work = static_cast<long long>(num_elig) * f * f;
  if (cx.work_cap >= 0) {
    // process_front decides a stop, and the early gate counts there.
    if (cx.early != nullptr || work_done(cx, P) + front_work > cx.work_cap) return ErrorCode::Success;
  }
  *done = true;
  grow(*P.fv, P.fo + sf * sf, P.growths);
  grow(*P.sri, P.ro + sf, P.growths);
  double *const F = P.fv->data() + P.fo;
  // The kernel permutes the row list where the solve reads it. The delayed
  // columns' rows, the first nd, come with their children's blocks below.
  Int *const rows = P.sri->data() + P.ro;
  copy_ids(frows.data(), rows + und, frows.size());

  const int sb = P.sbuf[0].node >= 0 ? 1 : 0;
  assert(P.sbuf[sb].node < 0);
  double *const Fa = P.sbuf[sb].v;
  const std::size_t lda = static_cast<std::size_t>(small_front_ld(f));
  const std::size_t fe = (sf + 3) & ~std::size_t{3};
#if defined(__AVX2__)
  const __m256d zero = _mm256_setzero_pd();
  if (lda <= 8) {
    for (std::size_t r = 0; r < sf * lda; r += 4) _mm256_store_pd(Fa + r, zero);
  } else {
    for (std::size_t j = 0; j < sf; ++j)
      for (std::size_t r = j & ~std::size_t{3}; r < fe; r += 4) _mm256_store_pd(Fa + j * lda + r, zero);
  }
#else
  for (std::size_t j = 0; j < sf; ++j) std::fill_n(Fa + j * lda + j, fe - j, 0.0);
#endif

  const std::uint8_t *const entry_row = maps.entry_row.data();
  double *Fj = Fa + und * (lda + 1);  // entry_row counts from the front's own first row
  for (Int j = sn.col_start; j < sn.col_end; ++j, Fj += lda)
    for (Int k = cx.acp[j]; k < cx.acp[j + 1]; ++k) Fj[entry_row[k]] += cx.av[k];

  std::size_t new_cv_top = P.cv_top;
  std::size_t new_cr_top = P.cr_top;
  std::uint8_t shifted[kSmallFrontMax];
  Int first_delayed = 0;
  for (const Int c : kids) {
    const std::size_t ci = static_cast<std::size_t>(c);
    const std::size_t q = static_cast<std::size_t>(ws.cb_size[ci]);
    if (q == 0) continue;
    const std::uint8_t *map = maps.block_row.data() + maps.blocks[ci].at;
    const int b = P.sbuf[0].node == c ? 0 : (P.sbuf[1].node == c ? 1 : -1);
    if (nd > 0) {
      // The child's delayed columns come first in its block and, child after
      // child, in this front; the analysis' rows follow all of them.
      const Int cd = ws.cb_delayed[ci];
      const Int *const cr = b >= 0 ? P.sbuf[b].rows
                            : ws.cb_owner[ci] < 0
                                ? (*cx.node_blocks)[ci].r
                                : cx.passes[ws.cb_owner[ci]]->cbr->data() + ws.cb_row_off[ci];
      for (Int t = 0; t < cd; ++t) {
        rows[first_delayed] = cr[t];
        shifted[t] = static_cast<std::uint8_t>(first_delayed++);
      }
      for (std::size_t t = static_cast<std::size_t>(cd); t < q; ++t)
        shifted[t] = static_cast<std::uint8_t>(map[t - static_cast<std::size_t>(cd)] + nd);
      map = shifted;
    }
    if (b >= 0) {
      FrontPass::SmallBuf &h = P.sbuf[b];
      const std::size_t ld = static_cast<std::size_t>(h.ld);
      const double *cv = h.v + static_cast<std::size_t>(h.off) * (ld + 1);
      for (std::size_t jj = 0; jj < q; ++jj, cv += ld) {
        double *const Fc = Fa + map[jj] * lda;
        for (std::size_t ii = jj; ii < q; ++ii) Fc[map[ii]] += cv[ii];
      }
      h.node = -1;
    } else {
      const double *cv = ws.cb_owner[ci] < 0
                             ? (*cx.node_blocks)[ci].v
                             : cx.passes[ws.cb_owner[ci]]->cbv->data() + ws.cb_value_off[ci];
      for (std::size_t jj = 0; jj < q; ++jj) {
        double *const Fc = Fa + map[jj] * lda;
        for (std::size_t ii = jj; ii < q; ++ii) Fc[map[ii]] += *cv++;
      }
    }
    if (ws.cb_owner[ci] == me) {
      new_cv_top = std::min(new_cv_top, static_cast<std::size_t>(ws.cb_value_off[ci]));
      new_cr_top = std::min(new_cr_top, static_cast<std::size_t>(ws.cb_row_off[ci]));
    }
  }
  P.cv_top = new_cv_top;
  P.cr_top = new_cr_top;

  int8_t tags[kSmallFrontMax];
  const LdltKernelResult kr =
      ldlt_factor_small_front(Fa, static_cast<int>(lda), f, num_elig, rows, cx.prm, tags);
  const bool is_root = sn.parent == -1;
  const int p = kr.num_accepted;
  int zero_cols = 0;
  if (!is_root && p < num_elig)
    zero_cols = ldlt_collect_zero_columns(Fa, static_cast<int>(lda), f, p, num_elig, rows, cx.prm.eff_small);
  const int p_store = is_root ? num_elig : p + zero_cols;
  for (int c = p; c < p_store; ++c) tags[c] = 0;

  SerialFactorStats &st = P.st;
  add_front_stats(st, kr, front_work, f);
  st.inertia.zero += p_store - p;
  ++st.small_mapped_fronts;
  if (!ws.realized_rows.empty()) {
    ws.realized_rows[si] = f;
    ws.realized_pivots[si] = p;
  }
  const bool finite_d = store_small_pivots(cx, P, s, Fa, lda, F, f, p_store, rows, tags);
  P.steps->push_back(SolveStep{});
  SolveStep &step = P.steps->back();
  cx.fkeep.front_pivots[si] = p_store;
  cx.fkeep.factor_col_ptr[si] = static_cast<LongInt>(P.fo);
  step.row_offset = static_cast<LongInt>(P.ro);
  step.factor_offset = static_cast<LongInt>(P.fo);
  step.p = p_store;
  step.f = f;
  P.fo += sf * static_cast<std::size_t>(p_store);
  P.ro += sf;
  push_contribution(cx, P, me, s, /*pop=*/true, next, sb, Fa, lda, rows, f, p_store, num_elig, 1);
  return finite_d ? ErrorCode::Success : ErrorCode::IllegalValue;
}

// Assemble, factor and store supernode s with pass P (index `me` in
// cx.passes). Children's contribution blocks are read from whichever pass
// produced them; with `pop` (postorder passes, where they are the top of the
// stack) blocks on P's own stack are popped. `bs` (null: no budget) is the
// delay budget state of the sequence s belongs to, updated by this front.
// `next` is the front P processes right after s (-1: none or unknown): a
// small front whose parent it is hands its contribution block over in
// P.sbuf.
ErrorCode process_front(const FactorContext &cx, FrontPass &P, int me, Int s, bool pop,
                        BudgetState *bs, const TileCtx *tc = nullptr, Int next = -1) {
  const AnalysisKeep &keep = cx.keep;
  NumericWorkspace &ws = cx.ws;
  FactorKeep &fkeep = cx.fkeep;
  const std::size_t si = static_cast<std::size_t>(s);
  const Supernode &sn = keep.supernodes[si];
  const std::span<const Int> frows = keep.front_rows(s);
  const std::span<const Int> kids = keep.children(s);
  const int p_sym = static_cast<int>(sn.width());
  const int f_sym = static_cast<int>(frows.size());
  Int *const pos = P.pos;
  cx.front_pass[si] = me;
  // What every front needs stands above: the mapped fronts leave here.
  if (P.small_maps != nullptr && pop) {
    bool done = false;
    const ErrorCode e = process_small_mapped_front(cx, P, me, s, next, &done);
    if (done) return e;
  }

  // A child's contribution block held in one of P's small-front buffers
  // (the previous front's): that buffer, or -1.
  const auto held_buf = [&](std::size_t ci) -> int {
    const Int c = static_cast<Int>(ci);
    return P.sbuf[0].node == c ? 0 : (P.sbuf[1].node == c ? 1 : -1);
  };
  const auto child_rows = [&](std::size_t ci) -> const Int * {
    if (const int b = held_buf(ci); b >= 0) return P.sbuf[b].rows;
    if (ws.cb_owner[ci] < 0) return (*cx.node_blocks)[ci].r;
    return cx.passes[ws.cb_owner[ci]]->cbr->data() + ws.cb_row_off[ci];
  };
  // Packed lower block, or (held in a small-front buffer) its first column
  // with leading dimension ld > 0.
  const auto child_values = [&](std::size_t ci, std::size_t &ld) -> const double * {
    ld = 0;
    if (const int b = held_buf(ci); b >= 0) {
      const FrontPass::SmallBuf &h = P.sbuf[b];
      ld = static_cast<std::size_t>(h.ld);
      return h.v + static_cast<std::size_t>(h.off) * (ld + 1);
    }
    if (ws.cb_owner[ci] < 0) return (*cx.node_blocks)[ci].v;
    return cx.passes[ws.cb_owner[ci]]->cbv->data() + ws.cb_value_off[ci];
  };

  // Front rows: delayed columns from children, own pivots, then the
  // symbolic extension rows.
  int nd = 0;
  for (const Int c : kids) nd += ws.cb_delayed[static_cast<std::size_t>(c)];
  grow(*P.rows, static_cast<std::size_t>(nd + f_sym), P.growths);
  Int *rows = P.rows->data();
  int f = 0;
  if (nd > 0) {
    for (const Int c : kids) {
      const std::size_t ci = static_cast<std::size_t>(c);
      const Int *cr = child_rows(ci);
      for (Int t = 0; t < ws.cb_delayed[ci]; ++t) {
        rows[f] = cr[t];
        pos[cr[t]] = f++;
      }
    }
  }
  for (int t = 0; t < f_sym; ++t) {
    const Int r = frows[static_cast<std::size_t>(t)];
    rows[f] = r;
    pos[r] = f++;
  }
  const int num_elig = nd + p_sym;
  // Defensive: a child row outside the symbolic structure joins the front.
  for (const Int c : kids) {
    const std::size_t ci = static_cast<std::size_t>(c);
    const Int *cr = child_rows(ci);
    for (Int t = ws.cb_delayed[ci]; t < ws.cb_size[ci]; ++t) {
      if (pos[cr[t]] < 0) {
        grow(*P.rows, static_cast<std::size_t>(f) + 1, P.growths);
        rows = P.rows->data();
        rows[f] = cr[t];
        pos[cr[t]] = f++;
      }
    }
  }

  // Without `pop`, children's blocks live in node buffers: back to the pool
  // once this front no longer reads them (after its kernel, or on failure).
  const auto release_child_blocks = [&] {
    if (pop) return;
    for (const Int c : kids) {
      const std::size_t ci = static_cast<std::size_t>(c);
      if (ws.cb_size[ci] > 0 && ws.cb_owner[ci] < 0) {
        NodeBlock &nb = (*cx.node_blocks)[ci];
        cx.pool->release(std::move(nb.values), nb.cap);
      }
    }
  };
  // A front's work (eligible columns x rows^2, as counted below) is known
  // before its kernel runs. Work is only ever added, so a front that would
  // take the count past the limit means the finished run exceeds it too:
  // stop before this front instead of after it (the same decision; a
  // delay cascade's last front can be most of the work). Its work is
  // counted, so a stopped run reports front work past the limit either way.
  // The early gate (EarlyGate) stops it the same way. The test comes before
  // the front's buffers grow, so the front that would pass the limit is
  // never allocated (Control::cascade_stop_ratio: a cascade's last front can
  // be most of the memory too).
  if (cx.work_cap >= 0) {
    const long long w = static_cast<long long>(num_elig) * f * f;
    if (work_done(cx, P) + w > cx.work_cap || (cx.early != nullptr && cx.early->reach(s, w))) {
      P.st.front_work += w;
      for (int t = 0; t < f; ++t) pos[rows[t]] = -1;
      release_child_blocks();
      return ErrorCode::WorkLimitExceeded;
    }
  }
  const std::size_t sf = static_cast<std::size_t>(f);
  // The front is assembled in place at its factor offset: after the
  // kernel, columns [0, p) are already L in the solve layout, and the
  // trailing block is dead once pushed to the stack (the next front
  // starts at fo + f * p and reuses it).
  grow(*P.fv, P.fo + sf * sf, P.growths);
  grow(*P.cmap, sf, P.growths);
  grow(*P.tags, sf, P.growths);
  // Delay budget (Control::delay_budget): once spent, the front
  // static-pivots like a static_pivot_tol front.
  const bool budget_on = bs != nullptr && cx.delay_budget >= 0 && cx.budget_static > 0.0;
  if (budget_on && bs->count >= cx.delay_budget) bs->spent = true;
  bool budget_front = budget_on && bs->spent;
  // APTP only on plain threshold-pivoting fronts: a fallback or budget
  // static front (below) keeps the TPP kernel.
  const bool fallback_front = cx.fallback_static > 0.0 && (sn.parent == -1 || nd > p_sym);
  // 2D tile tasks (top of the tree): APTP block structure whatever the
  // front kernel, on the same plain threshold fronts.
  bool tiled = tc != nullptr && P.tiles != nullptr && tiles_front(cx.tile_aprm != nullptr, f, cx.tile_min) &&
               !fallback_front && !budget_front;
  const AptpParams *aprm = tiled ? cx.tile_aprm
                           : (cx.aprm != nullptr && !fallback_front && !budget_front &&
                              num_elig >= cx.aptp_min_elig)
                               ? cx.aprm
                               : nullptr;
  grow(*P.work, front_work_need(f, num_elig, cx.prm, aprm), P.growths);
  double *F = P.fv->data() + P.fo;
  // Small fronts (Control::small_front_kernels; never APTP or tiled): the
  // front is assembled and factored in the small-front buffer not holding a
  // child's block, Fa with leading dimension lda; otherwise Fa = F, lda = f.
  // Only where ldlt_factor_front would take its unblocked path, whose factor
  // ldlt_factor_small_front reproduces bit for bit.
  // SPD front on dpotrf + dtrsm + dsyrk (Control::posdef_front_kernel) on
  // fronts of f >= Control::posdef_lapack_min_front (default 64; 96 is
  // where ldlt_factor_front would block); it leaves L L^T, not L and D. It takes
  // precedence over the small-front kernel.
  bool lapack_front = cx.posdef_lapack > 0 && aprm == nullptr &&
                      f >= cx.posdef_lapack && cx.prm.nb > 1;
  bool small = !lapack_front && cx.small_fronts && f <= kSmallFrontMax &&
               f < cx.prm.blocked_min_front && cx.prm.nb > 1 && aprm == nullptr;
  int sb = -1;
  double *Fa = F;
  std::size_t lda = sf;
  if (small) {
    sb = P.sbuf[0].node >= 0 ? 1 : 0;
    assert(P.sbuf[sb].node < 0);
    Fa = P.sbuf[sb].v;
    lda = static_cast<std::size_t>(small_front_ld(f));
  }
  // Parallel assembly (Control::parallel_front_assembly) keeps every child's
  // map at once in P.cmap, and the children's blocks in P.asm_kids.
  const bool par_asm = cx.parallel_asm_min > 0 && tc != nullptr && tc->nthreads >= 2 &&
                       f >= cx.parallel_asm_min && !small;
  if (par_asm) {
    std::size_t sum_q = 0;
    for (const Int c : kids) sum_q += static_cast<std::size_t>(std::max<Int>(0, ws.cb_size[static_cast<std::size_t>(c)]));
    grow(*P.cmap, std::max(sf, sum_q), P.growths);
    if (P.asm_kids.size() < kids.size()) P.asm_kids.resize(kids.size());
  }
  std::vector<AssemblyChild> &asm_kids = P.asm_kids;

  // Fallback static pivoting: only where delaying fails. A root has no
  // parent to delay to (its unaccepted columns would be zero pivots), and a
  // front that receives more delayed columns than its own width is over its
  // delay budget. Every other front pivots with delays as usual. A pivot
  // forced there from an exact zero stays a zero eigenvalue (hybrid
  // accounting), so a singular matrix is still reported singular; one raised
  // from a nonzero value keeps its sign unless ctrl.static_pivots_as_zero.
  // A fallback front keeps its own tolerance and hybrid accounting; a budget
  // front is a static_pivot_tol front (the Control's accounting).
  const LdltKernelParams *prm = &cx.prm;
  LdltKernelParams fallback_prm;
  LdltKernelParams budget_prm;
  if (budget_on) {
    budget_prm = cx.prm;
    budget_prm.static_pivot = cx.budget_static;
  }
  if (fallback_front) {
    fallback_prm = cx.prm;
    fallback_prm.static_pivot = cx.fallback_static;
    fallback_prm.static_zero_stays_zero = true;
    if (fallback_prm.min_abs_pivot > 0.0) fallback_prm.min_abs_pivot = cx.fallback_static;
    prm = &fallback_prm;
  } else if (budget_front) {
    prm = &budget_prm;
  }

  int8_t *tags = P.tags->data();
  SerialFactorStats &st = P.st;
  double *const work = P.work->data();
  const bool is_root = (sn.parent == -1);
  std::size_t new_cv_top = P.cv_top;
  std::size_t new_cr_top = P.cr_top;
  Int *cm = P.cmap->data();
  LdltKernelResult kr;
  int aptp_failed = 0;
  int zero_cols = 0;  // zero pivots among the columns the kernel left
  const int64_t tile_growths0 = P.tiles != nullptr ? P.tiles->growths : 0;
  // SPD front assembled a second time to raise pivots (Control::posdef_pivot_tol).
  bool raise_pivots = false;
  // Assemble and factor; at most twice. Children's contribution blocks (the
  // top of P's stack when P made them) are only read here, and nothing is
  // pushed or released before this front's own Schur complement, so a delay
  // budget retry can assemble the front again.
  // SMF_BENCH_PHASE_TRACE=2: a top front's assembly time (top_asm).
  const bool asm_lap = tc != nullptr && phase_in_top_front();
  for (;;) {
    const auto asm_t0 = asm_lap ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // Control::parallel_front_assembly: column blocks on the front's share
    // (front_assembly.hpp), when every child's map increases; the same
    // values as the loops below, bit for bit.
    bool assembled = false;
    if (par_asm) {
      std::size_t at = 0;
      bool ok = true;
      for (std::size_t c = 0; c < kids.size() && ok; ++c) {
        const std::size_t ci = static_cast<std::size_t>(kids[c]);
        const Int q = ws.cb_size[ci];
        AssemblyChild &k = asm_kids[c];
        k = AssemblyChild{};
        if (q <= 0) continue;
        const Int *cr = child_rows(ci);
        Int *map = cm + at;
        for (Int t = 0; t < q; ++t) map[t] = pos[cr[t]];
        ok = child_maps_increasing(std::span<const Int>(map, static_cast<std::size_t>(q)));
        std::size_t cld = 0;
        k.values = child_values(ci, cld);
        k.ld = cld;
        k.map = map;
        k.q = q;
        at += static_cast<std::size_t>(q);
      }
      if (ok) {
        AssemblyOriginal orig;
        orig.acp = cx.acp;
        orig.ari = cx.ari;
        orig.av = cx.av;
        orig.pos = pos;
        orig.col_start = sn.col_start;
        orig.col_end = sn.col_end;
        assemble_front_parallel(F, f, orig, std::span<const AssemblyChild>(asm_kids.data(), kids.size()),
                                tc->nthreads, tc->helpers);
        for (const Int c : kids) {
          const std::size_t ci = static_cast<std::size_t>(c);
          if (ws.cb_size[ci] > 0 && pop && ws.cb_owner[ci] == me) {
            new_cv_top = std::min(new_cv_top, static_cast<std::size_t>(ws.cb_value_off[ci]));
            new_cr_top = std::min(new_cr_top, static_cast<std::size_t>(ws.cb_row_off[ci]));
          }
        }
        assembled = true;
        ++st.parallel_assembly_fronts;
      }
    }
    if (assembled) {
      // done above
    } else if (small) {
      // The small-front layout: rows [f, fe) zero, and the rows above the
      // diagonal its kernels write (down to the 4-row boundary) finite.
      const std::size_t fe = (sf + 3) & ~std::size_t{3};
#if defined(__AVX2__)
      // fe - r0 is a multiple of 4: whole vectors, no call per column.
      const __m256d zero = _mm256_setzero_pd();
      for (std::size_t j = 0; j < sf; ++j) {
        double *const col = Fa + j * lda;
        for (std::size_t r = j & ~std::size_t{3}; r < fe; r += 4) _mm256_storeu_pd(col + r, zero);
      }
#else
      for (std::size_t j = 0; j < sf; ++j) {
        const std::size_t r0 = j & ~std::size_t{3};
        std::fill_n(Fa + j * lda + r0, fe - r0, 0.0);
      }
#endif
    } else {
      for (std::size_t j = 0; j < sf; ++j) {
        std::fill_n(F + j * sf + j, sf - j, 0.0);
      }
    }

    // Original entries of the pivot columns (lower CSC, so pos[row] >= pos[col]).
    for (Int j = sn.col_start; j < sn.col_end && !assembled; ++j) {
      double *Fj = Fa + static_cast<std::size_t>(pos[j]) * lda;
      for (Int k = cx.acp[j]; k < cx.acp[j + 1]; ++k) {
        Fj[pos[cx.ari[k]]] += cx.av[k];
      }
    }

    for (const Int c : assembled ? std::span<const Int>{} : kids) {
      const std::size_t ci = static_cast<std::size_t>(c);
      const Int q = ws.cb_size[ci];
      if (q <= 0) continue;
      const Int *cr = child_rows(ci);
      std::size_t cld = 0;  // > 0: strided block in a small-front buffer
      const double *const cv0 = child_values(ci, cld);
      const double *cv = cv0;
      bool monotone = true;
      Int prev = -1;
      for (Int t = 0; t < q; ++t) {
        const Int l = pos[cr[t]];
        cm[t] = l;
        monotone = monotone && (l > prev);
        prev = l;
      }
      if (monotone) {
        for (Int jj = 0; jj < q; ++jj) {
          if (cld > 0) cv = cv0 + static_cast<std::size_t>(jj) * (cld + 1);
          double *Fc = Fa + static_cast<std::size_t>(cm[jj]) * lda;
          for (Int ii = jj; ii < q; ++ii) Fc[cm[ii]] += *cv++;
        }
      } else {
        for (Int jj = 0; jj < q; ++jj) {
          if (cld > 0) cv = cv0 + static_cast<std::size_t>(jj) * (cld + 1);
          const std::size_t lj = static_cast<std::size_t>(cm[jj]);
          for (Int ii = jj; ii < q; ++ii) {
            const std::size_t li = static_cast<std::size_t>(cm[ii]);
            if (li >= lj) Fa[lj * lda + li] += *cv++;
            else Fa[li * lda + lj] += *cv++;
          }
        }
      }
      if (pop && ws.cb_owner[ci] == me) {
        new_cv_top = std::min(new_cv_top, static_cast<std::size_t>(ws.cb_value_off[ci]));
        new_cr_top = std::min(new_cr_top, static_cast<std::size_t>(ws.cb_row_off[ci]));
      }
    }

    if (asm_lap)
      phase_sum_add(PhaseSum::TopAsm,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - asm_t0).count());
    kr = LdltKernelResult{};
    aptp_failed = 0;
    // Control::front_team_min_work: a front too light for a team of threads.
    std::optional<BlasSerialGuard> light_front;
    if (tc == nullptr && !small && cx.team_min_work > 0.0 && blas_current_share() > 1) {
      if (static_cast<double>(num_elig) * static_cast<double>(f) * static_cast<double>(f) < cx.team_min_work)
        light_front.emplace();
      else
        ++st.blas_team_fronts;
    }
    if (aprm != nullptr) {
      // APTP, then the blocked TPP kernel on the columns it failed (their
      // Schur state is current); what TPP fails too is delayed as usual.
      const std::size_t need = aptp_work_size(f, num_elig, *aprm);
      work[need] = kWorkCanary;
      const AptpResult ar =
          tiled ? ldlt_aptp_front_tiled(F, f, num_elig, rows, *aprm, tags, work, *P.tiles,
                                        tc->nthreads, tc->helpers)
                : ldlt_aptp_front(F, f, num_elig, rows, *aprm, tags, work);
      if (work[need] != kWorkCanary) {
        assert(false && "APTP front kernel overran its workspace");
        for (int t = 0; t < f; ++t) pos[rows[t]] = -1;
        release_child_blocks();
        return ErrorCode::InternalError;
      }
      aptp_failed = ar.num_failed;
      if (ar.num_failed > 0) {
        kr = ldlt_factor_front(F, f, num_elig, rows, *prm, tags, work, ar.num_eliminated,
                               P.work->size());
      } else {
        kr.num_accepted = ar.num_eliminated;
      }
      kr.inertia.positive += ar.inertia.positive;
      kr.inertia.negative += ar.inertia.negative;
      kr.inertia.zero += ar.inertia.zero;
      kr.flops += ar.flops;
    } else if (small) {
      kr = ldlt_factor_small_front(Fa, static_cast<int>(lda), f, num_elig, rows, *prm, tags);
    } else if (lapack_front) {
      kr = posdef_factor_front_lapack(F, f, num_elig, tags);
    } else {
      kr = ldlt_factor_front(F, f, num_elig, rows, *prm, tags, work, 0, P.work->size());
    }
    // Control::posdef_pivot_tol: the Lapack kernel leaves no usable state
    // behind a rejected pivot (and the small-front buffer is not F), so the
    // front is assembled again for the Ldlt kernel, which stops with the
    // Schur complement current and continues behind the raised pivot.
    if (cx.posdef_tol > 0.0 && kr.num_accepted < num_elig) {
      if (!raise_pivots && (lapack_front || small)) {
        raise_pivots = true;
        lapack_front = false;
        small = false;
        Fa = F;
        lda = sf;
        continue;
      }
      while (kr.num_accepted < num_elig) {
        const int k = kr.num_accepted;
        const double d = raised_posdef_pivot(cx, F, f, k, rows, cx.posdef_tol);
        if (!(d > 0.0)) break;
        F[static_cast<std::size_t>(k) * sf + k] = d;
        const LdltKernelResult r =
            ldlt_factor_front(F, f, num_elig, rows, *prm, tags, work, k, P.work->size());
        if (r.num_accepted <= k) break;  // the raised pivot was rejected too
        kr.num_accepted = r.num_accepted;
        kr.inertia.positive += r.inertia.positive - 1;
        ++kr.inertia.zero;
        ++kr.static_pivots;
        kr.flops += r.flops;
      }
    }
    // A fully summed column that is zero now stays zero: it is a zero pivot
    // of this front. Delayed instead, each one would widen every front up to
    // the root (repeated constraint rows of a KKT matrix: 50 to 100 times the
    // factor entries).
    zero_cols = 0;
    if (!cx.posdef && !is_root && kr.num_accepted < num_elig)
      zero_cols = ldlt_collect_zero_columns(Fa, static_cast<int>(lda), f, kr.num_accepted, num_elig,
                                            rows, prm->eff_small);
    // Delay budget: a front whose delays would take the count past the
    // budget is assembled again and static-pivoted (it then delays nothing),
    // and the budget is spent. A root's unaccepted columns are zero pivots,
    // not delays.
    if (!budget_on || budget_front || fallback_front || is_root ||
        bs->count + (num_elig - kr.num_accepted - zero_cols) <= cx.delay_budget)
      break;
    bs->spent = true;
    budget_front = true;
    prm = &budget_prm;
    aprm = nullptr;
    tiled = false;
    ++P.st.budget_retries;
    // The kernels permuted rows[] into pivot order (sym_swap / view_swap)
    // but not pos[], which assembly scatters through: put rows[] back in
    // assembly order, rows[pos[r]] = r, with the child map as scratch.
    for (int t = 0; t < f; ++t) cm[pos[rows[t]]] = rows[t];
    std::copy(cm, cm + f, rows);
  }
  // Children's blocks held in small-front buffers are consumed.
  for (const Int c : kids) {
    if (const int b = held_buf(static_cast<std::size_t>(c)); b >= 0) P.sbuf[b].node = -1;
  }
  // A small front's L columns (with D) go to the factor below, in one pass
  // with D (SPD fronts: here, then D as for the larger fronts); its
  // contribution block is read from the buffer.
  if (small && cx.posdef) {
    for (int c = 0; c < kr.num_accepted; ++c) {
      const std::size_t uc = static_cast<std::size_t>(c);
      copy_short(Fa + uc * lda + uc, F + uc * sf + uc, sf - uc);
    }
  }
  st.aptp_failed += aptp_failed;
  if (tiled) ++st.top_tile_fronts;
  if (lapack_front) ++st.posdef_lapack_fronts;
  if (P.tiles != nullptr) P.growths += P.tiles->growths - tile_growths0;
  const int p = kr.num_accepted;
  if (budget_on && !is_root) bs->count += num_elig - p - zero_cols;
  P.cv_top = new_cv_top;
  P.cr_top = new_cr_top;
  release_child_blocks();
  add_front_stats(st, kr, static_cast<long long>(num_elig) * f * f, f);
  if (!ws.realized_rows.empty()) {  // Control::thread_plan_front_costs
    ws.realized_rows[si] = f;
    ws.realized_pivots[si] = p;
  }

  if (cx.posdef && p < num_elig) {
    for (int t = 0; t < f; ++t) pos[rows[t]] = -1;
    return ErrorCode::NotPositiveDefinite;
  }

  // Zero columns are zero pivots (marked was_zero below), and so is every
  // unaccepted column of a root: it has no parent to delay to. With a static
  // pivot the kernel accepts every column, so a static pivot is never one of
  // them: it is a real 1x1 pivot (tag 1, d raised) that the solve divides by
  // and realized_pivot_order keeps in place.
  const int p_store = is_root ? num_elig : p + zero_cols;
  for (int c = p; c < p_store; ++c) tags[c] = 0;
  st.inertia.zero += p_store - p;

  // Overflow anywhere in a front propagates into a later pivot of the same
  // or an ancestor front, so checking every D entry catches it without a
  // per-entry test elsewhere. Only the pivot blocks are rewritten: D is
  // read out first, then the strict upper part is zeroed and the unit (or,
  // for SPD, sqrt(d)) diagonal written.
  bool finite_d = true;
  if (cx.posdef && lapack_front) {
    // posdef_factor_front_lapack left L L^T, the SPD store already.
    for (int c = 0; c < p_store; ++c)
      std::fill_n(F + static_cast<std::size_t>(c) * sf, c, 0.0);
  } else if (cx.posdef) {
    for (int c = 0; c < p_store; ++c) {
      double *Lc = F + static_cast<std::size_t>(c) * sf;
      const double sd = std::sqrt(Lc[c]);
      std::fill_n(Lc, c, 0.0);
      Lc[c] = sd;
      for (int i = c + 1; i < f; ++i) Lc[i] *= sd;
    }
  } else if (small) {
    finite_d = store_small_pivots(cx, P, s, Fa, lda, F, f, p_store, rows, tags);
  } else {
    // L is unit lower, so its diagonal slots keep D (FactorKeep::inline_d):
    // d on the diagonal, a 2x2 block's off-diagonal in the strictly upper
    // slot (c, c + 1), which no triangular kernel reads.
    // One entry per pivot (none for a 2x2 block's second column): sized for
    // p_store up front and written in place through a pointer, then trimmed.
    std::vector<DiagSolveEntry> &diag = *P.diag;
    const std::size_t diag0 = diag.size();
    diag.resize(diag0 + static_cast<std::size_t>(p_store));
    DiagSolveEntry *de = diag.data() + diag0;
    double d10 = 0.0;
    for (int c = 0; c < p_store; ++c) {
      double *Lc = F + static_cast<std::size_t>(c) * sf;
      const int8_t tag = tags[c];
      if (tag == 0) {
        put_diag(de++, 1, 1, rows[c], 0, 0.0, 0.0, 0.0);
        std::fill_n(Lc + c + 1, f - c - 1, 0.0);
        Lc[c] = 0.0;
      } else if (tag == 2) {
        put_diag(de++, 2, 0, rows[c], rows[c + 1], Lc[c], Lc[c + 1], Lc[sf + c + 1]);
        ++st.two_by_two_pivots;
        finite_d = finite_d && is_finite_fast(Lc[c]) && is_finite_fast(Lc[c + 1]) &&
                   is_finite_fast(Lc[sf + c + 1]);
        d10 = Lc[c + 1];
        Lc[c + 1] = 0.0;
      } else if (tag == 1) {
        put_diag(de++, 1, 0, rows[c], 0, Lc[c], 0.0, 0.0);
        finite_d = finite_d && is_finite_fast(Lc[c]);
      }
      std::fill_n(Lc, c, 0.0);
      if (tag == -1) Lc[c - 1] = d10;
    }
    diag.resize(static_cast<std::size_t>(de - diag.data()));
    note_tiny_pivots(cx, P, s, diag0);
  }
  if (!cx.posdef) fkeep.front_pivots[si] = p_store;
  fkeep.factor_col_ptr[si] = static_cast<LongInt>(P.fo);
  SolveStep step;
  step.row_offset = static_cast<LongInt>(P.ro);
  step.factor_offset = static_cast<LongInt>(P.fo);
  step.p = p_store;
  step.f = f;
  P.steps->push_back(step);
  grow(*P.sri, P.ro + sf, P.growths);
  copy_ids(rows, P.sri->data() + P.ro, sf);
  P.fo += sf * static_cast<std::size_t>(p_store);
  P.ro += sf;

  // Push the Schur complement (delayed columns first) for the parent.
  push_contribution(cx, P, me, s, pop, next, small ? sb : -1, Fa, lda, rows, f, p_store, num_elig,
                    par_asm ? tc->nthreads : 1);

  for (int t = 0; t < f; ++t) pos[rows[t]] = -1;
  return finite_d ? ErrorCode::Success : ErrorCode::IllegalValue;
}

void add_stats(SerialFactorStats &to, const SerialFactorStats &from) {
  to.two_by_two_pivots += from.two_by_two_pivots;
  to.small_mapped_fronts += from.small_mapped_fronts;
  to.tiny_pivot_fronts.insert(to.tiny_pivot_fronts.end(), from.tiny_pivot_fronts.begin(),
                              from.tiny_pivot_fronts.end());
  to.inertia.positive += from.inertia.positive;
  to.inertia.negative += from.inertia.negative;
  to.inertia.zero += from.inertia.zero;
  to.delayed += from.delayed;
  to.static_pivots += from.static_pivots;
  to.max_growth = std::max(to.max_growth, from.max_growth);
  to.aptp_failed += from.aptp_failed;
  to.budget_retries += from.budget_retries;
  to.top_tile_fronts += from.top_tile_fronts;
  to.posdef_lapack_fronts += from.posdef_lapack_fronts;
  to.top_part_fronts += from.top_part_fronts;
  to.parallel_assembly_fronts += from.parallel_assembly_fronts;
  to.blas_team_fronts += from.blas_team_fronts;
  to.small_front_handovers += from.small_front_handovers;
  to.flops += from.flops;
  to.front_work += from.front_work;
  to.max_front = std::max(to.max_front, from.max_front);
}

// Predicted flops of supernode si's front, the term Info::predicted_flops
// sums (assembly_tree.cpp): p f^2 for the symbolic pivot count and size.
double predicted_front_flops(const AnalysisKeep &keep, std::size_t si) {
  const double f = static_cast<double>(keep.front_size(static_cast<Int>(si)));
  const double p = static_cast<double>(keep.supernodes[si].width());
  return p * f * f;
}

// Control::delay_budget counts delays per region of a tree partition made
// with this nominal thread count, whatever Control::num_threads is, so every
// thread count makes the same static/threshold choice per front.
constexpr int kBudgetNominalThreads = 16;

// The gather (phase 3) copies a factor of up to kCachedGatherBytes in pieces
// of kGatherPieceBytes: the CRT's memmove of a whole pass streams the copy
// past the cache, so the solve that usually follows read every factor entry
// back from DRAM. TSOPF_FS_b162_c1 (19 MB, cold, 2-16 threads): first solve
// 1.0-1.1 -> 0.5-0.85 ms, mostly ~0.6 (one thread: 0.8-0.9); gather 0.64 ->
// 0.67 ms. A larger factor cannot stay cached until the solve and is copied
// whole: TSOPF_FS_b300_c3 (435 MB, 16 threads) gathers in 15 ms whole, 20 ms
// in pieces, with the same solve time. 32 MB: the smaller last-level cache
// of this machine's two (CCD1; CCD0 has 96 MB).
constexpr std::size_t kCachedGatherBytes = std::size_t{32} << 20;
constexpr std::size_t kGatherPieceBytes = std::size_t{64} << 10;

template <class T>
void gather_copy(const T *src, std::size_t count, T *dst, bool in_pieces) {
  if (!in_pieces) {
    std::copy(src, src + count, dst);
    return;
  }
  constexpr std::size_t piece = kGatherPieceBytes / sizeof(T);
  for (std::size_t k = 0; k < count; k += piece)
    std::copy(src + k, src + std::min(count, k + piece), dst + k);
}

} // namespace

long long root_arena_blocks_taken() { return g_root_arena_blocks.load(std::memory_order_relaxed); }

void set_late_phase1_thread_for_test(int tid) {
  g_late_phase1_thread.store(tid, std::memory_order_relaxed);
}

long long dealt_tasks_taken_over() {
  return g_dealt_tasks_taken_over.load(std::memory_order_relaxed);
}

ErrorCode multifrontal_factor_serial(const AnalysisKeep &keep, const Int *acp,
                                     const Int *ari, const double *av,
                                     const Control &ctrl, double eff_small,
                                     double static_pivot, double fallback_static_pivot,
                                     double budget_static_pivot,
                                     bool posdef, FactorKeep &fkeep,
                                     NumericWorkspace &ws, SerialFactorStats &st,
                                     double work_limit, const EarlyWorkStop &early) {
  const std::size_t n = static_cast<std::size_t>(keep.n);
  const std::size_t ns = keep.supernodes.size();

  // `plan` sizes from the symbolic structure are not counted as growth.
  auto reserve_plan = [](auto &vec, std::size_t need) {
    if (vec.size() < need) vec.resize(need);
  };

  LdltKernelParams prm;
  prm.u = ctrl.pivot_u;
  prm.pivot_search_growth = ctrl.pivot_search_growth;
  prm.eff_small = eff_small;
  prm.small_pivot = ctrl.small_pivot;
  prm.nb = std::max(2, ctrl.indef_panel_size);
  prm.posdef = posdef;
  prm.static_pivot = posdef ? 0.0 : static_pivot;
  prm.static_pivots_as_zero = ctrl.static_pivots_as_zero;
  prm.static_zero_stays_zero = ctrl.static_zero_stays_zero;
  // Control::static_pivot_in_order: 1x1 pivots in order, |d| below the
  // static pivot raised (the quasidefinite mode).
  prm.min_abs_pivot = (prm.static_pivot > 0.0 && ctrl.static_pivot_in_order) ? prm.static_pivot : 0.0;
  const double fallback_static = posdef ? 0.0 : fallback_static_pivot;
  // Control::delay_budget: threshold-pivoting indefinite fronts only (with
  // static_pivot_tol every front already static-pivots and never delays).
  const bool budget_armed = !posdef && prm.static_pivot == 0.0 && ctrl.delay_budget >= 0 &&
                            budget_static_pivot > 0.0;
  const int delay_budget = budget_armed ? ctrl.delay_budget : -1;
  const double budget_static = budget_armed ? budget_static_pivot : 0.0;

  // APTP (Control::front_kernel) on plain threshold-pivoting fronts only: it
  // has no static-pivot mode, so SPD, static_pivot_tol and in-order fronts
  // keep the TPP kernel (fallback static fronts are excluded per front).
  AptpParams aprm;
  aprm.u = ctrl.pivot_u;
  aprm.nb = std::max(1, ctrl.aptp_nb);
  aprm.ib = std::max(1, ctrl.aptp_ib);
  aprm.small = eff_small;
  // Auto with aptp_min_elig = 0 (the default) is Tpp.
  const bool kernel_aptp = ctrl.front_kernel == FrontKernel::Aptp ||
                           (ctrl.front_kernel == FrontKernel::Auto && ctrl.aptp_min_elig > 0);
  const bool aptp_on = kernel_aptp && !posdef && prm.static_pivot == 0.0 &&
                       prm.min_abs_pivot == 0.0 && ctrl.pivot_u > 0.0;
  const AptpParams *aptp = aptp_on ? &aprm : nullptr;
  const int aptp_min_elig =
      ctrl.front_kernel == FrontKernel::Aptp ? 1 : std::max(1, ctrl.aptp_min_elig);
  // Control::top_tiles: 2D tile tasks on the large plain threshold fronts at
  // the top of the tree, whatever front_kernel says (APTP is threshold
  // pivoting with an a posteriori check, as stable as TPP).
  //
  // Deterministic mode (determinism.hpp): the tile kernel's result does not
  // depend on its thread count but differs from the untiled kernels', so
  // every such front of >= kTopTileMinFront rows is tiled, wherever it sits
  // in the tree and whatever num_threads is (1 included); BLAS runs on one
  // thread everywhere, and the factor is laid out in postorder.
  //
  // Below pivot u = kWeakPivotRatio (1e-6; IPOPT's u = 1e-8) no front is
  // tiled, at any thread count and in deterministic mode too: the tile
  // (APTP) kernel lacks TPP's weak-1x1 rule, so those fronts keep the TPP
  // kernel, the same one the 1-thread run uses (ruling R42).
  const bool det = deterministic_mode(ctrl);
  const int parallel_asm_min =
      ctrl.parallel_front_assembly ? std::max(2, ctrl.parallel_assembly_min_front) : 0;
  if (det) enable_blas_reproducibility();
  // Control::posdef_front_kernel: deterministic mode keeps the Ldlt kernel,
  // so its factor stays the one every thread count reproduces.
  const int posdef_lapack =
      posdef && !det && ctrl.posdef_front_kernel == PosdefFrontKernel::Lapack
          ? std::max(1, ctrl.posdef_lapack_min_front)
          : 0;
  const double posdef_tol =
      posdef && ctrl.posdef_pivot_tol > 0.0
          ? ctrl.posdef_pivot_tol * static_cast<double>(n) * std::numeric_limits<double>::epsilon()
          : 0.0;
  AptpParams tile_aprm = aprm;
  tile_aprm.nb = std::max(1, ctrl.top_tile_nb);
  const bool tiles_on = top_tiles_on(ctrl, posdef, prm.static_pivot, prm.min_abs_pivot, det);
  const int tile_min = ctrl.top_tile_min_rows > 0 ? ctrl.top_tile_min_rows : top_tile_min_front(det);
  // The plan prices large untiled top fronts as BLAS-parallel only when
  // their BLAS gets the threads (thread_plan.hpp kSplitBlas).
  const bool blas_parallel = plan_blas_parallel(det);
  // Deterministic mode: the tile context of the fronts outside the top
  // phase (one thread, no helpers).
  const TileCtx serial_tc{};
  const TileCtx *const det_tc = det && tiles_on ? &serial_tc : nullptr;

  // Early abort once the negative pivots exceed the limit (indefinite only).
  // Pivots are only ever added, so a run whose final count is within the
  // limit never trips it and does exactly the work of an unarmed run.
  const int neg_limit = posdef ? -1 : ctrl.max_negative_pivots;
  const bool armed = neg_limit >= 0;
  // Early stop once the front work exceeds work_limit (the same monotone
  // argument: an unstopped run's final count decides it). The counts are
  // integers, summed exactly in any order.
  const bool work_armed = !posdef && work_limit >= 0.0;
  const long long work_cap =
      !work_armed ? -1
                  : (work_limit >= 9.0e18 ? std::numeric_limits<long long>::max()
                                          : static_cast<long long>(std::floor(work_limit)));

  // Symbolic plan: largest front, factor size, the peak of the
  // contribution stack when no pivot is delayed, and the tree's work (sum of
  // f^2 p, tree_view's unit) for plan_is_serial.
  std::size_t max_f = 1;
  std::size_t max_work = 1;
  std::size_t cb_values_peak = 0, cb_rows_peak = 0;
  std::size_t pred_factor = 0;
  std::size_t pred_rows = 0;
  double tree_work = 0.0;
  // tree_work priced as the thread plan prices it (plan_is_serial's total).
  bool front_costs = ctrl.thread_plan_front_costs;
  FrontCostModel front_cost_model;
  if (front_costs) {
    front_cost_model.per_front_entry = ctrl.thread_cost_per_front_entry;
    front_cost_model.per_front = ctrl.thread_cost_per_front;
  }
  double tree_cost = 0.0;
  // A function of the analysis and the parameters below: refactorizations take
  // it from ws.symbolic_plan (the pass over the supernodes was 1.7% of the
  // factor time at one thread on 31 IPOPT-type problems). The ws.cb_* entries it
  // fills are its own scratch: every front writes its entries before its
  // parent reads them.
  auto &sp = ws.symbolic_plan;
  const int plan_aptp_nb = aptp != nullptr ? aptp->nb : 0;
  const int plan_aptp_ib = aptp != nullptr ? aptp->ib : 0;
  const int plan_aptp_min = aptp != nullptr ? aptp_min_elig : 0;
  const bool plan_cached =
      sp.analysis == keep.serial && sp.nb == prm.nb &&
      sp.blocked_min_front == prm.blocked_min_front && sp.aptp_nb == plan_aptp_nb &&
      sp.aptp_ib == plan_aptp_ib && sp.aptp_min_elig == plan_aptp_min &&
      sp.front_costs == front_costs && sp.per_front_entry == front_cost_model.per_front_entry &&
      sp.per_front == front_cost_model.per_front;
  ws.cb_value_off.resize(ns);
  ws.cb_row_off.resize(ns);
  ws.cb_size.resize(ns);
  ws.cb_delayed.resize(ns);
  ws.cb_owner.assign(ns, 0);
  if (plan_cached) {
    max_f = sp.max_front;
    max_work = sp.max_work;
    pred_factor = sp.factor_entries;
    pred_rows = sp.factor_rows;
    tree_work = sp.tree_work;
    tree_cost = sp.tree_cost;
  } else {
    std::size_t vtop = 0, rtop = 0, vpeak = 0, rpeak = 0;
    for (const Int s : keep.postorder) {
      const std::size_t si = static_cast<std::size_t>(s);
      const Supernode &sn = keep.supernodes[si];
      const std::size_t f = static_cast<std::size_t>(keep.front_size(static_cast<Int>(si)));
      const std::size_t p = static_cast<std::size_t>(sn.width());
      max_f = std::max(max_f, f);
      max_work = std::max(
          max_work, front_work_need(static_cast<int>(f), static_cast<int>(p), prm,
                                    static_cast<int>(p) >= aptp_min_elig ? aptp : nullptr));
      pred_factor += f * p;
      pred_rows += f;
      const double fd = static_cast<double>(f);
      tree_work += fd * fd * static_cast<double>(p);
      tree_cost += fd * fd * static_cast<double>(p) +
                   (front_costs ? front_cost_model.per_front_entry * fd * fd +
                                      front_cost_model.per_front
                                : 0.0);
      for (const Int c : keep.children(s)) {
        const std::size_t ci = static_cast<std::size_t>(c);
        if (ws.cb_size[ci] > 0) {
          vtop = std::min(vtop, static_cast<std::size_t>(ws.cb_value_off[ci]));
          rtop = std::min(rtop, static_cast<std::size_t>(ws.cb_row_off[ci]));
        }
      }
      const std::size_t q = f - p;
      if (sn.parent >= 0 && q > 0) {
        ws.cb_value_off[si] = static_cast<LongInt>(vtop);
        ws.cb_row_off[si] = static_cast<LongInt>(rtop);
        ws.cb_size[si] = static_cast<Int>(q);
        vtop += q * (q + 1) / 2;
        rtop += q;
        vpeak = std::max(vpeak, vtop);
        rpeak = std::max(rpeak, rtop);
      } else {
        ws.cb_size[si] = 0;
      }
    }
    sp.analysis = keep.serial;
    sp.nb = prm.nb;
    sp.blocked_min_front = prm.blocked_min_front;
    sp.aptp_nb = plan_aptp_nb;
    sp.aptp_ib = plan_aptp_ib;
    sp.aptp_min_elig = plan_aptp_min;
    sp.front_costs = front_costs;
    sp.per_front_entry = front_cost_model.per_front_entry;
    sp.per_front = front_cost_model.per_front;
    sp.max_front = max_f;
    sp.max_work = max_work;
    sp.factor_entries = pred_factor;
    sp.factor_rows = pred_rows;
    sp.stack_values = vpeak;
    sp.stack_rows = rpeak;
    sp.tree_work = tree_work;
    sp.tree_cost = tree_cost;
  }
  cb_values_peak = sp.stack_values;
  cb_rows_peak = sp.stack_rows;
  // Front costs price only trees the flops model sends to one thread (below
  // its floor: many tiny fronts, PGLib's shape). Above it the fitted flops
  // plan stands: priced, mid-size subtree fronts weighed more than the top's
  // and the plan took 16 threads, E-cores included on the 12900K
  // (obstacle_surface_200 +28%, acopf_grid_80 / pde_control_120 +20% at 16T).
  if (front_costs && tree_work >= kBudgetRegionMinWork) {
    front_costs = false;
    front_cost_model = FrontCostModel{};
    tree_cost = tree_work;
  }

  if (ws.row_pos.size() != n) ws.row_pos.assign(n, -1);

  // The FactorKeep's factor: slices reserved for 4x the predicted factor plus
  // the largest front each (delays grow fronts; past it a slice moves to
  // private memory). One slice for a serial factorization or one gathered at
  // the end; with Control::factor_in_place one per thread, reserved once the
  // thread count is known. An unchanged reservation keeps its committed pages,
  // so a refactorization neither faults nor zero-fills them again.
  // SMF_TEST_STORE_SLICE_CAP (tests, read per call) caps the slices.
  std::size_t fv_cap = 4 * pred_factor + max_f * max_f;
  std::size_t sri_cap = 4 * pred_rows + max_f;
  if (const char *cap = std::getenv("SMF_TEST_STORE_SLICE_CAP"); cap != nullptr && *cap != '\0') {
    fv_cap = std::min<std::size_t>(fv_cap, static_cast<std::size_t>(std::atoll(cap)));
    sri_cap = std::min<std::size_t>(sri_cap, static_cast<std::size_t>(std::atoll(cap)));
  }
  FactorSlice<double> *fv_slice = nullptr;
  FactorSlice<Int> *sri_slice = nullptr;
  const auto bind_store = [&](int slices) {
    fkeep.factor_values.reserve_slices(slices, fv_cap, /*allow_less=*/true);
    fkeep.solve_row_indices.reserve_slices(slices, sri_cap, /*allow_less=*/true);
    fv_slice = &fkeep.factor_values.slice(0);
    sri_slice = &fkeep.solve_row_indices.slice(0);
  };
  fkeep.factor_col_ptr.resize(ns + 1);
  if (!posdef) fkeep.front_pivots.resize(ns);
  fkeep.inv_diag_offset.clear();  // new steps: no cached L11^-1 yet
  fkeep.dinv_offset.clear();      // nor a D^-1 (build_inverse_diag)
  fkeep.solve_small_fronts = false;
  fkeep.solve_subtrees.clear();
  fkeep.solve_threads = 1;
  fkeep.solve_speedup = 1.0;
  fkeep.inline_d = !posdef;
  fkeep.solve_top_begin = 0;
  fkeep.solve_top_rows.clear();
  fkeep.solve_top_parent.clear();
  fkeep.diag_entries.clear();
  fkeep.diag_merge.reset();
  if (!posdef) fkeep.diag_entries.reserve(n);

  FrontPass main;
  main.fv = nullptr;  // bound with the store (bind_store) once the thread count is known
  main.sri = nullptr;
  main.steps = &fkeep.solve_steps;
  main.diag = &fkeep.diag_entries;
  main.cbv = &ws.cb_values;
  main.cbr = &ws.cb_rows;
  main.rows = &ws.front_rows;
  main.cmap = &ws.child_map;
  main.tags = &ws.pivot_tags;
  main.work = &ws.kernel_work;
  main.pos = ws.row_pos.data();

  // The small fronts' row positions, from an analysis' second factorization
  // on. Only where process_front would take the small-front kernel with this
  // Control: threshold pivoting with delays, no static pivots of any kind.
  if (!posdef && ctrl.small_front_kernels && aptp == nullptr && budget_static == 0.0 && ctrl.delay_budget < 0 &&
      fallback_static == 0.0 && prm.nb > 1 && prm.blocked_min_front > kSmallFrontMax &&
      !(tiles_on && tile_min <= kSmallFrontMax)) {
    if (ws.small_maps_analysis != keep.serial) {
      ws.small_maps_analysis = keep.serial;
      ws.small_maps_built = false;
      ws.small_maps.reset();
    } else if (!ws.small_maps_built) {
      ws.small_maps = build_small_front_maps(keep, acp, ari, kSmallFrontMax);
      ws.small_maps_built = true;
    }
    main.small_maps = ws.small_maps.get();
  }
  std::vector<FrontPass *> passes{&main};
  std::vector<int> front_pass(ns, 0);
  std::uint64_t pf_hash = 0;  // tree-parallel: the sum of the fronts' front_print()
  int max_p = 0;              // and the most pivots of one front
  std::vector<NodeBlock> node_blocks;
  ErrorCode status = ErrorCode::Success;

  // Tree-parallel when there are threads to use and at least two subtrees.
  // Plain std::threads, not OpenMP: MSVC's OpenMP runtime would be loaded
  // next to the ones MKL / CHOLMOD / OpenBLAS bring, which aborts.
  //
  // With a delay budget the partition is the budget's (kBudgetNominalThreads),
  // for every num_threads including 1: its subtrees are the budget's counting
  // regions, so scheduling uses them as they are.
  //
  // Control::auto_threads: at most the thread count plan_threads picks for
  // the tree (else num_threads); below 2, the serial engine. Deterministic
  // mode's results do not depend on it: every thread count tiles the same
  // fronts there. The plan depends on the tree, num_threads, the costs and
  // the split fronts (tiles_on, blas_parallel) alone: ws.thread_plan keeps it for the
  // refactorizations of this analysis.
  //
  // Without a delay budget the subtrees run as partition_tasks' tasks
  // (light adjacent subtrees merged). The partition depends on the tree and
  // its thread count alone: ws.tree_par->partition keeps it.
  //
  // A tree whose work alone rules out every T > 1 (plan_is_serial: below
  // ThreadCosts::min_work, or within the per-thread cost) takes the serial
  // engine without the plan, the tree view or the partition, all of which
  // would come out serial (about 1 ms per analysis on boyd1, ns ~ 90k).
  // The plan trace (SMF_BENCH_PLAN_TRACE) still evaluates the plan.
  int threads = 1;
  const auto buffers = [&ws]() -> TreeParallelBuffers & {
    if (!ws.tree_par) ws.tree_par = std::make_shared<TreeParallelBuffers>();
    return *ws.tree_par;
  };
  TreeView tv;
  bool have_tv = false;
  const auto view = [&]() -> const TreeView & {
    if (!have_tv) {
      TreeParallelBuffers &b = buffers();
      tv = tree_view(keep, tiles_on, blas_parallel, b.view_parent, b.view_work, b.view_split,
                     tile_min, front_cost_model);
    }
    have_tv = true;
    return tv;
  };
  bool have_sums = false;
  const auto sums = [&]() -> SubtreeSums & {
    if (!have_sums) subtree_sums(view(), buffers().sums);
    have_sums = true;
    return buffers().sums;
  };
  // The flops-only view: the delay budget's regions and the task partition
  // (which fronts form the subtrees and which the top part) use it, whatever
  // the plan's. Front costs price the thread count only: priced, mid-size
  // fronts weigh more and the largest-first split moved subtree roots into
  // the serial top part (obstacle_surface_200: 33 top fronts, not 23, 7.6%
  // slower at 8 threads).
  TreeView budget_tv;
  bool have_budget_tv = false;
  const auto budget_view = [&]() -> const TreeView & {
    if (!front_costs) return view();
    if (!have_budget_tv) {
      TreeParallelBuffers &b = buffers();
      budget_tv = tree_view(keep, tiles_on, blas_parallel, b.budget_view_parent,
                            b.budget_view_work, b.budget_view_split, tile_min);
      subtree_sums(budget_tv, b.budget_sums);
    }
    have_budget_tv = true;
    return budget_tv;
  };
  const auto budget_sums = [&]() -> SubtreeSums & {
    if (!front_costs) return sums();
    budget_view();
    return buffers().budget_sums;
  };
  const ThreadCosts thread_costs{ctrl.thread_cost_per_thread, ctrl.thread_cost_per_top_front,
                                 ctrl.thread_cost_per_split_front_thread,
                                 ctrl.thread_split_scaling_cap,
                                 // Front costs replace the floor only in the
                                 // auto plan; a forced thread count keeps it.
                                 front_costs && ctrl.auto_threads ? 0.0 : kBudgetRegionMinWork};
  int want_threads = ns >= 2 ? ctrl.num_threads : 1;
  // Control::thread_plan_front_costs: the previous successful factorization
  // of this analysis left its realized front sizes; when their total moved
  // more than 10% from the cached plan's, the plan is rebuilt from them.
  const bool realized_ok = front_costs && ws.realized_valid &&
                           ws.realized_analysis == keep.serial &&
                           ws.realized_rows.size() == ns;
  const double plan_total = realized_ok ? ws.realized_total : tree_cost;
  bool replan_realized = false;
  if (realized_ok && ctrl.auto_threads && ws.thread_plan.analysis == keep.serial &&
      ws.thread_plan.front_costs && ws.thread_plan.planned_total > 0.0 &&
      std::abs(ws.realized_total - ws.thread_plan.planned_total) >
          0.10 * ws.thread_plan.planned_total)
    replan_realized = true;
  if (realized_ok && (replan_realized || ws.thread_plan.from_realized)) {
    front_cost_model.realized_rows = ws.realized_rows;
    front_cost_model.realized_pivots = ws.realized_pivots;
  }
  // Below the plan's floor no partition is built (the budget's: its own).
  const bool below_min_work = plan_total < thread_costs.min_work;
  const bool below_budget_min_work = tree_work < kBudgetRegionMinWork;
  if (ctrl.auto_threads && want_threads > 1 && plan_is_serial(plan_total, thread_costs) &&
      !plan_trace_enabled()) {
    want_threads = 1;
  } else if (ctrl.auto_threads && want_threads > 1) {
    auto &pc = ws.thread_plan;
    if (pc.analysis != keep.serial || pc.num_threads != ctrl.num_threads ||
        pc.per_thread != thread_costs.per_thread ||
        pc.per_top_front != thread_costs.per_top_front ||
        pc.per_split_front_thread != thread_costs.per_split_front_thread ||
        pc.split_cap != thread_costs.split_cap || pc.tiles_on != tiles_on ||
        pc.blas_parallel != blas_parallel || pc.tile_min != tile_min ||
        pc.front_costs != front_costs || pc.per_front_entry != front_cost_model.per_front_entry ||
        pc.per_front != front_cost_model.per_front || replan_realized) {
      pc.threads = plan_threads(view(), sums(), ctrl.num_threads, thread_costs).threads;
      pc.planned_total = sums().total;
      pc.from_realized = replan_realized;
      st.plan_from_realized = replan_realized ? 1 : 0;
      pc.analysis = keep.serial;
      pc.num_threads = ctrl.num_threads;
      pc.per_thread = thread_costs.per_thread;
      pc.per_top_front = thread_costs.per_top_front;
      pc.per_split_front_thread = thread_costs.per_split_front_thread;
      pc.split_cap = thread_costs.split_cap;
      pc.tiles_on = tiles_on;
      pc.blas_parallel = blas_parallel;
      pc.tile_min = tile_min;
      pc.front_costs = front_costs;
      pc.per_front_entry = front_cost_model.per_front_entry;
      pc.per_front = front_cost_model.per_front;
    }
    want_threads = pc.threads;
  } else if (want_threads > 1 && plan_trace_enabled()) {
    // auto_threads off: the plan is evaluated for SMF_BENCH_PLAN_TRACE only
    // (its terms do not depend on auto_threads) and not used.
    plan_threads(view(), sums(), ctrl.num_threads, thread_costs);
  }
  // The previous factorization's realized front sizes, read before this one
  // starts recording its own (Control::top_critical_shares' priorities; the
  // top fronts' entries hold them until the top phase runs).
  const bool crit_shares = ctrl.top_critical_shares && !det;
  const bool prev_realized = ws.realized_valid && ws.realized_analysis == keep.serial &&
                             ws.realized_rows.size() == ns && ws.realized_pivots.size() == ns;
  const double prev_realized_total = ws.realized_total;
  if (front_costs || crit_shares) {
    ws.realized_valid = false;
    if (ws.realized_rows.size() != ns) {
      ws.realized_rows.assign(ns, 0);
      ws.realized_pivots.assign(ns, 0);
    }
  } else if (!ws.realized_rows.empty()) {
    ws.realized_rows.clear();
    ws.realized_pivots.clear();
    ws.realized_valid = false;
  }
  const auto partition = [&](int nthreads, bool budget) {
    if (!ws.tree_par) ws.tree_par = std::make_shared<TreeParallelBuffers>();
    auto &pp = ws.tree_par->partition;
    if (pp.analysis != keep.serial || pp.ns != ns || pp.threads != nthreads ||
        pp.budget != budget || (!budget && pp.front_costs != front_costs)) {
      pp.analysis = 0;  // until rebuilt
      pp.ranges = budget ? partition_subtrees(budget_view(), budget_sums(), nthreads,
                                              kBudgetRegionMinWork, pp.top)
                         : partition_tasks(budget_view(), budget_sums(), nthreads, thread_costs.min_work,
                                           pp.top);
      pp.analysis = keep.serial;
      pp.ns = ns;
      pp.threads = nthreads;
      pp.budget = budget;
      pp.front_costs = front_costs;
      pp.priority_ok = false;
      pp.places_ok = false;
    }
    return &pp;
  };
  const TreeParallelBuffers::Partition *part = nullptr;
  // Below its floor a partition is empty: none.
  if (delay_budget >= 0 && ns >= 2) {
    if (!below_budget_min_work) part = partition(kBudgetNominalThreads, true);
  } else if (want_threads > 1 && !below_min_work) {
    part = partition(want_threads, false);
  }
  const std::vector<std::pair<std::size_t, std::size_t>> no_subtrees;
  const std::vector<std::uint8_t> no_top;
  const auto &subtrees = part != nullptr ? part->ranges : no_subtrees;
  const auto &top = part != nullptr ? part->top : no_top;
  if (want_threads > 1 && subtrees.size() >= 2)
    threads = std::min<int>(want_threads, static_cast<int>(subtrees.size()));

  // Delay budget regions (Control::delay_budget). Without a partition (a
  // tree too light to split): one running count over the whole postorder.
  // Otherwise each subtree counts from zero over its own postorder, and a
  // top front starts from what its children ended with (counts summed,
  // spent if any child was): node_budget holds that end state of every
  // subtree root and top front. All of it depends on the tree alone.
  const bool budget_regions = delay_budget >= 0 && !subtrees.empty();
  std::vector<BudgetState> node_budget;
  if (budget_regions) node_budget.assign(ns, BudgetState{});
  const auto top_in_state = [&](Int s) {
    BudgetState in;
    for (const Int c : keep.children(s)) {
      const BudgetState &cb = node_budget[static_cast<std::size_t>(c)];
      in.count += cb.count;
      in.spent = in.spent || cb.spent;
    }
    return in;
  };

  // The conditional early stop (EarlyWorkStop) under an armed work limit:
  // shared by the threads on the subtree engine.
  std::optional<EarlyGate> early_gate;
  if (work_armed && early.on()) {
    const double at = std::floor(early.ratio * early.free_work);
    const bool unordered = threads > 1 && !det;
    std::atomic<long long> *works = nullptr;
    if (threads > 1 && !unordered) {
      TreeParallelBuffers &b = buffers();
      if (b.early_works_cap < ns) {
        b.early_works = std::make_unique<std::atomic<long long>[]>(ns);
        b.early_works_cap = ns;
      }
      works = b.early_works.get();
    }
    early_gate.emplace(
        keep, early,
        at >= 9.0e18 ? std::numeric_limits<long long>::max() : static_cast<long long>(at), works,
        unordered);
  }

  const bool in_place = ctrl.factor_in_place && threads > 1;
  if (!in_place) {
    bind_store(1);
    main.fv = fv_slice;
    main.sri = sri_slice;
    if (threads <= 1) {
      int64_t g = 0;
      grow(*fv_slice, pred_factor, g);
      grow(*sri_slice, pred_rows, g);
    }
  } else {
    bind_store(threads);
  }
  if (threads <= 1) {
    fkeep.solve_steps.clear();
    fkeep.solve_steps.reserve(ns);
    // The serial pass's stack and scratch. The tree-parallel passes have
    // their own (TreeParallelBuffers::Thread), and resize() writes zeros to
    // every page, so these are sized only where they are used: on a large 3D
    // problem the stack alone is a fifth of the factor.
    reserve_plan(ws.cb_values, cb_values_peak);
    reserve_plan(ws.cb_rows, cb_rows_peak);
    reserve_plan(ws.front_rows, max_f);
    reserve_plan(ws.child_map, max_f);
    reserve_plan(ws.pivot_tags, max_f);
    reserve_plan(ws.kernel_work, max_work);
    if (det_tc != nullptr) {
      if (!ws.tree_par) ws.tree_par = std::make_shared<TreeParallelBuffers>();
      main.tiles = &ws.tree_par->serial_tiles;
    }
    const FactorContext cx{keep, acp,         ari,         av,          prm,      posdef,
                           fkeep, ws,         passes.data(), front_pass.data(), &node_blocks, nullptr,
                           fallback_static, aptp,             aptp_min_elig, delay_budget,
                           budget_static, det_tc != nullptr ? &tile_aprm : nullptr,
                           ctrl.small_front_kernels, work_cap,
                           nullptr, nullptr, nullptr, nullptr, early_gate ? &*early_gate : nullptr,
                           posdef_lapack, posdef_tol, tile_min, det, parallel_asm_min,
                           ctrl.auto_threads ? ctrl.front_team_min_work : 0.0};
    // The budget regions in postorder: subtree ranges are contiguous.
    std::vector<std::size_t> region_end;  // per postorder index: its subtree's last, or npos
    constexpr std::size_t npos = static_cast<std::size_t>(-1);
    if (budget_regions) {
      region_end.assign(keep.postorder.size(), npos);
      for (const auto &[lo, hi] : subtrees)
        for (std::size_t k = lo; k <= hi; ++k) region_end[k] = hi;
    }
    BudgetState budget;  // the running state of the current region
    std::size_t k = 0;
    phase_mark("mf_setup");
    for (; k < keep.postorder.size(); ++k) {
      const Int sk = keep.postorder[k];
      BudgetState top_state;
      BudgetState *bs = &budget;
      if (budget_regions) {
        if (region_end[k] == npos) {
          top_state = top_in_state(sk);
          bs = &top_state;
        } else if (k == 0 || region_end[k - 1] != region_end[k]) {
          budget = BudgetState{};  // first front of a subtree
        }
      }
      const Int next_s = k + 1 < keep.postorder.size() ? keep.postorder[k + 1] : Int{-1};
      status = process_front(cx, main, 0, sk, true, bs, det_tc, next_s);
      if (budget_regions && (region_end[k] == npos || region_end[k] == k))
        node_budget[static_cast<std::size_t>(sk)] = *bs;
      if (status == ErrorCode::Success && armed && main.st.inertia.negative > neg_limit)
        status = ErrorCode::InertiaExceeded;
      if (status == ErrorCode::Success && work_armed && main.st.front_work > work_cap)
        status = ErrorCode::WorkLimitExceeded;
      if (status != ErrorCode::Success) break;
    }
    if (status == ErrorCode::InertiaExceeded)
      for (std::size_t r = k + 1; r < keep.postorder.size(); ++r)
        st.aborted_flops_skipped +=
            predicted_front_flops(keep, static_cast<std::size_t>(keep.postorder[r]));
  } else {
    if (!ws.tree_par) ws.tree_par = std::make_shared<TreeParallelBuffers>();
    auto &tb = ws.tree_par->threads;
    if (tb.size() < static_cast<std::size_t>(threads)) tb.resize(static_cast<std::size_t>(threads));
    std::vector<FrontPass> tpass(static_cast<std::size_t>(threads));
    for (int t = 0; t < threads; ++t) {
      auto &b = tb[static_cast<std::size_t>(t)];
      if (b.pos.size() != n) b.pos.assign(n, -1);
      b.steps.clear();
      b.diag.clear();
      b.marks.clear();
      FrontPass &P = tpass[static_cast<std::size_t>(t)];
      if (in_place) {  // the FactorKeep's own slice t: no gather
        P.fv = &fkeep.factor_values.slice(t);
        P.sri = &fkeep.solve_row_indices.slice(t);
      } else {
        if (b.fv.slices() == 0) {  // once: reserved like the FactorKeep's
          b.fv.reserve_slices(1, fv_cap, /*allow_less=*/true);
          b.sri.reserve_slices(1, sri_cap, /*allow_less=*/true);
        }
        P.fv = &b.fv.slice(0);
        P.sri = &b.sri.slice(0);
      }
      P.steps = &b.steps;
      P.diag = &b.diag;
      P.diag_marks = &b.marks;
      P.cbv = &b.cbv;
      P.cbr = &b.cbr;
      P.rows = &b.rows;
      P.cmap = &b.cmap;
      P.tags = &b.tags;
      P.work = &b.work;
      P.pos = b.pos.data();
      P.tiles = &b.tiles;
      P.small_maps = main.small_maps;
      passes.push_back(&P);
    }
    TreeParallelBuffers &tbuf = *ws.tree_par;
    if (tbuf.post_pos_analysis != keep.serial || !tbuf.post_pos || tbuf.post_pos->size() != ns) {
      auto at = std::make_shared<std::vector<std::size_t>>(ns, 0);
      for (std::size_t k = 0; k < keep.postorder.size(); ++k)
        (*at)[static_cast<std::size_t>(keep.postorder[k])] = k;
      tbuf.post_pos = std::move(at);
      tbuf.post_pos_analysis = keep.serial;
    }
    const std::vector<std::size_t> &post_pos = *tbuf.post_pos;
    auto &places = tbuf.partition;
    if (!places.places_ok) {
      places.task_step.clear();
      places.task_col.clear();
      places.task_cols = 0;
      places.top_begin = 0;
      const auto width = [&keep](Int s) { return static_cast<LongInt>(keep.supernodes[static_cast<std::size_t>(s)].width()); };
      for (const auto &[lo, hi] : subtrees) {
        places.task_step.push_back(places.top_begin);
        places.task_col.push_back(places.task_cols);
        places.top_begin += hi - lo + 1;
        for (std::size_t k = lo; k <= hi; ++k) places.task_cols += width(keep.postorder[k]);
      }
      places.all_cols = places.task_cols;
      places.top_nodes.clear();
      std::vector<Int> local(ns, -1);
      for (std::size_t si = 0; si < ns; ++si) {
        if (!top[si]) continue;
        local[si] = static_cast<Int>(places.top_nodes.size());
        places.top_nodes.push_back(static_cast<Int>(si));
        places.all_cols += width(static_cast<Int>(si));
      }
      const std::size_t nt = places.top_nodes.size();
      places.task_parent.clear();
      places.top_parent.assign(nt, -1);
      places.top_step.assign(nt, 0);
      places.step_parent.assign(nt, -1);
      for (std::size_t k = 0, step = places.top_begin; k < keep.postorder.size(); ++k)
        if (const Int l = local[static_cast<std::size_t>(keep.postorder[k])]; l >= 0)
          places.top_step[static_cast<std::size_t>(l)] = step++;
      for (std::size_t i = 0; i < nt; ++i) {
        const Int par = keep.supernodes[static_cast<std::size_t>(places.top_nodes[i])].parent;
        if (par < 0) continue;
        const Int l = local[static_cast<std::size_t>(par)];
        places.top_parent[i] = l;
        if (l >= 0)
          places.step_parent[places.top_step[i] - places.top_begin] =
              static_cast<Int>(places.top_step[static_cast<std::size_t>(l)] - places.top_begin);
      }
      for (const auto &task : subtrees) {
        const Int par = keep.supernodes[static_cast<std::size_t>(keep.postorder[task.second])].parent;
        const Int l = par < 0 ? Int{-1} : local[static_cast<std::size_t>(par)];
        places.task_parent.push_back(
            l < 0 ? Int{-1} : static_cast<Int>(places.top_step[static_cast<std::size_t>(l)] - places.top_begin));
      }
      places.places_ok = true;
    }
    // Each front's solve step, its offsets and its D^-1 go to their final
    // place as soon as the front is done, by the thread that has it in its
    // cache: no pass over all fronts follows. Deterministic mode takes every
    // front in postorder, the order of the serial factorization, and no
    // parallel solve layout (the solve runs serially): the solve then does
    // the same operations in the same order whatever the thread count.
    fkeep.solve_steps.resize(ns);
    const bool place_dinv = ctrl.parallel_dinv && ctrl.small_solve_kernels && fkeep.inline_d;
    if (place_dinv) {
      // A task eliminates at most its own columns, so its pivots go where its
      // columns start; what it delays is counted in after phase 1.
      fkeep.dinv.resize(3 * static_cast<std::size_t>(places.all_cols));
      fkeep.dinv_kind.resize(static_cast<std::size_t>(places.all_cols));
      fkeep.dinv_offset.resize(ns);
    }
    // The base of each pass's offsets, final unless a slice moves.
    std::vector<LongInt> fbase0(static_cast<std::size_t>(threads), 0), rbase0(static_cast<std::size_t>(threads), 0);
    if (in_place)
      for (int t = 0; t < threads; ++t) {
        fbase0[static_cast<std::size_t>(t)] = static_cast<LongInt>(fkeep.factor_values.slice_offset(t));
        rbase0[static_cast<std::size_t>(t)] = static_cast<LongInt>(fkeep.solve_row_indices.slice_offset(t));
      }
    // Front s, just factored by pass t, as solve step `at`; its D^-1 from
    // column `col` on. Returns its size.
    const auto place_front = [&](FrontPass &P, int t, Int s, std::size_t at, const auto &col) -> SolveStep {
      const std::size_t ti = static_cast<std::size_t>(t);
      SolveStep step = P.steps->back();
      P.steps->clear();
      if (place_dinv) {
        const LongInt c = col(step.p);
        fkeep.dinv_offset[at] = c;
        fill_front_dinv(P.fv->data() + step.factor_offset, step.p, step.f, fkeep.dinv.data() + 3 * c,
                        fkeep.dinv_kind.data() + c);
      }
      P.pf_hash += front_print(s, step.p, step.f);
      P.pivots += step.p;
      P.max_p = std::max(P.max_p, step.p);
      step.factor_offset += fbase0[ti];
      step.row_offset += rbase0[ti];
      fkeep.factor_col_ptr[static_cast<std::size_t>(s)] = step.factor_offset;
      fkeep.solve_steps[at] = step;
      return step;
    };
    std::vector<NodeBlock> &blocks = ws.tree_par->node_blocks;
    if (blocks.size() != ns) blocks.resize(ns);
    std::atomic<long long> work_done{0};
    const FactorContext cx{keep, acp,         ari,         av,          prm,      posdef,
                           fkeep, ws,         passes.data(), front_pass.data(), &blocks, &ws.tree_par->pool,
                           fallback_static, aptp,             aptp_min_elig, delay_budget,
                           budget_static, tiles_on ? &tile_aprm : nullptr,
                           ctrl.small_front_kernels, work_cap, &work_done,
                           top.empty() ? nullptr : top.data(), &ws.tree_par->root_values,
                           &ws.tree_par->root_rows, early_gate ? &*early_gate : nullptr,
                           posdef_lapack, posdef_tol, tile_min, det, parallel_asm_min};
    // `failed` doubles as the stop flag: every thread polls it before each
    // front. With the limit armed, the threads add each front's negative
    // pivots to one shared count; the add that takes it past the limit
    // raises InertiaExceeded (unless another error came first).
    std::atomic<int> failed{static_cast<int>(ErrorCode::Success)};
    std::atomic<int> negatives{0};
    const auto count_negatives = [&](int added) {
      if (added <= 0 || negatives.fetch_add(added, std::memory_order_relaxed) + added <= neg_limit)
        return;
      int ok = static_cast<int>(ErrorCode::Success);
      failed.compare_exchange_strong(ok, static_cast<int>(ErrorCode::InertiaExceeded),
                                     std::memory_order_relaxed);
    };
    // work_limit: the same, with the fronts' work. Every thread reads the
    // count before each front, so an add per front makes the threads wait for
    // each other's cache line (10% of the factor time on 8 threads on trees
    // of small fronts). A pass adds once it has work_batch to add: the passes
    // together hold back at most 1/kWorkLimitBatches of the limit, and a
    // factorization that stays below it makes at most kWorkLimitBatches x
    // threads adds. The rest is added after each phase (count_rest), so the
    // exact total decides whether the factorization stops.
    constexpr long long kWorkLimitBatches = 1024;
    const long long work_batch = std::max<long long>(1, work_cap / (kWorkLimitBatches * threads));
    const auto count_work = [&](FrontPass &P, long long batch) {
      const long long added = P.st.front_work - P.work_counted;
      if (added < batch) return;
      P.work_counted = P.st.front_work;
      if (work_done.fetch_add(added, std::memory_order_relaxed) + added <= work_cap) return;
      int ok = static_cast<int>(ErrorCode::Success);
      failed.compare_exchange_strong(ok, static_cast<int>(ErrorCode::WorkLimitExceeded),
                                     std::memory_order_relaxed);
    };
    const auto count_rest = [&] {  // the threads have joined
      if (!work_armed) return;
      for (FrontPass &P : tpass) count_work(P, 1);
    };
    // Workers count no BLAS threads outside their own guards: the caller,
    // worker 0, stops counting its outer guard before the others start.
    // The threads persist in ws.pool between phases and factorizations, and
    // count no BLAS threads outside the guards the jobs set.
    const auto run_pool = [threads, &ws](const auto &fn) {
      BlasIdleScope idle;
      const std::function<void(int)> job(std::cref(fn));
      ws.ensure_pool(threads).run(job, /*workers_count_blas=*/false);
    };

    // Out of memory on a worker: every thread stops, as for a front's error,
    // and the call returns AllocationError. Nothing may be thrown out of a
    // pool job (SolvePool). Everything a front allocates, its own thread
    // allocates before or after the front's parallel sections, whose tasks
    // allocate nothing: no thread is left waiting for the one that failed.
    const auto out_of_memory = [&failed] {
      failed.store(static_cast<int>(ErrorCode::AllocationError));
    };

    // Phase 1: subtrees (budget regions, or partition_tasks' tasks of
    // merged subtrees), heaviest first, one thread each on serial BLAS.
    // Each task's steps are one subtree range of the solve's parallel layout.
    st.threads_used = threads;
    using PhaseClock = std::chrono::steady_clock;
    const auto seconds_since = [](PhaseClock::time_point t) {
      return std::chrono::duration<double>(PhaseClock::now() - t).count();
    };
    ws.tree_par->root_values.reset();
    ws.tree_par->root_rows.reset();
    // The arenas' chunk allocations count as capacity growths
    // (Info::arena_growths), as the pass stacks' growths did when the root
    // blocks lived there.
    const std::size_t arena_growths0 =
        ws.tree_par->root_values.growths() + ws.tree_par->root_rows.growths();
    phase_mark("mf_setup");
    const auto phase1_start = PhaseClock::now();
    // Thread t takes task t first, then the next one left: the heaviest
    // tasks (the first, heaviest first) land on the same passes in every
    // factorization of an analysis, whose buffers then hold them without
    // growing (which thread wakes first is a race on the pool). A dealt task
    // is claimed, not pinned: a thread that finds no task left takes any
    // dealt task whose thread has not claimed it yet, so a thread that wakes
    // late (by a scheduler quantum on a loaded machine) holds up no task.
    // Only then may a pass take a dealt task not its own, and grow.
    const std::size_t dealt = std::min(subtrees.size(), static_cast<std::size_t>(threads));
    std::vector<std::atomic<bool>> claimed(dealt);
    const auto claim = [&claimed](std::size_t i) {
      return !claimed[i].load(std::memory_order_relaxed) &&
             !claimed[i].exchange(true, std::memory_order_relaxed);
    };
    std::atomic<std::size_t> next{dealt};
    std::vector<double> task_entries(subtrees.size(), 0.0);  // stored entries of each task's fronts
    run_pool([&](int tid) {
      BlasSerialGuard serial_blas;
      FrontPass &P = tpass[static_cast<std::size_t>(tid)];
      const std::size_t own = static_cast<std::size_t>(tid);
      const auto running = [&failed] {
        return failed.load(std::memory_order_relaxed) == static_cast<int>(ErrorCode::Success);
      };
      if (own < dealt && tid == g_late_phase1_thread.load(std::memory_order_relaxed)) {
        // Tests: start once another thread has taken this thread's task.
        const auto t0 = std::chrono::steady_clock::now();
        while (!claimed[own].load(std::memory_order_relaxed) &&
               std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10))
          std::this_thread::yield();
      }
      const auto run_task = [&](std::size_t i) {
        const auto [lo, hi] = subtrees[i];
        LongInt col = places.task_col[i];
        double entries = 0.0;
        const auto take_cols = [&col](int p) { return std::exchange(col, col + p); };
        // Delay budget: each subtree from zero over its own postorder, so the
        // outcome does not depend on which thread takes it or when.
        BudgetState budget;
        bool complete = true;
        for (std::size_t k = lo; k <= hi; ++k) {
          if (failed.load(std::memory_order_relaxed) != static_cast<int>(ErrorCode::Success))
            break;
          const int neg0 = P.st.inertia.negative;
          const Int next_s = k < hi ? keep.postorder[k + 1] : Int{-1};
          const ErrorCode e = process_front(cx, P, 1 + tid, keep.postorder[k], true,
                                            budget_regions ? &budget : nullptr, det_tc, next_s);
          if (e != ErrorCode::Success) {
            failed.store(static_cast<int>(e), std::memory_order_relaxed);
            complete = false;
            break;
          }
          P.diag_marks->emplace_back(keep.postorder[k], P.diag->size());
          const SolveStep step = place_front(P, tid, keep.postorder[k],
                                             det ? k : places.task_step[i] + (k - lo), take_cols);
          entries += static_cast<double>(step.p) * step.f;
          if (armed) count_negatives(P.st.inertia.negative - neg0);
          if (work_armed) count_work(P, work_batch);
        }
        // The subtree root's end state, read by the top part after the join.
        if (budget_regions && complete)
          node_budget[static_cast<std::size_t>(keep.postorder[hi])] = budget;
        task_entries[i] = entries;
      };
      try {
        if (own < dealt && running() && claim(own)) run_task(own);
        while (running()) {
          const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
          if (i >= subtrees.size()) break;
          run_task(i);
        }
        for (std::size_t i = 0; i < dealt && running(); ++i)
          if (claim(i)) {
            g_dealt_tasks_taken_over.fetch_add(1, std::memory_order_relaxed);
            run_task(i);
          }
      } catch (const std::bad_alloc &) {
        out_of_memory();
      }
    });
    count_rest();
    st.subtree_seconds = seconds_since(phase1_start);
    main.growths += static_cast<int64_t>(ws.tree_par->root_values.growths() +
                                         ws.tree_par->root_rows.growths() - arena_growths0);
    phase_mark("mf_p2");
    phase_sum_discard();  // an earlier factorization that stopped before its flush
    const auto phase2_start = PhaseClock::now();
    // The top fronts eliminate the columns the tasks left.
    std::atomic<LongInt> top_col{places.task_cols};
    if (place_dinv) {
      LongInt end = places.task_cols + places.all_cols;
      for (const FrontPass &P : tpass) end -= P.pivots;
      fkeep.dinv.resize(3 * static_cast<std::size_t>(end));
      fkeep.dinv_kind.resize(static_cast<std::size_t>(end));
    }
    const auto take_top_cols = [&top_col](int p) { return top_col.fetch_add(p, std::memory_order_relaxed); };

    // Phase 2: the top of the tree as a task DAG (TopScheduler). A node is
    // ready once its children are factored; ready nodes run concurrently
    // under a budget of `threads` BLAS threads in total (oversubscribing
    // MKL's spinning teams is ruinous): a front takes its share of the free
    // threads among the fronts ready with it, so sibling separators run side
    // by side and the root, alone, gets them all. The thread that factors a
    // front's last child continues with that front itself: the top part is
    // mostly long chains of small fronts, which then run without hand-offs
    // or wake-ups between threads.
    // Stacks are no longer popped (a worker's blocks are consumed out of
    // order).
    const std::vector<Int> &top_nodes = places.top_nodes;
    std::vector<Int> top_parent = places.top_parent;
    // Control::top_critical_shares: each top front's remaining path cost to
    // the root, f^2 p + c f^2 summed up the tree (realized sizes when the
    // previous factorization of this analysis left them), cached with the
    // partition.
    std::vector<double> top_priority;
    if (ctrl.top_critical_shares && !det && part != nullptr) {
      auto &pp = ws.tree_par->partition;
      if (replan_realized) pp.priority_ok = false;
      // Realized sizes newly known, or their total moved by more than 10%.
      if (prev_realized && (!pp.priority_realized ||
                            std::abs(prev_realized_total - pp.priority_total) > 0.10 * pp.priority_total))
        pp.priority_ok = false;
      if (!pp.priority_ok || pp.top_priority.size() != top_nodes.size()) {
        const bool realized = prev_realized;
        const double c_entry = ctrl.thread_cost_per_front_entry;
        const auto cost = [&](std::size_t local) {
          const std::size_t s = static_cast<std::size_t>(top_nodes[local]);
          const double f = realized ? static_cast<double>(ws.realized_rows[s])
                                    : static_cast<double>(keep.front_size(static_cast<Int>(s)));
          const double p = realized ? static_cast<double>(ws.realized_pivots[s])
                                    : static_cast<double>(keep.supernodes[s].width());
          return f * f * p + c_entry * f * f;
        };
        pp.priority_realized = realized;
        pp.priority_total = realized ? prev_realized_total : 0.0;
        auto &pr = pp.top_priority;
        pr.assign(top_nodes.size(), -1.0);
        std::vector<Int> walk;
        for (std::size_t i = 0; i < top_nodes.size(); ++i) {
          if (pr[i] >= 0.0) continue;
          // Up to the first ancestor already known (or the root), then down.
          Int v = static_cast<Int>(i);
          while (v >= 0 && pr[static_cast<std::size_t>(v)] < 0.0) {
            walk.push_back(v);
            v = top_parent[static_cast<std::size_t>(v)];
          }
          double base = v >= 0 ? pr[static_cast<std::size_t>(v)] : 0.0;
          while (!walk.empty()) {
            const std::size_t u = static_cast<std::size_t>(walk.back());
            walk.pop_back();
            base += cost(u);
            pr[u] = base;
          }
        }
        pp.priority_ok = true;
      }
      top_priority = pp.top_priority;
      st.top_priority_from_realized = pp.priority_realized ? 1 : 0;
    }
    // 2D tile tasks (Control::top_tiles): a front given blas_threads threads
    // offers blas_threads - 1 places to the scheduler, taken by the workers
    // that the BLAS-thread budget leaves idle; they run its tasks on serial
    // BLAS.
    TopScheduler sched(std::move(top_parent), threads, std::move(top_priority));
    // The passes as lanes (PassLanes): a chain of top fronts runs on a pass
    // that already has the room its next front assembles in (factor values
    // past the pass's fill), whichever thread runs it, so the root fronts
    // stay in the buffers they grew in an earlier factorization. A thread
    // starts on its own pass (its phase-1 blocks are there) when that has
    // the room. lane_of: per thread, the pass its current chain holds.
    PassLanes lanes(threads);
    std::vector<int> lane_of(static_cast<std::size_t>(threads), -1);
    const auto lane_room = [&tpass](int l) -> std::size_t {
      const FrontPass &Q = tpass[static_cast<std::size_t>(l)];
      // Committed room: an in-place slice ends a factorization at its fill,
      // with the room its fronts used still committed (FactorStore::trim).
      return Q.fv->capacity() > Q.fo ? Q.fv->capacity() - Q.fo : 0;
    };
    if (failed.load() == static_cast<int>(ErrorCode::Success) && !top_nodes.empty()) {
      run_pool([&](int tid) {
        // false stops every thread: an error here, or a stop raised by
        // another thread (an error, or a limit crossed by the counts).
        int &lane = lane_of[static_cast<std::size_t>(tid)];
        const auto run_front = [&](Int local, int blas_threads) {
          if (failed.load() != static_cast<int>(ErrorCode::Success)) return false;
          const Int s = top_nodes[static_cast<std::size_t>(local)];
          // The front's rows at most (its children's delays are final), and
          // the factor values it is assembled in.
          std::size_t f = static_cast<std::size_t>(keep.front_size(s));
          for (const Int c : keep.children(s))
            f += static_cast<std::size_t>(ws.cb_delayed[static_cast<std::size_t>(c)]);
          lane = lanes.pick(lane, tid, f * f, lane_room);
          FrontPass &P = tpass[static_cast<std::size_t>(lane)];
          // Delay budget of a top front: its children's end states, all
          // final once it is ready (written before the scheduler recorded
          // their completion, under its lock, or by this thread).
          BudgetState top_state;
          if (budget_regions) top_state = top_in_state(s);
          const int neg0 = P.st.inertia.negative;
          ErrorCode e;
          {
            // Deterministic mode: BLAS on one thread whatever the front's
            // share (its tile tasks still recruit blas_threads - 1 helpers).
            BlasThreadGuard blas(det ? 1 : blas_threads, ctrl.mkl_blocktime_ms);
            const PhaseTopFrontScope phase_top;
            // Control::top_critical_shares: BLAS follows the front's share,
            // which grows when the scheduler hands it threads that came free.
            const BlasShareScope share_scope(ctrl.top_critical_shares && !det ? &sched.share(local) : nullptr);
            const TopHelpersScope helpers_scope(&sched);
            const TileCtx tc{blas_threads, &sched};
            e = process_front(cx, P, 1 + lane, s, false, budget_regions ? &top_state : nullptr, &tc);
          }
          if (e != ErrorCode::Success) {
            failed.store(static_cast<int>(e));
            return false;
          }
          if (armed) count_negatives(P.st.inertia.negative - neg0);
          if (work_armed) count_work(P, work_batch);
          place_front(P, lane, s,
                      det ? post_pos[static_cast<std::size_t>(s)] : places.top_step[static_cast<std::size_t>(local)],
                      take_top_cols);
          ++P.st.top_part_fronts;
          P.diag_marks->emplace_back(s, P.diag->size());
          if (budget_regions) node_budget[static_cast<std::size_t>(s)] = top_state;
          // The counts above may have raised the stop.
          return failed.load() == static_cast<int>(ErrorCode::Success);
        };
        // The failure goes through the scheduler (false), which wakes the
        // threads that wait for this front.
        const auto run = [&](Int local, int blas_threads, int) {
          try {
            return run_front(local, blas_threads);
          } catch (const std::bad_alloc &) {
            out_of_memory();
            return false;
          }
        };
        sched.work(tid, run, [&](int) {
          lanes.release(lane);
          lane = -1;
        });
      });
    }
    st.top_part_queue_pops = sched.queue_pops();
    st.top_seconds = seconds_since(phase2_start);
    count_rest();
    status = static_cast<ErrorCode>(failed.load());
    st.parallel_subtrees = static_cast<int>(subtrees.size());

    if (status != ErrorCode::Success) {
      fkeep.solve_steps.clear();
      fkeep.dinv_offset.clear();
      // Partial counts (the threads are joined). A front never started
      // still has front_pass 0: the threads' passes are numbered from 1.
      for (int t = 0; t < threads; ++t) add_stats(st, tpass[static_cast<std::size_t>(t)].st);
      if (status == ErrorCode::InertiaExceeded)
        for (std::size_t si = 0; si < ns; ++si)
          if (front_pass[si] == 0) st.aborted_flops_skipped += predicted_front_flops(keep, si);
    } else {
      // Phase 3: the per-thread factors as one store. Solve order: every
      // subtree (each complete and independent), then the top in postorder.
      std::vector<std::size_t> fbase(static_cast<std::size_t>(threads) + 1, 0);
      std::vector<std::size_t> rbase(static_cast<std::size_t>(threads) + 1, 0);
      for (int t = 0; t < threads; ++t) {
        const std::size_t ti = static_cast<std::size_t>(t);
        fbase[ti + 1] = fbase[ti] + tpass[ti].fo;
        rbase[ti + 1] = rbase[ti] + tpass[ti].ro;
      }
      main.fo = fbase[static_cast<std::size_t>(threads)];
      main.ro = rbase[static_cast<std::size_t>(threads)];
      phase_mark("mf_p3");
      phase_sum_flush();
      if (in_place) {
        // Each slice holds exactly its pass's fill. Attached slices are the
        // final layout (offsets from the store's base); a slice that moved
        // to private memory makes the store gather into one array, in slice
        // order: the prefix-sum bases above.
        for (int t = 0; t < threads; ++t) {
          const std::size_t ti = static_cast<std::size_t>(t);
          fkeep.factor_values.slice(t).grow(tpass[ti].fo);
          fkeep.solve_row_indices.slice(t).grow(tpass[ti].ro);
        }
        if (fkeep.factor_values.all_attached() && fkeep.solve_row_indices.all_attached()) {
          for (int t = 0; t < threads; ++t) {
            fbase[static_cast<std::size_t>(t)] = fkeep.factor_values.slice_offset(t);
            rbase[static_cast<std::size_t>(t)] = fkeep.solve_row_indices.slice_offset(t);
          }
          main.fo = fkeep.factor_values.size();
          main.ro = fkeep.solve_row_indices.size();
        } else {
          const auto regather_start = PhaseClock::now();
          fkeep.factor_values.regather();
          fkeep.solve_row_indices.regather();
          ++st.factor_store_regathers;
          ++main.growths;
          st.gather_seconds = seconds_since(regather_start);
        }
      } else {
        const auto phase3_start = PhaseClock::now();
        grow(*fv_slice, main.fo, main.growths);
        grow(*sri_slice, main.ro, main.growths);
        double *const fvd = fv_slice->data();
        Int *const srid = sri_slice->data();
        const bool in_pieces =
            main.fo * sizeof(double) + main.ro * sizeof(Int) <= kCachedGatherBytes;
        run_pool([&](int tid) {
          const std::size_t ti = static_cast<std::size_t>(tid);
          const FrontPass &P = tpass[ti];
          assert(P.fo <= P.fv->size() && fbase[ti] + P.fo <= fv_slice->size());
          assert(P.ro <= P.sri->size() && rbase[ti] + P.ro <= sri_slice->size());
          gather_copy(P.fv->data(), P.fo, fvd + fbase[ti], in_pieces);
          gather_copy(P.sri->data(), P.ro, srid + rbase[ti], in_pieces);
        });
        st.gather_seconds = seconds_since(phase3_start);
      }
      phase_mark("mf_gathered");
      // Offsets of a pass whose values ended up elsewhere than in its slice.
      bool moved = false;
      for (int t = 0; t < threads; ++t) {
        const std::size_t ti = static_cast<std::size_t>(t);
        moved = moved || static_cast<LongInt>(fbase[ti]) != fbase0[ti] || static_cast<LongInt>(rbase[ti]) != rbase0[ti];
        add_stats(st, tpass[ti].st);
        main.growths += tpass[ti].growths;
        pf_hash += tpass[ti].pf_hash;
        max_p = std::max(max_p, tpass[ti].max_p);
      }
      if (moved) {
        const auto relocate = [&](Int s, std::size_t at) {
          const std::size_t ti = static_cast<std::size_t>(front_pass[static_cast<std::size_t>(s)] - 1);
          SolveStep &step = fkeep.solve_steps[at];
          step.factor_offset += static_cast<LongInt>(fbase[ti]) - fbase0[ti];
          step.row_offset += static_cast<LongInt>(rbase[ti]) - rbase0[ti];
          fkeep.factor_col_ptr[static_cast<std::size_t>(s)] = step.factor_offset;
        };
        for (std::size_t i = 0; i < subtrees.size(); ++i)
          for (std::size_t k = subtrees[i].first; k <= subtrees[i].second; ++k)
            relocate(keep.postorder[k], det ? k : places.task_step[i] + (k - subtrees[i].first));
        for (std::size_t i = 0; i < top_nodes.size(); ++i)
          relocate(top_nodes[i], det ? post_pos[static_cast<std::size_t>(top_nodes[i])] : places.top_step[i]);
      }
      phase_mark("mf_steps");
      // D entries in elimination order: fronts by their position in the
      // postorder (children before parents), each front's entries in pivot
      // order. Thread assignment and the top phase's completion order vary
      // run to run; this order does not, and only the solve of a non-inline
      // factor reads it (entry by entry, in any order). The threads' lists
      // and marks move into the FactorKeep (their buffers come back next
      // time) and diag() merges them in this order: on first use, or here
      // without Control::lazy_diag_entries.
      auto &merge = fkeep.diag_merge;
      merge.parts.resize(static_cast<std::size_t>(threads));
      merge.marks.resize(static_cast<std::size_t>(threads));
      for (int t = 0; t < threads; ++t) {
        const std::size_t ti = static_cast<std::size_t>(t);
        merge.parts[ti].swap(*tpass[ti].diag);
        merge.marks[ti].swap(*tpass[ti].diag_marks);
      }
      merge.post_pos = tbuf.post_pos;
      fkeep.diag_entries.clear();
      merge.pending.store(true, std::memory_order_release);
      if (!ctrl.lazy_diag_entries) fkeep.diag();
      phase_mark("mf_diag");
      if (!det) {
        fkeep.solve_top_begin = static_cast<LongInt>(places.top_begin);
        // The solve takes subtrees in this order: heaviest (stored entries)
        // first, so the last ones to start are small.
        std::vector<std::size_t> by_entries(subtrees.size());
        std::iota(by_entries.begin(), by_entries.end(), std::size_t{0});
        std::sort(by_entries.begin(), by_entries.end(), [&](std::size_t a, std::size_t b) {
          return task_entries[a] > task_entries[b] || (task_entries[a] == task_entries[b] && a < b);
        });
        fkeep.solve_subtree_parent.clear();
        fkeep.solve_subtree_thread.clear();
        fkeep.solve_max_front = st.max_front;
        for (const std::size_t i : by_entries) {
          const auto first = static_cast<LongInt>(places.task_step[i]);
          fkeep.solve_subtree_parent.push_back(places.task_parent[i]);
          // front_pass: 1 + the pass that factored the front.
          fkeep.solve_subtree_thread.push_back(
              front_pass[static_cast<std::size_t>(keep.postorder[subtrees[i].second])] - 1);
          fkeep.solve_subtrees.emplace_back(
              first, first + static_cast<LongInt>(subtrees[i].second - subtrees[i].first + 1));
        }
        fkeep.solve_top_parent = places.step_parent;
        auto &lc = tbuf.layout;
        if (lc.analysis != keep.serial || lc.threads != threads || lc.top_parent != places.step_parent) {
          lc.analysis = ctrl.cached_solve_layout ? keep.serial : 0;
          lc.threads = threads;
          lc.top_parent = places.step_parent;
          lc.rows_valid = false;
        }
      }
      phase_mark("mf_top");
    }
  }

  ws.capacity_growths_last_call += main.growths;
  ws.front_heap_allocations_last_call += main.growths;
  add_stats(st, main.st);

  // Leave the stack bookkeeping consistent for the next planning pass.
  if (status != ErrorCode::Success) {
    fkeep.solve_subtrees.clear();
    fkeep.solve_threads = 1;
    fkeep.solve_speedup = 1.0;
    std::fill(ws.cb_size.begin(), ws.cb_size.end(), Int{0});
    std::fill(ws.cb_delayed.begin(), ws.cb_delayed.end(), Int{0});
    if (ws.tree_par) {
      ws.tree_par->layout.analysis = 0;
      ws.tree_par->layout.rows_valid = false;
    }
    if (in_place) {
      fkeep.factor_values.clear();
      fkeep.solve_row_indices.clear();
    }
    return status;
  }
  fkeep.factor_col_ptr[ns] = static_cast<LongInt>(main.fo);
  // The tree's cost in the fronts' realized sizes; the last one's stands when
  // no size changed since.
  const bool same_sizes = threads > 1 && ws.realized_print == pf_hash && ws.realized_analysis == keep.serial &&
                          ws.realized_per_front_entry == ctrl.thread_cost_per_front_entry &&
                          ws.realized_per_front == ctrl.thread_cost_per_front;
  if ((front_costs || crit_shares) && same_sizes) {
    ws.realized_valid = true;
  } else if (front_costs || crit_shares) {
    // Priced as Control::thread_plan_front_costs prices (the same model with
    // front costs on), whichever of the two recorded the sizes.
    double total = 0.0;
    for (std::size_t si = 0; si < ns; ++si) {
      const double f = static_cast<double>(ws.realized_rows[si]);
      total += f * f * static_cast<double>(ws.realized_pivots[si]) +
               ctrl.thread_cost_per_front_entry * f * f + ctrl.thread_cost_per_front;
    }
    ws.realized_total = total;
    ws.realized_print = threads > 1 ? pf_hash : 0;
    ws.realized_per_front_entry = ctrl.thread_cost_per_front_entry;
    ws.realized_per_front = ctrl.thread_cost_per_front;
    ws.realized_analysis = keep.serial;
    ws.realized_valid = true;
  }
  if (in_place) {
    fkeep.factor_values.trim();
    fkeep.solve_row_indices.trim();
  } else {
    fv_slice->grow(main.fo);
    sri_slice->grow(main.ro);
  }
  // Control::cached_solve_layout: the top rows, their slots and the solve's
  // thread count are those of the cached layout when its top tree was reused
  // and every step's (p, f) and every top step's rows are unchanged.
  bool layout_reused = false;
  if (ctrl.cached_solve_layout && !fkeep.solve_subtrees.empty() && ws.tree_par &&
      ws.tree_par->layout.analysis == keep.serial && ws.tree_par->layout.rows_valid) {
    auto &lc = ws.tree_par->layout;
    bool same = lc.pf_hash == pf_hash;
    std::size_t at = 0;
    for (std::size_t k = static_cast<std::size_t>(fkeep.solve_top_begin); same && k < fkeep.solve_steps.size(); ++k) {
      const SolveStep &step = fkeep.solve_steps[k];
      const Int *rows = fkeep.solve_row_indices.data() + step.row_offset;
      same = at + static_cast<std::size_t>(step.p) <= lc.top_rows.size() &&
             std::equal(rows, rows + step.p, lc.top_rows.begin() + static_cast<std::ptrdiff_t>(at));
      at += static_cast<std::size_t>(step.p);
    }
    same = same && at == lc.top_rows.size();
    if (same) {
      fkeep.solve_top_rows = lc.top_rows;
      if (fkeep.top_layout_gen != lc.gen || fkeep.solve_top_slot.size() != n) {
        fkeep.solve_top_slot.assign(n, -1);
        for (std::size_t i = 0; i < lc.top_rows.size(); ++i)
          fkeep.solve_top_slot[static_cast<std::size_t>(lc.top_rows[i])] = static_cast<Int>(i);
        fkeep.top_layout_gen = lc.gen;
      }
      fkeep.solve_threads = lc.solve_threads;
      fkeep.solve_speedup = lc.solve_speedup;
      layout_reused = true;
      st.solve_layout_reused = 1;
    }
  }
  if (!fkeep.solve_subtrees.empty() && !layout_reused) {
    // Pivot rows of the top part (delayed subtree pivots included): the
    // parallel forward solve sends subtree updates to them through
    // per-thread buffers.
    if (fkeep.solve_top_slot.size() != n) fkeep.solve_top_slot.assign(n, -1);
    else std::fill(fkeep.solve_top_slot.begin(), fkeep.solve_top_slot.end(), Int{-1});
    std::vector<double> top_work;  // p f per step, the solve's cost model
    top_work.reserve(fkeep.solve_steps.size() - static_cast<std::size_t>(fkeep.solve_top_begin));
    for (std::size_t k = static_cast<std::size_t>(fkeep.solve_top_begin);
         k < fkeep.solve_steps.size(); ++k) {
      const SolveStep &step = fkeep.solve_steps[k];
      const Int *rows = fkeep.solve_row_indices.data() + step.row_offset;
      for (int i = 0; i < step.p; ++i) {
        fkeep.solve_top_slot[static_cast<std::size_t>(rows[i])] =
            static_cast<Int>(fkeep.solve_top_rows.size());
        fkeep.solve_top_rows.push_back(rows[i]);
      }
      top_work.push_back(static_cast<double>(step.p) * step.f);
    }
    // The solve's own thread count: its subtrees and top part weigh
    // differently from the factorization's (p f, not f^2 p). auto_threads
    // off: the factorization's thread count (the plan is evaluated for
    // SMF_BENCH_PLAN_TRACE only).
    std::vector<double> sub_work;
    sub_work.reserve(fkeep.solve_subtrees.size());
    for (const auto &[b, e] : fkeep.solve_subtrees) {
      double w = 0.0;
      for (auto k = static_cast<std::size_t>(b); k < static_cast<std::size_t>(e); ++k)
        w += static_cast<double>(fkeep.solve_steps[k].p) * fkeep.solve_steps[k].f;
      sub_work.push_back(w);
    }
    const SolveCosts costs{ctrl.solve_cost_per_thread, ctrl.solve_cost_per_top_step,
                           ctrl.solve_cost_per_top_row};
    if (ctrl.auto_threads || plan_trace_enabled())
      fkeep.solve_threads =
          plan_solve_threads(sub_work, top_work, fkeep.solve_top_parent,
                             fkeep.solve_top_rows.size(), ctrl.num_threads, costs);
    if (!ctrl.auto_threads) fkeep.solve_threads = threads;
    // A solve runs at most one thread per subtree (it takes min(want,
    // subtrees)): store what a solve can use.
    fkeep.solve_threads =
        std::min(fkeep.solve_threads, static_cast<int>(fkeep.solve_subtrees.size()));
    const SolvePlanTerms terms = solve_plan_terms(sub_work, top_work, fkeep.solve_top_parent,
                                                  fkeep.solve_top_rows.size());
    fkeep.solve_speedup =
        solve_plan_cost(terms, 1, costs) / solve_plan_cost(terms, fkeep.solve_threads, costs);
    fkeep.top_layout_gen = 0;
    if (ctrl.cached_solve_layout && ws.tree_par && ws.tree_par->layout.analysis == keep.serial) {
      static std::atomic<std::uint64_t> next_gen{0};
      auto &lc = ws.tree_par->layout;
      lc.pf_hash = pf_hash;
      lc.top_rows = fkeep.solve_top_rows;
      lc.solve_threads = fkeep.solve_threads;
      lc.solve_speedup = fkeep.solve_speedup;
      lc.gen = ++next_gen;
      lc.rows_valid = true;
      fkeep.top_layout_gen = lc.gen;
    }
    phase_mark("mf_toprows");
  }
  if (threads > 1 && ctrl.parallel_dinv && ctrl.small_solve_kernels && fkeep.inline_d)
    fkeep.solve_small_fronts = max_p < kInvDiagMinPivots;  // D^-1 is in place (place_front)
  else  // the serial engine pushed its pivots and its solve steps front by front
    finish_solve_layout(fkeep, ctrl.small_solve_kernels, threads <= 1);
  phase_mark("mf_ret");
  return ErrorCode::Success;
}

} // namespace smf
