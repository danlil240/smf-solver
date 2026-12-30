#include "smf/solve_forward.hpp"

#include "smf/analysis.hpp"
#include "smf/blas_thread_guard.hpp"
#include "smf/dense_kernel.hpp"
#include "smf/factor_posdef.hpp"
#include "smf/solve_diag.hpp"
#include "smf/solve_pool.hpp"
#include "smf/supernode.hpp"
#include "smf/workspace.hpp"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <span>
#include <vector>

namespace smf {

namespace {

static const std::vector<Int> &get_or_compute_postorder(
    const AnalysisKeep &ak, std::vector<Int> &local_buf) {
  if (!ak.postorder.empty())
    return ak.postorder;

  const Int ns = static_cast<Int>(ak.supernodes.size());
  local_buf.reserve(static_cast<std::size_t>(ns));
  std::vector<std::pair<Int, Int>> stack;
  stack.reserve(static_cast<std::size_t>(ns));
  for (Int i = 0; i < ns; ++i) {
    if (ak.supernodes[static_cast<std::size_t>(i)].parent == -1)
      stack.push_back({i, 0});
  }
  while (!stack.empty()) {
    auto &[node, child_pos] = stack.back();
    const std::span<const Int> children = ak.children(node);
    if (child_pos < static_cast<Int>(children.size())) {
      stack.push_back({children[static_cast<std::size_t>(child_pos++)], 0});
    } else {
      local_buf.push_back(node);
      stack.pop_back();
    }
  }
  return local_buf;
}

static void solve_lower_nonunit_small(double *b, int p, const double *L,
                                      int lda) {
  for (int col = 0; col < p; ++col) {
    b[col] /= L[static_cast<std::ptrdiff_t>(col) * lda + col];
    const double xcol = b[col];
    const double *lcol = L + static_cast<std::ptrdiff_t>(col) * lda;
    for (int row = col + 1; row < p; ++row)
      b[row] -= lcol[row] * xcol;
  }
}

static void solve_lower_unit_small(double *b, int p, const double *L,
                                   int lda) {
  for (int col = 0; col < p; ++col) {
    const double xcol = b[col];
    const double *lcol = L + static_cast<std::ptrdiff_t>(col) * lda;
    for (int row = col + 1; row < p; ++row)
      b[row] -= lcol[row] * xcol;
  }
}

// Updates to the extended rows of a front: x[r] -= v. In a parallel
// subtree, rows the top part pivots go to the thread's buffer instead
// (applied before the top is solved), since sibling subtrees share them.
struct DirectUpdate {
  double *x;
  void operator()(Int r, double v) const { x[r] -= v; }
};

struct SplitUpdate {
  double *x;
  const Int *top_slot;
  double *top;
  void operator()(Int r, double v) const {
    const Int s = top_slot[r];
    if (s < 0)
      x[r] -= v;
    else
      top[s] += v;
  }
};

// In the top part's DAG, sibling fronts run concurrently and may share
// ancestor rows: updates are atomic adds (rarely contended).
struct AtomicUpdate {
  double *x;
  void operator()(Int r, double v) const {
#if defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
    std::atomic_ref<double>(x[r]).fetch_sub(v, std::memory_order_relaxed);
#else
    auto *p = reinterpret_cast<std::uint64_t *>(&x[r]);
    std::uint64_t expected = __atomic_load_n(p, __ATOMIC_RELAXED);
    for (;;) {
      const std::uint64_t desired =
          smf::bit_cast<std::uint64_t>(smf::bit_cast<double>(expected) - v);
      if (__atomic_compare_exchange_n(p, &expected, desired, true,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED))
        break;
    }
#endif
  }
};

// One front of L^{-1}: pivot rows rows[0, p), extended rows rows[p, f),
// L stored column-major with leading dimension f.
// Linv: the front's cached L11^-1 (p x p, FactorKeep::inv_diag), or null.
template <class Update>
void forward_front(const double *L, const double *Linv, const Int *rows, int p,
                   int f, bool posdef, double *xcol, std::vector<double> &b_loc,
                   std::vector<double> &b_ext, Update upd) {
  const int q = f - p; // extended rows
  if (p <= 0)
    return;

  if (p == 1) {
    const Int row0 = rows[0];
    double x0 = xcol[row0];
    if (posdef)
      x0 /= L[0];
    xcol[row0] = x0;
    for (int k = 1; k < f; ++k)
      upd(rows[k], L[k] * x0);
    return;
  }

  if (p == 2) {
    const Int row0 = rows[0];
    const Int row1 = rows[1];
    double x0 = xcol[row0];
    if (posdef)
      x0 /= L[0];
    double x1 = xcol[row1] - L[1] * x0;
    if (posdef)
      x1 /= L[static_cast<std::ptrdiff_t>(f) + 1];
    xcol[row0] = x0;
    xcol[row1] = x1;
    const double *col0 = L;
    const double *col1 = L + static_cast<std::ptrdiff_t>(f);
    for (int k = 2; k < f; ++k)
      upd(rows[k], col0[k] * x0 + col1[k] * x1);
    return;
  }

  // Small fronts, direct updates: gather all f rows once and eliminate
  // column by column over the contiguous vector (pivot and extended rows
  // alike), then scatter once. One loop nest instead of the triangular
  // kernel, the L21 product and the update pass (robot_arm's fronts: f <= 27).
  if constexpr (std::is_same_v<Update, DirectUpdate>) {
    if (p * q <= 4096 && p <= 16) {
      if (b_ext.size() < static_cast<std::size_t>(f))
        b_ext.resize(static_cast<std::size_t>(f));
      double *w = b_ext.data();
      for (int i = 0; i < f; ++i)
        w[i] = xcol[rows[i]];
      for (int j = 0; j < p; ++j) {
        const double *col = L + static_cast<std::ptrdiff_t>(j) * f;
        if (posdef)
          w[j] /= col[j];
        const double xj = w[j];
        for (int i = j + 1; i < f; ++i)
          w[i] -= col[i] * xj;
      }
      for (int i = 0; i < f; ++i)
        xcol[rows[i]] = w[i];
      return;
    }
  }

  if (b_loc.size() < static_cast<std::size_t>(p))
    b_loc.resize(static_cast<std::size_t>(p));
  if (Linv) {
    // (a, b) with the cached inverse: gather into b_ext, b_loc = L11^-1 b.
    if (b_ext.size() < static_cast<std::size_t>(std::max(p, q)))
      b_ext.resize(static_cast<std::size_t>(std::max(p, q)));
    for (int k = 0; k < p; ++k)
      b_ext[static_cast<std::size_t>(k)] = xcol[rows[k]];
    smf_dgemv(b_loc.data(), p, p, Linv, p, b_ext.data(), 1.0, 0.0);
  } else {
    // (a) Gather pivot values: b_loc[k] = xcol[ row_indices[k] ]
    for (int k = 0; k < p; ++k)
      b_loc[static_cast<std::size_t>(k)] = xcol[rows[k]];

    // (b) Solve L11 * y = b_loc. Most captured KKT fronts are tiny; direct
    // kernels avoid thousands of CBLAS calls while preserving BLAS for
    // larger dense fronts.
    if (posdef) {
      if (p <= 16)
        solve_lower_nonunit_small(b_loc.data(), p, L, f);
      else
        smf_dtrsv_lower(b_loc.data(), p, L, f);
    } else {
      if (p <= 16)
        solve_lower_unit_small(b_loc.data(), p, L, f);
      else
        smf_dtrsv_lower_unit(b_loc.data(), p, L, f);
    }
  }

  // (c) Scatter pivot values back
  for (int k = 0; k < p; ++k)
    xcol[rows[k]] = b_loc[static_cast<std::size_t>(k)];

  // (d) Extended rows: t = L21 * b_loc, accumulated contiguously and
  // applied once per row.
  if (q > 0) {
    if (b_ext.size() < static_cast<std::size_t>(q))
      b_ext.resize(static_cast<std::size_t>(q));
    double *t = b_ext.data();
    if (p * q <= 4096) {
      {
        const double x0 = b_loc[0];
        const double *col = L + p;
        for (int k = 0; k < q; ++k)
          t[k] = col[k] * x0;
      }
      for (int j = 1; j < p; ++j) {
        const double xj = b_loc[static_cast<std::size_t>(j)];
        const double *col = L + static_cast<std::ptrdiff_t>(j) * f + p;
        for (int k = 0; k < q; ++k)
          t[k] += col[k] * xj;
      }
    } else {
      smf_dgemv(t, q, p, L + p, f, b_loc.data(), 1.0, 0.0);
    }
    for (int k = 0; k < q; ++k)
      upd(rows[p + k], t[k]);
  }
}

// One front of L^{-1} for nrhs columns at once (x with stride ldx), serial
// direct updates: the f rows of every column gathered into W (f x nrhs),
// then BLAS-3 (L11^-1 W1 or TRSM, W2 -= L21 W1) on fronts of at least
// kInvDiagMinPivots pivots, forward_front's column elimination loop below.
void forward_front_block(const double *L, const double *Linv, const Int *rows,
                         int p, int f, bool posdef, double *x, std::ptrdiff_t ldx,
                         int nrhs, std::vector<double> &wbuf,
                         std::vector<double> &tbuf) {
  if (p <= 0)
    return;
  const int q = f - p;
  const std::size_t need = static_cast<std::size_t>(f) * static_cast<std::size_t>(nrhs);
  if (wbuf.size() < need)
    wbuf.resize(need);
  double *W = wbuf.data();
  for (int r = 0; r < nrhs; ++r) {
    const double *xc = x + r * ldx;
    double *w = W + static_cast<std::ptrdiff_t>(r) * f;
    for (int i = 0; i < f; ++i)
      w[i] = xc[rows[i]];
  }
  if (p < kInvDiagMinPivots && Linv == nullptr) {
    for (int r = 0; r < nrhs; ++r) {
      double *w = W + static_cast<std::ptrdiff_t>(r) * f;
      for (int j = 0; j < p; ++j) {
        const double *col = L + static_cast<std::ptrdiff_t>(j) * f;
        if (posdef)
          w[j] /= col[j];
        const double xj = w[j];
        for (int i = j + 1; i < f; ++i)
          w[i] -= col[i] * xj;
      }
    }
  } else {
    if (Linv) {
      const std::size_t tneed = static_cast<std::size_t>(p) * static_cast<std::size_t>(nrhs);
      if (tbuf.size() < tneed)
        tbuf.resize(tneed);
      smf_dgemm(tbuf.data(), p, nrhs, p, Linv, p, W, f, p, 1.0, 0.0);
      for (int r = 0; r < nrhs; ++r)
        std::copy_n(tbuf.data() + static_cast<std::ptrdiff_t>(r) * p, p,
                    W + static_cast<std::ptrdiff_t>(r) * f);
    } else {
      smf_dtrsm_left_lower(W, p, nrhs, L, f, f, /*trans=*/false, /*unit=*/!posdef);
    }
    if (q > 0)
      smf_dgemm(W + p, q, nrhs, p, L + p, f, W, f, f, -1.0, 1.0);
  }
  for (int r = 0; r < nrhs; ++r) {
    double *xc = x + r * ldx;
    const double *w = W + static_cast<std::ptrdiff_t>(r) * f;
    for (int i = 0; i < f; ++i)
      xc[rows[i]] = w[i];
  }
}

} // anonymous namespace

void solve_forward(const FactorKeep &fkeep, double *x, int n, int nrhs,
                   SolveWorkspace &ws, int num_threads, bool permute) {
  if (n <= 0 || nrhs <= 0 || x == nullptr)
    return;

  if (fkeep.use_banded_spd) {
    if (n != fkeep.band_n ||
        static_cast<int>(fkeep.iperm.size()) != n ||
        fkeep.band_factor.size() <
            static_cast<std::size_t>(fkeep.band_kd + 1) * static_cast<std::size_t>(n)) {
      return;
    }
    if (permute) {
      std::vector<double> &tmp = ws.tmp;
      tmp.resize(static_cast<std::size_t>(n));
      for (int rhs = 0; rhs < nrhs; ++rhs) {
        double *xcol = x + static_cast<std::ptrdiff_t>(rhs) * n;
        for (int j = 0; j < n; ++j)
          tmp[static_cast<std::size_t>(fkeep.iperm[static_cast<std::size_t>(j)])] = xcol[j];
        std::copy(tmp.begin(), tmp.end(), xcol);
      }
    }
    smf_dtbsv_lower(x, n, fkeep.band_kd, nrhs, fkeep.band_factor.data(),
                    fkeep.band_kd + 1, n, /*trans=*/false);
    return;
  }

  const std::vector<int> &iperm = fkeep.iperm;
  const bool use_steps = !fkeep.solve_steps.empty();
  const AnalysisKeep *ak = fkeep.analysis;
  if (!use_steps && ak == nullptr)
    return;
  std::vector<Int> po_buf;
  const std::vector<Int> *postorder = nullptr;
  const Int ns = use_steps ? static_cast<Int>(fkeep.solve_steps.size())
                           : static_cast<Int>((!ak->solve_postorder.empty()
                                                   ? ak->solve_postorder
                                                   : get_or_compute_postorder(*ak, po_buf))
                                                  .size());
  if (!use_steps) {
    postorder = &(!ak->solve_postorder.empty()
                      ? ak->solve_postorder
                      : get_or_compute_postorder(*ak, po_buf));
  }
  const bool posdef = fkeep.is_posdef;
  const bool has_inv = fkeep.inv_diag_offset.size() == fkeep.solve_steps.size();
  const auto step_front = [&](std::size_t k, const double *&L, const double *&Linv,
                              const Int *&rows, int &p, int &f) {
    const SolveStep &step = fkeep.solve_steps[k];
    rows = fkeep.solve_row_indices.data() + step.row_offset;
    L = fkeep.factor_values.data() + step.factor_offset;
    Linv = (has_inv && fkeep.inv_diag_offset[k] >= 0)
               ? fkeep.inv_diag.data() + fkeep.inv_diag_offset[k]
               : nullptr;
    p = step.p;
    f = step.f;
  };

  // Parallel layout from a tree-parallel factorization: independent
  // subtrees first, then the top of the tree. At most the factorization's
  // choice for this layout (FactorKeep::solve_threads).
  const std::size_t nsub = fkeep.solve_subtrees.size();
  const int want = std::min(num_threads, fkeep.solve_threads);
  const int threads =
      (use_steps && want > 1 && nsub >= 2 &&
       fkeep.solve_top_slot.size() == static_cast<std::size_t>(n) &&
       static_cast<LongInt>(fkeep.solve_top_parent.size()) ==
           static_cast<LongInt>(fkeep.solve_steps.size()) - fkeep.solve_top_begin)
          ? std::min<int>(want, static_cast<int>(nsub))
          : 1;

  std::vector<double> &tmp = ws.tmp;
  std::vector<double> &b_loc = ws.loc;
  std::vector<double> &b_ext = ws.ext;
  tmp.resize(static_cast<std::size_t>(n));

  // Several right-hand sides, serial: each front once for all columns.
  if (nrhs > 1 && threads == 1 && use_steps) {
    if (permute)
      for (int rhs = 0; rhs < nrhs; ++rhs) {
        double *xcol = x + static_cast<std::ptrdiff_t>(rhs) * n;
        for (int j = 0; j < n; ++j)
          tmp[static_cast<std::size_t>(iperm[static_cast<std::size_t>(j)])] = xcol[j];
        std::copy(tmp.begin(), tmp.end(), xcol);
      }
    for (std::size_t k = 0; k < fkeep.solve_steps.size(); ++k) {
      const double *L, *Linv;
      const Int *rows;
      int p, f;
      step_front(k, L, Linv, rows, p, f);
      forward_front_block(L, Linv, rows, p, f, posdef, x, n, nrhs, b_loc, b_ext);
    }
    return;
  }

  for (int rhs = 0; rhs < nrhs; ++rhs) {
    double *xcol = x + rhs * n;

    // Step 1: Apply P^T permutation: xcol_perm[iperm[j]] = xcol[j]
    if (permute) {
      for (int j = 0; j < n; ++j)
        tmp[static_cast<std::size_t>(iperm[static_cast<std::size_t>(j)])] =
            xcol[j];
      std::copy(tmp.begin(), tmp.end(), xcol);
    }

    // Step 2: Forward substitution — process supernodes in postorder
    if (threads > 1) {
      SolvePool &pool = ws.ensure_pool(threads);
      BlasSerialGuard serial_blas; // the caller is thread 0
      const std::size_t ntop = fkeep.solve_top_rows.size();
      std::atomic<std::size_t> next{0};
      const auto subtrees = [&](int tid) {
        auto &sc = ws.threads[static_cast<std::size_t>(tid)];
        sc.top.assign(ntop, 0.0);
        const SplitUpdate upd{xcol, fkeep.solve_top_slot.data(), sc.top.data()};
        for (;;) {
          const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
          if (i >= nsub)
            break;
          const auto [b, e] = fkeep.solve_subtrees[i];
          for (auto k = static_cast<std::size_t>(b); k < static_cast<std::size_t>(e); ++k) {
            const double *L, *Linv;
            const Int *rows;
            int p, f;
            step_front(k, L, Linv, rows, p, f);
            forward_front(L, Linv, rows, p, f, posdef, xcol, sc.loc, sc.ext, upd);
          }
        }
      };
      run_may_throw(pool, subtrees);

      // Subtree updates to top rows, summed over the threads' buffers in
      // contiguous slices.
      pool.run([&](int tid) {
        const std::size_t lo = ntop * static_cast<std::size_t>(tid) / static_cast<std::size_t>(threads);
        const std::size_t hi = ntop * static_cast<std::size_t>(tid + 1) / static_cast<std::size_t>(threads);
        for (std::size_t s = lo; s < hi; ++s) {
          double v = 0.0;
          for (int t = 0; t < threads; ++t)
            v += ws.threads[static_cast<std::size_t>(t)].top[s];
          xcol[fkeep.solve_top_rows[s]] -= v;
        }
      });

      // The top of the tree as a DAG: a front runs once its children are
      // done (all updates to its pivot rows are then in).
      const auto top_begin = static_cast<std::size_t>(fkeep.solve_top_begin);
      const std::size_t nts = fkeep.solve_steps.size() - top_begin;
      std::vector<std::atomic<int>> pending(nts);
      for (auto &c : pending)
        c.store(0, std::memory_order_relaxed);
      for (std::size_t i = 0; i < nts; ++i)
        if (fkeep.solve_top_parent[i] >= 0)
          pending[static_cast<std::size_t>(fkeep.solve_top_parent[i])].fetch_add(
              1, std::memory_order_relaxed);
      std::vector<int> ready;
      for (std::size_t i = 0; i < nts; ++i)
        if (pending[i].load(std::memory_order_relaxed) == 0)
          ready.push_back(static_cast<int>(i));
      run_dag(pool, static_cast<int>(nts), std::move(ready),
              [&](int i, int tid, const auto & /*release*/) {
                auto &sc = ws.threads[static_cast<std::size_t>(tid)];
                const double *L, *Linv;
                const Int *rows;
                int p, f;
                step_front(top_begin + static_cast<std::size_t>(i), L, Linv, rows, p, f);
                forward_front(L, Linv, rows, p, f, posdef, xcol, sc.loc, sc.ext,
                              AtomicUpdate{xcol});
                const Int par = fkeep.solve_top_parent[static_cast<std::size_t>(i)];
                // The last child to finish runs the parent itself.
                if (par >= 0 &&
                    pending[static_cast<std::size_t>(par)].fetch_sub(1, std::memory_order_acq_rel) == 1)
                  return static_cast<int>(par);
                return -1;
              });
      continue;
    }

    for (Int pos = 0; pos < ns; ++pos) {
      const Int *rows = nullptr;
      const double *L = nullptr;
      const double *Linv = nullptr;
      int p = 0;
      int f = 0;
      if (use_steps) {
        step_front(static_cast<std::size_t>(pos), L, Linv, rows, p, f);
      } else {
        const Int s = (*postorder)[static_cast<std::size_t>(pos)];
        const Supernode &sn = ak->supernodes[static_cast<std::size_t>(s)];
        rows = ak->front_rows(s).data();
        L = &fkeep.factor_values[static_cast<std::size_t>(
            fkeep.factor_col_ptr[static_cast<std::size_t>(s)])];
        p = static_cast<int>(sn.width());
        f = static_cast<int>(ak->front_size(s));
      }
      forward_front(L, Linv, rows, p, f, posdef, xcol, b_loc, b_ext, DirectUpdate{xcol});
    }
  }
}

void solve_forward(const FactorKeep &fkeep, double *x, int n, int nrhs) {
  SolveWorkspace ws;
  solve_forward(fkeep, x, n, nrhs, ws);
}

} // namespace smf
