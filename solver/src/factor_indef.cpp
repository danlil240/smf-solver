#include "smf/factor_indef.hpp"
#include "smf/solve_backward.hpp"
#include "smf/solve_diag.hpp"
#include "smf/solve_forward.hpp"
#include "smf/blas_thread_guard.hpp"
#include "smf/determinism.hpp"
#include "smf/blocked_indef.hpp"
#include "smf/multifrontal_serial.hpp"
#include "smf/numeric_front.hpp"
#include "smf/pivoting.hpp"
#include "smf/scaling.hpp"
#include "smf/threading.hpp"
#include "smf/workspace.hpp"
#include "phase_trace.hpp"
#include "parallel/par_for.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace smf {

namespace {

// Control::delay_budget: static pivot tolerance (relative to max|A| after
// scaling) of the fronts after the budget, sqrt(eps) scale as in MA57.
constexpr double kDelayBudgetStaticTol = 1e-8;

// Control::zero_pivot_tol. The smallest over the columns of max |a_ij|, of a
// symmetric matrix given by its lower triangle; columns of zeros are left out.
double smallest_column_max(const std::vector<Int> &ptr, const std::vector<Int> &idx,
                           const std::vector<double> &val) {
  const std::size_t n = ptr.empty() ? 0 : ptr.size() - 1;
  std::vector<double> col_max(n, 0.0);
  for (std::size_t j = 0; j < n; ++j)
    for (std::size_t p = static_cast<std::size_t>(ptr[j]); p < static_cast<std::size_t>(ptr[j + 1]); ++p) {
      const double a = std::abs(val[p]);
      double &r = col_max[static_cast<std::size_t>(idx[p])];
      r = std::max(r, a);
      col_max[j] = std::max(col_max[j], a);
    }
  double smallest = 0.0;
  for (const double m : col_max)
    if (m > 0.0 && (smallest == 0.0 || m < smallest)) smallest = m;
  return smallest;
}

// Whether the finished factor solves A x = b for a b that has a solution
// (A times ones), to a residual of 1e-8 |b|. (ptr, idx, val): A, permuted and
// scaled, its lower triangle.
bool factor_solves(const FactorKeep &fkeep, const std::vector<Int> &ptr, const std::vector<Int> &idx,
                   const std::vector<double> &val, int threads) {
  const std::size_t n = ptr.size() - 1;
  // y += s A x, A given by its lower triangle
  const auto add_product = [&](double s, const std::vector<double> &x, std::vector<double> &y) {
    for (std::size_t j = 0; j < n; ++j)
      for (std::size_t p = static_cast<std::size_t>(ptr[j]); p < static_cast<std::size_t>(ptr[j + 1]); ++p) {
        const std::size_t i = static_cast<std::size_t>(idx[p]);
        y[i] += s * val[p] * x[j];
        if (i != j) y[j] += s * val[p] * x[i];
      }
  };
  const auto max_abs = [](const std::vector<double> &v) {
    double m = 0.0;
    for (const double a : v) m = std::isfinite(a) ? std::max(m, std::abs(a)) : std::numeric_limits<double>::infinity();
    return m;
  };
  std::vector<double> b(n, 0.0);
  add_product(1.0, std::vector<double>(n, 1.0), b);
  std::vector<double> x = b;
  SolveWorkspace ws;
  solve_forward(fkeep, x.data(), static_cast<int>(n), 1, ws, threads, /*permute=*/false);
  const bool fused = backward_applies_diag(fkeep);
  if (!fused) solve_diag(fkeep, x.data(), static_cast<int>(n));
  solve_backward(fkeep, x.data(), static_cast<int>(n), 1, ws, threads, /*apply_diag=*/fused, /*permute=*/false);
  std::vector<double> r = b;
  add_product(-1.0, x, r);
  return max_abs(r) <= 1e-8 * max_abs(b);
}

// An upper bound of smallest_column_max(), from a few columns: the first column
// of a supernode without children has no entry left of its diagonal, so its
// stored part is the whole column. Infinity when those are zero.
double smallest_column_bound(const AnalysisKeep &keep, const std::vector<Int> &ptr,
                             const std::vector<double> &val) {
  double bound = std::numeric_limits<double>::infinity();
  if (keep.child_ptr.size() != keep.supernodes.size() + 1) return bound;
  int columns = 0;
  for (std::size_t s = 0; s < keep.supernodes.size() && columns < 64; ++s) {
    if (keep.child_ptr[s] != keep.child_ptr[s + 1]) continue;
    ++columns;
    const std::size_t j = static_cast<std::size_t>(keep.supernodes[s].col_start);
    double m = 0.0;
    for (std::size_t p = static_cast<std::size_t>(ptr[j]); p < static_cast<std::size_t>(ptr[j + 1]); ++p)
      m = std::max(m, std::abs(val[p]));
    if (m > 0.0) bound = std::min(bound, m);
  }
  return bound;
}

// Ranges of solve steps, in order, that hold the given fronts and all their
// descendants: everything that was subtracted from the fronts' rows.
std::vector<std::pair<std::size_t, std::size_t>> steps_below(const AnalysisKeep &keep, const FactorKeep &fkeep,
                                                             const std::vector<Int> &fronts) {
  std::vector<std::pair<LongInt, Int>> at;  // a front by where its columns start in L
  at.reserve(fronts.size());
  for (const Int s : fronts) at.emplace_back(fkeep.factor_col_ptr[static_cast<std::size_t>(s)], s);
  std::sort(at.begin(), at.end());
  std::vector<std::pair<std::size_t, Int>> last;  // step, front
  last.reserve(at.size());
  for (std::size_t k = 0; k < fkeep.solve_steps.size() && last.size() < at.size(); ++k) {
    const SolveStep &step = fkeep.solve_steps[k];
    if (step.p == 0) continue;
    const auto it = std::lower_bound(at.begin(), at.end(), std::pair<LongInt, Int>{step.factor_offset, Int{0}});
    if (it != at.end() && it->first == step.factor_offset) last.emplace_back(k, it->second);
  }
  // Every front has a step, and the steps are in postorder, so a front's
  // descendants come right before it. Only a tree-parallel factorization's top
  // part has them elsewhere before it.
  const std::size_t in_order = fkeep.solve_subtrees.empty() ? fkeep.solve_steps.size()
                                                            : static_cast<std::size_t>(fkeep.solve_top_begin);
  std::vector<std::pair<std::size_t, std::size_t>> ranges;
  std::vector<Int> stack;
  for (auto it = last.rbegin(); it != last.rend(); ++it) {
    const auto [k, s] = *it;
    if (!ranges.empty() && k >= ranges.back().first) continue;  // a descendant of the last one
    std::size_t count = 0;
    stack.assign(1, s);
    if (k >= in_order) {
      count = k + 1;
      stack.clear();
    }
    while (!stack.empty()) {
      const std::size_t t = static_cast<std::size_t>(stack.back());
      stack.pop_back();
      ++count;
      for (Int c = keep.child_ptr[t]; c < keep.child_ptr[t + 1]; ++c)
        stack.push_back(keep.child_idx[static_cast<std::size_t>(c)]);
    }
    ranges.emplace_back(k + 1 - std::min(count, k + 1), k + 1);
  }
  std::reverse(ranges.begin(), ranges.end());
  return ranges;
}

// Control::zero_pivot_tol: the threshold below which a second factorization
// takes values as zero, or 0 when the finished factor needs none: it has no
// pivot that is a rounding error and that the threshold would take as zero, or
// the threshold would also change other tiny pivots and the factor solves as
// it is. `keep_if_solves`: one that solves as it is stays in any case, since
// a factor with zero pivots is an error (Control::continue_on_singular off) or
// their count is not wanted (Control::exact_zero_pivots off). (ptr, idx, val):
// the factored matrix, permuted and scaled.
// `fronts`: SerialFactorStats::tiny_pivot_fronts by `bound`, a zero threshold
// at least as large as the one returned.
double roundoff_pivot_threshold(const AnalysisKeep &keep, const FactorKeep &fkeep,
                                const std::vector<Int> &fronts, double bound,
                                const std::vector<Int> &ptr, const std::vector<Int> &idx,
                                const std::vector<double> &val,
                                double tol, bool keep_if_solves, int threads) {
  // Pivots at or above the threshold would stay in a second factorization. That
  // includes a 2x2 pivot with a tiny determinant beside a huge entry, common in
  // barrier KKT matrices: (6e-4 1e5; 1e5 -7e12) leaves 3e-3 once -7e12 is
  // eliminated. Its 6e-4 may well be a rounding error, but at a threshold of
  // 1e-13 no zero comes of it, only the same inertia after twice the time
  // (kkt_nsct and hangGlider_3 at u = 1e-8).
  const std::size_t n = ptr.size() - 1;

  // The pivot at column c of a step, from the D entries inside L (a nonzero in
  // the slot above the diagonal marks a 2x2 pivot). FactorKeep::diag() would
  // merge the threads' lists here.
  const auto pivot_at = [](const SolveStep &step, const double *L, std::size_t c) {
    const std::size_t f = static_cast<std::size_t>(step.f);
    DiagSolveEntry e;
    e.tag = 1;
    e.d00 = L[c * f + c];
    if (c + 1 < static_cast<std::size_t>(step.p) && L[(c + 1) * f + c] != 0.0) {
      e.tag = 2;
      e.d10 = L[(c + 1) * f + c];
      e.d11 = L[(c + 1) * f + c + 1];
    }
    return e;
  };

  // Whether a tiny pivot at the zero threshold `below` is a rounding error that
  // it would take as zero (found), and whether one is not a rounding error
  // (others). Stops once both are known; `first`: only looks for the first, in
  // the steps that matter for `fronts`.
  bool found = false, others = false;
  const auto scan = [&](double below, bool first) {
    found = others = false;
    const std::vector<std::pair<std::size_t, std::size_t>> ranges =
        first ? steps_below(keep, fkeep, fronts)
              : std::vector<std::pair<std::size_t, std::size_t>>{{0, fkeep.solve_steps.size()}};
    // Only the rows of tiny pivots are needed: a pass over the row lists and
    // few entries of L, not over the whole factor.
    // terms: |a_ii| plus the magnitudes of all that was subtracted from it,
    // so the rounding error of the entry (i, j) is about
    // eps sqrt(terms_i terms_j). error: what pivots that are rounding errors
    // subtracted from it, which is an error in full. Both are complete for a
    // row once the steps before its own are done.
    struct Row { double terms = 0.0, error = 0.0; };
    std::vector<Row> wanted;
    std::vector<Int> slot(n, Int{-1});  // row -> wanted
    const auto want = [&](Int row) {
      const std::size_t j = static_cast<std::size_t>(row);
      slot[j] = static_cast<Int>(wanted.size());
      wanted.push_back({});
      for (std::size_t p = static_cast<std::size_t>(ptr[j]); p < static_cast<std::size_t>(ptr[j + 1]); ++p)
        if (static_cast<std::size_t>(idx[p]) == j) wanted.back().terms = std::abs(val[p]);
    };
    const auto for_steps = [&](const auto &visit) {
      for (const auto &[begin, end] : ranges)
        for (std::size_t k = begin; k < end; ++k) visit(k);
    };
    for_steps([&](std::size_t k) {
      const SolveStep &step = fkeep.solve_steps[k];
      const Int *rows = fkeep.solve_row_indices.data() + step.row_offset;
      const double *L = fkeep.factor_values.data() + step.factor_offset;
      for (std::size_t c = 0; c < static_cast<std::size_t>(step.p);) {
        const DiagSolveEntry e = pivot_at(step, L, c);
        const std::size_t width = e.tag == 2 ? 2 : 1;
        if (tiny_pivot(e, below, tol))
          for (std::size_t i = c; i < c + width; ++i) want(rows[i]);
        c += width;
      }
    });
    std::vector<std::pair<std::size_t, Row *>> hits;  // wanted rows by position in the step
    for_steps([&](std::size_t k) {
      if (found && (first || others)) return;
      const SolveStep &step = fkeep.solve_steps[k];
      const Int *rows = fkeep.solve_row_indices.data() + step.row_offset;
      const double *L = fkeep.factor_values.data() + step.factor_offset;
      const std::size_t f = static_cast<std::size_t>(step.f);
      hits.clear();
      for (std::size_t i = 0; i < f; ++i) {
        const Int w = slot[static_cast<std::size_t>(rows[i])];
        if (w >= 0) hits.emplace_back(i, &wanted[static_cast<std::size_t>(w)]);
      }
      if (hits.empty()) return;
      for (std::size_t c = 0; c < static_cast<std::size_t>(step.p);) {
        const DiagSolveEntry e = pivot_at(step, L, c);
        const std::size_t width = e.tag == 2 ? 2 : 1;
        bool roundoff = false;
        if (tiny_pivot(e, below, tol)) {
          const Row &r0 = wanted[static_cast<std::size_t>(slot[static_cast<std::size_t>(rows[c])])];
          const double e0 = tol * r0.terms + 2.0 * r0.error;
          if (e.tag != 2) {
            roundoff = std::abs(e.d00) < e0;
          } else {
            const Row &r1 = wanted[static_cast<std::size_t>(slot[static_cast<std::size_t>(rows[c + 1])])];
            const double e1 = tol * r1.terms + 2.0 * r1.error;
            roundoff = std::abs(e.d00 * e.d11 - e.d10 * e.d10) <
                       e0 * std::abs(e.d11) + e1 * std::abs(e.d00) + 2.0 * std::abs(e.d10) * std::sqrt(e0 * e1);
          }
          if (!roundoff)
            others = true;
          else if (vanishing_pivot(e, below))
            found = true;
        }
        const double *l0 = L + c * f;
        const double *l1 = l0 + f;
        c += width;
        if (width == 1 && e.d00 == 0.0) continue;
        for (const auto &[i, row] : hits) {
          if (i < c) continue;
          const double t = width == 1 ? l0[i] * l0[i] * std::abs(e.d00)
                                      : std::abs(l0[i] * (e.d00 * l0[i] + e.d10 * l1[i])) +
                                            std::abs(l1[i] * (e.d10 * l0[i] + e.d11 * l1[i]));
          row->terms += t;
          if (roundoff) row->error += t;
        }
      }
    });
  };
  // A larger threshold finds at least as many: none at the bound, none at all.
  scan(bound, true);
  if (!found) return 0.0;
  const double threshold = tol * smallest_column_max(ptr, idx, val);
  scan(threshold, keep_if_solves);
  if (!found || ((others || keep_if_solves) && factor_solves(fkeep, ptr, idx, val, threads))) return 0.0;
  return threshold;
}

bool check_analysis_storage_bounds(const AnalysisKeep &keep, LongInt max_entries) noexcept {
  LongInt total_predicted = 0;
  const std::size_t ns = keep.supernodes.size();
  if (ns > 0 && keep.front_row_ptr.size() < ns + 1) return false;
  for (std::size_t s = 0; s < ns; ++s) {
    const LongInt p = static_cast<LongInt>(keep.supernodes[s].width());
    const LongInt f = static_cast<LongInt>(keep.front_size(static_cast<Int>(s)));
    LongInt front_sq = 0;
    if (!checked_storage_elements(f, f, front_sq)) {
      return false;
    }
    LongInt panel_elems = 0;
    if (!checked_storage_elements(f, p, panel_elems, max_entries)) {
      return false;
    }
    if (!checked_add_i64(total_predicted, panel_elems, total_predicted) ||
        total_predicted > max_entries) {
      return false;
    }
  }
  return true;
}

#ifdef SMF_PARALLEL
// Per-node front build + factor for the task-parallel path.
FrontResult build_and_factor_supernode_front(
    Int s,
    const AnalysisKeep &keep,
    const CscLower &Ap,
    const Control &ctrl,
    double eff_small,
    std::vector<FrontResult> &node_results,
    NumericWorkspace *ws_opt) {
  const std::size_t si = static_cast<std::size_t>(s);
  const Supernode &sn = keep.supernodes[si];
  const std::span<const Int> frows = keep.front_rows(s);
  const std::span<const Int> kids = keep.children(s);
  const int p_sym = static_cast<int>(sn.width());
  const int f_sym = static_cast<int>(frows.size());

  std::vector<Int> eligible_rows;
  eligible_rows.reserve(static_cast<std::size_t>(p_sym + 8));
  for (Int c : kids) {
    const auto &c_res = node_results[static_cast<std::size_t>(c)];
    for (Int dcol : c_res.delayed_col_ids) {
      if (std::find(eligible_rows.begin(), eligible_rows.end(), dcol) ==
          eligible_rows.end()) {
        eligible_rows.push_back(dcol);
      }
    }
  }
  for (int k = 0; k < p_sym; ++k) {
    const Int r_id = frows[static_cast<std::size_t>(k)];
    if (std::find(eligible_rows.begin(), eligible_rows.end(), r_id) ==
        eligible_rows.end()) {
      eligible_rows.push_back(r_id);
    }
  }
  const int num_eligible = static_cast<int>(eligible_rows.size());

  std::vector<Int> ext_rows;
  ext_rows.reserve(static_cast<std::size_t>(std::max(0, f_sym - p_sym) + 8));
  for (int k = p_sym; k < f_sym; ++k) {
    const Int r_id = frows[static_cast<std::size_t>(k)];
    if (std::find(eligible_rows.begin(), eligible_rows.end(), r_id) ==
        eligible_rows.end()) {
      ext_rows.push_back(r_id);
    }
  }
  for (Int c : kids) {
    const auto &c_res = node_results[static_cast<std::size_t>(c)];
    for (Int crow : c_res.contrib_row_ids) {
      if (std::find(eligible_rows.begin(), eligible_rows.end(), crow) ==
          eligible_rows.end()) {
        ext_rows.push_back(crow);
      }
    }
  }
  std::sort(ext_rows.begin(), ext_rows.end());
  ext_rows.erase(std::unique(ext_rows.begin(), ext_rows.end()), ext_rows.end());

  std::vector<Int> all_rows;
  all_rows.reserve(eligible_rows.size() + ext_rows.size());
  all_rows.insert(all_rows.end(), eligible_rows.begin(), eligible_rows.end());
  all_rows.insert(all_rows.end(), ext_rows.begin(), ext_rows.end());

  LongInt front_sq = 0;
  if (!checked_storage_elements(static_cast<LongInt>(all_rows.size()),
                                static_cast<LongInt>(all_rows.size()),
                                front_sq)) {
    FrontResult err_res;
    err_res.status = ErrorCode::AllocationError;
    return err_res;
  }

  if (ws_opt != nullptr) {
    const std::size_t prev_cap = node_results[si].l_row_ids.capacity();
    if (all_rows.size() > prev_cap ||
        static_cast<std::size_t>(front_sq) > ws_opt->front_scratch.capacity()) {
      ++ws_opt->capacity_growths_last_call;
      ++ws_opt->front_heap_allocations_last_call;
      if (static_cast<std::size_t>(front_sq) > ws_opt->front_scratch.capacity()) {
        ws_opt->front_scratch.reserve(static_cast<std::size_t>(front_sq));
      }
    }
  }

  NumericFront front(std::move(all_rows), num_eligible);

  front.scatter_original_columns(Ap, sn.col_start, sn.col_end);

  for (Int c : kids) {
    auto &c_res = node_results[static_cast<std::size_t>(c)];
    if (!c_res.contrib.empty()) {
      front.assemble_contribution(c_res.contrib_row_ids, c_res.contrib);
      if (ws_opt != nullptr) {
        ws_opt->release_contrib(std::move(c_res.contrib));
      } else {
        std::vector<double>().swap(c_res.contrib);
      }
    }
  }

  const bool is_root = (sn.parent == -1);
  if (!ctrl.indef_use_reference_kernel &&
      ctrl.indef_panel_size > 1 &&
      front.num_rows() >= 16) {
    if (ws_opt != nullptr) {
      return factor_front_blocked(front, ctrl, *ws_opt, eff_small, is_root);
    }
    NumericWorkspace local_ws;
    return factor_front_blocked(front, ctrl, local_ws, eff_small, is_root);
  }
  return factor_front_reference(front, ctrl, eff_small, is_root);
}

#endif // SMF_PARALLEL

bool finalize_factor_from_front_results(
    const AnalysisKeep &keep,
    const std::vector<FrontResult> &node_results,
    FactorKeep &fkeep,
    Info &info,
    InertiaCounts &total_inertia,
    int &total_delayed,
    double &total_flops,
    int &max_realized_front) {
  const int n = static_cast<int>(keep.n);
  const int ns = static_cast<int>(keep.supernodes.size());

  total_inertia = InertiaCounts{};
  total_delayed = 0;
  total_flops = 0.0;
  max_realized_front = 0;

  fkeep.n = keep.n;
  fkeep.factor_col_ptr.assign(static_cast<std::size_t>(ns) + 1, 0);
  fkeep.pivot_types.assign(static_cast<std::size_t>(ns), {});
  fkeep.front_pivots.assign(static_cast<std::size_t>(ns), 0);

  LongInt offset = 0;
  for (int s = 0; s < ns; ++s) {
    const std::size_t si = static_cast<std::size_t>(s);
    const FrontResult &fr = node_results[si];
    fkeep.factor_col_ptr[si] = offset;
    if (!checked_add_i64(offset, static_cast<LongInt>(fr.l_panel.size()), offset) ||
        offset > kMaxFactorStorageEntries) {
      fkeep.factor_values.clear();
      return false;
    }
    fkeep.pivot_types[si] = fr.pivot_tags;
    fkeep.front_pivots[si] = static_cast<Int>(fr.pivot_tags.size());

    total_inertia.positive += fr.inertia.positive;
    total_inertia.negative += fr.inertia.negative;
    total_inertia.zero += fr.inertia.zero;
    total_delayed += fr.delayed_count;
    total_flops += fr.flops;
    if (fr.front_size > max_realized_front) {
      max_realized_front = fr.front_size;
    }
  }
  fkeep.factor_col_ptr[static_cast<std::size_t>(ns)] = offset;
  fkeep.factor_values.assign(static_cast<std::size_t>(offset), 0.0);
  for (int s = 0; s < ns; ++s) {
    const std::size_t si = static_cast<std::size_t>(s);
    const auto &panel = node_results[si].l_panel;
    if (!panel.empty()) {
      std::copy(panel.begin(),
                panel.end(),
                fkeep.factor_values.begin() +
                    static_cast<std::ptrdiff_t>(fkeep.factor_col_ptr[si]));
    }
  }

  fkeep.num_perm.clear();
  fkeep.num_perm.reserve(static_cast<std::size_t>(n));
  std::vector<uint8_t> seen(static_cast<std::size_t>(n), 0);

  for (int s = 0; s < ns; ++s) {
    for (Int sym_r : node_results[static_cast<std::size_t>(s)].accepted_row_ids) {
      if (sym_r >= 0 && sym_r < n && !seen[static_cast<std::size_t>(sym_r)]) {
        seen[static_cast<std::size_t>(sym_r)] = 1;
        fkeep.num_perm.push_back(static_cast<int>(sym_r));
      }
    }
  }
  for (int sym_r = 0; sym_r < n; ++sym_r) {
    if (!seen[static_cast<std::size_t>(sym_r)]) {
      fkeep.num_perm.push_back(sym_r);
    }
  }

  fkeep.num_iperm.assign(static_cast<std::size_t>(n), 0);
  for (int new_piv = 0; new_piv < n; ++new_piv) {
    const int sym_idx = fkeep.num_perm[static_cast<std::size_t>(new_piv)];
    fkeep.num_iperm[static_cast<std::size_t>(sym_idx)] = new_piv;
  }

  fkeep.perm.resize(static_cast<std::size_t>(n));
  fkeep.iperm.resize(static_cast<std::size_t>(n));
  for (int new_piv = 0; new_piv < n; ++new_piv) {
    const int sym_idx = fkeep.num_perm[static_cast<std::size_t>(new_piv)];
    const int old_idx =
        (sym_idx >= 0 && sym_idx < static_cast<int>(keep.perm.size()))
            ? static_cast<int>(keep.perm[static_cast<std::size_t>(sym_idx)])
            : new_piv;
    fkeep.perm[static_cast<std::size_t>(new_piv)] = old_idx;
    if (old_idx >= 0 && old_idx < n) {
      fkeep.iperm[static_cast<std::size_t>(old_idx)] = new_piv;
    }
  }

  fkeep.diag_entries.clear();
  fkeep.diag_merge.reset();
  fkeep.inline_d = false;
  fkeep.diag_entries.reserve(static_cast<std::size_t>(n));
  for (int s = 0; s < ns; ++s) {
    for (const auto &db : node_results[static_cast<std::size_t>(s)].d_blocks) {
      DiagSolveEntry entry;
      entry.tag = db.tag;
      entry.row0 = static_cast<Int>(
          fkeep.num_iperm[static_cast<std::size_t>(db.row0)]);
      entry.row1 = (db.tag == 2)
                       ? static_cast<Int>(
                             fkeep.num_iperm[static_cast<std::size_t>(db.row1)])
                       : 0;
      entry.d00 = db.d00;
      entry.d10 = db.d10;
      entry.d11 = db.d11;
      fkeep.diag_entries.push_back(entry);
      if (entry.tag == 2) ++info.two_by_two_pivots;
    }
  }

  fkeep.solve_steps.clear();
  fkeep.inv_diag_offset.clear();  // new steps: no cached L11^-1 yet
  fkeep.dinv_offset.clear();      // nor a D^-1 (build_inverse_diag)
  fkeep.solve_small_fronts = false;
  fkeep.solve_row_indices.clear();
  fkeep.solve_subtrees.clear();
  fkeep.solve_threads = 1;
  fkeep.solve_speedup = 1.0;
  std::vector<Int> fallback_order;
  const std::vector<Int> *order_ptr = &keep.solve_postorder;
  if (order_ptr->empty()) {
    if (!keep.postorder.empty()) {
      order_ptr = &keep.postorder;
    } else {
      fallback_order.resize(static_cast<std::size_t>(ns));
      std::iota(fallback_order.begin(), fallback_order.end(), 0);
      order_ptr = &fallback_order;
    }
  }

  fkeep.solve_steps.reserve(order_ptr->size());
  LongInt total_rows = 0;
  int max_p = 0;
  int max_q = 0;
  for (Int s : *order_ptr) {
    const auto &fr = node_results[static_cast<std::size_t>(s)];
    if (!checked_add_i64(total_rows, static_cast<LongInt>(fr.l_row_ids.size()), total_rows) ||
        total_rows > kMaxFactorStorageEntries) {
      fkeep.factor_values.clear();
      return false;
    }
    max_p = std::max(max_p, fr.num_accepted);
    max_q = std::max(max_q, std::max(0, fr.front_size - fr.num_accepted));
  }
  fkeep.solve_row_indices.reserve(static_cast<std::size_t>(total_rows));

  for (Int s : *order_ptr) {
    const std::size_t si = static_cast<std::size_t>(s);
    const auto &fr = node_results[si];
    SolveStep step;
    step.row_offset = static_cast<LongInt>(fkeep.solve_row_indices.size());
    step.factor_offset = fkeep.factor_col_ptr[si];
    step.p = fr.num_accepted;
    step.f = fr.front_size;
    fkeep.solve_steps.push_back(step);
    for (Int sym_r : fr.l_row_ids) {
      fkeep.solve_row_indices.push_back(
          static_cast<Int>(fkeep.num_iperm[static_cast<std::size_t>(sym_r)]));
    }
  }

  info.actual_factor_entries = static_cast<LongInt>(fkeep.factor_values.used());
  info.actual_flops = total_flops;
  if (max_realized_front > info.max_front_size) {
    info.max_front_size = max_realized_front;
  }
  return true;
}

} // namespace

FactorStatus factor_indef(const AnalysisKeep &keep, const CscLower &updated,
                          const Control &ctrl, Info &info,
                          FactorKeep &fkeep, NumericWorkspace &ws, double work_limit,
                          const EarlyWorkStop &early) {
  FactorValues values;
  if (!resolve_factor_values(keep, updated, values)) values.data = nullptr;
  return factor_indef(keep, values, ctrl, info, fkeep, ws, work_limit, early);
}

namespace {

// One factorization. `zero_below` > 0: the zero threshold (Control::
// zero_pivot_tol's second factorization); else *next_zero_below receives the
// one a second factorization should use, 0 for none.
FactorStatus factor_indef_pass(const AnalysisKeep &keep, const FactorValues &values,
                               const Control &ctrl, Info &info,
                               FactorKeep &fkeep, NumericWorkspace &ws, double work_limit,
                               const EarlyWorkStop &early, double zero_below, double *next_zero_below) {
  const auto t0 = std::chrono::steady_clock::now();
  phase_mark("fi_entry");
  // The last lean factorization into this FactorKeep set up the same analysis:
  // its perm / iperm and per-supernode front_pivots slots stand. Cleared until
  // this factorization completes its own setup (every error return leaves 0).
  const bool setup_reuse = fkeep.setup_analysis == keep.serial && fkeep.analysis == &keep;
  fkeep.setup_analysis = 0;
  fkeep.use_banded_spd = false;
  fkeep.band_n = 0;
  fkeep.band_kd = 0;
  fkeep.band_factor.clear();
  const Int ns = static_cast<Int>(keep.supernodes.size());

  info.delayed_pivots = 0;
  info.cascade_stop = 0;
  info.static_pivots = 0;
  info.pivot_growth = 0.0;
  info.inertia_exact = true;
  info.delay_budget_retries = 0;
  info.aptp_failed_columns = 0;
  info.top_tile_fronts = 0;
  info.posdef_lapack_fronts = 0;
  info.top_part_fronts = 0;
  info.parallel_assembly_fronts = 0;
  info.blas_team_fronts = 0;
  info.top_priority_from_realized = 0;
  info.top_part_queue_pops = 0;
  info.threads_used = 1;
  info.plan_from_realized = 0;
  info.factor_store_regathers = 0;
  info.two_by_two_pivots = 0;
  info.solve_layout_reused = 0;
  info.subtree_seconds = 0.0;
  info.top_seconds = 0.0;
  info.gather_seconds = 0.0;
  info.small_front_handovers = 0;
  info.small_mapped_fronts = 0;
  info.aborted_flops_skipped = 0.0;
  info.front_work = 0.0;
  ws.front_heap_allocations_last_call = 0;
  ws.capacity_growths_last_call = 0;
  // BLAS on num_threads threads for the whole factorization: num_threads =
  // 1 is one BLAS thread, not the caller's MKL thread count (by default
  // every core); deterministic mode: one at every num_threads (serial
  // BLAS's bits). Per-front shares and the serial BLAS of subtrees and
  // tiles nest inside. num_threads <= 0: the caller's setting
  // (CallBlasGuard).
  const CallBlasGuard call_blas(ctrl);

  const LongInt max_entries = std::min(ctrl.max_factor_entries, kMaxFactorStorageEntries);
  auto &plan = ws.symbolic_plan;
  if (plan.checked_analysis != keep.serial || plan.checked_max_entries != max_entries) {
    plan.checked_analysis = 0;
    if (check_analysis_storage_bounds(keep, max_entries)) {
      plan.free_work = delay_free_front_work(keep);
      plan.checked_max_entries = max_entries;
      plan.checked_analysis = keep.serial;
    }
  }
  if (plan.checked_analysis == 0) {
    fkeep.factor_values.clear();
    fkeep.status = FactorStatus::Singular;
    info.factor_status = FactorStatus::Singular;
    info.status = ErrorCode::AllocationError;
    return FactorStatus::Singular;
  }

  const bool use_parallel_path =
#ifdef SMF_PARALLEL
      (ctrl.num_threads > 1 && ctrl.tree_parallel && !deterministic_mode(ctrl));
#else
      false;
#endif
  if (use_parallel_path) {
    ws.prepare_for_analysis(keep);
  }
  // ScalingMethod::Auto applies the analysis' matching scaling when it
  // computed one (saddle-point matrices under auto ordering), else none.
  ScalingMethod scaling = ctrl.scaling;
  const double *user_scale = ctrl.user_scale;
  if (scaling == ScalingMethod::Auto) {
    scaling = keep.matching_scale.empty() ? ScalingMethod::None
                                          : ScalingMethod::UserSupplied;
    user_scale = keep.matching_scale.data();
    info.scaling_used = static_cast<int>(keep.matching_scale.empty() ? ScalingMethod::None
                                                                     : ScalingMethod::Matching);
  } else {
    info.scaling_used = static_cast<int>(scaling);
  }
  double matrix_max_abs = 0.0;
  // max |S A S| when the scaling pass below found it (direct scatter), else
  // negative and taken from ws.perm_values.
  double scaled_max_abs = -1.0;
  const bool scaled = scaling != ScalingMethod::None && keep.n > 0;
  // Control::parallel_value_prep: the thread count the plan cached for this
  // analysis (auto_threads), else num_threads; below the entry threshold, 1.
  int prep_threads = 1;
  if (ctrl.parallel_value_prep && ctrl.num_threads > 1 &&
      keep.cleaned.row_idx.size() >= ctrl.parallel_value_prep_min_entries) {
    prep_threads = ctrl.num_threads;
    if (ctrl.auto_threads && ws.thread_plan.analysis == keep.serial &&
        ws.thread_plan.num_threads == ctrl.num_threads)
      prep_threads = ws.thread_plan.threads;
  }
  const ErrorCode map_err = map_values_to_permuted(
      keep, values, ws, scaling != ScalingMethod::None, &matrix_max_abs, scaled, prep_threads);
  phase_mark("fi_mapped");
  if (map_err != ErrorCode::Success) {
    fkeep.factor_values.clear();
    fkeep.status = FactorStatus::Singular;
    info.factor_status = FactorStatus::Singular;
    info.status = map_err;
    return FactorStatus::Singular;
  }
  // Scale on delay: Auto applying the analysis' matching scale to the
  // analysed values applies their own matching scaling, the one a stop
  // would try next, so it does not stop. A partial matching's scale
  // (AnalysisKeep::matching_scale_partial) is not that scaling: it stays
  // armed.
  if (work_limit >= 0.0 && ctrl.scaling == ScalingMethod::Auto && !keep.matching_scale.empty() &&
      !keep.matching_scale_partial && ws.clean_values == keep.cleaned.values)
    work_limit = -1.0;
  // Control::cascade_stop_ratio: the tighter of the two limits stands.
  const double cascade_limit = cascade_stop_limit(plan.free_work, ctrl);
  if (cascade_limit >= 0.0 && (work_limit < 0.0 || cascade_limit < work_limit)) work_limit = cascade_limit;

  fkeep.scale.clear();
  if (scaling != ScalingMethod::None && keep.n > 0) {
    // The Matching ordering already matched the analysed values; when they
    // are being factored unchanged, its scaling (a maximum-product
    // matching's, searched in MatchingSearchOrder::Degree) stands in for a
    // new one.
    const bool reuse_analysis_matching =
        scaling == ScalingMethod::Matching && !keep.matching_scale.empty() &&
        !keep.matching_scale_partial && ws.clean_values == keep.cleaned.values;
    ErrorCode sc_err = ErrorCode::Success;
    if (reuse_analysis_matching) {
      fkeep.scale = keep.matching_scale;
    } else if (scaling == ScalingMethod::UserSupplied) {
      // Reads the order alone (Auto's path with the analysis' matching
      // scale): no copy of the cleaned matrix. The copy (12 bytes per
      // entry) was allocated, faulted in and freed on every factorization:
      // 0.1-0.25 ms of cops_catmix_800's 0.9-1.1 ms refactorization, paid
      // in every run at num_threads > 1 and in some at 1.
      CscLower order_only;
      order_only.n = keep.n;
      sc_err = compute_scaling_for_method(order_only, scaling, fkeep.scale, ctrl.print_level,
                                          user_scale);
    } else {
      CscLower &clean_mat = ws.scaling_matrix;
      if (ws.scaling_analysis != keep.serial) {
        ws.scaling_analysis = 0;  // until both copies are made
        clean_mat.n = keep.n;
        clean_mat.col_ptr = keep.cleaned.col_ptr;
        clean_mat.row_idx = keep.cleaned.row_idx;
        ws.scaling_analysis = keep.serial;
      }
      clean_mat.values.swap(ws.clean_values);
      sc_err = compute_scaling_for_method(clean_mat, scaling, fkeep.scale,
                                          ctrl.print_level, user_scale, ctrl.matching_required);
      clean_mat.values.swap(ws.clean_values);
    }
    if (sc_err != ErrorCode::Success) {
      fkeep.factor_values.clear();
      fkeep.status = FactorStatus::Singular;
      info.factor_status = FactorStatus::Singular;
      info.status = sc_err;
      return FactorStatus::Singular;
    }

    // Apply scale S * A * S to clean_values and scatter it into
    // ws.perm_values, max |S A S| taken on the way: one pass (it was three:
    // scale, zero-fill plus scatter, and the max). The cleaned pattern has
    // no duplicates, so orig_to_perm_idx maps its entries one to one onto
    // the permuted slots: storing equals the zero-fill and add before.
    const bool direct = !keep.orig_to_perm_idx.empty() &&
                        ws.perm_values.size() == ws.clean_values.size();
    if (!direct && !keep.orig_to_perm_idx.empty()) {
      double *const pz = ws.perm_values.data();
      parallel_ranges(ws, prep_threads, ws.perm_values.size(), 0,
                      [pz](int, std::size_t b, std::size_t e) { std::fill(pz + b, pz + e, 0.0); });
    }
    double *const cv = ws.clean_values.data();
    double *const pv = ws.perm_values.data();
    const Int *const to_perm = keep.orig_to_perm_idx.empty() ? nullptr : keep.orig_to_perm_idx.data();
    const auto scale_columns = [&](Int j0, Int j1) {
      double m = 0.0;
      for (Int j = j0; j < j1; ++j) {
        const double sj = fkeep.scale[static_cast<std::size_t>(j)];
        for (Int p = keep.cleaned.col_ptr[static_cast<std::size_t>(j)];
             p < keep.cleaned.col_ptr[static_cast<std::size_t>(j) + 1]; ++p) {
          const std::size_t sp = static_cast<std::size_t>(p);
          const Int i = keep.cleaned.row_idx[sp];
          const double v = cv[sp] * (fkeep.scale[static_cast<std::size_t>(i)] * sj);
          cv[sp] = v;
          m = std::max(m, std::abs(v));
          if (direct) pv[static_cast<std::size_t>(to_perm[sp])] = v;
          else if (to_perm != nullptr) pv[static_cast<std::size_t>(to_perm[sp])] += v;
        }
      }
      return m;
    };
    double vmax = 0.0;
    // Column ranges of about equal entry counts run on the pool, each with
    // its own max (exact in any order). The cleaned pattern has no
    // duplicates, so even the += scatter into a larger permuted pattern
    // (not direct) gives every slot one writer, adding to its 0.0 as before.
    if (prep_threads > 1) {
      const std::vector<Int> bounds = balanced_columns(keep.cleaned.col_ptr, keep.n, prep_threads);
      std::vector<double> range_max(static_cast<std::size_t>(prep_threads), 0.0);
      parallel_ranges(ws, prep_threads, static_cast<std::size_t>(prep_threads), 0,
                      [&](int, std::size_t b, std::size_t e) {
                        for (std::size_t t = b; t < e; ++t)
                          range_max[t] = scale_columns(bounds[t], bounds[t + 1]);
                      });
      for (const double m : range_max) vmax = std::max(vmax, m);
    } else {
      vmax = scale_columns(0, keep.n);
    }
    if (to_perm == nullptr) ws.perm_values = ws.clean_values;
    if (direct || to_perm == nullptr) scaled_max_abs = vmax;
  }
  phase_mark("fi_scaled");

  fkeep.n = keep.n;
  if (!setup_reuse || fkeep.perm.size() != keep.perm.size() || fkeep.iperm.size() != keep.iperm.size()) {
    fkeep.perm.assign(keep.perm.begin(), keep.perm.end());
    fkeep.iperm.assign(keep.iperm.begin(), keep.iperm.end());
  }
  if (!setup_reuse || fkeep.num_perm.size() != keep.perm.size() ||
      fkeep.num_iperm.size() != keep.perm.size()) {
    fkeep.num_perm.resize(static_cast<std::size_t>(keep.n));
    std::iota(fkeep.num_perm.begin(), fkeep.num_perm.end(), 0);
    fkeep.num_iperm = fkeep.num_perm;
  }
  fkeep.analysis = &keep;
  fkeep.is_posdef = false;
  fkeep.static_pivots = 0;
  // Set by the caller that took the static path (solve.cpp).
  fkeep.static_path = false;
  fkeep.pivot_growth = 0.0;
  fkeep.status = FactorStatus::Success;
  fkeep.factor_col_ptr.assign(static_cast<std::size_t>(ns) + 1, 0);
  // factor_values keeps its size and capacity from the last factorization
  // (as the SPD path does): every front zeroes its own lower triangle when
  // it is assembled, so clearing here only made the engine zero-fill the
  // whole predicted factor again (multifrontal_factor_serial's reserve, one
  // thread) before the first front: 69 MB, about 4 ms of each pde_control_250
  // refactorization at 8 threads.
  // Every front of a factorization that completes writes its own slot; a
  // reused setup keeps the slots' storage instead of freeing and
  // reallocating one small vector per supernode.
  fkeep.pivot_types.clear();
  if (!setup_reuse || fkeep.front_pivots.size() != static_cast<std::size_t>(ns))
    fkeep.front_pivots.assign(static_cast<std::size_t>(ns), 0);

  if (ns == 0 || keep.n == 0) {
    fkeep.factor_values.clear();
    info.num_positive = 0;
    info.num_negative = 0;
    info.num_zero = 0;
    info.numerical_rank = 0;
    info.factor_status = FactorStatus::Success;
    info.status = ErrorCode::Success;
    const auto t1 = std::chrono::steady_clock::now();
    info.factor_seconds = std::chrono::duration<double>(t1 - t0).count();
    return FactorStatus::Success;
  }

  const std::vector<Int> &ap_col_ptr =
      keep.perm_col_ptr.empty() ? keep.cleaned.col_ptr : keep.perm_col_ptr;
  const std::vector<Int> &ap_row_idx =
      keep.perm_col_ptr.empty() ? keep.cleaned.row_idx : keep.perm_row_idx;

  if (scaling != ScalingMethod::None) {
    matrix_max_abs = scaled_max_abs;
    if (matrix_max_abs < 0.0) {
      matrix_max_abs = 0.0;
      for (double v : ws.perm_values) matrix_max_abs = std::max(matrix_max_abs, std::abs(v));
    }
  }
  // Diagonal regularization (Control::reg_diag_sign): +-reg_diag_tol * max|A|
  // on the scaled diagonal, max|A| taken before it. In the permuted pattern
  // the diagonal of permuted column j is original row keep.perm[j].
  if (ctrl.reg_diag_sign != nullptr && ctrl.reg_diag_tol > 0.0 && matrix_max_abs > 0.0) {
    const double rho = ctrl.reg_diag_tol * matrix_max_abs;
    for (Int j = 0; j < keep.n; ++j) {
      const std::size_t sj = static_cast<std::size_t>(j);
      const Int orig = keep.perm.empty() ? j : keep.perm[sj];
      const int8_t sign = ctrl.reg_diag_sign[static_cast<std::size_t>(orig)];
      if (sign == 0) continue;
      for (Int p = ap_col_ptr[sj]; p < ap_col_ptr[sj + 1]; ++p) {
        if (ap_row_idx[static_cast<std::size_t>(p)] == j) {
          ws.perm_values[static_cast<std::size_t>(p)] += sign > 0 ? rho : -rho;
          break;
        }
      }
    }
  }
  const double eff_small =
      zero_below > 0.0 ? zero_below
      : (matrix_max_abs > 0.0 && matrix_max_abs < ctrl.small_pivot)
          ? (ctrl.small_pivot * matrix_max_abs)
          : ctrl.small_pivot;

  if (!use_parallel_path) {
    // Threads go to BLAS inside the fronts (call_blas above: num_threads,
    // deterministic mode one).
    SerialFactorStats st;
    const double static_pivot =
        ctrl.static_pivot_tol > 0.0 ? ctrl.static_pivot_tol * matrix_max_abs : 0.0;
    const double fallback_static_pivot =
        ctrl.fallback_static_pivot_tol > 0.0 ? ctrl.fallback_static_pivot_tol * matrix_max_abs : 0.0;
    // Control::delay_budget: the fronts after the budget static-pivot at
    // kDelayBudgetStaticTol * max|A| (sqrt(eps) scale, as MA57).
    const double budget_static_pivot =
        ctrl.delay_budget >= 0 ? kDelayBudgetStaticTol * matrix_max_abs : 0.0;
    phase_mark("fi_call");
    ws.tiny_pivot_below =
        next_zero_below != nullptr
            ? ctrl.zero_pivot_tol *
                  std::min(matrix_max_abs, smallest_column_bound(keep, ap_col_ptr, ws.perm_values))
            : 0.0;
    const ErrorCode err = multifrontal_factor_serial(
        keep, ap_col_ptr.data(), ap_row_idx.data(), ws.perm_values.data(), ctrl,
        eff_small, static_pivot, fallback_static_pivot, budget_static_pivot, /*posdef=*/false,
        fkeep, ws, st, work_limit, early);
    if (err == ErrorCode::WorkLimitExceeded) {
      // Stopped at the scale-on-delay threshold or the cascade stop: the
      // factor is unusable.
      std::fill(ws.row_pos.begin(), ws.row_pos.end(), Int{-1});
      fkeep.factor_values.clear();
      info.cascade_stop = cascade_limit >= 0.0 && static_cast<double>(st.front_work) > cascade_limit ? 1 : 0;
      info.status = ErrorCode::Success;
      info.factor_status = FactorStatus::MaxPivotDelays;
      fkeep.status = FactorStatus::MaxPivotDelays;
      info.delayed_pivots = st.delayed;
      info.static_pivots = st.static_pivots;
      info.aptp_failed_columns = st.aptp_failed;
      info.actual_flops = st.flops;
      info.front_work = static_cast<double>(st.front_work);
      info.parallel_subtrees = st.parallel_subtrees;
      info.top_part_fronts = st.top_part_fronts;
      info.top_part_queue_pops = st.top_part_queue_pops; info.parallel_assembly_fronts = st.parallel_assembly_fronts; info.blas_team_fronts = st.blas_team_fronts; info.top_priority_from_realized = st.top_priority_from_realized;
      info.threads_used = st.threads_used;
      info.solve_layout_reused = st.solve_layout_reused;
      info.two_by_two_pivots = st.two_by_two_pivots;
      info.factor_store_regathers = st.factor_store_regathers;
      info.plan_from_realized = st.plan_from_realized;
      info.subtree_seconds = st.subtree_seconds;
      info.top_seconds = st.top_seconds;
      info.gather_seconds = st.gather_seconds;
      info.factor_seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      return FactorStatus::MaxPivotDelays;
    }
    if (err == ErrorCode::InertiaExceeded) {
      // Too many negative pivots: stopped early, the factor is unusable.
      std::fill(ws.row_pos.begin(), ws.row_pos.end(), Int{-1});
      fkeep.factor_values.clear();
      info.status = err;
      info.factor_status = FactorStatus::InertiaExceeded;
      fkeep.status = FactorStatus::InertiaExceeded;
      info.delayed_pivots = st.delayed;
      info.static_pivots = st.static_pivots;
      info.inertia_exact = st.static_pivots == 0;
      info.delay_budget_retries = st.budget_retries;
      info.aptp_failed_columns = st.aptp_failed;
      info.parallel_subtrees = st.parallel_subtrees;
      info.top_tile_fronts = st.top_tile_fronts;
    info.top_part_fronts = st.top_part_fronts;
    info.top_part_queue_pops = st.top_part_queue_pops; info.parallel_assembly_fronts = st.parallel_assembly_fronts; info.blas_team_fronts = st.blas_team_fronts; info.top_priority_from_realized = st.top_priority_from_realized;
    info.threads_used = st.threads_used;
    info.solve_layout_reused = st.solve_layout_reused;
    info.two_by_two_pivots = st.two_by_two_pivots;
    info.factor_store_regathers = st.factor_store_regathers;
    info.plan_from_realized = st.plan_from_realized;
    info.subtree_seconds = st.subtree_seconds;
    info.top_seconds = st.top_seconds;
    info.gather_seconds = st.gather_seconds;
      info.small_front_handovers = st.small_front_handovers;
      info.small_mapped_fronts = st.small_mapped_fronts;
      info.num_positive = st.inertia.positive;
      info.num_negative = st.inertia.negative;
      info.num_zero = st.inertia.zero;
      info.actual_flops = st.flops;
      info.front_work = static_cast<double>(st.front_work);
      info.aborted_flops_skipped = st.aborted_flops_skipped;
      info.factor_seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      return FactorStatus::InertiaExceeded;
    }
    if (err != ErrorCode::Success) {
      std::fill(ws.row_pos.begin(), ws.row_pos.end(), Int{-1});
      fkeep.factor_values.clear();
      info.status = err;
      info.factor_status = FactorStatus::Singular;
      fkeep.status = FactorStatus::Singular;
      return FactorStatus::Singular;
    }
    info.delayed_pivots = st.delayed;
    info.static_pivots = st.static_pivots;
    fkeep.static_pivots = st.static_pivots;
    info.pivot_growth = st.max_growth;
    fkeep.pivot_growth = st.max_growth;
    info.inertia_exact = st.static_pivots == 0;
    info.delay_budget_retries = st.budget_retries;
    info.aptp_failed_columns = st.aptp_failed;
    info.parallel_subtrees = st.parallel_subtrees;
    info.top_tile_fronts = st.top_tile_fronts;
    info.top_part_fronts = st.top_part_fronts;
    info.top_part_queue_pops = st.top_part_queue_pops; info.parallel_assembly_fronts = st.parallel_assembly_fronts; info.blas_team_fronts = st.blas_team_fronts; info.top_priority_from_realized = st.top_priority_from_realized;
    info.threads_used = st.threads_used;
    info.solve_layout_reused = st.solve_layout_reused;
    info.two_by_two_pivots = st.two_by_two_pivots;
    info.factor_store_regathers = st.factor_store_regathers;
    info.plan_from_realized = st.plan_from_realized;
    info.subtree_seconds = st.subtree_seconds;
    info.top_seconds = st.top_seconds;
    info.gather_seconds = st.gather_seconds;
    info.small_front_handovers = st.small_front_handovers;
    info.small_mapped_fronts = st.small_mapped_fronts;
    info.num_positive = st.inertia.positive;
    info.num_negative = st.inertia.negative;
    info.num_zero = st.inertia.zero;
    info.numerical_rank = static_cast<int>(keep.n) - st.inertia.zero;
    info.actual_factor_entries = static_cast<LongInt>(fkeep.factor_values.used());
    info.actual_flops = st.flops;
    info.front_work = static_cast<double>(st.front_work);
    info.max_front_size = std::max(info.max_front_size, st.max_front);
    info.arena_growths = static_cast<int>(ws.capacity_growths_last_call);
    info.arena_peak_bytes = static_cast<long>(
        (ws.cb_values.capacity() + ws.kernel_work.capacity()) *
        sizeof(double));

    if (next_zero_below != nullptr && ctrl.zero_pivot_tol > 0.0 && !(ctrl.static_pivot_tol > 0.0) &&
        st.static_pivots == 0 && !st.tiny_pivot_fronts.empty()) {
      // As the solve phase: small factors and the deterministic mode, one thread.
      const int solve_threads =
          !deterministic_mode(ctrl) &&
                  static_cast<int64_t>(fkeep.factor_values.used()) >= ctrl.solve_parallel_min_entries
              ? ctrl.num_threads
              : 1;
      *next_zero_below =
          roundoff_pivot_threshold(keep, fkeep, st.tiny_pivot_fronts, ws.tiny_pivot_below, ap_col_ptr, ap_row_idx,
                                   ws.perm_values, ctrl.zero_pivot_tol,
                                   !ctrl.continue_on_singular || !ctrl.exact_zero_pivots, solve_threads);
    }

    ++ws.warmup_calls;
    phase_mark("fi_end");
    const auto t1 = std::chrono::steady_clock::now();
    info.factor_seconds = std::chrono::duration<double>(t1 - t0).count();
    fkeep.status =
        (st.inertia.zero > 0) ? FactorStatus::Singular : FactorStatus::Success;
    info.factor_status = fkeep.status;
    info.status = (fkeep.status == FactorStatus::Success)
                      ? ErrorCode::Success
                      : ErrorCode::SingularMatrix;
    fkeep.setup_analysis = keep.serial;
    return fkeep.status;
  }

  CscLower Ap;
  Ap.n = keep.n;
  Ap.col_ptr = ap_col_ptr;
  Ap.row_idx = ap_row_idx;
  Ap.values = ws.perm_values;

  std::atomic<int> alloc_or_input_err{0};

#ifdef SMF_PARALLEL
  {
    BlasSerialGuard blas_guard;
    auto process_node = [&](Int s) {
      if (alloc_or_input_err.load(std::memory_order_relaxed) != 0)
        return;
      FrontResult fr = build_and_factor_supernode_front(
          s, keep, Ap, ctrl, eff_small, ws.node_results, nullptr);
      if (fr.status == ErrorCode::AllocationError ||
          fr.status == ErrorCode::IllegalValue) {
        alloc_or_input_err.store(static_cast<int>(fr.status),
                                 std::memory_order_relaxed);
      }
      ws.node_results[static_cast<std::size_t>(s)] = std::move(fr);
    };
    ExecutionPolicy policy;
    policy.threads = ctrl.num_threads;
    policy.memory_budget_bytes = ctrl.memory_budget_bytes;
    policy.min_task_flops = ctrl.factor_parallel_min_flops;
    policy.deterministic = ctrl.deterministic;
    run_costed_postorder(keep, policy, process_node);
  }
#endif

  if (alloc_or_input_err.load() != 0) {
    fkeep.factor_values.clear();
    info.status = static_cast<ErrorCode>(alloc_or_input_err.load());
    info.factor_status = FactorStatus::Singular;
    fkeep.status = FactorStatus::Singular;
    return FactorStatus::Singular;
  }

  InertiaCounts total_inertia{};
  int total_delayed = 0;
  double total_flops = 0.0;
  int max_realized_front = 0;
  if (!finalize_factor_from_front_results(keep,
                                          ws.node_results,
                                          fkeep,
                                          info,
                                          total_inertia,
                                          total_delayed,
                                          total_flops,
                                          max_realized_front)) {
    fkeep.factor_values.clear();
    info.status = ErrorCode::AllocationError;
    info.factor_status = FactorStatus::Singular;
    fkeep.status = FactorStatus::Singular;
    return FactorStatus::Singular;
  }
  finish_solve_layout(fkeep, ctrl.small_solve_kernels);

  info.delayed_pivots = total_delayed;
  // work_limit: this engine has no early stop (nor EarlyWorkStop: the
  // rescue is never armed here, scale_on_delay_armed); checked on the finished
  // factor, as max_negative_pivots below. Its fronts report accepted and
  // delayed columns, which stand in for the fully summed ones.
  double front_work = 0.0;
  for (const FrontResult &fr : ws.node_results)
    front_work += static_cast<double>(fr.num_accepted + fr.delayed_count) * fr.front_size *
                  static_cast<double>(fr.front_size);
  info.front_work = front_work;
  if (work_limit >= 0.0 && front_work > work_limit) {
    fkeep.factor_values.clear();
    info.cascade_stop = cascade_limit >= 0.0 && front_work > cascade_limit ? 1 : 0;
    info.status = ErrorCode::Success;
    info.factor_status = FactorStatus::MaxPivotDelays;
    fkeep.status = FactorStatus::MaxPivotDelays;
    info.factor_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return FactorStatus::MaxPivotDelays;
  }
  info.num_positive = total_inertia.positive;
  info.num_negative = total_inertia.negative;
  info.num_zero = total_inertia.zero;
  info.numerical_rank = static_cast<int>(keep.n) - total_inertia.zero;

  // The task-parallel engine has no early stop: the limit is checked on the
  // finished factor (nothing skipped), so the status means the same.
  if (ctrl.max_negative_pivots >= 0 && total_inertia.negative > ctrl.max_negative_pivots) {
    fkeep.factor_values.clear();
    info.status = ErrorCode::InertiaExceeded;
    info.factor_status = FactorStatus::InertiaExceeded;
    fkeep.status = FactorStatus::InertiaExceeded;
    return FactorStatus::InertiaExceeded;
  }
  info.arena_growths = static_cast<int>(ws.capacity_growths_last_call);
  info.arena_peak_bytes = static_cast<long>(
      ws.front_scratch.capacity() * sizeof(double) + ws.peak_pool_bytes);

  ++ws.warmup_calls;
  const auto t1 = std::chrono::steady_clock::now();
  info.factor_seconds = std::chrono::duration<double>(t1 - t0).count();

  fkeep.status =
      (total_inertia.zero > 0) ? FactorStatus::Singular : FactorStatus::Success;
  info.factor_status = fkeep.status;
  info.status = (fkeep.status == FactorStatus::Success)
                    ? ErrorCode::Success
                    : ErrorCode::SingularMatrix;
  return fkeep.status;
}

} // namespace

FactorStatus factor_indef(const AnalysisKeep &keep, const FactorValues &values,
                          const Control &ctrl, Info &info,
                          FactorKeep &fkeep, NumericWorkspace &ws, double work_limit,
                          const EarlyWorkStop &early) {
  double zero_below = 0.0;
  info.roundoff_refactors = 0;
  const FactorStatus st =
      factor_indef_pass(keep, values, ctrl, info, fkeep, ws, work_limit, early, 0.0, &zero_below);
  if (!(zero_below > 0.0)) return st;
  const double first_seconds = info.factor_seconds;
  Control again = ctrl;
  again.small_pivot = std::max(ctrl.small_pivot, ctrl.zero_pivot_tol);  // the 2x2 determinant test
  const FactorStatus st2 = factor_indef_pass(keep, values, again, info, fkeep, ws, work_limit, early,
                                             std::max(ctrl.small_pivot, zero_below), nullptr);
  info.factor_seconds += first_seconds;
  info.roundoff_refactors = 1;
  return st2;
}

double delay_free_kernel_flops(const AnalysisKeep &keep) {
  double total = 0.0;
  for (std::size_t s = 0; s < keep.supernodes.size(); ++s) {
    const double f = static_cast<double>(keep.front_size(static_cast<Int>(s)));
    const Int p = keep.supernodes[s].width();
    for (Int k = 0; k < p; ++k) {
      const double r = f - static_cast<double>(k) - 1.0;
      total += r + r * (r + 1.0);
    }
  }
  return total;
}

double delay_free_front_work(const AnalysisKeep &keep) {
  double total = 0.0;
  for (std::size_t s = 0; s < keep.supernodes.size(); ++s) {
    const double f = static_cast<double>(keep.front_size(static_cast<Int>(s)));
    total += static_cast<double>(keep.supernodes[s].width()) * f * f;
  }
  return total;
}

double cascade_stop_limit(double free_work, const Control &ctrl) {
  if (!(ctrl.cascade_stop_ratio >= 0.0)) return -1.0;
  return std::floor(std::max(ctrl.cascade_stop_ratio * free_work, ctrl.cascade_stop_min_work));
}

FactorStatus factor_indef(const AnalysisKeep &keep, const Control &ctrl,
                          Info &info, FactorKeep &fkeep, double work_limit,
                          const EarlyWorkStop &early) {
  NumericWorkspace ws;
  return factor_indef(keep, keep.cleaned, ctrl, info, fkeep, ws, work_limit, early);
}

} // namespace smf
