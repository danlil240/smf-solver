#include "smf/ipm_session.hpp"
#include "smf/factor_access.hpp"
#include "smf/slack_elimination.hpp"

#include "smf/determinism.hpp"
#include "smf/factor_indef.hpp"
#include "smf/ordering_core.hpp"
#include "smf/pivot_order.hpp"
#include "smf/refinement.hpp"
#include "smf/scaling.hpp"

#include "parallel/par_for.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>

namespace smf {

namespace {
/// max |v_i|; not finite when an entry is not.
double inf_norm(const double* v, std::size_t n) {
  double m = 0.0, bad = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    m = std::max(m, std::fabs(v[i]));
    bad += 0.0 * v[i];
  }
  return bad == 0.0 ? m : HUGE_VAL;
}
}  // namespace

ErrorCode IpmSession::analyse(const CscLower& pattern, std::span<const double> values,
                              const Control& ctrl, const IpmControl& ipm) {
  // A new pattern starts a new history (the factor before the analyses it
  // points at).
  fk_ = FactorKeep{};
  ++factor_generation_;  // the factor is gone: older handles are stale
  ak_.reset();
  nws_ = NumericWorkspace{};
  sws_ = SolveWorkspace{};
  info_ = Info{};
  solve_info_ = Info{};
  stats_ = IpmStats{};
  ctrl_ = ctrl;
  // IpmSession does its own re-analysis and checks fk_.analysis == ak_
  // identity; Solver::factor's RealizedDelays re-analysis would swap the
  // analysis behind its back, so the session always runs Predicted.
  // Control::skip_trial_fallback would do the same.
  ctrl_.matching_trigger = MatchingTrigger::Predicted;
  ctrl_.skip_trial_fallback = false;
  ipm_ = ipm;
  factor_ctrl_ = ctrl_;
  factor_scale_.clear();
  expected_neg_.reset();
  user_scale_once_ = false;
  solvable_ = false;
  aborted_ = false;
  pending_accept_ = false;
  last_spd_ok_ = false;
  prev_ak_.reset();
  prev_info_ = Info{};
  order_perm_.clear();
  order_pairs_.clear();
  reanalyse_armed_ = false;
  trigger_delays_ = 0;
  trigger_flops_ = 0.0;
  last_attempt_ = -1;
  probation_ = false;
  probation_delays_ = 0;
  revert_pending_ = false;
  reanalyse_stopped_ = false;
  reset_ordering();
  entry_map_.clear();
  input_nnz_ = 0;
  reg_sign_.clear();
  refine_mat_ = RefineMatrix{};
  scalar_ = ScalarLdlt{};
  scalar_analysed_ = false;
  scalar_unusable_ = false;
  scalar_off_ = false;
  scalar_active_ = false;
  scalar_unconfirmed_ = false;
  scalar_failures_ = 0;
  scalar_agreed_ = 0;
  scalar_wrong_in_row_ = 0;
  scalar_constraints_ = 0;
  scalar_diag_.clear();
  reset_refinement();

  mat_.n = pattern.n;
  mat_.col_ptr = pattern.col_ptr;
  mat_.row_idx = pattern.row_idx;
  const std::size_t nnz = mat_.row_idx.size();
  mat_.values.assign(nnz, 0.0);
  if (mat_.n <= 0 || mat_.validate_shape() != ErrorCode::Success ||
      static_cast<std::size_t>(mat_.nnz()) != nnz || (!values.empty() && values.size() != nnz)) {
    mat_ = CscLower{};
    info_.status = ErrorCode::IllegalValue;
    return info_.status;
  }
  input_nnz_ = nnz;

  if (regularized()) {
    // Feature 3b: every row needs a diagonal entry to carry +-rho. A missing
    // one goes at the head of its column (the smallest row of a lower
    // column, so sorted columns stay sorted); input entries, duplicates
    // included, keep their own slots.
    const std::size_t n = static_cast<std::size_t>(mat_.n);
    std::vector<Int> col_ptr(n + 1, 0);
    std::vector<Int> row_idx;
    row_idx.reserve(nnz + n);
    std::vector<Int> map(nnz);
    bool added = false;
    for (std::size_t j = 0; j < n; ++j) {
      const Int p0 = pattern.col_ptr[j], p1 = pattern.col_ptr[j + 1];
      bool has_diag = false;
      for (Int p = p0; p < p1 && !has_diag; ++p)
        has_diag = pattern.row_idx[static_cast<std::size_t>(p)] == static_cast<Int>(j);
      if (!has_diag) {
        row_idx.push_back(static_cast<Int>(j));
        added = true;
      }
      for (Int p = p0; p < p1; ++p) {
        map[static_cast<std::size_t>(p)] = static_cast<Int>(row_idx.size());
        row_idx.push_back(pattern.row_idx[static_cast<std::size_t>(p)]);
      }
      col_ptr[j + 1] = static_cast<Int>(row_idx.size());
    }
    if (added) {
      mat_.col_ptr = std::move(col_ptr);
      mat_.row_idx = std::move(row_idx);
      mat_.values.assign(mat_.row_idx.size(), 0.0);
      entry_map_ = std::move(map);
    }
    // The refinement matrix: sorted once here, values per factor().
    if (prepare_refine_matrix(mat_, refine_mat_) != ErrorCode::Success) {
      mat_ = CscLower{};
      info_.status = ErrorCode::IllegalValue;
      return info_.status;
    }
  }
  if (values.empty()) return ErrorCode::Success;  // analysis deferred to factor()

  load_values(values);
  return run_analysis();
}

bool IpmSession::restart(const Control& ctrl) {
  if (!ak_) return false;
  // The factor is gone, with what it carried from one factorization to the
  // next (the scale-on-delay state). A re-analysis history ends: a pending
  // revert is carried out, an adopted analysis on probation is kept.
  fk_ = FactorKeep{};
  if (revert_pending_) {
    ak_ = std::move(prev_ak_);
    info_ = prev_info_;
  }
  prev_ak_.reset();
  ak_->slack_fallbacks_in_row = 0;
  ++factor_generation_;
  info_.analyse_seconds = 0.0;
  solve_info_ = Info{};
  stats_ = IpmStats{};
  ctrl_ = ctrl;
  ctrl_.matching_trigger = MatchingTrigger::Predicted;  // see analyse()
  ctrl_.skip_trial_fallback = false;
  factor_ctrl_ = ctrl_;
  factor_scale_.clear();
  expected_neg_.reset();
  user_scale_once_ = false;
  solvable_ = false;
  aborted_ = false;
  pending_accept_ = false;
  last_spd_ok_ = false;
  prev_info_ = Info{};
  order_perm_.clear();
  order_pairs_.clear();
  reanalyse_armed_ = false;
  trigger_delays_ = 0;
  trigger_flops_ = 0.0;
  last_attempt_ = -1;
  probation_ = false;
  probation_delays_ = 0;
  revert_pending_ = false;
  reanalyse_stopped_ = false;
  reset_ordering();
  reg_sign_.clear();  // rows are classified again from the next values
  refine_values_generation_ = ~std::uint64_t{0};
  scalar_off_ = scalar_unusable_;
  scalar_active_ = false;
  scalar_unconfirmed_ = false;
  scalar_failures_ = 0;
  scalar_agreed_ = 0;
  scalar_wrong_in_row_ = 0;
  scalar_constraints_ = 0;
  scalar_diag_.clear();
  reset_refinement();
  return true;
}

void IpmSession::release_workspaces() {
  fk_ = FactorKeep{};
  solvable_ = aborted_ = pending_accept_ = last_spd_ok_ = scalar_active_ = false;
  ++factor_generation_;
  nws_ = NumericWorkspace{};
  sws_ = SolveWorkspace{};
  // Not `v = {}`, which keeps the allocation.
  for (std::vector<double>* v : {&refine_rhs_, &refine_x_, &refine_r_, &refine_kept_, &scalar_x_, &scalar_r_,
                                 &scalar_work_}) std::vector<double>().swap(*v);
}

namespace {
template <class V>
std::size_t vector_bytes(const V& v) {
  return v.capacity() * sizeof(typename V::value_type);
}
std::size_t csc_bytes(const CscLower& a) {
  return vector_bytes(a.col_ptr) + vector_bytes(a.row_idx) + vector_bytes(a.values);
}
std::size_t analysis_bytes(const AnalysisKeep& a) {
  std::size_t b = sizeof(a) + csc_bytes(a.cleaned) + vector_bytes(a.orig_col_ptr) + vector_bytes(a.orig_row_idx) +
                  vector_bytes(a.orig_to_clean_idx) + vector_bytes(a.orig_to_perm_direct) +
                  vector_bytes(a.perm_col_ptr) + vector_bytes(a.perm_row_idx) + vector_bytes(a.orig_to_perm_idx) +
                  vector_bytes(a.perm) + vector_bytes(a.iperm) + vector_bytes(a.etree.parent) +
                  vector_bytes(a.etree.postorder) + vector_bytes(a.supernodes) + vector_bytes(a.child_ptr) +
                  vector_bytes(a.child_idx) + vector_bytes(a.front_row_ptr) + vector_bytes(a.front_row_idx) +
                  vector_bytes(a.cpr_ptr) + vector_bytes(a.cpr_idx) + vector_bytes(a.postorder) +
                  vector_bytes(a.solve_postorder) + vector_bytes(a.matching_scale) +
                  vector_bytes(a.rejected_matching_scale);
  if (a.slack) {
    const SlackPlan& p = *a.slack;
    b += vector_bytes(p.red_to_full) + vector_bytes(p.pairs) + vector_bytes(p.b_slot) + vector_bytes(p.b_row) +
         vector_bytes(p.sdiag) + vector_bytes(p.blk) + vector_bytes(p.keep_src) + vector_bytes(p.keep_dst) +
         vector_bytes(p.clean_ptr) + vector_bytes(p.clean_row);
    if (p.reduced) b += analysis_bytes(*p.reduced);
    {
      const std::lock_guard<std::mutex> lock(p.full_mu);
      if (p.full && p.full.get() != &a) b += analysis_bytes(*p.full);
    }
  }
  if (a.matching_reanalysis) b += analysis_bytes(*a.matching_reanalysis);
  return b;
}
}  // namespace

std::size_t IpmSession::memory_bytes() const {
  std::size_t b = sizeof(*this) + csc_bytes(mat_) + vector_bytes(entry_map_) + vector_bytes(scalar_values_) +
                  vector_bytes(scalar_diag_) + vector_bytes(scalar_x_) + vector_bytes(scalar_r_) +
                  vector_bytes(scalar_work_) + vector_bytes(refine_rhs_) + vector_bytes(refine_x_) +
                  vector_bytes(refine_r_) + vector_bytes(refine_kept_);
  if (ak_) b += analysis_bytes(*ak_);
  if (prev_ak_) b += analysis_bytes(*prev_ak_);
  // The scalar path: three indices per entry of L, its values, and per row
  // about ten more numbers.
  if (scalar_analysed_)
    b += static_cast<std::size_t>(scalar_.factor_entries()) * (3 * sizeof(Int) + sizeof(double)) +
         static_cast<std::size_t>(mat_.n) * 10 * sizeof(double);
  // The factor: its values and pivot records (the workspaces are of the
  // same order: counted as the factor once more).
  b += 2 * (fk_.factor_values.capacity() * sizeof(double) + vector_bytes(fk_.factor_col_ptr) +
            vector_bytes(fk_.band_factor));
  return b;
}

void IpmSession::gather_values(const double* values, std::span<const int> from, std::span<double> to) {
  const auto copy = [&](int, std::size_t b, std::size_t e) {
    for (std::size_t k = b; k < e; ++k) to[k] = values[static_cast<std::size_t>(from[k])];
  };
  // Only threads that are there: the system may refuse a new one, and the
  // caller may be a C function, which no exception may leave.
  const std::shared_ptr<SolvePool> pool = factor_pool();
  if (pool && ctrl_.parallel_value_prep && from.size() >= ctrl_.parallel_value_prep_min_entries)
    parallel_ranges(*pool, from.size(), copy);
  else
    copy(0, 0, from.size());
}

void IpmSession::load_values(std::span<const double> values) {
  if (values.data() == mat_.values.data()) return;  // value_buffer()
  if (entry_map_.empty()) {
    std::copy(values.begin(), values.end(), mat_.values.begin());
    return;
  }
  // Added diagonal entries stay zero; duplicates sum in the engine.
  std::fill(mat_.values.begin(), mat_.values.end(), 0.0);
  for (std::size_t k = 0; k < values.size(); ++k)
    mat_.values[static_cast<std::size_t>(entry_map_[k])] = values[k];
}

ErrorCode IpmSession::run_analysis() {
  const auto t0 = std::chrono::steady_clock::now();
  Control actrl = ctrl_;
  if (regularized()) {
    // Feature 3b: a fixed fill-reducing order, no matching ordering (the
    // regularized matrix needs no 2x2 pivots).
    actrl.ordering = OrderingMethod::AMD;
    actrl.user_perm = nullptr;
    actrl.user_pair_first = nullptr;
    actrl.user_num_pairs = 0;
  }
  ak_ = solver_.analyse(mat_, actrl, info_);
  info_.analyse_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (!ak_ || info_.status != ErrorCode::Success) {
    ak_.reset();
    if (info_.status == ErrorCode::Success) info_.status = ErrorCode::NotInitialised;
    return info_.status;
  }
  return ErrorCode::Success;
}

bool IpmSession::factor_accessible() const {
  return solvable_ && !aborted_ && !scalar_active_ && factor_access_supported(fk_);
}

bool IpmSession::set_factor_pivots(std::span<const double> d) {
  if (!factor_accessible() || !set_pivots(fk_, d)) return false;
  pivots_replaced_ = true;
  return true;
}

IpmFactorStatus IpmSession::factor(std::span<const double> values,
                                   std::optional<int> expected_negatives) {
  pivots_replaced_ = false;
  solvable_ = false;
  aborted_ = false;
  pending_accept_ = false;
  last_spd_ok_ = false;
  scalar_active_ = false;
  // Every factor() replaces (or invalidates) the session's factor.
  ++factor_generation_;
  if (mat_.n <= 0) {
    info_.status = ErrorCode::NotInitialised;
    return IpmFactorStatus::Error;
  }
  if (values.size() != input_nnz_) {
    info_.status = ErrorCode::IllegalValue;
    return IpmFactorStatus::Error;
  }
  const PoolHold hold = hold_threads();
  watch_factor();
  const bool refused = !factor_solved_;
  factor_solved_ = false;
  load_values(values);

  // This factor's own Control, kept for completing an abort in solve(): the
  // caller may replace ctrl_ (solve options) and drop its scale buffer.
  factor_ctrl_ = ctrl_;
  if (ctrl_.user_scale != nullptr) {
    factor_scale_.assign(ctrl_.user_scale, ctrl_.user_scale + mat_.n);
    factor_ctrl_.user_scale = factor_scale_.data();
  } else {
    factor_scale_.clear();
  }
  factor_scale_amplifies_ = user_scale_once_ && user_scale_amplifies_;
  if (user_scale_once_) {
    ctrl_.user_scale = nullptr;
    user_scale_once_ = false;
  }
  // Feature 3: the static mode. Fallback static-pivots only a root front or
  // one over its delay budget. A pivot raised from an exact zero counts as a
  // zero eigenvalue, one raised from a nonzero value by its kept sign; with
  // IpmControl::static_as_zero every raised pivot counts as a zero (the
  // caller then sees a singular matrix).
  if (ipm_.static_mode == StaticMode::Fallback) {
    factor_ctrl_.fallback_static_pivot_tol = 1e-8;
    factor_ctrl_.static_pivots_as_zero = ipm_.static_as_zero;
  }
  // Both static modes need the serial engine: the task-parallel one
  // (Control::tree_parallel) ignores the fallback, static and in-order
  // settings.
  if (ipm_.static_mode != StaticMode::Off) factor_ctrl_.tree_parallel = false;
  // Feature 3b: the quasidefinite mode. Rows are classified once per
  // analysis, at its first factorization: a zero (or added) diagonal is a
  // constraint row, anything else, negative included, a primal row. The
  // engine adds +-rho (reg_rho x max|A| after scaling) to the diagonal and
  // takes 1x1 pivots in order, raising |d| < rho to rho. Raised pivots count
  // by the hybrid accounting (a zero if raised from an exact zero, else by
  // sign), or all as zeros with IpmControl::static_as_zero.
  if (regularized()) {
    set_refine_values(mat_.values, refine_mat_);
    if (reg_sign_.empty()) {
      const std::size_t n = static_cast<std::size_t>(mat_.n);
      reg_sign_.assign(n, 1);
      for (std::size_t j = 0; j < n; ++j) {
        double d = 0.0;
        for (Int p = mat_.col_ptr[j]; p < mat_.col_ptr[j + 1]; ++p)
          if (mat_.row_idx[static_cast<std::size_t>(p)] == static_cast<Int>(j))
            d += mat_.values[static_cast<std::size_t>(p)];
        if (d == 0.0) reg_sign_[j] = -1;
      }
    }
    factor_ctrl_.pivot_u = 0.0;
    factor_ctrl_.static_pivot_tol = ipm_.reg_rho;
    factor_ctrl_.static_pivot_in_order = true;
    factor_ctrl_.static_zero_stays_zero = true;
    factor_ctrl_.static_pivots_as_zero = ipm_.static_as_zero;
    factor_ctrl_.reg_diag_sign = reg_sign_.data();
    factor_ctrl_.reg_diag_tol = ipm_.reg_rho;
  }

  if (!ak_ && run_analysis() != ErrorCode::Success) return IpmFactorStatus::Error;
  prepare_analysis();
  if (refine_first_u_ < 0.0) refine_first_u_ = factor_ctrl_.pivot_u;
  if (refine_raised_) {
    raise_pivoting(factor_ctrl_);
  } else if (may_equilibrate() && factor_ctrl_.pivot_u > refine_first_u_) {
    equilibrate(factor_ctrl_);
    ++stats_.refine_equilibrated;
  } else if (cascade_equilibrate_ && may_equilibrate()) {
    equilibrate(factor_ctrl_);
  }
  if (ipm_.search_on_demand && caller_refines_ && !refused && !refine_raised_ &&
      ak_->serial != reordered_serial_ && !(factor_ctrl_.pivot_u > refine_first_u_))
    factor_ctrl_.pivot_search_growth = 0.0;
  if (factor_ctrl_.pivot_search_growth > 0.0) ++stats_.searched;

  // Early abort: armed with an expectation (explicit, else learned) on an
  // indefinite matrix. Negative pivots only accumulate, so exceeding the
  // expectation proves the inertia wrong.
  int limit = -1;
  const std::optional<int> expected = expected_negatives ? expected_negatives : expected_neg_;
  if (ipm_.abort_on_wrong_inertia && expected && *expected >= 0 &&
      factor_ctrl_.matrix_type != MatrixType::RealSymmetricPositiveDefinite)
    limit = *expected;

  ++stats_.factorizations;
  if (try_scalar()) return IpmFactorStatus::Ok;
  IpmFactorStatus result = run_factor(limit);
  if (info_.cascade_stop != 0 && !cascade_retried_ && may_equilibrate() &&
      factor_ctrl_.scaling != ScalingMethod::Equilibration) {
    cascade_retried_ = true;
    ++stats_.cascade_retried;
    equilibrate(factor_ctrl_);
    result = run_factor(limit);
    cascade_equilibrate_ = info_.cascade_stop == 0 && result != IpmFactorStatus::Error;
    if (cascade_equilibrate_) ++stats_.cascade_rescued;
  }
  // The scalar factor's count differed from the constraint rows': its own
  // fault when the exact factorization has that count.
  if (scalar_unconfirmed_ && result == IpmFactorStatus::Ok) {
    if (info_.num_negative == scalar_constraints_) {
      scalar_agreed_ = 0;
      scalar_failure();
    } else {
      ++scalar_agreed_;
    }
  }
  scalar_unconfirmed_ = false;
  consider_ordering();
  if (solvable_) last_flops_ = info_.actual_flops;
  if (result == IpmFactorStatus::WrongInertia) {
    ++stats_.aborted;
    stats_.flops_avoided += info_.aborted_flops_skipped;
  }
  return result;
}

void IpmSession::scalar_failure() {
  if (++scalar_failures_ >= ipm_.scalar_max_failures) scalar_off_ = true;
}

bool IpmSession::try_scalar() {
  scalar_unconfirmed_ = false;
  if (!(ipm_.scalar_shift > 0.0) || scalar_off_ || ipm_.static_mode != StaticMode::Off || ipm_.reanalyse ||
      !ak_ || ak_->slack || factor_ctrl_.matrix_type == MatrixType::RealSymmetricPositiveDefinite ||
      (factor_ctrl_.reg_diag_sign != nullptr && factor_ctrl_.reg_diag_tol > 0.0) ||
      (factor_ctrl_.scaling != ScalingMethod::None && factor_ctrl_.scaling != ScalingMethod::UserSupplied))
    return false;
  const auto t0 = std::chrono::steady_clock::now();
  const CscLower& A = ak_->cleaned;
  const std::size_t n = static_cast<std::size_t>(mat_.n);
  // The values in the cleaned pattern's order (duplicates summed).
  if (ak_->orig_to_clean_idx.empty()) {
    scalar_values_.assign(mat_.values.begin(), mat_.values.end());
    for (double& v : scalar_values_) v = 0.0 + v;  // -0.0 becomes 0.0, as in the sums below
  } else {
    scalar_values_.assign(A.row_idx.size(), 0.0);
    for (std::size_t k = 0; k < mat_.values.size(); ++k)
      if (const Int c = ak_->orig_to_clean_idx[k]; c >= 0)
        scalar_values_[static_cast<std::size_t>(c)] += mat_.values[k];
  }
  if (!scalar_analysed_) {
    // A matching order pairs a constraint with a variable, which the
    // shifted factor does not need: AMD there, else the analysis' order.
    const ErrorCode ec = info_.ordering_used == static_cast<int>(OrderingMethod::Matching)
                             ? scalar_.analyse(A)
                             : scalar_.analyse(A, ak_->perm);
    if (ec != ErrorCode::Success || scalar_.factor_work() > ipm_.scalar_max_work) {
      scalar_ = ScalarLdlt{};
      scalar_unusable_ = true;
      scalar_off_ = true;
      return false;
    }
    scalar_analysed_ = true;
  }
  if (scalar_diag_.empty()) {
    // The rows are classified from the first values of a history.
    std::vector<double> diag(n, 0.0);
    for (std::size_t j = 0; j < n; ++j)
      for (Int p = A.col_ptr[j]; p < A.col_ptr[j + 1]; ++p)
        if (A.row_idx[static_cast<std::size_t>(p)] == static_cast<Int>(j))
          diag[j] = scalar_values_[static_cast<std::size_t>(p)];
    scalar_diag_.resize(n);
    scalar_constraints_ = 0;
    for (std::size_t j = 0; j < n; ++j) {
      const bool constraint = !(diag[j] > 0.0);
      scalar_constraints_ += constraint ? 1 : 0;
      scalar_diag_[j] = constraint ? -ipm_.scalar_shift : ipm_.scalar_shift;
    }
  }
  if (scalar_.factor(scalar_values_, scalar_diag_) != ErrorCode::Success) {
    ++stats_.scalar_breakdowns;
    scalar_failure();
    return false;
  }
  if (scalar_.num_negative() != scalar_constraints_) {
    ++stats_.scalar_wrong_inertia;
    ++scalar_wrong_in_row_;
    if (scalar_agreed_ < ipm_.scalar_confirm || scalar_wrong_in_row_ % ipm_.scalar_confirm_every == 0) {
      ++stats_.scalar_checked;
      scalar_unconfirmed_ = true;
      return false;
    }
  } else {
    scalar_wrong_in_row_ = 0;
  }
  ++stats_.scalar_kept;
  scalar_active_ = true;
  solvable_ = true;
  pending_accept_ = true;
  info_.status = ErrorCode::Success;
  info_.factor_status = FactorStatus::Success;
  info_.scalar_path = 1;
  info_.num_negative = static_cast<int>(scalar_.num_negative());
  info_.num_positive = static_cast<int>(mat_.n) - info_.num_negative;
  info_.num_zero = 0;
  info_.numerical_rank = static_cast<int>(mat_.n);
  info_.inertia_exact = true;
  info_.delayed_pivots = 0;
  info_.static_pivots = 0;
  info_.two_by_two_pivots = 0;
  info_.actual_factor_entries = scalar_.factor_entries() + mat_.n;
  info_.actual_flops = 2.0 * scalar_.factor_work();
  info_.front_work = 0.0;
  info_.aborted_flops_skipped = 0.0;
  info_.threads_used = 1;
  info_.factor_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

bool IpmSession::scalar_solve(double* b, int nrhs) {
  const CscLower& A = ak_->cleaned;
  const std::size_t n = static_cast<std::size_t>(mat_.n);
  const Int* const cp = A.col_ptr.data();
  const Int* const ri = A.row_idx.data();
  const double* const v = scalar_values_.data();
  scalar_x_.assign(b, b + n * static_cast<std::size_t>(nrhs));
  scalar_r_.resize(n);
  double* const r = scalar_r_.data();
  for (int k = 0; k < nrhs; ++k) {
    const double* const rhs = b + n * static_cast<std::size_t>(k);
    double* const x = scalar_x_.data() + n * static_cast<std::size_t>(k);
    double bn = 0.0;
    for (std::size_t i = 0; i < n; ++i) bn = std::max(bn, std::fabs(rhs[i]));
    // IPOPT's residual ratio; leaves b - A x in r. Not finite: a huge value.
    const auto ratio = [&] {
      std::copy(rhs, rhs + n, r);
      for (std::size_t c = 0; c < n; ++c) {
        const double xc = x[c];
        double s = 0.0;
        const Int pe = cp[c + 1];
        for (Int p = cp[c]; p < pe; ++p) {
          const std::size_t i = static_cast<std::size_t>(ri[p]);
          if (i != c) r[i] -= v[p] * xc;
          s += v[p] * x[i];
        }
        r[c] -= s;
      }
      double rn = 0.0, xn = 0.0, bad = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        rn = std::max(rn, std::fabs(r[i]));
        xn = std::max(xn, std::fabs(x[i]));
        bad += 0.0 * (r[i] + x[i]);  // NaN when either is not finite
      }
      if (bad != 0.0) return HUGE_VAL;
      const double den = std::min(xn, 1e6 * bn) + bn;
      return den > 0.0 ? rn / den : 0.0;
    };
    scalar_.solve(x, scalar_work_);
    double now = ratio();
    for (int it = 0; now > ipm_.scalar_refine_tol; ++it) {
      if (it == ipm_.scalar_refine_max || now == HUGE_VAL) return false;
      const double before = now;
      scalar_.solve(r, scalar_work_);
      for (std::size_t i = 0; i < n; ++i) x[i] += r[i];
      ++stats_.scalar_refine_steps;
      now = ratio();
      if (now > ipm_.scalar_refine_tol && !(now < 0.5 * before)) return false;
    }
  }
  std::copy(scalar_x_.begin(), scalar_x_.end(), b);
  return true;
}

IpmFactorStatus IpmSession::run_factor(int max_negative_pivots) {
  factor_ctrl_.max_negative_pivots = max_negative_pivots;
  // Every analysis of this session is one of mat_'s pattern: its values go
  // in without comparing the patterns.
  const FactorStatus fs =
      solver_.factor(*ak_, std::span<const double>(mat_.values), factor_ctrl_, info_, fk_, nws_);
  factor_ctrl_.max_negative_pivots = -1;
  info_.factor_status = fs;
  sws_.factor_pool = nws_.pool;
  if (nws_.pool) nws_.pool->stay_awake();

  IpmFactorStatus result = IpmFactorStatus::Error;
  switch (fs) {
  case FactorStatus::Success:
    result = IpmFactorStatus::Ok;
    break;
  case FactorStatus::MaxPivotDelays:
    // Stopped at Control::cascade_stop_ratio (the scale-on-delay rescue
    // settles its own stops inside factor()): there is no factor. Reported
    // as singular, and never solvable (no factor values, `ran` below).
    result = IpmFactorStatus::Singular;
    break;
  case FactorStatus::Singular:
    // Input, scaling or allocation failures also come back as Singular.
    if (info_.status == ErrorCode::SingularMatrix) result = IpmFactorStatus::Singular;
    break;
  case FactorStatus::InertiaExceeded:
    result = IpmFactorStatus::WrongInertia;
    break;
  case FactorStatus::NotPositiveDefinite:
    break;
  }
  // Only a factor the engine actually ran can be solved with or judged. A
  // failure before it starts (e.g. the matching scaling finds no matching:
  // Singular with SingularMatrix) clears fk_'s factor values and may leave
  // fk_ pointing at the previous analysis. The caller still sees Singular
  // (the MA97 plugin's flag 7), but solve() refuses this factor.
  // A factorization through the slack plan (Control::slack_elimination)
  // points at the reduced matrix's analysis, which the plan (kept alive by
  // fk_.slack) owns.
  const bool ran = (fk_.analysis == ak_.get() ||
                    slack_owns(*ak_, fk_.analysis)) &&
                   (!fk_.factor_values.empty() || fk_.use_banded_spd || fk_.scalar_active);
  solvable_ = result == IpmFactorStatus::Ok || (result == IpmFactorStatus::Singular && ran);
  aborted_ = result == IpmFactorStatus::WrongInertia;
  pending_accept_ = solvable_;
  last_spd_ok_ = factor_ctrl_.matrix_type == MatrixType::RealSymmetricPositiveDefinite &&
                 fs == FactorStatus::Success;

  // Probation: judged on the adopted analysis' first complete factorization
  // (an aborted one is judged when solve() completes it).
  if (solvable_ && ran) stats_.static_pivots += info_.static_pivots;
  if (probation_ && solvable_ && ran) {
    probation_ = false;
    const bool core = probation_flops_ > 0.0;
    if (core ? info_.actual_flops > kCoreMaxActualFlops * probation_flops_
             : info_.delayed_pivots > probation_delays_) {
      // Worse than the old analysis. fk_ points at the adopted analysis and
      // may still be solved with, so the switch back waits for factor().
      ++(core ? stats_.cores_reverted : ordering_probation_ ? stats_.orderings_reverted : stats_.reanalyses_reverted);
      revert_pending_ = true;
      reanalyse_stopped_ = true;
    } else {
      drop_previous_analysis();
    }
  }
  return result;
}

void IpmSession::drop_previous_analysis() {
  // Never free an analysis the factor still points at.
  assert(fk_.analysis == nullptr || fk_.analysis != prev_ak_.get());
  if (fk_.analysis != nullptr && fk_.analysis == prev_ak_.get()) return;
  prev_ak_.reset();
  prev_info_ = Info{};
}

void IpmSession::consider_reanalysis() {
  if (!ipm_.reanalyse || reanalyse_stopped_ || probation_ || revert_pending_ || !ak_) return;
  if (factor_ctrl_.matrix_type == MatrixType::RealSymmetricPositiveDefinite) return;
  if (!(static_cast<double>(info_.delayed_pivots) > ipm_.reanalyse_delay_frac * static_cast<double>(mat_.n)))
    return;
  // The attempt would run in the next factorization.
  if (last_attempt_ >= 0 && stats_.factorizations + 1 - last_attempt_ < ipm_.reanalyse_min_gap) return;
  // A factor through the slack plan is the reduced matrix's: its order is
  // not the full matrix's.
  if (fk_.slack || fk_.analysis == nullptr) return;
  // fk_ is overwritten by the next factor(): read its order now (of the
  // analysis it ran on: ak_, or ak_'s slack plan's full analysis).
  RealizedOrder ro = realized_pivot_order(*fk_.analysis, fk_);
  order_perm_ = std::move(ro.perm);
  order_pairs_ = std::move(ro.pairs);
  trigger_delays_ = info_.delayed_pivots;
  trigger_flops_ = info_.actual_flops;
  reanalyse_armed_ = true;
}

void IpmSession::prepare_analysis() {
  if (revert_pending_) {
    // fk_ is about to be overwritten; until then it must not point at the
    // analysis being freed.
    revert_pending_ = false;
    fk_.analysis = nullptr;
    ak_ = std::move(prev_ak_);
    info_ = prev_info_;
    prev_info_ = Info{};
    return;
  }
  if (prepare_ordering()) {
    reanalyse_armed_ = false;  // that order was the replaced analysis'
    order_perm_.clear();
    order_pairs_.clear();
    return;
  }
  if (!reanalyse_armed_) {
    prepare_core();
    return;
  }
  reanalyse_armed_ = false;
  last_attempt_ = stats_.factorizations + 1;
  ++stats_.reanalyses_tried;
  std::vector<Int> perm = std::move(order_perm_);
  std::vector<Int> pairs = std::move(order_pairs_);
  order_perm_.clear();
  order_pairs_.clear();
  if (perm.size() != static_cast<std::size_t>(mat_.n)) return;  // cannot re-analyse: rejected

  Control actrl = factor_ctrl_;
  // Same pattern as the analysis it replaces: when that one found the input
  // clean, the duplicate/out-of-range scan is skipped.
  actrl.check_input = !(ak_ && ak_->input_clean);
  actrl.ordering = OrderingMethod::UserSupplied;
  actrl.user_perm = perm.data();
  actrl.user_pair_first = pairs.empty() ? nullptr : pairs.data();
  actrl.user_num_pairs = static_cast<Int>(pairs.size() / 2);
  Info ainfo;
  const auto t0 = std::chrono::steady_clock::now();
  std::unique_ptr<AnalysisKeep> nak = solver_.analyse(mat_, actrl, ainfo);
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  stats_.reanalyse_seconds += secs;
  if (!nak || ainfo.status != ErrorCode::Success) return;
  if (delay_free_kernel_flops(*nak) > ipm_.reanalyse_flops_ratio * trigger_flops_) return;
  // A user-supplied order computes no matching scaling. Keep the current
  // analysis' (ScalingMethod::Auto applies it; Matching reuses it only for
  // the values it was computed from), so the scaling does not change.
  const AnalysisKeep &cur = slack_full_analysis(*ak_);
  if (nak->matching_scale.empty() && !cur.matching_scale.empty() &&
      nak->cleaned.values.size() == cur.cleaned.values.size()) {
    nak->matching_scale = cur.matching_scale;
    nak->matching_scale_partial = cur.matching_scale_partial;
    nak->cleaned.values = cur.cleaned.values;
  }

  ainfo.analyse_seconds = secs;
  ++stats_.reanalyses_adopted;
  ordering_probation_ = false;
  adopt_analysis(std::move(nak), ainfo, trigger_delays_);
}

void IpmSession::adopt_analysis(std::unique_ptr<AnalysisKeep> nak, const Info& ainfo, int delays) {
  // The old analysis stays alive for the probation (and fk_, the accepted
  // factor, still points at it until run_factor replaces it).
  assert(!prev_ak_);  // no probation is open here
  prev_ak_ = std::move(ak_);
  prev_info_ = info_;
  ak_ = std::move(nak);
  info_ = ainfo;
  probation_ = true;
  probation_delays_ = delays;
  probation_flops_ = 0.0;
}

void IpmSession::reset_ordering() {
  ordering_armed_ = false;
  ordering_probation_ = false;
  ordering_delays_ = 0;
  ordering_flops_ = 0.0;
  work_flops_ = 0.0;
  work_factors_ = 0;
  core_from_ = 0.0;
  last_flops_ = 0.0;
  probation_flops_ = 0.0;
}

void IpmSession::consider_ordering() {
  if (!ipm_.rescue_ordering || reanalyse_stopped_ || !ak_ || !ak_->matching_rejected || ak_->slack) return;
  if (ipm_.static_mode != StaticMode::Off ||
      factor_ctrl_.matrix_type == MatrixType::RealSymmetricPositiveDefinite)
    return;
  // A finished factor, or one stopped at Control::cascade_stop_ratio (its
  // work so far).
  if (!solvable_ && info_.cascade_stop == 0) return;
  work_flops_ += info_.actual_flops;
  ++work_factors_;
  if (probation_ || prev_ak_ || stats_.orderings_tried >= kOrderingTries) return;
  if (free_serial_ != ak_->serial) {
    free_serial_ = ak_->serial;
    free_work_ = delay_free_front_work(*ak_);
    free_flops_ = delay_free_kernel_flops(*ak_);
  }
  if (!(info_.front_work >= ipm_.rescue_ordering_work * free_work_)) return;
  const double mean = work_flops_ / work_factors_;
  if (mean < ipm_.rescue_ordering_mean * free_flops_) return;
  if (ordering_flops_ > ipm_.rescue_ordering_flops * mean) return;
  ordering_armed_ = true;
  ordering_delays_ = info_.delayed_pivots;
}

bool IpmSession::prepare_ordering() {
  if (!ordering_armed_) return false;
  ordering_armed_ = false;
  ++stats_.orderings_tried;
  Control actrl = factor_ctrl_;
  actrl.check_input = !ak_->input_clean;
  actrl.ordering = OrderingMethod::Matching;
  actrl.user_scale = nullptr;
  Info ainfo;
  const auto t0 = std::chrono::steady_clock::now();
  std::unique_ptr<AnalysisKeep> nak = solver_.analyse(mat_, actrl, ainfo);
  ainfo.analyse_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  stats_.reanalyse_seconds += ainfo.analyse_seconds;
  if (!nak || ainfo.status != ErrorCode::Success ||
      ainfo.ordering_used != static_cast<int>(OrderingMethod::Matching)) {
    stats_.orderings_tried = kOrderingTries;  // no matching ordering for this pattern
    return false;
  }
  ordering_flops_ = delay_free_kernel_flops(*nak);
  if (ordering_flops_ > ipm_.rescue_ordering_flops * work_flops_ / work_factors_) return false;
  ++stats_.orderings_adopted;
  ordering_probation_ = true;
  reordered_serial_ = nak->serial;
  adopt_analysis(std::move(nak), ainfo, ordering_delays_);
  return true;
}

bool IpmSession::core_may_pay() const {
  double largest = 0.0;
  for (std::size_t s = 0; s < ak_->supernodes.size(); ++s)
    largest = std::max(largest, static_cast<double>(ak_->front_size(static_cast<Int>(s))));
  const double flops = delay_free_kernel_flops(*ak_);
  return flops >= kCoreMinFlopsPerRow * mat_.n && largest * largest * largest / 3.0 <= kCoreMaxDenseShare * flops;
}

void IpmSession::prepare_core() {
  if (!ipm_.dissect_core || core_from_ < 0.0 || reanalyse_stopped_ || probation_ || prev_ak_) return;
  const double done = stats_.factorizations;
  if (done < core_from_ || done < ipm_.dissect_core_after * std::max(1, ctrl_.expected_refactors) ||
      !(last_flops_ > 0.0))
    return;
  core_from_ = -1.0;
  if (ctrl_.ordering != OrderingMethod::AutoParallel || mat_.n <= kCoreMinN || ak_->slack ||
      info_.ordering_used != static_cast<int>(OrderingMethod::AMD) || ipm_.static_mode != StaticMode::Off ||
      factor_ctrl_.matrix_type == MatrixType::RealSymmetricPositiveDefinite || !core_may_pay())
    return;
  const auto t0 = std::chrono::steady_clock::now();
  const auto spent = [&t0] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  CoreOrdering core;
  const int threads = std::max(1, factor_ctrl_.num_threads);
  const double slower = deterministic_mode(factor_ctrl_) ? 1.0 : 1.0 + std::log2(threads) / 3.0;
  const double share = ipm_.dissect_core_share / slower;
  if (!order_core(ak_->cleaned, ak_->perm, share * done, threads, core)) {
    const double enough = std::ceil(core.cost / share);
    if (enough > done) core_from_ = enough;
    stats_.reanalyse_seconds += spent();
    return;
  }
  ++stats_.cores_tried;
  if (core.flops > ipm_.dissect_core_flops * core.flops_before) {
    stats_.reanalyse_seconds += spent();
    return;
  }
  Control actrl = factor_ctrl_;
  actrl.check_input = !ak_->input_clean;
  actrl.ordering = OrderingMethod::UserSupplied;
  actrl.user_perm = core.perm.data();
  actrl.user_pair_first = nullptr;
  actrl.user_num_pairs = 0;
  Info ainfo;
  std::unique_ptr<AnalysisKeep> nak = solver_.analyse(mat_, actrl, ainfo);
  ainfo.analyse_seconds = spent();
  stats_.reanalyse_seconds += ainfo.analyse_seconds;
  if (!nak || ainfo.status != ErrorCode::Success) return;
  // What the analysis found out about the values holds for any ordering.
  if (nak->cleaned.values.size() == ak_->cleaned.values.size()) {
    nak->cleaned.values = ak_->cleaned.values;
    nak->matching_scale = ak_->matching_scale;
    nak->matching_scale_partial = ak_->matching_scale_partial;
    nak->matching_rejected = ak_->matching_rejected;
    nak->rejected_matching_scale = ak_->rejected_matching_scale;
    nak->matching_trial_skipped = ak_->matching_trial_skipped;
  }
  ainfo.ordering_used = static_cast<int>(OrderingMethod::METIS);
  ainfo.matching_trial_skipped = info_.matching_trial_skipped;
  ++stats_.cores_adopted;
  ordering_probation_ = false;
  adopt_analysis(std::move(nak), ainfo, 0);
  probation_flops_ = last_flops_;
}

void IpmSession::reset_refinement() {
  refine_active_ = ipm_.refine == IpmRefine::Auto || ipm_.refine == IpmRefine::On;
  stats_.refine_active = refine_active_;
  refine_watching_ =
      ipm_.refine == IpmRefine::Auto || ipm_.refine == IpmRefine::Matching || ipm_.search_on_demand;
  caller_refines_ = false;
  factor_solved_ = false;
  refine_raised_ = false;
  refine_raise_tried_ = false;
  refine_first_u_ = -1.0;
  cascade_retried_ = false;
  cascade_equilibrate_ = false;
  watch_solved_ = false;
  watch_followed_ = false;
  watch_run_ = 0;
  watch_b_ = 0.0;
  watch_x_ = 0.0;
}

void IpmSession::watch_factor() {
  if (refine_watching_ && watch_solved_) {
    if (watch_followed_)
      watch_run_ = std::max(watch_run_, 0) + 1;
    else
      watch_run_ = std::min(watch_run_, 0) - 1;
    if (watch_run_ >= kRefineFollowed) {
      refine_watching_ = false;
      caller_refines_ = true;
      if (ipm_.refine == IpmRefine::Auto) {
        refine_active_ = false;
        refine_raised_ = false;
        stats_.refine_active = false;
      }
    } else if (watch_run_ <= -kRefineUnfollowed) {
      refine_watching_ = false;
    }
  }
  watch_solved_ = false;
  watch_followed_ = false;
}

bool IpmSession::follows_up(double bn) const {
  // The residual ratio a refined solve would have with this residual, and a
  // drop in the right-hand side itself (the first alone also holds for an
  // independent right-hand side when the last solution was huge).
  return watch_solved_ && bn < 1e-6 * (std::min(watch_x_, 1e6 * watch_b_) + watch_b_) && bn < 0.05 * watch_b_;
}

void IpmSession::raise_pivoting(Control& ctrl) const {
  if (ctrl.matrix_type == MatrixType::RealSymmetricPositiveDefinite) return;
  ctrl.pivot_u = std::max(ctrl.pivot_u, ipm_.refine_pivot_u);
  ctrl.pivot_search_growth = ctrl_.pivot_search_growth;
  equilibrate(ctrl);
}

void IpmSession::equilibrate(Control& ctrl) {
  ctrl.scaling = ScalingMethod::Equilibration;
  ctrl.user_scale = nullptr;
}

bool IpmSession::may_equilibrate() const {
  return ipm_.rescue_scaling && ipm_.static_mode == StaticMode::Off &&
         factor_ctrl_.matrix_type != MatrixType::RealSymmetricPositiveDefinite;
}

double IpmSession::refine_column(const double* rhs, double* x) {
  const std::size_t n = static_cast<std::size_t>(mat_.n);
  const Int* const cp = mat_.col_ptr.data();
  const Int* const ri = mat_.row_idx.data();
  const double* const v = mat_.values.data();
  refine_r_.resize(n);
  double* const r = refine_r_.data();
  const double bn = inf_norm(rhs, n);
  // IPOPT's residual ratio; leaves b - A x in r. Not finite: a huge value.
  const auto ratio = [&] {
    std::copy(rhs, rhs + n, r);
    for (std::size_t c = 0; c < n; ++c) {
      const double xc = x[c];
      double s = 0.0;
      const Int pe = cp[c + 1];
      for (Int p = cp[c]; p < pe; ++p) {
        const std::size_t i = static_cast<std::size_t>(ri[p]);
        if (i != c) r[i] -= v[p] * xc;
        s += v[p] * x[i];
      }
      r[c] -= s;
    }
    const double rn = inf_norm(r, n), xn = inf_norm(x, n);
    if (!std::isfinite(rn) || !std::isfinite(xn)) return HUGE_VAL;
    const double den = std::min(xn, 1e6 * bn) + bn;
    return den > 0.0 ? rn / den : 0.0;
  };
  double now = ratio();
  for (int it = 0; it < ipm_.refine_max_steps && now > ipm_.refine_tol && now < HUGE_VAL; ++it) {
    refine_x_.assign(x, x + n);
    if (solver_.solve(fk_, ctrl_, solve_info_, r, mat_.n, 1, sws_, SolveJob::Full) != 0) break;
    for (std::size_t i = 0; i < n; ++i) x[i] += r[i];
    ++stats_.refine_steps;
    const double before = now;
    now = ratio();
    if (!(now < before)) {
      std::copy(refine_x_.begin(), refine_x_.end(), x);
      return before;
    }
    if (now > 0.5 * before) break;
  }
  return now;
}

double IpmSession::refine_columns(double* x, int nrhs) {
  const std::size_t n = static_cast<std::size_t>(mat_.n);
  double worst = 0.0;
  for (std::size_t k = 0; k < static_cast<std::size_t>(nrhs); ++k)
    worst = std::max(worst, refine_column(refine_rhs_.data() + n * k, x + n * k));
  return worst;
}

bool IpmSession::amplifying_scale() {
  if (factor_ctrl_.scaling == ScalingMethod::UserSupplied) return factor_scale_amplifies_;
  if (factor_ctrl_.scaling != ScalingMethod::Matching) return false;
  if (computed_scale_generation_ != factor_generation_) {
    computed_scale_generation_ = factor_generation_;
    computed_scale_amplifies_ = scale_amplifies(fk_.scale);
  }
  return computed_scale_amplifies_;
}

void IpmSession::refine_full(double* x, int nrhs) {
  const double reached = refine_columns(x, nrhs);
  if (ipm_.refine == IpmRefine::Matching) {
    stats_.refine_checked += nrhs;
    if (reached > ipm_.refine_tol) ++stats_.refine_missed;
    return;
  }
  const std::size_t len = static_cast<std::size_t>(mat_.n) * static_cast<std::size_t>(nrhs);
  if (!(reached > ipm_.refine_tol) || refine_raise_tried_ || !std::isfinite(inf_norm(refine_rhs_.data(), len)))
    return;
  // Stalled: factor the same values with the raised pivoting.
  refine_raise_tried_ = true;
  refine_raised_ = true;
  ++stats_.refine_raised;
  const Control before = factor_ctrl_;
  const InertiaCounts reported = inertia();
  refine_kept_.assign(x, x + len);
  raise_pivoting(factor_ctrl_);
  run_factor(-1);
  if (!solvable_) {
    // No factor with it (it stopped at Control::cascade_stop_ratio, say):
    // back to the one this solution came from.
    refine_raised_ = false;
    ++stats_.refine_undone;
    factor_ctrl_ = before;
    run_factor(-1);
    return;
  }
  std::copy(refine_rhs_.begin(), refine_rhs_.end(), x);
  if (solver_.solve(fk_, ctrl_, solve_info_, x, mat_.n, nrhs, sws_, SolveJob::Full) != 0 ||
      !(refine_columns(x, nrhs) < reached)) {
    std::copy(refine_kept_.begin(), refine_kept_.end(), x);
    solve_info_.status = ErrorCode::Success;
  }
  const InertiaCounts now = inertia();
  if (now.negative != reported.negative || now.zero != reported.zero) {
    ++stats_.refine_contradicted;
    pending_accept_ = false;  // the caller never accepted this inertia
  }
}

int IpmSession::solve(double* b, int n, int nrhs, SolveJob job) {
  // Safety: the caller wants to solve with a factor that stopped early (a
  // wrong expectation). Factor the same values in full first.
  if (aborted_ && ak_) run_factor(-1);
  if (scalar_active_) {
    if (b == nullptr || n != mat_.n || nrhs < 1) {
      solve_info_.status = ErrorCode::IllegalValue;
      return static_cast<int>(ErrorCode::IllegalValue);
    }
    if (job == SolveJob::Full) {
      if (scalar_solve(b, nrhs)) {
        solve_info_.status = ErrorCode::Success;
        if (pending_accept_) {
          ++stats_.accepted;
          pending_accept_ = false;
          if (ipm_.learn_inertia) expected_neg_ = info_.num_negative;
        }
        factor_solved_ = true;
        return 0;
      }
      ++stats_.scalar_stalled;
      scalar_failure();
    }
    // Continue with the multifrontal factor of the same values.
    scalar_active_ = false;
    const int reported = info_.num_negative;
    run_factor(-1);
    // The exact inertia is not the one factor() reported: the solve is
    // right for these values, but the caller never accepted this inertia.
    if (solvable_ && (info_.num_negative != reported || info_.num_zero != 0)) {
      ++stats_.scalar_contradicted;
      pending_accept_ = false;
    }
  }
  if (!solvable_) {
    solve_info_.status = ErrorCode::NotInitialised;
    return static_cast<int>(ErrorCode::NotInitialised);
  }
  // Feature 3b: the factor is of the regularized matrix; refine a full
  // solve against mat_, the unregularized one. A static-path factor
  // (Pivoting::Static, the fast mode: FactorKeep::static_path) is refined
  // the same way: its growth is unbounded and it may be of a perturbed
  // matrix, so refine() aims at Control::refine_omega_target (the
  // backward-error trigger), when it forced a pivot (refinement_advised).
  // static_path is set only by Pivoting::Static or
  // Control::static_fallback_after_cascade, both off by default: otherwise
  // the solve is as before.
  const bool static_refine = fk_.static_path && refinement_advised(fk_) && !regularized();
  bool refine_solve = (regularized() || static_refine) && !pivots_replaced_ && job == SolveJob::Full && b != nullptr &&
                      n == mat_.n && nrhs > 0 && fk_.analysis != nullptr && !fk_.is_posdef;
  if (refine_solve && static_refine) {
    // The refinement matrix outside the regularized mode: its pattern
    // prepared once per analyse() (mat_ is the input pattern there), its
    // values once per factor (mat_ holds the last factor()'s values, also
    // of a completed aborted one).
    if (refine_mat_.n != mat_.n) {
      refine_values_generation_ = ~std::uint64_t{0};
      if (prepare_refine_matrix(mat_, refine_mat_) != ErrorCode::Success) refine_mat_ = RefineMatrix{};
    }
    if (refine_mat_.n != mat_.n) {
      refine_solve = false;  // cannot happen for a pattern analyse() accepted
    } else if (refine_values_generation_ != factor_generation_) {
      set_refine_values(mat_.values, refine_mat_);
      refine_values_generation_ = factor_generation_;
    }
  }
  const std::size_t len = static_cast<std::size_t>(n > 0 ? n : 0) * static_cast<std::size_t>(nrhs > 0 ? nrhs : 0);
  // Feature 5: refine the solve, unless it is the caller's own refinement.
  const bool plain = job == SolveJob::Full && b != nullptr && n == mat_.n && nrhs > 0 && !last_spd_ok_ &&
                     ipm_.static_mode == StaticMode::Off && !refine_solve && !pivots_replaced_;
  const bool matching = plain && ipm_.refine == IpmRefine::Matching && !caller_refines_ && amplifying_scale();
  bool refine_own = matching || (plain && refine_active_);
  // Matching alone needs to know the caller only once there is such a scale.
  const bool watch =
      refine_watching_ && plain && (ipm_.refine != IpmRefine::Matching || ipm_.search_on_demand || matching);
  if (watch) {
    const double bn = inf_norm(b, len);
    if (follows_up(bn)) {
      watch_followed_ = true;
      if (ipm_.refine != IpmRefine::On) refine_own = false;
    }
    watch_b_ = bn;
  }
  if (refine_solve || refine_own) refine_rhs_.assign(b, b + len);
  const int rc = solver_.solve(fk_, ctrl_, solve_info_, b, n, nrhs, sws_, job);
  if (rc == 0 && refine_solve) {
    // Classical refinement, as before FGMRES existed: IPOPT runs its own
    // refinement loop around these solves (Control::refine_method ignored).
    Control rctrl = ctrl_;
    rctrl.refine_method = RefineMethod::Classical;
    refine(refine_mat_, fk_, rctrl, refine_rhs_, std::span<double>(b, len), nrhs, sws_);
  }
  if (rc == 0 && refine_own) refine_full(b, nrhs);
  if (rc == 0 && watch) {
    watch_x_ = inf_norm(b, len);
    watch_solved_ = true;
  }
  if (rc == 0) factor_solved_ = true;
  if (rc == 0 && pending_accept_) {
    ++stats_.accepted;
    pending_accept_ = false;
    if (ipm_.learn_inertia && !last_spd_ok_) expected_neg_ = info_.num_negative;
    consider_reanalysis();
  }
  return rc;
}

InertiaCounts IpmSession::inertia() const {
  // SPD: pivots raised from rounding level (Control::posdef_pivot_tol) are
  // zero eigenvalues.
  if (last_spd_ok_)
    return InertiaCounts{static_cast<int>(mat_.n) - info_.static_pivots, 0, info_.static_pivots};
  return InertiaCounts{info_.num_positive, info_.num_negative, info_.num_zero};
}

bool IpmSession::row_is_constraint(Int i) const {
  return i >= 0 && static_cast<std::size_t>(i) < reg_sign_.size() && reg_sign_[static_cast<std::size_t>(i)] < 0;
}

void IpmSession::set_control(const Control& ctrl) {
  ctrl_ = ctrl;
  ctrl_.matching_trigger = MatchingTrigger::Predicted;  // see analyse()
  ctrl_.skip_trial_fallback = false;
  user_scale_once_ = false;
}

void IpmSession::set_user_scale(const double* scale, bool amplifies) {
  ctrl_.user_scale = scale;
  user_scale_once_ = true;
  user_scale_amplifies_ = amplifies;
}

} // namespace smf
