#include "smf/factor_access.hpp"

#include "smf/blas_thread_guard.hpp"
#include "smf/dense_kernel.hpp"
#include "smf/pivoting.hpp"
#include "smf/solve_diag.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace smf {

namespace {

std::size_t z(Int i) { return static_cast<std::size_t>(i); }

// Lower Cholesky factor [m00 0; m10 m11] of a pivot block; false: not positive
// definite.
struct HalfBlock {
  double m00 = 0.0, m10 = 0.0, m11 = 0.0;
};
bool half_block(const DiagSolveEntry &e, HalfBlock &m) {
  if (!(e.d00 > 0.0) || !std::isfinite(e.d00)) return false;
  m.m00 = std::sqrt(e.d00);
  if (e.tag != 2) return true;
  m.m10 = e.d10 / m.m00;
  // The sign as the factorization counts it: d11 - m10^2 can round to the
  // wrong side of zero.
  double scale = 0.0;
  const double det = scaled_det_2x2(e.d00, e.d10, e.d11, scale);
  if (!(det > 0.0)) return false;
  const double rest = det / (e.d00 / scale) * scale;
  if (!(rest > 0.0) || !std::isfinite(rest)) return false;
  m.m11 = std::sqrt(rest);
  return true;
}

} // namespace

bool factor_access_supported(const FactorKeep &fkeep) {
  const std::size_t n = z(fkeep.n);
  if (fkeep.slack || fkeep.scalar_active || n == 0 || fkeep.perm.size() != n || fkeep.iperm.size() != n) return false;
  if (fkeep.status != FactorStatus::Success && fkeep.status != FactorStatus::Singular) return false;
  if (fkeep.is_posdef)
    return fkeep.use_banded_spd ? z(fkeep.band_n) == n
                                : !fkeep.solve_steps.empty() && !fkeep.factor_values.empty();
  if (!fkeep.inline_d || fkeep.solve_steps.empty() || fkeep.factor_values.empty()) return false;
  std::size_t rows = 0;
  for (const DiagSolveEntry &e : fkeep.diag()) rows += e.tag == 2 ? 2 : 1;
  return rows == n;
}

void get_pivots(const FactorKeep &fkeep, std::span<Int> order, std::span<Int> slot, std::span<Int> kind,
                std::span<double> d) {
  std::size_t k = 0;
  const auto put = [&](Int s, Int type, double dk, double off) {
    if (!order.empty()) order[k] = fkeep.perm[z(s)];
    if (!slot.empty()) slot[k] = s;
    if (!kind.empty()) kind[k] = type;
    if (!d.empty()) {
      d[2 * k] = dk;
      d[2 * k + 1] = off;
    }
    ++k;
  };
  if (fkeep.is_posdef) {
    for (Int s = 0; s < fkeep.n; ++s) put(s, 1, 1.0, 0.0);
    return;
  }
  for (const DiagSolveEntry &e : fkeep.diag()) {
    if (e.tag == 2) {
      put(e.row0, 2, e.d00, e.d10);
      put(e.row1, -2, e.d11, 0.0);
    } else {
      put(e.row0, 1, e.d00, 0.0);
    }
  }
}

bool set_pivots(FactorKeep &fkeep, std::span<const double> d) {
  if (fkeep.is_posdef || d.size() != 2 * z(fkeep.n)) return false;
  if (!std::all_of(d.begin(), d.end(), [](double v) { return std::isfinite(v); })) return false;
  std::size_t k = 0;
  for (const DiagSolveEntry &e : fkeep.diag()) {
    if (e.tag == 2) {
      double scale = 0.0;
      if (scaled_det_2x2(d[2 * k], d[2 * k + 1], d[2 * k + 2], scale) == 0.0 || d[2 * k + 3] != 0.0) return false;
      k += 2;
    } else {
      if (d[2 * k + 1] != 0.0) return false;
      ++k;
    }
  }

  // D is kept three times: the pivot list, the diagonal slots of the fronts
  // (SolveStep) and, with the small-front kernels, its inverse.
  std::vector<DiagSolveEntry> by_slot(z(fkeep.n));
  k = 0;
  for (DiagSolveEntry &e : fkeep.diag_entries) {  // merged by diag() above
    e.d00 = d[2 * k];
    if (e.tag == 2) {
      e.d10 = d[2 * k + 1];
      e.d11 = d[2 * k + 2];
      k += 2;
    } else {
      ++k;
    }
    by_slot[z(e.row0)] = e;
  }
  const bool has_dinv = !fkeep.dinv.empty() && fkeep.dinv_offset.size() == fkeep.solve_steps.size();
  for (std::size_t t = 0; t < fkeep.solve_steps.size(); ++t) {
    const SolveStep &st = fkeep.solve_steps[t];
    const Int *rows = fkeep.solve_row_indices.data() + st.row_offset;
    double *L = fkeep.factor_values.data() + st.factor_offset;
    const std::ptrdiff_t f = st.f;
    for (int c = 0; c < st.p;) {
      const DiagSolveEntry &e = by_slot[z(rows[c])];
      L[c * f + c] = e.d00;
      if (e.tag == 2) {
        L[(c + 1) * f + c] = e.d10;
        L[(c + 1) * f + c + 1] = e.d11;
      }
      c += e.tag == 2 ? 2 : 1;
    }
    if (has_dinv) {
      const LongInt off = fkeep.dinv_offset[t];
      fill_front_dinv(L, st.p, f, fkeep.dinv.data() + 3 * off, fkeep.dinv_kind.data() + off);
    }
  }
  return true;
}

bool solve_half_diag(const FactorKeep &fkeep, double *x, int n, int nrhs, bool transposed) {
  if (fkeep.is_posdef) return true;  // D = I
  const std::vector<DiagSolveEntry> &diag = fkeep.diag();
  HalfBlock m;
  for (const DiagSolveEntry &e : diag)
    if (!half_block(e, m)) return false;
  for (const DiagSolveEntry &e : diag) {
    half_block(e, m);
    for (int r = 0; r < nrhs; ++r) {
      double *const col = x + static_cast<std::ptrdiff_t>(r) * n;
      double &a = col[e.row0];
      if (e.tag != 2) {
        a /= m.m00;
        continue;
      }
      double &b = col[e.row1];
      if (transposed) {
        b /= m.m11;
        a = (a - m.m10 * b) / m.m00;
      } else {
        a /= m.m00;
        b = (b - m.m10 * a) / m.m11;
      }
    }
  }
  return true;
}

Int solve_forward_sparse(const FactorKeep &fkeep, SparseForwardWork &w, std::span<const Int> idx,
                         std::span<const double> val, std::span<Int> x_slot, std::span<double> x_val) {
  const std::size_t n = z(fkeep.n);
  const std::size_t steps = fkeep.solve_steps.size();
  const auto rows_of = [&](Int k) { return fkeep.solve_row_indices.data() + fkeep.solve_steps[z(k)].row_offset; };
  if (w.row_step.size() != n) {
    w.row_step.assign(n, Int{-1});
    w.x.assign(n, 0.0);
    w.in_reach.assign(steps, 0);
    if (!fkeep.use_banded_spd)
      for (std::size_t k = 0; k < steps; ++k)
        for (int c = 0; c < fkeep.solve_steps[k].p; ++c)
          w.row_step[z(rows_of(static_cast<Int>(k))[c])] = static_cast<Int>(k);
  }
  const bool scaled = fkeep.scale.size() == n;
  Int nx = 0;
  const auto take = [&](Int s) {  // moves a finished entry to the output
    const double v = w.x[z(s)];
    w.x[z(s)] = 0.0;
    if (v == 0.0) return;
    x_slot[z(nx)] = s;
    x_val[z(nx)] = v;
    ++nx;
  };
  // Scaled after the sum, like a dense b: large duplicates that cancel would
  // overflow the other way round.
  for (std::size_t t = 0; t < idx.size(); ++t) w.x[z(fkeep.iperm[z(idx[t])])] += val[t];
  w.rows.assign(idx.begin(), idx.end());
  std::sort(w.rows.begin(), w.rows.end());
  w.rows.erase(std::unique(w.rows.begin(), w.rows.end()), w.rows.end());
  if (scaled)
    for (const Int i : w.rows) w.x[z(fkeep.iperm[z(i)])] *= fkeep.scale[z(i)];

  if (fkeep.use_banded_spd) {
    const Int kd = fkeep.band_kd, lda = kd + 1;
    w.reach.clear();
    for (const Int i : w.rows) w.reach.push_back(fkeep.iperm[z(i)]);
    std::sort(w.reach.begin(), w.reach.end());
    Int j = 0; // the slots below it are done
    for (const Int start : w.reach) {
      if (start < j) continue;
      // `last`: the last slot that the updates reach. The columns from there to
      // the next nonzero of b are skipped.
      for (Int last = j = start; j <= last; ++j) {
        if (w.x[z(j)] == 0.0) continue;
        const double *col = fkeep.band_factor.data() + z(j) * z(lda);
        const double xj = w.x[z(j)] /= col[0];
        for (Int i = 1; i <= std::min(kd, fkeep.n - 1 - j); ++i) {
          const double update = col[i] * xj;
          if (update == 0.0) continue;
          w.x[z(j + i)] -= update;
          last = std::max(last, j + i);
        }
        take(j);
      }
    }
    return nx;
  }

  // The reach: from a step, the first later one that eliminates a row of its
  // front. The rows a front leaves are all in the front that takes the next of
  // them, so that one leads on to the others.
  w.reach.clear();
  for (const Int i : w.rows) {
    Int k = w.row_step[z(fkeep.iperm[z(i)])];
    while (k >= 0 && !w.in_reach[z(k)]) {
      w.in_reach[z(k)] = 1;
      w.reach.push_back(k);
      const SolveStep &st = fkeep.solve_steps[z(k)];
      Int next = -1;
      for (int r = st.p; r < st.f; ++r) {
        const Int to = w.row_step[z(rows_of(k)[r])];
        if (next < 0 || to < next) next = to;
      }
      k = next;
    }
  }
  std::sort(w.reach.begin(), w.reach.end());

  const BlasThreadGuard blas(1);
  for (const Int k : w.reach) {
    w.in_reach[z(k)] = 0;
    const SolveStep &st = fkeep.solve_steps[z(k)];
    const Int *rows = rows_of(k);
    const double *L = fkeep.factor_values.data() + st.factor_offset;
    const int p = st.p, f = st.f, q = f - p;
    w.loc.resize(static_cast<std::size_t>(p));
    for (int c = 0; c < p; ++c) w.loc[static_cast<std::size_t>(c)] = w.x[z(rows[c])];
    if (fkeep.is_posdef)
      smf_dtrsv_lower(w.loc.data(), p, L, f);
    else
      smf_dtrsv_lower_unit(w.loc.data(), p, L, f);
    if (q > 0) {
      w.ext.resize(static_cast<std::size_t>(q));
      for (int r = 0; r < q; ++r) w.ext[static_cast<std::size_t>(r)] = w.x[z(rows[p + r])];
      smf_dgemv(w.ext.data(), q, p, L + p, f, w.loc.data(), -1.0, 1.0);
      for (int r = 0; r < q; ++r) w.x[z(rows[p + r])] = w.ext[static_cast<std::size_t>(r)];
    }
    for (int c = 0; c < p; ++c) {
      w.x[z(rows[c])] = w.loc[static_cast<std::size_t>(c)];
      take(rows[c]);
    }
  }
  return nx;
}

} // namespace smf
