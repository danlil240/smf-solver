#include "smf/scalar_ldlt.hpp"

#include "smf/ordering.hpp"

#include <algorithm>
#include <cstddef>

namespace smf {

namespace {
inline std::size_t z(Int v) noexcept { return static_cast<std::size_t>(v); }
} // namespace

ErrorCode ScalarLdlt::analyse(const CscLower &A) {
  sym_.reset();
  factored_ = false;
  if (A.n < 0 || A.validate_shape() != ErrorCode::Success) return ErrorCode::IllegalValue;
  std::vector<Int> perm, work;
  if (A.n > 0 && !amd_order_lower_csc(A.n, A.col_ptr, A.row_idx, perm, work))
    return ErrorCode::OrderingFailed;
  return build(A, std::move(perm));
}

ErrorCode ScalarLdlt::analyse(const CscLower &A, std::span<const Int> perm) {
  sym_.reset();
  factored_ = false;
  if (A.n < 0 || A.validate_shape() != ErrorCode::Success) return ErrorCode::IllegalValue;
  return build(A, std::vector<Int>(perm.begin(), perm.end()));
}

ErrorCode ScalarLdlt::build(const CscLower &A, std::vector<Int> perm) {
  const Int n = A.n;
  for (Int c = 0; c < n; ++c)
    for (Int p = A.col_ptr[z(c)] + 1; p < A.col_ptr[z(c) + 1]; ++p)
      if (A.row_idx[z(p)] <= A.row_idx[z(p) - 1]) return ErrorCode::IllegalValue;
  if (perm.size() != z(n)) return ErrorCode::IllegalValue;
  std::vector<Int> iperm(z(n), -1);
  for (Int k = 0; k < n; ++k) {
    const Int o = perm[z(k)];
    if (o < 0 || o >= n || iperm[z(o)] >= 0) return ErrorCode::IllegalValue;
    iperm[z(o)] = k;
  }
  const std::size_t nz = z(A.nnz());
  auto sym = std::make_shared<Symbolic>();
  sym->n = n;
  sym->nz = nz;
  sym->perm = std::move(perm);
  std::vector<Int> &ap_ = sym->ap, &ac_ = sym->ac, &asrc_ = sym->asrc, &adiag_ = sym->adiag;
  std::vector<Int> &rp_ = sym->rp, &rj_ = sym->rj, &rpos_ = sym->rpos, &lp_ = sym->lp, &li_ = sym->li;

  // Permuted lower triangle by rows: entry (r, c) of A lands in row
  // max(new r, new c), column min(...). Two counting passes leave every
  // row's columns ascending.
  adiag_.assign(z(n), -1);
  std::vector<Int> er(nz), ec(nz);
  std::vector<Int> cnt(z(n) + 1, 0);
  std::size_t noff = 0;
  for (Int c = 0; c < n; ++c) {
    const Int nc = iperm[z(c)];
    for (Int p = A.col_ptr[z(c)]; p < A.col_ptr[z(c) + 1]; ++p) {
      const Int nr = iperm[z(A.row_idx[z(p)])];
      if (nr == nc) {
        adiag_[z(nc)] = p;
        er[z(p)] = -1;
        continue;
      }
      er[z(p)] = std::max(nr, nc);
      ec[z(p)] = std::min(nr, nc);
      ++cnt[z(ec[z(p)]) + 1];
      ++noff;
    }
  }
  for (Int k = 0; k < n; ++k) cnt[z(k) + 1] += cnt[z(k)];
  std::vector<Int> bycol(noff);
  for (std::size_t p = 0; p < nz; ++p)
    if (er[p] >= 0) bycol[z(cnt[z(ec[p])]++)] = static_cast<Int>(p);
  ap_.assign(z(n) + 1, 0);
  for (std::size_t p = 0; p < nz; ++p)
    if (er[p] >= 0) ++ap_[z(er[p]) + 1];
  for (Int k = 0; k < n; ++k) ap_[z(k) + 1] += ap_[z(k)];
  ac_.resize(noff);
  asrc_.resize(noff);
  {
    std::vector<Int> next(ap_.begin(), ap_.end() - 1);
    for (std::size_t q = 0; q < noff; ++q) {
      const Int p = bycol[q];
      const Int dst = next[z(er[z(p)])]++;
      ac_[z(dst)] = ec[z(p)];
      asrc_[z(dst)] = p;
    }
  }

  // Row patterns of L: row k is the set of nodes on the elimination-tree
  // paths from row k's entries of A up to k. The tree is grown as the rows
  // go by (parent[j] is the first row whose pattern holds j).
  std::vector<Int> parent(z(n), -1), mark(z(n), -1), colcnt(z(n), 0);
  rp_.assign(z(n) + 1, 0);
  rj_.clear();
  for (Int k = 0; k < n; ++k) {
    mark[z(k)] = k;
    const std::size_t row0 = rj_.size();
    for (Int q = ap_[z(k)]; q < ap_[z(k) + 1]; ++q) {
      for (Int j = ac_[z(q)]; mark[z(j)] != k; j = parent[z(j)]) {
        mark[z(j)] = k;
        rj_.push_back(j);
        ++colcnt[z(j)];
        if (parent[z(j)] < 0) {
          parent[z(j)] = k;
          break;
        }
      }
    }
    std::sort(rj_.begin() + static_cast<std::ptrdiff_t>(row0), rj_.end());
    rp_[z(k) + 1] = static_cast<Int>(rj_.size());
  }

  // Column storage: rows arrive in increasing k, so an entry's place is its
  // column's start plus the entries that column already has.
  const std::size_t lnz = rj_.size();
  lp_.assign(z(n) + 1, 0);
  for (Int j = 0; j < n; ++j) lp_[z(j) + 1] = lp_[z(j)] + colcnt[z(j)];
  li_.resize(lnz);
  rpos_.resize(lnz);
  {
    std::vector<Int> next(lp_.begin(), lp_.end() - 1);
    for (Int k = 0; k < n; ++k)
      for (Int q = rp_[z(k)]; q < rp_[z(k) + 1]; ++q) {
        const Int dst = next[z(rj_[z(q)])]++;
        rpos_[z(q)] = dst;
        li_[z(dst)] = k;
      }
  }
  lx_.assign(lnz, 0.0);
  d_.assign(z(n), 0.0);
  dinv_.assign(z(n), 0.0);
  y_.assign(z(n), 0.0);
  n_ = n;
  sym_ = std::move(sym);
  return ErrorCode::Success;
}

double ScalarLdlt::factor_work() const noexcept {
  double w = 0.0;
  if (!sym_) return w;
  for (std::size_t j = 0; j + 1 < sym_->lp.size(); ++j) {
    const double c = static_cast<double>(sym_->lp[j + 1] - sym_->lp[j]);
    w += c * c;
  }
  return w;
}

ErrorCode ScalarLdlt::factor(std::span<const double> values, std::span<const double> diag_shift) {
  if (!sym_) return ErrorCode::NotInitialised;
  factored_ = false;
  const Symbolic &S = *sym_;
  if (values.size() != S.nz || (!diag_shift.empty() && diag_shift.size() != z(S.n)))
    return ErrorCode::IllegalValue;
  num_neg_ = 0;
  zero_pivot_ = -1;
  const Int n = n_;
  const Int *const ap = S.ap.data();
  const Int *const ac = S.ac.data();
  const Int *const asrc = S.asrc.data();
  const Int *const rp = S.rp.data();
  const Int *const rj = S.rj.data();
  const Int *const rpos = S.rpos.data();
  const Int *const lp = S.lp.data();
  const Int *const li = S.li.data();
  double *const lx = lx_.data();
  double *const dinv = dinv_.data();
  double *const y = y_.data();
  const double *const v = values.data();
  Int neg = 0;
  // Row k of L solves L(0:k, 0:k) y = A(0:k, k); l_kj = y_j / d_j. Taking
  // the columns j in increasing order is a topological order, and every row
  // a column j updates is itself in row k's pattern, so y is clean again
  // once the row is done.
  const Int *const adiag = S.adiag.data();
  double *const d = d_.data();
  const Int *const perm = S.perm.data();
  const double *const shift = diag_shift.empty() ? nullptr : diag_shift.data();
  for (Int k = 0; k < n; ++k) {
    const Int ae = ap[k + 1], re = rp[k + 1];
    for (Int q = ap[k]; q < ae; ++q) y[ac[q]] = v[asrc[q]];
    const Int ds = adiag[k];
    double dk = ds >= 0 ? v[ds] : 0.0;
    if (shift) dk += shift[perm[k]];
    for (Int q = rp[k]; q < re; ++q) {
      const Int j = rj[q];
      const double yj = y[j];
      y[j] = 0.0;
      const Int pe = rpos[q];
      for (Int p = lp[j]; p < pe; ++p) y[li[p]] -= lx[p] * yj;
      const double l = yj * dinv[j];
      dk -= yj * l;
      lx[pe] = l;
    }
    d[k] = dk;
    // A subnormal pivot's reciprocal overflows: as unusable as a zero.
    const double inv = 1.0 / dk;
    if (dk == 0.0 || !is_finite_fast(dk) || !is_finite_fast(inv)) {
      // Rows past k were not reached; y holds nothing of row k any more.
      zero_pivot_ = S.perm[z(k)];
      return ErrorCode::SingularMatrix;
    }
    neg += dk < 0.0 ? 1 : 0;
    dinv[k] = inv;
  }
  num_neg_ = neg;
  factored_ = true;
  return ErrorCode::Success;
}

void ScalarLdlt::solve(double *x, std::vector<double> &work) const {
  if (!factored_) return;
  const Int n = n_;
  if (work.size() < z(n)) work.resize(z(n));
  double *const w = work.data();
  const Int *const perm = sym_->perm.data();
  const Int *const lp = sym_->lp.data();
  const Int *const li = sym_->li.data();
  const double *const lx = lx_.data();
  const double *const dinv = dinv_.data();
  for (Int k = 0; k < n; ++k) w[k] = x[perm[k]];
  // Loop bounds in locals: the stores through w could alias the index
  // arrays as far as the compiler knows.
  Int pb = 0;
  for (Int j = 0; j < n; ++j) {
    const Int pe = lp[j + 1];
    const double wj = w[j];
    for (Int p = pb; p < pe; ++p) w[li[p]] -= lx[p] * wj;
    pb = pe;
  }
  Int pe = n > 0 ? lp[n] : 0;
  for (Int j = n - 1; j >= 0; --j) {
    const Int pb2 = lp[j];
    double s = w[j] * dinv[j];
    for (Int p = pb2; p < pe; ++p) s -= lx[p] * w[li[p]];
    w[j] = s;
    pe = pb2;
  }
  for (Int k = 0; k < n; ++k) x[perm[k]] = w[k];
}

} // namespace smf
