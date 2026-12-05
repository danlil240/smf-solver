#pragma once
#include "smf/csc_matrix.hpp"
#include "smf/error.hpp"
#include "smf/types.hpp"
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace smf {

/// Column-by-column sparse LDL^T without fronts and without pivoting:
/// P A P^T = L D L^T with unit lower L and diagonal D, P a fill-reducing
/// (AMD) ordering chosen from the pattern alone.
///
/// For small, very sparse systems whose factor has only short columns, where
/// building dense fronts costs more than the arithmetic. It is exact only
/// for matrices that are strongly factorizable in any symmetric order:
/// positive definite and quasi-definite ones (a KKT matrix with a positive
/// definite (1,1) block and a negative definite (2,2) block). A zero or
/// non-finite pivot stops the factorization; nothing is delayed or
/// perturbed.
///
/// The pattern of L, the order its rows are computed in and where each
/// entry is stored are all fixed by analyse(), so factor() only does
/// arithmetic.
class ScalarLdlt {
public:
  /// What analyse() fixes. Copies of a ScalarLdlt share it.
  struct Symbolic {
    Int n = 0;
    std::size_t nz = 0; ///< entries of the analysed matrix
    std::vector<Int> perm;
    // Row k of the permuted lower triangle of A, off-diagonal part: columns
    // ac[ap[k] .. ap[k+1]) and where each value sits in the caller's array;
    // adiag[k] is the diagonal's place, -1 when A has none.
    std::vector<Int> ap, ac, asrc, adiag;
    // Row k of L: columns rj[rp[k] .. rp[k+1]) ascending, and rpos[q] the
    // entry's place in the column storage below.
    std::vector<Int> rp, rj, rpos;
    // L by columns: rows li[lp[j] .. lp[j+1]) ascending.
    std::vector<Int> lp, li;
  };

  /// Order and analyse the pattern of A (lower triangle, rows sorted and
  /// unique in every column). Success, IllegalValue for a malformed
  /// matrix, OrderingFailed without AMD.
  ErrorCode analyse(const CscLower &A);

  /// Same with a given order, perm[new] = old (IllegalValue when it is not a
  /// permutation of 0 .. n-1).
  ErrorCode analyse(const CscLower &A, std::span<const Int> perm);

  /// Factor the values of the analysed pattern, given in A's entry order.
  /// Success, SingularMatrix at a zero or non-finite pivot or one whose
  /// reciprocal overflows (zero_pivot()
  /// tells which), IllegalValue for a wrong number of values,
  /// NotInitialised before analyse().
  ///
  /// `diag_shift`: empty, or n values in A's numbering added to the diagonal
  /// (an entry A does not store counts as zero), so that a saddle point
  /// matrix can be factored as a quasi-definite one.
  ErrorCode factor(std::span<const double> values, std::span<const double> diag_shift = {});

  /// Solve A x = b in place for one right-hand side. `work` is n doubles of
  /// scratch, grown when it is shorter.
  void solve(double *x, std::vector<double> &work) const;

  Int order() const noexcept { return n_; }
  /// Entries of L below the diagonal.
  LongInt factor_entries() const noexcept { return sym_ ? static_cast<LongInt>(sym_->li.size()) : 0; }
  /// Multiply-adds of one factorization: the sum of the squared column
  /// lengths of L.
  double factor_work() const noexcept;
  /// Negative pivots of the last factorization.
  Int num_negative() const noexcept { return num_neg_; }
  /// Column (in A's numbering) of the pivot that stopped the last
  /// factorization, -1 when it completed.
  Int zero_pivot() const noexcept { return zero_pivot_; }
  /// perm[new] = old.
  const std::vector<Int> &perm() const noexcept { return sym_->perm; }
  /// The analysis; only after a successful analyse().
  const Symbolic &symbolic() const noexcept { return *sym_; }
  bool analysed() const noexcept { return sym_ != nullptr; }
  bool factored() const noexcept { return factored_; }
  /// D, in the permuted order.
  const std::vector<double> &diagonal() const noexcept { return d_; }

private:
  ErrorCode build(const CscLower &A, std::vector<Int> perm);

  std::shared_ptr<const Symbolic> sym_;
  Int n_ = 0;
  bool factored_ = false;
  Int num_neg_ = 0;
  Int zero_pivot_ = -1;
  std::vector<double> lx_, d_, dinv_, y_;
};

/// A FactorKeep's scalar factor (Control::scalar_ldlt) and the cleaned-order
/// values it was last given.
struct ScalarFactor {
  ScalarLdlt ldlt;
  std::vector<double> values;
};

} // namespace smf
