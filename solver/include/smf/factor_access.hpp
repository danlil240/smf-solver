#pragma once
// Reading and changing a finished factor: the pivots and D, solves with
// L D^(1/2), a forward solve over the reach of a sparse right-hand side.
//
// The factorization is P^T S A S P = L D L^T, D with 1x1 and 2x2 blocks; for a
// positive definite matrix L L^T (D = I). A vector between the triangular
// solves (the output of SolveJob::Forward, the input and output of DiagOnly,
// the input of Backward) is indexed by "slots": the analysis' elimination
// order, FactorKeep::iperm. Delays and the pivot search eliminate the slots in
// another order, which the pivot list gives.

#include "smf/factor_posdef.hpp"
#include "smf/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace smf {

/// Whether the functions below can be used: a finished factor of the matrix
/// itself (not of a slack-reduced one, nor a scalar factor) whose L and pivots
/// are all stored.
bool factor_access_supported(const FactorKeep &fkeep);

/// The pivots in the order they were eliminated. For k = 0..n-1: order[k] the
/// row of A, slot[k] its slot, kind[k] = 1 for a 1x1 pivot (0 on D's diagonal
/// for a zero pivot), 2 and -2 for the first and second row of a 2x2 pivot.
/// d holds 2n entries: d[2k] = D(k, k), d[2k + 1] = D(k + 1, k), nonzero only
/// where kind[k] = 2. Empty spans are skipped.
void get_pivots(const FactorKeep &fkeep, std::span<Int> order, std::span<Int> slot, std::span<Int> kind,
                std::span<double> d);

/// Replaces D by `d`, in get_pivots' layout and with the same blocks; later
/// solves use it. false, with the factor unchanged: a positive definite factor,
/// an entry that is not finite, one off the diagonal outside a 2x2 pivot, or a
/// singular 2x2 block.
bool set_pivots(FactorKeep &fkeep, std::span<const double> d);

/// Multiplies each column of x (n x nrhs, by slots) by M^-1, or by M^-T, where
/// D = M M^T with M lower triangular within each pivot block. With the forward
/// solve before the first, or the backward solve after the second, these are
/// solves with L M and its transpose. false, x unchanged: D is not positive
/// definite.
bool solve_half_diag(const FactorKeep &fkeep, double *x, int n, int nrhs, bool transposed);

/// solve_forward_sparse's state for one factor: filled at its first call,
/// then reused. reset() it when the factor is replaced.
struct SparseForwardWork {
  std::vector<Int> row_step;  // slot -> the solve step that eliminates it
  std::vector<double> x;      // by slots, zero between calls
  std::vector<char> in_reach; // by step, zero between calls
  std::vector<Int> rows, reach;
  std::vector<double> loc, ext;
  void reset() { row_step.clear(); }
};

/// The forward solve (as SolveJob::Forward, the scaling included) of a right-
/// hand side with the nonzeros val[t] in rows idx[t] of A; duplicates are
/// summed. Writes the slots and values of the result's nonzeros to x_slot and
/// x_val (room for n each) and returns their number. After the first call for
/// a factor it costs as much as the fronts that the nonzeros reach.
Int solve_forward_sparse(const FactorKeep &fkeep, SparseForwardWork &work, std::span<const Int> idx,
                         std::span<const double> val, std::span<Int> x_slot, std::span<double> x_val);

} // namespace smf
