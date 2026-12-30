#pragma once
// One right-hand side through an indefinite factor on several threads, with
// the front kernels of solve_kernels.hpp.

#include "smf/factor_posdef.hpp"
#include "smf/workspace.hpp"

namespace smf {

/// True when tree_solve can take this factor: the front kernels can, and it
/// has a parallel layout (FactorKeep::solve_subtrees).
bool tree_solve_supported(const FactorKeep &fkeep, int n);

/// b := S P (L D L^T)^-1 P^T S b on `threads` threads.
///
/// The solve is one job for the pool and one task graph. The forward pass goes
/// up the tree, a front (or a whole subtree of the layout) once its children
/// are done, and the backward pass comes down from each root as soon as the
/// forward pass has reached it. A front takes its pivots' right-hand sides
/// from b and leaves their solution there, so no thread waits for a serial
/// permutation. Every thread adds its updates to rows further up in a vector
/// of its own, which the front that eliminates a row sums over the threads: no
/// two threads write to one entry, and which thread ran a front changes only
/// the order of the sums. Needs tree_solve_supported().
void tree_solve(const FactorKeep &fkeep, double *b, int n, int threads, SolveWorkspace &ws);

} // namespace smf
