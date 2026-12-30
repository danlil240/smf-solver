#include "solve_kernels.hpp"

#include <cstddef>

namespace smf {

#if SMF_SOLVE_KERNELS

bool front_kernels_supported(const FactorKeep &fkeep, int n) {
  if (SMF_KERNEL_VARIANTS && !avx2_kernels()) return false;
  // The D^-1 table has unused columns where pivots delayed out of a subtree of
  // a parallel factorization left them, so it can be longer than n.
  const std::size_t steps = fkeep.solve_steps.size(), rows = static_cast<std::size_t>(n);
  return fkeep.status == FactorStatus::Success && !fkeep.is_posdef && !fkeep.use_banded_spd && steps > 0 &&
         fkeep.dinv_offset.size() == steps && fkeep.dinv.size() >= 3 * rows && fkeep.perm.size() == rows &&
         fkeep.inv_diag_offset.empty();
}

SMF_AVX2_BEGIN
void solve_in_order(const FactorKeep &fkeep, double *x, SolveWorkspace &ws) {
  const solve_kernels::InPlace io{x};
  const std::size_t steps = fkeep.solve_steps.size();
  for (std::size_t k = 0; k < steps; ++k)
    if (const SolveStep &st = fkeep.solve_steps[k]; st.p > 0)
      solve_kernels::forward(fkeep.factor_values.data() + st.factor_offset, st.p, st.f,
                             fkeep.solve_row_indices.data() + st.row_offset, x,
                             solve_kernels::scratch(ws.ext, st.f), io);
  for (std::size_t k = steps; k-- > 0;)
    if (const SolveStep &st = fkeep.solve_steps[k]; st.p > 0)
      solve_kernels::backward(fkeep.factor_values.data() + st.factor_offset, st.p, st.f,
                              fkeep.solve_row_indices.data() + st.row_offset,
                              fkeep.dinv.data() + 3 * fkeep.dinv_offset[k], x,
                              solve_kernels::scratch(ws.ext, st.f), io);
}
SMF_AVX2_END

#else

bool front_kernels_supported(const FactorKeep &, int) { return false; }
void solve_in_order(const FactorKeep &, double *, SolveWorkspace &) {}

#endif

} // namespace smf
