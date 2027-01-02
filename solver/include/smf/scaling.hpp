#pragma once
#include "csc_matrix.hpp"
#include "error.hpp"
#include "types.hpp"
#include <vector>

namespace smf {

// Compute equilibration scaling vector for symmetric matrix A.
// Implements symmetric max-norm equilibration (MC77-like):
//   scale[i] = 1 / sqrt(max(|a_ij|) for j in row/col i)
// Applied iteratively: A_scaled = S * A * S where S = diag(scale).
// num_iterations: 3 for 1-norm, 1 for infinity-norm.
std::vector<double> compute_equilibration_scale(const CscLower& A,
                                                int num_iterations = 3);

/// Whether the scale can take every correct digit of a solve for the unscaled
/// matrix: unscaling multiplies a rounding error by up to 1/s_i in the row and
/// 1/s_j in the column, so by 1/eps once a factor is below sqrt(eps).
bool scale_amplifies(const std::vector<double>& scale) noexcept;

bool validate_positive_scale(const std::vector<double>& scale, int n) noexcept;

// UserSupplied copies `user_scale` (length A.n), which must be positive.
// Matching with `matching_required`: SingularMatrix when no matching covers
// every row (Control::matching_required), else a scale for any rank.
ErrorCode compute_scaling_for_method(const CscLower& A,
                                     ScalingMethod method,
                                     std::vector<double>& scale_out,
                                     int print_level = 0,
                                     const double* user_scale = nullptr,
                                     bool matching_required = false);

// Apply scaling in-place: A_ij <- scale[i] * A_ij * scale[j]
void apply_scale_to_matrix(CscLower& A, const std::vector<double>& scale);

// Apply scaling to RHS vector (column-major n x nrhs): b[i] <- scale[i] * b[i]
void apply_scale_to_rhs(double* b, int n, int nrhs,
                        const std::vector<double>& scale);

// Apply scaling to solution: x[i] <- scale[i] * x[i]
void apply_scale_to_solution(double* x, int n, int nrhs,
                              const std::vector<double>& scale);

} // namespace smf
