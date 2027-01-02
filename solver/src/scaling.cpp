#include "smf/scaling.hpp"
#include "smf/scaling_matching.hpp"
#include <cmath>
#include <algorithm>
#include <limits>

namespace smf {

bool validate_positive_scale(const std::vector<double>& scale, int n) noexcept {
    if (n < 0 || static_cast<int>(scale.size()) != n) {
        return false;
    }
    for (double s : scale) {
        if (!std::isfinite(s) || !(s > 0.0)) {
            return false;
        }
    }
    return true;
}

ErrorCode compute_scaling_for_method(const CscLower& A,
                                     ScalingMethod method,
                                     std::vector<double>& scale_out,
                                     int print_level,
                                     const double* user_scale,
                                     bool matching_required) {
    scale_out.clear();
    if (method == ScalingMethod::None) {
        return ErrorCode::Success;
    }
    if (method == ScalingMethod::UserSupplied) {
        if (!user_scale) {
            return ErrorCode::IllegalValue;
        }
        scale_out.assign(user_scale, user_scale + A.n);
        return validate_positive_scale(scale_out, static_cast<int>(A.n))
                   ? ErrorCode::Success
                   : ErrorCode::IllegalValue;
    }
    if (method == ScalingMethod::Equilibration) {
        scale_out = compute_equilibration_scale(A, 3);
        return validate_positive_scale(scale_out, static_cast<int>(A.n))
                   ? ErrorCode::Success
                   : ErrorCode::IllegalValue;
    }
    if (method == ScalingMethod::Matching) {
        const ErrorCode ec = matching_required ? compute_matching_scale(A, scale_out, print_level)
                                               : compute_matching_scale_any_rank(A, scale_out, print_level);
        if (ec != ErrorCode::Success) {
            return ec;
        }
        return validate_positive_scale(scale_out, static_cast<int>(A.n))
                   ? ErrorCode::Success
                   : ErrorCode::IllegalValue;
    }
    return ErrorCode::FeatureNotAvailable;
}

std::vector<double> compute_equilibration_scale(const CscLower& A,
                                                int num_iterations) {
    const int n = static_cast<int>(A.n);
    std::vector<double> scale(n, 1.0);

    for (int iter = 0; iter < num_iterations; ++iter) {
        // Compute row_max[i] = max |scale[i] * A_ij * scale[j]|
        // For lower-triangular CSC, entry (row_idx[k], col) with row >= col.
        // The full symmetric matrix has both (i,j) and (j,i).
        std::vector<double> row_max(n, 0.0);

        const double *const s = scale.data();
        double *const rm = row_max.data();
        for (int col = 0; col < n; ++col) {
            // An entry of the lower triangle counts for its row and its
            // column. The column's maximum stays in a register: through
            // memory, each entry would wait for the one before.
            const double s_col = s[col];
            double col_max = 0.0;
            for (Int k = A.col_ptr[col]; k < A.col_ptr[col + 1]; ++k) {
                const int row = static_cast<int>(A.row_idx[k]);
                const double val = std::abs(A.values[k]) * s[row] * s_col;
                rm[row] = std::max(rm[row], val);
                col_max = std::max(col_max, val);
            }
            rm[col] = std::max(rm[col], col_max);
        }

        // Update scale
        for (int i = 0; i < n; ++i) {
            if (row_max[i] > 0.0) {
                scale[i] /= std::sqrt(row_max[i]);
            }
            // else leave scale[i] unchanged (zero row/col)
        }
    }

    return scale;
}

void apply_scale_to_matrix(CscLower& A, const std::vector<double>& scale) {
    const int n = static_cast<int>(A.n);
    for (int col = 0; col < n; ++col) {
        for (Int k = A.col_ptr[col]; k < A.col_ptr[col + 1]; ++k) {
            int row = static_cast<int>(A.row_idx[k]);
            A.values[k] *= scale[row] * scale[col];
        }
    }
}

void apply_scale_to_rhs(double* b, int n, int nrhs,
                         const std::vector<double>& scale) {
    // column-major: b is n x nrhs
    for (int rhs = 0; rhs < nrhs; ++rhs) {
        double* col = b + static_cast<std::ptrdiff_t>(rhs) * n;
        for (int i = 0; i < n; ++i) {
            col[i] *= scale[i];
        }
    }
}

void apply_scale_to_solution(double* x, int n, int nrhs,
                              const std::vector<double>& scale) {
    // Same operation as apply_scale_to_rhs (S is symmetric diagonal)
    apply_scale_to_rhs(x, n, nrhs, scale);
}

bool scale_amplifies(const std::vector<double>& scale) noexcept {
    constexpr double limit = 0x1p-26;  // sqrt(eps)
    return std::any_of(scale.begin(), scale.end(), [](double s) { return s < limit; });
}

} // namespace smf
