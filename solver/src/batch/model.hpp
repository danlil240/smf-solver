#pragma once
#include "smf/batch/batch_solver.hpp"

#include <string>
#include <vector>

namespace smf::batch {

constexpr double kInfinity = 1e19; ///< bounds from here on are infinite, as in IPOPT

/// A structure in the solver's numbering: free variables first, fixed ones last; equality rows first, inequality rows
/// (those with a slack) last. The Jacobian is stored by rows, the Hessian (lower triangle) by columns; both leave out
/// fixed variables.
struct Model {
    int num_vars = 0, num_free = 0, num_rows = 0, num_eq = 0, num_ineq = 0, num_params = 0;
    std::vector<int> lanes;            ///< 1, 2, 4 and 8, as far as all blocks have functions for them; ascending
    std::vector<int> old_var, old_row; ///< the caller's number of each variable and row

    std::vector<BlockType> types;
    struct Use {
        int type, vars, rows, params, jac, hess; ///< places in the arrays below
    };
    std::vector<Use> uses;                         ///< the blocks, in the caller's order
    std::vector<int> var_at, row_at, param_at;     ///< new numbers of each block's variables, rows, parameters
    std::vector<int> jac_at, hess_at;              ///< places of each block's entries; num_jac / num_hess when
                                                   ///< they belong to a fixed variable
    int num_jac = 0, num_hess = 0, num_jac_eq = 0; ///< num_jac_eq: entries of the equality rows, which come first
    std::vector<int> jac_row, jac_col, hess_row, hess_col;
    std::vector<int> ineq_ptr; ///< inequality row i: entries ineq_ptr[i] .. ineq_ptr[i + 1]

    std::vector<int> x_lower, x_upper; ///< free variables with a finite lower / upper bound
    std::vector<int> s_lower, s_upper; ///< inequality rows (0 .. num_ineq) with one

    /// Throws std::invalid_argument when the structure or the pattern is inconsistent.
    Model(const Structure &structure, const Problem &pattern);

    /// Why the problem does not fit the structure; empty when it does.
    std::string mismatch(const Problem &p) const;

    int num_bounds() const {
        return static_cast<int>(x_lower.size() + x_upper.size() + s_lower.size() + s_upper.size());
    }

private:
    enum Kind : unsigned char { Free = 0, Lower = 1, Upper = 2, Fixed = 4 };
    std::vector<unsigned char> var_kind_, row_kind_; ///< by the caller's numbers
    static unsigned char kind(double lower, double upper);
    static std::string sizes(const Problem &p, int num_vars, int num_rows, int num_params);
};

} // namespace smf::batch
