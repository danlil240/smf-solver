#pragma once
#include "batch/lane_symbolic.hpp"
#include "batch/model.hpp"

#include <cstddef>

#include <vector>

namespace smf::batch {

/// The KKT system after elimination of the slacks and of the inequality multipliers:
///
///   [ H + Sx + shift + Jd' w Jd    Jc' ]
///   [ Jc                        -delta ]
///
/// Jc and Jd are the equality and inequality rows of the Jacobian. The shifts make the matrix quasi-definite once the
/// inertia is right, so it needs no pivoting; the solver refines every solution against the system without them.
class CondensedKkt {
public:
    /// Throws std::runtime_error when there is no ordering (smf without AMD).
    explicit CondensedKkt(const Model &m);

    int size() const { return symbolic_.n; }
    const LaneSymbolic &symbolic() const { return symbolic_; }

    /// Entries of the matrix that inequality rows add to.
    std::size_t sums() const { return num_sums_; }

    struct Place {
        int from, to;
    };
    /// Where the sources of each supernode's entries begin: H, equality rows of J, diagonals, sums.
    struct Sources {
        int hess, jac, diag_x, diag_c, sum;
    };
    /// Where the entries of the matrix come from, for add_products() and put_entries() in condensed_kkt_lanes.hpp.
    struct Tables {
        std::vector<int> product;  ///< row by row, the sum that the product of entries a <= b goes to
        std::vector<int> sum_zero; ///< sums without an entry of H
        std::vector<Place> sum_hess, sum_diag;
        std::vector<Sources> sources; ///< one more than there are supernodes
        std::vector<Place> hess, jac, diag_x, diag_c, sum;
    };
    const Tables &tables() const { return tables_; }

private:
    struct Built {
        std::vector<int> hess, jac, diag_x, diag_c, product; ///< places in the pattern
        std::size_t entries = 0;
        ScalarLdlt analysis;
    };
    static Built build(const Model &m);
    explicit CondensedKkt(Built &&b);

    LaneSymbolic symbolic_;
    std::size_t num_sums_ = 0;
    Tables tables_;
};

} // namespace smf::batch
