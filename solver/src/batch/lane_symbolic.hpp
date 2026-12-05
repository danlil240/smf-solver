#pragma once
// The supernodes and the storage of the factor of LaneLdlt (lane_ldlt.hpp), the same for every number of lanes.
#include "smf/scalar_ldlt.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace smf::batch {

/// The lower triangle of a matrix of n rows, by rows. Four rows at a time are as wide as the last one of them.
struct Lower {
    static int width(int i, int n) { return std::min((i & ~3) + 4, n); }
    /// Place of row i. The size is row(n, n).
    static std::size_t row(int i, int n) {
        const auto q = static_cast<std::size_t>(i / 4);
        return 8 * q * (q + 1) + static_cast<std::size_t>(i % 4) * static_cast<std::size_t>(width(i, n));
    }
};

/// Supernodes and storage of L for a pattern that ScalarLdlt has analysed.
struct LaneSymbolic {
    struct Node {
        int first = 0;                    ///< first pivot column
        int pivots = 0, below = 0;        ///< columns, and rows below them
        int rows = 0;                     ///< place in `rows` and `parent_row`
        int entry = 0, entry_end = 0;     ///< entries of the matrix: entry_from[..] -> entry_to[..]
        int child = 0, child_end = 0;     ///< places in `children`
        std::size_t panel = 0, schur = 0; ///< places of the panel and of the Schur complement
        bool leaf = false;                ///< few pivots and no children: L * D is kept instead of the Schur complement
        /// Place of row i of the front in the panel.
        std::size_t row(int i) const {
            return i <= pivots ? Lower::row(i, pivots)
                               : Lower::row(pivots, pivots) +
                                     static_cast<std::size_t>(i - pivots) * static_cast<std::size_t>(pivots);
        }
    };
    int n = 0;
    std::vector<int> perm;       ///< perm[new] = old
    std::vector<Node> nodes;     ///< children before parents
    std::vector<int> rows;       ///< rows below the pivots, ascending
    std::vector<int> parent_row; ///< where each of them is in the parent's front
    std::vector<int> children;
    std::vector<int> entry_from, entry_to;
    std::size_t panel_size = 0, schur_size = 0, largest_panel = 0;

    explicit LaneSymbolic(const ScalarLdlt::Symbolic &scalar);
};

} // namespace smf::batch
