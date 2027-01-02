#pragma once
#include "smf/csc_matrix.hpp"
#include "smf/types.hpp"
#include <vector>

namespace smf {

/// Columns are eliminated early while no column of their elimination subtree
/// has a larger count than this (diagonal included). On 27 KKT matrices 6, 8
/// and 12 gave the same flops on average; the larger the value, the smaller
/// the core and the cheaper its dissection.
inline constexpr Int kCoreMaxCount = 8;

/// Times in ns at one thread, fitted to KKT matrices: a factorization with its
/// solve by squared column counts, factor entries and rows (34 matrices, 0.3 to
/// 1.7 of the measured time), and order_core by rows, core vertices and core
/// adjacency (16 matrices, the dissection 0.5 to 1.25). METIS' time goes with
/// the vertices.
inline constexpr double kStepNsPerFlop = 1.0 / 80.0;
inline constexpr double kStepNsPerEntry = 4.0;
inline constexpr double kStepNsPerRow = 150.0;
inline constexpr double kCoreNsPerRow = 150.0;
inline constexpr double kCoreNsPerVertex = 2400.0;
inline constexpr double kCoreNsPerEdge = 20.0;

struct CoreOrdering {
    double flops_before = 0.0; ///< squared column counts of the given order
    double flops = 0.0;        ///< and of `perm`
    double cost = 0.0;         ///< order_core's time, in factorizations with the given order, both at one thread
    std::vector<Int> perm;     ///< perm[new] = old; empty when the core was not dissected
};

/// Nested dissection of what an elimination order leaves after its cheap
/// columns. Most vertices of a KKT matrix's graph have a few neighbours, and a
/// minimum degree order eliminates them (nearly) without fill, while nested
/// dissection spends most of its time on them. The columns whose whole subtree
/// has small counts (kCoreMaxCount) keep their place at the front; the graph
/// that is left, with the fill among their neighbours, is the core, which
/// parallel_nd_order orders.
///
/// A: cleaned lower CSC. perm: the order to start from, perm[new] = old. The
/// core is dissected only when its cost is at most max_cost.
/// Returns false (out.perm empty) when it was not: too large, empty, or METIS
/// missing or failing. The result does not depend on num_threads.
bool order_core(const CscLower& A, const std::vector<Int>& perm, double max_cost, int num_threads,
                CoreOrdering& out);

} // namespace smf
