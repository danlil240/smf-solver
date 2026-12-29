#pragma once
// Row positions of the small fronts that the pattern alone decides: where each
// original entry and each row of a child's contribution block goes among the
// analysis' rows of its front. A front keeps those rows in order after the
// columns its children delayed, so with nd of them every position is nd
// higher. Built once per analysis and read by every later factorization of it.

#include "smf/analysis.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace smf {

struct SmallFrontMaps {
  // The contribution block of a supernode, without the columns it delays.
  struct Block {
    std::uint32_t at = 0;  // its rows' positions in the parent front: block_row[at, at + q)
    Int q = -1;            // its order; -1: the parent has no maps
  };
  std::vector<Block> blocks;             // per supernode
  std::vector<std::uint8_t> entry_row;   // per entry of the permuted pattern
  std::vector<std::uint8_t> block_row;
};

// The maps of the fronts of at most `max_rows` (<= 256) rows of `keep`, whose
// permuted lower pattern is (acp, ari). Null when a row of an entry or of a
// child is missing from its front (never with this library's analysis) or the
// maps need 32-bit offsets or more.
std::shared_ptr<const SmallFrontMaps> build_small_front_maps(const AnalysisKeep &keep, const Int *acp,
                                                             const Int *ari, int max_rows);

}  // namespace smf
