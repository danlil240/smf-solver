// See small_front_maps.hpp.

#include "small_front_maps.hpp"

#include <limits>
#include <span>

namespace smf {

std::shared_ptr<const SmallFrontMaps> build_small_front_maps(const AnalysisKeep &keep, const Int *acp,
                                                             const Int *ari, int max_rows) {
  const std::size_t ns = keep.supernodes.size();
  const auto small = [&](std::size_t s) {
    return static_cast<int>(keep.front_rows(static_cast<Int>(s)).size()) <= max_rows;
  };
  // The rows a block passes to its parent: its front rows after its pivots.
  const auto block_rows = [&](Int c) {
    return keep.front_rows(c).subspan(
        static_cast<std::size_t>(keep.supernodes[static_cast<std::size_t>(c)].width()));
  };
  auto maps = std::make_shared<SmallFrontMaps>();
  maps->blocks.resize(ns);
  std::size_t total = 0;
  for (std::size_t c = 0; c < ns; ++c) {
    const Int parent = keep.supernodes[c].parent;
    if (parent < 0 || !small(static_cast<std::size_t>(parent))) continue;
    maps->blocks[c].at = static_cast<std::uint32_t>(total);
    maps->blocks[c].q = static_cast<Int>(block_rows(static_cast<Int>(c)).size());
    total += static_cast<std::size_t>(maps->blocks[c].q);
  }
  if (total > std::numeric_limits<std::uint32_t>::max()) return nullptr;
  maps->block_row.resize(total);
  maps->entry_row.resize(static_cast<std::size_t>(acp[keep.n]));
  std::vector<Int> pos(static_cast<std::size_t>(keep.n), -1);
  for (std::size_t s = 0; s < ns; ++s) {
    if (!small(s)) continue;
    const std::span<const Int> rows = keep.front_rows(static_cast<Int>(s));
    const Supernode &sn = keep.supernodes[s];
    for (std::size_t t = 0; t < rows.size(); ++t) pos[static_cast<std::size_t>(rows[t])] = static_cast<Int>(t);
    bool ok = true;
    for (Int j = sn.col_start; j < sn.col_end; ++j) {
      ok = ok && pos[static_cast<std::size_t>(j)] == j - sn.col_start;
      for (Int k = acp[j]; k < acp[j + 1]; ++k) {
        const Int at = pos[static_cast<std::size_t>(ari[k])];
        ok = ok && at >= 0;
        maps->entry_row[static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(at);
      }
    }
    for (const Int c : keep.children(static_cast<Int>(s))) {
      const SmallFrontMaps::Block &b = maps->blocks[static_cast<std::size_t>(c)];
      const std::span<const Int> cr = block_rows(c);
      Int prev = -1;
      for (std::size_t t = 0; t < cr.size(); ++t) {
        const Int at = pos[static_cast<std::size_t>(cr[t])];
        ok = ok && at > prev;
        prev = at;
        maps->block_row[b.at + t] = static_cast<std::uint8_t>(at);
      }
    }
    if (!ok) return nullptr;
    for (const Int r : rows) pos[static_cast<std::size_t>(r)] = -1;
  }
  return maps;
}

}  // namespace smf
