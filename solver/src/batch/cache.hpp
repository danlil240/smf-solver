#pragma once
#include <cstddef>
#include <span>

namespace smf::batch {

/// Bytes of last-level cache that each of `threads` busy threads of this process can count on; 0 when that is unknown.
std::size_t cache_per_thread(int threads);

/// The fastest of the `available` numbers of lanes (ascending) when each needs `bytes_per_lane` in every round and the
/// thread has `cache` bytes (0: unknown). More lanes than fit are slower, because the factor then comes from memory.
/// How much they may need depends on what they gain: 2 lanes do nearly twice the work of one and pay until they need
/// about twice the cache, 8 gain the least over 4 and have to leave a quarter of it free.
int choose_lanes(std::span<const int> available, std::size_t bytes_per_lane, std::size_t cache);

} // namespace smf::batch
