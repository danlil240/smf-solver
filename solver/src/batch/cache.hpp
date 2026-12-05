#pragma once
#include <cstddef>
#include <span>

namespace smf::batch {

/// Bytes of last-level cache that each of `threads` busy threads of this process can count on; 0 when that is unknown.
std::size_t cache_per_thread(int threads);

/// The fastest of the `available` numbers of lanes (ascending) when each needs `bytes_per_lane` in every round and the
/// thread has `cache` bytes (0: unknown). More lanes than fit are slower, because the factor then comes from memory. Two
/// are the exception: they do nearly twice the work of one, which pays until they need about twice the cache.
int choose_lanes(std::span<const int> available, std::size_t bytes_per_lane, std::size_t cache);

} // namespace smf::batch
