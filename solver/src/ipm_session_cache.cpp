#include "smf/ipm_session_cache.hpp"

#include <cstdlib>
#include <iterator>

namespace smf {

bool IpmCacheKey::same_call(int n2, const int *cp, const int *ri, std::string_view opts) const {
    if (n2 != n || opts != analyse_options || col_ptr.size() != static_cast<std::size_t>(n2) + 1) return false;
    if (std::memcmp(cp, col_ptr.data(), col_ptr.size() * sizeof(int)) != 0) return false;
    return row_idx.empty() || std::memcmp(ri, row_idx.data(), row_idx.size() * sizeof(int)) == 0;
}

bool IpmCacheKey::first_factorization(std::string options) {
    const bool same = !factored || options == factor_options;
    factor_options = std::move(options);
    factored = true;
    return same;
}

IpmSessionCache::Taken IpmSessionCache::take(int n, const int *col_ptr, const int *row_idx,
                                             std::string_view analyse_options) {
    if (!enabled() || n <= 0 || col_ptr == nullptr || row_idx == nullptr) return {};
    const std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (!it->key->same_call(n, col_ptr, row_idx, analyse_options)) continue;
        Taken t{std::move(it->session), std::move(it->key)};
        bytes_ -= it->bytes;
        entries_.erase(it);
        return t;
    }
    return {};
}

void IpmSessionCache::put(std::shared_ptr<IpmCacheKey> key, std::unique_ptr<IpmSession> session) {
    if (!enabled() || !key || !key->factored || !session || session->analysis_keep() == nullptr) return;
    session->restart(Control{});
    session->release_workspaces();
    const std::size_t b = session->memory_bytes() + key->col_ptr.capacity() * sizeof(int) +
                          key->row_idx.capacity() * sizeof(int) + key->pattern.col_ptr.capacity() * sizeof(Int) +
                          key->pattern.row_idx.capacity() * sizeof(Int) + key->entry_map.capacity() * sizeof(int);
    if (b > max_bytes_) return;
    std::list<Entry> evicted; // freed outside the lock
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        entries_.push_front(Entry{std::move(key), std::move(session), b});
        bytes_ += b;
        while (entries_.size() > max_sessions_ || bytes_ > max_bytes_) {
            bytes_ -= entries_.back().bytes;
            evicted.splice(evicted.begin(), entries_, std::prev(entries_.end()));
        }
    }
}

std::size_t IpmSessionCache::size() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return entries_.size();
}

std::size_t IpmSessionCache::bytes() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return bytes_;
}

namespace {
bool read_count(const char *name, long &out) {
    const char *v = std::getenv(name);
    if (v == nullptr || *v == '\0') return false;
    char *end = nullptr;
    const long k = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || k < 0) return false;
    out = k;
    return true;
}
} // namespace

std::size_t IpmSessionCache::sessions_from_environment(std::size_t default_sessions) {
    long k = 0;
    return read_count("SMF_ANALYSIS_CACHE", k) ? static_cast<std::size_t>(k) : default_sessions;
}

std::size_t IpmSessionCache::bytes_from_environment(std::size_t default_bytes) {
    long m = 0;
    return read_count("SMF_ANALYSIS_CACHE_MB", m) ? static_cast<std::size_t>(m) << 20 : default_bytes;
}

std::string zero_diagonal_signature(const CscLower &a) {
    std::string s(static_cast<std::size_t>((a.n + 7) / 8), '\0');
    for (Int j = 0; j < a.n; ++j) {
        double d = 0.0;
        bool any = false;
        for (Int p = a.col_ptr[static_cast<std::size_t>(j)]; p < a.col_ptr[static_cast<std::size_t>(j) + 1]; ++p)
            if (a.row_idx[static_cast<std::size_t>(p)] == j) {
                any = true;
                d += a.values.empty() ? 0.0 : a.values[static_cast<std::size_t>(p)];
            }
        if (!any || d == 0.0) s[static_cast<std::size_t>(j / 8)] |= static_cast<char>(1 << (j % 8));
    }
    return s;
}

} // namespace smf
