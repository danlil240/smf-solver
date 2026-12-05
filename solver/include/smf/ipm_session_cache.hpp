#pragma once
#include "smf/csc_matrix.hpp"
#include "smf/ipm_session.hpp"

#include <cstddef>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace smf {

/// The call an IpmSession was analysed for, as its caller describes it.
///
/// The pattern is the caller's own arrays exactly as given (compared in full,
/// not by a hash). The options are encoded by the caller (append_option): every
/// setting the analysis depends on, for the analysis call and for the first
/// factorization, into which a caller without values defers the analysis
/// (with the zero-diagonal signature of its values: zero_diagonal_signature).
struct IpmCacheKey {
    int n = 0;
    std::vector<int> col_ptr; ///< col_ptr[0 .. n]
    std::vector<int> row_idx; ///< row_idx[0 .. col_ptr[n] - col_ptr[0])
    std::string analyse_options;
    std::string factor_options; ///< valid once `factored`
    bool factored = false;
    /// The caller's data derived from the pattern alone (its sorted copy and
    /// entry map), given back with a cached session so that it is not rebuilt.
    CscLower pattern;
    std::vector<int> entry_map;

    /// Whether a call with this pattern and these analysis options is the
    /// call this key describes.
    bool same_call(int n, const int *col_ptr, const int *row_idx, std::string_view analyse_options) const;

    /// The first factorization of a history (after analyse() or restart()):
    /// true when the session's analysis can serve it (a fresh analysis, or one
    /// made under the same factorization options), false when the caller must
    /// analyse again. The key then describes this factorization.
    bool first_factorization(std::string options);
};

/// Analysed IpmSessions kept for later calls with the same IpmCacheKey.
///
/// An application that replans (model predictive control) runs an
/// interior-point solve on one problem structure after another, and each
/// solve analyses the KKT pattern anew. The cache keeps the sessions of
/// finished solves (put()) and hands one to a later analysis of the same call
/// (take()), which IpmSession::restart() then starts afresh, keeping the
/// analysis. Most recently kept first; when more than `max_sessions` are kept
/// or their IpmSession::memory_bytes() exceed `max_bytes`, the least recently
/// kept go. A session larger than `max_bytes` alone is not kept. A taken
/// session belongs to its taker alone: concurrent solves never share one.
/// Thread-safe.
class IpmSessionCache {
public:
    IpmSessionCache(std::size_t max_sessions, std::size_t max_bytes)
        : max_sessions_(max_sessions), max_bytes_(max_bytes) {}
    IpmSessionCache(const IpmSessionCache &) = delete;
    IpmSessionCache &operator=(const IpmSessionCache &) = delete;

    bool enabled() const { return max_sessions_ > 0; }

    struct Taken {
        std::unique_ptr<IpmSession> session; ///< null: none cached for this call
        std::shared_ptr<IpmCacheKey> key;
    };
    /// A kept session analysed for this call, removed from the cache.
    Taken take(int n, const int *col_ptr, const int *row_idx, std::string_view analyse_options);

    /// Keep a session of a finished solve: a complete key (factored) and an
    /// analysis, else it is freed. Its factor and workspaces are freed first.
    void put(std::shared_ptr<IpmCacheKey> key, std::unique_ptr<IpmSession> session);

    std::size_t size() const;
    std::size_t bytes() const;

    /// The cache's size from the environment: SMF_ANALYSIS_CACHE=k keeps k
    /// sessions (0: off), SMF_ANALYSIS_CACHE_MB=m at most m MiB; unset or
    /// invalid values give the defaults.
    static std::size_t sessions_from_environment(std::size_t default_sessions);
    static std::size_t bytes_from_environment(std::size_t default_bytes);

private:
    struct Entry {
        std::shared_ptr<IpmCacheKey> key;
        std::unique_ptr<IpmSession> session;
        std::size_t bytes = 0;
    };
    const std::size_t max_sessions_;
    const std::size_t max_bytes_;
    mutable std::mutex mutex_;
    std::list<Entry> entries_;
    std::size_t bytes_ = 0;
};

/// Default size of the caches of the MA97 plugin and the C interface.
inline constexpr std::size_t kIpmCacheSessions = 4;
inline constexpr std::size_t kIpmCacheBytes = std::size_t{256} << 20;

/// Appends a value's bytes to an options encoding.
template <class T> void append_option(std::string &s, const T &v) {
    static_assert(std::is_trivially_copyable_v<T>);
    char b[sizeof(T)];
    std::memcpy(b, &v, sizeof(T));
    s.append(b, sizeof(T));
}

/// One bit per column of a lower CSC matrix: its diagonal entry is missing
/// or exactly zero (what the analysis reads to recognise a saddle point
/// matrix). Duplicate diagonal entries are summed.
std::string zero_diagonal_signature(const CscLower &a);

} // namespace smf
