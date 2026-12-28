#pragma once
// FactorStore: a factor array made of per-thread slices of one reserved
// address range. The tree-parallel engine gives each thread a slice that it
// appends its fronts to, so the factor needs no final gather into one array:
// offsets from data() are final as they are written (Control::factor_in_place).
// The range is reserved, not allocated: only pages a slice grows into are
// committed, so the gaps between slices cost address space only.
//
// A slice that outgrows its share of the range, or a store whose reservation
// failed, keeps going in private heap memory ("detached"); regather() then
// copies every slice into one contiguous range, in slice order (the gather the
// engine always did). Values are never zero-filled: a slice's size() elements
// are what its owner wrote.
//
// T is trivially copyable (double, Int, std::int8_t).

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace smf {

// Reserved address space committed on demand (src/vm_reserve.cpp).
// vm_reserve: nullptr on failure, or when SMF_TEST_STORE_FAIL_RESERVE=1 or
// bytes > SMF_TEST_STORE_MAX_RESERVE (read on every call; test hooks for the
// fallback paths).
void *vm_reserve(std::size_t bytes) noexcept;
// malloc for a slice's private memory: nullptr on failure, or for a block of at
// least SMF_TEST_STORE_FAIL_PRIVATE bytes (tests).
void *private_alloc(std::size_t bytes) noexcept;
bool vm_commit(void *p, std::size_t bytes) noexcept;  // p, bytes: multiples of vm_page()
void vm_decommit(void *p, std::size_t bytes) noexcept;
// Bytes vm_decommit has released since process start (tests, diagnostics).
long long vm_decommit_bytes() noexcept;
void vm_release(void *p, std::size_t bytes) noexcept;
std::size_t vm_granule() noexcept;  // reservation granularity
std::size_t vm_page() noexcept;     // commit granularity

template <class T> class FactorStore;

template <class T> class FactorSlice {
  static_assert(std::is_trivially_copyable_v<T>);

public:
  // Commits grow in chunks of this many bytes (within the slice's share).
  static constexpr std::size_t kCommitChunk = std::size_t{2} << 20;
  // FactorStore::trim keeps what a slice reached in any of its last this many
  // factorizations (reserve_slices .. trim).
  static constexpr int kTrimWindow = 8;

  T *data() noexcept { return base_; }
  const T *data() const noexcept { return base_; }
  std::size_t size() const noexcept { return size_; }
  bool detached() const noexcept { return detached_; }
  // Elements the slice holds without new memory: its committed pages, or its
  // private block. The engine's lanes go by it (the room past a pass's fill).
  std::size_t capacity() const noexcept { return detached_ ? heap_cap_ : std::max(committed_, size_); }

  // size() = n, keeping the first min(n, size()) values. Within the slice's
  // reservation it commits pages; beyond it (or with no reservation) it moves
  // to private heap memory of 2n elements. false: out of memory.
  bool grow(std::size_t n) {
    if (n > peak_) peak_ = n;
    if (n <= size_) {
      size_ = n;
      return true;
    }
    if (!detached_ && n <= cap_) {
      if (n > committed_) {
        const std::size_t page = vm_page();
        std::size_t want = (n * sizeof(T) + kCommitChunk - 1) / kCommitChunk * kCommitChunk;
        want = std::min(want, (cap_ * sizeof(T) + page - 1) / page * page);
        const std::size_t have = committed_ * sizeof(T);
        const std::size_t have_pages = (have + page - 1) / page * page;
        if (want > have_pages &&
            !vm_commit(reinterpret_cast<char *>(base_) + have_pages, want - have_pages))
          return detach(n);
        committed_ = want / sizeof(T);
      }
      size_ = n;
      return true;
    }
    if (detached_ && n <= heap_cap_) {
      size_ = n;
      return true;
    }
    return detach(n);
  }

private:
  friend class FactorStore<T>;

  bool detach(std::size_t n) {
    const std::size_t cap = std::max<std::size_t>(2 * n, 64);
    T *p = static_cast<T *>(private_alloc(cap * sizeof(T)));
    if (p == nullptr) return false;
    if (size_ > 0) std::memcpy(p, base_, size_ * sizeof(T));
    // The rest reads as zeros, as fresh committed pages and std::vector's
    // growth do (the engine assembles fronts into the tail it grew).
    std::memset(static_cast<void *>(p + size_), 0, (cap - size_) * sizeof(T));
    if (detached_) std::free(base_);
    base_ = p;
    heap_cap_ = cap;
    detached_ = true;
    size_ = n;
    return true;
  }
  void free_heap() noexcept {
    if (detached_) std::free(base_);
    base_ = nullptr;
    detached_ = false;
    heap_cap_ = 0;
  }

  T *base_ = nullptr;
  std::size_t size_ = 0;
  std::size_t cap_ = 0;        // elements of this slice's share of the range
  std::size_t committed_ = 0;  // elements committed in the share
  std::size_t peak_ = 0;       // largest size this factorization (the fronts' room past the fill)
  std::size_t recent_[kTrimWindow] = {};  // peaks of the last kTrimWindow trims
  unsigned recent_at_ = 0;
  std::size_t heap_cap_ = 0;   // detached: elements of the private block
  bool detached_ = false;
};

template <class T> class FactorStore {
public:
  FactorStore() = default;
  ~FactorStore() { reset(); }
  FactorStore(const FactorStore &o) { copy_from(o); }
  FactorStore &operator=(const FactorStore &o) {
    if (this != &o) {
      FactorStore tmp(o);
      swap(tmp);
    }
    return *this;
  }
  FactorStore(FactorStore &&o) noexcept { swap(o); }
  FactorStore &operator=(FactorStore &&o) noexcept {
    if (this != &o) {
      reset();
      swap(o);
    }
    return *this;
  }
  void swap(FactorStore &o) noexcept {
    std::swap(base_, o.base_);
    std::swap(range_bytes_, o.range_bytes_);
    std::swap(stride_, o.stride_);
    std::swap(cap_, o.cap_);
    std::swap(full_cap_, o.full_cap_);
    std::swap(full_floor_, o.full_floor_);
    std::swap(requested_, o.requested_);
    std::swap(floor_, o.floor_);
    slices_.swap(o.slices_);
  }

  // `slices` slices of `slice_capacity` elements each, every size() 0. An
  // unchanged layout keeps its reservation and committed pages. false: the
  // reservation failed; the slices then grow in private memory (regather()
  // makes them one array).
  //
  // A slice that outgrew its reservation (delays grew the factor past the
  // prediction) raises the next reservation of the same request to the size
  // it reached plus a quarter, so the next factorizations stay in the range
  // and reuse its committed pages instead of detaching to fresh private
  // memory each time (qcqp1000-2c: 1M entries predicted, 32M realized, +8%
  // factor time). Another request (a new analysis) starts from its own size.
  //
  // `allow_less`: slice_capacity is a generous guess (the engine's: four
  // times the predicted factor), not a need. A range is then taken only if
  // 3/4 of slice_capacity stays free besides, for the contribution blocks and
  // everything else the process allocates. Where the address space is limited
  // (ulimit -v, a batch system's limit) and that fails, smaller shares are
  // tried: the size the slices reached before, if known, then steps of 3/4
  // down to an eighth. Below that (half the predicted factor) the threads
  // with the largest fronts outgrow their share and copy it to private
  // memory with the range still held, which needs more than no range at all.
  bool reserve_slices(int slices, std::size_t slice_capacity, bool allow_less = false) {
    const int k = std::max(1, slices);
    // Outgrowth counts only for the request it happened under: a slice still
    // detached from another analysis says nothing about this one.
    if (slice_capacity == requested_) {
      floor_ = std::max(floor_, outgrown());
    } else {
      floor_ = 0;
      requested_ = slice_capacity;
    }
    slice_capacity = std::max(slice_capacity, floor_);
    // A reduced reservation is kept too, until a slice outgrows it.
    const bool same = slice_capacity == cap_ ||
                      (allow_less && slice_capacity == full_cap_ && floor_ == full_floor_);
    if (base_ != nullptr && k == static_cast<int>(slices_.size()) && same) {
      for (std::size_t t = 0; t < slices_.size(); ++t) {
        auto &s = slices_[t];
        if (s.detached_) {
          s.free_heap();
          s.base_ = base_ + stride_ * t;
        }
        s.size_ = 0;
        s.peak_ = 0;  // trim() keeps what this factorization reaches
      }
      return true;
    }
    reset();
    slices_.assign(static_cast<std::size_t>(k), FactorSlice<T>{});
    const std::size_t spare = allow_less ? slice_capacity / 4 * 3 * sizeof(T) : 0;
    void *p = reserve_range(k, slice_capacity, spare);
    if (p == nullptr && allow_less) {
      if (floor_ > 0 && floor_ < slice_capacity) p = reserve_range(k, floor_, spare);
      for (std::size_t c = slice_capacity / 4 * 3; p == nullptr && c > slice_capacity / 8; c = c / 4 * 3)
        p = reserve_range(k, c, spare);
      full_cap_ = slice_capacity;
      full_floor_ = floor_;
    }
    if (p == nullptr) {
      range_bytes_ = 0;
      for (auto &s : slices_) s.cap_ = 0;  // every grow detaches
      return false;
    }
    base_ = static_cast<T *>(p);
    for (std::size_t t = 0; t < slices_.size(); ++t) {
      slices_[t].base_ = base_ + stride_ * t;
      slices_[t].cap_ = cap_;
    }
    return true;
  }

  int slices() const noexcept { return static_cast<int>(slices_.size()); }
  FactorSlice<T> &slice(int t) { return slices_[static_cast<std::size_t>(t)]; }
  const FactorSlice<T> &slice(int t) const { return slices_[static_cast<std::size_t>(t)]; }
  // Elements from data(); meaningful while the slice is attached.
  std::size_t slice_offset(int t) const noexcept { return stride_ * static_cast<std::size_t>(t); }
  bool all_attached() const noexcept {
    if (base_ == nullptr) return slices_.size() <= 1 && (slices_.empty() || !slices_[0].detached_ ||
                                                         slices_[0].size_ == 0);
    return std::none_of(slices_.begin(), slices_.end(), [](const auto &s) { return s.detached_; });
  }

  // One contiguous slice holding every slice's values in slice order. Out of
  // memory: std::bad_alloc, the slices unchanged.
  void regather() {
    const std::size_t total = used();
    const std::size_t requested = requested_;
    const std::size_t floor = std::max(floor_, outgrown());
    FactorStore out;
    if (!out.reserve_slices(1, total)) { /* private memory: still one slice */ }
    grow_or_throw(out.slices_[0], total);
    std::size_t at = 0;
    for (const auto &s : slices_) {
      if (s.size_ > 0) std::memcpy(out.slice(0).data() + at, s.base_, s.size_ * sizeof(T));
      at += s.size_;
    }
    swap(out);
    requested_ = requested;  // the realized size outlives the one-array copy
    floor_ = floor;
  }

  // The base offsets count from: the range's start, except for a one-slice
  // store (or one without a range), whose slice may have moved to private
  // memory: then the slice's own data.
  T *data() noexcept {
    if (slices_.empty()) return base_;
    return (base_ == nullptr || slices_.size() == 1) ? slices_[0].base_ : base_;
  }
  const T *data() const noexcept {
    if (slices_.empty()) return base_;
    return (base_ == nullptr || slices_.size() == 1) ? slices_[0].base_ : base_;
  }
  // Extent: one past the highest used element, from data().
  std::size_t size() const noexcept {
    std::size_t e = 0;
    for (std::size_t t = 0; t < slices_.size(); ++t)
      if (slices_[t].size_ > 0)
        e = std::max(e, (base_ != nullptr && !slices_[t].detached_ ? stride_ * t : 0) + slices_[t].size_);
    return e;
  }
  std::size_t used() const noexcept {
    std::size_t u = 0;
    for (const auto &s : slices_) u += s.size_;
    return u;
  }
  bool empty() const noexcept { return used() == 0; }
  void clear() noexcept {
    for (auto &s : slices_) s.size_ = 0;
  }
  // One slice of n copies of v (the paths that build the factor in one piece).
  void assign(std::size_t n, const T &v) {
    if (!(base_ != nullptr && slices_.size() == 1 && cap_ >= n)) reserve_slices(1, n);
    else slices_[0].size_ = 0;
    grow_or_throw(slices_[0], n);
    std::fill(slices_[0].base_, slices_[0].base_ + n, v);
  }
  template <class F> void for_each_used(F &&f) const {
    for (const auto &s : slices_)
      if (s.size_ > 0) f(static_cast<const T *>(s.base_), s.size_);
  }
  // Per attached slice: committed memory beyond its use by more than
  // max(use / 4, 16 MiB) is released down to the use (rounded up to a chunk).
  // The use is the largest size the slice reached in any of its last
  // kTrimWindow factorizations (the room its fronts assembled in past the
  // fill included): the engine's lanes move a large front between slices
  // from one factorization to the next, and releasing its room made the next
  // factorization fault every page of it in again (acopf_grid_160, 8T: ~2 ms).
  void trim() noexcept {
    const std::size_t page = vm_page();
    for (auto &s : slices_) {
      s.recent_[s.recent_at_++ % FactorSlice<T>::kTrimWindow] = std::max(s.peak_, s.size_);
      s.peak_ = s.size_;
      std::size_t peak = 0;
      for (const std::size_t r : s.recent_) peak = std::max(peak, r);
      if (s.detached_ || base_ == nullptr) continue;
      const std::size_t used_b = peak * sizeof(T);
      const std::size_t comm_b = s.committed_ * sizeof(T);
      if (comm_b <= used_b || comm_b - used_b <= std::max(used_b / 4, std::size_t{16} << 20)) continue;
      std::size_t keep = (used_b + FactorSlice<T>::kCommitChunk - 1) / FactorSlice<T>::kCommitChunk *
                         FactorSlice<T>::kCommitChunk;
      keep = (keep + page - 1) / page * page;
      const std::size_t comm_pages = (comm_b + page - 1) / page * page;
      if (keep >= comm_pages) continue;
      vm_decommit(reinterpret_cast<char *>(s.base_) + keep, comm_pages - keep);
      s.committed_ = keep / sizeof(T);
    }
  }
  // Vector-style use of a one-slice store (the paths that build the factor in
  // one piece, and tests). Each acts on slice 0, creating it when there is
  // none; a store left with one slice per thread (an in-place factorization)
  // is first made one slice holding its values in slice order, so data()
  // follows slice 0 wherever it grows. resize() never zero-fills.
  T *begin() noexcept { return data(); }
  T *end() noexcept { return data() + size(); }
  const T *begin() const noexcept { return data(); }
  const T *end() const noexcept { return data() + size(); }
  T &operator[](std::size_t i) noexcept { return data()[i]; }
  const T &operator[](std::size_t i) const noexcept { return data()[i]; }
  void reserve(std::size_t n) {
    one_slice();
    if (slices_.empty() || (slices_.size() == 1 && slices_[0].size_ == 0 && !slices_[0].detached_ &&
                            (base_ == nullptr || cap_ < n)))
      reserve_slices(1, n);
  }
  void resize(std::size_t n) {
    one_slice();
    if (slices_.empty()) reserve_slices(1, n);
    grow_or_throw(slices_[0], n);
  }
  void push_back(const T &v) {
    one_slice();
    if (slices_.empty()) reserve_slices(1, 0);
    FactorSlice<T> &s = slices_[0];
    const std::size_t n = s.size_;
    grow_or_throw(s, n + 1);
    s.base_[n] = v;
  }
  template <class It> void insert(const T *pos, It first, It last) {
    (void)pos;  // appends: the only use (pos == end())
    one_slice();
    if (slices_.empty()) reserve_slices(1, 0);
    FactorSlice<T> &s = slices_[0];
    const std::size_t n = s.size_;
    const std::size_t k = static_cast<std::size_t>(std::distance(first, last));
    grow_or_throw(s, n + k);
    std::copy(first, last, s.base_ + n);
  }
  // One slice holding exactly these values (hand-built factors in tests).
  FactorStore &operator=(std::initializer_list<T> v) { return set(v.begin(), v.end()); }
  FactorStore &operator=(const std::vector<T> &v) { return set(v.data(), v.data() + v.size()); }

  // The values as one array: the used slices in slice order (what the engine's
  // gather produced). For comparisons and copies in tests and tools.
  operator std::vector<T>() const {
    std::vector<T> v;
    v.reserve(used());
    for_each_used([&v](const T *p, std::size_t n) { v.insert(v.end(), p, p + n); });
    return v;
  }
  friend bool operator==(const FactorStore &a, const FactorStore &b) {
    return static_cast<std::vector<T>>(a) == static_cast<std::vector<T>>(b);
  }
  friend bool operator==(const FactorStore &a, const std::vector<T> &b) {
    return static_cast<std::vector<T>>(a) == b;
  }

  // Elements slice 0 holds without new memory (committed or private).
  std::size_t capacity() const noexcept {
    if (slices_.empty()) return 0;
    const auto &s = slices_[0];
    return s.detached_ ? s.heap_cap_ : std::max(s.committed_, s.size_);
  }

  // Committed bytes of the range plus private blocks (the trim rule, tests).
  std::size_t committed_bytes() const noexcept {
    std::size_t b = 0;
    for (const auto &s : slices_) b += s.detached_ ? s.heap_cap_ * sizeof(T) : s.committed_ * sizeof(T);
    return b;
  }

private:
  // Reserves k shares of `capacity` elements and sets the layout for them
  // (also on failure: nullptr), only if `spare` bytes more are free.
  void *reserve_range(int k, std::size_t capacity, std::size_t spare) noexcept {
    const std::size_t g = vm_granule();
    const std::size_t share = (std::max<std::size_t>(capacity, 1) * sizeof(T) + g - 1) / g * g;
    cap_ = capacity;
    stride_ = share / sizeof(T);
    range_bytes_ = share * static_cast<std::size_t>(k);
    if (spare > 0) {
      void *const probe = vm_reserve(range_bytes_ + spare);
      if (probe == nullptr) return nullptr;
      vm_release(probe, range_bytes_ + spare);
    }
    return vm_reserve(range_bytes_);
  }
  // Reservation floor from slices that outgrew theirs: the largest size such
  // a slice reached this factorization (or in its trim window), plus a quarter.
  std::size_t outgrown() const noexcept {
    std::size_t n = 0;
    for (const auto &s : slices_) {
      if (!s.detached_) continue;
      n = std::max({n, s.peak_, s.size_});
      for (const std::size_t r : s.recent_) n = std::max(n, r);
    }
    return n == 0 ? 0 : n + n / 4;
  }
  static void grow_or_throw(FactorSlice<T> &s, std::size_t n) {
    if (!s.grow(n)) throw std::bad_alloc();
  }
  void one_slice() {
    if (slices_.size() > 1) regather();
  }
  FactorStore &set(const T *first, const T *last) {
    const std::size_t n = static_cast<std::size_t>(last - first);
    reserve_slices(1, n);
    grow_or_throw(slices_[0], n);
    if (n > 0) std::memcpy(slices_[0].base_, first, n * sizeof(T));
    return *this;
  }
  void reset() noexcept {
    for (auto &s : slices_) s.free_heap();
    slices_.clear();
    if (base_ != nullptr) vm_release(base_, range_bytes_);
    base_ = nullptr;
    range_bytes_ = 0;
    stride_ = 0;
    cap_ = 0;
    full_cap_ = 0;
    full_floor_ = 0;
  }
  void copy_from(const FactorStore &o) {
    if (o.slices_.empty()) return;
    if (o.base_ != nullptr && reserve_slices(o.slices(), o.cap_)) {
      for (std::size_t t = 0; t < o.slices_.size(); ++t) {
        const auto &src = o.slices_[t];
        if (src.detached_) {  // keep it private: its offset is not the range's
          slices_[t].cap_ = 0;
        }
        if (!slices_[t].grow(src.size_)) {
          reset();  // a copy constructor that throws runs no destructor
          throw std::bad_alloc();
        }
        if (src.size_ > 0) std::memcpy(slices_[t].base_, src.base_, src.size_ * sizeof(T));
      }
      requested_ = o.requested_;
      floor_ = o.floor_;
      return;
    }
    // No range for the copy (or none in the source): one private block of
    // the source's extent, every attached slice at its original offset from
    // data() (the factor's offsets were taken there; the gaps read as zeros).
    slices_.assign(1, FactorSlice<T>{});
    const std::size_t extent = o.size();
    grow_or_throw(slices_[0], extent);
    for (std::size_t t = 0; t < o.slices_.size(); ++t) {
      const auto &src = o.slices_[t];
      if (src.size_ == 0) continue;
      const std::size_t at = (o.base_ != nullptr && !src.detached_) ? o.stride_ * t : 0;
      std::memcpy(slices_[0].base_ + at, src.base_, src.size_ * sizeof(T));
    }
    requested_ = o.requested_;
    floor_ = o.floor_;
  }

  T *base_ = nullptr;
  std::size_t range_bytes_ = 0;
  std::size_t stride_ = 0;  // elements between slice starts
  std::size_t cap_ = 0;     // elements per slice (as reserved)
  std::size_t full_cap_ = 0;    // the capacity refused, if the range is a reduced one
  std::size_t full_floor_ = 0;  // and floor_ then
  std::size_t requested_ = 0;  // slice capacity last asked of reserve_slices
  std::size_t floor_ = 0;      // realized-size floor for that request (outgrown())
  std::vector<FactorSlice<T>> slices_;
};

} // namespace smf
