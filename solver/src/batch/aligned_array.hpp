#pragma once
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <utility>

namespace smf::batch {

/// Doubles on a 64-byte boundary, zero at first. Its size is rounded up to whole cache lines.
class AlignedArray {
public:
    AlignedArray() = default;
    explicit AlignedArray(std::size_t n) { allocate(n); }

    void allocate(std::size_t n) {
        size_ = n;
        const std::size_t room = (std::max<std::size_t>(n, 1) + 7) / 8 * 8;
        data_.reset(static_cast<double *>(::operator new(room * sizeof(double), std::align_val_t{64})));
        std::memset(data_.get(), 0, room * sizeof(double));
    }
    double *data() const noexcept { return data_.get(); }
    std::size_t size() const noexcept { return size_; }
    void swap(AlignedArray &o) noexcept {
        std::swap(data_, o.data_);
        std::swap(size_, o.size_);
    }

private:
    struct Free {
        void operator()(double *p) const noexcept { ::operator delete(p, std::align_val_t{64}); }
    };
    std::unique_ptr<double, Free> data_;
    std::size_t size_ = 0;
};

} // namespace smf::batch
