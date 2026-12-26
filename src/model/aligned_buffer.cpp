#include "model/aligned_buffer.h"

#include <cstdlib>
#include <cstring>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace convrt::model {

AlignedBuffer AlignedBuffer::allocate(std::size_t bytes) noexcept {
    constexpr std::size_t a = kAlignment;
    if (bytes > SIZE_MAX - (a - 1)) return {};
    std::size_t rounded = (bytes + a - 1) / a * a;
    if (rounded == 0) rounded = a;
#ifdef _MSC_VER
    void* p = _aligned_malloc(rounded, a);
#else
    void* p = std::aligned_alloc(a, rounded);  // size is a multiple of the alignment
#endif
    if (p == nullptr) return {};
    AlignedBuffer b;
    b.data_ = static_cast<std::uint8_t*>(p);
    b.size_ = bytes;
    std::memset(b.data_ + bytes, 0, rounded - bytes);
    return b;
}

void AlignedBuffer::release() noexcept {
    if (data_ != nullptr) {
#ifdef _MSC_VER
        _aligned_free(data_);
#else
        std::free(data_);
#endif
    }
    data_ = nullptr;
    size_ = 0;
}

}  // namespace convrt::model
