#pragma once
// Move-only RAII owner of a 64-byte-aligned heap block (portable MSVC/standard allocation).
#include <cstddef>
#include <cstdint>

namespace convrt::model {

class AlignedBuffer {
public:
    static constexpr std::size_t kAlignment = 64;

    AlignedBuffer() noexcept = default;
    ~AlignedBuffer() { release(); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& o) noexcept : data_(o.data_), size_(o.size_) { o.data_ = nullptr; o.size_ = 0; }
    AlignedBuffer& operator=(AlignedBuffer&& o) noexcept {
        if (this != &o) {
            release();
            data_ = o.data_; size_ = o.size_;
            o.data_ = nullptr; o.size_ = 0;
        }
        return *this;
    }

    // Allocates `bytes` (at least one 64-byte block is reserved). The first `bytes` bytes are
    // uninitialised; the rounding tail up to the next multiple of 64 is zeroed.
    // Returns an empty buffer (data() == nullptr) if the size overflows or allocation fails; never throws.
    static AlignedBuffer allocate(std::size_t bytes) noexcept;

    std::uint8_t* data() noexcept { return data_; }
    const std::uint8_t* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }  // requested size
    bool empty() const noexcept { return data_ == nullptr; }

private:
    void release() noexcept;
    std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
};

}  // namespace convrt::model
