#pragma once
// Bounds-checked, host-independent little-endian reads and overflow-checked u64 arithmetic.
// File bytes are never reinterpreted through struct/wider-integer pointers.
#include <cstdint>
#include <cstring>

#include "model/load_error.h"

namespace convrt::model {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;

// a + b -> out; false on u64 overflow.
inline bool add_u64(u64 a, u64 b, u64& out) noexcept { out = a + b; return out >= a; }
// a * b -> out; false on u64 overflow.
inline bool mul_u64(u64 a, u64 b, u64& out) noexcept {
    if (a != 0 && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}
inline bool is_aligned(u64 v, u64 alignment) noexcept { return v % alignment == 0; }
// Round up to a multiple of 64 (callers pass values far below overflow range).
inline u64 align_up_64(u64 v) noexcept { return (v + 63) & ~u64{63}; }

// Read-only view of a byte range with checked accessors. Every access verifies [off, off+len)
// against the view size (overflow-safe); a violation is an internal-consistency failure that
// the validators are meant to have ruled out beforehand (defence in depth, never UB).
class ByteView {
public:
    ByteView(const u8* data, u64 size) noexcept : data_(data), size_(size) {}

    u64 size() const noexcept { return size_; }
    const u8* data() const noexcept { return data_; }

    bool contains(u64 off, u64 len) const noexcept {
        u64 end = 0;
        return add_u64(off, len, end) && end <= size_;
    }

    const u8* span(u64 off, u64 len) const {
        if (!contains(off, len)) {
            fail(ErrorCode::Corrupt, "BOUNDS", "file", "read of " + std::to_string(len) + " bytes at offset " +
                                                           std::to_string(off) + " is outside the file");
        }
        return data_ + off;
    }

    u16 u16_at(u64 off) const {
        const u8* p = span(off, 2);
        return static_cast<u16>(p[0] | (p[1] << 8));
    }
    u32 u32_at(u64 off) const {
        const u8* p = span(off, 4);
        return static_cast<u32>(p[0]) | (static_cast<u32>(p[1]) << 8) | (static_cast<u32>(p[2]) << 16) |
               (static_cast<u32>(p[3]) << 24);
    }
    u64 u64_at(u64 off) const {
        return static_cast<u64>(u32_at(off)) | (static_cast<u64>(u32_at(off + 4)) << 32);
    }
    i32 i32_at(u64 off) const { return static_cast<i32>(u32_at(off)); }
    float f32_at(u64 off) const {
        const u32 bits = u32_at(off);
        float f;
        std::memcpy(&f, &bits, sizeof f);
        return f;
    }

private:
    const u8* data_;
    u64 size_;
};

inline u32 float_bits(float f) noexcept {
    u32 b;
    std::memcpy(&b, &f, sizeof b);
    return b;
}

}  // namespace convrt::model
