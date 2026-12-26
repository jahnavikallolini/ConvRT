#pragma once
// Internal helper shared by Conv and MaxPool: sliding-window parameter checks and output size.
#include <cstdint>

#include "runtime/tensor.h"

namespace convrt::runtime::detail {

struct Window {
    std::int32_t kh, kw, stride_h, stride_w, pad_top, pad_left, pad_bottom, pad_right, dil_h, dil_w;
};

inline Status check_window(const char* op, const Window& w) noexcept {
    if (w.kh < 1 || w.kw < 1) return make_error(StatusCode::InvalidParameter, op, "kernel %dx%d must be >= 1", w.kh, w.kw);
    if (w.stride_h < 1 || w.stride_w < 1) return make_error(StatusCode::InvalidParameter, op, "strides %dx%d must be >= 1", w.stride_h, w.stride_w);
    if (w.dil_h < 1 || w.dil_w < 1) return make_error(StatusCode::InvalidParameter, op, "dilations %dx%d must be >= 1", w.dil_h, w.dil_w);
    if (w.pad_top < 0 || w.pad_left < 0 || w.pad_bottom < 0 || w.pad_right < 0) {
        return make_error(StatusCode::InvalidParameter, op, "padding must be >= 0");
    }
    return {};
}

// floor((in + pad_begin + pad_end - dil*(k-1) - 1) / stride) + 1, rejecting empty or oversized outputs.
inline Status window_out(const char* op, const char* axis, u32 in, std::int32_t pad_begin, std::int32_t pad_end,
                         std::int32_t k, std::int32_t dil, std::int32_t stride, u32& out) noexcept {
    const std::int64_t num = std::int64_t{in} + pad_begin + pad_end - std::int64_t{dil} * (k - 1) - 1;
    if (num < 0) {
        return make_error(StatusCode::ShapeMismatch, op, "dilated kernel is larger than the padded input along %s", axis);
    }
    const std::int64_t o = num / stride + 1;
    if (o > std::int64_t{0xFFFFFFFF}) return make_error(StatusCode::InvalidShape, op, "output size along %s is too large", axis);
    out = static_cast<u32>(o);
    return {};
}

}  // namespace convrt::runtime::detail
