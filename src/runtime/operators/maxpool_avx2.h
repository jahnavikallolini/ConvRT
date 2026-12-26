#pragma once
// Internal interface of the AVX2 MaxPool translation unit. Call only after avx2_supported() returned true.
#include <cstdint>

namespace convrt::runtime::avx2 {

// True for the horizontal strides the AVX2 kernel vectorises (1 and 2).
bool maxpool_supports_stride(std::int32_t stride_w) noexcept;

// Inputs are already validated: planes = N*C, input planes are H x W, output planes Hout x Wout, window and padding attributes as in
// MaxPoolAttrs (ceil_mode 0). x and y do not overlap.
void maxpool_planes(const float* x, float* y, std::int64_t planes, std::int64_t H, std::int64_t W, std::int64_t Hout, std::int64_t Wout, std::int32_t kh,
                    std::int32_t kw, std::int32_t stride_h, std::int32_t stride_w, std::int32_t pad_top, std::int32_t pad_left, std::int32_t dil_h,
                    std::int32_t dil_w) noexcept;

}  // namespace convrt::runtime::avx2
