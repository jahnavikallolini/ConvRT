#pragma once
// MaxPool kernels beyond the original maxpool() (Phase 10). The original in maxpool.cpp is the reference and is unchanged.
//
// All kernels have exactly the original semantics, bit for bit, for every input:
//   * a window's maximum is taken in (kh, kw) scan order with `v > best`, starting from -infinity;
//   * NaN never compares greater, so NaN inputs are ignored, and a window with no valid finite-or-infinite element yields -inf;
//   * for equal values (+0 against -0) the first one scanned wins;
//   * padding positions are skipped, so a window lying completely in the padding yields -inf.
// Same validation, same error codes and messages, same aliasing rule (the output may not overlap the input), output untouched on failure.
#include "model/cvrt_types.h"
#include "runtime/tensor.h"

namespace convrt::runtime {

enum class MaxPoolKernel : std::uint8_t { Reference = 0, Optimised = 1, Avx2 = 2 };
const char* to_string(MaxPoolKernel k) noexcept;

// Portable C++17: the output row is the accumulator and each valid (kh, kw) tap is one pass over the output columns (kw = 2 and 3 are
// fused into a single pass). No allocation, no extra memory.
Status maxpool_optimised(const TensorView& x, const model::MaxPoolAttrs& attrs, const MutableTensorView& y) noexcept;

// AVX2 (one translation unit compiled with /arch:AVX2). Returns StatusCode::Unsupported, before executing any AVX2 instruction, when the
// CPU or the OS does not support AVX2 and YMM state. Horizontal stride 1 and 2 are vectorised; other strides use the portable kernel.
Status maxpool_avx2(const TensorView& x, const model::MaxPoolAttrs& attrs, const MutableTensorView& y) noexcept;

// Dispatch by kernel; Reference calls the original maxpool().
Status maxpool_run(MaxPoolKernel kernel, const TensorView& x, const model::MaxPoolAttrs& attrs, const MutableTensorView& y) noexcept;

}  // namespace convrt::runtime
