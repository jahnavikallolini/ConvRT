#pragma once
// Internal: validation shared by the direct and the im2col convolution so both reject exactly the same inputs.
#include "runtime/operators/operators.h"

namespace convrt::runtime::detail {

// Validates views, shapes, attributes, bias, output shape and output aliasing; writes the expected output shape.
// Nothing is written to y.
Status conv_validate(const TensorView& x, const TensorView& w, const TensorView& bias, const model::ConvAttrs& a,
                     const MutableTensorView& y, Shape& expect) noexcept;

}  // namespace convrt::runtime::detail
