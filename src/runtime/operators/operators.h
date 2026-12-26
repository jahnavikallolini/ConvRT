#pragma once
// Reference (scalar, unoptimised) CPU operators for ConvRT. See docs/OPERATORS.md for the semantics.
//
// Conventions shared by all operators
//   * Inputs and outputs are explicit views; the caller supplies (and owns) the output memory and the
//     output view's shape must already equal the operator's result shape (it is checked, never resized).
//   * Attributes are the loader's own types (model::ConvAttrs, ...), so there is a single
//     representation of operator parameters; the operators re-validate them and reject anything the
//     .cvrt v1.0 operator set does not define.
//   * Every function validates all views, shapes and attributes and returns a Status; on failure the
//     output is left untouched. No exceptions, no heap allocation, no global state.
//   * Accumulation is FP32 with a fixed, documented order, so results are bit-reproducible.
//   * Output memory must not overlap any input, except Relu/Add which also allow exact in-place use
//     (output pointer == input pointer); partial overlap is always rejected.
#include "model/cvrt_types.h"
#include "runtime/tensor.h"

namespace convrt::runtime {

// Output shape of Conv for x [N,Cin,H,W] and weights [Cout,Cin,Kh,Kw]:
//   Hout = floor((H + pad_top + pad_bottom - dil_h*(Kh-1) - 1) / stride_h) + 1, same for width.
Status conv_output_shape(const Shape& x, const Shape& w, const model::ConvAttrs& a, Shape& y) noexcept;
// Same formula for pooling; channels are preserved.
Status maxpool_output_shape(const Shape& x, const model::MaxPoolAttrs& a, Shape& y) noexcept;

// Result shapes and attribute/shape checks of the remaining operators, usable without any data (the graph executor
// validates every node with these before running anything). The operators themselves call the same functions.
Status gemm_output_shape(const Shape& a, const Shape& b, const Shape& c, const model::GemmAttrs& attrs, Shape& y) noexcept;
Status reduce_mean_output_shape(const Shape& x, const model::ReduceMeanAttrs& attrs, Shape& y) noexcept;
// Target shape of a Reshape from its attributes (rank 1..4, dims >= 1); the element count is checked against the input
// by reshape().
Status reshape_target_shape(const model::ReshapeAttrs& attrs, Shape& target) noexcept;

// y = cross-correlation(x, w) + bias (ONNX Conv, group = 1). x [N,Cin,H,W], w [Cout,Cin,Kh,Kw], bias [Cout].
Status conv(const TensorView& x, const TensorView& w, const TensorView& bias, const model::ConvAttrs& attrs,
            const MutableTensorView& y) noexcept;

// y[i] = x[i] < 0 ? 0 : x[i]   (NaN propagates, -0 is kept). Shapes must be equal; in-place allowed.
Status relu(const TensorView& x, const MutableTensorView& y) noexcept;

// y[i] = a[i] + b[i]. Shapes must be identical (no broadcasting); in-place allowed.
Status add(const TensorView& a, const TensorView& b, const MutableTensorView& y) noexcept;

// NCHW max pooling, ceil_mode = 0. Padded positions are ignored (equivalent to a -inf border).
Status maxpool(const TensorView& x, const model::MaxPoolAttrs& attrs, const MutableTensorView& y) noexcept;

// y [M,N] = a [M,K] * b [N,K]^T + c [N]   (transA = 0, transB = 1, alpha = beta = 1).
Status gemm(const TensorView& a, const TensorView& b, const TensorView& c, const model::GemmAttrs& attrs,
            const MutableTensorView& y) noexcept;

// Mean over axes [2,3] with keepdims = 1: x [N,C,H,W] -> y [N,C,1,1].
Status reduce_mean(const TensorView& x, const model::ReduceMeanAttrs& attrs, const MutableTensorView& y) noexcept;

// Reshape never copies: `out` is a view of the same data with the target shape.
Status reshape(const TensorView& x, const Shape& target, TensorView& out) noexcept;
Status reshape(const TensorView& x, const model::ReshapeAttrs& attrs, TensorView& out) noexcept;

}  // namespace convrt::runtime
