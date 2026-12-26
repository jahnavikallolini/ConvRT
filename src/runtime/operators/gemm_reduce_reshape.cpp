#include "runtime/operators/operators.h"

namespace convrt::runtime {

using model::GemmAttrs;
using model::ReduceMeanAttrs;
using model::ReshapeAttrs;

Status gemm_output_shape(const Shape& a, const Shape& b, const Shape& c, const GemmAttrs& at, Shape& y) noexcept {
    static const char* op = "Gemm";
    if (at.trans_a != 0 || at.trans_b != 1) {
        return make_error(StatusCode::Unsupported, op, "transA = %d, transB = %d (only transA 0, transB 1 are supported)", at.trans_a, at.trans_b);
    }
    if (at.alpha != 1.0f || at.beta != 1.0f) {
        return make_error(StatusCode::Unsupported, op, "alpha = %g, beta = %g (only 1 and 1 are supported)", static_cast<double>(at.alpha), static_cast<double>(at.beta));
    }
    if (a.rank != 2 || b.rank != 2) {
        return make_error(StatusCode::InvalidShape, op, "A %s and B %s must be rank 2", describe(a).text, describe(b).text);
    }
    const u32 M = a.dims[0], K = a.dims[1], N = b.dims[0];
    if (b.dims[1] != K) {
        return make_error(StatusCode::ShapeMismatch, op, "A %s and B %s disagree on K (B is stored [N,K])", describe(a).text, describe(b).text);
    }
    if (c.rank != 1 || c.dims[0] != N) {
        return make_error(StatusCode::ShapeMismatch, op, "bias %s must be [%u]", describe(c).text, N);
    }
    y = shape_of({M, N});
    return {};
}

Status gemm(const TensorView& a, const TensorView& b, const TensorView& c, const GemmAttrs& at,
            const MutableTensorView& y) noexcept {
    static const char* op = "Gemm";
    Status st = validate_view(a, op, "input A");
    if (!st.ok()) return st;
    st = validate_view(b, op, "weights B");
    if (!st.ok()) return st;
    st = validate_view(c, op, "bias C");
    if (!st.ok()) return st;
    st = validate_view(y, op, "output");
    if (!st.ok()) return st;
    Shape expect;
    st = gemm_output_shape(a.shape, b.shape, c.shape, at, expect);
    if (!st.ok()) return st;
    const u32 M = a.shape.dims[0], K = a.shape.dims[1], N = b.shape.dims[0];
    if (y.shape != expect) {
        return make_error(StatusCode::ShapeMismatch, op, "output shape %s, expected %s", describe(y.shape).text, describe(expect).text);
    }
    if (ranges_overlap(y.data, y.count, a.data, a.count) || ranges_overlap(y.data, y.count, b.data, b.count) ||
        ranges_overlap(y.data, y.count, c.data, c.count)) {
        return make_error(StatusCode::Aliasing, op, "output overlaps an input");
    }
    for (u64 m = 0; m < M; ++m) {
        for (u64 n = 0; n < N; ++n) {
            float acc = 0.0f;  // k ascending, then the bias
            for (u64 k = 0; k < K; ++k) acc += a.data[m * K + k] * b.data[n * K + k];
            y.data[m * N + n] = acc + c.data[n];
        }
    }
    return {};
}

Status reduce_mean_output_shape(const Shape& x, const ReduceMeanAttrs& at, Shape& y) noexcept {
    static const char* op = "ReduceMean";
    if (at.keepdims != 1) return make_error(StatusCode::Unsupported, op, "keepdims = %d (only 1 is supported)", at.keepdims);
    if (at.num_axes != 2 || at.axes[0] != 2 || at.axes[1] != 3) {
        return make_error(StatusCode::Unsupported, op, "only axes [2,3] are supported (num_axes = %d, first axes %d,%d)", at.num_axes, at.axes[0], at.axes[1]);
    }
    if (x.rank != 4) return make_error(StatusCode::InvalidShape, op, "input %s must be rank 4", describe(x).text);
    y = shape_of({x.dims[0], x.dims[1], 1, 1});
    return {};
}

Status reduce_mean(const TensorView& x, const ReduceMeanAttrs& at, const MutableTensorView& y) noexcept {
    static const char* op = "ReduceMean";
    Status st = validate_view(x, op, "input");
    if (!st.ok()) return st;
    st = validate_view(y, op, "output");
    if (!st.ok()) return st;
    Shape expect;
    st = reduce_mean_output_shape(x.shape, at, expect);
    if (!st.ok()) return st;
    if (y.shape != expect) {
        return make_error(StatusCode::ShapeMismatch, op, "output shape %s, expected %s", describe(y.shape).text, describe(expect).text);
    }
    if (ranges_overlap(y.data, y.count, x.data, x.count)) return make_error(StatusCode::Aliasing, op, "output overlaps the input");
    const u64 planes = u64{x.shape.dims[0]} * x.shape.dims[1];
    const u64 hw = u64{x.shape.dims[2]} * x.shape.dims[3];
    const float denom = static_cast<float>(hw);
    for (u64 p = 0; p < planes; ++p) {
        float sum = 0.0f;  // row-major order
        for (u64 i = 0; i < hw; ++i) sum += x.data[p * hw + i];
        y.data[p] = sum / denom;
    }
    return {};
}

Status reshape(const TensorView& x, const Shape& target, TensorView& out) noexcept {
    static const char* op = "Reshape";
    Status st = validate_view(x, op, "input");
    if (!st.ok()) return st;
    st = validate_shape(target, op);
    if (!st.ok()) return st;
    u64 n = 0;
    element_count(target, n);
    if (n != x.count) {
        return make_error(StatusCode::ShapeMismatch, op, "target %s has %llu elements but input %s has %llu", describe(target).text,
                          static_cast<unsigned long long>(n), describe(x.shape).text, static_cast<unsigned long long>(x.count));
    }
    out = TensorView{x.data, target, n};
    return {};
}

Status reshape_target_shape(const ReshapeAttrs& at, Shape& target) noexcept {
    static const char* op = "Reshape";
    if (at.rank < 1 || at.rank > 4) return make_error(StatusCode::InvalidParameter, op, "target rank %d is not in 1..4", at.rank);
    Shape t;
    t.rank = static_cast<u32>(at.rank);
    for (int i = 0; i < at.rank; ++i) {
        const int d = at.dims[static_cast<std::size_t>(i)];
        if (d < 1) return make_error(StatusCode::InvalidParameter, op, "target dimension %d is %d (0 and -1 are not supported)", i, d);
        t.dims[static_cast<std::size_t>(i)] = static_cast<u32>(d);
    }
    const Status st = validate_shape(t, op);
    if (!st.ok()) return st;
    target = t;
    return {};
}

Status reshape(const TensorView& x, const ReshapeAttrs& at, TensorView& out) noexcept {
    Shape target;
    const Status st = reshape_target_shape(at, target);
    if (!st.ok()) return st;
    return reshape(x, target, out);  // validates the input view and the element count
}

}  // namespace convrt::runtime
