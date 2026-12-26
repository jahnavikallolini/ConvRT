#include <limits>

#include "runtime/operators/operators.h"
#include "runtime/operators/window.h"

namespace convrt::runtime {

using model::MaxPoolAttrs;

namespace {
Status check_attrs(const MaxPoolAttrs& a) noexcept {
    if (a.ceil_mode != 0) return make_error(StatusCode::Unsupported, "MaxPool", "ceil_mode = %d is not supported (only 0)", a.ceil_mode);
    return detail::check_window("MaxPool", {a.kh, a.kw, a.stride_h, a.stride_w, a.pad_top, a.pad_left, a.pad_bottom, a.pad_right, a.dil_h, a.dil_w});
}
}  // namespace

Status maxpool_output_shape(const Shape& x, const MaxPoolAttrs& a, Shape& y) noexcept {
    static const char* op = "MaxPool";
    Status st = validate_shape(x, op);
    if (!st.ok()) return st;
    if (x.rank != 4) return make_error(StatusCode::InvalidShape, op, "input %s must be rank 4", describe(x).text);
    st = check_attrs(a);
    if (!st.ok()) return st;
    u32 oh = 0, ow = 0;
    st = detail::window_out(op, "height", x.dims[2], a.pad_top, a.pad_bottom, a.kh, a.dil_h, a.stride_h, oh);
    if (!st.ok()) return st;
    st = detail::window_out(op, "width", x.dims[3], a.pad_left, a.pad_right, a.kw, a.dil_w, a.stride_w, ow);
    if (!st.ok()) return st;
    return make_shape({x.dims[0], x.dims[1], oh, ow}, y);
}

Status maxpool(const TensorView& x, const MaxPoolAttrs& a, const MutableTensorView& y) noexcept {
    static const char* op = "MaxPool";
    Status st = validate_view(x, op, "input");
    if (!st.ok()) return st;
    st = validate_view(y, op, "output");
    if (!st.ok()) return st;
    Shape expect;
    st = maxpool_output_shape(x.shape, a, expect);
    if (!st.ok()) return st;
    if (y.shape != expect) {
        return make_error(StatusCode::ShapeMismatch, op, "output shape %s, expected %s", describe(y.shape).text, describe(expect).text);
    }
    if (ranges_overlap(y.data, y.count, x.data, x.count)) return make_error(StatusCode::Aliasing, op, "output overlaps the input");

    using i64 = std::int64_t;
    const i64 planes = static_cast<i64>(x.shape.dims[0]) * x.shape.dims[1];
    const i64 H = x.shape.dims[2], W = x.shape.dims[3], Hout = expect.dims[2], Wout = expect.dims[3];
    for (i64 p = 0; p < planes; ++p) {
        const float* in = x.data + p * H * W;
        float* out = y.data + p * Hout * Wout;
        for (i64 oh = 0; oh < Hout; ++oh) {
            for (i64 ow = 0; ow < Wout; ++ow) {
                float best = -std::numeric_limits<float>::infinity();  // a fully padded window yields -inf
                for (i64 kh = 0; kh < a.kh; ++kh) {
                    const i64 ih = oh * a.stride_h - a.pad_top + kh * a.dil_h;
                    if (ih < 0 || ih >= H) continue;
                    for (i64 kw = 0; kw < a.kw; ++kw) {
                        const i64 iw = ow * a.stride_w - a.pad_left + kw * a.dil_w;
                        if (iw < 0 || iw >= W) continue;
                        const float v = in[ih * W + iw];
                        if (v > best) best = v;  // NaN never compares greater, so NaN inputs are ignored
                    }
                }
                out[oh * Wout + ow] = best;
            }
        }
    }
    return {};
}

}  // namespace convrt::runtime
