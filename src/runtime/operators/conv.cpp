#include "runtime/operators/conv_common.h"
#include "runtime/operators/operators.h"
#include "runtime/operators/window.h"

namespace convrt::runtime {

using model::ConvAttrs;

Status conv_output_shape(const Shape& x, const Shape& w, const ConvAttrs& a, Shape& y) noexcept {
    static const char* op = "Conv";
    Status st = validate_shape(x, op);
    if (!st.ok()) return st;
    st = validate_shape(w, op);
    if (!st.ok()) return st;
    if (x.rank != 4 || w.rank != 4) return make_error(StatusCode::InvalidShape, op, "input %s and weights %s must be rank 4", describe(x).text, describe(w).text);
    if (a.group != 1) return make_error(StatusCode::Unsupported, op, "group = %d is not supported (only 1)", a.group);
    const detail::Window win{a.kh, a.kw, a.stride_h, a.stride_w, a.pad_top, a.pad_left, a.pad_bottom, a.pad_right, a.dil_h, a.dil_w};
    st = detail::check_window(op, win);
    if (!st.ok()) return st;
    if (w.dims[2] != static_cast<u32>(a.kh) || w.dims[3] != static_cast<u32>(a.kw)) {
        return make_error(StatusCode::ShapeMismatch, op, "weights %s do not match kernel %dx%d", describe(w).text, a.kh, a.kw);
    }
    if (w.dims[1] != x.dims[1]) {
        return make_error(StatusCode::ShapeMismatch, op, "weights %s expect %u input channels but input %s has %u", describe(w).text, w.dims[1], describe(x).text, x.dims[1]);
    }
    u32 oh = 0, ow = 0;
    st = detail::window_out(op, "height", x.dims[2], a.pad_top, a.pad_bottom, a.kh, a.dil_h, a.stride_h, oh);
    if (!st.ok()) return st;
    st = detail::window_out(op, "width", x.dims[3], a.pad_left, a.pad_right, a.kw, a.dil_w, a.stride_w, ow);
    if (!st.ok()) return st;
    return make_shape({x.dims[0], w.dims[0], oh, ow}, y);
}

namespace detail {

// Everything conv() checks before it writes: views, shapes, attributes, bias, output shape, aliasing.
Status conv_validate(const TensorView& x, const TensorView& w, const TensorView& bias, const ConvAttrs& a,
                     const MutableTensorView& y, Shape& expect) noexcept {
    static const char* op = "Conv";
    Status st = validate_view(x, op, "input");
    if (!st.ok()) return st;
    st = validate_view(w, op, "weights");
    if (!st.ok()) return st;
    st = validate_view(bias, op, "bias");
    if (!st.ok()) return st;
    st = validate_view(y, op, "output");
    if (!st.ok()) return st;

    st = conv_output_shape(x.shape, w.shape, a, expect);
    if (!st.ok()) return st;
    if (bias.shape.rank != 1 || bias.shape.dims[0] != w.shape.dims[0]) {
        return make_error(StatusCode::ShapeMismatch, op, "bias %s must be [%u]", describe(bias.shape).text, w.shape.dims[0]);
    }
    if (y.shape != expect) {
        return make_error(StatusCode::ShapeMismatch, op, "output shape %s, expected %s", describe(y.shape).text, describe(expect).text);
    }
    if (ranges_overlap(y.data, y.count, x.data, x.count) || ranges_overlap(y.data, y.count, w.data, w.count) ||
        ranges_overlap(y.data, y.count, bias.data, bias.count)) {
        return make_error(StatusCode::Aliasing, op, "output overlaps an input");
    }
    return {};
}

}  // namespace detail

Status conv(const TensorView& x, const TensorView& w, const TensorView& bias, const ConvAttrs& a,
            const MutableTensorView& y) noexcept {
    Shape expect;
    const Status st = detail::conv_validate(x, w, bias, a, y, expect);
    if (!st.ok()) return st;

    using i64 = std::int64_t;
    const i64 N = x.shape.dims[0], Cin = x.shape.dims[1], H = x.shape.dims[2], W = x.shape.dims[3];
    const i64 Cout = w.shape.dims[0], Hout = expect.dims[2], Wout = expect.dims[3];
    for (i64 n = 0; n < N; ++n) {
        for (i64 co = 0; co < Cout; ++co) {
            for (i64 oh = 0; oh < Hout; ++oh) {
                for (i64 ow = 0; ow < Wout; ++ow) {
                    float acc = 0.0f;  // products are summed in (ci, kh, kw) order, then the bias is added
                    for (i64 ci = 0; ci < Cin; ++ci) {
                        for (i64 kh = 0; kh < a.kh; ++kh) {
                            const i64 ih = oh * a.stride_h - a.pad_top + kh * a.dil_h;
                            if (ih < 0 || ih >= H) continue;  // padded row
                            for (i64 kw = 0; kw < a.kw; ++kw) {
                                const i64 iw = ow * a.stride_w - a.pad_left + kw * a.dil_w;
                                if (iw < 0 || iw >= W) continue;  // padded column
                                const float xv = x.data[((n * Cin + ci) * H + ih) * W + iw];
                                const float wv = w.data[((co * Cin + ci) * a.kh + kh) * a.kw + kw];
                                acc += xv * wv;
                            }
                        }
                    }
                    y.data[((n * Cout + co) * Hout + oh) * Wout + ow] = acc + bias.data[co];
                }
            }
        }
    }
    return {};
}

}  // namespace convrt::runtime
