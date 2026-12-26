#include "runtime/operators/maxpool_kernels.h"

#include <limits>

#include "runtime/cpu_features.h"
#include "runtime/operators/maxpool_avx2.h"
#include "runtime/operators/operators.h"

namespace convrt::runtime {

using model::MaxPoolAttrs;
using i64 = std::int64_t;

const char* to_string(MaxPoolKernel k) noexcept {
    switch (k) {
        case MaxPoolKernel::Reference: return "reference";
        case MaxPoolKernel::Optimised: return "optimised";
        case MaxPoolKernel::Avx2: return "avx2";
    }
    return "unknown";
}

namespace {

inline float pick(float v, float best) { return v > best ? v : best; }  // NaN never compares greater: it is ignored; ties keep the earlier value
inline i64 clampi(i64 v, i64 lo, i64 hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline i64 ceil_div_nonneg(i64 n, i64 d) { return (n + d - 1) / d; }  // n >= 0, d >= 1

// The same checks, in the same order and with the same messages, as maxpool() in maxpool.cpp (which stays untouched).
Status validate(const TensorView& x, const MaxPoolAttrs& a, const MutableTensorView& y, Shape& expect) noexcept {
    static const char* op = "MaxPool";
    Status st = validate_view(x, op, "input");
    if (!st.ok()) return st;
    st = validate_view(y, op, "output");
    if (!st.ok()) return st;
    st = maxpool_output_shape(x.shape, a, expect);
    if (!st.ok()) return st;
    if (y.shape != expect) {
        return make_error(StatusCode::ShapeMismatch, op, "output shape %s, expected %s", describe(y.shape).text, describe(expect).text);
    }
    if (ranges_overlap(y.data, y.count, x.data, x.count)) return make_error(StatusCode::Aliasing, op, "output overlaps the input");
    return {};
}

// KW taps of one input row folded into the output row in one pass over the interior columns; border columns tap by tap with bounds tests.
template <int KW>
void fused_row(const float* row, float* o, const MaxPoolAttrs& a, i64 W, i64 Wout, i64 int_lo, i64 int_hi) {
    const i64 sw = a.stride_w, d = a.dil_w;
    auto edge = [&](i64 ow) {
        float v = o[ow];
        for (int kw = 0; kw < KW; ++kw) {
            const i64 iw = ow * sw - a.pad_left + kw * d;
            if (iw >= 0 && iw < W) v = pick(row[iw], v);
        }
        o[ow] = v;
    };
    for (i64 ow = 0; ow < int_lo; ++ow) edge(ow);
    if (int_lo < int_hi) {
        const float* s = row + (int_lo * sw - a.pad_left);  // in range: the first interior window starts inside the row
        for (i64 j = 0, n = int_hi - int_lo; j < n; ++j) {
            float v = o[int_lo + j];
            for (int kw = 0; kw < KW; ++kw) v = pick(s[j * sw + kw * d], v);
            o[int_lo + j] = v;
        }
    }
    for (i64 ow = int_hi; ow < Wout; ++ow) edge(ow);
}

// Any kernel width: one pass per tap over the columns whose source column is inside the image.
void tap_row(const float* row, float* o, const MaxPoolAttrs& a, i64 W, i64 Wout) {
    for (i64 kw = 0; kw < a.kw; ++kw) {
        const i64 off = kw * a.dil_w - a.pad_left;  // source column = ow * stride + off
        const i64 lo = clampi(off < 0 ? ceil_div_nonneg(-off, a.stride_w) : 0, 0, Wout);
        const i64 hi = clampi(W - 1 - off >= 0 ? (W - 1 - off) / a.stride_w + 1 : 0, lo, Wout);
        if (lo >= hi) continue;
        const float* s = row + (lo * a.stride_w + off);  // in range because lo < hi
        for (i64 j = 0, n = hi - lo; j < n; ++j) o[lo + j] = pick(s[j * a.stride_w], o[lo + j]);
    }
}

}  // namespace

Status maxpool_optimised(const TensorView& x, const MaxPoolAttrs& a, const MutableTensorView& y) noexcept {
    Shape expect;
    const Status st = validate(x, a, y, expect);
    if (!st.ok()) return st;
    const i64 planes = static_cast<i64>(x.shape.dims[0]) * x.shape.dims[1];
    const i64 H = x.shape.dims[2], W = x.shape.dims[3], Hout = expect.dims[2], Wout = expect.dims[3];
    const float ninf = -std::numeric_limits<float>::infinity();
    // columns whose whole dilated window lies inside the image horizontally (used by the fused kw = 2 and 3 passes)
    const i64 span = static_cast<i64>(a.kw - 1) * a.dil_w;
    const i64 int_lo = clampi(ceil_div_nonneg(a.pad_left, a.stride_w), 0, Wout);
    const i64 hi_num = W - 1 - span + a.pad_left;
    const i64 int_hi = clampi(hi_num >= 0 ? hi_num / a.stride_w + 1 : 0, int_lo, Wout);
    for (i64 p = 0; p < planes; ++p) {
        const float* in = x.data + p * H * W;
        float* out = y.data + p * Hout * Wout;
        for (i64 oh = 0; oh < Hout; ++oh) {
            float* o = out + oh * Wout;
            for (i64 ow = 0; ow < Wout; ++ow) o[ow] = ninf;  // a window with no valid element yields -inf
            const i64 ih0 = oh * a.stride_h - a.pad_top;
            for (i64 kh = 0; kh < a.kh; ++kh) {
                const i64 ih = ih0 + kh * a.dil_h;
                if (ih < 0 || ih >= H) continue;
                const float* row = in + ih * W;
                if (a.kw == 3) fused_row<3>(row, o, a, W, Wout, int_lo, int_hi);
                else if (a.kw == 2) fused_row<2>(row, o, a, W, Wout, int_lo, int_hi);
                else tap_row(row, o, a, W, Wout);
            }
        }
    }
    return {};
}

Status maxpool_avx2(const TensorView& x, const MaxPoolAttrs& a, const MutableTensorView& y) noexcept {
    // the support check comes first: nothing else of this path may run on a CPU or OS without AVX2
    if (!avx2_supported()) return make_error(StatusCode::Unsupported, "MaxPool", "the AVX2 MaxPool needs a CPU and OS with AVX2 and YMM state support");
    Shape expect;
    const Status st = validate(x, a, y, expect);
    if (!st.ok()) return st;
    if (!avx2::maxpool_supports_stride(a.stride_w)) return maxpool_optimised(x, a, y);  // other horizontal strides: portable kernel
    avx2::maxpool_planes(x.data, y.data, static_cast<i64>(x.shape.dims[0]) * x.shape.dims[1], x.shape.dims[2], x.shape.dims[3], expect.dims[2], expect.dims[3], a.kh, a.kw,
                         a.stride_h, a.stride_w, a.pad_top, a.pad_left, a.dil_h, a.dil_w);
    return {};
}

Status maxpool_run(MaxPoolKernel kernel, const TensorView& x, const MaxPoolAttrs& a, const MutableTensorView& y) noexcept {
    switch (kernel) {
        case MaxPoolKernel::Reference: return maxpool(x, a, y);
        case MaxPoolKernel::Optimised: return maxpool_optimised(x, a, y);
        case MaxPoolKernel::Avx2: return maxpool_avx2(x, a, y);
    }
    return make_error(StatusCode::InvalidParameter, "MaxPool", "unknown MaxPool kernel");
}

}  // namespace convrt::runtime
