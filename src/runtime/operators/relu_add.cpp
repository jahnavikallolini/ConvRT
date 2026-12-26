#include "runtime/operators/operators.h"

namespace convrt::runtime {

namespace {
// Output may equal an input exactly (in place) but must not partially overlap it.
bool bad_overlap(const MutableTensorView& y, const TensorView& in) noexcept {
    return y.data != in.data && ranges_overlap(y.data, y.count, in.data, in.count);
}
}  // namespace

Status relu(const TensorView& x, const MutableTensorView& y) noexcept {
    static const char* op = "Relu";
    Status st = validate_view(x, op, "input");
    if (!st.ok()) return st;
    st = validate_view(y, op, "output");
    if (!st.ok()) return st;
    if (x.shape != y.shape) {
        return make_error(StatusCode::ShapeMismatch, op, "output shape %s differs from input shape %s", describe(y.shape).text, describe(x.shape).text);
    }
    if (bad_overlap(y, x)) return make_error(StatusCode::Aliasing, op, "output partially overlaps the input");
    for (u64 i = 0; i < x.count; ++i) {
        const float v = x.data[i];
        y.data[i] = v < 0.0f ? 0.0f : v;
    }
    return {};
}

Status add(const TensorView& a, const TensorView& b, const MutableTensorView& y) noexcept {
    static const char* op = "Add";
    Status st = validate_view(a, op, "input A");
    if (!st.ok()) return st;
    st = validate_view(b, op, "input B");
    if (!st.ok()) return st;
    st = validate_view(y, op, "output");
    if (!st.ok()) return st;
    if (a.shape != b.shape) {
        return make_error(StatusCode::ShapeMismatch, op, "shapes %s and %s differ (broadcasting is not supported)", describe(a.shape).text, describe(b.shape).text);
    }
    if (y.shape != a.shape) {
        return make_error(StatusCode::ShapeMismatch, op, "output shape %s, expected %s", describe(y.shape).text, describe(a.shape).text);
    }
    if (bad_overlap(y, a) || bad_overlap(y, b)) return make_error(StatusCode::Aliasing, op, "output partially overlaps an input");
    for (u64 i = 0; i < a.count; ++i) y.data[i] = a.data[i] + b.data[i];
    return {};
}

}  // namespace convrt::runtime
