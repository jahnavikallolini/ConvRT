#include "runtime/tensor.h"

#include <cstdarg>
#include <cstdio>

namespace convrt::runtime {

const char* to_string(StatusCode code) noexcept {
    switch (code) {
        case StatusCode::Ok: return "Ok";
        case StatusCode::NullPointer: return "NullPointer";
        case StatusCode::InvalidShape: return "InvalidShape";
        case StatusCode::ShapeMismatch: return "ShapeMismatch";
        case StatusCode::InvalidParameter: return "InvalidParameter";
        case StatusCode::Unsupported: return "Unsupported";
        case StatusCode::Aliasing: return "Aliasing";
        case StatusCode::OutOfMemory: return "OutOfMemory";
    }
    return "Unknown";
}

Status make_error(StatusCode code, const char* op, const char* fmt, ...) noexcept {
    Status s;
    s.code = code;
    const int head = std::snprintf(s.message, sizeof s.message, "%s: ", op);
    if (head > 0 && static_cast<std::size_t>(head) < sizeof s.message) {
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(s.message + head, sizeof s.message - static_cast<std::size_t>(head), fmt, args);
        va_end(args);
    }
    return s;
}

bool operator==(const Shape& a, const Shape& b) noexcept {
    if (a.rank != b.rank) return false;
    for (u32 i = 0; i < a.rank && i < kMaxRank; ++i) {
        if (a.dims[i] != b.dims[i]) return false;
    }
    return true;
}

bool element_count(const Shape& s, u64& out) noexcept {
    u64 n = 1;
    for (u32 i = 0; i < s.rank && i < kMaxRank; ++i) {
        const u64 d = s.dims[i];
        if (d != 0 && n > UINT64_MAX / d) return false;
        n *= d;
    }
    out = n;
    return true;
}

Status validate_shape(const Shape& s, const char* op) noexcept {
    if (s.rank < 1 || s.rank > kMaxRank) {
        return make_error(StatusCode::InvalidShape, op, "rank %u is not in 1..4", s.rank);
    }
    for (u32 i = 0; i < s.rank; ++i) {
        if (s.dims[i] == 0) {
            return make_error(StatusCode::InvalidShape, op, "dimension %u of %s is zero", i, describe(s).text);
        }
    }
    for (u32 i = s.rank; i < kMaxRank; ++i) {
        if (s.dims[i] != 0) return make_error(StatusCode::InvalidShape, op, "unused dimension %u is nonzero", i);
    }
    u64 n = 0;
    if (!element_count(s, n)) {
        return make_error(StatusCode::InvalidShape, op, "element count of %s overflows 64 bits", describe(s).text);
    }
    if (n > kMaxElements) {
        return make_error(StatusCode::InvalidShape, op, "%s has more than 2^40 elements", describe(s).text);
    }
    return {};
}

Status make_shape(const u32* dims, u32 rank, Shape& out) noexcept {
    Shape s;
    if (rank < 1 || rank > kMaxRank || dims == nullptr) {
        return make_error(StatusCode::InvalidShape, "Shape", "rank %u is not in 1..4", rank);
    }
    s.rank = rank;
    for (u32 i = 0; i < rank; ++i) s.dims[i] = dims[i];
    const Status st = validate_shape(s, "Shape");
    if (st.ok()) out = s;
    return st;
}

Status make_shape(std::initializer_list<u32> dims, Shape& out) noexcept {
    if (dims.size() > kMaxRank) {
        return make_error(StatusCode::InvalidShape, "Shape", "rank %zu is not in 1..4", dims.size());
    }
    return make_shape(dims.begin(), static_cast<u32>(dims.size()), out);
}

Shape shape_of(std::initializer_list<u32> dims) noexcept {
    Shape s;
    for (u32 d : dims) {
        if (s.rank < kMaxRank) s.dims[s.rank] = d;
        ++s.rank;
    }
    if (s.rank > kMaxRank) s.rank = kMaxRank + 1;  // stays invalid; dims beyond four were dropped
    return s;
}

std::array<u64, kMaxRank> contiguous_strides(const Shape& s) noexcept {
    std::array<u64, kMaxRank> st{};
    if (s.rank < 1 || s.rank > kMaxRank) return st;
    u64 stride = 1;
    for (u32 i = s.rank; i-- > 0;) {
        st[i] = stride;
        stride *= s.dims[i];
    }
    return st;
}

ShapeText describe(const Shape& s) noexcept {
    ShapeText t{};
    if (s.rank > kMaxRank) {
        std::snprintf(t.text, sizeof t.text, "[rank %u]", s.rank);
        return t;
    }
    // worst case: '[' + 4 * 10 digits + 3 commas + ']' + NUL = 46 bytes < 48
    std::size_t pos = 0;
    t.text[pos++] = '[';
    for (u32 i = 0; i < s.rank; ++i) {
        if (i != 0) t.text[pos++] = ',';
        pos += static_cast<std::size_t>(std::snprintf(t.text + pos, sizeof t.text - pos, "%u", s.dims[i]));
    }
    t.text[pos++] = ']';
    t.text[pos] = '\0';
    return t;
}

std::string to_string(const Shape& s) { return describe(s).text; }

Status make_view(const float* data, const Shape& shape, TensorView& out) noexcept {
    const Status st = validate_shape(shape, "TensorView");
    if (!st.ok()) return st;
    if (data == nullptr) return make_error(StatusCode::NullPointer, "TensorView", "null data pointer for shape %s", describe(shape).text);
    u64 n = 0;
    element_count(shape, n);
    out = TensorView{data, shape, n};
    return {};
}

Status make_view(float* data, const Shape& shape, MutableTensorView& out) noexcept {
    TensorView v;
    const Status st = make_view(static_cast<const float*>(data), shape, v);
    if (st.ok()) out = MutableTensorView{data, v.shape, v.count};
    return st;
}

Status validate_view(const TensorView& v, const char* op, const char* what) noexcept {
    // validate_shape prefixes its message with its `op` argument; passing the operand name here yields
    // "<op>: <operand>: <reason>" with the operator named exactly once.
    const Status st = validate_shape(v.shape, what);
    if (!st.ok()) {
        return make_error(st.code, op, "%s", st.message);
    }
    if (v.data == nullptr) return make_error(StatusCode::NullPointer, op, "%s has a null data pointer", what);
    u64 n = 0;
    element_count(v.shape, n);
    if (v.count != n) return make_error(StatusCode::InvalidShape, op, "%s element count %llu does not match shape %s",
                                        what, static_cast<unsigned long long>(v.count), describe(v.shape).text);
    return {};
}

bool ranges_overlap(const float* a, u64 na, const float* b, u64 nb) noexcept {
    if (na == 0 || nb == 0) return false;  // an empty range overlaps nothing
    const auto pa = reinterpret_cast<std::uintptr_t>(a), pb = reinterpret_cast<std::uintptr_t>(b);
    // Neither "start + length" is ever formed (it could wrap near the top of the address space): the lower range
    // overlaps the higher one iff the distance between the starts, in whole elements, is less than its length.
    // d < na * 4  <=>  d / 4 < na  for integer na, so no multiplication is needed either.
    if (pa <= pb) return (pb - pa) / sizeof(float) < na;
    return (pa - pb) / sizeof(float) < nb;
}

}  // namespace convrt::runtime
