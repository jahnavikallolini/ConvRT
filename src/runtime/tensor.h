#pragma once
// Tensor views and shape utilities for the reference CPU runtime (Phase 3).
//
// Memory model
//   * A view NEVER owns memory: it is a (pointer, shape) pair over contiguous FP32 data that the
//     caller allocated. The caller guarantees the memory outlives every view of it and, for a
//     MutableTensorView, that nothing else writes it while an operator runs.
//   * Layout is row-major / contiguous. Rank-4 tensors are NCHW; rank-2 is [rows, cols] (Gemm);
//     rank-1 is a vector (bias). Strides are never stored: they are computed from the dimensions.
//   * Nothing here allocates. Errors are returned as Status values (a fixed-size message buffer),
//     never thrown, so operator execution has no hidden heap traffic even on failure paths.
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>

namespace convrt::runtime {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

inline constexpr u32 kMaxRank = 4;
// Upper bound on the element count of one tensor. It keeps every index and byte-size computation far
// away from 64-bit overflow (2^40 floats = 4 TiB, much larger than anything addressable here).
inline constexpr u64 kMaxElements = u64{1} << 40;

// ---- error handling ---------------------------------------------------------------------------
enum class StatusCode {
    Ok = 0,
    NullPointer,       // a required data pointer is null
    InvalidShape,      // bad rank, zero dimension, element-count overflow
    ShapeMismatch,     // shapes are individually valid but inconsistent with the operator
    InvalidParameter,  // attribute outside what the operator supports (stride 0, group 2, ...)
    Unsupported,       // valid ONNX-style request that this reference runtime does not implement
    Aliasing,          // output memory overlaps an input in a way the operator forbids
    OutOfMemory,       // storage allocation failed (executor)
};

struct Status {
    StatusCode code = StatusCode::Ok;
    char message[192] = {};  // "<Operator>: <reason>", empty when ok

    bool ok() const noexcept { return code == StatusCode::Ok; }
    explicit operator bool() const noexcept { return ok(); }
    const char* what() const noexcept { return message; }
};

const char* to_string(StatusCode code) noexcept;
// printf-style; the text is truncated to fit Status::message. No allocation.
Status make_error(StatusCode code, const char* op, const char* fmt, ...) noexcept;

// ---- shape ------------------------------------------------------------------------------------
// Fixed-size shape (rank <= 4). A default-constructed Shape has rank 0 and is invalid.
struct Shape {
    u32 rank = 0;
    std::array<u32, kMaxRank> dims{};  // first `rank` entries used, the rest 0

    u32 operator[](u32 i) const noexcept { return dims[i]; }
};

bool operator==(const Shape& a, const Shape& b) noexcept;
inline bool operator!=(const Shape& a, const Shape& b) noexcept { return !(a == b); }

// Validated construction: rank 1..4, every dimension >= 1, element count <= kMaxElements.
Status make_shape(const u32* dims, u32 rank, Shape& out) noexcept;
Status make_shape(std::initializer_list<u32> dims, Shape& out) noexcept;
// Unvalidated construction (for building expectations and for tests of invalid input); extra
// dimensions beyond four are dropped and rank is clamped, so it can still be checked with validate_shape.
Shape shape_of(std::initializer_list<u32> dims) noexcept;

Status validate_shape(const Shape& s, const char* op) noexcept;
// Product of the dimensions with overflow detection; returns false if the product overflows u64.
bool element_count(const Shape& s, u64& out) noexcept;
// Contiguous (row-major) strides in elements; entries at and beyond `rank` are 0.
std::array<u64, kMaxRank> contiguous_strides(const Shape& s) noexcept;

// Diagnostics: "[1,3,224,224]". The Text form is allocation-free and usable inside Status messages.
struct ShapeText { char text[48]; };
ShapeText describe(const Shape& s) noexcept;
std::string to_string(const Shape& s);

// ---- views ------------------------------------------------------------------------------------
struct MutableTensorView;

struct TensorView {
    const float* data = nullptr;
    Shape shape;
    u64 count = 0;  // element count, set by make_view and re-verified by validate_view
};

struct MutableTensorView {
    float* data = nullptr;
    Shape shape;
    u64 count = 0;

    operator TensorView() const noexcept { return TensorView{data, shape, count}; }
};

Status make_view(const float* data, const Shape& shape, TensorView& out) noexcept;
Status make_view(float* data, const Shape& shape, MutableTensorView& out) noexcept;
// Re-checks a view that may have been built by hand: non-null data, valid shape, consistent count.
// `what` names the operand in messages ("input", "weights", ...).
Status validate_view(const TensorView& v, const char* op, const char* what) noexcept;

// True if [a, a+na) and [b, b+nb) share any element.
bool ranges_overlap(const float* a, u64 na, const float* b, u64 nb) noexcept;

}  // namespace convrt::runtime
