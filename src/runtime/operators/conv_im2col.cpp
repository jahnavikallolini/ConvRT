#include "runtime/operators/conv_im2col.h"

#include <chrono>
#include <cstring>

#include "runtime/operators/conv_common.h"
#include "runtime/cpu_features.h"
#include "runtime/operators/gemm_avx2_dispatch.h"
#include "runtime/operators/gemm_parallel.h"
#include "runtime/operators/window.h"

namespace convrt::runtime {

using model::ConvAttrs;

const char* to_string(ConvBackend b) noexcept {
    switch (b) {
        case ConvBackend::Im2Col: return "im2col";
        case ConvBackend::FusedIm2ColGemm: return "fused";
        default: return "direct";
    }
}
const char* to_string(Im2ColKernel k) noexcept { return k == Im2ColKernel::Optimised ? "optimised" : "reference"; }

namespace {
constexpr const char* kOp = "Conv";

detail::Window window_of(const ConvAttrs& a) {
    return detail::Window{a.kh, a.kw, a.stride_h, a.stride_w, a.pad_top, a.pad_left, a.pad_bottom, a.pad_right, a.dil_h, a.dil_w};
}

// K*P with overflow and size-limit checks.
Status checked_matrix(u64 k, u64 p, u64& floats) noexcept {
    if (k == 0 || p == 0) return make_error(StatusCode::InvalidShape, kOp, "empty im2col matrix");
    if (k > kMaxElements || p > kMaxElements || k > kMaxElements / p) {
        return make_error(StatusCode::InvalidShape, kOp, "im2col matrix of %llu x %llu elements is too large", static_cast<unsigned long long>(k),
                          static_cast<unsigned long long>(p));
    }
    const u64 n = k * p;
    if (n > UINT64_MAX / sizeof(float)) return make_error(StatusCode::InvalidShape, kOp, "im2col matrix byte size overflows");
    floats = n;
    return {};
}
}  // namespace

namespace {
// K, P and the output extents; the single place where the window is validated for im2col.
Status dims_full(const Shape& x, const ConvAttrs& a, u64& k, u64& p, u32& oh, u32& ow) noexcept {
    Status st = validate_shape(x, kOp);
    if (!st.ok()) return st;
    if (x.rank != 4) return make_error(StatusCode::InvalidShape, kOp, "input %s must be rank 4", describe(x).text);
    st = detail::check_window(kOp, window_of(a));
    if (!st.ok()) return st;
    st = detail::window_out(kOp, "height", x.dims[2], a.pad_top, a.pad_bottom, a.kh, a.dil_h, a.stride_h, oh);
    if (!st.ok()) return st;
    st = detail::window_out(kOp, "width", x.dims[3], a.pad_left, a.pad_right, a.kw, a.dil_w, a.stride_w, ow);
    if (!st.ok()) return st;
    // K = Cin*kh*kw, multiplied one factor at a time so no step can wrap (Cin < 2^32 and kh < 2^31 cannot overflow u64)
    const u64 ck = u64{x.dims[1]} * static_cast<u64>(a.kh);
    if (ck > kMaxElements / static_cast<u64>(a.kw)) return make_error(StatusCode::InvalidShape, kOp, "im2col row count is too large");
    k = ck * static_cast<u64>(a.kw);
    p = u64{oh} * u64{ow};  // both < 2^32
    return {};
}
}  // namespace

Status im2col_dims(const Shape& x, const ConvAttrs& a, u64& k, u64& p) noexcept {
    u32 oh = 0, ow = 0;
    u64 kk = 0, pp = 0, floats = 0;
    Status st = dims_full(x, a, kk, pp, oh, ow);
    if (!st.ok()) return st;
    st = checked_matrix(kk, pp, floats);
    if (!st.ok()) return st;
    k = kk;
    p = pp;
    return {};
}

Status im2col_workspace_floats(const Shape& x, const Shape& w, const ConvAttrs& a, u64& floats) noexcept {
    Shape y;
    Status st = conv_output_shape(x, w, a, y);
    if (!st.ok()) return st;
    u64 k = 0, p = 0;
    st = im2col_dims(x, a, k, p);
    if (!st.ok()) return st;
    return checked_matrix(k, p, floats);
}

Status im2col(const TensorView& x, const ConvAttrs& a, u32 n, float* out, u64 out_count) noexcept {
    Status st = validate_view(x, kOp, "input");
    if (!st.ok()) return st;
    u64 K = 0, P = 0;
    u32 oh_n = 0, ow_n = 0;
    st = dims_full(x.shape, a, K, P, oh_n, ow_n);
    if (!st.ok()) return st;
    u64 need = 0;
    st = checked_matrix(K, P, need);
    if (!st.ok()) return st;
    if (n >= x.shape.dims[0]) return make_error(StatusCode::InvalidParameter, kOp, "batch index %u out of range for %s", n, describe(x.shape).text);
    if (out == nullptr) return make_error(StatusCode::NullPointer, kOp, "im2col output is null");
    if (out_count != need) return make_error(StatusCode::InvalidShape, kOp, "im2col buffer holds %llu floats but %llu are needed", static_cast<unsigned long long>(out_count), static_cast<unsigned long long>(need));
    if (ranges_overlap(out, out_count, x.data, x.count)) return make_error(StatusCode::Aliasing, kOp, "im2col buffer overlaps the input");

    using i64 = std::int64_t;
    const i64 Cin = x.shape.dims[1], H = x.shape.dims[2], W = x.shape.dims[3];
    const i64 OH = oh_n, OW = ow_n;
    const float* xn = x.data + static_cast<i64>(n) * Cin * H * W;
    float* row = out;
    for (i64 ci = 0; ci < Cin; ++ci) {
        const float* plane = xn + ci * H * W;
        for (i64 kh = 0; kh < a.kh; ++kh) {
            for (i64 kw = 0; kw < a.kw; ++kw) {
                for (i64 oh = 0; oh < OH; ++oh) {
                    const i64 ih = oh * a.stride_h - a.pad_top + kh * a.dil_h;
                    if (ih < 0 || ih >= H) {
                        std::memset(row, 0, static_cast<std::size_t>(OW) * sizeof(float));  // padded row
                    } else {
                        const float* src = plane + ih * W;
                        for (i64 ow = 0; ow < OW; ++ow) {
                            const i64 iw = ow * a.stride_w - a.pad_left + kw * a.dil_w;
                            row[ow] = (iw < 0 || iw >= W) ? 0.0f : src[iw];
                        }
                    }
                    row += OW;
                }
            }
        }
    }
    return {};
}

Status im2col_optimised(const TensorView& x, const ConvAttrs& a, u32 n, float* out, u64 out_count) noexcept {
    Status st = validate_view(x, kOp, "input");
    if (!st.ok()) return st;
    u64 K = 0, P = 0;
    u32 oh_n = 0, ow_n = 0;
    st = dims_full(x.shape, a, K, P, oh_n, ow_n);
    if (!st.ok()) return st;
    u64 need = 0;
    st = checked_matrix(K, P, need);
    if (!st.ok()) return st;
    if (n >= x.shape.dims[0]) return make_error(StatusCode::InvalidParameter, kOp, "batch index %u out of range for %s", n, describe(x.shape).text);
    if (out == nullptr) return make_error(StatusCode::NullPointer, kOp, "im2col output is null");
    if (out_count != need) return make_error(StatusCode::InvalidShape, kOp, "im2col buffer holds %llu floats but %llu are needed", static_cast<unsigned long long>(out_count), static_cast<unsigned long long>(need));
    if (ranges_overlap(out, out_count, x.data, x.count)) return make_error(StatusCode::Aliasing, kOp, "im2col buffer overlaps the input");

    using i64 = std::int64_t;
    const i64 Cin = x.shape.dims[1], H = x.shape.dims[2], W = x.shape.dims[3];
    const i64 OH = oh_n, OW = ow_n, sw = a.stride_w;
    const std::size_t row_bytes = static_cast<std::size_t>(OW) * sizeof(float);
    const float* xn = x.data + static_cast<i64>(n) * Cin * H * W;
    float* row = out;
    for (i64 ci = 0; ci < Cin; ++ci) {
        const float* plane = xn + ci * H * W;
        for (i64 kh = 0; kh < a.kh; ++kh) {
            for (i64 kw = 0; kw < a.kw; ++kw) {
                // input column of output column ow: iw = ow*sw + off. It lies inside [0, W) exactly for ow in [lo, hi).
                const i64 off = kw * a.dil_w - a.pad_left;
                i64 lo = off < 0 ? (-off + sw - 1) / sw : 0;
                i64 hi = (W - 1 - off) >= 0 ? (W - 1 - off) / sw + 1 : 0;
                if (hi > OW) hi = OW;
                if (lo > hi) lo = hi;  // no valid column at all: the whole row is padding
                const std::size_t lo_bytes = static_cast<std::size_t>(lo) * sizeof(float);
                const i64 count = hi - lo;
                for (i64 oh = 0; oh < OH; ++oh, row += OW) {
                    const i64 ih = oh * a.stride_h - a.pad_top + kh * a.dil_h;
                    if (ih < 0 || ih >= H) {
                        std::memset(row, 0, row_bytes);  // padded row
                        continue;
                    }
                    const float* src = plane + ih * W;  // the input row; columns [lo, hi) read src[ow*sw + off], which is in [0, W) there
                    if (lo > 0) std::memset(row, 0, lo_bytes);
                    if (count > 0) {
                        const float* first = src + (lo * sw + off);  // >= src: lo >= ceil(-off/sw) makes lo*sw + off non-negative
                        if (sw == 1) {
                            std::memcpy(row + lo, first, static_cast<std::size_t>(count) * sizeof(float));
                        } else {
                            const float* s = first;
                            float* d = row + lo;
                            for (i64 i = 0; i < count; ++i) d[i] = s[i * sw];
                        }
                    }
                    if (hi < OW) std::memset(row + hi, 0, static_cast<std::size_t>(OW - hi) * sizeof(float));
                }
            }
        }
    }
    return {};
}

Status gemm_bias_rowmajor(const float* b, u64 m, u64 k, const float* a, u64 p, const float* bias, float* y) noexcept {
    if (b == nullptr || a == nullptr || bias == nullptr || y == nullptr) return make_error(StatusCode::NullPointer, "Gemm", "null matrix pointer");
    u64 t = 0;
    if (m == 0 || k == 0 || p == 0 || m > kMaxElements || !checked_matrix(k, p, t).ok() || !checked_matrix(m, p, t).ok() || !checked_matrix(m, k, t).ok()) {
        return make_error(StatusCode::InvalidShape, "Gemm", "matrix dimensions %llu x %llu x %llu are empty or too large", static_cast<unsigned long long>(m),
                          static_cast<unsigned long long>(k), static_cast<unsigned long long>(p));
    }
    for (u64 i = 0; i < m; ++i) {
        float* yr = y + i * p;
        for (u64 j = 0; j < p; ++j) yr[j] = 0.0f;
        const float* br = b + i * k;
        for (u64 kk = 0; kk < k; ++kk) {
            const float bv = br[kk];
            const float* ar = a + kk * p;
            for (u64 j = 0; j < p; ++j) yr[j] += bv * ar[j];
        }
        const float bi = bias[i];
        for (u64 j = 0; j < p; ++j) yr[j] += bi;
    }
    return {};
}

Status conv_im2col(const TensorView& x, const TensorView& w, const TensorView& bias, const ConvAttrs& a, const MutableTensorView& y, float* workspace,
                   u64 workspace_count) noexcept {
    return conv_im2col(x, w, bias, a, y, workspace, workspace_count, GemmSelection{});
}

Status conv_im2col(const TensorView& x, const TensorView& w, const TensorView& bias, const ConvAttrs& a, const MutableTensorView& y, float* workspace,
                   u64 workspace_count, const GemmSelection& gemm) noexcept {
    Shape expect;
    Status st = detail::conv_validate(x, w, bias, a, y, expect);
    if (!st.ok()) return st;
    u64 need = 0;
    st = im2col_workspace_floats(x.shape, w.shape, a, need);
    if (!st.ok()) return st;
    if (workspace == nullptr) return make_error(StatusCode::NullPointer, kOp, "workspace is null");
    if (workspace_count < need) {
        return make_error(StatusCode::InvalidParameter, kOp, "workspace holds %llu floats but %llu are needed", static_cast<unsigned long long>(workspace_count),
                          static_cast<unsigned long long>(need));
    }
    if (ranges_overlap(workspace, need, x.data, x.count) || ranges_overlap(workspace, need, w.data, w.count) || ranges_overlap(workspace, need, bias.data, bias.count) ||
        ranges_overlap(workspace, need, y.data, y.count)) {
        return make_error(StatusCode::Aliasing, kOp, "workspace overlaps a tensor");
    }
    u64 K = 0, P = 0;
    st = im2col_dims(x.shape, a, K, P);
    if (!st.ok()) return st;
    const u64 cout = w.shape.dims[0];

    // Everything that can be rejected is rejected before the first write to y.
    const bool packed = gemm_is_packed(gemm.backend);
    if (!gemm_is_known(gemm.backend)) {
        return make_error(StatusCode::InvalidParameter, kOp, "unknown GEMM backend");
    }
    if (gemm.backend != GemmBackend::RowAxpy) {
        st = validate_tiles(gemm.tiles);
        if (!st.ok()) return st;
    }
    if (gemm_needs_avx2(gemm.backend)) {  // refuse before the first write if the explicit AVX2 kernel cannot run
        if (!avx2_supported()) return make_error(StatusCode::Unsupported, kOp, "the AVX2 GEMM needs a CPU and OS with AVX2 and YMM state support");
        if (gemm.tiles.nr != 8 && gemm.tiles.nr != 16) return make_error(StatusCode::InvalidParameter, kOp, "the AVX2 GEMM needs tile nr 8 or 16, got %u", gemm.tiles.nr);
    }
    if (packed) {
        u64 pneed = 0;
        st = gemm_packed_floats(cout, K, gemm.tiles.bm, pneed);
        if (!st.ok()) return st;
        if (gemm.packed == nullptr) return make_error(StatusCode::NullPointer, kOp, "packed weights are null");
        if (gemm.packed_count != pneed) {
            return make_error(StatusCode::InvalidShape, kOp, "packed weights hold %llu floats but %llu are needed", static_cast<unsigned long long>(gemm.packed_count),
                              static_cast<unsigned long long>(pneed));
        }
        if (ranges_overlap(gemm.packed, pneed, y.data, y.count) || ranges_overlap(gemm.packed, pneed, workspace, need) || ranges_overlap(gemm.packed, pneed, x.data, x.count)) {
            return make_error(StatusCode::Aliasing, kOp, "packed weights overlap a tensor or the workspace");
        }
    }
    using Clock = std::chrono::steady_clock;
    if (gemm.im2col != Im2ColKernel::Reference && gemm.im2col != Im2ColKernel::Optimised) return make_error(StatusCode::InvalidParameter, kOp, "unknown im2col kernel");
    const bool fast = gemm.im2col == Im2ColKernel::Optimised;
    if (!schedule_is_known(gemm.parallel.schedule)) return make_error(StatusCode::InvalidParameter, kOp, "unknown schedule");
    ConvPhaseTimes* const times = gemm.times;
    if (times != nullptr) *times = ConvPhaseTimes{};
    for (u32 n = 0; n < x.shape.dims[0]; ++n) {
        Clock::time_point t0, t1, t2;
        if (times != nullptr) t0 = Clock::now();
        st = fast ? im2col_optimised(x, a, n, workspace, need) : im2col(x, a, n, workspace, need);
        if (!st.ok()) return st;
        float* yn = y.data + u64{n} * cout * P;
        if (times != nullptr) t1 = Clock::now();
        if (gemm.parallel.workers() > 1) {
            st = gemm_bias_parallel(gemm.parallel, gemm.backend, packed ? gemm.packed : w.data, packed ? gemm.packed_count : w.count, cout, K, workspace, P, bias.data, yn, gemm.tiles);
        } else switch (gemm.backend) {
            case GemmBackend::Blocked: st = gemm_bias_blocked(w.data, cout, K, workspace, P, bias.data, yn, gemm.tiles); break;
            case GemmBackend::Avx2Blocked: st = gemm_bias_avx2(w.data, cout, K, workspace, P, bias.data, yn, gemm.tiles); break;
            case GemmBackend::Avx2Fma: st = gemm_bias_avx2_variant(gemm.backend, w.data, w.count, cout, K, workspace, P, bias.data, yn, gemm.tiles); break;
            case GemmBackend::Avx2Packed:
            case GemmBackend::Avx2PackedFma: st = gemm_bias_avx2_variant(gemm.backend, gemm.packed, gemm.packed_count, cout, K, workspace, P, bias.data, yn, gemm.tiles); break;
            case GemmBackend::PackedBlocked: st = gemm_bias_packed(gemm.packed, gemm.packed_count, cout, K, workspace, P, bias.data, yn, gemm.tiles); break;
            default: st = gemm_bias_rowmajor(w.data, cout, K, workspace, P, bias.data, yn); break;
        }
        if (times != nullptr) {
            t2 = Clock::now();
            times->im2col_ns += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            times->gemm_ns += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count());
        }
        if (!st.ok()) return st;
    }
    return {};
}

}  // namespace convrt::runtime
