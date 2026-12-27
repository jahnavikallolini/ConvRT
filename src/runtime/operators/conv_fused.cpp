#include "runtime/operators/conv_fused.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#include "runtime/cpu_features.h"
#include "runtime/operators/conv_common.h"
#include "runtime/operators/gemm_avx2.h"
#include "runtime/operators/gemm_panel.h"
#include "runtime/operators/window.h"

namespace convrt::runtime {

using model::ConvAttrs;
using i64 = std::int64_t;

namespace {
constexpr const char* kOp = "Conv";

// Geometry of one convolution, computed once; the raw panel builder does no validation.
using i32 = std::int32_t;
struct Geo {
    i64 H, W, Wout;
    i32 kh, kw, sh, sw, pt, pl, dh, dw;
    u64 K, P;
};

// Writes A[k0 : k0+kn, p0 : p0+np) of the batch element whose data starts at xn into out (dense, leading dimension np).
// The caller guarantees k0+kn <= K and p0+np <= P. Row k = (ci*kh + khi)*kw + kwi is decoded once and then advanced incrementally.
void panel_raw(const float* xn, const Geo& g, u64 k0, u64 kn, u64 p0, u64 np, float* out) noexcept {
    u64 kwi = k0 % static_cast<u64>(g.kw);
    u64 t = k0 / static_cast<u64>(g.kw);
    u64 khi = t % static_cast<u64>(g.kh);
    u64 ci = t / static_cast<u64>(g.kh);
    for (u64 r = 0; r < kn; ++r) {
        const float* plane = xn + static_cast<i64>(ci) * g.H * g.W;
        float* row = out + r * np;
        // output column ow reads input column ow*sw + off; columns [lo, hi) of every output row are inside the image
        const i64 off = static_cast<i64>(kwi) * g.dw - g.pl;
        i64 lo = off < 0 ? (-off + g.sw - 1) / g.sw : 0;
        i64 hi = (g.W - 1 - off) >= 0 ? (g.W - 1 - off) / g.sw + 1 : 0;
        if (hi > g.Wout) hi = g.Wout;
        if (lo > hi) lo = hi;
        const i64 koff = static_cast<i64>(khi) * g.dh - g.pt;
        i64 oh = static_cast<i64>(p0 / static_cast<u64>(g.Wout));
        i64 ow = static_cast<i64>(p0 % static_cast<u64>(g.Wout));
        u64 left = np;
        float* d = row;
        while (left > 0) {  // the panel row is cut into runs inside one output row
            const i64 seg = std::min<i64>(g.Wout - ow, static_cast<i64>(left));
            const i64 ih = oh * g.sh + koff;
            const i64 a = std::max(ow, lo), b = std::min(ow + seg, hi);
            if (ih < 0 || ih >= g.H || a >= b) {
                std::memset(d, 0, static_cast<std::size_t>(seg) * sizeof(float));
            } else {
                if (a > ow) std::memset(d, 0, static_cast<std::size_t>(a - ow) * sizeof(float));
                const float* s = plane + ih * g.W + (a * g.sw + off);  // inside the row: a >= lo gives a non-negative column, a < hi keeps it below W
                float* dd = d + (a - ow);
                const i64 count = b - a;
                if (g.sw == 1) std::memcpy(dd, s, static_cast<std::size_t>(count) * sizeof(float));
                else for (i64 i = 0; i < count; ++i) dd[i] = s[i * g.sw];
                if (b < ow + seg) std::memset(d + (b - ow), 0, static_cast<std::size_t>(ow + seg - b) * sizeof(float));
            }
            d += seg;
            left -= static_cast<u64>(seg);
            ++oh;
            ow = 0;
        }
        if (++kwi == static_cast<u64>(g.kw)) {
            kwi = 0;
            if (++khi == static_cast<u64>(g.kh)) {
                khi = 0;
                ++ci;
            }
        }
    }
}

Status panel_floats(u64 kn, u64 np, u64& floats) noexcept {
    if (kn == 0 || np == 0) return make_error(StatusCode::InvalidShape, kOp, "empty im2col panel");
    if (kn > kMaxElements || np > kMaxElements || kn > kMaxElements / np) {
        return make_error(StatusCode::InvalidShape, kOp, "im2col panel of %llu x %llu elements is too large", static_cast<unsigned long long>(kn), static_cast<unsigned long long>(np));
    }
    floats = kn * np;
    if (floats > UINT64_MAX / sizeof(float)) return make_error(StatusCode::InvalidShape, kOp, "im2col panel byte size overflows");
    return {};
}

Status make_geo(const Shape& x, const ConvAttrs& a, Geo& g) noexcept {
    u64 K = 0, P = 0;
    Status st = im2col_dims(x, a, K, P);  // validates the input shape, the window and the output size
    if (!st.ok()) return st;
    u32 oh = 0, ow = 0;
    st = detail::window_out(kOp, "height", x.dims[2], a.pad_top, a.pad_bottom, a.kh, a.dil_h, a.stride_h, oh);
    if (!st.ok()) return st;
    st = detail::window_out(kOp, "width", x.dims[3], a.pad_left, a.pad_right, a.kw, a.dil_w, a.stride_w, ow);
    if (!st.ok()) return st;
    g = Geo{static_cast<i64>(x.dims[2]), static_cast<i64>(x.dims[3]), static_cast<i64>(ow), a.kh, a.kw, a.stride_h, a.stride_w, a.pad_top, a.pad_left, a.dil_h, a.dil_w, K, P};
    return {};
}

Status check_panel_dims(u32 bn, u32 bk) noexcept {
    if (bn < 1 || bn > kMaxGemmTile) return make_error(StatusCode::InvalidParameter, kOp, "panel bn=%u is outside [1, %u]", bn, kMaxGemmTile);
    if (bk < 1 || bk > kMaxGemmTile) return make_error(StatusCode::InvalidParameter, kOp, "panel bk=%u is outside [1, %u]", bk, kMaxGemmTile);
    return {};
}
}  // namespace

Status fused_workspace_floats(const Shape& x, const Shape& w, const ConvAttrs& a, u32 panel_bn, u32 panel_bk, u64& floats) noexcept {
    Status st = check_panel_dims(panel_bn, panel_bk);
    if (!st.ok()) return st;
    Shape y;
    st = conv_output_shape(x, w, a, y);
    if (!st.ok()) return st;
    Geo g;
    st = make_geo(x, a, g);
    if (!st.ok()) return st;
    return panel_floats(std::min<u64>(panel_bk, g.K), std::min<u64>(panel_bn, g.P), floats);
}

Status im2col_panel(const TensorView& x, const ConvAttrs& a, u32 n, u64 k0, u64 kn, u64 p0, u64 np, float* out, u64 out_count) noexcept {
    Status st = validate_view(x, kOp, "input");
    if (!st.ok()) return st;
    Geo g;
    st = make_geo(x.shape, a, g);
    if (!st.ok()) return st;
    u64 need = 0;
    st = panel_floats(kn, np, need);
    if (!st.ok()) return st;
    if (n >= x.shape.dims[0]) return make_error(StatusCode::InvalidParameter, kOp, "batch index %u out of range for %s", n, describe(x.shape).text);
    if (k0 > g.K || kn > g.K - k0 || p0 > g.P || np > g.P - p0) {
        return make_error(StatusCode::InvalidParameter, kOp, "panel [k %llu+%llu, p %llu+%llu) is outside the %llu x %llu im2col matrix", static_cast<unsigned long long>(k0),
                          static_cast<unsigned long long>(kn), static_cast<unsigned long long>(p0), static_cast<unsigned long long>(np), static_cast<unsigned long long>(g.K),
                          static_cast<unsigned long long>(g.P));
    }
    if (out == nullptr) return make_error(StatusCode::NullPointer, kOp, "im2col panel output is null");
    if (out_count != need) return make_error(StatusCode::InvalidShape, kOp, "im2col panel buffer holds %llu floats but %llu are needed", static_cast<unsigned long long>(out_count), static_cast<unsigned long long>(need));
    if (ranges_overlap(out, out_count, x.data, x.count)) return make_error(StatusCode::Aliasing, kOp, "im2col panel buffer overlaps the input");
    panel_raw(x.data + static_cast<i64>(n) * x.shape.dims[1] * g.H * g.W, g, k0, kn, p0, np, out);
    return {};
}

Status conv_fused(const TensorView& x, const TensorView& w, const TensorView& bias, const ConvAttrs& a, const MutableTensorView& y, float* workspace, u64 workspace_count,
                  const FusedSelection& sel) noexcept {
    Shape expect;
    Status st = detail::conv_validate(x, w, bias, a, y, expect);
    if (!st.ok()) return st;
    // everything that can be rejected is rejected before the first write to y
    const bool packed = sel.backend == GemmBackend::PackedBlocked;
    if (sel.backend != GemmBackend::Blocked && !packed && sel.backend != GemmBackend::Avx2Blocked) {
        return make_error(StatusCode::InvalidParameter, kOp, "the fused convolution needs the Blocked, PackedBlocked or Avx2Blocked GEMM");
    }
    st = validate_tiles(sel.tiles);
    if (!st.ok()) return st;
    st = check_panel_dims(sel.panel_bn, sel.panel_bk);
    if (!st.ok()) return st;
    if (sel.backend == GemmBackend::Avx2Blocked) {
        if (!avx2_supported()) return make_error(StatusCode::Unsupported, kOp, "the AVX2 GEMM needs a CPU and OS with AVX2 and YMM state support");
        if (sel.tiles.nr != 8 && sel.tiles.nr != 16) return make_error(StatusCode::InvalidParameter, kOp, "the AVX2 GEMM needs tile nr 8 or 16, got %u", sel.tiles.nr);
    }
    Geo g;
    st = make_geo(x.shape, a, g);
    if (!st.ok()) return st;
    const u64 K = g.K, P = g.P, cout = w.shape.dims[0];
    const u64 bn = std::min<u64>(sel.panel_bn, P), bk = std::min<u64>(sel.panel_bk, K);
    u64 need = 0;
    st = panel_floats(bk, bn, need);
    if (!st.ok()) return st;
    if (workspace == nullptr) return make_error(StatusCode::NullPointer, kOp, "workspace is null");
    if (workspace_count < need) {
        return make_error(StatusCode::InvalidParameter, kOp, "workspace holds %llu floats but %llu are needed", static_cast<unsigned long long>(workspace_count), static_cast<unsigned long long>(need));
    }
    if (ranges_overlap(workspace, need, x.data, x.count) || ranges_overlap(workspace, need, w.data, w.count) || ranges_overlap(workspace, need, bias.data, bias.count) ||
        ranges_overlap(workspace, need, y.data, y.count)) {
        return make_error(StatusCode::Aliasing, kOp, "workspace overlaps a tensor");
    }
    if (packed) {
        u64 pneed = 0;
        st = gemm_packed_floats(cout, K, sel.tiles.bm, pneed);
        if (!st.ok()) return st;
        if (sel.packed == nullptr) return make_error(StatusCode::NullPointer, kOp, "packed weights are null");
        if (sel.packed_count != pneed) {
            return make_error(StatusCode::InvalidShape, kOp, "packed weights hold %llu floats but %llu are needed", static_cast<unsigned long long>(sel.packed_count), static_cast<unsigned long long>(pneed));
        }
        if (ranges_overlap(sel.packed, pneed, y.data, y.count) || ranges_overlap(sel.packed, pneed, workspace, need) || ranges_overlap(sel.packed, pneed, x.data, x.count)) {
            return make_error(StatusCode::Aliasing, kOp, "packed weights overlap a tensor or the workspace");
        }
    }

    using Clock = std::chrono::steady_clock;
    ConvPhaseTimes* const times = sel.times;
    if (times != nullptr) *times = ConvPhaseTimes{};
    const bool avx = sel.backend == GemmBackend::Avx2Blocked;
    const float* const wdata = packed ? sel.packed : w.data;
    const i64 in_plane = static_cast<i64>(x.shape.dims[1]) * g.H * g.W;
    for (u32 n = 0; n < x.shape.dims[0]; ++n) {
        const float* xn = x.data + static_cast<i64>(n) * in_plane;
        float* yn = y.data + u64{n} * cout * P;
        // With profiling, one running timestamp: each phase is charged the time since the previous read, so the phases are measured (not derived
        // by subtraction) and add up to the elapsed time of the loop. Without profiling no clock is read.
        Clock::time_point prev;
        auto charge = [&](u64& slot) {
            const Clock::time_point now = Clock::now();
            slot += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - prev).count());
            prev = now;
        };
        if (times != nullptr) prev = Clock::now();
        for (u64 p0 = 0; p0 < P; p0 += bn) {
            const u64 np = std::min(bn, P - p0);
            for (u64 i = 0; i < cout; ++i) std::fill(yn + i * P + p0, yn + i * P + p0 + np, 0.0f);
            if (times != nullptr) charge(times->gemm_ns);
            for (u64 k0 = 0; k0 < K; k0 += bk) {
                const u64 kn = std::min(bk, K - k0);
                panel_raw(xn, g, k0, kn, p0, np, workspace);
                if (times != nullptr) charge(times->im2col_ns);
                if (avx) avx2::gemm_panel_accumulate(w.data + k0, K, cout, workspace, kn, np, yn + p0, P, sel.tiles.bm, sel.tiles.nr);
                else gemm_panel_accumulate(wdata, packed, K, k0, cout, workspace, kn, np, yn + p0, P, sel.tiles);
                if (times != nullptr) charge(times->gemm_ns);
            }
            for (u64 i = 0; i < cout; ++i) {
                float* yr = yn + i * P + p0;
                const float bi = bias.data[i];
                for (u64 j = 0; j < np; ++j) yr[j] += bi;
            }
            if (times != nullptr) charge(times->gemm_ns);
        }
    }
    return {};
}

}  // namespace convrt::runtime
