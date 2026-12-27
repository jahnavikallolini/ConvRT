#include "runtime/operators/conv_fused.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#include "runtime/cpu_features.h"
#include "runtime/operators/conv_common.h"
#include "runtime/operators/gemm_avx2_dispatch.h"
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

namespace {
constexpr u64 kSpatialUnit = 16;  // output positions are dealt out in runs of this length: one 16-wide register tile, one cache line of Y when the rows are aligned

// Distance between two workers' panels: the panel rounded up to a cache line, plus one line because the workspace itself need not be aligned.
u64 panel_stride(u64 panel) noexcept { return (panel + 15) / 16 * 16 + 16; }

Status workspace_need(u64 panel, u32 workers, u64& floats) noexcept {
    floats = panel;
    if (workers <= 1) return {};
    if (workers > kMaxWorkers || panel_stride(panel) > UINT64_MAX / sizeof(float) / workers) return make_error(StatusCode::InvalidShape, kOp, "the panels of %u workers are too large", workers);
    floats = panel_stride(panel) * workers;
    return {};
}
}  // namespace

Status fused_parallel_workspace_floats(const Shape& x, const Shape& w, const ConvAttrs& a, u32 panel_bn, u32 panel_bk, u32 workers, u64& floats) noexcept {
    u64 panel = 0;
    const Status st = fused_workspace_floats(x, w, a, panel_bn, panel_bk, panel);
    if (!st.ok()) return st;
    return workspace_need(panel, workers, floats);
}

bool fused_uses_spatial_partition(u64 P, u32 workers) noexcept {
    const u64 units = (P + kSpatialUnit - 1) / kSpatialUnit, largest = (units + workers - 1) / workers * kSpatialUnit;
    return P * 5 >= largest * workers * 4;
}

namespace {
using Clock = std::chrono::steady_clock;

// One batch element of one validated convolution.
struct Fused {
    Geo g;
    GemmBackend backend;
    bool avx, use_fma, packed;
    const float* weights;
    const float* bias;
    const float* x;
    float* y;
    u64 cout, bn, bk;
    GemmTiles tiles;

    void zero(u64 p0, u64 np, u64 r0, u64 r1) const noexcept {
        for (u64 i = r0; i < r1; ++i) std::fill(y + i * g.P + p0, y + i * g.P + p0 + np, 0.0f);
    }
    void add_bias(u64 p0, u64 np, u64 r0, u64 r1) const noexcept {
        for (u64 i = r0; i < r1; ++i) {
            float* yr = y + i * g.P + p0;
            const float bi = bias[i];
            for (u64 j = 0; j < np; ++j) yr[j] += bi;
        }
    }
    // Y[r0:r1, p0:p0+np) += B[r0:r1, k0:k0+kn) * panel; r0 is a multiple of tiles.bm
    void accumulate(const float* panel, u64 k0, u64 kn, u64 p0, u64 np, u64 r0, u64 r1) const noexcept {
        if (avx) avx2_accumulate_rows(backend, use_fma, weights, g.K, k0, kn, cout, r0, r1, panel, np, np, y + p0, g.P, tiles);
        else gemm_panel_accumulate(weights + r0 * g.K, packed, g.K, k0, r1 - r0, panel, kn, np, y + r0 * g.P + p0, g.P, tiles);
    }
};

// With profiling, one running timestamp: each phase is charged the time since the previous read, so the phases are measured (not derived by subtraction) and
// add up to the elapsed time of the loop. Without profiling no clock is read.
struct PhaseClock {
    ConvPhaseTimes* times;
    Clock::time_point prev;
    explicit PhaseClock(ConvPhaseTimes* t) noexcept : times(t) { if (times != nullptr) prev = Clock::now(); }
    u64 lap() noexcept {
        const Clock::time_point now = Clock::now();
        const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - prev).count());
        prev = now;
        return ns;
    }
    void panel() noexcept { if (times != nullptr) times->im2col_ns += lap(); }
    void gemm() noexcept { if (times != nullptr) times->gemm_ns += lap(); }
};

// The whole nest for the output positions [begin, end): the single-threaded convolution is the range [0, P).
void run_positions(const Fused& f, u64 begin, u64 end, float* panel, ConvPhaseTimes* times) noexcept {
    PhaseClock clock(times);
    for (u64 p0 = begin; p0 < end; p0 += f.bn) {
        const u64 np = std::min(f.bn, end - p0);
        f.zero(p0, np, 0, f.cout);
        clock.gemm();
        for (u64 k0 = 0; k0 < f.g.K; k0 += f.bk) {
            const u64 kn = std::min(f.bk, f.g.K - k0);
            panel_raw(f.x, f.g, k0, kn, p0, np, panel);
            clock.panel();
            f.accumulate(panel, k0, kn, p0, np, 0, f.cout);
            clock.gemm();
        }
        f.add_bias(p0, np, 0, f.cout);
        clock.gemm();
    }
}

struct SpatialJob {
    const Fused* f;
    float* workspace;
    u64 stride, units, chunk;
    u32 workers;
    Schedule schedule;
    ConvPhaseTimes* times;
    std::atomic<u64> next{0};

    static void work(void* ctx, u32 w) noexcept {
        SpatialJob& j = *static_cast<SpatialJob*>(ctx);
        for_each_part(j.schedule, w, j.workers, j.units, j.chunk, j.next, [&](u64 u0, u64 u1) {
            run_positions(*j.f, u0 * kSpatialUnit, std::min(j.f->g.P, u1 * kSpatialUnit), j.workspace + w * j.stride, w == 0 ? j.times : nullptr);
        });
    }
};

struct SharedPanelJob {
    const Fused* f;
    float* panel;
    u64 groups, group_chunk;
    ThreadPool* pool;
    Schedule schedule;
    ConvPhaseTimes* times;
    PhaseBarrier barrier;
    std::atomic<u64> next{0};

    SharedPanelJob(const Fused& fused, float* workspace, ThreadPool* p, Schedule s, ConvPhaseTimes* t) noexcept
        : f(&fused), panel(workspace), groups((fused.cout + fused.tiles.bm - 1) / fused.tiles.bm), group_chunk(chunk_length(groups, p->workers(), 4)), pool(p), schedule(s), times(t), barrier(p->workers()) {}

    void sync(u32 w, PhaseClock& clock) noexcept {
        const auto reset = [this]() noexcept { next.store(0, std::memory_order_relaxed); };
        if (!pool->stats_enabled()) {
            barrier.arrive(reset);
        } else {
            const Clock::time_point t0 = Clock::now();
            barrier.arrive(reset);
            pool->add_barrier_ns(w, static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count()));
        }
        if (clock.times != nullptr) clock.lap();  // waiting is charged to neither phase
    }

    static void work(void* ctx, u32 w) noexcept {
        SharedPanelJob& j = *static_cast<SharedPanelJob*>(ctx);
        const Fused& f = *j.f;
        const u32 workers = j.pool->workers();
        PhaseClock clock(w == 0 ? j.times : nullptr);
        for (u64 p0 = 0; p0 < f.g.P; p0 += f.bn) {
            const u64 np = std::min(f.bn, f.g.P - p0);
            for (u64 k0 = 0; k0 < f.g.K; k0 += f.bk) {
                const u64 kn = std::min(f.bk, f.g.K - k0);
                for_each_part(j.schedule, w, workers, kn, chunk_length(kn, workers, 4), j.next, [&](u64 a, u64 b) { panel_raw(f.x, f.g, k0 + a, b - a, p0, np, j.panel + a * np); });
                clock.panel();
                j.sync(w, clock);  // the panel is complete
                for_each_part(j.schedule, w, workers, j.groups, j.group_chunk, j.next, [&](u64 g0, u64 g1) {
                    const u64 r0 = g0 * f.tiles.bm, r1 = std::min(f.cout, g1 * f.tiles.bm);
                    if (k0 == 0) f.zero(p0, np, r0, r1);
                    f.accumulate(j.panel, k0, kn, p0, np, r0, r1);
                    if (k0 + kn == f.g.K) f.add_bias(p0, np, r0, r1);
                });
                clock.gemm();
                j.sync(w, clock);  // nobody reads the panel any more
            }
        }
    }
};
}  // namespace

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
    const bool packed = gemm_is_packed(sel.backend);
    if (!gemm_is_known(sel.backend) || sel.backend == GemmBackend::RowAxpy) {
        return make_error(StatusCode::InvalidParameter, kOp, "the fused convolution needs a blocked GEMM backend (not RowAxpy)");
    }
    st = validate_tiles(sel.tiles);
    if (!st.ok()) return st;
    st = check_panel_dims(sel.panel_bn, sel.panel_bk);
    if (!st.ok()) return st;
    if (gemm_needs_avx2(sel.backend)) {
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
    const u64 panel = need;
    const ParallelContext& par = sel.parallel;
    if (!schedule_is_known(par.schedule)) return make_error(StatusCode::InvalidParameter, kOp, "unknown schedule");
    st = workspace_need(panel, par.workers(), need);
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

    if (sel.times != nullptr) *sel.times = ConvPhaseTimes{};
    Fused f;
    f.g = g;
    f.backend = sel.backend;
    f.avx = gemm_needs_avx2(sel.backend);
    f.use_fma = gemm_wants_fma(sel.backend) && fma_supported();
    f.packed = packed;
    f.weights = packed ? sel.packed : w.data;
    f.bias = bias.data;
    f.cout = cout;
    f.bn = bn;
    f.bk = bk;
    f.tiles = sel.tiles;
    const bool parallel = par.use_for(cout, K, P), spatial = fused_uses_spatial_partition(P, par.workers());
    const i64 in_plane = static_cast<i64>(x.shape.dims[1]) * g.H * g.W;
    for (u32 n = 0; n < x.shape.dims[0]; ++n) {
        f.x = x.data + static_cast<i64>(n) * in_plane;
        f.y = y.data + u64{n} * cout * P;
        if (!parallel) {
            run_positions(f, 0, P, workspace, sel.times);
        } else if (spatial) {
            SpatialJob job;
            job.f = &f;
            job.workspace = workspace;
            job.stride = panel_stride(panel);
            job.units = (P + kSpatialUnit - 1) / kSpatialUnit;
            job.workers = par.workers();
            job.chunk = std::min(chunk_length(job.units, job.workers, 8), std::max<u64>(1, bn / kSpatialUnit));
            job.schedule = par.schedule;
            job.times = sel.times;
            st = par.pool->run(&SpatialJob::work, &job);
        } else {
            SharedPanelJob job(f, workspace, par.pool, par.schedule, sel.times);
            st = par.pool->run(&SharedPanelJob::work, &job);
        }
        if (!st.ok()) return st;
    }
    return {};
}

}  // namespace convrt::runtime
