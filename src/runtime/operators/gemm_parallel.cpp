#include "runtime/operators/gemm_parallel.h"

#include "runtime/cpu_features.h"
#include "runtime/operators/conv_im2col.h"
#include "runtime/operators/gemm_avx2_dispatch.h"

namespace convrt::runtime {

const char* to_string(Schedule s) noexcept {
    switch (s) {
        case Schedule::Contiguous: return "static";
        case Schedule::RoundRobin: return "roundrobin";
        case Schedule::Dynamic: return "dynamic";
    }
    return "unknown";
}

namespace {
constexpr const char* kOp = "Gemm";

struct Call {
    GemmBackend backend;
    const float* b;
    u64 m, k;
    const float* a;
    u64 p;
    const float* bias;
    float* y;
    GemmTiles tiles;
};

// Rows [r0, r1) of the product, r0 a multiple of tiles.bm. All of these are the single-threaded entry points on a sub-matrix.
Status rows(const Call& c, u64 r0, u64 r1) noexcept {
    const u64 n = r1 - r0;
    const float* const b = c.b + r0 * c.k;  // row-major B, and the group-major packing (whole groups of bm rows are bm*K floats)
    const float* const bias = c.bias + r0;
    float* const y = c.y + r0 * c.p;
    switch (c.backend) {
        case GemmBackend::RowAxpy: return gemm_bias_rowmajor(b, n, c.k, c.a, c.p, bias, y);
        case GemmBackend::Blocked: return gemm_bias_blocked(b, n, c.k, c.a, c.p, bias, y, c.tiles);
        case GemmBackend::PackedBlocked: return gemm_bias_packed(b, (n + c.tiles.bm - 1) / c.tiles.bm * c.tiles.bm * c.k, n, c.k, c.a, c.p, bias, y, c.tiles);
        case GemmBackend::Avx2Blocked: return gemm_bias_avx2(b, n, c.k, c.a, c.p, bias, y, c.tiles);
        case GemmBackend::Avx2Fma: return gemm_bias_avx2_variant(c.backend, b, n * c.k, n, c.k, c.a, c.p, bias, y, c.tiles);
        case GemmBackend::Avx2Packed:
        case GemmBackend::Avx2PackedFma: gemm_bias_avx2_packed_rows(c.backend, c.b, c.m, r0, r1, c.k, c.a, c.p, c.bias, c.y, c.tiles); return {};
    }
    return make_error(StatusCode::InvalidParameter, kOp, "unknown GEMM backend");
}

bool fits(u64 r, u64 c) { return r != 0 && c != 0 && r <= kMaxElements && c <= kMaxElements && r <= kMaxElements / c; }

Status validate(const Call& c, u64 count) noexcept {
    if (!gemm_is_known(c.backend)) return make_error(StatusCode::InvalidParameter, kOp, "unknown GEMM backend");
    if (gemm_needs_avx2(c.backend)) {
        if (!avx2_supported()) return make_error(StatusCode::Unsupported, kOp, "the AVX2 GEMM needs a CPU and OS with AVX2 and YMM state support");
        if (c.tiles.nr != 8 && c.tiles.nr != 16) return make_error(StatusCode::InvalidParameter, kOp, "the AVX2 GEMM needs tile nr 8 or 16, got %u", c.tiles.nr);
    }
    Status st = validate_tiles(c.tiles);
    if (!st.ok()) return st;
    if (!fits(c.k, c.p) || !fits(c.m, c.p) || !fits(c.m, c.k)) {
        return make_error(StatusCode::InvalidShape, kOp, "matrix dimensions %llu x %llu x %llu are empty or too large", static_cast<unsigned long long>(c.m),
                          static_cast<unsigned long long>(c.k), static_cast<unsigned long long>(c.p));
    }
    u64 need = c.m * c.k;
    if (gemm_is_packed(c.backend)) {
        st = gemm_packed_floats(c.m, c.k, c.tiles.bm, need);
        if (!st.ok()) return st;
    }
    if (c.b == nullptr || c.a == nullptr || c.bias == nullptr || c.y == nullptr) return make_error(StatusCode::NullPointer, kOp, "null matrix pointer");
    if (count != need) {
        return make_error(StatusCode::InvalidShape, kOp, "the weights hold %llu floats but %llu are needed", static_cast<unsigned long long>(count), static_cast<unsigned long long>(need));
    }
    if (ranges_overlap(c.y, c.m * c.p, c.b, need) || ranges_overlap(c.y, c.m * c.p, c.a, c.k * c.p) || ranges_overlap(c.y, c.m * c.p, c.bias, c.m)) {
        return make_error(StatusCode::Aliasing, kOp, "the output overlaps an input matrix");
    }
    return {};
}

struct Shared {
    const Call* call;
    Schedule schedule;
    u32 workers;
    u64 groups, chunk;
    std::atomic<u64> next{0};
    std::atomic<bool> failed{false};
    Status error;  // written by the first worker that fails, read after the job
};
}  // namespace

Status gemm_bias_parallel(const ParallelContext& ctx, GemmBackend backend, const float* weights, u64 weights_count, u64 m, u64 k, const float* a, u64 p, const float* bias,
                          float* y, const GemmTiles& tiles) noexcept {
    const Call c{backend, weights, m, k, a, p, bias, y, backend == GemmBackend::RowAxpy ? GemmTiles{} : tiles};
    Status st = validate(c, weights_count);
    if (!st.ok()) return st;
    if (!schedule_is_known(ctx.schedule)) return make_error(StatusCode::InvalidParameter, kOp, "unknown schedule");
    const u64 bm = c.tiles.bm, groups = (m + bm - 1) / bm;
    if (groups < 2 || !ctx.use_for(m, k, p)) return rows(c, 0, m);
    Shared s;
    s.call = &c;
    s.schedule = ctx.schedule;
    s.workers = ctx.workers();
    s.groups = groups;
    s.chunk = chunk_length(groups, s.workers, 4);
    st = ctx.pool->run(
        [](void* p_, u32 w) noexcept {
            Shared& sh = *static_cast<Shared*>(p_);
            const u64 gm = sh.call->tiles.bm;
            for_each_part(sh.schedule, w, sh.workers, sh.groups, sh.chunk, sh.next, [&](u64 g0, u64 g1) {
                const Status r = rows(*sh.call, g0 * gm, std::min(sh.call->m, g1 * gm));
                if (!r.ok() && !sh.failed.exchange(true)) sh.error = r;  // cannot happen after validate(); reported rather than ignored
            });
        },
        &s);
    if (!st.ok()) return st;
    return s.failed.load() ? s.error : Status{};
}

}  // namespace convrt::runtime
