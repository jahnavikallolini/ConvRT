#include "runtime/operators/gemm_avx2_dispatch.h"

#include <algorithm>

#include "runtime/cpu_features.h"
#include "runtime/operators/gemm_avx2.h"
#include "runtime/operators/gemm_avx2_variants.h"

namespace convrt::runtime {

namespace {
bool dims_fit(u64 r, u64 c) { return r != 0 && c != 0 && r <= kMaxElements && c <= kMaxElements && r <= kMaxElements / c && r * c <= UINT64_MAX / sizeof(float); }
}  // namespace

Status gemm_bias_avx2(const float* b, u64 m, u64 k, const float* a, u64 p, const float* bias, float* y, const GemmTiles& tiles) noexcept {
    if (!avx2_supported()) return make_error(StatusCode::Unsupported, "Gemm", "the AVX2 GEMM needs a CPU and OS with AVX2 and YMM state support");
    Status st = validate_tiles(tiles);
    if (!st.ok()) return st;
    if (tiles.nr != 8 && tiles.nr != 16) return make_error(StatusCode::InvalidParameter, "Gemm", "the AVX2 GEMM needs tile nr 8 or 16, got %u", tiles.nr);
    if (!dims_fit(k, p) || !dims_fit(m, p) || !dims_fit(m, k)) {
        return make_error(StatusCode::InvalidShape, "Gemm", "matrix dimensions %llu x %llu x %llu are empty or too large", static_cast<unsigned long long>(m),
                          static_cast<unsigned long long>(k), static_cast<unsigned long long>(p));
    }
    if (b == nullptr || a == nullptr || bias == nullptr || y == nullptr) return make_error(StatusCode::NullPointer, "Gemm", "null matrix pointer");
    if (ranges_overlap(y, m * p, b, m * k) || ranges_overlap(y, m * p, a, k * p) || ranges_overlap(y, m * p, bias, m)) {
        return make_error(StatusCode::Aliasing, "Gemm", "the output overlaps an input matrix");
    }
    avx2::gemm_bias(b, m, k, a, p, bias, y, tiles.bm, tiles.bn, tiles.bk, tiles.nr);
    return {};
}

void avx2_accumulate_block(GemmBackend backend, bool use_fma, const float* w, u64 k, u64 k0, u64 kn, u64 m, const float* a, u64 lda, u64 np, float* y, u64 ldy,
                           const GemmTiles& t) noexcept {
    avx2_accumulate_rows(backend, use_fma, w, k, k0, kn, m, 0, m, a, lda, np, y, ldy, t);
}

void avx2_accumulate_rows(GemmBackend backend, bool use_fma, const float* w, u64 k, u64 k0, u64 kn, u64 m, u64 r0, u64 r1, const float* a, u64 lda, u64 np, float* y, u64 ldy,
                          const GemmTiles& t) noexcept {
    const u64 n = r1 - r0;
    y += r0 * ldy;
    const bool fma_kernel = use_fma && gemm_wants_fma(backend);
    if (gemm_is_packed_avx2(backend)) {
        const u64 bm = t.bm, rows = (m + bm - 1) / bm * bm;
        const float* block = w + k0 * rows + r0 * kn;  // block-major layout: every earlier block holds rows * bk floats, every earlier row of this one kn
        if (fma_kernel) fma::accumulate_packed(block, bm * kn, n, a, lda, kn, np, y, ldy, t.bm, t.nr);
        else avx2::accumulate_packed(block, bm * kn, n, a, lda, kn, np, y, ldy, t.bm, t.nr);
    } else if (fma_kernel) {
        fma::accumulate(w + r0 * k + k0, k, n, a, lda, kn, np, y, ldy, t.bm, t.nr);
    } else {
        avx2::gemm_panel_accumulate(w + r0 * k + k0, k, n, a, kn, np, y, ldy, t.bm, t.nr);
    }
}

namespace {
// The loop nest of the Phase 12 variants for the output rows [r0, r1).
void variant_nest(GemmBackend backend, bool use_fma, const float* w, u64 m, u64 r0, u64 r1, u64 k, const float* a, u64 p, const float* bias, float* y, const GemmTiles& tiles) noexcept {
    const u64 bn = tiles.bn, bk = tiles.bk;
    for (u64 p0 = 0; p0 < p; p0 += bn) {
        const u64 np = std::min(bn, p - p0);
        for (u64 i = r0; i < r1; ++i) std::fill(y + i * p + p0, y + i * p + p0 + np, 0.0f);
        for (u64 k0 = 0; k0 < k; k0 += bk) {
            avx2_accumulate_rows(backend, use_fma, w, k, k0, std::min(bk, k - k0), m, r0, r1, a + k0 * p + p0, p, np, y + p0, p, tiles);
        }
        for (u64 i = r0; i < r1; ++i) {
            float* yr = y + i * p + p0;
            const float bi = bias[i];
            for (u64 j = 0; j < np; ++j) yr[j] += bi;
        }
    }
}
}  // namespace

void gemm_bias_avx2_packed_rows(GemmBackend backend, const float* packed, u64 m, u64 r0, u64 r1, u64 k, const float* a, u64 p, const float* bias, float* y,
                                const GemmTiles& tiles) noexcept {
    variant_nest(backend, fma_supported(), packed, m, r0, r1, k, a, p, bias, y, tiles);
}

Status gemm_bias_avx2_variant(GemmBackend backend, const float* w, u64 w_count, u64 m, u64 k, const float* a, u64 p, const float* bias, float* y, const GemmTiles& tiles) noexcept {
    if (!avx2_supported()) return make_error(StatusCode::Unsupported, "Gemm", "the AVX2 GEMM needs a CPU and OS with AVX2 and YMM state support");
    if (backend != GemmBackend::Avx2Fma && !gemm_is_packed_avx2(backend)) return make_error(StatusCode::InvalidParameter, "Gemm", "not a Phase 12 AVX2 GEMM variant");
    Status st = validate_tiles(tiles);
    if (!st.ok()) return st;
    if (tiles.nr != 8 && tiles.nr != 16) return make_error(StatusCode::InvalidParameter, "Gemm", "the AVX2 GEMM needs tile nr 8 or 16, got %u", tiles.nr);
    if (!dims_fit(k, p) || !dims_fit(m, p) || !dims_fit(m, k)) {
        return make_error(StatusCode::InvalidShape, "Gemm", "matrix dimensions %llu x %llu x %llu are empty or too large", static_cast<unsigned long long>(m),
                          static_cast<unsigned long long>(k), static_cast<unsigned long long>(p));
    }
    u64 need = m * k;
    if (gemm_is_packed(backend)) {
        st = gemm_packed_floats(m, k, tiles.bm, need);
        if (!st.ok()) return st;
    }
    if (w == nullptr || a == nullptr || bias == nullptr || y == nullptr) return make_error(StatusCode::NullPointer, "Gemm", "null matrix pointer");
    if (w_count != need) {
        return make_error(StatusCode::InvalidShape, "Gemm", "the weights hold %llu floats but %llu are needed", static_cast<unsigned long long>(w_count), static_cast<unsigned long long>(need));
    }
    if (ranges_overlap(y, m * p, w, need) || ranges_overlap(y, m * p, a, k * p) || ranges_overlap(y, m * p, bias, m)) {
        return make_error(StatusCode::Aliasing, "Gemm", "the output overlaps an input matrix");
    }
    const bool use_fma = fma_supported();
    if (backend == GemmBackend::Avx2Fma && !use_fma) {  // AVX2 without FMA: the Phase 8 kernel
        avx2::gemm_bias(w, m, k, a, p, bias, y, tiles.bm, tiles.bn, tiles.bk, tiles.nr);
        return {};
    }
    variant_nest(backend, use_fma, w, m, 0, m, k, a, p, bias, y, tiles);
    return {};
}

}  // namespace convrt::runtime
