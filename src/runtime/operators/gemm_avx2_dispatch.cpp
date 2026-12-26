#include "runtime/operators/gemm_avx2_dispatch.h"

#include "runtime/cpu_features.h"
#include "runtime/operators/gemm_avx2.h"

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

}  // namespace convrt::runtime
