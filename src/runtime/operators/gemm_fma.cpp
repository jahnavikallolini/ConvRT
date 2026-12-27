// FMA kernels (Phase 12, experimental). The ONLY translation unit with FMA instructions. MSVC has no separate FMA switch: /arch:AVX2, applied to
// this file alone, enables the VEX encoding and the FMA intrinsics. Reached only when fma_supported() is true (cpu_features.h).
//
// Each step is acc = round(acc + b*a) with ONE rounding instead of two, so the results differ from every other GEMM backend in the last bits.
// The order (ascending k from 0, bias added last) is unchanged, so all FMA variants - any tile, panel or packing - agree with each other bit for bit.
#include "runtime/operators/gemm_avx2_variants.h"

#include <immintrin.h>

#define CONVRT_MADD(acc, b, a) _mm256_fmadd_ps((b), (a), (acc))

namespace convrt::runtime::fma {
#include "runtime/operators/gemm_avx2_tiles.inl"

void accumulate(const float* b, u64 ldb, u64 m, const float* a, u64 lda, u64 kn, u64 np, float* y, u64 ldy, std::uint32_t bm, std::uint32_t nr) {
    vrows<false>(b, ldb, m, a, lda, kn, np, y, ldy, bm, nr);
}
void accumulate_packed(const float* b, u64 group_stride, u64 m, const float* a, u64 lda, u64 kn, u64 np, float* y, u64 ldy, std::uint32_t bm, std::uint32_t nr) {
    vrows<true>(b, group_stride, m, a, lda, kn, np, y, ldy, bm, nr);
}
}  // namespace convrt::runtime::fma
