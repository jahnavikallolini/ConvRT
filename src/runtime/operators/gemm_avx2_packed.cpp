// Packed-weight AVX2 kernel without FMA (Phase 12). Compiled with /arch:AVX2 for this file only; same isolation rules as gemm_avx2.cpp
// (only <immintrin.h> and <cstdint>, internal linkage except the one entry point, called only after the CPU and OS check).
#include "runtime/operators/gemm_avx2_variants.h"

#include <immintrin.h>

#pragma fp_contract(off)  // the multiply and the add must stay two roundings: this kernel is bit-identical to gemm_avx2.cpp

#define CONVRT_MADD(acc, b, a) _mm256_add_ps((acc), _mm256_mul_ps((b), (a)))

namespace convrt::runtime::avx2 {
#include "runtime/operators/gemm_avx2_tiles.inl"

void accumulate_packed(const float* b, u64 group_stride, u64 m, const float* a, u64 lda, u64 kn, u64 np, float* y, u64 ldy, std::uint32_t bm, std::uint32_t nr) {
    vrows<true>(b, group_stride, m, a, lda, kn, np, y, ldy, bm, nr);
}
}  // namespace convrt::runtime::avx2
