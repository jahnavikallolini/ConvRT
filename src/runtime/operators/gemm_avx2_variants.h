#pragma once
// RAW kernels of Phase 12: FMA and packed-weight variants of the AVX2 panel accumulation. Like gemm_avx2.h this header has no project types and no
// intrinsics. The kernels validate nothing and check no CPU feature: call them only through gemm_avx2_dispatch.h / conv_fused.cpp, which do both.
//
// All of them compute   Y[r][j] += sum over kk in [0, kn) of B[r][kk] * A[kk][j]   for r in [0, m), j in [0, np), adding in ascending kk.
//   a    A[0][0] of the block, row stride lda (the full im2col matrix: lda = P; a fused panel: lda = np)
//   y    Y[0][0] of the block, row stride ldy
//   bm   rows per group (1..8), nr 8 or 16 columns per register tile
// Unpacked B: b = &B[0][k0], row stride ldb.
// Packed B:   group q (rows q*bm ..) starts at b + q*group_stride and holds, for each kk, bm consecutive values: b[q*group_stride + kk*bm + i].
//             With group_stride = bm*kn that is one block of the block-major layout (gemm_pack_weights_blocks); with group_stride = bm*K and
//             b advanced by k0*bm it is the Phase 7 layout (gemm_pack_weights).
#include <cstdint>

namespace convrt::runtime::avx2 {  // gemm_avx2_packed.cpp: separate multiply and add, bit-identical to gemm_avx2.cpp
void accumulate_packed(const float* b, std::uint64_t group_stride, std::uint64_t m, const float* a, std::uint64_t lda, std::uint64_t kn, std::uint64_t np, float* y,
                       std::uint64_t ldy, std::uint32_t bm, std::uint32_t nr);
}  // namespace convrt::runtime::avx2

namespace convrt::runtime::fma {  // gemm_fma.cpp: the ONLY translation unit that contains FMA instructions; one rounding per step, so NOT bit-identical
void accumulate(const float* b, std::uint64_t ldb, std::uint64_t m, const float* a, std::uint64_t lda, std::uint64_t kn, std::uint64_t np, float* y, std::uint64_t ldy,
                std::uint32_t bm, std::uint32_t nr);
void accumulate_packed(const float* b, std::uint64_t group_stride, std::uint64_t m, const float* a, std::uint64_t lda, std::uint64_t kn, std::uint64_t np, float* y,
                       std::uint64_t ldy, std::uint32_t bm, std::uint32_t nr);
}  // namespace convrt::runtime::fma
