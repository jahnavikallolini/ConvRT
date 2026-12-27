#pragma once
// Portable entry points of the optional AVX2 GEMMs. This header and its .cpp are compiled without /arch:AVX2; the raw kernels live in separate
// /arch:AVX2 translation units: gemm_avx2.cpp (Phase 8, unpacked, no FMA), gemm_avx2_packed.cpp (Phase 12, packed weights, no FMA) and gemm_fma.cpp
// (Phase 12, FMA, packed and unpacked). gemm_bias_avx2() and gemm_bias_avx2_variant() validate everything and check CPU and OS support before calling them.
// The kernels without FMA give the same bits as gemm_bias_blocked with the register-tile kernel; the FMA kernels do not (docs/PHASE12.md).
#include "runtime/operators/gemm_blocked.h"

namespace convrt::runtime {

// Y = B*A + bias, B[M][K] unpacked, A[K][P], Y[M][P]. tiles.nr must be 8 or 16 (the AVX2 vector width is 8; tiles.nr = 0, the
// streaming kernel, is not provided here). Errors: Unsupported (no AVX2/YMM support; checked first, before anything else is
// touched), InvalidParameter (tiles), InvalidShape, NullPointer, Aliasing. On failure nothing is written.
Status gemm_bias_avx2(const float* b, u64 m, u64 k, const float* a, u64 p, const float* bias, float* y, const GemmTiles& tiles) noexcept;

// Phase 12: the experimental variants Avx2Fma, Avx2Packed and Avx2PackedFma (gemm_blocked.h). Same contract, loop nest and error codes as gemm_bias_avx2.
// `weights` is the row-major B[M][K] (weights_count = m*k) for Avx2Fma, or gemm_pack_weights_blocks(..., tiles.bm, tiles.bk) output (weights_count =
// gemm_packed_floats) for the packed ones. If the CPU has AVX2 but not FMA, the FMA variants run the corresponding non-FMA kernel.
Status gemm_bias_avx2_variant(GemmBackend backend, const float* weights, u64 weights_count, u64 m, u64 k, const float* a, u64 p, const float* bias, float* y,
                              const GemmTiles& tiles) noexcept;

// One reduction block of any AVX2 backend: Y[r][j] += sum over kk in [0, kn) of B[r][k0+kk] * A[kk][j], r in [0, m), j in [0, np). UNVALIDATED building block of
// gemm_bias_avx2_variant and conv_fused; the caller has checked avx2_supported() and passes use_fma = fma_supported() (ignored by the non-FMA backends).
// `weights` as above, with blocks of `bk` reduction steps (k0 is a multiple of bk). Avx2Blocked, and Avx2Fma without FMA, need lda == np (a dense panel).
void avx2_accumulate_block(GemmBackend backend, bool use_fma, const float* weights, u64 k, u64 k0, u64 kn, u64 m, const float* a, u64 lda, u64 np, float* y, u64 ldy,
                           const GemmTiles& tiles) noexcept;

// Phase 14: the same for the output rows [r0, r1) only, r0 a multiple of tiles.bm. `m` is still the row count of the whole matrix (the packed layout depends on
// it) and `y` still points at row 0. Different row ranges write disjoint memory, so they may run on different threads. avx2_accumulate_block is [0, m).
void avx2_accumulate_rows(GemmBackend backend, bool use_fma, const float* weights, u64 k, u64 k0, u64 kn, u64 m, u64 r0, u64 r1, const float* a, u64 lda, u64 np, float* y,
                          u64 ldy, const GemmTiles& tiles) noexcept;

// Phase 14: rows [r0, r1) of gemm_bias_avx2_variant for the packed backends (whose sub-matrices are not contiguous). UNVALIDATED: gemm_bias_parallel() has checked
// the whole call. All pointers are those of the whole matrices.
void gemm_bias_avx2_packed_rows(GemmBackend backend, const float* packed, u64 m, u64 r0, u64 r1, u64 k, const float* a, u64 p, const float* bias, float* y,
                                const GemmTiles& tiles) noexcept;

}  // namespace convrt::runtime
