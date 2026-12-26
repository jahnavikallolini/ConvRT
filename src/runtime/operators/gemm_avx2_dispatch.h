#pragma once
// Portable entry point of the optional AVX2 GEMM (Phase 8). Validates everything, checks CPU and OS support, then calls the raw kernel
// in gemm_avx2.cpp (the only /arch:AVX2 translation unit). Same function as gemm_bias_blocked with the register-tile kernel, same bits.
#include "runtime/operators/gemm_blocked.h"

namespace convrt::runtime {

// Y = B*A + bias, B[M][K] unpacked, A[K][P], Y[M][P]. tiles.nr must be 8 or 16 (the AVX2 vector width is 8; tiles.nr = 0, the
// streaming kernel, is not provided here). Errors: Unsupported (no AVX2/YMM support; checked first, before anything else is
// touched), InvalidParameter (tiles), InvalidShape, NullPointer, Aliasing. On failure nothing is written.
Status gemm_bias_avx2(const float* b, u64 m, u64 k, const float* a, u64 p, const float* bias, float* y, const GemmTiles& tiles) noexcept;

}  // namespace convrt::runtime
