#pragma once
// Panel accumulation kernels of the fused im2col + GEMM convolution (Phase 11). Raw (unvalidated) building blocks: callers are
// conv_fused.cpp (portable) and, through conv_fused.cpp only after the CPU and OS check, the AVX2 kernel declared in gemm_avx2.h.
//
// A panel is a dense row-major block Ap[kn][np] (leading dimension np) holding A[k0 : k0+kn, p0 : p0+np) of the im2col matrix. The
// kernels perform   Y[m][j] += sum over kk in [0, kn) of B[m][k0+kk] * Ap[kk][j]   for m in [0, M), j in [0, np), adding in ascending kk,
// i.e. exactly the per-element operation sequence of the corresponding block of gemm_bias_blocked (so, over the K blocks of a slab, the
// same ascending-k chain from the zeroed Y). y points at Y[0][p0] of a row-major Y with row stride ldy. No validation, no allocation.
#include "runtime/operators/gemm_blocked.h"

namespace convrt::runtime {

// Portable Blocked / PackedBlocked panel kernel (tiles.bm rows per group; tiles.nr 0, 8 or 16). For `packed`, `b` is the packed weight
// buffer of this convolution (gemm_pack_weights with tiles.bm) and K its reduction length; otherwise b is the row-major B[M][K].
void gemm_panel_accumulate(const float* b, bool packed, u64 K, u64 k0, u64 M, const float* panel, u64 kn, u64 np, float* y, u64 ldy, const GemmTiles& t) noexcept;

}  // namespace convrt::runtime
