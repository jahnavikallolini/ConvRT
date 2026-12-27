#pragma once
// Cache-blocked scalar GEMM (Phase 7). Computes the same function as gemm_bias_rowmajor (conv_im2col.h):
//     Y[m][p] = (sum over k of B[m][k]*A[k][p], accumulated in increasing k from 0.0f) + bias[m]
// with B[M][K], A[K][P], Y[M][P] row-major FP32. Every kernel here keeps that per-element accumulation order, so the
// results are bit-identical to the reference for any inputs (see docs/PHASE7.md). Plain C++17: no intrinsics, no
// inline assembly, no architecture flags. Whatever SIMD appears comes from the compiler's own auto-vectorizer.
//
// Loop structure (both Blocked and Packed):
//     for p0 in steps of BN            zero the Y column slab Y[:, p0 : p0+BN)
//       for k0 in steps of BK            the A tile A[k0 : k0+BK, p0 : p0+BN) is reused by every row group below
//         for m0 in steps of BM          rows m0 .. m0+BM-1
//           Y[rows, slab] += B[rows, k0:k0+BK) * A[k0:k0+BK, slab)
//       add bias to the slab
// No kernel allocates: the Y slab is accumulated in the output itself, so no extra workspace is needed.
#include "runtime/tensor.h"

namespace convrt::runtime {

// Avx2Blocked (Phase 8) is the explicit-intrinsics register-tile kernel in gemm_avx2.cpp; optional, never a default (gemm_avx2_dispatch.h).
// Phase 12 (experimental, explicit selection only): Avx2Fma is Avx2Blocked with fused multiply-add (results differ in the last bits; on a CPU with AVX2
// but no FMA it runs the Avx2Blocked kernel); Avx2Packed is Avx2Blocked reading block-major packed weights (bit-identical); Avx2PackedFma is both.
enum class GemmBackend { RowAxpy, Blocked, PackedBlocked, Avx2Blocked, Avx2Fma, Avx2Packed, Avx2PackedFma };
constexpr bool gemm_is_known(GemmBackend b) noexcept { return b >= GemmBackend::RowAxpy && b <= GemmBackend::Avx2PackedFma; }
constexpr bool gemm_needs_avx2(GemmBackend b) noexcept { return b >= GemmBackend::Avx2Blocked && b <= GemmBackend::Avx2PackedFma; }
constexpr bool gemm_wants_fma(GemmBackend b) noexcept { return b == GemmBackend::Avx2Fma || b == GemmBackend::Avx2PackedFma; }
constexpr bool gemm_is_packed_avx2(GemmBackend b) noexcept { return b == GemmBackend::Avx2Packed || b == GemmBackend::Avx2PackedFma; }
constexpr bool gemm_is_packed(GemmBackend b) noexcept { return b == GemmBackend::PackedBlocked || gemm_is_packed_avx2(b); }
const char* to_string(GemmBackend b) noexcept;

struct GemmTiles {
    // The defaults are the measured winner of the Phase 7 tile search (docs/PHASE7.md).
    u32 bm = 3;    // rows of Y computed together (1..kMaxGemmBm); also the packed-panel height
    u32 bn = 128;  // columns of Y (spatial positions) per slab
    u32 bk = 512;  // reduction steps per block
    u32 nr = 16;   // 0: streaming kernel (y rows updated in memory per k); 8 or 16: register-tile kernel
                   // (a bm x nr accumulator tile is kept in a local array across the k block)
};
inline constexpr u32 kMaxGemmBm = 8;
inline constexpr u32 kMaxGemmTile = u32{1} << 20;  // bn, bk upper bound (keeps every loop bound far from overflow)

// Checks bm in [1, kMaxGemmBm], bn and bk in [1, kMaxGemmTile], nr in {0, 8, 16}.
Status validate_tiles(const GemmTiles& t) noexcept;

// Y = B*A + bias, unpacked B (the model's own [Cout][K] weights). `y` must not overlap b, a or bias. On failure nothing is written.
Status gemm_bias_blocked(const float* b, u64 m, u64 k, const float* a, u64 p, const float* bias, float* y, const GemmTiles& tiles) noexcept;

// Weight packing. B is stored as ceil(M/bm) panels of bm rows; panel q holds, for every k, the bm values
// B[q*bm + 0..bm-1][k] contiguously: packed[(q*K + k)*bm + i]. Rows past M (in the last panel) are zero.
Status gemm_packed_floats(u64 m, u64 k, u32 bm, u64& floats) noexcept;
Status gemm_pack_weights(const float* b, u64 m, u64 k, u32 bm, float* out, u64 out_count) noexcept;  // out_count must equal gemm_packed_floats
// Block-major packing for the packed AVX2 kernels (Phase 12). Same size (gemm_packed_floats) and same bm-wide interleaving, but the reduction blocks are
// outermost, which is the order the loop nest reads them in: with R = ceil(M/bm)*bm, k0 a multiple of bk and kn = min(bk, K-k0),
//   out[k0*R + q*bm*kn + kk*bm + i] = B[q*bm + i][k0 + kk]   (0 for rows past M).
Status gemm_pack_weights_blocks(const float* b, u64 m, u64 k, u32 bm, u32 bk, float* out, u64 out_count) noexcept;
// Y = B*A + bias with B pre-packed by gemm_pack_weights using tiles.bm. `packed_count` must equal gemm_packed_floats(m, k, tiles.bm).
Status gemm_bias_packed(const float* packed, u64 packed_count, u64 m, u64 k, const float* a, u64 p, const float* bias, float* y,
                        const GemmTiles& tiles) noexcept;

}  // namespace convrt::runtime
