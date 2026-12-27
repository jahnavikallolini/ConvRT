#pragma once
// Fused im2col + blocked GEMM convolution (Phase 11). Same function as conv_im2col() with a blocked GEMM, same bits, but the full im2col
// matrix A[K][P] is never stored: one small panel of it is built at a time, in a caller-owned workspace, and consumed by the GEMM while it is hot.
//
// Loop nest (the Phase 7/8 nest, with the A tile generated instead of read), per batch element:
//     for p0 in steps of BN                      spatial slab of np = min(BN, P-p0) output positions
//       zero Y[:, p0 : p0+np)
//       for k0 in steps of BK                    reduction block of kn = min(BK, K-k0)
//         build the panel Ap = A[k0 : k0+kn, p0 : p0+np)       (once; reused by every row group below)
//         for each group of bm output channels:  Y[rows, slab] += B[rows, k0:k0+kn) * Ap
//       add the bias to the slab
// Every Y[m][p] is therefore accumulated as ((0 + b0*a0) + b1*a1) + ... in ascending k and the bias is added last, exactly as in gemm_bias_blocked
// and gemm_bias_avx2, for any BN, BK, bm and nr: the results are bit-identical to them (and to Direct) for finite weights and inputs.
//
// With a thread pool (Phase 14, FusedSelection::parallel) every output element is still computed by one worker with that same sequence of operations, so the
// bits do not change. One of two partitionings is used per convolution (fused_uses_spatial_partition):
//   spatial  each worker owns a set of output positions and runs the nest above on them with a private panel. No synchronisation inside the convolution, every
//            panel is built once, by the worker that uses it.
//   shared   for convolutions with too few output positions to share out evenly: all workers build one shared panel together (disjoint panel rows), then each
//            computes its own output channels from it; a barrier separates the two phases of every panel.
//
// Panel layout. Ap is row-major with leading dimension np: Ap[kk*np + j] = A[k0+kk][p0+j]; A[k][p] is defined in conv_im2col.h. Its size is
// kn*np <= min(BK,K) * min(BN,P) floats; the workspace of a convolution is that product, and a network needs the maximum over its convolutions.
#include "runtime/operators/conv_im2col.h"

namespace convrt::runtime {

inline constexpr u32 kDefaultPanelBn = 128;  // spatial positions per panel (the Phase 7 slab width)
inline constexpr u32 kDefaultPanelBk = 256;  // reduction steps per panel (128 KiB panel with bn = 128; chosen by the interleaved sweep in docs/PHASE11.md)

struct FusedSelection {
    GemmBackend backend = GemmBackend::Blocked;  // any backend except RowAxpy, which has no panel form and is rejected
    GemmTiles tiles;                             // bm and nr are used; tiles.bn and tiles.bk are NOT (the panel size below is)
    u32 panel_bn = kDefaultPanelBn;
    u32 panel_bk = kDefaultPanelBk;
    const float* packed = nullptr;               // PackedBlocked: gemm_pack_weights() of this convolution's weights with tiles.bm;
                                                 // Avx2Packed, Avx2PackedFma: gemm_pack_weights_blocks() with tiles.bm and panel_bk
    u64 packed_count = 0;
    ConvPhaseTimes* times = nullptr;             // profiling only: im2col_ns = panel generation, gemm_ns = zeroing + panel GEMM + bias
                                                 // (with several workers: the calling thread's own share of both, without its waiting time)
    ParallelContext parallel;                    // Phase 14: a pool makes the workspace requirement fused_parallel_workspace_floats(..., pool->workers())
};

// Floats of panel workspace conv_fused needs for this convolution: min(panel_bk, K) * min(panel_bn, P). Validates the shapes like conv_output_shape.
Status fused_workspace_floats(const Shape& x, const Shape& w, const model::ConvAttrs& a, u32 panel_bn, u32 panel_bk, u64& floats) noexcept;

// The same for a pool of `workers` threads: one private panel each, padded so that no two of them share a cache line. Equal to the above for one worker.
Status fused_parallel_workspace_floats(const Shape& x, const Shape& w, const model::ConvAttrs& a, u32 panel_bn, u32 panel_bk, u32 workers, u64& floats) noexcept;
// Whether a convolution with P output positions is partitioned by position (true) or by channel with a shared panel (false): by position whenever an even split
// into runs of 16 positions (one register tile) keeps the average worker at least 80 % as loaded as the most loaded one.
bool fused_uses_spatial_partition(u64 P, u32 workers) noexcept;

// Writes A[k0 : k0+kn, p0 : p0+np) of batch element n into out[0 .. kn*np) as the dense row-major panel described above. out_count must equal kn*np,
// the ranges must lie inside [0,K) x [0,P), out must not overlap x. No allocation; on failure nothing is written. Bit-identical to the corresponding
// slice of im2col() / im2col_optimised().
Status im2col_panel(const TensorView& x, const model::ConvAttrs& a, u32 n, u64 k0, u64 kn, u64 p0, u64 np, float* out, u64 out_count) noexcept;

// Same contract and validation as conv_im2col(): `workspace` (caller-owned, at least fused_workspace_floats floats) must not overlap any tensor
// or the packed weights. Nothing is written to y on failure. AVX2 is used only for the Avx2* backends, after the CPU and OS check
// (Unsupported otherwise, before the first write).
Status conv_fused(const TensorView& x, const TensorView& w, const TensorView& bias, const model::ConvAttrs& attrs, const MutableTensorView& y,
                  float* workspace, u64 workspace_count, const FusedSelection& sel) noexcept;

}  // namespace convrt::runtime
