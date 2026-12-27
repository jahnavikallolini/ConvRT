#pragma once
// im2col + scalar GEMM convolution (Phase 6). An alternative to the direct conv() of operators.h; same semantics
// (ONNX cross-correlation, group 1, bias required) and, as it happens, the same bits (see docs/PHASE6.md).
//
// Layout. For one batch element n, im2col writes the row-major matrix A[K][P] (A[k*P + p]) with
//     K = Cin*Kh*Kw,  k = (ci*Kh + kh)*Kw + kw      (the weight tensor's own flattening order)
//     P = Hout*Wout,  p = oh*Wout + ow
// A[k][p] = x[n][ci][oh*sh - pad_top + kh*dil_h][ow*sw - pad_left + kw*dil_w], or 0 where that coordinate is padding.
// The weights [Cout,Cin,Kh,Kw] are already the row-major matrix B[Cout][K], so Y[Cout][P] = B * A is exactly the NCHW
// output slice of batch element n: no remapping is needed.
#include "runtime/operators/gemm_blocked.h"
#include "runtime/operators/operators.h"
#include "runtime/operators/parallel.h"

namespace convrt::runtime {

// Phase 11: FusedIm2ColGemm builds the im2col matrix one panel at a time inside the blocked GEMM (conv_fused.h); it never stores the full matrix.
enum class ConvBackend { Direct, Im2Col, FusedIm2ColGemm };
// Phase 9: which routine fills the im2col matrix. Reference is the Phase 6 im2col() below (default, unchanged); Optimised is
// im2col_optimised(): the same matrix, bit for bit, built row by row with memcpy/memset and no per-element bounds branch.
enum class Im2ColKernel { Reference, Optimised };
const char* to_string(Im2ColKernel k) noexcept;
const char* to_string(ConvBackend b) noexcept;

// K and P for an input [N,Cin,H,W] and the window attributes (validates the attributes and the output size, not the weights).
Status im2col_dims(const Shape& x, const model::ConvAttrs& a, u64& k, u64& p) noexcept;
// Floats of caller-supplied workspace conv_im2col needs for this convolution: K*P (one batch element at a time).
// Validates the shapes exactly like conv_output_shape and rejects sizes that overflow.
Status im2col_workspace_floats(const Shape& x, const Shape& w, const model::ConvAttrs& a, u64& floats) noexcept;

// Writes A for batch element `n` into out[0 .. K*P). `out_count` must be exactly K*P. No allocation. `out` must not
// overlap x. On failure nothing is written.
Status im2col(const TensorView& x, const model::ConvAttrs& a, u32 n, float* out, u64 out_count) noexcept;

// Same contract, validation, error codes and output as im2col() (including exact out_count and the no-overlap rule); only the way the
// rows are produced differs. Per output row the columns whose input coordinate lies inside the image are one contiguous range:
// the columns before and after it are zero (padding), the range itself is memcpy (stride 1) or a branch-free strided copy.
Status im2col_optimised(const TensorView& x, const model::ConvAttrs& a, u32 n, float* out, u64 out_count) noexcept;

// Y[m][p] = (sum over k of B[m][k]*A[k][p], accumulated in increasing k from 0.0f) + bias[m]. Row-major, FP32, scalar.
// Loop order m, k, p ("row axpy"): the inner loop streams one row of A and one row of Y. On failure nothing is written.
Status gemm_bias_rowmajor(const float* b, u64 m, u64 k, const float* a, u64 p, const float* bias, float* y) noexcept;

// Same contract and validation as conv(), computed as im2col + gemm_bias_rowmajor. `workspace` is caller-owned scratch of
// at least im2col_workspace_floats() floats; it must not overlap any tensor. Nothing is written to y on failure.
Status conv_im2col(const TensorView& x, const TensorView& w, const TensorView& bias, const model::ConvAttrs& attrs,
                   const MutableTensorView& y, float* workspace, u64 workspace_count) noexcept;

// Phase 7: the same convolution with a selectable GEMM. RowAxpy is exactly the overload above. Blocked uses
// gemm_bias_blocked on the model's weights. PackedBlocked needs `packed` = gemm_pack_weights() of this convolution's weight
// matrix [Cout][K] with panel height tiles.bm (packed_count floats); it is read-only and must not overlap any other buffer.
// All three give bit-identical results. Nothing is written to y on failure.
// Optional timing of the two phases of one convolution call (Phase 9 profiling). When GemmSelection::times is non-null,
// conv_im2col measures with a steady clock around the actual im2col and GEMM calls and stores the sums over the batch elements.
// The GEMM time includes the bias (it is added inside the GEMM, per slab). Never read or written when the pointer is null.
struct ConvPhaseTimes {
    u64 im2col_ns = 0;
    u64 gemm_ns = 0;
};

struct GemmSelection {
    GemmBackend backend = GemmBackend::RowAxpy;
    GemmTiles tiles;                    // ignored by RowAxpy
    const float* packed = nullptr;      // PackedBlocked: gemm_pack_weights(); Avx2Packed, Avx2PackedFma: gemm_pack_weights_blocks() with tiles.bm and tiles.bk
    u64 packed_count = 0;
    ConvPhaseTimes* times = nullptr;    // profiling only; null = no clock reads at all
    Im2ColKernel im2col = Im2ColKernel::Reference;
    ParallelContext parallel;           // Phase 14: with a pool, the GEMM is computed by gemm_bias_parallel(); im2col stays on the calling thread. Same bits
};
Status conv_im2col(const TensorView& x, const TensorView& w, const TensorView& bias, const model::ConvAttrs& attrs,
                   const MutableTensorView& y, float* workspace, u64 workspace_count, const GemmSelection& gemm) noexcept;

}  // namespace convrt::runtime
