#pragma once
// Multithreaded Y = B*A + bias (Phase 14): the output rows (channels) are cut into groups of tiles.bm rows, and every group is computed by one worker with the
// unchanged single-threaded GEMM. Workers write disjoint rows, share B, A and bias read-only, and need no synchronisation until all are finished.
#include "runtime/operators/gemm_blocked.h"
#include "runtime/operators/parallel.h"

namespace convrt::runtime {

// Any backend, same weights layout as its single-threaded entry point: row-major B for RowAxpy, Blocked, Avx2Blocked and Avx2Fma; gemm_pack_weights() for
// PackedBlocked; gemm_pack_weights_blocks() for Avx2Packed and Avx2PackedFma. weights_count must be the exact size. Bit-identical to the single-threaded call of
// the same backend for every worker count and schedule. Falls back to it for one worker, one row group, or fewer than min_macs multiply-adds.
// Everything is validated before the first write; on failure nothing is written.
Status gemm_bias_parallel(const ParallelContext& ctx, GemmBackend backend, const float* weights, u64 weights_count, u64 m, u64 k, const float* a, u64 p,
                          const float* bias, float* y, const GemmTiles& tiles) noexcept;

}  // namespace convrt::runtime
