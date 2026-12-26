#pragma once
// RAW AVX2 kernel (Phase 8). This header is deliberately free of project types and intrinsics so that portable code can include it.
// The implementation (gemm_avx2.cpp) is the ONLY translation unit compiled with /arch:AVX2 (see CMakeLists.txt). It performs no
// validation and no CPU check: call it only through gemm_bias_avx2() (gemm_avx2_dispatch.h), which validates the arguments and
// verifies CPU and OS support first.
#include <cstdint>

namespace convrt::runtime::avx2 {

// Y[m][p] = (sum over k of B[m][k]*A[k][p], ascending k from 0) + bias[m], B[M][K], A[K][P], Y[M][P] row-major. Same loop nest and
// per-element operation order as the Phase 7 blocked GEMM. Requires 1 <= bm <= 8, nr in {8, 16}, bn >= 1, bk >= 1, y not overlapping
// the inputs, and all sizes already checked. Unaligned pointers are fine. No allocation, no global state.
void gemm_bias(const float* b, std::uint64_t m, std::uint64_t k, const float* a, std::uint64_t p, const float* bias, float* y,
               std::uint32_t bm, std::uint32_t bn, std::uint32_t bk, std::uint32_t nr);

}  // namespace convrt::runtime::avx2
