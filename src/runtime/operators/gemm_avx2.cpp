// AVX2 microkernel for the cache-blocked GEMM (Phase 8). Compiled with /arch:AVX2 ONLY for this file.
//
// Rules that keep the rest of the program baseline-x64 safe:
//  * Only <immintrin.h> and <cstdint> are included; no project or standard-library template code is instantiated here, so no
//    inline/COMDAT function compiled with AVX2 can be picked by the linker for another translation unit.
//  * Every function has internal linkage except gemm_bias, which is called only after a CPU and OS check.
//  * Separate multiply and add (no FMA). `fp_contract(off)` stops the compiler from fusing them under /arch:AVX2.
#include "runtime/operators/gemm_avx2.h"

#include <immintrin.h>

#pragma fp_contract(off)

namespace convrt::runtime::avx2 {
namespace {

using u64 = std::uint64_t;

// MR x (8*NV) tile: accumulators start from the current Y values, add b*a for k in [k0,k1) in ascending order, and are stored back.
// b points at B[m][0] (row stride ldb); a at A[0][p] (row stride lda); y at Y[m][p] (row stride ldy).
template <int MR, int NV>
inline void tile(const float* b, u64 ldb, const float* a, u64 lda, float* y, u64 ldy, u64 k0, u64 k1) {
    __m256 acc[MR][NV];
    for (int i = 0; i < MR; ++i)
        for (int v = 0; v < NV; ++v) acc[i][v] = _mm256_loadu_ps(y + static_cast<u64>(i) * ldy + 8 * v);
    for (u64 k = k0; k < k1; ++k) {
        const float* ar = a + k * lda;
        __m256 av[NV];
        for (int v = 0; v < NV; ++v) av[v] = _mm256_loadu_ps(ar + 8 * v);
        for (int i = 0; i < MR; ++i) {
            const __m256 bv = _mm256_broadcast_ss(b + static_cast<u64>(i) * ldb + k);
            for (int v = 0; v < NV; ++v) acc[i][v] = _mm256_add_ps(acc[i][v], _mm256_mul_ps(bv, av[v]));
        }
    }
    for (int i = 0; i < MR; ++i)
        for (int v = 0; v < NV; ++v) _mm256_storeu_ps(y + static_cast<u64>(i) * ldy + 8 * v, acc[i][v]);
}

// Last 1..7 columns: one vector per row with masked loads and stores. Masked-off lanes are never read from or written to memory
// (AVX masked loads/stores suppress faults for them), so nothing outside the matrix is touched.
template <int MR>
inline void tail(const float* b, u64 ldb, const float* a, u64 lda, float* y, u64 ldy, u64 k0, u64 k1, int cols) {
    const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(cols), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    __m256 acc[MR];
    for (int i = 0; i < MR; ++i) acc[i] = _mm256_maskload_ps(y + static_cast<u64>(i) * ldy, mask);
    for (u64 k = k0; k < k1; ++k) {
        const __m256 av = _mm256_maskload_ps(a + k * lda, mask);
        for (int i = 0; i < MR; ++i) {
            const __m256 bv = _mm256_broadcast_ss(b + static_cast<u64>(i) * ldb + k);
            acc[i] = _mm256_add_ps(acc[i], _mm256_mul_ps(bv, av));
        }
    }
    for (int i = 0; i < MR; ++i) _mm256_maskstore_ps(y + static_cast<u64>(i) * ldy, mask, acc[i]);
}

// One row group over the np columns of the current slab.
template <int MR>
void group(const float* b, u64 ldb, const float* a, u64 lda, float* y, u64 ldy, u64 k0, u64 k1, u64 np, std::uint32_t nr) {
    u64 j = 0;
    if (nr == 16)
        for (; j + 16 <= np; j += 16) tile<MR, 2>(b, ldb, a + j, lda, y + j, ldy, k0, k1);
    for (; j + 8 <= np; j += 8) tile<MR, 1>(b, ldb, a + j, lda, y + j, ldy, k0, k1);
    if (j < np) tail<MR>(b, ldb, a + j, lda, y + j, ldy, k0, k1, static_cast<int>(np - j));
}

void dispatch_group(int mr, const float* b, u64 ldb, const float* a, u64 lda, float* y, u64 ldy, u64 k0, u64 k1, u64 np, std::uint32_t nr) {
    switch (mr) {
        case 1: group<1>(b, ldb, a, lda, y, ldy, k0, k1, np, nr); break;
        case 2: group<2>(b, ldb, a, lda, y, ldy, k0, k1, np, nr); break;
        case 3: group<3>(b, ldb, a, lda, y, ldy, k0, k1, np, nr); break;
        case 4: group<4>(b, ldb, a, lda, y, ldy, k0, k1, np, nr); break;
        case 5: group<5>(b, ldb, a, lda, y, ldy, k0, k1, np, nr); break;
        case 6: group<6>(b, ldb, a, lda, y, ldy, k0, k1, np, nr); break;
        case 7: group<7>(b, ldb, a, lda, y, ldy, k0, k1, np, nr); break;
        default: group<8>(b, ldb, a, lda, y, ldy, k0, k1, np, nr); break;
    }
}

}  // namespace

void gemm_bias(const float* b, u64 m, u64 k, const float* a, u64 p, const float* bias, float* y, std::uint32_t bm, std::uint32_t bn, std::uint32_t bk,
               std::uint32_t nr) {
    for (u64 p0 = 0; p0 < p; p0 += bn) {
        const u64 np = (p - p0 < bn) ? p - p0 : bn;
        for (u64 i = 0; i < m; ++i) {  // zero the Y slab
            float* yr = y + i * p + p0;
            for (u64 j = 0; j < np; ++j) yr[j] = 0.0f;
        }
        for (u64 k0 = 0; k0 < k; k0 += bk) {
            const u64 k1 = (k - k0 < bk) ? k : k0 + bk;
            for (u64 r = 0; r < m; r += bm) {
                const int mr = static_cast<int>((m - r < bm) ? m - r : bm);
                dispatch_group(mr, b + r * k, k, a + p0, p, y + r * p + p0, p, k0, k1, np, nr);
            }
        }
        for (u64 i = 0; i < m; ++i) {  // bias, once, after the last k block
            float* yr = y + i * p + p0;
            const float bi = bias[i];
            for (u64 j = 0; j < np; ++j) yr[j] += bi;
        }
    }
}

void gemm_panel_accumulate(const float* b, u64 ldb, u64 m, const float* panel, u64 kn, u64 np, float* y, u64 ldy, std::uint32_t bm, std::uint32_t nr) {
    for (u64 r = 0; r < m; r += bm) {
        const int mr = static_cast<int>((m - r < bm) ? m - r : bm);
        dispatch_group(mr, b + r * ldb, ldb, panel, np, y + r * ldy, ldy, 0, kn, np, nr);
    }
}

}  // namespace convrt::runtime::avx2
