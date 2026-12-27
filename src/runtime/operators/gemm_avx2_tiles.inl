// Register tiles shared by gemm_avx2_packed.cpp and gemm_fma.cpp (Phase 12). Not a general header: the including file must have included
// <immintrin.h> and <cstdint> and defined CONVRT_MADD(acc, b, a) as one accumulation step. Everything here has internal linkage, so the two files
// get independent instantiations and nothing compiled with /arch:AVX2 can be shared with portable code by the linker.
//
// PACKED = false: row i of B is b + i*rs, consecutive k are adjacent (ks unused).  PACKED = true: row i is b + i, consecutive k are ks floats apart.
namespace {

using u64 = std::uint64_t;

template <int MR, int NV, bool PACKED>
inline void vtile(const float* b, u64 rs, u64 ks, const float* a, u64 lda, float* y, u64 ldy, u64 kn) {
    __m256 acc[MR][NV];
    for (int i = 0; i < MR; ++i)
        for (int v = 0; v < NV; ++v) acc[i][v] = _mm256_loadu_ps(y + static_cast<u64>(i) * ldy + 8 * v);
    for (u64 k = 0; k < kn; ++k) {
        __m256 av[NV];
        for (int v = 0; v < NV; ++v) av[v] = _mm256_loadu_ps(a + 8 * v);
        for (int i = 0; i < MR; ++i) {
            const __m256 bv = _mm256_broadcast_ss(PACKED ? b + i : b + static_cast<u64>(i) * rs);
            for (int v = 0; v < NV; ++v) acc[i][v] = CONVRT_MADD(acc[i][v], bv, av[v]);
        }
        a += lda;
        b += PACKED ? ks : 1;
    }
    for (int i = 0; i < MR; ++i)
        for (int v = 0; v < NV; ++v) _mm256_storeu_ps(y + static_cast<u64>(i) * ldy + 8 * v, acc[i][v]);
}

// Last 1..7 columns with masked loads and stores: masked-off lanes are never read from or written to memory.
template <int MR, bool PACKED>
inline void vtail(const float* b, u64 rs, u64 ks, const float* a, u64 lda, float* y, u64 ldy, u64 kn, int cols) {
    const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(cols), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    __m256 acc[MR];
    for (int i = 0; i < MR; ++i) acc[i] = _mm256_maskload_ps(y + static_cast<u64>(i) * ldy, mask);
    for (u64 k = 0; k < kn; ++k) {
        const __m256 av = _mm256_maskload_ps(a, mask);
        for (int i = 0; i < MR; ++i) {
            const __m256 bv = _mm256_broadcast_ss(PACKED ? b + i : b + static_cast<u64>(i) * rs);
            acc[i] = CONVRT_MADD(acc[i], bv, av);
        }
        a += lda;
        b += PACKED ? ks : 1;
    }
    for (int i = 0; i < MR; ++i) _mm256_maskstore_ps(y + static_cast<u64>(i) * ldy, mask, acc[i]);
}

template <int MR, bool PACKED>
void vgroup(const float* b, u64 rs, u64 ks, const float* a, u64 lda, float* y, u64 ldy, u64 kn, u64 np, std::uint32_t nr) {
    u64 j = 0;
    if (nr == 16)
        for (; j + 16 <= np; j += 16) vtile<MR, 2, PACKED>(b, rs, ks, a + j, lda, y + j, ldy, kn);
    for (; j + 8 <= np; j += 8) vtile<MR, 1, PACKED>(b, rs, ks, a + j, lda, y + j, ldy, kn);
    if (j < np) vtail<MR, PACKED>(b, rs, ks, a + j, lda, y + j, ldy, kn, static_cast<int>(np - j));
}

template <bool PACKED>
void vrows(const float* b, u64 stride, u64 m, const float* a, u64 lda, u64 kn, u64 np, float* y, u64 ldy, std::uint32_t bm, std::uint32_t nr) {
    for (u64 r = 0, q = 0; r < m; r += bm, ++q) {
        const float* bg = PACKED ? b + q * stride : b + r * stride;
        float* yg = y + r * ldy;
        switch (static_cast<int>((m - r < bm) ? m - r : bm)) {
            case 1: vgroup<1, PACKED>(bg, stride, bm, a, lda, yg, ldy, kn, np, nr); break;
            case 2: vgroup<2, PACKED>(bg, stride, bm, a, lda, yg, ldy, kn, np, nr); break;
            case 3: vgroup<3, PACKED>(bg, stride, bm, a, lda, yg, ldy, kn, np, nr); break;
            case 4: vgroup<4, PACKED>(bg, stride, bm, a, lda, yg, ldy, kn, np, nr); break;
            case 5: vgroup<5, PACKED>(bg, stride, bm, a, lda, yg, ldy, kn, np, nr); break;
            case 6: vgroup<6, PACKED>(bg, stride, bm, a, lda, yg, ldy, kn, np, nr); break;
            case 7: vgroup<7, PACKED>(bg, stride, bm, a, lda, yg, ldy, kn, np, nr); break;
            default: vgroup<8, PACKED>(bg, stride, bm, a, lda, yg, ldy, kn, np, nr); break;
        }
    }
}

}  // namespace
