#include "runtime/operators/gemm_blocked.h"
#include "runtime/operators/gemm_panel.h"

#include <algorithm>

namespace convrt::runtime {

const char* to_string(GemmBackend b) noexcept {
    switch (b) {
        case GemmBackend::RowAxpy: return "rowaxpy";
        case GemmBackend::Blocked: return "blocked";
        case GemmBackend::PackedBlocked: return "packed";
        case GemmBackend::Avx2Blocked: return "avx2";
        case GemmBackend::Avx2Fma: return "avx2fma";
        case GemmBackend::Avx2Packed: return "avx2packed";
        case GemmBackend::Avx2PackedFma: return "avx2packedfma";
    }
    return "unknown";
}

namespace {
constexpr const char* kOp = "Gemm";

#define CONVRT_RESTRICT __restrict  // MSVC keyword; a no-alias promise, not an architecture feature

Status validate_dims(u64 m, u64 k, u64 p) noexcept {
    // Same limits as gemm_bias_rowmajor: every matrix has at most kMaxElements elements and its byte size cannot wrap.
    auto fits = [](u64 r, u64 c) { return r != 0 && c != 0 && r <= kMaxElements && c <= kMaxElements && r <= kMaxElements / c && r * c <= UINT64_MAX / sizeof(float); };
    if (!fits(k, p) || !fits(m, p) || !fits(m, k)) {
        return make_error(StatusCode::InvalidShape, kOp, "matrix dimensions %llu x %llu x %llu are empty or too large", static_cast<unsigned long long>(m),
                          static_cast<unsigned long long>(k), static_cast<unsigned long long>(p));
    }
    return {};
}

// Element (i, k) of the B rows of one group is base[i*rs + k*ks]; `base` already points at the group's first row.
struct BRows {
    const float* base;
    u64 rs, ks;
};

// Streaming kernel: MR rows share every load of A; each k updates MR rows of Y in memory.
template <int MR>
void stream(const BRows& b, const float* CONVRT_RESTRICT a, u64 lda, float* CONVRT_RESTRICT y, u64 ldy, u64 k0, u64 k1, u64 np) {
    for (u64 k = k0; k < k1; ++k) {
        float bv[MR];
        for (int i = 0; i < MR; ++i) bv[i] = b.base[static_cast<u64>(i) * b.rs + k * b.ks];
        const float* CONVRT_RESTRICT ar = a + k * lda;
        for (int i = 0; i < MR; ++i) {
            float* CONVRT_RESTRICT yr = y + static_cast<u64>(i) * ldy;
            const float bi = bv[i];
            for (u64 j = 0; j < np; ++j) yr[j] += bi * ar[j];
        }
    }
}

// Register-tile kernel: an MR x NR accumulator tile starts from the current Y values, is updated for every k of the
// block, and is written back once. The additions to each element happen in the same order as in the reference.
template <int MR, int NR>
void regtile(const BRows& b, const float* CONVRT_RESTRICT a, u64 lda, float* CONVRT_RESTRICT y, u64 ldy, u64 k0, u64 k1) {
    float acc[MR][NR];
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < NR; ++j) acc[i][j] = y[static_cast<u64>(i) * ldy + static_cast<u64>(j)];
    for (u64 k = k0; k < k1; ++k) {
        float bv[MR];
        for (int i = 0; i < MR; ++i) bv[i] = b.base[static_cast<u64>(i) * b.rs + k * b.ks];
        const float* CONVRT_RESTRICT ar = a + k * lda;
        for (int i = 0; i < MR; ++i)
            for (int j = 0; j < NR; ++j) acc[i][j] += bv[i] * ar[j];
    }
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < NR; ++j) y[static_cast<u64>(i) * ldy + static_cast<u64>(j)] = acc[i][j];
}

template <int MR>
void group_stream_or_reg(const BRows& b, const float* a, u64 lda, float* y, u64 ldy, u64 k0, u64 k1, u64 np, u32 nr) {
    u64 j = 0;
    if (nr == 8) {
        for (; j + 8 <= np; j += 8) regtile<MR, 8>(b, a + j, lda, y + j, ldy, k0, k1);
    } else if (nr == 16) {
        for (; j + 16 <= np; j += 16) regtile<MR, 16>(b, a + j, lda, y + j, ldy, k0, k1);
    }
    if (j < np) stream<MR>(b, a + j, lda, y + j, ldy, k0, k1, np - j);
}

void group(int mr, const BRows& b, const float* a, u64 lda, float* y, u64 ldy, u64 k0, u64 k1, u64 np, u32 nr) {
    switch (mr) {
        case 1: group_stream_or_reg<1>(b, a, lda, y, ldy, k0, k1, np, nr); break;
        case 2: group_stream_or_reg<2>(b, a, lda, y, ldy, k0, k1, np, nr); break;
        case 3: group_stream_or_reg<3>(b, a, lda, y, ldy, k0, k1, np, nr); break;
        case 4: group_stream_or_reg<4>(b, a, lda, y, ldy, k0, k1, np, nr); break;
        case 5: group_stream_or_reg<5>(b, a, lda, y, ldy, k0, k1, np, nr); break;
        case 6: group_stream_or_reg<6>(b, a, lda, y, ldy, k0, k1, np, nr); break;
        case 7: group_stream_or_reg<7>(b, a, lda, y, ldy, k0, k1, np, nr); break;
        default: group_stream_or_reg<8>(b, a, lda, y, ldy, k0, k1, np, nr); break;  // validate_tiles guarantees mr <= 8
    }
}

// The shared loop nest. `packed` selects how B is addressed; everything else is identical, so the two backends differ in layout only.
void run(const float* b, bool packed, u64 M, u64 K, const float* a, u64 P, const float* bias, float* y, const GemmTiles& t) {
    const u64 bm = t.bm, bn = t.bn, bk = t.bk;
    for (u64 p0 = 0; p0 < P; p0 += bn) {
        const u64 np = std::min(bn, P - p0);
        for (u64 i = 0; i < M; ++i) std::fill(y + i * P + p0, y + i * P + p0 + np, 0.0f);
        for (u64 k0 = 0; k0 < K; k0 += bk) {
            const u64 k1 = std::min(K, k0 + bk);
            for (u64 m = 0; m < M; m += bm) {
                const int mr = static_cast<int>(std::min(bm, M - m));
                const BRows rows = packed ? BRows{b + (m / bm) * bm * K, 1, bm} : BRows{b + m * K, K, 1};
                group(mr, rows, a + p0, P, y + m * P + p0, P, k0, k1, np, t.nr);
            }
        }
        for (u64 i = 0; i < M; ++i) {
            float* CONVRT_RESTRICT yr = y + i * P + p0;
            const float bi = bias[i];
            for (u64 j = 0; j < np; ++j) yr[j] += bi;
        }
    }
}

Status check_pointers_and_overlap(const float* b, u64 nb, const float* a, u64 na, const float* bias, u64 nbias, const float* y, u64 ny) noexcept {
    if (b == nullptr || a == nullptr || bias == nullptr || y == nullptr) return make_error(StatusCode::NullPointer, kOp, "null matrix pointer");
    if (ranges_overlap(y, ny, b, nb) || ranges_overlap(y, ny, a, na) || ranges_overlap(y, ny, bias, nbias)) {
        return make_error(StatusCode::Aliasing, kOp, "the output overlaps an input matrix");
    }
    return {};
}
}  // namespace

// Phase 11: the row-group loop of run() for one panel, with k relative to the panel. Same kernels (group), same per-element operation order.
void gemm_panel_accumulate(const float* b, bool packed, u64 K, u64 k0, u64 M, const float* panel, u64 kn, u64 np, float* y, u64 ldy, const GemmTiles& t) noexcept {
    const u64 bm = t.bm;
    for (u64 m = 0; m < M; m += bm) {
        const int mr = static_cast<int>(std::min(bm, M - m));
        const BRows rows = packed ? BRows{b + (m / bm) * bm * K + k0 * bm, 1, bm} : BRows{b + m * K + k0, K, 1};
        group(mr, rows, panel, np, y + m * ldy, ldy, 0, kn, np, t.nr);
    }
}

Status validate_tiles(const GemmTiles& t) noexcept {
    if (t.bm < 1 || t.bm > kMaxGemmBm) return make_error(StatusCode::InvalidParameter, kOp, "tile bm=%u is outside [1, %u]", t.bm, kMaxGemmBm);
    if (t.bn < 1 || t.bn > kMaxGemmTile) return make_error(StatusCode::InvalidParameter, kOp, "tile bn=%u is outside [1, %u]", t.bn, kMaxGemmTile);
    if (t.bk < 1 || t.bk > kMaxGemmTile) return make_error(StatusCode::InvalidParameter, kOp, "tile bk=%u is outside [1, %u]", t.bk, kMaxGemmTile);
    if (t.nr != 0 && t.nr != 8 && t.nr != 16) return make_error(StatusCode::InvalidParameter, kOp, "tile nr=%u must be 0, 8 or 16", t.nr);
    return {};
}

Status gemm_bias_blocked(const float* b, u64 m, u64 k, const float* a, u64 p, const float* bias, float* y, const GemmTiles& tiles) noexcept {
    Status st = validate_tiles(tiles);
    if (!st.ok()) return st;
    st = validate_dims(m, k, p);
    if (!st.ok()) return st;
    st = check_pointers_and_overlap(b, m * k, a, k * p, bias, m, y, m * p);
    if (!st.ok()) return st;
    run(b, false, m, k, a, p, bias, y, tiles);
    return {};
}

Status gemm_packed_floats(u64 m, u64 k, u32 bm, u64& floats) noexcept {
    if (bm < 1 || bm > kMaxGemmBm) return make_error(StatusCode::InvalidParameter, kOp, "tile bm=%u is outside [1, %u]", bm, kMaxGemmBm);
    if (m == 0 || k == 0 || m > kMaxElements || k > kMaxElements) return make_error(StatusCode::InvalidShape, kOp, "packed matrix %llu x %llu is empty or too large", static_cast<unsigned long long>(m), static_cast<unsigned long long>(k));
    const u64 panels = m / bm + (m % bm != 0 ? 1 : 0);
    const u64 rows = panels * bm;  // <= kMaxElements + 7, cannot wrap
    if (rows > kMaxElements / k || rows * k > UINT64_MAX / sizeof(float)) {
        return make_error(StatusCode::InvalidShape, kOp, "packed matrix of %llu x %llu elements is too large", static_cast<unsigned long long>(rows), static_cast<unsigned long long>(k));
    }
    floats = rows * k;
    return {};
}

Status gemm_pack_weights(const float* b, u64 m, u64 k, u32 bm, float* out, u64 out_count) noexcept {
    u64 need = 0;
    Status st = gemm_packed_floats(m, k, bm, need);
    if (!st.ok()) return st;
    if (b == nullptr || out == nullptr) return make_error(StatusCode::NullPointer, kOp, "null pointer");
    if (out_count != need) {
        return make_error(StatusCode::InvalidShape, kOp, "packed buffer holds %llu floats but %llu are needed", static_cast<unsigned long long>(out_count), static_cast<unsigned long long>(need));
    }
    if (ranges_overlap(out, out_count, b, m * k)) return make_error(StatusCode::Aliasing, kOp, "the packed buffer overlaps the weights");
    for (u64 q = 0; q * bm < m; ++q) {
        float* panel = out + q * bm * k;
        for (u64 kk = 0; kk < k; ++kk) {
            for (u64 i = 0; i < bm; ++i) {
                const u64 row = q * bm + i;
                panel[kk * bm + i] = row < m ? b[row * k + kk] : 0.0f;
            }
        }
    }
    return {};
}

Status gemm_pack_weights_blocks(const float* b, u64 m, u64 k, u32 bm, u32 bk, float* out, u64 out_count) noexcept {
    if (bk < 1 || bk > kMaxGemmTile) return make_error(StatusCode::InvalidParameter, kOp, "tile bk=%u is outside [1, %u]", bk, kMaxGemmTile);
    u64 need = 0;
    Status st = gemm_packed_floats(m, k, bm, need);
    if (!st.ok()) return st;
    if (b == nullptr || out == nullptr) return make_error(StatusCode::NullPointer, kOp, "null pointer");
    if (out_count != need) {
        return make_error(StatusCode::InvalidShape, kOp, "packed buffer holds %llu floats but %llu are needed", static_cast<unsigned long long>(out_count), static_cast<unsigned long long>(need));
    }
    if (ranges_overlap(out, out_count, b, m * k)) return make_error(StatusCode::Aliasing, kOp, "the packed buffer overlaps the weights");
    for (u64 k0 = 0; k0 < k; k0 += bk) {
        const u64 kn = std::min<u64>(bk, k - k0);
        for (u64 r0 = 0; r0 < m; r0 += bm) {
            for (u64 i = 0; i < bm; ++i) {
                const u64 row = r0 + i;
                if (row < m) for (u64 kk = 0; kk < kn; ++kk) out[kk * bm + i] = b[row * k + k0 + kk];
                else for (u64 kk = 0; kk < kn; ++kk) out[kk * bm + i] = 0.0f;
            }
            out += bm * kn;
        }
    }
    return {};
}

Status gemm_bias_packed(const float* packed, u64 packed_count, u64 m, u64 k, const float* a, u64 p, const float* bias, float* y, const GemmTiles& tiles) noexcept {
    Status st = validate_tiles(tiles);
    if (!st.ok()) return st;
    st = validate_dims(m, k, p);
    if (!st.ok()) return st;
    u64 need = 0;
    st = gemm_packed_floats(m, k, tiles.bm, need);
    if (!st.ok()) return st;
    if (packed != nullptr && packed_count != need) {
        return make_error(StatusCode::InvalidShape, kOp, "packed weights hold %llu floats but %llu are needed", static_cast<unsigned long long>(packed_count), static_cast<unsigned long long>(need));
    }
    st = check_pointers_and_overlap(packed, packed_count, a, k * p, bias, m, y, m * p);
    if (!st.ok()) return st;
    run(packed, true, m, k, a, p, bias, y, tiles);
    return {};
}

}  // namespace convrt::runtime
