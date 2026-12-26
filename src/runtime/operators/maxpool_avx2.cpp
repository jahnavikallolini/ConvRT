// AVX2 MaxPool (Phase 10). Compiled with /arch:AVX2 ONLY for this file; same rules as gemm_avx2.cpp: only <immintrin.h> and <cstdint> are
// included, everything but the two functions in maxpool_avx2.h has internal linkage, and the caller checks CPU and OS support first.
//
// Eight adjacent output columns are computed at once. For every output the taps are still visited in (kh, kw) order and combined with
// `best = value > best ? value : best`, which is exactly what VMAXPS(value, best) computes (it returns its second operand when either is NaN or
// when both are zero), so NaN handling and the choice between +0 and -0 are identical to the scalar reference. No FMA, no other arithmetic.
#include "runtime/operators/maxpool_avx2.h"

#include <immintrin.h>

namespace convrt::runtime::avx2 {
namespace {

using i64 = std::int64_t;
using i32 = std::int32_t;

inline i64 clampi(i64 v, i64 lo, i64 hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline i64 ceil_div_nonneg(i64 n, i64 d) { return (n + d - 1) / d; }  // n >= 0, d >= 1

struct Params {
    i64 H, W, Hout, Wout;
    i32 kh, kw, sh, sw, pt, pl, dh, dw;
};

inline __m256 neg_inf() { return _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0xFF800000u))); }

// One output of a border column: the kernel rows are already clipped to the image (khl..khh); the kernel columns are clipped here once, so
// no tap needs a bounds test. Visits the taps in the same (kh, kw) order as the original.
inline float edge_max(const float* in, const Params& p, i64 ih0, i64 khl, i64 khh, i64 ow) {
    float best = _mm_cvtss_f32(_mm256_castps256_ps128(neg_inf()));
    const i64 iw0 = ow * p.sw - p.pl;
    i64 kwl, kwh;
    if (p.dw == 1) {
        kwl = clampi(-iw0, 0, p.kw);
        kwh = clampi(p.W - iw0, kwl, p.kw);
    } else {
        kwl = clampi(iw0 < 0 ? ceil_div_nonneg(-iw0, p.dw) : 0, 0, p.kw);
        kwh = clampi(p.W - 1 - iw0 >= 0 ? (p.W - 1 - iw0) / p.dw + 1 : 0, kwl, p.kw);
    }
    for (i64 kh = khl; kh < khh; ++kh) {
        const float* row = in + (ih0 + kh * p.dh) * p.W;
        for (i64 kw = kwl; kw < kwh; ++kw) {
            const float v = row[iw0 + kw * p.dw];
            if (v > best) best = v;
        }
    }
    return best;
}

// Eight consecutive outputs' source values for one tap: element j is p[j * SW]. SW = 2 reads 16 floats and keeps the even ones; the odd last
// one (p[15]) is never used, so when MASK is set the second load skips it and nothing beyond p[14] is read.
template <int SW, bool MASK>
inline __m256 load_taps(const float* p) {
    if (SW == 1) return _mm256_loadu_ps(p);
    const __m256 a = _mm256_loadu_ps(p);
    const __m256 b = MASK ? _mm256_maskload_ps(p + 8, _mm256_setr_epi32(-1, -1, -1, -1, -1, -1, -1, 0)) : _mm256_loadu_ps(p + 8);
    const __m256 t = _mm256_shuffle_ps(a, b, 0x88);  // per 128-bit lane: a0 a2 b0 b2
    return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(t), 0xD8));
}

template <int SW>
void planes_impl(const float* x, float* y, i64 planes, const Params& p) {
    const i64 span = static_cast<i64>(p.kw - 1) * p.dw;
    // output columns whose whole (dilated) window lies inside the image horizontally
    const i64 int_lo = clampi(ceil_div_nonneg(p.pl, p.sw), 0, p.Wout);
    const i64 hi_num = p.W - 1 - span + p.pl;
    const i64 int_hi = clampi(hi_num >= 0 ? hi_num / p.sw + 1 : 0, int_lo, p.Wout);
    for (i64 pl_i = 0; pl_i < planes; ++pl_i) {
        const float* in = x + pl_i * p.H * p.W;
        float* out = y + pl_i * p.Hout * p.Wout;
        for (i64 oh = 0; oh < p.Hout; ++oh) {
            const i64 ih0 = oh * p.sh - p.pt;
            // kernel rows that fall inside the image: ih0 + kh*dh in [0, H)
            i64 khl, khh;
            if (p.dh == 1) {  // no division for the common undilated kernel
                khl = clampi(-ih0, 0, p.kh);
                khh = clampi(p.H - ih0, khl, p.kh);
            } else {
                khl = clampi(ih0 < 0 ? ceil_div_nonneg(-ih0, p.dh) : 0, 0, p.kh);
                khh = clampi(p.H - 1 - ih0 >= 0 ? (p.H - 1 - ih0) / p.dh + 1 : 0, khl, p.kh);
            }
            float* o = out + oh * p.Wout;

            // eight outputs from ow0, every window fully inside horizontally (ow0 >= int_lo, ow0 + 7 < int_hi)
            auto block = [&](i64 ow0) {
                const bool masked = SW == 2 && !(2 * ow0 - p.pl + span + 15 <= p.W - 1);  // the 16th float of the widest tap would be past the row
                __m256 v = neg_inf();
                for (i64 kh = khl; kh < khh; ++kh) {
                    const float* row = in + (ih0 + kh * p.dh) * p.W + (ow0 * SW - p.pl);
                    if (masked) for (i32 kw = 0; kw < p.kw; ++kw) v = _mm256_max_ps(load_taps<SW, true>(row + static_cast<i64>(kw) * p.dw), v);
                    else for (i32 kw = 0; kw < p.kw; ++kw) v = _mm256_max_ps(load_taps<SW, false>(row + static_cast<i64>(kw) * p.dw), v);
                }
                _mm256_storeu_ps(o + ow0, v);
            };

            for (i64 ow = 0; ow < int_lo; ++ow) o[ow] = edge_max(in, p, ih0, khl, khh, ow);
            i64 ow = int_lo;
            for (; ow + 8 <= int_hi; ow += 8) block(ow);
            if (ow < int_hi && int_hi - int_lo >= 8) {  // overlapping last block: recomputes up to 7 outputs with identical values
                block(int_hi - 8);
                ow = int_hi;
            }
            for (; ow < int_hi; ++ow) o[ow] = edge_max(in, p, ih0, khl, khh, ow);  // fewer than 8 interior columns in total
            for (ow = int_hi; ow < p.Wout; ++ow) o[ow] = edge_max(in, p, ih0, khl, khh, ow);
        }
    }
}

}  // namespace

bool maxpool_supports_stride(i32 stride_w) noexcept { return stride_w == 1 || stride_w == 2; }

void maxpool_planes(const float* x, float* y, i64 planes, i64 H, i64 W, i64 Hout, i64 Wout, i32 kh, i32 kw, i32 stride_h, i32 stride_w, i32 pad_top, i32 pad_left,
                    i32 dil_h, i32 dil_w) noexcept {
    const Params p{H, W, Hout, Wout, kh, kw, stride_h, stride_w, pad_top, pad_left, dil_h, dil_w};
    if (stride_w == 1) planes_impl<1>(x, y, planes, p);
    else planes_impl<2>(x, y, planes, p);
}

}  // namespace convrt::runtime::avx2
