// Phase 12: the AVX2 GEMM variants (Avx2Fma, Avx2Packed, Avx2PackedFma) at kernel and convolution level. No model needed.
//   * Avx2Packed must be bit-identical to the Phase 7/8 kernels.
//   * The FMA variants are checked against an independent oracle, the scalar chain acc = std::fma(b, a, acc) in ascending k with the bias added last:
//     bit for bit. Against the non-FMA kernel they are checked with the rounding-error bound of the two chains (see fma_bound), not a hand-tuned number.
// Kernel tests are SKIPPED (not passed) where AVX2 or FMA is missing.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "runtime/cpu_features.h"
#include "runtime/operators/conv_fused.h"
#include "runtime/operators/gemm_avx2_dispatch.h"
#include "runtime/operators/operators.h"

using namespace convrt::runtime;
using convrt::model::ConvAttrs;
using Vec = std::vector<float>;

static int g_checks = 0, g_failures = 0;
#define CHECK(cond)                                               \
    do {                                                          \
        ++g_checks;                                               \
        if (!(cond)) {                                            \
            ++g_failures;                                         \
            std::printf("  FAIL line %d: %s\n", __LINE__, #cond); \
        }                                                         \
    } while (0)
#define EXPECT_CODE(expr, code_)                                                                              \
    do {                                                                                                      \
        const Status st_ = (expr);                                                                            \
        ++g_checks;                                                                                           \
        if (st_.ok() || st_.code != (code_)) {                                                                \
            ++g_failures;                                                                                     \
            std::printf("  FAIL line %d: %s -> %s '%s'\n", __LINE__, #expr, to_string(st_.code), st_.what()); \
        }                                                                                                     \
    } while (0)

struct Lcg {
    std::uint64_t s;
    std::uint32_t u() { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<std::uint32_t>(s >> 33); }
    std::uint32_t pick(std::uint32_t n) { return u() % n; }
    float next() { return static_cast<float>(static_cast<std::int32_t>(u()) - (1 << 30)) / 1073741824.0f; }
};
static Vec rnd(Lcg& r, std::size_t n, float scale = 1.0f) { Vec v(n); for (float& x : v) x = r.next() * scale; return v; }
static Shape S(std::initializer_list<u32> d) { Shape s; if (!make_shape(d, s).ok()) std::printf("test bug: shape\n"); return s; }
static TensorView V(const Vec& v, const Shape& s) { TensorView t; if (!make_view(v.data(), s, t).ok()) std::printf("test bug: view\n"); return t; }
static MutableTensorView MV(Vec& v, const Shape& s) { MutableTensorView t; if (!make_view(v.data(), s, t).ok()) std::printf("test bug: view\n"); return t; }
static bool same(const float* a, const float* b, std::size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

static const GemmBackend kVariants[] = {GemmBackend::Avx2Fma, GemmBackend::Avx2Packed, GemmBackend::Avx2PackedFma};

static Vec weights_for(GemmBackend g, const Vec& b, u64 m, u64 k, u32 bm, u32 bk) {
    if (!gemm_is_packed(g)) return b;
    u64 n = 0;
    if (!gemm_packed_floats(m, k, bm, n).ok()) return {};
    Vec p(n, std::numeric_limits<float>::quiet_NaN());  // every element must be written by the packing
    const Status st = g == GemmBackend::PackedBlocked ? gemm_pack_weights(b.data(), m, k, bm, p.data(), n) : gemm_pack_weights_blocks(b.data(), m, k, bm, bk, p.data(), n);
    if (!st.ok()) return {};
    return p;
}

// Rounding-error bound for |fma chain - (mul, add) chain|. With u = 2^-24, each chain (K steps plus the bias) differs from the exact sum by at most
// g(K+1) * (sum |b||a| + |bias|), g(n) = n*u/(1-n*u) (Higham, Accuracy and Stability, ch. 3), so their difference is at most twice that.
static double fma_bound(u64 K, double abs_sum) {
    const double nu = static_cast<double>(K + 1) * std::ldexp(1.0, -24);
    return 2.0 * nu / (1.0 - nu) * abs_sum;
}

static const GemmTiles kTiles[] = {
    {3, 128, 512, 16}, {6, 128, 512, 16}, {3, 128, 512, 8}, {4, 16, 4, 16}, {6, 64, 16, 16}, {1, 16, 1, 8}, {2, 8, 3, 16}, {5, 24, 32, 8}, {7, 17, 5, 16}, {8, 33, 64, 8}, {3, 1, 100, 16},
};

struct FmaStats { double max_abs = 0, max_rel = 0, max_of_bound = 0; u64 elements = 0, changed = 0; } g_fma;

// One problem, all variants: guard words around Y, pointers displaced by `off` floats, two calls, inputs unmodified.
static void run_one(u64 M, u64 K, u64 P, const GemmTiles& t, Lcg& r, std::size_t off, bool no_bias) {
    const Vec b = rnd(r, M * K, 0.3f), a = rnd(r, K * P), bias = no_bias ? Vec(M, 0.0f) : rnd(r, M);
    Vec ref(M * P), fref(M * P);
    CHECK(gemm_bias_blocked(b.data(), M, K, a.data(), P, bias.data(), ref.data(), t).ok());
    if (fma_supported())
        for (u64 m = 0; m < M; ++m)
            for (u64 p = 0; p < P; ++p) {
                float acc = 0.0f;
                double mag = std::fabs(static_cast<double>(bias[m]));
                for (u64 k = 0; k < K; ++k) {
                    acc = std::fma(b[m * K + k], a[k * P + p], acc);
                    mag += std::fabs(static_cast<double>(b[m * K + k]) * a[k * P + p]);
                }
                fref[m * P + p] = acc + bias[m];
                const double d = std::fabs(static_cast<double>(fref[m * P + p]) - ref[m * P + p]), bound = fma_bound(K, mag);
                if (d > bound) CHECK(!"FMA difference exceeds the rounding-error bound");
                g_fma.max_abs = std::max(g_fma.max_abs, d);
                if (ref[m * P + p] != 0) g_fma.max_rel = std::max(g_fma.max_rel, d / std::fabs(static_cast<double>(ref[m * P + p])));
                if (bound > 0) g_fma.max_of_bound = std::max(g_fma.max_of_bound, d / bound);
                ++g_fma.elements;
                g_fma.changed += d != 0;
            }
    constexpr std::size_t G = 16;
    const float kGuard = 31337.0f;
    for (GemmBackend g : kVariants) {
        const Vec w = weights_for(g, b, M, K, t.bm, t.bk);
        const Vec& want = gemm_wants_fma(g) && fma_supported() ? fref : ref;
        Vec ww(w.size() + off), aa(a.size() + off), bi(M + off), yy(M * P + 2 * G + off, kGuard);
        std::copy(w.begin(), w.end(), ww.begin() + static_cast<std::ptrdiff_t>(off));
        std::copy(a.begin(), a.end(), aa.begin() + static_cast<std::ptrdiff_t>(off));
        std::copy(bias.begin(), bias.end(), bi.begin() + static_cast<std::ptrdiff_t>(off));
        float* y = yy.data() + G + off;
        for (float fill : {-5.0f, 9.0f}) {
            std::fill(y, y + M * P, fill);
            CHECK(gemm_bias_avx2_variant(g, ww.data() + off, w.size(), M, K, aa.data() + off, P, bi.data() + off, y, t).ok() && same(y, want.data(), M * P));
        }
        bool guard = true;
        for (std::size_t i = 0; i < G + off; ++i) guard = guard && yy[i] == kGuard;
        for (std::size_t i = G + off + M * P; i < yy.size(); ++i) guard = guard && yy[i] == kGuard;
        CHECK(guard && same(ww.data() + off, w.data(), w.size()) && same(aa.data() + off, a.data(), a.size()));
    }
}

static void test_packing_layout() {
    // B is 3x5 with B[r][k] = 10r + k, bm = 2, bk = 3: block k 0..2 (groups {0,1}, {2,-}), then block k 3..4
    Vec b(15);
    for (int i = 0; i < 15; ++i) b[i] = static_cast<float>(i / 5 * 10 + i % 5);
    const Vec want = {0, 10, 1, 11, 2, 12, 20, 0, 21, 0, 22, 0, 3, 13, 4, 14, 23, 0, 24, 0};
    CHECK(weights_for(GemmBackend::Avx2Packed, b, 3, 5, 2, 3) == want);
    CHECK(weights_for(GemmBackend::Avx2Packed, b, 3, 5, 2, 5) == weights_for(GemmBackend::PackedBlocked, b, 3, 5, 2, 5));  // one block: the Phase 7 layout
    CHECK(weights_for(GemmBackend::Avx2Packed, b, 3, 5, 2, 999) == weights_for(GemmBackend::PackedBlocked, b, 3, 5, 2, 5));
    Vec out(20, 99.0f);
    EXPECT_CODE(gemm_pack_weights_blocks(b.data(), 3, 5, 2, 0, out.data(), 20), StatusCode::InvalidParameter);
    EXPECT_CODE(gemm_pack_weights_blocks(b.data(), 3, 5, 2, kMaxGemmTile + 1, out.data(), 20), StatusCode::InvalidParameter);
    EXPECT_CODE(gemm_pack_weights_blocks(b.data(), 3, 5, 9, 3, out.data(), 20), StatusCode::InvalidParameter);
    EXPECT_CODE(gemm_pack_weights_blocks(b.data(), 3, 5, 2, 3, out.data(), 19), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_pack_weights_blocks(b.data(), 3, 5, 2, 3, out.data(), 21), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_pack_weights_blocks(b.data(), 0, 5, 2, 3, out.data(), 20), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_pack_weights_blocks(b.data(), u64{1} << 40, u64{1} << 40, 2, 3, out.data(), 20), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_pack_weights_blocks(nullptr, 3, 5, 2, 3, out.data(), 20), StatusCode::NullPointer);
    EXPECT_CODE(gemm_pack_weights_blocks(b.data(), 3, 5, 2, 3, nullptr, 20), StatusCode::NullPointer);
    CHECK(std::all_of(out.begin(), out.end(), [](float v) { return v == 99.0f; }));
    Vec joint(35, 1.0f);
    EXPECT_CODE(gemm_pack_weights_blocks(joint.data(), 3, 5, 2, 3, joint.data() + 14, 20), StatusCode::Aliasing);
}

static void test_shapes_and_tiles() {
    Lcg r{12};
    int combos = 0;
    for (const GemmTiles& t : kTiles)
        for (u64 M : {1, 2, 3, 5, 6, 7, 8, 13})
            for (u64 K : {1, 2, 7, 16, 33})
                for (u64 P : {1, 7, 8, 9, 15, 16, 17, 31, 49}) { run_one(M, K, P, t, r, static_cast<std::size_t>(combos % 4), combos % 3 == 0); ++combos; }
    for (const GemmTiles& t : {GemmTiles{}, GemmTiles{6, 128, 256, 16}, GemmTiles{4, 100, 37, 16}}) run_one(19, 600, 200, t, r, 1, false);
    std::printf("  %d problems x 3 variants; FMA vs mul+add over %llu elements: %.1f%% differ, max abs %.3e, max rel %.3e, largest use of the error bound %.3f\n", combos + 3,
                static_cast<unsigned long long>(g_fma.elements), 100.0 * static_cast<double>(g_fma.changed) / static_cast<double>(std::max<u64>(g_fma.elements, 1)), g_fma.max_abs, g_fma.max_rel, g_fma.max_of_bound);
    if (fma_supported()) CHECK(g_fma.changed > 0);  // the FMA path really is a different computation
}

static void test_errors_and_dispatch() {
    const Vec b(6, 1.0f), a(6, 1.0f), bias(2, 0.0f);
    Vec y(4, 99.0f);
    const GemmTiles t{2, 128, 512, 16};
    for (GemmBackend g : kVariants) {
        auto call = [&](const float* bb, u64 n, u64 m, u64 k, const float* aa, u64 p, const float* bi, float* yy, const GemmTiles& tt) { return gemm_bias_avx2_variant(g, bb, n, m, k, aa, p, bi, yy, tt); };
        EXPECT_CODE(call(nullptr, 6, 2, 3, a.data(), 2, bias.data(), y.data(), t), StatusCode::NullPointer);
        EXPECT_CODE(call(b.data(), 6, 2, 3, nullptr, 2, bias.data(), y.data(), t), StatusCode::NullPointer);
        EXPECT_CODE(call(b.data(), 6, 2, 3, a.data(), 2, nullptr, y.data(), t), StatusCode::NullPointer);
        EXPECT_CODE(call(b.data(), 6, 2, 3, a.data(), 2, bias.data(), nullptr, t), StatusCode::NullPointer);
        EXPECT_CODE(call(b.data(), 5, 2, 3, a.data(), 2, bias.data(), y.data(), t), StatusCode::InvalidShape);
        EXPECT_CODE(call(b.data(), 6, 0, 3, a.data(), 2, bias.data(), y.data(), t), StatusCode::InvalidShape);
        EXPECT_CODE(call(b.data(), 6, u64{1} << 40, u64{1} << 40, a.data(), 2, bias.data(), y.data(), t), StatusCode::InvalidShape);
        EXPECT_CODE(call(b.data(), 6, 2, 3, a.data(), 2, bias.data(), y.data(), GemmTiles{2, 128, 512, 0}), StatusCode::InvalidParameter);
        EXPECT_CODE(call(b.data(), 6, 2, 3, a.data(), 2, bias.data(), y.data(), GemmTiles{9, 128, 512, 16}), StatusCode::InvalidParameter);
        Vec joint(10, 1.0f);
        EXPECT_CODE(call(joint.data(), 6, 2, 3, a.data(), 2, bias.data(), joint.data() + 5, t), StatusCode::Aliasing);
        ScopedAvx2Disable off;
        CHECK(!avx2_supported() && !fma_supported());
        EXPECT_CODE(call(b.data(), 6, 2, 3, a.data(), 2, bias.data(), y.data(), t), StatusCode::Unsupported);
    }
    EXPECT_CODE(gemm_bias_avx2_variant(GemmBackend::Avx2Blocked, b.data(), 6, 2, 3, a.data(), 2, bias.data(), y.data(), t), StatusCode::InvalidParameter);
    CHECK(std::all_of(y.begin(), y.end(), [](float v) { return v == 99.0f; }));
    {   // CPU with AVX2 but without FMA: the FMA backends run the non-FMA kernels (bit-identical to them), and AVX2 stays available
        ScopedFmaDisable off;
        CHECK(!fma_supported() && avx2_supported());
        Lcg r{7};
        for (const GemmTiles& tt : kTiles) run_one(13, 33, 49, tt, r, 1, false);  // with fma_supported() false run_one expects the non-FMA bits everywhere
    }
}

static void test_non_finite() {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    Lcg r{8};
    const u64 M = 7, K = 9, P = 27;
    Vec b = rnd(r, M * K), a = rnd(r, K * P), bias = rnd(r, M);
    a[3 * P + 2] = nan; a[4 * P + 5] = inf; a[2 * P + 17] = -inf; a[1 * P + 26] = inf; a[5 * P + 26] = nan;
    b[1 * K + 4] = 0.0f;     // 0 * inf = NaN in row 1, column 5
    b[2 * K + 6] = inf;      // a whole row becomes +-inf or NaN
    a[0 * P + 9] = 3e38f; b[4 * K + 0] = 3e38f;  // overflow
    Vec ref(M * P), y(M * P);
    CHECK(gemm_bias_blocked(b.data(), M, K, a.data(), P, bias.data(), ref.data(), GemmTiles{}).ok());
    CHECK(std::isnan(ref[1 * P + 5]) && std::isinf(ref[0 * P + 5]));
    for (GemmBackend g : kVariants)
        for (const GemmTiles& t : kTiles) {
            const Vec w = weights_for(g, b, M, K, t.bm, t.bk);
            CHECK(gemm_bias_avx2_variant(g, w.data(), w.size(), M, K, a.data(), P, bias.data(), y.data(), t).ok());
            bool ok = true;  // same NaN positions, same infinities (sign included), finite where the reference is finite
            for (u64 i = 0; i < M * P; ++i) ok = ok && (std::isnan(ref[i]) ? std::isnan(y[i]) : std::isinf(ref[i]) ? y[i] == ref[i] : std::isfinite(y[i]));
            CHECK(ok);
        }
    // where the two may legitimately differ: b*a overflows but acc + b*a does not. mul+add gives inf; FMA rounds once and stays finite.
    if (fma_supported()) {
        const Vec bb = {-3e38f, 2e19f}, aa = {1.0f, 2e19f}, b0 = {0.0f};  // -3e38 + 4e38 = 1e38, but 4e38 > FLT_MAX
        float plain = 0, fused = 0;
        CHECK(gemm_bias_avx2(bb.data(), 1, 2, aa.data(), 1, b0.data(), &plain, GemmTiles{}).ok() && gemm_bias_avx2_variant(GemmBackend::Avx2Fma, bb.data(), 2, 1, 2, aa.data(), 1, b0.data(), &fused, GemmTiles{}).ok());
        CHECK(std::isinf(plain) && std::isfinite(fused));
    }
}

// ------------------------------------------------------------------ the 20 ResNet-18 convolutions (11 distinct shapes; count = how often each occurs)
struct Official { u32 cin, cout, hw; int k, s, p, count; };
static const Official kOfficial[] = {{3, 64, 224, 7, 2, 3, 1},    {64, 64, 56, 3, 1, 1, 4},   {64, 128, 56, 3, 2, 1, 1},  {64, 128, 56, 1, 2, 0, 1},  {128, 128, 28, 3, 1, 1, 3}, {128, 256, 28, 3, 2, 1, 1},
                                     {128, 256, 28, 1, 2, 0, 1}, {256, 256, 14, 3, 1, 1, 3}, {256, 512, 14, 3, 2, 1, 1}, {256, 512, 14, 1, 2, 0, 1}, {512, 512, 7, 3, 1, 1, 3}};

static void test_convolutions() {
    Lcg r{77};
    int covered = 0;
    double worst_ratio = 0, worst_abs = 0;
    for (const Official& o : kOfficial) {
        covered += o.count;
        ConvAttrs a;
        a.kh = a.kw = o.k; a.stride_h = a.stride_w = o.s; a.pad_top = a.pad_left = a.pad_bottom = a.pad_right = o.p; a.dil_h = a.dil_w = 1; a.group = 1;
        const Shape xs = S({1, o.cin, o.hw, o.hw}), ws = S({o.cout, o.cin, static_cast<u32>(o.k), static_cast<u32>(o.k)}), bs = S({o.cout});
        Shape ys;
        CHECK(conv_output_shape(xs, ws, a, ys).ok());
        u64 yn = 0, K = 0, P = 0, full = 0;
        element_count(ys, yn);
        CHECK(im2col_dims(xs, a, K, P).ok() && im2col_workspace_floats(xs, ws, a, full).ok());
        const Vec x = rnd(r, std::size_t{o.cin} * o.hw * o.hw), w = rnd(r, o.cout * K, 0.1f), b = rnd(r, o.cout);
        Vec work(full), blocked(yn), avx2(yn), fused(yn), fma_ref, y(yn);
        GemmSelection gs;
        gs.im2col = Im2ColKernel::Optimised;
        gs.backend = GemmBackend::Blocked;
        CHECK(conv_im2col(V(x, xs), V(w, ws), V(b, bs), a, MV(blocked, ys), work.data(), full, gs).ok());
        gs.backend = GemmBackend::Avx2Blocked;
        CHECK(conv_im2col(V(x, xs), V(w, ws), V(b, bs), a, MV(avx2, ys), work.data(), full, gs).ok());
        FusedSelection fs;
        fs.backend = GemmBackend::Avx2Blocked;
        CHECK(conv_fused(V(x, xs), V(w, ws), V(b, bs), a, MV(fused, ys), work.data(), full, fs).ok());
        CHECK(same(blocked.data(), avx2.data(), yn) && same(blocked.data(), fused.data(), yn));
#ifdef NDEBUG
        CHECK(conv(V(x, xs), V(w, ws), V(b, bs), a, MV(y, ys)).ok() && same(y.data(), blocked.data(), yn));
#endif
        for (GemmBackend g : kVariants)
            for (const GemmTiles& t : {GemmTiles{}, GemmTiles{6, 128, 256, 16}}) {
                for (int path = 0; path < 2; ++path) {  // 0: full im2col matrix, 1: fused panels
                    const Vec pk = weights_for(g, w, o.cout, K, t.bm, path == 0 ? t.bk : kDefaultPanelBk);
                    std::fill(y.begin(), y.end(), -7.0f);
                    if (path == 0) {
                        gs.backend = g; gs.tiles = t; gs.packed = pk.data(); gs.packed_count = pk.size();
                        CHECK(conv_im2col(V(x, xs), V(w, ws), V(b, bs), a, MV(y, ys), work.data(), full, gs).ok());
                    } else {
                        fs.backend = g; fs.tiles = t; fs.packed = pk.data(); fs.packed_count = pk.size();
                        CHECK(conv_fused(V(x, xs), V(w, ws), V(b, bs), a, MV(y, ys), work.data(), full, fs).ok());
                    }
                    if (!gemm_wants_fma(g) || !fma_supported()) { CHECK(same(y.data(), blocked.data(), yn)); continue; }
                    if (fma_ref.empty()) {
                        fma_ref = y;
                        for (u64 i = 0; i < yn; ++i) {  // |x| <= 1, |w| <= 0.1, |bias| <= 1 bound the magnitude sum of every element
                            const double d = std::fabs(static_cast<double>(y[i]) - blocked[i]);
                            worst_abs = std::max(worst_abs, d);
                            worst_ratio = std::max(worst_ratio, d / fma_bound(K, 0.1 * static_cast<double>(K) + 1.0));
                        }
                    }
                    CHECK(same(y.data(), fma_ref.data(), yn));  // all FMA variants, tiles and paths agree bit for bit
                }
            }
    }
    CHECK(covered == 20 && worst_ratio <= 1.0);
    std::printf("  20 official convolutions: Avx2Packed bit-identical; FMA max abs difference %.3e (%.2g of the bound)\n", worst_abs, worst_ratio);
}

static void test_conv_errors() {
    Lcg r{5};
    ConvAttrs a;
    a.kh = a.kw = 3; a.stride_h = a.stride_w = 1; a.pad_top = a.pad_left = a.pad_bottom = a.pad_right = 1; a.dil_h = a.dil_w = 1; a.group = 1;
    const Shape xs = S({1, 2, 6, 6}), ws = S({7, 2, 3, 3}), bs = S({7}), ys = S({1, 7, 6, 6});
    const Vec x = rnd(r, 72), w = rnd(r, 126), b = rnd(r, 7);
    Vec y(252, 99.0f), work(18 * 36);
    for (GemmBackend g : kVariants) {
        const Vec pk = weights_for(g, w, 7, 18, 3, kDefaultPanelBk);
        auto fused = [&](const float* p, u64 n, u32 nr) { FusedSelection s; s.backend = g; s.tiles.nr = nr; s.packed = p; s.packed_count = n; return conv_fused(V(x, xs), V(w, ws), V(b, bs), a, MV(y, ys), work.data(), work.size(), s); };
        auto full = [&](const float* p, u64 n, u32 nr) { GemmSelection s; s.backend = g; s.tiles.nr = nr; s.packed = p; s.packed_count = n; return conv_im2col(V(x, xs), V(w, ws), V(b, bs), a, MV(y, ys), work.data(), work.size(), s); };
        if (gemm_is_packed(g)) {
            EXPECT_CODE(fused(nullptr, pk.size(), 16), StatusCode::NullPointer);
            EXPECT_CODE(full(nullptr, pk.size(), 16), StatusCode::NullPointer);
            EXPECT_CODE(fused(pk.data(), pk.size() - 1, 16), StatusCode::InvalidShape);
            EXPECT_CODE(full(pk.data(), pk.size() - 1, 16), StatusCode::InvalidShape);
            EXPECT_CODE(fused(y.data(), pk.size(), 16), StatusCode::Aliasing);
            EXPECT_CODE(full(work.data(), pk.size(), 16), StatusCode::Aliasing);
        }
        EXPECT_CODE(fused(pk.data(), pk.size(), 0), StatusCode::InvalidParameter);
        EXPECT_CODE(full(pk.data(), pk.size(), 0), StatusCode::InvalidParameter);
        ScopedAvx2Disable off;
        EXPECT_CODE(fused(pk.data(), pk.size(), 16), StatusCode::Unsupported);
        EXPECT_CODE(full(pk.data(), pk.size(), 16), StatusCode::Unsupported);
    }
    CHECK(std::all_of(y.begin(), y.end(), [](float v) { return v == 99.0f; }));
}

int main() {
    std::printf("Phase 12 GEMM variant tests (AVX2 %s, FMA %s on this machine)\n", avx2_supported() ? "TESTED" : "NOT TESTED", fma_supported() ? "TESTED" : "NOT TESTED");
    struct G { const char* name; void (*fn)(); bool needs_avx2; };
    const G groups[] = {{"packing layout", test_packing_layout, false}, {"shapes and tiles", test_shapes_and_tiles, true}, {"errors and dispatch", test_errors_and_dispatch, true},
                        {"non-finite values", test_non_finite, true},   {"20 official convolutions", test_convolutions, true}, {"convolution errors", test_conv_errors, true}};
    for (const G& g : groups) {
        if (g.needs_avx2 && !avx2_supported()) { std::printf("[SKIPPED] %s (no AVX2)\n", g.name); continue; }
        const int before = g_failures, c0 = g_checks;
        g.fn();
        std::printf("[%s] %s (%d checks)\n", g_failures == before ? "PASS" : "FAIL", g.name, g_checks - c0);
    }
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
