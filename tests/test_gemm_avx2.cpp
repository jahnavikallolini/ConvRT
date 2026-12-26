// Tests for the Phase 8 AVX2 GEMM and the capability gate. No model needed. The kernel tests need AVX2 hardware and are reported as
// SKIPPED (not passed) where it is missing; the unsupported-backend tests run everywhere through the test-only ScopedAvx2Disable.
// The AVX2 kernel must be bit-identical to the Phase 7 blocked GEMM and the Phase 6 reference.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "runtime/cpu_features.h"
#include "runtime/operators/conv_im2col.h"
#include "runtime/operators/gemm_avx2_dispatch.h"
#include "runtime/operators/gemm_blocked.h"

using namespace convrt::runtime;
using convrt::model::ConvAttrs;
using Vec = std::vector<float>;

static int g_checks = 0, g_failures = 0;
#define CHECK(cond)                                                       \
    do {                                                                  \
        ++g_checks;                                                       \
        if (!(cond)) {                                                    \
            ++g_failures;                                                 \
            std::printf("  FAIL line %d: %s\n", __LINE__, #cond);         \
        }                                                                 \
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
    float next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<float>(static_cast<std::int32_t>(s >> 33)) / 1073741824.0f; }
};
static Vec rnd(Lcg& r, std::size_t n, float scale = 1.0f) { Vec v(n); for (float& x : v) x = r.next() * scale; return v; }
static bool same_bits(const Vec& a, const Vec& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }
static Shape S(std::initializer_list<u32> d) { Shape s; if (!make_shape(d, s).ok()) std::printf("test bug: shape\n"); return s; }
static TensorView V(const Vec& v, const Shape& s) { TensorView t; if (!make_view(v.data(), s, t).ok()) std::printf("test bug: view\n"); return t; }
static MutableTensorView MV(Vec& v, const Shape& s) { MutableTensorView t; if (!make_view(v.data(), s, t).ok()) std::printf("test bug: view\n"); return t; }

static const GemmTiles kTiles[] = {
    {3, 128, 512, 16}, {3, 128, 512, 8}, {1, 16, 1, 8},  {2, 8, 3, 16},  {3, 5, 7, 8},   {4, 16, 4, 16}, {5, 24, 32, 8},
    {6, 128, 512, 16}, {7, 17, 5, 16},   {8, 33, 64, 8}, {3, 1, 100, 16}, {6, 64, 16, 16}, {2, 1000, 3, 16},
};

// Run the AVX2 GEMM on pointers displaced by `off` floats (so none is 32-byte aligned) with guard words around Y, and compare with the references.
static void run_one(u64 M, u64 K, u64 P, const GemmTiles& t, Lcg& r, std::size_t off = 0) {
    const Vec b0 = rnd(r, M * K, 0.3f), a0 = rnd(r, K * P), bias0 = rnd(r, M);
    Vec ref(M * P), blocked(M * P);
    if (!gemm_bias_rowmajor(b0.data(), M, K, a0.data(), P, bias0.data(), ref.data()).ok()) { ++g_failures; std::printf("  test bug: reference\n"); return; }
    GemmTiles bt = t;
    if (bt.nr == 8 || bt.nr == 16) { /* the Phase 7 kernel supports the same nr */ }
    if (!gemm_bias_blocked(b0.data(), M, K, a0.data(), P, bias0.data(), blocked.data(), bt).ok()) { ++g_failures; return; }
    CHECK(same_bits(ref, blocked));  // Phase 7 is itself bit-identical to Phase 6: the premise of the comparison below

    constexpr std::size_t G = 16;
    const float kGuard = 31337.0f;
    Vec bb(M * K + off), aa(K * P + off), bi(M + off), yy(M * P + 2 * G + off, kGuard);
    std::memcpy(bb.data() + off, b0.data(), M * K * 4);
    std::memcpy(aa.data() + off, a0.data(), K * P * 4);
    std::memcpy(bi.data() + off, bias0.data(), M * 4);
    float* y = yy.data() + G + off;
    std::fill(y, y + M * P, -5.0f);
    CHECK(gemm_bias_avx2(bb.data() + off, M, K, aa.data() + off, P, bi.data() + off, y, t).ok());
    CHECK(std::memcmp(y, ref.data(), M * P * 4) == 0);
    bool guard = true;
    for (std::size_t i = 0; i < G + off; ++i) guard = guard && yy[i] == kGuard;
    for (std::size_t i = G + off + M * P; i < yy.size(); ++i) guard = guard && yy[i] == kGuard;
    CHECK(guard);
    // the inputs are unmodified and a second run with the same buffers gives the same bits
    CHECK(std::memcmp(bb.data() + off, b0.data(), M * K * 4) == 0 && std::memcmp(aa.data() + off, a0.data(), K * P * 4) == 0);
    std::fill(y, y + M * P, 9.0f);
    CHECK(gemm_bias_avx2(bb.data() + off, M, K, aa.data() + off, P, bi.data() + off, y, t).ok() && std::memcmp(y, ref.data(), M * P * 4) == 0);
}

static void test_hand_calculated() {
    // B = [[1,2,3],[4,5,6]], A = [[1,2],[3,4],[5,6]], bias = [10,20] -> [[32,38],[69,84]]
    const Vec b = {1, 2, 3, 4, 5, 6}, a = {1, 2, 3, 4, 5, 6}, bias = {10, 20}, expect = {32, 38, 69, 84};
    for (const GemmTiles& t : kTiles) {
        Vec y(4, -1.0f);
        CHECK(gemm_bias_avx2(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), t).ok() && y == expect);
    }
    // a full 3x16 tile with K = 2: B = [[1,2],[3,4],[5,6]], A[k][p] = k+1 + p/100 -> exact small floats
    Vec B = {1, 2, 3, 4, 5, 6}, A(2 * 16), bias3 = {0.5f, 1.5f, 2.5f}, Y(3 * 16), want(3 * 16);
    for (int k = 0; k < 2; ++k) for (int p = 0; p < 16; ++p) A[k * 16 + p] = static_cast<float>(k + 1) + static_cast<float>(p);
    for (int m = 0; m < 3; ++m) for (int p = 0; p < 16; ++p) want[m * 16 + p] = (B[m * 2] * A[p] + B[m * 2 + 1] * A[16 + p]) + bias3[m];
    CHECK(gemm_bias_avx2(B.data(), 3, 2, A.data(), 16, bias3.data(), Y.data(), GemmTiles{}).ok() && Y == want);
    const float b1 = 3, a1 = 4, bias1 = 5;
    float y1 = 0;
    CHECK(gemm_bias_avx2(&b1, 1, 1, &a1, 1, &bias1, &y1, GemmTiles{}).ok() && y1 == 17.0f);
}

static void test_shapes_and_tiles() {
    Lcg r{2024};
    const u64 Ms[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 17};
    const u64 Ks[] = {1, 2, 7, 8, 16, 17, 33};
    const u64 Ps[] = {1, 3, 7, 8, 9, 15, 16, 17, 23, 24, 31, 33, 64, 65};
    int combos = 0;
    for (const GemmTiles& t : kTiles)
        for (u64 M : Ms)
            for (u64 K : Ks)
                for (u64 P : Ps) { run_one(M, K, P, t, r, static_cast<std::size_t>(combos % 4)); ++combos; }  // offsets 0..3 floats: unaligned pointers
    CHECK(combos == 13 * 10 * 7 * 14);
    run_one(3, 20, 16, GemmTiles{3, 16, 20, 16}, r);       // exactly one tile in every direction
    run_one(19, 300, 200, GemmTiles{3, 128, 64, 16}, r);   // several tiles in every direction
    run_one(19, 300, 200, GemmTiles{}, r);
}

static void test_resnet_shapes() {
    struct Sh { u64 m, k, p; };
    const Sh shapes[] = {{64, 147, 12544}, {64, 576, 3136}, {128, 576, 784}, {128, 64, 784},  {128, 1152, 784}, {256, 1152, 196},
                         {256, 128, 196},  {256, 2304, 196}, {512, 2304, 49}, {512, 256, 49}, {512, 4608, 49}};
    const GemmTiles tiles[] = {GemmTiles{}, GemmTiles{6, 128, 512, 16}, GemmTiles{3, 128, 512, 8}, GemmTiles{4, 64, 128, 16}};
    Lcg r{99};
    for (const Sh& s : shapes)
        for (const GemmTiles& t : tiles) {
            const Vec b = rnd(r, s.m * s.k, 0.1f), a = rnd(r, s.k * s.p), bias = rnd(r, s.m);
            Vec p7(s.m * s.p), p8(s.m * s.p, -1.0f);
            CHECK(gemm_bias_blocked(b.data(), s.m, s.k, a.data(), s.p, bias.data(), p7.data(), t).ok());
            CHECK(gemm_bias_avx2(b.data(), s.m, s.k, a.data(), s.p, bias.data(), p8.data(), t).ok());
            CHECK(same_bits(p7, p8));
        }
}

static void test_errors() {
    const Vec b(6, 1.0f), a(6, 1.0f), bias(2, 0.0f);
    Vec y(4, 99.0f);
    const GemmTiles t{};
    auto untouched = [&] { for (float v : y) if (v != 99.0f) return false; return true; };
    EXPECT_CODE(gemm_bias_avx2(nullptr, 2, 3, a.data(), 2, bias.data(), y.data(), t), StatusCode::NullPointer);
    EXPECT_CODE(gemm_bias_avx2(b.data(), 2, 3, nullptr, 2, bias.data(), y.data(), t), StatusCode::NullPointer);
    EXPECT_CODE(gemm_bias_avx2(b.data(), 2, 3, a.data(), 2, nullptr, y.data(), t), StatusCode::NullPointer);
    EXPECT_CODE(gemm_bias_avx2(b.data(), 2, 3, a.data(), 2, bias.data(), nullptr, t), StatusCode::NullPointer);
    EXPECT_CODE(gemm_bias_avx2(b.data(), 0, 3, a.data(), 2, bias.data(), y.data(), t), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_avx2(b.data(), 2, 0, a.data(), 2, bias.data(), y.data(), t), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_avx2(b.data(), 2, 3, a.data(), 0, bias.data(), y.data(), t), StatusCode::InvalidShape);
    const u64 huge = u64{1} << 62;
    EXPECT_CODE(gemm_bias_avx2(b.data(), huge, 3, a.data(), 2, bias.data(), y.data(), t), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_avx2(b.data(), 2, huge, a.data(), 2, bias.data(), y.data(), t), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_avx2(b.data(), 2, 3, a.data(), huge, bias.data(), y.data(), t), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_avx2(b.data(), u64{1} << 30, u64{1} << 30, a.data(), u64{1} << 30, bias.data(), y.data(), t), StatusCode::InvalidShape);
    GemmTiles bad = t;
    bad.bm = 0; EXPECT_CODE(gemm_bias_avx2(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), bad), StatusCode::InvalidParameter);
    bad = t; bad.bm = 9; EXPECT_CODE(gemm_bias_avx2(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), bad), StatusCode::InvalidParameter);
    bad = t; bad.bn = 0; EXPECT_CODE(gemm_bias_avx2(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), bad), StatusCode::InvalidParameter);
    bad = t; bad.bk = 0; EXPECT_CODE(gemm_bias_avx2(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), bad), StatusCode::InvalidParameter);
    bad = t; bad.nr = 0; EXPECT_CODE(gemm_bias_avx2(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), bad), StatusCode::InvalidParameter);   // streaming kernel is not provided
    bad = t; bad.nr = 4; EXPECT_CODE(gemm_bias_avx2(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), bad), StatusCode::InvalidParameter);
    bad = t; bad.nr = 12; EXPECT_CODE(gemm_bias_avx2(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), bad), StatusCode::InvalidParameter);
    CHECK(untouched());
    Vec big(40, 1.0f);
    EXPECT_CODE(gemm_bias_avx2(big.data(), 2, 3, big.data() + 6, 2, big.data() + 12, big.data() + 5, t), StatusCode::Aliasing);
    EXPECT_CODE(gemm_bias_avx2(big.data(), 2, 3, big.data() + 6, 2, big.data() + 12, big.data() + 8, t), StatusCode::Aliasing);
    EXPECT_CODE(gemm_bias_avx2(big.data(), 2, 3, big.data() + 6, 2, big.data() + 12, big.data() + 11, t), StatusCode::Aliasing);
    EXPECT_CODE(gemm_bias_avx2(big.data(), 2, 3, big.data() + 6, 2, big.data() + 12, big.data(), t), StatusCode::Aliasing);
    CHECK(gemm_bias_avx2(big.data(), 2, 3, big.data() + 6, 2, big.data() + 12, big.data() + 14, t).ok());  // adjacent, disjoint: fine
}

// Works on any machine: simulates "no AVX2" and checks the backend refuses before executing anything.
static void test_unsupported_path() {
    const bool real = avx2_supported();
    const Vec b(6, 1.0f), a(6, 1.0f), bias(2, 0.0f);
    Vec y(4, 99.0f);
    {
        ScopedAvx2Disable off;
        CHECK(!avx2_supported());
        EXPECT_CODE(gemm_bias_avx2(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), GemmTiles{}), StatusCode::Unsupported);
        // the capability error wins over argument errors: no argument is looked at before it
        EXPECT_CODE(gemm_bias_avx2(nullptr, 0, 0, nullptr, 0, nullptr, nullptr, GemmTiles{0, 0, 0, 3}), StatusCode::Unsupported);
        bool untouched = true;
        for (float v : y) untouched = untouched && v == 99.0f;
        CHECK(untouched);
        // nested instances
        { ScopedAvx2Disable again; CHECK(!avx2_supported()); }
        CHECK(!avx2_supported());
        // conv_im2col with an AVX2 selection is refused before anything is written, the other backends still work
        const Shape xs = S({1, 2, 5, 5}), ws = S({4, 2, 3, 3}), bs = S({4}), ys = S({1, 4, 3, 3});
        const ConvAttrs ca = [] { ConvAttrs c; c.kh = c.kw = 3; c.stride_h = c.stride_w = 1; c.pad_top = c.pad_left = c.pad_bottom = c.pad_right = 0; c.dil_h = c.dil_w = 1; c.group = 1; return c; }();
        Lcg r{5};
        const Vec x = rnd(r, 50), wt = rnd(r, 72), bi = rnd(r, 4);
        Vec yc(36, 99.0f), work(162);
        GemmSelection sel;
        sel.backend = GemmBackend::Avx2Blocked;
        EXPECT_CODE(conv_im2col(V(x, xs), V(wt, ws), V(bi, bs), ca, MV(yc, ys), work.data(), work.size(), sel), StatusCode::Unsupported);
        bool conv_untouched = true;
        for (float v : yc) conv_untouched = conv_untouched && v == 99.0f;
        CHECK(conv_untouched);
        sel.backend = GemmBackend::Blocked;
        CHECK(conv_im2col(V(x, xs), V(wt, ws), V(bi, bs), ca, MV(yc, ys), work.data(), work.size(), sel).ok());
    }
    CHECK(avx2_supported() == real);  // the override is gone once the scope ends
    CHECK(std::strcmp(to_string(GemmBackend::Avx2Blocked), "avx2") == 0);
}

static bool conv_agrees(Lcg& r, int n, int cin, int cout, int h, int w, const ConvAttrs& a, const GemmTiles& t, bool* valid) {
    const Shape xs = S({static_cast<u32>(n), static_cast<u32>(cin), static_cast<u32>(h), static_cast<u32>(w)});
    const Shape ws = S({static_cast<u32>(cout), static_cast<u32>(cin), static_cast<u32>(a.kh), static_cast<u32>(a.kw)});
    const Shape bs = S({static_cast<u32>(cout)});
    Shape ys;
    if (!conv_output_shape(xs, ws, a, ys).ok()) { *valid = false; return true; }
    *valid = true;
    const Vec x = rnd(r, static_cast<std::size_t>(n) * cin * h * w), wt = rnd(r, static_cast<std::size_t>(cout) * cin * a.kh * a.kw, 0.3f), bias = rnd(r, cout);
    u64 yc = 0, wsf = 0;
    element_count(ys, yc);
    im2col_workspace_floats(xs, ws, a, wsf);
    Vec work(wsf), y7(yc, -1.0f), y8(yc, -2.0f);
    GemmSelection s7, s8;
    s7.backend = GemmBackend::Blocked; s7.tiles = t;
    s8.backend = GemmBackend::Avx2Blocked; s8.tiles = t;
    const Status a7 = conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(y7, ys), work.data(), work.size(), s7);
    const Status a8 = conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(y8, ys), work.data(), work.size(), s8);
    return a7.ok() && a8.ok() && same_bits(y7, y8);
}
static ConvAttrs attrs(int kh, int kw, int sh, int sw, int pt, int pl, int pb, int pr, int dh, int dw) {
    ConvAttrs a;
    a.kh = kh; a.kw = kw; a.stride_h = sh; a.stride_w = sw; a.pad_top = pt; a.pad_left = pl; a.pad_bottom = pb; a.pad_right = pr; a.dil_h = dh; a.dil_w = dw; a.group = 1;
    return a;
}
static void test_conv_selection() {
    Lcg r{4242};
    bool ok = false;
    CHECK(conv_agrees(r, 1, 3, 64, 33, 31, attrs(7, 7, 2, 2, 3, 3, 3, 3, 1, 1), GemmTiles{}, &ok));
    CHECK(conv_agrees(r, 1, 64, 64, 14, 14, attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1), GemmTiles{}, &ok));
    CHECK(conv_agrees(r, 2, 16, 24, 9, 9, attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1), GemmTiles{}, &ok));
    int valid = 0;
    for (int it = 0; it < 150; ++it) {
        const int n = 1 + it % 3, cin = 1 + (it * 5) % 9, cout = 1 + (it * 7) % 11, h = 3 + (it * 3) % 9, w = 3 + (it * 5) % 9;
        const int kh = 1 + it % 4, kw = 1 + (it / 4) % 4, sh = 1 + it % 3, sw = 1 + (it / 3) % 3;
        const int pt = it % 3, pl = (it / 2) % 3, pb = (it / 3) % 3, pr = (it / 5) % 3, dh = 1 + it % 2, dw = 1 + (it / 2) % 2;
        const bool agree = conv_agrees(r, n, cin, cout, h, w, attrs(kh, kw, sh, sw, pt, pl, pb, pr, dh, dw), kTiles[it % 13], &ok);
        CHECK(agree);
        valid += ok ? 1 : 0;
    }
    CHECK(valid >= 100);
    std::printf("  randomized convolutions: %d valid configurations compared\n", valid);
}

static void test_non_finite() {
    Lcg r{31};
    const u64 M = 7, K = 40, P = 37;
    Vec b = rnd(r, M * K, 0.3f), a = rnd(r, K * P), bias = rnd(r, M);
    a[3] = std::numeric_limits<float>::infinity();
    a[100] = std::numeric_limits<float>::quiet_NaN();
    b[5] = -std::numeric_limits<float>::infinity();
    Vec ref(M * P), y(M * P);
    CHECK(gemm_bias_rowmajor(b.data(), M, K, a.data(), P, bias.data(), ref.data()).ok());
    for (const GemmTiles& t : kTiles) {
        CHECK(gemm_bias_avx2(b.data(), M, K, a.data(), P, bias.data(), y.data(), t).ok());
        bool same = true;
        for (std::size_t i = 0; i < y.size(); ++i) same = same && ((std::isnan(y[i]) && std::isnan(ref[i])) || y[i] == ref[i]);
        CHECK(same);
    }
}

int main() {
    const bool hw = avx2_supported();
    std::printf("Phase 8 AVX2 GEMM tests (AVX2 + YMM state supported on this machine: %s)\n", hw ? "yes" : "NO");
    struct G { const char* name; void (*fn)(); bool needs_avx2; };
    const G groups[] = {
        {"hand-calculated", test_hand_calculated, true},
        {"shapes x tiles, unaligned pointers", test_shapes_and_tiles, true},
        {"ResNet-18 GEMM shapes vs Phase 7", test_resnet_shapes, true},
        {"error paths", test_errors, true},
        {"unsupported-hardware path (simulated)", test_unsupported_path, false},
        {"conv_im2col with Avx2Blocked", test_conv_selection, true},
        {"non-finite activations", test_non_finite, true},
    };
    int skipped = 0;
    for (const G& g : groups) {
        if (g.needs_avx2 && !hw) { std::printf("[SKIPPED] %s (no AVX2 on this machine)\n", g.name); ++skipped; continue; }
        const int before = g_failures, c0 = g_checks;
        g.fn();
        std::printf("[%s] %s (%d checks)\n", g_failures == before ? "PASS" : "FAIL", g.name, g_checks - c0);
    }
    std::printf("\n%d checks, %d failures, %d groups skipped\n", g_checks, g_failures, skipped);
    return g_failures == 0 ? 0 : 1;
}
