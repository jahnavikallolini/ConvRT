// Tests for the Phase 11 fused im2col + blocked GEMM convolution. Oracles: the Phase 6 im2col() (panels are slices of it), the Phase 7
// blocked convolution through conv_im2col(), and the direct conv(); all results are compared bit for bit. No model needed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "runtime/cpu_features.h"
#include "runtime/operators/conv_fused.h"
#include "runtime/operators/operators.h"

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

struct Lcg {
    std::uint64_t s;
    std::uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<std::uint32_t>(s >> 33); }
    std::uint32_t pick(std::uint32_t n) { return next() % n; }
    float value() { return static_cast<float>(static_cast<std::int32_t>(next()) - (1 << 30)) / 1073741824.0f; }
};
static Vec rnd(Lcg& r, std::size_t n) { Vec v(n); for (float& x : v) x = r.value(); return v; }
static Shape S(std::initializer_list<u32> d) { Shape s; if (!make_shape(d, s).ok()) std::printf("test bug: shape\n"); return s; }
static TensorView V(const float* p, const Shape& s) { TensorView t; if (!make_view(p, s, t).ok()) std::printf("test bug: view\n"); return t; }
static MutableTensorView MV(float* p, const Shape& s) { MutableTensorView t; if (!make_view(p, s, t).ok()) std::printf("test bug: view\n"); return t; }
static ConvAttrs attrs(int kh, int kw, int sh, int sw, int pt, int pl, int pb, int pr, int dh, int dw) {
    ConvAttrs a;
    a.kh = kh; a.kw = kw; a.stride_h = sh; a.stride_w = sw; a.pad_top = pt; a.pad_left = pl; a.pad_bottom = pb; a.pad_right = pr; a.dil_h = dh; a.dil_w = dw; a.group = 1;
    return a;
}
static bool bits_eq(const float* a, const float* b, std::size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

// ---- the 20 convolutions of ResNet-18 (input 1x3x224x224): cin, cout, spatial size of the input, kernel, stride, padding
struct Official { u32 cin, cout, hw; int k, s, p; };
static const Official kOfficial[20] = {
    {3, 64, 224, 7, 2, 3},                                                                                   // stem
    {64, 64, 56, 3, 1, 1}, {64, 64, 56, 3, 1, 1}, {64, 64, 56, 3, 1, 1}, {64, 64, 56, 3, 1, 1},             // layer1
    {64, 128, 56, 3, 2, 1}, {128, 128, 28, 3, 1, 1}, {64, 128, 56, 1, 2, 0}, {128, 128, 28, 3, 1, 1}, {128, 128, 28, 3, 1, 1},  // layer2 (+1x1 downsample)
    {128, 256, 28, 3, 2, 1}, {256, 256, 14, 3, 1, 1}, {128, 256, 28, 1, 2, 0}, {256, 256, 14, 3, 1, 1}, {256, 256, 14, 3, 1, 1},  // layer3
    {256, 512, 14, 3, 2, 1}, {512, 512, 7, 3, 1, 1}, {256, 512, 14, 1, 2, 0}, {512, 512, 7, 3, 1, 1}, {512, 512, 7, 3, 1, 1},     // layer4
};

// all tilings of the panel space against slices of the full matrix; exact-size panel buffers
static bool panels_match(const Vec& x, const Shape& xs, const ConvAttrs& a, u32 n, u64 bn, u64 bk) {
    u64 K = 0, P = 0;
    if (!im2col_dims(xs, a, K, P).ok()) return true;
    Vec full(K * P);
    if (!im2col(V(x.data(), xs), a, n, full.data(), full.size()).ok()) return false;
    for (u64 p0 = 0; p0 < P; p0 += bn) {
        const u64 np = std::min(bn, P - p0);
        for (u64 k0 = 0; k0 < K; k0 += bk) {
            const u64 kn = std::min(bk, K - k0);
            Vec panel(kn * np, 777.0f);
            if (!im2col_panel(V(x.data(), xs), a, n, k0, kn, p0, np, panel.data(), panel.size()).ok()) return false;
            for (u64 r = 0; r < kn; ++r)
                if (std::memcmp(panel.data() + r * np, full.data() + (k0 + r) * P + p0, np * sizeof(float)) != 0) return false;
        }
    }
    return true;
}

static void test_panel_hand() {
    // 1 channel 3x3 input 1..9, 3x3 kernel, padding 1, stride 1: K = 9, P = 9. Row k = (kh,kw) of A is the input shifted by (kh-1, kw-1).
    const Vec x = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const Shape xs = S({1, 1, 3, 3});
    const ConvAttrs a = attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1);
    Vec p(4 * 4, -1.0f);  // rows k = 3..6 ((kh,kw) = (1,0),(1,1),(1,2),(2,0)), columns p = 2..5 (two output rows cut in the middle)
    CHECK(im2col_panel(V(x.data(), xs), a, 0, 3, 4, 2, 4, p.data(), p.size()).ok());
    const Vec want = {2, 0, 4, 5,    // (1,0): x[oh][ow-1]  at p = 2..5 = (0,2),(1,0),(1,1),(1,2)
                      3, 4, 5, 6,    // (1,1): x[oh][ow]
                      0, 5, 6, 0,    // (1,2): x[oh][ow+1]
                      5, 0, 7, 8};   // (2,0): x[oh+1][ow-1]
    CHECK(p == want);
    // stride 2 without padding, 1x1 kernel on 4x4: columns 1..3 of the 2x2 output
    const Vec x4 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    Vec q(3, -1.0f);
    CHECK(im2col_panel(V(x4.data(), S({1, 1, 4, 4})), attrs(1, 1, 2, 2, 0, 0, 0, 0, 1, 1), 0, 0, 1, 1, 3, q.data(), q.size()).ok());
    CHECK(q == (Vec{3, 9, 11}));
}

static void test_panels_random() {
    Lcg r{91};
    int valid = 0;
    for (int it = 0; it < 2500; ++it) {
        const u32 n = 1 + r.pick(2), c = 1 + r.pick(4), h = 1 + r.pick(12), w = 1 + r.pick(it % 3 == 0 ? 30 : 12);
        const ConvAttrs a = attrs(1 + static_cast<int>(r.pick(5)), 1 + static_cast<int>(r.pick(5)), 1 + static_cast<int>(r.pick(3)), 1 + static_cast<int>(r.pick(3)), static_cast<int>(r.pick(4)),
                                  static_cast<int>(r.pick(4)), static_cast<int>(r.pick(4)), static_cast<int>(r.pick(4)), 1 + static_cast<int>(r.pick(2)), 1 + static_cast<int>(r.pick(2)));
        const Shape xs = S({n, c, h, w});
        Vec x = rnd(r, std::size_t{n} * c * h * w);
        u64 K = 0, P = 0;
        if (!im2col_dims(xs, a, K, P).ok()) continue;
        ++valid;
        const u64 bn = 1 + r.pick(static_cast<std::uint32_t>(P + 3)), bk = 1 + r.pick(static_cast<std::uint32_t>(K + 3));
        CHECK(panels_match(x, xs, a, r.pick(n), bn, bk));
    }
    CHECK(valid > 1200);
    std::printf("  random geometries with every panel compared: %d\n", valid);
    // non-finite input values are copied unchanged
    Vec x = rnd(r, 2 * 6 * 7);
    x[3] = std::numeric_limits<float>::quiet_NaN(); x[10] = std::numeric_limits<float>::infinity(); x[11] = -0.0f;
    CHECK(panels_match(x, S({1, 2, 6, 7}), attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1), 0, 5, 4));
}

static void test_panels_official() {
    Lcg r{5};
    for (const Official& o : kOfficial) {
        const Shape xs = S({1, o.cin, o.hw, o.hw});
        const Vec x = rnd(r, std::size_t{o.cin} * o.hw * o.hw);
        const ConvAttrs a = attrs(o.k, o.k, o.s, o.s, o.p, o.p, o.p, o.p, 1, 1);
        CHECK(panels_match(x, xs, a, 0, kDefaultPanelBn, kDefaultPanelBk));
        CHECK(panels_match(x, xs, a, 0, 100, 37));  // odd sizes: tails in both directions
    }
}

static void test_panel_errors() {
    Lcg r{3};
    const Shape xs = S({2, 2, 5, 5});
    const Vec x = rnd(r, 100);
    const ConvAttrs a = attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1);  // K = 18, P = 25
    Vec o(6 * 8, 99.0f);
    auto untouched = [&] { for (float v : o) if (v != 99.0f) return false; return true; };
    CHECK(im2col_panel(V(x.data(), xs), a, 0, 0, 6, 0, 8, o.data(), o.size()).ok());
    std::fill(o.begin(), o.end(), 99.0f);
    auto fails = [&](Status s, StatusCode c) { return !s.ok() && s.code == c; };
    CHECK(fails(im2col_panel(V(x.data(), xs), a, 2, 0, 6, 0, 8, o.data(), o.size()), StatusCode::InvalidParameter));   // batch index
    CHECK(fails(im2col_panel(V(x.data(), xs), a, 0, 13, 6, 0, 8, o.data(), o.size()), StatusCode::InvalidParameter));   // k range past K
    CHECK(fails(im2col_panel(V(x.data(), xs), a, 0, 0, 6, 20, 8, o.data(), o.size()), StatusCode::InvalidParameter));   // p range past P
    CHECK(fails(im2col_panel(V(x.data(), xs), a, 0, 19, 0, 0, 8, o.data(), 0), StatusCode::InvalidShape));              // empty panel
    CHECK(fails(im2col_panel(V(x.data(), xs), a, 0, 0, 6, 0, 8, nullptr, o.size()), StatusCode::NullPointer));
    CHECK(fails(im2col_panel(V(x.data(), xs), a, 0, 0, 6, 0, 8, o.data(), o.size() - 1), StatusCode::InvalidShape));
    CHECK(fails(im2col_panel(V(x.data(), xs), a, 0, 0, 6, 0, 8, o.data(), o.size() + 1), StatusCode::InvalidShape));
    CHECK(fails(im2col_panel(V(x.data(), xs), a, 0, 0, ~u64{0}, 0, 2, o.data(), o.size()), StatusCode::InvalidShape));  // overflow of kn*np
    CHECK(!im2col_panel(V(x.data(), xs), a, 0, 1, ~u64{0}, 0, 1, o.data(), 1).ok());
    CHECK(fails(im2col_panel(V(x.data(), xs), attrs(0, 3, 1, 1, 0, 0, 0, 0, 1, 1), 0, 0, 6, 0, 8, o.data(), o.size()), StatusCode::InvalidParameter));
    CHECK(fails(im2col_panel(V(x.data(), xs), attrs(9, 9, 1, 1, 0, 0, 0, 0, 1, 1), 0, 0, 6, 0, 8, o.data(), o.size()), StatusCode::ShapeMismatch));
    CHECK(untouched());
    // overlap with the input
    Vec both(100 + 48);
    std::memcpy(both.data(), x.data(), 100 * 4);
    CHECK(fails(im2col_panel(V(both.data(), xs), a, 0, 0, 6, 0, 8, both.data() + 60, 48), StatusCode::Aliasing));
    CHECK(im2col_panel(V(both.data(), xs), a, 0, 0, 6, 0, 8, both.data() + 100, 48).ok());
}

// ---- convolution level
struct Conv {
    Shape xs, ws, bs, ys;
    ConvAttrs a;
    Vec x, w, b;
    u64 K = 0, P = 0, ycount = 0;
};
static bool make_conv(Lcg& r, u32 n, u32 cin, u32 cout, u32 h, u32 w, const ConvAttrs& a, Conv& c) {
    c.a = a;
    c.xs = S({n, cin, h, w});
    c.ws = S({cout, cin, static_cast<u32>(a.kh), static_cast<u32>(a.kw)});
    c.bs = S({cout});
    if (!conv_output_shape(c.xs, c.ws, a, c.ys).ok()) return false;
    element_count(c.ys, c.ycount);
    im2col_dims(c.xs, a, c.K, c.P);
    c.x = rnd(r, std::size_t{n} * cin * h * w);
    c.w = rnd(r, std::size_t{cout} * cin * a.kh * a.kw);
    c.b = rnd(r, cout);
    return true;
}
// the Phase 7 blocked convolution (full im2col matrix): the oracle for the fused one
static Vec blocked_reference(const Conv& c, GemmBackend g = GemmBackend::Blocked) {
    u64 need = 0;
    im2col_workspace_floats(c.xs, c.ws, c.a, need);
    Vec ws(need), y(c.ycount, -1.0f);
    GemmSelection s;
    s.backend = g;
    if (!conv_im2col(V(c.x.data(), c.xs), V(c.w.data(), c.ws), V(c.b.data(), c.bs), c.a, MV(y.data(), c.ys), ws.data(), ws.size(), s).ok()) y.clear();
    return y;
}
static Vec direct_reference(const Conv& c) {
    Vec y(c.ycount, -1.0f);
    if (!conv(V(c.x.data(), c.xs), V(c.w.data(), c.ws), V(c.b.data(), c.bs), c.a, MV(y.data(), c.ys)).ok()) y.clear();
    return y;
}
static Status run_fused(const Conv& c, const FusedSelection& s, Vec& y, Vec& ws, const Vec* packed = nullptr) {
    FusedSelection sel = s;
    if (packed) { sel.packed = packed->data(); sel.packed_count = packed->size(); }
    return conv_fused(V(c.x.data(), c.xs), V(c.w.data(), c.ws), V(c.b.data(), c.bs), c.a, MV(y.data(), c.ys), ws.data(), ws.size(), sel);
}
static Vec packed_of(const Conv& c, u32 bm) {
    u64 pf = 0;
    const u64 cout = c.ws.dims[0];
    gemm_packed_floats(cout, c.K, bm, pf);
    Vec p(pf);
    gemm_pack_weights(c.w.data(), cout, c.K, bm, p.data(), p.size());
    return p;
}

static void test_conv_random() {
    Lcg r{2026};
    const bool avx = avx2_supported();
    int valid = 0, compared = 0;
    for (int it = 0; it < 700; ++it) {
        Conv c;
        const ConvAttrs a = attrs(1 + static_cast<int>(r.pick(4)), 1 + static_cast<int>(r.pick(4)), 1 + static_cast<int>(r.pick(3)), 1 + static_cast<int>(r.pick(3)), static_cast<int>(r.pick(3)),
                                  static_cast<int>(r.pick(3)), static_cast<int>(r.pick(3)), static_cast<int>(r.pick(3)), 1 + static_cast<int>(r.pick(2)), 1 + static_cast<int>(r.pick(2)));
        if (!make_conv(r, 1 + r.pick(2), 1 + r.pick(5), 1 + r.pick(11), 2 + r.pick(11), 2 + r.pick(it % 3 == 0 ? 26 : 11), a, c)) continue;
        ++valid;
        const Vec ref = blocked_reference(c), dir = direct_reference(c);
        CHECK(!ref.empty() && bits_eq(ref.data(), dir.data(), c.ycount));  // the oracles agree (Phase 6/7 identity)
        for (int variant = 0; variant < 3; ++variant) {
            if (variant == 2 && !avx) continue;
            FusedSelection s;
            s.backend = variant == 0 ? GemmBackend::Blocked : variant == 1 ? GemmBackend::PackedBlocked : GemmBackend::Avx2Blocked;
            s.tiles.bm = 1 + r.pick(8);
            s.tiles.nr = variant == 2 ? 8 + 8 * r.pick(2) : (r.pick(3) == 0 ? 0 : 8 + 8 * r.pick(2));
            s.panel_bn = (r.pick(5) == 0) ? 4096 : 1 + r.pick(45);
            s.panel_bk = (r.pick(5) == 0) ? 4096 : 1 + r.pick(45);
            Vec packed;
            if (variant == 1) packed = packed_of(c, s.tiles.bm);
            u64 need = 0;
            CHECK(fused_workspace_floats(c.xs, c.ws, c.a, s.panel_bn, s.panel_bk, need).ok());
            Vec ws(need, 4242.0f), y(c.ycount, -2.0f);
            CHECK(run_fused(c, s, y, ws, variant == 1 ? &packed : nullptr).ok());
            CHECK(bits_eq(y.data(), ref.data(), c.ycount));
            // the workspace is reused: poison it, run again, same bits
            std::fill(ws.begin(), ws.end(), std::numeric_limits<float>::quiet_NaN());
            std::fill(y.begin(), y.end(), 7.0f);
            CHECK(run_fused(c, s, y, ws, variant == 1 ? &packed : nullptr).ok() && bits_eq(y.data(), ref.data(), c.ycount));
            ++compared;
        }
    }
    std::printf("  random convolutions: %d valid, %d fused runs compared bit for bit with the blocked and direct oracles\n", valid, compared);
    CHECK(valid > 300);
}

static void test_conv_official() {
    Lcg r{77};
    const bool avx = avx2_supported();
    for (const Official& o : kOfficial) {
        Conv c;
        CHECK(make_conv(r, 1, o.cin, o.cout, o.hw, o.hw, attrs(o.k, o.k, o.s, o.s, o.p, o.p, o.p, o.p, 1, 1), c));
        const Vec ref = blocked_reference(c);
        CHECK(!ref.empty());
#ifdef NDEBUG
        const Vec dir = direct_reference(c);
        CHECK(bits_eq(ref.data(), dir.data(), c.ycount));
#endif
        struct V3 { GemmBackend g; u32 bn, bk; };
        std::vector<V3> variants = {{GemmBackend::Blocked, kDefaultPanelBn, kDefaultPanelBk}, {GemmBackend::Blocked, 100, 37}};
        if (avx) { variants.push_back({GemmBackend::Avx2Blocked, kDefaultPanelBn, kDefaultPanelBk}); variants.push_back({GemmBackend::Avx2Blocked, 64, 256}); }
#ifdef NDEBUG
        variants.push_back({GemmBackend::PackedBlocked, kDefaultPanelBn, kDefaultPanelBk});
#endif
        for (const V3& v : variants) {
            FusedSelection s;
            s.backend = v.g;
            s.panel_bn = v.bn;
            s.panel_bk = v.bk;
            Vec packed;
            if (v.g == GemmBackend::PackedBlocked) packed = packed_of(c, s.tiles.bm);
            u64 need = 0;
            CHECK(fused_workspace_floats(c.xs, c.ws, c.a, s.panel_bn, s.panel_bk, need).ok());
            u64 full = 0;
            im2col_workspace_floats(c.xs, c.ws, c.a, full);
            CHECK(need <= static_cast<u64>(v.bn) * v.bk && need <= full);  // never more than the panel nor than the full matrix
            Vec ws(need), y(c.ycount, -2.0f);
            CHECK(run_fused(c, s, y, ws, v.g == GemmBackend::PackedBlocked ? &packed : nullptr).ok());
            CHECK(bits_eq(y.data(), ref.data(), c.ycount));
        }
    }
}

static void test_conv_errors_and_workspace() {
    Lcg r{12};
    Conv c;
    CHECK(make_conv(r, 2, 3, 5, 9, 9, attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1), c));
    const Vec ref = blocked_reference(c);
    FusedSelection s;
    s.panel_bn = 20;
    s.panel_bk = 11;
    u64 need = 0;
    CHECK(fused_workspace_floats(c.xs, c.ws, c.a, s.panel_bn, s.panel_bk, need).ok() && need == 11u * 20u);  // min(bk, K=27) * min(bn, P=81)
    // exact boundary: one float fewer is refused with nothing written, exactly enough works (and a bigger buffer too)
    {
        Vec ws(need - 1), y(c.ycount, 99.0f);
        const Status st = run_fused(c, s, y, ws);
        CHECK(!st.ok() && st.code == StatusCode::InvalidParameter);
        bool canary = true;
        for (float v : y) canary = canary && v == 99.0f;
        CHECK(canary);
        Vec ws2(need, 1.0f), ws3(need + 100, 1.0f), y2(c.ycount), y3(c.ycount);
        CHECK(run_fused(c, s, y2, ws2).ok() && run_fused(c, s, y3, ws3).ok() && bits_eq(y2.data(), ref.data(), c.ycount) && bits_eq(y3.data(), ref.data(), c.ycount));
        bool tail_ok = true;
        for (std::size_t i = need; i < ws3.size(); ++i) tail_ok = tail_ok && ws3[i] == 1.0f;  // nothing beyond the panel is touched
        CHECK(tail_ok);
    }
    auto expect_fail = [&](FusedSelection sel, StatusCode code, Vec* wsp = nullptr, const char* what = "") {
        Vec ws(need + 8), y(c.ycount, 99.0f);
        Vec& use = wsp ? *wsp : ws;
        const Status st = run_fused(c, sel, y, use);
        bool canary = true;
        for (float v : y) canary = canary && v == 99.0f;
        ++g_checks;
        if (st.ok() || st.code != code || !canary) { ++g_failures; std::printf("  FAIL %s: status %s '%s', canary %d\n", what, to_string(st.code), st.what(), canary ? 1 : 0); }
    };
    FusedSelection bad = s;
    bad.backend = GemmBackend::RowAxpy;
    expect_fail(bad, StatusCode::InvalidParameter, nullptr, "rowaxpy has no panel form");
    bad = s; bad.backend = static_cast<GemmBackend>(9);
    expect_fail(bad, StatusCode::InvalidParameter, nullptr, "unknown backend");
    bad = s; bad.panel_bn = 0;
    expect_fail(bad, StatusCode::InvalidParameter, nullptr, "panel bn 0");
    bad = s; bad.panel_bk = 0;
    expect_fail(bad, StatusCode::InvalidParameter, nullptr, "panel bk 0");
    bad = s; bad.panel_bn = kMaxGemmTile + 1;
    expect_fail(bad, StatusCode::InvalidParameter, nullptr, "panel bn too large");
    bad = s; bad.tiles.bm = 9;
    expect_fail(bad, StatusCode::InvalidParameter, nullptr, "bm 9");
    bad = s; bad.tiles.nr = 12;
    expect_fail(bad, StatusCode::InvalidParameter, nullptr, "nr 12");
    bad = s; bad.backend = GemmBackend::PackedBlocked;
    expect_fail(bad, StatusCode::NullPointer, nullptr, "packed weights null");
    {
        Vec packed(10);
        bad = s; bad.backend = GemmBackend::PackedBlocked; bad.packed = packed.data(); bad.packed_count = 10;
        expect_fail(bad, StatusCode::InvalidShape, nullptr, "packed count");
    }
    if (avx2_supported()) {
        bad = s; bad.backend = GemmBackend::Avx2Blocked; bad.tiles.nr = 0;
        expect_fail(bad, StatusCode::InvalidParameter, nullptr, "avx2 needs nr 8 or 16");
        ScopedAvx2Disable off;  // simulated CPU without AVX2: refused before the first write
        bad = s; bad.backend = GemmBackend::Avx2Blocked;
        expect_fail(bad, StatusCode::Unsupported, nullptr, "avx2 unsupported");
        bad = s;  // the portable backends are unaffected
        Vec ws(need), y(c.ycount);
        CHECK(run_fused(c, bad, y, ws).ok() && bits_eq(y.data(), ref.data(), c.ycount));
    }
    // null / aliasing workspace
    {
        Vec y(c.ycount, 99.0f);
        FusedSelection sel = s;
        const Status st = conv_fused(V(c.x.data(), c.xs), V(c.w.data(), c.ws), V(c.b.data(), c.bs), c.a, MV(y.data(), c.ys), nullptr, need, sel);
        CHECK(!st.ok() && st.code == StatusCode::NullPointer);
        Vec both(c.x.size() + need);
        std::memcpy(both.data(), c.x.data(), c.x.size() * 4);
        const Status st2 = conv_fused(V(both.data(), c.xs), V(c.w.data(), c.ws), V(c.b.data(), c.bs), c.a, MV(y.data(), c.ys), both.data() + 5, need, sel);
        CHECK(!st2.ok() && st2.code == StatusCode::Aliasing);
        Vec yb(c.ycount + need, 99.0f);  // workspace inside the output
        const Status st3 = conv_fused(V(c.x.data(), c.xs), V(c.w.data(), c.ws), V(c.b.data(), c.bs), c.a, MV(yb.data(), c.ys), yb.data() + 3, need, sel);
        CHECK(!st3.ok() && st3.code == StatusCode::Aliasing);
    }
    // wrong shapes are the same errors as conv_im2col (bias of the wrong length, wrong output shape): nothing written
    {
        Vec y(c.ycount + 1, 99.0f), ws(need);
        const Status st = conv_fused(V(c.x.data(), c.xs), V(c.w.data(), c.ws), V(c.b.data(), S({4})), c.a, MV(y.data(), c.ys), ws.data(), ws.size(), s);
        CHECK(!st.ok());
        const Status st2 = conv_fused(V(c.x.data(), c.xs), V(c.w.data(), c.ws), V(c.b.data(), c.bs), c.a, MV(y.data(), S({2, 5, 9, 8})), ws.data(), ws.size(), s);
        CHECK(!st2.ok());
        bool canary = true;
        for (float v : y) canary = canary && v == 99.0f;
        CHECK(canary);
    }
}

static void test_conv_special_and_profiling() {
    Lcg r{31};
    Conv c;
    CHECK(make_conv(r, 1, 4, 6, 10, 10, attrs(3, 3, 2, 2, 1, 1, 1, 1, 1, 1), c));
    c.x[7] = std::numeric_limits<float>::quiet_NaN();
    c.x[50] = std::numeric_limits<float>::infinity();
    c.x[51] = -0.0f;
    const Vec ref = blocked_reference(c);
    FusedSelection s;
    s.panel_bn = 7;
    s.panel_bk = 5;
    u64 need = 0;
    fused_workspace_floats(c.xs, c.ws, c.a, s.panel_bn, s.panel_bk, need);
    Vec ws(need), y(c.ycount);
    CHECK(run_fused(c, s, y, ws).ok() && bits_eq(y.data(), ref.data(), c.ycount));  // NaN / Inf propagate exactly as in the unfused path
    // profiling: the phase times are filled, and nothing changes in the result
    ConvPhaseTimes t;
    FusedSelection ps = s;
    ps.times = &t;
    Vec y2(c.ycount);
    CHECK(run_fused(c, ps, y2, ws).ok() && bits_eq(y2.data(), ref.data(), c.ycount) && t.im2col_ns > 0 && t.gemm_ns > 0);
    Vec y3(c.ycount);
    CHECK(run_fused(c, s, y3, ws).ok() && bits_eq(y3.data(), ref.data(), c.ycount));  // times == nullptr still works
}

int main() {
    std::printf("Phase 11 fused im2col + GEMM tests (AVX2 %s on this machine)\n", avx2_supported() ? "TESTED" : "NOT TESTED");
    struct G { const char* name; void (*fn)(); };
    const G groups[] = {
        {"panel hand-calculated", test_panel_hand},       {"panels vs im2col slices (random)", test_panels_random}, {"panels vs im2col slices (20 official)", test_panels_official},
        {"panel errors", test_panel_errors},              {"fused conv (random)", test_conv_random},                 {"fused conv (20 official shapes)", test_conv_official},
        {"fused conv errors and workspace", test_conv_errors_and_workspace}, {"special values and profiling", test_conv_special_and_profiling},
    };
    for (const G& g : groups) {
        const int before = g_failures, c0 = g_checks;
        g.fn();
        std::printf("[%s] %s (%d checks)\n", g_failures == before ? "PASS" : "FAIL", g.name, g_checks - c0);
    }
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
