// Tests for the Phase 9 optimised im2col. The reference im2col() (Phase 6) is the oracle; the optimised routine must produce the same
// matrix bit for bit and behave identically on every error path. No model needed.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "runtime/operators/conv_im2col.h"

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
#define EXPECT_BOTH(call_ref, call_opt, code_)                                                                   \
    do {                                                                                                         \
        const Status a_ = (call_ref), b_ = (call_opt);                                                           \
        g_checks += 2;                                                                                           \
        if (a_.ok() || a_.code != (code_)) { ++g_failures; std::printf("  FAIL line %d: reference gave %s\n", __LINE__, to_string(a_.code)); } \
        if (b_.ok() || b_.code != (code_)) { ++g_failures; std::printf("  FAIL line %d: optimised gave %s '%s'\n", __LINE__, to_string(b_.code), b_.what()); } \
    } while (0)

struct Lcg {
    std::uint64_t s;
    float next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<float>(static_cast<std::int32_t>(s >> 33)) / 1073741824.0f; }
    std::uint32_t pick(std::uint32_t n) { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<std::uint32_t>(s >> 40) % n; }
};
static Vec rnd(Lcg& r, std::size_t n) { Vec v(n); for (float& x : v) x = r.next(); return v; }
static Shape S(std::initializer_list<u32> d) { Shape s; if (!make_shape(d, s).ok()) std::printf("test bug: shape\n"); return s; }
static TensorView V(const Vec& v, const Shape& s) { TensorView t; if (!make_view(v.data(), s, t).ok()) std::printf("test bug: view\n"); return t; }
static MutableTensorView MV(Vec& v, const Shape& s) { MutableTensorView t; if (!make_view(v.data(), s, t).ok()) std::printf("test bug: view\n"); return t; }
static ConvAttrs attrs(int kh, int kw, int sh, int sw, int pt, int pl, int pb, int pr, int dh, int dw) {
    ConvAttrs a;
    a.kh = kh; a.kw = kw; a.stride_h = sh; a.stride_w = sw; a.pad_top = pt; a.pad_left = pl; a.pad_bottom = pb; a.pad_right = pr; a.dil_h = dh; a.dil_w = dw; a.group = 1;
    return a;
}

// Both routines on the same input; true if they agree bit for bit (exact-size buffers, so the sanitizer sees every overrun).
static bool agree(const Vec& x, const Shape& xs, const ConvAttrs& a, u32 n, bool* valid = nullptr) {
    u64 K = 0, P = 0;
    if (!im2col_dims(xs, a, K, P).ok()) { if (valid) *valid = false; return true; }
    if (valid) *valid = true;
    Vec r(K * P, -777.0f), o(K * P, 555.0f);
    const Status s1 = im2col(V(x, xs), a, n, r.data(), r.size());
    const Status s2 = im2col_optimised(V(x, xs), a, n, o.data(), o.size());
    return s1.ok() && s2.ok() && std::memcmp(r.data(), o.data(), r.size() * 4) == 0;
}

static void test_hand_calculated() {
    // 1 channel 3x3 input 1..9, 3x3 kernel, pad 1, stride 1: row (kh=0,kw=0) of A is the input shifted down-right with zero border
    const Vec x = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const Shape xs = S({1, 1, 3, 3});
    const ConvAttrs a = attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1);
    Vec o(9 * 9, -1.0f);
    CHECK(im2col_optimised(V(x, xs), a, 0, o.data(), o.size()).ok());
    const Vec row00 = {0, 0, 0, 0, 1, 2, 0, 4, 5};     // k = (0,0): x[oh-1][ow-1]
    const Vec row11 = {1, 2, 3, 4, 5, 6, 7, 8, 9};     // k = (1,1): the input itself
    const Vec row22 = {5, 6, 0, 8, 9, 0, 0, 0, 0};     // k = (2,2): x[oh+1][ow+1]
    CHECK(Vec(o.begin(), o.begin() + 9) == row00);
    CHECK(Vec(o.begin() + 4 * 9, o.begin() + 5 * 9) == row11);
    CHECK(Vec(o.begin() + 8 * 9, o.begin() + 9 * 9) == row22);
    // stride 2, no padding, 1x1 kernel: picks every second pixel in both axes
    const Vec x4 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    Vec o2(4, -1.0f);
    CHECK(im2col_optimised(V(x4, S({1, 1, 4, 4})), attrs(1, 1, 2, 2, 0, 0, 0, 0, 1, 1), 0, o2.data(), o2.size()).ok());
    CHECK(o2 == (Vec{1, 3, 9, 11}));
    // a window that lies completely in the padding: all zero
    Vec o3(1 * 4, -1.0f);
    CHECK(agree(x4, S({1, 1, 4, 4}), attrs(1, 1, 1, 1, 0, 0, 0, 0, 1, 1), 0));
    CHECK(agree(x4, S({1, 1, 4, 4}), attrs(2, 2, 1, 1, 3, 3, 3, 3, 1, 1), 0));  // padding larger than the kernel: border-only rows
}

static void test_resnet_layers() {
    Lcg r{1};
    struct L { u32 c, h, w; ConvAttrs a; };
    const L layers[] = {
        {3, 224, 224, attrs(7, 7, 2, 2, 3, 3, 3, 3, 1, 1)},   // stem
        {64, 56, 56, attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1)},    // layer1
        {64, 56, 56, attrs(3, 3, 2, 2, 1, 1, 1, 1, 1, 1)},    // layer2 first, strided
        {64, 56, 56, attrs(1, 1, 2, 2, 0, 0, 0, 0, 1, 1)},    // 1x1 downsample
        {128, 28, 28, attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1)},
        {256, 14, 14, attrs(3, 3, 2, 2, 1, 1, 1, 1, 1, 1)},
        {256, 14, 14, attrs(1, 1, 2, 2, 0, 0, 0, 0, 1, 1)},
        {512, 7, 7, attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1)},
    };
    for (const L& l : layers) {
        const Vec x = rnd(r, std::size_t{l.c} * l.h * l.w);
        CHECK(agree(x, S({1, l.c, l.h, l.w}), l.a, 0));
    }
}

static void test_random_configs() {
    Lcg r{2024};
    int valid = 0;
    for (int it = 0; it < 4000; ++it) {
        const u32 n = 1 + r.pick(3), c = 1 + r.pick(4), h = 1 + r.pick(14), w = 1 + r.pick(14);
        const ConvAttrs a = attrs(1 + static_cast<int>(r.pick(5)), 1 + static_cast<int>(r.pick(5)), 1 + static_cast<int>(r.pick(4)), 1 + static_cast<int>(r.pick(4)),
                                  static_cast<int>(r.pick(4)), static_cast<int>(r.pick(4)), static_cast<int>(r.pick(4)), static_cast<int>(r.pick(4)),
                                  1 + static_cast<int>(r.pick(3)), 1 + static_cast<int>(r.pick(3)));
        const Vec x = rnd(r, std::size_t{n} * c * h * w);
        bool ok = false;
        CHECK(agree(x, S({n, c, h, w}), a, r.pick(n), &ok));
        valid += ok ? 1 : 0;
    }
    CHECK(valid > 2500);
    std::printf("  random configurations compared: %d valid of 4000\n", valid);
}

static void test_special_values() {
    // NaN, Inf and signed zero are copied bit for bit (and padding is +0.0f, not -0.0f)
    Lcg r{7};
    Vec x = rnd(r, 2 * 6 * 7);
    x[3] = std::numeric_limits<float>::quiet_NaN();
    x[10] = std::numeric_limits<float>::infinity();
    x[11] = -std::numeric_limits<float>::infinity();
    x[12] = -0.0f;
    CHECK(agree(x, S({1, 2, 6, 7}), attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1), 0));
    CHECK(agree(x, S({1, 2, 6, 7}), attrs(3, 3, 2, 2, 2, 2, 2, 2, 2, 1), 0));
    u64 K = 0, P = 0;
    im2col_dims(S({1, 2, 6, 7}), attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1), K, P);
    Vec o(K * P, 3.0f);
    CHECK(im2col_optimised(V(x, S({1, 2, 6, 7})), attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1), 0, o.data(), o.size()).ok());
    CHECK(std::signbit(o[0]) == false && o[0] == 0.0f);  // k=(0,0), first element is padding: +0.0
}

static void test_errors() {
    Lcg r{3};
    const Shape xs = S({2, 2, 5, 5});
    const Vec x = rnd(r, 100);
    const ConvAttrs a = attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1);
    u64 K = 0, P = 0;
    im2col_dims(xs, a, K, P);
    Vec o(K * P, 99.0f);
    auto untouched = [&] { for (float v : o) if (v != 99.0f) return false; return true; };
    EXPECT_BOTH(im2col(V(x, xs), a, 2, o.data(), o.size()), im2col_optimised(V(x, xs), a, 2, o.data(), o.size()), StatusCode::InvalidParameter);  // batch index
    EXPECT_BOTH(im2col(V(x, xs), a, 0, nullptr, o.size()), im2col_optimised(V(x, xs), a, 0, nullptr, o.size()), StatusCode::NullPointer);
    EXPECT_BOTH(im2col(V(x, xs), a, 0, o.data(), o.size() - 1), im2col_optimised(V(x, xs), a, 0, o.data(), o.size() - 1), StatusCode::InvalidShape);
    EXPECT_BOTH(im2col(V(x, xs), a, 0, o.data(), o.size() + 1), im2col_optimised(V(x, xs), a, 0, o.data(), o.size() + 1), StatusCode::InvalidShape);
    ConvAttrs bad = attrs(0, 3, 1, 1, 0, 0, 0, 0, 1, 1);
    EXPECT_BOTH(im2col(V(x, xs), bad, 0, o.data(), o.size()), im2col_optimised(V(x, xs), bad, 0, o.data(), o.size()), StatusCode::InvalidParameter);
    bad = attrs(3, 3, 0, 1, 0, 0, 0, 0, 1, 1);
    EXPECT_BOTH(im2col(V(x, xs), bad, 0, o.data(), o.size()), im2col_optimised(V(x, xs), bad, 0, o.data(), o.size()), StatusCode::InvalidParameter);
    bad = attrs(9, 9, 1, 1, 0, 0, 0, 0, 1, 1);  // window larger than the input
    {
        const Status s1 = im2col(V(x, xs), bad, 0, o.data(), o.size()), s2 = im2col_optimised(V(x, xs), bad, 0, o.data(), o.size());
        CHECK(!s1.ok() && !s2.ok() && s1.code == s2.code);
    }
    CHECK(untouched());
    // the output buffer may not overlap the input
    Vec both(x.size() + K * P);
    std::memcpy(both.data(), x.data(), x.size() * 4);
    TensorView xv;
    make_view(both.data(), xs, xv);
    EXPECT_BOTH(im2col(xv, a, 0, both.data() + 50, K * P), im2col_optimised(xv, a, 0, both.data() + 50, K * P), StatusCode::Aliasing);  // partial
    EXPECT_BOTH(im2col(xv, a, 0, both.data(), K * P), im2col_optimised(xv, a, 0, both.data(), K * P), StatusCode::Aliasing);              // full
    CHECK(im2col_optimised(xv, a, 0, both.data() + x.size(), K * P).ok());                                                               // adjacent: fine
    // huge shapes overflow cleanly
    Vec dummy(4);
    TensorView tiny;
    make_view(dummy.data(), S({1, 1, 2, 2}), tiny);
    EXPECT_BOTH(im2col(tiny, attrs(1 << 30, 1 << 30, 1, 1, 1 << 30, 1 << 30, 1 << 30, 1 << 30, 1, 1), 0, dummy.data(), 4),
                im2col_optimised(tiny, attrs(1 << 30, 1 << 30, 1, 1, 1 << 30, 1 << 30, 1 << 30, 1 << 30, 1, 1), 0, dummy.data(), 4), StatusCode::InvalidShape);
}

static bool conv_agrees(Lcg& r, u32 n, u32 cin, u32 cout, u32 h, u32 w, const ConvAttrs& a, GemmBackend g, bool* valid) {
    const Shape xs = S({n, cin, h, w}), ws = S({cout, cin, static_cast<u32>(a.kh), static_cast<u32>(a.kw)}), bs = S({cout});
    Shape ys;
    if (!conv_output_shape(xs, ws, a, ys).ok()) { *valid = false; return true; }
    *valid = true;
    const Vec x = rnd(r, std::size_t{n} * cin * h * w), wt = rnd(r, std::size_t{cout} * cin * a.kh * a.kw), bias = rnd(r, cout);
    u64 yc = 0, wsf = 0;
    element_count(ys, yc);
    im2col_workspace_floats(xs, ws, a, wsf);
    Vec work(wsf), y1(yc, -1.0f), y2(yc, -2.0f);
    GemmSelection s1, s2;
    s1.backend = s2.backend = g;
    s2.im2col = Im2ColKernel::Optimised;
    const Status a1 = conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(y1, ys), work.data(), work.size(), s1);
    const Status a2 = conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(y2, ys), work.data(), work.size(), s2);
    return a1.ok() && a2.ok() && std::memcmp(y1.data(), y2.data(), yc * 4) == 0;
}

static void test_conv_selection() {
    Lcg r{55};
    int valid = 0;
    for (int it = 0; it < 120; ++it) {
        bool ok = false;
        const ConvAttrs a = attrs(1 + it % 4, 1 + (it / 4) % 4, 1 + it % 3, 1 + (it / 3) % 3, it % 3, (it / 2) % 3, (it / 3) % 3, (it / 5) % 3, 1 + it % 2, 1 + (it / 2) % 2);
        CHECK(conv_agrees(r, 1 + it % 3, 1 + (it * 5) % 7, 1 + (it * 7) % 9, 3 + (it * 3) % 9, 3 + (it * 5) % 9, a, GemmBackend::RowAxpy, &ok));
        valid += ok ? 1 : 0;
        CHECK(conv_agrees(r, 1, 1 + (it * 5) % 7, 1 + (it * 7) % 9, 3 + (it * 3) % 9, 3 + (it * 5) % 9, a, GemmBackend::Blocked, &ok));
    }
    CHECK(valid > 70);
    // an unknown kernel value is refused before anything is written
    const Shape xs = S({1, 2, 5, 5}), ws = S({4, 2, 3, 3}), bs = S({4}), ys = S({1, 4, 3, 3});
    const Vec x = rnd(r, 50), wt = rnd(r, 72), bias = rnd(r, 4);
    Vec y(36, 99.0f), work(162);
    GemmSelection sel;
    sel.im2col = static_cast<Im2ColKernel>(9);
    const Status st = conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), attrs(3, 3, 1, 1, 0, 0, 0, 0, 1, 1), MV(y, ys), work.data(), work.size(), sel);
    CHECK(!st.ok() && st.code == StatusCode::InvalidParameter);
    bool untouched = true;
    for (float v : y) untouched = untouched && v == 99.0f;
    CHECK(untouched);
    CHECK(std::strcmp(to_string(Im2ColKernel::Reference), "reference") == 0 && std::strcmp(to_string(Im2ColKernel::Optimised), "optimised") == 0);
    // profiling hook: the phase times are filled only when requested, and they do not change the result
    {
        Vec ya(36, -1.0f), yb(36, -2.0f);
        ConvPhaseTimes t;
        GemmSelection with, without;
        with.times = &t;
        const ConvAttrs a = attrs(3, 3, 1, 1, 0, 0, 0, 0, 1, 1);
        CHECK(conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(ya, ys), work.data(), work.size(), with).ok());
        CHECK(conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(yb, ys), work.data(), work.size(), without).ok());
        CHECK(std::memcmp(ya.data(), yb.data(), 36 * 4) == 0 && (t.im2col_ns > 0 || t.gemm_ns > 0));
    }
}

int main() {
    std::printf("Phase 9 optimised im2col tests\n");
    struct G { const char* name; void (*fn)(); };
    const G groups[] = {
        {"hand-calculated", test_hand_calculated}, {"ResNet-18 layer shapes", test_resnet_layers}, {"random configurations", test_random_configs},
        {"special values", test_special_values},   {"error paths", test_errors},                   {"conv_im2col selection", test_conv_selection},
    };
    for (const G& g : groups) {
        const int before = g_failures, c0 = g_checks;
        g.fn();
        std::printf("[%s] %s (%d checks)\n", g_failures == before ? "PASS" : "FAIL", g.name, g_checks - c0);
    }
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
