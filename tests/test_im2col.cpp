// Tests for im2col, the scalar GEMM and the im2col convolution (Phase 6). No model or data files needed.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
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
#define EXPECT_CODE(expr, code_)                                                                              \
    do {                                                                                                      \
        const Status st_ = (expr);                                                                            \
        ++g_checks;                                                                                           \
        if (st_.ok() || st_.code != (code_)) {                                                                \
            ++g_failures;                                                                                     \
            std::printf("  FAIL line %d: %s -> %s '%s'\n", __LINE__, #expr, to_string(st_.code), st_.what()); \
        }                                                                                                     \
    } while (0)

static Shape S(std::initializer_list<u32> d) { Shape s; if (!make_shape(d, s).ok()) std::printf("test bug: shape\n"); return s; }
static TensorView V(const Vec& v, const Shape& s) { TensorView t; if (!make_view(v.data(), s, t).ok()) std::printf("test bug: view\n"); return t; }
static MutableTensorView MV(Vec& v, const Shape& s) { MutableTensorView t; if (!make_view(v.data(), s, t).ok()) std::printf("test bug: view\n"); return t; }
static Vec iota(int n, int from = 1) { Vec v(n); for (int i = 0; i < n; ++i) v[i] = static_cast<float>(from + i); return v; }
static bool same_bits(const Vec& a, const Vec& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

static ConvAttrs attrs(int kh, int kw, int sh = 1, int sw = 1, int pt = 0, int pl = 0, int pb = 0, int pr = 0, int dh = 1, int dw = 1) {
    ConvAttrs a;
    a.kh = kh; a.kw = kw; a.stride_h = sh; a.stride_w = sw; a.pad_top = pt; a.pad_left = pl; a.pad_bottom = pb; a.pad_right = pr;
    a.dil_h = dh; a.dil_w = dw; a.group = 1;
    return a;
}

// im2col of batch element n; returns the matrix (test bug marker if the call fails).
static Vec im2col_of(const Vec& x, const Shape& xs, const ConvAttrs& a, u32 n = 0) {
    u64 K = 0, P = 0;
    if (!im2col_dims(xs, a, K, P).ok()) { std::printf("test bug: dims\n"); return {}; }
    Vec out(K * P, -777.0f);
    const Status st = im2col(V(x, xs), a, n, out.data(), out.size());
    if (!st.ok()) { std::printf("test bug: im2col failed: %s\n", st.what()); return {}; }
    return out;
}

static void test_layout() {
    // 1x1 kernel, two channels: A is just the channels as rows
    CHECK(im2col_of(iota(8), S({1, 2, 2, 2}), attrs(1, 1)) == iota(8));
    // second batch element
    CHECK(im2col_of(iota(16), S({2, 2, 2, 2}), attrs(1, 1), 1) == iota(8, 9));
    CHECK(im2col_of(iota(16), S({2, 2, 2, 2}), attrs(1, 1), 0) == iota(8, 1));
    // 2x2 kernel on a 3x3 image: rows are the four kernel offsets, columns the four output positions
    CHECK((im2col_of(iota(9), S({1, 1, 3, 3}), attrs(2, 2)) == Vec{1, 2, 4, 5, 2, 3, 5, 6, 4, 5, 7, 8, 5, 6, 8, 9}));
    // 3x3 kernel, padding 1 on a 2x2 image (boundary patches, nine rows)
    CHECK((im2col_of(iota(4), S({1, 1, 2, 2}), attrs(3, 3, 1, 1, 1, 1, 1, 1)) ==
           Vec{0, 0, 0, 1,   0, 0, 1, 2,   0, 0, 2, 0,   0, 1, 0, 3,   1, 2, 3, 4,   2, 0, 4, 0,   0, 3, 0, 0,   3, 4, 0, 0,   4, 0, 0, 0}));
    // independent strides: 1x2 kernel, stride (2,1), 4x3 image -> 2x2 output
    CHECK((im2col_of(iota(12), S({1, 1, 4, 3}), attrs(1, 2, 2, 1)) == Vec{1, 2, 7, 8, 2, 3, 8, 9}));
    // independent dilation: 2x2 kernel, dilation (2,1), 4x4 image -> 2x3 output
    CHECK((im2col_of(iota(16), S({1, 1, 4, 4}), attrs(2, 2, 1, 1, 0, 0, 0, 0, 2, 1)) ==
           Vec{1, 2, 3, 5, 6, 7,   2, 3, 4, 6, 7, 8,   9, 10, 11, 13, 14, 15,   10, 11, 12, 14, 15, 16}));
    // asymmetric padding: top 1, right 1
    CHECK((im2col_of(iota(4), S({1, 1, 2, 2}), attrs(2, 2, 1, 1, 1, 0, 0, 1)) == Vec{0, 0, 1, 2,   0, 0, 2, 0,   1, 2, 3, 4,   2, 0, 4, 0}));
    // channel order: k = (ci*kh + kh)*kw + kw, so channel 1's rows follow channel 0's
    const Vec two = im2col_of(iota(8), S({1, 2, 2, 2}), attrs(2, 2));  // K = 8, P = 1
    CHECK(two == iota(8));
    // every element is overwritten (the buffer was pre-filled with -777)
    bool clean = true;
    for (float f : im2col_of(iota(25), S({1, 1, 5, 5}), attrs(3, 3, 2, 2, 1, 1, 1, 1))) clean = clean && f != -777.0f;
    CHECK(clean);
}

static void test_im2col_errors() {
    const Vec x = iota(16);
    const Shape xs = S({1, 1, 4, 4});
    Vec out(4 * 9, -1.0f);  // K = 4, P = 9 for a 2x2 kernel
    const ConvAttrs a = attrs(2, 2);
    CHECK(im2col(V(x, xs), a, 0, out.data(), 36).ok());
    // sentinel buffers stay untouched on every failure
    auto untouched = [&](const Vec& v) { for (float f : v) if (f != -5.0f) return false; return true; };
    Vec sent(36, -5.0f);
    EXPECT_CODE(im2col(V(x, xs), a, 1, sent.data(), 36), StatusCode::InvalidParameter);  // batch index out of range
    EXPECT_CODE(im2col(V(x, xs), a, 0, nullptr, 36), StatusCode::NullPointer);
    EXPECT_CODE(im2col(V(x, xs), a, 0, sent.data(), 35), StatusCode::InvalidShape);       // buffer too small
    EXPECT_CODE(im2col(V(x, xs), a, 0, sent.data(), 37), StatusCode::InvalidShape);       // exact size is required
    EXPECT_CODE(im2col(TensorView{}, a, 0, sent.data(), 36), StatusCode::InvalidShape);   // empty view
    EXPECT_CODE(im2col(TensorView{nullptr, xs, 16}, a, 0, sent.data(), 36), StatusCode::NullPointer);
    EXPECT_CODE(im2col(TensorView{x.data(), xs, 15}, a, 0, sent.data(), 36), StatusCode::InvalidShape);  // count mismatch
    EXPECT_CODE(im2col(V(x, S({4, 4})), a, 0, sent.data(), 36), StatusCode::InvalidShape);               // rank 2
    EXPECT_CODE(im2col(V(x, xs), attrs(5, 5), 0, sent.data(), 36), StatusCode::ShapeMismatch);           // kernel larger than the input
    EXPECT_CODE(im2col(V(x, xs), attrs(2, 2, 1, 1, 0, 0, 0, 0, 4, 1), 0, sent.data(), 36), StatusCode::ShapeMismatch);  // dilated kernel too large
    EXPECT_CODE(im2col(V(x, xs), attrs(2, 2, 0, 1), 0, sent.data(), 36), StatusCode::InvalidParameter);  // stride 0
    EXPECT_CODE(im2col(V(x, xs), attrs(0, 2), 0, sent.data(), 36), StatusCode::InvalidParameter);
    EXPECT_CODE(im2col(V(x, xs), attrs(2, 2, 1, 1, -1, 0, 0, 0), 0, sent.data(), 36), StatusCode::InvalidParameter);  // negative padding
    EXPECT_CODE(im2col(V(x, xs), attrs(2, 2, 1, 1, 0, 0, 0, 0, 0, 1), 0, sent.data(), 36), StatusCode::InvalidParameter);
    CHECK(untouched(sent));
    // the output may not overlap the input, fully or partially
    Vec big(64, 0.0f);
    TensorView over{big.data(), xs, 16};
    EXPECT_CODE(im2col(over, a, 0, big.data(), 36), StatusCode::Aliasing);
    EXPECT_CODE(im2col(over, a, 0, big.data() + 10, 36), StatusCode::Aliasing);
    CHECK(im2col(over, a, 0, big.data() + 16, 36).ok());  // adjacent but disjoint is fine
}


static void test_gemm() {
    const Vec b{1, 2, 3, 4}, a{1, 2, 3, 4, 5, 6}, bias{10, 20};
    Vec y(6, -1.0f);
    CHECK(gemm_bias_rowmajor(b.data(), 2, 2, a.data(), 3, bias.data(), y.data()).ok());
    CHECK((y == Vec{19, 22, 25, 39, 46, 53}));  // hand-calculated; the bias is added exactly once
    // result does not depend on what y held before
    CHECK(gemm_bias_rowmajor(b.data(), 2, 2, a.data(), 3, bias.data(), y.data()).ok() && (y == Vec{19, 22, 25, 39, 46, 53}));
    // k = 1, p = 1
    const Vec b1{2}, a1{3}, bi1{0.5f};
    Vec y1(1);
    CHECK(gemm_bias_rowmajor(b1.data(), 1, 1, a1.data(), 1, bi1.data(), y1.data()).ok() && y1[0] == 6.5f);
    Vec sent(6, -5.0f);
    EXPECT_CODE(gemm_bias_rowmajor(nullptr, 2, 2, a.data(), 3, bias.data(), sent.data()), StatusCode::NullPointer);
    EXPECT_CODE(gemm_bias_rowmajor(b.data(), 2, 2, nullptr, 3, bias.data(), sent.data()), StatusCode::NullPointer);
    EXPECT_CODE(gemm_bias_rowmajor(b.data(), 2, 2, a.data(), 3, nullptr, sent.data()), StatusCode::NullPointer);
    EXPECT_CODE(gemm_bias_rowmajor(b.data(), 2, 2, a.data(), 3, bias.data(), nullptr), StatusCode::NullPointer);
    EXPECT_CODE(gemm_bias_rowmajor(b.data(), 0, 2, a.data(), 3, bias.data(), sent.data()), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_rowmajor(b.data(), 2, 0, a.data(), 3, bias.data(), sent.data()), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_rowmajor(b.data(), 2, 2, a.data(), 0, bias.data(), sent.data()), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_rowmajor(b.data(), u64{1} << 41, 2, a.data(), 3, bias.data(), sent.data()), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_rowmajor(b.data(), 2, UINT64_MAX, a.data(), UINT64_MAX, bias.data(), sent.data()), StatusCode::InvalidShape);  // k*p would wrap
    bool ok = true;
    for (float f : sent) ok = ok && f == -5.0f;
    CHECK(ok);
}

static void test_workspace_sizing() {
    u64 f = 0, k = 0, p = 0;
    // ResNet-18 conv1: [1,3,224,224], 7x7 stride 2 pad 3 -> K = 147, P = 112*112
    CHECK(im2col_workspace_floats(S({1, 3, 224, 224}), S({64, 3, 7, 7}), attrs(7, 7, 2, 2, 3, 3, 3, 3), f).ok() && f == 147u * 12544u);
    CHECK(im2col_dims(S({1, 3, 224, 224}), attrs(7, 7, 2, 2, 3, 3, 3, 3), k, p).ok() && k == 147 && p == 12544);
    // batch does not enlarge the workspace (one batch element at a time)
    CHECK(im2col_workspace_floats(S({4, 3, 224, 224}), S({64, 3, 7, 7}), attrs(7, 7, 2, 2, 3, 3, 3, 3), f).ok() && f == 147u * 12544u);
    // weights that do not match are rejected like conv_output_shape does
    EXPECT_CODE(im2col_workspace_floats(S({1, 3, 8, 8}), S({4, 2, 3, 3}), attrs(3, 3), f), StatusCode::ShapeMismatch);
    EXPECT_CODE(im2col_workspace_floats(S({1, 3, 8, 8}), S({4, 3, 5, 5}), attrs(3, 3), f), StatusCode::ShapeMismatch);
    // overflow / size limit: K*P of about 1e13 elements (2^12*9 rows x 2^28 columns) must be refused, not wrapped
    EXPECT_CODE(im2col_workspace_floats(S({1, 4096, 16384, 16384}), S({1, 4096, 3, 3}), attrs(3, 3, 1, 1, 1, 1, 1, 1), f), StatusCode::InvalidShape);
    EXPECT_CODE(im2col_dims(S({1, 4096, 16384, 16384}), attrs(3, 3, 1, 1, 1, 1, 1, 1), k, p), StatusCode::InvalidShape);
    // the largest legal matrix (K*P = 2^40) is accepted by the size check
    CHECK(im2col_dims(S({1, 1 << 14, 1 << 13, 1 << 13}), attrs(1, 1), k, p).ok() && k * p == (u64{1} << 40));
    // huge kernel attributes are caught by the output-size check before any multiplication
    EXPECT_CODE(im2col_dims(S({1, 1, 4, 4}), attrs(2147483647, 2147483647), k, p), StatusCode::ShapeMismatch);
}

static void test_conv_im2col_basic() {
    // same hand-calculated cases as the direct convolution tests
    const Vec x = iota(9);
    Vec y(4), ws(16);  // K = 4, P = 4
    CHECK(conv_im2col(V(x, S({1, 1, 3, 3})), V(Vec{1, 2, 3, 4}, S({1, 1, 2, 2})), V(Vec{0.5f}, S({1})), attrs(2, 2), MV(y, S({1, 1, 2, 2})), ws.data(), ws.size()).ok());
    CHECK((y == Vec{37.5f, 47.5f, 67.5f, 77.5f}));  // 1*1+2*2+3*4+4*5 = 37, ...  plus 0.5
    // 1x1 conv, 2 -> 3 channels
    const Vec x2{1, 2, 3, 4, 10, 20, 30, 40}, w2{1, 0, 0, 1, 1, 1}, b2{0, 100, -1};
    Vec y2(12), ws2(8);
    CHECK(conv_im2col(V(x2, S({1, 2, 2, 2})), V(w2, S({3, 2, 1, 1})), V(b2, S({3})), attrs(1, 1), MV(y2, S({1, 3, 2, 2})), ws2.data(), ws2.size()).ok());
    CHECK((y2 == Vec{1, 2, 3, 4, 110, 120, 130, 140, 10, 21, 32, 43}));
}

static void test_conv_im2col_errors() {
    const Vec x = iota(16), w{1, 1, 1, 1}, bias{0.0f};
    const Shape xs = S({1, 1, 4, 4}), ws_shape = S({1, 1, 2, 2}), ys = S({1, 1, 3, 3});
    const ConvAttrs a = attrs(2, 2);
    Vec y(9, -5.0f), ws(36, -6.0f);
    auto y_untouched = [&] { for (float f : y) if (f != -5.0f) return false; return true; };
    EXPECT_CODE(conv_im2col(V(x, xs), V(w, ws_shape), V(bias, S({1})), a, MV(y, ys), ws.data(), 35), StatusCode::InvalidParameter);  // workspace too small
    EXPECT_CODE(conv_im2col(V(x, xs), V(w, ws_shape), V(bias, S({1})), a, MV(y, ys), nullptr, 36), StatusCode::NullPointer);
    Vec wrong_y(4, -5.0f);
    EXPECT_CODE(conv_im2col(V(x, xs), V(w, ws_shape), V(bias, S({1})), a, MV(wrong_y, S({1, 1, 2, 2})), ws.data(), 36), StatusCode::ShapeMismatch);
    EXPECT_CODE(conv_im2col(V(x, xs), V(w, ws_shape), V(Vec{0, 0}, S({2})), a, MV(y, ys), ws.data(), 36), StatusCode::ShapeMismatch);  // bad bias
    EXPECT_CODE(conv_im2col(V(x, xs), V(w, ws_shape), V(bias, S({1})), attrs(5, 5), MV(y, ys), ws.data(), 36), StatusCode::ShapeMismatch);
    ConvAttrs grouped = a;
    grouped.group = 2;
    EXPECT_CODE(conv_im2col(V(x, xs), V(w, ws_shape), V(bias, S({1})), grouped, MV(y, ys), ws.data(), 36), StatusCode::Unsupported);
    EXPECT_CODE(conv_im2col(V(x, xs), V(w, ws_shape), V(bias, S({1})), a, MutableTensorView{}, ws.data(), 36), StatusCode::InvalidShape);
    CHECK(y_untouched());
    // aliasing: output partly over the input; workspace over the output, input, weights or bias
    Vec shared(40, 0.0f);
    EXPECT_CODE(conv_im2col(TensorView{shared.data(), xs, 16}, V(w, ws_shape), V(bias, S({1})), a, MutableTensorView{shared.data() + 12, ys, 9}, ws.data(), 36), StatusCode::Aliasing);
    EXPECT_CODE(conv_im2col(V(x, xs), V(w, ws_shape), V(bias, S({1})), a, MV(y, ys), y.data(), 9), StatusCode::InvalidParameter);  // too small AND overlapping: size is reported first
    Vec ws_over_y(45, -6.0f);
    EXPECT_CODE(conv_im2col(V(x, xs), V(w, ws_shape), V(bias, S({1})), a, MutableTensorView{ws_over_y.data() + 36, ys, 9}, ws_over_y.data() + 5, 40), StatusCode::Aliasing);
    EXPECT_CODE(conv_im2col(TensorView{shared.data(), xs, 16}, V(w, ws_shape), V(bias, S({1})), a, MV(y, ys), shared.data() + 8, 36), StatusCode::Aliasing);
    CHECK(y_untouched());
    // success after the failures, with a workspace larger than needed; contents of the workspace never matter
    Vec big_ws(100, std::numeric_limits<float>::quiet_NaN());
    CHECK(conv_im2col(V(x, xs), V(w, ws_shape), V(bias, S({1})), a, MV(y, ys), big_ws.data(), big_ws.size()).ok());
    CHECK((y == Vec{14, 18, 22, 30, 34, 38, 46, 50, 54}));
    // repeated calls reusing the same workspace give the same answer
    Vec y_again(9);
    CHECK(conv_im2col(V(x, xs), V(w, ws_shape), V(bias, S({1})), a, MV(y_again, ys), big_ws.data(), big_ws.size()).ok() && same_bits(y, y_again));
}

// ---- deterministic randomized comparison with the direct convolution
struct Lcg {
    std::uint64_t s;
    explicit Lcg(std::uint64_t seed) : s(seed) {}
    std::uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<std::uint32_t>(s >> 33); }
    int range(int lo, int hi) { return lo + static_cast<int>(next() % static_cast<std::uint32_t>(hi - lo + 1)); }
    float value() { return static_cast<float>(static_cast<int>(next() % 2001) - 1000) / 250.0f; }  // multiples of 1/250 in [-4,4]
};

static double g_max_abs_diff = 0;  // largest |direct - im2col| seen (expected exactly 0)

static void compare_once(Lcg& r, int n, int cin, int cout, int h, int w, const ConvAttrs& a) {
    const Shape xs = S({static_cast<u32>(n), static_cast<u32>(cin), static_cast<u32>(h), static_cast<u32>(w)});
    const Shape ws = S({static_cast<u32>(cout), static_cast<u32>(cin), static_cast<u32>(a.kh), static_cast<u32>(a.kw)});
    Vec x(n * cin * h * w), wt(cout * cin * a.kh * a.kw), bias(cout);
    for (float& v : x) v = r.value();
    for (float& v : wt) v = r.value();
    for (float& v : bias) v = r.value();
    Shape ys;
    const Status shape_status = conv_output_shape(xs, ws, a, ys);
    u64 need = 0;
    const Status ws_status = im2col_workspace_floats(xs, ws, a, need);
    CHECK(shape_status.ok() == ws_status.ok());  // the same configurations are valid for both paths
    if (!shape_status.ok()) return;
    u64 cnt = 0;
    element_count(ys, cnt);
    Vec yd(cnt, 1.0f), yi(cnt, 2.0f), work(need, std::numeric_limits<float>::quiet_NaN());
    const Status s1 = conv(V(x, xs), V(wt, ws), V(bias, S({static_cast<u32>(cout)})), a, MV(yd, ys));
    const Status s2 = conv_im2col(V(x, xs), V(wt, ws), V(bias, S({static_cast<u32>(cout)})), a, MV(yi, ys), work.data(), work.size());
    CHECK(s1.ok() && s2.ok());
    CHECK(same_bits(yd, yi));
    for (std::size_t i = 0; i < yd.size(); ++i) g_max_abs_diff = std::fmax(g_max_abs_diff, std::fabs(static_cast<double>(yd[i]) - static_cast<double>(yi[i])));
}

static void test_differential() {
    Lcg r(12345);
    int compared = 0;
    for (int i = 0; i < 600; ++i) {
        const int n = r.range(1, 3), cin = r.range(1, 5), cout = r.range(1, 6), h = r.range(1, 10), w = r.range(1, 10);
        const ConvAttrs a = attrs(r.range(1, 4), r.range(1, 4), r.range(1, 3), r.range(1, 3), r.range(0, 3), r.range(0, 3), r.range(0, 3), r.range(0, 3), r.range(1, 3), r.range(1, 2));
        Shape ys;
        if (conv_output_shape(S({static_cast<u32>(n), static_cast<u32>(cin), static_cast<u32>(h), static_cast<u32>(w)}),
                              S({static_cast<u32>(cout), static_cast<u32>(cin), static_cast<u32>(a.kh), static_cast<u32>(a.kw)}), a, ys).ok()) ++compared;
        compare_once(r, n, cin, cout, h, w, a);
    }
    CHECK(compared > 300);  // enough of the random configurations were valid
    // ResNet-like shapes: 7x7/2 stem, 3x3 same-padding, 1x1/2 downsample, 3x3/2
    compare_once(r, 1, 3, 8, 32, 32, attrs(7, 7, 2, 2, 3, 3, 3, 3));
    compare_once(r, 1, 16, 16, 14, 14, attrs(3, 3, 1, 1, 1, 1, 1, 1));
    compare_once(r, 1, 16, 32, 14, 14, attrs(1, 1, 2, 2));
    compare_once(r, 2, 16, 32, 14, 14, attrs(3, 3, 2, 2, 1, 1, 1, 1));
    // 1x1 output and single-element channels
    compare_once(r, 1, 1, 1, 1, 1, attrs(1, 1));
    compare_once(r, 1, 1, 1, 3, 3, attrs(3, 3));
    // special values: signed zero, Inf in a padded-away position, large and tiny magnitudes behave like the direct loops
    {
        const Shape xs = S({1, 1, 2, 2}), ws = S({1, 1, 2, 2}), ys = S({1, 1, 1, 1});
        const Vec x{1e30f, -1e30f, 1e-30f, 0.0f}, wt{1e10f, 1.0f, 1.0f, -0.0f}, bias{-0.0f};
        Vec yd(1), yi(1), work(4);
        CHECK(conv(V(x, xs), V(wt, ws), V(bias, S({1})), attrs(2, 2), MV(yd, ys)).ok());
        CHECK(conv_im2col(V(x, xs), V(wt, ws), V(bias, S({1})), attrs(2, 2), MV(yi, ys), work.data(), 4).ok());
        CHECK(same_bits(yd, yi));
    }
    CHECK(g_max_abs_diff == 0.0);
    std::printf("  differential: %d valid random configurations compared bit-for-bit with the direct convolution, max |difference| %.3g\n", compared, g_max_abs_diff);
}

// Bit-identity with the direct convolution holds for finite weights and biases. Non-finite *inputs* behave identically in both
// paths; a non-finite *weight* that lines up with padding diverges: the direct loops skip padded taps, im2col multiplies by 0.
static void test_non_finite_values() {
    auto same_or_both_nan = [](const Vec& a, const Vec& b) {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i)
            if (!(std::isnan(a[i]) && std::isnan(b[i])) && std::memcmp(&a[i], &b[i], 4) != 0) return false;
        return true;
    };
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    // non-finite inputs, finite weights: identical results in both paths
    {
        const Shape xs = S({1, 1, 3, 3}), ws = S({1, 1, 2, 2}), ys = S({1, 1, 2, 2});
        const Vec x{1, inf, 3, nan, 5, -inf, 7, 8, 9}, w{1, 0, -2, 0.5f}, b{1};
        Vec yd(4), yi(4), work(16);
        CHECK(conv(V(x, xs), V(w, ws), V(b, S({1})), attrs(2, 2), MV(yd, ys)).ok());
        CHECK(conv_im2col(V(x, xs), V(w, ws), V(b, S({1})), attrs(2, 2), MV(yi, ys), work.data(), 16).ok());
        CHECK(same_or_both_nan(yd, yi));
    }
    // an Inf weight on a tap that only ever sees padding: direct skips it, im2col computes Inf * 0 = NaN (documented limitation)
    {
        const Shape xs = S({1, 1, 1, 1}), ws = S({1, 1, 3, 3}), ys = S({1, 1, 1, 1});
        const Vec x{2.0f}, w{inf, 1, 1, 1, 1, 1, 1, 1, 1}, b{0.0f};
        Vec yd(1), yi(1), work(9);
        CHECK(conv(V(x, xs), V(w, ws), V(b, S({1})), attrs(3, 3, 1, 1, 1, 1, 1, 1), MV(yd, ys)).ok());
        CHECK(conv_im2col(V(x, xs), V(w, ws), V(b, S({1})), attrs(3, 3, 1, 1, 1, 1, 1, 1), MV(yi, ys), work.data(), 9).ok());
        CHECK(yd[0] == 2.0f);       // only the centre tap touches real data
        CHECK(std::isnan(yi[0]));   // the documented divergence
    }
}

int main() {
    struct { const char* name; void (*fn)(); } groups[] = {
        {"im2col layout", test_layout}, {"im2col errors", test_im2col_errors}, {"gemm", test_gemm}, {"workspace sizing", test_workspace_sizing},
        {"conv_im2col basic", test_conv_im2col_basic}, {"conv_im2col errors", test_conv_im2col_errors}, {"differential vs direct", test_differential}, {"non-finite values", test_non_finite_values}};
    for (const auto& g : groups) {
        const int before = g_failures;
        g.fn();
        std::printf("%-24s %s\n", g.name, g_failures == before ? "ok" : "FAILED");
    }
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
