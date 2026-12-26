// Tests for the Phase 3 tensor views and reference operators.
//
// Usage: test_operators <resnet18.cvrt> <reference-dir>
//
// Expected values in the operator tests are calculated by hand (the arithmetic is shown in comments)
// and are exactly representable in FP32, so they are compared bit-for-bit. They are never produced by
// calling the operator under test. The last group loads the official model and the tracked PyTorch
// reference tensors (.npy) and compares stem / layer1 / tail results numerically; it needs no Python.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "model/loader.h"
#include "runtime/model_bridge.h"
#include "runtime/operators/operators.h"

using namespace convrt::runtime;
using convrt::model::ConvAttrs;
using convrt::model::GemmAttrs;
using convrt::model::MaxPoolAttrs;
using convrt::model::ReduceMeanAttrs;
using convrt::model::ReshapeAttrs;
using Vec = std::vector<float>;

// --------------------------------------------------------------------------- framework
static int g_checks = 0, g_failures = 0, g_groups = 0;
static std::string g_current;

#define CHECK(cond)                                                                                 \
    do {                                                                                            \
        ++g_checks;                                                                                 \
        if (!(cond)) {                                                                              \
            ++g_failures;                                                                           \
            std::printf("  FAIL [%s] line %d: %s\n", g_current.c_str(), __LINE__, #cond);         \
        }                                                                                           \
    } while (0)

// The operation must fail with `code`, and its message must name the operator and contain `text`.
static void expect_error(const Status& s, StatusCode code, const char* op, const char* text, int line) {
    ++g_checks;
    const bool ok = !s.ok() && s.code == code && std::strstr(s.what(), op) == s.what() && std::strstr(s.what(), text) != nullptr;
    if (!ok) {
        ++g_failures;
        std::printf("  FAIL [%s] line %d: expected %s/'%s', got %s '%s'\n", g_current.c_str(), line, to_string(code), text,
                    to_string(s.code), s.what());
    }
}
#define EXPECT_ERROR(expr, code, op, text) expect_error((expr), (code), (op), (text), __LINE__)

static void expect_ok(const Status& s, int line) {
    ++g_checks;
    if (!s.ok()) {
        ++g_failures;
        std::printf("  FAIL [%s] line %d: unexpected error '%s'\n", g_current.c_str(), line, s.what());
    }
}
#define EXPECT_OK(expr) expect_ok((expr), __LINE__)

// Bit-exact comparison of float vectors (all expected values are exactly representable).
static void expect_equal(const Vec& got, const Vec& want, int line) {
    ++g_checks;
    bool same = got.size() == want.size();
    for (size_t i = 0; same && i < got.size(); ++i) same = got[i] == want[i] || (std::isinf(got[i]) && got[i] == want[i]);
    if (!same) {
        ++g_failures;
        std::printf("  FAIL [%s] line %d: got {", g_current.c_str(), line);
        for (float v : got) std::printf(" %g", static_cast<double>(v));
        std::printf(" } want {");
        for (float v : want) std::printf(" %g", static_cast<double>(v));
        std::printf(" }\n");
    }
}
#define EXPECT_VEC(got, want) expect_equal((got), (want), __LINE__)

// --------------------------------------------------------------------------- helpers
static Shape S(std::initializer_list<u32> d) {
    Shape s;
    if (!make_shape(d, s).ok()) std::printf("test bug: invalid shape\n");
    return s;
}
static TensorView V(const Vec& v, const Shape& s) {
    TensorView t;
    const Status st = make_view(v.data(), s, t);
    if (!st.ok() || v.size() != t.count) std::printf("test bug: bad view %s\n", st.what());
    return t;
}
static MutableTensorView MV(Vec& v, const Shape& s) {
    MutableTensorView t;
    const Status st = make_view(v.data(), s, t);
    if (!st.ok() || v.size() != t.count) std::printf("test bug: bad view %s\n", st.what());
    return t;
}
static Vec iota(size_t n, float start = 1.0f) {
    Vec v(n);
    for (size_t i = 0; i < n; ++i) v[i] = start + static_cast<float>(i);
    return v;
}
static ConvAttrs conv_attrs(int kh, int kw, int sh = 1, int sw = 1, int pt = 0, int pl = 0, int pb = 0, int pr = 0, int dh = 1, int dw = 1) {
    return ConvAttrs{kh, kw, sh, sw, pt, pl, pb, pr, dh, dw, 1};
}
static MaxPoolAttrs pool_attrs(int kh, int kw, int sh = 1, int sw = 1, int pt = 0, int pl = 0, int pb = 0, int pr = 0, int dh = 1, int dw = 1) {
    return MaxPoolAttrs{kh, kw, sh, sw, pt, pl, pb, pr, dh, dw, 0};
}
static GemmAttrs gemm_attrs() { return GemmAttrs{0, 1, 1.0f, 1.0f}; }
static ReduceMeanAttrs mean_attrs() {
    ReduceMeanAttrs a;
    a.keepdims = 1;
    a.num_axes = 2;
    a.axes = {2, 3, 0, 0};
    return a;
}

// Runs a conv with the given data and returns the output vector (test bug if the call fails).
static Vec run_conv(const Vec& x, const Shape& xs, const Vec& w, const Shape& ws, const Vec& b, const ConvAttrs& a) {
    Shape ys;
    EXPECT_OK(conv_output_shape(xs, ws, a, ys));
    u64 n = 0;
    element_count(ys, n);
    Vec y(static_cast<size_t>(n), -777.0f);
    EXPECT_OK(conv(V(x, xs), V(w, ws), V(b, S({ws[0]})), a, MV(y, ys)));
    return y;
}

// --------------------------------------------------------------------------- tensor tests
static void test_tensor_shapes() {
    Shape s2, s4;
    EXPECT_OK(make_shape({3, 4}, s2));
    EXPECT_OK(make_shape({2, 3, 4, 5}, s4));
    u64 n = 0;
    CHECK(element_count(s2, n) && n == 12);
    CHECK(element_count(s4, n) && n == 120);
    const auto st2 = contiguous_strides(s2);
    CHECK(st2[0] == 4 && st2[1] == 1 && st2[2] == 0 && st2[3] == 0);
    const auto st4 = contiguous_strides(s4);
    CHECK(st4[0] == 60 && st4[1] == 20 && st4[2] == 5 && st4[3] == 1);
    Shape input;
    EXPECT_OK(make_shape({1, 3, 224, 224}, input));
    CHECK(contiguous_strides(input)[0] == 150528 && contiguous_strides(input)[1] == 50176);
    CHECK(to_string(input) == "[1,3,224,224]");
    CHECK(to_string(S({1000})) == "[1000]");
    CHECK(S({2, 3}) == S({2, 3}) && S({2, 3}) != S({3, 2}) && S({2, 3}) != S({2, 3, 1}));

    Shape bad;
    EXPECT_ERROR(make_shape({}, bad), StatusCode::InvalidShape, "Shape", "rank 0");
    EXPECT_ERROR(make_shape({1, 2, 3, 4, 5}, bad), StatusCode::InvalidShape, "Shape", "rank 5");
    EXPECT_ERROR(make_shape({2, 0, 3}, bad), StatusCode::InvalidShape, "Shape", "zero");
    EXPECT_ERROR(validate_shape(shape_of({1, 2, 3, 4, 5}), "T"), StatusCode::InvalidShape, "T", "rank");
    Shape unused = shape_of({2, 3});
    unused.dims[3] = 9;
    EXPECT_ERROR(validate_shape(unused, "T"), StatusCode::InvalidShape, "T", "unused dimension");
    CHECK(to_string(shape_of({1, 2, 3, 4, 5})) == "[rank 5]");

    // overflow of the element count: 65536^4 = 2^64
    const u32 big[4] = {65536, 65536, 65536, 65536};
    EXPECT_ERROR(make_shape(big, 4, bad), StatusCode::InvalidShape, "Shape", "overflows");
    Shape ov;
    ov.rank = 4;
    ov.dims = {65536, 65536, 65536, 65536};
    CHECK(!element_count(ov, n));
    // fits in 64 bits but exceeds the 2^40 element cap
    const u32 huge[3] = {1u << 20, 1u << 20, 1u << 20};
    Shape h;
    h.rank = 3;
    h.dims = {1u << 20, 1u << 20, 1u << 20, 0};
    CHECK(element_count(h, n) && n == (u64{1} << 60));
    EXPECT_ERROR(make_shape(huge, 3, bad), StatusCode::InvalidShape, "Shape", "2^40");
    EXPECT_ERROR(make_shape(nullptr, 2, bad), StatusCode::InvalidShape, "Shape", "rank");
}

static void test_tensor_views() {
    Vec data = iota(12);
    const Shape s = S({3, 4});
    TensorView v;
    EXPECT_OK(make_view(data.data(), s, v));
    CHECK(v.data == data.data() && v.count == 12 && v.shape == s);
    MutableTensorView m;
    EXPECT_OK(make_view(data.data(), s, m));
    const TensorView as_const = m;  // implicit, same memory
    CHECK(as_const.data == data.data() && as_const.count == 12);
    // the view does not own: destroying/copying views never touches the data
    { TensorView copy = v; (void)copy; }
    CHECK(data[11] == 12.0f);

    const float* null_in = nullptr;
    EXPECT_ERROR(make_view(null_in, s, v), StatusCode::NullPointer, "TensorView", "null");
    float* null_out = nullptr;
    EXPECT_ERROR(make_view(null_out, s, m), StatusCode::NullPointer, "TensorView", "null");
    EXPECT_ERROR(make_view(data.data(), shape_of({0, 4}), v), StatusCode::InvalidShape, "TensorView", "zero");
    EXPECT_ERROR(make_view(data.data(), Shape{}, v), StatusCode::InvalidShape, "TensorView", "rank 0");

    // hand-built (inconsistent) views are re-validated by validate_view and by every operator
    TensorView hand{data.data(), s, 11};
    EXPECT_ERROR(validate_view(hand, "Op", "input"), StatusCode::InvalidShape, "Op", "element count");
    TensorView nul{nullptr, s, 12};
    EXPECT_ERROR(validate_view(nul, "Op", "input"), StatusCode::NullPointer, "Op", "null");
    Vec y(12);
    EXPECT_ERROR(relu(nul, MV(y, s)), StatusCode::NullPointer, "Relu", "null");
    EXPECT_ERROR(relu(hand, MV(y, s)), StatusCode::InvalidShape, "Relu", "element count");
    EXPECT_OK(validate_view(v, "Op", "input"));

    CHECK(ranges_overlap(data.data(), 6, data.data() + 5, 6));
    CHECK(!ranges_overlap(data.data(), 6, data.data() + 6, 6));
}

// --------------------------------------------------------------------------- Conv
static void test_conv() {
    // 2x2 kernel [1 2; 3 4] over 3x3 = 1..9, cross-correlation (no flip), bias 0.5:
    //   y00 = 1*1+2*2+4*3+5*4 = 37   y01 = 2*1+3*2+5*3+6*4 = 47
    //   y10 = 4*1+5*2+7*3+8*4 = 67   y11 = 5*1+6*2+8*3+9*4 = 77     (a flipped kernel would give 23 at y00)
    EXPECT_VEC(run_conv(iota(9), S({1, 1, 3, 3}), Vec{1, 2, 3, 4}, S({1, 1, 2, 2}), Vec{0.5f}, conv_attrs(2, 2)),
               (Vec{37.5f, 47.5f, 67.5f, 77.5f}));

    // 1x1 conv, 2 -> 3 channels. x ch0 = 1..4, ch1 = 10,20,30,40
    //   co0 = ch0 + ch1 = 11,22,33,44          co1 = 2*ch0 - ch1 + 1 = -7,-15,-23,-31
    //   co2 = 0.5*ch1 - 1 = 4,9,14,19
    {
        Vec x = {1, 2, 3, 4, 10, 20, 30, 40};
        Vec w = {1, 1, 2, -1, 0, 0.5f};
        Vec b = {0, 1, -1};
        EXPECT_VEC(run_conv(x, S({1, 2, 2, 2}), w, S({3, 2, 1, 1}), b, conv_attrs(1, 1)),
                   (Vec{11, 22, 33, 44, -7, -15, -23, -31, 4, 9, 14, 19}));
    }

    // 3x3 all-ones kernel, padding 1: zero-padded box sums of 1..9
    //   12 21 16 / 27 45 33 / 24 39 28
    EXPECT_VEC(run_conv(iota(9), S({1, 1, 3, 3}), Vec(9, 1.0f), S({1, 1, 3, 3}), Vec{0}, conv_attrs(3, 3, 1, 1, 1, 1, 1, 1)),
               (Vec{12, 21, 16, 27, 45, 33, 24, 39, 28}));

    // asymmetric padding: top 1, left 0, bottom 0, right 1, 2x2 ones over 1..9 -> 3x3 output
    //   3 5 3 / 12 16 9 / 24 28 15
    EXPECT_VEC(run_conv(iota(9), S({1, 1, 3, 3}), Vec(4, 1.0f), S({1, 1, 2, 2}), Vec{0}, conv_attrs(2, 2, 1, 1, 1, 0, 0, 1)),
               (Vec{3, 5, 3, 12, 16, 9, 24, 28, 15}));

    // stride 2, 3x3 ones over 1..25: windows at (0,0),(0,2),(2,0),(2,2) = 63 81 153 171
    EXPECT_VEC(run_conv(iota(25), S({1, 1, 5, 5}), Vec(9, 1.0f), S({1, 1, 3, 3}), Vec{0}, conv_attrs(3, 3, 2, 2)),
               (Vec{63, 81, 153, 171}));

    // independent strides: 1x1 kernel, stride (1,2) over 3x5 = 1..15 -> columns 0,2,4 of every row
    EXPECT_VEC(run_conv(iota(15), S({1, 1, 3, 5}), Vec{1}, S({1, 1, 1, 1}), Vec{0}, conv_attrs(1, 1, 1, 2)),
               (Vec{1, 3, 5, 6, 8, 10, 11, 13, 15}));

    // dilation 2 (2x2 ones, taps 2 apart) over 5x5 = 1..25 -> 3x3
    //   y[i][j] = x[i][j] + x[i][j+2] + x[i+2][j] + x[i+2][j+2]
    EXPECT_VEC(run_conv(iota(25), S({1, 1, 5, 5}), Vec(4, 1.0f), S({1, 1, 2, 2}), Vec{0}, conv_attrs(2, 2, 1, 1, 0, 0, 0, 0, 2, 2)),
               (Vec{28, 32, 36, 48, 52, 56, 68, 72, 76}));
    // independent dilations: 1x2 kernel with dil_w = 2 over 2x5 = 1..10 -> x[r][j] + x[r][j+2]
    EXPECT_VEC(run_conv(iota(10), S({1, 1, 2, 5}), Vec{1, 1}, S({1, 1, 1, 2}), Vec{0}, conv_attrs(1, 2, 1, 1, 0, 0, 0, 0, 1, 2)),
               (Vec{4, 6, 8, 14, 16, 18}));

    // batch 2, Cin 2, Cout 2, 2x2 kernel on 2x2 input -> [2,2,1,1]
    //   x batch0: ch0 = 1 2 3 4, ch1 = 5 6 7 8; batch1 = 2 * batch0
    //   co0 = x[ci0](0,0) + x[ci1](1,1) + 10;  co1 = x[ci0](0,1) + sum(ci1) - 10
    //   batch0: co0 = 1 + 8 + 10 = 19, co1 = 2 + 26 - 10 = 18;  batch1: co0 = 2 + 16 + 10 = 28, co1 = 4 + 52 - 10 = 46
    {
        Vec x = {1, 2, 3, 4, 5, 6, 7, 8, 2, 4, 6, 8, 10, 12, 14, 16};
        Vec w = {1, 0, 0, 0,  0, 0, 0, 1,   0, 1, 0, 0,  1, 1, 1, 1};
        Vec b = {10, -10};
        EXPECT_VEC(run_conv(x, S({2, 2, 2, 2}), w, S({2, 2, 2, 2}), b, conv_attrs(2, 2)), (Vec{19, 18, 28, 46}));
    }
    // output shape helper: 7x7 / stride 2 / pad 3 on 224 -> 112 (the ResNet stem)
    {
        Shape y;
        EXPECT_OK(conv_output_shape(S({1, 3, 224, 224}), S({64, 3, 7, 7}), conv_attrs(7, 7, 2, 2, 3, 3, 3, 3), y));
        CHECK(y == S({1, 64, 112, 112}));
    }

    // ---- invalid requests; the output buffer must stay untouched
    Vec x = iota(9), w = {1, 2, 3, 4}, b = {0};
    const Shape xs = S({1, 1, 3, 3}), ws = S({1, 1, 2, 2});
    Vec y(4, -777.0f);
    const Shape ys = S({1, 1, 2, 2});
    const ConvAttrs ok = conv_attrs(2, 2);
    EXPECT_OK(conv(V(x, xs), V(w, ws), V(b, S({1})), ok, MV(y, ys)));
    y.assign(4, -777.0f);
    Vec y3(9, -777.0f);
    EXPECT_ERROR(conv(V(x, xs), V(w, ws), V(b, S({1})), ok, MV(y3, S({1, 1, 3, 3}))), StatusCode::ShapeMismatch, "Conv", "output shape");
    Vec b2 = {0, 0};
    EXPECT_ERROR(conv(V(x, xs), V(w, ws), V(b2, S({2})), ok, MV(y, ys)), StatusCode::ShapeMismatch, "Conv", "bias");
    Vec w2 = iota(8);
    EXPECT_ERROR(conv(V(x, xs), V(w2, S({1, 2, 2, 2})), V(b, S({1})), ok, MV(y, ys)), StatusCode::ShapeMismatch, "Conv", "input channels");
    EXPECT_ERROR(conv(V(x, xs), V(w, ws), V(b, S({1})), conv_attrs(3, 3), MV(y, ys)), StatusCode::ShapeMismatch, "Conv", "kernel");
    Vec w33 = iota(25);
    EXPECT_ERROR(conv(V(x, xs), V(w33, S({1, 1, 5, 5})), V(b, S({1})), conv_attrs(5, 5), MV(y, ys)), StatusCode::ShapeMismatch, "Conv", "larger than the padded input");
    EXPECT_ERROR(conv(V(x, xs), V(w, ws), V(b, S({1})), conv_attrs(2, 2, 0, 1), MV(y, ys)), StatusCode::InvalidParameter, "Conv", "strides");
    EXPECT_ERROR(conv(V(x, xs), V(w, ws), V(b, S({1})), conv_attrs(2, 2, 1, 1, 0, 0, 0, 0, 0, 1), MV(y, ys)), StatusCode::InvalidParameter, "Conv", "dilations");
    EXPECT_ERROR(conv(V(x, xs), V(w, ws), V(b, S({1})), conv_attrs(2, 2, 1, 1, -1, 0, 0, 0), MV(y, ys)), StatusCode::InvalidParameter, "Conv", "padding");
    ConvAttrs grouped = ok;
    grouped.group = 2;
    EXPECT_ERROR(conv(V(x, xs), V(w, ws), V(b, S({1})), grouped, MV(y, ys)), StatusCode::Unsupported, "Conv", "group");
    EXPECT_ERROR(conv(V(w, S({4})), V(w, ws), V(b, S({1})), ok, MV(y, ys)), StatusCode::InvalidShape, "Conv", "rank 4");
    Vec b_rank2 = {0};
    EXPECT_ERROR(conv(V(x, xs), V(w, ws), V(b_rank2, S({1, 1})), ok, MV(y, ys)), StatusCode::ShapeMismatch, "Conv", "bias");
    EXPECT_ERROR(conv(TensorView{nullptr, xs, 9}, V(w, ws), V(b, S({1})), ok, MV(y, ys)), StatusCode::NullPointer, "Conv", "input");
    EXPECT_ERROR(conv(V(x, xs), V(w, ws), V(b, S({1})), ok, MutableTensorView{nullptr, ys, 4}), StatusCode::NullPointer, "Conv", "output");
    EXPECT_ERROR(conv(TensorView{x.data(), shape_of({1, 1, 0, 3}), 0}, V(w, ws), V(b, S({1})), ok, MV(y, ys)), StatusCode::InvalidShape, "Conv", "zero");
    // output overlapping an input
    Vec shared = iota(16);
    EXPECT_ERROR(conv(V(shared, S({1, 1, 4, 4})), V(w, ws), V(b, S({1})), ok, MutableTensorView{shared.data() + 4, S({1, 1, 3, 3}), 9}),
                 StatusCode::Aliasing, "Conv", "overlaps");
    EXPECT_VEC(y, (Vec{-777, -777, -777, -777}));  // never written by any failed call
}

// --------------------------------------------------------------------------- Relu / Add
static void test_relu() {
    Vec x = {-3, -0.5f, 0, 0.5f, 3, -1e-30f, 7};
    Vec y(7, -1.0f);
    const Shape s = S({7});
    EXPECT_OK(relu(V(x, s), MV(y, s)));
    EXPECT_VEC(y, (Vec{0, 0, 0, 0.5f, 3, 0, 7}));
    CHECK(x[0] == -3.0f);  // input untouched

    Vec m = {-1, 2, -3, 4, -5, 6};  // rank 4 mixed signs
    Vec ym(6);
    EXPECT_OK(relu(V(m, S({1, 2, 1, 3})), MV(ym, S({1, 2, 1, 3}))));
    EXPECT_VEC(ym, (Vec{0, 2, 0, 4, 0, 6}));

    Vec special = {std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), -0.0f};
    Vec ys(4);
    EXPECT_OK(relu(V(special, S({4})), MV(ys, S({4}))));
    CHECK(std::isnan(ys[0]) && ys[1] == 0.0f && std::isinf(ys[2]) && ys[2] > 0 && ys[3] == 0.0f);

    Vec inplace = {-2, 2, -4, 4};
    EXPECT_OK(relu(V(inplace, S({4})), MV(inplace, S({4}))));
    EXPECT_VEC(inplace, (Vec{0, 2, 0, 4}));

    Vec y6(6, 5.0f);
    EXPECT_ERROR(relu(V(m, S({1, 2, 1, 3})), MV(y6, S({1, 3, 1, 2}))), StatusCode::ShapeMismatch, "Relu", "differs");
    Vec y5(5, 5.0f);
    EXPECT_ERROR(relu(V(m, S({6})), MV(y5, S({5}))), StatusCode::ShapeMismatch, "Relu", "differs");
    EXPECT_VEC(y6, (Vec{5, 5, 5, 5, 5, 5}));
    Vec buf = iota(8);  // partial overlap is rejected
    EXPECT_ERROR(relu(TensorView{buf.data(), S({6}), 6}, MutableTensorView{buf.data() + 2, S({6}), 6}), StatusCode::Aliasing, "Relu", "partially");
}

static void test_add() {
    Vec a = {1, -2, 3.5f, 0}, b = {-1, 2, 0.5f, 0}, y(4, 9.0f);
    const Shape s = S({1, 1, 2, 2});
    EXPECT_OK(add(V(a, s), V(b, s), MV(y, s)));
    EXPECT_VEC(y, (Vec{0, 0, 4, 0}));
    Vec c = {-1.5f, -2.5f, 10, 0.25f};
    EXPECT_OK(add(V(a, s), V(c, s), MV(y, s)));
    EXPECT_VEC(y, (Vec{-0.5f, -4.5f, 13.5f, 0.25f}));
    EXPECT_OK(add(V(a, s), V(b, s), MV(a, s)));  // in place
    EXPECT_VEC(a, (Vec{0, 0, 4, 0}));

    Vec p = iota(4), q = iota(2), r = iota(4), out(4, 9.0f);
    // broadcasting must be rejected, in either direction
    EXPECT_ERROR(add(V(p, S({1, 1, 2, 2})), V(q, S({1, 1, 1, 2})), MV(out, S({1, 1, 2, 2}))), StatusCode::ShapeMismatch, "Add", "broadcasting");
    EXPECT_ERROR(add(V(q, S({2})), V(p, S({2, 2})), MV(out, S({2, 2}))), StatusCode::ShapeMismatch, "Add", "broadcasting");
    EXPECT_ERROR(add(V(p, S({2, 2})), V(r, S({4})), MV(out, S({2, 2}))), StatusCode::ShapeMismatch, "Add", "differ");
    EXPECT_ERROR(add(V(p, S({2, 2})), V(r, S({2, 2})), MV(out, S({4}))), StatusCode::ShapeMismatch, "Add", "output shape");
    EXPECT_ERROR(add(TensorView{nullptr, S({2, 2}), 4}, V(r, S({2, 2})), MV(out, S({2, 2}))), StatusCode::NullPointer, "Add", "input A");
    EXPECT_VEC(out, (Vec{9, 9, 9, 9}));
    Vec buf = iota(8);
    EXPECT_ERROR(add(TensorView{buf.data(), S({4}), 4}, V(r, S({4})), MutableTensorView{buf.data() + 1, S({4}), 4}), StatusCode::Aliasing, "Add", "partially");
}

// --------------------------------------------------------------------------- MaxPool
static Vec run_pool(const Vec& x, const Shape& xs, const MaxPoolAttrs& a) {
    Shape ys;
    EXPECT_OK(maxpool_output_shape(xs, a, ys));
    u64 n = 0;
    element_count(ys, n);
    Vec y(static_cast<size_t>(n), -777.0f);
    EXPECT_OK(maxpool(V(x, xs), a, MV(y, ys)));
    return y;
}

static void test_maxpool() {
    const float ninf = -std::numeric_limits<float>::infinity();
    // 2x2 stride 2 over 4x4 = 1..16
    EXPECT_VEC(run_pool(iota(16), S({1, 1, 4, 4}), pool_attrs(2, 2, 2, 2)), (Vec{6, 8, 14, 16}));
    // overlapping 2x2 stride 1 over 3x3 = 1..9
    EXPECT_VEC(run_pool(iota(9), S({1, 1, 3, 3}), pool_attrs(2, 2)), (Vec{5, 6, 8, 9}));
    // 3x3 stride 2 over 5x5 = 1..25
    EXPECT_VEC(run_pool(iota(25), S({1, 1, 5, 5}), pool_attrs(3, 3, 2, 2)), (Vec{13, 15, 23, 25}));
    // all-negative input with padding 1 (3x3, stride 2): padding must not act as 0
    //   windows: {-9,-8,-6,-5} {-8,-7,-5,-4} {-6,-5,-3,-2} {-5,-4,-2,-1}
    EXPECT_VEC(run_pool(Vec{-9, -8, -7, -6, -5, -4, -3, -2, -1}, S({1, 1, 3, 3}), pool_attrs(3, 3, 2, 2, 1, 1, 1, 1)), (Vec{-5, -4, -2, -1}));
    // dilation 2 on 4x4 = 1..16: max(x[i][j], x[i][j+2], x[i+2][j], x[i+2][j+2])
    EXPECT_VEC(run_pool(iota(16), S({1, 1, 4, 4}), pool_attrs(2, 2, 1, 1, 0, 0, 0, 0, 2, 2)), (Vec{11, 12, 15, 16}));
    // kernel 1 with padding 1 on a single value: border windows are fully padded -> -inf
    EXPECT_VEC(run_pool(Vec{5}, S({1, 1, 1, 1}), pool_attrs(1, 1, 1, 1, 1, 1, 1, 1)), (Vec{ninf, ninf, ninf, ninf, 5, ninf, ninf, ninf, ninf}));
    // two channels, two batches: planes are independent
    //   (n0,c0) 1..4 -> 4; (n0,c1) 4,3,2,1 -> 4; (n1,c0) -1,-2,-3,-4 -> -1; (n1,c1) 0,0,0,9 -> 9
    EXPECT_VEC(run_pool(Vec{1, 2, 3, 4, 4, 3, 2, 1, -1, -2, -3, -4, 0, 0, 0, 9}, S({2, 2, 2, 2}), pool_attrs(2, 2, 2, 2)), (Vec{4, 4, -1, 9}));
    // the ResNet stem pool: 112 -> 56
    Shape y;
    EXPECT_OK(maxpool_output_shape(S({1, 64, 112, 112}), pool_attrs(3, 3, 2, 2, 1, 1, 1, 1), y));
    CHECK(y == S({1, 64, 56, 56}));

    // ---- invalid
    Vec x = iota(16), out(4, -777.0f);
    const Shape xs = S({1, 1, 4, 4});
    Vec out9(9, -777.0f);
    EXPECT_ERROR(maxpool(V(x, xs), pool_attrs(2, 2, 2, 2), MV(out9, S({1, 1, 3, 3}))), StatusCode::ShapeMismatch, "MaxPool", "output shape");
    EXPECT_ERROR(maxpool(V(x, xs), pool_attrs(2, 2, 2, 2), MV(out, S({1, 1, 1, 4}))), StatusCode::ShapeMismatch, "MaxPool", "expected [1,1,2,2]");
    EXPECT_ERROR(maxpool(V(x, xs), pool_attrs(5, 5), MV(out, S({1, 1, 2, 2}))), StatusCode::ShapeMismatch, "MaxPool", "larger than the padded input");
    EXPECT_ERROR(maxpool(V(x, xs), pool_attrs(2, 2, 0, 1), MV(out, S({1, 1, 2, 2}))), StatusCode::InvalidParameter, "MaxPool", "strides");
    EXPECT_ERROR(maxpool(V(x, xs), pool_attrs(0, 2), MV(out, S({1, 1, 2, 2}))), StatusCode::InvalidParameter, "MaxPool", "kernel");
    EXPECT_ERROR(maxpool(V(x, xs), pool_attrs(2, 2, 2, 2, 0, -1), MV(out, S({1, 1, 2, 2}))), StatusCode::InvalidParameter, "MaxPool", "padding");
    MaxPoolAttrs ceil = pool_attrs(2, 2, 2, 2);
    ceil.ceil_mode = 1;
    EXPECT_ERROR(maxpool(V(x, xs), ceil, MV(out, S({1, 1, 2, 2}))), StatusCode::Unsupported, "MaxPool", "ceil_mode");
    EXPECT_ERROR(maxpool(V(x, S({16})), pool_attrs(2, 2), MV(out, S({4}))), StatusCode::InvalidShape, "MaxPool", "rank 4");
    EXPECT_ERROR(maxpool(V(x, xs), pool_attrs(2, 2, 2, 2), MutableTensorView{x.data(), S({1, 1, 2, 2}), 4}), StatusCode::Aliasing, "MaxPool", "overlaps");
    EXPECT_VEC(out, (Vec{-777, -777, -777, -777}));
}

// --------------------------------------------------------------------------- Gemm
static void test_gemm() {
    // A [2,3] = 1 2 3 / 4 5 6;  B [2,3] = 1 0 -1 / 2 1 0 (rows are outputs);  C = 0.5 -1
    //   y00 = 1-3 + 0.5 = -1.5   y01 = 2+2 - 1 = 3   y10 = 4-6 + 0.5 = -1.5   y11 = 8+5 - 1 = 12
    {
        Vec a = {1, 2, 3, 4, 5, 6}, b = {1, 0, -1, 2, 1, 0}, c = {0.5f, -1}, y(4, 0.0f);
        EXPECT_OK(gemm(V(a, S({2, 3})), V(b, S({2, 3})), V(c, S({2})), gemm_attrs(), MV(y, S({2, 2}))));
        EXPECT_VEC(y, (Vec{-1.5f, 3, -1.5f, 12}));
    }
    // one row, three outputs, K = 2: A = 2 3; B = (1,1) (0,-1) (0.5,0.5); C = 0 0 1  ->  5, -3, 2.5 + 1
    {
        Vec a = {2, 3}, b = {1, 1, 0, -1, 0.5f, 0.5f}, c = {0, 0, 1}, y(3, 0.0f);
        EXPECT_OK(gemm(V(a, S({1, 2})), V(b, S({3, 2})), V(c, S({3})), gemm_attrs(), MV(y, S({1, 3}))));
        EXPECT_VEC(y, (Vec{5, -3, 3.5f}));
    }
    // B is stored [N,K], NOT [K,N]: with the transposed reading the result would differ
    {
        Vec a = {1, 0}, b = {1, 2, 3, 4}, c = {0, 0}, y(2, 0.0f);  // y = (1*1 + 0*2, 1*3 + 0*4) = (1, 3)
        EXPECT_OK(gemm(V(a, S({1, 2})), V(b, S({2, 2})), V(c, S({2})), gemm_attrs(), MV(y, S({1, 2}))));
        EXPECT_VEC(y, (Vec{1, 3}));
    }
    // ---- invalid
    Vec a = iota(6), b = iota(6), c = {0, 0}, y(4, -777.0f), b4 = iota(8);
    EXPECT_ERROR(gemm(V(a, S({2, 3})), V(b4, S({2, 4})), V(c, S({2})), gemm_attrs(), MV(y, S({2, 2}))), StatusCode::ShapeMismatch, "Gemm", "disagree on K");
    Vec c3 = {0, 0, 0};
    EXPECT_ERROR(gemm(V(a, S({2, 3})), V(b, S({2, 3})), V(c3, S({3})), gemm_attrs(), MV(y, S({2, 2}))), StatusCode::ShapeMismatch, "Gemm", "bias");
    EXPECT_ERROR(gemm(V(a, S({2, 3})), V(b, S({2, 3})), V(c, S({2})), gemm_attrs(), MV(y, S({4}))), StatusCode::ShapeMismatch, "Gemm", "output shape");
    Vec y6(6, -777.0f);
    EXPECT_ERROR(gemm(V(a, S({2, 3})), V(b, S({2, 3})), V(c, S({2})), gemm_attrs(), MV(y6, S({3, 2}))), StatusCode::ShapeMismatch, "Gemm", "expected [2,2]");
    EXPECT_ERROR(gemm(V(a, S({1, 2, 3})), V(b, S({2, 3})), V(c, S({2})), gemm_attrs(), MV(y, S({2, 2}))), StatusCode::InvalidShape, "Gemm", "rank 2");
    GemmAttrs t = gemm_attrs();
    t.trans_b = 0;
    EXPECT_ERROR(gemm(V(a, S({2, 3})), V(b, S({2, 3})), V(c, S({2})), t, MV(y, S({2, 2}))), StatusCode::Unsupported, "Gemm", "transB");
    t = gemm_attrs();
    t.trans_a = 1;
    EXPECT_ERROR(gemm(V(a, S({2, 3})), V(b, S({2, 3})), V(c, S({2})), t, MV(y, S({2, 2}))), StatusCode::Unsupported, "Gemm", "transA");
    t = gemm_attrs();
    t.alpha = 2.0f;
    EXPECT_ERROR(gemm(V(a, S({2, 3})), V(b, S({2, 3})), V(c, S({2})), t, MV(y, S({2, 2}))), StatusCode::Unsupported, "Gemm", "alpha");
    t = gemm_attrs();
    t.beta = 0.0f;
    EXPECT_ERROR(gemm(V(a, S({2, 3})), V(b, S({2, 3})), V(c, S({2})), t, MV(y, S({2, 2}))), StatusCode::Unsupported, "Gemm", "beta");
    EXPECT_ERROR(gemm(V(a, S({2, 3})), V(b, S({2, 3})), TensorView{nullptr, S({2}), 2}, gemm_attrs(), MV(y, S({2, 2}))), StatusCode::NullPointer, "Gemm", "bias C");
    EXPECT_ERROR(gemm(V(a, S({2, 3})), V(b, S({2, 3})), V(c, S({2})), gemm_attrs(), MutableTensorView{a.data(), S({2, 2}), 4}), StatusCode::Aliasing, "Gemm", "overlaps");
    EXPECT_VEC(y, (Vec{-777, -777, -777, -777}));
}

// --------------------------------------------------------------------------- ReduceMean
static void test_reduce_mean() {
    // [1,1,2,2] = 1 2 3 4 -> 10/4 = 2.5
    {
        Vec x = {1, 2, 3, 4}, y(1, 0.0f);
        EXPECT_OK(reduce_mean(V(x, S({1, 1, 2, 2})), mean_attrs(), MV(y, S({1, 1, 1, 1}))));
        EXPECT_VEC(y, (Vec{2.5f}));
    }
    // [2,2,2,3]: (n0,c0) 1..6 -> 21/6 = 3.5; (n0,c1) 0,0,0,6,6,6 -> 3; (n1,c0) six -1 -> -1; (n1,c1) 2,4,..,12 -> 42/6 = 7
    {
        Vec x = {1, 2, 3, 4, 5, 6, 0, 0, 0, 6, 6, 6, -1, -1, -1, -1, -1, -1, 2, 4, 6, 8, 10, 12}, y(4, 0.0f);
        EXPECT_OK(reduce_mean(V(x, S({2, 2, 2, 3})), mean_attrs(), MV(y, S({2, 2, 1, 1}))));
        EXPECT_VEC(y, (Vec{3.5f, 3, -1, 7}));
    }
    // 7x7 plane of constant 0.5 -> 0.5 (49 values; sum 24.5 is exact)
    {
        Vec x(49, 0.5f), y(1, 0.0f);
        EXPECT_OK(reduce_mean(V(x, S({1, 1, 7, 7})), mean_attrs(), MV(y, S({1, 1, 1, 1}))));
        EXPECT_VEC(y, (Vec{0.5f}));
    }
    // ---- invalid
    Vec x = iota(8), y(2, -777.0f);
    Vec y4(4, -777.0f), y8(8, -777.0f);
    EXPECT_ERROR(reduce_mean(V(x, S({2, 2, 2})), mean_attrs(), MV(y4, S({2, 2}))), StatusCode::InvalidShape, "ReduceMean", "rank 4");
    EXPECT_ERROR(reduce_mean(V(x, S({1, 2, 2, 2})), mean_attrs(), MV(y, S({1, 2}))), StatusCode::ShapeMismatch, "ReduceMean", "expected [1,2,1,1]");
    EXPECT_ERROR(reduce_mean(V(x, S({1, 2, 2, 2})), mean_attrs(), MV(y8, S({1, 2, 2, 2}))), StatusCode::ShapeMismatch, "ReduceMean", "output shape");
    EXPECT_ERROR(reduce_mean(V(x, S({1, 2, 2, 2})), mean_attrs(), MV(y4, S({1, 4, 1, 1}))), StatusCode::ShapeMismatch, "ReduceMean", "output shape");
    ReduceMeanAttrs a = mean_attrs();
    a.keepdims = 0;
    EXPECT_ERROR(reduce_mean(V(x, S({1, 2, 2, 2})), a, MV(y, S({1, 2, 1, 1}))), StatusCode::Unsupported, "ReduceMean", "keepdims");
    a = mean_attrs();
    a.axes = {1, 2, 0, 0};
    EXPECT_ERROR(reduce_mean(V(x, S({1, 2, 2, 2})), a, MV(y, S({1, 2, 1, 1}))), StatusCode::Unsupported, "ReduceMean", "axes");
    a = mean_attrs();
    a.num_axes = 1;
    EXPECT_ERROR(reduce_mean(V(x, S({1, 2, 2, 2})), a, MV(y, S({1, 2, 1, 1}))), StatusCode::Unsupported, "ReduceMean", "axes");
    EXPECT_ERROR(reduce_mean(V(x, S({1, 2, 2, 2})), mean_attrs(), MutableTensorView{x.data(), S({1, 2, 1, 1}), 2}), StatusCode::Aliasing, "ReduceMean", "overlaps");
    EXPECT_VEC(y, (Vec{-777, -777}));
}

// --------------------------------------------------------------------------- Reshape
static void test_reshape() {
    Vec x = iota(12);
    TensorView out;
    // rank 4 -> rank 2 and back, always a view of the same memory
    EXPECT_OK(reshape(V(x, S({1, 3, 2, 2})), S({1, 12}), out));
    CHECK(out.data == x.data() && out.shape == S({1, 12}) && out.count == 12);
    TensorView back;
    EXPECT_OK(reshape(out, S({1, 2, 3, 2}), back));
    CHECK(back.data == x.data() && back.shape == S({1, 2, 3, 2}) && back.count == 12);
    EXPECT_OK(reshape(V(x, S({3, 4})), S({12}), out));  // rank 1 target
    CHECK(out.data == x.data() && out.shape.rank == 1);
    // the view sees writes made through the original buffer (no copy)
    x[5] = 99.0f;
    CHECK(out.data[5] == 99.0f);
    // attribute form: the serialized ResNet target [1,512]
    Vec feat = iota(512);
    ReshapeAttrs ra;
    ra.rank = 2;
    ra.dims = {1, 512, 0, 0};
    EXPECT_OK(reshape(V(feat, S({1, 512, 1, 1})), ra, out));
    CHECK(out.data == feat.data() && out.shape == S({1, 512}));

    // ---- invalid
    out = TensorView{};
    EXPECT_ERROR(reshape(V(x, S({3, 4})), S({13}), out), StatusCode::ShapeMismatch, "Reshape", "12");
    EXPECT_ERROR(reshape(V(x, S({3, 4})), S({2, 5}), out), StatusCode::ShapeMismatch, "Reshape", "10 elements");
    EXPECT_ERROR(reshape(V(x, S({3, 4})), shape_of({0, 12}), out), StatusCode::InvalidShape, "Reshape", "zero");
    EXPECT_ERROR(reshape(V(x, S({3, 4})), shape_of({1, 2, 3, 4, 5}), out), StatusCode::InvalidShape, "Reshape", "rank");
    EXPECT_ERROR(reshape(TensorView{nullptr, S({3, 4}), 12}, S({12}), out), StatusCode::NullPointer, "Reshape", "null");
    ReshapeAttrs bad = ra;
    bad.dims = {1, -1, 0, 0};
    EXPECT_ERROR(reshape(V(feat, S({1, 512, 1, 1})), bad, out), StatusCode::InvalidParameter, "Reshape", "dimension 1");
    bad = ra;
    bad.dims = {0, 512, 0, 0};
    EXPECT_ERROR(reshape(V(feat, S({1, 512, 1, 1})), bad, out), StatusCode::InvalidParameter, "Reshape", "dimension 0");
    bad = ra;
    bad.rank = 5;
    EXPECT_ERROR(reshape(V(feat, S({1, 512, 1, 1})), bad, out), StatusCode::InvalidParameter, "Reshape", "rank 5");
    bad = ra;
    bad.dims = {2, 512, 0, 0};
    EXPECT_ERROR(reshape(V(feat, S({1, 512, 1, 1})), bad, out), StatusCode::ShapeMismatch, "Reshape", "1024");
    CHECK(out.data == nullptr);  // failed calls do not produce a view
}

// --------------------------------------------------------------------------- numeric reference data
struct Npy {
    Vec data;
    std::vector<u32> dims;
};

// Minimal reader for the .npy files the Python scripts write: version 1/2, '<f4', C order.
static bool read_npy(const std::string& path, Npy& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
    unsigned header_len = 0;
    unsigned char lb[4] = {};
    if (magic[6] == 1) { in.read(reinterpret_cast<char*>(lb), 2); header_len = lb[0] | (lb[1] << 8); }
    else { in.read(reinterpret_cast<char*>(lb), 4); header_len = lb[0] | (lb[1] << 8) | (lb[2] << 16) | (static_cast<unsigned>(lb[3]) << 24); }
    std::string header(header_len, '\0');
    in.read(&header[0], header_len);
    if (!in || header.find("'<f4'") == std::string::npos || header.find("False") == std::string::npos) return false;
    const size_t lp = header.find('(', header.find("shape")), rp = header.find(')', lp);
    if (lp == std::string::npos || rp == std::string::npos) return false;
    out.dims.clear();
    size_t count = 1;
    for (size_t i = lp + 1; i < rp;) {
        if (header[i] >= '0' && header[i] <= '9') {
            size_t j = i;
            u32 d = 0;
            while (j < rp && header[j] >= '0' && header[j] <= '9') d = d * 10 + static_cast<u32>(header[j++] - '0');
            out.dims.push_back(d);
            count *= d;
            i = j;
        } else {
            ++i;
        }
    }
    out.data.assign(count, 0.0f);
    in.read(reinterpret_cast<char*>(out.data.data()), static_cast<std::streamsize>(count * sizeof(float)));
    return static_cast<size_t>(in.gcount()) == count * sizeof(float);
}

static double max_abs_diff(const Vec& a, const Vec& b) {
    if (a.size() != b.size()) return 1e30;
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return m;
}

static std::string g_model_path, g_ref_dir;

// --------------------------------------------------------------------------- model integration
namespace cm = convrt::model;

// Test-only node dispatcher (NOT a graph executor): applies one node's operator to caller-owned buffers.
struct Slots {
    std::vector<Vec> storage;          // per tensor id (activations)
    std::vector<TensorView> views;     // per tensor id: where its data currently lives (reshape aliases)
    explicit Slots(size_t n) : storage(n), views(n) {}
};

static Status run_node(const cm::Model& m, const cm::NodeInfo& nd, Slots& s) {
    auto in = [&](unsigned i, TensorView& v) -> Status {
        const cm::u32 id = nd.inputs[i];
        if (m.tensors()[id].kind == cm::TensorKind::Constant) return weight_view(m, id, v);
        v = s.views[id];
        return v.data != nullptr ? Status{} : make_error(StatusCode::NullPointer, "test", "tensor %u was not produced", id);
    };
    const cm::TensorInfo& ot = m.tensors()[nd.output];
    const Shape os = shape_of_tensor(ot);
    TensorView x, w, b;
    Status st = in(0, x);
    if (!st.ok()) return st;
    if (nd.op == cm::OpType::Reshape) {
        TensorView out;
        st = reshape(x, std::get<ReshapeAttrs>(nd.attrs), out);
        if (!st.ok()) return st;
        if (out.shape != os) return make_error(StatusCode::ShapeMismatch, "test", "reshape result differs from the model's tensor shape");
        s.views[nd.output] = out;
        return {};
    }
    u64 n = 0;
    element_count(os, n);
    Vec& dst = s.storage[nd.output];
    dst.assign(static_cast<size_t>(n), 0.0f);
    const MutableTensorView y{dst.data(), os, n};
    switch (nd.op) {
        case cm::OpType::Conv:
            if (!(st = in(1, w)).ok() || !(st = in(2, b)).ok()) return st;
            st = conv(x, w, b, std::get<ConvAttrs>(nd.attrs), y);
            break;
        case cm::OpType::Relu: st = relu(x, y); break;
        case cm::OpType::Add:
            if (!(st = in(1, w)).ok()) return st;
            st = add(x, w, y);
            break;
        case cm::OpType::MaxPool: st = maxpool(x, std::get<MaxPoolAttrs>(nd.attrs), y); break;
        case cm::OpType::Gemm:
            if (!(st = in(1, w)).ok() || !(st = in(2, b)).ok()) return st;
            st = gemm(x, w, b, std::get<GemmAttrs>(nd.attrs), y);
            break;
        case cm::OpType::ReduceMean: st = reduce_mean(x, std::get<ReduceMeanAttrs>(nd.attrs), y); break;
        default: return make_error(StatusCode::Unsupported, "test", "unexpected op");
    }
    if (st.ok()) s.views[nd.output] = TensorView{dst.data(), os, n};
    return st;
}

static void feed(Slots& s, const cm::Model& m, cm::u32 id, const Vec& data) {
    s.storage[id] = data;
    TensorView v;
    EXPECT_OK(make_view(s.storage[id].data(), shape_of_tensor(m.tensors()[id]), v));
    s.views[id] = v;
}

static void test_model_integration() {
    cm::LoadResult r = cm::load_model(g_model_path);
    CHECK(r.ok());
    if (!r.ok()) {
        std::printf("  cannot load %s: %s\n", g_model_path.c_str(), r.error.describe().c_str());
        return;
    }
    const cm::Model& m = *r.model;

    // 1. every constant is viewable, aligned, and its shape is carried over exactly
    int constants = 0;
    for (const cm::TensorInfo& t : m.tensors()) {
        if (t.kind != cm::TensorKind::Constant) continue;
        TensorView v;
        EXPECT_OK(weight_view(m, t.id, v));
        CHECK(v.shape == shape_of_tensor(t) && v.count == t.num_elements && reinterpret_cast<std::uintptr_t>(v.data) % 64 == 0);
        ++constants;
    }
    CHECK(constants == 42);
    TensorView notconst;
    EXPECT_ERROR(weight_view(m, 43, notconst), StatusCode::InvalidParameter, "Model", "not a constant");
    EXPECT_ERROR(weight_view(m, 1000, notconst), StatusCode::InvalidParameter, "Model", "not a constant");

    // 2. every node's attributes and declared shapes map onto the runtime interfaces
    int conv_n = 0, pool_n = 0, gemm_n = 0, mean_n = 0, reshape_n = 0, relu_n = 0, add_n = 0;
    Vec scratch(512, 1.0f);
    for (const cm::NodeInfo& nd : m.nodes()) {
        const Shape out = shape_of_tensor(m.tensors()[nd.output]);
        const Shape in0 = shape_of_tensor(m.tensors()[nd.inputs[0]]);
        Shape got;
        switch (nd.op) {
            case cm::OpType::Conv: {
                const Shape ws = shape_of_tensor(m.tensors()[nd.inputs[1]]);
                EXPECT_OK(conv_output_shape(in0, ws, std::get<ConvAttrs>(nd.attrs), got));
                CHECK(got == out);
                CHECK(shape_of_tensor(m.tensors()[nd.inputs[2]]) == S({ws[0]}));  // bias [Cout]
                ++conv_n;
                break;
            }
            case cm::OpType::MaxPool:
                EXPECT_OK(maxpool_output_shape(in0, std::get<MaxPoolAttrs>(nd.attrs), got));
                CHECK(got == out);
                ++pool_n;
                break;
            case cm::OpType::Gemm: {
                const Shape bs = shape_of_tensor(m.tensors()[nd.inputs[1]]);  // stored [N,K]
                CHECK(in0 == S({1, 512}) && bs == S({1000, 512}) && out == S({1, 1000}));
                CHECK(shape_of_tensor(m.tensors()[nd.inputs[2]]) == S({1000}));
                ++gemm_n;
                break;
            }
            case cm::OpType::ReduceMean: {
                const auto& a = std::get<ReduceMeanAttrs>(nd.attrs);
                CHECK(a.keepdims == 1 && a.num_axes == 2 && a.axes[0] == 2 && a.axes[1] == 3);  // normalised [2,3]
                CHECK(in0 == S({1, 512, 7, 7}) && out == S({1, 512, 1, 1}));
                ++mean_n;
                break;
            }
            case cm::OpType::Reshape: {
                TensorView v;
                EXPECT_OK(reshape(TensorView{scratch.data(), in0, 512}, std::get<ReshapeAttrs>(nd.attrs), v));
                CHECK(v.shape == out && v.data == scratch.data());
                ++reshape_n;
                break;
            }
            case cm::OpType::Relu: CHECK(in0 == out); ++relu_n; break;
            case cm::OpType::Add:
                CHECK(in0 == out && shape_of_tensor(m.tensors()[nd.inputs[1]]) == out);
                ++add_n;
                break;
        }
    }
    CHECK(conv_n == 20 && relu_n == 17 && add_n == 8 && pool_n == 1 && gemm_n == 1 && mean_n == 1 && reshape_n == 1);

    // 3. numerics against the tracked PyTorch tensors (seed-0 N(0,1) input)
    Npy input, stem_relu, stem_pool, layer1, layer4, avgpool, logits;
    const bool have = read_npy(g_ref_dir + "/input_0.npy", input) && read_npy(g_ref_dir + "/ref_0/stem_relu.npy", stem_relu) &&
                      read_npy(g_ref_dir + "/ref_0/stem_maxpool.npy", stem_pool) && read_npy(g_ref_dir + "/ref_0/layer1.npy", layer1) &&
                      read_npy(g_ref_dir + "/ref_0/layer4.npy", layer4) && read_npy(g_ref_dir + "/ref_0/avgpool.npy", avgpool) &&
                      read_npy(g_ref_dir + "/ref_0/logits.npy", logits);
    CHECK(have);
    if (!have) { std::printf("  cannot read reference tensors under %s\n", g_ref_dir.c_str()); return; }
    CHECK(input.dims == std::vector<u32>({1, 3, 224, 224}) && layer4.dims == std::vector<u32>({1, 512, 7, 7}));

    // stem + layer1: nodes 0..12 (Conv, Relu, MaxPool, then two basic blocks with Add)
    Slots s(m.tensors().size());
    feed(s, m, 0, input.data);
    for (size_t k = 0; k <= 12; ++k) EXPECT_OK(run_node(m, m.nodes()[k], s));
    const double d_relu = max_abs_diff(s.storage[44], stem_relu.data);
    const double d_pool = max_abs_diff(s.storage[45], stem_pool.data);
    const double d_l1 = max_abs_diff(s.storage[55], layer1.data);
    std::printf("  max |diff| vs PyTorch: stem_relu %.3g  stem_maxpool %.3g  layer1 %.3g\n", d_relu, d_pool, d_l1);
    CHECK(d_relu < 1e-4 && d_pool < 1e-4 && d_l1 < 1e-4);

    // tail: ReduceMean -> Reshape -> Gemm from the PyTorch layer4 tensor (nodes 46..48)
    Slots t(m.tensors().size());
    feed(t, m, 88, layer4.data);
    for (size_t k = 46; k <= 48; ++k) EXPECT_OK(run_node(m, m.nodes()[k], t));
    const double d_avg = max_abs_diff(t.storage[89], avgpool.data);
    const double d_log = max_abs_diff(t.storage[91], logits.data);
    std::printf("  max |diff| vs PyTorch: avgpool %.3g  logits %.3g\n", d_avg, d_log);
    CHECK(d_avg < 1e-4 && d_log < 1e-3);
    CHECK(t.views[90].data == t.views[89].data);  // Reshape was a view, not a copy
}

// --------------------------------------------------------------------------- review additions
// Diagnostics: a message carries the operator name exactly once ("Conv: input: ...", not "Conv: input: Conv: ...").
static void test_diagnostics() {
    Vec x = iota(4), y(4);
    const Shape s = S({2, 2});
    const Status bad_rank = relu(TensorView{x.data(), Shape{}, 4}, MV(y, s));
    CHECK(!bad_rank.ok() && std::strstr(bad_rank.what(), "Relu: input: ") == bad_rank.what());
    CHECK(std::strstr(bad_rank.what() + 6, "Relu") == nullptr);
    const Status bad_dim = relu(TensorView{x.data(), shape_of({2, 0}), 0}, MV(y, s));
    CHECK(!bad_dim.ok() && std::strstr(bad_dim.what() + 6, "Relu") == nullptr);
    // message buffer is always NUL terminated and truncation is safe
    const Status big = make_error(StatusCode::InvalidShape, "Op", "%s", std::string(1000, 'x').c_str());
    CHECK(std::strlen(big.what()) == sizeof big.message - 1);
}

// Aliasing beyond the basic cases: shared inputs are fine, any overlap that a write could corrupt is not.
static void test_aliasing_rules() {
    const Shape s = S({4});
    Vec a = {1, 2, 3, 4};
    Vec y(4, 0.0f);
    EXPECT_OK(add(V(a, s), V(a, s), MV(y, s)));  // both inputs are the same memory
    EXPECT_VEC(y, (Vec{2, 4, 6, 8}));
    Vec b = {10, 20, 30, 40};
    EXPECT_OK(add(V(a, s), V(b, s), MV(b, s)));  // in place on the SECOND input
    EXPECT_VEC(b, (Vec{11, 22, 33, 44}));
    Vec buf = iota(8);
    const TensorView lo{buf.data(), s, 4}, hi{buf.data() + 2, s, 4};  // inputs overlap each other
    Vec out(4, 0.0f);
    EXPECT_OK(add(lo, hi, MV(out, s)));                                // read-only overlap is fine
    EXPECT_VEC(out, (Vec{4, 6, 8, 10}));                                // {1..4} + {3..6}
    // in place on one of two partially overlapping inputs would corrupt later reads: rejected
    EXPECT_ERROR(add(lo, hi, MutableTensorView{buf.data(), s, 4}), StatusCode::Aliasing, "Add", "partially");
    EXPECT_ERROR(add(lo, hi, MutableTensorView{buf.data() + 2, s, 4}), StatusCode::Aliasing, "Add", "partially");
    CHECK(buf[0] == 1.0f && buf[7] == 8.0f);  // nothing was written by the failed calls
    // Gemm with A and B being the same buffer: y = A * A^T = [[14,32],[32,77]]
    Vec m = iota(6), g(4, 0.0f), c = {0, 0};
    EXPECT_OK(gemm(V(m, S({2, 3})), V(m, S({2, 3})), V(c, S({2})), gemm_attrs(), MV(g, S({2, 2}))));
    EXPECT_VEC(g, (Vec{14, 32, 32, 77}));
    // Relu: exact in place keeps -0 as documented; the sign bit of the result is checked, not just ==
    Vec z = {-0.0f, 0.0f, -1.0f};
    EXPECT_OK(relu(V(z, S({3})), MV(z, S({3}))));
    CHECK(std::signbit(z[0]) && !std::signbit(z[1]) && !std::signbit(z[2]) && z[2] == 0.0f);
}

// ranges_overlap: all geometric cases in both argument orders, plus ranges placed at the very top of the address
// space (the pointers are only compared, never dereferenced) where "start + length" would wrap.
static void test_ranges_overlap() {
    float buf[32];
    const float* p = buf;
    auto both = [](const float* a, u64 na, const float* b, u64 nb) {  // symmetric by definition
        const bool x = ranges_overlap(a, na, b, nb), y = ranges_overlap(b, nb, a, na);
        return x == y ? (x ? 1 : 0) : -1;
    };
    CHECK(both(p, 8, p, 8) == 1);                  // identical
    CHECK(both(p, 8, p + 4, 8) == 1);              // partial, either order
    CHECK(both(p, 8, p + 7, 8) == 1);              // single shared element
    CHECK(both(p, 8, p + 8, 8) == 0);              // adjacent
    CHECK(both(p, 8, p + 9, 8) == 0);              // gap
    CHECK(both(p, 16, p + 4, 4) == 1);             // one inside the other
    CHECK(both(p, 16, p, 4) == 1);                 // shared start
    CHECK(both(p, 16, p + 12, 4) == 1);            // shared end
    CHECK(both(p + 20, 4, p, 8) == 0);             // disjoint, higher range given first
    CHECK(both(p, 8, p + 20, 4) == 0);             // disjoint, lower range given first
    CHECK(both(p, 0, p, 8) == 0 && both(p + 3, 8, p + 3, 0) == 0 && both(p, 0, p, 0) == 0);  // empty overlaps nothing
    // byte offsets that are not whole elements: [0,32) and [30,62) bytes share bytes 30..31
    const float* mis = reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(p) + 30);
    CHECK(both(p, 8, mis, 8) == 1);
    const float* mis2 = reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(p) + 32);
    CHECK(both(p, 8, mis2, 8) == 0);
    // top of the address space: 64 bytes below the wrap point
    const std::uintptr_t top = ~std::uintptr_t{0} - 63;  // 4-byte aligned
    const float* t = reinterpret_cast<const float*>(top);
    const float* t8 = reinterpret_cast<const float*>(top + 8);
    CHECK(both(t, 100, t8, 4) == 1);               // old start+length arithmetic wrapped here and said "no overlap"
    CHECK(both(t, 16, t8, 4) == 1);                // range ending exactly at the wrap point
    CHECK(both(t, 2, t8, 4) == 0);                 // disjoint at the top
    CHECK(both(p, 8, t, 100) == 0);                // far apart
    CHECK(both(t, ~u64{0}, t8, 4) == 1);           // absurd length must not overflow the byte count
}

// Deterministic generator for the differential tests.
struct Lcg {
    std::uint32_t s = 12345u;
    std::uint32_t next(std::uint32_t n) { s = s * 1664525u + 1013904223u; return (s >> 8) % n; }
    float small() { return static_cast<float>(static_cast<int>(next(7)) - 3); }  // integers in [-3,3]: sums stay exact
};

// Output buffer with canary margins on both sides: detects out-of-bounds writes and elements never written.
struct Canvas {
    static constexpr size_t kMargin = 8;
    Vec buf;
    size_t n;
    explicit Canvas(size_t count) : buf(count + 2 * kMargin, std::numeric_limits<float>::quiet_NaN()), n(count) {}
    float* data() { return buf.data() + kMargin; }
    bool margins_intact() const {
        for (size_t i = 0; i < kMargin; ++i) if (!std::isnan(buf[i]) || !std::isnan(buf[kMargin + n + i])) return false;
        return true;
    }
    bool all_written() const {
        for (size_t i = 0; i < n; ++i) if (std::isnan(buf[kMargin + i])) return false;
        return true;
    }
};

// Independent oracle: materialise the padded input explicitly (zeros for Conv, -inf for MaxPool) and run a plain
// valid-window loop with no bounds tests. Structurally different from the operators' skip-if-outside loops.
static void test_differential_window_ops() {
    Lcg r;
    int conv_cases = 0, pool_cases = 0, rejected = 0;
    for (int iter = 0; iter < 600; ++iter) {
        const u32 N = 1 + r.next(2), Cin = 1 + r.next(3), Cout = 1 + r.next(3);
        const u32 H = 1 + r.next(7), W = 1 + r.next(7);
        const int kh = 1 + static_cast<int>(r.next(3)), kw = 1 + static_cast<int>(r.next(3));
        const int sh = 1 + static_cast<int>(r.next(3)), sw = 1 + static_cast<int>(r.next(3));
        const int dh = 1 + static_cast<int>(r.next(2)), dw = 1 + static_cast<int>(r.next(2));
        const int pt = static_cast<int>(r.next(3)), pl = static_cast<int>(r.next(3));
        const int pb = static_cast<int>(r.next(3)), pr = static_cast<int>(r.next(3));
        const bool is_conv = (iter % 2) == 0;
        const long long numh = static_cast<long long>(H) + pt + pb - static_cast<long long>(dh) * (kh - 1) - 1;
        const long long numw = static_cast<long long>(W) + pl + pr - static_cast<long long>(dw) * (kw - 1) - 1;
        const Shape xs = S({N, Cin, H, W});
        Vec x(static_cast<size_t>(N) * Cin * H * W);
        for (float& v : x) v = r.small();

        if (is_conv) {
            const ConvAttrs a = conv_attrs(kh, kw, sh, sw, pt, pl, pb, pr, dh, dw);
            Vec w(static_cast<size_t>(Cout) * Cin * kh * kw), b(Cout);
            for (float& v : w) v = r.small();
            for (float& v : b) v = r.small();
            const Shape ws = S({Cout, Cin, static_cast<u32>(kh), static_cast<u32>(kw)});
            Shape ys;
            const Status shape_st = conv_output_shape(xs, ws, a, ys);
            if (numh < 0 || numw < 0) {  // oracle says the dilated kernel does not fit: the operator must refuse
                CHECK(!shape_st.ok());
                ++rejected;
                continue;
            }
            CHECK(shape_st.ok());
            if (!shape_st.ok()) continue;
            const u32 Ho = static_cast<u32>(numh / sh + 1), Wo = static_cast<u32>(numw / sw + 1);
            CHECK(ys == S({N, Cout, Ho, Wo}));
            // explicit zero-padded copy
            const u32 Hp = H + static_cast<u32>(pt + pb), Wp = W + static_cast<u32>(pl + pr);
            Vec xp(static_cast<size_t>(N) * Cin * Hp * Wp, 0.0f);
            for (u32 n = 0; n < N; ++n) for (u32 c = 0; c < Cin; ++c) for (u32 i = 0; i < H; ++i) for (u32 j = 0; j < W; ++j)
                xp[((static_cast<size_t>(n) * Cin + c) * Hp + i + static_cast<u32>(pt)) * Wp + j + static_cast<u32>(pl)] = x[((static_cast<size_t>(n) * Cin + c) * H + i) * W + j];
            Vec want(static_cast<size_t>(N) * Cout * Ho * Wo);
            for (u32 n = 0; n < N; ++n) for (u32 co = 0; co < Cout; ++co) for (u32 i = 0; i < Ho; ++i) for (u32 j = 0; j < Wo; ++j) {
                float acc = b[co];
                for (u32 c = 0; c < Cin; ++c) for (int p = 0; p < kh; ++p) for (int q = 0; q < kw; ++q)
                    acc += xp[((static_cast<size_t>(n) * Cin + c) * Hp + static_cast<size_t>(i * sh + p * dh)) * Wp + static_cast<size_t>(j * sw + q * dw)] *
                           w[((static_cast<size_t>(co) * Cin + c) * kh + p) * kw + q];
                want[((static_cast<size_t>(n) * Cout + co) * Ho + i) * Wo + j] = acc;
            }
            Canvas out(want.size());
            const Status st = conv(V(x, xs), V(w, ws), V(b, S({Cout})), a, MutableTensorView{out.data(), ys, want.size()});
            CHECK(st.ok());
            CHECK(out.margins_intact() && out.all_written());
            Vec got(out.data(), out.data() + want.size());
            CHECK(got == want);
            ++conv_cases;
        } else {
            const MaxPoolAttrs a = pool_attrs(kh, kw, sh, sw, pt, pl, pb, pr, dh, dw);
            Shape ys;
            const Status shape_st = maxpool_output_shape(xs, a, ys);
            if (numh < 0 || numw < 0) {
                CHECK(!shape_st.ok());
                ++rejected;
                continue;
            }
            CHECK(shape_st.ok());
            if (!shape_st.ok()) continue;
            const u32 Ho = static_cast<u32>(numh / sh + 1), Wo = static_cast<u32>(numw / sw + 1);
            CHECK(ys == S({N, Cin, Ho, Wo}));
            const u32 Hp = H + static_cast<u32>(pt + pb), Wp = W + static_cast<u32>(pl + pr);
            Vec xp(static_cast<size_t>(N) * Cin * Hp * Wp, -std::numeric_limits<float>::infinity());
            for (u32 n = 0; n < N; ++n) for (u32 c = 0; c < Cin; ++c) for (u32 i = 0; i < H; ++i) for (u32 j = 0; j < W; ++j)
                xp[((static_cast<size_t>(n) * Cin + c) * Hp + i + static_cast<u32>(pt)) * Wp + j + static_cast<u32>(pl)] = x[((static_cast<size_t>(n) * Cin + c) * H + i) * W + j];
            Vec want(static_cast<size_t>(N) * Cin * Ho * Wo);
            for (u32 n = 0; n < N; ++n) for (u32 c = 0; c < Cin; ++c) for (u32 i = 0; i < Ho; ++i) for (u32 j = 0; j < Wo; ++j) {
                float best = -std::numeric_limits<float>::infinity();
                for (int p = 0; p < kh; ++p) for (int q = 0; q < kw; ++q)
                    best = std::max(best, xp[((static_cast<size_t>(n) * Cin + c) * Hp + static_cast<size_t>(i * sh + p * dh)) * Wp + static_cast<size_t>(j * sw + q * dw)]);
                want[((static_cast<size_t>(n) * Cin + c) * Ho + i) * Wo + j] = best;
            }
            Canvas out(want.size());
            const Status st = maxpool(V(x, xs), a, MutableTensorView{out.data(), ys, want.size()});
            CHECK(st.ok());
            CHECK(out.margins_intact() && out.all_written());
            Vec got(out.data(), out.data() + want.size());
            CHECK(got == want);
            ++pool_cases;
        }
    }
    std::printf("  differential: %d conv, %d maxpool cases compared, %d too-large kernels correctly refused\n", conv_cases, pool_cases, rejected);
    CHECK(conv_cases > 100 && pool_cases > 100 && rejected > 10);
}

// Canaries for the remaining operators: exact element coverage and no writes outside the output.
static void test_output_bounds_other_ops() {
    Lcg r;
    for (int iter = 0; iter < 50; ++iter) {
        const u32 M = 1 + r.next(4), K = 1 + r.next(6), N = 1 + r.next(5);
        Vec a(static_cast<size_t>(M) * K), b(static_cast<size_t>(N) * K), c(N);
        for (float& v : a) v = r.small();
        for (float& v : b) v = r.small();
        for (float& v : c) v = r.small();
        Vec want(static_cast<size_t>(M) * N);
        for (u32 m = 0; m < M; ++m) for (u32 n = 0; n < N; ++n) {  // y = A * B^T + C, B stored [N,K]
            float acc = 0;
            for (u32 k = 0; k < K; ++k) acc += a[m * K + k] * b[n * K + k];
            want[m * N + n] = acc + c[n];
        }
        Canvas out(want.size());
        EXPECT_OK(gemm(V(a, S({M, K})), V(b, S({N, K})), V(c, S({N})), gemm_attrs(), MutableTensorView{out.data(), S({M, N}), want.size()}));
        CHECK(out.margins_intact() && out.all_written() && Vec(out.data(), out.data() + want.size()) == want);

        const u32 Nb = 1 + r.next(2), C = 1 + r.next(3), H = 1 + r.next(5), W = 1 + r.next(5);
        Vec x(static_cast<size_t>(Nb) * C * H * W);
        for (float& v : x) v = r.small();
        Vec rm(static_cast<size_t>(Nb) * C);
        for (size_t p = 0; p < rm.size(); ++p) {
            float sum = 0;
            for (u32 i = 0; i < H * W; ++i) sum += x[p * H * W + i];
            rm[p] = sum / static_cast<float>(H * W);
        }
        Canvas mo(rm.size());
        EXPECT_OK(reduce_mean(V(x, S({Nb, C, H, W})), mean_attrs(), MutableTensorView{mo.data(), S({Nb, C, 1, 1}), rm.size()}));
        CHECK(mo.margins_intact() && mo.all_written() && Vec(mo.data(), mo.data() + rm.size()) == rm);

        Canvas ro(x.size()), ao(x.size());
        EXPECT_OK(relu(V(x, S({Nb, C, H, W})), MutableTensorView{ro.data(), S({Nb, C, H, W}), x.size()}));
        EXPECT_OK(add(V(x, S({Nb, C, H, W})), V(x, S({Nb, C, H, W})), MutableTensorView{ao.data(), S({Nb, C, H, W}), x.size()}));
        CHECK(ro.margins_intact() && ro.all_written() && ao.margins_intact() && ao.all_written());
    }
}

// Full forward pass, node by node, through the test-only dispatcher (no graph executor in src/): exercises the stride-2 and
// 1x1 downsample convolutions of layers 2-4 with real weights, which the earlier integration group does not reach.
static void test_full_network_numerics() {
    cm::LoadResult r = cm::load_model(g_model_path);
    CHECK(r.ok());
    if (!r.ok()) return;
    const cm::Model& m = *r.model;
    Npy input, l2, l3, l4, avg, logits;
    const bool have = read_npy(g_ref_dir + "/input_0.npy", input) && read_npy(g_ref_dir + "/ref_0/layer2.npy", l2) &&
                      read_npy(g_ref_dir + "/ref_0/layer3.npy", l3) && read_npy(g_ref_dir + "/ref_0/layer4.npy", l4) &&
                      read_npy(g_ref_dir + "/ref_0/avgpool.npy", avg) && read_npy(g_ref_dir + "/ref_0/logits.npy", logits);
    CHECK(have);
    if (!have) return;
    Slots s(m.tensors().size());
    feed(s, m, 0, input.data);
    for (const cm::NodeInfo& nd : m.nodes()) {
        const Status st = run_node(m, nd, s);
        EXPECT_OK(st);
        if (!st.ok()) return;
    }
    const double d2 = max_abs_diff(s.storage[66], l2.data), d3 = max_abs_diff(s.storage[77], l3.data), d4 = max_abs_diff(s.storage[88], l4.data);
    const double da = max_abs_diff(s.storage[89], avg.data), dl = max_abs_diff(s.storage[91], logits.data);
    std::printf("  full forward vs PyTorch: layer2 %.3g  layer3 %.3g  layer4 %.3g  avgpool %.3g  logits %.3g\n", d2, d3, d4, da, dl);
    CHECK(d2 < 1e-4 && d3 < 1e-4 && d4 < 1e-4 && da < 1e-4 && dl < 1e-3);
    const auto top1 = [](const Vec& v) { return static_cast<size_t>(std::max_element(v.begin(), v.end()) - v.begin()); };
    CHECK(top1(s.storage[91]) == top1(logits.data));
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: test_operators <resnet18.cvrt> <reference-dir>\n");
        return 2;
    }
    g_model_path = argv[1];
    g_ref_dir = argv[2];
    struct Case { const char* name; void (*fn)(); };
    const Case cases[] = {
        {"tensor shapes", test_tensor_shapes},
        {"tensor views", test_tensor_views},
        {"conv", test_conv},
        {"relu", test_relu},
        {"add", test_add},
        {"maxpool", test_maxpool},
        {"gemm", test_gemm},
        {"reduce_mean", test_reduce_mean},
        {"reshape", test_reshape},
        {"model integration + numerics", test_model_integration},
        {"full network numerics", test_full_network_numerics},
        {"ranges overlap", test_ranges_overlap},
        {"diagnostics", test_diagnostics},
        {"aliasing rules", test_aliasing_rules},
        {"differential window ops", test_differential_window_ops},
        {"output bounds (other ops)", test_output_bounds_other_ops},
    };
    for (const Case& c : cases) {
        ++g_groups;
        const int before = g_failures;
        g_current = c.name;
        c.fn();
        std::printf("%-30s %s\n", c.name, g_failures == before ? "ok" : "FAILED");
    }
    std::printf("\n%d groups, %d checks, %d failures\n", g_groups, g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
