// Tests for the Phase 10 MaxPool kernels (portable "optimised" and AVX2). The original maxpool() is the oracle: every kernel must give
// the same bits for every input (NaN, +-0, +-inf, padding-only windows included) and behave identically on every error path. No model needed.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "runtime/cpu_features.h"
#include "runtime/operators/maxpool_kernels.h"
#include "runtime/operators/operators.h"

using namespace convrt::runtime;
using convrt::model::MaxPoolAttrs;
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
    float value() { return static_cast<float>(static_cast<std::int32_t>(next()) - (1 << 30)) / 536870912.0f; }
};

static Shape S(std::initializer_list<u32> d) { Shape s; if (!make_shape(d, s).ok()) std::printf("test bug: shape\n"); return s; }
static TensorView V(const float* p, const Shape& s) { TensorView t; if (!make_view(p, s, t).ok()) std::printf("test bug: view\n"); return t; }
static MutableTensorView MV(float* p, const Shape& s) { MutableTensorView t; if (!make_view(p, s, t).ok()) std::printf("test bug: view\n"); return t; }
static MaxPoolAttrs pa(int kh, int kw, int sh = 1, int sw = 1, int pt = 0, int pl = 0, int pb = 0, int pr = 0, int dh = 1, int dw = 1) {
    return MaxPoolAttrs{kh, kw, sh, sw, pt, pl, pb, pr, dh, dw, 0};
}
static const float kInf = std::numeric_limits<float>::infinity();
static const float kNaN = std::numeric_limits<float>::quiet_NaN();

static const MaxPoolKernel kKernels[] = {MaxPoolKernel::Optimised, MaxPoolKernel::Avx2};
static bool usable(MaxPoolKernel k) { return k != MaxPoolKernel::Avx2 || avx2_supported(); }

static bool bits_eq(const float* a, const float* b, std::size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

// Every kernel against the reference on one input, exact-size buffers (so a sanitizer sees any overrun). Returns false if the shape is invalid.
static bool agree(const Vec& x, const Shape& xs, const MaxPoolAttrs& a, bool* valid = nullptr) {
    Shape ys;
    if (!maxpool_output_shape(xs, a, ys).ok()) { if (valid) *valid = false; return true; }
    if (valid) *valid = true;
    u64 yc = 0;
    element_count(ys, yc);
    Vec ref(yc, -777.0f);
    if (!maxpool(V(x.data(), xs), a, MV(ref.data(), ys)).ok()) return false;
    bool ok = true;
    for (MaxPoolKernel k : kKernels) {
        if (!usable(k)) continue;
        Vec got(yc, 555.0f);
        ok = ok && maxpool_run(k, V(x.data(), xs), a, MV(got.data(), ys)).ok() && bits_eq(ref.data(), got.data(), yc);
    }
    return ok;
}

static void test_hand_calculated() {
    const Vec x16 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    for (MaxPoolKernel k : kKernels) {
        if (!usable(k)) continue;
        Vec y(4, -1.0f);
        CHECK(maxpool_run(k, V(x16.data(), S({1, 1, 4, 4})), pa(2, 2, 2, 2), MV(y.data(), S({1, 1, 2, 2}))).ok());
        CHECK(y == (Vec{6, 8, 14, 16}));
        // 3x3 stride 2 padding 1 on 4x4: windows clipped at the top and left
        Vec y2(4, -1.0f);
        CHECK(maxpool_run(k, V(x16.data(), S({1, 1, 4, 4})), pa(3, 3, 2, 2, 1, 1, 1, 1), MV(y2.data(), S({1, 1, 2, 2}))).ok());
        CHECK(y2 == (Vec{6, 8, 14, 16}));
        // two channels, two batch items: planes are independent
        Vec x(2 * 2 * 9);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>((i * 7) % 11) - 5.0f;
        Vec ya(2 * 2 * 4, 0), yb(2 * 2 * 4, 0);
        CHECK(maxpool(V(x.data(), S({2, 2, 3, 3})), pa(2, 2), MV(ya.data(), S({2, 2, 2, 2}))).ok());
        CHECK(maxpool_run(k, V(x.data(), S({2, 2, 3, 3})), pa(2, 2), MV(yb.data(), S({2, 2, 2, 2}))).ok() && ya == yb);
        // all-negative window keeps the negative maximum; dilation 2
        const Vec neg = {-5, -4, -3, -9, -8, -7, -6, -2, -1};
        Vec y3(1, 0);
        CHECK(maxpool_run(k, V(neg.data(), S({1, 1, 3, 3})), pa(2, 2, 1, 1, 0, 0, 0, 0, 2, 2), MV(y3.data(), S({1, 1, 1, 1}))).ok());
        CHECK(y3[0] == -1.0f);  // corners -5, -3, -6, -1
    }
}

static void test_official_shape() {
    Lcg r{3};
    const MaxPoolAttrs a = pa(3, 3, 2, 2, 1, 1, 1, 1);
    Vec x(1 * 64 * 112 * 112);
    for (float& v : x) v = r.value();
    CHECK(agree(x, S({1, 64, 112, 112}), a));
    for (float& v : x) v = v > 0.0f ? v : 0.0f;  // the real input is a ReLU output: non-negative with many exact zeros
    CHECK(agree(x, S({1, 64, 112, 112}), a));
}

static void test_random_configs() {
    Lcg r{2025};
    int valid = 0;
    const int total = 6000;
    for (int it = 0; it < total; ++it) {
        const u32 n = 1 + r.pick(2), c = 1 + r.pick(3);
        const u32 wmax = (it % 3 == 0) ? 90 : 16;  // wide rows reach the vector blocks of the AVX2 kernel
        const u32 h = 1 + r.pick(16), w = 1 + r.pick(wmax);
        const int kh = 1 + static_cast<int>(r.pick(5)), kw = 1 + static_cast<int>(r.pick(5));
        const int sw = (it % 2) ? 1 + static_cast<int>(r.pick(2)) : 1 + static_cast<int>(r.pick(4));  // half of the cases use the vectorised strides
        const MaxPoolAttrs a = pa(kh, kw, 1 + static_cast<int>(r.pick(4)), sw, static_cast<int>(r.pick(4)), static_cast<int>(r.pick(4)), static_cast<int>(r.pick(4)),
                                  static_cast<int>(r.pick(4)), 1 + static_cast<int>(r.pick(3)), 1 + static_cast<int>(r.pick(3)));
        Vec x(std::size_t{n} * c * h * w);
        for (float& v : x) v = r.value();
        bool ok = false;
        CHECK(agree(x, S({n, c, h, w}), a, &ok));
        valid += ok ? 1 : 0;
    }
    std::printf("  random configurations compared: %d valid of %d\n", valid, total);
    CHECK(valid > total / 2);
}

static void test_special_values() {
    Lcg r{77};
    const float specials[] = {kNaN, kInf, -kInf, 0.0f, -0.0f, -0.0f, 0.0f, 1e30f, -1e30f, 1.0f};
    int cases = 0;
    for (int it = 0; it < 1500; ++it) {
        const u32 h = 1 + r.pick(12), w = 1 + r.pick(it % 2 ? 80 : 14);
        const MaxPoolAttrs a = pa(1 + static_cast<int>(r.pick(4)), 1 + static_cast<int>(r.pick(4)), 1 + static_cast<int>(r.pick(3)), 1 + static_cast<int>(r.pick(2)), static_cast<int>(r.pick(3)),
                                  static_cast<int>(r.pick(3)), static_cast<int>(r.pick(3)), static_cast<int>(r.pick(3)), 1 + static_cast<int>(r.pick(2)), 1 + static_cast<int>(r.pick(2)));
        Vec x(std::size_t{h} * w);
        const int mode = it % 4;
        for (float& v : x) {
            if (mode == 0) v = specials[r.pick(10)];                     // dense mix of every special value
            else if (mode == 1) v = (r.pick(8) == 0) ? specials[r.pick(10)] : r.value();  // sparse specials
            else if (mode == 2) v = (r.pick(2) ? -0.0f : 0.0f);          // only zeros of both signs: the first in scan order must win
            else v = (r.pick(3) == 0) ? kNaN : -std::fabs(r.value());    // negative values and NaN: all-NaN windows give -inf
        }
        bool ok = false;
        CHECK(agree(x, S({1, 1, h, w}), a, &ok));
        cases += ok ? 1 : 0;
    }
    CHECK(cases > 700);
    // pinned behaviours of the reference, checked on every kernel
    for (MaxPoolKernel k : kKernels) {
        if (!usable(k)) continue;
        Vec y(1, 9.0f);
        const Vec nan4 = {kNaN, kNaN, kNaN, kNaN};
        CHECK(maxpool_run(k, V(nan4.data(), S({1, 1, 2, 2})), pa(2, 2), MV(y.data(), S({1, 1, 1, 1}))).ok() && y[0] == -kInf);  // all NaN: -inf
        const Vec nan_and_one = {kNaN, -3.0f, kNaN, kNaN};
        CHECK(maxpool_run(k, V(nan_and_one.data(), S({1, 1, 2, 2})), pa(2, 2), MV(y.data(), S({1, 1, 1, 1}))).ok() && y[0] == -3.0f);  // NaN ignored
        const Vec zeros_a = {-0.0f, 0.0f, 0.0f, 0.0f}, zeros_b = {0.0f, -0.0f, -0.0f, -0.0f};
        CHECK(maxpool_run(k, V(zeros_a.data(), S({1, 1, 2, 2})), pa(2, 2), MV(y.data(), S({1, 1, 1, 1}))).ok() && std::signbit(y[0]));    // first zero wins: -0
        CHECK(maxpool_run(k, V(zeros_b.data(), S({1, 1, 2, 2})), pa(2, 2), MV(y.data(), S({1, 1, 1, 1}))).ok() && !std::signbit(y[0]));   // first zero wins: +0
        const Vec one = {5.0f};
        Vec y3(9, 1.0f);  // 1x1 input, 1x1 kernel, padding 1 all round: eight windows lie only in the padding
        CHECK(maxpool_run(k, V(one.data(), S({1, 1, 1, 1})), pa(1, 1, 1, 1, 1, 1, 1, 1), MV(y3.data(), S({1, 1, 3, 3}))).ok());
        CHECK(y3[4] == 5.0f && y3[0] == -kInf && y3[1] == -kInf && y3[8] == -kInf);
    }
}

// Guard regions: the input sits between blocks of +1e30 (an out-of-bounds read of a guard would change a maximum), the output between blocks of a
// sentinel (an out-of-bounds write would change it). Offsets 0..3 floats make the pointers unaligned to 4, 8, 16 and 32 bytes.
static void test_guards_and_alignment() {
    Lcg r{5};
    const int guard = 64;
    int cases = 0;
    for (int it = 0; it < 600; ++it) {
        const u32 h = 1 + r.pick(14), w = 1 + r.pick(it % 2 ? 70 : 12);
        const MaxPoolAttrs a = pa(1 + static_cast<int>(r.pick(4)), 1 + static_cast<int>(r.pick(4)), 1 + static_cast<int>(r.pick(3)), 1 + static_cast<int>(r.pick(2)), static_cast<int>(r.pick(2)),
                                  static_cast<int>(r.pick(2)), static_cast<int>(r.pick(2)), static_cast<int>(r.pick(2)), 1 + static_cast<int>(r.pick(2)), 1 + static_cast<int>(r.pick(2)));
        const Shape xs = S({1, 1 + r.pick(2), h, w});
        Shape ys;
        if (!maxpool_output_shape(xs, a, ys).ok()) continue;
        u64 xc = 0, yc = 0;
        element_count(xs, xc);
        element_count(ys, yc);
        ++cases;
        const std::size_t off_x = r.pick(4), off_y = r.pick(4);
        Vec xbuf(guard + off_x + xc + guard, 1e30f);
        Vec x(xc);
        for (float& v : x) v = r.value();
        std::memcpy(xbuf.data() + guard + off_x, x.data(), xc * 4);
        Vec ref(yc);
        CHECK(maxpool(V(x.data(), xs), a, MV(ref.data(), ys)).ok());
        for (MaxPoolKernel k : kKernels) {
            if (!usable(k)) continue;
            Vec ybuf(guard + off_y + yc + guard, 4242.0f);
            CHECK(maxpool_run(k, V(xbuf.data() + guard + off_x, xs), a, MV(ybuf.data() + guard + off_y, ys)).ok());
            CHECK(bits_eq(ybuf.data() + guard + off_y, ref.data(), yc));
            bool guards_intact = true;
            for (int i = 0; i < guard + static_cast<int>(off_y); ++i) guards_intact = guards_intact && ybuf[i] == 4242.0f;
            for (std::size_t i = guard + off_y + yc; i < ybuf.size(); ++i) guards_intact = guards_intact && ybuf[i] == 4242.0f;
            CHECK(guards_intact);
        }
    }
    CHECK(cases > 300);
}

// Same status code and message as the reference on every failure, and nothing written.
static void expect_same_error(const TensorView& x, const MaxPoolAttrs& a, const MutableTensorView& y, std::vector<float*> watch, std::size_t watch_n) {
    const Vec before(watch[0], watch[0] + watch_n);
    const Status ref = maxpool(x, a, y);
    CHECK(!ref.ok());
    for (MaxPoolKernel k : kKernels) {
        if (!usable(k)) continue;
        const Status st = maxpool_run(k, x, a, y);
        CHECK(!st.ok() && st.code == ref.code && std::strcmp(st.what(), ref.what()) == 0);
    }
    CHECK(bits_eq(before.data(), watch[0], watch_n));
}

static void test_errors() {
    Vec x(16, 1.0f), out(4, 99.0f), out9(9, 99.0f);
    const Shape xs = S({1, 1, 4, 4});
    auto err = [&](const TensorView& xv, const MaxPoolAttrs& a, const MutableTensorView& yv) { expect_same_error(xv, a, yv, {out.data()}, out.size()); };
    err(V(x.data(), xs), pa(2, 2, 2, 2), MV(out9.data(), S({1, 1, 3, 3})));        // wrong output shape
    err(V(x.data(), xs), pa(2, 2, 2, 2), MV(out.data(), S({1, 1, 1, 4})));
    err(V(x.data(), xs), pa(5, 5), MV(out.data(), S({1, 1, 2, 2})));                // window larger than the input
    err(V(x.data(), xs), pa(2, 2, 0, 1), MV(out.data(), S({1, 1, 2, 2})));         // stride 0
    err(V(x.data(), xs), pa(0, 2), MV(out.data(), S({1, 1, 2, 2})));                // kernel 0
    err(V(x.data(), xs), pa(2, 2, 2, 2, 0, -1), MV(out.data(), S({1, 1, 2, 2})));  // negative padding
    err(V(x.data(), xs), pa(2, 2, 1, 1, 0, 0, 0, 0, 0, 1), MV(out.data(), S({1, 1, 3, 3})));  // dilation 0
    MaxPoolAttrs ceil = pa(2, 2, 2, 2);
    ceil.ceil_mode = 1;
    err(V(x.data(), xs), ceil, MV(out.data(), S({1, 1, 2, 2})));                    // ceil_mode
    err(V(x.data(), S({16})), pa(2, 2), MV(out.data(), S({4})));                    // rank
    err(TensorView{nullptr, xs, 16}, pa(2, 2, 2, 2), MV(out.data(), S({1, 1, 2, 2})));  // null input
    err(V(x.data(), xs), pa(2, 2, 2, 2), MutableTensorView{nullptr, S({1, 1, 2, 2}), 4});  // null output
    err(V(x.data(), xs), pa(2, 2, 2, 2), MutableTensorView{out.data(), S({1, 1, 2, 2}), 3});  // count disagrees with the shape
    // overlap: the output inside the input (partial and full), and adjacent buffers are fine
    Vec both(16 + 4, 2.0f);
    const TensorView xb = V(both.data(), xs);
    for (MaxPoolKernel k : kKernels) {
        if (!usable(k)) continue;
        const Vec snapshot = both;
        CHECK(!maxpool_run(k, xb, pa(2, 2, 2, 2), MV(both.data() + 14, S({1, 1, 2, 2}))).ok());  // partial overlap
        CHECK(!maxpool_run(k, xb, pa(2, 2, 2, 2), MV(both.data(), S({1, 1, 2, 2}))).ok());       // output at the start of the input
        CHECK(both == snapshot);
        CHECK(maxpool_run(k, xb, pa(2, 2, 2, 2), MV(both.data() + 16, S({1, 1, 2, 2}))).ok());  // adjacent, not overlapping
    }
    {
        const Status ref = maxpool(xb, pa(2, 2, 2, 2), MV(both.data() + 14, S({1, 1, 2, 2})));
        for (MaxPoolKernel k : kKernels)
            if (usable(k)) { const Status st = maxpool_run(k, xb, pa(2, 2, 2, 2), MV(both.data() + 14, S({1, 1, 2, 2}))); CHECK(st.code == ref.code && std::strcmp(st.what(), ref.what()) == 0); }
    }
    // an enormous dimension: refused the same way (no allocation, nothing computed)
    Vec dummy(4);
    TensorView huge;
    huge.data = dummy.data();
    huge.shape.rank = 4;  // built by hand: make_shape itself refuses it
    huge.shape.dims[0] = 1; huge.shape.dims[1] = 1; huge.shape.dims[2] = 0xFFFFFFFFu; huge.shape.dims[3] = 0xFFFFFFFFu;
    huge.count = 4;
    const Status ref_huge = maxpool(huge, pa(2, 2), MV(dummy.data(), S({1, 1, 1, 1})));
    CHECK(!ref_huge.ok());
    for (MaxPoolKernel k : kKernels)
        if (usable(k)) { const Status st = maxpool_run(k, huge, pa(2, 2), MV(dummy.data(), S({1, 1, 1, 1}))); CHECK(st.code == ref_huge.code); }
    // dispatch: Reference calls the original; an unknown kernel is refused
    Vec y(4, 0.0f);
    CHECK(maxpool_run(MaxPoolKernel::Reference, V(x.data(), xs), pa(2, 2, 2, 2), MV(y.data(), S({1, 1, 2, 2}))).ok());
    const Status bad = maxpool_run(static_cast<MaxPoolKernel>(9), V(x.data(), xs), pa(2, 2, 2, 2), MV(y.data(), S({1, 1, 2, 2})));
    CHECK(!bad.ok() && bad.code == StatusCode::InvalidParameter);
    CHECK(std::strcmp(to_string(MaxPoolKernel::Reference), "reference") == 0 && std::strcmp(to_string(MaxPoolKernel::Optimised), "optimised") == 0 &&
          std::strcmp(to_string(MaxPoolKernel::Avx2), "avx2") == 0);
}

static void test_unsupported_hardware() {
    const Vec x = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    {
        ScopedAvx2Disable off;  // simulated CPU without AVX2
        Vec y(4, 99.0f);
        const Status st = maxpool_avx2(V(x.data(), S({1, 1, 4, 4})), pa(2, 2, 2, 2), MV(y.data(), S({1, 1, 2, 2})));
        CHECK(!st.ok() && st.code == StatusCode::Unsupported);
        CHECK(y == (Vec{99, 99, 99, 99}));  // nothing written
        const Status st2 = maxpool_run(MaxPoolKernel::Avx2, V(x.data(), S({1, 1, 4, 4})), pa(2, 2, 2, 2), MV(y.data(), S({1, 1, 2, 2})));
        CHECK(!st2.ok() && st2.code == StatusCode::Unsupported);
        // the portable kernel and the reference are unaffected
        CHECK(maxpool_optimised(V(x.data(), S({1, 1, 4, 4})), pa(2, 2, 2, 2), MV(y.data(), S({1, 1, 2, 2}))).ok() && y == (Vec{6, 8, 14, 16}));
        CHECK(maxpool_run(MaxPoolKernel::Reference, V(x.data(), S({1, 1, 4, 4})), pa(2, 2, 2, 2), MV(y.data(), S({1, 1, 2, 2}))).ok());
    }
    if (avx2_supported()) {
        Vec y(4, 0.0f);
        CHECK(maxpool_avx2(V(x.data(), S({1, 1, 4, 4})), pa(2, 2, 2, 2), MV(y.data(), S({1, 1, 2, 2}))).ok() && y == (Vec{6, 8, 14, 16}));  // works again afterwards
    }
}

int main() {
    std::printf("Phase 10 MaxPool kernel tests (AVX2 %s on this machine)\n", avx2_supported() ? "TESTED" : "NOT TESTED");
    struct G { const char* name; void (*fn)(); };
    const G groups[] = {
        {"hand-calculated", test_hand_calculated}, {"official shape", test_official_shape},           {"random configurations", test_random_configs},
        {"special values", test_special_values},   {"guards and alignment", test_guards_and_alignment}, {"error paths", test_errors},
        {"unsupported hardware", test_unsupported_hardware},
    };
    for (const G& g : groups) {
        const int before = g_failures, c0 = g_checks;
        g.fn();
        std::printf("[%s] %s (%d checks)\n", g_failures == before ? "PASS" : "FAIL", g.name, g_checks - c0);
    }
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
