// Tests for the Phase 7 blocked and packed GEMM and for conv_im2col with a selectable GEMM. No model or data files needed.
// Every candidate is compared with the Phase 6 reference (gemm_bias_rowmajor / conv_im2col with RowAxpy) bit for bit:
// the blocked kernels keep the reference's per-element accumulation order, so the expected difference is exactly 0.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "runtime/operators/conv_im2col.h"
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
    float next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<float>(static_cast<std::int32_t>(s >> 33)) / 1073741824.0f; }  // about [-1, 1)
};
static Vec rnd(Lcg& r, std::size_t n, float scale = 1.0f) { Vec v(n); for (float& x : v) x = r.next() * scale; return v; }
static bool same_bits(const Vec& a, const Vec& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }
static Shape S(std::initializer_list<u32> d) { Shape s; if (!make_shape(d, s).ok()) std::printf("test bug: shape\n"); return s; }
static TensorView V(const Vec& v, const Shape& s) { TensorView t; if (!make_view(v.data(), s, t).ok()) std::printf("test bug: view\n"); return t; }
static MutableTensorView MV(Vec& v, const Shape& s) { MutableTensorView t; if (!make_view(v.data(), s, t).ok()) std::printf("test bug: view\n"); return t; }

static const GemmTiles kTileSets[] = {
    {1, 1, 1, 0},  {2, 3, 2, 0},   {3, 128, 512, 16}, {3, 5, 7, 0},   {4, 16, 4, 8},   {4, 17, 3, 16}, {5, 64, 32, 8},   {6, 32, 16, 16},
    {7, 33, 5, 0}, {8, 16, 64, 8}, {8, 7, 1, 16},     {2, 1, 100, 0}, {1, 16, 1, 16},  {3, 31, 2, 8},
};

// Y = B*A + bias with every backend; the reference result is the Phase 6 row-axpy GEMM.
static void run_all(u64 M, u64 K, u64 P, const GemmTiles& t, Lcg& r, bool check_guard = true) {
    const Vec b = rnd(r, M * K, 0.3f), a = rnd(r, K * P), bias = rnd(r, M);
    Vec ref(M * P, 7.0f);
    if (!gemm_bias_rowmajor(b.data(), M, K, a.data(), P, bias.data(), ref.data()).ok()) { ++g_failures; std::printf("  test bug: reference failed\n"); return; }

    // guard floats on both sides of y detect out-of-bounds writes
    constexpr std::size_t G = 8;
    const float kGuard = 31337.0f;
    Vec buf(M * P + 2 * G, kGuard);
    float* y = buf.data() + G;
    std::fill(y, y + M * P, -5.0f);  // stale values the kernel must overwrite
    const Status s1 = gemm_bias_blocked(b.data(), M, K, a.data(), P, bias.data(), y, t);
    CHECK(s1.ok());
    CHECK(std::memcmp(y, ref.data(), M * P * 4) == 0);
    if (check_guard) {
        bool guard_ok = true;
        for (std::size_t i = 0; i < G; ++i) guard_ok = guard_ok && buf[i] == kGuard && buf[G + M * P + i] == kGuard;
        CHECK(guard_ok);
    }

    u64 need = 0;
    CHECK(gemm_packed_floats(M, K, t.bm, need).ok());
    Vec packed(need, -1.0f);
    CHECK(gemm_pack_weights(b.data(), M, K, t.bm, packed.data(), need).ok());
    std::fill(buf.begin(), buf.end(), kGuard);
    std::fill(y, y + M * P, -5.0f);
    const Status s2 = gemm_bias_packed(packed.data(), need, M, K, a.data(), P, bias.data(), y, t);
    CHECK(s2.ok());
    CHECK(std::memcmp(y, ref.data(), M * P * 4) == 0);
    bool guard_ok = true;
    for (std::size_t i = 0; i < G; ++i) guard_ok = guard_ok && buf[i] == kGuard && buf[G + M * P + i] == kGuard;
    CHECK(guard_ok);
    // repeated use with the same buffers gives the same bits
    Vec again(M * P, 1.0f);
    CHECK(gemm_bias_packed(packed.data(), need, M, K, a.data(), P, bias.data(), again.data(), t).ok());
    CHECK(std::memcmp(again.data(), ref.data(), M * P * 4) == 0);
    CHECK(gemm_bias_blocked(b.data(), M, K, a.data(), P, bias.data(), again.data(), t).ok());
    CHECK(std::memcmp(again.data(), ref.data(), M * P * 4) == 0);
}

static void test_hand_calculated() {
    // B = [[1,2,3],[4,5,6]] (2x3), A = [[1,2],[3,4],[5,6]] (3x2), bias = [10,20]
    // Y = [[22+10, 28+10],[49+20, 64+20]] = [[32,38],[69,84]]
    const Vec b = {1, 2, 3, 4, 5, 6}, a = {1, 2, 3, 4, 5, 6}, bias = {10, 20};
    const Vec expect = {32, 38, 69, 84};
    for (const GemmTiles& t : kTileSets) {
        Vec y(4, -1.0f);
        CHECK(gemm_bias_blocked(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), t).ok());
        CHECK(y == expect);
        u64 need = 0;
        CHECK(gemm_packed_floats(2, 3, t.bm, need).ok());
        Vec packed(need);
        CHECK(gemm_pack_weights(b.data(), 2, 3, t.bm, packed.data(), need).ok());
        Vec y2(4, -1.0f);
        CHECK(gemm_bias_packed(packed.data(), need, 2, 3, a.data(), 2, bias.data(), y2.data(), t).ok());
        CHECK(y2 == expect);
    }
    // 1x1x1
    const float b1 = 3, a1 = 4, bias1 = 5;
    float y1 = 0;
    CHECK(gemm_bias_blocked(&b1, 1, 1, &a1, 1, &bias1, &y1, GemmTiles{}).ok() && y1 == 17.0f);
}

static void test_pack_layout() {
    // M=5, K=2, bm=3: two panels; panel 0 = rows 0..2, panel 1 = rows 3,4 and a zero row.
    // B rows: r0=[1,2] r1=[3,4] r2=[5,6] r3=[7,8] r4=[9,10]
    const Vec b = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    u64 need = 0;
    CHECK(gemm_packed_floats(5, 2, 3, need).ok() && need == 12);
    Vec p(need, -1.0f);
    CHECK(gemm_pack_weights(b.data(), 5, 2, 3, p.data(), need).ok());
    // panel 0, k=0: rows0..2 col0 = 1,3,5 ; k=1: 2,4,6 ; panel 1, k=0: 7,9,0 ; k=1: 8,10,0
    const Vec expect = {1, 3, 5, 2, 4, 6, 7, 9, 0, 8, 10, 0};
    CHECK(p == expect);
    // exactly divisible: no padding
    CHECK(gemm_packed_floats(6, 4, 3, need).ok() && need == 24);
    CHECK(gemm_packed_floats(1, 1, 8, need).ok() && need == 8);  // one real row, seven zero rows
}

static void test_shapes_and_tiles() {
    Lcg r{12345};
    // dimensions smaller than, equal to and not divisible by the tiles; includes degenerate 1s
    const u64 Ms[] = {1, 2, 3, 5, 8, 9, 17};
    const u64 Ks[] = {1, 2, 7, 16, 33};
    const u64 Ps[] = {1, 7, 16, 17, 31, 64, 65};
    int combos = 0;
    for (const GemmTiles& t : kTileSets)
        for (u64 M : Ms)
            for (u64 K : Ks)
                for (u64 P : Ps) {
                    run_all(M, K, P, t, r);
                    ++combos;
                }
    CHECK(combos == 14 * 7 * 5 * 7);
    // dimensions exactly equal to the tile in every direction
    run_all(4, 8, 16, GemmTiles{4, 16, 8, 16}, r);
    run_all(8, 64, 8, GemmTiles{8, 8, 64, 8}, r);
    // a larger case with several tiles in every dimension
    run_all(19, 300, 200, GemmTiles{3, 128, 64, 16}, r);
    run_all(19, 300, 200, GemmTiles{3, 128, 512, 16}, r);
}

static void test_resnet_shapes() {
    // the GEMM shape of every distinct ResNet-18 convolution (M = Cout, K = Cin*Kh*Kw, P = Hout*Wout), default tiles and the other finalists
    struct Sh { u64 m, k, p; };
    const Sh shapes[] = {{64, 147, 12544}, {64, 576, 3136}, {128, 576, 784}, {128, 64, 784},  {128, 1152, 784}, {256, 1152, 196},
                         {256, 128, 196},  {256, 2304, 196}, {512, 2304, 49}, {512, 256, 49}, {512, 4608, 49}};
    const GemmTiles tiles[] = {GemmTiles{}, GemmTiles{4, 128, 128, 16}, GemmTiles{2, 64, 128, 8}, GemmTiles{4, 1024, 64, 0}};
    Lcg r{777};
    for (const Sh& s : shapes)
        for (const GemmTiles& t : tiles) run_all(s.m, s.k, s.p, t, r, false);
}

static void test_errors() {
    const Vec b(6, 1.0f), a(6, 1.0f), bias(2, 0.0f);
    Vec y(4, 99.0f);
    const GemmTiles t{};
    auto untouched = [&] { for (float v : y) if (v != 99.0f) return false; return true; };

    EXPECT_CODE(gemm_bias_blocked(nullptr, 2, 3, a.data(), 2, bias.data(), y.data(), t), StatusCode::NullPointer);
    EXPECT_CODE(gemm_bias_blocked(b.data(), 2, 3, nullptr, 2, bias.data(), y.data(), t), StatusCode::NullPointer);
    EXPECT_CODE(gemm_bias_blocked(b.data(), 2, 3, a.data(), 2, nullptr, y.data(), t), StatusCode::NullPointer);
    EXPECT_CODE(gemm_bias_blocked(b.data(), 2, 3, a.data(), 2, bias.data(), nullptr, t), StatusCode::NullPointer);
    EXPECT_CODE(gemm_bias_blocked(b.data(), 0, 3, a.data(), 2, bias.data(), y.data(), t), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_blocked(b.data(), 2, 0, a.data(), 2, bias.data(), y.data(), t), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_blocked(b.data(), 2, 3, a.data(), 0, bias.data(), y.data(), t), StatusCode::InvalidShape);
    // overflowing / absurd dimensions are rejected before any pointer is dereferenced
    const u64 huge = u64{1} << 62;
    EXPECT_CODE(gemm_bias_blocked(b.data(), huge, 3, a.data(), 2, bias.data(), y.data(), t), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_blocked(b.data(), 2, huge, a.data(), 2, bias.data(), y.data(), t), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_blocked(b.data(), 2, 3, a.data(), huge, bias.data(), y.data(), t), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_blocked(b.data(), u64{1} << 30, u64{1} << 30, a.data(), u64{1} << 30, bias.data(), y.data(), t), StatusCode::InvalidShape);
    CHECK(untouched());

    // invalid tiles
    GemmTiles bad = t;
    bad.bm = 0;  EXPECT_CODE(gemm_bias_blocked(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), bad), StatusCode::InvalidParameter);
    bad = t; bad.bm = 9;  EXPECT_CODE(gemm_bias_blocked(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), bad), StatusCode::InvalidParameter);
    bad = t; bad.bn = 0;  EXPECT_CODE(gemm_bias_blocked(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), bad), StatusCode::InvalidParameter);
    bad = t; bad.bk = 0;  EXPECT_CODE(gemm_bias_blocked(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), bad), StatusCode::InvalidParameter);
    bad = t; bad.bn = 0xFFFFFFFFu;  EXPECT_CODE(gemm_bias_blocked(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), bad), StatusCode::InvalidParameter);
    bad = t; bad.nr = 4;  EXPECT_CODE(gemm_bias_blocked(b.data(), 2, 3, a.data(), 2, bias.data(), y.data(), bad), StatusCode::InvalidParameter);
    CHECK(untouched());

    // aliasing: the output may not overlap any input, fully or partially
    Vec big(40, 1.0f);
    EXPECT_CODE(gemm_bias_blocked(big.data(), 2, 3, big.data() + 6, 2, big.data() + 12, big.data() + 5, t), StatusCode::Aliasing);   // y overlaps the end of b
    EXPECT_CODE(gemm_bias_blocked(big.data(), 2, 3, big.data() + 6, 2, big.data() + 12, big.data() + 8, t), StatusCode::Aliasing);   // y overlaps a
    EXPECT_CODE(gemm_bias_blocked(big.data(), 2, 3, big.data() + 6, 2, big.data() + 12, big.data() + 11, t), StatusCode::Aliasing);  // y overlaps bias
    EXPECT_CODE(gemm_bias_blocked(big.data(), 2, 3, big.data() + 6, 2, big.data() + 12, big.data(), t), StatusCode::Aliasing);       // y == b
    CHECK(gemm_bias_blocked(big.data(), 2, 3, big.data() + 6, 2, big.data() + 12, big.data() + 14, t).ok());                          // adjacent, disjoint: fine

    // packing and packed GEMM
    u64 need = 0;
    EXPECT_CODE(gemm_packed_floats(0, 3, 3, need), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_packed_floats(2, 0, 3, need), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_packed_floats(2, 3, 0, need), StatusCode::InvalidParameter);
    EXPECT_CODE(gemm_packed_floats(2, 3, 9, need), StatusCode::InvalidParameter);
    EXPECT_CODE(gemm_packed_floats(huge, 3, 3, need), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_packed_floats(u64{1} << 40, u64{1} << 40, 3, need), StatusCode::InvalidShape);  // product overflows
    CHECK(gemm_packed_floats(2, 3, 3, need).ok() && need == 9);
    Vec packed(need, 0.0f), small(need - 1, 0.0f);
    EXPECT_CODE(gemm_pack_weights(nullptr, 2, 3, 3, packed.data(), need), StatusCode::NullPointer);
    EXPECT_CODE(gemm_pack_weights(b.data(), 2, 3, 3, nullptr, need), StatusCode::NullPointer);
    EXPECT_CODE(gemm_pack_weights(b.data(), 2, 3, 3, small.data(), need - 1), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_pack_weights(big.data(), 2, 3, 3, big.data() + 2, 9), StatusCode::Aliasing);
    CHECK(gemm_pack_weights(b.data(), 2, 3, 3, packed.data(), need).ok());
    GemmTiles t3{};
    t3.bm = 3;
    EXPECT_CODE(gemm_bias_packed(nullptr, need, 2, 3, a.data(), 2, bias.data(), y.data(), t3), StatusCode::NullPointer);
    EXPECT_CODE(gemm_bias_packed(packed.data(), need - 1, 2, 3, a.data(), 2, bias.data(), y.data(), t3), StatusCode::InvalidShape);  // wrong packed size
    GemmTiles t2 = t3;
    t2.bm = 2;  // packed with bm=3 but asked for bm=2
    EXPECT_CODE(gemm_bias_packed(packed.data(), need, 2, 3, a.data(), 2, bias.data(), y.data(), t2), StatusCode::InvalidShape);
    EXPECT_CODE(gemm_bias_packed(packed.data(), need, 2, 3, a.data(), 2, bias.data(), packed.data() + 1, t3), StatusCode::Aliasing);
    CHECK(untouched());
}

// ---------------------------------------------------------------------------------------------- conv_im2col with a GEMM selection
static ConvAttrs attrs(int kh, int kw, int sh, int sw, int pt, int pl, int pb, int pr, int dh, int dw) {
    ConvAttrs a;
    a.kh = kh; a.kw = kw; a.stride_h = sh; a.stride_w = sw; a.pad_top = pt; a.pad_left = pl; a.pad_bottom = pb; a.pad_right = pr;
    a.dil_h = dh; a.dil_w = dw; a.group = 1;
    return a;
}

// Runs the convolution with RowAxpy, Blocked and PackedBlocked and returns whether all three agree bit for bit.
static bool conv_agrees(Lcg& r, int n, int cin, int cout, int h, int w, const ConvAttrs& a, const GemmTiles& t, bool* valid_config = nullptr) {
    const Shape xs = S({static_cast<u32>(n), static_cast<u32>(cin), static_cast<u32>(h), static_cast<u32>(w)});
    const Shape ws = S({static_cast<u32>(cout), static_cast<u32>(cin), static_cast<u32>(a.kh), static_cast<u32>(a.kw)});
    const Shape bs = S({static_cast<u32>(cout)});
    Shape ys;
    if (!conv_output_shape(xs, ws, a, ys).ok()) { if (valid_config) *valid_config = false; return true; }
    if (valid_config) *valid_config = true;
    const Vec x = rnd(r, n * cin * h * w), wt = rnd(r, static_cast<std::size_t>(cout) * cin * a.kh * a.kw, 0.3f), bias = rnd(r, cout);
    u64 yc = 0, ws_floats = 0;
    element_count(ys, yc);
    im2col_workspace_floats(xs, ws, a, ws_floats);
    Vec work(ws_floats, 0.0f), y0(yc, -1.0f), y1(yc, -2.0f), y2(yc, -3.0f);
    u64 K = 0, P = 0;
    im2col_dims(xs, a, K, P);
    u64 pn = 0;
    gemm_packed_floats(static_cast<u64>(cout), K, t.bm, pn);
    Vec packed(pn);
    gemm_pack_weights(wt.data(), static_cast<u64>(cout), K, t.bm, packed.data(), pn);

    GemmSelection ref, blk, pk;
    blk.backend = GemmBackend::Blocked; blk.tiles = t;
    pk.backend = GemmBackend::PackedBlocked; pk.tiles = t; pk.packed = packed.data(); pk.packed_count = pn;
    const Status s0 = conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(y0, ys), work.data(), work.size(), ref);
    const Status s1 = conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(y1, ys), work.data(), work.size(), blk);
    const Status s2 = conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(y2, ys), work.data(), work.size(), pk);
    // and the Phase 6 seven-argument overload must equal the RowAxpy selection
    Vec y3(yc, -4.0f);
    const Status s3 = conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(y3, ys), work.data(), work.size());
    return s0.ok() && s1.ok() && s2.ok() && s3.ok() && same_bits(y0, y1) && same_bits(y0, y2) && same_bits(y0, y3);
}

static void test_conv_selection() {
    Lcg r{4242};
    // ResNet-style layers at reduced spatial size
    CHECK(conv_agrees(r, 1, 3, 64, 33, 31, attrs(7, 7, 2, 2, 3, 3, 3, 3, 1, 1), GemmTiles{}));      // stem
    CHECK(conv_agrees(r, 1, 64, 64, 14, 14, attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1), GemmTiles{}));     // layer1 3x3
    CHECK(conv_agrees(r, 1, 64, 128, 14, 14, attrs(3, 3, 2, 2, 1, 1, 1, 1, 1, 1), GemmTiles{}));    // strided 3x3
    CHECK(conv_agrees(r, 1, 64, 128, 14, 14, attrs(1, 1, 2, 2, 0, 0, 0, 0, 1, 1), GemmTiles{}));    // 1x1 downsample
    CHECK(conv_agrees(r, 2, 16, 24, 9, 9, attrs(3, 3, 1, 1, 1, 1, 1, 1, 1, 1), GemmTiles{}));       // batch 2, Cout not divisible by bm
    // randomized configurations (valid and rejected ones both occur; rejected ones are skipped), several tile sets
    int valid = 0;
    for (int it = 0; it < 150; ++it) {
        const int n = 1 + static_cast<int>(it % 3), cin = 1 + (it * 5) % 9, cout = 1 + (it * 7) % 11;
        const int h = 3 + (it * 3) % 9, w = 3 + (it * 5) % 9;
        const int kh = 1 + it % 4, kw = 1 + (it / 4) % 4, sh = 1 + it % 3, sw = 1 + (it / 3) % 3;
        const int pt = it % 3, pl = (it / 2) % 3, pb = (it / 3) % 3, pr = (it / 5) % 3, dh = 1 + it % 2, dw = 1 + (it / 2) % 2;
        bool ok = false;
        const bool agree = conv_agrees(r, n, cin, cout, h, w, attrs(kh, kw, sh, sw, pt, pl, pb, pr, dh, dw), kTileSets[it % 14], &ok);
        CHECK(agree);
        valid += ok ? 1 : 0;
    }
    CHECK(valid >= 100);
    std::printf("  randomized convolutions: %d valid configurations compared\n", valid);
}

static void test_conv_selection_errors() {
    Lcg r{9};
    const Shape xs = S({1, 2, 5, 5}), ws = S({4, 2, 3, 3}), bs = S({4}), ys = S({1, 4, 3, 3});
    const ConvAttrs a = attrs(3, 3, 1, 1, 0, 0, 0, 0, 1, 1);
    const Vec x = rnd(r, 50), wt = rnd(r, 72), bias = rnd(r, 4);
    Vec y(36, 99.0f), work(18 * 9);
    auto untouched = [&] { for (float v : y) if (v != 99.0f) return false; return true; };
    GemmSelection g;
    g.backend = GemmBackend::Blocked;
    g.tiles.bm = 0;
    EXPECT_CODE(conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(y, ys), work.data(), work.size(), g), StatusCode::InvalidParameter);
    g.tiles = GemmTiles{};
    g.backend = static_cast<GemmBackend>(77);
    EXPECT_CODE(conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(y, ys), work.data(), work.size(), g), StatusCode::InvalidParameter);
    g.backend = GemmBackend::PackedBlocked;
    EXPECT_CODE(conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(y, ys), work.data(), work.size(), g), StatusCode::NullPointer);  // no packed data
    Vec packed(5, 0.0f);
    g.packed = packed.data();
    g.packed_count = packed.size();
    EXPECT_CODE(conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(y, ys), work.data(), work.size(), g), StatusCode::InvalidShape);  // wrong packed size
    u64 pn = 0;
    gemm_packed_floats(4, 18, g.tiles.bm, pn);
    Vec packed_ok(pn, 0.0f);
    g.packed = packed_ok.data();
    g.packed_count = pn;
    CHECK(conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(y, ys), work.data(), work.size(), g).ok());  // sanity: valid selection works
    std::fill(y.begin(), y.end(), 99.0f);
    // packed weights overlapping the workspace
    Vec joint(work.size() + pn);
    g.packed = joint.data() + work.size() - 1;
    EXPECT_CODE(conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, MV(y, ys), joint.data(), work.size(), g), StatusCode::Aliasing);
    CHECK(untouched());
}

static void test_non_finite() {
    // NaN/Inf in the activations flow through every backend exactly as through the reference (same operations, same order)
    Lcg r{31};
    const u64 M = 7, K = 40, P = 37;
    Vec b = rnd(r, M * K, 0.3f), a = rnd(r, K * P), bias = rnd(r, M);
    a[3] = std::numeric_limits<float>::infinity();
    a[100] = std::numeric_limits<float>::quiet_NaN();
    b[5] = -std::numeric_limits<float>::infinity();
    Vec ref(M * P), y(M * P);
    CHECK(gemm_bias_rowmajor(b.data(), M, K, a.data(), P, bias.data(), ref.data()).ok());
    for (const GemmTiles& t : kTileSets) {
        CHECK(gemm_bias_blocked(b.data(), M, K, a.data(), P, bias.data(), y.data(), t).ok());
        bool same = true;
        for (std::size_t i = 0; i < y.size(); ++i) same = same && ((std::isnan(y[i]) && std::isnan(ref[i])) || y[i] == ref[i]);
        CHECK(same);
    }
}

int main() {
    std::printf("Phase 7 blocked GEMM tests\n");
    struct { const char* name; void (*fn)(); } groups[] = {
        {"hand-calculated", test_hand_calculated}, {"pack layout", test_pack_layout},        {"shapes x tiles", test_shapes_and_tiles},
        {"ResNet-18 GEMM shapes", test_resnet_shapes}, {"error paths", test_errors},          {"conv_im2col with GEMM selection", test_conv_selection},
        {"conv_im2col selection errors", test_conv_selection_errors}, {"non-finite activations", test_non_finite},
    };
    for (const auto& g : groups) {
        const int before = g_failures, c0 = g_checks;
        g.fn();
        std::printf("[%s] %s (%d checks)\n", g_failures == before ? "PASS" : "FAIL", g.name, g_checks - c0);
    }
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
