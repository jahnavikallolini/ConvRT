// Phase 14: the multithreaded GEMM and convolutions against the single-threaded ones of the SAME backend: always bit for bit, FMA included (the partitioning
// must not change any operation or its order; how FMA results relate to non-FMA results is tested in test_gemm_variants). No model needed.
#include <xmmintrin.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "runtime/cpu_features.h"
#include "runtime/operators/conv_fused.h"
#include "runtime/operators/gemm_avx2_dispatch.h"
#include "runtime/operators/gemm_parallel.h"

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

struct Lcg {
    std::uint64_t s;
    std::uint32_t u() { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<std::uint32_t>(s >> 33); }
    std::uint32_t pick(std::uint32_t n) { return u() % n; }
    float next() { return static_cast<float>(static_cast<std::int32_t>(u()) - (1 << 30)) / 1073741824.0f; }
};
static const float kNan = std::numeric_limits<float>::quiet_NaN();
static const GemmBackend kAll[] = {GemmBackend::RowAxpy, GemmBackend::Blocked, GemmBackend::PackedBlocked, GemmBackend::Avx2Blocked, GemmBackend::Avx2Fma, GemmBackend::Avx2Packed, GemmBackend::Avx2PackedFma};
static const Schedule kSchedules[] = {Schedule::Contiguous, Schedule::RoundRobin, Schedule::Dynamic};
static std::vector<std::unique_ptr<ThreadPool>> g_pools;  // 1, 2, 3, 4, 8, 12 workers

static ParallelContext context(ThreadPool* p, Schedule s) {
    ParallelContext c;
    c.pool = p; c.schedule = s; c.min_macs = 0;  // thread even the smallest matrices
    return c;
}
static Vec weights_for(GemmBackend g, const float* b, u64 m, u64 k, u32 bm, u32 bk) {
    if (!gemm_is_packed(g)) return Vec(b, b + m * k);
    u64 n = 0;
    if (!gemm_packed_floats(m, k, bm, n).ok()) return {};
    Vec p(n);
    const Status st = g == GemmBackend::PackedBlocked ? gemm_pack_weights(b, m, k, bm, p.data(), n) : gemm_pack_weights_blocks(b, m, k, bm, bk, p.data(), n);
    CHECK(st.ok());
    return p;
}
static Status single(GemmBackend g, const Vec& w, u64 m, u64 k, const float* a, u64 p, const float* bias, float* y, const GemmTiles& t) {
    switch (g) {
        case GemmBackend::RowAxpy: return gemm_bias_rowmajor(w.data(), m, k, a, p, bias, y);
        case GemmBackend::Blocked: return gemm_bias_blocked(w.data(), m, k, a, p, bias, y, t);
        case GemmBackend::PackedBlocked: return gemm_bias_packed(w.data(), w.size(), m, k, a, p, bias, y, t);
        case GemmBackend::Avx2Blocked: return gemm_bias_avx2(w.data(), m, k, a, p, bias, y, t);
        default: return gemm_bias_avx2_variant(g, w.data(), w.size(), m, k, a, p, bias, y, t);
    }
}

// One matrix product with every backend, worker count and schedule. Inputs and output start at odd (unaligned) addresses; y is surrounded by guard floats.
static int check_gemm(Lcg& r, u64 m, u64 k, u64 p, const GemmTiles& t, bool all_pools) {
    const std::size_t off = r.pick(16), guard = 32;
    Vec a(k * p + off), b(m * k), bias(m + off);
    for (Vec* v : {&a, &b, &bias}) for (float& x : *v) x = r.next();
    Vec rowmajor(m * p), ref(m * p), y(off + m * p + 2 * guard);
    CHECK(gemm_bias_rowmajor(b.data(), m, k, a.data() + off, p, bias.data() + off, rowmajor.data()).ok());
    int runs = 0;
    for (const GemmBackend g : kAll) {
        if (gemm_needs_avx2(g) && (!avx2_supported() || t.nr == 0)) continue;
        const Vec w = weights_for(g, b.data(), m, k, t.bm, t.bk);
        CHECK(single(g, w, m, k, a.data() + off, p, bias.data() + off, ref.data(), t).ok());
        if (!(gemm_wants_fma(g) && fma_supported())) CHECK(std::memcmp(ref.data(), rowmajor.data(), ref.size() * 4) == 0);
        for (const auto& pool : g_pools) {
            if (!all_pools && pool->workers() != 2 && pool->workers() != 8) continue;
            for (const Schedule s : kSchedules) {
                std::fill(y.begin(), y.end(), kNan);
                const Vec blank = y;
                float* const out = y.data() + off + guard;
                const bool ok = gemm_bias_parallel(context(pool.get(), s), g, w.data(), w.size(), m, k, a.data() + off, p, bias.data() + off, out, t).ok();
                const bool same = std::memcmp(out, ref.data(), ref.size() * 4) == 0;
                const bool guards = std::memcmp(y.data(), blank.data(), (off + guard) * 4) == 0 && std::memcmp(out + m * p, blank.data(), guard * 4) == 0;
                CHECK(ok && same && guards);
                if (!ok || !same || !guards) std::printf("    %s m=%llu k=%llu p=%llu tiles %u,%u,%u,%u workers %u %s\n", to_string(g), (unsigned long long)m, (unsigned long long)k, (unsigned long long)p, t.bm, t.bn, t.bk, t.nr, pool->workers(), to_string(s));
                ++runs;
            }
        }
    }
    return runs;
}

static void test_gemm() {
    Lcg r{1};
    int runs = 0;
    // M, K and P around the tile sizes: tails in every dimension, fewer row groups than workers, single rows and columns
    for (const u64 m : {1, 2, 5, 6, 7, 13, 64})
        for (const u64 k : {1, 31, 32, 33})
            for (const u64 p : {1, 15, 16, 17, 49}) runs += check_gemm(r, m, k, p, GemmTiles{6, 32, 16, 16}, true);
    for (int i = 0; i < 150; ++i) {
        const GemmTiles t{1 + r.pick(8), 1 + r.pick(70), 1 + r.pick(70), std::vector<u32>{0, 8, 16, 16}[r.pick(4)]};
        runs += check_gemm(r, 1 + r.pick(90), 1 + r.pick(150), 1 + r.pick(210), t, false);
    }
    // shapes of ResNet-18 (stem, layer 2 downsampling, layer 4), above the default threshold as well
    for (const auto& s : {std::vector<u64>{64, 147, 1254}, {128, 64, 784}, {512, 460, 49}}) runs += check_gemm(r, s[0], s[1], s[2], GemmTiles{6, 128, 256, 16}, true);
    std::printf("  %d multithreaded products bit-identical to the single-threaded ones\n", runs);
}

static void test_gemm_repeated_and_modes() {
    Lcg r{2};
    const u64 m = 70, k = 90, p = 130;
    Vec a(k * p), b(m * k), bias(m), ref(m * p), y(m * p);
    for (Vec* v : {&a, &b, &bias}) for (float& x : *v) x = r.next();
    const GemmTiles t{6, 64, 32, 16};
    const unsigned csr = _mm_getcsr();
    for (const unsigned mode : {csr, (csr & ~0x6000u) | 0x4000u}) {  // round to nearest; round up: the workers must follow the caller's mode
        _mm_setcsr(mode);
        for (const GemmBackend g : kAll) {
            if (gemm_needs_avx2(g) && !avx2_supported()) continue;
            const Vec w = weights_for(g, b.data(), m, k, t.bm, t.bk);
            CHECK(single(g, w, m, k, a.data(), p, bias.data(), ref.data(), t).ok());
            int bad = 0;
            for (int i = 0; i < 100; ++i) bad += !gemm_bias_parallel(context(g_pools[3].get(), kSchedules[i % 3]), g, w.data(), w.size(), m, k, a.data(), p, bias.data(), y.data(), t).ok() || y != ref;
            CHECK(bad == 0);
        }
    }
    _mm_setcsr(csr);
    // the fallback threshold: below it the pool is not used at all
    ThreadPool& pool = *g_pools[1];
    pool.enable_stats(true);
    ParallelContext c = context(&pool, Schedule::Contiguous);
    const auto jobs = [&](u64 min_macs, u64 rows) {
        pool.reset_stats();
        c.min_macs = min_macs;
        CHECK(gemm_bias_parallel(c, GemmBackend::Blocked, b.data(), rows * k, rows, k, a.data(), p, bias.data(), y.data(), t).ok());
        return pool.stats().jobs;
    };
    CHECK(jobs(m * k * p, m) == 1 && jobs(m * k * p + 1, m) == 0 && jobs(0, 6) == 0 && jobs(0, 7) == 1);  // 6 rows are a single group
    pool.enable_stats(false);
}

static void test_gemm_errors() {
    const GemmTiles t{6, 64, 32, 16};
    Vec a(20 * 30, 1.0f), b(12 * 20, 1.0f), bias(12, 1.0f), y(12 * 30, 7.0f);
    const Vec before = y;
    ParallelContext c = context(g_pools[3].get(), Schedule::Contiguous);
    const auto code = [&](GemmBackend g, const float* w, u64 n, u64 m, const float* aa, float* yy, const GemmTiles& tt) { return gemm_bias_parallel(c, g, w, n, m, 20, aa, 30, bias.data(), yy, tt).code; };
    const GemmBackend B = GemmBackend::Blocked;
    CHECK(code(B, nullptr, 240, 12, a.data(), y.data(), t) == StatusCode::NullPointer);
    CHECK(code(B, b.data(), 239, 12, a.data(), y.data(), t) == StatusCode::InvalidShape);
    CHECK(code(B, b.data(), 240, 0, a.data(), y.data(), t) == StatusCode::InvalidShape);
    CHECK(code(GemmBackend::PackedBlocked, b.data(), 239, 12, a.data(), y.data(), t) == StatusCode::InvalidShape);
    CHECK(code(B, b.data(), 240, 12, y.data(), y.data(), t) == StatusCode::Aliasing);
    CHECK(code(B, b.data(), 240, 12, a.data(), y.data(), GemmTiles{0, 64, 32, 16}) == StatusCode::InvalidParameter);
    CHECK(code(static_cast<GemmBackend>(99), b.data(), 240, 12, a.data(), y.data(), t) == StatusCode::InvalidParameter);
    if (avx2_supported()) CHECK(code(GemmBackend::Avx2Blocked, b.data(), 240, 12, a.data(), y.data(), GemmTiles{6, 64, 32, 0}) == StatusCode::InvalidParameter);
    {
        ScopedAvx2Disable off;
        CHECK(code(GemmBackend::Avx2Fma, b.data(), 240, 12, a.data(), y.data(), t) == StatusCode::Unsupported);
    }
    c.schedule = static_cast<Schedule>(5);
    CHECK(code(B, b.data(), 240, 12, a.data(), y.data(), t) == StatusCode::InvalidParameter);
    CHECK(y == before);
    // a GEMM started from inside a job of the same pool is refused, not deadlocked
    struct Ctx { ParallelContext c; const Vec *a, *b, *bias; Vec* y; Status st; } x{context(g_pools[3].get(), Schedule::Contiguous), &a, &b, &bias, &y, {}};
    CHECK(g_pools[3]->run([](void* p, u32 w) noexcept {
                              Ctx& q = *static_cast<Ctx*>(p);
                              if (w == 0) q.st = gemm_bias_parallel(q.c, GemmBackend::Blocked, q.b->data(), 240, 12, 20, q.a->data(), 30, q.bias->data(), q.y->data(), GemmTiles{});
                          }, &x).ok());
    CHECK(x.st.code == StatusCode::InvalidParameter && y == before);
}

static Shape S(std::initializer_list<u32> d) { Shape s; CHECK(make_shape(d, s).ok()); return s; }
static TensorView V(const Vec& v, const Shape& s) { TensorView t; CHECK(make_view(v.data(), s, t).ok()); return t; }

// Random convolutions through conv_fused and conv_im2col: both partitionings of the fused one, batches, odd sizes, workspace and output guards.
static void test_convolutions() {
    Lcg r{3};
    int spatial = 0, shared = 0, im2col_runs = 0;
    const std::size_t guard = 40;
    for (int i = 0; i < 120; ++i) {
        ConvAttrs a;
        a.kh = 1 + static_cast<int>(r.pick(3)); a.kw = 1 + static_cast<int>(r.pick(3));
        a.stride_h = 1 + static_cast<int>(r.pick(2)); a.stride_w = 1 + static_cast<int>(r.pick(2));
        a.pad_top = static_cast<int>(r.pick(2)); a.pad_left = static_cast<int>(r.pick(2)); a.pad_bottom = static_cast<int>(r.pick(2)); a.pad_right = static_cast<int>(r.pick(2));
        a.dil_h = a.dil_w = a.group = 1;
        const u32 n = 1 + r.pick(2), cin = 1 + r.pick(12), cout = 1 + r.pick(40), h = 3 + r.pick(i % 3 ? 10 : 30), w = 3 + r.pick(i % 3 ? 10 : 30);
        const Shape xs = S({n, cin, h, w}), ws = S({cout, cin, static_cast<u32>(a.kh), static_cast<u32>(a.kw)}), bs = S({cout});
        Shape ys;
        if (!conv_output_shape(xs, ws, a, ys).ok()) continue;
        Vec x(std::size_t{n} * cin * h * w), wt(std::size_t{cout} * cin * a.kh * a.kw), bias(cout);
        for (Vec* v : {&x, &wt, &bias}) for (float& f : *v) f = r.next();
        u64 count = 0;
        element_count(ys, count);
        const u64 K = wt.size() / cout, P = u64{ys.dims[2]} * ys.dims[3];
        Vec ref(count), y(count + 2 * guard);
        MutableTensorView rv, yv;
        CHECK(make_view(ref.data(), ys, rv).ok() && make_view(y.data() + guard, ys, yv).ok());
        const u32 bn = 1 + r.pick(140), bk = 1 + r.pick(60);
        const GemmTiles t{1 + r.pick(8), 1 + r.pick(100), 1 + r.pick(60), r.pick(2) ? 16u : 8u};
        for (const GemmBackend g : kAll) {
            if (gemm_needs_avx2(g) && !avx2_supported()) continue;
            for (const bool fused : {false, true}) {
                if (fused && g == GemmBackend::RowAxpy) continue;
                const Vec pw = gemm_is_packed(g) ? weights_for(g, wt.data(), cout, K, t.bm, fused ? bk : t.bk) : Vec{};
                ThreadPool& pool = *g_pools[1 + r.pick(static_cast<std::uint32_t>(g_pools.size()) - 1)];
                const Schedule s = kSchedules[r.pick(3)];
                const auto run = [&](ThreadPool* p, const MutableTensorView& out, Vec& space, u64 need) {
                    if (fused) {
                        FusedSelection f;
                        f.backend = g; f.tiles = t; f.panel_bn = bn; f.panel_bk = bk; f.packed = pw.data(); f.packed_count = pw.size(); f.parallel = context(p, s);
                        return conv_fused(V(x, xs), V(wt, ws), V(bias, bs), a, out, space.data(), need, f);
                    }
                    GemmSelection f;
                    f.backend = g; f.tiles = t; f.packed = pw.data(); f.packed_count = pw.size(); f.im2col = Im2ColKernel::Optimised; f.parallel = context(p, s);
                    return conv_im2col(V(x, xs), V(wt, ws), V(bias, bs), a, out, space.data(), need, f);
                };
                u64 need1 = 0, need = 0;
                CHECK((fused ? fused_workspace_floats(xs, ws, a, bn, bk, need1) : im2col_workspace_floats(xs, ws, a, need1)).ok());
                CHECK((fused ? fused_parallel_workspace_floats(xs, ws, a, bn, bk, pool.workers(), need) : im2col_workspace_floats(xs, ws, a, need)).ok());
                Vec w1(need1, kNan), wn(need + guard, kNan);
                CHECK(run(nullptr, rv, w1, need1).ok());
                std::fill(y.begin(), y.end(), kNan);
                const Vec blank(guard, kNan);
                if (fused) CHECK(!run(&pool, yv, wn, need - 1).ok() && std::memcmp(y.data(), blank.data(), guard * 4) == 0);  // too small: refused before the first write
                CHECK(run(&pool, yv, wn, need).ok());
                const bool same = std::memcmp(y.data() + guard, ref.data(), count * 4) == 0;
                CHECK(same);
                if (!same) std::printf("    %s %s P=%llu cout=%u workers %u %s\n", fused ? "fused" : "im2col", to_string(g), (unsigned long long)P, cout, pool.workers(), to_string(s));
                CHECK(std::memcmp(y.data(), blank.data(), guard * 4) == 0 && std::memcmp(y.data() + guard + count, blank.data(), guard * 4) == 0 && std::memcmp(wn.data() + need, blank.data(), guard * 4) == 0);
                if (!fused) ++im2col_runs;
                else ++(fused_uses_spatial_partition(P, pool.workers()) ? spatial : shared);
            }
        }
    }
    CHECK(spatial > 50 && shared > 50);
    std::printf("  convolutions bit-identical to one thread: %d im2col, %d fused by position, %d fused with a shared panel\n", im2col_runs, spatial, shared);
    u64 one = 0, four = 0, plain = 0;
    ConvAttrs a;
    a.kh = a.kw = 3; a.stride_h = a.stride_w = a.dil_h = a.dil_w = a.group = 1; a.pad_top = a.pad_left = a.pad_bottom = a.pad_right = 1;
    const Shape xs = S({1, 64, 56, 56}), ws = S({64, 64, 3, 3});
    CHECK(fused_workspace_floats(xs, ws, a, 128, 256, plain).ok() && fused_parallel_workspace_floats(xs, ws, a, 128, 256, 1, one).ok() && fused_parallel_workspace_floats(xs, ws, a, 128, 256, 4, four).ok());
    CHECK(plain == 32768 && one == plain && four == 4 * (plain + 16) && !fused_parallel_workspace_floats(xs, ws, a, 128, 256, kMaxWorkers + 1, four).ok());
}

int main() {
    for (const u32 n : {1u, 2u, 3u, 4u, 8u, 12u}) {
        ThreadPoolOptions o;
        o.workers = n;
        g_pools.emplace_back();
        if (!ThreadPool::create(o, g_pools.back()).ok()) { std::printf("cannot create a pool of %u\n", n); return 1; }
    }
    const std::pair<const char*, void (*)()> tests[] = {{"gemm", test_gemm}, {"repeated runs, rounding modes, threshold", test_gemm_repeated_and_modes}, {"errors", test_gemm_errors}, {"convolutions", test_convolutions}};
    for (const auto& t : tests) {
        const int before = g_failures;
        t.second();
        std::printf("%-44s %s\n", t.first, g_failures == before ? "ok" : "FAILED");
        std::fflush(stdout);
    }
    std::printf("%d checks, %d failures (AVX2 %s, FMA %s)\n", g_checks, g_failures, avx2_supported() ? "tested" : "NOT TESTED", fma_supported() ? "tested" : "NOT TESTED");
    return g_failures == 0 ? 0 : 1;
}
