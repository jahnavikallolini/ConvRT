// GEMM micro-experiments for Phase 7 (see docs/PHASE7.md). Measures the GEMM alone, on the real ResNet-18 convolution
// shapes (M = Cout, K = Cin*Kh*Kw, P = Hout*Wout), for
//   loops    alternative loop orders of the Phase 6 matrix layout (experimental code that lives only in this file)
//   tiles    the blocked kernels over a small grid of tile sizes
//   packing  unpacked vs packed weights with identical kernels and tiles
// Rounds are interleaved (round r runs every candidate before round r+1 starts) so slow drift of the machine hits all
// candidates alike. Every candidate's output is compared with the Phase 6 reference. Not run by CTest.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "runtime/cpu_features.h"
#include "runtime/operators/conv_im2col.h"
#include "runtime/operators/gemm_avx2_dispatch.h"
#include "runtime/operators/gemm_avx2_variants.h"
#include "runtime/operators/gemm_blocked.h"

using namespace convrt::runtime;
using Clock = std::chrono::steady_clock;

namespace {

std::uint64_t g_affinity = 0;  // --affinity: logical-processor mask of the measuring thread, 0 = not pinned (recorded in the JSON)

struct Shape3 {
    const char* name;
    u64 m, k, p;
    int count;  // how many Conv nodes of ResNet-18 have this GEMM shape
};
// All 20 convolutions of the official ResNet-18 graph (batch 1, 224x224).
const Shape3 kShapes[] = {
    {"stem 7x7/2", 64, 147, 12544, 1},   {"layer1 3x3", 64, 576, 3136, 4},    {"layer2 3x3/2", 128, 576, 784, 1}, {"layer2 1x1/2", 128, 64, 784, 1},
    {"layer2 3x3", 128, 1152, 784, 3},   {"layer3 3x3/2", 256, 1152, 196, 1}, {"layer3 1x1/2", 256, 128, 196, 1}, {"layer3 3x3", 256, 2304, 196, 3},
    {"layer4 3x3/2", 512, 2304, 49, 1},  {"layer4 1x1/2", 512, 256, 49, 1},   {"layer4 3x3", 512, 4608, 49, 3},
};
constexpr int kNumShapes = static_cast<int>(sizeof(kShapes) / sizeof(kShapes[0]));

struct Data {
    std::vector<float> b, a, bias, y, ref;
};

struct Rng {
    std::uint64_t s;
    float next() {  // splitmix64 -> uniform [-1, 1)
        s += 0x9E3779B97F4A7C15ull;
        std::uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        return static_cast<float>(static_cast<double>(z >> 11) / 4503599627370496.0 - 1.0);
    }
};

// A candidate computes Y = B*A + bias for shape index si, writing Data::y.
struct Candidate {
    std::string name;
    std::function<bool(const Shape3&, Data&)> run;
    double ms[kNumShapes][64];  // per shape, per round
    double max_abs = 0, mean_abs = 0;
    bool bit_identical = true, ok = true;
};

// ------------------------------------------------------------------ loop-order candidates (experimental, local)
void order_mpk(const float* b, u64 M, u64 K, const float* a, u64 P, const float* bias, float* y) {  // dot product per element
    for (u64 m = 0; m < M; ++m)
        for (u64 p = 0; p < P; ++p) {
            float acc = 0.0f;
            for (u64 k = 0; k < K; ++k) acc += b[m * K + k] * a[k * P + p];
            y[m * P + p] = acc + bias[m];
        }
}
void order_kmp(const float* b, u64 M, u64 K, const float* a, u64 P, const float* bias, float* y) {  // k outermost
    std::fill(y, y + M * P, 0.0f);
    for (u64 k = 0; k < K; ++k)
        for (u64 m = 0; m < M; ++m) {
            const float bv = b[m * K + k];
            for (u64 p = 0; p < P; ++p) y[m * P + p] += bv * a[k * P + p];
        }
    for (u64 m = 0; m < M; ++m)
        for (u64 p = 0; p < P; ++p) y[m * P + p] += bias[m];
}
void order_mk4p(const float* b, u64 M, u64 K, const float* a, u64 P, const float* bias, float* y) {  // m-k-p, k unrolled by 4
    for (u64 m = 0; m < M; ++m) {
        float* yr = y + m * P;
        std::fill(yr, yr + P, 0.0f);
        u64 k = 0;
        for (; k + 4 <= K; k += 4) {
            const float b0 = b[m * K + k], b1 = b[m * K + k + 1], b2 = b[m * K + k + 2], b3 = b[m * K + k + 3];
            const float *a0 = a + k * P, *a1 = a0 + P, *a2 = a1 + P, *a3 = a2 + P;
            for (u64 p = 0; p < P; ++p) yr[p] = (((yr[p] + b0 * a0[p]) + b1 * a1[p]) + b2 * a2[p]) + b3 * a3[p];  // same order as the reference
        }
        for (; k < K; ++k) {
            const float bv = b[m * K + k];
            for (u64 p = 0; p < P; ++p) yr[p] += bv * a[k * P + p];
        }
        for (u64 p = 0; p < P; ++p) yr[p] += bias[m];
    }
}

// ------------------------------------------------------------------ driver
std::string tile_name(const char* kind, const GemmTiles& t) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "%s bm=%u bn=%u bk=%u %s", kind, t.bm, t.bn, t.bk, t.nr == 0 ? "stream" : (t.nr == 8 ? "reg8" : "reg16"));
    return buf;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : (v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]));
}

int run_candidates(std::vector<Candidate>& cands, int rounds, const char* title, const char* csv_path, const char* json_path = nullptr) {
    std::vector<Data> data(kNumShapes);
    for (int s = 0; s < kNumShapes; ++s) {
        const Shape3& sh = kShapes[s];
        Rng r{static_cast<std::uint64_t>(s) * 7919u + 1};
        Data& d = data[s];
        d.b.resize(sh.m * sh.k);
        d.a.resize(sh.k * sh.p);
        d.bias.resize(sh.m);
        d.y.assign(sh.m * sh.p, 0.0f);
        d.ref.assign(sh.m * sh.p, 0.0f);
        for (float& v : d.b) v = r.next() * 0.1f;
        for (float& v : d.a) v = r.next();
        for (float& v : d.bias) v = r.next();
        if (!gemm_bias_rowmajor(d.b.data(), sh.m, sh.k, d.a.data(), sh.p, d.bias.data(), d.ref.data()).ok()) return 1;
    }
    // correctness first (bit comparison and absolute difference against the Phase 6 reference)
    for (Candidate& c : cands) {
        double sum = 0;
        u64 n = 0;
        for (int s = 0; s < kNumShapes; ++s) {
            Data& d = data[s];
            std::fill(d.y.begin(), d.y.end(), -1234.0f);
            if (!c.run(kShapes[s], d)) { c.ok = false; break; }
            if (std::memcmp(d.y.data(), d.ref.data(), d.y.size() * sizeof(float)) != 0) c.bit_identical = false;
            for (std::size_t i = 0; i < d.y.size(); ++i) {
                const double e = std::fabs(static_cast<double>(d.y[i]) - static_cast<double>(d.ref[i]));
                c.max_abs = std::max(c.max_abs, e);
                sum += e;
            }
            n += d.y.size();
        }
        c.mean_abs = n ? sum / static_cast<double>(n) : 0;
    }
    for (int r = 0; r < rounds; ++r) {  // interleaved timing
        for (std::size_t ci = 0; ci < cands.size(); ++ci) {
            Candidate& c = cands[(ci + (json_path ? static_cast<std::size_t>(r) : 0)) % cands.size()];  // Phase 12 also rotates the starting candidate
            if (!c.ok) continue;
            for (int s = 0; s < kNumShapes; ++s) {
                const auto t0 = Clock::now();
                c.run(kShapes[s], data[s]);
                const auto t1 = Clock::now();
                c.ms[s][r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        }
    }
    // report: per-shape medians and the network-weighted total (sum over the 20 convolutions of the shape's median time)
    std::printf("\n%s  (%d interleaved rounds; times are medians in ms; 'network' = sum over the 20 Conv nodes)\n", title, rounds);
    std::printf("%-34s", "candidate");
    for (int s = 0; s < kNumShapes; ++s) std::printf(" %9.9s", kShapes[s].name);
    std::printf(" %10s %8s %9s %s\n", "network", "vs ref", "max|diff|", "bits");
    double ref_total = 0;
    FILE* csv = nullptr;
    if (csv_path && fopen_s(&csv, csv_path, "w") != 0) csv = nullptr;
    if (csv) {
        std::fprintf(csv, "experiment,candidate,network_ms,speedup_vs_reference,max_abs_diff,mean_abs_diff,bit_identical");
        for (int s = 0; s < kNumShapes; ++s) std::fprintf(csv, ",%s", kShapes[s].name);
        std::fprintf(csv, "\n");
    }
    for (std::size_t ci = 0; ci < cands.size(); ++ci) {
        Candidate& c = cands[ci];
        double total = 0, per[kNumShapes];
        for (int s = 0; s < kNumShapes; ++s) {
            per[s] = median(std::vector<double>(c.ms[s], c.ms[s] + rounds));
            total += per[s] * kShapes[s].count;
        }
        if (ci == 0) ref_total = total;
        std::printf("%-34s", c.name.c_str());
        for (int s = 0; s < kNumShapes; ++s) std::printf(" %9.3f", per[s]);
        std::printf(" %10.2f %7.2fx %9.2e %s\n", total, ref_total / total, c.max_abs, c.bit_identical ? "identical" : "DIFFER");
        if (csv) {
            std::fprintf(csv, "%s,%s,%.3f,%.4f,%.3e,%.3e,%d", title, c.name.c_str(), total, ref_total / total, c.max_abs, c.mean_abs, c.bit_identical ? 1 : 0);
            for (int s = 0; s < kNumShapes; ++s) std::fprintf(csv, ",%.4f", per[s]);
            std::fprintf(csv, "\n");
        }
    }
    if (csv) std::fclose(csv);
    if (json_path && *json_path) {  // every sample, so that paired ratios and confidence intervals can be computed afterwards (phase12_analyze.py)
        FILE* f = nullptr;
        if (fopen_s(&f, json_path, "w") != 0 || !f) return 1;
        std::fprintf(f, "{\n\"schema\": \"convrt-gemm-isolated-1\", \"experiment\": \"%s\", \"rounds\": %d, \"affinity_mask\": %llu,\n\"note\": \"isolated GEMM on random matrices of the 11 ResNet-18 Conv shapes; network_samples_ms = sum over shapes of time * count for one round\",\n\"shapes\": [", title, rounds, static_cast<unsigned long long>(g_affinity));
        for (int s = 0; s < kNumShapes; ++s) std::fprintf(f, "%s{\"name\": \"%s\", \"m\": %llu, \"k\": %llu, \"p\": %llu, \"count\": %d}", s ? ", " : "", kShapes[s].name, static_cast<unsigned long long>(kShapes[s].m), static_cast<unsigned long long>(kShapes[s].k), static_cast<unsigned long long>(kShapes[s].p), kShapes[s].count);
        std::fprintf(f, "],\n\"candidates\": [\n");
        for (std::size_t ci = 0; ci < cands.size(); ++ci) {
            const Candidate& c = cands[ci];
            std::fprintf(f, "%s{\"name\": \"%s\", \"ok\": %s, \"bit_identical_to_rowaxpy\": %s, \"max_abs_diff\": %.6e, \"network_samples_ms\": [", ci ? ",\n" : "", c.name.c_str(), c.ok ? "true" : "false", c.bit_identical ? "true" : "false", c.max_abs);
            for (int r = 0; r < rounds; ++r) {
                double t = 0;
                for (int s = 0; s < kNumShapes; ++s) t += c.ms[s][r] * kShapes[s].count;
                std::fprintf(f, "%s%.4f", r ? ", " : "", t);
            }
            std::fprintf(f, "], \"shape_median_ms\": [");
            for (int s = 0; s < kNumShapes; ++s) std::fprintf(f, "%s%.4f", s ? ", " : "", median(std::vector<double>(c.ms[s], c.ms[s] + rounds)));
            std::fprintf(f, "]}");
        }
        std::fprintf(f, "\n]\n}\n");
        std::fclose(f);
    }
    return 0;
}

const GemmTiles kFinalists[] = {{3, 128, 512, 16}, {3, 128, 256, 16}, {3, 64, 512, 16}, {3, 256, 512, 16}, {2, 128, 512, 16}, {6, 128, 512, 8}, {4, 128, 128, 16}};

Candidate make(const std::string& name, std::function<bool(const Shape3&, Data&)> f) {
    Candidate c;
    c.name = name;
    c.run = std::move(f);
    return c;
}

Candidate reference() {
    return make("m-k-p reference (Phase 6)", [](const Shape3& s, Data& d) {
        return gemm_bias_rowmajor(d.b.data(), s.m, s.k, d.a.data(), s.p, d.bias.data(), d.y.data()).ok();
    });
}

Candidate blocked(const GemmTiles& t, const char* label = "blocked") {
    return make(tile_name(label, t), [t](const Shape3& s, Data& d) {
        return gemm_bias_blocked(d.b.data(), s.m, s.k, d.a.data(), s.p, d.bias.data(), d.y.data(), t).ok();
    });
}

Candidate avx2_candidate(const GemmTiles& t) {
    return make(tile_name("avx2", t), [t](const Shape3& s, Data& d) {
        return gemm_bias_avx2(d.b.data(), s.m, s.k, d.a.data(), s.p, d.bias.data(), d.y.data(), t).ok();
    });
}

// Packed candidate: the packed copy is made once per shape outside the timed call (packing is measured separately).
Candidate packed(const GemmTiles& t) {
    auto cache = std::make_shared<std::vector<std::vector<float>>>(kNumShapes);
    return make(tile_name("packed", t), [t, cache](const Shape3& s, Data& d) {
        const int si = static_cast<int>(&s - kShapes);
        std::vector<float>& pk = (*cache)[si];
        u64 need = 0;
        if (!gemm_packed_floats(s.m, s.k, t.bm, need).ok()) return false;
        if (pk.size() != need) {
            pk.assign(need, 0.0f);
            if (!gemm_pack_weights(d.b.data(), s.m, s.k, t.bm, pk.data(), need).ok()) return false;
        }
        return gemm_bias_packed(pk.data(), need, s.m, s.k, d.a.data(), s.p, d.bias.data(), d.y.data(), t).ok();
    });
}

// Phase 12: an AVX2 variant with block-major packed weights (packed outside the timed call) or unpacked weights.
Candidate variant(GemmBackend g, const GemmTiles& t) {
    auto cache = std::make_shared<std::vector<std::vector<float>>>(kNumShapes);
    return make(tile_name(to_string(g), t), [g, t, cache](const Shape3& s, Data& d) {
        if (!gemm_is_packed(g)) return gemm_bias_avx2_variant(g, d.b.data(), d.b.size(), s.m, s.k, d.a.data(), s.p, d.bias.data(), d.y.data(), t).ok();
        std::vector<float>& pk = (*cache)[&s - kShapes];
        u64 need = 0;
        if (!gemm_packed_floats(s.m, s.k, t.bm, need).ok()) return false;
        if (pk.size() != need) {
            pk.assign(need, 0.0f);
            if (!gemm_pack_weights_blocks(d.b.data(), s.m, s.k, t.bm, t.bk, pk.data(), need).ok()) return false;
        }
        return gemm_bias_avx2_variant(g, pk.data(), need, s.m, s.k, d.a.data(), s.p, d.bias.data(), d.y.data(), t).ok();
    });
}

// Phase 12: the same packed AVX2 kernels on the PHASE 7 layout (group-major: all K of one row group together). Exists only in this benchmark, to
// separate the effect of interleaving the rows from the effect of the block order.
Candidate group_major(bool use_fma, const GemmTiles& t) {
    auto cache = std::make_shared<std::vector<std::vector<float>>>(kNumShapes);
    return make(tile_name(use_fma ? "groupmajor-fma" : "groupmajor", t), [use_fma, t, cache](const Shape3& s, Data& d) {
        std::vector<float>& pk = (*cache)[&s - kShapes];
        u64 need = 0;
        if (!gemm_packed_floats(s.m, s.k, t.bm, need).ok()) return false;
        if (pk.size() != need) {
            pk.assign(need, 0.0f);
            if (!gemm_pack_weights(d.b.data(), s.m, s.k, t.bm, pk.data(), need).ok()) return false;
        }
        for (u64 p0 = 0; p0 < s.p; p0 += t.bn) {
            const u64 np = std::min<u64>(t.bn, s.p - p0);
            for (u64 i = 0; i < s.m; ++i) std::fill_n(d.y.data() + i * s.p + p0, np, 0.0f);
            for (u64 k0 = 0; k0 < s.k; k0 += t.bk) {
                const u64 kn = std::min<u64>(t.bk, s.k - k0);
                (use_fma ? fma::accumulate_packed : avx2::accumulate_packed)(pk.data() + k0 * t.bm, t.bm * s.k, s.m, d.a.data() + k0 * s.p + p0, s.p, kn, np, d.y.data() + p0, s.p, t.bm, t.nr);
            }
            for (u64 i = 0; i < s.m; ++i)
                for (u64 j = 0; j < np; ++j) d.y[i * s.p + p0 + j] += d.bias[i];
        }
        return true;
    });
}

}  // namespace

int main(int argc, char** argv) {
    std::string which = "all";
    int rounds = 9;
    std::string csv_dir, json_out;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--experiment" && i + 1 < argc) which = argv[++i];
        else if (a == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
        else if (a == "--affinity" && i + 1 < argc) g_affinity = std::strtoull(argv[++i], nullptr, 0);
        else if (a == "--json" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--csv-dir" && i + 1 < argc) csv_dir = argv[++i];
        else {
            std::fprintf(stderr, "usage: convrt_gemm_bench [--experiment loops|tiles|regtile|refine|finalists|packing|avx2|phase12-tiles|phase12-kernels|all] [--rounds N<=64] [--affinity MASK] [--csv-dir DIR] [--json FILE (phase12 experiments)]\n");
            return 2;
        }
    }
    if (rounds < 1 || rounds > 64) return 2;
    if (g_affinity && !SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(g_affinity))) { std::fprintf(stderr, "cannot set the affinity mask\n"); return 1; }
    auto csv = [&](const char* n) { return csv_dir.empty() ? std::string() : csv_dir + "/" + n; };
    int rc = 0;

    if (which == "loops" || which == "all") {
        std::vector<Candidate> c;
        c.push_back(reference());
        c.push_back(make("m-p-k (dot product)", [](const Shape3& s, Data& d) { order_mpk(d.b.data(), s.m, s.k, d.a.data(), s.p, d.bias.data(), d.y.data()); return true; }));
        c.push_back(make("k-m-p (k outermost)", [](const Shape3& s, Data& d) { order_kmp(d.b.data(), s.m, s.k, d.a.data(), s.p, d.bias.data(), d.y.data()); return true; }));
        c.push_back(make("m-k-p, k unrolled x4", [](const Shape3& s, Data& d) { order_mk4p(d.b.data(), s.m, s.k, d.a.data(), s.p, d.bias.data(), d.y.data()); return true; }));
        const std::string path = csv("phase7_loop_orders.csv");
        rc |= run_candidates(c, rounds, "loop orders", path.empty() ? nullptr : path.c_str());
    }
    if (which == "tiles" || which == "all") {
        std::vector<Candidate> c;
        c.push_back(reference());
        for (u32 bm : {2u, 4u, 6u, 8u})
            for (u32 bn : {32u, 64u, 128u, 256u})
                for (u32 bk : {16u, 32u, 64u}) c.push_back(blocked(GemmTiles{bm, bn, bk, 0}));
        const std::string path = csv("phase7_tile_search_stream.csv");
        rc |= run_candidates(c, rounds, "tile search, streaming kernel", path.empty() ? nullptr : path.c_str());
    }
    if (which == "regtile" || which == "all") {
        std::vector<Candidate> c;
        c.push_back(reference());
        for (u32 bm : {2u, 4u})
            for (u32 nr : {8u, 16u})
                for (u32 bn : {64u, 128u, 256u})
                    for (u32 bk : {32u, 64u, 128u}) c.push_back(blocked(GemmTiles{bm, bn, bk, nr}));
        const std::string path = csv("phase7_tile_search_regtile.csv");
        rc |= run_candidates(c, rounds, "tile search, register-tile kernel", path.empty() ? nullptr : path.c_str());
    }
    if (which == "refine" || which == "all") {  // second pass around the winners of the first two grids
        std::vector<Candidate> c;
        c.push_back(reference());
        for (u32 bn : {256u, 512u, 1024u, 2048u})
            for (u32 bk : {32u, 64u, 128u}) c.push_back(blocked(GemmTiles{4, bn, bk, 0}));
        for (u32 bm : {3u, 4u, 6u, 8u})
            for (u32 nr : {8u, 16u})
                for (u32 bk : {128u, 256u, 512u}) c.push_back(blocked(GemmTiles{bm, 128, bk, nr}));
        const std::string path = csv("phase7_tile_refine.csv");
        rc |= run_candidates(c, rounds, "tile refinement", path.empty() ? nullptr : path.c_str());
    }
    if (which == "finalists" || which == "all") {  // repeatable choice of the default tiles: more rounds, only the leaders
        std::vector<Candidate> c;
        c.push_back(reference());
        for (const GemmTiles& t : kFinalists) c.push_back(blocked(t));
        const std::string path = csv("phase7_finalists.csv");
        rc |= run_candidates(c, rounds, "finalists", path.empty() ? nullptr : path.c_str());
    }
    if ((which == "avx2" || which == "all") && !avx2_supported()) std::printf("\nAVX2 experiments skipped: no AVX2 support on this machine\n");
    if ((which == "avx2" || which == "all") && avx2_supported()) {  // explicit AVX2 vs the Phase 7 compiler-generated SSE2 kernel, same tiles
        std::vector<Candidate> c;
        c.push_back(reference());
        c.push_back(blocked(GemmTiles{}, "phase7 blocked"));
        c.push_back(avx2_candidate(GemmTiles{}));
        for (u32 bm : {1u, 2u, 3u, 4u, 5u, 6u, 8u})
            for (u32 nr : {8u, 16u}) c.push_back(avx2_candidate(GemmTiles{bm, 128, 512, nr}));
        for (u32 bn : {64u, 256u, 512u})
            for (u32 bk : {128u, 256u, 512u}) c.push_back(avx2_candidate(GemmTiles{3, bn, bk, 16}));
        for (u32 bn : {64u, 256u})
            for (u32 bk : {256u, 512u}) c.push_back(avx2_candidate(GemmTiles{6, bn, bk, 16}));
        const std::string path = csv("phase8_avx2_tiles.csv");
        rc |= run_candidates(c, rounds, "avx2 vs phase7 blocked (tile sweep)", path.empty() ? nullptr : path.c_str());
    }
    if (which.rfind("phase12", 0) == 0) {  // not part of "all"; candidate 0 (the current AVX2 default) is the baseline
        if (!fma_supported()) { std::printf("phase12 experiments need AVX2 and FMA\n"); return 1; }
        std::vector<Candidate> c;
        c.push_back(avx2_candidate(GemmTiles{}));
        if (which == "phase12-tiles") {
            for (const GemmTiles& t : {GemmTiles{3, 128, 512, 8}, GemmTiles{4, 128, 512, 16}, GemmTiles{5, 128, 512, 16}, GemmTiles{6, 128, 512, 8}, GemmTiles{6, 128, 512, 16}, GemmTiles{7, 128, 512, 16}, GemmTiles{8, 128, 512, 16},
                                       GemmTiles{6, 64, 512, 16}, GemmTiles{6, 256, 512, 16}, GemmTiles{6, 128, 256, 16}, GemmTiles{6, 256, 256, 16}, GemmTiles{6, 512, 256, 16}, GemmTiles{6, 1024, 256, 16}}) c.push_back(avx2_candidate(t));
        } else {
            const GemmTiles s{6, 128, 256, 16};
            c.push_back(avx2_candidate(s));
            for (GemmBackend g : {GemmBackend::Avx2Fma, GemmBackend::Avx2Packed, GemmBackend::Avx2PackedFma}) {
                c.push_back(variant(g, GemmTiles{}));
                c.push_back(variant(g, GemmTiles{4, 128, 256, 16}));
                c.push_back(variant(g, s));
            }
            c.push_back(group_major(false, s));
            c.push_back(group_major(true, s));
        }
        rc |= run_candidates(c, rounds, which.c_str(), nullptr, json_out.c_str());
    }
    if (which == "packing" || which == "all") {
        std::vector<Candidate> c;
        c.push_back(reference());
        for (const GemmTiles& t : {GemmTiles{3, 128, 512, 16}, GemmTiles{3, 64, 512, 16}, GemmTiles{4, 128, 128, 16}, GemmTiles{2, 64, 128, 8}, GemmTiles{4, 1024, 64, 0}}) {
            c.push_back(blocked(t));
            c.push_back(packed(t));
        }
        const std::string path = csv("phase7_packing.csv");
        rc |= run_candidates(c, rounds, "weight packing", path.empty() ? nullptr : path.c_str());
    }
    return rc;
}
