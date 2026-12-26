// MaxPool micro-experiments for Phase 10 (see docs/PHASE10.md): the isolated operator on the official ResNet-18 shape.
// Candidates live only in this file until one is promoted into the runtime; the original maxpool() is the reference and
// every candidate is compared with it bit for bit before it is timed. Rounds are interleaved (round r runs every
// candidate once, in rotating order) so slow drift of the machine hits all candidates alike. Not run by CTest.
//
//   convrt_maxpool_bench --model resnet18.cvrt --rounds 300 --output report.json
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <variant>
#include <vector>

#include "benchmark_support.h"
#include "model/loader.h"
#include "runtime/cpu_features.h"
#include "runtime/model_bridge.h"
#include "runtime/operators/maxpool_kernels.h"
#include "runtime/operators/operators.h"
#include "platform/env_probe.h"

namespace cb = convrt::bench;
namespace cm = convrt::model;
using namespace convrt::runtime;
using Clock = std::chrono::steady_clock;
using i64 = std::int64_t;

namespace {

struct Geo {
    i64 planes, H, W, Hout, Wout;
    cm::MaxPoolAttrs a;
};

inline float pick(float v, float best) { return v > best ? v : best; }
inline i64 ceil_div(i64 n, i64 d) { return n >= 0 ? (n + d - 1) / d : -((-n) / d); }  // d > 0
inline i64 clampi(i64 v, i64 lo, i64 hi) { return v < lo ? lo : (v > hi ? hi : v); }

// ---- candidate B: clip the window to the image once per output (no per-tap bounds test), division only on borders
void cand_clipped(const float* x, float* y, const Geo& g) {
    const cm::MaxPoolAttrs& a = g.a;
    for (i64 p = 0; p < g.planes; ++p) {
        const float* in = x + p * g.H * g.W;
        float* out = y + p * g.Hout * g.Wout;
        for (i64 oh = 0; oh < g.Hout; ++oh) {
            const i64 ih0 = oh * a.stride_h - a.pad_top;
            const i64 khl = clampi(ceil_div(-ih0, a.dil_h), 0, a.kh);
            const i64 khh = clampi((g.H - 1 - ih0 >= 0 ? (g.H - 1 - ih0) / a.dil_h + 1 : 0), khl, a.kh);
            for (i64 ow = 0; ow < g.Wout; ++ow) {
                const i64 iw0 = ow * a.stride_w - a.pad_left;
                const i64 kwl = clampi(ceil_div(-iw0, a.dil_w), 0, a.kw);
                const i64 kwh = clampi((g.W - 1 - iw0 >= 0 ? (g.W - 1 - iw0) / a.dil_w + 1 : 0), kwl, a.kw);
                float best = -std::numeric_limits<float>::infinity();
                for (i64 kh = khl; kh < khh; ++kh) {
                    const float* row = in + (ih0 + kh * a.dil_h) * g.W + iw0;
                    for (i64 kw = kwl; kw < kwh; ++kw) best = pick(row[kw * a.dil_w], best);
                }
                out[oh * g.Wout + ow] = best;
            }
        }
    }
}

// ---- candidate C: row-wise accumulation. The output row is the accumulator; for each valid (kh, kw) one contiguous pass
// over the output columns whose source column lies in the image. Per output the taps are still visited in (kh, kw) order.
void cand_rowacc(const float* x, float* y, const Geo& g) {
    const cm::MaxPoolAttrs& a = g.a;
    const float ninf = -std::numeric_limits<float>::infinity();
    for (i64 p = 0; p < g.planes; ++p) {
        const float* in = x + p * g.H * g.W;
        float* out = y + p * g.Hout * g.Wout;
        for (i64 oh = 0; oh < g.Hout; ++oh) {
            float* o = out + oh * g.Wout;
            for (i64 ow = 0; ow < g.Wout; ++ow) o[ow] = ninf;
            const i64 ih0 = oh * a.stride_h - a.pad_top;
            for (i64 kh = 0; kh < a.kh; ++kh) {
                const i64 ih = ih0 + kh * a.dil_h;
                if (ih < 0 || ih >= g.H) continue;
                const float* row = in + ih * g.W;
                for (i64 kw = 0; kw < a.kw; ++kw) {
                    const i64 off = kw * a.dil_w - a.pad_left;  // source column = ow * stride + off
                    const i64 lo = clampi(ceil_div(-off, a.stride_w), 0, g.Wout);
                    const i64 hi = clampi((g.W - 1 - off >= 0 ? (g.W - 1 - off) / a.stride_w + 1 : 0), lo, g.Wout);
                    const float* s = row + off;
                    if (a.stride_w == 1) {
                        for (i64 ow = lo; ow < hi; ++ow) o[ow] = pick(s[ow], o[ow]);
                    } else {
                        for (i64 ow = lo; ow < hi; ++ow) o[ow] = pick(s[ow * a.stride_w], o[ow]);
                    }
                }
            }
        }
    }
}

// ---- candidate D: interior/border split with branch-free interior. Border columns use the clipped form.
void cand_split(const float* x, float* y, const Geo& g) {
    const cm::MaxPoolAttrs& a = g.a;
    // columns whose whole (dilated) window lies inside the image: iw0 >= 0 and iw0 + (kw-1)*dil <= W-1
    const i64 span = static_cast<i64>(a.kw - 1) * a.dil_w;
    const i64 int_lo = clampi(ceil_div(a.pad_left, a.stride_w), 0, g.Wout);
    const i64 int_hi = clampi(g.W - 1 - span + a.pad_left >= 0 ? (g.W - 1 - span + a.pad_left) / a.stride_w + 1 : 0, int_lo, g.Wout);
    for (i64 p = 0; p < g.planes; ++p) {
        const float* in = x + p * g.H * g.W;
        float* out = y + p * g.Hout * g.Wout;
        for (i64 oh = 0; oh < g.Hout; ++oh) {
            const i64 ih0 = oh * a.stride_h - a.pad_top;
            const i64 khl = clampi(ceil_div(-ih0, a.dil_h), 0, a.kh);
            const i64 khh = clampi((g.H - 1 - ih0 >= 0 ? (g.H - 1 - ih0) / a.dil_h + 1 : 0), khl, a.kh);
            float* o = out + oh * g.Wout;
            auto border = [&](i64 ow) {
                const i64 iw0 = ow * a.stride_w - a.pad_left;
                float best = -std::numeric_limits<float>::infinity();
                for (i64 kh = khl; kh < khh; ++kh) {
                    const float* row = in + (ih0 + kh * a.dil_h) * g.W;
                    for (i64 kw = 0; kw < a.kw; ++kw) {
                        const i64 iw = iw0 + kw * a.dil_w;
                        if (iw >= 0 && iw < g.W) best = pick(row[iw], best);
                    }
                }
                o[ow] = best;
            };
            for (i64 ow = 0; ow < int_lo; ++ow) border(ow);
            for (i64 ow = int_lo; ow < int_hi; ++ow) {
                const i64 iw0 = ow * a.stride_w - a.pad_left;
                float best = -std::numeric_limits<float>::infinity();
                for (i64 kh = khl; kh < khh; ++kh) {
                    const float* row = in + (ih0 + kh * a.dil_h) * g.W + iw0;
                    for (i64 kw = 0; kw < a.kw; ++kw) best = pick(row[kw * a.dil_w], best);
                }
                o[ow] = best;
            }
            for (i64 ow = int_hi; ow < g.Wout; ++ow) border(ow);
        }
    }
}


// ---- candidate E: row accumulation with all kw taps of one input row fused into a single pass (kw == 3 only, else candidate C)
void cand_fused3(const float* x, float* y, const Geo& g) {
    const cm::MaxPoolAttrs& a = g.a;
    if (a.kw != 3) { cand_rowacc(x, y, g); return; }
    const float ninf = -std::numeric_limits<float>::infinity();
    const i64 sw = a.stride_w, d = a.dil_w;
    // columns for which all three taps are inside the image
    const i64 int_lo = clampi(ceil_div(a.pad_left, sw), 0, g.Wout);
    const i64 int_hi = clampi(g.W - 1 - 2 * d + a.pad_left >= 0 ? (g.W - 1 - 2 * d + a.pad_left) / sw + 1 : 0, int_lo, g.Wout);
    for (i64 p = 0; p < g.planes; ++p) {
        const float* in = x + p * g.H * g.W;
        float* out = y + p * g.Hout * g.Wout;
        for (i64 oh = 0; oh < g.Hout; ++oh) {
            float* o = out + oh * g.Wout;
            for (i64 ow = 0; ow < g.Wout; ++ow) o[ow] = ninf;
            const i64 ih0 = oh * a.stride_h - a.pad_top;
            for (i64 kh = 0; kh < a.kh; ++kh) {
                const i64 ih = ih0 + kh * a.dil_h;
                if (ih < 0 || ih >= g.H) continue;
                const float* row = in + ih * g.W;
                auto edge = [&](i64 ow) {
                    float v = o[ow];
                    for (i64 kw = 0; kw < 3; ++kw) {
                        const i64 iw = ow * sw - a.pad_left + kw * d;
                        if (iw >= 0 && iw < g.W) v = pick(row[iw], v);
                    }
                    o[ow] = v;
                };
                for (i64 ow = 0; ow < int_lo; ++ow) edge(ow);
                const float* s = row - a.pad_left;
                for (i64 ow = int_lo; ow < int_hi; ++ow) {
                    float v = o[ow];
                    v = pick(s[ow * sw], v);
                    v = pick(s[ow * sw + d], v);
                    v = pick(s[ow * sw + 2 * d], v);
                    o[ow] = v;
                }
                for (i64 ow = int_hi; ow < g.Wout; ++ow) edge(ow);
            }
        }
    }
}

struct Cand {
    std::string name;
    std::function<void(const float*, float*, const Geo&)> fn;
    std::vector<double> ms;
};

void reference(const float* x, float* y, const Geo& g, const cm::MaxPoolAttrs& a, const Shape& xs, const Shape& ys) {
    TensorView xv;
    MutableTensorView yv;
    make_view(x, xs, xv);
    make_view(y, ys, yv);
    const Status st = maxpool(xv, a, yv);
    if (!st.ok()) { std::fprintf(stderr, "reference failed: %s\n", st.what()); std::exit(1); }
    (void)g;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path = "artifacts/model/resnet18.cvrt", out_path;
    int rounds = 300, warmup = 20, channels = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        if (s == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (s == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
        else if (s == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (s == "--channels" && i + 1 < argc) channels = std::atoi(argv[++i]);  // working-set experiment: fewer channels than the model's 64
        else if (s == "--output" && i + 1 < argc) out_path = argv[++i];
        else { std::fprintf(stderr, "usage: convrt_maxpool_bench [--model path] [--rounds N] [--warmup N] [--channels N] [--output report.json]\n"); return 2; }
    }
    if (rounds < 1 || warmup < 0) return 2;
    cm::LoadResult loaded = cm::load_model(model_path);
    if (!loaded.ok()) { std::fprintf(stderr, "model load failed: %s\n", loaded.error.message.c_str()); return 1; }
    // the official MaxPool node: attributes and shapes come from the model, not from assumptions
    const cm::NodeInfo* node = nullptr;
    int n_pool = 0;
    for (const cm::NodeInfo& nd : loaded.model->nodes())
        if (nd.op == cm::OpType::MaxPool) { node = &nd; ++n_pool; }
    if (n_pool != 1) { std::fprintf(stderr, "expected exactly one MaxPool node, found %d\n", n_pool); return 1; }
    const cm::MaxPoolAttrs a = std::get<cm::MaxPoolAttrs>(node->attrs);
    Shape xs = shape_of_tensor(loaded.model->tensors()[node->inputs[0]]);
    if (channels > 0) xs.dims[1] = static_cast<u32>(channels);
    Shape ys;
    if (!maxpool_output_shape(xs, a, ys).ok()) return 1;
    u64 xc = 0, yc = 0;
    element_count(xs, xc);
    element_count(ys, yc);
    Geo g{static_cast<i64>(xs.dims[0]) * xs.dims[1], xs.dims[2], xs.dims[3], ys.dims[2], ys.dims[3], a};

    // realistic input: ReLU of normal-ish data (the real MaxPool input is the stem ReLU output: non-negative, about half zeros)
    std::vector<float> x = cb::make_input(xc, 7);
    for (float& v : x) v = v > 0.0f ? v : 0.0f;
    std::vector<float> ref(yc), got(yc);
    reference(x.data(), ref.data(), g, a, xs, ys);

    std::vector<Cand> cands;
    cands.push_back({"reference (Phase 1 maxpool)", [&](const float* in, float* out, const Geo& gg) { reference(in, out, gg, a, xs, ys); }, {}});
    cands.push_back({"B clipped window", cand_clipped, {}});
    cands.push_back({"C row accumulate", cand_rowacc, {}});
    cands.push_back({"D interior/border split", cand_split, {}});
    cands.push_back({"E row accumulate, kw taps fused (kw=3)", cand_fused3, {}});
    cands.push_back({"runtime optimised (maxpool_optimised)", [&](const float* in, float* out, const Geo&) {
        TensorView xv; MutableTensorView yv;
        make_view(in, xs, xv); make_view(out, ys, yv);
        if (!maxpool_optimised(xv, a, yv).ok()) std::exit(1);
    }, {}});
    if (avx2_supported()) cands.push_back({"runtime avx2 (maxpool_avx2)", [&](const float* in, float* out, const Geo&) {
        TensorView xv; MutableTensorView yv;
        make_view(in, xs, xv); make_view(out, ys, yv);
        if (!maxpool_avx2(xv, a, yv).ok()) std::exit(1);
    }, {}});

    for (Cand& c : cands) {
        std::fill(got.begin(), got.end(), 12345.0f);
        c.fn(x.data(), got.data(), g);
        if (std::memcmp(got.data(), ref.data(), yc * 4) != 0) { std::fprintf(stderr, "candidate '%s' differs from the reference\n", c.name.c_str()); return 1; }
    }
    const std::string checksum = cb::fnv1a64_hex(ref.data(), yc);
    for (int w = 0; w < warmup; ++w) for (Cand& c : cands) c.fn(x.data(), got.data(), g);
    const std::size_t nc = cands.size();
    for (int r = 0; r < rounds; ++r)
        for (std::size_t k = 0; k < nc; ++k) {
            Cand& c = cands[(static_cast<std::size_t>(r) + k) % nc];
            const auto t0 = Clock::now();
            c.fn(x.data(), got.data(), g);
            const auto t1 = Clock::now();
            c.ms.resize(static_cast<std::size_t>(r) + 1);
            c.ms[static_cast<std::size_t>(r)] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }

    // nominal traffic: every input element counted once (the windows overlap, but each element is fetched from memory at least once)
    const double in_bytes = static_cast<double>(xc) * 4, out_bytes = static_cast<double>(yc) * 4;
    std::printf("MaxPool %ux%u s%dx%d p%d,%d,%d,%d d%dx%d on [%u,%u,%u,%u] -> [%u,%u,%u,%u]; %llu outputs, %llu taps/output max\n", a.kh, a.kw, a.stride_h, a.stride_w, a.pad_top, a.pad_left,
                a.pad_bottom, a.pad_right, a.dil_h, a.dil_w, xs.dims[0], xs.dims[1], xs.dims[2], xs.dims[3], ys.dims[0], ys.dims[1], ys.dims[2], ys.dims[3],
                static_cast<unsigned long long>(yc), static_cast<unsigned long long>(a.kh * a.kw));
    std::printf("nominal bytes: read %.0f (%.2f MiB) written %.0f (%.2f MiB); %d rounds, interleaved; output checksum %s\n\n", in_bytes, in_bytes / 1048576, out_bytes, out_bytes / 1048576, rounds, checksum.c_str());
    std::printf("%-40s %9s %9s %9s %9s %9s %10s %8s | %s\n", "candidate", "mean", "median", "min", "p90", "stddev", "ns/output", "GB/s", "paired speedup vs reference (median [min..max])");
    cb::JsonWriter j;
    j.begin_object();
    j.field("schema", "convrt-maxpool-isolated-1");
    j.field("timestamp_utc", cb::utc_timestamp());
    const convrt::platform::EnvInfo env = convrt::platform::probe_environment();
    j.field("cpu", env.cpu_name);
    j.field("compiler", env.compiler);
    j.field("avx2_usable", env.avx2_usable());
    j.field("rounds", rounds);
    j.field("channels", xs.dims[1]);
    j.field("warmup_calls", warmup);
    j.field("input_kind", "ReLU of deterministic pseudo-random data (seed 7); warm cache (input 3.06 MiB and output 0.77 MiB are re-read every call)");
    j.field("output_checksum_fnv1a64", checksum);
    j.key("operator");
    j.begin_object();
    j.field("kernel_h", a.kh); j.field("kernel_w", a.kw); j.field("stride_h", a.stride_h); j.field("stride_w", a.stride_w);
    j.field("pad_top", a.pad_top); j.field("pad_left", a.pad_left); j.field("pad_bottom", a.pad_bottom); j.field("pad_right", a.pad_right);
    j.field("dil_h", a.dil_h); j.field("dil_w", a.dil_w); j.field("ceil_mode", a.ceil_mode);
    j.field("input_elements", xc); j.field("output_elements", yc);
    j.field("nominal_bytes_read", static_cast<std::uint64_t>(in_bytes)); j.field("nominal_bytes_written", static_cast<std::uint64_t>(out_bytes));
    j.end_object();
    j.key("candidates");
    j.begin_array();
    for (Cand& c : cands) {
        cb::Stats s;
        std::string err;
        cb::compute_stats(c.ms, s, err);
        std::vector<double> ratios;
        for (int r = 0; r < rounds; ++r) ratios.push_back(cands[0].ms[static_cast<std::size_t>(r)] / c.ms[static_cast<std::size_t>(r)]);
        std::sort(ratios.begin(), ratios.end());
        const double med = ratios.size() % 2 ? ratios[ratios.size() / 2] : 0.5 * (ratios[ratios.size() / 2 - 1] + ratios[ratios.size() / 2]);
        const double nsout = s.median * 1e6 / static_cast<double>(yc);
        const double gbs = (in_bytes + out_bytes) / (s.median * 1e-3) / 1e9;
        std::printf("%-40s %9.4f %9.4f %9.4f %9.4f %9.4f %10.2f %8.2f | %.3fx [%.3f..%.3f]\n", c.name.c_str(), s.mean, s.median, s.min, s.p90, s.stddev, nsout, gbs, med, ratios.front(), ratios.back());
        j.begin_object();
        j.field("name", c.name);
        j.field("mean_ms", s.mean); j.field("median_ms", s.median); j.field("min_ms", s.min); j.field("p90_ms", s.p90); j.field("p95_ms", s.p95); j.field("stddev_ms", s.stddev);
        j.field("ns_per_output_median", nsout);
        j.field("effective_nominal_gb_per_s_median", gbs);
        j.field("paired_speedup_vs_reference_median", med);
        j.field("paired_speedup_min", ratios.front());
        j.field("paired_speedup_max", ratios.back());
        j.key("samples_ms");
        j.begin_array();
        for (double v : c.ms) j.value(v);
        j.end_array();
        j.end_object();
    }
    j.end_array();
    j.end_object();
    if (!out_path.empty()) {
        std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
        f << j.str() << "\n";
        if (!f) return 1;
        std::printf("\nreport written to %s\n", out_path.c_str());
    }
    return 0;
}
