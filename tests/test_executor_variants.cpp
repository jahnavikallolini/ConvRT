// Phase 12: the AVX2 GEMM variants in the whole network. argv: model.cvrt, reference dir, real-images dir (as test_executor).
//   Avx2Packed      every nonconstant tensor bit-identical to the existing Avx2Blocked stack
//   Avx2(Packed)Fma compared with the same stack using the tolerances test_executor already applies against PyTorch (1e-4 for intermediate tensors, 1e-3 for
//                   the logits); the logits are also compared with PyTorch itself. Those tolerances were set in Phase 4, before FMA existed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "model/loader.h"
#include "npy_reader.h"
#include "runtime/cpu_features.h"
#include "runtime/executor.h"
#include "runtime/model_bridge.h"

using namespace convrt::runtime;
namespace cm = convrt::model;
using Vec = std::vector<float>;

namespace convrt::runtime {
struct ExecutorInspector {
    static TensorView view(const Executor& e, u32 id) { return id < e.views_.size() ? e.views_[id] : TensorView{}; }
    static const float* packed(const Executor& e) { return e.packed_.data() + e.packed_base_; }
    static const float* workspace(const Executor& e) { return e.workspace_.data(); }
    static std::uint64_t packed_offset(const Executor& e, std::size_t i) { return e.packed_offset_[i]; }
};
}  // namespace convrt::runtime

static int g_checks = 0, g_failures = 0;
#define CHECK(cond)                                               \
    do {                                                          \
        ++g_checks;                                               \
        if (!(cond)) {                                            \
            ++g_failures;                                         \
            std::printf("  FAIL line %d: %s\n", __LINE__, #cond); \
        }                                                         \
    } while (0)

static cm::LoadResult g_load;
static const cm::Model& model() { return *g_load.model; }
static Shape input_shape() { Shape s; make_shape({1, 3, 224, 224}, s); return s; }
static TensorView view_of(const Vec& v) { TensorView t; make_view(v.data(), input_shape(), t); return t; }
static std::size_t argmax(const float* p) { return static_cast<std::size_t>(std::max_element(p, p + 1000) - p); }
static double max_abs(const float* a, const float* b, u64 n) {
    double m = 0;
    for (u64 i = 0; i < n; ++i) { const double d = std::fabs(static_cast<double>(a[i]) - b[i]); m = std::max(m, std::isnan(d) ? INFINITY : d); }
    return m;
}
struct Case { std::string name; Vec input, logits; };

struct Cfg { const char* name; ConvBackend conv; GemmBackend gemm; GemmTiles tiles; u32 bn, bk; };
static Status create(const Cfg& c, Executor& e) {
    ExecutorOptions o;
    o.conv = c.conv; o.gemm = c.gemm; o.tiles = c.tiles; o.panel_bn = c.bn; o.panel_bk = c.bk;
    if (c.conv == ConvBackend::Im2Col) o.im2col = Im2ColKernel::Optimised;
    return Executor::create(model(), e, o);
}
constexpr ConvBackend F = ConvBackend::FusedIm2ColGemm, I = ConvBackend::Im2Col;
static const Cfg kReference = {"fused avx2 3x16 (Phase 11)", F, GemmBackend::Avx2Blocked, {}, 0, 0};
static const Cfg kCfgs[] = {
    {"fused avx2 6x16", F, GemmBackend::Avx2Blocked, {6, 128, 512, 16}, 0, 0},
    {"fused packed 6x16", F, GemmBackend::Avx2Packed, {6, 128, 512, 16}, 0, 0},
    {"fused packed 4x8 100x37", F, GemmBackend::Avx2Packed, {4, 128, 512, 8}, 100, 37},
    {"im2col packed 3x16", I, GemmBackend::Avx2Packed, {}, 0, 0},
    {"fused fma 6x16", F, GemmBackend::Avx2Fma, {6, 128, 512, 16}, 0, 0},
    {"im2col fma 3x16", I, GemmBackend::Avx2Fma, {}, 0, 0},
    {"fused packed fma 6x16", F, GemmBackend::Avx2PackedFma, {6, 128, 512, 16}, 0, 0},
    {"im2col packed fma 6x16", I, GemmBackend::Avx2PackedFma, {6, 128, 512, 16}, 0, 0},
};

static void test_network(const std::vector<Case>& cases) {
    Executor ref;
    CHECK(create(kReference, ref).ok());
    Executor ex[std::size(kCfgs)];
    for (std::size_t i = 0; i < std::size(kCfgs); ++i) CHECK(create(kCfgs[i], ex[i]).ok() && ex[i].fma_active() == (gemm_wants_fma(kCfgs[i].gemm) && fma_supported()));
    double worst_mid = 0, worst_logit = 0, worst_norm = 0, worst_rel = 0, worst_rel_logit = 0, worst_torch = 0, worst_torch_ref = 0;
    u64 elements = 0, changed = 0, outside = 0;
    int top1 = 0;
    for (const Case& c : cases) {
        TensorView r;
        CHECK(ref.run(view_of(c.input), r).ok());
        const std::size_t best = argmax(c.logits.data());
        CHECK(argmax(r.data) == best);
        worst_torch_ref = std::max(worst_torch_ref, max_abs(r.data, c.logits.data(), 1000));
        const Executor* fma_ref = nullptr;
        for (std::size_t i = 0; i < std::size(kCfgs); ++i) {
            TensorView o;
            CHECK(ex[i].run(view_of(c.input), o).ok());
            const bool fma = ex[i].fma_active();
            const Executor& want = fma && fma_ref ? *fma_ref : ref;
            int tensors = 0, identical = 0;
            for (const cm::TensorInfo& t : model().tensors()) {
                if (t.kind == cm::TensorKind::Constant || t.kind == cm::TensorKind::GraphInput) continue;
                const TensorView a = ExecutorInspector::view(ex[i], t.id), b = ExecutorInspector::view(want, t.id);
                ++tensors;
                if (a.data == nullptr || b.data == nullptr || a.count != b.count) { CHECK(false); continue; }
                identical += std::memcmp(a.data, b.data, a.count * sizeof(float)) == 0;
                if (!fma || fma_ref) continue;
                const bool logits = t.kind == cm::TensorKind::GraphOutput;  // first FMA stack: measure it against the non-FMA reference
                const double tol = logits ? 1e-3 : 1e-4;
                double m = 0, scale = 0;
                for (u64 k = 0; k < a.count; ++k) {
                    const double d = std::fabs(static_cast<double>(a.data[k]) - b.data[k]), v = std::fabs(static_cast<double>(b.data[k]));
                    ++elements;
                    changed += d != 0;
                    outside += !(d < tol);  // also counts NaN
                    m = std::max(m, d);
                    scale = std::max(scale, v);
                    if (v > 1e-2) (logits ? worst_rel_logit : worst_rel) = std::max(logits ? worst_rel_logit : worst_rel, d / v);  // relative error is meaningless next to a cancelled zero
                }
                (logits ? worst_logit : worst_mid) = std::max(logits ? worst_logit : worst_mid, m);
                worst_norm = std::max(worst_norm, m / scale);
            }
            CHECK(tensors == 49);
            if (!fma || fma_ref) CHECK(identical == 49);  // non-FMA stacks equal the reference; all FMA stacks equal the first one, whatever the tile, panel or packing
            if (fma) {
                if (!fma_ref) fma_ref = &ex[i];
                worst_torch = std::max(worst_torch, max_abs(o.data, c.logits.data(), 1000));
            }
            CHECK(argmax(o.data) == best && max_abs(o.data, c.logits.data(), 1000) < 1e-3);
        }
        if (fma_ref) top1 += argmax(ExecutorInspector::view(*fma_ref, 91).data) == best;
    }
    CHECK(outside == 0);
    std::printf("  %zu inputs, %zu stacks: non-FMA stacks bit-identical to the Phase 11 stack in all 49 tensors; FMA stacks bit-identical to each other\n", cases.size(), std::size(kCfgs));
    if (fma_supported())
        std::printf("  FMA vs non-FMA, 49 tensors: %.1f%% of %llu elements differ, %llu outside tolerance; max abs %.3e (intermediate) %.3e (logits); max rel (|ref|>1e-2) %.3e (intermediate) %.3e (logits);"
                    " max abs / tensor max %.3e\n  logits vs PyTorch max abs: FMA %.3e, non-FMA %.3e; top-1 agreement %d/%zu\n",
                    100.0 * static_cast<double>(changed) / static_cast<double>(elements), static_cast<unsigned long long>(elements), static_cast<unsigned long long>(outside), worst_mid, worst_logit, worst_rel,
                    worst_rel_logit, worst_norm, worst_torch, worst_torch_ref, top1, cases.size());
}

static void test_lifecycle(const Vec& input, const Vec& input2) {
    for (const Cfg& c : {kCfgs[1], kCfgs[4], kCfgs[6], kCfgs[7]}) {
        const bool packed = gemm_is_packed(c.gemm);
        Executor ex;
        CHECK(create(c, ex).ok());
        // memory: ceil(M/bm)*bm*K floats per Conv, rounded up to 16, plus 15 floats of alignment slack; every matrix starts on a cache line
        std::uint64_t want = packed ? 15 : 0;
        for (const cm::NodeInfo& nd : model().nodes()) {
            if (nd.op != cm::OpType::Conv || !packed) continue;
            const Shape w = shape_of_tensor(model().tensors()[nd.inputs[1]]);
            want += (u64{(w.dims[0] + c.tiles.bm - 1) / c.tiles.bm * c.tiles.bm} * w.dims[1] * w.dims[2] * w.dims[3] + 15) / 16 * 16;
            CHECK(reinterpret_cast<std::uintptr_t>(ExecutorInspector::packed(ex) + ExecutorInspector::packed_offset(ex, nd.index)) % 64 == 0);
        }
        CHECK(ex.packed_weight_bytes() == want * 4 && (ex.packing_nanoseconds() > 0) == packed);
        TensorView o;
        CHECK(ex.run(view_of(input), o).ok());
        const Vec first(o.data, o.data + o.count);
        CHECK(ex.run(view_of(input2), o).ok() && std::memcmp(first.data(), o.data, 4000) != 0);
        const float *pk = ExecutorInspector::packed(ex), *ws = ExecutorInspector::workspace(ex);
        Executor moved = std::move(ex);
        CHECK(!ex.valid() && !ex.fma_active() && ex.packed_weight_bytes() == 0 && !ex.run(view_of(input), o).ok() && o.data == nullptr);
        CHECK(moved.gemm_backend() == c.gemm && ExecutorInspector::packed(moved) == pk && ExecutorInspector::workspace(moved) == ws && moved.packed_weight_bytes() == want * 4);
        CHECK(moved.enable_profiling(true).ok() && moved.run(view_of(input), o).ok() && std::memcmp(first.data(), o.data, 4000) == 0);
        for (const cm::NodeInfo& nd : model().nodes()) CHECK((moved.node_gemm_nanoseconds()[nd.index] > 0) == (nd.op == cm::OpType::Conv));
        {
            ScopedAvx2Disable off;  // no AVX2 at all: creation and existing executors are refused, nothing is replaced or returned
            CHECK(moved.run(view_of(input), o).code == StatusCode::Unsupported && o.data == nullptr);
            CHECK(create(c, moved).code == StatusCode::Unsupported && moved.valid() && !moved.fma_active());
        }
        if (gemm_wants_fma(c.gemm)) {  // AVX2 without FMA: a safe kernel runs, visibly, with the non-FMA result
            ScopedFmaDisable off;
            Executor plain;
            Cfg p = kReference;
            CHECK(create(p, plain).ok());
            TensorView q;
            CHECK(!moved.fma_active() && moved.run(view_of(input), o).ok() && plain.run(view_of(input), q).ok() && std::memcmp(o.data, q.data, 4000) == 0);
        }
        CHECK(moved.run(view_of(input), o).ok() && std::memcmp(first.data(), o.data, 4000) == 0);
        // rejected options leave the target alone
        for (int bad = 0; bad < 4; ++bad) {
            Cfg b = c;
            if (bad == 0) b.conv = ConvBackend::Direct;
            if (bad == 0) b.bn = b.bk = 0;
            if (bad == 1) b.tiles.nr = 0;
            if (bad == 2) b.tiles.bm = 9;
            if (bad == 3) { b.conv = I; b.bn = 64; }
            CHECK(create(b, moved).code == StatusCode::InvalidParameter && moved.valid());
        }
    }
    const ExecutorOptions d;
    CHECK(d.conv == ConvBackend::Direct && d.gemm == GemmBackend::RowAxpy && d.tiles.bm == 3 && d.tiles.bn == 128 && d.tiles.bk == 512 && d.tiles.nr == 16);  // defaults unchanged
}

int main(int argc, char** argv) {
    if (argc < 4) { std::printf("usage: test_executor_variants <resnet18.cvrt> <reference-dir> <real-images-dir>\n"); return 2; }
    if (!avx2_supported()) { std::printf("SKIPPED: no AVX2 on this machine\n"); return 0; }
    g_load = cm::load_model(argv[1]);
    if (!g_load.ok()) { std::printf("cannot load the model\n"); return 2; }
    std::vector<Case> cases;
    auto load = [&](const std::string& in, const std::string& lg) {
        Npy a, b;
        const bool ok = read_npy(in, a) && read_npy(lg, b) && a.data.size() == 150528 && b.data.size() == 1000;
        CHECK(ok);
        if (ok) cases.push_back({in, a.data, b.data});
    };
    const std::string ref = argv[2], img = argv[3];
    for (int s = 0; s < 3; ++s) load(ref + "/input_" + std::to_string(s) + ".npy", ref + "/ref_" + std::to_string(s) + "/logits.npy");
    for (int i = 0; i < 10; ++i) load(img + "/input_0" + std::to_string(i) + ".npy", img + "/logits_0" + std::to_string(i) + ".npy");
    if (cases.size() == 13) { test_network(cases); test_lifecycle(cases[0].input, cases[1].input); }
    std::printf("\n%d checks, %d failures (FMA %s)\n", g_checks, g_failures, fma_supported() ? "TESTED" : "NOT TESTED");
    return g_failures == 0 ? 0 : 1;
}
