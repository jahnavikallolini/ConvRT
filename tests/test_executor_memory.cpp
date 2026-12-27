// Phase 13: Executor with MemoryStrategy::Planned against MemoryStrategy::Separate. argv: model.cvrt, reference dir, real-images dir.
// A reused arena is overwritten during a run, so tensors cannot be compared afterwards. The test steps through the nodes instead (step_through) and
// compares each tensor with the separate-buffer executor when it is written AND every time it is read, and checks that a node changes no byte of the
// arena outside its own output.
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

#include "model/loader.h"
#include "npy_reader.h"
#include "runtime/cpu_features.h"
#include "runtime/executor.h"

using namespace convrt::runtime;
namespace cm = convrt::model;
using Vec = std::vector<float>;

namespace convrt::runtime {
struct ExecutorInspector {
    static TensorView view(const Executor& e, u32 id) { return e.views_[id]; }
    static void set_view(Executor& e, u32 id, const TensorView& v) { e.views_[id] = v; }
    static cm::AlignedBuffer& arena(Executor& e) { return e.arena_; }
    static MemoryPlan& plan(Executor& e) { return e.plan_; }
    static Shape& shape(Executor& e, u32 id) { return e.shapes_[id]; }
    static bool no_separate_buffers(const Executor& e) { return std::all_of(e.storage_.begin(), e.storage_.end(), [](const auto& b) { return b.empty(); }); }
    static const float* workspace(const Executor& e) { return e.workspace_.data(); }
    static u64 workspace_size(const Executor& e) { return e.workspace_.size(); }
    static Status execute(Executor& e, const cm::NodeInfo& nd) { return e.execute_node(nd); }
};
}  // namespace convrt::runtime
using In = ExecutorInspector;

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
static TensorView view_of(const Vec& v) { Shape s; make_shape({1, 3, 224, 224}, s); TensorView t; make_view(v.data(), s, t); return t; }
static bool same(const TensorView& a, const TensorView& b) { return a.data && b.data && a.shape == b.shape && a.count == b.count && std::memcmp(a.data, b.data, a.count * sizeof(float)) == 0; }
struct Case { std::string name; Vec input, logits; };

struct Cfg { const char* name; const char* part; ConvBackend conv; GemmBackend gemm; GemmTiles tiles; bool avx2; MaxPoolKernel pool = MaxPoolKernel::Reference; Im2ColKernel im2col = Im2ColKernel::Reference; };
constexpr ConvBackend D = ConvBackend::Direct, I = ConvBackend::Im2Col, F = ConvBackend::FusedIm2ColGemm;
constexpr GemmTiles T6{6, 128, 512, 16};
constexpr Im2ColKernel O = Im2ColKernel::Optimised;
constexpr MaxPoolKernel MR = MaxPoolKernel::Reference;
// Every convolution/GEMM combination Executor::create() accepts: test_matrix_is_complete() checks this list against it.
static const Cfg kCfgs[] = {
    {"direct", "direct", D, GemmBackend::RowAxpy, {}, false},
    {"im2col rowaxpy", "scalar", I, GemmBackend::RowAxpy, {}, false},
    {"im2col blocked", "scalar", I, GemmBackend::Blocked, {}, false, MaxPoolKernel::Optimised},
    {"im2col packed", "scalar", I, GemmBackend::PackedBlocked, {}, false},
    {"fused blocked", "scalar", F, GemmBackend::Blocked, {}, false},
    {"fused packed", "scalar", F, GemmBackend::PackedBlocked, {}, false},
    {"im2col avx2", "im2col", I, GemmBackend::Avx2Blocked, T6, true, MR, O},
    {"im2col avx2fma", "im2col", I, GemmBackend::Avx2Fma, T6, true, MaxPoolKernel::Avx2, O},
    {"im2col avx2packed", "im2col", I, GemmBackend::Avx2Packed, T6, true, MR, O},
    {"im2col avx2packedfma", "im2col", I, GemmBackend::Avx2PackedFma, T6, true, MR, O},
    {"fused avx2", "fused", F, GemmBackend::Avx2Blocked, T6, true},
    {"fused avx2fma", "fused", F, GemmBackend::Avx2Fma, T6, true},
    {"fused avx2packed", "fused", F, GemmBackend::Avx2Packed, T6, true},
    {"fused avx2packedfma", "fused", F, GemmBackend::Avx2PackedFma, T6, true},
};
static const Cfg &kDirect = kCfgs[0], &kFusedBlocked = kCfgs[4], &kFusedAvx2 = kCfgs[10], &kFusedFma = kCfgs[11];
#ifdef NDEBUG
constexpr bool kFull = true;
#else
constexpr bool kFull = false;  // unoptimised scalar kernels take minutes per input: Debug runs them on one seed and one real image, Release on all 13 inputs
#endif
static ExecutorOptions options(const Cfg& c, MemoryStrategy m) {
    ExecutorOptions o;
    o.conv = c.conv; o.gemm = c.gemm; o.tiles = c.tiles; o.maxpool = c.pool; o.memory = m;
    o.im2col = c.im2col;
    return o;
}
constexpr MemoryStrategy S = MemoryStrategy::Separate, P = MemoryStrategy::Planned;

struct StepResult { int written_ok = 0, reads_ok = 0, reads = 0, strays = 0; };
// Runs the nodes one by one on `ex` (planned); `ref` has just run the same input with separate buffers.
static StepResult step_through(Executor& ex, const Executor& ref, const TensorView& input) {
    StepResult r;
    std::vector<std::uint8_t> before(In::arena(ex).size());
    const std::uint8_t* arena = In::arena(ex).data();
    In::set_view(ex, model().input_tensor_id(), input);
    for (const cm::NodeInfo& nd : model().nodes()) {
        for (u32 i = 0; i < nd.num_inputs; ++i) { ++r.reads; r.reads_ok += same(In::view(ex, nd.inputs[i]), In::view(ref, nd.inputs[i])); }
        std::memcpy(before.data(), arena, before.size());
        const Status st = In::execute(ex, nd);
        if (!st.ok()) { std::printf("  %s\n", st.what()); return r; }
        r.written_ok += same(In::view(ex, nd.output), In::view(ref, nd.output));
        const TensorAllocation& t = ex.memory_plan().tensors[nd.output];
        const std::size_t lo = static_cast<std::size_t>(t.offset), hi = nd.op == cm::OpType::Reshape ? lo : static_cast<std::size_t>(t.offset + t.bytes);
        r.strays += std::memcmp(before.data(), arena, lo) != 0 || std::memcmp(before.data() + hi, arena + hi, before.size() - hi) != 0;
    }
    return r;
}

// Planned against separate buffers for one configuration and one input: run() itself, then every tensor node by node.
static void compare(Executor& ref, Executor& ex, const Case& c) {
    const TensorView in = view_of(c.input);
    TensorView a, b;
    CHECK(ref.run(in, a).ok() && ex.run(in, b).ok() && same(a, b));  // logits bit-identical
    if (b.data == nullptr) return;
    float worst = 0;
    for (std::size_t k = 0; k < 1000; ++k) worst = std::max(worst, std::fabs(b.data[k] - c.logits[k]));
    CHECK(worst < 1e-3f);  // and right: the tolerance test_executor applies against PyTorch
    CHECK(std::max_element(b.data, b.data + 1000) - b.data == std::max_element(c.logits.begin(), c.logits.end()) - c.logits.begin());
    const StepResult r = step_through(ex, ref, in);
    CHECK(r.written_ok == 49 && r.reads == 99 && r.reads_ok == r.reads && r.strays == 0);
}
static bool create_pair(const Cfg& c, Executor& ref, Executor& ex) {
    const bool ok = Executor::create(model(), ref, options(c, S)).ok() && Executor::create(model(), ex, options(c, P)).ok();
    CHECK(ok);
    CHECK(ref.fma_active() == ex.fma_active() && ref.workspace_bytes() == ex.workspace_bytes() && ref.packed_weight_bytes() == ex.packed_weight_bytes());
    return ok;
}
static const char* verdict(int failures_before) {
    return g_failures == failures_before ? "49/49 tensors bit-identical when written and at each of 99 reads, logits bit-identical, no write outside a node's own output" : "FAILED";
}

static void test_equivalence(const std::vector<Case>& cases, const std::string& part) {
    for (const Cfg& c : kCfgs) {
        if (part != c.part) continue;
        if (c.avx2 && !avx2_supported()) { std::printf("  %-22s SKIPPED (no AVX2)\n", c.name); continue; }
        Executor ref, ex;
        const int before = g_failures;
        std::size_t seeds = 0, images = 0;
        if (create_pair(c, ref, ex))
            for (std::size_t i = 0; i < cases.size(); ++i) {
                if (!kFull && !c.avx2 && i != 0 && i != 3) continue;
                compare(ref, ex, cases[i]);
                ++(i < 3 ? seeds : images);
            }
        std::printf("  %-22s %zu seeds + %zu real images: %s\n", c.name, seeds, images, verdict(before));
        std::fflush(stdout);
    }
}

// The options that do not depend on the memory strategy, crossed with it: both im2col kernels and all three MaxPool kernels on every combination above.
static void test_kernel_matrix(const std::vector<Case>& cases) {
    int configs = 0;
    const int before = g_failures;
    for (const Cfg& base : kCfgs) {
        if (base.avx2 && !avx2_supported()) continue;
        if (!kFull && !base.avx2) continue;  // see kFull
        for (const Im2ColKernel k : {Im2ColKernel::Reference, Im2ColKernel::Optimised})
            for (const MaxPoolKernel m : {MaxPoolKernel::Reference, MaxPoolKernel::Optimised, MaxPoolKernel::Avx2}) {
                if ((k == Im2ColKernel::Optimised && base.conv != I) || (m == MaxPoolKernel::Avx2 && !avx2_supported())) continue;
                Cfg c = base;
                c.im2col = k;
                c.pool = m;
                Executor ref, ex;
                if (create_pair(c, ref, ex)) compare(ref, ex, cases[0]);
                ++configs;
            }
    }
    if (avx2_supported()) CHECK(configs == (kFull ? 63 : 36));
    std::printf("  %d configurations (convolution x GEMM x im2col kernel x MaxPool kernel), seed 0: %s\n", configs, verdict(before));
}

static void test_matrix_is_complete() {
    int accepted = 0;
    for (const ConvBackend conv : {D, I, F})
        for (int g = 0; gemm_is_known(static_cast<GemmBackend>(g)); ++g) {
            const auto gemm = static_cast<GemmBackend>(g);
            ExecutorOptions o;
            o.conv = conv; o.gemm = gemm; o.memory = P;
            Executor e;
            const Status st = Executor::create(model(), e, o);
            const bool listed = std::any_of(std::begin(kCfgs), std::end(kCfgs), [&](const Cfg& c) { return c.conv == conv && c.gemm == gemm; });
            accepted += st.ok();
            CHECK(st.ok() ? listed : (!listed || st.code == StatusCode::Unsupported));
        }
    if (avx2_supported()) CHECK(accepted == 14 && std::size(kCfgs) == 14);
    std::printf("  %d convolution/GEMM combinations accepted by create(), all of them in the comparison list\n", accepted);
}

static void test_plan_of_the_model() {
    Executor sep, ex;
    CHECK(Executor::create(model(), sep, options(kDirect, S)).ok() && Executor::create(model(), ex, options(kDirect, P)).ok());
    const MemoryPlan& p = ex.memory_plan();
    CHECK(sep.memory_plan().empty() && sep.memory_strategy() == S && ex.memory_strategy() == P && ExecutorOptions{}.memory == S);
    CHECK(p.tensors.size() == 92 && p.node_count == 49 && p.allocations == 48 && p.aliases == 1);
    CHECK(p.unshared_bytes == sep.storage_bytes() && ex.storage_bytes() == p.arena_bytes && In::arena(ex).size() == p.arena_bytes && In::no_separate_buffers(ex));
    CHECK(reinterpret_cast<std::uintptr_t>(In::arena(ex).data()) % 64 == 0);
    // Lifetimes recomputed from the model's edges, by tensor id and not by any numbering assumption; live tensors pairwise disjoint.
    std::vector<int> def(92, -1), last(92, -1), root(92);
    for (int i = 0; i < 92; ++i) root[static_cast<std::size_t>(i)] = i;
    int pos = 0;
    for (const cm::NodeInfo& nd : model().nodes()) {
        for (u32 i = 0; i < nd.num_inputs; ++i) last[static_cast<std::size_t>(root[nd.inputs[i]])] = pos;
        if (nd.op == cm::OpType::Reshape) root[nd.output] = root[nd.inputs[0]];
        else def[nd.output] = last[nd.output] = pos;
        ++pos;
    }
    last[static_cast<std::size_t>(root[model().output_tensor_id()])] = 49;
    int owners = 0, pairs_sharing = 0;
    for (std::size_t a = 0; a < 92; ++a) {
        const TensorAllocation& t = p.tensors[a];
        CHECK(t.planned == (model().tensors()[a].kind != cm::TensorKind::Constant && model().tensors()[a].kind != cm::TensorKind::GraphInput));
        if (def[a] < 0) continue;
        ++owners;
        CHECK(static_cast<int>(t.first_use) == def[a] && static_cast<int>(t.release) == last[a] && t.offset % 64 == 0 && t.offset + t.bytes <= p.arena_bytes);
        for (std::size_t b = a + 1; b < 92; ++b) {
            if (def[b] < 0) continue;
            const TensorAllocation& u = p.tensors[b];
            const bool share = t.offset < u.offset + u.bytes && u.offset < t.offset + t.bytes;
            pairs_sharing += share;
            if (def[a] <= last[b] && def[b] <= last[a]) CHECK(!share);
        }
    }
    CHECK(owners == 48 && pairs_sharing > 0);
    Executor second;
    CHECK(Executor::create(model(), second, options(avx2_supported() ? kFusedFma : kFusedBlocked, P)).ok() && format_plan(second.memory_plan()) == format_plan(p));  // deterministic and backend-independent
    std::printf("  %s", format_plan(p).substr(0, format_plan(p).find('\n') + 1).c_str());
}

static const Cfg& fast() { return avx2_supported() ? kFusedAvx2 : kFusedBlocked; }

static void test_lifecycle(const std::vector<Case>& cases) {
    const TensorView in0 = view_of(cases[0].input), in1 = view_of(cases[1].input);
    Executor ex;
    CHECK(Executor::create(model(), ex, options(fast(), P)).ok());
    TensorView o;
    CHECK(ex.run(in0, o).ok());
    const float* out_ptr = o.data;
    const Vec first(o.data, o.data + 1000);
    const Vec input_copy = cases[0].input;
    bool stable = true;
    for (int i = 0; i < 6; ++i) {  // alternating inputs: nothing of the previous run survives in the reused memory
        CHECK(ex.run(i % 2 ? in0 : in1, o).ok());
        stable = stable && o.data == out_ptr && (std::memcmp(o.data, first.data(), 4000) == 0) == (i % 2 == 1);
    }
    CHECK(stable && input_copy == cases[0].input);

    // after run(), only the output is still visible: the views of finished tensors were dropped
    for (const cm::TensorInfo& t : model().tensors()) {
        const bool visible = In::view(ex, t.id).data != nullptr;
        CHECK(visible == (t.kind != cm::TensorKind::Intermediate));
    }

    // profiling changes nothing
    CHECK(ex.enable_profiling(true).ok() && ex.run(in0, o).ok() && std::memcmp(o.data, first.data(), 4000) == 0 && o.data == out_ptr);
    CHECK(std::all_of(ex.node_nanoseconds().begin(), ex.node_nanoseconds().end() - 2, [](std::uint64_t v) { return v > 0; }));
    CHECK(ex.enable_profiling(false).ok());

    // inputs overlapping the arena anywhere, or the workspace, are rejected and nothing is written
    const float* arena = reinterpret_cast<const float*>(In::arena(ex).data());
    const u64 floats = In::arena(ex).size() / 4;
    TensorView bad = in0;
    for (const float* q : {arena, arena + floats / 2, arena + floats - 1, arena - 150527, static_cast<const float*>(out_ptr)}) {
        CHECK(ex.run(in0, o).ok());
        bad.data = q;
        CHECK(ex.run(bad, o).code == StatusCode::Aliasing && o.data == nullptr && std::memcmp(out_ptr, first.data(), 4000) == 0);
    }
    bad.data = In::workspace(ex);
    CHECK(ex.run(bad, o).code == StatusCode::Aliasing && o.data == nullptr);

    // moves keep the arena, the plan and the output address
    CHECK(ex.run(in0, o).ok());
    Executor moved = std::move(ex);
    CHECK(o.data == out_ptr && std::memcmp(o.data, first.data(), 4000) == 0);
    CHECK(!ex.valid() && ex.memory_plan().empty() && ex.memory_strategy() == S && ex.storage_bytes() == 0 && In::arena(ex).empty() && !ex.run(in0, o).ok() && o.data == nullptr);
    CHECK(moved.run(in0, o).ok() && o.data == out_ptr && std::memcmp(o.data, first.data(), 4000) == 0);
    Executor target;
    CHECK(Executor::create(model(), target, options(fast(), S)).ok());
    target = std::move(moved);  // planned over separate
    CHECK(target.memory_strategy() == P && In::no_separate_buffers(target) && target.run(in1, o).ok() && target.run(in0, o).ok() && o.data == out_ptr && std::memcmp(o.data, first.data(), 4000) == 0);
    CHECK(Executor::create(model(), target, options(fast(), S)).ok() && In::arena(target).empty() && target.memory_plan().empty());  // and back
    CHECK(target.run(in0, o).ok() && std::memcmp(o.data, first.data(), 4000) == 0);

    // two planned executors do not share anything
    Executor a, b;
    TensorView oa, ob;
    CHECK(Executor::create(model(), a, options(fast(), P)).ok() && Executor::create(model(), b, options(fast(), P)).ok());
    CHECK(a.run(in0, oa).ok() && b.run(in1, ob).ok() && std::memcmp(oa.data, first.data(), 4000) == 0 && std::memcmp(ob.data, first.data(), 4000) != 0);
}

static void test_guards(const std::vector<Case>& cases) {
    // the same executor on a larger block: canaries behind the arena and in every alignment gap that no tensor's bytes cover
    for (const Cfg& c : {kFusedBlocked, kFusedAvx2, kFusedFma}) {
        if (c.avx2 && !avx2_supported()) continue;
        Executor ex, ref;
        CHECK(Executor::create(model(), ex, options(c, P)).ok() && Executor::create(model(), ref, options(c, S)).ok());
        const MemoryPlan& p = ex.memory_plan();
        const std::size_t n = static_cast<std::size_t>(p.arena_bytes), guard = 4096;
        cm::AlignedBuffer big = cm::AlignedBuffer::allocate(n + guard);
        CHECK(!big.empty());
        std::memset(big.data(), 0xA5, big.size());
        std::vector<char> covered(n + guard, 0);
        for (const TensorAllocation& t : p.tensors) if (t.planned) std::memset(covered.data() + t.offset, 1, static_cast<std::size_t>(t.bytes));
        In::arena(ex) = std::move(big);
        TensorView a, b;
        CHECK(ex.run(view_of(cases[0].input), a).ok() && ref.run(view_of(cases[0].input), b).ok() && same(a, b));  // also: garbage in a fresh arena does not matter
        std::size_t guards = 0, broken = 0;
        for (std::size_t i = 0; i < n + guard; ++i) if (!covered[i]) { ++guards; broken += In::arena(ex).data()[i] != 0xA5; }
        CHECK(guards >= guard && broken == 0);
    }
}

static void test_failures(const std::vector<Case>& cases) {
    const TensorView in = view_of(cases[0].input);
    Executor ex;
    CHECK(Executor::create(model(), ex, options(fast(), P)).ok());
    TensorView o;
    CHECK(ex.run(in, o).ok());
    const float* out_ptr = o.data;
    const Vec good(o.data, o.data + 1000);

    // failed create(): the existing executor, its arena and its last output are untouched
    ExecutorOptions bad = options(fast(), static_cast<MemoryStrategy>(7));
    Status st = Executor::create(model(), ex, bad);
    CHECK(st.code == StatusCode::InvalidParameter && std::strstr(st.what(), "memory strategy") != nullptr);
    bad = options(fast(), P);
    bad.tiles.bm = 0;
    CHECK(Executor::create(model(), ex, bad).code == StatusCode::InvalidParameter);
    {
        cm::Model donor = std::move(*g_load.model);  // leaves an empty model behind; put back below
        CHECK(Executor::create(*g_load.model, ex, options(fast(), P)).code == StatusCode::InvalidParameter);
        *g_load.model = std::move(donor);
    }
    CHECK(ex.valid() && o.data == out_ptr && std::memcmp(o.data, good.data(), 4000) == 0);
#ifndef __SANITIZE_ADDRESS__  // ASan's own allocations would hit the limit
    // a real allocation failure: cap the process's committed memory just above its current use, so that only the arena (or a tensor buffer) does not fit
    const HANDLE job = CreateJobObjectW(nullptr, nullptr);
    PROCESS_MEMORY_COUNTERS_EX pm{};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pm), sizeof pm);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION lim{};
    lim.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    lim.ProcessMemoryLimit = pm.PrivateUsage + (3u << 20);
    CHECK(job && AssignProcessToJobObject(job, GetCurrentProcess()) && SetInformationJobObject(job, JobObjectExtendedLimitInformation, &lim, sizeof lim));
    for (const MemoryStrategy m : {P, S}) {
        st = Executor::create(model(), ex, options(fast(), m));
        CHECK(st.code == StatusCode::OutOfMemory && (m == S || std::strstr(st.what(), "tensor arena") != nullptr));
        CHECK(ex.valid() && ex.memory_strategy() == P && o.data == out_ptr && std::memcmp(o.data, good.data(), 4000) == 0);
    }
    TensorView under;
    CHECK(ex.run(in, under).ok() && std::memcmp(under.data, good.data(), 4000) == 0);  // run() needs no memory
    lim.BasicLimitInformation.LimitFlags = 0;
    CHECK(SetInformationJobObject(job, JobObjectExtendedLimitInformation, &lim, sizeof lim));
    Executor fresh;
    CHECK(Executor::create(model(), fresh, options(fast(), P)).ok());
#endif

    // failures in the middle of a run: no output, no visible tensor, and the next run is right although the arena holds a half-finished state
    const cm::NodeInfo& mid = model().nodes()[24];
    Shape& declared = In::shape(ex, mid.output);
    const Shape saved = declared;
    declared.dims[1] += 1;
    st = ex.run(in, o);
    CHECK(st.code == StatusCode::InvalidShape && std::strstr(st.what(), "storage holds") != nullptr && o.data == nullptr);
    declared = saved;
    for (const cm::TensorInfo& t : model().tensors()) if (t.kind != cm::TensorKind::Constant) CHECK(In::view(ex, t.id).data == nullptr);
    CHECK(ex.run(in, o).ok() && o.data == out_ptr && std::memcmp(o.data, good.data(), 4000) == 0);

    // a plan that releases a tensor too early is reported as an error, not computed with
    TensorAllocation& t = In::plan(ex).tensors[model().nodes()[0].output];
    const u32 last = t.last_use;
    t.last_use = 0;
    st = ex.run(in, o);
    CHECK(st.code == StatusCode::NullPointer && std::strstr(st.what(), "node 1 ") != nullptr && o.data == nullptr);
    t.last_use = last;
    CHECK(ex.run(in, o).ok() && std::memcmp(o.data, good.data(), 4000) == 0);
}

int main(int argc, char** argv) {
    // One part per process, so that CTest can run them at the same time.
    const std::string part = argc > 4 ? argv[4] : "";
    if (part != "direct" && part != "scalar" && part != "im2col" && part != "fused" && part != "kernels" && part != "lifecycle") {
        std::printf("usage: test_executor_memory <resnet18.cvrt> <reference-dir> <real-images-dir> direct|scalar|im2col|fused|kernels|lifecycle\n");
        return 2;
    }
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
    if (cases.size() == 13) {
        if (part == "lifecycle") {
            test_matrix_is_complete();
            test_plan_of_the_model();
            test_lifecycle(cases);
            test_guards(cases);
            test_failures(cases);
        } else if (part == "kernels") {
            test_kernel_matrix(cases);
        } else {
            test_equivalence(cases, part);
        }
    }
    std::printf("%d checks, %d failures (AVX2 %s, FMA %s)\n", g_checks, g_failures, avx2_supported() ? "tested" : "NOT TESTED", fma_supported() ? "tested" : "NOT TESTED");
    return g_failures == 0 ? 0 : 1;
}
