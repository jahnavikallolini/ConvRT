// Tests for the production graph executor (Phase 4).
//
// Usage: test_executor <resnet18.cvrt> <reference-dir> <real-images-dir>
// Everything runs through convrt::runtime::Executor from src/runtime; there is no test-side dispatcher. Intermediate
// stage tensors are observed through ExecutorInspector (a test-only friend defined below), not through a public API.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "model/loader.h"
#include "runtime/cpu_features.h"
#include "runtime/executor.h"
#include "runtime/model_bridge.h"
#include "npy_reader.h"

using namespace convrt::runtime;
namespace cm = convrt::model;
using Vec = std::vector<float>;

// ---------------------------------------------------------------- test-only access to executor internals
namespace convrt::runtime {
struct ExecutorInspector {
    static TensorView view(const Executor& e, u32 id) { return id < e.views_.size() ? e.views_[id] : TensorView{}; }
    static Shape& declared_shape(Executor& e, u32 id) { return e.shapes_[id]; }
    static const std::vector<std::vector<float>>& storage(const Executor& e) { return e.storage_; }
    static const std::vector<float>& workspace(const Executor& e) { return e.workspace_; }
    static const std::vector<float>& packed(const Executor& e) { return e.packed_; }
};
}  // namespace convrt::runtime

// ---------------------------------------------------------------- framework
static int g_checks = 0, g_failures = 0, g_groups = 0;
static std::string g_current;

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        ++g_checks;                                                                         \
        if (!(cond)) {                                                                      \
            ++g_failures;                                                                   \
            std::printf("  FAIL [%s] line %d: %s\n", g_current.c_str(), __LINE__, #cond); \
        }                                                                                   \
    } while (0)

static void expect_ok(const Status& s, int line) {
    ++g_checks;
    if (!s.ok()) {
        ++g_failures;
        std::printf("  FAIL [%s] line %d: unexpected error '%s'\n", g_current.c_str(), line, s.what());
    }
}
#define EXPECT_OK(expr) expect_ok((expr), __LINE__)

static void expect_error(const Status& s, StatusCode code, const char* text, int line) {
    ++g_checks;
    if (s.ok() || s.code != code || std::strstr(s.what(), text) == nullptr) {
        ++g_failures;
        std::printf("  FAIL [%s] line %d: expected %s containing '%s', got %s '%s'\n", g_current.c_str(), line, to_string(code), text,
                    to_string(s.code), s.what());
    }
}
#define EXPECT_ERROR(expr, code, text) expect_error((expr), (code), (text), __LINE__)

// ---------------------------------------------------------------- shared state
static std::string g_model_path, g_ref_dir, g_img_dir;
static cm::LoadResult g_load;  // the official model, loaded once; the model outlives every executor below

static const cm::Model& model() { return *g_load.model; }

static Shape S(std::initializer_list<u32> d) {
    Shape s;
    if (!make_shape(d, s).ok()) std::printf("test bug: bad shape\n");
    return s;
}
static TensorView view_of(const Vec& v, const Shape& s) {
    TensorView t;
    if (!make_view(v.data(), s, t).ok()) std::printf("test bug: bad view\n");
    return t;
}
static Vec copy_of(const TensorView& v) { return Vec(v.data, v.data + v.count); }
static bool bits_equal(const Vec& a, const Vec& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; }

struct Err { double max_abs, mean_abs; };
static Err error_of(const float* got, const Vec& want) {
    double mx = 0, sum = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
        if (std::isnan(d)) d = INFINITY;  // std::max(mx, NaN) would silently keep mx: a NaN result must never look accurate
        mx = std::max(mx, d);
        sum += d;
    }
    return {mx, sum / static_cast<double>(want.size())};
}
static size_t argmax(const float* p, size_t n) { return static_cast<size_t>(std::max_element(p, p + n) - p); }

static Shape input_shape() { return S({1, 3, 224, 224}); }

// Reference inputs/outputs are loaded lazily and cached.
struct Case { Vec input, logits; };
static bool load_case(const std::string& in_path, const std::string& logits_path, Case& c) {
    Npy in, lg;
    if (!read_npy(in_path, in) || !read_npy(logits_path, lg)) return false;
    c.input = in.data;
    c.logits = lg.data;
    return in.data.size() == 150528 && lg.data.size() == 1000;
}
static Case g_seed[3];
static bool g_have_seed[3] = {};

// Tensor ids of the stages (docs/CVRT_FORMAT.md section 11.1: node k produces tensor 43+k).
enum : u32 { kStemRelu = 44, kStemPool = 45, kLayer1 = 55, kLayer2 = 66, kLayer3 = 77, kLayer4 = 88, kAvgPool = 89, kFlatten = 90, kLogits = 91 };

// ---------------------------------------------------------------- A. construction
static void test_construction() {
    Executor ex;
    CHECK(!ex.valid() && ex.node_count() == 0);
    EXPECT_OK(Executor::create(model(), ex));
    CHECK(ex.valid());
    CHECK(ex.node_count() == 49);
    CHECK(ex.input_shape() == input_shape());
    CHECK(ex.output_shape() == S({1, 1000}));
    // 23 MB of activations (no buffer for the Reshape output, constants and the input)
    CHECK(ex.storage_bytes() > 20u * 1024 * 1024 && ex.storage_bytes() < 40u * 1024 * 1024);
    u64 expect_bytes = 0;
    for (const cm::TensorInfo& t : model().tensors()) {
        if ((t.kind == cm::TensorKind::Intermediate || t.kind == cm::TensorKind::GraphOutput) && t.id != kFlatten) expect_bytes += u64{t.num_elements} * 4;
    }
    CHECK(ex.storage_bytes() == expect_bytes);

    // the comparison helper itself: NaN and Inf must register as an infinite error (regression: NaN used to be ignored)
    {
        const Vec ref(4, 1.0f);
        const float bad[4] = {1.0f, std::nanf(""), 1.0f, 1.0f};
        const float inf[4] = {1.0f, 1.0f, INFINITY, 1.0f};
        const float good[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        CHECK(std::isinf(error_of(bad, ref).max_abs) && std::isinf(error_of(inf, ref).max_abs) && error_of(good, ref).max_abs == 0.0);
    }
    // an executor that was never created refuses to run and returns no view
    Executor blank;
    Vec in(150528, 0.0f);
    TensorView out = view_of(in, input_shape());
    EXPECT_ERROR(blank.run(view_of(in, input_shape()), out), StatusCode::InvalidParameter, "not initialised");
    CHECK(out.data == nullptr);

    // a moved-from Model is empty: create() must refuse it and leave the target untouched
    cm::LoadResult r2 = cm::load_model(g_model_path);
    CHECK(r2.ok());
    if (r2.ok()) {
        cm::Model moved = std::move(*r2.model);
        Executor target;
        EXPECT_ERROR(Executor::create(*r2.model, target), StatusCode::InvalidParameter, "empty");
        CHECK(!target.valid());
        EXPECT_OK(Executor::create(moved, target));  // the destination of the move is a fine model
        CHECK(target.valid());
    }
    // a failed create() on an already-working executor leaves it completely unchanged and usable
    if (g_have_seed[0]) {
        cm::LoadResult r3 = cm::load_model(g_model_path);
        CHECK(r3.ok());
        if (r3.ok()) {
            cm::Model gone = std::move(*r3.model);
            const u64 bytes_before = ex.storage_bytes();
            EXPECT_ERROR(Executor::create(*r3.model, ex), StatusCode::InvalidParameter, "empty");
            CHECK(ex.valid() && ex.storage_bytes() == bytes_before && ex.node_count() == 49);
            TensorView o;
            EXPECT_OK(ex.run(view_of(g_seed[0].input, input_shape()), o));
            CHECK(error_of(o.data, g_seed[0].logits).max_abs < 1e-3);
        }
    }
    // move semantics of the executor itself: buffers (and the constant views) survive the move
    Executor moved_ex = std::move(ex);
    CHECK(moved_ex.valid() && !ex.valid() && ex.node_count() == 0);
    {
        TensorView o;
        EXPECT_ERROR(ex.run(view_of(in, input_shape()), o), StatusCode::InvalidParameter, "not initialised");  // moved-from: clean refusal
        CHECK(o.data == nullptr);
    }
    static_assert(!std::is_copy_constructible_v<Executor>, "Executor must be move-only");
    const auto& c = g_seed[0];
    if (g_have_seed[0]) {
        TensorView o;
        EXPECT_OK(moved_ex.run(view_of(c.input, input_shape()), o));
        CHECK(error_of(o.data, c.logits).max_abs < 1e-3);
    }
    // helper: byte-count overflow is detected, not wrapped
    u64 bytes = 0;
    EXPECT_OK(detail::checked_float_bytes(1000, bytes));
    CHECK(bytes == 4000);
    EXPECT_ERROR(detail::checked_float_bytes(UINT64_MAX, bytes), StatusCode::InvalidShape, "byte count");
    EXPECT_ERROR(detail::checked_float_bytes(UINT64_MAX / 4 + 1, bytes), StatusCode::InvalidShape, "byte count");
    EXPECT_OK(detail::checked_float_bytes(UINT64_MAX / 4, bytes));
    CHECK(bytes == (UINT64_MAX / 4) * 4);
}

// ---------------------------------------------------------------- B. input validation
static void test_input_validation() {
    Executor ex;
    EXPECT_OK(Executor::create(model(), ex));
    Vec ok_in(150528, 0.5f);
    TensorView out;

    const auto fails = [&](const TensorView& v, StatusCode code, const char* text, int line) {
        out = view_of(ok_in, input_shape());  // pre-set so we can see the executor reset it
        expect_error(ex.run(v, out), code, text, line);
        ++g_checks;
        if (out.data != nullptr || out.shape.rank != 0) { ++g_failures; std::printf("  FAIL [%s] line %d: failed run returned a view\n", g_current.c_str(), line); }
    };
    Vec rank3(150528), wrong_hw(1 * 3 * 224 * 225), batch2(2 * 3 * 224 * 224), small(10);
    fails(view_of(rank3, S({3, 224, 224})), StatusCode::ShapeMismatch, "[3,224,224]", __LINE__);
    fails(view_of(wrong_hw, S({1, 3, 224, 225})), StatusCode::ShapeMismatch, "the model requires [1,3,224,224]", __LINE__);
    fails(view_of(batch2, S({2, 3, 224, 224})), StatusCode::ShapeMismatch, "[2,3,224,224]", __LINE__);
    fails(view_of(small, S({10})), StatusCode::ShapeMismatch, "input shape", __LINE__);
    fails(TensorView{nullptr, input_shape(), 150528}, StatusCode::NullPointer, "null", __LINE__);
    fails(TensorView{ok_in.data(), input_shape(), 150527}, StatusCode::InvalidShape, "element count", __LINE__);
    Shape zero = input_shape();
    zero.dims[2] = 0;
    fails(TensorView{ok_in.data(), zero, 0}, StatusCode::InvalidShape, "zero", __LINE__);
    fails(TensorView{}, StatusCode::InvalidShape, "input", __LINE__);

    // an input that is a view of the executor's own storage (e.g. a previous result) is refused
    EXPECT_OK(ex.run(view_of(ok_in, input_shape()), out));
    const TensorView prev = out;
    const TensorView stem = ExecutorInspector::view(ex, 43);  // 802816 floats, large enough to carry a fake input
    CHECK(stem.data != nullptr);
    fails(TensorView{stem.data, input_shape(), 150528}, StatusCode::Aliasing, "executor-owned storage", __LINE__);
    fails(TensorView{prev.data, S({1, 1000}), 1000}, StatusCode::ShapeMismatch, "[1,1000]", __LINE__);

    // after every failure the executor still works
    EXPECT_OK(ex.run(view_of(ok_in, input_shape()), out));
    CHECK(out.data != nullptr && out.shape == S({1, 1000}));
}

// ---------------------------------------------------------------- C. numerics through the production executor
static void test_full_network() {
    CHECK(g_have_seed[0]);
    if (!g_have_seed[0]) return;
    Executor ex;
    EXPECT_OK(Executor::create(model(), ex));
    TensorView out;
    EXPECT_OK(ex.run(view_of(g_seed[0].input, input_shape()), out));
    CHECK(out.shape == S({1, 1000}) && out.count == 1000);
    CHECK(out.data == ExecutorInspector::view(ex, kLogits).data);

    struct Stage { const char* name; u32 id; const char* file; double tol; };
    const Stage stages[] = {
        {"stem_relu", kStemRelu, "stem_relu", 1e-4},   {"stem_maxpool", kStemPool, "stem_maxpool", 1e-4},
        {"layer1", kLayer1, "layer1", 1e-4},           {"layer2", kLayer2, "layer2", 1e-4},
        {"layer3", kLayer3, "layer3", 1e-4},           {"layer4", kLayer4, "layer4", 1e-4},
        {"avgpool", kAvgPool, "avgpool", 1e-4},
    };
    for (const Stage& st : stages) {
        Npy ref;
        const bool ok = read_npy(g_ref_dir + "/ref_0/" + st.file + ".npy", ref);
        CHECK(ok);
        if (!ok) continue;
        const TensorView v = ExecutorInspector::view(ex, st.id);
        CHECK(v.data != nullptr && v.count == ref.data.size());
        if (v.data == nullptr || v.count != ref.data.size()) continue;
        const Err e = error_of(v.data, ref.data);
        std::printf("  seed 0 %-13s max abs %.3e  mean abs %.3e\n", st.name, e.max_abs, e.mean_abs);
        CHECK(e.max_abs < st.tol);
    }
    const Err le = error_of(out.data, g_seed[0].logits);
    std::printf("  seed 0 %-13s max abs %.3e  mean abs %.3e\n", "logits", le.max_abs, le.mean_abs);
    CHECK(le.max_abs < 1e-3);
    CHECK(argmax(out.data, 1000) == argmax(g_seed[0].logits.data(), 1000));
    bool finite = true;
    for (u64 i = 0; i < out.count; ++i) finite = finite && std::isfinite(out.data[i]);
    CHECK(finite);

    // other seeds (the tracked N(0,1) inputs 1 and 2)
    for (int s = 1; s <= 2; ++s) {
        CHECK(g_have_seed[s]);
        if (!g_have_seed[s]) continue;
        TensorView o;
        EXPECT_OK(ex.run(view_of(g_seed[s].input, input_shape()), o));
        const Err e = error_of(o.data, g_seed[s].logits);
        std::printf("  seed %d logits max abs %.3e  mean abs %.3e\n", s, e.max_abs, e.mean_abs);
        CHECK(e.max_abs < 1e-3 && argmax(o.data, 1000) == argmax(g_seed[s].logits.data(), 1000));
    }
}

static void test_real_images() {
    Executor ex;
    EXPECT_OK(Executor::create(model(), ex));
    double worst = 0, mean_sum = 0;
    int top1 = 0, n = 0;
#ifdef NDEBUG
    const int n_images = 10;
#else
    const int n_images = 3;  // unoptimised scalar kernels take ~15 s per image; the full set runs in Release
#endif
    for (int i = 0; i < n_images; ++i) {
        char idx[8];
        std::snprintf(idx, sizeof idx, "%02d", i);
        Case c;
        const bool ok = load_case(g_img_dir + "/input_" + idx + ".npy", g_img_dir + "/logits_" + idx + ".npy", c);
        CHECK(ok);
        if (!ok) continue;
        TensorView o;
        EXPECT_OK(ex.run(view_of(c.input, input_shape()), o));
        const Err e = error_of(o.data, c.logits);
        worst = std::max(worst, e.max_abs);
        mean_sum += e.mean_abs;
        top1 += argmax(o.data, 1000) == argmax(c.logits.data(), 1000);
        ++n;
    }
    std::printf("  %d real images: worst max abs %.3e, mean of mean abs %.3e, top-1 agreement %d/%d\n", n, worst, n ? mean_sum / n : 0.0, top1, n);
    CHECK(n == n_images && worst < 1e-3 && top1 == n);
}

// ---------------------------------------------------------------- D/E. repeated execution, input immutability
static void test_repeated_execution() {
    CHECK(g_have_seed[0] && g_have_seed[1]);
    if (!g_have_seed[0] || !g_have_seed[1]) return;
    Executor ex;
    EXPECT_OK(Executor::create(model(), ex));
    const Vec in0 = g_seed[0].input, in1 = g_seed[1].input;
    Vec in0_work = in0;  // what the executor reads; compared with the pristine copy afterwards

    TensorView a, b, c, d;
    EXPECT_OK(ex.run(view_of(in0_work, input_shape()), a));
    const Vec first = copy_of(a);
    const Vec stage_first = copy_of(ExecutorInspector::view(ex, kLayer2));
    CHECK(bits_equal(in0_work, in0));  // input untouched

    EXPECT_OK(ex.run(view_of(in0_work, input_shape()), b));  // identical input: bit-identical result, same storage
    CHECK(b.data == a.data && bits_equal(copy_of(b), first));
    CHECK(bits_equal(copy_of(ExecutorInspector::view(ex, kLayer2)), stage_first));

    Vec in1_work = in1;
    EXPECT_OK(ex.run(view_of(in1_work, input_shape()), c));  // different input: different logits, matching PyTorch for seed 1
    CHECK(c.data == a.data);  // documented: the view is the executor's one output buffer
    CHECK(!bits_equal(copy_of(c), first));
    CHECK(error_of(c.data, g_seed[1].logits).max_abs < 1e-3);
    CHECK(bits_equal(in1_work, in1));
    CHECK(!bits_equal(copy_of(ExecutorInspector::view(ex, kLayer2)), stage_first));  // intermediates were recomputed

    EXPECT_OK(ex.run(view_of(in0_work, input_shape()), d));  // back to the first input: no contamination by seed 1
    CHECK(bits_equal(copy_of(d), first));
    CHECK(bits_equal(copy_of(ExecutorInspector::view(ex, kLayer2)), stage_first));

    // an independent executor over the same Model computes the same bits (no hidden shared state)
    Executor other;
    EXPECT_OK(Executor::create(model(), other));
    TensorView e;
    EXPECT_OK(other.run(view_of(in0_work, input_shape()), e));
    CHECK(e.data != a.data && bits_equal(copy_of(e), first));
    // interleaving two executors does not disturb either result
    TensorView f;
    EXPECT_OK(other.run(view_of(in1_work, input_shape()), f));
    CHECK(bits_equal(copy_of(d), first));  // d lives in ex's storage and is untouched by `other`

    // lifetime: the view stays readable until the next run (documented), then the same pointer holds the new result
    const Vec before = copy_of(d);
    EXPECT_OK(ex.run(view_of(in1_work, input_shape()), c));
    CHECK(c.data == d.data && !bits_equal(copy_of(d), before));
}

// ---------------------------------------------------------------- F. storage
static void test_storage_and_aliasing() {
    CHECK(g_have_seed[0]);
    if (!g_have_seed[0]) return;
    Executor ex;
    EXPECT_OK(Executor::create(model(), ex));
    Vec in = g_seed[0].input;
    TensorView out;
    EXPECT_OK(ex.run(view_of(in, input_shape()), out));

    // Reshape aliases: tensor 90 (flatten) shares tensor 89's (avgpool) data pointer and has its own shape
    const TensorView avg = ExecutorInspector::view(ex, kAvgPool), flat = ExecutorInspector::view(ex, kFlatten);
    CHECK(avg.data != nullptr && flat.data == avg.data);
    CHECK(avg.shape == S({1, 512, 1, 1}) && flat.shape == S({1, 512}));
    CHECK(ExecutorInspector::storage(ex)[kFlatten].empty());  // no buffer was allocated for the Reshape output

    // constants are the model's own weight memory, not copies, and are not inside executor storage
    int constants = 0;
    for (const cm::TensorInfo& t : model().tensors()) {
        if (t.kind != cm::TensorKind::Constant) continue;
        const TensorView v = ExecutorInspector::view(ex, t.id);
        CHECK(v.data == model().weight_data(t.id));
        CHECK(ExecutorInspector::storage(ex)[t.id].empty());
        ++constants;
    }
    CHECK(constants == 42);

    // the input is used in place (no copy), and every intermediate lives in its own distinct buffer
    CHECK(ExecutorInspector::view(ex, 0).data == in.data());
    const auto& st = ExecutorInspector::storage(ex);
    int buffers = 0;
    bool disjoint = true;
    for (size_t i = 0; i < st.size(); ++i) {
        if (st[i].empty()) continue;
        ++buffers;
        for (size_t j = i + 1; j < st.size(); ++j) {
            if (!st[j].empty() && ranges_overlap(st[i].data(), st[i].size(), st[j].data(), st[j].size())) disjoint = false;
        }
        CHECK(ExecutorInspector::view(ex, static_cast<u32>(i)).data == st[i].data());
    }
    CHECK(buffers == 48 && disjoint);  // 49 nodes, 1 of them a Reshape
    CHECK(out.data == st[kLogits].data());
    // every intermediate is still alive and correct after the run (lifetime = until the next run)
    for (u32 id : {u32{kStemRelu}, u32{kLayer1}, u32{kLayer4}}) {
        const TensorView v = ExecutorInspector::view(ex, id);
        bool finite = v.data != nullptr;
        for (u64 i = 0; finite && i < v.count; ++i) finite = std::isfinite(v.data[i]);
        CHECK(finite);
    }
}

// ---------------------------------------------------------------- G. error propagation
static void test_error_paths() {
    CHECK(g_have_seed[0]);
    if (!g_have_seed[0]) return;
    Executor ex;
    EXPECT_OK(Executor::create(model(), ex));
    Vec in = g_seed[0].input;
    TensorView out;
    EXPECT_OK(ex.run(view_of(in, input_shape()), out));
    const Vec good = copy_of(out);

    // Make the executor's idea of node 6's (Add) output shape wrong: the operator must report the failure with its own
    // code, wrapped with node index, operator name and tensor id, and no output view may escape.
    Shape& declared = ExecutorInspector::declared_shape(ex, 49);
    const Shape saved = declared;
    declared = S({1, 64, 28, 112});  // same element count as [1,64,56,56], so the failure comes from the operator itself
    const Status add_st = ex.run(view_of(in, input_shape()), out);
    CHECK(!add_st.ok() && add_st.code == StatusCode::ShapeMismatch && std::strstr(add_st.what(), "node 6 (Add, output tensor 49)") != nullptr &&
          std::strstr(add_st.what(), "Add: output shape") != nullptr);
    CHECK(out.data == nullptr);
    CHECK(ExecutorInspector::view(ex, kLogits).data == nullptr);  // nothing produced is exposed after a failure
    declared = saved;

    // a conv node: wrong declared output shape is an operator ShapeMismatch with the Conv name in the message
    Shape& conv_out = ExecutorInspector::declared_shape(ex, 43);
    const Shape conv_saved = conv_out;
    conv_out = S({1, 128, 56, 112});  // same element count as [1,64,112,112]
    const Status st = ex.run(view_of(in, input_shape()), out);
    CHECK(!st.ok() && st.code == StatusCode::ShapeMismatch && std::strstr(st.what(), "node 0 (Conv, output tensor 43)") != nullptr &&
          std::strstr(st.what(), "Conv: output shape") != nullptr);
    CHECK(out.data == nullptr);
    conv_out = conv_saved;

    // internal inconsistency between a buffer and its declared shape is caught before any operator can write
    Shape& pool_out = ExecutorInspector::declared_shape(ex, kStemPool);
    const Shape pool_saved = pool_out;
    pool_out = S({1, 64, 57, 56});
    EXPECT_ERROR(ex.run(view_of(in, input_shape()), out), StatusCode::InvalidShape, "node 2 (MaxPool");
    CHECK(out.data == nullptr);
    pool_out = pool_saved;

    // Reshape result differing from the declared shape is caught at the node
    Shape& flat = ExecutorInspector::declared_shape(ex, kFlatten);
    const Shape flat_saved = flat;
    flat = S({512, 1});
    EXPECT_ERROR(ex.run(view_of(in, input_shape()), out), StatusCode::ShapeMismatch, "node 47 (Reshape");
    flat = flat_saved;

    // and after all of that the executor is fully usable and reproduces the original bits
    EXPECT_OK(ex.run(view_of(in, input_shape()), out));
    CHECK(bits_equal(copy_of(out), good));
}

// ---------------------------------------------------------------- Phase 6: convolution backends
// Every non-constant tensor of two executors that ran the same input, compared bit for bit.
static bool all_tensors_identical(const Executor& a, const Executor& b, u64* compared = nullptr) {
    bool same = true;
    u64 n = 0;
    for (const cm::TensorInfo& t : model().tensors()) {
        if (t.kind == cm::TensorKind::Constant || t.kind == cm::TensorKind::GraphInput) continue;
        const TensorView va = ExecutorInspector::view(a, t.id), vb = ExecutorInspector::view(b, t.id);
        if (va.data == nullptr || vb.data == nullptr || va.count != vb.count || std::memcmp(va.data, vb.data, va.count * sizeof(float)) != 0) same = false;
        ++n;
    }
    if (compared) *compared = n;
    return same;
}

static void test_conv_backends() {
    CHECK(g_have_seed[0] && g_have_seed[1] && g_have_seed[2]);
    if (!(g_have_seed[0] && g_have_seed[1] && g_have_seed[2])) return;
    Executor direct, im2col;
    ExecutorOptions opt;
    opt.conv = ConvBackend::Im2Col;
    EXPECT_OK(Executor::create(model(), direct));  // default options = Direct
    EXPECT_OK(Executor::create(model(), im2col, opt));
    CHECK(direct.conv_backend() == ConvBackend::Direct && im2col.conv_backend() == ConvBackend::Im2Col);

    // The loader does not reject NaN/Inf weights (docs/CVRT_FORMAT.md: only an optional mode may), and bit-identity of the two
    // backends relies on finite weights and biases. Establish that this official model satisfies it.
    {
        bool finite_weights = true;
        u64 scanned = 0;
        for (const cm::TensorInfo& t : model().tensors()) {
            if (t.kind != cm::TensorKind::Constant) continue;
            const float* p = model().weight_data(t.id);
            if (p == nullptr) { finite_weights = false; continue; }
            for (u64 i = 0; i < t.num_elements; ++i) finite_weights = finite_weights && std::isfinite(p[i]);
            scanned += t.num_elements;
        }
        CHECK(finite_weights && scanned > 11000000);
    }

    // workspace: none for Direct; for Im2Col one buffer sized for the largest K*P of any Conv node, outside storage_bytes()
    u64 max_floats = 0;
    for (const cm::NodeInfo& nd : model().nodes()) {
        if (nd.op != cm::OpType::Conv) continue;
        u64 f = 0;
        EXPECT_OK(im2col_workspace_floats(shape_of_tensor(model().tensors()[nd.inputs[0]]), shape_of_tensor(model().tensors()[nd.inputs[1]]),
                                          std::get<cm::ConvAttrs>(nd.attrs), f));
        max_floats = std::max(max_floats, f);
    }
    CHECK(max_floats > 0 && direct.workspace_bytes() == 0 && ExecutorInspector::workspace(direct).empty());
    CHECK(im2col.workspace_bytes() == max_floats * sizeof(float) && ExecutorInspector::workspace(im2col).size() == max_floats);
    CHECK(im2col.storage_bytes() == direct.storage_bytes() && im2col.node_count() == 49);
    std::printf("  im2col workspace %llu floats = %llu bytes (one buffer shared by all 20 Conv nodes)\n", static_cast<unsigned long long>(max_floats),
                static_cast<unsigned long long>(im2col.workspace_bytes()));
    const float* ws_before = ExecutorInspector::workspace(im2col).data();

    const char* stage_files[] = {"stem_relu", "stem_maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool"};
    const u32 stage_ids[] = {kStemRelu, kStemPool, kLayer1, kLayer2, kLayer3, kLayer4, kAvgPool};
    for (int sd = 0; sd < 3; ++sd) {
        TensorView od, oi;
        EXPECT_OK(direct.run(view_of(g_seed[sd].input, input_shape()), od));
        EXPECT_OK(im2col.run(view_of(g_seed[sd].input, input_shape()), oi));
        u64 compared = 0;
        CHECK(all_tensors_identical(direct, im2col, &compared) && compared == 49);  // every intermediate, so non-Conv operators are untouched
        CHECK(bits_equal(copy_of(od), copy_of(oi)));
        const Err vs_direct = error_of(oi.data, copy_of(od));
        const Err vs_torch = error_of(oi.data, g_seed[sd].logits);
        std::printf("  seed %d: im2col vs direct max abs %.3e | im2col vs PyTorch logits max abs %.3e mean abs %.3e\n", sd, vs_direct.max_abs, vs_torch.max_abs, vs_torch.mean_abs);
        CHECK(vs_torch.max_abs < 1e-3 && argmax(oi.data, 1000) == argmax(g_seed[sd].logits.data(), 1000));
        if (sd == 0) {
            for (int i = 0; i < 7; ++i) {
                Npy ref;
                if (!read_npy(g_ref_dir + "/ref_0/" + stage_files[i] + ".npy", ref)) { CHECK(false); continue; }
                const TensorView v = ExecutorInspector::view(im2col, stage_ids[i]);
                CHECK(v.data != nullptr && v.count == ref.data.size());
                if (v.data == nullptr || v.count != ref.data.size()) continue;
                const Err e = error_of(v.data, ref.data);
                std::printf("    im2col seed 0 %-13s max abs %.3e  mean abs %.3e (vs PyTorch)\n", stage_files[i], e.max_abs, e.mean_abs);
                CHECK(e.max_abs < 1e-4);  // the same tolerance as the direct backend
            }
        }
    }
    CHECK(ExecutorInspector::workspace(im2col).data() == ws_before && im2col.workspace_bytes() == max_floats * sizeof(float));  // reused, never reallocated

    // real images: both backends agree with each other and with PyTorch
#ifdef NDEBUG
    const int n_images = 10;
#else
    const int n_images = 2;
#endif
    double worst = 0;
    int agree = 0, n = 0;
    for (int i = 0; i < n_images; ++i) {
        char idx[8];
        std::snprintf(idx, sizeof idx, "%02d", i);
        Case c;
        if (!load_case(g_img_dir + "/input_" + idx + ".npy", g_img_dir + "/logits_" + idx + ".npy", c)) { CHECK(false); continue; }
        TensorView od, oi;
        EXPECT_OK(direct.run(view_of(c.input, input_shape()), od));
        EXPECT_OK(im2col.run(view_of(c.input, input_shape()), oi));
        CHECK(bits_equal(copy_of(od), copy_of(oi)));
        worst = std::max(worst, error_of(oi.data, c.logits).max_abs);
        agree += argmax(oi.data, 1000) == argmax(c.logits.data(), 1000) && argmax(od.data, 1000) == argmax(oi.data, 1000);
        ++n;
    }
    std::printf("  %d real images: im2col worst max abs vs PyTorch %.3e, top-1 agreement (direct, im2col, PyTorch) %d/%d\n", n, worst, agree, n);
    CHECK(n == n_images && worst < 1e-3 && agree == n);

    // the im2col executor's input may not overlap its workspace; failure leaves no output view
    {
        const auto& wsv = ExecutorInspector::workspace(im2col);
        TensorView o;
        EXPECT_ERROR(im2col.run(TensorView{wsv.data(), input_shape(), 150528}, o), StatusCode::Aliasing, "workspace");
        CHECK(o.data == nullptr);
    }
    // profiling works with the im2col backend and changes no bit
    {
        TensorView o1, o2;
        EXPECT_OK(im2col.run(view_of(g_seed[0].input, input_shape()), o1));
        const Vec plain = copy_of(o1);
        EXPECT_OK(im2col.enable_profiling(true));
        EXPECT_OK(im2col.run(view_of(g_seed[0].input, input_shape()), o2));
        CHECK(bits_equal(plain, copy_of(o2)) && im2col.node_nanoseconds().size() == 49);
        EXPECT_OK(im2col.enable_profiling(false));
    }
    // moving keeps the backend and the workspace; a moved-from executor has none
    Executor moved = std::move(im2col);
    CHECK(moved.conv_backend() == ConvBackend::Im2Col && moved.workspace_bytes() == max_floats * sizeof(float) && im2col.workspace_bytes() == 0 && !im2col.valid());
    {
        TensorView o;
        EXPECT_OK(moved.run(view_of(g_seed[1].input, input_shape()), o));
        CHECK(error_of(o.data, g_seed[1].logits).max_abs < 1e-3);
    }
    // an unknown backend value is refused and the destination is untouched
    Executor target;
    ExecutorOptions bad;
    bad.conv = static_cast<ConvBackend>(7);
    EXPECT_ERROR(Executor::create(model(), target, bad), StatusCode::InvalidParameter, "backend");
    CHECK(!target.valid());
}

// ---------------------------------------------------------------- Phase 7: GEMM backends (blocked, packed)
static Executor make_executor(ConvBackend conv, GemmBackend gemm, const GemmTiles& tiles) {
    Executor e;
    ExecutorOptions o;
    o.conv = conv;
    o.gemm = gemm;
    o.tiles = tiles;
    EXPECT_OK(Executor::create(model(), e, o));
    return e;
}

static void test_gemm_backends() {
    CHECK(g_have_seed[0] && g_have_seed[1] && g_have_seed[2]);
    if (!(g_have_seed[0] && g_have_seed[1] && g_have_seed[2])) return;
    const GemmTiles dflt{};  // the library defaults
    GemmTiles odd{};         // unusual tiles that divide none of the layer dimensions
    odd.bm = 5; odd.bn = 100; odd.bk = 37; odd.nr = 8;
    GemmTiles stream{};
    stream.bm = 4; stream.bn = 1024; stream.bk = 64; stream.nr = 0;

    Executor ref = make_executor(ConvBackend::Im2Col, GemmBackend::RowAxpy, dflt);  // Phase 6 reference GEMM
    Executor blocked = make_executor(ConvBackend::Im2Col, GemmBackend::Blocked, dflt);
    Executor packed = make_executor(ConvBackend::Im2Col, GemmBackend::PackedBlocked, dflt);
    Executor blocked_odd = make_executor(ConvBackend::Im2Col, GemmBackend::Blocked, odd);
    Executor packed_odd = make_executor(ConvBackend::Im2Col, GemmBackend::PackedBlocked, odd);
    Executor blocked_stream = make_executor(ConvBackend::Im2Col, GemmBackend::Blocked, stream);
    const bool have_avx2 = avx2_supported();
    Executor avx2 = have_avx2 ? make_executor(ConvBackend::Im2Col, GemmBackend::Avx2Blocked, dflt) : Executor{};
    Executor avx2_odd = have_avx2 ? make_executor(ConvBackend::Im2Col, GemmBackend::Avx2Blocked, odd) : Executor{};
    std::printf("  AVX2 backend %s on this machine\n", have_avx2 ? "TESTED" : "NOT TESTED (no AVX2 support)");
    CHECK(!have_avx2 || (avx2.valid() && avx2_odd.valid() && avx2.gemm_backend() == GemmBackend::Avx2Blocked));
    CHECK(!have_avx2 || (avx2.workspace_bytes() == ref.workspace_bytes() && avx2.packed_weight_bytes() == 0 && avx2.storage_bytes() == ref.storage_bytes()));
    CHECK(ref.valid() && blocked.valid() && packed.valid() && blocked_odd.valid() && packed_odd.valid() && blocked_stream.valid());
    CHECK(ref.gemm_backend() == GemmBackend::RowAxpy && blocked.gemm_backend() == GemmBackend::Blocked && packed.gemm_backend() == GemmBackend::PackedBlocked);
    CHECK(packed_odd.gemm_tiles().bm == 5 && packed_odd.gemm_tiles().bn == 100 && packed_odd.gemm_tiles().bk == 37 && packed_odd.gemm_tiles().nr == 8);

    // memory: blocked kernels need no extra workspace; only PackedBlocked owns a copy of the Conv weights, padded to whole panels
    CHECK(blocked.workspace_bytes() == ref.workspace_bytes() && packed.workspace_bytes() == ref.workspace_bytes() && ref.workspace_bytes() > 0);
    CHECK(blocked.storage_bytes() == ref.storage_bytes() && packed.storage_bytes() == ref.storage_bytes());
    CHECK(ref.packed_weight_bytes() == 0 && blocked.packed_weight_bytes() == 0 && ref.packing_nanoseconds() == 0 && blocked.packing_nanoseconds() == 0);
    CHECK(ExecutorInspector::packed(ref).empty() && ExecutorInspector::packed(blocked).empty());
    auto expected_packed_bytes = [](u32 bm) {
        u64 floats = 0;
        for (const cm::NodeInfo& nd : model().nodes()) {
            if (nd.op != cm::OpType::Conv) continue;
            const Shape w = shape_of_tensor(model().tensors()[nd.inputs[1]]);
            u64 count = 0;
            element_count(w, count);
            const u64 cout = w.dims[0], k = count / cout;
            floats += ((cout + bm - 1) / bm) * bm * k;
        }
        return floats * sizeof(float);
    };
    CHECK(packed.packed_weight_bytes() == expected_packed_bytes(3) && packed_odd.packed_weight_bytes() == expected_packed_bytes(5));
    CHECK(packed.packing_nanoseconds() > 0 && ExecutorInspector::packed(packed).size() * sizeof(float) == packed.packed_weight_bytes());
    std::printf("  packed weights: %.2f MiB (bm=3), %.2f MiB (bm=5); packing took %.1f ms\n", static_cast<double>(packed.packed_weight_bytes()) / 1048576.0,
                static_cast<double>(packed_odd.packed_weight_bytes()) / 1048576.0, static_cast<double>(packed.packing_nanoseconds()) / 1e6);
    const float* packed_ptr = ExecutorInspector::packed(packed).data();
    const float* ws_ptr = ExecutorInspector::workspace(blocked).data();

    // synthetic inputs, seeds 0-2: every intermediate tensor (so every non-Conv operator too) and the logits are bit-identical to the reference
    // the first three run every seed; the rest run seed 0 only
    std::vector<Executor*> candidates = {&blocked, &packed};
    std::vector<const char*> names = {"blocked", "packed"};
    if (have_avx2) { candidates.push_back(&avx2); names.push_back("avx2"); }
    const int all_seeds = static_cast<int>(candidates.size());
    candidates.insert(candidates.end(), {&blocked_odd, &packed_odd, &blocked_stream});
    names.insert(names.end(), {"blocked (odd tiles)", "packed (odd tiles)", "blocked (streaming)"});
    if (have_avx2) { candidates.push_back(&avx2_odd); names.push_back("avx2 (odd tiles)"); }
    const int n_candidates = static_cast<int>(candidates.size());
    for (int sd = 0; sd < 3; ++sd) {
        TensorView orf;
        EXPECT_OK(ref.run(view_of(g_seed[sd].input, input_shape()), orf));
        const Vec ref_logits = copy_of(orf);
        for (int c = 0; c < n_candidates; ++c) {
            if (sd > 0 && c >= all_seeds) continue;  // the odd-tile and streaming variants run seed 0 only: they are slower and exercise the same code
            TensorView o;
            EXPECT_OK(candidates[c]->run(view_of(g_seed[sd].input, input_shape()), o));
            u64 compared = 0;
            CHECK(all_tensors_identical(ref, *candidates[c], &compared) && compared == 49);
            CHECK(bits_equal(copy_of(o), ref_logits));
            const Err vs_torch = error_of(o.data, g_seed[sd].logits);
            std::printf("  seed %d %-20s vs PyTorch logits: max abs %.3e mean abs %.3e; vs reference im2col: bit-identical\n", sd, names[c], vs_torch.max_abs, vs_torch.mean_abs);
            CHECK(vs_torch.max_abs < 1e-3 && argmax(o.data, 1000) == argmax(g_seed[sd].logits.data(), 1000));
        }
    }
#ifdef NDEBUG
    {   // the Direct backend too (slow in Debug, where it adds minutes; there it is covered through the identical Phase 6 comparison above)
        Executor direct = make_executor(ConvBackend::Direct, GemmBackend::RowAxpy, dflt);
        TensorView od, ob;
        EXPECT_OK(direct.run(view_of(g_seed[0].input, input_shape()), od));
        EXPECT_OK(blocked.run(view_of(g_seed[0].input, input_shape()), ob));
        CHECK(all_tensors_identical(direct, blocked) && bits_equal(copy_of(od), copy_of(ob)));
        if (have_avx2) {
            TensorView oa;
            EXPECT_OK(avx2.run(view_of(g_seed[0].input, input_shape()), oa));
            CHECK(all_tensors_identical(direct, avx2) && bits_equal(copy_of(od), copy_of(oa)));
        }
    }
#endif

    // intermediate stages vs PyTorch for the blocked and packed executors (seed 0), at the same tolerance as the other backends
    {
        const char* stage_files[] = {"stem_relu", "stem_maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool"};
        const u32 stage_ids[] = {kStemRelu, kStemPool, kLayer1, kLayer2, kLayer3, kLayer4, kAvgPool};
        TensorView o;
        EXPECT_OK(blocked.run(view_of(g_seed[0].input, input_shape()), o));
        EXPECT_OK(packed.run(view_of(g_seed[0].input, input_shape()), o));
        if (have_avx2) EXPECT_OK(avx2.run(view_of(g_seed[0].input, input_shape()), o));
        for (int i = 0; i < 7; ++i) {
            Npy r;
            if (!read_npy(g_ref_dir + "/ref_0/" + stage_files[i] + ".npy", r)) { CHECK(false); continue; }
            std::vector<Executor*> staged = {&blocked, &packed};
            if (have_avx2) staged.push_back(&avx2);
            for (Executor* e : staged) {
                const TensorView v = ExecutorInspector::view(*e, stage_ids[i]);
                CHECK(v.data != nullptr && v.count == r.data.size());
                if (v.data == nullptr || v.count != r.data.size()) continue;
                const Err er = error_of(v.data, r.data);
                if (e == &blocked) std::printf("    blocked seed 0 %-13s max abs %.3e mean abs %.3e (vs PyTorch)\n", stage_files[i], er.max_abs, er.mean_abs);
                CHECK(er.max_abs < 1e-4);
            }
        }
    }

    // real images
#ifdef NDEBUG
    const int n_images = 10;
#else
    const int n_images = 2;
#endif
    int agree = 0, n = 0;
    double worst = 0;
    for (int i = 0; i < n_images; ++i) {
        char idx[8];
        std::snprintf(idx, sizeof idx, "%02d", i);
        Case c;
        if (!load_case(g_img_dir + "/input_" + idx + ".npy", g_img_dir + "/logits_" + idx + ".npy", c)) { CHECK(false); continue; }
        TensorView orf, ob, op;
        EXPECT_OK(ref.run(view_of(c.input, input_shape()), orf));
        EXPECT_OK(blocked.run(view_of(c.input, input_shape()), ob));
        EXPECT_OK(packed.run(view_of(c.input, input_shape()), op));
        CHECK(bits_equal(copy_of(orf), copy_of(ob)) && bits_equal(copy_of(orf), copy_of(op)));
        if (have_avx2) {
            TensorView oa;
            EXPECT_OK(avx2.run(view_of(c.input, input_shape()), oa));
            CHECK(bits_equal(copy_of(orf), copy_of(oa)) && argmax(oa.data, 1000) == argmax(c.logits.data(), 1000));
            worst = std::max(worst, error_of(oa.data, c.logits).max_abs);
        }
        worst = std::max(worst, std::max(error_of(ob.data, c.logits).max_abs, error_of(op.data, c.logits).max_abs));
        agree += argmax(ob.data, 1000) == argmax(c.logits.data(), 1000) && argmax(op.data, 1000) == argmax(c.logits.data(), 1000) && argmax(orf.data, 1000) == argmax(ob.data, 1000);
        ++n;
    }
    std::printf("  %d real images: blocked and packed worst max abs vs PyTorch %.3e, top-1 agreement (reference, blocked, packed, PyTorch) %d/%d\n", n, worst, agree, n);
    CHECK(n == n_images && worst < 1e-3 && agree == n);

    // repeated inference reuses the workspace and the packed weights; nothing is reallocated
    CHECK(ExecutorInspector::packed(packed).data() == packed_ptr && ExecutorInspector::workspace(blocked).data() == ws_ptr);

    // the input may not overlap the workspace of a blocked executor; no output view is left
    {
        const auto& wsv = ExecutorInspector::workspace(blocked);
        TensorView o;
        EXPECT_ERROR(blocked.run(TensorView{wsv.data(), input_shape(), 150528}, o), StatusCode::Aliasing, "workspace");
        CHECK(o.data == nullptr);
    }
    // profiling changes no bit with a blocked GEMM
    {
        TensorView o1, o2;
        EXPECT_OK(blocked.run(view_of(g_seed[1].input, input_shape()), o1));
        const Vec plain = copy_of(o1);
        EXPECT_OK(blocked.enable_profiling(true));
        EXPECT_OK(blocked.run(view_of(g_seed[1].input, input_shape()), o2));
        CHECK(bits_equal(plain, copy_of(o2)) && blocked.node_nanoseconds().size() == 49);
        EXPECT_OK(blocked.enable_profiling(false));
    }
    // moving carries the backend, the tiles and the packed weights; the moved-from executor owns none of them
    {
        const u64 pbytes = packed.packed_weight_bytes();
        Executor moved = std::move(packed);
        CHECK(moved.gemm_backend() == GemmBackend::PackedBlocked && moved.packed_weight_bytes() == pbytes && ExecutorInspector::packed(moved).data() == packed_ptr);
        CHECK(packed.packed_weight_bytes() == 0 && packed.packing_nanoseconds() == 0 && packed.gemm_backend() == GemmBackend::RowAxpy && !packed.valid());
        TensorView o;
        EXPECT_OK(moved.run(view_of(g_seed[2].input, input_shape()), o));
        CHECK(error_of(o.data, g_seed[2].logits).max_abs < 1e-3);
    }
    // Phase 8: AVX2 behaviours: profiling, moves, repeated runs, simulated unsupported hardware, rejected combinations
    {
        ExecutorOptions o;
        o.conv = ConvBackend::Im2Col;
        o.gemm = GemmBackend::Avx2Blocked;
        {
            ScopedAvx2Disable off;  // a machine without AVX2 (simulated): construction is refused cleanly, the destination untouched
            Executor target;
            EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::Unsupported, "AVX2");
            CHECK(!target.valid());
            if (have_avx2) {  // an executor built earlier cannot run the AVX2 kernel either: clean error, no output view, no crash
                TensorView out;
                EXPECT_ERROR(avx2.run(view_of(g_seed[0].input, input_shape()), out), StatusCode::Unsupported, "AVX2");
                CHECK(out.data == nullptr);
            }
            Executor still_ok = make_executor(ConvBackend::Im2Col, GemmBackend::Blocked, dflt);  // other backends are unaffected
            CHECK(still_ok.valid());
        }
        if (have_avx2) {
            TensorView o1, o2;
            EXPECT_OK(avx2.run(view_of(g_seed[1].input, input_shape()), o1));  // works again once the simulation ends
            const Vec plain = copy_of(o1);
            EXPECT_OK(avx2.enable_profiling(true));
            EXPECT_OK(avx2.run(view_of(g_seed[1].input, input_shape()), o2));
            CHECK(bits_equal(plain, copy_of(o2)) && avx2.node_nanoseconds().size() == 49);
            EXPECT_OK(avx2.enable_profiling(false));
            const float* ws = ExecutorInspector::workspace(avx2).data();
            Executor moved = std::move(avx2);
            CHECK(moved.gemm_backend() == GemmBackend::Avx2Blocked && moved.valid() && !avx2.valid() && avx2.gemm_backend() == GemmBackend::RowAxpy);
            CHECK(ExecutorInspector::workspace(moved).data() == ws);
            TensorView o3;
            EXPECT_OK(moved.run(view_of(g_seed[2].input, input_shape()), o3));
            CHECK(error_of(o3.data, g_seed[2].logits).max_abs < 1e-3);
            avx2 = std::move(moved);  // and back: the executor stays usable
            EXPECT_OK(avx2.run(view_of(g_seed[2].input, input_shape()), o3));
            CHECK(error_of(o3.data, g_seed[2].logits).max_abs < 1e-3);
        }
        Executor target;
        ExecutorOptions bad = o;
        bad.conv = ConvBackend::Direct;
        EXPECT_ERROR(Executor::create(model(), target, bad), StatusCode::InvalidParameter, "Im2Col");
        bad = o;
        bad.tiles.nr = 0;  // the streaming kernel is not part of the AVX2 backend
        if (have_avx2) EXPECT_ERROR(Executor::create(model(), target, bad), StatusCode::InvalidParameter, "nr");
        bad = o;
        bad.tiles.bm = 9;
        if (have_avx2) EXPECT_ERROR(Executor::create(model(), target, bad), StatusCode::InvalidParameter, "bm");
        CHECK(!target.valid());
        ExecutorOptions defaults;
        CHECK(defaults.gemm == GemmBackend::RowAxpy && defaults.conv == ConvBackend::Direct && defaults.tiles.bm == 3 && defaults.tiles.bn == 128 &&
              defaults.tiles.bk == 512 && defaults.tiles.nr == 16);  // the Phase 7 tile configuration is unchanged
    }
    // invalid option combinations are refused and leave the destination untouched
    {
        Executor target;
        ExecutorOptions o;
        o.conv = ConvBackend::Direct;
        o.gemm = GemmBackend::Blocked;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "Im2Col");
        o.gemm = GemmBackend::PackedBlocked;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "Im2Col");
        o.conv = ConvBackend::Im2Col;
        o.gemm = static_cast<GemmBackend>(9);
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "GEMM backend");
        o.gemm = GemmBackend::Blocked;
        o.tiles.bm = 0;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "bm");
        o.tiles = GemmTiles{};
        o.tiles.bm = 9;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "bm");
        o.tiles = GemmTiles{};
        o.tiles.nr = 12;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "nr");
        o.gemm = GemmBackend::PackedBlocked;
        o.tiles = GemmTiles{};
        o.tiles.bk = 0;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "bk");
        CHECK(!target.valid());
        // the default options are unchanged: Direct convolution, row-axpy GEMM
        ExecutorOptions defaults;
        CHECK(defaults.conv == ConvBackend::Direct && defaults.gemm == GemmBackend::RowAxpy);
    }
}

// Phase 9: the optimised im2col kernel, split-phase profiling, and their option handling
static Executor make_executor_i(GemmBackend gemm, Im2ColKernel k, const GemmTiles& tiles) {
    ExecutorOptions o;
    o.conv = ConvBackend::Im2Col;
    o.gemm = gemm;
    o.tiles = tiles;
    o.im2col = k;
    Executor e;
    const Status s = Executor::create(model(), e, o);
    if (!s.ok()) std::printf("test bug: cannot create executor: %s\n", s.what());
    return e;
}

static void test_im2col_kernels() {
    CHECK(g_have_seed[0] && g_have_seed[1] && g_have_seed[2]);
    if (!(g_have_seed[0] && g_have_seed[1] && g_have_seed[2])) return;
    const GemmTiles dflt{};
    const bool have_avx2 = avx2_supported();
    struct Pair { const char* name; GemmBackend g; };
    std::vector<Pair> pairs = {{"rowaxpy", GemmBackend::RowAxpy}, {"blocked", GemmBackend::Blocked}};
    if (have_avx2) pairs.push_back({"avx2", GemmBackend::Avx2Blocked});
    for (const Pair& p : pairs) {
        Executor ref = make_executor_i(p.g, Im2ColKernel::Reference, dflt);
        Executor opt = make_executor_i(p.g, Im2ColKernel::Optimised, dflt);
        CHECK(ref.valid() && opt.valid() && ref.im2col_kernel() == Im2ColKernel::Reference && opt.im2col_kernel() == Im2ColKernel::Optimised);
        CHECK(opt.workspace_bytes() == ref.workspace_bytes() && opt.storage_bytes() == ref.storage_bytes() && opt.packed_weight_bytes() == ref.packed_weight_bytes());
        for (int sd = 0; sd < 3; ++sd) {
            TensorView a, b;
            EXPECT_OK(ref.run(view_of(g_seed[sd].input, input_shape()), a));
            EXPECT_OK(opt.run(view_of(g_seed[sd].input, input_shape()), b));
            u64 compared = 0;
            CHECK(all_tensors_identical(ref, opt, &compared) && compared == 49);  // every intermediate tensor, not only the logits
            CHECK(bits_equal(copy_of(a), copy_of(b)));
            CHECK(error_of(b.data, g_seed[sd].logits).max_abs < 1e-3);
        }
        // repeated runs: workspace is reused and the result is stable
        const float* ws = ExecutorInspector::workspace(opt).data();
        TensorView b1, b2;
        EXPECT_OK(opt.run(view_of(g_seed[0].input, input_shape()), b1));
        const Vec first = copy_of(b1);
        EXPECT_OK(opt.run(view_of(g_seed[1].input, input_shape()), b2));
        EXPECT_OK(opt.run(view_of(g_seed[0].input, input_shape()), b1));
        CHECK(bits_equal(first, copy_of(b1)) && ExecutorInspector::workspace(opt).data() == ws);
        std::printf("  %-8s optimised im2col vs reference im2col: all 49 tensors bit-identical, seeds 0-2\n", p.name);
    }
#ifdef NDEBUG
    {   // the Direct convolution (no im2col at all) agrees with the optimised path too
        Executor direct = make_executor(ConvBackend::Direct, GemmBackend::RowAxpy, dflt);
        Executor opt = make_executor_i(GemmBackend::Blocked, Im2ColKernel::Optimised, dflt);
        TensorView a, b;
        EXPECT_OK(direct.run(view_of(g_seed[0].input, input_shape()), a));
        EXPECT_OK(opt.run(view_of(g_seed[0].input, input_shape()), b));
        CHECK(all_tensors_identical(direct, opt) && bits_equal(copy_of(a), copy_of(b)));
    }
#endif
    // real images
    {
#ifdef NDEBUG
        const int n_images = 10;
#else
        const int n_images = 2;
#endif
        Executor ref = make_executor_i(GemmBackend::Blocked, Im2ColKernel::Reference, dflt);
        Executor opt = make_executor_i(GemmBackend::Blocked, Im2ColKernel::Optimised, dflt);
        Executor opt_avx2 = have_avx2 ? make_executor_i(GemmBackend::Avx2Blocked, Im2ColKernel::Optimised, dflt) : Executor{};
        int agree = 0;
        for (int i = 0; i < n_images; ++i) {
            char idx[8];
            std::snprintf(idx, sizeof idx, "%02d", i);
            Case c;
            if (!load_case(g_img_dir + "/input_" + idx + ".npy", g_img_dir + "/logits_" + idx + ".npy", c)) { CHECK(false); continue; }
            TensorView a, b, d;
            EXPECT_OK(ref.run(view_of(c.input, input_shape()), a));
            EXPECT_OK(opt.run(view_of(c.input, input_shape()), b));
            CHECK(bits_equal(copy_of(a), copy_of(b)));
            if (have_avx2) {
                EXPECT_OK(opt_avx2.run(view_of(c.input, input_shape()), d));
                CHECK(bits_equal(copy_of(a), copy_of(d)));
            }
            agree += argmax(b.data, 1000) == argmax(c.logits.data(), 1000) && argmax(a.data, 1000) == argmax(b.data, 1000);
        }
        std::printf("  %d real images: optimised im2col bit-identical to reference; top-1 agreement with PyTorch %d/%d\n", n_images, agree, n_images);
        CHECK(agree == n_images);
    }
    // split-phase profiling: Conv nodes get im2col and GEMM times, others none; no bit changes; the unprofiled path leaves the vectors empty
    {
        Executor ex = make_executor_i(GemmBackend::Blocked, Im2ColKernel::Optimised, dflt);
        TensorView a, b;
        EXPECT_OK(ex.run(view_of(g_seed[1].input, input_shape()), a));
        const Vec plain = copy_of(a);
        CHECK(ex.node_im2col_nanoseconds().empty() && ex.node_gemm_nanoseconds().empty());
        EXPECT_OK(ex.enable_profiling(true));
        EXPECT_OK(ex.run(view_of(g_seed[1].input, input_shape()), b));
        CHECK(bits_equal(plain, copy_of(b)));
        CHECK(ex.node_im2col_nanoseconds().size() == 49 && ex.node_gemm_nanoseconds().size() == 49 && ex.node_nanoseconds().size() == 49);
        int convs = 0;
        bool consistent = true, others_zero = true;
        for (size_t i = 0; i < model().nodes().size(); ++i) {
            const bool is_conv = model().nodes()[i].op == cm::OpType::Conv;
            if (is_conv) {
                ++convs;
                consistent = consistent && ex.node_im2col_nanoseconds()[i] > 0 && ex.node_gemm_nanoseconds()[i] > 0 &&
                             ex.node_im2col_nanoseconds()[i] + ex.node_gemm_nanoseconds()[i] <= ex.node_nanoseconds()[i];  // the parts sit inside the node's own time
            } else {
                others_zero = others_zero && ex.node_im2col_nanoseconds()[i] == 0 && ex.node_gemm_nanoseconds()[i] == 0;
            }
        }
        CHECK(convs == 20 && consistent && others_zero);
        const float* ws = ExecutorInspector::workspace(ex).data();
        Executor moved = std::move(ex);  // the profile vectors and the kernel choice travel with the executor
        CHECK(moved.im2col_kernel() == Im2ColKernel::Optimised && moved.node_im2col_nanoseconds().size() == 49 && ExecutorInspector::workspace(moved).data() == ws);
        CHECK(ex.im2col_kernel() == Im2ColKernel::Reference && !ex.valid());
        TensorView c;
        EXPECT_OK(moved.run(view_of(g_seed[1].input, input_shape()), c));
        CHECK(bits_equal(plain, copy_of(c)));
        EXPECT_OK(moved.enable_profiling(false));
        CHECK(moved.node_im2col_nanoseconds().empty());
    }
    // the Direct backend has no im2col: a kernel choice is refused; an unknown value too; defaults are unchanged
    {
        Executor target;
        ExecutorOptions o;
        o.conv = ConvBackend::Direct;
        o.im2col = Im2ColKernel::Optimised;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "Im2Col");
        o.conv = ConvBackend::Im2Col;
        o.im2col = static_cast<Im2ColKernel>(7);
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "im2col kernel");
        CHECK(!target.valid());
        ExecutorOptions defaults;
        CHECK(defaults.im2col == Im2ColKernel::Reference);
    }
    // unsupported hardware: the optimised im2col is plain C++ and keeps working with AVX2 simulated off; the AVX2 GEMM still refuses cleanly
    {
        ScopedAvx2Disable off;
        Executor e = make_executor_i(GemmBackend::Blocked, Im2ColKernel::Optimised, dflt);
        TensorView o;
        CHECK(e.valid());
        EXPECT_OK(e.run(view_of(g_seed[0].input, input_shape()), o));
        CHECK(error_of(o.data, g_seed[0].logits).max_abs < 1e-3);
        ExecutorOptions opt;
        opt.conv = ConvBackend::Im2Col;
        opt.gemm = GemmBackend::Avx2Blocked;
        opt.im2col = Im2ColKernel::Optimised;
        Executor target;
        EXPECT_ERROR(Executor::create(model(), target, opt), StatusCode::Unsupported, "AVX2");
    }
}

// Phase 10: MaxPool kernels (independent of the convolution and GEMM backends)
static Executor make_executor_mp(ConvBackend conv, GemmBackend gemm, Im2ColKernel im2col, MaxPoolKernel mp) {
    ExecutorOptions o;
    o.conv = conv;
    o.gemm = gemm;
    o.im2col = im2col;
    o.maxpool = mp;
    Executor e;
    const Status s = Executor::create(model(), e, o);
    if (!s.ok()) std::printf("test bug: cannot create executor: %s\n", s.what());
    return e;
}

static void test_maxpool_kernels() {
    CHECK(g_have_seed[0] && g_have_seed[1] && g_have_seed[2]);
    if (!(g_have_seed[0] && g_have_seed[1] && g_have_seed[2])) return;
    const bool have_avx2 = avx2_supported();
    const GemmBackend fast_gemm = have_avx2 ? GemmBackend::Avx2Blocked : GemmBackend::Blocked;
    const ExecutorOptions defaults;
    CHECK(defaults.maxpool == MaxPoolKernel::Reference && defaults.conv == ConvBackend::Direct && defaults.im2col == Im2ColKernel::Reference);

    // the reference: Blocked GEMM, Phase 6 im2col, original MaxPool; every candidate must reproduce every tensor of it bit for bit
    Executor ref = make_executor_mp(ConvBackend::Im2Col, GemmBackend::Blocked, Im2ColKernel::Reference, MaxPoolKernel::Reference);
    struct Cand { const char* name; Executor ex; };
    std::vector<Cand> cands;
    cands.push_back({"blocked + optimised maxpool", make_executor_mp(ConvBackend::Im2Col, GemmBackend::Blocked, Im2ColKernel::Reference, MaxPoolKernel::Optimised)});
    cands.push_back({"phase9 stack + optimised maxpool", make_executor_mp(ConvBackend::Im2Col, fast_gemm, Im2ColKernel::Optimised, MaxPoolKernel::Optimised)});
    cands.push_back({"phase9 stack + reference maxpool", make_executor_mp(ConvBackend::Im2Col, fast_gemm, Im2ColKernel::Optimised, MaxPoolKernel::Reference)});
    if (have_avx2) {
        cands.push_back({"blocked + avx2 maxpool", make_executor_mp(ConvBackend::Im2Col, GemmBackend::Blocked, Im2ColKernel::Reference, MaxPoolKernel::Avx2)});
        cands.push_back({"phase9 stack + avx2 maxpool", make_executor_mp(ConvBackend::Im2Col, fast_gemm, Im2ColKernel::Optimised, MaxPoolKernel::Avx2)});
    }
    CHECK(ref.valid() && ref.maxpool_kernel() == MaxPoolKernel::Reference);
    for (Cand& c : cands) {
        CHECK(c.ex.valid());
        CHECK(c.ex.storage_bytes() == ref.storage_bytes() && c.ex.packed_weight_bytes() == ref.packed_weight_bytes());  // no extra memory
    }
    CHECK(cands[0].ex.maxpool_kernel() == MaxPoolKernel::Optimised);
    CHECK(cands[1].ex.workspace_bytes() == ref.workspace_bytes());
    for (int sd = 0; sd < 3; ++sd) {
        TensorView orf;
        EXPECT_OK(ref.run(view_of(g_seed[sd].input, input_shape()), orf));
        const Vec ref_logits = copy_of(orf);
        for (Cand& c : cands) {
            TensorView o;
            EXPECT_OK(c.ex.run(view_of(g_seed[sd].input, input_shape()), o));
            u64 compared = 0;
            CHECK(all_tensors_identical(ref, c.ex, &compared) && compared == 49);  // every intermediate tensor, the pooled one included
            CHECK(bits_equal(copy_of(o), ref_logits));
            CHECK(error_of(o.data, g_seed[sd].logits).max_abs < 1e-3);
        }
        std::printf("  seed %d: %zu MaxPool/GEMM/im2col stacks, all 49 tensors and the logits bit-identical to the reference\n", sd, cands.size());
    }
#ifdef NDEBUG
    {   // the Direct convolution with a different MaxPool kernel: independent of the convolution backend
        Executor direct_ref = make_executor_mp(ConvBackend::Direct, GemmBackend::RowAxpy, Im2ColKernel::Reference, MaxPoolKernel::Reference);
        Executor direct_opt = make_executor_mp(ConvBackend::Direct, GemmBackend::RowAxpy, Im2ColKernel::Reference, MaxPoolKernel::Optimised);
        TensorView a, b, c;
        EXPECT_OK(direct_ref.run(view_of(g_seed[0].input, input_shape()), a));
        EXPECT_OK(direct_opt.run(view_of(g_seed[0].input, input_shape()), b));
        EXPECT_OK(ref.run(view_of(g_seed[0].input, input_shape()), c));  // the tensors of `ref` hold the last input it ran: bring it to seed 0 too
        CHECK(all_tensors_identical(direct_ref, direct_opt) && all_tensors_identical(direct_ref, ref) && bits_equal(copy_of(a), copy_of(b)));
        CHECK(direct_opt.maxpool_kernel() == MaxPoolKernel::Optimised && direct_opt.conv_backend() == ConvBackend::Direct);
    }
#endif
    // real images
    {
#ifdef NDEBUG
        const int n_images = 10;
#else
        const int n_images = 2;
#endif
        int agree = 0;
        for (int i = 0; i < n_images; ++i) {
            char idx[8];
            std::snprintf(idx, sizeof idx, "%02d", i);
            Case c;
            if (!load_case(g_img_dir + "/input_" + idx + ".npy", g_img_dir + "/logits_" + idx + ".npy", c)) { CHECK(false); continue; }
            TensorView orf;
            EXPECT_OK(ref.run(view_of(c.input, input_shape()), orf));
            const Vec ref_logits = copy_of(orf);
            bool all_same = true;
            for (Cand& cd : cands) {
                TensorView o;
                EXPECT_OK(cd.ex.run(view_of(c.input, input_shape()), o));
                all_same = all_same && bits_equal(copy_of(o), ref_logits);
            }
            CHECK(all_same);
            agree += argmax(orf.data, 1000) == argmax(c.logits.data(), 1000);
        }
        std::printf("  %d real images: every MaxPool stack bit-identical to the reference; top-1 agreement with PyTorch %d/%d\n", n_images, agree, n_images);
        CHECK(agree == n_images);
    }
    // profiling: bit-identical, the MaxPool node is timed; moves carry the kernel; repeated runs
    {
        Executor& ex = cands[1].ex;
        TensorView a, b;
        EXPECT_OK(ex.run(view_of(g_seed[1].input, input_shape()), a));
        const Vec plain = copy_of(a);
        EXPECT_OK(ex.enable_profiling(true));
        EXPECT_OK(ex.run(view_of(g_seed[1].input, input_shape()), b));
        CHECK(bits_equal(plain, copy_of(b)) && ex.node_nanoseconds().size() == 49);
        u64 pool_ns = 0;
        int pools = 0;
        for (size_t i = 0; i < model().nodes().size(); ++i)
            if (model().nodes()[i].op == cm::OpType::MaxPool) { pool_ns = ex.node_nanoseconds()[i]; ++pools; }
        CHECK(pools == 1 && pool_ns > 0);
        EXPECT_OK(ex.enable_profiling(false));
        const float* ws = ExecutorInspector::workspace(ex).data();
        Executor moved = std::move(ex);
        CHECK(moved.maxpool_kernel() == MaxPoolKernel::Optimised && ex.maxpool_kernel() == MaxPoolKernel::Reference && !ex.valid());
        CHECK(ExecutorInspector::workspace(moved).data() == ws);
        TensorView c1, c2;
        EXPECT_OK(moved.run(view_of(g_seed[1].input, input_shape()), c1));
        EXPECT_OK(moved.run(view_of(g_seed[0].input, input_shape()), c2));
        EXPECT_OK(moved.run(view_of(g_seed[1].input, input_shape()), c1));
        CHECK(bits_equal(plain, copy_of(c1)) && ExecutorInspector::workspace(moved).data() == ws);
        ex = std::move(moved);  // and back
        CHECK(ex.valid() && ex.maxpool_kernel() == MaxPoolKernel::Optimised);
    }
    // rejected options leave the destination untouched
    {
        Executor target;
        ExecutorOptions o;
        o.maxpool = static_cast<MaxPoolKernel>(7);
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "MaxPool kernel");
        CHECK(!target.valid());
    }
    // simulated hardware without AVX2: creating an AVX2 MaxPool executor is refused; the portable kernel is unaffected
    {
        ScopedAvx2Disable off;
        Executor target;
        ExecutorOptions o;
        o.maxpool = MaxPoolKernel::Avx2;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::Unsupported, "AVX2");
        CHECK(!target.valid());
        if (have_avx2) {  // an executor built earlier cannot run the AVX2 MaxPool now: clean error, no output view, no crash
            TensorView out;
            EXPECT_ERROR(cands.back().ex.run(view_of(g_seed[0].input, input_shape()), out), StatusCode::Unsupported, "AVX2");
            CHECK(out.data == nullptr);
        }
        Executor still_ok = make_executor_mp(ConvBackend::Im2Col, GemmBackend::Blocked, Im2ColKernel::Reference, MaxPoolKernel::Optimised);
        TensorView out;
        CHECK(still_ok.valid());
        EXPECT_OK(still_ok.run(view_of(g_seed[0].input, input_shape()), out));
        CHECK(error_of(out.data, g_seed[0].logits).max_abs < 1e-3);
    }
    if (have_avx2) {
        TensorView out;
        EXPECT_OK(cands.back().ex.run(view_of(g_seed[0].input, input_shape()), out));  // works again once the simulation ends
        CHECK(error_of(out.data, g_seed[0].logits).max_abs < 1e-3);
    }
}

// Phase 11: the fused im2col + blocked GEMM convolution backend
static Executor make_executor_f(GemmBackend gemm, u32 bn = 0, u32 bk = 0, const GemmTiles& tiles = GemmTiles{}) {
    ExecutorOptions o;
    o.conv = ConvBackend::FusedIm2ColGemm;
    o.gemm = gemm;
    o.tiles = tiles;
    o.panel_bn = bn;
    o.panel_bk = bk;
    Executor e;
    const Status s = Executor::create(model(), e, o);
    if (!s.ok()) std::printf("test bug: cannot create fused executor: %s\n", s.what());
    return e;
}

static void test_fused_conv() {
    CHECK(g_have_seed[0] && g_have_seed[1] && g_have_seed[2]);
    if (!(g_have_seed[0] && g_have_seed[1] && g_have_seed[2])) return;
    const bool have_avx2 = avx2_supported();
    struct Cfg { const char* name; GemmBackend fused, ref; u32 bn, bk; };
    std::vector<Cfg> cfgs = {{"blocked", GemmBackend::Blocked, GemmBackend::Blocked, 0, 0},
                             {"blocked odd panel 100x37", GemmBackend::Blocked, GemmBackend::Blocked, 100, 37},
                             {"packed", GemmBackend::PackedBlocked, GemmBackend::Blocked, 0, 0}};
    if (have_avx2) { cfgs.push_back({"avx2", GemmBackend::Avx2Blocked, GemmBackend::Avx2Blocked, 0, 0}); cfgs.push_back({"avx2 panel 64x256", GemmBackend::Avx2Blocked, GemmBackend::Avx2Blocked, 64, 256}); }
    for (const Cfg& c : cfgs) {
        Executor ref = make_executor_i(c.ref, Im2ColKernel::Reference, GemmTiles{});
        Executor fused = make_executor_f(c.fused, c.bn, c.bk);
        CHECK(ref.valid() && fused.valid() && fused.conv_backend() == ConvBackend::FusedIm2ColGemm);
        CHECK(fused.panel_bn() == (c.bn ? c.bn : kDefaultPanelBn) && fused.panel_bk() == (c.bk ? c.bk : kDefaultPanelBk));
        CHECK(fused.workspace_bytes() > 0 && fused.workspace_bytes() <= std::size_t{fused.panel_bn()} * fused.panel_bk() * sizeof(float));
        CHECK(fused.workspace_bytes() < ref.workspace_bytes());
        for (int sd = 0; sd < 3; ++sd) {
            TensorView a, b;
            EXPECT_OK(ref.run(view_of(g_seed[sd].input, input_shape()), a));
            EXPECT_OK(fused.run(view_of(g_seed[sd].input, input_shape()), b));
            u64 compared = 0;
            CHECK(all_tensors_identical(ref, fused, &compared) && compared == 49);
            CHECK(bits_equal(copy_of(a), copy_of(b)) && argmax(a.data, 1000) == argmax(b.data, 1000));
            CHECK(error_of(b.data, g_seed[sd].logits).max_abs < 1e-3);
        }
        const float* ws = ExecutorInspector::workspace(fused).data();
        TensorView b1, b2;
        EXPECT_OK(fused.run(view_of(g_seed[0].input, input_shape()), b1));
        const Vec first = copy_of(b1);
        EXPECT_OK(fused.run(view_of(g_seed[1].input, input_shape()), b2));
        EXPECT_OK(fused.run(view_of(g_seed[0].input, input_shape()), b1));
        CHECK(bits_equal(first, copy_of(b1)) && ExecutorInspector::workspace(fused).data() == ws);
        std::printf("  %-26s fused vs full-matrix im2col: all 49 tensors bit-identical, seeds 0-2; workspace %zu B\n", c.name, fused.workspace_bytes());
    }
#ifdef NDEBUG
    {
        Executor direct = make_executor(ConvBackend::Direct, GemmBackend::RowAxpy, GemmTiles{});
        Executor fused = make_executor_f(have_avx2 ? GemmBackend::Avx2Blocked : GemmBackend::Blocked);
        TensorView a, b;
        EXPECT_OK(direct.run(view_of(g_seed[0].input, input_shape()), a));
        EXPECT_OK(fused.run(view_of(g_seed[0].input, input_shape()), b));
        CHECK(all_tensors_identical(direct, fused) && bits_equal(copy_of(a), copy_of(b)));
    }
#endif
    {   // real images
#ifdef NDEBUG
        const int n_images = 10;
#else
        const int n_images = 2;
#endif
        Executor ref = make_executor_i(GemmBackend::Blocked, Im2ColKernel::Reference, GemmTiles{});
        Executor fb = make_executor_f(GemmBackend::Blocked);
        Executor fa = have_avx2 ? make_executor_f(GemmBackend::Avx2Blocked) : Executor{};
        int agree = 0;
        for (int i = 0; i < n_images; ++i) {
            char idx[8];
            std::snprintf(idx, sizeof idx, "%02d", i);
            Case c;
            if (!load_case(g_img_dir + "/input_" + idx + ".npy", g_img_dir + "/logits_" + idx + ".npy", c)) { CHECK(false); continue; }
            TensorView a, b, d;
            EXPECT_OK(ref.run(view_of(c.input, input_shape()), a));
            EXPECT_OK(fb.run(view_of(c.input, input_shape()), b));
            CHECK(bits_equal(copy_of(a), copy_of(b)));
            if (have_avx2) { EXPECT_OK(fa.run(view_of(c.input, input_shape()), d)); CHECK(bits_equal(copy_of(a), copy_of(d))); }
            agree += argmax(b.data, 1000) == argmax(c.logits.data(), 1000) && argmax(a.data, 1000) == argmax(b.data, 1000);
        }
        std::printf("  %d real images: fused bit-identical to the full-matrix path; top-1 agreement with PyTorch %d/%d\n", n_images, agree, n_images);
        CHECK(agree == n_images);
    }
    {   // profiling and moves
        Executor ex = make_executor_f(GemmBackend::Blocked, 100, 37);
        TensorView a, b;
        EXPECT_OK(ex.run(view_of(g_seed[1].input, input_shape()), a));
        const Vec plain = copy_of(a);
        CHECK(ex.node_im2col_nanoseconds().empty());
        EXPECT_OK(ex.enable_profiling(true));
        EXPECT_OK(ex.run(view_of(g_seed[1].input, input_shape()), b));
        CHECK(bits_equal(plain, copy_of(b)));
        int convs = 0;
        bool consistent = true, others_zero = true;
        for (size_t i = 0; i < model().nodes().size(); ++i) {
            if (model().nodes()[i].op == cm::OpType::Conv) {
                ++convs;
                consistent = consistent && ex.node_im2col_nanoseconds()[i] > 0 && ex.node_gemm_nanoseconds()[i] > 0 &&
                             ex.node_im2col_nanoseconds()[i] + ex.node_gemm_nanoseconds()[i] <= ex.node_nanoseconds()[i];
            } else {
                others_zero = others_zero && ex.node_im2col_nanoseconds()[i] == 0 && ex.node_gemm_nanoseconds()[i] == 0;
            }
        }
        CHECK(convs == 20 && consistent && others_zero);
        const float* ws = ExecutorInspector::workspace(ex).data();
        const size_t wb = ex.workspace_bytes();
        Executor moved = std::move(ex);
        CHECK(moved.conv_backend() == ConvBackend::FusedIm2ColGemm && moved.panel_bn() == 100 && moved.panel_bk() == 37 && moved.workspace_bytes() == wb);
        CHECK(ExecutorInspector::workspace(moved).data() == ws && !ex.valid() && ex.panel_bn() == 0 && ex.panel_bk() == 0);
        TensorView c;
        EXPECT_OK(moved.run(view_of(g_seed[1].input, input_shape()), c));
        CHECK(bits_equal(plain, copy_of(c)));
    }
    {   // feeding the executor's own storage back in is refused
        Executor ex = make_executor_f(GemmBackend::Blocked);
        TensorView out, res;
        EXPECT_OK(ex.run(view_of(g_seed[0].input, input_shape()), res));
        const TensorView stem = ExecutorInspector::view(ex, 43);
        TensorView fake;
        CHECK(make_view(stem.data, input_shape(), fake).ok());
        EXPECT_ERROR(ex.run(fake, out), StatusCode::Aliasing, "storage");
    }
    {   // rejected combinations and defaults
        Executor target;
        ExecutorOptions o;
        CHECK(o.panel_bn == 0 && o.panel_bk == 0 && o.conv == ConvBackend::Direct && o.gemm == GemmBackend::RowAxpy && o.im2col == Im2ColKernel::Reference);
        o.conv = ConvBackend::FusedIm2ColGemm;
        o.gemm = GemmBackend::RowAxpy;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "fused");
        o.gemm = GemmBackend::Blocked;
        o.im2col = Im2ColKernel::Optimised;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "Im2Col");
        o.im2col = Im2ColKernel::Reference;
        o.panel_bn = kMaxGemmTile + 1;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "panel");
        o.panel_bn = 0;
        o.panel_bk = kMaxGemmTile + 1;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "panel");
        o.panel_bk = 0;
        o.conv = ConvBackend::Im2Col;
        o.panel_bn = 64;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "fused");
        o.conv = ConvBackend::Direct;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::InvalidParameter, "fused");
        o.panel_bn = 0;
        o.conv = static_cast<ConvBackend>(9);
        CHECK(!Executor::create(model(), target, o).ok());
        CHECK(!target.valid());
    }
    if (have_avx2) {   // simulated hardware without AVX2: create refuses, the portable fused backend is unaffected
        ScopedAvx2Disable off;
        ExecutorOptions o;
        o.conv = ConvBackend::FusedIm2ColGemm;
        o.gemm = GemmBackend::Avx2Blocked;
        Executor target;
        EXPECT_ERROR(Executor::create(model(), target, o), StatusCode::Unsupported, "AVX2");
        Executor ok = make_executor_f(GemmBackend::Blocked);
        TensorView out;
        EXPECT_OK(ok.run(view_of(g_seed[0].input, input_shape()), out));
        CHECK(error_of(out.data, g_seed[0].logits).max_abs < 1e-3);
    }
    if (have_avx2) {   // an existing AVX2 fused executor refuses to run on unsupported hardware and exposes no output
        Executor ex = make_executor_f(GemmBackend::Avx2Blocked);
        {
            ScopedAvx2Disable off;
            TensorView out;
            EXPECT_ERROR(ex.run(view_of(g_seed[0].input, input_shape()), out), StatusCode::Unsupported, "AVX2");
            CHECK(out.data == nullptr);
        }
        TensorView out;
        EXPECT_OK(ex.run(view_of(g_seed[0].input, input_shape()), out));
        CHECK(error_of(out.data, g_seed[0].logits).max_abs < 1e-3);
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: test_executor <resnet18.cvrt> <reference-dir> <real-images-dir>\n");
        return 2;
    }
    g_model_path = argv[1];
    g_ref_dir = argv[2];
    g_img_dir = argv[3];
    g_load = cm::load_model(g_model_path);
    if (!g_load.ok()) {
        std::printf("cannot load %s: %s\n", g_model_path.c_str(), g_load.error.describe().c_str());
        return 2;
    }
    for (int s = 0; s < 3; ++s) {
        g_have_seed[s] = load_case(g_ref_dir + "/input_" + std::to_string(s) + ".npy", g_ref_dir + "/ref_" + std::to_string(s) + "/logits.npy", g_seed[s]);
        if (!g_have_seed[s]) std::printf("cannot read seed %d reference tensors under %s\n", s, g_ref_dir.c_str());
    }

    struct Group { const char* name; void (*fn)(); };
    const Group groups[] = {
        {"construction", test_construction},
        {"input validation", test_input_validation},
        {"full network vs PyTorch", test_full_network},
        {"real images vs PyTorch", test_real_images},
        {"repeated execution", test_repeated_execution},
        {"storage and aliasing", test_storage_and_aliasing},
        {"error propagation", test_error_paths},
        {"conv backends", test_conv_backends},
        {"gemm backends", test_gemm_backends},
        {"im2col kernels", test_im2col_kernels},
        {"maxpool kernels", test_maxpool_kernels},
        {"fused conv", test_fused_conv},
    };
    for (const Group& g : groups) {
        ++g_groups;
        const int before = g_failures;
        g_current = g.name;
        g.fn();
        std::printf("%-26s %s\n", g.name, g_failures == before ? "ok" : "FAILED");
    }
    std::printf("\n%d groups, %d checks, %d failures\n", g_groups, g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
