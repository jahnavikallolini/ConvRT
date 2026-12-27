#include "runtime/executor.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <new>
#include <string>
#include <variant>

#include "runtime/cpu_features.h"
#include "runtime/model_bridge.h"
#include "runtime/operators/operators.h"

namespace convrt::runtime {

namespace cm = convrt::model;

namespace detail {
Status checked_float_bytes(std::uint64_t count, std::uint64_t& bytes) noexcept {
    if (count > UINT64_MAX / sizeof(float) || count * sizeof(float) > static_cast<std::uint64_t>(SIZE_MAX)) {
        return make_error(StatusCode::InvalidShape, "Executor", "%llu elements do not fit in a byte count", static_cast<unsigned long long>(count));
    }
    bytes = count * sizeof(float);
    return {};
}
}  // namespace detail

const char* to_string(MemoryStrategy strategy) noexcept {
    switch (strategy) {
        case MemoryStrategy::Separate: return "separate";
        case MemoryStrategy::Planned: return "planned";
    }
    return "unknown";
}

namespace {

constexpr const char* kOp = "Executor";

template <class A>
const A* attrs_of(const cm::NodeInfo& nd) noexcept {
    return std::get_if<A>(&nd.attrs);
}

// Prefix an operator/validation error with where it happened; the error code is preserved.
Status in_node(const Status& st, const cm::NodeInfo& nd) noexcept {
    return make_error(st.code, kOp, "node %u (%s, output tensor %u): %s", nd.index, to_string(nd.op), nd.output, st.message);
}

// Result shape of one node from the declared shapes of its inputs; also checks the attributes the operator supports.
Status infer_shape(const cm::NodeInfo& nd, const std::vector<Shape>& shapes, Shape& out) noexcept {
    const Shape& x = shapes[nd.inputs[0]];
    switch (nd.op) {
        case cm::OpType::Conv: {
            const auto* a = attrs_of<cm::ConvAttrs>(nd);
            if (a == nullptr) break;
            const Shape& w = shapes[nd.inputs[1]];
            const Status st = conv_output_shape(x, w, *a, out);
            if (!st.ok()) return st;
            if (shapes[nd.inputs[2]] != shape_of({w.dims[0]})) {
                return make_error(StatusCode::ShapeMismatch, "Conv", "bias %s must be [%u]", describe(shapes[nd.inputs[2]]).text, w.dims[0]);
            }
            return {};
        }
        case cm::OpType::Relu:
            out = x;
            return {};
        case cm::OpType::Add:
            if (x != shapes[nd.inputs[1]]) {
                return make_error(StatusCode::ShapeMismatch, "Add", "shapes %s and %s differ", describe(x).text, describe(shapes[nd.inputs[1]]).text);
            }
            out = x;
            return {};
        case cm::OpType::MaxPool: {
            const auto* a = attrs_of<cm::MaxPoolAttrs>(nd);
            if (a == nullptr) break;
            return maxpool_output_shape(x, *a, out);
        }
        case cm::OpType::Gemm: {
            const auto* a = attrs_of<cm::GemmAttrs>(nd);
            if (a == nullptr) break;
            return gemm_output_shape(x, shapes[nd.inputs[1]], shapes[nd.inputs[2]], *a, out);
        }
        case cm::OpType::ReduceMean: {
            const auto* a = attrs_of<cm::ReduceMeanAttrs>(nd);
            if (a == nullptr) break;
            return reduce_mean_output_shape(x, *a, out);
        }
        case cm::OpType::Reshape: {
            const auto* a = attrs_of<cm::ReshapeAttrs>(nd);
            if (a == nullptr) break;
            const Status st = reshape_target_shape(*a, out);
            if (!st.ok()) return st;
            u64 in_n = 0, out_n = 0;
            element_count(x, in_n);
            element_count(out, out_n);
            if (in_n != out_n) {
                return make_error(StatusCode::ShapeMismatch, "Reshape", "target %s changes the element count of %s", describe(out).text, describe(x).text);
            }
            return {};
        }
    }
    return make_error(StatusCode::Unsupported, kOp, "unsupported operator or attribute type");
}

// The planner's view of a model whose nodes and shapes build() has already validated.
Status describe_graph(const cm::Model& m, const std::vector<Shape>& shapes, PlanGraph& g) {
    g.tensors.resize(shapes.size());
    for (std::size_t id = 0; id < shapes.size(); ++id) {
        u64 count = 0;
        element_count(shapes[id], count);
        const Status st = detail::checked_float_bytes(count, g.tensors[id].bytes);
        if (!st.ok()) return st;
        switch (m.tensors()[id].kind) {
            case cm::TensorKind::GraphInput: g.tensors[id].kind = PlanKind::External; break;
            case cm::TensorKind::Constant: g.tensors[id].kind = PlanKind::Constant; break;
            case cm::TensorKind::GraphOutput: g.tensors[id].kind = PlanKind::Output; break;
            case cm::TensorKind::Intermediate: g.tensors[id].kind = PlanKind::Intermediate; break;
        }
    }
    g.nodes.reserve(m.nodes().size());
    for (const cm::NodeInfo& nd : m.nodes()) {
        PlanNode p;
        p.inputs = nd.inputs;
        p.num_inputs = nd.num_inputs;
        p.output = nd.output;
        p.alias = nd.op == cm::OpType::Reshape;
        g.nodes.push_back(p);
    }
    return {};
}

}  // namespace

// ------------------------------------------------------------------------------------ construction
Status Executor::create(const cm::Model& model, Executor& out, const ExecutorOptions& options) noexcept {
    try {
        Executor e;
        const Status st = e.build(model, options);
        if (!st.ok()) return st;
        out = std::move(e);
        return {};
    } catch (const std::bad_alloc&) {
        return make_error(StatusCode::OutOfMemory, kOp, "out of memory while allocating intermediate storage");
    } catch (...) {
        return make_error(StatusCode::Unsupported, kOp, "unexpected failure while building the executor");
    }
}

Status Executor::build(const cm::Model& m, const ExecutorOptions& options) {
    if (options.conv != ConvBackend::Direct && options.conv != ConvBackend::Im2Col && options.conv != ConvBackend::FusedIm2ColGemm) {
        return make_error(StatusCode::InvalidParameter, kOp, "unknown convolution backend");
    }
    backend_ = options.conv;
    if (!gemm_is_known(options.gemm)) {
        return make_error(StatusCode::InvalidParameter, kOp, "unknown GEMM backend");
    }
    const bool fused = options.conv == ConvBackend::FusedIm2ColGemm;
    if (options.gemm != GemmBackend::RowAxpy && options.conv != ConvBackend::Im2Col && !fused) {
        return make_error(StatusCode::InvalidParameter, kOp, "a blocked GEMM backend needs the Im2Col or the fused convolution backend");
    }
    if (fused && options.gemm == GemmBackend::RowAxpy) {
        return make_error(StatusCode::InvalidParameter, kOp, "the fused convolution backend needs a blocked GEMM (any backend except RowAxpy): RowAxpy streams whole rows and has no panel form");
    }
    if (!fused && (options.panel_bn != 0 || options.panel_bk != 0)) {
        return make_error(StatusCode::InvalidParameter, kOp, "panel sizes need the fused convolution backend");
    }
    if (fused) {
        panel_bn_ = options.panel_bn != 0 ? options.panel_bn : kDefaultPanelBn;
        panel_bk_ = options.panel_bk != 0 ? options.panel_bk : kDefaultPanelBk;
        if (panel_bn_ > kMaxGemmTile) return make_error(StatusCode::InvalidParameter, kOp, "panel bn=%u is outside [1, %u]", panel_bn_, kMaxGemmTile);
        if (panel_bk_ > kMaxGemmTile) return make_error(StatusCode::InvalidParameter, kOp, "panel bk=%u is outside [1, %u]", panel_bk_, kMaxGemmTile);
    } else {
        panel_bn_ = panel_bk_ = 0;
    }
    if (options.im2col != Im2ColKernel::Reference && options.im2col != Im2ColKernel::Optimised) {
        return make_error(StatusCode::InvalidParameter, kOp, "unknown im2col kernel");
    }
    if (options.im2col != Im2ColKernel::Reference && options.conv != ConvBackend::Im2Col) {
        return make_error(StatusCode::InvalidParameter, kOp, "an im2col kernel option needs the Im2Col convolution backend");
    }
    im2col_kernel_ = options.im2col;
    if (options.maxpool != MaxPoolKernel::Reference && options.maxpool != MaxPoolKernel::Optimised && options.maxpool != MaxPoolKernel::Avx2) {
        return make_error(StatusCode::InvalidParameter, kOp, "unknown MaxPool kernel");
    }
    if (options.maxpool == MaxPoolKernel::Avx2 && !avx2_supported()) {
        return make_error(StatusCode::Unsupported, kOp, "the AVX2 MaxPool kernel needs a CPU and OS with AVX2 and YMM state support");
    }
    maxpool_kernel_ = options.maxpool;
    if (options.memory != MemoryStrategy::Separate && options.memory != MemoryStrategy::Planned) {
        return make_error(StatusCode::InvalidParameter, kOp, "unknown memory strategy");
    }
    memory_ = options.memory;
    if (options.threads < 1 || options.threads > kMaxWorkers) {
        return make_error(StatusCode::InvalidParameter, kOp, "threads=%u is outside [1, %u]", options.threads, kMaxWorkers);
    }
    if (options.threads > 1 && options.conv == ConvBackend::Direct) {
        return make_error(StatusCode::InvalidParameter, kOp, "more than one thread needs the Im2Col or the fused convolution backend");
    }
    if (!schedule_is_known(options.schedule)) return make_error(StatusCode::InvalidParameter, kOp, "unknown schedule");
    affinity_ = options.affinity.strategy;
    schedule_ = options.schedule;
    gemm_ = options.gemm;
    tiles_ = options.tiles;
    if (gemm_ != GemmBackend::RowAxpy) {
        const Status ts = validate_tiles(tiles_);
        if (!ts.ok()) return ts;
    }
    if (gemm_wants_fma(gemm_)) (void)fma_supported();  // the one-time CPU detection happens here and not in the first run() (it allocates in Debug builds)
    if (gemm_needs_avx2(gemm_)) {
        if (!avx2_supported()) return make_error(StatusCode::Unsupported, kOp, "the AVX2 GEMM backend needs a CPU and OS with AVX2 and YMM state support");
        if (tiles_.nr != 8 && tiles_.nr != 16) return make_error(StatusCode::InvalidParameter, kOp, "the AVX2 GEMM backend needs tile nr 8 or 16, got %u", tiles_.nr);
    }
    if (m.empty() || m.nodes().empty()) {
        return make_error(StatusCode::InvalidParameter, kOp, "model is empty (default-constructed or moved-from)");
    }
    const auto& tensors = m.tensors();
    const std::size_t n = tensors.size();
    model_ = nullptr;  // only set once everything below has succeeded

    shapes_.assign(n, Shape{});
    views_.assign(n, TensorView{});
    storage_.assign(n, std::vector<float>{});
    for (std::size_t id = 0; id < n; ++id) {
        shapes_[id] = shape_of_tensor(tensors[id]);
        const Status st = validate_shape(shapes_[id], kOp);
        if (!st.ok()) return make_error(st.code, kOp, "tensor %zu: %s", id, st.message);
    }

    input_id_ = m.input_tensor_id();
    output_id_ = m.output_tensor_id();
    if (input_id_ >= n || output_id_ >= n || input_id_ == output_id_ ||
        tensors[input_id_].kind != cm::TensorKind::GraphInput || tensors[output_id_].kind != cm::TensorKind::GraphOutput) {
        return make_error(StatusCode::InvalidParameter, kOp, "model input/output tensor ids are not a GRAPH_INPUT/GRAPH_OUTPUT pair");
    }
    input_shape_ = shapes_[input_id_];
    output_shape_ = shapes_[output_id_];

    // Constants are views into the model's weight block, resolved once and never copied.
    std::vector<char> defined(n, 0);
    defined[input_id_] = 1;
    for (std::size_t id = 0; id < n; ++id) {
        if (tensors[id].kind != cm::TensorKind::Constant) continue;
        const Status st = weight_view(m, static_cast<cm::u32>(id), views_[id]);
        if (!st.ok()) return st;
        defined[id] = 1;
    }

    // Walk the nodes in file order (the format guarantees topological order); check every reference and shape and
    // allocate each node's output, so that run() can neither discover a structural problem nor allocate.
    std::uint64_t total_bytes = 0;
    std::uint64_t workspace_floats = 0;  // largest im2col matrix over all Conv nodes (they run one at a time)
    std::uint64_t packed_floats = 0;     // sum of the packed weight matrices of all Conv nodes (PackedBlocked)
    packed_.clear();
    packed_offset_.assign(m.nodes().size(), ~std::uint64_t{0});
    packed_base_ = 0;
    packing_ns_ = 0;
    for (const cm::NodeInfo& nd : m.nodes()) {
        static constexpr cm::u32 kArity[8] = {0, 3, 1, 2, 1, 3, 1, 1};  // by OpType: Conv 3, Relu 1, Add 2, MaxPool 1, Gemm 3, ReduceMean 1, Reshape 1
        const auto op_index = static_cast<cm::u32>(nd.op);
        if (op_index < 1 || op_index > 7 || nd.num_inputs != kArity[op_index]) {
            return in_node(make_error(StatusCode::InvalidParameter, kOp, "wrong input count %u for this operator", nd.num_inputs), nd);
        }
        for (cm::u32 i = 0; i < nd.num_inputs; ++i) {
            const cm::u32 id = nd.inputs[i];
            if (id >= n || !defined[id]) {
                return in_node(make_error(StatusCode::InvalidParameter, kOp, "input %u (tensor %u) is missing or not produced by an earlier node", i, id), nd);
            }
        }
        if (nd.output >= n || defined[nd.output] || (tensors[nd.output].kind != cm::TensorKind::Intermediate &&
                                                       tensors[nd.output].kind != cm::TensorKind::GraphOutput)) {
            return in_node(make_error(StatusCode::InvalidParameter, kOp, "output tensor is invalid or already produced"), nd);
        }
        Shape expect;
        Status st = infer_shape(nd, shapes_, expect);
        if (!st.ok()) return in_node(st, nd);
        if (expect != shapes_[nd.output]) {
            return in_node(make_error(StatusCode::ShapeMismatch, kOp, "operator produces %s but the model declares %s", describe(expect).text,
                                      describe(shapes_[nd.output]).text), nd);
        }
        if (nd.op == cm::OpType::Conv && (backend_ == ConvBackend::Im2Col || backend_ == ConvBackend::FusedIm2ColGemm)) {
            u64 floats = 0;
            st = backend_ == ConvBackend::FusedIm2ColGemm
                     ? fused_parallel_workspace_floats(shapes_[nd.inputs[0]], shapes_[nd.inputs[1]], *attrs_of<cm::ConvAttrs>(nd), panel_bn_, panel_bk_, options.threads, floats)
                     : im2col_workspace_floats(shapes_[nd.inputs[0]], shapes_[nd.inputs[1]], *attrs_of<cm::ConvAttrs>(nd), floats);
            if (!st.ok()) return in_node(st, nd);
            workspace_floats = std::max(workspace_floats, floats);
            if (gemm_is_packed(gemm_)) {
                u64 pf = 0, wcount = 0;
                element_count(shapes_[nd.inputs[1]], wcount);
                const u64 wcout = shapes_[nd.inputs[1]].dims[0];
                if (nd.index >= packed_offset_.size() || packed_offset_[nd.index] != ~std::uint64_t{0}) {
                    return in_node(make_error(StatusCode::InvalidParameter, kOp, "node index %u is out of range or repeated", nd.index), nd);
                }
                st = gemm_packed_floats(wcout, wcount / wcout, tiles_.bm, pf);
                if (!st.ok()) return in_node(st, nd);
                if (gemm_is_packed_avx2(gemm_)) pf = (pf + 15) / 16 * 16;  // every matrix starts on a cache line (pf <= 2^64/4, cannot wrap)
                if (pf > UINT64_MAX / sizeof(float) - packed_floats) return in_node(make_error(StatusCode::InvalidShape, kOp, "total packed weight size overflows"), nd);
                packed_offset_[nd.index] = packed_floats;
                packed_floats += pf;
            }
        }
        if (nd.op != cm::OpType::Reshape) {  // Reshape outputs alias their input and need no storage
            u64 count = 0, bytes = 0;
            element_count(shapes_[nd.output], count);
            st = detail::checked_float_bytes(count, bytes);
            if (!st.ok()) return in_node(st, nd);
            if (bytes > UINT64_MAX - total_bytes) return in_node(make_error(StatusCode::InvalidShape, kOp, "total storage size overflows"), nd);
            total_bytes += bytes;
            if (memory_ == MemoryStrategy::Separate) storage_[nd.output].assign(static_cast<std::size_t>(count), 0.0f);  // may throw bad_alloc: handled in create()
        }
        defined[nd.output] = 1;
    }
    for (std::size_t id = 0; id < n; ++id) {
        if (!defined[id]) return make_error(StatusCode::InvalidParameter, kOp, "tensor %zu is never produced", id);
    }
    if (memory_ == MemoryStrategy::Planned) {
        PlanGraph graph;
        Status ps = describe_graph(m, shapes_, graph);
        if (ps.ok()) ps = plan_memory(graph, plan_);
        if (ps.ok()) ps = verify_plan(graph, plan_);  // an independent check: a planner defect must surface here, not as wrong results
        if (!ps.ok()) return ps;
        arena_ = cm::AlignedBuffer::allocate(static_cast<std::size_t>(plan_.arena_bytes));
        if (arena_.empty()) return make_error(StatusCode::OutOfMemory, kOp, "cannot allocate the %llu-byte tensor arena", static_cast<unsigned long long>(plan_.arena_bytes));
        std::memset(arena_.data(), 0, arena_.size());  // like the separate buffers: pages are touched here, not in the first run()
        total_bytes = plan_.arena_bytes;
    }
    if (workspace_floats > 0) {
        std::uint64_t bytes = 0;
        const Status ws = detail::checked_float_bytes(workspace_floats, bytes);
        if (!ws.ok()) return ws;
        workspace_.assign(static_cast<std::size_t>(workspace_floats), 0.0f);  // may throw bad_alloc: handled in create()
    }
    if (packed_floats > 0) {
        std::uint64_t bytes = 0;
        const bool blocks = gemm_is_packed_avx2(gemm_);
        if (blocks) packed_floats += 15;  // room to align the first matrix; checked below
        const Status ps = detail::checked_float_bytes(packed_floats, bytes);
        if (!ps.ok()) return ps;
        packed_.assign(static_cast<std::size_t>(packed_floats), 0.0f);  // may throw bad_alloc: handled in create()
        if (blocks) packed_base_ = (64 - reinterpret_cast<std::uintptr_t>(packed_.data()) % 64) % 64 / sizeof(float);
        const u32 pack_bk = backend_ == ConvBackend::FusedIm2ColGemm ? panel_bk_ : tiles_.bk;  // the reduction block the loop nest will use
        const auto t0 = std::chrono::steady_clock::now();
        for (const cm::NodeInfo& nd : m.nodes()) {
            if (nd.op != cm::OpType::Conv) continue;
            const TensorView& w = views_[nd.inputs[1]];
            const u64 cout = w.shape.dims[0], k = w.count / cout;
            u64 pf = 0;
            Status st = gemm_packed_floats(cout, k, tiles_.bm, pf);
            if (!st.ok()) return in_node(st, nd);
            float* const dst = packed_.data() + packed_base_ + packed_offset_[nd.index];
            st = blocks ? gemm_pack_weights_blocks(w.data, cout, k, tiles_.bm, pack_bk, dst, pf) : gemm_pack_weights(w.data, cout, k, tiles_.bm, dst, pf);
            if (!st.ok()) return in_node(st, nd);
        }
        packing_ns_ = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    const Status tp = create_pool(options);  // last: no thread is started for a configuration that fails above
    if (!tp.ok()) return tp;
    storage_bytes_ = total_bytes;
    model_ = &m;
    return {};
}

Status Executor::create_pool(const ExecutorOptions& options) {
    pool_.reset();
    const bool pinned = options.affinity.strategy != platform::CoreAffinity::Default || options.affinity.mask != 0 || options.affinity.group != 0;
    if (options.threads == 1 && !pinned) return {};
    ThreadPoolOptions po;
    po.workers = options.threads;
    po.spin_us = options.spin_us;
    if (pinned) {  // the topology is only queried when it is needed
        std::string why;
        const platform::AffinityError e = platform::select_processors(platform::detect_cpu_topology(), options.affinity, options.threads, po.pins, why);
        if (e != platform::AffinityError::None) {
            return make_error(e == platform::AffinityError::NotSupported ? StatusCode::Unsupported : StatusCode::InvalidParameter, kOp, "%s", why.c_str());
        }
    }
    return ThreadPool::create(po, pool_);
}

// ------------------------------------------------------------------------------------ execution
Status Executor::run(const TensorView& input, TensorView& output) noexcept {
    if (pool_ == nullptr || pool_->caller_pin() == nullptr) return run_graph(input, output);
    platform::ScopedThreadAffinity pin;  // restored on every return
    unsigned long error = 0;
    if (!pin.pin(*pool_->caller_pin(), error)) {
        output = TensorView{};
        return make_error(StatusCode::Unsupported, kOp, "the calling thread could not be pinned to its processor (Windows error %lu)", error);
    }
    return run_graph(input, output);
}

Status Executor::run_graph(const TensorView& input, TensorView& output) noexcept {
    output = TensorView{};
    if (profiling_) {  // also when the run is rejected below
        std::fill(node_ns_.begin(), node_ns_.end(), std::uint64_t{0});
        std::fill(node_im2col_ns_.begin(), node_im2col_ns_.end(), std::uint64_t{0});
        std::fill(node_gemm_ns_.begin(), node_gemm_ns_.end(), std::uint64_t{0});
        if (pool_) pool_->reset_stats();
    }
    if (!valid()) return make_error(StatusCode::InvalidParameter, kOp, "executor is not initialised (use Executor::create)");

    Status st = validate_view(input, kOp, "input");
    if (!st.ok()) return st;
    if (input.shape != input_shape_) {
        return make_error(StatusCode::ShapeMismatch, kOp, "input shape %s, the model requires %s", describe(input.shape).text, describe(input_shape_).text);
    }
    if (!workspace_.empty() && ranges_overlap(input.data, input.count, workspace_.data(), workspace_.size())) {
        return make_error(StatusCode::Aliasing, kOp, "input overlaps the executor's workspace");
    }
    if (!arena_.empty() && ranges_overlap(input.data, input.count, reinterpret_cast<const float*>(arena_.data()), arena_.size() / sizeof(float))) {
        return make_error(StatusCode::Aliasing, kOp, "input overlaps executor-owned storage (e.g. a previous output)");
    }
    for (const auto& buf : storage_) {  // feeding a view of a previous result back in would let the run overwrite its own input
        if (!buf.empty() && ranges_overlap(input.data, input.count, buf.data(), buf.size())) {
            return make_error(StatusCode::Aliasing, kOp, "input overlaps executor-owned storage (e.g. a previous output)");
        }
    }

    // Forget everything from the previous run except the constants, so no stale tensor can be consumed.
    const auto& tensors = model_->tensors();
    for (std::size_t id = 0; id < views_.size(); ++id) {
        if (tensors[id].kind != cm::TensorKind::Constant) views_[id] = TensorView{};
    }
    views_[input_id_] = input;

    std::size_t position = 0;
    for (const cm::NodeInfo& nd : model_->nodes()) {
        if (profiling_) {
            const auto t0 = std::chrono::steady_clock::now();
            st = execute_node(nd);
            const auto t1 = std::chrono::steady_clock::now();
            node_ns_[position] = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        } else {
            st = execute_node(nd);
        }
        if (memory_ == MemoryStrategy::Planned && st.ok()) drop_finished_views(nd, position);
        ++position;
        if (!st.ok()) {
            for (std::size_t id = 0; id < views_.size(); ++id) {
                if (tensors[id].kind != cm::TensorKind::Constant) views_[id] = TensorView{};
            }
            return st;
        }
    }
    if (views_[output_id_].data == nullptr) return make_error(StatusCode::InvalidParameter, kOp, "the graph output was not produced");
    output = views_[output_id_];
    return {};
}

bool Executor::fma_active() const noexcept { return valid() && gemm_wants_fma(gemm_) && fma_supported(); }

Status Executor::enable_profiling(bool on) noexcept {
    if (!valid()) return make_error(StatusCode::InvalidParameter, kOp, "executor is not initialised (use Executor::create)");
    try {
        node_ns_.assign(on ? model_->nodes().size() : 0, 0);
        node_im2col_ns_.assign(on ? model_->nodes().size() : 0, 0);
        node_gemm_ns_.assign(on ? model_->nodes().size() : 0, 0);
    } catch (const std::bad_alloc&) {
        return make_error(StatusCode::OutOfMemory, kOp, "out of memory while allocating the profile");
    }
    profiling_ = on;
    if (pool_) pool_->enable_stats(on);
    return {};
}

// Planned storage only: a tensor's memory may be reused after its last reader, so its view is cleared at that point. A read after release would
// then fail with NullPointer in execute_node() instead of silently using another tensor's data.
void Executor::drop_finished_views(const cm::NodeInfo& nd, std::size_t position) noexcept {
    const auto drop = [&](cm::u32 id) {
        const TensorAllocation& t = plan_.tensors[id];
        if (t.planned && t.last_use == position) views_[id] = TensorView{};
    };
    for (cm::u32 i = 0; i < nd.num_inputs; ++i) drop(nd.inputs[i]);
    drop(nd.output);  // a result nobody reads
}

Status Executor::execute_node(const cm::NodeInfo& nd) noexcept {
    TensorView in[3];
    for (cm::u32 i = 0; i < nd.num_inputs; ++i) {
        in[i] = views_[nd.inputs[i]];
        if (in[i].data == nullptr) {
            return in_node(make_error(StatusCode::NullPointer, kOp, "input %u (tensor %u) has no data", i, nd.inputs[i]), nd);
        }
    }

    if (nd.op == cm::OpType::Reshape) {  // zero-copy: the result is a new view of the input's storage
        const auto* a = attrs_of<cm::ReshapeAttrs>(nd);
        if (a == nullptr) return in_node(make_error(StatusCode::Unsupported, kOp, "unexpected attribute type"), nd);
        TensorView v;
        const Status st = reshape(in[0], *a, v);
        if (!st.ok()) return in_node(st, nd);
        if (v.shape != shapes_[nd.output]) return in_node(make_error(StatusCode::ShapeMismatch, kOp, "reshape result differs from the declared shape"), nd);
        views_[nd.output] = v;
        return {};
    }

    float* data = nullptr;
    u64 capacity = 0;
    if (memory_ == MemoryStrategy::Planned) {
        const TensorAllocation& t = plan_.tensors[nd.output];
        data = reinterpret_cast<float*>(arena_.data() + t.offset);
        capacity = t.bytes / sizeof(float);
    } else {
        data = storage_[nd.output].data();
        capacity = storage_[nd.output].size();
    }
    u64 count = 0;
    element_count(shapes_[nd.output], count);
    if (capacity != count) return in_node(make_error(StatusCode::InvalidShape, kOp, "storage holds %llu elements but the shape needs %llu", static_cast<unsigned long long>(capacity), static_cast<unsigned long long>(count)), nd);
    const MutableTensorView y{data, shapes_[nd.output], count};
    Status st;
    switch (nd.op) {
        case cm::OpType::Conv: {
            const auto* a = attrs_of<cm::ConvAttrs>(nd);
            if (a == nullptr) return in_node(make_error(StatusCode::Unsupported, kOp, "unexpected attribute type"), nd);
            if (backend_ == ConvBackend::FusedIm2ColGemm) {
                FusedSelection fsel;
                fsel.backend = gemm_;
                fsel.tiles = tiles_;
                fsel.panel_bn = panel_bn_;
                fsel.panel_bk = panel_bk_;
                fsel.parallel.pool = pool_.get();
                fsel.parallel.schedule = schedule_;
                if (gemm_is_packed(gemm_)) {
                    u64 pf = 0;
                    const u64 cout = in[1].shape.dims[0];
                    if (!gemm_packed_floats(cout, in[1].count / cout, tiles_.bm, pf).ok() || nd.index >= packed_offset_.size() || packed_offset_[nd.index] > packed_.size() - packed_base_ ||
                        pf > packed_.size() - packed_base_ - packed_offset_[nd.index]) {
                        return in_node(make_error(StatusCode::InvalidParameter, kOp, "packed weights are missing for this node"), nd);
                    }
                    fsel.packed = packed_.data() + packed_base_ + packed_offset_[nd.index];
                    fsel.packed_count = pf;
                }
                ConvPhaseTimes phase;
                if (profiling_ && nd.index < node_im2col_ns_.size()) fsel.times = &phase;
                st = conv_fused(in[0], in[1], in[2], *a, y, workspace_.data(), workspace_.size(), fsel);
                if (fsel.times != nullptr) {
                    node_im2col_ns_[nd.index] = phase.im2col_ns;  // panel generation
                    node_gemm_ns_[nd.index] = phase.gemm_ns;      // zeroing + panel GEMM + bias
                }
            } else if (backend_ == ConvBackend::Im2Col) {
                GemmSelection sel;
                sel.backend = gemm_;
                sel.tiles = tiles_;
                sel.im2col = im2col_kernel_;
                sel.parallel.pool = pool_.get();
                sel.parallel.schedule = schedule_;
                if (gemm_is_packed(gemm_)) {
                    u64 pf = 0;
                    const u64 cout = in[1].shape.dims[0];
                    if (!gemm_packed_floats(cout, in[1].count / cout, tiles_.bm, pf).ok() || nd.index >= packed_offset_.size() || packed_offset_[nd.index] > packed_.size() - packed_base_ ||
                        pf > packed_.size() - packed_base_ - packed_offset_[nd.index]) {
                        return in_node(make_error(StatusCode::InvalidParameter, kOp, "packed weights are missing for this node"), nd);
                    }
                    sel.packed = packed_.data() + packed_base_ + packed_offset_[nd.index];
                    sel.packed_count = pf;
                }
                ConvPhaseTimes phase;  // plain stack object; only handed to the convolution when profiling
                if (profiling_ && nd.index < node_im2col_ns_.size()) sel.times = &phase;
                st = conv_im2col(in[0], in[1], in[2], *a, y, workspace_.data(), workspace_.size(), sel);
                if (sel.times != nullptr) {
                    node_im2col_ns_[nd.index] = phase.im2col_ns;
                    node_gemm_ns_[nd.index] = phase.gemm_ns;
                }
            } else {
                st = conv(in[0], in[1], in[2], *a, y);
            }
            break;
        }
        case cm::OpType::Relu: st = relu(in[0], y); break;
        case cm::OpType::Add: st = add(in[0], in[1], y); break;
        case cm::OpType::MaxPool: {
            const auto* a = attrs_of<cm::MaxPoolAttrs>(nd);
            if (a == nullptr) return in_node(make_error(StatusCode::Unsupported, kOp, "unexpected attribute type"), nd);
            st = maxpool_run(maxpool_kernel_, in[0], *a, y);
            break;
        }
        case cm::OpType::Gemm: {
            const auto* a = attrs_of<cm::GemmAttrs>(nd);
            if (a == nullptr) return in_node(make_error(StatusCode::Unsupported, kOp, "unexpected attribute type"), nd);
            st = gemm(in[0], in[1], in[2], *a, y);
            break;
        }
        case cm::OpType::ReduceMean: {
            const auto* a = attrs_of<cm::ReduceMeanAttrs>(nd);
            if (a == nullptr) return in_node(make_error(StatusCode::Unsupported, kOp, "unexpected attribute type"), nd);
            st = reduce_mean(in[0], *a, y);
            break;
        }
        default: return in_node(make_error(StatusCode::Unsupported, kOp, "unsupported operator"), nd);
    }
    if (!st.ok()) return in_node(st, nd);
    views_[nd.output] = TensorView{data, shapes_[nd.output], count};
    return {};
}

}  // namespace convrt::runtime
