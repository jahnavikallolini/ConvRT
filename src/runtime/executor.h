#pragma once
// Graph executor: runs a loaded ResNet-18 Model with the Phase 3 reference operators.
// Design and guarantees: docs/EXECUTOR.md.
//
// Ownership and lifetime
//   * The Model is NOT owned. It must outlive the Executor and stay at the same address (do not move it): the
//     executor reads its nodes on every run and its constants are views into the Model's weight block.
//   * The Executor owns all intermediate storage, allocated once in create(); run() allocates nothing. MemoryStrategy::Separate (default)
//     gives every intermediate tensor its own buffer; MemoryStrategy::Planned places them in one arena and reuses memory (Phase 13).
//   * The input is read from the caller's memory (never copied, never written). It must not overlap executor-owned
//     storage (e.g. a view of a previous output): that is rejected.
//   * The output view returned by run() points into executor-owned storage. It is valid until the next run() on the
//     same Executor (which overwrites it) or until the Executor is destroyed, whichever comes first. A failed run
//     returns an empty view (null data, rank 0).
//   * An Executor is not thread-safe; use one per thread (they may share a Model). With ExecutorOptions::threads > 1 it owns a pool of worker threads,
//     created in create() and joined by the destructor; run() creates no threads. Do not move or destroy an Executor while its run() is executing.
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "model/aligned_buffer.h"
#include "model/model.h"
#include "runtime/memory_planner.h"
#include "runtime/operators/conv_fused.h"
#include "runtime/operators/conv_im2col.h"
#include "runtime/operators/maxpool_kernels.h"
#include "runtime/tensor.h"
#include "runtime/thread_pool.h"

namespace convrt::runtime {

// Phase 13: where the intermediate tensors live. The numerical results are identical.
enum class MemoryStrategy {
    Separate,  // one buffer per tensor (the Phase 4 behaviour)
    Planned,   // one 64-byte-aligned arena; tensors whose lifetimes do not overlap share memory (memory_planner.h)
};
const char* to_string(MemoryStrategy strategy) noexcept;

// Construction options. The default reproduces the Phase 4 behaviour exactly.
struct ExecutorOptions {
    ConvBackend conv = ConvBackend::Direct;  // Direct: reference loops; Im2Col: im2col + scalar GEMM (needs a workspace)
    // Phase 7. Only meaningful with conv == Im2Col (any other GEMM backend with Direct is rejected). RowAxpy, the default,
    // is the Phase 6 GEMM. PackedBlocked packs every Conv weight matrix once, in create(); the executor owns the copy.
    // Phase 12: Avx2Fma, Avx2Packed and Avx2PackedFma are experimental AVX2 variants (gemm_blocked.h); the packed ones also pack once, in create().
    GemmBackend gemm = GemmBackend::RowAxpy;
    GemmTiles tiles;                         // used by every backend except RowAxpy
    // Phase 9. Only meaningful with conv == Im2Col. Reference (default) is the Phase 6 im2col; Optimised builds the same matrix faster.
    Im2ColKernel im2col = Im2ColKernel::Reference;
    // Phase 10. Independent of the convolution and GEMM backends. Reference (default) is the original maxpool(); Optimised is portable C++;
    // Avx2 needs AVX2 and YMM state support (create() fails with Unsupported otherwise).
    MaxPoolKernel maxpool = MaxPoolKernel::Reference;
    // Phase 11. conv == FusedIm2ColGemm builds the im2col matrix panel by panel inside the GEMM instead of storing it. It needs a blocked GEMM,
    // i.e. anything but RowAxpy (tiles.bm and tiles.nr apply; tiles.bn and tiles.bk do not) and takes its panel size from here: spatial positions
    // per panel (panel_bn) and reduction steps per panel (panel_bk); 0 selects the defaults (kDefaultPanelBn, kDefaultPanelBk). Non-zero values with any
    // other convolution backend are rejected. The executor's workspace is then the largest panel, not the largest full im2col matrix.
    u32 panel_bn = 0;
    u32 panel_bk = 0;
    // Phase 13. Independent of every other option.
    MemoryStrategy memory = MemoryStrategy::Separate;
    // Phase 14. threads counts the thread that calls run(); 1 (default) creates no thread and no pool. More than one needs the Im2Col or the fused convolution:
    // only the convolutions' GEMM (and the fused panel generation) runs in parallel, every other operator stays on the calling thread. Any thread count and
    // schedule gives the same bits as one thread. Requests this machine cannot satisfy make create() fail (InvalidParameter or Unsupported); nothing falls back
    // silently. With an affinity other than Default, run() pins the calling thread for its duration and restores its affinity before it returns.
    u32 threads = 1;
    platform::AffinityRequest affinity;
    Schedule schedule = Schedule::Contiguous;
    u32 spin_us = kDefaultSpinMicroseconds;  // how long idle workers spin before they sleep (0: sleep at once)
};

struct ExecutorInspector;  // test-only access to internals (defined by tests, never by the library)

class Executor {
public:
    Executor() noexcept = default;  // an empty executor: valid() is false and run() fails
    // Moving transfers the buffers (their addresses, and so every view into them, stay valid); the moved-from
    // executor becomes empty (valid() is false) rather than keeping a pointer to buffers it no longer owns.
    Executor(Executor&& other) noexcept { *this = std::move(other); }
    Executor& operator=(Executor&& other) noexcept {
        if (this != &other) {
            model_ = other.model_;
            input_shape_ = other.input_shape_;
            output_shape_ = other.output_shape_;
            input_id_ = other.input_id_;
            output_id_ = other.output_id_;
            storage_bytes_ = other.storage_bytes_;
            memory_ = other.memory_;
            plan_ = std::move(other.plan_);
            arena_ = std::move(other.arena_);
            backend_ = other.backend_;
            gemm_ = other.gemm_;
            tiles_ = other.tiles_;
            im2col_kernel_ = other.im2col_kernel_;
            maxpool_kernel_ = other.maxpool_kernel_;
            pool_ = std::move(other.pool_);
            affinity_ = other.affinity_;
            schedule_ = other.schedule_;
            panel_bn_ = other.panel_bn_;
            panel_bk_ = other.panel_bk_;
            packed_ = std::move(other.packed_);
            packed_offset_ = std::move(other.packed_offset_);
            packed_base_ = other.packed_base_;
            packing_ns_ = other.packing_ns_;
            workspace_ = std::move(other.workspace_);
            profiling_ = other.profiling_;
            node_ns_ = std::move(other.node_ns_);
            node_im2col_ns_ = std::move(other.node_im2col_ns_);
            node_gemm_ns_ = std::move(other.node_gemm_ns_);
            shapes_ = std::move(other.shapes_);
            storage_ = std::move(other.storage_);
            views_ = std::move(other.views_);
            other.model_ = nullptr;
            other.input_shape_ = other.output_shape_ = Shape{};
            other.storage_bytes_ = 0;
            other.memory_ = MemoryStrategy::Separate;
            other.plan_ = MemoryPlan{};
            other.backend_ = ConvBackend::Direct;
            other.gemm_ = GemmBackend::RowAxpy;
            other.tiles_ = GemmTiles{};
            other.im2col_kernel_ = Im2ColKernel::Reference;
            other.maxpool_kernel_ = MaxPoolKernel::Reference;
            other.affinity_ = platform::CoreAffinity::Default;
            other.schedule_ = Schedule::Contiguous;
            other.panel_bn_ = other.panel_bk_ = 0;
            other.packed_.clear();
            other.packed_offset_.clear();
            other.packed_base_ = 0;
            other.packing_ns_ = 0;
            other.workspace_.clear();
            other.profiling_ = false;
            other.node_ns_.clear();
            other.node_im2col_ns_.clear();
            other.node_gemm_ns_.clear();
            other.shapes_.clear();
            other.storage_.clear();
            other.views_.clear();
        }
        return *this;
    }
    Executor(const Executor&) = delete;
    Executor& operator=(const Executor&) = delete;

    // Validates the whole graph (tensor references, kinds, every node's attributes and output shape) and allocates
    // all intermediate storage. Nothing is executed. On failure `out` is left unchanged.
    // With ConvBackend::Im2Col one shared workspace, sized for the largest im2col matrix of any Conv node, is allocated here
    // (run() never allocates); with Direct no workspace exists.
    static Status create(const model::Model& model, Executor& out, const ExecutorOptions& options = {}) noexcept;

    bool valid() const noexcept { return model_ != nullptr; }
    const Shape& input_shape() const noexcept { return input_shape_; }
    const Shape& output_shape() const noexcept { return output_shape_; }
    std::size_t node_count() const noexcept { return model_ != nullptr ? model_->nodes().size() : 0; }
    // Bytes of intermediate storage owned by this executor: the sum of the buffers (Separate) or the size of the arena (Planned).
    std::uint64_t storage_bytes() const noexcept { return storage_bytes_; }
    MemoryStrategy memory_strategy() const noexcept { return memory_; }
    // The plan behind the arena, for diagnostics (see format_plan()); empty with MemoryStrategy::Separate.
    const MemoryPlan& memory_plan() const noexcept { return plan_; }
    ConvBackend conv_backend() const noexcept { return backend_; }
    GemmBackend gemm_backend() const noexcept { return gemm_; }
    const GemmTiles& gemm_tiles() const noexcept { return tiles_; }
    Im2ColKernel im2col_kernel() const noexcept { return im2col_kernel_; }
    MaxPoolKernel maxpool_kernel() const noexcept { return maxpool_kernel_; }
    // Phase 11: panel size of the fused convolution (0 for the other backends).
    u32 panel_bn() const noexcept { return panel_bn_; }
    u32 panel_bk() const noexcept { return panel_bk_; }
    // Phase 14.
    u32 threads() const noexcept { return pool_ ? pool_->workers() : 1; }
    platform::CoreAffinity affinity() const noexcept { return affinity_; }
    Schedule schedule() const noexcept { return schedule_; }
    // The executor's pool (null when it has one thread and no affinity). While profiling is on it holds the worker statistics of the last run().
    const ThreadPool* thread_pool() const noexcept { return pool_.get(); }
    // Phase 12: whether run() executes the FMA kernels: an FMA backend was selected and the CPU has FMA (otherwise that backend runs the non-FMA AVX2 kernel).
    bool fma_active() const noexcept;
    // Bytes of packed weight copies owned by the executor, padding included (0 unless gemm is a packed backend) and the time create() spent packing them.
    std::uint64_t packed_weight_bytes() const noexcept { return static_cast<std::uint64_t>(packed_.size()) * sizeof(float); }
    std::uint64_t packing_nanoseconds() const noexcept { return packing_ns_; }
    // Bytes of the shared im2col workspace (0 for the Direct backend); not included in storage_bytes().
    std::uint64_t workspace_bytes() const noexcept { return static_cast<std::uint64_t>(workspace_.size()) * sizeof(float); }

    // Executes every node in order. `input` must have exactly input_shape(). On success `output` views the logits
    // (see the lifetime rules above); on failure `output` is reset to an empty view and the Status carries the node
    // index, operator and tensor id of the first failure together with the operator's own error code.
    Status run(const TensorView& input, TensorView& output) noexcept;

    // Optional per-node timing (off by default). When enabled, run() reads a steady clock around every node and stores
    // the elapsed nanoseconds, indexed by node position in file order, in node_nanoseconds(). The same execute path
    // runs either way and results are bit-identical; the cost when disabled is one predictable branch per node. The
    // clock reads add overhead, so profiled runs must not be used as end-to-end latency measurements. The vector is
    // allocated here, never in run(); entries are zeroed at the start of every run (nodes that did not run stay 0).
    Status enable_profiling(bool on) noexcept;
    bool profiling() const noexcept { return profiling_; }
    const std::vector<std::uint64_t>& node_nanoseconds() const noexcept { return node_ns_; }
    // Phase 9: with profiling on and the Im2Col backend, the time of each Conv node split into its two phases (same indexing as
    // node_nanoseconds(); zero for non-Conv nodes and for the Direct backend). The GEMM part includes the bias. The two parts are
    // measured with separate clock reads inside the convolution, so im2col + GEMM is slightly less than the node's own time.
    const std::vector<std::uint64_t>& node_im2col_nanoseconds() const noexcept { return node_im2col_ns_; }
    const std::vector<std::uint64_t>& node_gemm_nanoseconds() const noexcept { return node_gemm_ns_; }

private:
    friend struct ExecutorInspector;

    Status build(const model::Model& model, const ExecutorOptions& options);
    Status create_pool(const ExecutorOptions& options);
    Status run_graph(const TensorView& input, TensorView& output) noexcept;
    Status execute_node(const model::NodeInfo& node) noexcept;
    void drop_finished_views(const model::NodeInfo& node, std::size_t position) noexcept;

    const model::Model* model_ = nullptr;
    Shape input_shape_, output_shape_;
    model::u32 input_id_ = 0, output_id_ = 0;
    std::uint64_t storage_bytes_ = 0;
    MemoryStrategy memory_ = MemoryStrategy::Separate;
    MemoryPlan plan_;                           // Planned only: offset and lifetime per tensor id
    model::AlignedBuffer arena_;                // Planned only: all intermediate tensors
    ConvBackend backend_ = ConvBackend::Direct;
    std::vector<float> workspace_;              // shared im2col scratch (Im2Col backend only)
    GemmBackend gemm_ = GemmBackend::RowAxpy;
    GemmTiles tiles_;
    Im2ColKernel im2col_kernel_ = Im2ColKernel::Reference;
    MaxPoolKernel maxpool_kernel_ = MaxPoolKernel::Reference;
    std::unique_ptr<ThreadPool> pool_;          // Phase 14: owned; its address is stable under moves of the executor
    platform::CoreAffinity affinity_ = platform::CoreAffinity::Default;
    Schedule schedule_ = Schedule::Contiguous;
    u32 panel_bn_ = 0, panel_bk_ = 0;
    std::vector<float> packed_;                 // all packed Conv weight matrices, back to back (packed backends only)
    std::uint64_t packed_base_ = 0;             // Avx2Packed*: floats skipped so that packed_.data() + packed_base_ is 64-byte aligned (stable under moves)
    std::vector<std::uint64_t> packed_offset_;  // per node index: float offset of its packed matrix in packed_ (unused entries: ~0)
    std::uint64_t packing_ns_ = 0;
    bool profiling_ = false;
    std::vector<std::uint64_t> node_ns_;        // per-node nanoseconds of the last run (profiling only)
    std::vector<std::uint64_t> node_im2col_ns_; // per-node im2col nanoseconds (Conv nodes, Im2Col backend, profiling only)
    std::vector<std::uint64_t> node_gemm_ns_;   // per-node GEMM nanoseconds (same)
    std::vector<Shape> shapes_;                 // declared shape of every tensor id
    std::vector<std::vector<float>> storage_;   // owned buffer per tensor id (empty for input, constants, Reshape outputs; all empty with Planned)
    std::vector<TensorView> views_;             // where each tensor's data lives right now (reset per run)
};

namespace detail {
// Byte size of `count` floats, failing instead of wrapping. Exposed for tests.
Status checked_float_bytes(std::uint64_t count, std::uint64_t& bytes) noexcept;
}  // namespace detail

}  // namespace convrt::runtime
