// ConvRT benchmark (Phase 5): measures the scalar reference runtime. Measurement only; nothing here changes inference.
// Usage and methodology: docs/BENCHMARKS.md.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "benchmark_support.h"
#include "model/loader.h"
#include "platform/env_probe.h"
#include "runtime/cpu_features.h"
#include "runtime/executor.h"
#include "runtime/model_bridge.h"

#ifndef CONVRT_BUILD_TYPE
#define CONVRT_BUILD_TYPE "unknown"
#endif

namespace cb = convrt::bench;
namespace cm = convrt::model;
namespace cr = convrt::runtime;
using Clock = std::chrono::steady_clock;

namespace {

double ms_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

struct Mem { cb::ProcessMemory before_load, after_load, after_create, after_first_run, after_measured; };

struct Repetition {
    double load_ms = 0, create_ms = 0, first_ms = 0, packing_ms = 0;
    std::vector<double> warmup_ms, latency_ms, profiled_ms;
    Mem mem;
    cm::u64 weights_bytes = 0, storage_bytes = 0, workspace_bytes = 0, packed_bytes = 0;
    cm::u32 panel_bn = 0, panel_bk = 0;
    cr::MemoryPlan plan;           // empty unless --memory planned
    cm::u64 all_tensor_bytes = 0;  // every tensor of the graph: input, weights and all node outputs (Reshape views included)
};

int fail(const std::string& msg) {
    std::fprintf(stderr, "benchmark: %s\n", msg.c_str());
    return 1;
}

void write_stats(cb::JsonWriter& j, const char* name, const cb::Stats& s) {
    j.key(name);
    j.begin_object();
    j.field("count", s.count);
    j.field("min", s.min);
    j.field("median", s.median);
    j.field("mean", s.mean);
    j.field("stddev", s.stddev);
    j.field("max", s.max);
    const struct { const char* n; double v; bool ok; } pct[] = {{"p90", s.p90, s.p90_valid}, {"p95", s.p95, s.p95_valid}, {"p99", s.p99, s.p99_valid}};
    for (const auto& p : pct) {
        j.key(p.n);
        if (p.ok) j.value(p.v); else j.null();  // too few samples for this percentile to differ from the maximum
    }
    j.end_object();
}

void write_memory(cb::JsonWriter& j, const char* name, const cb::ProcessMemory& m) {
    j.key(name);
    j.begin_object();
    j.field("ok", m.ok);
    j.field("working_set_bytes", m.working_set);
    j.field("peak_working_set_bytes", m.peak_working_set);
    j.field("private_bytes", m.private_bytes);
    j.end_object();
}

std::string fmt_ms(double ms) {
    char b[64];
    std::snprintf(b, sizeof b, "%.3f ms (%.0f us)", ms, ms * 1000.0);
    return b;
}
// Cost of one steady_clock::now() call: mean difference of back-to-back reads (includes the call itself).
double clock_call_ns() {
    constexpr int N = 2000000;
    const auto t0 = Clock::now();
    auto last = t0;
    for (int i = 0; i < N; ++i) last = Clock::now();
    return std::chrono::duration<double, std::nano>(last - t0).count() / N;
}

// Nominal traffic of one node, computed from the declared shapes only: every tensor is counted once (bytes that must cross
// the memory system at least once; cache re-reads inside a kernel are not counted). For Conv, im2col writes the K*P matrix
// (exact) and the GEMM reads it plus the weights and writes the output.
struct NodeCost {
    std::uint64_t elements_out = 0;
    std::uint64_t read = 0, written = 0;                    // whole node
    std::uint64_t im2col_read = 0, im2col_written = 0;      // Conv only
    std::uint64_t gemm_read = 0, gemm_written = 0;          // Conv only
};
std::uint64_t count_of(const cr::Shape& s) { std::uint64_t n = 0; cr::element_count(s, n); return n; }
NodeCost cost_of(const cm::Model& m, const cm::NodeInfo& nd, bool fused) {
    NodeCost c;
    auto sh = [&](cm::u32 id) { return cr::shape_of_tensor(m.tensors()[id]); };
    const std::uint64_t out = count_of(sh(nd.output)) * 4;
    c.elements_out = count_of(sh(nd.output));
    switch (nd.op) {
        case cm::OpType::Relu: c.read = count_of(sh(nd.inputs[0])) * 4; c.written = out; break;
        case cm::OpType::Add: c.read = (count_of(sh(nd.inputs[0])) + count_of(sh(nd.inputs[1]))) * 4; c.written = out; break;
        case cm::OpType::MaxPool:
        case cm::OpType::ReduceMean: c.read = count_of(sh(nd.inputs[0])) * 4; c.written = out; break;
        case cm::OpType::Reshape: c.read = c.written = 0; c.elements_out = 0; break;  // a view: no data moves
        case cm::OpType::Gemm: c.read = (count_of(sh(nd.inputs[0])) + count_of(sh(nd.inputs[1])) + count_of(sh(nd.inputs[2]))) * 4; c.written = out; break;
        case cm::OpType::Conv: {
            const std::uint64_t in = count_of(sh(nd.inputs[0])) * 4, w = count_of(sh(nd.inputs[1])) * 4, b = count_of(sh(nd.inputs[2])) * 4;
            const cr::Shape ws = sh(nd.inputs[1]), ys = sh(nd.output);
            const std::uint64_t K = count_of(ws) / ws.dims[0], P = std::uint64_t{ys.dims[2]} * ys.dims[3];
            c.im2col_read = in;                 // unique input bytes (gather reads each element up to kh*kw times, mostly from cache)
            // Fused (Phase 11): the K*P matrix is never stored; its panels are written and read again inside a cache-resident workspace, so they
            // are not memory traffic in this nominal count (this says nothing about actual cache behaviour: no hardware counters are used).
            c.im2col_written = fused ? 0 : K * P * 4;  // exact size of the matrix
            c.gemm_read = (fused ? 0 : K * P * 4) + w + b;
            c.gemm_written = out;
            c.read = in + w + b;
            c.written = out + c.im2col_written;
            break;
        }
        default: break;
    }
    return c;
}

double mib(std::uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); }

}  // namespace

int main(int argc, char** argv) {
    cb::Config cfg;
    std::string err;
    if (!cb::parse_args(argc, argv, cfg, err)) {
        std::fprintf(stderr, "benchmark: %s\n%s", err.c_str(), cb::usage().c_str());
        return 2;
    }
    if (cfg.help) {
        std::printf("%s", cb::usage().c_str());
        return 0;
    }

    const std::string build_type = CONVRT_BUILD_TYPE;
    const bool release_like = build_type == "Release" || build_type == "RelWithDebInfo" || build_type == "MinSizeRel";
    const convrt::platform::EnvInfo env = convrt::platform::probe_environment();

    std::uint64_t file_size = 0;
    const std::string sha = cb::sha256_file_hex(cfg.model_path, file_size);
    if (sha.empty()) return fail("cannot read model file '" + cfg.model_path + "'");

    const cr::Shape in_shape = [] { cr::Shape s; cr::make_shape({1, 3, 224, 224}, s); return s; }();
    const std::vector<float> input = cb::make_input(150528, cfg.seed);  // generated once, outside every timed region
    cr::TensorView in_view;
    if (!cr::make_view(input.data(), in_shape, in_view).ok()) return fail("cannot build the input view");

    std::printf("ConvRT benchmark  (%s build)\n", build_type.c_str());
    if (!release_like) std::printf("WARNING: not a Release build; these numbers are not a valid performance baseline.\n");
    std::printf("CPU: %s, %d logical processors | model: %s (%.2f MiB, sha256 %.16s...)\n", env.cpu_name.c_str(), env.logical_processors,
                cfg.model_path.c_str(), mib(file_size), sha.c_str());
    cr::ExecutorOptions opts;
    opts.conv = cfg.conv_backend == "im2col" ? cr::ConvBackend::Im2Col : cfg.conv_backend == "fused" ? cr::ConvBackend::FusedIm2ColGemm : cr::ConvBackend::Direct;
    if (cfg.panel_set) { opts.panel_bn = cfg.panel_bn; opts.panel_bk = cfg.panel_bk; }
    opts.gemm = cfg.gemm_backend == "blocked" ? cr::GemmBackend::Blocked : cfg.gemm_backend == "packed" ? cr::GemmBackend::PackedBlocked : cfg.gemm_backend == "avx2" ? cr::GemmBackend::Avx2Blocked :
                cfg.gemm_backend == "avx2fma" ? cr::GemmBackend::Avx2Fma : cfg.gemm_backend == "avx2packed" ? cr::GemmBackend::Avx2Packed : cfg.gemm_backend == "avx2packedfma" ? cr::GemmBackend::Avx2PackedFma : cr::GemmBackend::RowAxpy;
    opts.im2col = cfg.im2col_kernel == "optimised" ? cr::Im2ColKernel::Optimised : cr::Im2ColKernel::Reference;
    opts.maxpool = cfg.maxpool_kernel == "optimised" ? cr::MaxPoolKernel::Optimised : cfg.maxpool_kernel == "avx2" ? cr::MaxPoolKernel::Avx2 : cr::MaxPoolKernel::Reference;
    opts.memory = cfg.memory == "planned" ? cr::MemoryStrategy::Planned : cr::MemoryStrategy::Separate;
    opts.threads = cfg.threads;
    opts.affinity.strategy = cfg.affinity == "pcores" ? convrt::platform::CoreAffinity::Performance : cfg.affinity == "ecores" ? convrt::platform::CoreAffinity::Efficiency :
                             cfg.affinity == "mixed" ? convrt::platform::CoreAffinity::Mixed : cfg.affinity_mask != 0 ? convrt::platform::CoreAffinity::Explicit : convrt::platform::CoreAffinity::Default;
    opts.affinity.mask = cfg.affinity_mask;
    opts.schedule = cfg.schedule == "roundrobin" ? cr::Schedule::RoundRobin : cfg.schedule == "dynamic" ? cr::Schedule::Dynamic : cr::Schedule::Contiguous;
    if (cfg.tile_set) opts.tiles = cr::GemmTiles{cfg.tile_bm, cfg.tile_bn, cfg.tile_bk, cfg.tile_nr};
    std::printf("conv backend: %s | im2col kernel: %s | maxpool kernel: %s | gemm backend: %s", cfg.conv_backend.c_str(), cfg.im2col_kernel.c_str(), cfg.maxpool_kernel.c_str(), cfg.gemm_backend.c_str());
    if (opts.gemm != cr::GemmBackend::RowAxpy) std::printf(" (tiles bm=%u bn=%u bk=%u nr=%u)", opts.tiles.bm, opts.tiles.bn, opts.tiles.bk, opts.tiles.nr);
    if (cfg.threads > 1 || cfg.affinity != "default") std::printf(" | threads: %u, affinity: %s, schedule: %s", cfg.threads, cfg.affinity.c_str(), cfg.schedule.c_str());
    std::printf("\n");
    std::printf("config: warmup %u, iterations %u, repetitions %u, profile iterations %u, seed %llu\n\n", cfg.warmup, cfg.iterations, cfg.repetitions,
                cfg.profile_iterations, static_cast<unsigned long long>(cfg.seed));

    std::vector<Repetition> reps;
    std::vector<std::string> op_names, node_names;
    std::vector<std::uint32_t> node_outputs;
    std::string checksum;
    std::size_t argmax = 0;
    bool consistent = true, finite = true;
    std::vector<std::uint64_t> last_profile;
    std::unique_ptr<cb::ProfileAccumulator> profile, profile_im2col, profile_gemm;
    std::vector<NodeCost> node_costs;
    std::uint64_t input_bytes = input.size() * sizeof(float), output_bytes = 0;

    // One timed run; the checksum is computed afterwards, outside the timed region, and consumed.
    auto timed_run = [&](cr::Executor& ex, double& ms) -> bool {
        cr::TensorView out;
        const auto t0 = Clock::now();
        const cr::Status st = ex.run(in_view, out);
        const auto t1 = Clock::now();
        if (!st.ok()) {
            std::fprintf(stderr, "benchmark: run failed: %s\n", st.what());
            return false;
        }
        ms = ms_between(t0, t1);
        const std::string c = cb::fnv1a64_hex(out.data, out.count);
        if (checksum.empty()) {
            checksum = c;
            argmax = static_cast<std::size_t>(std::max_element(out.data, out.data + out.count) - out.data);
            output_bytes = out.count * sizeof(float);
        } else if (c != checksum) {
            consistent = false;
        }
        for (std::uint64_t i = 0; i < out.count; ++i) finite = finite && std::isfinite(out.data[i]);
        return true;
    };

    for (std::uint32_t r = 0; r < cfg.repetitions; ++r) {
        Repetition rep;
        rep.mem.before_load = cb::query_process_memory();
        const auto t0 = Clock::now();
        cm::LoadResult loaded = cm::load_model(cfg.model_path);
        const auto t1 = Clock::now();
        if (!loaded.ok()) return fail(std::string("model load failed: ") + loaded.error.message);
        rep.load_ms = ms_between(t0, t1);
        rep.mem.after_load = cb::query_process_memory();
        rep.weights_bytes = loaded.model->weights_size();

        cr::Executor ex;
        const auto t2 = Clock::now();
        const cr::Status cs = cr::Executor::create(*loaded.model, ex, opts);
        const auto t3 = Clock::now();
        if (!cs.ok()) return fail(std::string("executor construction failed: ") + cs.what());
        rep.create_ms = ms_between(t2, t3);
        rep.storage_bytes = ex.storage_bytes();
        rep.workspace_bytes = ex.workspace_bytes();
        rep.plan = ex.memory_plan();
        for (const cm::TensorInfo& t : loaded.model->tensors()) rep.all_tensor_bytes += cm::u64{t.num_elements} * sizeof(float);
        rep.packed_bytes = ex.packed_weight_bytes();
        rep.panel_bn = ex.panel_bn();
        rep.panel_bk = ex.panel_bk();
        rep.packing_ms = static_cast<double>(ex.packing_nanoseconds()) / 1e6;
        rep.mem.after_create = cb::query_process_memory();

        if (!(ex.input_shape() == in_shape)) return fail("model input shape is not [1,3,224,224]");
        if (r == 0) {
            for (const cm::NodeInfo& nd : loaded.model->nodes()) {
                op_names.push_back(cm::to_string(nd.op));
                node_names.push_back(nd.name);
                node_outputs.push_back(nd.output);
            }
            profile = std::make_unique<cb::ProfileAccumulator>(op_names.size());
            profile_im2col = std::make_unique<cb::ProfileAccumulator>(op_names.size());
            profile_gemm = std::make_unique<cb::ProfileAccumulator>(op_names.size());
            for (const cm::NodeInfo& nd : loaded.model->nodes()) node_costs.push_back(cost_of(*loaded.model, nd, opts.conv == cr::ConvBackend::FusedIm2ColGemm));
        }

        if (!timed_run(ex, rep.first_ms)) return 1;
        rep.mem.after_first_run = cb::query_process_memory();
        for (std::uint32_t i = 0; i < cfg.warmup; ++i) {
            double ms = 0;
            if (!timed_run(ex, ms)) return 1;
            rep.warmup_ms.push_back(ms);
        }
        for (std::uint32_t i = 0; i < cfg.iterations; ++i) {
            double ms = 0;
            if (!timed_run(ex, ms)) return 1;
            rep.latency_ms.push_back(ms);
        }
        rep.mem.after_measured = cb::query_process_memory();

        // Profiled runs are kept apart from the latency runs above: the per-node clock reads add overhead.
        if (cfg.profile_iterations > 0) {
            if (!ex.enable_profiling(true).ok()) return fail("cannot enable profiling");
            for (std::uint32_t i = 0; i < cfg.profile_iterations; ++i) {
                double ms = 0;
                if (!timed_run(ex, ms)) return 1;
                rep.profiled_ms.push_back(ms);
                if (!profile->add(ex.node_nanoseconds())) return fail("profile size mismatch");
                if (!profile_im2col->add(ex.node_im2col_nanoseconds()) || !profile_gemm->add(ex.node_gemm_nanoseconds())) return fail("profile size mismatch");
            }
            ex.enable_profiling(false);
        }
        std::printf("repetition %u/%u: load %s, create %s, first run %s, steady median %s\n", r + 1, cfg.repetitions, fmt_ms(rep.load_ms).c_str(),
                    fmt_ms(rep.create_ms).c_str(), fmt_ms(rep.first_ms).c_str(), [&] {
                        cb::Stats s;
                        std::string e;
                        cb::compute_stats(rep.latency_ms, s, e);
                        return fmt_ms(s.median);
                    }().c_str());
        std::fflush(stdout);
        reps.push_back(std::move(rep));
    }

    // ---- aggregate (never discards a sample)
    std::vector<double> pooled, rep_means, rep_medians, loads, creates, firsts, packings;
    for (const Repetition& rp : reps) {
        pooled.insert(pooled.end(), rp.latency_ms.begin(), rp.latency_ms.end());
        cb::Stats s;
        cb::compute_stats(rp.latency_ms, s, err);
        rep_means.push_back(s.mean);
        rep_medians.push_back(s.median);
        loads.push_back(rp.load_ms);
        creates.push_back(rp.create_ms);
        firsts.push_back(rp.first_ms);
        packings.push_back(rp.packing_ms);
    }
    cb::Stats pooled_s, means_s, medians_s, load_s, create_s, first_s, packing_s;
    cb::compute_stats(pooled, pooled_s, err);
    cb::compute_stats(rep_means, means_s, err);
    cb::compute_stats(rep_medians, medians_s, err);
    cb::compute_stats(loads, load_s, err);
    cb::compute_stats(creates, create_s, err);
    cb::compute_stats(firsts, first_s, err);
    cb::compute_stats(packings, packing_s, err);
    double total_ms = 0;
    for (double v : pooled) total_ms += v;
    const double throughput = total_ms > 0 ? static_cast<double>(pooled.size()) / (total_ms / 1000.0) : 0.0;

    std::vector<double> profiled_all;
    for (const Repetition& rp : reps) profiled_all.insert(profiled_all.end(), rp.profiled_ms.begin(), rp.profiled_ms.end());
    cb::Stats profiled_s;
    const bool have_profile = !profiled_all.empty() && cb::compute_stats(profiled_all, profiled_s, err);
    std::vector<cb::OpTotals> ops;
    if (have_profile) ops = cb::aggregate_by_op(*profile, op_names);

    // ---- console summary
    std::printf("\nsteady-state latency, %zu samples pooled from %u repetition(s):\n", pooled_s.count, cfg.repetitions);
    std::printf("  min %s | median %s | mean %s\n  p90 %s | p95 %s | p99 %s | stddev %s | max %s\n", fmt_ms(pooled_s.min).c_str(), fmt_ms(pooled_s.median).c_str(),
                fmt_ms(pooled_s.mean).c_str(), pooled_s.p90_valid ? fmt_ms(pooled_s.p90).c_str() : "n/a (<10 samples)",
                pooled_s.p95_valid ? fmt_ms(pooled_s.p95).c_str() : "n/a (<20 samples)", pooled_s.p99_valid ? fmt_ms(pooled_s.p99).c_str() : "n/a (<100 samples)",
                fmt_ms(pooled_s.stddev).c_str(), fmt_ms(pooled_s.max).c_str());
    std::printf("  throughput %.4f inferences/s (sequential, batch 1)\n", throughput);
    std::printf("  per-repetition medians (ms):");
    for (double v : rep_medians) std::printf(" %.3f", v);
    std::printf("\n");
    std::printf("model load %s mean | executor create %s mean | first run %s mean\n", fmt_ms(load_s.mean).c_str(), fmt_ms(create_s.mean).c_str(), fmt_ms(first_s.mean).c_str());
    std::printf("output checksum %s (argmax %zu), identical in every run: %s, all finite: %s\n", checksum.c_str(), argmax, consistent ? "yes" : "NO", finite ? "yes" : "NO");
    const std::uint64_t wbytes = reps[0].weights_bytes, sbytes = reps[0].storage_bytes, wsbytes = reps[0].workspace_bytes, pbytes = reps[0].packed_bytes;
    std::printf("memory (owned, exact): weights %.2f MiB + intermediates %.2f MiB + im2col workspace %.2f MiB + packed weights %.2f MiB = %.2f MiB; input %llu B, output %llu B\n", mib(wbytes), mib(sbytes), mib(wsbytes), mib(pbytes), mib(wbytes + sbytes + wsbytes + pbytes),
                static_cast<unsigned long long>(input_bytes), static_cast<unsigned long long>(output_bytes));
    const cr::MemoryPlan& plan = reps[0].plan;
    if (!plan.empty())
        std::printf("memory plan: arena %.2f MiB instead of %.2f MiB (%.1f%% less), %u allocations, %u of them on reused memory, %u alias(es)\n", mib(plan.arena_bytes), mib(plan.unshared_bytes),
                    100.0 * (1.0 - static_cast<double>(plan.arena_bytes) / static_cast<double>(plan.unshared_bytes)), plan.allocations, plan.reused_allocations, plan.aliases);
    if (cfg.print_memory_plan) std::printf("%s", cr::format_plan(plan).c_str());
    const double clk_ns = clock_call_ns();
    double im2col_total_ns = 0, gemm_total_ns = 0, conv_total_ns = 0;
    if (have_profile) {
        for (std::size_t i = 0; i < op_names.size(); ++i) {
            im2col_total_ns += profile_im2col->mean_ns(i);
            gemm_total_ns += profile_gemm->mean_ns(i);
            if (op_names[i] == "Conv") conv_total_ns += profile->mean_ns(i);
        }
        const double node_sum_ms = profile->total_mean_ns() / 1e6;
        std::printf("\nconvolution breakdown (profiled runs): Conv total %.3f ms = im2col %.3f ms + GEMM(incl. bias) %.3f ms + %.3f ms other (loop, clock reads, call overhead)\n",
                    conv_total_ns / 1e6, im2col_total_ns / 1e6, gemm_total_ns / 1e6, (conv_total_ns - im2col_total_ns - gemm_total_ns) / 1e6);
        std::printf("accounting: profiled run wall %.3f ms, sum of node times %.3f ms, unattributed %.3f ms (executor loop + view reset + %zu x 2 clock reads, one clock call = %.1f ns)\n",
                    profiled_s.mean, node_sum_ms, profiled_s.mean - node_sum_ms, op_names.size(), clk_ns);
    }
    if (have_profile) {
        std::printf("\nper-operator profile (mean of %zu profiled runs; profiled run mean %s vs unprofiled mean %s: instrumentation overhead, not a latency figure):\n",
                    profile->runs(), fmt_ms(profiled_s.mean).c_str(), fmt_ms(pooled_s.mean).c_str());
        for (const cb::OpTotals& o : ops)
            std::printf("  %-10s nodes %2zu  total %10.3f ms  mean/node %9.3f ms  %5.1f%%\n", o.op.c_str(), o.nodes, o.total_ns / 1e6, o.mean_node_ns / 1e6, o.percent);
    }

    // ---- JSON report
    if (!cfg.output_path.empty()) {
        cb::JsonWriter j;
        j.begin_object();
        j.field("schema", "convrt-benchmark-1");
        j.key("environment");
        j.begin_object();
        j.field("timestamp_utc", cb::utc_timestamp());
        j.field("cpu", env.cpu_name);
        j.field("logical_processors", env.logical_processors);
        j.field("physical_cores", env.physical_cores);
        j.field("compiler", env.compiler);
        j.field("build_type", build_type);
        j.field("assertions_disabled_ndebug",
#ifdef NDEBUG
                true
#else
                false
#endif
        );
        j.field("cpu_has_avx2", env.cpu_has_avx2);
        j.field("cpu_has_fma", env.cpu_has_fma);
        j.field("os_saves_ymm_state", env.os_saves_ymm_state);
        j.field("avx2_usable", env.avx2_usable());
        j.field("avx2_gemm_dispatch_available", cr::avx2_supported());
        j.field("threads_used", 1);
        j.field("note", "single-threaded scalar runtime; logical processor count is informational only");
        j.end_object();
        j.key("configuration");
        j.begin_object();
        j.field("model_path", cfg.model_path);
        j.field("conv_backend", cfg.conv_backend);
        j.field("gemm_backend", cfg.gemm_backend);
        j.field("im2col_kernel", cfg.im2col_kernel);
        j.field("maxpool_kernel", cfg.maxpool_kernel);
        j.field("memory_strategy", cfg.memory);
        j.field("threads", cfg.threads);
        j.field("affinity", cfg.affinity);
        j.field("schedule", cfg.schedule);
        if (opts.conv == cr::ConvBackend::FusedIm2ColGemm) {
            j.key("fused_panel");
            j.begin_object();
            j.field("bn", reps[0].panel_bn);
            j.field("bk", reps[0].panel_bk);
            j.end_object();
        }
        j.field("weight_packing", cr::gemm_is_packed(opts.gemm));
        j.field("fma_kernel_active", cr::gemm_wants_fma(opts.gemm) && cr::fma_supported());
        j.key("gemm_tiles");
        if (opts.gemm == cr::GemmBackend::RowAxpy) {
            j.null();
        } else {
            j.begin_object();
            j.field("bm", opts.tiles.bm);
            j.field("bn", opts.tiles.bn);
            j.field("bk", opts.tiles.bk);
            j.field("nr", opts.tiles.nr);
            j.field("kernel", cr::gemm_needs_avx2(opts.gemm) ? "avx2-intrinsics-register-tile" : opts.tiles.nr == 0 ? "streaming" : "register-tile");
            j.end_object();
        }
        j.field("warmup", cfg.warmup);
        j.field("iterations", cfg.iterations);
        j.field("repetitions", cfg.repetitions);
        j.field("profile_iterations", cfg.profile_iterations);
        j.field("input_seed", cfg.seed);
        j.field("input_shape", "[1,3,224,224]");
        j.field("input_dtype", "float32");
        j.field("input_distribution", "splitmix64 uniform [-1,1)");
        j.field("methodology",
                "Each repetition loads a fresh Model, creates a fresh Executor, times the first run, then warm-up runs (excluded from statistics), then "
                "individually timed measured runs of the unprofiled Executor with steady_clock around run() only. Profiled runs are separate. Output "
                "checksums are computed outside the timed region.");
        j.end_object();
        j.key("model");
        j.begin_object();
        j.field("file_bytes", file_size);
        j.field("sha256", sha);
        j.field("weight_bytes", wbytes);
        j.field("nodes", op_names.size());
        j.end_object();
        j.key("memory");
        j.begin_object();
        j.field("kind_of_figures", "weights, intermediates, input and output are exact owned sizes; working-set and private figures are Windows process measurements");
        j.field("intermediate_storage_bytes", sbytes);
        j.field("all_tensor_bytes", reps[0].all_tensor_bytes);
        j.field("executor_owned_bytes", sbytes + wsbytes + pbytes);  // intermediates + workspace + packed weights
        if (!plan.empty()) {
            j.key("memory_plan");
            j.begin_object();
            j.field("intermediate_bytes_before_reuse", plan.unshared_bytes);
            j.field("arena_bytes", plan.arena_bytes);
            j.field("peak_live_bytes", plan.peak_live_bytes);
            j.field("allocations", plan.allocations);
            j.field("reused_allocations", plan.reused_allocations);
            j.field("aliases", plan.aliases);
            j.key("tensors");
            j.begin_array();
            for (const cr::TensorAllocation& t : plan.tensors) {
                if (!t.planned) continue;
                j.begin_object();
                j.field("tensor", t.tensor);
                j.field("storage", t.storage);
                j.field("offset", t.offset);
                j.field("bytes", t.bytes);
                j.field("reserved", t.reserved);
                j.field("first_use", t.first_use);
                j.field("last_use", t.last_use);
                j.field("release", t.release);
                j.field("alias", t.alias);
                j.field("shared", t.shared);
                j.end_object();
            }
            j.end_array();
            j.end_object();
        }
        j.field("workspace_bytes", wsbytes);
        j.field("im2col_workspace_bytes", wsbytes);  // the shared workspace: the full im2col matrix (im2col backend) or the largest panel (fused); see configuration
        j.field("workspace_kind", opts.conv == cr::ConvBackend::FusedIm2ColGemm ? "fused panel (largest min(bk,K)*min(bn,P) floats over all Conv nodes)" : opts.conv == cr::ConvBackend::Im2Col ? "full im2col matrix (largest K*P floats over all Conv nodes)" : "none");
        j.field("gemm_extra_workspace_bytes", std::uint64_t{0});
        j.field("packed_weight_bytes", pbytes);
        j.field("managed_runtime_bytes_including_workspace_and_packed_weights", wbytes + sbytes + wsbytes + pbytes);
        j.field("managed_runtime_bytes_weights_plus_intermediates", wbytes + sbytes);
        j.field("managed_runtime_bytes_including_workspace", wbytes + sbytes + wsbytes);
        j.field("input_tensor_bytes", input_bytes);
        j.field("output_tensor_bytes", output_bytes);
        j.key("process_repetition_0");
        j.begin_object();
        write_memory(j, "before_load", reps[0].mem.before_load);
        write_memory(j, "after_load", reps[0].mem.after_load);
        write_memory(j, "after_create", reps[0].mem.after_create);
        write_memory(j, "after_first_run", reps[0].mem.after_first_run);
        write_memory(j, "after_measured_runs", reps[0].mem.after_measured);
        j.end_object();
        j.end_object();
        j.key("units");
        j.value("milliseconds unless the key ends in _ns");
        j.key("startup_ms");
        j.begin_object();
        write_stats(j, "model_load", load_s);
        write_stats(j, "executor_create", create_s);
        write_stats(j, "first_run", first_s);
        write_stats(j, "weight_packing", packing_s);  // included in executor_create; 0 unless --gemm packed
        j.end_object();
        j.key("steady_state");
        j.begin_object();
        write_stats(j, "latency_ms_pooled", pooled_s);
        j.field("throughput_inferences_per_second", throughput);
        write_stats(j, "repetition_means", means_s);
        write_stats(j, "repetition_medians", medians_s);
        j.end_object();
        j.key("repetitions");
        j.begin_array();
        for (std::size_t r = 0; r < reps.size(); ++r) {
            const Repetition& rp = reps[r];
            j.begin_object();
            j.field("index", r);
            j.field("model_load_ms", rp.load_ms);
            j.field("executor_create_ms", rp.create_ms);
            j.field("first_run_ms", rp.first_ms);
            cb::Stats ws, ls;
            if (cb::compute_stats(rp.warmup_ms, ws, err)) write_stats(j, "warmup_ms", ws);
            else { j.key("warmup_ms"); j.null(); }
            cb::compute_stats(rp.latency_ms, ls, err);
            write_stats(j, "latency_ms", ls);
            j.key("latency_samples_ms");
            j.begin_array();
            for (double v : rp.latency_ms) j.value(v);
            j.end_array();
            j.end_object();
        }
        j.end_array();
        j.key("profiling");
        j.begin_object();
        j.field("enabled", have_profile);
        j.field("note", "Per-node clock reads add overhead; profiled runs are not end-to-end latency. Times are means over the profiled runs.");
        if (have_profile) {
            j.field("profiled_runs", profile->runs());
            write_stats(j, "profiled_run_ms", profiled_s);
            j.field("sum_of_node_means_ns", profile->total_mean_ns());
        j.key("accounting");
        j.begin_object();
        j.field("note", "Profiled-run wall time is measured around run(); node times are measured around each node. The difference is executor loop work (resetting views, input checks, per-node dispatch) plus the clock reads themselves. Node times include roughly one clock-call latency each.");
        j.field("profiled_run_wall_ms_mean", profiled_s.mean);
        j.field("sum_of_node_means_ms", profile->total_mean_ns() / 1e6);
        j.field("unattributed_ms", profiled_s.mean - profile->total_mean_ns() / 1e6);
        j.field("unprofiled_run_ms_mean", pooled_s.mean);
        j.field("steady_clock_call_ns", clk_ns);
        j.field("clock_reads_per_run", op_names.size() * 2);
        j.field("estimated_clock_cost_per_run_ms", static_cast<double>(op_names.size()) * 2.0 * clk_ns / 1e6);
        j.end_object();
        j.key("conv_breakdown");
        j.begin_object();
        j.field("note", opts.conv == cr::ConvBackend::FusedIm2ColGemm ? "Fused convolution: im2col_total_ns is the time spent generating panels and gemm_including_bias_total_ns the time in zeroing, the panel GEMM and the bias; each phase is charged the time between consecutive clock reads, so they are measured, not derived by subtraction." : "Measured by clock reads placed around the actual im2col and GEMM calls inside the convolution; the GEMM time includes the bias, which is added inside the GEMM slab loop. Zero for the Direct backend.");
        j.field("conv_total_ns", conv_total_ns);
        j.field("im2col_total_ns", im2col_total_ns);
        j.field("gemm_including_bias_total_ns", gemm_total_ns);
        j.field("conv_other_ns", conv_total_ns - im2col_total_ns - gemm_total_ns);
        j.end_object();
            j.key("per_operator");
            j.begin_array();
            for (const cb::OpTotals& o : ops) {
                j.begin_object();
                j.field("op", o.op);
                j.field("nodes", o.nodes);
                j.field("total_ns", o.total_ns);
                j.field("mean_node_ns", o.mean_node_ns);
                j.field("percent", o.percent);
                j.end_object();
            }
            j.end_array();
            j.key("per_node");
            j.begin_array();
            for (std::size_t i = 0; i < op_names.size(); ++i) {
                j.begin_object();
                j.field("index", i);
                j.field("op", op_names[i]);
                j.field("name", node_names[i]);
                j.field("output_tensor", node_outputs[i]);
                j.field("mean_ns", profile->mean_ns(i));
                j.field("im2col_mean_ns", profile_im2col->mean_ns(i));
                j.field("gemm_mean_ns", profile_gemm->mean_ns(i));
                j.field("output_elements", node_costs[i].elements_out);
                j.field("nominal_bytes_read", node_costs[i].read);
                j.field("nominal_bytes_written", node_costs[i].written);
                j.field("im2col_nominal_bytes_read", node_costs[i].im2col_read);
                j.field("im2col_nominal_bytes_written", node_costs[i].im2col_written);
                j.field("gemm_nominal_bytes_read", node_costs[i].gemm_read);
                j.field("gemm_nominal_bytes_written", node_costs[i].gemm_written);
                j.field("min_ns", profile->min_ns(i));
                j.field("max_ns", profile->max_ns(i));
                j.end_object();
            }
            j.end_array();
        }
        j.end_object();
        j.key("output");
        j.begin_object();
        j.field("checksum_fnv1a64", checksum);
        j.field("argmax", argmax);
        j.field("identical_in_every_run", consistent);
        j.field("all_finite", finite);
        j.end_object();
        j.end_object();
        std::ofstream f(cfg.output_path, std::ios::binary | std::ios::trunc);
        f << j.str() << "\n";
        if (!f) return fail("cannot write the report to '" + cfg.output_path + "'");
        std::printf("\nreport written to %s\n", cfg.output_path.c_str());
    }
    if (!consistent || !finite) return fail("output checksum differed between runs or contained non-finite values");
    return 0;
}
