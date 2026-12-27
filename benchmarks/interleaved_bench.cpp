// Paired end-to-end comparison of Im2Col GEMM backends (Phase 7). One Model, one Executor per backend, one fixed input.
// Round r runs every backend once, back to back, in a rotating order; the speedup of a backend over the reference is the
// median over rounds of (reference time of that round / backend time of that round). Because the runs of a round are
// seconds apart at most, they see the same machine state (frequency, core type, thermal state), which makes the ratio
// far more reliable than the ratio of two separately measured means on a laptop. Not run by CTest.
//
//   convrt_interleaved_bench --model resnet18.cvrt --rounds 30 --output report.json
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "benchmark_support.h"
#include "model/loader.h"
#include "platform/env_probe.h"
#include "runtime/cpu_features.h"
#include "runtime/executor.h"

namespace cb = convrt::bench;
namespace cm = convrt::model;
namespace cr = convrt::runtime;
using Clock = std::chrono::steady_clock;

namespace {
struct Backend {
    std::string name;
    cr::ExecutorOptions options;
    cr::Executor ex;
    std::vector<double> ms;
    std::vector<double> conv_ms, panel_ms, gemm_ms;  // per round, summed over the 20 Conv nodes: node time, im2col or panel generation, GEMM (--node-times)
    std::vector<double> pool_ms;  // MaxPool node time of each round (only with --node-times)
    std::string checksum;
    double create_ms = 0, first_ms = 0;  // first_ms: the very first run of this executor
};
}  // namespace

int main(int argc, char** argv) {
    std::string model_path = "artifacts/model/resnet18.cvrt", out_path;
    int rounds = 30, warmup = 2, burst = 0;
    std::vector<std::string> configs;
    std::uint64_t affinity = 0;  // 0 = not pinned
    bool phase8_only = false, phase9 = false, phase10 = false, phase11 = false, sweep11 = false, narrow_sweep = false, node_times = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (a == "--burst" && i + 1 < argc) burst = std::atoi(argv[++i]);  // Phase 13: untimed runs of the same executor right before each timed one (its own data is then in the caches)
        else if (a == "--output" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--affinity" && i + 1 < argc) affinity = std::strtoull(argv[++i], nullptr, 0);  // logical-processor mask of the measuring thread
        else if (a == "--config" && i + 1 < argc) configs.push_back(argv[++i]);  // Phase 12: explicit list; the first one is the baseline
        else if (a == "--phase11") phase11 = true;  // Phase 11: AVX2 + reference/optimised im2col against the fused backend (portable and AVX2)
        else if (a == "--phase11-sweep") { phase11 = true; sweep11 = true; }  // Phase 11 panel-size sweep of the fused AVX2 backend
        else if (a == "--phase11-sweep2") { phase11 = true; sweep11 = true; narrow_sweep = true; }  // second, narrower sweep with more rounds
        else if (a == "--phase10") phase10 = true;  // Phase 10: AVX2 GEMM + optimised im2col with each MaxPool kernel
        else if (a == "--node-times") node_times = true;  // enable per-node profiling in every executor and record the MaxPool node time of each round
        else if (a == "--phase9") phase9 = true;  // Phase 9: AVX2 and Blocked, each with the reference and the optimised im2col
        else if (a == "--phase8") phase8_only = true;  // only rowaxpy, blocked, packed and the avx2 backends
        else {
            std::fprintf(stderr, "usage: convrt_interleaved_bench [--model path] [--rounds N] [--warmup N] [--phase8|--phase9|--phase10|--phase11|--phase11-sweep | --config NAME=conv:gemm:BM,BN,BK,NR[:PBN,PBK][@separate|@planned] ...] [--burst N] [--node-times] [--affinity MASK] [--output report.json]\n");
            return 2;
        }
    }
    if (rounds < 1 || rounds > 10000 || warmup < 0 || burst < 0 || burst > 100) return 2;
    if (affinity && !SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(affinity))) { std::fprintf(stderr, "cannot set the affinity mask\n"); return 1; }

    cm::LoadResult loaded = cm::load_model(model_path);
    if (!loaded.ok()) {
        std::fprintf(stderr, "model load failed: %s\n", loaded.error.message.c_str());
        return 1;
    }
    std::uint64_t file_size = 0;
    const std::string sha = cb::sha256_file_hex(model_path, file_size);

    std::vector<std::unique_ptr<Backend>> backends;
    auto add = [&](const char* name, cr::GemmBackend g, cr::GemmTiles t, cr::Im2ColKernel k = cr::Im2ColKernel::Reference, cr::MaxPoolKernel mp = cr::MaxPoolKernel::Reference) {
        auto b = std::make_unique<Backend>();
        b->name = name;
        b->options.conv = cr::ConvBackend::Im2Col;
        b->options.gemm = g;
        b->options.tiles = t;
        b->options.im2col = k;
        b->options.maxpool = mp;
        backends.push_back(std::move(b));
    };
    auto add_fused = [&](const char* name, cr::GemmBackend g, cr::GemmTiles t, unsigned bn, unsigned bk) {
        add(name, g, t);
        backends.back()->options.conv = cr::ConvBackend::FusedIm2ColGemm;
        backends.back()->options.panel_bn = bn;  // 0 = the fused default
        backends.back()->options.panel_bk = bk;
    };
    bool any_planned = false;
    for (const std::string& arg : configs) {  // NAME=im2col|fused:<gemm name>:BM,BN,BK,NR[:PBN,PBK][@separate|@planned]; im2col uses the optimised im2col kernel
        const std::size_t at = arg.rfind('@');
        const std::string c = arg.substr(0, at), memory = at == std::string::npos ? "separate" : arg.substr(at + 1);
        if (memory != "separate" && memory != "planned") {
            std::fprintf(stderr, "bad --config '%s'\n", arg.c_str());
            return 2;
        }
        const std::size_t eq = c.find('=');
        char conv[16] = {}, gemm[24] = {};
        cr::GemmTiles t;
        unsigned bn = 0, bk = 0;
        const int got = eq == std::string::npos ? 0 : sscanf_s(c.c_str() + eq + 1, "%15[a-z0-9]:%23[a-z0-9]:%u,%u,%u,%u:%u,%u", conv, 16u, gemm, 24u, &t.bm, &t.bn, &t.bk, &t.nr, &bn, &bk);
        const bool fused = std::string(conv) == "fused";
        int g = 0;
        while (cr::gemm_is_known(static_cast<cr::GemmBackend>(g)) && std::string(gemm) != cr::to_string(static_cast<cr::GemmBackend>(g))) ++g;
        if ((got != 6 && got != 8) || (!fused && std::string(conv) != "im2col") || !cr::gemm_is_known(static_cast<cr::GemmBackend>(g))) {
            std::fprintf(stderr, "bad --config '%s'\n", c.c_str());
            return 2;
        }
        const std::string name = c.substr(0, eq);
        if (fused) add_fused(name.c_str(), static_cast<cr::GemmBackend>(g), t, bn, bk);
        else add(name.c_str(), static_cast<cr::GemmBackend>(g), t, cr::Im2ColKernel::Optimised);
        if (memory == "planned") {
            backends.back()->options.memory = cr::MemoryStrategy::Planned;
            any_planned = true;
        }
    }
    if (phase11 && !sweep11) {  // index 0 is the baseline: the Phase 8 AVX2 backend with the Phase 6 im2col (the 1.00x row)
        if (!cr::avx2_supported()) { std::fprintf(stderr, "--phase11 needs AVX2\n"); return 1; }
        add("phase8 avx2 + reference im2col", cr::GemmBackend::Avx2Blocked, cr::GemmTiles{});
        add("phase9 avx2 + optimised im2col", cr::GemmBackend::Avx2Blocked, cr::GemmTiles{}, cr::Im2ColKernel::Optimised);
        add_fused("phase11 fused avx2", cr::GemmBackend::Avx2Blocked, cr::GemmTiles{}, 0, 0);
        add("phase9 blocked + optimised im2col", cr::GemmBackend::Blocked, cr::GemmTiles{}, cr::Im2ColKernel::Optimised);
        add_fused("phase11 fused portable (blocked)", cr::GemmBackend::Blocked, cr::GemmTiles{}, 0, 0);
    }
    if (sweep11) {  // index 0: the best existing stack (AVX2 + optimised im2col); then the fused panel sizes with the same tile
        if (!cr::avx2_supported()) { std::fprintf(stderr, "--phase11-sweep needs AVX2\n"); return 1; }
        add("phase9 avx2 + optimised im2col", cr::GemmBackend::Avx2Blocked, cr::GemmTiles{}, cr::Im2ColKernel::Optimised);
        static const unsigned sweep_wide[][2] = {{64, 256}, {64, 512}, {128, 128}, {128, 256}, {128, 512}, {256, 256}, {256, 512}, {512, 128}};
        static const unsigned sweep_narrow[][2] = {{128, 128}, {128, 256}, {128, 512}, {256, 256}};  // the finalists of the first (wide) sweep
        const auto& sweep = narrow_sweep ? sweep_narrow : sweep_wide;
        const std::size_t n_sweep = narrow_sweep ? 4 : 8;
        static char names[16][40];
        int ni = 0;
        for (std::size_t si = 0; si < n_sweep; ++si) {
            const unsigned* pr = sweep[si];
            std::snprintf(names[ni], sizeof names[ni], "fused avx2 panel bn=%u bk=%u", pr[0], pr[1]);
            add_fused(names[ni++], cr::GemmBackend::Avx2Blocked, cr::GemmTiles{}, pr[0], pr[1]);
        }
        if (narrow_sweep) {  // the 6x16 register tile (the best Phase 8 tile) with the two smallest finalists
            std::snprintf(names[ni], sizeof names[ni], "fused avx2 6x16 panel bn=128 bk=128");
            add_fused(names[ni++], cr::GemmBackend::Avx2Blocked, cr::GemmTiles{6, 128, 512, 16}, 128, 128);
        }
        std::snprintf(names[ni], sizeof names[ni], "fused avx2 6x16 panel bn=128 bk=512");
        add_fused(names[ni++], cr::GemmBackend::Avx2Blocked, cr::GemmTiles{6, 128, 512, 16}, 128, 512);
    }
    if (phase9) {  // index 0 is the baseline of every paired ratio: the Phase 8 AVX2 backend with the Phase 6 im2col
        if (!cr::avx2_supported()) { std::fprintf(stderr, "--phase9 needs AVX2\n"); return 1; }
        add("phase8 avx2 + reference im2col", cr::GemmBackend::Avx2Blocked, cr::GemmTiles{});
        add("phase9 avx2 + optimised im2col", cr::GemmBackend::Avx2Blocked, cr::GemmTiles{}, cr::Im2ColKernel::Optimised);
        add("phase7 blocked + reference im2col", cr::GemmBackend::Blocked, cr::GemmTiles{});
        add("phase9 blocked + optimised im2col", cr::GemmBackend::Blocked, cr::GemmTiles{}, cr::Im2ColKernel::Optimised);
    }
    if (phase10) {  // index 0 is the baseline: the Phase 9 configuration (AVX2 GEMM, optimised im2col, original MaxPool)
        const auto o = cr::Im2ColKernel::Optimised;
        add("phase9 avx2 + opt im2col + reference maxpool", cr::GemmBackend::Avx2Blocked, cr::GemmTiles{}, o, cr::MaxPoolKernel::Reference);
        add("phase10 ... + optimised maxpool", cr::GemmBackend::Avx2Blocked, cr::GemmTiles{}, o, cr::MaxPoolKernel::Optimised);
        if (cr::avx2_supported()) add("phase10 ... + avx2 maxpool", cr::GemmBackend::Avx2Blocked, cr::GemmTiles{}, o, cr::MaxPoolKernel::Avx2);
        else std::printf("AVX2 not supported on this machine: the avx2 backends are not measured\n");
    }
    if (!phase9 && !phase10 && !phase11 && configs.empty()) {
    add("phase6 reference (rowaxpy)", cr::GemmBackend::RowAxpy, cr::GemmTiles{});
    add("blocked 3,128,512,16", cr::GemmBackend::Blocked, cr::GemmTiles{});
    add("packed  3,128,512,16", cr::GemmBackend::PackedBlocked, cr::GemmTiles{});
    if (!phase8_only) {
        add("blocked 4,128,128,16 (spills)", cr::GemmBackend::Blocked, cr::GemmTiles{4, 128, 128, 16});
        add("blocked streaming 4,1024,64", cr::GemmBackend::Blocked, cr::GemmTiles{4, 1024, 64, 0});
    }
    if (cr::avx2_supported()) {  // Phase 8: explicit AVX2, optional
        add("avx2 3,128,512,16", cr::GemmBackend::Avx2Blocked, cr::GemmTiles{});
        add("avx2 6,128,512,16", cr::GemmBackend::Avx2Blocked, cr::GemmTiles{6, 128, 512, 16});
    } else {
        std::printf("AVX2 not supported on this machine: the avx2 backends are not measured\n");
    }
    }

    for (auto& b : backends) {
        const auto t0 = Clock::now();
        const cr::Status st = cr::Executor::create(*loaded.model, b->ex, b->options);
        b->create_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (!st.ok()) {
            std::fprintf(stderr, "create failed (%s): %s\n", b->name.c_str(), st.what());
            return 1;
        }
    }
    std::size_t pool_node = 0;
    for (const cm::NodeInfo& nd : loaded.model->nodes()) if (nd.op == cm::OpType::MaxPool) pool_node = nd.index;
    if (node_times)
        for (auto& b : backends) {
            const cr::Status st = b->ex.enable_profiling(true);
            if (!st.ok()) { std::fprintf(stderr, "enable_profiling failed: %s\n", st.what()); return 1; }
        }
    const std::vector<float> input = cb::make_input(150528, 0);
    cr::Shape shape;
    cr::make_shape({1, 3, 224, 224}, shape);
    cr::TensorView in;
    cr::make_view(input.data(), shape, in);

    auto run_once = [&](Backend& b, double* ms) {
        cr::TensorView out;
        const auto t0 = Clock::now();
        const cr::Status st = b.ex.run(in, out);
        const auto t1 = Clock::now();
        if (!st.ok()) { std::fprintf(stderr, "run failed (%s): %s\n", b.name.c_str(), st.what()); return false; }
        const std::string c = cb::fnv1a64_hex(out.data, out.count);
        if (b.checksum.empty()) b.checksum = c;
        else if (b.checksum != c) { std::fprintf(stderr, "checksum changed (%s)\n", b.name.c_str()); return false; }
        if (ms) *ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ms && node_times) {
            b.pool_ms.push_back(static_cast<double>(b.ex.node_nanoseconds()[pool_node]) / 1e6);
            double conv = 0, panel = 0, gemm = 0;
            for (const cm::NodeInfo& nd : loaded.model->nodes()) {
                if (nd.op != cm::OpType::Conv) continue;
                conv += static_cast<double>(b.ex.node_nanoseconds()[nd.index]) / 1e6;
                panel += static_cast<double>(b.ex.node_im2col_nanoseconds()[nd.index]) / 1e6;
                gemm += static_cast<double>(b.ex.node_gemm_nanoseconds()[nd.index]) / 1e6;
            }
            b.conv_ms.push_back(conv);
            b.panel_ms.push_back(panel);
            b.gemm_ms.push_back(gemm);
        }
        return true;
    };
    for (int w = 0; w < warmup; ++w)
        for (auto& b : backends) if (!run_once(*b, w == 0 && !node_times ? &b->first_ms : nullptr)) return 1;

    const std::size_t nb = backends.size();
    const std::size_t alt = phase9 ? 2 : 1;  // (Phase 10: the first optimised MaxPool)  // second baseline: Phase 7 blocked (with the reference im2col in --phase9)
    for (int r = 0; r < rounds; ++r) {
        for (std::size_t k = 0; k < nb; ++k) {  // rotate the starting backend so no backend always follows the same one
            Backend& b = *backends[(static_cast<std::size_t>(r) + k) % nb];
            for (int u = 0; u < burst; ++u) if (!run_once(b, nullptr)) return 1;
            double ms = 0;
            if (!run_once(b, &ms)) return 1;
            b.ms.resize(static_cast<std::size_t>(r) + 1);
            b.ms[static_cast<std::size_t>(r)] = ms;
        }
    }
    const bool any_fma = std::any_of(backends.begin(), backends.end(), [](const auto& b) { return b->ex.fma_active(); });
    std::string fma_checksum;  // FMA stacks form their own group: identical to each other, not to the others (the size of the difference is tested in test_executor_variants)
    for (auto& b : backends) {
        if (!b->ex.fma_active()) continue;
        if (fma_checksum.empty()) fma_checksum = b->checksum;
        if (b->checksum != fma_checksum) { std::fprintf(stderr, "FMA outputs differ: %s\n", b->name.c_str()); return 1; }
    }
    if (backends[0]->ex.fma_active()) { std::fprintf(stderr, "the baseline must not be an FMA backend\n"); return 1; }
    for (auto& b : backends)
        if (!b->ex.fma_active() && b->checksum != backends[0]->checksum) { std::fprintf(stderr, "outputs differ: %s\n", b->name.c_str()); return 1; }

    const convrt::platform::EnvInfo env = convrt::platform::probe_environment();
    std::printf("paired end-to-end comparison, %d rounds, %d warm-up passes, checksum %s identical for all %sbackends\n", rounds, warmup, backends[0]->checksum.c_str(), any_fma ? "non-FMA " : "");
    if (any_fma) std::printf("FMA backends: checksum %s, identical among themselves\n", fma_checksum.c_str());
    std::printf("CPU: %s\n\n", env.cpu_name.c_str());
    std::printf("%-34s %9s %9s %9s %9s %9s | %-22s %s\n", "backend", "mean", "median", "p95", "min", "stddev", "paired speedup median", "[min .. max] over rounds");
    cb::JsonWriter j;
    j.begin_object();
    j.field("schema", "convrt-interleaved-1");
    j.field("timestamp_utc", cb::utc_timestamp());
    j.field("cpu", env.cpu_name);
    j.field("cpu_has_avx2", env.cpu_has_avx2);
    j.field("cpu_has_fma", env.cpu_has_fma);
    j.field("os_saves_ymm_state", env.os_saves_ymm_state);
    j.field("avx2_usable", env.avx2_usable());
    j.field("compiler", env.compiler);
    j.field("model_sha256", sha);
    j.field("rounds", rounds);
    j.field("affinity_mask", affinity);
    j.field("warmup_passes", warmup);
    j.field("burst_untimed_runs", burst);
    j.field("output_checksum_fnv1a64", backends[0]->checksum);
    if (any_fma) j.field("fma_output_checksum_fnv1a64", fma_checksum);
    j.field("mode", any_planned ? "phase13_memory" : !configs.empty() ? "phase12_configs" : sweep11 ? "phase11_sweep" : phase11 ? "phase11" : phase10 ? "phase10" : phase9 ? "phase9" : (phase8_only ? "phase8" : "phase7"));
    j.field("node_times_enabled", node_times);
    j.field("second_baseline", backends[alt]->name);
    j.field("note", "each round runs every backend once in rotating order; speedup = median over rounds of reference_ms/backend_ms for the same round");
    j.key("backends");
    j.begin_array();
    for (auto& b : backends) {
        cb::Stats s;
        std::string err;
        cb::compute_stats(b->ms, s, err);
        std::vector<double> ratios;
        for (int r = 0; r < rounds; ++r) ratios.push_back(backends[0]->ms[static_cast<std::size_t>(r)] / b->ms[static_cast<std::size_t>(r)]);
        std::sort(ratios.begin(), ratios.end());
        const double med = ratios.size() % 2 ? ratios[ratios.size() / 2] : 0.5 * (ratios[ratios.size() / 2 - 1] + ratios[ratios.size() / 2]);
        std::printf("%-34s %9.1f %9.1f %9.1f %9.1f %9.1f | %20.3fx   [%.3f .. %.3f]\n", b->name.c_str(), s.mean, s.median, s.p95, s.min, s.stddev, med, ratios.front(), ratios.back());
        j.begin_object();
        j.field("name", b->name);
        j.field("gemm_backend", std::string(cr::to_string(b->options.gemm)));
        j.field("conv_backend", std::string(cr::to_string(b->options.conv)));
        j.field("panel_bn", b->ex.panel_bn());
        j.field("panel_bk", b->ex.panel_bk());
        j.field("im2col_kernel", std::string(cr::to_string(b->options.im2col)));
        j.field("maxpool_kernel", std::string(cr::to_string(b->options.maxpool)));
        j.field("tile_bm", b->options.tiles.bm);
        j.field("tile_bn", b->options.tiles.bn);
        j.field("tile_bk", b->options.tiles.bk);
        j.field("tile_nr", b->options.tiles.nr);
        j.field("fma_active", b->ex.fma_active());
        j.field("executor_create_ms", b->create_ms);
        j.field("packing_ms", static_cast<double>(b->ex.packing_nanoseconds()) / 1e6);
        j.field("packed_weight_bytes", b->ex.packed_weight_bytes());
        j.field("workspace_bytes", b->ex.workspace_bytes());
        j.field("memory_strategy", std::string(cr::to_string(b->ex.memory_strategy())));
        j.field("intermediate_storage_bytes", b->ex.storage_bytes());
        j.field("first_run_ms", b->first_ms);
        j.field("mean_ms", s.mean);
        j.field("median_ms", s.median);
        j.field("p95_ms", s.p95);
        j.field("min_ms", s.min);
        j.field("stddev_ms", s.stddev);
        j.field("paired_speedup_median", med);
        std::vector<double> vs_blocked;
        for (int r = 0; r < rounds; ++r) vs_blocked.push_back(backends[alt]->ms[static_cast<std::size_t>(r)] / b->ms[static_cast<std::size_t>(r)]);
        std::sort(vs_blocked.begin(), vs_blocked.end());
        const double med_vb = vs_blocked.size() % 2 ? vs_blocked[vs_blocked.size() / 2] : 0.5 * (vs_blocked[vs_blocked.size() / 2 - 1] + vs_blocked[vs_blocked.size() / 2]);
        std::printf("%-34s   vs [%s], paired median %.3fx  [%.3f .. %.3f]\n", "", backends[alt]->name.c_str(), med_vb, vs_blocked.front(), vs_blocked.back());
        j.field("paired_speedup_vs_phase7_blocked_median", med_vb);
        j.field("paired_speedup_vs_phase7_blocked_min", vs_blocked.front());
        j.field("paired_speedup_vs_phase7_blocked_max", vs_blocked.back());
        j.field("paired_speedup_min", ratios.front());
        j.field("paired_speedup_max", ratios.back());
        if (node_times) {  // MaxPool node time measured inside the same runs (profiling on in every executor, so the totals above include its tiny cost)
            std::vector<double> pr;
            for (int r = 0; r < rounds; ++r) pr.push_back(backends[0]->pool_ms[static_cast<std::size_t>(r)] / b->pool_ms[static_cast<std::size_t>(r)]);
            std::sort(pr.begin(), pr.end());
            cb::Stats ps;
            cb::compute_stats(b->pool_ms, ps, err);
            const double pmed = pr.size() % 2 ? pr[pr.size() / 2] : 0.5 * (pr[pr.size() / 2 - 1] + pr[pr.size() / 2]);
            std::printf("%-34s   MaxPool node: median %.4f ms (mean %.4f, min %.4f), paired node speedup %.2fx\n", "", ps.median, ps.mean, ps.min, pmed);
            j.field("maxpool_node_median_ms", ps.median);
            j.field("maxpool_node_mean_ms", ps.mean);
            j.field("maxpool_node_min_ms", ps.min);
            j.field("maxpool_node_p90_ms", ps.p90);
            j.field("maxpool_node_stddev_ms", ps.stddev);
            j.field("maxpool_node_paired_speedup_median", pmed);
            j.key("maxpool_node_samples_ms");
            j.begin_array();
            for (double v : b->pool_ms) j.value(v);
            j.end_array();
            const std::pair<const char*, const std::vector<double>*> parts[] = {{"conv_total_samples_ms", &b->conv_ms}, {"conv_panel_samples_ms", &b->panel_ms}, {"conv_gemm_samples_ms", &b->gemm_ms}};
            for (const auto& part : parts) {
                j.key(part.first);
                j.begin_array();
                for (double v : *part.second) j.value(v);
                j.end_array();
            }
        }
        j.key("samples_ms");
        j.begin_array();
        for (double v : b->ms) j.value(v);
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
