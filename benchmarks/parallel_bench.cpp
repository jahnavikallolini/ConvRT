// Phase 14 measurements of the thread pool, the multithreaded GEMM and the network. One process is one sample of buffer placement and machine state; the driver
// phase14_threads.py runs several and computes the statistics. Every round runs every configuration once, in rotating order. Not run by CTest.
//
//   convrt_parallel_bench pool    --output F [--rounds N]                       creation, destruction and job overhead per worker count
//   convrt_parallel_bench gemm    --output F [--rounds N] --config ...          isolated GEMM on the 11 Conv shapes of ResNet-18
//   convrt_parallel_bench network --output F [--rounds N] --config ...          whole inferences, then profiled ones (per node and per worker)
//   convrt_parallel_bench compute --output F [--rounds N] --config ...          multiply-add rate of independent GEMMs that fit the L1 caches (no shared data, no memory traffic)
//   convrt_parallel_bench streams --output F [--rounds N] --config ...          inferences per second of S independent executors running at the same time
// --config NAME=STACK:THREADS:AFFINITY:SCHEDULE[:MEMORY[:SPIN_US[:MAXPOOL]]], e.g. a=fused_avx2fma:4:mixed:static:planned. STACK is im2col_ or fused_ + a GEMM backend name;
// in streams and compute mode THREADS is the number of single-threaded executors, stream i pinned to processor i of AFFINITY.
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "benchmark_support.h"
#include "model/loader.h"
#include "platform/cpu_topology.h"
#include "platform/env_probe.h"
#include "runtime/executor.h"
#include "runtime/operators/gemm_avx2_dispatch.h"
#include "runtime/operators/gemm_parallel.h"

namespace cb = convrt::bench;
namespace cm = convrt::model;
namespace cp = convrt::platform;
using namespace convrt::runtime;
using Clock = std::chrono::steady_clock;
using Vec = std::vector<float>;

namespace {
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
int fail(const std::string& what) { std::fprintf(stderr, "%s\n", what.c_str()); return 1; }
double median(Vec::size_type n, std::vector<double> v) { std::sort(v.begin(), v.end()); return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); }
void write(cb::JsonWriter& j, const char* key, const std::vector<double>& v) { j.key(key); j.begin_array(); for (double x : v) j.value(x); j.end_array(); }

struct Config {
    std::string name, stack, affinity_name, schedule_name, memory = "separate", maxpool = "reference";
    ExecutorOptions options;
};

bool parse(const std::string& text, Config& c) {
    const std::size_t eq = text.find('=');
    if (eq == std::string::npos) return false;
    c.name = text.substr(0, eq);
    std::vector<std::string> f;
    for (std::size_t p = eq + 1;;) {
        const std::size_t q = text.find(':', p);
        f.push_back(text.substr(p, q == std::string::npos ? q : q - p));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    if (f.size() < 4 || f.size() > 7) return false;
    c.stack = f[0]; c.affinity_name = f[2]; c.schedule_name = f[3];
    if (f.size() > 4) c.memory = f[4];
    ExecutorOptions& o = c.options;
    const std::size_t us = f[0].find('_');
    const std::string conv = f[0].substr(0, us), gemm = us == std::string::npos ? "" : f[0].substr(us + 1);
    if (conv != "im2col" && conv != "fused") return false;
    o.conv = conv == "fused" ? ConvBackend::FusedIm2ColGemm : ConvBackend::Im2Col;
    if (conv == "im2col") o.im2col = Im2ColKernel::Optimised;
    int g = 0;
    while (gemm_is_known(static_cast<GemmBackend>(g)) && gemm != to_string(static_cast<GemmBackend>(g))) ++g;
    if (!gemm_is_known(static_cast<GemmBackend>(g))) return false;
    o.gemm = static_cast<GemmBackend>(g);
    if (gemm_needs_avx2(o.gemm)) o.tiles.bm = 6;
    o.threads = static_cast<u32>(std::atoi(f[1].c_str()));
    int a = 0, s = 0;
    while (a <= 3 && f[2] != cp::to_string(static_cast<cp::CoreAffinity>(a))) ++a;
    while (s <= 2 && f[3] != to_string(static_cast<Schedule>(s))) ++s;
    if (a > 3 || s > 2 || (c.memory != "separate" && c.memory != "planned")) return false;
    o.affinity.strategy = static_cast<cp::CoreAffinity>(a);
    o.schedule = static_cast<Schedule>(s);
    o.memory = c.memory == "planned" ? MemoryStrategy::Planned : MemoryStrategy::Separate;
    if (f.size() > 5) o.spin_us = static_cast<u32>(std::atoi(f[5].c_str()));
    if (f.size() > 6) {
        c.maxpool = f[6];
        if (c.maxpool != "reference" && c.maxpool != "avx2") return false;
        if (c.maxpool == "avx2") o.maxpool = MaxPoolKernel::Avx2;
    }
    return true;
}
void describe(cb::JsonWriter& j, const Config& c) {
    j.field("name", c.name); j.field("stack", c.stack); j.field("threads", c.options.threads); j.field("affinity", c.affinity_name);
    j.field("schedule", c.schedule_name); j.field("memory", c.memory); j.field("spin_us", c.options.spin_us); j.field("maxpool", c.maxpool);
}

int bench_pool(cb::JsonWriter& j, int rounds) {
    const u32 logical = static_cast<u32>(cp::detect_cpu_topology().processors.size());
    struct Row { u32 workers; std::vector<double> create, destroy, hot, cold; };
    std::vector<Row> rows;
    for (const u32 n : {1u, 2u, 4u, 6u, 8u, 10u, 12u}) if (n <= logical) rows.push_back({n, {}, {}, {}, {}});
    for (int r = 0; r < rounds; ++r)
        for (std::size_t i = 0; i < rows.size(); ++i) {
            Row& x = rows[(i + static_cast<std::size_t>(r)) % rows.size()];
            ThreadPoolOptions o;
            o.workers = x.workers;
            std::unique_ptr<ThreadPool> p;
            auto t = Clock::now();
            if (!ThreadPool::create(o, p).ok()) return fail("cannot create a pool");
            x.create.push_back(ms_since(t) * 1e3);
            const auto nothing = [](void*, u32) noexcept {};
            for (int k = 0; k < 200; ++k) p->run(nothing, nullptr);
            t = Clock::now();
            for (int k = 0; k < 2000; ++k) p->run(nothing, nullptr);  // the workers are still spinning
            x.hot.push_back(ms_since(t) * 1e3 / 2000);
            double cold = 0;
            for (int k = 0; k < 20; ++k) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));  // the workers are asleep
                t = Clock::now();
                p->run(nothing, nullptr);
                cold += ms_since(t) * 1e3;
            }
            x.cold.push_back(cold / 20);
            t = Clock::now();
            p.reset();
            x.destroy.push_back(ms_since(t) * 1e3);
        }
    j.key("pools");
    j.begin_array();
    for (const Row& x : rows) {
        j.begin_object();
        j.field("workers", x.workers);
        write(j, "create_us", x.create); write(j, "destroy_us", x.destroy); write(j, "job_hot_us", x.hot); write(j, "job_cold_us", x.cold);
        j.end_object();
    }
    j.end_array();
    return 0;
}

struct GemmShape { const char* name; u64 m, k, p; int count; };
const GemmShape kShapes[] = {{"stem", 64, 147, 12544, 1}, {"layer1", 64, 576, 3136, 4}, {"layer2.down", 128, 64, 784, 1}, {"layer2.first", 128, 576, 784, 1}, {"layer2", 128, 1152, 784, 3},
                             {"layer3.down", 256, 128, 196, 1}, {"layer3.first", 256, 1152, 196, 1}, {"layer3", 256, 2304, 196, 3}, {"layer4.down", 512, 256, 49, 1}, {"layer4.first", 512, 2304, 49, 1}, {"layer4", 512, 4608, 49, 3}};
constexpr std::size_t kShapeCount = sizeof kShapes / sizeof kShapes[0];

int bench_gemm(cb::JsonWriter& j, int rounds, const std::vector<Config>& configs) {
    struct Data { Vec a, b, bias, y, ref_plain, ref_fma; };
    std::vector<Data> data(kShapeCount);
    for (std::size_t s = 0; s < kShapeCount; ++s) {
        const GemmShape& g = kShapes[s];
        Data& d = data[s];
        d.a = cb::make_input(g.k * g.p, s); d.b = cb::make_input(g.m * g.k, s + 100); d.bias = cb::make_input(g.m, s + 200);
        d.y.assign(g.m * g.p, 0.0f);
    }
    struct State { std::unique_ptr<ThreadPool> pool; ParallelContext ctx; std::vector<Vec> packed; std::vector<std::vector<double>> ms; };
    std::vector<State> st(configs.size());
    const cp::CpuTopology topology = cp::detect_cpu_topology();
    const auto once = [&](std::size_t c, std::size_t s) {
        const GemmShape& g = kShapes[s];
        Data& d = data[s];
        const Vec& w = st[c].packed.empty() ? d.b : st[c].packed[s];
        return gemm_bias_parallel(st[c].ctx, configs[c].options.gemm, w.data(), w.size(), g.m, g.k, d.a.data(), g.p, d.bias.data(), d.y.data(), configs[c].options.tiles).ok();
    };
    const auto pin = [&](std::size_t c, cp::ScopedThreadAffinity& a) { unsigned long e = 0; const cp::ProcessorId* p = st[c].pool->caller_pin(); return p == nullptr || a.pin(*p, e); };
    for (std::size_t c = 0; c < configs.size(); ++c) {
        const ExecutorOptions& o = configs[c].options;
        ThreadPoolOptions po;
        po.workers = o.threads; po.spin_us = o.spin_us;
        std::string why;
        if (cp::select_processors(topology, o.affinity, o.threads, po.pins, why) != cp::AffinityError::None) return fail(configs[c].name + ": " + why);
        if (!ThreadPool::create(po, st[c].pool).ok()) return fail("cannot create a pool");
        st[c].ctx.pool = st[c].pool.get(); st[c].ctx.schedule = o.schedule;
        st[c].ms.resize(kShapeCount);
        cp::ScopedThreadAffinity a;
        if (!pin(c, a)) return fail("cannot pin the caller");
        for (std::size_t s = 0; s < kShapeCount; ++s) {
            const GemmShape& g = kShapes[s];
            if (gemm_is_packed(o.gemm)) {
                u64 n = 0;
                if (!gemm_packed_floats(g.m, g.k, o.tiles.bm, n).ok()) return 1;
                st[c].packed.emplace_back(n);
                const Status ps = o.gemm == GemmBackend::PackedBlocked ? gemm_pack_weights(data[s].b.data(), g.m, g.k, o.tiles.bm, st[c].packed[s].data(), n)
                                                                       : gemm_pack_weights_blocks(data[s].b.data(), g.m, g.k, o.tiles.bm, o.tiles.bk, st[c].packed[s].data(), n);
                if (!ps.ok()) return 1;
            }
            if (!once(c, s)) return fail(configs[c].name + ": GEMM failed");
            Vec& ref = gemm_wants_fma(o.gemm) ? data[s].ref_fma : data[s].ref_plain;  // every configuration must agree bit for bit within its group
            if (ref.empty()) ref = data[s].y;
            else if (ref != data[s].y) return fail(configs[c].name + ": results differ");
        }
    }
    for (int r = 0; r < rounds; ++r)
        for (std::size_t i = 0; i < configs.size(); ++i) {
            const std::size_t c = (i + static_cast<std::size_t>(r)) % configs.size();
            cp::ScopedThreadAffinity a;
            if (!pin(c, a)) return fail("cannot pin the caller");
            for (std::size_t s = 0; s < kShapeCount; ++s) {
                if (!once(c, s)) return 1;  // untimed: this configuration's cores and caches warm up
                const auto t = Clock::now();
                if (!once(c, s)) return 1;
                st[c].ms[s].push_back(ms_since(t));
            }
        }
    j.key("shapes");
    j.begin_array();
    for (const GemmShape& g : kShapes) { j.begin_object(); j.field("name", g.name); j.field("m", g.m); j.field("k", g.k); j.field("p", g.p); j.field("count", g.count); j.end_object(); }
    j.end_array();
    j.key("configs");
    j.begin_array();
    for (std::size_t c = 0; c < configs.size(); ++c) {
        std::vector<double> total(static_cast<std::size_t>(rounds), 0.0), per;
        for (std::size_t s = 0; s < kShapeCount; ++s) {
            for (std::size_t r = 0; r < total.size(); ++r) total[r] += st[c].ms[s][r] * kShapes[s].count;
            per.push_back(median(total.size(), st[c].ms[s]));
        }
        j.begin_object();
        describe(j, configs[c]);
        write(j, "network_samples_ms", total);  // all 20 convolutions
        write(j, "shape_median_ms", per);
        j.end_object();
        std::printf("%-28s %8.2f ms\n", configs[c].name.c_str(), median(total.size(), total));
    }
    j.end_array();
    return 0;
}

struct Net {
    Executor ex;
    double create_ms = 0, first_ms = 0;
    std::vector<double> ms, profiled_ms, pool_wall, jobs;
    std::vector<std::vector<double>> node, busy, barrier, wake;  // per node / per worker, one sample per profiled round
    std::string checksum;
};

int bench_network(cb::JsonWriter& j, const cm::Model& model, int rounds, int profiled, const std::vector<Config>& configs) {
    const Vec input = cb::make_input(150528, 0);
    Shape shape;
    make_shape({1, 3, 224, 224}, shape);
    TensorView in;
    make_view(input.data(), shape, in);
    std::vector<Net> nets(configs.size());
    const auto run = [&](Net& n, double& ms) {
        TensorView out;
        const auto t = Clock::now();
        const Status st = n.ex.run(in, out);
        ms = ms_since(t);
        if (!st.ok()) { std::fprintf(stderr, "%s\n", st.what()); return false; }
        const std::string sum = cb::fnv1a64_hex(out.data, out.count);
        if (n.checksum.empty()) n.checksum = sum;
        return n.checksum == sum;
    };
    std::string group[2];
    for (std::size_t c = 0; c < configs.size(); ++c) {
        const auto t = Clock::now();
        const Status st = Executor::create(model, nets[c].ex, configs[c].options);
        nets[c].create_ms = ms_since(t);
        if (!st.ok()) return fail(configs[c].name + ": " + st.what());
        if (!run(nets[c], nets[c].first_ms)) return fail(configs[c].name + ": run failed");
        std::string& g = group[nets[c].ex.fma_active()];
        if (g.empty()) g = nets[c].checksum;
        if (g != nets[c].checksum) return fail(configs[c].name + ": outputs differ");
    }
    for (int r = 0; r < rounds + profiled; ++r)
        for (std::size_t i = 0; i < configs.size(); ++i) {
            Net& n = nets[(i + static_cast<std::size_t>(r)) % configs.size()];
            const bool prof = r >= rounds;
            double ms = 0;
            if (!run(n, ms)) return fail("run failed or output changed");  // untimed: a stream of inferences, not the first one after another configuration
            if (prof && !n.ex.enable_profiling(true).ok()) return 1;
            if (!run(n, ms)) return fail("run failed or output changed");
            if (!prof) { n.ms.push_back(ms); continue; }
            n.profiled_ms.push_back(ms);
            const std::size_t nodes = model.nodes().size();
            n.node.resize(nodes);
            for (std::size_t k = 0; k < nodes; ++k) n.node[k].push_back(static_cast<double>(n.ex.node_nanoseconds()[k]) / 1e6);
            if (const ThreadPool* p = n.ex.thread_pool()) {
                n.busy.resize(p->workers()); n.barrier.resize(p->workers()); n.wake.resize(p->workers());
                n.pool_wall.push_back(static_cast<double>(p->stats().wall_ns) / 1e6);
                n.jobs.push_back(static_cast<double>(p->stats().jobs));
                for (u32 w = 0; w < p->workers(); ++w) {
                    n.busy[w].push_back(static_cast<double>(p->worker_stats(w).busy_ns) / 1e6);
                    n.barrier[w].push_back(static_cast<double>(p->worker_stats(w).barrier_ns) / 1e6);
                    n.wake[w].push_back(static_cast<double>(p->worker_stats(w).wake_ns) / 1e6);
                }
            }
            if (!n.ex.enable_profiling(false).ok()) return 1;
        }
    j.key("nodes");
    j.begin_array();
    for (const cm::NodeInfo& nd : model.nodes()) j.value(std::string(to_string(nd.op)));
    j.end_array();
    j.key("configs");
    j.begin_array();
    for (std::size_t c = 0; c < configs.size(); ++c) {
        const Net& n = nets[c];
        j.begin_object();
        describe(j, configs[c]);
        j.field("create_ms", n.create_ms); j.field("first_run_ms", n.first_ms); j.field("checksum", n.checksum);
        j.field("workspace_bytes", n.ex.workspace_bytes()); j.field("intermediate_storage_bytes", n.ex.storage_bytes()); j.field("packed_weight_bytes", n.ex.packed_weight_bytes());
        write(j, "samples_ms", n.ms);
        const auto medians = [&](const char* key, const std::vector<std::vector<double>>& v) {
            std::vector<double> m;
            for (const auto& x : v) m.push_back(median(x.size(), x));
            write(j, key, m);
        };
        if (profiled > 0) {
            write(j, "profiled_ms", n.profiled_ms);
            medians("node_median_ms", n.node);
            medians("worker_busy_median_ms", n.busy); medians("worker_barrier_median_ms", n.barrier); medians("worker_wake_median_ms", n.wake);
            write(j, "parallel_region_ms", n.pool_wall); write(j, "pool_jobs", n.jobs);
        }
        j.end_object();
        std::printf("%-28s %8.2f ms\n", configs[c].name.c_str(), median(n.ms.size(), n.ms));
    }
    j.end_array();
    return 0;
}

// Every thread repeats its own small GEMM: 48x32x32, 16 KiB in total, so it runs from its core's L1 cache. The rate of N threads against one is what the cores can
// deliver together when neither memory nor synchronisation is involved, i.e. it shows the effect of core type, SMT and clock frequency alone.
int bench_compute(cb::JsonWriter& j, int rounds, const std::vector<Config>& configs) {
    const cp::CpuTopology topology = cp::detect_cpu_topology();
    std::vector<std::vector<cp::ProcessorId>> cpus(configs.size());
    std::vector<std::vector<double>> rates(configs.size());
    for (std::size_t c = 0; c < configs.size(); ++c) {
        std::string why;
        if (configs[c].options.affinity.strategy == cp::CoreAffinity::Default || cp::select_processors(topology, configs[c].options.affinity, configs[c].options.threads, cpus[c], why) != cp::AffinityError::None) {
            return fail(configs[c].name + ": compute mode needs a satisfiable affinity");
        }
    }
    for (int r = 0; r < rounds; ++r)
        for (std::size_t i = 0; i < configs.size(); ++i) {
            const std::size_t c = (i + static_cast<std::size_t>(r)) % configs.size();
            std::atomic<u32> ready{0};
            std::atomic<bool> go{false}, bad{false};
            std::vector<double> rate(cpus[c].size());
            std::vector<std::thread> threads;
            for (std::size_t k = 0; k < cpus[c].size(); ++k)
                threads.emplace_back([&, k] {
                    constexpr u64 M = 48, K = 32, P = 32;
                    unsigned long e = 0;
                    if (!cp::pin_current_thread(cpus[c][k], e)) bad = true;
                    const Vec a = cb::make_input(K * P, 1), b = cb::make_input(M * K, 2), bias = cb::make_input(M, 3);
                    Vec y(M * P);
                    ++ready;
                    while (!go) std::this_thread::yield();
                    const auto t0 = Clock::now();
                    double n = 0;
                    do {
                        for (int q = 0; q < 1000; ++q)
                            if (!gemm_bias_avx2_variant(GemmBackend::Avx2Fma, b.data(), b.size(), M, K, a.data(), P, bias.data(), y.data(), GemmTiles{6, 128, 256, 16}).ok()) bad = true;
                        n += 1000;
                    } while (Clock::now() - t0 < std::chrono::milliseconds(1500));
                    rate[k] = n * static_cast<double>(M * K * P) / (ms_since(t0) * 1e6);
                });
            while (ready < cpus[c].size()) std::this_thread::yield();
            go = true;
            for (std::thread& t : threads) t.join();
            if (bad) return fail("compute mode failed");
            double total = 0;
            for (double x : rate) total += x;
            rates[c].push_back(total);
        }
    j.key("configs");
    j.begin_array();
    for (std::size_t c = 0; c < configs.size(); ++c) {
        j.begin_object();
        describe(j, configs[c]);
        write(j, "giga_macs_per_second", rates[c]);
        j.end_object();
        std::printf("%-28s %8.2f GMAC/s\n", configs[c].name.c_str(), median(rates[c].size(), rates[c]));
    }
    j.end_array();
    return 0;
}

int bench_streams(cb::JsonWriter& j, const cm::Model& model, int rounds, const std::vector<Config>& configs) {
    const Vec input = cb::make_input(150528, 0);
    Shape shape;
    make_shape({1, 3, 224, 224}, shape);
    const cp::CpuTopology topology = cp::detect_cpu_topology();
    struct State { std::vector<Executor> ex; std::vector<double> rate, latency; };
    std::vector<State> st(configs.size());
    for (std::size_t c = 0; c < configs.size(); ++c) {
        std::vector<cp::ProcessorId> cpu;
        std::string why;
        ExecutorOptions o = configs[c].options;
        const u32 streams = o.threads;
        if (cp::select_processors(topology, o.affinity, streams, cpu, why) != cp::AffinityError::None) return fail(configs[c].name + ": " + why);
        o.threads = 1;
        for (u32 s = 0; s < streams; ++s) {
            if (!cpu.empty()) { o.affinity.strategy = cp::CoreAffinity::Explicit; o.affinity.group = cpu[s].group; o.affinity.mask = 1ull << cpu[s].number; }
            st[c].ex.emplace_back();
            const Status r = Executor::create(model, st[c].ex.back(), o);
            if (!r.ok()) return fail(r.what());
        }
    }
    for (int r = 0; r < rounds; ++r)
        for (std::size_t i = 0; i < configs.size(); ++i) {
            State& s = st[(i + static_cast<std::size_t>(r)) % configs.size()];
            std::atomic<u32> ready{0};
            std::atomic<bool> go{false}, bad{false};
            const auto window = std::chrono::milliseconds(1500);
            std::vector<double> rate(s.ex.size());
            std::vector<std::thread> threads;
            for (std::size_t k = 0; k < s.ex.size(); ++k)
                threads.emplace_back([&, k] {
                    TensorView in, out;
                    make_view(input.data(), shape, in);
                    if (!s.ex[k].run(in, out).ok()) bad = true;
                    ++ready;
                    while (!go) std::this_thread::yield();
                    const auto t0 = Clock::now();
                    int n = 0;
                    do { if (!s.ex[k].run(in, out).ok()) bad = true; ++n; } while (Clock::now() - t0 < window);
                    rate[k] = n / (ms_since(t0) / 1e3);  // of this stream, over its own whole number of inferences
                });
            while (ready < s.ex.size()) std::this_thread::yield();
            go = true;
            for (std::thread& t : threads) t.join();
            if (bad) return fail("a stream failed");
            double total = 0, mean = 0;
            for (double x : rate) { total += x; mean += 1e3 / x / static_cast<double>(rate.size()); }
            s.rate.push_back(total);
            s.latency.push_back(mean);
        }
    j.key("configs");
    j.begin_array();
    for (std::size_t c = 0; c < configs.size(); ++c) {
        j.begin_object();
        describe(j, configs[c]);
        j.field("streams", static_cast<std::uint64_t>(st[c].ex.size()));
        write(j, "inferences_per_second", st[c].rate);
        write(j, "mean_stream_latency_ms", st[c].latency);
        j.end_object();
        std::printf("%-28s %8.2f inf/s\n", configs[c].name.c_str(), median(st[c].rate.size(), st[c].rate));
    }
    j.end_array();
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    std::string model_path = "artifacts/model/resnet18.cvrt", out_path;
    int rounds = 10, profiled = 3;
    std::vector<Config> configs;
    bool ok = mode == "pool" || mode == "gemm" || mode == "network" || mode == "streams" || mode == "compute";
    for (int i = 2; ok && i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc) { ok = false; break; }
        const std::string v = argv[++i];
        if (a == "--model") model_path = v;
        else if (a == "--output") out_path = v;
        else if (a == "--rounds") rounds = std::atoi(v.c_str());
        else if (a == "--profiled") profiled = std::atoi(v.c_str());
        else if (a == "--config") { Config c; ok = parse(v, c); configs.push_back(c); if (!ok) std::fprintf(stderr, "bad --config '%s'\n", v.c_str()); }
        else ok = false;
    }
    if (!ok || out_path.empty() || rounds < 1 || rounds > 1000 || profiled < 0 || profiled > 1000 || (mode != "pool" && configs.empty())) {
        std::fprintf(stderr, "usage: convrt_parallel_bench pool|gemm|network|streams|compute --output FILE [--rounds N] [--profiled N] [--model FILE] [--config NAME=STACK:THREADS:AFFINITY:SCHEDULE[:MEMORY[:SPIN_US[:MAXPOOL]]] ...]\n");
        return 2;
    }
    cb::JsonWriter j;
    j.begin_object();
    j.field("schema", "convrt-parallel-1"); j.field("mode", mode); j.field("timestamp_utc", cb::utc_timestamp());
    j.field("cpu", cp::probe_environment().cpu_name); j.field("topology", cp::format_cpu_topology(cp::detect_cpu_topology())); j.field("rounds", rounds);
    int rc = 0;
    if (mode == "pool") rc = bench_pool(j, rounds);
    else if (mode == "gemm") rc = bench_gemm(j, rounds, configs);
    else if (mode == "compute") rc = bench_compute(j, rounds, configs);
    else {
        const cm::LoadResult loaded = cm::load_model(model_path);
        if (!loaded.ok()) return fail("model load failed: " + loaded.error.message);
        rc = mode == "network" ? bench_network(j, *loaded.model, rounds, profiled, configs) : bench_streams(j, *loaded.model, rounds, configs);
    }
    if (rc != 0) return rc;
    j.end_object();
    std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
    f << j.str() << "\n";
    return f ? 0 : fail("cannot write " + out_path);
}
