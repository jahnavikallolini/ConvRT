// Phase 14: the whole network with several threads against the single-threaded executor with the same backend and separate buffers. Bit for bit, for all 49 node
// outputs. argv: model.cvrt, reference dir, real-images dir, part. With separate buffers every tensor can be compared after run(); with the planned arena the
// nodes are executed one at a time and each output is compared when it is written, together with a check that nothing else in the arena changed.
#include <windows.h>
#include <tlhelp32.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include "model/loader.h"
#include "npy_reader.h"
#include "runtime/cpu_features.h"
#include "runtime/executor.h"

using namespace convrt::runtime;
using convrt::platform::CoreAffinity;
namespace cm = convrt::model;
using Vec = std::vector<float>;

// Counts every C++ allocation of the process, on any thread.
static std::atomic<long long> g_allocations{0};
void* operator new(std::size_t n) {
    ++g_allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace convrt::runtime {
struct ExecutorInspector {
    static TensorView view(const Executor& e, u32 id) { return e.views_[id]; }
    static void set_view(Executor& e, u32 id, const TensorView& v) { e.views_[id] = v; }
    static const cm::AlignedBuffer& arena(const Executor& e) { return e.arena_; }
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
struct Case { Vec input, logits; };

struct Cfg { const char* name; const char* part; ConvBackend conv; GemmBackend gemm; GemmTiles tiles; };
constexpr ConvBackend I = ConvBackend::Im2Col, F = ConvBackend::FusedIm2ColGemm;
constexpr GemmTiles T6{6, 128, 512, 16};
// every combination that can use more than one thread (test_options() checks the list against Executor::create)
static const Cfg kCfgs[] = {
    {"im2col rowaxpy", "scalar", I, GemmBackend::RowAxpy, {}},        {"im2col blocked", "scalar", I, GemmBackend::Blocked, {}},
    {"im2col packed", "scalar", I, GemmBackend::PackedBlocked, {}},   {"fused blocked", "scalar", F, GemmBackend::Blocked, {}},
    {"fused packed", "scalar", F, GemmBackend::PackedBlocked, {}},    {"im2col avx2", "im2col", I, GemmBackend::Avx2Blocked, T6},
    {"im2col avx2fma", "im2col", I, GemmBackend::Avx2Fma, T6},        {"im2col avx2packed", "im2col", I, GemmBackend::Avx2Packed, T6},
    {"im2col avx2packedfma", "im2col", I, GemmBackend::Avx2PackedFma, T6}, {"fused avx2", "fused", F, GemmBackend::Avx2Blocked, T6},
    {"fused avx2fma", "fused", F, GemmBackend::Avx2Fma, T6},          {"fused avx2packed", "fused", F, GemmBackend::Avx2Packed, T6},
    {"fused avx2packedfma", "fused", F, GemmBackend::Avx2PackedFma, T6},
};
#ifdef NDEBUG
constexpr bool kFull = true;
#else
constexpr bool kFull = false;  // unoptimised scalar kernels: Debug runs them on one seed and one real image, Release on all 13 inputs
#endif
constexpr MemoryStrategy S = MemoryStrategy::Separate, P = MemoryStrategy::Planned;

static ExecutorOptions options(const Cfg& c, MemoryStrategy m, u32 threads, Schedule s = Schedule::Contiguous, CoreAffinity a = CoreAffinity::Default) {
    ExecutorOptions o;
    o.conv = c.conv; o.gemm = c.gemm; o.tiles = c.tiles; o.memory = m; o.threads = threads; o.schedule = s; o.affinity.strategy = a;
    if (c.conv == I) o.im2col = Im2ColKernel::Optimised;
    return o;
}
static bool usable(const Cfg& c) { return !gemm_needs_avx2(c.gemm) || avx2_supported(); }

// 49 = every node's output equals the reference executor's, which has just run the same input
static int equal_tensors(const Executor& ref, Executor& ex, const TensorView& in) {
    int equal = 0;
    if (ex.memory_strategy() == S) {
        for (const cm::NodeInfo& nd : model().nodes()) equal += same(In::view(ex, nd.output), In::view(ref, nd.output));
        return equal;
    }
    const cm::AlignedBuffer& arena = In::arena(ex);
    std::vector<unsigned char> before(arena.size());
    In::set_view(ex, model().input_tensor_id(), in);
    for (const cm::NodeInfo& nd : model().nodes()) {
        std::memcpy(before.data(), arena.data(), before.size());
        if (!In::execute(ex, nd).ok()) return equal;
        const TensorAllocation& t = ex.memory_plan().tensors[nd.output];
        const std::size_t lo = static_cast<std::size_t>(t.offset), hi = nd.op == cm::OpType::Reshape ? lo : static_cast<std::size_t>(t.offset + t.bytes);
        const bool clean = std::memcmp(before.data(), arena.data(), lo) == 0 && std::memcmp(before.data() + hi, arena.data() + hi, before.size() - hi) == 0;
        equal += clean && same(In::view(ex, nd.output), In::view(ref, nd.output));
    }
    return equal;
}
static void compare(Executor& ref, Executor& ex, const Case& c) {
    const TensorView in = view_of(c.input);
    TensorView a, b;
    CHECK(ref.run(in, a).ok() && ex.run(in, b).ok() && same(a, b));
    if (!a.data || !b.data) return;
    float worst = 0;
    for (std::size_t k = 0; k < 1000; ++k) worst = std::max(worst, std::fabs(b.data[k] - c.logits[k]));
    CHECK(worst < 1e-3f);  // against PyTorch, as in test_executor
    CHECK(std::max_element(b.data, b.data + 1000) - b.data == std::max_element(c.logits.begin(), c.logits.end()) - c.logits.begin());
    CHECK(equal_tensors(ref, ex, in) == 49);
}

static void test_equivalence(const std::vector<Case>& cases, const std::string& part) {
    for (const Cfg& c : kCfgs) {
        if (part != c.part) continue;
        if (!usable(c)) { std::printf("  %-22s SKIPPED (no AVX2)\n", c.name); continue; }
        const int before = g_failures;
        const bool reduced = !kFull && !gemm_needs_avx2(c.gemm);
        Executor ref;
        CHECK(Executor::create(model(), ref, options(c, S, 1)).ok() && ref.threads() == 1 && ref.thread_pool() == nullptr);
        int inputs = 0;
        for (const MemoryStrategy m : {S, P})
            for (const u32 threads : {2u, 4u, 12u}) {
                Executor ex;
                CHECK(Executor::create(model(), ex, options(c, m, threads)).ok() && ex.threads() == threads);
                if (!ex.valid()) continue;
                inputs = 0;
                for (std::size_t i = 0; i < cases.size(); ++i) {
                    if (reduced && i != 0 && i != 3) continue;
                    compare(ref, ex, cases[i]);
                    ++inputs;
                }
            }
        std::printf("  %-22s 2, 4 and 12 threads, separate and planned, %d inputs each: %s\n", c.name, inputs, g_failures == before ? "49/49 tensors and logits bit-identical" : "FAILED");
        std::fflush(stdout);
    }
}

static void test_schedules(const std::vector<Case>& cases) {
    int configs = 0;
    const bool hybrid = convrt::platform::detect_cpu_topology().hybrid();
    for (const Cfg& c : kCfgs) {
        if (!usable(c) || (!kFull && !gemm_needs_avx2(c.gemm))) continue;
        Executor ref;
        CHECK(Executor::create(model(), ref, options(c, S, 1)).ok());
        const auto one = [&](u32 threads, Schedule s, CoreAffinity a) {
            Executor ex;
            const Status st = Executor::create(model(), ex, options(c, configs % 2 ? P : S, threads, s, a));
            if (!hybrid && a != CoreAffinity::Default) { CHECK(st.code == StatusCode::Unsupported); return; }
            CHECK(st.ok() && ex.schedule() == s && ex.affinity() == a);
            if (st.ok()) compare(ref, ex, cases[0]);
            ++configs;
        };
        for (const Schedule s : {Schedule::RoundRobin, Schedule::Dynamic}) for (const u32 t : {3u, 8u}) one(t, s, CoreAffinity::Default);
        for (const CoreAffinity a : {CoreAffinity::Performance, CoreAffinity::Efficiency, CoreAffinity::Mixed}) one(2, Schedule::Contiguous, a);
    }
    std::printf("  %d configurations (round-robin and dynamic schedules, pinned to P, E and mixed cores), seed 0\n", configs);
}

// Threads of this process, not counting those Windows itself runs in it: the loader's and the system thread pool's workers start inside ntdll.dll, and they come
// and go on their own (they end after some 30 idle seconds). std::thread and main() start elsewhere.
static int process_threads() {
    using Query = LONG(NTAPI*)(HANDLE, int, void*, ULONG, ULONG*);
    static const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    static const Query query = reinterpret_cast<Query>(reinterpret_cast<void*>(GetProcAddress(ntdll, "NtQueryInformationThread")));
    const HANDLE h = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    THREADENTRY32 e{};
    e.dwSize = sizeof e;
    int n = 0;
    for (BOOL ok = Thread32First(h, &e); ok; ok = Thread32Next(h, &e)) {
        if (e.th32OwnerProcessID != GetCurrentProcessId()) continue;
        const HANDLE t = OpenThread(THREAD_QUERY_INFORMATION, FALSE, e.th32ThreadID);
        if (t == nullptr) continue;  // it has just ended
        void* start = nullptr;
        HMODULE module = nullptr;
        if (query(t, 9 /* ThreadQuerySetWin32StartAddress */, &start, sizeof start, nullptr) >= 0) {
            GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<LPCWSTR>(start), &module);
        }
        n += module != ntdll;
        CloseHandle(t);
    }
    CloseHandle(h);
    return n;
}

static const Cfg& fast() { return kCfgs[avx2_supported() ? 9 : 3]; }

static void test_steady_state(const std::vector<Case>& cases) {
    for (const Cfg& c : kCfgs) {
        if (!usable(c) || (!kFull && !gemm_needs_avx2(c.gemm))) continue;
        for (const MemoryStrategy m : {S, P})
            for (const Schedule s : {Schedule::Contiguous, Schedule::Dynamic}) {
                Executor ex;
                CHECK(Executor::create(model(), ex, options(c, m, 4, s)).ok());
                const int threads = process_threads();
                const long long before = g_allocations;
                TensorView o;
                bool ok = true;
                for (int i = 0; i < 3; ++i) ok = ok && ex.run(view_of(cases[static_cast<std::size_t>(i)].input), o).ok();  // including the first run
                const long long after = g_allocations;
                const int now = process_threads();
                CHECK(ok);
                CHECK(after == before);
                CHECK(now == threads);
                if (after != before || now != threads) std::printf("    %s: %lld allocations, threads %d -> %d\n", c.name, after - before, threads, now);
            }
    }
}

static void test_lifecycle(const std::vector<Case>& cases) {
    const TensorView in0 = view_of(cases[0].input), in1 = view_of(cases[1].input);
    const int threads = process_threads();
    {
        Executor ref, ex;
        TensorView a, o;
        CHECK(Executor::create(model(), ref, options(fast(), S, 1)).ok() && ref.run(in0, a).ok());
        const Vec good(a.data, a.data + 1000);
        const auto right = [&](Executor& e) { TensorView v; return e.run(in0, v).ok() && std::memcmp(v.data, good.data(), 4000) == 0; };
        CHECK(Executor::create(model(), ex, options(fast(), P, 4)).ok() && process_threads() == threads + 3);
        bool stable = true;
        for (int i = 0; i < 30; ++i) stable = stable && ex.run(in1, o).ok() && right(ex);
        CHECK(stable && process_threads() == threads + 3);

        const ThreadPool* const pool = ex.thread_pool();
        Executor moved = std::move(ex);  // the pool, its threads and their address go along
        CHECK(!ex.valid() && ex.thread_pool() == nullptr && ex.threads() == 1 && !ex.run(in0, o).ok() && moved.thread_pool() == pool && right(moved) && process_threads() == threads + 3);
        Executor target;
        CHECK(Executor::create(model(), target, options(fast(), S, 3)).ok() && right(target) && process_threads() == threads + 5);
        target = std::move(moved);  // joins the two threads of the old pool
        CHECK(target.threads() == 4 && right(target) && process_threads() == threads + 3);
        CHECK(Executor::create(model(), target, options(fast(), S, 1)).ok() && target.thread_pool() == nullptr && right(target) && process_threads() == threads);

        // two executors with a pool each, used from two threads at the same time
        Executor x, y;
        CHECK(Executor::create(model(), x, options(fast(), P, 3)).ok() && Executor::create(model(), y, options(fast(), S, 3, Schedule::Dynamic)).ok());
        bool ry = true, rx = true;
        std::thread t([&] { for (int i = 0; i < 10; ++i) ry = ry && right(y); });
        for (int i = 0; i < 10; ++i) rx = rx && right(x);
        t.join();
        CHECK(rx && ry);

        // profiling: same bits, worker statistics of the last run only
        CHECK(x.enable_profiling(true).ok() && right(x) && right(x));
        const PoolStats& ps = x.thread_pool()->stats();
        CHECK(ps.jobs == 20 && ps.wall_ns > 0 && x.thread_pool()->worker_stats(1).busy_ns > 0 && x.thread_pool()->worker_stats(2).busy_ns > 0);  // one job per convolution
        CHECK(std::all_of(x.node_nanoseconds().begin(), x.node_nanoseconds().end() - 2, [](std::uint64_t v) { return v > 0; }));
        CHECK(x.enable_profiling(false).ok() && !x.thread_pool()->stats_enabled() && right(x));
    }
    CHECK(process_threads() == threads);
    for (int i = 0; i < 20; ++i) {  // construction and destruction without and with a run
        Executor e;
        TensorView o;
        CHECK(Executor::create(model(), e, options(fast(), i % 2 ? P : S, 2 + static_cast<u32>(i) % 7)).ok());
        if (i % 3 == 0) CHECK(e.run(in0, o).ok());
    }
    CHECK(process_threads() == threads);
}

static void test_options(const std::vector<Case>& cases) {
    const TensorView in = view_of(cases[0].input);
    const ExecutorOptions d;
    CHECK(d.threads == 1 && d.affinity.strategy == CoreAffinity::Default && d.schedule == Schedule::Contiguous);
    int accepted = 0;
    for (const ConvBackend conv : {ConvBackend::Direct, I, F})
        for (int g = 0; gemm_is_known(static_cast<GemmBackend>(g)); ++g) {
            ExecutorOptions o;
            o.conv = conv; o.gemm = static_cast<GemmBackend>(g); o.threads = 2;
            Executor e;
            const bool listed = std::any_of(std::begin(kCfgs), std::end(kCfgs), [&](const Cfg& c) { return c.conv == conv && c.gemm == o.gemm; });
            const Status st = Executor::create(model(), e, o);
            accepted += st.ok();
            CHECK(st.ok() ? listed : (!listed || st.code == StatusCode::Unsupported));
        }
    if (avx2_supported()) CHECK(accepted == 13 && std::size(kCfgs) == 13);

    // failures leave the existing executor working and no threads behind
    Executor ex;
    TensorView o;
    CHECK(Executor::create(model(), ex, options(fast(), S, 2)).ok() && ex.run(in, o).ok());
    const float* const out = o.data;
    const Vec good(o.data, o.data + 1000);
    const int threads = process_threads();
    const auto rejected = [&](const ExecutorOptions& bad, StatusCode code) {
        const Status st = Executor::create(model(), ex, bad);
        return st.code == code && ex.threads() == 2 && process_threads() == threads && std::memcmp(out, good.data(), 4000) == 0;
    };
    ExecutorOptions bad = options(fast(), S, 0);
    CHECK(rejected(bad, StatusCode::InvalidParameter));
    bad.threads = kMaxWorkers + 1; CHECK(rejected(bad, StatusCode::InvalidParameter));
    bad = ExecutorOptions{}; bad.threads = 2; CHECK(rejected(bad, StatusCode::InvalidParameter));  // the direct convolution is single-threaded
    bad = options(fast(), S, 2, static_cast<Schedule>(7)); CHECK(rejected(bad, StatusCode::InvalidParameter));
    bad = options(fast(), S, 2, Schedule::Contiguous, static_cast<CoreAffinity>(7)); CHECK(rejected(bad, StatusCode::InvalidParameter));
    bad = options(fast(), S, 2, Schedule::Contiguous, CoreAffinity::Explicit); CHECK(rejected(bad, StatusCode::InvalidParameter));  // empty mask
    bad.affinity.mask = 1; CHECK(rejected(bad, StatusCode::InvalidParameter));                                                     // two threads, one processor
    bad = options(fast(), S, 2); bad.affinity.mask = 3; CHECK(rejected(bad, StatusCode::InvalidParameter));                        // mask without the strategy
    const auto topology = convrt::platform::detect_cpu_topology();
    if (topology.hybrid()) {
        bad = options(fast(), S, static_cast<u32>(topology.processors.size()), Schedule::Contiguous, CoreAffinity::Performance);
        CHECK(rejected(bad, StatusCode::InvalidParameter));  // more threads than performance cores
    }
    {
        detail::ScopedThreadStartFailure fail(2);
        CHECK(rejected(options(fast(), P, 4), StatusCode::Unsupported));
    }
    CHECK(ex.run(in, o).ok() && std::memcmp(o.data, good.data(), 4000) == 0);

    // affinity: the calling thread is pinned during run() only, also when the run fails, and one pinned thread needs no worker threads
    unsigned number = topology.processors.back().id.number;
    if (topology.processors.back().allowed && topology.processors.back().id.group == 0) {
        ExecutorOptions pin = options(fast(), S, 1, Schedule::Contiguous, CoreAffinity::Explicit);
        pin.affinity.mask = 1ull << number;
        GROUP_AFFINITY before{}, after{};
        GetThreadGroupAffinity(GetCurrentThread(), &before);
        Executor one;
        CHECK(Executor::create(model(), one, pin).ok() && one.threads() == 1 && process_threads() == threads && one.run(in, o).ok() && std::memcmp(o.data, good.data(), 4000) == 0);
        GetThreadGroupAffinity(GetCurrentThread(), &after);
        CHECK(after.Mask == before.Mask && after.Group == before.Group);
        TensorView wrong = in;
        wrong.data = nullptr;
        CHECK(!one.run(wrong, o).ok() && o.data == nullptr);
        GetThreadGroupAffinity(GetCurrentThread(), &after);
        CHECK(after.Mask == before.Mask && after.Group == before.Group);
        ExecutorOptions direct;  // pinning is independent of the convolution
        direct.affinity = pin.affinity;
        CHECK(Executor::create(model(), one, direct).ok() && one.affinity() == CoreAffinity::Explicit);
    }
}

int main(int argc, char** argv) {
    CHECK(process_threads() == 1);
    const std::string part = argc > 4 ? argv[4] : "";
    if (part != "scalar" && part != "im2col" && part != "fused" && part != "schedules" && part != "lifecycle") {
        std::printf("usage: test_executor_threads <resnet18.cvrt> <reference-dir> <real-images-dir> scalar|im2col|fused|schedules|lifecycle\n");
        return 2;
    }
    g_load = cm::load_model(argv[1]);
    if (!g_load.ok()) { std::printf("cannot load the model\n"); return 2; }
    std::vector<Case> cases;
    auto load = [&](const std::string& in, const std::string& lg) {
        Npy a, b;
        const bool ok = read_npy(in, a) && read_npy(lg, b) && a.data.size() == 150528 && b.data.size() == 1000;
        CHECK(ok);
        if (ok) cases.push_back({a.data, b.data});
    };
    const std::string ref = argv[2], img = argv[3];
    for (int s = 0; s < 3; ++s) load(ref + "/input_" + std::to_string(s) + ".npy", ref + "/ref_" + std::to_string(s) + "/logits.npy");
    for (int i = 0; i < 10; ++i) load(img + "/input_0" + std::to_string(i) + ".npy", img + "/logits_0" + std::to_string(i) + ".npy");
    if (cases.size() == 13) {
        if (part == "schedules") {
            test_schedules(cases);
        } else if (part == "lifecycle") {
            test_options(cases);
            test_lifecycle(cases);
            test_steady_state(cases);
        } else {
            test_equivalence(cases, part);
        }
    }
    std::printf("%d checks, %d failures (AVX2 %s, FMA %s)\n", g_checks, g_failures, avx2_supported() ? "tested" : "NOT TESTED", fma_supported() ? "tested" : "NOT TESTED");
    return g_failures == 0 ? 0 : 1;
}
