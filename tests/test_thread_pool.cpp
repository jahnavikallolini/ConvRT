// Phase 14: CPU topology and affinity selection, the thread pool, and the work partitioning. No model needed.
#include <windows.h>
#include <tlhelp32.h>
#include <xmmintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "platform/cpu_topology.h"
#include "runtime/operators/conv_fused.h"
#include "runtime/operators/parallel.h"
#include "runtime/thread_pool.h"

using namespace convrt::runtime;
using namespace convrt::platform;
using PoolPtr = std::unique_ptr<ThreadPool>;

static std::atomic<int> g_checks{0}, g_failures{0};
#define CHECK(cond)                                               \
    do {                                                          \
        ++g_checks;                                               \
        if (!(cond)) {                                            \
            ++g_failures;                                         \
            std::printf("  FAIL line %d: %s\n", __LINE__, #cond); \
        }                                                         \
    } while (0)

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
static PoolPtr make(u32 workers, u32 spin = kDefaultSpinMicroseconds, std::vector<ProcessorId> pins = {}) {
    ThreadPoolOptions o;
    o.workers = workers;
    o.spin_us = spin;
    o.pins = std::move(pins);
    PoolPtr p;
    const Status st = ThreadPool::create(o, p);
    CHECK(st.ok() && p && p->workers() == workers);
    if (!st.ok()) std::printf("  %s\n", st.what());
    return p;
}

// ------------------------------------------------------------------ topology
// p cores with `smt` threads each in class 1 (or only one class if e == 0), e single-threaded cores in class 0
static CpuTopology synthetic(int p, int smt, int e, int group_size = 64) {
    CpuTopology t;
    t.available = true;
    int n = 0;
    const auto add = [&](int cls, int k) {
        LogicalProcessor l;
        l.id = ProcessorId{static_cast<std::uint16_t>(n / group_size), static_cast<std::uint8_t>(n % group_size)};
        l.core = t.physical_cores;
        l.smt_index = k;
        l.efficiency_class = cls;
        t.processors.push_back(l);
        ++n;
    };
    for (int i = 0; i < p; ++i, ++t.physical_cores) for (int k = 0; k < smt; ++k) add(e ? 1 : 0, k);
    for (int i = 0; i < e; ++i, ++t.physical_cores) add(0, 0);
    t.efficiency_classes = e ? std::vector<int>{0, 1} : std::vector<int>{0};
    t.groups = (n + group_size - 1) / group_size;
    return t;
}
static std::string pick(const CpuTopology& t, CoreAffinity s, unsigned workers, std::uint64_t mask = 0, std::uint16_t group = 0) {
    std::vector<ProcessorId> out{{9, 9}};
    std::string why;
    AffinityRequest r;
    r.strategy = s; r.mask = mask; r.group = group;
    const AffinityError e = select_processors(t, r, workers, out, why);
    if (e != AffinityError::None) {
        CHECK(out.empty() && !why.empty());
        return e == AffinityError::InvalidRequest ? "invalid" : "unsupported";
    }
    std::string text;
    for (const ProcessorId& p : out) text += (text.empty() ? "" : " ") + (p.group ? std::to_string(p.group) + ":" : std::string()) + std::to_string(p.number);
    return text;
}

static void test_selection() {
    constexpr CoreAffinity D = CoreAffinity::Default, P = CoreAffinity::Performance, E = CoreAffinity::Efficiency, M = CoreAffinity::Mixed, X = CoreAffinity::Explicit;
    const CpuTopology h = synthetic(2, 2, 4);  // P: 0 1 | 2 3, E: 4 5 6 7
    CHECK(pick(h, D, 1).empty() && pick(h, D, 64).empty() && pick(h, D, 0) == "invalid");
    CHECK(pick(h, P, 1) == "0" && pick(h, P, 2) == "0 2" && pick(h, P, 4) == "0 2 1 3" && pick(h, P, 5) == "invalid");  // whole cores before SMT siblings
    CHECK(pick(h, E, 4) == "4 5 6 7" && pick(h, E, 5) == "invalid");
    CHECK(pick(h, M, 3) == "0 2 4" && pick(h, M, 8) == "0 2 4 5 6 7 1 3" && pick(h, M, 9) == "invalid");
    CHECK(pick(h, X, 3, 0x1C) == "2 4 3" || pick(h, X, 3, 0x1C) == "2 4 3");
    CHECK(pick(h, X, 1, 0x02) == "1" && pick(h, X, 2, 0x02) == "invalid" && pick(h, X, 1, 0) == "invalid" && pick(h, X, 1, 0x100) == "invalid" && pick(h, X, 1, 1, 1) == "invalid");
    CHECK(pick(h, P, 1, 0x1) == "invalid");  // a mask without the explicit strategy
    CHECK(pick(h, static_cast<CoreAffinity>(9), 1) == "invalid");
    const CpuTopology flat = synthetic(4, 2, 0);  // one class: nothing may be guessed
    CHECK(pick(flat, P, 1) == "unsupported" && pick(flat, E, 1) == "unsupported" && pick(flat, M, 1) == "unsupported" && pick(flat, D, 4).empty() && pick(flat, X, 2, 0x5) == "0 2");
    CHECK(pick(CpuTopology{}, P, 1) == "unsupported" && pick(CpuTopology{}, X, 1, 1) == "unsupported" && pick(CpuTopology{}, D, 2).empty());
    CpuTopology limited = h;  // the process may only use processors 1, 2 and 5
    for (LogicalProcessor& l : limited.processors) l.allowed = l.id.number == 1 || l.id.number == 2 || l.id.number == 5;
    CHECK(pick(limited, P, 2) == "1 2" && pick(limited, P, 3) == "invalid" && pick(limited, M, 3) == "1 2 5" && pick(limited, X, 1, 0x1) == "unsupported" && pick(limited, X, 1, 0x20) == "5");
    for (LogicalProcessor& l : limited.processors) l.allowed = l.id.number == 5;
    CHECK(pick(limited, P, 1) == "unsupported");  // no performance core left
    const CpuTopology groups = synthetic(4, 1, 4, 4);  // two processor groups of four
    CHECK(pick(groups, E, 2) == "1:0 1:1" && pick(groups, M, 5) == "0 1 2 3 1:0" && pick(groups, X, 1, 0x4, 1) == "1:2" && pick(groups, X, 1, 0x10, 1) == "invalid");
    CpuTopology three = synthetic(1, 1, 2);  // three classes: "ecores" is everything below the top class, faster classes first
    three.processors[2].efficiency_class = -1;
    three.efficiency_classes = {-1, 0, 1};
    CHECK(pick(three, P, 1) == "0" && pick(three, E, 2) == "1 2" && pick(three, M, 3) == "0 1 2");
}

static void test_detection(const CpuTopology& t) {
    std::printf("%s", format_cpu_topology(t).c_str());
    CHECK(t.available && !t.processors.empty() && t.physical_cores > 0 && t.physical_cores <= static_cast<int>(t.processors.size()));
    CHECK(t.processors.size() == GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) && t.groups == GetActiveProcessorGroupCount());
    for (std::size_t i = 0; i < t.processors.size(); ++i)
        for (std::size_t j = 0; j < i; ++j) CHECK(!(t.processors[i].id == t.processors[j].id));
    CHECK(!format_cpu_topology(CpuTopology{}).size());
    unsigned long error = 0;
    GROUP_AFFINITY before{}, now{};
    GetThreadGroupAffinity(GetCurrentThread(), &before);
    for (const LogicalProcessor& p : t.processors) {
        if (!p.allowed) continue;
        ScopedThreadAffinity a;
        CHECK(a.pin(p.id, error));
        PROCESSOR_NUMBER n{};
        GetCurrentProcessorNumberEx(&n);
        CHECK(n.Group == p.id.group && n.Number == p.id.number);
    }
    ScopedThreadAffinity bad;
    CHECK(!bad.pin(ProcessorId{0, 64}, error) && error != 0 && !bad.pin(ProcessorId{77, 0}, error) && error != 0);
    GetThreadGroupAffinity(GetCurrentThread(), &now);
    CHECK(now.Mask == before.Mask && now.Group == before.Group);
}

// ------------------------------------------------------------------ pool
struct Hits {
    std::atomic<int> count[kMaxWorkers] = {};
    static void job(void* c, u32 w) noexcept { static_cast<Hits*>(c)->count[w].fetch_add(1); }
};
static bool each_ran(Hits& h, u32 workers, int times) {
    for (u32 w = 0; w < kMaxWorkers; ++w) if (h.count[w].load() != (w < workers ? times : 0)) return false;
    return true;
}

static void test_dispatch(u32 logical) {
    for (const u32 workers : {1u, 2u, 4u, 8u, 12u, logical, logical + 3}) {
        if (workers > kMaxWorkers) continue;
        for (const u32 spin : {0u, 100u}) {
            const int threads = process_threads();
            PoolPtr p = make(workers, spin);
            if (!p) return;
            CHECK(process_threads() == threads + static_cast<int>(workers) - 1);
            Hits h;
            const int n = 2000;
            for (int i = 0; i < n; ++i) if (!p->run(&Hits::job, &h).ok()) { CHECK(!"run failed"); break; }
            CHECK(each_ran(h, workers, n));  // every worker exactly once per job, all finished when run() returned
            for (int i = 0; i < 20; ++i) {   // jobs that arrive after the workers have gone to sleep
                std::this_thread::sleep_for(std::chrono::microseconds(i % 2 ? 300 : 90));
                p->run(&Hits::job, &h);
            }
            CHECK(each_ran(h, workers, n + 20) && process_threads() == threads + static_cast<int>(workers) - 1);  // run() creates no threads
            p.reset();
            CHECK(process_threads() == threads);
        }
    }
}

static void test_lifecycle() {
    const int threads = process_threads();
    for (int i = 0; i < 200; ++i) {  // destruction while spinning, right after a job, and (last 20) while asleep
        PoolPtr p = make(1 + static_cast<u32>(i) % 6, i % 3 == 0 ? 0u : 50u);
        Hits h;
        if (i % 2) CHECK(p->run(&Hits::job, &h).ok() && each_ran(h, p->workers(), 1));
        if (i >= 180) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(process_threads() == threads);

    PoolPtr p = make(4);  // a sleeping pool uses no CPU
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const auto cpu = [] { FILETIME a, b, k, u; GetProcessTimes(GetCurrentProcess(), &a, &b, &k, &u); return (k.dwLowDateTime + u.dwLowDateTime) / 10000ull + ((static_cast<unsigned long long>(k.dwHighDateTime) + u.dwHighDateTime) << 32) / 10000ull; };
    const auto c0 = cpu();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    CHECK(cpu() - c0 < 100);  // ms; three spinning workers would use 900

    PoolPtr old = std::move(p);  // the owner moves, the pool does not
    Hits h;
    CHECK(old->run(&Hits::job, &h).ok() && each_ran(h, 4, 1));
    CHECK(ThreadPool::create(ThreadPoolOptions{}, old).ok() && old->workers() == 1);  // replacing joins the old threads
    CHECK(process_threads() == threads);
}

static void test_errors() {
    PoolPtr p = make(3);
    ThreadPool* const address = p.get();
    ThreadPoolOptions o;
    const int threads = process_threads();
    const auto rejects = [&](StatusCode code) { const Status st = ThreadPool::create(o, p); return st.code == code && p.get() == address && process_threads() == threads; };
    o.workers = 0; CHECK(rejects(StatusCode::InvalidParameter));
    o.workers = kMaxWorkers + 1; CHECK(rejects(StatusCode::InvalidParameter));
    o.workers = 3; o.pins = {{0, 0}}; CHECK(rejects(StatusCode::InvalidParameter));
    o.pins = {{0, 0}, {0, 0}, {200, 0}}; CHECK(rejects(StatusCode::Unsupported));  // worker 2 cannot be pinned: worker 1 is joined, the old pool is kept
    o.pins.clear();
    o.workers = 6;
    for (const u32 nth : {1u, 3u, 5u}) {
        detail::ScopedThreadStartFailure fail(nth);
        CHECK(rejects(StatusCode::Unsupported));
    }
    CHECK(p->run(nullptr, nullptr).code == StatusCode::NullPointer);
    // nested and concurrent use is refused, and the pool still works
    struct Nested { ThreadPool* pool; Hits inner; std::atomic<int> refused{0}; } n{p.get(), {}, {}};
    CHECK(p->run([](void* c, u32 w) noexcept {
                     Nested& x = *static_cast<Nested*>(c);
                     if (!x.pool->run(&Hits::job, &x.inner).ok()) ++x.refused;
                     if (w == 1) std::thread([&x] { if (!x.pool->run(&Hits::job, &x.inner).ok()) ++x.refused; }).join();
                 }, &n).ok());
    CHECK(n.refused == 4 && each_ran(n.inner, 0, 0));
    Hits h;
    CHECK(p->run(&Hits::job, &h).ok() && each_ran(h, 3, 1));
}

static void test_pinning(const CpuTopology& t) {
    std::vector<ProcessorId> pins;
    for (const LogicalProcessor& l : t.processors) if (l.allowed && pins.size() < 8) pins.push_back(l.id);
    PoolPtr p = make(static_cast<u32>(pins.size()), 100, pins);
    if (!p) return;
    CHECK(p->caller_pin() && *p->caller_pin() == pins[0] && make(2)->caller_pin() == nullptr);
    struct Where { PROCESSOR_NUMBER at[kMaxWorkers]; } where{};
    for (int i = 0; i < 50; ++i) {
        CHECK(p->run([](void* c, u32 w) noexcept { GetCurrentProcessorNumberEx(&static_cast<Where*>(c)->at[w]); }, &where).ok());
        for (std::size_t w = 1; w < pins.size(); ++w) CHECK(where.at[w].Group == pins[w].group && where.at[w].Number == pins[w].number);
    }
}

static void test_fp_mode_and_stats() {
    PoolPtr p = make(4);
    struct Csr { unsigned v[4]; } c{};
    const auto read = [](void* x, u32 w) noexcept { static_cast<Csr*>(x)->v[w] = _mm_getcsr(); };
    const unsigned saved = _mm_getcsr();
    for (const unsigned mode : {0x1F80u | 0x8000u | 0x2000u, 0x1F80u}) {  // flush-to-zero and round-down, then the default
        _mm_setcsr(mode);
        CHECK(p->run(read, &c).ok());
        for (const unsigned v : c.v) CHECK((v & 0xFFC0u) == mode);
    }
    _mm_setcsr(saved);
    Hits h;
    CHECK(p->stats().jobs == 0);  // off by default
    p->enable_stats(true);
    for (int i = 0; i < 10; ++i) p->run([](void*, u32 w) noexcept { if (w == 2) std::this_thread::sleep_for(std::chrono::milliseconds(2)); }, &h);
    CHECK(p->stats().jobs == 10 && p->stats().wall_ns >= 20000000 && p->worker_stats(2).busy_ns >= 20000000 && p->worker_stats(1).busy_ns < 5000000 && p->worker_stats(3).wake_ns > 0);
    p->reset_stats();
    CHECK(p->stats().jobs == 0 && p->worker_stats(2).busy_ns == 0);
}

static void test_barrier(u32 logical) {
    for (const u32 workers : {1u, 2u, 5u, logical, logical + 4}) {
        PoolPtr p = make(std::min(workers, kMaxWorkers));
        if (!p) return;
        struct B { PhaseBarrier barrier; u32 workers; std::atomic<int> in_phase{0}; int completions = 0; std::atomic<int> wrong{0}; explicit B(u32 n) : barrier(n), workers(n) {} } b(p->workers());
        CHECK(p->run([](void* c, u32) noexcept {
                         B& x = *static_cast<B*>(c);
                         for (int i = 0; i < 500; ++i) {
                             x.in_phase.fetch_add(1);
                             x.barrier.arrive([&]() noexcept { if (x.in_phase.load() != static_cast<int>(x.workers)) ++x.wrong; x.in_phase = 0; ++x.completions; });
                             if (x.completions != i + 1) ++x.wrong;  // written by the last arrival, visible to everyone behind the barrier
                             x.barrier.arrive([]() noexcept {});
                         }
                     }, &b).ok());
        CHECK(b.completions == 500 && b.wrong == 0);
    }
}

// ------------------------------------------------------------------ partitioning
static void test_partition() {
    for (const Schedule s : {Schedule::Contiguous, Schedule::RoundRobin, Schedule::Dynamic})
        for (const u32 workers : {1u, 2u, 3u, 4u, 8u, 12u, 64u})
            for (const u64 count : {0ull, 1ull, 2ull, 7ull, 11ull, 12ull, 13ull, 86ull, 784ull})
                for (const u64 chunk : {u64{1}, u64{3}, chunk_length(count, workers, 4)}) {
                    std::vector<int> seen(count, 0);
                    std::vector<u64> load(workers, 0);
                    std::atomic<u64> next{0};
                    bool ranges_ok = true;
                    for (u32 w = 0; w < workers; ++w)
                        for_each_part(s, w, workers, count, chunk, next, [&](u64 a, u64 b) {
                            ranges_ok = ranges_ok && a < b && b <= count;
                            for (u64 i = a; i < b && i < count; ++i) ++seen[i];
                            load[w] += b - a;
                        });
                    CHECK(ranges_ok && std::all_of(seen.begin(), seen.end(), [](int v) { return v == 1; }));  // complete and disjoint
                    const auto mm = std::minmax_element(load.begin(), load.end());
                    if (s == Schedule::Contiguous) CHECK(*mm.second - *mm.first <= 1);
                    if (s == Schedule::RoundRobin) CHECK(*mm.second - *mm.first <= chunk);
                }
    CHECK(schedule_is_known(Schedule::Dynamic) && !schedule_is_known(static_cast<Schedule>(3)) && std::strcmp(to_string(Schedule::RoundRobin), "roundrobin") == 0);
    // the four output sizes of ResNet-18's convolutions
    CHECK(fused_uses_spatial_partition(12544, 12) && fused_uses_spatial_partition(3136, 12) && fused_uses_spatial_partition(784, 8));
    CHECK(!fused_uses_spatial_partition(49, 4) && !fused_uses_spatial_partition(196, 4) && !fused_uses_spatial_partition(1, 2) && fused_uses_spatial_partition(196, 2) && fused_uses_spatial_partition(1600, 1));
}

int main() {
    CHECK(process_threads() == 1);
    const CpuTopology t = detect_cpu_topology();
    const u32 logical = std::min<u32>(static_cast<u32>(t.processors.size()), kMaxWorkers - 4);
    const std::pair<const char*, void (*)(const CpuTopology&, u32)> tests[] = {
        {"affinity selection on synthetic topologies", [](const CpuTopology&, u32) { test_selection(); }},
        {"detected topology", [](const CpuTopology& x, u32) { test_detection(x); }},
        {"dispatch", [](const CpuTopology&, u32 n) { test_dispatch(n); }},
        {"lifecycle", [](const CpuTopology&, u32) { test_lifecycle(); }},
        {"errors", [](const CpuTopology&, u32) { test_errors(); }},
        {"pinning", [](const CpuTopology& x, u32) { test_pinning(x); }},
        {"floating-point mode and statistics", [](const CpuTopology&, u32) { test_fp_mode_and_stats(); }},
        {"barrier", [](const CpuTopology&, u32 n) { test_barrier(n); }},
        {"partitioning", [](const CpuTopology&, u32) { test_partition(); }},
    };
    for (const auto& x : tests) {
        const int before = g_failures;
        x.second(t, logical);
        std::printf("%-44s %s\n", x.first, g_failures == before ? "ok" : "FAILED");
        std::fflush(stdout);
    }
    std::printf("%d checks, %d failures\n", g_checks.load(), g_failures.load());
    return g_failures == 0 ? 0 : 1;
}
