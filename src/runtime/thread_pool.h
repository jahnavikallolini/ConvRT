#pragma once
// Persistent worker pool (Phase 14). Design and rationale: docs/PHASE14.md.
//
//   * A pool of N workers is the CALLING thread (worker 0) plus N-1 threads created once in create() and joined in the destructor. run() creates no thread
//     and allocates nothing.
//   * run(fn, ctx) calls fn(ctx, w) exactly once for every w in [0, N), in parallel, and returns when all calls have returned. Which part of a job a worker
//     does is decided by the job from (w, N), so partitioning is a pure function of the configuration.
//   * One job at a time, one parallel layer: run() from inside a job, or from a second thread while a job is active, is refused with an error and runs nothing.
//   * Idle workers spin for a short time (spin_us), then sleep on a condition variable; a sleeping pool uses no CPU.
//   * Workers adopt the caller's SSE control word (rounding mode, FTZ, DAZ) for each job, so a job computes the same bits on every worker.
//   * Not copyable or movable: threads hold its address. Owners keep it behind a unique_ptr. Destroy it only while no job runs.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "platform/cpu_topology.h"
#include "runtime/tensor.h"

namespace convrt::runtime {

#pragma warning(push)
#pragma warning(disable : 4324)  // padding from alignas(64): intended, it keeps data written by different threads on different cache lines

inline constexpr u32 kMaxWorkers = 64;
inline constexpr u32 kDefaultSpinMicroseconds = 100;

struct ThreadPoolOptions {
    u32 workers = 1;                             // 1..kMaxWorkers, the calling thread included
    std::vector<platform::ProcessorId> pins;     // empty: not pinned; otherwise one processor per worker. pins[0] is the caller's: the pool never pins the
                                                 // caller itself (see caller_pin()), it only pins its own threads
    u32 spin_us = kDefaultSpinMicroseconds;      // how long an idle worker, and a caller waiting for the workers, spins before it sleeps
};

// Measured only while enable_stats(true); all times are sums since reset_stats().
struct alignas(64) WorkerStats {
    std::uint64_t busy_ns = 0;     // inside jobs, minus barrier_ns
    std::uint64_t barrier_ns = 0;  // waiting for other workers inside a job (reported by the job)
    std::uint64_t wake_ns = 0;     // from the start of run() to the worker's first instruction of the job
};
struct PoolStats {
    std::uint64_t jobs = 0;
    std::uint64_t wall_ns = 0;     // inside run()
};

class ThreadPool {
public:
    using Job = void (*)(void* ctx, u32 worker) noexcept;

    // Returns once every thread is running and, if requested, pinned (the affinity is read back). On failure every thread already started is joined and
    // `out` is unchanged.
    static Status create(const ThreadPoolOptions& options, std::unique_ptr<ThreadPool>& out) noexcept;
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    u32 workers() const noexcept { return workers_; }
    // The processor worker 0 should run on, or null when the pool is not pinned. Pinning the calling thread is left to the owner because it changes a thread
    // the pool does not own (Executor::run() pins it for the duration of the run and restores it).
    const platform::ProcessorId* caller_pin() const noexcept { return pins_.empty() ? nullptr : pins_.data(); }
    Status run(Job job, void* ctx) noexcept;

    void enable_stats(bool on) noexcept { stats_on_ = on; }  // only between jobs
    bool stats_enabled() const noexcept { return stats_on_; }
    void reset_stats() noexcept;
    const PoolStats& stats() const noexcept { return stats_; }
    const WorkerStats& worker_stats(u32 w) const noexcept { return worker_stats_[w]; }
    void add_barrier_ns(u32 w, std::uint64_t ns) noexcept { worker_stats_[w].barrier_ns += ns; }  // called by worker w inside a job

private:
    ThreadPool() = default;
    void worker_main(u32 w) noexcept;
    void execute(u32 w) noexcept;

    u32 workers_ = 1;
    u32 spin_us_ = 0;
    std::vector<platform::ProcessorId> pins_;
    std::vector<std::thread> threads_;
    std::vector<WorkerStats> worker_stats_;
    PoolStats stats_;
    bool stats_on_ = false;

    // The current job: written by run() before generation_ is advanced, read by the workers after they see the new generation.
    Job job_ = nullptr;
    void* ctx_ = nullptr;
    unsigned csr_ = 0;
    std::uint64_t start_ns_ = 0;

    alignas(64) std::atomic<std::uint64_t> generation_{0};
    std::atomic<bool> stop_{false};
    alignas(64) std::atomic<u32> pending_{0};  // workers that have not finished the current job (at start-up: that have not reported in)
    alignas(64) std::atomic<u32> sleepers_{0};
    std::atomic<bool> caller_sleeps_{false};
    std::atomic<bool> busy_{false};
    std::atomic<unsigned long> pin_error_{0};
    std::atomic<bool> pin_failed_{false};
    std::mutex mutex_;
    std::condition_variable work_cv_, done_cv_;
};

// Barrier for the phases inside one job: every worker of the job must arrive the same number of times. The last one to arrive runs `last` (e.g. resets a
// work counter) before the others continue. Waits by spinning, then by yielding its time slice, so it also makes progress with more workers than processors.
class PhaseBarrier {
public:
    explicit PhaseBarrier(u32 workers) noexcept : workers_(workers) {}
    template <class F>
    void arrive(F&& last) noexcept {
        const u32 phase = phase_.load(std::memory_order_relaxed);
        if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == workers_) {
            last();
            arrived_.store(0, std::memory_order_relaxed);
            phase_.store(phase + 1, std::memory_order_release);
            return;
        }
        wait(phase);
    }

private:
    void wait(u32 phase) noexcept;
    u32 workers_;
    alignas(64) std::atomic<u32> arrived_{0};
    alignas(64) std::atomic<u32> phase_{0};
};

#pragma warning(pop)

namespace detail {
// Test hook: while an instance exists, create() behaves as if the operating system refused to start thread number `nth` (1 = the first one).
class ScopedThreadStartFailure {
public:
    explicit ScopedThreadStartFailure(u32 nth) noexcept;
    ~ScopedThreadStartFailure();
    ScopedThreadStartFailure(const ScopedThreadStartFailure&) = delete;
    ScopedThreadStartFailure& operator=(const ScopedThreadStartFailure&) = delete;
};
}  // namespace detail

}  // namespace convrt::runtime
