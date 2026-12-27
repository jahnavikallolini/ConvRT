#include "runtime/thread_pool.h"

#include <xmmintrin.h>  // _mm_pause, _mm_getcsr: SSE, part of the x64 baseline

#include <algorithm>
#include <chrono>
#include <new>
#include <system_error>

namespace convrt::runtime {

namespace {
constexpr const char* kOp = "ThreadPool";
using Clock = std::chrono::steady_clock;

std::uint64_t now_ns() noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}

// Spins until ready() or until spin_us have passed; returns ready().
template <class F>
bool spin_until(u32 spin_us, F&& ready) noexcept {
    if (ready()) return true;
    if (spin_us == 0) return false;
    const Clock::time_point end = Clock::now() + std::chrono::microseconds(spin_us);
    do {
        for (int i = 0; i < 32; ++i) {
            _mm_pause();
            if (ready()) return true;
        }
    } while (Clock::now() < end);
    return false;
}

u32 g_fail_thread = 0;  // detail::ScopedThreadStartFailure
}  // namespace

detail::ScopedThreadStartFailure::ScopedThreadStartFailure(u32 nth) noexcept { g_fail_thread = nth; }
detail::ScopedThreadStartFailure::~ScopedThreadStartFailure() { g_fail_thread = 0; }

void PhaseBarrier::wait(u32 phase) noexcept {
    for (int i = 0; i < 4096; ++i) {
        if (phase_.load(std::memory_order_acquire) != phase) return;
        _mm_pause();
    }
    while (phase_.load(std::memory_order_acquire) == phase) std::this_thread::yield();
}

Status ThreadPool::create(const ThreadPoolOptions& o, std::unique_ptr<ThreadPool>& out) noexcept {
    if (o.workers < 1 || o.workers > kMaxWorkers) return make_error(StatusCode::InvalidParameter, kOp, "%u workers requested, the pool supports 1 to %u", o.workers, kMaxWorkers);
    if (!o.pins.empty() && o.pins.size() != o.workers) {
        return make_error(StatusCode::InvalidParameter, kOp, "%zu processors given for %u workers", o.pins.size(), o.workers);
    }
    try {
        std::unique_ptr<ThreadPool> p(new ThreadPool);  // from here on the destructor joins whatever has been started
        p->workers_ = o.workers;
        p->pins_ = o.pins;
        p->spin_us_ = o.spin_us;
        p->worker_stats_.resize(o.workers);
        p->threads_.reserve(o.workers - 1);
        p->pending_.store(o.workers - 1, std::memory_order_relaxed);
        for (u32 w = 1; w < o.workers; ++w) {
            if (g_fail_thread == w) throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
            p->threads_.emplace_back(&ThreadPool::worker_main, p.get(), w);
        }
        {
            std::unique_lock<std::mutex> lock(p->mutex_);
            p->done_cv_.wait(lock, [&] { return p->pending_.load(std::memory_order_acquire) == 0; });
        }
        if (p->pin_failed_.load(std::memory_order_acquire)) {
            return make_error(StatusCode::Unsupported, kOp, "a worker thread could not be pinned to its processor (Windows error %lu)", p->pin_error_.load());
        }
        out = std::move(p);
        return {};
    } catch (const std::bad_alloc&) {
        return make_error(StatusCode::OutOfMemory, kOp, "out of memory while creating the pool");
    } catch (const std::system_error& e) {
        return make_error(StatusCode::Unsupported, kOp, "the operating system refused to start a worker thread (error %d)", e.code().value());
    } catch (...) {
        return make_error(StatusCode::Unsupported, kOp, "unexpected failure while creating the pool");
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_.store(true, std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_seq_cst);  // ends the spinning, too
    }
    work_cv_.notify_all();
    for (std::thread& t : threads_) t.join();
}

void ThreadPool::reset_stats() noexcept {
    stats_ = PoolStats{};
    std::fill(worker_stats_.begin(), worker_stats_.end(), WorkerStats{});
}

void ThreadPool::execute(u32 w) noexcept {
    if (!stats_on_) {
        job_(ctx_, w);
        return;
    }
    WorkerStats& s = worker_stats_[w];
    const std::uint64_t t0 = now_ns(), barrier0 = s.barrier_ns;
    job_(ctx_, w);
    s.wake_ns += t0 - start_ns_;
    s.busy_ns += now_ns() - t0 - (s.barrier_ns - barrier0);
}

// Sleeping without lost wake-ups. The worker registers in sleepers_ and then looks at generation_; run() advances generation_ and then looks at sleepers_.
// Both pairs are seq_cst, so at least one side sees the other: either the worker finds the new job, or run() takes the mutex and notifies. The caller's own
// sleep (caller_sleeps_ against pending_) is the same construction.
void ThreadPool::worker_main(u32 w) noexcept {
    if (!pins_.empty()) {
        unsigned long error = 0;
        if (!platform::pin_current_thread(pins_[w], error)) {
            pin_error_.store(error);
            pin_failed_.store(true, std::memory_order_release);
        }
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        pending_.fetch_sub(1, std::memory_order_acq_rel);
    }
    done_cv_.notify_one();

    std::uint64_t seen = 0;
    for (;;) {
        const auto ready = [&]() noexcept { return generation_.load(std::memory_order_seq_cst) != seen; };
        if (!spin_until(spin_us_, ready)) {
            std::unique_lock<std::mutex> lock(mutex_);
            sleepers_.fetch_add(1, std::memory_order_seq_cst);
            work_cv_.wait(lock, ready);
            sleepers_.fetch_sub(1, std::memory_order_relaxed);
        }
        if (stop_.load(std::memory_order_relaxed)) return;
        ++seen;  // run() waits for every worker, so a worker can never be more than one job behind
        if (_mm_getcsr() != csr_) _mm_setcsr(csr_);
        execute(w);
        if (pending_.fetch_sub(1, std::memory_order_seq_cst) == 1 && caller_sleeps_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lock(mutex_);
            done_cv_.notify_one();
        }
    }
}

Status ThreadPool::run(Job job, void* ctx) noexcept {
    if (job == nullptr) return make_error(StatusCode::NullPointer, kOp, "null job");
    if (busy_.exchange(true, std::memory_order_acquire)) return make_error(StatusCode::InvalidParameter, kOp, "the pool is already running a job (nested or concurrent use)");
    job_ = job;
    ctx_ = ctx;
    csr_ = _mm_getcsr();
    if (stats_on_) start_ns_ = now_ns();
    if (workers_ > 1) {
        pending_.store(workers_ - 1, std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) != 0) {
            { std::lock_guard<std::mutex> lock(mutex_); }  // a worker that has registered but not yet slept holds the mutex: wait until it sleeps
            work_cv_.notify_all();
        }
    }
    execute(0);
    if (workers_ > 1) {
        const auto done = [&]() noexcept { return pending_.load(std::memory_order_seq_cst) == 0; };
        if (!spin_until(spin_us_, done)) {
            std::unique_lock<std::mutex> lock(mutex_);
            caller_sleeps_.store(true, std::memory_order_seq_cst);
            done_cv_.wait(lock, done);
            caller_sleeps_.store(false, std::memory_order_relaxed);
        }
    }
    if (stats_on_) {
        ++stats_.jobs;
        stats_.wall_ns += now_ns() - start_ns_;
    }
    busy_.store(false, std::memory_order_release);
    return {};
}

}  // namespace convrt::runtime
