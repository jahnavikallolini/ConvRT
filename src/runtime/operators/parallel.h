#pragma once
// Work partitioning for the multithreaded GEMM (Phase 14). Depends on the pool's interface only; the partitioning functions are pure.
#include <algorithm>
#include <atomic>

#include "runtime/thread_pool.h"

namespace convrt::runtime {

// How the tiles of one GEMM are distributed over the workers. The results do not depend on it: every tile is computed by exactly one worker, with the same
// operations in the same order as in the single-threaded code.
enum class Schedule {
    Contiguous,  // static: worker w gets one contiguous range, all ranges equal up to one tile (default)
    RoundRobin,  // static: small chunks dealt out in turn
    Dynamic,     // experiment: small chunks claimed from an atomic counter; which worker computes a chunk varies from run to run, the result does not
};
constexpr bool schedule_is_known(Schedule s) noexcept { return s >= Schedule::Contiguous && s <= Schedule::Dynamic; }
const char* to_string(Schedule s) noexcept;  // static, roundrobin, dynamic

// Convolutions with fewer multiply-adds than this run on the calling thread alone (docs/PHASE14.md: a job costs a few microseconds to start and finish).
inline constexpr u64 kDefaultMinParallelMacs = u64{1} << 20;

struct ParallelContext {
    ThreadPool* pool = nullptr;  // null: single-threaded
    Schedule schedule = Schedule::Contiguous;
    u64 min_macs = kDefaultMinParallelMacs;
    u32 workers() const noexcept { return pool != nullptr ? pool->workers() : 1; }
    bool use_for(u64 m, u64 k, u64 p) const noexcept {  // callers have checked that the products fit (at most kMaxElements per matrix)
        return workers() > 1 && static_cast<double>(m) * static_cast<double>(k) * static_cast<double>(p) >= static_cast<double>(min_macs);
    }
};

// Chunk length for RoundRobin and Dynamic: about `per_worker` chunks for each worker.
constexpr u64 chunk_length(u64 count, u32 workers, u32 per_worker) noexcept {
    const u64 c = count / (u64{workers} * per_worker);
    return c == 0 ? 1 : c;
}

// Calls f(begin, end) for every part of [0, count) that belongs to `worker`. Over all workers each item is covered exactly once. `next` is the shared counter
// of the Dynamic schedule (0 before the first worker arrives); the static schedules do not touch it.
template <class F>
void for_each_part(Schedule s, u32 worker, u32 workers, u64 count, u64 chunk, std::atomic<u64>& next, F&& f) {
    if (s == Schedule::Contiguous) {
        // the first count % workers workers get one item more
        const u64 base = count / workers, extra = count % workers, w = worker;
        const u64 begin = w * base + std::min(w, extra), end = begin + base + (w < extra ? 1 : 0);
        if (begin < end) f(begin, end);
    } else if (s == Schedule::RoundRobin) {
        for (u64 b = u64{worker} * chunk; b < count; b += u64{workers} * chunk) f(b, std::min(count, b + chunk));
    } else {
        for (u64 b = next.fetch_add(chunk, std::memory_order_relaxed); b < count; b = next.fetch_add(chunk, std::memory_order_relaxed)) f(b, std::min(count, b + chunk));
    }
}

}  // namespace convrt::runtime
