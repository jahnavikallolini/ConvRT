#include "runtime/memory_planner.h"

#include <algorithm>
#include <cstdio>
#include <new>
#include <utility>

namespace convrt::runtime {

namespace {

constexpr const char* kOp = "MemoryPlanner";

bool is_produced(PlanKind k) noexcept { return k == PlanKind::Intermediate || k == PlanKind::Output; }

bool lifetimes_overlap(const TensorAllocation& a, const TensorAllocation& b) noexcept {
    return a.first_use <= b.release && b.first_use <= a.release;  // closed intervals
}

bool bytes_overlap(u64 a, u64 na, u64 b, u64 nb) noexcept { return na != 0 && nb != 0 && a < b + nb && b < a + na; }

// Structure and lifetimes: fills everything except the offsets and the totals that depend on them.
Status analyse(const PlanGraph& g, MemoryPlan& p) {
    const std::size_t n = g.tensors.size();
    if (n >= kNoTensor || g.nodes.size() >= kNoTensor) return make_error(StatusCode::InvalidParameter, kOp, "graph is too large");
    const u32 end = static_cast<u32>(g.nodes.size());
    p.node_count = end;
    p.tensors.assign(n, TensorAllocation{});
    std::vector<char> available(n, 0);
    for (std::size_t id = 0; id < n; ++id) {
        p.tensors[id].tensor = p.tensors[id].storage = static_cast<u32>(id);
        p.tensors[id].bytes = g.tensors[id].bytes;
        available[id] = !is_produced(g.tensors[id].kind);
    }
    for (u32 pos = 0; pos < end; ++pos) {
        const PlanNode& nd = g.nodes[pos];
        if (nd.num_inputs > nd.inputs.size()) return make_error(StatusCode::InvalidParameter, kOp, "node %u: %u inputs", pos, nd.num_inputs);
        for (u32 i = 0; i < nd.num_inputs; ++i) {
            const u32 id = nd.inputs[i];
            if (id >= n) return make_error(StatusCode::InvalidParameter, kOp, "node %u: input %u refers to unknown tensor %u", pos, i, id);
            if (!available[id]) return make_error(StatusCode::InvalidParameter, kOp, "node %u: input tensor %u is not produced by an earlier node", pos, id);
            p.tensors[id].last_use = pos;  // nodes are visited in order, so the last assignment wins
        }
        if (nd.output >= n) return make_error(StatusCode::InvalidParameter, kOp, "node %u: unknown output tensor %u", pos, nd.output);
        if (!is_produced(g.tensors[nd.output].kind)) return make_error(StatusCode::InvalidParameter, kOp, "node %u writes tensor %u, which is an input or a constant", pos, nd.output);
        if (available[nd.output]) return make_error(StatusCode::InvalidParameter, kOp, "tensor %u is produced twice (again by node %u)", nd.output, pos);
        available[nd.output] = 1;
        TensorAllocation& t = p.tensors[nd.output];
        t.first_use = t.last_use = pos;
        t.planned = true;
        if (nd.alias) {
            if (nd.num_inputs == 0) return make_error(StatusCode::InvalidParameter, kOp, "node %u: alias without an input", pos);
            const TensorAllocation& src = p.tensors[nd.inputs[0]];
            if (src.bytes != t.bytes) {
                return make_error(StatusCode::InvalidParameter, kOp, "node %u: alias tensor %u has %llu bytes but its source %u has %llu", pos, nd.output,
                                  static_cast<unsigned long long>(t.bytes), src.tensor, static_cast<unsigned long long>(src.bytes));
            }
            t.alias = true;
            t.storage = src.storage;  // already the start of the chain
            t.planned = src.planned;  // a view of a graph input or constant is not in the arena
        }
    }
    for (std::size_t id = 0; id < n; ++id) {
        if (!available[id]) return make_error(StatusCode::InvalidParameter, kOp, "tensor %zu is never produced", id);
        if (g.tensors[id].kind == PlanKind::Output) p.tensors[id].last_use = end;
    }
    for (TensorAllocation& t : p.tensors) {
        u32& release = p.tensors[t.storage].release;
        release = std::max(release, t.last_use);
    }
    for (TensorAllocation& t : p.tensors) {
        t.release = p.tensors[t.storage].release;
        if (t.planned && t.alias) ++p.aliases;
    }

    // Sizes. The rounded sizes must have a representable sum, which bounds every offset, every end and the arena size, so the placement
    // below cannot wrap.
    u64 sum = 0;
    for (TensorAllocation& t : p.tensors) {
        if (!t.planned || t.alias) continue;
        ++p.allocations;
        if (t.bytes > UINT64_MAX - (kArenaAlignment - 1)) return make_error(StatusCode::InvalidShape, kOp, "size of tensor %u overflows when aligned", t.tensor);
        t.reserved = (t.bytes + kArenaAlignment - 1) / kArenaAlignment * kArenaAlignment;
        if (t.reserved > static_cast<u64>(SIZE_MAX) - sum) return make_error(StatusCode::InvalidShape, kOp, "total size of the intermediate tensors overflows at tensor %u", t.tensor);
        sum += t.reserved;
        p.unshared_bytes += t.bytes;
    }
    return {};
}

// Greedy by size: the largest tensor first, each into the smallest sufficient gap between the already placed tensors it coexists with, or
// after the last of them. Ties are broken by first_use and then by tensor id, so the order is total and the plan deterministic.
void place(MemoryPlan& p) {
    std::vector<u32> order;
    for (const TensorAllocation& t : p.tensors) {
        if (t.reserved != 0) order.push_back(t.tensor);
    }
    std::sort(order.begin(), order.end(), [&](u32 x, u32 y) {
        const TensorAllocation &a = p.tensors[x], &b = p.tensors[y];
        if (a.reserved != b.reserved) return a.reserved > b.reserved;
        if (a.first_use != b.first_use) return a.first_use < b.first_use;
        return x < y;
    });
    std::vector<u32> placed;  // sorted by offset
    for (const u32 id : order) {
        TensorAllocation& t = p.tensors[id];
        u64 cursor = 0, best = 0, best_gap = UINT64_MAX;
        bool found = false;
        for (const u32 other : placed) {
            const TensorAllocation& o = p.tensors[other];
            if (!lifetimes_overlap(t, o)) continue;
            if (o.offset > cursor && o.offset - cursor >= t.reserved && o.offset - cursor < best_gap) {
                best_gap = o.offset - cursor;
                best = cursor;
                found = true;
            }
            cursor = std::max(cursor, o.offset + o.reserved);
        }
        t.offset = found ? best : cursor;
        p.arena_bytes = std::max(p.arena_bytes, t.offset + t.reserved);
        placed.insert(std::upper_bound(placed.begin(), placed.end(), t.offset, [&](u64 off, u32 x) { return off < p.tensors[x].offset; }), id);
    }
}

void summarise(MemoryPlan& p) {
    for (TensorAllocation& t : p.tensors) {
        if (t.reserved == 0) continue;
        bool reuses = false;
        u64 live = 0;  // at t.first_use; the maximum is always reached where some tensor becomes live
        for (const TensorAllocation& o : p.tensors) {
            if (o.reserved == 0) continue;
            if (o.first_use <= t.first_use && t.first_use <= o.release) live += o.reserved;
            if (o.tensor == t.tensor || !bytes_overlap(t.offset, t.reserved, o.offset, o.reserved)) continue;
            t.shared = true;
            reuses = reuses || o.first_use < t.first_use;
        }
        p.reused_allocations += reuses;
        p.peak_live_bytes = std::max(p.peak_live_bytes, live);
    }
    for (TensorAllocation& t : p.tensors) {
        if (!t.alias) continue;
        t.offset = p.tensors[t.storage].offset;
        t.shared = p.tensors[t.storage].shared;
    }
}

}  // namespace

Status plan_memory(const PlanGraph& graph, MemoryPlan& out) noexcept {
    try {
        MemoryPlan p;
        const Status st = analyse(graph, p);
        if (!st.ok()) return st;
        place(p);
        summarise(p);
        out = std::move(p);
        return {};
    } catch (const std::bad_alloc&) {
        return make_error(StatusCode::OutOfMemory, kOp, "out of memory while planning");
    } catch (...) {
        return make_error(StatusCode::Unsupported, kOp, "unexpected failure while planning");
    }
}

Status verify_plan(const PlanGraph& g, const MemoryPlan& p) noexcept {
    try {
        const std::size_t n = g.tensors.size();
        if (p.tensors.size() != n || p.node_count != g.nodes.size()) return make_error(StatusCode::InvalidParameter, kOp, "plan and graph differ in size");
        // Last reader of every tensor, straight from the edges; `after` marks what must survive the last node.
        const u32 after = p.node_count;
        std::vector<u32> last_read(n, 0);
        for (u32 pos = 0; pos < after; ++pos) {
            const PlanNode& nd = g.nodes[pos];
            if (nd.output >= n || nd.num_inputs > nd.inputs.size() || (nd.alias && nd.num_inputs == 0)) return make_error(StatusCode::InvalidParameter, kOp, "malformed node %u", pos);
            for (u32 i = 0; i < nd.num_inputs; ++i) {
                if (nd.inputs[i] >= n) return make_error(StatusCode::InvalidParameter, kOp, "malformed node %u", pos);
                last_read[nd.inputs[i]] = pos;
            }
        }
        for (std::size_t id = 0; id < n; ++id) {
            const TensorAllocation& t = p.tensors[id];
            if (t.tensor != id) return make_error(StatusCode::InvalidParameter, kOp, "plan entry %zu describes tensor %u", id, t.tensor);
            if (g.tensors[id].kind == PlanKind::Output) last_read[id] = after;
            if (!is_produced(g.tensors[id].kind) && t.planned) return make_error(StatusCode::InvalidParameter, kOp, "tensor %zu is an input or a constant but is in the arena", id);
            if (!t.planned) continue;
            if (t.bytes != g.tensors[id].bytes) return make_error(StatusCode::InvalidShape, kOp, "tensor %zu: planned size differs", id);
            if (t.offset % kArenaAlignment != 0) return make_error(StatusCode::InvalidParameter, kOp, "tensor %zu: offset is not aligned", id);
            if (t.offset > p.arena_bytes || t.bytes > p.arena_bytes - t.offset) return make_error(StatusCode::InvalidShape, kOp, "tensor %zu reaches outside the arena", id);
        }
        std::vector<u32> written;  // planned tensors produced so far
        for (u32 pos = 0; pos < after; ++pos) {
            const PlanNode& nd = g.nodes[pos];
            const TensorAllocation& t = p.tensors[nd.output];
            if (nd.alias) {
                const TensorAllocation& src = p.tensors[nd.inputs[0]];
                if (t.planned != src.planned || t.storage != src.storage || t.offset != src.offset || t.bytes != src.bytes) {
                    return make_error(StatusCode::Aliasing, kOp, "alias tensor %u does not coincide with tensor %u", nd.output, nd.inputs[0]);
                }
            } else {
                if (!t.planned) return make_error(StatusCode::InvalidParameter, kOp, "tensor %u has no memory", nd.output);
                for (const u32 id : written) {
                    const TensorAllocation& o = p.tensors[id];
                    if (last_read[id] >= pos && bytes_overlap(t.offset, t.bytes, o.offset, o.bytes)) {
                        return make_error(StatusCode::Aliasing, kOp, "node %u writes tensor %u over tensor %u, which is still needed", pos, nd.output, id);
                    }
                }
            }
            if (t.planned) written.push_back(nd.output);
        }
        return {};
    } catch (const std::bad_alloc&) {
        return make_error(StatusCode::OutOfMemory, kOp, "out of memory while verifying the plan");
    } catch (...) {
        return make_error(StatusCode::Unsupported, kOp, "unexpected failure while verifying the plan");
    }
}

std::string format_plan(const MemoryPlan& p) {
    char line[200];
    std::snprintf(line, sizeof line,
                  "arena %llu bytes (one buffer per tensor: %llu; live at once: %llu), %u allocations, %u reuse earlier memory, %u aliases, %u nodes\n",
                  static_cast<unsigned long long>(p.arena_bytes), static_cast<unsigned long long>(p.unshared_bytes), static_cast<unsigned long long>(p.peak_live_bytes),
                  p.allocations, p.reused_allocations, p.aliases, p.node_count);
    std::string s = line;
    s += "tensor     offset      bytes   reserved  first  last  release  note\n";
    for (const TensorAllocation& t : p.tensors) {
        if (!t.planned) continue;
        std::snprintf(line, sizeof line, "%6u %10llu %10llu %10llu %6u %5u %8u  ", t.tensor, static_cast<unsigned long long>(t.offset), static_cast<unsigned long long>(t.bytes),
                      static_cast<unsigned long long>(t.reserved), t.first_use, t.last_use, t.release);
        s += line;
        if (t.alias) s += "alias of " + std::to_string(t.storage);
        else s += t.shared ? "shared" : "exclusive";
        if (t.last_use == p.node_count) s += ", graph output";
        s += '\n';
    }
    return s;
}

}  // namespace convrt::runtime
