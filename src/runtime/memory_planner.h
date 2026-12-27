#pragma once
// Phase 13: static memory planner for the executor's intermediate tensors. See docs/PHASE13.md.
//
// Input: a plain description of the graph (tensor sizes and kinds, nodes in execution order). Output: one byte offset per tensor inside a
// single arena, chosen so that two tensors share bytes only if they are never needed at the same time. The planner knows nothing about the
// Model or the operators, touches no tensor data and is used only while an Executor is being created.
//
// Lifetime convention: positions are indices into the node list, and lifetimes are CLOSED intervals [first_use, last_use].
//   first_use = the node that writes the tensor; last_use = the last node that reads it (first_use if nobody does).
//   The graph output has last_use = number of nodes, i.e. it outlives the last node and stays valid until the next run.
//   Two allocations may share memory only if one's last_use is strictly smaller than the other's first_use. A node's output therefore never
//   shares memory with any of that node's inputs (no in-place execution), and memory is reused only after its final reader has returned.
// An alias (Reshape output) owns nothing: it uses the bytes of its input, and the allocation behind it lives until the last use of any alias.
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "runtime/tensor.h"

namespace convrt::runtime {

inline constexpr u64 kArenaAlignment = 64;       // offsets are multiples of this (a cache line, and model::AlignedBuffer's alignment)
inline constexpr u32 kNoTensor = 0xFFFFFFFFu;

// ---- graph description
enum class PlanKind {
    External,      // caller-owned graph input: never planned, never reused
    Constant,      // model-owned: never planned, never reused
    Intermediate,  // written by exactly one node
    Output,        // written by exactly one node and still readable after the last one
};
struct PlanTensor {
    PlanKind kind = PlanKind::Intermediate;
    u64 bytes = 0;  // 0 is allowed: the tensor gets a valid offset and occupies nothing
};
struct PlanNode {
    std::array<u32, 3> inputs{kNoTensor, kNoTensor, kNoTensor};
    u32 num_inputs = 0;
    u32 output = kNoTensor;
    bool alias = false;  // the output is a view of inputs[0] (same bytes) and needs no memory of its own
};
struct PlanGraph {
    std::vector<PlanTensor> tensors;  // indexed by tensor id
    std::vector<PlanNode> nodes;      // in execution order
};

// ---- plan
struct TensorAllocation {
    u32 tensor = kNoTensor;
    u32 storage = kNoTensor;  // the tensor whose memory is used: itself, or for an alias the tensor at the start of the alias chain
    bool planned = false;     // lives in the arena (false for inputs, constants and aliases of them)
    bool alias = false;       // no allocation of its own
    bool shared = false;      // some of its bytes are also used by another allocation at another time
    u64 offset = 0;           // byte offset in the arena (aliases: that of `storage`)
    u64 bytes = 0;            // tensor size
    u64 reserved = 0;         // bytes set aside: `bytes` rounded up to kArenaAlignment; 0 for aliases
    u32 first_use = 0;        // producing node
    u32 last_use = 0;         // last node reading this tensor itself
    u32 release = 0;          // last node needing the allocation: last_use including all aliases (what the planner uses)
};
struct MemoryPlan {
    std::vector<TensorAllocation> tensors;  // indexed by tensor id
    u32 node_count = 0;
    u64 arena_bytes = 0;            // total arena size
    u64 unshared_bytes = 0;         // sum of the allocations' `bytes`: what one buffer per tensor would need
    u64 peak_live_bytes = 0;        // largest sum of `reserved` over the allocations live at one node: no plan with this convention can be smaller
    u32 allocations = 0;            // tensors with an allocation of their own
    u32 reused_allocations = 0;     // allocations placed (partly) on bytes an earlier tensor has finished with
    u32 aliases = 0;                // tensors that use another planned tensor's allocation
    bool empty() const noexcept { return tensors.empty(); }
};

// Computes a plan. Deterministic: the result depends only on `graph`. Errors (`out` is then unchanged): references to unknown tensors,
// inputs that are not available yet, tensors produced twice or never, writes to inputs/constants, an alias without input or with a different
// size than its input (InvalidParameter); sizes whose rounded sum does not fit in memory (InvalidShape); OutOfMemory.
// O(n log n + n*a) for n allocations, a of them already placed: quadratic, for a few dozen tensors.
Status plan_memory(const PlanGraph& graph, MemoryPlan& out) noexcept;

// Checks a plan against the graph without using the planner's lifetimes: replays the nodes and verifies that no node writes over bytes that a
// later (or the same) node still reads, that aliases coincide with their source, and that everything is aligned and inside the arena.
Status verify_plan(const PlanGraph& graph, const MemoryPlan& plan) noexcept;

// Human-readable summary and table (diagnostics only; allocates).
std::string format_plan(const MemoryPlan& plan);

}  // namespace convrt::runtime
