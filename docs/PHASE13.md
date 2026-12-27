# Phase 13: graph-level memory planning and buffer reuse

Goal: need less memory for the intermediate tensors by letting tensors share storage when they are never needed at the same time, without changing any result,
ownership rule or default.

Result: with `MemoryStrategy::Planned` the intermediate tensors take **6,422,528 bytes instead of 22,986,656 (-72.1 %)**, which for this model equals the lower bound for
plans that never run an operator in place. All 49 node outputs are bit-identical to the original strategy for each of the 14 convolution/GEMM combinations the executor accepts
(coverage below). The option is off by default. Inference time is unchanged
within the measurement accuracy.

## Usage

```cpp
ExecutorOptions o;
o.memory = MemoryStrategy::Planned;      // default: Separate
Executor::create(model, ex, o);
std::puts(format_plan(ex.memory_plan()).c_str());   // optional diagnostics
```

    build\release\convrt_benchmark.exe --memory planned --print-memory-plan --conv fused --gemm avx2fma --tile 6,128,512,16

## The original strategy

Every node output except the Reshape has its own `std::vector<float>`, allocated and zeroed in `Executor::create()`: 48 buffers, 22,986,656 bytes. All of them stay
valid until the next run, although most are read once or twice shortly after they are written. This remains the default (`Separate`), and it is the reference in the tests.

## Graph and lifetimes

| | |
|---|---|
| Nodes | 49: 20 Conv, 17 Relu, 8 Add, MaxPool, ReduceMean, Reshape, Gemm |
| Tensors | 92: 1 input, 42 constants, 49 node outputs (48 with storage, 1 Reshape alias) |
| Read by more than one node | 8: the tensor that enters each residual block |

Everything is derived from the node list; no tensor numbering is assumed. Positions are indices into that list, and lifetimes are **closed intervals**
`[first_use, last_use]`:

* `first_use` is the node that writes the tensor, `last_use` the last node that reads it. A tensor nobody reads lives for its producing node only.
* The graph output has `last_use` = number of nodes, one past the last node. Nothing can be placed on it, so it stays valid until the next run or destruction.
* Two tensors may share bytes only if one's last use is **strictly before** the other's first use. A node's output therefore never overlaps the node's own inputs:
  all operators except Relu and Add forbid that, and the executor did not run those two in place before either.
* The graph input belongs to the caller and the constants belong to the Model. Neither is ever part of the arena.

Reshape outputs are aliases: no allocation, the same offset as the input, and the allocation behind them is released after the last use of *any* alias
(`release` in the plan). Chains and several aliases of one tensor resolve to the tensor at the start of the chain. In this model, tensor 89 (average pool) is last read
by the Reshape at node 47, but is kept until node 48, where the Gemm reads the view. An alias of the input or of a constant stays outside the arena.

## Planner (`src/runtime/memory_planner.{h,cpp}`)

The planner works on a plain description (sizes, kinds, nodes, alias flags) and knows neither the Model nor the operators, so it can be tested with synthetic graphs.

1. Validate references, order and aliases, and compute the lifetimes.
2. Round every size up to 64 bytes. The sum of the rounded sizes must be representable; every offset and end is at most that sum, so later arithmetic cannot wrap.
3. Sort by size, largest first (ties: earlier first use, then lower id).
4. Place each tensor in the smallest sufficient gap between the already placed tensors it coexists with, or behind the last of them.

The order is total, so the plan depends on the graph only: not on addresses, hashing or the backend. Cost is quadratic in the number of allocations, which for 48 tensors is
negligible (see the creation times below).

**This is a heuristic, not an optimal allocator.** It never revises a placement and gives no guarantee for other graphs. Whether a particular plan could be smaller can be judged from
`peak_live_bytes`, the largest number of bytes live at any node: no plan with the same lifetime rule can need less. For this model the arena happens to equal that bound. The peak is at node 1, where the first convolution's output and its Relu output (3,211,264 bytes each) coexist. In 2000 random graphs
the arena matched this bound in about half the cases and was at most 1.38x larger.

`verify_plan()` then checks the finished plan without using the planner's lifetimes: it replays the nodes and rejects any write over bytes that are still going to be read, any alias
that does not coincide with its source, and any misaligned or out-of-range offset. It runs in every `create()`; a planner defect would be a creation error, not a wrong result.

A plan lists, per tensor: storage tensor, offset, size, reserved size, first use, last use, release, and whether it is an alias or shares bytes; and in total: arena size, bytes without reuse,
live-bytes bound, number of allocations, of reused allocations and of aliases.

## Executor integration

* `create()` plans, verifies and allocates one 64-byte-aligned `AlignedBuffer`, and zeroes it, so that pages are first touched there and not in the first inference, as with the separate buffers.
  Failures are returned as a `Status` and leave the target executor untouched, as before.
* `run()` allocates nothing. The only extra work with `Planned` is a check after each node that drops the views of tensors whose last reader has just finished. A read after release would therefore fail with
  `NullPointer` instead of returning another tensor's data.
* An input that overlaps the arena is rejected, as it was for the separate buffers.
* Moving an executor moves the arena; addresses, including that of the last output, stay valid.
* The im2col/panel workspace and the packed weights are separate allocations and are unchanged. Node order, dispatch and kernels are the same code for both strategies.

## Correctness

A reused arena is overwritten during a run, so the intermediate tensors cannot be compared afterwards. `tests/test_executor_memory.cpp` steps through the nodes instead, next to an executor
with separate buffers that has run the same input, and requires for every node:

* the output is bit-identical when it is written (49 of 49 tensors), and every input is **still** bit-identical whenever it is read (99 reads);
* no byte of the arena outside the node's own output has changed.

It also requires that `run()` returns bit-identical logits, within 1e-3 of PyTorch (the tolerance used since Phase 4) and with the same top-1 class.

| Planned against Separate | Inputs | Build |
|---|---|---|
| All 14 convolution/GEMM combinations: direct; im2col with rowaxpy, blocked, packed, avx2, avx2fma, avx2packed, avx2packedfma; fused with the last six | seeds 0-2 and all 10 real images | Release |
| All 63 combinations of those with both im2col kernels (im2col only) and the three MaxPool kernels | seed 0 | Release |
| The 8 AVX2/FMA combinations / the 6 scalar ones | all 13 inputs / seed 0 and one real image | Debug |
| 36 kernel combinations (AVX2/FMA stacks) | seed 0 | Debug |

A test asks `create()` which combinations it accepts and fails if one of them is missing from this list. One tile size per combination is used (6x16 for AVX2, 3x16 for the scalar GEMMs), and the default fused
panel; tiles and panels do not influence the plan. The FMA kernels are compared with themselves: planned FMA equals separate FMA bit for bit, and FMA still differs from non-FMA as described in Phase 12.

`tests/test_memory_planner.cpp` checks the planner alone: exact offsets on small graphs, best fit, alignment, zero-sized tensors, size overflow, aliases (single, chained, several, of the graph output, of the input),
11 kinds of invalid graph, 10 kinds of corrupted plan that `verify_plan()` must reject, and 2000 random graphs replayed on a byte map that is independent of the planner.

## Memory safety

* AddressSanitizer: clean on the planner tests, on this phase's executor tests (all combinations except direct on 13 inputs, plus the life cycle, guard and failure tests; direct on seed 0) and on
  the original executor suite. The 63-configuration kernel matrix was not run under ASan. The AVX2 kernels are instrumented (checked in the object code), and a deliberately undersized arena is reported as a heap-buffer-overflow.
  The allocation-failure test is skipped under ASan
* Guard bytes behind the arena and in the alignment gaps stay intact.
* Inputs overlapping the arena (start, middle, last element, or reaching into it from below), the previous output or the workspace are rejected with `Aliasing`.
* Failures: invalid options, an empty model and a real allocation failure (the process memory is capped with a job object) return an error and leave an existing executor, its arena and its last output unchanged.
  A run that fails half way returns no output, and the next run is correct. A plan that releases a tensor too early is reported as `NullPointer`.
* No heap allocation in `run()` after the first run, for both strategies, im2col and fused, avx2, avx2fma and avx2packedfma, with profiling on and off (24 cases; `operator new` counted).

## Memory

| Bytes | Separate | Planned | Change |
|---|---|---|---|
| Intermediate tensors | 22,986,656 | 6,422,528 | -16,564,128 (**-72.1 %**) |
| Executor total, fused (131,072 B panel) | 23,117,728 | 6,553,600 | -71.7 % |
| Executor total, im2col (7,375,872 B workspace) | 30,362,528 | 13,798,400 | -54.6 % |
| Executor total, fused + `avx2packed*` weights (about 43 MiB) | dominated by the packed weights | the same 16,564,128 B less | about -24 % |
| Process working set after inference, fused FMA | 72.3 MiB | 56.5 MiB | -15.8 MiB |
| **Peak** working set of the process | 94.7 MiB | 94.7 MiB | **none** |

The peak does not change because it is reached earlier, while the loader holds the 44.6 MiB file and the 44.6 MiB weight block at the same time. All 92 tensors together, weights included, are 70,329,664 bytes.
46 of the 48 allocations use memory an earlier tensor has finished with.

## Performance

**Method** (`benchmarks/phase13_memory.py`, Release, i7-1255U, one thread pinned to one core): buffer placement is what this phase changes and it is fixed for the life of a process, so one process is one sample.
Within a process all eight executors (four stacks, both strategies, same model, input, seed and tiles) run once per round in rotating order; the process contributes its median same-round ratio. The table gives the median
over processes and a bootstrap 95 % interval over processes. Construction order alternates between processes. "Warm": one untimed run of the same executor directly before the timed one. "Cold": the caches were last used by another executor.
Background CPU load and power state are recorded before every process.

Speedup of Planned over Separate (above 1 = Planned is faster):

| Stack (6x16 tile) | P-core, warm | P-core, cold | E-core, warm |
|---|---|---|---|
| im2col AVX2 | 1.002 [0.984, 1.019] | 0.999 [0.990, 1.003] | 1.004 [0.998, 1.012] |
| im2col FMA | 0.996 [0.981, 1.013] | 1.010 [0.999, 1.025] | 0.998 [0.994, 1.014] |
| fused AVX2 | 1.000 [0.995, 1.015] | 1.017 [1.009, 1.024] | 1.004 [0.998, 1.011] |
| fused FMA | 1.016 [1.001, 1.023] | 1.015 [1.005, 1.023] | 1.002 [0.993, 1.013] |

No configuration is slower. The fused stacks on the P-core show 1-2 % in some runs, which is within what changing buffer placement alone can do and is absent on the E-core. **This is a memory optimisation; no speedup is claimed.**

Steady state on the P-core, warm (96 samples each, from 12 processes):

| Stack | | median ms | mean ms | P95 ms | inferences/s |
|---|---|---|---|---|---|
| im2col AVX2 | Separate / Planned | 66.92 / 66.90 | 69.43 / 68.72 | 79.9 / 79.9 | 14.40 / 14.55 |
| im2col FMA | Separate / Planned | 43.39 / 43.30 | 45.31 / 44.80 | 56.8 / 52.8 | 22.07 / 22.32 |
| fused AVX2 | Separate / Planned | 58.09 / 58.49 | 61.06 / 58.71 | 82.9 / 65.9 | 16.38 / 17.03 |
| fused FMA | Separate / Planned | 40.53 / 39.66 | 41.16 / 40.59 | 46.3 / 44.4 | 24.30 / 24.64 |

Means, P95 and throughput are pooled and not paired, so a few disturbed samples move them; they are not evidence of a difference.

Startup, one fresh process per sample (P-core, 40 processes per cell; Planned minus Separate is paired, with 95 % intervals):

| Stack | create ms, Separate / Planned | first run ms, Separate / Planned | first run, difference | create + first run, difference |
|---|---|---|---|---|
| im2col AVX2 | 6.68 / 2.78 | 71.5 / 71.9 | +1.0 [-0.8, 2.6] | -2.7 [-4.8, -1.3] |
| im2col FMA | 6.90 / 2.85 | 42.6 / 43.3 | 0.0 [-1.6, 2.5] | -4.5 [-5.8, -1.3] |
| fused AVX2 | 5.00 / 1.43 | 64.6 / 58.9 | -3.9 [-5.7, -1.5] | -7.4 [-9.6, -5.0] |
| fused FMA | 5.18 / 1.44 | 40.1 / 40.5 | +0.4 [-0.9, 1.2] | -3.6 [-4.5, -2.5] |

Creation is about 3.6-4.6 ms faster on both core types, planning and verification included, because there are 16.6 MB less to allocate and zero. The first inference shows no consistent difference (E-core: `phase13_startup_ecore.json`).

Two runs were repeated. The first warm P-core run started on battery power, and its first two processes were throttled to as little as a third of the speed; it is kept as `phase13_steady_pcore_warm_battery.json` (ratios 0.997-1.025) and the table
uses the repetition on AC power. The first startup run, with 12 processes, suggested a first inference 2-3 ms slower for three stacks; its report did not keep the single samples and was replaced by the 40-process run above, which does not
show that.

## Recheck of the Phase 12 results

After Phase 12 was committed, a forgotten object-code scan was found to have been using about half a core or more, from 26 December 20:43 to 27 December 12:12 local time. It overlapped all Phase 12 end-to-end
measurements and the Phase 8-11 reports made in that period. The main Phase 12 comparison was therefore repeated without it, with the committed Phase 12 build and the current one alternating process by process:

| Fused backend | Core | Original report | Recheck, Phase 12 build | Recheck, current build |
|---|---|---|---|---|
| FMA 6x16 over AVX2 3x16 | P | 1.591 [1.558, 1.630] | 1.605 [1.550, 1.639] | 1.574 [1.560, 1.589] |
| | E | 1.585 [1.537, 1.616] | 1.626 [1.588, 1.640] | 1.590 [1.557, 1.607] |
| FMA 6x16 over AVX2 6x16 | P | 1.437 [1.404, 1.479] | 1.497 [1.427, 1.545] | 1.467 [1.419, 1.473] |
| | E | 1.537 [1.494, 1.573] | 1.555 [1.537, 1.585] | 1.554 [1.541, 1.577] |
| AVX2 6x16 over AVX2 3x16 | P | 1.077 [1.075, 1.129] | 1.067 [1.026, 1.081] | 1.083 [1.056, 1.097] |
| | E | 1.033 [1.018, 1.050] | 1.036 [1.022, 1.047] | 1.012 [1.003, 1.023] |

The Phase 12 ratios are reproduced. Absolute times were affected on the P-core: FMA 6x16 took 57.2 ms in the original report and 47.8 ms in the recheck (E-core 117.7 and 111.0 ms), although machine state other than the scan may also have
differed. With default options the current build and the Phase 12 build are equally fast (ratios 0.970-1.011, all intervals include 1). Interleaved ratios are robust against this kind of load; **absolute milliseconds in the Phase 8-12 reports from that period should not be
compared with other reports.** The Phase 12 packing results and the Phase 8-11 reports were not measured again, and no historical report was changed. The recheck ran on battery power.

## Limitations

* Off by default. Turning it on for everyone is a separate decision; the numbers above give no reason against it except the next point.
* With `Planned`, intermediate tensors are overwritten during a run and cannot be inspected afterwards. Tools that need them must use `Separate`.
* The planner is a greedy heuristic (see above).
* No in-place execution. Relu and Add could write over an input that dies at that node; by the same live-bytes argument that would lower the bound for this model from 6,422,528 to about 4.0 MB. It was left out because it changes how
  operators are called.
* The workspace and packed weights are not part of the arena, and the process peak is set by the loader.
* Fixed shapes only: the plan is computed once per executor.
* One machine, one thread, one model.

## Reproduce

    python benchmarks\phase13_memory.py steady  --affinity 4 --burst 1 --processes 12 --rounds 8 --output out.json
    python benchmarks\phase13_memory.py startup --affinity 4 --processes 40 --output out.json
    python benchmarks\phase13_memory.py recheck --affinity 4 --processes 10 --rounds 10 --reference-build <build of 1d0f597> --output out.json
