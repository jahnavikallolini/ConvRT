# Phase 9 — End-to-end profiling and one non-GEMM optimisation

Phase 9 asks where the time goes now that the GEMM is cache-blocked (Phase 7) and AVX2-vectorised (Phase 8), and
optimises exactly one thing that the measurements justify. Result: **im2col was the largest non-GEMM cost; a selectable
`Optimised` im2col is bit-identical to the Phase 6 one and removes about 2.3x of the im2col time, which is a
5–6 % end-to-end gain in the paired measurement below.** The GEMM still dominates (about 90 %). Nothing else is worth
optimising yet.

All defaults are unchanged: Direct convolution; Im2Col with the row-axpy GEMM; the `Reference` im2col; profiling off.

## 1. Scope and non-goals

In: split profiling (im2col / GEMM / total per Conv node, per-operator totals), a per-node cost table, one selectable
im2col kernel, tests, paired benchmarks. Out: any change to the `.cvrt` format, converter, validator or loader;
fusion; threading; OpenMP; BLAS; FMA; AVX-512; quantisation; an arena or planner; a second optimisation (MaxPool is
only *recommended*, section 13).

## 2. What was added

| Item | Where |
|---|---|
| `ConvPhaseTimes{im2col_ns, gemm_ns}`, `GemmSelection::times` | `src/runtime/operators/conv_im2col.h` |
| `Im2ColKernel{Reference, Optimised}`, `im2col_optimised()` | `conv_im2col.h/.cpp` |
| `ExecutorOptions::im2col`, `Executor::im2col_kernel()` | `src/runtime/executor.h/.cpp` |
| `Executor::node_im2col_nanoseconds()`, `node_gemm_nanoseconds()` | `executor.h/.cpp` |
| Per-node nominal bytes, accounting block, convolution breakdown in the JSON | `benchmarks/benchmark.cpp` |
| `--im2col reference\|optimised` (needs `--conv im2col`) | `benchmarks/benchmark_support.*` |
| `convrt_interleaved_bench --phase9` | `benchmarks/interleaved_bench.cpp` |
| Tests | `tests/test_im2col_opt.cpp` (new), `tests/test_executor.cpp` ("im2col kernels" group), `tests/test_benchmark_support.cpp` |

## 3. Profiling design

* Off by default. `Executor::enable_profiling(true)` allocates the per-node vectors once; `run()` zeroes and fills them.
  No allocation happens inside `run()`.
* Per node: one `steady_clock` read before and after (49 nodes, 98 reads per run). For a Conv node the convolution
  routine additionally reads the clock around the `im2col` call and around the GEMM call (per batch element, accumulated
  in a stack `ConvPhaseTimes`), only when the executor passed a non-null `times`.
* Profiling never changes numerics (tested bit for bit, all 49 tensors, with and without profiling).
* The bias is added inside the GEMM slab loop, so **"GEMM" includes the bias**; it is not separately timeable without
  changing the kernel.

## 4. Methodology

Release build, one `.cvrt` model, one fixed input (seed 0), warm-up before measuring, then repetitions of timed runs.
Comparisons of two configurations use `convrt_interleaved_bench`, which runs every configuration once per round in a
rotating order and reports the median over rounds of `baseline_ms / candidate_ms` for the same round.

**The laptop (i7-1255U, battery, Balanced plan) switches between a fast state (about 120 ms per inference) and a slow
state (about 450 ms) within a process.** The Phase 9 reports were captured in the slow state, so their absolute times
are about 3.7x higher than the Phase 8 reports; **absolute milliseconds must not be compared across phases**. Only
paired ratios, and shares within one run, are meaningful. The earlier exploratory profile (fast state, not kept as a
report) gave the same shape: Conv 94.7 %, im2col about 12.6 % and GEMM about 82 % of the run.

## 5. Baseline breakdown (AVX2 3,128,512,16, reference im2col)

From `benchmarks/results/phase9_avx2_ref_im2col.json` (profiled mean per run, slow state):

| Operator | Nodes | Total ms | % of node time |
|---|---:|---:|---:|
| Conv (total) | 20 | 452.89 | 95.7 |
|   of which GEMM + bias | | 407.15 | 86.0 |
|   of which im2col | | 45.51 | 9.6 |
|   of which other Conv work | | 0.24 | 0.05 |
| MaxPool | 1 | 12.21 | 2.6 |
| ReLU | 17 | 4.75 | 1.0 |
| Add | 8 | 2.17 | 0.5 |
| Gemm (FC) | 1 | 1.14 | 0.2 |
| ReduceMean | 1 | 0.03 | <0.01 |
| Reshape | 1 | 0.00 | <0.01 |

The Phase 7 Blocked baseline (`phase9_blocked_ref_im2col.json`) has the same shape with a larger GEMM: Conv 96.8 %
(GEMM 545 ms, im2col 44 ms of 609 ms).

**Accounting.** Profiled wall time per run was 473.21 ms; the sum of node means was 473.20 ms; the unattributed time
(executor loop, input checks, dispatch) is 0.019 ms, and one clock call costs about 55 ns here, so the 98 reads cost
about 0.005 ms. The profiled run (473.2 ms) and the unprofiled run (475.5 ms) are not distinguishable. The sum of the
node times equals the wall time only because that gap was measured and found negligible, not by assumption. Per-node
times include about one clock-call latency each.

Per-node figures (time, nominal bytes read/written, output elements, im2col and GEMM split) are in the `per_node`
arrays of the reports. The bytes are *nominal*, computed from tensor shapes (every tensor counted once; the Conv
im2col write is exactly K·P·4); they are not hardware counters and ignore cache reuse.

## 6. Bottleneck analysis

1. GEMM + bias: 86 % — already optimised in Phases 7–8. Out of scope here.
2. **im2col: 9.6 % — the largest non-GEMM cost, about 3.7x the next one.** It is a pure data-movement pass: 7.2 MB written
   per large 3x3 layer1 node at only about 1.4 GB/s (5.2 ms in the slow state), whereas ReLU and Add run several times
   faster per byte.
3. MaxPool: 2.6 % (12 ms for 200,704 outputs, about 60 ns per output: a bounds-checked 7-loop). Second candidate.
4. ReLU 1.0 %, Add 0.5 %, FC 0.2 %, ReduceMean and Reshape negligible — **not worth touching**.

Optimising any operator below im2col could buy at most 1–3 %; im2col could buy several percent. Since the GEMM is
the other 86 %, no non-GEMM optimisation can exceed about 14 % end to end even if it were free.

## 7. Selected optimisation: `Im2ColKernel::Optimised`

Reference `im2col()` (unchanged, still the default) tests padding per element. The optimised routine precomputes, per
`(ci, kh, kw)` row of the K×P matrix, the output-column range `[lo, hi)` whose source column lies inside the image, and
then per output row takes one of three paths:

* source row outside the image: `memset` the whole row to zero;
* stride 1: `memset` the left padding, `memcpy` the interior, `memset` the right padding;
* stride > 1: a branch-free strided copy of the interior between two `memset`s.

Plain C++17: no intrinsics, no new translation unit, no `/arch` flag, no FMA. Same validation, same error codes and
messages, same aliasing rules as the reference; the output is untouched on every failure. No allocation, no extra
workspace (the same K·P buffer). It is **explicitly selected** with `ExecutorOptions::im2col = Optimised`
(`--im2col optimised`), is rejected with `InvalidParameter` for the Direct backend or an unknown value, and works with
any GEMM backend. An out-of-range pointer is never formed: the first interior source pointer is computed as
`row + (lo*stride + off)`, which is in range whenever the interior is non-empty.

Measured per node (AVX2 pair, slow state; ms, `phase9_avx2_*_im2col.json`): the large nodes improve 2.4–3.7x
(node 3: 5.19 → 1.71; node 5: 5.37 → 1.47; stem 5.69 → 2.35), the 14x14 nodes 1.5–2.5x, and the 7x7 nodes only
1.0–1.3x (they are tiny and already cheap). Total im2col: 45.5 → 19.4 ms (2.35x).

## 8. Correctness

* **Differential, bit identity** against `im2col()` by `memcmp`: ResNet-18 layer shapes; 4,000 random configurations
  (2,948 valid; strides 1–4, dilation 1–3, asymmetric and large padding including pad ≥ kernel, batch > 1 with
  batch index, W or H = 1); NaN, ±Inf and −0.0 inputs (padding is +0.0). Buffers are exact size.
* **Hand-calculated** 3×3 pad-1 matrix rows and a stride-2 case.
* **Error paths** identical to the reference: null, wrong `out_count` (smaller and larger), batch index out of range,
  invalid attributes, window larger than the input, partial and full overlap with the input, size overflow; output
  untouched. Adjacent (non-overlapping) buffers succeed.
* **Convolution level:** 120 random convolutions × (RowAxpy, Blocked) with `Optimised` vs `Reference`, bit-identical;
  unknown kernel value rejected without writing; `ConvPhaseTimes` filled when requested and results unchanged.
* **Full network** (`test_executor`, "im2col kernels"): for RowAxpy, Blocked and AVX2, seeds 0–2, **all 49 tensors and
  the logits are bit-identical** to the reference-im2col executor; Direct vs Optimised on seed 0 (Release);
  10 real images (2 in Debug) bit-identical with top-1 agreement with PyTorch; repeated runs reuse the workspace;
  split profiling is populated only for Conv nodes, is consistent (im2col + GEMM ≤ node time), changes no bit, and the
  unprofiled path leaves the vectors empty; moves carry the kernel choice; AVX2-unsupported simulation still works
  (the optimised im2col is plain C++) and the AVX2 GEMM still refuses cleanly.
* ASan (scratch build, `/fsanitize=address`) on `test_im2col_opt`: clean.

## 9. Performance (paired, interleaved, 60 rounds, slow state)

`benchmarks/results/phase9_interleaved_im2col.json`, baseline = Phase 8 AVX2 + reference im2col:

| Configuration | Median ms | Mean | P95 | Stddev | Paired speedup (median [min..max]) |
|---|---:|---:|---:|---:|---|
| Phase 8 AVX2 + reference im2col | 449.7 | 450.3 | 472.2 | 22.4 | 1.000 |
| **Phase 9 AVX2 + optimised im2col** | 425.0 | 423.3 | 449.2 | 35.2 | **1.058x** [0.94 .. 1.77] |
| Phase 7 Blocked + reference im2col | 600.0 | 597.5 | 632.3 | 44.4 | 0.751x |
| Phase 9 Blocked + optimised im2col | 577.1 | 576.8 | 603.0 | 17.5 | 0.789x (1.046x vs Phase 7 Blocked) |

The *operator* speedup of im2col is about 2.35x; the *end-to-end* speedup is about 1.05–1.06x, because im2col is
about 10 % of the run. These are different numbers and must not be conflated. In the fast state, where im2col was
about 12.6 % of the run, the same operator speedup would give roughly 7–8 %; that was not re-measured. The rare
rounds with a ratio far from 1 (the min and max) are power-state switches inside a round, which is why medians are
reported. Throughput is 1/median (about 2.4 inferences/s in this state).

**Profiling-disabled performance is unchanged.** The HEAD (Phase 8) and the working-tree binaries were run alternately
three times with `--phase8 --rounds 20`: median new/old for the AVX2 3×16 backend 0.969, 1.012, 0.991 (±2 %, noise
both ways); rowaxpy, blocked and packed likewise within 2 %.

Startup (slow state, three process repetitions): model load 245 ms median, executor create 18.3 ms, first run
425 ms (about the steady state: no measurable warm-up effect beyond the first run).

## 10. Memory and allocations

Unchanged: workspace 7,375,872 B (shared by all Conv nodes and by both im2col kernels), intermediates 22,986,656 B,
weights 46,738,880 B, packed weights 0 for Blocked/AVX2. Profiling adds two `u64` vectors of 49 entries (allocated
once in `enable_profiling`). The optimised kernel allocates nothing; no steady-state heap allocation was added.
Sizes are overflow-checked exactly as in the reference.

## 11. Build and regression

See the final report of this phase for the exact commands and outcomes. The new test is `im2col_opt` in CTest;
`/arch:AVX2` still appears exactly once in the build (on `gemm_avx2.cpp`); no ymm, FMA or AVX-512 in any other object.

## 12. Limitations

* Slow/fast power states: see section 4. Absolute numbers in the Phase 9 reports are not comparable with Phase 5–8.
* "GEMM" time includes the bias (inside the slab loop).
* Nominal bytes are derived from shapes; there are no hardware counters.
* Per-node times include about one clock read each (about 55 ns); negligible for every node except possibly Reshape.
* Convolution timings are accumulated per batch element; the model has batch 1.
* As for the earlier phases, non-finite *weights* on padding taps behave differently from the Direct backend (the loader
  does not check weight finiteness). The optimised im2col does not alter this.
* The 7×7 stage gains almost nothing from the optimisation.

## 13. Recommendations

1. Next non-GEMM target: **MaxPool** (about 2.6 %, bounds-checked per element); expected end-to-end gain 1–2 %. Only
   worth doing after more GEMM work, since GEMM is 86 %.
2. Real remaining win: fusing im2col into the GEMM panel packing would remove the 7.2 MB write per layer1 node (about
   10 % of the run), but that is a larger change with its own correctness surface and was out of scope.
3. Do not optimise ReLU, Add, FC, ReduceMean or Reshape.

## 14. Reproducing

```
cmake --preset release && cmake --build --preset release
build/release/convrt_benchmark.exe --conv im2col --gemm avx2 --im2col optimised --warmup 3 --iterations 10 \
    --repetitions 3 --profile-iterations 15 --output benchmarks/results/phase9_avx2_opt_im2col.json
build/release/convrt_interleaved_bench.exe --phase9 --rounds 60 --warmup 3 --output benchmarks/results/phase9_interleaved_im2col.json
```
