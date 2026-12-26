# Phase 10 — MaxPool optimisation and memory-access analysis

Phase 10 asks whether the single MaxPool node of ResNet-18 can be made meaningfully faster by a simpler memory-access
pattern, loop restructuring or SIMD, and whether that matters for the whole network.

**Result.** A portable C++ restructuring makes the MaxPool *node* about 6–7x faster (2.97 → 0.42 ms in the isolated
benchmark, fast machine state) and is **bit-identical** to the original for every input, including NaN, ±0 and ±inf.
End to end that is **1.03x** (paired median 1.032, 95 % CI 1.022–1.041): MaxPool was only 2.7 % of the run, so eliminating
it entirely could not give more than 1.028x. An AVX2 kernel makes the node another 1.4x faster (0.30 ms) but adds about
0.07 ms to the end-to-end saving, which is not measurable; it is kept as an explicit opt-in and **not recommended**.
All defaults are unchanged (the original `maxpool()` is the default and is untouched).

## 1. Phase 9 baseline

From the Phase 9 reports (AVX2 GEMM, reference im2col, slow machine state), MaxPool was 12.2 ms of 473 ms, i.e. 2.6 % of
the profiled run; Conv was 95.7 % (GEMM 86 %, im2col 9.6 %). Re-measured for this phase with the Phase 9 stack
(AVX2 GEMM + optimised im2col + original MaxPool), interleaved, fast state: MaxPool node median **2.96 ms of 109.8 ms =
2.73 %** (`phase10_interleaved_nodetimes.json`, 230 fast-state rounds; 2.75 % over all 300 rounds). The share is measured, not assumed; it differs
slightly between machine states (2.6–2.8 %).

## 2. The MaxPool implementation and exact semantics

The model has exactly one MaxPool node (49 nodes: 20 Conv, 17 ReLU, 8 Add, 1 MaxPool, 1 ReduceMean, 1 Reshape, 1 Gemm).
Its attributes were read from the model by `convrt_maxpool_bench`:

| | |
|---|---|
| Input | `[1, 64, 112, 112]` NCHW FP32 (802,816 elements, the stem ReLU output) |
| Output | `[1, 64, 56, 56]` (200,704 elements) |
| Kernel / stride | 3x3 / 2x2 |
| Padding | 1 on all four sides |
| Dilation / ceil_mode | 1x1 / 0 (ceil_mode ≠ 0 is rejected as `Unsupported`) |
| Ownership | input and output are separate executor-owned intermediates; the output may not overlap the input (`Aliasing`); no in-place execution |

The original (`maxpool.cpp`, unchanged): for every plane, output row and column, scan the kernel in `(kh, kw)` order, skip
taps whose input position is outside the image (padding), and keep `best = v > best ? v : best`, starting from `-inf`.
Consequences, which every kernel must reproduce:

* NaN never compares greater, so NaN inputs are **ignored**; a window containing only NaN and/or padding yields `-inf`.
* For equal values the **first scanned wins**: +0 vs −0 is decided by scan order (MSVC compiles this select to `MAXSS`,
  which has exactly this behaviour; `>` and `>=` compile to the same code, so tests, not source reading, pin it).
* A window lying completely in the padding yields `-inf` (not 0).
* Dilation, any stride, any padding and any kernel size are supported (the loader/runtime limits are the existing ones).

## 3. Memory-access analysis

NCHW: `W` is the contiguous dimension; a plane is `H*W` contiguous floats (49 KiB for the input plane, 12.25 KiB for the
output plane); planes are independent.

The original visits each output `(oh, ow)` and, for its 3x3 window, reads nine inputs at `in[ih*W + iw]` with
`ih = oh*2 - 1 + kh`, `iw = ow*2 - 1 + kw`:

* Within a row the three reads are contiguous; consecutive rows of the window are `W` floats apart; the next output in the
  same row starts 2 floats further, so **neighbouring windows overlap by one column** (and vertically by one row). Every
  interior input element is therefore loaded about 2.2 times (1,784,896 valid tap loads for 802,816 elements).
* The reuse distance is tiny: a window row pair spans three input rows = 1.3 KiB, far inside L1, and an input plane
  (49 KiB) fits L2. Locality is therefore not the problem; the first touch of each line is the only possible miss.
* Output writes are contiguous and sequential (one store per output).
* What is wasteful in the original is **instruction work per tap**, not traffic: per tap it recomputes `ih*W + iw` (a
  multiply), tests `ih` and `iw` against both bounds (4 compares and branches), then loads, compares and selects.
  The bounds tests are only ever true on the first and last row/column of the output, and the row index test is
  invariant along an output row, yet both are evaluated for every tap, nine taps per output (the instruction counts were not measured; this is read from the source and the timing below).

The access pattern can be improved in two ways without touching numerics: (a) clip the window once per row/column instead of
testing every tap, and (b) turn the per-output nine-tap gather into passes over contiguous rows (row-wise accumulation).

**Limitation of this analysis.** It is based on the access pattern and on nominal bytes. No hardware counters (cache
misses, DRAM traffic) were available or used, so no claim is made about actual DRAM traffic or bandwidth.

## 4. Nominal traffic

Counting every tensor element once (cache re-reads inside the kernel are not counted):

| | elements | bytes |
|---|---:|---:|
| Read (input) | 802,816 | 3,211,264 (3.06 MiB) |
| Written (output) | 200,704 | 802,816 (0.77 MiB) |
| Total nominal | | 4,014,080 (3.83 MiB) |

"Effective nominal bandwidth" below is this total divided by the node time. It is a rate of useful data, not hardware
bandwidth: original 1.35 GB/s, optimised 9.7 GB/s, AVX2 13.6 GB/s (isolated, fast state). Time per output was 14.8 ns
(original), 2.07 ns (optimised), 1.47 ns (AVX2), and the same per-output cost held with 2, 8 and 64 channels (working sets
from 0.4 to 3.8 MiB), so the kernels are compute-bound, not memory-bound, on this machine.

## 5. Experiment 1: portable loop restructuring

Candidates live in `benchmarks/maxpool_bench.cpp` (the original is called through the real `maxpool()`); each was checked
bit-for-bit against the original before timing and measured interleaved, 800 rounds, fast state
(`phase10_maxpool_isolated.json`; median over rounds of original/candidate in the last column):

| Candidate | median ms | ns/output | paired speedup |
|---|---:|---:|---:|
| Original `maxpool()` | 2.975 | 14.8 | 1.00x |
| B: clip the window once per output (no per-tap bounds test) | 1.660 | 8.3 | 1.71x |
| C: row accumulation (output row is the accumulator, one pass per tap) | 0.917 | 4.6 | 3.16x |
| D: interior/border split, per-output loops | 1.272 | 6.3 | 2.22x |
| E: C with the three kw taps of an input row fused into one pass | 0.441 | 2.2 | 6.41x |
| **`maxpool_optimised` (E for kw = 2 and 3, C for other widths)** | **0.415** | **2.07** | **6.75x** |

Findings: removing per-tap bounds tests (B) helps 1.7x; the real gain is contiguous passes (C, 3.2x); fusing the taps so the
output row is loaded and stored once per input row (E) doubles that again. D (per-output loops with an interior fast path)
is slower than C, probably because its inner loops (three to nine iterations) are not unrolled or vectorised by the compiler (not verified in the object code). The runtime kernel is E generalised: fused passes for
kernel width 2 and 3, plain per-tap passes for any other width, any stride, dilation and padding; border columns use
tap-by-tap bounds tests; per output the taps are still visited in `(kh, kw)` order, which is why the results are identical.
No allocation, no workspace; the output row itself is the accumulator.

## 6. Experiment 2: AVX2

Pursued because the portable result left room per node. `maxpool_avx2.cpp` is its own translation unit compiled with
`/arch:AVX2` (the second such file; `gemm_avx2.cpp` is the first); the build has no global AVX2 flag. It includes only
`<immintrin.h>` and `<cstdint>`, has no FMA, no AVX-512 and no assembly. `maxpool_avx2()` calls `avx2_supported()` (the
existing CPUID AVX/OSXSAVE/XGETBV/AVX2 check) **before anything else** and returns `Unsupported` otherwise; the executor also
refuses `MaxPoolKernel::Avx2` at `create()` on such machines.

Design: eight adjacent output columns per block; all nine taps accumulate in one register in `(kh, kw)` order with
`best = _mm256_max_ps(value, best)`. Stride 1 loads directly; stride 2 loads 16 floats per tap and keeps the even lanes
(`vshufps` + `vpermpd`); other horizontal strides fall back to the portable kernel. The 16th float of a stride-2 load is
never used, so the last blocks load the second half with a mask and read nothing past the row; the last block overlaps the
previous one (recomputing identical values) instead of finishing with scalar code. Border columns use a clipped scalar loop.

An intermediate version finished each row with a scalar tail and was *slower than the portable kernel* (2.34 vs 1.49 ms in an
exploratory slow-state run that was not saved as a report): 8 of the 56 outputs of each row (14 %) went through the slow path. Removing the tail (masked load + overlapping block)
and the divisions of the row clipping made it 1.4x faster than the portable kernel in the fast state.

## 7. Numerical behaviour

MaxPool is a comparison, not a sum, so there is no rounding question; the question is which element is selected.
`VMAXPS(a, b)` returns `a > b ? a : b`, i.e. `b` when either operand is NaN and when both are zero. The scalar reference
computes `v > best ? v : best`; with `a = value`, `b = best` the two are the **same function for every input**: NaN values are
ignored, and on a ±0 tie the earlier one wins. Operand order matters: a mutation that swapped the operands
(`max(best, value)`) was detected by the tests (601 failures); a mutation that selected NaN was detected too (1,097
failures). Nothing about the semantics is traded for speed; the only restriction is the stride set of the AVX2 kernel.

## 8. Correctness tests

`tests/test_maxpool_opt.cpp` (new, 11,110 checks, 0 failures; the original `maxpool()` is the oracle, outputs compared by
bit pattern):

* hand-calculated cases (2x2 stride 2, 3x3 stride 2 padding 1, multiple channels and batch, dilation 2, all-negative);
* the official shape with random and ReLU-like data;
* 6,000 random configurations (4,782 valid): kernels 1–5, strides 1–4, padding 0–3 per side, dilation 1–3, batch and
  channels, widths up to 90 so the vector blocks, the overlapping block and the borders are all exercised;
* special values (1,500 cases): dense and sparse NaN, ±inf, ±0 mixtures, only-zeros-of-both-signs windows, all-NaN windows,
  windows completely in the padding (`-inf`); pinned expectations for each;
* memory safety: input between `+1e30` guard blocks (an out-of-bounds read would change a maximum), output between sentinel
  blocks (an out-of-bounds write would be seen), pointers offset by 0–3 floats, exact-size buffers (AddressSanitizer: clean);
* error paths with identical status code **and message** to the original: wrong output shape, window larger than the input,
  zero stride/kernel/dilation, negative padding, `ceil_mode`, wrong rank, null input/output, wrong count, partial and full
  overlap, an enormous shape; output untouched on every failure; unknown kernel; simulated no-AVX2 hardware.

`tests/test_executor.cpp`, new group "maxpool kernels": five full-network stacks (portable and AVX2 MaxPool combined with the
Blocked, AVX2 and optimised-im2col stacks) against the reference on seeds 0, 1 and 2 (all 49 tensors and the logits
bit-identical), Direct + optimised MaxPool in Release, all 10 real images (2 in Debug) bit-identical with top-1 agreement
with PyTorch, profiling, move semantics, rejected options, and the unsupported-AVX2 paths. Existing groups still cover
Direct, Phase 7 Blocked, Phase 8 AVX2 and Phase 9 im2col.

## 9. Isolated results

See section 5 and `benchmarks/results/phase10_maxpool_isolated.json` (all candidates; mean, median, min, P90, P95, stddev,
ns per output, nominal GB/s, paired speedup, samples). Fast state, warm cache (the 3.8 MiB working set is re-read every call):

| Kernel | median | mean | min | P90 | stddev | paired speedup |
|---|---:|---:|---:|---:|---:|---:|
| Original | 2.975 ms | 3.479 | 2.592 | 4.969 | 0.986 | 1.00x |
| Optimised (portable) | 0.415 ms | 0.507 | 0.400 | 0.712 | 0.168 | 6.75x |
| AVX2 | 0.295 ms | 0.372 | 0.250 | 0.551 | 0.161 | 9.70x |

Per-node profiles inside the executor (`phase10_avx2_maxpool_{reference,optimised,avx2}.json`, AVX2 GEMM + optimised im2col,
slow state, not interleaved): MaxPool node 11.66 / 1.69 / 1.47 ms = 2.80 % / 0.40 % / 0.34 % of the profiled run;
effective nominal bandwidth 0.34 / 2.37 / 2.73 GB/s. Absolute numbers in those reports are about 4x the fast-state ones.
Isolated and per-node times differ (the node reads a ReLU output from the preceding node, state differs); neither is an
end-to-end number.

## 10. End-to-end results

`convrt_interleaved_bench --phase10`, AVX2 GEMM + optimised im2col, one input, 300 rounds, every round runs the three
configurations once in rotating order, output checksum identical for all three; analysis with `benchmarks/analyze_interleaved.py`
(bootstrap 95 % CI of the paired median). All 300 rounds were in the fast state (`phase10_interleaved_endtoend.json`,
profiling off):

| Configuration | median ms | mean | P95 | min | stddev | paired speedup (95 % CI) |
|---|---:|---:|---:|---:|---:|---|
| Phase 9 stack, original MaxPool | 109.5 | 112.5 | 129.9 | 99.6 | 10.6 | 1.000x |
| + optimised MaxPool | 105.8 | 109.2 | 130.4 | 96.0 | 10.3 | **1.032x** (1.022–1.041) |
| + AVX2 MaxPool | 107.0 | 110.0 | 126.9 | 97.4 | 14.3 | 1.032x (1.019–1.038) |

Throughput at the medians: 9.13 / 9.45 / 9.35 inferences/s. A second run with per-node timing enabled in all executors
(`phase10_interleaved_nodetimes.json`) measured the MaxPool node inside the same rounds. Over **all 300 rounds**: node speedup
6.40x [6.22, 6.96] (optimised) and 7.64x (AVX2); end to end **1.029x [1.023, 1.036]** and 1.027x [1.020, 1.034]. (The first 70 rounds
of that run were in the slow state and the machine then switched; an earlier analysis kept only the 230 fast rounds, chosen by the
baseline time, which gave 1.035x / 1.029x. That rule is asymmetric and is superseded; see [PHASE10_AUDIT.md](PHASE10_AUDIT.md).)
**The node speedup (6–7.5x) is not the end-to-end speedup (about 1.03x).** AVX2 over the portable kernel: 0.07 ms per run,
0.07 % of the run; paired end-to-end 0.997x, i.e. no difference.

## 11. Amdahl's law

With the measured share `f` = 2.75 % (median over all 300 node-times rounds): `S_max = 1 / (1 - f) = 1.0283` if MaxPool took zero
time. The time actually saved inside the same rounds predicts 1.0240 (portable) and 1.0245 (AVX2). The measured end-to-end estimates
are 1.0317 [1.022, 1.042] (first run) and 1.0286 [1.023, 1.036] (second run). The first is 0.0034 above the bound, which is 0.7
standard errors (SE of the median about 0.005): both the bound and the prediction lie inside its confidence interval, so the data
cannot separate them, and no kernel can beat the bound by its own work. A second-order effect (cache behaviour of neighbouring
nodes) is possible but unmeasured and not needed. See [PHASE10_AUDIT.md](PHASE10_AUDIT.md). **The defensible claim is "about 2–3 %,
at most 2.8 % from MaxPool's own time".** The improvement is real and detectable only because of 300 paired rounds; a single pair of
runs (run-to-run stddev about 10 % of the mean) could not show it.

## 12. Memory overhead

None. No workspace, no extra intermediates, no allocation in `run()` (`storage_bytes()` and `workspace_bytes()` are equal for
all kernels, checked in the tests). The portable kernel uses the output row as the accumulator; the AVX2 kernel only
registers. The executor stores one `MaxPoolKernel` value and carries it through moves (the moved-from executor resets to
`Reference`). Profiling-disabled behaviour is unchanged.

## 13. Limitations

* Only one MaxPool shape exists in the model; the kernels are tested on many others but tuned (and measured) on the official one.
* AVX2 vectorises horizontal strides 1 and 2 only; other strides use the portable kernel inside `maxpool_avx2`.
* The power-state behaviour of the laptop (fast about 110 ms, slow about 420 ms) makes absolute times incomparable across
  runs; per-node profile reports were captured in the slow state. Only paired ratios and within-run shares are used.
* No hardware counters: nothing is claimed about cache misses or DRAM traffic. The statement that the kernels are compute-bound
  rests on the constant per-output cost across working-set sizes.
* The reference's ±0 tie behaviour is what MSVC generates for the source (`MAXSS`); another compiler could in principle
  differ, but the tests compare against the compiled reference.
* Isolated numbers use a warm cache and synthetic ReLU-like data (seed 7).

## 14. Recommendation

1. Keep `MaxPoolKernel::Optimised` available (`--maxpool optimised`); it is small, portable, allocation-free, bit-identical
   and gives about 2–3 % end to end. Do **not** change the default without review; the reference stays the default.
2. Do **not** adopt the AVX2 MaxPool: +0.07 % end to end for a second `/arch:AVX2` file. It is retained, tested and explicit
   opt-in only; deleting `maxpool_avx2.cpp/.h`, its CMake lines, the `Avx2` enumerator and its tests is a clean removal if
   preferred.
3. MaxPool, ReLU (1.0 %) and Add (0.5 %) together are now below 2 % of the run. The remaining time is Conv: GEMM about 86 %
   and im2col about 10 % of the run before Phase 9's improvement. The most valuable next target is the **GEMM** (a larger
   register tile for AVX2, which Phase 8 found 10 % faster at 6x16) or **fusing im2col into the GEMM** to remove the
   7.2 MB matrix writes. Neither belongs in this phase.

## Reproducing

```
cmake --preset release && cmake --build --preset release
build/release/convrt_maxpool_bench.exe --rounds 800 --output benchmarks/results/phase10_maxpool_isolated.json
build/release/convrt_interleaved_bench.exe --phase10 --rounds 300 --output benchmarks/results/phase10_interleaved_endtoend.json
build/release/convrt_interleaved_bench.exe --phase10 --node-times --rounds 300 --output benchmarks/results/phase10_interleaved_nodetimes.json
python benchmarks/analyze_interleaved.py benchmarks/results/phase10_interleaved_nodetimes.json --fast-below 200
build/release/convrt_benchmark.exe --conv im2col --gemm avx2 --im2col optimised --maxpool optimised --profile-iterations 15 --output report.json
```
