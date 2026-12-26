# Phase 6: im2col + scalar GEMM convolution

Phase 6 adds an alternative convolution backend and measures it. The direct convolution (`conv()`) is unchanged, stays the
default, and remains the correctness reference. Nothing else in the runtime, the `.cvrt` format, the converter or the loader changed.

## Direct convolution (baseline)

Seven nested loops per output element, summing `x * w` in (ci, kh, kw) order from `0.0f`, skipping padded coordinates, then
adding the bias. Per element it re-derives input coordinates and branches on padding, and the inner loop reads the input with
a large stride, so the compiler cannot vectorize it.

## im2col

For batch element `n`, `im2col()` (`src/runtime/operators/conv_im2col.{h,cpp}`) writes a row-major matrix `A[K][P]`:

* `K = Cin*Kh*Kw`, row `k = (ci*Kh + kh)*Kw + kw` (the same flattening as the weight tensor);
* `P = Hout*Wout`, column `p = oh*Wout + ow`;
* `A[k][p] = x[n][ci][oh*sh - pad_top + kh*dil_h][ow*sw - pad_left + kw*dil_w]`, or `0` for padded coordinates.

Strides, padding (all four sides) and dilation are independent per axis. The kernel is not flipped (ONNX cross-correlation).
Padded rows are `memset`; reads outside the input never happen. The caller supplies the buffer, its size must be exactly `K*P`,
it must not overlap the input, and nothing is allocated or written on failure.

The weights `[Cout,Cin,Kh,Kw]` are already the row-major matrix `B[Cout][K]`, and `Y[Cout][P]` is exactly the NCHW slice of
the output, so no repacking or output remapping is needed.

## Scalar GEMM

`gemm_bias_rowmajor()`: for each output row `m`: zero the row; for `k` ascending: `Y[m][:] += B[m][k] * A[k][:]`; finally
`Y[m][:] += bias[m]`. FP32 accumulation, no BLAS, no intrinsics, no blocking or packing, no threads.

**Loop order.** The `m, k, p` ("row axpy") order streams one row of `A` and one row of `Y` contiguously. The alternative
`m, p, k` (dot product per output) reads `A` with stride `P`. Measured on this machine at the five ResNet-18 GEMM shapes
(best of 3, scratch program, not part of the project):

| Layer shape (M x K x P) | row axpy | dot order | dot / axpy |
|---|---:|---:|---:|
| conv1 64 x 147 x 12544 | 16.1 ms | 63.5 ms | 3.9x |
| layer1 64 x 576 x 3136 | 14.4 ms | 86.6 ms | 6.0x |
| layer2 128 x 1152 x 784 | 10.3 ms | 55.8 ms | 5.4x |
| layer3 256 x 2304 x 196 | 11.1 ms | 54.0 ms | 4.9x |
| layer4 512 x 4608 x 49 | 13.8 ms | 53.4 ms | 3.9x |

Both give identical bits, so the faster order was kept.

## Numerical behaviour

Each output element accumulates its products in the same k order as the direct loops, starting from `0.0f`, and the bias is added
last, so the im2col path is **bit-identical** to the direct path whenever the inputs are finite. The only difference is that
padded positions contribute `w * 0.0f = +-0` instead of being skipped, which cannot change a finite sum; a non-finite weight
multiplied by a padded zero would give NaN where the direct path skips it. Measured: 481 random valid configurations, all
logits and all 49 intermediate tensors for three synthetic seeds, and the real images all match bit for bit (max abs
difference 0), and the PyTorch errors are the same as the direct backend's, so no tolerance was changed.

## Workspace

One `std::vector<float>` per executor, allocated in `Executor::create()` for the Im2Col backend only: the largest `K*P` over all
Conv nodes (checked against overflow and the element limit). Nodes run sequentially, so every Conv reuses it, and `run()` never
allocates. For the official ResNet-18 that is conv1's matrix, 147 x 12544 = 1,843,968 floats = **7,375,872 bytes** (7.03 MiB);
the 3x3 layer1 convolutions need 576 x 3136 = 1,806,336. The workspace is separate from `storage_bytes()` and exposed as
`workspace_bytes()`; the direct backend has none. Batches are processed one element at a time, so the workspace does not grow
with the batch size.

## Executor integration

`ExecutorOptions{ConvBackend conv}` is an optional third argument of `Executor::create()` (default Direct, so existing callers
are unaffected). `execute_node` calls `conv_im2col` or `conv` for Conv nodes; everything else, including Reshape aliasing,
ownership, errors and per-node profiling, is the same code path, so profiled node times include the selected backend. An input
that overlaps the workspace is rejected like one that overlaps any other executor buffer. `conv()` and `conv_im2col()` share
one validation routine (`detail::conv_validate`), so they accept and reject exactly the same inputs.

## Benchmark methodology

`convrt_benchmark --conv direct|im2col`, Release, same model, seed 0 input, 2 warm-up + 10 measured runs x 3 repetitions, 3
profiled runs per repetition. To expose machine drift the four runs were done back to back as direct, im2col, direct, im2col.
Output checksums were identical across all four runs (`11c53993c07f8605`). Reports: `benchmarks/results/phase6_direct.json`,
`phase6_im2col.json` (first pair) and `*_repeat.json` (second pair). `python benchmarks/compare_reports.py <a> <b>` prints the
table. The Phase 5 baseline report is unchanged.

## Results (Release, i7-1255U, first pair)

| Metric | Direct | im2col | Change |
|---|---:|---:|---:|
| Mean latency | 3502.2 ms | 304.9 ms | 11.49x speedup |
| Median latency | 3504.5 ms | 296.4 ms | 11.82x speedup |
| Minimum latency | 3260.6 ms | 263.1 ms | 12.39x speedup |
| P95 latency | 3741.0 ms | 428.0 ms | 8.74x speedup |
| Standard deviation | 147.9 ms | 45.2 ms | |
| Throughput | 0.286 /s | 3.280 /s | 11.49x |
| Total Conv time (profiled) | 3552.8 ms | 282.2 ms | 12.59x speedup |
| Workspace bytes | 0 | 7,375,872 | |

Second pair: mean 3794.4 vs 295.8 ms (12.83x), median 3752.2 vs 280.4 ms (13.38x), P95 4005.7 vs 356.7 ms (11.23x). The
direct runs drifted by about 8% between pairs, so the speedup is roughly 11x to 13x, not a precise figure. Per-node: direct Conv
nodes take 114 to 239 ms each; im2col nodes take 0.8 to 23 ms each (the 1x1 downsample convolutions 0.8 ms).

After the change Conv is still 97.9% of the time (282 of about 288 profiled ms); MaxPool is 3.2 ms (1.1%).

## Where the speedup comes from: SIMD attribution

**Source.** The project contains no SIMD intrinsics or architecture-specific instructions in any kernel: a search for
`immintrin`, `_mm_`, `__m128`, `__m256`, inline assembly and `#pragma loop/omp` finds nothing (the only `<intrin.h>`
user is `src/platform/env_probe.cpp`, which reads CPUID strings). No `/arch` flag, `/openmp` or `/fp:fast` is used.

**Compiler.** MSVC `/O2` at its default x64 baseline (SSE2) *does* generate packed SIMD code for the GEMM loops.
`/Qvec-report:2` reports "loop vectorized" for the row-axpy and bias loops of `gemm_bias_rowmajor`, and the Release object file
contains packed `mulps`/`addps` on `xmm` registers (no `ymm`/VEX). The direct `conv.cpp` object has no packed arithmetic
(only scalar `mulss`/`addss`). Vectorizing across `p` keeps each element's own accumulation order, so the bits do not change.

**Controlled experiment.** A scratch copy of `conv_im2col.cpp` (not in the project) with `#pragma loop(no_vector)` in front of
the three GEMM loops, built with the same flags as the Release build (`/O2 /Ob2 /DNDEBUG /MD`) and the same everything else.
Its disassembly has no `mulps` (the multiply-accumulate loop is scalar); two `addps` remain from MSVC's block (SLP) vectorizer
in the bias pass, which is a tiny fraction of the work. Output checksums are identical to the vectorized build.
Interleaved runs of the two scratch executables (im2col backend; 3 repetitions x 10 runs, 2 warm-up):

| Round | auto-vectorized mean | `no_vector` mean | slowdown |
|---|---:|---:|---:|
| 1 | 501 ms | 1034 ms | 2.06x |
| 2 | 483 ms | 1031 ms | 2.13x |
| 3 | 483 ms | 1144 ms | 2.37x |

A second interleaved set (also direct, 2 repetitions x 5 runs) gave auto-vectorized 440 and 377 ms, `no_vector` 1039 and 990
ms (2.36x, 2.63x slower), and direct 9431 and 9233 ms in the same session. Reports: `benchmarks/results/phase6b_*.json`.

**Conclusion.** Auto-vectorization is a material part of the gain: it is worth about 2.0 to 2.6x on the whole network. The rest
comes from the restructuring itself: even with the multiply-accumulate loop forced scalar, im2col + GEMM was roughly 9x faster
than direct in the same session (9.2 s vs about 1.0 s). So the speedup is the product of a layout effect (contiguous, branch-free
inner loop) and compiler vectorization; in the second session 21 to 24x total is about 9x x 2.4x. A caution on the absolute numbers:
the later sessions ran on a slower machine state (the direct backend took 9.1 to 9.4 s, against 3.5 s in the first session, with the
unchanged project binary), so the headline ratio is not stable: it was 11 to 13x in the first session and 21 to 24x later,
because the backends did not slow down equally. Only same-session, interleaved ratios should be compared. The vectorization
depends on the compiler's default code generation and will differ with other compilers or flags.

## Finite weights and bit-identity

Bit-identity to the direct backend holds when weights and biases are finite. The loader does **not** check this: the
format only says an *optional* loader mode may reject NaN/Inf, and none exists (`LoadOptions` has no such option; only the
preprocessing constants are checked for finiteness). A non-finite weight on a tap that only ever sees padding gives a finite
result in the direct loops (padded taps are skipped) but `Inf * 0 = NaN` in im2col; this is pinned by a test
(`non-finite values` in `test_im2col`). Non-finite *inputs* behave identically in both backends. The official model's 11.7 million
weights and biases are all finite (checked by `test_executor`). Format validation was not changed.

## Limitations and next steps

* The 12x is on one machine, one model, batch 1, with about 6% run-to-run noise (laptop CPU, no pinning).
* 7 MiB of workspace and a full copy of the input patches per convolution; the im2col pass itself is scalar and unblocked.
* Remaining headroom: cache blocking and register tiling of the GEMM, packed weights, explicit AVX2/FMA kernels (not allowed
  in this phase), fusing im2col into the GEMM (implicit GEMM), bias+ReLU fusion, multithreading over output rows.
* Only the official ResNet-18 shapes and random small configurations were exercised, not very large convolutions.
* AddressSanitizer (scratch build, `/O2`): `test_im2col`, `test_operators`, `test_executor` (covers both backends), and the benchmark with
  `--conv direct` and `--conv im2col` ran with no sanitizer errors.
