# Phase 7: cache-blocked scalar GEMM

Phase 7 asks which changes to the im2col GEMM actually help, one change at a time. Everything is plain C++17 compiled with the
unchanged MSVC Release flags (`/O2 /Ob2 /DNDEBUG`): no intrinsics, inline assembly, `/arch` flag, OpenMP, BLAS or threads.
Any SIMD in the results is MSVC's own auto-vectorizer (SSE2 baseline), not hand-written code. The `.cvrt` format, loader,
converter, direct convolution and the Phase 6 GEMM (`gemm_bias_rowmajor`) are untouched. Defaults are unchanged: the
executor still uses the Direct convolution, and with Im2Col it still uses the Phase 6 row-axpy GEMM.

## Summary of results (Release, this machine, see the caveat below)

| Change | GEMM-only, whole network | End-to-end, paired | Verdict |
|---|---:|---:|---|
| Loop orders m-p-k, k-m-p, k unrolled x4 | 0.24x, 0.46x, 0.69x of reference | not run end to end | all slower: keep m-k-p |
| Cache blocking, streaming kernel (best: bm 4, bn 1024, bk 64) | about 1.13-1.2x | 1.19-1.20x | modest gain |
| Cache blocking + 3x16 register tile (bm 3, bn 128, bk 512, nr 16) | 1.32-1.38x | **1.36x, 1.41x** | **kept as `Blocked`** |
| Same, bm 4 (accumulators spill to the stack) | 1.24-1.29x | 1.28x, 1.32x | worse than bm 3 |
| Weight packing on top of the above | 0.98-1.01x of unpacked | 1.01x, 1.02x of unpacked | no repeatable benefit, +42.8 MiB: **experimental only** |

Output is bit-identical to the Phase 6 GEMM in every case (max and mean absolute difference 0, checksum `11c53993c07f8605`
unchanged). Interleaved timings are in `benchmarks/results/phase7_*.json|csv`.

**Measurement caveat.** The test machine is a laptop (i7-1255U, hybrid P/E cores) running on battery with the Balanced power plan.
Its speed switches between a slow (about 0.8 s per inference) and a fast (about 0.2-0.3 s) state, sometimes inside one process.
That is also why the Direct backend's time differed between sessions in Phases 5-6. Pinning the process to one logical processor did not
remove the effect. Only ratios of runs taken seconds apart are meaningful, so every comparison below is interleaved
(candidates alternate per call or per inference) and reported as a median of paired ratios, and absolute milliseconds should not be compared with
the Phase 5/6 reports. I did not change the power plan.

## Baseline

`gemm_bias_rowmajor` computes `Y[M][P] = B[M][K] * A[K][P] + bias` with M = Cout, K = Cin*Kh*Kw, P = Hout*Wout, in the order
m, k, p ("row axpy"): for each output row, zero it, then for each k add `B[m][k] * A[k][:]`, finally add `bias[m]`. The inner loop is
contiguous in A and Y and MSVC vectorizes it. Per output element the sum is accumulated in increasing k from `0.0f`, bias last.

Every ResNet-18 convolution is one of 11 distinct GEMM shapes (20 nodes): stem 64x147x12544; layer1 64x576x3136 (4 nodes);
layer2 128x576x784, 128x64x784, 128x1152x784 (3 nodes); layer3 256x1152x196, 256x128x196, 256x2304x196 (3 nodes);
layer4 512x2304x49, 512x256x49, 512x4608x49 (3 nodes). A is up to 1.8M floats (7 MB), larger than a P-core's L2, and the baseline
streams all of it once per output row.

## Experiment 1: loop order

`convrt_gemm_bench --experiment loops` runs the 11 shapes with deterministic random data, 5 interleaved rounds, medians.
"Network" is the sum over the 20 Conv nodes of each shape's median time. (`phase7_loop_orders.csv`)

| Order | Network GEMM time | vs reference | max abs diff | Vectorized by MSVC? |
|---|---:|---:|---:|---|
| m-k-p (Phase 6) | 386 ms | 1.00x | 0 | yes, inner p loop |
| m-p-k (dot product per element) | 1592 ms | 0.24x | 0 | no: a float reduction, MSVC may not reassociate without `/fp:fast`; A is read with stride P |
| k-m-p (k outermost) | 833 ms | 0.46x | 0 | yes, but Y (M x P) is re-read and rewritten for every k |
| m-k-p with k unrolled x4 (same addition order) | 557 ms | 0.69x | 0 | yes |

All four are bit-identical because each keeps the per-element order. None beats the reference, so the reference order is the
starting point for blocking. (Absolute times in this table come from a faster machine state than the tile-search tables.)
I did not run the loop-order candidates end to end: none was faster at the GEMM level, and they exist only in the benchmark tool.

## Experiment 2: cache blocking

`src/runtime/operators/gemm_blocked.{h,cpp}`, `GemmBackend::Blocked`. Tiles are `GemmTiles{bm, bn, bk, nr}`:

```
for p0 in steps of BN             zero the Y column slab Y[:, p0:p0+BN)
  for k0 in steps of BK             the A tile A[k0:k0+BK, p0:p0+BN) is reused by every row group below
    for m0 in steps of BM           rows m0..m0+BM-1 (the last group is smaller when M % BM != 0)
      Y[rows, slab] += B[rows, k0:k0+BK) * A[k0:k0+BK, slab)
  add bias to the slab
```

Two kernels execute the innermost part, selected by `nr`:

* `nr = 0` **streaming**: for each k, `bm` rows of Y are updated in memory (inner loop over the slab).
* `nr = 8 or 16` **register tile**: a `bm x nr` accumulator tile is loaded from Y, updated for all k of the block, and stored back
  once. Columns left over after the last full `nr` block go through the streaming kernel.

**Numerics.** Y is accumulated in the output itself, k blocks run in increasing order and k increases inside a block, and a register
tile starts from the Y values it will continue. So every element sees exactly the Phase 6 sequence of FP32 operations: result
bit-identical, no tolerance needed. (Tolerances in the tests are not loosened: comparisons are `memcmp`.) Edge handling: partial row groups
use a kernel of the smaller height; partial column blocks fall back to the streaming kernel; nothing reads or writes beyond M, K or P.

**No hidden allocation and no extra workspace.** The Y slab is the output and the accumulators are a fixed-size local array, so
`Blocked` needs only the existing im2col workspace. Tile sizes are validated (bm 1..8, bn and bk 1..2^20, nr in {0, 8, 16}); the
matrix-size checks are the same overflow-safe ones as Phase 6; the output may not overlap A, B or bias.

### Tile-size search

Four passes, all interleaved, all outputs bit-identical (CSV files: `phase7_tile_search_stream.csv`, `phase7_tile_search_regtile.csv`,
`phase7_tile_refine.csv`, `phase7_finalists.csv`). The reference took 700-800 ms for the network in these runs, so ratios, not milliseconds, matter.

1. Streaming kernel, bm {2,4,6,8} x bn {32,64,128,256} x bk {16,32,64} (48 configs, 5 rounds): bn = 32 is 20-25% *slower* than the reference; bn 64 is
   about equal (0.95-1.05x); bn 128-256 gives 1.1-1.2x. bm and bk hardly matter: each row is still streamed separately.
2. Register tile, bm {2,4} x nr {8,16} x bn {64,128,256} x bk {32,64,128} (36 configs): best about 1.4x (bm 4, nr 16, bk 128).
3. Refinement (streaming bn up to 2048; register tile bm {3,4,6,8}, bk up to 512): bm = 3 with nr = 16 leads, and larger bk helps.
4. Finalists, 11 rounds, repeated twice (and once more in the packing run): bm 3 nr 16 at bk 256-512 and bn 64-256 gives 1.32-1.38x
   across all runs, a plateau within noise. I took **bm 3, bn 128, bk 512, nr 16** (the library default).

**Why bm = 3.** The assembly (`/FAs`) of `regtile<3,16>` keeps all 12 accumulator vectors (3 rows x 4 SSE registers) in `xmm`
registers: zero stack references to `acc`. `regtile<4,16>` needs 16 accumulator registers plus temporaries, so MSVC spills the
accumulators (14 stack references to `acc`), and `regtile<6,16>` spills more (53). The 4x16 tile measured 1.24-1.29x against 1.32-1.38x for 3x16. This is
what a register file of 16 xmm registers predicts; I have not measured spill cost separately from the other differences.
The cost of bm = 3 is that Cout (64, 128, 256, 512) is not a multiple of 3, so one smaller group (1 or 2 rows) per slab-block runs at lower efficiency.

**Working sets** (floats are 4 bytes). One 3x16 micro-tile touches 3 B-row segments of bk = 512 floats (6 KiB), 512 A-row segments of 16 floats
(512 cache lines = 32 KiB), and 48 accumulator floats: about 38 KiB, below a P-core's 48 KiB L1D but not by a wide margin, and above an E-core's 32 KiB. The whole A tile is
bk x bn = 512 x 128 x 4 = 256 KiB, reused by every row group, and the Y slab is M x bn x 4 = 256 KiB for Cout = 512 (32 KiB for Cout = 64).
Together roughly 0.5 MiB, below the 1.25 MiB L2 of a P-core. These are the nominal figures for this CPU; I did not measure cache hit rates, so I claim only that
the numbers are consistent with the tile choice, not that they prove it. The flat plateau in bn and bk says the exact values are not critical.
For layer4, P = 49 is smaller than bn: there is a single column slab and the gain comes from reuse across row groups and k blocks.

## Experiment 3: weight packing

`GemmBackend::PackedBlocked`. Weights are copied once, in `Executor::create()`, into panels of `bm` rows: `packed[(q*K + k)*bm + i] = B[q*bm + i][k]`,
rows past M zero-filled. The executor owns the copy (one vector, per-node offsets); the model's weights are unchanged and the unpacked backends allocate nothing.
The packed and unpacked backends share the loop nest and kernels and differ only in how B is addressed, so the comparison isolates the layout.

| Measure | Value |
|---|---|
| Extra memory | 44,834,712 bytes = 42.76 MiB (the Conv weights again, padded to whole panels; the model's weights are 46,738,880 bytes) |
| Packing time | 11.8-30 ms in `create()` (included in "executor create": 15 ms vs 62 ms) |
| GEMM-only vs unpacked (4 tile sets x 2 runs) | 0.98-1.01x |
| End-to-end paired vs unpacked | 1.018x (30 rounds), 1.011x (40 rounds) |

B is the small operand (a bm x bk panel, 6 KiB), already read in order along k, so a contiguous layout buys little; the large operand A is produced fresh by
im2col on every inference and is not a weight. Packing did not give a repeatable improvement beyond about 1%, which is inside the run-to-run spread, for 42.8 MiB, so **it stays an
explicitly selectable experimental backend (`--gemm packed`), not the default and not recommended**. A would only pay off with a microkernel that
streams B at a stride the unpacked layout cannot provide, which is later work.

## Workspace and ownership

| Component | Size | Owner | Allocated |
|---|---:|---|---|
| Intermediate tensors | 22,986,656 B (unchanged) | Executor | `create()` |
| im2col workspace | 7,375,872 B (max K*P over the 20 Conv nodes, shared) | Executor | `create()` |
| Blocked GEMM extra workspace | 0 | - | - |
| Packed weights (`PackedBlocked` only) | 44,834,712 B | Executor | `create()` |

Total managed memory (weights 46,738,880 + intermediates 22,986,656 + im2col workspace 7,375,872): 77,101,408 B for Blocked and RowAxpy; 121,936,120 B with packed weights. `run()` allocates nothing in any mode.
Moving an Executor moves the packed buffer (its address is unchanged) and leaves the source empty.

## Compiler observations (MSVC, `/O2 /Qvec-report:2`, no `/arch`)

* Streaming kernel `stream<MR>`: the inner column loop `yr[j] += bi * ar[j]` is vectorized (info C5001); the loop over k (reason 1106, outer loop) and the loop over rows are not (outer loops).
* Register-tile kernel: the accumulate loop `acc[i][j] += bv[i] * ar[j]` is vectorized. The loops that copy `acc` from and to Y (reason 1200, loop-carried dependence assumed) and the tiny `bv` gather loop (reason 1303, too few iterations) are not;
  they run once per k block or are three scalar loads. Reason codes per Microsoft's vectorizer message table.
* Object code of `gemm_blocked.cpp`: 272 `mulps` and 277 `addps` (SSE, 128-bit), 0 `ymm`/VEX instructions, 0 FMA. This is compiler-generated SSE2, not hand-written SIMD.
* Vectorizing does not change results: each lane performs the same IEEE single-precision operation in the same order, which the bit-identity tests confirm. Without `/fp:fast` MSVC cannot reorder
  the float reduction, which is why the dot-product order (m-p-k) stays scalar.
* `__restrict` (an MSVC keyword, not an architecture option) is used on the pointer parameters and locals of the kernels to state that Y and A do not alias; the public functions enforce this with overlap checks.

## Tests

* `tests/test_gemm_blocked.cpp` (42,016 checks): hand-calculated matrices for 14 tile sets; panel layout; 14 tile sets x 7 M x 5 K x 7 P shapes (smaller than, equal to and not divisible by the tiles; bit-identical to row axpy with guard words around Y, repeated use);
  all 11 ResNet-18 GEMM shapes with 4 tile sets; null, zero, huge and overflowing dimensions, invalid tiles, partial and full overlap, wrong packed sizes, output untouched on failure;
  `conv_im2col` with a GEMM selection against the 7-argument overload on ResNet-style layers and 150 random configurations (batch, stride, padding, dilation); NaN/Inf activations.
  A deliberate k-bound mutation of the kernel was caught (7,524 failures) and then reverted.
* `tests/test_executor.cpp`, new group "gemm backends": Blocked, Packed, odd tiles (5,100,37,8), streaming tiles against the reference Im2Col on seeds 0-2 (all 49 intermediate tensors bit-identical, so non-Conv operators are unchanged), Direct on seed 0 in Release,
  stages and logits against PyTorch, 10 real images (top-1 10/10), stable workspace and packed pointers, input/workspace aliasing, profiling, move semantics, and rejected option combinations.
* `tests/test_benchmark_support.cpp`: `--gemm` and `--tile` parsing.

## Benchmark tools

* `convrt_benchmark --conv im2col --gemm rowaxpy|blocked|packed [--tile BM,BN,BK,NR]` records the GEMM backend, tiles, packing, im2col workspace, extra GEMM workspace, packed bytes and packing time in the JSON.
* `convrt_gemm_bench --experiment loops|tiles|regtile|refine|finalists|packing [--rounds N] [--csv-dir DIR]`: GEMM-only experiments above.
* `convrt_interleaved_bench --rounds N`: paired end-to-end comparison of several backends in one process.
None of these runs under CTest.

## Limitations and next steps

* Measurements come from one battery-powered hybrid-core laptop in two power states; ratios between interleaved runs repeated (1.36-1.41x) but ranges across single rounds were wide (0.4x to 4x when the machine changed state mid-pair).
* End-to-end gain (about 1.4x over the Phase 6 im2col backend, which was itself 11-13x faster than Direct in the Phase 6 first session) is far smaller than the potential of an AVX2/FMA microkernel; this phase deliberately stops short of it.
* The Cout remainder with bm = 3 costs some efficiency; MSVC's register allocation limits the tile to 12 accumulators. A hand-written kernel could use 6x16 on 16 ymm registers.
* The `im2col` step (writing K*P floats per node) was not optimized and is now a larger share of Conv time.
* Loop order inside the blocked nest (p0, k0, m) was fixed after reasoning about reuse; the (m0, p0, k0) alternative was not measured.
