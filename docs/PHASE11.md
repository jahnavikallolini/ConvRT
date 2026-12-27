# Phase 11 - fused im2col + blocked GEMM

Phase 11 adds one explicitly selectable convolution backend, `ConvBackend::FusedIm2ColGemm` (`--conv fused`). It never builds the whole
`K x P` im2col matrix. It builds one small `kn x np` panel of it at a time and feeds that panel straight into the blocked GEMM. Every other
backend, every default, the `.cvrt` format, the converter, loader and graph are unchanged. Nothing selects the fused backend automatically.

## 1. Pipeline

Original (Phases 6-9), per Conv node and batch element:

```
x [Cin,H,W] --im2col--> A [K,P]  (K*P floats, written once, read by the GEMM)  --blocked/AVX2 GEMM--> Y [Cout,P] (+ bias)
```

Fused (Phase 11):

```
for p0 in 0..P step BN                     (spatial slab of Y)
    zero Y[:, p0:p0+np]
    for k0 in 0..K step BK                 (reduction block)
        build panel Ap = A[k0:k0+kn, p0:p0+np]     <- once per (p0,k0)
        for every group of BM output channels:     <- Ap reused Cout/BM times
            Y[m, p0:p0+np] += W[m, k0:k0+kn] * Ap
    Y[:, p0:p0+np] += bias                 (added once, at the end, per slab)
```

`np = min(BN, P - p0)`, `kn = min(BK, K - k0)`.

## 2. Panel layout and generator

A panel is dense row-major `[kn][np]` with leading dimension `np` (row `kk`, column `j` is `A[k0+kk][p0+j]`). It occupies exactly
`kn*np` floats; one workspace of `min(BK,K) * min(BN,P)` floats serves every panel of every Conv node.

`im2col_panel()` (public, validated) / `panel_raw()` (internal) produce it with the Phase 9 indexing strategy: `(ci,kh,kw)` is decoded once
for `k0` and advanced incrementally; for each panel row the valid output-column range `[lo,hi)` is computed once, and each run inside one
output row becomes `memset(0)` (padding) + `memcpy` (stride 1) or a strided copy + `memset`. Source pointers are formed only for
non-empty valid runs. The full-matrix `im2col()` and `im2col_optimised()` are unchanged and are the oracles in the tests.

## 3. Accumulation order and numerics

Each output element is the same chain as in Phases 7/8: start from `0.0f`, add `w[k]*a[k]` for ascending `k`, add the bias last. `BN`, `BK`,
`BM` and `NR` only choose which elements are worked on together; no k-chain is ever split or reordered. The panel values equal
the corresponding `im2col()` values exactly, so the result is **bit-identical** to Blocked/Packed/AVX2 and to Direct for finite inputs
(non-finite inputs propagate identically as well - tested). No FMA, no reassociation, FP32 only. The difference is zero, not "small".

## 4. AVX2 integration

`avx2::gemm_panel_accumulate()` (in `gemm_avx2.cpp`, the same file already built with `/arch:AVX2`) loops row groups and calls the existing
`dispatch_group` micro-kernel with `k` range `[0,kn)` over the panel. No new kernel. The portable path is `gemm_panel_accumulate()` in
`gemm_blocked.cpp` (reusing the Phase 7 `group()`), which also handles packed weights (`k0*bm` offset into the packed layout). `/arch:AVX2`
still applies to exactly two translation units (`gemm_avx2.cpp`, `maxpool_avx2.cpp`); `conv_fused.cpp` has no ymm/zmm/FMA (object scan).
The existing runtime CPU+OS check applies: an AVX2 fused executor refuses to be created (and to run, if hardware support is simulated away)
with `Unsupported`, before any write. RowAxpy is rejected (`InvalidParameter`): it streams whole rows and has no panel form.

## 5. Workspace

`Executor::create()` allocates one `std::vector<float>` of `fused_workspace_floats` = max over Conv nodes of `min(BK,K)*min(BN,P)` (overflow
checked), reused by all 20 Conv nodes; no allocation happens in `run()` (verified: 0 `operator new` calls over steady-state runs for blocked, packed and
AVX2, profiling on and off). The workspace is bounded by `BN*BK*4` bytes independent of the image size.

| configuration | workspace | note |
|---|---|---|
| im2col (Phases 6-9) | 7,375,872 B (7.03 MiB) | `K*P` of the largest Conv (the stem: K=147, P=12544) |
| fused 128 x 256 (default) | 131,072 B (128 KiB) | 56x smaller |
| fused 128 x 512 | 262,144 B (256 KiB) | 28x smaller |

Memory traffic: the sum of all 20 `K*P` matrices is 56.0 MiB per inference. The unfused path writes that data to a 7 MiB buffer (larger than
L2) and reads it back, i.e. ~112 MiB of nominal traffic. The fused path still writes and reads the same ~56 MiB of panel *values*, but
into/out of a 128 KiB buffer that stays in L2 and is reused Cout/BM times per panel (661 panels per inference). So the traffic is not
eliminated: it moves from a large, L2-spilling matrix to an L2-resident panel. No hardware counters were used; the cost model in the benchmark reports
nominal counts only.

## 6. Profiling

`--profile-iterations` / `Executor::enable_profiling()` fill, for fused Conv nodes, `node_im2col_nanoseconds()` = panel generation and
`node_gemm_nanoseconds()` = zeroing + panel GEMM + bias, measured directly with a running timestamp (two clock reads per panel plus a few
per slab; nothing when profiling is off). Profiled Conv total is the sum of the two plus ~0.08 ms of loop and clock overhead, and the executor's
accounting line shows <0.01 ms unattributed. One clock read costs ~20 ns; ~1,300 reads per inference is ~0.03 ms.

Per-Conv-node times from two separate (not interleaved) 100-sample profile runs - indicative only
(`phase11_fused_avx2_profile.json`, `phase11_im2col_opt_avx2_profile.json`):

| AVX2, tile 3,128,512,16 | panel gen / im2col | GEMM (incl. zero + bias) | Conv total |
|---|---|---|---|
| im2col optimised + AVX2 | 6.22 ms | 96.99 ms | 103.30 ms |
| fused AVX2 (128 x 256) | 7.09 ms | 83.10 ms | 90.27 ms |

Panel generation costs slightly more in the fused path (the K-slab decode is repeated per slab and the copies are shorter), but the GEMM runs
~14 ms faster because its B-operand is hot in L2. The GEMM-only gain is *not* an end-to-end claim; see section 8.

## 7. Panel-size experiments

Interleaved end-to-end, fused AVX2, tile 3,128,512,16 (only `bm`/`nr` of the tile apply to the fused backend), baseline AVX2 + optimised im2col.
Files: `phase11_panel_sweep.json` (60 rounds, 8 sizes + 6x16), `phase11_panel_sweep2.json` (150 rounds, finalists).

| panel BN x BK | workspace | sweep 1 (60 rounds) | sweep 2 (150 rounds) |
|---|---|---|---|
| 64 x 256 | 64 KiB | 1.207x | - |
| 64 x 512 | 128 KiB | 1.219x | - |
| 128 x 128 | 64 KiB | 1.239x | 1.216x |
| 128 x 256 | 128 KiB | 1.198x | 1.239x |
| 128 x 512 | 256 KiB | 1.182x | 1.079x |
| 256 x 256 | 256 KiB | 1.185x | 1.216x |
| 256 x 512 | 512 KiB | 1.133x | - |
| 512 x 128 | 256 KiB | 1.203x | - |
| 6x16 tile, 128 x 512 / 128 x 128 | 256 / 64 KiB | 1.294x | 1.337x / 1.336x |

(Median paired speedup over the baseline.) Smaller panels (<= 128 KiB) are equal within noise; 512-reduction panels were never better and
were worse in both sweeps. **Default: 128 x 256** (128 KiB, in L2 on this CPU and in every plausible one). The 6x16 register tile is ~8% faster
again, exactly as in Phase 8, but the project default tile stays 3,128,512,16; `--tile 6,128,512,16` selects it. No weight packing or FMA experiment was made.

## 8. End-to-end benchmark (`phase11_interleaved.json`)

`convrt_interleaved_bench --phase11 --rounds 300 --warmup 3`, one inference per backend per round in rotating order, same input, all outputs
checksum `11c53993c07f8605`. Machine: i7-1255U laptop on battery (it switches between a ~95 ms and a ~400 ms state; only paired ratios are
meaningful). Speedup = median over rounds of `baseline_ms / backend_ms`; 95% CI by bootstrap of the median (4,000 resamples). All 300 rounds are used.

| backend | median ms | mean ms | P95 ms | paired speedup vs AVX2 + ref im2col | vs AVX2 + opt im2col |
|---|---|---|---|---|---|
| AVX2 + reference im2col (Phase 8) | 128.0 | 145.4 | 225.6 | 1.00x | - |
| AVX2 + optimised im2col (Phase 9) | 118.7 | 133.1 | 203.9 | 1.077x [1.063, 1.088] | 1.00x |
| **fused AVX2 (128x256)** | **96.2** | 110.1 | 190.0 | **1.319x [1.302, 1.335]** | **1.226x [1.206, 1.240]** |
| Blocked + optimised im2col (portable) | 229.1 | 955 (*) | 402.1 | 0.558x | 1.00x (portable baseline) |
| **fused portable (Blocked)** | 207.4 | 80,473 (*) | 374.8 | 0.614x | **1.096x [1.085, 1.106]** vs portable opt im2col |

(*) one round of each portable backend was frozen for minutes (the machine was suspended mid-run); means and stddevs of those two rows
are meaningless, which is why medians and paired ratios are the headline. Restricting to rounds in which all compared backends were in the fast
state (278 / 273 rounds) gives 1.324x, 1.229x and 1.095x - the same. Fused AVX2 was faster than AVX2 + optimised im2col in 275 of 300
rounds, and faster than AVX2 + reference im2col in 285 of 300.

Min / P90: fused AVX2 min 71.0 ms, P90 136.7 ms; AVX2 + opt im2col min 81.1 ms, P90 161.7 ms; AVX2 + ref im2col min 88.4 ms, P90 168.4 ms.
The separate `convrt_benchmark --conv fused` run gives 96.1 ms median / 10.1 inferences/s (100 samples) against 105.2 ms / 9.25 inferences/s for the
optimised im2col stack in a different process (not paired; consistent with the table). Peak owned memory drops from 73.53 MiB to 66.62 MiB.

## 9. Correctness

* Panel generator: slices of `im2col()` compared bit for bit for the 20 official shapes (default and odd 100x37 panels), 2,500 random geometries
  (strides 1-3, padding up to 3 per side, dilation 1-2, odd sizes, partial panels, batch > 1, NaN/Inf/-0 inputs) and hand-calculated panels; the
  error paths (null, wrong `out_count`, out-of-range k/p/batch, empty, overflow, invalid attributes, overlap with the input) leave the output untouched.
* Fused conv: 700 random convolutions x {Blocked, Packed, AVX2} with random bm/nr/panel sizes (including panels larger than K and P), poisoned and
  reused workspace, exact-size and one-short workspaces, canaries, aliasing, bad tiles/panels, packed errors, simulated no-AVX2 (nothing written), profiling.
  All 20 official shapes vs Blocked (and vs Direct in Release).
* Network: seeds 0, 1, 2 - all 49 tensors and the logits bit-identical to the full-matrix stacks for blocked, 100x37-panel blocked, packed, AVX2 and
  AVX2 64x256; identical to Direct (Release); 10/10 real images bit-identical with top-1 agreement with PyTorch; the logits' error vs PyTorch is the unchanged
  4e-6 / 6e-6 max abs.
* Moves keep the workspace pointer and `panel_bn`/`panel_bk`; the moved-from executor is invalid with zeros. Repeated runs reuse the same workspace.
* ASan (`/fsanitize=address`, panel generator + fused GEMM + AVX2 file): 10,802 checks, no reports.

## 10. Limitations and next steps

* The fused backend re-decodes the im2col index per slab and uses shorter copies; panel generation is ~0.9 ms more than the optimised full im2col.
  A column-major panel traversal or caching the per-row `lo/hi` ranges per slab could recover part of it.
* The gain depends on cache sizes; a CPU with a very large L2 and fast L3 may gain less. This was measured on one laptop CPU.
* Only the batch-1, FP32, NCHW case is supported; panel sizes are per-executor, not per-layer. A per-layer panel (e.g. wider BN for the 7x7 stage) was not tried.
* The 6x16 register tile is faster but not the default; making it the default is a separate decision.
* Weights are not packed for the AVX2 path (no weight-packing experiment was made, by design).
