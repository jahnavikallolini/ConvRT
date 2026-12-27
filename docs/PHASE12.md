# Phase 12 - GEMM microkernel: register tiles, FMA, weight packing

Three independent experiments on the AVX2 GEMM, each selectable, none a default. Result, end to end on the fused backend of Phase 11:

| Change | P-core | E-core | Cost | Verdict |
|---|---:|---:|---|---|
| 6x16 instead of 3x16 tile (`--tile 6,128,512,16`) | 1.08x [1.08, 1.13] | 1.03x [1.02, 1.05] | none, bit-identical | use it |
| **FMA with the 6x16 tile** (`--gemm avx2fma`) vs the 3x16 non-FMA default | **1.59x [1.56, 1.63]** | **1.59x [1.54, 1.62]** | last bits differ | **the one real win** |
| Weight packing without FMA, vs the same tile unpacked | 1.15x [1.12, 1.19] | 1.00x [0.97, 1.02] | +43 MiB, ~+24 ms creation | only useful without FMA, on P-cores |
| Weight packing added to FMA | 1.01x [0.99, 1.04] | 1.01x [0.99, 1.04] | +43 MiB, ~+24 ms creation | no measurable benefit |

(Median over 12 / 6 independent processes, 95% interval over processes; section 7.)

**Recommended:** `--conv fused --gemm avx2fma --tile 6,128,512,16`; where bit identity with the other backends matters, `--conv fused --gemm avx2 --tile 6,128,512,16`.

## 1. What was added

`GemmBackend` gained `Avx2Fma`, `Avx2Packed`, `Avx2PackedFma` (`--gemm avx2fma | avx2packed | avx2packedfma`). All work with `--conv im2col` and `--conv fused` and take
`--tile` / `--panel` as before. `gemm_avx2.cpp`, the Phase 8 kernel, is unchanged and still serves `Avx2Blocked`. Defaults, the `.cvrt` format, converter, loader and graph are unchanged, and nothing is
selected automatically.

| File | Content |
|---|---|
| `gemm_avx2_tiles.inl` | register tiles as templates over rows, vectors and packed/unpacked B; the multiply-add step is a macro of the including file |
| `gemm_avx2_packed.cpp` | packed kernel, separate multiply and add |
| `gemm_fma.cpp` | FMA kernels, packed and unpacked: the only file with FMA instructions |
| `gemm_avx2_dispatch.{h,cpp}` | validation, CPU checks, loop nest (`gemm_bias_avx2_variant`), one reduction block (`avx2_accumulate_block`, used by the fused convolution) |
| `gemm_blocked.{h,cpp}` | backend names and predicates, `gemm_pack_weights_blocks` |

## 2. Experiment A: register tiles

An `MR x 16` tile needs `2*MR` accumulators, 2 registers for the A row, 1 broadcast and, without FMA, 1 for the product. x64 AVX2 has 16. Inner loop of the Phase 8 kernel (`dumpbin`, Release):

| Tile | Loop instructions | ymm used | ymm stack accesses in the loop | Function size |
|---|---:|---:|---:|---:|
| 3x8 | 17 | 6 | 0 | 186 B |
| 3x16 (default) | 24 | 10 | 0 | 323 B |
| 4x16 | 30 | 12 | 0 | 410 B |
| 6x16 | 42 | 16 | 0 | 600 B |
| 7x16 | 50 | 16 | **4** | 714 B |
| 8x16 | 58 | 16 | **8** | 859 B |

6x16 is the largest tile without spills. 6x32 was not implemented: it needs 24 accumulators, so at least 8 would live in memory.

Isolated GEMM (full im2col matrix, network-weighted) and end to end, single process each:

| Tile | GEMM median, P-core | paired | End to end median, P-core | paired | End to end paired, E-core |
|---|---:|---:|---:|---:|---:|
| 3x8 | 238.8 ms | 0.886x | 272.4 ms | 0.807x | 0.896x |
| 3x16 | 210.4 ms | 1.000x | 220.0 ms | 1.000x | 1.000x |
| 4x16 | 193.4 ms | 1.088x | 202.7 ms | 1.078x | 1.016x |
| 6x16 | 185.1 ms | 1.161x | 196.7 ms | 1.107x | 1.026x |
| 8x16 (spills) | 179.1 ms | 1.175x | 225.3 ms | 0.978x | 1.022x |

8x16 looks as good as 6x16 in isolation and loses that end to end on the P-core. BN and BK (64..1024, 256/512) made no difference beyond noise with 6x16. For the fused backend with FMA, panels of 64x256, 128x128, 128x256, 256x128,
256x256 and 128x512 all landed between 1.56x and 1.61x with overlapping intervals, so the Phase 11 panel default (128x256) stays.

**Default not changed.** 6x16 is better than 3x16 on both core types, but the gain without FMA (3-8%) is modest and `GemmTiles` is shared with the portable Blocked backend, whose SSE2 kernel was tuned to `bm = 3` (Phase 7) and would spill.

## 3. Experiment B: FMA

Each step is `_mm256_fmadd_ps(b, a, acc)`. The 6x16 loop shrinks from 42 to 24 instructions and from 16 to 15 registers, no spills. With FMA the tile height matters more: 3x16 gives 1.25x end to end on the P-core and 6x16 1.64x in the same run. A likely
reason is latency: six accumulators cannot keep two 4-cycle FMA units busy, twelve can. This is inferred from the instruction properties, not measured with hardware counters.

**Detection.** `fma_supported()` requires CPUID AVX and OSXSAVE, XCR0 XMM+YMM state (XGETBV), AVX2 and FMA (leaf 1 ECX bit 12). Without AVX2 the FMA backends fail with `Unsupported` before any write. With AVX2 but no FMA they run the corresponding non-FMA kernel;
`Executor::fma_active()` and the JSON reports (`fma_active`, `fma_kernel_active`) say which one ran. Both cases are tested through `ScopedAvx2Disable` and `ScopedFmaDisable`.

**Numerics.** One rounding per step instead of two, same order (ascending k from 0, bias last). Not bit-identical to the other backends. What was verified:

* Against an independent oracle, the scalar chain `acc = std::fma(b, a, acc)`: bit-identical on 3,963 kernel problems. All FMA variants (tile, panel, packed or not, fused or not) are bit-identical to each other.
* Against the non-FMA kernel the kernel tests use the standard error bound: both chains are within `g(K+1) * (sum|b||a| + |bias|)` of the exact value, `g(n) = nu/(1-nu)`, `u = 2^-24`, so they differ by at most twice that. The largest observed use of the bound was 56%.
* In the network the tests apply the tolerances that already existed (Phase 4: 1e-4 for intermediate tensors, 1e-3 for logits). No tolerance was changed.

| FMA vs non-FMA, seeds 0-2 and 10 real images, all 49 tensors (74.7 M elements) | |
|---|---:|
| Elements that differ at all | 63.2% |
| Elements outside the existing tolerances | 0 |
| Max absolute error, intermediate / logits | 2.29e-5 / 8.11e-6 |
| Max relative error where abs(ref) > 1e-2, intermediate / logits | 8.1e-4 / 2.0e-4 |
| Max absolute error / largest value of the tensor | 2.2e-6 |
| Logits vs PyTorch, max absolute: FMA / non-FMA | 1.72e-5 / 1.38e-5 |
| Top-1 agreement with PyTorch | 13/13 |

Relative error is only reported away from zero, because elements that cancel to almost nothing have arbitrarily large relative errors in either kernel. NaN and infinity positions match the non-FMA kernel in the tests. One legitimate exception is tested: if `b*a` overflows but
`acc + b*a` does not, FMA stays finite where multiply-then-add gives infinity.

## 4. Experiment C: weight packing

**Format.** Phase 7 packs `packed[q][k][i]`: all K of a row group together. The loop nest reads one reduction block of *every* group before the next block, so that layout jumps. `gemm_pack_weights_blocks` puts the blocks outermost, which makes one pass over the weights strictly sequential:

    out[k0*R + q*bm*kn + kk*bm + i] = B[q*bm + i][k0 + kk]        R = ceil(M/bm)*bm, kn = min(bk, K - k0)

It depends on `bm` and on the reduction block the loop uses (`panel_bk` when fused, `tiles.bk` otherwise). Every matrix starts on a 64-byte boundary; further alignment is pointless because the kernel broadcasts single floats, which never straddle a cache line.
In isolation the new layout gained at most about 2% over the Phase 7 layout with the same AVX2 kernel (P-core: 1.48x [1.44, 1.56] vs 1.45x [1.39, 1.50] without FMA, 2.01x [1.98, 2.05] vs 1.96x [1.89, 1.98] with FMA; E-core intervals overlap). That is within the
process-to-process variation of section 6, so an advantage of the new layout is not established.

**Cost.** Packing happens once in `Executor::create()`, never in `run()`. The model's own weights are untouched and still owned by the model, so the packed copy is additional: **45,080,572 bytes (42.99 MiB)** with `bm = 6`, including zero rows for the last group and alignment.
Packing takes about 12 ms; creation goes from about 7 ms to 31 ms (the rest is allocating and zeroing the buffer). Sizes are overflow-checked; moves keep the buffer address.

**Effect.** Without FMA, packing helps on the P-core (1.15x) and does nothing on the E-core. With FMA it does nothing on either.

## 5. Fused backend

All variants run on the Phase 11 panels; the packed ones use `panel_bk` as their block size. The panel workspace stays 131,072 bytes. The fused path is better than the full matrix with FMA too on the P-core (6x16: 1.64x vs 1.47x over the same baseline) and equal on the E-core.

Profile of the 20 Conv nodes (separate profiled runs, median ms, `phase12_profile_*.json`):

| Fused stack | P: panel | P: GEMM | P: Conv | E: panel | E: GEMM | E: Conv |
|---|---:|---:|---:|---:|---:|---:|
| avx2 3x16 | 14.9 | 175.8 | 192.5 | 26.2 | 372.3 | 399.8 |
| avx2 6x16 | 14.4 | 159.1 | 173.5 | 26.2 | 367.8 | 395.7 |
| fma 6x16 | 14.6 | 97.0 | 112.7 | 25.1 | 216.9 | 240.8 |
| packed 6x16 | 14.3 | 126.4 | 141.3 | 26.7 | 356.8 | 385.0 |
| packed+fma 6x16 | 14.3 | 95.3 | 110.9 | 25.7 | 207.9 | 233.9 |

The GEMM-only gain of FMA (1.77x P, 1.75x E) is larger than the end-to-end gain, as it must be.

## 6. Two measurement findings

**The "slow state" of earlier phases is the core type.** Phases 5-11 report that this laptop switches between a fast and a slow state. Pinning the same benchmark shows the slow state is an E-core: 206-233 ms on a P-core and 375 ms on an E-core for the same GEMM, minutes apart.
Unpinned, Windows ran this phase's benchmark entirely at E-core speed (`phase12_e2e_key_unpinned.json`). The clock also varies on battery (the same stack ran at 206 ms and later at 91 ms on the P-core), so absolute times are comparable only within one run. Both benchmark tools therefore got `--affinity MASK`; here 0x4 is
a P-core and 0x40 an E-core. Earlier paired ratios remain valid as ratios, but they do not say which core type they describe.

**One process is not one sample.** In three single-process runs on the P-core, packed+FMA vs FMA came out as 0.96x, 0.82x and 1.02x, each with a narrow bootstrap interval over rounds. Something fixed for the life of a process, most likely where its buffers land in physical memory, moves the ratio more than the round-to-round noise.
`phase12_replicate.py` therefore repeats the comparison over independent processes, varies the construction order and bootstraps over processes. Only those numbers are used for the conclusions. The tile, panel and isolated tables above are single-process: differences of a few percent in them are not established. The same reservation applies to the small differences in earlier phases.

## 7. End-to-end results

`phase12_replicate.py`, fused backend, `phase12_e2e_replicated_{pcore,ecore}.json`; 12 processes x 10 rounds (P) and 6 x 7 (E), all rounds used. Laptop on battery.

| Stack | P mean | P median | P95 | P stddev | P inf/s | E mean | E median | E P95 | E stddev | E inf/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| avx2 3x16 (Phase 11) | 92.8 | 91.2 | 109.7 | 7.7 | 10.8 | 187.3 | 185.6 | 200.8 | 7.8 | 5.3 |
| avx2 6x16 | 84.5 | 83.5 | 94.6 | 5.9 | 11.8 | 182.2 | 181.2 | 194.3 | 7.5 | 5.5 |
| fma 6x16 | 58.4 | 57.2 | 67.6 | 5.2 | 17.1 | 119.2 | 117.7 | 127.6 | 7.5 | 8.4 |
| packed 6x16 | 73.3 | 71.5 | 87.2 | 6.9 | 13.6 | 182.4 | 179.3 | 198.1 | 8.2 | 5.5 |
| packed+fma 6x16 | 58.4 | 57.0 | 69.7 | 5.5 | 17.1 | 117.8 | 116.7 | 131.4 | 7.5 | 8.5 |

| Speedup (median over processes, 95% interval, full range) | P-core | E-core |
|---|---|---|
| avx2 6x16 vs 3x16 | 1.077x [1.075, 1.129], 1.03..1.15 | 1.033x [1.018, 1.050], 1.01..1.06 |
| fma 6x16 vs avx2 3x16 | 1.591x [1.558, 1.630], 1.48..1.67 | 1.585x [1.536, 1.615], 1.52..1.62 |
| fma 6x16 vs avx2 6x16 | 1.437x [1.404, 1.479], 1.39..1.55 | 1.537x [1.494, 1.573], 1.49..1.58 |
| packed 6x16 vs avx2 6x16 | 1.154x [1.123, 1.188], 1.12..1.21 | 1.001x [0.973, 1.021], 0.96..1.03 |
| packed+fma 6x16 vs fma 6x16 | 1.006x [0.987, 1.044], 0.96..1.08 | 1.007x [0.990, 1.039], 0.99..1.05 |

Reproduce: `python benchmarks/phase12_replicate.py --processes 12 --rounds 10 --affinity 4 --output out.json --config "avx2 3x16=fused:avx2:3,128,512,16" --config "fma 6x16=fused:avx2fma:6,128,512,16" ...`

## 8. Memory

| Executor-owned plus model, fused | bytes | MiB |
|---|---:|---:|
| Model weights | 46.7 M | 44.57 |
| Intermediates | 23.0 M | 21.92 |
| Panel workspace | 131,072 | 0.125 |
| Packed weights (packed backends only) | 45,080,572 | 42.99 |
| Total without / with packing | 69,856,608 / 114,937,180 | 66.62 / 109.61 |

## 9. Tests

`test_gemm_variants` (packing layout by hand, 3,963 problems x 3 variants with guards and unaligned pointers, errors, both simulated CPUs, NaN/Inf/overflow, the 20 official convolutions on both paths) and `test_executor_variants` (13 inputs x 8 stacks x 49 tensors, memory accounting, moves,
repeated runs, rejected options, both simulated CPUs, unchanged defaults). `Avx2Packed` is bit-identical to `Avx2Blocked` everywhere. ASan is clean on `test_gemm_variants` and `test_conv_fused`; steady-state `run()` makes no heap allocation.

Compiler: `/arch:AVX2` on exactly four files (`gemm_avx2`, `gemm_avx2_packed`, `gemm_fma`, `maxpool_avx2`), no `/fp:` option, no AVX-512. FMA instructions occur only in `gemm_fma.cpp.obj` (448 in Release). MSVC has no FMA-only switch; `/arch:AVX2` covers it.

## 10. Limitations and next steps

* One laptop CPU, on battery. The process-to-process variation was handled statistically; its cause was not proven.
* The fused panel is row-major with a 512-byte stride between the rows of a tile, so a tile's 256 cache lines fall into few L1 sets. Packing the *panel* into 16-wide strips, rather than the weights, is the natural next experiment; its benefit is untested.
* Layer 4 has 49 output positions (3 x 16 + 1), so a quarter of its tile passes handle a single column.
* Single-threaded, batch 1, FP32.
