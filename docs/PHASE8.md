# Phase 8: explicit AVX2 microkernel

Phase 8 adds an optional, explicitly vectorized AVX2 backend for the Phase 7 cache-blocked im2col GEMM and measures what the extra vector width buys.
`GemmBackend::Avx2Blocked` uses the same im2col matrix, the same loop nest (slab of `bn` columns, block of `bk`, group of `bm` rows) and the same register-tile
idea as Phase 7 `Blocked`, but writes the inner tile with AVX2 intrinsics (8 FP32 lanes per vector). Nothing existing changed behaviour: the defaults are still
Direct convolution and, with Im2Col, the row-axpy GEMM; the Phase 7 tile defaults (`bm 3, bn 128, bk 512, nr 16`) are unchanged; `Blocked`, `PackedBlocked` and `RowAxpy`
keep their code. The only edits to existing Phase 7 files are the new enum value and its name in `gemm_blocked.{h,cpp}`, and the new `case` in `conv_im2col.cpp`/`executor.cpp`.

## Summary of results (Release, this machine)

| Measure | Phase 7 Blocked | Phase 8 AVX2 (3x16) | Phase 8 AVX2 (6x16) |
|---|---:|---:|---:|
| GEMM only, whole network (11 shapes weighted by node count), `phase8_avx2_tiles.csv` | 214.5 ms | 97.7 ms (**2.19x**) | 86.0 ms (**2.49x**) |
| End to end, paired median over 40 rounds, run 1 | 1.00x | **1.96x** | **2.17x** |
| End to end, paired median over 40 rounds, run 2 | 1.00x | **1.89x** | **2.20x** |
| Output vs Phase 7 | - | bit-identical | bit-identical |

AVX2 is selectable (`--gemm avx2`), never the default. The result is repeatable and the output is bit-identical in every test, so it is a real improvement over Phase 7 Blocked on this CPU.
The 6x16 tile is faster than the Phase 7 default 3x16 tile with AVX2; I left the library tile default at 3x16 as required and recommend `--tile 6,128,512,16` for `--gemm avx2`.

**Measurement caveat (unchanged from Phase 7).** The laptop runs on battery and switches between a slow and a fast power state. This phase's runs happened in the fast state
(Phase 7 Blocked 223-230 ms here, about 590 ms in Phase 7), so absolute milliseconds must not be compared with the Phase 5-7 reports, and the ratio of Phase 7 Blocked to RowAxpy is
itself state dependent (1.2x here, 1.37x in Phase 7). All comparisons below are interleaved and paired inside one process or one benchmark round. One of four rounds of the standard-report series
(round 4) caught a state change and is not used.

## Runtime detection and dispatch

* **Detection** is the platform probe that already existed (Phase 0): CPUID leaf 1 reports AVX (ECX bit 28) and OSXSAVE (bit 27); `_xgetbv(0)` is executed only if both are set, and XCR0 bits 1 and 2 (XMM and YMM state) must be enabled; CPUID leaf 7 must report AVX2 (EBX bit 5). I added one narrow accessor, `platform::detect_simd_support()`, that runs this same code without the topology and cache queries; `probe_environment()` is unchanged. `avx2_usable()` = CPU AVX2 and OS YMM state.
  The CPU model is never consulted. FMA is reported but not required or used.
* **Gate:** `runtime/cpu_features.{h,cpp}`: `avx2_supported()` caches the detection (thread-safe one-time initialisation). `ScopedAvx2Disable` is a test hook that forces the answer to false (nestable); it cannot make an unsupported machine look supported.
* **Dispatch:** `gemm_bias_avx2()` (portable, `gemm_avx2_dispatch.cpp`) first checks `avx2_supported()` and returns `StatusCode::Unsupported` before looking at any argument, then validates tiles (`nr` must be 8 or 16; `nr = 0`, the streaming kernel, is not provided),
  dimensions with the same overflow-safe limits as Phase 7, null pointers, and output aliasing, and only then calls the raw kernel. `conv_im2col` with an AVX2 selection refuses before the first write if unsupported; `Executor::create` refuses at construction (`Unsupported`) and leaves the destination untouched;
  an executor created earlier returns a clean error from `run()` instead of executing AVX2 code if support is later (in a test) reported absent.
* **No automatic selection** was added, so there is no fallback to write: nothing picks AVX2 unless asked. The default is unchanged. A caller wanting "AVX2 if available" can test `avx2_supported()` and choose `Blocked` otherwise.
* Invalid combinations are rejected clearly: AVX2 with the Direct convolution, `nr` other than 8 or 16, invalid tiles, an unknown backend value.

## Translation-unit isolation

MSVC has no per-function target attribute, so the AVX2 code is a separate translation unit.

* `src/runtime/operators/gemm_avx2.cpp` is compiled with `/arch:AVX2` through `set_source_files_properties(... COMPILE_OPTIONS "/arch:AVX2")`. No target, preset or global flag enables AVX2 (the only `/arch` in `build.ninja` is on this object; verified for Debug and Release).
* The file includes only `<immintrin.h>` and `<cstdint>`, and its header (`gemm_avx2.h`) contains no project types and no intrinsics. No inline function or template from any header is instantiated in it, so no AVX2-compiled COMDAT function can be selected by the linker for another translation unit
  (the classic way /arch code leaks into portable code). Its only external symbol is `convrt::runtime::avx2::gemm_bias`, called only after the check above.
* All intrinsics are in this one file, none in shared headers. The kernel allocates nothing, keeps no global state, writes only `y`, and uses unaligned loads and stores.
* `#pragma fp_contract(off)` is set in the file so that the compiler cannot fuse the separate multiply and add into an FMA under `/arch:AVX2`.

### Object-code inspection (`dumpbin /disasm` of every object of the Release and Debug builds)

| Object | `ymm` refs | VEX instructions | `vmulps` / `vaddps` | FMA | AVX-512 (`zmm`) |
|---|---:|---:|---:|---:|---:|
| `gemm_avx2.cpp.obj` Release | 2336 | 1622 | 242 / 247 | **0** | **0** |
| `gemm_avx2.cpp.obj` Debug | 704 | 655 | 24 / 24 | **0** | **0** |
| `gemm_blocked.cpp.obj` Release (Phase 7, portable) | 0 | 0 | 0 / 0 (272 SSE `mulps`) | 0 | 0 |
| all 35 other Release objects | 0 | 0 (see note) | - | 0 | 0 |

Note: one pre-existing object, `test_loader.cpp.obj` (a test, unchanged since Phase 2.3), contains 5 `vpsrlvd` instructions. These are not from this phase: they sit inside `test_digest`, behind MSVC's own runtime check `cmp [__isa_available], 5 / jl`, i.e. a compiler-generated, CPU-guarded path that
never runs without AVX2. No project kernel is affected. In Debug no object other than `gemm_avx2.cpp.obj` contains VEX code.

So: the application is **not** AVX2-optimised. Only the one dedicated kernel is. The rest, including the Phase 7 `Blocked` kernel, still uses compiler-generated SSE2 (128-bit `mulps`/`addps`).
The AVX2 object also calls the CRT `memset` (for zero-fill loops); the CRT does its own dispatch.

## Microkernel design

Per k step the kernel loads the A row segment once (two 256-bit vectors for a 16-column tile), broadcasts one B element per output row (`_mm256_broadcast_ss` from the unpacked weight row), and performs
`acc[i][v] = add(acc[i][v], mul(bv, av[v]))` for each row `i` and vector `v`. Separate `_mm256_mul_ps` and `_mm256_add_ps`, never FMA.

* **FP32 per vector:** 8. A 3x16 tile is 3 rows x 2 vectors = **6 accumulator ymm registers**; the loop adds 2 A vectors and 1 broadcast: 9 of the 16 ymm registers. 6x16 uses 12 accumulators + 3 = 15 of 16. `bm = 8` (16 accumulators) cannot keep everything in registers and the compiler spills some (it still measured well, see below).
* **Order and bias:** the accumulators start from the current Y values; k runs in ascending order inside a block and blocks run in ascending order; the slab is zeroed first and the bias is added exactly once after the last block - exactly the Phase 7 sequence of FP32 operations per element.
* **Tails:** columns: full 16-wide tiles (when `nr = 16`), then 8-wide tiles, then the last 1-7 columns as one vector per row with masked loads and masked stores (`_mm256_maskload_ps`/`_mm256_maskstore_ps`); masked-off lanes are never read or written, so nothing outside the matrix is touched.
  Rows: the last group uses a kernel of the remaining height (`bm` is a template parameter 1..8). `nr = 8` skips the 16-wide tile. Dimensions not divisible by 3, 8 or 16 are all covered by the tests.
* **Unaligned pointers** are supported (`loadu`/`storeu`); tests displace every pointer by 0-3 floats.

## Numerical behaviour

The AVX2 output is **bit-identical** to Phase 7 `Blocked` and to the Phase 6 reference for finite inputs: lane-wise IEEE add and multiply in the same order, no FMA, no reassociation. I verified instead of assuming:

* 76,822 test checks compare with `memcmp` (13 tile sets x 10 M x 7 K x 14 P shapes incl. unaligned pointers, the 11 ResNet-18 GEMM shapes with 4 tile sets, 150 random convolutions, hand-calculated cases), plus NaN/Inf activations, which propagate identically.
* GEMM-only benchmark: max and mean absolute difference 0 for every one of the 40+ tile variants (`phase8_avx2_tiles.csv`).
* Full network: all 49 non-constant tensors bit-identical on seeds 0-2, final logits identical, 10 real images top-1 10/10, errors against PyTorch unchanged (seed 0 logits max 4.05e-6, mean 9.1e-7).
* The Phase 6 caveat is unchanged: bit-identity with the Direct backend needs finite weights (a non-finite weight on a padding-only tap differs, in every im2col backend). No tolerance was loosened or introduced.
* Three deliberate mutations of the kernel (wrong tail mask, wrong k bound, bias added twice) were each caught (guard-word failures/crash, crash, 25,691 failures); the code was restored byte for byte.

## Results

### GEMM only (`convrt_gemm_bench --experiment avx2`, 11 interleaved rounds, medians; `phase8_avx2_tiles.csv`)

"Network" = sum over the 20 Conv nodes of each shape's median time. Rowaxpy 274.1 ms, Phase 7 Blocked 214.5 ms in this run.

| Shape (M x K x P, nodes) | Phase 7 ms | AVX2 3x16 ms | speedup | AVX2 6x16 ms | speedup | AVX2 3x16 GMAC/s (Phase 7) |
|---|---:|---:|---:|---:|---:|---:|
| stem 64x147x12544 (1) | 15.17 | 7.03 | 2.16x | 6.30 | 2.41x | 16.8 (7.8) |
| layer1 64x576x3136 (4) | 13.67 | 7.31 | 1.87x | 6.69 | 2.04x | 15.8 (8.5) |
| layer2 3x3/2 128x576x784 (1) | 6.79 | 2.75 | 2.47x | 2.37 | 2.86x | 21.0 (8.5) |
| layer2 1x1/2 128x64x784 (1) | 0.67 | 0.24 | 2.77x | 0.25 | 2.65x | 26.5 (9.6) |
| layer2 3x3 128x1152x784 (3) | 12.75 | 5.98 | 2.13x | 5.11 | 2.49x | 19.3 (9.1) |
| layer3 3x3/2 256x1152x196 (1) | 6.17 | 2.44 | 2.53x | 2.28 | 2.71x | 23.7 (9.4) |
| layer3 1x1/2 256x128x196 (1) | 0.87 | 0.26 | 3.34x | 0.25 | 3.51x | 24.7 (7.4) |
| layer3 3x3 256x2304x196 (3) | 13.00 | 5.35 | 2.43x | 4.93 | 2.64x | 21.6 (8.9) |
| layer4 3x3/2 512x2304x49 (1) | 8.35 | 3.34 | 2.50x | 2.47 | 3.38x | 17.3 (6.9) |
| layer4 1x1/2 512x256x49 (1) | 0.71 | 0.33 | 2.16x | 0.29 | 2.48x | 19.5 (9.0) |
| layer4 3x3 512x4608x49 (3) | 14.60 | 6.03 | 2.42x | 4.95 | 2.95x | 19.2 (7.9) |
| **network** | **214.5** | **97.7 (2.19x)** | | **86.0 (2.49x)** | | |

Tile sweep (all bit-identical; `bn 128, bk 512` unless noted): `bm` 1: 160.6 ms; 2: 122.6; 3: 97.7; 4: 90.3; 5: 91.7; 6: 86.0; 8: 91.5 (nr 16); with `nr 8`, 3: 115.6; 6: 100.6; 8: 91.4. Best of the sweep: `6, 64, 512, 16` at 80.0 ms (2.68x). The optimum moves from the Phase 7 `bm 3` (limited by SSE register pressure) to `bm 6`, and `bn`/`bk` stay on a flat plateau
(64-256 and 128-512 within a few percent), so the cache-blocking parameters did not need re-tuning, as intended. `nr 16` beats `nr 8` because one broadcast and one A-row load then feeds two vectors.

### End to end, paired (`convrt_interleaved_bench --phase8 --rounds 40`, two independent runs)

Each round runs every backend once in rotating order; speedup is the median over rounds of the same-round time ratio. Checksum `11c53993c07f8605` for every backend in both runs.

| Backend | Run 1 mean / median / P95 (ms) | Run 2 mean / median / P95 (ms) | Paired speedup vs Phase 7 Blocked (run 1, run 2) | vs RowAxpy |
|---|---|---|---|---|
| RowAxpy (Phase 6) | 282.5 / 276.0 / 327.1 | 272.7 / 269.1 / 307.9 | 0.82x, 0.84x | 1.00x |
| Phase 7 Blocked 3x16 | 229.8 / 226.3 / 250.5 | 226.8 / 226.1 / 242.3 | 1.00x | 1.23x, 1.20x |
| Phase 7 Packed | 229.4 / 228.6 / 244.1 | 226.5 / 225.6 / 245.5 | 0.99x, 1.00x | 1.22x, 1.20x |
| **AVX2 3x16** | 121.1 / 117.6 / 134.4 | 119.6 / 118.8 / 133.6 | **1.96x** (1.38-2.22), **1.89x** (1.58-2.25) | 2.35x, 2.31x |
| **AVX2 6x16** | 107.3 / 104.8 / 118.4 | 103.3 / 101.2 / 114.7 | **2.17x** (1.74-2.42), **2.20x** (1.72-2.52) | 2.60x, 2.64x |

### Standard benchmark reports (`convrt_benchmark`, 2 repetitions x 10 runs, 2 warm-up runs, seed 0, same round of an interleaved series; `phase8_im2col_*.json`)

| Backend | Mean | Median | P90 | P95 | Min | Std dev | Conv time (profiled) | First run | Executor create |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RowAxpy | 279.1 | 274.1 | 298.4 | 306.3 | 257.2 | 14.5 | 269.7 | 284.8 | 8.1 |
| Phase 7 Blocked | 223.2 | 220.5 | 236.7 | 248.4 | 209.4 | 12.1 | 222.2 | 229.5 | 8.0 |
| AVX2 3x16 | 116.2 | 114.8 | 121.7 | 125.8 | 107.0 | 5.4 | 115.9 | 115.3 | 8.3 |
| AVX2 6x16 | 107.3 | 105.5 | 115.3 | 118.7 | 99.3 | 5.8 | 100.9 | 112.0 | 9.0 |

(milliseconds; the reports also hold per-operator and per-node Conv timings, CPU feature flags, tiles, workspace and checksum.)

## Analysis

* **Why about 2x and not 4x.** Moving from 4-lane SSE to 8-lane AVX2 doubles the arithmetic width, and the GEMM speedup is 2.2-2.5x, so the kernel profits from the width (plus an explicit microkernel structure without the spilling that limits the SSE `bm = 4/6` tiles). Per node the AVX2 kernel reaches about 16-26 GMAC/s against 7-10 for Phase 7. I did not measure which resource limits the kernel (no hardware counters were used),
  but the data point to latency rather than memory or load throughput: with 6 independent accumulator chains (3x16) an FP add (latency about 4 cycles) cannot be issued every cycle on two ports, and the 12 chains of the 6x16 tile are faster in the measurements (2.49x vs 2.19x). `bm = 8`, which spills accumulators, is not faster than 6. This explanation is an inference from the tile sweep, not a profile.
* **Whole-network gain** (about 1.9-2.2x) is a little below the GEMM-only gain (2.2-2.5x) because im2col, ReLU, Add, max-pool and the rest still run at their old speed. Conv nodes (im2col plus GEMM) are still the bulk of the profiled time. I did not time im2col separately; since the GEMM got about 2.2x faster, im2col is probably a larger share than before and is a likely next target.
* **Small shapes benefit.** The 1x1 downsample convolutions (P = 784, 196, 49) speed up 2.2-3.5x and the layer4 convolutions with P = 49 (a single slab of three full 16-wide tiles plus one masked column) 2.4-3.4x, so the masked tail does not cause a visible loss. I did not isolate the cost of the tail, so I claim only that no regression is visible.
* **Tile sizes:** the best `bm` changed (3 to 6) because the register budget changed; `bn` and `bk` stayed on the same plateau, so the cache-blocking design of Phase 7 is unchanged. Weight packing and a new cache-blocking algorithm were deliberately not touched.
* **No FMA:** this phase keeps separate multiply and add to isolate vector width; FMA would change the rounding (one rounding instead of two) and so the bits, and is a separate later decision.

## Memory

No new memory: the AVX2 backend reads the model's unpacked weights and uses the existing im2col workspace. Workspace 7,375,872 B, extra GEMM workspace 0, packed weights 0; total managed memory 77,101,408 B (weights 46,738,880 + intermediates 22,986,656 + workspace 7,375,872), identical to `Blocked`. The kernel keeps its 6-12 accumulators in registers.

## Tests

* `tests/test_gemm_avx2.cpp` (76,822 checks): hand-calculated matrices, 13 tile sets x 10 x 7 x 14 shapes with pointers displaced by 0-3 floats (exact-size buffers with guard words around Y), all 11 ResNet-18 GEMM shapes against Phase 7, error paths (null, zero, huge, overflowing sizes, invalid tiles including `nr = 0/4/12`, partial and full aliasing, output untouched), the simulated unsupported path (`Unsupported`, output untouched, nested overrides, restored afterwards), `conv_im2col` with an AVX2 selection on 150 random convolutions, NaN/Inf inputs. The kernel groups report SKIPPED, not passed, on a machine without AVX2.
* `tests/test_executor.cpp` "gemm backends": Avx2Blocked (default and odd tiles) against the reference Im2Col on seeds 0-2 (all 49 tensors), against Direct (Release), against PyTorch stages, 10 real images, profiling, moves, repeated runs, simulated unsupported hardware (create refused, existing executor refuses cleanly and works again afterwards), rejected combinations, and unchanged defaults.
* AddressSanitizer (`/fsanitize=address /O2`, scratch build outside the project, AVX2 object built with `/arch:AVX2`): `test_gemm_avx2` 76,822 checks, 0 failures, no sanitizer report. The ASan run covers the microkernel and the dispatch; the executor test under ASan was not repeated for this phase.

## Limitations and next steps

* Measured on one laptop CPU (i7-1255U, P-core AVX2, no AVX-512) in one power state; ratios of interleaved runs repeated, absolute times are state dependent.
* Phase 7 Blocked itself has no AVX2 path and nothing selects AVX2 automatically; this is deliberate. An `auto` option could be added later.
* im2col, ReLU/Add and pooling are untouched and probably matter more now (not separately measured). The 8-lane add chain is still latency-limited at 3x16; the next kernel steps are FMA (changes the bits, so needs its own tolerance decision), larger tiles with packing the A panel, and a faster im2col.
* The streaming (`nr = 0`) kernel has no AVX2 version; the register tile is used for all shapes.
* ASan was run on the focused microkernel tests, not on the full executor test.
