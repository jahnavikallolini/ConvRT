# ConvRT

Fixed-shape CPU inference runtime for ResNet-18 (C++17, MSVC, CMake, Ninja).
Phases 0-6 are in place: scaffolding, model format and loader, tensor views and scalar reference operators, and a
graph executor that runs the whole network, and a benchmark framework. There is no optimised kernel yet.

## Build (from an "x64 Native Tools" / Developer PowerShell prompt, so `cl` is on PATH)

    cmake --preset debug
    cmake --build --preset debug
    ctest --preset debug

Use `release` in place of `debug` for the Release build.
Run the probe: `build\release\convrt_env_probe.exe`.

## Layout
- `src/platform/` – Windows/x86-specific code (environment probe)
- `tests/` – CTest executables
- `build_check/` – earlier throwaway toolchain check (kept, ignored by the main build)

## Phase 1: model export and references (Python)

Scripts in `python/` are independent of the C++ build. Run from the repo root
with the `convrt` conda environment:

    conda activate convrt
    set PYTHONUTF8=1     # Windows cmd; the exporter prints emoji (PowerShell: $env:PYTHONUTF8=1)
    python python/export_resnet18.py        # artifacts/model/resnet18.onnx
    python python/inspect_onnx.py           # artifacts/reports/onnx_graph.txt
    python python/generate_references.py    # artifacts/reference/
    python python/compare_outputs.py        # artifacts/reports/comparison.txt

Scripts refuse to overwrite existing artifacts unless given `--force`
(export and generate_references).

Reference format: `.npy` float32 NCHW. `artifacts/reference/manifest.json` lists
every tensor's file and shape. Inputs are seeded N(0,1) tensors (seeds 0,1,2),
not images; no resize/crop/ImageNet normalisation is applied.

## Phase 1 validation

Run order (after the Phase 1 steps above), all from the repo root in the `convrt` env:

    python python/validate_intermediates.py   # synthetic inputs, every stage
    python python/validate_images.py          # real images (needs images/, see below)

Both scripts refuse to overwrite existing outputs unless `--force` is given
(`validate_intermediates.py --force` rebuilds the validation model).
Pillow (already installed with torchvision) is the only extra dependency.

### A. Synthetic-input intermediate validation (completed)
`validate_intermediates.py` copies the production model's graph into a separate
`artifacts/model/resnet18_validation.onnx`, adding stage tensors as extra graph
outputs. The production `resnet18.onnx` is never modified. Tensors are found from
graph structure (first Conv->Relu, the MaxPool, every 2nd Add->Relu for layer ends,
ReduceMean, Gemm), then shape-checked against the PyTorch references and checked
for the expected consumers; the script aborts rather than guess. Result:
`artifacts/reports/intermediate_comparison.txt`.

Measured worst max-abs error over the 3 seeded N(0,1) inputs (PyTorch vs ORT CPU, FP32):

| stage | ONNX tensor | max abs |
|---|---|---|
| stem_relu | relu | 2.1e-6 |
| stem_maxpool | max_pool2d | 2.1e-6 |
| layer1 | relu_4 | 4.3e-6 |
| layer2 | relu_8 | 3.4e-6 |
| layer3 | relu_12 | 2.5e-6 |
| layer4 | relu_16 | 1.2e-5 |
| avgpool | mean | 3.8e-6 |
| logits | logits | 5.0e-6 |

Mean abs error is 3e-8 to 1e-6 and RMSE 7e-8 to 1.3e-6 per stage (full table in the report).
These are consistent with FP32 rounding/reordering differences; nothing anomalous was found.

### B. Real-image validation (completed, 10 images)
Images come from Wikimedia Commons (CC0 / CC BY only). `images/SOURCES.csv` (tracked)
pins, per image: source URL, author, licence and the **sha256 of the stored file**; the
same values are copied into `artifacts/real_images/manifest.json`. The `.jpg` files are
git-ignored and are recreated and verified with:

    python python/fetch_images.py                # downloads missing files, verifies each against its pinned sha256
    python python/validate_images.py             # first run; add --force to overwrite existing outputs
    python python/validate_images.py --check     # writes nothing; recomputes and requires bit-identical tensors/logits

`fetch_images.py` never replaces an existing file whose hash differs from the pin (it
errors; `--replace` overrides), deletes nothing, and refuses a download whose hash
differs. `validate_images.py` also refuses to run if any image disagrees with its pin.
(`fetch_images.py --pin` is for maintainers adding new images.)

**Fresh clone:** `conda activate convrt`, then `python python/fetch_images.py` and
`python python/validate_images.py --check`. The model, synthetic references and real-image
tensors are tracked, so `export_resnet18.py`/`generate_references.py` need not be rerun
(they would refuse to overwrite without `--force`).

Preprocessing (torchvision standard): RGB -> Resize 256 on the **shorter side**
(bilinear, antialias, aspect ratio kept; not a 256x256 squash) -> CenterCrop 224 -> /255
-> Normalize mean [0.485,0.456,0.406], std [0.229,0.224,0.225]; FP32 NCHW. The saved
`input_XX.npy` tensor is fed to both PyTorch and ONNX Runtime.
Outputs: `artifacts/real_images/{input_XX,logits_XX}.npy`, `manifest.json`,
`artifacts/reports/real_image_comparison.txt`.

Measured (PyTorch vs ORT CPU, production model, final logits):

| image | max abs | mean abs | RMSE | top-1 torch/ORT |
|---|---|---|---|---|
| golden_retriever | 5.5e-6 | 1.2e-6 | 1.5e-6 | 207/207 |
| zebra | 1.05e-5 | 2.2e-6 | 2.7e-6 | 340/340 |
| lighthouse | 8.1e-6 | 1.3e-6 | 1.7e-6 | 437/437 |
| steam_locomotive | 7.6e-6 | 1.5e-6 | 1.9e-6 | 820/820 |
| strawberries | 7.6e-6 | 1.4e-6 | 1.8e-6 | 949/949 |
| giraffe | 1.05e-5 | 1.5e-6 | 1.9e-6 | 275/275 |
| banana | 8.6e-6 | 2.1e-6 | 2.5e-6 | 954/954 |
| bicycles | 6.2e-6 | 1.4e-6 | 1.8e-6 | 489/489 |
| espresso_cup | 1.34e-5 | 2.3e-6 | 2.9e-6 | 967/967 |
| mount_fuji | 1.05e-5 | 1.6e-6 | 2.0e-6 | 980/980 |

Aggregate: max abs 1.34e-5, mean of per-image MAE 1.6e-6, pooled RMSE 2.1e-6; top-1
agreement 10/10 (target ~1e-4 met). A rerun with `--force` reproduced bit-identical `.npy` files.

Limitations: 10 images is a small sample. The comparison measures PyTorch-vs-ONNX
agreement, not accuracy: ResNet-18 itself labelled the giraffe photo "African hunting
dog" and the bicycles photo "chainlink fence" (both frames are cluttered); that does not
affect the equivalence result. Stored images are Commons renderings at most 1280 px wide,
not originals. Per-stage comparison on real images was not run (stage comparison uses synthetic inputs).

### Attribution
See `images/README.md`.

## Phase 2.2: ONNX -> `.cvrt` converter (Python)

Format spec: `docs/CVRT_FORMAT.md` (authoritative). From the repo root in the `convrt` env:

    python python/convert_to_cvrt.py                    # artifacts/model/resnet18.onnx -> artifacts/model/resnet18.cvrt
    python python/convert_to_cvrt.py --onnx IN.onnx --out OUT.cvrt [--force]
    python python/validate_cvrt.py artifacts/model/resnet18.cvrt --source-onnx artifacts/model/resnet18.onnx [--canonical]
    python -m unittest discover -s tests/python -v      # ~1 min, 83 tests: determinism, integrity, corruption/rejection cases

The converter refuses to write over its own source ONNX, reports malformed input as a clear error (no traceback), and validates the ONNX graph (checker + exact ResNet-18 structure), refuses to overwrite
an existing output without `--force`, and re-validates the written bytes with `validate_cvrt.py`
(an independent parser of the binary; generic mode = what a loader must accept, `--canonical` = exactly what the converter writes, e.g. weight tiling and section order; header, directory, bounds, alignment, zero padding, CRC-32,
source SHA-256, tensor/node references, shape rules and the mandatory ResNet-18 structure check).
Output is deterministic: identical ONNX bytes give byte-identical files for any output path or
working directory. The generated `.cvrt` (46,751,872 bytes) is a build artifact and is not committed by default.

## Phase 3: tensor views and reference CPU operators

`src/runtime/` adds a non-owning FP32 tensor view (`TensorView` / `MutableTensorView`: pointer + rank-1..4 `Shape` +
element count, contiguous row-major, NCHW for rank 4; strides computed, never stored; the caller owns the memory) and
scalar reference implementations of Conv, Relu, Add, MaxPool, Gemm, ReduceMean and Reshape (a zero-copy view). Operators
take the loader's attribute types, validate everything, report errors through a `Status` (no exceptions, no allocation) and
are deliberately slow and simple: they are the correctness baseline for the optimised kernels of later phases.
Details and exact semantics: [docs/OPERATORS.md](docs/OPERATORS.md).

Build and test (from a Developer prompt; the loader and operator tests need `artifacts/model/resnet18.cvrt`, generated by
`python python/convert_to_cvrt.py`):

    cmake --preset debug && cmake --build --preset debug && ctest --preset debug
    build\debug\test_operators.exe artifacts\model\resnet18.cvrt artifacts\reference

## Phase 4: graph executor

`convrt::runtime::Executor` (`src/runtime/executor.{h,cpp}`) runs the complete ResNet-18 graph from a loaded `Model`
using the Phase 3 reference operators: `Executor::create(model, ex)` validates the whole graph and allocates every
intermediate buffer once; `ex.run(input, output)` executes the 49 nodes in file order and returns the `[1,1000]` logits
as a view into executor-owned storage (valid until the next `run()` or destruction). Constants are used in place from the
Model's weight block, Reshape aliases its input, the caller's input is never copied or written, and failures return a
`Status` with node/operator/tensor context and an empty output view. Intermediates are plain `std::vector<float>`s: no
arena, buffer reuse or fusion. Details: [docs/EXECUTOR.md](docs/EXECUTOR.md).

    build\debug\test_executor.exe artifacts\model\resnet18.cvrt artifacts\reference artifacts\real_images

The Debug build runs 3 of the 10 real images (unoptimised scalar kernels are slow); Release runs all 10.

## Phase 5: benchmarking

`build\release\convrt_benchmark.exe` measures model loading, executor construction, first/warm-up/steady-state inference
latency (min, median, mean, P90/P95/P99 where the sample supports them, standard deviation), throughput, per-operator and
per-node time (through the optional `Executor::enable_profiling`, off by default and bit-identical when on), and memory,
over independent repetitions, and writes a JSON report with `--output`. It measures the scalar baseline only; no kernel
was optimised. Commands, methodology and caveats: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). CTest runs only unit tests and a
one-iteration smoke test.

    build\release\convrt_benchmark.exe --output benchmarks\results\baseline_release.json

## Phase 6: im2col + scalar GEMM convolution

`ExecutorOptions{.conv = ConvBackend::Im2Col}` (third argument of `Executor::create`, default `Direct`) runs every Conv as
im2col followed by a scalar GEMM with a single shared 7 MiB workspace allocated at construction; the direct convolution is
unchanged and remains the reference. The results are bit-identical to the direct backend, and in Release the end-to-end latency
dropped from about 3.5 s to about 0.30 s (11 to 13x, measured twice). The source has no SIMD, but MSVC's default SSE2
auto-vectorization of the GEMM loops is worth about 2 to 2.6x of that (measured by disabling it for that loop in a scratch build). Select it in the benchmark with
`--conv im2col`. Details, layout, numbers and caveats: [docs/PHASE6.md](docs/PHASE6.md).

## Phase 7: cache-blocked scalar GEMM

The im2col GEMM can now be chosen per executor (`ExecutorOptions::gemm`, benchmark `--gemm rowaxpy|blocked|packed`, `--tile BM,BN,BK,NR`).
The default is unchanged: Direct convolution, and with Im2Col the Phase 6 row-axpy GEMM. `Blocked` tiles the loop nest and keeps a 3x16 accumulator
tile in registers; it needs no extra workspace and is **bit-identical** to the reference. Measured end to end against the Phase 6 im2col backend in paired,
interleaved runs it is about **1.36-1.41x** faster (an alternative loop order and a larger 4-row tile were slower; weight packing, `packed`, gave about 1% for 42.8 MiB
extra memory and is experimental only). All SIMD in the results is MSVC's auto-vectorizer; there are no intrinsics. The test laptop switches between power states, so only interleaved
ratios are meaningful. Details, tile search and compiler analysis: [docs/PHASE7.md](docs/PHASE7.md).

## Phase 8: explicit AVX2 microkernel

`GemmBackend::Avx2Blocked` (`--gemm avx2`, optional, never the default) runs the Phase 7 register tile with AVX2 intrinsics (8 FP32 lanes, separate multiply and add, no FMA).
It lives in one translation unit compiled with `/arch:AVX2` (no global flag), is guarded by a runtime CPUID/XGETBV check and returns a clean `Unsupported` error otherwise.
Output is **bit-identical** to Phase 7. In paired, interleaved runs it is about **1.9-2.0x** faster end to end than Phase 7 Blocked with the same 3x16 tile and **2.2x** with a 6x16 tile
(GEMM alone: 2.2-2.5x). Only that kernel is AVX2; the rest of the program is still baseline x64 code. Details, object-code inspection and caveats: [docs/PHASE8.md](docs/PHASE8.md).

## Phase 9: end-to-end profiling and an optimised im2col

Profiling now splits every Conv node into im2col and GEMM (`Executor::node_im2col_nanoseconds()` / `node_gemm_nanoseconds()`; off by default, no allocation in `run()`, no numeric change)
and the benchmark JSON reports per-operator totals, per-node time, output elements and nominal bytes, plus an accounting block (profiled wall time vs sum of node times: 0.02 ms apart).
On the AVX2 backend, Conv is about 96 % of the run (GEMM about 86 %, im2col about 10 %); MaxPool 2.6 %, ReLU 1.0 %, Add 0.5 %, the rest negligible.
im2col was the largest non-GEMM cost, so `ExecutorOptions::im2col = Optimised` (`--im2col optimised`, plain C++, never the default) replaces its per-element padding test with row-level `memset`/`memcpy`.
It is **bit-identical** to the reference (all 49 tensors, seeds 0-2, 10 real images) and makes im2col about **2.3x** faster, which is about **1.05-1.06x end to end** in paired, interleaved runs
(operator speedup and end-to-end speedup are different numbers). GEMM still dominates; MaxPool is the recommended next target. The test laptop switches power states, so only paired ratios are meaningful.
Details, accounting and limitations: [docs/PHASE9.md](docs/PHASE9.md).

## Phase 10: MaxPool optimisation and memory-access analysis

MaxPool is one node (`[1,64,112,112]` -> `[1,64,56,56]`, 3x3, stride 2, padding 1) and about 2.7 % of an inference. `MaxPoolKernel::Optimised` (`--maxpool optimised`, portable C++, never the default)
restructures it into contiguous row passes with fused taps and is **bit-identical** to the original `maxpool()` for every input (NaN, +-0, +-inf, padding-only windows; the original is unchanged and the default).
The node gets about **6-7x** faster (isolated 2.97 -> 0.42 ms), but end to end that is only about **1.03x** (paired 1.032, 95 % CI 1.022-1.041), because eliminating MaxPool entirely could not give more than 1.028x.
An opt-in AVX2 kernel (`--maxpool avx2`, its own `/arch:AVX2` file, CPU-checked) is 1.4x faster still on the node but adds about 0.07 % end to end and is not recommended.
The kernels are compute-bound here, not memory-bound; there are no hardware counters, so no DRAM claims are made. Details, Amdahl analysis and limitations: [docs/PHASE10.md](docs/PHASE10.md).

## Phase 11 - fused im2col + blocked GEMM

`--conv fused` (`ConvBackend::FusedIm2ColGemm`) builds the im2col matrix one `BK x BN` panel at a time and consumes each panel immediately in the blocked
GEMM (portable Blocked, PackedBlocked, or the AVX2 micro-kernel), so the 7.03 MiB full-matrix workspace becomes a 128 KiB panel (`--panel 128,256`
by default). Results are bit-identical to the Phase 7/8 backends (same ascending-k accumulation, no FMA). It is opt-in; every other backend and default
is unchanged. Interleaved end-to-end (300 rounds, i7-1255U): fused AVX2 is 1.32x faster than AVX2 with the reference im2col and 1.23x faster than AVX2 with the optimised im2col
(paired median, 95% CI [1.21, 1.24]); fused portable is 1.10x faster than the portable optimised-im2col stack. See [docs/PHASE11.md](docs/PHASE11.md).

## Phase 12 - GEMM microkernel: register tiles, FMA, weight packing

Three selectable variants of the AVX2 GEMM, for `--conv im2col` and `--conv fused`: `--gemm avx2fma` (fused multiply-add), `avx2packed` (weights packed once in `Executor::create()`) and `avx2packedfma`. Defaults are unchanged.
End to end on the fused backend, over independent processes: **FMA with the 6x16 tile is 1.59x faster** than the Phase 11 AVX2 stack on both P-cores and E-cores. Packing costs 43 MiB and adds nothing measurable on top of FMA.
`avx2packed` is bit-identical to the other backends; FMA is not (max difference 2.3e-5 in any tensor, 8.1e-6 in the logits, top-1 agreement 13/13).
Fastest configuration: `--conv fused --gemm avx2fma --tile 6,128,512,16`. See [docs/PHASE12.md](docs/PHASE12.md).

## Phase 13 - memory planning and buffer reuse

`ExecutorOptions::memory = MemoryStrategy::Planned` (`--memory planned`, any backend, off by default) places all intermediate tensors in one arena, and tensors that are never needed at the same time share memory.
Intermediate storage drops from **22,986,656 to 6,422,528 bytes (-72.1 %)**. All 49 node outputs stay bit-identical for each of the 14 convolution/GEMM combinations, on 3 seeds and 10 real images. Inference time does not change measurably;
`Executor::create()` is about 4 ms faster. The peak working set of the process is unchanged, because it is reached while loading the model.
The planner is a deterministic greedy heuristic; `--print-memory-plan` shows its offsets and lifetimes. See [docs/PHASE13.md](docs/PHASE13.md).

## Phase 14 - multithreading and hybrid CPUs

`--threads N`, `--affinity default|pcores|ecores|mixed|mask:N` and `--schedule static|roundrobin|dynamic` (`ExecutorOptions::threads`, `affinity`, `schedule`) run the convolutions of `--conv im2col` and `--conv fused` on a persistent thread
pool owned by the executor. The default is still one thread. Results are bit-identical to one thread. Core types are detected at run time (`convrt_env_probe --topology`).
On an i7-1255U (2 P-cores, 8 E-cores) the fused FMA stack goes from 46.9 to **18.3 ms with 10 threads (2.51x)**, or 1.72x with just the two P-cores. Efficiency at 10 threads is only 0.25. Across core types only the dynamic schedule works well:
with equal shares, 4 mixed threads are slower than 2. See [docs/PHASE14.md](docs/PHASE14.md) for the scaling analysis and limitations.
