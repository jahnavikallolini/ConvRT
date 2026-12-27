# ConvRT

ConvRT is a CPU inference runtime for one model, ResNet-18, written from scratch in C++17 without third-party runtime libraries. It loads the network from its own binary format (`.cvrt`), runs it, and reproduces PyTorch's results.

It is a study in performance engineering: start with simple, slow, correct loops, then speed them up one measured step at a time, while tests keep every step comparable with the original. The steps cover im2col, cache blocking, AVX2 and FMA kernels,
memory planning, and threads on a CPU with fast and slow cores.

**It is not a general ONNX runtime.** The network structure, the input shape `[1,3,224,224]` and 32-bit floats are fixed, and anything else is rejected.

## Highlights

Measured on a laptop (Intel i7-1255U: 2 performance and 8 efficiency cores), one image at a time:

| | Reference path (Phase 5) | Optimised, 1 thread | Optimised, 10 threads |
|---|---|---|---|
| Median latency | 3254 ms | 40.3 ms | **14.4 ms** |
| Throughput | 0.30 /s | 24.8 /s | **69.4 /s** |
| Intermediate tensors | 23.0 MB | 6.4 MB | 6.4 MB |

The two optimised columns come from one controlled experiment (2.72x, 95 % CI 2.66 to 2.83). The reference column is from another session and machine state, so no exact overall factor is claimed.

* **Correctness:** logits differ from PyTorch by less than 2e-5 on 3 synthetic inputs and 10 real photos, with the same top class on all 13. All kernels except FMA are bit-identical to the reference convolution, and results do not depend on the number of threads.
* **Memory:** sharing memory between tensors that are never needed together cuts intermediate storage by 72 %.
* **`run()` allocates nothing** and starts no threads.

All results, with their conditions and the things that did not help: [docs/FINAL_PERFORMANCE.md](docs/FINAL_PERFORMANCE.md).

## How it works

```mermaid
flowchart LR
    A["PyTorch"] --> B["ONNX"] --> C["Python converter"] --> D["resnet18.cvrt"]
    D --> E["C++ loader + validation"] --> F["Graph executor"] --> G["1000 logits"]
    F --- H["Memory planner"]
    F --- I["Conv / GEMM kernels: scalar, AVX2, FMA"]
    F --- J["Thread pool + core topology"]
```

[docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md) explains each part and the reasons behind it.

Supported operators: Conv, Relu, Add, MaxPool, Gemm, ReduceMean and Reshape, with the attribute values ResNet-18 uses. Batch normalisation is already folded into the convolutions by the export.

## The optimisation steps

Phases 0 to 14 are complete. Phases 0 to 5 built the correct, slow version and the means to check it: toolchain, ONNX export and reference data ([1](docs/PYTHON_PIPELINE.md)), binary format, converter and loader ([2](docs/CVRT_FORMAT.md)),
reference operators ([3](docs/OPERATORS.md)), graph executor ([4](docs/EXECUTOR.md)) and benchmarks ([5](docs/BENCHMARKS.md)). The later phases optimised it:

| Phase | Step | End-to-end gain over the step it was compared with |
|---|---|---|
| [6](docs/PHASE6.md) | Convolution as im2col + matrix multiplication | 11x to 13x |
| [7](docs/PHASE7.md) | Cache blocking and register tiles | 1.36x to 1.41x |
| [8](docs/PHASE8.md) | AVX2 kernel | 2.2x |
| [9](docs/PHASE9.md), [10](docs/PHASE10.md) | Faster im2col, faster MaxPool | 1.06x, 1.03x |
| [11](docs/PHASE11.md) | im2col fused into the multiplication | 1.23x, and 56 times less workspace |
| [12](docs/PHASE12.md) | Fused multiply-add | 1.44x on a P-core |
| [13](docs/PHASE13.md) | Memory planning | none; 72 % less intermediate memory |
| [14](docs/PHASE14.md) | Threads, core affinity, dynamic scheduling | 2.5x with 10 threads |

The gains were measured in different sessions against different baselines and must not be multiplied.

On this hybrid CPU, dividing the work equally makes four threads slower than two, because the fast cores wait for the slow ones. Handing out small pieces on demand fixes that. Ten threads still reach only about a quarter of ideal scaling.

### Available backends

The first value is the default, which is always the reference path. Everything else is chosen explicitly, by option or through `ExecutorOptions`.

| Option | Values |
|---|---|
| `--conv` | `direct`, `im2col`, `fused` |
| `--gemm` (for `im2col` and `fused`) | `rowaxpy` (`im2col` only), `blocked`, `packed`, `avx2`, `avx2fma`, `avx2packed`, `avx2packedfma` |
| `--im2col` (for `im2col`) | `reference`, `optimised` |
| `--maxpool` | `reference`, `optimised`, `avx2` |
| `--memory` | `separate`, `planned` |
| `--threads` (for `im2col` and `fused`) | `1`, up to 64 |
| `--affinity` | `default`, `pcores`, `ecores`, `mixed`, `mask:N` |
| `--schedule` | `static`, `roundrobin`, `dynamic` |

## Build and run

Needs Windows, Visual Studio with MSVC, CMake 3.21 or newer and Ninja, plus Python to generate the model. Run everything from the repository root in an "x64 Native Tools" or Developer prompt.

**1. Install the Python packages** (tested with Python 3.12.16 and exactly these versions, CPU builds):

    pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cpu
    pip install onnx==1.24.0 onnxscript==0.7.2 onnxruntime==1.32.0 numpy==2.5.5 Pillow==13.0.0

**2. Generate the model.** The model files are not part of the repository. Set `PYTHONUTF8=1` first.

    python python/export_resnet18.py                    # torchvision downloads the weights (45 MB); writes resnet18.onnx
    python python/convert_to_cvrt.py                    # writes resnet18.cvrt
    python python/validate_intermediates.py --force     # optional: compares every stage with PyTorch

With these versions the files are byte-identical to the ones used for all results here. Other versions may write a different ONNX file, and then the tests that check its SHA-256 fail. Checksums and all other steps: [docs/PYTHON_PIPELINE.md](docs/PYTHON_PIPELINE.md).

**3. Build and test:**

    cmake --preset release
    cmake --build --preset release
    ctest --preset release -j 4

The 29 tests take about ten minutes. Use `debug` instead of `release` for the Debug build, whose tests take considerably longer.

**4. Run:**

    build\release\convrt_benchmark.exe
    build\release\convrt_benchmark.exe --conv fused --gemm avx2fma --tile 6,128,512,16 --maxpool avx2 --memory planned --affinity pcores
    build\release\convrt_benchmark.exe --conv fused --gemm avx2fma --tile 6,128,512,16 --maxpool avx2 --memory planned --threads 10 --affinity mixed --schedule dynamic

The first line runs the slow reference path (several minutes), the second the optimised path on one thread, the third the recommended configuration for this CPU. Nothing is chosen automatically. `--threads 10 --affinity mixed` needs a hybrid CPU;
`build\release\convrt_env_probe.exe --topology` shows what Windows reports. `--help` lists all options.

**Python tests** (86, about 1.5 minutes; one is skipped until the photos are downloaded with `python python/fetch_images.py`):

    python -m unittest discover -s tests/python

### From C++

```cpp
auto loaded = convrt::model::load_model("artifacts/model/resnet18.cvrt");   // check loaded.ok()

convrt::runtime::ExecutorOptions options;                                     // the defaults are the reference path
options.conv = convrt::runtime::ConvBackend::FusedIm2ColGemm;
options.gemm = convrt::runtime::GemmBackend::Avx2Fma;
options.tiles.bm = 6;

convrt::runtime::Executor executor;
auto status = convrt::runtime::Executor::create(*loaded.model, executor, options);
status = executor.run(input, logits);                                         // [1,3,224,224] -> [1,1000]
```

## Reproducing the benchmarks

    python benchmarks/phase14_threads.py bestperf --processes 8 --output out.json

runs the final comparison in under a minute. It needs mains power and the Windows power mode "Best performance", and refuses to run otherwise. Write to a new file: `benchmarks/results/` is the historical record. Method and the other tools: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Limitations

* One model, one input shape, batch 1, FP32, CPU only.
* Windows and MSVC only. The fast kernels need AVX2, and FMA for the fastest one.
* Only convolutions use several threads. One executor serves one request at a time.
* Threads, affinity and kernels are chosen by the caller.
* No image decoding in C++: the input is a prepared tensor.
* All performance figures come from one laptop.

The full list, checked against the code, and ideas for later are in [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md#10-what-convrt-does-not-do).

## Repository

| | |
|---|---|
| `src/model/`, `src/runtime/`, `src/platform/` | loader; executor, planner, kernels and thread pool; CPU detection |
| `python/` | export, reference data, conversion, validation |
| `tests/`, `benchmarks/` | tests; benchmark programs, scripts and raw results |
| `artifacts/` | PyTorch reference tensors, comparison reports, and the generated model files (not tracked) |
| [CVRT_FORMAT](docs/CVRT_FORMAT.md), [OPERATORS](docs/OPERATORS.md), [EXECUTOR](docs/EXECUTOR.md) | specifications |
| `docs/PHASE*.md` | what was tried, measured and concluded in each phase |

## Licence

This repository currently has no explicit licence. Permission to reuse, modify or redistribute it is not granted by default.

Third-party material is not covered by that statement and keeps its own terms:

* **Pretrained weights.** The generated model files contain the ResNet-18 weights `ResNet18_Weights.IMAGENET1K_V1` from [torchvision](https://github.com/pytorch/vision), trained on ImageNet-1K. torchvision names no specific licence for them. Its
  [documentation](https://github.com/pytorch/vision#pre-trained-model-license) says that pretrained models "may have their own licenses or terms and conditions derived from the dataset used for training" and that users must determine
  whether they have permission for their use case. The current version of this repository does not include the weights; each user downloads them through torchvision. Earlier commits in the Git history still contain two ONNX files with them.
* **Test photos.** They come from Wikimedia Commons and keep their original licences. Authors, licences and sources are listed in [images/README.md](images/README.md). The photos themselves are downloaded on demand; the input tensors made from
  them are in `artifacts/real_images/`.
