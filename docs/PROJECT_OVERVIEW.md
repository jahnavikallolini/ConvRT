# Project overview

ConvRT runs one fixed neural network, ResNet-18, on a CPU. It has two halves that share only a file: a Python side that turns the PyTorch model into a compact binary file, and a C++17 runtime, with no third-party libraries, that loads
the file and computes the 1000 class scores of an image tensor. The rest of the project is about making that computation fast without losing track of whether it is still correct.

Deliberately fixed: the network, the input shape `[1,3,224,224]`, 32-bit floats. That removes the breadth of a general runtime and leaves room to do a few things thoroughly.

```mermaid
flowchart TD
    subgraph PY["Python, offline"]
        PT["PyTorch ResNet-18"] -->|export| ONNX["resnet18.onnx"]
        PT -->|run| REF["reference tensors (.npy)"]
        ONNX -->|"convert + validate"| CVRT["resnet18.cvrt"]
    end
    subgraph CPP["C++ runtime"]
        LOAD["Loader: checksum, bounds, graph, ResNet-18 structure"] --> MODEL["Model: weights, tensors, 49 nodes"]
        MODEL --> CREATE["Executor::create: check shapes, plan memory, choose kernels, start threads"]
        CREATE --> RUN["Executor::run: nodes in file order"]
        RUN --> CONV["Convolution: direct, im2col or fused"]
        RUN --> OTHER["ReLU, Add, MaxPool, Gemm, ReduceMean, Reshape"]
        CONV --> GEMM["GEMM: scalar, blocked, AVX2, FMA"]
        POOL["Thread pool"] -.->|optional| GEMM
        TOPO["CPU features and core types"] -.-> GEMM
        TOPO -.-> POOL
    end
    CVRT --> LOAD
    REF -.->|tests compare| RUN
```

## 1. Conversion (Python)

`export_resnet18.py` exports the pretrained torchvision model to ONNX. `convert_to_cvrt.py` checks that the graph is exactly the expected ResNet-18, folds the two integer constants into node attributes, and writes the `.cvrt` file.
`validate_cvrt.py` then parses the written bytes again and checks them; it has its own reading code but shares the record layouts and the ResNet-18 structure check with the converter. Conversion is deterministic: the same ONNX file always gives the same bytes.

`generate_references.py` and `validate_images.py` store what PyTorch computes for 3 random inputs and 10 real photos. These tensors are tracked in the repository and are what the C++ tests compare against. Details: [PYTHON_PIPELINE.md](PYTHON_PIPELINE.md).

## 2. The `.cvrt` format

A little-endian container: a 128-byte header, a directory, then sections for names, 92 tensor records, 49 node records, a digest of the source file, and the weights. Every weight tensor starts at a multiple of 64 bytes. A CRC-32 covers the file.
Records have fixed sizes, so a reader needs bounds checks but no parser library. The specification with all validation rules is [CVRT_FORMAT.md](CVRT_FORMAT.md).

Why not read ONNX directly? It would pull Protocol Buffers and a general graph model into the runtime to support one known graph.

## 3. Loader (`src/model/`)

`load_model()` treats the file as untrusted. It checks the checksum, every offset, size and count with overflow-safe arithmetic, the graph (each tensor produced once, nodes in a valid order, shapes consistent), and finally that the structure is
ResNet-18. It never throws: it returns either a complete `Model` or an error that names the failed check. `Model` owns the weights in one 64-byte-aligned block; everything else refers to that block without copying.

## 4. Graph executor (`src/runtime/executor.*`)

```cpp
Executor ex;
Status st = Executor::create(model, ex, options);  // everything that can fail or allocate happens here
st = ex.run(input, logits);                        // no heap allocation, no new threads
```

`create()` re-derives every shape, resolves each tensor to memory, allocates, packs weights if asked to, and starts threads last. `run()` walks the 49 nodes in file order. The output is a view into the executor's memory, valid until the next `run()`.
Errors are values (`Status`), not exceptions. Details: [EXECUTOR.md](EXECUTOR.md), [OPERATORS.md](OPERATORS.md).

Every optimisation is an option. The defaults are still the slow reference path, so each faster path can be tested against it.

## 5. Memory planner (`memory_planner.*`)

By default each intermediate tensor has its own buffer: 23 MB, most of it idle at any moment. The optional planner computes when each tensor is first written and last read, and lets tensors with disjoint lifetimes share bytes of a single arena. It places the
largest first, each in the smallest gap that fits. Result: 6.4 MB (-72 %).

A mistake here would silently corrupt results. So a second function, which does not reuse the planner's lifetimes, replays the graph and rejects any plan in which a value is overwritten before its last read. It runs on every `create()`. Details: [PHASE13.md](PHASE13.md).

## 6. Convolution and GEMM

Convolutions are almost all of the work. The **direct** backend is the textbook loop nest. **im2col** copies input patches into a matrix, so that the convolution becomes one matrix multiplication (GEMM) with a regular inner loop. **Fused** never
builds that matrix, which can take 7 MiB: it generates one 128 KiB panel at a time and multiplies it at once, while it is likely still in cache.

| GEMM backend | Idea |
|---|---|
| `rowaxpy` | simple loops, vectorised by the compiler |
| `blocked`, `packed` | work in tiles that fit the caches and registers; optionally with rearranged weights |
| `avx2` | hand-written AVX2 kernel; a 6x16 output tile uses all 16 vector registers |
| `avx2fma` | the same with fused multiply-add |
| `avx2packed`, `avx2packedfma` | the same with packed weights |

All non-FMA kernels add up the products of an output element in the same order, so their results are **bit-identical** to the direct convolution. That turns most tests into exact comparisons. FMA rounds once instead of twice; it is
checked against a scalar `std::fma` chain and against the original tolerances to PyTorch. Details: [PHASE7.md](PHASE7.md), [PHASE8.md](PHASE8.md), [PHASE11.md](PHASE11.md), [PHASE12.md](PHASE12.md).

## 7. CPU detection and dispatch

Four source files are compiled with `/arch:AVX2`; everything else is baseline x64, so the program starts on any x64 CPU. Before one of those files is entered, `cpu_features` checks with CPUID and XGETBV that the CPU has the instructions **and** that Windows saves the
wide registers. An AVX2 backend on a CPU without AVX2 is an error from `create()`. An FMA backend on a CPU with AVX2 but no FMA uses the plain AVX2 kernel, and `fma_active()` says so. Tests simulate both kinds of CPU.

## 8. Threads on a hybrid CPU

With `threads > 1` the executor owns a pool. The calling thread is worker 0; the others wait, first spinning for 100 µs, then asleep. One convolution at a time is split so that each output element is computed by exactly one worker. No sums are merged across threads, so the result has the same
bits for any thread count.

The test machine has two fast and eight slow cores. Splitting the work equally makes the fast cores wait: four threads were slower than two. The **dynamic** schedule hands out small pieces on demand and fixes that. `cpu_topology` asks Windows which cores are fast and pins threads
accordingly; it does not guess from processor numbers. The other operators run on one thread. Details: [PHASE14.md](PHASE14.md).

## 9. Correctness and measurement

* **Tests.** 29 CTest entries and 86 Python tests: hand-calculated operator cases, damaged model files, thousands of random matrix products and convolutions, all 49 node outputs compared between backends, logits compared with PyTorch on 13 inputs, allocation counts, thread
  life cycle. Separate AddressSanitizer builds were run in most phases.
* **Benchmarks.** The laptop's speed drifts, so competing configurations are interleaved in one process and compared pairwise. Phase 12 showed that one process is not one sample: something fixed at start-up shifts ratios by several percent. From then on, results
  are taken over several processes with bootstrap confidence intervals.
* **Negative results are kept**, such as weight packing and the static schedule. See [FINAL_PERFORMANCE.md](FINAL_PERFORMANCE.md).

## 10. What ConvRT does not do

Each point was checked against the code.

| Not supported | What happens |
|---|---|
| Other ONNX models | the converter and the loader both require the ResNet-18 structure and reject anything else |
| Other input shapes, batches larger than 1, dynamic batching | `run()` returns `ShapeMismatch` unless the input is `[1,3,224,224]` |
| General operator coverage | seven operators, with only the attribute values ResNet-18 needs (no broadcasting, no grouped convolution) |
| GPUs, other number formats | CPU and FP32 only |
| Other platforms | CMake stops unless the compiler is MSVC; Windows APIs are used for topology and affinity |
| Automatic choice of backend, threads, affinity or schedule | the caller sets `ExecutorOptions`; the defaults are the single-threaded reference path |
| Several requests at once through one executor | not thread-safe, and not detected; use one executor per thread, which may share a `Model` |
| Image files | the C++ side takes a prepared float tensor; decoding and normalisation exist only in Python |

Also worth knowing: performance was measured on a single laptop, and no data-race detector was available (MSVC has none).

## 11. Possible future work

Not implemented and not planned: running MaxPool, ReLU and Add on several threads; writing ReLU and Add in place; choosing threads and backend from the detected hardware; loading weights without holding file and weights in memory at once, which sets today's memory peak;
Linux with Clang or GCC, which would also give access to ThreadSanitizer; a small example program that classifies an image; INT8.
