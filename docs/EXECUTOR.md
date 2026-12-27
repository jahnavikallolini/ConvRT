# ConvRT graph executor (Phase 4)

`convrt::runtime::Executor` runs a loaded ResNet-18 `Model` end to end with the Phase 3 scalar reference operators.
In this default form it is deliberately simple: correctness first, no graph transformations, no threads. Later phases added optional backends (`ExecutorOptions`) and, in
Phase 13, optional memory planning, and in Phase 14 optional worker threads; the defaults below are still those of Phase 4. For the whole picture see [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).

## Interface

```cpp
Executor ex;
Status st = Executor::create(model, ex);   // validates the graph, allocates all intermediates; nothing is run
TensorView logits;
st = ex.run(input /* [1,3,224,224] */, logits);   // logits is [1,1000]
```

* `create` leaves `ex` unchanged on failure. `run` never throws; allocation failures become `StatusCode::OutOfMemory`.
* Accessors: `valid()`, `input_shape()`, `output_shape()`, `node_count()`, `storage_bytes()`.
* `Executor` is move-only; a moved-from executor is empty (`valid()` is false) and `run` on it fails cleanly.

## Architecture

Per-tensor tables indexed by tensor id, built once in `create`:

| Table | Content |
|---|---|
| `shapes_` | declared shape of every tensor (from the Model) |
| `storage_` | owned `std::vector<float>` for every non-constant, non-input, non-Reshape tensor (`MemoryStrategy::Separate`, the default) |
| `plan_`, `arena_` | with `MemoryStrategy::Planned` instead: offset and lifetime per tensor, and one 64-byte-aligned block ([PHASE13.md](PHASE13.md)) |
| `views_` | the resolved `TensorView` of every tensor, used by `run` |

Nothing depends on fixed node indices or tensor numbering: the graph is walked through `Model::nodes()` and the input and
output tensors are found by their `TensorKind`.

## Tensor resolution

| Kind | Resolved to |
|---|---|
| Constant | `Model::weight_data(id)`: used in place, never copied |
| Graph input | the caller's input view, set at the start of each `run` |
| Intermediate / graph output | the executor-owned buffer for that tensor, or its region of the arena |
| Reshape output | the Reshape input's storage with the new shape (alias, no buffer) |

## Validation in `create`

Before anything runs: empty model; every tensor shape valid; one distinct input/output pair with the right kinds; every
node has the right input count for its operator and the right attribute type; its inputs are constants, the graph input
or an earlier node's output; its output is defined exactly once; the shape inferred through the operators' own shape
helpers (`conv_output_shape`, `maxpool_output_shape`, `gemm_output_shape`, `reduce_mean_output_shape`,
`reshape_target_shape`, plus bias and Add shape checks) equals the declared shape; byte sizes are overflow-checked;
every tensor is produced.

## Validation in `run`

Executor valid; input passes `validate_view`; input shape equals `[1,3,224,224]` exactly; input does not overlap any
executor-owned buffer, the arena or the workspace (`Aliasing`). Then nodes execute in file order, each operator doing its own full validation.

## Execution

Nodes run in the order stored in the model (a valid topological order, checked in `create`). Each non-Reshape node writes
its own buffer (or arena region, which never overlaps that of a tensor still needed); Reshape only re-labels the shape. Accumulation order inside the operators is fixed, so results are
bit-for-bit deterministic between runs and between executors.

## Errors

Errors are `Status` values. Operator failures keep the operator's code and are wrapped as
`Executor: node N (Op, output tensor T): <operator message>`. On any failed run the output view is empty and all
non-constant views are cleared, so no partially computed result can be read.

## Lifetime guarantees

* The Model is not owned; it must outlive the executor and not move.
* The caller's input is read in place and never written; it must stay valid for the duration of `run` and must not
  overlap executor storage.
* The output points into executor storage: valid until the next `run` on the same executor (which overwrites it) or its
  destruction. Copy it to keep it.
* Not thread-safe; use one executor per thread (a `Model` may be shared).
* With `ExecutorOptions::threads > 1` the executor owns a pool of worker threads, started in `create` and joined by the destructor. `run` still blocks until
  the result is complete and creates no threads. Do not move or destroy an executor during its `run` ([PHASE14.md](PHASE14.md)).

## Testing

`tests/test_executor.cpp` compares every stage (stem relu/maxpool, layer1-4, avgpool, logits) with PyTorch tensors,
checks real images, repeated and interleaved runs, input immutability, aliasing, and error paths. Internals are observed
through a test-only `friend struct ExecutorInspector` defined in the test, not through a public debug API.

## Limitations

* Fixed `[1,3,224,224]` FP32 NCHW; one input, one output.
* By default intermediates are never reused: about 23 MB (22,986,656 bytes) of buffers (see `storage_bytes()`). `MemoryStrategy::Planned` needs 6,422,528
  bytes; intermediate tensors are then overwritten during a run and cannot be inspected afterwards.
* By default scalar, single-threaded kernels: slow, especially unoptimised builds.
* Unsupported-operator and missing-tensor construction errors exist in code but cannot be reached from a `Model` built by
  the loader, so they are not exercised by tests; the error-path tests corrupt the executor's declared shapes instead.
