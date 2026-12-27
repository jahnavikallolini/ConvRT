# ConvRT reference operators and tensor views (Phase 3)

Scalar, unoptimised C++17 reference implementations of the seven operators of the `.cvrt` v1.0 operator set.
They define the correct answer that the optimised kernels of later phases are tested against, and are still the default. Source:
`src/runtime/` (`tensor.*`, `model_bridge.*`, `operators/`). Tests: `tests/test_operators.cpp`.

## Tensor representation

- **Non-owning views.** `TensorView` (read-only, `const float*`) and `MutableTensorView` (`float*`) are
  `(pointer, Shape, element count)` triples over **contiguous FP32** data. They never allocate or free. The caller
  owns the memory and must keep it alive (and unmodified, for inputs) while any view of it is in use.
  The `Model` owns weight memory (64-byte aligned); `weight_view()` returns views into it, valid while the `Model` lives.
- **Layout.** Row-major. Rank 4 is **NCHW** (activations), `[Cout,Cin,Kh,Kw]` for conv weights; rank 2 is `[rows,cols]`
  (Gemm); rank 1 is a vector (bias). Strides are not stored; `contiguous_strides(shape)` computes them.
- **`Shape`.** Fixed `rank` (1..4) plus `dims[4]` (unused entries 0). Valid shapes have every dimension >= 1 and at most
  2^40 elements; the element count is computed with overflow detection (`element_count`).
- **Validation.** `make_shape` / `make_view` validate on construction. Every operator re-validates every view it receives
  (null pointer, rank, zero dimension, count consistent with shape), because aggregates can be built by hand.
- **Errors.** Operators return a `Status` (`code` + fixed 192-byte `"<Operator>: <reason>"` message); there are no
  exceptions, no heap allocation and no global state, including on failure paths. On failure the output is untouched.
- **Attributes** are the loader's own types (`model::ConvAttrs`, `MaxPoolAttrs`, `GemmAttrs`, `ReduceMeanAttrs`,
  `ReshapeAttrs`); there is no second parameter representation.
- **Aliasing.** The output must not overlap any input. Relu and Add additionally allow exact in-place use
  (output pointer == input pointer). Partial overlap is rejected everywhere.

## Operators

All accumulate in FP32 in a fixed order, so results are bit-reproducible. `Out = floor((In + pad_begin + pad_end - dil*(K-1) - 1) / stride) + 1`.

| Operator | Computation | Supported / rejected |
|---|---|---|
| `conv` | `y[n,co,oh,ow] = bias[co] + sum_{ci,kh,kw} x[n,ci,oh*sh-pt+kh*dh, ow*sw-pl+kw*dw] * w[co,ci,kh,kw]` (cross-correlation, no kernel flip); padded positions are skipped; products summed in `(ci,kh,kw)` order, bias added last | independent strides, dilations and four pads; `group` must be 1; kernel must match the weight shape; stride/dilation >= 1; pads >= 0; empty output rejected |
| `relu` | `y = x < 0 ? 0 : x` (NaN propagates, `-0` kept) | shapes must be equal |
| `add` | `y = a + b` | shapes must be identical; **no broadcasting** |
| `maxpool` | maximum over each window starting from `-inf`; padded positions ignored | `ceil_mode` must be 0; strides, dilation, pads as for Conv; NaN inputs never win a comparison |
| `gemm` | `y[m,n] = sum_k a[m,k] * b[n,k] + c[n]`, k ascending, bias last | only `transA=0, transB=1, alpha=beta=1`; `B` is stored `[N,K]` exactly as in the `.cvrt` file |
| `reduce_mean` | `y[n,c,0,0] = (sum over h,w, row-major) / (H*W)` | only `keepdims=1`, axes `[2,3]` (the loader's normalised form), rank-4 input |
| `reshape` | returns a **view** of the same data with the target shape (no copy) | element count must be preserved; target dims >= 1 (no `0`/`-1` semantics), rank 1..4 |

`conv_output_shape` and `maxpool_output_shape` expose the output-size formula for later planning code.

Phase 10 adds two further MaxPool kernels with exactly the same semantics (`maxpool_optimised`, portable, and `maxpool_avx2`, needs AVX2) in
`operators/maxpool_kernels.h`; the original `maxpool()` stays the reference and the default. See [PHASE10.md](PHASE10.md).

## Tests

`test_operators <model.cvrt> <reference-dir>` (registered as the CTest `operators` test): tensor/shape/view tests;
per-operator tests with hand-calculated expected values (arithmetic shown in the source) and invalid-input cases;
and an integration group that loads `artifacts/model/resnet18.cvrt`, maps all 49 nodes' attributes and declared
shapes onto the runtime API, and compares stem, layer1 and the avgpool/Gemm tail against the tracked PyTorch tensors in
`artifacts/reference/ref_0` (measured max abs difference 1e-6 .. 5e-6). The integration group applies operators node by
node with a test-only dispatcher, independent of the graph executor ([EXECUTOR.md](EXECUTOR.md)).
