# ConvRT

Fixed-shape CPU inference runtime for ResNet-18 (C++17, MSVC, CMake, Ninja).
Currently at **Phase 0**: scaffolding and environment probe only.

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

### B. Real-image validation (workflow implemented; NOT yet run on real images)
The repo contains no images and none are downloaded automatically. Supply 10
images in `images/` with a fully filled `images/SOURCES.csv`
(`filename,source_url,author,license`); see `images/README.md`. Then run
`python python/validate_images.py`.

Preprocessing: RGB -> Resize 256 (shorter side, bilinear, antialias) -> CenterCrop 224
-> /255 -> Normalize mean [0.485,0.456,0.406], std [0.229,0.224,0.225]; FP32 NCHW.
Outputs: `artifacts/real_images/input_XX.npy`, `logits_XX.npy` (PyTorch),
`manifest.json` (file names, SHA-256, source, author, licence, preprocessing, per-image
errors) and `artifacts/reports/real_image_comparison.txt`.

The script itself was exercised only with 10 procedurally generated noise images in a
scratch directory (mechanics check; not real-image evidence, nothing saved in the repo).
No real-image numerical results exist yet.
