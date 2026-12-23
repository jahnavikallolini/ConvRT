"""Stage-by-stage PyTorch vs ONNX Runtime comparison.

Builds a SEPARATE validation model (artifacts/model/resnet18_validation.onnx)
from the production model by appending existing intermediate tensors to the
graph outputs. The production model file is only read, never written.

Stage tensors are located from graph structure (not hardcoded names):
  stem_relu    output of the Relu that consumes the first Conv
  stem_maxpool output of the (only) MaxPool
  layerK       output of the 2K-th Relu whose input is produced by an Add
               (each BasicBlock ends in Add -> Relu; 2 blocks per stage)
  avgpool      output of ReduceMean (global average pool, keepdims)
  logits       output of Gemm
Each located tensor is then checked against the PyTorch reference shape, and
layer1-3 ends are checked to feed two Convs (next block's conv + downsample).
"""
import argparse
import json
import numpy as np
import onnx
from onnx import shape_inference
import onnxruntime as ort
from common import ONNX_PATH, MODEL_DIR, REF_DIR, REPORT_DIR, require_file, guard_overwrite, fail

VALIDATION_PATH = MODEL_DIR / "resnet18_validation.onnx"
STAGES = ["stem_relu", "stem_maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "logits"]


def locate_stage_tensors(graph):
    producer = {o: n for n in graph.node for o in n.output}
    consumers = {}
    for n in graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)

    first_conv = next(n for n in graph.node if n.op_type == "Conv")
    stem_relu = [n for n in consumers[first_conv.output[0]] if n.op_type == "Relu"]
    maxpools = [n for n in graph.node if n.op_type == "MaxPool"]
    add_relus = [n for n in graph.node if n.op_type == "Relu"
                 and producer.get(n.input[0]) is not None and producer[n.input[0]].op_type == "Add"]
    means = [n for n in graph.node if n.op_type == "ReduceMean"]
    gemms = [n for n in graph.node if n.op_type == "Gemm"]
    if not (len(stem_relu) == 1 and len(maxpools) == 1 and len(add_relus) == 8
            and len(means) == 1 and len(gemms) == 1):
        fail("graph structure differs from expected ResNet-18 pattern; refusing to guess")

    names = {"stem_relu": stem_relu[0].output[0], "stem_maxpool": maxpools[0].output[0],
             "avgpool": means[0].output[0], "logits": gemms[0].output[0]}
    for k in range(4):
        end = add_relus[2 * k + 1]
        n_cons = len(consumers[end.output[0]])
        want_op = "ReduceMean" if k == 3 else "Conv"
        ops = {c.op_type for c in consumers[end.output[0]]}
        if ops != {want_op} or (k < 3 and n_cons != 2):
            fail(f"layer{k+1} end {end.output[0]} has unexpected consumers {ops} x{n_cons}")
        names[f"layer{k+1}"] = end.output[0]
    return names


def build_validation_model(force):
    require_file(ONNX_PATH, "run python/export_resnet18.py first")
    m = onnx.load(str(ONNX_PATH))
    names = locate_stage_tensors(m.graph)
    inferred = shape_inference.infer_shapes(m)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in inferred.graph.value_info}
    shapes.update({o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in m.graph.output})
    manifest = json.loads((REF_DIR / "manifest.json").read_text())
    for st in STAGES:  # verify shapes against the PyTorch reference
        want = manifest["references"][0]["tensors"][st]["shape"]
        if shapes[names[st]] != want:
            fail(f"{st}: onnx tensor {names[st]} shape {shapes[names[st]]} != torch {want}")
    guard_overwrite([VALIDATION_PATH], force)
    existing = {o.name for o in m.graph.output}
    for st in STAGES:
        if names[st] not in existing:
            m.graph.output.append(onnx.helper.make_tensor_value_info(
                names[st], onnx.TensorProto.FLOAT, shapes[names[st]]))
    onnx.checker.check_model(m)
    onnx.save(m, str(VALIDATION_PATH))
    return names


def stats(ref, got):
    d = got.astype(np.float64) - ref.astype(np.float64)
    return float(np.abs(d).max()), float(np.abs(d).mean()), float(np.sqrt((d ** 2).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild the validation model")
    args = ap.parse_args()
    require_file(REF_DIR / "manifest.json", "run python/generate_references.py first")
    names = None
    if VALIDATION_PATH.exists() and not args.force:
        names = locate_stage_tensors(onnx.load(str(VALIDATION_PATH)).graph)
        print(f"reusing existing {VALIDATION_PATH.name} (use --force to rebuild)")
    else:
        names = build_validation_model(args.force)
        print(f"wrote {VALIDATION_PATH}")
    manifest = json.loads((REF_DIR / "manifest.json").read_text())

    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(VALIDATION_PATH), so, providers=["CPUExecutionProvider"])
    out_names = [names[s] for s in STAGES]
    lines = ["Synthetic-input intermediate validation (PyTorch vs ONNX Runtime CPU EP, FP32)",
             "stage -> onnx tensor: " + ", ".join(f"{s}={names[s]}" for s in STAGES), ""]
    lines.append(f"{'input':<6}{'stage':<14}{'max_abs':>11}{'mean_abs':>11}{'rmse':>11}  shape")
    worst = {}
    for e in manifest["references"]:
        x = np.load(REF_DIR / e["input"]["file"])
        outs = sess.run(out_names, {"input": x})
        for st, got in zip(STAGES, outs):
            ref = np.load(REF_DIR / e["tensors"][st]["file"])
            if ref.shape != got.shape:
                fail(f"{st}: shape {got.shape} vs {ref.shape}")
            mx, mean, rmse = stats(ref, got)
            worst[st] = max(worst.get(st, 0), mx)
            lines.append(f"{e['index']:<6}{st:<14}{mx:>11.3e}{mean:>11.3e}{rmse:>11.3e}  {list(ref.shape)}")
    lines += ["", "worst max_abs per stage over all inputs:"]
    lines += [f"  {s:<14}{worst[s]:.3e}" for s in STAGES]
    text = "\n".join(lines)
    print(text)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "intermediate_comparison.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
