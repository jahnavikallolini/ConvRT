"""Export pretrained torchvision ResNet-18 to ONNX (opset 18, fixed 1x3x224x224, FP32)."""
import argparse
import onnx
import torch
import torchvision
from common import ONNX_PATH, INPUT_SHAPE, guard_overwrite, fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing model")
    args = ap.parse_args()
    guard_overwrite([ONNX_PATH], args.force)
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)

    weights = torchvision.models.ResNet18_Weights.DEFAULT
    model = torchvision.models.resnet18(weights=weights).eval()
    print("parameters:", sum(p.numel() for p in model.parameters()))

    example = torch.zeros(INPUT_SHAPE, dtype=torch.float32)
    try:
        # dynamo=True is the modern exporter; no dynamic_shapes => fully static shapes.
        prog = torch.onnx.export(model, (example,), dynamo=True, opset_version=18,
                                 input_names=["input"], output_names=["logits"])
        prog.save(str(ONNX_PATH), external_data=False)  # single self-contained file
    except Exception as e:  # report clearly, leave no half-written file
        ONNX_PATH.unlink(missing_ok=True)
        fail(f"ONNX export failed: {type(e).__name__}: {e}")

    m = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(m)
    print(f"saved {ONNX_PATH} ({ONNX_PATH.stat().st_size} bytes); "
          f"opset={[(o.domain, o.version) for o in m.opset_import]}; check_model OK")


if __name__ == "__main__":
    main()
