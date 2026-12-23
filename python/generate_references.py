"""Generate deterministic inputs and PyTorch reference tensors.

Layout (all .npy, float32, C-contiguous, NCHW, loadable by numpy.load; a .npy
file is a small header followed by raw little-endian data):
  artifacts/reference/input_<i>.npy                 model input
  artifacts/reference/ref_<i>/<tensor>.npy          logits + intermediates
  artifacts/reference/manifest.json                 names, shapes, files, seeds

Preprocessing: inputs are NOT images. They are N(0,1) random tensors, i.e. what
the network sees *after* ImageNet normalisation. No resize/crop/mean/std is done.
"""
import argparse
import json
import numpy as np
import torch
import torchvision
from common import (REF_DIR, INPUT_SHAPE, INPUT_SEEDS, guard_overwrite)

# Module name in torchvision resnet18 -> reference tensor name.
CAPTURE = {
    "relu": "stem_relu",        # after conv1+bn1+relu, 64x112x112
    "maxpool": "stem_maxpool",  # 64x56x56
    "layer1": "layer1", "layer2": "layer2", "layer3": "layer3", "layer4": "layer4",
    "avgpool": "avgpool",       # adaptive avg pool, 512x1x1
    "fc": "logits",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    manifest_path = REF_DIR / "manifest.json"
    guard_overwrite([manifest_path] + [REF_DIR / f"input_{i}.npy" for i in range(len(INPUT_SEEDS))],
                    args.force)

    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT).eval()
    captured = {}
    for mod_name, tname in CAPTURE.items():
        # Note: model.relu is only called once (after bn1); block relus are separate modules.
        getattr(model, mod_name).register_forward_hook(
            lambda m, i, o, t=tname: captured.__setitem__(t, o.detach().clone()))

    entries = []
    for idx, seed in enumerate(INPUT_SEEDS):
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn(INPUT_SHAPE, generator=gen, dtype=torch.float32)
        captured.clear()
        with torch.no_grad():
            y = model(x)
        assert torch.equal(y, captured["logits"])

        d = REF_DIR / f"ref_{idx}"
        d.mkdir(parents=True, exist_ok=True)
        np.save(REF_DIR / f"input_{idx}.npy", x.numpy())
        tensors = {}
        for name, t in captured.items():
            np.save(d / f"{name}.npy", t.numpy())
            tensors[name] = {"file": f"ref_{idx}/{name}.npy", "shape": list(t.shape)}
        entries.append({"index": idx, "seed": seed, "distribution": "randn",
                        "input": {"file": f"input_{idx}.npy", "shape": list(x.shape)},
                        "tensors": tensors, "top1": int(y.argmax())})
        print(f"input {idx} (seed {seed}): top1={int(y.argmax())}, "
              f"tensors={', '.join(f'{k}{list(v.shape)}' for k, v in captured.items())}")

    manifest = {"dtype": "float32", "layout": "NCHW", "format": "numpy .npy",
                "torch_version": torch.__version__,
                "preprocessing": "none; inputs are standard-normal tensors (already 'normalised')",
                "references": entries}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print("wrote", manifest_path)


if __name__ == "__main__":
    main()
