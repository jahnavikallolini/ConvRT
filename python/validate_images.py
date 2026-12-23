"""Real-image validation: PyTorch vs ONNX Runtime (production model) on 10 images.

Input:   images/*.jpg|png + images/SOURCES.csv (filename,source_url,author,license)
Output:  artifacts/real_images/{input_XX.npy, logits_XX.npy, manifest.json}
         artifacts/reports/real_image_comparison.txt

Preprocessing (standard torchvision ResNet-18 ImageNet pipeline):
  convert to RGB -> Resize(256, bilinear, antialias, shorter side) -> CenterCrop(224)
  -> float32 in [0,1] (ToTensor) -> Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
The identical saved tensor is fed to PyTorch and ONNX Runtime.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
import torchvision
from torchvision import transforms as T
from PIL import Image
from common import ROOT, ONNX_PATH, REPORT_DIR, require_file, guard_overwrite, fail

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
REQUIRED = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-dir", type=Path, default=ROOT / "images")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "real_images")
    ap.add_argument("--report", type=Path, default=REPORT_DIR / "real_image_comparison.txt")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="write nothing; recompute tensors/logits and require bit-identical match "
                         "with the saved artifacts and manifest")
    args = ap.parse_args()

    src = args.image_dir / "SOURCES.csv"
    if not src.is_file():
        fail(f"no {src}. No images are provided with the repo; see images/README.md "
             "for what to supply (10 images with recorded source and licence).")
    rows = list(csv.DictReader(src.open(newline="", encoding="utf-8")))
    if len(rows) != REQUIRED:
        fail(f"SOURCES.csv lists {len(rows)} images; exactly {REQUIRED} required")
    for r in rows:
        if not all((r.get(k) or "").strip() for k in ("filename", "source_url", "author", "license", "sha256")):
            fail(f"incomplete provenance row: {r}")
        require_file(args.image_dir / r["filename"], "listed in SOURCES.csv (python python/fetch_images.py)")
        actual = hashlib.sha256((args.image_dir / r["filename"]).read_bytes()).hexdigest()
        if actual != r["sha256"].strip():
            fail(f"{r['filename']}: sha256 {actual} != pinned {r['sha256']} in SOURCES.csv")
    require_file(ONNX_PATH, "run python/export_resnet18.py first")
    out_files = [args.out_dir / "manifest.json"]
    if args.check:
        require_file(out_files[0], "nothing to check; run validate_images.py first")
        saved = json.loads(out_files[0].read_text())
        bad = 0
    else:
        guard_overwrite(out_files, args.force)
        args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT).eval()
    pre = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BILINEAR, antialias=True),
                     T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])

    entries, lines = [], [f"Real-image validation, {REQUIRED} images, PyTorch vs ONNX Runtime CPU EP (FP32)",
                          f"{'idx':<4}{'file':<28}{'max_abs':>11}{'mean_abs':>11}{'rmse':>11}  top1 torch/ort"]
    worst = 0.0
    for i, r in enumerate(rows):
        path = args.image_dir / r["filename"]
        img = Image.open(path).convert("RGB")
        x = pre(img).unsqueeze(0).contiguous()
        assert x.shape == (1, 3, 224, 224) and x.dtype == torch.float32
        with torch.no_grad():
            ref = model(x).numpy()
        got = sess.run(None, {"input": x.numpy()})[0]
        if args.check:
            same_in = np.array_equal(np.load(args.out_dir / f"input_{i:02d}.npy"), x.numpy())
            same_ref = np.array_equal(np.load(args.out_dir / f"logits_{i:02d}.npy"), ref)
            same_hash = saved["images"][i]["sha256"] == r["sha256"].strip()
            print(f"check {r['filename']}: input_identical={same_in} torch_logits_identical={same_ref} manifest_hash_match={same_hash}")
            bad += not (same_in and same_ref and same_hash)
        else:
            np.save(args.out_dir / f"input_{i:02d}.npy", x.numpy())
            np.save(args.out_dir / f"logits_{i:02d}.npy", ref)
        d = got.astype(np.float64) - ref.astype(np.float64)
        mx, mean, rmse = float(np.abs(d).max()), float(np.abs(d).mean()), float(np.sqrt((d ** 2).mean()))
        worst = max(worst, mx)
        t1, o1 = int(ref.argmax()), int(got.argmax())
        entries.append({"index": i, "filename": r["filename"], "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "original_size_wh": list(img.size), "source_url": r["source_url"],
                        "author": r["author"], "license": r["license"],
                        "input": f"input_{i:02d}.npy", "torch_logits": f"logits_{i:02d}.npy",
                        "torch_top1": t1, "ort_top1": o1,
                        "max_abs": mx, "mean_abs": mean, "rmse": rmse})
        lines.append(f"{i:<4}{r['filename'][:27]:<28}{mx:>11.3e}{mean:>11.3e}{rmse:>11.3e}  {t1}/{o1}")
    lines.append(f"worst max_abs: {worst:.3e}")
    if args.check:
        print("CHECK", "FAILED" if bad else "PASSED", f"({REQUIRED - bad}/{REQUIRED} images reproduce saved artifacts)")
        raise SystemExit(1 if bad else 0)
    manifest = {"dtype": "float32", "layout": "NCHW", "shape": [1, 3, 224, 224],
                "preprocessing": {"convert": "RGB", "resize": "256 (shorter side), bilinear, antialias=True",
                                  "center_crop": 224, "scale": "ToTensor: uint8/255", "mean": MEAN, "std": STD},
                "torch_version": torch.__version__, "torchvision_version": torchvision.__version__,
                "images": entries}
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    text = "\n".join(lines)
    print(text)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text + "\n")


if __name__ == "__main__":
    main()
