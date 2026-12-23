"""Compare PyTorch reference logits with ONNX Runtime (CPU EP) on the same inputs."""
import json
import numpy as np
import onnxruntime as ort
from common import ONNX_PATH, REF_DIR, REPORT_DIR, require_file


def stats(ref, got):
    d = got.astype(np.float64) - ref.astype(np.float64)
    ad = np.abs(d)
    # Relative error only where |ref| is not tiny (>1% of max |ref|), else it is meaningless.
    mask = np.abs(ref) > 0.01 * np.abs(ref).max()
    rel = (ad[mask] / np.abs(ref[mask])).max() if mask.any() else float("nan")
    return {"max_abs": float(ad.max()), "mean_abs": float(ad.mean()),
            "rmse": float(np.sqrt((d ** 2).mean())), "max_rel": float(rel),
            "rel_elems": int(mask.sum())}


def main():
    require_file(ONNX_PATH, "run python/export_resnet18.py first")
    mpath = REF_DIR / "manifest.json"
    require_file(mpath, "run python/generate_references.py first")
    manifest = json.loads(mpath.read_text())

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    lines = [f"onnxruntime {ort.__version__}, providers={sess.get_providers()}",
             "comparison: PyTorch logits vs ONNX Runtime logits"]
    worst = 0.0
    for e in manifest["references"]:
        x = np.load(REF_DIR / e["input"]["file"])
        ref = np.load(REF_DIR / e["tensors"]["logits"]["file"])
        got = sess.run(None, {in_name: x})[0]
        s = stats(ref, got)
        worst = max(worst, s["max_abs"])
        same = int(got.argmax()) == int(ref.argmax())
        lines.append(f"input {e['index']} (seed {e['seed']}): max_abs={s['max_abs']:.3e} "
                     f"mean_abs={s['mean_abs']:.3e} rmse={s['rmse']:.3e} "
                     f"max_rel={s['max_rel']:.3e} (over {s['rel_elems']} elems) top1_match={same}")
    lines.append(f"worst max_abs over all inputs: {worst:.3e}  (target ~1e-4: "
                 f"{'met' if worst <= 1e-4 else 'NOT met'})")
    lines.append("note: only final logits are compared; intermediates exist only on the PyTorch side.")
    text = "\n".join(lines)
    print(text)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "comparison.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
