"""Shared paths and helpers for the ConvRT Phase 1 scripts."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "artifacts" / "model"
REF_DIR = ROOT / "artifacts" / "reference"
REPORT_DIR = ROOT / "artifacts" / "reports"
ONNX_PATH = MODEL_DIR / "resnet18.onnx"
INPUT_SHAPE = (1, 3, 224, 224)
# Seeds for the reference inputs; one input per seed.
INPUT_SEEDS = (0, 1, 2)


def fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def require_file(path, hint):
    if not Path(path).is_file():
        fail(f"missing {path}\n  {hint}")


def guard_overwrite(paths, force):
    """Refuse to overwrite existing artifacts unless --force was given."""
    existing = [p for p in paths if Path(p).exists()]
    if existing and not force:
        fail("would overwrite existing artifacts (re-run with --force):\n  "
             + "\n  ".join(str(p) for p in existing))
    if existing:
        print("NOTE: --force given, overwriting: " + ", ".join(p.name for p in existing))
