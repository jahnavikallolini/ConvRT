"""Report ONNX graph statistics; writes artifacts/reports/onnx_graph.txt."""
import io
from collections import Counter
import numpy as np
import onnx
from common import ONNX_PATH, REPORT_DIR, require_file

EXPECTED_OPS = {"Conv", "BatchNormalization", "Relu", "Add", "MaxPool",
                "GlobalAveragePool", "Flatten", "Gemm"}


def dims(vi):
    return [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?")
            for d in vi.type.tensor_type.shape.dim]


def main():
    require_file(ONNX_PATH, "run python/export_resnet18.py first")
    m = onnx.load(str(ONNX_PATH))
    out = io.StringIO()
    p = lambda *a: print(*a, file=out)

    g = m.graph
    ops = Counter(n.op_type for n in g.node)
    p(f"model: {ONNX_PATH.name}  opset: {[(o.domain or 'ai.onnx', o.version) for o in m.opset_import]}")
    p(f"nodes: {len(g.node)}")
    p("operator counts:")
    for op, c in sorted(ops.items(), key=lambda kv: (-kv[1], kv[0])):
        p(f"  {op:22s} {c}")

    init_names = {i.name for i in g.initializer}
    p("inputs:")
    for i in g.input:
        if i.name not in init_names:
            p(f"  {i.name}: {dims(i)}")
    p("outputs:")
    for o in g.output:
        p(f"  {o.name}: {dims(o)}")

    total = sum(int(np.prod(i.dims)) if i.dims else 1 for i in g.initializer)
    p(f"initializers: {len(g.initializer)}  total stored values: {total}")

    p("\nfindings:")
    unexpected = sorted(set(ops) - EXPECTED_OPS)
    p(f"  operators outside the expected set: {unexpected or 'none'}")
    dyn = [(v.name, dims(v)) for v in list(g.input) + list(g.output)
           if any(not isinstance(d, int) for d in dims(v))]
    dyn += [(v.name, dims(v)) for v in g.value_info if any(not isinstance(d, int) for d in dims(v))]
    p(f"  dynamic dimensions: {dyn or 'none'}")
    nconv, nbn = ops.get("Conv", 0), ops.get("BatchNormalization", 0)
    convs_bias = sum(1 for n in g.node if n.op_type == "Conv" and len(n.input) == 3)
    if nbn == 0:
        p(f"  BatchNormalization: 0 nodes; {convs_bias}/{nconv} Conv nodes carry a bias input "
          f"=> BN appears folded into Conv by the exporter")
    else:
        p(f"  BatchNormalization: {nbn} nodes remain (not folded); Conv with bias: {convs_bias}/{nconv}")

    p("\nnode list (op, inputs-that-are-not-initializers -> outputs):")
    for n in g.node:
        ins = [i for i in n.input if i not in init_names]
        p(f"  {n.op_type:20s} {ins} -> {list(n.output)}")

    text = out.getvalue()
    print(text)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "onnx_graph.txt").write_text(text)


if __name__ == "__main__":
    main()
