"""Convert the ResNet-18 ONNX model to the ConvRT `.cvrt` v1.0 binary format.

Authoritative spec: docs/CVRT_FORMAT.md. Output is deterministic (spec 12.1): the same ONNX
bytes always give byte-identical output regardless of output path or working directory.

Usage: python python/convert_to_cvrt.py [--onnx IN.onnx] [--out OUT.cvrt] [--force]
Default: artifacts/model/resnet18.onnx -> artifacts/model/resnet18.cvrt
After writing, the file is re-read and run through python/validate_cvrt.py (incl. G5).
"""
import argparse
import hashlib
import os
import struct
import sys
import zlib
from pathlib import Path

import onnx
from google.protobuf.message import DecodeError
from onnx import TensorProto, checker

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, ONNX_PATH, fail  # noqa: E402
import validate_cvrt as V  # noqa: E402  (validator is used only AFTER the file is written, and for G5 on the ONNX-derived records)

DEFAULT_OUT = ROOT / "artifacts" / "model" / "resnet18.cvrt"
MODEL_NAME = "resnet18"
OP_ID = {"Conv": 1, "Relu": 2, "Add": 3, "MaxPool": 4, "Gemm": 5, "ReduceMean": 6, "Reshape": 7}
ALLOWED_ATTRS = {
    "Conv": {"kernel_shape", "group", "auto_pad", "dilations", "strides", "pads"},
    "MaxPool": {"kernel_shape", "strides", "dilations", "auto_pad", "pads", "ceil_mode", "storage_order"},
    "Gemm": {"transA", "transB", "alpha", "beta"},
    "ReduceMean": {"keepdims", "noop_with_empty_axes"},
    "Reshape": {"allowzero"},
    "Relu": set(), "Add": set(),
}
ALIGN = 64


class ConvertError(Exception):
    pass


def al(x):
    return (x + ALIGN - 1) // ALIGN * ALIGN


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def attrs_of(node):
    got = {}
    for a in node.attribute:
        if a.name in got:
            raise ConvertError(f"{node.name}: duplicate attribute {a.name}")
        if a.type == onnx.AttributeProto.INT:
            got[a.name] = a.i
        elif a.type == onnx.AttributeProto.FLOAT:
            got[a.name] = a.f
        elif a.type == onnx.AttributeProto.STRING:
            got[a.name] = a.s.decode()
        elif a.type == onnx.AttributeProto.INTS:
            got[a.name] = list(a.ints)
        else:
            raise ConvertError(f"{node.name}: unsupported attribute type for {a.name}")
    extra = set(got) - ALLOWED_ATTRS[node.op_type]
    if extra:
        raise ConvertError(f"{node.name} ({node.op_type}): unsupported attributes {sorted(extra)}")
    return got


def int64_const(init, name, what):
    if name not in init or init[name].data_type != TensorProto.INT64:
        raise ConvertError(f"{what}: expected an INT64 initializer, got {name!r}")
    t = init[name]
    if not t.raw_data:
        raise ConvertError(f"{what}: INT64 initializer without raw_data")
    if len(t.raw_data) % 8 != 0:
        raise ConvertError(f"{what}: INT64 initializer {name!r} has {len(t.raw_data)} bytes of raw_data, "
                           "which is not a multiple of 8")
    return list(struct.unpack(f"<{len(t.raw_data) // 8}q", t.raw_data))


def node_attr_words(node, a, init, in_rank):
    """Return (12 attribute words, number of tensor inputs) per spec section 9."""
    op = node.op_type
    w = [0] * 12
    if op in ("Conv", "MaxPool"):
        if a.get("auto_pad", "NOTSET") != "NOTSET":
            raise ConvertError(f"{node.name}: auto_pad must be NOTSET")
        if "kernel_shape" not in a:
            raise ConvertError(f"{node.name or node.op_type}: missing required attribute kernel_shape")
        k, s, d, p = a["kernel_shape"], a.get("strides", [1, 1]), a.get("dilations", [1, 1]), a.get("pads", [0, 0, 0, 0])
        if not (len(k) == len(s) == len(d) == 2 and len(p) == 4):
            raise ConvertError(f"{node.name}: only 2-D kernels supported")
        # ONNX pads = [top, left, bottom, right] = x1_begin, x2_begin, x1_end, x2_end
        w[:10] = [k[0], k[1], s[0], s[1], p[0], p[1], p[2], p[3], d[0], d[1]]
        if op == "Conv":
            w[10] = a.get("group", 1)
        else:
            w[10] = a.get("ceil_mode", 0)
            if a.get("storage_order", 0) != 0:
                raise ConvertError(f"{node.name}: storage_order must be 0")
    elif op == "Gemm":
        w[:4] = [a.get("transA", 0), a.get("transB", 0), f32_bits(a.get("alpha", 1.0)), f32_bits(a.get("beta", 1.0))]
    elif op == "ReduceMean":
        if a.get("noop_with_empty_axes", 0) != 0:
            raise ConvertError(f"{node.name}: noop_with_empty_axes must be 0")
        if len(node.input) != 2:
            raise ConvertError(f"{node.name}: ReduceMean needs an axes input (opset 18)")
        axes = int64_const(init, node.input[1], f"{node.name} axes")
        norm = sorted({ax + in_rank if ax < 0 else ax for ax in axes})
        if len(norm) != len(axes) or not norm or len(norm) > 4 or any(not 0 <= ax < in_rank for ax in norm):
            raise ConvertError(f"{node.name}: bad axes {axes}")
        w[0], w[1] = a.get("keepdims", 1), len(norm)
        w[2:2 + len(norm)] = norm
    elif op == "Reshape":
        if len(node.input) != 2:
            raise ConvertError(f"{node.name}: Reshape needs a shape input")
        dims = int64_const(init, node.input[1], f"{node.name} shape")
        if not 1 <= len(dims) <= 4 or any(d < 1 for d in dims):
            raise ConvertError(f"{node.name}: Reshape target {dims} must have 1-4 dims, all >= 1 (no 0/-1)")
        w[0] = len(dims)
        w[1:1 + len(dims)] = dims
    return w


def build_model(onnx_bytes):
    """Stage A+B: parse, validate and build the canonical internal representation."""
    m = onnx.load_from_string(onnx_bytes)
    checker.check_model(m)
    g = m.graph
    if any(i.data_location == TensorProto.EXTERNAL for i in g.initializer):
        raise ConvertError("external-data initializers are not supported")
    init = {i.name: i for i in g.initializer}
    real_inputs = [i for i in g.input if i.name not in init]
    if len(g.node) == 0:
        raise ConvertError("graph has no nodes")
    if len(real_inputs) != 1 or len(g.output) != 1:
        raise ConvertError("graph must have exactly one input and one output")
    dims_of = lambda vi: [d.dim_value if d.HasField("dim_value") else None for d in vi.type.tensor_type.shape.dim]
    shapes = {v.name: (v.type.tensor_type.elem_type, dims_of(v)) for v in list(g.value_info) + list(g.input) + list(g.output)}
    for nm, (et, dims) in shapes.items():
        if nm in init:
            continue
        if et != TensorProto.FLOAT or not dims or any(d is None or d < 1 for d in dims):
            raise ConvertError(f"tensor {nm!r}: must be FP32 with static positive dims, got elem_type={et} dims={dims}")
    in_name, out_name = real_inputs[0].name, g.output[0].name

    unsupported = sorted({n.op_type for n in g.node} - set(OP_ID))
    if unsupported:
        raise ConvertError(f"unsupported operators: {unsupported}")

    # --- tensor id assignment (spec section 8): input, constants by first use, node outputs
    ids = {in_name: 0}
    const_names, folded = [], set()
    for n in g.node:
        for pos, i in enumerate(n.input):
            if n.op_type in ("ReduceMean", "Reshape") and pos == 1:
                folded.add(i)           # INT64 constants folded into attributes
                continue
            if i in init and i not in ids:
                ids[i] = len(ids); const_names.append(i)
    for n in g.node:
        if len(n.output) != 1:
            raise ConvertError(f"{n.name}: multiple outputs unsupported")
    arity = {"Conv": 3, "Relu": 1, "Add": 2, "MaxPool": 1, "Gemm": 3, "ReduceMean": 2, "Reshape": 2}
    for n in g.node:
        if len(n.input) != arity[n.op_type]:
            raise ConvertError(f"{n.name or n.op_type}: {n.op_type} must have {arity[n.op_type]} inputs, found {len(n.input)}")
    for k, n in enumerate(g.node):
        ids[n.output[0]] = len(ids)
    if len(ids) != 1 + len(const_names) + len(g.node) or len(ids) != len(set(ids)):
        raise ConvertError("tensor name collision")
    unused = [i.name for i in g.initializer if i.name not in ids and i.name not in folded]
    if unused:
        raise ConvertError(f"initializers not used by any node: {unused}")
    # graph connectivity sanity (no silent reordering): every input must already be produced
    seen = {in_name} | set(init)
    for n in g.node:
        for i in n.input:
            if i not in seen:
                raise ConvertError(f"{n.name}: input {i!r} used before it is produced (node order is kept, not reordered)")
        seen.add(n.output[0])
    if out_name != g.node[-1].output[0]:
        raise ConvertError("graph output must be the last node's output")

    tensors = []
    names = [None] * len(ids)
    for nm, i in ids.items():
        names[i] = nm
    for i, nm in enumerate(names):
        if nm in init:
            t = init[nm]
            if t.data_type != TensorProto.FLOAT or not t.raw_data:
                raise ConvertError(f"constant {nm!r}: must be FP32 with raw_data (no float_data / other dtypes)")
            dims = list(t.dims)
            ne = 1
            for d in dims:
                ne *= d
            if len(t.raw_data) != ne * 4:
                raise ConvertError(f"constant {nm!r}: raw_data size {len(t.raw_data)} != {ne}*4")
            tensors.append(dict(name=nm, dtype=1, kind=3, dims=dims, raw=t.raw_data))
        else:
            kind = 1 if i == 0 else 2 if nm == out_name else 4
            if nm not in shapes:
                raise ConvertError(f"tensor {nm!r} has no static shape information (run ONNX shape inference first)")
            tensors.append(dict(name=nm, dtype=1, kind=kind, dims=shapes[nm][1], raw=None))
    nodes = []
    for k, n in enumerate(g.node):
        a = attrs_of(n)
        words = node_attr_words(n, a, init, len(tensors[ids[n.input[0]]]["dims"]))
        data_inputs = [i for p, i in enumerate(n.input) if not (n.op_type in ("ReduceMean", "Reshape") and p == 1)]
        nodes.append(dict(op=OP_ID[n.op_type], name=n.name, inputs=[ids[i] for i in data_inputs],
                          outputs=[ids[n.output[0]]], attrs=words))
    return tensors, nodes, ids


def check_resnet18(tensors, nodes):
    """Stage A: expected ResNet-18 structure (spec G5) checked on the ONNX-derived records."""
    hdr = dict(tensor_count=len(tensors), node_count=len(nodes), input_tensor_id=0, output_tensor_id=len(tensors) - 1,
               preproc_kind=1, preproc_resize_short=256, preproc_crop=224,
               preproc_mean=(0.485, 0.456, 0.406), preproc_std=(0.229, 0.224, 0.225), weight_alignment=64)
    try:
        V.check_g5(hdr, tensors, nodes)
    except V.CvrtError as e:
        raise ConvertError(f"source graph is not the expected ResNet-18: {e}")


def serialize(onnx_bytes, tensors, nodes):
    """Stage C+D: assemble the file image."""
    # strings: model name, tensor names in id order, node names in index order; no dedup, no padding
    strings = bytearray()
    def add(s):
        raw = s.encode("utf-8")
        if not raw:
            return 0, 0
        if len(raw) > 255 or b"\x00" in raw:
            raise ConvertError(f"bad name {s!r}")
        off = len(strings); strings.extend(raw); return off, len(raw)
    name_ref = add(MODEL_NAME)
    t_refs = [add(t["name"]) for t in tensors]
    n_refs = [add(n["name"]) for n in nodes]
    if len({t["name"] for t in tensors}) != len(tensors) or any(r[1] == 0 for r in t_refs):
        raise ConvertError("tensor names must be unique and non-empty")

    # weights: tensor-id order, each at the next multiple of 64
    woff, weights, cur = {}, bytearray(), 0
    for i, t in enumerate(tensors):
        if t["kind"] == 3:
            woff[i] = cur
            weights += t["raw"] + bytes(al(len(t["raw"])) - len(t["raw"]))
            cur = len(weights)

    tens = bytearray()
    for i, t in enumerate(tensors):
        d = t["dims"] + [0] * (4 - len(t["dims"]))
        ne = 1
        for x in t["dims"]:
            ne *= x
        const = t["kind"] == 3
        tens += struct.pack(V.TENSOR_FMT, i, t_refs[i][0], t_refs[i][1], 1, t["kind"], len(t["dims"]), *d,
                            woff[i] if const else V.U64_NONE, ne * 4 if const else 0, ne, 0)
    nod = bytearray()
    for k, n in enumerate(nodes):
        ins = n["inputs"] + [V.U32_NONE] * (3 - len(n["inputs"]))
        nod += struct.pack(V.NODE_FMT, k, n["op"], n_refs[k][0], n_refs[k][1], len(n["inputs"]), 1, *ins,
                           n["outputs"][0], V.U32_NONE, 0, *n["attrs"])
    digest = struct.pack(V.DIGEST_FMT, 1, 32, len(onnx_bytes), hashlib.sha256(onnx_bytes).digest())

    # layout: header(128) + directory(5x32) -> sections in file order, each at a multiple of 64
    order = [(1, bytes(strings), 0, 0, 1), (2, bytes(tens), len(tensors), 64, 1), (3, bytes(nod), len(nodes), 96, 1),
             (5, digest, 0, 0, 0), (4, bytes(weights), 0, 0, 1)]
    off = al(128 + 5 * 32)
    entries, placed = [], []
    for sid, body, count, rsize, req in order:
        entries.append((sid, req, off, len(body), count, rsize)); placed.append((off, body))
        off = al(off + len(body))
    file_size = off
    buf = bytearray(file_size)
    for o, body in placed:
        buf[o:o + len(body)] = body
    for i, e in enumerate(entries):
        struct.pack_into(V.DIR_FMT, buf, 128 + 32 * i, *e)
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    struct.pack_into(V.HEADER_FMT, buf, 0, V.MAGIC, 1, 0, 128, file_size, 0x01020304, 1, 128, 5, 32,
                     len(tensors), len(nodes), 0, len(tensors) - 1, name_ref[0], name_ref[1], 1, 256, 224,
                     *mean, *std, ALIGN, 0, bytes(16))
    # CRC last, over the complete file with the CRC field zero
    struct.pack_into("<I", buf, 108, zlib.crc32(bytes(buf)) & 0xFFFFFFFF)
    return bytes(buf)


def convert(onnx_path):
    onnx_bytes = Path(onnx_path).read_bytes()
    tensors, nodes, _ = build_model(onnx_bytes)
    check_resnet18(tensors, nodes)
    return serialize(onnx_bytes, tensors, nodes), onnx_bytes


def same_file(a, b):
    """True if both paths refer to the same file (resolved paths, or same inode/volume file if both exist)."""
    ra, rb = Path(a).resolve(), Path(b).resolve()
    if os.path.normcase(str(ra)) == os.path.normcase(str(rb)):
        return True
    try:
        return os.path.exists(a) and os.path.exists(b) and os.path.samefile(a, b)
    except OSError:
        return False


# Failures that are expected for bad *input data*; anything else is a programming error and keeps its traceback.
EXPECTED_ERRORS = (ConvertError, V.CvrtError, DecodeError, checker.ValidationError)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--onnx", type=Path, default=ONNX_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = ap.parse_args()
    if not args.onnx.is_file():
        fail(f"missing {args.onnx}")
    if same_file(args.onnx, args.out):
        fail(f"refusing to write the output over the source ONNX file ({args.onnx}); choose a different --out")
    if args.out.exists() and not args.force:
        fail(f"{args.out} exists; use --force to overwrite")
    try:
        data, onnx_bytes = convert(args.onnx)
        # independent re-validation of the serialized bytes (canonical mode) before anything is written
        V.validate_bytes(data, verify_crc=True, strict=True)
    except EXPECTED_ERRORS as e:
        fail(f"conversion failed: {type(e).__name__}: {e}")
    except OSError as e:
        fail(f"cannot read input: {e}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    V.validate_file(args.out, verify_crc=True, source_onnx=args.onnx, strict=True)
    print(f"wrote {args.out} ({len(data)} bytes); re-read and validated OK (canonical mode)")


if __name__ == "__main__":
    main()
