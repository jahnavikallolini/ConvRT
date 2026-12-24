"""Independent validator for `.cvrt` v1.0 files (docs/CVRT_FORMAT.md).

It parses the serialized bytes with its own struct layouts (it does not import the
converter) and implements the loader checks of spec section 11 (H, S, T, N, G, D checks),
plus P1 (padding and reserved bytes are zero) and G5 (mandatory ResNet-18 structure).

Usage:  python python/validate_cvrt.py FILE.cvrt [--no-crc] [--source-onnx FILE.onnx]
Exit code 0 = valid, 1 = rejected (first failing check is printed as "[CHECK] message").
"""
import argparse
import hashlib
import math
import struct
import sys
import zlib
from pathlib import Path

MAGIC = bytes([0x89, 0x43, 0x56, 0x52, 0x54, 0x0D, 0x0A, 0x1A])
U32_NONE = 0xFFFFFFFF
U64_NONE = 0xFFFFFFFFFFFFFFFF
OPS = {1: "Conv", 2: "Relu", 3: "Add", 4: "MaxPool", 5: "Gemm", 6: "ReduceMean", 7: "Reshape"}
ARITY = {1: 3, 2: 1, 3: 2, 4: 1, 5: 3, 6: 1, 7: 1}
HEADER_FMT = "<8sHHIQIIQIIIIIIIIIHH3f3fII16s"
DIR_FMT = "<IIQQII"
TENSOR_FMT = "<IIIIII4IQQII"
NODE_FMT = "<IIIIII3I2II12i"
DIGEST_FMT = "<IIQ32s"
for _f, _n in ((HEADER_FMT, 128), (DIR_FMT, 32), (TENSOR_FMT, 64), (NODE_FMT, 96), (DIGEST_FMT, 48)):
    assert struct.calcsize(_f) == _n


class CvrtError(Exception):
    def __init__(self, check, msg):
        super().__init__(f"[{check}] {msg}")
        self.check = check


def need(cond, check, msg):
    if not cond:
        raise CvrtError(check, msg)


def al64(x):
    return (x + 63) // 64 * 64


def utf8_name(strings, off, length, check, what, allow_empty=False):
    if length == 0:
        need(allow_empty and off == 0, check, f"{what}: empty name not allowed (or offset != 0)")
        return ""
    need(length <= 255, check, f"{what}: name longer than 255")
    need(off + length <= len(strings), check, f"{what}: name range outside STRINGS")
    raw = strings[off:off + length]
    need(b"\x00" not in raw, check, f"{what}: NUL in name")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise CvrtError(check, f"{what}: invalid UTF-8")


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


# ----------------------------------------------------------------------------- G5
def expected_resnet18():
    """Expected nodes [(op, [input refs], attrs, out_dims)] and constant dims, from the
    architecture alone (spec 11.1). Input refs: 'input', ('node', k) or ('const', n)
    where constants are numbered in order of first use."""
    nodes, consts = [], []
    new_const = lambda dims: (consts.append(dims), ("const", len(consts) - 1))[1]

    def conv(x, cin, cout, k, s, p, out):
        w = new_const([cout, cin, k, k]); b = new_const([cout])
        nodes.append((1, [x, w, b], [k, k, s, s, p, p, p, p, 1, 1, 1, 0], out))
        return ("node", len(nodes) - 1)

    def simple(op, ins, attrs, out):
        nodes.append((op, ins, attrs, out)); return ("node", len(nodes) - 1)

    x = conv("input", 3, 64, 7, 2, 3, [1, 64, 112, 112])
    x = simple(2, [x], [0] * 12, [1, 64, 112, 112])
    x = simple(4, [x], [3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0], [1, 64, 56, 56])
    cprev = 64
    for C, H in zip((64, 128, 256, 512), (56, 28, 14, 7)):
        for blk in range(2):
            inp = x
            down = C != 64 and blk == 0
            out = [1, C, H, H]
            a = conv(inp, cprev if blk == 0 else C, C, 3, 2 if down else 1, 1, out)
            a = simple(2, [a], [0] * 12, out)
            a = conv(a, C, C, 3, 1, 1, out)
            skip = inp
            if down:
                skip = conv(inp, cprev, C, 1, 2, 0, out)
            x = simple(3, [a, skip], [0] * 12, out)
            x = simple(2, [x], [0] * 12, out)
        cprev = C
    x = simple(6, [x], [1, 2, 2, 3] + [0] * 8, [1, 512, 1, 1])
    x = simple(7, [x], [2, 1, 512] + [0] * 9, [1, 512])
    w = new_const([1000, 512]); b = new_const([1000])
    simple(5, [x, w, b], [0, 1, f32_bits(1.0), f32_bits(1.0)] + [0] * 8, [1, 1000])
    return nodes, consts


def check_g5(hdr, tensors, nodes):
    """tensors: list of dicts(name, dtype, kind, dims, ...); nodes: list of dicts(op, inputs, outputs, attrs)."""
    exp_nodes, exp_consts = expected_resnet18()
    need(len(exp_nodes) == 49 and len(exp_consts) == 42, "G5", "internal expectation table broken")
    need(hdr["tensor_count"] == 92 and hdr["node_count"] == 49, "G5", "counts must be 92 tensors / 49 nodes")
    need(hdr["input_tensor_id"] == 0 and hdr["output_tensor_id"] == 91, "G5", "input id must be 0 and output id 91")
    need(hdr["preproc_kind"] == 1 and hdr["preproc_resize_short"] == 256 and hdr["preproc_crop"] == 224
         and [f32_bits(v) for v in hdr["preproc_mean"]] == [f32_bits(v) for v in (0.485, 0.456, 0.406)]
         and [f32_bits(v) for v in hdr["preproc_std"]] == [f32_bits(v) for v in (0.229, 0.224, 0.225)],
         "G5", "preprocessing metadata is not the ImageNet one")
    need(hdr["weight_alignment"] == 64, "G5", "weight_alignment must be 64")
    # tensor ids/kinds/shapes
    kinds = [1] + [3] * 42 + [4] * 48 + [2]
    for i, t in enumerate(tensors):
        need(t["dtype"] == 1 and t["kind"] == kinds[i], "G5", f"tensor {i}: wrong dtype/kind")
    need(tensors[0]["dims"] == [1, 3, 224, 224], "G5", "input shape")
    for i, d in enumerate(exp_consts):
        need(tensors[1 + i]["dims"] == d, "G5", f"constant tensor {1 + i} dims {tensors[1 + i]['dims']} != {d}")
    for k, (op, ins, attrs, out) in enumerate(exp_nodes):
        n = nodes[k]; tid = 43 + k
        need(n["op"] == op, "G5", f"node {k}: op {OPS.get(n['op'])} != {OPS[op]}")
        need(n["outputs"] == [tid], "G5", f"node {k}: output id {n['outputs']} != [{tid}]")
        want_in = []
        for r in ins:
            want_in.append(0 if r == "input" else 43 + r[1] if r[0] == "node" else 1 + r[1])
        need(n["inputs"] == want_in, "G5", f"node {k}: inputs {n['inputs']} != {want_in}")
        need(n["attrs"] == attrs, "G5", f"node {k}: attrs {n['attrs']} != {attrs}")
        need(tensors[tid]["dims"] == out, "G5", f"node {k}: output dims {tensors[tid]['dims']} != {out}")
    # each constant consumed by exactly one node
    uses = {}
    for n in nodes:
        for i in n["inputs"]:
            uses[i] = uses.get(i, 0) + 1
    for c in range(1, 43):
        need(uses.get(c) == 1, "G5", f"constant {c} must be used exactly once")


# --------------------------------------------------------------------------- main
def validate_bytes(data, verify_crc=True, source_onnx=None, strict=False):
    """Validate the whole file image. Returns a summary dict; raises CvrtError.

    Default (generic) mode = what a v1.0 loader must accept per spec section 11 (plus P1 zero padding).
    strict=True additionally requires the *canonical output of the official converter* (spec 12.1):
    fixed directory/section order and packing, weights tiled in tensor-id order, canonical string table,
    SOURCE_DIGEST present with algorithm 1 and the CRC flag set. The converter's output must pass strict mode.
    """
    warnings = []
    n = len(data)
    need(n >= 128, "H1", "file shorter than 128 bytes")
    h = struct.unpack_from(HEADER_FMT, data, 0)
    hdr = dict(zip(("magic", "major", "minor", "header_size", "file_size", "endian", "flags", "dir_off",
                    "section_count", "entry_size", "tensor_count", "node_count", "input_tensor_id",
                    "output_tensor_id", "name_off", "name_len", "preproc_kind", "preproc_resize_short",
                    "preproc_crop"), h[:19]))
    hdr["preproc_mean"] = h[19:22]; hdr["preproc_std"] = h[22:25]
    hdr["weight_alignment"], hdr["file_crc32"], reserved = h[25], h[26], h[27]
    need(hdr["magic"] == MAGIC, "H2", "bad magic")
    need(hdr["endian"] == 0x01020304, "H3", "endianness marker")
    need(hdr["major"] == 1, "H4", f"unsupported major version {hdr['major']}")
    need(hdr["header_size"] >= 128 and hdr["header_size"] % 8 == 0 and hdr["header_size"] <= hdr["dir_off"],
         "H5", "header_size")
    need(hdr["file_size"] == n, "H6", f"file_size {hdr['file_size']} != actual {n}")
    need(hdr["flags"] & ~1 == 0 and reserved == bytes(16), "H7", "reserved/flags nonzero")
    need(0 < hdr["tensor_count"] <= 65536 and 0 < hdr["node_count"] <= 65536 and
         hdr["entry_size"] >= 32 and hdr["section_count"] <= 64, "H8", "counts/entry size")
    need(hdr["weight_alignment"] == 64, "H10", "weight_alignment != 64")
    if verify_crc:
        need(hdr["flags"] & 1, "H11", "ChecksumMissing: HAS_FILE_CRC32 clear")
        crc = zlib.crc32(data[:108] + b"\x00\x00\x00\x00" + data[112:]) & 0xFFFFFFFF
        need(crc == hdr["file_crc32"], "H11", f"CRC mismatch: stored {hdr['file_crc32']:08x} computed {crc:08x}")
    else:
        need(hdr["flags"] & 1 or hdr["file_crc32"] == 0, "H11", "crc field nonzero without flag")
    need(hdr["flags"] & 1 or hdr["file_crc32"] == 0, "H11", "crc field nonzero without flag")
    pk = hdr["preproc_kind"]
    need(pk in (0, 1), "H13", "preproc_kind")
    if pk == 0:
        need(hdr["preproc_resize_short"] == 0 and hdr["preproc_crop"] == 0 and
             all(f32_bits(v) == 0 for v in hdr["preproc_mean"] + hdr["preproc_std"]), "H13", "kind 0 needs zero fields")
    else:
        need(hdr["preproc_crop"] != 0 and hdr["preproc_crop"] <= hdr["preproc_resize_short"] and
             all(math.isfinite(v) for v in hdr["preproc_mean"]) and
             all(math.isfinite(v) and v > 0 for v in hdr["preproc_std"]), "H13", "preprocessing values")

    # ---- section directory
    dir_end = hdr["dir_off"] + hdr["section_count"] * hdr["entry_size"]
    need(hdr["dir_off"] % 8 == 0 and dir_end <= n, "S1", "directory outside file")
    secs = {}          # known sections by id
    content = []       # (start, end) of EVERY directory entry, including unknown optional ones
    seen_ids, dir_order = set(), []
    ranges = [(0, hdr["header_size"], "header"), (hdr["dir_off"], dir_end, "directory")]
    for i in range(hdr["section_count"]):
        sid, flags, off, size, count, rsize = struct.unpack_from(DIR_FMT, data, hdr["dir_off"] + i * hdr["entry_size"])
        need(sid not in seen_ids, "S4", f"duplicate section id {sid}")
        seen_ids.add(sid)
        need(flags & ~1 == 0, "S5", f"section {sid}: reserved flag bits set")
        known = sid in (1, 2, 3, 4, 5)
        need(known or not flags & 1, "S5", f"unknown REQUIRED section {sid}")
        # generic structural checks apply to every entry, known or not
        need(off >= dir_end and off + size <= n and off + size < 2 ** 64, "S2", f"section {sid} out of bounds")
        need(off % 64 == 0, "S3", f"section {sid} offset not 64-aligned")
        ranges.append((off, off + size, f"section {sid}"))
        content.append((off, off + size))
        dir_order.append(sid)
        if known:
            secs[sid] = dict(flags=flags, off=off, size=size, count=count, rsize=rsize)
        else:
            warnings.append(f"unknown optional section {sid} ({size} bytes) skipped")
    for sid in (1, 2, 3, 4):
        need(sid in secs and secs[sid]["flags"] & 1, "S5", f"required section {sid} missing or not REQUIRED")
    need(not (secs.get(5, {}).get("flags", 0) & 1), "S5", "SOURCE_DIGEST must not be REQUIRED")
    ranges.sort()
    for a, b in zip(ranges, ranges[1:]):
        need(a[1] <= b[0], "S4", f"{a[2]} overlaps {b[2]}")
    T, N = secs[2], secs[3]
    need(T["rsize"] >= 64 and N["rsize"] >= 96, "S6", "record_size below minimum")
    need(T["count"] == hdr["tensor_count"] and N["count"] == hdr["node_count"], "S6", "count != header count")
    need(T["size"] == T["count"] * T["rsize"] and N["size"] == N["count"] * N["rsize"], "S6", "size != count*record_size")
    need(secs[1]["count"] == 0 and secs[4]["count"] == 0, "S6", "STRINGS/WEIGHTS count must be 0")
    need(secs[1]["rsize"] == 0 and secs[4]["rsize"] == 0, "S6", "STRINGS/WEIGHTS record_size must be 0")
    strings = data[secs[1]["off"]:secs[1]["off"] + secs[1]["size"]]
    W = secs[4]

    model_name = utf8_name(strings, hdr["name_off"], hdr["name_len"], "H12", "model name")

    # ---- SOURCE_DIGEST (spec 7.1: D1-D4; an unknown algorithm is ignored by the generic loader but reported)
    digest = None
    if 5 in secs:
        D = secs[5]
        need(D["count"] == 0 and D["rsize"] == 0, "S7", "SOURCE_DIGEST directory count/record_size must be 0")
        need(D["size"] >= 8, "D1", "SOURCE_DIGEST smaller than 8 bytes")
        alg, dlen = struct.unpack_from("<II", data, D["off"])
        if alg == 1:
            need(D["size"] == 48, "D1", "SOURCE_DIGEST size must be exactly 48 for SHA-256")
            need(dlen == 32, "D2", "SHA-256 digest_length != 32")
            _, _, src_size, dig = struct.unpack_from(DIGEST_FMT, data, D["off"])
            need(src_size > 0, "D3", "source_size == 0")
            digest = dict(algorithm=1, supported=True, source_size=src_size, sha256=dig.hex())
        else:
            digest = dict(algorithm=alg, supported=False)
            warnings.append(f"SOURCE_DIGEST uses unknown algorithm {alg}: ignored (spec D2)")
    if strict:
        need(digest is not None and digest["supported"], "D6", "canonical files must carry a SHA-256 SOURCE_DIGEST (algorithm 1)")

    # ---- tensors
    tensors, names = [], set()
    for i in range(T["count"]):
        r = struct.unpack_from(TENSOR_FMT, data, T["off"] + i * T["rsize"])
        t = dict(id=r[0], dtype=r[3], kind=r[4], rank=r[5], dims_raw=list(r[6:10]),
                 data_offset=r[10], data_size=r[11], num_elements=r[12], reserved=r[13])
        need(t["id"] == i, "T1", f"tensor {i}: id field {t['id']}")
        t["name"] = utf8_name(strings, r[1], r[2], "T2", f"tensor {i}")
        t["name_ref"] = (r[1], r[2])
        need(t["name"] not in names, "T2", f"duplicate tensor name {t['name']}")
        names.add(t["name"])
        need(t["dtype"] == 1, "T3", f"tensor {i}: dtype {t['dtype']}")
        need(1 <= t["rank"] <= 4, "T4", f"tensor {i}: rank")
        used, unused = t["dims_raw"][:t["rank"]], t["dims_raw"][t["rank"]:]
        need(all(1 <= d <= 2 ** 24 for d in used) and all(d == 0 for d in unused), "T4", f"tensor {i}: dims")
        t["dims"] = used
        ne = 1
        for d in used:
            ne *= d
            need(ne < 2 ** 32, "T5", f"tensor {i}: element count overflow")
        need(ne == t["num_elements"], "T5", f"tensor {i}: num_elements")
        need(t["kind"] in (1, 2, 3, 4), "T6", f"tensor {i}: kind")
        need(t["reserved"] == 0, "P1", f"tensor {i}: reserved nonzero")
        if t["kind"] == 3:
            need(t["data_size"] == ne * 4, "T7", f"tensor {i}: data_size")
            need(t["data_offset"] % hdr["weight_alignment"] == 0, "T7", f"tensor {i}: data_offset misaligned")
            need(t["data_offset"] + t["data_size"] <= W["size"], "T7", f"tensor {i}: data outside WEIGHTS")
            need((W["off"] + t["data_offset"]) % hdr["weight_alignment"] == 0, "T7", f"tensor {i}: absolute offset misaligned")
        else:
            need(t["data_offset"] == U64_NONE and t["data_size"] == 0, "T8", f"tensor {i}: non-constant storage fields")
        tensors.append(t)
    need(sum(t["kind"] == 1 for t in tensors) == 1 and sum(t["kind"] == 2 for t in tensors) == 1, "T6", "need exactly one input and one output")
    consts = sorted((t for t in tensors if t["kind"] == 3), key=lambda t: t["data_offset"])
    for a, b in zip(consts, consts[1:]):
        need(a["data_offset"] + a["data_size"] <= b["data_offset"], "T9", "weight ranges overlap")
    ii, oi = hdr["input_tensor_id"], hdr["output_tensor_id"]
    need(ii < len(tensors) and oi < len(tensors) and ii != oi, "H9", "input/output ids")
    need(tensors[ii]["kind"] == 1 and tensors[oi]["kind"] == 2, "H9", "input/output kind")
    need(tensors[ii]["dims"] == [1, 3, 224, 224] and tensors[oi]["dims"] == [1, 1000], "H9", "input/output shape")

    # ---- nodes
    nodes, produced = [], {}
    consumed = set()
    for k in range(N["count"]):
        r = struct.unpack_from(NODE_FMT, data, N["off"] + k * N["rsize"])
        nd = dict(index=r[0], op=r[1], num_inputs=r[4], num_outputs=r[5], ins=list(r[6:9]), outs=list(r[9:11]),
                  reserved=r[11], attrs=list(r[12:24]))
        need(nd["index"] == k, "N1", f"node {k}: index field")
        need(nd["op"] in OPS, "N1", f"node {k}: invalid op id {nd['op']}")
        need(nd["num_inputs"] == ARITY[nd["op"]] and nd["num_outputs"] == 1, "N2", f"node {k}: arity")
        nd["name"] = utf8_name(strings, r[2], r[3], "N6", f"node {k}", allow_empty=True)
        nd["name_ref"] = (r[2], r[3])
        nd["inputs"] = nd["ins"][:nd["num_inputs"]]; nd["outputs"] = nd["outs"][:1]
        need(all(i < len(tensors) for i in nd["inputs"] + nd["outputs"]), "N3", f"node {k}: tensor id out of range")
        need(all(i == U32_NONE for i in nd["ins"][nd["num_inputs"]:]) and nd["outs"][1] == U32_NONE, "N3", f"node {k}: unused slot not 0xFFFFFFFF")
        need(nd["reserved"] == 0, "P1", f"node {k}: reserved nonzero")
        out = nd["outputs"][0]
        need(tensors[out]["kind"] in (2, 4), "N4", f"node {k}: output tensor kind")
        need(out not in produced, "G1", f"tensor {out} produced twice")
        op = nd["op"]
        if op in (1, 5):
            need(all(tensors[i]["kind"] == 3 for i in nd["inputs"][1:]), "N4", f"node {k}: weights/bias must be CONSTANT")
        for i in nd["inputs"]:   # inputs are checked BEFORE this node's output is registered
            need(tensors[i]["kind"] in (1, 3) or i in produced, "G2", f"node {k}: input {i} not produced by an earlier node")
            consumed.add(i)
        produced[out] = k
        a = nd["attrs"]
        z = lambda lo: all(v == 0 for v in a[lo:])
        if op == 1:
            need(a[0] >= 1 and a[1] >= 1 and a[2] >= 1 and a[3] >= 1 and a[8] == 1 and a[9] == 1 and a[10] == 1 and a[11] == 0
                 and 0 <= a[4] < a[0] and 0 <= a[6] < a[0] and 0 <= a[5] < a[1] and 0 <= a[7] < a[1], "N5", f"node {k}: Conv attrs")
        elif op == 4:
            need(a[0] >= 1 and a[1] >= 1 and a[2] >= 1 and a[3] >= 1 and a[8] == 1 and a[9] == 1 and a[10] == 0 and a[11] == 0
                 and 0 <= a[4] < a[0] and 0 <= a[6] < a[0] and 0 <= a[5] < a[1] and 0 <= a[7] < a[1], "N5", f"node {k}: MaxPool attrs")
        elif op == 5:
            need(a[0] == 0 and a[1] == 1 and a[2] == f32_bits(1.0) and a[3] == f32_bits(1.0) and z(4), "N5", f"node {k}: Gemm attrs")
        elif op == 6:
            need(a[0] == 1 and 1 <= a[1] <= 4 and z(2 + a[1]) and a[2:2 + a[1]] == sorted(set(a[2:2 + a[1]])) and
                 all(0 <= v < 4 for v in a[2:2 + a[1]]), "N5", f"node {k}: ReduceMean attrs")
        elif op == 7:
            need(1 <= a[0] <= 4 and z(1 + a[0]) and all(v >= 1 for v in a[1:1 + a[0]]), "N5", f"node {k}: Reshape attrs")
        else:
            need(z(0), "N5", f"node {k}: attrs must be zero")
        nodes.append(nd)
    for i, t in enumerate(tensors):
        if t["kind"] in (2, 4):
            need(i in produced, "G1", f"tensor {i} has no producer")
        else:
            need(i not in produced, "N4", f"tensor {i} (input/constant) is produced by a node")
        need(i in consumed or i == oi, "G4", f"tensor {i} is unused")
    # G6 shape rules
    for k, nd in enumerate(nodes):
        op, a = nd["op"], nd["attrs"]
        x = tensors[nd["inputs"][0]]["dims"]; y = tensors[nd["outputs"][0]]["dims"]
        if op in (1, 4):
            need(len(x) == 4 and len(y) == 4, "G6", f"node {k}: rank")
            oh = (x[2] + a[4] + a[6] - a[8] * (a[0] - 1) - 1) // a[2] + 1
            ow = (x[3] + a[5] + a[7] - a[9] * (a[1] - 1) - 1) // a[3] + 1
            if op == 1:
                w = tensors[nd["inputs"][1]]["dims"]; b = tensors[nd["inputs"][2]]["dims"]
                need(w == [y[1], x[1], a[0], a[1]] and b == [y[1]] and y[0] == x[0], "G6", f"node {k}: Conv weight/bias dims")
            else:
                need(y[:2] == x[:2], "G6", f"node {k}: MaxPool channels")
            need(y[2:] == [oh, ow], "G6", f"node {k}: spatial output {y[2:]} != {[oh, ow]}")
        elif op == 2:
            need(y == x, "G6", f"node {k}: Relu shape")
        elif op == 3:
            need(x == y == tensors[nd["inputs"][1]]["dims"], "G6", f"node {k}: Add shapes")
        elif op == 5:
            bw = tensors[nd["inputs"][1]]["dims"]; bias = tensors[nd["inputs"][2]]["dims"]
            need(len(x) == 2 and len(bw) == 2 and bw[1] == x[1] and bias == [bw[0]] and y == [x[0], bw[0]], "G6", f"node {k}: Gemm shapes")
        elif op == 6:
            need(len(x) == 4 and y == [d if i not in a[2:2 + a[1]] else 1 for i, d in enumerate(x)], "G6", f"node {k}: ReduceMean shape")
        elif op == 7:
            need(y == a[1:1 + a[0]] and math.prod(y) == math.prod(x), "G6", f"node {k}: Reshape shape")
    # G5
    check_g5(hdr, tensors, nodes)

    # ---- P1: every byte not belonging to a header field, directory entry, section content or constant data is zero:
    # header reserved, header_size..dir_off gap, directory end..first section, gaps between sections (including
    # unknown ones), trailing bytes, and bytes inside WEIGHTS not covered by a constant's data.
    content.sort()
    zero_ranges = [(112, 128), (hdr["header_size"], hdr["dir_off"]), (dir_end, content[0][0]), (content[-1][1], n)]
    zero_ranges += [(a1, b0) for (_, a1), (b0, _) in zip(content, content[1:])]
    prev_end = 0
    for t in consts:
        zero_ranges.append((W["off"] + prev_end, W["off"] + t["data_offset"]))
        prev_end = t["data_offset"] + t["data_size"]
    zero_ranges.append((W["off"] + prev_end, W["off"] + W["size"]))
    for a0, a1 in zero_ranges:
        need(a0 >= a1 or not any(data[a0:a1]), "P1", f"nonzero padding/reserved bytes in [{a0},{a1})")

    # ---- canonical output of the official converter (spec 12.1); NOT required of a generic v1.0 file
    if strict:
        need(hdr["flags"] == 1 and hdr["header_size"] == 128 and hdr["dir_off"] == 128 and hdr["section_count"] == 5
             and hdr["entry_size"] == 32 and hdr["minor"] == 0, "C1", "non-canonical header/directory geometry")
        need(dir_order == [1, 2, 3, 5, 4], "C1", f"directory must list sections in file order 1,2,3,5,4, got {dir_order}")
        pos = al64(dir_end)
        for sid in dir_order:
            need(secs[sid]["off"] == pos, "C1", f"section {sid} at {secs[sid]['off']}, canonical offset is {pos}")
            pos = al64(pos + secs[sid]["size"])
        need(pos == n, "C1", f"file size {n} != canonical {pos}")
        off = 0
        for t in consts:   # P2: constants tile WEIGHTS in tensor-id order, each padded to 64
            need(t["data_offset"] == off, "P2", f"constant {t['id']} at {t['data_offset']}, canonical offset is {off}")
            off += al64(t["data_size"])
        need(W["size"] == off, "P2", "WEIGHTS size != sum of 64-padded tensors")
        expect, pos = bytearray(), 0
        expect += b"resnet18"
        need(hdr["name_off"] == 0 and hdr["name_len"] == 8 and model_name == "resnet18", "C2", "model name/offset not canonical")
        refs = [(0, 8)]
        for nm in [t["name"] for t in tensors] + [nd["name"] for nd in nodes]:
            raw = nm.encode(); refs.append((len(expect), len(raw)) if raw else (0, 0)); expect += raw
        actual = [(hdr["name_off"], hdr["name_len"])] + [t["name_ref"] for t in tensors] + [nd["name_ref"] for nd in nodes]
        need(actual == refs and bytes(strings) == bytes(expect), "C2", "string table is not in canonical order/layout")

    summary = dict(file_size=n, header=hdr, sections=secs, tensors=len(tensors), nodes=len(nodes),
                   model_name=model_name, digest=digest, weight_payload=sum(t["data_size"] for t in consts),
                   warnings=warnings, strict=strict)
    if source_onnx is not None:
        src = Path(source_onnx).read_bytes()
        need(digest is not None and digest["supported"], "D5", "no supported SOURCE_DIGEST to compare")
        need(digest["sha256"] == hashlib.sha256(src).hexdigest() and digest["source_size"] == len(src), "D5",
             "SOURCE_DIGEST does not match the given ONNX file")
    return summary


def validate_file(path, verify_crc=True, source_onnx=None, strict=False):
    return validate_bytes(Path(path).read_bytes(), verify_crc, source_onnx, strict)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file", type=Path)
    ap.add_argument("--no-crc", action="store_true", help="skip CRC verification (default: verify)")
    ap.add_argument("--canonical", action="store_true",
                    help="also require the exact canonical layout the official converter writes (spec 12.1)")
    ap.add_argument("--source-onnx", type=Path, help="also check SOURCE_DIGEST against this ONNX file")
    args = ap.parse_args()
    try:
        s = validate_file(args.file, not args.no_crc, args.source_onnx, args.canonical)
    except CvrtError as e:
        print(f"REJECTED {e}", file=sys.stderr); return 1
    except FileNotFoundError as e:
        print(f"ERROR {e}", file=sys.stderr); return 1
    h = s["header"]
    print(f"VALID {args.file}  size={s['file_size']}  model={s['model_name']!r}  tensors={s['tensors']}  nodes={s['nodes']}")
    print(f"  version {h['major']}.{h['minor']}  flags={h['flags']}  crc32={h['file_crc32']:08x}  weight payload={s['weight_payload']} bytes")
    for sid, name in ((1, "STRINGS"), (2, "TENSORS"), (3, "NODES"), (5, "SOURCE_DIGEST"), (4, "WEIGHTS")):
        if sid in s["sections"]:
            x = s["sections"][sid]; print(f"  {name:14s} offset={x['off']:>9} size={x['size']:>9} count={x['count']} record_size={x['rsize']}")
    if s["digest"]:
        print(f"  source sha256={s['digest']['sha256']} source_size={s['digest']['source_size']}")
    print(f"  CRC {'verified' if not args.no_crc else 'NOT verified (--no-crc)'}; mode: {'canonical' if args.canonical else 'generic'}")
    for w in s["warnings"]:
        print(f"  warning: {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
