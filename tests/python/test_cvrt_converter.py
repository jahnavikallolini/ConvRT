"""Phase 2.2 tests: converter determinism, integrity, layout and validator rejection.

Run from the repo root:   python -m unittest discover -s tests/python -v
The converter is run as a subprocess (the same way a user runs it). The checks below
re-derive facts independently (zlib, hashlib, onnx, struct) rather than reusing converter code;
expected numbers are copied from docs/CVRT_FORMAT.md section 13.
"""
import getpass
import hashlib
import re
import socket
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import validate_cvrt as V  # noqa: E402

ONNX = ROOT / "artifacts" / "model" / "resnet18.onnx"
CONVERTER = ROOT / "python" / "convert_to_cvrt.py"
ONNX_SHA256 = "e4648df5dde591029959d162925481b9986853a6eaf212ba234f949278dc5339"  # spec section 7.1
ONNX_SIZE = 46826588
# spec section 13: (id, offset, used size, count, record_size) in file order
SECTIONS = [(1, 320, 1930, 0, 0), (2, 2304, 5888, 92, 64), (3, 8192, 4704, 49, 96),
            (5, 12928, 48, 0, 0), (4, 12992, 46738880, 0, 0)]
FILE_SIZE = 46751872


def run_converter(out, cwd, extra=()):
    return subprocess.run([sys.executable, str(CONVERTER), "--onnx", str(ONNX), "--out", str(out), *extra],
                          cwd=cwd, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONUTF8": "1"})


def fix_crc(buf):
    struct.pack_into("<I", buf, 108, zlib.crc32(bytes(buf[:108]) + b"\0\0\0\0" + bytes(buf[112:])) & 0xFFFFFFFF)


class ConverterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        (t / "dirA").mkdir(); (t / "dirB" / "deeper").mkdir(parents=True)
        cls.out_a, cls.out_b = t / "dirA" / "first_output.cvrt", t / "dirB" / "deeper" / "second_name.cvrt"
        cls.ra = run_converter(cls.out_a, cwd=t / "dirA")
        cls.rb = run_converter(cls.out_b, cwd=t / "dirB")
        cls.a = cls.out_a.read_bytes() if cls.out_a.exists() else b""
        cls.b = cls.out_b.read_bytes() if cls.out_b.exists() else b""

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_01_converter_runs(self):
        self.assertEqual(self.ra.returncode, 0, self.ra.stderr)
        self.assertEqual(self.rb.returncode, 0, self.rb.stderr)

    def test_02_byte_identical_across_paths_and_cwd(self):
        self.assertNotEqual(self.out_a, self.out_b)
        self.assertEqual(len(self.a), len(self.b))
        self.assertEqual(self.a, self.b)
        self.assertEqual(hashlib.sha256(self.a).hexdigest(), hashlib.sha256(self.b).hexdigest())

    def test_03_no_paths_or_host_info_in_file(self):
        for s in (str(self.out_a), str(self.out_b), self.out_a.name, self.out_b.name, str(ROOT), str(Path.home()), "Users"):
            self.assertNotIn(s.encode(), self.a, s)
        # User and machine name of whoever runs the test: whole words in everything before the weights (a short name could occur in weight bytes by chance).
        metadata = self.a[:SECTIONS[-1][1]]
        for name in {getpass.getuser(), Path.home().name, socket.gethostname()} - {""}:
            self.assertIsNone(re.search(rb"(?<!\w)" + re.escape(name.encode()) + rb"(?!\w)", metadata, re.IGNORECASE), name)

    def test_04_independent_crc(self):
        stored = struct.unpack_from("<I", self.a, 108)[0]
        self.assertEqual(zlib.crc32(self.a[:108] + b"\0\0\0\0" + self.a[112:]) & 0xFFFFFFFF, stored)
        self.assertEqual(struct.unpack_from("<I", self.a, 28)[0] & 1, 1)  # HAS_FILE_CRC32

    def test_05_independent_source_sha256(self):
        src = ONNX.read_bytes()
        self.assertEqual(hashlib.sha256(src).hexdigest(), ONNX_SHA256)  # model is the validated one
        o = 12928
        alg, dlen, size, dig = struct.unpack_from("<IIQ32s", self.a, o)
        self.assertEqual((alg, dlen, size), (1, 32, len(src)))
        self.assertEqual(len(src), ONNX_SIZE)
        self.assertEqual(dig, hashlib.sha256(src).digest())

    def test_06_header_directory_and_sizes_match_spec(self):
        a = self.a
        self.assertEqual(len(a), FILE_SIZE)
        self.assertEqual(a[:8], bytes([0x89, 0x43, 0x56, 0x52, 0x54, 0x0D, 0x0A, 0x1A]))
        self.assertEqual(struct.unpack_from("<HHIQ", a, 8), (1, 0, 128, FILE_SIZE))
        self.assertEqual(a[24:28], bytes([4, 3, 2, 1]))
        self.assertEqual(struct.unpack_from("<QIIII", a, 32), (128, 5, 32, 92, 49))
        self.assertEqual(struct.unpack_from("<II", a, 56), (0, 91))
        self.assertEqual(struct.unpack_from("<I", a, 104)[0], 64)
        self.assertEqual(a[112:128], bytes(16))
        got = []
        for i in range(5):
            sid, flags, off, size, count, rsize = struct.unpack_from("<IIQQII", a, 128 + 32 * i)
            got.append((sid, off, size, count, rsize))
            self.assertEqual(flags, 0 if sid == 5 else 1)
            self.assertEqual(off % 64, 0)
        self.assertEqual(got, SECTIONS)

    def test_07_padding_and_reserved_zero_and_weight_alignment(self):
        a = self.a
        covered = [(0, 128), (128, 288)]
        for sid, off, size, _, _ in SECTIONS:
            covered.append((off, off + size))
        covered.sort()
        pad = 0
        pos = 0
        for s, e in covered:
            if s > pos:
                self.assertFalse(any(a[pos:s]), f"nonzero padding in [{pos},{s})"); pad += s - pos
            pos = max(pos, e)
        self.assertFalse(any(a[pos:]))
        # directory entry bytes 28..32 etc. are fields; tensor-level: every constant 64-aligned, padding zero
        tens_off = 2304
        wsec = 12992
        end_prev = 0
        for i in range(92):
            r = struct.unpack_from("<IIIIII4IQQII", a, tens_off + 64 * i)
            self.assertEqual(r[0], i); self.assertEqual(r[13], 0)
            if r[4] == 3:
                self.assertEqual(r[10] % 64, 0); self.assertEqual((wsec + r[10]) % 64, 0)
                self.assertEqual(r[10], end_prev)
                padded = (r[11] + 63) // 64 * 64
                self.assertFalse(any(a[wsec + r[10] + r[11]: wsec + r[10] + padded]))
                end_prev = r[10] + padded
            else:
                self.assertEqual((r[10], r[11]), (0xFFFFFFFFFFFFFFFF, 0))
        self.assertEqual(end_prev, 46738880)

    def test_08_counts_and_ids(self):
        s = V.validate_bytes(self.a, strict=True)
        self.assertEqual((s["tensors"], s["nodes"], s["weight_payload"]), (92, 49, 46738848))
        kinds = [struct.unpack_from("<I", self.a, 2304 + 64 * i + 16)[0] for i in range(92)]
        self.assertEqual(kinds, [1] + [3] * 42 + [4] * 48 + [2])
        ops = [struct.unpack_from("<I", self.a, 8192 + 96 * k + 4)[0] for k in range(49)]
        names = {1: "Conv", 2: "Relu", 3: "Add", 4: "MaxPool", 5: "Gemm", 6: "ReduceMean", 7: "Reshape"}
        from collections import Counter
        self.assertEqual(dict(Counter(names[o] for o in ops)),
                         {"Conv": 20, "Relu": 17, "Add": 8, "MaxPool": 1, "ReduceMean": 1, "Reshape": 1, "Gemm": 1})
        # spec examples (section 13): node 0, node 46, node 48
        def node(k):
            r = struct.unpack_from("<IIIIII3I2II12i", self.a, 8192 + 96 * k)
            return r[1], list(r[6:6 + r[4]]), r[9], list(r[12:])
        self.assertEqual(node(0), (1, [0, 1, 2], 43, [7, 7, 2, 2, 3, 3, 3, 3, 1, 1, 1, 0]))
        self.assertEqual(node(46), (6, [88], 89, [1, 2, 2, 3] + [0] * 8))
        self.assertEqual(node(47), (7, [89], 90, [2, 1, 512] + [0] * 9))
        self.assertEqual(node(48), (5, [90, 41, 42], 91, [0, 1, 0x3F800000, 0x3F800000] + [0] * 8))

    def test_09_weights_are_bit_exact_copies_and_int64_constants_folded(self):
        import onnx
        m = onnx.load(str(ONNX))
        a = self.a
        by_name = {}
        strings = a[320:320 + 1930]
        for i in range(92):
            r = struct.unpack_from("<IIIIII4IQQII", a, 2304 + 64 * i)
            by_name[strings[r[1]:r[1] + r[2]].decode()] = r
        n_fp32 = 0
        for init in m.graph.initializer:
            if init.data_type == onnx.TensorProto.FLOAT:
                r = by_name[init.name]
                self.assertEqual(r[4], 3)
                self.assertEqual(list(r[6:6 + r[5]]), list(init.dims))
                self.assertEqual(a[12992 + r[10]: 12992 + r[10] + r[11]], init.raw_data, init.name)
                n_fp32 += 1
            else:
                self.assertNotIn(init.name, by_name)  # INT64 axes/shape are folded into attributes
        self.assertEqual(n_fp32, 42)

    def test_10_validator_accepts_and_cli_works(self):
        V.validate_bytes(self.a, source_onnx=ONNX, strict=True)
        r = subprocess.run([sys.executable, str(ROOT / "python" / "validate_cvrt.py"), str(self.out_a),
                            "--source-onnx", str(ONNX), "--canonical"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("VALID", r.stdout)
        self.assertIn("canonical", r.stdout)

    def test_11_refuses_overwrite_without_force(self):
        r = run_converter(self.out_a, cwd=self.tmp.name)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.out_a.read_bytes(), self.a)


class Mutator:
    """Shared helpers: converts once, then mutates copies. Each mutation keeps the CRC valid (unless the CRC is what is being tested) so the
    structural check itself must fire. Expected check ids come from spec section 11."""
    base = None

    _cache = []

    @classmethod
    def setUpClass(cls):
        if not Mutator._cache:                       # convert once per test run, share the bytes
            with tempfile.TemporaryDirectory() as d:
                out = Path(d) / "m.cvrt"
                r = run_converter(out, d)
                assert r.returncode == 0, r.stderr
                Mutator._cache.append(out.read_bytes())
        cls.base = Mutator._cache[0]

    def mutate(self, fn, crc=True):
        b = bytearray(self.base)
        fn(b)
        if crc:
            fix_crc(b)
        return bytes(b)

    def expect(self, data, checks, crc=True):
        with self.assertRaises(V.CvrtError) as cm:
            V.validate_bytes(data, verify_crc=crc)
        self.assertIn(cm.exception.check, checks if isinstance(checks, tuple) else (checks,), str(cm.exception))



class RejectionTests(Mutator, unittest.TestCase):
    def test_baseline_valid(self):
        V.validate_bytes(self.base)
        V.validate_bytes(self.base, strict=True)

    def test_bad_magic(self):
        self.expect(self.mutate(lambda b: b.__setitem__(0, 0x88)), "H2")

    def test_unsupported_major(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<H", b, 8, 2)), "H4")

    def test_wrong_crc_field(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 108, 0x12345678), crc=False), "H11")

    def test_flipped_weight_byte_caught_only_by_crc(self):
        d = self.mutate(lambda b: b.__setitem__(12992 + 1000, b[12992 + 1000] ^ 1), crc=False)
        self.expect(d, "H11")
        V.validate_bytes(d, verify_crc=False)  # structure is fine: only the CRC can detect it
        self.expect(self.mutate(lambda b: b.__setitem__(0, 0), crc=False), "H2", crc=False)

    def test_crc_flag_cleared_rejected_when_verifying(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 28, 0)), "H11")

    def test_truncated(self):
        self.expect(self.base[:-1000], "H6")

    def test_extended(self):
        self.expect(self.mutate(lambda b: b.extend(b"\0" * 64)), "H6")

    def test_too_short(self):
        self.expect(self.base[:100], "H1")

    def test_section_out_of_bounds(self):
        # directory entry 4 = WEIGHTS: size field at 128 + 32*4 + 16
        self.expect(self.mutate(lambda b: struct.pack_into("<Q", b, 128 + 32 * 4 + 16, 10 ** 12)), "S2")

    def test_section_overflowing_offset(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<Q", b, 128 + 32 * 4 + 8, 2 ** 64 - 64)), "S2")

    def test_misaligned_section(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<Q", b, 128 + 8, 321)), ("S3", "S4", "S2"))

    def test_section_overlap(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<Q", b, 128 + 32 + 8, 320)), "S4")

    def test_misaligned_weight_offset(self):
        # tensor 3: data_offset field at 2304 + 64*3 + 40
        self.expect(self.mutate(lambda b: struct.pack_into("<Q", b, 2304 + 64 * 3 + 40, 37888 + 4)), "T7")

    def test_weight_outside_weights_section(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<Q", b, 2304 + 64 * 3 + 40, 46738880 + 64)), "T7")

    def test_wrong_weight_size(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<Q", b, 2304 + 64 * 3 + 48, 4)), "T7")

    def test_invalid_dimension(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 2304 + 64 * 1 + 24, 0)), "T4")

    def test_element_count_mismatch(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 2304 + 64 * 1 + 24, 65)), "T5")

    def test_invalid_operator_id(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 8192 + 4, 99)), "N1")

    def test_missing_tensor_reference(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 8192 + 24, 5000)), "N3")

    def test_node_reads_unproduced_tensor(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 8192 + 96 * 1 + 24, 60)), "G2")

    def test_bad_graph_io(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 56, 5)), "H9")
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 60, 500)), "H9")

    def test_nonzero_padding(self):
        self.expect(self.mutate(lambda b: b.__setitem__(320 + 1930 + 3, 1)), "P1")

    def test_nonzero_weight_padding(self):
        # conv1.bias occupies 256 bytes, no padding; layer fc.bias (4000 B) has 32 padding bytes at the end
        self.expect(self.mutate(lambda b: b.__setitem__(12992 + 46738880 - 1, 7)), "P1")

    def test_nonzero_reserved_header(self):
        self.expect(self.mutate(lambda b: b.__setitem__(120, 1)), "H7")

    def test_nonzero_reserved_tensor_field(self):
        self.expect(self.mutate(lambda b: b.__setitem__(2304 + 60, 1)), "P1")

    def test_bad_weight_alignment_field(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 104, 32)), "H10")

    def test_bad_model_name_range(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 64, 5000)), "H12")
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 68, 0)), "H12")

    def test_preprocessing_metadata(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 72, 7)), "H13")
        self.expect(self.mutate(lambda b: struct.pack_into("<f", b, 92, -1.0)), "H13")
        self.expect(self.mutate(lambda b: struct.pack_into("<f", b, 80, 0.5)), "G5")  # valid generic, wrong model constants

    def test_bad_source_digest(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 12928 + 4, 31)), "D2")
        self.expect(self.mutate(lambda b: struct.pack_into("<Q", b, 128 + 32 * 3 + 16, 40)), "D1")

    def test_wrong_attribute_semantics_rejected(self):
        # change the stem Conv stride 2 -> 1: generic shape rule G6 (or G5) must reject
        self.expect(self.mutate(lambda b: struct.pack_into("<i", b, 8192 + 48 + 8, 1)), ("G6", "G5"))

    def test_structure_mismatch_rejected_by_g5(self):
        # a different valid-looking graph: swap the two Add inputs of node 6 (shapes still fine)
        def swap(b):
            o = 8192 + 96 * 6 + 24
            x, y = struct.unpack_from("<II", b, o); struct.pack_into("<II", b, o, y, x)
        self.expect(self.mutate(swap), "G5")

    def test_source_digest_mismatch_detected_when_requested(self):
        with self.assertRaises(V.CvrtError) as cm:
            V.validate_bytes(self.base, source_onnx=Path(__file__))
        self.assertEqual(cm.exception.check, "D5")


def add_entry(b, sid, flags, off, size, count=0, rsize=0, bump_count=True):
    """Append a directory entry in slot section_count (the 32 bytes at 288..320 are free padding)."""
    n = struct.unpack_from("<I", b, 40)[0]
    struct.pack_into("<IIQQII", b, 128 + 32 * n, sid, flags, off, size, count, rsize)
    if bump_count:
        struct.pack_into("<I", b, 40, n + 1)


def append_bytes(b, extra):
    """Grow the file by `extra` bytes (nonzero content) and update file_size; returns the old size."""
    old = len(b)
    b.extend(extra)
    struct.pack_into("<Q", b, 16, len(b))
    return old


class UnknownSectionTests(Mutator, unittest.TestCase):
    """Unknown directory entries must receive all generic structural checks (spec S1-S5)."""

    def test_unknown_optional_valid_range_is_accepted_and_reported(self):
        def f(b):
            off = append_bytes(b, bytes([7]) * 64)
            add_entry(b, 77, 0, off, 64)
        d = self.mutate(f)
        s = V.validate_bytes(d)
        self.assertTrue(any("unknown optional section 77" in w for w in s["warnings"]))
        with self.assertRaises(V.CvrtError) as cm:
            V.validate_bytes(d, strict=True)          # not what the official converter writes
        self.assertEqual(cm.exception.check, "C1")

    def test_unknown_optional_outside_file(self):
        self.expect(self.mutate(lambda b: add_entry(b, 77, 0, len(b) + 64, 64)), "S2")

    def test_unknown_optional_huge_size_overflow(self):
        self.expect(self.mutate(lambda b: add_entry(b, 77, 0, 320, 2 ** 64 - 100)), "S2")

    def test_unknown_optional_overlaps_known_section(self):
        self.expect(self.mutate(lambda b: add_entry(b, 77, 0, 320, 64)), "S4")

    def test_unknown_optional_inside_header_or_directory(self):
        self.expect(self.mutate(lambda b: add_entry(b, 77, 0, 64, 64)), "S2")

    def test_unknown_optional_misaligned(self):
        def f(b):
            off = append_bytes(b, bytes([7]) * 128)
            add_entry(b, 77, 0, off + 1, 64)
        self.expect(self.mutate(f), "S3")

    def test_unknown_optional_reserved_flag_bits(self):
        def f(b):
            off = append_bytes(b, bytes([7]) * 64)
            add_entry(b, 77, 2, off, 64)
        self.expect(self.mutate(f), "S5")

    def test_duplicate_unknown_optional_ids(self):
        def f(b):
            off = append_bytes(b, bytes([7]) * 64)
            struct.pack_into("<I", b, 128 + 32 * 3, 77)       # SOURCE_DIGEST entry becomes unknown id 77 (valid range)
            add_entry(b, 77, 0, off, 64)                      # a second entry with the same unknown id
        self.expect(self.mutate(f), "S4")

    def test_unknown_id_replacing_source_digest_is_accepted_when_unique(self):
        d = self.mutate(lambda b: struct.pack_into("<I", b, 128 + 32 * 3, 77))
        s = V.validate_bytes(d)
        self.assertIsNone(s["digest"])
        with self.assertRaises(V.CvrtError) as cm:
            V.validate_bytes(d, strict=True)
        self.assertEqual(cm.exception.check, "D6")

    def test_unknown_required_section_rejected(self):
        def f(b):
            off = append_bytes(b, bytes([7]) * 64)
            add_entry(b, 77, 1, off, 64)
        self.expect(self.mutate(f), "S5")

    def test_known_required_flag_missing_or_digest_required(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 128 + 32 * 3 + 4, 1)), "S5")


class SourceDigestTests(Mutator, unittest.TestCase):
    D = 12928

    def test_unknown_algorithm_follows_spec_d2(self):
        # spec D2: unknown algorithm is ignored by a generic loader (reported), but never valid canonical output
        d = self.mutate(lambda b: struct.pack_into("<I", b, self.D, 2))
        s = V.validate_bytes(d)
        self.assertEqual(s["digest"], {"algorithm": 2, "supported": False})
        self.assertTrue(any("unknown algorithm 2" in w for w in s["warnings"]))
        with self.assertRaises(V.CvrtError) as cm:
            V.validate_bytes(d, strict=True)
        self.assertEqual(cm.exception.check, "D6")
        with self.assertRaises(V.CvrtError) as cm:
            V.validate_bytes(d, source_onnx=ONNX)
        self.assertEqual(cm.exception.check, "D5")

    def test_unknown_algorithm_still_needs_minimum_size(self):
        def f(b):
            struct.pack_into("<I", b, self.D, 2)
            struct.pack_into("<Q", b, 128 + 32 * 3 + 16, 4)
        self.expect(self.mutate(f), "D1")

    def test_wrong_size_for_sha256(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<Q", b, 128 + 32 * 3 + 16, 56)), "D1")
        self.expect(self.mutate(lambda b: struct.pack_into("<Q", b, 128 + 32 * 3 + 16, 8)), "D1")

    def test_wrong_digest_length_and_zero_source_size(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, self.D + 4, 0)), "D2")
        self.expect(self.mutate(lambda b: struct.pack_into("<Q", b, self.D + 8, 0)), "D3")

    def test_directory_count_record_size_must_be_zero(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 128 + 32 * 3 + 24, 1)), "S7")

    def test_algorithm_zero_is_unknown_not_sha256(self):
        d = self.mutate(lambda b: struct.pack_into("<I", b, self.D, 0))
        self.assertFalse(V.validate_bytes(d)["digest"]["supported"])


class PaddingAndLayoutTests(Mutator, unittest.TestCase):
    def moved_directory(self, b, shift=8):
        """Valid file whose directory starts at 128+shift (header_size stays 128): bytes [128,128+shift) are padding."""
        entries = bytes(b[128:288])
        b[128:288] = bytes(160)
        b[128 + shift:288 + shift] = entries
        struct.pack_into("<Q", b, 32, 128 + shift)

    def test_moved_directory_is_valid_generic_but_not_canonical(self):
        d = self.mutate(self.moved_directory)
        V.validate_bytes(d)
        with self.assertRaises(V.CvrtError) as cm:
            V.validate_bytes(d, strict=True)
        self.assertEqual(cm.exception.check, "C1")

    def test_nonzero_header_to_directory_gap(self):
        def f(b):
            self.moved_directory(b)
            b[130] = 1
        self.expect(self.mutate(f), "P1")

    def test_nonzero_gap_between_directory_and_first_section(self):
        self.expect(self.mutate(lambda b: b.__setitem__(300, 1)), "P1")

    def test_nonzero_trailing_gap_between_sections(self):
        self.expect(self.mutate(lambda b: b.__setitem__(320 + 1930 + 10, 9)), "P1")

    def test_nonzero_padding_after_nodes_and_digest(self):
        self.expect(self.mutate(lambda b: b.__setitem__(8192 + 4704 + 1, 9)), "P1")
        self.expect(self.mutate(lambda b: b.__setitem__(12928 + 48 + 5, 9)), "P1")

    def test_unknown_section_content_is_not_treated_as_padding(self):
        def f(b):
            off = append_bytes(b, bytes([0xAB]) * 64)
            add_entry(b, 77, 0, off, 64)
        V.validate_bytes(self.mutate(f))      # nonzero bytes inside an unknown section are fine

    def gapped_weights(self, b):
        """Insert 64 zero bytes before fc.bias (tensor 42): still aligned, in bounds, non-overlapping."""
        wsec, off42 = 12992, 46734848
        b[wsec + off42:wsec + off42] = bytes(64)
        struct.pack_into("<Q", b, 2304 + 64 * 42 + 40, off42 + 64)
        struct.pack_into("<Q", b, 128 + 32 * 4 + 16, 46738880 + 64)
        struct.pack_into("<Q", b, 16, len(b))

    def test_noncanonical_weight_gap_valid_generic_rejected_canonical(self):
        d = self.mutate(self.gapped_weights)
        V.validate_bytes(d)                                    # generic validity does not require tiling
        with self.assertRaises(V.CvrtError) as cm:
            V.validate_bytes(d, strict=True)
        self.assertEqual(cm.exception.check, "P2")

    def test_nonzero_byte_in_weight_gap_rejected_even_generically(self):
        def f(b):
            self.gapped_weights(b)
            b[12992 + 46734848 + 10] = 5
        self.expect(self.mutate(f), "P1")

    def test_overlapping_weights_rejected_generically(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<Q", b, 2304 + 64 * 4 + 40, 37888)), "T9")

    def test_noncanonical_string_table_rejected_canonical_only(self):
        def f(b):   # swap the first two characters of the model name: still valid UTF-8, no longer "resnet18"
            b[320], b[321] = b[321], b[320]
        d = self.mutate(f)
        V.validate_bytes(d)
        with self.assertRaises(V.CvrtError) as cm:
            V.validate_bytes(d, strict=True)
        self.assertEqual(cm.exception.check, "C2")


class GraphOrderTests(Mutator, unittest.TestCase):
    def test_node_consuming_its_own_output_rejected_by_g2(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 8192 + 96 * 1 + 24, 44)), "G2")   # Relu node 1 reads tensor 44 = its own output
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 8192 + 24, 43)), "G2")           # Conv node 0 reads tensor 43

    def test_node_consuming_later_output_rejected_by_g2(self):
        self.expect(self.mutate(lambda b: struct.pack_into("<I", b, 8192 + 24, 50)), "G2")


class MalformedInputTests(unittest.TestCase):
    """Expected input problems give a clear message and a nonzero exit status, not a traceback."""

    def run_bad(self, data_or_model, name="bad.onnx"):
        import onnx
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / name
            src.write_bytes(data_or_model if isinstance(data_or_model, bytes) else data_or_model.SerializeToString())
            out = Path(d) / "out.cvrt"
            r = subprocess.run(
                [sys.executable, str(CONVERTER), "--onnx", str(src), "--out", str(out)], cwd=d,
                capture_output=True, text=True, env={**__import__("os").environ, "PYTHONUTF8": "1"})
            self.assertFalse(out.exists(), "no output may be created on failure")
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Traceback", r.stderr, r.stderr)
        self.assertIn("ERROR", r.stderr)
        return r.stderr

    def tiny(self, nodes, inputs=None, outputs=None, inits=()):
        from onnx import helper, TensorProto
        inputs = inputs or [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 224, 224])]
        outputs = outputs or [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 224, 224])]
        g = helper.make_graph(nodes, "g", inputs, outputs, list(inits))
        return helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])

    def test_garbage_bytes(self):
        self.assertIn("conversion failed", self.run_bad(b"this is not an onnx model at all \x00\xff" * 10))

    def test_empty_file(self):
        self.assertIn("conversion failed", self.run_bad(b""))

    def test_truncated_real_model(self):
        self.assertIn("conversion failed", self.run_bad(ONNX.read_bytes()[:5000]))

    def test_unsupported_operator(self):
        from onnx import helper
        m = self.tiny([helper.make_node("Softmax", ["x"], ["y"], name="sm")])
        self.assertIn("unsupported operators", self.run_bad(m))

    def test_valid_onnx_but_not_resnet18(self):
        from onnx import helper
        m = self.tiny([helper.make_node("Relu", ["x"], ["y"], name="r")])
        self.assertIn("not the expected ResNet-18", self.run_bad(m))

    def test_conv_missing_required_attribute(self):
        from onnx import helper, TensorProto, numpy_helper
        import numpy as np
        w = numpy_helper.from_array(np.zeros((3, 3, 3, 3), np.float32), "w")
        b = numpy_helper.from_array(np.zeros((3,), np.float32), "b")
        m = self.tiny([helper.make_node("Conv", ["x", "w", "b"], ["y"], name="c")], inits=[w, b])
        err = self.run_bad(m)
        self.assertTrue("kernel_shape" in err or "conversion failed" in err, err)

    def int64_model(self, op, raw):
        """Valid-looking ONNX (the checker accepts it) whose INT64 constant has `raw` bytes."""
        from onnx import helper, TensorProto
        t = TensorProto()
        t.name, t.data_type, t.raw_data = "c", TensorProto.INT64, raw
        t.dims.extend([2])
        if op == "Reshape":
            node, out = helper.make_node("Reshape", ["x", "c"], ["y"], name="n"), [1]
        else:
            node, out = helper.make_node("ReduceMean", ["x", "c"], ["y"], name="n"), [1, 3, 224, 1]
        return self.tiny([node], outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, out)], inits=[t])

    def run_on_model(self, m):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "bad.onnx", Path(d) / "out.cvrt"
            src.write_bytes(m.SerializeToString())
            before = hashlib.sha256(src.read_bytes()).hexdigest()
            r = subprocess.run([sys.executable, str(CONVERTER), "--onnx", str(src), "--out", str(out)], cwd=d,
                               capture_output=True, text=True, env={**__import__("os").environ, "PYTHONUTF8": "1"})
            self.assertNotEqual(r.returncode, 0)
            self.assertNotIn("Traceback", r.stderr, r.stderr)
            self.assertIn("conversion failed", r.stderr)
            self.assertFalse(out.exists(), "no output may be created")
            self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(), before, "input must be unchanged")
            return r.stderr

    def test_int64_initializer_with_length_not_multiple_of_8(self):
        """dims=[2] declares 16 bytes. Longer raw_data that is not a multiple of 8 passes onnx.checker, so this
        genuinely reaches the converter's own int64_const() length check."""
        import onnx
        for op in ("Reshape", "ReduceMean"):
            for n in (17, 20, 23):
                m = self.int64_model(op, b"\x01" * n)
                onnx.checker.check_model(m)           # accepted by the checker -> converter must reject it itself
                self.assertIn("multiple of 8", self.run_on_model(m), (op, n))

    def test_int64_initializer_too_short_is_still_a_clean_failure(self):
        """Shorter than declared: onnx.checker already rejects it; the converter must still fail cleanly."""
        import onnx
        for op in ("Reshape", "ReduceMean"):
            for n in (1, 7, 12):
                m = self.int64_model(op, b"\x01" * n)
                with self.assertRaises(onnx.checker.ValidationError):
                    onnx.checker.check_model(m)
                self.run_on_model(m)

    def test_int64_const_unit_valid_and_invalid(self):
        import convert_to_cvrt as C
        from onnx import TensorProto
        def init(raw):
            t = TensorProto(); t.name, t.data_type, t.raw_data = "c", TensorProto.INT64, raw; return {"c": t}
        self.assertEqual(C.int64_const(init(struct.pack("<2q", -1, -2)), "c", "t"), [-1, -2])   # valid data still works
        for n in (1, 4, 15, 17):
            with self.assertRaises(C.ConvertError):
                C.int64_const(init(b"\0" * n), "c", "t")

    def test_missing_input_file(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, str(CONVERTER), "--onnx", str(Path(d) / "nope.onnx"), "--out", str(Path(d) / "o.cvrt")],
                               capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("missing", r.stderr)


class SourceOverwriteProtectionTests(unittest.TestCase):
    def test_source_onnx_cannot_be_the_output(self):
        import shutil
        with tempfile.TemporaryDirectory() as d:
            copy = Path(d) / "model.onnx"
            shutil.copyfile(ONNX, copy)                 # never risk the real model in a test of overwrite protection
            before = hashlib.sha256(copy.read_bytes()).hexdigest()
            (Path(d) / "sub").mkdir()
            spellings = [str(copy), "model.onnx", str(Path("sub") / ".." / "model.onnx"), str(copy).upper()]
            for spelling in spellings:
                for extra in ([], ["--force"]):
                    r = subprocess.run([sys.executable, str(CONVERTER), "--onnx", str(copy), "--out", spelling, *extra],
                                       cwd=d, capture_output=True, text=True,
                                       env={**__import__("os").environ, "PYTHONUTF8": "1"})
                    self.assertNotEqual(r.returncode, 0, (spelling, extra))
                    self.assertIn("refusing", r.stderr)
                    self.assertEqual(hashlib.sha256(copy.read_bytes()).hexdigest(), before, (spelling, extra))

    def test_hardlinked_output_is_also_rejected(self):
        import os, shutil
        with tempfile.TemporaryDirectory() as d:
            copy, link = Path(d) / "m.onnx", Path(d) / "alias.cvrt"
            shutil.copyfile(ONNX, copy)
            try:
                os.link(copy, link)
            except OSError:
                self.skipTest("hard links unavailable")
            r = subprocess.run([sys.executable, str(CONVERTER), "--onnx", str(copy), "--out", str(link), "--force"],
                               capture_output=True, text=True, env={**os.environ, "PYTHONUTF8": "1"})
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("refusing", r.stderr)
            self.assertEqual(hashlib.sha256(copy.read_bytes()).hexdigest(), ONNX_SHA256)


class ExistingWorkflowTests(unittest.TestCase):
    """Phase 0/1 artifacts must be unaffected by running the converter."""

    def test_phase1_inputs_untouched_and_real_image_check_passes(self):
        tracked = [ROOT / "artifacts/model/resnet18.onnx", ROOT / "artifacts/reference/manifest.json",
                   ROOT / "artifacts/real_images/manifest.json", ROOT / "images/SOURCES.csv"]
        before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked]
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(run_converter(Path(d) / "x.cvrt", d).returncode, 0)
        self.assertEqual(before, [hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked])
        if not (ROOT / "images" / "zebra.jpg").exists():
            self.skipTest("real images not present (run python/fetch_images.py)")
        r = subprocess.run([sys.executable, str(ROOT / "python" / "validate_images.py"), "--check"],
                           capture_output=True, text=True, cwd=ROOT, env={**__import__("os").environ, "PYTHONUTF8": "1"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("CHECK PASSED", r.stdout)


if __name__ == "__main__":
    unittest.main()
