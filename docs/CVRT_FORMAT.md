# ConvRT `.cvrt` model format, version 1.0 (specification)

Status: **design only (Phase 2.1)**. No writer or reader exists yet. Numbers marked
*(measured)* were extracted from `artifacts/model/resnet18.onnx` (opset 18, IR 10,
producer pytorch 2.12.0+cpu, no external data); *(derived)* numbers follow from the layout rules below.
Everything in this file is normative except sections titled *Example*, *Rationale* and *Open questions*.

## 1. Scope and goals

One fixed graph: ResNet-18, input FP32 NCHW `[1,3,224,224]`, output FP32 `[1,1000]`.
The format is a flat, self-contained, read-only container that a C++17 loader can
validate with simple bounds arithmetic and then use in place (the weight bytes can be
read or memory-mapped without parsing). It is not a general ONNX replacement: no
dynamic shapes, subgraphs, optional inputs or arbitrary attribute types.

## 2. Facts about the source model *(measured)*

- 49 nodes: Conv 20, Relu 17, Add 8, MaxPool 1, ReduceMean 1, Reshape 1, Gemm 1.
- 44 initializers: 42 FP32 (20 conv weights, 20 conv biases, `fc.weight` `[1000,512]`, `fc.bias` `[1000]`)
  and 2 INT64 (`val_226` = `[-1,-2]`, the ReduceMean axes; `val_230` = `[1,512]`, the Reshape target).
  All 44 use `raw_data`. 42 FP32 tensors hold 11,684,712 values = 46,738,848 bytes.
- BatchNormalization is absent: every Conv has 3 inputs (`x`, `W` `[O,I,kh,kw]`, bias `[O]`).
- Conv attributes seen: kernels 7x7 (1), 3x3 (16), 1x1 (3); strides 1 or 2; pads symmetric; dilation 1; group 1; `auto_pad=NOTSET`.
- MaxPool: kernel 3x3, stride 2, pads 1, dilation 1, `ceil_mode=0`, `storage_order=0`.
- Gemm: `transA=0, transB=1, alpha=1.0, beta=1.0`; so `fc.weight` is stored `[N=1000, K=512]` (row = one output).
- ReduceMean: `keepdims=1`, `noop_with_empty_axes=0`, axes `[-1,-2]` (note: negative and reversed). Reshape: `allowzero=1`, target `[1,512]` (no 0 or -1 entries).
- Every one of the 49 node outputs has a fully static shape in ONNX `value_info`; no dynamic dimensions.
  Intermediate activations total 22,988,704 bytes if none are reused; the largest is node 0's output (`[1,64,112,112]`, 3,211,264 bytes).

Normalisation done by the converter (not by the loader): the two INT64 constants are **folded into node attributes** and
do not appear as tensors; ReduceMean axes are normalised to `[2,3]`. This yields 1 input + 42 constants + 49 node outputs = **92 tensors**.

## 3. Conventions

- **Little-endian only.** All integers are unsigned little-endian unless noted; `i32` is two's complement; floats are IEEE-754 binary32. The header carries an endianness marker; a loader on a big-endian host must reject the file (`static_assert` on the host, runtime check on the marker).
- **File-offset alignment** (what the writer guarantees *inside the file*): every section, including WEIGHTS, starts at a multiple of **64 bytes**, and every constant tensor's **absolute** file offset `WEIGHTS.offset + data_offset` is a multiple of 64. The header field `weight_alignment` records this value and is **exactly 64 in v1.0** (any other value is rejected, H10). The two rules are independent: the section offset is aligned as a section, and each tensor's absolute offset is aligned on its own (the checks do not assume one implies the other). Padding bytes are zero. (AVX2 needs 32; 64 equals a cache line and leaves room for AVX-512.)
- **Memory alignment is a separate property** (what the loader guarantees *in RAM*). File-offset alignment only makes the *offsets* suitable; a pointer is aligned only if the buffer holding file offset 0 is itself aligned. The loader must therefore place the file image in a buffer whose base address is a multiple of 64 (for the initial loader: an **internally allocated** aligned buffer, e.g. `_aligned_malloc(file_size, 64)`, into which the whole file is read; caller-provided buffers and memory-mapping are deferred) and may issue aligned SIMD loads on weights only after confirming `(uintptr_t)(base + WEIGHTS.offset + data_offset) % 64 == 0` for every tensor (check T7b). Activation buffers are allocated by the runtime, not described by the file, and have their own alignment requirement.
- **Offsets** inside records are `u32`/`u64` byte offsets as stated per field. A section's `offset` is from the start of the file.
- All structs are described byte-by-byte; implementations must not rely on C++ struct layout, and must read with `memcpy` (or equivalent) into locals, never by casting file bytes to a pointer of a wider type without alignment proof.
- Reserved fields and padding must be written as zero. Loaders of version 1.0 must **reject** nonzero reserved fields in the header (so they can be given meaning later only under a new version).

## 4. File layout

```
offset 0        +--------------------------------------+
                | FileHeader              128 bytes     |
offset 128      +--------------------------------------+
                | Section directory   N x 32 bytes      |  N = 5 in v1.0 -> 160 bytes
offset 320      +--------------------------------------+  (each section 64-byte aligned,
                | STRINGS   raw UTF-8 names             |   padded with zeros)
                +--------------------------------------+
                | TENSORS   tensor_count x 64 bytes     |
                +--------------------------------------+
                | NODES     node_count   x 96 bytes     |
                +--------------------------------------+
                | SOURCE_DIGEST  48 bytes (optional)    |
                +--------------------------------------+
                | WEIGHTS   constant tensor data        |  every tensor weight_alignment-aligned
                +--------------------------------------+
                                                      file_size
```
Sections appear in the order above in v1.0 files written by the official converter, but the
loader must locate them only through the directory (ordering and gaps are not relied upon; overlaps are rejected).

## 5. FileHeader (128 bytes, offset 0)

| Off | Size | Type | Field | Value / rule |
|---:|---:|---|---|---|
| 0 | 8 | bytes | `magic` | `89 43 56 52 54 0D 0A 1A` (`\x89 C V R T \r \n \x1A`; high bit and CRLF/EOF bytes detect text-mode or 7-bit corruption) |
| 8 | 2 | u16 | `version_major` | 1. Loader rejects any other major. |
| 10 | 2 | u16 | `version_minor` | 0. Loader accepts any minor (see §12). |
| 12 | 4 | u32 | `header_size` | 128 in v1.0; must be >= 128, multiple of 8, and <= `section_dir_offset`. Fields beyond 128 are ignored. |
| 16 | 8 | u64 | `file_size` | Must equal the actual file length exactly. |
| 24 | 4 | u32 | `endian_marker` | `0x01020304` (bytes `04 03 02 01`). |
| 28 | 4 | u32 | `flags` | bit 0 = `HAS_FILE_CRC32` (the official converter sets it); all other bits reserved, must be 0 (unknown set bit -> reject). |
| 32 | 8 | u64 | `section_dir_offset` | 128 in v1.0; multiple of 8. |
| 40 | 4 | u32 | `section_count` | 5 in v1.0 (4 required + SOURCE_DIGEST); at most 64. |
| 44 | 4 | u32 | `section_entry_size` | 32 in v1.0; must be >= 32. |
| 48 | 4 | u32 | `tensor_count` | 92 for ResNet-18 *(derived)*. Must equal TENSORS `count`. |
| 52 | 4 | u32 | `node_count` | 49 *(measured)*. Must equal NODES `count`. |
| 56 | 4 | u32 | `input_tensor_id` | 0. Must be `< tensor_count`, kind `GRAPH_INPUT`. |
| 60 | 4 | u32 | `output_tensor_id` | 91. Must be `< tensor_count`, kind `GRAPH_OUTPUT`. |
| 64 | 4 | u32 | `model_name_offset` | Offset into STRINGS; the name range is validated by H12. |
| 68 | 4 | u32 | `model_name_length` | Bytes, no terminator, 1..255. `"resnet18"` (8). |
| 72 | 4 | u32 | `preproc_kind` | 0 = none, 1 = ImageNet RGB (below). Other values -> reject (H13). |
| 76 | 2 | u16 | `preproc_resize_short` | 256 (shorter side, bilinear, antialias). **0 if kind=0** (checked, H13). |
| 78 | 2 | u16 | `preproc_crop` | 224 (center crop, square). **0 if kind=0**. |
| 80 | 12 | f32[3] | `preproc_mean` | 0.485, 0.456, 0.406 (RGB order). **All-zero bits if kind=0**; otherwise finite. |
| 92 | 12 | f32[3] | `preproc_std` | 0.229, 0.224, 0.225. **All-zero bits if kind=0**; otherwise finite and > 0. |
| 104 | 4 | u32 | `weight_alignment` | **Exactly 64** in v1.0; any other value -> reject (H10). The field exists so a later version can state a different alignment explicitly. Governs the absolute alignment of every constant tensor (§3, T7). |
| 108 | 4 | u32 | `file_crc32` | CRC-32 (IEEE 802.3, as zlib) of **all** file bytes `[0, file_size)` with these 4 bytes treated as zero (so the header and every section are covered). Meaningful only if `flags.HAS_FILE_CRC32` is set, otherwise must be 0. **Verified by default** by the loader; callers may explicitly disable it (cost: one pass over ~47 MB) - see H11. |
| 112 | 16 | bytes | `reserved` | Zero. |

Preprocessing metadata is validated structurally (H13) and, for the official ResNet-18 loader, exactly (G5). It is **metadata only**: the runtime consumes already-normalised FP32 NCHW tensors and never applies it.
It documents the contract with the Python references (RGB -> resize 256 -> center crop 224 -> /255 -> (x-mean)/std).

## 6. Section directory (`section_count` x `section_entry_size`, v1.0: 32 bytes each)

| Off | Size | Type | Field | Rule |
|---:|---:|---|---|---|
| 0 | 4 | u32 | `id` | 1 STRINGS, 2 TENSORS, 3 NODES, 4 WEIGHTS, 5 SOURCE_DIGEST. Each id at most once. |
| 4 | 4 | u32 | `flags` | bit 0 = REQUIRED (loader must understand this id or reject). v1.0 sections 1-4 are REQUIRED; **section 5 (SOURCE_DIGEST) is not REQUIRED** (flag 0), so a loader that does not know it skips it. Other bits reserved, must be 0. |
| 8 | 8 | u64 | `offset` | Multiple of 64 (including WEIGHTS); >= `section_dir_offset + section_count*section_entry_size`. |
| 16 | 8 | u64 | `size` | Bytes in use (excluding trailing padding). `offset + size <= file_size`, no overflow. |
| 24 | 4 | u32 | `count` | Record count (STRINGS, WEIGHTS: 0). |
| 28 | 4 | u32 | `record_size` | Bytes per record (TENSORS >= 64, NODES >= 96; STRINGS, WEIGHTS: 0). Loader strides by this value, so later minor versions may append fields. |

Sections must not overlap each other, the header or the directory. For TENSORS and NODES: `size == count * record_size`, **computed with overflow-checked 64-bit multiplication** (and the directory extent `section_dir_offset + section_count * section_entry_size` likewise); a product that overflows `u64`, or does not fit inside `file_size`, is a rejection, never a wrapped value.

## 7. STRINGS section

Raw concatenated UTF-8 bytes with no terminators and no required order. A name is a `(offset u32, length u32)`
pair into this section; `offset + length <= STRINGS.size`. Names (when present) must be valid UTF-8 with no embedded NUL bytes, and length <= 255. Tensor names and the model name must be non-empty; **node names may be empty** (`name_length == 0`, in which case `name_offset` must be 0). Both name pairs are validated by the same routine: range check with overflow-checked `offset + length <= STRINGS.size`, then UTF-8/NUL scan.
Names are informational (debugging, matching against ONNX/reference tensors); execution uses IDs only.
For the current model *(derived)*: 1,930 bytes, padded to 1,984.

## 7.1 SOURCE_DIGEST section (id 5, optional, not REQUIRED)

Provenance of the model: a digest of the **exact bytes of the ONNX file** the converter read (not of a re-serialised model).

| Off | Size | Type | Field | Rule |
|---:|---:|---|---|---|
| 0 | 4 | u32 | `algorithm` | 1 = SHA-256. Other values are unknown algorithms (see D2). |
| 4 | 4 | u32 | `digest_length` | 32 for algorithm 1. |
| 8 | 8 | u64 | `source_size` | Size in bytes of the source file. 46,826,588 for the current `resnet18.onnx` *(measured)*. |
| 16 | 32 | bytes | `digest` | SHA-256 of the source file; raw bytes, not hex. |

Section directory entry: `id=5`, `flags=0`, `size=48`, `count=0`, `record_size=0`; padded to 64. The section is **informational**:
the loader never uses it to decide how to execute and a mismatch with any external file is not a load error (tools may compare it).
Validation: D1 size is exactly 48 for algorithm 1 (and >= 8 otherwise); D2 an unknown `algorithm` is **ignored** (section skipped, not an error, because the section is not REQUIRED), but a known algorithm with the wrong `digest_length` is corrupt; D3 `source_size > 0`; D4 at most one SOURCE_DIGEST section. If the file has no such section the loader loads normally.
The official converter always writes it. Current value *(measured, for the unchanged `artifacts/model/resnet18.onnx`)*: `e4648df5dde591029959d162925481b9986853a6eaf212ba234f949278dc5339`.

## 8. TENSORS section: `TensorRecord` (64 bytes)

Tensor ID = index in this array. All tensors are listed, including graph input/output and intermediates, so a loader can plan activation memory from the file alone.

| Off | Size | Type | Field | Rule |
|---:|---:|---|---|---|
| 0 | 4 | u32 | `id` | Equals the record's index. |
| 4 | 4 | u32 | `name_offset` | See §7. |
| 8 | 4 | u32 | `name_length` | 1..255. Names unique across tensors. |
| 12 | 4 | u32 | `dtype` | 1 = FP32. (2 = INT32, 3 = INT64 reserved, rejected in v1.0.) |
| 16 | 4 | u32 | `kind` | 1 GRAPH_INPUT, 2 GRAPH_OUTPUT, 3 CONSTANT, 4 INTERMEDIATE. |
| 20 | 4 | u32 | `rank` | 1..4. |
| 24 | 16 | u32[4] | `dims` | First `rank` entries >= 1 and each <= 2^24; remaining entries 0. Row-major, outermost first (NCHW for activations; OIHW for conv weights). |
| 40 | 8 | u64 | `data_offset` | CONSTANT: byte offset **relative to the WEIGHTS section start**, multiple of `weight_alignment` (64). Other kinds: `0xFFFFFFFFFFFFFFFF`. |
| 48 | 8 | u64 | `data_size` | CONSTANT: `num_elements * 4`. Other kinds: 0. |
| 56 | 4 | u32 | `num_elements` | Product of `dims[0..rank)`, computed with overflow checks; stored redundantly so the loader compares instead of trusting. |
| 60 | 4 | u32 | `reserved` | Zero. |

**Tensor numbering (converter rule, so output is deterministic):**
id 0 = graph input; ids 1..42 = constants in order of first use by nodes in execution order; ids 43..91 = node outputs, where
node `k` produces id `43+k`. The graph output (`logits`) is id 91. The generic checks (T, N, G1-G4, G6) follow references and do not depend on this numbering, but the converter must produce it and the ResNet-18 validation (G5) requires it exactly.

**Weight layout.** Constants are stored in their ONNX layout, no repacking: Conv weights `[O,I,kh,kw]`, Conv/Gemm biases `[O]`,
Gemm weight `[N,K]` (matches `transB=1`). Repacking for the AVX2 kernels is a runtime concern (done at load time or by a later format version/section), not part of v1.0.
WEIGHTS size *(derived)*: 46,738,880 bytes (46,738,848 payload + 32 bytes of padding). Each tensor is padded up to a multiple of `weight_alignment` (64).

## 9. NODES section: `NodeRecord` (96 bytes)

Execution order = array order; nodes are already topologically sorted and the loader executes them in that order.

| Off | Size | Type | Field | Rule |
|---:|---:|---|---|---|
| 0 | 4 | u32 | `index` | Equals the record's index. |
| 4 | 4 | u32 | `op` | Operator id, table below. |
| 8 | 4 | u32 | `name_offset` | See §7 (ONNX node name, e.g. `node_Conv_291`). |
| 12 | 4 | u32 | `name_length` | 0..255; 0 means no name (then `name_offset` = 0). |
| 16 | 4 | u32 | `num_inputs` | Must match the operator table. |
| 20 | 4 | u32 | `num_outputs` | 1 for all v1.0 operators. |
| 24 | 12 | u32[3] | `input_ids` | First `num_inputs` entries are tensor IDs; the rest are `0xFFFFFFFF`. |
| 36 | 8 | u32[2] | `output_ids` | First `num_outputs` valid; the rest `0xFFFFFFFF`. |
| 44 | 4 | u32 | `reserved` | Zero. |
| 48 | 48 | i32[12] | `attrs` | Operator-specific, below. Unused words zero. |

Operator table (v1.0). Shapes are NCHW; "x" is input 0.

| `op` | Name | Inputs | Constraint on inputs | `attrs` words (index: meaning) |
|---:|---|---|---|---|
| 1 | Conv | 3: x, W, bias | W and bias are CONSTANT; W `[O,I,kh,kw]`, bias `[O]`; `I == C_in` (group = 1) | 0 kh, 1 kw, 2 stride_h, 3 stride_w, 4 pad_top, 5 pad_left, 6 pad_bottom, 7 pad_right, 8 dil_h, 9 dil_w, 10 group |
| 2 | Relu | 1 | output shape = input shape | none |
| 3 | Add | 2 | identical shapes (no broadcasting) | none |
| 4 | MaxPool | 1 | | 0 kh, 1 kw, 2 stride_h, 3 stride_w, 4 pad_top, 5 pad_left, 6 pad_bottom, 7 pad_right, 8 dil_h, 9 dil_w, 10 ceil_mode |
| 5 | Gemm | 3: A, B, C | B and C CONSTANT; A `[M,K]`, B `[N,K]` (transB=1), C `[N]` | 0 transA, 1 transB, 2 alpha (f32 bit pattern), 3 beta (f32 bit pattern) |
| 6 | ReduceMean | 1 | rank-4 input | 0 keepdims, 1 num_axes, 2.. axes (non-negative, ascending, unique). Here: `1, 2, 2, 3` |
| 7 | Reshape | 1 | element count preserved | 0 rank, 1.. target dims (all >= 1; no 0/-1 semantics). Here: `2, 1, 512` |

v1.0 loaders additionally require: Conv `group==1`; Conv and MaxPool `dilation==1`, kernel and stride >= 1, pads in `[0,kernel)`; MaxPool `ceil_mode==0`;
Gemm `transA==0`, `transB==1`, `alpha==beta==1.0`; ReduceMean `keepdims==1`. These restrict the format to what the one target graph needs; anything else is a **new `op` id or a minor/major bump**, never a silent reinterpretation.

Output shapes are **declared by the TENSORS records, not inferred at load time**; the loader verifies them against the operator rules (§11, check G6). Conv/MaxPool output size: `floor((in + pad_begin + pad_end - dil*(k-1) - 1)/stride) + 1`.

## 10. Graph metadata and tensor roles

- Fixed input: tensor `input_tensor_id`, FP32, rank 4, dims `[1,3,224,224]`, kind GRAPH_INPUT (exactly one such tensor).
- Output: tensor `output_tensor_id`, FP32, dims `[1,1000]`, kind GRAPH_OUTPUT (exactly one).
- Constants have no producer; every INTERMEDIATE and the GRAPH_OUTPUT have exactly one producing node; the GRAPH_INPUT has none.
- The ResNet-18 loader additionally performs the mandatory model-specific validation G5 (§11.1), separate from generic format validity.

## 11. Validation requirements for a loader

The loader reads the whole file (or maps it) once, runs **all** checks below on the byte range, and only then builds in-memory structures.
All arithmetic on sizes/offsets uses `u64` with explicit overflow checks (`a + b < a` => reject). No check may read outside `[0, file_size)`. Any failure returns an error code and message naming the check; no partial model is exposed.
The loader never follows a pointer taken from the file and never allocates based on an unchecked count (cap: `tensor_count`, `node_count` <= 65,536; `section_count` <= 64).

| # | Check | Reject when |
|---|---|---|
| H1 | Minimum size | file shorter than 128 bytes |
| H2 | Magic | first 8 bytes differ |
| H3 | Endianness | `endian_marker != 0x01020304` |
| H4 | Version | `version_major != 1` |
| H5 | Header size | `header_size < 128`, not multiple of 8, or > `section_dir_offset` |
| H6 | Truncation / extension | `file_size` != real file length |
| H7 | Reserved/flags | any `flags` bit other than bit 0 set, or any `reserved` field nonzero |
| H8 | Counts | `tensor_count`/`node_count` zero or above caps; `section_entry_size < 32`; `section_count > 64` |
| H9 | I/O ids | `input_tensor_id`/`output_tensor_id` >= `tensor_count`, equal, or wrong `kind`/dtype/shape |
| H10 | Alignment parameter | `weight_alignment != 64` |
| H12 | Model name | `model_name_length` is 0 or > 255; `model_name_offset + model_name_length` overflows or exceeds STRINGS.size (checked after STRINGS is located, S-checks first); bytes not valid UTF-8; contains a NUL byte |
| H13 | Preprocessing | `preproc_kind` not 0/1; kind 0 with any of resize/crop/mean/std nonzero (bitwise); kind 1 with `crop == 0`, `crop > resize_short`, or mean/std non-finite or std <= 0 |
| H11 | Checksum | Verification is **on by default** (a loader option may disable it explicitly, e.g. `verify_checksum=false`). When on: `HAS_FILE_CRC32` clear -> reject (`ChecksumMissing`); computed CRC-32 over `[0,file_size)` with bytes 108..111 zeroed != `file_crc32` -> reject. When `HAS_FILE_CRC32` is clear, `file_crc32` must be 0 whether or not verification is on. |
| S1 | Directory bounds | directory outside file, or overflows |
| S2 | Section bounds | `offset + size > file_size`, overflow, or inside header/directory |
| S3 | Section alignment | any section `offset % 64 != 0` (WEIGHTS included) |
| S4 | Overlap / duplicates | two sections overlap or share an id |
| S5 | Required sections | STRINGS, TENSORS, NODES, WEIGHTS missing; unknown id with REQUIRED set (unknown ids without REQUIRED are skipped) |
| S7 | SOURCE_DIGEST | any of D1-D4 in §7.1 (if the section is present) |
| S6 | Record geometry | `count * record_size` or `section_dir_offset + section_count * section_entry_size` overflows `u64`; `size != count*record_size`; `record_size` below the v1.0 minimum; `count` != header counts |
| T1 | Index/id | `TensorRecord.id != index` |
| T2 | Names | name range outside STRINGS, empty, >255, invalid UTF-8, or duplicate |
| T3 | Type | `dtype != 1` |
| T4 | Dimensions | `rank` not in 1..4, any used dim 0 or > 2^24, unused dim nonzero |
| T5 | Element count | `num_elements` != product (with overflow checks) |
| T6 | Kind | unknown `kind`; wrong count of GRAPH_INPUT/GRAPH_OUTPUT (exactly one each) |
| T7 | Constant storage | CONSTANT with `data_size != num_elements*4`; `data_offset % weight_alignment != 0`; `data_offset + data_size` overflows or exceeds WEIGHTS.size; or **absolute** offset `WEIGHTS.offset + data_offset` (overflow-checked) not a multiple of `weight_alignment` |
| T7b | Runtime address | (loader, after reading into its buffer) `(uintptr_t)(base + WEIGHTS.offset + data_offset) % weight_alignment != 0`, i.e. the buffer allocation was not aligned to 64 |
| T8 | Non-constant storage | non-constant with `data_offset != ~0` or `data_size != 0` |
| T9 | Weight overlap | two constants' ranges overlap (sort by offset, compare neighbours) |
| N1 | Index/op | `NodeRecord.index != index`; `op` not in 1..7 |
| N2 | Arity | `num_inputs`/`num_outputs` differ from the operator table |
| N3 | References | any used id >= `tensor_count`; unused slot not `0xFFFFFFFF` |
| N4 | Roles | Conv W/bias, Gemm B/C not CONSTANT; node output is a CONSTANT or the GRAPH_INPUT |
| N5 | Attributes | outside the v1.0 restrictions in §9, unused attr words nonzero, ReduceMean/Reshape lengths out of range |
| N6 | Names | non-empty name range outside STRINGS, overflow, > 255 bytes, invalid UTF-8 or embedded NUL; empty name (`name_length == 0`) with `name_offset != 0` (an empty node name is otherwise valid) |
| G1 | Single producer | a tensor produced by two nodes, or an INTERMEDIATE/GRAPH_OUTPUT with no producer |
| G2 | Topological order | a node consumes a non-constant, non-input tensor not yet produced by an earlier node (also rules out cycles) |
| G3 | No dead graph | the graph output not reachable from the graph input (recommended; warn-level for unused constants) |
| G4 | Unused tensors | a tensor neither consumed nor graph output/input (reject in v1.0; the converter produces none) |
| G5 | Model-specific (**mandatory** in the ResNet-18 loader) | the file does not match the ResNet-18 architecture, connectivity, attributes, shapes, IDs and metadata listed exactly in §11.1 (weight *values* are not checked) |
| G6 | Shape rules | declared output shape != operator rule (Conv/MaxPool formula, Add equal shapes, Relu identity, Gemm `[M,N]`, ReduceMean with keepdims, Reshape count) or Conv/Gemm weight dims inconsistent with input channels/K |

### 11.1 G5: mandatory ResNet-18 structural validation

G5 runs after the generic checks pass. It compares the file against an expected structure that the loader can generate from a few constants (channel/stride tables below); a mismatch in **any** item rejects the file as `UnsupportedModel`. It validates *structure*, not *values*: **weight and bias values are not compared with the original pretrained checkpoint**, so fine-tuned or otherwise retrained weights of the same architecture load. (Values are only guaranteed to be 4-byte-addressable FP32 data; an optional loader mode may additionally reject NaN/Inf, but this is not part of G5.)

**Counts and IDs.** `tensor_count == 92`, `node_count == 49`; `input_tensor_id == 0`, `output_tensor_id == 91`. Tensor numbering is canonical (§8): id 0 input; ids 1-42 constants in order of first use by nodes; node `k` produces id `43+k`. Kinds: id 0 GRAPH_INPUT, 1-42 CONSTANT, 43-90 INTERMEDIATE, 91 GRAPH_OUTPUT. All dtypes FP32. Names are not checked. Header: `preproc_kind == 1`, resize 256, crop 224, mean/std exactly the ImageNet values in §5; `weight_alignment == 64`.

**Execution order and connectivity.** `x` below is the previous node's output unless stated. Node indices are exact. `Add(a, b)` lists inputs in order (main branch first, skip branch second). `ds` = downsample.

| Nodes | Pattern |
|---|---|
| 0 | Conv(`input`, W, b) |
| 1 | Relu(node 0) |
| 2 | MaxPool(node 1) |
| Stage 1 (nodes 3-12), block 0 (3-7) and block 1 (8-12) | Both blocks: `c1=Conv(in)`, `Relu(c1)`, `c2=Conv(.)`, `Add(c2, in)`, `Relu(.)`, where `in` is the block input (node 2 for block 0, node 7 for block 1) |
| Stage 2 (nodes 13-23), 3 (24-34), 4 (35-45), block 0 | 6 nodes: `c1=Conv(in)`, `Relu(c1)`, `c2=Conv(.)`, `d=Conv(in)` (ds), `Add(c2, d)`, `Relu(.)` |
| Stage 2/3/4 block 1 (nodes 19-23, 30-34, 41-45) | 5 nodes as stage 1: `Conv, Relu, Conv, Add(c2, in), Relu` with `in` = previous block's final Relu |
| 46 | ReduceMean(node 45) |
| 47 | Reshape(node 46) |
| 48 | Gemm(node 47, `fc.weight`, `fc.bias`); output id 91 |

Each Conv's weight and bias inputs are CONSTANT tensors used by exactly that one Conv. Every non-constant tensor is consumed exactly as the table implies; in particular a block input is consumed by two nodes (its first Conv and the Add in identity blocks, or its first Conv and the ds Conv in stage 2-4 block 0, whose Add then consumes the ds output instead).

**Operator attributes** (exact values):

| Node | Attributes |
|---|---|
| Conv (stem, node 0) | kernel 7x7, stride 2x2, pads 3/3/3/3, dilation 1x1, group 1 |
| Conv (all 16 "3x3" convs) | kernel 3x3, pads 1/1/1/1, dilation 1x1, group 1; stride 2x2 for the first Conv of block 0 in stages 2-4 (nodes 13, 24, 35), 1x1 otherwise |
| Conv (3 ds convs, nodes 16, 27, 38) | kernel 1x1, stride 2x2, pads 0/0/0/0, dilation 1x1, group 1 |
| MaxPool (node 2) | kernel 3x3, stride 2x2, pads 1/1/1/1, dilation 1x1, `ceil_mode` 0 |
| ReduceMean (node 46) | `keepdims` 1, `num_axes` 2, axes `[2,3]` |
| Reshape (node 47) | rank 2, dims `[1,512]` |
| Gemm (node 48) | `transA` 0, `transB` 1, alpha = beta = 1.0 (bit pattern `0x3F800000`) |
| Relu, Add | no attributes (all words zero) |

**Tensor shapes and parameter dimensions** (batch 1; stage `s=1..4` has `C = 64,128,256,512` and spatial size `H = 56,28,14,7`):

| Tensor | Dims |
|---|---|
| `input` | `[1,3,224,224]` |
| node 0 and 1 outputs | `[1,64,112,112]` |
| node 2 output | `[1,64,56,56]` |
| every output inside stage `s` | `[1,C,H,H]` |
| node 46 output | `[1,512,1,1]` |
| node 47 output | `[1,512]` |
| node 48 output (`logits`) | `[1,1000]` |
| stem Conv W / b | `[64,3,7,7]` / `[64]` |
| stage `s` block 0 conv1 W | `[C, Cprev, 3,3]`, where `Cprev` is the previous stage's `C` (64 for `s=1`, the stem/MaxPool channel count) |
| stage `s` all other 3x3 conv W | `[C, C, 3,3]` |
| stage `s` ds conv W (s=2,3,4) | `[C, Cprev, 1,1]` |
| every conv bias | `[Cout]` |
| `fc.weight` / `fc.bias` | `[1000,512]` / `[1000]` |

This set pins every one of the 42 constants and 49 node outputs. Fixed totals follow: 11,684,712 FP32 constant values and 46,738,848 payload bytes *(measured)*; a mismatch is already caught by T7 and the dimension rules above.

"Incompatible" files (different major version, required unknown section, unsupported dtype/op) and "malformed" files (everything else) both fail loading; the error code distinguishes `UnsupportedVersion/Feature` from `Corrupt`, so tooling can tell the user to upgrade rather than to re-export.

## 12. Evolution and compatibility

**Invariant: within a major version, the numerical meaning of a file must never change for a loader that accepts it.** A loader may accept a newer-minor file only if everything it ignores is irrelevant to the numbers it computes.

- **Major version** changes may alter anything; a loader rejects other majors.
- **Minor version** changes are backward compatible only for additions an older loader can *safely ignore*:
  (a) appending fields to the end of fixed records (older loaders stride by `record_size` and ignore the tail), **only if** those fields are informational or optimisation hints whose absence from the computation cannot change results (e.g. a profiling hint, a debug name offset); (b) appending header bytes past offset 128 (via `header_size`) under the same condition; (c) adding **non-REQUIRED** sections (e.g. SOURCE_DIGEST, provenance, optional pre-packed copies of weights that are also present in plain form); (d) using reserved *section flag* bits that are not REQUIRED.
- **Anything that changes how the graph must be executed or interpreted is not a silent minor change.** Examples: a new operator, a new dtype, a new weight layout used *instead of* the plain one, changed attribute meaning, fused operators, quantisation scales. These must be introduced by at least one of: a **new `op` id** (older loaders reject unknown ids, N1), a **new REQUIRED section** (older loaders reject unknown required ids, S5), or a **major version bump**. A new field in an existing record that an older loader would ignore but that alters semantics is forbidden.
- Existing `op` ids, attribute word positions and enum values are never reused, renumbered or redefined; an op whose semantics must change gets a new id.
- New attribute needs beyond 12 words -> a larger `record_size` in a later minor version, subject to the safe-to-ignore rule, otherwise a new op id.
- Candidate future sections (not in v1.0): pre-packed conv weights for AVX2 (non-REQUIRED, plain weights still present), FP16/INT8 weights (REQUIRED), reference-output hashes, activation-arena plan.

## 12.1 Deterministic serialization (required)

**Requirement.** The same ONNX input file (identical bytes) and the same converter settings must produce **byte-identical** `.cvrt` files, on any run, working directory, output path, user account or machine of the same platform class. A conforming writer therefore follows these rules; nothing in the file may depend on anything else.

1. **Content only:** no timestamps, host or user names, file-system paths, process ids, random or UUID identifiers, converter build/version strings or environment-dependent values. (The only provenance stored is the format version and the SOURCE_DIGEST of the input bytes.)
2. **Ordering is fixed by the spec, never by hash-map or directory iteration:**
   - **Sections:** file order is STRINGS, TENSORS, NODES, SOURCE_DIGEST, WEIGHTS; the directory lists entries sorted by `offset` ascending (so ids appear as 1, 2, 3, 5, 4).
   - **Tensors:** canonical ids (§8): input, then constants in order of first use by the nodes in execution order (inputs scanned left to right), then node outputs in node order.
   - **Nodes:** the source graph's node order is kept as is (it must already be topologically sorted; the converter fails rather than reorders).
   - **Strings:** STRINGS is written with the model name first, then tensor names in tensor-id order, then node names in node-index order; each string appended once, **no deduplication, no separators or padding between strings** (empty node names add nothing); trailing padding to 64 is zero.
   - **Weights:** in tensor-id order, each starting at the next multiple of 64.
3. **Padding and reserved bytes are zero** everywhere (header reserved, record reserved, section and tensor padding, directory padding up to the first section).
4. **Values are copied, not recomputed:** weights are copied verbatim from the ONNX raw data (no arithmetic, no re-folding, no layout change); attribute values are integers or the fixed bit patterns in §9. All multi-byte values are written with explicit little-endian encoding independent of the host.
5. **Reproducible integrity data:** `SOURCE_DIGEST` is the SHA-256 of the ONNX file bytes as read; `file_crc32` is computed last over the final bytes with its own four bytes zeroed (§5). Both are pure functions of the file content.
6. `file_size`, all section offsets/sizes and counts are pure functions of the above.

**Phase 2.2 test requirement.** The converter test suite must include a determinism test that (a) converts the same `artifacts/model/resnet18.onnx` **twice in separate converter invocations**, to different output paths (and, where practical, from different working directories), and asserts the two outputs are **byte-for-byte equal** (size and full content, plus equal SHA-256); (b) recomputes `file_crc32` and the SOURCE_DIGEST independently of the writer and compares them with the stored values; (c) scans the file and asserts that every padding and reserved byte is zero and that the file contains neither of the two output path strings. A failure of (a) is a converter bug even if the output validates.

## 13. Example (illustrative, from the real model)

Header (selected fields): `magic=89 43 56 52 54 0D 0A 1A`, `version 1.0`, `header_size=128`, `file_size=46,751,872`,
`endian_marker` bytes `04 03 02 01`, `section_dir_offset=128`, `section_count=5`, `tensor_count=92`, `node_count=49`,
`input_tensor_id=0`, `output_tensor_id=91`, `preproc_kind=1 (256, 224, mean, std)`, `weight_alignment=64`, `flags=1 (HAS_FILE_CRC32)`, `file_crc32=` the computed CRC-32 (not predicted here).

Section directory *(derived; for the official converter's layout)*:

| id | section | offset | size (used) | count | record_size | flags |
|---:|---|---:|---:|---:|---:|---|
| 1 | STRINGS | 320 | 1,930 | 0 | 0 | REQUIRED |
| 2 | TENSORS | 2,304 | 5,888 (92x64) | 92 | 64 | REQUIRED |
| 3 | NODES | 8,192 | 4,704 (49x96) | 49 | 96 | REQUIRED |
| 5 | SOURCE_DIGEST | 12,928 | 48 | 0 | 0 | none (optional) |
| 4 | WEIGHTS | 12,992 | 46,738,880 | 0 | 0 | REQUIRED |

(The directory is 5 x 32 = 160 bytes at offset 128, ending at 288; the first section starts at the next multiple of 64, 320. STRINGS 1,930 pads to 1,984 -> TENSORS at 2,304; TENSORS 5,888 is already a multiple of 64 -> NODES at 8,192; NODES 4,704 pads to 4,736 -> SOURCE_DIGEST at 12,928; its 48 bytes pad to 64 -> WEIGHTS at 12,992; WEIGHTS ends at 12,992 + 46,738,880 = **46,751,872 = file_size**. Directory entries may appear in any order; here they are listed in file order.)

Tensor records:

| id | name | kind | dims | data_offset | data_size |
|---:|---|---|---|---:|---:|
| 0 | `input` | GRAPH_INPUT | 1,3,224,224 | ~0 | 0 |
| 1 | `conv1.weight` | CONSTANT | 64,3,7,7 | 0 | 37,632 |
| 2 | `conv1.weight_bias` | CONSTANT | 64 | 37,632 | 256 |
| 3 | `layer1.0.conv1.weight` | CONSTANT | 64,64,3,3 | 37,888 | 147,456 |
| 41 | `fc.weight` | CONSTANT | 1000,512 | 44,686,848 | 2,048,000 |
| 42 | `fc.bias` | CONSTANT | 1000 | 46,734,848 | 4,000 |
| 43 | `getitem` | INTERMEDIATE | 1,64,112,112 | ~0 | 0 |
| 91 | `logits` | GRAPH_OUTPUT | 1,1000 | ~0 | 0 |

(Offsets are from the start of WEIGHTS (absolute file offset = 12,992 + `data_offset`, e.g. `conv1.weight` at 12,992 = 203 x 64); each tensor is rounded up to 64 bytes: 37,632 is already a multiple of 64, 256 is, 147,456 is.
`fc.bias` is 4,000 bytes, the section ends at 46,734,848 + 4,032 = 46,738,880.)

Node 0 (`node_Conv_291`): `op=1`, `num_inputs=3`, `input_ids=[0,1,2]`, `output_ids=[43]`,
`attrs=[7,7, 2,2, 3,3,3,3, 1,1, 1, 0]`. Node 1 (`node_relu`): `op=2`, `input_ids=[43]`, `output_ids=[44]`.
Node 46 (`node_mean`): `op=6`, `input_ids=[88]`, `output_ids=[89]`, `attrs=[1, 2, 2, 3, 0...]`.
Node 48 (`node_linear`): `op=5`, `input_ids=[90,41,42]`, `output_ids=[91]`, `attrs=[0, 1, 0x3F800000, 0x3F800000, 0...]`.

## 14. Rationale

- **Fixed-size records (64 B tensor, 96 B node)** give O(1) indexing, trivial bounds checks (`count*record_size`) and no pointer fix-ups. Variable data lives only in two places: names (STRINGS) and weights (WEIGHTS). Operator attributes are a fixed block of 12 `i32` words with an op-specific meaning: the largest need is Conv/MaxPool (11 values), so variable-length attributes were unnecessary and a TLV attribute encoding would add parsing complexity for no gain. Because the loader strides by `record_size`, records can still grow in later minor versions.
- **Section directory** instead of hard-coded offsets: lets writers align sections, lets later versions add sections that old loaders skip, and keeps the header small and static.
- **IDs, not names, for wiring.** Names cost bytes and string compares; they are kept only for diagnostics and for matching against the reference tensors.
- **Intermediate tensors are stored (shape only).** This costs ~6 KB and lets the future memory planner and the loader's shape checks (G6) work without a runtime shape-inference pass.
- **Folding the INT64 constants into attributes** removes the only non-FP32 tensors, so v1.0 has a single dtype and the weight store is purely FP32.
- **Weights keep the ONNX layout** to make the converter trivial and bit-exactly checkable against the ONNX initializers; packing for AVX2 is a performance decision that belongs with the kernels (Phase 3+).
- **Little-endian only** because the target (x86-64) and the AVX2 design are little-endian; supporting both would force byte-swapping on 47 MB for no user.
- **Section-relative weight offsets** keep a tensor's offset independent of how much metadata precedes WEIGHTS. Absolute alignment is nevertheless checked **independently** (T7): the WEIGHTS section offset must itself be a multiple of 64 (S3) and every tensor's absolute offset `WEIGHTS.offset + data_offset` must be a multiple of 64, so a file cannot pass by having one rule compensate for a violation of the other.
- **`weight_alignment` fixed at 64.** One value means one code path and no loader-side buffer-size policy; the header field is kept so a later version can say something else explicitly, under the versioning rules of §12.
- **CRC-32 over the whole file, verified by default.** It catches corruption inside weights and header fields that structural checks cannot. The ~47 MB pass is cheap relative to model load and is explicitly disable-able for trusted, repeated loads. A flag bit (not a magic value 0) says whether a CRC is present, because 0 is a valid CRC.
- **SOURCE_DIGEST is a separate optional section** so provenance never affects loading and a loader that predates it skips it.
- **File alignment vs memory alignment are separate rules** (§3): the file can only promise offsets; only the loader's allocator can promise addresses.
- **Version policy** (major = incompatible, minor = additive with REQUIRED flags for anything semantic) avoids a loader silently ignoring something that changes numerical results.
- **Alignment 64** wastes at most 63 bytes per tensor (42 tensors: 32 bytes total here).
- **Deterministic serialization** (§12.1) is a requirement, not a nicety: it makes the file hash a stable identity, lets tests compare writer output byte-for-byte, and keeps `file_crc32`/`SOURCE_DIGEST` reproducible.

## 15. Decisions and open questions

Decisions fixed by review:
- ReduceMean and Reshape remain separate nodes; weights are FP32 in the original ONNX layout and AVX2 packing is deferred; batch size is fixed at 1 for all of v1.x.
- G5 (strict ResNet-18 structural validation, §11.1) is mandatory in the ResNet-18 loader; it validates structure, never weight values.
- `weight_alignment` is exactly 64 in v1.0.
- The initial loader reads the file into an **internally allocated**, 64-byte-aligned buffer; caller-provided buffers and memory-mapping are deferred.
- Whole-file `file_crc32` is verified by default; SOURCE_DIGEST is stored in an optional section.
- Serialization is deterministic (§12.1) and tested in Phase 2.2.

Deferred (not open design questions):
1. **Loader error-code enumeration** (e.g. `Corrupt`, `UnsupportedVersion`, `UnsupportedFeature`, `UnsupportedModel`, `ChecksumMissing`, `ChecksumMismatch`, `Io`) is deferred to the Phase 2.3 loader design.

No other open questions remain for the format itself.
