#include "model/cvrt_validate.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_set>

#include "model/crc32.h"
#include "model/cvrt_parser.h"

namespace convrt::model {
namespace {

using i64 = std::int64_t;

std::string sec_loc(u32 id) {
    return id >= 1 && id <= 5 ? std::string("section ") + section_name(id) : "section id " + std::to_string(id);
}
std::string tensor_loc(size_t i) { return "tensor " + std::to_string(i); }
std::string tensor_loc(size_t i, const std::string& name) { return "tensor " + std::to_string(i) + " '" + name + "'"; }
std::string node_loc(size_t k) { return "node " + std::to_string(k); }

void need(bool cond, ErrorCode code, const char* check, const std::string& where, const std::string& msg) {
    if (!cond) fail(code, check, where, msg);
}
void need(bool cond, const char* check, const std::string& where, const std::string& msg) {
    need(cond, ErrorCode::Corrupt, check, where, msg);
}

// Strict UTF-8 (no overlongs, no surrogates, <= U+10FFFF).
bool valid_utf8(const u8* p, size_t n) {
    size_t i = 0;
    while (i < n) {
        const u8 c = p[i];
        if (c < 0x80) { ++i; continue; }
        size_t len;
        u32 cp, min_cp;
        if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1Fu; min_cp = 0x80; }
        else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0Fu; min_cp = 0x800; }
        else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07u; min_cp = 0x10000; }
        else return false;
        if (n - i < len) return false;
        for (size_t k = 1; k < len; ++k) {
            if ((p[i + k] & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (p[i + k] & 0x3Fu);
        }
        if (cp < min_cp || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        i += len;
    }
    return true;
}

// Shared by model, tensor and node names (spec section 7).
std::string read_name(const ByteView& strings, u32 off, u32 len, const char* check, const std::string& where,
                      bool allow_empty) {
    if (len == 0) {
        need(allow_empty && off == 0, check, where, "empty name not allowed, or empty name with offset != 0");
        return {};
    }
    need(len <= kMaxNameLength, check, where, "name longer than 255 bytes");
    need(strings.contains(off, len), check, where,
         "name range [" + std::to_string(off) + "+" + std::to_string(len) + ") is outside STRINGS (" +
             std::to_string(strings.size()) + " bytes)");
    const u8* p = strings.span(off, len);
    need(std::memchr(p, 0, len) == nullptr, check, where, "name contains a NUL byte");
    need(valid_utf8(p, len), check, where, "name is not valid UTF-8");
    return std::string(reinterpret_cast<const char*>(p), len);
}

i64 floor_div(i64 a, i64 b) {  // b > 0
    i64 q = a / b;
    if (a % b != 0 && a < 0) --q;
    return q;
}

std::vector<u32> dims_of(const TensorInfo& t) { return std::vector<u32>(t.dims.begin(), t.dims.begin() + t.rank); }

bool all_zero(const u8* p, u64 n) {
    for (u64 i = 0; i < n; ++i) if (p[i] != 0) return false;
    return true;
}

constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};

}  // namespace

// ------------------------------------------------------------------------------------ header
void validate_header(const ByteView& file, const FileHeader& h, const LoadOptions& opt) {
    const char* L = "header";
    need(std::equal(h.magic.begin(), h.magic.end(), kMagic.begin()), "H2", L, "bad magic (not a .cvrt file)");
    need(h.endian_marker == kEndianMarker, "H3", L, "endianness marker mismatch (file is not little-endian v1.0)");
    need(h.version_major == 1, ErrorCode::UnsupportedVersion, "H4", L,
         "unsupported major version " + std::to_string(h.version_major) + " (this loader reads 1.x)");
    need(h.header_size >= kHeaderSize && h.header_size % 8 == 0 && h.header_size <= h.section_dir_offset, "H5", L,
         "invalid header_size " + std::to_string(h.header_size));
    need(h.file_size == file.size(), "H6", L,
         "file_size " + std::to_string(h.file_size) + " != actual size " + std::to_string(file.size()) +
             " (truncated or extended file)");
    need((h.flags & ~kFlagHasFileCrc32) == 0, "H7", L, "unknown flag bits set");
    need(h.reserved_zero, "H7", L, "reserved header bytes are nonzero");
    need(h.tensor_count > 0 && h.tensor_count <= kMaxCount && h.node_count > 0 && h.node_count <= kMaxCount &&
             h.section_entry_size >= kSectionEntrySize && h.section_count <= kMaxSections,
         "H8", L, "tensor/node/section counts or section_entry_size out of range");
    need(h.weight_alignment == kWeightAlignment, "H10", L,
         "weight_alignment is " + std::to_string(h.weight_alignment) + ", must be 64");
    const bool has_crc = (h.flags & kFlagHasFileCrc32) != 0;
    if (opt.verify_checksum) {
        need(has_crc, ErrorCode::ChecksumMissing, "H11", L, "HAS_FILE_CRC32 is clear but verification was requested");
        static const u8 zeros[4] = {0, 0, 0, 0};
        u32 st = crc32_update(kCrc32Init, file.data(), kCrcFieldOffset);
        st = crc32_update(st, zeros, 4);
        st = crc32_update(st, file.data() + kCrcFieldOffset + 4, static_cast<size_t>(file.size() - kCrcFieldOffset - 4));
        const u32 crc = crc32_final(st);
        need(crc == h.file_crc32, ErrorCode::ChecksumMismatch, "H11", L,
             "file_crc32 mismatch: stored " + std::to_string(h.file_crc32) + ", computed " + std::to_string(crc));
    }
    need(has_crc || h.file_crc32 == 0, "H11", L, "file_crc32 is nonzero but HAS_FILE_CRC32 is clear");
    need(h.preproc_kind == 0 || h.preproc_kind == 1, "H13", L, "preproc_kind must be 0 or 1");
    if (h.preproc_kind == 0) {
        bool zero = h.preproc_resize_short == 0 && h.preproc_crop == 0;
        for (int i = 0; i < 3; ++i) zero = zero && float_bits(h.preproc_mean[i]) == 0 && float_bits(h.preproc_std[i]) == 0;
        need(zero, "H13", L, "preproc_kind 0 requires zero resize/crop/mean/std");
    } else {
        bool ok = h.preproc_crop != 0 && h.preproc_crop <= h.preproc_resize_short;
        for (int i = 0; i < 3; ++i) {
            ok = ok && std::isfinite(h.preproc_mean[i]) && std::isfinite(h.preproc_std[i]) && h.preproc_std[i] > 0.0f;
        }
        need(ok, "H13", L, "invalid preprocessing values (crop/resize, non-finite mean/std, or std <= 0)");
    }
}

// ------------------------------------------------------------------------------------ directory
SectionTable validate_directory(const ByteView& file, const FileHeader& h, std::vector<std::string>& warnings) {
    const char* L = "section directory";
    SectionTable st;
    u64 bytes = 0, end = 0;
    need(mul_u64(h.section_count, h.section_entry_size, bytes) && add_u64(h.section_dir_offset, bytes, end) &&
             h.section_dir_offset % 8 == 0 && end <= file.size(),
         "S1", L, "directory lies outside the file or its size overflows");
    st.directory_end = end;

    struct Range { u64 start, end; };
    std::vector<Range> ranges;
    ranges.push_back({0, h.header_size});
    ranges.push_back({h.section_dir_offset, end});
    std::unordered_set<u32> seen;
    std::optional<SectionEntry> s1, s2, s3, s4;
    for (u32 i = 0; i < h.section_count; ++i) {
        const SectionEntry e = parse_section_entry(file, h.section_dir_offset + u64{i} * h.section_entry_size);
        const std::string where = sec_loc(e.id);
        need(seen.insert(e.id).second, "S4", where, "duplicate section id");
        need((e.flags & ~kSectionFlagRequired) == 0, "S5", where, "reserved section flag bits set");
        const bool known = e.id >= 1 && e.id <= 5;
        need(known || (e.flags & kSectionFlagRequired) == 0, ErrorCode::UnsupportedFeature, "S5", where,
             "unknown REQUIRED section");
        u64 sec_end = 0;
        need(add_u64(e.offset, e.size, sec_end) && sec_end <= file.size() && e.offset >= st.directory_end, "S2",
             where, "section [" + std::to_string(e.offset) + "+" + std::to_string(e.size) +
                        ") is out of bounds, overflows, or overlaps the header/directory");
        need(e.offset % 64 == 0, "S3", where, "section offset " + std::to_string(e.offset) + " is not a multiple of 64");
        ranges.push_back({e.offset, sec_end});
        st.content_ranges.emplace_back(e.offset, sec_end);
        st.entries.push_back(e);
        switch (e.id) {
            case 1: s1 = e; break;
            case 2: s2 = e; break;
            case 3: s3 = e; break;
            case 4: s4 = e; break;
            case 5: st.digest = e; break;
            default: warnings.push_back("unknown optional section " + std::to_string(e.id) + " skipped"); break;
        }
    }
    for (u32 id = 1; id <= 4; ++id) {
        const auto& s = id == 1 ? s1 : id == 2 ? s2 : id == 3 ? s3 : s4;
        need(s.has_value() && (s->flags & kSectionFlagRequired), "S5", sec_loc(id),
             "required section missing or not marked REQUIRED");
    }
    need(!st.digest || (st.digest->flags & kSectionFlagRequired) == 0, "S5", sec_loc(5), "SOURCE_DIGEST must not be REQUIRED");
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
        return a.start != b.start ? a.start < b.start : a.end < b.end;
    });
    for (size_t i = 1; i < ranges.size(); ++i) {
        need(ranges[i - 1].end <= ranges[i].start, "S4", L, "regions overlap near offset " + std::to_string(ranges[i].start));
    }
    st.strings = *s1; st.tensors = *s2; st.nodes = *s3; st.weights = *s4;

    // S6: record geometry
    need(st.tensors.record_size >= kTensorRecordSize, "S6", sec_loc(2), "record_size below 64");
    need(st.nodes.record_size >= kNodeRecordSize, "S6", sec_loc(3), "record_size below 96");
    need(st.tensors.count == h.tensor_count, "S6", sec_loc(2), "count differs from header tensor_count");
    need(st.nodes.count == h.node_count, "S6", sec_loc(3), "count differs from header node_count");
    u64 t_bytes = 0, n_bytes = 0;
    need(mul_u64(st.tensors.count, st.tensors.record_size, t_bytes) && t_bytes == st.tensors.size, "S6", sec_loc(2),
         "size != count * record_size");
    need(mul_u64(st.nodes.count, st.nodes.record_size, n_bytes) && n_bytes == st.nodes.size, "S6", sec_loc(3),
         "size != count * record_size");
    need(st.strings.count == 0 && st.weights.count == 0, "S6", "STRINGS/WEIGHTS", "count must be 0");
    need(st.strings.record_size == 0 && st.weights.record_size == 0, "S6", "STRINGS/WEIGHTS", "record_size must be 0");
    return st;
}

std::string validate_model_name(const ByteView& strings, const FileHeader& h) {
    return read_name(strings, h.model_name_offset, h.model_name_length, "H12", "model name", false);
}

std::optional<SourceDigest> validate_source_digest(const ByteView& file, const SectionTable& s,
                                                   std::vector<std::string>& warnings) {
    if (!s.digest) return std::nullopt;
    const SectionEntry& d = *s.digest;
    const std::string where = sec_loc(5);
    need(d.count == 0 && d.record_size == 0, "S7", where, "directory count/record_size must be 0");
    need(d.size >= 8, "D1", where, "section smaller than 8 bytes");
    const SourceDigest sd = parse_source_digest(file, d.offset, d.size);
    if (sd.algorithm != 1) {
        warnings.push_back("SOURCE_DIGEST uses unknown algorithm " + std::to_string(sd.algorithm) + ": ignored (spec D2)");
        return std::nullopt;
    }
    need(d.size == kDigestSize, "D1", where, "size must be exactly 48 for SHA-256");
    need(sd.digest_length == 32, "D2", where, "SHA-256 digest_length must be 32");
    need(sd.source_size > 0, "D3", where, "source_size is 0");
    return sd;
}

// ------------------------------------------------------------------------------------ tensors
void validate_tensors(const ByteView& file, const ByteView& strings, ParsedFile& pf) {
    const SectionTable& st = pf.sections;
    const FileHeader& h = pf.header;
    std::unordered_set<std::string> names;
    pf.tensors.reserve(st.tensors.count);  // count <= 65536 and count*record_size lies inside the file (S6)
    u32 inputs = 0, outputs = 0;
    for (u32 i = 0; i < st.tensors.count; ++i) {
        const RawTensor r = parse_tensor(file, st.tensors.offset + u64{i} * st.tensors.record_size);
        TensorInfo t;
        need(r.id == i, "T1", tensor_loc(i), "id field is " + std::to_string(r.id));
        t.id = i;
        t.name = read_name(strings, r.name_offset, r.name_length, "T2", tensor_loc(i), false);
        const std::string where = tensor_loc(i, t.name);
        need(names.insert(t.name).second, "T2", where, "duplicate tensor name");
        need(r.dtype == static_cast<u32>(DType::Fp32), ErrorCode::UnsupportedFeature, "T3", where,
             "unsupported dtype " + std::to_string(r.dtype));
        need(r.rank >= 1 && r.rank <= 4, "T4", where, "rank " + std::to_string(r.rank) + " not in 1..4");
        u64 ne = 1;
        for (u32 d = 0; d < 4; ++d) {
            if (d < r.rank) {
                need(r.dims[d] >= 1 && r.dims[d] <= kMaxDim, "T4", where,
                     "dimension " + std::to_string(d) + " out of range 1..2^24");
                ne *= r.dims[d];  // ne < 2^32 before each step and dims <= 2^24: no u64 overflow
                need(ne < (u64{1} << 32), "T5", where, "element count overflows 32 bits");
            } else {
                need(r.dims[d] == 0, "T4", where, "unused dimension is nonzero");
            }
        }
        need(ne == r.num_elements, "T5", where, "num_elements does not equal the product of dims");
        need(r.kind >= 1 && r.kind <= 4, "T6", where, "unknown kind " + std::to_string(r.kind));
        need(r.reserved == 0, "P1", where, "reserved field is nonzero");
        t.dtype = DType::Fp32;
        t.kind = static_cast<TensorKind>(r.kind);
        t.rank = r.rank;
        t.dims = r.dims;
        t.num_elements = r.num_elements;
        if (t.kind == TensorKind::Constant) {
            u64 end = 0, abs_off = 0;
            need(r.data_size == ne * 4, "T7", where, "data_size != num_elements * 4");
            need(r.data_offset % h.weight_alignment == 0, "T7", where, "data_offset is not 64-byte aligned");
            need(add_u64(r.data_offset, r.data_size, end) && end <= st.weights.size, "T7", where,
                 "data range lies outside the WEIGHTS section");
            need(add_u64(st.weights.offset, r.data_offset, abs_off) && abs_off % h.weight_alignment == 0, "T7", where,
                 "absolute file offset is not 64-byte aligned");
            t.data_offset = r.data_offset;
            t.data_size = r.data_size;
        } else {
            need(r.data_offset == kNone64 && r.data_size == 0, "T8", where, "non-constant tensor has storage fields");
        }
        inputs += t.kind == TensorKind::GraphInput;
        outputs += t.kind == TensorKind::GraphOutput;
        pf.tensor_name_refs.emplace_back(r.name_offset, r.name_length);
        pf.tensors.push_back(std::move(t));
    }
    need(inputs == 1 && outputs == 1, "T6", "TENSORS", "exactly one GRAPH_INPUT and one GRAPH_OUTPUT are required");
    std::vector<const TensorInfo*> consts;
    for (const TensorInfo& t : pf.tensors) if (t.kind == TensorKind::Constant) consts.push_back(&t);
    std::sort(consts.begin(), consts.end(), [](const TensorInfo* a, const TensorInfo* b) { return a->data_offset < b->data_offset; });
    for (size_t i = 1; i < consts.size(); ++i) {
        need(consts[i - 1]->data_offset + consts[i - 1]->data_size <= consts[i]->data_offset, "T9",
             tensor_loc(consts[i]->id, consts[i]->name), "weight range overlaps another constant");
    }
    const u32 ii = h.input_tensor_id, oi = h.output_tensor_id;
    need(ii < pf.tensors.size() && oi < pf.tensors.size() && ii != oi, "H9", "header", "input/output tensor id invalid");
    need(pf.tensors[ii].kind == TensorKind::GraphInput && pf.tensors[oi].kind == TensorKind::GraphOutput, "H9", "header",
         "input/output tensor has the wrong kind");
    need(dims_of(pf.tensors[ii]) == std::vector<u32>({1, 3, 224, 224}) && dims_of(pf.tensors[oi]) == std::vector<u32>({1, 1000}),
         "H9", "header", "input must be [1,3,224,224] and output [1,1000]");
}

// ------------------------------------------------------------------------------------ nodes
namespace {

constexpr u32 kArity[8] = {0, 3, 1, 2, 1, 3, 1, 1};

NodeAttrs make_attrs(OpType op, const std::array<i32, 12>& a) {
    switch (op) {
        case OpType::Conv: return ConvAttrs{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10]};
        case OpType::MaxPool: return MaxPoolAttrs{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10]};
        case OpType::Gemm: {
            GemmAttrs g;
            g.trans_a = a[0];
            g.trans_b = a[1];
            const u32 ab = static_cast<u32>(a[2]), bb = static_cast<u32>(a[3]);
            std::memcpy(&g.alpha, &ab, 4);
            std::memcpy(&g.beta, &bb, 4);
            return g;
        }
        case OpType::ReduceMean: {
            ReduceMeanAttrs r;
            r.keepdims = a[0];
            r.num_axes = a[1];
            for (size_t i = 0; i < 4; ++i) r.axes[i] = a[2 + i];
            return r;
        }
        case OpType::Reshape: {
            ReshapeAttrs r;
            r.rank = a[0];
            for (size_t i = 0; i < 4; ++i) r.dims[i] = a[1 + i];
            return r;
        }
        default: return std::monostate{};
    }
}

// N5: attribute restrictions of v1.0 (spec section 9).
void check_attrs(OpType op, const std::array<i32, 12>& a, const std::string& where) {
    auto zero_from = [&](size_t lo) {
        for (size_t i = lo; i < 12; ++i) if (a[i] != 0) return false;
        return true;
    };
    auto window = [&] {
        return a[0] >= 1 && a[1] >= 1 && a[2] >= 1 && a[3] >= 1 && a[8] == 1 && a[9] == 1 && a[4] >= 0 && a[4] < a[0] &&
               a[6] >= 0 && a[6] < a[0] && a[5] >= 0 && a[5] < a[1] && a[7] >= 0 && a[7] < a[1];
    };
    bool ok = false;
    const char* what = "attributes";
    switch (op) {
        case OpType::Conv:
            ok = window() && a[10] == 1 && a[11] == 0;
            what = "Conv attributes (group must be 1, dilation 1, pads in [0,kernel))";
            break;
        case OpType::MaxPool:
            ok = window() && a[10] == 0 && a[11] == 0;
            what = "MaxPool attributes (ceil_mode must be 0, dilation 1, pads in [0,kernel))";
            break;
        case OpType::Gemm:
            ok = a[0] == 0 && a[1] == 1 && static_cast<u32>(a[2]) == 0x3F800000u && static_cast<u32>(a[3]) == 0x3F800000u &&
                 zero_from(4);
            what = "Gemm attributes (transA 0, transB 1, alpha = beta = 1.0)";
            break;
        case OpType::ReduceMean:
            ok = a[0] == 1 && a[1] >= 1 && a[1] <= 4 && zero_from(static_cast<size_t>(2 + a[1]));
            for (i32 i = 0; ok && i < a[1]; ++i) ok = a[2 + i] >= 0 && a[2 + i] < 4 && (i == 0 || a[2 + i] > a[1 + i]);
            what = "ReduceMean attributes (keepdims 1, ascending unique axes in 0..3)";
            break;
        case OpType::Reshape:
            ok = a[0] >= 1 && a[0] <= 4 && zero_from(static_cast<size_t>(1 + a[0]));
            for (i32 i = 0; ok && i < a[0]; ++i) ok = a[1 + i] >= 1;
            what = "Reshape attributes (rank 1..4, dims >= 1)";
            break;
        default:
            ok = zero_from(0);
            what = "attributes (must all be zero)";
            break;
    }
    need(ok, "N5", where, std::string("invalid ") + what);
}

void check_shapes(const ParsedFile& pf) {  // G6
    for (const NodeInfo& nd : pf.nodes) {
        const std::string where = node_loc(nd.index);
        const auto x = dims_of(pf.tensors[nd.inputs[0]]);
        const auto y = dims_of(pf.tensors[nd.output]);
        switch (nd.op) {
            case OpType::Conv:
            case OpType::MaxPool: {
                i32 kh, kw, sh, sw, pt, pl, pb, pr, dh, dw;
                if (nd.op == OpType::Conv) {
                    const auto& c = std::get<ConvAttrs>(nd.attrs);
                    kh = c.kh; kw = c.kw; sh = c.stride_h; sw = c.stride_w;
                    pt = c.pad_top; pl = c.pad_left; pb = c.pad_bottom; pr = c.pad_right; dh = c.dil_h; dw = c.dil_w;
                } else {
                    const auto& c = std::get<MaxPoolAttrs>(nd.attrs);
                    kh = c.kh; kw = c.kw; sh = c.stride_h; sw = c.stride_w;
                    pt = c.pad_top; pl = c.pad_left; pb = c.pad_bottom; pr = c.pad_right; dh = c.dil_h; dw = c.dil_w;
                }
                need(x.size() == 4 && y.size() == 4, "G6", where, "input/output must be rank 4");
                const i64 oh = floor_div(i64{x[2]} + pt + pb - i64{dh} * (kh - 1) - 1, sh) + 1;
                const i64 ow = floor_div(i64{x[3]} + pl + pr - i64{dw} * (kw - 1) - 1, sw) + 1;
                if (nd.op == OpType::Conv) {
                    const auto w = dims_of(pf.tensors[nd.inputs[1]]);
                    const auto b = dims_of(pf.tensors[nd.inputs[2]]);
                    need(w == std::vector<u32>({y[1], x[1], static_cast<u32>(kh), static_cast<u32>(kw)}) &&
                             b == std::vector<u32>({y[1]}) && y[0] == x[0],
                         "G6", where, "Conv weight/bias dims inconsistent with input/output channels");
                } else {
                    need(y[0] == x[0] && y[1] == x[1], "G6", where, "MaxPool must preserve N and C");
                }
                need(i64{y[2]} == oh && i64{y[3]} == ow, "G6", where,
                     "declared spatial output " + std::to_string(y[2]) + "x" + std::to_string(y[3]) + " != computed " +
                         std::to_string(oh) + "x" + std::to_string(ow));
                break;
            }
            case OpType::Relu: need(y == x, "G6", where, "Relu output shape must equal input shape"); break;
            case OpType::Add:
                need(x == y && x == dims_of(pf.tensors[nd.inputs[1]]), "G6", where, "Add requires identical shapes");
                break;
            case OpType::Gemm: {
                const auto bw = dims_of(pf.tensors[nd.inputs[1]]);
                const auto bias = dims_of(pf.tensors[nd.inputs[2]]);
                need(x.size() == 2 && bw.size() == 2 && bw[1] == x[1] && bias == std::vector<u32>({bw[0]}) &&
                         y == std::vector<u32>({x[0], bw[0]}),
                     "G6", where, "Gemm shapes inconsistent ([M,K] x [N,K] + [N] -> [M,N])");
                break;
            }
            case OpType::ReduceMean: {
                const auto& r = std::get<ReduceMeanAttrs>(nd.attrs);
                need(x.size() == 4, "G6", where, "ReduceMean input must be rank 4");
                std::vector<u32> want = x;
                for (i32 i = 0; i < r.num_axes; ++i) want[static_cast<size_t>(r.axes[static_cast<size_t>(i)])] = 1;
                need(y == want, "G6", where, "ReduceMean output shape (keepdims) mismatch");
                break;
            }
            case OpType::Reshape: {
                const auto& r = std::get<ReshapeAttrs>(nd.attrs);
                std::vector<u32> want;
                u64 pa = 1, pb = 1, pw = 1;
                bool overflow = false;
                for (i32 i = 0; i < r.rank; ++i) {
                    const u32 d = static_cast<u32>(r.dims[static_cast<size_t>(i)]);
                    want.push_back(d);
                    overflow = overflow || !mul_u64(pw, d, pw);   // attribute dims are only bounded by >= 1
                }
                for (u32 d : y) overflow = overflow || !mul_u64(pa, d, pa);
                for (u32 d : x) overflow = overflow || !mul_u64(pb, d, pb);
                need(!overflow, "G6", where, "Reshape element count overflows 64 bits");
                need(y == want && pa == pb, "G6", where, "Reshape output shape/element count mismatch");
                break;
            }
        }
    }
}

}  // namespace

void validate_nodes(const ByteView& file, const ByteView& strings, ParsedFile& pf) {
    const SectionTable& st = pf.sections;
    const size_t nt = pf.tensors.size();
    std::vector<bool> produced(nt, false), consumed(nt, false);
    pf.nodes.reserve(st.nodes.count);
    for (u32 k = 0; k < st.nodes.count; ++k) {
        const RawNode r = parse_node(file, st.nodes.offset + u64{k} * st.nodes.record_size);
        const std::string where = node_loc(k);
        need(r.index == k, "N1", where, "index field is " + std::to_string(r.index));
        need(r.op >= 1 && r.op <= 7, ErrorCode::UnsupportedFeature, "N1", where, "unsupported operator id " + std::to_string(r.op));
        const OpType op = static_cast<OpType>(r.op);
        need(r.num_inputs == kArity[r.op] && r.num_outputs == 1, "N2", where, std::string("wrong arity for ") + to_string(op));
        NodeInfo nd;
        nd.index = k;
        nd.op = op;
        nd.name = read_name(strings, r.name_offset, r.name_length, "N6", where, true);
        nd.num_inputs = r.num_inputs;
        for (u32 i = 0; i < 3; ++i) {
            if (i < r.num_inputs) {
                need(r.input_ids[i] < nt, "N3", where, "input tensor id " + std::to_string(r.input_ids[i]) + " out of range");
            } else {
                need(r.input_ids[i] == kNone32, "N3", where, "unused input slot is not 0xFFFFFFFF");
            }
            nd.inputs[i] = r.input_ids[i];
        }
        need(r.output_ids[0] < nt, "N3", where, "output tensor id " + std::to_string(r.output_ids[0]) + " out of range");
        need(r.output_ids[1] == kNone32, "N3", where, "unused output slot is not 0xFFFFFFFF");
        need(r.reserved == 0, "P1", where, "reserved field is nonzero");
        nd.output = r.output_ids[0];
        const TensorInfo& out = pf.tensors[nd.output];
        need(out.kind == TensorKind::GraphOutput || out.kind == TensorKind::Intermediate, "N4", where,
             "output tensor " + std::to_string(nd.output) + " is a constant or the graph input");
        need(!produced[nd.output], "G1", where, "tensor " + std::to_string(nd.output) + " is produced by two nodes");
        if (op == OpType::Conv || op == OpType::Gemm) {
            for (u32 i = 1; i < 3; ++i) {
                need(pf.tensors[nd.inputs[i]].kind == TensorKind::Constant, "N4", where, "weights/bias input must be CONSTANT");
            }
        }
        for (u32 i = 0; i < r.num_inputs; ++i) {  // inputs are checked before this node's output is registered
            const TensorInfo& in = pf.tensors[nd.inputs[i]];
            need(in.kind == TensorKind::GraphInput || in.kind == TensorKind::Constant || produced[nd.inputs[i]], "G2", where,
                 "input tensor " + std::to_string(nd.inputs[i]) + " is not produced by an earlier node");
            consumed[nd.inputs[i]] = true;
        }
        produced[nd.output] = true;
        check_attrs(op, r.attrs, where);
        nd.attrs = make_attrs(op, r.attrs);
        pf.node_name_refs.emplace_back(r.name_offset, r.name_length);
        pf.node_attr_words.push_back(r.attrs);
        pf.nodes.push_back(std::move(nd));
    }
    for (size_t i = 0; i < nt; ++i) {
        const TensorInfo& t = pf.tensors[i];
        const bool must_be_produced = t.kind == TensorKind::GraphOutput || t.kind == TensorKind::Intermediate;
        need(produced[i] == must_be_produced, must_be_produced ? "G1" : "N4", tensor_loc(i, t.name),
             must_be_produced ? "has no producing node" : "is a graph input/constant but a node produces it");
        need(consumed[i] || i == pf.header.output_tensor_id, "G4", tensor_loc(i, t.name), "tensor is never used");
    }
    check_shapes(pf);
}

// ------------------------------------------------------------------------------------ G5
namespace {

struct ExpNode {
    OpType op;
    std::array<u32, 3> in;
    u32 n_in;
    std::array<i32, 12> attrs;
    std::vector<u32> out_dims;
};
struct Expected {
    std::vector<ExpNode> nodes;
    std::vector<std::vector<u32>> consts;  // constant k has tensor id 1 + k
};

// The ResNet-18 architecture of spec section 11.1, generated from the channel/stride tables.
Expected build_expected_resnet18() {
    Expected e;
    auto next_node_out = [&] { return static_cast<u32>(43 + e.nodes.size()); };
    auto conv = [&](u32 x, u32 cin, u32 cout, i32 k, i32 s, i32 p, std::vector<u32> out) {
        const u32 w = static_cast<u32>(1 + e.consts.size());
        e.consts.push_back(std::vector<u32>{cout, cin, static_cast<u32>(k), static_cast<u32>(k)});
        e.consts.push_back(std::vector<u32>{cout});
        const u32 id = next_node_out();
        e.nodes.push_back(ExpNode{OpType::Conv, {x, w, w + 1}, 3, {k, k, s, s, p, p, p, p, 1, 1, 1, 0}, std::move(out)});
        return id;
    };
    auto simple = [&](OpType op, std::array<u32, 3> in, u32 n_in, std::array<i32, 12> attrs, std::vector<u32> out) {
        const u32 id = next_node_out();
        e.nodes.push_back(ExpNode{op, in, n_in, attrs, std::move(out)});
        return id;
    };
    const std::array<i32, 12> none{};
    u32 x = conv(0, 3, 64, 7, 2, 3, {1, 64, 112, 112});
    x = simple(OpType::Relu, {x, kNone32, kNone32}, 1, none, {1, 64, 112, 112});
    x = simple(OpType::MaxPool, {x, kNone32, kNone32}, 1, {3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0}, {1, 64, 56, 56});
    const u32 chan[4] = {64, 128, 256, 512}, size[4] = {56, 28, 14, 7};
    u32 cprev = 64;
    for (int s = 0; s < 4; ++s) {
        const u32 C = chan[s], H = size[s];
        for (int blk = 0; blk < 2; ++blk) {
            const u32 in = x;
            const bool down = s > 0 && blk == 0;
            const std::vector<u32> out = {1, C, H, H};
            u32 a = conv(in, blk == 0 ? cprev : C, C, 3, down ? 2 : 1, 1, out);
            a = simple(OpType::Relu, {a, kNone32, kNone32}, 1, none, out);
            a = conv(a, C, C, 3, 1, 1, out);
            const u32 skip = down ? conv(in, cprev, C, 1, 2, 0, out) : in;
            x = simple(OpType::Add, {a, skip, kNone32}, 2, none, out);
            x = simple(OpType::Relu, {x, kNone32, kNone32}, 1, none, out);
        }
        cprev = C;
    }
    x = simple(OpType::ReduceMean, {x, kNone32, kNone32}, 1, {1, 2, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 512, 1, 1});
    x = simple(OpType::Reshape, {x, kNone32, kNone32}, 1, {2, 1, 512, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 512});
    const u32 w = static_cast<u32>(1 + e.consts.size());
    e.consts.push_back(std::vector<u32>{1000, 512});
    e.consts.push_back(std::vector<u32>{1000});
    simple(OpType::Gemm, {x, w, w + 1}, 3,
           {0, 1, static_cast<i32>(0x3F800000u), static_cast<i32>(0x3F800000u), 0, 0, 0, 0, 0, 0, 0, 0}, {1, 1000});
    return e;
}

}  // namespace

void validate_resnet18(const ParsedFile& pf) {
    const auto un = [](bool c, const std::string& where, const std::string& msg) {
        need(c, ErrorCode::UnsupportedModel, "G5", where, msg);
    };
    const FileHeader& h = pf.header;
    const Expected e = build_expected_resnet18();
    un(e.nodes.size() == 49 && e.consts.size() == 42, "internal", "expected-graph table is broken");
    un(h.tensor_count == 92 && h.node_count == 49, "header", "ResNet-18 has 92 tensors and 49 nodes");
    un(h.input_tensor_id == 0 && h.output_tensor_id == 91, "header", "input id must be 0 and output id 91");
    bool pre = h.preproc_kind == 1 && h.preproc_resize_short == 256 && h.preproc_crop == 224;
    for (size_t i = 0; i < 3; ++i) {
        pre = pre && float_bits(h.preproc_mean[i]) == float_bits(kMean[i]) && float_bits(h.preproc_std[i]) == float_bits(kStd[i]);
    }
    un(pre, "header", "preprocessing metadata is not the ImageNet one (kind 1, 256, 224, mean/std)");
    un(h.weight_alignment == 64, "header", "weight_alignment must be 64");
    for (size_t i = 0; i < pf.tensors.size(); ++i) {
        const TensorKind want = i == 0 ? TensorKind::GraphInput : i <= 42 ? TensorKind::Constant
                                : i == 91 ? TensorKind::GraphOutput : TensorKind::Intermediate;
        un(pf.tensors[i].kind == want, tensor_loc(i, pf.tensors[i].name),
           std::string("kind is ") + to_string(pf.tensors[i].kind) + ", expected " + to_string(want));
    }
    un(dims_of(pf.tensors[0]) == std::vector<u32>({1, 3, 224, 224}), tensor_loc(0), "input shape");
    for (size_t i = 0; i < e.consts.size(); ++i) {
        un(dims_of(pf.tensors[1 + i]) == e.consts[i], tensor_loc(1 + i, pf.tensors[1 + i].name),
           "constant dimensions differ from ResNet-18");
    }
    std::vector<u32> uses(pf.tensors.size(), 0);
    for (size_t k = 0; k < e.nodes.size(); ++k) {
        const ExpNode& x = e.nodes[k];
        const NodeInfo& n = pf.nodes[k];
        const std::string where = node_loc(k);
        un(n.op == x.op, where, std::string("operator is ") + to_string(n.op) + ", expected " + to_string(x.op));
        un(n.output == 43 + k, where, "output tensor id is not " + std::to_string(43 + k));
        un(n.num_inputs == x.n_in && n.inputs == x.in, where, "inputs differ from the ResNet-18 connectivity");
        un(pf.node_attr_words[k] == x.attrs, where, "attributes differ from ResNet-18");
        un(dims_of(pf.tensors[43 + k]) == x.out_dims, tensor_loc(43 + k, pf.tensors[43 + k].name),
           "output dimensions differ from ResNet-18");
        for (u32 i = 0; i < n.num_inputs; ++i) ++uses[n.inputs[i]];
    }
    for (size_t c = 1; c <= 42; ++c) {
        un(uses[c] == 1, tensor_loc(c, pf.tensors[c].name), "constant must be used by exactly one node");
    }
}

// ------------------------------------------------------------------------------------ P1
void validate_padding(const ByteView& file, const ParsedFile& pf) {
    const SectionTable& st = pf.sections;
    const FileHeader& h = pf.header;
    std::vector<std::pair<u64, u64>> zero = {{112, 128}, {h.header_size, h.section_dir_offset}};
    auto content = st.content_ranges;
    std::sort(content.begin(), content.end());
    zero.emplace_back(st.directory_end, content.front().first);
    zero.emplace_back(content.back().second, file.size());
    for (size_t i = 1; i < content.size(); ++i) zero.emplace_back(content[i - 1].second, content[i].first);
    std::vector<const TensorInfo*> consts;
    for (const TensorInfo& t : pf.tensors) if (t.kind == TensorKind::Constant) consts.push_back(&t);
    std::sort(consts.begin(), consts.end(), [](const TensorInfo* a, const TensorInfo* b) { return a->data_offset < b->data_offset; });
    u64 prev_end = 0;
    for (const TensorInfo* t : consts) {
        zero.emplace_back(st.weights.offset + prev_end, st.weights.offset + t->data_offset);
        prev_end = t->data_offset + t->data_size;
    }
    zero.emplace_back(st.weights.offset + prev_end, st.weights.offset + st.weights.size);
    for (const auto& [a, b] : zero) {
        if (a >= b) continue;
        need(all_zero(file.span(a, b - a), b - a), "P1", "padding",
             "nonzero padding/reserved bytes in [" + std::to_string(a) + "," + std::to_string(b) + ")");
    }
}

// ------------------------------------------------------------------------------------ canonical
void validate_canonical(const ByteView& strings, const ParsedFile& pf) {
    const FileHeader& h = pf.header;
    const SectionTable& st = pf.sections;
    need(pf.digest.has_value(), "D6", sec_loc(5), "canonical files must carry a SHA-256 SOURCE_DIGEST (algorithm 1)");
    need(h.flags == kFlagHasFileCrc32 && h.header_size == 128 && h.section_dir_offset == 128 && h.section_count == 5 &&
             h.section_entry_size == 32 && h.version_minor == 0,
         "C1", "header", "non-canonical header/directory geometry");
    const u32 want_order[5] = {1, 2, 3, 5, 4};
    for (size_t i = 0; i < 5; ++i) {
        need(st.entries[i].id == want_order[i], "C1", "section directory", "sections must be listed in file order 1,2,3,5,4");
    }
    u64 pos = align_up_64(st.directory_end);
    for (const SectionEntry& e : st.entries) {
        need(e.offset == pos, "C1", sec_loc(e.id),
             "offset " + std::to_string(e.offset) + ", canonical offset is " + std::to_string(pos));
        pos = align_up_64(pos + e.size);
    }
    need(pos == pf.header.file_size, "C1", "file", "file size is not the canonical packed size");
    u64 off = 0;
    for (const TensorInfo& t : pf.tensors) {
        if (t.kind != TensorKind::Constant) continue;
        need(t.data_offset == off, "P2", tensor_loc(t.id, t.name), "constants must tile WEIGHTS in tensor-id order");
        off += align_up_64(t.data_size);
    }
    need(st.weights.size == off, "P2", sec_loc(4), "WEIGHTS size != sum of 64-padded constants");
    std::string expect = "resnet18";
    need(h.model_name_offset == 0 && h.model_name_length == 8 && pf.model_name == expect, "C2", "header",
         "model name is not canonical");
    bool refs_ok = true;
    auto add = [&](const std::string& name, std::pair<u32, u32> ref) {
        if (name.empty()) {
            refs_ok = refs_ok && ref.first == 0 && ref.second == 0;
        } else {
            refs_ok = refs_ok && ref.first == expect.size() && ref.second == name.size();
            expect += name;
        }
    };
    for (size_t i = 0; i < pf.tensors.size(); ++i) add(pf.tensors[i].name, pf.tensor_name_refs[i]);
    for (size_t i = 0; i < pf.nodes.size(); ++i) add(pf.nodes[i].name, pf.node_name_refs[i]);
    need(refs_ok && strings.size() == expect.size() && std::memcmp(strings.data(), expect.data(), expect.size()) == 0, "C2",
         sec_loc(1), "string table is not in canonical order/layout");
}

// ------------------------------------------------------------------------------------ driver
ParsedFile validate_file(const ByteView& file, const LoadOptions& options) {
    need(file.size() >= kHeaderSize, "H1", "header", "file is shorter than the 128-byte header");
    ParsedFile pf;
    pf.header = parse_header(file);
    validate_header(file, pf.header, options);
    pf.sections = validate_directory(file, pf.header, pf.warnings);
    const SectionEntry& s = pf.sections.strings;
    const ByteView strings(file.span(s.offset, s.size), s.size);
    pf.model_name = validate_model_name(strings, pf.header);
    pf.digest = validate_source_digest(file, pf.sections, pf.warnings);
    validate_tensors(file, strings, pf);
    validate_nodes(file, strings, pf);
    validate_resnet18(pf);
    validate_padding(file, pf);
    if (options.require_canonical) validate_canonical(strings, pf);
    return pf;
}

}  // namespace convrt::model
