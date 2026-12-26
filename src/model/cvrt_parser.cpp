#include "model/cvrt_parser.h"

#include <algorithm>

namespace convrt::model {

FileHeader parse_header(const ByteView& v) {
    FileHeader h;
    std::copy_n(v.span(0, 8), 8, h.magic.begin());
    h.version_major = v.u16_at(8);
    h.version_minor = v.u16_at(10);
    h.header_size = v.u32_at(12);
    h.file_size = v.u64_at(16);
    h.endian_marker = v.u32_at(24);
    h.flags = v.u32_at(28);
    h.section_dir_offset = v.u64_at(32);
    h.section_count = v.u32_at(40);
    h.section_entry_size = v.u32_at(44);
    h.tensor_count = v.u32_at(48);
    h.node_count = v.u32_at(52);
    h.input_tensor_id = v.u32_at(56);
    h.output_tensor_id = v.u32_at(60);
    h.model_name_offset = v.u32_at(64);
    h.model_name_length = v.u32_at(68);
    h.preproc_kind = v.u32_at(72);
    h.preproc_resize_short = v.u16_at(76);
    h.preproc_crop = v.u16_at(78);
    for (u64 i = 0; i < 3; ++i) {
        h.preproc_mean[i] = v.f32_at(80 + 4 * i);
        h.preproc_std[i] = v.f32_at(92 + 4 * i);
    }
    h.weight_alignment = v.u32_at(104);
    h.file_crc32 = v.u32_at(108);
    const u8* reserved = v.span(112, 16);
    h.reserved_zero = std::all_of(reserved, reserved + 16, [](u8 b) { return b == 0; });
    return h;
}

SectionEntry parse_section_entry(const ByteView& v, u64 o) {
    SectionEntry e;
    e.id = v.u32_at(o);
    e.flags = v.u32_at(o + 4);
    e.offset = v.u64_at(o + 8);
    e.size = v.u64_at(o + 16);
    e.count = v.u32_at(o + 24);
    e.record_size = v.u32_at(o + 28);
    return e;
}

RawTensor parse_tensor(const ByteView& v, u64 o) {
    RawTensor t;
    t.id = v.u32_at(o);
    t.name_offset = v.u32_at(o + 4);
    t.name_length = v.u32_at(o + 8);
    t.dtype = v.u32_at(o + 12);
    t.kind = v.u32_at(o + 16);
    t.rank = v.u32_at(o + 20);
    for (u64 i = 0; i < 4; ++i) t.dims[i] = v.u32_at(o + 24 + 4 * i);
    t.data_offset = v.u64_at(o + 40);
    t.data_size = v.u64_at(o + 48);
    t.num_elements = v.u32_at(o + 56);
    t.reserved = v.u32_at(o + 60);
    return t;
}

RawNode parse_node(const ByteView& v, u64 o) {
    RawNode n;
    n.index = v.u32_at(o);
    n.op = v.u32_at(o + 4);
    n.name_offset = v.u32_at(o + 8);
    n.name_length = v.u32_at(o + 12);
    n.num_inputs = v.u32_at(o + 16);
    n.num_outputs = v.u32_at(o + 20);
    for (u64 i = 0; i < 3; ++i) n.input_ids[i] = v.u32_at(o + 24 + 4 * i);
    for (u64 i = 0; i < 2; ++i) n.output_ids[i] = v.u32_at(o + 36 + 4 * i);
    n.reserved = v.u32_at(o + 44);
    for (u64 i = 0; i < 12; ++i) n.attrs[i] = v.i32_at(o + 48 + 4 * i);
    return n;
}

SourceDigest parse_source_digest(const ByteView& v, u64 o, u64 section_size) {
    SourceDigest d;
    d.algorithm = v.u32_at(o);
    d.digest_length = v.u32_at(o + 4);
    if (section_size >= kDigestSize) {
        d.source_size = v.u64_at(o + 8);
        std::copy_n(v.span(o + 16, 32), 32, d.sha256.begin());
    }
    return d;
}

}  // namespace convrt::model
