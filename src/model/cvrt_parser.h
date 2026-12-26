#pragma once
// Binary decoding of the fixed-layout records of a .cvrt file into plain structs.
// Pure field extraction with bounds-checked little-endian reads: no semantic validation here
// (that is cvrt_validate.h). Offsets passed in must already have been range-checked or will fail safely.
#include "model/cvrt_types.h"

namespace convrt::model {

// The caller guarantees view.size() >= kHeaderSize.
FileHeader parse_header(const ByteView& view);
SectionEntry parse_section_entry(const ByteView& view, u64 offset);
RawTensor parse_tensor(const ByteView& view, u64 offset);
RawNode parse_node(const ByteView& view, u64 offset);
// Fixed 48-byte SOURCE_DIGEST layout; only the 8-byte prefix is meaningful for unknown algorithms.
SourceDigest parse_source_digest(const ByteView& view, u64 offset, u64 section_size);

}  // namespace convrt::model
