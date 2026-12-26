#pragma once
// Plain data structures for a decoded .cvrt v1.0 file (docs/CVRT_FORMAT.md).
// These are decoded field by field from the file bytes; they are not memory images of the file.
#include <array>
#include <cstdint>
#include <string>
#include <variant>

#include "model/binary_reader.h"

namespace convrt::model {

// ---- format constants (sizes are the v1.0 minimum record sizes)
inline constexpr std::array<u8, 8> kMagic = {0x89, 0x43, 0x56, 0x52, 0x54, 0x0D, 0x0A, 0x1A};
inline constexpr u32 kEndianMarker = 0x01020304u;
inline constexpr u64 kHeaderSize = 128;
inline constexpr u64 kSectionEntrySize = 32;
inline constexpr u64 kTensorRecordSize = 64;
inline constexpr u64 kNodeRecordSize = 96;
inline constexpr u64 kDigestSize = 48;
inline constexpr u32 kWeightAlignment = 64;
inline constexpr u32 kMaxCount = 65536;       // tensor_count / node_count cap
inline constexpr u32 kMaxSections = 64;
inline constexpr u32 kMaxNameLength = 255;
inline constexpr u32 kMaxDim = 1u << 24;
inline constexpr u32 kFlagHasFileCrc32 = 1u;
inline constexpr u32 kSectionFlagRequired = 1u;
inline constexpr u32 kNone32 = 0xFFFFFFFFu;
inline constexpr u64 kNone64 = 0xFFFFFFFFFFFFFFFFull;
inline constexpr u64 kCrcFieldOffset = 108;

enum class SectionId : u32 { Strings = 1, Tensors = 2, Nodes = 3, Weights = 4, SourceDigest = 5 };

enum class DType : u32 { Fp32 = 1 };  // 2 (INT32) and 3 (INT64) are reserved and rejected in v1.0
enum class TensorKind : u32 { GraphInput = 1, GraphOutput = 2, Constant = 3, Intermediate = 4 };
enum class OpType : u32 { Conv = 1, Relu = 2, Add = 3, MaxPool = 4, Gemm = 5, ReduceMean = 6, Reshape = 7 };

const char* to_string(OpType op) noexcept;
const char* to_string(TensorKind kind) noexcept;
const char* section_name(u32 id) noexcept;  // "STRINGS", ... or "section <id>"

// ---- header (spec section 5)
struct FileHeader {
    std::array<u8, 8> magic{};
    u16 version_major = 0, version_minor = 0;
    u32 header_size = 0;
    u64 file_size = 0;
    u32 endian_marker = 0;
    u32 flags = 0;
    u64 section_dir_offset = 0;
    u32 section_count = 0, section_entry_size = 0;
    u32 tensor_count = 0, node_count = 0;
    u32 input_tensor_id = 0, output_tensor_id = 0;
    u32 model_name_offset = 0, model_name_length = 0;
    u32 preproc_kind = 0;
    u16 preproc_resize_short = 0, preproc_crop = 0;
    std::array<float, 3> preproc_mean{}, preproc_std{};
    u32 weight_alignment = 0;
    u32 file_crc32 = 0;
    bool reserved_zero = true;  // the 16 reserved bytes at offset 112
};

// ---- section directory entry (spec section 6)
struct SectionEntry {
    u32 id = 0, flags = 0;
    u64 offset = 0, size = 0;
    u32 count = 0, record_size = 0;
};

// ---- SOURCE_DIGEST (spec section 7.1); only exposed for algorithm 1 (SHA-256)
struct SourceDigest {
    u32 algorithm = 0, digest_length = 0;
    u64 source_size = 0;
    std::array<u8, 32> sha256{};
};

// ---- raw records, exactly as stored (names still unresolved)
struct RawTensor {
    u32 id = 0, name_offset = 0, name_length = 0, dtype = 0, kind = 0, rank = 0;
    std::array<u32, 4> dims{};
    u64 data_offset = 0, data_size = 0;
    u32 num_elements = 0, reserved = 0;
};

struct RawNode {
    u32 index = 0, op = 0, name_offset = 0, name_length = 0, num_inputs = 0, num_outputs = 0;
    std::array<u32, 3> input_ids{};
    std::array<u32, 2> output_ids{};
    u32 reserved = 0;
    std::array<i32, 12> attrs{};
};

// ---- validated, resolved model metadata
struct TensorInfo {
    u32 id = 0;
    std::string name;
    DType dtype = DType::Fp32;
    TensorKind kind = TensorKind::Intermediate;
    u32 rank = 0;
    std::array<u32, 4> dims{};         // first `rank` entries used, rest 0
    u32 num_elements = 0;
    u64 data_offset = kNone64;         // CONSTANT: byte offset relative to the weight block; else kNone64
    u64 data_size = 0;                 // CONSTANT: num_elements * 4; else 0
};

// Operator attributes (spec section 9), decoded into named fields.
struct ConvAttrs {
    i32 kh = 0, kw = 0, stride_h = 0, stride_w = 0, pad_top = 0, pad_left = 0, pad_bottom = 0, pad_right = 0;
    i32 dil_h = 0, dil_w = 0, group = 0;
};
struct MaxPoolAttrs {
    i32 kh = 0, kw = 0, stride_h = 0, stride_w = 0, pad_top = 0, pad_left = 0, pad_bottom = 0, pad_right = 0;
    i32 dil_h = 0, dil_w = 0, ceil_mode = 0;
};
struct GemmAttrs {
    i32 trans_a = 0, trans_b = 0;
    float alpha = 0.0f, beta = 0.0f;
};
struct ReduceMeanAttrs {
    i32 keepdims = 0, num_axes = 0;
    std::array<i32, 4> axes{};  // first num_axes used
};
struct ReshapeAttrs {
    i32 rank = 0;
    std::array<i32, 4> dims{};  // first rank used
};
using NodeAttrs = std::variant<std::monostate, ConvAttrs, MaxPoolAttrs, GemmAttrs, ReduceMeanAttrs, ReshapeAttrs>;

struct NodeInfo {
    u32 index = 0;
    OpType op = OpType::Relu;
    std::string name;                  // may be empty
    u32 num_inputs = 0;
    std::array<u32, 3> inputs{};       // first num_inputs valid, rest kNone32
    u32 output = 0;                    // single output tensor id
    NodeAttrs attrs;                   // monostate for Relu and Add
};

}  // namespace convrt::model
