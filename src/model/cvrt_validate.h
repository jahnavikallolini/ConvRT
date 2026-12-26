#pragma once
// Validation of a .cvrt image (docs/CVRT_FORMAT.md section 11). Every function throws LoadError on
// the first failing check; none of them allocates memory based on an unchecked file value.
#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "model/cvrt_types.h"
#include "model/loader.h"

namespace convrt::model {

struct SectionTable {
    SectionEntry strings, tensors, nodes, weights;
    std::optional<SectionEntry> digest;
    std::vector<SectionEntry> entries;                  // directory order
    u64 directory_end = 0;
    std::vector<std::pair<u64, u64>> content_ranges;    // [start,end) of every directory entry
};

// Everything the checks learn about a valid file; the loader turns it into a Model.
struct ParsedFile {
    FileHeader header;
    SectionTable sections;
    std::string model_name;
    std::optional<SourceDigest> digest;                 // present only for a known algorithm
    std::vector<TensorInfo> tensors;
    std::vector<NodeInfo> nodes;
    std::vector<std::array<i32, 12>> node_attr_words;   // raw attribute words, for G5
    std::vector<std::pair<u32, u32>> tensor_name_refs;  // (offset, length) into STRINGS
    std::vector<std::pair<u32, u32>> node_name_refs;
    std::vector<std::string> warnings;
};

// Stage checks, in the order the loader runs them.
void validate_header(const ByteView& file, const FileHeader& h, const LoadOptions& options);  // H2-H8,H10,H11,H13
SectionTable validate_directory(const ByteView& file, const FileHeader& h,
                                std::vector<std::string>& warnings);                           // S1-S6
std::string validate_model_name(const ByteView& strings, const FileHeader& h);                // H12
std::optional<SourceDigest> validate_source_digest(const ByteView& file, const SectionTable& s,
                                                   std::vector<std::string>& warnings);        // S7, D1-D3
void validate_tensors(const ByteView& file, const ByteView& strings, ParsedFile& pf);          // T1-T9, H9
void validate_nodes(const ByteView& file, const ByteView& strings, ParsedFile& pf);            // N1-N6, G1, G2, G4, G6
void validate_resnet18(const ParsedFile& pf);                                                  // G5
void validate_padding(const ByteView& file, const ParsedFile& pf);                             // P1
void validate_canonical(const ByteView& strings, const ParsedFile& pf);                        // C1, C2, P2, D6

// Runs every stage above on a whole file image (header bytes -> validated ParsedFile).
ParsedFile validate_file(const ByteView& file, const LoadOptions& options);

}  // namespace convrt::model
