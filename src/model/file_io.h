#pragma once
// Internal helper (not part of the public loader API): whole-file read into a 64-byte-aligned buffer,
// as docs/CVRT_FORMAT.md section 3 requires for the file-based loader.
#include <cstdint>
#include <filesystem>

#include "model/aligned_buffer.h"

namespace convrt::model::detail {

// Returns a buffer whose size() is the file size and whose data() is 64-byte aligned.
// Throws LoadError: Io (cannot stat/open, short read), UnsupportedFeature/F1 (size > max_size), OutOfMemory.
AlignedBuffer read_file_aligned(const std::filesystem::path& path, std::uint64_t max_size);

}  // namespace convrt::model::detail
