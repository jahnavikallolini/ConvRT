#pragma once
// Public loader API: read a .cvrt file (or an in-memory image), validate it completely
// (docs/CVRT_FORMAT.md section 11, including the mandatory ResNet-18 check G5) and return a Model.
#include <cstddef>
#include <filesystem>
#include <optional>

#include "model/load_error.h"
#include "model/model.h"

namespace convrt::model {

struct LoadOptions {
    // H11: verify the whole-file CRC-32 (default on). Disabling skips one pass over the file; a file
    // without HAS_FILE_CRC32 is then also accepted.
    bool verify_checksum = true;
    // Additionally require the exact layout produced by the official converter (checks C1, C2, P2,
    // D6: directory/section order and packing, weight tiling, canonical string table, SHA-256
    // SOURCE_DIGEST present, minor version 0). Not required of a generic v1.0 file.
    bool require_canonical = false;
    // Upper bound for the file image, so a hostile file cannot force a huge allocation.
    // (The official model is ~47 MB.)
    std::uint64_t max_file_size = std::uint64_t{1} << 30;
};

// Success: `model` holds the loaded model and `error.code == ErrorCode::None`.
// Failure: `model` is empty and `error` says what failed. No partially loaded model is ever exposed.
struct LoadResult {
    std::optional<Model> model;
    LoadError error;
    bool ok() const noexcept { return model.has_value(); }
    explicit operator bool() const noexcept { return ok(); }
};

// Never throws and never crashes on malformed input; every failure is reported in LoadResult.
LoadResult load_model(const std::filesystem::path& path, const LoadOptions& options = {}) noexcept;
// Same checks on a caller-owned byte image. The bytes need no particular alignment and are only read
// during the call; the Model copies out what it keeps.
LoadResult load_model_from_memory(const void* data, std::size_t size, const LoadOptions& options = {}) noexcept;

}  // namespace convrt::model
