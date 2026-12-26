#pragma once
// Loader result/error types. Internally the loader reports failures by throwing LoadError
// (caught at the public entry points); callers only ever see LoadResult.
#include <string>

namespace convrt::model {

// Failure categories (docs/CVRT_FORMAT.md section 15, "Loader error-code enumeration").
enum class ErrorCode {
    None = 0,
    Io,                  // file could not be opened / read
    Corrupt,             // malformed file: a structural check of section 11 failed
    UnsupportedVersion,  // different major version (or non-little-endian host)
    UnsupportedFeature,  // unknown REQUIRED section, unsupported dtype/op, file too large
    UnsupportedModel,    // structurally valid but not the ResNet-18 graph (check G5)
    ChecksumMissing,     // verification requested but HAS_FILE_CRC32 is clear
    ChecksumMismatch,    // stored file_crc32 differs from the computed one
    OutOfMemory,         // buffer allocation failed
};

const char* to_string(ErrorCode code) noexcept;

struct LoadError {
    ErrorCode code = ErrorCode::None;
    std::string check;     // spec check id, e.g. "S3", "T7", "G5"; "IO"/"MEM" for non-format failures
    std::string location;  // e.g. "header", "section TENSORS", "tensor 7 'conv1.weight'", "node 3"
    std::string message;   // what is wrong

    // "[Corrupt/S3] section TENSORS: offset 2312 is not a multiple of 64"
    std::string describe() const;
};

[[noreturn]] void fail(ErrorCode code, std::string check, std::string location, std::string message);

}  // namespace convrt::model
