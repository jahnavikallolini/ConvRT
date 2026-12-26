#include "model/file_io.h"

#include <fstream>
#include <string>

#include "model/load_error.h"

namespace convrt::model::detail {

AlignedBuffer read_file_aligned(const std::filesystem::path& path, std::uint64_t max_size) {
    std::error_code ec;
    const std::uintmax_t file_size = std::filesystem::file_size(path, ec);
    if (ec) fail(ErrorCode::Io, "IO", "file", "cannot determine size of '" + path.string() + "': " + ec.message());
    if (file_size > max_size) {
        fail(ErrorCode::UnsupportedFeature, "F1", "file",
             "file size " + std::to_string(file_size) + " exceeds the loader limit " + std::to_string(max_size));
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) fail(ErrorCode::Io, "IO", "file", "cannot open '" + path.string() + "'");
    const std::size_t n = static_cast<std::size_t>(file_size);
    AlignedBuffer image = AlignedBuffer::allocate(n);
    if (image.empty()) fail(ErrorCode::OutOfMemory, "MEM", "file", "cannot allocate " + std::to_string(n) + " bytes for the file image");
    in.read(reinterpret_cast<char*>(image.data()), static_cast<std::streamsize>(n));
    if (static_cast<std::size_t>(in.gcount()) != n) fail(ErrorCode::Io, "IO", "file", "short read on '" + path.string() + "'");
    return image;
}

}  // namespace convrt::model::detail
