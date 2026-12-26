#include "model/loader.h"

#include <cstring>
#include <exception>
#include <new>

#include "model/cvrt_validate.h"
#include "model/file_io.h"

namespace convrt::model {

// Friend of Model: the only code that can construct one.
struct ModelAssembler {
    static Model build(ParsedFile&& pf, AlignedBuffer&& weights) {
        Model m;
        m.header_ = pf.header;
        m.name_ = std::move(pf.model_name);
        m.sections_ = std::move(pf.sections.entries);
        m.digest_ = pf.digest;
        m.warnings_ = std::move(pf.warnings);
        m.tensors_ = std::move(pf.tensors);
        m.nodes_ = std::move(pf.nodes);
        m.weights_ = std::move(weights);
        return m;
    }
};

namespace {

bool host_is_little_endian() noexcept {
    const std::uint32_t probe = 1;
    unsigned char first;
    std::memcpy(&first, &probe, 1);
    return first == 1;
}

// Validates, then copies the WEIGHTS section into a 64-byte-aligned block owned by the Model.
Model load_checked(const void* data, std::size_t size, const LoadOptions& options) {
    if (!host_is_little_endian()) {
        fail(ErrorCode::UnsupportedVersion, "H3", "host", "big-endian hosts are not supported (.cvrt is little-endian)");
    }
    if (data == nullptr && size != 0) fail(ErrorCode::Io, "IO", "input", "null data pointer with nonzero size");
    if (size > options.max_file_size) {
        fail(ErrorCode::UnsupportedFeature, "F1", "file",
             "file size " + std::to_string(size) + " exceeds the loader limit " + std::to_string(options.max_file_size));
    }
    static const u8 empty = 0;
    const ByteView file(data != nullptr ? static_cast<const u8*>(data) : &empty, size);

    ParsedFile pf = validate_file(file, options);  // everything is checked before anything is allocated

    const SectionEntry& w = pf.sections.weights;
    AlignedBuffer weights = AlignedBuffer::allocate(static_cast<std::size_t>(w.size));
    if (weights.empty()) {
        fail(ErrorCode::OutOfMemory, "MEM", "section WEIGHTS", "cannot allocate " + std::to_string(w.size) + " bytes of aligned memory");
    }
    if (w.size != 0) std::memcpy(weights.data(), file.span(w.offset, w.size), static_cast<std::size_t>(w.size));  // bit-exact

    // T7b: the runtime address of every constant is 64-byte aligned.
    for (const TensorInfo& t : pf.tensors) {
        if (t.kind != TensorKind::Constant) continue;
        const auto addr = reinterpret_cast<std::uintptr_t>(weights.data()) + t.data_offset;
        if (addr % kWeightAlignment != 0) {
            fail(ErrorCode::Corrupt, "T7b", "tensor " + std::to_string(t.id) + " '" + t.name + "'",
                 "runtime address is not 64-byte aligned");
        }
    }
    return ModelAssembler::build(std::move(pf), std::move(weights));
}

LoadResult guarded_load(const void* data, std::size_t size, const LoadOptions& options) noexcept {
    LoadResult r;
    try {
        r.model.emplace(load_checked(data, size, options));
    } catch (const LoadError& e) {
        r.error = e;
    } catch (const std::bad_alloc&) {
        r.error = {ErrorCode::OutOfMemory, "MEM", "loader", "out of memory"};
    } catch (const std::exception& e) {
        r.error = {ErrorCode::Corrupt, "INTERNAL", "loader", e.what()};
    } catch (...) {
        r.error = {ErrorCode::Corrupt, "INTERNAL", "loader", "unexpected failure"};
    }
    if (!r.model && r.error.code == ErrorCode::None) r.error = {ErrorCode::Corrupt, "INTERNAL", "loader", "no model and no error"};
    return r;
}

LoadResult io_error(std::string message) {
    LoadResult r;
    r.error = {ErrorCode::Io, "IO", "file", std::move(message)};
    return r;
}

}  // namespace

LoadResult load_model_from_memory(const void* data, std::size_t size, const LoadOptions& options) noexcept {
    return guarded_load(data, size, options);
}

LoadResult load_model(const std::filesystem::path& path, const LoadOptions& options) noexcept {
    try {
        const AlignedBuffer image = detail::read_file_aligned(path, options.max_file_size);
        return guarded_load(image.data(), image.size(), options);
    } catch (const LoadError& e) {
        LoadResult r;
        r.error = e;
        return r;
    } catch (const std::bad_alloc&) {
        LoadResult r;
        r.error = {ErrorCode::OutOfMemory, "MEM", "file", "cannot allocate the file buffer"};
        return r;
    } catch (const std::exception& e) {
        return io_error(e.what());
    } catch (...) {
        return io_error("unexpected failure while reading the file");
    }
}

}  // namespace convrt::model
