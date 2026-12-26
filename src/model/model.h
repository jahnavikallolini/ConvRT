#pragma once
// A loaded, fully validated ConvRT model: immutable metadata plus owned, 64-byte-aligned weights.
//
// Ownership: Model owns its weight block (AlignedBuffer). It is move-only; a moved-from Model is
// empty (valid but unusable). Pointers returned by weight_data()/weights_base() stay valid exactly
// as long as the Model that returned them is alive; moving the Model keeps the same heap block, so
// pointers obtained before a move remain valid for the destination object.
#include <optional>
#include <string>
#include <vector>

#include "model/aligned_buffer.h"
#include "model/cvrt_types.h"

namespace convrt::model {

class Model {
public:
    Model(Model&&) noexcept = default;
    Model& operator=(Model&&) noexcept = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model() = default;

    bool empty() const noexcept { return tensors_.empty(); }

    const FileHeader& header() const noexcept { return header_; }
    const std::string& name() const noexcept { return name_; }
    // Directory entries in directory order (file order for the official converter: ids 1,2,3,5,4).
    const std::vector<SectionEntry>& sections() const noexcept { return sections_; }
    const std::optional<SourceDigest>& source_digest() const noexcept { return digest_; }
    const std::vector<std::string>& warnings() const noexcept { return warnings_; }

    const std::vector<TensorInfo>& tensors() const noexcept { return tensors_; }
    const std::vector<NodeInfo>& nodes() const noexcept { return nodes_; }
    u32 input_tensor_id() const noexcept { return header_.input_tensor_id; }
    u32 output_tensor_id() const noexcept { return header_.output_tensor_id; }

    // Pointer to a CONSTANT tensor's FP32 data (64-byte aligned, tensor.num_elements floats),
    // or nullptr if the id is out of range or the tensor is not a constant.
    const float* weight_data(u32 tensor_id) const noexcept;
    // Start of the owned weight block and its size in bytes (the WEIGHTS section, copied verbatim).
    const u8* weights_base() const noexcept { return weights_.data(); }
    u64 weights_size() const noexcept { return weights_.size(); }

private:
    friend struct ModelAssembler;  // the loader builds Models; nothing else can
    Model() = default;

    FileHeader header_;
    std::string name_;
    std::vector<SectionEntry> sections_;
    std::optional<SourceDigest> digest_;
    std::vector<std::string> warnings_;
    std::vector<TensorInfo> tensors_;
    std::vector<NodeInfo> nodes_;
    AlignedBuffer weights_;
};

}  // namespace convrt::model
