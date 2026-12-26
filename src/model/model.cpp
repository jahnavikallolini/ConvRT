#include "model/model.h"

namespace convrt::model {

const char* to_string(OpType op) noexcept {
    switch (op) {
        case OpType::Conv: return "Conv";
        case OpType::Relu: return "Relu";
        case OpType::Add: return "Add";
        case OpType::MaxPool: return "MaxPool";
        case OpType::Gemm: return "Gemm";
        case OpType::ReduceMean: return "ReduceMean";
        case OpType::Reshape: return "Reshape";
    }
    return "Unknown";
}

const char* to_string(TensorKind kind) noexcept {
    switch (kind) {
        case TensorKind::GraphInput: return "GRAPH_INPUT";
        case TensorKind::GraphOutput: return "GRAPH_OUTPUT";
        case TensorKind::Constant: return "CONSTANT";
        case TensorKind::Intermediate: return "INTERMEDIATE";
    }
    return "Unknown";
}

const char* section_name(u32 id) noexcept {
    switch (id) {
        case 1: return "STRINGS";
        case 2: return "TENSORS";
        case 3: return "NODES";
        case 4: return "WEIGHTS";
        case 5: return "SOURCE_DIGEST";
    }
    return "section";
}

const float* Model::weight_data(u32 tensor_id) const noexcept {
    if (tensor_id >= tensors_.size()) return nullptr;
    const TensorInfo& t = tensors_[tensor_id];
    if (t.kind != TensorKind::Constant) return nullptr;
    return reinterpret_cast<const float*>(weights_.data() + t.data_offset);
}

}  // namespace convrt::model
