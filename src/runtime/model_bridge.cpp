#include "runtime/model_bridge.h"

namespace convrt::runtime {

Shape shape_of_tensor(const model::TensorInfo& t) noexcept {
    Shape s;
    s.rank = t.rank;
    for (u32 i = 0; i < kMaxRank; ++i) s.dims[i] = t.dims[i];
    return s;
}

Status weight_view(const model::Model& m, model::u32 id, TensorView& out) noexcept {
    const float* p = m.weight_data(id);
    if (p == nullptr) return make_error(StatusCode::InvalidParameter, "Model", "tensor %u is not a constant", id);
    return make_view(p, shape_of_tensor(m.tensors()[id]), out);
}

}  // namespace convrt::runtime
