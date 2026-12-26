#pragma once
// Glue between the loaded Model (Phase 2.3) and the runtime types: shapes and read-only weight views.
// Nothing here copies data; weight views point into the Model's own 64-byte-aligned weight block and
// are valid only while that Model is alive.
#include "model/model.h"
#include "runtime/tensor.h"

namespace convrt::runtime {

Shape shape_of_tensor(const model::TensorInfo& t) noexcept;
// View of a CONSTANT tensor's FP32 data; error if the id is not a constant.
Status weight_view(const model::Model& m, model::u32 tensor_id, TensorView& out) noexcept;

}  // namespace convrt::runtime
