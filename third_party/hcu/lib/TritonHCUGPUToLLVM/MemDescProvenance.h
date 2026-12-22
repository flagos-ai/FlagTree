#ifndef TRITON_HCU_MEMDESC_PROVENANCE_H
#define TRITON_HCU_MEMDESC_PROVENANCE_H
#include "WarpSpecializeUtils.h"
#include "triton/Analysis/ForwardedValues.h"
#include <optional>

namespace mlir::triton::HCU::shared_view {
inline std::optional<SmallVector<Value>> incoming(Value value) {
  if (Value capture = resolveWarpSpecializeCapture(value); capture != value)
    return SmallVector<Value>{capture};
  if (auto arg = dyn_cast<BlockArgument>(value))
    return getForwardedValues(arg);
  return std::nullopt;
}

inline Value identical(Value value) {
  return resolveIdenticalForwarding(value, 64, incoming);
}

// Bounds for a logical slice are reusable facts, not physical disjointness.
inline bool boundedSlice(ArrayRef<int64_t> source, ArrayRef<int64_t> shape,
                         ArrayRef<int32_t> offsets) {
  if (source.size() != shape.size() || source.size() != offsets.size())
    return false;
  for (auto [extent, size, offset] : llvm::zip(source, shape, offsets))
    if (extent <= 0 || size <= 0 || offset < 0 || size > extent ||
        int64_t(offset) > extent - size)
      return false;
  return true;
}
} // namespace mlir::triton::HCU::shared_view
#endif
