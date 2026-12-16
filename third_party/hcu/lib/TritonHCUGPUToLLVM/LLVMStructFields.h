#ifndef TRITON_HCU_LLVM_STRUCT_FIELDS_H
#define TRITON_HCU_LLVM_STRUCT_FIELDS_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

namespace mlir::triton::HCU {

// Follow a flat struct field only through explicit, type-correct insertions.
// Callers own the analysis budget and decide how to handle opaque fields.
inline Value getInsertedStructField(LLVM::ExtractValueOp extract,
                                    unsigned &remaining) {
  auto position = extract.getPosition();
  auto type = dyn_cast<LLVM::LLVMStructType>(extract.getContainer().getType());
  if (position.size() != 1 || !type || type.isOpaque() || position[0] < 0 ||
      uint64_t(position[0]) >= type.getBody().size() ||
      type.getBody()[position[0]] != extract.getType())
    return {};
  Value container = extract.getContainer();
  while (remaining) {
    --remaining;
    auto insert = container.getDefiningOp<LLVM::InsertValueOp>();
    if (!insert || insert.getPosition().size() != 1 ||
        insert.getContainer().getType() != type || insert.getType() != type)
      return {};
    int64_t index = insert.getPosition()[0];
    if (index < 0 || uint64_t(index) >= type.getBody().size() ||
        insert.getValue().getType() != type.getBody()[index])
      return {};
    if (index == position[0])
      return insert.getValue();
    container = insert.getContainer();
  }
  return {};
}

} // namespace mlir::triton::HCU
#endif
