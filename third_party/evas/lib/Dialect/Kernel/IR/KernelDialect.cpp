// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
//===- KernelDialect.cpp - Kernel dialect registration --------------------===//

#include "evas/Dialect/Kernel/IR/Kernel.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"

#include "evas/Dialect/Kernel/IR/KernelDialect.cpp.inc"
#include "evas/Dialect/Kernel/IR/KernelEnums.cpp.inc"

namespace mlir::kernel {

void KernelDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "evas/Dialect/Kernel/IR/KernelOps.cpp.inc"
      >();

  addOperations<
#define GET_OP_LIST
#include "evas/Dialect/Kernel/IR/KernelElementwiseOps.cpp.inc"
      >();
}

} // namespace mlir::kernel
