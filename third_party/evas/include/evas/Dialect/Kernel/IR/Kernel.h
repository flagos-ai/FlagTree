// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_DIALECT_KERNEL_IR_KERNEL_H
#define EVAS_DIALECT_KERNEL_IR_KERNEL_H

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

// Dialect declaration.
#include "evas/Dialect/Kernel/IR/KernelDialect.h.inc"

// Kernel-owned enum declarations.
#include "evas/Dialect/Kernel/IR/KernelEnums.h.inc"

namespace mlir::kernel {
LogicalResult verifyElementwiseStructure(Operation *op, unsigned inputs);
} // namespace mlir::kernel

namespace mlir::OpTrait {
// Linalg's interface verifier assumes a ranked DPS output exists. Check the
// schema first, including malformed textual IR, before invoking that interface.
template <typename ConcreteType>
class KernelElementwise : public TraitBase<ConcreteType, KernelElementwise> {
public:
  static LogicalResult verifyTrait(Operation *op) {
    return kernel::verifyElementwiseStructure(
        op, ConcreteType::getNumRegionArgs() - 1);
  }
};
} // namespace mlir::OpTrait

// The seven SDK destination-style primitives.
#define GET_OP_CLASSES
#include "evas/Dialect/Kernel/IR/KernelOps.h.inc"

// The 24 elementwise schemas with executable scalar regions.
#define GET_OP_CLASSES
#include "evas/Dialect/Kernel/IR/KernelElementwiseOps.h.inc"

#endif // EVAS_DIALECT_KERNEL_IR_KERNEL_H
