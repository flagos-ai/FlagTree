// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_CONVERSION_UNSTRUCTUREDMEMORY_UNSTRUCTUREDMEMORY_H
#define EVAS_CONVERSION_UNSTRUCTUREDMEMORY_UNSTRUCTUREDMEMORY_H

#include "mlir/Pass/Pass.h"

namespace mlir {
class ModuleOp;
template <typename OpT> class OperationPass;
} // namespace mlir

namespace mlir::triton::evas {
/// Lower irregular loads to guarded kernel.take and stores to SDK scatter.
/// Inactive gather indices are made safe before any source access occurs.
std::unique_ptr<OperationPass<ModuleOp>> createLowerUnstructuredMemoryPass();

} // namespace mlir::triton::evas

#endif // EVAS_CONVERSION_UNSTRUCTUREDMEMORY_UNSTRUCTUREDMEMORY_H
