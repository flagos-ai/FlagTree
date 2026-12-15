// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_CONVERSION_STRUCTUREDTOMEMREF_STRUCTUREDTOMEMREF_H
#define EVAS_CONVERSION_STRUCTUREDTOMEMREF_STRUCTUREDTOMEMREF_H

#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir {
class ModuleOp;
template <typename OpT> class OperationPass;
} // namespace mlir

namespace mlir::triton::evas {
/// Convert supported structured loads/stores and tensor pointers to memref
/// views/copies, retaining the original access shape, strides and masks.
std::unique_ptr<OperationPass<ModuleOp>> createEvasStructuredToMemrefPass();

} // namespace mlir::triton::evas

#endif // EVAS_CONVERSION_STRUCTUREDTOMEMREF_STRUCTUREDTOMEMREF_H
