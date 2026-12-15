// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_TRANSFORM_TRITON_PASSES_H
#define EVAS_TRANSFORM_TRITON_PASSES_H

#include "mlir/Pass/Pass.h"
#include <string>

namespace mlir {
class ModuleOp;
} // namespace mlir

namespace mlir::triton::evas {

/// Expand Triton operations into the tensor/scalar forms accepted by EVAS.
/// Control-flow conditions and loop bounds retain their scalar semantics.
std::unique_ptr<Pass> createLegalizeTritonOpsPass();
/// Normalize structured pointer patterns before unstructured FLIR lowering.
std::unique_ptr<Pass> createNormalizeTritonPatternsPass();
/// Register the JSON-export CLI pass; native callers use
/// exportLocalAccessGraph.
void registerExportLocalAccessGraphPass();
/// Export a read-only, data-independent integer address/mask graph for one
/// public TTIR entry. Unsupported dependencies produce a fallback reason;
/// they neither mutate IR nor prevent ordinary kernel compilation.
std::string exportLocalAccessGraph(ModuleOp module);

} // namespace mlir::triton::evas

#endif // EVAS_TRANSFORM_TRITON_PASSES_H
