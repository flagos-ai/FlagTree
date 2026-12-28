// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_CONVERSION_TRITONTOEVAS_TRITONTOEVASPIPELINE_H
#define EVAS_CONVERSION_TRITONTOEVAS_TRITONTOEVASPIPELINE_H

#include "mlir/Pass/PassManager.h"

namespace mlir {
class ModuleOp;
template <typename OpT> class OperationPass;
} // namespace mlir

namespace mlir::triton::evas {

/// Append the shared TTIR -> FLIR -> Linalg/kernel/memref pipeline. It rejects
/// unsupported memory semantics and residual pointers before the EvoFC
/// boundary; SDK code generation and hardware scheduling are separate stages.
void buildTritonToEvasPipeline(OpPassManager &pm);
/// Expose that pipeline to the developer CLI as --triton-to-evas.
void registerTritonToEvasPipeline();
/// Lower tensor computation (including EVAS TopK) to named Linalg/Kernel ops
/// and adapt the launch ABI.
std::unique_ptr<OperationPass<ModuleOp>> createTritonComputeToNamedOpsPass();

} // namespace mlir::triton::evas

#endif // EVAS_CONVERSION_TRITONTOEVAS_TRITONTOEVASPIPELINE_H
