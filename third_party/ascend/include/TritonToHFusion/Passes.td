/*
 * Copyright (c) Huawei Technologies Co.
 * Licensed under the MIT license.
 */

#ifndef TRITON_TO_HFUSION_CONVERSION_PASSES
#define TRITON_TO_HFUSION_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def TritonToHFusion : Pass<"triton-to-hfusion", "mlir::ModuleOp"> {
  let summary = "Convert Triton to HFusion dialect";
  let constructor = "triton::createTritonToHFusionPass()";
  let dependentDialects = ["hfusion::HFusionDialect", "mlir::arith::ArithDialect",
                           "mlir::tensor::TensorDialect", "mlir::triton::TritonDialect"];
}

def LegalizeCastStorage : Pass<"ascend-legalize-cast-storage", "mlir::ModuleOp"> {
  let summary = "Use integer memory operations for 910B software floating-point formats";
  let constructor = "triton::createLegalizeCastStoragePass()";
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::scf::SCFDialect",
                           "mlir::tensor::TensorDialect", "mlir::triton::TritonDialect"];
}

#endif // TRITON_TO_HFUSION_CONVERSION_PASSES
