// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EV_LINALG_PASSES
#define EV_LINALG_PASSES

include "mlir/Pass/PassBase.td"

def NormalizePointerTypes : Pass<"ev-fix-bitcast-ptr-analysis", "mlir::ModuleOp"> {
  let summary = "Normalize boolean storage, byte-buffer bitcasts, and broadcast pointer chains";
  let description = [{
    Rewrite kernel !tt.ptr<i1> args to !tt.ptr<i8> and fold redundant bitcasts
    so PtrAnalysis / TritonToUnstructured see a consistent pointer type.
    Normalize supported i8 byte-buffer views to f16/bf16/f32/i32 base pointers
    with provably divisible offsets, and swap tt.broadcast(tt.addptr(...)) on
    loads before structured and unstructured pointer analysis.
  }];
  let constructor = "mlir::triton::evas::createNormalizePointerTypesPass()";
  let dependentDialects = ["mlir::triton::TritonDialect", "mlir::arith::ArithDialect"];
}

def LowerByteBufferViews : Pass<"ev-lower-byte-buffer-views", "mlir::ModuleOp"> {
  let summary = "Lower read-only byte-buffer gathers through memref views";
  let constructor = "mlir::triton::evas::createLowerByteBufferViewsPass()";
  let dependentDialects = ["mlir::memref::MemRefDialect",
      "mlir::bufferization::BufferizationDialect", "mlir::arith::ArithDialect",
      "mlir::tensor::TensorDialect", "mlir::linalg::LinalgDialect",
      "mlir::scf::SCFDialect", "mlir::emitc::EmitCDialect",
      "mlir::kernel::KernelDialect", "mlir::triton::TritonDialect"];
}

def PrepareSDKInput : Pass<"ev-prepare-sdk-input", "mlir::ModuleOp"> {
  let summary = "Preserve transfer strides, select bits, tensor branch results and half matmul K padding for EvoFC";
  let constructor = "mlir::triton::evas::createPrepareSDKInputPass()";
  let dependentDialects = ["mlir::memref::MemRefDialect",
      "mlir::bufferization::BufferizationDialect", "mlir::arith::ArithDialect",
      "mlir::linalg::LinalgDialect", "mlir::tensor::TensorDialect",
      "mlir::scf::SCFDialect", "mlir::kernel::KernelDialect"];
}

def VerifyEvasPointerBoundary : Pass<"ev-verify-pointer-boundary", "mlir::ModuleOp"> {
  let summary = "Reject residual Triton/FLIR operations and pointers before EvoFC";
  let constructor = "mlir::triton::evas::createVerifyEvasPointerBoundaryPass()";
}

def EliminateInverseTransposes : Pass<"ev-eliminate-transpose", "mlir::ModuleOp"> {
  let summary = "Eliminate inverse transposes around a closed supported subgraph";
  let description = [{
    Detects inverse linalg.transpose pairs around a closed static subgraph
    and eliminates them by rewriting supported intermediate operations to use the
    original layout. This avoids unnecessary data movement between transpose
    pairs, particularly in butterfly-style patterns where transpose is used
    solely to enable tt.split along the last dimension.
  }];
  let constructor = "mlir::triton::evas::createEliminateInverseTransposesPass()";
  let dependentDialects = ["mlir::linalg::LinalgDialect", "mlir::tensor::TensorDialect", "mlir::func::FuncDialect"];
}

#endif
