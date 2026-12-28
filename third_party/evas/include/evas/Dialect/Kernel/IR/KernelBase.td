// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
//===- KernelBase.td - EVAS Kernel dialect base -----------*- tablegen -*-===//

#ifndef EVAS_DIALECT_KERNEL_IR_KERNELBASE
#define EVAS_DIALECT_KERNEL_IR_KERNELBASE

include "mlir/IR/OpBase.td"

def Kernel_Dialect : Dialect {
  let name = "kernel";
  let cppNamespace = "::mlir::kernel";

  // Structured Kernel operations retain the dialect-agnostic Linalg
  // interface and use linalg.yield as their region terminator.
  let dependentDialects = ["::mlir::linalg::LinalgDialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::math::MathDialect"];
}

class Kernel_Op<string mnemonic, list<Trait> traits = []> :
    Op<Kernel_Dialect, mnemonic, traits>;

def KernelTensorOrMemref :
    AnyTypeOf<[AnyMemRef, AnyRankedTensor], "", "::mlir::ShapedType">;

#endif // EVAS_DIALECT_KERNEL_IR_KERNELBASE
