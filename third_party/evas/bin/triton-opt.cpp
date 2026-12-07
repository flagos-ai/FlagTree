// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#include "evas/Conversion/TritonToEvas/TritonToEvasPipeline.h"
#include "evas/Tools/RegisterEvasDialects.h"
#include "evas/Transform/Linalg/Passes.h"
#include "evas/Transform/Triton/Passes.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "triton-shared/Conversion/ReconcilePtrCasts/Passes.h"
#include "triton-shared/Conversion/StructuredToMemref/Passes.h"
#include "triton-shared/Conversion/TritonArithToLinalg/Passes.h"
#include "triton-shared/Conversion/TritonPtrToMemref/Passes.h"
#include "triton-shared/Conversion/TritonToLinalg/Passes.h"
#include "triton-shared/Conversion/TritonToLinalgExperimental/Passes.h"
#include "triton-shared/Conversion/TritonToStructured/Passes.h"
#include "triton-shared/Conversion/TritonToUnstructured/Passes.h"
#include "triton-shared/Conversion/UnstructuredToMemref/Passes.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  // Global pass/pipeline registration belongs to this CLI, never libtriton.
  mlir::registerAllDialects(registry);
  mlir::registerAllPasses();
  mlir::triton::registerTritonPasses();
  mlir::triton::registerTritonToLinalgPass();
  mlir::triton::registerTritonToLinalgExperimentalPass();
  mlir::triton::registerTritonToStructuredPass();
  mlir::triton::registerTritonPtrToMemref();
  mlir::triton::registerReconcilePtrCasts();
  mlir::triton::registerTritonToPtr();
  mlir::triton::registerUnstructuredToMemref();
  mlir::triton::registerTritonToUnstructuredPasses();
  mlir::triton::registerTritonArithToLinalgPasses();
  mlir::triton::registerStructuredToMemrefPasses();
  mlir::triton::evas::registerEvasDialects(registry);
  mlir::triton::evas::registerTritonToEvasPipeline();
  mlir::triton::evas::registerPrepareSDKInput();
  mlir::triton::evas::registerExportLocalAccessGraphPass();

  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "FlagTree EVAS optimizer driver\n", registry));
}
