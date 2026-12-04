# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

add_triton_library(EvasFrontend
  TritonComputeToNamedOps.cpp
  TritonToEvasPipeline.cpp
  RegisterEvasDialects.cpp

  LINK_LIBS PUBLIC
  EvasIR
  MLIRBufferizationTransforms
  MLIRControlFlowToSCF
  MLIREmitCDialect
  MLIRPass
  MLIRTransforms
  MLIRRegisterAllExtensions
  MLIRMemRefTransforms
  MLIRSparseTensorTransforms
  MLIRControlFlowTransforms
  MLIRTensorInferTypeOpInterfaceImpl
  TritonArithToLinalg
  TritonPtrToMemref
  TritonToStructured
  TritonToUnstructured
  EvasUnstructuredMemory
  EvasStructuredToMemref
  EvasKernelIR
  EvasLinalgTransforms
  EvasTritonTransforms
)

target_compile_options(EvasFrontend PRIVATE -Wno-deprecated-declarations)
