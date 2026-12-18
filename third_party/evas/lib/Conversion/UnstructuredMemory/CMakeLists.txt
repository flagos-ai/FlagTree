# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

add_triton_library(EvasUnstructuredMemory
  UnstructuredMemory.cpp
  MaskedGather.cpp

  LINK_LIBS PUBLIC
  EvasKernelIR
  MLIRArithDialect
  MLIRBufferizationDialect
  MLIREmitCDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRPass
  MLIRTransforms
  TritonStructuredIR
)
