# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

add_triton_library(EvasLinalgTransforms
  EliminateInverseTransposes.cpp
  NormalizePointerTypes.cpp
  LowerByteBufferViewsPass.cpp
  PrepareSDKInput.cpp
  DEPENDS
  EvasLinalgTransformsIncGen

  LINK_LIBS PUBLIC
  EvasUnstructuredMemory
  EvasKernelIR
  TritonStructuredIR
  MLIRPass
  MLIRTransformUtils
  MLIRBufferizationTransforms
  MLIRLinalgTransforms
  MLIRSCFTransforms
)

target_compile_options(EvasLinalgTransforms PRIVATE -Wno-deprecated-declarations)
