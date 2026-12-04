# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

add_triton_library(EvasStructuredToMemref
  StructuredToMemref.cpp

  LINK_LIBS PUBLIC
  MLIRSCFTransforms
  MLIRArithDialect
  MLIRDialectUtils
  MLIRIR
  MLIRMathDialect
  MLIRPass
  MLIRTensorDialect
  MLIRTransforms
  MLIRSupport
  StructuredToMemref
  TritonIR
  TritonTransforms
  TritonTilingExtIR
  TritonStructuredIR
)
