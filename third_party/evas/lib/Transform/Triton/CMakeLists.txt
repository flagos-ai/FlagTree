# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

add_triton_library(EvasTritonTransforms
  LegalizeTritonOps.cpp
  NormalizeTritonPatterns.cpp
  ExportLocalAccessGraph.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRPass
  MLIRTensorDialect
  MLIRTransformUtils
  MLIRTransforms
)
