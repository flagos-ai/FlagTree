# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

add_triton_library(EvasKernelIR
  KernelDialect.cpp
  KernelOps.cpp
  KernelElementwiseBuilders.cpp
  KernelElementwiseOps.cpp

  DEPENDS
  EvasKernelOpsIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRMathDialect
  MLIRSideEffectInterfaces
  MLIRDialectUtils
  MLIRIR
  MLIRLinalgDialect
  MLIRDestinationStyleOpInterface
  MLIRViewLikeInterface
)

target_compile_options(EvasKernelIR PRIVATE -Wno-deprecated-declarations)
