# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

set(LLVM_TARGET_DEFINITIONS KernelDialect.td)
mlir_tablegen(KernelDialect.h.inc -gen-dialect-decls -dialect=kernel)
mlir_tablegen(KernelDialect.cpp.inc -gen-dialect-defs -dialect=kernel)

set(LLVM_TARGET_DEFINITIONS KernelEnums.td)
mlir_tablegen(KernelEnums.h.inc -gen-enum-decls)
mlir_tablegen(KernelEnums.cpp.inc -gen-enum-defs)

set(LLVM_TARGET_DEFINITIONS KernelOps.td)
mlir_tablegen(KernelOps.h.inc -gen-op-decls)
mlir_tablegen(KernelOps.cpp.inc -gen-op-defs)

set(LLVM_TARGET_DEFINITIONS KernelElementwiseOps.td)
mlir_tablegen(KernelElementwiseOps.h.inc -gen-op-decls)
mlir_tablegen(KernelElementwiseOps.cpp.inc -gen-op-defs)

add_public_tablegen_target(EvasKernelOpsIncGen)
