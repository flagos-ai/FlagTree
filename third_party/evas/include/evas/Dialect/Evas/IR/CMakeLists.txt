# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

set(LLVM_TARGET_DEFINITIONS EvasOps.td)
mlir_tablegen(EvasOps.h.inc -gen-op-decls)
mlir_tablegen(EvasOps.cpp.inc -gen-op-defs)
mlir_tablegen(EvasDialect.h.inc -gen-dialect-decls -dialect=evas)
mlir_tablegen(EvasDialect.cpp.inc -gen-dialect-defs -dialect=evas)
add_public_tablegen_target(EvasTableGen)
