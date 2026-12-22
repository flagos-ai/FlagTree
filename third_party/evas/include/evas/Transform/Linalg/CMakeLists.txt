# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name EvasLinalg)
add_public_tablegen_target(EvasLinalgTransformsIncGen)
