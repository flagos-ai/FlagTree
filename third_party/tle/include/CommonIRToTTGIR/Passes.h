#ifndef TRITON_TLE_COMMON_IR_TO_TTGIR_PASSES_H
#define TRITON_TLE_COMMON_IR_TO_TTGIR_PASSES_H

#include "mlir/Pass/Pass.h"

namespace mlir::triton {

// Infer the descriptor for a shared TileIR buffer before lowering.
Type inferTileMemDescType(Value buffer);

#define GEN_PASS_DECL
#include "tle/include/CommonIRToTTGIR/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "tle/include/CommonIRToTTGIR/Passes.h.inc"

} // namespace mlir::triton

#endif
