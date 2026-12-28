//===- TileSimdBarrierAnalysis.h - VST->VLD barrier insertion ---*- C++ -*-===//

#ifndef TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_BARRIER_ANALYSIS_H
#define TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_BARRIER_ANALYSIS_H

#include "mlir/IR/Block.h"

namespace mlir::triton::simd_scope {

/// Insert VST_VLD barriers between UB stores and subsequent vector loads in a
/// lowered SIMD scope region, including direct AVE memory ops and loops.
void insertStoreLoadBarriers(Block &block);

} // namespace mlir::triton::simd_scope

#endif // TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_BARRIER_ANALYSIS_H
