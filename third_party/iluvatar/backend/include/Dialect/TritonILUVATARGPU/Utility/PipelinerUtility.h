#ifndef TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_DIALECT_TRITONILUVATARGPU_UTILITY_PIPELINERUTILITY_H_
#define TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_DIALECT_TRITONILUVATARGPU_UTILITY_PIPELINERUTILITY_H_

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/StringRef.h"

// Corex policy for the software pipeliner.
//
// The pipeliner's own state (CoarseSchedule, getFirstUseOfPipelinedOp) stays on
// the caller's side and only plain values cross over, because
// TritonGPUTransforms links this library and not the other way round.
namespace mlir::triton::gpu::iluvatar {

// True iff `op` is a global LoadOp whose result uses an SME blocked encoding,
// i.e. one the G2S engine services rather than cp.async.
bool isCorexSmeLoad(Operation *op);

// The shared layout for a pipelined `loadOp` whose value reaches a TCU dot
// operand only through ops getSharedEncIfAllUsersAreDotEnc does not look
// through, tl.trans above all. Null when nothing downstream is a dot operand,
// which leaves the caller on its generic fallback.
//
// Without this the load is staged in a vec/perPhase/maxPhase = 1/1/1 buffer and
// the local_load reads it back with a layout the TCU never wrote. SME loads do
// not need it: their blocked encoding already carries the shared layout.
SharedEncodingTrait getCorexTcuSharedEncoding(Operation *loadOp);

} // namespace mlir::triton::gpu::iluvatar

#endif // TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_DIALECT_TRITONILUVATARGPU_UTILITY_PIPELINERUTILITY_H_
