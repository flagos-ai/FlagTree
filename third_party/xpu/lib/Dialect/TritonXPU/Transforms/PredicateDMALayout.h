#ifndef TRITON_XPU_TRANSFORMS_PREDICATEDMALAYOUT_H
#define TRITON_XPU_TRANSFORMS_PREDICATEDMALAYOUT_H

#include "mlir/IR/TypeUtilities.h"
#include "triton/Analysis/NewAnalysis/Utility.h"
#include "triton/Dialect/TritonXPU/IR/Dialect.h"

namespace mlir::triton::xpu {

// An i1 length selects individual GM pointers. The DMA writes the selected
// values into consecutive LM slots, regardless of the GM pointer stride.
inline bool applyDensePredicateLayout(GM2LMOp transfer) {
  Value len = transfer.getLen();
  if (!len || !getElementTypeOrSelf(len.getType()).isInteger(1))
    return false;

  // Unit-stride block reads already have a dense LM view. Preserve the GM
  // proof for scalar guards and prefix masks. If the predicate survives,
  // lowering still guards each lane independently.
  if (static_cast<OffsetState>(transfer.getOffsetState()) ==
          OffsetState::Continuous &&
      transfer.getFixedStride() == 1)
    return false;

  transfer.setOffsetState(static_cast<int32_t>(OffsetState::Unknown));
  // A subsequent prefix-mask pass can replace i1 lanes by an integer
  // suffix length. Unit stride belongs to LM only. Keep GM addresses
  // independent when the transfer is later lowered as a length.
  transfer.setFixedStride(INT32_MIN);
  transfer.setSVOpt(false);
  for (Operation *user : transfer->getUsers()) {
    auto load = dyn_cast<LoadOp>(user);
    if (!load || load.getPtr() != transfer.getResult())
      continue;
    load.setStride(1);
    load.setIsDiscrete(false);
    load.setSVOpt(false);
  }
  return true;
}

} // namespace mlir::triton::xpu

#endif // TRITON_XPU_TRANSFORMS_PREDICATEDMALAYOUT_H
