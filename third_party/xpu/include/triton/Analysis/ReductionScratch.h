#ifndef TRITON_XPU_ANALYSIS_REDUCTION_SCRATCH_H
#define TRITON_XPU_ANALYSIS_REDUCTION_SCRATCH_H

#include "triton/Dialect/TritonXPU/IR/Dialect.h"

namespace mlir::triton::xpu {

// Communication scratch uses a full logical slice per core. A core-local,
// loop-carried rank-one result needs just one slot per packed register lane.
inline SmallVector<unsigned> getReductionScratchShape(ReduceOp op) {
  auto src = op.getInputTypes().front();
  auto dims = src.getShape();
  SmallVector<unsigned> shape(dims.begin(), dims.end());
  auto axis = op.getAxis();
  shape[axis] = kCoresPerCluster;
  if (axis != 0 || shape.size() != 2 || op.getNumResults() != 1 ||
      !op.getLoopIndex())
    return shape;
  auto cache = op->getAttrOfType<BoolAttr>("loopCache");
  if (!(cache ? cache.getValue() : op.getLoopNum() > 1))
    return shape;
  auto result = dyn_cast<RankedTensorType>(op.getType(0));
  if (result && result.getRank() == 1 &&
      isa<gpu::SliceEncodingAttr>(result.getEncoding()) &&
      getCoresPerClusterWithUniqueData(src.getEncoding(), dims)[axis] == 1)
    shape[1] = xpu::getTotalElemsPerThread(result);
  return shape;
}

} // namespace mlir::triton::xpu

#endif
