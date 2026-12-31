#ifndef TRITON_CONVERSION_TRITONNVIDIAGPU_TO_LLVM_ALLOCATION_H
#define TRITON_CONVERSION_TRITONNVIDIAGPU_TO_LLVM_ALLOCATION_H

#include "mlir/IR/Operation.h"
#include "triton/Analysis/Gather.h"

#include <functional>

namespace mlir {
namespace triton {
class TargetInfoBase;

namespace nvidia_gpu {
GatherPlan planGather(GatherOp op, RankedTensorType src,
                      RankedTensorType indices);

bool useWarpRows(GatherOp op, unsigned slots);
void pruneGatherSlots(GatherOp op, GatherPlan &plan);

std::function<unsigned(Operation *)>
getNvidiaAllocationAnalysisScratchSizeFn(TargetInfoBase &targetInfo,
                                         GatherPlans *plans = nullptr);

} // namespace nvidia_gpu
} // namespace triton
} // namespace mlir
#endif // TRITON_CONVERSION_TRITONNVIDIAGPU_TO_LLVM_ALLOCATION_H
