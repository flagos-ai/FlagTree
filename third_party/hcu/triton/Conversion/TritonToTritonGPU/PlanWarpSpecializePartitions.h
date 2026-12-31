#ifndef HCU_PLAN_WARP_SPECIALIZE_PARTITIONS_H
#define HCU_PLAN_WARP_SPECIALIZE_PARTITIONS_H

#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::gpu {
LogicalResult splitSixWaveConsumer(WarpSpecializeOp ws);
}

#endif
