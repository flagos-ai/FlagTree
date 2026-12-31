#ifndef TRITONMUSA_TRANSFORMS_SQMMA_PIPELINE_UTILS_H
#define TRITONMUSA_TRANSFORMS_SQMMA_PIPELINE_UTILS_H

#include "mlir/IR/BuiltinOps.h"

namespace mlir::triton::musa::pipeline {

void pipelineSqmma(ModuleOp moduleOp, unsigned numStages);

#ifdef __FLAGTREE_PIPELINE_ENHANCE__
void pipelineSqmma(ModuleOp moduleOp, unsigned numStages, bool allowSqmmaCarry,
                   bool *carryApplied = nullptr);
void hoistAsyncCopiesBeforeSqmmaWait(ModuleOp moduleOp);
#endif // __FLAGTREE_PIPELINE_ENHANCE__

} // namespace mlir::triton::musa::pipeline

#endif // TRITONMUSA_TRANSFORMS_SQMMA_PIPELINE_UTILS_H
