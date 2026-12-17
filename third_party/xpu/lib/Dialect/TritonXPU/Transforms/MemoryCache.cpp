//===----------------------------------------------------------------------===//
// TODO: Pass Description
//===----------------------------------------------------------------------===//

#include "triton/Dialect/TritonXPU/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/Transforms/Passes.h"

#define DEBUG_TYPE "tritonxpu-lm-cache"
#include <iostream>

namespace mlir {
namespace triton {
namespace xpu {

#define GEN_PASS_DEF_TRITONXPUMEMORYCACHE
#include "triton/Dialect/TritonXPU/Transforms/Passes.h.inc"

struct TritonXPUMemoryCache
    : public impl::TritonXPUMemoryCacheBase<TritonXPUMemoryCache> {

public:
  using impl::TritonXPUMemoryCacheBase<
      TritonXPUMemoryCache>::TritonXPUMemoryCacheBase;

  TritonXPUMemoryCache() = default;
  TritonXPUMemoryCache(unsigned bufferSize, unsigned coreNum) {
    this->bufferSize = bufferSize;
    this->coreNum = coreNum;
  }

  void memoryCse(ModuleOp &m) {
    // Only share a read within one block and one uninterrupted read epoch.
    // Distinct SSA addresses can alias, so checking users of just the first
    // pointer cannot prove there was no intervening write.
    m.walk([&](Block *block) {
      SmallVector<Operation *> reads;
      for (Operation &op : llvm::make_early_inc_range(*block)) {
        if (op.getNumRegions() ||
            mightHaveEffect<MemoryEffects::Write, MemoryEffects::Free>(&op)) {
          reads.clear();
          continue;
        }
        auto load = dyn_cast<GM2LMOp>(&op);
        auto masked = dyn_cast<GM2LMMaskOp>(&op);
        if (!load && !masked)
          continue;
        if ((load && (load.getAtomicSim() || load.getBufPtr())) ||
            (masked && (masked.getAtomicSim() || masked.getBufPtr()))) {
          reads.clear();
          continue;
        }

        // Include the opcode, exact SSA operands (mask, length and fill),
        // result type, layout and transfer properties. A source location is
        // not part of the read. Keep the earlier result, which dominates.
        auto found = llvm::find_if(reads, [&](Operation *prior) {
          return OperationEquivalence::isEquivalentTo(
              prior, &op, OperationEquivalence::exactValueMatch, nullptr,
              OperationEquivalence::Flags::IgnoreLocations);
        });
        if (found == reads.end()) {
          reads.push_back(&op);
          continue;
        }
        op.replaceAllUsesWith((*found)->getResults());
        op.erase();
      }
    });
  }

  void lmCache(ModuleOp &m) {
    SetVector<Operation *> broadCastGM2LMOps;
    m.walk([&](triton::xpu::BroadcastOp broadOp) {
      auto src = broadOp.getSrc();
      auto res = broadOp.getResult();
      auto srcShape = cast<RankedTensorType>(src.getType()).getShape();
      auto resShape = cast<RankedTensorType>(res.getType()).getShape();
      if ((srcShape.front() == 1) && (srcShape.front() != resShape.front())) {
        if (auto gm2lmOp = findDefOpBwd<triton::xpu::GM2LMOp>(src)) {
          broadCastGM2LMOps.insert(gm2lmOp);
        } else if (auto gm2lmOp = findDefOpBwd<triton::xpu::GM2LMMaskOp>(src)) {
          broadCastGM2LMOps.insert(gm2lmOp);
        }
      }
    });

    for (auto op : broadCastGM2LMOps) {
      if (auto gm2lmOp = dyn_cast<triton::xpu::GM2LMOp>(op)) {
        OpBuilder builder(gm2lmOp);
        auto loc = gm2lmOp.getLoc();
        auto resTy = gm2lmOp.getResult().getType();
        int64_t resElemNum = 1;
        if (auto resTensorTy = dyn_cast<RankedTensorType>(resTy)) {
          resElemNum = product(resTensorTy.getShape());
        }
        if (resElemNum <= this->bufferSize) {
          // Set Cache Flag for GM2LM
          gm2lmOp->setAttr("cache", builder.getBoolAttr(true));
          LLVM_DEBUG(llvm::dbgs() << "[LM Cache]: Hit LM Cache"
                                  << "\n");
        }
      } else if (auto gm2lmOp = dyn_cast<triton::xpu::GM2LMMaskOp>(op)) {
        OpBuilder builder(gm2lmOp);
        auto loc = gm2lmOp.getLoc();
        auto resTy = gm2lmOp.getResult().getType();
        int64_t resElemNum = 1;
        if (auto resTensorTy = dyn_cast<RankedTensorType>(resTy)) {
          resElemNum = product(resTensorTy.getShape());
        }
        if (resElemNum <= this->bufferSize) {
          // Set Cache Flag for GM2LM
          gm2lmOp->setAttr("cache", builder.getBoolAttr(true));
          LLVM_DEBUG(llvm::dbgs() << "[LM Cache]: Hit LM Cache"
                                  << "\n");
        }
      }
    }
  }

  void runOnOperation() override {
    ModuleOp m = getOperation();
    memoryCse(m);
    lmCache(m);
  }
};

} // namespace xpu
} // namespace triton
} // namespace mlir
