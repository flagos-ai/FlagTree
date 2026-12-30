/*
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Transforms/DialectConversion.h"
#include "tle/dialect/include/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/Support/Debug.h"
#include <iostream>

namespace mlir::triton::tle {

#define GEN_PASS_DEF_TRITONTLELOWERASYNCLOAD
#include "tle/dialect/include/Transforms/Passes.h.inc"

#define DEBUG_TYPE "triton-tle-lower-async-load"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace {}

class TritonTleLowerAsyncLoadPass
    : public impl::TritonTleLowerAsyncLoadBase<TritonTleLowerAsyncLoadPass> {
  void runOnOperation() override {
    ModuleOp m = getOperation();
    OpBuilder builder(m.getContext());
    m.walk([&, this](triton::LoadOp srcOp) {
      auto asyncAttr =
          llvm::cast_if_present<BoolAttr>(srcOp->getAttr("tt.load.async"));
      if (!asyncAttr || !asyncAttr.getValue() ||
          !isa<RankedTensorType>(srcOp.getType()) || srcOp.getIsVolatile() ||
          !canBeAsyncLoad(srcOp))
        return;
      builder.setInsertionPointAfter(srcOp);
      // Replace the load with a local alloc + local load
      auto localAlloc = createLocalAllocForLoad(builder, srcOp);
      auto asyncCopy = createAsyncCopy(builder, srcOp, localAlloc);
      auto localLoad = createLocalLoad(builder, srcOp, localAlloc, asyncCopy);
      srcOp->replaceUsesWithIf(localLoad, [&](OpOperand &use) {
        return use.getOwner() != localAlloc;
      });

      for (auto localLoadUser : localLoad->getUsers()) {
        if (auto localAllocOp =
                llvm::dyn_cast<triton::gpu::LocalAllocOp>(localLoadUser)) {
          for (auto allocUser : localAllocOp->getUsers()) {
            if (auto otherLocalLoadOp =
                    llvm::dyn_cast<triton::gpu::LocalLoadOp>(allocUser)) {
              // Replace new local load + local alloc + local load with the new
              // local load
              if (otherLocalLoadOp.getType() == localLoad.getType()) {
                if (otherLocalLoadOp != localLoad)
                  otherLocalLoadOp->replaceAllUsesWith(localLoad);
              } else {
                builder.setInsertionPointAfter(otherLocalLoadOp);
                auto newLocalLoad = createLocalLoad(builder, otherLocalLoadOp,
                                                    localAlloc, asyncCopy);
                otherLocalLoadOp->replaceAllUsesWith(newLocalLoad);
              }
            } else if (auto otherMemDescTransOp =
                           llvm::dyn_cast<triton::gpu::MemDescTransOp>(
                               allocUser)) {
              // Replace new local alloc + local load + local alloc + trans with
              // the new local alloc + new trans
              builder.setInsertionPointAfter(otherMemDescTransOp);
              auto newMemDescTransOp =
                  builder.create<triton::gpu::MemDescTransOp>(
                      otherMemDescTransOp.getLoc(), localAlloc,
                      otherMemDescTransOp.getOrder());
              otherMemDescTransOp->replaceAllUsesWith(newMemDescTransOp);
            } else if (auto otherWarpGroupDotOp =
                           llvm::dyn_cast<triton::nvidia_gpu::WarpGroupDotOp>(
                               allocUser)) {
              for (size_t idx = 0; idx < otherWarpGroupDotOp->getNumOperands();
                   ++idx)
                if (otherWarpGroupDotOp->getOperand(idx) == localAllocOp)
                  otherWarpGroupDotOp.setOperand(idx, localAlloc);
            }
          }
        }
      }

      srcOp->removeAttr("tt.load.async");
    });
  }

  triton::gpu::LocalAllocOp createLocalAllocForLoad(OpBuilder &builder,
                                                    Value loadOp) {
    auto loc = loadOp.getLoc();
    auto type = llvm::cast<RankedTensorType>(loadOp.getType());
    auto order = triton::gpu::getOrder(type);
    auto ctaLayout = triton::gpu::getCTALayout(type.getEncoding());
    auto sharedEncoding = triton::getSharedEncoding(loadOp.getDefiningOp());
    auto sharedMemSpace =
        triton::gpu::SharedMemorySpaceAttr::get(builder.getContext());
    auto memDescType =
        triton::gpu::MemDescType::get(type.getShape(), type.getElementType(),
                                      sharedEncoding, sharedMemSpace, true);

    auto allocOp = builder.create<triton::gpu::LocalAllocOp>(loc, memDescType);
    return allocOp;
  }

  triton::gpu::AsyncWaitOp createAsyncCopy(OpBuilder &builder,
                                           triton::LoadOp loadOp,
                                           Value localAllocOp) {
    auto loc = loadOp.getLoc();
    Value src = loadOp.getPtr();
    Value mask = loadOp.getMask();
    Value other = loadOp.getOther();
    auto allocTy = cast<triton::gpu::MemDescType>(localAllocOp.getType());

    auto copyAsync = builder.create<triton::gpu::AsyncCopyGlobalToLocalOp>(
        loc, src, localAllocOp, mask, other, loadOp.getCache(),
        loadOp.getEvict(), loadOp.getIsVolatile());
    auto commit = builder.create<triton::gpu::AsyncCommitGroupOp>(
        loc, copyAsync->getResult(0));
    // insert wait before the first use of loadop
    Operation *firstUse = nullptr;
    Block *loadBlock = loadOp->getBlock();
    for (Operation *user : loadOp->getResult(0).getUsers()) {
      if (user == loadOp)
        continue;
      user = loadBlock->findAncestorOpInBlock(*user);
      // A use in another CFG block is still dominated by the original load.
      // Keep the wait/load immediately after the commit in that case.
      if (!user) {
        firstUse = nullptr;
        break;
      }
      if (!firstUse || user->isBeforeInBlock(firstUse))
        firstUse = user;
    }

    if (firstUse)
      builder.setInsertionPoint(firstUse);
    else
      builder.setInsertionPointAfter(commit);

    auto wait =
        builder.create<triton::gpu::AsyncWaitOp>(loc, commit->getResult(0), 0);
    return wait;
  }

  triton::gpu::LocalLoadOp createLocalLoad(OpBuilder &builder, Value loadOp,
                                           Value localAllocOp,
                                           Value token = nullptr) {
    auto loc = loadOp.getLoc();
    auto type = llvm::cast<RankedTensorType>(loadOp.getType());

    auto localLoadOp = builder.create<triton::gpu::LocalLoadOp>(
        loc, type, localAllocOp, token);
    // Preserve loop membership for backends that lower SCF before protecting
    // this shared buffer's lifetime across loop iterations.
    if (localLoadOp->getParentOfType<LoopLikeOpInterface>())
      localLoadOp->setAttr("tle.explicit_async_loop_load",
                           builder.getUnitAttr());
    return localLoadOp;
  }
};
} // namespace mlir::triton::tle
