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

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "tle/dialect/include/Transforms/Passes.h"
#include "tle/dialect/include/Transforms/TleUtility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Types.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include <utility>

namespace mlir::triton::tle {
#define GEN_PASS_DEF_TLECONVERTARGTOMEMDESC
#include "tle/dialect/include/Transforms/Passes.h.inc"
} // namespace mlir::triton::tle

using namespace mlir;
namespace ttg = mlir::triton::gpu;
namespace tle = mlir::triton::tle;

namespace {

using SlotReuseMap = DenseMap<ttg::MemDescIndexOp, OpOperand *>;

// TleArgConversion consumes map entries before replacing related operations.
struct TleArgConversion : public OpRewritePattern<tle::DSLRegionOp> {
  TleArgConversion(MLIRContext *context, SlotReuseMap &slotReuseMap)
      : OpRewritePattern(context), slotReuseMap(slotReuseMap) {}

  LogicalResult matchAndRewrite(tle::DSLRegionOp op,
                                PatternRewriter &rewriter) const override;

private:
  SlotReuseMap &slotReuseMap;
};

struct TleConvertArgToMemDesc
    : public tle::impl::TleConvertArgToMemDescBase<TleConvertArgToMemDesc> {
  void runOnOperation() override;
};

ttg::MemDescType getPlainMemDesc(RankedTensorType ty) {
  ttg::CTAEncodingAttr ctaLayout = ttg::getCTALayout(ty.getEncoding());
  llvm::SmallVector<uint32_t> order = ttg::getOrder(ty);
  return ttg::MemDescType::get(ty.getShape(), ty.getElementType(),
                               ttg::SwizzledSharedEncodingAttr::get(
                                   ty.getContext(), 1, 1, 1, order, ctaLayout),
                               ttg::SharedMemorySpaceAttr::get(ty.getContext()),
                               true);
}

ttg::LocalLoadOp getSourceLoad(Value operand) {
  while (auto cvt = operand.getDefiningOp<ttg::ConvertLayoutOp>())
    operand = cvt.getSrc();
  return operand.getDefiningOp<ttg::LocalLoadOp>();
}

// Borrow the slot only when the raw call can treat it as a private copy.
ttg::MemDescIndexOp getExclusiveInputBufferSlot(tle::DSLRegionOp raw,
                                                Value operand) {
  auto load = getSourceLoad(operand);
  if (!load || load->getBlock() != raw->getBlock() || !load.getToken())
    return {};

  auto wait = load.getToken().getDefiningOp<ttg::AsyncWaitOp>();
  if (!wait || wait->getBlock() != raw->getBlock())
    return {};

  auto slot = load.getSrc().getDefiningOp<ttg::MemDescIndexOp>();
  if (!slot || slot->getBlock() != raw->getBlock())
    return {};
  auto encoding =
      dyn_cast<ttg::SwizzledSharedEncodingAttr>(slot.getType().getEncoding());
  if (!encoding || encoding.getMaxPhase() != 1)
    return {};

  auto ring = slot.getSrc().getDefiningOp<ttg::LocalAllocOp>();
  // flagtree tle raw
  if (!ring || !ring->hasAttr(triton::kPipelineLoadBufferAttrName))
    return {};

  // The slot must remain valid and unchanged from local_load until raw.
  // For nested accesses, compare the enclosing op in their common block.
  auto isBetweenLoadAndRaw = [&](Operation *access) {
    Operation *top = raw->getBlock()->findAncestorOpInBlock(*access);
    return top && load->isBeforeInBlock(top) && top->isBeforeInBlock(raw);
  };

  // A different index can designate the same slot on another iteration.
  // Reject unknown aliases and any other reader, even via another view.
  for (Operation *user : ring->getUsers()) {
    if (isa<ttg::LocalDeallocOp>(user)) {
      if (isBetweenLoadAndRaw(user))
        return {};
      continue;
    }
    auto view = dyn_cast<ttg::MemDescIndexOp>(user);
    if (!view)
      return {};
    for (Operation *access : view->getUsers()) {
      if (access == load)
        continue;
      auto copy = dyn_cast<ttg::AsyncCopyGlobalToLocalOp>(access);
      if (!copy || copy.getResult() != view.getResult() ||
          isBetweenLoadAndRaw(copy))
        return {};
    }
  }
  return slot;
}

bool isFragment(ArrayAttr infos, unsigned i) {
  return infos && cast<StringAttr>(infos[i]).getValue() == "tensor_fragment";
}

SlotReuseMap analyzeSlotReuse(ModuleOp module) {
  SlotReuseMap reuses;
  // Pick the last eligible use in block order before rewriting changes
  // the ring's users. Repeated arguments in one call need distinct storage.
  module.walk([&](tle::DSLRegionOp raw) {
    if (raw.getHint() != "pipeline")
      return;
    if (ttg::TritonGPUDialect::getNumCTAs(raw->getParentOfType<ModuleOp>()) > 1)
      return;
    auto infos = raw->getAttrOfType<ArrayAttr>("tle_raw.arg_info_list");
    for (OpOperand &arg : raw->getOpOperands()) {
      if (isFragment(infos, arg.getOperandNumber()) ||
          !isa<RankedTensorType>(arg.get().getType()))
        continue;
      if (auto slot = getExclusiveInputBufferSlot(raw, arg.get()))
        reuses[slot] = &arg;
    }
  });
  return reuses;
}
} // namespace

LogicalResult
TleArgConversion::matchAndRewrite(tle::DSLRegionOp op,
                                  PatternRewriter &rewriter) const {
  auto infos = op->getAttrOfType<ArrayAttr>("tle_raw.arg_info_list");
  SmallVector<Value> newOperands;
  bool hasConversion = false;
  bool needSync = false;
  bool reusedSlot = false;
  for (OpOperand &operand : op->getOpOperands()) {
    Value arg = operand.get();
    if (isFragment(infos, operand.getOperandNumber())) {
      newOperands.push_back(arg);
      continue;
    }
    if (RankedTensorType tensorTy = dyn_cast<RankedTensorType>(arg.getType())) {
      hasConversion = true;
      needSync = true;
      if (auto load = getSourceLoad(arg)) {
        auto slot = load.getSrc().getDefiningOp<ttg::MemDescIndexOp>();
        if (slot && slotReuseMap.lookup(slot) == &operand) {
          newOperands.push_back(slot.getResult());
          slotReuseMap.erase(slot);
          reusedSlot = true;
          continue;
        }
      }
      PatternRewriter::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(op);
      ttg::LocalAllocOp allocOp = rewriter.create<ttg::LocalAllocOp>(
          op->getLoc(), getPlainMemDesc(tensorTy));
      rewriter.create<ttg::LocalStoreOp>(op->getLoc(), arg, allocOp);
      rewriter.setInsertionPointAfter(op);
      rewriter.create<ttg::LocalDeallocOp>(op->getLoc(), allocOp);
      newOperands.push_back(allocOp);
    } else {
      if (isa<ttg::MemDescType>(arg.getType())) {
        needSync = true;
      }
      newOperands.push_back(arg);
    }
  }

  SmallVector<Type> newRetTys;
  for (auto [i, result] : llvm::enumerate(op.getResults())) {
    unsigned index = op.getOutputOperandIndices()[i];
    if (!isFragment(infos, index) && isa<RankedTensorType>(result.getType())) {
      newRetTys.push_back(newOperands[index].getType());
      hasConversion = true;
    } else {
      newRetTys.push_back(result.getType());
    }
  }

  if (needSync) {
    PatternRewriter::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(op);
    rewriter.create<ttg::LocalBarrierOp>(op.getLoc());
  }
  if (!hasConversion) {
    if (needSync) {
      return success();
    }
    return failure();
  }

  tle::DSLRegionOp newOp = rewriter.create<tle::DSLRegionOp>(
      op.getLoc(), newRetTys, newOperands, op.getRegionDialectAttr(),
      op.getArgDialectAttr(), op.getOutputOperandIndicesAttr(),
      op->getAttrOfType<StringAttr>("hint"));
  newOp->setAttrs(op->getAttrs());
  PatternRewriter::InsertionGuard guard(rewriter);
  if (!op.getBody().empty()) {
    // Map the isolated region's arguments by position.
    IRMapping mapper;
    for (auto [idx, oldBlock] : llvm::enumerate(op.getBody().getBlocks())) {
      Block *newBlock = nullptr;
      if (idx == 0) {
        newBlock = rewriter.createBlock(
            &newOp.getBody(), {}, newOp->getOperandTypes(),
            SmallVector<Location>(newOp->getNumOperands(), op.getLoc()));
      } else {
        newBlock = rewriter.createBlock(
            &newOp.getBody(), {}, oldBlock.getArgumentTypes(),
            SmallVector<Location>(oldBlock.getNumArguments(), op.getLoc()));
      }
      for (auto [oldArg, newArg] :
           llvm::zip(oldBlock.getArguments(), newBlock->getArguments())) {
        mapper.map(oldArg, newArg);
      }
      mapper.map(&oldBlock, newBlock);
    }
    for (auto [oldBlock, newBlock] :
         llvm::zip(op.getBody().getBlocks(), newOp.getBody().getBlocks())) {
      rewriter.setInsertionPointToEnd(&newBlock);
      for (Operation &operation : oldBlock.getOperations()) {
        if (tle::PackOp packOp = dyn_cast<tle::PackOp>(operation)) {
          if (auto tensorTy =
                  dyn_cast<RankedTensorType>(packOp.getOutput().getType())) {
            Type packedType = getPlainMemDesc(tensorTy);
            for (OpOperand &use : packOp.getOutput().getUses()) {
              if (isa<tle::YieldOp>(use.getOwner())) {
                if (use.getOperandNumber() < newRetTys.size())
                  packedType = newRetTys[use.getOperandNumber()];
                break;
              }
            }
            tle::PackOp newPackOp = rewriter.create<tle::PackOp>(
                packOp.getLoc(), packedType, mapper.lookup(packOp.getInput()));
            mapper.map(packOp.getOutput(), newPackOp.getOutput());
            continue;
          }
        }
        rewriter.clone(operation, mapper);
      }
    }
  }

  rewriter.setInsertionPointAfter(newOp);
  SmallVector<Value> results;
  for (auto [oldResult, newResult] :
       llvm::zip(op.getResults(), newOp.getResults())) {
    if (isFragment(infos,
                   op.getOutputOperandIndices()[oldResult.getResultNumber()])) {
      results.push_back(newResult);
      continue;
    }
    if (RankedTensorType tensorTy =
            dyn_cast<RankedTensorType>(oldResult.getType())) {
      ttg::LocalLoadOp loadOp =
          rewriter.create<ttg::LocalLoadOp>(op.getLoc(), tensorTy, newResult);
      results.push_back(loadOp);
    } else {
      results.push_back(newResult);
    }
  }
  // Outputs alias their input buffers. Take all output snapshots before
  // allowing any warp to refill a borrowed slot.
  if (reusedSlot)
    rewriter.create<ttg::LocalBarrierOp>(op.getLoc());
  rewriter.replaceOp(op, results);
  return success();
}

void TleConvertArgToMemDesc::runOnOperation() {
  SlotReuseMap slotReuseMap = analyzeSlotReuse(getOperation());
  RewritePatternSet patterns(&getContext());
  patterns.add<TleArgConversion>(patterns.getContext(), slotReuseMap);
  walkAndApplyPatterns(getOperation(),
                       FrozenRewritePatternSet(std::move(patterns)));
  if (failed(applyPatternsGreedily(
          getOperation(),
          FrozenRewritePatternSet(RewritePatternSet(&getContext()))))) {
    signalPassFailure();
  }
}
