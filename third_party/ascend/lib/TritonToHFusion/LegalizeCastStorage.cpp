// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#include "TritonToHFusion/Passes.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/PassManager.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"

namespace mlir::triton {
#define GEN_PASS_DEF_LEGALIZECASTSTORAGE
#include "ascend/include/TritonToHFusion/Passes.h.inc"
} // namespace mlir::triton

using namespace mlir;

namespace {
bool hasIntegerStorage(Type ty) {
  return ty.isF64() || isa<Float8E4M3FNType, Float8E4M3FNUZType, Float8E5M2Type,
                           Float8E5M2FNUZType>(ty);
}

Type withElementType(Type ty, Type element) {
  if (auto tensorTy = dyn_cast<RankedTensorType>(ty))
    return tensorTy.clone(element);
  return element;
}

// Triton's block-pointer expander carries offsets through for loops. It
// cannot represent an iterated change of base pointer, shape or strides.
static bool canExpandBlockPointers(ModuleOp module) {
  return !module
              .walk([](Operation *op) {
                auto blockPtr = [](Type t) {
                  return triton::isTensorPointerType(t);
                };
                if (auto fn = dyn_cast<triton::FuncOp>(op)) {
                  if (llvm::any_of(fn.getFunctionType().getInputs(), blockPtr))
                    return WalkResult::interrupt();
                }
                if (!llvm::any_of(op->getOperandTypes(), blockPtr) &&
                    !llvm::any_of(op->getResultTypes(), blockPtr))
                  return WalkResult::advance();
                if (isa<triton::MakeTensorPtrOp, triton::AdvanceOp,
                        triton::LoadOp, triton::StoreOp>(op))
                  return WalkResult::advance();
                if (auto loop = dyn_cast<scf::ForOp>(op)) {
                  auto yield = loop.getBody()->getTerminator();
                  for (auto [arg, next] : llvm::zip(loop.getRegionIterArgs(),
                                                    yield->getOperands())) {
                    if (!blockPtr(arg.getType()))
                      continue;
                    Value source = next;
                    while (auto advance =
                               source.getDefiningOp<triton::AdvanceOp>())
                      source = advance.getPtr();
                    if (source != arg)
                      return WalkResult::interrupt();
                  }
                  return WalkResult::advance();
                }
                if (isa<scf::YieldOp>(op) && isa<scf::ForOp>(op->getParentOp()))
                  return WalkResult::advance();
                return WalkResult::interrupt();
              })
              .wasInterrupted();
}

// Keep logical value types for arithmetic and calls. Rewrite only the actual
// memory access, preserving byte width, address space, masks and cache flags.
struct LegalizeCastStorage
    : triton::impl::LegalizeCastStorageBase<LegalizeCastStorage> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto hasBlockPtr = module.walk([](triton::MakeTensorPtrOp op) {
      auto baseTy = cast<triton::PointerType>(op.getBase().getType());
      return hasIntegerStorage(baseTy.getPointeeType())
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    });
    if (hasBlockPtr.wasInterrupted() && canExpandBlockPointers(module)) {
      // Expand boundary checks and floating zero/NaN padding before changing
      // element types, using Triton's own block-pointer address calculation.
      OpPassManager pipeline(ModuleOp::getOperationName());
      pipeline.addPass(triton::createTritonRewriteTensorPointer());
      if (failed(runPipeline(pipeline, module)))
        return signalPassFailure();
    }

    IRRewriter rewriter(&getContext());
    module.walk([&](Operation *op) {
      auto load = dyn_cast<triton::LoadOp>(op);
      auto store = dyn_cast<triton::StoreOp>(op);
      if (!load && !store)
        return;
      Value ptr = load ? load.getPtr() : store.getPtr();
      Type logicalTy = load ? load.getType() : store.getValue().getType();
      Type element = getElementTypeOrSelf(logicalTy);
      if (!hasIntegerStorage(element))
        return;
      auto ptrTy =
          cast<triton::PointerType>(getElementTypeOrSelf(ptr.getType()));
      if (isa<RankedTensorType>(ptrTy.getPointeeType()))
        return; // Leave unexpanded block pointers to the standard structured
                // pipeline.
      Type integer = rewriter.getIntegerType(element.getIntOrFloatBitWidth());
      auto rawPtrTy =
          triton::PointerType::get(integer, ptrTy.getAddressSpace());
      Type rawTy = withElementType(logicalTy, integer);
      Location loc = op->getLoc();
      rewriter.setInsertionPoint(op);
      Value rawPtr = rewriter.create<triton::BitcastOp>(
          loc, withElementType(ptr.getType(), rawPtrTy), ptr);
      if (store) {
        Value raw =
            rewriter.create<triton::BitcastOp>(loc, rawTy, store.getValue());
        rewriter.modifyOpInPlace(store, [&] {
          store.getPtrMutable().assign(rawPtr);
          store.getValueMutable().assign(raw);
        });
        return;
      }
      IRMapping mapping;
      mapping.map(ptr, rawPtr);
      if (Value other = load.getOther())
        mapping.map(
            other,
            rewriter.create<triton::BitcastOp>(loc, rawTy, other).getResult());
      Operation *rawLoad = rewriter.clone(*op, mapping);
      rawLoad->getResult(0).setType(rawTy);
      rewriter.replaceOpWithNewOp<triton::BitcastOp>(load, logicalTy,
                                                     rawLoad->getResult(0));
    });
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createLegalizeCastStoragePass() {
  return std::make_unique<LegalizeCastStorage>();
}
