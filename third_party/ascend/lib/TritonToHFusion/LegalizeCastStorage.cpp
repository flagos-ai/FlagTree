// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#include "TritonToHFusion/Passes.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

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

RankedTensorType storageTile(Type type) {
  auto ptr = dyn_cast<triton::PointerType>(type);
  auto tile = ptr ? dyn_cast<RankedTensorType>(ptr.getPointeeType())
                  : RankedTensorType{};
  return tile && hasIntegerStorage(tile.getElementType()) ? tile
                                                          : RankedTensorType{};
}

// SCF carries the base and all descriptor fields, including when a loop
// advances both a native block pointer and a software-format block pointer.
struct ExpandStoragePointer : ConversionPattern {
  ExpandStoragePointer(const TypeConverter &converter, StringRef name,
                       MLIRContext *ctx)
      : ConversionPattern(converter, name, 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<ValueRange> operands,
                                ConversionPatternRewriter &b) const override {
    Location loc = op->getLoc();
    if (auto make = dyn_cast<triton::MakeTensorPtrOp>(op)) {
      SmallVector<Value> fields{make.getBase()};
      llvm::append_range(fields, make.getShape());
      llvm::append_range(fields, make.getStrides());
      for (Value off : make.getOffsets())
        fields.push_back(b.create<arith::ExtSIOp>(loc, b.getI64Type(), off));
      b.replaceOpWithMultiple(op, {ValueRange(fields)});
      return success();
    }

    ValueRange fields = operands.front();
    auto tile = storageTile(op->getOperand(0).getType());
    unsigned rank = tile.getRank();
    auto offsets = fields.take_back(rank);
    if (auto advance = dyn_cast<triton::AdvanceOp>(op)) {
      SmallVector<Value> next(fields.drop_back(rank));
      for (auto [off, delta] : llvm::zip(offsets, advance.getOffsets())) {
        Value wide = b.create<arith::ExtSIOp>(loc, b.getI64Type(), delta);
        next.push_back(b.create<arith::AddIOp>(loc, off, wide));
      }
      b.replaceOpWithMultiple(op, {ValueRange(next)});
      return success();
    }

    auto load = dyn_cast<triton::LoadOp>(op);
    auto store = dyn_cast<triton::StoreOp>(op);
    auto checked = load ? load.getBoundaryCheck() : store.getBoundaryCheck();
    auto shape = fields.slice(1, rank), strides = fields.slice(1 + rank, rank);
    Value base = fields.front();
    auto ptrTy = tile.clone(base.getType());
    Value ptr = b.create<triton::SplatOp>(loc, ptrTy, base);
    Value mask;
    for (unsigned dim = 0; dim < rank; ++dim) {
      auto row = RankedTensorType::get({tile.getDimSize(dim)}, b.getI32Type());
      Value lane =
          b.create<triton::MakeRangeOp>(loc, row, 0, tile.getDimSize(dim));
      auto wide = row.clone(b.getI64Type());
      lane = b.create<arith::ExtSIOp>(loc, wide, lane);
      Value start = b.create<triton::SplatOp>(loc, wide, offsets[dim]);
      Value coord = b.create<arith::AddIOp>(loc, start, lane);
      auto broadcast = [&](Value v) -> Value {
        for (unsigned axis = 0; axis < rank; ++axis)
          if (axis != dim)
            v = b.create<triton::ExpandDimsOp>(loc, v, axis);
        auto resultTy = tile.clone(getElementTypeOrSelf(v));
        if (v.getType() == resultTy)
          return v;
        return b.create<triton::BroadcastOp>(loc, resultTy, v);
      };
      Value stride = b.create<triton::SplatOp>(loc, wide, strides[dim]);
      Value delta = b.create<arith::MulIOp>(loc, coord, stride);
      ptr = b.create<triton::AddPtrOp>(loc, ptrTy, ptr, broadcast(delta));
      if (llvm::is_contained(checked, dim)) {
        Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(wide));
        Value end = b.create<triton::SplatOp>(loc, wide, shape[dim]);
        Value lower = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge,
                                              coord, zero);
        Value upper =
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, coord, end);
        Value valid = broadcast(b.create<arith::AndIOp>(loc, lower, upper));
        mask = mask ? b.create<arith::AndIOp>(loc, mask, valid).getResult()
                    : valid;
      }
    }
    if (load) {
      Value other;
      if (mask && load.getPadding()) {
        auto elem = cast<FloatType>(tile.getElementType());
        APFloat pad = *load.getPadding() == triton::PaddingOption::PAD_NAN
                          ? APFloat::getNaN(elem.getFloatSemantics())
                          : APFloat::getZero(elem.getFloatSemantics());
        other =
            b.create<arith::ConstantOp>(loc, DenseElementsAttr::get(tile, pad));
      }
      b.replaceOpWithNewOp<triton::LoadOp>(
          load, ptr, mask, other, load.getCache(), load.getEvict(),
          load.getIsVolatile(), load.getFlagtreeHintsAttr());
    } else {
      b.replaceOpWithNewOp<triton::StoreOp>(store, ptr, operands[1].front(),
                                            mask, store.getCache(),
                                            store.getEvict());
    }
    return success();
  }
};

LogicalResult expandStoragePointers(triton::FuncOp func) {
  DenseSet<Type> expandable;
  func.walk([&](triton::MakeTensorPtrOp make) {
    if (storageTile(make.getType()))
      expandable.insert(make.getType());
  });
  if (expandable.empty())
    return success();

  // Preserve descriptor ABIs when a block pointer crosses a function boundary.
  for (Type type : func.getFunctionType().getInputs())
    expandable.erase(type);
  func.walk([&](Operation *op) {
    if (isa<triton::MakeTensorPtrOp, triton::AdvanceOp, triton::LoadOp,
            triton::StoreOp, scf::ForOp, scf::IfOp, scf::YieldOp>(op))
      return;
    for (Type type : op->getOperandTypes())
      expandable.erase(type);
    for (Type type : op->getResultTypes())
      expandable.erase(type);
  });
  if (expandable.empty())
    return success();

  auto *ctx = func.getContext();
  TypeConverter converter;
  converter.addConversion([&](Type type, SmallVectorImpl<Type> &fields) {
    if (expandable.contains(type)) {
      auto tile = storageTile(type);
      auto ptr = cast<triton::PointerType>(type);
      fields.push_back(triton::PointerType::get(tile.getElementType(),
                                                ptr.getAddressSpace()));
      fields.append(3 * tile.getRank(),
                    IntegerType::get(type.getContext(), 64));
    } else {
      fields.push_back(type);
    }
    return success();
  });
  RewritePatternSet patterns(ctx);
  ConversionTarget target(*ctx);
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
  scf::populateSCFStructuralTypeConversionsAndLegality(converter, patterns,
                                                       target);
  for (StringRef name : {triton::MakeTensorPtrOp::getOperationName(),
                         triton::AdvanceOp::getOperationName(),
                         triton::LoadOp::getOperationName(),
                         triton::StoreOp::getOperationName()}) {
    patterns.add<ExpandStoragePointer>(converter, name, ctx);
    target.addDynamicallyLegalOp(OperationName(name, ctx), [&](Operation *op) {
      return converter.isLegal(op);
    });
  }
  return applyPartialConversion(func, target, std::move(patterns));
}

// Keep logical value types for arithmetic and calls. Rewrite only the actual
// memory access, preserving byte width, address space, masks and cache flags.
struct LegalizeCastStorage
    : triton::impl::LegalizeCastStorageBase<LegalizeCastStorage> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    for (auto func : module.getOps<triton::FuncOp>())
      if (failed(expandStoragePointers(func)))
        return signalPassFailure();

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
