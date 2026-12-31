// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#include "TritonToHFusion/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"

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

bool hasStorageValueType(Type ty) {
  if (auto tensorTy = dyn_cast<RankedTensorType>(ty))
    return hasIntegerStorage(tensorTy.getElementType());
  return hasIntegerStorage(ty);
}

Type toRawStorageType(Type ty) {
  if (!hasStorageValueType(ty))
    return ty;
  Type elem = getElementTypeOrSelf(ty);
  Type rawElem =
      IntegerType::get(ty.getContext(), elem.getIntOrFloatBitWidth());
  return withElementType(ty, rawElem);
}

TypedAttr bitcastFloatAttrToInt(TypedAttr attr, Type rawTy) {
  if (auto floatAttr = dyn_cast<FloatAttr>(attr))
    return IntegerAttr::get(rawTy, floatAttr.getValue().bitcastToAPInt());
  if (auto denseAttr = dyn_cast<DenseFPElementsAttr>(attr)) {
    auto shapedTy = cast<ShapedType>(rawTy);
    if (denseAttr.isSplat())
      return DenseElementsAttr::get(
          shapedTy,
          ArrayRef<APInt>(denseAttr.getSplatValue<APFloat>().bitcastToAPInt()));
    SmallVector<APInt> values;
    values.reserve(denseAttr.getNumElements());
    for (APFloat v : denseAttr.getValues<APFloat>())
      values.push_back(v.bitcastToAPInt());
    return DenseElementsAttr::get(shapedTy, values);
  }
  return {};
}

RankedTensorType storageTile(Type type) {
  auto ptr = dyn_cast<triton::PointerType>(type);
  auto tile = ptr ? dyn_cast<RankedTensorType>(ptr.getPointeeType())
                  : RankedTensorType{};
  return tile && hasIntegerStorage(tile.getElementType()) ? tile
                                                          : RankedTensorType{};
}

RankedTensorType storageDescTile(Type type) {
  auto desc = dyn_cast<triton::TensorDescType>(type);
  if (!desc)
    return {};
  auto block = desc.getBlockType();
  return block && hasIntegerStorage(block.getElementType())
             ? block
             : RankedTensorType{};
}

// Phase 0: Legalize software-storage tensor descriptors before pointer
// expansion. PAD_NAN descriptors expand to MakeTensorPtrOp + LoadOp(PAD_NAN)
// so Phase 1 materializes the exact bit-level NaN pad; PAD_ZERO descriptors
// rewrite to integer element types for FLIR's descriptor lowering.
struct LegalizeMakeTensorDesc : OpConversionPattern<triton::MakeTensorDescOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::MakeTensorDescOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto rawDescTy = dyn_cast_or_null<triton::TensorDescType>(
        getTypeConverter()->convertType(op.getType()));
    if (!rawDescTy || rawDescTy == op.getType())
      return failure();
    Location loc = op.getLoc();
    auto basePtrTy = cast<triton::PointerType>(adaptor.getBase().getType());
    Type rawElem = rawDescTy.getSignlessBlockType().getElementType();
    auto rawPtrTy =
        triton::PointerType::get(rawElem, basePtrTy.getAddressSpace());
    Value rawBase =
        rewriter.create<triton::BitcastOp>(loc, rawPtrTy, adaptor.getBase());
    rewriter.replaceOpWithNewOp<triton::MakeTensorDescOp>(
        op, rawDescTy, rawBase, adaptor.getShape(), adaptor.getStrides(),
        op.getPaddingAttr());
    return success();
  }
};

struct LegalizeDescriptorLoad : OpConversionPattern<triton::DescriptorLoadOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::DescriptorLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getDesc().getType() == op.getDesc().getType())
      return failure();
    Location loc = op.getLoc();
    Type rawResultTy = toRawStorageType(op.getType());
    Value rawLoad = rewriter.create<triton::DescriptorLoadOp>(
        loc, rawResultTy, adaptor.getDesc(), adaptor.getIndices(),
        op.getCache(), op.getEvict());
    rewriter.replaceOpWithNewOp<triton::BitcastOp>(op, op.getType(), rawLoad);
    return success();
  }
};

struct LegalizeDescriptorStore
    : OpConversionPattern<triton::DescriptorStoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::DescriptorStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getDesc().getType() == op.getDesc().getType())
      return failure();
    Location loc = op.getLoc();
    Type rawSrcTy = toRawStorageType(adaptor.getSrc().getType());
    Value rawSrc =
        rewriter.create<triton::BitcastOp>(loc, rawSrcTy, adaptor.getSrc());
    rewriter.replaceOpWithNewOp<triton::DescriptorStoreOp>(
        op, adaptor.getDesc(), rawSrc, adaptor.getIndices());
    return success();
  }
};

LogicalResult legalizeStorageDescriptors(triton::FuncOp func) {
  auto *ctx = func.getContext();
  IRRewriter rewriter(ctx);

  // Step 0a: Expand PAD_NAN software-storage descriptors into MakeTensorPtrOp
  // + LoadOp(boundaryCheck=all dims, padding=PAD_NAN) so expandStoragePointers
  // emits masked integer loads with exact format-specific NaN payloads.
  SmallVector<triton::MakeTensorDescOp> nanDescs;
  func.walk([&](triton::MakeTensorDescOp make) {
    if (storageDescTile(make.getType()) &&
        make.getPadding() == triton::PaddingOption::PAD_NAN)
      nanDescs.push_back(make);
  });
  for (triton::MakeTensorDescOp make : nanDescs) {
    bool allLoadStore = llvm::all_of(make->getUsers(), [](Operation *user) {
      return isa<triton::DescriptorLoadOp, triton::DescriptorStoreOp>(user);
    });
    if (!allLoadStore)
      continue;
    RankedTensorType blockTy = make.getType().getBlockType();
    unsigned rank = blockTy.getRank();
    SmallVector<int32_t> tensorShape(blockTy.getShape().begin(),
                                     blockTy.getShape().end());
    SmallVector<int32_t> order(rank);
    SmallVector<int32_t> allDims(rank);
    for (unsigned d = 0; d < rank; ++d) {
      order[d] = static_cast<int32_t>(rank - 1 - d);
      allDims[d] = static_cast<int32_t>(d);
    }

    SmallVector<Operation *> users(make->getUsers().begin(),
                                   make->getUsers().end());
    for (Operation *user : users) {
      Location loc = user->getLoc();
      rewriter.setInsertionPoint(user);
      SmallVector<Value> shape64;
      shape64.reserve(rank);
      for (Value dim : make.getShape())
        shape64.push_back(
            rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(), dim));
      if (auto load = dyn_cast<triton::DescriptorLoadOp>(user)) {
        Value ptr = rewriter.create<triton::MakeTensorPtrOp>(
            loc, make.getBase(), shape64, make.getStrides(), load.getIndices(),
            tensorShape, order);
        Value loaded = rewriter.create<triton::LoadOp>(
            loc, ptr, allDims,
            std::optional<triton::PaddingOption>(
                triton::PaddingOption::PAD_NAN),
            load.getCache(), load.getEvict(), /*isVolatile=*/false);
        if (loaded.getType() != load.getType()) {
          auto resShape = cast<RankedTensorType>(load.getType()).getShape();
          loaded = rewriter.create<triton::ReshapeOp>(loc, resShape, loaded,
                                                      /*allow_reorder=*/false);
        }
        rewriter.replaceOp(load, loaded);
      } else if (auto store = dyn_cast<triton::DescriptorStoreOp>(user)) {
        Value ptr = rewriter.create<triton::MakeTensorPtrOp>(
            loc, make.getBase(), shape64, make.getStrides(), store.getIndices(),
            tensorShape, order);
        Value val = store.getSrc();
        if (val.getType() != blockTy)
          val = rewriter.create<triton::ReshapeOp>(loc, blockTy.getShape(), val,
                                                   /*allow_reorder=*/false);
        rewriter.create<triton::StoreOp>(loc, ptr, val, allDims,
                                         triton::CacheModifier::NONE,
                                         triton::EvictionPolicy::NORMAL);
        rewriter.eraseOp(store);
      }
    }
    if (make.use_empty())
      rewriter.eraseOp(make);
  }

  // Step 0b: Rewrite PAD_ZERO software-storage descriptors to integer storage
  // descriptors across loads, stores, and SCF control flow.
  DenseSet<Type> convertible;
  func.walk([&](triton::MakeTensorDescOp make) {
    if (storageDescTile(make.getType()) &&
        make.getPadding() == triton::PaddingOption::PAD_ZERO)
      convertible.insert(make.getType());
  });
  if (convertible.empty())
    return success();

  for (Type type : func.getFunctionType().getInputs())
    convertible.erase(type);
  func.walk([&](Operation *op) {
    // Padding is a producer attribute, not part of TensorDescType. A
    // PAD_NAN producer surviving Step 0a may share its type through SCF.
    if (auto make = dyn_cast<triton::MakeTensorDescOp>(op)) {
      if (make.getPadding() != triton::PaddingOption::PAD_ZERO)
        convertible.erase(make.getType());
      return;
    }
    if (isa<triton::DescriptorLoadOp, triton::DescriptorStoreOp, scf::ForOp,
            scf::IfOp, scf::WhileOp, scf::ConditionOp, scf::YieldOp>(op))
      return;
    for (Type type : op->getOperandTypes())
      convertible.erase(type);
    for (Type type : op->getResultTypes())
      convertible.erase(type);
  });
  if (convertible.empty())
    return success();

  TypeConverter converter;
  converter.addConversion([&](Type type) -> Type {
    if (!convertible.contains(type))
      return type;
    auto block = storageDescTile(type);
    Type rawElem =
        IntegerType::get(ctx, block.getElementType().getIntOrFloatBitWidth());
    return triton::TensorDescType::get(ctx, block.clone(rawElem),
                                       /*isSignedInteger=*/false);
  });
  RewritePatternSet patterns(ctx);
  ConversionTarget target(*ctx);
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
  scf::populateSCFStructuralTypeConversionsAndLegality(converter, patterns,
                                                       target);
  patterns.add<LegalizeMakeTensorDesc, LegalizeDescriptorLoad,
               LegalizeDescriptorStore>(converter, ctx);
  target
      .addDynamicallyLegalOp<triton::MakeTensorDescOp, triton::DescriptorLoadOp,
                             triton::DescriptorStoreOp>(
          [&](Operation *op) { return converter.isLegal(op); });
  return applyPartialConversion(func, target, std::move(patterns));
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
        Type rawElem = b.getIntegerType(elem.getIntOrFloatBitWidth());
        auto rawTile = tile.clone(rawElem);
        Value rawOther = b.create<arith::ConstantOp>(
            loc, DenseElementsAttr::get(rawTile,
                                        ArrayRef<APInt>(pad.bitcastToAPInt())));
        other = b.create<triton::BitcastOp>(loc, tile, rawOther);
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
            triton::StoreOp, scf::ForOp, scf::IfOp, scf::WhileOp,
            scf::ConditionOp, scf::YieldOp>(op))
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

// FLIR cannot bitcast the pointer tensor after int_to_ptr + addptr. Change
// only pointers derived from int_to_ptr, leaving ptr_to_int on arguments alone.
void legalizeStorageIntToPtr(triton::FuncOp func) {
  IRRewriter rewriter(func.getContext());
  SmallVector<Value> worklist;
  func.walk([&](triton::IntToPtrOp op) { worklist.push_back(op.getResult()); });
  SmallVector<arith::SelectOp> selects;
  while (!worklist.empty()) {
    Value ptr = worklist.pop_back_val();
    Type logicalTy = ptr.getType();
    auto ptrTy = cast<triton::PointerType>(getElementTypeOrSelf(logicalTy));
    Type pointee = ptrTy.getPointeeType();
    if (!hasIntegerStorage(pointee))
      continue; // Also skips block pointers and already converted selects.
    auto rawPtrTy = triton::PointerType::get(toRawStorageType(pointee),
                                             ptrTy.getAddressSpace());
    rewriter.modifyOpInPlace(ptr.getDefiningOp(), [&] {
      ptr.setType(withElementType(logicalTy, rawPtrTy));
    });
    if (auto select = ptr.getDefiningOp<arith::SelectOp>())
      selects.push_back(select);

    Value logicalPtr;
    for (OpOperand &use : llvm::make_early_inc_range(ptr.getUses())) {
      Operation *user = use.getOwner();
      if (isa<triton::SplatOp, triton::AddPtrOp, triton::BroadcastOp,
              triton::ExpandDimsOp, triton::ReshapeOp, triton::TransOp,
              arith::SelectOp>(user)) {
        worklist.push_back(user->getResult(0));
        continue;
      }
      if (isa<triton::PtrToIntOp, triton::BitcastOp>(user) ||
          (use.getOperandNumber() == 0 &&
           isa<triton::LoadOp, triton::StoreOp>(user)))
        continue;
      if (!logicalPtr) {
        rewriter.setInsertionPointAfterValue(ptr);
        logicalPtr =
            rewriter.create<triton::BitcastOp>(ptr.getLoc(), logicalTy, ptr);
      }
      rewriter.modifyOpInPlace(user, [&] { use.set(logicalPtr); });
    }
  }

  // Wait for both arms to propagate before casting a remaining logical arm.
  for (arith::SelectOp select : selects) {
    rewriter.setInsertionPoint(select);
    for (OpOperand &arm : select->getOpOperands().drop_front()) {
      if (arm.get().getType() == select.getType())
        continue;
      Value raw = rewriter.create<triton::BitcastOp>(
          select.getLoc(), select.getType(), arm.get());
      rewriter.modifyOpInPlace(select, [&] { arm.set(raw); });
    }
  }
}

// Phase 2 patterns: convert bit-preserving constants, structural ops, bitcasts,
// and SCF control flow carrying software-storage values to raw integer storage.
struct LegalizeStorageConstant : OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type rawTy = getTypeConverter()->convertType(op.getType());
    if (!rawTy || rawTy == op.getType())
      return failure();
    TypedAttr intAttr = bitcastFloatAttrToInt(op.getValue(), rawTy);
    if (!intAttr)
      return failure();
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, rawTy, intAttr);
    return success();
  }
};

struct LegalizeTritonBitcast : OpConversionPattern<triton::BitcastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::BitcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstTy = getTypeConverter()->convertType(op.getType());
    if (!dstTy)
      return failure();
    Value src = adaptor.getSrc();
    if (src.getType() == dstTy) {
      rewriter.replaceOp(op, src);
      return success();
    }
    rewriter.replaceOpWithNewOp<triton::BitcastOp>(op, dstTy, src);
    return success();
  }
};

struct LegalizeArithBitcast : OpConversionPattern<arith::BitcastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::BitcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstTy = getTypeConverter()->convertType(op.getType());
    if (!dstTy)
      return failure();
    Value src = adaptor.getIn();
    if (src.getType() == dstTy) {
      rewriter.replaceOp(op, src);
      return success();
    }
    rewriter.replaceOpWithNewOp<arith::BitcastOp>(op, dstTy, src);
    return success();
  }
};

template <typename Op>
struct LegalizeBitPreservingOp : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> retTypes;
    if (failed(this->getTypeConverter()->convertTypes(op->getResultTypes(),
                                                      retTypes)))
      return failure();
    rewriter.replaceOpWithNewOp<Op>(op, retTypes, adaptor.getOperands(),
                                    op->getAttrs());
    return success();
  }
};

struct LegalizeExtractSlice : OpConversionPattern<tensor::ExtractSliceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tensor::ExtractSliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto rawTy = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getType()));
    if (!rawTy)
      return failure();
    rewriter.replaceOpWithNewOp<tensor::ExtractSliceOp>(
        op, rawTy, adaptor.getSource(), adaptor.getOffsets(),
        adaptor.getSizes(), adaptor.getStrides(), op.getStaticOffsets(),
        op.getStaticSizes(), op.getStaticStrides());
    return success();
  }
};

struct LegalizeInsertSlice : OpConversionPattern<tensor::InsertSliceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tensor::InsertSliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<tensor::InsertSliceOp>(
        op, adaptor.getSource(), adaptor.getDest(), adaptor.getOffsets(),
        adaptor.getSizes(), adaptor.getStrides(), op.getStaticOffsets(),
        op.getStaticSizes(), op.getStaticStrides());
    return success();
  }
};

struct LegalizeTensorExtract : OpConversionPattern<tensor::ExtractOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tensor::ExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<tensor::ExtractOp>(op, adaptor.getTensor(),
                                                   adaptor.getIndices());
    return success();
  }
};

LogicalResult legalizeStorageValues(triton::FuncOp func) {
  IRRewriter rewriter(func.getContext());
  bool hasStorageValue = false;
  func.walk([&](Operation *op) {
    if (op == func.getOperation())
      return;
    // The value converter treats pointers as legal, even when int_to_ptr
    // legalization made an existing storage bitcast redundant.
    if (auto bitcast = dyn_cast<triton::BitcastOp>(op)) {
      Value src = bitcast.getSrc();
      if (auto ptrTy =
              dyn_cast<triton::PointerType>(getElementTypeOrSelf(src))) {
        Type pointee = ptrTy.getPointeeType();
        if (src.getType() == bitcast.getType() &&
            (pointee.isInteger(8) || pointee.isInteger(64))) {
          rewriter.replaceOp(bitcast, src);
        } else if (auto prev = src.getDefiningOp<triton::BitcastOp>();
                   prev && hasIntegerStorage(pointee) &&
                   prev.getSrc().getType() == bitcast.getType()) {
          rewriter.replaceOp(bitcast, prev.getSrc());
          if (prev.use_empty())
            rewriter.eraseOp(prev);
        }
        return;
      }
    }
    for (Type t : op->getOperandTypes())
      if (hasStorageValueType(t))
        hasStorageValue = true;
    for (Type t : op->getResultTypes())
      if (hasStorageValueType(t))
        hasStorageValue = true;
  });
  if (!hasStorageValue)
    return success();

  auto *ctx = func.getContext();
  TypeConverter converter;
  converter.addConversion([](Type type) { return toRawStorageType(type); });
  auto materializeCast = [](OpBuilder &b, Type resultType, ValueRange inputs,
                            Location loc) -> Value {
    if (inputs.size() != 1)
      return {};
    return b.create<UnrealizedConversionCastOp>(loc, resultType, inputs)
        .getResult(0);
  };
  converter.addTargetMaterialization(materializeCast);
  converter.addSourceMaterialization(materializeCast);

  RewritePatternSet patterns(ctx);
  ConversionTarget target(*ctx);
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
  target.addLegalOp<UnrealizedConversionCastOp>();
  scf::populateSCFStructuralTypeConversionsAndLegality(converter, patterns,
                                                       target);

  patterns.add<LegalizeStorageConstant, LegalizeTritonBitcast,
               LegalizeArithBitcast, LegalizeBitPreservingOp<arith::SelectOp>,
               LegalizeBitPreservingOp<triton::TransOp>,
               LegalizeBitPreservingOp<triton::ReshapeOp>,
               LegalizeBitPreservingOp<triton::BroadcastOp>,
               LegalizeBitPreservingOp<triton::ExpandDimsOp>,
               LegalizeBitPreservingOp<triton::SplatOp>,
               LegalizeBitPreservingOp<triton::UnsplatOp>,
               LegalizeBitPreservingOp<triton::CatOp>,
               LegalizeBitPreservingOp<triton::JoinOp>,
               LegalizeBitPreservingOp<triton::SplitOp>,
               LegalizeBitPreservingOp<triton::GatherOp>, LegalizeExtractSlice,
               LegalizeInsertSlice, LegalizeTensorExtract>(converter, ctx);

  target.addDynamicallyLegalOp<arith::ConstantOp>([](arith::ConstantOp op) {
    return !hasStorageValueType(op.getType()) ||
           (!isa<FloatAttr>(op.getValue()) &&
            !isa<DenseFPElementsAttr>(op.getValue()));
  });
  Block *entryBlock = func.empty() ? nullptr : &func.getBody().front();
  target.addDynamicallyLegalOp<triton::BitcastOp>([&](triton::BitcastOp op) {
    if (converter.isLegal(op))
      return true;
    // Keep function-argument boundary bitcasts (e.g., f8E5M2 -> i8) in place
    // so DialectConversion does not hoist a materialization above pointer
    // bitcasts.
    if (auto arg = dyn_cast<BlockArgument>(op.getSrc());
        arg && arg.getOwner() == entryBlock &&
        op.getType() == toRawStorageType(arg.getType()))
      return true;
    return false;
  });
  target.addDynamicallyLegalOp<
      arith::BitcastOp, arith::SelectOp, triton::TransOp, triton::ReshapeOp,
      triton::BroadcastOp, triton::ExpandDimsOp, triton::SplatOp,
      triton::UnsplatOp, triton::CatOp, triton::JoinOp, triton::SplitOp,
      triton::GatherOp, tensor::ExtractSliceOp, tensor::InsertSliceOp,
      tensor::ExtractOp>([&](Operation *op) { return converter.isLegal(op); });

  if (failed(applyPartialConversion(func, target, std::move(patterns))))
    return failure();

  // Replace remaining storage unrealized casts at unconverted boundaries
  // (e.g., function args/returns) with tt.bitcast and cancel inverse pairs.
  SmallVector<UnrealizedConversionCastOp> casts;
  func.walk([&](UnrealizedConversionCastOp castOp) {
    if (castOp.getNumOperands() == 1 && castOp.getNumResults() == 1 &&
        (hasStorageValueType(castOp.getOperand(0).getType()) ||
         hasStorageValueType(castOp.getResult(0).getType())))
      casts.push_back(castOp);
  });
  for (UnrealizedConversionCastOp castOp : casts) {
    Value in = castOp.getOperand(0);
    Type outTy = castOp.getResult(0).getType();
    if (in.getType() == outTy) {
      rewriter.replaceOp(castOp, in);
      continue;
    }
    if (toRawStorageType(in.getType()) != outTy &&
        toRawStorageType(outTy) != in.getType())
      continue;
    if (auto prev = in.getDefiningOp<triton::BitcastOp>();
        prev && prev.getSrc().getType() == outTy) {
      rewriter.replaceOp(castOp, prev.getSrc());
      if (prev.use_empty())
        rewriter.eraseOp(prev);
      continue;
    }
    rewriter.setInsertionPoint(castOp);
    rewriter.replaceOpWithNewOp<triton::BitcastOp>(castOp, outTy, in);
  }
  return success();
}

// Keep logical value types at function boundaries while lowering software
// FP8/FP64 memory, descriptor, constant, structural, and SCF operations to
// width-matched integer storage.
struct LegalizeCastStorage
    : triton::impl::LegalizeCastStorageBase<LegalizeCastStorage> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    for (auto func : module.getOps<triton::FuncOp>()) {
      if (failed(legalizeStorageDescriptors(func)))
        return signalPassFailure();
      if (failed(expandStoragePointers(func)))
        return signalPassFailure();
      legalizeStorageIntToPtr(func);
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
      Type rawTy = withElementType(logicalTy, integer);
      Location loc = op->getLoc();
      rewriter.setInsertionPoint(op);
      Value rawPtr = ptr;
      if (ptrTy.getPointeeType() != integer) {
        auto rawPtrTy =
            triton::PointerType::get(integer, ptrTy.getAddressSpace());
        rawPtr = rewriter.create<triton::BitcastOp>(
            loc, withElementType(ptr.getType(), rawPtrTy), ptr);
      }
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
      if (ptr != rawPtr)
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

    for (auto func : module.getOps<triton::FuncOp>()) {
      if (failed(legalizeStorageValues(func)))
        return signalPassFailure();
    }
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createLegalizeCastStoragePass() {
  return std::make_unique<LegalizeCastStorage>();
}
