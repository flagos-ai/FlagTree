// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#include "evas/Dialect/Kernel/IR/Kernel.h"
#include "evas/Transform/Linalg/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/DenseMap.h"
#include <limits>

namespace mlir::triton::evas {
#define GEN_PASS_DEF_PREPARESDKINPUT
#include "evas/Transform/Linalg/Passes.h.inc"

namespace {
// Match the byte-mask convention already used by comparison lowering. The
// SDK widens tensor i1 regions' arguments but leaves arithmetic results i1.
// Casts at this boundary are representation bridges, resolved by its i1->i8
// type conversion; boolean values remain exactly 0/1.
template <typename Op>
void preserveBooleanOp(ModuleOp module, IRRewriter &rewriter) {
  SmallVector<Op> operations;
  module.walk([&](Op op) {
    if (op->getNumResults() != 1)
      return;
    auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (type && type.hasStaticShape() && type.getElementType().isInteger(1))
      operations.push_back(op);
  });
  for (auto op : operations) {
    rewriter.setInsertionPoint(op);
    auto type = cast<RankedTensorType>(op->getResult(0).getType());
    auto byteType = type.clone(rewriter.getI8Type());
    SmallVector<Value> inputs;
    auto linalgOp = cast<linalg::LinalgOp>(op.getOperation());
    for (OpOperand *operand : linalgOp.getDpsInputOperands()) {
      Value value = operand->get();
      auto inputType = dyn_cast<RankedTensorType>(value.getType());
      if (inputType && inputType.getElementType().isInteger(1))
        value = UnrealizedConversionCastOp::create(
                    rewriter, op.getLoc(),
                    inputType.clone(rewriter.getI8Type()), value)
                    ->getResult(0);
      inputs.push_back(value);
    }
    Value init = tensor::EmptyOp::create(
        rewriter, op.getLoc(), byteType.getShape(), byteType.getElementType());
    Value result = Op::create(rewriter, op.getLoc(), TypeRange{byteType},
                              inputs, ValueRange{init})
                       ->getResult(0);
    result =
        UnrealizedConversionCastOp::create(rewriter, op.getLoc(), type, result)
            ->getResult(0);
    rewriter.replaceOp(op, result);
  }
}

// Match the SDK's i64->i32 and i1->i8 tensor type conversions on kernel.where.
// The SDK's ev-rewrite-data-type rewrites kernel.where's outer tensor types
// and block arguments from i1/i64 to i8/i32, but only visits scalar ops inside
// linalg.* regions—leaving arith.select/linalg.yield inside kernel.where with
// mismatched types. Bridging 64-bit integer kernel.where at the SDK boundary
// through i8/i32 (and widening i1 conditions on other wide payloads such as
// f64) lets ev-rewrite-data-type leave the op untouched and cancel the bridge
// casts against adjacent converted ops.
void preserveWideWhere(ModuleOp module, IRRewriter &rewriter) {
  SmallVector<kernel::WhereOp> operations;
  module.walk([&](kernel::WhereOp op) {
    if (op->getNumResults() != 1)
      return;
    auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!type || !type.hasStaticShape())
      return;
    Type elem = type.getElementType();
    if (!elem.isIntOrFloat() || elem.getIntOrFloatBitWidth() <= 32)
      return;
    if (auto integer = dyn_cast<IntegerType>(elem);
        integer && integer.getWidth() == 64) {
      operations.push_back(op);
      return;
    }
    auto linalgOp = cast<linalg::LinalgOp>(op.getOperation());
    Value cond = linalgOp.getDpsInputOperands()[0]->get();
    if (auto condTensor = dyn_cast<RankedTensorType>(cond.getType());
        condTensor && condTensor.getElementType().isInteger(1))
      operations.push_back(op);
  });
  for (auto op : operations) {
    rewriter.setInsertionPoint(op);
    Location loc = op.getLoc();
    auto type = cast<RankedTensorType>(op->getResult(0).getType());
    auto intElem = dyn_cast<IntegerType>(type.getElementType());
    bool narrowI64 = intElem && intElem.getWidth() == 64;
    RankedTensorType targetType =
        narrowI64 ? type.clone(rewriter.getI32Type()) : type;
    auto linalgOp = cast<linalg::LinalgOp>(op.getOperation());
    SmallVector<Value> inputs;
    inputs.reserve(3);
    for (auto [idx, operand] :
         llvm::enumerate(linalgOp.getDpsInputOperands())) {
      Value value = operand->get();
      if (idx == 0) {
        if (auto condTensor = dyn_cast<RankedTensorType>(value.getType())) {
          if (auto elem = dyn_cast<IntegerType>(condTensor.getElementType())) {
            if (elem.getWidth() == 1)
              value = UnrealizedConversionCastOp::create(
                          rewriter, loc, condTensor.clone(rewriter.getI8Type()),
                          value)
                          ->getResult(0);
            else if (elem.getWidth() == 64)
              value = UnrealizedConversionCastOp::create(
                          rewriter, loc,
                          condTensor.clone(rewriter.getI32Type()), value)
                          ->getResult(0);
          }
        } else if (value.getType().isInteger(1)) {
          value = arith::ExtUIOp::create(rewriter, loc, rewriter.getI8Type(),
                                         value);
        }
      } else if (narrowI64) {
        if (auto inputTensor = dyn_cast<RankedTensorType>(value.getType())) {
          if (auto elem = dyn_cast<IntegerType>(inputTensor.getElementType());
              elem && elem.getWidth() == 64) {
            value = UnrealizedConversionCastOp::create(
                        rewriter, loc, inputTensor.clone(rewriter.getI32Type()),
                        value)
                        ->getResult(0);
          }
        } else if (auto elem = dyn_cast<IntegerType>(value.getType());
                   elem && elem.getWidth() == 64) {
          if (!elem.isSignless())
            value = UnrealizedConversionCastOp::create(
                        rewriter, loc, rewriter.getI64Type(), value)
                        ->getResult(0);
          value = arith::TruncIOp::create(rewriter, loc, rewriter.getI32Type(),
                                          value);
        }
      }
      inputs.push_back(value);
    }
    Value oldInit = linalgOp.getDpsInits()[0];
    Value init = narrowI64 ? Value(bufferization::AllocTensorOp::create(
                                 rewriter, loc, targetType, ValueRange{}))
                           : oldInit;
    Value result = kernel::WhereOp::create(rewriter, loc, TypeRange{targetType},
                                           inputs, ValueRange{init})
                       ->getResult(0);
    if (narrowI64)
      result = UnrealizedConversionCastOp::create(rewriter, loc, type, result)
                   ->getResult(0);
    rewriter.replaceOp(op, result);
    if (narrowI64) {
      if (Operation *initDef = oldInit.getDefiningOp();
          initDef && initDef->use_empty()) {
        auto alloc = dyn_cast<bufferization::AllocTensorOp>(initDef);
        if (isa<tensor::EmptyOp>(initDef) || (alloc && !alloc.getCopy()))
          rewriter.eraseOp(initDef);
      }
    }
  }
}

// Match the SDK's i64->i32 conversion on integer kernel.* ops whose regions
// are skipped by ev-rewrite-data-type (which only visits linalg.* regions).
// Wrapping operands/results with unrealized_conversion_cast keeps the op's
// scalar region valid in i32 and lets ev-rewrite-data-type cancel the bridge
// casts against adjacent converted ops.
template <typename Op>
void preserveWideIntegerOp(ModuleOp module, IRRewriter &rewriter) {
  SmallVector<Op> operations;
  module.walk([&](Op op) {
    if (op->getNumResults() != 1)
      return;
    auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!type || !type.hasStaticShape())
      return;
    auto integer = dyn_cast<IntegerType>(type.getElementType());
    if (integer && integer.getWidth() == 64)
      operations.push_back(op);
  });
  for (auto op : operations) {
    rewriter.setInsertionPoint(op);
    Location loc = op.getLoc();
    auto type = cast<RankedTensorType>(op->getResult(0).getType());
    auto wordType = type.clone(rewriter.getI32Type());
    auto linalgOp = cast<linalg::LinalgOp>(op.getOperation());
    SmallVector<Value> inputs;
    for (OpOperand *operand : linalgOp.getDpsInputOperands()) {
      Value value = operand->get();
      if (auto inputTensor = dyn_cast<RankedTensorType>(value.getType())) {
        if (auto elem = dyn_cast<IntegerType>(inputTensor.getElementType());
            elem && elem.getWidth() == 64) {
          value = UnrealizedConversionCastOp::create(
                      rewriter, loc, inputTensor.clone(rewriter.getI32Type()),
                      value)
                      ->getResult(0);
        }
      } else if (auto elem = dyn_cast<IntegerType>(value.getType());
                 elem && elem.getWidth() == 64) {
        if (!elem.isSignless())
          value = UnrealizedConversionCastOp::create(
                      rewriter, loc, rewriter.getI64Type(), value)
                      ->getResult(0);
        value = arith::TruncIOp::create(rewriter, loc, rewriter.getI32Type(),
                                        value);
      }
      inputs.push_back(value);
    }
    Value oldInit = linalgOp.getDpsInits()[0];
    Value init = bufferization::AllocTensorOp::create(rewriter, loc, wordType,
                                                      ValueRange{});
    Value result =
        Op::create(rewriter, loc, TypeRange{wordType}, inputs, ValueRange{init})
            ->getResult(0);
    result = UnrealizedConversionCastOp::create(rewriter, loc, type, result)
                 ->getResult(0);
    rewriter.replaceOp(op, result);
    if (Operation *initDef = oldInit.getDefiningOp();
        initDef && initDef->use_empty()) {
      auto alloc = dyn_cast<bufferization::AllocTensorOp>(initDef);
      if (isa<tensor::EmptyOp>(initDef) || (alloc && !alloc.getCopy()))
        rewriter.eraseOp(initDef);
    }
  }
}

// Fail closed on 64-bit integer <-> non-integer (e.g. f64) bitcasts: the SDK's
// ev-rewrite-data-type narrows i64 tensors to i32 while keeping f64 at 64 bits,
// which violates bitcast equal-width invariants.
LogicalResult rejectUnsupportedWideBitcast(ModuleOp module) {
  auto result = module.walk([](kernel::BitcastOp op) {
    if (op->getNumResults() != 1)
      return WalkResult::advance();
    auto srcType = dyn_cast<RankedTensorType>(op.getInputs()[0].getType());
    auto dstType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!srcType || !dstType)
      return WalkResult::advance();
    auto isI64 = [](Type t) {
      auto integer = dyn_cast<IntegerType>(t);
      return integer && integer.getWidth() == 64;
    };
    if (isI64(srcType.getElementType()) != isI64(dstType.getElementType())) {
      op.emitOpError("EVAS SDK cannot lower 64-bit integer bitcast to/from a "
                     "non-integer 64-bit type because ev-rewrite-data-type "
                     "narrows i64 tensors to i32");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return result.wasInterrupted() ? failure() : success();
}

// The EVAS SDK drops the stride of rank-one dynamic DMA descriptors. A
// [length, 1] view keeps that stride as the DMA row pitch, without changing
// addresses, the active length, or the allocation containing the data.
bool canExpandView(Value value) {
  auto type = dyn_cast<MemRefType>(value.getType());
  if (!type || type.getRank() != 1)
    return false;
  if (value.getDefiningOp<memref::ReinterpretCastOp>())
    return true;
  if (auto sub = value.getDefiningOp<memref::SubViewOp>())
    return canExpandView(sub.getSource());
  return value.getDefiningOp<memref::AllocOp>() && type.hasStaticShape() &&
         type.getLayout().isIdentity();
}

Value expandView(IRRewriter &rewriter, Location loc, Value value) {
  auto type = cast<MemRefType>(value.getType());
  auto one = rewriter.getIndexAttr(1), zero = rewriter.getIndexAttr(0);
  if (auto sub = value.getDefiningOp<memref::SubViewOp>()) {
    Value source = expandView(rewriter, loc, sub.getSource());
    return memref::SubViewOp::create(
        rewriter, loc, source,
        SmallVector<OpFoldResult>{sub.getMixedOffsets()[0], zero},
        SmallVector<OpFoldResult>{sub.getMixedSizes()[0], one},
        SmallVector<OpFoldResult>{sub.getMixedStrides()[0], one});
  }
  SmallVector<int64_t> strides;
  int64_t offset;
  (void)type.getStridesAndOffset(strides, offset);
  auto expandedType = MemRefType::get(
      {type.getDimSize(0), 1}, type.getElementType(),
      StridedLayoutAttr::get(rewriter.getContext(), offset, {strides[0], 1}),
      type.getMemorySpace());
  if (auto view = value.getDefiningOp<memref::ReinterpretCastOp>())
    return memref::ReinterpretCastOp::create(
        rewriter, loc, expandedType, view.getSource(),
        view.getMixedOffsets()[0],
        SmallVector<OpFoldResult>{view.getMixedSizes()[0], one},
        SmallVector<OpFoldResult>{view.getMixedStrides()[0], one});
  return memref::ReinterpretCastOp::create(
      rewriter, loc, expandedType, value, zero,
      SmallVector<OpFoldResult>{rewriter.getIndexAttr(type.getDimSize(0)), one},
      SmallVector<OpFoldResult>{one, one});
}

bool needsRowPitch(Value value) {
  auto type = dyn_cast<MemRefType>(value.getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  return type && type.getRank() == 1 &&
         succeeded(type.getStridesAndOffset(strides, offset)) &&
         strides[0] != 1;
}

bool canExpandTensor(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || type.getRank() != 1)
    return false;
  if (type.hasStaticShape())
    return true;
  auto slice = value.getDefiningOp<tensor::ExtractSliceOp>();
  return slice && slice.getSourceType().getRank() == 1 &&
         slice.getSourceType().hasStaticShape();
}

Value expandTensor(IRRewriter &rewriter, Location loc, Value value) {
  auto type = cast<RankedTensorType>(value.getType());
  if (type.hasStaticShape())
    return tensor::ExpandShapeOp::create(
        rewriter, loc,
        RankedTensorType::get({type.getDimSize(0), 1}, type.getElementType()),
        value, ArrayRef<ReassociationIndices>{{0, 1}});
  // Expand the static tile before taking its dynamic prefix. The SDK cannot
  // lower a memref.expand_shape whose output itself has dynamic dimensions.
  auto slice = value.getDefiningOp<tensor::ExtractSliceOp>();
  Value source = expandTensor(rewriter, loc, slice.getSource());
  auto zero = rewriter.getIndexAttr(0), one = rewriter.getIndexAttr(1);
  return tensor::ExtractSliceOp::create(
      rewriter, loc,
      RankedTensorType::get({type.getDimSize(0), 1}, type.getElementType()),
      source, SmallVector<OpFoldResult>{slice.getMixedOffsets()[0], zero},
      SmallVector<OpFoldResult>{slice.getMixedSizes()[0], one},
      SmallVector<OpFoldResult>{slice.getMixedStrides()[0], one});
}

// Fail closed when a rank-1 non-unit strided transfer cannot be expanded into
// a 2D [len, 1] DMA view: silently skipping would let the EVAS SDK drop the
// stride and read/write contiguous memory instead.
LogicalResult preserveRowPitches(ModuleOp module, IRRewriter &rewriter) {
  SmallVector<memref::CopyOp> copies;
  module.walk([&](memref::CopyOp op) { copies.push_back(op); });
  for (auto op : copies) {
    if (!needsRowPitch(op.getSource()) && !needsRowPitch(op.getTarget()))
      continue;
    if (!canExpandView(op.getSource()) || !canExpandView(op.getTarget()))
      return op.emitOpError(
          "cannot preserve rank-1 non-unit stride for SDK DMA transfer");
    rewriter.setInsertionPoint(op);
    auto source = expandView(rewriter, op.getLoc(), op.getSource());
    auto target = expandView(rewriter, op.getLoc(), op.getTarget());
    memref::CopyOp::create(rewriter, op.getLoc(), source, target);
    rewriter.eraseOp(op);
  }
  SmallVector<bufferization::MaterializeInDestinationOp> stores;
  module.walk([&](bufferization::MaterializeInDestinationOp op) {
    stores.push_back(op);
  });
  for (auto op : stores) {
    if (!needsRowPitch(op.getDest()))
      continue;
    if (!canExpandView(op.getDest()) || !canExpandTensor(op.getSource()))
      return op.emitOpError(
          "cannot preserve rank-1 non-unit stride for SDK store transfer");
    rewriter.setInsertionPoint(op);
    Value source = expandTensor(rewriter, op.getLoc(), op.getSource());
    Value target = expandView(rewriter, op.getLoc(), op.getDest());
    bufferization::MaterializeInDestinationOp::create(
        rewriter, op.getLoc(), TypeRange{}, source, target,
        op.getRestrictAttr(), op.getWritableAttr());
    rewriter.eraseOp(op);
  }
  return success();
}

// SDK scalar conversion widens a Kernel region's i1 argument to i8 without
// updating arith.select. Encode the same select as a bit mask. Bitcasts keep
// NaNs, signed zero and integer bits intact; no floating arithmetic is used.
void preserveWherePayloads(ModuleOp module, IRRewriter &rewriter) {
  SmallVector<arith::SelectOp> selects;
  module.walk([&](arith::SelectOp op) {
    if (op->getParentOfType<kernel::WhereOp>())
      selects.push_back(op);
  });
  for (auto op : selects) {
    Type type = op.getType();
    if (!type.isIntOrFloat() || !op.getCondition().getType().isInteger(1) ||
        type.getIntOrFloatBitWidth() <= 1 || type.getIntOrFloatBitWidth() > 32)
      continue;
    rewriter.setInsertionPoint(op);
    auto loc = op.getLoc();
    Type nativeBits = rewriter.getIntegerType(type.getIntOrFloatBitWidth());
    Type bits = rewriter.getI32Type();
    Value flag = arith::ExtUIOp::create(rewriter, loc, bits, op.getCondition());
    Value zero =
        arith::ConstantOp::create(rewriter, loc, rewriter.getZeroAttr(bits));
    Value ones = arith::ConstantOp::create(rewriter, loc,
                                           rewriter.getIntegerAttr(bits, -1));
    Value mask = arith::SubIOp::create(rewriter, loc, zero, flag);
    Value inverse = arith::XOrIOp::create(rewriter, loc, mask, ones);
    Value yes = op.getTrueValue(), no = op.getFalseValue();
    if (isa<FloatType>(type)) {
      yes = arith::BitcastOp::create(rewriter, loc, nativeBits, yes);
      no = arith::BitcastOp::create(rewriter, loc, nativeBits, no);
    } else if (type != nativeBits) {
      yes = UnrealizedConversionCastOp::create(rewriter, loc, nativeBits, yes)
                ->getResult(0);
      no = UnrealizedConversionCastOp::create(rewriter, loc, nativeBits, no)
               ->getResult(0);
    }
    if (nativeBits != bits) {
      yes = arith::ExtUIOp::create(rewriter, loc, bits, yes);
      no = arith::ExtUIOp::create(rewriter, loc, bits, no);
    }
    yes = arith::AndIOp::create(rewriter, loc, yes, mask);
    no = arith::AndIOp::create(rewriter, loc, no, inverse);
    Value result = arith::OrIOp::create(rewriter, loc, yes, no);
    if (nativeBits != bits)
      result = arith::TruncIOp::create(rewriter, loc, nativeBits, result);
    if (isa<FloatType>(type))
      result = arith::BitcastOp::create(rewriter, loc, type, result);
    else if (type != nativeBits)
      result = UnrealizedConversionCastOp::create(rewriter, loc, type, result)
                   ->getResult(0);
    rewriter.replaceOp(op, result);
  }
}

// The SDK cannot return MM memrefs from scf.if after tensor bufferization.
// Give static tensor results a private destination outside the branch instead,
// while leaving non-tensor results yielded directly by the branch.
void materializeBranchResults(ModuleOp module, IRRewriter &rewriter) {
  auto isStaticTensor = [](Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    return tensor && tensor.hasStaticShape();
  };
  SmallVector<scf::IfOp> branches;
  module.walk([&](scf::IfOp op) {
    if (op.getNumResults() && llvm::any_of(op.getResultTypes(), isStaticTensor))
      branches.push_back(op);
  });
  for (auto op : branches) {
    rewriter.setInsertionPoint(op);
    SmallVector<Value> destinations(op.getNumResults());
    SmallVector<Type> remainingTypes;
    for (auto [idx, result] : llvm::enumerate(op.getResultTypes())) {
      if (auto tensor = dyn_cast<RankedTensorType>(result);
          tensor && tensor.hasStaticShape()) {
        destinations[idx] = memref::AllocOp::create(
            rewriter, op.getLoc(),
            MemRefType::get(tensor.getShape(), tensor.getElementType()));
      } else {
        remainingTypes.push_back(result);
      }
    }
    auto replacement = scf::IfOp::create(rewriter, op.getLoc(), remainingTypes,
                                         op.getCondition(), true);
    for (auto [source, target] :
         llvm::zip(op->getRegions(), replacement->getRegions())) {
      Block &block = source.front(), &newBlock = target.front();
      // scf.if with empty results pre-populates an implicit scf.yield, whereas
      // scf.if with non-empty results creates empty blocks; normalize both so
      // we always append one explicit scf.yield for the kept scalar results.
      if (!newBlock.empty() &&
          newBlock.back().hasTrait<OpTrait::IsTerminator>())
        rewriter.eraseOp(&newBlock.back());
      IRMapping mapping;
      rewriter.setInsertionPointToEnd(&newBlock);
      for (Operation &nested : block.without_terminator())
        rewriter.clone(nested, mapping);
      SmallVector<Value> keptYields;
      for (auto [idx, value] :
           llvm::enumerate(block.getTerminator()->getOperands())) {
        Value mapped = mapping.lookupOrDefault(value);
        if (destinations[idx]) {
          bufferization::MaterializeInDestinationOp::create(
              rewriter, op.getLoc(), TypeRange{}, mapped, destinations[idx],
              UnitAttr{}, rewriter.getUnitAttr());
        } else {
          keptYields.push_back(mapped);
        }
      }
      scf::YieldOp::create(rewriter, op.getLoc(), keptYields);
    }
    rewriter.setInsertionPointAfter(replacement);
    SmallVector<Value> values;
    values.reserve(op.getNumResults());
    unsigned nextKept = 0;
    for (auto [idx, type] : llvm::enumerate(op.getResultTypes())) {
      if (destinations[idx])
        values.push_back(bufferization::ToTensorOp::create(
            rewriter, op.getLoc(), type, destinations[idx], true, true));
      else
        values.push_back(replacement.getResult(nextKept++));
    }
    rewriter.replaceOp(op, values);
  }
}

// Mirror materializeBranchResults for scf.while: the SDK's ev-rewrite-data-type
// rewrites scf.condition's i1 condition to i8 whenever it carries a tensor
// operand (making isScalarOp false), and SDK bufferization cannot return MM
// memrefs from scf.while. Stage static tensor loop-carried values in explicit
// memref.alloc buffers outside the loop so scf.while carries only scalars.
void materializeWhileTensorArgs(ModuleOp module, IRRewriter &rewriter) {
  auto isStaticTensor = [](Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    return tensor && tensor.hasStaticShape();
  };
  SmallVector<scf::WhileOp> loops;
  module.walk([&](scf::WhileOp op) {
    if (op.getBefore().getBlocks().size() != 1 ||
        op.getAfter().getBlocks().size() != 1)
      return;
    if (llvm::any_of(op.getInits().getTypes(), isStaticTensor) ||
        llvm::any_of(op.getResultTypes(), isStaticTensor))
      loops.push_back(op);
  });
  for (auto op : loops) {
    Block *oldBefore = op.getBeforeBody();
    Block *oldAfter = op.getAfterBody();
    auto oldCond = dyn_cast<scf::ConditionOp>(oldBefore->getTerminator());
    auto oldYield = dyn_cast<scf::YieldOp>(oldAfter->getTerminator());
    if (!oldCond || !oldYield)
      continue;

    Location loc = op.getLoc();
    rewriter.setInsertionPoint(op);

    SmallVector<Value> beforeBufs(op.getInits().size());
    SmallVector<Value> keptInits;
    SmallVector<Type> keptBeforeTypes;
    for (auto [i, init] : llvm::enumerate(op.getInits())) {
      if (auto tensor = dyn_cast<RankedTensorType>(init.getType());
          tensor && tensor.hasStaticShape()) {
        Value buf = memref::AllocOp::create(
            rewriter, loc,
            MemRefType::get(tensor.getShape(), tensor.getElementType()));
        bufferization::MaterializeInDestinationOp::create(
            rewriter, loc, TypeRange{}, init, buf, UnitAttr{},
            rewriter.getUnitAttr());
        beforeBufs[i] = buf;
      } else {
        keptInits.push_back(init);
        keptBeforeTypes.push_back(init.getType());
      }
    }

    SmallVector<Value> afterBufs(oldCond.getArgs().size());
    SmallVector<bool> afterReusesBeforeBuf(oldCond.getArgs().size(), false);
    SmallVector<Type> keptResultTypes;
    for (auto [j, condArg] : llvm::enumerate(oldCond.getArgs())) {
      if (auto tensor = dyn_cast<RankedTensorType>(condArg.getType());
          tensor && tensor.hasStaticShape()) {
        if (auto blockArg = dyn_cast<BlockArgument>(condArg);
            blockArg && blockArg.getOwner() == oldBefore &&
            beforeBufs[blockArg.getArgNumber()]) {
          afterBufs[j] = beforeBufs[blockArg.getArgNumber()];
          afterReusesBeforeBuf[j] = true;
        } else {
          afterBufs[j] = memref::AllocOp::create(
              rewriter, loc,
              MemRefType::get(tensor.getShape(), tensor.getElementType()));
        }
      } else {
        keptResultTypes.push_back(condArg.getType());
      }
    }

    auto replacement =
        scf::WhileOp::create(rewriter, loc, keptResultTypes, keptInits);

    SmallVector<Location> beforeLocs(keptBeforeTypes.size(), loc);
    Block *newBefore = rewriter.createBlock(&replacement.getBefore(), {},
                                            keptBeforeTypes, beforeLocs);
    rewriter.setInsertionPointToStart(newBefore);
    IRMapping beforeMap;
    SmallVector<Value> beforeLoads;
    unsigned nextBefore = 0;
    for (auto [i, oldArg] : llvm::enumerate(oldBefore->getArguments())) {
      if (beforeBufs[i]) {
        Value loaded = bufferization::ToTensorOp::create(
            rewriter, loc, oldArg.getType(), beforeBufs[i], /*restrict=*/true,
            /*writable=*/false);
        beforeMap.map(oldArg, loaded);
        beforeLoads.push_back(loaded);
      } else {
        beforeMap.map(oldArg, newBefore->getArgument(nextBefore++));
      }
    }
    for (Operation &nested : oldBefore->without_terminator())
      rewriter.clone(nested, beforeMap);
    SmallVector<Value> keptCondArgs;
    for (auto [j, condArg] : llvm::enumerate(oldCond.getArgs())) {
      Value mapped = beforeMap.lookupOrDefault(condArg);
      if (afterBufs[j]) {
        if (!afterReusesBeforeBuf[j])
          bufferization::MaterializeInDestinationOp::create(
              rewriter, loc, TypeRange{}, mapped, afterBufs[j], UnitAttr{},
              rewriter.getUnitAttr());
      } else {
        keptCondArgs.push_back(mapped);
      }
    }
    scf::ConditionOp::create(rewriter, loc,
                             beforeMap.lookupOrDefault(oldCond.getCondition()),
                             keptCondArgs);
    for (Value loaded : beforeLoads)
      if (loaded.use_empty())
        rewriter.eraseOp(loaded.getDefiningOp());

    SmallVector<Location> afterLocs(keptResultTypes.size(), loc);
    Block *newAfter = rewriter.createBlock(&replacement.getAfter(), {},
                                           keptResultTypes, afterLocs);
    rewriter.setInsertionPointToStart(newAfter);
    IRMapping afterMap;
    unsigned nextAfter = 0;
    for (auto [j, oldArg] : llvm::enumerate(oldAfter->getArguments())) {
      if (afterBufs[j]) {
        Value loaded = bufferization::ToTensorOp::create(
            rewriter, loc, oldArg.getType(), afterBufs[j], /*restrict=*/true,
            /*writable=*/false);
        afterMap.map(oldArg, loaded);
      } else {
        afterMap.map(oldArg, newAfter->getArgument(nextAfter++));
      }
    }
    for (Operation &nested : oldAfter->without_terminator())
      rewriter.clone(nested, afterMap);
    SmallVector<Value> keptYields;
    for (auto [i, yieldVal] : llvm::enumerate(oldYield.getOperands())) {
      Value mapped = afterMap.lookupOrDefault(yieldVal);
      if (beforeBufs[i]) {
        bufferization::MaterializeInDestinationOp::create(
            rewriter, loc, TypeRange{}, mapped, beforeBufs[i], UnitAttr{},
            rewriter.getUnitAttr());
      } else {
        keptYields.push_back(mapped);
      }
    }
    scf::YieldOp::create(rewriter, loc, keptYields);

    rewriter.setInsertionPointAfter(replacement);
    SmallVector<Value> results;
    results.reserve(op.getNumResults());
    unsigned nextKept = 0;
    for (auto [j, type] : llvm::enumerate(op.getResultTypes())) {
      if (afterBufs[j])
        results.push_back(bufferization::ToTensorOp::create(
            rewriter, loc, type, afterBufs[j], /*restrict=*/true,
            /*writable=*/true));
      else
        results.push_back(replacement.getResult(nextKept++));
    }
    rewriter.replaceOp(op, results);
  }
}

// Materialize complete 64-lane K groups for the SDK's 16-bit 2D matrix modes
// (static linalg.matmul; 3D linalg.batch_matmul is outside this transform).
// Native FP16 K32 controls can return NaNs for finite inputs after a NaN
// matrix operation. Keep the logical inputs, accumulator and outer loop;
// initialize both added operand tails rather than relying on implicit lanes.
void preserveHalfMatmulPadding(ModuleOp module, IRRewriter &rewriter) {
  SmallVector<linalg::MatmulOp> operations;
  module.walk([&](linalg::MatmulOp op) { operations.push_back(op); });
  for (auto op : operations) {
    Value lhs = op->getOperand(0), rhs = op->getOperand(1);
    auto left = dyn_cast<RankedTensorType>(lhs.getType());
    auto right = dyn_cast<RankedTensorType>(rhs.getType());
    if (!left || !right || !left.hasStaticShape() || !right.hasStaticShape() ||
        left.getRank() != 2 || right.getRank() != 2 || left.getEncoding() ||
        right.getEncoding() || left.getElementType() != right.getElementType())
      continue;
    Type element = left.getElementType();
    if (!element.isF16() && !element.isBF16())
      continue;
    int64_t k = left.getDimSize(1);
    if (left.getDimSize(0) <= 0 || right.getDimSize(1) <= 0 || k <= 0 ||
        k != right.getDimSize(0) || k % 64 == 0 ||
        k > std::numeric_limits<int64_t>::max() - 63)
      continue;
    int64_t paddedK = k + (64 - k % 64);
    rewriter.setInsertionPoint(op);
    auto loc = op.getLoc();
    llvm::DenseMap<Type, Value> zeroConstants;
    SmallVector<kernel::CastOp, 2> replacedCasts;
    auto padStorage = [&](Value input, RankedTensorType type,
                          unsigned axis) -> Value {
      SmallVector<int64_t> shape(type.getShape());
      shape[axis] = paddedK;
      Type dataElement = type.getElementType();
      auto paddedType = RankedTensorType::get(shape, dataElement);
      Value &zero = zeroConstants[dataElement];
      if (!zero)
        zero = arith::ConstantOp::create(rewriter, loc,
                                         rewriter.getZeroAttr(dataElement));
      Value allocated = bufferization::AllocTensorOp::create(
          rewriter, loc, paddedType, ValueRange{});
      Value filled = linalg::FillOp::create(rewriter, loc, ValueRange{zero},
                                            ValueRange{allocated})
                         ->getResult(0);
      SmallVector<OpFoldResult> offsets(2, rewriter.getIndexAttr(0));
      SmallVector<OpFoldResult> strides(2, rewriter.getIndexAttr(1)), sizes;
      for (int64_t size : type.getShape())
        sizes.push_back(rewriter.getIndexAttr(size));
      return tensor::InsertSliceOp::create(rewriter, loc, input, filled,
                                           offsets, sizes, strides);
    };
    auto pad = [&](Value input, RankedTensorType type, unsigned axis) -> Value {
      // The SDK folds a narrowing cast into the strided slice copy and
      // loses FP16 values. Pad FP32 first, then cast the contiguous result.
      // Conversion of the added zero tail is exact; retain the rounding mode.
      if (auto castOp = input.getDefiningOp<kernel::CastOp>()) {
        Value source = castOp.getInput();
        auto sourceType = dyn_cast<RankedTensorType>(source.getType());
        if (sourceType && sourceType.hasStaticShape() &&
            !sourceType.getEncoding() && sourceType.getElementType().isF32() &&
            sourceType.getShape() == type.getShape()) {
          Value paddedSource = padStorage(source, sourceType, axis);
          auto paddedSourceType =
              cast<RankedTensorType>(paddedSource.getType());
          auto paddedType = RankedTensorType::get(paddedSourceType.getShape(),
                                                  type.getElementType());
          Value destination = bufferization::AllocTensorOp::create(
              rewriter, loc, paddedType, ValueRange{});
          auto converted = kernel::CastOp::create(
              rewriter, loc, TypeRange{paddedType}, paddedSource, destination,
              castOp.getRoundingModeAttr());
          if (!llvm::is_contained(replacedCasts, castOp))
            replacedCasts.push_back(castOp);
          return converted->getResult(0);
        }
      }
      return padStorage(input, type, axis);
    };
    Value paddedLhs = pad(lhs, left, 1), paddedRhs = pad(rhs, right, 0);
    rewriter.modifyOpInPlace(op, [&] {
      op->setOperand(0, paddedLhs);
      op->setOperand(1, paddedRhs);
    });
    for (kernel::CastOp castOp : replacedCasts) {
      if (!castOp->use_empty())
        continue;
      Value deadOut = castOp.getOutput();
      rewriter.eraseOp(castOp);
      if (Operation *outDef = deadOut.getDefiningOp();
          outDef && outDef->use_empty()) {
        auto alloc = dyn_cast<bufferization::AllocTensorOp>(outDef);
        if (isa<tensor::EmptyOp>(outDef) || (alloc && !alloc.getCopy()))
          rewriter.eraseOp(outDef);
      }
    }
  }
}

struct PrepareSDKInputPass : impl::PrepareSDKInputBase<PrepareSDKInputPass> {
  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    preserveHalfMatmulPadding(getOperation(), rewriter);
    preserveBooleanOp<kernel::BitwiseAndOp>(getOperation(), rewriter);
    preserveBooleanOp<kernel::BitwiseOrOp>(getOperation(), rewriter);
    preserveBooleanOp<kernel::BitwiseXorOp>(getOperation(), rewriter);
    preserveBooleanOp<kernel::LogicalOrOp>(getOperation(), rewriter);
    preserveBooleanOp<kernel::WhereOp>(getOperation(), rewriter);
    if (failed(rejectUnsupportedWideBitcast(getOperation())))
      return signalPassFailure();
    preserveWideWhere(getOperation(), rewriter);
    preserveWideIntegerOp<kernel::BitwiseAndOp>(getOperation(), rewriter);
    preserveWideIntegerOp<kernel::BitwiseOrOp>(getOperation(), rewriter);
    preserveWideIntegerOp<kernel::BitwiseXorOp>(getOperation(), rewriter);
    preserveWideIntegerOp<kernel::LogicalOrOp>(getOperation(), rewriter);
    preserveWideIntegerOp<kernel::ShiftLeftOp>(getOperation(), rewriter);
    preserveWideIntegerOp<kernel::ShiftRightLogicalOp>(getOperation(),
                                                       rewriter);
    preserveWideIntegerOp<kernel::ShiftRightArithmeticOp>(getOperation(),
                                                          rewriter);
    preserveWideIntegerOp<kernel::TruncdivOp>(getOperation(), rewriter);
    preserveWideIntegerOp<kernel::ModOp>(getOperation(), rewriter);
    preserveWideIntegerOp<kernel::RangeOp>(getOperation(), rewriter);
    preserveWideIntegerOp<kernel::BitcastOp>(getOperation(), rewriter);
    materializeBranchResults(getOperation(), rewriter);
    materializeWhileTensorArgs(getOperation(), rewriter);
    if (failed(preserveRowPitches(getOperation(), rewriter)))
      return signalPassFailure();
    preserveWherePayloads(getOperation(), rewriter);
  }
};
} // namespace

std::unique_ptr<Pass> createPrepareSDKInputPass() {
  return std::make_unique<PrepareSDKInputPass>();
}
} // namespace mlir::triton::evas
