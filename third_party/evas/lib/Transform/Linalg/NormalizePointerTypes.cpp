/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Copyright 2025-     FlagOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#include "evas/Transform/Linalg/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "llvm/ADT/STLExtras.h"
#include <optional>

namespace mlir::triton::evas {
#define GEN_PASS_DEF_NORMALIZEPOINTERTYPES
#include "evas/Transform/Linalg/Passes.h.inc"

namespace {

// Byte-buffer pointer canonicalization adapted from Triton Ascend (MIT).
static triton::PointerType getScalarPointerType(Type type) {
  if (auto tensorType = dyn_cast<RankedTensorType>(type))
    type = tensorType.getElementType();
  return dyn_cast<triton::PointerType>(type);
}

// Keep this deliberately narrow. These are the byte-buffer views used by the
// paged-attention and KV-cache kernels covered by this canonicalization.
static std::optional<int64_t>
getSupportedPointerBitcastScale(triton::BitcastOp op) {
  auto srcType = getScalarPointerType(op.getSrc().getType());
  auto dstType = getScalarPointerType(op.getType());
  if (!srcType || !dstType ||
      srcType.getAddressSpace() != dstType.getAddressSpace() ||
      !srcType.getPointeeType().isInteger(8))
    return std::nullopt;

  Type dstPointeeType = dstType.getPointeeType();
  if (dstPointeeType.isF16() || dstPointeeType.isBF16())
    return 2;
  if (dstPointeeType.isF32() || dstPointeeType.isInteger(32))
    return 4;
  return std::nullopt;
}

// Track residues only when statically provable. In particular, never round an
// arbitrary byte offset down when changing from i8* to a wider pointer type.
static std::optional<int64_t>
knownByteOffsetRemainder(Value value, int64_t divisor, unsigned depth = 0) {
  if (depth > 32)
    return std::nullopt;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (auto func = dyn_cast<triton::FuncOp>(arg.getOwner()->getParentOp())) {
      if (auto alignment = func.getArgAttrOfType<IntegerAttr>(
              arg.getArgNumber(), "tt.divisibility")) {
        if (alignment.getInt() > 0 && alignment.getInt() % divisor == 0)
          return 0;
      }
    }
    return std::nullopt;
  }
  Operation *op = value.getDefiningOp();
  if (!op)
    return std::nullopt;
  auto remainder = [divisor](int64_t n) {
    return (n % divisor + divisor) % divisor;
  };
  if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
    if (auto integer = dyn_cast<IntegerAttr>(constant.getValue()))
      return remainder(integer.getInt());
    if (auto elements = dyn_cast<DenseIntElementsAttr>(constant.getValue())) {
      std::optional<int64_t> result;
      for (const APInt &integer : elements.getValues<APInt>()) {
        int64_t current = remainder(integer.getSExtValue());
        if (result && *result != current)
          return std::nullopt;
        result = current;
      }
      return result;
    }
  }
  if (isa<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp,
          arith::ExtSIOp, arith::ExtUIOp>(op))
    return knownByteOffsetRemainder(op->getOperand(0), divisor, depth + 1);
  if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op)) {
    auto lhs = knownByteOffsetRemainder(op->getOperand(0), divisor, depth + 1);
    auto rhs = knownByteOffsetRemainder(op->getOperand(1), divisor, depth + 1);
    if (isa<arith::MulIOp>(op)) {
      if ((lhs && *lhs == 0) || (rhs && *rhs == 0))
        return 0;
      if (lhs && rhs)
        return remainder(*lhs * *rhs);
    } else if (lhs && rhs) {
      return remainder(isa<arith::AddIOp>(op) ? *lhs + *rhs : *lhs - *rhs);
    }
  }
  if (auto select = dyn_cast<arith::SelectOp>(op)) {
    auto lhs =
        knownByteOffsetRemainder(select.getTrueValue(), divisor, depth + 1);
    auto rhs =
        knownByteOffsetRemainder(select.getFalseValue(), divisor, depth + 1);
    if (lhs && rhs && *lhs == *rhs)
      return lhs;
  }
  return std::nullopt;
}

static FailureOr<Value> scaleTensorPointerOffset(Value offset, int64_t divisor,
                                                 IRRewriter &rewriter) {
  auto offsetType = dyn_cast<RankedTensorType>(offset.getType());
  if (!offsetType || !offsetType.hasStaticShape())
    return failure();
  auto elementType = dyn_cast<IntegerType>(offsetType.getElementType());
  if (!elementType ||
      (elementType.getWidth() != 32 && elementType.getWidth() != 64))
    return failure();
  auto divisorAttr = rewriter.getIntegerAttr(elementType, divisor);
  Value divisorValue = rewriter.create<arith::ConstantOp>(
      offset.getLoc(), DenseElementsAttr::get(offsetType, divisorAttr));
  return rewriter.create<arith::DivSIOp>(offset.getLoc(), offset, divisorValue)
      .getResult();
}

static bool isPublicKernelArgument(Value value) {
  auto blockArgument = dyn_cast<BlockArgument>(value);
  if (!blockArgument)
    return false;
  auto funcOp =
      dyn_cast<triton::FuncOp>(blockArgument.getOwner()->getParentOp());
  return funcOp && funcOp.getVisibility() == SymbolTable::Visibility::Public;
}

static FailureOr<Value> materializeScalarByteAddress(Value pointer,
                                                     Location loc,
                                                     IRRewriter &rewriter) {
  SmallVector<Value> byteOffsets;
  Value root = pointer;
  while (auto addPtrOp = root.getDefiningOp<triton::AddPtrOp>()) {
    auto offsetType = dyn_cast<IntegerType>(addPtrOp.getOffset().getType());
    if (isa<RankedTensorType>(addPtrOp.getType()) || !offsetType ||
        (offsetType.getWidth() != 32 && offsetType.getWidth() != 64))
      return failure();
    byteOffsets.push_back(addPtrOp.getOffset());
    root = addPtrOp.getPtr();
  }
  if (!isPublicKernelArgument(root))
    return failure();

  Value address =
      rewriter.create<triton::PtrToIntOp>(loc, rewriter.getI64Type(), root);
  for (Value offset : llvm::reverse(byteOffsets)) {
    auto offsetType = cast<IntegerType>(offset.getType());
    if (offsetType.getWidth() < 64)
      offset =
          rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(), offset);
    address = rewriter.create<arith::AddIOp>(loc, address, offset);
  }
  return address;
}

static bool hasOnlySupportedPointerUses(Value pointer) {
  if (pointer.use_empty())
    return false;
  for (Operation *user : pointer.getUsers()) {
    if (isa<triton::AddPtrOp, triton::SplatOp, triton::ExpandDimsOp,
            triton::BroadcastOp>(user)) {
      if (user->getOperand(0) != pointer ||
          !hasOnlySupportedPointerUses(user->getResult(0)))
        return false;
      continue;
    }
    if (isa<triton::LoadOp, triton::StoreOp>(user)) {
      if (user->getOperand(0) != pointer)
        return false;
      continue;
    }
    return false;
  }
  return true;
}

static bool canRewriteSupportedPointerBitcast(triton::BitcastOp op) {
  auto scale = getSupportedPointerBitcastScale(op);
  if (!scale || !hasOnlySupportedPointerUses(op.getResult()))
    return false;

  int64_t divisor = *scale;
  int64_t tensorRemainder = 0;
  Value current = op.getSrc();
  while (Operation *producer = current.getDefiningOp()) {
    if (auto addPtrOp = dyn_cast<triton::AddPtrOp>(producer)) {
      Type offsetType = addPtrOp.getOffset().getType();
      if (isa<RankedTensorType>(current.getType())) {
        auto pointerType = cast<RankedTensorType>(current.getType());
        auto tensorType = dyn_cast<RankedTensorType>(offsetType);
        if (!pointerType.hasStaticShape() || !tensorType ||
            !tensorType.hasStaticShape() ||
            pointerType.getShape() != tensorType.getShape())
          return false;
        auto elementType = dyn_cast<IntegerType>(tensorType.getElementType());
        if (!elementType ||
            (elementType.getWidth() != 32 && elementType.getWidth() != 64))
          return false;
        auto residue = knownByteOffsetRemainder(addPtrOp.getOffset(), divisor);
        if (!residue)
          return false;
        tensorRemainder = (tensorRemainder + *residue) % divisor;
      } else if (auto intType = dyn_cast<IntegerType>(offsetType);
                 !intType ||
                 (intType.getWidth() != 32 && intType.getWidth() != 64)) {
        return false;
      }
      current = addPtrOp.getPtr();
      continue;
    }
    if (auto splatOp = dyn_cast<triton::SplatOp>(producer)) {
      if (tensorRemainder != 0 ||
          isa<RankedTensorType>(splatOp.getSrc().getType()))
        return false;
      current = splatOp.getSrc();
      continue;
    }
    return false;
  }
  return tensorRemainder == 0 && !isa<RankedTensorType>(current.getType()) &&
         isPublicKernelArgument(current);
}

// Rewrite only the supported byte-buffer views into ordinary target-element
// addptr operations. All later pointer and control-flow handling remains on the
// existing EVAS paths. The rewrite is preflighted before mutating the IR.
static LogicalResult
rewriteSupportedPointerBitcast(triton::BitcastOp op, IRRewriter &rewriter,
                               triton::BitcastOp &nextBitcast) {
  auto divisor = getSupportedPointerBitcastScale(op);
  if (!divisor)
    return failure();

  Value src = op.getSrc();
  rewriter.setInsertionPoint(op);
  if (!isa<RankedTensorType>(src.getType())) {
    auto address = materializeScalarByteAddress(src, op.getLoc(), rewriter);
    if (failed(address))
      return failure();
    auto targetPtr = rewriter.create<triton::IntToPtrOp>(
        op.getLoc(), op.getType(), *address);
    rewriter.replaceOp(op, targetPtr.getResult());
    nextBitcast = nullptr;
    return success();
  }

  if (auto addPtr = src.getDefiningOp<triton::AddPtrOp>()) {
    Value base = src;
    Value byteOffset;
    // One i32 byte offset already fits its original signed width; dividing
    // it by the positive element size cannot overflow i32. Keep that width
    // instead of introducing an i64 tensor division the SDK cannot lower.
    // Multiple additions must still sum in i64 before division: each offset
    // is signed i32, but their byte-address sum may exceed that range.
    bool singleOffset = !addPtr.getPtr().getDefiningOp<triton::AddPtrOp>();
    while (auto currentAddPtr = base.getDefiningOp<triton::AddPtrOp>()) {
      Value currentOffset = currentAddPtr.getOffset();
      auto offsetType = cast<RankedTensorType>(currentOffset.getType());
      auto elementType = cast<IntegerType>(offsetType.getElementType());
      if (!singleOffset && elementType.getWidth() < 64) {
        auto i64OffsetType =
            RankedTensorType::get(offsetType.getShape(), rewriter.getI64Type());
        currentOffset = rewriter.create<arith::ExtSIOp>(
            op.getLoc(), i64OffsetType, currentOffset);
      }
      if (byteOffset)
        byteOffset = rewriter.create<arith::AddIOp>(op.getLoc(), byteOffset,
                                                    currentOffset);
      else
        byteOffset = currentOffset;
      base = currentAddPtr.getPtr();
    }
    auto scaledOffset =
        scaleTensorPointerOffset(byteOffset, *divisor, rewriter);
    if (failed(scaledOffset))
      return failure();
    nextBitcast =
        rewriter.create<triton::BitcastOp>(op.getLoc(), op.getType(), base);
    auto newAddPtr = rewriter.create<triton::AddPtrOp>(
        op.getLoc(), op.getType(), nextBitcast, *scaledOffset);
    rewriter.replaceOp(op, newAddPtr.getResult());
    return success();
  }

  if (auto splatOp = src.getDefiningOp<triton::SplatOp>()) {
    auto resultType = dyn_cast<RankedTensorType>(op.getType());
    if (!resultType)
      return failure();
    nextBitcast = rewriter.create<triton::BitcastOp>(
        op.getLoc(), resultType.getElementType(), splatOp.getSrc());
    auto newSplat = rewriter.create<triton::SplatOp>(op.getLoc(), resultType,
                                                     nextBitcast.getResult());
    rewriter.replaceOp(op, newSplat.getResult());
    return success();
  }

  return failure();
}

static void normalizeSupportedPointerBitcasts(ModuleOp moduleOp) {
  SmallVector<triton::BitcastOp> bitcasts;
  moduleOp.walk([&](triton::BitcastOp op) {
    if (canRewriteSupportedPointerBitcast(op))
      bitcasts.push_back(op);
  });

  IRRewriter rewriter(moduleOp.getContext());
  for (triton::BitcastOp bitcast : bitcasts) {
    triton::BitcastOp current = bitcast;
    while (current) {
      triton::BitcastOp next;
      if (failed(rewriteSupportedPointerBitcast(current, rewriter, next)))
        break;
      current = next;
    }
  }
}

// A kernel argument used exclusively through scalar byte-pointer casts is a
// byte-storage argument. Retag its ABI pointer rather than sending a narrowing
// pointer bitcast to FLIR, which only accepts equal-width bitcasts. Keep typed
// pointer arithmetic and mixed typed/byte users untouched: their offsets are
// expressed in different element units and need a separate lowering.
static void normalizeByteStorageArguments(ModuleOp moduleOp) {
  IRRewriter rewriter(moduleOp.getContext());
  for (auto func : moduleOp.getOps<triton::FuncOp>()) {
    if (func.isExternal() ||
        func.getVisibility() != SymbolTable::Visibility::Public ||
        !SymbolTable::symbolKnownUseEmpty(func, moduleOp))
      continue;
    SmallVector<Type> inputs(func.getArgumentTypes());
    for (auto arg : func.getArguments()) {
      auto source = dyn_cast<triton::PointerType>(arg.getType());
      if (!source || arg.use_empty())
        continue;
      Type elem = source.getPointeeType();
      if (!elem.isF16() && !elem.isBF16() && !elem.isF32() &&
          !elem.isInteger(16) && !elem.isInteger(32))
        continue;
      SmallVector<triton::BitcastOp> casts;
      bool eligible = true;
      for (Operation *user : arg.getUsers()) {
        auto cast = dyn_cast<triton::BitcastOp>(user);
        auto target = cast ? dyn_cast<triton::PointerType>(cast.getType())
                           : triton::PointerType();
        if (!target || !target.getPointeeType().isInteger(8) ||
            target.getAddressSpace() != source.getAddressSpace()) {
          eligible = false;
          break;
        }
        casts.push_back(cast);
      }
      if (!eligible)
        continue;
      Type bytes = triton::PointerType::get(rewriter.getI8Type(),
                                            source.getAddressSpace());
      inputs[arg.getArgNumber()] = bytes;
      arg.setType(bytes);
      for (auto cast : casts)
        rewriter.replaceOp(cast, arg);
    }
    func.setFunctionType(FunctionType::get(moduleOp.getContext(), inputs,
                                           func.getResultTypes()));
  }
}

Type convertBooleanPointerStorageType(Type type) {
  if (auto ptrTy = dyn_cast<triton::PointerType>(type)) {
    if (ptrTy.getPointeeType().isInteger(1)) {
      return triton::PointerType::get(IntegerType::get(type.getContext(), 8),
                                      ptrTy.getAddressSpace());
    }
  }

  if (auto tensorTy = dyn_cast<RankedTensorType>(type)) {
    Type newElem = convertBooleanPointerStorageType(tensorTy.getElementType());
    if (newElem == tensorTy.getElementType())
      return type;
    return RankedTensorType::get(tensorTy.getShape(), newElem);
  }

  return type;
}

// Rewrite only genuinely redundant !tt.ptr<i1> -> !tt.ptr<i8> bitcasts and
// propagate through shape/offset pointer ops (operand 0). Non-i8 bitcasts
// (e.g. !tt.ptr<i1> -> !tt.ptr<f32>) remain bridged through an explicit
// unrealized_conversion_cast so downstream pointer types are never corrupted.
void rewriteBooleanPointerUses(mlir::Value arg, Type oriType, Type newType,
                               OpBuilder &rewriter) {
  SmallVector<triton::BitcastOp> redundantBitcasts;
  SmallVector<OpOperand *> otherUses;

  for (OpOperand &use : arg.getUses()) {
    if (auto bitcast = dyn_cast<triton::BitcastOp>(use.getOwner())) {
      if (bitcast.getType() == newType)
        redundantBitcasts.push_back(bitcast);
      else
        otherUses.push_back(&use);
    } else if (isa<triton::SplatOp, triton::AddPtrOp, triton::BroadcastOp,
                   triton::ExpandDimsOp, triton::ReshapeOp, triton::TransOp>(
                   use.getOwner()) &&
               use.getOperandNumber() == 0) {
      Value result = use.getOwner()->getResult(0);
      rewriteBooleanPointerUses(
          result, result.getType(),
          convertBooleanPointerStorageType(result.getType()), rewriter);
    } else {
      otherUses.push_back(&use);
    }
  }

  arg.setType(newType);
  for (auto bitcast : redundantBitcasts) {
    bitcast.getResult().replaceAllUsesWith(arg);
    bitcast.erase();
  }
  if (!otherUses.empty()) {
    auto loc = arg.getLoc();
    rewriter.setInsertionPointAfterValue(arg);
    auto cast = rewriter.create<UnrealizedConversionCastOp>(loc, oriType, arg);
    for (OpOperand *use : otherUses)
      use->set(cast.getResult(0));
  }
  return;
}

void normalizeBooleanPointerArguments(ModuleOp moduleOp, triton::FuncOp funcOp,
                                      OpBuilder &rewriter) {
  // Mirror normalizeByteStorageArguments: only rewrite top-level public entry
  // kernels. External declarations and internally-called helpers retain their
  // declared ABI so call sites never experience signature mismatches.
  if (funcOp.isExternal() ||
      funcOp.getVisibility() != SymbolTable::Visibility::Public ||
      !SymbolTable::symbolKnownUseEmpty(funcOp, moduleOp))
    return;

  SmallVector<Type> oriArgTypes(funcOp.getArgumentTypes().begin(),
                                funcOp.getArgumentTypes().end());
  SmallVector<Type> newArgTypes;
  newArgTypes.reserve(oriArgTypes.size());
  for (Type argType : oriArgTypes)
    newArgTypes.push_back(convertBooleanPointerStorageType(argType));

  if (oriArgTypes == newArgTypes)
    return;

  auto newFuncType = FunctionType::get(rewriter.getContext(), newArgTypes,
                                       funcOp.getResultTypes());
  funcOp.setFunctionType(newFuncType);

  for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
    Type oriType = oriArgTypes[idx];
    Type newType = newArgTypes[idx];
    if (oriType == newType)
      continue;

    rewriteBooleanPointerUses(arg, oriType, newType, rewriter);
  }
}

// Swap tt.broadcast(tt.addptr(ptr, offset)) on tt.load to
// tt.addptr(tt.broadcast(ptr), tt.broadcast(offset)) so FLIR structured pointer
// analysis can resolve strides through the broadcast.
static void rewriteBroadcastPointers(ModuleOp moduleOp) {
  SmallVector<triton::LoadOp> loads;
  moduleOp.walk([&](triton::LoadOp loadOp) { loads.push_back(loadOp); });

  IRRewriter rewriter(moduleOp.getContext());
  for (triton::LoadOp loadOp : loads) {
    auto bcOp = loadOp.getPtr().getDefiningOp<triton::BroadcastOp>();
    if (!bcOp)
      continue;
    auto addptrOp = bcOp.getSrc().getDefiningOp<triton::AddPtrOp>();
    if (!addptrOp)
      continue;

    auto ptrType = dyn_cast<RankedTensorType>(addptrOp.getPtr().getType());
    auto offsetType =
        dyn_cast<RankedTensorType>(addptrOp.getOffset().getType());
    auto bcType = dyn_cast<RankedTensorType>(bcOp.getType());
    if (!ptrType || !offsetType || !bcType ||
        ptrType.getRank() != bcType.getRank())
      continue;

    Location loc = loadOp.getLoc();
    rewriter.setInsertionPoint(loadOp);
    Value bcPtr =
        rewriter.create<triton::BroadcastOp>(loc, bcType, addptrOp.getPtr());
    Value bcOffset = rewriter.create<triton::BroadcastOp>(
        loc,
        RankedTensorType::get(bcType.getShape(), offsetType.getElementType()),
        addptrOp.getOffset());
    Value newAddptr =
        rewriter.create<triton::AddPtrOp>(loc, bcType, bcPtr, bcOffset);
    rewriter.replaceOpWithNewOp<triton::LoadOp>(
        loadOp, loadOp.getType(), newAddptr, loadOp.getMask(),
        loadOp.getOther(), loadOp.getBoundaryCheckAttr(),
        loadOp.getPaddingAttr(), loadOp.getCacheAttr(), loadOp.getEvictAttr(),
        loadOp.getIsVolatileAttr(), loadOp.getFlagtreeHintsAttr());
    if (bcOp.use_empty())
      rewriter.eraseOp(bcOp);
    if (addptrOp.use_empty())
      rewriter.eraseOp(addptrOp);
  }
}

class NormalizePointerTypesPass
    : public impl::NormalizePointerTypesBase<NormalizePointerTypesPass> {
  using NormalizePointerTypesBase<
      NormalizePointerTypesPass>::NormalizePointerTypesBase;

public:
  void runOnOperation() override {
    ModuleOp m = getOperation();
    normalizeByteStorageArguments(m);
    normalizeSupportedPointerBitcasts(m);
    for (auto funcOp : m.getOps<triton::FuncOp>()) {
      OpBuilder b(funcOp);
      normalizeBooleanPointerArguments(m, funcOp, b);
    }
    rewriteBroadcastPointers(m);
  }
};

static PassRegistration<NormalizePointerTypesPass> pass;

} // namespace

std::unique_ptr<mlir::Pass> createNormalizePointerTypesPass() {
  return std::make_unique<NormalizePointerTypesPass>();
}

} // namespace mlir::triton::evas
