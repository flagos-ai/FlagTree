/**
 * Copyright 2024-2026 Enflame. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *  http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <algorithm>
#include <functional>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "Analysis/FirstLastUserAnalysis.h"
#include "Conversion/TritonToGCU/TritonToGCUPass.h"

#include "Dialect/GCU/IR/Dialect.h"
#include "Dialect/GCU/IR/Types.h"
#include "Dialect/GCUWS/IR/Dialect.h"
#include "Dialect/MathExt/IR/MathExt.h"
#include "Dialect/MathExt/IR/MathExtTypes.h"
#include "Dialect/MemrefExt/IR/MemrefExt.h"
#include "Dialect/TritonGCU/IR/TritonGCUDialect.h"
#include "Dialect/TritonGCU/IR/TritonGCUTypes.h"
#include "PatternTritonGPUOpToGCU.h"
#include "TritonGCUToGCU/TritionToGCUBase.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/Support/MathExtras.h"
#ifdef ENABLE_TRITON_DISTRIBUTED
#include "TritonDistributed/Dialect/SIMT/IR/Dialect.h"
#endif
#include "TritonFusionUtils.h"
#include "Utility.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
#define GEN_PASS_DEF_CONVERTTRITONTOGCUPASS
#include "Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using mlir::triton::gcu::AccPublishContext;
#define DEBUG_TYPE "triton-ir-to-gcu-ir"
namespace {
struct ConvertTritonToGCUPass
    : public mlir::impl::ConvertTritonToGCUPassBase<ConvertTritonToGCUPass> {
  using Base::Base;

  void runOnOperation() override;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<triton::TritonDialect, triton::gpu::TritonGPUDialect,
                    affine::AffineDialect, arith::ArithDialect,
                    memref::MemRefDialect, vector::VectorDialect,
                    scf::SCFDialect, func::FuncDialect, math::MathDialect,
                    gpu::GPUDialect, gcu::GCUDialect,
                    triton::gcu::TritonGCUDialect, memref_ext::MemrefExtDialect,
                    math_ext::MathExtDialect, cf::ControlFlowDialect>();
#ifdef ENABLE_TRITON_DISTRIBUTED
    registry.insert<triton::simt::SIMTDialect>();
#endif
  }
};

} // namespace
namespace {
struct TTFuncOpLowering : SharedConversionPattern<triton::FuncOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::FuncOp ttFuncOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = ttFuncOp.getLoc();
    int32_t numArg = ttFuncOp.front().getNumArguments();
    // Remap proper input types.
    TypeConverter::SignatureConversion signConversion(numArg);
    TypeConverter::SignatureConversion newSignConversion(numArg + 2);

    // Convert argument types one by one and check for errors.
    for (auto [idx, type] :
         llvm::enumerate(ttFuncOp.getFunctionType().getInputs())) {
      SmallVector<Type, 8> converted;
      converted.push_back(getTypeConverter()->convertType(type));
      signConversion.addInputs(idx, converted);
      newSignConversion.addInputs(idx, converted);
    }
    SmallVector<Type, 4> resultTypes;
    for (auto type : ttFuncOp.getFunctionType().getResults()) {
      resultTypes.push_back(getTypeConverter()->convertType(type));
    }

    func::FuncOp func;
    if (ttFuncOp.isPublic()) {
      auto funcType = FunctionType::get(
          getContext(), signConversion.getConvertedTypes(), resultTypes);
      auto funcName = (ttFuncOp.getName() + "_triton_internal__").str();
      func = rewriter.create<func::FuncOp>(loc, funcName, funcType);
      func.setPublic();
    } else {
      std::vector<mlir::Type> argsTypes =
          signConversion.getConvertedTypes().vec();

      argsTypes.push_back(pTagPool.getPrivateTagsType());
      argsTypes.push_back(pTagPool.getSharedTagsType());

      auto funcType = FunctionType::get(getContext(), argsTypes, resultTypes);
      auto funcName = ttFuncOp.getName().str();
      func = rewriter.create<func::FuncOp>(loc, funcName, funcType);
      func.setPrivate();

      newSignConversion.addInputs(numArg, pTagPool.getPrivateTagsType());
      newSignConversion.addInputs(numArg + 1, pTagPool.getSharedTagsType());

      pTagPool.setPrivateFuncNameMap(func.getOperation(), numArg);
      pTagPool.setSharedFuncNameMap(func.getOperation(), numArg + 1);
    }

    auto internalLinkage = mlir::LLVM::linkage::Linkage::Internal;
    auto linkage = mlir::LLVM::LinkageAttr::get(getContext(), internalLinkage);
    func->setAttr("llvm.linkage", linkage);
    // Move the region to the new function, update the entry block signature.
    rewriter.inlineRegionBefore(ttFuncOp.getBody(), func.getBody(), func.end());
    if (ttFuncOp.isPublic()) {
      if (failed(rewriter.convertRegionTypes(
              &func.getBody(), *getTypeConverter(), &signConversion))) {
        return failure();
      }

      auto funcType = FunctionType::get(
          getContext(), signConversion.getConvertedTypes(), resultTypes);
      auto gpufunc =
          rewriter.create<gpu::GPUFuncOp>(loc, ttFuncOp.getName(), funcType);
      gpufunc->setAttr(gpu::GPUDialect::getKernelFuncAttrName(),
                       rewriter.getUnitAttr());
      OpBuilder::InsertionGuard guard(rewriter);
      auto entryBlock = &gpufunc.getBody().getBlocks().back();
      rewriter.setInsertionPointToStart(entryBlock);

      auto call =
          rewriter.create<func::CallOp>(loc, func, entryBlock->getArguments());
      rewriter.create<gpu::ReturnOp>(loc, call->getResults());
    } else {
      if (failed(rewriter.convertRegionTypes(
              &func.getBody(), *getTypeConverter(), &newSignConversion))) {
        return failure();
      }
    }
    rewriter.eraseOp(ttFuncOp);
    return success();
  }
};

struct TTReturnOpLowering : SharedConversionPattern<triton::ReturnOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    if (op->getParentOfType<gpu::GPUFuncOp>()) {
      rewriter.replaceOpWithNewOp<gpu::ReturnOp>(op, op.getOperands());
    } else {
      rewriter.replaceOpWithNewOp<func::ReturnOp>(op, op.getOperands());
    }
    return success();
  }
};

struct TTCallOpLowering : SharedConversionPattern<triton::CallOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    SmallVector<Type, 4> resultTypes;
    for (auto ty : op->getResultTypes()) {
      resultTypes.push_back(getTypeConverter()->convertType(ty));
    }
    SmallVector<mlir::Value> operands(adaptor.getOperands().begin(),
                                      adaptor.getOperands().end());
    operands.push_back(pTagPool.getPrivateTagsValue(op.getOperation()));
    operands.push_back(pTagPool.getSharedTagsValue(op.getOperation()));
    rewriter.replaceOpWithNewOp<func::CallOp>(op, op.getCallee(), resultTypes,
                                              operands);
    return success();
  }
};

struct TTSCFForOpLowering : SharedConversionPattern<scf::ForOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(scf::ForOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();

    auto remapFn = [&](Value value) {
      return rewriter.getRemappedValue(value);
    };
    SmallVector<Value> initArgs(adaptor.getInitArgs().begin(),
                                adaptor.getInitArgs().end());
    llvm::DenseSet<Value> allocaInputs;
    op.getRegion().walk([&](Operation *bodyOp) {
      for (Value operand : bodyOp->getOperands()) {
        if (!isa<TensorType>(operand.getType()))
          continue;
        if (!op.isDefinedOutsideOfLoop(operand))
          continue;
        Value remappedValue = remapFn(operand);
        if (!remappedValue)
          continue;
        auto allocaInput =
            triton::gcu::getAllocaInputValue(remappedValue, remapFn);
        if (!allocaInput)
          continue;
        allocaInputs.insert(allocaInput);
      }
    });
    for (Value &initArg : initArgs) {
      if (!isa<MemRefType>(initArg.getType()))
        continue;
      auto allocaInput = triton::gcu::getAllocaInputValue(initArg, remapFn);
      if (!allocaInput)
        continue;
      if (!allocaInputs.insert(allocaInput).second) {
        auto memrefType = cast<MemRefType>(initArg.getType());
        auto allocaBuffer = rewriter.create<memref::AllocaOp>(loc, memrefType);
        allocaBuffer.setAlignment(kOaccSizeInBytes);
        auto elemType = memrefType.getElementType();
        int64_t numElems = memrefType.getNumElements();
        auto preferredVectorLength =
            triton::gcu::inferPreferredVectorLength(allocaInput);
        auto vectorLength =
            preferredVectorLength
                ? *preferredVectorLength
                : kOaccSizeInBytes / triton::gcu::getBpe(elemType);
        auto vectorType =
            VectorType::get(ArrayRef<int64_t>{vectorLength}, elemType);
        SmallVector<int64_t> shuffleMask(vectorLength);
        std::iota(shuffleMask.begin(), shuffleMask.end(), 0);
        auto loadBuffer = rewriter.create<memref::ReinterpretCastOp>(
            loc, MemRefType::get(ArrayRef<int64_t>{numElems}, elemType),
            initArg, 0, ArrayRef<int64_t>{numElems}, ArrayRef<int64_t>{1});
        auto storeBuffer = rewriter.create<memref::ReinterpretCastOp>(
            loc, MemRefType::get(ArrayRef<int64_t>{numElems}, elemType),
            allocaBuffer, 0, ArrayRef<int64_t>{numElems}, ArrayRef<int64_t>{1});
        for (int64_t offset = 0; offset < numElems; offset += vectorLength) {
          auto offsetIndex =
              rewriter.create<arith::ConstantIndexOp>(loc, offset);
          auto loadedVector = rewriter.create<vector::LoadOp>(
              loc, vectorType, loadBuffer, ValueRange{offsetIndex});
          auto shuffledVector = rewriter.create<vector::ShuffleOp>(
              loc, loadedVector, loadedVector, shuffleMask);
          rewriter.create<vector::StoreOp>(loc, shuffledVector, storeBuffer,
                                           ValueRange{offsetIndex});
        }
        initArg = allocaBuffer.getResult();
      }
    }

    // Remap proper input types.
    TypeConverter::SignatureConversion signatureConversion(
        op.getBody()->getNumArguments());

    // Convert argument types one by one and check for errors.
    for (auto [idx, type] : llvm::enumerate(op.getBody()->getArgumentTypes())) {
      SmallVector<Type, 8> converted;
      converted.push_back(getTypeConverter()->convertType(type));
      signatureConversion.addInputs(idx, converted);
    }
    SmallVector<Type, 4> resultTypes;
    for (auto type : op.getResultTypes()) {
      resultTypes.push_back(getTypeConverter()->convertType(type));
    }

    auto forOp = rewriter.create<scf::ForOp>(loc, adaptor.getLowerBound(),
                                             adaptor.getUpperBound(),
                                             adaptor.getStep(), initArgs);
    forOp.getRegion().getBlocks().clear();

    rewriter.inlineRegionBefore(op.getRegion(), forOp.getRegion(),
                                forOp.getRegion().end());
    if (failed(rewriter.convertRegionTypes(
            &forOp.getRegion(), *getTypeConverter(), &signatureConversion)))
      return failure();

    replaced2Origin[forOp.getOperation()] = op.getOperation();

    rewriter.replaceOp(op, forOp);
    return success();
  }
};

struct TTSCFIfOpLowering : SharedConversionPattern<scf::IfOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(scf::IfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    SmallVector<Type, 4> resultTypes;
    for (auto type : op.getResultTypes()) {
      resultTypes.push_back(getTypeConverter()->convertType(type));
    }

    bool hasElse = op.getNumRegions() > 1;

    auto ifOp = rewriter.create<scf::IfOp>(loc, resultTypes,
                                           adaptor.getCondition(), hasElse);

    ifOp.getThenRegion().getBlocks().clear();
    if (hasElse)
      ifOp.getElseRegion().getBlocks().clear();

    rewriter.inlineRegionBefore(op.getThenRegion(), ifOp.getThenRegion(),
                                ifOp.getThenRegion().end());
    if (hasElse)
      rewriter.inlineRegionBefore(op.getElseRegion(), ifOp.getElseRegion(),
                                  ifOp.getElseRegion().end());

    replaced2Origin[ifOp.getOperation()] = op.getOperation();

    rewriter.replaceOp(op, ifOp);
    return success();
  }
};

/// Copy data from src to dst using vector load/store for small contiguous
/// buffers, falling back to DMA for larger buffers.
static void configDataCopy(ConversionPatternRewriter &rewriter, Location loc,
                           Value src, Value dst,
                           const triton::gcu::TagInfo &tag) {
  static constexpr unsigned smallSizeLoadLimit = 2048;
  auto zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);

  auto operandType = dyn_cast<MemRefType>(src.getType());
  auto shape = operandType.getShape();
  unsigned size = std::accumulate(shape.begin(), shape.end(), 1,
                                  std::multiplies<unsigned>());
  auto elemType = operandType.getElementType();

  bool useVectorLoad = false;
  unsigned bpe = 1;
  if (operandType.getRank() == 1 && size > 0 && elemType.isIntOrFloat() &&
      !elemType.isInteger(64)) {
    bpe = triton::gcu::getBpe(elemType);
    unsigned totalBytes = static_cast<unsigned>(size) * bpe;
    useVectorLoad = totalBytes <= smallSizeLoadLimit;
  }

  if (useVectorLoad) {
    // Flatten to 1D, then use a vector load / store pair to copy the
    // full buffer in one shot — avoiding DMA overhead and the slow
    // memref.copy scalar loop.
    SmallVector<int64_t> flatShape{size};
    if (elemType.isInteger(1)) {
      src = rewriter.create<mlir::gcu::PtrToMemRefOp>(
          loc,
          MemRefType::get(ArrayRef<int64_t>{ShapedType::kDynamic},
                          rewriter.getIntegerType(8)),
          rewriter.create<mlir::gcu::MemRefToPtrOp>(
              loc, mlir::gcu::PtrType::get(rewriter.getContext(), elemType),
              src));
      dst = rewriter.create<mlir::gcu::PtrToMemRefOp>(
          loc,
          MemRefType::get(ArrayRef<int64_t>{ShapedType::kDynamic},
                          rewriter.getIntegerType(8)),
          rewriter.create<mlir::gcu::MemRefToPtrOp>(
              loc, mlir::gcu::PtrType::get(rewriter.getContext(), elemType),
              dst));
      elemType = rewriter.getIntegerType(8);
    }
    auto flatType = MemRefType::get(flatShape, elemType);

    auto flatSrc = rewriter.create<memref::ReinterpretCastOp>(
        loc, flatType, src, /*offset=*/0, llvm::ArrayRef<int64_t>{size},
        llvm::ArrayRef<int64_t>{1});
    auto flatDst = rewriter.create<memref::ReinterpretCastOp>(
        loc, flatType, dst, /*offset=*/0, llvm::ArrayRef<int64_t>{size},
        llvm::ArrayRef<int64_t>{1});

    size = std::max(kOaccSizeInBytes / bpe, size);
    auto vecType = VectorType::get({size}, elemType);
    auto loaded = rewriter.create<vector::LoadOp>(loc, vecType, flatSrc,
                                                  ValueRange{zero});
    rewriter.create<vector::StoreOp>(loc, loaded, flatDst, ValueRange{zero});
  } else {
    rewriter.create<memref::DmaStartOp>(
        loc, src, SmallVector<Value, 4>(shape.size(), zero), dst,
        SmallVector<Value, 4>(shape.size(), zero),
        rewriter.create<arith::ConstantIndexOp>(loc, size), tag.tag,
        ValueRange{tag.idx});
    rewriter.create<memref::DmaWaitOp>(
        loc, tag.tag, ValueRange{tag.idx},
        rewriter.create<arith::ConstantIndexOp>(loc, size));
  }
}

struct BackEdgeCopy {
  uint64_t slot;
  Value src;
  Value dst;
};

static void emitBackEdgeCopies(ConversionPatternRewriter &rewriter,
                               Location loc, ValueRange loopArgs,
                               Operation *yieldOp,
                               ArrayRef<BackEdgeCopy> copies,
                               triton::gcu::DTETagPool &pTagPool) {
  SmallVector<BackEdgeCopy> pending(copies.begin(), copies.end());
  SmallVector<Value> scratchBuffers;

  while (!pending.empty()) {
    // Emit the first copy src->dst,
    // no other pending copy still reads the 'dst'
    // corresponding region arg buffer
    uint64_t ready = 0;
    for (; ready < pending.size(); ++ready) {
      // 'dst' corresponding  'region arg'
      Value buffer = loopArgs[pending[ready].slot];

      bool read = false;
      for (uint64_t r = 0; r < pending.size() && !read; ++r)
        read = r != ready && pending[r].src == buffer;

      if (!read)
        break;
    }

    if (ready == pending.size()) {
      // Every remaining copy reads a buffer another one of them overwrites: a
      // rotation cycle, e.g. (x1, x2) <- (x2, x1). Nothing may go first, so
      // park one source in a scratch buffer and retry.
      auto scratch = rewriter.create<memref::AllocOp>(
          loc, cast<MemRefType>(pending[0].src.getType()));
      configDataCopy(rewriter, loc, pending[0].src, scratch,
                     pTagPool.getPrivateSyncTagInfo(yieldOp));
      pending[0].src = scratch;
      scratchBuffers.push_back(scratch);
      continue;
    }

    configDataCopy(rewriter, loc, pending[ready].src, pending[ready].dst,
                   pTagPool.getPrivateSyncTagInfo(yieldOp));
    pending.erase(pending.begin() + ready);
  }

  for (Value scratch : scratchBuffers)
    rewriter.create<memref::DeallocOp>(loc, scratch);
}

struct TTSCFYieldOpLowering : SharedConversionPattern<scf::YieldOp> {
  using SharedConversionPattern::SharedConversionPattern;
  std::map<Operation *, std::map<uint64_t, bool>>
      &TTYeiledOPerandHasMultiUseStage;

  TTSCFYieldOpLowering(
      const TypeConverter &converter, MLIRContext *ctx,
      triton::gcu::FirstLastUserAnalysis &userAnalysis,
      std::map<Operation *, Operation *> &replaced2Origin,
      triton::gcu::DTETagPool &pTagPool,
      std::map<Operation *, std::map<uint64_t, bool>> &operendStage)
      : SharedConversionPattern(converter, ctx, userAnalysis, replaced2Origin,
                                pTagPool),
        TTYeiledOPerandHasMultiUseStage(operendStage) {}

  LogicalResult
  matchAndRewrite(scf::YieldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    if (isa<scf::IfOp, scf::IndexSwitchOp>(op.getOperation()->getParentOp())) {
      rewriter.replaceOpWithNewOp<scf::YieldOp>(op, adaptor.getOperands());
      return success();
    }
    auto loc = op.getLoc();
    SmallVector<Value> updatedOperands;
    SmallVector<BackEdgeCopy> backEdgeCopies;
    for (uint64_t i = 0; i < adaptor.getOperands().size(); ++i) {
      auto operand = adaptor.getOperands()[i];
      if (auto operandType = dyn_cast<MemRefType>(operand.getType())) {
        auto definingOp = operand.getDefiningOp();
        auto parent = op.getOperation()->getParentOp();
        bool isMultiUse = TTYeiledOPerandHasMultiUseStage[op.getOperation()][i];
        if (!isMultiUse) {
          updatedOperands.push_back(operand);
          continue;
        }

        if (isa<scf::ForOp, scf::WhileOp>(parent)) {
          if (replaced2Origin.count(parent) == 0) {
            llvm::report_fatal_error("can't find the parent op of scf.yield");
          }
          auto originParent = replaced2Origin[parent];
          auto lastUser =
              userAnalysis.getLastUser(originParent->getResults()[i]);

          auto newAllocOpPos =
              promoteLastUser(lastUser, userAnalysis, replaced2Origin);

          Value nextLoopTensor;
          auto ip = rewriter.saveInsertionPoint();
          if (newAllocOpPos == nullptr) {
            rewriter.setInsertionPoint(parent);
            nextLoopTensor = rewriter.create<memref::AllocOp>(loc, operandType);
          } else {
            rewriter.setInsertionPoint(newAllocOpPos);
            nextLoopTensor = rewriter.create<memref::AllocOp>(loc, operandType);
          }
          rewriter.restoreInsertionPoint(ip);

          addDeallocAfterLastUser(rewriter, lastUser, nextLoopTensor);

          // operand: new for/while op's operand
          backEdgeCopies.push_back({i, operand, nextLoopTensor});
          if (isa_and_nonnull<memref::AllocOp>(definingOp)) {
            for (auto user : definingOp->getUsers()) {
              if (llvm::isa<memref::DeallocOp>(user)) {
                user->moveAfter(parent);
              }
            }
          }
          updatedOperands.push_back(nextLoopTensor);
        } else {
          auto tag = pTagPool.getPrivateSyncTagInfo(op);
          auto nextLoopTensor =
              rewriter.create<memref::AllocOp>(loc, operandType);
          configDataCopy(rewriter, loc, operand, nextLoopTensor, tag);
          updatedOperands.push_back(nextLoopTensor);
        }
        continue;
      }
      updatedOperands.push_back(operand);
    }

    if (!backEdgeCopies.empty()) {
      auto parent = op.getOperation()->getParentOp();
      ValueRange loopArgs =
          isa<scf::ForOp>(parent)
              ? ValueRange(cast<scf::ForOp>(parent).getRegionIterArgs())
              : ValueRange(cast<scf::WhileOp>(parent).getAfterArguments());
      emitBackEdgeCopies(rewriter, loc, loopArgs, op, backEdgeCopies, pTagPool);
    }

    rewriter.replaceOpWithNewOp<scf::YieldOp>(op, updatedOperands);
    return success();
  }
};

struct TTSCFWhileOpLowering : SharedConversionPattern<scf::WhileOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(scf::WhileOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    // Remap proper input types.
    TypeConverter::SignatureConversion signatureConversionBefore(
        op.getBeforeBody()->getNumArguments());

    // Convert argument types one by one and check for errors.
    for (auto [idx, type] :
         llvm::enumerate(op.getBeforeBody()->getArgumentTypes())) {
      SmallVector<Type, 8> converted;
      converted.push_back(getTypeConverter()->convertType(type));
      signatureConversionBefore.addInputs(idx, converted);
    }

    TypeConverter::SignatureConversion signatureConversionAfter(
        op.getBody()->getNumArguments());

    // Convert argument types one by one and check for errors.
    for (auto [idx, type] :
         llvm::enumerate(op.getAfterBody()->getArgumentTypes())) {
      SmallVector<Type, 8> converted;
      converted.push_back(getTypeConverter()->convertType(type));
      signatureConversionAfter.addInputs(idx, converted);
    }

    SmallVector<Type, 4> resultTypes;
    for (auto type : op.getResultTypes()) {
      resultTypes.push_back(getTypeConverter()->convertType(type));
    }

    auto whileOp =
        rewriter.create<scf::WhileOp>(loc, resultTypes, adaptor.getInits());
    whileOp.getBefore().getBlocks().clear();
    rewriter.inlineRegionBefore(op.getBefore(), whileOp.getBefore(),
                                whileOp.getBefore().end());
    whileOp.getAfter().getBlocks().clear();
    rewriter.inlineRegionBefore(op.getAfter(), whileOp.getAfter(),
                                whileOp.getAfter().end());
    if (failed(rewriter.convertRegionTypes(&whileOp.getBefore(),
                                           *getTypeConverter(),
                                           &signatureConversionBefore)))
      return failure();
    if (failed(rewriter.convertRegionTypes(&whileOp.getAfter(),
                                           *getTypeConverter(),
                                           &signatureConversionAfter)))
      return failure();
    replaced2Origin[whileOp.getOperation()] = op.getOperation();

    rewriter.replaceOp(op, whileOp);
    return success();
  }
};

struct TTSCFConditionLowering : SharedConversionPattern<scf::ConditionOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(scf::ConditionOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    // Remap proper input types.
    auto conditionOp = rewriter.create<scf::ConditionOp>(
        loc, adaptor.getCondition(), adaptor.getArgs());
    rewriter.replaceOp(op, conditionOp);
    return success();
  }
};

/// Convert cf::BranchOp to handle type-converted block arguments.
/// When tensor types are converted to memref by the TypeConverter, the
/// destination block's argument types must be updated accordingly.
struct TTCFBranchOpLowering : SharedConversionPattern<cf::BranchOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(cf::BranchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Block *dest = op.getSuccessor();
    rewriter.replaceOpWithNewOp<cf::BranchOp>(op, dest,
                                              adaptor.getDestOperands());
    if (failed(rewriter.convertRegionTypes(dest->getParent(),
                                           *getTypeConverter())))
      return failure();
    return success();
  }
};

/// Convert cf::CondBranchOp to handle type-converted block arguments.
/// Same as TTCFBranchOpLowering but for conditional branches.
struct TTCFCondBranchOpLowering : SharedConversionPattern<cf::CondBranchOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(cf::CondBranchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Block *trueDest = op.getTrueDest();
    Block *falseDest = op.getFalseDest();
    rewriter.replaceOpWithNewOp<cf::CondBranchOp>(
        op, adaptor.getCondition(), trueDest, adaptor.getTrueDestOperands(),
        falseDest, adaptor.getFalseDestOperands());
    if (failed(rewriter.convertRegionTypes(trueDest->getParent(),
                                           *getTypeConverter())))
      return failure();
    if (trueDest->getParent() != falseDest->getParent()) {
      if (failed(rewriter.convertRegionTypes(falseDest->getParent(),
                                             *getTypeConverter())))
        return failure();
    }
    return success();
  }
};

template <typename FT, typename TT>
struct TTIntrinsicOpLowering : SharedConversionPattern<FT> {
  using SharedConversionPattern<FT>::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(FT op,
                  typename SharedConversionPattern<FT>::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (this->pTagPool.isExistInMap(op.getOperation())) {
      this->pTagPool.releaseMap(op.getOperation());
    }
    gpu::Dimension dim = gpu::Dimension::x;
    switch (op.getAxis()) {
    case triton::ProgramIDDim::X:
      dim = gpu::Dimension::x;
      break;
    case triton::ProgramIDDim::Y:
      dim = gpu::Dimension::y;
      break;
    case triton::ProgramIDDim::Z:
      dim = gpu::Dimension::z;
      break;
    default:
      dim = gpu::Dimension::x;
      break;
    }
    auto loc = op.getLoc();
    auto newOp = rewriter.create<arith::IndexCastOp>(
        loc, this->getTypeConverter()->convertType(op.getType()),
        rewriter.create<TT>(loc, dim));
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct TTAssertOpLowering : SharedConversionPattern<triton::AssertOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::AssertOp assertOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (pTagPool.isExistInMap(assertOp.getOperation())) {
      pTagPool.releaseMap(assertOp.getOperation());
    }
    auto loc = assertOp.getLoc();

    auto message = assertOp.getMessage();

    auto assertSingleElement = [&](Value operand, ValueRange iters) {
      // load single element
      auto value = TypeSwitch<Type, Value>(operand.getType())
                       .Case<gcu::PtrType>([&](auto ty) {
                         return rewriter.create<gcu::PtrToIntOp>(loc, operand);
                       })
                       .Default([&](auto ty) { return operand; });
      // Create gcu.assert op
      rewriter.create<gcu::AssertOp>(
          loc, value, mlir::StringAttr::get(rewriter.getContext(), message), "",
          "", 0);
    };

    auto assertMemrefCondition = [&](Value operand) {
      TypeSwitch<Type>(operand.getType())
          .Case<MemRefType>([&](auto ty) {
            // use loop nest to load all elements in memref
            affine::buildAffineLoopNest(
                rewriter, loc, SmallVector<int64_t, 4>(ty.getRank(), 0),
                ty.getShape(), SmallVector<int64_t, 4>(ty.getRank(), 1),
                [&](OpBuilder &builder, Location loc, ValueRange iters) {
                  auto v = builder.create<memref::LoadOp>(loc, operand, iters);
                  assertSingleElement(v, iters);
                });
          })
          .Default([&](auto ty) { assertSingleElement(operand, {}); });
    };

    // handle memref
    assertMemrefCondition(adaptor.getCondition());

    rewriter.eraseOp(assertOp);
    return success();
  }
};

struct TTPrintOpLowering : SharedConversionPattern<triton::PrintOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::PrintOp printOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, printOp.getOperation());
    if (pTagPool.isExistInMap(printOp.getOperation())) {
      pTagPool.releaseMap(printOp.getOperation());
    }
    auto loc = printOp.getLoc();
    auto printOpPrefix = printOp.getPrefix();
    auto hex = printOp.getHex();

    // Simple printf of a string without any tensors.
    if (printOp.getNumOperands() == 0) {
      rewriter.create<gpu::PrintfOp>(loc, (printOpPrefix + "\n").str(),
                                     ValueRange{});
      rewriter.eraseOp(printOp);
      return success();
    }

    auto printSingleElement = [&](Value operand, size_t i, size_t n,
                                  ValueRange iters) {
      std::string formatStr;
      llvm::raw_string_ostream os(formatStr);
      os << printOpPrefix << ": ";
      if (n > 1)
        os << "(operand " << i << ") ";

      // format
      auto msg = TypeSwitch<Type, StringRef>(operand.getType())
                     .Case<gcu::PtrType, IndexType>([&](auto ty) {
                       if (hex) {
                         os << "0x%x ";
                         return "0x%x ";
                       } else {
                         os << "%d ";
                         return "%d ";
                       }
                     })
                     .Case<IntegerType>([&](auto ty) {
                       auto isSigned = ty.isSigned();
                       auto width = ty.getWidth();
                       if (hex) {
                         if (width < 64) {
                           os << "0x%x ";
                           return "0x%x ";
                         } else {
                           os << "0x%llx ";
                           return "0x%llx ";
                         }
                       } else {
                         if (isSigned) {
                           if (width < 64) {
                             os << "%d ";
                             return "%d ";
                           } else {
                             os << "%lld ";
                             return "%lld ";
                           }
                         }
                         if (width < 64) {
                           os << "%u ";
                           return "%u ";
                         } else {
                           os << "%llu ";
                           return "%llu ";
                         }
                       }
                     })
                     .Default([&](auto ty) {
                       os << "%f ";
                       return "%f ";
                     });

      // value
      SmallVector<Value, 4> values;
      auto value = TypeSwitch<Type, Value>(operand.getType())
                       .Case<gcu::PtrType>([&](auto ty) {
                         return rewriter.create<gcu::PtrToIntOp>(loc, operand);
                       })
                       .Default([&](auto ty) { return operand; });
      values.push_back(value);

      if (!iters.empty()) {
        // idx format
        os << "(idx ";
        for (auto iter = iters.begin(); iter != iters.end(); ++iter) {
          if (iter != iters.begin())
            os << ", ";
          os << "%d";
        }
        os << ")";
        // idx value
        values.append(iters.begin(), iters.end());
      }
      os << "\n";

      if (!msg.empty())
        rewriter.create<gpu::PrintfOp>(loc, formatStr, ValueRange{values});
    };

    auto printOperand = [&](Value operand, size_t i, size_t n) {
      TypeSwitch<Type>(operand.getType())
          .Case<MemRefType>([&](auto ty) {
            affine::buildAffineLoopNest(
                rewriter, loc, SmallVector<int64_t, 4>(ty.getRank(), 0),
                ty.getShape(), SmallVector<int64_t, 4>(ty.getRank(), 1),
                [&](OpBuilder &builder, Location loc, ValueRange iters) {
                  auto v = builder.create<memref::LoadOp>(loc, operand, iters);
                  printSingleElement(v, i, n, iters);
                });
          })
          .Default([&](auto ty) { printSingleElement(operand, i, n, {}); });
    };

    // print all operands by order
    for (size_t i = 0; i < adaptor.getOperands().size(); ++i) {
      printOperand(adaptor.getOperands()[i], i, adaptor.getOperands().size());
    }

    rewriter.eraseOp(printOp);
    return success();
  }
};

struct TTSplatOpLowering : SharedConversionPattern<triton::SplatOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::SplatOp splatOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, splatOp.getOperation());
    if (pTagPool.isExistInMap(splatOp.getOperation())) {
      pTagPool.releaseMap(splatOp.getOperation());
    }
    auto lastUser =
        userAnalysis.getLastUser(splatOp.getOperation()->getResults()[0]);
    auto loc = splatOp.getLoc();
    auto numElems = triton::gcu::getElemsPerThread(splatOp.getType());
    auto resultType = dyn_cast<MemRefType>(
        getTypeConverter()->convertType(splatOp.getType()));
    auto output = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                              replaced2Origin, resultType);
    auto v = isa<triton::PointerType>(splatOp.getSrc().getType())
                 ? rewriter.create<gcu::PtrToIntOp>(loc, adaptor.getSrc())
                 : adaptor.getSrc();
    auto totalNumElems = triton::gcu::getTotalElemsPerThread(splatOp.getType());
    auto tag = pTagPool.getPrivateSyncTagInfo(splatOp.getOperation());
    doMemset(rewriter, tag, splatOp, output, v, totalNumElems);
    leaveTritionOp(rewriter, splatOp.getOperation());
    rewriter.replaceOp(splatOp, output);
    return success();
  }
};

struct TTTruncFOpLowering : SharedConversionPattern<arith::TruncFOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(arith::TruncFOp truncFOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = truncFOp.getLoc();
    auto resultType = truncFOp.getType();
    auto sourceValue = adaptor.getIn();
    auto sourceType = sourceValue.getType();
    if (!isa<Float8E5M2Type, Float8E4M3FNType>(resultType) ||
        !(sourceType.isF16() || sourceType.isBF16() || sourceType.isF32()))
      return failure();

    enterTritionOp(rewriter, truncFOp);
    if (pTagPool.isExistInMap(truncFOp.getOperation())) {
      pTagPool.releaseMap(truncFOp.getOperation());
    }

    auto sourceBpe = triton::gcu::getBpe(sourceType);
    auto resultBpe = triton::gcu::getBpe(resultType);
    auto vectorLength = kOaccSizeInBytes / std::min(sourceBpe, resultBpe);

    Value broadcastSource =
        rewriter
            .create<vector::BroadcastOp>(
                loc, VectorType::get(vectorLength, sourceType), sourceValue)
            .getResult();
    Value vectorResult =
        rewriter
            .create<arith::TruncFOp>(
                loc, VectorType::get(vectorLength, resultType), broadcastSource)
            .getResult();
    Value scalarResult =
        rewriter.create<vector::ExtractOp>(loc, vectorResult, 0).getResult();

    leaveTritionOp(rewriter, truncFOp);
    rewriter.replaceOp(truncFOp, scalarResult);
    return success();
  }
};

struct TTConstantOpLowering : SharedConversionPattern<arith::ConstantOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp constOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, constOp.getOperation());
    if (pTagPool.isExistInMap(constOp.getOperation())) {
      pTagPool.releaseMap(constOp.getOperation());
    }
    auto loc = constOp.getLoc();
    if (!isa<TensorType>(constOp.getType()))
      return failure();
    auto lastUser =
        userAnalysis.getLastUser(constOp.getOperation()->getResults()[0]);
    auto totalNumElems = triton::gcu::getTotalElemsPerThread(constOp.getType());
    auto resultType = dyn_cast<MemRefType>(
        getTypeConverter()->convertType(constOp.getType()));
    auto valueAttr = constOp.getValue();
    auto array = dyn_cast<DenseElementsAttr>(valueAttr);
    auto output = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                              replaced2Origin, resultType);

    // only support splat constant
    auto attr = array.getSplatValue<TypedAttr>();
    auto v =
        rewriter.create<arith::ConstantOp>(loc, array.getElementType(), attr);
    auto tag = pTagPool.getPrivateSyncTagInfo(constOp.getOperation());
    doMemset(rewriter, tag, constOp, output, v, totalNumElems);
    leaveTritionOp(rewriter, constOp.getOperation());
    rewriter.replaceOp(constOp, output);
    return success();
  }
};

struct TTAddPtrOpLowering : SharedConversionPattern<triton::AddPtrOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::AddPtrOp addPtrOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, addPtrOp.getOperation());
    if (pTagPool.isExistInMap(addPtrOp.getOperation())) {
      pTagPool.releaseMap(addPtrOp.getOperation());
    }
    auto loc = addPtrOp.getLoc();
    // vector
    if (isa<TensorType>(addPtrOp.getType())) {
      auto lastUser =
          userAnalysis.getLastUser(addPtrOp.getOperation()->getResults()[0]);
      auto numElems = triton::gcu::getElemsPerThread(addPtrOp.getType());
      auto resultType = dyn_cast<MemRefType>(
          getTypeConverter()->convertType(addPtrOp.getType()));
      auto output = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                                replaced2Origin, resultType);
      auto ptrs = adaptor.getPtr();
      auto offsets = adaptor.getOffset();
      affine::buildAffineLoopNest(
          rewriter, loc, SmallVector<int64_t, 4>(numElems.size(), 0),
          SmallVector<int64_t, 4>(numElems.begin(), numElems.end()),
          SmallVector<int64_t, 4>(numElems.size(), 1),
          [&](OpBuilder &builder, Location loc, ValueRange iters) {
            auto ptrType =
                dyn_cast<gcu::PtrType>(getTypeConverter()->convertType(
                    dyn_cast<TensorType>(addPtrOp.getType()).getElementType()));
            auto elemType = ptrType.getElementType();
            auto elemBytes = (elemType.getIntOrFloatBitWidth() + 7) / 8;
            auto lhs = builder.create<memref::LoadOp>(loc, ptrs, iters);
            auto rhs =
                builder.create<memref::LoadOp>(loc, offsets, iters).getResult();
            rhs = builder.create<arith::MulIOp>(
                loc,
                rhs.getType().getIntOrFloatBitWidth() < 64
                    ? builder.create<arith::ExtSIOp>(loc, builder.getI64Type(),
                                                     rhs)
                    : rhs,
                builder.create<arith::ConstantIntOp>(loc, elemBytes, 64));
            auto v = builder.create<arith::AddIOp>(loc, lhs, rhs);
            builder.create<memref::StoreOp>(loc, v, output, iters);
          });
      doMemFence(rewriter, addPtrOp);
      leaveTritionOp(rewriter, addPtrOp.getOperation());
      rewriter.replaceOp(addPtrOp, output);
      return success();
    }

    // scalar
    auto resultType = dyn_cast<gcu::PtrType>(
        getTypeConverter()->convertType(addPtrOp.getType()));
    auto elemType = resultType.getElementType();
    auto elemBytes = (elemType.getIntOrFloatBitWidth() + 7) / 8;
    auto ptr = adaptor.getPtr();
    auto offset = adaptor.getOffset();
    if (offset.getType().getIntOrFloatBitWidth() < 64) {
      offset =
          rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(), offset);
    }
    offset = rewriter.create<arith::MulIOp>(
        loc, offset,
        rewriter.create<arith::ConstantIntOp>(
            loc, getElementTypeOrSelf(offset.getType()), elemBytes));
    auto v = rewriter.create<gcu::IntToPtrOp>(
        loc, resultType,
        rewriter.create<arith::AddIOp>(
            loc, rewriter.create<gcu::PtrToIntOp>(loc, ptr), offset));
    rewriter.replaceOp(addPtrOp, v);
    return success();
  }
};

struct TTArithSelectOpLowering
    : public SharedConversionPattern<arith::SelectOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult matchAndRewrite(
      arith::SelectOp op,
      typename SharedConversionPattern<arith::SelectOp>::OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    auto type = op.getType();

    auto cType = op.getCondition().getType();
    if (isa<TensorType>(type) && isa<TensorType>(cType)) {
      auto lastUser =
          this->userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
      auto numElems = triton::gcu::getElemsPerThread(type);
      auto resultType =
          dyn_cast<MemRefType>(this->getTypeConverter()->convertType(type));
      auto elementType = resultType.getElementType();
      bool isI1 = elementType.isInteger(1);
      auto storageType = isI1 ? rewriter.getI8Type() : elementType;
      auto storageMemRefType =
          MemRefType::get(resultType.getShape(), storageType,
                          resultType.getLayout(), resultType.getMemorySpace());
      auto output = syncAllocOp(rewriter, loc, lastUser, this->userAnalysis,
                                this->replaced2Origin, storageMemRefType);
      affine::buildAffineLoopNest(
          rewriter, loc, SmallVector<int64_t, 4>(numElems.size(), 0),
          SmallVector<int64_t, 4>(numElems.begin(), numElems.end()),
          SmallVector<int64_t, 4>(numElems.size(), 1),
          [&](OpBuilder &builder, Location loc, ValueRange iters) {
            SmallVector<Value, 4> operands;
            llvm::for_each(adaptor.getOperands(), [&](auto operand) {
              Value loaded =
                  builder.create<memref::LoadOp>(loc, operand, iters);
              operands.push_back(loaded);
            });
            Value stored = builder.create<arith::SelectOp>(
                loc, elementType, operands, op->getAttrs());
            if (isI1) {
              stored = builder.create<arith::ExtSIOp>(loc, storageType, stored);
            }
            builder.create<memref::StoreOp>(loc, stored, output, iters);
          });
      leaveTritionOp(rewriter, op.getOperation());
      rewriter.replaceOp(op, output);
      return success();
    }

    if (!isa<triton::PointerType>(type)) {
      leaveTritionOp(rewriter, op.getOperation());
      return failure();
    }
    auto ty = this->getTypeConverter()->convertType(type);
    auto newOp = rewriter.create<arith::SelectOp>(
        loc, ty, adaptor.getOperands(), op->getAttrs());
    leaveTritionOp(rewriter, op.getOperation());
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

template <typename FT, typename TT>
struct TTElementwiseOpLowering : public SharedConversionPattern<FT> {
  using SharedConversionPattern<FT>::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(FT op,
                  typename SharedConversionPattern<FT>::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (this->pTagPool.isExistInMap(op.getOperation())) {
      this->pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    auto type = op.getType();
    if (!isa<TensorType>(type)) {
      auto ty = this->getTypeConverter()->convertType(type);
      auto newOp = rewriter.create<TT>(loc, ty, adaptor.getOperands());
      rewriter.replaceOp(op, newOp->getResults());
      leaveTritionOp(rewriter, op.getOperation());
      return success();
    }
    auto numElems = triton::gcu::getElemsPerThread(type);
    auto resultType =
        dyn_cast<MemRefType>(this->getTypeConverter()->convertType(type));
    // TLE memory-space hints (see GCUTleAssignMemorySpace):
    //   tle_use_smem_tile -> compute directly into the shared tile through a
    //                          per-warp view. The view is the store target,
    //                          while the tile itself is exposed as the op
    //                          result, so TTSmemLocalAllocOpLowering
    //                          recognizes it by type and swaps the staging
    //                          ttg.local_alloc for the tile instead of
    //                          deslicing a private copy.
    //   tle_use_alloca  -> per-thread memref.alloca instead of
    //                          memref.alloc.
    //                          The result stays readable by the generic
    //                          memref.load/store path and by the DMA store
    //                          lowering (which reads it through memref casts).
    Value output;
    Value smemTile;
    if (op->hasAttr(kTleResultInSmemTile)) {
      auto tensorType = cast<RankedTensorType>(type);
      auto tileType = triton::gcu::getSharedTileType(tensorType);
      // GCUTleAssignMemorySpace only marks a value whose tile a warp can view.
      assert(triton::gcu::canUseSubView(tileType, tensorType) &&
             "tle_use_smem_tile set for a tile without a per-warp view");
      smemTile =
          syncAllocOp(rewriter, loc,
                      triton::gcu::getSharedTileLastUser(op->getResult(0),
                                                         this->userAnalysis),
                      this->userAnalysis, this->replaced2Origin, tileType);
      output = triton::gcu::getSharedTileWarpView(rewriter, type, smemTile);
      assert(output && "canUseSubView() guarantees a per-warp view");
    } else if (op->hasAttr(kTleResultInAlloca)) {
      auto allocaOp = rewriter.create<memref::AllocaOp>(loc, resultType);
      allocaOp.setAlignment(kOaccSizeInBytes);
      output = allocaOp.getResult();
    } else {
      auto lastUser =
          this->userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
      output = syncAllocOp(rewriter, loc, lastUser, this->userAnalysis,
                           this->replaced2Origin, resultType);
    }
    bool isPtrIntCast = std::is_same<TT, gcu::IntToPtrOp>::value ||
                        std::is_same<TT, gcu::PtrToIntOp>::value;
    affine::buildAffineLoopNest(
        rewriter, loc, SmallVector<int64_t, 4>(numElems.size(), 0),
        SmallVector<int64_t, 4>(numElems.begin(), numElems.end()),
        SmallVector<int64_t, 4>(numElems.size(), 1),
        [&](OpBuilder &builder, Location loc, ValueRange iters) {
          SmallVector<Value, 4> operands;
          for (auto operand : adaptor.getOperands()) {
            operands.push_back(
                builder.create<memref::LoadOp>(loc, operand, iters));
          }
          Value v;
          // vector IntToPtrOp / PtrToIntOp the TypeConverter already maps
          // pointer tensors to memref<...xi64>,Emit a plain element-wise copy
          // instead.
          if (isPtrIntCast) {
            v = operands[0];
          } else {
            v = builder.create<TT>(loc, resultType.getElementType(), operands,
                                   op->getAttrs());
          }
          builder.create<memref::StoreOp>(loc, v, output, iters);
        });
    leaveTritionOp(rewriter, op.getOperation());
    rewriter.replaceOp(op, smemTile ? smemTile : output);
    return success();
  }
};

struct TTBitcastOpLowering : SharedConversionPattern<triton::BitcastOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::BitcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    auto type = this->getTypeConverter()->convertType(op.getType());
    if (!isa<TensorType>(op.getType())) {
      // arith.bitcast doesn't support pointers
      if (isa<triton::PointerType>(op.getSrc().getType()) &&
          isa<triton::PointerType>(op.getResult().getType())) {
        auto result = rewriter.create<gcu::IntToPtrOp>(
            loc, type, rewriter.create<gcu::PtrToIntOp>(loc, adaptor.getSrc()));
        rewriter.replaceOp(op, result);
        return success();
      } else {
        rewriter.replaceOpWithNewOp<arith::BitcastOp>(op, type,
                                                      adaptor.getSrc());
        return success();
      }
    }

    auto dstType = dyn_cast<MemRefType>(type);
    auto srcType = dyn_cast<MemRefType>(adaptor.getSrc().getType());

    if (dstType.getNumElements() != srcType.getNumElements())
      return op.emitOpError("src and dst element number mismatch");

    auto totalNumElems = rewriter.create<arith::ConstantIndexOp>(
        loc, triton::gcu::getTotalElemsPerThread(op.getSrc().getType()));
    auto zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    auto one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    auto srcBuf = rewriter.create<memref::ReinterpretCastOp>(
        loc,
        MemRefType::get(ArrayRef<int64_t>{ShapedType::kDynamic},
                        srcType.getElementType()),
        adaptor.getSrc(), zero, ArrayRef<Value>{totalNumElems},
        ArrayRef<Value>{one});
    auto srcPtrType = gcu::PtrType::get(getContext(), srcType.getElementType());
    auto srcPtr = rewriter.create<gcu::MemRefToPtrOp>(loc, srcPtrType, srcBuf);
    auto ptrInt = rewriter.create<gcu::PtrToIntOp>(loc, srcPtr);
    auto dstPtrType = gcu::PtrType::get(getContext(), dstType.getElementType());
    auto dstPtr = rewriter.create<gcu::IntToPtrOp>(loc, dstPtrType, ptrInt);
    auto dstBuf = rewriter.create<gcu::PtrToMemRefOp>(
        loc,
        MemRefType::get(ArrayRef<int64_t>{ShapedType::kDynamic},
                        dstType.getElementType()),
        dstPtr);
    auto [strides, offset] = dstType.getStridesAndOffset();
    auto dst = rewriter.create<memref::ReinterpretCastOp>(
        loc, dstType, dstBuf, offset, dstType.getShape(), strides);
    leaveTritionOp(rewriter, op.getOperation());
    rewriter.replaceOp(op, dst);
    return success();
  }
};

struct TTReduceReturnOpLowering
    : SharedConversionPattern<triton::ReduceReturnOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ReduceReturnOp returnOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, returnOp.getOperation());
    if (pTagPool.isExistInMap(returnOp.getOperation())) {
      pTagPool.releaseMap(returnOp.getOperation());
    }
    rewriter.replaceOpWithNewOp<scf::YieldOp>(returnOp, returnOp.getOperands());
    return success();
  }
};

struct TTScanReturnOpLowering : SharedConversionPattern<triton::ScanReturnOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ScanReturnOp returnOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, returnOp.getOperation());
    if (pTagPool.isExistInMap(returnOp.getOperation())) {
      pTagPool.releaseMap(returnOp.getOperation());
    }
    rewriter.replaceOpWithNewOp<scf::YieldOp>(returnOp, returnOp.getOperands());
    return success();
  }
};

struct TTUnsplatOpLowering : SharedConversionPattern<triton::UnsplatOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::UnsplatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    auto loc = op.getLoc();
    Value src = adaptor.getSrc();

    SmallVector<Value> indices;
    indices.push_back(rewriter.create<arith::ConstantIndexOp>(loc, 0));

    Value unsplat;
    if (isa<RankedTensorType>(src.getType())) {
      // TODO(hzshao TBD): we doesn't have test case for this, so we don't
      // support it now.
      // unsplat = rewriter.create<tensor::ExtractOp>(loc, src, indices);
      return failure();
    } else if (isa<MemRefType>(src.getType())) {
      unsplat = rewriter.create<memref::LoadOp>(loc, src, indices);
    } else {
      return failure();
    }

    leaveTritionOp(rewriter, op.getOperation());
    rewriter.replaceOp(op, unsplat);
    return success();
  }
};

struct TTExternElemwiseOpLowering
    : SharedConversionPattern<triton::ExternElementwiseOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ExternElementwiseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto name = op.getSymbol();
    if (name == "__ef_fmaxf") {
      rewriter.replaceOpWithNewOp<arith::MaximumFOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_fminf") {
      rewriter.replaceOpWithNewOp<arith::MinimumFOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_floorf") {
      rewriter.replaceOpWithNewOp<math::FloorOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_nearbyintf") {
      rewriter.replaceOpWithNewOp<math::RoundEvenOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_rintf") {
      rewriter.replaceOpWithNewOp<math::RoundEvenOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_min") {
      rewriter.replaceOpWithNewOp<arith::MinSIOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_max") {
      rewriter.replaceOpWithNewOp<arith::MaxSIOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_umin") {
      rewriter.replaceOpWithNewOp<arith::MinUIOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_umax") {
      rewriter.replaceOpWithNewOp<arith::MaxUIOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_powf") {
      rewriter.replaceOpWithNewOp<math::PowFOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_log2f") {
      rewriter.replaceOpWithNewOp<math::Log2Op>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_exp2f") {
      rewriter.replaceOpWithNewOp<math::Exp2Op>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_rsqrtf") {
      rewriter.replaceOpWithNewOp<math::RsqrtOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_tanhf" || name == "__ef_fast_tanhf") {
      rewriter.replaceOpWithNewOp<math::TanhOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_expf") {
      rewriter.replaceOpWithNewOp<math::ExpOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_tanf") {
      rewriter.replaceOpWithNewOp<math::TanOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__ef_sqrtf") {
      rewriter.replaceOpWithNewOp<math::SqrtOp>(op, adaptor.getOperands());
      return success();
    } else if (name == "__gcu_begin_clock") {
      auto newOp = rewriter.create<gcu::BeginClockOp>(op->getLoc(),
                                                      adaptor.getOperands());
      rewriter.replaceOp(op, newOp->getResults());
      return success();
    } else if (name == "__gcu_end_clock") {
      auto newOp =
          rewriter.create<gcu::EndClockOp>(op->getLoc(), adaptor.getOperands());
      rewriter.replaceOp(op, newOp->getResults());
      return success();
    }

    auto libname = op.getLibname();
    if (libname == "libnvshmem_device") {
      auto loc = op->getLoc();
      auto resultType = op.getResult().getType();
      auto newOp = rewriter.create<gcu::ExternDeviceCallOp>(
          loc, resultType, adaptor.getOperands(), op.getLibnameAttr(),
          op.getSymbolAttr(), op.getPureAttr());
      rewriter.replaceOp(op, newOp->getResults());
      return success();
    }

    auto symbol = op.getSymbol();
    auto loc = op.getLoc();
    auto resultType = op.getType();
    if (symbol.starts_with("__ef_") && resultType.isIntOrFloat()) {
      std::string efSymbol =
          mlir::triton::gcu::toVectorizedExternSymbol(symbol);
      auto bpe = triton::gcu::getBpe(resultType);
      for (auto operandType : op->getOperandTypes()) {
        bpe = std::min(triton::gcu::getBpe(operandType), bpe);
      }
      auto vectorLength = kOaccSizeInBytes / bpe;
      auto operands = llvm::to_vector(
          llvm::map_range(adaptor.getOperands(), [&](auto operand) {
            return Value(rewriter.create<vector::BroadcastOp>(
                loc, VectorType::get(vectorLength, operand.getType()),
                operand));
          }));
      Value result = rewriter
                         .create<gcu::ExternElementwiseOp>(
                             loc, VectorType::get(vectorLength, resultType),
                             operands, efSymbol)
                         .getResult();
      rewriter.replaceOp(op,
                         rewriter.create<vector::ExtractOp>(loc, result, 0));
      return success();
    }

    return failure();
  }
};

// Give `op` the identity digit region `^bb(%e): yield %e`, i.e. count the raw
// key values.  Used by the non-fused histogram paths.
static void addIdentityHistogramRegion(OpBuilder &builder,
                                       math_ext::HistogramOp op, Type elemTy) {
  auto loc = op.getLoc();
  Block *block = new Block();
  op.getBody().push_back(block);
  block->addArgument(elemTy, loc);
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(block);
  builder.create<math_ext::YieldOp>(loc, block->getArgument(0));
}

struct TTHistogramOpLowering : SharedConversionPattern<triton::HistogramOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::HistogramOp histogramOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, histogramOp.getOperation());
    if (pTagPool.isExistInMap(histogramOp.getOperation())) {
      pTagPool.releaseMap(histogramOp.getOperation());
    }
    auto loc = histogramOp.getLoc();
    auto zero = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getIntegerAttr(rewriter.getIntegerType(32), 0));
    auto zeroIndex = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    auto oneIndex = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    auto lastUser =
        userAnalysis.getLastUser(histogramOp.getOperation()->getResults()[0]);
    auto tag = pTagPool.getPrivateSyncTagInfo(histogramOp);
    auto resultType = histogramOp.getType();
    auto wrapResultType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(resultType));
    auto resultMemRefType =
        MemRefType::get(resultType.getShape(), wrapResultType.getElementType());
    auto totalNumElems = triton::gcu::getTotalElemsPerThread(resultType);
    auto encoding = resultType.getEncoding();
    auto warpsPerCTA = triton::gcu::getWarpsPerCTA(encoding);

    int64_t numBins = resultType.getShape()[0];
    auto resCurWarp = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                                  replaced2Origin, resultMemRefType);
    doMemset(rewriter, tag, histogramOp, resCurWarp, zero, totalNumElems);
    auto sharedMemTensorType = RankedTensorType::get(
        ArrayRef<int64_t>{resultType.getShape()[0] * warpsPerCTA[0]},
        wrapResultType.getElementType(), encoding);
    auto binsCst = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32IntegerAttr(numBins));
    auto sizeInCst = rewriter.create<arith::ConstantOp>(
        loc,
        rewriter.getI32IntegerAttr(
            cast<MemRefType>(adaptor.getSrc().getType()).getNumElements()));
    auto hist = rewriter.create<math_ext::HistogramOp>(
        loc, resCurWarp, adaptor.getSrc(), binsCst, sizeInCst,
        adaptor.getMask(), /*use_mradix=*/UnitAttr());
    addIdentityHistogramRegion(
        rewriter, hist,
        cast<MemRefType>(adaptor.getSrc().getType()).getElementType());
    /// store res of every warp to shared memory
    auto sharedResMem =
        storeToSharedMem(rewriter, tag, sharedMemTensorType, resCurWarp, false,
                         std::make_pair(histogramOp.getOperation(), -1),
                         userAnalysis, replaced2Origin);
    rewriter.create<memref::DeallocOp>(loc, resCurWarp);
    size_t allResSize = resultType.getShape()[0];
    size_t warpResSize = wrapResultType.getShape()[0];
    auto finalOutput = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                                   replaced2Origin, wrapResultType);
    doMemset(rewriter, tag, histogramOp, finalOutput, zero, totalNumElems);
    size_t warpsWalkNum = warpsPerCTA[0];
    // if input can't be divided by warp, do not calculate sum of res of every
    // warp
    if (dyn_cast<TensorType>(histogramOp.getOperand(0).getType())
            .getShape()[0] < warpsPerCTA[0])
      warpsWalkNum = dyn_cast<TensorType>(histogramOp.getOperand(0).getType())
                         .getShape()[0];
    /// Compute the results in shared memory based on the output each warp
    /// should produce
    auto warpIdsOfRes = getWarpIds(rewriter, loc, resultType);
    scf::buildLoopNest(
        rewriter, loc, SmallVector<Value, 4>{zeroIndex},
        SmallVector<Value, 4>{
            rewriter.create<arith::ConstantIndexOp>(loc, warpResSize)},
        SmallVector<Value, 4>{oneIndex},
        [&](OpBuilder &builder, Location loc, ValueRange gramIndex) {
          auto res = builder.create<arith::ConstantOp>(
              loc, rewriter.getIntegerAttr(rewriter.getIntegerType(32), 0));
          SmallVector<Value> iterArgs = {res};
          builder.create<scf::ForOp>(
              loc, zeroIndex,
              builder.create<arith::ConstantIndexOp>(loc, warpsWalkNum),
              oneIndex, iterArgs,
              [&](OpBuilder &builder, Location loc, Value warpId,
                  ValueRange sum) {
                auto baseIndexOfRes = builder.create<arith::MulIOp>(
                    loc, warpIdsOfRes[0],
                    builder.create<arith::ConstantIndexOp>(loc, warpResSize));
                auto index = builder.create<arith::AddIOp>(
                    loc,
                    builder.create<arith::AddIOp>(loc, gramIndex[0],
                                                  baseIndexOfRes),
                    builder.create<arith::MulIOp>(
                        loc, warpId,
                        builder.create<arith::ConstantIndexOp>(loc,
                                                               allResSize)));
                auto warpRes = builder.create<memref::LoadOp>(
                    loc, sharedResMem, SmallVector<Value, 4>{index});
                Value newSum =
                    builder.create<arith::AddIOp>(loc, sum[0], warpRes);
                builder.create<memref::StoreOp>(loc, newSum, finalOutput,
                                                gramIndex[0]);
                builder.create<scf::YieldOp>(loc, ValueRange{newSum});
              });
        });
    rewriter.create<gpu::BarrierOp>(loc);
    leaveTritionOp(rewriter, histogramOp.getOperation());
    rewriter.replaceOp(histogramOp, finalOutput);
    return success();
  }
};

// Peel the layout/view casts that a producer lowering puts on a buffer it
// allocated, so the caller can see the real defining op.
static Value stripMemRefViews(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    if (isa<memref::ReinterpretCastOp, memref::CastOp, memref::ViewOp,
            memref::MemorySpaceCastOp, memref::SubViewOp>(def)) {
      value = def->getOperand(0);
      continue;
    }
    break;
  }
  return value;
}

// Lower the fused digit histogram.  When the source is already an L1 memdesc
// (the radix key buffer) the master subthread counts it in place; otherwise
// the key tensor is staged in shared memory first.  The builtin computes
// `(key >> shift) & (bins - 1)` inside the count loop, so no digit tile is
// materialized.
struct TTGCUHistogramOpLowering
    : SharedConversionPattern<triton::gcu::HistogramOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::gcu::HistogramOp histogramOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, histogramOp.getOperation());
    if (pTagPool.isExistInMap(histogramOp.getOperation()))
      pTagPool.releaseMap(histogramOp.getOperation());
    auto loc = histogramOp.getLoc();
    auto lastUser = userAnalysis.getLastUser(histogramOp.getResult());
    auto tag = pTagPool.getPrivateSyncTagInfo(histogramOp);
    auto resultType = histogramOp.getType();
    auto wrapResultType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(resultType));
    auto encoding = resultType.getEncoding();

    // `num_bins` is the single source of truth for the logical bin count.  It
    // stays independent of a future padded physical result buffer.  The digit
    // shift is part of the region and is recovered by gcu_compiler, so no
    // shift operand is threaded through this lowering.
    Value bins = adaptor.getNumBins();

    bool srcIsMemDesc =
        isa<triton::gpu::MemDescType>(histogramOp.getSrc().getType());
    Value keyMem;
    if (srcIsMemDesc) {
      // The key buffer already lives in L1; count it in place.
      keyMem = adaptor.getSrc();
    } else {
      auto inputType =
          dyn_cast<RankedTensorType>(histogramOp.getSrc().getType());
      if (!inputType) {
        histogramOp.emitError() << "fused histogram source must be a tensor "
                                   "or memdesc";
        return failure();
      }
      auto sharedInputTensorType = RankedTensorType::get(
          inputType.getShape(), inputType.getElementType(), encoding);
      keyMem = storeToSharedMem(rewriter, tag, sharedInputTensorType,
                                adaptor.getSrc(), false,
                                std::make_pair(histogramOp.getOperation(), -1),
                                userAnalysis, replaced2Origin);
    }

    // Pack a non-prefix mask into a linear byte-per-lane buffer: the counting
    // builtin runs on a single subthread and reads the mask linearly.  A prefix
    // mask was already folded into `size_in` by the fusion pass, so `mask` is
    // empty here for the sort.
    //
    // When one subthread owns every lane (a single-warp CTA, which is the
    // level-1 sort and the top-k shape) the packed tile fits a private stack
    // buffer: `memref.alloca` takes no shared-memory slot and needs no dealloc,
    // so the mask never goes through the L1 staging copy.  With several
    // subthreads each private copy only holds its own chunk while the count
    // loop reads the whole line, so the mask is still packed through L1.
    Value maskMem;
    if (Value mask = histogramOp.getMask()) {
      auto maskTensorType = dyn_cast<RankedTensorType>(mask.getType());
      auto maskMemrefType = dyn_cast<MemRefType>(adaptor.getMask().getType());
      if (!maskTensorType || !maskMemrefType) {
        histogramOp.emitError() << "fused histogram mask must be a tensor";
        return failure();
      }
      Value maskI8 = adaptor.getMask();
      if (maskMemrefType.getElementType().isInteger(1)) {
        // i1 memrefs are byte-per-lane at this stage; only the element type
        // has to change so the staging uses plain byte copies.
        auto i8Type = MemRefType::get(
            maskMemrefType.getShape(), rewriter.getI8Type(),
            maskMemrefType.getLayout(), maskMemrefType.getMemorySpace());
        auto ptr = rewriter.create<gcu::MemRefToPtrOp>(
            loc, gcu::PtrType::get(rewriter.getContext(), rewriter.getI1Type()),
            adaptor.getMask());
        maskI8 = rewriter.create<gcu::PtrToMemRefOp>(loc, i8Type, ptr);
      }
      auto maskStageType =
          RankedTensorType::get(maskTensorType.getShape(), rewriter.getI8Type(),
                                maskTensorType.getEncoding());
      // A private copy is only complete when a single subthread owns every
      // lane, and it is only worth a stack slot while it fits the private
      // buffer budget.  A larger mask keeps the L1 packing path: the count loop
      // still reads every lane, but from shared memory.
      //
      // This is the same predicate the fusion alloca analysis uses to decide
      // where the mask producer writes, so the two passes cannot disagree and
      // leave the lowering copying an alloca the fusion just created.
      bool maskPrivate = triton::gcu::fitsPrivateHistogramMask(maskTensorType);
      // The elementwise fusion lowering may already have written the mask into
      // a private stack buffer of its own (`memref.alloca`, linear, one byte
      // per lane).  Reuse it: staging again would add an L1 buffer on top of
      // the private one.
      Value maskAlloca =
          stripMemRefViews(stripUnrealizedConversionCastOp(maskI8));
      bool maskAlreadyPrivate =
          maskPrivate &&
          isa_and_nonnull<memref::AllocaOp>(maskAlloca.getDefiningOp());
      if (maskAlreadyPrivate) {
        maskMem = maskI8;
      } else if (maskPrivate) {
        // Same private-space buffer kind the `register` hint uses for the
        // counts: stack allocated, no shared-memory slot, no dealloc.
        auto allocaOp = rewriter.create<memref::AllocaOp>(
            loc, MemRefType::get({maskTensorType.getNumElements()},
                                 rewriter.getI8Type()));
        allocaOp.setAlignment(kOaccSizeInBytes);
        storeToSharedMemVector(rewriter, loc, maskI8, maskStageType,
                               allocaOp.getResult());
        maskMem = allocaOp.getResult();
      } else {
        maskMem =
            storeToSharedMem(rewriter, tag, maskStageType, maskI8, false,
                             std::make_pair(histogramOp.getOperation(), -1),
                             userAnalysis, replaced2Origin);
      }
    }

    // The digit chain always travels as the op's region.  gcu_compiler picks
    // the tuned MRADIX digit-shift builtin by extracting the shift from the
    // region, and otherwise lifts the region onto a full MRADIX vector, so the
    // digit tile is never materialised either way.
    //
    // The physical key buffer may be f32 while the region starts from the
    // corresponding i32 bits (top-k's `fpval_to_key` chain).  In that case the
    // region argument takes the buffer element type and a scalar bitcast at
    // the region entry feeds the existing i32 chain.
    Type keyElemTy = cast<MemRefType>(keyMem.getType()).getElementType();
    auto emitHistogram = [&](OpBuilder &builder, Value resultMem) {
      auto regionOp = builder.create<math_ext::HistogramOp>(
          loc, resultMem, keyMem, bins, adaptor.getSizeIn(), maskMem,
          /*use_mradix=*/builder.getUnitAttr());
      Region &srcRegion = histogramOp.getRegion();
      Block *dstBlock = new Block();
      regionOp.getBody().push_back(dstBlock);
      Value keyArg = dstBlock->addArgument(keyElemTy, loc);
      Type srcArgTy = srcRegion.front().getArgument(0).getType();
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToEnd(dstBlock);
      if (srcArgTy != keyElemTy) {
        // Both sides are 32-bit by the op verifier; this is the f32 key ->
        // i32 digit bridge.
        keyArg = builder.create<arith::BitcastOp>(loc, srcArgTy, keyArg);
      }
      IRMapping mapping;
      mapping.map(srcRegion.front().getArgument(0), keyArg);
      for (Operation &nested : srcRegion.front().without_terminator())
        builder.clone(nested, mapping);
      auto srcYield =
          cast<triton::gcu::YieldOp>(srcRegion.front().getTerminator());
      builder.create<math_ext::YieldOp>(
          loc, ValueRange{mapping.lookupOrDefault(srcYield.getOperand(0))});
    };

    // A single-owner (replicated) result means every subthread holds the whole
    // bin vector, so it can count straight into its private buffer instead of
    // staging the counts in shared memory and broadcasting them back.  This
    // drops the DMA round trip and the CTA barriers on every radix pass.
    bool singleOwner = triton::gcu::getTotalElemsPerThread(resultType) ==
                       static_cast<unsigned>(resultType.getNumElements());
    if (singleOwner) {
      // A `tt.memory_space("register")` hint on the histogram asks for a
      // private stack buffer instead of a slice of the private pool.  The
      // buffer is one full OACC line wide, so the counting builtin leaves the
      // radix unit with a single 512B vector store while the cumsum still reads
      // back plain i32 elements; SROA vector-promotes the pair, which removes
      // the whole 32-bin count round trip from every radix pass.  The counting
      // op is given the full-width backing buffer (so its `size_out` covers the
      // whole line and the builtin can drain it with one vector store); the
      // value that replaces the Triton op is a 32-wide view of the head.
      Value priv;
      Value backing;
      bool useRegisterAlloca = histogramOp->hasAttr(kTleResultInAlloca);
      if (useRegisterAlloca)
        backing = allocOaccLine(rewriter, loc, wrapResultType.getElementType(),
                                wrapResultType.getNumElements());
      if (backing) {
        priv = oaccLineView(rewriter, loc, backing, wrapResultType);
        if (!priv)
          backing = Value();
      }
      if (!backing) {
        // Anchor the dealloc on the real consumer (the scan that reads the
        // counts to build the prefixes), not on the histogram op: the counts
        // are still read after this op, so a dealloc placed here let the
        // allocator hand the slot straight to the prefix buffer and the
        // kernel only stayed correct because the 32 reads happened before the
        // first prefix write.
        priv = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                           replaced2Origin, wrapResultType);
        backing = priv;
      }
      emitHistogram(rewriter, backing);
      leaveTritionOp(rewriter, histogramOp.getOperation());
      rewriter.replaceOp(histogramOp, priv);
      return success();
    }

    auto smemResultType =
        MemRefType::get(resultType.getShape(), wrapResultType.getElementType(),
                        AffineMap{}, rewriter.getI64IntegerAttr(2));
    auto smemResMem = syncAllocOp(
        rewriter, loc, std::make_pair(histogramOp.getOperation(), -1),
        userAnalysis, replaced2Origin, smemResultType);

    // The in-place path relies on the TLE barrier already inserted before the
    // original local-pointers load (and on the scatter's after-fence), so no
    // extra CTA barrier is needed here.

    auto masterWarpId = getMasterThreadId(histogramOp.getOperation());
    auto isMasterThread = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::eq,
        rewriter.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x),
        rewriter.create<arith::ConstantIndexOp>(loc, masterWarpId));
    rewriter.create<scf::IfOp>(loc, isMasterThread,
                               [&](OpBuilder &builder, Location loc) {
                                 emitHistogram(builder, smemResMem);
                                 builder.create<scf::YieldOp>(loc);
                               });
    rewriter.create<gpu::BarrierOp>(loc);

    auto finalOutput = loadFromSharedMem(
        rewriter, tag, resultType, smemResMem, false, lastUser,
        std::make_pair(nullptr, -1), userAnalysis, replaced2Origin);
    rewriter.create<gpu::BarrierOp>(loc);
    leaveTritionOp(rewriter, histogramOp.getOperation());
    rewriter.replaceOp(histogramOp, finalOutput);
    return success();
  }
};
struct GCULoadOpLowering : SharedConversionPattern<triton::gcu::LoadOp> {
  using SharedConversionPattern::SharedConversionPattern;

  static bool needsTransposeForLoad(triton::gcu::LoadOp loadOp) {
    int64_t rank = loadOp.getType().getRank();
    auto hint = loadOp.getOrderHint();
    int64_t hint_size = static_cast<int64_t>(hint.size());

    SmallVector<int32_t> order_hint;
    for (int64_t i = 0; i < rank; ++i)
      order_hint.push_back(hint_size == 0 ? Dynamic_stride_symbol : hint[i]);

    bool bDynamicStride = false;
    for (int64_t i = 0; i < rank; ++i) {
      if (order_hint[i] == Dynamic_stride_symbol)
        bDynamicStride = true;
    }

    bool bReshape = true;
    for (int64_t i = 0; i < rank; ++i) {
      if ((order_hint[i] == 0 && !bDynamicStride) ||
          (order_hint[i] == 1 && bDynamicStride)) {
        bReshape = false;
        break;
      }
    }

    if (bReshape && rank < 4) {
      if (bDynamicStride) {
        order_hint.push_back(1);
      } else {
        for (int64_t i = 0; i < rank; ++i)
          order_hint[i]--;
        order_hint.push_back(rank);
      }
      rank += 1;
    }

    if (rank == 2 && bDynamicStride) {
      if (order_hint[1] == 1) {
        order_hint[0] = 0;
        bDynamicStride = false;
      } else if (order_hint[0] == 1) {
        order_hint[1] = 0;
        bDynamicStride = false;
      }
    }

    if (bDynamicStride)
      return true;

    for (int64_t i = 0; i < rank; ++i) {
      if (order_hint[i] != i)
        return true;
    }
    return false;
  }

  LogicalResult
  matchAndRewrite(triton::gcu::LoadOp loadOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, loadOp.getOperation());
    if (pTagPool.isExistInMap(loadOp.getOperation())) {
      pTagPool.releaseMap(loadOp.getOperation());
    }
    auto loc = loadOp.getLoc();
    auto loadType = loadOp.getType();

    if (!isa<TensorType>(loadType))
      return failure();

    auto originOp = loadOp.getOperation();
    if (replaced2Origin.count(originOp) != 0) {
      originOp = replaced2Origin[originOp];
    }
    auto lastUser = userAnalysis.getLastUser(originOp->getResults()[0]);
    auto firstUser = userAnalysis.getFirstUser(originOp->getResults()[0]);

    auto resultType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(loadType));
    Value output = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                               replaced2Origin, resultType);

    // Matrix load
    auto matrixLoadMode = getMatrixLoadMode(loadOp);
    if (matrixLoadMode == kAccLoadGlobal && needsTransposeForLoad(loadOp)) {
      // if (matrixLoadMode == kAccLoadGlobal) {
      matrixLoadMode = kAccLoadLocal;
      forEachAccDotOrMatmul(loadOp.getResult(), [&](Operation *op) {
        op->setAttr(kAccLoad,
                    StringAttr::get(rewriter.getContext(), kAccLoadLocal));
      });
    }
    if (matrixLoadMode == kAccLoadGlobal) {
      ConfigMatrixLoad(rewriter, loc, loadOp, output, adaptor.getPtr(),
                       adaptor.getShape(), adaptor.getStrides(),
                       adaptor.getOffsets(), false);
      leaveTritionOp(rewriter, loadOp.getOperation());
      rewriter.replaceOp(loadOp, output);
      return success();
    }

    // Dma load
    auto zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    auto elemType = loadOp.getPtr().getType().getElementType();
    bool IsShareOutput = false; // output is shared layout
    if (auto tType = dyn_cast<RankedTensorType>(loadType))
      if (mlir::isa<triton::gpu::SharedEncodingTrait>(tType.getEncoding()))
        IsShareOutput = true;

    triton::gcu::TagInfo tag;
    if (IsShareOutput) {
      tag = pTagPool.getSharedSyncTagInfo(loadOp);
    } else {
      if (firstUser.first != nullptr) {
        tag = pTagPool.tryGetPrivateAsyncTagInfo(loadOp);
      } else {
        tag = pTagPool.getPrivateSyncTagInfo(loadOp);
      }
    }
    if (tag.isAsync()) {
      pTagPool.setMap(firstUser.first, tag);
    }

    auto defaultValue =
        loadOp.getDefaultValue()
            ? adaptor.getDefaultValue()
            : triton::gcu::createConstantZero(rewriter, loc, elemType);

    // workaround for offset > tensor dims
    int64_t rank = resultType.getRank();
    Value shapeCheck = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sgt, adaptor.getShape()[0], zero);
    for (unsigned i = 1; i < rank; ++i) {
      auto dimCheck = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::sgt, adaptor.getShape()[i], zero);
      shapeCheck = rewriter.create<arith::AndIOp>(loc, shapeCheck, dimCheck);
    }

    auto total_size =
        rewriter
            .create<scf::IfOp>(
                loc, shapeCheck,
                [&](OpBuilder builder, Location loc) {
                  Value load_size = zero;
                  load_size = ConfigGcuLoad(
                      builder, loc, output, loadOp, resultType,
                      adaptor.getPtr(), adaptor.getStrides(),
                      adaptor.getShape(), defaultValue, tag, IsShareOutput,
                      adaptor.getOffsets(), &pTagPool);
                  builder.create<scf::YieldOp>(loc, ValueRange{load_size});
                },
                [&](OpBuilder &builder, Location loc) {
                  auto totalNumElems =
                      triton::gcu::getTotalElemsPerThread(loadType);
                  doMemset(builder, tag, loadOp, output, defaultValue,
                           totalNumElems);
                  if (triton::gcu::get_bool_env("TRITON_GCU_DEBUG")) {
                    std::string locStr = "[warning]: load offset is out of "
                                         "range for tensor. loc";
                    if (auto fileLineColLoc = dyn_cast<FileLineColLoc>(loc)) {
                      llvm::StringRef filename = fileLineColLoc.getFilename();
                      locStr += filename.str();
                      locStr += ":";
                      locStr += std::to_string(fileLineColLoc.getLine());
                    }
                    builder.create<gpu::PrintfOp>(loc, locStr, ValueRange{});
                  }
                  builder.create<scf::YieldOp>(loc, ValueRange{zero});
                })
            .getResult(0);
    if (IsShareOutput) {
      auto masterWarpId = getMasterThreadId(loadOp.getOperation());
      auto isMasterThread = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::eq,
          rewriter.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x),
          rewriter.create<arith::ConstantIndexOp>(loc, masterWarpId));
      auto isAll =
          rewriter.create<arith::AndIOp>(loc, isMasterThread, shapeCheck);
      rewriter.create<scf::IfOp>(
          loc, isAll, [&](OpBuilder builder, Location loc) {
            WaitGcuLoadStore(builder, loc, tag, total_size);
            builder.create<scf::YieldOp>(loc);
          });
      rewriter.create<gpu::BarrierOp>(loc);
    } else {
      auto ip = rewriter.saveInsertionPoint();
      if (tag.isAsync()) {
        rewriter.setInsertionPoint(firstUser.first);
      }
      rewriter.create<scf::IfOp>(
          loc, shapeCheck, [&](OpBuilder builder, Location loc) {
            WaitGcuLoadStore(builder, loc, tag, total_size);
            builder.create<scf::YieldOp>(loc);
          });
      rewriter.restoreInsertionPoint(ip);
    }

    leaveTritionOp(rewriter, loadOp.getOperation());
    rewriter.replaceOp(loadOp, output);
    return success();
  }
};

/// Recover the buffer a store pointer addresses when that buffer is a
/// shared-memory view: the memdesc before the conversion rewrites the pointer
/// chain, or the memref it lowers to (MemDescToPtrOpLowering emits
/// memref2ptr for an identity layout and extract_aligned_pointer_as_index +
/// get_memref_offset for a strided one). Returns a null Value for any other
/// pointer, e.g. a kernel argument or a global-memory base.
static Value traceStoreDestBuffer(Value ptr, unsigned depth = 0) {
  if (!ptr || depth > 64 || isa<BlockArgument>(ptr))
    return nullptr;
  Operation *def = ptr.getDefiningOp();
  if (!def)
    return nullptr;
  if (auto mdToPtr = dyn_cast<triton::gcu::MemDescToPtrOp>(def))
    return mdToPtr.getSrc();
  if (auto memrefToPtr = dyn_cast<gcu::MemRefToPtrOp>(def))
    return memrefToPtr.getMemref();
  if (auto aligned = dyn_cast<memref::ExtractAlignedPointerAsIndexOp>(def))
    return aligned.getSource();
  if (auto memrefOffset = dyn_cast<gcu::GetMemRefOffsetOp>(def))
    return memrefOffset.getMemref();
  if (isa<triton::gcu::IntToPtrOp, triton::gcu::PtrToIntOp, triton::IntToPtrOp,
          triton::PtrToIntOp, gcu::IntToPtrOp, gcu::PtrToIntOp,
          arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
          arith::ExtUIOp, arith::TruncIOp>(def))
    return traceStoreDestBuffer(def->getOperand(0), depth + 1);
  if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def)) {
    // Integer offset arithmetic: only one operand is pointer-derived.
    for (Value operand : def->getOperands())
      if (Value buffer = traceStoreDestBuffer(operand, depth + 1))
        return buffer;
  }
  return nullptr;
}

/// Whether a DTE can write `buffer` as one dense tile at its base address.
///
/// The lowered DTE call is given the destination base address and the tile
/// extents, never the strides (see GCUDTEAsyncOpLowering), so a destination
/// buffer whose layout is not dense row-major - a view such as
/// `subslice(0, S, dim=1)` of an (M, N) buffer with S < N, or a strided memref
/// - would be written as one block at the base and land in the wrong rows.
/// A buffer with dynamic strides (e.g. a GMEM pointer wrapped as a memref) is
/// not provably non-dense and is not rejected here.
static bool isContiguousDteStoreDest(Value buffer) {
  if (isa<triton::gpu::MemDescType>(buffer.getType()))
    return isContiguousMemDescView(buffer);
  auto memrefTy = dyn_cast<MemRefType>(buffer.getType());
  if (!memrefTy)
    return true;
  for (int64_t stride : memrefTy.getStridesAndOffset().first)
    if (ShapedType::isDynamic(stride))
      return true;
  return isContiguousRowMajor(memrefTy);
}

struct GCUStoreOpLowering : SharedConversionPattern<triton::gcu::StoreOp> {
  // Published OACC accumulator buffers, keyed by original loop result; see
  // gcu::AccPublishContext. Used on Triton 3.5 so accumulator reads target the
  // local buffer TTDotOpLowering published, which the conversion mapping
  // cannot deliver to consumers legalized later.
  AccPublishContext &accPublishContext;

  GCUStoreOpLowering(const TypeConverter &converter, MLIRContext *ctx,
                     triton::gcu::FirstLastUserAnalysis &userAnalysis,
                     std::map<Operation *, Operation *> &replaced2Origin,
                     triton::gcu::DTETagPool &pTagPool,
                     AccPublishContext &accPublishContext)
      : SharedConversionPattern(converter, ctx, userAnalysis, replaced2Origin,
                                pTagPool),
        accPublishContext(accPublishContext) {}

  static bool needsTransposeForStore(triton::gcu::StoreOp storeOp) {
    int64_t rank = storeOp.getValue().getType().getRank();
    auto hint = storeOp.getOrderHint();
    int64_t hint_size = static_cast<int64_t>(hint.size());

    SmallVector<int32_t> order_hint;
    for (int64_t i = 0; i < rank; ++i)
      order_hint.push_back(hint_size == 0 ? Dynamic_stride_symbol : hint[i]);

    bool bDynamicStride = false;
    for (int64_t i = 0; i < rank; ++i) {
      if (order_hint[i] == Dynamic_stride_symbol)
        bDynamicStride = true;
    }

    bool bReshape = true;
    for (int64_t i = 0; i < rank; ++i) {
      if ((order_hint[i] == 0 && !bDynamicStride) ||
          (order_hint[i] == 1 && bDynamicStride)) {
        bReshape = false;
        break;
      }
    }

    if (bReshape) {
      if (bDynamicStride) {
        order_hint.push_back(1);
      } else {
        for (int64_t i = 0; i < rank; ++i)
          order_hint[i]--;
        order_hint.push_back(rank);
      }
      rank += 1;
    }

    if (rank == 2 && bDynamicStride) {
      if (order_hint[1] == 1) {
        order_hint[0] = 0;
        bDynamicStride = false;
      } else if (order_hint[0] == 1) {
        order_hint[1] = 0;
        bDynamicStride = false;
      }
    }

    if (bDynamicStride)
      return true;

    for (int64_t i = 0; i < rank; ++i) {
      if (order_hint[i] != i)
        return true;
    }
    return false;
  }

  LogicalResult
  matchAndRewrite(triton::gcu::StoreOp storeOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value destBuffer = traceStoreDestBuffer(storeOp.getPtr());
    if (destBuffer && !isContiguousDteStoreDest(destBuffer))
      return storeOp.emitOpError()
             << "cannot store to " << destBuffer.getType()
             << ": the destination view is not contiguous, and a DTE can only "
                "write a dense, row-major tile at the view base. Slice only "
                "the outermost dimension (subslice(start, len, dim=0)) or use "
                ".slot() so that the destination view stays contiguous";
    enterTritionOp(rewriter, storeOp.getOperation());
    auto loc = storeOp.getLoc();

    // Matrix store
    Value srcValue = stripUnrealizedConversionCastOp(adaptor.getValue());
    if (failed(resolveAccumulatorOperand(storeOp.getValue(), srcValue,
                                         accPublishContext)))
      return rewriter.notifyMatchFailure(
          storeOp, "expected OACC publish buffer is not yet available");
    Value storeValue = srcValue;
    auto remap = [&](Value value) { return rewriter.getRemappedValue(value); };
    if (useMatrixStore(storeOp, storeValue, remap)) {
      bool hasTrans = needsTransposeForStore(storeOp);
      // hasTrans = true;
      Value dstPtr = adaptor.getPtr();
      auto dstPtrElemTy = storeOp.getPtr().getType().getElementType();
      if (hasTrans) {
        // Copy accumulator to a local buffer, then DMA to global
        auto lastUser = userAnalysis.getLastUser(storeOp.getValue());
        auto storeInMemRefType = dyn_cast<MemRefType>(storeValue.getType());
        auto dotOutMemRefType =
            MemRefType::get(storeInMemRefType.getShape(), dstPtrElemTy);
        auto dotOut = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                                  replaced2Origin, dotOutMemRefType);
        auto dotOutPtrType = gcu::PtrType::get(
            rewriter.getContext(), dotOutMemRefType.getElementType());
        dstPtr =
            rewriter.create<gcu::MemRefToPtrOp>(loc, dotOutPtrType, dotOut);
        storeValue = dotOut;
      }

      ConfigMatrixStore(rewriter, loc, storeOp, srcValue, dstPtr,
                        adaptor.getShape(), adaptor.getStrides(),
                        adaptor.getOffsets(), hasTrans);
      if (!hasTrans) {
        leaveTritionOp(rewriter, storeOp.getOperation());
        rewriter.eraseOp(storeOp);
        return success();
      }
    }

    // DMA only supports same element type transfers
    auto valElemTy =
        dyn_cast<MemRefType>(storeValue.getType()).getElementType();
    auto ptrElemTy = storeOp.getPtr().getType().getElementType();
    if (valElemTy != ptrElemTy) {
      return storeOp.emitOpError()
             << "DMA store requires matching element types, got value="
             << valElemTy << " ptr=" << ptrElemTy;
    }

    // Dma store
    if (pTagPool.isExistInMap(storeOp.getOperation())) {
      pTagPool.releaseMap(storeOp.getOperation());
    }
    bool isLastOp = true;
    mlir::Operation *nextOp = storeOp.getOperation()->getNextNode();
    while (!nextOp->hasTrait<mlir::OpTrait::IsTerminator>()) {
      if (mlir::isa<triton::gcu::StoreOp>(nextOp) ||
          mlir::isa<triton::gcu::LoadOp>(nextOp) ||
          mlir::isa<triton::LoadOp>(nextOp) ||
          mlir::isa<triton::StoreOp>(nextOp)) {
        /// Transmit synchronously data
        /// Store ptrA Value1  *** Can't be a asynchronous
        /// Store ptrA Value2
        isLastOp = true;
        break;
      }
      if (!mlir::isa<memref::DeallocOp>(nextOp)) {
        isLastOp = false;
      }
      if (isa<gcu::ProducerCommitOp, triton::gcuws::ProducerCommitOp>(nextOp)) {
        assert(storeOp->getParentOfType<gcu::WarpSpecializeOp>() != nullptr);
        isLastOp = true;
        break;
      }
      nextOp = nextOp->getNextNode();
    }

    auto storeType = storeOp.getValue().getType();
    if (!isa<TensorType>(storeType))
      return failure();

    auto zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    auto storeValueType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(storeType));

    auto tag = isLastOp ? pTagPool.getPrivateSyncTagInfo(storeOp)
                        : pTagPool.tryGetPrivateAsyncTagInfo(storeOp);
    if (tag.isAsync()) {
      auto &lastOp = storeOp.getOperation()->getBlock()->back();
      pTagPool.setMap(&lastOp, tag);
    }
    // workaround for offset > tensor dims
    int64_t rank = storeType.getRank();
    Value shapeCheck = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sgt, adaptor.getShape()[0], zero);
    for (unsigned i = 1; i < rank; ++i) {
      auto dimCheck = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::sgt, adaptor.getShape()[i], zero);
      shapeCheck = rewriter.create<arith::AndIOp>(loc, shapeCheck, dimCheck);
    }
    auto total_size =
        rewriter
            .create<scf::IfOp>(
                loc, shapeCheck,
                [&](OpBuilder builder, Location loc) {
                  auto store_size = ConfigGcuStore(
                      rewriter, loc, storeValue, storeOp, storeValueType,
                      adaptor.getPtr(), adaptor.getStrides(),
                      adaptor.getShape(), adaptor.getOffsets(), tag);
                  builder.create<scf::YieldOp>(loc, ValueRange{store_size});
                },
                [&](OpBuilder &builder, Location loc) {
                  if (triton::gcu::get_bool_env("TRITON_GCU_DEBUG")) {
                    std::string locStr = "[warning]: store offset is out of "
                                         "range for tensor. loc:";
                    if (auto fileLineColLoc = dyn_cast<FileLineColLoc>(loc)) {
                      llvm::StringRef filename = fileLineColLoc.getFilename();
                      locStr += filename.str();
                      locStr += ":";
                      locStr += std::to_string(fileLineColLoc.getLine());
                    }
                    builder.create<gpu::PrintfOp>(loc, locStr, ValueRange{});
                  }
                  builder.create<scf::YieldOp>(loc, ValueRange{zero});
                })
            .getResult(0);
    auto isNotZero = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ne, total_size, zero);

    if (tag.isAsync()) {
      auto &lastOp = storeOp.getOperation()->getBlock()->back();
      auto ip = rewriter.saveInsertionPoint();
      rewriter.setInsertionPoint(&lastOp);
      auto ifOp = rewriter.create<scf::IfOp>(
          loc, isNotZero, [&](OpBuilder builder, Location loc) {
            WaitGcuLoadStore(builder, loc, tag, total_size);
            builder.create<scf::YieldOp>(loc);
          });
      rewriter.restoreInsertionPoint(ip);
      moveDeallocOp(rewriter, storeValue, ifOp, 0);
    } else {
      rewriter.create<scf::IfOp>(
          loc, isNotZero, [&](OpBuilder builder, Location loc) {
            WaitGcuLoadStore(builder, loc, tag, total_size);
            builder.create<scf::YieldOp>(loc);
          });
    }

    leaveTritionOp(rewriter, storeOp.getOperation());
    rewriter.eraseOp(storeOp);
    return success();
  }
};

struct TTGAssertOpLowering : SharedConversionPattern<triton::gcu::AssertOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::gcu::AssertOp assertOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (pTagPool.isExistInMap(assertOp.getOperation())) {
      pTagPool.releaseMap(assertOp.getOperation());
    }
    auto loc = assertOp.getLoc();

    auto condition = adaptor.getCondition();
    auto message = assertOp.getMessage();
    auto file = assertOp.getFile();
    auto func = assertOp.getFunc();
    auto line = assertOp.getLine();

    // Create gcu.assert op
    rewriter.create<gcu::AssertOp>(loc, condition, message, file, func, line);
    rewriter.eraseOp(assertOp);
    return success();
  }
};

struct TTBroadcastOpLowering : SharedConversionPattern<triton::BroadcastOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::BroadcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto srcType = op.getSrc().getType();
    auto resultType = op.getType();
    auto rank = srcType.getRank();
    auto wrapSrcType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(srcType));
    auto wrapResultType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(resultType));
    auto elementType = wrapResultType.getElementType();

    auto loc = op.getLoc();
    auto tag = pTagPool.getPrivateSyncTagInfo(op);
    auto lastUser =
        userAnalysis.getLastUser(op.getOperation()->getResults()[0]);

    auto srcTy = dyn_cast<RankedTensorType>(srcType);
    auto dstTy = dyn_cast<RankedTensorType>(resultType);
    if ((!srcTy) || (!dstTy)) {
      assert(false && "srcTy or dstTy not a RankedTensorType");
    }
    auto srcLayout = srcTy.getEncoding();
    auto dstLayout = dstTy.getEncoding();

    DenseSet<unsigned> broadcastedAxies;
    for (unsigned i = 0; i < rank; ++i) {
      if (srcType.getDimSize(i) != resultType.getDimSize(i)) {
        if (wrapSrcType.getShape()[i] != wrapResultType.getShape()[i]) {
          broadcastedAxies.insert(i);
        }
      }
    }
    // broadcast per thread
    if (srcLayout == dstLayout) {
      auto broadcastedAxiesNum = broadcastedAxies.size();
      if (broadcastedAxiesNum == 0) {
        leaveTritionOp(rewriter, op.getOperation());
        rewriter.replaceOp(op, adaptor.getSrc());
        return success();
      }
      ArrayRef<int64_t> srcShape = wrapSrcType.getShape();
      auto src_input = adaptor.getSrc();
      auto output = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                                replaced2Origin, wrapResultType);
      SmallVector<int64_t> broadcastShape(rank, 1);
      for (unsigned i = 0; i < rank; ++i)
        broadcastShape[i] = srcShape[i];
      unsigned idx = 0;
      for (auto dim : broadcastedAxies) {
        auto temp_out = output;
        if (idx != broadcastedAxiesNum - 1) {
          broadcastShape[dim] = wrapResultType.getDimSize(dim);
          auto memrefType = MemRefType::get(broadcastShape, elementType);
          temp_out =
              syncAllocOp(rewriter, loc, std::make_pair(op.getOperation(), -1),
                          userAnalysis, replaced2Origin, memrefType);
        }

        auto src = src_input;
        auto dst = temp_out;
        if (rank > 3) { // reshape to rank 3 to broadcast
          ArrayRef<int64_t> beforeSrcShapes =
              dyn_cast<MemRefType>(src_input.getType()).getShape();
          ArrayRef<int64_t> beforeDstShapes =
              dyn_cast<MemRefType>(temp_out.getType()).getShape();
          SmallVector<int64_t> afterSrcShapes;
          SmallVector<int64_t> afterDstShapes;
          if (dim > 0) {
            int64_t tShape = std::accumulate(beforeSrcShapes.begin(),
                                             beforeSrcShapes.begin() + dim, 1,
                                             std::multiplies<int64_t>());
            afterSrcShapes.push_back(tShape);
          }
          afterSrcShapes.push_back(beforeSrcShapes[dim]);
          int64_t tShape = std::accumulate(beforeSrcShapes.begin() + dim + 1,
                                           beforeSrcShapes.end(), 1,
                                           std::multiplies<int64_t>());
          afterSrcShapes.push_back(tShape);
          if (dim > 0) {
            int64_t tShape = std::accumulate(beforeDstShapes.begin(),
                                             beforeDstShapes.begin() + dim, 1,
                                             std::multiplies<int64_t>());
            afterDstShapes.push_back(tShape);
          }
          afterDstShapes.push_back(beforeDstShapes[dim]);
          tShape = std::accumulate(beforeDstShapes.begin() + dim + 1,
                                   beforeDstShapes.end(), 1,
                                   std::multiplies<int64_t>());
          afterDstShapes.push_back(tShape);

          auto afterSrcMemrefType =
              MemRefType::get(afterSrcShapes, elementType);
          auto afterDstMemrefType =
              MemRefType::get(afterDstShapes, elementType);

          auto [srcStrides, srcOffset] =
              afterSrcMemrefType.getStridesAndOffset();
          src = rewriter.create<memref::ReinterpretCastOp>(
              loc, afterSrcMemrefType, src_input, srcOffset, afterSrcShapes,
              srcStrides);
          auto [dstStrides, dstOffset] =
              afterDstMemrefType.getStridesAndOffset();
          dst = rewriter.create<memref::ReinterpretCastOp>(
              loc, afterDstMemrefType, temp_out, dstOffset, afterDstShapes,
              dstStrides);
        }
        auto totalNumElems = triton::gcu::getTotalElemsPerThread(srcType);
        rewriter.create<memref_ext::BroadcastStartOp>(
            loc, dst, src, tag.getTag(), ValueRange{tag.getIdx()});
        rewriter.create<memref::DmaWaitOp>(
            loc, tag.getTag(), ValueRange{tag.getIdx()},
            rewriter.create<arith::ConstantIndexOp>(loc, totalNumElems));

        src_input = temp_out;
        idx++;
      }
      leaveTritionOp(rewriter, op.getOperation());
      rewriter.replaceOp(op, output);
      return success();
    }
    // move source to shared memory
    auto sharedSrc = storeToSharedMem(
        rewriter, tag, srcType, adaptor.getSrc(), false,
        std::make_pair(op.getOperation(), -1), userAnalysis, replaced2Origin);
    auto mergedResultType =
        MemRefType::get(resultType.getShape(), elementType, AffineMap{},
                        rewriter.getI64IntegerAttr(2) /*shared memory*/);
    auto mergedOutput =
        syncAllocOp(rewriter, loc, std::make_pair(op.getOperation(), -1),
                    userAnalysis, replaced2Origin, mergedResultType);
    auto totalNumElems = triton::gcu::getTotalElemsPerThread(srcType);
    // broadcast in thread 0
    auto masterWarpId = getMasterThreadId(op.getOperation());
    auto isMasterThread = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::eq,
        rewriter.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x),
        rewriter.create<arith::ConstantIndexOp>(loc, masterWarpId));
    ArrayRef<int64_t> srcShape = srcType.getShape();
    auto src_input = sharedSrc;

    SmallVector<int64_t> broadcastShape(rank, 1);
    for (unsigned i = 0; i < rank; ++i)
      broadcastShape[i] = srcShape[i];

    unsigned idx = 0;
    for (auto dim : broadcastedAxies) {
      auto temp_out = mergedOutput;
      if (idx != broadcastedAxies.size() - 1) {
        broadcastShape[dim] = resultType.getDimSize(dim);
        auto tempMemrefType =
            MemRefType::get(broadcastShape, elementType, AffineMap{},
                            rewriter.getI64IntegerAttr(2) /*shared memory*/);
        temp_out =
            syncAllocOp(rewriter, loc, std::make_pair(op.getOperation(), -1),
                        userAnalysis, replaced2Origin, tempMemrefType);
      }

      auto src = src_input;
      auto dst = temp_out;
      if (rank > 3) { // reshape to rank 3 to broadcast
        ArrayRef<int64_t> beforeSrcShapes =
            dyn_cast<MemRefType>(src_input.getType()).getShape();
        ArrayRef<int64_t> beforeDstShapes =
            dyn_cast<MemRefType>(temp_out.getType()).getShape();
        SmallVector<int64_t> afterSrcShapes;
        SmallVector<int64_t> afterDstShapes;

        int64_t tShape = std::accumulate(beforeSrcShapes.begin(),
                                         beforeSrcShapes.begin() + dim, 1,
                                         std::multiplies<int64_t>());
        afterSrcShapes.push_back(tShape);
        afterSrcShapes.push_back(beforeSrcShapes[dim]);
        tShape = std::accumulate(beforeSrcShapes.begin() + dim + 1,
                                 beforeSrcShapes.end(), 1,
                                 std::multiplies<int64_t>());
        afterSrcShapes.push_back(tShape);

        tShape = std::accumulate(beforeDstShapes.begin(),
                                 beforeDstShapes.begin() + dim, 1,
                                 std::multiplies<int64_t>());
        afterDstShapes.push_back(tShape);
        afterDstShapes.push_back(beforeDstShapes[dim]);
        tShape = std::accumulate(beforeDstShapes.begin() + dim + 1,
                                 beforeDstShapes.end(), 1,
                                 std::multiplies<int64_t>());
        afterDstShapes.push_back(tShape);

        auto afterSrcMemrefType =
            MemRefType::get(afterSrcShapes, elementType, AffineMap{},
                            rewriter.getI64IntegerAttr(2) /*shared memory*/);
        auto afterDstMemrefType =
            MemRefType::get(afterDstShapes, elementType, AffineMap{},
                            rewriter.getI64IntegerAttr(2) /*shared memory*/);

        auto [srcStrides, srcOffset] = afterSrcMemrefType.getStridesAndOffset();
        src = rewriter.create<memref::ReinterpretCastOp>(
            loc, afterSrcMemrefType, src_input, srcOffset, afterSrcShapes,
            srcStrides);
        auto [dstStrides, dstOffset] = afterDstMemrefType.getStridesAndOffset();
        dst = rewriter.create<memref::ReinterpretCastOp>(
            loc, afterDstMemrefType, temp_out, dstOffset, afterDstShapes,
            dstStrides);
      }

      rewriter.create<scf::IfOp>(
          loc, isMasterThread, [&](OpBuilder &rewriter, Location loc) {
            rewriter.create<memref_ext::BroadcastStartOp>(
                loc, dst, src, tag.getTag(), ValueRange{tag.getIdx()});
            rewriter.create<memref::DmaWaitOp>(
                loc, tag.getTag(), ValueRange{tag.getIdx()},
                rewriter.create<arith::ConstantIndexOp>(loc, totalNumElems));
            rewriter.create<scf::YieldOp>(loc);
          });
      src_input = temp_out;
      idx++;
    }
    rewriter.create<gpu::BarrierOp>(loc);
    // read back
    auto output = loadFromSharedMem(
        rewriter, tag, resultType, mergedOutput, false, lastUser,
        std::make_pair(nullptr, -1), userAnalysis, replaced2Origin);
    leaveTritionOp(rewriter, op.getOperation());
    rewriter.replaceOp(op, output);
    return success();
  }
};

struct TTExpandDimsOpLowering : SharedConversionPattern<triton::ExpandDimsOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ExpandDimsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    auto resultType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(op.getType()));
    auto srcNumElems = triton::gcu::getElemsPerThread(op.getSrc().getType());
    auto dstNumElems = triton::gcu::getElemsPerThread(op.getType());

    srcNumElems.insert(srcNumElems.begin() + op.getAxis(), 1);

    // noop expand dims
    if (srcNumElems == dstNumElems) {
      auto [strides, offset] = resultType.getStridesAndOffset();
      auto output = rewriter.create<memref::ReinterpretCastOp>(
          loc, resultType, adaptor.getSrc(), offset, resultType.getShape(),
          strides);
      leaveTritionOp(rewriter, op.getOperation());
      rewriter.replaceOp(op, output);
      return success();
    }
    auto type = op.getType();
    auto lastUser =
        userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
    auto tag = pTagPool.getPrivateSyncTagInfo(op);
    auto srcType = dyn_cast<TensorType>(op.getSrc().getType());
    auto resMemType =
        MemRefType::get(type.getShape(), resultType.getElementType(),
                        AffineMap{}, rewriter.getI64IntegerAttr(2));
    // move source to shared memory
    auto sharedSrc = storeToSharedMem(
        rewriter, tag, srcType, adaptor.getSrc(), false,
        std::make_pair(op.getOperation(), -1), userAnalysis, replaced2Origin);
    auto [strides, offset] = resMemType.getStridesAndOffset();
    auto result = rewriter.create<memref::ReinterpretCastOp>(
        loc, resMemType, sharedSrc, offset, type.getShape(), strides);
    // copy back outputs
    Value output = loadFromSharedMem(rewriter, tag, op.getType(), result, false,
                                     lastUser, std::make_pair(nullptr, -1),
                                     userAnalysis, replaced2Origin);
    leaveTritionOp(rewriter, op.getOperation());
    rewriter.replaceOp(op, output);
    return success();
  }
};

struct TTReshapeOpLowering : SharedConversionPattern<triton::ReshapeOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ReshapeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    auto resultType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(op.getType()));

    if (!triton::gcu::isExpensiveView(op)) {
      auto [strides, offset] = resultType.getStridesAndOffset();
      auto output = rewriter.create<memref::ReinterpretCastOp>(
          loc, resultType, adaptor.getSrc(), offset, resultType.getShape(),
          strides);
      leaveTritionOp(rewriter, op.getOperation());
      rewriter.replaceOp(op, output);
      return success();
    }

    auto type = op.getType();

    auto tag = pTagPool.getPrivateSyncTagInfo(op);
    auto srcType = dyn_cast<TensorType>(op.getSrc().getType());
    // move source to shared memory
    auto lastUser =
        userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
    auto sharedSrc = storeToSharedMem(
        rewriter, tag, srcType, adaptor.getSrc(), false,
        std::make_pair(op.getOperation(), -1), userAnalysis, replaced2Origin);
    auto resMemType =
        MemRefType::get(type.getShape(), resultType.getElementType(),
                        AffineMap{}, rewriter.getI64IntegerAttr(2));
    auto [strides, offset] = resMemType.getStridesAndOffset();
    auto result = rewriter.create<memref::ReinterpretCastOp>(
        loc, resMemType, sharedSrc, offset, type.getShape(), strides);
    // copy back outputs
    Value output = loadFromSharedMem(rewriter, tag, op.getType(), result, false,
                                     lastUser, std::make_pair(nullptr, -1),
                                     userAnalysis, replaced2Origin);
    leaveTritionOp(rewriter, op.getOperation());
    rewriter.replaceOp(op, output);
    return success();
  }
};

struct TTSplitOpLowering : SharedConversionPattern<triton::SplitOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::SplitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    auto srcType = dyn_cast<RankedTensorType>(op.getSrc().getType());
    auto srcShape = srcType.getShape();
    auto srcRank = srcType.getRank();
    if (srcRank <= 0)
      return op.emitOpError("the rank must be greater than 0.");
    if (srcShape[srcRank - 1] != 2)
      return op.emitOpError("the last dim must have size 2.");

    auto outType = dyn_cast<RankedTensorType>(op.getOutLHS().getType());
    auto outMemrefType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(outType));

    auto lastUser =
        userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
    auto lhs = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                           replaced2Origin, outMemrefType);
    auto rhs = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                           replaced2Origin, outMemrefType);

    auto outMemrefShape = outMemrefType.getShape();
    SmallVector<int64_t> sliceShape(outMemrefShape.size() + 1, 1);
    for (long unsigned int i = 0; i < outMemrefShape.size(); i++) {
      sliceShape[i] = outMemrefShape[i];
    }
    SmallVector<int64_t> sliceStride(sliceShape.size(), 1);
    for (int i = sliceShape.size() - 2; i >= 0; --i) {
      sliceStride[i] = sliceStride[i + 1] * sliceShape[i + 1];
    }

    auto sliceType =
        MemRefType::get(sliceShape, outMemrefType.getElementType());

    auto sliceLHS = rewriter.create<memref::ReinterpretCastOp>(
        loc, sliceType, lhs, 0, sliceShape, sliceStride);
    auto sliceRHS = rewriter.create<memref::ReinterpretCastOp>(
        loc, sliceType, rhs, 0, sliceShape, sliceStride);

    auto tag = pTagPool.getPrivateSyncTagInfo(op);

    auto zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    auto one = rewriter.create<arith::ConstantIndexOp>(loc, 1);

    SmallVector<Value, 4> offsets;
    for (int i = 0; i < outType.getRank(); ++i) {
      offsets.push_back(rewriter.create<arith::IndexCastOp>(
          loc, rewriter.getI32Type(), zero));
    }
    SmallVector<Value, 4> offsetsLHS = offsets;
    SmallVector<Value, 4> offsetsRHS = offsets;
    offsetsLHS.push_back(
        rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), zero));
    offsetsRHS.push_back(
        rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), one));

    auto totalNumElems = triton::gcu::getTotalElemsPerThread(outType);
    auto defaultValue = triton::gcu::createConstantZero(
        rewriter, loc, outMemrefType.getElementType());

    rewriter.create<memref_ext::SliceStartOp>(
        loc, sliceLHS, adaptor.getSrc(), offsetsLHS, defaultValue, tag.getTag(),
        ValueRange{tag.getIdx()});
    rewriter.create<memref::DmaWaitOp>(
        loc, tag.getTag(), ValueRange{tag.getIdx()},
        rewriter.create<arith::ConstantIndexOp>(loc, totalNumElems));

    rewriter.create<memref_ext::SliceStartOp>(
        loc, sliceRHS, adaptor.getSrc(), offsetsRHS, defaultValue, tag.getTag(),
        ValueRange{tag.getIdx()});
    rewriter.create<memref::DmaWaitOp>(
        loc, tag.getTag(), ValueRange{tag.getIdx()},
        rewriter.create<arith::ConstantIndexOp>(loc, totalNumElems));

    leaveTritionOp(rewriter, op.getOperation());
    rewriter.replaceOp(op, {lhs, rhs});
    return success();
  }
};

struct TTJoinOpLowering : SharedConversionPattern<triton::JoinOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::JoinOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();

    auto lhsType = dyn_cast<RankedTensorType>(op.getLhs().getType());
    auto rhsType = dyn_cast<RankedTensorType>(op.getRhs().getType());
    if (lhsType != rhsType)
      return op.emitOpError("the lhs and rhs type must be the same.");

    auto lhsMemrefType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(lhsType));

    auto outType = dyn_cast<RankedTensorType>(op.getResult().getType());
    auto outMemrefType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(outType));

    auto lastUser =
        userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
    auto result = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                              replaced2Origin, outMemrefType);

    auto lhsShape = lhsMemrefType.getShape();
    SmallVector<int64_t> desliceShape(lhsShape.size() + 1, 1);
    for (size_t i = 0; i < lhsShape.size(); i++) {
      desliceShape[i] = lhsShape[i];
    }
    SmallVector<int64_t> desliceStride(desliceShape.size(), 1);
    for (int i = desliceShape.size() - 2; i >= 0; --i) {
      desliceStride[i] = desliceStride[i + 1] * desliceShape[i + 1];
    }

    auto desliceType =
        MemRefType::get(desliceShape, lhsMemrefType.getElementType());
    auto desliceLHS = rewriter.create<memref::ReinterpretCastOp>(
        loc, desliceType, adaptor.getLhs(), 0, desliceShape, desliceStride);
    auto desliceRHS = rewriter.create<memref::ReinterpretCastOp>(
        loc, desliceType, adaptor.getRhs(), 0, desliceShape, desliceStride);

    auto tag = pTagPool.getPrivateSyncTagInfo(op);

    auto zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    auto one = rewriter.create<arith::ConstantIndexOp>(loc, 1);

    SmallVector<Value, 4> offsets;
    for (int i = 0; i < lhsType.getRank(); ++i) {
      offsets.push_back(rewriter.create<arith::IndexCastOp>(
          loc, rewriter.getI32Type(), zero));
    }
    SmallVector<Value, 4> offsetsLHS = offsets;
    SmallVector<Value, 4> offsetsRHS = offsets;
    offsetsLHS.push_back(
        rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), zero));
    offsetsRHS.push_back(
        rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), one));

    auto totalNumElems = triton::gcu::getTotalElemsPerThread(lhsType);

    rewriter.create<memref_ext::DesliceStartOp>(loc, result, desliceLHS,
                                                offsetsLHS, tag.getTag(),
                                                ValueRange{tag.getIdx()});
    rewriter.create<memref::DmaWaitOp>(
        loc, tag.getTag(), ValueRange{tag.getIdx()},
        rewriter.create<arith::ConstantIndexOp>(loc, totalNumElems));

    rewriter.create<memref_ext::DesliceStartOp>(loc, result, desliceRHS,
                                                offsetsRHS, tag.getTag(),
                                                ValueRange{tag.getIdx()});
    rewriter.create<memref::DmaWaitOp>(
        loc, tag.getTag(), ValueRange{tag.getIdx()},
        rewriter.create<arith::ConstantIndexOp>(loc, totalNumElems));

    leaveTritionOp(rewriter, op.getOperation());
    rewriter.replaceOp(op, {result});
    return success();
  }
};

struct TTCatOpLowering : SharedConversionPattern<triton::CatOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::CatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto type = op.getType();
    auto loc = op.getLoc();
    auto resultType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(type));

    auto tag = pTagPool.getPrivateSyncTagInfo(op);
    auto zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    auto lastUser =
        userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
    auto lhsSlicedAxies = getSlicedAxies(op.getLhs().getType());
    auto rhsSlicedAxies = getSlicedAxies(op.getRhs().getType());
    auto outputSlicedAxies = getSlicedAxies(op.getType());
    if (!lhsSlicedAxies.count(0) && !rhsSlicedAxies.count(0) &&
        !outputSlicedAxies.count(0)) {
      auto totalNumElems = triton::gcu::getTotalElemsPerThread(type);

      auto output = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                                replaced2Origin, resultType);
      SmallVector<Value, 4> offsets;
      for (unsigned i = 0; i < resultType.getRank(); ++i) {
        offsets.push_back(rewriter.create<arith::IndexCastOp>(
            loc, rewriter.getI32Type(), zero));
      }
      rewriter.create<memref_ext::DesliceStartOp>(loc, output, adaptor.getLhs(),
                                                  offsets, tag.getTag(),
                                                  ValueRange{tag.getIdx()});
      rewriter.create<memref::DmaWaitOp>(
          loc, tag.getTag(), ValueRange{tag.getIdx()},
          rewriter.create<arith::ConstantIndexOp>(loc, totalNumElems));

      offsets[0] = rewriter.create<arith::ConstantIntOp>(
          loc, dyn_cast<MemRefType>(adaptor.getLhs().getType()).getDimSize(0),
          32);
      rewriter.create<memref_ext::DesliceStartOp>(loc, output, adaptor.getRhs(),
                                                  offsets, tag.getTag(),
                                                  ValueRange{tag.getIdx()});
      rewriter.create<memref::DmaWaitOp>(
          loc, tag.getTag(), ValueRange{tag.getIdx()},
          rewriter.create<arith::ConstantIndexOp>(loc, totalNumElems));
      rewriter.replaceOp(op, output);
      return success();
    }
    auto mergedResultType =
        MemRefType::get(type.getShape(), type.getElementType(), AffineMap{},
                        rewriter.getI64IntegerAttr(2) /*shared memory*/);
    auto mergedOutput =
        syncAllocOp(rewriter, loc, std::make_pair(op.getOperation(), -1),
                    userAnalysis, replaced2Origin, mergedResultType);
    auto lhsTy = op.getLhs().getType();
    auto [lhsStrides, lhsOffset] =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(lhsTy))
            .getStridesAndOffset();
    storeToSharedMem(
        rewriter, tag, op.getLhs().getType(),
        rewriter.create<memref::ReinterpretCastOp>(
            loc,
            MemRefType::get(lhsTy.getShape(), lhsTy.getElementType(),
                            AffineMap{}, rewriter.getI64IntegerAttr(2)),
            mergedOutput, 0, lhsTy.getShape(), lhsStrides),
        adaptor.getLhs(), false);
    (void)lhsOffset;

    auto rhsTy = op.getRhs().getType();
    auto [rhsStrides, rhsOffset] =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(rhsTy))
            .getStridesAndOffset();
    storeToSharedMem(
        rewriter, tag, op.getRhs().getType(),
        rewriter.create<memref::ReinterpretCastOp>(
            loc,
            MemRefType::get(rhsTy.getShape(), rhsTy.getElementType(),
                            makeStridedLinearLayoutMap(rhsStrides,
                                                       rhsTy.getNumElements(),
                                                       rewriter.getContext()),
                            rewriter.getI64IntegerAttr(2)),
            mergedOutput, rhsTy.getNumElements(), rhsTy.getShape(), rhsStrides),
        adaptor.getRhs(), false);
    (void)rhsOffset;
    // read back
    auto output = loadFromSharedMem(
        rewriter, tag, op.getType(), mergedOutput, false, lastUser,
        std::make_pair(nullptr, -1), userAnalysis, replaced2Origin);
    rewriter.replaceOp(op, output);
    return success();
  }
};

struct TTTransOpLowering : SharedConversionPattern<triton::TransOp> {
  using SharedConversionPattern::SharedConversionPattern;

  // DTE transpose hardware only supports memrefs of rank <= 4. Ranks >= 5
  // must fall back to the software transpose. To optimize compile speed, the
  // (expensive) dimension merge is only attempted when the original rank
  // already exceeds this limit; if the merged rank is still >= 5, software
  // transpose is used.
  static constexpr unsigned kMaxDteRank = 4;

  void applyTranspose(OpBuilder &rewriter, Location loc, Value src,
                      Value output, triton::gcu::TagInfo tag,
                      ArrayRef<int32_t> order, unsigned totalSize) const {
    auto totalNumElems =
        rewriter.create<arith::ConstantIndexOp>(loc, totalSize);

    SmallVector<Value, 4> layout;
    for (auto i : order) {
      layout.push_back(rewriter.create<arith::ConstantIntOp>(loc, i, 32));
    }
    rewriter.create<memref_ext::TransposeStartOp>(
        loc, output, src, layout, tag.getTag(), ValueRange{tag.getIdx()});
    rewriter.create<memref::DmaWaitOp>(loc, tag.getTag(),
                                       ValueRange{tag.getIdx()}, totalNumElems);
  }

  // Software fallback for transpose operations
  void applyTransposeSoftware(OpBuilder &builder, Location loc, Value src,
                              Value output, ArrayRef<int32_t> order) const {
    auto srcType = cast<MemRefType>(src.getType());
    unsigned rank = srcType.getRank();

    // Get source shape
    auto srcShape = srcType.getShape();

    // Create nested loops for transpose
    SmallVector<Value> indices(rank);
    SmallVector<Value> dstIndices(rank);

    // Build loop nest from outermost to innermost
    Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
    Value one = builder.create<arith::ConstantIndexOp>(loc, 1);

    // Create loop nest
    SmallVector<scf::ForOp> loops;

    for (unsigned i = 0; i < rank; ++i) {
      Value upperBound =
          builder.create<arith::ConstantIndexOp>(loc, srcShape[i]);
      scf::ForOp forOp =
          builder.create<scf::ForOp>(loc, zero, upperBound, one, ValueRange{});
      loops.push_back(forOp);
      builder.setInsertionPointToStart(forOp.getBody());
      indices[i] = forOp.getInductionVar();
    }

    // Compute destination indices based on order
    // order[i] means new_dim[i] = old_dim[order[i]]
    // So for destination index i, we use source index order[i]
    for (unsigned i = 0; i < rank; ++i) {
      dstIndices[i] = indices[order[i]];
    }

    // Load from source and store to destination
    Value srcElem = builder.create<memref::LoadOp>(loc, src, indices);
    builder.create<memref::StoreOp>(loc, srcElem, output, dstIndices);

    // Close all loops
    builder.setInsertionPointAfter(loops.back());
    for (int i = rank - 1; i >= 0; --i) {
      builder.setInsertionPointAfter(loops[i]);
    }
  }

  // Try to merge consecutive dimensions that remain consecutive after
  // transpose. For a valid merge, each group of source dims must map to a group
  // of dest dims with the same total size, AND the merged dims must be
  // contiguous in memory (row-major) for both source and destination.
  struct MergeResult {
    SmallVector<int64_t> mergedSrcShape;
    SmallVector<int64_t> mergedDstShape;
    SmallVector<int32_t> mergedOrder;
    unsigned mergedRank;
    bool valid;
  };

  // Check if a set of dimensions [dimStart..dimEnd] (inclusive) form a
  // contiguous row-major block in the given memref (i.e., they can be merged
  // into a single dimension). Dimensions must be in memory-contiguous order,
  // which for row-major is from the highest-stride dimension to the lowest.
  static bool isContiguousBlock(MemRefType type,
                                ArrayRef<unsigned> dimsInMemOrder) {
    if (dimsInMemOrder.empty())
      return false;
    // Compute strides
    auto shape = type.getShape();
    unsigned rank = shape.size();
    SmallVector<int64_t> strides(rank);
    strides[rank - 1] = 1;
    for (int i = rank - 2; i >= 0; --i)
      strides[i] = strides[i + 1] * shape[i + 1];

    // dimsInMemOrder should be consecutive dimensions with contiguous strides
    // i.e., stride of dim k = stride of dim (k+1) * size of dim (k+1)
    for (unsigned i = 0; i + 1 < dimsInMemOrder.size(); ++i) {
      unsigned cur = dimsInMemOrder[i];
      unsigned next = dimsInMemOrder[i + 1];
      if (cur + 1 != next)
        return false; // must be adjacent dims
      if (strides[cur] != strides[next] * shape[next])
        return false;
    }
    return true;
  }

  MergeResult tryMergeDimensions(MemRefType srcType, MemRefType dstType,
                                 ArrayRef<int32_t> order) const {
    unsigned rank = srcType.getRank();
    MergeResult result;
    result.valid = false;

    auto srcShape = srcType.getShape();

    // Build srcToDst: srcToDst[srcDim] = destDim.
    // order[destDim] = srcDim, so srcToDst is the inverse of order.
    SmallVector<unsigned> srcToDst(rank, rank);
    for (unsigned i = 0; i < rank; ++i) {
      srcToDst[order[i]] = i;
    }

    // Group consecutive source dims that map to consecutive dest dims
    SmallVector<SmallVector<unsigned>> groups;
    SmallVector<unsigned> currentGroup;
    currentGroup.push_back(0);
    for (unsigned i = 1; i < rank; ++i) {
      if (srcToDst[i] == srcToDst[i - 1] + 1) {
        currentGroup.push_back(i);
      } else {
        groups.push_back(currentGroup);
        currentGroup.clear();
        currentGroup.push_back(i);
      }
    }
    groups.push_back(currentGroup);

    // For each group, verify size matches between source and dest, and that
    // the group is contiguous in memory for both source and dest.
    // Source group dims are consecutive source dims (already sorted).
    // Dest group dims are consecutive dest dims = srcToDst[group[0]]..+len.
    SmallVector<int64_t> groupSrcSizes;
    SmallVector<int64_t> groupDstSizes;
    SmallVector<unsigned> groupDstDimStart;
    for (auto &g : groups) {
      int64_t srcSize = 1;
      for (auto d : g)
        srcSize *= srcShape[d];
      groupSrcSizes.push_back(srcSize);

      unsigned dstStart = srcToDst[g[0]];
      groupDstDimStart.push_back(dstStart);
      int64_t dstSize = 1;
      auto dstShape = dstType.getShape();
      for (unsigned k = 0; k < g.size(); ++k)
        dstSize *= dstShape[dstStart + k];
      groupDstSizes.push_back(dstSize);

      if (srcSize != dstSize)
        return result; // invalid: size mismatch
    }

    // Check contiguity for each group in source and dest
    for (unsigned gi = 0; gi < groups.size(); ++gi) {
      auto &g = groups[gi];
      SmallVector<unsigned> srcDims(g.begin(), g.end());
      if (!isContiguousBlock(srcType, srcDims))
        return result;
      unsigned dstStart = groupDstDimStart[gi];
      SmallVector<unsigned> dstDims;
      for (unsigned k = 0; k < g.size(); ++k)
        dstDims.push_back(dstStart + k);
      if (!isContiguousBlock(dstType, dstDims))
        return result;
    }

    // Build merged source shape (in source dim order) and merged order
    for (unsigned gi = 0; gi < groups.size(); ++gi)
      result.mergedSrcShape.push_back(groupSrcSizes[gi]);

    // Build merged dest shape and merged order
    // Sort groups by their dest dim start to get dest order
    SmallVector<unsigned> sortedGroups(groups.size());
    for (unsigned i = 0; i < groups.size(); ++i)
      sortedGroups[i] = i;
    std::sort(sortedGroups.begin(), sortedGroups.end(),
              [&](unsigned a, unsigned b) {
                return groupDstDimStart[a] < groupDstDimStart[b];
              });
    result.mergedDstShape.resize(groups.size());
    result.mergedOrder.resize(groups.size());
    for (unsigned i = 0; i < groups.size(); ++i) {
      unsigned g = sortedGroups[i];
      result.mergedDstShape[i] = groupDstSizes[g];
      // mergedOrder[i] = which source group goes to dest position i
      result.mergedOrder[i] = g;
    }

    result.mergedRank = result.mergedSrcShape.size();
    // valid indicates the merge itself is legal (sizes match & memory
    // contiguity holds). Whether DTE can be used is decided by mergedRank.
    result.valid = true;
    return result;
  }

  // Create a merged view of a memref. The merged dimensions must be
  // contiguous in memory; we reinterpret with row-major strides.
  Value createMergedView(OpBuilder &builder, Location loc, Value memref,
                         ArrayRef<int64_t> mergedShape) const {
    auto memrefType = cast<MemRefType>(memref.getType());
    unsigned mergedRank = mergedShape.size();

    SmallVector<int64_t> strides(mergedRank);
    strides[mergedRank - 1] = 1;
    for (int i = mergedRank - 2; i >= 0; --i)
      strides[i] = strides[i + 1] * mergedShape[i + 1];

    SmallVector<OpFoldResult> sizes, stridesOfr;
    for (auto size : mergedShape)
      sizes.push_back(builder.getIndexAttr(size));
    for (auto stride : strides)
      stridesOfr.push_back(builder.getIndexAttr(stride));

    auto mergedType = MemRefType::get(mergedShape, memrefType.getElementType(),
                                      AffineMap{}, memrefType.getMemorySpace());
    return builder.create<memref::ReinterpretCastOp>(
        loc, mergedType, memref, builder.getIndexAttr(0), sizes, stridesOfr);
  }

  LogicalResult
  matchAndRewrite(triton::TransOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    auto srcTy = dyn_cast<RankedTensorType>(op.getSrc().getType());
    auto dstTy = dyn_cast<RankedTensorType>(op.getType());
    if ((!srcTy) || (!dstTy)) {
      assert(false && "srcTy or dstTy not a RankedTensorType");
    }
    auto srcLayout = srcTy.getEncoding();
    auto dstLayout = dstTy.getEncoding();
    auto resultType = dyn_cast<MemRefType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    auto lastUser =
        userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
    unsigned rank = srcTy.getRank();
    auto totalNumElems =
        triton::gcu::getTotalElemsPerThread(op.getSrc().getType());

    // gcu400 only one private dte
    if (mlir::isa<triton::gpu::SharedEncodingTrait>(srcLayout) &&
        mlir::isa<triton::gpu::SharedEncodingTrait>(dstLayout)) {
      // allocate output buffers in shared memory
      auto firstUser =
          userAnalysis.getFirstUser(op.getOperation()->getResults()[0]);

      triton::gcu::TagInfo tag;
      if (firstUser.first != nullptr) {
        tag = pTagPool.tryGetPrivateAsyncTagInfo(op);
      } else {
        tag = pTagPool.getPrivateSyncTagInfo(op);
      }
      if (tag.isAsync()) {
        pTagPool.setMap(firstUser.first, tag);
      }

      auto sharedOutputType = MemRefType::get(
          op.getResult().getType().getShape(), resultType.getElementType(),
          AffineMap{}, rewriter.getI64IntegerAttr(2));
      auto sharedOutput = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                                      replaced2Origin, sharedOutputType);

      auto masterWarpId = getMasterThreadId(op.getOperation());
      auto isMasterThread = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::eq,
          rewriter.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x),
          rewriter.create<arith::ConstantIndexOp>(loc, masterWarpId));

      auto totalNumElemsValue =
          rewriter.create<arith::ConstantIndexOp>(loc, totalNumElems);

      // To optimize compile speed, only attempt the (expensive) dimension
      // merge when the original rank is >= 5. After an attempted merge, use
      // the hardware DTE transpose only when the effective rank is <= 4;
      // otherwise (effective rank still >= 5, or merge not applicable) fall
      // back to the software transpose.
      bool doMerge = rank > kMaxDteRank;

      auto srcMemrefType = cast<MemRefType>(
          getTypeConverter()->convertType(op.getSrc().getType()));
      MergeResult mergeResult{};
      if (doMerge)
        mergeResult =
            tryMergeDimensions(srcMemrefType, sharedOutputType, op.getOrder());

      unsigned effectiveRank = rank;
      bool mergeApplied = false;
      if (doMerge && mergeResult.valid) {
        effectiveRank = mergeResult.mergedRank;
        mergeApplied = mergeResult.mergedRank != rank;
      }

      if (effectiveRank <= kMaxDteRank) {
        // Build merged views (or use original if merge is a no-op).
        Value srcView = adaptor.getSrc();
        Value dstView = sharedOutput;
        SmallVector<int32_t> effectiveOrder;
        if (mergeApplied) {
          srcView = createMergedView(rewriter, loc, adaptor.getSrc(),
                                     mergeResult.mergedSrcShape);
          dstView = createMergedView(rewriter, loc, sharedOutput,
                                     mergeResult.mergedDstShape);
          effectiveOrder.assign(mergeResult.mergedOrder.begin(),
                                mergeResult.mergedOrder.end());
        } else {
          // No merging happened; use original order directly.
          effectiveOrder.assign(op.getOrder().begin(), op.getOrder().end());
        }

        SmallVector<Value, 4> layout;
        for (auto i : effectiveOrder) {
          layout.push_back(rewriter.create<arith::ConstantIntOp>(loc, i, 32));
        }
        rewriter.create<scf::IfOp>(
            loc, isMasterThread, [&](OpBuilder &builder, Location loc) {
              rewriter.create<memref_ext::TransposeStartOp>(
                  loc, dstView, srcView, layout, tag.getTag(),
                  ValueRange{tag.getIdx()});
              builder.create<scf::YieldOp>(loc);
            });

        if (tag.isAsync()) {
          auto ip = rewriter.saveInsertionPoint();
          rewriter.setInsertionPoint(firstUser.first);
          rewriter.create<scf::IfOp>(
              loc, isMasterThread, [&](OpBuilder &builder, Location loc) {
                builder.create<memref::DmaWaitOp>(loc, tag.getTag(),
                                                  ValueRange{tag.getIdx()},
                                                  totalNumElemsValue);
                builder.create<scf::YieldOp>(loc);
              });
          rewriter.create<gpu::BarrierOp>(loc);
          rewriter.restoreInsertionPoint(ip);
        } else {
          rewriter.create<scf::IfOp>(
              loc, isMasterThread, [&](OpBuilder &builder, Location loc) {
                builder.create<memref::DmaWaitOp>(loc, tag.getTag(),
                                                  ValueRange{tag.getIdx()},
                                                  totalNumElemsValue);
                builder.create<scf::YieldOp>(loc);
              });
          rewriter.create<gpu::BarrierOp>(loc);
        }
      } else {
        // Software fallback when the effective rank still exceeds the DTE
        // transpose limit after merging (or merging was not applicable).
        rewriter.create<scf::IfOp>(
            loc, isMasterThread, [&](OpBuilder &builder, Location loc) {
              applyTransposeSoftware(builder, loc, adaptor.getSrc(),
                                     sharedOutput, op.getOrder());
              builder.create<scf::YieldOp>(loc);
            });

        rewriter.create<gpu::BarrierOp>(loc);

        if (tag.isAsync()) {
          auto ip = rewriter.saveInsertionPoint();
          rewriter.setInsertionPoint(firstUser.first);
          rewriter.create<gpu::BarrierOp>(loc);
          rewriter.restoreInsertionPoint(ip);
        }
      }

      leaveTritionOp(rewriter, op.getOperation());
      rewriter.replaceOp(op, sharedOutput);
      return success();
    } else if ((isa<triton::gpu::BlockedEncodingAttr>(srcLayout) &&
                isa<triton::gpu::BlockedEncodingAttr>(dstLayout)) ||
               (isa<triton::gpu::SliceEncodingAttr>(srcLayout) &&
                isa<triton::gpu::LinearEncodingAttr>(dstLayout)) ||
               (isa<triton::gpu::LinearEncodingAttr>(srcLayout) &&
                isa<triton::gpu::LinearEncodingAttr>(dstLayout))) {
      // Detect if trans result feeds a single convert_layout; if so,
      // load directly to the convert's target layout, fusing the two
      // shared-memory round-trips into one.
      Operation *fusedConvertOp = nullptr;
      Type loadType = op.getResult().getType();
      if (op.getResult().hasOneUse()) {
        if (auto cvt = dyn_cast<triton::gpu::ConvertLayoutOp>(
                *op.getResult().user_begin())) {
          auto cvtResultTy = dyn_cast<RankedTensorType>(cvt.getType());
          if (cvtResultTy && !isa<triton::gpu::DotOperandEncodingAttr>(
                                 cvtResultTy.getEncoding())) {
            fusedConvertOp = cvt;
            loadType = cvt.getType();
          }
        }
      }

      // move source to shared memory
      auto tag = pTagPool.getPrivateSyncTagInfo(op);
      auto lastUser =
          fusedConvertOp
              ? userAnalysis.getLastUser(fusedConvertOp->getResults()[0])
              : userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
      auto sharedSrc = storeToSharedMem(
          rewriter, tag, dyn_cast<TensorType>(op.getSrc().getType()),
          adaptor.getSrc(), false, std::make_pair(op.getOperation(), -1),
          userAnalysis, replaced2Origin);

      // allocate output buffers in shared memory
      auto sharedOutputType = MemRefType::get(
          op.getResult().getType().getShape(), resultType.getElementType(),
          AffineMap{}, rewriter.getI64IntegerAttr(2));
      auto sharedOutput =
          syncAllocOp(rewriter, loc, std::make_pair(op.getOperation(), -1),
                      userAnalysis, replaced2Origin, sharedOutputType);

      // split by thread 0
      auto masterWarpId = getMasterThreadId(op.getOperation());
      auto isMasterThread = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::eq,
          rewriter.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x),
          rewriter.create<arith::ConstantIndexOp>(loc, masterWarpId));

      // To optimize compile speed, only attempt the (expensive) dimension
      // merge when the original rank is >= 5. After an attempted merge, use
      // the hardware DTE transpose only when the effective rank is <= 4;
      // otherwise (effective rank still >= 5, or merge not applicable) fall
      // back to the software transpose.
      bool doMerge = rank > kMaxDteRank;

      auto sharedSrcType = dyn_cast<MemRefType>(sharedSrc.getType());
      MergeResult mergeResult{};
      if (doMerge)
        mergeResult =
            tryMergeDimensions(sharedSrcType, sharedOutputType, op.getOrder());

      unsigned effectiveRank = rank;
      bool mergeApplied = false;
      if (doMerge && mergeResult.valid) {
        effectiveRank = mergeResult.mergedRank;
        mergeApplied = mergeResult.mergedRank != rank;
      }

      if (effectiveRank <= kMaxDteRank) {
        // Build merged views (or use original if merge is a no-op).
        Value srcView = sharedSrc;
        Value dstView = sharedOutput;
        SmallVector<int32_t> effectiveOrder;
        if (mergeApplied) {
          srcView = createMergedView(rewriter, loc, sharedSrc,
                                     mergeResult.mergedSrcShape);
          dstView = createMergedView(rewriter, loc, sharedOutput,
                                     mergeResult.mergedDstShape);
          effectiveOrder.assign(mergeResult.mergedOrder.begin(),
                                mergeResult.mergedOrder.end());
        } else {
          effectiveOrder.assign(op.getOrder().begin(), op.getOrder().end());
        }
        rewriter.create<scf::IfOp>(
            loc, isMasterThread, [&](OpBuilder &builder, Location loc) {
              applyTranspose(builder, loc, srcView, dstView, tag,
                             effectiveOrder, totalNumElems);
              builder.create<scf::YieldOp>(loc);
            });
      } else {
        // Software fallback when the effective rank still exceeds the DTE
        // transpose limit after merging (or merging was not applicable).
        rewriter.create<scf::IfOp>(
            loc, isMasterThread, [&](OpBuilder &builder, Location loc) {
              applyTransposeSoftware(builder, loc, sharedSrc, sharedOutput,
                                     op.getOrder());
              builder.create<scf::YieldOp>(loc);
            });
      }

      rewriter.create<gpu::BarrierOp>(loc);
      // copy back outputs
      Value output = loadFromSharedMem(
          rewriter, tag, loadType, sharedOutput, false, lastUser,
          std::make_pair(nullptr, -1), userAnalysis, replaced2Origin);
      leaveTritionOp(rewriter, op.getOperation());
      if (fusedConvertOp) {
        rewriter.replaceOp(fusedConvertOp, output);
      }
      rewriter.replaceOp(op, output);
      return success();
    } else {
      op.dump();
      assert(false && "please check layout of this transop \n");
      return failure();
    }
  }
};

struct TTGConvertLayoutOpLowering
    : SharedConversionPattern<triton::gpu::ConvertLayoutOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::ConvertLayoutOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto srcNumElems = triton::gcu::getElemsPerThread(op.getSrc().getType());
    auto dstNumElems = triton::gcu::getElemsPerThread(op.getType());
    // noop convert
    auto srcTy = dyn_cast<RankedTensorType>(op.getSrc().getType());
    auto dstTy = dyn_cast<RankedTensorType>(op.getType());
    if ((!srcTy) || (!dstTy)) {
      assert(false && "srcTy or dstTy not a RankedTensorType");
    }
    auto srcLayout = srcTy.getEncoding();
    auto dstLayout = dstTy.getEncoding();
    if (srcLayout == dstLayout) {
      rewriter.replaceOp(op, adaptor.getSrc());
      return success();
    }
    auto lastUser =
        userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
    auto firstUser =
        userAnalysis.getFirstUser(op.getOperation()->getResults()[0]);

    if (srcNumElems == dstNumElems &&
        op.getSrc().getType().getShape() == op.getType().getShape()) {
      if (triton::gcu::getWarpsPerCTA(srcLayout) ==
          triton::gcu::getWarpsPerCTA(dstLayout)) {
        rewriter.replaceOp(op, adaptor.getSrc());
        return success();
      }
    }
    if (isa<triton::gpu::SharedEncodingTrait>(srcLayout)) {
      op.dump();
      llvm::report_fatal_error(
          "SharedEncodingTrait should not appear with tensor type!!!");
    }

    triton::gcu::TagInfo tag;
    if (firstUser.first != nullptr) {
      tag = pTagPool.tryGetPrivateAsyncTagInfo(op.getOperation());
    } else {
      tag = pTagPool.getPrivateSyncTagInfo(op.getOperation());
    }
    if (tag.isAsync()) {
      pTagPool.setMap(firstUser.first, tag);
    }
    // #blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 1],
    // warpsPerCTA = [4, 1], order = [1, 0]}>
    //  #blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1],
    //  warpsPerCTA = [4], order = [0]}> %33 = ttg.convert_layout %32 :
    //  tensor<2048xf32, #ttg.slice<{dim = 0, parent = #blocked}>> ->
    //  tensor<2048xf32, #blocked1> dst warp layout drives which free-view / DTE
    //  path applies below.
    auto dstWarpsPerCTA = triton::gcu::getWarpsPerCTA(dstLayout);
    bool onlyHighestDimSplit = isOnlyHighestDimSplit(dstWarpsPerCTA);
    // (D1) An undistributed src (whatever its layout kind) is one contiguous
    // alias of the tensor: if dst also splits only on the highest dim, view
    // the src directly (no shared).
    Value output;
    if (isUndistributed(srcTy) && onlyHighestDimSplit) {
      output = createPerWarpView(rewriter, op.getLoc(), adaptor.getSrc(),
                                 op.getResult().getType());
      leaveTritionOp(rewriter, op.getOperation());
      rewriter.replaceOp(op, output);
      return success();
    }
    // move source to shared memory
    // Maybe async dte, so shared buffer lives until the lastUser
    Value sharedSrc;
    // Workaround for an LLVM bug: Sip-storing 8xii per warp and then loading
    // 32xi1 misbehaves, so that shape -- one element per thread covering
    // falls back to the DTE path instead.
    unsigned dstNumWarps = 1;
    for (unsigned w : dstWarpsPerCTA)
      dstNumWarps *= w;
    bool isShareVector = dstNumWarps == 1 && dstNumElems.size() == 1 &&
                         triton::gcu::getBpe(srcTy.getElementType()) == 1;
    auto tempShareLastUser = lastUser;
    const bool isDotOperand =
        isa<triton::gpu::DotOperandEncodingAttr>(dstLayout);
    if (!onlyHighestDimSplit && !isDotOperand) {
      tempShareLastUser.first = op.getOperation();
    }
    if (bestUseSipLoadStore(srcTy) && !isShareVector) {
      // Small per-thread footprint: store via the Sip vector engine.
      sharedSrc = storeToSharedMemVector(rewriter, adaptor.getSrc(), srcTy,
                                         tempShareLastUser, userAnalysis,
                                         replaced2Origin);
    } else {
      sharedSrc =
          storeToSharedMem(rewriter, tag, srcTy, adaptor.getSrc(), false,
                           tempShareLastUser, userAnalysis, replaced2Origin);
    }

    if (isa<triton::gpu::DotOperandEncodingAttr>(dstLayout)) {
      // Distributed to dot operand via shared memory
      auto output = loadFromSharedMemForDotOperand(
          rewriter, op.getResult().getType(), sharedSrc);
      leaveTritionOp(rewriter, op.getOperation());
      rewriter.replaceOp(op, output);
      return success();
    }
    // dst no split is same as onlyHighestDimSplit
    if (onlyHighestDimSplit) {
      // dst splits warps only along the highest dim: each warp's tile is a
      // contiguous region of the shared buffer, so expose it as a per-warp
      // view instead of a DTE round-trip.
      output = createPerWarpView(rewriter, op.getLoc(), sharedSrc,
                                 op.getResult().getType());
      leaveTritionOp(rewriter, op.getOperation());
      rewriter.replaceOp(op, output);
      return success();
    }
    auto dstTensorTy = cast<RankedTensorType>(op.getResult().getType());
    if (bestUseSipLoadStore(dstTensorTy)) {
      // Small per-thread footprint: vector-load from shared via the Sip
      // engine (the helper allocates the private dst buffer itself).
      auto dstResTy = cast<MemRefType>(
          getTypeConverter()->convertType(op.getResult().getType()));
      output =
          loadFromSharedMemVector(rewriter, sharedSrc, dstTensorTy, dstResTy,
                                  lastUser, userAnalysis, replaced2Origin);
    } else {
      output = loadFromSharedMem(rewriter, tag, op.getResult().getType(),
                                 sharedSrc, false, lastUser, firstUser,
                                 userAnalysis, replaced2Origin);
    }
    leaveTritionOp(rewriter, op.getOperation());
    rewriter.replaceOp(op, output);
    return success();
  }
};

struct GCUMatmulLowering : SharedConversionPattern<triton::gcu::MatmulOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::gcu::MatmulOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    if (!isa<RankedTensorType>(op.getA().getType()) ||
        !isa<RankedTensorType>(op.getB().getType()))
      return failure();
    auto lastUser =
        userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
    auto resultMemRefType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(op.getType()));
    auto output = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                              replaced2Origin, resultMemRefType);
    if (op.getType().getRank() == 2) {
      rewriter.create<gcu::MatMulOp>(loc, output, adaptor.getA(),
                                     adaptor.getB(), Value(), Value(), Value(),
                                     Value(), Value());
    }
    leaveTritionOp(rewriter, op.getOperation());
    rewriter.replaceOp(op, output);
    return success();
  }
};

// Create a stack allocation for the OACC accumulator buffer.
// The hardware requires the physical buffer to be at least
// GEMM_MIN_M (32) rows and OACC_F32_LENGTH (128) columns.
// When the original shape is smaller, allocate a padded buffer and
// reinterpret_cast back to the original type.
static Value createOaccAllocaFromType(
    OpBuilder &rewriter, Location loc, MemRefType origAllocType,
    DenseMap<int64_t, Value> &allocaReuseGroupMap, int64_t reuseGroup) {
  // If this dot belongs to a reuse group and a prior dot already created
  // the OACC buffer for this group, just return the shared alloca.
  if (reuseGroup >= 0) {
    Value existing = allocaReuseGroupMap.lookup(reuseGroup);
    if (existing) {
      LLVM_DEBUG(llvm::dbgs() << "TTDotOpLowering: reusing alloca for group "
                              << reuseGroup << "\n");
      return existing;
    }
  }

  auto origShape = origAllocType.getShape();
  bool needsPadM = origAllocType.getRank() >= 2 &&
                   origShape[origShape.size() - 2] < GEMM_MIN_M;
  bool needsPadN =
      origAllocType.getRank() >= 2 && origShape.back() < OACC_F32_LENGTH;
  bool needsOaccPad = needsPadM || needsPadN;
  Value result;
  if (needsOaccPad) {
    SmallVector<int64_t> paddedShape(origShape);
    if (needsPadM)
      paddedShape[paddedShape.size() - 2] = GEMM_MIN_M;
    if (needsPadN)
      paddedShape.back() = OACC_F32_LENGTH;
    auto paddedType =
        MemRefType::get(paddedShape, origAllocType.getElementType());
    auto allocaOp = rewriter.create<memref::AllocaOp>(loc, paddedType);
    allocaOp.setAlignment(kOaccSizeInBytes);

    SmallVector<OpFoldResult> sizes;
    SmallVector<OpFoldResult> strides;
    for (auto s : origShape)
      sizes.push_back(rewriter.getIndexAttr(s));
    int64_t stride = 1;
    SmallVector<int64_t> strideVals(origShape.size());
    for (int i = origShape.size() - 1; i >= 0; --i) {
      strideVals[i] = stride;
      stride *= origShape[i];
    }
    for (auto sv : strideVals)
      strides.push_back(rewriter.getIndexAttr(sv));
    result = rewriter.create<memref::ReinterpretCastOp>(
        loc, origAllocType, allocaOp.getResult(), rewriter.getIndexAttr(0),
        sizes, strides);
  } else {
    auto allocaOp = rewriter.create<memref::AllocaOp>(loc, origAllocType);
    allocaOp.setAlignment(kOaccSizeInBytes);
    result = allocaOp.getResult();
  }

  // Record for subsequent dots in the same group.
  if (reuseGroup >= 0)
    allocaReuseGroupMap[reuseGroup] = result;

  LLVM_DEBUG(llvm::dbgs() << "TTDotOpLowering: created alloca for group "
                          << reuseGroup << "\n");
  return result;
}

static Value createOaccAlloca(OpBuilder &rewriter, memref::AllocOp allocOp,
                              DenseMap<int64_t, Value> &allocaReuseGroupMap,
                              int64_t reuseGroup) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(allocOp);
  return createOaccAllocaFromType(rewriter, allocOp.getLoc(),
                                  cast<MemRefType>(allocOp.getType()),
                                  allocaReuseGroupMap, reuseGroup);
}

static std::optional<int64_t> getConstantInt(Value v) {
  if (auto cst = v.getDefiningOp<arith::ConstantOp>())
    if (auto attr = dyn_cast<IntegerAttr>(cst.getValue()))
      return attr.getInt();
  return std::nullopt;
}

// Emit `if (lb >= ub) { zero fill buffer }` before `forOp`.
static void emitZeroTripFill(ConversionPatternRewriter &rewriter, Location loc,
                             Value lb, Value ub, scf::ForOp forOp, Value buffer,
                             bool useTarStore) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(forOp);
  Value zeroTrip =
      rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, lb, ub);
  rewriter.create<scf::IfOp>(loc, zeroTrip, [&](OpBuilder &b, Location ifLoc) {
    emitZeroFill(b, ifLoc, buffer, useTarStore);
    b.create<scf::YieldOp>(ifLoc);
  });
}

struct TTDotOpLowering : SharedConversionPattern<triton::DotOp> {
  DenseMap<int64_t, Value> &allocaReuseGroupMap;
  // Published OACC accumulator buffers, keyed by original loop result; see
  // AccPublishContext. Consumers legalized later read the buffer recorded here
  // on Triton 3.5, where the conversion mapping cannot propagate the publish.
  AccPublishContext &accPublishContext;

  TTDotOpLowering(const TypeConverter &converter, MLIRContext *ctx,
                  triton::gcu::FirstLastUserAnalysis &userAnalysis,
                  std::map<Operation *, Operation *> &replaced2Origin,
                  triton::gcu::DTETagPool &pTagPool,
                  DenseMap<int64_t, Value> &allocaReuseGroupMap,
                  AccPublishContext &accPublishContext)
      : SharedConversionPattern(converter, ctx, userAnalysis, replaced2Origin,
                                pTagPool),
        allocaReuseGroupMap(allocaReuseGroupMap),
        accPublishContext(accPublishContext) {}

  LogicalResult
  matchAndRewrite(triton::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    auto ctx = op.getContext();
    if (!isa<RankedTensorType>(op.getA().getType()) ||
        !isa<RankedTensorType>(op.getB().getType()))
      return failure();

    // Check columnMajor from B operand encoding
    bool rhsColMajor = op->hasAttr(kRhsColumnMajor);
    if (auto bType = dyn_cast<RankedTensorType>(op.getB().getType())) {
      if (auto bEnc = dyn_cast<triton::gpu::DotOperandEncodingAttr>(
              bType.getEncoding())) {
        if (bEnc.getColumnMajor() != rhsColMajor)
          return failure();
      }
    } else {
      return failure();
    }

    auto lastUser =
        userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
    auto resultMemRefType =
        dyn_cast<MemRefType>(getTypeConverter()->convertType(op.getType()));

    Value output;
    Value useBiasVal;
    Value biasOverride;
    Value replaceValue;
    bool reuseAcc = op->hasAttr(kAccReuseCandidate);
    bool useOaccCache =
        !reuseAcc && op->hasAttr(kAccLoad) && op.getType().getRank() == 2;

    StringRef accLoadVal = "";
    if (auto accLoadAttr = op->getAttr(kAccLoad))
      accLoadVal = cast<StringAttr>(accLoadAttr).getValue();

    StringRef accStoreVal = "";
    if (auto accStore = op->getAttr(kAccStore))
      accStoreVal = mlir::cast<StringAttr>(accStore).getValue();

    // Determine reuse group / check for prior alloca (AnnotateDotAllocaReuse)
    int64_t reuseGroup = -1;
    if (auto reuseAttr = op->getAttrOfType<IntegerAttr>(kAllocaReuseGroup))
      reuseGroup = reuseAttr.getInt();

    // Helper: load acc data from local memory into an oacc alloca.
    auto configOaccLoadFromLocal = [&](Value oaccAlloca, Value srcMemRef) {
      auto srcType = cast<MemRefType>(srcMemRef.getType());
      auto srcPtrType = gcu::PtrType::get(ctx, srcType.getElementType());
      auto srcPtr =
          rewriter.create<gcu::MemRefToPtrOp>(loc, srcPtrType, srcMemRef);
      auto shape = srcType.getShape();
      SmallVector<Value, 2> memDims, realDims;
      for (int64_t s : shape) {
        auto dim = rewriter.create<arith::ConstantIndexOp>(loc, s);
        memDims.push_back(dim);
        realDims.push_back(dim);
      }
      rewriter.create<gcu::MatrixLoadOp>(loc, oaccAlloca, srcPtr, memDims,
                                         realDims);
    };

    // Emit matrix_store from oacc to a local memory buffer. For a loop-carried
    // accumulator, publish the local buffer through the dialect conversion
    // mapping so both current and future users observe the same replacement.
#if TRITON_VERSION == 35
    Value pendingPublishKey, pendingPublishBuffer, pendingPublishRawAcc;
    Operation *pendingPublishStore = nullptr;
#endif
    auto configOaccStoreToLocal = [&](Value oaccValue, bool publishLoopResult,
                                      Value originalLoopResult = Value()) {
      if (accStoreVal != kAccStoreLocal && accStoreVal != kAccStoreCvtLocal)
        return;

      MemRefType storeType = resultMemRefType;
      Operation *cvtOp = nullptr;
      if (accStoreVal == kAccStoreCvtLocal) {
        cvtOp = *op->getResult(0).getUsers().begin();
        if (isa<arith::TruncFOp, arith::TruncIOp>(cvtOp)) {
          storeType = MemRefType::get(
              resultMemRefType.getShape(),
              dyn_cast<MemRefType>(cvtOp->getResult(0).getType())
                  .getElementType());
        } else {
          assert(false && "only support truncf or trunci for dot cvt op");
        }
      }

      auto dotOut = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                                replaced2Origin, storeType);
      [[maybe_unused]] Operation *publishStore =
          ConfigMatrixStoreLocal(rewriter, loc, storeType, dotOut, oaccValue);
      if (cvtOp) {
        rewriter.replaceOp(cvtOp, dotOut);
      } else if (publishLoopResult) {
#if TRITON_VERSION == 35
        // 3.5: this LLVM's conversion rewriter cannot propagate this publish
        // to consumers legalized later, so hand the buffer to them through
        // AccPublishContext at the end of this pattern instead. matrix_store
        // keeps reading the OACC value.
        pendingPublishKey = originalLoopResult;
        pendingPublishBuffer = dotOut;
        pendingPublishRawAcc = oaccValue;
        pendingPublishStore = publishStore;
#else
        // The placeholder defines the replacement boundary after matrix_store.
        // In rollback mode, replaceAllUsesWith preserves same-block uses before
        // this definition, so matrix_store keeps reading the OACC value while
        // later conversions are remapped to the local buffer.
        auto placeholder = rewriter.create<UnrealizedConversionCastOp>(
            loc, oaccValue.getType(), dotOut);
        rewriter.replaceAllUsesWith(oaccValue, placeholder.getResult(0));
        accPublishContext.publishedBuffers.insert(dotOut);
#endif
      } else {
        replaceValue = dotOut;
      }
    };

    if (reuseAcc) {
      output = adaptor.getC();
      auto blockArg = cast<BlockArgument>(adaptor.getC());
      auto forOp = cast<scf::ForOp>(blockArg.getOwner()->getParentOp());
      Value iv = forOp.getInductionVar();
      Value lb = forOp.getLowerBound();
      Value ub = forOp.getUpperBound();
      useBiasVal =
          rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, iv, lb);

      unsigned iterArgIdx = blockArg.getArgNumber() - 1;
      Value initArg = forOp.getInitArgs()[iterArgIdx];
      auto allocOp = initArg.getDefiningOp<memref::AllocOp>();
      assert(allocOp && "allocOp is null");

      auto forOpOrig = cast<scf::ForOp>(replaced2Origin[forOp.getOperation()]);
      Value initArgOrig = forOpOrig.getInitArgs()[iterArgIdx];
      bool initArgHasOneUse = initArgOrig.hasOneUse();

      // If the accumulator buffer can be reused, use oacc to cache and compute
      auto accReuseAttr = dyn_cast<StringAttr>(op->getAttr(kAccReuseCandidate));
      assert(accReuseAttr && "acc_reuse_candidate attr is not a StringAttr");
      bool isOaccReuse = accReuseAttr.getValue() == kAccReuseOacc;
      bool accInitIsZero = accLoadVal == kAccLoadNone;

      // Dynamic or zero bounds may skip the loop body; a static positive trip
      // count keeps the existing optimization untouched.
      bool mayBeZeroTrip = true;
      if (auto lbCst = getConstantInt(lb))
        if (auto ubCst = getConstantInt(ub))
          if (auto stepCst = getConstantInt(forOp.getStep()))
            if (*stepCst > 0 && *lbCst < *ubCst)
              mayBeZeroTrip = false;

      bool zeroFillRemoved = false;
      if (initArgHasOneUse)
        zeroFillRemoved = removeRedundantZeroFill(rewriter, allocOp);

      // If the init arg is from a matrix load, set useBiasVal to true
      bool initFromMatrixLoad =
          llvm::any_of(initArg.getUsers(),
                       [](Operation *u) { return isa<gcu::MatrixLoadOp>(u); });
      if (initFromMatrixLoad)
        useBiasVal =
            rewriter.create<arith::ConstantOp>(loc, rewriter.getBoolAttr(true));

      if (isOaccReuse) {
        // Load from local to oacc
        if (accLoadVal == kAccLoadLocal || accLoadVal == kAccLoadConstant) {
          auto initArgType = cast<MemRefType>(initArg.getType());
          {
            OpBuilder::InsertionGuard guard(rewriter);
            rewriter.setInsertionPoint(forOp);
            Value oaccAlloca = createOaccAllocaFromType(
                rewriter, loc, initArgType, allocaReuseGroupMap, reuseGroup);
            configOaccLoadFromLocal(oaccAlloca, initArg);
            forOp.getInitArgsMutable()[iterArgIdx].set(oaccAlloca);
          }
          useBiasVal = rewriter.create<arith::ConstantOp>(
              loc, rewriter.getBoolAttr(true));
        } else if (allocOp) {
          Value oaccAlloca = createOaccAlloca(rewriter, allocOp,
                                              allocaReuseGroupMap, reuseGroup);
          // The zero-fill loop may be shared with other buffers, in which case
          // it is kept alive and still references allocOp; leave the buffer in
          // place and only point the loop-carried accumulator at the OACC.
          if (initArgHasOneUse && zeroFillRemoved) {
            for (auto *user :
                 llvm::make_early_inc_range(allocOp.getResult().getUsers())) {
              if (isa<memref::DeallocOp>(user))
                rewriter.eraseOp(user);
            }
            rewriter.replaceOp(allocOp, oaccAlloca);
          } else {
            forOp.getInitArgsMutable()[iterArgIdx].set(oaccAlloca);
          }
          if (mayBeZeroTrip && accInitIsZero) {
            // Zero the OACC when the loop is skipped.
            emitZeroTripFill(rewriter, loc, lb, ub, forOp, oaccAlloca,
                             /*useTarStore=*/false);
          }
        }

        // Store from oacc to local
        {
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointAfter(forOp);
          Value forResult = forOp->getResult(iterArgIdx);
          configOaccStoreToLocal(forResult, /*publishLoopResult=*/true,
                                 forOpOrig->getResult(iterArgIdx));
        }
      } else if (mayBeZeroTrip && zeroFillRemoved &&
                 isSplatZeroConstant(initArgOrig)) {
        // Local reuse has no OACC alloca to vector-store; clear the local
        // accumulator with tar_store ops when the loop is skipped.
        emitZeroTripFill(rewriter, loc, lb, ub, forOp, initArg,
                         /*useTarStore=*/true);
      }
      LLVM_DEBUG(llvm::dbgs() << "TTDotOpLowering: reusing accumulator buffer "
                                 "for in-place matmul\n");
    } else if (useOaccCache) {
      // Matrix load to oacc
      Value accMemRef = adaptor.getC();
      auto allocOp = accMemRef.getDefiningOp<memref::AllocOp>();

      Value accOrig = op.getC();
      bool accHasOneUse = accOrig.hasOneUse();
      bool zeroFillRemoved = false;
      if (allocOp && accHasOneUse)
        zeroFillRemoved = removeRedundantZeroFill(rewriter, allocOp);

      // Load from local to oacc
      if (accLoadVal == kAccLoadLocal || accLoadVal == kAccLoadConstant) {
        output = createOaccAllocaFromType(rewriter, loc, resultMemRefType,
                                          allocaReuseGroupMap, reuseGroup);
        configOaccLoadFromLocal(output, accMemRef);
        useBiasVal =
            rewriter.create<arith::ConstantOp>(loc, rewriter.getBoolAttr(true));
      } else if (accLoadVal == kAccLoadGlobal) {
        assert(allocOp && "allocOp is null for kAccLoadGlobal path");
        output = createOaccAlloca(rewriter, allocOp, allocaReuseGroupMap,
                                  reuseGroup);
        if (accHasOneUse && zeroFillRemoved) {
          for (auto *user :
               llvm::make_early_inc_range(allocOp.getResult().getUsers())) {
            if (isa<memref::DeallocOp>(user))
              rewriter.eraseOp(user);
          }
          rewriter.replaceOp(allocOp, output);
        }
        useBiasVal =
            rewriter.create<arith::ConstantOp>(loc, rewriter.getBoolAttr(true));
      } else if (accLoadVal == kAccLoadOacc) {
        output = accMemRef;
        useBiasVal =
            rewriter.create<arith::ConstantOp>(loc, rewriter.getBoolAttr(true));
      } else if (allocOp) {
        output = createOaccAllocaFromType(rewriter, loc, resultMemRefType,
                                          allocaReuseGroupMap, reuseGroup);
        if (accHasOneUse && zeroFillRemoved) {
          for (auto *user :
               llvm::make_early_inc_range(allocOp.getResult().getUsers())) {
            if (isa<memref::DeallocOp>(user))
              rewriter.eraseOp(user);
          }
          rewriter.eraseOp(allocOp);
        }
        useBiasVal = rewriter.create<arith::ConstantOp>(
            loc, rewriter.getBoolAttr(false));
      }
      biasOverride = output;

      // Store from oacc to local – ops are anchored after the DotOp, so
      // they end up after the MatMulOp once the DotOp is replaced.
      {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointAfter(op);
        configOaccStoreToLocal(output, /*publishLoopResult=*/false);
      }
    } else {
      output = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                           replaced2Origin, resultMemRefType);
    }

    auto aElemTy = op.getA().getType();
    auto bElemTy = op.getB().getType();
    if (op.getType().getRank() == 2) {
      auto lhsVal = stripUnrealizedConversionCastOp(adaptor.getA());
      auto rhsVal = stripUnrealizedConversionCastOp(adaptor.getB());
      auto biasVal = biasOverride ? biasOverride : adaptor.getC();
      auto matmulOp =
          rewriter.create<gcu::MatMulOp>(loc, output, lhsVal, rhsVal, biasVal,
                                         useBiasVal, Value(), Value(), Value());
      if (op->getAttr("inputPrecision") && aElemTy.isF32() && bElemTy.isF32())
        matmulOp->setAttr("inputPrecision", op->getAttr("inputPrecision"));
      if (op->getAttr(kAccReuseCandidate))
        matmulOp->setAttr(kAccReuseCandidate, op->getAttr(kAccReuseCandidate));
      if (op->getAttr(kAccLoad))
        matmulOp->setAttr(kAccLoad, op->getAttr(kAccLoad));
      if (op->getAttr(kAccStore))
        matmulOp->setAttr(kAccStore, op->getAttr(kAccStore));
      if (op->getAttr(kRhsColumnMajor))
        matmulOp->setAttr(kRhsColumnMajor, op->getAttr(kRhsColumnMajor));
    } else {
      auto zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      auto one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
      auto lhsMemRef = stripUnrealizedConversionCastOp(adaptor.getA());
      auto lhsMemRefType = dyn_cast<MemRefType>(lhsMemRef.getType());
      auto rhsMemRef = stripUnrealizedConversionCastOp(adaptor.getB());
      auto rhsMemRefType = dyn_cast<MemRefType>(rhsMemRef.getType());
      auto biasMemRef = adaptor.getC();
      int64_t batchNum = lhsMemRefType.getShape()[0];

      auto rank3HasStaticStrides = [](MemRefType t) -> bool {
        if (t.getRank() != 3)
          return false;
        SmallVector<int64_t> strides;
        int64_t off = 0;
        if (failed(t.getStridesAndOffset(strides, off)) || strides.size() != 3)
          return false;
        for (int64_t stride : strides)
          if (ShapedType::isDynamic(stride))
            return false;
        (void)off;
        return true;
      };
      if (!rank3HasStaticStrides(lhsMemRefType) ||
          !rank3HasStaticStrides(rhsMemRefType) ||
          !rank3HasStaticStrides(resultMemRefType))
        return op.emitOpError(
            "batched dot expects rank-3 memrefs with static strides");
      if (biasMemRef &&
          !rank3HasStaticStrides(cast<MemRefType>(biasMemRef.getType())))
        return op.emitOpError(
            "batched dot expects rank-3 bias memref with static strides");

      auto sliceBatchToRank2 = [&](OpBuilder &builder, Location loc, Value src,
                                   MemRefType srcTy, Value batchIdx) -> Value {
        auto stridesAndOffset = srcTy.getStridesAndOffset();
        auto strides = stridesAndOffset.first;
        auto meta = builder.create<memref::ExtractStridedMetadataOp>(loc, src);
        Value curOffset = meta.getOffset();
        Value batchStride =
            builder.create<arith::ConstantIndexOp>(loc, strides[0]);
        Value batchOffset =
            builder.create<arith::MulIOp>(loc, batchIdx, batchStride);
        Value totalOffset =
            builder.create<arith::AddIOp>(loc, curOffset, batchOffset);

        int64_t d1 = srcTy.getDimSize(1);
        int64_t d2 = srcTy.getDimSize(2);
        MemRefType out2DType = MemRefType::get(
            {d1, d2}, srcTy.getElementType(),
            StridedLayoutAttr::get(builder.getContext(), ShapedType::kDynamic,
                                   {strides[1], strides[2]}),
            srcTy.getMemorySpace());
        return builder
            .create<memref::ReinterpretCastOp>(
                loc, out2DType, src, totalOffset,
                ArrayRef<OpFoldResult>{builder.getIndexAttr(d1),
                                       builder.getIndexAttr(d2)},
                ArrayRef<OpFoldResult>{builder.getIndexAttr(strides[1]),
                                       builder.getIndexAttr(strides[2])})
            .getResult();
      };

      scf::buildLoopNest(
          rewriter, loc, ValueRange{zero},
          ValueRange{rewriter.create<arith::ConstantIndexOp>(loc, batchNum)},
          ValueRange{one}, [&](OpBuilder &builder, Location loc, ValueRange m) {
            Value newLhs =
                sliceBatchToRank2(builder, loc, lhsMemRef, lhsMemRefType, m[0]);
            Value newRhs =
                sliceBatchToRank2(builder, loc, rhsMemRef, rhsMemRefType, m[0]);
            Value newBias;
            Value newOut =
                sliceBatchToRank2(builder, loc, output, resultMemRefType, m[0]);
            gcu::MatMulOp matmulOp;
            if (biasMemRef) {
              auto biasMemRefType = dyn_cast<MemRefType>(biasMemRef.getType());
              newBias = sliceBatchToRank2(builder, loc, biasMemRef,
                                          biasMemRefType, m[0]);
            }
            matmulOp = builder.create<gcu::MatMulOp>(
                loc, newOut, newLhs, newRhs, newBias, useBiasVal, Value(),
                Value(), Value());
            if (op->getAttr("inputPrecision") && aElemTy.isF32() &&
                bElemTy.isF32())
              matmulOp->setAttr("inputPrecision",
                                op->getAttr("inputPrecision"));
            if (op->getAttr(kAccReuseCandidate))
              matmulOp->setAttr(kAccReuseCandidate,
                                op->getAttr(kAccReuseCandidate));
            if (op->getAttr(kAccLoad))
              matmulOp->setAttr(kAccLoad, op->getAttr(kAccLoad));
            if (op->getAttr(kAccStore))
              matmulOp->setAttr(kAccStore, op->getAttr(kAccStore));
            if (op->getAttr(kRhsColumnMajor))
              matmulOp->setAttr(kRhsColumnMajor, op->getAttr(kRhsColumnMajor));
          });
    }
#if TRITON_VERSION == 35
    // Publish only on the success path: a rolled-back pattern must not leave a
    // dangling buffer behind in the context.
    if (pendingPublishKey) {
      if (!accPublishContext.buffers
               .try_emplace(pendingPublishKey, pendingPublishBuffer)
               .second)
        return rewriter.notifyMatchFailure(
            op, "duplicate OACC publish for accumulator loop result");
      accPublishContext.publishedAccumulators.push_back(
          {pendingPublishRawAcc, pendingPublishBuffer, pendingPublishStore});
    }
#endif
    leaveTritionOp(rewriter, op.getOperation());
    rewriter.replaceOp(op, replaceValue ? replaceValue : output);
    return success();
  }
};

mlir::gcu::RMWOp getGcuAtomicOp(mlir::triton::RMWOp rmw_op) {
  if (rmw_op == mlir::triton::RMWOp::AND) {
    return mlir::gcu::RMWOp::AND;
  } else if (rmw_op == mlir::triton::RMWOp::OR) {
    return mlir::gcu::RMWOp::OR;
  } else if (rmw_op == mlir::triton::RMWOp::XOR) {
    return mlir::gcu::RMWOp::XOR;
  } else if (rmw_op == mlir::triton::RMWOp::ADD) {
    return mlir::gcu::RMWOp::ADD;
  } else if (rmw_op == mlir::triton::RMWOp::FADD) {
    return mlir::gcu::RMWOp::ADD;
  } else if (rmw_op == mlir::triton::RMWOp::MAX) {
    return mlir::gcu::RMWOp::MAX;
  } else if (rmw_op == mlir::triton::RMWOp::MIN) {
    return mlir::gcu::RMWOp::MIN;
  } else if (rmw_op == mlir::triton::RMWOp::XCHG) {
    return mlir::gcu::RMWOp::XCHG;
  } else if (rmw_op == mlir::triton::RMWOp::UMAX) {
    return mlir::gcu::RMWOp::UMAX;
  } else {
    return mlir::gcu::RMWOp::UMIN;
  }
}

mlir::gcu::MemSemantic
getGcuAtomicMemSemantic(mlir::triton::MemSemantic mem_semantic) {
  if (mem_semantic == mlir::triton::MemSemantic::ACQUIRE) {
    return mlir::gcu::MemSemantic::ACQUIRE;
  } else if (mem_semantic == mlir::triton::MemSemantic::RELEASE) {
    return mlir::gcu::MemSemantic::RELEASE;
  } else if (mem_semantic == mlir::triton::MemSemantic::ACQUIRE_RELEASE) {
    return mlir::gcu::MemSemantic::ACQUIRE_RELEASE;
  } else {
    return mlir::gcu::MemSemantic::RELAXED;
  }
}

mlir::gcu::MemSyncScope
getGcuAtomicMemSyncScope(mlir::triton::MemSyncScope mem_sync) {
  if (mem_sync == mlir::triton::MemSyncScope::SYSTEM) {
    return mlir::gcu::MemSyncScope::SYSTEM;
  } else if (mem_sync == mlir::triton::MemSyncScope::CTA) {
    return mlir::gcu::MemSyncScope::CTA;
  } else {
    return mlir::gcu::MemSyncScope::GCU;
  }
}

// Build the cluster+CTA serialized atomic loop.
// Ensures at most one thread across the cluster executes at a time:
//
//   for cta = 0 .. totalCTAs:       // cluster-level serialization
//     if (flatCtaId == cta):
//       for warp = 0 .. numWarps:   // CTA-level serialization
//         if (threadId == warp):
//           elementLoop: for each element:
//             elemFn(builder, loc, iters)
//         barrier                   // intra-CTA barrier
//     cluster_barrier               // inter-CTA barrier within cluster
//
static void buildCTASerializedLoop(
    ConversionPatternRewriter &rewriter, Location loc, Operation *op,
    Value zero, Value one, SmallVector<unsigned> numElems,
    SmallVector<Value, 4> numElemValues,
    llvm::function_ref<void(OpBuilder &, Location, ValueRange)> elemFn) {
  ModuleOp module = op->getParentOfType<ModuleOp>();
  int numWarps = triton::gcu::getNumWarps(module);

  // --- Read cluster dims from module attributes ---
  auto getClusterDim = [&](StringRef name) -> int {
    if (auto attr = module->getAttrOfType<IntegerAttr>(name))
      return attr.getInt();
    return 1;
  };
  int clusterDimX = getClusterDim("ttg.cluster-dims-x");
  int clusterDimY = getClusterDim("ttg.cluster-dims-y");
  int clusterDimZ = getClusterDim("ttg.cluster-dims-z");
  int totalCTAs = clusterDimX * clusterDimY * clusterDimZ;

  // --- Compute flat CTA ID within the cluster ---
  // flatCtaId = ctaIdX + ctaIdY * clusterDimX   (clusterDimZ == 1)
  auto ctaIdX = rewriter.create<gcu::CTAIdOp>(loc, rewriter.getIndexType(),
                                              rewriter.getI32IntegerAttr(0));
  auto ctaIdY = rewriter.create<gcu::CTAIdOp>(loc, rewriter.getIndexType(),
                                              rewriter.getI32IntegerAttr(1));
  auto dimXVal = rewriter.create<arith::ConstantIndexOp>(loc, clusterDimX);
  auto flatCtaId = rewriter.create<arith::AddIOp>(
      loc, ctaIdX, rewriter.create<arith::MulIOp>(loc, ctaIdY, dimXVal));

  auto totalCTAsVal = rewriter.create<arith::ConstantIndexOp>(loc, totalCTAs);

  // --- Outer loop: CTAs in the cluster take turns ---
  auto ctaLoop = rewriter.create<scf::ForOp>(loc, zero, totalCTAsVal, one);
  {
    OpBuilder::InsertionGuard ctaGuard(rewriter);
    rewriter.setInsertionPointToStart(ctaLoop.getBody());
    Value ctaIv = ctaLoop.getInductionVar();
    auto isMyCTA = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                  flatCtaId, ctaIv);

    rewriter.create<scf::IfOp>(
        loc, isMyCTA, [&](OpBuilder ctaBuilder, Location loc) {
          if (numWarps <= 1) {
            scf::buildLoopNest(
                ctaBuilder, loc, SmallVector<Value, 4>(numElems.size(), zero),
                numElemValues, SmallVector<Value, 4>(numElems.size(), one),
                elemFn);
          } else {
            // --- Inner loop: warps take turns within this CTA ---
            auto numWarpsVal =
                ctaBuilder.create<arith::ConstantIndexOp>(loc, numWarps);
            auto threadId =
                ctaBuilder.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);

            auto warpLoop =
                ctaBuilder.create<scf::ForOp>(loc, zero, numWarpsVal, one);
            {
              OpBuilder::InsertionGuard warpGuard(ctaBuilder);
              ctaBuilder.setInsertionPointToStart(warpLoop.getBody());
              Value warpIv = warpLoop.getInductionVar();
              auto isMyWarp = ctaBuilder.create<arith::CmpIOp>(
                  loc, arith::CmpIPredicate::eq, threadId, warpIv);

              ctaBuilder.create<scf::IfOp>(
                  loc, isMyWarp, [&](OpBuilder warpBuilder, Location loc) {
                    scf::buildLoopNest(
                        warpBuilder, loc,
                        SmallVector<Value, 4>(numElems.size(), zero),
                        numElemValues,
                        SmallVector<Value, 4>(numElems.size(), one), elemFn);
                    warpBuilder.create<scf::YieldOp>(loc);
                  });
              ctaBuilder.create<gpu::BarrierOp>(loc);
            }
          }
          ctaBuilder.create<scf::YieldOp>(loc);
        });
    rewriter.create<gcu::ClusterBarrierOp>(loc);
  }
}

// Emit a software RMW:
//   old = load(memref[idx]);
//   new = op(old, val);
//   store(memref[idx], new);
//   return old.
static Value emitSoftwareRMW(OpBuilder &builder, Location loc,
                             mlir::triton::RMWOp rmwOp, Value memref, Value idx,
                             Value val, Type elemType) {
  auto old =
      builder.create<memref::LoadOp>(loc, elemType, memref, ValueRange{idx});
  Value newVal;
  bool isFloat = mlir::isa<FloatType>(elemType);
  if (rmwOp == mlir::triton::RMWOp::ADD || rmwOp == mlir::triton::RMWOp::FADD) {
    newVal = isFloat ? builder.create<arith::AddFOp>(loc, old, val).getResult()
                     : builder.create<arith::AddIOp>(loc, old, val).getResult();
  } else if (rmwOp == mlir::triton::RMWOp::AND) {
    newVal = builder.create<arith::AndIOp>(loc, old, val);
  } else if (rmwOp == mlir::triton::RMWOp::OR) {
    newVal = builder.create<arith::OrIOp>(loc, old, val);
  } else if (rmwOp == mlir::triton::RMWOp::XOR) {
    newVal = builder.create<arith::XOrIOp>(loc, old, val);
  } else if (rmwOp == mlir::triton::RMWOp::MAX) {
    newVal = isFloat
                 ? builder.create<arith::MaximumFOp>(loc, old, val).getResult()
                 : builder.create<arith::MaxSIOp>(loc, old, val).getResult();
  } else if (rmwOp == mlir::triton::RMWOp::MIN) {
    newVal = isFloat
                 ? builder.create<arith::MinimumFOp>(loc, old, val).getResult()
                 : builder.create<arith::MinSIOp>(loc, old, val).getResult();
  } else if (rmwOp == mlir::triton::RMWOp::UMAX) {
    newVal = builder.create<arith::MaxUIOp>(loc, old, val);
  } else if (rmwOp == mlir::triton::RMWOp::UMIN) {
    newVal = builder.create<arith::MinUIOp>(loc, old, val);
  } else if (rmwOp == mlir::triton::RMWOp::XCHG) {
    newVal = val;
  } else {
    llvm::report_fatal_error("unsupported RMW op for CTA software emulation");
  }
  builder.create<memref::StoreOp>(loc, newVal, memref, ValueRange{idx});
  return old;
}

// Emit a software CAS:
//   old = load(memref[idx]);
//   if (old == cmp):
//     store(memref[idx], val);
//   return old.
static Value emitSoftwareCAS(OpBuilder &builder, Location loc, Value memref,
                             Value idx, Value cmp, Value val, Type elemType) {
  auto old =
      builder.create<memref::LoadOp>(loc, elemType, memref, ValueRange{idx});
  Value isEqual;
  if (mlir::isa<FloatType>(elemType))
    isEqual =
        builder.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, old, cmp);
  else
    isEqual =
        builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, old, cmp);
  builder.create<scf::IfOp>(
      loc, isEqual, [&](OpBuilder innerBuilder, Location loc) {
        innerBuilder.create<memref::StoreOp>(loc, val, memref, ValueRange{idx});
        innerBuilder.create<scf::YieldOp>(loc);
      });
  return old;
}

static bool isAtomicOnSharedMemory(mlir::Operation *op) {
  Type ptrType;
  if (auto rmwOp = dyn_cast<triton::AtomicRMWOp>(op)) {
    ptrType = rmwOp.getPtr().getType();
  } else if (auto casOp = dyn_cast<triton::AtomicCASOp>(op)) {
    ptrType = casOp.getPtr().getType();
  }

  int addressSpace = 1;
  if (auto tensorTy = dyn_cast_or_null<TensorType>(ptrType)) {
    if (auto ptrElemTy =
            dyn_cast<triton::PointerType>(tensorTy.getElementType()))
      addressSpace = ptrElemTy.getAddressSpace();
  } else if (auto ptrTy = dyn_cast<triton::PointerType>(ptrType)) {
    addressSpace = ptrTy.getAddressSpace();
  }
  return addressSpace == 3 || addressSpace == 2;
}

struct TTAtomicRMWOpLowering : SharedConversionPattern<triton::AtomicRMWOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::AtomicRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    auto op_attr = getGcuAtomicOp(op.getAtomicRmwOp());
    auto mem_semantic = getGcuAtomicMemSemantic(op.getSem());
    auto mem_sync_scope = getGcuAtomicMemSyncScope(op.getScope());
    bool isCtaScope = mem_sync_scope == mlir::gcu::MemSyncScope::CTA;
    bool isSharedMem = isAtomicOnSharedMemory(op.getOperation());

    if (isCtaScope && !isSharedMem) {
      mem_sync_scope = mlir::gcu::MemSyncScope::GCU;
      isCtaScope = false;
    }

    if (op.getVal().getType().isIntOrFloat()) {
      mlir::Value ptr = adaptor.getPtr();
      mlir::Value val = adaptor.getVal();
      auto mask =
          adaptor.getMask()
              ? adaptor.getMask()
              : rewriter.create<arith::ConstantIntOp>(loc, 1, 1).getResult();
      auto zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      auto masterWarpId = getMasterThreadId(op.getOperation());
      auto isMasterThread =
          rewriter
              .create<arith::CmpIOp>(
                  loc, arith::CmpIPredicate::eq,
                  rewriter.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x),
                  rewriter.create<arith::ConstantIndexOp>(loc, masterWarpId))
              .getResult();
      auto thread_mask =
          rewriter.create<arith::AndIOp>(loc, mask, isMasterThread).getResult();

      auto elemType = op.getResult().getType();
      auto memrefType =
          MemRefType::get(SmallVector<int64_t>{1}, elemType, AffineMap{},
                          rewriter.getI64IntegerAttr(2) /*shared memory*/);
      auto lastUser =
          userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
      auto localMem = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                                  replaced2Origin, memrefType);

      if (isCtaScope) {
        ModuleOp module = op->getParentOfType<ModuleOp>();
        auto getClusterDim = [&](StringRef name) -> int {
          if (auto attr = module->getAttrOfType<IntegerAttr>(name))
            return attr.getInt();
          return 1;
        };
        int clusterDimX = getClusterDim("ttg.cluster-dims-x");
        int clusterDimY = getClusterDim("ttg.cluster-dims-y");
        int clusterDimZ = getClusterDim("ttg.cluster-dims-z");
        int totalCTAs = clusterDimX * clusterDimY * clusterDimZ;

        auto ctaIdX = rewriter.create<gcu::CTAIdOp>(
            loc, rewriter.getIndexType(), rewriter.getI32IntegerAttr(0));
        auto ctaIdY = rewriter.create<gcu::CTAIdOp>(
            loc, rewriter.getIndexType(), rewriter.getI32IntegerAttr(1));
        auto dimXVal =
            rewriter.create<arith::ConstantIndexOp>(loc, clusterDimX);
        auto flatCtaId = rewriter.create<arith::AddIOp>(
            loc, ctaIdX, rewriter.create<arith::MulIOp>(loc, ctaIdY, dimXVal));
        auto totalCTAsVal =
            rewriter.create<arith::ConstantIndexOp>(loc, totalCTAs);
        auto one = rewriter.create<arith::ConstantIndexOp>(loc, 1);

        auto ctaLoop =
            rewriter.create<scf::ForOp>(loc, zero, totalCTAsVal, one);
        {
          OpBuilder::InsertionGuard ctaGuard(rewriter);
          rewriter.setInsertionPointToStart(ctaLoop.getBody());
          Value ctaIv = ctaLoop.getInductionVar();
          auto isMyCTA = rewriter.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::eq, flatCtaId, ctaIv);

          rewriter.create<scf::IfOp>(
              loc, isMyCTA, [&](OpBuilder ctaBuilder, Location loc) {
                ctaBuilder.create<scf::IfOp>(
                    loc, thread_mask,
                    [&](OpBuilder innerBuilder, Location loc) {
                      auto dynMemType = MemRefType::get(
                          ArrayRef<int64_t>{ShapedType::kDynamic}, elemType);
                      auto buffer = innerBuilder.create<gcu::PtrToMemRefOp>(
                          loc, dynMemType, ptr);
                      auto oldVal = emitSoftwareRMW(innerBuilder, loc,
                                                    op.getAtomicRmwOp(), buffer,
                                                    zero, val, elemType);
                      innerBuilder.create<memref::StoreOp>(
                          loc, oldVal, localMem, ValueRange{zero});
                      innerBuilder.create<scf::YieldOp>(loc);
                    });
                ctaBuilder.create<scf::YieldOp>(loc);
              });
          rewriter.create<gcu::ClusterBarrierOp>(loc);
        }
      } else {
        rewriter.create<scf::IfOp>(
            loc, thread_mask, [&](OpBuilder builder, Location loc) {
              if (op.getSem() == mlir::triton::MemSemantic::RELEASE ||
                  op.getSem() == mlir::triton::MemSemantic::ACQUIRE_RELEASE)
                builder.create<gcu::MFenceOp>(loc, gcu::MFenceType::Device);

              auto atomicRMWOp = rewriter.create<mlir::gcu::AtomicRMWOp>(
                  loc, elemType, op_attr, ptr, val, mem_semantic,
                  mem_sync_scope);
              builder.create<memref::StoreOp>(loc, atomicRMWOp.getResult(),
                                              localMem, ValueRange{zero});

              if (op.getSem() == mlir::triton::MemSemantic::ACQUIRE ||
                  op.getSem() == mlir::triton::MemSemantic::ACQUIRE_RELEASE)
                builder.create<gcu::MFenceOp>(loc, gcu::MFenceType::Device);
              builder.create<scf::YieldOp>(loc);
            });
      }
      if (op->use_empty()) {
        rewriter.eraseOp(op);
      } else {
        rewriter.create<gpu::BarrierOp>(loc);
        rewriter.replaceOpWithNewOp<memref::LoadOp>(op, elemType, localMem,
                                                    ValueRange{zero});
      }
      return success();
    } else if (mlir::isa<mlir::TensorType>(op.getVal().getType())) {
      mlir::Value ptrs = adaptor.getPtr();
      mlir::Value vals = adaptor.getVal();
      mlir::Value masks = adaptor.getMask();
      auto tensor_type = dyn_cast<mlir::TensorType>(op.getResult().getType());
      auto elemType = tensor_type.getElementType();
      auto zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      auto one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
      auto true_bool = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
      auto numElems = triton::gcu::getElemsPerThread(op.getType());
      auto numElemValues = getElemsPerThread(rewriter, loc, op.getType());

      bool hasUsers = !op.getResult().use_empty();
      Value output;
      // The atomic runs only on the non-redundant warp, but its returned old
      // value must be visible to every consuming warp. Relay it via shared
      // memory instead of the per-warp private buffer.
      Value sharedOutput;
      SmallVector<Value, 4> warpOffsets;
      auto relayIdx = [&](OpBuilder &b, Location l, ValueRange iters) {
        SmallVector<Value> idx;
        for (unsigned i = 0; i < iters.size(); ++i)
          idx.push_back(b.create<arith::AddIOp>(
              l,
              b.create<arith::IndexCastOp>(l, b.getIndexType(), warpOffsets[i]),
              iters[i]));
        return idx;
      };
      if (hasUsers) {
        auto resultType = dyn_cast<MemRefType>(
            getTypeConverter()->convertType(op.getResult().getType()));
        auto lastUser =
            userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
        output = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                             replaced2Origin, resultType);

        // zero-init output so masked-off elements don't produce garbage values.
        Value zeroVal;
        if (mlir::isa<FloatType>(elemType))
          zeroVal = rewriter.create<arith::ConstantFloatOp>(
              loc, cast<FloatType>(elemType),
              APFloat::getZero(cast<FloatType>(elemType).getFloatSemantics()));
        else
          zeroVal = rewriter.create<arith::ConstantIntOp>(loc, elemType, 0);
        auto totalNumElems = triton::gcu::getTotalElemsPerThread(op.getType());
        auto tag = pTagPool.getPrivateSyncTagInfo(op.getOperation());
        doMemset(rewriter, tag, op.getOperation(), output, zeroVal,
                 totalNumElems);

        auto rType = cast<RankedTensorType>(op.getResult().getType());
        auto shapePerCTA =
            triton::gpu::getShapePerCTA(rType.getEncoding(), rType.getShape());
        auto sharedType = MemRefType::get(
            shapePerCTA, resultType.getElementType(), AffineMap{},
            rewriter.getI64IntegerAttr(2) /*shared memory*/);
        sharedOutput = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                                   replaced2Origin, sharedType);

        auto warpIds = getWarpIds(rewriter, loc, op.getType());
        for (unsigned i = 0; i < resultType.getRank(); ++i) {
          warpOffsets.push_back(rewriter.create<arith::MulIOp>(
              loc, rewriter.create<arith::ConstantIntOp>(loc, numElems[i], 32),
              rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(),
                                                  warpIds[i])));
        }
      }

      auto freeWarpMask = triton::gcu::getFreeWarpMask(op.getType());
      bool hasWarpRedundancy =
          llvm::any_of(freeWarpMask, [](bool b) { return !b; });
      int32_t warpBitmask = 0;
      if (hasWarpRedundancy) {
        for (unsigned i = 0; i < freeWarpMask.size(); ++i)
          if (freeWarpMask[i])
            warpBitmask |= (1 << i);
      }

      if (isCtaScope) {
        buildCTASerializedLoop(
            rewriter, loc, op.getOperation(), zero, one, numElems,
            numElemValues,
            [&](OpBuilder &elemBuilder, Location loc, ValueRange iters) {
              auto ptr_int =
                  elemBuilder.create<memref::LoadOp>(loc, ptrs, iters)
                      .getResult();
              auto ptr = elemBuilder.create<gcu::IntToPtrOp>(
                  loc, gcu::PtrType::get(getContext(), elemType), ptr_int);
              auto val = elemBuilder.create<memref::LoadOp>(loc, vals, iters)
                             .getResult();
              auto mask =
                  adaptor.getMask()
                      ? elemBuilder.create<memref::LoadOp>(loc, masks, iters)
                            .getResult()
                      : elemBuilder.create<arith::ConstantIntOp>(loc, 1, 1)
                            .getResult();
              Value thread_select =
                  elemBuilder
                      .create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                             mask, true_bool)
                      .getResult();

              if (hasWarpRedundancy) {
                auto threadId =
                    elemBuilder.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
                auto tidI32 = elemBuilder.create<arith::IndexCastOp>(
                    loc, elemBuilder.getI32Type(), threadId);
                auto bitmaskVal = elemBuilder.create<arith::ConstantIntOp>(
                    loc, warpBitmask, 32);
                auto shifted =
                    elemBuilder.create<arith::ShRUIOp>(loc, bitmaskVal, tidI32);
                auto oneI32 =
                    elemBuilder.create<arith::ConstantIntOp>(loc, 1, 32);
                auto bit =
                    elemBuilder.create<arith::AndIOp>(loc, shifted, oneI32);
                auto zeroI32 =
                    elemBuilder.create<arith::ConstantIntOp>(loc, 0, 32);
                auto isNonRedundant = elemBuilder.create<arith::CmpIOp>(
                    loc, arith::CmpIPredicate::ne, bit, zeroI32);
                thread_select =
                    elemBuilder
                        .create<arith::AndIOp>(loc, thread_select,
                                               isNonRedundant.getResult())
                        .getResult();
              }

              elemBuilder.create<scf::IfOp>(
                  loc, thread_select,
                  [&](OpBuilder innerBuilder, Location loc) {
                    auto dynMemType = MemRefType::get(
                        ArrayRef<int64_t>{ShapedType::kDynamic}, elemType);
                    auto buffer = innerBuilder.create<gcu::PtrToMemRefOp>(
                        loc, dynMemType, ptr);
                    auto oldVal =
                        emitSoftwareRMW(innerBuilder, loc, op.getAtomicRmwOp(),
                                        buffer, zero, val, elemType);
                    if (hasUsers) {
                      innerBuilder.create<memref::StoreOp>(loc, oldVal, output,
                                                           iters);
                    }
                    innerBuilder.create<scf::YieldOp>(loc);
                  });
            });
      } else {
        scf::buildLoopNest(
            rewriter, loc, SmallVector<Value, 4>(numElems.size(), zero),
            numElemValues, SmallVector<Value, 4>(numElems.size(), one),
            [&](OpBuilder &builder, Location loc, ValueRange iters) {
              auto ptr_int =
                  builder.create<memref::LoadOp>(loc, ptrs, iters).getResult();
              auto ptr = builder.create<gcu::IntToPtrOp>(
                  loc, gcu::PtrType::get(getContext(), elemType), ptr_int);
              auto val =
                  builder.create<memref::LoadOp>(loc, vals, iters).getResult();
              auto mask =
                  adaptor.getMask()
                      ? builder.create<memref::LoadOp>(loc, masks, iters)
                            .getResult()
                      : builder.create<arith::ConstantIntOp>(loc, 1, 1)
                            .getResult();
              Value thread_select =
                  builder
                      .create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                             mask, true_bool)
                      .getResult();

              if (hasWarpRedundancy) {
                auto threadId =
                    builder.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
                auto tidI32 = builder.create<arith::IndexCastOp>(
                    loc, builder.getI32Type(), threadId);
                auto bitmaskVal =
                    builder.create<arith::ConstantIntOp>(loc, warpBitmask, 32);
                auto shifted =
                    builder.create<arith::ShRUIOp>(loc, bitmaskVal, tidI32);
                auto oneI32 = builder.create<arith::ConstantIntOp>(loc, 1, 32);
                auto bit = builder.create<arith::AndIOp>(loc, shifted, oneI32);
                auto zeroI32 = builder.create<arith::ConstantIntOp>(loc, 0, 32);
                auto isNonRedundant = builder.create<arith::CmpIOp>(
                    loc, arith::CmpIPredicate::ne, bit, zeroI32);
                thread_select =
                    builder
                        .create<arith::AndIOp>(loc, thread_select,
                                               isNonRedundant.getResult())
                        .getResult();
              }

              builder.create<scf::IfOp>(
                  loc, thread_select, [&](OpBuilder builder, Location loc) {
                    if (op.getSem() == mlir::triton::MemSemantic::RELEASE ||
                        op.getSem() ==
                            mlir::triton::MemSemantic::ACQUIRE_RELEASE)
                      builder.create<gcu::MFenceOp>(loc,
                                                    gcu::MFenceType::Device);

                    auto atomicRMWOp = builder.create<mlir::gcu::AtomicRMWOp>(
                        loc, elemType, op_attr, ptr, val, mem_semantic,
                        mem_sync_scope);
                    if (hasUsers) {
                      builder.create<memref::StoreOp>(
                          loc, atomicRMWOp.getResult(), sharedOutput,
                          relayIdx(builder, loc, iters));
                    }
                    if (op.getSem() == mlir::triton::MemSemantic::ACQUIRE ||
                        op.getSem() ==
                            mlir::triton::MemSemantic::ACQUIRE_RELEASE)
                      builder.create<gcu::MFenceOp>(loc,
                                                    gcu::MFenceType::Device);
                    builder.create<scf::YieldOp>(loc);
                  });
            });
        rewriter.create<gpu::BarrierOp>(loc);

        // Read the relayed old value back into the private result buffer
        if (hasUsers) {
          scf::buildLoopNest(
              rewriter, loc, SmallVector<Value, 4>(numElems.size(), zero),
              numElemValues, SmallVector<Value, 4>(numElems.size(), one),
              [&](OpBuilder &builder, Location loc, ValueRange iters) {
                auto v = builder.create<memref::LoadOp>(
                    loc, sharedOutput, relayIdx(builder, loc, iters));
                builder.create<memref::StoreOp>(loc, v, output, iters);
              });
        }
      }
      leaveTritionOp(rewriter, op.getOperation());
      if (hasUsers) {
        rewriter.replaceOp(op, output);
      } else {
        rewriter.eraseOp(op);
      }
      return success();
    }
    return failure();
  }
};

struct TTAtomicCASOpLowering : SharedConversionPattern<triton::AtomicCASOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::AtomicCASOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    auto mem_semantic = getGcuAtomicMemSemantic(op.getSem());
    auto mem_sync_scope = getGcuAtomicMemSyncScope(op.getScope());
    bool isCtaScope = mem_sync_scope == mlir::gcu::MemSyncScope::CTA;
    bool isSharedMem = isAtomicOnSharedMemory(op.getOperation());

    if (isCtaScope && !isSharedMem) {
      mem_sync_scope = mlir::gcu::MemSyncScope::GCU;
      isCtaScope = false;
    }

    if (op.getVal().getType().isIntOrFloat()) {
      mlir::Value ptr = adaptor.getPtr();
      mlir::Value cmp = adaptor.getCmp();
      mlir::Value val = adaptor.getVal();
      if (isCtaScope) {
        auto elemType = op.getResult().getType();
        auto dynMemType =
            MemRefType::get(ArrayRef<int64_t>{ShapedType::kDynamic}, elemType);
        auto buffer = rewriter.create<gcu::PtrToMemRefOp>(loc, dynMemType, ptr);
        auto zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
        auto oldVal = emitSoftwareCAS(rewriter, loc, buffer, zero, cmp, val,
                                      op.getResult().getType());
        rewriter.replaceOp(op, oldVal);
      } else {
        auto resTy = op.getResult().getType();
        auto casTy = resTy;
        bool needsBitcast = resTy.isF32();
        if (needsBitcast) {
          auto i32Ty = rewriter.getI32Type();
          casTy = i32Ty;
          ptr = rewriter.create<gcu::IntToPtrOp>(
              loc, gcu::PtrType::get(getContext(), i32Ty),
              rewriter.create<gcu::PtrToIntOp>(loc, ptr));
          cmp = rewriter.create<arith::BitcastOp>(loc, i32Ty, cmp);
          val = rewriter.create<arith::BitcastOp>(loc, i32Ty, val);
        }
        auto new_op = rewriter.create<mlir::gcu::AtomicCASOp>(
            loc, casTy, ptr, cmp, val, mem_semantic, mem_sync_scope);
        mlir::Value result = new_op.getResult();
        if (needsBitcast)
          result = rewriter.create<arith::BitcastOp>(loc, resTy, result);
        rewriter.replaceOp(op, result);
      }
      return success();
    } else if (mlir::isa<mlir::TensorType>(op.getVal().getType())) {
      mlir::Value ptrs = adaptor.getPtr();
      mlir::Value cmps = adaptor.getCmp();
      mlir::Value vals = adaptor.getVal();
      auto tensor_type = dyn_cast<mlir::TensorType>(op.getResult().getType());
      auto elemType = tensor_type.getElementType();
      auto zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      auto one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
      auto numElems = triton::gcu::getElemsPerThread(op.getType());
      auto numElemValues = getElemsPerThread(rewriter, loc, op.getType());

      bool hasUsers = !op.getResult().use_empty();
      Value output;
      if (hasUsers) {
        auto resultType = dyn_cast<MemRefType>(
            getTypeConverter()->convertType(op.getResult().getType()));
        auto lastUser =
            userAnalysis.getLastUser(op.getOperation()->getResults()[0]);
        output = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                             replaced2Origin, resultType);

        // zero-init output so masked-off elements don't produce garbage values.
        Value zeroVal;
        if (mlir::isa<FloatType>(elemType))
          zeroVal = rewriter.create<arith::ConstantFloatOp>(
              loc, cast<FloatType>(elemType),
              APFloat::getZero(cast<FloatType>(elemType).getFloatSemantics()));
        else
          zeroVal = rewriter.create<arith::ConstantIntOp>(loc, elemType, 0);
        auto totalNumElems = triton::gcu::getTotalElemsPerThread(op.getType());
        auto tag = pTagPool.getPrivateSyncTagInfo(op.getOperation());
        doMemset(rewriter, tag, op.getOperation(), output, zeroVal,
                 totalNumElems);
      }

      if (isCtaScope) {
        // CTA scope: serialize across subthreads for correctness.
        buildCTASerializedLoop(
            rewriter, loc, op.getOperation(), zero, one, numElems,
            numElemValues,
            [&](OpBuilder &elemBuilder, Location loc, ValueRange iters) {
              auto ptr_int =
                  elemBuilder.create<memref::LoadOp>(loc, ptrs, iters)
                      .getResult();
              auto ptr = elemBuilder.create<gcu::IntToPtrOp>(
                  loc, gcu::PtrType::get(getContext(), elemType), ptr_int);
              auto cmp = elemBuilder.create<memref::LoadOp>(loc, cmps, iters)
                             .getResult();
              auto val = elemBuilder.create<memref::LoadOp>(loc, vals, iters)
                             .getResult();

              auto dynMemType = MemRefType::get(
                  ArrayRef<int64_t>{ShapedType::kDynamic}, elemType);
              auto buffer =
                  elemBuilder.create<gcu::PtrToMemRefOp>(loc, dynMemType, ptr);
              auto oldVal = emitSoftwareCAS(elemBuilder, loc, buffer, zero, cmp,
                                            val, elemType);
              if (hasUsers) {
                elemBuilder.create<memref::StoreOp>(loc, oldVal, output, iters);
              }
            });
      } else {
        bool needsBitcast = elemType.isF32();
        auto casElemTy = needsBitcast ? (Type)rewriter.getI32Type() : elemType;

        scf::buildLoopNest(
            rewriter, loc, SmallVector<Value, 4>(numElems.size(), zero),
            numElemValues, SmallVector<Value, 4>(numElems.size(), one),
            [&](OpBuilder &builder, Location loc, ValueRange iters) {
              auto ptr_int =
                  builder.create<memref::LoadOp>(loc, ptrs, iters).getResult();
              auto ptr = builder.create<gcu::IntToPtrOp>(
                  loc, gcu::PtrType::get(getContext(), casElemTy), ptr_int);
              auto cmp =
                  builder.create<memref::LoadOp>(loc, cmps, iters).getResult();
              auto val =
                  builder.create<memref::LoadOp>(loc, vals, iters).getResult();

              if (needsBitcast) {
                cmp = builder.create<arith::BitcastOp>(loc, casElemTy, cmp);
                val = builder.create<arith::BitcastOp>(loc, casElemTy, val);
              }

              if (op.getSem() == mlir::triton::MemSemantic::RELEASE ||
                  op.getSem() == mlir::triton::MemSemantic::ACQUIRE_RELEASE) {
                builder.create<gcu::MFenceOp>(loc, gcu::MFenceType::Device);
              }

              auto atomicCasOp = builder.create<mlir::gcu::AtomicCASOp>(
                  loc, casElemTy, ptr, cmp, val, mem_semantic, mem_sync_scope);
              if (hasUsers) {
                Value result = atomicCasOp.getResult();
                if (needsBitcast)
                  result =
                      builder.create<arith::BitcastOp>(loc, elemType, result);
                builder.create<memref::StoreOp>(loc, result, output, iters);
              }

              if (op.getSem() == mlir::triton::MemSemantic::ACQUIRE ||
                  op.getSem() == mlir::triton::MemSemantic::ACQUIRE_RELEASE) {
                builder.create<gcu::MFenceOp>(loc, gcu::MFenceType::Device);
              }
            });
      }
      leaveTritionOp(rewriter, op.getOperation());
      if (hasUsers) {
        rewriter.replaceOp(op, output);
      } else {
        rewriter.eraseOp(op);
      }
      return success();
    }
    return failure();
  }
};

struct TTInitPipelineOpLowering
    : public SharedConversionPattern<triton::gcuws::InitPipelineOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::gcuws::InitPipelineOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    auto gcuwsPipeAS = op.getPipeline().getType().getAddressSpace().getValue();

    auto pipelineType =
        getTypeConverter()->convertType(op.getPipeline().getType());
    auto newOp = rewriter.create<gcu::AllocPipelineOp>(loc, pipelineType);
    auto pipeline = newOp.getResult();

    if (gcuwsPipeAS == triton::gcuws::AddressSpace::Local) {
      auto masterWarpId = getMasterThreadId(op.getOperation());
      auto threadId = rewriter.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
      auto isMasterThread = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::eq, threadId,
          rewriter.create<arith::ConstantIndexOp>(loc, masterWarpId));
      rewriter.create<scf::IfOp>(
          loc, isMasterThread, [&](OpBuilder &builder, Location loc) {
            builder.create<gcu::InitPipelineOp>(loc, pipeline);
            builder.create<scf::YieldOp>(loc);
          });
      mlir::Operation *nextOp = op.getOperation()->getNextNode();
      if (!llvm::isa_and_nonnull<triton::gcuws::InitPipelineOp>(nextOp)) {
        rewriter.create<gpu::BarrierOp>(loc);
      }
      leaveTritionOp(rewriter, op);
      rewriter.replaceOp(op, newOp);
    } else if (gcuwsPipeAS == triton::gcuws::AddressSpace::Workgroup) {
      auto ctaIdX = rewriter.create<gcu::CTAIdOp>(
          loc, rewriter.getIndexType(), rewriter.getI32IntegerAttr(0));
      auto ctaIdY = rewriter.create<gcu::CTAIdOp>(
          loc, rewriter.getIndexType(), rewriter.getI32IntegerAttr(1));
      auto zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      auto isZeroPosX = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::eq, ctaIdX, zero);
      auto isZeroPosY = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::eq, ctaIdY, zero);

      auto masterWarpId = getMasterThreadId(op.getOperation());
      auto threadId = rewriter.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
      auto isMasterThread = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::eq, threadId,
          rewriter.create<arith::ConstantIndexOp>(loc, masterWarpId));

      auto isInitThread =
          rewriter.create<arith::AndIOp>(loc, isZeroPosX, isZeroPosY);
      isInitThread =
          rewriter.create<arith::AndIOp>(loc, isInitThread, isMasterThread);

      rewriter.create<scf::IfOp>(
          loc, isInitThread, [&](OpBuilder &builder, Location loc) {
            builder.create<gcu::InitPipelineOp>(loc, pipeline);
            builder.create<scf::YieldOp>(loc);
          });

      mlir::Operation *nextOp = op.getOperation()->getNextNode();
      if (!llvm::isa_and_nonnull<triton::gcuws::InitPipelineOp>(nextOp)) {
        rewriter.create<gcu::ClusterBarrierOp>(loc);
      }
      leaveTritionOp(rewriter, op);
      rewriter.replaceOp(op, newOp);
    }
    return success();
  }
};

template <typename SrcOp, typename DstOp>
struct TTBarrierPipelineOpLowering : public SharedConversionPattern<SrcOp> {
  using SharedConversionPattern<SrcOp>::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(SrcOp op,
                  typename SharedConversionPattern<SrcOp>::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (this->pTagPool.isExistInMap(op.getOperation())) {
      this->pTagPool.releaseMap(op.getOperation());
    }
    assert(adaptor.getOperands().size() == 1 &&
           "TTBarrierPipelineOpLowering expects a single operand");
    auto newOp =
        rewriter.create<DstOp>(op.getLoc(), adaptor.getOperands().front());
    leaveTritionOp(rewriter, op);
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

// TLE warp_specialize with an empty default region (only a bare
// ttg.warp_yield) marks in-place warp reuse: all worker partitions run on the
// enclosing kernel's own warps, in declaration order from warp 0, instead of
// allocating extra worker warps.
static bool isInPlaceWarpReuseOp(triton::gpu::WarpSpecializeOp op) {
  if (!op->hasAttr("tle.warp_specialize"))
    return false;
  Region &defaultRegion = op.getDefaultRegion();
  if (!defaultRegion.hasOneBlock())
    return false;
  Block &block = defaultRegion.front();
  if (block.empty() || &block.front() != block.getTerminator())
    return false;
  auto yield = dyn_cast<triton::gpu::WarpYieldOp>(block.getTerminator());
  return yield && yield->getNumOperands() == 0 && yield->getNumResults() == 0;
}

struct TTGWarpSpecializeOpLowering
    : public SharedConversionPattern<triton::gpu::WarpSpecializeOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::WarpSpecializeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation()))
      pTagPool.releaseMap(op.getOperation());

    SmallVector<Type> resultTypes;
    for (auto t : op.getResultTypes())
      resultTypes.push_back(getTypeConverter()->convertType(t));

    const bool inPlaceReuse = isInPlaceWarpReuseOp(op);
    int32_t defaultNumWarps = 1;
    int32_t defaultStartId = 0;
    if (inPlaceReuse) {
      const int32_t numWarps = triton::gpu::lookupNumWarps(op);
      const int32_t totalPartitionWarps = op.getTotalPartitionWarps();
      if (totalPartitionWarps < numWarps) {
        // Partitions use the low warps; the remaining high warps execute the
        // empty default region (no work) and fall through.
        defaultStartId = totalPartitionWarps;
        defaultNumWarps = numWarps - totalPartitionWarps;
      } else {
        // All kernel warps belong to partitions. GCU's WarpSpecializeOp /
        // WarpSpecializeToSCF require a positive default range, so place a
        // dead one-warp range after the partitions (never matched by a real
        // sub-thread; it lowers to a dead scf.if).
        defaultStartId = totalPartitionWarps;
        defaultNumWarps = 1;
      }
    } else {
      defaultNumWarps = op->hasAttr("tle.warp_specialize")
                            ? triton::gpu::lookupNumWarps(op)
                            : 1;
      if (std::optional<ArrayRef<int32_t>> startIds =
              op.getWarpGroupStartIds()) {
        // TLE WS: compute (dot/consumer) partitions must occupy lower warp_ids
        // (starting from 0), DTE (load/producer) partitions get higher
        // warp_ids. By convention, DTE partitions use 1 warp, compute
        // partitions use >1. AllocateWarpGroups sets partitionStartId
        // accordingly:
        // - Compute-default (defaultNumWarps >= totalPartitionWarps):
        //   partitions (DTE) start at defaultNumWarps, default (compute) at 0.
        // - DTE-default (defaultNumWarps < totalPartitionWarps):
        //   partitions (compute) start at 0, default (DTE) after all
        //   partitions.
        // Here we derive defaultStartId from the partitionStartId set by
        // AllocateWarpGroups.
        if (op->hasAttr("tle.warp_specialize")) {
          int32_t partitionStartId = startIds->front();
          if (partitionStartId == 0) {
            // Partitions (compute) are at warp 0; default (DTE) placed after.
            defaultStartId = partitionStartId + op.getTotalPartitionWarps();
          }
          // else: default (compute) is at warp 0; partitions (DTE) start at
          // defaultNumWarps. defaultStartId remains 0.
        } else {
          ArrayRef<int32_t> pnw = op.getPartitionNumWarps();
          for (unsigned i = 0; i < startIds->size(); ++i)
            defaultStartId = std::max(defaultStartId, (*startIds)[i] + pnw[i]);
        }
      }
    }
#if TRITON_VERSION >= 37
    SmallVector<Value, 8> convertedCaptures;
    convertedCaptures.reserve(op.getPartitionOp().getExplicitCaptures().size());
    for (Value capture : op.getPartitionOp().getExplicitCaptures())
      convertedCaptures.push_back(rewriter.getRemappedValue(capture));
    ValueRange captures = convertedCaptures;
#else
    ValueRange captures = adaptor.getExplicitCaptures();
#endif
    auto newOp = rewriter.create<gcu::WarpSpecializeOp>(
        op.getLoc(), resultTypes, captures,
        rewriter.getI32IntegerAttr(defaultNumWarps),
        op.getPartitionNumWarpsAttr(),
        rewriter.getI32IntegerAttr(defaultStartId),
        op.getWarpGroupStartIdsAttr(), op.getActualRegistersAttr());

    newOp.getDefaultRegion().getBlocks().clear();
    rewriter.inlineRegionBefore(op.getDefaultRegion(), newOp.getDefaultRegion(),
                                newOp.getDefaultRegion().end());

    newOp.getPartitionOpHolder().getBlocks().clear();
    rewriter.inlineRegionBefore(op.getPartitionOpHolder(),
                                newOp.getPartitionOpHolder(),
                                newOp.getPartitionOpHolder().end());

    // Lower WarpSpecializePartitionsOp inside partitionOpHolder
    triton::gpu::WarpSpecializePartitionsOp partitionsOp = nullptr;
    newOp.getPartitionOpHolder().walk(
        [&](triton::gpu::WarpSpecializePartitionsOp op) { partitionsOp = op; });

    if (partitionsOp) {
      if (pTagPool.isExistInMap(partitionsOp.getOperation()))
        pTagPool.releaseMap(partitionsOp.getOperation());

      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(partitionsOp);

      unsigned numPartitions = partitionsOp.getPartitionRegions().size();
      auto partitionsNewOp = rewriter.create<gcu::WarpSpecializePartitionsOp>(
          partitionsOp.getLoc(), numPartitions);

      for (unsigned i = 0; i < numPartitions; ++i) {
        auto &block = partitionsOp.getPartitionRegions()[i].front();
        TypeConverter::SignatureConversion signatureConversion(
            block.getNumArguments());

        for (auto [idx, type] : llvm::enumerate(block.getArgumentTypes())) {
          SmallVector<Type, 8> converted;
          converted.push_back(getTypeConverter()->convertType(type));
          signatureConversion.addInputs(idx, converted);
        }

        partitionsNewOp.getPartitionRegions()[i].getBlocks().clear();
        rewriter.inlineRegionBefore(
            partitionsOp.getPartitionRegions()[i],
            partitionsNewOp.getPartitionRegions()[i],
            partitionsNewOp.getPartitionRegions()[i].end());
        if (failed(rewriter.convertRegionTypes(
                &partitionsNewOp.getPartitionRegions()[i], *getTypeConverter(),
                &signatureConversion)))
          return failure();
      }

      replaced2Origin[partitionsNewOp.getOperation()] =
          partitionsOp.getOperation();
      rewriter.eraseOp(partitionsOp);
    }

    replaced2Origin[newOp.getOperation()] = op.getOperation();
    leaveTritionOp(rewriter, op);
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct TTGWarpYieldOpLowering
    : public SharedConversionPattern<triton::gpu::WarpYieldOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::WarpYieldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation()))
      pTagPool.releaseMap(op.getOperation());
    auto newOp =
        rewriter.create<gcu::WarpYieldOp>(op.getLoc(), adaptor.getValues());
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct TTGWarpReturnOpLowering
    : public SharedConversionPattern<triton::gpu::WarpReturnOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::WarpReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation()))
      pTagPool.releaseMap(op.getOperation());
    auto newOp = rewriter.create<gcu::WarpReturnOp>(op.getLoc());
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

#if TRITON_VERSION >= 37
// have BarrierOp after triton 3.7
struct TTGBarrierOpLowering
    : public SharedConversionPattern<triton::gpu::BarrierOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::BarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op.getOperation());
    if (pTagPool.isExistInMap(op.getOperation()))
      pTagPool.releaseMap(op.getOperation());
    auto newOp = rewriter.create<gpu::BarrierOp>(op.getLoc());
    rewriter.replaceOp(op, newOp);
    return success();
  }
};
#endif

struct TTGatherOpLowering : SharedConversionPattern<triton::GatherOp> {
  using SharedConversionPattern::SharedConversionPattern;

  LogicalResult
  matchAndRewrite(triton::GatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    enterTritionOp(rewriter, op);
    ModuleOp module = op->getParentOfType<ModuleOp>();
    if (triton::gcu::getNumWarps(module) != 1) {
      // TODO(peng.tian) handle this case
      return failure();
    }
    if (pTagPool.isExistInMap(op.getOperation())) {
      pTagPool.releaseMap(op.getOperation());
    }
    auto loc = op.getLoc();
    auto axis = op.getAxis();
    auto resultType = op.getResult().getType();
    auto rank = resultType.getRank();

    bool applyGeneralImpl = axis != rank - 1;
    auto indices = adaptor.getIndices();
    auto indexElementType =
        cast<MemRefType>(indices.getType()).getElementType();
    if (!indexElementType.isInteger(32) && !indexElementType.isInteger(64)) {
      applyGeneralImpl = true;
    }

    auto resultElementType = resultType.getElementType();
    auto elemsPerThread = triton::gcu::getElemsPerThread(resultType);
    auto bpe = std::min(triton::gcu::getBpe(resultElementType),
                        triton::gcu::getBpe(indexElementType));
    unsigned vectorLength = kOaccSizeInBytes / bpe;
    Value output;
    auto resultMemrefType =
        cast<MemRefType>(getTypeConverter()->convertType(resultType));
    if (elemsPerThread[axis] >= vectorLength && !applyGeneralImpl &&
        llvm::all_of(op->getUsers(), [](Operation *user) {
          return isa<triton::gcu::ElementwiseFusionRegionOp>(user);
        })) {
      auto allocaOp = rewriter.create<memref::AllocaOp>(loc, resultMemrefType);
      allocaOp.setAlignment(kOaccSizeInBytes);
      output = allocaOp.getResult();
    } else {
      auto lastUser = userAnalysis.getLastUser(op.getResult());
      output = syncAllocOp(rewriter, loc, lastUser, userAnalysis,
                           replaced2Origin, resultMemrefType);
    }

    auto src = adaptor.getSrc();
    SmallVector<int64_t> lowerBounds(rank, 0);
    SmallVector<int64_t> upperBounds(elemsPerThread.begin(),
                                     elemsPerThread.end());
    SmallVector<int64_t> steps(rank, 1);
    if (applyGeneralImpl) {
      affine::buildAffineLoopNest(
          rewriter, loc, lowerBounds, upperBounds, steps,
          [&](OpBuilder &builder, Location loc, ValueRange iters) {
            auto index = builder.create<memref::LoadOp>(loc, indices, iters);
            SmallVector<Value> srcIndices = iters;
            srcIndices[axis] = builder.create<arith::IndexCastOp>(
                loc, builder.getIndexType(), index);
            auto v = builder.create<memref::LoadOp>(loc, src, srcIndices);
            builder.create<memref::StoreOp>(loc, v, output, iters);
          });
    } else {
      steps[axis] = vectorLength;
      auto stride =
          cast<MemRefType>(src.getType()).getStridesAndOffset().first[axis];
      auto vectorType = VectorType::get(vectorLength, resultElementType);
      auto indexVecType = VectorType::get(vectorLength, indexElementType);
      affine::buildAffineLoopNest(
          rewriter, loc, lowerBounds, upperBounds, steps,
          [&](OpBuilder &builder, Location loc, ValueRange iters) {
            SmallVector<Value> srcIndices = iters;
            srcIndices[axis] = builder.create<arith::ConstantIndexOp>(loc, 0);
            Value indexVec = builder.create<vector::LoadOp>(loc, indexVecType,
                                                            indices, iters);
            indexVec = builder.create<arith::MulIOp>(
                loc, indexVec,
                builder.create<arith::ConstantOp>(
                    loc, DenseElementsAttr::get(
                             indexVecType, builder.getIntegerAttr(
                                               indexElementType, stride))));
            Value mask = builder.create<vector::ConstantMaskOp>(
                loc, VectorType::get({vectorLength}, builder.getIntegerType(1)),
                DenseI64ArrayAttr::get(
                    builder.getContext(),
                    ArrayRef<int64_t>{vectorLength > elemsPerThread[axis]
                                          ? elemsPerThread[axis]
                                          : vectorLength}));
            Value passThru = builder.create<arith::ConstantOp>(
                loc, DenseElementsAttr::get(
                         vectorType, builder.getZeroAttr(resultElementType)));
            Value v = builder.create<vector::GatherOp>(
                loc, vectorType, src, srcIndices, indexVec, mask, passThru);
            builder.create<vector::StoreOp>(loc, v, output, iters);
          });
    }
    leaveTritionOp(rewriter, op);
    rewriter.replaceOp(op, output);
    return success();
  }
};

} // namespace

void ConvertTritonToGCUPass::runOnOperation() {
  auto *ctx = &getContext();
  auto moduleOp = getOperation();

  // Get entry function
  Operation *entryFunc = nullptr;
  moduleOp.walk([&](triton::FuncOp funcOp) {
    if (funcOp.isPublic()) {
      entryFunc = funcOp.getOperation();
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  assert(entryFunc && "entry function not found");

  bool hasCrossCTAShare = false;
  moduleOp.walk([&](Operation *op) {
    if (isa<triton::gcu::RemoteMemDescOp>(op)) {
      hasCrossCTAShare = true;
      return WalkResult::interrupt();
    }
    auto share = op->getAttrOfType<BoolAttr>("ttg.local_alloc.mesh_share");
    if (share && share.getValue()) {
      hasCrossCTAShare = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });

  // Private tag pool
  int numWarps = triton::gcu::getTotalNumWarps(moduleOp);
  bool useAsyncSharedTag = false;
  bool useAllTags = single_kernel_slot;
  // Total shared-tag slots the pipelined DTE copies will reserve (one per stage
  // each); the fixed-size pool must be sized to hold them all. Replicas of one
  // logical copy share a run via their unique id, so count each id once.
  moduleOp.walk([&](triton::gcu::CopyGlobalToLocalOp copyOp) {
    if (Value pipe = copyOp.getPipeline()) {
      if (cast<triton::gcuws::PipelineType>(pipe.getType())
              .getAddressSpace()
              .getValue() == triton::gcuws::AddressSpace::Workgroup) {
        useAsyncSharedTag = true;
        useAllTags = true;
        return WalkResult::interrupt();
      }
    }
    auto asyncAttr =
        llvm::cast_if_present<BoolAttr>(copyOp->getAttr(kLoadAsync));
    if (asyncAttr && asyncAttr.getValue()) {
      useAsyncSharedTag = true;
      if (copyOp->getParentOfType<gcu::WarpSpecializeOp>() ||
          copyOp->getParentOfType<triton::gpu::WarpSpecializeOp>()) {
        useAllTags = true;
        return WalkResult::interrupt();
        // } else if (numWarps >= 4) {
        //   for (Operation *user : copyOp.getDstMem().getUsers()) {
        //     if (user == copyOp.getOperation())
        //       continue;
        //     if (isa<triton::DotOp>(user)) {
        //       useAllTags = true;
        //       return WalkResult::interrupt();
        //     } else if (auto localLoadOp =
        //                    dyn_cast<triton::gpu::LocalLoadOp>(user)) {
        //       if (localLoadOp->hasOneUse() &&
        //           isa<triton::DotOp>(*localLoadOp.getResult().user_begin()))
        //           {
        //         useAllTags = true;
        //         return WalkResult::interrupt();
        //       }
        //     }
        //   }
        //   return WalkResult::advance();
      }
    }
    return WalkResult::advance();
  });
  triton::gcu::DTETagPool pTagPool(entryFunc, numWarps, useAsyncSharedTag,
                                   useAllTags);

  // pre analysis base triton ir
  triton::gcu::FirstLastUserAnalysis &userAnalysis =
      getAnalysis<triton::gcu::FirstLastUserAnalysis>();

  std::map<Operation *, Operation *> replaced2Origin;
  replaced2Origin.clear();

  DenseMap<int64_t, Value> allocaReuseGroupMap;
  AccPublishContext accPublishContext;
#if TRITON_VERSION == 35
  // Record the accumulator results TTDotOpLowering must publish so consumers
  // can fail closed when the publish is not yet available (the fusion may be
  // legalized before the dot). Scanned before the conversion starts, while the
  // original IR is still intact.
  moduleOp->walk([&](triton::DotOp dot) {
    auto candidate = dot->getAttrOfType<StringAttr>(kAccReuseCandidate);
    auto accStore = dot->getAttrOfType<StringAttr>(kAccStore);
    if (!candidate || candidate.getValue() != kAccReuseOacc || !accStore ||
        accStore.getValue() != kAccStoreLocal)
      return;
    if (auto blockArg = dyn_cast<BlockArgument>(dot.getC()))
      if (auto forOp = dyn_cast<scf::ForOp>(blockArg.getOwner()->getParentOp()))
        accPublishContext.expected.insert(
            forOp->getResult(blockArg.getArgNumber() - 1));
  });
#endif
  std::map<Operation *, std::map<uint64_t, bool>>
      TTYeiledOPerandHasMultiUseStage;
  AnalysisYieldOperendUseStage(moduleOp, userAnalysis,
                               TTYeiledOPerandHasMultiUseStage);

  RewritePatternSet patterns(ctx);
  // define converter
  TypeConverter converter;
  // default
  converter.addConversion([](Type type) { return type; });
  converter.addConversion([](mlir::triton::gcu::PtrType type) {
    return gcu::PtrType::get(type.getContext(), type.getElementType());
  });
  // // pointer type
  // converter.addConversion([](triton::PointerType ptrType) -> Type {
  //   if (auto ty = dyn_cast<RankedTensorType>(ptrType.getPointeeType()))
  //     return mlir::triton::gcu::TileDescType::get(ty.getContext(), ty);
  //   return mlir::triton::gcu::PtrType::get(ptrType.getContext(),
  //                                          ptrType.getPointeeType());
  // });
  // pointer type
  converter.addConversion([](triton::PointerType ptrType) -> Type {
    if (auto ty = dyn_cast<RankedTensorType>(ptrType.getPointeeType()))
      return mlir::gcu::TileDescType::get(ty.getContext(), ty);
    return gcu::PtrType::get(ptrType.getContext(), ptrType.getPointeeType());
  });
  // tensor type
  converter.addConversion([&](TensorType tensorType) {
    auto numElems = triton::gcu::getElemsPerThread(tensorType);
    SmallVector<int64_t, 4> shape(numElems.begin(), numElems.end());
    auto elemType = converter.convertType(tensorType.getElementType());
    // todo_AT weird ptr
    if (isa<mlir::triton::gcu::PtrType>(elemType) ||
        isa<gcu::PtrType>(elemType))
      // use i64 for pointer type
      elemType = IntegerType::get(tensorType.getContext(), 64);
    if (auto tType = dyn_cast<RankedTensorType>(tensorType)) {
      auto encoding = tType.getEncoding();
      if (mlir::isa<triton::gpu::SharedEncodingTrait>(encoding)) {
        return MemRefType::get(
            shape, elemType, AffineMap{},
            IntegerAttr::get(IntegerType::get(tensorType.getContext(), 64), 2));
      } else if (isa<triton::gpu::DotOperandEncodingAttr>(encoding)) {
        return mlir::getMemRefTypeFromSharedMem(tType, elemType);
      }
    }
    return MemRefType::get(shape, elemType);
  });

  converter.addConversion([&](triton::gpu::MemDescType bufferType) {
    auto elemType = converter.convertType(bufferType.getElementType());
    return MemRefType::get(
        bufferType.getShape(), elemType, AffineMap{},
        IntegerAttr::get(IntegerType::get(bufferType.getContext(), 64), 2));
  });
  converter.addConversion([&](triton::gpu::AsyncTokenType tokenType) {
    return IntegerType::get(tokenType.getContext(), 32);
  });
  converter.addConversion([&](triton::gcuws::PipelineType pipelineType) {
    auto gcuwsPipeAS = pipelineType.getAddressSpace().getValue();
    gcu::AddressSpace space;
    switch (gcuwsPipeAS) {
    case triton::gcuws::AddressSpace::Workgroup:
      space = gcu::AddressSpace::Workgroup;
      break;
    case triton::gcuws::AddressSpace::Local:
      space = gcu::AddressSpace::Local;
      break;
    default:
      space = gcu::AddressSpace::Local;
      break;
    }
    return gcu::PipelineType::get(
        pipelineType.getContext(), pipelineType.getStageCount(),
        pipelineType.getProducerCount(), pipelineType.getConsumerCount(),
        gcu::AddressSpaceAttr::get(ctx, space), pipelineType.getInnerBarrier());
  });
  ConversionTarget target(getContext());

  mlir::triton::populateLoadStoreOpToGCUPatterns(
      converter, patterns, userAnalysis, replaced2Origin, pTagPool);
  mlir::triton::populateReduceOpToGCUPatterns(converter, patterns, userAnalysis,
                                              replaced2Origin, pTagPool,
                                              accPublishContext);
  mlir::triton::populateScanOpToGCUPatterns(converter, patterns, userAnalysis,
                                            replaced2Origin, pTagPool);
#if TRITON_VERSION == 35
  mlir::triton::populateElementwiseFusionOpToGCUPatterns(
      converter, patterns, userAnalysis, replaced2Origin, pTagPool,
      accPublishContext);
#else
  mlir::triton::populateElementwiseFusionOpToGCUPatterns(
      converter, patterns, userAnalysis, replaced2Origin, pTagPool);
#endif
  mlir::triton::populateMakeRangeOpToGCUPatterns(
      converter, patterns, userAnalysis, replaced2Origin, pTagPool);
  mlir::triton::populateTTSmemOpToGCUPatterns(converter, patterns, userAnalysis,
                                              replaced2Origin, pTagPool);
#ifdef ENABLE_TRITON_DISTRIBUTED
  mlir::triton::populateDistributedOpToGCUPatterns(
      converter, patterns, userAnalysis, replaced2Origin, pTagPool);
#endif
  mlir::triton::populateTleOpToGCUPatterns(
      converter, patterns, target, userAnalysis, replaced2Origin, pTagPool);
  mlir::triton::populateTLEFlagCxDistributeOpToGCUPatterns(
      converter, patterns, target, userAnalysis, replaced2Origin, pTagPool);

  patterns.add<
      TTFuncOpLowering, TTReturnOpLowering, TTCallOpLowering,
      TTSCFForOpLowering, TTSCFIfOpLowering, TTSCFWhileOpLowering,
      TTSCFConditionLowering, TTCFBranchOpLowering, TTCFCondBranchOpLowering,
      TTIntrinsicOpLowering<triton::GetNumProgramsOp, gpu::GridDimOp>,
      TTIntrinsicOpLowering<triton::GetProgramIdOp, gpu::BlockIdOp>,
      TTPrintOpLowering, TTAssertOpLowering, TTSplatOpLowering,
      TTAddPtrOpLowering, TTConstantOpLowering, TTTruncFOpLowering,
      TTReduceReturnOpLowering, TTScanReturnOpLowering,
      TTExternElemwiseOpLowering,
      TTElementwiseOpLowering<triton::PtrToIntOp, gcu::PtrToIntOp>,
      TTElementwiseOpLowering<triton::IntToPtrOp, gcu::IntToPtrOp>,
      TTElementwiseOpLowering<triton::gcu::PtrToIntOp, gcu::PtrToIntOp>,
      TTElementwiseOpLowering<triton::gcu::IntToPtrOp, gcu::IntToPtrOp>,
      TTElementwiseOpLowering<triton::MulhiUIOp, math_ext::UmulhiOp>,
      TTArithSelectOpLowering, TTBitcastOpLowering, TTBroadcastOpLowering,
      TTCatOpLowering, TTHistogramOpLowering, TTGCUHistogramOpLowering,
      TTExpandDimsOpLowering, TTReshapeOpLowering, TTSplitOpLowering,
      TTJoinOpLowering, GCUMatmulLowering, TTUnsplatOpLowering,
      TTGAssertOpLowering, TTTransOpLowering, TTGConvertLayoutOpLowering,
      GCULoadOpLowering, TTAtomicRMWOpLowering, TTAtomicCASOpLowering,
      TTInitPipelineOpLowering,
      TTBarrierPipelineOpLowering<triton::gcuws::DestroyPipelineOp,
                                  gcu::DeallocPipelineOp>,
      TTBarrierPipelineOpLowering<triton::gcuws::ProducerAcquireOp,
                                  gcu::ProducerAcquireOp>,
      TTBarrierPipelineOpLowering<triton::gcuws::ProducerCommitOp,
                                  gcu::ProducerCommitOp>,
      TTBarrierPipelineOpLowering<triton::gcuws::ConsumerWaitOp,
                                  gcu::ConsumerWaitOp>,
      TTBarrierPipelineOpLowering<triton::gcuws::ConsumerReleaseOp,
                                  gcu::ConsumerReleaseOp>,
      TTGWarpSpecializeOpLowering, TTGWarpYieldOpLowering,
      TTGWarpReturnOpLowering, TTGatherOpLowering>(converter, ctx, userAnalysis,
                                                   replaced2Origin, pTagPool);

  patterns.add<GCUStoreOpLowering>(converter, ctx, userAnalysis,
                                   replaced2Origin, pTagPool,
                                   accPublishContext);

#if TRITON_VERSION >= 37
  patterns.add<TTGBarrierOpLowering>(converter, ctx, userAnalysis,
                                     replaced2Origin, pTagPool);
#endif

  patterns.add<TTDotOpLowering>(converter, ctx, userAnalysis, replaced2Origin,
                                pTagPool, allocaReuseGroupMap,
                                accPublishContext);

  patterns.add<TTSCFYieldOpLowering>(converter, ctx, userAnalysis,
                                     replaced2Origin, pTagPool,
                                     TTYeiledOPerandHasMultiUseStage);
  target.addLegalDialect<
      gpu::GPUDialect, gcu::GCUDialect, arith::ArithDialect,
      affine::AffineDialect, func::FuncDialect, scf::SCFDialect,
      math::MathDialect, vector::VectorDialect, memref::MemRefDialect,
      memref_ext::MemrefExtDialect, math_ext::MathExtDialect>();
  target.addIllegalDialect<triton::TritonDialect, triton::gpu::TritonGPUDialect,
                           triton::gcuws::GCUWSDialect>();
#ifdef ENABLE_TRITON_DISTRIBUTED
  target.addDynamicallyLegalOp<triton::simt::SIMTExecRegionOp>(
      [](triton::simt::SIMTExecRegionOp) { return false; });
  target.addDynamicallyLegalOp<triton::simt::BlockYieldOp>(
      [](triton::simt::BlockYieldOp) { return false; });
#endif
  target.addIllegalOp<
      mlir::triton::gcu::ElementwiseFusionRegionOp, mlir::triton::gcu::YieldOp,
      mlir::triton::gcu::LoadOp, mlir::triton::gcu::StoreOp,
      mlir::triton::gcu::HistogramOp, mlir::triton::gcu::CopyGlobalToLocalOp,
      mlir::triton::gcu::GatherGlobalToLocalOp,
      mlir::triton::gcu::SliceFromLocalOp,
      mlir::triton::gcu::DesliceToLocalOp>();
  target.addIllegalOp(OperationName("tle.extract_tile", &getContext()));
  target.addIllegalOp(OperationName("tle.insert_tile", &getContext()));
  target.addIllegalOp(OperationName("tle.exclusive_cumsum", &getContext()));
  target.addIllegalOp(OperationName("tle.memdesc_alias", &getContext()));
  target.addDynamicallyLegalDialect<arith::ArithDialect, math::MathDialect,
                                    scf::SCFDialect, tensor::TensorDialect>(
      [](Operation *op) {
        if (auto truncFOp = dyn_cast<arith::TruncFOp>(op)) {
          if (isa<Float8E5M2Type, Float8E4M3FNType>(truncFOp.getType()))
            return false;
        }
        return llvm::none_of(op->getOperandTypes(),
                             [](auto t) {
                               return isa<TensorType, triton::PointerType,
                                          triton::gpu::MemDescType,
                                          triton::gpu::AsyncTokenType>(t);
                             }) &&
               llvm::none_of(op->getResultTypes(), [](auto t) {
                 return isa<TensorType, triton::PointerType,
                            triton::gpu::MemDescType,
                            triton::gpu::AsyncTokenType>(t);
               });
      });

  // cf ops are legal only when operands and successor block args have no
  // unconverted types (tensor, triton pointer, etc.). This ensures that
  // cf::BranchOp / cf::CondBranchOp passing tensor values through block
  // arguments get properly converted alongside their destination blocks.
  auto hasUnconvertedType = [](Type t) {
    return isa<TensorType, triton::PointerType, triton::gpu::MemDescType,
               triton::gpu::AsyncTokenType>(t);
  };
  target.addDynamicallyLegalOp<cf::BranchOp>(
      [hasUnconvertedType](cf::BranchOp op) {
        if (llvm::any_of(op->getOperandTypes(), hasUnconvertedType))
          return false;
        return llvm::none_of(op.getSuccessor()->getArgumentTypes(),
                             hasUnconvertedType);
      });
  target.addDynamicallyLegalOp<cf::CondBranchOp>([hasUnconvertedType](
                                                     cf::CondBranchOp op) {
    if (llvm::any_of(op->getOperandTypes(), hasUnconvertedType))
      return false;
    if (llvm::any_of(op.getTrueDest()->getArgumentTypes(), hasUnconvertedType))
      return false;
    return llvm::none_of(op.getFalseDest()->getArgumentTypes(),
                         hasUnconvertedType);
  });

  // Allow UnrealizedConversionCastOp to remain when its result has no
  // live users (consumers used stripUnrealizedConversionCastOp to look through
  // it). These dead casts are erased after the conversion below.
  target.addDynamicallyLegalOp<UnrealizedConversionCastOp>(
      [](UnrealizedConversionCastOp op) {
        return llvm::all_of(op.getResults(),
                            [](Value v) { return v.use_empty(); });
      });

  bool conversionFailed =
      failed(applyPartialConversion(moduleOp, target, std::move(patterns)));
  if (conversionFailed)
    signalPassFailure();

  // Erase the dead UnrealizedConversionCastOps left behind by the
  // conversion (their results have no users because consumers consumed the
  // operands directly). Iterate to a fixpoint in case erasing one makes
  // another dead.
  {
    bool changed = true;
    while (changed) {
      changed = false;
      SmallVector<Operation *> deadCasts;
      moduleOp->walk([&](UnrealizedConversionCastOp op) {
        if (op->use_empty())
          deadCasts.push_back(op.getOperation());
      });
      for (Operation *op : deadCasts) {
        op->erase();
        changed = true;
      }
    }
  }

  // A consumer that did not look through the publish placeholder leaves an
  // identity reconciliation cast of the published buffer behind. Fold those
  // back to the buffer itself so no consumer has to strip the cast, then error
  // on any other live cast.
  {
    SmallVector<UnrealizedConversionCastOp> castFolds;
    moduleOp->walk([&](UnrealizedConversionCastOp op) {
      if (op->use_empty() || op.getInputs().size() != 1 ||
          op.getNumResults() != 1)
        return;
      Value input = op.getInputs()[0];
      if (input.getType() != op.getResult(0).getType())
        return;
      if (!accPublishContext.publishedBuffers.contains(input))
        return;
      castFolds.push_back(op);
    });
    for (UnrealizedConversionCastOp op : castFolds) {
      op.getResult(0).replaceAllUsesWith(op.getInputs()[0]);
      op.erase();
    }
  }

  bool hasLiveUnrealizedCast = false;
  moduleOp->walk([&](UnrealizedConversionCastOp op) {
    if (!op->use_empty()) {
      op.emitError("live unrealized_conversion_cast remains after conversion");
      hasLiveUnrealizedCast = true;
    }
  });
  if (hasLiveUnrealizedCast)
    signalPassFailure();

#if TRITON_VERSION == 35
  // Safety net for the AccPublishContext handoff: a published OACC accumulator
  // may only feed the loop plumbing, gcu.matmul, gcu.matrix_load and its own
  // publishing gcu.matrix_store. Any other consumer forgot to call
  // gcu::resolveAccumulatorOperand. Only the elementwise fusion and the reduce
  // are sensitive to the operand being an alloca (they pick a different
  // lowering shape); for every other op reading the raw accumulator and the
  // published buffer is equivalent, so such uses are rewritten in place to the
  // published buffer, with a diagnostic as a reminder that the resolve call is
  // still owed.
  if (!conversionFailed) {
    llvm::DenseSet<Operation *> reported;
    for (auto &pub : accPublishContext.publishedAccumulators) {
      SmallVector<Value, 3> roots{pub.raw};
      if (auto forOp = pub.raw.getDefiningOp<scf::ForOp>()) {
        unsigned idx = cast<OpResult>(pub.raw).getResultNumber();
        roots.push_back(forOp.getRegionIterArg(idx));
        if (auto alloca =
                forOp.getInitArgs()[idx].getDefiningOp<memref::AllocaOp>())
          roots.push_back(alloca.getResult());
      }
      for (Value root : roots) {
        SmallVector<OpOperand *> offending;
        for (OpOperand &use : root.getUses()) {
          Operation *user = use.getOwner();
          if (isa<gcu::MatMulOp, gcu::MatrixLoadOp, scf::ForOp, scf::YieldOp,
                  memref::DeallocOp>(user) ||
              user == pub.store)
            continue;
          offending.push_back(&use);
        }
        for (OpOperand *use : offending) {
          if (reported.insert(use->getOwner()).second)
            use->getOwner()->emitError(
                "consumer reads the raw OACC accumulator instead of the "
                "published local buffer; call gcu::resolveAccumulatorOperand "
                "first (fixed up in place)");
          use->set(pub.buffer);
        }
      }
    }
  }
#endif

  if (hasCrossCTAShare) {
    moduleOp->setAttr("gcu.UseCrossCTAShare", UnitAttr::get(ctx));
  }
}
