#ifdef __ILUVATAR_TLE__

#include "tle/dialect/include/Conversion/TleToLLVM/FlagcxPointerToLLVM.h"
#include "Conversion/TleToLLVM/LocalPointersOpToLLVM.h"

#include "IR/Dialect.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/STLExtras.h"


namespace {

using namespace mlir;
using namespace mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace iluvatar_tle = mlir::triton::iluvatar_tle;

struct LocalPointersOpConversion
    : public ConvertOpToLLVMPattern<iluvatar_tle::LocalPointersOp> {
  LocalPointersOpConversion(LLVMTypeConverter &typeConverter,
                            const TargetInfoBase &targetInfo,
                            PatternBenefit benefit)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(targetInfo) {
  }

  LogicalResult
  matchAndRewrite(iluvatar_tle::LocalPointersOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto *ctx = op.getContext();
    auto typeConverter = getTypeConverter();
    auto reportFailure = [&](StringRef msg) -> LogicalResult {
      return op.emitOpError() << msg;
    };

    auto memDescTy = cast<ttg::MemDescType>(op.getSrc().getType());
    auto resultTensorTy = dyn_cast<RankedTensorType>(op.getResult().getType());
    auto resultPtrTy = dyn_cast<triton::PointerType>(op.getResult().getType());
    if (!resultTensorTy && !resultPtrTy)
      return reportFailure("local_pointers result must be tensor<ptr> or ptr");
    auto ptrTy =
        resultTensorTy
            ? cast<triton::PointerType>(resultTensorTy.getElementType())
            : resultPtrTy;
    auto llvmElemTy = typeConverter->convertType(memDescTy.getElementType());
    auto llvmPtrTy =
        cast<LLVM::LLVMPointerType>(typeConverter->convertType(ptrTy));
    if (llvmPtrTy.getAddressSpace() !=
        static_cast<unsigned>(targetInfo.getSharedAddressSpace()))
      return reportFailure("local_pointers must lower to shared addrspace");

    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                         llvmElemTy, rewriter);
    auto i32Ty = rewriter.getIntegerType(32);
    auto ensureI32 = [&](Value v) -> Value {
      if (v.getType() == i32Ty)
        return v;
      if (auto intTy = dyn_cast<IntegerType>(v.getType())) {
        if (intTy.getWidth() > 32)
          return LLVM::TruncOp::create(rewriter, loc, i32Ty, v);
        if (intTy.isUnsigned())
          return LLVM::ZExtOp::create(rewriter, loc, i32Ty, v);
        return LLVM::SExtOp::create(rewriter, loc, i32Ty, v);
      }
      return Value();
    };

    auto sharedEnc = cast<ttg::SharedEncodingTrait>(memDescTy.getEncoding());
    auto kReg = str_attr("register");
    auto kOffset = str_attr("offset");
    LinearLayout regLayout;
    if (resultTensorTy) {
      if (!resultTensorTy.getEncoding())
        return reportFailure(
            "tensor local_pointers result must carry an encoding");
      regLayout = ttg::toLinearLayout(resultTensorTy);
    }
    for (Value operand : op.getIndices()) {
      if (resultTensorTy) {
        auto idxTy = dyn_cast<RankedTensorType>(operand.getType());
        if (!idxTy)
          return reportFailure("tensor result requires ranked-tensor indices");
        if (resultTensorTy.getEncoding() && idxTy.getEncoding() &&
            resultTensorTy.getEncoding() != idxTy.getEncoding())
          return reportFailure(
              "indices tensor encoding must match result encoding");
      } else if (!isa<IntegerType>(operand.getType())) {
        return reportFailure("scalar result requires scalar integer indices");
      }
    }

    const size_t outSize = resultTensorTy ? regLayout.getInDimSize(kReg) : 1;
    SmallVector<Value> outVals(outSize, Value());

    TritonLLVMOpBuilder b(loc, rewriter);
    int elemBits = llvmElemTy.getIntOrFloatBitWidth();
    assert(elemBits % 8 == 0 && "element bitwidth must be byte addressable");
    int elemBytes = elemBits / 8;
    Value elemBytesVal =
        elemBytes > 1 ? b.i32_val(static_cast<int32_t>(elemBytes)) : Value();
    auto i8Ty = IntegerType::get(ctx, 8);
    auto i8PtrTy = LLVM::LLVMPointerType::get(ctx, llvmPtrTy.getAddressSpace());

    SmallVector<unsigned> bufferShape;
    for (int64_t dim : memDescTy.getShape())
      bufferShape.push_back(static_cast<unsigned>(dim));
    auto bufferRank = bufferShape.size();
    auto smemOffsets = smemObj.getOffsets();
    if (smemOffsets.size() != bufferRank)
      return reportFailure("shared memory offsets rank mismatch");

    auto indexVals = adaptor.getIndices();
    const bool hasExplicitIndices = !indexVals.empty();
    if (hasExplicitIndices) {
      if (indexVals.size() != bufferRank)
        return reportFailure("indices must provide buffer-rank values");
    } else {
      if (!resultTensorTy && bufferRank != 0)
        return reportFailure(
            "zero-index scalar local_pointers requires rank-0 buffer");
      if (resultTensorTy && resultTensorTy.getShape() != memDescTy.getShape())
        return reportFailure(
            "zero-index tensor local_pointers requires full buffer shape");
    }

    SmallVector<SmallVector<Value>> indexElems;
    if (hasExplicitIndices) {
      indexElems.reserve(indexVals.size());
      for (Value indexVal : indexVals) {
        if (resultTensorTy) {
          auto elems = unpackLLElements(loc, indexVal, rewriter);
          if (elems.size() != outVals.size())
            return reportFailure(
                "indices tensors must match local_pointers result shape");
          indexElems.push_back(std::move(elems));
        } else {
          Value scalar = ensureI32(indexVal);
          if (!scalar)
            return reportFailure("scalar indices must lower to i32 values");
          indexElems.push_back(SmallVector<Value>{scalar});
        }
      }
    } else if (resultTensorTy) {
      auto fullCoords =
          emitIndices(loc, rewriter, targetInfo, resultTensorTy.getEncoding(),
                      resultTensorTy,
                      /*withCTAOffset=*/false);
      if (fullCoords.size() != outVals.size())
        return reportFailure(
            "failed to synthesize full indices for local_pointers");
      indexElems.assign(bufferRank, SmallVector<Value>{});
      for (size_t idx = 0; idx < fullCoords.size(); ++idx) {
        if (fullCoords[idx].size() != bufferRank)
          return reportFailure("synthesized full indices rank mismatch");
        for (size_t dim = 0; dim < bufferRank; ++dim) {
          Value coord = ensureI32(fullCoords[idx][dim]);
          if (!coord)
            return reportFailure(
                "synthesized full indices must lower to i32 values");
          indexElems[dim].push_back(coord);
        }
      }
    }

    for (size_t idx = 0; idx < outVals.size(); ++idx) {
      SmallVector<Value> idxCoords;
      idxCoords.reserve(bufferRank);
      for (size_t dim = 0; dim < indexElems.size(); ++dim) {
        Value val = ensureI32(indexElems[dim][idx]);
        if (!val)
          return reportFailure("indices must lower to i32 scalars");
        Value offset = smemOffsets[dim];
        Value offVal = ensureI32(offset);
        if (!offVal)
          return reportFailure("shared memory offsets must be i32");
        idxCoords.push_back(b.add(val, offVal));
      }

      Value elemOffset;
      if (bufferRank == 0) {
        elemOffset = b.i32_val(0);
      } else if (isa<ttg::PaddedSharedEncodingAttr>(sharedEnc)) {
        auto order = ttg::getOrder(sharedEnc, memDescTy.getShape());
        elemOffset =
            LLVM::linearize(rewriter, loc, idxCoords, bufferShape, order);
      } else {
        auto dimNames = standardOutDimNames(ctx, bufferRank);
        SmallVector<std::pair<StringAttr, Value>> logicalOffsets;
        logicalOffsets.reserve(bufferRank);
        for (auto [dim, offset] : llvm::zip_equal(dimNames, idxCoords))
          logicalOffsets.push_back({dim, offset});
        LinearLayout sharedLayout = ttg::toLinearLayout(memDescTy);
        sharedLayout = sharedLayout.sublayout({kOffset}, dimNames);
        LinearLayout invSharedLayout = sharedLayout.invert();

        SmallVector<std::pair<StringAttr, Value>> orderedLogicalOffsets;
        orderedLogicalOffsets.reserve(invSharedLayout.getNumInDims());
        for (StringAttr inDim : invSharedLayout.getInDimNames()) {
          bool found = false;
          for (auto &logical : logicalOffsets) {
            if (logical.first == inDim) {
              orderedLogicalOffsets.push_back(logical);
              found = true;
              break;
            }
          }
          if (!found)
            return reportFailure(
                "missing logical offset for inverted shared-layout in-dim");
        }

        auto remappedOffsets = applyLinearLayout(loc, rewriter, invSharedLayout,
                                                 orderedLogicalOffsets);
        if (remappedOffsets.empty())
          return reportFailure("failed to remap shared-memory linear offsets");

        bool foundOffset = false;
        for (auto &mapped : remappedOffsets) {
          if (mapped.first == kOffset) {
            elemOffset = mapped.second;
            foundOffset = true;
            break;
          }
        }
        if (!foundOffset)
          return reportFailure(
              "remapped shared layout does not contain offset");
      }

      Value byteOffset = elemOffset;
      if (elemBytes > 1)
        byteOffset = b.mul(byteOffset, elemBytesVal);
      if (auto paddedEnc = dyn_cast<ttg::PaddedSharedEncodingAttr>(sharedEnc)) {
        Value padOffset = emitPadding(loc, rewriter, paddedEnc, elemBits,
                                      byteOffset, /*offsetInBytes=*/true);
        byteOffset = b.add(byteOffset, padOffset);
      }

      Value ptrI8 = b.bitcast(smemObj.getBase(), i8PtrTy);
      Value advanced = b.gep(i8PtrTy, i8Ty, ptrI8, byteOffset,
                             LLVM::GEPNoWrapFlags::inbounds);
      outVals[idx] = b.bitcast(advanced, llvmPtrTy);
    }

    if (resultTensorTy) {
      Value result =
          packLLElements(loc, typeConverter, outVals, rewriter, resultTensorTy);
      rewriter.replaceOp(op, result);
    } else {
      rewriter.replaceOp(op, outVals.front());
    }
    return success();
  }

private:
  const TargetInfoBase &targetInfo;
};

LogicalResult lowerNodeSpace(Location loc, ValueRange srcElems,
                             ValueRange shardElems,
                             ConversionPatternRewriter &rewriter,
                             SmallVectorImpl<Value> &resultPtrs) {
  return failure(); // Not implemented yet
}

Value getDistDevicePtr(iluvatar_tle::RemotePointersOp op,
                       SmallVector<Value> &srcElems) {
  if (!srcElems.empty())
    return srcElems.front();
  // Lite mode injects the registered memory first and communicator second.
  auto func = op->getParentOfType<LLVM::LLVMFuncOp>();
  return func && func.getNumArguments() >= 2 ? func.getArgument(0) : Value();
}

struct RemotePointersOpConversion
    : public ConvertOpToLLVMPattern<iluvatar_tle::RemotePointersOp> {
  RemotePointersOpConversion(LLVMTypeConverter &typeConverter,
                             PatternBenefit benefit)
      : ConvertOpToLLVMPattern(typeConverter, benefit) {}

  LogicalResult
  matchAndRewrite(iluvatar_tle::RemotePointersOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto *typeConverter = getTypeConverter();
    auto reportFailure = [&](StringRef msg) -> LogicalResult {
      llvm::errs() << "[RemotePointersOpConversion] " << msg << "\n";
      return rewriter.notifyMatchFailure(op, msg);
    };

    SmallVector<Value> srcElems;
    auto space = adaptor.getSpace();

    // Cluster space maps a shared pointer onto a peer CTA of the same cluster.
    // A corex cluster is always a single CTA, so the only reachable peer is the
    // CTA itself; accepting this would turn a cross-CTA read into a silent
    // local read, so reject it the same way submesh barriers are rejected.
    if (space == "cluster")
      return op.emitOpError(
          "cluster space remote pointers are not supported on corex: they "
          "require CTA cluster launch");

    if (auto src = adaptor.getSrc())
      srcElems = unpackLLElements(loc, adaptor.getSrc(), rewriter);

    if (space != "device" && srcElems.empty())
      return reportFailure("expected non-empty source pointer elements");

    auto shardElems = unpackLLElements(loc, adaptor.getShardId(), rewriter);
    if (shardElems.empty())
      return reportFailure("expected non-empty shard_id elements");
    if (space != "device" && shardElems.size() != 1 &&
        shardElems.size() != srcElems.size())
      return reportFailure(
          "shard_id must be scalar or match source pointer element count");

    Value offsetVal;
    if (adaptor.getOffset()) {
      auto offsetElems = unpackLLElements(loc, adaptor.getOffset(), rewriter);
      if (offsetElems.size() != 1)
        return reportFailure("offset must be scalar");
      offsetVal = offsetElems[0];
    }

    SmallVector<Value> mappedPtrs;
    auto mem = getDistDevicePtr(op, srcElems);

    if (space == "device") {
      auto ptr = flagcx::lowerPointer(op, mem, offsetVal, shardElems.front(),
                                      /*abiSpace=*/1, rewriter);
      if (failed(ptr))
        return failure();
      mappedPtrs.push_back(*ptr);
    } else if (space == "node") {
      if (failed(lowerNodeSpace(loc, mem, shardElems, rewriter, mappedPtrs))) {
        return rewriter.notifyMatchFailure(op, "node lowering failed");
      }
    } else {
      return reportFailure("unsupported remote space: " + space.str());
    }
    Value packed =
        packLLElements(loc, typeConverter, mappedPtrs, rewriter, op.getType());
    rewriter.replaceOp(op, packed);
    return success();
  }
};

} // namespace

namespace mlir::triton::iluvatar_tle {

void populateLocalPointersOpToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                           const TargetInfoBase &targetInfo,
                                           RewritePatternSet &patterns,
                                           PatternBenefit benefit) {
  patterns.add<LocalPointersOpConversion>(typeConverter, targetInfo, benefit);
}

void populateRemotePointersOpToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                            const TargetInfoBase &targetInfo,
                                            RewritePatternSet &patterns,
                                            PatternBenefit benefit) {
  (void)targetInfo;
  patterns.add<RemotePointersOpConversion>(typeConverter, benefit);
}

} // namespace mlir::triton::iluvatar_tle

#endif // __ILUVATAR_TLE__
