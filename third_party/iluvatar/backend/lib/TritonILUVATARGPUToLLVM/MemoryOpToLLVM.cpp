#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"

#include "Dialect/TritonILUVATARGPU/IR/CorexConstants.h"
#include "TritonILUVATARGPUToLLVM/SmeUtility.h"
#include "TritonILUVATARGPUToLLVM/Utility.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

using ::mlir::triton::ILUVATAR::TargetInfo;

namespace {

static triton::LoadOp getSmeTransferLoad(Value regVal) {
  auto regTy = dyn_cast<RankedTensorType>(regVal.getType());
  if (!regTy)
    return nullptr;
  auto blockedEnc = dyn_cast<BlockedEncodingAttr>(regTy.getEncoding());
  if (!blockedEnc || !blockedEnc.getIsSme())
    return nullptr;
  auto loadOp = regVal.getDefiningOp<triton::LoadOp>();
  if (!loadOp)
    llvm::report_fatal_error("SME requires tt.load to be the defining op of "
                             "the shared-memory store source");
  return loadOp;
}

// SME global→shared store.  Each SME intrinsic call transfers 16 rows × 64B
// (= tileRows * tileColBytes).  One intrinsic call per warp per CTA-level
// tile repetition.
//
// shapePerCTA = {smeWpt[0] * tileRows, smeWpt[1] * tileCols}  (total CTA tile)
// Iteration grid:  shape[0] / shapePerCTA[0]  ×  shape[1] / shapePerCTA[1]
//
// Per-call:
//   smem offset = cta_tile_offset + warp_offset_within_tile   (element units)
//   gmem offset = cta_tile_offset + warp_offset_within_tile   (element units)
//   ABase       = {ptr_lo, ptr_hi, -1, stride_bytes}
//
// Row-major (order[0] != 0): contiguous dim is the inner (K) dimension.
//   tileRows=16, tileCols=elems_per_64B
// Col-major (order[0] == 0): contiguous dim is the outer (M) dimension.
//   tileRows=elems_per_64B, tileCols=16  ← swapped in hardware
static LogicalResult
lowerSmeStore(Location loc, MLIRContext *ctx, Value regVal,
              MemDescType memDescTy, SharedMemoryObject smemObj,
              ArrayRef<Value> inVals, const LLVMTypeConverter *typeConverter,
              ConversionPatternRewriter &rewriter, const TargetInfo &targetInfo,
              triton::LoadOp loadOp) {
  auto regTy = cast<RankedTensorType>(regVal.getType());
  auto elemTy = typeConverter->convertType(memDescTy.getElementType());
  Value mask = loadOp.getMask();

  std::optional<bool> constantMask = getIluvatarSmeConstantMask(mask);
  std::optional<unsigned> validContiguousElems =
      getIluvatarSmeConstantMaskExtent(mask);
  auto smeEnc = cast<BlockedEncodingAttr>(regTy.getEncoding());
  unsigned contiguousDim = smeEnc.getOrder()[0];
  if (validContiguousElems.has_value()) {
    if (*validContiguousElems == 0)
      constantMask = false;
    else if (*validContiguousElems >= regTy.getShape()[contiguousDim])
      constantMask = true;
  }

  // A compile-time false tile does not need a global transaction at all:
  // directly initialize its shared representation with `other`.
  bool emittedSmeLoad = !constantMask.has_value() || *constantMask;
  if (emittedSmeLoad) {
    if (failed(emitIluvatarSmeTileLoads(
            loc, ctx, regTy, elemTy, smemObj.getBase(), inVals,
            loadOp.getInputStride(), rewriter, targetInfo.getCorexGeneration(),
            validContiguousElems)))
      return failure();
  }

  // A CTA barrier only synchronizes threads; it does not drain the hardware
  // G2S queue. Synchronous local_alloc/local_load users must wait before the
  // shared-memory value can be consumed or reused by a later K iteration.
  if (emittedSmeLoad) {
    auto i64Ty = rewriter.getIntegerType(64);
    Value waitCnt = LLVM::ConstantOp::create(rewriter, loc, i64Ty,
                                             IntegerAttr::get(i64Ty, 8));
    LLVM::createLLVMIntrinsicCallOp(rewriter, loc, "llvm.bi.sl.waitcnt", {},
                                    {waitCnt});
  }
  if (!mask || (constantMask.has_value() && *constantMask))
    return success();

  Value llvmMask = rewriter.getRemappedValue(mask);
  if (!llvmMask)
    return failure();
  Value llvmOther;
  if (loadOp.getOther())
    llvmOther = rewriter.getRemappedValue(loadOp.getOther());
  return lowerIluvatarSmeMaskFixup(loc, regTy, elemTy, memDescTy, smemObj,
                                   llvmMask, llvmOther, rewriter, targetInfo);
}

// local_alloc with an SME initializer. Mirrors the generic
// LocalAllocOpConversion, only with lowerSmeStore in place of the
// register->shared LinearLayout store.
struct SmeLocalAllocConversion : public ConvertOpToLLVMPattern<LocalAllocOp> {
  SmeLocalAllocConversion(LLVMTypeConverter &typeConverter,
                          const TargetInfo &targetInfo, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(targetInfo) {
  }

  LogicalResult
  matchAndRewrite(LocalAllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.isSharedMemoryAlloc() || !op.getSrc())
      return failure();
    auto loadOp = getSmeTransferLoad(op.getSrc());
    if (!loadOp)
      return failure();

    auto loc = op->getLoc();
    auto *ctx = op.getContext();
    auto memDescTy = cast<MemDescType>(op.getType());
    auto *typeConverter = getTypeConverter();
    auto llvmElemTy = typeConverter->convertType(memDescTy.getElementType());
    Value smemBase =
        LLVM::getSharedMemoryBase(loc, rewriter, targetInfo, op.getOperation());
    auto smemObj = SharedMemoryObject(smemBase, llvmElemTy, memDescTy.getRank(),
                                      loc, rewriter);
    auto inVals = unpackLLElements(loc, adaptor.getSrc(), rewriter);
    if (failed(lowerSmeStore(loc, ctx, op.getSrc(), memDescTy, smemObj, inVals,
                             typeConverter, rewriter, targetInfo, loadOp)))
      return failure();

    rewriter.replaceOp(op,
                       getStructFromSharedMemoryObject(loc, smemObj, rewriter));
    return success();
  }

private:
  const TargetInfo &targetInfo;
};

// The shared->register edge of an MR int8 row-major SME dot operand.
//
// MR's sme.load...rowxfb8 lays int8 rows out in SLB with a map that is not
// GF(2)-linear: it departs from every linear map exactly when offset bits 6 and
// 8 are both set. A LinearLayout cannot state that, so the layout Triton
// carries is a surrogate that agrees everywhere else, and the offset it
// computes has to be corrected on the way to the address. Neither half is
// usable alone, so this pattern owns both: it asks for the surrogate and passes
// the correction to the same call. The generic pattern is left describing only
// layouts it can honor.
struct SmeRowXfb8DotOperandLoadConversion
    : public ConvertOpToLLVMPattern<LocalLoadOp> {
  SmeRowXfb8DotOperandLoadConversion(LLVMTypeConverter &typeConverter,
                                     const TargetInfo &targetInfo,
                                     PatternBenefit benefit)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(targetInfo) {
  }

  LogicalResult
  matchAndRewrite(LocalLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isIluvatarRowXfb8LocalLoad(op))
      return failure();

    auto loc = op.getLoc();
    auto *ctx = op.getContext();
    auto memDescTy = cast<MemDescType>(op.getSrc().getType());
    auto regTy = cast<RankedTensorType>(op.getType());
    auto *typeConverter = getTypeConverter();
    auto llvmElemTy = typeConverter->convertType(memDescTy.getElementType());
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                         llvmElemTy, rewriter);

    auto sharedLayout = iluvatarRowXfb8ToLinearLayout(
        memDescTy.getShape(),
        cast<SwizzledSharedEncodingAttr>(memDescTy.getEncoding()));
    auto cvt = toLinearLayout(regTy).invertAndCompose(sharedLayout);
    if (!cvt.isTrivialOver({str_attr("block")}))
      return failure();
    cvt = cvt.sublayout(
        {str_attr("register"), str_attr("lane"), str_attr("warp")},
        {str_attr("offset")});

    auto outVals = lowerLocalLdSt(
        loc, ctx, cvt, {}, llvmElemTy, memDescTy, smemObj, rewriter, targetInfo,
        op, [&](Value smemOffset) {
          return adjustIluvatarRowXfb8Offset(loc, rewriter, smemOffset);
        });

    rewriter.replaceOp(
        op, packLLElements(loc, typeConverter, outVals, rewriter, regTy));
    return success();
  }

private:
  const TargetInfo &targetInfo;
};

// local_store of an SME transfer. Mirrors the generic LocalStoreOpConversion.
struct SmeLocalStoreConversion : public ConvertOpToLLVMPattern<LocalStoreOp> {
  SmeLocalStoreConversion(LLVMTypeConverter &typeConverter,
                          const TargetInfo &targetInfo, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(targetInfo) {
  }

  LogicalResult
  matchAndRewrite(LocalStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loadOp = getSmeTransferLoad(op.getSrc());
    if (!loadOp)
      return failure();

    auto loc = op.getLoc();
    auto *ctx = op.getContext();
    auto memDescTy = cast<MemDescType>(op.getDst().getType());
    auto *typeConverter = getTypeConverter();
    auto llvmElemTy = typeConverter->convertType(memDescTy.getElementType());
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getDst(),
                                                         llvmElemTy, rewriter);
    auto inVals = unpackLLElements(loc, adaptor.getSrc(), rewriter);
    if (failed(lowerSmeStore(loc, ctx, op.getSrc(), memDescTy, smemObj, inVals,
                             typeConverter, rewriter, targetInfo, loadOp)))
      return failure();

    rewriter.eraseOp(op);
    return success();
  }

private:
  const TargetInfo &targetInfo;
};

} // namespace

void mlir::triton::ILUVATAR::populateMemoryOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    const TargetInfo &targetInfo, PatternBenefit benefit) {
  patterns.add<SmeRowXfb8DotOperandLoadConversion>(typeConverter, targetInfo,
                                                   benefit);
  patterns.add<SmeLocalAllocConversion>(typeConverter, targetInfo, benefit);
  patterns.add<SmeLocalStoreConversion>(typeConverter, targetInfo, benefit);
}
