#include "Dialect/MUSA/IR/Dialect.h"
#include "TritonMUSACommon/MMAOperandUtils.h"
#include "TritonMUSACommon/SqmmaAttrUtils.h"
#include "TritonMUSAGPUToLLVM/Allocation.h"
#include "TritonMUSAGPUToLLVM/Passes.h"
#include "TritonMUSAGPUToLLVM/TargetInfo.h"
#include "TritonMUSAGPUToLLVM/Utility.h"
#ifdef __TLE__
#include "Conversion/MUSATLEToLLVM/LocalPointersOpToLLVM.h"
#include "Dialect/MUSATLE/IR/Dialect.h"
#include "MUSATLE/Transforms/TransformAttrs.h"
#include "TritonMUSACommon/TMEUtils.h"
#ifdef FLAGCX_ENABLED
#include "tle/dialect/include/Conversion/TleToLLVM/DistributedBarrierOpToLLVM.h"
#include "tle/dialect/include/Conversion/TleToLLVM/FlagCxOpToLLVM/FlagCxBarrierOpToLLVM.h"
#include "tle/dialect/include/Conversion/TleToLLVM/FlagCxOpToLLVM/FlagCxSignalOpToLLVM.h"
#include "tle/dialect/include/Conversion/TleToLLVM/FlagCxOpToLLVM/GetLocalRankOpToLLVM.h"
#include "tle/dialect/include/Conversion/TleToLLVM/FlagCxOpToLLVM/GetWorldRankOpToLLVM.h"
#include "tle/dialect/include/Conversion/TleToLLVM/GetDeviceIdToFlagCX.h"
#include "tle/dialect/include/Conversion/TleToLLVM/LocalPointersOpToLLVM.h"
#include "tle/dialect/include/Conversion/TleToLLVM/RemoteTransferOpToLLVM.h"
#include "tle/dialect/include/Conversion/TleToLLVM/SignalOpToLLVM.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "tle/dialect/include/Tools/FlagcxPointerAccess.h"
#endif
#endif
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/GPUToMTVM/GPUToMTVMPass.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/MTVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Membar.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TypeConverter.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#ifdef __TLE__
#include "mlir/Conversion/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "triton/Conversion/TritonGPUToLLVM/WarpSpecializeUtility.h"
#endif // __TLE__
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include <algorithm>
#include <optional>

#include "PatternTritonGPUOpToLLVM.h"

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_CONVERTTRITONMUSAGPUTOLLVM
#include "TritonMUSAGPUToLLVM/Passes.h.inc"
} // namespace triton
} // namespace mlir

using namespace mlir;
using mlir::triton::MUSA::TargetInfo;
namespace {

// Two asynchronous TME global-to-shared copies need no thread barrier between
// them, even when they write the same allocation: a thread barrier does not
// order the copy engine's writes; the mbarrier each copy completes on does.
// NVIDIA::canSkipBarSync makes the same exception for TMA copies.
bool canSkipMusaBarSync(Operation *before, Operation *after, Allocation *) {
  return isa<triton::musa::AsyncTMECopyGlobalToLocalOp>(before) &&
         isa<triton::musa::AsyncTMECopyGlobalToLocalOp>(after);
}

enum class InplaceLoadDataKind {
  Unsupported,
  Integer,
  Float,
};

static StringRef getInplaceLoadIntrinsicName(InplaceLoadDataKind dataKind) {
  switch (dataKind) {
  case InplaceLoadDataKind::Integer:
    return "llvm.musa.lsu.ld.cache.hint.i";
  case InplaceLoadDataKind::Float:
    return "llvm.musa.lsu.ld.cache.hint.f";
  default:
    return {};
  }
}

static SmallVector<Value>
buildInplaceLoadCacheHintOperands(Value ptr, Location loc,
                                  RewriterBase &rewriter) {
  Type i32Ty = rewriter.getI32Type();
  Value innerPersist = LLVM::ConstantOp::create(rewriter, loc, i32Ty,
                                                rewriter.getI32IntegerAttr(0));
  Value outerPersist = LLVM::ConstantOp::create(rewriter, loc, i32Ty,
                                                rewriter.getI32IntegerAttr(2));
  Value chrnt = LLVM::ConstantOp::create(rewriter, loc, i32Ty,
                                         rewriter.getI32IntegerAttr(1));
  Value slc = LLVM::ConstantOp::create(rewriter, loc, i32Ty,
                                       rewriter.getI32IntegerAttr(1));
  return {ptr, innerPersist, outerPersist, chrnt, slc};
}

static std::optional<unsigned> getTypeBitWidth(Type type) {
  if (auto vecTy = dyn_cast<VectorType>(type)) {
    Type elemTy = vecTy.getElementType();
    if (elemTy.isIntOrFloat())
      return vecTy.getNumElements() * elemTy.getIntOrFloatBitWidth();
    return std::nullopt;
  }
  if (type.isIntOrFloat())
    return type.getIntOrFloatBitWidth();
  return std::nullopt;
}

static InplaceLoadDataKind getInplaceLoadDataKind(Type type) {
  Type elemTy = type;
  if (auto vecTy = dyn_cast<VectorType>(type))
    elemTy = vecTy.getElementType();

  if (elemTy.isIntOrIndex())
    return InplaceLoadDataKind::Integer;
  if (isa<FloatType>(elemTy))
    return InplaceLoadDataKind::Float;
  return InplaceLoadDataKind::Unsupported;
}

class TritonLLVMFunctionConversionTarget : public ConversionTarget {
public:
  explicit TritonLLVMFunctionConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();
  }
};

class TritonLLVMConversionTarget : public ConversionTarget {
public:
  explicit TritonLLVMConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    // Grid barrier lowering may record launch attributes on the enclosing
    // module.
    addLegalOp<ModuleOp>();
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<cf::ControlFlowDialect>();
    addIllegalDialect<triton::TritonDialect>();
    addIllegalDialect<triton::gpu::TritonGPUDialect>();
    addIllegalDialect<triton::nvidia_gpu::TritonNvidiaGPUDialect>();
    addIllegalDialect<mlir::gpu::GPUDialect>();
    addIllegalDialect<triton::musa::MUSADialect>();
#ifdef __TLE__
    addIllegalDialect<triton::musa_tle::MUSATLEDialect>();
#ifdef FLAGCX_ENABLED
    addIllegalDialect<triton::tle::TleDialect>();
#endif
#endif
    addLegalOp<mlir::UnrealizedConversionCastOp>();

    addLegalOp<triton::gpu::WarpSpecializeOp>();
    addLegalOp<triton::gpu::WarpYieldOp>();
    addLegalOp<triton::gpu::WarpSpecializePartitionsOp>();
    addLegalOp<triton::gpu::WarpReturnOp>();
  }
};

enum class PredicatedCallKind { Load, InplaceLoad, Store };

static std::optional<PredicatedCallKind>
getPredicatedCallKind(LLVM::CallOp callOp) {
  if (!callOp || !callOp.getCallee())
    return std::nullopt;

  StringRef callee = callOp.getCallee().value();
  if (callee.contains(LLVM::MUSA::Predicated_Load))
    return PredicatedCallKind::Load;
  if (callee.contains(LLVM::MUSA::Predicated_InplaceLoad))
    return PredicatedCallKind::InplaceLoad;
  if (callee.contains(LLVM::MUSA::Predicated_Store))
    return PredicatedCallKind::Store;
  return std::nullopt;
}

static Value emitPredicatedLoadBody(Value ptr, Type elemTy, bool useCacheHint,
                                    Location loc, RewriterBase &rewriter) {
  std::optional<unsigned> typeBits = getTypeBitWidth(elemTy);
  InplaceLoadDataKind dataKind = getInplaceLoadDataKind(elemTy);
  StringRef intrinsic = getInplaceLoadIntrinsicName(dataKind);
  if (useCacheHint && typeBits && *typeBits == 128 && !intrinsic.empty()) {
    SmallVector<Value> operands =
        buildInplaceLoadCacheHintOperands(ptr, loc, rewriter);
    return LLVM::createLLVMIntrinsicCallOp(rewriter, loc, intrinsic,
                                           TypeRange{elemTy}, operands)
        .getResult(0);
  }
  return LLVM::LoadOp::create(rewriter, loc, elemTy, ptr).getResult();
}

static LogicalResult rewritePredicatedStore(LLVM::CallOp callOp,
                                            RewriterBase &rewriter) {
  Location loc = callOp.getLoc();
  auto operands = callOp.getOperands();
  if (operands.size() != 3)
    return failure();
  Value ptr = operands[0];
  Value val = operands[1];
  Value pred = operands[2];

  if (matchPattern(pred, m_One())) {
    LLVM::StoreOp::create(rewriter, loc, val, ptr);
    rewriter.eraseOp(callOp);
    return success();
  }
  if (matchPattern(pred, m_Zero())) {
    rewriter.eraseOp(callOp);
    return success();
  }

  Block *currentBlock = rewriter.getInsertionBlock();
  Block *afterStore =
      rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
  Block *trueBlock = rewriter.createBlock(afterStore);

  rewriter.setInsertionPointToEnd(currentBlock);
  LLVM::CondBrOp::create(rewriter, loc, pred, trueBlock, afterStore);

  rewriter.setInsertionPointToStart(trueBlock);
  LLVM::StoreOp::create(rewriter, loc, val, ptr);
  LLVM::BrOp::create(rewriter, loc, afterStore);

  rewriter.setInsertionPointToStart(afterStore);
  rewriter.eraseOp(callOp);
  return success();
}

static LogicalResult rewritePredicatedLoad(LLVM::CallOp callOp,
                                           RewriterBase &rewriter,
                                           bool useCacheHint) {
  Location loc = callOp.getLoc();
  auto operands = callOp.getOperands();
  if (operands.size() != 3)
    return failure();
  Value ptr = operands[0];
  Value pred = operands[1];
  Value falseVal = operands[2];

  Type elemTy = callOp.getResult().getType();
  if (matchPattern(pred, m_One())) {
    Value loaded =
        emitPredicatedLoadBody(ptr, elemTy, useCacheHint, loc, rewriter);
    rewriter.replaceOp(callOp, loaded);
    return success();
  }
  if (matchPattern(pred, m_Zero())) {
    rewriter.replaceOp(callOp, falseVal);
    return success();
  }

  Block *currentBlock = rewriter.getInsertionBlock();
  Block *afterLoad =
      rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
  afterLoad->addArgument(elemTy, loc);
  Block *trueBlock = rewriter.createBlock(afterLoad);

  rewriter.setInsertionPointToEnd(currentBlock);
  LLVM::CondBrOp::create(rewriter, loc, pred, trueBlock, ValueRange{},
                         afterLoad, ValueRange{falseVal});

  rewriter.setInsertionPointToStart(trueBlock);
  Value loaded =
      emitPredicatedLoadBody(ptr, elemTy, useCacheHint, loc, rewriter);
  LLVM::BrOp::create(rewriter, loc, loaded, afterLoad);

  rewriter.setInsertionPointToStart(afterLoad);
  rewriter.replaceOp(callOp, afterLoad->getArgument(0));
  return success();
}

static LogicalResult rewritePredicatedCall(LLVM::CallOp callOp,
                                           RewriterBase &rewriter,
                                           int32_t computeCapability) {
  std::optional<PredicatedCallKind> kind = getPredicatedCallKind(callOp);
  if (!kind)
    return failure();

  switch (*kind) {
  case PredicatedCallKind::Load:
    return rewritePredicatedLoad(callOp, rewriter, /*useCacheHint=*/false);
  case PredicatedCallKind::InplaceLoad:
    return rewritePredicatedLoad(callOp, rewriter,
                                 /*useCacheHint=*/computeCapability == 31);
  case PredicatedCallKind::Store:
    return rewritePredicatedStore(callOp, rewriter);
  }
  llvm_unreachable("unknown predicated call kind");
}

static LogicalResult lowerPredicatedLoadStoreCalls(ModuleOp mod,
                                                   int32_t computeCapability) {
  SmallVector<LLVM::CallOp> predicatedCalls;
  mod.walk([&](LLVM::CallOp callOp) {
    if (getPredicatedCallKind(callOp))
      predicatedCalls.push_back(callOp);
  });

  IRRewriter rewriter(mod.getContext());
  for (LLVM::CallOp callOp : predicatedCalls) {
    rewriter.setInsertionPoint(callOp);
    if (failed(rewritePredicatedCall(callOp, rewriter, computeCapability)))
      return failure();
  }
  return success();
}

std::optional<int64_t>
inferElemBytesFromMemDesc(triton::gpu::MemDescType type) {
  int bitWidth = type.getElementTypeBitWidth();
  if (bitWidth <= 0)
    return std::nullopt;
  return static_cast<int64_t>((bitWidth + 7) / 8);
}

bool inferRowMajorFromMemDesc(triton::gpu::MemDescType type) {
  auto order = triton::gpu::getOrder(type);
  if (order.empty())
    return true;
  return order.front() + 1 == type.getShape().size();
}

unsigned getSqmmaSwizzleAlignment(ModuleOp mod) {
  // Shared memory alignment should satisfy all SQMMA swizzle requirements.
  unsigned maxAlignment = 256;

  auto updateFromContract =
      [&](triton::musa::RecoveredSqmmaConsumerContract contract) {
        int64_t opIdx = contract.sqmmaOpIdx;
        bool isMNMajor = ((opIdx == 0) && !contract.rowMajor) ||
                         ((opIdx == 1) && contract.rowMajor);
        unsigned sg = 16;
        if (contract.elemBytes == 2)
          sg = isMNMajor ? 32 : 16;
        else if (contract.elemBytes == 4)
          sg = isMNMajor ? 64 : 16;

        unsigned alignment = 256 * (256 / sg);
        maxAlignment = std::max(maxAlignment, alignment);
      };

  auto visitDotOperand = [&](Operation *op, Value operand,
                             unsigned operandIdx) {
    auto memDescTy = dyn_cast<triton::gpu::MemDescType>(operand.getType());
    if (!memDescTy)
      return;

    auto producerContract =
        triton::musa::recoverSqmmaProducerContractFromMemDesc(operand);
    auto expectedContract = triton::musa::getExpectedSqmmaOperandContract(
        op, operandIdx, memDescTy);
    if (failed(producerContract) && failed(expectedContract))
      return;
    if (succeeded(producerContract) && *producerContract) {
      updateFromContract(**producerContract);
      return;
    }
    if (succeeded(expectedContract))
      updateFromContract(*expectedContract);
  };

  mod.walk([&](triton::musa::SquadDotOp op) {
    visitDotOperand(op.getOperation(), op.getA(), 0);
    visitDotOperand(op.getOperation(), op.getB(), 1);
  });
  mod.walk([&](triton::mtgpu::SqmmaOp op) {
    visitDotOperand(op.getOperation(), op.getA(), 0);
    visitDotOperand(op.getOperation(), op.getB(), 1);
  });

  mod.walk([&](triton::gpu::LocalAllocOp localAllocOp) {
    auto maybeOpIdx = triton::musa::getSqmmaOpIdx(localAllocOp.getOperation());
    if (!maybeOpIdx)
      return;

    auto memDescTy = cast<triton::gpu::MemDescType>(localAllocOp.getType());
    auto maybeElemBytes =
        triton::musa::getSqmmaElemBytes(localAllocOp.getOperation());
    if (!maybeElemBytes)
      maybeElemBytes = inferElemBytesFromMemDesc(memDescTy);
    if (!maybeElemBytes || *maybeElemBytes <= 0)
      return;

    bool isRowMajor = triton::musa::getSqmmaRowMajor(
        localAllocOp.getOperation(), inferRowMajorFromMemDesc(memDescTy));
    updateFromContract(triton::musa::RecoveredSqmmaConsumerContract{
        maybeOpIdx.value(), maybeElemBytes.value(), isRowMajor});
  });
  return maxAlignment;
}

struct ConvertTritonMUSAGPUToLLVM
    : public triton::impl::ConvertTritonMUSAGPUToLLVMBase<
          ConvertTritonMUSAGPUToLLVM> {
  using ConvertTritonMUSAGPUToLLVMBase::ConvertTritonMUSAGPUToLLVMBase;

  ConvertTritonMUSAGPUToLLVM() = default;
  ConvertTritonMUSAGPUToLLVM(int32_t computeCapability)
      : ConvertTritonMUSAGPUToLLVMBase({computeCapability}) {}
  ConvertTritonMUSAGPUToLLVM(int32_t computeCapability, bool enableFp8Burst2,
                             bool enableVectorArithmetic)
      : ConvertTritonMUSAGPUToLLVMBase(
            {computeCapability, enableFp8Burst2, enableVectorArithmetic}) {}

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();
#if defined(__TLE__) && defined(FLAGCX_ENABLED)
    if (mod.walk([](triton::tle::RemotePointersOp op) {
             if (op.getSpace() != "device" || op.isTransferMarker())
               return WalkResult::advance();
             return WalkResult(
                 triton::flagcx::preparePointer<
                     void, triton::gpu::AsyncCopyGlobalToLocalOp>(op));
           })
            .wasInterrupted())
      return signalPassFailure();
#endif
    TargetInfo targetInfo(computeCapability);

#ifdef __TLE__
    auto tmeWalk = mod.walk([&](Operation *op) -> WalkResult {
      Value shared;
      ArrayRef<int32_t> shape;
      if (auto load = dyn_cast<triton::musa::AsyncTMECopyGlobalToLocalOp>(op)) {
        shared = load.getResult();
        shape = load.getBlockShape();
      } else if (auto store =
                     dyn_cast<triton::musa::AsyncTMECopyLocalToGlobalOp>(op)) {
        shared = store.getSrc();
        shape = store.getBlockShape();
      } else {
        return WalkResult::advance();
      }
      if (failed(triton::musa::getTLETMECopySegments(
              dyn_cast<triton::gpu::MemDescType>(shared.getType()), shape))) {
        op->emitError(
            "unsupported TLE TME physical shared layout or block shape");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (tmeWalk.wasInterrupted())
      return signalPassFailure();
#else
    auto groupedTMELoadWalk = mod.walk(
        [&](triton::musa::AsyncTMECopyGlobalToLocalOp op) -> WalkResult {
          if (failed(
                  triton::musa::recoverAndVerifyGroupedTMELoadConsumerContract(
                      op)))
            return WalkResult::interrupt();
          return WalkResult::advance();
        });
    if (groupedTMELoadWalk.wasInterrupted())
      return signalPassFailure();

#endif // __TLE__

    ModuleAllocation allocation(
        mod, mlir::triton::musa_gpu::getMusaAllocationAnalysisScratchSizeFn(
                 targetInfo));
    ModuleMembarAnalysis membarPass(&allocation, canSkipMusaBarSync);
    membarPass.run();

    mlir::LowerToLLVMOptions option(context);
    option.overrideIndexBitwidth(32);
    TritonGPUToLLVMTypeConverter typeConverter(context, option, targetInfo);
    typeConverter.addConversion(
        [&](triton::mtgpu::SqmmaAccumulatorType type) -> std::optional<Type> {
          auto info = LLVM::MUSA::getSqmmaAccumulatorCarrierInfo(type);
          if (failed(info))
            return std::nullopt;
          return info->carrierType;
        });

    TritonLLVMFunctionConversionTarget funcTarget(*context);
    RewritePatternSet funcPatterns(context);
    mlir::triton::populateFuncOpConversionPattern(
        typeConverter, funcPatterns, targetInfo, patternBenefitDefault);
    if (failed(
            applyPartialConversion(mod, funcTarget, std::move(funcPatterns))))
      return signalPassFailure();

    if (Attribute maxnregAttr =
            mod->getAttr(triton::gpu::AttrMaxRegistersName)) {
      for (auto funcOp : mod.getOps<LLVM::LLVMFuncOp>())
        funcOp->setAttr(MTVM::MTVMDialect::getMaxnregAttrName(), maxnregAttr);
    }

    initSharedMemory(typeConverter, targetInfo);
    ModuleAxisInfoAnalysis axisInfoAnalysis(mod);

    RewritePatternSet patterns(context);
    int benefit = patternBenefitPrioritizeOverLLVMConversions;
#ifdef __TLE__
    mlir::triton::musa_tle::populateMUSATLEToLLVMPatterns(
        typeConverter, targetInfo, patterns, benefit);
#ifdef FLAGCX_ENABLED
    mlir::triton::tle::populateDistributedBarrierOpToLLVMPatterns(
        typeConverter, patterns, benefit, &targetInfo);
    mlir::triton::tle::populateFlagCxBarrierOpToLLVMPatterns(typeConverter,
                                                             patterns, benefit);
    mlir::triton::tle::populateGetDeviceIdOpToFlagCxPatterns(typeConverter,
                                                             patterns, benefit);
    mlir::triton::tle::populateGetLocalRankOpToLLVMPatterns(typeConverter,
                                                            patterns, benefit);
    mlir::triton::tle::populateGetWorldRankOpToLLVMPatterns(typeConverter,
                                                            patterns, benefit);
    mlir::triton::tle::populateGetNumPesOpToLLVMPatterns(typeConverter,
                                                         patterns, benefit);
    mlir::triton::tle::populateSignalOpToLLVMPatterns(typeConverter, patterns,
                                                      benefit);
    mlir::triton::tle::populateFlagCxSignalOpToLLVMPatterns(typeConverter,
                                                            patterns, benefit);
    mlir::triton::tle::populateRemotePointersOpToLLVMPatterns(
        typeConverter, targetInfo, patterns, benefit);
    mlir::triton::tle::populateRemoteTransferOpToLLVMPatterns(
        typeConverter, patterns, benefit);
#endif
#endif
    mlir::triton::MUSA::populateConvertLayoutOpToLLVMPatterns(
        typeConverter, targetInfo, patterns, benefit);
    mlir::triton::MUSA::populateDotOpToLLVMPatterns(typeConverter, patterns,
                                                    benefit);
    mlir::triton::MUSA::populateFp4ToFpToLLVMPatterns(typeConverter, patterns,
                                                      benefit);
    mlir::triton::MUSA::populateMUSAOpsToLLVMPatterns(typeConverter, patterns,
                                                      benefit, targetInfo);
    mlir::triton::MUSA::populateElementwiseOpToLLVMPatterns(
        typeConverter, patterns, axisInfoAnalysis, computeCapability,
        enableFp8Burst2, enableVectorArithmetic && computeCapability == 31,
        targetInfo, benefit);
    mlir::triton::MUSA::populateLoadStoreOpToLLVMPatterns(
        typeConverter, targetInfo, computeCapability, patterns,
        axisInfoAnalysis, benefit);
    mlir::triton::populateReduceOpToLLVMPatterns(typeConverter, patterns,
                                                 targetInfo, benefit);
    mlir::triton::populateScanOpToLLVMPatterns(typeConverter, patterns,
                                               targetInfo, benefit);
    mlir::triton::populateGatherOpToLLVMPatterns(typeConverter, patterns,
                                                 targetInfo, benefit);
    mlir::triton::MUSA::populateBarrierOpToLLVMPatterns(typeConverter, patterns,
                                                        benefit, targetInfo);
    mlir::triton::MUSA::populateTensorPtrOpsToLLVMPatterns(typeConverter,
                                                           patterns, benefit);
    mlir::triton::populateHistogramOpToLLVMPatterns(typeConverter, patterns,
                                                    targetInfo, benefit);
    mlir::triton::populatePrintOpToLLVMPattern(typeConverter, patterns,
                                               targetInfo, benefit);
    mlir::triton::populateControlFlowOpToLLVMPattern(typeConverter, patterns,
                                                     targetInfo, benefit);
    mlir::triton::populateSPMDOpToLLVMPattern(typeConverter, patterns,
                                              targetInfo, benefit);
    mlir::triton::MUSA::populateSPMDOpToLLVMPatterns(typeConverter, patterns,
                                                     benefit);
    mlir::triton::MUSA::populateThreadIdOpToLLVMPattern(typeConverter, patterns,
                                                        benefit);
    mlir::triton::MUSA::populateWarpIdOpToLLVMPattern(typeConverter, patterns,
                                                      benefit);
    mlir::arith::populateCeilFloorDivExpandOpsPatterns(patterns);
    mlir::arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
    mlir::populateMathToLLVMConversionPatterns(typeConverter, patterns);
    // Native lowering patterns.
    mlir::populateGpuToMTVMConversionPatterns(typeConverter, patterns);
    mlir::ub::populateUBToLLVMConversionPatterns(typeConverter, patterns);
    mlir::triton::populateViewOpToLLVMPatterns(typeConverter, patterns,
                                               benefit);
    mlir::triton::populateAssertOpToLLVMPattern(typeConverter, patterns,
                                                targetInfo, benefit);
    mlir::triton::populateMemoryOpToLLVMPatterns(typeConverter, targetInfo,
                                                 patterns, benefit);
    mlir::triton::populateMakeRangeOpToLLVMPattern(typeConverter, targetInfo,
                                                   patterns, benefit);
    mlir::triton::populateInstrumentationToLLVMPatterns(
        typeConverter, targetInfo, patterns, benefit);

    TritonLLVMConversionTarget convTarget(*context);
    if (failed(applyPartialConversion(mod, convTarget, std::move(patterns))))
      return signalPassFailure();

#ifdef __TLE__
    // Warp-specialize is deliberately legal during the ordinary MUSA
    // conversion so its producer/default regions remain structurally
    // available to the TLE late-lowering pass.  Convert only the container
    // boundary types here, after the nested operations have been converted.
    SmallVector<Operation *> staticWarpSpecializeOps;
    mod.walk([&](Operation *op) {
      if (!isa<triton::gpu::WarpSpecializeOp,
               triton::gpu::WarpSpecializePartitionsOp,
               triton::gpu::WarpYieldOp, triton::gpu::WarpReturnOp>(op))
        return;
      auto ws = dyn_cast<triton::gpu::WarpSpecializeOp>(op);
      if (!ws)
        ws = op->getParentOfType<triton::gpu::WarpSpecializeOp>();
      if (ws && ws->hasAttr(triton::musa_tle::kMUSATLEStaticWarpSpecializeAttr))
        staticWarpSpecializeOps.push_back(op);
    });
    for (Operation *op : staticWarpSpecializeOps)
      mlir::triton::convertOpTypes(op, typeConverter);

    if (!staticWarpSpecializeOps.empty()) {
      OpPassManager cleanup;
      cleanup.addPass(createReconcileUnrealizedCastsPass());
      if (failed(runPipeline(cleanup, mod)))
        return signalPassFailure();
    }
#endif // __TLE__

    if (failed(lowerPredicatedLoadStoreCalls(mod, computeCapability)))
      return signalPassFailure();

    TritonLLVMFunctionConversionTarget cfTarget(*context);
    cfTarget.markUnknownOpDynamicallyLegal([&](Operation *op) {
      return op->getDialect() !=
             context->getLoadedDialect<cf::ControlFlowDialect>();
    });
    RewritePatternSet cfPatterns(context);
    mlir::cf::populateControlFlowToLLVMConversionPatterns(typeConverter,
                                                          cfPatterns);
    if (failed(applyPartialConversion(mod, cfTarget, std::move(cfPatterns))))
      return signalPassFailure();

    fixUpLoopAnnotation(mod);
  }

private:
  void initSharedMemory(LLVMTypeConverter &typeConverter,
                        const TargetInfo &targetInfo) {
    ModuleOp mod = getOperation();
    OpBuilder b(mod.getBodyRegion());
    auto loc = mod.getLoc();
    auto elemTy = typeConverter.convertType(b.getIntegerType(8));
    auto arrayTy = LLVM::LLVMArrayType::get(elemTy, 0);
    unsigned alignment = getSqmmaSwizzleAlignment(mod);
    LLVM::GlobalOp::create(
        b, loc, arrayTy, /*isConstant=*/false, LLVM::Linkage::External,
        "global_smem", /*value=*/Attribute(), /*alignment=*/alignment,
        static_cast<unsigned>(targetInfo.getSharedAddressSpace()));
  }
};

} // namespace

namespace mlir::triton {

std::unique_ptr<OperationPass<ModuleOp>>
createConvertTritonMUSAGPUToLLVMPass() {
  return std::make_unique<ConvertTritonMUSAGPUToLLVM>();
}

std::unique_ptr<OperationPass<ModuleOp>>
createConvertTritonMUSAGPUToLLVMPass(int32_t computeCapability) {
  return std::make_unique<ConvertTritonMUSAGPUToLLVM>(computeCapability);
}

std::unique_ptr<OperationPass<ModuleOp>>
createConvertTritonMUSAGPUToLLVMPass(int32_t computeCapability,
                                     bool enableFp8Burst2,
                                     bool enableVectorArithmetic) {
  return std::make_unique<ConvertTritonMUSAGPUToLLVM>(
      computeCapability, enableFp8Burst2, enableVectorArithmetic);
}

} // namespace mlir::triton
