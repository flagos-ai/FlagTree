#include "TritonILUVATARGPUToLLVM/Passes.h"

#ifdef __ILUVATAR_TLE__
#include "Conversion/TleToLLVM.h"
#include "Dialect.h"
#include "tle/dialect/include/Tools/FlagcxPointerAccess.h"
#endif
#include "Dialect/TritonILUVATARGPU/IR/Dialect.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "TritonILUVATARGPUToLLVM/MembarUtility.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/Membar.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TypeConverter.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

#include <cstdlib>

namespace mlir::triton {
#define GEN_PASS_DEF_CONVERTTRITONILUVATARGPUTOLLVM
#include "TritonILUVATARGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

using namespace mlir;

namespace {

class TritonLLVMFunctionConversionTarget : public ConversionTarget {
public:
  explicit TritonLLVMFunctionConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<mlir::scf::SCFDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();
  }
};

class TritonLLVMConversionTarget : public ConversionTarget {
public:
  explicit TritonLLVMConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<NVVM::NVVMDialect>();
    addLegalDialect<mlir::scf::SCFDialect>();
    addIllegalDialect<triton::TritonDialect>();
    addIllegalDialect<triton::gpu::TritonGPUDialect>();
    addIllegalDialect<triton::nvidia_gpu::TritonNvidiaGPUDialect>();
    addIllegalDialect<mlir::gpu::GPUDialect>();
#ifdef __ILUVATAR_TLE__
    mlir::triton::iluvatar_tle::addIllegalDialects(*this);
#endif
    addLegalOp<triton::gpu::WarpSpecializeOp>();
    addLegalOp<triton::gpu::WarpYieldOp>();
    addLegalOp<triton::gpu::WarpSpecializePartitionsOp>();
    addLegalOp<triton::gpu::WarpReturnOp>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();
  }
};

struct ConvertTritonILUVATARGPUToLLVM
    : public triton::impl::ConvertTritonILUVATARGPUToLLVMBase<
          ConvertTritonILUVATARGPUToLLVM> {
  explicit ConvertTritonILUVATARGPUToLLVM(StringRef targetArch, bool ftz,
                                          bool enableFPFusion) {
    this->arch = targetArch.str();
    this->ftz = ftz;
    this->enableFPFusion = enableFPFusion;
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, NVVM::NVVMDialect,
                    mlir::triton::iluvatargpu::TritonILUVATARGPUDialect>();
#ifdef __ILUVATAR_TLE__
    mlir::triton::iluvatar_tle::registerDialects(registry);
#endif
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();
#if defined(__ILUVATAR_TLE__)
    if (mod.walk([](triton::iluvatar_tle::RemotePointersOp op) {
             if (op.getSpace() != "device")
               return WalkResult::advance();
             return WalkResult(
                 triton::flagcx::preparePointer<
                     void, triton::gpu::AsyncCopyGlobalToLocalOp>(op));
           })
            .wasInterrupted())
      return signalPassFailure();
#endif

    ILUVATAR::TargetInfo targetInfo(arch.getValue());

    mlir::LowerToLLVMOptions option(context);
    option.overrideIndexBitwidth(32);

    TritonGPUToLLVMTypeConverter typeConverter(context, option, targetInfo);
    TritonLLVMConversionTarget convTarget(*context);

    int numCTAs = triton::gpu::TritonGPUDialect::getNumCTAs(mod);
    int threadsPerWarp = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);

    // preprocess
    decomposeSmeLoadOp(
        mod); // change resultType to ptr in order to pass ABase.x

    // Allocate shared memory and set barrier
    ModuleAllocation allocation(mod);

    ModuleMembarAnalysis membarPass(&allocation,
                                    triton::ILUVATAR::membarFilter);
    membarPass.run();

    // Lower functions
    {
      TritonLLVMFunctionConversionTarget funcTarget(*context);
      RewritePatternSet funcPatterns(context);
      mlir::triton::populateFuncOpConversionPattern(
          typeConverter, funcPatterns, targetInfo, patternBenefitDefault);
      mlir::cf::populateControlFlowToLLVMConversionPatterns(typeConverter,
                                                            funcPatterns);
      if (failed(
              applyPartialConversion(mod, funcTarget, std::move(funcPatterns))))
        return signalPassFailure();
    }

    // initSharedMemory is run before the conversion of call and ret ops,
    // because the call op has to know the shared memory base address of each
    // function
    initSharedMemory(typeConverter);

    // Convert call and ret ops
    {
      TritonLLVMFunctionConversionTarget funcTarget(*context);
      RewritePatternSet funcPatterns(context);
      if (failed(
              applyPartialConversion(mod, funcTarget, std::move(funcPatterns))))
        return signalPassFailure();
    }

    ModuleAxisInfoAnalysis axisInfoAnalysis(mod);

    // Emit logics to get threadId/blockIds/linearized clusterCTAId etc. and
    // cache the values. The reason to do it here is that cluster_ctaid is
    // currently implemented via inline asm, and thus cannot be CSEed.
    // clusterCTAId will be emitted only when numCTAs is larger than 1, and
    // other values will be DCEed if not used hereafter.
    OpBuilder::InsertPoint indexInsertPoint;

    RewritePatternSet patterns(context);
    int commonBenefit = patternBenefitPrioritizeOverLLVMConversions;
    // Make benefit for ILUVATAR specific patterns higher so they apply before
    // common patterns
    int ILUVATARBenefit = commonBenefit + 1;
    auto populatePatterns1 = [&](auto populateFunc, int benefit) {
      populateFunc(typeConverter, patterns, axisInfoAnalysis, allocation,
                   benefit);
    };

    auto populatePatterns5 = [&](auto populateFunc, int benefit) {
      populateFunc(typeConverter, patterns, benefit);
    };

    auto populatePatterns6 = [&](auto populateFunc, int benefit) {
      populateFunc(typeConverter, patterns, axisInfoAnalysis, allocation,
                   targetInfo, benefit);
    };

    auto populatePatterns7 = [&](auto populateFunc, int benefit) {
      populateFunc(typeConverter, patterns, targetInfo, benefit);
    };

#ifdef __ILUVATAR_TLE__
    mlir::triton::iluvatar_tle::populateTleToLLVMPatterns(
        typeConverter, targetInfo, patterns, commonBenefit);
#endif
    mlir::triton::populateConvertLayoutOpToLLVMPatterns(
        typeConverter, targetInfo, patterns, commonBenefit);
    ILUVATAR::populateDotOpToLLVMPatterns(typeConverter, patterns,
                                          axisInfoAnalysis, ILUVATARBenefit);
    ILUVATAR::populateElementwiseOpToLLVMPatterns(
        typeConverter, patterns, ftz, enableFPFusion, axisInfoAnalysis,
        allocation, targetInfo, ILUVATARBenefit);
    ILUVATAR::populateLoadStoreOpToLLVMPatterns(
        typeConverter, targetInfo, patterns, axisInfoAnalysis, ILUVATARBenefit);
    ILUVATAR::populateMaskedOpsToLLVMPatterns(patterns, targetInfo);
    ILUVATAR::populateBarrierOpToLLVMPatterns(typeConverter, patterns,
                                              ILUVATARBenefit, targetInfo);

    populatePatterns7(mlir::triton::populateReduceOpToLLVMPatterns,
                      commonBenefit);
    populatePatterns7(mlir::triton::populateScanOpToLLVMPatterns,
                      commonBenefit);
    populatePatterns5(mlir::triton::populateViewOpToLLVMPatterns,
                      commonBenefit);
    populatePatterns7(mlir::triton::populateHistogramOpToLLVMPatterns,
                      commonBenefit);
    populatePatterns7(mlir::triton::populateGatherOpToLLVMPatterns,
                      commonBenefit);
    // Must out-rank the common local_load pattern, so that the Iluvatar
    // shared-memory formats win the match before the generic path claims them.
    populatePatterns7(mlir::triton::ILUVATAR::populateMemoryOpToLLVMPatterns,
                      ILUVATARBenefit);
    mlir::triton::populateMemoryOpToLLVMPatterns(typeConverter, targetInfo,
                                                 patterns, commonBenefit);
    ILUVATAR::populateMakeRangeOpToLLVMPattern(typeConverter, targetInfo,
                                               patterns, ILUVATARBenefit);
    mlir::triton::populateAssertOpToLLVMPattern(typeConverter, patterns,
                                                targetInfo, commonBenefit);
    mlir::triton::populateControlFlowOpToLLVMPattern(typeConverter, patterns,
                                                     targetInfo, commonBenefit);
    mlir::triton::populateSPMDOpToLLVMPattern(typeConverter, patterns,
                                              targetInfo, commonBenefit);
    ILUVATAR::populateSPMDOpToLLVMPattern(typeConverter, patterns,
                                          ILUVATARBenefit);
    ILUVATAR::populateFp4ToFpToLLVMPatterns(typeConverter, patterns,
                                            ILUVATARBenefit);
    // TODO(thomas): this should probably be done in a separate step to not
    // interfere with our own lowering of arith ops. Add arith/math's patterns
    // to help convert scalar expression to LLVM.
    mlir::arith::populateCeilFloorDivExpandOpsPatterns(patterns);
    mlir::arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
    mlir::populateMathToLLVMConversionPatterns(typeConverter, patterns);

    mlir::populateGpuToNVVMConversionPatterns(typeConverter, patterns);

    mlir::cf::populateControlFlowToLLVMConversionPatterns(typeConverter,
                                                          patterns);
    mlir::triton::populatePrintOpToLLVMPattern(typeConverter, patterns,
                                               targetInfo, commonBenefit);
    mlir::ub::populateUBToLLVMConversionPatterns(typeConverter, patterns);

    if (failed(applyPartialConversion(mod, convTarget, std::move(patterns))))
      return signalPassFailure();

    // Equivalent layouts can still leave materialization casts because dialect
    // conversion bridges original tensor SSA values to their LLVM struct form.
    // Fold those cycles before exporting LLVM dialect to LLVM IR.
    SmallVector<UnrealizedConversionCastOp> unrealizedCasts;
    mod.walk(
        [&](UnrealizedConversionCastOp op) { unrealizedCasts.push_back(op); });
    reconcileUnrealizedCasts(unrealizedCasts);

    fixUpLoopAnnotation(mod);
  }

private:
  void initSharedMemory(LLVMTypeConverter &typeConverter) {
    ModuleOp mod = getOperation();
    OpBuilder b(mod.getBodyRegion());
    auto ctx = mod.getContext();
    auto loc = mod.getLoc();
    auto elemTy = typeConverter.convertType(b.getIntegerType(8));
    // Set array size 0 and external linkage indicates that we use dynamic
    // shared allocation to allow a larger shared memory size for each kernel.
    //
    // Ask for 16B alignment on global_smem because that's the largest we should
    // ever need (4xi32).
    auto arrayTy = LLVM::LLVMArrayType::get(elemTy, 0);
    auto global = LLVM::GlobalOp::create(
        b, loc, arrayTy, /*isConstant=*/false, LLVM::Linkage::External,
        "global_smem", /*value=*/Attribute(), /*alignment=*/16,
        static_cast<unsigned>(NVVM::NVVMMemorySpace::Shared));
  }

  void decomposeSmeLoadOp(ModuleOp mod) const {
    mod.walk([&](triton::LoadOp loadOp) -> void {
      OpBuilder builder(loadOp);
      auto ptr = loadOp.getPtr();
      auto ptrTy = mlir::dyn_cast<RankedTensorType>(ptr.getType());
      if (!ptrTy)
        return;
      auto ptrBlocked =
          mlir::dyn_cast<triton::gpu::BlockedEncodingAttr>(ptrTy.getEncoding());
      if (!ptrBlocked || !ptrBlocked.getIsSme()) {
        return;
      }
      auto newRetType = RankedTensorType::get(
          ptrTy.getShape(), ptrTy.getElementType(), ptrBlocked);
      auto newload = triton::LoadOp::create(
          builder, loadOp.getLoc(), newRetType, ptr, loadOp.getMask(),
          loadOp.getOther(), loadOp.getBoundaryCheckAttr(),
          loadOp.getPaddingAttr(), loadOp.getCache(), loadOp.getEvict(),
          loadOp.getIsVolatile(), loadOp.getInputStride());
      loadOp.replaceAllUsesWith(newload.getResult());
      loadOp.erase();
    });
  }

  static Value promoteOperand(OpBuilder &builder, Location loc, Value operand,
                              Type promotedType) {
    Type tensorPromotedType = cast<RankedTensorType>(operand.getType())
                                  .cloneWith(std::nullopt, promotedType);
    return triton::FpToFpOp::create(builder, loc, tensorPromotedType, operand);
  }
};

} // namespace

namespace mlir::triton {

std::unique_ptr<OperationPass<ModuleOp>>
createConvertTritonILUVATARGPUToLLVMPass(StringRef targetArch, bool ftz,
                                         bool enableFPFusion) {
  return std::make_unique<ConvertTritonILUVATARGPUToLLVM>(targetArch, ftz,
                                                          enableFPFusion);
}

} // namespace mlir::triton
