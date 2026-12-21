// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#include "evas/Conversion/StructuredToMemref/StructuredToMemref.h"
#include "evas/Support/LoweringUtils.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton-shared/Analysis/OpFoldResultUtils.h"
#include "triton-shared/Conversion/StructuredToMemref/StructuredToMemref.h"
#include "triton-shared/Dialect/TPtr/IR/TPtrDialect.h"
#include "triton-shared/Dialect/TritonStructured/IR/TritonStructuredDialect.h"
#include "triton-shared/Dialect/TritonTilingExt/IR/TritonTilingExtDialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LogicalResult.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "triton/Dialect/Triton/IR/Types.h"

namespace mlir::triton::evas {
namespace {

OpFoldResult accumulateTargetOffset(Location loc,
                                    ArrayRef<OpFoldResult> offsets,
                                    OpBuilder &b) {
  OpFoldResult targetOffset = b.getIndexAttr(0);
  for (auto o : offsets) {
    targetOffset = addOFRs(targetOffset, o, loc, b);
  }
  return targetOffset;
}

// If there are dimensions with size 1 and stride 0, replace 0 stride with
// the product of sizes of all lower dimensions. This avoids creating memref
// with zero stride.
template <class OpType>
llvm::SmallVector<OpFoldResult> getMixedStridesForMemref(OpType op,
                                                         OpBuilder &b) {
  llvm::SmallVector<OpFoldResult> strides;
  auto accumulate = 1;
  for (auto [size, stride] :
       llvm::reverse(llvm::zip(op.getSizes(), op.getMixedStrides()))) {
    auto strideIntAttr = getIntAttr(stride);
    if (size == 1 && strideIntAttr && strideIntAttr.value() == 0) {
      strides.push_back(b.getIndexAttr(accumulate));
    } else if (auto v = llvm::dyn_cast_if_present<Value>(stride)) {
      OpFoldResult result = getAsOpFoldResult(v);
      strides.push_back(result);
    } else {
      strides.push_back(stride);
    }
    accumulate *= size;
  }
  std::reverse(strides.begin(), strides.end());
  return strides;
}

struct MakeTensorPtrConverter
    : public OpConversionPattern<tts::MakeTensorPtrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tts::MakeTensorPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!llvm::is_sorted(op.getOrder(), std::greater<>())) {
      emitError(op.getLoc()) << "non-decreasing dimension order on tensor "
                                "pointers are not yet supported";
      return failure();
    }

    auto mixedStrides = getMixedStridesForMemref(op, rewriter);
    SmallVector<int64_t> staticStrides;
    SmallVector<Value> dynamicStrides;
    dispatchIndexOpFoldResults(mixedStrides, dynamicStrides, staticStrides);
    auto offset =
        accumulateTargetOffset(op.getLoc(), op.getMixedOffsets(), rewriter);
    auto type = cast<RankedTensorType>(op.getType());
    auto element =
        cast<triton::PointerType>(type.getElementType()).getPointeeType();
    auto layout = StridedLayoutAttr::get(
        op.getContext(), getIntAttr(offset).value_or(ShapedType::kDynamic),
        staticStrides);
    auto resultType = MemRefType::get(type.getShape(), element, layout);
    rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(
        op, resultType, adaptor.getBase(), offset, op.getMixedSizes(),
        mixedStrides);
    return success();
  }
};

enum class ModuloLoadKind { Other, Contiguous, Repeated, Unsupported };

struct ModuloLoadInfo {
  ModuloLoadKind kind;
  int64_t period = 0;
  int64_t active = 0;
};

static ModuloLoadInfo classifyModuloLoad(tts::LoadOp load) {
  auto ptr = load.getPtr().getDefiningOp<tts::MakeTensorPtrOp>();
  auto resultType = dyn_cast<RankedTensorType>(load.getType());
  if (!ptr || !resultType || resultType.getRank() != 1 ||
      ptr.getSizes().size() != 1)
    return {ModuloLoadKind::Other};

  auto period = getConstantIntValue(ptr.getMixedShape()[0]);
  if (!period || *period <= 0)
    return {ModuloLoadKind::Other};

  int64_t width = resultType.getDimSize(0);
  auto active = load.hasMask() ? getConstantIntValue(load.getMixedMaskDims()[0])
                               : std::optional<int64_t>(width);
  auto maskOffset = std::optional<int64_t>(0);
  if (load.hasMask()) {
    auto maskOffsets = load.getMixedMaskOffsets();
    if (!maskOffsets.empty())
      maskOffset = getConstantIntValue(maskOffsets[0]);
  }
  auto start = getConstantIntValue(ptr.getMixedOffsets()[0]);
  auto stride = getConstantIntValue(ptr.getMixedStrides()[0]);
  if (active && *active == 0)
    return {ModuloLoadKind::Contiguous};
  if (active && maskOffset && start && stride && *stride == 1 &&
      *maskOffset >= 0 && *start >= 0 && *start < *period &&
      *maskOffset < *period - *start &&
      *active <= *period - *start - *maskOffset)
    return {ModuloLoadKind::Contiguous};
  if (active && maskOffset && *maskOffset == 0 && start && stride &&
      *stride == 1 && *start == 0 && *active > *period && *active <= width &&
      *active % *period == 0)
    return {ModuloLoadKind::Repeated, *period, *active};
  return {ModuloLoadKind::Unsupported};
}

// A one-dimensional modulo pointer with a repeated, contiguous period can
// load each period as one row of a zero-row-stride view. The output stays 1D.
struct RepeatedModuloLoadConverter : public OpConversionPattern<tts::LoadOp> {
  RepeatedModuloLoadConverter(const TypeConverter &typeConverter,
                              MLIRContext *context)
      : OpConversionPattern<tts::LoadOp>(typeConverter, context,
                                         PatternBenefit(3)) {}

  LogicalResult
  matchAndRewrite(tts::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto repeat = classifyModuloLoad(op);
    if (repeat.kind != ModuloLoadKind::Repeated)
      return failure();

    auto ptr = op.getPtr().getDefiningOp<tts::MakeTensorPtrOp>();
    auto resultType = cast<RankedTensorType>(op.getType());
    auto loc = op.getLoc();
    auto elementType = resultType.getElementType();
    int64_t repeats = repeat.active / repeat.period;
    auto alloc = memref::AllocOp::create(
        rewriter, loc, MemRefType::get(resultType.getShape(), elementType));
    if (op.hasMask() && op.getOther())
      linalg::FillOp::create(rewriter, loc, ValueRange{op.getOther()},
                             ValueRange{alloc});

    auto sourceBase = UnrealizedConversionCastOp::create(
        rewriter, loc, UnrankedMemRefType::get(elementType, 0),
        ValueRange{ptr.getBase()});
    auto sourceType =
        MemRefType::get({repeats, repeat.period}, elementType,
                        StridedLayoutAttr::get(rewriter.getContext(),
                                               ShapedType::kDynamic, {0, 1}));
    auto source = memref::ReinterpretCastOp::create(
        rewriter, loc, sourceType, sourceBase.getResult(0),
        accumulateTargetOffset(loc, ptr.getMixedOffsets(), rewriter),
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(repeats),
                                  rewriter.getIndexAttr(repeat.period)},
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(0),
                                  rewriter.getIndexAttr(1)});

    auto targetType = MemRefType::get(
        {repeats, repeat.period}, elementType,
        StridedLayoutAttr::get(rewriter.getContext(), 0, {repeat.period, 1}));
    auto target = memref::ReinterpretCastOp::create(
        rewriter, loc, targetType, alloc, rewriter.getIndexAttr(0),
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(repeats),
                                  rewriter.getIndexAttr(repeat.period)},
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(repeat.period),
                                  rewriter.getIndexAttr(1)});
    memref::CopyOp::create(rewriter, loc, source, target);

    auto tensor = bufferization::ToTensorOp::create(rewriter, loc, resultType,
                                                    alloc, true, true);
    rewriter.replaceOp(op, tensor);
    return success();
  }
};

void populateEvasStructuredToMemrefPatterns(RewritePatternSet &patterns,
                                            TypeConverter &typeConverter) {
  patterns.add<MakeTensorPtrConverter>(typeConverter, patterns.getContext(),
                                       PatternBenefit(2));
  patterns.add<RepeatedModuloLoadConverter>(typeConverter,
                                            patterns.getContext());
}

class StructuredToMemrefPass
    : public PassWrapper<StructuredToMemrefPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StructuredToMemrefPass)

  StringRef getArgument() const final { return "evas-structured-to-memref"; }
  StringRef getDescription() const final {
    return "Convert triton structured pointer ops to memref";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<tptr::TPtrDialect, ptr::PtrDialect, func::FuncDialect,
                arith::ArithDialect, math::MathDialect, linalg::LinalgDialect,
                affine::AffineDialect, scf::SCFDialect, tensor::TensorDialect,
                bufferization::BufferizationDialect, triton::TritonDialect,
                ttx::TritonTilingExtDialect, memref::MemRefDialect>();
  }

  void runOnOperation() override {
    auto moduleOp = getOperation();

    bool unsupportedModulo = false;
    moduleOp.walk([&](tts::LoadOp load) {
      if (classifyModuloLoad(load).kind == ModuloLoadKind::Unsupported) {
        load.emitError(
            "unsupported wrapped modulo load; cannot use a contiguous copy");
        unsupportedModulo = true;
      }
    });
    if (unsupportedModulo) {
      signalPassFailure();
      return;
    }

    RewritePatternSet patterns(&getContext());
    ConversionTarget target(getContext());

    target.addLegalDialect<
        func::FuncDialect, arith::ArithDialect, math::MathDialect,
        linalg::LinalgDialect, affine::AffineDialect, scf::SCFDialect,
        cf::ControlFlowDialect, tensor::TensorDialect,
        bufferization::BufferizationDialect, ttx::TritonTilingExtDialect,
        memref::MemRefDialect>();

    target.addIllegalOp<tts::LoadOp, tts::StoreOp, tts::MakeTensorPtrOp>();

    target.addLegalOp<UnrealizedConversionCastOp>();

    PtrToUnrankedMemrefConverter typeConverter;

    populateEvasStructuredToMemrefPatterns(patterns, typeConverter);
    mlir::triton::populateStructuredToMemrefConversionPatterns(patterns,
                                                               typeConverter);

    if (failed(applyPartialConversion(moduleOp, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createEvasStructuredToMemrefPass() {
  return std::make_unique<StructuredToMemrefPass>();
}
} // namespace mlir::triton::evas
