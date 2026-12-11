#include "triton/Conversion/CommonIRToTTGIR/CommonIRSetLayout.h"

#include "mlir-ext/Conversion/CommonIRToTritonGPU/Patterns.h"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir-ext/Dialect/CommonIR/Transforms/LayoutHintPropagation.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/CommonIRToTTGIR/DotLayoutPlanner.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include <numeric>
#include <optional>

namespace mlir::triton::metax {

namespace ttg = mlir::triton::gpu;

namespace {

std::optional<StringRef> checkMACAMmaEncoding(ttg::MACAMmaEncodingAttr mma) {
  auto powersOfTwo = [](ArrayRef<unsigned> values) {
    return llvm::all_of(values,
                        [](unsigned v) { return llvm::isPowerOf2_64(v); });
  };
  if (mma.getVersionMajor() != 2 || mma.getWarpsPerCTA().size() != 2 ||
      mma.getElementsMNK().size() != 3 || !powersOfTwo(mma.getWarpsPerCTA()) ||
      !powersOfTwo(mma.getElementsMNK()) || mma.getColMajor() > 1)
    return "requires a rank-2 MACA MMA v2 layout with power-of-two "
           "warp/element counts and colMajor 0 or 1";
  if (mma.getIsATrans() || mma.getIsBTrans())
    return "MACA MMA linear layout conversion does not support LDS transpose";
  if (mma.getElementsStride() != ArrayRef<unsigned>({1, 1}))
    return "MACA MMA without LDS transpose requires unit strides [1, 1]";
  return std::nullopt;
}

LogicalResult validateLayoutHints(ModuleOp module, bool &hasHints) {
  auto product = [](ArrayRef<unsigned> values) {
    return std::accumulate(values.begin(), values.end(), uint64_t{1},
                           std::multiplies<uint64_t>());
  };

  WalkResult result = module.walk([&](tile::SetLayoutOp op) -> WalkResult {
    hasHints = true;
    Attribute encoding = op.getLayout();
    Attribute parent = encoding;
    while (auto slice = dyn_cast<ttg::SliceEncodingAttr>(parent))
      parent = slice.getParent();
    if (auto operand = dyn_cast<ttg::DotOperandEncodingAttr>(parent)) {
      parent = operand.getParent();
      if (isa<ttg::MACAMmaEncodingAttr>(parent) && operand.getKWidth() != 0)
        return op.emitOpError("MACA MMA dot operands require kWidth = 0");
    }
    auto blocked = dyn_cast<ttg::BlockedEncodingAttr>(parent);
    auto mma = dyn_cast<ttg::MACAMmaEncodingAttr>(parent);
    auto linear = dyn_cast<ttg::LinearEncodingAttr>(parent);
    if (!blocked && !mma && !linear) {
      op.emitOpError(
          "MetaX supports blocked, linear or MACA MMA layouts, their dot "
          "operands and slices");
      return WalkResult::interrupt();
    }
    if (mma) {
      if (auto error = checkMACAMmaEncoding(mma)) {
        op.emitOpError(*error);
        return WalkResult::interrupt();
      }
    }
    if (ttg::getCTALayout(encoding).getRank() != op.getType().getRank()) {
      op.emitOpError("layout rank must match tensor rank");
      return WalkResult::interrupt();
    }
    auto threadsPerWarp = linear ? linear.getLinearLayout().getInDimSize(
                                       StringAttr::get(op.getContext(), "lane"))
                          : blocked ? product(blocked.getThreadsPerWarp())
                                    : 64;
    auto warpsPerCTA = linear ? linear.getLinearLayout().getInDimSize(
                                    StringAttr::get(op.getContext(), "warp"))
                              : product(blocked ? blocked.getWarpsPerCTA()
                                                : mma.getWarpsPerCTA());
    auto numCTAs = ttg::getCTALayout(parent).getLinearLayout().getInDimSize(
        StringAttr::get(op.getContext(), "block"));
    if (threadsPerWarp != ttg::TritonGPUDialect::getThreadsPerWarp(module) ||
        warpsPerCTA != ttg::lookupNumWarps(op) ||
        numCTAs != ttg::lookupNumCTAs(op)) {
      op.emitOpError("layout must match the module's threads-per-warp, "
                     "num-warps and num-ctas");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

bool isGeneralTensorLayout(Attribute encoding) {
  while (auto slice = dyn_cast<ttg::SliceEncodingAttr>(encoding))
    encoding = slice.getParent();
  return isa<ttg::BlockedEncodingAttr, ttg::LinearEncodingAttr>(encoding);
}

bool canPropagateTo(Value value, Attribute encoding) {
  Operation *producer = value.getDefiningOp();
  // These lowering paths require a blocked layout. Keep other requested
  // layouts at the set_layout boundary instead of changing the producer.
  if (producer && isa<triton::CatOp, triton::ScanOp>(producer))
    return isa<ttg::BlockedEncodingAttr>(encoding);
  if (isGeneralTensorLayout(encoding))
    return true;
  auto type = cast<RankedTensorType>(value.getType());
  if (isa<triton::PointerType>(type.getElementType()))
    return false;
  // A mixed FP8 dot uses the default lowering. Keep a neighboring dot's
  // native operand layout at its set_layout boundary if they share A or B.
  if (auto operand = dyn_cast<ttg::DotOperandEncodingAttr>(encoding);
      operand && isa<ttg::MACAMmaEncodingAttr>(operand.getParent()) &&
      !isa_and_nonnull<tile::SetLayoutOp>(producer)) {
    for (OpOperand &use : value.getUses())
      if (auto dot = dyn_cast<triton::DotOp>(use.getOwner());
          dot && use.getOperandNumber() < 2 && isMixedFP8Dot(dot))
        return false;
  }
  if (!producer)
    return true;
  // Keep specialized dot layouts at the conversion after a global load.
  if (isa<triton::LoadOp>(producer))
    return false;
  if (auto dot = dyn_cast<triton::DotOp>(producer)) {
    if (!isa<ttg::MACAMmaEncodingAttr>(encoding))
      return false;
    // A neighboring dot's accumulator layout must not bypass FP8 promotion.
    if (isMixedFP8Dot(dot)) {
      auto requestsMma = [&](tile::SetLayoutOp hint) {
        return hint && hint.getLayout() == encoding;
      };
      return requestsMma(dot.getC().getDefiningOp<tile::SetLayoutOp>()) ||
             llvm::any_of(value.getUsers(), [&](Operation *user) {
               return requestsMma(dyn_cast<tile::SetLayoutOp>(user));
             });
    }
    return true;
  }
  return true;
}

WalkResult validateHintedMmaDot(triton::DotOp dot) {
  auto mma =
      dyn_cast_or_null<ttg::MACAMmaEncodingAttr>(dot.getType().getEncoding());
  if (!mma)
    return WalkResult::advance();

  auto module = dot->getParentOfType<ModuleOp>();
  auto target = module->getAttrOfType<StringAttr>(ttg::AttrTargetName);
  unsigned capability;
  unsigned minor = mma.getVersionMinor();
  if (!target ||
      target.getValue().split(':').second.getAsInteger(10, capability) ||
      capability / 10 != 8 || capability % 10 != minor)
    return dot.emitOpError(
        "MMA versionMinor must match the target compute capability");
  if (isMixedFP8Dot(dot))
    return dot.emitOpError("native FP8 MACA MMA requires matching FP8 formats");
  if (!supportMMA(dot, 2, minor))
    return dot.emitOpError(
        "operand type or precision is unsupported by the target MMA");
  auto halfType = [](Type type) { return type.isF16() || type.isBF16(); };
  auto a = dot.getA().getType();
  if (mma.getColMajor() && (!halfType(a.getElementType()) ||
                            !halfType(dot.getB().getType().getElementType())))
    return dot.emitOpError("column-major MACA MMA requires FP16/BF16 operands");
  if (a.getRank() != 2)
    return dot.emitOpError("MACA MMA requires a rank-2 dot");
  if (dot.getType().getElementType().isF64() &&
      mma.getElementsMNK() != ArrayRef<unsigned>({1, 1, 1}))
    return dot.emitOpError("FP64 MACA MMA requires elementsMNK = [1, 1, 1]");
  unsigned group = mma.getElementsMNK()[2];
  if (group < getMinMmaElementsPerK(dot, minor) ||
      a.getShape()[1] % (int64_t(group) * ttg::getMmaThreadShape()[2]) != 0)
    return dot.emitOpError("MMA K register group must fit the instruction "
                           "and dot K dimension");
  return WalkResult::advance();
}

Attribute getReduceScanOperandEncoding(Operation *op) {
  if (!isa<triton::ReduceOp, triton::ScanOp>(op) || op->getNumResults() < 2)
    return {};

  // A tuple reduction/scan needs one common input layout. Prefer an inferred
  // result requirement, then an input layout the operation supports.
  bool hasEncoding = false;
  for (Type type : op->getResultTypes()) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (!tensor || !tensor.getEncoding())
      continue;
    hasEncoding = true;
    if (Attribute encoding = inferSrcEncoding(op, tensor.getEncoding()))
      return encoding;
  }
  for (Type type : op->getOperandTypes()) {
    auto tensor = cast<RankedTensorType>(type);
    if (!tensor.getEncoding())
      continue;
    hasEncoding = true;
    if (inferDstEncoding(op, tensor.getEncoding()))
      return tensor.getEncoding();
  }
  if (!hasEncoding)
    return {};

  auto type = cast<RankedTensorType>(op->getOperand(0).getType());
  return ttg::getDefaultBlockedEncoding(
      op->getContext(), type.getShape(), ttg::lookupNumWarps(op),
      ttg::TritonGPUDialect::getThreadsPerWarp(op->getParentOfType<ModuleOp>()),
      ttg::lookupNumCTAs(op));
}

void completeResultEncoding(Operation *op) {
  if (isa<tile::SetLayoutOp, ttg::ConvertLayoutOp, triton::DotOp>(op) ||
      op->getNumResults() != 1)
    return;
  auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!resultType || resultType.getEncoding())
    return;
  bool hasEncodedOperand = llvm::any_of(op->getOperandTypes(), [](Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    return tensor && tensor.getEncoding();
  });
  if (!hasEncodedOperand)
    return;
  // Propagation can stop at a use (e.g. expand_dims on a different axis).
  // Complete its result before reconciling inputs, keeping the producer layout.
  auto encoding = ttg::getDefaultBlockedEncoding(
      op->getContext(), resultType.getShape(), ttg::lookupNumWarps(op),
      ttg::TritonGPUDialect::getThreadsPerWarp(op->getParentOfType<ModuleOp>()),
      ttg::lookupNumCTAs(op));
  if (inferSrcEncoding(op, encoding))
    op->getResult(0).setType(resultType.cloneWithEncoding(encoding));
}

Attribute getMemoryOperandEncoding(Operation *op) {
  if (!isa<triton::LoadOp, triton::StoreOp, ttg::AsyncCopyGlobalToLocalOp>(op))
    return {};

  // Tensor-of-pointer accesses share one encoding across all tensor operands.
  // Scalar/block pointers and the copy's shared destination are not this group.
  auto ptrType = dyn_cast<RankedTensorType>(getMemAccessPtr(op).getType());
  if (!ptrType)
    return {};
  if (auto load = dyn_cast<triton::LoadOp>(op))
    return cast<RankedTensorType>(load.getType()).getEncoding();

  // Preserve the store value's general layout, otherwise prefer the pointer.
  // An async copy has no tensor result; its mask/other must follow its pointer.
  auto type = ptrType;
  if (auto store = dyn_cast<triton::StoreOp>(op))
    type = cast<RankedTensorType>(store.getValue().getType());
  if (type.getEncoding() && isGeneralTensorLayout(type.getEncoding()))
    return type.getEncoding();
  if (ptrType.getEncoding() && isGeneralTensorLayout(ptrType.getEncoding()))
    return ptrType.getEncoding();
  return ttg::getDefaultBlockedEncoding(
      op->getContext(), type.getShape(), ttg::lookupNumWarps(op),
      ttg::TritonGPUDialect::getThreadsPerWarp(op->getParentOfType<ModuleOp>()),
      ttg::lookupNumCTAs(op));
}

Attribute getRequiredOperandEncoding(OpOperand &operand) {
  Operation *op = operand.getOwner();
  // These operations intentionally allow different input and output layouts.
  if (isa<tile::SetLayoutOp, ttg::ConvertLayoutOp>(op))
    return {};

  if (auto dot = dyn_cast<triton::DotOp>(op))
    return &operand == &dot.getCMutable() ? dot.getType().getEncoding()
                                          : Attribute{};

  if (auto gather = dyn_cast<triton::GatherOp>(op);
      gather && &operand != &gather.getIndicesMutable())
    return {};

  if (op->getNumResults() != 1)
    return {};
  auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!resultType || !resultType.getEncoding())
    return {};
  return inferSrcEncoding(op, resultType.getEncoding());
}

void insertRequiredLayoutConversions(ModuleOp module) {
  // Keep the producer's layout and convert at each use that needs another one.
  module.walk([&](Operation *op) {
    Attribute commonEncoding = getReduceScanOperandEncoding(op);
    if (commonEncoding) {
      Attribute resultEncoding = inferDstEncoding(op, commonEncoding);
      OpBuilder builder(op);
      builder.setInsertionPointAfter(op);
      for (OpResult result : op->getResults()) {
        auto type = dyn_cast<RankedTensorType>(result.getType());
        if (!type || type.getEncoding() == resultEncoding)
          continue;
        result.setType(type.cloneWithEncoding(resultEncoding));
        // Preserve independently inferred uses and explicit output anchors.
        if (type.getEncoding()) {
          auto convert =
              builder.create<ttg::ConvertLayoutOp>(op->getLoc(), type, result);
          result.replaceAllUsesExcept(convert.getResult(), convert);
        }
      }
    } else {
      completeResultEncoding(op);
      commonEncoding = getMemoryOperandEncoding(op);
    }
    OpBuilder builder(op);
    for (OpOperand &operand : op->getOpOperands()) {
      auto type = dyn_cast<RankedTensorType>(operand.get().getType());
      if (!type)
        continue;
      Attribute requiredEncoding =
          commonEncoding ? commonEncoding : getRequiredOperandEncoding(operand);
      if (!requiredEncoding || type.getEncoding() == requiredEncoding)
        continue;
      auto targetType = type.cloneWithEncoding(requiredEncoding);
      auto convert = builder.create<ttg::ConvertLayoutOp>(
          op->getLoc(), targetType, operand.get());
      operand.set(convert.getResult());
    }
  });
}

// Boundary conversions can consume values that have no encoding in TTIR yet.
struct LayoutConversionPattern : OpConversionPattern<ttg::ConvertLayoutOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ttg::ConvertLayoutOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto attrs = op->getAttrs();
    auto converted = rewriter.replaceOpWithNewOp<ttg::ConvertLayoutOp>(
        op, getTypeConverter()->convertType(op.getType()), adaptor.getSrc());
    converted->setAttrs(attrs);
    return success();
  }
};

} // namespace

void populateCommonIRTensorPatternsAndLegality(TypeConverter &typeConverter,
                                               RewritePatternSet &patterns,
                                               ConversionTarget &target) {
  tile::populateSetLayoutToTritonGPUPatterns(typeConverter, patterns, target);
  patterns.add<LayoutConversionPattern>(typeConverter, patterns.getContext());
  target.addDynamicallyLegalOp<ttg::ConvertLayoutOp>(
      [&typeConverter](Operation *op) { return typeConverter.isLegal(op); });
}

LogicalResult applyCommonIRLayoutHints(ModuleOp module) {
  bool hasHints = false;
  if (failed(validateLayoutHints(module, hasHints)))
    return failure();
  if (!hasHints)
    return success();

  auto convertLayout = [](OpBuilder &builder, Location loc, Value source,
                          RankedTensorType type) -> Value {
    return builder.create<ttg::ConvertLayoutOp>(loc, type, source).getResult();
  };
  const tile::LayoutHintCallbacks callbacks{inferSrcEncoding, inferDstEncoding,
                                            getTiedArgs, canPropagateTo,
                                            convertLayout};
  if (failed(tile::propagateLayoutHints(module, callbacks)))
    return failure();
  if (module.walk(validateHintedMmaDot).wasInterrupted())
    return failure();

  insertRequiredLayoutConversions(module);
  return success();
}

} // namespace mlir::triton::metax
