#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#ifdef __TLE__
#include "tle/dialect/include/IR/Dialect.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PriorityWorklist.h"
#endif
#include "triton/Conversion/TritonToTritonGPU/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"

namespace mlir::triton {
#define GEN_PASS_DEF_CONVERTTRITONTOTRITONGPU
#include "triton/Conversion/TritonToTritonGPU/Passes.h.inc"
} // namespace mlir::triton

namespace {

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

// pass named attrs (e.g., tt.contiguity) from Triton to Triton
static void addNamedAttrs(Operation *op, DictionaryAttr dictAttrs) {
  for (const NamedAttribute attr : dictAttrs.getValue())
    if (!op->hasAttr(attr.getName()))
      op->setAttr(attr.getName(), attr.getValue());
}

#ifdef __TLE__
struct TleEncodingInfo {
  Attribute encoding;
  bool mayVary = false;

  explicit operator bool() const { return bool(encoding); }
};

static bool tleEncodingsMayVary(Operation *op) {
  return isa<triton::JoinOp, triton::SplitOp, triton::ReshapeOp, triton::CatOp,
             triton::TransOp>(op);
}

static LogicalResult mergeTleEncodingInfo(TleEncodingInfo oldInfo,
                                          TleEncodingInfo newInfo,
                                          Operation *op,
                                          TleEncodingInfo &merged) {
  if (!oldInfo) {
    merged = newInfo;
    return success();
  }
  if (!newInfo) {
    merged = oldInfo;
    return success();
  }
  if (oldInfo.encoding == newInfo.encoding) {
    merged = oldInfo;
    merged.mayVary = oldInfo.mayVary && newInfo.mayVary;
    return success();
  }
  if (oldInfo.mayVary && !newInfo.mayVary) {
    merged = newInfo;
    return success();
  }
  if (!oldInfo.mayVary && newInfo.mayVary) {
    merged = oldInfo;
    return success();
  }
  if (oldInfo.mayVary && newInfo.mayVary) {
    merged = oldInfo;
    return success();
  }

  op->emitOpError("found conflicting TLE encoding hints for value:\n  ")
      << oldInfo.encoding << "\nand\n  " << newInfo.encoding;
  return failure();
}

static LogicalResult
updateTleEncoding(ArrayRef<Value> values, TleEncodingInfo info, FuncOp func,
                  llvm::MapVector<Value, TleEncodingInfo> &valueToEncoding,
                  llvm::PriorityWorklist<Value> &worklist) {
  for (Value value : values) {
    if (!isa<RankedTensorType>(value.getType()))
      continue;

    auto [it, inserted] = valueToEncoding.insert({value, info});
    if (!inserted) {
      Operation *defOp = value.getDefiningOp();
      Operation *diagOp = defOp ? defOp : func.getOperation();
      TleEncodingInfo merged;
      if (failed(mergeTleEncodingInfo(it->second, info, diagOp, merged)))
        return failure();
      if (merged.encoding == it->second.encoding &&
          merged.mayVary == it->second.mayVary)
        continue;
      it->second = merged;
    }
    worklist.insert(value);
  }
  return success();
}

static LogicalResult propagateTleEncodingHints(FuncOp func) {
  llvm::SmallVector<std::pair<Value, TleEncodingInfo>> seedEncodings;
  func.walk([&](tle::SetLayoutOp op) {
    seedEncodings.push_back(
        {op.getSrc(), TleEncodingInfo{op.getTargetEncoding(), true}});
    seedEncodings.push_back(
        {op.getResult(), TleEncodingInfo{op.getTargetEncoding(), false}});
  });
  if (seedEncodings.empty())
    return success();

  llvm::MapVector<Value, TleEncodingInfo> valueToEncoding;
  llvm::PriorityWorklist<Value> worklist;
  for (auto &[value, info] : seedEncodings) {
    if (failed(
            updateTleEncoding({value}, info, func, valueToEncoding, worklist)))
      return failure();
  }

  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    TleEncodingInfo info = valueToEncoding[value];
    assert(info && "worklist value must have an encoding");

    for (OpOperand &use : value.getUses()) {
      Operation *op = use.getOwner();
      if (auto raw = dyn_cast<tle::DSLRegionOp>(op)) {
        if (raw.getBody().empty()) {
          for (auto [i, idx] : llvm::enumerate(raw.getOutputOperandIndices())) {
            if (idx == use.getOperandNumber() &&
                failed(updateTleEncoding({raw.getResult(i)}, info, func,
                                         valueToEncoding, worklist)))
              return failure();
          }
        }
        continue;
      }
      if (isa<scf::ForOp, scf::WhileOp>(op)) {
        int offset = 3 * isa<scf::ForOp>(op);
        int tiedIndex = static_cast<int>(use.getOperandNumber()) - offset;
        if (tiedIndex < 0)
          continue;
        auto tiedArgs = getTiedArgs(op, tiedIndex);
        if (failed(updateTleEncoding(tiedArgs, info, func, valueToEncoding,
                                     worklist)))
          return failure();
        continue;
      }
      if (isa<scf::YieldOp, scf::ConditionOp>(op)) {
        Operation *parentOp = op->getParentOp();
        if (!isa_and_nonnull<scf::ForOp, scf::WhileOp, scf::IfOp>(parentOp))
          continue;
        int offset = isa<scf::ConditionOp>(op);
        int tiedIndex = static_cast<int>(use.getOperandNumber()) - offset;
        if (tiedIndex < 0)
          continue;
        auto tiedArgs = getTiedArgs(parentOp, tiedIndex);
        if (failed(updateTleEncoding(tiedArgs, info, func, valueToEncoding,
                                     worklist)))
          return failure();
        continue;
      }
      if (auto dot = dyn_cast<triton::DotOpInterface>(op)) {
        // A/B use dot-operand encodings, while C and D use the parent MMA
        // encoding. Only C and D are layout-equivalent across a dot.
        if (use.getOperandNumber() == 2 &&
            failed(updateTleEncoding({dot.getD()}, info, func, valueToEncoding,
                                     worklist)))
          return failure();
        continue;
      }
      if (isa<tle::SetLayoutOp>(op))
        continue;

      if (isa<tle::LocalPointersOp>(op)) {
        if (failed(
                updateTleEncoding(llvm::to_vector_of<Value>(op->getResults()),
                                  info, func, valueToEncoding, worklist)))
          return failure();
        continue;
      }

      Attribute dstEncoding = inferDstEncoding(op, info.encoding);
      if (!dstEncoding)
        continue;
      TleEncodingInfo dstInfo{dstEncoding,
                              info.mayVary || tleEncodingsMayVary(op)};
      if (failed(updateTleEncoding(llvm::to_vector_of<Value>(op->getResults()),
                                   dstInfo, func, valueToEncoding, worklist)))
        return failure();
    }

    if (auto opResult = dyn_cast<OpResult>(value)) {
      Operation *definingOp = opResult.getOwner();
      if (auto raw = dyn_cast<tle::DSLRegionOp>(definingOp)) {
        if (raw.getBody().empty()) {
          unsigned idx =
              raw.getOutputOperandIndices()[opResult.getResultNumber()];
          if (failed(updateTleEncoding({raw.getOperand(idx)}, info, func,
                                       valueToEncoding, worklist)))
            return failure();
        }
      } else if (isa<scf::ForOp, scf::WhileOp, scf::IfOp>(definingOp)) {
        auto tiedArgs = getTiedArgs(definingOp, opResult.getResultNumber());
        if (failed(updateTleEncoding(tiedArgs, info, func, valueToEncoding,
                                     worklist)))
          return failure();
      } else if (isa<triton::DotOpInterface>(definingOp)) {
        if (failed(updateTleEncoding({definingOp->getOperand(2)}, info, func,
                                     valueToEncoding, worklist)))
          return failure();
      } else if (auto localPointers =
                     dyn_cast<tle::LocalPointersOp>(definingOp)) {
        llvm::SmallVector<Value> tensorIndices;
        for (Value index : localPointers.getIndices())
          if (isa<RankedTensorType>(index.getType()))
            tensorIndices.push_back(index);
        if (failed(updateTleEncoding(tensorIndices, info, func, valueToEncoding,
                                     worklist)))
          return failure();
      } else if (!isa<tle::SetLayoutOp>(definingOp)) {
        Attribute srcEncoding = inferSrcEncoding(definingOp, info.encoding);
        if (srcEncoding) {
          TleEncodingInfo srcInfo{
              srcEncoding, info.mayVary || tleEncodingsMayVary(definingOp)};
          llvm::SmallVector<Value> tensorOperands;
          for (Value operand : definingOp->getOperands())
            if (isa<RankedTensorType>(operand.getType()))
              tensorOperands.push_back(operand);
          if (failed(updateTleEncoding(tensorOperands, srcInfo, func,
                                       valueToEncoding, worklist)))
            return failure();
        }
      }
    } else if (auto blockArg = dyn_cast<BlockArgument>(value)) {
      Operation *parentOp = blockArg.getOwner()->getParentOp();
      if (isa<scf::ForOp, scf::WhileOp>(parentOp)) {
        int offset = isa<scf::ForOp>(parentOp);
        int tiedIndex = static_cast<int>(blockArg.getArgNumber()) - offset;
        if (tiedIndex < 0)
          continue;
        auto tiedArgs = getTiedArgs(parentOp, tiedIndex);
        if (failed(updateTleEncoding(tiedArgs, info, func, valueToEncoding,
                                     worklist)))
          return failure();
      }
    }
  }

  for (auto &[value, info] : valueToEncoding) {
    auto existingTy = cast<RankedTensorType>(value.getType());
    if (existingTy.getEncoding() != info.encoding) {
      auto newTy = existingTy.cloneWithEncoding(info.encoding);
      value.setType(newTy);

      if (auto opResult = dyn_cast<OpResult>(value)) {
        if (auto constant = dyn_cast<arith::ConstantOp>(opResult.getOwner())) {
          if (auto elements =
                  dyn_cast<DenseElementsAttr>(constant.getValueAttr()))
            constant.setValueAttr(elements.reshape(newTy));
        }
      }
    }

    if (auto opResult = dyn_cast<OpResult>(value))
      setTleExplicitResultEncoding(opResult, info.encoding);
  }

  WalkResult memoryWalk = func.walk([&](Operation *op) {
    if (!getMemAccessPtr(op))
      return WalkResult::advance();

    Attribute explicitEncoding;
    if (failed(inferTleExplicitMemoryEncoding(op, explicitEncoding)))
      return WalkResult::interrupt();

    if (explicitEncoding)
      setTleExplicitMemoryEncoding(op, explicitEncoding);
    return WalkResult::advance();
  });
  if (memoryWalk.wasInterrupted())
    return failure();

  return success();
}

static LogicalResult applyTleEncodingHints(ModuleOp mod) {
  for (FuncOp func : mod.getOps<FuncOp>())
    if (failed(propagateTleEncodingHints(func)))
      return failure();
  return success();
}
#endif

template <class Op> struct GenericOpPattern : public OpConversionPattern<Op> {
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

class ArithConstantPattern : public OpConversionPattern<arith::ConstantOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type retType = getTypeConverter()->convertType(op.getType());
    auto retShapedType = cast<ShapedType>(retType);
    auto value = dyn_cast<DenseElementsAttr>(adaptor.getValue());
    if (isa<RankedTensorType>(retShapedType)) {
      assert(value && "expected a dense elements attribute");
      // This is a hack. We just want to add encoding.
      value = value.reshape(retShapedType);
    }
    addNamedAttrs(rewriter.replaceOpWithNewOp<arith::ConstantOp>(
                      op, retShapedType, value),
                  adaptor.getAttributes());
    return success();
  }
};

void populateArithPatternsAndLegality(TritonGPUTypeConverter &typeConverter,
                                      RewritePatternSet &patterns,
                                      TritonGPUConversionTarget &target) {
  // --------------
  // Add legality and rewrite pattern rules for operations
  // from the Arith dialect. The basic premise is that
  // Arith operations require both inputs to have the same
  // non-null encoding
  // --------------
  MLIRContext *context = patterns.getContext();
  // TODO: there's probably a better way to avoid adding all ops one-by-one
  patterns.add<
      ArithConstantPattern, GenericOpPattern<arith::AddIOp>,
      GenericOpPattern<arith::SubIOp>, GenericOpPattern<arith::MulIOp>,
      GenericOpPattern<arith::DivUIOp>, GenericOpPattern<arith::DivSIOp>,
      GenericOpPattern<arith::CeilDivUIOp>,
      GenericOpPattern<arith::CeilDivSIOp>,
      GenericOpPattern<arith::FloorDivSIOp>, GenericOpPattern<arith::RemUIOp>,
      GenericOpPattern<arith::RemSIOp>, GenericOpPattern<arith::AndIOp>,
      GenericOpPattern<arith::OrIOp>, GenericOpPattern<arith::XOrIOp>,
      GenericOpPattern<arith::ShLIOp>, GenericOpPattern<arith::ShRUIOp>,
      GenericOpPattern<arith::ShRSIOp>, // NegFOp
      // Floating point
      GenericOpPattern<arith::AddFOp>, GenericOpPattern<arith::SubFOp>,
      // MaxMin
      GenericOpPattern<arith::MaximumFOp>, GenericOpPattern<arith::MaxNumFOp>,
      GenericOpPattern<arith::MaxSIOp>, GenericOpPattern<arith::MaxUIOp>,
      GenericOpPattern<arith::MinimumFOp>, GenericOpPattern<arith::MinNumFOp>,
      GenericOpPattern<arith::MinSIOp>, GenericOpPattern<arith::MinUIOp>,
      // Floating point
      GenericOpPattern<arith::MulFOp>, GenericOpPattern<arith::DivFOp>,
      GenericOpPattern<arith::RemFOp>,
      // Cmp
      GenericOpPattern<arith::CmpIOp>, GenericOpPattern<arith::CmpFOp>,
      // Select
      GenericOpPattern<arith::SelectOp>,
      // Cast Ops
      GenericOpPattern<arith::TruncIOp>, GenericOpPattern<arith::TruncFOp>,
      GenericOpPattern<arith::ExtUIOp>, GenericOpPattern<arith::ExtSIOp>,
      GenericOpPattern<arith::ExtFOp>, GenericOpPattern<arith::SIToFPOp>,
      GenericOpPattern<arith::FPToSIOp>, GenericOpPattern<arith::FPToUIOp>,
      GenericOpPattern<arith::UIToFPOp>>(typeConverter, context);
}

void populateMathPatternsAndLegality(TritonGPUTypeConverter &typeConverter,
                                     RewritePatternSet &patterns,
                                     TritonGPUConversionTarget &target) {
  MLIRContext *context = patterns.getContext();
  // Rewrite rule
  patterns.add<GenericOpPattern<math::ExpOp>, GenericOpPattern<math::Exp2Op>,
               GenericOpPattern<math::FloorOp>, GenericOpPattern<math::CeilOp>,
               GenericOpPattern<math::CosOp>, GenericOpPattern<math::SinOp>,
               GenericOpPattern<math::LogOp>, GenericOpPattern<math::Log2Op>,
               GenericOpPattern<math::ErfOp>, GenericOpPattern<math::AbsFOp>,
               GenericOpPattern<math::AbsIOp>, GenericOpPattern<math::SqrtOp>,
               GenericOpPattern<math::RsqrtOp>, GenericOpPattern<math::FmaOp>>(
      typeConverter, context);
}

//
// Triton patterns
//
struct TritonExpandDimsPattern
    : public OpConversionPattern<triton::ExpandDimsOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ExpandDimsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Type retType = op.getType());
    RankedTensorType argType =
        cast<RankedTensorType>(adaptor.getSrc().getType());
    Attribute _argEncoding = argType.getEncoding();
    if (!_argEncoding)
      return failure();
    auto argEncoding = cast<triton::gpu::BlockedEncodingAttr>(_argEncoding);
    // return shape
    auto retShape = argType.getShape().vec();
    retShape.insert(retShape.begin() + op.getAxis(), 1);
    auto newRank = retShape.size();
    // return encoding
    auto retSizePerThread = llvm::to_vector(argEncoding.getSizePerThread());
    retSizePerThread.insert(retSizePerThread.begin() + op.getAxis(), 1);
    auto retThreadsPerWarp = to_vector(argEncoding.getThreadsPerWarp());
    retThreadsPerWarp.insert(retThreadsPerWarp.begin() + op.getAxis(), 1);
    auto retWarpsPerCTA = to_vector(argEncoding.getWarpsPerCTA());
    retWarpsPerCTA.insert(retWarpsPerCTA.begin() + op.getAxis(), 1);
    SmallVector<unsigned, 4> retOrder(retShape.size());
    std::iota(retOrder.begin(), retOrder.end(), 0);

    auto ctaLl = argEncoding.getCTALayout().getLinearLayout();
    auto kBlock = *ctaLl.getInDimNames().begin();
    auto *ctx = kBlock.getContext();
    auto newDim = standardOutDimNames(ctx, newRank)[newRank - 1];
    ctaLl *= LinearLayout::identity1D(1, kBlock, newDim);
    // Move last dim to op.getAxis(). nb is this a std::rotate?
    auto newOrder = to_vector(llvm::seq<int32_t>(newRank));
    for (int i = newRank - 1; i >= op.getAxis() + 1; --i) {
      std::swap(newOrder[i], newOrder[i - 1]);
    }
    ctaLl = transposeLinearLayout(ctaLl, newOrder);
    auto retCTALayout = CTAEncodingAttr::get(ctx, std::move(ctaLl));
    triton::gpu::BlockedEncodingAttr retEncoding =
        triton::gpu::BlockedEncodingAttr::get(getContext(), retSizePerThread,
                                              retThreadsPerWarp, retWarpsPerCTA,
                                              retOrder, retCTALayout);
    // convert operand to slice of return type
    Attribute newArgEncoding = triton::gpu::SliceEncodingAttr::get(
        getContext(), op.getAxis(), retEncoding);
    RankedTensorType newArgType = argType.cloneWithEncoding(newArgEncoding);
    // construct new op
    auto newSrc = triton::gpu::ConvertLayoutOp::create(
        rewriter, op.getLoc(), newArgType, adaptor.getSrc());
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::ExpandDimsOp>(
                      op, newSrc, adaptor.getAxis()),
                  adaptor.getAttributes());
    return success();
  }

private:
  template <typename T>
  SmallVector<T> insertOne(ArrayRef<T> vec, unsigned axis) const {
    SmallVector<T> res(vec.begin(), vec.end());
    res.insert(res.begin() + axis, 1);
    return res;
  }

  // Example:    order = [   0, 2, 1, 3], dim = 2
  //          resOrder = [2, 0, 3, 1, 4]
  SmallVector<unsigned> insertOrder(ArrayRef<unsigned> order,
                                    unsigned axis) const {
    SmallVector<unsigned> resOrder(order.begin(), order.end());
    for (unsigned i = 0; i < resOrder.size(); ++i)
      if (resOrder[i] >= axis)
        ++resOrder[i];
    resOrder.insert(resOrder.begin(), axis);
    return resOrder;
  }
};

struct TritonDotPattern : public OpConversionPattern<triton::DotOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    RankedTensorType origType = op.getType();
    auto origShape = origType.getShape();
    auto typeConverter = getTypeConverter<TritonGPUTypeConverter>();
    int numWarps = typeConverter->getNumWarps();
    int threadsPerWarp = typeConverter->getThreadsPerWarp();
    int numCTAs = typeConverter->getNumCTAs();
    auto rank = origShape.size();
    SmallVector<unsigned> retSizePerThread(rank, 1);
    auto numElements = product<int64_t>(origShape);
    if (numElements / (numWarps * threadsPerWarp) >= 4) {
      retSizePerThread[rank - 1] = 2;
      retSizePerThread[rank - 2] = 2;
    }
    if (numElements / (numWarps * threadsPerWarp) >= 16) {
      retSizePerThread[rank - 1] = 4;
      retSizePerThread[rank - 2] = 4;
    }
    retSizePerThread[rank - 1] = std::min(
        retSizePerThread[rank - 1], static_cast<unsigned>(origShape[rank - 1]));
    retSizePerThread[rank - 2] = std::min(
        retSizePerThread[rank - 2], static_cast<unsigned>(origShape[rank - 2]));

    SmallVector<unsigned> retOrder(rank);
    for (unsigned i = 0; i < rank; ++i)
      retOrder[i] = rank - 1 - i;
    Attribute dEncoding = triton::gpu::BlockedEncodingAttr::get(
        getContext(), origShape, retSizePerThread, retOrder, numWarps,
        threadsPerWarp, numCTAs);
    RankedTensorType retType = origType.cloneWithEncoding(dEncoding);
    // a & b must be of smem layout
    auto aType = cast<RankedTensorType>(adaptor.getA().getType());
    auto bType = cast<RankedTensorType>(adaptor.getB().getType());
    Type aEltType = aType.getElementType();
    Type bEltType = bType.getElementType();
    Attribute aEncoding = aType.getEncoding();
    Attribute bEncoding = bType.getEncoding();
    if (!aEncoding || !bEncoding)
      return failure();
    Value a = adaptor.getA();
    Value b = adaptor.getB();
    Value c = adaptor.getC();
    if (!mlir::isa<triton::gpu::DotOperandEncodingAttr>(aEncoding)) {
      Attribute encoding = triton::gpu::DotOperandEncodingAttr::get(
          getContext(), 0, dEncoding, aEltType);
      auto dstType = aType.cloneWithEncoding(encoding);
      a = triton::gpu::ConvertLayoutOp::create(rewriter, a.getLoc(), dstType,
                                               a);
    }
    if (!mlir::isa<triton::gpu::DotOperandEncodingAttr>(bEncoding)) {
      Attribute encoding = triton::gpu::DotOperandEncodingAttr::get(
          getContext(), 1, dEncoding, bEltType);
      auto dstType = bType.cloneWithEncoding(encoding);
      b = triton::gpu::ConvertLayoutOp::create(rewriter, b.getLoc(), dstType,
                                               b);
    }
    c = triton::gpu::ConvertLayoutOp::create(rewriter, c.getLoc(), retType, c);

    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::DotOp>(
                      op, retType, a, b, c, adaptor.getInputPrecision(),
                      adaptor.getMaxNumImpreciseAcc()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonCatPattern : public OpConversionPattern<triton::CatOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::CatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The cat op satisfy two conditions:
    // 1. output.numel = lhs.numel + rhs.numel
    // 2. output.total_elems_per_thread =
    // next_power_of_2(lhs.total_elems_per_thread + rhs.total_elems_per_thread)
    // For now, this behaves like generic, but this
    // will evolve when we add support for `can_reorder=False`.
    auto retType = cast<RankedTensorType>(
        this->getTypeConverter()->convertType(op.getType()));
    auto retEncoding =
        cast<triton::gpu::BlockedEncodingAttr>(retType.getEncoding());
    auto lhsType = adaptor.getLhs().getType();
    auto rhsType = adaptor.getRhs().getType();
    auto lhsTotalElemsPerThread = triton::gpu::getTotalElemsPerThread(lhsType);
    auto rhsTotalElemsPerThread = triton::gpu::getTotalElemsPerThread(rhsType);
    auto retTotalElemsPerThread = triton::gpu::getTotalElemsPerThread(retType);
    auto retShape = retType.getShape();
    auto retOrder = retEncoding.getOrder();
    auto retThreadsPerWarp = retEncoding.getThreadsPerWarp();
    auto retWarpsPerCTA = retEncoding.getWarpsPerCTA();
    // Get new retSizePerThread if ret elems per thread is not enough.
    // We have to round it up to the next power of 2 due to triton's tensor size
    // constraint.
    auto newRetTotalElemsPerThread =
        nextPowOf2(lhsTotalElemsPerThread + rhsTotalElemsPerThread);
    auto newRetSizePerThread = llvm::to_vector(retEncoding.getSizePerThread());
    newRetSizePerThread[retOrder[0]] *=
        newRetTotalElemsPerThread / retTotalElemsPerThread;
    triton::gpu::BlockedEncodingAttr newRetEncoding =
        triton::gpu::BlockedEncodingAttr::get(
            getContext(), newRetSizePerThread, retThreadsPerWarp,
            retWarpsPerCTA, retOrder, retEncoding.getCTALayout());
    auto newRetType = retType.cloneWithEncoding(newRetEncoding);
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::CatOp>(
                      op, newRetType, adaptor.getOperands()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonJoinOpPattern : public OpConversionPattern<triton::JoinOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(JoinOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
    // Simply rely on type inference for this op.  (Notably, GenericOpPattern
    // does not do this, instead it assigns the default layout to the ins and
    // outs.)
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::JoinOp>(
                      op, adaptor.getLhs(), adaptor.getRhs()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonSplitOpPattern : public OpConversionPattern<triton::SplitOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(SplitOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
    auto src = adaptor.getSrc();
    auto srcTy = cast<RankedTensorType>(src.getType());
    auto srcEnc = dyn_cast<BlockedEncodingAttr>(srcTy.getEncoding());
    int rank = srcEnc.getOrder().size();
    auto typeConverter = getTypeConverter<TritonGPUTypeConverter>();

    // The operand to split must have:
    //  - a blocked layout, with
    //  - sizePerThread = 2 in the last dimension,
    //  - threadsPerWarp, warpsPerCTA, and CTAsPerCGA = 1 in the last dim, and
    //  - the last dimension minor.
    // If that's not the case, add a convert before the split.
    if (!srcEnc || srcEnc.getSizePerThread().back() != 2 ||
        srcEnc.getOrder().front() != rank - 1) {
      // If we take the default encoding for the op's result (i.e. post-split)
      // and add 1 to the end of each dim, that gives us what we want.  Other
      // than making a legal src encoding, our choice of layout doesn't matter;
      // it'll get fixed by RemoveLayoutConversions.
      auto defaultEnc = getDefaultBlockedEncoding(
          getContext(),
          cast<RankedTensorType>(op.getResult(0).getType()).getShape(),
          typeConverter->getNumWarps(), typeConverter->getThreadsPerWarp(),
          typeConverter->getNumCTAs());

      auto append = [&](ArrayRef<unsigned> vals, unsigned val) {
        SmallVector<unsigned> res(vals);
        res.push_back(val);
        return res;
      };
      auto prepend = [&](ArrayRef<unsigned> vals, unsigned val) {
        SmallVector<unsigned> res;
        res.push_back(val);
        res.append(vals.begin(), vals.end());
        return res;
      };

      auto layout = defaultEnc.getCTALayout().getLinearLayout();
      auto kBlock = StringAttr::get(getContext(), "block");
      auto newDim = standardOutDimNames(getContext(), rank)[rank - 1];
      layout *= LinearLayout::identity1D(1, kBlock, newDim);
      srcEnc = BlockedEncodingAttr::get(
          getContext(), append(defaultEnc.getSizePerThread(), 2),
          append(defaultEnc.getThreadsPerWarp(), 1),
          append(defaultEnc.getWarpsPerCTA(), 1),
          prepend(defaultEnc.getOrder(), rank - 1),
          CTAEncodingAttr::get(getContext(), layout));
      srcTy = srcTy.cloneWithEncoding(srcEnc);
      src = ConvertLayoutOp::create(rewriter, op.getLoc(), srcTy, src);
    }

    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::SplitOp>(op, src),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonTransPattern : public OpConversionPattern<TransOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(TransOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value src = adaptor.getSrc();
    auto srcTy = cast<RankedTensorType>(src.getType());
    auto srcEnc = srcTy.getEncoding();
    if (!srcEnc)
      return failure();
    addNamedAttrs(rewriter.replaceOpWithNewOp<TransOp>(op, src, op.getOrder()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonBroadcastPattern
    : public OpConversionPattern<triton::BroadcastOp> {
  using OpConversionPattern::OpConversionPattern;

  // This creates a tensor with the new shape but the argument's layout
  LogicalResult
  matchAndRewrite(BroadcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = cast<RankedTensorType>(adaptor.getSrc().getType());
    auto srcEncoding = srcType.getEncoding();
    if (!srcEncoding)
      return failure();
    Type retType = op.getType().cloneWithEncoding(srcEncoding);
    // Type retType = this->getTypeConverter()->convertType(op.getType());
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::BroadcastOp>(
                      op, retType, adaptor.getOperands()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonReducePattern : public OpConversionPattern<triton::ReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newReduce = triton::ReduceOp::create(
        rewriter, op.getLoc(), adaptor.getOperands(), adaptor.getAxis());
    addNamedAttrs(newReduce, adaptor.getAttributes());

    auto &newCombineOp = newReduce.getCombineOp();
    rewriter.cloneRegionBefore(op.getCombineOp(), newCombineOp,
                               newCombineOp.end());
    rewriter.replaceOp(op, newReduce.getResult());
    return success();
  }
};

struct TritonScanPattern : public OpConversionPattern<triton::ScanOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ScanOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newScan =
        triton::ScanOp::create(rewriter, op.getLoc(), adaptor.getOperands(),
                               adaptor.getAxis(), op.getReverse());
    addNamedAttrs(newScan, adaptor.getAttributes());

    auto &newCombineOp = newScan.getCombineOp();
    rewriter.cloneRegionBefore(op.getCombineOp(), newCombineOp,
                               newCombineOp.end());
    rewriter.replaceOp(op, newScan.getResult());
    return success();
  }
};

struct TritonMapElementwisePattern
    : public OpConversionPattern<triton::MapElementwiseOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::MapElementwiseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto converter = getTypeConverter();
    SmallVector<Type> resultTys;
    auto err = converter->convertTypes(op.getResults().getType(), resultTys);
    if (failed(err)) {
      return err;
    }

    auto newMapOp = triton::MapElementwiseOp::create(
        rewriter, op.getLoc(), resultTys, adaptor.getOperands(), op.getPack());
    addNamedAttrs(newMapOp, adaptor.getAttributes());

    auto &newScalarOp = newMapOp.getScalarOp();
    rewriter.cloneRegionBefore(op.getScalarOp(), newScalarOp,
                               newScalarOp.end());
    rewriter.replaceOp(op, newMapOp.getResult());
    return success();
  }
};

class TritonFuncOpPattern : public OpConversionPattern<triton::FuncOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto converter = getTypeConverter();
    TypeConverter::SignatureConversion result(op.getNumArguments());
    auto newOp = rewriter.replaceOpWithNewOp<triton::FuncOp>(
        op, op.getName(), op.getFunctionType());
    addNamedAttrs(newOp, adaptor.getAttributes());
    rewriter.inlineRegionBefore(op.getBody(), newOp.getBody(),
                                newOp.getBody().end());
    // Convert just the entry block. The remaining unstructured control flow is
    // converted by br patterns.
    if (!newOp.getBody().empty())
      rewriter.applySignatureConversion(&newOp.getBody().front(), result,
                                        converter);
    return success();
  }
};

class TritonCallOpPattern : public OpConversionPattern<triton::CallOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newOp = rewriter.replaceOpWithNewOp<triton::CallOp>(
        op, op.getCallee(), op.getResultTypes(), adaptor.getOperands());
    addNamedAttrs(newOp, adaptor.getAttributes());
    return success();
  }
};

class TritonReturnOpPattern : public OpConversionPattern<ReturnOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ReturnOp op, ReturnOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<ReturnOp>(op, adaptor.getOperands());
    return success();
  }
};

void populateTritonPatterns(TritonGPUTypeConverter &typeConverter,
                            RewritePatternSet &patterns, unsigned numCTAs) {
  MLIRContext *context = patterns.getContext();
  patterns.insert< // TODO: view should have custom pattern that views the
                   // layout
      // clang-format off
      GenericOpPattern<triton::AdvanceOp>,
      GenericOpPattern<triton::MakeTensorPtrOp>,
      GenericOpPattern<triton::ReshapeOp>,
      GenericOpPattern<triton::BitcastOp>,
      GenericOpPattern<triton::FpToFpOp>,
      GenericOpPattern<triton::IntToPtrOp>,
      GenericOpPattern<triton::PtrToIntOp>,
      GenericOpPattern<triton::SplatOp>,
      GenericOpPattern<triton::UnsplatOp>,
      GenericOpPattern<triton::AddPtrOp>,
      TritonBroadcastPattern,
      TritonCatPattern,
      TritonJoinOpPattern,
      TritonSplitOpPattern,
      GenericOpPattern<triton::ClampFOp>,
      GenericOpPattern<triton::PreciseSqrtOp>,
      GenericOpPattern<triton::PreciseDivFOp>,
      GenericOpPattern<triton::MulhiUIOp>,
      GenericOpPattern<triton::ElementwiseInlineAsmOp>,
      TritonReducePattern,
      GenericOpPattern<triton::ReduceReturnOp>,
      TritonScanPattern,
      GenericOpPattern<triton::ScanReturnOp>,
      GenericOpPattern<triton::MakeRangeOp>,
#ifdef __TLE__
      GenericOpPattern<triton::gpu::LocalAllocOp>,
      GenericOpPattern<triton::gpu::LocalStoreOp>,
      GenericOpPattern<triton::gpu::LocalLoadOp>,
      GenericOpPattern<triton::gpu::AsyncCopyGlobalToLocalOp>,
#endif
      TritonExpandDimsPattern,
      TritonTransPattern,
      TritonDotPattern,
      TritonMapElementwisePattern,
      GatherScatterOpPattern<DescriptorGatherOp>,
      GatherScatterOpPattern<DescriptorScatterOp>,
      GenericOpPattern<triton::LoadOp>,
      GenericOpPattern<triton::StoreOp>,
      GenericOpPattern<triton::HistogramOp>,
      GenericOpPattern<triton::GatherOp>,
      GenericOpPattern<triton::ExternElementwiseOp>,
      GenericOpPattern<triton::PrintOp>,
      GenericOpPattern<triton::AssertOp>,
      GenericOpPattern<triton::AtomicCASOp>,
      GenericOpPattern<triton::AtomicRMWOp>,
      GenericOpPattern<triton::DescriptorLoadOp>,
      GenericOpPattern<triton::DescriptorStoreOp>,
      GenericOpPattern<triton::DescriptorReduceOp>,
      // this assumes the right layout will be set later for dot scaled.
      GenericOpPattern<triton::DotScaledOp>,
      GenericOpPattern<triton::CallOp>,
      GenericOpPattern<ReturnOp>,
      TritonFuncOpPattern
      // clang-format on
      >(typeConverter, context);
}
//
// SCF patterns
//
// This is borrowed from ConvertForOpTypes in
//    SCF/Transforms/StructuralTypeConversions.cpp
struct SCFForPattern : public OpConversionPattern<scf::ForOp> {
  using OpConversionPattern::OpConversionPattern;
  // Ref: ConvertForOpTypes
  LogicalResult
  matchAndRewrite(scf::ForOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newOp =
        cast<scf::ForOp>(rewriter.cloneWithoutRegions(*op.getOperation()));
    rewriter.inlineRegionBefore(op.getRegion(), newOp.getRegion(),
                                newOp.getRegion().end());

    // Now, update all the types.

    // Convert the types of block arguments within the given region. This
    // replaces each block with a new block containing the updated signature.
    // The entry block may have a special conversion if `entryConversion` is
    // provided. On success, the new entry block to the region is returned for
    // convenience. Otherwise, failure is returned.
    if (failed(rewriter.convertRegionTypes(&newOp.getRegion(),
                                           *getTypeConverter()))) {
      return rewriter.notifyMatchFailure(op, "could not convert body types");
    }
    // Change the clone to use the updated operands. We could have cloned with
    // a IRMapping, but this seems a bit more direct.
    newOp->setOperands(adaptor.getOperands());
    // Update the result types to the new converted types.
    SmallVector<Type> newResultTypes;
    for (Type type : op.getResultTypes()) {
      Type newType = typeConverter->convertType(type);
      if (!newType)
        return rewriter.notifyMatchFailure(op, "not a 1:1 type conversion");
      newResultTypes.push_back(newType);
    }
    for (auto t : llvm::zip(newOp.getResults(), newResultTypes))
      std::get<0>(t).setType(std::get<1>(t));

    rewriter.replaceOp(op, newOp.getResults());

    return success();
  }
};

// This is borrowed from ConvertFIfOpTypes in
//    SCF/Transforms/StructuralTypeConversions.cpp
class SCFIfPattern : public OpConversionPattern<scf::IfOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(scf::IfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // TODO: Generalize this to any type conversion, not just 1:1.
    //
    // We need to implement something more sophisticated here that tracks which
    // types convert to which other types and does the appropriate
    // materialization logic.
    // For example, it's possible that one result type converts to 0 types and
    // another to 2 types, so newResultTypes would at least be the right size to
    // not crash in the llvm::zip call below, but then we would set the the
    // wrong type on the SSA values! These edge cases are also why we cannot
    // safely use the TypeConverter::convertTypes helper here.
    SmallVector<Type> newResultTypes;
    for (auto type : op.getResultTypes()) {
      Type newType = typeConverter->convertType(type);
      if (!newType)
        return rewriter.notifyMatchFailure(op, "not a 1:1 type conversion");
      newResultTypes.push_back(newType);
    }

    // See comments in the ForOp pattern for why we clone without regions and
    // then inline.
    scf::IfOp newOp =
        cast<scf::IfOp>(rewriter.cloneWithoutRegions(*op.getOperation()));
    rewriter.inlineRegionBefore(op.getThenRegion(), newOp.getThenRegion(),
                                newOp.getThenRegion().end());
    rewriter.inlineRegionBefore(op.getElseRegion(), newOp.getElseRegion(),
                                newOp.getElseRegion().end());

    // Update the operands and types.
    newOp->setOperands(adaptor.getOperands());
    for (auto t : llvm::zip(newOp.getResults(), newResultTypes))
      std::get<0>(t).setType(std::get<1>(t));
    rewriter.replaceOp(op, newOp.getResults());
    return success();
  }
};

// This is borrowed from ConvertFIfOpTypes in
//    SCF/Transforms/StructuralTypeConversions.cpp
class SCFWhilePattern : public OpConversionPattern<scf::WhileOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::WhileOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *converter = getTypeConverter();
    assert(converter);
    SmallVector<Type> newResultTypes;
    if (failed(converter->convertTypes(op.getResultTypes(), newResultTypes)))
      return failure();

    auto newOp = scf::WhileOp::create(rewriter, op.getLoc(), newResultTypes,
                                      adaptor.getOperands());
    for (auto i : {0u, 1u}) {
      auto &dstRegion = newOp.getRegion(i);
      rewriter.inlineRegionBefore(op.getRegion(i), dstRegion, dstRegion.end());
      if (failed(rewriter.convertRegionTypes(&dstRegion, *converter)))
        return rewriter.notifyMatchFailure(op, "could not convert body types");
    }
    rewriter.replaceOp(op, newOp.getResults());
    return success();
  }
};

class SCFConditionPattern : public OpConversionPattern<scf::ConditionOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(scf::ConditionOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.modifyOpInPlace(op,
                             [&]() { op->setOperands(adaptor.getOperands()); });
    return success();
  }
};

void populateSCFPatterns(TritonGPUTypeConverter &typeConverter,
                         RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<GenericOpPattern<scf::YieldOp>, SCFForPattern, SCFIfPattern,
               SCFWhilePattern, SCFConditionPattern>(typeConverter, context);
}

// CF

class CFBranchPattern : public OpConversionPattern<cf::BranchOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cf::BranchOp op, cf::BranchOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto converter = getTypeConverter();
    auto newOp = rewriter.replaceOpWithNewOp<cf::BranchOp>(
        op, op.getSuccessor(), adaptor.getOperands());
    if (failed(rewriter.convertRegionTypes(newOp.getSuccessor()->getParent(),
                                           *converter)))
      return failure();
    return success();
  }
};

class CFCondBranchPattern : public OpConversionPattern<cf::CondBranchOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cf::CondBranchOp op, cf::CondBranchOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto converter = getTypeConverter();
    auto newOp = rewriter.replaceOpWithNewOp<cf::CondBranchOp>(
        op, adaptor.getCondition(), op.getTrueDest(),
        adaptor.getTrueDestOperands(), op.getFalseDest(),
        adaptor.getFalseDestOperands());
    addNamedAttrs(newOp, adaptor.getAttributes());

    if (failed(rewriter.convertRegionTypes(newOp.getTrueDest()->getParent(),
                                           *converter)))
      return failure();
    if (failed(rewriter.convertRegionTypes(newOp.getFalseDest()->getParent(),
                                           *converter)))
      return failure();
    return success();
  }
};

void populateCFPatterns(TritonGPUTypeConverter &typeConverter,
                        RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<CFCondBranchPattern, CFBranchPattern>(typeConverter, context);
}

#ifdef __TLE__
class TleDSLRegionOpPattern : public OpConversionPattern<tle::DSLRegionOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tle::DSLRegionOp op, tle::DSLRegionOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newOp = rewriter.cloneWithoutRegions<tle::DSLRegionOp>(op);
    if (op.getBody().empty()) {
      newOp->setOperands(adaptor.getOperands());
      for (auto [i, idx] : llvm::enumerate(op.getOutputOperandIndices()))
        newOp.getResult(i).setType(adaptor.getOperands()[idx].getType());
    } else {
      Region &body = op.getBody(), &newBody = newOp.getBody();
      rewriter.inlineRegionBefore(body, newBody, newBody.end());

      if (failed(rewriter.convertRegionTypes(&newBody, *getTypeConverter()))) {
        return rewriter.notifyMatchFailure(op, "could not convert body types");
      }
      newOp->setOperands(adaptor.getOperands());
      for (OpResult result : newOp->getResults()) {
        result.setType(getTypeConverter()->convertType(result.getType()));
      }
    }
    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};

class TleExtractTileOpPattern : public OpConversionPattern<tle::ExtractTileOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tle::ExtractTileOp op, tle::ExtractTileOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto srcType = dyn_cast<RankedTensorType>(adaptor.getSrc().getType());
    if (!srcType) {
      return op.emitError("source must be a ranked tensor");
    }
    auto srcEnc = srcType.getEncoding();
    if (!srcEnc) {
      return op.emitError("source tensor must have encoding attribute");
    }

    Type retType = op.getType().cloneWithEncoding(srcEnc);

    auto newOp = rewriter.replaceOpWithNewOp<tle::ExtractTileOp>(
        op, retType, adaptor.getSrc(), adaptor.getIndex());

    if (auto tileShapeAttr = op->getAttr("tile_shape"))
      newOp->setAttr("tile_shape", tileShapeAttr);

    addNamedAttrs(newOp, adaptor.getAttributes());

    return success();
  }
};

// insert_tile op pattern
class TleInsertTileOpPattern : public OpConversionPattern<tle::InsertTileOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tle::InsertTileOp op, tle::InsertTileOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto srcType = dyn_cast<RankedTensorType>(adaptor.getSrc().getType());
    if (!srcType) {
      return op.emitError("source must be a ranked tensor");
    }

    auto srcEnc = srcType.getEncoding();
    if (!srcEnc) {
      return op.emitError("source tensor must have encoding attribute");
    }

    auto tileType = dyn_cast<RankedTensorType>(adaptor.getTile().getType());
    if (!tileType) {
      return op.emitError("tile must be a ranked tensor");
    }

    auto tileEnc = tileType.getEncoding();
    if (!tileEnc) {
      return op.emitError("tile tensor must have encoding attribute");
    }

    Type retType = op.getType().cloneWithEncoding(srcEnc);

    auto newOp = rewriter.replaceOpWithNewOp<tle::InsertTileOp>(
        op, retType, adaptor.getSrc(), adaptor.getTile(), adaptor.getIndex());

    addNamedAttrs(newOp, adaptor.getAttributes());

    return success();
  }
};

class TleSetLayoutOpPattern : public OpConversionPattern<tle::SetLayoutOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tle::SetLayoutOp op, tle::SetLayoutOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type convertedType = getTypeConverter()->convertType(op.getResult());
    auto resultType = dyn_cast<RankedTensorType>(convertedType);
    if (!resultType)
      return rewriter.notifyMatchFailure(op, "expected ranked tensor result");

    Value src = adaptor.getSrc();
    // A block argument cannot carry a result-level explicit encoding marker.
    // Keep a conversion boundary in that case even when the converted type
    // already matches the requested layout.
    if (src.getType() == resultType && !isa<BlockArgument>(src)) {
      if (auto srcResult = dyn_cast<OpResult>(src))
        setTleExplicitResultEncoding(srcResult, op.getTargetEncoding());
      rewriter.replaceOp(op, src);
      return success();
    }

    auto convert = rewriter.replaceOpWithNewOp<triton::gpu::ConvertLayoutOp>(
        op, resultType, src);
    convert->setAttr(getTleExplicitEncodingAttrName(0), op.getTargetEncoding());
    return success();
  }
};

// flagtree tle raw
void populateTleRawPatterns(TritonGPUTypeConverter &typeConverter,
                            RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<
      TleDSLRegionOpPattern, TleExtractTileOpPattern, TleInsertTileOpPattern,
      TleSetLayoutOpPattern, GenericOpPattern<tle::LocalPointersOp>,
      GenericOpPattern<tle::RemotePointersOp>,
      GenericOpPattern<tle::ExclusiveCumsumOp>,
      GenericOpPattern<tle::DistributedBarrierOp>,
      GenericOpPattern<tle::YieldOp>,
      GenericOpPattern<tle::ExtractAllocatedPtrOp>,
      GenericOpPattern<tle::ExtractAlignedPtrOp>,
      GenericOpPattern<tle::ExtractOffsetOp>,
      GenericOpPattern<tle::ExtractSizesOp>,
      GenericOpPattern<tle::ExtractStridesOp>,
      GenericOpPattern<tle::ExtractPtrOp>, GenericOpPattern<tle::PackOp>>(
      typeConverter, context);
}
#endif

class ConvertTritonToTritonGPU
    : public triton::impl::ConvertTritonToTritonGPUBase<
          ConvertTritonToTritonGPU> {
public:
  using ConvertTritonToTritonGPUBase::ConvertTritonToTritonGPUBase;

  void runOnOperation() override {
    if (target.getValue().empty()) {
      mlir::emitError(
          getOperation().getLoc(),
          "'convert-triton-to-tritongpu' requires 'target' option to be set");
      return signalPassFailure();
    }

    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();
    Builder b(&getContext());
    // A physical partition may contain several identical power-of-two
    // layouts. Six physical waves use three copies of a two-wave layout.
    // Only the physical width contributes to dispatch and launch bounds.
    const unsigned physical = numWarps;
    const unsigned layout = physical & -physical;
    const bool replicated = layout != physical;
    SmallVector<triton::ExternElementwiseOp> replicaIds;
    mod.walk([&](triton::ExternElementwiseOp op) {
      if (op.getSymbol() == "__hcu_ws_replica_id")
        replicaIds.push_back(op);
    });
    if (replicated || !replicaIds.empty()) {
      if (this->target.getValue() != "hip:gfx938" || replicaIds.empty()) {
        mod.emitError("non-power-of-two num_warps requires gfx938 explicit WS "
                      "and a default partition using replica_id()");
        return signalPassFailure();
      }
      for (auto op : replicaIds) {
        auto ws = op->getParentOfType<WarpSpecializeOp>();
        if (!ws || !ws.getDefaultRegion().isAncestor(op->getParentRegion()) ||
            op->getNumOperands() || !op.getType().isInteger(32)) {
          op.emitError("replica_id() requires the gfx938 WS default partition");
          return signalPassFailure();
        }
        OpBuilder builder(op);
        auto loc = op.getLoc();
        auto i32 = builder.getI32Type();
        Value tid = mlir::gpu::ThreadIdOp::create(builder, loc,
                                                   mlir::gpu::Dimension::x);
        tid = arith::IndexCastOp::create(builder, loc, i32, tid);
        Value width = arith::ConstantIntOp::create(
            builder, loc, layout * threadsPerWarp, 32);
        Value id = arith::DivUIOp::create(builder, loc, tid, width);
        op.getResult().replaceAllUsesWith(id);
        op.erase();
      }
    }
    mod->setAttr(AttrNumWarpsName, b.getI32IntegerAttr(layout));
    mod->setAttr(AttrNumThreadsPerWarp, b.getI32IntegerAttr(threadsPerWarp));
    mod->setAttr(AttrNumCTAsName, b.getI32IntegerAttr(numCTAs));
    mod->setAttr(AttrTargetName, b.getStringAttr(this->target.getValue()));

#ifdef __TLE__
    if (failed(applyTleEncodingHints(mod)))
      return signalPassFailure();
#endif

    // A type converter caches conversions by type. Equal tensor types can
    // have different encodings across isolated worker partitions, so give
    // each worker its own converter before converting the enclosing kernel.
    auto convert = [&](ArrayRef<Operation *> roots, int groupSize) {
      // type converter
      TritonGPUTypeConverter typeConverter(context, groupSize, threadsPerWarp,
                                           numCTAs, enableSourceRemat);
      TritonGPUConversionTarget target(*context, typeConverter);
      // rewrite patterns
      RewritePatternSet patterns(context);
      // add rules
      populateArithPatternsAndLegality(typeConverter, patterns, target);
      populateMathPatternsAndLegality(typeConverter, patterns, target);
      populateTritonPatterns(typeConverter, patterns, numCTAs);
      // TODO: can we use
      //    mlir::scf::populateSCFStructurealTypeConversionsAndLegality(...)
      //    here?
      populateSCFPatterns(typeConverter, patterns);
      populateCFPatterns(typeConverter, patterns);
#ifdef __TLE__
      populateTleRawPatterns(typeConverter, patterns);
#endif
      patterns.insert<GenericOpPattern<ub::PoisonOp>>(typeConverter, context);

      return applyPartialConversion(roots, target, std::move(patterns));
    };

    SmallVector<WarpSpecializeOp> specializations;
    mod.walk([&](WarpSpecializeOp op) { specializations.push_back(op); });
    if (!specializations.empty() && this->target.getValue() == "hip:gfx938") {
      auto ws = specializations.front();
      auto func = ws->getParentOfType<triton::FuncOp>();
      if (specializations.size() != 1 || !func || !func.isPublic() ||
          ws->getBlock() != &func.front() || ws->getNumResults() ||
          threadsPerWarp != 64 || numCTAs != 1 ||
          ws.getPartitionRegions().empty()) {
        ws.emitOpError("gfx938 requires a single top-level, result-free wave64 "
                       "specialization");
        return signalPassFailure();
      }
      for (auto &op : func.front()) {
        if (auto alloc = dyn_cast<LocalAllocOp>(op); alloc && !alloc.getSrc())
          continue;
        if (&op != ws.getOperation() && !isa<triton::ReturnOp>(op) &&
            !isMemoryEffectFree(&op)) {
          op.emitError("side effects outside gfx938 warp_specialize would "
                       "execute on every wave");
          return signalPassFailure();
        }
      }
      auto calls = ws.walk([](triton::CallOp call) {
        call.emitError(
            "gfx938 warp_specialize requires inlined wave group functions");
        return WalkResult::interrupt();
      });
      if (calls.wasInterrupted())
        return signalPassFailure();
      if (llvm::any_of(ws.getExplicitCaptures(), [](Value v) {
            return isa<RankedTensorType>(v.getType());
          })) {
        ws.emitOpError("gfx938 requires scalar or shared-memory captures");
        return signalPassFailure();
      }
      int64_t total = physical;
      ws->setAttr("ttg.hcu.default-waves", b.getI32IntegerAttr(physical));
      ws->setAttr("ttg.hcu.replicas", b.getI32IntegerAttr(physical / layout));
      SmallVector<int32_t> starts;
      for (auto [region, count] :
           llvm::zip(ws.getPartitionRegions(), ws.getPartitionNumWarps())) {
        starts.push_back(total);
        total += count;
        if (count <= 0 || total > 16) {
          ws.emitOpError("gfx938 supports at most 16 waves per CTA");
          return signalPassFailure();
        }
        // Specialization (e.g. K has exactly one panel) may have
        // canonicalized away a loop only in the default region. Materialize
        // captured constants in the isolated worker so both sides fold.
        OpBuilder builder = OpBuilder::atBlockBegin(&region->front());
        for (auto [arg, capture] :
             llvm::zip(region->getArguments(), ws.getExplicitCaptures()))
          if (auto c = capture.getDefiningOp<arith::ConstantOp>())
            arg.replaceAllUsesWith(builder.clone(*c)->getResult(0));
        SmallVector<Operation *> roots;
        for (Operation &op : region->front())
          roots.push_back(&op);
        if (failed(convert(roots, count)))
          return signalPassFailure();
      }
      ws.setWarpGroupStartIds(starts);
      mod->setAttr("ttg.hcu.explicit-ws", b.getI32IntegerAttr(1));
      mod->setAttr("ttg.total-num-warps", b.getI32IntegerAttr(total));
    } else if (!specializations.empty()) {
      specializations.front().emitOpError(
          "explicit HCU warp specialization requires gfx938");
      return signalPassFailure();
    }

    if (failed(convert({mod.getOperation()}, layout)))
      return signalPassFailure();
  }
};

} // namespace
