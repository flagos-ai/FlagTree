/*
 * Copyright 2018-2020 Philippe Tillet
 * Copyright 2020-2022 OpenAI
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#ifdef __TLE__
#include "tle/dialect/include/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/ExplicitLayout.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PriorityWorklist.h"
#include "llvm/ADT/STLExtras.h"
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

// An inferred CUDA layout follows the type if RLC rewrites the producer.
// Only set_layout itself imposes a persistent result encoding.
static void setTleResultLayoutHint(OpResult result, Attribute encoding) {
  if (usesCudaLayoutHints(result.getOwner()) &&
      !getTleExplicitValueEncoding(result))
    setTleInferredResultEncoding(result);
  else
    setTleExplicitResultEncoding(result, encoding);
}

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
                                          TleEncodingInfo &merged,
                                          Value diagnosticValue = {}) {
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

  InFlightDiagnostic diagnostic =
      op->emitOpError("found conflicting TLE encoding hints");
  if (diagnosticValue)
    diagnostic << " for SSA value " << diagnosticValue;
  diagnostic << ":\n  " << oldInfo.encoding << "\nand\n  " << newInfo.encoding;
  return failure();
}

using TleEncodingMap = llvm::MapVector<Value, TleEncodingInfo>;
using TleEncodingWorklist = llvm::PriorityWorklist<Value>;

static LogicalResult updateTleEncoding(ArrayRef<Value> values,
                                       TleEncodingInfo info, FuncOp func,
                                       TleEncodingMap &valueToEncoding,
                                       TleEncodingWorklist &worklist) {
  for (Value value : values) {
    if (!isa<RankedTensorType>(value.getType()))
      continue;

    auto [it, inserted] = valueToEncoding.insert({value, info});
    if (!inserted) {
      Operation *diagOp = value.getDefiningOp();
      if (!diagOp)
        if (auto blockArg = dyn_cast<BlockArgument>(value))
          diagOp = blockArg.getOwner()->getParentOp();
      if (!diagOp)
        diagOp = func.getOperation();
      TleEncodingInfo merged;
      if (failed(
              mergeTleEncodingInfo(it->second, info, diagOp, merged, value))) {
        return failure();
      }
      if (merged.encoding == it->second.encoding &&
          merged.mayVary == it->second.mayVary)
        continue;
      it->second = merged;
    }
    worklist.insert(value);
  }
  return success();
}

// Pure tensor sources are layout-polymorphic. CSE may share them across
// explicit layout domains, so each use needs its own source before hints are
// propagated. Later CSE can merge copies that receive the same encoding.
static void rematerializeSharedTleLayoutSources(FuncOp func) {
  SmallVector<Operation *> sources;
  func.walk([&](Operation *op) {
    if (!isa<arith::ConstantOp, triton::MakeRangeOp, triton::SplatOp>(op) ||
        op->getNumResults() != 1 ||
        !isa<RankedTensorType>(op->getResult(0).getType()) ||
        !op->getResult(0).hasNUsesOrMore(2))
      return;
    sources.push_back(op);
  });
  for (Operation *source : sources) {
    SmallVector<OpOperand *> uses;
    for (OpOperand &use : source->getResult(0).getUses())
      uses.push_back(&use);
    for (OpOperand *use : llvm::drop_begin(uses)) {
      OpBuilder builder(use->getOwner());
      use->set(builder.clone(*source)->getResult(0));
    }
  }
}

// A while has two independent signatures. Initial operands and after-region
// yields feed the before arguments; condition operands feed the after arguments
// and results. They need not have the same arity, type, or encoding.
static SmallVector<Value> getTleWhileTiedArgs(scf::WhileOp op, unsigned index,
                                              bool before) {
  if (before)
    return {op.getOperand(index), op.getBeforeArguments()[index],
            op.getYieldOp().getOperand(index)};
  return {op.getResult(index), op.getAfterArguments()[index],
          op.getConditionOp().getArgs()[index]};
}

static LogicalResult propagateTleEncodingHints(FuncOp func) {
  SmallVector<tle::SetLayoutOp> hints;
  func.walk([&](tle::SetLayoutOp op) { hints.push_back(op); });
  if (hints.empty())
    return success();
  rematerializeSharedTleLayoutSources(func);

  llvm::SmallVector<std::pair<Value, TleEncodingInfo>> seedEncodings;
  for (tle::SetLayoutOp op : hints) {
    seedEncodings.push_back(
        {op.getSrc(), TleEncodingInfo{op.getTargetEncoding(), true}});
    seedEncodings.push_back(
        {op.getResult(), TleEncodingInfo{op.getTargetEncoding(), false}});
  }
  if (seedEncodings.empty())
    return success();

  TleEncodingMap valueToEncoding;
  TleEncodingWorklist worklist;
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
      // A memory access owns its data layout. Shared addresses and masks are
      // converted at that boundary instead of joining independent accesses.
      if (isa<triton::LoadOp, triton::StoreOp>(op))
        continue;
      if (isa<scf::ForOp, scf::WhileOp>(op)) {
        int offset = 3 * isa<scf::ForOp>(op);
        int tiedIndex = static_cast<int>(use.getOperandNumber()) - offset;
        if (tiedIndex < 0)
          continue;
        auto tiedArgs =
            isa<scf::WhileOp>(op)
                ? getTleWhileTiedArgs(cast<scf::WhileOp>(op), tiedIndex, true)
                : getTiedArgs(op, tiedIndex);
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
        auto tiedArgs =
            isa<scf::WhileOp>(parentOp)
                ? getTleWhileTiedArgs(cast<scf::WhileOp>(parentOp), tiedIndex,
                                      isa<scf::YieldOp>(op))
                : getTiedArgs(parentOp, tiedIndex);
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
      if (auto wgmma = dyn_cast<tle::WGMMAOp>(op)) {
        // Shared/register A and Shared B have independent layouts. Only
        // the accumulator and async result carry the same tensor encoding.
        if (use.getOperandNumber() == 2 &&
            failed(updateTleEncoding({wgmma.getD()}, info, func,
                                     valueToEncoding, worklist)))
          return failure();
        continue;
      }
      if (auto wait = dyn_cast<tle::WGMMAWaitOp>(op)) {
        if (failed(updateTleEncoding({wait.getOutput()}, info, func,
                                     valueToEncoding, worklist)))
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

      // Scalar results have no encoding (in particular rank-one reductions).
      if (llvm::none_of(op->getResultTypes(),
                        [](Type type) { return isa<RankedTensorType>(type); }))
        continue;
      // Expanding a different slice axis needs a conversion at that use;
      // it cannot inherit the source encoding as a view.
      if (auto expand = dyn_cast<triton::ExpandDimsOp>(op))
        if (auto slice =
                dyn_cast<triton::gpu::SliceEncodingAttr>(info.encoding))
          if (slice.getDim() != expand.getAxis())
            continue;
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
        auto tiedArgs =
            isa<scf::WhileOp>(definingOp)
                ? getTleWhileTiedArgs(cast<scf::WhileOp>(definingOp),
                                      opResult.getResultNumber(), false)
                : getTiedArgs(definingOp, opResult.getResultNumber());
        if (failed(updateTleEncoding(tiedArgs, info, func, valueToEncoding,
                                     worklist)))
          return failure();
      } else if (isa<triton::DotOpInterface>(definingOp)) {
        if (failed(updateTleEncoding({definingOp->getOperand(2)}, info, func,
                                     valueToEncoding, worklist)))
          return failure();
      } else if (auto wgmma = dyn_cast<tle::WGMMAOp>(definingOp)) {
        if (failed(updateTleEncoding({wgmma.getC()}, info, func,
                                     valueToEncoding, worklist)))
          return failure();
      } else if (auto wait = dyn_cast<tle::WGMMAWaitOp>(definingOp)) {
        if (failed(updateTleEncoding({wait.getInput()}, info, func,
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
      } else if (!isa<tle::SetLayoutOp, triton::LoadOp>(definingOp)) {
        if (auto expand = dyn_cast<triton::ExpandDimsOp>(definingOp)) {
          auto sourceInfo = valueToEncoding.find(expand.getSrc());
          if (sourceInfo != valueToEncoding.end())
            if (auto slice = dyn_cast<triton::gpu::SliceEncodingAttr>(
                    sourceInfo->second.encoding))
              // Keep the computed producer's layout; convert the other axis
              // at its ExpandDims use rather than changing the shared value.
              if (slice.getDim() != expand.getAxis())
                continue;
        }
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
        SmallVector<Value> tiedArgs;
        if (auto whileOp = dyn_cast<scf::WhileOp>(parentOp))
          tiedArgs = getTleWhileTiedArgs(whileOp, tiedIndex,
                                         blockArg.getOwner() ==
                                             &whileOp.getBefore().front());
        else
          tiedArgs = getTiedArgs(parentOp, tiedIndex);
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
      setTleResultLayoutHint(opResult, info.encoding);
  }

  WalkResult memoryWalk = func.walk([&](Operation *op) {
    Value ptr = getMemAccessPtr(op);
    if (!ptr)
      return WalkResult::advance();

    Attribute explicitEncoding = getTleExplicitMemoryEncoding(op);
    bool inferAccessLayout = !explicitEncoding;
    if (inferAccessLayout) {
      if (auto load = dyn_cast<triton::LoadOp>(op))
        explicitEncoding = getTleLayoutHint(load.getResult());
      else if (auto store = dyn_cast<triton::StoreOp>(op))
        explicitEncoding = getTleLayoutHint(store.getValue());
    }
    if (isa<triton::LoadOp, triton::StoreOp>(op)) {
      for (Value operand : op->getOperands())
        if (!explicitEncoding)
          explicitEncoding = getTleLayoutHint(operand);
      if (explicitEncoding) {
        if (inferAccessLayout &&
            isa<DotOperandEncodingAttr>(explicitEncoding) &&
            usesCudaLayoutHints(op)) {
          auto type = dyn_cast<RankedTensorType>(ptr.getType());
          if (type && type.getEncoding() != explicitEncoding)
            op->setAttr(kTleInferredDotPointerAttr,
                        UnitAttr::get(op->getContext()));
        }
        if (inferAccessLayout && isa<triton::LoadOp>(op) &&
            isa<RankedTensorType>(op->getResult(0).getType()) &&
            usesCudaLayoutHints(op))
          op->setAttr(kTleSelectedLoadEncoding, explicitEncoding);
        else
          setTleExplicitMemoryEncoding(op, explicitEncoding);
      }
      return WalkResult::advance();
    }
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
#ifdef __TLE__
    if (failed(
            this->getTypeConverter()->convertTypes(op->getResults(), retTypes)))
#else
    if (failed(this->getTypeConverter()->convertTypes(op->getResultTypes(),
                                                      retTypes)))
#endif
      return failure();
#ifdef __TLE__
    Operation *operation = op;
    if (auto reshape = dyn_cast<triton::ReshapeOp>(operation)) {
      if (!reshape.getAllowReorder() && getTleLayoutHint(reshape.getResult())) {
        Value src = adaptor.getOperands()[0];
        auto srcType = cast<RankedTensorType>(src.getType());
        Attribute viewEncoding =
            inferDstEncoding(reshape, srcType.getEncoding());
        if (!viewEncoding)
          return failure();
        auto targetType = cast<RankedTensorType>(retTypes[0]);
        auto view = triton::ReshapeOp::create(
            rewriter, op.getLoc(), targetType.cloneWithEncoding(viewEncoding),
            src, reshape.getAllowReorder());
        addNamedAttrs(view, adaptor.getAttributes());
        // Preserve the view's register coordinates before satisfying the
        // explicit consumer contract, just as for an explicit transpose.
        setTleResultLayoutHint(cast<OpResult>(view.getResult()), viewEncoding);
        Value result = view.getResult();
        if (result.getType() != targetType) {
          auto conversion = triton::gpu::ConvertLayoutOp::create(
              rewriter, op.getLoc(), targetType, result);
          setTleResultLayoutHint(cast<OpResult>(conversion.getResult()),
                                 targetType.getEncoding());
          result = conversion;
        }
        rewriter.replaceOp(op, result);
        return success();
      }
    }
    if (operation->hasTrait<OpTrait::Elementwise>()) {
      Attribute encoding;
      for (Type type : retTypes)
        if (auto tensor = dyn_cast<RankedTensorType>(type)) {
          if (encoding && encoding != tensor.getEncoding())
            return rewriter.notifyMatchFailure(
                op, "elementwise results require one encoding");
          encoding = tensor.getEncoding();
        }
      SmallVector<Value> operands(adaptor.getOperands());
      for (Value &operand : operands) {
        auto tensor = dyn_cast<RankedTensorType>(operand.getType());
        if (!tensor || !encoding || tensor.getEncoding() == encoding)
          continue;
        // Preserve each SSA producer's layout and convert this use to the
        // elementwise result layout; shared index domains remain independent.
        operand = triton::gpu::ConvertLayoutOp::create(
            rewriter, op.getLoc(), tensor.cloneWithEncoding(encoding), operand);
      }
      rewriter.replaceOpWithNewOp<Op>(op, retTypes, operands, op->getAttrs());
      return success();
    }
#endif
    rewriter.replaceOpWithNewOp<Op>(op, retTypes, adaptor.getOperands(),
                                    op->getAttrs());

    return success();
  }
};

#ifdef __TLE__
template <typename Op>
class TleExplicitMemoryOpPattern : public OpConversionPattern<Op> {
public:
  using OpConversionPattern<Op>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Attribute selectedLoadEncoding = op->getAttr(kTleSelectedLoadEncoding);
    Attribute encoding = selectedLoadEncoding
                             ? selectedLoadEncoding
                             : getTleExplicitMemoryEncoding(op);
    if (!encoding)
      return failure();
    SmallVector<Type> results;
    if (failed(
            this->getTypeConverter()->convertTypes(op->getResults(), results)))
      return failure();
    for (Type &type : results)
      if (auto tensor = dyn_cast<RankedTensorType>(type))
        type = tensor.cloneWithEncoding(encoding);
    SmallVector<Value> operands(adaptor.getOperands());
    for (Value &value : operands) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (!type || type.getEncoding() == encoding)
        continue;
      auto converted = triton::gpu::ConvertLayoutOp::create(
          rewriter, op.getLoc(), type.cloneWithEncoding(encoding), value);
      setTleResultLayoutHint(cast<OpResult>(converted.getResult()), encoding);
      value = converted;
    }
    auto access =
        rewriter.replaceOpWithNewOp<Op>(op, results, operands, op->getAttrs());
    if (selectedLoadEncoding) {
      access->removeAttr(kTleSelectedLoadEncoding);
      setTleResultLayoutHint(access->getOpResult(0), encoding);
    }
    return success();
  }
};
#endif

class ArithConstantPattern : public OpConversionPattern<arith::ConstantOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type retType =
#ifdef __TLE__
        getTypeConverter()->convertType(op.getResult());
#else
        getTypeConverter()->convertType(op.getType());
#endif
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
#ifdef __TLE__
    if (getTleLayoutHint(op.getResult())) {
      auto targetType = cast<RankedTensorType>(
          getTypeConverter()->convertType(op.getResult()));
      auto sourceType =
          argType.cloneWithEncoding(triton::gpu::SliceEncodingAttr::get(
              getContext(), op.getAxis(),
              cast<DistributedEncodingTrait>(targetType.getEncoding())));
      Value source = adaptor.getSrc();
      if (argType != sourceType)
        source =
            ConvertLayoutOp::create(rewriter, op.getLoc(), sourceType, source);
      auto expanded = triton::ExpandDimsOp::create(rewriter, op.getLoc(),
                                                   source, adaptor.getAxis());
      addNamedAttrs(expanded, adaptor.getAttributes());
      setTleResultLayoutHint(cast<OpResult>(expanded.getResult()),
                             targetType.getEncoding());
      rewriter.replaceOp(op, expanded.getResult());
      return success();
    }
    if (auto slice = dyn_cast<triton::gpu::SliceEncodingAttr>(_argEncoding)) {
      if (slice.getDim() == op.getAxis()) {
        addNamedAttrs(rewriter.replaceOpWithNewOp<triton::ExpandDimsOp>(
                          op, adaptor.getSrc(), adaptor.getAxis()),
                      adaptor.getAttributes());
        return success();
      }
    }
    // MMA and dot-operand encodings, like an incompatible slice, need a
    // per-use conversion before constructing the expanded blocked layout.
    if (!isa<triton::gpu::BlockedEncodingAttr>(_argEncoding)) {
      auto converter = getTypeConverter<TritonGPUTypeConverter>();
      _argEncoding = getDefaultBlockedEncoding(
          getContext(), argType.getShape(),
          converter->getNumWarps(op.getResult()),
          converter->getThreadsPerWarp(), converter->getNumCTAs());
      argType = argType.cloneWithEncoding(_argEncoding);
    }
#endif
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
#ifdef __TLE__
    int numWarps = typeConverter->getNumWarps(op.getResult());
#else
    int numWarps = typeConverter->getNumWarps();
#endif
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
#ifdef __TLE__
    // Layout propagation fixes the C/D contract independently of A and B.
    // Replacing that encoding with a default leaves live explicit consumers
    // with a result type that the conversion cannot materialize.
    if (origType.getEncoding())
      dEncoding =
          cast<RankedTensorType>(typeConverter->convertType(op.getResult()))
              .getEncoding();
#endif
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
#ifdef __TLE__
        this->getTypeConverter()->convertType(op.getResult()));
#else
        this->getTypeConverter()->convertType(op.getType()));
#endif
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
#ifdef __TLE__
          typeConverter->getNumWarps(op.getResult(0)),
          typeConverter->getThreadsPerWarp(),
#else
          typeConverter->getNumWarps(), typeConverter->getThreadsPerWarp(),
#endif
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
#ifdef __TLE__
    if (getTleLayoutHint(op.getResult())) {
      // Keep the transpose a pure view. A consumer's explicit layout is a
      // separate conversion, including DotOperand/Linear representations of
      // the same physical mapping, which the transpose verifier distinguishes.
      auto targetType = getTypeConverter()->convertType(op.getResult());
      auto trans = TransOp::create(rewriter, op.getLoc(), src, op.getOrder());
      addNamedAttrs(trans, adaptor.getAttributes());
      setTleResultLayoutHint(cast<OpResult>(trans.getResult()),
                             trans.getType().getEncoding());
      Value result = trans.getResult();
      if (result.getType() != targetType) {
        auto conversion =
            ConvertLayoutOp::create(rewriter, op.getLoc(), targetType, result);
        setTleResultLayoutHint(
            cast<OpResult>(conversion.getResult()),
            cast<RankedTensorType>(targetType).getEncoding());
        result = conversion;
      }
      rewriter.replaceOp(op, result);
      return success();
    }
#endif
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
#ifdef __TLE__
    // Reduction results have the input's slice encoding. An explicit consumer
    // layout is a separate conversion, not a different reduction result type.
    SmallVector<Value> results;
    for (auto [original, reduced] :
         llvm::zip(op.getResults(), newReduce.getResults())) {
      Value result = reduced;
      if (getTleLayoutHint(original)) {
        auto targetType = getTypeConverter()->convertType(original);
        auto reducedType = cast<RankedTensorType>(reduced.getType());
        setTleResultLayoutHint(cast<OpResult>(reduced),
                               reducedType.getEncoding());
        if (reducedType != targetType) {
          auto conversion = ConvertLayoutOp::create(rewriter, op.getLoc(),
                                                    targetType, reduced);
          setTleResultLayoutHint(
              cast<OpResult>(conversion.getResult()),
              cast<RankedTensorType>(targetType).getEncoding());
          result = conversion;
        }
      }
      results.push_back(result);
    }
    rewriter.replaceOp(op, results);
    return success();
#endif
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
#ifdef __TLE__
    // A scan preserves its input encoding. A consumer's explicit result
    // encoding requires a conversion after the scan, independently per result.
    SmallVector<Value> results;
    for (auto [original, scanned] :
         llvm::zip(op.getResults(), newScan.getResults())) {
      Value result = scanned;
      if (getTleLayoutHint(original)) {
        auto targetType = getTypeConverter()->convertType(original);
        auto scannedType = cast<RankedTensorType>(scanned.getType());
        setTleResultLayoutHint(cast<OpResult>(scanned),
                               scannedType.getEncoding());
        if (scannedType != targetType) {
          auto conversion = ConvertLayoutOp::create(rewriter, op.getLoc(),
                                                    targetType, scanned);
          setTleResultLayoutHint(
              cast<OpResult>(conversion.getResult()),
              cast<RankedTensorType>(targetType).getEncoding());
          result = conversion;
        }
      }
      results.push_back(result);
    }
    rewriter.replaceOp(op, results);
    return success();
#endif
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
#ifdef __TLE__
    auto err = converter->convertTypes(op.getResults(), resultTys);
#else
    auto err = converter->convertTypes(op.getResults().getType(), resultTys);
#endif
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
#ifdef __TLE__
  patterns.insert<
      TleExplicitMemoryOpPattern<triton::LoadOp>,
      TleExplicitMemoryOpPattern<triton::StoreOp>,
      TleExplicitMemoryOpPattern<triton::gpu::AsyncCopyGlobalToLocalOp>>(
      typeConverter, context, PatternBenefit(2));
#endif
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
#ifdef __FLAGTREE_COMMON_IR__
      GenericOpPattern<triton::gpu::AsyncCopyGlobalToLocalOp>,
#endif // __FLAGTREE_COMMON_IR__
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
#ifdef __TLE__
    for (Value result : op.getResults()) {
      Type newType = typeConverter->convertType(result);
#else
    for (Type type : op.getResultTypes()) {
      Type newType = typeConverter->convertType(type);
#endif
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
#ifdef __TLE__
    for (Value result : op.getResults()) {
      Type newType = typeConverter->convertType(result);
#else
    for (auto type : op.getResultTypes()) {
      Type newType = typeConverter->convertType(type);
#endif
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
#ifdef __TLE__
    if (failed(converter->convertTypes(op.getResults(), newResultTypes)))
#else
    if (failed(converter->convertTypes(op.getResultTypes(), newResultTypes)))
#endif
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
        result.setType(getTypeConverter()->convertType(result));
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
    if (src.getType() == resultType) {
      auto *def = src.getDefiningOp();
      bool pinProducer =
          !usesCudaLayoutHints(op) || isa_and_nonnull<triton::LoadOp>(def);
      // A dot already requires its operand encodings, and an explicitly
      // selected memory layout is also a constraint on the use.
      if (!pinProducer && llvm::all_of(op->getUsers(), [&](Operation *user) {
            return isa<triton::DotOpInterface>(user) ||
                   getTleExplicitMemoryEncoding(user) == op.getTargetEncoding();
          })) {
        rewriter.replaceOp(op, src);
        return success();
      }
      if (pinProducer || isa_and_nonnull<ConvertLayoutOp>(def)) {
        if (auto result = dyn_cast<OpResult>(src))
          setTleExplicitResultEncoding(result, op.getTargetEncoding());
        rewriter.replaceOp(op, src);
        return success();
      }
    }

    // A layout constraint on this use leaves independent uses of the producer
    // available for rematerialization.
    auto convert = rewriter.replaceOpWithNewOp<triton::gpu::ConvertLayoutOp>(
        op, resultType, src);
    setTleExplicitResultEncoding(cast<OpResult>(convert.getResult()),
                                 op.getTargetEncoding());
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
      GenericOpPattern<tle::ExclusiveCumsumOp>, GenericOpPattern<tle::WGMMAOp>,
      GenericOpPattern<tle::WGMMAWaitOp>,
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
    // type converter
    TritonGPUTypeConverter typeConverter(context, numWarps, threadsPerWarp,
                                         numCTAs, enableSourceRemat);
    TritonGPUConversionTarget target(*context, typeConverter);
#ifdef __FLAGTREE_COMMON_IR__
    target.addDynamicallyLegalOp<triton::gpu::AsyncCopyGlobalToLocalOp>(
        [&](Operation *op) { return typeConverter.isLegal(op); });
#endif // __FLAGTREE_COMMON_IR__
    // rewrite patterns
    RewritePatternSet patterns(context);
    // add rules
    populateArithPatternsAndLegality(typeConverter, patterns, target);
    populateMathPatternsAndLegality(typeConverter, patterns, target);
    populateTritonPatterns(typeConverter, patterns, numCTAs);
    // TODO: can we use
    //    mlir::scf::populateSCFStructurealTypeConversionsAndLegality(...) here?
    populateSCFPatterns(typeConverter, patterns);
    populateCFPatterns(typeConverter, patterns);
#ifdef __TLE__
    populateTleRawPatterns(typeConverter, patterns);
#endif
    patterns.insert<GenericOpPattern<ub::PoisonOp>>(typeConverter, context);

    Builder b(&getContext());
    mod->setAttr(AttrNumWarpsName, b.getI32IntegerAttr(numWarps));
    mod->setAttr(AttrNumThreadsPerWarp, b.getI32IntegerAttr(threadsPerWarp));
    mod->setAttr(AttrNumCTAsName, b.getI32IntegerAttr(numCTAs));
    mod->setAttr(AttrTargetName, b.getStringAttr(this->target.getValue()));

#ifdef __TLE__
    if (failed(applyTleEncodingHints(mod)))
      return signalPassFailure();
    typeConverter.snapshotNumWarps(mod);
#endif

    if (failed(applyPartialConversion(mod, target, std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace
