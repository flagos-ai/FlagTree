// MThreads RLC pass. The enhanced implementation and the pre-FlagTree
// baseline are fully compile-time separated; __FLAGTREE_RLC_ENHANCE__ selects
// the enhanced path.
#ifdef __FLAGTREE_RLC_ENHANCE__
#include "mlir/Analysis/DataFlow/IntegerRangeAnalysis.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/FoldUtils.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#ifdef __TLE__
#include "tle/dialect/include/Transforms/TransformAttrs.h"
#endif // __TLE__
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <algorithm>
#include <deque>
#include <functional>
#include <optional>

namespace mlir::triton::gpu {

#define GEN_PASS_DEF_TRITONGPUREMOVELAYOUTCONVERSIONS
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

#define DEBUG_TYPE "tritongpu-remove-layout-conversions"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace {

// Backend target markers and private attributes shared by the MThreads RLC
// policies below.
constexpr llvm::StringLiteral kMusaTargetPrefix = "musa:";
constexpr llvm::StringLiteral kMusaArch31Target = "musa:31";
constexpr llvm::StringLiteral kSingleWritebackMarker =
    "musa.rlc.single_writeback";
constexpr llvm::StringLiteral kTtContiguityAttrName = "tt.contiguity";
constexpr llvm::StringLiteral kTtDivisibilityAttrName = "tt.divisibility";
constexpr llvm::StringLiteral kTleMemoryEncodingAttrName =
    "tle.memory_encoding";
constexpr llvm::StringLiteral kTleResultEncodingAttrName =
    "tle.result_encoding";
constexpr llvm::StringLiteral kTleExplicitEncodingAttrName =
    "tle.explicit_encoding";

static bool hasMusaTarget(ModuleOp module) {
  if (!module)
    return false;
  auto target = module->getAttrOfType<StringAttr>(AttrTargetName);
  return target && target.getValue().starts_with(kMusaTargetPrefix);
}

static bool isMusaArch31Target(ModuleOp module) {
  if (!module)
    return false;
  auto target = module->getAttrOfType<StringAttr>(AttrTargetName);
  return target && target.getValue() == kMusaArch31Target;
}

// MThreads exposes its wait operations through a backend-local trait.
static bool isPassthroughWaitLikeOp(Operation *op) {
  return op->hasTrait<OpTrait::PassthroughWaitLike>();
}

// Large rematerialization slices can lead to steep compile-time blowups.
// Bail out once the backward slice exceeds this cap and keep the conversion.
constexpr unsigned kMaxRematSliceSize = 256;

// Fixed relative cost weights inherited from shared RLC, not measured MUSA
// cycles. Byte estimates use the element-count and bit-width floors below.
constexpr int kConvertMinimumElements = 32;
constexpr int kConvertMinimumElementBits = 32;
constexpr int kConvertCostPerByte = 32;
constexpr int kCachedLoadCostPerByte = 8;
constexpr int kCheapMathCostPerByte = 1;
constexpr int kExpensiveMathCostPerByte = 8;
constexpr int kInterWarpReduceCost = 8;

static bool isExplicitLayoutConversion(Operation *op) {
#ifdef __TLE__
  return isTleExplicitConvertLayoutOp(op);
#else
  return false;
#endif
}

static Attribute getTensorEncoding(Value value) {
  auto tensorType = dyn_cast<RankedTensorType>(value.getType());
  return tensorType ? tensorType.getEncoding() : Attribute();
}

static bool allResultsHaveNoUses(Operation *op) {
  return llvm::all_of(op->getResults(),
                      [](Value result) { return result.use_empty(); });
}

// The blocked parent whose slice along the expand_dims axis distributes the
// source exactly like the blocked `encoding` (the new dimension gets one
// element, lane and warp), so the expansion needs no data movement. Lets a
// layout chosen for a vector, e.g. by a coalesced load, flow into the tensor
// it is broadcast to.
static Attribute getExpandDimsParentEncoding(ExpandDimsOp op,
                                             Attribute encoding) {
  auto blocked = dyn_cast<BlockedEncodingAttr>(encoding);
  if (!blocked)
    return {};
  unsigned axis = op.getAxis();
  auto insertOne = [&](ArrayRef<unsigned> values) {
    SmallVector<unsigned> result(values);
    result.insert(result.begin() + axis, 1);
    return result;
  };
  auto insertSlowest = [&](ArrayRef<unsigned> order) {
    SmallVector<unsigned> result;
    for (unsigned d : order)
      result.push_back(d >= axis ? d + 1 : d);
    result.push_back(axis);
    return result;
  };
  CGAEncodingAttr cta = blocked.getCGALayout();
  auto parentCta = CGAEncodingAttr::fromSplitParams(
      op.getContext(), insertOne(cta.getCTAsPerCGA()),
      insertOne(cta.getCTASplitNum()), insertSlowest(cta.getCTAOrder()));
  return BlockedEncodingAttr::get(op.getContext(),
                                  insertOne(blocked.getSizePerThread()),
                                  insertOne(blocked.getThreadsPerWarp()),
                                  insertOne(blocked.getWarpsPerCTA()),
                                  insertSlowest(blocked.getOrder()), parentCta);
}

// True if `a` and `b` place every element of `value`'s tensor on the same
// register, lane, warp and block, i.e. converting between them is free.
static bool isEquivalentEncoding(Value value, Attribute a, Attribute b) {
  if (a == b)
    return true;
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || !a || !b || !isa<DistributedEncodingTrait>(a) ||
      !isa<DistributedEncodingTrait>(b))
    return false;
  return toLinearLayout(type.cloneWithEncoding(a)) ==
         toLinearLayout(type.cloneWithEncoding(b));
}

// -----------------------------------------------------------------------------
//
// -----------------------------------------------------------------------------

// The current algorithm works by analyzing the IR and doing a one-shot rewrite
// based on the analysis. The algorithm is as follows.
//
// 1. Find all the anchor ops. These are ops that have a layout we want to
//    preserve.
//
// 2. For each anchor, propagate its layout to all its descendants.
//    An op can have multiple ancestors that are anchors, so at this stage an op
//    may have multiple layouts associated with it.
//
// 3. Resolve conflicts by deciding which of the multiple layouts the op should
//    keep, inserting convert-layout ops to resolve conflicts.  After this
//    stage, each value has only one layout associated with it.
//
// 4. Rewrite the IR by walking the function in dominance order. Since we
//    assume the IR is structured we just need to process the regions in the
//    correct order. For each op, rewrite it using the layout decided by the
//    analysis phase.
//
// The enable-rlc-enhance option enables all four enhancement phases together;
// with it off the pass retains the original pipeline.
//
//   Phase 1a: resolve conflicts by estimated
//     convert cost instead of the fixed "blocked for load/store, mma
//     otherwise" heuristic, and move whole components of tied blocked values
//     (e.g. a loop accumulator) onto a shared encoding when that removes
//     loop-resident converts (see resolveConflictsByComponent).
//
//   Phase 1b: push an encoding preference
//     backward from single-use writeback converts into their producer chains.
//
//   Phase 2: retag a small closed component to
//     one encoding when a loop-depth-weighted cost model shows it removes a
//     convert without degrading memory access.
//
//   Phase 3: drop a writeback convert
//     from an MMA value by rematerializing its address/mask chains in the
//     value's layout (see LayoutRematerialization).
//
// Phase 1b and Phase 2 use the cost-based resolution from Phase 1a.
class LayoutPropagation {
public:
  // Structure to keep track of the layout associated to a value.
  struct LayoutInfo {
    LayoutInfo(Attribute encoding) { encodings.insert(encoding); }
    LayoutInfo() {}
    void add(Attribute encoding, bool hard = false) {
      encodings.insert(encoding);
      if (hard)
        hardEncodings.insert(encoding);
    }
    bool isHard(Attribute encoding) const {
      return hardEncodings.contains(encoding);
    }
    llvm::SmallSetVector<Attribute, 8> hardEncodings;
    llvm::SmallSetVector<Attribute, 8> encodings;
    // Encodings that only reach the value through a synthesized expand_dims
    // parent; only the cost-based resolution may pick them.
    llvm::SmallSetVector<Attribute, 2> derivedEncodings;
  };
  LayoutPropagation(FuncOp F, bool enhance,
                    ModuleAxisInfoAnalysis *axisInfo = nullptr)
      : funcOp(F), enableEnhance(enhance), axisInfoAnalysis(axisInfo) {}
  // Find the anchor ops and set their layout in the data structure.
  void initAnchorLayout();
  // Recursively Propagate the layout to all the users of the anchor ops until
  // we reach a fix point.
  void propagateLayout();
  // Add layouts given in `Info` to the uses of `value`.
  SmallVector<Value> propagateToUsers(Value value, LayoutInfo &info);
  // Propagate layout preferences from convert_layout users to producers.
  bool propagateLayoutBackward();
  SmallVector<Value> propagateToOperands(Value value, LayoutInfo &info);
  // Add candidates for closed local components.
  bool solveSmallComponents();
  // Set the encoding to all the values and fill out the values with new layout
  // in `changed`.
  void setEncoding(ValueRange values, LayoutInfo &info,
                   SmallVector<Value> &changed, Operation *op);
  // Resolve cases where a value has multiple layouts associated to it.
  void resolveConflicts();
  // Rewrite the IR for the full module.
  void rewrite();
  // Rewrite the IR for a region.
  void rewriteRegion(Region &R);
  // Rewrite an op based on the layout picked by the analysis.
  Operation *rewriteOp(Operation *op);
  // Rewrite a for op based on the layout picked by the analysis.
  Operation *rewriteForOp(scf::ForOp forOp);
  Operation *rewriteWhileOp(scf::WhileOp whileOp);
  Operation *rewriteIfOp(scf::IfOp ifOp);
  void rewriteYieldOp(scf::YieldOp yieldOp);
  void rewriteConditionOp(scf::ConditionOp conditionOp);
  void rewriteReduceToScalar(Operation *reduceOp);
  void rewriteAssertOp(AssertOp assertOp);
  Operation *cloneElementwise(OpBuilder &rewriter, Operation *op,
                              Attribute encoding);
  // Map the original value to the rewritten one.
  void map(Value old, Value newV);
  // Return the mapped value in the given encoding. This will insert a convert
  // if the encoding is different than the encoding decided at resolve time.
  Value getValueAs(Value value, Attribute encoding);
  // Return the original value mapped to the new desired encoding.
  Value getRewrittenValue(Value value);
  // Dump the current stage of layout information.
  void dump();

private:
  bool conflictsWithHardEncoding(Value value, Attribute encoding) const;
  bool narrowsScanAxis(Value value, Attribute encoding) const;
  LayoutInfo *getOrCreateBackwardLayout(Value value);
  bool addBackwardEncoding(Value target, Attribute encoding);
  bool isCompatibleWithEncoding(Value value, Attribute encoding) const;
  int64_t getValueConversionCost(Value value, Attribute encoding) const;
  int64_t getDefiningOpConversionCost(Value value, Attribute encoding) const;
  int64_t getUseConversionCost(Value value, OpOperand &use, Attribute encoding,
                               int64_t cvtUnitCost) const;
  bool shouldUseCostBasedResolution(const LayoutInfo &info) const;
  bool isExtensionTouchedValue(Value value) const;
  void resolveConflictsByComponent(
      const llvm::MapVector<Value, SmallVector<Attribute>> &candidates);
  bool addSmallComponentEncoding(Value target, Attribute encoding);
  using Proposal = llvm::MapVector<Value, Attribute>;
  bool addProposalValue(Proposal &proposal, Value target,
                        Attribute encoding) const;
  bool collectProducerClosure(Proposal &proposal, Value target,
                              Attribute encoding, int depth,
                              bool stopAtConvertSrc = false,
                              bool allowBlockArgs = false) const;
  Attribute getProposalEncoding(const Proposal &proposal, Value value) const;
  bool shouldAcceptProposal(const Proposal &proposal) const;
  int countConvertsRemovedByProposal(const Proposal &proposal) const;
  int countAmplifiedScatterStores(const Proposal &proposal) const;
  bool proposalCollapsesFastAxisParallelism(const Proposal &proposal) const;
  bool proposalDecoalescesContiguousStore(const Proposal &proposal) const;
  bool proposalTouchesReductionOrScan(const Proposal &proposal) const;
  bool proposalDirectlyTouchesReductionOrScan(const Proposal &proposal) const;
  bool proposalHasOnlyPairedForBlockArgs(const Proposal &proposal) const;
  bool proposalHasRiskyScalarSideOutput(const Proposal &proposal) const;
  bool proposalHasRankChangingLayoutBridge(const Proposal &proposal) const;
  bool commitProposal(const Proposal &proposal);
  // map from value to layout information.
  llvm::MapVector<Value, LayoutInfo> layouts;
  // map of the values rewrite based on their encoding.
  DenseMap<std::pair<Value, Attribute>, Value> rewriteMapping;
  SetVector<Operation *> opToDelete;
  FuncOp funcOp;
  bool enableEnhance;
  // Address-pattern analysis for the phase extensions (null when disabled).
  ModuleAxisInfoAnalysis *axisInfoAnalysis;
  // Values first tracked by backward propagation.
  DenseSet<Value> backwardCreatedValues;
  // Values touched by backward propagation. Their later forward propagation is
  // restricted to local chains.
  DenseSet<Value> backwardTouchedValues;
  // Encoding selected by a closed component proposal.
  DenseMap<Value, Attribute> smallComponentPreferredEncoding;
};

class LayoutRematerialization {
public:
  LayoutRematerialization(FuncOp F, bool duplicableLoadRemat = false,
                          ModuleAxisInfoAnalysis *axisInfo = nullptr,
                          bool storeLayoutRemat = false,
                          bool enableEnhance = false)
      : funcOp(F), enableDuplicableLoadRemat(duplicableLoadRemat),
        enableStoreLayoutRemat(storeLayoutRemat), enableEnhance(enableEnhance),
        axisInfoAnalysis(axisInfo) {}

  // Map the original value to the remat'ed one.
  void addRematValue(Value old, Attribute encoding, Value newV);
  // Get the remat'ed value in the given encoding, if one already exists and
  // is different then the layout conversion root.
  Value getRematValue(Value value, Attribute encoding) const {
    return rematMapping.lookup({value, encoding});
  }

  void cleanup();
  bool backwardRematerialization();
  void backwardRematerialization(ConvertLayoutOp convertOp);
  // Phase 3: eliminate writeback convert_layout ops by rematerializing the
  // writeback's address/mask chains in the written value's layout. A writeback
  // is a tt.store or a tt.atomic_rmw whose result is unused. Returns true if
  // any writeback was rewritten.
  bool rematerializeStoreLayout();
  bool rematerializeWritebackLayout(Operation *writebackOp);
  // TODO: Merge the three hoistConvert*(); functions as they are duplicate code
  void hoistConvertDotOperand();
  void hoistConvertDotOperand(ConvertLayoutOp convertOp);
  void hoistConvertOnTopOfExtOrBroadcast();
  void hoistConvertOnTopOfExtOrBroadcast(ConvertLayoutOp convertOp);
  void hoistConvertIntoConditionals();
  void hoistConvertIntoConditionals(ConvertLayoutOp convertOp);
  void rewriteSlice(SetVector<Value> &slice, DenseMap<Value, Attribute> &layout,
                    ConvertLayoutOp convertOp, IRMapping &mapping);
  void rewriteSlice(SetVector<Value> &slice, DenseMap<Value, Attribute> &layout,
                    ConvertLayoutOp convertOp);

  LogicalResult
  getConvertBackwardSlice(OpOperand &root, Attribute rootEncoding,
                          SetVector<Value> &slice,
                          DenseMap<Value, Attribute> &layout,
                          std::function<bool(Operation *)> stopPropagation,
                          unsigned maxSliceSize = 0);

  LogicalResult getRematerializableSlice(
      OpOperand &root, Attribute rootEncoding, SetVector<Value> &slice,
      DenseMap<Value, Attribute> &layout,
      std::function<bool(Operation *)> stopPropagation = nullptr,
      unsigned maxSliceSize = 0, bool allowDuplicableLoads = false);

private:
  void updateRematMapping(SmallVector<std::tuple<Value, Value>> &values);
  // Existing tuples of (value, layout) that needs to be updated when recreating
  // scf ops. This prevents keeping track of Values that have been delete when
  // rewriting slices.
  DenseMap<Value, Attribute> mappedValues;
  // map of the values remat based on encoding.
  DenseMap<std::pair<Value, Attribute>, Value> rematMapping;
  // DenseMap<std::pair<Operation*, Attribute>, Operation*>
  SetVector<Operation *> opToDelete;
  FuncOp funcOp;
  // Phase 3: allow rematerialization slices to duplicate small vector loads
  // whose access pattern is preserved in the target encoding (see
  // isDuplicableLoadInEncoding).
  bool enableDuplicableLoadRemat;
  // Phase 3: this instance runs writeback-store rematerialization, whose
  // rewrites can leave a still-used op in opToDelete. Enables the cleanup()
  // live-use guard; false on the other paths.
  bool enableStoreLayoutRemat;
  // Gate enhanced rematerialization rules (such as volatile-load guards) behind
  // FLAGTREE_RLC_ENHANCE; the disabled path preserves upstream main behavior.
  bool enableEnhance;
  // Address-pattern analysis for the duplicable-load gate (null when the
  // phase is disabled).
  ModuleAxisInfoAnalysis *axisInfoAnalysis;
  DominanceInfo domInfo;
  PostDominanceInfo postDomInfo;
};

void LayoutRematerialization::addRematValue(Value old, Attribute encoding,
                                            Value newV) {
  LDBG("addRematValue " << old << " encoding " << encoding << " " << newV);
  rematMapping[{old, encoding}] = newV;
  mappedValues[old] = encoding;
}

// Remove unneeded values now that we are done with the rematMapping.
void LayoutRematerialization::cleanup() {
  // Phase 3 writeback rematerialization can queue an op that still has live
  // uses (e.g. a convert shared with another writeback), which must not be
  // erased. Without Phase 3 the queue only holds fully-replaced ops, so we keep
  // the original unconditional erase.
  bool guardLiveUses = enableDuplicableLoadRemat || enableStoreLayoutRemat;
  for (Operation *op : llvm::reverse(opToDelete)) {
    if (guardLiveUses && !allResultsHaveNoUses(op))
      continue;
    op->erase();
  }
}

// Forward declaration (defined further below in the rematerialization section).
static int64_t getByteCount(Value result, int64_t minElementCount,
                            int64_t minBitWidth);

static bool isMmaDotLayoutAnchor(Operation *op) {
  auto dotOp = dyn_cast<mlir::triton::DotOpInterface>(op);
  if (!dotOp)
    return false;
  auto resultType = dyn_cast<RankedTensorType>(dotOp.getD().getType());
  return resultType && resultType.getEncoding() &&
         isa<MmaEncodingTrait>(resultType.getEncoding());
}

// Return true if the op is an op with a layout we don't want to change. We will
// propagate the layout starting from anchor ops.
bool isLayoutAnchor(Operation *op, bool enableEnhance = true) {
  if (isExplicitLayoutConversion(op))
    return true;
  if (enableEnhance)
    if (auto load = dyn_cast<LoadOp>(op); load && load.getIsVolatile())
      return true;
  if (isa<DescriptorOpInterface>(op))
    return true;
  if (isa<LoadOp, StoreOp>(op))
    return isExpensiveLoadOrStore(op);
  if (enableEnhance) {
    if (isa<mlir::triton::DotOpInterface, AtomicRMWOp, AtomicCASOp,
            triton::nvidia_gpu::TMEMLoadOp>(op))
      return true;
  } else {
    if (isMmaDotLayoutAnchor(op))
      return true;
    if (isa<DotOp, DotScaledOp, nvidia_gpu::WarpGroupDotOp, AtomicRMWOp,
            AtomicCASOp, triton::nvidia_gpu::TMEMLoadOp>(op))
      return true;
  }
  if (auto gatherOp = dyn_cast<GatherOp>(op))
    return gatherOp.getEfficientLayout();

  // Heuristic: Mark permuting reshape as a layout anchor.  Its dst can be
  // anything, so it stops forward-propagation of layouts.  We rely on the
  // backwards pass to fix it up if necessary.  (If we didn't do this, then
  // anything following the reshape won't be covered by the forward pass at
  // all.)
  if (auto reshape = dyn_cast<ReshapeOp>(op))
    return reshape.getAllowReorder();

  return false;
}

// True if `value` carries an explicit (tle.gpu.set_layout) encoding other than
// `encoding`; resolveConflicts always keeps the explicit one.
bool LayoutPropagation::conflictsWithHardEncoding(Value value,
                                                  Attribute encoding) const {
  auto it = layouts.find(value);
  return it != layouts.end() && !it->second.hardEncodings.empty() &&
         !it->second.hardEncodings.contains(encoding);
}

// Keep the compute layout of a large, widened loop accumulator. Replacing its
// narrow input conversion with the load layout can widen each FP32 fragment
// beyond 128 bits and fragment masked loads or spill loop addresses on MUSA.
// The 256-byte state budget is a conservative profitability heuristic, not a
// hardware register limit. Small states and FP32 input paths remain eligible.
static Attribute getWidenedLoopComputeLayout(arith::ExtFOp ext) {
  constexpr int kMaxWidenedLoopStateBytes = 256;
  constexpr int kMaxWidenedFragmentBits = 128;
  auto type = dyn_cast<RankedTensorType>(ext.getType());
  auto inputType = dyn_cast<RankedTensorType>(ext.getIn().getType());
  auto loop = ext->getParentOfType<scf::ForOp>();
  if (!type || !inputType || !loop || !type.getElementType().isF32() ||
      inputType.getElementTypeBitWidth() != 16 ||
      !isa<BlockedEncodingAttr>(type.getEncoding()) ||
      int64_t(getTotalElemsPerThread(type)) * 4 <= kMaxWidenedLoopStateBytes)
    return {};
  auto cvt = ext.getIn().getDefiningOp<ConvertLayoutOp>();
  if (!cvt || !cvt.getSrc().getDefiningOp<LoadOp>())
    return {};
  auto loadEncoding = dyn_cast<BlockedEncodingAttr>(
      cast<RankedTensorType>(cvt.getSrc().getType()).getEncoding());
  if (!loadEncoding)
    return {};
  unsigned dim = loadEncoding.getOrder()[0];
  SmallVector<unsigned> resultContig = getContigPerThread(type);
  SmallVector<unsigned> candidateContig =
      getContigPerThread(type.cloneWithEncoding(loadEncoding));
  if (dim >= resultContig.size() || dim >= candidateContig.size())
    return {};
  if (resultContig[dim] * 32 > kMaxWidenedFragmentBits ||
      candidateContig[dim] * 32 <= kMaxWidenedFragmentBits)
    return {};
  for (Operation *user : ext->getUsers()) {
    auto mul = dyn_cast<arith::MulFOp>(user);
    if (!mul)
      continue;
    Value vector =
        mul.getLhs() == ext.getResult() ? mul.getRhs() : mul.getLhs();
    auto broadcast = vector.getDefiningOp<BroadcastOp>();
    if (!broadcast)
      continue;
    vector = broadcast.getSrc();
    // The vector load may have been retiled by OptimizeThreadLocality after
    // an earlier RLC invocation. Follow it rather than pinning the accumulator
    // to the stale pre-locality layout, which would add another loop convert.
    while (Operation *def = vector.getDefiningOp()) {
      if (!isa<arith::ExtFOp, ConvertLayoutOp>(def))
        break;
      vector = def->getOperand(0);
    }
    auto vectorType = dyn_cast<RankedTensorType>(vector.getType());
    if (!vector.getDefiningOp<LoadOp>() || !vectorType ||
        !isa<BlockedEncodingAttr>(vectorType.getEncoding()))
      continue;
    for (Operation *consumer : mul->getUsers()) {
      auto add = dyn_cast<arith::AddFOp>(consumer);
      if (!add || add->getParentOp() != loop)
        continue;
      for (BlockArgument carry : loop.getRegionIterArgs())
        if ((add.getLhs() == carry || add.getRhs() == carry) &&
            loop.getYieldedValues()[carry.getArgNumber() - 1] ==
                add.getResult())
          return vectorType.getEncoding();
    }
  }
  return {};
}

void LayoutPropagation::initAnchorLayout() {

  auto addAnchor = [&](Value v, Attribute encoding = nullptr,
                       bool hard = false) {
    if (auto tensorType = dyn_cast<RankedTensorType>(v.getType())) {
      Attribute anchorEncoding = encoding ? encoding : tensorType.getEncoding();
      if (enableEnhance && !anchorEncoding)
        return;
      auto &info = layouts[v];
      info.add(anchorEncoding, hard);
    }
  };

  // Consider function args as anchors.  This makes it easier to write tests --
  // you can pass a tensor with an encoding as an arg, instead of explicitly
  // calling tt.load.
  for (auto arg : funcOp.getArguments()) {
    addAnchor(arg);
  }

  funcOp.walk([&](Operation *op) {
    if (enableEnhance)
      if (auto ext = dyn_cast<arith::ExtFOp>(op))
        if (Attribute encoding = getWidenedLoopComputeLayout(ext))
          addAnchor(ext.getResult(), encoding, /*hard=*/true);
    if (isLayoutAnchor(op, enableEnhance)) {
      for (auto result : op->getResults()) {
#ifdef __TLE__
        bool hard = isExplicitLayoutConversion(op);
        Attribute encoding =
            hard ? getTleExplicitResultEncoding(op, result.getResultNumber())
                 : nullptr;
        addAnchor(result, encoding, hard);
#else
        addAnchor(result);
#endif
      }
    }
  });
}

void LayoutPropagation::setEncoding(ValueRange values, LayoutInfo &info,
                                    SmallVector<Value> &changed,
                                    Operation *op) {
  for (Value value : values) {
    if (!isa<RankedTensorType>(value.getType()))
      continue;
    bool hasChanged = false;
    for (auto encoding : info.encodings) {
      Attribute dstEncoding;
      bool derived = info.derivedEncodings.contains(encoding);
      if (isa<ConvertLayoutOp>(op)) {
        // Try to remove the convert by making the dst encoding match the source
        // encoding.
        dstEncoding = encoding;
      } else {
        dstEncoding = inferDstEncoding(op, encoding);
        // inferDstEncoding cannot expand a blocked (non-slice) source. Directly
        // inside a loop body, where the convert this avoids would run every
        // iteration, synthesize the parent the source is a slice of.
        if (auto expandOp = dyn_cast<ExpandDimsOp>(op);
            expandOp && !dstEncoding && enableEnhance &&
            isa<scf::ForOp, scf::WhileOp>(op->getParentOp())) {
          dstEncoding = getExpandDimsParentEncoding(expandOp, encoding);
          derived = true;
        }
      }
      if (dstEncoding) {
        if (enableEnhance && narrowsScanAxis(value, dstEncoding))
          continue;
        auto &layoutInfo = layouts[value];
        // An encoding is derived only while every path to it is derived.
        if (layoutInfo.encodings.insert(dstEncoding)) {
          hasChanged = true;
          if (derived)
            layoutInfo.derivedEncodings.insert(dstEncoding);
        } else if (!derived) {
          hasChanged |= layoutInfo.derivedEncodings.remove(dstEncoding);
        }
        if (info.isHard(encoding) && !derived)
          hasChanged |= layoutInfo.hardEncodings.insert(dstEncoding);
      }
    }
    if (hasChanged)
      changed.push_back(value);
  }
}

static bool isBackwardPropagationForwardUser(Operation *op);
static void
collectUseTargets(OpOperand &use, Attribute enc,
                  SmallVectorImpl<std::pair<Value, Attribute>> &targets);

SmallVector<Value> LayoutPropagation::propagateToUsers(Value value,
                                                       LayoutInfo &info) {
  SmallVector<Value> changed;
  bool restrictToBackwardLocalChain = backwardTouchedValues.contains(value);
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    if (restrictToBackwardLocalChain && !isBackwardPropagationForwardUser(user))
      continue;
    if (auto forOp = dyn_cast<scf::ForOp>(user)) {
      Value arg = forOp.getTiedLoopRegionIterArg(&use);
      Value result = forOp.getTiedLoopResult(&use);
      setEncoding({arg, result}, info, changed, user);
      continue;
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(user)) {
      Value arg = whileOp.getBeforeArguments()[use.getOperandNumber()];
      setEncoding({arg}, info, changed, user);
      continue;
    }
    if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
      auto parent = yieldOp->getParentOp();
      SmallVector<Value> valuesToPropagate;
      if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(parent))
        valuesToPropagate.push_back(parent->getResult(use.getOperandNumber()));
      if (auto forOp = dyn_cast<scf::ForOp>(parent))
        valuesToPropagate.push_back(
            forOp.getRegionIterArg(use.getOperandNumber()));
      if (auto whileOp = dyn_cast<scf::WhileOp>(parent))
        valuesToPropagate.push_back(
            whileOp.getBeforeArguments()[use.getOperandNumber()]);
      if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(parent))
        setEncoding(valuesToPropagate, info, changed, user);
      continue;
    }
    if (auto conditionOp = dyn_cast<scf::ConditionOp>(user)) {
      auto whileOp = cast<scf::WhileOp>(conditionOp->getParentOp());
      // Skip arg 0 as it is the condition.
      unsigned argIndex = use.getOperandNumber() - 1;
      Value afterArg = whileOp.getAfterArguments()[argIndex];
      Value result = whileOp->getResult(argIndex);
      setEncoding({afterArg, result}, info, changed, user);
      continue;
    }
    if (isPassthroughWaitLikeOp(user)) {
      unsigned opIndex = use.getOperandNumber();
      Value result = user->getResult(opIndex);
      setEncoding(result, info, changed, user);
      continue;
    }
    if (auto gatherOp = dyn_cast<GatherOp>(user)) {
      // Propagate the layout through the indices only, and if the layout does
      // not have an efficient layout set.
      if (!gatherOp.getEfficientLayout() &&
          &use == &gatherOp.getIndicesMutable()) {
        setEncoding(gatherOp.getResult(), info, changed, user);
        continue;
      }
    }
    if (user->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
        user->hasTrait<OpTrait::Elementwise>() ||
        isa<ReduceOp, ExpandDimsOp, ReshapeOp, TransOp, JoinOp, SplitOp,
            ConvertLayoutOp>(user)) {
      setEncoding(user->getResults(), info, changed, user);
      continue;
    }
  }
  if (restrictToBackwardLocalChain)
    backwardTouchedValues.insert(changed.begin(), changed.end());
  return changed;
}

void LayoutPropagation::propagateLayout() {
  SmallVector<Value> queue;
  for (auto it : layouts) {
    queue.push_back(it.first);
  }
  while (!queue.empty()) {
    Value currentValue = queue.back();
    LayoutInfo info = layouts[currentValue];
    queue.pop_back();
    SmallVector<Value> changed = propagateToUsers(currentValue, info);

    LLVM_DEBUG({
      DBGS() << "propagateLayout considering " << currentValue << ", which has "
             << info.encodings.size() << " candidate encoding(s):\n";
      for (Attribute encoding : info.encodings)
        DBGS() << "  " << encoding << "\n";
      DBGS() << "changed: " << changed.size() << "\n";
    });

    queue.insert(queue.end(), changed.begin(), changed.end());
  }
}

static bool hasSingleUse(Value value) {
  unsigned numUses = 0;
  for (OpOperand &use : value.getUses()) {
    (void)use;
    if (++numUses > 1)
      return false;
  }
  return numUses == 1;
}

static bool isFrozenLayoutValue(Value value) {
  Operation *defOp = value.getDefiningOp();
  return !defOp || isLayoutAnchor(defOp);
}

static bool isInsideStructuredControlFlow(Operation *op) {
  return op->getParentOfType<scf::ForOp>() ||
         op->getParentOfType<scf::WhileOp>() ||
         op->getParentOfType<scf::IfOp>();
}

static bool canCreateBackwardLayout(Value value);
static bool isSmallComponentForbiddenOp(Operation *op);
static bool isSmallComponentRetaggable(Value value);
static bool isExpensiveMathOp(Operation *op);
static bool isSliceEncoding(Attribute encoding);
static bool isEncodingUniformPureOp(Operation *op);
static bool preservesWritebackMemoryAccess(RankedTensorType ptrType,
                                           RankedTensorType valueType,
                                           Attribute targetEncoding,
                                           bool allowNarrowerContiguity);
static unsigned getContigAlongMemoryOrder(RankedTensorType type);
static bool isOrderIndifferentAccess(ModuleAxisInfoAnalysis *axisInfo,
                                     Value ptr);
static bool widensPastVectorAccess(ModuleAxisInfoAnalysis *axisInfo, Value ptr,
                                   Value mask, Type elementType,
                                   Attribute targetEncoding);
static bool convertResultReachesAnotherConvert(ConvertLayoutOp convertOp);

// Seed backward propagation onto `value`; only non-frozen local producers with
// a blocked encoding qualify. A fresh entry is primed with the current encoding
// and recorded in backwardCreatedValues so the later forward pass treats it as
// a local candidate rather than an anchor.
LayoutPropagation::LayoutInfo *
LayoutPropagation::getOrCreateBackwardLayout(Value value) {
  Attribute encoding = getTensorEncoding(value);
  if (!isa_and_nonnull<BlockedEncodingAttr>(encoding) ||
      !canCreateBackwardLayout(value))
    return nullptr;

  auto &entry = layouts[value];
  if (entry.encodings.empty()) {
    entry.encodings.insert(encoding);
    backwardCreatedValues.insert(value);
  }
  return &entry;
}

// The conversion-only model does not price the changed lowering of a scalar
// logarithm. Preserve its scalar lane grouping on MUSA when a writeback layout
// would widen it to two lanes, in both backward and component proposals.
static bool widensScalarLog(Value value, Attribute encoding) {
  if (!value.getDefiningOp<math::LogOp>())
    return false;
  auto src = dyn_cast_or_null<BlockedEncodingAttr>(getTensorEncoding(value));
  auto dst = dyn_cast_or_null<BlockedEncodingAttr>(encoding);
  return src && dst && src.getSizePerThread().size() == 1 &&
         dst.getSizePerThread().size() == 1 && src.getSizePerThread()[0] == 1 &&
         dst.getSizePerThread()[0] == 2;
}

// Reject choosing or proposing a layout for a tt.scan that narrows
// sizePerThread along the scan axis relative to the widest blocked candidate
// already propagated to the scan (e.g. spt=[4] -> [1]). Shrinking
// sizePerThread[axis] multiplies inter-thread warp-scan / shared-memory passes
// and scalarizes upstream loads feeding the scan.
bool LayoutPropagation::narrowsScanAxis(Value value, Attribute encoding) const {
  auto scanOp = value.getDefiningOp<ScanOp>();
  if (!scanOp)
    return false;
  auto dst = dyn_cast_or_null<BlockedEncodingAttr>(encoding);
  if (!dst)
    return false;
  unsigned axis = scanOp.getAxis();
  auto dstSpt = dst.getSizePerThread();
  if (axis >= dstSpt.size())
    return false;
  unsigned maxSpt = 0;
  if (auto src =
          dyn_cast_or_null<BlockedEncodingAttr>(getTensorEncoding(value)))
    if (axis < src.getSizePerThread().size())
      maxSpt = std::max(maxSpt, src.getSizePerThread()[axis]);
  if (auto it = layouts.find(value); it != layouts.end()) {
    for (Attribute cand : it->second.encodings) {
      if (auto blk = dyn_cast_or_null<BlockedEncodingAttr>(cand))
        if (axis < blk.getSizePerThread().size())
          maxSpt = std::max(maxSpt, blk.getSizePerThread()[axis]);
    }
  }
  return dstSpt[axis] < maxSpt;
}

// MUSA LLVM lowers tensor-valued 64-bit integer div/rem inside scf.for into
// inline bit-by-bit software division loops (udiv-do-while). Widening
// sizePerThread across such a loop multiplies the intra-warp lane value span
// (e.g. 32 -> 256), increasing software-division trip counts and warp
// divergence even when a single post-loop convert_layout is removed.
static bool loopContainsTensorI64DivRem(scf::ForOp forOp) {
  bool found = false;
  forOp.getBody()->walk([&](Operation *op) {
    if (!isa<arith::DivSIOp, arith::DivUIOp, arith::RemSIOp, arith::RemUIOp>(
            op))
      return WalkResult::advance();
    if (auto tensorTy =
            dyn_cast<RankedTensorType>(op->getResult(0).getType())) {
      if (tensorTy.getElementType().isInteger(64)) {
        found = true;
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return found;
}

bool LayoutPropagation::addBackwardEncoding(Value target, Attribute encoding) {
  if (!encoding || conflictsWithHardEncoding(target, encoding) ||
      narrowsScanAxis(target, encoding))
    return false;
  LayoutInfo *entry = getOrCreateBackwardLayout(target);
  if (!entry)
    return false;
  bool inserted = entry->encodings.insert(encoding);
  if (inserted)
    backwardTouchedValues.insert(target);
  return inserted;
}

bool LayoutPropagation::addSmallComponentEncoding(Value target,
                                                  Attribute encoding) {
  Attribute originalEncoding = getTensorEncoding(target);
  if (!encoding || !originalEncoding ||
      conflictsWithHardEncoding(target, encoding))
    return false;
  auto &entry = layouts[target];
  if (entry.encodings.empty())
    entry.encodings.insert(originalEncoding);
  bool inserted = entry.encodings.insert(encoding);
  smallComponentPreferredEncoding[target] = encoding;
  return inserted;
}

bool LayoutPropagation::addProposalValue(Proposal &proposal, Value target,
                                         Attribute encoding) const {
  if (conflictsWithHardEncoding(target, encoding) ||
      widensScalarLog(target, encoding) || narrowsScanAxis(target, encoding))
    return false;
  if (!encoding || !getTensorEncoding(target))
    return false;
  auto [it, inserted] = proposal.insert({target, encoding});
  if (!inserted)
    return it->second == encoding;
  return true;
}

// Defined next to getContigAlongMemoryOrder. Producer-closure collection is
// earlier in the file, so keep the declaration here with the proposal helpers.
static bool isInexactIntToFpContiguityBoundary(Value value,
                                               Attribute candidateEncoding);

Attribute LayoutPropagation::getProposalEncoding(const Proposal &proposal,
                                                 Value value) const {
  if (auto it = proposal.find(value); it != proposal.end())
    return it->second;
  if (auto preferred = smallComponentPreferredEncoding.lookup(value))
    return preferred;
  auto layoutIt = layouts.find(value);
  if (layoutIt == layouts.end() || layoutIt->second.encodings.empty())
    return getTensorEncoding(value);
  const LayoutInfo &info = layoutIt->second;
  if (info.encodings.size() == 1)
    return *info.encodings.begin();
  // Predict the resolveConflicts outcome for a multi-candidate value no
  // proposal touches: mirror the legacy preference (blocked for memory ops, MMA
  // otherwise) rather than the worklist-dependent first candidate, so the cost
  // model sees the convert that will materialize on the real boundary.
  Operation *defOp = value.getDefiningOp();
  bool isLoadOrStore =
      defOp && isa<LoadOp, StoreOp, AtomicRMWOp, AtomicCASOp>(defOp);
  for (Attribute encoding : info.encodings) {
    if ((isLoadOrStore && isa<BlockedEncodingAttr>(encoding)) ||
        (!isLoadOrStore && isa<MmaEncodingTrait>(encoding)))
      return encoding;
  }
  return *info.encodings.begin();
}

// Recursively gather `target`'s producer chain into `proposal`, all retagged to
// `encoding`, recursing through encoding-transferring producers (elementwise,
// broadcast, expand_dims, reshape, single-input scan, loop-carried values) and
// pairing loop-carried values with their result/init/yield. Returns false when
// any producer cannot be safely retagged (anchor, forbidden op, failed source
// inference, access-pattern-breaking load, depth exhaustion).
bool LayoutPropagation::collectProducerClosure(Proposal &proposal, Value target,
                                               Attribute encoding, int depth,
                                               bool stopAtConvertSrc,
                                               bool allowBlockArgs) const {
  if (depth <= 0)
    return false;
  // A value already in the proposal has its producer chain collected (or in
  // collection by an enclosing frame). This both deduplicates shared chains
  // and terminates loop-carried cycles (iter arg -> yield -> iter arg).
  if (auto it = proposal.find(target); it != proposal.end())
    return it->second == encoding;

  // A backend may observe different rounding when an inexact integer-to-float
  // conversion changes its per-thread contiguous width. If the old and proposed
  // layouts own the same supported number of elements per thread, the backend
  // can preserve that conversion width explicitly during lowering; keep
  // collecting the producer chain and mark the conversion only after the
  // proposal commits. Otherwise treat the result as a proposal boundary.
  // Integer domains that fit exactly in the destination significand (for
  // example i1 -> f32) are layout-independent and need neither path.
  if (isInexactIntToFpContiguityBoundary(target, encoding))
    return true;
  if (!addProposalValue(proposal, target, encoding))
    return false;

  // A loop-carried value is retagged together with its paired loop result,
  // init value and yielded value so the loop signature stays consistent.
  auto collectLoopCarried = [&](scf::ForOp forOp, unsigned resultNumber) {
    Value regionArg = forOp.getRegionIterArg(resultNumber);
    Value result = forOp.getResult(resultNumber);
    if (auto resTy = dyn_cast<RankedTensorType>(result.getType())) {
      if (getContigAlongMemoryOrder(resTy.cloneWithEncoding(encoding)) >
              getContigAlongMemoryOrder(resTy) &&
          loopContainsTensorI64DivRem(forOp))
        return false;
    }
    if (!addProposalValue(proposal, regionArg, encoding) ||
        !addProposalValue(proposal, result, encoding))
      return false;
    if (!collectProducerClosure(proposal, forOp.getInitArgs()[resultNumber],
                                encoding, depth - 1, stopAtConvertSrc,
                                allowBlockArgs))
      return false;
    auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
    return collectProducerClosure(proposal, yieldOp.getOperand(resultNumber),
                                  encoding, depth - 1, stopAtConvertSrc,
                                  /*allowBlockArgs=*/true);
  };

  Operation *defOp = target.getDefiningOp();
  if (!defOp) {
    auto blockArg = cast<BlockArgument>(target);
    if (auto forOp = dyn_cast<scf::ForOp>(blockArg.getOwner()->getParentOp())) {
      unsigned numIndVars = forOp.getNumInductionVars();
      if (blockArg.getArgNumber() >= numIndVars)
        return collectLoopCarried(forOp, blockArg.getArgNumber() - numIndVars);
    }
    return allowBlockArgs;
  }
  // A single-input scan preserves the encoding (tt.scan is
  // SameOperandsAndResultEncoding, its combine region only sees scalars), so it
  // can be retagged with its input chain. Multi-operand scans stay anchors.
  if (auto scanOp = dyn_cast<ScanOp>(defOp)) {
    if (scanOp.getSrcs().size() != 1)
      return false;
    return collectProducerClosure(proposal, scanOp.getSrcs()[0], encoding,
                                  depth - 1, stopAtConvertSrc, allowBlockArgs);
  }
  if (isSmallComponentForbiddenOp(defOp))
    return false;
  if (isa<StoreOp>(defOp))
    return false;
  if (auto forOp = dyn_cast<scf::ForOp>(defOp)) {
    auto result = dyn_cast<OpResult>(target);
    if (!result || result.getOwner() != forOp)
      return false;
    return collectLoopCarried(forOp, result.getResultNumber());
  }

  if (isa<scf::WhileOp>(defOp))
    return false;

  // A conditionally produced value is retagged together with both branch
  // yields so the scf.if signature stays consistent.
  if (auto ifOp = dyn_cast<scf::IfOp>(defOp)) {
    unsigned resultNumber = cast<OpResult>(target).getResultNumber();
    return collectProducerClosure(
               proposal, ifOp.thenYield().getOperand(resultNumber), encoding,
               depth - 1, stopAtConvertSrc, allowBlockArgs) &&
           collectProducerClosure(
               proposal, ifOp.elseYield().getOperand(resultNumber), encoding,
               depth - 1, stopAtConvertSrc, allowBlockArgs);
  }

  if (auto loadOp = dyn_cast<LoadOp>(defOp)) {
    auto ptrType = dyn_cast<RankedTensorType>(loadOp.getPtr().getType());
    auto resultType = dyn_cast<RankedTensorType>(loadOp.getType());
    bool inLoop = defOp->getParentOfType<scf::ForOp>() != nullptr ||
                  defOp->getParentOfType<scf::WhileOp>() != nullptr;
    // On MUSA LLVM, widening a loop-resident scalar bf16 load (contig 1 -> >1)
    // does not vectorize to v2bf16 when feeding bfloat162float; it emits serial
    // 16-bit scalar loads while halving warp coalescing lanes. Reject such
    // loop-resident bf16 widening while preserving fp16 vectorization.
    if (inLoop && resultType && resultType.getElementType().isBF16() &&
        getContigAlongMemoryOrder(resultType) == 1 &&
        getContigAlongMemoryOrder(resultType.cloneWithEncoding(encoding)) > 1)
      return false;
    // Retag an expensive (coalesced) load only when the new layout keeps its
    // global access pattern (same fastest dimension, no lost contiguity). An
    // access with no contiguity to preserve may reorder freely, but only
    // outside loops: reshaping a loop-resident scatter stream degrades it.
    if (isExpensiveLoadOrStore(defOp)) {
      if (!preservesWritebackMemoryAccess(ptrType, resultType, encoding,
                                          /*allowNarrowerContiguity=*/false) &&
          (inLoop ||
           !isOrderIndifferentAccess(axisInfoAnalysis, loadOp.getPtr())))
        return false;
      if (resultType && widensPastVectorAccess(
                            axisInfoAnalysis, loadOp.getPtr(), loadOp.getMask(),
                            resultType.getElementType(), encoding))
        return false;
    }
    Attribute srcEncoding = inferSrcEncoding(defOp, encoding);
    if (!srcEncoding)
      return false;
    for (OpOperand &operand : loadOp->getOpOperands()) {
      Value operandValue = operand.get();
      if (!isa<RankedTensorType>(operandValue.getType()))
        continue;
      if (operandValue.getDefiningOp() &&
          isLayoutAnchor(operandValue.getDefiningOp()))
        return false;
      if (!collectProducerClosure(proposal, operandValue, srcEncoding,
                                  depth - 1, stopAtConvertSrc, allowBlockArgs))
        return false;
    }
    return true;
  }

  if (auto expandOp = dyn_cast<ExpandDimsOp>(defOp)) {
    Attribute srcEncoding = inferSrcEncoding(defOp, encoding);
    if (!srcEncoding)
      return false;
    return collectProducerClosure(proposal, expandOp.getSrc(), srcEncoding,
                                  depth - 1, stopAtConvertSrc, allowBlockArgs);
  }

  if (auto cvtOp = dyn_cast<ConvertLayoutOp>(defOp)) {
    if (stopAtConvertSrc)
      return true;
    Attribute srcEncoding = inferSrcEncoding(defOp, encoding);
    if (!srcEncoding)
      return false;
    return collectProducerClosure(proposal, cvtOp.getSrc(), srcEncoding,
                                  depth - 1, stopAtConvertSrc, allowBlockArgs);
  }

  if (auto broadcastOp = dyn_cast<BroadcastOp>(defOp)) {
    Attribute srcEncoding = inferSrcEncoding(defOp, encoding);
    if (!srcEncoding)
      return false;
    return collectProducerClosure(proposal, broadcastOp.getSrc(), srcEncoding,
                                  depth - 1, stopAtConvertSrc, allowBlockArgs);
  }

  if (defOp->hasTrait<OpTrait::Elementwise>() ||
      defOp->hasTrait<OpTrait::SameOperandsAndResultEncoding>()) {
    Attribute srcEncoding = inferSrcEncoding(defOp, encoding);
    if (!srcEncoding)
      return false;
    for (Value operand : defOp->getOperands()) {
      if (!isa<RankedTensorType>(operand.getType()))
        continue;
      if (!collectProducerClosure(proposal, operand, srcEncoding, depth - 1,
                                  stopAtConvertSrc, allowBlockArgs))
        return false;
    }
    return true;
  }

  if (auto reshapeOp = dyn_cast<ReshapeOp>(defOp)) {
    if (!reshapeOp.getAllowReorder() || reshapeOp.getEfficientLayout())
      return false;
    Attribute srcEncoding = inferSrcEncoding(defOp, encoding);
    if (!srcEncoding)
      return false;
    return collectProducerClosure(proposal, reshapeOp.getSrc(), srcEncoding,
                                  depth - 1, stopAtConvertSrc, allowBlockArgs);
  }

  if (auto gatherOp = dyn_cast<GatherOp>(defOp)) {
    if (gatherOp.getEfficientLayout())
      return false;
    Attribute srcEncoding = inferSrcEncoding(defOp, encoding);
    if (!srcEncoding)
      return false;
    if (!collectProducerClosure(proposal, gatherOp.getSrc(), srcEncoding,
                                depth - 1, stopAtConvertSrc, allowBlockArgs))
      return false;
    if (!collectProducerClosure(proposal, gatherOp.getIndices(), encoding,
                                depth - 1, stopAtConvertSrc, allowBlockArgs))
      return false;
    return true;
  }

  // Encoding-uniform pure ops transfer the layout unchanged onto all their
  // tensor operands.
  if (isEncodingUniformPureOp(defOp)) {
    for (Value operand : defOp->getOperands()) {
      if (!isa<RankedTensorType>(operand.getType()))
        continue;
      if (!collectProducerClosure(proposal, operand, encoding, depth - 1,
                                  stopAtConvertSrc, allowBlockArgs))
        return false;
    }
    return true;
  }

  if (canFoldIntoConversion(defOp, encoding))
    return true;

  return false;
}

// Execution-frequency weight of code nested in `enclosing` (inclusive), by its
// loop depth. This makes the cost model favor removing hot in-loop converts
// over one-shot ones.
static int64_t getScopeLoopFrequencyWeight(Operation *enclosing) {
  constexpr int64_t kLoopIterationWeight = 8;
  constexpr int kMaxWeightedLoopDepth = 3;
  int depth = 0;
  for (Operation *op = enclosing; op && depth < kMaxWeightedLoopDepth;
       op = op->getParentOp())
    if (isa<scf::ForOp, scf::WhileOp>(op))
      ++depth;

  int64_t weight = 1;
  for (int i = 0; i < depth; ++i)
    weight *= kLoopIterationWeight;
  return weight;
}

// Execution-frequency weight for a convert of `value` (converts are inserted
// next to the definition). For an op result the convert lands in the same
// region as the defining op; for a loop-carried block argument it lands inside
// the loop itself.
static int64_t getLoopFrequencyWeight(Value value) {
  if (Operation *defOp = value.getDefiningOp())
    return getScopeLoopFrequencyWeight(defOp->getParentOp());
  return getScopeLoopFrequencyWeight(
      cast<BlockArgument>(value).getOwner()->getParentOp());
}

// Execution-frequency weight of a convert inserted right before `op`.
static int64_t getOpLoopFrequencyWeight(Operation *op) {
  return getScopeLoopFrequencyWeight(op->getParentOp());
}

// Cost of one convert of `value`: its smem round-trip byte estimate (>= 1).
static int64_t getConvertUnitCost(Value value) {
  int64_t cost =
      kConvertCostPerByte *
      getByteCount(value, kConvertMinimumElements, kConvertMinimumElementBits);
  return cost == 0 ? 1 : cost;
}

// Cost-model gate for a Phase 2 proposal: sum the convert cost across every
// proposal value's uses and defining-op operands under the current encodings
// versus the proposed ones (each convert weighted by its loop depth), and
// accept only when the proposal strictly lowers the total.
bool LayoutPropagation::shouldAcceptProposal(const Proposal &proposal) const {
  int64_t beforeCost = 0;
  int64_t afterCost = 0;

  auto getOriginalEncoding = [&](Value value) -> Attribute {
    auto tensorType = dyn_cast<RankedTensorType>(value.getType());
    if (!tensorType)
      return {};
    return tensorType.getEncoding();
  };

  auto getCurrentEncoding = [&](Value value) -> Attribute {
    if (!isa<RankedTensorType>(value.getType()))
      return {};
    Proposal emptyProposal;
    return getProposalEncoding(emptyProposal, value);
  };

  auto getSelectedEncoding = [&](Value value) -> Attribute {
    if (!isa<RankedTensorType>(value.getType()))
      return {};
    return getProposalEncoding(proposal, value);
  };

  auto getCvtCost = [](Value value) -> int64_t {
    return getConvertUnitCost(value) * getLoopFrequencyWeight(value);
  };

  auto countUseCvtCost = [&](Value value, Attribute encoding,
                             bool useProposal) {
    if (!isa<RankedTensorType>(value.getType()))
      return int64_t(0);
    int64_t cost = 0;
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      SmallVector<std::pair<Value, Attribute>> targets;
      collectUseTargets(use, encoding, targets);
      if (targets.empty() &&
          (user->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
           user->hasTrait<OpTrait::SameLoadStoreOperandsEncoding>())) {
        if (useProposal &&
            user->hasTrait<OpTrait::SameLoadStoreOperandsEncoding>()) {
          bool compatible = true;
          for (Value operand : user->getOperands()) {
            if (!isa<RankedTensorType>(operand.getType()))
              continue;
            Attribute operandEncoding = getSelectedEncoding(operand);
            if (!operandEncoding || operandEncoding != encoding) {
              compatible = false;
              break;
            }
          }
          if (compatible)
            continue;
        }
        auto useType = dyn_cast<RankedTensorType>(value.getType());
        if (useType && useType.getEncoding() != encoding)
          cost += getCvtCost(value);
        continue;
      }
      for (auto &[targetVal, dstEnc] : targets) {
        Attribute targetEncoding = useProposal ? getSelectedEncoding(targetVal)
                                               : getCurrentEncoding(targetVal);
        if (!targetEncoding || targetEncoding != dstEnc)
          cost += getCvtCost(value);
      }
    }
    return cost;
  };

  auto countDefOperandCvtCost = [&](Value value, Attribute encoding,
                                    bool useProposal) {
    Operation *defOp = value.getDefiningOp();
    if (!defOp)
      return int64_t(0);
    if (isa<ConvertLayoutOp>(defOp)) {
      Value src = defOp->getOperand(0);
      Attribute srcEncoding =
          useProposal ? getSelectedEncoding(src) : getCurrentEncoding(src);
      if (!srcEncoding || srcEncoding != encoding)
        return getCvtCost(src);
      return int64_t(0);
    }
    if (!isa<ReduceOp, scf::ForOp, scf::WhileOp, scf::IfOp>(defOp))
      return int64_t(0);
    Attribute srcEncoding = inferSrcEncoding(defOp, encoding);
    if (!srcEncoding)
      return int64_t(0);

    int64_t cost = 0;
    for (Value operand : defOp->getOperands()) {
      if (!isa<RankedTensorType>(operand.getType()))
        continue;
      Attribute operandEncoding = useProposal ? getSelectedEncoding(operand)
                                              : getCurrentEncoding(operand);
      if (!operandEncoding || operandEncoding != srcEncoding)
        cost += getCvtCost(operand);
    }
    return cost;
  };

  for (auto &it : proposal) {
    Value value = it.first;
    Attribute encoding = it.second;
    Attribute currentEncoding = getCurrentEncoding(value);
    if (!currentEncoding)
      currentEncoding = getOriginalEncoding(value);
    beforeCost += countUseCvtCost(value, currentEncoding,
                                  /*useProposal=*/false);
    beforeCost += countDefOperandCvtCost(value, currentEncoding,
                                         /*useProposal=*/false);
    afterCost += countUseCvtCost(value, encoding, /*useProposal=*/true);
    afterCost += countDefOperandCvtCost(value, encoding,
                                        /*useProposal=*/true);
  }

  return afterCost < beforeCost;
}

// Count the convert_layout ops a proposal collapses: a convert whose source and
// result encodings become equal under the proposal but differed originally.
int LayoutPropagation::countConvertsRemovedByProposal(
    const Proposal &proposal) const {
  int removed = 0;
  for (auto &it : proposal) {
    Value value = it.first;
    auto cvtOp = dyn_cast_or_null<ConvertLayoutOp>(value.getDefiningOp());
    if (!cvtOp)
      continue;

    Attribute originalSrcEncoding = getTensorEncoding(cvtOp.getSrc());
    Attribute originalResultEncoding = getTensorEncoding(cvtOp.getResult());
    if (!originalSrcEncoding || !originalResultEncoding)
      continue;

    Attribute srcEncoding = getProposalEncoding(proposal, cvtOp.getSrc());
    Attribute resultEncoding = getProposalEncoding(proposal, cvtOp.getResult());
    if (!srcEncoding)
      srcEncoding = originalSrcEncoding;
    if (!resultEncoding)
      resultEncoding = originalResultEncoding;
    if (srcEncoding == resultEncoding &&
        originalSrcEncoding != originalResultEncoding)
      ++removed;
  }
  return removed;
}

// True if the function performs heavy on-chip compute (reduction, scan, atomic
// or matmul). Such kernels are compute-bound, so collapsing converts on a
// scatter store still pays off even when the store widens; a pure data-movement
// or elementwise kernel has no compute anchor to amortize an amplified store
// against.
static bool functionHasComputeAnchors(FuncOp funcOp) {
  bool hasCompute = false;
  funcOp.walk([&](Operation *op) {
    if (isa<ReduceOp, ScanOp, AtomicRMWOp, AtomicCASOp,
            mlir::triton::DotOpInterface>(op))
      hasCompute = true;
  });
  return hasCompute;
}

// Unwrap a blocked encoding directly or through a SliceEncodingAttr parent.
static BlockedEncodingAttr unwrapBlockedEncoding(Attribute enc) {
  if (auto blocked = dyn_cast_or_null<BlockedEncodingAttr>(enc))
    return blocked;
  if (auto slice = dyn_cast_or_null<SliceEncodingAttr>(enc))
    return dyn_cast_or_null<BlockedEncodingAttr>(slice.getParent());
  return {};
}

// True if switching a 2D+ blocked tensor (or a slice of one) from `baseEnc` to
// `candEnc` either collapses warp/CTA thread distribution on the original
// fastest axis down to a single thread (serializing the whole inner row/column
// into registers, e.g. [2, 16] or [4, 8] or [1, 32] -> [32, 1]) or, on a true
// multi-dimensional tile (>= 2 non-unit dims), strictly increases per-thread
// register footprint by reducing active parallel threads.
static bool collapsesFastAxisParallelism(RankedTensorType type,
                                         Attribute baseEnc, Attribute candEnc) {
  if (!type || !baseEnc || !candEnc || baseEnc == candEnc)
    return false;
  BlockedEncodingAttr base = unwrapBlockedEncoding(baseEnc);
  BlockedEncodingAttr cand = unwrapBlockedEncoding(candEnc);
  if (!base || !cand)
    return false;
  ArrayRef<unsigned> baseOrder = base.getOrder();
  if (baseOrder.size() < 2 || cand.getThreadsPerWarp().size() < 2)
    return false;
  unsigned fastDim = baseOrder.front();
  if (fastDim >= base.getThreadsPerWarp().size() ||
      fastDim >= cand.getThreadsPerWarp().size())
    return false;
  int64_t baseThreads = int64_t(base.getThreadsPerWarp()[fastDim]) *
                        base.getWarpsPerCTA()[fastDim];
  int64_t candThreads = int64_t(cand.getThreadsPerWarp()[fastDim]) *
                        cand.getWarpsPerCTA()[fastDim];
  if (baseThreads > 1 && candThreads == 1)
    return true;
  // For genuine 2D+ tiles (at least two non-unit dimensions; excluding 1xN
  // broadcast vectors such as addmv's 1x128 operand), reject increasing
  // per-thread register footprint.
  unsigned nonUnitDims = 0;
  for (int64_t dim : type.getShape())
    if (dim > 1)
      ++nonUnitDims;
  if (nonUnitDims >= 2 && isa<BlockedEncodingAttr>(baseEnc) &&
      isa<BlockedEncodingAttr>(candEnc) &&
      getTotalElemsPerThread(type.cloneWithEncoding(candEnc)) >
          getTotalElemsPerThread(type.cloneWithEncoding(baseEnc)))
    return true;
  return false;
}

bool LayoutPropagation::proposalCollapsesFastAxisParallelism(
    const Proposal &proposal) const {
  for (auto &it : proposal) {
    auto tensorType = dyn_cast<RankedTensorType>(it.first.getType());
    if (!tensorType)
      continue;
    Attribute candEnc = it.second;
    if (collapsesFastAxisParallelism(tensorType, tensorType.getEncoding(),
                                     candEnc))
      return true;
    if (auto layoutIt = layouts.find(it.first); layoutIt != layouts.end()) {
      for (Attribute baseEnc : layoutIt->second.encodings) {
        if (layoutIt->second.derivedEncodings.contains(baseEnc))
          continue;
        if (collapsesFastAxisParallelism(tensorType, baseEnc, candEnc))
          return true;
        break;
      }
    }
  }
  return false;
}

// Count distinct stores whose retag raises per-thread contiguity beyond what
// the real address pattern supports, turning each thread's single scattered
// access into sizePerThread scattered ones.
int LayoutPropagation::countAmplifiedScatterStores(
    const Proposal &proposal) const {
  llvm::SmallDenseSet<Operation *, 4> amplifiedStores;
  for (auto &it : proposal) {
    for (Operation *user : it.first.getUsers()) {
      auto storeOp = dyn_cast<StoreOp>(user);
      if (!storeOp || amplifiedStores.contains(storeOp))
        continue;
      auto ptrType = dyn_cast<RankedTensorType>(storeOp.getPtr().getType());
      if (!ptrType || !ptrType.getEncoding())
        continue;
      Attribute targetEncoding =
          getProposalEncoding(proposal, storeOp.getPtr());
      if (!targetEncoding || targetEncoding == ptrType.getEncoding())
        continue;
      unsigned targetContig =
          getContigAlongMemoryOrder(ptrType.cloneWithEncoding(targetEncoding));
      unsigned currentContig = getContigAlongMemoryOrder(ptrType);
      if (targetContig <= currentContig)
        continue;
      // The raise is genuine only when the addresses really are contiguous
      // for at least the new per-thread width.
      int64_t realContig = 1;
      if (axisInfoAnalysis) {
        if (AxisInfo *info = axisInfoAnalysis->getAxisInfo(storeOp.getPtr())) {
          SmallVector<unsigned> order = getOrderForMemory(ptrType);
          if (!order.empty())
            realContig = std::min<int64_t>(info->getContiguity(order.front()),
                                           ptrType.getDimSize(order.front()));
        }
      }
      if (int64_t(targetContig) > realContig)
        amplifiedStores.insert(storeOp);
    }
  }
  return static_cast<int>(amplifiedStores.size());
}

// Complement of proposalAmplifiesScatterStore: reject a retag that widens a
// contiguous (coalesced) store past what its alignment can vectorize, so the
// extra per-thread elements stay scalar and stride the warp apart. A genuine
// scatter has no coalescing to lose and is left alone.
bool LayoutPropagation::proposalDecoalescesContiguousStore(
    const Proposal &proposal) const {
  if (!axisInfoAnalysis)
    return false;
  for (auto &it : proposal) {
    for (Operation *user : it.first.getUsers()) {
      auto storeOp = dyn_cast<StoreOp>(user);
      if (!storeOp)
        continue;
      auto ptrType = dyn_cast<RankedTensorType>(storeOp.getPtr().getType());
      if (!ptrType || !ptrType.getEncoding())
        continue;
      Attribute targetEncoding =
          getProposalEncoding(proposal, storeOp.getPtr());
      if (!targetEncoding || targetEncoding == ptrType.getEncoding())
        continue;
      unsigned targetContig =
          getContigAlongMemoryOrder(ptrType.cloneWithEncoding(targetEncoding));
      unsigned currentContig = getContigAlongMemoryOrder(ptrType);
      if (targetContig <= currentContig)
        continue;
      SmallVector<unsigned> order = getOrderForMemory(ptrType);
      if (order.empty())
        continue;
      AxisInfo *info = axisInfoAnalysis->getAxisInfo(storeOp.getPtr());
      if (!info)
        continue;
      // Only a store contiguous past the current width was coalesced; a scatter
      // has nothing to lose.
      int64_t rawContig = std::min<int64_t>(info->getContiguity(order.front()),
                                            ptrType.getDimSize(order.front()));
      if (rawContig <= currentContig)
        continue;
      // The store lowering needs both aligned addresses and a uniform
      // predicate across the vector. A wider register run cannot bypass
      // either limit.
      unsigned width = axisInfoAnalysis->getAlignment(storeOp.getPtr());
      if (Value mask = storeOp.getMask())
        width = std::min(width, axisInfoAnalysis->getMaskAlignment(mask));
      if (targetContig > width)
        return true;
    }
  }
  return false;
}

// A scan whose tensor operands and results are all retagged together by the
// proposal keeps a consistent layout (tt.scan is encoding-preserving and its
// combine region only sees scalars); it does not anchor the component the way
// a reduction or a partially covered scan does.
static bool
isScanFullyInProposal(Operation *op,
                      const llvm::MapVector<Value, Attribute> &proposal) {
  auto scanOp = dyn_cast<ScanOp>(op);
  if (!scanOp)
    return false;
  auto covered = [&](Value value) {
    return !isa<RankedTensorType>(value.getType()) || proposal.count(value);
  };
  return llvm::all_of(scanOp->getOperands(), covered) &&
         llvm::all_of(scanOp->getResults(), covered);
}

bool LayoutPropagation::proposalTouchesReductionOrScan(
    const Proposal &proposal) const {
  auto isInProposal = [&](Value value) {
    return proposal.find(value) != proposal.end();
  };

  DenseSet<Value> visited;
  SmallVector<Value> queue;
  for (auto &it : proposal) {
    Value value = it.first;
    Operation *defOp = value.getDefiningOp();
    if (isa_and_nonnull<ReduceOp, ScanOp>(defOp) &&
        !isScanFullyInProposal(defOp, proposal))
      return true;
    queue.push_back(value);
  }

  while (!queue.empty()) {
    Value value = queue.pop_back_val();
    if (!visited.insert(value).second)
      continue;

    for (Operation *user : value.getUsers()) {
      if (isa<ReduceOp, ScanOp>(user) && !isScanFullyInProposal(user, proposal))
        return true;
      if (isLayoutAnchor(user) ||
          isa<scf::ForOp, scf::WhileOp, scf::IfOp>(user))
        continue;
      if (!(user->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
            user->hasTrait<OpTrait::Elementwise>() ||
            isa<ExpandDimsOp, ReshapeOp, TransOp, JoinOp, SplitOp,
                ConvertLayoutOp>(user)))
        continue;
      for (Value result : user->getResults()) {
        if (!isa<RankedTensorType>(result.getType()))
          continue;
        if (!isInProposal(result))
          queue.push_back(result);
      }
    }
  }

  return false;
}

bool LayoutPropagation::proposalDirectlyTouchesReductionOrScan(
    const Proposal &proposal) const {
  for (auto &it : proposal) {
    Value value = it.first;
    Operation *defOp = value.getDefiningOp();
    if (isa_and_nonnull<ReduceOp, ScanOp>(defOp) &&
        !isScanFullyInProposal(defOp, proposal))
      return true;
    for (Operation *user : value.getUsers())
      if (isa<ReduceOp, ScanOp>(user) && !isScanFullyInProposal(user, proposal))
        return true;
  }
  return false;
}

bool LayoutPropagation::proposalHasOnlyPairedForBlockArgs(
    const Proposal &proposal) const {
  for (auto &it : proposal) {
    auto blockArg = dyn_cast<BlockArgument>(it.first);
    if (!blockArg)
      continue;

    auto forOp = dyn_cast<scf::ForOp>(blockArg.getOwner()->getParentOp());
    if (!forOp)
      return false;
    unsigned argNumber = blockArg.getArgNumber();
    if (argNumber == 0)
      return false;
    unsigned iterArgNumber = argNumber - 1;
    if (iterArgNumber >= forOp.getNumResults())
      return false;

    Value result = forOp.getResult(iterArgNumber);
    auto resultIt = proposal.find(result);
    if (resultIt == proposal.end() || resultIt->second != it.second)
      return false;
  }
  return true;
}

// Conservatively skip a rank-1 loop-carried accumulator chain that writes a
// 16-bit-float scalar side output. Its retag payoff hinges on backend
// scheduling that the cost model cannot see, so it is left on its current
// layout; full-tensor and f32 side outputs are not affected.
bool LayoutPropagation::proposalHasRiskyScalarSideOutput(
    const Proposal &proposal) const {
  auto hasRankOneLoopCarriedValue = [&]() {
    for (auto &it : proposal) {
      Value value = it.first;
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (!type || type.getRank() != 1)
        continue;

      if (auto blockArg = dyn_cast<BlockArgument>(value)) {
        auto forOp = dyn_cast<scf::ForOp>(blockArg.getOwner()->getParentOp());
        if (forOp && blockArg.getArgNumber() > 0)
          return true;
        continue;
      }

      if (auto result = dyn_cast<OpResult>(value))
        if (isa<scf::ForOp>(result.getOwner()))
          return true;
    }
    return false;
  };

  if (!hasRankOneLoopCarriedValue())
    return false;

  // Walk forward from the proposal to find a scalar f16 writeback (a scalar
  // carries no layout, so this is purely a marker for the kernel family
  // described above, not a layout-correctness condition).
  DenseSet<Value> visited;
  SmallVector<Value> queue;
  for (auto &it : proposal)
    queue.push_back(it.first);

  while (!queue.empty()) {
    Value value = queue.pop_back_val();
    if (!visited.insert(value).second)
      continue;

    for (Operation *user : value.getUsers()) {
      if (auto truncOp = dyn_cast<arith::TruncFOp>(user)) {
        // Match only a per-row *scalar* 16-bit side output (f16/bf16 share the
        // same register tiling); a full-tensor 16-bit output is the profitable
        // case and must not match, hence the scalar requirement.
        Type outType = truncOp.getOut().getType();
        if (!isa<RankedTensorType>(outType) &&
            (outType.isF16() || outType.isBF16())) {
          for (Operation *truncUser : truncOp.getOut().getUsers())
            if (isa<StoreOp>(truncUser))
              return true;
        }
        continue;
      }

      if (isa<StoreOp>(user))
        continue;

      if (!(user->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
            user->hasTrait<OpTrait::Elementwise>() ||
            isa<ExpandDimsOp, ReshapeOp, TransOp, JoinOp, SplitOp, ReduceOp,
                ConvertLayoutOp>(user)))
        continue;
      if (isLayoutAnchor(user) && !isa<ReduceOp, ReshapeOp>(user))
        continue;

      for (Value result : user->getResults())
        queue.push_back(result);
    }
  }

  return false;
}

bool LayoutPropagation::proposalHasRankChangingLayoutBridge(
    const Proposal &proposal) const {
  bool hasRankChangingProducer = false;
  bool hasLayoutBridgeConvert = false;

  for (auto &it : proposal) {
    Value value = it.first;
    Operation *defOp = value.getDefiningOp();
    if (!defOp)
      continue;

    if (isa<ExpandDimsOp, BroadcastOp>(defOp)) {
      auto resultType = dyn_cast<RankedTensorType>(value.getType());
      bool changesShape =
          llvm::any_of(defOp->getOperands(), [&](Value operand) {
            auto operandType = dyn_cast<RankedTensorType>(operand.getType());
            return operandType && resultType &&
                   operandType.getShape() != resultType.getShape();
          });
      hasRankChangingProducer |= changesShape;
    }

    if (auto cvtOp = dyn_cast<ConvertLayoutOp>(defOp)) {
      Attribute srcEncoding = getTensorEncoding(cvtOp.getSrc());
      Attribute resultEncoding = getTensorEncoding(cvtOp.getResult());
      hasLayoutBridgeConvert |= srcEncoding && resultEncoding &&
                                srcEncoding != resultEncoding &&
                                isa<DistributedEncodingTrait>(srcEncoding) &&
                                isa<DistributedEncodingTrait>(resultEncoding);
    }
  }

  return hasRankChangingProducer && hasLayoutBridgeConvert;
}

bool LayoutPropagation::commitProposal(const Proposal &proposal) {
  bool changed = false;
  for (auto &it : proposal) {
    changed |= addSmallComponentEncoding(it.first, it.second);
  }
  return changed;
}

static bool isBackwardPropagationBoundaryOp(Operation *op) {
  return isLayoutAnchor(op) || isPassthroughWaitLikeOp(op) ||
         isa<LoadOp, LocalLoadOp, AtomicRMWOp, AtomicCASOp,
             nvidia_gpu::TMEMLoadOp, DescriptorLoadOp, DescriptorGatherOp,
             ReduceOp, scf::ForOp, scf::WhileOp, scf::IfOp, ReshapeOp, TransOp,
             JoinOp, SplitOp, GatherOp>(op);
}

static bool isBackwardPropagationBoundaryValue(Value value) {
  Operation *defOp = value.getDefiningOp();
  return !defOp || isBackwardPropagationBoundaryOp(defOp);
}

static bool hasBoundaryTensorOperand(Operation *op) {
  for (Value operand : op->getOperands()) {
    if (!isa<RankedTensorType>(operand.getType()))
      continue;
    if (isBackwardPropagationBoundaryValue(operand))
      return true;
  }
  return false;
}

static bool isRegionFreeElementwise(Operation *op) {
  return op->hasTrait<OpTrait::Elementwise>() && op->getNumRegions() == 0;
}

static bool isRegionFreeSameEncoding(Operation *op) {
  return op->hasTrait<OpTrait::SameOperandsAndResultEncoding>() &&
         op->getNumRegions() == 0;
}

// A pure op that keeps all tensor operands and results on one identical
// encoding and shape without declaring an encoding trait (out-of-tree
// pointer-materialization helpers are the common case). It transfers layouts as
// an identity function, so retagging all its tensor operands/results together
// is type-consistent. Ops with encoding traits or transfer functions are
// excluded (handled by the regular propagation rules).
static bool isEncodingUniformPureOp(Operation *op) {
  if (op->getNumRegions() != 0 || !isMemoryEffectFree(op))
    return false;
  if (op->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
      op->hasTrait<OpTrait::Elementwise>() || isa<ConvertLayoutOp>(op))
    return false;

  Attribute encoding;
  ArrayRef<int64_t> shape;
  bool hasTensorResult = false;
  auto accumulate = [&](Type type, bool isResult) {
    auto tensorType = dyn_cast<RankedTensorType>(type);
    if (!tensorType)
      return true; // Non-tensor values do not constrain the encoding.
    if (!tensorType.getEncoding())
      return false;
    if (encoding && (encoding != tensorType.getEncoding() ||
                     shape != tensorType.getShape()))
      return false;
    encoding = tensorType.getEncoding();
    shape = tensorType.getShape();
    hasTensorResult |= isResult;
    return true;
  };
  for (Value operand : op->getOperands())
    if (!accumulate(operand.getType(), /*isResult=*/false))
      return false;
  for (Value result : op->getResults())
    if (!accumulate(result.getType(), /*isResult=*/true))
      return false;
  return hasTensorResult && encoding != nullptr;
}

static bool isBackwardPropagationForwardUser(Operation *op) {
  if (isa<StoreOp, AtomicRMWOp, AtomicCASOp>(op))
    return true;
  return isRegionFreeElementwise(op) || isRegionFreeSameEncoding(op);
}

static bool isBackwardPropagationWritebackUser(Operation *op) {
  return isa<StoreOp, AtomicRMWOp, AtomicCASOp>(op);
}

static bool isBackwardPropagationTailUser(Operation *op, Value input) {
  if (isBackwardPropagationWritebackUser(op))
    return true;
  if (op->getNumRegions() != 0 ||
      isa<ReduceOp, ScanOp, scf::ForOp, scf::WhileOp, scf::IfOp>(op))
    return false;
  if (isBackwardPropagationForwardUser(op))
    return true;

  // Some writeback tails materialize a pointer from an index tensor (e.g.
  // local/shared pointer helpers) before the final atomic. They are not
  // elementwise but preserve the index operand's layout; treat them as
  // tail-only users so they can justify a seed without a general rule.
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  if (!inputType || op->getNumResults() != 1)
    return false;
  auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  return resultType && resultType.getEncoding() == inputType.getEncoding();
}

static bool reachesBackwardPropagationWriteback(Value value, int depth) {
  if (depth < 0 || !hasSingleUse(value))
    return false;

  Operation *user = value.use_begin()->getOwner();
  if (isBackwardPropagationWritebackUser(user))
    return true;
  if (!isBackwardPropagationTailUser(user, value))
    return false;

  SmallVector<Value> tensorResults;
  for (Value result : user->getResults()) {
    if (isa<RankedTensorType>(result.getType()))
      tensorResults.push_back(result);
  }
  if (tensorResults.size() != 1)
    return false;
  return reachesBackwardPropagationWriteback(tensorResults.front(), depth - 1);
}

static bool isBackwardPropagationLocalDef(Operation *op) {
  if (op->getNumRegions() != 0)
    return false;
  if (isBackwardPropagationBoundaryOp(op))
    return false;
  if (hasBoundaryTensorOperand(op))
    return false;
  return true;
}

static bool canCreateBackwardLayout(Value value) {
  if (isFrozenLayoutValue(value))
    return false;
  Operation *defOp = value.getDefiningOp();
  return defOp && isBackwardPropagationLocalDef(defOp);
}

static bool isBackwardPropagationSourceCandidate(Operation *op) {
  if (isInsideStructuredControlFlow(op))
    return false;

  if (isRegionFreeElementwise(op))
    return !hasBoundaryTensorOperand(op);

  if (isRegionFreeSameEncoding(op))
    return !hasBoundaryTensorOperand(op);

  if (auto expandOp = dyn_cast<ExpandDimsOp>(op)) {
    Value src = expandOp.getSrc();
    if (!hasSingleUse(src) || isFrozenLayoutValue(src))
      return false;
    Operation *srcDef = src.getDefiningOp();
    if (!srcDef)
      return false;
    if (isa<ConvertLayoutOp>(srcDef))
      return true;
    if (isRegionFreeElementwise(srcDef))
      return !hasBoundaryTensorOperand(srcDef);
    if (isRegionFreeSameEncoding(srcDef))
      return !hasBoundaryTensorOperand(srcDef);
    return false;
  }

  return false;
}

// A producer cone reaching a tt.reduce within a few transparent hops marks a
// reduce writeback tail. Backward propagation cannot dissolve that boundary
// (the slice parent is pinned by the reduce input), so seeding it only splits
// one convert into two. Those tails belong to Phase 2's cost-modeled
// reduce-tail proposals instead.
static bool producerConeReachesReduce(Value value, int depth) {
  if (depth <= 0)
    return false;
  Operation *def = value.getDefiningOp();
  if (!def)
    return false;
  if (isa<ReduceOp>(def))
    return true;
  if (!(isRegionFreeElementwise(def) || isRegionFreeSameEncoding(def) ||
        isa<ExpandDimsOp, BroadcastOp>(def)))
    return false;
  for (Value operand : def->getOperands())
    if (isa<RankedTensorType>(operand.getType()) &&
        producerConeReachesReduce(operand, depth - 1))
      return true;
  return false;
}

// A convert_layout is a Phase 1b candidate when it is a single-use,
// blocked-to-blocked writeback-tail convert whose source is a non-frozen local
// producer and whose result reaches a store/atomic through a short, single-use
// local chain. This covers cheap cast/index tails without changing reductions,
// scans, anchors, or control-flow-carried values.
static bool producerConeWidensScalarLog(Value value, Attribute encoding,
                                        unsigned depth = 6) {
  if (widensScalarLog(value, encoding))
    return true;
  Operation *op = value.getDefiningOp();
  if (!op || !depth ||
      !(isRegionFreeElementwise(op) || isRegionFreeSameEncoding(op)))
    return false;
  for (Value operand : op->getOperands())
    if (producerConeWidensScalarLog(operand, encoding, depth - 1))
      return true;
  return false;
}

// Reject widening a 1D scalar producer chain (sizePerThread 1->N) for a masked
// bf16 store whose pointer/mask alignment prevents MUSA vectorization (leaving
// scalar align-2 bfloat stores with uncoalesced stride-N writes across lanes,
// e.g. unaligned exponential_). Vectorizable bf16 RNG stores (width >= N, such
// as alpha_dropout/bernoulli_/rand) are unaffected.
static bool
isScalarizedBf16WideningStore(StoreOp store, Attribute srcEnc, Attribute dstEnc,
                              ModuleAxisInfoAnalysis *axisInfoAnalysis) {
  if (!axisInfoAnalysis || !store || !store.getMask())
    return false;
  auto srcBlocked = dyn_cast_or_null<BlockedEncodingAttr>(srcEnc);
  auto dstBlocked = dyn_cast_or_null<BlockedEncodingAttr>(dstEnc);
  if (!srcBlocked || !dstBlocked || srcBlocked.getSizePerThread().size() != 1 ||
      dstBlocked.getSizePerThread().size() != 1 ||
      srcBlocked.getSizePerThread()[0] != 1 ||
      dstBlocked.getSizePerThread()[0] <= 1)
    return false;
  auto storedTy = dyn_cast<RankedTensorType>(store.getValue().getType());
  if (!storedTy || !storedTy.getElementType().isBF16())
    return false;
  unsigned targetVec = static_cast<unsigned>(dstBlocked.getSizePerThread()[0]);
  unsigned width = axisInfoAnalysis->getAlignment(store.getPtr());
  width = std::min(width, axisInfoAnalysis->getMaskAlignment(store.getMask()));
  return width < targetVec;
}

static bool isBackwardPropagationSeedCandidate(
    ConvertLayoutOp cvtOp, ModuleAxisInfoAnalysis *axisInfoAnalysis = nullptr) {
  if (isInsideStructuredControlFlow(cvtOp))
    return false;

  Attribute srcEncoding = getTensorEncoding(cvtOp.getSrc());
  Attribute dstEncoding = getTensorEncoding(cvtOp.getResult());
  auto srcBlocked = dyn_cast_or_null<BlockedEncodingAttr>(srcEncoding);
  auto dstBlocked = dyn_cast_or_null<BlockedEncodingAttr>(dstEncoding);
  if (!srcBlocked || !dstBlocked)
    return false;
  if (isSliceEncoding(srcEncoding) || isSliceEncoding(dstEncoding))
    return false;

  Value src = cvtOp.getSrc();
  // Value, address and mask seeds of the same store must agree: an index seed
  // can otherwise pull the shared RNG producer chain around the value guard.
  if (producerConeWidensScalarLog(src, dstEncoding))
    return false;
  Value tail = cvtOp.getResult();
  for (unsigned depth = 0; depth <= 4 && hasSingleUse(tail); ++depth) {
    Operation *user = *tail.getUsers().begin();
    if (auto store = dyn_cast<StoreOp>(user)) {
      Value stored = store.getValue();
      if (auto cvt = stored.getDefiningOp<ConvertLayoutOp>())
        stored = cvt.getSrc();
      if (producerConeWidensScalarLog(stored, dstEncoding))
        return false;
      if (isScalarizedBf16WideningStore(store, srcEncoding, dstEncoding,
                                        axisInfoAnalysis))
        return false;
      break;
    }
    if (!isBackwardPropagationTailUser(user, tail) ||
        user->getNumResults() != 1)
      break;
    tail = user->getResult(0);
  }
  if (isFrozenLayoutValue(src))
    return false;
  if (!isBackwardPropagationSourceCandidate(src.getDefiningOp()))
    return false;
  if (!hasSingleUse(src) || !hasSingleUse(cvtOp.getResult()))
    return false;

  constexpr int kMaxReduceConeDepth = 5;
  if (producerConeReachesReduce(src, kMaxReduceConeDepth))
    return false;

  constexpr int kMaxBackwardWritebackTailDepth = 4;
  return reachesBackwardPropagationWriteback(cvtOp.getResult(),
                                             kMaxBackwardWritebackTailDepth);
}

SmallVector<Value> LayoutPropagation::propagateToOperands(Value value,
                                                          LayoutInfo &info) {
  SmallVector<Value> changed;

  // Block arguments are frozen for backward propagation, and we never push past
  // an anchor.
  Operation *defOp = value.getDefiningOp();
  if (!defOp || isLayoutAnchor(defOp))
    return changed;

  // Stop at multi-use values established by the forward pass: their conflict is
  // already decided by forward propagation. Values introduced by Phase 1b stay
  // on the local chain.
  if (!backwardCreatedValues.contains(value) && !hasSingleUse(value))
    return changed;

  for (Attribute encoding : info.encodings) {
    Attribute srcEncoding = inferSrcEncoding(defOp, encoding);
    if (!srcEncoding)
      continue;
    for (OpOperand &operand : defOp->getOpOperands()) {
      Value operandVal = operand.get();
      if (!isa<RankedTensorType>(operandVal.getType()))
        continue;
      if (addBackwardEncoding(operandVal, srcEncoding))
        changed.push_back(operandVal);
    }
  }
  return changed;
}

bool LayoutPropagation::propagateLayoutBackward() {
  if (!enableEnhance)
    return false;

  SmallVector<Value> queue;
  const bool memoryMovementOnly = !functionHasComputeAnchors(funcOp);
  funcOp.walk([&](ConvertLayoutOp cvtOp) {
    if (isExplicitLayoutConversion(cvtOp))
      return;
    if (!isBackwardPropagationSeedCandidate(
            cvtOp, memoryMovementOnly ? axisInfoAnalysis : nullptr))
      return;

    Attribute srcEnc = getTensorEncoding(cvtOp.getSrc());
    Attribute dstEnc = getTensorEncoding(cvtOp.getResult());
    if (!srcEnc || !dstEnc)
      return;

    Value src = cvtOp.getSrc();
    if (addBackwardEncoding(src, dstEnc))
      queue.push_back(src);

    Value result = cvtOp.getResult();
    bool resultChanged = addBackwardEncoding(result, srcEnc);
    resultChanged = addBackwardEncoding(result, dstEnc) || resultChanged;
    if (resultChanged)
      queue.push_back(result);
  });

  bool changed = !queue.empty();

  while (!queue.empty()) {
    Value currentValue = queue.back();
    queue.pop_back();
    auto it = layouts.find(currentValue);
    if (it == layouts.end())
      continue;
    LayoutInfo info = it->second;
    SmallVector<Value> changed = propagateToOperands(currentValue, info);
    queue.insert(queue.end(), changed.begin(), changed.end());
  }
  return changed;
}

static bool isSmallComponentForbiddenOp(Operation *op) {
  if (isExplicitLayoutConversion(op))
    return true;
  if (auto load = dyn_cast<LoadOp>(op); load && load.getIsVolatile())
    return true;
  return isPassthroughWaitLikeOp(op) ||
         isa<mlir::triton::DotOpInterface, AtomicRMWOp, AtomicCASOp,
             nvidia_gpu::TMEMLoadOp, DescriptorLoadOp, DescriptorGatherOp,
             DescriptorOpInterface, ReduceOp, ScanOp>(op);
}

static bool isSmallComponentRetaggable(Value value) {
  if (!getTensorEncoding(value))
    return false;
  Operation *defOp = value.getDefiningOp();
  if (!defOp)
    return false;
  if (isSmallComponentForbiddenOp(defOp))
    return false;
  if (isa<LoadOp, StoreOp>(defOp) && isExpensiveLoadOrStore(defOp))
    return false;
  if (auto gatherOp = dyn_cast<GatherOp>(defOp))
    return !gatherOp.getEfficientLayout();
  return true;
}

static bool sameTensorShape(RankedTensorType lhs, RankedTensorType rhs) {
  return lhs.getRank() == rhs.getRank() && lhs.getShape() == rhs.getShape();
}

static bool isSliceEncoding(Attribute encoding) {
  return isa_and_nonnull<SliceEncodingAttr>(encoding);
}

static bool isBlockedOrBlockedSliceEncoding(Attribute encoding) {
  if (isa_and_nonnull<BlockedEncodingAttr>(encoding))
    return true;
  auto sliceEncoding = dyn_cast_or_null<SliceEncodingAttr>(encoding);
  return sliceEncoding && isa<BlockedEncodingAttr>(sliceEncoding.getParent());
}

// A slice of a tensor-core (MMA) encoding. This is the layout of a vector
// that is expanded and broadcast onto an MMA accumulator, e.g. a per-block
// quantization scale or a bias row multiplied into a dot result.
static bool isMmaSliceEncoding(Attribute encoding) {
  auto sliceEncoding = dyn_cast_or_null<SliceEncodingAttr>(encoding);
  return sliceEncoding && isa<MmaEncodingTrait>(sliceEncoding.getParent());
}

// Number of truly consecutive elements a thread owns along the fastest memory
// dimension. Uses getContigPerThread rather than getElemsPerThread, which
// counts strided repetitions too and overstates the store vector width for MMA
// layouts.
static unsigned getContigAlongMemoryOrder(RankedTensorType type) {
  SmallVector<unsigned> order = getOrderForMemory(type);
  SmallVector<unsigned> contigPerThread = getContigPerThread(type);
  if (order.empty() || contigPerThread.empty())
    return 1;
  unsigned dim = order.front();
  return dim < contigPerThread.size() ? contigPerThread[dim] : 1;
}

// True when every integer value admitted by the source type has an exact
// representation in the destination floating-point type. In that case scalar
// and vector lowering cannot differ by rounding, so changing layout width is
// safe even on backends that otherwise request the int-to-fp guard.
static bool isExactlyRepresentableIntToFp(Operation *op) {
  if (!op || !isa<arith::SIToFPOp, arith::UIToFPOp>(op) ||
      op->getNumOperands() != 1 || op->getNumResults() != 1)
    return false;
  auto srcType = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
  auto dstType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!srcType || !dstType)
    return false;
  auto intType = dyn_cast<IntegerType>(srcType.getElementType());
  auto floatType = dyn_cast<FloatType>(dstType.getElementType());
  if (!intType || !floatType)
    return false;
  return intType.getWidth() <= floatType.getFPMantissaWidth();
}

// True when a proposal changes the contiguous width of an inexact
// integer-to-float conversion in a way the backend lowering cannot preserve.
// i32 -> f32 conversions whose per-thread element count stays at 2 or 4 are
// handled by the MUSA lowering's vector cast path and are not boundaries.
static bool isInexactIntToFpContiguityBoundary(Value value,
                                               Attribute candidateEncoding) {
  Operation *defOp = value.getDefiningOp();
  if (!defOp || !isa<arith::SIToFPOp, arith::UIToFPOp>(defOp) ||
      isExactlyRepresentableIntToFp(defOp))
    return false;
  auto currentType = dyn_cast<RankedTensorType>(value.getType());
  if (!currentType || !candidateEncoding ||
      currentType.getEncoding() == candidateEncoding)
    return false;
  RankedTensorType candidateType =
      currentType.cloneWithEncoding(candidateEncoding);
  if (getContigAlongMemoryOrder(currentType) ==
      getContigAlongMemoryOrder(candidateType))
    return false;
  auto srcType = dyn_cast<RankedTensorType>(defOp->getOperand(0).getType());
  if (srcType && srcType.getElementType().isInteger(32) &&
      currentType.getElementType().isF32() &&
      getTotalElemsPerThread(currentType) ==
          getTotalElemsPerThread(candidateType)) {
    unsigned elems = getTotalElemsPerThread(currentType);
    if (elems == 2 || elems == 4)
      return false;
  }
  return true;
}

// A writeback retag (ptr/value/mask onto the value's layout) is profitable only
// when the layout still writes along the same fastest memory dimension with a
// reasonable per-thread width; otherwise it trades a convert for a worse global
// access. With `allowNarrowerContiguity` (tensor-core writebacks) a narrower
// per-thread contiguity is accepted while each thread still writes a full
// 32-bit word, since removing the convert's smem round trip dominates.
static bool preservesWritebackMemoryAccess(RankedTensorType ptrType,
                                           RankedTensorType valueType,
                                           Attribute targetEncoding,
                                           bool allowNarrowerContiguity) {
  constexpr int kMinimumWritebackBits = 32;
  if (!ptrType || !valueType || !targetEncoding ||
      !isa<DistributedEncodingTrait>(targetEncoding))
    return false;
  if (!sameTensorShape(ptrType, valueType))
    return false;

  if (ptrType.getEncoding() == targetEncoding)
    return true;

  RankedTensorType targetType = valueType.cloneWithEncoding(targetEncoding);
  SmallVector<unsigned> currentOrder = getOrderForMemory(ptrType);
  SmallVector<unsigned> targetOrder = getOrderForMemory(targetType);
  if (currentOrder.empty() || targetOrder.empty() ||
      currentOrder.front() != targetOrder.front())
    return false;

  unsigned targetContig = getContigAlongMemoryOrder(targetType);
  if (targetContig >= getContigAlongMemoryOrder(ptrType))
    return true;
  if (!allowNarrowerContiguity)
    return false;
  Type elementType = valueType.getElementType();
  unsigned elementBits =
      elementType.isIntOrFloat() ? elementType.getIntOrFloatBitWidth() : 0;
  return int64_t(targetContig) * elementBits >= kMinimumWritebackBits;
}

// True if retagging the coalesced access at `ptr` to `targetEncoding` widens
// each thread's run of contiguous addresses while the access already issues
// full 128-bit vectors. The wider run is split into several vectors strided by
// the run length, so every instruction coalesces only partially across the
// warp without vectorizing any better. An access that cannot vectorize (a
// scatter, or a misaligned address or mask) is element-granular either way,
// so widening it only saves the convert.
static bool widensPastVectorAccess(ModuleAxisInfoAnalysis *axisInfo, Value ptr,
                                   Value mask, Type elementType,
                                   Attribute targetEncoding) {
  constexpr unsigned kMaxAccessBits = 128;
  auto ptrType = dyn_cast<RankedTensorType>(ptr.getType());
  if (!ptrType || !ptrType.getEncoding() || !elementType.isIntOrFloat())
    return false;
  unsigned bits = elementType.getIntOrFloatBitWidth();
  unsigned current = getContigAlongMemoryOrder(ptrType);
  unsigned target =
      getContigAlongMemoryOrder(ptrType.cloneWithEncoding(targetEncoding));
  if (target <= current || current * bits < kMaxAccessBits)
    return false;
  SmallVector<unsigned> order = getOrderForMemory(ptrType);
  AxisInfo *info = axisInfo ? axisInfo->getAxisInfo(ptr) : nullptr;
  if (!info || order.empty())
    return true;
  // The vector width the lowering issues today (as LoadStoreConversionBase::
  // getVectorSize computes it).
  unsigned vec = std::min(current, axisInfo->getContiguity(ptr));
  if (mask)
    vec = std::min(vec, axisInfo->getMaskAlignment(mask));
  if (vec * bits < kMaxAccessBits)
    return false;
  int64_t contiguity = std::min<int64_t>(info->getContiguity(order.front()),
                                         ptrType.getDimSize(order.front()));
  return contiguity > current;
}

// Packing a pair into each lane reduces consecutive lane coverage if
// alignment or the predicate still forces two separate stores.
static bool losesCoalescedScalarStorePairs(StoreOp store, Attribute encoding,
                                           ModuleAxisInfoAnalysis &axisInfo) {
  auto module = store->getParentOfType<ModuleOp>();
  if (!isMusaArch31Target(module))
    return false;

  Value ptr = store.getPtr();
  auto type = dyn_cast<RankedTensorType>(ptr.getType());
  if (!type || !isa_and_nonnull<BlockedEncodingAttr>(type.getEncoding()) ||
      !isa_and_nonnull<BlockedEncodingAttr>(encoding))
    return false;
  auto proposed = type.cloneWithEncoding(encoding);
  auto order = getOrderForMemory(type);
  auto proposedOrder = getOrderForMemory(proposed);
  if (order.empty() || proposedOrder.empty() ||
      order.front() != proposedOrder.front() ||
      getContigAlongMemoryOrder(type) != 1 ||
      getContigAlongMemoryOrder(proposed) != 2)
    return false;

  unsigned axis = order.front();
  const auto *pointerFacts = axisInfo.getAxisInfo(ptr);
  if (!pointerFacts || pointerFacts->getContiguity(axis) < 2 ||
      getThreadsPerWarp(proposed)[axis] >= getThreadsPerWarp(type)[axis])
    return false;

  // The memory axis stays the same, so reuse the logical alignment and
  // predicate facts. The old layout's per-thread contiguity would cap the
  // projected vector at one even for a fully aligned pair.
  unsigned width = axisInfo.getAlignment(ptr);
  if (Value mask = store.getMask())
    width = std::min(width, axisInfo.getMaskAlignment(mask));
  return width < 2;
}

static bool preservesStoreMemoryAccess(StoreOp storeOp,
                                       Attribute targetEncoding) {
  return preservesWritebackMemoryAccess(
      dyn_cast<RankedTensorType>(storeOp.getPtr().getType()),
      dyn_cast<RankedTensorType>(storeOp.getValue().getType()), targetEncoding,
      /*allowNarrowerContiguity=*/false);
}

// Number of threads that own at least one element of `type`, i.e. the store's
// effective lane parallelism. Each dimension distributes
// `threadsPerWarp[d] * warpsPerCTA[d]` threads capped at the dimension size;
// the product over dimensions is returned.
static int64_t getStoreThreadParallelism(RankedTensorType type) {
  auto layout = dyn_cast<DistributedEncodingTrait>(type.getEncoding());
  if (!layout)
    return 0;
  ArrayRef<int64_t> shape = type.getShape();
  SmallVector<unsigned> threadsPerWarp = getThreadsPerWarp(type);
  SmallVector<unsigned> warpsPerCTA = getWarpsPerCTA(type);
  if (threadsPerWarp.size() != shape.size() ||
      warpsPerCTA.size() != shape.size())
    return 0;
  int64_t parallelism = 1;
  for (unsigned d = 0, e = shape.size(); d < e; ++d) {
    int64_t threadsAlongDim =
        int64_t(threadsPerWarp[d]) * int64_t(warpsPerCTA[d]);
    parallelism *= std::min<int64_t>(shape[d], threadsAlongDim);
  }
  return parallelism;
}

// A store retag only helps when the target layout still coalesces the write.
// Three failure modes are rejected:
//   1. The fastest memory dimension collapses to a single element (e.g. a
//      reduction result written as an Nx1 tensor gains no coalescing).
//   2. A store with a degenerate (size-1) dimension whose target spreads it
//      across fewer cooperating threads than the address's own layout (a
//      per-row scalar side output).
//   3. Any store whose target reduces active thread parallelism without
//      increasing per-thread contiguity along the fastest memory dimension
//      (e.g. a 1D vector store retagged from a full blocked layout onto a
//      replicated SliceEncodingAttr, serializing N× more scalar stores per
//      active lane while leaving sibling lanes masked off).
static bool storeRetagCoalesces(RankedTensorType ptrType,
                                Attribute targetEncoding) {
  if (!ptrType || !targetEncoding)
    return false;
  RankedTensorType targetType = ptrType.cloneWithEncoding(targetEncoding);
  SmallVector<unsigned> order = getOrderForMemory(targetType);
  if (order.empty())
    return false;
  if (ptrType.getDimSize(order.front()) <= 1)
    return false;
  bool hasDegenerateDim = llvm::is_contained(ptrType.getShape(), 1);
  if (getStoreThreadParallelism(targetType) <
          getStoreThreadParallelism(ptrType) &&
      (hasDegenerateDim || getContigAlongMemoryOrder(targetType) <=
                               getContigAlongMemoryOrder(ptrType)))
    return false;
  return true;
}

// The access-pattern checks above compare encoding orders, assuming the fastest
// dimension reflects real contiguity. When the address has no contiguity there
// anyway (strided windowed access, or a size-1 fastest dimension), the order
// protects nothing and an order-changing retag is safe. Contiguity comes from
// the axis analysis, so genuinely coalesced accesses are never relaxed.
static bool isOrderIndifferentAccess(ModuleAxisInfoAnalysis *axisInfo,
                                     Value ptr) {
  if (!axisInfo)
    return false;
  auto ptrType = dyn_cast<RankedTensorType>(ptr.getType());
  if (!ptrType)
    return false;
  AxisInfo *info = axisInfo->getAxisInfo(ptr);
  if (!info)
    return false;
  SmallVector<unsigned> order = getOrderForMemory(ptrType);
  if (order.empty())
    return false;
  unsigned dim = order.front();
  // A size-1 dimension is never really contiguous regardless of what the
  // analysis reports for it.
  int64_t contiguity =
      std::min<int64_t>(info->getContiguity(dim), ptrType.getDimSize(dim));
  return contiguity <= 1;
}

bool LayoutPropagation::solveSmallComponents() {
  if (!enableEnhance)
    return false;

  constexpr int kMaxStoreTailDepth = 8;
  constexpr int kMaxProducerClosureDepth = 64;

  // A pure data-movement kernel (no reduction/scan/atomic/matmul) is dominated
  // by its global accesses, so keeping a bridging convert is cheaper than
  // amplifying a scatter store (see the Load/Store passthrough guard below).
  const bool memoryMovementOnly = !functionHasComputeAnchors(funcOp);

  bool changed = false;
  // A proposal value adjacent to a tt.join/tt.split radix step (a radix
  // butterfly boundary, whose lowering cost is set by the surrounding layout).
  auto proposalBridgesRadixSplitMerge = [](const Proposal &proposal) {
    for (auto &it : proposal) {
      Value value = it.first;
      if (Operation *defOp = value.getDefiningOp())
        if (isa<JoinOp, SplitOp>(defOp))
          return true;
      for (Operation *user : value.getUsers())
        if (isa<JoinOp, SplitOp>(user))
          return true;
    }
    return false;
  };
  // A value defined (or carried) inside a loop marks the proposal as
  // loop-resident: the convert it removes repeats every iteration.
  auto proposalHasLoopResidentValue = [](const Proposal &proposal) {
    for (auto &it : proposal) {
      Operation *scope;
      if (Operation *defOp = it.first.getDefiningOp())
        scope = defOp->getParentOp();
      else
        scope = cast<BlockArgument>(it.first).getOwner()->getParentOp();
      for (Operation *op = scope; op; op = op->getParentOp())
        if (isa<scf::ForOp, scf::WhileOp>(op))
          return true;
    }
    return false;
  };

  // MUSA device evidence shows that changing a Philox chain from
  // sizePerThread=1 to sizePerThread=2 can change LLVM lowering and move one
  // FP16 result by one ULP. Producer closures isolate those inexact int-to-fp
  // results as boundaries. Keep this final guard for proposal kinds that add
  // values directly rather than through collectProducerClosure.
  auto proposalChangesUnsupportedIntToFpContiguity =
      [](const Proposal &proposal) {
        for (auto &it : proposal) {
          if (isInexactIntToFpContiguityBoundary(it.first, it.second))
            return true;
        }
        return false;
      };

  auto proposalWidensScalarizedBf16Store = [&](const Proposal &proposal) {
    if (!memoryMovementOnly || !axisInfoAnalysis)
      return false;
    for (auto &it : proposal) {
      Attribute srcEnc = getTensorEncoding(it.first);
      for (Operation *user : it.first.getUsers()) {
        if (auto store = dyn_cast<StoreOp>(user)) {
          if (isScalarizedBf16WideningStore(store, srcEnc, it.second,
                                            axisInfoAnalysis))
            return true;
        } else if (auto cvt = dyn_cast<ConvertLayoutOp>(user)) {
          for (Operation *cvtUser : cvt.getResult().getUsers()) {
            if (auto store = dyn_cast<StoreOp>(cvtUser)) {
              if (isScalarizedBf16WideningStore(store, srcEnc, it.second,
                                                axisInfoAnalysis))
                return true;
            }
          }
        }
      }
    }
    return false;
  };

  auto commitIfProfitable = [&](Proposal &proposal, bool requireBenefit,
                                bool rejectReachableReductionOrScan = true,
                                bool restrictWeakStoreProposals = false) {
    if (proposal.empty())
      return false;
    if (proposalChangesUnsupportedIntToFpContiguity(proposal))
      return false;
    if (proposalWidensScalarizedBf16Store(proposal))
      return false;
    int removedConverts = countConvertsRemovedByProposal(proposal);
    if (removedConverts == 0)
      return false;
    if (proposalCollapsesFastAxisParallelism(proposal))
      return false;
    int amplifiedScatterStores = countAmplifiedScatterStores(proposal);
    bool hasLoopResident = proposalHasLoopResidentValue(proposal);
    // A "weak" proposal removes a single one-shot convert outside any loop; its
    // layout ripple can cost more than it saves, so only loop-resident or
    // multi-convert components are admitted.
    bool isWeakProposal = removedConverts < 2 && !hasLoopResident;
    if (isWeakProposal &&
        (restrictWeakStoreProposals || amplifiedScatterStores > 0))
      return false;
    // Outside loops, amplifying K scatter stores to remove <= K converts (e.g.
    // two interleaved complex stores merged on a shared mask) is never
    // amortized: every store pays global scatter amplification for one convert.
    if (amplifiedScatterStores > 0 && !hasLoopResident &&
        removedConverts <= amplifiedScatterStores)
      return false;
    // In a pure data-movement / elementwise kernel (no reduction/scan/atomic/
    // matmul), global memory traffic dominates even with SFU ops like cos/sin,
    // so amplifying a scatter store on a writeback tail is always a net loss.
    if (restrictWeakStoreProposals && memoryMovementOnly &&
        amplifiedScatterStores > 0)
      return false;
    // In a pure data-movement kernel a tt.join/tt.split radix butterfly has no
    // compute anchor to amortize a relayout; collapsing its bridging convert
    // only shifts the layout boundary (unpriced by the convert-only cost model)
    // and can turn a register-local pack/unpack into a decoalescing shuffle.
    if (memoryMovementOnly && proposalBridgesRadixSplitMerge(proposal))
      return false;
    if (removedConverts < 2 && proposalDecoalescesContiguousStore(proposal))
      return false;
    if (!proposalHasOnlyPairedForBlockArgs(proposal))
      return false;
    if (proposalHasRiskyScalarSideOutput(proposal))
      return false;
    if (rejectReachableReductionOrScan
            ? proposalTouchesReductionOrScan(proposal)
            : proposalDirectlyTouchesReductionOrScan(proposal))
      return false;
    if (!rejectReachableReductionOrScan &&
        proposalHasRankChangingLayoutBridge(proposal) &&
        proposalTouchesReductionOrScan(proposal))
      return false;
    if (requireBenefit && !shouldAcceptProposal(proposal))
      return false;
    return commitProposal(proposal);
  };

  auto collectRetaggableStoreValue = [&](Proposal &proposal, Value value,
                                         Attribute encoding) {
    if (!isa<RankedTensorType>(value.getType()))
      return true;
    if (!getTensorEncoding(value))
      return false;
    if (!isSmallComponentRetaggable(value))
      return false;
    return addProposalValue(proposal, value, encoding);
  };

  // A pointer/mask operand may be retagged only when its whole producer chain
  // is retaggable too; otherwise the retag strands a convert on an anchored
  // chain (e.g. an address from a load) that backward remat cannot remove. The
  // chain is only probed, not committed, to keep shared producers out.
  auto collectStoreAddressOperand = [&](Proposal &proposal, Value value,
                                        Attribute encoding) {
    if (!isa<RankedTensorType>(value.getType()))
      return true;
    // A loop-carried operand must commit its paired loop values together, so
    // its closure is collected directly into the proposal.
    if (isa<BlockArgument>(value))
      return collectProducerClosure(proposal, value, encoding,
                                    kMaxProducerClosureDepth,
                                    /*stopAtConvertSrc=*/true);
    Proposal chainProbe;
    if (!collectProducerClosure(chainProbe, value, encoding,
                                kMaxProducerClosureDepth,
                                /*stopAtConvertSrc=*/true))
      return false;
    if (!isSmallComponentRetaggable(value))
      return false;
    return addProposalValue(proposal, value, encoding);
  };

  // The terminal of a store tail: a tt.store or a tt.atomic_rmw with unused
  // result. All tensor operands (and an atomic's unused result) are retagged
  // together to keep the operand encodings consistent; the incoming chain joins
  // via the direct retaggable check, the rest via the producer-closure probe.
  auto collectWritebackTerminal = [&](Proposal &proposal, Operation *user,
                                      Value incoming,
                                      Attribute encoding) -> bool {
    if (!isBlockedOrBlockedSliceEncoding(encoding))
      return false;
    auto collectOperand = [&](Value operand) {
      if (operand == incoming)
        return collectRetaggableStoreValue(proposal, operand, encoding);
      return collectStoreAddressOperand(proposal, operand, encoding);
    };
    if (auto storeOp = dyn_cast<StoreOp>(user)) {
      if (!preservesStoreMemoryAccess(storeOp, encoding))
        return false;
      if ((axisInfoAnalysis && losesCoalescedScalarStorePairs(
                                   storeOp, encoding, *axisInfoAnalysis)) ||
          widensPastVectorAccess(
              axisInfoAnalysis, storeOp.getPtr(), storeOp.getMask(),
              getElementTypeOrSelf(storeOp.getValue().getType()), encoding))
        return false;
      if (!storeRetagCoalesces(
              dyn_cast<RankedTensorType>(storeOp.getPtr().getType()), encoding))
        return false;
      if (!collectOperand(storeOp.getValue()) ||
          !collectOperand(storeOp.getPtr()))
        return false;
      if (storeOp.getMask())
        return collectOperand(storeOp.getMask());
      return true;
    }
    auto atomicOp = dyn_cast<AtomicRMWOp>(user);
    if (!atomicOp || !atomicOp.getResult().use_empty())
      return false;
    auto ptrType = dyn_cast<RankedTensorType>(atomicOp.getPtr().getType());
    auto valType = dyn_cast<RankedTensorType>(atomicOp.getVal().getType());
    if (!ptrType || !valType)
      return false;
    // MUSA scalarizes atomics per thread. Removing a conversion must not
    // increase that serial work or reduce the number of active atomic lanes.
    int64_t currentElements = getTotalElemsPerThread(valType);
    int64_t candidateElements =
        getTotalElemsPerThread(valType.cloneWithEncoding(encoding));
    if (candidateElements > currentElements)
      return false;
    if (!preservesWritebackMemoryAccess(ptrType, valType, encoding,
                                        /*allowNarrowerContiguity=*/false) ||
        widensPastVectorAccess(axisInfoAnalysis, atomicOp.getPtr(),
                               atomicOp.getMask(), valType.getElementType(),
                               encoding))
      return false;
    if (!collectOperand(atomicOp.getVal()) ||
        !collectOperand(atomicOp.getPtr()))
      return false;
    if (Value mask = atomicOp.getMask())
      if (!collectOperand(mask))
        return false;
    return addProposalValue(proposal, atomicOp.getResult(), encoding);
  };

  auto collectDownstreamStoreTail = [&](Proposal &proposal, Value start,
                                        Attribute startEncoding) {
    if (!isBlockedOrBlockedSliceEncoding(startEncoding))
      return false;
    Value value = start;
    Attribute encoding = startEncoding;
    for (int depth = 0; depth < kMaxStoreTailDepth; ++depth) {
      if (!encoding || !hasSingleUse(value))
        return false;
      Operation *user = *value.getUsers().begin();

      if (auto cvtOp = dyn_cast<ConvertLayoutOp>(user)) {
        value = cvtOp.getResult();
        if (!addProposalValue(proposal, value, encoding))
          return false;
        continue;
      }
      if (auto expandOp = dyn_cast<ExpandDimsOp>(user)) {
        Attribute dstEncoding = inferDstEncoding(expandOp, encoding);
        if (!dstEncoding)
          return false;
        value = expandOp.getResult();
        encoding = dstEncoding;
        if (!addProposalValue(proposal, value, encoding))
          return false;
        continue;
      }
      if (auto broadcastOp = dyn_cast<BroadcastOp>(user)) {
        value = broadcastOp.getResult();
        if (!hasSingleUse(value))
          return false;
        if (!addProposalValue(proposal, value, encoding))
          return false;
        continue;
      }
      if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::ExtFOp, arith::TruncIOp,
              arith::TruncFOp, BitcastOp>(user)) {
        if (user->getNumResults() != 1 || !hasSingleUse(user->getResult(0)))
          return false;
        value = user->getResult(0);
        if (!addProposalValue(proposal, value, encoding))
          return false;
        continue;
      }
      if (isEncodingUniformPureOp(user)) {
        if (user->getNumResults() != 1 || !hasSingleUse(user->getResult(0)))
          return false;
        value = user->getResult(0);
        if (!addProposalValue(proposal, value, encoding))
          return false;
        continue;
      }
      // Expensive (coalesced) writebacks are fine to retag as well: the
      // terminal collector only accepts encodings that preserve the memory
      // access pattern.
      if (isa<StoreOp, AtomicRMWOp>(user))
        return collectWritebackTerminal(proposal, user, value, encoding);
      return false;
    }
    return false;
  };

  auto collectConvertStoreTail = [&](Proposal &proposal,
                                     ConvertLayoutOp cvtOp) {
    Value result = cvtOp.getResult();
    if (!hasSingleUse(result))
      return false;
    Operation *user = *result.getUsers().begin();
    if (!isa<StoreOp, AtomicRMWOp>(user))
      return false;

    Value src = cvtOp.getSrc();
    if (!getTensorEncoding(src))
      return false;
    Attribute encoding = getTensorEncoding(src);
    if (!addProposalValue(proposal, result, encoding))
      return false;
    return collectWritebackTerminal(proposal, user, result, encoding);
  };

  auto collectProducerSideConvert = [&](Proposal &proposal,
                                        ConvertLayoutOp cvtOp) {
    Value src = cvtOp.getSrc();
    Value result = cvtOp.getResult();
    // The source chain must be on blocked layouts; the target may also be an
    // MMA slice (the accumulator-scale/bias pattern: a loaded vector expanded
    // and broadcast onto a dot result). Retagging the producer chain removes a
    // convert that would round-trip through smem next to the dot. Loads stay
    // guarded by the closure's access-preservation check.
    if (!isBlockedOrBlockedSliceEncoding(getTensorEncoding(src)))
      return false;
    Attribute targetEncoding = getTensorEncoding(result);
    if (!isBlockedOrBlockedSliceEncoding(targetEncoding) &&
        !isMmaSliceEncoding(targetEncoding))
      return false;
    if (!hasSingleUse(src))
      return false;
    // An MMA-derived slice may replicate the value across warps with many
    // elements per thread (e.g. a 128-element epilogue bias replicated to 16
    // scalar loads/thread on a 256-register SQMMA kernel). Cap the replicated
    // per-thread footprint (256 bits inside loops, 128 bits outside loops).
    if (isMmaSliceEncoding(targetEncoding)) {
      bool inLoop = cvtOp->getParentOfType<scf::ForOp>() != nullptr ||
                    cvtOp->getParentOfType<scf::WhileOp>() != nullptr;
      auto resultType = cast<RankedTensorType>(result.getType());
      Type elementType = resultType.getElementType();
      int64_t elementBits =
          elementType.isIntOrFloat() ? elementType.getIntOrFloatBitWidth() : 64;
      if (int64_t(getTotalElemsPerThread(
              resultType.cloneWithEncoding(targetEncoding))) *
              elementBits >
          (inLoop ? 256 : 128))
        return false;
    }
    // Only solve for final layout boundaries: if the result flows into another
    // convert through layout-transparent ops, the target encoding is a
    // transient stop and committing the chain to it merely relocates the
    // convert.
    if (convertResultReachesAnotherConvert(cvtOp))
      return false;

    // The producer chain may live inside a loop (the closure pairs
    // loop-carried values with their results) and may end at loads whose
    // access pattern is preserved; collectProducerClosure arbitrates both.
    Operation *srcDef = src.getDefiningOp();
    if (!srcDef || isSmallComponentForbiddenOp(srcDef) ||
        isa<scf::ForOp, scf::WhileOp, scf::IfOp>(srcDef))
      return false;

    if (!collectProducerClosure(proposal, src, targetEncoding,
                                kMaxProducerClosureDepth,
                                /*stopAtConvertSrc=*/true))
      return false;
    return addProposalValue(proposal, result, targetEncoding);
  };

  auto proposalsOverlapAndCompatible = [](const Proposal &lhs,
                                          const Proposal &rhs) -> bool {
    bool overlaps = false;
    for (auto &it : lhs) {
      auto rhsIt = rhs.find(it.first);
      if (rhsIt == rhs.end())
        continue;
      overlaps = true;
      if (rhsIt->second != it.second)
        return false;
    }
    return overlaps;
  };

  auto mergeProposalInto = [](Proposal &dst, const Proposal &src) {
    for (auto &it : src) {
      auto [dstIt, inserted] = dst.insert({it.first, it.second});
      (void)inserted;
      assert(dstIt->second == it.second &&
             "only compatible proposals should be merged");
    }
  };

  auto commitMergedProposals = [&](SmallVector<Proposal> proposals,
                                   bool rejectReachableReductionOrScan = true,
                                   bool restrictWeakStoreProposals = false) {
    bool localChanged = false;
    bool merged = true;
    while (merged) {
      merged = false;
      for (size_t i = 0; i < proposals.size() && !merged; ++i) {
        for (size_t j = i + 1; j < proposals.size(); ++j) {
          if (!proposalsOverlapAndCompatible(proposals[i], proposals[j]))
            continue;
          mergeProposalInto(proposals[i], proposals[j]);
          proposals.erase(proposals.begin() + j);
          merged = true;
          break;
        }
      }
    }
    for (Proposal &proposal : proposals)
      localChanged |= commitIfProfitable(proposal, /*requireBenefit=*/true,
                                         rejectReachableReductionOrScan,
                                         restrictWeakStoreProposals);
    return localChanged;
  };

  // The patterns below are processed as ordered stages. Each stage collects
  // candidate proposals, merges the overlapping/compatible ones, and commits
  // those that the cost model accepts. Committing records a preferred encoding
  // that later stages observe, so the stage order is significant and the stages
  // are not interchangeable (do not fold them into one walk).

  auto collectResultStoreTailProposals = [&](auto op,
                                             SmallVectorImpl<Proposal> &out) {
    for (Value result : op->getResults()) {
      if (!getTensorEncoding(result) || !hasSingleUse(result))
        continue;
      Proposal proposal;
      if (collectDownstreamStoreTail(proposal, result,
                                     getTensorEncoding(result)))
        out.push_back(std::move(proposal));
    }
  };

  // The three writeback-tail stages restrict weak proposals (a single one-shot
  // convert outside loops): their upside is bounded to one convert per CTA,
  // whereas loop-resident or multi-convert components are the profitable case.

  // Reduce/slice writeback.
  SmallVector<Proposal> reduceTailProposals;
  funcOp.walk([&](ReduceOp reduceOp) {
    if (reduceOp->getNumResults() != 1)
      return;
    collectResultStoreTailProposals(reduceOp, reduceTailProposals);
  });
  changed |= commitMergedProposals(std::move(reduceTailProposals),
                                   /*rejectReachableReductionOrScan=*/true,
                                   /*restrictWeakStoreProposals=*/true);

  // Loop result writeback tails.
  SmallVector<Proposal> loopTailProposals;
  funcOp.walk([&](scf::ForOp forOp) {
    if (forOp->getNumResults() != 1)
      return;
    collectResultStoreTailProposals(forOp, loopTailProposals);
  });
  changed |= commitMergedProposals(std::move(loopTailProposals),
                                   /*rejectReachableReductionOrScan=*/true,
                                   /*restrictWeakStoreProposals=*/true);

  // Direct cheap store tails.
  SmallVector<Proposal> storeTailProposals;
  funcOp.walk([&](ConvertLayoutOp cvtOp) {
    if (isExplicitLayoutConversion(cvtOp))
      return;
    Value src = cvtOp.getSrc();
    Value result = cvtOp.getResult();
    if (!getTensorEncoding(src) || !getTensorEncoding(result) ||
        !hasSingleUse(result))
      return;
    Proposal proposal;
    if ((hasSingleUse(src) &&
         collectDownstreamStoreTail(proposal, src, getTensorEncoding(src))) ||
        collectConvertStoreTail(proposal, cvtOp))
      storeTailProposals.push_back(std::move(proposal));
  });
  changed |= commitMergedProposals(std::move(storeTailProposals),
                                   /*rejectReachableReductionOrScan=*/true,
                                   /*restrictWeakStoreProposals=*/true);

  // Producer-side local chains ending at a convert_layout.
  SmallVector<Proposal> producerSideProposals;
  funcOp.walk([&](ConvertLayoutOp cvtOp) {
    if (isExplicitLayoutConversion(cvtOp))
      return;
    Proposal proposal;
    if (collectProducerSideConvert(proposal, cvtOp))
      producerSideProposals.push_back(std::move(proposal));
  });
  changed |= commitMergedProposals(std::move(producerSideProposals),
                                   /*rejectReachableReductionOrScan=*/false);

  return changed;
}

// Enumerate the (value, encoding) pairs that propagating `enc` across `use`
// would assign, mirroring propagateToUsers' dispatch (scf carried values,
// WarpGroupDotWait, gather indices, and encoding-transferring ops). The cost
// model uses this to count the converts a candidate encoding implies.
static void
collectUseTargets(OpOperand &use, Attribute enc,
                  SmallVectorImpl<std::pair<Value, Attribute>> &targets) {
  Operation *user = use.getOwner();

  if (auto forOp = dyn_cast<scf::ForOp>(user)) {
    targets.push_back({forOp.getTiedLoopRegionIterArg(&use), enc});
    targets.push_back({forOp.getTiedLoopResult(&use), enc});
    return;
  }
  if (auto whileOp = dyn_cast<scf::WhileOp>(user)) {
    targets.push_back(
        {whileOp.getBeforeArguments()[use.getOperandNumber()], enc});
    return;
  }
  if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
    auto parent = yieldOp->getParentOp();
    if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(parent))
      targets.push_back({parent->getResult(use.getOperandNumber()), enc});
    if (auto forOp = dyn_cast<scf::ForOp>(parent))
      targets.push_back({forOp.getRegionIterArg(use.getOperandNumber()), enc});
    if (auto whileOp = dyn_cast<scf::WhileOp>(parent))
      targets.push_back(
          {whileOp.getBeforeArguments()[use.getOperandNumber()], enc});
    return;
  }
  if (auto conditionOp = dyn_cast<scf::ConditionOp>(user)) {
    auto whileOp = cast<scf::WhileOp>(conditionOp->getParentOp());
    unsigned argIndex = use.getOperandNumber() - 1;
    targets.push_back({whileOp.getAfterArguments()[argIndex], enc});
    targets.push_back({whileOp->getResult(argIndex), enc});
    return;
  }
  if (isPassthroughWaitLikeOp(user)) {
    Value result = user->getResult(use.getOperandNumber());
    if (getTensorEncoding(result))
      targets.push_back({result, enc});
    return;
  }
  if (auto gatherOp = dyn_cast<GatherOp>(user)) {
    if (!gatherOp.getEfficientLayout() &&
        &use == &gatherOp.getIndicesMutable()) {
      Attribute dstEnc = inferDstEncoding(user, enc);
      if (dstEnc)
        targets.push_back({gatherOp.getResult(), dstEnc});
      return;
    }
  }
  if (user->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
      user->hasTrait<OpTrait::Elementwise>() ||
      isa<ReduceOp, ExpandDimsOp, ReshapeOp, TransOp, JoinOp, SplitOp,
          ConvertLayoutOp>(user)) {
    for (Value result : user->getResults()) {
      if (!getTensorEncoding(result))
        continue;
      Attribute dstEnc =
          isa<ConvertLayoutOp>(user) ? enc : inferDstEncoding(user, enc);
      if (dstEnc)
        targets.push_back({result, dstEnc});
    }
  }
}

bool LayoutPropagation::isCompatibleWithEncoding(Value value,
                                                 Attribute encoding) const {
  if (auto it = layouts.find(value); it != layouts.end())
    return it->second.encodings.contains(encoding);

  auto tensorType = dyn_cast<RankedTensorType>(value.getType());
  return !tensorType || tensorType.getEncoding() == encoding;
}

// Cost of materializing `value` in `encoding`: the smem-round-trip byte
// estimate (clamped to >= 1), or 0 when `value` already carries that encoding.
int64_t LayoutPropagation::getValueConversionCost(Value value,
                                                  Attribute encoding) const {
  if (!encoding)
    return 0;
  auto tensorType = dyn_cast<RankedTensorType>(value.getType());
  if (!tensorType || tensorType.getEncoding() == encoding)
    return 0;
  return getConvertUnitCost(value);
}

// Cost charged on the producer side if `value` is chosen in `encoding`:
// re-deriving its defining op in that layout converts the operands that do not
// already resolve to the inferred source encoding. Expensive loads and ops with
// no usable transfer function contribute nothing (their layout is frozen).
int64_t
LayoutPropagation::getDefiningOpConversionCost(Value value,
                                               Attribute encoding) const {
  Operation *defOp = value.getDefiningOp();
  if (!defOp)
    return 0;

  if (isa<ConvertLayoutOp>(defOp)) {
    Value src = defOp->getOperand(0);
    return isCompatibleWithEncoding(src, encoding)
               ? 0
               : getValueConversionCost(src, encoding);
  }
  if (isa<LoadOp>(defOp) && isExpensiveLoadOrStore(defOp))
    return 0;

  if (!(defOp->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
        defOp->hasTrait<OpTrait::Elementwise>() ||
        isPassthroughWaitLikeOp(defOp) ||
        isa<LoadOp, ReduceOp, ExpandDimsOp, ReshapeOp, TransOp, JoinOp, SplitOp,
            GatherOp>(defOp)))
    return 0;

  Attribute srcEncoding = inferSrcEncoding(defOp, encoding);
  if (!srcEncoding)
    return 0;

  int64_t cost = 0;
  for (Value operand : defOp->getOperands()) {
    if (!isa<RankedTensorType>(operand.getType()))
      continue;
    if (!isCompatibleWithEncoding(operand, srcEncoding))
      cost += getValueConversionCost(operand, srcEncoding);
  }
  return cost;
}

int64_t LayoutPropagation::getUseConversionCost(Value value, OpOperand &use,
                                                Attribute encoding,
                                                int64_t cvtUnitCost) const {
  Operation *user = use.getOwner();

  if (backwardCreatedValues.contains(value)) {
    if (auto cvtOp = dyn_cast<ConvertLayoutOp>(user)) {
      Attribute cvtDstEnc = getTensorEncoding(cvtOp.getResult());
      if (!cvtDstEnc)
        return 0;
      return encoding == cvtDstEnc ? 0 : cvtUnitCost;
    }
  }

  SmallVector<std::pair<Value, Attribute>> targets;
  collectUseTargets(use, encoding, targets);

  int64_t cost = 0;
  for (auto &[targetVal, dstEnc] : targets)
    if (!isCompatibleWithEncoding(targetVal, dstEnc))
      cost += cvtUnitCost;

  // Ops without tensor results, such as tt.store, still keep their operand
  // types fixed during rewrite.  A candidate that differs from the current use
  // type will need a convert on this use.
  if (targets.empty() &&
      (user->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
       user->hasTrait<OpTrait::SameLoadStoreOperandsEncoding>())) {
    auto useType = dyn_cast<RankedTensorType>(value.getType());
    if (useType && useType.getEncoding() != encoding)
      cost += cvtUnitCost;
  }

  return cost;
}

// Cost-based resolution only runs when every candidate is a blocked encoding;
// conflicts mixing MMA/slice/dot-operand encodings keep the legacy preference
// rule, whose hardware-driven choices the byte-count model cannot weigh.
bool LayoutPropagation::shouldUseCostBasedResolution(
    const LayoutInfo &info) const {
  return llvm::all_of(info.encodings, [](Attribute enc) {
    return isa<BlockedEncodingAttr>(enc);
  });
}

bool LayoutPropagation::isExtensionTouchedValue(Value value) const {
  return backwardTouchedValues.contains(value) ||
         smallComponentPreferredEncoding.contains(value);
}

// A cheap op that backward rematerialization re-derives in another layout
// instead of converting its result, moving the convert onto its operands.
static bool isLayoutTransparentProducer(Operation *op) {
  if (isLayoutAnchor(op) || op->getNumRegions() != 0 || isExpensiveMathOp(op))
    return false;
  if (isa<BroadcastOp, ExpandDimsOp, ConvertLayoutOp>(op))
    return true;
  return (op->hasTrait<OpTrait::Elementwise>() ||
          op->hasTrait<OpTrait::SameOperandsAndResultEncoding>()) &&
         isMemoryEffectFree(op);
}

// Depth of the producer chain getRematConversionCost walks.
static constexpr int kMaxRematDepth = 6;

// Cost of making `value` available in `required` when values carry the
// encodings `encodingOf`, converting at the cheapest point of a chain of
// layout-transparent producers (backward rematerialization re-derives the
// rest). A convert between equivalent encodings is free, but rematerialization
// only stops at an identical one, so equivalence counts only at the starting
// edge (depth == kMaxRematDepth).
static int64_t
getRematConversionCost(Value value, Attribute required, int depth,
                       function_ref<Attribute(Value)> encodingOf) {
  if (depth == kMaxRematDepth
          ? isEquivalentEncoding(value, encodingOf(value), required)
          : encodingOf(value) == required)
    return 0;
  int64_t full = getConvertUnitCost(value);
  Operation *def = value.getDefiningOp();
  if (!def || depth <= 0)
    return full;
  if (isa<arith::ConstantOp, SplatOp, MakeRangeOp>(def))
    return 0;
  if (!isLayoutTransparentProducer(def))
    return full;
  Attribute srcRequired =
      isa<ConvertLayoutOp>(def) ? required : inferSrcEncoding(def, required);
  if (!srcRequired)
    return full;
  int64_t sum = 0;
  for (Value operand : def->getOperands()) {
    if (!isa<RankedTensorType>(operand.getType()))
      continue;
    sum += getRematConversionCost(operand, srcRequired, depth - 1, encodingOf);
    if (sum >= full)
      return full;
  }
  return sum;
}

// Component-level conflict resolution. Values with several blocked (or blocked
// slice) candidates that are tied by layout-preserving ops (elementwise ops,
// broadcasts, loop-carried and conditionally yielded values) must share one
// encoding to avoid converts between them, so they are resolved together: each
// candidate shared by the whole component is priced by the converts it needs
// at the component boundary (operands rematerialized through cheap producers,
// users that cannot follow), weighted by loop depth. A shared candidate
// replaces the per-value resolution only when it removes loop-resident
// converts without adding converts overall.
void LayoutPropagation::resolveConflictsByComponent(
    const llvm::MapVector<Value, SmallVector<Attribute>> &candidates) {
  llvm::EquivalenceClasses<Value> tied;
  // Edges below only join values that carry the same encoding attribute (a
  // broadcast keeps it across shapes).
  auto unite = [&](Value a, Value b) {
    if (candidates.count(a) && candidates.count(b))
      tied.unionSets(a, b);
  };
  for (auto &it : candidates)
    tied.insert(it.first);
  for (auto &it : candidates) {
    Value v = it.first;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto forOp = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
      if (!forOp || arg.getArgNumber() < forOp.getNumInductionVars())
        continue;
      unsigned i = arg.getArgNumber() - forOp.getNumInductionVars();
      unite(v, forOp.getResult(i));
      unite(v, forOp.getInitArgs()[i]);
      unite(v, forOp.getYieldedValues()[i]);
      continue;
    }
    Operation *def = v.getDefiningOp();
    if (auto forOp = dyn_cast<scf::ForOp>(def)) {
      unsigned i = cast<OpResult>(v).getResultNumber();
      unite(v, forOp.getRegionIterArg(i));
    } else if (auto ifOp = dyn_cast<scf::IfOp>(def)) {
      unsigned i = cast<OpResult>(v).getResultNumber();
      unite(v, ifOp.thenYield().getOperand(i));
      if (!ifOp.getElseRegion().empty())
        unite(v, ifOp.elseYield().getOperand(i));
    } else if ((def->hasTrait<OpTrait::Elementwise>() ||
                def->hasTrait<OpTrait::SameOperandsAndResultEncoding>()) &&
               def->getNumRegions() == 0 && !isLayoutAnchor(def)) {
      for (Value operand : def->getOperands())
        if (isa<RankedTensorType>(operand.getType()))
          unite(v, operand);
    }
  }

  llvm::MapVector<Value, SmallVector<Value>> components;
  for (auto &it : candidates)
    components[tied.getLeaderValue(it.first)].push_back(it.first);

  auto resolvedEncoding = [&](Value v) -> Attribute {
    auto it = layouts.find(v);
    if (it != layouts.end() && !it->second.encodings.empty())
      return *it->second.encodings.begin();
    return getTensorEncoding(v);
  };

  // Convert cost of an assignment and its loop-resident part.
  struct AssignmentCost {
    int64_t total = 0;
    int64_t inLoop = 0;
  };
  // A second pass re-prices components next to one moved in the first.
  constexpr int kNumPasses = 2;
  DenseSet<Value> moved;
  for (int pass = 0; pass < kNumPasses; ++pass) {
    for (auto &component : components) {
      auto &members = component.second;
      DenseSet<Value> inComponent(members.begin(), members.end());
      SmallVector<Attribute> shared(candidates.lookup(members.front()));
      bool skip = false;
      for (Value m : members) {
        const SmallVector<Attribute> &cands = candidates.lookup(m);
        llvm::erase_if(shared, [&](Attribute enc) {
          return !llvm::is_contained(cands, enc);
        });
        // Anchors and loads keep their layout, and loop-carried values are
        // priced through scf.for only, so a component holding any of them (or
        // an scf.while value) is left alone.
        if (Operation *def = m.getDefiningOp())
          skip |= isLayoutAnchor(def) || isa<LoadOp, scf::WhileOp>(def);
        else
          skip |= !isa<scf::ForOp>(
              cast<BlockArgument>(m).getOwner()->getParentOp());
      }
      if (skip || shared.size() < 2)
        continue;

      // Price an assignment of the members (`assignment`): the converts needed
      // on every edge it leaves inconsistent, inside or at the boundary.
      auto priceAssignment = [&](function_ref<Attribute(Value)> assignment) {
        AssignmentCost result;
        auto charge = [&](int64_t weight, int64_t c) {
          result.total += weight * c;
          if (weight > 1)
            result.inLoop += weight * c;
        };
        auto assignedEncoding = [&](Value v) {
          return inComponent.contains(v) ? assignment(v) : resolvedEncoding(v);
        };
        auto operandCost = [&](Value operand, Attribute req, Operation *at) {
          charge(getOpLoopFrequencyWeight(at),
                 getRematConversionCost(operand, req, kMaxRematDepth,
                                        assignedEncoding));
        };
        for (Value m : members) {
          Attribute enc = assignment(m);
          if (auto arg = dyn_cast<BlockArgument>(m)) {
            auto forOp = cast<scf::ForOp>(arg.getOwner()->getParentOp());
            unsigned i = arg.getArgNumber() - forOp.getNumInductionVars();
            operandCost(forOp.getInitArgs()[i], enc, forOp);
            Value yielded = forOp.getYieldedValues()[i];
            operandCost(yielded, enc,
                        yielded.getParentBlock()->getTerminator());
          } else if (Operation *def = m.getDefiningOp()) {
            if (auto forOp = dyn_cast<scf::ForOp>(def)) {
              unsigned i = cast<OpResult>(m).getResultNumber();
              Value arg = forOp.getRegionIterArg(i);
              if (!isEquivalentEncoding(m, assignedEncoding(arg), enc))
                charge(getOpLoopFrequencyWeight(forOp), getConvertUnitCost(m));
            } else if (auto ifOp = dyn_cast<scf::IfOp>(def)) {
              unsigned i = cast<OpResult>(m).getResultNumber();
              operandCost(ifOp.thenYield().getOperand(i), enc,
                          ifOp.thenYield());
              if (!ifOp.getElseRegion().empty())
                operandCost(ifOp.elseYield().getOperand(i), enc,
                            ifOp.elseYield());
            } else {
              Attribute srcReq =
                  isa<ConvertLayoutOp>(def) ? enc : inferSrcEncoding(def, enc);
              for (Value operand : def->getOperands()) {
                if (!isa<RankedTensorType>(operand.getType()))
                  continue;
                if (!srcReq)
                  charge(getOpLoopFrequencyWeight(def),
                         getConvertUnitCost(operand));
                else
                  operandCost(operand, srcReq, def);
              }
            }
          }
          // Users outside the component (users inside are priced as
          // operands above).
          for (OpOperand &use : m.getUses()) {
            Operation *user = use.getOwner();
            int64_t weight = getOpLoopFrequencyWeight(user);
            SmallVector<std::pair<Value, Attribute>> targets;
            collectUseTargets(use, enc, targets);
            if (targets.empty()) {
              // A user that does not follow keeps the operand encoding it has
              // today; cheap producers can be re-derived in it instead.
              charge(weight,
                     getRematConversionCost(m, getTensorEncoding(m),
                                            kMaxRematDepth, assignedEncoding));
              continue;
            }
            for (auto &[target, dstEnc] : targets) {
              if (inComponent.contains(target) ||
                  isEquivalentEncoding(target, resolvedEncoding(target),
                                       dstEnc))
                continue;
              int64_t c = getConvertUnitCost(m);
              // A user that may still follow converts on its smaller side.
              auto it = candidates.find(target);
              if (it != candidates.end() &&
                  llvm::is_contained(it->second, dstEnc))
                c = std::min(c, getConvertUnitCost(target));
              charge(weight, c);
            }
          }
        }
        return result;
      };

      // Keep the per-value resolution unless a shared encoding lowers the
      // loop-resident converts without raising the total. The boundary prices
      // are estimates (later backward rematerialization may still remove a
      // one-shot convert the per-value result leaves), so savings outside
      // loops alone do not justify deviating from it, except next to a
      // component already moved here, whose new boundary must be priced.
      DenseMap<Value, Attribute> resolved;
      bool adjacentToMoved = false;
      for (Value m : members) {
        resolved[m] = resolvedEncoding(m);
        if (Operation *def = m.getDefiningOp())
          for (Value operand : def->getOperands())
            adjacentToMoved |= moved.contains(operand);
        for (Operation *user : m.getUsers())
          for (Value result : user->getResults())
            adjacentToMoved |= moved.contains(result);
      }
      auto bestCost =
          priceAssignment([&](Value v) { return resolved.lookup(v); });
      Attribute best;
      for (Attribute enc : shared) {
        bool collapsesAxis = llvm::any_of(members, [&](Value m) {
          return collapsesFastAxisParallelism(
              dyn_cast<RankedTensorType>(m.getType()), resolved.lookup(m), enc);
        });
        if (collapsesAxis)
          continue;
        auto cost = priceAssignment([&](Value) { return enc; });
        bool better = adjacentToMoved ? cost.total < bestCost.total
                                      : cost.inLoop < bestCost.inLoop &&
                                            cost.total <= bestCost.total;
        if (better) {
          bestCost = cost;
          best = enc;
        }
      }
      if (!best)
        continue;
      LDBG("component of " << members.size() << " values moved to " << best
                           << ", convert cost " << bestCost.total);
      for (Value m : members) {
        LayoutInfo &info = layouts[m];
        info.encodings.clear();
        info.encodings.insert(best);
        moved.insert(m);
      }
    }
  }
}

void LayoutPropagation::resolveConflicts() {
  // A value reached only through synthesized parents keeps its own encoding
  // as an option, so it stays as it is unless a component finds a synthesized
  // parent cheaper.
  for (auto &it : layouts) {
    LayoutInfo &info = it.second;
    if (info.derivedEncodings.empty() ||
        !llvm::all_of(info.encodings, [&](Attribute enc) {
          return info.derivedEncodings.contains(enc);
        }))
      continue;
    if (Attribute original = getTensorEncoding(it.first))
      info.encodings.insert(original);
  }
  // Candidate sets for component-level resolution, captured before the
  // per-value rules below collapse them.
  llvm::MapVector<Value, SmallVector<Attribute>> componentCandidates;
  if (enableEnhance) {
    for (auto &it : layouts) {
      const LayoutInfo &info = it.second;
      if (!info.hardEncodings.empty() || info.encodings.size() <= 1 ||
          smallComponentPreferredEncoding.contains(it.first) ||
          !isa<RankedTensorType>(it.first.getType()))
        continue;
      bool blockedOnly = llvm::all_of(info.encodings, [](Attribute enc) {
        return isBlockedOrBlockedSliceEncoding(enc);
      });
      if (blockedOnly)
        componentCandidates[it.first] = SmallVector<Attribute>(
            info.encodings.begin(), info.encodings.end());
    }
  }
  for (auto &it : layouts) {
    LayoutInfo &info = it.second;
    if (info.encodings.size() <= 1)
      continue;
    Value value = it.first;
    Operation *defOp = value.getDefiningOp();
    if (!info.hardEncodings.empty()) {
      Attribute encoding = *info.hardEncodings.begin();
      info.encodings.clear();
      info.encodings.insert(encoding);
      info.hardEncodings.clear();
      info.hardEncodings.insert(encoding);
      continue;
    }
    if (auto preferred = smallComponentPreferredEncoding.lookup(value)) {
      if (info.encodings.contains(preferred)) {
        info.encodings.clear();
        info.encodings.insert(preferred);
        continue;
      }
    }
    if (!enableEnhance || !isExtensionTouchedValue(value) ||
        !shouldUseCostBasedResolution(info)) {
      // Derived (synthesized-parent) encodings are left to the cost-based
      // component resolution below.
      SmallVector<Attribute> legacy;
      for (Attribute e : info.encodings)
        if (!info.derivedEncodings.contains(e))
          legacy.push_back(e);
      if (legacy.empty())
        legacy.assign(info.encodings.begin(), info.encodings.end());
      Attribute encoding = legacy.front();
      bool isLoadOrStore =
          defOp && isa<LoadOp, StoreOp, AtomicRMWOp, AtomicCASOp>(defOp);
      for (Attribute e : legacy) {
        if ((isLoadOrStore && isa<BlockedEncodingAttr>(e)) ||
            (!isLoadOrStore && isa<MmaEncodingTrait>(e))) {
          encoding = e;
          break;
        }
      }
      info.encodings.clear();
      info.encodings.insert(encoding);
      continue;
    }

    int64_t cvtUnitCost = getConvertUnitCost(value);

    SmallVector<std::pair<Attribute, int64_t>> candidateCosts;
    for (Attribute enc : info.encodings) {
      if (narrowsScanAxis(value, enc))
        continue;
      int64_t cost = getDefiningOpConversionCost(value, enc);

      for (OpOperand &use : value.getUses())
        cost += getUseConversionCost(value, use, enc, cvtUnitCost);

      candidateCosts.push_back({enc, cost});
    }

    int64_t minCost = candidateCosts[0].second;
    for (auto &[enc, cost] : candidateCosts)
      minCost = std::min(minCost, cost);

    SmallVector<Attribute> tied;
    for (auto &[enc, cost] : candidateCosts)
      if (cost == minCost)
        tied.push_back(enc);

    // On a cost tie there is no concrete benefit in deviating from the OFF
    // baseline: backward-created values keep their original IR encoding, while
    // forward-propagated values keep the legacy forward-pass preference so a
    // 0-vs-0 tie cannot revert forward propagation back to an uncoalesced
    // default layout (e.g. bitonic sort sizePerThread=[8] -> [1]).
    Attribute bestEncoding = tied[0];
    if (tied.size() > 1) {
      if (backwardCreatedValues.contains(value)) {
        if (Attribute currentEncoding = getTensorEncoding(value);
            currentEncoding && llvm::is_contained(tied, currentEncoding))
          bestEncoding = currentEncoding;
      } else {
        SmallVector<Attribute> legacy;
        for (Attribute e : info.encodings)
          if (!info.derivedEncodings.contains(e))
            legacy.push_back(e);
        if (legacy.empty())
          legacy.assign(info.encodings.begin(), info.encodings.end());
        Attribute legacyEncoding = legacy.front();
        bool isLoadOrStore =
            defOp && isa<LoadOp, StoreOp, AtomicRMWOp, AtomicCASOp>(defOp);
        for (Attribute e : legacy) {
          if ((isLoadOrStore && isa<BlockedEncodingAttr>(e)) ||
              (!isLoadOrStore && isa<MmaEncodingTrait>(e))) {
            legacyEncoding = e;
            break;
          }
        }
        if (llvm::is_contained(tied, legacyEncoding))
          bestEncoding = legacyEncoding;
      }
    }
    info.encodings.clear();
    info.encodings.insert(bestEncoding);
  }
  if (!componentCandidates.empty())
    resolveConflictsByComponent(componentCandidates);
}

void LayoutPropagation::dump() {
  for (auto it : layouts) {
    llvm::errs() << "Value: ";
    OpPrintingFlags flags;
    flags.skipRegions();
    it.first.print(llvm::errs(), flags);
    llvm::errs() << " \n encoding:\n";
    for (auto encoding : it.second.encodings) {
      encoding.print(llvm::errs());
      llvm::errs() << "\n";
    }
    llvm::errs() << "--\n";
  }
}

void LayoutPropagation::rewrite() { rewriteRegion(funcOp->getRegion(0)); }

bool reduceToScalar(Operation *op) {
  // For reductions returning a scalar we can change the src encoding without
  // affecting the output.
  return isa<ReduceOp>(op) && !isa<RankedTensorType>(op->getResultTypes()[0]);
}

void LayoutPropagation::rewriteRegion(Region &region) {
  std::deque<Region *> queue = {&region};
  while (!queue.empty()) {
    Region *currentRegion = queue.front();
    queue.pop_front();
    for (Operation &op : currentRegion->getOps()) {
      bool needRewrite = false;
      SmallVector<Value> results = op.getResults();
      for (Value result : results) {
        auto it = layouts.find(result);
        // If we haven't mapped this value skip.
        if (it == layouts.end())
          continue;
        LayoutInfo &info = it->second;
        assert(info.encodings.size() == 1 &&
               "we should have resolved to a single encoding");
        auto encoding = cast<RankedTensorType>(result.getType()).getEncoding();
        // If the encoding is already what we want skip.
        if (encoding == *info.encodings.begin())
          continue;
        needRewrite = true;
      }
      if (needRewrite) {
        Operation *newOp = rewriteOp(&op);
        for (Region &R : newOp->getRegions())
          queue.push_back(&R);
      } else if (auto yieldOp = dyn_cast<scf::YieldOp>(&op)) {
        rewriteYieldOp(yieldOp);
      } else if (auto conditionOp = dyn_cast<scf::ConditionOp>(&op)) {
        rewriteConditionOp(conditionOp);
      } else if (reduceToScalar(&op)) {
        rewriteReduceToScalar(&op);
      } else if (auto assertOp = dyn_cast<AssertOp>(&op)) {
        rewriteAssertOp(assertOp);
      } else {
        // If we don't need to rewrite the op we still need to remap the
        // operands.
        //
        // Phase 2 may have retagged a store's value. A store needs ptr/value/
        // mask on one encoding, so move the whole store onto that layout only
        // when every tensor operand already resolves to it; otherwise keep the
        // per-operand remap (which converts the value back).
        Attribute storeEncoding;
        if (enableEnhance) {
          if (auto storeOp = dyn_cast<StoreOp>(&op)) {
            if (smallComponentPreferredEncoding.contains(storeOp.getValue())) {
              if (auto it = layouts.find(storeOp.getValue());
                  it != layouts.end()) {
                Attribute candidate = *it->second.encodings.begin();
                bool allOperandsMatch =
                    llvm::all_of(op.getOpOperands(), [&](OpOperand &operand) {
                      if (!isa<RankedTensorType>(operand.get().getType()))
                        return true;
                      auto operandIt = layouts.find(operand.get());
                      return operandIt != layouts.end() &&
                             *operandIt->second.encodings.begin() == candidate;
                    });
                if (allOperandsMatch)
                  storeEncoding = candidate;
              }
            }
          }
        }
        for (OpOperand &operand : op.getOpOperands()) {
          if (storeEncoding && isa<RankedTensorType>(operand.get().getType())) {
            Value newOperand = getValueAs(operand.get(), storeEncoding);
            op.setOperand(operand.getOperandNumber(), newOperand);
            continue;
          }
          auto it = layouts.find(operand.get());
          if (it == layouts.end())
            continue;
          Attribute encoding =
              cast<RankedTensorType>(operand.get().getType()).getEncoding();
          Value newOperand = getValueAs(operand.get(), encoding);
          op.setOperand(operand.getOperandNumber(), newOperand);
        }
        for (Region &R : op.getRegions())
          queue.push_back(&R);
      }
    }
  }
  // A phase extension can retag a value so that an op queued for deletion still
  // has a live use; skip erasing those. With all extensions off the queue only
  // holds fully-replaced ops, so this matches the original unconditional erase.
  for (Operation *op : llvm::reverse(opToDelete)) {
    if (enableEnhance && !allResultsHaveNoUses(op))
      continue;
    op->erase();
  }
}

void LayoutPropagation::map(Value old, Value newV) {
  rewriteMapping[{old, cast<RankedTensorType>(newV.getType()).getEncoding()}] =
      newV;
}

Value LayoutPropagation::getRewrittenValue(Value value) {
  auto tensorType = dyn_cast<RankedTensorType>(value.getType());
  if (!tensorType)
    return value;
  auto layoutIt = layouts.find(value);
  if (layoutIt == layouts.end()) {
    return value;
  }
  assert(layoutIt->second.encodings.size() == 1 &&
         "we should have resolved to a single encoding");
  Attribute encodingPicked = *(layoutIt->second.encodings.begin());
  if (encodingPicked == tensorType.getEncoding())
    return value;
  return rewriteMapping.at({value, encodingPicked});
}

Value LayoutPropagation::getValueAs(Value value, Attribute encoding) {
  if (auto tensorType = dyn_cast<RankedTensorType>(value.getType())) {
    Value rewrittenValue = getRewrittenValue(value);
    if (cast<RankedTensorType>(rewrittenValue.getType()).getEncoding() ==
        encoding)
      return rewrittenValue;
    OpBuilder rewriter(value.getContext());
    rewriter.setInsertionPointAfterValue(rewrittenValue);
    auto tmpType = tensorType.cloneWithEncoding(encoding);
    Value converted = ConvertLayoutOp::create(rewriter, value.getLoc(), tmpType,
                                              rewrittenValue);
    // TODO: we could cache the conversion.
    return converted;
  }
  return value;
}

Operation *LayoutPropagation::cloneElementwise(OpBuilder &rewriter,
                                               Operation *op,
                                               Attribute encoding) {
  Operation *newOp = rewriter.clone(*op);

  Attribute operandEnc;
  if (op->getNumOperands() > 0) {
    // Encoding-uniform pure ops transfer the layout as an identity function;
    // they have no transfer function for inferSrcEncoding to consult. Only the
    // phase extensions retag such ops, so the check is gated on enhance.
    if (enableEnhance && isEncodingUniformPureOp(op))
      operandEnc = encoding;
    for (auto operand : op->getOperands()) {
      if (operandEnc)
        break;
      auto ty =
          dyn_cast<RankedTensorType>(getRewrittenValue(operand).getType());
      if (!ty)
        continue;
      auto enc = ty.getEncoding();
      if (inferDstEncoding(op, enc) == encoding) {
        operandEnc = enc;
        break;
      }
    }
    if (!operandEnc)
      operandEnc = inferSrcEncoding(op, encoding);
    assert(operandEnc);
  }

  for (OpOperand &operand : op->getOpOperands()) {
    newOp->setOperand(operand.getOperandNumber(),
                      getValueAs(operand.get(), operandEnc));
  }

  for (unsigned i = 0, e = op->getNumResults(); i < e; ++i) {
    auto origType = dyn_cast<RankedTensorType>(op->getResult(i).getType());
    if (!origType)
      continue;
    auto newType = origType.cloneWithEncoding(encoding);
    newOp->getResult(i).setType(newType);
#ifdef __TLE__
    // Layout propagation may clone a soft producer in another representation.
    // Do not retain the old result's layout marker on this clone. Explicit
    // convert_layout anchors keep their hard encoding in resolveConflicts.
    if (Attribute requested = getTleExplicitResultEncoding(newOp, i))
      if (requested != newType.getEncoding())
        newOp->removeAttr(getTleExplicitEncodingAttrName(i));
#endif
  }
  return newOp;
}

Operation *LayoutPropagation::rewriteForOp(scf::ForOp forOp) {
  SmallVector<Value> operands;
  OpBuilder rewriter(forOp);
  for (auto [operand, result] :
       llvm::zip(forOp.getInitArgs(), forOp.getResults())) {
    Value convertedOperand = operand;
    if (layouts.count(result))
      convertedOperand =
          getValueAs(operand, *layouts[result].encodings.begin());
    operands.push_back(convertedOperand);
  }
  auto newForOp =
      scf::ForOp::create(rewriter, forOp.getLoc(), forOp.getLowerBound(),
                         forOp.getUpperBound(), forOp.getStep(), operands);
  newForOp->setAttrs(forOp->getAttrs());
#ifdef __TLE__
  // The rebuilt loop signature comes from the converted init operands.
  // Result markers copied from the old signature are soft propagation data,
  // not an instruction to reinterpret the new loop-carried representation.
  for (auto result : newForOp->getResults()) {
    auto type = dyn_cast<RankedTensorType>(result.getType());
    unsigned i = result.getResultNumber();
    if (Attribute requested = getTleExplicitResultEncoding(newForOp, i))
      if (type && requested != type.getEncoding())
        newForOp->removeAttr(getTleExplicitEncodingAttrName(i));
  }
#endif
  newForOp.getBody()->getOperations().splice(
      newForOp.getBody()->getOperations().begin(),
      forOp.getBody()->getOperations());

  for (auto [oldResult, newResult] :
       llvm::zip(forOp.getResults(), newForOp.getResults())) {
    if (oldResult.getType() == newResult.getType()) {
      oldResult.replaceAllUsesWith(newResult);
      continue;
    }
    map(oldResult, newResult);
  }

  for (auto [oldArg, newArg] : llvm::zip(forOp.getBody()->getArguments(),
                                         newForOp.getBody()->getArguments())) {
    if (oldArg.getType() == newArg.getType()) {
      oldArg.replaceAllUsesWith(newArg);
      continue;
    }
    map(oldArg, newArg);
  }
  return newForOp.getOperation();
}

Operation *LayoutPropagation::rewriteWhileOp(scf::WhileOp whileOp) {
  SmallVector<Value> operands;
  SmallVector<Type> returnTypes;
  OpBuilder rewriter(whileOp);
  for (auto [operand, arg] :
       llvm::zip(whileOp->getOperands(), whileOp.getBeforeArguments())) {
    Value convertedOperand = operand;
    if (layouts.count(arg))
      convertedOperand = getValueAs(operand, *layouts[arg].encodings.begin());
    operands.push_back(convertedOperand);
  }
  for (Value ret : whileOp.getResults()) {
    auto it = layouts.find(ret);
    if (it == layouts.end()) {
      returnTypes.push_back(ret.getType());
      continue;
    }
    auto origType = dyn_cast<RankedTensorType>(ret.getType());
    auto newType = origType.cloneWithEncoding(it->second.encodings[0]);
    returnTypes.push_back(newType);
  }

  auto newWhileOp =
      scf::WhileOp::create(rewriter, whileOp.getLoc(), returnTypes, operands);
  SmallVector<Type> argsTypesBefore;
  for (Value operand : operands)
    argsTypesBefore.push_back(operand.getType());
  SmallVector<Location> bbArgLocsBefore(argsTypesBefore.size(),
                                        whileOp.getLoc());
  SmallVector<Location> bbArgLocsAfter(returnTypes.size(), whileOp.getLoc());
  rewriter.createBlock(&newWhileOp.getBefore(), {}, argsTypesBefore,
                       bbArgLocsBefore);
  rewriter.createBlock(&newWhileOp.getAfter(), {}, returnTypes, bbArgLocsAfter);

  for (int i = 0; i < whileOp.getNumRegions(); ++i) {
    newWhileOp->getRegion(i).front().getOperations().splice(
        newWhileOp->getRegion(i).front().getOperations().begin(),
        whileOp->getRegion(i).front().getOperations());
  }

  auto remapArg = [&](Value oldVal, Value newVal) {
    if (oldVal.getType() == newVal.getType())
      oldVal.replaceAllUsesWith(newVal);
    else
      map(oldVal, newVal);
  };
  for (auto [oldResult, newResult] :
       llvm::zip(whileOp.getResults(), newWhileOp.getResults()))
    remapArg(oldResult, newResult);
  for (auto [oldArg, newArg] :
       llvm::zip(whileOp.getBeforeArguments(), newWhileOp.getBeforeArguments()))
    remapArg(oldArg, newArg);
  for (auto [oldArg, newArg] :
       llvm::zip(whileOp.getAfterArguments(), newWhileOp.getAfterArguments()))
    remapArg(oldArg, newArg);
  return newWhileOp.getOperation();
}

Operation *LayoutPropagation::rewriteIfOp(scf::IfOp ifOp) {
  SmallVector<Value> operands;
  OpBuilder rewriter(ifOp);
  SmallVector<Type> newResultTypes(ifOp->getResultTypes());
  for (unsigned i = 0, e = ifOp->getNumResults(); i < e; ++i) {
    auto it = layouts.find(ifOp->getResult(i));
    if (it == layouts.end())
      continue;
    auto origType = cast<RankedTensorType>(ifOp->getResult(i).getType());
    Attribute encoding = *(it->second.encodings.begin());
    newResultTypes[i] = origType.cloneWithEncoding(encoding);
  }
  auto newIfOp = scf::IfOp::create(rewriter, ifOp.getLoc(), newResultTypes,
                                   ifOp.getCondition(), true, true);
  newIfOp.getThenRegion().takeBody(ifOp.getThenRegion());
  newIfOp.getElseRegion().takeBody(ifOp.getElseRegion());
  for (auto [oldResult, newResult] :
       llvm::zip(ifOp.getResults(), newIfOp.getResults())) {
    if (oldResult.getType() == newResult.getType()) {
      oldResult.replaceAllUsesWith(newResult);
      continue;
    }
    map(oldResult, newResult);
  }
  return newIfOp.getOperation();
}

void LayoutPropagation::rewriteYieldOp(scf::YieldOp yieldOp) {
  Operation *parentOp = yieldOp->getParentOp();
  for (OpOperand &operand : yieldOp->getOpOperands()) {
    Type yieldType = operand.get().getType();
    if (isa<scf::ForOp, scf::IfOp>(parentOp))
      yieldType = parentOp->getResult(operand.getOperandNumber()).getType();
    if (auto whileOp = dyn_cast<scf::WhileOp>(parentOp))
      yieldType =
          whileOp.getBeforeArguments()[operand.getOperandNumber()].getType();
    auto tensorType = dyn_cast<RankedTensorType>(yieldType);
    if (!tensorType)
      continue;
    Value newOperand = getValueAs(operand.get(), tensorType.getEncoding());
    yieldOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutPropagation::rewriteConditionOp(scf::ConditionOp conditionOp) {
  scf::WhileOp whileOp = cast<scf::WhileOp>(conditionOp->getParentOp());
  for (unsigned i = 1; i < conditionOp->getNumOperands(); ++i) {
    OpOperand &operand = conditionOp->getOpOperand(i);
    Type argType = whileOp->getResult(operand.getOperandNumber() - 1).getType();
    auto tensorType = dyn_cast<RankedTensorType>(argType);
    if (!tensorType)
      continue;
    Value newOperand = getValueAs(operand.get(), tensorType.getEncoding());
    conditionOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutPropagation::rewriteReduceToScalar(Operation *reduceOp) {
  OpBuilder rewriter(reduceOp);
  Attribute srcEncoding;
  // Since all the operands need to have the same encoding pick the first one
  // and use it for all the operands.
  for (Value operand : reduceOp->getOperands()) {
    auto it = layouts.find(operand);
    if (it != layouts.end()) {
      srcEncoding = it->second.encodings[0];
      break;
    }
  }
  if (!srcEncoding)
    return;
  for (OpOperand &operand : reduceOp->getOpOperands()) {
    Value newOperand = getValueAs(operand.get(), srcEncoding);
    reduceOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutPropagation::rewriteAssertOp(AssertOp assertOp) {
  Attribute srcEncoding;
  // Only need to deal with the first operand which is the condition tensor.
  Value operand = assertOp->getOperand(0);
  auto it = layouts.find(operand);
  if (it == layouts.end())
    return;
  srcEncoding = it->second.encodings[0];
  Value newOperand = getValueAs(operand, srcEncoding);
  assertOp->setOperand(0, newOperand);
}

Operation *LayoutPropagation::rewriteOp(Operation *op) {
  opToDelete.insert(op);
  if (auto forOp = dyn_cast<scf::ForOp>(op))
    return rewriteForOp(forOp);
  if (auto whileOp = dyn_cast<scf::WhileOp>(op))
    return rewriteWhileOp(whileOp);
  if (auto ifOp = dyn_cast<scf::IfOp>(op))
    return rewriteIfOp(ifOp);
  OpBuilder rewriter(op);
  Attribute encoding = [&]() {
    if (!enableEnhance)
      return *layouts[op->getResult(0)].encodings.begin();

    // Pick the resolved encoding from the first tracked result: result 0 may
    // not be tracked, since the phases can retag only some results of a
    // multi-result op (e.g. a value/index reduce).
    for (Value result : op->getResults()) {
      auto it = layouts.find(result);
      if (it != layouts.end() && !it->second.encodings.empty())
        return *it->second.encodings.begin();
    }
    return Attribute();
  }();
  assert(encoding && "rewriteOp called on op with no tracked result encoding");
  if (auto convertOp = dyn_cast<ConvertLayoutOp>(op)) {
    Attribute srcEncoding = convertOp.getSrc().getType().getEncoding();
    auto it = layouts.find(convertOp.getSrc());
    if (it != layouts.end())
      srcEncoding = *(it->second.encodings.begin());
    Value src = getValueAs(convertOp.getSrc(), srcEncoding);
    auto tensorType = cast<RankedTensorType>(op->getResult(0).getType());
    // When a phase retagged the source onto the result encoding this becomes
    // an identity convert; keep emitting it here (at the original position)
    // and let the canonicalizer fold it.
    auto newType = tensorType.cloneWithEncoding(encoding);
    auto cvt = ConvertLayoutOp::create(rewriter, op->getLoc(), newType, src);
#ifdef __TLE__
    if (Attribute encoding = getTleExplicitResultEncoding(op, 0))
      setTleExplicitResultEncoding(cvt.getOperation(), 0, encoding);
#endif
    map(op->getResult(0), cvt.getResult());
    return cvt.getOperation();
  }
  if (canFoldIntoConversion(op, encoding)) {
    Operation *newOp = rewriter.clone(*op);
    auto tensorType = cast<RankedTensorType>(op->getResult(0).getType());
    auto newType = tensorType.cloneWithEncoding(encoding);
    auto cvt = ConvertLayoutOp::create(rewriter, op->getLoc(), newType,
                                       newOp->getResult(0));
    map(op->getResult(0), cvt.getResult());
    return cvt.getOperation();
  }
  // The phase extensions can assign a non-anchor (cheap) load a new result
  // encoding, e.g. backward propagation pulling a store's layout up to the
  // load. Rewrite it in place by retagging its tensor operands; the elementwise
  // path below has no transfer function for a load and would hit the fatal
  // error.
  if (enableEnhance) {
    if (auto loadOp = dyn_cast<LoadOp>(op)) {
      Operation *newOp = rewriter.clone(*op);
      for (OpOperand &operand : op->getOpOperands()) {
        Value oldOperand = operand.get();
        if (!isa<RankedTensorType>(oldOperand.getType()))
          continue;
        newOp->setOperand(operand.getOperandNumber(),
                          getValueAs(oldOperand, encoding));
      }
      auto tensorType = cast<RankedTensorType>(op->getResult(0).getType());
      newOp->getResult(0).setType(tensorType.cloneWithEncoding(encoding));
      map(op->getResult(0), newOp->getResult(0));
      return newOp;
    }
  }
  if (op->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
      op->hasTrait<OpTrait::Elementwise>() || isPassthroughWaitLikeOp(op) ||
      isa<ReduceOp, ExpandDimsOp, ReshapeOp, TransOp, JoinOp, SplitOp, GatherOp,
          ConvertLayoutOp>(op) ||
      (enableEnhance && isEncodingUniformPureOp(op))) {
    Operation *newOp = cloneElementwise(rewriter, op, encoding);
    for (auto [oldResult, newResult] :
         llvm::zip(op->getResults(), newOp->getResults())) {
      if (oldResult.getType() == newResult.getType()) {
        oldResult.replaceAllUsesWith(newResult);
        continue;
      }
      map(oldResult, newResult);
    }
    return newOp;
  }
  llvm::report_fatal_error("unexpected op in rewrite");
  return nullptr;
}

bool isExpensiveLoadWithAxisInfo(LoadOp loadOp,
                                 ModuleAxisInfoAnalysis &axisInfoAnalysis) {
  if (loadOp.getIsVolatile())
    return true;
  if (!isExpensiveLoadOrStore(loadOp))
    return false;

  auto ptrType = dyn_cast<RankedTensorType>(loadOp.getPtr().getType());
  if (!ptrType)
    return true;
  AxisInfo *axisInfo = axisInfoAnalysis.getAxisInfo(loadOp.getPtr());
  if (!axisInfo ||
      axisInfo->getConstancy().size() != static_cast<size_t>(ptrType.getRank()))
    return true;

  auto mod = loadOp->getParentOfType<ModuleOp>();
  int numWarps = triton::gpu::lookupNumWarps(loadOp);
  int threadsPerWarp = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
  int64_t expensiveThreshold = numWarps * threadsPerWarp;

  int64_t uniqueElements = 1;
  for (auto [dim, constancy] :
       llvm::zip(ptrType.getShape(), axisInfo->getConstancy())) {
    int64_t uniqueAlongDim =
        llvm::divideCeil(dim, std::max<int64_t>(constancy, 1));
    if (uniqueAlongDim >= llvm::divideCeil(expensiveThreshold, uniqueElements))
      return true;
    uniqueElements *= uniqueAlongDim;
  }
  return false;
}

bool canBeRemat(Operation *op, ModuleAxisInfoAnalysis *axisInfo,
                bool enableEnhance = false) {
  if (isExplicitLayoutConversion(op))
    return false;
  if (auto load = dyn_cast<LoadOp>(op))
    return (!enableEnhance || !load.getIsVolatile()) &&
           !(axisInfo ? isExpensiveLoadWithAxisInfo(load, *axisInfo)
                      : isExpensiveLoadOrStore(load));
  if (isa<StoreOp>(op))
    return !isExpensiveLoadOrStore(op);
  if (isa<AtomicRMWOp, AtomicCASOp, DotOp>(op))
    return false;
  if (auto gather = dyn_cast<GatherOp>(op))
    return !gather.getEfficientLayout();

  if (isa<scf::WhileOp, scf::ConditionOp>(op))
    return false;

  return true;
}

// A coalesced ("expensive") load normally blocks rematerialization, except a
// vector-sized load (<= one 128-bit fragment per thread): the duplicate is one
// extra L1-resident load, cheaper than the convert's smem round trip. This is
// the per-row scale/bias/mask vector broadcast onto an accumulator. The
// duplicate must keep the access pattern (see isOrderIndifferentAccess).
static bool isDuplicableLoadInEncoding(Operation *op, Attribute encoding,
                                       ModuleAxisInfoAnalysis *axisInfo) {
  auto loadOp = dyn_cast<LoadOp>(op);
  if (!loadOp || loadOp.getIsVolatile() || !encoding)
    return false;
  auto ptrType = dyn_cast<RankedTensorType>(loadOp.getPtr().getType());
  auto resultType = dyn_cast<RankedTensorType>(loadOp.getType());
  if (!ptrType || !resultType)
    return false;
  Type elementType = resultType.getElementType();
  if (!elementType.isIntOrFloat())
    return false;

  // Duplicating pays off only when it removes an expensive convert: a row
  // broadcast onto an MMA accumulator, which costs a shared memory round trip.
  // A blocked-slice (FMA accumulator) convert is cheap, so replicating the load
  // across its warps costs more than it saves. Reject blocked-slice targets.
  if (isSliceEncoding(encoding) && !isMmaSliceEncoding(encoding))
    return false;

  auto mod = op->getParentOfType<ModuleOp>();
  int64_t numThreads =
      lookupNumWarps(op) * TritonGPUDialect::getThreadsPerWarp(mod);
  int64_t elemsPerThread =
      (resultType.getNumElements() + numThreads - 1) / numThreads;
  if (elemsPerThread * elementType.getIntOrFloatBitWidth() > 128)
    return false;

  // The consumer encoding may replicate the value across warps with many
  // elements per thread. Cap that replicated footprint inside loops (256 bits)
  // and for straight-line MMA-slice targets (128 bits, avoiding 16x scalar
  // bias-load replication on register-bound SQMMA epilogues).
  bool inLoop = op->getParentOfType<scf::ForOp>() != nullptr ||
                op->getParentOfType<scf::WhileOp>() != nullptr;
  if (inLoop || isMmaSliceEncoding(encoding)) {
    auto targetType = resultType.cloneWithEncoding(encoding);
    if (int64_t(getTotalElemsPerThread(targetType)) *
            elementType.getIntOrFloatBitWidth() >
        (inLoop ? 256 : 128))
      return false;
  }

  if (preservesWritebackMemoryAccess(ptrType, resultType, encoding,
                                     /*allowNarrowerContiguity=*/false))
    return true;
  // The order-indifference relaxation is limited to straight-line code: for a
  // loop-resident scatter load the retag reshapes every iteration's request
  // stream together with the loop-carried accumulator, degrading the access.
  return !inLoop && isOrderIndifferentAccess(axisInfo, loadOp.getPtr());
}

// A remat must eliminate a layout boundary, not relocate it. If the convert's
// result reaches another convert through layout-transparent ops (view/shape and
// single-tensor-operand elementwise), its target encoding is an intermediate
// stop and committing into it keeps the convert count unchanged; reject such
// roots so the downstream convert absorbs the chain. An op combining the value
// with other tensors genuinely consumes the encoding and ends the walk.
static bool convertResultReachesAnotherConvert(ConvertLayoutOp convertOp) {
  constexpr int kMaxForwardDepth = 4;
  auto isLayoutTransparentUser = [](Operation *op) {
    if (isa<ExpandDimsOp, BroadcastOp, ReshapeOp, TransOp>(op))
      return true;
    if (!op->hasTrait<OpTrait::Elementwise>() || op->getNumRegions() != 0)
      return false;
    int tensorOperands = llvm::count_if(op->getOperands(), [](Value operand) {
      return isa<RankedTensorType>(operand.getType());
    });
    return tensorOperands == 1;
  };

  SmallVector<std::pair<Value, int>> queue{{convertOp.getResult(), 0}};
  while (!queue.empty()) {
    auto [value, depth] = queue.pop_back_val();
    if (depth >= kMaxForwardDepth)
      continue;
    for (Operation *user : value.getUsers()) {
      if (isa<ConvertLayoutOp>(user))
        return true;
      if (!isLayoutTransparentUser(user))
        continue;
      for (Value result : user->getResults())
        if (isa<RankedTensorType>(result.getType()))
          queue.push_back({result, depth + 1});
    }
  }
  return false;
}

void LayoutRematerialization::updateRematMapping(
    SmallVector<std::tuple<Value, Value>> &values) {
  for (auto [old, newV] : values) {
    auto it = mappedValues.find(old);
    if (it != mappedValues.end()) {
      Attribute encoding = it->second;
      auto rematIt = rematMapping.find({old, it->second});
      assert(rematIt != rematMapping.end());
      Value replacedValue = rematIt->second;
      rematMapping.erase(rematIt);
      mappedValues.erase(it);
      // Loop through the replacement value to find the new version of remat
      // value. This should be okay as the number of values should be small.
      for (auto [before, after] : values) {
        if (before == replacedValue) {
          replacedValue = after;
          break;
        }
      }
      rematMapping[{newV, encoding}] = replacedValue;
      mappedValues[newV] = encoding;
    }
  }
}

void LayoutRematerialization::rewriteSlice(SetVector<Value> &slice,
                                           DenseMap<Value, Attribute> &layout,
                                           ConvertLayoutOp convertOp,
                                           IRMapping &mapping) {
  SetVector<Operation *> opsToRewrite;
  // Keep track of yield operands that need to be duplicated.
  DenseMap<Operation *, SmallVector<int>> yieldOperandsMap;
  // Keep these around to remove them from the slice after our collection pass
  // This ensures we don't duplicate them during an for rewrite or causing the
  // for/yield to fall out of sync
  SetVector<Value> valuesWithExistingRemat;
  for (Value v : slice) {
    auto layoutIt = layout.find(v);
    assert(layoutIt != layout.end());
    // If we already have a remat value for this value, use it.
    if (Value remat = getRematValue(v, layoutIt->second)) {
      mapping.map(v, remat);
      valuesWithExistingRemat.insert(v);
      continue;
    }
    if (v.getDefiningOp()) {
      opsToRewrite.insert(v.getDefiningOp());
      if (auto ifOp = v.getDefiningOp<scf::IfOp>()) {
        unsigned operandIdx = cast<OpResult>(v).getResultNumber();
        opsToRewrite.insert(ifOp.thenYield().getOperation());
        yieldOperandsMap[ifOp.thenYield()].push_back(operandIdx);
        opsToRewrite.insert(ifOp.elseYield().getOperation());
        yieldOperandsMap[ifOp.elseYield()].push_back(operandIdx);
      }
    } else {
      BlockArgument blockArg = cast<BlockArgument>(v);
      Operation *parentOp = blockArg.getOwner()->getParentOp();
      if (auto loopOp = cast<LoopLikeOpInterface>(parentOp)) {
        opsToRewrite.insert(loopOp.getOperation());
        OpOperand *operand = loopOp.getTiedLoopYieldedValue(blockArg);
        auto yieldOp = blockArg.getOwner()->getTerminator();
        yieldOperandsMap[yieldOp].push_back(operand->getOperandNumber());
        opsToRewrite.insert(yieldOp);
      }
    }
  }
  slice.set_subtract(valuesWithExistingRemat);
  opsToRewrite = mlir::topologicalSort(opsToRewrite);

  // replaceAllUsesWith calls delayed until after initial rewrite.
  // This is required for slice.count(value) to work mid rewrite.
  SmallVector<std::tuple<Value, Value>> replacements;

  SmallVector<Operation *> deadOps;
  IRRewriter builder(slice.begin()->getContext());
  for (Operation *op : opsToRewrite) {
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      // Keep a mapping of the operands index to the new operands index.
      SmallVector<std::pair<size_t, size_t>> argMapping;
      SmallVector<Value> newOperands;
      for (auto arg : forOp.getRegionIterArgs()) {
        if (slice.count(arg)) {
          OpOperand &initVal = *forOp.getTiedLoopInit(arg);
          argMapping.push_back(std::make_pair(
              forOp.getTiedLoopResult(&initVal).getResultNumber(),
              forOp.getInitArgs().size() + newOperands.size()));
          newOperands.push_back(mapping.lookup(initVal.get()));
        }
      }
      // Create a new for loop with the new operands.
      scf::ForOp newForOp = replaceForOpWithNewSignature(
          builder, forOp, newOperands, replacements);
      deadOps.push_back(forOp.getOperation());
      Block &loopBody = *newForOp.getBody();
      for (auto m : argMapping) {
        mapping.map(forOp.getResult(m.first), newForOp.getResult(m.second));
        int numIndVars = newForOp.getNumInductionVars();
        mapping.map(loopBody.getArgument(m.first + numIndVars),
                    loopBody.getArgument(m.second + numIndVars));
        LLVM_DEBUG({
          DBGS() << "mapping forOp "
                 << loopBody.getArgument(m.first + numIndVars) << " to "
                 << loopBody.getArgument(m.second + numIndVars) << '\n';
        });
        // The result is not in the layout/slice, the argument is.
        Value oldArg = loopBody.getArgument(m.first + numIndVars);
        addRematValue(newForOp.getResult(m.first), layout[oldArg],
                      newForOp.getResult(m.second));
        addRematValue(oldArg, layout[oldArg],
                      loopBody.getArgument(m.second + numIndVars));
      }
      continue;
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      SmallVector<Type> newTypes;
      for (auto res : ifOp.getResults()) {
        if (slice.count(res)) {
          auto it = layout.find(res);
          assert(it != layout.end());

          auto oldType = cast<RankedTensorType>(res.getType());
          auto newType = oldType.cloneWithEncoding(it->second);
          newTypes.push_back(newType);
        }
      }
      scf::IfOp newIfOp =
          replaceIfOpWithNewSignature(builder, ifOp, newTypes, replacements);
      unsigned oldIdx = 0;
      unsigned newIdx = ifOp.getNumResults();
      for (auto res : ifOp.getResults()) {
        if (slice.count(res)) {
          // Why can't we use res instead of ifOp.getResult(oldIdx)?
          mapping.map(ifOp.getResult(oldIdx), newIfOp.getResult(newIdx));
          addRematValue(ifOp.getResult(oldIdx), layout[res],
                        newIfOp.getResult(newIdx));
          ++newIdx;
        }
        ++oldIdx;
      }
      deadOps.push_back(ifOp.getOperation());
      continue;
    }
    builder.setInsertionPoint(op);
    if (auto yieldOp = dyn_cast<scf::YieldOp>(op)) {
      auto yieldOperands = llvm::to_vector(yieldOp.getOperands());
      SmallVector<int> operandsToRewrite = yieldOperandsMap[op];
      // Sort so that operands are added in the same order as the new scf
      // results/arguments.
      std::sort(operandsToRewrite.begin(), operandsToRewrite.end());
      for (int operandIdx : operandsToRewrite) {
        yieldOperands.push_back(mapping.lookup(yieldOp.getOperand(operandIdx)));
      }
      scf::YieldOp::create(builder, op->getLoc(), yieldOperands);
      op->erase();
      continue;
    }
    if (isa<arith::ConstantOp>(op)) {
      Operation *newOp = builder.clone(*op);
      auto tensorType = cast<RankedTensorType>(op->getResult(0).getType());
      auto newType = tensorType.cloneWithEncoding(layout[op->getResult(0)]);
      auto cvt = ConvertLayoutOp::create(builder, op->getLoc(), newType,
                                         newOp->getResult(0));
      mapping.map(op->getResult(0), cvt.getResult());
      addRematValue(op->getResult(0), layout[op->getResult(0)],
                    cvt.getResult());
      continue;
    }
    Operation *newOp = builder.clone(*op, mapping);
    for (auto [old, newV] : llvm::zip(op->getResults(), newOp->getResults())) {
      auto it = layout.find(old);
      if (it == layout.end())
        continue;
      auto newType =
          cast<RankedTensorType>(old.getType()).cloneWithEncoding(it->second);
      newV.setType(newType);
#ifdef __TLE__
      // This is an additional materialization for a conversion's consumers.
      // The original producer retains its explicit contract; a clone in a
      // different layout must not inherit the original result's marker.
      auto resultNumber = cast<OpResult>(old).getResultNumber();
      if (Attribute explicitEncoding =
              getTleExplicitResultEncoding(newOp, resultNumber)) {
        if (explicitEncoding != newType.getEncoding())
          newOp->removeAttr(getTleExplicitEncodingAttrName(resultNumber));
      }
#endif // __TLE__
      addRematValue(old, it->second, newV);
    }
#ifdef __TLE__
    if (Attribute memoryEncoding = getTleExplicitMemoryEncoding(newOp)) {
      Value pointer = getMemAccessPtr(newOp);
      auto pointerType =
          pointer ? dyn_cast<RankedTensorType>(pointer.getType()) : nullptr;
      if (pointerType && pointerType.getEncoding() != memoryEncoding)
        newOp->removeAttr(getTleExplicitMemoryEncodingAttrName());
    }
#endif // __TLE__
  }
  // Check mapping and see if there are existing convertOps on the old Argument
  convertOp.replaceAllUsesWith(mapping.lookup(convertOp.getSrc()));
  opToDelete.insert(convertOp);

  updateRematMapping(replacements);
  for (auto &kv : replacements) {
    builder.replaceAllUsesWith(std::get<0>(kv), std::get<1>(kv));
  }

  for (Operation *op : deadOps)
    opToDelete.insert(op);
}

void LayoutRematerialization::rewriteSlice(SetVector<Value> &slice,
                                           DenseMap<Value, Attribute> &layout,
                                           ConvertLayoutOp convertOp) {
  IRMapping mapping;
  rewriteSlice(slice, layout, convertOp, mapping);
}

LogicalResult LayoutRematerialization::getConvertBackwardSlice(
    OpOperand &root, Attribute rootEncoding, SetVector<Value> &slice,
    DenseMap<Value, Attribute> &layout,
    std::function<bool(Operation *)> stopPropagation, unsigned maxSliceSize) {
  // Allow re-using existing conversions for a value. Check dominance of any
  // reusable materializations against the root value. This is sufficient
  // because the conversions are processed in post-order.
  auto getExistingConversion = [&](OpOperand &value, Attribute encoding) {
    Value remat = getRematValue(value.get(), encoding);
    if (!remat)
      return Value();
    // `value` can be replaced with an existing rematerialization if it
    // dominates the current use of value.
    Operation *user = value.getOwner();
    if (domInfo.properlyDominates(remat, user)) {
      return remat;
    }
    // FIXME: If the current user is a conversion, then we know it will become
    // a no-op when its operand is replaced with `remat`, but we need to check
    // that its users are all dominated by `remat` so the IR is valid.
    // if (isa<ConvertLayoutOp>(user) && remat.getDefiningOp() &&
    //     domInfo.properlyDominates(user, remat.getDefiningOp())) {
    //   for (Operation *op : user->getUsers()) {
    //     if (!domInfo.dominates(remat, op))
    //       return Value();
    //   }
    //   return remat;
    // }
    return Value();
  };

  return mlir::getConvertBackwardSlice(root, slice, rootEncoding, layout,
                                       stopPropagation, getExistingConversion,
                                       maxSliceSize);
}

LogicalResult LayoutRematerialization::getRematerializableSlice(
    OpOperand &root, Attribute rootEncoding, SetVector<Value> &sliceArg,
    DenseMap<Value, Attribute> &layoutArg,
    std::function<bool(Operation *)> stopPropagation, unsigned maxSliceSize,
    bool allowDuplicableLoads) {
  // A failed attempt must not leak a partial slice/layout into a later branch
  // or hoist decision. This is required when both sides of a conditional
  // share the same candidate state.
  auto slice = sliceArg;
  auto layout = layoutArg;
  LogicalResult result = getConvertBackwardSlice(
      root, rootEncoding, slice, layout, stopPropagation, maxSliceSize);
  if (result.failed() || slice.empty())
    return failure();

  // Check if all the operations in the slice can be rematerialized.
  for (Value v : slice) {
    Operation *op = v.getDefiningOp();
    if (!op)
      continue;
    bool rematerializable = canBeRemat(op, axisInfoAnalysis, enableEnhance);
    rematerializable |=
        allowDuplicableLoads &&
        isDuplicableLoadInEncoding(op, layout.lookup(v), axisInfoAnalysis);
    if (!rematerializable)
      return failure();
  }

  // A duplicable-load remat must not cross a tt.dot that downgrades the
  // accumulator's register tiling: retagging the accumulator into the small
  // store layout cripples the tile. The intended use (a row broadcast onto an
  // accumulator) never retags the dot. Scoped to the duplicable-load path since
  // otherwise the slice already fails at the dot's input loads.
  if (allowDuplicableLoads) {
    for (Value v : slice) {
      Operation *op = v.getDefiningOp();
      if (!op || !isa<mlir::triton::DotOpInterface>(op))
        continue;
      auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
      Attribute newEncoding = layout.lookup(op->getResult(0));
      if (!resultType || !resultType.getEncoding() || !newEncoding)
        continue;
      ArrayRef<int64_t> shape = resultType.getShape();
      if (getTotalElemsPerThread(newEncoding, shape) <
          getTotalElemsPerThread(resultType.getEncoding(), shape))
        return failure();
    }
  }
  sliceArg = std::move(slice);
  layoutArg = std::move(layout);
  return success();
}

bool LayoutRematerialization::backwardRematerialization() {
  bool changed = false;
  // Go through each ConvertLayoutOp.
  SmallVector<ConvertLayoutOp> convertOps;
  funcOp.walk(
      [&](ConvertLayoutOp convertOp) { convertOps.push_back(convertOp); });
  for (ConvertLayoutOp convertOp : convertOps) {
    backwardRematerialization(convertOp);
    if (!opToDelete.contains(convertOp)) {
      // If the conversion didn't get removed, consider it for reuse in future
      // backward slices.
      addRematValue(convertOp.getSrc(), convertOp.getType().getEncoding(),
                    convertOp.getResult());
    } else {
      changed = true;
    }
  }
  return changed;
}

void LayoutRematerialization::hoistConvertOnTopOfExtOrBroadcast() {
  // Go through each ConvertLayoutOp.
  SmallVector<ConvertLayoutOp> convertOps;
  funcOp.walk(
      [&](ConvertLayoutOp convertOp) { convertOps.push_back(convertOp); });
  for (ConvertLayoutOp convertOp : convertOps) {
    hoistConvertOnTopOfExtOrBroadcast(convertOp);
    if (!opToDelete.contains(convertOp)) {
      // If the conversion didn't get removed, consider it for reuse in future
      // backward slices.
      addRematValue(convertOp.getSrc(), convertOp.getType().getEncoding(),
                    convertOp.getResult());
    }
  }
}

void LayoutRematerialization::hoistConvertIntoConditionals() {
  // Go through each ConvertLayoutOp.
  SmallVector<ConvertLayoutOp> convertOps;
  funcOp.walk(
      [&](ConvertLayoutOp convertOp) { convertOps.push_back(convertOp); });
  for (ConvertLayoutOp convertOp : convertOps) {
    hoistConvertIntoConditionals(convertOp);
    if (!opToDelete.contains(convertOp)) {
      // If the conversion didn't get removed, consider it for reuse in future
      // backward slices.
      addRematValue(convertOp.getSrc(), convertOp.getType().getEncoding(),
                    convertOp.getResult());
    }
  }
}

static bool isExpensiveMathOp(Operation *op) {
  // These operations are either multiple instructions or have throughput
  // lower than 16 according to the arithmetic instructions table in:
  // https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#arithmetic-instructions
  return isa<arith::DivFOp, math::ErfcOp, math::SinhOp, math::CoshOp,
             math::TanhOp, math::AsinhOp, math::AcoshOp, math::AtanhOp,
             math::CtPopOp, math::CountLeadingZerosOp,
             math::CountTrailingZerosOp, math::ExpOp, math::Exp2Op,
             math::ExpM1Op, math::LogOp, math::Log2Op, math::Log10Op,
             math::Log1pOp, math::SinOp, math::CosOp, math::TanOp, math::AsinOp,
             math::AcosOp, math::AtanOp, math::Atan2Op, math::PowFOp,
             math::SqrtOp, math::RsqrtOp, math::ErfOp, math::CbrtOp>(op);
}

static int64_t getByteCount(Value result, int64_t minElementCount = 0,
                            int64_t minBitWidth = 0) {
  int64_t elementCount = 0;
  int64_t dtypeBitWidth = 0;
  if (auto tensorTy = dyn_cast<RankedTensorType>(result.getType())) {
    elementCount = tensorTy.getNumElements();
    auto elemType = tensorTy.getElementType();
    if (elemType.isIntOrFloat()) {
      dtypeBitWidth = elemType.getIntOrFloatBitWidth();
    }
  }
  if (elementCount < minElementCount) {
    elementCount = minElementCount;
  }
  if (dtypeBitWidth < minBitWidth) {
    dtypeBitWidth = minBitWidth;
  }
  return (elementCount * dtypeBitWidth) >> 3;
}

void LayoutRematerialization::backwardRematerialization(
    ConvertLayoutOp convertOp) {
  if (isExplicitLayoutConversion(convertOp))
    return;
  // DotOperand is hoisted by hoistDotOperand
  RankedTensorType targetType = convertOp.getType();
  if (isa<DotOperandEncodingAttr>(targetType.getEncoding()))
    return;
  Value oldV = convertOp.getSrc();
  LDBG("check backward remat with source " << oldV << " encoding "
                                           << targetType.getEncoding());
  // Check to see if there are existing remat'ed values for the pair of oldValue
  // and encoding. Make sure it dominates the current conversion.
  Value newV = getRematValue(oldV, targetType.getEncoding());
  if (newV && domInfo.properlyDominates(newV, convertOp)) {
    // Replace it with the remat'ed value.
    convertOp.replaceAllUsesWith(newV);
    opToDelete.insert(convertOp);
    LDBG("found remat'ed value" << newV);
    return;
  }

  // 1. Take a backward slice of all rematerializable tensor dependencies. Small
  // access-preserving vector loads may be duplicated (Phase 3), but only when
  // this convert is a final layout boundary; otherwise the duplication would
  // merely move the boundary, so the chain is left for the downstream convert.
  bool allowDuplicableLoads = enableDuplicableLoadRemat &&
                              !convertResultReachesAnotherConvert(convertOp);
  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  LogicalResult result = getRematerializableSlice(
      convertOp.getSrcMutable(), targetType.getEncoding(), slice, layout,
      /*stopPropagation=*/nullptr, kMaxRematSliceSize, allowDuplicableLoads);
  if (result.failed()) {
    LDBG("  getRematerializableSlice failed");
    return;
  }

  // 2. Determine whether rematerialisation is beneficial.

  // Identify all operations in the slice
  SetVector<Operation *> sliceOps;
  for (Value v : slice) {
    if (Operation *op = v.getDefiningOp()) {
      sliceOps.insert(op);
    }
  }

  // Compute single-use operations
  DenseMap<Operation *, bool> isSingleUse;
  std::function<bool(Operation *)> isOpSingleUse;
  isOpSingleUse = [&](Operation *op) -> bool {
    // lookup in memoization array:
    auto it = isSingleUse.find(op);
    if (it != isSingleUse.end()) {
      return it->second;
    }

    bool singleUse = true;

    for (Value result : op->getResults()) {
      for (Operation *user : result.getUsers()) {
        if (user == convertOp) {
          continue;
        }
        if (sliceOps.contains(user)) {
          if (!isOpSingleUse(user)) {
            singleUse = false;
            break;
          }
        } else {
          singleUse = false;
          break;
        }
      }
      if (!singleUse) {
        break;
      }
    }

    // insert into memoization array:
    isSingleUse[op] = singleUse;
    return singleUse;
  };

  // Share the fixed conversion estimate with layout conflict resolution.
  int64_t convertLayoutCost = getConvertUnitCost(convertOp.getSrc());
  int64_t rematerialisationCost = 0;

  // Evaluate single-use status for every operation in slice
  for (Operation *op : sliceOps) {
    auto dialect = op->getDialect();
    if (isOpSingleUse(op)) {
      // when we rematerialise, this operation does not get duplicated
      // so it does not contribute to our cost model:
      continue;
    } else if (isa<arith::ConstantOp>(op)) {
      // special-case: arith.constant has zero cost
      continue;
    } else if (isa<LoadOp>(op) || isa<LocalLoadOp>(op)) {
      // optimistically assume L1-cached:
      for (Value result : op->getResults()) {
        rematerialisationCost += kCachedLoadCostPerByte * getByteCount(result);
      }
    } else if (isa<arith::ArithDialect, math::MathDialect>(dialect)) {
      // this is an arithmetic operation; we distinguish between cheap
      // operations (such as floating point add/mul which can be fused
      // as halves of a single-cycle FMA instruction) and expensive
      // operations which use the special function unit and/or involve
      // multiple instructions.
      int64_t multiplier = isExpensiveMathOp(op) ? kExpensiveMathCostPerByte
                                                 : kCheapMathCostPerByte;
      for (Value result : op->getResults()) {
        rematerialisationCost += multiplier * getByteCount(result);
      }
    } else if (isa<ReduceOp>(op)) {
      // Reduce op introduce much cost.
      auto reduceOp = dyn_cast<ReduceOp>(op);
      ReduceOpHelper helper(reduceOp);
      if (!helper.isAssociative()) {
        // We shouldn't rematerize a no associative reduce op if it has multiple
        // use chain.
        LDBG("  skipped rematerialization due to non-associative reduce in the "
             "slice");
        return;
      }
      rematerialisationCost += helper.getIntraWarpSizeWithUniqueData();
      rematerialisationCost +=
          kInterWarpReduceCost * helper.getInterWarpSizeWithUniqueData();
    }
  }

  LLVM_DEBUG({
    DBGS() << "  convert layout cost: " << convertLayoutCost << "\n";
    DBGS() << "  rematerialisation cost: " << rematerialisationCost << "\n";
  });

  if (rematerialisationCost > convertLayoutCost) {
    LDBG("  skipped rematerialization due to higher cost");
    return;
  }

  LLVM_DEBUG({
    DBGS() << "  remat convert op " << convertOp << '\n';
    for (Value v : slice)
      DBGS() << "    " << v << '\n';
  });

  // 3. Rewrite the slice.
  rewriteSlice(slice, layout, convertOp);
}

// -----------------------------------------------------------------------------
// Phase 3: store-layout rematerialization
// -----------------------------------------------------------------------------
//
// A global writeback whose value comes from a convert_layout forces a
// conversion right before the write, e.g. the matmul writeback
//
//   %acc  = tt.dot ...                 : tensor<...x#mma>
//   %cvt  = ttg.convert_layout %acc    : #mma -> #blocked   (round-trips smem)
//   tt.store %ptr, %cvt, %mask         : #blocked
//
// Backward remat cannot remove it because the source (the dot accumulator) is a
// frozen anchor. Instead we rematerialize the cheap address/mask chains in the
// value's layout and write the value as-is:
//
//   %ptr2  = <addr chain in #mma>
//   %mask2 = <mask chain in #mma>
//   tt.store %ptr2, %acc, %mask2       : #mma
//
// The same applies to a tt.atomic_rmw with unused result (e.g. a split-k
// epilogue). Only attempted when the target layout preserves the memory access
// pattern and the address/mask chains are pure index/mask math (no loads,
// reductions, anchors or block arguments).

// A global writeback shares the (ptr, value, mask?) operand layout between
// tt.store and tt.atomic_rmw, and requires all its tensor operands to use one
// encoding. An atomic qualifies only when its result is unused, so changing
// the result encoding has no consumers to disturb.
static bool isGlobalWritebackOp(Operation *op) {
  if (isa<StoreOp>(op))
    return true;
  if (auto atomicOp = dyn_cast<AtomicRMWOp>(op))
    return atomicOp.getResult().use_empty();
  return false;
}

// True if the atomic lowers to vector (.v2/.v4/.v8) instructions, i.e. an fadd
// on f16/bf16/f32 on sm90+ (see AtomicRMWOpConversion::supportsVectorized).
// Such an atomic loses width like a store when its per-thread contiguity
// narrows; any other atomic is element-granular. The target is parsed here
// rather than via getNVIDIAComputeCapability, which asserts on non-CUDA
// modules.
static bool lowersToVectorAtomic(AtomicRMWOp atomicOp) {
  if (atomicOp.getAtomicRmwOp() != RMWOp::FADD)
    return false;
  Type elementType = getElementTypeOrSelf(atomicOp.getVal().getType());
  if (!elementType.isF16() && !elementType.isBF16() && !elementType.isF32())
    return false;
  auto moduleOp = atomicOp->getParentOfType<ModuleOp>();
  auto target = moduleOp ? moduleOp->getAttrOfType<StringAttr>(AttrTargetName)
                         : StringAttr();
  if (!target)
    return false;
  StringRef ref = target.strref();
  unsigned capability = 0;
  return ref.consume_front("cuda:") && !ref.getAsInteger(10, capability) &&
         capability >= 90;
}

bool LayoutRematerialization::rematerializeWritebackLayout(
    Operation *writebackOp) {
  // The written value must be produced by a convert_layout, otherwise there is
  // no writeback conversion to eliminate.
  OpOperand &ptrOperand = writebackOp->getOpOperand(0);
  OpOperand &valueOperand = writebackOp->getOpOperand(1);
  auto valueConvert = valueOperand.get().getDefiningOp<ConvertLayoutOp>();
  if (!valueConvert || isExplicitLayoutConversion(valueConvert))
    return false;
  // The conversion must feed this writeback exclusively; otherwise it stays
  // live for its other users and we gain nothing.
  if (!hasSingleUse(valueConvert.getResult()))
    return false;

  auto ptrType = dyn_cast<RankedTensorType>(ptrOperand.get().getType());
  auto valueType = dyn_cast<RankedTensorType>(valueOperand.get().getType());
  auto targetType = dyn_cast<RankedTensorType>(valueConvert.getSrc().getType());
  if (!ptrType || !valueType || !targetType)
    return false;
  Attribute targetEncoding = targetType.getEncoding();
  if (!targetEncoding || targetEncoding == valueType.getEncoding())
    return false;

  // Only target tensor-core (MMA) value layouts. These are the layouts whose
  // conversion is expensive (it round-trips through shared memory) and that
  // the earlier blocked-to-blocked phases intentionally leave untouched.
  if (!isa<MmaEncodingTrait>(targetEncoding))
    return false;
  // Trading per-thread store width for the removed convert only pays off on a
  // hot path: a writeback inside a loop (the convert serializes every
  // iteration) or an element-granular atomic. One-shot epilogues must keep the
  // store's contiguity, else the decoalesced write costs more.
  auto atomicOp = dyn_cast<AtomicRMWOp>(writebackOp);
  bool allowNarrowerContiguity =
      (atomicOp && !lowersToVectorAtomic(atomicOp)) ||
      writebackOp->getParentOfType<scf::ForOp>() ||
      writebackOp->getParentOfType<scf::WhileOp>();
  if (!preservesWritebackMemoryAccess(ptrType, valueType, targetEncoding,
                                      allowNarrowerContiguity))
    return false;

  // A contiguous (coalesced) store moves consecutive addresses across a warp
  // even at sizePerThread=1, so the contiguity comparison above understates its
  // bandwidth; retagging it onto the fragmented MMA layout breaks that warp
  // coalescing. Only pays off with no coalescing to lose (a scatter store, or
  // an atomic). Guards a fully-coalesced persistent-matmul C store the loop
  // exemption above would otherwise admit.
  if (!isa<AtomicRMWOp>(writebackOp) && axisInfoAnalysis &&
      !isOrderIndifferentAccess(axisInfoAnalysis, ptrOperand.get()))
    return false;

  // The address (and optional mask) chains must be cheaply rematerializable in
  // the value's layout. Requiring pure index/mask math guarantees that moving
  // the writeback into the value's layout does not duplicate loads/reductions
  // or disturb a layout anchor.
  auto collectWritebackOperandSlice =
      [&](OpOperand &operand, SetVector<Value> &slice,
          DenseMap<Value, Attribute> &layout) -> bool {
    if (!isa<RankedTensorType>(operand.get().getType()))
      return true; // Scalar operand: nothing to rematerialize.
    if (failed(getRematerializableSlice(operand, targetEncoding, slice, layout,
                                        /*stopPropagation=*/nullptr,
                                        kMaxRematSliceSize)))
      return false;
    for (Value v : slice) {
      if (isa<BlockArgument>(v))
        return false;
      Operation *def = v.getDefiningOp();
      if (!def || !isMemoryEffectFree(def) || def->getNumRegions() != 0 ||
          isLayoutAnchor(def) ||
          isa<LoadOp, LocalLoadOp, ReduceOp, ConvertLayoutOp>(def))
        return false;
    }
    return true;
  };

  // The writeback operands are [ptr, value, mask?]; the mask is optional.
  OpOperand *maskOperand = writebackOp->getNumOperands() > 2
                               ? &writebackOp->getOpOperand(2)
                               : nullptr;

  SetVector<Value> ptrSlice, maskSlice;
  DenseMap<Value, Attribute> ptrLayout, maskLayout;
  if (!collectWritebackOperandSlice(ptrOperand, ptrSlice, ptrLayout))
    return false;
  if (maskOperand &&
      !collectWritebackOperandSlice(*maskOperand, maskSlice, maskLayout))
    return false;

  // Outside loops, reject rematerializing a writeback address/mask chain when
  // it would duplicate shared expensive integer div/rem coordinate arithmetic
  // that must remain alive for other users (e.g. conv2d spatial index math
  // shared with the input-loop load). Replacing a single-use chain in place is
  // still admitted.
  bool writebackInLoop =
      writebackOp->getParentOfType<scf::ForOp>() != nullptr ||
      writebackOp->getParentOfType<scf::WhileOp>() != nullptr;
  if (!writebackInLoop) {
    SetVector<Operation *> sliceOps;
    for (Value v : ptrSlice)
      if (Operation *def = v.getDefiningOp())
        sliceOps.insert(def);
    for (Value v : maskSlice)
      if (Operation *def = v.getDefiningOp())
        sliceOps.insert(def);
    DenseMap<Operation *, bool> isSingleUseMemo;
    std::function<bool(Operation *)> isSliceExclusive =
        [&](Operation *op) -> bool {
      if (auto it = isSingleUseMemo.find(op); it != isSingleUseMemo.end())
        return it->second;
      bool exclusive = true;
      for (Value res : op->getResults()) {
        for (Operation *user : res.getUsers()) {
          if (user == writebackOp)
            continue;
          if (!sliceOps.contains(user) || !isSliceExclusive(user)) {
            exclusive = false;
            break;
          }
        }
        if (!exclusive)
          break;
      }
      isSingleUseMemo[op] = exclusive;
      return exclusive;
    };
    for (Operation *op : sliceOps) {
      if (isa<arith::DivSIOp, arith::DivUIOp, arith::RemSIOp, arith::RemUIOp>(
              op) &&
          !isSliceExclusive(op))
        return false;
    }
  }

  // All checks passed: commit. Insert a temporary convert on each address/mask
  // operand, then reuse the existing slice-rewrite machinery to push the
  // conversion up into the (cheap) producer chain and drop it.
  OpBuilder builder(writebackOp);
  auto rematerializeOperand = [&](OpOperand &operand, SetVector<Value> &slice,
                                  DenseMap<Value, Attribute> &layout) {
    if (slice.empty())
      return;
    auto operandType = cast<RankedTensorType>(operand.get().getType());
    auto newType = operandType.cloneWithEncoding(targetEncoding);
    auto tmpConvert = ConvertLayoutOp::create(builder, writebackOp->getLoc(),
                                              newType, operand.get());
    operand.set(tmpConvert.getResult());
    rewriteSlice(slice, layout, tmpConvert);
  };
  rematerializeOperand(ptrOperand, ptrSlice, ptrLayout);
  if (maskOperand)
    rematerializeOperand(*maskOperand, maskSlice, maskLayout);

  // The value can now be written directly in its own layout. An atomic's
  // (unused) result must follow the value encoding.
  valueOperand.set(valueConvert.getSrc());
  if (auto atomicOp = dyn_cast<AtomicRMWOp>(writebackOp))
    atomicOp.getResult().setType(targetType);
  if (valueConvert.getResult().use_empty())
    opToDelete.insert(valueConvert);
  return true;
}

bool LayoutRematerialization::rematerializeStoreLayout() {
  bool changed = false;
  SmallVector<Operation *> writebacks;
  funcOp.walk([&](Operation *op) {
    if (isGlobalWritebackOp(op))
      writebacks.push_back(op);
  });
  for (Operation *op : writebacks)
    changed |= rematerializeWritebackLayout(op);
  return changed;
}

void LayoutRematerialization::hoistConvertDotOperand() {
  // Go through each ConvertLayoutOp.
  SmallVector<ConvertLayoutOp> convertOps;
  funcOp.walk(
      [&](ConvertLayoutOp convertOp) { convertOps.push_back(convertOp); });
  for (ConvertLayoutOp convertOp : convertOps) {
    hoistConvertDotOperand(convertOp);
    if (!opToDelete.contains(convertOp)) {
      // If the conversion didn't get removed, consider it for reuse in future
      // backward slices.
      addRematValue(convertOp.getSrc(), convertOp.getType().getEncoding(),
                    convertOp.getResult());
    }
  }
}

void LayoutRematerialization::hoistConvertDotOperand(
    ConvertLayoutOp convertOp) {
  if (isExplicitLayoutConversion(convertOp))
    return;
  auto targetType = convertOp.getType();
  // The pass is targeted to MMA dot operands

  auto canBePipelined = [&](ConvertLayoutOp convertOp) {
    // FIXME: Check that the parent is a for loop
    auto parent = convertOp->getParentOp();
    if (!parent)
      return false;

    // Find all the dot-like ops in the for loop that have a dot operand
    // encoding on the lhs and check if any of them post-dominates the load +
    // cvt
    SmallVector<Operation *> dotLikeOps;
    parent->walk([&](Operation *op) {
      if (!isa<mlir::triton::DotOpInterface>(op))
        return;
      auto opType = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      if (!opType)
        return;
      auto dotEnc = dyn_cast<DotOperandEncodingAttr>(opType.getEncoding());
      if (!dotEnc)
        return;
      if (isa<MmaEncodingTrait>(dotEnc.getParent()))
        dotLikeOps.push_back(op);
    });
    if (dotLikeOps.empty())
      return false;
    return llvm::any_of(dotLikeOps, [&](Operation *dot) {
      return postDomInfo.postDominates(dot, convertOp);
    });
  };

  // We move convert #dot_operand next to their loads. This is done
  // so that it's then easy to pipeline these loads
  if (!canBePipelined(convertOp))
    return;

  // We hoist over any operation that can be done without data movement between
  // threads We do views and elementwise pure ops for now
  auto noDataMovement = [](Operation *op) {
    if (isExplicitLayoutConversion(op))
      return false;
    return (op->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(op)) ||
           isa<BroadcastOp, Fp4ToFpOp, ConvertLayoutOp, UpcastFpOpInterface>(
               op) ||
           isView(op);
  };
  // Stop the slice as soon as we find an operation that cannot be done without
  // data movement between threads
  auto stop = std::not_fn(noDataMovement);

  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  // Set-up the conversion "cache"
  LogicalResult result = getConvertBackwardSlice(
      convertOp.getSrcMutable(), targetType.getEncoding(), slice, layout, stop);
  if (result.failed())
    return;

  IRMapping mapping;
  OpBuilder builder(convertOp.getContext());
  SetVector<Value> innerSlice;
  for (Value v : slice) {
    if (!v.getDefiningOp()) {
      LLVM_DEBUG(
          { DBGS() << "  Block arguments not supported. Got " << v << "\n"; });
      return;
    }

    // We expect the leaves of the slice to be Load, DescriptorLoad or
    // arith::Constant This could be generalised if necessary
    if (!isa<LoadOp, DescriptorLoadOp>(v.getDefiningOp())) {
      auto op = v.getDefiningOp();
      if (isa<arith::ConstantOp>(op) || noDataMovement(op)) {
        innerSlice.insert(v);
        continue;
      } else {
        LLVM_DEBUG({
          DBGS() << "  Leaves must be Load, DescriptorLoad or Constant. Got "
                 << v << "\n";
        });
        return;
      }
    }
    Operation *loadOp = v.getDefiningOp();
    builder.setInsertionPointAfter(loadOp);
    auto type = dyn_cast<RankedTensorType>(loadOp->getResult(0).getType());
    if (!type)
      continue;
    auto newType = type.cloneWithEncoding(layout[loadOp->getResult(0)]);
    auto newConvertOp = ConvertLayoutOp::create(builder, convertOp.getLoc(),
                                                newType, loadOp->getResult(0));
    mapping.map(loadOp->getResult(0), newConvertOp.getResult());
  }

  if (innerSlice.empty()) {
    return;
  }

  LLVM_DEBUG({
    DBGS() << "  Hoisting " << convertOp << '\n';
    for (Value v : innerSlice)
      DBGS() << "    " << v << '\n';
  });

  rewriteSlice(innerSlice, layout, convertOp, mapping);
}

// For convert left we try to hoist them above type extension to reduce the cost
// of the convert.
void LayoutRematerialization::hoistConvertOnTopOfExtOrBroadcast(
    ConvertLayoutOp convertOp) {
  if (isExplicitLayoutConversion(convertOp))
    return;
  // DotOperand is hoisted by hoistDotOperand
  RankedTensorType targetType = convertOp.getType();
  if (isa<DotOperandEncodingAttr>(targetType.getEncoding()))
    return;

  auto isExtOrBroadcastOp = [](Operation *op) {
    if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::ExtFOp, BroadcastOp,
            ExpandDimsOp>(op)) {
      return true;
    }
    if (auto fpToFpOp = dyn_cast<FpToFpOp>(op)) {
      auto srcType = cast<RankedTensorType>(fpToFpOp.getOperand().getType());
      return getElementBitWidth(srcType) <
             getElementBitWidth(cast<RankedTensorType>(fpToFpOp.getType()));
    }
    return false;
  };
  // 1. Take a backward slice of all the tensor dependencies.
  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  LogicalResult result = getRematerializableSlice(
      convertOp.getSrcMutable(), targetType.getEncoding(), slice, layout,
      isExtOrBroadcastOp, kMaxRematSliceSize);
  if (result.failed())
    return;

  Operation *extOrBroadcastOp = nullptr;
  unsigned sliceSize = slice.size();
  for (unsigned i = 0; i < sliceSize; i++) {
    Value v = slice[i];
    Operation *op = v.getDefiningOp();
    if (!op || !isExtOrBroadcastOp(op))
      continue;

    Attribute srcEncoding = inferSrcEncoding(op, layout[v]);
    if (!srcEncoding)
      return;

    // If we can rematerialize the rest of the ext slice we can ignore this ext
    // as it won't need a convert. getRematerializableSlice commits to the
    // existing slice/layout only when the whole attempt succeeds.
    if (succeeded(getRematerializableSlice(
            op->getOpOperand(0), srcEncoding, slice, layout,
            /*stopPropagation=*/nullptr, kMaxRematSliceSize)))
      continue;

    // Only apply it if there is a single ext op otherwise we would have to
    // duplicate the convert.
    if (extOrBroadcastOp != nullptr)
      return;
    extOrBroadcastOp = op;
  }

  if (extOrBroadcastOp == nullptr)
    return;
  Attribute dstEncoding = layout[extOrBroadcastOp->getResult(0)];
  Attribute srcEncoding = inferSrcEncoding(extOrBroadcastOp, dstEncoding);
  if (!srcEncoding)
    return;
  // Move the convert before the ext op and rewrite the slice.
  OpBuilder builder(extOrBroadcastOp);
  auto tensorType =
      cast<RankedTensorType>(extOrBroadcastOp->getOperand(0).getType());
  auto newType = tensorType.cloneWithEncoding(srcEncoding);
  auto newConvertOp = ConvertLayoutOp::create(
      builder, convertOp.getLoc(), newType, extOrBroadcastOp->getOperand(0));
  Operation *newExtOrBroadcast = builder.clone(*extOrBroadcastOp);
  newExtOrBroadcast->setOperand(0, newConvertOp.getResult());
  auto oldExtOrBroadcastType =
      cast<RankedTensorType>(extOrBroadcastOp->getResult(0).getType());
  Type newExtOrBroadcastType =
      oldExtOrBroadcastType.cloneWithEncoding(dstEncoding);
  newExtOrBroadcast->getResult(0).setType(newExtOrBroadcastType);
  IRMapping mapping;
  mapping.map(extOrBroadcastOp->getResult(0), newExtOrBroadcast->getResult(0));
  slice.remove(extOrBroadcastOp->getResult(0));
  // 3. Rewrite the slice.
  rewriteSlice(slice, layout, convertOp, mapping);
}

void LayoutRematerialization::hoistConvertIntoConditionals(
    ConvertLayoutOp convertOp) {
  if (isExplicitLayoutConversion(convertOp))
    return;
  // Take the backward slice of tensor dependencies rooted at the conversion,
  // stopping at conditionals. This subslice is used to initialize the analysis.
  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  auto isIfOp = [](Operation *op) { return isa<scf::IfOp>(op); };
  if (failed(getRematerializableSlice(convertOp.getSrcMutable(),
                                      convertOp.getType().getEncoding(), slice,
                                      layout, isIfOp, kMaxRematSliceSize)))
    return;

  // These are the conditional edges above which conversions should be hoisted.
  // The value represents the `scf.if` op result and the operand represents the
  // edge into one of the branches.
  SmallVector<std::pair<Value, OpOperand *>> hoistAbove;

  // The list of `scf.if` op results in the slice that are not rematerializable.
  // Hoisting is terminated at these values.
  SmallVector<OpResult> terminals;

  // This loop recurses through the subslices of the backwards dependencies, so
  // re-query the size of `slice`.
  for (unsigned i = 0; i != slice.size(); ++i) {
    Value v = slice[i];
    auto ifOp = v.getDefiningOp<scf::IfOp>();
    if (!ifOp)
      continue;

    Attribute rootLayout = layout.at(v);
    unsigned resIdx = cast<OpResult>(v).getResultNumber();

    // Take the backward slice along each branch.
    auto thenYield =
        cast<scf::YieldOp>(ifOp.getThenRegion().front().getTerminator());
    auto elseYield =
        cast<scf::YieldOp>(ifOp.getElseRegion().front().getTerminator());

    OpOperand &thenRes = thenYield.getResultsMutable()[resIdx];
    OpOperand &elseRes = elseYield.getResultsMutable()[resIdx];

    auto newSlice = slice;
    auto newLayout = layout;

    LogicalResult thenResult = getRematerializableSlice(
        thenRes, rootLayout, newSlice, newLayout, isIfOp, kMaxRematSliceSize);
    LogicalResult elseResult = getRematerializableSlice(
        elseRes, rootLayout, newSlice, newLayout, isIfOp, kMaxRematSliceSize);

    // If propagation across both edges of this conditional succeeded, then we
    // don't need to hoist across it. Merge into the current slice.
    if (succeeded(thenResult) && succeeded(elseResult)) {
      slice = std::move(newSlice);
      layout = std::move(newLayout);
      continue;
    }

    // If propagation across both edges failed, then this conditional
    // terminates backwards rematerialization.
    if (failed(thenResult) && failed(elseResult)) {
      terminals.push_back(cast<OpResult>(v));
      continue;
    }

    // Only hoist into conditionals inside loops. The assumption is that an if
    // inside a loop executes fewer than the total number of loop iterations,
    // making this hoist profitable.
    if (!isa<scf::ForOp>(ifOp->getParentOp())) {
      terminals.push_back(cast<OpResult>(v));
      continue;
    }

    slice = std::move(newSlice);
    layout = std::move(newLayout);

    // The layout conversion can be rematerialized along one edge but not the
    // other. We can hoist the conversion into the other branch. Push this
    // into the subslice list for analysis.
    if (succeeded(thenResult)) {
      hoistAbove.emplace_back(v, &elseRes);
    } else {
      hoistAbove.emplace_back(v, &thenRes);
    }
  }

  // Exit early if there is nothing to do.
  if (hoistAbove.empty())
    return;

  // Rematerialize failed hoists right before the condtional, and hoist those
  // that succeeded into the branch and then rewrite the slice.
  IRMapping mapping;
  auto hoistRemat = [&](OpBuilder &b, Value v, Attribute encoding) {
    auto tensorType = cast<RankedTensorType>(v.getType());
    auto newType = tensorType.cloneWithEncoding(encoding);
    Value newCvt = ConvertLayoutOp::create(b, convertOp.getLoc(), newType, v);

    mapping.map(v, newCvt);
    slice.remove(v);
  };
  for (Value v : terminals) {
    OpBuilder b(v.getContext());
    b.setInsertionPointAfter(v.getDefiningOp());
    hoistRemat(b, v, layout.at(v));
  }
  for (auto [result, edge] : hoistAbove) {
    OpBuilder b(edge->getOwner());
    hoistRemat(b, edge->get(), layout.at(result));
  }
  rewriteSlice(slice, layout, convertOp, mapping);
}

bool backwardRematerialization(ModuleOp module, bool duplicableLoadRemat) {
  bool changed = false;
  // The duplicable-load gate consults real address contiguity. Values created
  // by earlier rewrites are simply absent from the analysis and resolve
  // conservatively.
  std::optional<ModuleAxisInfoAnalysis> axisInfoAnalysis;
  if (duplicableLoadRemat || hasMusaTarget(module))
    axisInfoAnalysis.emplace(module);
  ModuleAxisInfoAnalysis *axisInfo =
      axisInfoAnalysis ? &*axisInfoAnalysis : nullptr;
  module.walk([&](FuncOp funcOp) {
    LayoutRematerialization layoutRemat(funcOp, duplicableLoadRemat, axisInfo,
                                        /*storeLayoutRemat=*/false,
                                        /*enableEnhance=*/duplicableLoadRemat);
    changed |= layoutRemat.backwardRematerialization();
    layoutRemat.cleanup();
  });
  return changed;
}

// Phase 3 driver: rematerialize writeback address/mask chains in the written
// value's layout to drop writeback conversions (see
// rematerializeWritebackLayout).
bool rematerializeStoreLayout(ModuleOp module) {
  bool changed = false;
  // Writeback rematerialization consults the store's real address contiguity to
  // keep coalesced (non-scatter) stores on their own layout; see
  // rematerializeWritebackLayout.
  ModuleAxisInfoAnalysis axisInfoAnalysis(module);
  module.walk([&](FuncOp funcOp) {
    LayoutRematerialization layoutRemat(funcOp, /*duplicableLoadRemat=*/false,
                                        &axisInfoAnalysis,
                                        /*storeLayoutRemat=*/true,
                                        /*enableEnhance=*/true);
    changed |= layoutRemat.rematerializeStoreLayout();
    layoutRemat.cleanup();
  });
  return changed;
}

#ifdef __TLE__
// Preserve the MThreads TLE adapter's established contract: once LowerSqmma
// has selected a native MUSASqmmaEncodingAttr accumulator, retarget the final
// store operands to that encoding and remove the accumulator writeback
// conversion. This remains gated by the existing TLE module attribute and is
// independent of the opt-in phased RLC switch.
bool retargetTleSqmmaStores(ModuleOp module) {
  bool changed = false;
  SmallVector<StoreOp> stores;
  module.walk([&](StoreOp store) { stores.push_back(store); });
  for (StoreOp store : stores) {
    if (!store || !store->getBlock())
      continue;
    if (getTleExplicitMemoryEncoding(store))
      continue;
    auto valueConvert = store.getValue().getDefiningOp<ConvertLayoutOp>();
    if (!valueConvert)
      continue;
    if (isTleExplicitConvertLayoutOp(valueConvert))
      continue;
    auto targetTy = dyn_cast<RankedTensorType>(valueConvert.getSrc().getType());
    if (!targetTy || !targetTy.getEncoding())
      continue;
    if (!isa<MUSASqmmaEncodingAttr>(targetTy.getEncoding()))
      continue;

    auto ptrTy = dyn_cast<RankedTensorType>(store.getPtr().getType());
    if (!ptrTy || ptrTy.getShape() != targetTy.getShape())
      continue;
    OpBuilder builder(store);
    auto nativePtrTy = ptrTy.cloneWithEncoding(targetTy.getEncoding());
    Value nativePtr = ConvertLayoutOp::create(builder, store.getLoc(),
                                              nativePtrTy, store.getPtr());
    store.getPtrMutable().assign(nativePtr);
    store.getValueMutable().assign(valueConvert.getSrc());
    if (Value oldMask = store.getMask()) {
      auto maskTy = cast<RankedTensorType>(oldMask.getType());
      auto nativeMaskTy = maskTy.cloneWithEncoding(targetTy.getEncoding());
      Value nativeMask = ConvertLayoutOp::create(builder, store.getLoc(),
                                                 nativeMaskTy, oldMask);
      store.getMaskMutable().assign(nativeMask);
    }
    if (valueConvert->use_empty())
      valueConvert.erase();
    changed = true;
  }

  return changed;
}
#endif

void hoistConvert(ModuleOp module, bool enableEnhance) {
  SmallVector<ConvertLayoutOp> convertOps;
  module.walk([enableEnhance](FuncOp funcOp) {
    LayoutRematerialization layoutRemat(funcOp, /*duplicableLoadRemat=*/false,
                                        /*axisInfo=*/nullptr,
                                        /*storeLayoutRemat=*/false,
                                        enableEnhance);
    layoutRemat.hoistConvertOnTopOfExtOrBroadcast();
    layoutRemat.cleanup();

    layoutRemat = LayoutRematerialization(
        funcOp, /*duplicableLoadRemat=*/false, /*axisInfo=*/nullptr,
        /*storeLayoutRemat=*/false, enableEnhance);
    layoutRemat.hoistConvertIntoConditionals();
    layoutRemat.cleanup();

    layoutRemat = LayoutRematerialization(
        funcOp, /*duplicableLoadRemat=*/false, /*axisInfo=*/nullptr,
        /*storeLayoutRemat=*/false, enableEnhance);
    layoutRemat.hoistConvertDotOperand();
    layoutRemat.cleanup();
  });
}

// Row packing may move row bits between register slots, but must not change
// the ordered column bits or the lane/warp ownership of reduction columns.
// Check the actual shape-dependent maps, including broadcasts and replication.
static bool preservesReductionColumnMapping(RankedTensorType type,
                                            Attribute replacement) {
  if (type.getRank() != 2)
    return false;
  auto before = toLinearLayout(type);
  auto after = toLinearLayout(type.cloneWithEncoding(replacement));
  if (!before.isSurjective() || !after.isSurjective() ||
      before.getOutDims() != after.getOutDims())
    return false;
  for (auto [dim, bases] : before.getBases()) {
    auto it = after.getBases().find(dim);
    if (it == after.getBases().end())
      return false;
    bool registerDim = dim.getValue() == "register";
    auto columns = [&](const auto &vectors, SmallVectorImpl<int32_t> &result) {
      for (const auto &v : vectors) {
        if (v.size() != 2 || (v[0] && v[1]))
          return false;
        // Only row-only register bits may move. Keep zero lane/warp slots:
        // dropping them would hide a change in the reduction participants.
        if (!registerDim || v[1])
          result.push_back(v[1]);
      }
      return true;
    };
    SmallVector<int32_t> oldColumns, newColumns;
    if (!columns(bases, oldColumns) || !columns(it->second, newColumns) ||
        oldColumns != newColumns)
      return false;
  }
  return before.getBases().size() == after.getBases().size();
}

// Follow only pointer-preserving operations. Unknown provenance must not be
// mistaken for a new allocation; different arguments are still allowed to
// alias.
static Value getWritebackPointerRoot(Value ptr) {
  for (unsigned depth = 0; depth < 64; ++depth) {
    if (isa<BlockArgument>(ptr))
      return ptr;
    Operation *op = ptr.getDefiningOp();
    if (!op ||
        !isa<AddPtrOp, SplatOp, BroadcastOp, ExpandDimsOp, BitcastOp>(op))
      return {};
    ptr = op->getOperand(0);
  }
  return {};
}

// Reject statically shared pointer roots before changing thread ownership.
// This is a conservative structural guard, not a runtime no-alias proof for
// distinct function arguments. No disjointness attribute is inferred from it.
static bool hasDistinctWritebackRoots(ArrayRef<LoadOp> loads,
                                      ArrayRef<StoreOp> stores) {
  llvm::SmallDenseSet<Value, 4> outputs;
  for (StoreOp store : stores) {
    Value root = getWritebackPointerRoot(store.getPtr());
    if (!root || !outputs.insert(root).second)
      return false;
  }
  for (LoadOp load : loads) {
    Value root = getWritebackPointerRoot(load.getPtr());
    if (!root || outputs.contains(root))
      return false;
  }
  return true;
}

// A single varying axis lets us compare the load and store predicate groups
// without extrapolating an AxisInfo fact across a tile boundary.
static std::optional<unsigned> getSingleVaryingAxis(RankedTensorType type) {
  if (!type || !type.hasStaticShape() ||
      !isa<BlockedEncodingAttr>(type.getEncoding()))
    return std::nullopt;
  std::optional<unsigned> axis;
  for (auto [dim, extent] : llvm::enumerate(type.getShape())) {
    if (extent == 1)
      continue;
    if (axis || extent < 2)
      return std::nullopt;
    axis = dim;
  }
  return axis;
}

// Limit the alternative to straight-line pointwise kernels. In particular,
// do not change which threads execute a loop, reduction or explicit layout.
static bool collectPointwiseWritebacks(FuncOp func,
                                       SmallVectorImpl<LoadOp> &loads,
                                       SmallVectorImpl<StoreOp> &stores) {
  if (!llvm::hasSingleElement(func.getBody()))
    return false;
  for (Operation &op : func.getBody().front()) {
    if (auto load = dyn_cast<LoadOp>(op)) {
      if (!stores.empty() || load.getIsVolatile() || !load.getMask())
        return false;
      loads.push_back(load);
    } else if (auto store = dyn_cast<StoreOp>(op)) {
      if (!store.getMask() || stores.size() == 2)
        return false;
      stores.push_back(store);
    } else if (!isa<triton::ReturnOp>(op) &&
               (op.getNumRegions() != 0 || !isMemoryEffectFree(&op) ||
                isExplicitLayoutConversion(&op) ||
                !(isRegionFreeElementwise(&op) ||
                  isa<arith::ConstantOp, SplatOp, MakeRangeOp, ExpandDimsOp,
                      ConvertLayoutOp, GetProgramIdOp, GetNumProgramsOp>(op))))
      return false;
  }
  return loads.size() >= 2 && stores.size() == 2;
}

// Compare address and mask computations in different layouts. Layout-only
// conversions preserve coordinates. Only inspect the pure index operations in
// these slices and require identical scalar SSA inputs.
static bool samePointwiseIndex(Value a, Value b, unsigned depth = 12) {
  auto strip = [](Value v) {
    while (auto cvt = v.getDefiningOp<ConvertLayoutOp>())
      v = cvt.getSrc();
    return v;
  };
  a = strip(a);
  b = strip(b);
  if (a == b)
    return true;
  if (!depth)
    return false;
  auto aType = dyn_cast<RankedTensorType>(a.getType());
  auto bType = dyn_cast<RankedTensorType>(b.getType());
  Operation *lhs = a.getDefiningOp(), *rhs = b.getDefiningOp();
  if (!aType || !bType || aType.getShape() != bType.getShape() ||
      aType.getElementType() != bType.getElementType() || !lhs || !rhs ||
      lhs->getName() != rhs->getName() ||
      lhs->getNumOperands() != rhs->getNumOperands())
    return false;
  if (auto c = dyn_cast<arith::ConstantOp>(lhs)) {
    auto first = dyn_cast<DenseElementsAttr>(c.getValue());
    auto second =
        dyn_cast<DenseElementsAttr>(cast<arith::ConstantOp>(rhs).getValue());
    return first && second && first.reshape(second.getType()) == second;
  }
  if (!isa<SplatOp, MakeRangeOp, ExpandDimsOp, arith::AddIOp, arith::MulIOp,
           arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::CmpIOp,
           arith::AndIOp>(lhs) ||
      lhs->getAttrDictionary() != rhs->getAttrDictionary())
    return false;
  for (auto [x, y] : llvm::zip(lhs->getOperands(), rhs->getOperands()))
    if (!samePointwiseIndex(x, y, depth - 1))
      return false;
  return true;
}

// Require a unique address per logical coordinate. A scalar tile origin
// plus a unit-step range, multiplied by a positive fixed stride, cannot
// collide inside the tile when its maximum byte span fits in the offset.
static bool hasInjectiveWritebackOffset(Value offset, unsigned axis,
                                        RankedTensorType type) {
  auto mul = offset.getDefiningOp<arith::MulIOp>();
  if (!mul || !type.getElementType().isIntOrFloat())
    return false;
  auto strideOp = mul.getRhs().getDefiningOp<arith::ConstantOp>();
  auto strideAttr = strideOp
                        ? dyn_cast<DenseIntElementsAttr>(strideOp.getValue())
                        : DenseIntElementsAttr();
  if (!strideAttr || !strideAttr.isSplat())
    return false;
  APInt factor = strideAttr.getSplatValue<APInt>();
  auto extent = type.getDimSize(axis);
  unsigned bytes = llvm::divideCeil(type.getElementTypeBitWidth(), 8);
  if (!factor.isStrictlyPositive() ||
      factor.getLimitedValue() > INT64_MAX / bytes / extent ||
      factor.getBitWidth() != 64)
    return false;

  Value coord = mul.getLhs();
  // Strip dimensions of extent one, retaining the varying range.
  while (auto expand = coord.getDefiningOp<ExpandDimsOp>())
    coord = expand.getSrc();
  auto add = coord.getDefiningOp<arith::AddIOp>();
  if (!add || !add.getLhs().getDefiningOp<SplatOp>())
    return false;
  Value range = add.getRhs();
  if (auto ext = range.getDefiningOp<arith::ExtSIOp>())
    range = ext.getIn();
  auto iota = range.getDefiningOp<MakeRangeOp>();
  return iota && int64_t(iota.getEnd()) - iota.getStart() == extent;
}

// Consume one of two terminal conversions. Reuse the actual load mask and
// coordinate expression so the producer cone and its memory accesses stay in
// their original encoding. The remaining store still uses its own encoding.
static bool retagFirstPointwiseWriteback(ModuleOp module, FuncOp func) {
  SmallVector<LoadOp> loads;
  SmallVector<StoreOp> stores;
  if (!collectPointwiseWritebacks(func, loads, stores) ||
      !hasDistinctWritebackRoots(loads, stores))
    return false;

  StoreOp first = stores[0], second = stores[1];
  auto cvt = first.getValue().getDefiningOp<ConvertLayoutOp>();
  auto peer = second.getValue().getDefiningOp<ConvertLayoutOp>();
  if (!cvt || !peer || !cvt.getResult().hasOneUse() ||
      !peer.getResult().hasOneUse() || cvt == peer)
    return false;
  auto source = dyn_cast<RankedTensorType>(cvt.getSrc().getType());
  auto dest = dyn_cast<RankedTensorType>(cvt.getType());
  std::optional<unsigned> axis = getSingleVaryingAxis(source);
  if (!axis || !dest || !getSingleVaryingAxis(dest) ||
      source.getEncoding() != getTensorEncoding(peer.getSrc()) ||
      dest.getEncoding() != getTensorEncoding(peer.getResult()) ||
      !cvtNeedsSharedMemory(source, dest))
    return false;
  unsigned group = getContigPerThread(source)[*axis];
  if (group <= getContigPerThread(dest)[*axis] ||
      !toLinearLayout(source).isInjective() ||
      !toLinearLayout(dest).isInjective())
    return false;

  auto ptr = first.getPtr().getDefiningOp<AddPtrOp>();
  auto peerPtr = second.getPtr().getDefiningOp<AddPtrOp>();
  auto base = ptr ? ptr.getPtr().getDefiningOp<SplatOp>() : SplatOp();
  if (!base || !peerPtr || ptr.getOffset() != peerPtr.getOffset() ||
      !hasInjectiveWritebackOffset(ptr.getOffset(), *axis, source) ||
      first.getMask() != second.getMask())
    return false;

  ModuleAxisInfoAnalysis axisInfo(module);
  AxisInfo *storeInfo = axisInfo.getAxisInfo(first.getPtr());
  if (!storeInfo || storeInfo->getContiguity(*axis) != 1)
    return false;

  Value offset, mask;
  for (LoadOp load : loads) {
    auto loadType = dyn_cast<RankedTensorType>(load.getType());
    if (!loadType || loadType.getShape() != source.getShape() ||
        loadType.getEncoding() != source.getEncoding() ||
        !samePointwiseIndex(first.getMask(), load.getMask()) ||
        axisInfo.getMaskAlignment(load.getMask()) < group)
      return false;
    auto loadPtr = load.getPtr().getDefiningOp<AddPtrOp>();
    if (loadPtr && samePointwiseIndex(ptr.getOffset(), loadPtr.getOffset())) {
      offset = loadPtr.getOffset();
      mask = load.getMask();
    }
  }
  if (!offset)
    return false;

  // Different pointer arguments may share storage. Keep CTA-wide ordering
  // from the reads to the first store and from the first store to its peer.
  OpBuilder b(first);
  auto ptrType = cast<RankedTensorType>(first.getPtr().getType());
  auto newPtrType = ptrType.cloneWithEncoding(source.getEncoding());
  Value splat = SplatOp::create(b, base.getLoc(), newPtrType, base.getSrc());
  Value address = AddPtrOp::create(b, ptr.getLoc(), newPtrType, splat, offset);
  auto before = BarrierOp::create(b, first.getLoc(), AddrSpace::GlobalRead);
  before->setAttr(kSingleWritebackMarker, b.getUnitAttr());
  first.getPtrMutable().assign(address);
  first.getValueMutable().assign(cvt.getSrc());
  first.getMaskMutable().assign(mask);
  cvt.erase();
  b.setInsertionPointAfter(first);
  BarrierOp::create(b, first.getLoc(), AddrSpace::GlobalWrite);
  return true;
}

// Retag a closed two-output reduction and its writeback together to group rows
// per thread. Keep the column layout and warp decomposition unchanged; reject
// mixed or explicit TLE layouts.
static bool packReductionWritebackRows(FuncOp funcOp) {
  auto module = funcOp->getParentOfType<ModuleOp>();
  auto ctas = module->getAttrOfType<IntegerAttr>("ttg.num-ctas");
  if (!isMusaArch31Target(module) || !ctas || ctas.getInt() != 1 ||
      !funcOp.getResultTypes().empty() ||
      llvm::any_of(funcOp.getArgumentTypes(),
                   [](Type t) { return isa<RankedTensorType>(t); }))
    return false;
  SmallVector<StoreOp> stores;
  SmallVector<LoadOp> loads;
  SmallVector<ReduceOp> reductions;
  SmallVector<scf::ForOp> loops;
  bool closed = true;
  funcOp.walk([&](Operation *op) {
    if (auto store = dyn_cast<StoreOp>(op))
      stores.push_back(store);
    else if (auto load = dyn_cast<LoadOp>(op))
      loads.push_back(load);
    else if (auto reduce = dyn_cast<ReduceOp>(op))
      reductions.push_back(reduce);
    else if (auto loop = dyn_cast<scf::ForOp>(op))
      loops.push_back(loop);
    else if (!isa<FuncOp, scf::YieldOp, ReduceReturnOp, ReturnOp, MakeRangeOp,
                  SplatOp, ExpandDimsOp, BroadcastOp, AddPtrOp, GetProgramIdOp,
                  arith::ConstantOp>(op) &&
             !(op->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(op) &&
               op->getNumRegions() == 0))
      closed = false;
    if (isa<arith::SIToFPOp, arith::UIToFPOp>(op))
      closed = false;
#ifdef __TLE__
    for (unsigned i = 0; i < op->getNumResults(); ++i)
      if (getTleExplicitResultEncoding(op, i))
        closed = false;
#endif
  });
  if (!closed || stores.size() != 2 || loads.size() != 1 ||
      reductions.size() != 1 || loops.size() != 1)
    return false;
  auto loop = loops.front();
  auto reduce = reductions.front();
  auto loadType = dyn_cast<RankedTensorType>(loads.front().getType());
  if (loop->getNumResults() != 2 || reduce.getAxis() != 1 ||
      reduce->getNumResults() != 2 || reduce->getNumOperands() != 2 ||
      reduce->getParentOfType<scf::ForOp>() != loop ||
      loads.front()->getParentOfType<scf::ForOp>() != loop ||
      loads.front().getIsVolatile() || !loadType)
    return false;
  auto parent = dyn_cast<BlockedEncodingAttr>(loadType.getEncoding());
  if (!parent || parent.getOrder() != ArrayRef<unsigned>({1, 0}))
    return false;
  Type elementType = loadType.getElementType();
  bool fp32 = elementType.isF32() &&
              loadType.getShape() == ArrayRef<int64_t>({32, 128}) &&
              parent.getSizePerThread() == ArrayRef<unsigned>({1, 4}) &&
              parent.getThreadsPerWarp() == ArrayRef<unsigned>({1, 32}) &&
              (parent.getWarpsPerCTA() == ArrayRef<unsigned>({16, 1}) ||
               parent.getWarpsPerCTA() == ArrayRef<unsigned>({8, 1}));
  bool fp16 = elementType.isF16() &&
              loadType.getShape() == ArrayRef<int64_t>({16, 256}) &&
              parent.getSizePerThread() == ArrayRef<unsigned>({1, 8}) &&
              parent.getThreadsPerWarp() == ArrayRef<unsigned>({1, 32}) &&
              parent.getWarpsPerCTA() == ArrayRef<unsigned>({4, 1});
  bool bf16 = elementType.isBF16() &&
              loadType.getShape() == ArrayRef<int64_t>({32, 128}) &&
              parent.getSizePerThread() == ArrayRef<unsigned>({1, 8}) &&
              parent.getThreadsPerWarp() == ArrayRef<unsigned>({2, 16}) &&
              parent.getWarpsPerCTA() == ArrayRef<unsigned>({8, 1});
  // For a reduction spanning multiple warps, require complete groups of row
  // owners. The closed-use, mask and alignment checks below also apply.
  auto tile = loadType.getShape();
  auto perThread = parent.getSizePerThread();
  auto lanes = parent.getThreadsPerWarp();
  auto warps = parent.getWarpsPerCTA();
  bool fp32CrossWarp =
      elementType.isF32() && tile.size() == 2 && perThread.size() == 2 &&
      lanes.size() == 2 && warps.size() == 2 && perThread[0] == 1 &&
      lanes[0] == 1 && lanes[1] == 32 && warps[1] > 1 && warps[0] >= warps[1] &&
      // Require an integral number of complete packed row ownership groups.
      // This bound is not an occupancy or memory-transaction cost model.
      tile[0] >= 4 * int64_t(warps[0]) * warps[1] &&
      tile[0] % (4 * int64_t(warps[0]) * warps[1]) == 0 &&
      tile[1] >= int64_t(lanes[1]) * warps[1] * perThread[1];
  // For narrow inputs, retain the warp decomposition while grouping rows.
  // Require complete groups and the widening/truncation chain checked below.
  bool fp16CrossWarp = elementType.isF16() && tile.size() == 2 &&
                       perThread.size() == 2 && lanes.size() == 2 &&
                       warps.size() == 2 && perThread[0] == 1 &&
                       lanes[0] == 1 && lanes[1] == 32 && warps[1] > 1 &&
                       tile[0] >= 2 * int64_t(warps[0]) * warps[1] &&
                       tile[0] % (2 * int64_t(warps[0]) * warps[1]) == 0 &&
                       tile[1] >= int64_t(lanes[1]) * warps[1] * perThread[1];
  if (!fp32 && !fp16 && !bf16 && !fp32CrossWarp && !fp16CrossWarp)
    return false;
  auto valueType = dyn_cast<RankedTensorType>(reduce.getSrcs()[0].getType());
  auto indexType = dyn_cast<RankedTensorType>(reduce.getSrcs()[1].getType());
  if (!valueType || !valueType.getElementType().isF32() ||
      valueType.getShape() != loadType.getShape() ||
      valueType.getEncoding() != parent || !indexType ||
      !indexType.getElementType().isInteger(32) ||
      indexType.getShape() != loadType.getShape() ||
      indexType.getEncoding() != parent)
    return false;
  // Narrow inputs must retain their exact widening/reduction/truncation chain.
  // Retarget both casts together with the value and index writeback region.
  if (!fp32 && !fp32CrossWarp) {
    auto ext = reduce.getSrcs()[0].getDefiningOp<arith::ExtFOp>();
    if (!ext || ext.getIn() != loads.front().getResult())
      return false;
  }
  bool hasValue = false, hasIndex = false;
  for (StoreOp store : stores) {
    auto type = dyn_cast<RankedTensorType>(store.getValue().getType());
    if (!type)
      return false;
    auto slice = dyn_cast<SliceEncodingAttr>(type.getEncoding());
    if (store->getParentOfType<scf::ForOp>() ||
        type.getShape() != ArrayRef<int64_t>({loadType.getShape()[0]}) ||
        !slice || slice.getDim() != 1 || slice.getParent() != parent)
      return false;
    if (fp32 || fp32CrossWarp) {
      if (store.getValue().getDefiningOp() != loop.getOperation())
        return false;
      hasValue |= type.getElementType().isF32();
      hasIndex |= type.getElementType().isInteger(32);
    } else if (type.getElementType() == elementType) {
      auto trunc = store.getValue().getDefiningOp<arith::TruncFOp>();
      if (!trunc || trunc.getIn() != loop.getResult(0))
        return false;
      hasValue = true;
    } else if (type.getElementType().isInteger(32) &&
               store.getValue() == loop.getResult(1)) {
      hasIndex = true;
    } else {
      return false;
    }
  }
  if (!hasValue || !hasIndex)
    return false;
  if (!hasDistinctWritebackRoots(loads, stores))
    return false;
  ModuleAxisInfoAnalysis axisInfo(module);
  // Allow eight logical rows with four-element-aligned stores. MUSA StoreOp
  // lowering caps FP32 vectors at 128 bits and also considers contiguity and
  // mask alignment.
  // Cross-warp row groups contain a multiple of 8 * warps[0] rows:
  // warps[1] is a power of two greater than one. The common store guard
  // below rejects unaligned pack8 candidates without changing their layout.
  bool packEightRows = fp32CrossWarp;
  const unsigned rowsPerThread =
      packEightRows   ? 8
      : fp16CrossWarp ? 2
      : (fp32CrossWarp || fp16 ||
         (fp32 && parent.getWarpsPerCTA() == ArrayRef<unsigned>({8, 1})))
          ? 4
          : 2;
  const unsigned columnsPerThread = parent.getSizePerThread()[1];
  // Keep the original warp decomposition; only the per-thread row grouping
  // may change. Reduction combiners can be sensitive to ordering and NaNs.
  SmallVector<unsigned> packedWarps(parent.getWarpsPerCTA().begin(),
                                    parent.getWarpsPerCTA().end());
  auto packed = BlockedEncodingAttr::get(
      funcOp.getContext(), {rowsPerThread, columnsPerThread},
      parent.getThreadsPerWarp(), packedWarps, parent.getOrder(),
      parent.getCGALayout());
  if (!preservesReductionColumnMapping(loadType, packed))
    return false;
  auto newType = [&](RankedTensorType type) -> RankedTensorType {
    Attribute encoding = type.getEncoding();
    if (encoding == parent)
      return type.cloneWithEncoding(packed);
    if (auto slice = dyn_cast<SliceEncodingAttr>(encoding);
        slice && slice.getParent() == parent)
      return type.cloneWithEncoding(
          SliceEncodingAttr::get(funcOp.getContext(), slice.getDim(), packed));
    return {};
  };
  SmallVector<std::pair<Value, RankedTensorType>> values;
  funcOp.walk([&](Operation *op) {
    auto collect = [&](Value value) {
      if (auto type = dyn_cast<RankedTensorType>(value.getType())) {
        auto replacement = newType(type);
        if (!replacement)
          closed = false;
        else
          values.emplace_back(value, replacement);
      }
    };
    for (Value result : op->getResults())
      collect(result);
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (BlockArgument arg : block.getArguments())
          collect(arg);
    if (auto constant = dyn_cast<arith::ConstantOp>(op);
        constant && isa<RankedTensorType>(constant.getType()) &&
        !isa<DenseElementsAttr>(constant.getValue()))
      closed = false;
  });
  if (!closed)
    return false;
  const unsigned requiredStoreAlignment = packEightRows ? 4 : rowsPerThread;
  for (StoreOp store : stores)
    if (axisInfo.getAlignment(store.getPtr()) < requiredStoreAlignment ||
        (store.getMask() &&
         axisInfo.getMaskAlignment(store.getMask()) < requiredStoreAlignment))
      return false;
  if (axisInfo.getContiguity(loads.front().getPtr()) < columnsPerThread)
    return false;
  for (auto [value, type] : values) {
    if (auto constant = value.getDefiningOp<arith::ConstantOp>())
      constant.setValueAttr(
          cast<DenseElementsAttr>(constant.getValue()).reshape(type));
    value.setType(type);
  }
  return true;
}

static DenseSet<Operation *> collectWritebackAddressDefs(FuncOp func) {
  SmallVector<Value> pending;
  func.walk([&](StoreOp store) {
    if (!isBlockedOrBlockedSliceEncoding(getTensorEncoding(store.getPtr())))
      return;
    pending.push_back(store.getPtr());
    if (Value mask = store.getMask())
      pending.push_back(mask);
  });
  DenseSet<Operation *> defs;
  while (!pending.empty()) {
    Operation *def = pending.pop_back_val().getDefiningOp();
    if (!def || def->getNumRegions() || !isMemoryEffectFree(def) ||
        isExplicitLayoutConversion(def) || !defs.insert(def).second)
      continue;
    pending.append(def->operand_begin(), def->operand_end());
  }
  return defs;
}

struct SingleTileDivision {
  Operation *op;
  Value width;
  int64_t maxWidth;
};

static SmallVector<SingleTileDivision> findSingleTileDivisions(FuncOp func) {
  SmallVector<SingleTileDivision> divisions;
  func.walk([&](Operation *op) {
    auto signedDiv = dyn_cast<arith::DivSIOp>(op);
    auto ceilDiv = dyn_cast<arith::CeilDivSIOp>(op);
    if ((!signedDiv && !ceilDiv) || !op->getResult(0).getType().isInteger(32))
      return;
    auto tile = getConstantIntValue(getAsOpFoldResult(op->getOperand(1)));
    if (!tile || *tile <= 1)
      return;
    Value numerator = op->getOperand(0);
    if (ceilDiv) {
      divisions.push_back({op, numerator, *tile});
      return;
    }
    // Triton also emits the expanded form of ceiling division. Its add
    // must stay within the signed type before the identity holds.
    auto add = numerator.getDefiningOp<arith::AddIOp>();
    if (!add)
      return;
    int64_t bias = *tile - 1;
    int64_t maxWidth = std::min(*tile, int64_t{INT32_MAX} - bias);
    if (getConstantIntValue(getAsOpFoldResult(add.getRhs())) == bias)
      divisions.push_back({op, add.getLhs(), maxWidth});
    else if (getConstantIntValue(getAsOpFoldResult(add.getLhs())) == bias)
      divisions.push_back({op, add.getRhs(), maxWidth});
  });
  return divisions;
}

// Find tile counts for scalar launch parameters that feed store addresses or
// masks.
static SmallVector<SingleTileDivision> findWritebackTileCounts(FuncOp func) {
  auto divisions = findSingleTileDivisions(func);
  if (divisions.empty() || !triton::isKernel(func))
    return {};
  auto defs = collectWritebackAddressDefs(func);
  llvm::erase_if(divisions, [&](const SingleTileDivision &division) {
    auto arg = dyn_cast<BlockArgument>(division.width);
    return !arg || arg.getOwner() != &func.getBody().front() ||
           !llvm::any_of(
               division.op->getResult(0).getUses(), [&](OpOperand &use) {
                 return use.getOperandNumber() == 1 &&
                        defs.contains(use.getOwner()) &&
                        isa<arith::DivSIOp, arith::RemSIOp>(use.getOwner());
               });
  });
  return divisions;
}

static Value buildSingleTilePredicate(OpBuilder &b, Location loc, Value width,
                                      int64_t maxWidth) {
  Value one = arith::ConstantIntOp::create(b, loc, 1, 32);
  Value upper = arith::ConstantIntOp::create(b, loc, maxWidth, 32);
  Value above =
      arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sge, width, one);
  Value below =
      arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sle, width, upper);
  return arith::AndIOp::create(b, loc, above, below);
}

static void versionWritebackCoordinateArithmetic(FuncOp func) {
  auto candidates = findWritebackTileCounts(func);
  if (candidates.size() != 1)
    return;
  auto &division = candidates.front();
  Operation *count = division.op;
  if (count->getBlock() != &func.getBody().front())
    return;
  Operation *first = nullptr;
  Value dividend;
  SmallVector<Operation *> users;
  bool hasQuotient = false, hasRemainder = false;
  for (OpOperand &use : count->getResult(0).getUses()) {
    Operation *op = use.getOwner();
    if (use.getOperandNumber() != 1 || op->getBlock() != count->getBlock() ||
        !isa<arith::DivSIOp, arith::RemSIOp>(op) ||
        (dividend && dividend != op->getOperand(0)))
      return;
    dividend = op->getOperand(0);
    if (!first || op->isBeforeInBlock(first))
      first = op;
    users.push_back(op);
    hasQuotient |= isa<arith::DivSIOp>(op);
    hasRemainder |= isa<arith::RemSIOp>(op);
  }
  if (!hasQuotient || !hasRemainder)
    return;
  OpBuilder b(first);
  auto loc = first->getLoc();
  Value cond =
      buildSingleTilePredicate(b, loc, division.width, division.maxWidth);
  auto branch =
      scf::IfOp::create(b, loc, TypeRange{b.getI32Type(), b.getI32Type()}, cond,
                        /*withElseRegion=*/true);
  b.setInsertionPointToStart(&branch.getThenRegion().front());
  Value zero = arith::ConstantIntOp::create(b, loc, 0, 32);
  scf::YieldOp::create(b, loc, ValueRange{dividend, zero});
  b.setInsertionPointToStart(&branch.getElseRegion().front());
  Value slowCount = b.clone(*count)->getResult(0);
  Value quotient = arith::DivSIOp::create(b, loc, dividend, slowCount);
  Value remainder = arith::RemSIOp::create(b, loc, dividend, slowCount);
  scf::YieldOp::create(b, loc, ValueRange{quotient, remainder});
  for (Operation *op : users) {
    op->getResult(0).replaceAllUsesWith(
        branch.getResult(isa<arith::DivSIOp>(op) ? 0 : 1));
    op->erase();
  }
  count->erase();
}

// A bound from llvm.assume applies only where the assume executes first.
static void foldProvenSingleTileCounts(FuncOp func, bool writebackOnly) {
  auto divisions = findSingleTileDivisions(func);
  if (divisions.empty())
    return;
  DenseSet<Operation *> writebackDefs;
  if (writebackOnly) {
    writebackDefs = collectWritebackAddressDefs(func);
    llvm::erase_if(divisions, [&](const SingleTileDivision &division) {
      return !writebackDefs.contains(division.op);
    });
    if (divisions.empty())
      return;
  }

  auto solver = createDataFlowSolver();
  solver->load<dataflow::IntegerRangeAnalysis>();
  if (failed(solver->initializeAndRun(func)))
    return;

  struct AssumedRange {
    Operation *assume;
    ConstantIntRanges bounds;
  };
  DenseMap<Value, SmallVector<AssumedRange>> assumedRanges;
  func.walk([&](LLVM::AssumeOp assume) {
    SmallVector<Value> pending{assume.getCond()};
    DenseSet<Value> visited;
    while (!pending.empty()) {
      Value cond = pending.pop_back_val();
      if (!visited.insert(cond).second)
        continue;
      if (auto conjunction = cond.getDefiningOp<arith::AndIOp>()) {
        pending.append({conjunction.getLhs(), conjunction.getRhs()});
        continue;
      }
      auto cmp = cond.getDefiningOp<arith::CmpIOp>();
      if (!cmp || !cmp.getLhs().getType().isInteger(32))
        continue;
      auto lhs = getConstantIntValue(getAsOpFoldResult(cmp.getLhs()));
      auto rhs = getConstantIntValue(getAsOpFoldResult(cmp.getRhs()));
      if (lhs.has_value() == rhs.has_value())
        continue;
      Value value = lhs ? cmp.getRhs() : cmp.getLhs();
      if (auto bounds = getBoundFromCmpOp(cmp, value))
        assumedRanges[value].push_back({assume, *bounds});
    }
  });

  DominanceInfo dominance(func);
  SmallVector<Operation *> folded;
  for (const SingleTileDivision &division : divisions) {
    auto bounds = ConstantIntRanges::maxRange(32);
    auto *lattice =
        solver->lookupState<dataflow::IntegerValueRangeLattice>(division.width);
    if (lattice && !lattice->getValue().isUninitialized())
      bounds = lattice->getValue().getValue();
    if (auto it = assumedRanges.find(division.width); it != assumedRanges.end())
      for (const AssumedRange &fact : it->second)
        if (dominance.properlyDominates(fact.assume, division.op))
          bounds = bounds.intersection(fact.bounds);
    int64_t min = bounds.smin().getSExtValue();
    int64_t max = bounds.smax().getSExtValue();
    if (min >= 1 && min <= max && max <= division.maxWidth)
      folded.push_back(division.op);
  }
  // Fold the coordinate users as well, so AxisInfo sees the original
  // program id or a constant zero instead of a division or remainder by one.
  llvm::SetVector<Operation *> coordinateUsers;
  for (Operation *division : folded) {
    if (writebackOnly) {
      for (OpOperand &use : division->getResult(0).getUses()) {
        Operation *user = use.getOwner();
        if (use.getOperandNumber() == 1 && writebackDefs.contains(user) &&
            isa<arith::DivSIOp, arith::RemSIOp>(user))
          coordinateUsers.insert(user);
      }
    }
    OpBuilder b(division);
    Value one = arith::ConstantIntOp::create(b, division->getLoc(), 1, 32);
    division->getResult(0).replaceAllUsesWith(one);
    division->erase();
  }
  if (!coordinateUsers.empty()) {
    OperationFolder folder(func.getContext());
    for (Operation *user : coordinateUsers)
      (void)folder.tryToFold(user);
  }
}

// Express a contiguous register group's address once, ahead of store lowering.
// For each iota element, keep the group base and add its register-local offset.
static void factorContiguousStoreAddresses(ModuleOp module) {
  if (!isMusaArch31Target(module))
    return;

  std::optional<ModuleAxisInfoAnalysis> analysis;
  module.walk([&](StoreOp store) {
    auto addr = store.getPtr().getDefiningOp<AddPtrOp>();
    if (!addr || !addr.getPtr().getDefiningOp<SplatOp>())
      return;
    auto type = dyn_cast<RankedTensorType>(addr.getType());
    if (!type || type.getRank() != 1 ||
        !isBlockedOrBlockedSliceEncoding(type.getEncoding()) ||
        cast<PointerType>(type.getElementType()).getAddressSpace() != 1)
      return;

    // Split the iota before widening it. Splitting the final sum obscures
    // the common base. Restrict the sum to the target's pointer index width.
    auto add = addr.getOffset().getDefiningOp<arith::AddIOp>();
    if (!add || !getElementTypeOrSelf(add.getType()).isInteger(64))
      return;
    Value origin = add.getLhs(), varying = add.getRhs();
    if (!origin.getDefiningOp<SplatOp>())
      std::swap(origin, varying);
    auto ext = varying.getDefiningOp<arith::ExtSIOp>();
    auto range = ext ? ext.getIn().getDefiningOp<MakeRangeOp>() : MakeRangeOp();
    if (!origin.getDefiningOp<SplatOp>() || !range || range.getStart() != 0 ||
        range.getEnd() > INT32_MAX)
      return;

    unsigned group = getTotalElemsPerThread(type);
    if (group < 2 || !llvm::isPowerOf2_32(group) || group > range.getEnd() ||
        toLinearEncoding(type).getContigPerThread()[0] < group)
      return;
    if (!analysis)
      analysis.emplace(module);
    auto *facts = analysis->getAxisInfo(store.getPtr());
    if (!facts || facts->getContiguity(0) < group)
      return;
    unsigned bits = triton::getPointeeBitWidth(type);
    if (!bits)
      return;
    unsigned vec =
        std::min(128u / bits, analysis->getContiguity(store.getPtr()));
    if (store.getMask())
      vec = std::min(vec, analysis->getMaskAlignment(store.getMask()));
    if (vec <= 1 || vec >= group)
      return;

    OpBuilder b(addr);
    Location loc = addr.getLoc();
    auto maskBits = [&](int32_t mask) {
      auto attr =
          DenseElementsAttr::get(range.getType(), b.getI32IntegerAttr(mask));
      Value c = arith::ConstantOp::create(b, loc, attr);
      return arith::AndIOp::create(b, loc, range, c).getResult();
    };
    Value high = maskBits(-static_cast<int32_t>(group));
    Value low = maskBits(static_cast<int32_t>(group - 1));
    Value wide = arith::ExtSIOp::create(b, loc, varying.getType(), high);
    Value start = arith::AddIOp::create(b, loc, origin, wide);
    Value base = AddPtrOp::create(b, loc, type, addr.getPtr(), start);
    auto ptr = AddPtrOp::create(b, loc, type, base, low);
    // Both expressions denote the same pointer for every logical element.
    // Preserve the proved vector width across the factored pointer arithmetic.
    ptr->setAttr(kTtContiguityAttrName,
                 b.getI64IntegerAttr(facts->getContiguity(0)));
    ptr->setAttr(kTtDivisibilityAttrName,
                 b.getI64IntegerAttr(facts->getDivisibility(0)));
    store.getPtrMutable().assign(ptr);
  });
}

} // namespace

class TritonGPURemoveLayoutConversionsPass
    : public impl::TritonGPURemoveLayoutConversionsBase<
          TritonGPURemoveLayoutConversionsPass> {
public:
  using impl::TritonGPURemoveLayoutConversionsBase<
      TritonGPURemoveLayoutConversionsPass>::
      TritonGPURemoveLayoutConversionsBase;
  // Cleanup convert ops.
  LogicalResult cleanupConvertOps(ModuleOp m) {
    MLIRContext *context = &getContext();
    RewritePatternSet cleanUpPatterns(context);
    ConvertLayoutOp::getCanonicalizationPatterns(cleanUpPatterns, context);
    if (failed(applyPatternsGreedily(m, std::move(cleanUpPatterns))))
      return failure();

    LLVM_DEBUG({
      DBGS() << "Module after canonicalizing:\n";
      m.dump();
    });
    return success();
  }

  void runOnOperation() override {
    ModuleOp m = getOperation();
    if (!enableRlcEnhance) {
      if (failed(runRlc(m, /*enhance=*/false)))
        signalPassFailure();
      return;
    }
    if (trySingleWriteback(m)) {
      factorContiguousStoreAddresses(m);
      return;
    }
    OwningOpRef<ModuleOp> preSnapshot(cast<ModuleOp>(m->clone()));
    if (failed(runRlc(m, /*enhance=*/true))) {
      signalPassFailure();
      return;
    }
    struct ConvertStats {
      int64_t count = 0;
      int64_t totalBytes = 0;
      int64_t maxBytes = 0;
    };
    // Measure effective converts after accounting for single-use StoreOp and
    // unused-result AtomicRMWOp pointer bridges whose ptr/value/mask all
    // convert from the same source encoding (directly or through a single-use
    // unary elementwise op such as arith.extf); MUSA SelectEncodingsPass folds
    // the entire memory op back to that source encoding, canceling all
    // participating converts to zero.
    auto measureEffectiveConverts = [](ModuleOp mod) {
      DenseSet<Operation *> foldedBySelectEncodings;
      auto checkPointerBridgeSink = [&](Operation *memOp, Value ptr,
                                        Value value, Value mask) {
        if (memOp->hasAttr(kTleMemoryEncodingAttrName) ||
            memOp->hasAttr(kTleResultEncodingAttrName))
          return;
        auto ptrCvt = ptr.getDefiningOp<ConvertLayoutOp>();
        if (!ptrCvt || ptrCvt->hasAttr(kTleExplicitEncodingAttrName) ||
            !ptrCvt.getResult().hasOneUse())
          return;
        auto srcPtrTy = dyn_cast<RankedTensorType>(ptrCvt.getSrc().getType());
        auto dstPtrTy = dyn_cast<RankedTensorType>(ptrCvt.getType());
        if (!srcPtrTy || !dstPtrTy ||
            !isa<PointerType>(srcPtrTy.getElementType()) ||
            !isa<PointerType>(dstPtrTy.getElementType()))
          return;
        Attribute srcEnc = srcPtrTy.getEncoding();
        Attribute dstEnc = dstPtrTy.getEncoding();
        SmallVector<Operation *, 3> group = {ptrCvt};
        auto checkOperand = [&](Value v) -> bool {
          if (!v)
            return true;
          auto ty = dyn_cast<RankedTensorType>(v.getType());
          if (!ty)
            return true;
          if (ty.getEncoding() == srcEnc)
            return true;
          if (ty.getEncoding() != dstEnc)
            return false;
          if (Operation *def = v.getDefiningOp();
              def &&
              (def->hasTrait<OpTrait::ConstantLike>() || isa<SplatOp>(def)))
            return true;
          Value cur = v;
          if (Operation *def = cur.getDefiningOp();
              def && !isa<ConvertLayoutOp>(def) && def->getNumOperands() == 1 &&
              def->getNumResults() == 1 &&
              def->hasTrait<OpTrait::Elementwise>() &&
              isMemoryEffectFree(def) && cur.hasOneUse()) {
            cur = def->getOperand(0);
          }
          auto cvt = cur.getDefiningOp<ConvertLayoutOp>();
          if (!cvt || cvt->hasAttr(kTleExplicitEncodingAttrName) ||
              !cvt.getResult().hasOneUse())
            return false;
          auto cSrcTy = dyn_cast<RankedTensorType>(cvt.getSrc().getType());
          auto cDstTy = dyn_cast<RankedTensorType>(cvt.getType());
          if (!cSrcTy || !cDstTy || cSrcTy.getEncoding() != srcEnc ||
              cDstTy.getEncoding() != dstEnc)
            return false;
          group.push_back(cvt);
          return true;
        };
        if (checkOperand(value) && checkOperand(mask)) {
          for (Operation *op : group)
            foldedBySelectEncodings.insert(op);
        }
      };
      mod.walk([&](StoreOp store) {
        checkPointerBridgeSink(store, store.getPtr(), store.getValue(),
                               store.getMask());
      });
      mod.walk([&](AtomicRMWOp atomic) {
        if (!atomic.getResult().use_empty())
          return;
        checkPointerBridgeSink(atomic, atomic.getPtr(), atomic.getVal(),
                               atomic.getMask());
      });

      ConvertStats stats;
      mod.walk([&](ConvertLayoutOp cvt) {
        if (foldedBySelectEncodings.contains(cvt))
          return;
        ++stats.count;
        if (auto ty = dyn_cast<RankedTensorType>(cvt.getType())) {
          Type elemTy = ty.getElementType();
          int64_t elemBytes =
              elemTy.isIntOrFloat()
                  ? std::max<int64_t>(1,
                                      (elemTy.getIntOrFloatBitWidth() + 7) / 8)
                  : 8;
          int64_t bytes = ty.getNumElements() * elemBytes;
          stats.totalBytes += bytes;
          stats.maxBytes = std::max(stats.maxBytes, bytes);
        }
      });
      return stats;
    };

    auto restoreModule = [](ModuleOp dst, ModuleOp src) {
      dst.getBodyRegion().takeBody(src.getBodyRegion());
      dst->setAttrs(src->getAttrDictionary());
    };

    ConvertStats inputStats = measureEffectiveConverts(*preSnapshot);
    ConvertStats enhancedStats = measureEffectiveConverts(m);
    if (enhancedStats.count > 0) {
      // Keep an unmodified clone of the pass input to enforce strict
      // self-monotonicity: an invocation of RemoveLayoutConversions must never
      // emit more effective converts than its own input IR.
      OwningOpRef<ModuleOp> originalInput(
          cast<ModuleOp>((*preSnapshot)->clone()));
      bool baselineSucceeded =
          succeeded(runRlc(*preSnapshot, /*enhance=*/false));
      ConvertStats baselineStats = baselineSucceeded
                                       ? measureEffectiveConverts(*preSnapshot)
                                       : inputStats;
      // Revert if effective convert count increased over baseline OFF or over
      // the pass's own input, or if pushing converts across a broadcast
      // inflated total/peak scratch volume (>2x total bytes and larger peak).
      bool scratchVolumeBlowup =
          baselineSucceeded &&
          enhancedStats.totalBytes > baselineStats.totalBytes * 2 &&
          enhancedStats.maxBytes > baselineStats.maxBytes;
      if ((baselineSucceeded && (enhancedStats.count > baselineStats.count ||
                                 scratchVolumeBlowup)) ||
          enhancedStats.count > inputStats.count) {
        if (baselineSucceeded && baselineStats.count <= inputStats.count)
          restoreModule(m, *preSnapshot);
        else
          restoreModule(m, *originalInput);
        return;
      }
    }
    factorContiguousStoreAddresses(m);
  }

  bool trySingleWriteback(ModuleOp module) {
    if (!isMusaArch31Target(module) ||
        TritonGPUDialect::getNumCTAs(module) != 1 ||
        !llvm::hasSingleElement(module.getBody()->getOperations()))
      return false;
    auto func = dyn_cast<FuncOp>(module.getBody()->front());
    if (!func)
      return false;
    // The MUSA pipeline invokes RLC more than once. Keep the already selected
    // pair intact on later invocations of this pass.
    if (func.walk([](BarrierOp op) {
              return op->hasAttr(kSingleWritebackMarker)
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted())
      return true;
    SmallVector<LoadOp> loads;
    SmallVector<StoreOp> stores;
    if (!collectPointwiseWritebacks(func, loads, stores))
      return false;
    auto loadType = dyn_cast<RankedTensorType>(loads[0].getType());
    if (!getSingleVaryingAxis(loadType) ||
        getTensorEncoding(loads[0].getResult()) ==
            getTensorEncoding(stores[0].getValue()))
      return false;

    // Resolve the pointwise computation from the existing load anchors on a
    // clone. If either store fails its proof, leave the usual RLC path intact.
    OwningOpRef<ModuleOp> candidate(cast<ModuleOp>(module->clone()));
    if (failed(runRlc(*candidate, /*enhance=*/false)))
      return false;
    auto candidateFunc = cast<FuncOp>(candidate->getBody()->front());
    if (!retagFirstPointwiseWriteback(*candidate, candidateFunc) ||
        failed(cleanupConvertOps(*candidate)) || failed(verify(*candidate)))
      return false;
    func.getBody().takeBody(candidateFunc.getBody());
    return true;
  }

  LogicalResult runRlc(ModuleOp m, bool enhance) {
    MLIRContext *context = &getContext();
    if (enhance)
      m.walk([](FuncOp func) {
        foldProvenSingleTileCounts(func, /*writebackOnly=*/true);
        versionWritebackCoordinateArithmetic(func);
      });
    // The phase extensions consult the real address pattern of loads (see
    // isOrderIndifferentAccess); the analysis is only built when they
    // are enabled.
    std::optional<ModuleAxisInfoAnalysis> axisInfoAnalysis;
    if (enhance)
      axisInfoAnalysis.emplace(m);
    ModuleAxisInfoAnalysis *axisInfo =
        axisInfoAnalysis ? &*axisInfoAnalysis : nullptr;
    m.walk([enhance, axisInfo](FuncOp funcOp) {
      LayoutPropagation layoutPropagation(funcOp, enhance, axisInfo);
      layoutPropagation.initAnchorLayout();
      layoutPropagation.propagateLayout();
      if (layoutPropagation.propagateLayoutBackward())
        layoutPropagation.propagateLayout();
      if (layoutPropagation.solveSmallComponents())
        layoutPropagation.propagateLayout();
      layoutPropagation.resolveConflicts();
      layoutPropagation.rewrite();
    });

    LLVM_DEBUG({
      DBGS() << "Module after layout propagation:\n";
      m.dump();
    });

    if (failed(cleanupConvertOps(m)))
      return failure();

    bool changed = false;
    do {
      changed = false;
      // 2. For remaining convert ops, try to rematerialize the slice of
      // producer operation to avoid having to convert. Under Phase 3 the
      // slices may additionally duplicate small access-preserving vector
      // loads (a per-row vector consumed in two layouts).
      changed = backwardRematerialization(m, enhance);
      LLVM_DEBUG({
        DBGS() << "Module after backward remat:\n";
        m.dump();
      });

      // Cleanup dummy converts created during backward remat.
      if (failed(cleanupConvertOps(m)))
        return failure();
      // 3. Phase 3: drop store writeback conversions by rematerializing the
      // address/mask chains in the stored value's layout (e.g. MMA matmul
      // writeback). Run inside the fixed-point loop so the new layouts feed
      // back into backward remat / cleanup.
      if (enhance) {
        bool storeChanged = rematerializeStoreLayout(m);
        if (storeChanged) {
          changed = true;
          if (failed(cleanupConvertOps(m)))
            return failure();
        }
        LLVM_DEBUG({
          DBGS() << "Module after store layout remat:\n";
          m.dump();
        });
      }
#ifdef __TLE__
      if (m->hasAttr(
              ::mlir::triton::tle::kTleEnableEncodingRematerializationAttr)) {
        changed |= retargetTleSqmmaStores(m);
        if (failed(cleanupConvertOps(m)))
          return failure();
      }
#endif
    } while (changed);
    // 4. For remaining converts, try to hoist them above cast generating larger
    // size types in order to reduce the cost of the convert op.
    hoistConvert(m, enhance);
    LLVM_DEBUG({
      DBGS() << "Module after hoisting converts:\n";
      m.dump();
    });

    // 5. Apply clean up patterns to remove remove dead convert and dead code
    // generated by the previous transformations.
    RewritePatternSet cleanUpPatterns2(context);
    populateForOpDeadArgumentElimination(cleanUpPatterns2);
    scf::ForOp::getCanonicalizationPatterns(cleanUpPatterns2, context);
    scf::IfOp::getCanonicalizationPatterns(cleanUpPatterns2, context);
    ConvertLayoutOp::getCanonicalizationPatterns(cleanUpPatterns2, context);
    if (failed(applyPatternsGreedily(m, std::move(cleanUpPatterns2))))
      return failure();
    if (enhance)
      m.walk([](FuncOp funcOp) {
        packReductionWritebackRows(funcOp);
        foldProvenSingleTileCounts(funcOp, /*writebackOnly=*/false);
      });
    LLVM_DEBUG({
      DBGS() << "Module after final cleanups:\n";
      m.dump();
    });
    return success();
  }
};

} // namespace mlir::triton::gpu

#else  // __FLAGTREE_RLC_ENHANCE__
// Pre-FlagTree MThreads RLC baseline, kept verbatim for builds where the
// enhancement is disabled at compile time.
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include <deque>
#include <memory>

namespace mlir::triton::gpu {

#define GEN_PASS_DEF_TRITONGPUREMOVELAYOUTCONVERSIONS
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

#define DEBUG_TYPE "tritongpu-remove-layout-conversions"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace {

// Large rematerialization slices can lead to steep compile-time blowups.
// Bail out once the backward slice exceeds this cap and keep the conversion.
constexpr unsigned kMaxRematSliceSize = 256;

// -----------------------------------------------------------------------------
//
// -----------------------------------------------------------------------------

// The current algorithm works by analyzing the IR and doing a one-shot rewrite
// based on the analysis. The algorithm is as follows.
//
// 1. Find all the anchor ops. These are ops that have a layout we want to
//    preserve.
//
// 2. For each anchor, propagate its layout to all its descendants.
//    An op can have multiple ancestors that are anchors, so at this stage an op
//    may have multiple layouts associated with it.
//
// 3. Resolve conflicts by deciding which of the multiple layouts the op should
//    keep, inserting convert-layout ops to resolve conflicts.  After this
//    stage, each value has only one layout associated with it.
//
// 4. Rewrite the IR by walking the function in dominance order. Since we
//    assume the IR is structured we just need to process the regions in the
//    correct order. For each op, rewrite it using the layout decided by the
//    analysis phase.
class LayoutPropagation {
public:
  // Structure to keep track of the layout associated to a value.
  struct LayoutInfo {
    LayoutInfo(Attribute encoding) { encodings.insert(encoding); }
#ifdef __TLE__
    LayoutInfo(Attribute encoding, bool hard) { add(encoding, hard); }
#endif
    LayoutInfo() {}
    void add(Attribute encoding) { encodings.insert(encoding); }
#ifdef __TLE__
    void add(Attribute encoding, bool hard) {
      encodings.insert(encoding);
      if (hard)
        hardEncodings.insert(encoding);
    }
    bool isHard(Attribute encoding) const {
      return hardEncodings.contains(encoding);
    }
#endif
    llvm::SmallSetVector<Attribute, 8> encodings;
#ifdef __TLE__
    llvm::SmallSetVector<Attribute, 8> hardEncodings;
#endif
  };
  LayoutPropagation(FuncOp F) : funcOp(F) {}
  // Find the anchor ops and set their layout in the data structure.
  void initAnchorLayout();
  // Recursively Propagate the layout to all the users of the anchor ops until
  // we reach a fix point.
  void propagateLayout();
  // Add layouts given in `Info` to the uses of `value`.
  SmallVector<Value> propagateToUsers(Value value, LayoutInfo &info);
  // Set the encoding to all the values and fill out the values with new layout
  // in `changed`.
  void setEncoding(ValueRange values, LayoutInfo &info,
                   SmallVector<Value> &changed, Operation *op);
  // Resolve cases where a value has multiple layouts associated to it.
  void resolveConflicts();
  // Rewrite the IR for the full module.
  void rewrite();
  // Rewrite the IR for a region.
  void rewriteRegion(Region &R);
  // Rewrite an op based on the layout picked by the analysis.
  Operation *rewriteOp(Operation *op);
  // Rewrite a for op based on the layout picked by the analysis.
  Operation *rewriteForOp(scf::ForOp forOp);
  Operation *rewriteWhileOp(scf::WhileOp whileOp);
  Operation *rewriteIfOp(scf::IfOp ifOp);
  void rewriteYieldOp(scf::YieldOp yieldOp);
  void rewriteConditionOp(scf::ConditionOp conditionOp);
  void rewriteReduceToScalar(Operation *reduceOp);
  void rewriteAssertOp(AssertOp assertOp);
  Operation *cloneElementwise(OpBuilder &rewriter, Operation *op,
                              Attribute encoding);
  // Map the original value to the rewritten one.
  void map(Value old, Value newV);
  // Return the mapped value in the given encoding. This will insert a convert
  // if the encoding is different than the encoding decided at resolve time.
  Value getValueAs(Value value, Attribute encoding);
  // Return the original value mapped to the new desired encoding.
  Value getRewrittenValue(Value value);
  // Dump the current stage of layout information.
  void dump();

private:
  // map from value to layout information.
  llvm::MapVector<Value, LayoutInfo> layouts;
  // map of the values rewrite based on their encoding.
  DenseMap<std::pair<Value, Attribute>, Value> rewriteMapping;
  SetVector<Operation *> opToDelete;
  FuncOp funcOp;
};

class LayoutRematerialization {
public:
  LayoutRematerialization(FuncOp F,
                          ModuleAxisInfoAnalysis *axisInfoAnalysis = nullptr)
      : funcOp(F), axisInfoAnalysis(axisInfoAnalysis) {}

  // Map the original value to the remat'ed one.
  void addRematValue(Value old, Attribute encoding, Value newV);
  // Get the remat'ed value in the given encoding, if one already exists and
  // is different then the layout conversion root.
  Value getRematValue(Value value, Attribute encoding) const {
    return rematMapping.lookup({value, encoding});
  }

  void cleanup();
  bool backwardRematerialization();
  void backwardRematerialization(ConvertLayoutOp convertOp);
  // TODO: Merge the three hoistConvert*(); functions as they are duplicate code
  void hoistConvertDotOperand();
  void hoistConvertDotOperand(ConvertLayoutOp convertOp);
  void hoistConvertOnTopOfExtOrBroadcast();
  void hoistConvertOnTopOfExtOrBroadcast(ConvertLayoutOp convertOp);
  void hoistConvertIntoConditionals();
  void hoistConvertIntoConditionals(ConvertLayoutOp convertOp);
  void rewriteSlice(SetVector<Value> &slice, DenseMap<Value, Attribute> &layout,
                    ConvertLayoutOp convertOp, IRMapping &mapping);
  void rewriteSlice(SetVector<Value> &slice, DenseMap<Value, Attribute> &layout,
                    ConvertLayoutOp convertOp);

  LogicalResult
  getConvertBackwardSlice(OpOperand &root, Attribute rootEncoding,
                          SetVector<Value> &slice,
                          DenseMap<Value, Attribute> &layout,
                          std::function<bool(Operation *)> stopPropagation,
                          unsigned maxSliceSize = 0);

  LogicalResult getRematerializableSlice(
      OpOperand &root, Attribute rootEncoding, SetVector<Value> &slice,
      DenseMap<Value, Attribute> &layout,
      std::function<bool(Operation *)> stopPropagation = nullptr,
      unsigned maxSliceSize = 0);

private:
  void updateRematMapping(SmallVector<std::tuple<Value, Value>> &values);
  // Existing tuples of (value, layout) that needs to be updated when recreating
  // scf ops. This prevents keeping track of Values that have been delete when
  // rewriting slices.
  DenseMap<Value, Attribute> mappedValues;
  // map of the values remat based on encoding.
  DenseMap<std::pair<Value, Attribute>, Value> rematMapping;
  // DenseMap<std::pair<Operation*, Attribute>, Operation*>
  SetVector<Operation *> opToDelete;
  FuncOp funcOp;
  DominanceInfo domInfo;
  PostDominanceInfo postDomInfo;
  ModuleAxisInfoAnalysis *axisInfoAnalysis;
};

void LayoutRematerialization::addRematValue(Value old, Attribute encoding,
                                            Value newV) {
  LDBG("addRematValue " << old << " encoding " << encoding << " " << newV);
  rematMapping[{old, encoding}] = newV;
  mappedValues[old] = encoding;
}

// Remove unneeded values now that we are done with the rematMapping.
void LayoutRematerialization::cleanup() {
  for (Operation *op : llvm::reverse(opToDelete))
    op->erase();
}

static bool isMmaDotLayoutAnchor(Operation *op) {
  auto dotOp = dyn_cast<mlir::triton::DotOpInterface>(op);
  if (!dotOp)
    return false;
  auto resultType = dyn_cast<RankedTensorType>(dotOp.getD().getType());
  return resultType && resultType.getEncoding() &&
         isa<MmaEncodingTrait>(resultType.getEncoding());
}

// Return true if the op is an op with a layout we don't want to change. We will
// propagate the layout starting from anchor ops.
bool isExpensiveLoadWithAxisInfo(LoadOp loadOp,
                                 ModuleAxisInfoAnalysis &axisInfoAnalysis) {
  if (loadOp.getIsVolatile())
    return true;
  if (!isExpensiveLoadOrStore(loadOp))
    return false;

  auto ptrType = dyn_cast<RankedTensorType>(loadOp.getPtr().getType());
  if (!ptrType)
    return true;
  AxisInfo *axisInfo = axisInfoAnalysis.getAxisInfo(loadOp.getPtr());
  if (!axisInfo ||
      axisInfo->getConstancy().size() != static_cast<size_t>(ptrType.getRank()))
    return true;

  auto mod = loadOp->getParentOfType<ModuleOp>();
  int numWarps = triton::gpu::lookupNumWarps(loadOp);
  int threadsPerWarp = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
  int64_t expensiveThreshold = numWarps * threadsPerWarp;

  int64_t uniqueElements = 1;
  for (auto [dim, constancy] :
       llvm::zip(ptrType.getShape(), axisInfo->getConstancy())) {
    int64_t uniqueAlongDim =
        llvm::divideCeil(dim, std::max<int64_t>(constancy, 1));
    if (uniqueAlongDim >= llvm::divideCeil(expensiveThreshold, uniqueElements))
      return true;
    uniqueElements *= uniqueAlongDim;
  }
  return false;
}

bool isLayoutAnchor(Operation *op) {
#ifdef __TLE__
  if (isTleExplicitConvertLayoutOp(op))
    return true;
#endif // __TLE__
  if (isa<DescriptorOpInterface>(op))
    return true;
  if (isa<LoadOp, StoreOp>(op))
    return isExpensiveLoadOrStore(op);
  if (isMmaDotLayoutAnchor(op))
    return true;
  if (isa<DotOp, DotScaledOp, nvidia_gpu::WarpGroupDotOp, AtomicRMWOp,
          AtomicCASOp, triton::nvidia_gpu::TMEMLoadOp>(op))
    return true;
  if (auto gatherOp = dyn_cast<GatherOp>(op))
    return gatherOp.getEfficientLayout();

  // Heuristic: Mark permuting reshape as a layout anchor.  Its dst can be
  // anything, so it stops forward-propagation of layouts.  We rely on the
  // backwards pass to fix it up if necessary.  (If we didn't do this, then
  // anything following the reshape won't be covered by the forward pass at
  // all.)
  if (auto reshape = dyn_cast<ReshapeOp>(op))
    return reshape.getAllowReorder();

  return false;
}

void LayoutPropagation::initAnchorLayout() {
#ifdef __TLE__
  auto addAnchor = [&](Value v, Attribute encoding = nullptr,
                       bool hard = false) {
    if (auto tensorType = dyn_cast<RankedTensorType>(v.getType())) {
      Attribute anchorEncoding = encoding ? encoding : tensorType.getEncoding();
      layouts[v].add(anchorEncoding, hard);
    }
  };
#else
  auto addAnchor = [&](Value v) {
    if (auto tensorType = dyn_cast<RankedTensorType>(v.getType())) {
      layouts.insert({v, LayoutInfo(tensorType.getEncoding())});
    }
  };
#endif // __TLE__

  // Consider function args as anchors.  This makes it easier to write tests --
  // you can pass a tensor with an encoding as an arg, instead of explicitly
  // calling tt.load.
  for (auto arg : funcOp.getArguments()) {
    addAnchor(arg);
  }

  funcOp.walk([&](Operation *op) {
    if (isLayoutAnchor(op)) {
      for (auto result : op->getResults()) {
#ifdef __TLE__
        bool hard = isTleExplicitConvertLayoutOp(op);
        Attribute explicitEncoding =
            hard ? getTleExplicitResultEncoding(op, result.getResultNumber())
                 : nullptr;
        addAnchor(result, explicitEncoding, hard);
#else
        addAnchor(result);
#endif // __TLE__
      }
    }
  });
}

void LayoutPropagation::setEncoding(ValueRange values, LayoutInfo &info,
                                    SmallVector<Value> &changed,
                                    Operation *op) {
  for (Value value : values) {
    if (!isa<RankedTensorType>(value.getType()))
      continue;
    bool hasChanged = false;
    for (auto encoding : info.encodings) {
      Attribute dstEncoding;
      if (isa<ConvertLayoutOp>(op)) {
        // Try to remove the convert by making the dst encoding match the source
        // encoding.
        dstEncoding = encoding;
      } else {
        dstEncoding = inferDstEncoding(op, encoding);
      }
#ifdef __TLE__
      if (dstEncoding) {
        auto &layoutInfo = layouts[value];
        hasChanged |= layoutInfo.encodings.insert(dstEncoding);
        if (info.isHard(encoding))
          hasChanged |= layoutInfo.hardEncodings.insert(dstEncoding);
      }
#else
      if (dstEncoding)
        hasChanged |= layouts[value].encodings.insert(dstEncoding);
#endif // __TLE__
    }
    if (hasChanged)
      changed.push_back(value);
  }
}

SmallVector<Value> LayoutPropagation::propagateToUsers(Value value,
                                                       LayoutInfo &info) {
  SmallVector<Value> changed;
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    if (auto forOp = dyn_cast<scf::ForOp>(user)) {
      Value arg = forOp.getTiedLoopRegionIterArg(&use);
      Value result = forOp.getTiedLoopResult(&use);
      setEncoding({arg, result}, info, changed, user);
      continue;
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(user)) {
      Value arg = whileOp.getBeforeArguments()[use.getOperandNumber()];
      setEncoding({arg}, info, changed, user);
      continue;
    }
    if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
      auto parent = yieldOp->getParentOp();
      SmallVector<Value> valuesToPropagate;
      if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(parent))
        valuesToPropagate.push_back(parent->getResult(use.getOperandNumber()));
      if (auto forOp = dyn_cast<scf::ForOp>(parent))
        valuesToPropagate.push_back(
            forOp.getRegionIterArg(use.getOperandNumber()));
      if (auto whileOp = dyn_cast<scf::WhileOp>(parent))
        valuesToPropagate.push_back(
            whileOp.getBeforeArguments()[use.getOperandNumber()]);
      if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(parent))
        setEncoding(valuesToPropagate, info, changed, user);
      continue;
    }
    if (auto conditionOp = dyn_cast<scf::ConditionOp>(user)) {
      auto whileOp = cast<scf::WhileOp>(conditionOp->getParentOp());
      // Skip arg 0 as it is the condition.
      unsigned argIndex = use.getOperandNumber() - 1;
      Value afterArg = whileOp.getAfterArguments()[argIndex];
      Value result = whileOp->getResult(argIndex);
      setEncoding({afterArg, result}, info, changed, user);
      continue;
    }
    if (user->hasTrait<OpTrait::PassthroughWaitLike>()) {
      unsigned opIndex = use.getOperandNumber();
      Value result = user->getResult(opIndex);
      setEncoding(result, info, changed, user);
      continue;
    }
    if (auto gatherOp = dyn_cast<GatherOp>(user)) {
      // Propagate the layout through the indices only, and if the layout does
      // not have an efficient layout set.
      if (!gatherOp.getEfficientLayout() &&
          &use == &gatherOp.getIndicesMutable()) {
        setEncoding(gatherOp.getResult(), info, changed, user);
        continue;
      }
    }
    if (user->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
        user->hasTrait<OpTrait::Elementwise>() ||
        isa<ReduceOp, ExpandDimsOp, ReshapeOp, TransOp, JoinOp, SplitOp,
            ConvertLayoutOp>(user)) {
      setEncoding(user->getResults(), info, changed, user);
      continue;
    }
  }
  return changed;
}

void LayoutPropagation::propagateLayout() {
  SmallVector<Value> queue;
  for (auto it : layouts) {
    queue.push_back(it.first);
  }
  while (!queue.empty()) {
    Value currentValue = queue.back();
    LayoutInfo info = layouts[currentValue];
    queue.pop_back();
    SmallVector<Value> changed = propagateToUsers(currentValue, info);

    LLVM_DEBUG({
      DBGS() << "propagateLayout considering " << currentValue << ", which has "
             << info.encodings.size() << " candidate encoding(s):\n";
      for (Attribute encoding : info.encodings)
        DBGS() << "  " << encoding << "\n";
      DBGS() << "changed: " << changed.size() << "\n";
    });

    queue.insert(queue.end(), changed.begin(), changed.end());
  }
}

void LayoutPropagation::resolveConflicts() {
  for (auto &it : layouts) {
    Operation *op = it.first.getDefiningOp();
    LayoutInfo &info = it.second;
    if (info.encodings.size() <= 1)
      continue;
#ifdef __TLE__
    if (!info.hardEncodings.empty()) {
      Attribute encoding = *info.hardEncodings.begin();
      info.encodings.clear();
      info.encodings.insert(encoding);
      info.hardEncodings.clear();
      info.hardEncodings.insert(encoding);
      continue;
    }
#endif // __TLE__
    // Hacky resolve, prefer block encoding.
    // TODO: add a proper heuristic.
    Attribute encoding = *info.encodings.begin();
    bool isLoadOrStore =
        op && isa<LoadOp, StoreOp, AtomicRMWOp, AtomicCASOp>(op);
    for (Attribute e : info.encodings) {
      if ((isLoadOrStore && isa<BlockedEncodingAttr>(e)) ||
          (!isLoadOrStore && isa<MmaEncodingTrait>(e))) {
        encoding = e;
        break;
      }
    }
    info.encodings.clear();
    info.encodings.insert(encoding);
  }
}

void LayoutPropagation::dump() {
  for (auto it : layouts) {
    llvm::errs() << "Value: ";
    OpPrintingFlags flags;
    flags.skipRegions();
    it.first.print(llvm::errs(), flags);
    llvm::errs() << " \n encoding:\n";
    for (auto encoding : it.second.encodings) {
      encoding.print(llvm::errs());
#ifdef __TLE__
      if (it.second.hardEncodings.contains(encoding))
        llvm::errs() << " [hard]";
#endif // __TLE__
      llvm::errs() << "\n";
    }
    llvm::errs() << "--\n";
  }
}

void LayoutPropagation::rewrite() { rewriteRegion(funcOp->getRegion(0)); }

bool reduceToScalar(Operation *op) {
  // For reductions returning a scalar we can change the src encoding without
  // affecting the output.
  return isa<ReduceOp>(op) && !isa<RankedTensorType>(op->getResultTypes()[0]);
}

void LayoutPropagation::rewriteRegion(Region &region) {
  std::deque<Region *> queue = {&region};
  while (!queue.empty()) {
    Region *currentRegion = queue.front();
    queue.pop_front();
    for (Operation &op : currentRegion->getOps()) {
      bool needRewrite = false;
      SmallVector<Value> results = op.getResults();
      for (Value result : results) {
        auto it = layouts.find(result);
        // If we haven't mapped this value skip.
        if (it == layouts.end())
          continue;
        LayoutInfo &info = it->second;
        assert(info.encodings.size() == 1 &&
               "we should have resolved to a single encoding");
        auto encoding = cast<RankedTensorType>(result.getType()).getEncoding();
        // If the encoding is already what we want skip.
        if (encoding == *info.encodings.begin())
          continue;
        needRewrite = true;
      }
      if (needRewrite) {
        Operation *newOp = rewriteOp(&op);
        for (Region &R : newOp->getRegions())
          queue.push_back(&R);
      } else if (auto yieldOp = dyn_cast<scf::YieldOp>(&op)) {
        rewriteYieldOp(yieldOp);
      } else if (auto conditionOp = dyn_cast<scf::ConditionOp>(&op)) {
        rewriteConditionOp(conditionOp);
      } else if (reduceToScalar(&op)) {
        rewriteReduceToScalar(&op);
      } else if (auto assertOp = dyn_cast<AssertOp>(&op)) {
        rewriteAssertOp(assertOp);
      } else {
        // If we don't need to rewrite the op we still need to remap the
        // operands.
        for (OpOperand &operand : op.getOpOperands()) {
          auto it = layouts.find(operand.get());
          if (it == layouts.end())
            continue;
          Attribute encoding =
              cast<RankedTensorType>(operand.get().getType()).getEncoding();
          Value newOperand = getValueAs(operand.get(), encoding);
          op.setOperand(operand.getOperandNumber(), newOperand);
        }
        for (Region &R : op.getRegions())
          queue.push_back(&R);
      }
    }
  }
  for (Operation *op : llvm::reverse(opToDelete))
    op->erase();
}

void LayoutPropagation::map(Value old, Value newV) {
  rewriteMapping[{old, cast<RankedTensorType>(newV.getType()).getEncoding()}] =
      newV;
}

Value LayoutPropagation::getRewrittenValue(Value value) {
  auto tensorType = dyn_cast<RankedTensorType>(value.getType());
  if (!tensorType)
    return value;
  auto layoutIt = layouts.find(value);
  if (layoutIt == layouts.end()) {
    return value;
  }
  assert(layoutIt->second.encodings.size() == 1 &&
         "we should have resolved to a single encoding");
  Attribute encodingPicked = *(layoutIt->second.encodings.begin());
  if (encodingPicked == tensorType.getEncoding())
    return value;
  return rewriteMapping.at({value, encodingPicked});
}

Value LayoutPropagation::getValueAs(Value value, Attribute encoding) {
  if (auto tensorType = dyn_cast<RankedTensorType>(value.getType())) {
    Value rewrittenValue = getRewrittenValue(value);
    if (cast<RankedTensorType>(rewrittenValue.getType()).getEncoding() ==
        encoding)
      return rewrittenValue;
    OpBuilder rewriter(value.getContext());
    rewriter.setInsertionPointAfterValue(rewrittenValue);
    auto tmpType = tensorType.cloneWithEncoding(encoding);
    Value converted = ConvertLayoutOp::create(rewriter, value.getLoc(), tmpType,
                                              rewrittenValue);
    // TODO: we could cache the conversion.
    return converted;
  }
  return value;
}

Operation *LayoutPropagation::cloneElementwise(OpBuilder &rewriter,
                                               Operation *op,
                                               Attribute encoding) {
  Operation *newOp = rewriter.clone(*op);

  Attribute operandEnc;
  if (op->getNumOperands() > 0) {
    for (auto operand : op->getOperands()) {
      auto ty =
          dyn_cast<RankedTensorType>(getRewrittenValue(operand).getType());
      if (!ty)
        continue;
      auto enc = ty.getEncoding();
      if (inferDstEncoding(op, enc) == encoding) {
        operandEnc = enc;
        break;
      }
    }
    if (!operandEnc)
      operandEnc = inferSrcEncoding(op, encoding);
    assert(operandEnc);
  }

  for (OpOperand &operand : op->getOpOperands()) {
    newOp->setOperand(operand.getOperandNumber(),
                      getValueAs(operand.get(), operandEnc));
  }

  for (unsigned i = 0, e = op->getNumResults(); i < e; ++i) {
    auto origType = dyn_cast<RankedTensorType>(op->getResult(i).getType());
    if (!origType)
      continue;
    auto newType = origType.cloneWithEncoding(encoding);
    newOp->getResult(i).setType(newType);
#ifdef __TLE__
    // Layout propagation may clone a soft producer in another representation.
    // Do not retain the old result's layout marker on this clone. Explicit
    // convert_layout anchors keep their hard encoding in resolveConflicts.
    if (Attribute requested = getTleExplicitResultEncoding(newOp, i))
      if (requested != newType.getEncoding())
        newOp->removeAttr(getTleExplicitEncodingAttrName(i));
#endif
  }
  return newOp;
}

Operation *LayoutPropagation::rewriteForOp(scf::ForOp forOp) {
  SmallVector<Value> operands;
  OpBuilder rewriter(forOp);
  for (auto [operand, result] :
       llvm::zip(forOp.getInitArgs(), forOp.getResults())) {
    Value convertedOperand = operand;
    if (layouts.count(result))
      convertedOperand =
          getValueAs(operand, *layouts[result].encodings.begin());
    operands.push_back(convertedOperand);
  }
  auto newForOp =
      scf::ForOp::create(rewriter, forOp.getLoc(), forOp.getLowerBound(),
                         forOp.getUpperBound(), forOp.getStep(), operands);
  newForOp->setAttrs(forOp->getAttrs());
#ifdef __TLE__
  // The rebuilt loop signature comes from the converted init operands.
  // Result markers copied from the old signature are soft propagation data,
  // not an instruction to reinterpret the new loop-carried representation.
  for (auto result : newForOp->getResults()) {
    auto type = dyn_cast<RankedTensorType>(result.getType());
    unsigned i = result.getResultNumber();
    if (Attribute requested = getTleExplicitResultEncoding(newForOp, i))
      if (type && requested != type.getEncoding())
        newForOp->removeAttr(getTleExplicitEncodingAttrName(i));
  }
#endif
  newForOp.getBody()->getOperations().splice(
      newForOp.getBody()->getOperations().begin(),
      forOp.getBody()->getOperations());

  for (auto [oldResult, newResult] :
       llvm::zip(forOp.getResults(), newForOp.getResults())) {
    if (oldResult.getType() == newResult.getType()) {
      oldResult.replaceAllUsesWith(newResult);
      continue;
    }
    map(oldResult, newResult);
  }

  for (auto [oldArg, newArg] : llvm::zip(forOp.getBody()->getArguments(),
                                         newForOp.getBody()->getArguments())) {
    if (oldArg.getType() == newArg.getType()) {
      oldArg.replaceAllUsesWith(newArg);
      continue;
    }
    map(oldArg, newArg);
  }
  return newForOp.getOperation();
}

Operation *LayoutPropagation::rewriteWhileOp(scf::WhileOp whileOp) {
  SmallVector<Value> operands;
  SmallVector<Type> returnTypes;
  OpBuilder rewriter(whileOp);
  for (auto [operand, arg] :
       llvm::zip(whileOp->getOperands(), whileOp.getBeforeArguments())) {
    Value convertedOperand = operand;
    if (layouts.count(arg))
      convertedOperand = getValueAs(operand, *layouts[arg].encodings.begin());
    operands.push_back(convertedOperand);
  }
  for (Value ret : whileOp.getResults()) {
    auto it = layouts.find(ret);
    if (it == layouts.end()) {
      returnTypes.push_back(ret.getType());
      continue;
    }
    auto origType = dyn_cast<RankedTensorType>(ret.getType());
    auto newType = origType.cloneWithEncoding(it->second.encodings[0]);
    returnTypes.push_back(newType);
  }

  auto newWhileOp =
      scf::WhileOp::create(rewriter, whileOp.getLoc(), returnTypes, operands);
  SmallVector<Type> argsTypesBefore;
  for (Value operand : operands)
    argsTypesBefore.push_back(operand.getType());
  SmallVector<Location> bbArgLocsBefore(argsTypesBefore.size(),
                                        whileOp.getLoc());
  SmallVector<Location> bbArgLocsAfter(returnTypes.size(), whileOp.getLoc());
  rewriter.createBlock(&newWhileOp.getBefore(), {}, argsTypesBefore,
                       bbArgLocsBefore);
  rewriter.createBlock(&newWhileOp.getAfter(), {}, returnTypes, bbArgLocsAfter);

  for (int i = 0; i < whileOp.getNumRegions(); ++i) {
    newWhileOp->getRegion(i).front().getOperations().splice(
        newWhileOp->getRegion(i).front().getOperations().begin(),
        whileOp->getRegion(i).front().getOperations());
  }

  auto remapArg = [&](Value oldVal, Value newVal) {
    if (oldVal.getType() == newVal.getType())
      oldVal.replaceAllUsesWith(newVal);
    else
      map(oldVal, newVal);
  };
  for (auto [oldResult, newResult] :
       llvm::zip(whileOp.getResults(), newWhileOp.getResults()))
    remapArg(oldResult, newResult);
  for (auto [oldArg, newArg] :
       llvm::zip(whileOp.getBeforeArguments(), newWhileOp.getBeforeArguments()))
    remapArg(oldArg, newArg);
  for (auto [oldArg, newArg] :
       llvm::zip(whileOp.getAfterArguments(), newWhileOp.getAfterArguments()))
    remapArg(oldArg, newArg);
  return newWhileOp.getOperation();
}

Operation *LayoutPropagation::rewriteIfOp(scf::IfOp ifOp) {
  SmallVector<Value> operands;
  OpBuilder rewriter(ifOp);
  SmallVector<Type> newResultTypes(ifOp->getResultTypes());
  for (unsigned i = 0, e = ifOp->getNumResults(); i < e; ++i) {
    auto it = layouts.find(ifOp->getResult(i));
    if (it == layouts.end())
      continue;
    auto origType = cast<RankedTensorType>(ifOp->getResult(i).getType());
    Attribute encoding = *(it->second.encodings.begin());
    newResultTypes[i] = origType.cloneWithEncoding(encoding);
  }
  auto newIfOp = scf::IfOp::create(rewriter, ifOp.getLoc(), newResultTypes,
                                   ifOp.getCondition(), true, true);
  newIfOp.getThenRegion().takeBody(ifOp.getThenRegion());
  newIfOp.getElseRegion().takeBody(ifOp.getElseRegion());
  for (auto [oldResult, newResult] :
       llvm::zip(ifOp.getResults(), newIfOp.getResults())) {
    if (oldResult.getType() == newResult.getType()) {
      oldResult.replaceAllUsesWith(newResult);
      continue;
    }
    map(oldResult, newResult);
  }
  return newIfOp.getOperation();
}

void LayoutPropagation::rewriteYieldOp(scf::YieldOp yieldOp) {
  Operation *parentOp = yieldOp->getParentOp();
  for (OpOperand &operand : yieldOp->getOpOperands()) {
    Type yieldType = operand.get().getType();
    if (isa<scf::ForOp, scf::IfOp>(parentOp))
      yieldType = parentOp->getResult(operand.getOperandNumber()).getType();
    if (auto whileOp = dyn_cast<scf::WhileOp>(parentOp))
      yieldType =
          whileOp.getBeforeArguments()[operand.getOperandNumber()].getType();
    auto tensorType = dyn_cast<RankedTensorType>(yieldType);
    if (!tensorType)
      continue;
    Value newOperand = getValueAs(operand.get(), tensorType.getEncoding());
    yieldOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutPropagation::rewriteConditionOp(scf::ConditionOp conditionOp) {
  scf::WhileOp whileOp = cast<scf::WhileOp>(conditionOp->getParentOp());
  for (unsigned i = 1; i < conditionOp->getNumOperands(); ++i) {
    OpOperand &operand = conditionOp->getOpOperand(i);
    Type argType = whileOp->getResult(operand.getOperandNumber() - 1).getType();
    auto tensorType = dyn_cast<RankedTensorType>(argType);
    if (!tensorType)
      continue;
    Value newOperand = getValueAs(operand.get(), tensorType.getEncoding());
    conditionOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutPropagation::rewriteReduceToScalar(Operation *reduceOp) {
  OpBuilder rewriter(reduceOp);
  Attribute srcEncoding;
  // Since all the operands need to have the same encoding pick the first one
  // and use it for all the operands.
  for (Value operand : reduceOp->getOperands()) {
    auto it = layouts.find(operand);
    if (it != layouts.end()) {
      srcEncoding = it->second.encodings[0];
      break;
    }
  }
  if (!srcEncoding)
    return;
  for (OpOperand &operand : reduceOp->getOpOperands()) {
    Value newOperand = getValueAs(operand.get(), srcEncoding);
    reduceOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutPropagation::rewriteAssertOp(AssertOp assertOp) {
  Attribute srcEncoding;
  // Only need to deal with the first operand which is the condition tensor.
  Value operand = assertOp->getOperand(0);
  auto it = layouts.find(operand);
  if (it == layouts.end())
    return;
  srcEncoding = it->second.encodings[0];
  Value newOperand = getValueAs(operand, srcEncoding);
  assertOp->setOperand(0, newOperand);
}

Operation *LayoutPropagation::rewriteOp(Operation *op) {
  opToDelete.insert(op);
  if (auto forOp = dyn_cast<scf::ForOp>(op))
    return rewriteForOp(forOp);
  if (auto whileOp = dyn_cast<scf::WhileOp>(op))
    return rewriteWhileOp(whileOp);
  if (auto ifOp = dyn_cast<scf::IfOp>(op))
    return rewriteIfOp(ifOp);
  OpBuilder rewriter(op);
  Attribute encoding = *layouts[op->getResult(0)].encodings.begin();
  if (auto convertOp = dyn_cast<ConvertLayoutOp>(op)) {
    Attribute srcEncoding = convertOp.getSrc().getType().getEncoding();
    auto it = layouts.find(convertOp.getSrc());
    if (it != layouts.end())
      srcEncoding = *(it->second.encodings.begin());
    Value src = getValueAs(convertOp.getSrc(), srcEncoding);
    auto tensorType = cast<RankedTensorType>(op->getResult(0).getType());
    auto newType = tensorType.cloneWithEncoding(encoding);
    auto cvt = ConvertLayoutOp::create(rewriter, op->getLoc(), newType, src);
#ifdef __TLE__
    if (Attribute explicitEncoding = getTleExplicitResultEncoding(op, 0))
      setTleExplicitResultEncoding(cvt.getOperation(), 0, explicitEncoding);
#endif // __TLE__
    map(op->getResult(0), cvt.getResult());
    return cvt.getOperation();
  }
  if (canFoldIntoConversion(op, encoding)) {
    Operation *newOp = rewriter.clone(*op);
    auto tensorType = cast<RankedTensorType>(op->getResult(0).getType());
    auto newType = tensorType.cloneWithEncoding(encoding);
    auto cvt = ConvertLayoutOp::create(rewriter, op->getLoc(), newType,
                                       newOp->getResult(0));
    map(op->getResult(0), cvt.getResult());
    return cvt.getOperation();
  }
  if (op->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
      op->hasTrait<OpTrait::Elementwise>() ||
      isa<ReduceOp, ExpandDimsOp, ReshapeOp, TransOp, JoinOp, SplitOp, GatherOp,
          ConvertLayoutOp>(op) ||
      op->hasTrait<OpTrait::PassthroughWaitLike>()) {
    Operation *newOp = cloneElementwise(rewriter, op, encoding);
    for (auto [oldResult, newResult] :
         llvm::zip(op->getResults(), newOp->getResults())) {
      if (oldResult.getType() == newResult.getType()) {
        oldResult.replaceAllUsesWith(newResult);
        continue;
      }
      map(oldResult, newResult);
    }
    return newOp;
  }
  llvm::report_fatal_error("unexpected op in rewrite");
  return nullptr;
}

bool canBeRemat(Operation *op, ModuleAxisInfoAnalysis *axisInfoAnalysis) {
#ifdef __TLE__
  if (isTleExplicitConvertLayoutOp(op))
    return false;
#endif // __TLE__
  if (auto loadOp = dyn_cast<LoadOp>(op))
    return axisInfoAnalysis
               ? !isExpensiveLoadWithAxisInfo(loadOp, *axisInfoAnalysis)
               : !isExpensiveLoadOrStore(op);
  if (isa<StoreOp>(op))
    return !isExpensiveLoadOrStore(op);
  if (isa<AtomicRMWOp, AtomicCASOp, DotOp>(op))
    return false;
  if (auto gather = dyn_cast<GatherOp>(op))
    return !gather.getEfficientLayout();

  if (isa<scf::WhileOp, scf::ConditionOp>(op))
    return false;

  return true;
}

void LayoutRematerialization::updateRematMapping(
    SmallVector<std::tuple<Value, Value>> &values) {
  for (auto [old, newV] : values) {
    auto it = mappedValues.find(old);
    if (it != mappedValues.end()) {
      Attribute encoding = it->second;
      auto rematIt = rematMapping.find({old, it->second});
      assert(rematIt != rematMapping.end());
      Value replacedValue = rematIt->second;
      rematMapping.erase(rematIt);
      mappedValues.erase(it);
      // Loop through the replacement value to find the new version of remat
      // value. This should be okay as the number of values should be small.
      for (auto [before, after] : values) {
        if (before == replacedValue) {
          replacedValue = after;
          break;
        }
      }
      rematMapping[{newV, encoding}] = replacedValue;
      mappedValues[newV] = encoding;
    }
  }
}

void LayoutRematerialization::rewriteSlice(SetVector<Value> &slice,
                                           DenseMap<Value, Attribute> &layout,
                                           ConvertLayoutOp convertOp,
                                           IRMapping &mapping) {
  SetVector<Operation *> opsToRewrite;
  // Keep track of yield operands that need to be duplicated.
  DenseMap<Operation *, SmallVector<int>> yieldOperandsMap;
  // Keep these around to remove them from the slice after our collection pass
  // This ensures we don't duplicate them during an for rewrite or causing the
  // for/yield to fall out of sync
  SetVector<Value> valuesWithExistingRemat;
  for (Value v : slice) {
    auto layoutIt = layout.find(v);
    assert(layoutIt != layout.end());
    // If we already have a remat value for this value, use it.
    if (Value remat = getRematValue(v, layoutIt->second)) {
      mapping.map(v, remat);
      valuesWithExistingRemat.insert(v);
      continue;
    }
    if (v.getDefiningOp()) {
      opsToRewrite.insert(v.getDefiningOp());
      if (auto ifOp = v.getDefiningOp<scf::IfOp>()) {
        unsigned operandIdx = cast<OpResult>(v).getResultNumber();
        opsToRewrite.insert(ifOp.thenYield().getOperation());
        yieldOperandsMap[ifOp.thenYield()].push_back(operandIdx);
        opsToRewrite.insert(ifOp.elseYield().getOperation());
        yieldOperandsMap[ifOp.elseYield()].push_back(operandIdx);
      }
    } else {
      BlockArgument blockArg = cast<BlockArgument>(v);
      Operation *parentOp = blockArg.getOwner()->getParentOp();
      if (auto loopOp = cast<LoopLikeOpInterface>(parentOp)) {
        opsToRewrite.insert(loopOp.getOperation());
        OpOperand *operand = loopOp.getTiedLoopYieldedValue(blockArg);
        auto yieldOp = blockArg.getOwner()->getTerminator();
        yieldOperandsMap[yieldOp].push_back(operand->getOperandNumber());
        opsToRewrite.insert(yieldOp);
      }
    }
  }
  slice.set_subtract(valuesWithExistingRemat);
  opsToRewrite = mlir::topologicalSort(opsToRewrite);

  // replaceAllUsesWith calls delayed until after initial rewrite.
  // This is required for slice.count(value) to work mid rewrite.
  SmallVector<std::tuple<Value, Value>> replacements;

  SmallVector<Operation *> deadOps;
  IRRewriter builder(slice.begin()->getContext());
  for (Operation *op : opsToRewrite) {
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      // Keep a mapping of the operands index to the new operands index.
      SmallVector<std::pair<size_t, size_t>> argMapping;
      SmallVector<Value> newOperands;
      for (auto arg : forOp.getRegionIterArgs()) {
        if (slice.count(arg)) {
          OpOperand &initVal = *forOp.getTiedLoopInit(arg);
          argMapping.push_back(std::make_pair(
              forOp.getTiedLoopResult(&initVal).getResultNumber(),
              forOp.getInitArgs().size() + newOperands.size()));
          newOperands.push_back(mapping.lookup(initVal.get()));
        }
      }
      // Create a new for loop with the new operands.
      scf::ForOp newForOp = replaceForOpWithNewSignature(
          builder, forOp, newOperands, replacements);
      deadOps.push_back(forOp.getOperation());
      Block &loopBody = *newForOp.getBody();
      for (auto m : argMapping) {
        mapping.map(forOp.getResult(m.first), newForOp.getResult(m.second));
        int numIndVars = newForOp.getNumInductionVars();
        mapping.map(loopBody.getArgument(m.first + numIndVars),
                    loopBody.getArgument(m.second + numIndVars));
        LLVM_DEBUG({
          DBGS() << "mapping forOp "
                 << loopBody.getArgument(m.first + numIndVars) << " to "
                 << loopBody.getArgument(m.second + numIndVars) << '\n';
        });
        // The result is not in the layout/slice, the argument is.
        Value oldArg = loopBody.getArgument(m.first + numIndVars);
        addRematValue(newForOp.getResult(m.first), layout[oldArg],
                      newForOp.getResult(m.second));
        addRematValue(oldArg, layout[oldArg],
                      loopBody.getArgument(m.second + numIndVars));
      }
      continue;
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      SmallVector<Type> newTypes;
      for (auto res : ifOp.getResults()) {
        if (slice.count(res)) {
          auto it = layout.find(res);
          assert(it != layout.end());

          auto oldType = cast<RankedTensorType>(res.getType());
          auto newType = oldType.cloneWithEncoding(it->second);
          newTypes.push_back(newType);
        }
      }
      scf::IfOp newIfOp =
          replaceIfOpWithNewSignature(builder, ifOp, newTypes, replacements);
      unsigned oldIdx = 0;
      unsigned newIdx = ifOp.getNumResults();
      for (auto res : ifOp.getResults()) {
        if (slice.count(res)) {
          // Why can't we use res instead of ifOp.getResult(oldIdx)?
          mapping.map(ifOp.getResult(oldIdx), newIfOp.getResult(newIdx));
          addRematValue(ifOp.getResult(oldIdx), layout[res],
                        newIfOp.getResult(newIdx));
          ++newIdx;
        }
        ++oldIdx;
      }
      deadOps.push_back(ifOp.getOperation());
      continue;
    }
    builder.setInsertionPoint(op);
    if (auto yieldOp = dyn_cast<scf::YieldOp>(op)) {
      auto yieldOperands = llvm::to_vector(yieldOp.getOperands());
      SmallVector<int> operandsToRewrite = yieldOperandsMap[op];
      // Sort so that operands are added in the same order as the new scf
      // results/arguments.
      std::sort(operandsToRewrite.begin(), operandsToRewrite.end());
      for (int operandIdx : operandsToRewrite) {
        yieldOperands.push_back(mapping.lookup(yieldOp.getOperand(operandIdx)));
      }
      scf::YieldOp::create(builder, op->getLoc(), yieldOperands);
      op->erase();
      continue;
    }
    if (isa<arith::ConstantOp>(op)) {
      Operation *newOp = builder.clone(*op);
      auto tensorType = cast<RankedTensorType>(op->getResult(0).getType());
      auto newType = tensorType.cloneWithEncoding(layout[op->getResult(0)]);
      auto cvt = ConvertLayoutOp::create(builder, op->getLoc(), newType,
                                         newOp->getResult(0));
      mapping.map(op->getResult(0), cvt.getResult());
      addRematValue(op->getResult(0), layout[op->getResult(0)],
                    cvt.getResult());
      continue;
    }
    Operation *newOp = builder.clone(*op, mapping);
    for (auto [old, newV] : llvm::zip(op->getResults(), newOp->getResults())) {
      auto it = layout.find(old);
      if (it == layout.end())
        continue;
      auto newType =
          cast<RankedTensorType>(old.getType()).cloneWithEncoding(it->second);
      newV.setType(newType);
#ifdef __TLE__
      // This is an additional materialization for a conversion's consumers.
      // The original producer retains its explicit contract; a clone in a
      // different layout must not inherit the original result's marker.
      auto resultNumber = cast<OpResult>(old).getResultNumber();
      if (Attribute explicitEncoding =
              getTleExplicitResultEncoding(newOp, resultNumber)) {
        if (explicitEncoding != newType.getEncoding())
          newOp->removeAttr(getTleExplicitEncodingAttrName(resultNumber));
      }
#endif // __TLE__
      addRematValue(old, it->second, newV);
    }
#ifdef __TLE__
    if (Attribute memoryEncoding = getTleExplicitMemoryEncoding(newOp)) {
      Value pointer = getMemAccessPtr(newOp);
      auto pointerType =
          pointer ? dyn_cast<RankedTensorType>(pointer.getType()) : nullptr;
      if (pointerType && pointerType.getEncoding() != memoryEncoding)
        newOp->removeAttr(getTleExplicitMemoryEncodingAttrName());
    }
#endif // __TLE__
  }
  // Check mapping and see if there are existing convertOps on the old Argument
  convertOp.replaceAllUsesWith(mapping.lookup(convertOp.getSrc()));
  opToDelete.insert(convertOp);

  updateRematMapping(replacements);
  for (auto &kv : replacements) {
    builder.replaceAllUsesWith(std::get<0>(kv), std::get<1>(kv));
  }

  for (Operation *op : deadOps)
    opToDelete.insert(op);
}

void LayoutRematerialization::rewriteSlice(SetVector<Value> &slice,
                                           DenseMap<Value, Attribute> &layout,
                                           ConvertLayoutOp convertOp) {
  IRMapping mapping;
  rewriteSlice(slice, layout, convertOp, mapping);
}

LogicalResult LayoutRematerialization::getConvertBackwardSlice(
    OpOperand &root, Attribute rootEncoding, SetVector<Value> &slice,
    DenseMap<Value, Attribute> &layout,
    std::function<bool(Operation *)> stopPropagation, unsigned maxSliceSize) {
  // Allow re-using existing conversions for a value. Check dominance of any
  // reusable materializations against the root value. This is sufficient
  // because the conversions are processed in post-order.
  auto getExistingConversion = [&](OpOperand &value, Attribute encoding) {
    Value remat = getRematValue(value.get(), encoding);
    if (!remat)
      return Value();
    // `value` can be replaced with an existing rematerialization if it
    // dominates the current use of value.
    Operation *user = value.getOwner();
    if (domInfo.properlyDominates(remat, user)) {
      return remat;
    }
    // FIXME: If the current user is a conversion, then we know it will become
    // a no-op when its operand is replaced with `remat`, but we need to check
    // that its users are all dominated by `remat` so the IR is valid.
    // if (isa<ConvertLayoutOp>(user) && remat.getDefiningOp() &&
    //     domInfo.properlyDominates(user, remat.getDefiningOp())) {
    //   for (Operation *op : user->getUsers()) {
    //     if (!domInfo.dominates(remat, op))
    //       return Value();
    //   }
    //   return remat;
    // }
    return Value();
  };

  return mlir::getConvertBackwardSlice(root, slice, rootEncoding, layout,
                                       stopPropagation, getExistingConversion,
                                       maxSliceSize);
}

LogicalResult LayoutRematerialization::getRematerializableSlice(
    OpOperand &root, Attribute rootEncoding, SetVector<Value> &sliceArg,
    DenseMap<Value, Attribute> &layoutArg,
    std::function<bool(Operation *)> stopPropagation, unsigned maxSliceSize) {
  // Operate on copies of the input, we do not want to modify them unless we
  // have succeeded.
  auto slice = sliceArg;
  auto layout = layoutArg;
  LogicalResult result = getConvertBackwardSlice(
      root, rootEncoding, slice, layout, stopPropagation, maxSliceSize);
  if (result.failed() || slice.empty())
    return failure();

  // Check if all the operations in the slice can be rematerialized.
  for (Value v : slice) {
    if (Operation *op = v.getDefiningOp()) {
      if (!canBeRemat(op, axisInfoAnalysis))
        return failure();
    }
  }
  sliceArg = std::move(slice);
  layoutArg = std::move(layout);
  return success();
}

bool LayoutRematerialization::backwardRematerialization() {
  bool changed = false;
  // Go through each ConvertLayoutOp.
  SmallVector<ConvertLayoutOp> convertOps;
  funcOp.walk(
      [&](ConvertLayoutOp convertOp) { convertOps.push_back(convertOp); });
  for (ConvertLayoutOp convertOp : convertOps) {
    backwardRematerialization(convertOp);
    if (!opToDelete.contains(convertOp)) {
      // If the conversion didn't get removed, consider it for reuse in future
      // backward slices.
      addRematValue(convertOp.getSrc(), convertOp.getType().getEncoding(),
                    convertOp.getResult());
    } else {
      changed = true;
    }
  }
  return changed;
}

void LayoutRematerialization::hoistConvertOnTopOfExtOrBroadcast() {
  // Go through each ConvertLayoutOp.
  SmallVector<ConvertLayoutOp> convertOps;
  funcOp.walk(
      [&](ConvertLayoutOp convertOp) { convertOps.push_back(convertOp); });
  for (ConvertLayoutOp convertOp : convertOps) {
    hoistConvertOnTopOfExtOrBroadcast(convertOp);
    if (!opToDelete.contains(convertOp)) {
      // If the conversion didn't get removed, consider it for reuse in future
      // backward slices.
      addRematValue(convertOp.getSrc(), convertOp.getType().getEncoding(),
                    convertOp.getResult());
    }
  }
}

void LayoutRematerialization::hoistConvertIntoConditionals() {
  // Go through each ConvertLayoutOp.
  SmallVector<ConvertLayoutOp> convertOps;
  funcOp.walk(
      [&](ConvertLayoutOp convertOp) { convertOps.push_back(convertOp); });
  for (ConvertLayoutOp convertOp : convertOps) {
    hoistConvertIntoConditionals(convertOp);
    if (!opToDelete.contains(convertOp)) {
      // If the conversion didn't get removed, consider it for reuse in future
      // backward slices.
      addRematValue(convertOp.getSrc(), convertOp.getType().getEncoding(),
                    convertOp.getResult());
    }
  }
}

static bool isExpensiveMathOp(Operation *op) {
  // These operations are either multiple instructions or have throughput
  // lower than 16 according to the arithmetic instructions table in:
  // https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#arithmetic-instructions
  return isa<arith::DivFOp, math::ErfcOp, math::SinhOp, math::CoshOp,
             math::TanhOp, math::AsinhOp, math::AcoshOp, math::AtanhOp,
             math::CtPopOp, math::CountLeadingZerosOp,
             math::CountTrailingZerosOp, math::ExpOp, math::Exp2Op,
             math::ExpM1Op, math::LogOp, math::Log2Op, math::Log10Op,
             math::Log1pOp, math::SinOp, math::CosOp, math::TanOp, math::AsinOp,
             math::AcosOp, math::AtanOp, math::Atan2Op, math::PowFOp,
             math::SqrtOp, math::RsqrtOp, math::ErfOp, math::CbrtOp>(op);
}

static int64_t getByteCount(Value result, int64_t minElementCount = 0,
                            int64_t minBitWidth = 0) {
  int64_t elementCount = 0;
  int64_t dtypeBitWidth = 0;
  if (auto tensorTy = dyn_cast<RankedTensorType>(result.getType())) {
    elementCount = tensorTy.getNumElements();
    auto elemType = tensorTy.getElementType();
    if (elemType.isIntOrFloat()) {
      dtypeBitWidth = elemType.getIntOrFloatBitWidth();
    }
  }
  if (elementCount < minElementCount) {
    elementCount = minElementCount;
  }
  if (dtypeBitWidth < minBitWidth) {
    dtypeBitWidth = minBitWidth;
  }
  return (elementCount * dtypeBitWidth) >> 3;
}

void LayoutRematerialization::backwardRematerialization(
    ConvertLayoutOp convertOp) {
#ifdef __TLE__
  if (isTleExplicitConvertLayoutOp(convertOp))
    return;
#endif // __TLE__
  // DotOperand is hoisted by hoistDotOperand
  RankedTensorType targetType = convertOp.getType();
  if (isa<DotOperandEncodingAttr>(targetType.getEncoding()))
    return;
  Value oldV = convertOp.getSrc();
  LDBG("check backward remat with source " << oldV << " encoding "
                                           << targetType.getEncoding());
  // Check to see if there are existing remat'ed values for the pair of oldValue
  // and encoding. Make sure it dominates the current conversion.
  Value newV = getRematValue(oldV, targetType.getEncoding());
  if (newV && domInfo.properlyDominates(newV, convertOp)) {
    // Replace it with the remat'ed value.
    convertOp.replaceAllUsesWith(newV);
    opToDelete.insert(convertOp);
    LDBG("found remat'ed value" << newV);
    return;
  }

  // 1. Take a backward slice of all the tensor dependencies that can be
  // rematerialized.
  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  LogicalResult result = getRematerializableSlice(
      convertOp.getSrcMutable(), targetType.getEncoding(), slice, layout,
      nullptr, kMaxRematSliceSize);
  if (result.failed()) {
    LDBG("  getRematerializableSlice failed");
    return;
  }

  // 2. Determine whether rematerialisation is beneficial.

  // Identify all operations in the slice
  SetVector<Operation *> sliceOps;
  for (Value v : slice) {
    if (Operation *op = v.getDefiningOp()) {
      sliceOps.insert(op);
    }
  }

  // Compute single-use operations
  DenseMap<Operation *, bool> isSingleUse;
  std::function<bool(Operation *)> isOpSingleUse;
  isOpSingleUse = [&](Operation *op) -> bool {
    // lookup in memoization array:
    auto it = isSingleUse.find(op);
    if (it != isSingleUse.end()) {
      return it->second;
    }

    bool singleUse = true;

    for (Value result : op->getResults()) {
      for (Operation *user : result.getUsers()) {
        if (user == convertOp) {
          continue;
        }
        if (sliceOps.contains(user)) {
          if (!isOpSingleUse(user)) {
            singleUse = false;
            break;
          }
        } else {
          singleUse = false;
          break;
        }
      }
      if (!singleUse) {
        break;
      }
    }

    // insert into memoization array:
    isSingleUse[op] = singleUse;
    return singleUse;
  };

  // Measure the number of bytes that we're manipulating with the
  // ConvertLayoutOp. We pessimistically assume that we round-trip
  // through shared memory and that we cannot vectorise sub-register
  // loads/stores, so we set a minimum element count of 32 (the warp
  // size and number of shared memory banks) and minimum bitwidth of
  // 32 (the width per bank of the shared memory load/store unit).
  int64_t convertLayoutBytes = getByteCount(convertOp.getSrc(), 32, 32);

  // We measure costs in standardised milli-SM-cycles. The smem load
  // and store each cost 8 * convertLayoutBytes, and then we double
  // it to account for extra cost due to synchronisation.
  int64_t convertLayoutCost = 32 * convertLayoutBytes;
  int64_t rematerialisationCost = 0;

  // Evaluate single-use status for every operation in slice
  for (Operation *op : sliceOps) {
    auto dialect = op->getDialect();
    if (isOpSingleUse(op)) {
      // when we rematerialise, this operation does not get duplicated
      // so it does not contribute to our cost model:
      continue;
    } else if (isa<arith::ConstantOp>(op)) {
      // special-case: arith.constant has zero cost
      continue;
    } else if (isa<LoadOp>(op) || isa<LocalLoadOp>(op)) {
      // optimistically assume L1-cached:
      for (Value result : op->getResults()) {
        rematerialisationCost += 8 * getByteCount(result);
      }
    } else if (isa<arith::ArithDialect, math::MathDialect>(dialect)) {
      // this is an arithmetic operation; we distinguish between cheap
      // operations (such as floating point add/mul which can be fused
      // as halves of a single-cycle FMA instruction) and expensive
      // operations which use the special function unit and/or involve
      // multiple instructions.
      int64_t multiplier = isExpensiveMathOp(op) ? 8 : 1;
      for (Value result : op->getResults()) {
        rematerialisationCost += multiplier * getByteCount(result);
      }
    } else if (isa<ReduceOp>(op)) {
      // Reduce op introduce much cost.
      auto reduceOp = dyn_cast<ReduceOp>(op);
      ReduceOpHelper helper(reduceOp);
      if (!helper.isAssociative()) {
        // We shouldn't rematerize a no associative reduce op if it has multiple
        // use chain.
        LDBG("  skipped rematerialization due to non-associative reduce in the "
             "slice");
        return;
      }
      rematerialisationCost += helper.getIntraWarpSizeWithUniqueData();
      rematerialisationCost += 8 * helper.getInterWarpSizeWithUniqueData();
    }
  }

  LLVM_DEBUG({
    DBGS() << "  convert layout cost: " << convertLayoutCost << "\n";
    DBGS() << "  rematerialisation cost: " << rematerialisationCost << "\n";
  });

  if (rematerialisationCost > convertLayoutCost) {
    LDBG("  skipped rematerialization due to higher cost");
    return;
  }

  LLVM_DEBUG({
    DBGS() << "  remat convert op " << convertOp << '\n';
    for (Value v : slice)
      DBGS() << "    " << v << '\n';
  });

  // 3. Rewrite the slice.
  rewriteSlice(slice, layout, convertOp);
}

void LayoutRematerialization::hoistConvertDotOperand() {
  // Go through each ConvertLayoutOp.
  SmallVector<ConvertLayoutOp> convertOps;
  funcOp.walk(
      [&](ConvertLayoutOp convertOp) { convertOps.push_back(convertOp); });
  for (ConvertLayoutOp convertOp : convertOps) {
    hoistConvertDotOperand(convertOp);
    if (!opToDelete.contains(convertOp)) {
      // If the conversion didn't get removed, consider it for reuse in future
      // backward slices.
      addRematValue(convertOp.getSrc(), convertOp.getType().getEncoding(),
                    convertOp.getResult());
    }
  }
}

void LayoutRematerialization::hoistConvertDotOperand(
    ConvertLayoutOp convertOp) {
#ifdef __TLE__
  if (isTleExplicitConvertLayoutOp(convertOp))
    return;
#endif // __TLE__
  auto targetType = convertOp.getType();
  // The pass is targeted to MMA dot operands

  auto canBePipelined = [&](ConvertLayoutOp convertOp) {
    // FIXME: Check that the parent is a for loop
    auto parent = convertOp->getParentOp();
    if (!parent)
      return false;

    // Find all the dot-like ops in the for loop that have a dot operand
    // encoding on the lhs and check if any of them post-dominates the load +
    // cvt
    SmallVector<Operation *> dotLikeOps;
    parent->walk([&](Operation *op) {
      if (!isa<mlir::triton::DotOpInterface>(op))
        return;
      auto opType = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      if (!opType)
        return;
      auto dotEnc = dyn_cast<DotOperandEncodingAttr>(opType.getEncoding());
      if (!dotEnc)
        return;
      if (isa<MmaEncodingTrait>(dotEnc.getParent()))
        dotLikeOps.push_back(op);
    });
    if (dotLikeOps.empty())
      return false;
    return llvm::any_of(dotLikeOps, [&](Operation *dot) {
      return postDomInfo.postDominates(dot, convertOp);
    });
  };

  // We move convert #dot_operand next to their loads. This is done
  // so that it's then easy to pipeline these loads
  if (!canBePipelined(convertOp))
    return;

  // We hoist over any operation that can be done without data movement between
  // threads We do views and elementwise pure ops for now
  auto noDataMovement = [](Operation *op) {
#ifdef __TLE__
    if (isTleExplicitConvertLayoutOp(op))
      return false;
#endif // __TLE__
    return (op->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(op)) ||
           isa<BroadcastOp, Fp4ToFpOp, ConvertLayoutOp, UpcastFpOpInterface>(
               op) ||
           isView(op);
  };
  // Stop the slice as soon as we find an operation that cannot be done without
  // data movement between threads
  auto stop = std::not_fn(noDataMovement);

  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  // Set-up the conversion "cache"
  LogicalResult result = getConvertBackwardSlice(
      convertOp.getSrcMutable(), targetType.getEncoding(), slice, layout, stop);
  if (result.failed())
    return;

  IRMapping mapping;
  OpBuilder builder(convertOp.getContext());
  SetVector<Value> innerSlice;
  for (Value v : slice) {
    if (!v.getDefiningOp()) {
      LLVM_DEBUG(
          { DBGS() << "  Block arguments not supported. Got " << v << "\n"; });
      return;
    }

    // We expect the leaves of the slice to be Load, DescriptorLoad or
    // arith::Constant This could be generalised if necessary
    if (!isa<LoadOp, DescriptorLoadOp>(v.getDefiningOp())) {
      auto op = v.getDefiningOp();
      if (isa<arith::ConstantOp>(op) || noDataMovement(op)) {
        innerSlice.insert(v);
        continue;
      } else {
        LLVM_DEBUG({
          DBGS() << "  Leaves must be Load, DescriptorLoad or Constant. Got "
                 << v << "\n";
        });
        return;
      }
    }
    Operation *loadOp = v.getDefiningOp();
    builder.setInsertionPointAfter(loadOp);
    auto type = dyn_cast<RankedTensorType>(loadOp->getResult(0).getType());
    if (!type)
      continue;
    auto newType = type.cloneWithEncoding(layout[loadOp->getResult(0)]);
    auto newConvertOp = ConvertLayoutOp::create(builder, convertOp.getLoc(),
                                                newType, loadOp->getResult(0));
    mapping.map(loadOp->getResult(0), newConvertOp.getResult());
  }

  if (innerSlice.empty()) {
    return;
  }

  LLVM_DEBUG({
    DBGS() << "  Hoisting " << convertOp << '\n';
    for (Value v : innerSlice)
      DBGS() << "    " << v << '\n';
  });

  rewriteSlice(innerSlice, layout, convertOp, mapping);
}

// For convert left we try to hoist them above type extension to reduce the cost
// of the convert.
void LayoutRematerialization::hoistConvertOnTopOfExtOrBroadcast(
    ConvertLayoutOp convertOp) {
#ifdef __TLE__
  if (isTleExplicitConvertLayoutOp(convertOp))
    return;
#endif // __TLE__
  // DotOperand is hoisted by hoistDotOperand
  RankedTensorType targetType = convertOp.getType();
  if (isa<DotOperandEncodingAttr>(targetType.getEncoding()))
    return;

  auto isExtOrBroadcastOp = [](Operation *op) {
    if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::ExtFOp, BroadcastOp,
            ExpandDimsOp>(op)) {
      return true;
    }
    if (auto fpToFpOp = dyn_cast<FpToFpOp>(op)) {
      auto srcType = cast<RankedTensorType>(fpToFpOp.getOperand().getType());
      return getElementBitWidth(srcType) <
             getElementBitWidth(cast<RankedTensorType>(fpToFpOp.getType()));
    }
    return false;
  };
  // 1. Take a backward slice of all the tensor dependencies.
  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  LogicalResult result = getRematerializableSlice(
      convertOp.getSrcMutable(), targetType.getEncoding(), slice, layout,
      isExtOrBroadcastOp, kMaxRematSliceSize);
  if (result.failed())
    return;

  Operation *extOrBroadcastOp = nullptr;
  unsigned sliceSize = slice.size();
  for (unsigned i = 0; i < sliceSize; i++) {
    Value v = slice[i];
    Operation *op = v.getDefiningOp();
    if (!op || !isExtOrBroadcastOp(op))
      continue;

    Attribute srcEncoding = inferSrcEncoding(op, layout[v]);
    if (!srcEncoding)
      return;

    // If we can rematerialize the rest of the ext slice we can ignore this ext
    // as it won't need a convert.
    if (succeeded(getRematerializableSlice(op->getOpOperand(0), srcEncoding,
                                           slice, layout, nullptr,
                                           kMaxRematSliceSize)))
      continue;

    // Only apply it if there is a single ext op otherwise we would have to
    // duplicate the convert.
    if (extOrBroadcastOp != nullptr)
      return;
    extOrBroadcastOp = op;
  }

  if (extOrBroadcastOp == nullptr)
    return;
  Attribute dstEncoding = layout[extOrBroadcastOp->getResult(0)];
  Attribute srcEncoding = inferSrcEncoding(extOrBroadcastOp, dstEncoding);
  if (!srcEncoding)
    return;
  // Move the convert before the ext op and rewrite the slice.
  OpBuilder builder(extOrBroadcastOp);
  auto tensorType =
      cast<RankedTensorType>(extOrBroadcastOp->getOperand(0).getType());
  auto newType = tensorType.cloneWithEncoding(srcEncoding);
  auto newConvertOp = ConvertLayoutOp::create(
      builder, convertOp.getLoc(), newType, extOrBroadcastOp->getOperand(0));
  Operation *newExtOrBroadcast = builder.clone(*extOrBroadcastOp);
  newExtOrBroadcast->setOperand(0, newConvertOp.getResult());
  auto oldExtOrBroadcastType =
      cast<RankedTensorType>(extOrBroadcastOp->getResult(0).getType());
  Type newExtOrBroadcastType =
      oldExtOrBroadcastType.cloneWithEncoding(dstEncoding);
  newExtOrBroadcast->getResult(0).setType(newExtOrBroadcastType);
  IRMapping mapping;
  mapping.map(extOrBroadcastOp->getResult(0), newExtOrBroadcast->getResult(0));
  slice.remove(extOrBroadcastOp->getResult(0));
  // 3. Rewrite the slice.
  rewriteSlice(slice, layout, convertOp, mapping);
}

void LayoutRematerialization::hoistConvertIntoConditionals(
    ConvertLayoutOp convertOp) {
#ifdef __TLE__
  if (isTleExplicitConvertLayoutOp(convertOp))
    return;
#endif // __TLE__
  // Take the backward slice of tensor dependencies rooted at the conversion,
  // stopping at conditionals. This subslice is used to initialize the analysis.
  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  auto isIfOp = [](Operation *op) { return isa<scf::IfOp>(op); };
  if (failed(getRematerializableSlice(convertOp.getSrcMutable(),
                                      convertOp.getType().getEncoding(), slice,
                                      layout, isIfOp, kMaxRematSliceSize)))
    return;

  // These are the conditional edges above which conversions should be hoisted.
  // The value represents the `scf.if` op result and the operand represents the
  // edge into one of the branches.
  SmallVector<std::pair<Value, OpOperand *>> hoistAbove;

  // The list of `scf.if` op results in the slice that are not rematerializable.
  // Hoisting is terminated at these values.
  SmallVector<OpResult> terminals;

  // This loop recurses through the subslices of the backwards dependencies, so
  // re-query the size of `slice`.
  for (unsigned i = 0; i != slice.size(); ++i) {
    Value v = slice[i];
    auto ifOp = v.getDefiningOp<scf::IfOp>();
    if (!ifOp)
      continue;

    Attribute rootLayout = layout.at(v);
    unsigned resIdx = cast<OpResult>(v).getResultNumber();

    // Take the backward slice along each branch.
    auto thenYield =
        cast<scf::YieldOp>(ifOp.getThenRegion().front().getTerminator());
    auto elseYield =
        cast<scf::YieldOp>(ifOp.getElseRegion().front().getTerminator());

    OpOperand &thenRes = thenYield.getResultsMutable()[resIdx];
    OpOperand &elseRes = elseYield.getResultsMutable()[resIdx];

    auto newSlice = slice;
    auto newLayout = layout;

    LogicalResult thenResult = getRematerializableSlice(
        thenRes, rootLayout, newSlice, newLayout, isIfOp, kMaxRematSliceSize);
    LogicalResult elseResult = getRematerializableSlice(
        elseRes, rootLayout, newSlice, newLayout, isIfOp, kMaxRematSliceSize);

    // If propagation across both edges of this conditional succeeded, then we
    // don't need to hoist across it. Merge into the current slice.
    if (succeeded(thenResult) && succeeded(elseResult)) {
      slice = std::move(newSlice);
      layout = std::move(newLayout);
      continue;
    }

    // If propagation across both edges failed, then this conditional
    // terminates backwards rematerialization.
    if (failed(thenResult) && failed(elseResult)) {
      terminals.push_back(cast<OpResult>(v));
      continue;
    }

    // Only hoist into conditionals inside loops. The assumption is that an if
    // inside a loop executes fewer than the total number of loop iterations,
    // making this hoist profitable.
    if (!isa<scf::ForOp>(ifOp->getParentOp())) {
      terminals.push_back(cast<OpResult>(v));
      continue;
    }

    slice = std::move(newSlice);
    layout = std::move(newLayout);
    // The layout conversion can be rematerialized along one edge but not the
    // other. We can hoist the conversion into the other branch. Push this
    // into the subslice list for analysis.
    if (succeeded(thenResult)) {
      hoistAbove.emplace_back(v, &elseRes);
    } else {
      hoistAbove.emplace_back(v, &thenRes);
    }
  }

  // Exit early if there is nothing to do.
  if (hoistAbove.empty())
    return;

  // Rematerialize failed hoists right before the condtional, and hoist those
  // that succeeded into the branch and then rewrite the slice.
  IRMapping mapping;
  auto hoistRemat = [&](OpBuilder &b, Value v, Attribute encoding) {
    auto tensorType = cast<RankedTensorType>(v.getType());
    auto newType = tensorType.cloneWithEncoding(encoding);
    Value newCvt = ConvertLayoutOp::create(b, convertOp.getLoc(), newType, v);

    mapping.map(v, newCvt);
    slice.remove(v);
  };
  for (Value v : terminals) {
    OpBuilder b(v.getContext());
    b.setInsertionPointAfter(v.getDefiningOp());
    hoistRemat(b, v, layout.at(v));
  }
  for (auto [result, edge] : hoistAbove) {
    OpBuilder b(edge->getOwner());
    hoistRemat(b, edge->get(), layout.at(result));
  }
  rewriteSlice(slice, layout, convertOp, mapping);
}

bool supportsAxisInfoAnalysis(ModuleOp module) {
  auto target = module->getAttrOfType<StringAttr>("ttg.target");
  return target && target.getValue().starts_with("musa:");
}

bool backwardRematerialization(ModuleOp module) {
  bool changed = false;
  std::unique_ptr<ModuleAxisInfoAnalysis> axisInfoAnalysis;
  if (supportsAxisInfoAnalysis(module))
    axisInfoAnalysis = std::make_unique<ModuleAxisInfoAnalysis>(module);
  module.walk([&](FuncOp funcOp) {
    LayoutRematerialization layoutRemat(funcOp, axisInfoAnalysis.get());
    changed |= layoutRemat.backwardRematerialization();
    layoutRemat.cleanup();
  });
  return changed;
}

#ifdef __TLE__
bool retargetTleSqmmaStores(ModuleOp module) {
  bool changed = false;
  SmallVector<StoreOp> stores;
  module.walk([&](StoreOp store) { stores.push_back(store); });
  for (StoreOp store : stores) {
    if (!store || !store->getBlock())
      continue;
    if (getTleExplicitMemoryEncoding(store))
      continue;
    auto valueConvert = store.getValue().getDefiningOp<ConvertLayoutOp>();
    if (!valueConvert)
      continue;
    if (isTleExplicitConvertLayoutOp(valueConvert))
      continue;
    auto targetTy = dyn_cast<RankedTensorType>(valueConvert.getSrc().getType());
    if (!targetTy || !targetTy.getEncoding())
      continue;
    if (!isa<MUSASqmmaEncodingAttr>(targetTy.getEncoding()))
      continue;

    auto ptrTy = dyn_cast<RankedTensorType>(store.getPtr().getType());
    if (!ptrTy || ptrTy.getShape() != targetTy.getShape())
      continue;
    OpBuilder builder(store);
    auto nativePtrTy = ptrTy.cloneWithEncoding(targetTy.getEncoding());
    Value nativePtr = ConvertLayoutOp::create(builder, store.getLoc(),
                                              nativePtrTy, store.getPtr());
    store.getPtrMutable().assign(nativePtr);
    store.getValueMutable().assign(valueConvert.getSrc());
    if (Value oldMask = store.getMask()) {
      auto maskTy = cast<RankedTensorType>(oldMask.getType());
      auto nativeMaskTy = maskTy.cloneWithEncoding(targetTy.getEncoding());
      Value nativeMask = ConvertLayoutOp::create(builder, store.getLoc(),
                                                 nativeMaskTy, oldMask);
      store.getMaskMutable().assign(nativeMask);
    }
    if (valueConvert->use_empty())
      valueConvert.erase();
    changed = true;
  }

  return changed;
}
#endif // __TLE__

void hoistConvert(ModuleOp module) {
  SmallVector<ConvertLayoutOp> convertOps;
  module.walk([](FuncOp funcOp) {
    LayoutRematerialization layoutRemat(funcOp);
    layoutRemat.hoistConvertOnTopOfExtOrBroadcast();
    layoutRemat.cleanup();

    layoutRemat = LayoutRematerialization(funcOp);
    layoutRemat.hoistConvertIntoConditionals();
    layoutRemat.cleanup();

    layoutRemat = LayoutRematerialization(funcOp);
    layoutRemat.hoistConvertDotOperand();
    layoutRemat.cleanup();
  });
}
} // namespace

class TritonGPURemoveLayoutConversionsPass
    : public impl::TritonGPURemoveLayoutConversionsBase<
          TritonGPURemoveLayoutConversionsPass> {
public:
  // Cleanup convert ops.
  void cleanupConvertOps() {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();
    RewritePatternSet cleanUpPatterns(context);
    ConvertLayoutOp::getCanonicalizationPatterns(cleanUpPatterns, context);
    if (applyPatternsGreedily(m, std::move(cleanUpPatterns)).failed()) {
      signalPassFailure();
    }

    LLVM_DEBUG({
      DBGS() << "Module after canonicalizing:\n";
      m.dump();
    });
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    // 1. Propagate layout forward starting from "anchor" ops.
    m.walk([](FuncOp funcOp) {
      LayoutPropagation layoutPropagation(funcOp);
      layoutPropagation.initAnchorLayout();
      layoutPropagation.propagateLayout();
      layoutPropagation.resolveConflicts();
      layoutPropagation.rewrite();
    });

    LLVM_DEBUG({
      DBGS() << "Module after propagating layouts forward:\n";
      m.dump();
    });

    cleanupConvertOps();

    bool changed = false;
    do {
      changed = false;
      // 2. For remaining convert ops, try to rematerialize the slice of
      // producer operation to avoid having to convert.
      changed = backwardRematerialization(m);
      LLVM_DEBUG({
        DBGS() << "Module after backward remat:\n";
        m.dump();
      });

      // Cleanup dummy converts created during backward remat.
      cleanupConvertOps();
#ifdef __TLE__
      if (m->hasAttr("tle.enable_encoding_rematerialization")) {
        changed |= retargetTleSqmmaStores(m);
        cleanupConvertOps();
      }
#endif // __TLE__
    } while (changed);
    // 3. For remaining converts, try to hoist them above cast generating larger
    // size types in order to reduce the cost of the convert op.
    hoistConvert(m);
    LLVM_DEBUG({
      DBGS() << "Module after hoisting converts:\n";
      m.dump();
    });

    // 4. Apply clean up patterns to remove remove dead convert and dead code
    // generated by the previous transformations.
    RewritePatternSet cleanUpPatterns2(context);
    populateForOpDeadArgumentElimination(cleanUpPatterns2);
    scf::ForOp::getCanonicalizationPatterns(cleanUpPatterns2, context);
    scf::IfOp::getCanonicalizationPatterns(cleanUpPatterns2, context);
    ConvertLayoutOp::getCanonicalizationPatterns(cleanUpPatterns2, context);
    if (applyPatternsGreedily(m, std::move(cleanUpPatterns2)).failed()) {
      signalPassFailure();
    }
    LLVM_DEBUG({
      DBGS() << "Module after final cleanups:\n";
      m.dump();
    });
  }
};

} // namespace mlir::triton::gpu
#endif // __FLAGTREE_RLC_ENHANCE__
