#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "TritonHCUGPUTransforms/Passes.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/Support/Debug.h"

// InThreadTranspose pass optimizes inefficient
// tt.load->ttg.local_store->ttg.local_load chains.
//
// For details please look pass description in
// TritonHCUGPUTransforms/Passes.td

#define DEBUG_TYPE "tritonhcugpu-in-thread-transpose"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttag = mlir::triton::hcugpu;

namespace mlir {

#define GEN_PASS_DEF_TRITONHCUGPUINTHREADTRANSPOSE
#include "TritonHCUGPUTransforms/Passes.h.inc"

namespace {

static Type replaceEncoding(Type type, Attribute encoding) {
  RankedTensorType tensorType = cast<RankedTensorType>(type);
  return RankedTensorType::get(tensorType.getShape(),
                               tensorType.getElementType(), encoding);
}

/// Replace load encoding with given one.
///
/// This functions converts load inputs to given one
/// and replaces old load with new:
///
///   %load_val = tt.load %addr : #blocked
///
/// converts to:
///
///   %addr_new = ttg.convert_layout %addr : #blocked -> #new_blocked
///   %load_val_new = tt.load %addr_new : #new_blocked
///   %load_val = ttg.convert_layout %load_val_new : #new_blocked -> #blocked
///
/// \param rewriter
/// \param encoding new encoding
/// \param load tt.load operation to replace
void refineGlobalLoadLayout(PatternRewriter &rewriter, Attribute encoding,
                            tt::LoadOp load) {
  auto loc = load->getLoc();
  rewriter.setInsertionPoint(load);
  // Convert operands
  SmallVector<Value, 4> newArgs;
  for (auto operand : load->getOperands()) {
    auto tensorType = dyn_cast<RankedTensorType>(operand.getType());
    if (tensorType) {
      Type newType = replaceEncoding(tensorType, encoding);
      newArgs.push_back(
          ttg::ConvertLayoutOp::create(rewriter, loc, newType, operand));
    } else {
      newArgs.push_back(operand);
    }
  }

  // Construct new load with the new encoding
  auto attrs = load->getAttrs();
  auto newLoad = tt::LoadOp::create(rewriter, loc, newArgs, attrs);

  // Cast the results back to the original layout
  auto loadType = load.getType();
  Value newResult = newLoad.getResult();
  rewriter.replaceOpWithNewOp<ttg::ConvertLayoutOp>(load, loadType, newResult);
}

void transposeInRegsitersBeforeStoreInLocalMemory(
    PatternRewriter &rewriter, Operation *memStoreOp,
    ArrayRef<int64_t> loadShape, ttg::BlockedEncodingAttr newLoadEncoding) {
  assert((mlir::isa<ttg::LocalAllocOp, ttg::LocalStoreOp>(memStoreOp)));
  // skip local_alloc with zero arguments
  if (memStoreOp->getNumOperands() == 0)
    return;
  auto data = memStoreOp->getOperand(0);
  rewriter.setInsertionPoint(memStoreOp);

  auto transposedLayout =
      ttag::InThreadTransposeOp::deduceOutputLayout(loadShape, newLoadEncoding);
  auto transposedEncoding =
      ttg::LinearEncodingAttr::get(memStoreOp->getContext(), transposedLayout);

  auto loc = memStoreOp->getLoc();
  auto newLoadType = replaceEncoding(data.getType(), newLoadEncoding);
  auto nonTransposed =
      ttg::ConvertLayoutOp::create(rewriter, loc, newLoadType, data);

  auto transposedType = replaceEncoding(data.getType(), transposedEncoding);
  auto inThreadTransposed = ttag::InThreadTransposeOp::create(
      rewriter, loc, transposedType, nonTransposed);
  rewriter.startOpModification(memStoreOp);
  memStoreOp->setOperand(0, inThreadTransposed);
  rewriter.finalizeOpModification(memStoreOp);
}

Attribute createNewSharedEncoding(RankedTensorType operandType) {
  auto ctx = operandType.getContext();
  auto dotOperandEnc =
      cast<ttg::DotOperandEncodingAttr>(operandType.getEncoding());
  auto ctaLayout = ttg::getCTALayout(dotOperandEnc);
  auto bitWidth = operandType.getElementTypeBitWidth();
  SmallVector<unsigned> order{1, 0};
  if (dotOperandEnc.getOpIdx() == 1)
    std::swap(order[0], order[1]);

  auto tempAttr = ttg::SwizzledSharedEncodingAttr::get(
      ctx, dotOperandEnc, operandType.getShape(), order, ctaLayout, bitWidth,
      /*needTrans=*/false);

  auto sharedVec = tempAttr.getVec();
  auto perPhase = tempAttr.getPerPhase();
  auto maxPhase = tempAttr.getMaxPhase();

  auto newSharedEnc = ttg::AMDRotatingSharedEncodingAttr::get(
      ctx, sharedVec, perPhase, maxPhase, order, ctaLayout);

  return newSharedEnc;
}

void changeSharedEncoding(PatternRewriter &rewriter, Value memVal,
                          Attribute newEncoding) {
  auto originalType = cast<ttg::MemDescType>(memVal.getType());
  auto sharedEnc =
      dyn_cast<ttg::SwizzledSharedEncodingAttr>(originalType.getEncoding());
  // Already transformed this value
  if (!sharedEnc)
    return;

  auto newType = ttg::MemDescType::get(
      originalType.getShape(), originalType.getElementType(), newEncoding,
      originalType.getMemorySpace(), originalType.getMutableMemory());
  auto parentOp = memVal.getParentBlock()->getParentOp();
  rewriter.startOpModification(parentOp);
  memVal.setType(newType);
  rewriter.finalizeOpModification(parentOp);
}

/// Structure describes operations involved in tt.load -> ttg.local_store op
/// chain
struct GlobalToSharedMemoryOpChain {
  SetVector<tt::LoadOp> globalLoads;
  // list of localAllocOp and localStoreOp operations
  SetVector<Operation *> localAllocStores;
  // list of all localLoadOp readers sharing this LDS allocation
  SetVector<ttg::LocalLoadOp> localLoads;
  // list of MemDescIndexOp, control flow results and block operands
  SmallVector<Value> sharedMemVals;
};

FailureOr<SmallVector<Value>>
traverseCFForValueDefs(Value val, SetVector<Value> &visitedVals);

FailureOr<SmallVector<Value>>
traverseIncomingDefs(ValueRange first, ValueRange second, unsigned argIdx,
                     SetVector<Value> &visitedVals) {
  if (argIdx >= first.size() || argIdx >= second.size())
    return failure();
  auto defs = traverseCFForValueDefs(first[argIdx], visitedVals);
  auto other = traverseCFForValueDefs(second[argIdx], visitedVals);
  if (failed(defs) || failed(other))
    return failure();
  defs->append(*other);
  return defs;
}

FailureOr<SmallVector<Value>>
traverseRegionBranchOpForDefs(RegionBranchOpInterface regionBranch,
                              unsigned argIdx, SetVector<Value> &visitedVals) {
  if (auto ifOp = dyn_cast<scf::IfOp>(regionBranch.getOperation())) {
    auto thenYield = ifOp.thenYield();
    auto elseYield = ifOp.elseYield();
    if (!thenYield || !elseYield)
      return failure();
    return traverseIncomingDefs(thenYield->getOperands(),
                                elseYield->getOperands(), argIdx, visitedVals);
  }
  // A zero-trip loop returns the initial values.
  if (auto forOp = dyn_cast<scf::ForOp>(regionBranch.getOperation()))
    return traverseIncomingDefs(forOp.getBody()->getTerminator()->getOperands(),
                                forOp.getInitArgs(), argIdx, visitedVals);
  if (auto whileOp = dyn_cast<scf::WhileOp>(regionBranch.getOperation())) {
    auto args = whileOp.getConditionOp().getArgs();
    if (argIdx >= args.size())
      return failure();
    return traverseCFForValueDefs(args[argIdx], visitedVals);
  }
  return failure();
}

/// For a given value, traverse the control flow graph yield structure to find
/// all initial source operations.
///
/// If val is a result of operation, return definingOp.
/// If val is a result of some control flow operation or block argument,
/// traverse control flow instructions.
FailureOr<SmallVector<Value>>
traverseCFForValueDefs(Value val, SetVector<Value> &visitedVals) {
  if (visitedVals.contains(val))
    return SmallVector<Value>{};
  visitedVals.insert(val);
  LDBG("    traverseCFForValueDefs processing " << val);
  auto attachValue =
      [val](
          FailureOr<SmallVector<Value>> res) -> FailureOr<SmallVector<Value>> {
    if (failed(res))
      return failure();
    SmallVector<Value> result(std::move(res.value()));
    result.push_back(val);
    return result;
  };

  // traverse inside CFG operation
  if (auto regionBranch = val.getDefiningOp<RegionBranchOpInterface>()) {
    auto resId = cast<OpResult>(val).getResultNumber();
    return attachValue(
        traverseRegionBranchOpForDefs(regionBranch, resId, visitedVals));
  }

  // if val is not a CFG op and not a block argument, it is a "normal" operation
  if (!isa<BlockArgument>(val)) {
    return SmallVector<Value>{val};
  }
  auto blockArg = dyn_cast<BlockArgument>(val);
  Block *block = blockArg.getOwner();

  // Get parent operation (e.g., scf.for, scf.if, scf.while)
  Operation *parentOp = block->getParentOp();
  if (!parentOp) {
    LDBG("    block without parent op, can not analyze further");
    return failure();
  }

  // If block belongs to a function, stop tracking (function arguments)
  if (isa<tt::FuncOp>(parentOp)) {
    LDBG("    can not traverse def-use chains, found function argument");
    return failure();
  }

  // Traverse outside CFG operations
  unsigned argIdx = blockArg.getArgNumber();
  if (auto forOp = dyn_cast<scf::ForOp>(parentOp)) {
    if (argIdx < forOp.getNumInductionVars())
      return attachValue(
          traverseCFForValueDefs(forOp.getLowerBound(), visitedVals));
    argIdx -= forOp.getNumInductionVars();
  }
  // Only the before region takes initial values and the backedge. The after
  // region receives the same condition arguments as the while results.
  if (auto whileOp = dyn_cast<scf::WhileOp>(parentOp);
      whileOp && blockArg.getParentRegion() == &whileOp.getBefore())
    return attachValue(traverseIncomingDefs(whileOp.getYieldOp()->getOperands(),
                                            whileOp.getInits(), argIdx,
                                            visitedVals));
  if (auto branch = dyn_cast<RegionBranchOpInterface>(parentOp))
    return attachValue(
        traverseRegionBranchOpForDefs(branch, argIdx, visitedVals));

  LDBG("    can not traverse def-use chains, unsupported control flow "
       "operation");
  return failure();
}

struct ForwardSearchAnalysis {
  SmallVector<Operation *> ops;
  SmallVector<Value> transitiveCF;
};

/// For a given value return all operations that uses it.
///
/// Traverses control flow instructions forward.
FailureOr<ForwardSearchAnalysis>
traverseCFForValueUses(Value val, SetVector<Value> &visitedVals) {
  if (visitedVals.contains(val))
    return ForwardSearchAnalysis{};
  visitedVals.insert(val);
  LDBG("    traverseCFForValueUses processing " << val);
  ForwardSearchAnalysis result;
  for (auto &use : val.getUses()) {
    auto user = use.getOwner();
    LDBG("      processing user " << *user);
    if (isa<tt::ReturnOp>(user)) {
      LDBG("    Reached return from function");
      return failure();
    }
    // process data flow directed outside of SCF operation
    if (isa<scf::YieldOp>(user)) {
      auto opIdx = use.getOperandNumber();
      auto parent = user->getParentOp();
      // traverse outbound data flow
      if (isa<scf::ForOp, scf::IfOp>(parent)) {
        auto parentResult = parent->getResult(opIdx);
        auto cfSearch = traverseCFForValueUses(parentResult, visitedVals);
        if (failed(cfSearch))
          return failure();
        result.ops.append(cfSearch.value().ops);
        result.transitiveCF.push_back(parentResult);
        result.transitiveCF.append(cfSearch.value().transitiveCF);
      }

      // traverse backward data flow, i.e. along loop backward CF
      if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
        int forBodyOperandIdx = opIdx + forOp.getNumInductionVars();
        auto blockArg = forOp.getBody()->getArgument(forBodyOperandIdx);
        auto cfSearch = traverseCFForValueUses(blockArg, visitedVals);
        if (failed(cfSearch))
          return failure();
        result.ops.append(cfSearch.value().ops);
        result.transitiveCF.push_back(blockArg);
        result.transitiveCF.append(cfSearch.value().transitiveCF);
      } else if (auto whileOp = dyn_cast<scf::WhileOp>(parent)) {
        auto condBlockArg = whileOp.getBeforeArguments()[opIdx];
        auto condBlockSearch =
            traverseCFForValueUses(condBlockArg, visitedVals);
        if (failed(condBlockSearch))
          return failure();
        result.ops.append(condBlockSearch.value().ops);
        result.transitiveCF.push_back(condBlockArg);
        result.transitiveCF.append(condBlockSearch.value().transitiveCF);
      } else if (auto ifOp = dyn_cast<scf::IfOp>(parent)) {
        // do nothing, there are no backward edges in scf::if
      } else {
        LDBG("    Reached unsupported CF operation in forward CF traversal");
        return failure();
      }
      continue;
    }
    // process data flow directed inside of SCF operation
    if (auto forOp = dyn_cast<scf::ForOp>(user)) {
      LDBG("      for op num operands: " << forOp.getNumOperands());
      LDBG("      for op body num operands: "
           << forOp.getBody()->getNumArguments());
      assert(use.getOperandNumber() >= forOp.getNumControlOperands());
      unsigned iterIdx = use.getOperandNumber() - forOp.getNumControlOperands();
      Value blockArg = forOp.getRegionIterArg(iterIdx);
      // A zero-trip loop forwards the init directly to the result.
      Value forResult = forOp.getResult(iterIdx);
      for (Value next : {blockArg, forResult}) {
        auto cfSearch = traverseCFForValueUses(next, visitedVals);
        if (failed(cfSearch))
          return failure();
        result.ops.append(cfSearch->ops);
        result.transitiveCF.push_back(next);
        result.transitiveCF.append(cfSearch->transitiveCF);
      }
      continue;
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(user)) {
      int blockArgIdx = use.getOperandNumber();
      auto condArg = whileOp.getBeforeArguments()[blockArgIdx];
      auto condSearch = traverseCFForValueUses(condArg, visitedVals);
      if (failed(condSearch))
        return failure();
      result.ops.append(condSearch.value().ops);
      result.transitiveCF.push_back(condArg);
      result.transitiveCF.append(condSearch.value().transitiveCF);
      continue;
    }
    if (auto condOp = dyn_cast<scf::ConditionOp>(user)) {
      // -1 because first operand is a condition predicate,
      // it is not forwarded to successor blocks
      int argIdx = use.getOperandNumber() - 1;
      // loop body
      auto whileOp = condOp.getParentOp<scf::WhileOp>();
      if (!whileOp) {
        LDBG("    can not traverse scf::ConditionOp successors");
        return failure();
      }
      // traverse loop body
      auto bodyArg = whileOp.getAfterArguments()[argIdx];
      auto bodySearch = traverseCFForValueUses(bodyArg, visitedVals);
      if (failed(bodySearch))
        return failure();
      result.ops.append(bodySearch.value().ops);
      result.transitiveCF.push_back(bodyArg);
      result.transitiveCF.append(bodySearch.value().transitiveCF);

      // traverse while results
      auto whileRes = whileOp.getResult(argIdx);
      auto whileSearch = traverseCFForValueUses(whileRes, visitedVals);
      if (failed(whileSearch))
        return failure();
      result.ops.append(whileSearch.value().ops);
      result.transitiveCF.push_back(whileRes);
      result.transitiveCF.append(whileSearch.value().transitiveCF);
      continue;
    }
    if (isa<scf::SCFDialect>(user->getDialect())) {
      LDBG("    can not traverse def-use chains, unsupported control flow "
           "operation");
      return failure();
    }
    result.ops.push_back(user);
  }
  return result;
}

/// Look for defining tt.load operations, hopping over control flow.
///
/// Fails unless every non-CF leaf producer along all paths is a tt.load so
/// rewriting global load layouts never leaves unmatched arithmetic producers.
FailureOr<SmallVector<tt::LoadOp>> findAllStrictDefiningLoads(Value val) {
  SetVector<Value> visitedVals;
  auto candidates = traverseCFForValueDefs(val, visitedVals);
  if (failed(candidates))
    return failure();
  SmallVector<tt::LoadOp> result;
  for (auto candidateValue : candidates.value()) {
    if (isa<BlockArgument>(candidateValue) ||
        candidateValue.getDefiningOp<RegionBranchOpInterface>())
      continue;
    auto loadOp = candidateValue.getDefiningOp<tt::LoadOp>();
    if (!loadOp)
      return failure();
    result.push_back(loadOp);
  }
  if (result.empty())
    return failure();
  return result;
}

/// Find all shared mem related operations reachable from given ttg.local_load
/// along shared memory data flow.
///
/// Traversal bypasses control flow operations.
///
/// Example of found operation network:
///
/// ttg.local_alloc -----x-------------------------> ttg.local_dealloc
///                      V
/// tt.load -> ttg.local_store -> ttg.memdesc_index -> ttg.local_load
///
/// \returns partially filled GlobalToSharedMemoryOpChain structure of failure.
FailureOr<GlobalToSharedMemoryOpChain>
findReachableSMemOps(ttg::LocalLoadOp root) {
  SetVector<Operation *> visitedOps;
  // Use separate sets for forward and backward search,
  // because we can visit one value in two directions
  SetVector<Value> visitedValsForward;
  SetVector<Value> visitedValsBackward;
  // breadth-first search for reachable opeations
  GlobalToSharedMemoryOpChain foundNetwork;
  SmallVector<Operation *> traversalStep{root};
  while (!traversalStep.empty()) {
    LDBG("begin new step in smem op analysis");
    SmallVector<Operation *> nextTraversalStep;
    for (auto candidate : traversalStep) {
      if (visitedOps.contains(candidate))
        continue;
      visitedOps.insert(candidate);
      LDBG("  processing in smem op analysis: " << *candidate);

      // Each smem operation could have at most 1 result and at most 1 memory
      // operand smemOperand is a smem operand of "candidate" operation
      // smemOutput is smem output of "candidate" operation
      Value smemOperand;
      Value smemOutput;
      if (isa<ttg::LocalAllocOp>(candidate)) {
        foundNetwork.localAllocStores.insert(candidate);
        smemOutput = candidate->getResult(0);
      } else if (isa<ttg::LocalStoreOp>(candidate)) {
        foundNetwork.localAllocStores.insert(candidate);
        smemOperand = candidate->getOperand(1);
      } else if (isa<ttg::MemDescIndexOp>(candidate)) {
        smemOutput = candidate->getResult(0);
        smemOperand = candidate->getOperand(0);
      } else if (auto localLoad = dyn_cast<ttg::LocalLoadOp>(candidate)) {
        foundNetwork.localLoads.insert(localLoad);
        smemOperand = candidate->getOperand(0);
      } else if (isa<ttg::LocalDeallocOp>(candidate)) {
        smemOperand = candidate->getOperand(0);
      } else if (isa<ttg::AsyncCopyGlobalToLocalOp,
                     tt::hcugpu::BufferLoadToLocalOp>(candidate)) {
        // InTheadTranspose cannot be used with direct-to-lds loads
        LDBG(" skip because of direct-to-lds load");
        return failure();
      } else {
        // Bail out cleanly on unsupported shared-memory users (e.g.
        // memdesc_subslice, memdesc_trans, or TLE ops).
        LDBG(" skip because of unsupported shared memory op: " << *candidate);
        return failure();
      }

      auto collectBackwardDefs = [&](Value val) -> LogicalResult {
        auto backwardSearch = traverseCFForValueDefs(val, visitedValsBackward);
        if (failed(backwardSearch))
          return failure();
        for (auto def : backwardSearch.value()) {
          foundNetwork.sharedMemVals.push_back(def);
          if (Operation *op = def.getDefiningOp()) {
            if (isa<ttg::MemDescIndexOp, ttg::LocalAllocOp>(op))
              nextTraversalStep.push_back(op);
            else if (!isa<RegionBranchOpInterface>(op))
              return failure();
          }
        }
        return success();
      };

      // Look backward
      if (smemOperand && failed(collectBackwardDefs(smemOperand)))
        return failure();

      // Look forward
      if (smemOutput) {
        auto forwardSearch =
            traverseCFForValueUses(smemOutput, visitedValsForward);
        if (failed(forwardSearch))
          return failure();
        foundNetwork.sharedMemVals.append(forwardSearch.value().transitiveCF);
        for (Value cfVal : forwardSearch.value().transitiveCF)
          if (failed(collectBackwardDefs(cfVal)))
            return failure();
        nextTraversalStep.append(forwardSearch.value().ops);
      }
    }
    traversalStep = std::move(nextTraversalStep);
  }
  return foundNetwork;
}

unsigned getMaxSizePerThread(RankedTensorType type, int dimIdx) {
  auto loadEnc = type.getEncoding();
  auto blockedEnc = dyn_cast<ttg::BlockedEncodingAttr>(loadEnc);
  if (!blockedEnc)
    return 0;
  auto lanes = blockedEnc.getThreadsPerWarp();
  auto warps = blockedEnc.getWarpsPerCTA();
  auto shape = type.getShape();
  int maxSize = shape[dimIdx] / (lanes[dimIdx] * warps[dimIdx]);
  return std::max(1, maxSize);
}

unsigned estimateTensorVGPRs(Type type) {
  auto tensorTy = dyn_cast<RankedTensorType>(type);
  if (!tensorTy)
    return 0;
  unsigned elems = ttg::getTotalElemsPerThread(tensorTy);
  unsigned bitWidth = tensorTy.getElementType().getIntOrFloatBitWidth();
  return (elems * bitWidth + 31) / 32;
}

bool exceedsGfx936DotRegBudget(const GlobalToSharedMemoryOpChain &pattern,
                               ttg::LocalLoadOp root) {
  auto mod = root->getParentOfType<ModuleOp>();
  auto arch = mod ? getHCUArch(mod) : std::nullopt;
  if (!arch || arch->split(':').first != "gfx936")
    return false;

  // gfx936 has a unified 256-VGPR file (no separate AccVGPR file) and skips
  // 4-cluster dot slicing. When a consuming dot already needs >192 VGPRs per
  // thread for accumulator + operands (e.g. 256x256x64 nw=8 -> 128+32+64=224),
  // adding in-thread transpose temporaries pushes peak live VGPRs past 256 and
  // triggers heavy scratch spilling.
  constexpr unsigned kMaxDotVGPRsForITT = 192;
  auto exceeds = [&](Operation *dotOp) {
    unsigned dotVGPRs = 0;
    if (auto dot = dyn_cast<tt::DotOp>(dotOp)) {
      dotVGPRs = estimateTensorVGPRs(dot.getType()) +
                 estimateTensorVGPRs(dot.getA().getType()) +
                 estimateTensorVGPRs(dot.getB().getType());
    } else if (auto scaled = dyn_cast<tt::DotScaledOp>(dotOp)) {
      dotVGPRs = estimateTensorVGPRs(scaled.getType()) +
                 estimateTensorVGPRs(scaled.getA().getType()) +
                 estimateTensorVGPRs(scaled.getB().getType());
    } else {
      return false;
    }
    return dotVGPRs > kMaxDotVGPRsForITT;
  };
  SmallVector<Value> worklist;
  DenseSet<Value> visited;
  auto enqueue = [&](Value v) {
    if (v && visited.insert(v).second)
      worklist.push_back(v);
  };
  for (auto load : pattern.localLoads)
    enqueue(load.getResult());

  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    for (OpOperand &use : cur.getUses()) {
      Operation *user = use.getOwner();
      if (exceeds(user))
        return true;
      if (auto yield = dyn_cast<scf::YieldOp>(user)) {
        unsigned idx = use.getOperandNumber();
        Operation *parent = yield->getParentOp();
        if (auto ifOp = dyn_cast<scf::IfOp>(parent)) {
          if (idx < ifOp.getNumResults())
            enqueue(ifOp.getResult(idx));
        } else if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
          if (idx < forOp.getRegionIterArgs().size())
            enqueue(forOp.getRegionIterArg(idx));
          if (idx < forOp.getNumResults())
            enqueue(forOp.getResult(idx));
        } else if (auto whileOp = dyn_cast<scf::WhileOp>(parent)) {
          if (idx < whileOp.getBeforeArguments().size())
            enqueue(whileOp.getBeforeArguments()[idx]);
        }
        continue;
      }
      if (auto cond = dyn_cast<scf::ConditionOp>(user)) {
        unsigned idx = use.getOperandNumber();
        if (idx > 0) {
          if (auto whileOp = dyn_cast<scf::WhileOp>(cond->getParentOp())) {
            unsigned argIdx = idx - 1;
            if (argIdx < whileOp.getAfterArguments().size())
              enqueue(whileOp.getAfterArguments()[argIdx]);
            if (argIdx < whileOp.getNumResults())
              enqueue(whileOp.getResult(argIdx));
          }
        }
        continue;
      }
      if (auto forOp = dyn_cast<scf::ForOp>(user)) {
        unsigned numControl = forOp.getNumControlOperands();
        if (use.getOperandNumber() >= numControl) {
          unsigned idx = use.getOperandNumber() - numControl;
          if (idx < forOp.getRegionIterArgs().size())
            enqueue(forOp.getRegionIterArg(idx));
          auto getConstAPInt = [](Value v) -> std::optional<APInt> {
            if (auto cst = v.getDefiningOp<arith::ConstantOp>())
              if (auto intAttr = dyn_cast<IntegerAttr>(cst.getValue()))
                return intAttr.getValue();
            return std::nullopt;
          };
          auto lb = getConstAPInt(forOp.getLowerBound());
          auto ub = getConstAPInt(forOp.getUpperBound());
          auto step = getConstAPInt(forOp.getStep());
          bool guaranteedNonEmpty = false;
          if (lb && ub && step) {
            if (forOp.getUnsignedCmp()) {
              guaranteedNonEmpty = !step->isZero() && lb->ult(*ub);
            } else {
              guaranteedNonEmpty =
                  (step->isStrictlyPositive() && lb->slt(*ub)) ||
                  (step->isNegative() && lb->sgt(*ub));
            }
          }
          if (!guaranteedNonEmpty && idx < forOp.getNumResults())
            enqueue(forOp.getResult(idx));
        }
        continue;
      }
      if (auto whileOp = dyn_cast<scf::WhileOp>(user)) {
        unsigned idx = use.getOperandNumber();
        if (idx < whileOp.getBeforeArguments().size())
          enqueue(whileOp.getBeforeArguments()[idx]);
        continue;
      }
      if (user->getNumRegions() == 0 && user->getNumResults() == 1 &&
          isMemoryEffectFree(user))
        enqueue(user->getResult(0));
    }
  }
  return false;
}

// Looking for def-use network of following kind:
// ttg.local_alloc ---x
//                    |
//                    V
// tt.load --> ttg.local_store --> ttg.memdesc_index --> ttg.local_load
//
// Actual network could vary, because of different control flow,
// optional ttg.memdesc_index and ttg.local_store operations.
//
// If data flow pattern match, check applicability
// of inThreadTrasnpose optimization and return found pattern.
llvm::FailureOr<GlobalToSharedMemoryOpChain>
matchInThreadTransposePattern(ttg::LocalLoadOp lLoad) {
  auto opTensorTy = cast<RankedTensorType>(lLoad.getType());
  if (opTensorTy.getRank() != 2)
    return failure();
  auto opEnc = opTensorTy.getEncoding();
  auto opDotOpEnc = dyn_cast<ttg::DotOperandEncodingAttr>(opEnc);
  if (!opDotOpEnc)
    return failure();

  int kDimNum = opDotOpEnc.getOpIdx() == 0 ? 1 : 0;
  // TODO: support wmma
  if (!isa<ttg::AMDMfmaEncodingAttr, ttg::AMDWmmaEncodingAttr>(
          opDotOpEnc.getParent())) {
    LDBG("Operand's parent encoding is not MFMA");
    return failure();
  }

  // find local_alloc, local_store, local_load and ttg.memdesc_index
  // operations
  auto sharedMemSearch = findReachableSMemOps(lLoad);
  if (failed(sharedMemSearch)) {
    LDBG("Failed to traverse shared memmory operation network");
    return failure();
  }
  auto pattern = sharedMemSearch.value();

  if (pattern.localAllocStores.empty()) {
    LDBG("Did not find local alloc or store operations");
    return failure();
  }

  // Flipping shared-memory order only helps when every local_load reading this
  // allocation wants the same K-contiguous dot operand order and compatible
  // rotating shared layout; otherwise (e.g. shared KV buffer read as both
  // #linear and #dot_op<1>, or incompatible MFMA shapes/kWidths) other readers
  // would degrade.
  Attribute expectedSharedEnc = createNewSharedEncoding(opTensorTy);
  for (auto otherLoad : pattern.localLoads) {
    auto otherTy = dyn_cast<RankedTensorType>(otherLoad.getType());
    if (!otherTy || otherTy.getRank() != 2)
      return failure();
    auto otherDotEnc =
        dyn_cast<ttg::DotOperandEncodingAttr>(otherTy.getEncoding());
    if (!otherDotEnc ||
        !isa<ttg::AMDMfmaEncodingAttr, ttg::AMDWmmaEncodingAttr>(
            otherDotEnc.getParent())) {
      LDBG("Shared buffer has non-dot-operand local_load consumer");
      return failure();
    }
    int otherKDim = otherDotEnc.getOpIdx() == 0 ? 1 : 0;
    if (otherKDim != kDimNum ||
        createNewSharedEncoding(otherTy) != expectedSharedEnc) {
      LDBG("Shared buffer has incompatible dot operand consumers");
      return failure();
    }
  }

  if (exceedsGfx936DotRegBudget(pattern, lLoad)) {
    LDBG("Skip in-thread transpose: consuming dot exceeds gfx936 VGPR budget");
    return failure();
  }

  for (auto localMemStore : pattern.localAllocStores) {
    LDBG("processing local mem store operation: " << *localMemStore);
    // check if it is a local alloc with no predecessor
    if (localMemStore->getNumOperands() == 0)
      continue;
    Value loadCandidate = localMemStore->getOperand(0);
    auto loadedEnc =
        cast<RankedTensorType>(loadCandidate.getType()).getEncoding();
    auto blockedEnc = dyn_cast<ttg::BlockedEncodingAttr>(loadedEnc);
    if (!blockedEnc)
      return failure();
    auto order = blockedEnc.getOrder();
    if (order[0] == kDimNum) {
      return failure();
    }
    auto globalLoadSearch = findAllStrictDefiningLoads(loadCandidate);
    if (failed(globalLoadSearch)) {
      LDBG("Failed to traverse path to global loads");
      return failure();
    }
    pattern.globalLoads.insert_range(globalLoadSearch.value());
  }

  LDBG("found global loads: " << pattern.globalLoads.size());
  for (auto load : pattern.globalLoads)
    LDBG(load);
  LDBG("found local alloc stores: " << pattern.localAllocStores.size());
  for (auto local : pattern.localAllocStores)
    LDBG(*local);
  LDBG("found shared mem values: " << pattern.sharedMemVals.size());
  for (auto val : pattern.sharedMemVals)
    LDBG(val);

  if (pattern.globalLoads.empty()) {
    LDBG("Did not find global load operation");
    return failure();
  }
  // check that all global loads have same type(i.e. shape and layout),
  // otherwise can not guarantee transformation overhead is cheap
  auto firstLoadOp = pattern.globalLoads.front();
  auto expectedLoadType =
      cast<RankedTensorType>(firstLoadOp.getResult().getType());
  // TODO support non 2d tensors:
  // in_thread_transpose operation and getTransposableBlockedEnc function
  // are limited to 2d tensors
  if (expectedLoadType.getRank() != 2)
    return failure();

  // Only sub-32-bit dtypes suffer scalar ds_read_u16/u8 without transpose, and
  // the transposed per-thread K tile must reach at least 32 bits (ds_write_b32)
  // to avoid degrading ds_write_b128 into sub-dword ds_write_b16 stores.
  const unsigned elemBitwidth =
      expectedLoadType.getElementType().getIntOrFloatBitWidth();
  const unsigned minTransposedStoreBits = 32;
  auto kDimMaxSizePerThread = getMaxSizePerThread(expectedLoadType, kDimNum);
  if (elemBitwidth > 16 || kDimMaxSizePerThread < 2 ||
      kDimMaxSizePerThread * elemBitwidth < minTransposedStoreBits) {
    LDBG("Skip in-thread transpose: insufficient sub-dword store width");
    return failure();
  }

  for (auto load : pattern.globalLoads) {
    if (load->getResult(0).getType() != expectedLoadType) {
      LDBG("Mismatch between global loads result types");
      return failure();
    }
  }

  // TODO implement general heuristic,
  // analyzing local load/store vectorization and estimating bank conflicts?

  return pattern;
}

/// Extends global load layout sizePerThread across k dimension, so it could be
/// transposed in registers.
///
/// Consider 2d dot operand idx = 1(i.e. kDim idx = 0), and global load layout
/// is n-continous:
///   #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA
///   = [1, 1], order = [1, 0]}>
/// Possible output is:
///   #ttg.blocked<{sizePerThread = [4, 8], threadsPerWarp = [8, 8], warpsPerCTA
///   = [1, 1], order = [1, 0]}>
///
/// Consider 2d dot operand idx = 0(i.e. kDim idx = 1), global load layout is
/// m-continous:
///   #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA
///   = [1, 1], order = [0, 1]}>
/// Possible output is:
///   #ttg.blocked<{sizePerThread = [8, 8], threadsPerWarp = [8, 8], warpsPerCTA
///   = [1, 1], order = [0, 1]}>
///
/// Number of elements added across K dimension is limited by tensor dtype bit
/// width and shape across K
ttg::BlockedEncodingAttr getTransposableBlockedEnc(int dotOperandIdx,
                                                   RankedTensorType loadType) {
  // get the K dim according to dotOp operand's index
  auto shape = loadType.getShape();
  int kDimNum = dotOperandIdx == 0 ? 1 : 0;
  // get the current blocked encoding
  auto loadEnc = loadType.getEncoding();
  auto blockedEnc = cast<ttg::BlockedEncodingAttr>(loadEnc);

  auto maxkDimSizePerThread = getMaxSizePerThread(loadType, kDimNum);
  auto elemBitwidth = loadType.getElementType().getIntOrFloatBitWidth();
  // Current the widest is set to ds_write_b64
  // In some cases b64 works best, in others 128
  // TODO introduce a heuristic
  const unsigned dsBitWidth = 64;
  auto newKDimSize = std::min(maxkDimSizePerThread, dsBitWidth / elemBitwidth);
  LDBG("Choose the minimum of numIters: " << newKDimSize << " and numElements: "
                                          << dsBitWidth / elemBitwidth);
  SmallVector<unsigned> newSizePerThread{blockedEnc.getSizePerThread()};
  newSizePerThread[kDimNum] = newKDimSize;

  // return the new blocked encoding
  auto order = blockedEnc.getOrder();
  auto ctx = blockedEnc.getContext();
  auto numWarps = product(blockedEnc.getWarpsPerCTA());
  auto threadsPerWarp = product(blockedEnc.getThreadsPerWarp());
  auto numCTAs = product(blockedEnc.getCTALayout().getCTAsPerCGA());
  return ttg::BlockedEncodingAttr::get(ctx, shape, newSizePerThread, order,
                                       numWarps, threadsPerWarp, numCTAs);
}

class InThreadTransposePattern : public OpRewritePattern<ttg::LocalLoadOp> {
public:
  InThreadTransposePattern(MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern(context, benefit) {}

  LogicalResult matchAndRewrite(ttg::LocalLoadOp localLoad,
                                PatternRewriter &rewriter) const override {
    LDBG("Consider " << localLoad);
    auto matchResult = matchInThreadTransposePattern(localLoad);
    if (!llvm::succeeded(matchResult)) {
      LDBG("Failed to match InThreadTranspose pattern and nothing to be "
           "done");
      return failure();
    }
    auto pattern = matchResult.value();

    auto dotOpEnc =
        cast<ttg::DotOperandEncodingAttr>(localLoad.getType().getEncoding());

    LDBG("Adjusting global loads");
    auto firstLoadOp = pattern.globalLoads.front();
    RankedTensorType loadResultType =
        cast<RankedTensorType>(firstLoadOp.getResult().getType());
    auto newBlockedEnc =
        getTransposableBlockedEnc(dotOpEnc.getOpIdx(), loadResultType);
    auto loadShape = loadResultType.getShape();

    for (auto gLoad : pattern.globalLoads) {
      LDBG("operand newBlockedEnc = " << newBlockedEnc);
      refineGlobalLoadLayout(rewriter, newBlockedEnc, gLoad);
    }

    LDBG("Inserting transpose in registers before store in LDS");
    for (auto memOp : pattern.localAllocStores)
      transposeInRegsitersBeforeStoreInLocalMemory(rewriter, memOp, loadShape,
                                                   newBlockedEnc);

    LDBG("Adjust shared encoding");
    auto newSharedEncoding =
        createNewSharedEncoding(cast<RankedTensorType>(localLoad.getType()));
    for (auto memVal : pattern.sharedMemVals)
      changeSharedEncoding(rewriter, memVal, newSharedEncoding);
    return success();
  }
};

} // anonymous namespace

class TritonHCUGPUInThreadTransposePass
    : public impl::TritonHCUGPUInThreadTransposeBase<
          TritonHCUGPUInThreadTransposePass> {

public:
  void runOnOperation() override {
    tt::FuncOp f = getOperation();

    auto ctx = f.getContext();
    RewritePatternSet patterns(ctx);
    patterns.add<InThreadTransposePattern>(ctx, /*benefit=*/1);
    walkAndApplyPatterns(f, std::move(patterns));
  }
};

} // namespace mlir
