#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "TritonHCUGPUTransforms/Passes.h"
#include "hcu/lib/TritonHCUGPUToLLVM/Utility.h"
#include "hcu/lib/TritonHCUGPUTransforms/Utility.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/GenericSwizzling.h"
#include <cstdlib>
#include <limits>

// This pass computes, for each AsyncWait, the number of outstanding async
// intrinsics that must be waited on. An AsyncWait can specify its wait target
// either via AsyncToken operands or via an explicit count (num) of outstanding
// async operations, with tokens taking precedence. To preserve correctness, the
// pass must never overestimate the wait count; underestimation only impacts
// performance by waiting more conservatively. The wait count represents the
// number of hardware instructions/intrinsics corresponding to the outstanding
// async operations. For waits that carry async tokens, the pass walks the
// def-use chains of each token and sums the number of async intrinsics
// oustanding excluding the producer of the async token. Tokens may be copied
// across loop boundaries (e.g., passed as loop initial arguments and yielded
// from the loop body); in such cases, the pass takes the minimum count across
// the possible paths. The final wait count is the minimum over all tokens and
// their paths. For waits without tokens the count represent the number of
// outstanding ttg.async_commit_groups (inclusive). The pass scans the IR
// backward to find the specified num async commit groups and computes the
// number of outstanding async intrinsics from async operations. Note that we
// walk until we find n+1 commit groups to include all async ops of the n'th
// commit group. Again, when multiple paths are possible, the pass takes the
// minimum count across all paths needed to reach num async operations. For
// ttg.async_wait we count:
// - On GFX9 the number of direct-to-lds instructions. We ignore loads to
//   registers since we do not control the vectorization (llvm can change it).
//   Therefore interleaving direct-to-lds and loads to registers will produce
//   conservative waits.
// - On GFX1250 the number of (multicast) async_load and async_stores. On
//   GFX1250 those are out of order with register loads so we will not get
//   conservative waits.
// For hcug.tdm_async_wait we only count TDM ops. Each tdm_load/store will
// produce exactly one instruction so it directly correlates with OP at TGGIR
// level.

namespace tt = triton;
namespace ttg = triton::gpu;

namespace mlir {

#define GEN_PASS_DEF_TRITONHCUGPUUPDATEASYNCWAITCOUNT
#include "TritonHCUGPUTransforms/Passes.h.inc"

namespace {

// Returns the number of individual async load memory transactions required when
// copying data from |srcTy| to |dstTy|, accounting for data contiguity, mask
// alignment, and the layout mapping from global to shared memory addresses.
int getNumberOfLoadInstructions(RankedTensorType srcTy, ttg::MemDescType dstTy,
                                Value mask, int contig,
                                ModuleAxisInfoAnalysis &axisInfo) {
  LinearLayout srcLayout = tt::gpu::toLinearLayout(srcTy);
  LinearLayout sharedLayout;
  if (auto paddedEnc = dyn_cast<triton::gpu::PaddedSharedEncodingAttr>(
          dstTy.getEncoding())) {
    sharedLayout = paddedEnc.getLinearComponent();
  } else {
    sharedLayout = triton::gpu::toLinearLayout(dstTy);
  }
  LinearLayout srcToSharedLayout = srcLayout.invertAndCompose(sharedLayout);
  contig = std::min(contig, srcToSharedLayout.getNumConsecutiveInOut());

  if (mask)
    contig = std::min<int>(contig, axisInfo.getMaskAlignment(mask));

  // Divide number of registers by contig to get the number of async intrinsics
  int numberOfRegisters = srcToSharedLayout.getInDimSize(
      StringAttr::get(srcTy.getContext(), "register"));
  int loadInstructionCount = std::max(1, numberOfRegisters / contig);
  return loadInstructionCount;
}

// Return the number of generated intrinsics for async ops; 0 otherwise
// If emitRemarkOnNonAsyncOp is set for any non async op having a side effect on
// GlobalMemory an performance remark will be emitted
int getOpNumberOfAsyncLoadInstructions(Operation *op,
                                       HCU::TargetInfo targetInfo,
                                       ModuleAxisInfoAnalysis &axisInfo,
                                       bool emitRemarkOnNonAsyncOp) {
  if (auto copyOp = dyn_cast<ttg::AsyncCopyGlobalToLocalOp>(op)) {
    int contig = LLVM::HCU::getVectorSize(copyOp.getSrc(), axisInfo);
    return getNumberOfLoadInstructions(copyOp.getSrc().getType(),
                                       copyOp.getResult().getType(),
                                       copyOp.getMask(), contig, axisInfo);
  } else if (auto bufferOp = dyn_cast<hcugpu::BufferLoadToLocalOp>(op)) {
    auto ptrType = cast<RankedTensorType>(LLVM::HCU::getPointerTypeWithShape(
        bufferOp.getPtr(), bufferOp.getOffsets()));
    int contig = LLVM::HCU::getVectorSize(bufferOp.getPtr(),
                                          bufferOp.getOffsets(), axisInfo);
    return getNumberOfLoadInstructions(ptrType, bufferOp.getDest().getType(),
                                       bufferOp.getMask(), contig, axisInfo);
  } else if (emitRemarkOnNonAsyncOp) {
    SmallVector<mlir::MemoryEffects::EffectInstance> effects;
    if (auto memEffectIface = dyn_cast<MemoryEffectOpInterface>(op))
      memEffectIface.getEffectsOnResource(triton::GlobalMemory::get(), effects);
    if (!effects.empty()) {
      op->emitRemark("Global memory operation between async wait and "
                     "async_loads. This will hinder the interleaving of memory "
                     "operations and might impact performance.");
    }
  }
  return 0;
}

// Walks the IR backwards and accumulates countFunc(op) until we find
// numOustanding ops returning a non zero value. For control flow all possible
// paths are walked in a recursive DFS way and the minimum number found along
// all paths is returned. For unsupported ops with subregions it will return a
// conservative wait count to avoid incorrect waits. Parameters:
// - `cursor`: the operation we walk backwards from
// - `cameFrom`: tracks the operation we most recently stepped from as we
//      walk backwards, so we can disambiguate how to traverse multi-block ops
// - `numOutstanding`: remaining countFunc(op) > 0 to visit before acc stops
// - `pathSum`: accumulated result along the current path
// - `bestPath`: current found minimum when reaching numOutstanding or start of
//               the kernel
// - `branchStateCache`: memoization cache to stop walking multi blocks
//      ops already visited with the same number of outstanding ops. This
//      prevents infinite recursion depths for loops without ops contributing
// - `countFunc`: called on ops to determine if they contribute to the pathSum
// TODO: walk static loops correctly to avoid conservative loops. (static loops
// from Gluon are unrolled right now)
using MemoCache = llvm::DenseSet<std::tuple<Operation *, int, int>>;
int computeMinCountBackward(Operation *cursor, Operation *cameFrom,
                            int numOutstanding, int pathSum, int bestPath,
                            MemoCache &branchStateCache,
                            llvm::function_ref<int(Operation *)> countFunc) {
  assert(cameFrom != nullptr);
  // Step to the previous op within the current block; if none, step to
  // the parent op. Stop at the module since it asserts on ->getPrevNode().
  auto getPredecessor = [&cameFrom](Operation *op) {
    auto prevOp = op->getPrevNode();
    if (!prevOp) {
      prevOp = op->getParentOp();
      if (isa<ModuleOp>(prevOp)) {
        prevOp = nullptr;
      }
    }

    return prevOp;
  };

  // Continues the walk and updates bestPath to stop exploration early for paths
  // leading to a higher sum; repeated calls will return monotonically
  // decreasing values
  auto continueWalkFrom = [&](Operation *newCursor) {
    auto pathResult =
        computeMinCountBackward(newCursor, cursor, numOutstanding, pathSum,
                                bestPath, branchStateCache, countFunc);
    bestPath = std::min(bestPath, pathResult);
    return pathResult;
  };

  // Walk backwards through the IR
  while (cursor) {
    // numOutstanding is inclusive so we have to walk until < 0 to include the
    // async ops from the last outstanding commit group. Also prune path if the
    // current path cannot beat the known minimum.
    if (numOutstanding < 0 || pathSum >= bestPath) {
      return std::min(bestPath, pathSum);
    }

    // Handle operations with subregions.
    if (auto ifOp = dyn_cast<scf::IfOp>(cursor)) {
      // Traversal depends on where we came from:
      // If cameFrom is the successor of the ifOp, we walk the then and else
      // blocks. If there is no else block we continue upwards instead since we
      // could skip the if in case the condition is false.
      // If cameFrom is from then/else regions continue upwards
      bool cameFromThenOrElse = cameFrom->getParentOp() == ifOp;
      if (cameFromThenOrElse) {
        continueWalkFrom(getPredecessor(ifOp));
      } else {
        continueWalkFrom(ifOp.getThenRegion().front().getTerminator());
        if (!ifOp.getElseRegion().empty()) {
          continueWalkFrom(ifOp.getElseRegion().front().getTerminator());
        } else {
          continueWalkFrom(getPredecessor(ifOp));
        }
      }
      return bestPath;
    } else if (auto forOp = dyn_cast<scf::ForOp>(cursor)) {
      // We walk upwards (skip/escape for body) and walk the body
      continueWalkFrom(getPredecessor(forOp));

      // If we came from the body only walk it again if it's not in the cache
      auto cameFromBody = cameFrom->getBlock() == forOp.getBody();
      auto cacheKey = std::make_tuple(cursor, numOutstanding, pathSum);
      if (!cameFromBody || branchStateCache.insert(cacheKey).second) {
        continueWalkFrom(forOp.getBody()->getTerminator());
      }
      return bestPath;
    } else if (auto whileOp = dyn_cast<scf::WhileOp>(cursor)) {
      // Traversal depends on which region we came from:
      //  - Came from successor -> before-body
      //  - Came from before-body -> after-body and upwards
      //  - Came from after-body -> before-body.
      Block *lastBlock = cameFrom->getBlock();
      bool cameFromBefore = lastBlock == whileOp.getBeforeBody();
      bool cameFromAfter = lastBlock == whileOp.getAfterBody();
      bool cameFromSuccessor = !cameFromAfter && !cameFromBefore;

      if (cameFromAfter || cameFromSuccessor) {
        // Walk before body
        continueWalkFrom(whileOp.getBeforeBody()->getTerminator());
      } else if (cameFromBefore) {
        // Walk upwards
        continueWalkFrom(getPredecessor(whileOp));
        // Do not walk the after-block if we already visited it with a lower
        // num outstanding because we already walked an identical path
        auto cacheKey = std::make_tuple(cursor, numOutstanding, pathSum);
        if (branchStateCache.insert(cacheKey).second)
          continueWalkFrom(whileOp.getAfterBody()->getTerminator());
      }
      return bestPath;
    } else if (isa<triton::FuncOp>(cursor)) {
      // Reached function boundary; return current sum (conservative)
      return std::min(bestPath, pathSum);
    } else if (cursor->getNumRegions() > 0 && !isa<triton::ReduceOp>(cursor)) {
      // For unhandled ops with subregions we conservatively bail out.
      // We ignore triton.reduce because it cannot contain async ops
      cursor->emitRemark(
          "has subregions but is not analyzed when determining async "
          "wait count; this yields conservative waits");
      return 0;
    }

    // Non-control-flow ops: keep walking and accumulate via countFunc
    pathSum += countFunc(cursor);
    if (isa<ttg::AsyncCommitGroupOp>(cursor)) {
      numOutstanding--;
    }

    cameFrom = cursor;
    cursor = getPredecessor(cursor);
  }
  // No more ops or parents to traverse; return the accumulated count.
  return std::min(pathSum, bestPath);
}

// Overload for ease of use with AsyncWait, see documentation above
int computeMinCountBackward(ttg::AsyncWaitOp waitOp,
                            llvm::function_ref<int(Operation *)> countFunc) {
  MemoCache memoCache;
  return computeMinCountBackward(waitOp, waitOp, waitOp.getNum(), 0,
                                 std::numeric_limits<int>::max(), memoCache,
                                 countFunc);
}

// Follows the tokens of waitOp or walks the IR backwards from waitOp and
// modifies the waitCnt in place based on the accumulated result of
// computeCountForOp on interleaved instructions. See the file header for more
// details.
template <typename WaitType>
void updateWaitCount(WaitType waitOp,
                     llvm::function_ref<int(Operation *)> computeCountForOp,
                     RewriterBase &rewriter) {
  int waitCnt = std::numeric_limits<int>::max();

  if (waitOp.getNumOperands() > 0) {
    // AsyncWait can await multiple tokens so we get the minimum from all
    // tokens
    for (auto token : waitOp.getOperands()) {
      // Traverse def chain from waitOp to the producer of the token and count
      // the minumum number of vmcnt instructions
      auto tokenWaitCnt =
          deduceMinCountOnDefChain(token, waitOp, computeCountForOp);
      waitCnt = std::min(waitCnt, tokenWaitCnt);
    }
  } else {
    // For AsyncWait we have to count the actual intrinsics instead of
    // ttgir ops. For TDM wait this is not required as each tdm load will emit
    // exactly one tensor load so we can keep the count.
    if constexpr (std::is_same_v<WaitType, ttg::AsyncWaitOp>) {
      waitCnt = computeMinCountBackward(waitOp, computeCountForOp);
    } else {
      waitCnt = waitOp.getNum();
    }
  }

  if (waitCnt == std::numeric_limits<int>::max()) {
    // Could not determine wait count, emit conservative waitCnt=0
    waitCnt = 0;
  }

  if (std::is_same_v<WaitType, ttg::AsyncWaitOp>) {
    // Replace ttg.async_wait which counts outstanding commits groups with
    // hcug.async_wait which counts the number of oustanding
    // intrinsics
    auto tokens = waitOp.getAsyncToken();
    rewriter.setInsertionPointAfter(waitOp);
    rewriter.replaceOpWithNewOp<hcugpu::AsyncWaitOp>(waitOp, tokens, waitCnt);
  } else {
    // For TDM each TTGIR op will create exactly one intrinsics so we do not use
    // a separate op
    rewriter.modifyOpInPlace(waitOp, [&]() { waitOp.setNum(waitCnt); });
  }
}

// Prove offset(row,k) = uniform + row_term(row) + k. The hardware
// permutation must stay within a single row of the blocked encoding.
static bool hasLinearRow(hcugpu::BufferLoadToLocalOp copy, bool extended) {
  auto ty = cast<RankedTensorType>(copy.getOffsets().getType());
  auto blocked = dyn_cast<ttg::BlockedEncodingAttr>(ty.getEncoding());
  auto shared = dyn_cast<ttg::SwizzledSharedEncodingAttr>(
      copy.getDest().getType().getEncoding());
  if (!blocked || !shared || ty.getRank() != 2 || copy.getMask() ||
      !ty.getElementType().isInteger(32) ||
      (shared.getVec() != 16 && (!extended || shared.getVec() != 8)) ||
      blocked.getOrder() != shared.getOrder())
    return false;
  unsigned k = blocked.getOrder()[0];
  int64_t width = ty.getDimSize(k);
  if (width != 128 && (!extended || (width != 64 && width != 256)))
    return false;
  unsigned vec = copy.getContiguity();
  if (vec != 16 && (!extended || (vec != 4 && vec != 8)))
    return false;
  // One full K row per lane group. XOR only permutes vector
  // fragments within that group, so the source row base is invariant.
  unsigned lanes = width / vec;
  if (vec > shared.getVec() ||
      // A subgroup XOR (e.g. 16 of 32 lane positions) also stays
      // within a row. Both the row and phase counts are powers of two.
      shared.getMaxPhase() > width / shared.getVec() ||
      shared.getPerPhase() != (width == 64 ? 2u : 1u) ||
      blocked.getSizePerThread()[k] != vec ||
      blocked.getSizePerThread()[1 - k] != 1 ||
      blocked.getThreadsPerWarp()[k] != lanes ||
      blocked.getThreadsPerWarp()[1 - k] != 64 / lanes ||
      blocked.getWarpsPerCTA()[k] != 1 ||
      ty.getDimSize(1 - k) % ((64 / lanes) * blocked.getWarpsPerCTA()[1 - k]))
    return false;
  auto sum = copy.getOffsets().getDefiningOp<arith::AddIOp>();
  if (!sum)
    return false;
  // Strip CTA and K-step offsets. Either operand may be a uniform
  // splat after canonicalization, including nested sums on the B side.
  auto inner = sum;
  while (inner) {
    if (inner.getLhs().getDefiningOp<tt::SplatOp>())
      inner = inner.getRhs().getDefiningOp<arith::AddIOp>();
    else if (inner.getRhs().getDefiningOp<tt::SplatOp>())
      inner = inner.getLhs().getDefiningOp<arith::AddIOp>();
    else
      break;
  }
  if (!inner)
    return false;
  auto row = inner.getLhs().getDefiningOp<tt::BroadcastOp>();
  auto col = inner.getRhs().getDefiningOp<tt::BroadcastOp>();
  if (row && col && col.getSrc().getType().getDimSize(k) == 1)
    std::swap(row, col);
  if (!row || !col || row.getSrc().getType().getDimSize(k) != 1)
    return false;
  auto expand = col.getSrc().getDefiningOp<tt::ExpandDimsOp>();
  return expand && expand.getAxis() == 1 - k &&
         col.getSrc().getType().getDimSize(k) == width &&
         expand.getSrc().getDefiningOp<tt::MakeRangeOp>();
}

// Fold only the two independent FP8 staging rings of a uniform GEMM.
// Keep the existing wait for RAW and release the slot after both reads.
static void trySingleSlot(scf::ForOp loop, bool automatic) {
  if (!isa<tt::FuncOp>(loop->getParentOp()))
    return;
  SmallVector<hcugpu::BufferLoadToLocalOp> copies;
  SmallVector<ttg::LocalLoadOp> reads;
  hcugpu::AsyncWaitOp wait;
  tt::DotOp dot;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto w = dyn_cast<hcugpu::AsyncWaitOp>(op)) {
      if (wait || w.getNumInst() != 0)
        return;
      wait = w;
    } else if (auto c = dyn_cast<hcugpu::BufferLoadToLocalOp>(op))
      copies.push_back(c);
    else if (auto r = dyn_cast<ttg::LocalLoadOp>(op))
      reads.push_back(r);
    else if (auto d = dyn_cast<tt::DotOp>(op)) {
      if (dot)
        return;
      dot = d;
    } else if (!isa<ttg::AsyncCommitGroupOp>(op) && !isPure(&op))
      return;
  }
  if (!wait || !dot || reads.size() != 2 || copies.size() != 2)
    return;
  SmallVector<ttg::LocalAllocOp> allocs;
  SmallVector<ttg::MemDescIndexOp> views;
  int64_t bytes = 0;
  for (auto [copy, read] : llvm::zip(copies, reads)) {
    if (!wait->isBeforeInBlock(copy) || !copy->isBeforeInBlock(dot) ||
        read->getNumOperands() != 2 ||
        read->getOperand(1) != wait->getResult(0) || !read->hasOneUse() ||
        *read->getUsers().begin() != dot.getOperation() || copy.getMask() ||
        copy.getContiguity() != 16)
      return;
    auto arg = dyn_cast<BlockArgument>(read->getOperand(0));
    if (!arg || arg.getOwner() != loop.getBody() || !arg.hasOneUse() ||
        arg.getArgNumber() == 0)
      return;
    unsigned i = arg.getArgNumber() - 1;
    auto view = copy.getDest().getDefiningOp<ttg::MemDescIndexOp>();
    auto init = loop.getInitArgs()[i].getDefiningOp<ttg::MemDescIndexOp>();
    if (!view || !init || view.getSrc() != init.getSrc() ||
        loop.getBody()->getTerminator()->getOperand(i) != copy.getDest() ||
        !loop.getResult(i).hasOneUse() ||
        !isa<ttg::LocalLoadOp>(*loop.getResult(i).getUsers().begin()))
      return;
    auto alloc = view.getSrc().getDefiningOp<ttg::LocalAllocOp>();
    if (!alloc || llvm::is_contained(allocs, alloc) || alloc->getNumOperands())
      return;
    for (auto *user : view.getSrc().getUsers())
      if (user != view && user != init && !isa<ttg::LocalDeallocOp>(user))
        return;
    if (!copy.getDest().hasNUses(2) || !init->getResult(0).hasNUses(2))
      return;
    for (auto *user : init->getUsers())
      if (user != loop) {
        auto first = dyn_cast<hcugpu::BufferLoadToLocalOp>(user);
        if (!first || first.getMask() || first.getContiguity() != 16 ||
            first->getBlock() != loop->getBlock() ||
            !first->isBeforeInBlock(loop))
          return;
      }
    auto ty = cast<ttg::MemDescType>(view.getSrc().getType());
    auto shape = ty.getShape();
    if (shape.size() != 3 || shape[0] != 2 || shape != ty.getAllocShape() ||
        !isa<Float8E4M3FNType>(ty.getElementType()) ||
        !isa<ttg::SwizzledSharedEncodingAttr>(ty.getEncoding()))
      return;
    bytes += shape[1] * shape[2];
    allocs.push_back(alloc);
    views.append({view, init});
  }
  if (bytes > 32768 || (automatic && bytes <= 16384))
    return;
  for (auto view : views)
    for (Operation *op : view->getUsers())
      if (auto copy = dyn_cast<hcugpu::BufferLoadToLocalOp>(op))
        if (hasLinearRow(copy, false))
          copy->setAttr("hcug.linear_row", UnitAttr::get(loop.getContext()));
  for (auto alloc : allocs) {
    Value buffer = alloc->getResult(0);
    auto ty = cast<ttg::MemDescType>(buffer.getType());
    SmallVector<int64_t> shape(ty.getShape());
    shape[0] = 1;
    buffer.setType(ttg::MemDescType::get(shape, ty.getElementType(),
                                         ty.getEncoding(), ty.getMemorySpace(),
                                         ty.getMutableMemory()));
    OpBuilder b(alloc);
    auto zero = arith::ConstantIntOp::create(b, alloc.getLoc(), 0, 32);
    for (auto v : views)
      if (v.getSrc() == buffer)
        v->setOperand(1, zero);
  }
  reads[0]->moveAfter(wait);
  reads[1]->moveAfter(reads[0]);
  OpBuilder b(loop.getContext());
  b.setInsertionPointAfter(reads[1]);
  gpu::BarrierOp::create(b, loop.getLoc());
}

} // anonymous namespace

struct TritonHCUGPUUpdateAsyncWaitCountPass
    : impl::TritonHCUGPUUpdateAsyncWaitCountBase<
          TritonHCUGPUUpdateAsyncWaitCountPass> {
  using Base::Base;

  void runOnOperation() override {
    tt::HCU::TargetInfo targetInfo(archGenerationName);
    if (!isCDNA(targetInfo.getISAFamily()) &&
        targetInfo.getISAFamily() != tt::HCU::ISAFamily::GFX1250) {
      return;
    }

    // For HW which does not support async loads (GFX9) but only direct-to-lds,
    // we still use the waitcnt to support interleaving of direct-to-lds loads
    // when pipelining. The flag is used to emit warnings in case we find
    // tt.loads/store which make the computed count conservative and hinder
    // performance.
    bool supportsAsyncLoads = true;
    switch (targetInfo.getISAFamily()) {
    case triton::HCU::ISAFamily::CDNA3:
    case triton::HCU::ISAFamily::CDNA4:
      supportsAsyncLoads = false;
      break;
    default:
      break;
    }

    ModuleOp m = getOperation();

    // Buffer conversion has finished. Any remaining gfx936 async copy would
    // require a global-to-LDS instruction that this DTK cannot lower.
    if (archGenerationName == "gfx936") {
      m.walk([&](ttg::AsyncCopyGlobalToLocalOp copy) {
        OpBuilder builder(copy);
        auto loc = copy.getLoc();
        auto load = tt::LoadOp::create(
            builder, loc, copy.getSrc(), copy.getMask(), copy.getOther(),
            copy.getCache(), copy.getEvict(), copy.getIsVolatile());
        ttg::LocalStoreOp::create(builder, loc, load, copy.getResult());
        auto done = ttg::AsyncWaitOp::create(builder, loc, ValueRange{}, 0);
        copy.getToken().replaceAllUsesWith(done.getResult());
        copy.erase();
        m->setAttr("hcug.async_load_diagnostics",
                   builder.getStringAttr(
                       "gfx936 uses a synchronous load because the pointer has "
                       "no buffer-compatible offset range (native=false)"));
      });
    }

    // ttg.async_wait should only count async **non** tdm load:
    SmallVector<ttg::AsyncWaitOp> waitOps;
    getOperation()->walk(
        [&](ttg::AsyncWaitOp waitOp) { waitOps.push_back(waitOp); });

    ModuleAxisInfoAnalysis axisInfo(m);
    // Cache #intrinsic per asyc op to avoid expensive recomputations
    DenseMap<Operation *, int> intrinsicCountCache;
    auto countAsyncLoadInstructions = [&](Operation *op) {
      auto found = intrinsicCountCache.find(op);
      if (found != intrinsicCountCache.end()) {
        return found->second;
      }
      auto v = getOpNumberOfAsyncLoadInstructions(op, targetInfo, axisInfo,
                                                  !supportsAsyncLoads);
      intrinsicCountCache[op] = v;
      return v;
    };

    // Note: AsyncWaits should ignore TDM ops; different HW counter
    for (auto waitOp : waitOps) {
      IRRewriter builder(waitOp->getContext());
      updateWaitCount(waitOp, countAsyncLoadInstructions, builder);
    }
    // Model the actual allocated layout after scheduling. This estimates
    // conflicts for ordinary vector reads only, not matrix instructions.
    const char *dump = std::getenv("HCU_DUMP_GEMM_PLAN");
    if (archGenerationName == "gfx938" && dump && StringRef(dump) == "1")
      m.walk([&](ttg::LocalLoadOp read) {
        auto src = read.getSrc().getType();
        auto dst = read.getType();
        auto enc =
            dyn_cast_or_null<ttg::DotOperandEncodingAttr>(dst.getEncoding());
        auto sw = dyn_cast_or_null<ttg::SwizzledSharedEncodingAttr>(
            src.getEncoding());
        if (!enc || !sw || dst.getRank() != 2 || src.getRank() != 2 ||
            ttg::getNumCTAs(sw) != 1 ||
            !isa<Float8E4M3FNType>(dst.getElementType()))
          return;
        auto reg = ttg::toLinearLayout(dst);
        auto shared = ttg::toLinearLayout(src);
        int cost = ttg::bankConflictsMemDesc(reg, shared, 8);
        llvm::errs() << "HCU_GEMM_LDS operand=" << enc.getOpIdx()
                     << " vector_bank_conflicts=" << cost << " encoding=" << sw
                     << "\n";
      });
    // Address formation is independent of slot count and scheduling.
    if (archGenerationName == "gfx938" && m->removeAttr("hcug.fp8_affine"))
      m.walk([&](hcugpu::BufferLoadToLocalOp copy) {
        if (copy.getOther() ||
            !isa<Float8E4M3FNType>(copy.getDest().getType().getElementType()))
          return;
        if (hasLinearRow(copy, true))
          copy->setAttr("hcug.linear_row", UnitAttr::get(m.getContext()));
      });
    if (auto mode = m->getAttrOfType<IntegerAttr>("hcug.gemm_slots")) {
      m->removeAttr("hcug.gemm_slots");
      if (archGenerationName == "gfx938")
        m.walk(
            [&](scf::ForOp loop) { trySingleSlot(loop, mode.getInt() == 2); });
    }
  }
};

} // namespace mlir
