// MIT License
//
// Copyright (c) 2025 The FlagOS Contributors

#include "IR/Dialect.h"
#include "Transforms/Passes.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <numeric>
#include <optional>

namespace mlir::triton::iluvatar_tle {

#define GEN_PASS_DEF_TRITONILUVATARTLEDOWNGRADEINVALIDASYNCCOPY
#include "Transforms/Passes.h.inc"

namespace {

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

// Marks the copies the TLE staging fusion created, which are the only ones this
// pass owns. An explicit tle.gpu.copy(is_async=True) carries no such marker.
constexpr StringLiteral kAsyncStoreAttr = "iluvatar_tle.local_ptr_async_store";

// Narrowest transfer the pipeliner is willing to make asynchronous, in bits.
// Mirrors canBeConvertedToAsyncLoad and the `vecBytes < 4` filter next to it.
constexpr unsigned kMinAsyncCopyBits = 32;

static unsigned getVectorSize(Value ptr,
                              ModuleAxisInfoAnalysis &axisAnalysisPass) {
  auto tensorTy = dyn_cast<RankedTensorType>(ptr.getType());
  if (!tensorTy)
    return 1;
  auto contiguity = axisAnalysisPass.getContiguity(ptr);
  auto pointeeBitWidth = tt::getPointeeBitWidth(tensorTy);
  // Global memory ld/st with 32 bit
  if (pointeeBitWidth <= 32)
    return std::min<unsigned>(32 / pointeeBitWidth, contiguity);
  return std::min<unsigned>(128 / pointeeBitWidth, contiguity);
}

static bool hasLegalAsyncCopyWidth(ttg::AsyncCopyGlobalToLocalOp copyOp,
                                   ModuleAxisInfoAnalysis &axisInfo) {
  auto srcTy = dyn_cast<RankedTensorType>(copyOp.getSrc().getType());
  if (!srcTy)
    return false;
  auto dstTy = cast<ttg::MemDescType>(copyOp.getResult().getType());
  Type elemTy = dstTy.getElementType();
  if (!elemTy.isIntOrFloat())
    return false;

  unsigned vec = axisInfo.getContiguity(copyOp.getSrc());
  if (Value mask = copyOp.getMask())
    vec = std::min<unsigned>(vec, axisInfo.getMaskAlignment(mask));
  if (vec * elemTy.getIntOrFloatBitWidth() < kMinAsyncCopyBits)
    return false;

  auto registerTy =
      RankedTensorType::get(srcTy.getShape(), elemTy, srcTy.getEncoding());
  auto sharedEnc = cast<ttg::SharedEncodingTrait>(dstTy.getEncoding());
  return tt::getCopyVecBytes(registerTy, sharedEnc) >= kMinAsyncCopyBits / 8;
}

static bool isPipelinedCopy(ttg::AsyncCopyGlobalToLocalOp copyOp,
                            int32_t numStages) {
  auto forOp = copyOp->getParentOfType<scf::ForOp>();
  if (!forOp)
    return false;
  return tt::getNumStagesOrDefault(forOp, numStages) > 1;
}

static bool canKeepAsyncCopy(ttg::AsyncCopyGlobalToLocalOp copyOp,
                             ModuleAxisInfoAnalysis &axisInfo,
                             int32_t numStages) {
  if (copyOp.isIluvatarSmeAsyncCopy())
    return true;
  if (!isPipelinedCopy(copyOp, numStages))
    return false;
  return hasLegalAsyncCopyWidth(copyOp, axisInfo);
}

static unsigned floorPowerOfTwo(unsigned value) {
  if (value == 0)
    return 0;
  return 1u << llvm::Log2_32(value);
}

// The widest vector the fallback load may issue over `maxVec` contiguous
// elements. Where the trunk pass bounds this by the legal cp.async transaction
// sizes, here the bound is whatever LoadOpConversion will emit.
static unsigned getLegalLoadVec(unsigned maxVec, unsigned accessVec) {
  return floorPowerOfTwo(std::min(maxVec, accessVec));
}

static unsigned getMaxVectorElementsOnAxis(Value value, unsigned axis,
                                           unsigned elemBits,
                                           ModuleAxisInfoAnalysis &axisInfo) {
  auto tensorTy = dyn_cast<RankedTensorType>(value.getType());
  if (!tensorTy)
    return 1;
  AxisInfo *info = axisInfo.getAxisInfo(value);
  if (!info || axis >= static_cast<unsigned>(info->getRank()))
    return 1;

  unsigned elemBytes = std::max<unsigned>(elemBits / 8, 1);
  unsigned contiguity = std::max<int64_t>(info->getContiguity(axis), 1);
  unsigned divisibility = std::max<int64_t>(info->getDivisibility(axis), 1);
  unsigned maxMultiple = divisibility;
  if (isa<tt::PointerType>(tensorTy.getElementType()))
    maxMultiple = std::max<unsigned>(divisibility / elemBytes, 1);
  return std::min(contiguity, maxMultiple);
}

static std::optional<ttg::BlockedEncodingAttr>
getCoalescedFallbackLoadEncoding(ttg::AsyncCopyGlobalToLocalOp copyOp,
                                 ModuleAxisInfoAnalysis &axisInfo) {
  auto srcTy = dyn_cast<RankedTensorType>(copyOp.getSrc().getType());
  auto dstTy = dyn_cast<ttg::MemDescType>(copyOp.getResult().getType());
  if (!srcTy || !dstTy)
    return std::nullopt;
  auto blockedEnc = dyn_cast<ttg::BlockedEncodingAttr>(srcTy.getEncoding());
  if (!blockedEnc)
    return std::nullopt;

  Type elemTy = dstTy.getElementType();
  if (!elemTy.isIntOrFloat())
    return std::nullopt;
  unsigned elemBits = elemTy.getIntOrFloatBitWidth();
  if (elemBits == 0)
    return std::nullopt;

  AxisInfo *ptrInfo = axisInfo.getAxisInfo(copyOp.getSrc());
  if (!ptrInfo)
    return std::nullopt;

  SmallVector<unsigned> order(srcTy.getRank());
  std::iota(order.begin(), order.end(), 0);
  llvm::stable_sort(order, [&](unsigned lhs, unsigned rhs) {
    return ptrInfo->getContiguity(lhs) > ptrInfo->getContiguity(rhs);
  });

  Value mask = copyOp.getMask();
  AxisInfo *maskInfo = mask ? axisInfo.getAxisInfo(mask) : nullptr;
  auto sizePerThread = llvm::to_vector(blockedEnc.getSizePerThread());
  unsigned accessVec = getVectorSize(copyOp.getSrc(), axisInfo);

  for (unsigned axis : order) {
    unsigned maxVec =
        getMaxVectorElementsOnAxis(copyOp.getSrc(), axis, elemBits, axisInfo);
    if (maskInfo && axis < static_cast<unsigned>(maskInfo->getRank()))
      maxVec = std::min<unsigned>(
          maxVec, std::max<int64_t>(maskInfo->getConstancy(axis), 1));
    maxVec = std::min<unsigned>(maxVec, srcTy.getShape()[axis]);

    unsigned legalVec = getLegalLoadVec(maxVec, accessVec);
    if (legalVec == 0 || legalVec <= sizePerThread[axis])
      continue;

    SmallVector<unsigned> newSizePerThread(sizePerThread);
    newSizePerThread[axis] = legalVec;
    return ttg::BlockedEncodingAttr::get(
        copyOp.getContext(), srcTy.getShape(), newSizePerThread, order,
        product(blockedEnc.getWarpsPerCTA()),
        product(blockedEnc.getThreadsPerWarp()), blockedEnc.getCTALayout());
  }

  return std::nullopt;
}

static Value convertTensorEncoding(IRRewriter &rewriter, Location loc,
                                   Value value, Attribute encoding) {
  if (!value)
    return value;
  auto ty = dyn_cast<RankedTensorType>(value.getType());
  if (!ty || ty.getEncoding() == encoding)
    return value;
  auto newTy = ty.cloneWithEncoding(encoding);
  return ttg::ConvertLayoutOp::create(rewriter, loc, newTy, value).getResult();
}

static LogicalResult collectErasableTokenUsers(
    Value token, SmallPtrSetImpl<Operation *> &visitedTokenOps,
    SmallPtrSetImpl<Operation *> &localLoadSet,
    SmallVectorImpl<ttg::LocalLoadOp> &localLoads,
    SmallVectorImpl<ttg::AsyncCommitGroupOp> &shrinkCommits,
    SmallVectorImpl<Operation *> &eraseOps) {
  SmallVector<OpOperand *> uses;
  for (OpOperand &use : token.getUses())
    uses.push_back(&use);

  for (OpOperand *use : uses) {
    Operation *user = use->getOwner();
    if (auto localLoad = dyn_cast<ttg::LocalLoadOp>(user)) {
      if (localLoadSet.insert(user).second)
        localLoads.push_back(localLoad);
      continue;
    }

    if (!isa<ttg::AsyncCommitGroupOp, ttg::AsyncWaitOp>(user))
      return failure();

    // Where the trunk pass gives up: the staging fusion groups consecutive
    // copies behind one commit, so a token is dropped from it and the others
    // stay tracked. Only a commit left with nothing joins the erase list.
    if (auto commit = dyn_cast<ttg::AsyncCommitGroupOp>(user))
      if (commit.getInputTokens().size() > 1) {
        shrinkCommits.push_back(commit);
        continue;
      }

    // Rewriting a token out of a multi-token commit/wait would require
    // rebuilding the remaining async dependency chain. Keep this pass
    // conservative and only erase self-contained single-token chains.
    if (user->getNumOperands() != 1)
      return failure();

    if (visitedTokenOps.insert(user).second) {
      if (failed(collectErasableTokenUsers(user->getResult(0), visitedTokenOps,
                                           localLoadSet, localLoads,
                                           shrinkCommits, eraseOps)))
        return failure();
      eraseOps.push_back(user);
    }
  }

  return success();
}

static void recreateLocalLoadWithoutToken(IRRewriter &rewriter,
                                          ttg::LocalLoadOp localLoad) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(localLoad);
  auto replacement = ttg::LocalLoadOp::create(
      rewriter, localLoad.getLoc(), localLoad.getType(), localLoad.getSrc());
  replacement->setAttrs(localLoad->getAttrs());
  localLoad.replaceAllUsesWith(replacement.getResult());
  rewriter.eraseOp(localLoad);
}

static void recreateCommitWithoutToken(IRRewriter &rewriter,
                                       ttg::AsyncCommitGroupOp commit,
                                       Value token) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(commit);
  SmallVector<Value> remaining;
  for (Value input : commit.getInputTokens())
    if (input != token)
      remaining.push_back(input);
  auto replacement =
      ttg::AsyncCommitGroupOp::create(rewriter, commit.getLoc(), remaining);
  commit.getResult().replaceAllUsesWith(replacement.getResult());
  rewriter.eraseOp(commit);
}

static LogicalResult downgradeAsyncCopy(IRRewriter &rewriter,
                                        ttg::AsyncCopyGlobalToLocalOp copyOp,
                                        ModuleAxisInfoAnalysis &axisInfo) {
  SmallPtrSet<Operation *, 8> visitedTokenOps;
  SmallPtrSet<Operation *, 8> localLoadSet;
  SmallVector<ttg::LocalLoadOp> localLoads;
  SmallVector<ttg::AsyncCommitGroupOp> shrinkCommits;
  SmallVector<Operation *> eraseOps;
  if (failed(collectErasableTokenUsers(copyOp.getToken(), visitedTokenOps,
                                       localLoadSet, localLoads, shrinkCommits,
                                       eraseOps)))
    return failure();

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(copyOp);
  auto originalSrcTy = cast<RankedTensorType>(copyOp.getSrc().getType());
  Value src = copyOp.getSrc();
  Value mask = copyOp.getMask();
  Value other = copyOp.getOther();
  if (auto encoding = getCoalescedFallbackLoadEncoding(copyOp, axisInfo)) {
    src = convertTensorEncoding(rewriter, copyOp.getLoc(), src, *encoding);
    mask = convertTensorEncoding(rewriter, copyOp.getLoc(), mask, *encoding);
    other = convertTensorEncoding(rewriter, copyOp.getLoc(), other, *encoding);
  }
  auto load = tt::LoadOp::create(rewriter, copyOp.getLoc(), src, mask, other,
                                 copyOp.getCache(), copyOp.getEvict(),
                                 copyOp.getIsVolatile());
  Value storeValue = load.getResult();
  auto loadTy = cast<RankedTensorType>(storeValue.getType());
  if (loadTy.getEncoding() != originalSrcTy.getEncoding()) {
    auto storeFriendlyTy =
        loadTy.cloneWithEncoding(originalSrcTy.getEncoding());
    storeValue = ttg::ConvertLayoutOp::create(rewriter, copyOp.getLoc(),
                                              storeFriendlyTy, storeValue)
                     .getResult();
  }
  ttg::LocalStoreOp::create(rewriter, copyOp.getLoc(), storeValue,
                            copyOp.getResult());

  for (ttg::LocalLoadOp localLoad : localLoads)
    recreateLocalLoadWithoutToken(rewriter, localLoad);
  for (ttg::AsyncCommitGroupOp commit : shrinkCommits)
    recreateCommitWithoutToken(rewriter, commit, copyOp.getToken());
  for (Operation *op : eraseOps)
    rewriter.eraseOp(op);
  rewriter.eraseOp(copyOp);

  return success();
}

struct DowngradeInvalidAsyncCopyPass
    : public impl::TritonIluvatarTleDowngradeInvalidAsyncCopyBase<
          DowngradeInvalidAsyncCopyPass> {
  using impl::TritonIluvatarTleDowngradeInvalidAsyncCopyBase<
      DowngradeInvalidAsyncCopyPass>::
      TritonIluvatarTleDowngradeInvalidAsyncCopyBase;

  void runOnOperation() override { downgradeCopies(getOperation()); }

  void downgradeCopies(ModuleOp module) {
    ModuleAxisInfoAnalysis axisInfo(module);
    SmallVector<ttg::AsyncCopyGlobalToLocalOp> invalidCopies;
    module.walk([&](ttg::AsyncCopyGlobalToLocalOp copyOp) {
      if (!copyOp->hasAttr(kAsyncStoreAttr))
        return;
      if (canKeepAsyncCopy(copyOp, axisInfo, numStages))
        return;
      invalidCopies.push_back(copyOp);
    });

    IRRewriter rewriter(&getContext());
    for (ttg::AsyncCopyGlobalToLocalOp copyOp : invalidCopies) {
      if (copyOp->getBlock() &&
          failed(downgradeAsyncCopy(rewriter, copyOp, axisInfo))) {
        copyOp.emitError("cannot downgrade invalid async copy with non-trivial "
                         "async token users");
        signalPassFailure();
        return;
      }
    }
  }
};

} // namespace
} // namespace mlir::triton::iluvatar_tle
