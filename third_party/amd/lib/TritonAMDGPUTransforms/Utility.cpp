#include "Utility.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Tools/LayoutUtils.h"

#include <limits>

namespace tt = triton;
namespace ttg = triton::gpu;

namespace deduceMin {
int deduceMinCountInBlock(Block &block,
                          const std::function<int(Operation *)> &countFunc);

// Returns the minimum found when accumulating countFunc(op) between begin and
// end (inclusive)
int deduceMinCountBetweeOps(Operation *beginOp, Operation *endOp,
                            const std::function<int(Operation *)> &countFunc) {
  assert(beginOp && endOp);
  assert(beginOp == endOp || beginOp->isBeforeInBlock(endOp));
  int count = 0;
  for (auto op = beginOp; op != endOp; op = op->getNextNode()) {
    if (auto ifOp = llvm::dyn_cast<scf::IfOp>(op)) {
      assert(!ifOp.getThenRegion().empty() && !ifOp.getElseRegion().empty());
      auto minThen =
          deduceMinCountInBlock(ifOp.getThenRegion().front(), countFunc);
      auto minElse =
          deduceMinCountInBlock(ifOp.getElseRegion().front(), countFunc);
      count += std::min(minThen, minElse);
    } else if (auto forOp = llvm::dyn_cast<scf::ForOp>(op)) {
      if (std::optional<APInt> tripCount = forOp.getStaticTripCount()) {
        uint64_t tcVal = 0;
        if (forOp.getUnsignedCmp() && tripCount->ugt(0))
          tcVal = tripCount->getZExtValue();
        else if (!forOp.getUnsignedCmp() && tripCount->sgt(0))
          tcVal = tripCount->getSExtValue();
        if (tcVal > 0)
          count += tcVal * deduceMinCountInBlock(*forOp.getBody(), countFunc);
      }
    } else {
      count += countFunc(op);
    }
  }
  return count;
}

// Returns the minimum found when accumulating countFunc(op) for all paths
// between the block's start and end op
int deduceMinCountInBlock(Block &block,
                          const std::function<int(Operation *)> &countFunc) {
  if (block.empty())
    return 0;
  return deduceMinCountBetweeOps(&block.front(), &block.back(), countFunc);
}
} // namespace deduceMin

int deduceMinCountOnDefChain(Value defValue, Operation *consumerOp,
                             const std::function<int(Operation *)> &countFunc,
                             int pathSum, int foundMin) {
  using namespace deduceMin;
  // If the value is not defined in the same region as the consumer we need to
  // peel the parent region of consumer until we arrive at value's region
  while (consumerOp->getParentRegion() != defValue.getParentRegion()) {
    pathSum += deduceMin::deduceMinCountBetweeOps(
        &consumerOp->getBlock()->front(), consumerOp, countFunc);
    consumerOp = consumerOp->getParentOp();
  }

  // Break recursion if we arrive at the producer updating the path based on the
  // ops between producer and consumer
  if (Operation *defOp = defValue.getDefiningOp()) {
    pathSum +=
        deduceMinCountBetweeOps(defOp->getNextNode(), consumerOp, countFunc);
    foundMin = std::min(foundMin, pathSum);
    return foundMin;
  }
  // If value is a loop carried argument (BlockArgument) we need to look at
  // initial arguments of the loop and the previous iteration
  if (auto arg = mlir::dyn_cast<BlockArgument>(defValue)) {
    Block *block = arg.getOwner();
    auto forOp = dyn_cast<scf::ForOp>(block->getParentOp());

    // Failed to track, return 0 conservatively.
    if (!forOp || forOp.getBody()->empty()) {
      return 0;
    }

    Operation *firstOpInLoop = &*forOp.getBody()->begin();
    pathSum += deduceMinCountBetweeOps(firstOpInLoop, consumerOp, countFunc);

    // Break recursion early if we exceed previous min
    if (pathSum >= foundMin)
      return foundMin;

    Value incomingVal = forOp.getInitArgs()[arg.getArgNumber() - 1];
    int countLoopInit = deduceMinCountOnDefChain(incomingVal, forOp, countFunc,
                                                 pathSum, foundMin);

    Operation *yieldOp = block->getTerminator();
    Value prevVal = yieldOp->getOperand(arg.getArgNumber() - 1);
    int countPreviousIter = deduceMinCountOnDefChain(
        prevVal, yieldOp, countFunc, pathSum, foundMin);

    return std::min(std::min(countLoopInit, countPreviousIter), foundMin);
  }

  // Unsupported value, return 0 conservatively.
  return 0;
}

int deduceMinCountOnDefChain(Value defValue, Operation *consumerOp,
                             llvm::function_ref<int(Operation *)> countFunc) {
  return deduceMinCountOnDefChain(defValue, consumerOp, countFunc, 0,
                                  std::numeric_limits<int>::max());
}

// Provenance of composePaddedLayoutForAsyncCopyCDNA4 and of the
// warpSize plumbing in composePaddedLayout below (identical to upstream
// 1725224a65eb apart from the CTA/CGA layout rename of this tree). Ported
// from upstream Triton (triton-lang/triton main; first-release tags as given):
// - 8b032cd9ec93acea92ac708dbc88fbac71601145 (#9074) "[AMD] relax padded
//   layout heuristics to smaller block size" [2026-01-13, Triton 3.6.0;
//   first in release v3.7.0]: the rewrite of the row-staggering heuristic.
// - fc26a7c98c263e6c0da71279efe5a52523186490 (#9442) "[AMD] Fix OOM in
//   pipelining with padded layout async copy on GFX950" [2026-02-18,
//   Triton 3.6.0; first in release v3.8.0]: the `wrap == 0` bail-out.
// - 4a89477a857f2d9685a8ee01f3f132014a1467f8 (#9544) "[AMD][BACKEND] Extend
//   padded layout selection for AsyncCopy on GFX9" [2026-03-09, Triton
//   3.6.0; first in release v3.8.0]: 8-bit types, kWidth 16, ds_read_b128 /
//   ds_read_b64_tr bank-conflict handling.
// - 1725224a65ebc2dc7ca2ee1d84458344d93ee797 (#11890) "[AMD] Do not stagger
//   CDNA4 padded layouts over rows that do not exist" [2026-09-29, Triton
//   3.9.0; first in release v3.9.0]: the contigLanes clamp.
//
// On GFX9, lanes in a warp have to write contiguously to shared memory which
// means we can only add padding at warp boundaries. With 64 lanes, this means:
// - Padding intervals must be multiples of 256 bytes for 4-byte loads.
// - Padding intervals must be multiples of 1024 bytes for 16-byte loads.
// To avoid bank conflicts when reading tensors in MFMA layout, we stagger
// continuous rows (non contig dimension) by adding padding that shifts their
// start addresses to different shared memory banks.
// take Mx64xbf16, k contiguous, kWidth=8, for example: (rX stands for row X)
// padding here is set to 16 elements (32 bytes) to avoid bank conflicts
// we can pack r0,r4,r8,r12,r16,r20,r24,r28 to compose a contiguous tile
// r0[0:8), r0[8:16),
//                   r1[0:8), r1[8:16),
//                                     r2[0:8), r2[8:16),
//                                                       r3[0:8), r3[8:16),
// r4[0:8), r4[8:16),
//                   r5[0:8), r5[8:16),
//                                     r6[0:8), r6[8:16),
//                                                       r7[0:8), r7[8:16),
// r8[0:8), r8[8:16),
// when composing padded layout, we first assemble the rows that are continuous.
// in LDS, the rows are arranged as below
//  r0,  r4, r8, r12, r16, r20, r24, r28
// pad,  r1, r5,  r9, r13, r17, r21, r25
// r29, pad, r2,  r6, r10, r14, r18, r22
// r26, r30, pad, r3 ....
ttg::PaddedSharedEncodingAttr composePaddedLayoutForAsyncCopyCDNA4(
    ttg::DotOperandEncodingAttr dotOpEnc, ttg::TensorOrMemDesc srcTy,
    ArrayRef<unsigned> sharedOrder, bool useAsyncCopy, unsigned warpSize) {
  auto *ctx = srcTy.getContext();

  // NYI: padded layouts for tt.load/local_write which is more flexible
  if (!useAsyncCopy) {
    return {};
  }

  auto mfmaEnc = dyn_cast<ttg::AMDMfmaEncodingAttr>(dotOpEnc.getParent());
  if (!mfmaEnc) {
    return {};
  }

  auto shape = srcTy.getShape();
  int rank = shape.size();

  if (rank != 2) {
    return {};
  }

  unsigned bitWidth = getIntOrFloatOrPtrBitWidth(srcTy.getElementType());
  unsigned elemByteWidth = std::max(bitWidth / 8u, 1u);

  if (!llvm::is_contained({1, 2}, elemByteWidth)) {
    return {};
  }

  auto operandIdx = dotOpEnc.getOpIdx();
  auto kWidth = dotOpEnc.getKWidth();
  int kDimIndex = operandIdx == 0 ? 1 : 0;
  bool isKContig = sharedOrder[0] == kDimIndex;
  auto mfmaNonKDim = mfmaEnc.getInstrShape()[operandIdx];
  auto kDim = shape[kDimIndex];
  auto nonKDim = shape[(kDimIndex + 1) % 2];

  // NYI: padding for scales
  if (operandIdx >= 2) {
    return {};
  }

  if (!llvm::is_contained({16, 32}, mfmaNonKDim)) {
    return {};
  }

  if (!llvm::is_contained({4, 8, 16}, kWidth)) {
    return {};
  }

  unsigned kWidthBytes = kWidth * elemByteWidth;
  // TODO: if the actual vecSize is smaller than 16 bytes we can do better by
  // using smaller padding intervals
  unsigned vecSize = 16 / elemByteWidth;
  unsigned elemsPer8Bytes = 8 / elemByteWidth;

  // Determine row(contig) size
  unsigned contigDim = isKContig ? kDim : nonKDim;
  unsigned nonContigDim = isKContig ? nonKDim : kDim;

  // padding to avoid bank conflict
  // The bank conflict pattern depends on the ds_load instruction:
  // 1) ds_read_b128: Uses 64 banks and lanes are grouped into 4 pairs:
  //  Group1: 0-3, 12-15, 20-23, 24-27
  //  Group2: 4-7, 8-11, 16-19, 28-31
  // The upper half of the lanes follow the same pattern.
  // 2) ds_read_b64_tr (and ds_read_b64): Uses 64 banks and lanes are split into
  // 2 groups which access LDS one after another.
  // 3) Others: Use only 32 banks and lanes are split into groups each loading
  // 32 banks.

  bool useDsReadB128 = isKContig && kWidthBytes == 16;
  bool useDsReadB64Tr = !isKContig && kWidthBytes >= 8;

  // Note for isKContig && kWidthBytes == 8 we do use ds_read2_b64 which uses 32
  // banks
  unsigned numberOfBanks = (useDsReadB128 || useDsReadB64Tr) ? 64 : 32;
  unsigned bytesPerBank = 4;
  unsigned elemPerBankRow = (numberOfBanks * bytesPerBank) / elemByteWidth;

  unsigned padding = 0;
  if (useDsReadB128) {
    padding = mfmaNonKDim == 16 ? (kWidth * 2) : kWidth;
  } else if (useDsReadB64Tr) {
    padding = mfmaNonKDim == 16 ? 16 : 32;
  } else {
    padding = elemsPer8Bytes;
  }

  // (upstream Triton 1725224a65eb #11890: this clamp)
  // Clamped to [1, warpSize]: a row wider than a warp still counts as one row
  // per warp below, and a row narrower than a vector cannot make it zero.
  unsigned contigLanes = std::clamp(contigDim / vecSize, 1u, warpSize);
  unsigned wrap = std::min(contigDim, elemPerBankRow) / padding;
  // (upstream Triton fc26a7c98c26 #9442: this bail-out)
  // wrap == 0 means padding > contigDim, which is not a valid configuration
  if (wrap == 0) {
    return {};
  }

  // The staggering of rows only works if we have enough (wrap) rows to stagger.
  // If we have less rows we get bank conflicts. For each pow2 too small we will
  // get 2 times more conflicts.
  unsigned requiredRows = warpSize / contigLanes * wrap;
  unsigned xWayConflicts =
      (nonContigDim >= requiredRows)
          ? 1
          : (llvm::Log2_32(requiredRows / nonContigDim) + 1);
  // Heuristic, for ds_read_b128 we do not tolerate any conflicts but for
  // ds_read_b64(_tr) we tolerate 2-way because swizzling will produce the same
  // number of conflicts.
  if ((useDsReadB128 && xWayConflicts > 1) || xWayConflicts > 2) {
    return {};
  }

  if (xWayConflicts > 1) {
    // We need to adjust the warp to allow for bank conflicts and to produce a
    // valid layout
    wrap /= (1 << (xWayConflicts - 1));
    if (wrap == 0) {
      return {};
    }
  }

  // Use 16 rows wrap if block large enough
  bool useBestWrap = false;
  unsigned bestWrap = 16;
  if (nonContigDim >= warpSize / contigLanes * bestWrap && bestWrap > wrap) {
    useBestWrap = true;
    wrap = bestWrap;
  }

  // We create linear bases mapping from [contigDim, nonContigDim] -> offset,
  std::vector<std::vector<int>> bases;

  // Keep contigSize numbers of elements contiguous in shared memory
  for (int elemLog2 = 0; elemLog2 < llvm::Log2_32(contigDim); elemLog2++)
    bases.push_back({1 << elemLog2, 0});

  // Add rows strided which has the same start offset
  unsigned paddingInterval = warpSize * vecSize;
  unsigned requiredNumBases = llvm::Log2_32(paddingInterval);
  int rowBase = 0;
  for (rowBase = llvm::Log2_32(wrap); bases.size() < requiredNumBases;
       rowBase++)
    bases.push_back({0, 1 << rowBase});

  // Add rows [0, wrap]
  for (int rowLog2 = 0; rowLog2 < llvm::Log2_32(wrap); rowLog2++)
    bases.push_back({0, 1 << rowLog2});

  // Add remaining rows
  for (; rowBase < llvm::Log2_32(nonContigDim); rowBase++)
    bases.push_back({0, 1 << rowBase});

  // Fixup: One ds_read_tr loads 8 bytes so kWidthBytes > 8 will load strided.
  // To account for this we swap rows which are accessed by the rows 16-31
  if (useDsReadB64Tr && mfmaNonKDim == 16 && kWidthBytes == 16) {
    // lane groups wrap at 16 bytes, so we have to exchange
    // rows representing 16 and 8 bytes to avoid bank conflict
    unsigned baseIdxGroup0 = 0;
    unsigned baseIdxGroup1 = 0;
    for (unsigned i = 0; i < bases.size(); i++) {
      if (bases[i][1] == 16 / elemByteWidth)
        baseIdxGroup1 = i;
      if (bases[i][1] == 8 / elemByteWidth)
        baseIdxGroup0 = i;
    }
    assert(baseIdxGroup0 != 0 && baseIdxGroup1 != 0);
    std::swap(bases[baseIdxGroup0], bases[baseIdxGroup1]);
  }

  // Fixup for KContig and mfma32 when reordered rows can not fit in 64banks.
  //
  // FlagTree-original, not upstream: before upstream #9074, this swap ran
  // unconditionally whenever isKContig && mfmaNonKDim == 32 (no
  // `useBestWrap`/`kDim` gate existed). #9074 added both gates when it
  // introduced the dynamic `wrap`/`useBestWrap` machinery, but for a tensor
  // that already qualified for a padded layout under the thresholds this
  // function used to gate on before #9074 (16-bit element type, >= 16KB load,
  // >= 16 rows on both dimensions), the two codepaths can still disagree at the
  // boundary: `wrap` can already equal `bestWrap` without the override firing
  // (`useBestWrap` stays false even though the final wrap is 16), and `kDim`
  // can sit exactly at the new `kDim < 256/elemByteWidth` threshold (false for
  // `kDim == 256/elemByteWidth`, e.g. a 128-element bf16 K dimension). hpc-ops'
  // attention prefill K tile (BM=128, BN=64, D=128, bf16, kWidth=8,
  // mfmaNonKDim=32, contigDim=128 > nonContigDim=64) hits exactly this
  // boundary: #9074 silently drops the swap old upstream always did for it,
  // reordering two padding bases and regressing S=2048 by ~2% versus both
  // vanilla upstream and versus this same tile's un-regressed S>=8192 behavior
  // (see the commit message this is attached to for the measurement).
  //
  // `useBestWrap` and `kDim < 256/elemByteWidth` alone cannot separate this
  // tile from a square one (contigDim == nonContigDim) that upstream #9074
  // *did* mean to change: both evaluate identically for any tile sharing the
  // same (contigDim, kDim, mfmaNonKDim, kWidth) regardless of nonContigDim,
  // since neither inspects nonContigDim. One upstream test
  // (test/TritonGPU/loop-pipeline-hip.mlir, ASYNC block, 128x128 f16) is
  // exactly such a square case with an upstream-updated golden layout for the
  // no-swap order; only the *non-square* (contigDim > nonContigDim) tiles this
  // old threshold used to cover are restored here, so that test's
  // upstream-accepted expectation is left untouched. Only nonContigDim <
  // contigDim, old-threshold-qualifying tiles get the swap back; every
  // genuinely new case (1-byte/fp8 operands, 16-bit blocks under the old
  // 16KB/16-row thresholds, and square 16-bit blocks already accepted under the
  // new heuristic) stays on the dynamic gate #9074/#9544 added.
  bool qualifiesUnderPreRelaxationThresholds =
      elemByteWidth == 2 &&
      static_cast<uint64_t>(shape[0]) * shape[1] * elemByteWidth >= 16384 &&
      std::min(shape[0], shape[1]) >= 16 && nonContigDim < contigDim;
  if (useDsReadB128 && mfmaNonKDim == 32 &&
      (qualifiesUnderPreRelaxationThresholds ||
       (useBestWrap && kDim < (256 / elemByteWidth)))) {
    bool useWideLayout = kWidth == (16 / elemByteWidth);

    // For narrow layouts we need to shift every 16th row to the other half of
    // shared memory banks to read from all banks. For the wide layout we need
    // to ensure every 16th rows start at the same bank so lane groups access
    // different banks. This is done by swapping the bases representing offset
    // 256 (64banks) for wide layouts or 128 (32banks) for narrow layouts with
    // the base of the "16th" row which is after log2(contigDim) bases.
    int offsetBytes = useWideLayout ? 256 : 128;
    int offsetIndex = llvm::Log2_32(offsetBytes);
    int row16Index = llvm::Log2_32(contigDim);
    assert(row16Index < bases.size());
    assert(offsetIndex < bases.size());
    std::swap(bases[offsetIndex], bases[row16Index]);
  }

  // Swap bases to match srcTy dimension order
  if ((isKContig && kDimIndex == 1) || (!isKContig && kDimIndex == 0)) {
    for (auto &p : bases)
      std::swap(p[0], p[1]);
  }

  auto ctaLayout = ttg::getCTALayout(srcTy.getEncoding());
  triton::LinearLayout linearComponent(
      {
          {StringAttr::get(ctx, "offset"), bases},
      },
      triton::standardOutDimNames(ctx, rank));
  linearComponent = triton::gpu::combineCtaCgaWithShape(
      linearComponent, ctaLayout, srcTy.getShape());

  return ttg::PaddedSharedEncodingAttr::get(ctx, {{paddingInterval, padding}},
                                            std::move(linearComponent));
}

ttg::PaddedSharedEncodingAttr
composePaddedLayout(const tt::AMD::TargetInfo &targetInfo,
                    ttg::DotOperandEncodingAttr dotOpEnc,
                    ttg::TensorOrMemDesc srcTy, ArrayRef<unsigned> sharedOrder,
                    bool useAsyncCopy) {
  if (useAsyncCopy &&
      targetInfo.getISAFamily() == triton::AMD::ISAFamily::CDNA4) {
    unsigned warpSize = targetInfo.getWarpSize();
    return composePaddedLayoutForAsyncCopyCDNA4(dotOpEnc, srcTy, sharedOrder,
                                                useAsyncCopy, warpSize);
  }
  return {};
}
