/*
 * Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
 * All Rights Reserved.
 *
 *    Licensed under the Apache License, Version 2.0 (the "License"); you may
 *    not use this file except in compliance with the License. You may obtain
 *    a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 *    Unless required by applicable law or agreed to in writing, software
 *    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *    License for the specific language governing permissions and limitations
 *    under the License.
 */

// Iluvatar-specific matmul acceleration pass, forked from the core
// TritonGPUAccelerateMatmul pass (which is now NVIDIA-only). The Iluvatar
// TCU/SME/IluvatarMmaEncoding path lives here. The NVIDIA-only rewrite patterns
// (MMAv2/v3 WGMMA, MMAv5/tcgen5, scaled MMA) are intentionally absent: they
// always no-op on Corex compute capabilities (71/80/81).

#include <algorithm>

#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/MLIRTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/OpInterfaces.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/DecomposeScaledBlocked.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/StrUtil.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"

#include "Dialect/TritonILUVATARGPU/IR/CorexCapabilities.h"
#include "Dialect/TritonILUVATARGPU/IR/CorexConstants.h"
#include "Dialect/TritonILUVATARGPU/Utility/CommonUtils.h"
#include "TritonILUVATARGPUTransforms/Passes.h"

#define DEBUG_TYPE "iluvatar-accelerate-matmul"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using ::mlir::LLVM::ILUVATAR::analyzeDotChain;
using ::mlir::LLVM::ILUVATAR::DotChainInfo;

namespace mlir {
namespace triton {
namespace gpu {

namespace {

static int getMMAVersionSafe(int computeCapability, DotOp op) {
  CorexGeneration gen = corexGenerationFromCapability(computeCapability);
  assert(gen != CorexGeneration::Unknown &&
         "Corex computeCapability not supported");
  int baseVersion = corexVersionMajor(gen);
  if (supportMMA(op, baseVersion))
    return baseVersion;
  return 0;
}

static unsigned clampWarpsAlongDim(int64_t shape, int64_t shapePerWarp,
                                   int numWarps) {
  return static_cast<unsigned>(std::clamp(shape / shapePerWarp, int64_t{1},
                                          static_cast<int64_t>(numWarps)));
}

static unsigned largestPow2AtMost(unsigned cap) {
  unsigned p = 1;
  while (p * 2 <= cap)
    p *= 2;
  return p;
}

static SmallVector<unsigned, 3> warpsBiasedTo(unsigned preferredDim,
                                              ArrayRef<int64_t> shape,
                                              int64_t mDim, int64_t nDim,
                                              int numWarps) {
  const unsigned launchedWarps = static_cast<unsigned>(numWarps);
  SmallVector<unsigned, 2> capacity = {
      largestPow2AtMost(clampWarpsAlongDim(shape[0], mDim, numWarps)),
      largestPow2AtMost(clampWarpsAlongDim(shape[1], nDim, numWarps))};
  SmallVector<unsigned, 3> warpsPerTile = {1, 1};
  warpsPerTile[preferredDim] = capacity[preferredDim];
  warpsPerTile[1 - preferredDim] =
      std::max(1u, launchedWarps / warpsPerTile[preferredDim]);

  // If the output has enough legal 16x16 warp tiles, every launched warp must
  // own a distinct tile. Otherwise LinearLayout maps excess warp IDs modulo
  // the physical tile capacity and silently duplicates S2R and MMA work.
  if (capacity[0] * capacity[1] >= launchedWarps)
    assert(warpsPerTile[0] <= capacity[0] && warpsPerTile[1] <= capacity[1] &&
           "Iluvatar MMA warps must own unique output tiles");
  assert(warpsPerTile[0] * warpsPerTile[1] == launchedWarps &&
         "Iluvatar MMA layout must consume every launched warp");
  return warpsPerTile;
}

static SmallVector<unsigned, 3> greedyWarpsPerTile(ArrayRef<int64_t> shape,
                                                   int64_t mDim, int64_t nDim,
                                                   int numWarps) {
  SmallVector<int64_t, 2> tensorShape = {shape[0], shape[1]};
  SmallVector<unsigned, 3> ret = {1, 1};
  do {
    if (ret[0] * ret[1] >= static_cast<unsigned>(numWarps))
      break;
    if (tensorShape[0] / (mDim * 2) / ret[0] >=
        tensorShape[1] / nDim / ret[1]) {
      if (ret[0] < static_cast<unsigned>(tensorShape[0] / mDim)) {
        ret[0] *= 2;
      } else {
        ret[1] *= 2;
      }
    } else {
      ret[1] *= 2;
    }
  } while (true);

  if (ret[1] * static_cast<unsigned>(nDim) >
      static_cast<unsigned>(tensorShape[1]))
    return {ret[1], ret[0]};

  return ret;
}

// A-only chains prefer M, B-only chains prefer N. A mixed chain has no
// unambiguous preferred direction and uses the ordinary GEMM split.
static SmallVector<unsigned, 3>
chooseWarps(ArrayRef<int64_t> shape, int numWarps, bool anyA, bool anyB,
            std::pair<int64_t, int64_t> shapePerWarp) {
  auto [mDim, nDim] = shapePerWarp;
  if (anyA != anyB)
    return warpsBiasedTo(anyA ? 0 : 1, shape, mDim, nDim, numWarps);
  return greedyWarpsPerTile(shape, mDim, nDim, numWarps);
}

SmallVector<unsigned, 3>
TCUWarpsPerTile(DotOpInterface dotOp, ArrayRef<int64_t> shape, int numWarps,
                std::pair<int64_t, int64_t> shapePerWarp) {
  if (shape.size() == 3)
    return {static_cast<unsigned>(numWarps), 1, 1};
  DotChainInfo chain;
  analyzeDotChain(dotOp, chain);
  return chooseWarps(shape, numWarps, chain.useAsA || chain.defAsA,
                     chain.useAsB || chain.defAsB, shapePerWarp);
}

SmallVector<unsigned, 3>
getWarpsPerTile(DotOpInterface dotOp, const ArrayRef<int64_t> shape,
                int version, int numWarps,
                const SmallVector<unsigned, 3> &instrShape) {
  switch (static_cast<CorexGeneration>(version)) {
  // MR tiles the result in 16x16 TCU steps.
  case CorexGeneration::MR:
    return TCUWarpsPerTile(dotOp, shape, numWarps,
                           {instrShape[0], instrShape[1]});
  default:
    assert(false && "not supported version");
    return {0, 0};
  }
}

static bool bwdFilter(Operation *op) {
  return (op->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(op)) ||
         isView(op) ||
         isa<Fp4ToFpOp, LoadOp, DescriptorLoadOp, BroadcastOp, ConvertLayoutOp>(
             op);
}

// Finds the bitwidth with which the value x is loaded.
static int computeOrigBitWidth(Value x) {
  SetVector<Operation *> slice;
  mlir::BackwardSliceOptions opt;
  opt.omitBlockArguments = true;
  opt.filter = bwdFilter;
  (void)getBackwardSlice(x, &slice, opt);

  if (llvm::any_of(slice, [](Operation *op) { return isa<Fp4ToFpOp>(op); }))
    return 4;

  int origBitWidth = getElementTypeOrSelf(x).getIntOrFloatBitWidth();
  for (auto op : slice) {
    if (isa<LoadOp, DescriptorLoadOp>(op)) {
      if (auto tensorTy =
              dyn_cast<RankedTensorType>(op->getResultTypes().front())) {
        origBitWidth =
            std::min<int>(origBitWidth, tensorTy.getElementTypeBitWidth());
      }
    }
  }
  // On Iluvatar the TCU dot operand kWidth is fixed by the real element dtype
  // (kWidth = 32 / bitwidth). Halving across a JoinOp would yield the wrong
  // kWidth, so the JoinOp halving that the NVIDIA path applies is skipped here.
  return origBitWidth;
}

static int getDotOperandBitWidth(Value v) {
  int orig = computeOrigBitWidth(v);
  int current = cast<RankedTensorType>(v.getType()).getElementTypeBitWidth();
  // Width-changing casts (e.g. sitofp i8 -> f32) happen before the dot; the
  // dot operand encoding must match the tensor's actual element type.
  return std::max(orig, current);
}

static IluvatarMmaEncodingAttr
createMMAEncodingForDot(DotOpInterface dotOp, int versionMajor,
                        ArrayRef<unsigned> plannedWarps) {
  auto oldRetType = cast<RankedTensorType>(dotOp.getD().getType());
  auto oldAType = cast<RankedTensorType>(dotOp.getA().getType());

  int numWarps = lookupNumWarps(dotOp);

  int versionMinor = 0;
  // Only generations with a TCU dot lowering may proceed. When supportMMA
  // rejects the op (e.g. f16 accumulator), getMMAVersionSafe returns 0 — exit
  // early so BlockedToMMA can fall back to FMA instead of calling
  // mmaVersionToInstrShape(0). QS has no TCU path yet and is rejected here too.
  auto generation = static_cast<CorexGeneration>(versionMajor);
  if (!isMR(generation)) {
    return {};
  }

  auto CTALayout = getCTALayout(oldRetType.getEncoding());
  auto retShapePerCTA = getShapePerCTA(oldRetType);
  auto instrShape = mmaVersionToInstrShape(versionMajor, retShapePerCTA,
                                           oldAType.getElementType(), numWarps);
  auto warpsPerTile = getWarpsPerTile(dotOp, retShapePerCTA, versionMajor,
                                      numWarps, instrShape);
  if (!plannedWarps.empty())
    warpsPerTile.assign(plannedWarps.begin(), plannedWarps.end());

  return IluvatarMmaEncodingAttr::get(oldRetType.getContext(), versionMajor,
                                      versionMinor, warpsPerTile, CTALayout,
                                      instrShape);
}

static Value convertDotOperandForMMA(Value v, int opIdx, int bitwidth,
                                     RankedTensorType newRetType,
                                     PatternRewriter &rewriter,
                                     unsigned useSme = 0) {
  auto minType = bitwidth > 0 ? rewriter.getIntegerType(bitwidth) : v.getType();
  auto vType = cast<RankedTensorType>(v.getType());
  auto newVEncoding = DotOperandEncodingAttr::get(
      v.getContext(), opIdx, newRetType.getEncoding(), minType, useSme);
  auto newVType = vType.cloneWithEncoding(newVEncoding);
  return ConvertLayoutOp::create(rewriter, v.getLoc(), newVType, v);
}

// The row stride the Corex SME engine should walk for a dot operand, or 0 when
// the operand cannot be fed by an SME load.
//
// Eligibility is read off the alignment lattice rather than the operand's
// runtime shape: `corexFlag` records the per-index step of the address
// arithmetic on each axis, and `stride` records the row stride the caller
// declared for the base pointer through `tt.corex_stride`. A pointer the caller
// did not declare keeps an unknown flag, which is what denies SME here.
unsigned getCorexAttr(DotOp &dotOp, int operandIdx,
                      ModuleAxisInfoAnalysis &axisInfoAnalysis, bool useSme) {
  if (!useSme)
    return 0;
  Value dotOperand = NULL;
  if (operandIdx == 0)
    dotOperand = dotOp.getA();
  else if (operandIdx == 1)
    dotOperand = dotOp.getB();
  else
    return 0;
  auto opType = dyn_cast<RankedTensorType>(dotOperand.getType());
  auto convert = dotOperand.getDefiningOp<ConvertLayoutOp>();
  // A widened operand (f16 load, extf, f32 dot) still moves the narrower
  // memory element through the tile, so size the tile by that width.
  Value memValue = convert ? convert.getSrc() : dotOperand;
  while (auto ext = memValue.getDefiningOp<arith::ExtFOp>())
    memValue = ext.getIn();
  unsigned elemBits = 0;
  if (auto memType = dyn_cast<RankedTensorType>(memValue.getType()))
    elemBits = memType.getElementTypeBitWidth();
  int typeBytes = elemBits / 8;
  if (typeBytes < 1)
    return 0;
  auto sme_dim = kSmeTileContigBytes / typeBytes;
  bool shapeCanUse = true;
  auto opAxisInfo = axisInfoAnalysis.getAxisInfo(dotOperand);
  if (convert && opType) {
    auto covLayout =
        dyn_cast<BlockedEncodingAttr>(convert.getSrc().getType().getEncoding());
    if (!covLayout || !opAxisInfo)
      return 0;
    auto ptrOffset = opAxisInfo->getCorexFlag(covLayout.getOrder()[0]);
    auto dim = covLayout.getOrder()[0] == 1 ? opType.getShape()[1]
                                            : opType.getShape()[0];
    if (dim < sme_dim)
      shapeCanUse = false;
    // The hardware tile spans 16 lines across the strided dimension. A shorter
    // operand makes the transfer emitter compute zero tiles and move nothing,
    // leaving the dot to read shared memory that was never written.
    if (opType.getShape()[covLayout.getOrder()[1]] < kSmeTileRows)
      shapeCanUse = false;
    if (typeBytes == 1 && operandIdx ^ covLayout.getOrder()[1] &&
        opType.getShape()[covLayout.getOrder()[1]] < 32)
      shapeCanUse = false;
    auto strideFlag = opAxisInfo->getCorexFlag(covLayout.getOrder()[1]);
    auto stride = opAxisInfo->getStride();
    LDBG("[getCorexAttr] operandIdx="
         << operandIdx << " elemBits=" << elemBits
         << " shapeCanUse=" << shapeCanUse << " ptrOffset(order0)=" << ptrOffset
         << " strideFlag(order1)=" << strideFlag << " stride=" << stride
         << " sme_dim=" << sme_dim << " order=[" << covLayout.getOrder()[0]
         << "," << covLayout.getOrder()[1] << "]");
    if (ptrOffset != AxisInfo::kUnknownCorexFlag && shapeCanUse &&
        ptrOffset != 0 && ptrOffset % sme_dim == 0 && strideFlag == stride &&
        stride % sme_dim == 0)
      return stride;
  }
  return 0;
}

// Coordinate only data-connected dots. Same-region slices include shared
// inputs and joined results; direct A/B edges also follow loop-carried values.
// Pick one split on the component's common tile capacity. If no common split
// fits, leave each dot to its capacity-bounded local policy.
using WarpPlan = DenseMap<Operation *, SmallVector<unsigned, 3>>;
static WarpPlan planDotWarps(ModuleOp module, int capability) {
  SmallVector<DotOp> dots;
  DenseMap<Operation *, unsigned> ids;
  module.walk([&](DotOp dot) {
    if (dot.getType().getRank() == 2 && getMMAVersionSafe(capability, dot)) {
      ids[dot] = dots.size();
      dots.push_back(dot);
    }
  });
  SmallVector<unsigned> parent(dots.size());
  for (unsigned i = 0; i < dots.size(); ++i)
    parent[i] = i;
  auto root = [&](auto &&self, unsigned i) -> unsigned {
    return parent[i] == i ? i : parent[i] = self(self, parent[i]);
  };
  auto unite = [&](unsigned a, unsigned b) {
    parent[root(root, b)] = root(root, a);
  };
  DenseSet<Operation *> visited;
  for (unsigned i = 0; i < dots.size(); ++i) {
    DotOp seed = dots[i];
    if (!visited.contains(seed)) {
      auto filter = [&](Operation *op) {
        if (op->getParentRegion() != seed->getParentRegion())
          return false;
        if (isa<DotOp>(op))
          return ids.contains(op);
        if (op->hasTrait<OpTrait::ConstantLike>())
          return false;
        if (!bwdFilter(op))
          return false;
        return llvm::any_of(op->getResultTypes(), [](Type type) {
          auto tensor = dyn_cast<RankedTensorType>(type);
          return tensor && tensor.getRank() == 2 &&
                 isa<FloatType>(tensor.getElementType());
        });
      };
      auto slice = mlir::getSlice(seed, {filter}, {filter});
      for (Operation *op : slice)
        if (auto it = ids.find(op); it != ids.end()) {
          visited.insert(op);
          unite(i, it->second);
        }
      visited.insert(seed);
    }
    LLVM::ILUVATAR::walkFirstDotUsers(seed.getResult(), [&](DotOpInterface next,
                                                            Value reached) {
      auto it = ids.find(next.getOperation());
      if (it != ids.end() && (next.getA() == reached || next.getB() == reached))
        unite(i, it->second);
    });
  }
  WarpPlan plan;
  for (unsigned i = 0; i < dots.size(); ++i) {
    if (root(root, i) != i)
      continue;
    unsigned warps = lookupNumWarps(dots[i]);
    unsigned capM = warps, capN = warps;
    bool anyA = false, anyB = false, compatible = true;
    SmallVector<DotOp> members;
    for (unsigned j = 0; j < dots.size(); ++j) {
      if (root(root, j) != i)
        continue;
      DotOp dot = dots[j];
      members.push_back(dot);
      compatible &= lookupNumWarps(dot) == warps;
      auto shape = getShapePerCTA(dot.getType());
      auto instrShape = mmaVersionToInstrShape(
          getMMAVersionSafe(capability, dot), shape,
          dot.getA().getType().getElementType(), lookupNumWarps(dot));
      capM = std::min(capM, largestPow2AtMost(clampWarpsAlongDim(
                                shape[0], instrShape[0], warps)));
      capN = std::min(capN, largestPow2AtMost(clampWarpsAlongDim(
                                shape[1], instrShape[1], warps)));
      DotChainInfo chain;
      analyzeDotChain(dot, chain);
      anyA |= chain.useAsA || chain.defAsA;
      anyB |= chain.useAsB || chain.defAsB;
    }
    if (!compatible || members.size() < 2 || capM * capN < warps)
      continue;
    // Capacities are already in instruction tiles; choose the common split
    // in tile units instead of reconstructing a hard-coded element shape.
    int64_t commonTiles[] = {int64_t(capM), int64_t(capN)};
    auto wpt = chooseWarps(commonTiles, warps, anyA, anyB, {1, 1});
    for (DotOp dot : members)
      plan[dot] = wpt;
  }
  return plan;
}

using MMAPlan = DenseMap<Operation *, IluvatarMmaEncodingAttr>;

// Choose all MMA layouts before rewriting any dot: one load can feed several
// A/B operands, and their physical SME formats must agree. Ordinary readers
// impose no format requirement; SmeLoad gives them an inverse shared view.
static MMAPlan planDotMMA(ModuleOp module, int capability, unsigned useSme,
                          ModuleAxisInfoAnalysis &axisInfo,
                          const WarpPlan &warpPlan) {
  MMAPlan plan;
  module.walk([&](DotOp dot) {
    auto mma = createMMAEncodingForDot(dot, getMMAVersionSafe(capability, dot),
                                       warpPlan.lookup(dot));
    if (!mma)
      return;
    plan[dot] = mma;
  });
  return plan;
}

class BlockedToMMA : public mlir::OpRewritePattern<DotOp> {
  int computeCapability;
  unsigned useSme;
  ModuleAxisInfoAnalysis &axisInfoAnalysis;
  const WarpPlan &warpPlan;
  const MMAPlan &mmaPlan;

public:
  BlockedToMMA(mlir::MLIRContext *context, int computeCapability, int benefit,
               unsigned useSme, ModuleAxisInfoAnalysis &axisInfoAnalysis,
               const WarpPlan &warpPlan, const MMAPlan &mmaPlan)
      : OpRewritePattern<DotOp>(context, benefit),
        computeCapability(computeCapability), useSme(useSme),
        axisInfoAnalysis(axisInfoAnalysis), warpPlan(warpPlan),
        mmaPlan(mmaPlan) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    if (corexGenerationFromCapability(computeCapability) ==
        CorexGeneration::Unknown)
      return failure();
    // TODO: Check data-types and SM compatibility
    auto retType = dotOp.getType();
    if (!retType.getEncoding() ||
        mlir::isa<IluvatarMmaEncodingAttr>(retType.getEncoding()))
      return failure();

    Value a = dotOp.getA();
    Value b = dotOp.getB();
    auto oldAType = cast<RankedTensorType>(a.getType());
    auto oldBType = cast<RankedTensorType>(b.getType());
    auto oldRetType = cast<RankedTensorType>(dotOp.getType());

    // Corex devices have no F64 tensor core; F64 dots always fall back to FMA.
    if (oldAType.getElementType().isF64() ||
        oldBType.getElementType().isF64() ||
        oldRetType.getElementType().isF64()) {
      return failure();
    }

    auto mmaVersion = getMMAVersionSafe(computeCapability, dotOp);
    unsigned aUseSme = getCorexAttr(dotOp, 0, axisInfoAnalysis, useSme);
    auto mmaEncoding = mmaPlan.lookup(dotOp);
    if (!mmaEncoding) {
      // Scaled-dot decomposition can introduce dots during greedy rewriting.
      // They have no shared-producer plan of their own.
      mmaEncoding =
          createMMAEncodingForDot(dotOp, mmaVersion, warpPlan.lookup(dotOp));
    }
    // A null encoding means createMMAEncodingForDot declined the version even
    // though it is in range (e.g. Iluvatar QS); everything below would
    // null-deref newRetType, so fall back to FMA instead.
    if (!mmaEncoding)
      return failure();
    auto newRetType = oldRetType.cloneWithEncoding(mmaEncoding);
    Value newAcc = ConvertLayoutOp::create(rewriter, dotOp.getLoc(), newRetType,
                                           dotOp.getC());

    Operation *newDot = nullptr;

    int minBitwidth =
        std::min(getDotOperandBitWidth(a), getDotOperandBitWidth(b));
    unsigned bUseSme = getCorexAttr(dotOp, 1, axisInfoAnalysis, useSme);
    a = convertDotOperandForMMA(a, 0, minBitwidth, newRetType, rewriter,
                                aUseSme);
    b = convertDotOperandForMMA(b, 1, minBitwidth, newRetType, rewriter,
                                bUseSme);
    newDot =
        DotOp::create(rewriter, dotOp.getLoc(), newRetType, a, b, newAcc,
                      dotOp.getInputPrecision(), dotOp.getMaxNumImpreciseAcc());

#ifdef __ILUVATAR_TLE__
    Attribute explicitEncoding = getTleExplicitResultEncoding(dotOp, 0);
    auto result = rewriter.replaceOpWithNewOp<ConvertLayoutOp>(
        dotOp, dotOp.getType(), newDot->getResult(0));
    if (explicitEncoding)
      setTleExplicitResultEncoding(result, 0, explicitEncoding);
#else
    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, dotOp.getType(),
                                                 newDot->getResult(0));
#endif
    return success();
  }
};

} // namespace

static Value promoteOperand(OpBuilder &builder, Location loc, Value operand,
                            Type promotedType) {
  Type tensorPromotedType = cast<RankedTensorType>(operand.getType())
                                .cloneWith(std::nullopt, promotedType);
  Type operandElType =
      cast<RankedTensorType>(operand.getType()).getElementType();
  if (type::isFloat8(operandElType)) {
    Value promoted =
        FpToFpOp::create(builder, loc, tensorPromotedType, operand);
    auto operandType = cast<RankedTensorType>(operand.getType());
    // Recompute dot encoding: fp8 kWidth=4 becomes f16 kWidth=2 after promotion
    // to get correct LL for f16. Only an MMA parent carries a kWidth at all; a
    // dot fed to the FMA path has a blocked parent, where a non-zero kWidth is
    // invalid, and its encoding already survives the element-type change above.
    //
    // The SME flag does not survive it. Its tile geometry was picked for the
    // width the operand had in global memory, so carrying it over would stage
    // the operand as 8-bit tiles and then read them back as f16. Dropping it
    // leaves the promoted operand on the ordinary shared-memory path.
    auto dotEnc = dyn_cast<DotOperandEncodingAttr>(operandType.getEncoding());
    if (dotEnc && isa<IluvatarMmaEncodingAttr>(dotEnc.getParent())) {
      auto promotedEncoding = DotOperandEncodingAttr::get(
          operand.getContext(), dotEnc.getOpIdx(), dotEnc.getParent(),
          promotedType, /*useSme=*/0);
      auto promotedDotType = cast<RankedTensorType>(tensorPromotedType)
                                 .cloneWithEncoding(promotedEncoding);
      promoted =
          ConvertLayoutOp::create(builder, loc, promotedDotType, promoted);
    }
    return promoted;
  }
  return arith::ExtFOp::create(builder, loc, tensorPromotedType, operand);
}

// Give an fp8 dot that asks for an f16 result an f32 accumulator, narrowing the
// result afterwards.
//
// The TCU accumulates in f32 for every operand type we lower. CQ's hardware
// does have an f16-accumulator fp8 mad, but the result register layout we have
// was measured for the 32-bit accumulator, so that variant is not used and
// supportMMA turns f16 results away. Left alone, such a dot has no TCU form at
// all and falls back to the scalar path. Accumulating in f32 and truncating
// keeps it on the TCU and is strictly more accurate than the f16 accumulation
// the caller asked for.
static void widenFp8DotAccumulator(ModuleOp mod) {
  SmallVector<DotOp> targets;
  mod.walk([&](DotOp dotOp) {
    Type aElTy = dotOp.getA().getType().getElementType();
    if (llvm::isa<Float8E5M2Type, Float8E4M3FNType>(aElTy) &&
        dotOp.getType().getElementType().isF16())
      targets.push_back(dotOp);
  });

  for (DotOp dotOp : targets) {
    OpBuilder builder(dotOp);
    Location loc = dotOp.getLoc();
    RankedTensorType narrowTy = dotOp.getType();
    auto wideTy = cast<RankedTensorType>(
        narrowTy.cloneWith(std::nullopt, builder.getF32Type()));

    Value wideAcc = arith::ExtFOp::create(builder, loc, wideTy, dotOp.getC());
    Value wideDot =
        DotOp::create(builder, loc, wideTy, dotOp.getA(), dotOp.getB(), wideAcc,
                      dotOp.getInputPrecision(), dotOp.getMaxNumImpreciseAcc());
    Value narrowed = arith::TruncFOp::create(builder, loc, narrowTy, wideDot);

    dotOp.replaceAllUsesWith(narrowed);
    dotOp.erase();
  }
}

static void decomposeMixedModeDotOp(ModuleOp mod, int computeCapability) {
  mod.walk([=](DotOp dotOp) -> void {
    auto D = dotOp.getD();
    OpBuilder builder(dotOp);
    Type AElType = dotOp.getA().getType().getElementType();
    Type promoteType;
    IluvatarMmaEncodingAttr mmaLayout =
        dyn_cast<IluvatarMmaEncodingAttr>(D.getType().getEncoding());
    if (mmaLayout) {
      bool isFP8 = llvm::isa<Float8E5M2Type, Float8E4M3FNType>(AElType);
      if (!isFP8)
        return;
      promoteType = builder.getF16Type();
    } else {
      // FMA case.
      Type AElType = dotOp.getA().getType().getElementType();
      Type DElType = D.getType().getElementType();
      if (AElType == DElType)
        return;
      promoteType = DElType;
    }
    Location loc = dotOp.getLoc();
    Value promotedA = promoteOperand(builder, loc, dotOp.getA(), promoteType);
    Value promotedB = promoteOperand(builder, loc, dotOp.getB(), promoteType);
    dotOp.setOperand(0, promotedA);
    dotOp.setOperand(1, promotedB);
  });
}

// Transpose scaled_dot ops that have a scale on lhs.
static void transposeDotOp(DotScaledOp dotOp) {
  OpBuilder builder(dotOp);
  Value lhs = dotOp.getA();
  std::array<int, 2> transOrder = {1, 0};
  Value lhsTransposed = TransOp::create(builder, lhs.getLoc(), lhs, transOrder);
  Value rhs = dotOp.getB();
  Value rhsTransposed = TransOp::create(builder, rhs.getLoc(), rhs, transOrder);
  Value c = dotOp.getC();
  Value cTransposed = TransOp::create(builder, c.getLoc(), c, transOrder);
  Value result = DotScaledOp::create(
      builder, dotOp.getLoc(), cTransposed.getType(), rhsTransposed,
      lhsTransposed, cTransposed, dotOp.getBScale(), dotOp.getAScale(),
      dotOp.getBElemType(), dotOp.getAElemType(), dotOp.getFastMath());
  Operation *transposedResult =
      TransOp::create(builder, result.getLoc(), result, transOrder);
#ifdef __ILUVATAR_TLE__
  if (Attribute encoding = getTleExplicitResultEncoding(dotOp, 0))
    setTleExplicitResultEncoding(transposedResult, 0, encoding);
#endif
  dotOp.replaceAllUsesWith(transposedResult);
  dotOp.erase();
}

static void transposeDots(ModuleOp m) {
  // TODO: extend to regular dot when it is profitable. For instance when we may
  // want to use rhs from register for mmav3.
  SmallVector<DotScaledOp> toTranspose;
  m.walk([&](DotScaledOp dotOp) -> void {
    if (dotOp.getAScale() == nullptr && dotOp.getBScale() != nullptr)
      toTranspose.push_back(dotOp);
  });
  for (DotScaledOp dotOp : toTranspose) {
    transposeDotOp(dotOp);
  }
}

#define GEN_PASS_DECL_TRITONILUVATARGPUACCELERATEMATMUL
#define GEN_PASS_DEF_TRITONILUVATARGPUACCELERATEMATMUL
#include "TritonILUVATARGPUTransforms/Passes.h.inc"

class TritonILUVATARGPUAccelerateMatmulPass
    : public impl::TritonILUVATARGPUAccelerateMatmulBase<
          TritonILUVATARGPUAccelerateMatmulPass> {
public:
  using impl::TritonILUVATARGPUAccelerateMatmulBase<
      TritonILUVATARGPUAccelerateMatmulPass>::
      TritonILUVATARGPUAccelerateMatmulBase;

  TritonILUVATARGPUAccelerateMatmulPass() = default;
  TritonILUVATARGPUAccelerateMatmulPass(int computeCapability,
                                        unsigned useSme) {
    this->computeCapability = computeCapability;
    this->useSme = useSme;
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    auto computeCapability = getNVIDIAComputeCapability(m);
    // We could do this generically if we manage to improve the heuristics
    // reverted in these two PRs https://github.com/triton-lang/triton/pull/5834
    // https://github.com/triton-lang/triton/pull/5837
    transposeDots(m);
    // Before layout selection, so the widened dot is offered to BlockedToMMA.
    widenFp8DotAccumulator(m);

    mlir::RewritePatternSet patterns(context);
    constexpr int benefitDefault = 1;

    auto warpPlan = planDotWarps(m, computeCapability);
    ModuleAxisInfoAnalysis axisInfoAnalysis(m);
    auto mmaPlan = planDotMMA(m, computeCapability, this->useSme,
                              axisInfoAnalysis, warpPlan);
    patterns.add<BlockedToMMA>(context, computeCapability, benefitDefault,
                               this->useSme, axisInfoAnalysis, warpPlan,
                               mmaPlan);
    // TODO: add SME for scaled-dot, split Greedy into two patterns, one for
    // scaled-dot, one for BlockedToMMA to use axisInfoAnalysis.
    populateDecomposeScaledBlockedPatterns(patterns, benefitDefault);

    if (applyPatternsGreedily(m, std::move(patterns)).failed()) {
      signalPassFailure();
    }
    // Now that we have picked the mma type, decompose dot that are not natively
    // supported.
    decomposeMixedModeDotOp(m, computeCapability);
  }
};

} // namespace gpu
} // namespace triton
} // namespace mlir

namespace mlir {

std::unique_ptr<Pass>
createTritonILUVATARGPUAccelerateMatmulPass(int computeCapability,
                                            unsigned useSme) {
  return std::make_unique<triton::gpu::TritonILUVATARGPUAccelerateMatmulPass>(
      computeCapability, useSme);
}

} // namespace mlir
