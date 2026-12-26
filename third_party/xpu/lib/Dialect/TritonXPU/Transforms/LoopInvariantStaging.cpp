//===----------------------------------------------------------------------===//
// TritonXPULoopInvariantStaging
//
// Two loop-invariant hoisting / staging optimizations over LoopGrid's grid
// `scf.for`:
//
// 1. DiscreteSame `divsi` staging (gated by `enableDivStaging`):
//    Stage a loop-invariant, read-only, small-packet `gm2lm` out of the grid
//    `scf.for` into a cluster-shared SM buffer once in the preheader, then read
//    from that staged buffer inside the loop with
//    `triton_xpu.load_scalar_indexed`.
//
// 2. Small-C Periodic Modulo LICM (`XBLOCK % C == 0`, gated by
// `enableSmallCLicm`):
//    Recognizes read-only unmasked `gm2lm` / `gm2lm_mask` ops inside LoopGrid's
//    `scf.for` (or a direct child tiling `scf.for`) whose pointer offset is
//    `remsi(xindex, dense<C>)` with `xindex = pid * XBLOCK + make_range(0,
//    chunk)` where `XBLOCK % C == 0` (and `chunk % C == 0` when inside a tiling
//    loop). Since `(pid * XBLOCK + lane) % C == lane % C`, the loaded values
//    are 100% loop-invariant:
//      * Path A (LM Hoist): when total per-core LM (including fresh allocas to
//        de-alias any MemoryInplace-shared buffers) fits within `lmBudget`,
//        hoist fresh `AllocaOp` + `GM2LMOp` (batched ASYNC + single LM mfence)
//        before `LoopGrid`'s `scf.for`, with offset rewritten to
//        `remsi(make_range(0, chunk), dense<C>)`. Zero cluster sync overhead.
//      * Path B (SM Staging): when LM headroom is exceeded (or `forceSM`),
//        bump-allocate disjoint 64B-aligned slots in the top 128 KB SM staging
//        pool, stage each unique `C`-element param table once via batched
//        `triton_xpu.stage_sm`, replace in-loop `triton_xpu.load` ops with
//        vectorized `triton_xpu.load_periodic_sm`, and erase dead LM allocas.
//
// Both paths share a single per-loop top-down 64B-aligned SM bump allocator
// inside [128KB, 256KB - 64B) (preserving top 64B for .sh.amo) so multiple
// staged buffers never collide.
//===----------------------------------------------------------------------===//

#include "triton/Analysis/NewAnalysis/Utility.h"
#include "triton/Dialect/LLVMXPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/Transforms/Passes.h"
#include "triton/Tools/Sys/GetEnv.hpp"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "tritonxpu-loop-invariant-staging"

namespace mlir {
namespace triton {
namespace xpu {

#define GEN_PASS_DEF_TRITONXPULOOPINVARIANTSTAGING
#include "triton/Dialect/TritonXPU/Transforms/Passes.h.inc"

namespace {

constexpr int32_t kSMBudgetBytes =
    static_cast<int32_t>(triton::xpu::kSharedMemBudgetBytes);
constexpr int32_t kScratchReserveBytes = 128 * 1024;

static int32_t align64(int64_t n) {
  return static_cast<int32_t>((n + 63) & ~static_cast<int64_t>(63));
}

// Per-loop bump allocator for cluster SM [128KB, kSharedMemBudgetBytes)
// (keeping top 64B reserved for `.sh.amo`). Static-size allocations (Small-C
// tables) decrement `staticTop` first; any subsequent dynamic-size allocations
// (`divsi` staging) initialize `dynamicCursor` from `staticTop` and bump
// downward in 64B-aligned chunks.
struct SMBumpAllocator {
  int32_t staticTop = kSMBudgetBytes;
  Value dynamicCursor; // i32 byte offset into global_smem

  // Allocate `bytes` (rounded up to 64B) statically from the top of SM.
  // Returns the 64B-aligned byte offset, or std::nullopt if out of space.
  std::optional<int32_t> allocStatic(int64_t bytes) {
    assert(!dynamicCursor &&
           "static SM allocations must precede dynamic SM allocations");
    int32_t aligned = align64(bytes);
    if (aligned <= 0)
      aligned = 64;
    if (staticTop - aligned < kScratchReserveBytes)
      return std::nullopt;
    staticTop -= aligned;
    return staticTop;
  }

  // Ensure dynamic cursor is initialized from `staticTop`.
  Value getOrInitDynamicCursor(OpBuilder &builder, Location loc) {
    if (!dynamicCursor) {
      dynamicCursor = builder.create<arith::ConstantOp>(
          loc, builder.getI32Type(), builder.getI32IntegerAttr(staticTop));
    }
    return dynamicCursor;
  }
};

// Returns true if `v` is defined outside `loop`.
static bool isDefinedOutside(Value v, scf::ForOp loop) {
  if (auto *def = v.getDefiningOp())
    return !loop->isAncestor(def);
  return !loop->isAncestor(v.getParentBlock()->getParentOp());
}

// Peel pointer-offsetting/broadcasting wrappers to reach the root scalar
// pointer Value (e.g. a FuncOp BlockArgument).
static Value findRootPtr(Value ptr) {
  for (int depth = 0; depth < 16 && ptr; ++depth) {
    if (auto addptr = ptr.getDefiningOp<triton::AddPtrOp>()) {
      ptr = addptr.getPtr();
      continue;
    }
    if (auto splat = ptr.getDefiningOp<triton::SplatOp>()) {
      ptr = splat.getSrc();
      continue;
    }
    if (auto bcast = ptr.getDefiningOp<triton::BroadcastOp>()) {
      ptr = bcast.getSrc();
      continue;
    }
    if (auto bcast = ptr.getDefiningOp<triton::xpu::BroadcastOp>()) {
      ptr = bcast.getSrc();
      continue;
    }
    if (auto bitcast = ptr.getDefiningOp<triton::BitcastOp>()) {
      ptr = bitcast.getSrc();
      continue;
    }
    if (auto cvt = ptr.getDefiningOp<triton::xpu::ConvertLayoutOp>()) {
      ptr = cvt.getSrc();
      continue;
    }
    break;
  }
  return ptr;
}

// Collect all root GM pointer BlockArguments written anywhere in `funcOp`.
// Sets `hasUnknownWrite = true` if any GM write op cannot be traced to a
// FuncOp BlockArgument.
static void collectWrittenGMArgs(triton::FuncOp funcOp,
                                 DenseSet<Value> &writtenArgs,
                                 bool &hasUnknownWrite) {
  hasUnknownWrite = false;
  auto recordPtr = [&](Value gmPtr) {
    Value root = findRootPtr(gmPtr);
    if (auto ba = dyn_cast_or_null<BlockArgument>(root)) {
      if (ba.getOwner()->getParentOp() == funcOp.getOperation()) {
        writtenArgs.insert(root);
        return;
      }
    }
    hasUnknownWrite = true;
  };

  funcOp.walk([&](Operation *op) {
    if (auto lm2gm = dyn_cast<triton::xpu::LM2GMOp>(op))
      recordPtr(lm2gm.getPtr());
    else if (auto lm2gmM = dyn_cast<triton::xpu::LM2GMMaskOp>(op))
      recordPtr(lm2gmM.getPtr());
    else if (auto sm2gm = dyn_cast<triton::xpu::SM2GMOp>(op))
      recordPtr(sm2gm.getPtr());
    else if (auto sm2gmM = dyn_cast<triton::xpu::SM2GMMaskOp>(op))
      recordPtr(sm2gmM.getPtr());
    else if (auto st = dyn_cast<triton::StoreOp>(op))
      recordPtr(st.getPtr());
    else if (auto armw = dyn_cast<triton::AtomicRMWOp>(op))
      recordPtr(armw.getPtr());
    else if (auto acas = dyn_cast<triton::AtomicCASOp>(op))
      recordPtr(acas.getPtr());
    else if (auto eff = dyn_cast<MemoryEffectOpInterface>(op)) {
      SmallVector<MemoryEffects::EffectInstance> effects;
      eff.getEffectsOnResource(triton::GlobalMemory::get(), effects);
      for (const auto &e : effects) {
        if (isa<MemoryEffects::Write>(e.getEffect())) {
          hasUnknownWrite = true;
          break;
        }
      }
    }
  });
}

// Walk back through tt.splat / tt.addptr style chains to find whether the base
// pointer of `gm2lmOp` originates from a kernel pointer argument (FuncOp block
// argument). Returns that base Value if found.
static Value findInvariantBasePtr(triton::xpu::GM2LMOp gm2lmOp,
                                  scf::ForOp loop) {
  Value ptr = gm2lmOp.getPtr();
  while (auto addptr = ptr.getDefiningOp<triton::AddPtrOp>())
    ptr = addptr.getPtr();
  if (auto splat = ptr.getDefiningOp<triton::SplatOp>())
    ptr = splat.getSrc();
  if (isDefinedOutside(ptr, loop) && isa<BlockArgument>(ptr))
    return ptr;
  return Value();
}

// Peel `gm2lmOp.getPtr()` to the index tensor feeding the addptr offset.
static Value getIndexTensor(triton::xpu::GM2LMOp gm2lmOp) {
  Value ptr = gm2lmOp.getPtr();
  if (auto addptr = ptr.getDefiningOp<triton::AddPtrOp>())
    return addptr.getOffset();
  return Value();
}

// From the index tensor `%idx = arith.divsi(%dividend, %constStride)`, return
// the constant stride. Returns 0 if the pattern does not match.
static int64_t getConstStride(Value indexTensor) {
  auto divsi = indexTensor.getDefiningOp<arith::DivSIOp>();
  if (!divsi)
    return 0;
  auto cstOp = divsi.getRhs().getDefiningOp<arith::ConstantOp>();
  if (!cstOp)
    return 0;
  auto denseAttr = dyn_cast<DenseElementsAttr>(cstOp.getValue());
  if (!denseAttr || !denseAttr.isSplat())
    return 0;
  return denseAttr.getSplatValue<APInt>().getSExtValue();
}

static bool isContiguousIndex(Value dividend, scf::ForOp loop) {
  Value iv = loop.getInductionVar();
  SmallVector<Value, 16> work{dividend};
  SmallPtrSet<Value, 16> seen;
  bool sawContiguousSource = false;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;

    if (v == iv) {
      sawContiguousSource = true;
      continue;
    }

    Operation *def = v.getDefiningOp();
    if (!def) {
      if (isDefinedOutside(v, loop))
        continue;
      return false;
    }

    if (isa<triton::MakeRangeOp, triton::xpu::MakeRangeOp>(def)) {
      sawContiguousSource = true;
      continue;
    }

    if (isa<arith::ConstantOp>(def))
      continue;

    if (isDefinedOutside(v, loop))
      continue;

    if (auto divsi = dyn_cast<arith::DivSIOp>(def)) {
      if (!isDefinedOutside(divsi.getRhs(), loop))
        return false;
      work.push_back(divsi.getLhs());
      continue;
    }
    if (auto remsi = dyn_cast<arith::RemSIOp>(def)) {
      if (!isDefinedOutside(remsi.getRhs(), loop))
        return false;
      work.push_back(remsi.getLhs());
      continue;
    }

    if (isa<arith::AddIOp, arith::MulIOp, arith::SubIOp, arith::ExtSIOp,
            arith::ExtUIOp, arith::TruncIOp, arith::IndexCastOp,
            triton::SplatOp, triton::ExpandDimsOp, triton::BroadcastOp,
            triton::xpu::BroadcastOp, triton::xpu::ConvertLayoutOp>(def)) {
      for (Value operand : def->getOperands())
        work.push_back(operand);
      continue;
    }

    return false;
  }
  return sawContiguousSource;
}

static Value getXnumelFromLen(triton::xpu::GM2LMOp gm2lmOp, scf::ForOp loop) {
  Value len = gm2lmOp.getLen();
  if (!len)
    return Value();
  auto subi = len.getDefiningOp<arith::SubIOp>();
  if (!subi)
    return Value();
  auto splat = subi.getLhs().getDefiningOp<triton::SplatOp>();
  if (!splat)
    return Value();
  Value scalar = splat.getSrc();
  while (true) {
    if (auto ext = scalar.getDefiningOp<arith::ExtSIOp>()) {
      scalar = ext.getIn();
      continue;
    }
    if (auto ext = scalar.getDefiningOp<arith::ExtUIOp>()) {
      scalar = ext.getIn();
      continue;
    }
    if (auto tr = scalar.getDefiningOp<arith::TruncIOp>()) {
      scalar = tr.getIn();
      continue;
    }
    break;
  }
  if (!isDefinedOutside(scalar, loop))
    return Value();
  return scalar;
}

// ---------------------------------------------------------------------------
// Small-C Periodic Modulo LICM helpers
// ---------------------------------------------------------------------------

static std::optional<int64_t> getScalarConstInt(Value v) {
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto intAttr = dyn_cast<IntegerAttr>(cst.getValue()))
      return intAttr.getValue().getSExtValue();
  }
  return std::nullopt;
}

static std::optional<int64_t> getSplatConstInt(Value v) {
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto dense = dyn_cast<DenseElementsAttr>(cst.getValue())) {
      if (dense.isSplat() && isa<IntegerType>(dense.getElementType()))
        return dense.getSplatValue<APInt>().getSExtValue();
    }
  }
  if (auto splat = v.getDefiningOp<triton::SplatOp>())
    return getScalarConstInt(splat.getSrc());
  return std::nullopt;
}

static bool isAllTrueMask(Value v) {
  if (!v)
    return true;
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto dense = dyn_cast<DenseElementsAttr>(cst.getValue())) {
      if (dense.isSplat() && dense.getElementType().isInteger(1))
        return dense.getSplatValue<bool>();
    }
    if (auto intAttr = dyn_cast<IntegerAttr>(cst.getValue())) {
      if (intAttr.getType().isInteger(1))
        return intAttr.getInt() != 0;
    }
  }
  return false;
}

static Value stripIndexCast(Value v) {
  while (auto ic = v.getDefiningOp<arith::IndexCastOp>())
    v = ic.getIn();
  return v;
}

static bool isNonNegativeLoopBound(Value lb) {
  if (auto c = getScalarConstInt(lb))
    return *c >= 0;
  Value base = stripIndexCast(lb);
  return base.getDefiningOp<triton::xpu::GetClusterIdOp>() != nullptr;
}

static bool isPositiveLoopStep(Value step) {
  if (auto c = getScalarConstInt(step))
    return *c > 0;
  Value base = stripIndexCast(step);
  return base.getDefiningOp<triton::xpu::GetNumClusterOp>() != nullptr;
}

static bool isGridDimFuncArg(BlockArgument ba, triton::FuncOp funcOp) {
  if (ba.getOwner()->getParentOp() != funcOp.getOperation())
    return false;
  // LoopGrid appends 3 trailing i32 grid dimensions (gridX, gridY, gridZ).
  constexpr unsigned kProgramInfoArgCount = 3;
  unsigned nArgs = funcOp.getNumArguments();
  if (nArgs < kProgramInfoArgCount ||
      ba.getArgNumber() < nArgs - kProgramInfoArgCount)
    return false;
  return ba.getType().isInteger(32);
}

// Verify that `outerLoop` has a non-negative lower bound and positive step,
// and `pidExpr` is derived strictly from `outerLoop`'s induction var,
// GetClusterIdOp / GetNumClusterOp, LoopGrid trailing grid args, and
// non-negative constants via index_cast / ext / div / rem / mul / add.
static bool isNonNegativeGridExpr(Value v, scf::ForOp outerLoop,
                                  triton::FuncOp funcOp) {
  if (!isNonNegativeLoopBound(outerLoop.getLowerBound()) ||
      !isPositiveLoopStep(outerLoop.getStep()))
    return false;

  Value iv = outerLoop.getInductionVar();
  SmallVector<Value, 16> work{v};
  SmallPtrSet<Value, 16> seen;
  bool sawIV = false;

  while (!work.empty()) {
    Value cur = work.pop_back_val();
    if (!seen.insert(cur).second)
      continue;
    if (cur == iv) {
      sawIV = true;
      continue;
    }
    if (auto c = getScalarConstInt(cur)) {
      if (*c < 0)
        return false;
      continue;
    }
    if (auto ba = dyn_cast<BlockArgument>(cur)) {
      if (isGridDimFuncArg(ba, funcOp))
        continue;
      return false;
    }
    Operation *def = cur.getDefiningOp();
    if (!def)
      return false;
    if (isa<triton::xpu::GetClusterIdOp, triton::xpu::GetNumClusterOp>(def))
      continue;
    if (isa<arith::IndexCastOp, arith::ExtSIOp, arith::ExtUIOp, arith::DivSIOp,
            arith::RemSIOp, arith::DivUIOp, arith::RemUIOp, arith::MulIOp,
            arith::AddIOp>(def)) {
      for (Value opnd : def->getOperands())
        work.push_back(opnd);
      continue;
    }
    return false;
  }
  return sawIV;
}

// Verify `innerLoop` is a 0-based unit-stride tiling loop (lb == 0, step == 1).
static bool isZeroBasedUnitLoop(scf::ForOp loop) {
  auto lb = getScalarConstInt(loop.getLowerBound());
  auto step = getScalarConstInt(loop.getStep());
  return lb && *lb == 0 && step && *step == 1;
}

struct SmallCCandidate {
  Operation *dmaOp = nullptr; // triton_xpu::GM2LMOp or GM2LMMaskOp
  triton::AddPtrOp addPtrOp;
  triton::xpu::AllocaOp allocaOp;
  triton::xpu::MakeRangeOp makeRangeOp;
  Value basePtr;         // loop-invariant scalar !tt.ptr<elemTy>
  Value rootArg;         // FuncOp BlockArgument for alias safety
  Value baseSplatVal;    // tensor of basePtr fed into addptr
  int64_t periodC = 0;   // constant C > 0 from remsi(..., dense<C>)
  int64_t xblock = 0;    // constant XBLOCK > 0 with XBLOCK % C == 0
  int64_t chunkSize = 0; // shape[0] of make_range (== XBLOCK or inner tile)
  int64_t srcElemsPerCore = 0;
  int64_t coresPerGroup = 0;
  Type elemTy; // pointee element type
  SmallVector<triton::xpu::LoadOp> loadUsers;
};

static int64_t allocaAlignedBytes(triton::xpu::AllocaOp allocaOp) {
  Type ty = allocaOp.getResult().getType();
  int64_t elems = triton::gpu::getTotalElemsPerThread(ty);
  int64_t bitWidth = triton::getPointeeBitWidth(ty);
  int64_t bytes = (elems * bitWidth + 7) / 8;
  return align64(bytes);
}

static int64_t computeFuncLMBytes(triton::FuncOp funcOp) {
  int64_t total = 0;
  funcOp.walk([&](triton::xpu::AllocaOp allocaOp) {
    total += allocaAlignedBytes(allocaOp);
  });
  return total;
}

// Try to match `dmaOp` (GM2LMOp or GM2LMMaskOp) inside `outerLoop` (possibly
// inside a direct child `innerLoop`) as a Small-C periodic modulo load.
static std::optional<SmallCCandidate>
matchSmallCCandidate(Operation *dmaOp, scf::ForOp outerLoop,
                     scf::ForOp innerLoop, triton::FuncOp funcOp,
                     const DenseSet<Value> &writtenArgs) {
  Value ptr, bufPtr, len, mask, other;
  if (auto g = dyn_cast<triton::xpu::GM2LMOp>(dmaOp)) {
    ptr = g.getPtr();
    bufPtr = g.getBufPtr();
    len = g.getLen();
  } else if (auto gm = dyn_cast<triton::xpu::GM2LMMaskOp>(dmaOp)) {
    ptr = gm.getPtr();
    bufPtr = gm.getBufPtr();
    len = gm.getLen();
    mask = gm.getMask();
    other = gm.getOther();
  } else {
    return std::nullopt;
  }

  // Must be unmasked (or statically all-true mask with no length clamp), and
  // any optional mask/other operands must dominate outerLoop's preheader so
  // Path A can hoist the op safely without violating dominance.
  if (len)
    return std::nullopt;
  if (mask && (!isAllTrueMask(mask) || !isDefinedOutside(mask, outerLoop)))
    return std::nullopt;
  if (other && !isDefinedOutside(other, outerLoop))
    return std::nullopt;
  if (!bufPtr)
    return std::nullopt;

  auto allocaOp = bufPtr.getDefiningOp<triton::xpu::AllocaOp>();
  if (!allocaOp)
    return std::nullopt;

  // Conservatively reject if any LoadOp reads directly from `allocaOp` instead
  // of via `dmaOp`'s SSA result.
  for (Operation *u : allocaOp->getUsers()) {
    if (isa<triton::xpu::LoadOp>(u))
      return std::nullopt;
  }

  // All users of `dmaOp`'s result must be `triton_xpu.load` (at least one).
  Value dmaRes = dmaOp->getResult(0);
  if (dmaRes.use_empty())
    return std::nullopt;
  SmallVector<triton::xpu::LoadOp> loadUsers;
  for (Operation *u : dmaRes.getUsers()) {
    auto loadOp = dyn_cast<triton::xpu::LoadOp>(u);
    if (!loadOp)
      return std::nullopt;
    loadUsers.push_back(loadOp);
  }

  // Pointer must be `tt.addptr %baseSplat, %offsetTensor`.
  auto addPtr = ptr.getDefiningOp<triton::AddPtrOp>();
  if (!addPtr)
    return std::nullopt;

  Value baseSplat = addPtr.getPtr();
  Value basePtr;
  if (auto splat = baseSplat.getDefiningOp<triton::SplatOp>())
    basePtr = splat.getSrc();
  else
    return std::nullopt;

  if (!isDefinedOutside(basePtr, outerLoop))
    return std::nullopt;
  auto scalarPtrTy = dyn_cast<triton::PointerType>(basePtr.getType());
  if (!scalarPtrTy)
    return std::nullopt;

  Value rootArg = findRootPtr(basePtr);
  auto ba = dyn_cast_or_null<BlockArgument>(rootArg);
  if (!ba || ba.getOwner()->getParentOp() != funcOp.getOperation())
    return std::nullopt;
  if (writtenArgs.contains(rootArg))
    return std::nullopt;

  // Offset must be `arith.remsi(%dividend, dense<C>)` (or `arith.remui`).
  Value offsetTensor = addPtr.getOffset();
  Value dividend, divisor;
  if (auto remsi = offsetTensor.getDefiningOp<arith::RemSIOp>()) {
    dividend = remsi.getLhs();
    divisor = remsi.getRhs();
  } else if (auto remui = offsetTensor.getDefiningOp<arith::RemUIOp>()) {
    dividend = remui.getLhs();
    divisor = remui.getRhs();
  } else {
    return std::nullopt;
  }

  auto periodOpt = getSplatConstInt(divisor);
  if (!periodOpt || *periodOpt <= 0)
    return std::nullopt;
  int64_t periodC = *periodOpt;

  // `%dividend` must be `arith.addi(splat(pid * XBLOCK), make_range)`.
  auto addi = dividend.getDefiningOp<arith::AddIOp>();
  if (!addi)
    return std::nullopt;

  triton::xpu::MakeRangeOp makeRangeOp;
  Value offsetSplatVal;
  if (auto mr = addi.getRhs().getDefiningOp<triton::xpu::MakeRangeOp>()) {
    makeRangeOp = mr;
    offsetSplatVal = addi.getLhs();
  } else if (auto mr =
                 addi.getLhs().getDefiningOp<triton::xpu::MakeRangeOp>()) {
    makeRangeOp = mr;
    offsetSplatVal = addi.getRhs();
  } else {
    return std::nullopt;
  }

  // Validate make_range geometry.
  if (makeRangeOp.getUnrollIndex())
    return std::nullopt;
  if (makeRangeOp.getStartAttr().getInt() != 0)
    return std::nullopt;
  auto mrTy = dyn_cast<RankedTensorType>(makeRangeOp.getType());
  if (!mrTy || mrTy.getRank() != 1)
    return std::nullopt;
  auto clusterLayout =
      dyn_cast_or_null<triton::xpu::ClusterLayoutAttr>(mrTy.getEncoding());
  if (!clusterLayout)
    return std::nullopt;
  auto groupsPerCluster = clusterLayout.getGroupsPerCluster();
  auto coresPerGroup = clusterLayout.getCoresPerGroup();
  auto sizePerCore = clusterLayout.getSizePerCore();
  if (groupsPerCluster.size() != 1 || coresPerGroup.size() != 1 ||
      sizePerCore.size() != 1)
    return std::nullopt;
  if (groupsPerCluster[0] != 1 || coresPerGroup[0] <= 1)
    return std::nullopt;
  int64_t chunkSize = mrTy.getShape()[0];
  if (makeRangeOp.getEndAttr().getInt() != chunkSize)
    return std::nullopt;
  if (static_cast<int64_t>(coresPerGroup[0]) *
          static_cast<int64_t>(sizePerCore[0]) !=
      chunkSize)
    return std::nullopt;

  // Validate make_range's loopIndex (if any).
  if (Value mrLoopIdx = makeRangeOp.getLoopIndex()) {
    auto zeroOpt = getScalarConstInt(mrLoopIdx);
    if (zeroOpt && *zeroOpt == 0) {
      // Static 0: no inner-loop dependence.
    } else if (innerLoop && isZeroBasedUnitLoop(innerLoop)) {
      // Must be index_cast(%innerIV) (or %innerIV directly) AND chunkSize % C
      // == 0.
      Value ivVal = mrLoopIdx;
      if (auto ic = ivVal.getDefiningOp<arith::IndexCastOp>())
        ivVal = ic.getIn();
      if (ivVal != innerLoop.getInductionVar())
        return std::nullopt;
      if (chunkSize % periodC != 0)
        return std::nullopt;
    } else {
      return std::nullopt;
    }
  }

  // Validate `offsetSplatVal = tt.splat(arith.muli(%pidExpr, const XBLOCK))`.
  auto offsetSplat = offsetSplatVal.getDefiningOp<triton::SplatOp>();
  if (!offsetSplat)
    return std::nullopt;
  auto muli = offsetSplat.getSrc().getDefiningOp<arith::MulIOp>();
  if (!muli)
    return std::nullopt;

  int64_t xblock = 0;
  Value pidExpr;
  if (auto c = getScalarConstInt(muli.getRhs())) {
    xblock = *c;
    pidExpr = muli.getLhs();
  } else if (auto c = getScalarConstInt(muli.getLhs())) {
    xblock = *c;
    pidExpr = muli.getRhs();
  } else {
    return std::nullopt;
  }

  if (xblock <= 0 || (xblock % periodC) != 0)
    return std::nullopt;
  if (!isNonNegativeGridExpr(pidExpr, outerLoop, funcOp))
    return std::nullopt;

  // Also ensure the DMA tensor layout matches the make_range layout.
  auto dmaTy = dyn_cast<RankedTensorType>(dmaRes.getType());
  if (!dmaTy || dmaTy.getRank() != 1 || dmaTy.getShape()[0] != chunkSize ||
      dmaTy.getEncoding() != mrTy.getEncoding())
    return std::nullopt;

  SmallCCandidate cand;
  cand.dmaOp = dmaOp;
  cand.addPtrOp = addPtr;
  cand.allocaOp = allocaOp;
  cand.makeRangeOp = makeRangeOp;
  cand.basePtr = basePtr;
  cand.rootArg = rootArg;
  cand.baseSplatVal = baseSplat;
  cand.periodC = periodC;
  cand.xblock = xblock;
  cand.chunkSize = chunkSize;
  cand.srcElemsPerCore = static_cast<int64_t>(sizePerCore[0]);
  cand.coresPerGroup = static_cast<int64_t>(coresPerGroup[0]);
  cand.elemTy = scalarPtrTy.getPointeeType();
  cand.loadUsers = std::move(loadUsers);
  return cand;
}

static bool isSMCompatibleCandidate(const SmallCCandidate &cand) {
  unsigned bitWidth =
      cand.elemTy.isIntOrFloat() ? cand.elemTy.getIntOrFloatBitWidth() : 0;
  if (bitWidth < 8 || (bitWidth % 8) != 0)
    return false;

  for (triton::xpu::LoadOp loadOp : cand.loadUsers) {
    if (loadOp.getMask() || loadOp.getOther())
      return false;
    if (loadOp.getIsDiscrete() || loadOp.getSVOpt())
      return false;
    if (loadOp.getStride() != 1 || loadOp.getTensorColSize() != -1)
      return false;
    auto resTy = dyn_cast<RankedTensorType>(loadOp.getResult().getType());
    if (!resTy)
      return false;
    Type resScalarTy = getElementTypeOrSelf(resTy.getElementType());
    if (resScalarTy != cand.elemTy)
      return false;
    auto resLayout =
        dyn_cast_or_null<triton::xpu::ClusterLayoutAttr>(resTy.getEncoding());
    if (!resLayout)
      return false;
    auto resGroups = resLayout.getGroupsPerCluster();
    auto resCores = resLayout.getCoresPerGroup();
    auto resSizePerCore = resLayout.getSizePerCore();
    if (resGroups.size() != 1 || resCores.size() != 1 ||
        resSizePerCore.size() != 1)
      return false;
    if (resGroups[0] != 1 || resCores[0] != cand.coresPerGroup)
      return false;
    int64_t vecWidth = 1;
    if (auto vecTy = dyn_cast<VectorType>(resTy.getElementType()))
      vecWidth = vecTy.getNumElements();
    if (static_cast<int64_t>(resSizePerCore[0]) * vecWidth !=
        cand.srcElemsPerCore)
      return false;
  }
  return true;
}

} // namespace

struct TritonXPULoopInvariantStaging
    : public impl::TritonXPULoopInvariantStagingBase<
          TritonXPULoopInvariantStaging> {

  using impl::TritonXPULoopInvariantStagingBase<
      TritonXPULoopInvariantStaging>::TritonXPULoopInvariantStagingBase;

  void runOnOperation() override {
    ModuleOp m = getOperation();

    SmallVector<scf::ForOp> gridLoops;
    m.walk([&](scf::ForOp loop) {
      if (isa<triton::FuncOp>(loop->getParentOp()))
        gridLoops.push_back(loop);
    });

    for (scf::ForOp loop : gridLoops) {
      SMBumpAllocator smAlloc;
      if (enableSmallCLicm)
        runSmallCLicmOnLoop(loop, smAlloc);
      if (enableDivStaging)
        runDivStagingOnLoop(loop, smAlloc);
    }
  }

  void runSmallCLicmOnLoop(scf::ForOp outerLoop, SMBumpAllocator &smAlloc) {
    auto funcOp = dyn_cast<triton::FuncOp>(outerLoop->getParentOp());
    if (!funcOp)
      return;

    const char *dumpEnv = std::getenv("TRITONXPU_SMALLC_LICM_DUMP");
    bool dumpLog = dumpEnv && dumpEnv[0] != '0' && dumpEnv[0] != '\0';

    DenseSet<Value> writtenArgs;
    bool hasUnknownWrite = false;
    collectWrittenGMArgs(funcOp, writtenArgs, hasUnknownWrite);
    if (hasUnknownWrite) {
      LLVM_DEBUG(llvm::dbgs()
                 << "[SmallCLICM] bail func=" << funcOp.getName()
                 << ": unknown GM write prevents read-only proof\n");
      if (dumpLog) {
        llvm::errs() << "[SmallCLICM] bail func=" << funcOp.getName()
                     << ": unknown GM write prevents read-only proof\n";
      }
      return;
    }

    // Collect candidates directly in `outerLoop`'s body and in direct child
    // tiling `scf.for` loops (never inside `scf.if`).
    SmallVector<SmallCCandidate> candidates;
    auto scanBlock = [&](Block *block, scf::ForOp innerLoop) {
      for (Operation &op : *block) {
        if (isa<triton::xpu::GM2LMOp, triton::xpu::GM2LMMaskOp>(&op)) {
          if (auto cand = matchSmallCCandidate(&op, outerLoop, innerLoop,
                                               funcOp, writtenArgs))
            candidates.push_back(std::move(*cand));
        }
      }
    };

    scanBlock(outerLoop.getBody(), scf::ForOp());
    for (Operation &op : *outerLoop.getBody()) {
      if (auto inner = dyn_cast<scf::ForOp>(&op)) {
        if (isZeroBasedUnitLoop(inner))
          scanBlock(inner.getBody(), inner);
      }
    }

    if (candidates.empty()) {
      LLVM_DEBUG(llvm::dbgs() << "[SmallCLICM] skip func=" << funcOp.getName()
                              << ": 0 periodic Small-C candidates matched\n");
      if (dumpLog) {
        llvm::errs() << "[SmallCLICM] skip func=" << funcOp.getName()
                     << ": 0 periodic Small-C candidates matched\n";
      }
      return;
    }

    // Compute exact per-core LM footprint if hoisted into LM (Path A).
    // Account for any AllocaOp aliased by MemoryInplace with non-candidate
    // writers or shared between multiple candidates.
    int64_t existingLMBytes = computeFuncLMBytes(funcOp);
    DenseMap<Operation *, unsigned> candCountByAlloca;
    for (auto &c : candidates)
      candCountByAlloca[c.allocaOp.getOperation()]++;

    int64_t extraAliasLMBytes = 0;
    for (auto &[allocaRaw, candUsers] : candCountByAlloca) {
      auto allocaOp = cast<triton::xpu::AllocaOp>(allocaRaw);
      unsigned totalUsers = 0;
      for (Operation *u : allocaOp->getUsers()) {
        (void)u;
        ++totalUsers;
      }
      unsigned nonCandUsers = totalUsers - candUsers;
      int64_t bytes = allocaAlignedBytes(allocaOp);
      if (nonCandUsers > 0) {
        // Original alloca must remain in-loop for non-candidate users; every
        // hoisted candidate needs a fresh alloca.
        extraAliasLMBytes += static_cast<int64_t>(candUsers) * bytes;
      } else if (candUsers > 1) {
        // First candidate replaces the old alloca; remaining need fresh ones.
        extraAliasLMBytes += static_cast<int64_t>(candUsers - 1) * bytes;
      }
    }

    int64_t totalLMIfHoist = existingLMBytes + extraAliasLMBytes;
    bool useLMPath =
        !forceSM && (totalLMIfHoist <= static_cast<int64_t>(lmBudget));

    if (dumpLog) {
      llvm::errs() << "[SmallCLICM] func=" << funcOp.getName()
                   << " candidates=" << candidates.size()
                   << " existingLM=" << existingLMBytes
                   << " extraAliasLM=" << extraAliasLMBytes
                   << " totalLM=" << totalLMIfHoist << " lmBudget=" << lmBudget
                   << " path=" << (useLMPath ? "LM_HOIST" : "SM_STAGE") << "\n";
    }

    if (useLMPath)
      applyPathALMHoist(outerLoop, candidates);
    else
      applyPathBSMStage(outerLoop, candidates, smAlloc, dumpLog);
  }

  // -------------------------------------------------------------------------
  // Path A: Hoist fresh AllocaOp + GM2LMOp (batched ASYNC + single LM mfence)
  // before LoopGrid's scf.for with offset `remsi(make_range(0, chunk), C)`.
  // -------------------------------------------------------------------------
  void applyPathALMHoist(scf::ForOp outerLoop,
                         SmallVectorImpl<SmallCCandidate> &candidates) {
    OpBuilder preBuilder(outerLoop);
    MLIRContext *ctx = outerLoop.getContext();
    Location loopLoc = outerLoop.getLoc();
    auto i32Ty = preBuilder.getI32Type();
    auto asyncAttr = MemorySyncModeAttr::get(ctx, MemorySyncMode::ASYNC);

    // Cache preheader `remsi(make_range(0, chunk), dense<C>)` by (type, C).
    DenseMap<std::pair<Type, int64_t>, Value> remCache;
    Value c0I32;
    auto getInvRem = [&](SmallCCandidate &cand) -> Value {
      Type mrTy = cand.makeRangeOp.getType();
      auto key = std::make_pair(mrTy, cand.periodC);
      if (Value existing = remCache.lookup(key))
        return existing;

      Location loc = cand.makeRangeOp.getLoc();
      Value mrVal;
      if (isDefinedOutside(cand.makeRangeOp.getResult(), outerLoop)) {
        mrVal = cand.makeRangeOp.getResult();
      } else {
        if (!c0I32) {
          c0I32 = preBuilder.create<arith::ConstantOp>(
              loopLoc, i32Ty, preBuilder.getI32IntegerAttr(0));
        }
        auto mr = preBuilder.create<triton::xpu::MakeRangeOp>(
            loc, mrTy, cand.makeRangeOp.getStartAttr(),
            cand.makeRangeOp.getEndAttr(), cand.makeRangeOp.getRealSizeAttr(),
            /*loopIndex=*/c0I32, /*unrollIndex=*/Value());
        mrVal = mr.getResult();
      }

      auto rtt = cast<RankedTensorType>(mrTy);
      auto elemIntTy = cast<IntegerType>(rtt.getElementType());
      auto cstAttr = DenseElementsAttr::get(
          rtt, IntegerAttr::get(elemIntTy, cand.periodC));
      Value cstC = preBuilder.create<arith::ConstantOp>(loc, rtt, cstAttr);
      Value rem = preBuilder.create<arith::RemSIOp>(loc, mrVal, cstC);
      remCache[key] = rem;
      return rem;
    };

    SmallVector<triton::xpu::AllocaOp> maybeDeadAllocas;
    SmallVector<triton::AddPtrOp> maybeDeadAddPtrs;

    for (SmallCCandidate &cand : candidates) {
      Location loc = cand.dmaOp->getLoc();
      Value invRem = getInvRem(cand);

      Value baseSplat = cand.baseSplatVal;
      if (!isDefinedOutside(baseSplat, outerLoop)) {
        baseSplat = preBuilder.create<triton::SplatOp>(
            loc, cand.baseSplatVal.getType(), cand.basePtr);
      }
      Value invPtr = preBuilder.create<triton::AddPtrOp>(
          loc, cand.addPtrOp.getType(), baseSplat, invRem);

      // Always clone a fresh AllocaOp in the preheader so any MemoryInplace-
      // aliased in-loop writer keeps the original AllocaOp untouched.
      auto freshAlloca =
          cast<triton::xpu::AllocaOp>(preBuilder.clone(*cand.allocaOp));

      IRMapping mapping;
      mapping.map(cand.addPtrOp.getResult(), invPtr);
      mapping.map(cand.allocaOp.getResult(), freshAlloca.getResult());
      Operation *hoistedDma = preBuilder.clone(*cand.dmaOp, mapping);
      hoistedDma->setAttr("syncMode", asyncAttr);

      cand.dmaOp->getResult(0).replaceAllUsesWith(hoistedDma->getResult(0));

      maybeDeadAddPtrs.push_back(cand.addPtrOp);
      maybeDeadAllocas.push_back(cand.allocaOp);
      cand.dmaOp->erase();
    }

    // Single LM mfence (mask=1) draining all batched preheader GM->LM DMAs.
    auto fenceMask = preBuilder.create<arith::ConstantIntOp>(loopLoc, i32Ty, 1);
    preBuilder.create<LLVM::XPU::MfenceOp>(loopLoc, fenceMask);

    // Clean up dead in-loop addptrs and unshared allocas.
    for (auto ap : maybeDeadAddPtrs) {
      if (ap && ap->use_empty())
        ap->erase();
    }
    DenseSet<Operation *> erasedAllocas;
    for (auto al : maybeDeadAllocas) {
      if (al && !erasedAllocas.contains(al.getOperation()) && al->use_empty()) {
        erasedAllocas.insert(al.getOperation());
        al->erase();
      }
    }
  }

  // -------------------------------------------------------------------------
  // Path B: Bump-allocate disjoint SM slots in [128KB, 256KB), stage each
  // unique `C`-element param table once via batched `triton_xpu.stage_sm`, and
  // replace in-loop loads with `triton_xpu.load_periodic_sm`.
  // -------------------------------------------------------------------------
  void applyPathBSMStage(scf::ForOp outerLoop,
                         SmallVectorImpl<SmallCCandidate> &candidates,
                         SMBumpAllocator &smAlloc, bool dumpLog) {
    SmallVector<SmallCCandidate *> eligible;
    for (SmallCCandidate &c : candidates) {
      if (isSMCompatibleCandidate(c))
        eligible.push_back(&c);
    }
    if (eligible.empty())
      return;

    struct StageKey {
      Value basePtr;
      int64_t periodC;
      Type elemTy;
      bool operator==(const StageKey &o) const {
        return basePtr == o.basePtr && periodC == o.periodC &&
               elemTy == o.elemTy;
      }
    };
    struct StagePlan {
      StageKey key;
      int32_t smOffset = 0;
      Location loc;
      Value smBase;
      triton::xpu::StageSMOp stageOp;
    };

    SmallVector<StagePlan> plans;
    SmallVector<std::pair<SmallCCandidate *, size_t>> candToPlan;

    for (SmallCCandidate *cand : eligible) {
      StageKey key{cand->basePtr, cand->periodC, cand->elemTy};
      std::optional<size_t> foundIdx;
      for (size_t i = 0; i < plans.size(); ++i) {
        if (plans[i].key == key) {
          foundIdx = i;
          break;
        }
      }
      if (foundIdx) {
        candToPlan.push_back({cand, *foundIdx});
        continue;
      }
      unsigned elemBytes = cand->elemTy.getIntOrFloatBitWidth() / 8u;
      auto offOpt =
          smAlloc.allocStatic(cand->periodC * static_cast<int64_t>(elemBytes));
      if (!offOpt)
        continue; // SM staging pool full; leave remaining candidates untouched.
      size_t idx = plans.size();
      plans.push_back(StagePlan{key, *offOpt, cand->dmaOp->getLoc(), Value(),
                                triton::xpu::StageSMOp()});
      candToPlan.push_back({cand, idx});
    }

    if (plans.empty())
      return;

    OpBuilder preBuilder(outerLoop);
    MLIRContext *ctx = outerLoop.getContext();
    auto i32Ty = preBuilder.getI32Type();
    auto asyncAttr = MemorySyncModeAttr::get(ctx, MemorySyncMode::ASYNC);
    auto syncAttr = MemorySyncModeAttr::get(ctx, MemorySyncMode::SYNC);

    // Emit StageSMOps in preheader: 0..N-2 ASYNC (no per-op barriers), and
    // N-1 SYNC (drains 0..N-2, issues last DMA, drains N-1).
    for (size_t i = 0; i < plans.size(); ++i) {
      StagePlan &p = plans[i];
      auto lenC = preBuilder.create<arith::ConstantOp>(
          p.loc, i32Ty,
          preBuilder.getI32IntegerAttr(static_cast<int32_t>(p.key.periodC)));
      auto smOffC = preBuilder.create<arith::ConstantOp>(
          p.loc, i32Ty, preBuilder.getI32IntegerAttr(p.smOffset));
      auto smPtrTy = triton::PointerType::get(p.key.elemTy, /*addrSpace=*/2);
      auto mode = (i + 1 == plans.size()) ? syncAttr : asyncAttr;
      p.stageOp = preBuilder.create<triton::xpu::StageSMOp>(
          p.loc, smPtrTy, /*ptr=*/p.key.basePtr, /*len=*/lenC,
          /*smOffset=*/smOffC, /*bufElems=*/lenC, mode);
      p.smBase = p.stageOp.getResult();
    }

    if (dumpLog) {
      llvm::errs() << "[SmallCLICM][SM] staged " << plans.size()
                   << " unique tables (" << (kSMBudgetBytes - smAlloc.staticTop)
                   << " B in SM, remaining="
                   << (smAlloc.staticTop - kScratchReserveBytes) << " B)\n";
    }

    SmallVector<triton::xpu::AllocaOp> maybeDeadAllocas;
    SmallVector<triton::AddPtrOp> maybeDeadAddPtrs;

    for (auto &[cand, planIdx] : candToPlan) {
      Value smBase = plans[planIdx].smBase;
      for (triton::xpu::LoadOp loadOp : cand->loadUsers) {
        OpBuilder lb(loadOp);
        auto smLoad = lb.create<triton::xpu::LoadPeriodicSMOp>(
            loadOp.getLoc(), loadOp.getResult().getType(), smBase,
            loadOp.getIndex(), lb.getI64IntegerAttr(cand->periodC),
            lb.getI64IntegerAttr(cand->srcElemsPerCore),
            lb.getI64IntegerAttr(cand->coresPerGroup), syncAttr);
        loadOp.getResult().replaceAllUsesWith(smLoad.getResult());
        loadOp.erase();
      }
      maybeDeadAddPtrs.push_back(cand->addPtrOp);
      maybeDeadAllocas.push_back(cand->allocaOp);
      cand->dmaOp->erase();
    }

    for (auto ap : maybeDeadAddPtrs) {
      if (ap && ap->use_empty())
        ap->erase();
    }
    DenseSet<Operation *> erasedAllocas;
    for (auto al : maybeDeadAllocas) {
      if (al && !erasedAllocas.contains(al.getOperation()) && al->use_empty()) {
        erasedAllocas.insert(al.getOperation());
        al->erase();
      }
    }
  }

  // -------------------------------------------------------------------------
  // Existing DiscreteSame `divsi` staging, updated to use `smAlloc` bump
  // allocator so multiple staged buffers never collide in SM.
  // -------------------------------------------------------------------------
  void runDivStagingOnLoop(scf::ForOp loop, SMBumpAllocator &smAlloc) {
    SmallVector<triton::xpu::GM2LMOp> candidates;
    loop.getBody()->walk([&](triton::xpu::GM2LMOp gm2lmOp) {
      auto offsetState = static_cast<OffsetState>(gm2lmOp.getOffsetState());
      bool isScalarAttr = false;
      if (auto a = gm2lmOp->getAttrOfType<BoolAttr>("isScalar"))
        isScalarAttr = a.getValue();
      bool isSmallPacket =
          isScalarAttr || offsetState == OffsetState::DiscreteSame;
      if (!isSmallPacket)
        return;
      if (!findInvariantBasePtr(gm2lmOp, loop))
        return;
      candidates.push_back(gm2lmOp);
    });

    for (triton::xpu::GM2LMOp gm2lmOp : candidates)
      tryStageDiv(loop, gm2lmOp, smAlloc);
  }

  void tryStageDiv(scf::ForOp loop, triton::xpu::GM2LMOp gm2lmOp,
                   SMBumpAllocator &smAlloc) {
    Value base = findInvariantBasePtr(gm2lmOp, loop);
    Value indexTensor = getIndexTensor(gm2lmOp);
    if (!indexTensor)
      return;
    int64_t stride = getConstStride(indexTensor);
    if (stride <= 0)
      return;
    auto divsi = indexTensor.getDefiningOp<arith::DivSIOp>();
    if (!divsi || !isContiguousIndex(divsi.getLhs(), loop))
      return;
    Value xnumel = getXnumelFromLen(gm2lmOp, loop);
    if (!xnumel || !xnumel.getType().isIntOrIndex())
      return;

    triton::xpu::LoadOp loadOp;
    for (auto *user : gm2lmOp.getResult().getUsers()) {
      if (auto l = dyn_cast<triton::xpu::LoadOp>(user)) {
        if (loadOp)
          return;
        loadOp = l;
      } else {
        return;
      }
    }
    if (!loadOp)
      return;

    auto idxTensorTy = dyn_cast<RankedTensorType>(indexTensor.getType());
    auto loadResTy = dyn_cast<RankedTensorType>(loadOp.getResult().getType());
    if (!idxTensorTy || !loadResTy)
      return;

    Type elemTy = idxTensorTy.getElementType();
    unsigned elemBytes = elemTy.getIntOrFloatBitWidth() / 8u;
    if (elemBytes == 0)
      return;

    OpBuilder builder(loop);
    Location loc = gm2lmOp.getLoc();
    auto i32Ty = builder.getI32Type();

    Type xnumelTy = xnumel.getType();
    auto sMinus1 = builder.create<arith::ConstantOp>(
        loc, xnumelTy, builder.getIntegerAttr(xnumelTy, stride - 1));
    auto strideC = builder.create<arith::ConstantOp>(
        loc, xnumelTy, builder.getIntegerAttr(xnumelTy, stride));
    Value sum = builder.create<arith::AddIOp>(loc, xnumel, sMinus1);
    Value nIdx = builder.create<arith::DivSIOp>(loc, sum, strideC);

    Value nIdxI32 = nIdx;
    if (!xnumelTy.isInteger(32))
      nIdxI32 = builder.create<arith::TruncIOp>(loc, i32Ty, nIdx);

    // Dynamic bump allocation from the remaining top-of-SM pool above
    // kScratchReserveBytes.
    Value curTop = smAlloc.getOrInitDynamicCursor(builder, loc);
    auto scratchReserveC = builder.create<arith::ConstantOp>(
        loc, i32Ty, builder.getI32IntegerAttr(kScratchReserveBytes));
    auto zeroI32 = builder.create<arith::ConstantOp>(
        loc, i32Ty, builder.getI32IntegerAttr(0));
    auto elemBytesC = builder.create<arith::ConstantOp>(
        loc, i32Ty, builder.getI32IntegerAttr(static_cast<int32_t>(elemBytes)));

    // availBytes = max(curTop - kScratchReserveBytes, 0)
    // Reserve up to 63B alignment slack so alignedBytes <= availBytes.
    Value remBytes =
        builder.create<arith::SubIOp>(loc, curTop, scratchReserveC);
    remBytes = builder.create<arith::MaxSIOp>(loc, remBytes, zeroI32);
    auto alignMaskC = builder.create<arith::ConstantOp>(
        loc, i32Ty, builder.getI32IntegerAttr(~63));
    Value usableBytes =
        builder.create<arith::AndIOp>(loc, remBytes, alignMaskC);
    Value availElemsV =
        builder.create<arith::DivSIOp>(loc, usableBytes, elemBytesC);

    Value bufElemsV = builder.create<arith::MaxSIOp>(loc, nIdxI32, zeroI32);
    bufElemsV = builder.create<arith::MinSIOp>(loc, bufElemsV, availElemsV);

    Value rawBytesV = builder.create<arith::MulIOp>(loc, bufElemsV, elemBytesC);
    auto c63 = builder.create<arith::ConstantOp>(loc, i32Ty,
                                                 builder.getI32IntegerAttr(63));
    Value alignedBytesV = builder.create<arith::AndIOp>(
        loc, builder.create<arith::AddIOp>(loc, rawBytesV, c63), alignMaskC);
    Value smOffsetV = builder.create<arith::SubIOp>(loc, curTop, alignedBytesV);
    smAlloc.dynamicCursor = smOffsetV;

    auto smPtrTy = triton::PointerType::get(elemTy, /*addrSpace=*/2);
    auto syncModeAttr =
        MemorySyncModeAttr::get(builder.getContext(), MemorySyncMode::SYNC);
    auto stageSM = builder.create<triton::xpu::StageSMOp>(
        loc, smPtrTy, /*ptr=*/base, /*len=*/nIdxI32,
        /*smOffset=*/smOffsetV, /*bufElems=*/bufElemsV, syncModeAttr);

    Value availGuard = availElemsV;
    if (!xnumelTy.isInteger(32)) {
      if (xnumelTy.isIndex())
        availGuard =
            builder.create<arith::IndexCastOp>(loc, xnumelTy, availElemsV);
      else
        availGuard = builder.create<arith::ExtSIOp>(loc, xnumelTy, availElemsV);
    }
    Value useStaged = builder.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sle, nIdx, availGuard);

    OpBuilder inLoop(loadOp);
    Location lloc = loadOp.getLoc();
    auto ifOp = inLoop.create<scf::IfOp>(lloc, TypeRange{loadResTy}, useStaged,
                                         /*withElseRegion=*/true);

    {
      OpBuilder::InsertionGuard g(inLoop);
      inLoop.setInsertionPointToStart(ifOp.thenBlock());
      auto idxScalar = inLoop.create<triton::xpu::ExtractOp>(
          lloc, elemTy, inLoop.getI32IntegerAttr(0), indexTensor);
      auto scalarLoad = inLoop.create<triton::xpu::LoadScalarIndexedOp>(
          lloc, loadResTy, stageSM.getResult(), idxScalar,
          gm2lmOp.getSyncMode());
      inLoop.create<scf::YieldOp>(lloc, scalarLoad.getResult());
    }

    scf::YieldOp elseYield;
    {
      OpBuilder::InsertionGuard g(inLoop);
      gm2lmOp->moveBefore(ifOp.elseBlock(), ifOp.elseBlock()->end());
      loadOp->moveBefore(ifOp.elseBlock(), ifOp.elseBlock()->end());
      inLoop.setInsertionPointToEnd(ifOp.elseBlock());
      elseYield = inLoop.create<scf::YieldOp>(lloc, loadOp.getResult());
    }

    SmallPtrSet<Operation *, 1> except;
    except.insert(elseYield.getOperation());
    loadOp.getResult().replaceAllUsesExcept(ifOp.getResult(0), except);
  }
};

} // namespace xpu
} // namespace triton
} // namespace mlir
