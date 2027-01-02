//===----------------------------------------------------------------------===//
// TODO: Pass Description
//===----------------------------------------------------------------------===//

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/Transforms/Passes.h"

#include "mlir/Transforms/RegionUtils.h"
#include "triton/Analysis/NewAnalysis/Utility.h"
#include "llvm/ADT/TypeSwitch.h"

#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/IR/IRMapping.h"
#include <numeric>

namespace mlir {
namespace triton {
namespace xpu {

#define GEN_PASS_DEF_TRITONXPUMASK
#include "triton/Dialect/TritonXPU/Transforms/Passes.h.inc"

/// Whether `bodyOp` is a reduce that yields values only, with no companion
/// index result.
///
/// Why: widening lets a fully-masked core contribute `other` instead of the
/// reduce identity, which is sound only because `other` is chosen neutral for
/// the combine (0 for a sum, -inf for a max). An index-carrying reduce --
/// argmax / argmin, two results -- runs a second lane through the same combine,
/// and an index has no neutral element: on a tie the index of the dead core
/// wins the comparison and is written out.
///
/// How: count results, not operands -- xpu::ReduceOp carries the tile loop
/// induction variable as a trailing operand, so even a single-value reduce
/// reports two operands.
static bool isValueOnlyReduce(Operation *bodyOp) {
  auto reduceOp = dyn_cast<triton::xpu::ReduceOp>(bodyOp);
  return reduceOp && reduceOp.getNumResults() == 1;
}

/// Whether `reduceOp` combines with addition.
///
/// Why: widening runs a fully-masked core through the reduce, where it adds the
/// `other` this pass selects in. That is sound only when `other` is the combine
/// identity -- true for add (0), false for max / min / prod (-inf / +inf / 1),
/// where the 0 a dead core adds would override an all-negative max.
static bool isAdditiveCombine(triton::xpu::ReduceOp reduceOp) {
  Region &combine = reduceOp.getCombineOp();
  if (combine.empty())
    return false;
  Operation *terminator = combine.front().getTerminator();
  if (terminator->getNumOperands() != 1)
    return false;
  Operation *def = terminator->getOperand(0).getDefiningOp();
  return isa_and_nonnull<arith::AddFOp, arith::AddIOp>(def);
}

/// Whether every value-only reduce in `bodyOps` combines additively.
///
/// Why: the widened guard runs the whole region, so one non-additive reduce is
/// enough to make a dead core contribution wrong.
static bool hasOnlyAdditiveValueReduces(ArrayRef<Operation *> bodyOps) {
  for (Operation *bodyOp : bodyOps) {
    if (!isValueOnlyReduce(bodyOp))
      continue;
    if (!isAdditiveCombine(cast<triton::xpu::ReduceOp>(bodyOp)))
      return false;
  }
  return true;
}

/// Whether the per-core tail guard around `bodyOps` may be widened to run on
/// all cores.
///
/// Why: a value reduce needs every core to execute, so the cores whose lanes
/// are all masked out still contribute `other` (the select this pass inserts)
/// instead of the reduce identity -- otherwise a masked `tl.load(..., other=C)`
/// feeding tl.sum silently drops the masked lanes
/// (test_masked_reduce_other_dropped). Widening is only safe when a
/// fully-masked core can run without touching memory, which the gm2lm length
/// clamp `readLen = smin(smax(len, 0), bufLen)` arranges -- but that clamp
/// reads one len per core along the last dim, so it only expresses a mask that
/// varies along the last dim. Rank 1 is the shape where the mask dim and the
/// len dim coincide; a rank-2 mask would let a trailing core read out of bounds
/// (sglang eagle_verify status 700).
///
/// How:
///   - decline unless the region holds a value-only reduce, so a plain masked
///     load/store keeps its per-core guard and an argmax/argmin keeps it too
///     (see isValueOnlyReduce);
///   - decline unless every such reduce combines additively, so the `other` a
///     dead core contributes is the combine identity (see isAdditiveCombine);
///   - decline unless the mask is a rank-1 tensor.
///
/// NOTE: this is layered on top of upstream's KTC-8071 tail-guard decision --
/// it only changes the guard condition for the value-only rank-1 reduce case;
/// every other case keeps upstream's extract(mask, 0) / bail-out behaviour.
static bool canWidenTailGuardToAllCores(ArrayRef<Operation *> bodyOps,
                                        Value mask) {
  if (!llvm::any_of(bodyOps, isValueOnlyReduce))
    return false;
  // An index-carrying reduce (argmax / argmin: two results) has no neutral
  // index. Widening runs a fully-masked core through the same combine, and on
  // a tie its index wins -- even when additive value reduces share the body.
  // Decline the mixed body so the index reduce keeps its per-core guard.
  if (llvm::any_of(bodyOps, [](Operation *op) {
        auto r = dyn_cast<triton::xpu::ReduceOp>(op);
        return r && r.getNumResults() != 1;
      }))
    return false;
  if (!hasOnlyAdditiveValueReduces(bodyOps))
    return false;
  auto maskTy = dyn_cast<RankedTensorType>(mask.getType());
  return maskTy && maskTy.getRank() == 1;
}

namespace {
// Rewriting `lhs < rhs` into the suffix length `rhs - lhs` is only sound when
// `lhs` advances by exactly one per lane (i.e. the predicate is "the first
// rhs-lhs lanes are on"). For anything else the length is unrelated to the
// predicate and the mask silently stops being applied.
//
// Even an affine expression can decrease or skip lanes. Require a forward
// unit step on the left and an invariant bound on the right. Preserve the
// original predicate when either side is unknown, including through layout
// changes and row broadcasts.
//
// A modulo whose period is a compile-time multiple of the per-core tile is
// exempted by `coreAlignedPeriodKeepsFoldSound`: the wrap boundary cannot fall
// inside a core there, so the fold is still exact and the block DMA survives.
static bool isRankOrLayoutOnly(Operation *op) {
  return isa<triton::ExpandDimsOp, triton::SplatOp, triton::BroadcastOp,
             triton::xpu::BroadcastOp, triton::xpu::ConvertLayoutOp>(op);
}

// Peel the rank/layout wrappers that only duplicate a value along a new
// dimension (`expand_dims`, `broadcast`, `convert_layout`, `splat`).
static Value peelRankOrLayout(Value v) {
  while (Operation *def = v.getDefiningOp()) {
    if (!isRankOrLayoutOnly(def) || def->getNumOperands() != 1)
      break;
    v = def->getOperand(0);
  }
  return v;
}

// Whether a conjunct is constant along the innermost dimension -- the one the
// DMA length folds. A scalar, a splat, or a tensor whose last dimension is 1
// decides whole rows, so applying it by zeroing those rows' length is exact.
static bool isInnerDimUniform(Value v) {
  Value peeled = peelRankOrLayout(v);
  auto tensorTy = dyn_cast<RankedTensorType>(peeled.getType());
  if (!tensorTy)
    return true;
  ArrayRef<int64_t> shape = tensorTy.getShape();
  return shape.empty() || shape.back() == 1;
}

// Classify every conjunct of `mask`. The conjunct `folded` (possibly behind a
// rank/layout wrapper) becomes the DMA length. Every other conjunct must be
// uniform along the innermost dimension so it can be applied by zeroing the
// length of the rows it rejects; a conjunct that varies along that dimension
// cannot be represented by a length, and the fold is refused.
static bool collectFoldPlan(Value mask, Operation *folded,
                            llvm::SmallVectorImpl<Value> &rowConds) {
  if (mask == folded->getResult(0))
    return true;
  Operation *def = mask.getDefiningOp();
  if (!def)
    return false; // Block argument: no defining op to classify.
  if (auto andIOp = dyn_cast<mlir::arith::AndIOp>(def))
    return collectFoldPlan(andIOp.getLhs(), folded, rowConds) &&
           collectFoldPlan(andIOp.getRhs(), folded, rowConds);
  if (peelRankOrLayout(mask) == folded->getResult(0))
    return true;
  if (!isInnerDimUniform(mask))
    return false;
  rowConds.push_back(mask);
  return true;
}

// Folding a conjunction down to ONE conjunct's suffix length silently drops
// every other conjunct from the DMA: the lowering then issues a block DMA that
// covers the lanes those conjuncts were meant to mask off, overwriting the
// `other` prefill with -- possibly out-of-range -- GM data. The value-level
// `select` rebuilt from the full conjunction runs only *after* that read, so a
// NaN in the out-of-range bytes still reaches a downstream reduce (weight 0
// does not help: 0 * NaN = NaN).
//
// Seen on a BatchNorm split-reduction stage-1, whose mask is
//     r0_mask & (r0_2 + x1*rows < ks0) & xmask
// Only the affine `r0_mask` was folded, so the `< ks0` guard -- the one that
// keeps the last split inside the buffer -- never reached gm2lm.
//
// Keeping the raw predicate for every conjunction (the first fix) is exact but
// expensive: the per-element `predMask` path in LoadStoreOpToLLVM keeps the
// whole tile live, and a wide tile then blows the 8000 B local-memory budget
// (test_layernorm.py at TRITONXPU_BUFFER_SIZE=2048). Row predicates do not
// need that: they are constant along the innermost dimension, so zeroing the
// length of the rows they reject keeps the block DMA and is exact.
//
// Returns false when some conjunct varies along the innermost dimension and is
// not the folded one; `rowConds` then collects the row predicates to apply.
bool andFoldKeepsEveryConjunct(Value mask, arith::CmpIOp folded,
                               llvm::SmallVectorImpl<Value> &rowConds) {
  rowConds.clear();
  return collectFoldPlan(mask, folded.getOperation(), rowConds);
}

// The integer constant behind `v`, looking through the `tt.splat` a scalar
// constant (or a kernel argument folded to one) gets wrapped in.
static bool constantIntSplat(Value v, int64_t &out) {
  if (auto splat = v.getDefiningOp<triton::SplatOp>())
    v = splat.getSrc();
  auto constant = v.getDefiningOp<mlir::arith::ConstantOp>();
  if (!constant)
    return false;
  Attribute value = constant.getValue();
  if (auto intAttr = dyn_cast<IntegerAttr>(value)) {
    out = intAttr.getInt();
    return true;
  }
  if (auto splatAttr = dyn_cast<SplatElementsAttr>(value)) {
    if (auto intAttr =
            dyn_cast<IntegerAttr>(splatAttr.getSplatValue<Attribute>())) {
      out = intAttr.getInt();
      return true;
    }
  }
  return false;
}

// Prove (arange + constant) < bound for every physical lane. A padded
// tile or a later iteration can reach beyond the logical end of the range.
static bool coversWholeRange(Value pred) {
  auto cmp = pred.getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt)
    return false;
  Value lhs = cmp.getLhs();
  auto ty = dyn_cast<RankedTensorType>(lhs.getType());
  int64_t bound, offset = 0;
  if (!ty || ty.getRank() != 1 || !ty.getElementType().isInteger(32) ||
      !constantIntSplat(cmp.getRhs(), bound))
    return false;
  if (auto add = lhs.getDefiningOp<arith::AddIOp>()) {
    if (!constantIntSplat(add.getRhs(), offset))
      return false;
    lhs = add.getLhs();
  }
  auto range = lhs.getDefiningOp<triton::xpu::MakeRangeOp>();
  int64_t loop;
  if (!range || range.getUnrollIndex() ||
      (range.getLoopIndex() &&
       (!constantIntSplat(range.getLoopIndex(), loop) || loop != 0)))
    return false;
  auto layout = dyn_cast_or_null<ClusterLayoutAttr>(ty.getEncoding());
  if (!layout || layout.getGroupsPerCluster().size() != 1 ||
      layout.getCoresPerGroup().size() != 1 ||
      layout.getGroupsPerCluster().front() != 1)
    return false;
  int64_t cores = layout.getCoresPerGroup().front();
  if (range.getLoopIndex()) {
    auto mod = range->getParentOfType<ModuleOp>();
    auto warps = mod->getAttrOfType<IntegerAttr>(gpu::AttrNumWarpsName);
    auto threads = gpu::TritonGPUDialect::getThreadsPerWarp(mod);
    if (!warps || cores != warps.getInt() * threads)
      return false;
  }
  int64_t start = range.getStartAttr().getInt();
  int64_t end = range.getEndAttr().getInt();
  int64_t lanes = cores * layout.getTotalElemsPerThread(ty.getShape(), ty);
  return end > start && lanes == ty.getDimSize(0) && lanes == end - start &&
         lanes <= INT32_MAX && start + offset >= INT32_MIN &&
         end + offset <= bound;
}

// A uniform guard on a full, contiguous tile needs one guarded block DMA,
// not one branch and DMA per lane. A zero length skips the transfer and
// leaves the `other` prefill intact. Keep the original mask on the load.
static bool foldUniformBlockRead(triton::xpu::GM2LMOp dma) {
  auto both = dma.getLen().getDefiningOp<arith::AndIOp>();
  auto state = static_cast<OffsetState>(dma.getOffsetState());
  if (!both || state != OffsetState::Continuous || dma.getFixedStride() != 1 ||
      dma.getTensorColSize() != -1)
    return false;
  for (unsigned i : {0u, 1u}) {
    auto guard = both->getOperand(i).getDefiningOp<triton::SplatOp>();
    if (!guard || !coversWholeRange(both->getOperand(1 - i)))
      continue;
    OpBuilder b(dma);
    Location loc = dma.getLoc();
    auto ty = cast<RankedTensorType>(guard.getType());
    auto lenTy = ty.clone(b.getI32Type());
    Value full = b.create<arith::ConstantIntOp>(loc, ty.getDimSize(0), 32);
    Value zero = b.create<arith::ConstantIntOp>(loc, 0, 32);
    Value len = b.create<arith::SelectOp>(loc, guard.getSrc(), full, zero);
    Value lengths = b.create<triton::SplatOp>(loc, lenTy, len);
    dma.getLenMutable().assign(lengths);
    return true;
  }
  return false;
}

// Whether `v` advances by exactly one per lane inside a core, i.e. whether
// `v[lane] == v[0] + lane` for the lanes a core owns. Only the forms Triton
// emits around `tl.arange` are seen through; anything else answers "cannot
// tell", which keeps the fold off just like the affine analysis does.
//
// A constant offset is only looked through when it is a multiple of the
// per-core tile. The wrap boundary of `(lane + C) % period` sits at
// `lane = -C (mod sizePerCore)`, so an unaligned `C` puts one wrap inside
// *every* core and the kept lanes stop being a prefix; `rhs - lhs` is then no
// longer their count. For the same reason `C - lane` is rejected outright --
// it counts down, not up.
bool isLaneStrideOne(Value v, int64_t laneAlignment) {
  Operation *defOp = v.getDefiningOp();
  if (!defOp)
    return false;
  if (auto range = dyn_cast<triton::MakeRangeOp>(defOp))
    return range.getStartAttr().getInt() % laneAlignment == 0;
  if (auto range = dyn_cast<triton::xpu::MakeRangeOp>(defOp))
    return range.getStartAttr().getInt() % laneAlignment == 0;
  if (isa<mlir::arith::ExtSIOp, mlir::arith::ExtUIOp, mlir::arith::TruncIOp,
          mlir::arith::IndexCastOp>(defOp))
    return isLaneStrideOne(defOp->getOperand(0), laneAlignment);
  if (auto subOp = dyn_cast<mlir::arith::SubIOp>(defOp)) {
    int64_t offset;
    if (constantIntSplat(subOp.getRhs(), offset))
      return offset % laneAlignment == 0 &&
             isLaneStrideOne(subOp.getLhs(), laneAlignment);
    return false;
  }
  if (auto addOp = dyn_cast<mlir::arith::AddIOp>(defOp)) {
    int64_t offset;
    if (constantIntSplat(addOp.getRhs(), offset))
      return offset % laneAlignment == 0 &&
             isLaneStrideOne(addOp.getLhs(), laneAlignment);
    if (constantIntSplat(addOp.getLhs(), offset))
      return offset % laneAlignment == 0 &&
             isLaneStrideOne(addOp.getRhs(), laneAlignment);
    return false;
  }
  return false;
}

// `offs % period` does not have a global unit step, but the fold is
// still sound for it whenever the modulo boundary never falls inside a core.
// The tile is strip-mined, so a core owns the lanes `base .. base +
// sizePerCore - 1` with `base = (core_id + loopIdx * core_num) * sizePerCore`;
// a `period` that is a multiple of `sizePerCore` therefore keeps every lane of
// a core on the same run, `lhs` really does advance by one within the run, and
// `rhs - lhs` is exactly the number of kept lanes -- which lets the block DMA
// survive instead of degrading to one DMA per lane.
//
// Only the shape `cmpi(remsi(idx, period), lim)` is recognised. A modulo hidden
// behind `expand_dims`/`broadcast` is still rejected, which costs the block DMA
// but keeps the mask; the rank-changed forms have no length operand that
// describes them per row anyway.
bool coreAlignedPeriodKeepsFoldSound(arith::CmpIOp cmpiOp) {
  auto tensorTy = dyn_cast<RankedTensorType>(cmpiOp.getLhs().getType());
  if (!tensorTy)
    return false;
  auto layout =
      dyn_cast_or_null<triton::xpu::ClusterLayoutAttr>(tensorTy.getEncoding());
  if (!layout)
    return false;
  ArrayRef<unsigned> sizePerCore = layout.getSizePerCore();
  if (sizePerCore.empty() || sizePerCore.back() == 0)
    return false;

  Value lhs = cmpiOp.getLhs();
  Operation *defOp = lhs.getDefiningOp();
  if (!isa_and_nonnull<mlir::arith::RemSIOp, mlir::arith::RemUIOp>(defOp))
    return false;
  int64_t period = 0;
  if (!constantIntSplat(defOp->getOperand(1), period) || period <= 0)
    return false;
  if (period % sizePerCore.back() != 0)
    return false;
  // `(2 * i) % period` wraps on the same boundaries but no longer advances by
  // one per lane, so the dividend has to be the lane index itself.
  return isLaneStrideOne(defOp->getOperand(0), sizePerCore.back());
}

// Prove two independent facts: the live lanes form a prefix, and the
// addresses are consecutive over each run. A column comparison alone proves
// neither. Only accept a single aligned, one-dimensional packet per core.
namespace {
struct Packet {
  int64_t width = 0;
  int64_t run = 0;
  bool contiguous = false;
  int64_t period = 0;
  int64_t pitch = 0;
};

static Value stripIndexExtension(Value v) {
  if (auto ext = v.getDefiningOp<arith::ExtSIOp>())
    return ext.getIn();
  return v;
}

static bool isLinearPacket(Value index, int64_t width) {
  int64_t tile = 0;
  if (auto add = index.getDefiningOp<arith::AddIOp>()) {
    Value base = add.getLhs();
    index = add.getRhs();
    if (!base.getDefiningOp<triton::SplatOp>())
      std::swap(base, index);
    auto splat = base.getDefiningOp<triton::SplatOp>();
    if (!splat)
      return false;
    auto mul = splat.getSrc().getDefiningOp<arith::MulIOp>();
    if (!mul ||
        !stripIndexExtension(mul.getLhs())
             .getDefiningOp<triton::GetProgramIdOp>() ||
        !constantIntSplat(mul.getRhs(), tile) || tile <= 0 ||
        tile > INT32_MAX || tile % width)
      return false;
  }
  auto v = stripIndexExtension(index);
  auto range = v.getDefiningOp<triton::xpu::MakeRangeOp>();
  if (!range || range.getStart() != 0 || range.getUnrollIndex() ||
      !range.getEnd() || range.getEnd() > INT32_MAX ||
      range.getRealSize() < range.getEnd() || range.getRealSize() > INT32_MAX ||
      (tile && tile != range.getRealSize()))
    return false;
  // A sliced arange uses the canonical nonnegative packet loop. Reject
  // arbitrary shifts, including a signed restart inside a repeated row.
  if (auto iv = range.getLoopIndex()) {
    int64_t c;
    if (constantIntSplat(iv, c)) {
      if (c != 0)
        return false;
    } else {
      auto castOp = iv.getDefiningOp<arith::IndexCastOp>();
      auto arg =
          castOp ? dyn_cast<BlockArgument>(castOp.getIn()) : BlockArgument();
      if (!arg)
        return false;
      auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
      int64_t lo, hi, step;
      if (!loop || loop.getInductionVar() != arg ||
          !constantIntSplat(loop.getLowerBound(), lo) || lo != 0 ||
          !constantIntSplat(loop.getStep(), step) || step != 1 ||
          !constantIntSplat(loop.getUpperBound(), hi) || hi <= 0 ||
          hi > range.getRealSize() / range.getEnd())
        return false;
    }
  }
  auto ty = cast<RankedTensorType>(v.getType());
  auto layout = dyn_cast_or_null<ClusterLayoutAttr>(ty.getEncoding());
  return layout && ty.getRank() == 1 && ty.getDimSize(0) == range.getEnd() &&
         ty.getDimSize(0) % width == 0 &&
         layout.getElemsPerThread(ty.getShape())[0] == width;
}

static Packet provePacket(Value ptr, Value index, Value bound) {
  auto ty = dyn_cast<RankedTensorType>(index.getType());
  auto addr = dyn_cast<RankedTensorType>(ptr.getType());
  int64_t limit;
  if (!ty || !addr || !ty.hasStaticShape() || ty.getRank() != 1 ||
      ty.getShape() != addr.getShape() ||
      ty.getEncoding() != addr.getEncoding() ||
      !(ty.getElementType().isInteger(32) ||
        ty.getElementType().isInteger(64)) ||
      !(constantIntSplat(bound, limit) ||
        bound.getDefiningOp<triton::SplatOp>()))
    return {};
  auto layout = dyn_cast_or_null<ClusterLayoutAttr>(ty.getEncoding());
  if (!layout || layout.getSizePerCore().size() != 1)
    return {};
  int64_t width = layout.getElemsPerThread(ty.getShape())[0];
  if (width < 2 || (width & (width - 1)) ||
      width != layout.getSizePerCore()[0] || !isLinearPacket(index, width))
    return {};
  auto gep = ptr.getDefiningOp<triton::AddPtrOp>();
  if (!gep || !gep.getPtr().getDefiningOp<triton::SplatOp>() ||
      gep.getOffset().getType() != ty)
    return {};
  Value offset = gep.getOffset();
  if (offset == index)
    return {width, width, true};

  // (i / n) * pitch + i % n. With pitch == n this is exactly i.
  // Otherwise a sub-packet must not cross a row or a signed wrap.
  Value col = offset, row;
  if (auto add = offset.getDefiningOp<arith::AddIOp>()) {
    col = add.getLhs();
    row = add.getRhs();
    if (!row.getDefiningOp<arith::MulIOp>())
      std::swap(col, row);
  }
  auto *rem = col.getDefiningOp();
  int64_t n, pitch = 0;
  if (!isa_and_nonnull<arith::RemSIOp, arith::RemUIOp>(rem) ||
      rem->getOperand(0) != index || !constantIntSplat(rem->getOperand(1), n) ||
      n <= 0)
    return {};
  if (row) {
    auto mul = row.getDefiningOp<arith::MulIOp>();
    if (!mul || !constantIntSplat(mul.getRhs(), pitch) || pitch <= 0)
      return {};
    auto *div = mul.getLhs().getDefiningOp();
    if (!div || !((isa<arith::DivSIOp>(div) && isa<arith::RemSIOp>(rem)) ||
                  (isa<arith::DivUIOp>(div) && isa<arith::RemUIOp>(rem))))
      return {};
    if (div->getOperand(0) != index || div->getOperand(1) != rem->getOperand(1))
      return {};
    if (pitch == n)
      return {width, width, true};
  }
  return {width, std::gcd(width, std::gcd(n, pitch)), false, n, pitch};
}

// Re-evaluate the address only after Mask has replaced the i1 predicate.
// The LM side stays dense. Do not change fills, cache layout or lane masks.
static void recoverPrefixRead(GM2LMOp read) {
  if (static_cast<OffsetState>(read.getOffsetState()) != OffsetState::Unknown ||
      read.getFixedStride() != INT32_MIN || read.getTensorColSize() != -1 ||
      read.getAtomicSim() || read.getCache() || read.getBufPtr() ||
      read.getHandwrittenOffsetState() || read->use_empty())
    return;
  auto sub = read.getLen().getDefiningOp<arith::SubIOp>();
  if (!sub)
    return;
  for (auto *user : read->getUsers()) {
    auto load = dyn_cast<triton::xpu::LoadOp>(user);
    if (!load || load.getPtr() != read.getResult() || load.getStride() != 1 ||
        load.getIsDiscrete() || !load.getMask())
      return;
    auto cmp = load.getMask().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
        cmp.getLhs() != sub.getRhs() || cmp.getRhs() != sub.getLhs())
      return;
  }
  auto packet = provePacket(read.getPtr(), sub.getRhs(), sub.getLhs());
  if (packet.contiguous) {
    read.setOffsetState(static_cast<int32_t>(OffsetState::Continuous));
    read.setFixedStride(1);
  } else if (packet.period > 0 && packet.period == read.getRowLen() &&
             packet.period >= packet.width && packet.period <= INT32_MAX &&
             packet.pitch <= INT32_MAX && packet.pitch == read.getRowStride() &&
             getElementTypeOrSelf(sub.getRhs().getType()).isInteger(64)) {
    // Widened program-id and range arithmetic cannot wrap for a signed
    // 32-bit grid and tile. The prefix fixes i = limit - len. At most one
    // row boundary can lie inside this packet. Keep an unknown pitch opaque.
    int64_t bound;
    if (!constantIntSplat(sub.getLhs(), bound) || bound <= 0 ||
        bound > INT32_MAX)
      return;
    if (packet.period % packet.width == 0) {
      read.setOffsetState(static_cast<int32_t>(OffsetState::Continuous));
      read.setFixedStride(1);
    } else {
      read->setAttr("xpu.prefix_limit",
                    OpBuilder(read).getI64IntegerAttr(bound));
    }
  } else if (packet.run >= 4 && read.getRowLen() > 0 &&
             read.getRowLen() % packet.run == 0) {
    read->setAttr("xpu.prefix_run",
                  OpBuilder(read).getI32IntegerAttr(packet.run));
  }
}

// Do not move the operation or widen a surrounding guard. The existing
// block store guards a zero length. Compute the count in unsigned arithmetic
// after testing the signed predicate, so a large positive distance is safe.
static bool foldPrefixWrite(LM2GMOp write) {
  auto cmp = write.getLen().getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
      write.getTensorColSize() != -1 || write.getAtomicSim() ||
      write.getBufPtr() ||
      static_cast<OffsetState>(write.getOffsetState()) !=
          OffsetState::Continuous)
    return false;
  auto packet = provePacket(write.getPtr(), cmp.getLhs(), cmp.getRhs());
  if (!packet.contiguous)
    return false;
  // Alloca consumes a StoreOp immediately followed by its DMA.
  // Define the count at the comparison and keep the pair adjacent.
  OpBuilder b(cmp);
  b.setInsertionPointAfter(cmp);
  auto loc = cmp.getLoc();
  auto ty = cast<RankedTensorType>(cmp.getLhs().getType());
  auto constant = [&](int64_t n) -> Value {
    return b.create<arith::ConstantOp>(
        loc,
        DenseElementsAttr::get(ty, b.getIntegerAttr(ty.getElementType(), n)));
  };
  Value count = b.create<arith::SubIOp>(loc, cmp.getRhs(), cmp.getLhs());
  count = b.create<arith::MinUIOp>(loc, count, constant(packet.width));
  count = b.create<arith::SelectOp>(loc, cmp.getResult(), count, constant(0));
  write.getLenMutable().assign(count);
  return true;
}

// Estimate only scalarized DMA pressure. Each independently guarded address
// needs a 64-bit pointer. Count a peak per transfer, not a sum over the graph.
// The final ELF stack check remains authoritative.
static void estimateTransferStack(ModuleOp m) {
  int64_t peak = 0;
  auto visit = [&](Value ptr, Value len, int32_t state, int64_t run) {
    auto ty = dyn_cast<RankedTensorType>(ptr.getType());
    if (!ty || !ty.hasStaticShape() || ty.getRank() != 1 || !len ||
        static_cast<OffsetState>(state) != OffsetState::Unknown)
      return;
    auto layout = dyn_cast_or_null<ClusterLayoutAttr>(ty.getEncoding());
    if (!layout || layout.getSizePerCore().size() != 1)
      return;
    int64_t lanes = layout.getElemsPerThread(ty.getShape())[0];
    if (lanes > 1 && lanes == layout.getSizePerCore()[0])
      peak = std::max(peak, 8 * (run > 1 ? 2 * lanes / run : lanes));
  };
  m.walk([&](GM2LMOp op) {
    if (op.getFixedStride() == INT32_MIN && !op.getAtomicSim() &&
        !op.getCache()) {
      if (op->hasAttr("xpu.prefix_limit")) {
        peak = std::max<int64_t>(peak, 16);
        return;
      }
      auto run = op->getAttrOfType<IntegerAttr>("xpu.prefix_run");
      visit(op.getPtr(), op.getLen(), op.getOffsetState(),
            run ? run.getInt() : 1);
    }
  });
  m.walk([&](LM2GMOp op) {
    if (!op.getAtomicSim())
      visit(op.getPtr(), op.getLen(), op.getOffsetState(), 1);
  });
  if (peak)
    m->setAttr("xpu.dma_stack_bytes", OpBuilder(m).getI64IntegerAttr(peak));
}
} // namespace

// The count and the first-lane guard rely on the same proof. In particular,
// (C - lane) < bound is a suffix, and 2 * lane < bound has a different count.
// A splat can be a bound or an origin but can never supply the unit step.
enum class LaneStep { Uniform, Forward, Unknown };

static LaneStep getLaneStep(Value v, llvm::DenseMap<Value, LaneStep> &seen) {
  auto ty = dyn_cast<RankedTensorType>(v.getType());
  if (!ty || ty.getRank() == 0)
    return LaneStep::Uniform;
  auto inserted = seen.try_emplace(v, LaneStep::Unknown);
  if (!inserted.second)
    return inserted.first->second;
  auto *op = v.getDefiningOp();
  int64_t constant;
  // A one-element physical slice may still advance through a larger logical
  // range. Follow the defining expression, including through arithmetic.
  LaneStep result = LaneStep::Unknown;
  if (isa_and_nonnull<triton::MakeRangeOp, triton::xpu::MakeRangeOp>(op)) {
    result = LaneStep::Forward;
  } else if (constantIntSplat(v, constant) ||
             isa_and_nonnull<triton::SplatOp>(op)) {
    result = LaneStep::Uniform;
  } else if (op && op->getNumOperands() == 1 &&
             (isRankOrLayoutOnly(op) ||
              isa<arith::ExtSIOp, arith::ExtUIOp>(op))) {
    result = getLaneStep(op->getOperand(0), seen);
  } else if (isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op)) {
    auto lhs = op->getOperand(0), rhs = op->getOperand(1);
    auto l = getLaneStep(lhs, seen);
    auto r = getLaneStep(rhs, seen);
    if (l == LaneStep::Uniform && r == LaneStep::Uniform) {
      result = LaneStep::Uniform;
    } else if (isa<arith::MulIOp>(op)) {
      if (constantIntSplat(rhs, constant) && constant == 1)
        result = l;
      else if (constantIntSplat(lhs, constant) && constant == 1)
        result = r;
    } else if (r == LaneStep::Uniform) {
      result = l;
    } else if (l == LaneStep::Uniform && isa<arith::AddIOp>(op)) {
      result = r;
    }
  }
  seen[v] = result;
  return result;
}

bool lengthFoldIsSound(arith::CmpIOp cmpiOp) {
  llvm::DenseMap<Value, LaneStep> seen;
  if (getLaneStep(cmpiOp.getRhs(), seen) != LaneStep::Uniform)
    return false;
  return getLaneStep(cmpiOp.getLhs(), seen) == LaneStep::Forward ||
         coreAlignedPeriodKeepsFoldSound(cmpiOp);
}

} // namespace

bool maskBecomesSuffixLength(Value mask) {
  auto cmpi = mask.getDefiningOp<arith::CmpIOp>();
  return cmpi &&
         (cmpi.getPredicate() == arith::CmpIPredicate::slt ||
          cmpi.getPredicate() == arith::CmpIPredicate::ult) &&
         lengthFoldIsSound(cmpi);
}

namespace {

// Whether every core owns at least one lane of the tile the predicate masks.
// The lowering hands core `c` the contiguous run starting at
// `c * elemsPerThread` with `elemsPerThread = ceil(shape / cores)` (see
// MakeRangeOpToLLVM and ClusterLayoutAttr::getElemsPerThread), so the trailing
// cores fall off the end whenever the shape is not a multiple of the core
// count. Those waves hold no element at all, yet they are still addressed as
// `base + core_id`: running them would read a lane of the tile they do not take
// part in (and store it back), so the guard has to stay even when the tail
// writes per-lane addresses. Comparing the lane count with the core count is
// not enough -- it only holds when the run per core is a single element.
bool tileCoversEveryCore(arith::CmpIOp cmpiOp) {
  auto tensorTy = dyn_cast<RankedTensorType>(cmpiOp.getResult().getType());
  if (!tensorTy)
    return false;
  auto layout =
      dyn_cast_or_null<triton::xpu::ClusterLayoutAttr>(tensorTy.getEncoding());
  if (!layout)
    return false;
  ArrayRef<int64_t> shape = tensorTy.getShape();
  ArrayRef<unsigned> coresPerGroup = layout.getCoresPerGroup();
  ArrayRef<unsigned> groupsPerCluster = layout.getGroupsPerCluster();
  if (coresPerGroup.size() != shape.size() ||
      groupsPerCluster.size() != shape.size())
    return false;
  SmallVector<unsigned> elemsPerThread = layout.getElemsPerThread(shape);
  for (unsigned d = 0; d < shape.size(); ++d) {
    int64_t cores = (int64_t)coresPerGroup[d] * (int64_t)groupsPerCluster[d];
    if ((cores - 1) * (int64_t)elemsPerThread[d] >= shape[d])
      return false;
  }
  return true;
}

enum class TailWrite { Predicated, Unpredicated };

TailWrite classifyTailWrite(Operation *op, Value &ptr) {
  auto bySlot = [&](Value pred, Value p) {
    if (pred)
      return TailWrite::Predicated;
    ptr = p;
    return TailWrite::Unpredicated;
  };
  return llvm::TypeSwitch<Operation *, TailWrite>(op)
      .Case<triton::xpu::LM2GMOp, triton::xpu::SM2GMOp>(
          [&](auto dmaOp) { return bySlot(dmaOp.getLen(), dmaOp.getPtr()); })
      .Case<triton::xpu::StoreOp, triton::AtomicRMWOp>([&](auto guarded) {
        return bySlot(guarded.getMask(), guarded.getPtr());
      })
      .Case<triton::AtomicCASOp>([&](triton::AtomicCASOp atomicCAS) {
        ptr = atomicCAS.getPtr();
        return TailWrite::Unpredicated;
      })
      .Case<triton::xpu::TLENormCopyLocalToGlobalOp>(
          [&](triton::xpu::TLENormCopyLocalToGlobalOp tleCopy) {
            ptr = tleCopy.getDstPtrs();
            return TailWrite::Unpredicated;
          })
      .Case<triton::xpu::TLECopyLocalToGlobalOp, triton::xpu::LM2GMMaskOp,
            triton::xpu::SM2GMMaskOp>(
          [](auto) { return TailWrite::Unpredicated; })
      .Default([&](Operation *unknown) {
        if (isa<triton::xpu::XPUPrintOp, triton::AssertOp>(unknown) ||
            !hasEffect<MemoryEffects::Write>(unknown))
          return TailWrite::Predicated;
        return TailWrite::Unpredicated;
      });
}

bool everyTailWriteSatisfies(Operation *cmpiOp, Operation *terminator,
                             llvm::function_ref<bool(Operation *, Value)> fn) {
  for (Operation *cur = cmpiOp->getNextNode(); cur && cur != terminator;
       cur = cur->getNextNode()) {
    auto result = cur->walk([&](Operation *nested) {
      Value ptr;
      if (classifyTailWrite(nested, ptr) == TailWrite::Unpredicated &&
          !fn(nested, ptr))
        return WalkResult::interrupt();
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      return false;
  }
  return true;
}

// A guard may skip the tile only when all tail writes, including those in
// nested regions, have their own predicate.
bool tailIfIsSafe(Operation *cmpiOp, Operation *terminator) {
  return everyTailWriteSatisfies(cmpiOp, terminator,
                                 [](Operation *, Value) { return false; });
}

bool offsetProvenUniform(Value offset, llvm::DenseMap<Value, bool> &memo) {
  if (!offset)
    return false;
  if (!isa<RankedTensorType>(offset.getType()))
    return true;
  auto inserted = memo.try_emplace(offset, false);
  if (!inserted.second)
    return inserted.first->second;
  Operation *def = offset.getDefiningOp();
  if (!def)
    return false;
  bool uniform = isa<triton::SplatOp>(def);
  if (auto constant = dyn_cast<arith::ConstantOp>(def)) {
    auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
    uniform = dense && dense.isSplat();
  } else if (isa<triton::BroadcastOp, triton::xpu::BroadcastOp>(def)) {
    uniform = offsetProvenUniform(def->getOperand(0), memo);
  } else if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def)) {
    uniform = llvm::all_of(def->getOperands(), [&](Value operand) {
      return offsetProvenUniform(operand, memo);
    });
  }
  return memo[offset] = uniform;
}

// Extra waves must never overwrite a single shared destination, e.g. the
// scalar result of an index reduction. Check every offset in the chain.
bool ptrProvenSameAddress(Value ptr) {
  llvm::DenseMap<Value, bool> memo;
  while (isa<RankedTensorType>(ptr.getType())) {
    if (ptr.getDefiningOp<triton::SplatOp>())
      return true;
    auto add = ptr.getDefiningOp<triton::AddPtrOp>();
    if (!add || !offsetProvenUniform(add.getOffset(), memo))
      return false;
    ptr = add.getPtr();
  }
  return true;
}

bool tailWritesTileLanes(Operation *cmpiOp, Operation *terminator) {
  return everyTailWriteSatisfies(
      cmpiOp, terminator, [&](Operation *, Value ptr) {
        if (!ptr || !isa<RankedTensorType>(ptr.getType()))
          return false;
        return !ptrProvenSameAddress(ptr);
      });
}

bool tailIsSafeUnguarded(Operation *cmpiOp, Operation *terminator,
                         bool hasOtherFill) {
  return tailIfIsSafe(cmpiOp, terminator) ||
         (hasOtherFill && tailWritesTileLanes(cmpiOp, terminator) &&
          tileCoversEveryCore(cast<arith::CmpIOp>(cmpiOp)));
}

bool tailIfIsBuildable(Operation *terminator) {
  if (isa<triton::ReturnOp>(terminator))
    return true;
  auto yieldOp = dyn_cast<scf::YieldOp>(terminator);
  if (!yieldOp)
    return false;
  if (yieldOp.getResults().empty() || isa<scf::ForOp>(yieldOp->getParentOp()))
    return true;
  if (auto parentIfOp = dyn_cast<scf::IfOp>(yieldOp->getParentOp()))
    return yieldOp->getParentRegion() == &parentIfOp.getThenRegion() &&
           parentIfOp.elseBlock();
  if (auto parentWhileOp = dyn_cast<scf::WhileOp>(yieldOp->getParentOp()))
    return yieldOp->getParentRegion() == &parentWhileOp.getAfter();
  return false;
}

bool collectWhileYieldSlice(scf::YieldOp yieldOp,
                            const llvm::SetVector<Operation *> &wrapped,
                            llvm::SetVector<Operation *> &hoisted) {
  llvm::SmallVector<Value> worklist(yieldOp.getResults().begin(),
                                    yieldOp.getResults().end());
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    Operation *defOp = value.getDefiningOp();
    if (!defOp || !wrapped.contains(defOp))
      continue;
    if (!hoisted.insert(defOp))
      continue;
    if (!isMemoryEffectFree(defOp))
      return false;
    worklist.append(defOp->operand_begin(), defOp->operand_end());
    if (defOp->getNumRegions() > 0) {
      llvm::SetVector<Value> captured;
      getUsedValuesDefinedAbove(defOp->getRegions(), captured);
      worklist.append(captured.begin(), captured.end());
    }
  }
  return true;
}

// Whether the load(s) this predicate masks define a value for the masked-off
// lanes, i.e. were given an `other` operand.
bool maskUsersDefineOtherFill(const llvm::SetVector<Operation *> &users) {
  for (Operation *user : users) {
    if (auto gm2lm = dyn_cast<triton::xpu::GM2LMOp>(user)) {
      if (gm2lm.getOther())
        return true;
    } else if (auto gm2lm = dyn_cast<triton::xpu::GM2LMMaskOp>(user)) {
      if (gm2lm.getOther())
        return true;
    }
  }
  return false;
}
using MaskUsers = llvm::DenseMap<Operation *, llvm::SetVector<Operation *>>;

// Continuous copies clamp the byte count, and a variable-stride gather
// guards each lane. A scalar or row copy may still read its first element
// when the entire neighbor prefix is empty, so retain its own guard.
static bool canSkipEmptyRead(triton::xpu::GM2LMOp read) {
  if (read.getTensorColSize() != -1)
    return false;
  auto state = static_cast<OffsetState>(read.getOffsetState());
  return state == OffsetState::Continuous ||
         (state == OffsetState::Unknown && read.getFixedStride() == INT32_MIN);
}

// Require direct rank-one reads with an explicit fill. When a prefix is
// empty its DMA length is clamped to zero and the fill supplies every lane.
static bool hasOnlyFilledReads(arith::CmpIOp cmp, const MaskUsers &users) {
  auto type = dyn_cast<RankedTensorType>(cmp.getLhs().getType());
  if (!type || type.getRank() != 1 || !type.getElementType().isInteger(32))
    return false;
  auto it = users.find(cmp);
  if (it == users.end())
    return false;
  return llvm::all_of(it->second, [&](Operation *user) {
    auto read = dyn_cast<triton::xpu::GM2LMOp>(user);
    return read && read.getLen() == cmp.getResult() && read.getOther() &&
           canSkipEmptyRead(read);
  });
}

static bool isCurrentLaneMask(arith::CmpIOp base, arith::CmpIOp next,
                              const MaskUsers &users) {
  if (!base || base->getBlock() != next->getBlock() ||
      !base->isBeforeInBlock(next))
    return false;
  if (base.getPredicate() != next.getPredicate() ||
      base.getRhs() != next.getRhs())
    return false;
  return hasOnlyFilledReads(base, users);
}

static Value getCurrentLaneIndex(arith::CmpIOp cmp) {
  auto add = cmp.getLhs().getDefiningOp<arith::AddIOp>();
  int64_t offset;
  if (!add || !constantIntSplat(add.getRhs(), offset) || offset != 1)
    return {};
  return add.getLhs();
}

// A second guard for i+1 drops the last valid i from the reduction.
// Keep the two lengths independent and let the earlier mask guard the tile.
//   before: if (i < n) { if (i+1 < n) { reduce(a[i]); read(a[i+1]); } }
//   after:  if (i < n) { reduce(a[i]); read(a[i+1], len=n-i-1); }
static bool canShareCurrentLaneGuard(arith::CmpIOp cmp,
                                     const MaskUsers &users) {
  if (cmp.getPredicate() != arith::CmpIPredicate::slt ||
      !hasOnlyFilledReads(cmp, users))
    return false;
  Value index = getCurrentLaneIndex(cmp);
  if (!index || !tailIfIsSafe(cmp, cmp->getBlock()->getTerminator()))
    return false;
  return llvm::any_of(index.getUsers(), [&](Operation *user) {
    auto base = dyn_cast<arith::CmpIOp>(user);
    return isCurrentLaneMask(base, cmp, users) && base.getLhs() == index;
  });
}
} // namespace

struct TritonXPUMaskPass : public impl::TritonXPUMaskBase<TritonXPUMaskPass> {

public:
  using impl::TritonXPUMaskBase<TritonXPUMaskPass>::TritonXPUMaskBase;

  void getOpChain(llvm::SetVector<Operation *> &opChain, Operation *op) {
    if (!op || opChain.contains(op))
      return;

    opChain.insert(op);

    if (op->use_empty())
      return;

    for (Operation *user : op->getUsers()) {
      getOpChain(opChain, user);
    }
  }

  bool isFindUserOpImpl(Operation *startingOp, Operation *targetOp,
                        llvm::SetVector<Operation *> &visitedOps) {
    if (startingOp == targetOp) {
      return true;
    }

    if (!startingOp || visitedOps.contains(startingOp)) {
      return false;
    }

    visitedOps.insert(startingOp);

    for (auto userOp : startingOp->getUsers()) {
      if (isFindUserOpImpl(userOp, targetOp, visitedOps)) {
        return true;
      }
    }

    return false;
  }

  bool isFindUserOp(Operation *startingOp, Operation *targetOp) {
    llvm::SetVector<Operation *> visitedOps;
    return isFindUserOpImpl(startingOp, targetOp, visitedOps);
  }

  // Block Access Optimization Degradation
  // If the loadOp/storeOp .len() is not computed by subIOp, the block
  // read/write optimizations cannot be applied.
  static bool isBlockAccessLen(Value len) {
    if (len.getDefiningOp<mlir::arith::SubIOp>())
      return true;
    if (auto selectOp = len.getDefiningOp<mlir::arith::SelectOp>())
      return isBlockAccessLen(selectOp.getTrueValue());
    return false;
  }

  void blockAccessOptDeGrad(mlir::ModuleOp m) {
    m.walk([&](triton::xpu::GM2LMOp gm2lmOp) {
      auto len = gm2lmOp.getLen();
      if (len) {
        recoverPrefixRead(gm2lmOp);
        if (!isBlockAccessLen(len) && !foldUniformBlockRead(gm2lmOp)) {
          OpBuilder builder(gm2lmOp);
          auto loc = gm2lmOp->getLoc();
          gm2lmOp->setAttr("offsetState",
                           builder.getSI32IntegerAttr(
                               static_cast<int32_t>(OffsetState::Unknown)));
        }
      }
    });

    m.walk([&](triton::xpu::LM2GMOp lm2gmOp) {
      auto len = lm2gmOp.getLen();
      if (len) {
        if (!isBlockAccessLen(len) && !foldPrefixWrite(lm2gmOp)) {
          OpBuilder builder(lm2gmOp);
          auto loc = lm2gmOp->getLoc();
          lm2gmOp->setAttr("offsetState",
                           builder.getSI32IntegerAttr(
                               static_cast<int32_t>(OffsetState::Unknown)));
        }
      }
    });

    m.walk([&](triton::xpu::SM2GMOp sm2gmOp) {
      auto len = sm2gmOp.getLen();
      if (len) {
        if (!isBlockAccessLen(len)) {
          OpBuilder builder(sm2gmOp);
          auto loc = sm2gmOp->getLoc();
          sm2gmOp->setAttr("offsetState",
                           builder.getSI32IntegerAttr(
                               static_cast<int32_t>(OffsetState::Unknown)));
        }
      }
    });

    m.walk([&](triton::xpu::GM2LMMaskOp gm2lmOp) {
      auto len = gm2lmOp.getLen();
      if (len) {
        if (!isBlockAccessLen(len)) {
          OpBuilder builder(gm2lmOp);
          auto loc = gm2lmOp->getLoc();
          gm2lmOp->setAttr("offsetState",
                           builder.getSI32IntegerAttr(
                               static_cast<int32_t>(OffsetState::Unknown)));
        }
      }
    });

    m.walk([&](triton::xpu::LM2GMMaskOp lm2gmOp) {
      auto len = lm2gmOp.getLen();
      if (len) {
        if (!isBlockAccessLen(len)) {
          OpBuilder builder(lm2gmOp);
          auto loc = lm2gmOp->getLoc();
          lm2gmOp->setAttr("offsetState",
                           builder.getSI32IntegerAttr(
                               static_cast<int32_t>(OffsetState::Unknown)));
        }
      }
    });

    m.walk([&](triton::xpu::SM2GMMaskOp sm2gmOp) {
      auto len = sm2gmOp.getLen();
      if (len) {
        if (!isBlockAccessLen(len)) {
          OpBuilder builder(sm2gmOp);
          auto loc = sm2gmOp->getLoc();
          sm2gmOp->setAttr("offsetState",
                           builder.getSI32IntegerAttr(
                               static_cast<int32_t>(OffsetState::Unknown)));
        }
      }
    });
  }

  void addThreadIdMask(mlir::scf::IfOp ifOp, triton::xpu::LoadOp loadOp) {

    auto resTensorType = mlir::cast<RankedTensorType>(loadOp.getType());

    OpBuilder builder(ifOp);
    auto loc = ifOp->getLoc();

    // Step 1. get val
    auto rcvVal = builder.create<mlir::triton::xpu::ExtractOp>(
        loc, builder.getI64Type(), builder.getI32IntegerAttr(0), loadOp);
    auto rcvValI32 = builder.create<mlir::arith::TruncIOp>(
        loc, builder.getI32Type(), rcvVal);

    // Step 2. get ThreadNum
    auto clusterNum = builder.create<mlir::gpu::GridDimOp>(
        loc, builder.getIndexType(), mlir::gpu::Dimension::x);
    auto clusterNum_cast = builder.create<mlir::arith::IndexCastOp>(
        loc, builder.getI32Type(), clusterNum);
    auto coreNum = builder.create<mlir::gpu::BlockDimOp>(
        loc, builder.getIndexType(), mlir::gpu::Dimension::x);
    auto coreNum_cast = builder.create<mlir::arith::IndexCastOp>(
        loc, builder.getI32Type(), coreNum);
    auto threadNum = builder.create<mlir::arith::MulIOp>(
        loc, builder.getI32Type(), clusterNum_cast, coreNum_cast);

    // Step 3. val % ThreadNum
    auto remFOp =
        builder.create<mlir::arith::RemSIOp>(loc, rcvValI32, threadNum);

    // Step 4. get ThreadId
    auto threadIdOp = builder.create<mlir::triton::xpu::GetThreadIdOp>(
        loc, builder.getI32Type(), builder.getSI32IntegerAttr(1));

    // Step 5. threadId == val % ThreadNum
    auto threadCond = builder.create<mlir::arith::CmpIOp>(
        loc, builder.getI1Type(), mlir::arith::CmpIPredicate::eq, remFOp,
        threadIdOp);

    auto originCondOp = ifOp.getCondition();

    auto newCondOp = builder.create<mlir::arith::AndIOp>(
        loc, builder.getI1Type(), originCondOp, threadCond);

    ifOp->setOperand(0, newCondOp);
  }

  void atoNaiveMask(mlir::ModuleOp m) {
    m.walk([&](scf::IfOp ifOp) {
      OpBuilder builder(ifOp);
      auto loc = ifOp->getLoc();

      auto threadIdOp = builder.create<mlir::triton::xpu::GetCoreIdOp>(
          loc, builder.getI32Type());

      auto core0Op = builder.create<mlir::arith::ConstantIntOp>(loc, 0, 32);

      auto atomicCondOp = builder.create<mlir::arith::CmpIOp>(
          loc, builder.getI1Type(), mlir::arith::CmpIPredicate::eq, core0Op,
          threadIdOp);

      auto originCondOp = ifOp.getCondition();

      auto newCondOp = builder.create<mlir::arith::AndIOp>(
          loc, builder.getI1Type(), originCondOp, atomicCondOp);

      ifOp->setOperand(0, newCondOp);
    });
  }

  void atoOptimizationMask(mlir::ModuleOp m) {
    /*********************** Atomic Mask Opt **************************
    * %cst_0 = arith.constant dense<-1> : tensor<2048xi64>
    * %cst_1 = arith.constant dense<0.000000e+00> : tensor<2048xf32>
    *
    * Before Optimization:
    * %1 = tt.load: tensor<2048xi64>
    * %2 = tt.load: tensor<2048xf32>
    * %3 = arith.cmpi eq, %1, %cst_0 -> tensor<2048xi1>
    * %4 = arith.select %3, %cst_1, %2 -> tensor<2048xf32>,
    * %5 = tt.atomic_add %4 -> tensor<2048xf32>

    * After Optimization:
    * %1 = tt.load: tensor<2048xi64>
    * %3 = arith.cmpi eq, %1, %cst_0 -> tensor<2048xi1>
    * %4 = arith.neg %3        ------>     negativeCond
    * scf.if %4 {
    *   %2 = tt.load: tensor<2048xf32>
    *   %5 = tt.atomic_add %4 -> tensor<2048xf32>
    * }
    *
    *****************************************************************/
    arith::CmpIOp rcvCmpIOp;
    triton::xpu::LoadOp rcvLoadOp;
    arith::SelectOp rcvSelectOp;
    AtomicMaskCond atoMaskCond = AtomicMaskCond::NonActivate;
    bool atoMaskOpt = false;

    m.walk([&](arith::CmpIOp cmpIOp) {
      if (cmpIOp.getPredicate() == arith::CmpIPredicate::eq) {
        auto lhs = cmpIOp.getLhs();
        auto rhs = cmpIOp.getRhs();
        auto res = cmpIOp.getResult();

        // Assert Only Have One SelectOp User
        auto cmpiop_user_begin = cmpIOp->user_begin();
        auto cmpiop_user_end = cmpIOp->user_end();
        if (std::distance(cmpiop_user_begin, cmpiop_user_end) != 1)
          return;

        if (auto selectOp =
                dyn_cast<mlir::arith::SelectOp>(*cmpiop_user_begin)) {

          // Assert Only Have One AddFOp User
          auto selectop_user_begin = selectOp->user_begin();
          auto selectop_user_end = selectOp->user_end();
          if (std::distance(selectop_user_begin, selectop_user_end) != 1)
            return;

          if (auto addFOp = dyn_cast<arith::AddFOp>(*selectop_user_begin)) {
            auto trueVal = selectOp.getTrueValue();
            auto falseVal = selectOp.getFalseValue();

            auto trueLoadOp =
                dyn_cast<triton::xpu::LoadOp>(trueVal.getDefiningOp());
            auto falseConstOp =
                dyn_cast<arith::ConstantOp>(falseVal.getDefiningOp());

            auto trueConstOp =
                dyn_cast<arith::ConstantOp>(trueVal.getDefiningOp());
            auto falseLoadOp =
                dyn_cast<triton::xpu::LoadOp>(falseVal.getDefiningOp());

            if (trueLoadOp && falseConstOp) {
              if (auto denseAttr = mlir::dyn_cast<DenseElementsAttr>(
                      falseConstOp.getValue())) {
                float constValue = *denseAttr.getValues<float>().begin();
                if (constValue == 0.0f)
                  atoMaskCond = AtomicMaskCond::PostiveCond;
              }
            } else if (trueConstOp && falseLoadOp) {
              if (auto denseAttr = mlir::dyn_cast<DenseElementsAttr>(
                      trueConstOp.getValue())) {
                float constValue = *denseAttr.getValues<float>().begin();
                if (constValue == 0.0f)
                  atoMaskCond = AtomicMaskCond::NegativeCond;
              }
            }

            auto lhsLoadOp = dyn_cast<triton::xpu::LoadOp>(lhs.getDefiningOp());
            auto rhsConstOp = dyn_cast<arith::ConstantOp>(rhs.getDefiningOp());

            auto lhsConstOp = dyn_cast<arith::ConstantOp>(lhs.getDefiningOp());
            auto rhsLoadOp = dyn_cast<triton::xpu::LoadOp>(rhs.getDefiningOp());

            if ((lhsLoadOp && rhsConstOp) || (lhsConstOp && rhsLoadOp)) {
              rcvCmpIOp = cmpIOp;
              rcvLoadOp = lhsLoadOp ? lhsLoadOp : rhsLoadOp;
              rcvSelectOp = selectOp;
              atoMaskOpt = true;
            }
          }
        }
      }
    });

    // Step 1. Create If
    if (rcvCmpIOp && rcvLoadOp && atoMaskOpt &&
        atoMaskCond != AtomicMaskCond::NonActivate) {
      Operation *nextOp = rcvLoadOp->getNextNode();
      // Move the cmpi operation right after the load operation
      OpBuilder builder(rcvLoadOp);
      auto loc = rcvLoadOp->getLoc();
      builder.setInsertionPointAfter(rcvLoadOp);

      auto newCmpiOp = builder.create<mlir::arith::CmpIOp>(
          loc, rcvCmpIOp.getType(), mlir::arith::CmpIPredicate::eq,
          rcvCmpIOp.getLhs(), rcvCmpIOp.getRhs());
      rcvCmpIOp.replaceAllUsesWith(newCmpiOp.getResult());
      rcvCmpIOp.erase();

      auto trueValue = builder.create<mlir::arith::ConstantOp>(
          loc, builder.getI1Type(),
          builder.getIntegerAttr(builder.getI1Type(), 1));

      auto posCond = builder.create<mlir::triton::xpu::ExtractOp>(
          loc, builder.getI1Type(), builder.getI32IntegerAttr(0), newCmpiOp);

      auto negCond =
          builder.create<mlir::arith::XOrIOp>(loc, trueValue, posCond);

      // Create the SCF if operation
      scf::IfOp scfIfOp;
      if (atoMaskCond == AtomicMaskCond::PostiveCond) {
        scfIfOp = builder.create<mlir::scf::IfOp>(loc, posCond,
                                                  /*withElseRegion=*/false);
      } else if (atoMaskCond == AtomicMaskCond::NegativeCond) {
        scfIfOp = builder.create<mlir::scf::IfOp>(loc, negCond,
                                                  /*withElseRegion=*/false);
      }

      addThreadIdMask(scfIfOp, rcvLoadOp);

      // Move subsequent operations inside the ifOp's then block
      builder.setInsertionPointToStart(&scfIfOp.getThenRegion().front());
      Operation *yieldOp = scfIfOp.getThenRegion().front().getTerminator();
      while (nextOp) {
        Operation *currentOp = nextOp;
        nextOp = nextOp->getNextNode();
        if (!isa<scf::YieldOp>(currentOp)) {
          currentOp->moveBefore(yieldOp);
        }
      }
    }

    // Step 2. Eliminate Unvalid SelectOp
    if (rcvCmpIOp && rcvLoadOp && atoMaskOpt &&
        atoMaskCond != AtomicMaskCond::NonActivate) {
      auto true_value = rcvSelectOp.getTrueValue();
      auto false_value = rcvSelectOp.getFalseValue();

      if (atoMaskCond == AtomicMaskCond::PostiveCond) {
        rcvSelectOp.replaceAllUsesWith(true_value);
      } else if (atoMaskCond == AtomicMaskCond::NegativeCond) {
        rcvSelectOp.replaceAllUsesWith(false_value);
      }
      rcvSelectOp->erase();
    }
  }

  bool isOptMask(mlir::ModuleOp m) {
    bool isOpt = false;
    m.walk([&](triton::xpu::LM2GMOp lm2gmOp) {
      auto op = findDefOpBwd<mlir::arith::SelectOp>(lm2gmOp.getValue());
      if (op) {
        auto selectOp = cast<mlir::arith::SelectOp>(op);
        if (auto cmpIOp = dyn_cast<mlir::arith::CmpIOp>(
                selectOp.getCondition().getDefiningOp())) {
          if (cmpIOp.getPredicate() == arith::CmpIPredicate::eq) {
            isOpt = true;
          }
        }
      }
    });
    return isOpt;
  }

  // Add AtomicOp Simulation Condition
  // We must use the specifiy core to avoid access race
  void addAtomicSimulationCond(mlir::ModuleOp m) {
    bool atomicSim = false;
    bool simulatesRMW = false;
    m->walk([&](triton::xpu::GM2LMOp gm2lmOp) {
      simulatesRMW |= gm2lmOp.getAtomicSim();
      auto tensorTy = gm2lmOp.getResult().getType();
      if (auto rankTensorTy = mlir::dyn_cast<RankedTensorType>(tensorTy)) {
        auto gEncoding = mlir::cast<triton::xpu::ClusterLayoutAttr>(
            rankTensorTy.getEncoding());
        auto coresPerGroup = gEncoding.getCoresPerGroup();
        auto groupsPerCluster = gEncoding.getGroupsPerCluster();

        atomicSim = (llvm::find_if(coresPerGroup,
                                   [](unsigned int num) { return num != 1; }) ==
                     coresPerGroup.end()) &&
                    (llvm::find_if(groupsPerCluster, [](unsigned int num) {
                       return num != 1;
                     }) == groupsPerCluster.end());

        if (findUserOp<triton::ReduceOp>(gm2lmOp) ||
            findUserOp<triton::xpu::ReduceOp>(gm2lmOp)) {
          atomicSim = false;
        }
      }
    });

    m->walk([&](triton::xpu::GM2LMMaskOp gm2lmOp) {
      simulatesRMW |= gm2lmOp.getAtomicSim();
      auto tensorTy = gm2lmOp.getResult().getType();
      if (auto rankTensorTy = mlir::dyn_cast<RankedTensorType>(tensorTy)) {
        auto gEncoding = mlir::cast<triton::xpu::ClusterLayoutAttr>(
            rankTensorTy.getEncoding());
        auto coresPerGroup = gEncoding.getCoresPerGroup();
        auto groupsPerCluster = gEncoding.getGroupsPerCluster();

        atomicSim = (llvm::find_if(coresPerGroup,
                                   [](unsigned int num) { return num != 1; }) ==
                     coresPerGroup.end()) &&
                    (llvm::find_if(groupsPerCluster, [](unsigned int num) {
                       return num != 1;
                     }) == groupsPerCluster.end());

        if (findUserOp<triton::ReduceOp>(gm2lmOp) ||
            findUserOp<triton::xpu::ReduceOp>(gm2lmOp)) {
          atomicSim = false;
        }
      }
    });

    if (!atomicSim)
      return;

    AtomicMaskType atoMaskTy = AtomicMaskType::NaiveMask;
    if (maskValue != -1 && isOptMask(m)) {
      atoMaskTy = AtomicMaskType::OptimizationMask;
    }

    switch (atoMaskTy) {
    case AtomicMaskType::NaiveMask: {
      // Simulated RMWs use a single-core layout for the whole kernel.
      // A tail guard is optional (e.g. a sparse mask stays per-lane), so
      // attaching ownership to existing ifs can duplicate updates. It also
      // changes the semantics of user-written if/else regions.
      if (simulatesRMW) {
        if (!oneCoreActOnly)
          addOneCoreCalculationCond(m);
      } else {
        atoNaiveMask(m);
      }
      break;
    }
    case AtomicMaskType::OptimizationMask: {
      atoOptimizationMask(m);
      break;
    }
    default:
      llvm_unreachable("Unknown Atomic Mask Type");
    }
  }

  void addOneCoreCalculationCond(mlir::ModuleOp m) {
    m.walk([&](triton::FuncOp func) {
      auto &initOp = *(func.getOps().begin());
      //   llvm::errs() << "initOp:";
      //   initOp.dump();
      //   llvm::errs() << "\n";

      OpBuilder builder(&initOp);
      auto loc = initOp.getLoc();
      auto threadIdOp = builder.create<mlir::triton::xpu::GetCoreIdOp>(
          loc, builder.getI32Type());
      auto core0Op = builder.create<mlir::arith::ConstantIntOp>(loc, 0, 32);

      auto cond = builder.create<mlir::arith::CmpIOp>(
          loc, builder.getI1Type(), mlir::arith::CmpIPredicate::eq, core0Op,
          threadIdOp);

      auto scfIfOp = builder.create<mlir::scf::IfOp>(loc, cond,
                                                     /*withElseRegion=*/false);

      builder.setInsertionPointToStart(&scfIfOp.getThenRegion().front());
      Operation *yieldOp = scfIfOp.getThenRegion().front().getTerminator();
      Operation *nextOp = initOp.getNextNode();
      initOp.moveBefore(yieldOp);
      while (nextOp) {
        Operation *currentOp = nextOp;
        nextOp = nextOp->getNextNode();
        if (!isa<scf::YieldOp>(currentOp) &&
            !isa<triton::ReturnOp>(currentOp)) {
          currentOp->moveBefore(yieldOp);
        }
      }
    });
  }

  void runOnOperation() override {
    mlir::ModuleOp m = getOperation();

    // Step 0. Convert CmpOp+SplatOp to SplatOp+CmpOp
    m.walk([&](triton::SplatOp splatOp) {
      if (auto splatDefOp = splatOp.getSrc().getDefiningOp()) {
        if (auto cmpiOp = dyn_cast<arith::CmpIOp>(splatDefOp)) {
          OpBuilder builder(splatOp);
          auto loc = cmpiOp->getLoc();
          auto lhs = cmpiOp.getLhs();
          auto rhs = cmpiOp.getRhs();
          auto lhsElemTy = lhs.getType();
          if (auto lhsTensorTy = dyn_cast<RankedTensorType>(lhs.getType())) {
            lhsElemTy = lhsTensorTy.getElementType();
          }
          auto resTy = cast<RankedTensorType>(splatOp.getType());
          auto newSplatTy = RankedTensorType::get(resTy.getShape(), lhsElemTy,
                                                  resTy.getEncoding());
          auto lhsSplatOp =
              builder.create<triton::SplatOp>(loc, newSplatTy, lhs);
          auto rhsSplatOp =
              builder.create<triton::SplatOp>(loc, newSplatTy, rhs);
          auto newCmpiOp = builder.create<arith::CmpIOp>(
              loc, resTy, cmpiOp.getPredicate(), lhsSplatOp, rhsSplatOp);
          splatOp.replaceAllUsesWith(newCmpiOp.getResult());
        }
      }
    });

    // Step 1. Replace CmiOp with SubOp(replace mask with len)
    MaskUsers maskUsersMap;
    llvm::SetVector<Operation *> cmpiOps;

    m.walk([&](mlir::arith::CmpIOp cmpiOp) {
      llvm::SetVector<Operation *> maskUsers;
      llvm::SetVector<Operation *> cmpiOpUsers;
      if (cmpiOp.getPredicate() == arith::CmpIPredicate::slt ||
          cmpiOp.getPredicate() == arith::CmpIPredicate::ult) {
        getOpChain(cmpiOpUsers, cmpiOp);
        for (auto user : cmpiOpUsers) {
          Value mask;
          if (this->isUseMaskZero) {
            if (auto loadOp = dyn_cast<triton::xpu::GM2LMMaskOp>(user)) {
              mask = loadOp.getMask();
            }
            if (auto storeOp = dyn_cast<triton::xpu::LM2GMMaskOp>(user)) {
              mask = storeOp.getMask();
            }
            if (auto storeOp = dyn_cast<triton::xpu::SM2GMMaskOp>(user)) {
              mask = storeOp.getMask();
            }
          } else {
            if (auto loadOp = dyn_cast<triton::xpu::GM2LMOp>(user)) {
              mask = loadOp.getLen();
            }
            if (auto storeOp = dyn_cast<triton::xpu::LM2GMOp>(user)) {
              mask = storeOp.getLen();
            }
            if (auto storeOp = dyn_cast<triton::xpu::SM2GMOp>(user)) {
              mask = storeOp.getLen();
            }
          }
          if (mask) {
            // A raw predicate is the only exact representation for a
            // per-element store mask.  LM2GM/SM2GM lowering consumes a
            // suffix-length operand as one prefix length for the whole
            // per-core tile; converting a column predicate such as
            // `offs_d < padded_d` to `padded_d - offs_d` therefore changes
            // the store's lane mapping even when the predicate is true for
            // every launched lane.  Keep store masks in the i1 path, which
            // guards each destination lane in LoadStoreOpToLLVM.cpp.
            bool isRawStore =
                isa<triton::xpu::LM2GMOp, triton::xpu::SM2GMOp>(user);
            if (mask == cmpiOp.getResult() && !isRawStore) {
              // A short group mask must not guard the whole membership
              // lookup: all cores participate in the row reductions even
              // when the final output is as short as the group vector.
              if (auto load = dyn_cast<triton::xpu::GM2LMOp>(user)) {
                auto ty = dyn_cast<RankedTensorType>(mask.getType());
                if (ty && ty.getRank() == 1 && load.getOther() &&
                    ty.getDimSize(0) <= 32) {
                  bool feedsBits =
                      llvm::any_of(cmpiOpUsers, [&](Operation *op) {
                        return isa<arith::ShLIOp>(op) &&
                               op->hasAttr("triton_xpu.membership_bits") &&
                               isFindUserOp(load, op);
                      });
                  if (feedsBits &&
                      tailIfIsSafe(cmpiOp, cmpiOp->getBlock()->getTerminator()))
                    continue;
                }
              }
              if (lengthFoldIsSound(cmpiOp)) {
                cmpiOps.insert(cmpiOp);
                maskUsers.insert(user);
              }
            }
            if (auto andIOp =
                    dyn_cast<mlir::arith::AndIOp>(mask.getDefiningOp())) {
              if (isFindUserOp(cmpiOp, andIOp.getLhs().getDefiningOp())) {
                if (auto cmpiOpDef =
                        findDefOpBwd<triton::ExpandDimsOp>(andIOp.getLhs())) {
                  llvm::SmallVector<Value, 2> rowCondsScratch;
                  if (!isRawStore && lengthFoldIsSound(cmpiOp) &&
                      andFoldKeepsEveryConjunct(mask, cmpiOp,
                                                rowCondsScratch)) {
                    cmpiOps.insert(cmpiOp);
                    auto expandDimOp = cast<triton::ExpandDimsOp>(cmpiOpDef);
                    //  expand axis = 0 means inner dim
                    if (expandDimOp.getAxis() == 0) {
                      maskUsers.insert(user);
                    }
                  }
                }
              } else if (isFindUserOp(cmpiOp,
                                      andIOp.getRhs().getDefiningOp())) {
                if (auto cmpiOpDef =
                        findDefOpBwd<triton::ExpandDimsOp>(andIOp.getRhs())) {
                  llvm::SmallVector<Value, 2> rowCondsScratch;
                  if (!isRawStore && lengthFoldIsSound(cmpiOp) &&
                      andFoldKeepsEveryConjunct(mask, cmpiOp,
                                                rowCondsScratch)) {
                    cmpiOps.insert(cmpiOp);
                    auto expandDimOp = cast<triton::ExpandDimsOp>(cmpiOpDef);
                    //  expand axis = 0 means inner dim
                    if (expandDimOp.getAxis() == 0) {
                      maskUsers.insert(user);
                    }
                  }
                }
              }
            }
          }
        }
        if (!maskUsers.empty()) {
          maskUsersMap[cmpiOp] = maskUsers;
        }
      }
    });

    // Decide before Step 2 replaces the original predicates with lengths.
    // Keep both entries in maskUsersMap so both reads get their own length.
    if (!this->isUseMaskZero)
      cmpiOps.remove_if([&](Operation *op) {
        return canShareCurrentLaneGuard(cast<arith::CmpIOp>(op), maskUsersMap);
      });

    // Step 2 Replace the mask of LoadOp/StoreOp
    for (const auto &pair : maskUsersMap) {
      Value rhs;
      Value lhs;
      auto op = pair.first;
      auto users = pair.second;

      if (auto cmpiOp = dyn_cast<mlir::arith::CmpIOp>(op)) {
        rhs = cmpiOp.getRhs();
        lhs = cmpiOp.getLhs();
      } else {
        llvm_unreachable(
            "cmpiOp only is mlir::arith::CmpIOp/triton::gpu::CmpIOp");
      }

      OpBuilder builder(op);
      auto loc = op->getLoc();

      auto elemLenOp =
          builder.create<mlir::arith::SubIOp>(loc, rhs.getType(), rhs, lhs);

      // get maskValue from subIOp.rhs()
      if (rhs.getDefiningOp()) {
        if (auto rMaskConstOp =
                dyn_cast<arith::ConstantOp>(rhs.getDefiningOp())) {
          auto resTy = rMaskConstOp.getResult().getType();
          if (auto tensorType = mlir::dyn_cast<RankedTensorType>(resTy)) {
            if (auto denseAttr = mlir::dyn_cast<DenseElementsAttr>(
                    rMaskConstOp.getValue())) {
              auto values = denseAttr.getValues<mlir::APInt>();
              if (!values.empty()) {
                maskValue = values[0].getZExtValue();
              }
            }
          }
        }
      }

      for (auto user : users) {
        // Re-derive this access's row conjuncts. The mask operand still holds
        // the i1 predicate here; it is rewritten below.
        Value userMask =
            llvm::TypeSwitch<Operation *, Value>(user)
                .Case<XPU_MEMORY_OP>([](auto op) { return op.getLen(); })
                .Case<XPU_MEMORY_MASK_OP>([](auto op) { return op.getMask(); })
                .Default(Value());
        llvm::SmallVector<Value, 2> rowConds;
        if (!userMask || !andFoldKeepsEveryConjunct(
                             userMask, cast<arith::CmpIOp>(op), rowConds)) {
          // A conjunct this plan cannot express: keep the per-lane predicate
          // for this access instead of folding unsoundly.
          continue;
        }

        // Zero the length of every row a row predicate rejects. The folded
        // length is constant along the innermost dimension, so the row
        // predicate has to be a tensor of the same shape to select on it.
        // Build it right before the access: the predicate is defined after the
        // folded cmpi, in the tail Step 3 clones into its guard, so a select
        // placed before the cmpi would be left holding an erased value.
        //
        // A store's lm2gm has to stay the immediate successor of the
        // `triton_xpu.store` that fills its LM buffer -- TritonXPUAlloca
        // asserts exactly that -- so the select goes before that store
        // instead of between the two.
        Value len = elemLenOp.getResult();
        bool lengthIsSelectable = true;
        Operation *anchor = user;
        if (isa<triton::xpu::LM2GMOp, triton::xpu::LM2GMMaskOp>(user)) {
          Operation *prev = user->getPrevNode();
          if (prev && isa<triton::xpu::StoreOp>(prev))
            anchor = prev;
        }
        OpBuilder userBuilder(anchor);
        for (Value cond : rowConds) {
          auto condTy = dyn_cast<RankedTensorType>(cond.getType());
          auto lenTy = dyn_cast<RankedTensorType>(len.getType());
          if (!condTy || !lenTy || condTy.getShape() != lenTy.getShape() ||
              condTy.getEncoding() != lenTy.getEncoding()) {
            lengthIsSelectable = false;
            break;
          }
          Value zero = userBuilder.create<arith::ConstantOp>(
              loc, len.getType(), userBuilder.getZeroAttr(len.getType()));
          len = userBuilder.create<arith::SelectOp>(loc, cond, len, zero);
        }
        if (!lengthIsSelectable)
          continue;

        if (this->isUseMaskZero) {
          // The optional buffer follows len. Use the generated range so
          // insertion and replacement both maintain operand segment sizes.
          llvm::TypeSwitch<Operation *>(user)
              .Case<triton::xpu::GM2LMMaskOp, triton::xpu::LM2GMMaskOp,
                    triton::xpu::SM2GMMaskOp>(
                  [&](auto dma) { dma.getLenMutable().assign(len); });
        } else if (auto loadOp = dyn_cast<triton::xpu::GM2LMOp>(user)) {
          loadOp.setOperand(1, len);
        } else if (auto storeOp = dyn_cast<triton::xpu::LM2GMOp>(user)) {
          storeOp.setOperand(2, len);
        } else if (auto storeOp = dyn_cast<triton::xpu::SM2GMOp>(user)) {
          storeOp.setOperand(1, len);
        }
      }
    }

    if (!this->isUseMaskZero) {
      // Step 3. Create scf::IfOp to deal with tailing
      cmpiOps = mlir::topologicalSort(cmpiOps);
      llvm::SmallVector<Operation *> sortedCmpiOps;
      // Recorded before Step 2 rewrote the `len` operands, so that a cmpiOp
      // cloned into an earlier guard still knows whether its load had an
      // `other` fill.
      llvm::SmallVector<bool> sortedHasOtherFill;
      for (auto it = cmpiOps.begin(); it != cmpiOps.end(); ++it) {
        sortedCmpiOps.emplace_back(*it);
        sortedHasOtherFill.emplace_back(
            maskUsersDefineOtherFill(maskUsersMap.lookup(*it)));
      }
      llvm::SmallVector<llvm::SetVector<Operation *>> ifBlockTrees;
      for (int i = 0; i < sortedCmpiOps.size(); ++i) {
        Operation *op = sortedCmpiOps[i];
        OpBuilder builder(op);
        mlir::Block *block = op->getBlock();
        auto loc = builder.getUnknownLoc();
        // ops to be moved into ifblock and later earsed
        llvm::SetVector<Operation *> opsToMoveAndErase;
        // Get the ops that from current to the end of the block
        mlir::Operation *terminator = block->getTerminator();
        if (!tailIfIsBuildable(terminator)) {
          if (tailIsSafeUnguarded(op, terminator, sortedHasOtherFill[i]))
            continue;
          op->emitError(
              "cannot build a tail guard under this terminator, and the tail "
              "is not safe to run unguarded: it contains a store without its "
              "own mask or length");
          signalPassFailure();
          return;
        }
        auto it = op->getIterator();
        ++it;
        for (; &*it != terminator; ++it)
          opsToMoveAndErase.insert(&*it);
        bool wrapTerminator = false;
        llvm::SetVector<Operation *> opsToHoist;
        if (auto yieldOp = dyn_cast<scf::YieldOp>(terminator)) {
          if (!yieldOp.getResults().empty()) {
            if (isa<scf::WhileOp>(yieldOp->getParentOp())) {
              if (!collectWhileYieldSlice(yieldOp, opsToMoveAndErase,
                                          opsToHoist)) {
                if (tailIsSafeUnguarded(op, terminator, sortedHasOtherFill[i]))
                  continue;
                yieldOp.emitError(
                    "the scf.while after-region yield reads a guarded value, "
                    "and the tail is not safe to run unguarded");
                signalPassFailure();
                return;
              }
              opsToMoveAndErase.set_subtract(opsToHoist);
            } else {
              wrapTerminator = true;
              opsToMoveAndErase.insert(terminator);
            }
          }
        }
        auto sortedOpsToMoveAndErase = sortOpTreeBwd(opsToMoveAndErase);
        // Bail out instead of wrapping the tail only when the masked-off lanes
        // carry an `other` fill that a tailing unpredicated store has to write
        // out, that store addresses global memory per lane, and the tile covers
        // every core; otherwise keep the historical tile-skipping guard.
        if (!tailIfIsSafe(op, terminator) && sortedHasOtherFill[i] &&
            tailWritesTileLanes(op, terminator) &&
            tileCoversEveryCore(cast<arith::CmpIOp>(op)))
          continue;
        ifBlockTrees.emplace_back(sortedOpsToMoveAndErase);
        // Create scf::IfOp
        builder.setInsertionPoint(terminator);
        mlir::scf::IfOp newIfOp;
        if (auto cmpiOp = dyn_cast<mlir::arith::CmpIOp>(op)) {
          // The per-core tail guard skips every core whose lane-0 mask bit is
          // off. A value-only reduce instead needs those cores to run so their
          // `other`-filled lanes still reach the accumulation; widen the guard
          // to a constant true for that case only. argmax/argmin (index reduce)
          // and rank-2 masks are declined. See canWidenTailGuardToAllCores.
          Value cond;
          if (canWidenTailGuardToAllCores(sortedOpsToMoveAndErase.getArrayRef(),
                                          cmpiOp.getResult()))
            cond = builder.create<mlir::arith::ConstantOp>(
                loc, builder.getI1Type(),
                builder.getIntegerAttr(builder.getI1Type(), 1));
          else
            cond = builder.create<triton::xpu::ExtractOp>(
                loc, builder.getI1Type(), builder.getI32IntegerAttr(0),
                cmpiOp.getResult());
          if (wrapTerminator) {
            auto yieldOp = cast<scf::YieldOp>(terminator);
            newIfOp = builder.create<mlir::scf::IfOp>(
                loc, yieldOp.getResults().getType(), cond,
                /*withElseRegion=*/true);
          } else {
            newIfOp = builder.create<mlir::scf::IfOp>(loc, cond,
                                                      /*withElseRegion=*/false);
          }
          llvm::SmallVector<Operation *> opsToHoistInOrder;
          for (Operation *cur = op->getNextNode(); cur && cur != newIfOp;
               cur = cur->getNextNode()) {
            if (opsToHoist.contains(cur))
              opsToHoistInOrder.push_back(cur);
          }
          for (Operation *hoistedOp : opsToHoistInOrder)
            hoistedOp->moveBefore(newIfOp);
          builder.setInsertionPointToStart(newIfOp.thenBlock());
        } else {
          llvm_unreachable("cmpiOp only is mlir::arith::CmpIOp");
        }

        mlir::IRMapping mapping;
        for (int j = sortedOpsToMoveAndErase.size() - 1; j >= 0; --j) {
          auto bodyOp = sortedOpsToMoveAndErase[j];
          auto newBodyOp = builder.clone(*bodyOp, mapping); // Clone bodyOps
          if (auto reduceOp = dyn_cast<triton::xpu::ReduceOp>(bodyOp)) {
            auto newReduceOp = cast<triton::xpu::ReduceOp>(newBodyOp);
            ReduceOpHelper helper(reduceOp);
            ReduceOpHelper newHelper(newReduceOp);
            newHelper.setReduceId(helper.getReduceId());
            newHelper.setReduceNum(helper.getReduceNum());
          } else if (auto storeOp = dyn_cast<triton::xpu::StoreSMOp>(bodyOp)) {
            SMHelper helper(storeOp);
            SMHelper newHelper(newBodyOp);
            newHelper.setOffset(helper.getOffset());
          } else if (auto sm2gmOp = dyn_cast<triton::xpu::SM2GMOp>(bodyOp)) {
            SMHelper helper(sm2gmOp);
            SMHelper newHelper(newBodyOp);
            newHelper.setOffset(helper.getOffset());
          }
        }

        if (wrapTerminator) {
          auto yieldOp = cast<scf::YieldOp>(terminator);
          builder.setInsertionPointToStart(newIfOp.elseBlock());
          auto *parentOp = yieldOp->getParentOp();
          if (auto parentForOp = dyn_cast<scf::ForOp>(parentOp)) {
            if (!parentForOp.getRegionIterArgs().empty())
              builder.create<mlir::scf::YieldOp>(
                  loc, parentForOp.getRegionIterArgs());
            builder.setInsertionPointToEnd(parentForOp.getBody());
            builder.create<mlir::scf::YieldOp>(loc, newIfOp.getResults());
          } else if (auto parentIfOp = dyn_cast<scf::IfOp>(parentOp)) {
            auto elseYieldOp = parentIfOp.elseYield();
            builder.create<mlir::scf::YieldOp>(loc, elseYieldOp.getResults());
            builder.setInsertionPointToEnd(parentIfOp.getBody());
            builder.create<mlir::scf::YieldOp>(loc, newIfOp.getResults());
          }
        }

        // update next iteration of sortedCmpiOps
        for (int k = i + 1; k < sortedCmpiOps.size(); ++k) {
          auto mappedMaskVal =
              mapping.lookupOrDefault(sortedCmpiOps[k]->getResult(0));
          sortedCmpiOps[k] = mappedMaskVal.getDefiningOp();
        }
        // Erase Old Ops
        for (auto op : sortedOpsToMoveAndErase) {
          if (op->getParentOp() != nullptr) {
            op->erase();
          }
        }
      }
    }

    // Step 3. Block Read/Write Optimizations Degradation
    blockAccessOptDeGrad(m);
    estimateTransferStack(m);

    // Step 4. Add AtomicOp Simulation Conditon
    addAtomicSimulationCond(m);

    if (oneCoreActOnly)
      addOneCoreCalculationCond(m);
  }

private:
  int32_t maskValue = -1;
};

} // namespace xpu
} // namespace triton
} // namespace mlir
