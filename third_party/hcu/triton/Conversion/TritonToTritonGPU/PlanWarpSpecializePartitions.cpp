#include "PlanWarpSpecializePartitions.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/RegionUtils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>

namespace mlir::triton::gpu {
namespace {

// The private operand determines the independent output dimension. Do not
// partition K or clone an unrecognized effect into a second wave group.
static int addressSpace(Value v) {
  if (auto trans = v.getDefiningOp<TransOp>())
    v = trans.getSrc();
  auto load = v.getDefiningOp<LoadOp>();
  if (!load)
    return -1;
  auto ptr = dyn_cast<PointerType>(getElementTypeOrSelf(load.getPtr()));
  return ptr ? ptr.getAddressSpace() : -1;
}

// Prove a prefix bound on the store along the chosen axis. In particular
// a padded [256,N] store masked by arange(256) < 192 needs only 64 tail
// rows. A global boundary check or a check along another axis is insufficient.
static int64_t prefix(Value mask, unsigned axis, int64_t extent) {
  if (!mask)
    return extent;
  if (auto both = mask.getDefiningOp<arith::AndIOp>())
    return std::min(prefix(both.getLhs(), axis, extent),
                    prefix(both.getRhs(), axis, extent));
  if (auto broadcast = mask.getDefiningOp<BroadcastOp>()) {
    if (broadcast.getSrc().getType().getDimSize(axis) == extent)
      return prefix(broadcast.getSrc(), axis, extent);
  }
  if (auto expand = mask.getDefiningOp<ExpandDimsOp>()) {
    if (expand.getAxis() != axis)
      return prefix(expand.getSrc(), axis - (expand.getAxis() < axis), extent);
  }
  if (auto cmp = mask.getDefiningOp<arith::CmpIOp>()) {
    auto range = cmp.getLhs().getDefiningOp<MakeRangeOp>();
    auto c = cmp.getRhs().getDefiningOp<arith::ConstantOp>();
    if (range && range.getStart() == 0 && c &&
        cmp.getPredicate() == arith::CmpIPredicate::slt)
      if (auto dense = dyn_cast<DenseIntElementsAttr>(c.getValue());
          dense && dense.isSplat())
        return std::clamp<int64_t>(dense.getSplatValue<APInt>().getSExtValue(),
                                   0, extent);
  }
  return extent;
}

// Propagate a store slice backwards through TTIR, before layout assignment.
// Track uses, not just values: CSE can share one arange between M, N and K.
// A broadcast from a singleton dimension stops propagation along that axis.
struct Slice {
  Slice(unsigned axis, int64_t extent, int64_t offset, int64_t size)
      : axis(axis), extent(extent), offset(offset), size(size) {}

  unsigned axis;
  int64_t extent, offset, size;
  DenseMap<OpOperand *, unsigned> demand;
  bool foundDot = false;

  LogicalResult request(OpOperand &use, unsigned dim) {
    auto ty = dyn_cast<RankedTensorType>(use.get().getType());
    if (!ty)
      return success();
    if (dim >= ty.getRank() || ty.getEncoding() ||
        (ty.getDimSize(dim) != extent && ty.getDimSize(dim) != 1))
      return use.getOwner()->emitOpError("unsupported six-wave slice shape");
    if (ty.getDimSize(dim) == extent)
      demand[&use] = dim;
    return success();
  }

  RankedTensorType sliced(Value v, unsigned dim) {
    auto ty = cast<RankedTensorType>(v.getType());
    SmallVector<int64_t> shape(ty.getShape());
    shape[dim] = size;
    return ty.clone(shape);
  }

  LogicalResult rewrite(Operation *op, unsigned dim) {
    Value result = op->getResult(0);
    auto ty = sliced(result, dim);
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      auto dense = dyn_cast<DenseElementsAttr>(c.getValue());
      if (!dense || !dense.isSplat())
        return op->emitOpError("expected a splat in six-wave consumer");
      c.setValueAttr(dense.resizeSplat(ty));
    } else if (auto range = dyn_cast<MakeRangeOp>(op)) {
      int64_t start = range.getStartAttr().getInt() + offset;
      range.setStart(start);
      range.setEnd(start + size);
    } else if (auto dot = dyn_cast<DotOp>(op)) {
      if (dim != axis || addressSpace(dot.getOperand(dim)) != 1 ||
          addressSpace(dot.getOperand(1 - dim)) != 3)
        return op->emitOpError("inconsistent private operand in six-wave dot");
      foundDot = true;
      if (failed(request(op->getOpOperand(dim), dim)) ||
          failed(request(op->getOpOperand(2), dim)))
        return failure();
    } else if (auto expand = dyn_cast<ExpandDimsOp>(op)) {
      if (failed(request(op->getOpOperand(0), dim - (expand.getAxis() < dim))))
        return failure();
    } else if (auto trans = dyn_cast<TransOp>(op)) {
      if (failed(request(op->getOpOperand(0), trans.getOrder()[dim])))
        return failure();
    } else if (isa<BroadcastOp, SplatOp, AddPtrOp, LoadOp>(op) ||
               (isa<arith::ArithDialect>(op->getDialect()) &&
                op->hasTrait<OpTrait::Elementwise>())) {
      for (OpOperand &use : op->getOpOperands())
        if (failed(request(use, dim)))
          return failure();
    } else {
      return op->emitOpError("cannot safely slice this six-wave consumer");
    }
    result.setType(ty);
    return success();
  }

  LogicalResult visit(Block &block) {
    for (Operation &op : llvm::reverse(block)) {
      if (isa<StoreOp>(op)) {
        for (OpOperand &use : op.getOpOperands())
          if (failed(request(use, axis)))
            return failure();
        continue;
      }
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (loop.getNumResults() == 0)
          continue;
        if (loop.getNumResults() != 1)
          return loop.emitOpError("expected a single six-wave accumulator");
        Value result = loop.getResult(0);
        auto arg = loop.getRegionIterArgs().front();
        auto allSliced = [&](Value v) {
          return llvm::all_of(v.getUses(), [&](OpOperand &use) {
            auto it = demand.find(&use);
            return it != demand.end() && it->second == axis;
          });
        };
        auto *yield = loop.getBody()->getTerminator();
        if (result.use_empty() || !allSliced(result) ||
            failed(request(op.getOpOperand(3), axis)) ||
            failed(request(yield->getOpOperand(0), axis)) ||
            failed(visit(*loop.getBody())) || !allSliced(arg))
          return loop.emitOpError("cannot partition six-wave loop recurrence");
        result.setType(sliced(result, axis));
        arg.setType(result.getType());
        continue;
      }
      if (op.getNumResults() > 1)
        return op.emitOpError("cannot split a multi-result six-wave operand");
      if (op.getNumResults() == 0)
        continue;
      Value result = op.getResult(0);
      SmallVector<OpOperand *> uses;
      for (OpOperand &use : result.getUses())
        if (demand.count(&use))
          uses.push_back(&use);
      if (uses.empty()) {
        if (isa<DotOp>(op))
          return op.emitOpError("six-wave dot must feed the output store");
        continue;
      }
      unsigned dim = demand.lookup(uses.front());
      if (llvm::any_of(uses, [&](OpOperand *use) {
            return demand.lookup(use) != dim;
          }))
        return op.emitOpError("conflicting six-wave slice dimensions");
      Operation *target = &op;
      if (llvm::any_of(result.getUses(), [&](OpOperand &use) {
            return !demand.count(&use);
          })) {
        if (!isMemoryEffectFree(&op) || isa<DotOp>(op))
          return op.emitOpError("cannot duplicate a shared six-wave operand");
        // Place the clone after the original so the reverse walk skips it.
        OpBuilder b = OpBuilder::atBlockEnd(&block);
        b.setInsertionPointAfter(&op);
        target = b.clone(op);
        for (auto *use : uses)
          use->set(target->getResult(0));
      }
      if (failed(rewrite(target, dim)))
        return failure();
    }
    if (isa<scf::ForOp>(block.getParentOp()))
      return success();
    if (!foundDot)
      return block.getParentOp()->emitOpError("expected a six-wave dot consumer");
    return success();
  }
};

} // namespace

LogicalResult splitSixWaveConsumer(WarpSpecializeOp ws) {
  Region &body = ws.getDefaultRegion();
  if (!body.hasOneBlock() || ws.getPartitionRegions().size() != 1)
    return ws.emitOpError("six-wave consumer requires one producer partition");
  StoreOp store;
  DotOp dot;
  auto check = body.walk([&](Operation *op) {
    if (auto st = dyn_cast<StoreOp>(op)) {
      if (store || st->getBlock() != &body.front())
        return WalkResult::interrupt();
      store = st;
    } else if (auto d = dyn_cast<DotOp>(op)) {
      dot = d;
    } else if (auto load = dyn_cast<LoadOp>(op)) {
      if (load.getIsVolatile())
        return WalkResult::interrupt();
    } else if (!isa<scf::ForOp, LocalBarrierOp>(op) &&
               (op->getNumRegions() || !isMemoryEffectFree(op))) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (check.wasInterrupted() || !store || !dot)
    return ws.emitOpError("six-wave consumer requires a dot and one output store "
                          "without other side effects");
  auto out = dyn_cast<RankedTensorType>(store.getValue().getType());
  unsigned axis = addressSpace(dot.getA()) == 1 ? 0 : 1;
  if (!out || out.getRank() != 2 ||
      addressSpace(dot.getOperand(axis)) != 1 ||
      addressSpace(dot.getOperand(1 - axis)) != 3)
    return ws.emitOpError("expected one private and one LDS dot operand");
  int64_t extent = out.getDimSize(axis);
  // The main group owns the first half of the padded dimension. For a
  // 3 * 2^k logical tile this gives the exact 4:2 work ratio. When no
  // padding can be proven both halves must cover their complete ranges.
  int64_t half = extent / 2;
  int64_t live = prefix(store.getMask(), axis, extent);
  if (half < 16 || !llvm::isPowerOf2_64(extent) || live <= half)
    return ws.emitOpError("insufficient tile for six-wave consumer");
  int64_t tailSize = std::max<int64_t>(16, llvm::PowerOf2Ceil(live - half));

  // Materialize constants in each region. Other external values must be
  // explicit scalar or LDS captures in the isolated two-wave worker.
  SetVector<Value> external;
  getUsedValuesDefinedAbove(body, external);
  OpBuilder b = OpBuilder::atBlockBegin(&body.front());
  for (Value v : external) {
    if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
      replaceAllUsesInRegionWith(v, b.clone(*c)->getResult(0), body);
    } else if (isa<RankedTensorType>(v.getType())) {
      return ws.emitOpError("cannot partition an external tensor");
    } else if (!llvm::is_contained(ws.getExplicitCaptures(), v)) {
      ws->insertOperands(ws.getNumOperands(), v);
      for (Region *r : ws.getPartitionRegions())
        r->addArgument(v.getType(), v.getLoc());
    }
  }

  auto old = cast<WarpSpecializePartitionsOp>(
      ws.getPartitionOpHolder().front().front());
  OperationState state(old.getLoc(), old.getOperationName());
  state.addRegion();
  state.addRegion()->takeBody(*ws.getPartitionRegions().front());
  b.setInsertionPoint(old);
  b.create(state);
  old.erase();
  Region *tail = ws.getPartitionRegions().front();
  IRMapping mapping;
  body.cloneInto(tail, mapping);
  for (Value v : ws.getExplicitCaptures()) {
    auto arg = tail->addArgument(v.getType(), v.getLoc());
    replaceAllUsesInRegionWith(v, arg, *tail);
  }
  auto *yield = tail->front().getTerminator();
  b.setInsertionPoint(yield);
  WarpReturnOp::create(b, yield->getLoc());
  yield->erase();
  ws.setPartitionNumWarps({2, ws.getPartitionNumWarps().front()});
  if (auto regs = ws.getRequestedRegisters()) {
    if (regs->size() != 1)
      return ws.emitOpError("expected one producer register request");
    // Inherit the default consumer's liveness budget (PlanWaveTraffic).
    int32_t requests[] = {256, regs->front()};
    ws.setRequestedRegisters(ArrayRef<int32_t>(requests));
  }
  if (failed(Slice{axis, extent, 0, half}.visit(body.front())) ||
      failed(Slice{axis, extent, half, tailSize}.visit(tail->front())))
    return failure();
  return success();
}

} // namespace mlir::triton::gpu
