// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#include "evas/Conversion/UnstructuredMemory/MaskedGather.h"
#include "evas/Dialect/Kernel/IR/Kernel.h"
#include "evas/Support/LoweringUtils.h"
#include "evas/Transform/Linalg/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "triton-shared/Dialect/TritonStructured/IR/TritonStructuredDialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton::evas {
#define GEN_PASS_DEF_LOWERBYTEBUFFERVIEWS
#define GEN_PASS_DEF_VERIFYEVASPOINTERBOUNDARY
#include "evas/Transform/Linalg/Passes.h.inc"

namespace {
struct ByteAddress {
  BlockArgument root;
  int64_t shift = 0;
};

// Only addresses derived from an explicit byte-buffer argument are eligible.
// Access extents are inferred from the gather offsets and mask.
static FailureOr<ByteAddress> parseByteAddress(Value pointer) {
  if (auto root = dyn_cast<BlockArgument>(pointer)) {
    auto ty = dyn_cast<triton::PointerType>(root.getType());
    if (ty && ty.getPointeeType().isInteger(8) &&
        isa<FunctionOpInterface>(root.getOwner()->getParentOp()))
      return ByteAddress{root, 0};
    return failure();
  }
  auto cast = pointer.getDefiningOp<triton::IntToPtrOp>();
  if (!cast)
    return failure();
  Value address = cast.getSrc();
  int64_t shift = 0;
  while (auto add = address.getDefiningOp<arith::AddIOp>()) {
    auto constant = getConstantIntValue(add.getRhs());
    Value next = add.getLhs();
    if (!constant) {
      constant = getConstantIntValue(add.getLhs());
      next = add.getRhs();
    }
    int64_t sum;
    if (!constant || llvm::AddOverflow(shift, *constant, sum))
      return failure();
    shift = sum;
    address = next;
  }
  auto toInt = address.getDefiningOp<triton::PtrToIntOp>();
  if (!toInt || !toInt.getType().isInteger(64))
    return failure();
  auto parsed = parseByteAddress(toInt.getSrc());
  if (failed(parsed) || llvm::AddOverflow(parsed->shift, shift, parsed->shift))
    return failure();
  return *parsed;
}

// The first version deliberately excludes stores and pointer escapes. Offset
// computations need not be traversed: only values carrying the base address do.
static bool hasOnlyGatherUses(Value value,
                              llvm::SmallPtrSetImpl<Operation *> &seen) {
  for (auto &use : value.getUses()) {
    Operation *user = use.getOwner();
    if (!seen.insert(user).second)
      continue;
    if (auto gather = dyn_cast<tts::GatherOp>(user)) {
      if (gather.getPtr() != value)
        return false;
      continue;
    }
    if (isa<triton::PtrToIntOp, triton::IntToPtrOp, arith::AddIOp>(user)) {
      if (!hasOnlyGatherUses(user->getResult(0), seen))
        return false;
      continue;
    }
    return false;
  }
  return true;
}

struct GatherPlan {
  tts::GatherOp op;
  ByteAddress address;
  int64_t elementBytes;
};

// Infer an access envelope from the same SSA values used by the address and
// its mask. This is not allocation-size inference. In particular, a gather's
// result shape is never used as the size of its source buffer.
class GatherAccessRange {
  struct Range {
    Value lower;
    Value upper;
  };
  IRRewriter &rewriter;
  Location loc;
  DenseMap<Value, Range> constraints;
  DenseMap<Value, Range> cache;
  llvm::SmallDenseSet<Value, 16> trueMasks;

  Value constant(int64_t n) {
    return rewriter.create<arith::ConstantIndexOp>(loc, n);
  }
  template <typename Op> Value binary(Value a, Value b) {
    if (!a || !b)
      return {};
    return rewriter.createOrFold<Op>(loc, a, b);
  }
  Value min(Value a, Value b) { return binary<arith::MinSIOp>(a, b); }
  Value max(Value a, Value b) { return binary<arith::MaxSIOp>(a, b); }
  Value add(Value a, Value b) { return binary<arith::AddIOp>(a, b); }
  Value sub(Value a, Value b) { return binary<arith::SubIOp>(a, b); }
  Value mul(Value a, Value b) { return binary<arith::MulIOp>(a, b); }

  // These operations preserve values, although they may reshape/replicate
  // lanes. Strip only signed widening casts, never narrowing/unsigned casts.
  static Value origin(Value value) {
    while (Operation *op = value.getDefiningOp()) {
      bool transparent =
          isa<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp,
              triton::TransOp, triton::ReshapeOp, tensor::ExpandShapeOp,
              tensor::CollapseShapeOp, linalg::BroadcastOp, linalg::TransposeOp,
              linalg::FillOp>(op);
      if (isa<kernel::CastOp, arith::ExtSIOp>(op)) {
        auto from =
            dyn_cast<IntegerType>(getElementTypeOrSelf(op->getOperand(0)));
        auto to = dyn_cast<IntegerType>(getElementTypeOrSelf(value));
        transparent = from && to && from.getWidth() > 1 &&
                      from.getWidth() <= to.getWidth();
      }
      if (isa<UnrealizedConversionCastOp>(op) && op->getNumOperands() == 1) {
        auto from = getElementTypeOrSelf(op->getOperand(0));
        auto to = getElementTypeOrSelf(value);
        transparent = from == to || (from.isInteger(1) && to.isInteger(8)) ||
                      (from.isInteger(8) && to.isInteger(1));
      }
      if (!transparent)
        break;
      value = op->getOperand(0);
    }
    return value;
  }
  Value scalar(Value value) {
    value = origin(value);
    if (auto c = value.getDefiningOp<arith::ConstantOp>())
      if (auto dense = dyn_cast<DenseIntElementsAttr>(c.getValue());
          dense && dense.isSplat() &&
          dense.getElementType().getIntOrFloatBitWidth() <= 64)
        return constant(dense.getSplatValue<APInt>().getSExtValue());
    if (!value.getType().isIntOrIndex())
      return {};
    if (value.getType().isIndex())
      return value;
    return rewriter.createOrFold<arith::IndexCastOp>(
        loc, rewriter.getIndexType(), value);
  }
  void constrain(Value value, Value lower, Value upper) {
    auto &r = constraints[origin(value)];
    if (lower)
      r.lower = r.lower ? max(r.lower, lower) : lower;
    if (upper)
      r.upper = r.upper ? min(r.upper, upper) : upper;
  }
  void collectMask(Value mask) {
    if (!mask)
      return;
    mask = origin(mask);
    if (!trueMasks.insert(mask).second)
      return;
    Operation *op = mask.getDefiningOp();
    if (!op)
      return;
    StringRef name = op->getName().getStringRef();
    if (isa<kernel::BitwiseAndOp, arith::AndIOp>(op) ||
        name == "kernel.logical_and") {
      collectMask(op->getOperand(0));
      collectMask(op->getOperand(1));
      return;
    }
    bool less = isa<kernel::LessOp, kernel::LessEqualOp>(op);
    bool strict = isa<kernel::LessOp>(op) || name == "kernel.greater";
    if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      auto predicate = cmp.getPredicate();
      if (predicate != arith::CmpIPredicate::slt &&
          predicate != arith::CmpIPredicate::sle &&
          predicate != arith::CmpIPredicate::sgt &&
          predicate != arith::CmpIPredicate::sge)
        return;
      less = predicate == arith::CmpIPredicate::slt ||
             predicate == arith::CmpIPredicate::sle;
      strict = predicate == arith::CmpIPredicate::slt ||
               predicate == arith::CmpIPredicate::sgt;
    } else if (!less && name != "kernel.greater" &&
               name != "kernel.greater_equal") {
      return;
    }
    Value lhs = op->getOperand(0), rhs = op->getOperand(1);
    Value a = scalar(lhs), b = scalar(rhs);
    Value one = constant(strict ? 1 : 0);
    if (b) {
      if (less)
        constrain(lhs, {}, sub(b, one));
      else
        constrain(lhs, add(b, one), {});
    }
    if (a) {
      if (less)
        constrain(rhs, add(a, one), {});
      else
        constrain(rhs, {}, sub(a, one));
    }
  }
  Range product(Range a, Range b) {
    // Constant multiplication also preserves one-sided bounds.
    if (b.lower && b.lower == b.upper) {
      auto c = getConstantIntValue(b.lower);
      if (c && *c >= 0)
        return {mul(a.lower, b.lower), mul(a.upper, b.upper)};
      if (c)
        return {mul(a.upper, b.lower), mul(a.lower, b.upper)};
    }
    if (!a.lower || !a.upper || !b.lower || !b.upper)
      return {};
    Value ll = mul(a.lower, b.lower), lu = mul(a.lower, b.upper);
    Value ul = mul(a.upper, b.lower), uu = mul(a.upper, b.upper);
    return {min(min(ll, lu), min(ul, uu)), max(max(ll, lu), max(ul, uu))};
  }
  Range infer(Value value) {
    value = origin(value);
    auto found = cache.find(value);
    if (found != cache.end())
      return found->second;
    // Break cycles through unsupported region-carried values.
    cache[value] = {};
    Range r = inferOperation(value);
    if (auto it = constraints.find(value); it != constraints.end()) {
      if (it->second.lower)
        r.lower = r.lower ? max(r.lower, it->second.lower) : it->second.lower;
      if (it->second.upper)
        r.upper = r.upper ? min(r.upper, it->second.upper) : it->second.upper;
    }
    cache[value] = r;
    return r;
  }
  Range inferOperation(Value value) {
    if (Value s = scalar(value))
      return {s, s};
    Operation *op = value.getDefiningOp();
    if (!op)
      return {};
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      if (auto dense = dyn_cast<DenseIntElementsAttr>(c.getValue())) {
        if (dense.empty())
          return {};
        int64_t lo = INT64_MAX, hi = INT64_MIN;
        for (APInt n : dense.getValues<APInt>()) {
          if (n.getBitWidth() > 64)
            return {};
          lo = std::min(lo, n.getSExtValue());
          hi = std::max(hi, n.getSExtValue());
        }
        return {constant(lo), constant(hi)};
      }
    }
    // Byte views are lowered before compute conversion, while tl.where is
    // still arith.select. Follow the enabled arm when the gather's mask
    // proves its condition; otherwise both arms must supply a bound.
    if (isa<kernel::WhereOp, arith::SelectOp>(op)) {
      if (trueMasks.contains(origin(op->getOperand(0))))
        return infer(op->getOperand(1));
      Range a = infer(op->getOperand(1)), b = infer(op->getOperand(2));
      return {min(a.lower, b.lower), max(a.upper, b.upper)};
    }
    if (auto range = dyn_cast<triton::MakeRangeOp>(op))
      return {constant(range.getStart()), constant(range.getEnd() - 1)};
    if (isa<kernel::RangeOp>(op)) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      Value start = scalar(op->getOperand(0));
      Value step = scalar(op->getOperand(1));
      if (!type || type.getRank() != 1 || !type.hasStaticShape() || !start ||
          !step)
        return {};
      Value end = add(start, mul(step, constant(type.getNumElements() - 1)));
      return {min(start, end), max(start, end)};
    }
    if (op->getNumOperands() < 2)
      return {};
    Value lhs = op->getOperand(0), rhs = op->getOperand(1);
    // Recover a truncating remainder expressed as x - (x / d) * d.
    // This correlation matters: independent intervals would lose the page
    // offset bound. Only a positive constant divisor is supported here.
    if (isa<linalg::SubOp, arith::SubIOp>(op)) {
      auto *multiply = origin(rhs).getDefiningOp();
      if (multiply && isa<linalg::MulOp, arith::MulIOp>(multiply)) {
        for (unsigned i = 0; i < 2; ++i) {
          auto *divide = origin(multiply->getOperand(i)).getDefiningOp();
          Value divisor = origin(multiply->getOperand(1 - i));
          if (!divide || !isa<kernel::TruncdivOp, arith::DivSIOp>(divide) ||
              origin(divide->getOperand(0)) != origin(lhs) ||
              origin(divide->getOperand(1)) != divisor)
            continue;
          Value d = scalar(divisor);
          auto n = d ? getConstantIntValue(d) : std::nullopt;
          if (n && *n > 0) {
            Range x = infer(lhs);
            auto lo = x.lower ? getConstantIntValue(x.lower) : std::nullopt;
            return {constant(lo && *lo >= 0 ? 0 : 1 - *n), constant(*n - 1)};
          }
        }
      }
    }
    if (!isa<linalg::AddOp, linalg::SubOp, linalg::MulOp, arith::AddIOp,
             arith::SubIOp, arith::MulIOp, arith::DivSIOp, kernel::TruncdivOp>(
            op))
      return {};
    Range a = infer(lhs), b = infer(rhs);
    if (isa<linalg::AddOp, arith::AddIOp>(op))
      return {add(a.lower, b.lower), add(a.upper, b.upper)};
    if (isa<linalg::SubOp, arith::SubIOp>(op))
      return {sub(a.lower, b.upper), sub(a.upper, b.lower)};
    if (isa<linalg::MulOp, arith::MulIOp>(op))
      return product(a, b);
    if (b.lower && b.lower == b.upper) {
      auto divisor = getConstantIntValue(b.lower);
      if (divisor && *divisor > 0)
        return {binary<arith::DivSIOp>(a.lower, b.lower),
                binary<arith::DivSIOp>(a.upper, b.upper)};
    }
    return {};
  }

public:
  GatherAccessRange(IRRewriter &rewriter, tts::GatherOp gather)
      : rewriter(rewriter), loc(gather.getLoc()) {
    collectMask(gather.getMask());
  }
  FailureOr<Value> byteLength(const GatherPlan &plan) {
    auto gather = plan.op;
    Range offsets = infer(gather.getOffset());
    if (!offsets.upper)
      return failure();
    // This is a view envelope, not proof of an allocation's capacity. Masked
    // lanes are redirected to an enabled index; all-false masks skip the read.
    Value count = add(max(offsets.upper, constant(0)), constant(1));
    return add(mul(count, constant(plan.elementBytes)),
               constant(plan.address.shift));
  }
};

static LogicalResult lowerGather(const GatherPlan &plan, Value byteLength,
                                 IRRewriter &rewriter,
                                 MaskedGatherMaskCache &maskCache) {
  auto op = plan.op;
  auto loc = op.getLoc();
  auto resultType = cast<RankedTensorType>(op.getType());
  Type elem = resultType.getElementType();
  rewriter.setInsertionPoint(op);
  if (resultType.getNumElements() == 0) {
    // Zero-element gathers have no active lanes and cannot run argmax/take;
    // return a filled empty tensor directly.
    Value other = op.getOther();
    if (!other)
      other =
          rewriter.create<arith::ConstantOp>(loc, rewriter.getZeroAttr(elem));
    rewriter.replaceOp(op,
                       createFilledTensor(rewriter, loc, resultType, other));
    return success();
  }
  // Bind the inferred access envelope to the original base. No allocation
  // capacity query or additional function argument is needed.
  auto raw = rewriter.create<UnrealizedConversionCastOp>(
      loc, TypeRange{UnrankedMemRefType::get(rewriter.getI8Type(), 0)},
      ValueRange{plan.address.root});
  Value length = byteLength;
  Value bytes = rewriter.create<memref::ReinterpretCastOp>(
      loc, MemRefType::get({ShapedType::kDynamic}, rewriter.getI8Type()),
      raw.getResult(0), rewriter.getIndexAttr(0),
      ArrayRef<OpFoldResult>{length},
      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)});
  Value input = bytes;
  if (!elem.isInteger(8)) {
    Value shift =
        rewriter.create<arith::ConstantIndexOp>(loc, plan.address.shift);
    Value remaining = rewriter.create<arith::SubIOp>(loc, length, shift);
    Value width =
        rewriter.create<arith::ConstantIndexOp>(loc, plan.elementBytes);
    // The inferred extent includes the byte shift and at least one element.
    Value elements = rewriter.create<arith::DivSIOp>(loc, remaining, width);
    input = rewriter.create<memref::ViewOp>(
        loc, MemRefType::get({ShapedType::kDynamic}, elem), bytes, shift,
        ValueRange{elements});
  }

  Value offsets = flattenTensor(rewriter, loc, op.getOffset());
  Value mask;
  Value anyActive;
  if (op.getMask()) {
    mask = flattenTensor(rewriter, loc, op.getMask());
    auto maskPlan =
        prepareMaskedGather(rewriter, loc, offsets, mask, &maskCache);
    anyActive = maskPlan.anyActive;
    offsets = maskPlan.safeIndices;
  }
  auto offsetType = cast<RankedTensorType>(offsets.getType());
  auto indices = rewriter.create<bufferization::ToBufferOp>(
      loc, MemRefType::get(offsetType.getShape(), offsetType.getElementType()),
      offsets, /*read_only=*/true);
  auto outputType = MemRefType::get({resultType.getNumElements()}, elem);
  auto flatType = RankedTensorType::get({resultType.getNumElements()}, elem);
  auto output = rewriter.create<memref::AllocOp>(loc, outputType);
  auto tmp = rewriter.create<memref::AllocOp>(
      loc, MemRefType::get(offsetType.getShape(), offsetType.getElementType()));
  if (mask) {
    Value other = op.getOther();
    if (!other)
      other =
          rewriter.create<arith::ConstantOp>(loc, rewriter.getZeroAttr(elem));
    auto branch = rewriter.create<scf::IfOp>(loc, anyActive, true);
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&branch.getThenRegion().front());
    // Write take into a branch-local `rawOutput` before masking into `output`
    // so bufferization sees no in-place read/write alias on `output`, while the
    // all-false `else` branch fills `output` directly without running `where`.
    auto rawOutput = rewriter.create<memref::AllocOp>(loc, outputType);
    rewriter.create<kernel::TakeOp>(loc, TypeRange{}, input, indices, rawOutput,
                                    tmp, /*dimension=*/0);
    Value loaded = rewriter.create<bufferization::ToTensorOp>(
        loc, flatType, rawOutput, /*restrict=*/true, /*writable=*/true);
    Value filled = createFilledTensor(rewriter, loc, flatType, other);
    Value selected = createKernelWhere(rewriter, loc, mask, loaded, filled);
    rewriter.create<bufferization::MaterializeInDestinationOp>(
        loc, TypeRange{}, selected, output, false, true);
    rewriter.setInsertionPointToStart(&branch.getElseRegion().front());
    rewriter.create<linalg::FillOp>(loc, ValueRange{other}, ValueRange{output});
  } else {
    rewriter.create<kernel::TakeOp>(loc, TypeRange{}, input, indices, output,
                                    tmp, /*dimension=*/0);
  }
  // Only the fresh gather result crosses into tensor semantics. Keep the KV
  // sources in memref form instead of creating separate restrict tensors.
  Value tensor = rewriter.create<bufferization::ToTensorOp>(
      loc, flatType, output, /*restrict=*/true, /*writable=*/true);
  tensor = restoreTensorShape(rewriter, loc, tensor, resultType);
  rewriter.replaceOp(op, tensor);
  return success();
}

struct LowerByteBufferViewsPass
    : impl::LowerByteBufferViewsBase<LowerByteBufferViewsPass> {
  void runOnOperation() override {
    SmallVector<GatherPlan> plans;
    bool invalid = false;
    llvm::SmallDenseSet<Value, 4> activeRoots;
    getOperation().walk([&](tts::GatherOp op) {
      if (!op.getPtr().getDefiningOp<triton::IntToPtrOp>())
        return;
      auto address = parseByteAddress(op.getPtr());
      if (succeeded(address))
        activeRoots.insert(address->root);
    });
    for (Value value : activeRoots) {
      auto root = cast<BlockArgument>(value);
      llvm::SmallPtrSet<Operation *, 16> seen;
      if (!hasOnlyGatherUses(root, seen)) {
        root.getOwner()->getParentOp()->emitError(
            "byte-buffer views require only read-only gather uses");
        invalid = true;
      }
    }
    getOperation().walk([&](tts::GatherOp op) {
      auto address = parseByteAddress(op.getPtr());
      if (failed(address)) {
        if (op.getPtr().getDefiningOp<triton::IntToPtrOp>()) {
          op.emitError("byte-buffer view requires a known i8 argument and "
                       "constant byte shift");
          invalid = true;
        }
        return;
      }
      if (!activeRoots.contains(address->root))
        return;
      auto ty = dyn_cast<RankedTensorType>(op.getType());
      auto offsets = dyn_cast<RankedTensorType>(op.getOffset().getType());
      if (!ty || !offsets || !ty.hasStaticShape() ||
          !offsets.hasStaticShape() || ty.getRank() < 1 ||
          ty.getShape() != offsets.getShape() ||
          (!offsets.getElementType().isInteger(32) &&
           !offsets.getElementType().isInteger(64))) {
        op.emitError("byte-buffer gather requires static ranked results and "
                     "matching offsets");
        invalid = true;
        return;
      }
      if (op.getMask()) {
        auto maskType = dyn_cast<RankedTensorType>(op.getMask().getType());
        if (!maskType || maskType.getShape() != ty.getShape() ||
            !maskType.getElementType().isInteger(1)) {
          op.emitError("byte-buffer gather requires a matching boolean mask");
          invalid = true;
          return;
        }
      }
      Type elem = ty.getElementType();
      if (op.getOther() && op.getOther().getType() != elem) {
        op.emitError("byte-buffer gather requires a scalar default value");
        invalid = true;
        return;
      }
      int64_t size = elem.isInteger(8)                      ? 1
                     : (elem.isF16() || elem.isBF16())      ? 2
                     : (elem.isF32() || elem.isInteger(32)) ? 4
                                                            : 0;
      auto func =
          cast<FunctionOpInterface>(address->root.getOwner()->getParentOp());
      auto alignment = func.getArgAttrOfType<IntegerAttr>(
          address->root.getArgNumber(), "tt.divisibility");
      int64_t shift = address->shift;
      if (!size || shift < 0 || shift % size ||
          (elem.isInteger(8) && shift != 0) ||
          (size > 1 && (!alignment || alignment.getInt() <= 0 ||
                        alignment.getInt() % size))) {
        op.emitError("byte-buffer view requires a supported element type and "
                     "aligned nonnegative byte shift");
        invalid = true;
        return;
      }
      plans.push_back({op, *address, size});
    });
    if (invalid)
      return signalPassFailure();
    if (plans.empty())
      return;

    IRRewriter rewriter(&getContext());
    MaskedGatherMaskCache maskCache;
    for (const auto &plan : plans) {
      rewriter.setInsertionPoint(plan.op);
      GatherAccessRange analysis(rewriter, plan.op);
      auto length = analysis.byteLength(plan);
      if (failed(length)) {
        plan.op->emitError(
            "cannot infer byte-buffer access extent from existing "
            "offsets and mask; no implicit length argument is added");
        return signalPassFailure();
      }
      if (failed(lowerGather(plan, *length, rewriter, maskCache)))
        return signalPassFailure();
    }
  }
};

static PassRegistration<LowerByteBufferViewsPass> lowerViews;

struct VerifyEvasPointerBoundaryPass
    : impl::VerifyEvasPointerBoundaryBase<VerifyEvasPointerBoundaryPass> {
  void runOnOperation() override {
    auto result = getOperation().walk([&](Operation *op) {
      StringRef dialect = op->getName().getDialectNamespace();
      if (dialect == "ptr" || dialect == "tptr") {
        op->emitError(
            "EvoFC does not support opaque pointers; lower this address "
            "operation explicitly");
        return WalkResult::interrupt();
      }
      if (dialect == "tt" || dialect == "tts" || dialect == "ttx") {
        op->emitError("EVAS FLIR lowering is incomplete; residual Triton/FLIR "
                      "operations cannot be passed to EvoFC");
        return WalkResult::interrupt();
      }
      bool hasPointerType = false;
      auto checkType = [&](Type type) {
        type.walk([&](Type nested) {
          StringRef ns = nested.getDialect().getNamespace();
          hasPointerType |= ns == "tt" || ns == "tptr" || ns == "ptr";
        });
      };
      for (Type type : op->getOperandTypes())
        checkType(type);
      for (Type type : op->getResultTypes())
        checkType(type);
      for (Region &region : op->getRegions())
        for (Block &block : region)
          for (Type type : block.getArgumentTypes())
            checkType(type);
      if (auto func = dyn_cast<FunctionOpInterface>(op)) {
        for (Type type : func.getArgumentTypes())
          checkType(type);
        for (Type type : func.getResultTypes())
          checkType(type);
      }
      if (hasPointerType) {
        op->emitError(
            "EVAS FLIR lowering is incomplete; residual pointer types "
            "cannot be passed to EvoFC");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};
static PassRegistration<VerifyEvasPointerBoundaryPass> verifyPointers;
} // namespace

std::unique_ptr<Pass> createLowerByteBufferViewsPass() {
  return std::make_unique<LowerByteBufferViewsPass>();
}
std::unique_ptr<Pass> createVerifyEvasPointerBoundaryPass() {
  return std::make_unique<VerifyEvasPointerBoundaryPass>();
}
} // namespace mlir::triton::evas
