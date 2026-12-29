/*
 * Copyright 2026 FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/Gather.h"
#include "triton/Analysis/IntegerRelations.h"
#include "triton/Analysis/ValueBounds.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton {
using namespace gpu;

namespace {
static std::optional<uint32_t> getIndexConstant(Value v) {
  Attribute attr;
  if (!matchPattern(v, m_Constant(&attr)))
    return std::nullopt;
  auto dense = dyn_cast<DenseIntElementsAttr>(attr);
  if (!dense || !dense.isSplat())
    return std::nullopt;
  auto bits = dense.getSplatValue<APInt>();
  if (bits.getActiveBits() > 32)
    return std::nullopt;
  return bits.getZExtValue();
}

static bool isLaneRange(Value v) {
  auto range = v.getDefiningOp<MakeRangeOp>();
  return range && range.getStart() == 0;
}

// Collect the nonconstant and splat operands of a commutative operation.
// MLIR folds many constants to the right, but two SSA values have no such
// guarantee. Never exchange the operands of sub, div, rem or shifts.
static bool splitConstant(Operation *op, Value &arg, uint32_t &constant) {
  for (unsigned i : {1u, 0u}) {
    if (i == 0 && !op->hasTrait<OpTrait::IsCommutative>())
      break;
    if (auto value = getIndexConstant(op->getOperand(i))) {
      arg = op->getOperand(1 - i);
      constant = *value;
      return true;
    }
  }
  return false;
}

static bool isNonnegativeRange(Value value) {
  if (isLaneRange(value))
    return true;
  auto add = value.getDefiningOp<arith::AddIOp>();
  uint32_t delta;
  Value arg;
  if (!add || !splitConstant(add, arg, delta))
    return false;
  auto range = arg.getDefiningOp<MakeRangeOp>();
  return range && range.getStart() == 0 &&
         uint64_t(delta) + range.getEnd() - 1 <=
             std::numeric_limits<int32_t>::max();
}

// Keep a bit mask for bitwise operations and an upper bound for carries.
// A bound of 6, for example, does not prove that bit zero is clear.
struct Offset {
  uint32_t mask;
  uint32_t limit;
};

static Offset boundedBy(uint32_t limit) {
  return {uint32_t(llvm::PowerOf2Ceil(uint64_t(limit) + 1) - 1), limit};
}

static std::optional<Offset> offsetBound(Value value, bool staticSlot) {
  if (auto c = getIndexConstant(value))
    return Offset{*c, *c};
  Operation *op = value.getDefiningOp();
  Value arg;
  uint32_t bits;
  if (op && isa<arith::AndIOp, arith::RemUIOp, arith::RemSIOp>(op) &&
      splitConstant(op, arg, bits)) {
    if (!isa<arith::AndIOp>(op)) {
      // The identity x - (x % n) == x & -n needs a power of two.
      // A stand-alone offset only needs a positive divisor and unsigned
      // semantics, or a proven non-negative dividend.
      if (!bits || (staticSlot && !llvm::isPowerOf2_32(bits)))
        return std::nullopt;
      if (isa<arith::RemSIOp>(op) && !isNonnegativeRange(arg)) {
        auto range = getElementRange(arg);
        if (staticSlot || !range || range->smin().isNegative())
          return std::nullopt;
      }
      if (!staticSlot)
        return boundedBy(bits - 1);
      --bits;
    }
    if (staticSlot) {
      while (auto mask = arg.getDefiningOp<arith::AndIOp>()) {
        uint32_t ignored;
        if (!splitConstant(mask, arg, ignored))
          return std::nullopt;
      }
      if (!isNonnegativeRange(arg))
        return std::nullopt;
    }
    return Offset{bits, bits};
  }
  if (!staticSlot)
    if (auto range = getElementRange(value))
      return boundedBy(range->umax().getZExtValue());
  return std::nullopt;
}

// Return the bits retained from the original coordinate.
static std::optional<uint32_t> rangeMask(Value base) {
  if (isLaneRange(base))
    return ~0u;
  Value arg;
  uint32_t c;
  if (auto group = base.getDefiningOp<arith::AndIOp>()) {
    if (splitConstant(group, arg, c) && isLaneRange(arg))
      return c;
  } else if (auto sub = base.getDefiningOp<arith::SubIOp>()) {
    auto *part = sub.getRhs().getDefiningOp();
    // x - (x & m) == x & ~m, even for nonconsecutive masks.
    if (part && isa<arith::AndIOp, arith::RemSIOp, arith::RemUIOp>(part) &&
        isLaneRange(sub.getLhs()) && splitConstant(part, arg, c) &&
        arg == sub.getLhs())
      if (auto bits = offsetBound(sub.getRhs(), true))
        return ~bits->mask;
  } else if (auto mul = base.getDefiningOp<arith::MulIOp>()) {
    if (!splitConstant(mul, arg, c) || !llvm::isPowerOf2_32(c))
      return std::nullopt;
    auto *div = arg.getDefiningOp();
    if (div && isa<arith::DivSIOp, arith::DivUIOp>(div) &&
        isLaneRange(div->getOperand(0)) &&
        getIndexConstant(div->getOperand(1)) == c)
      return ~(c - 1);
  } else if (auto shl = base.getDefiningOp<arith::ShLIOp>()) {
    auto shift = getIndexConstant(shl.getRhs());
    auto *shr = shl.getLhs().getDefiningOp();
    if (shift && *shift < 32 && shr &&
        isa<arith::ShRUIOp, arith::ShRSIOp>(shr) &&
        isLaneRange(shr->getOperand(0)) &&
        getIndexConstant(shr->getOperand(1)) == shift)
      return ~0u << *shift;
  }
  return std::nullopt;
}

// Prove that every result has the high bits of the input coordinate.
// Try both orders for commutative operations. Track partial sums so we
// reject a carry into the warp coordinate regardless of operand order.
struct WarpOffsets {
  WarpOffsets(unsigned width, unsigned size)
      : warpMask(width - 1), ownerBits((size - 1) & ~warpMask) {}
  unsigned warpMask, ownerBits;
  // Bits above the logical range are already zero; an equivalent mask
  // need only preserve the bits actually selecting the owning warp.
  bool keepsOwner(unsigned mask) const {
    return (mask & ownerBits) == ownerBits;
  }
  bool staticSlot = false;
  DenseMap<Value, std::optional<Offset>> cache;

  unsigned depth = 0;
  std::optional<Offset> get(Value value) {
    if (auto it = cache.find(value); it != cache.end())
      return it->second;
    if (depth >= 128)
      return std::nullopt;
    ++depth;
    auto result = infer(value);
    --depth;
    cache.try_emplace(value, result);
    return result;
  }

  std::optional<Offset> infer(Value value) {
    if (auto bits = rangeMask(value); bits && keepsOwner(*bits))
      return Offset{*bits & warpMask, *bits & warpMask};
    if (auto mask = value.getDefiningOp<arith::AndIOp>()) {
      Value arg;
      uint32_t bits;
      if (splitConstant(mask, arg, bits) && keepsOwner(bits))
        if (auto known = get(arg))
          return Offset{known->mask & bits,
                        std::min(known->limit, bits & warpMask)};
    }
    if (!staticSlot) {
      if (auto edge = getForwardedValue(value))
        return get(edge->source);
      if (auto loop = getLoopValues(value)) {
        if (value != loop->argument)
          return get(loop->argument);
        auto entry = get(loop->initial);
        if (!entry)
          return std::nullopt;
        // The step may assume the same owner, but no particular lane. Do
        // not leak speculative facts into the enclosing proof on failure.
        WarpOffsets step = *this;
        step.cache[loop->argument] = Offset{warpMask, warpMask};
        if (auto next = step.get(loop->update))
          return Offset{entry->mask | next->mask,
                        std::max(entry->limit, next->limit)};
        return std::nullopt;
      }
    }
    if (auto choice = getConditionalValues(value); choice && !staticSlot) {
      auto x = get(choice->onTrue), y = get(choice->onFalse);
      if (x && y)
        return Offset{x->mask | y->mask, std::max(x->limit, y->limit)};
    }
    auto *op = value.getDefiningOp();
    if (!op || !isa<arith::AddIOp, arith::OrIOp, arith::XOrIOp>(op))
      return std::nullopt;
    for (unsigned i : {0u, 1u}) {
      auto base = get(op->getOperand(i));
      if (!base)
        continue;
      auto offset = offsetBound(op->getOperand(1 - i), staticSlot);
      if (!offset || offset->limit > warpMask)
        continue;
      if (isa<arith::AddIOp>(op)) {
        if (offset->limit <= warpMask - base->limit)
          return boundedBy(base->limit + offset->limit);
      } else {
        uint32_t bits = base->mask | offset->mask;
        return Offset{bits, bits};
      }
    }
    return std::nullopt;
  }
};

// At one position within a warp the low coordinate bits are known. Leave
// all varying warp bits unknown. Propagate through integer arithmetic
// without rearranging signed comparisons or assuming that an add cannot
// wrap. This treats e.g. (lane + d < width) and (lane < width - d) alike.
struct LaneFacts {
  using Bits = llvm::KnownBits;
  LaneFacts(unsigned lane, unsigned width) : lane(lane), width(width) {}
  unsigned lane, width;
  DenseMap<Value, Bits> cache;

  unsigned depth = 0;
  unsigned predicates = 0;
  Bits get(Value value) {
    if (auto it = cache.find(value); it != cache.end())
      return it->second;
    if (depth >= 128)
      return Bits(cast<IntegerType>(getElementTypeOrSelf(value)).getWidth());
    ++depth;
    auto result = infer(value);
    --depth;
    cache.try_emplace(value, result);
    return result;
  }

  Bits infer(Value v) {
    auto bits = cast<IntegerType>(getElementTypeOrSelf(v)).getWidth();
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)))
      return Bits::makeConstant(c);
    if (auto r = v.getDefiningOp<MakeRangeOp>(); r && r.getStart() == 0) {
      uint64_t top = llvm::PowerOf2Ceil(uint64_t(r.getEnd())) - 1;
      Bits coordinate(bits);
      coordinate.One = APInt(bits, lane);
      coordinate.Zero = ~APInt(bits, lane | (top & ~uint64_t(width - 1)));
      return coordinate;
    }
    if (auto cast = v.getDefiningOp<ConvertLayoutOp>())
      return get(cast.getSrc());
    if (auto ext = v.getDefiningOp<arith::ExtUIOp>())
      return get(ext.getIn()).zext(bits);
    if (auto ext = v.getDefiningOp<arith::ExtSIOp>())
      return get(ext.getIn()).sext(bits);
    if (auto trunc = v.getDefiningOp<arith::TruncIOp>())
      return get(trunc.getIn()).trunc(bits);

    auto *op = v.getDefiningOp();
    if (!op || !isa<arith::ArithDialect>(op->getDialect()) ||
        op->getNumOperands() != 2 ||
        op->getOperand(0).getType() != v.getType() ||
        op->getOperand(1).getType() != v.getType())
      return Bits(bits);
    auto lhs = get(op->getOperand(0)), rhs = get(op->getOperand(1));
    if (isa<arith::AndIOp>(op))
      return lhs & rhs;
    if (isa<arith::OrIOp>(op))
      return lhs | rhs;
    if (isa<arith::XOrIOp>(op))
      return lhs ^ rhs;
    if (isa<arith::AddIOp>(op))
      return Bits::add(lhs, rhs);
    if (isa<arith::SubIOp>(op))
      return Bits::sub(lhs, rhs);
    if (isa<arith::MulIOp>(op))
      return Bits::mul(lhs, rhs);
    if (isa<arith::ShLIOp>(op) && rhs.getMaxValue().ult(bits))
      return Bits::shl(lhs, rhs);
    if (isa<arith::RemUIOp>(op) && rhs.isNonZero())
      return Bits::urem(lhs, rhs);
    if (isa<arith::RemSIOp>(op) && rhs.isNonZero())
      return Bits::srem(lhs, rhs);
    return Bits(bits);
  }

  std::optional<bool> compare(arith::CmpIOp cmp) {
    using P = arith::CmpIPredicate;
    if (!isa<IntegerType>(getElementTypeOrSelf(cmp.getLhs())))
      return std::nullopt;
    auto x = get(cmp.getLhs()), y = get(cmp.getRhs());
    switch (cmp.getPredicate()) {
    case P::eq:
      return Bits::eq(x, y);
    case P::ne:
      return Bits::ne(x, y);
    case P::slt:
      return Bits::slt(x, y);
    case P::sle:
      return Bits::sle(x, y);
    case P::sgt:
      return Bits::sgt(x, y);
    case P::sge:
      return Bits::sge(x, y);
    case P::ult:
      return Bits::ult(x, y);
    case P::ule:
      return Bits::ule(x, y);
    case P::ugt:
      return Bits::ugt(x, y);
    case P::uge:
      return Bits::uge(x, y);
    }
    return std::nullopt;
  }
};

// Is a consumed value guaranteed to be replaced at this position in
// every warp? A comparison with an unknown truth value is not a guard.
static bool excludesPosition(Value condition, bool expected, LaneFacts &facts) {
  if (++facts.predicates > 128)
    return false;
  if (auto neg = condition.getDefiningOp<arith::XOrIOp>()) {
    Value pred;
    uint32_t bit;
    if (splitConstant(neg, pred, bit) && bit == 1)
      return excludesPosition(pred, !expected, facts);
    return false;
  }
  auto *op = condition.getDefiningOp();
  if (op && isa<arith::AndIOp, arith::OrIOp>(op)) {
    bool needBoth = isa<arith::AndIOp>(op) == expected;
    auto known = [&](Value v) { return excludesPosition(v, expected, facts); };
    return needBoth ? llvm::all_of(op->getOperands(), known)
                    : llvm::any_of(op->getOperands(), known);
  }
  auto cmp = condition.getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return false;
  return facts.compare(cmp) == expected;
}

// Recover a constant displacement of the logical position. A use after
// the gather needs a clamped (always valid) index. A select before the
// gather can also guard an otherwise out-of-range argument.
static std::optional<int32_t> neighborDelta(Value index, unsigned width,
                                            unsigned size, bool needClamp) {
  auto *op = index.getDefiningOp();
  auto *move = op;
  std::optional<bool> left;
  if (op && isa<arith::MaxSIOp, arith::MinSIOp, arith::MinUIOp>(op)) {
    left = isa<arith::MaxSIOp>(op);
    Value shifted;
    uint32_t endpoint;
    if (!splitConstant(op, shifted, endpoint) ||
        endpoint != (*left ? 0u : size - 1))
      return std::nullopt;
    move = shifted.getDefiningOp();
  } else if (needClamp) {
    return std::nullopt;
  }
  Value range;
  uint32_t bits;
  if (!move || !isa<arith::AddIOp, arith::SubIOp>(move) ||
      !splitConstant(move, range, bits) || !isLaneRange(range))
    return std::nullopt;
  if (isa<arith::SubIOp>(move))
    bits = 0u - bits;
  auto delta = static_cast<int32_t>(bits);
  auto distance = delta < 0 ? 0u - bits : bits;
  if (!distance || distance >= width || (left && *left != (delta < 0)) ||
      uint64_t(size - 1) + distance > std::numeric_limits<int32_t>::max())
    return std::nullopt;
  return delta;
}

static bool guardsEdge(Value cond, bool discardOnTrue, int32_t delta,
                       unsigned width) {
  for (unsigned i = 0; i < unsigned(std::abs(delta)); ++i) {
    LaneFacts facts(delta < 0 ? i : width - 1 - i, width);
    if (!excludesPosition(cond, discardOnTrue, facts))
      return false;
  }
  return true;
}

// Prove the two sides of a row interval separately. For instance,
// max(i - d, rowStart) is below rowEnd because both operands are,
// and above rowStart because at least one is. This also handles a
// dynamic value clamped between two independently proven coordinates.
static bool clampedIndex(Value index, WarpOffsets &proof, unsigned width,
                         unsigned size) {
  auto *root = index.getDefiningOp();
  if (!root ||
      !isa<arith::MinSIOp, arith::MaxSIOp, arith::MinUIOp, arith::MaxUIOp>(
          root))
    return false;
  bool signedOrder = isa<arith::MinSIOp, arith::MaxSIOp>(root);
  constexpr unsigned lower = 1, upper = 2, both = lower | upper;
  DenseMap<Value, unsigned> known;
  unsigned visited = 0;
  auto bounds = [&](auto &&self, Value v) -> unsigned {
    if (++visited > 128)
      return 0;
    if (proof.get(v))
      return both;
    if (auto it = known.find(v); it != known.end())
      return it->second;
    unsigned result = 0;
    auto *op = v.getDefiningOp();
    if (op && (signedOrder ? isa<arith::MinSIOp, arith::MaxSIOp>(op)
                           : isa<arith::MinUIOp, arith::MaxUIOp>(op))) {
      unsigned a = self(self, op->getOperand(0));
      unsigned b = self(self, op->getOperand(1));
      bool min = isa<arith::MinSIOp, arith::MinUIOp>(op);
      result = (a & b) | ((a | b) & (min ? upper : lower));
    } else if (auto delta =
                   neighborDelta(v, width, size, /*needClamp=*/false)) {
      // An unsigned subtraction can wrap at the first position.
      if (*delta > 0)
        result = lower;
      else if (signedOrder)
        result = upper;
    }
    known.try_emplace(v, result);
    return result;
  };
  return bounds(bounds, index) == both;
}

static bool guardedIndex(Value index, WarpOffsets &proof, unsigned width,
                         unsigned size) {
  auto sel = index.getDefiningOp<arith::SelectOp>();
  if (!sel)
    return false;
  auto safe = [&](Value v, bool discardOnTrue) {
    if (proof.get(v))
      return true;
    auto delta = neighborDelta(v, width, size, /*needClamp=*/false);
    return delta &&
           guardsEdge(sel.getCondition(), discardOnTrue, *delta, width);
  };
  return safe(sel.getTrueValue(), false) && safe(sel.getFalseValue(), true);
}

// Follow only speculatable, coordinate-preserving operations. Every use
// must be overwritten at the boundary before any observable operation.
static bool discardsBoundary(GatherOp op, unsigned width, unsigned size) {
  std::optional<int32_t> delta;
  if (op.getIndices().getType().getElementType().isInteger(32))
    delta = neighborDelta(op.getIndices(), width, size, /*needClamp=*/true);
  if (op.getResult().use_empty())
    return false;
  // A mask on a consumer does not suppress the gather. Even discarded
  // queries must be in range before we can use that mask as evidence.
  if (!delta) {
    auto range = getElementRange(op.getIndices());
    if (!range || !range->umax().ult(uint64_t(size)))
      return false;
  }
  SmallVector<Value> work{op.getResult()};
  DenseSet<Value> seen;
  while (!work.empty()) {
    Value value = work.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (auto sel = dyn_cast<arith::SelectOp>(user))
        if (use.getOperandNumber() != 0) {
          bool onTrue = use.getOperandNumber() == 1;
          if ((delta &&
               guardsEdge(sel.getCondition(), !onTrue, *delta, width)) ||
              preservesAlignedGroup(op.getIndices(), width, sel.getCondition(),
                                    onTrue))
            continue;
        }
      if (isa<ConvertLayoutOp>(user) ||
          (isa<arith::ArithDialect>(user->getDialect()) &&
           user->hasTrait<OpTrait::Elementwise>() &&
           user->getNumResults() == 1 && isPure(user))) {
        work.push_back(user->getResult(0));
        continue;
      }
      return false;
    }
  }
  return true;
}

// This decision depends only on the index and the layout. Consumer-side
// masking, on the other hand, is a property of one particular gather.
static bool canExposeIndexRow(Value index, unsigned vec, unsigned width,
                              unsigned size) {
  WarpOffsets proof(width, size);
  bool structural =
      getElementTypeOrSelf(index).isInteger(32) &&
      (proof.get(index) || guardedIndex(index, proof, width, size) ||
       clampedIndex(index, proof, width, size));
  bool fixed = false;
  if (!structural && !preservesAlignedGroup(index, width, {}, true,
                                            vec == 1 ? nullptr : &fixed))
    return false;
  if (vec == 1 || fixed)
    return true;
  proof.cache.clear();
  proof.staticSlot = true;
  return structural &&
         (proof.get(index).has_value() || isStaticPositionFunction(index));
}

} // namespace

bool canExposeGatherRows(GatherOp op, unsigned width, unsigned vec) {
  if (!hasUniformControlFlow(op))
    return false;
  auto idx = op.getIndices().getType();
  unsigned size = idx.getNumElements();
  // An unguarded proof holds for the SSA value. A consumer-side guard
  // applies only to this gather. Never propagate it to a sibling use.
  return canExposeIndexRow(op.getIndices(), vec, width, size) ||
         (vec == 1 && discardsBoundary(op, width, size));
}
} // namespace mlir::triton
