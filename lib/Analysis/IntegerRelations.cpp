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

#include "triton/Analysis/IntegerRelations.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton {
namespace {
// A reduced ordered binary decision diagram local to a single query. A
// bit is either a terminal (0 or 1) or a decision about one input bit.
// Sharing decisions makes equality an ID comparison, including when the
// same coordinate participates in several carries or in its own guard.
using Bit = unsigned;
using Word = SmallVector<Bit, 32>; // least significant bit first
using Triple = std::tuple<unsigned, unsigned, unsigned>;

struct Relations {
  // These are limits on compiler work, not limits on legal runtime data.
  // An exhausted query must never use a partial result as a proof.
  static constexpr unsigned maxNodes = 4096, maxValues = 128;
  static constexpr unsigned terminal = ~0u;
  struct Node {
    unsigned var;
    Bit lo, hi;
    bool readsData = false;
  };
  SmallVector<Node> nodes{{terminal, 0, 0}, {terminal, 1, 1}};
  DenseMap<Triple, Bit> unique, cache;
  DenseMap<Value, Word> words;
  // One symbol per pair of equivalent, nonnegative operands. Never share
  // a symbol just because two results have the same upper bound.
  struct Residue {
    Word value, divisor, result;
    uint64_t modulus;
  };
  SmallVector<Residue, 0> residues;
  unsigned inputs = 0, visits = 0;
  bool exhausted = false;

  Bit node(unsigned var, Bit lo, Bit hi) {
    if (lo == hi)
      return lo;
    if (nodes.size() >= maxNodes) {
      exhausted = true;
      return 0;
    }
    auto [it, added] = unique.try_emplace(Triple{var, lo, hi}, nodes.size());
    if (added)
      nodes.push_back({var, lo, hi,
                       var % (maxValues + 1) != 0 || nodes[lo].readsData ||
                           nodes[hi].readsData});
    return it->second;
  }

  Bit choose(Bit cond, Bit yes, Bit no, unsigned depth = 0) {
    if (!cond || yes == no)
      return no;
    if (cond == 1)
      return yes;
    if (yes == 1 && !no)
      return cond;
    if (exhausted || depth == maxValues || cache.size() >= maxNodes * 2) {
      exhausted = true;
      return 0;
    }
    Triple key{cond, yes, no};
    if (auto it = cache.find(key); it != cache.end())
      return it->second;
    unsigned var = std::min({nodes[cond].var, nodes[yes].var, nodes[no].var});
    auto restrictTo = [&](Bit bit, bool set) {
      auto &n = nodes[bit];
      return n.var == var ? (set ? n.hi : n.lo) : bit;
    };
    auto branch = [&](bool set) {
      return choose(restrictTo(cond, set), restrictTo(yes, set),
                    restrictTo(no, set), depth + 1);
    };
    Bit lo = branch(false), hi = branch(true);
    Bit result = node(var, lo, hi);
    cache.try_emplace(key, result);
    return result;
  }

  Bit negate(Bit a) { return choose(a, 0, 1); }
  Bit different(Bit a, Bit b) {
    if (a == b)
      return 0;
    if (!a || !b)
      return a ? a : b;
    return choose(a, negate(b), b);
  }

  // Interleave inputs by significance. A carry into bit k only depends
  // on less significant variables. Input zero is the logical coordinate.
  Word input(unsigned width, unsigned id) {
    if (id > maxValues) {
      exhausted = true;
      return Word(width, 0);
    }
    Word bits;
    for (unsigned i = 0; i < width; ++i)
      bits.push_back(node((64 - i) * (maxValues + 1) + id, 0, 1));
    return bits;
  }

  Word coordinate(unsigned size, unsigned width) {
    Word bits = input(llvm::Log2_32_Ceil(size), 0);
    bits.resize(width, 0);
    return bits;
  }

  Word add(const Word &a, const Word &b, bool subtract = false) {
    Word result;
    Bit carry = subtract;
    for (unsigned i = 0; i < a.size(); ++i) {
      Bit delta = different(a[i], subtract ? negate(b[i]) : b[i]);
      result.push_back(different(delta, carry));
      carry = choose(delta, carry, a[i]);
    }
    return result; // modular result, even if an intermediate wraps
  }
  Word mux(Bit test, const Word &a, const Word &b) {
    Word result;
    for (unsigned i = 0; i < a.size(); ++i)
      result.push_back(choose(test, a[i], b[i]));
    return result;
  }
  Bit compare(arith::CmpIPredicate p, const Word &a, const Word &b) {
    using P = arith::CmpIPredicate;
    if (p == P::eq || p == P::ne) {
      Bit unequal = 0;
      for (unsigned i = 0; i < a.size(); ++i)
        unequal = choose(different(a[i], b[i]), 1, unequal);
      return p == P::ne ? unequal : negate(unequal);
    }
    bool sign = p == P::slt || p == P::sle || p == P::sgt || p == P::sge;
    bool less = p == P::slt || p == P::sle || p == P::ult || p == P::ule;
    Bit result = p == P::sle || p == P::sge || p == P::ule || p == P::uge;
    for (unsigned i = 0; i < a.size(); ++i) {
      Bit winner = less ? b[i] : a[i];
      if (sign && i + 1 == a.size())
        winner = negate(winner);
      result = choose(different(a[i], b[i]), winner, result);
    }
    return result;
  }

  Word get(Value v) {
    if (auto it = words.find(v); it != words.end())
      return it->second;
    unsigned width = cast<IntegerType>(getElementTypeOrSelf(v)).getWidth();
    if (exhausted || ++visits > maxValues) {
      exhausted = true;
      return Word(width, 0);
    }
    Word result = infer(v, width);
    words.try_emplace(v, result);
    return result;
  }

  std::optional<Word> remainder(Value value, Value divisor, bool signedOp);
  bool isStatic(const Word &bits) const {
    return !exhausted &&
           llvm::none_of(bits, [&](Bit b) { return nodes[b].readsData; });
  }
  Word infer(Value v, unsigned width);
};

static bool supported(Type t) {
  auto it = dyn_cast<IntegerType>(getElementTypeOrSelf(t));
  return it && it.getWidth() <= 64;
}

// Retain the outer operations of a proof that exhausted its budget.
// Split the existing value allowance among operands, reserving one value
// for the operation itself. Replacing the frontier with arbitrary bits
// can lose correlations, but a proof valid for all such bits is sound for
// the real producers. An SSA value cut on any path is opaque on every path.
static void abstractFrontier(Relations &q, Value v, unsigned budget) {
  if (!supported(v.getType()) || q.words.count(v))
    return;
  auto *op = v.getDefiningOp();
  if (!op || !op->getNumOperands())
    return;
  unsigned arity = op->getNumOperands();
  if (budget <= arity) {
    ++q.visits;
    unsigned width = cast<IntegerType>(getElementTypeOrSelf(v)).getWidth();
    q.words.try_emplace(v, q.input(width, ++q.inputs));
    return;
  }
  for (Value arg : op->getOperands())
    abstractFrontier(q, arg, (budget - 1) / arity);
}

// A same-width x - (x / d) * d is x % d for x >= 0 and d > 0.
// The quotient product is then between zero and x. Require an identical
// numerator and divisor, including when the multiplication is commuted.
static Operation *getQuotient(Value x, Value product) {
  auto mul = product.getDefiningOp<arith::MulIOp>();
  if (!mul || mul.getOverflowFlags() != arith::IntegerOverflowFlags::none)
    return nullptr;
  for (unsigned i : {0u, 1u}) {
    auto *div = mul->getOperand(i).getDefiningOp();
    if (div && isa<arith::DivUIOp, arith::DivSIOp>(div) &&
        div->getOperand(0) == x && div->getOperand(1) == mul->getOperand(1 - i))
      return div;
  }
  return nullptr;
}

std::optional<Word> Relations::remainder(Value value, Value divisor,
                                         bool signedOp) {
  Word x = get(value), d = get(divisor);
  if (exhausted || (signedOp && (x.back() || d.back())))
    return std::nullopt;
  // A nonzero upper bound is not a proof that the divisor is nonzero.
  Bit nonzero = 0;
  for (Bit bit : d)
    nonzero = choose(bit, 1, nonzero);
  if (nonzero != 1 || exhausted)
    return std::nullopt;

  APInt c;
  uint64_t modulus =
      matchPattern(divisor, m_ConstantInt(&c)) ? c.getZExtValue() : 0;
  // Reduce (x % m) % n to x % n when n divides m.
  if (modulus)
    for (const auto &r : residues)
      if (r.modulus && r.modulus % modulus == 0 && x == r.result) {
        x = r.value;
        break;
      }
  if (llvm::isPowerOf2_64(modulus)) {
    std::fill(x.begin() + llvm::Log2_64(modulus), x.end(), 0);
    return x;
  }
  for (const auto &r : residues)
    if (r.value == x && r.divisor == d)
      return r.result;
  // The low bits can be arbitrary. This over-approximation needs no
  // divider circuit and still proves which high bits must be zero.
  // Compute d - 1 before dropping correlations: for (u & mask) + 1
  // the high carry bit cannot occur in the remainder.
  unsigned low;
  if (modulus)
    low = llvm::Log2_64_Ceil(modulus);
  else {
    Word one(d.size(), 0);
    one.front() = 1;
    Word upper = add(d, one, /*subtract=*/true);
    low = upper.size();
    while (low && !upper[low - 1])
      --low;
  }
  Word bits = input(low, ++inputs);
  bits.resize(d.size(), 0);
  residues.push_back({std::move(x), std::move(d), bits, modulus});
  return bits;
}

Word Relations::infer(Value v, unsigned width) {
  APInt c;
  if (matchPattern(v, m_ConstantInt(&c))) {
    Word bits;
    for (unsigned i = 0; i < width; ++i)
      bits.push_back(c[i]);
    return bits;
  }
  if (auto r = v.getDefiningOp<MakeRangeOp>(); r && r.getStart() == 0)
    return coordinate(r.getEnd(), width);
  if (auto cvt = v.getDefiningOp<gpu::ConvertLayoutOp>())
    return get(cvt.getSrc());
  if (auto splat = v.getDefiningOp<SplatOp>())
    return get(splat.getSrc());

  // The logical flat position survives these views. A broadcast that
  // actually repeats elements would require a different coordinate.
  if (auto reshape = v.getDefiningOp<ReshapeOp>();
      reshape && !reshape.getAllowReorder())
    return get(reshape.getSrc());
  if (auto expand = v.getDefiningOp<ExpandDimsOp>())
    return get(expand.getSrc());

  // Treat each unrecognized SSA value as an independent input.
  auto unknown = [&]() { return input(width, ++inputs); };
  Operation *op = v.getDefiningOp();
  if (!op || !isa<arith::ArithDialect>(op->getDialect()) ||
      !llvm::all_of(op->getOperandTypes(), supported))
    return unknown();
  if (auto flags = dyn_cast<arith::ArithIntegerOverflowFlagsInterface>(op);
      flags && (flags.hasNoUnsignedWrap() || flags.hasNoSignedWrap()))
    return unknown();
  if (isa<arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp>(op)) {
    Word bits = get(op->getOperand(0));
    bits.resize(width, isa<arith::ExtSIOp>(op) ? bits.back() : 0);
    return bits;
  }
  if (auto sel = dyn_cast<arith::SelectOp>(op))
    return mux(get(sel.getCondition())[0], get(sel.getTrueValue()),
               get(sel.getFalseValue()));
  if (op->getNumOperands() != 2)
    return unknown();
  Value a = op->getOperand(0), b = op->getOperand(1);
  if (auto cmp = dyn_cast<arith::CmpIOp>(op))
    return {compare(cmp.getPredicate(), get(a), get(b))};
  if (a.getType() != v.getType() || b.getType() != v.getType())
    return unknown();
  if (isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op)) {
    Word x = get(a), y = get(b);
    for (unsigned i = 0; i < width; ++i)
      x[i] = isa<arith::AndIOp>(op)  ? choose(x[i], y[i], 0)
             : isa<arith::OrIOp>(op) ? choose(x[i], 1, y[i])
                                     : different(x[i], y[i]);
    return x;
  }
  if (isa<arith::RemSIOp, arith::RemUIOp>(op)) {
    if (auto r = remainder(a, b, isa<arith::RemSIOp>(op)))
      return *r;
  } else if (isa<arith::SubIOp>(op)) {
    if (auto *div = getQuotient(a, b))
      if (auto r = remainder(a, div->getOperand(1), isa<arith::DivSIOp>(div)))
        return *r;
  }
  if (isa<arith::AddIOp, arith::SubIOp>(op))
    return add(get(a), get(b), isa<arith::SubIOp>(op));
  // A clamp can change the source lane. Keep both values and the exact
  // signed or unsigned order, just as for an explicit compare and select.
  if (isa<arith::MinSIOp, arith::MaxSIOp, arith::MinUIOp, arith::MaxUIOp>(op)) {
    using P = arith::CmpIPredicate;
    P pred = isa<arith::MinSIOp>(op)   ? P::slt
             : isa<arith::MaxSIOp>(op) ? P::sgt
             : isa<arith::MinUIOp>(op) ? P::ult
                                       : P::ugt;
    Word x = get(a), y = get(b);
    return mux(compare(pred, x, y), x, y);
  }

  if (isa<arith::MulIOp>(op) && matchPattern(a, m_ConstantInt(&c)))
    std::swap(a, b);
  if (!matchPattern(b, m_ConstantInt(&c)))
    return unknown();
  Word x = get(a);
  auto shift = [&](unsigned s, bool left, bool sign = false) {
    Word r(width, sign ? x.back() : 0);
    for (unsigned i = 0; i < width - s; ++i)
      r[i + (left ? s : 0)] = x[i + (left ? 0 : s)];
    return r;
  };
  if (isa<arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp>(op) && c.ult(width))
    return shift(c.getZExtValue(), isa<arith::ShLIOp>(op),
                 isa<arith::ShRSIOp>(op));
  if (isa<arith::MulIOp>(op)) {
    Word r(width, 0);
    for (unsigned i = 0; i < width && !exhausted; ++i)
      if (c[i])
        r = add(r, shift(i, true));
    return r;
  }
  if (c.isPowerOf2() &&
      isa<arith::RemUIOp, arith::RemSIOp, arith::DivUIOp, arith::DivSIOp>(op)) {
    // Signed division truncates toward zero. A shift implements it only
    // after accounting for the sign; reject a negative divisor.
    bool signedOp = isa<arith::RemSIOp, arith::DivSIOp>(op);
    if (signedOp && c.isNegative())
      return unknown();
    unsigned s = c.logBase2();
    Word original = x;
    if (signedOp && x.back()) {
      Word bias(width, 0);
      std::fill_n(bias.begin(), s, x.back());
      x = add(x, bias);
    }
    if (isa<arith::DivSIOp, arith::DivUIOp>(op))
      return shift(s, false, signedOp);
    std::fill_n(x.begin(), s, 0);
    return add(original, x, true);
  }
  return unknown();
}
} // namespace

std::optional<APInt> getBitwiseUpperBound(Value value) {
  if (!supported(value.getType()))
    return std::nullopt;
  Relations q;
  Word result = q.get(value);
  if (q.exhausted)
    return std::nullopt;
  APInt limit(result.size(), 0);
  for (unsigned i = 0; i < result.size(); ++i)
    if (result[i])
      limit.setBit(i);
  return limit;
}

bool isStaticPositionFunction(Value value) {
  if (!supported(value.getType()))
    return false;
  Relations q;
  auto bits = q.get(value);
  return q.isStatic(bits);
}

SmallVector<RegisterChoices> getRegisterChoices(Value index, unsigned slots,
                                                unsigned lanes,
                                                ArrayRef<unsigned> order) {
  auto type = dyn_cast<RankedTensorType>(index.getType());
  if (!type || !supported(type) || !llvm::isPowerOf2_32(slots) || slots > 32 ||
      !llvm::isPowerOf2_32(lanes) || type.getNumElements() <= 0 ||
      type.getNumElements() > INT32_MAX ||
      uint64_t(slots) * lanes > INT32_MAX ||
      type.getNumElements() % (slots * lanes))
    return {};
  // An unconstrained index can request every slot from every lane.
  if (lanes > 1 && (!index.getDefiningOp() || index.getDefiningOp<LoadOp>()))
    return {};
  unsigned slotBits = llvm::Log2_32(slots);
  unsigned rowBits = slotBits + llvm::Log2_32(lanes);
  if (order.size() != rowBits)
    return {};
  unsigned seen = 0;
  for (unsigned i : order) {
    if (i >= rowBits || (seen & (1u << i)))
      return {};
    seen |= 1u << i;
  }
  Relations q;
  Word source = q.get(index);
  source.resize(32, 0); // Same zero-extension/truncation as the physical index.
  Word position = q.coordinate(type.getNumElements(), 32);
  auto hasSlot = [&](const Word &bits, unsigned slot) {
    Bit cond = 1;
    for (unsigned b = 0; b < slotBits; ++b) {
      Bit bit = bits[order[b]];
      cond = q.choose(cond, slot & (1u << b) ? bit : q.negate(bit), 0);
    }
    return cond;
  };
  // A source may be local only on the subset of positions that actually
  // request it. Do not demand lane equality for unrelated alternatives.
  Bit otherLane = 0;
  for (unsigned b = slotBits; b < rowBits; ++b) {
    unsigned i = order[b];
    otherLane = q.choose(q.different(source[i], position[i]), 1, otherLane);
  }
  // Each destination predicate is independent of the chosen source.
  SmallVector<Bit> destination;
  for (unsigned d = 0; d < slots; ++d)
    destination.push_back(hasSlot(position, d));
  SmallVector<RegisterChoices> result(slots);
  for (unsigned s = 0; s < slots; ++s) {
    Bit selected = hasSlot(source, s);
    if (!selected)
      continue;
    for (unsigned d = 0; d < slots; ++d) {
      Bit used = q.choose(selected, destination[d], 0);
      if (!used)
        continue;
      result[d].possible |= 1u << s;
      if (q.choose(used, otherLane, 0))
        result[d].remote |= 1u << s;
    }
  }
  if (q.exhausted || llvm::any_of(result, [](auto v) { return !v.possible; }))
    return {};
  return result;
}

bool preservesAlignedGroup(Value index, unsigned width, Value predicate,
                           bool enabled, bool *staticPosition) {
  auto ty = dyn_cast<RankedTensorType>(index.getType());
  if (!ty || !supported(ty) || !llvm::isPowerOf2_32(width) ||
      ty.getNumElements() <= 0 || ty.getNumElements() > INT32_MAX ||
      llvm::Log2_64_Ceil(ty.getNumElements()) > ty.getElementTypeBitWidth() ||
      (predicate && !getElementTypeOrSelf(predicate).isInteger(1)))
    return false;
  auto prove = [&](Relations &q) {
    Word bits = q.get(index);
    Word pos = q.coordinate(ty.getNumElements(), bits.size());
    Bit live = 1;
    if (predicate) {
      live = q.get(predicate)[0];
      if (!enabled)
        live = q.negate(live);
    }
    for (unsigned i = llvm::Log2_32(width); i < bits.size(); ++i)
      if (q.choose(live, q.different(bits[i], pos[i]), 0))
        return false;
    if (staticPosition)
      *staticPosition = q.isStatic(bits);
    return !q.exhausted;
  };
  Relations full;
  if (prove(full))
    return true;
  if (!full.exhausted)
    return false;

  // Never reuse partial decisions. A large producer may be irrelevant to
  // the group bits even if its exact value is too expensive to represent.
  // Start at the result and expose progressively more operands. Even
  // one extra arithmetic operation can require too many decision nodes.
  // Geometric growth bounds total traversal by twice the value allowance.
  unsigned limit = Relations::maxValues / (predicate ? 2 : 1);
  for (unsigned budget = 1; budget <= limit; budget *= 2) {
    Relations outer;
    abstractFrontier(outer, index, budget);
    if (predicate)
      abstractFrontier(outer, predicate, budget);
    if (prove(outer))
      return true;
    if (outer.exhausted)
      break;
  }
  return false;
}

} // namespace mlir::triton
