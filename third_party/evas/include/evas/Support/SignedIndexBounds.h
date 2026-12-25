// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_SUPPORT_SIGNEDINDEXBOUNDS_H
#define EVAS_SUPPORT_SIGNEDINDEXBOUNDS_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

namespace mlir::triton::evas::detail {

struct SignedBounds {
  int64_t lo = INT64_MIN, hi = INT64_MAX;
  bool fitsI32() const { return lo >= INT32_MIN && hi <= INT32_MAX; }
};

// Shared context-local signed interval proof used by both Triton normalization
// (narrowing proven i64 index expressions to i32) and compute-to-named-ops
// lowering (bounded fp32-exact comparisons, sign-bit tests, exact i32 cumsum
// fast paths, and nonnegative power-of-2 div/rem strength reduction).
//
// Unknown values retain their complete type range. Arithmetic that may wrap
// also falls back to that complete range. No result is inferred from tensor
// size, allocation size or expected inputs.
class SignedIndexBounds {
  Operation *context;
  llvm::DenseMap<Value, SignedBounds> cache;
  llvm::DenseSet<Value> active;
  llvm::DenseMap<Value, bool> wordCache;
  llvm::DenseSet<Value> wordActive;

  static Type element(Type type) {
    if (auto shaped = dyn_cast<ShapedType>(type))
      return shaped.getElementType();
    return type;
  }

  static SignedBounds domain(Type type) {
    auto integer = dyn_cast<IntegerType>(element(type));
    if (!integer || integer.getWidth() >= 64)
      return {};
    unsigned width = integer.getWidth();
    if (integer.isUnsigned())
      return {0, int64_t((uint64_t(1) << width) - 1)};
    return {-(int64_t(1) << (width - 1)), (int64_t(1) << (width - 1)) - 1};
  }

  static std::optional<int64_t> constant(Value value) {
    if (auto op = value.getDefiningOp<arith::ConstantOp>()) {
      if (auto attr = dyn_cast<IntegerAttr>(op.getValue())) {
        if (attr.getValue().getBitWidth() <= 64)
          return attr.getValue().getSExtValue();
      } else if (auto attr = dyn_cast<DenseIntElementsAttr>(op.getValue());
                 attr && attr.isSplat()) {
        auto x = attr.getSplatValue<APInt>();
        if (x.getBitWidth() <= 64)
          return x.getSExtValue();
      }
    }
    return std::nullopt;
  }

  static SignedBounds checked(__int128 lo, __int128 hi, Type type) {
    auto full = domain(type);
    if (lo < full.lo || hi > full.hi || lo > hi)
      return full;
    return {int64_t(lo), int64_t(hi)};
  }

  void condition(Value predicate, bool truth, Value value, SignedBounds &bounds,
                 unsigned depth = 0) {
    if (depth > 16)
      return;
    if (auto op = predicate.getDefiningOp<arith::AndIOp>(); op && truth) {
      condition(op.getLhs(), true, value, bounds, depth + 1);
      condition(op.getRhs(), true, value, bounds, depth + 1);
      return;
    }
    if (auto op = predicate.getDefiningOp<arith::OrIOp>(); op && !truth) {
      condition(op.getLhs(), false, value, bounds, depth + 1);
      condition(op.getRhs(), false, value, bounds, depth + 1);
      return;
    }
    auto compare = predicate.getDefiningOp<arith::CmpIOp>();
    if (!compare)
      return;
    if (auto integer = dyn_cast<IntegerType>(element(value.getType()));
        integer && !integer.isSignless())
      return;
    auto p = compare.getPredicate();
    auto bound = constant(compare.getRhs());
    if (compare.getLhs() != value || !bound) {
      bound = constant(compare.getLhs());
      if (compare.getRhs() != value || !bound)
        return;
      switch (p) {
      case arith::CmpIPredicate::slt:
        p = arith::CmpIPredicate::sgt;
        break;
      case arith::CmpIPredicate::sle:
        p = arith::CmpIPredicate::sge;
        break;
      case arith::CmpIPredicate::sgt:
        p = arith::CmpIPredicate::slt;
        break;
      case arith::CmpIPredicate::sge:
        p = arith::CmpIPredicate::sle;
        break;
      case arith::CmpIPredicate::eq:
        break;
      default:
        return;
      }
    }
    // Do not justify a new narrow operation with a comparison that itself
    // requires arbitrary i64 arithmetic in the SDK. Word-derived comparisons
    // are handled losslessly by the companion comparison rewrite.
    if (element(value.getType()).isInteger(64) &&
        (!bounds.fitsI32() || *bound < INT32_MIN || *bound > INT32_MAX))
      return;
    if (!truth)
      p = arith::invertPredicate(p);
    __int128 lo = bounds.lo, hi = bounds.hi, c = *bound;
    switch (p) {
    case arith::CmpIPredicate::slt:
      hi = std::min(hi, c - 1);
      break;
    case arith::CmpIPredicate::sle:
      hi = std::min(hi, c);
      break;
    case arith::CmpIPredicate::sgt:
      lo = std::max(lo, c + 1);
      break;
    case arith::CmpIPredicate::sge:
      lo = std::max(lo, c);
      break;
    case arith::CmpIPredicate::eq:
      lo = std::max(lo, c);
      hi = std::min(hi, c);
      break;
    default:
      return;
    }
    if (lo <= hi)
      bounds = {int64_t(lo), int64_t(hi)};
  }

  SignedBounds constrained(Value value, SignedBounds bounds) {
    for (Operation *child = context, *parent; (parent = child->getParentOp());
         child = parent) {
      if (auto branch = dyn_cast<scf::IfOp>(parent))
        condition(branch.getCondition(),
                  child->getParentRegion() == &branch.getThenRegion(), value,
                  bounds);
      if (auto loop = dyn_cast<scf::ForOp>(parent)) {
        // Pointer branch normalization uses complementary zero-or-one-trip
        // loops. Being inside the body proves the corresponding condition.
        auto select = loop.getUpperBound().getDefiningOp<arith::SelectOp>();
        if (!select || constant(loop.getLowerBound()) != 0 ||
            constant(loop.getStep()) != 1)
          continue;
        auto yes = constant(select.getTrueValue());
        auto no = constant(select.getFalseValue());
        if (yes == 1 && no == 0)
          condition(select.getCondition(), true, value, bounds);
        else if (yes == 0 && no == 1)
          condition(select.getCondition(), false, value, bounds);
      }
    }
    return bounds;
  }

  SignedBounds infer(Value value, unsigned depth) {
    Type type = value.getType();
    auto full = domain(type);
    Operation *op = value.getDefiningOp();
    if (!op) {
      if (auto arg = dyn_cast<BlockArgument>(value);
          arg && arg.getArgNumber() == 0)
        if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp())) {
          auto lower = get(loop.getLowerBound(), depth + 1);
          auto upper = get(loop.getUpperBound(), depth + 1);
          if (auto step = constant(loop.getStep());
              step && *step > 0 && __int128(upper.hi) - 1 + *step <= full.hi)
            return checked(lower.lo, __int128(upper.hi) - 1, type);
        }
      return full;
    }
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      if (auto attr = dyn_cast<IntegerAttr>(c.getValue()))
        if (attr.getValue().getBitWidth() <= 64) {
          auto integer = dyn_cast<IntegerType>(element(type));
          int64_t x = integer && integer.isUnsigned() && integer.getWidth() < 64
                          ? attr.getValue().getZExtValue()
                          : attr.getValue().getSExtValue();
          return {x, x};
        }
      if (auto attr = dyn_cast<DenseIntElementsAttr>(c.getValue())) {
        SignedBounds bounds{INT64_MAX, INT64_MIN};
        for (const APInt &x : attr.getValues<APInt>()) {
          if (x.getBitWidth() > 64)
            return full;
          auto integer = dyn_cast<IntegerType>(element(type));
          int64_t n = integer && integer.isUnsigned() && integer.getWidth() < 64
                          ? x.getZExtValue()
                          : x.getSExtValue();
          bounds.lo = std::min(bounds.lo, n);
          bounds.hi = std::max(bounds.hi, n);
        }
        return bounds.lo <= bounds.hi ? bounds : full;
      }
    }
    if (auto range = dyn_cast<triton::MakeRangeOp>(op))
      return checked(range.getStart(), __int128(range.getEnd()) - 1, type);
    if (isa<triton::GetProgramIdOp>(op))
      return {0, INT32_MAX};
    if (isa<triton::GetNumProgramsOp>(op))
      return {1, INT32_MAX};
    // Shape/layout-only post-legalization ops preserve element value bounds;
    // match by op name so Transform/Triton stays free of Linalg/Tensor links.
    StringRef opName = op->getName().getStringRef();
    if (isa<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp,
            triton::ReshapeOp, triton::TransOp>(op) ||
        opName == "tensor.expand_shape" || opName == "tensor.collapse_shape" ||
        opName == "linalg.broadcast" || opName == "linalg.transpose" ||
        opName == "linalg.fill")
      return get(op->getOperand(0), depth + 1);
    if (isa<arith::ExtSIOp, arith::IndexCastOp>(op)) {
      auto sourceType = element(op->getOperand(0).getType());
      if (auto integer = dyn_cast<IntegerType>(sourceType);
          integer && (integer.isUnsigned() || integer.getWidth() > 64))
        return full;
      auto source = get(op->getOperand(0), depth + 1);
      return checked(source.lo, source.hi, type);
    }
    if (isa<arith::TruncIOp>(op)) {
      auto srcInt = dyn_cast<IntegerType>(element(op->getOperand(0).getType()));
      auto dstInt = dyn_cast<IntegerType>(element(type));
      if (!srcInt || !dstInt || !srcInt.isSignless() || !dstInt.isSignless() ||
          srcInt.getWidth() > 64 || dstInt.getWidth() >= 64)
        return full;
      auto source = get(op->getOperand(0), depth + 1);
      return checked(source.lo, source.hi, type);
    }
    if (isa<arith::ExtUIOp, arith::IndexCastUIOp>(op)) {
      auto integer =
          dyn_cast<IntegerType>(element(op->getOperand(0).getType()));
      if (!integer || integer.getWidth() >= 64)
        return full;
      auto source = get(op->getOperand(0), depth + 1);
      __int128 modulus = __int128(1) << integer.getWidth();
      if (source.lo >= 0)
        return checked(source.lo, source.hi, type);
      if (source.hi < 0)
        return checked(modulus + source.lo, modulus + source.hi, type);
      return checked(0, modulus - 1, type);
    }
    if (auto select = dyn_cast<arith::SelectOp>(op)) {
      auto a = get(select.getTrueValue(), depth + 1);
      auto b = get(select.getFalseValue(), depth + 1);
      condition(select.getCondition(), true, select.getTrueValue(), a);
      condition(select.getCondition(), false, select.getFalseValue(), b);
      return {std::min(a.lo, b.lo), std::max(a.hi, b.hi)};
    }
    if (op->getNumOperands() != 2)
      return full;
    auto a = get(op->getOperand(0), depth + 1);
    auto b = get(op->getOperand(1), depth + 1);
    if (isa<arith::AddIOp>(op))
      return checked(__int128(a.lo) + b.lo, __int128(a.hi) + b.hi, type);
    auto stripSplatLike = [](Value v) {
      while (Operation *def = v.getDefiningOp()) {
        if (isa<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp,
                triton::ReshapeOp, triton::TransOp>(def)) {
          v = def->getOperand(0);
          continue;
        }
        break;
      }
      return v;
    };
    auto matchBoundedAbsI32Divisor = [&](Value den, Value &matchedD64,
                                         int64_t &dLo, int64_t &dHi) -> bool {
      constexpr int64_t kMaxAbsI32 = int64_t(1) << 31;
      Value base = stripSplatLike(den);
      if (auto c = constant(base)) {
        uint64_t u = static_cast<uint32_t>(*c);
        if (u >= 1 && u <= static_cast<uint64_t>(kMaxAbsI32)) {
          matchedD64 = Value();
          dLo = static_cast<int64_t>(u);
          dHi = static_cast<int64_t>(u);
          return true;
        }
        return false;
      }
      auto trunc = base.getDefiningOp<arith::TruncIOp>();
      if (!trunc || !trunc.getIn().getType().isSignlessInteger(64))
        return false;
      Value d64 = trunc.getIn();
      auto db = get(d64, depth + 1);
      if (db.lo >= 1 && db.hi <= kMaxAbsI32) {
        matchedD64 = d64;
        dLo = db.lo;
        dHi = db.hi;
        return true;
      }
      // Match |s| = select(s < 0, 0 - s, s) where s fits signed i32
      // (the comparison may have been narrowed from extsi(s32) < 0 to s32 < 0).
      // Because division by zero is UB, any valid divisor has 1 <= |s| <= 2^31.
      if (auto sel = d64.getDefiningOp<arith::SelectOp>()) {
        auto cmp = sel.getCondition().getDefiningOp<arith::CmpIOp>();
        auto neg = sel.getTrueValue().getDefiningOp<arith::SubIOp>();
        Value src = sel.getFalseValue();
        Value narrowSrc;
        if (auto ext = src.getDefiningOp<arith::ExtSIOp>())
          narrowSrc = ext.getIn();
        if (cmp && neg && cmp.getPredicate() == arith::CmpIPredicate::slt &&
            (cmp.getLhs() == src || (narrowSrc && cmp.getLhs() == narrowSrc)) &&
            constant(cmp.getRhs()) == 0 && constant(neg.getLhs()) == 0 &&
            neg.getRhs() == src && get(src, depth + 1).fitsI32()) {
          matchedD64 = d64;
          dLo = 1;
          dHi = kMaxAbsI32;
          return true;
        }
      }
      return false;
    };
    if (isa<arith::SubIOp>(op)) {
      // Pointer legalization expands x % d to x - (x / d) * d so FLIR
      // cannot drop wrapping at tile boundaries. Preserve the remainder's
      // range proof without reconstructing the original pointer operation.
      if (auto product = op->getOperand(1).getDefiningOp<arith::MulIOp>()) {
        auto quotient = product.getLhs().getDefiningOp<arith::DivSIOp>();
        Value scale = product.getRhs();
        if (!quotient) {
          quotient = product.getRhs().getDefiningOp<arith::DivSIOp>();
          scale = product.getLhs();
        }
        auto divisor = constant(scale);
        auto integer = dyn_cast<IntegerType>(element(type));
        // Do not use this proof to enable an unsupported wide division.
        // The dividend and positive divisor must both fit signed i32.
        if (integer && integer.isSignless() && quotient && divisor &&
            a.fitsI32() && *divisor > 0 && *divisor <= INT32_MAX &&
            quotient.getLhs() == op->getOperand(0) &&
            quotient.getRhs() == scale) {
          auto magnitude = [](int64_t x) {
            return x < 0 ? -__int128(x) : __int128(x);
          };
          __int128 limit = std::min(std::max(magnitude(a.lo), magnitude(a.hi)),
                                    __int128(*divisor) - 1);
          return checked(a.lo >= 0 ? 0 : -limit, a.hi <= 0 ? 0 : limit, type);
        }
        // Preserve unsigned remainder bounds for sum - divui(sum, d) * d when
        // 1 <= d <= 2^31: the exact remainder lies in [0, min(INT32_MAX, d-1)].
        auto uQuotient = product.getLhs().getDefiningOp<arith::DivUIOp>();
        Value uScale = product.getRhs();
        if (!uQuotient) {
          uQuotient = product.getRhs().getDefiningOp<arith::DivUIOp>();
          uScale = product.getLhs();
        }
        Value matchedD64;
        int64_t dLo = 0, dHi = 0;
        if (integer && integer.isSignless() && integer.getWidth() == 32 &&
            uQuotient && uQuotient.getLhs() == op->getOperand(0) &&
            uQuotient.getRhs() == uScale &&
            matchBoundedAbsI32Divisor(uScale, matchedD64, dLo, dHi)) {
          return checked(0, std::min<int64_t>(INT32_MAX, dHi - 1), type);
        }
      }
      return checked(__int128(a.lo) - b.hi, __int128(a.hi) - b.lo, type);
    }
    if (isa<arith::DivUIOp>(op)) {
      auto integer = dyn_cast<IntegerType>(element(type));
      if (!integer || !integer.isSignless() || integer.getWidth() > 32)
        return full;
      if (a.lo >= 0 && b.lo > 0)
        return checked(a.lo / b.hi, a.hi / b.lo, type);
      Value matchedD64;
      int64_t dLo = 0, dHi = 0;
      if (integer.getWidth() == 32 &&
          matchBoundedAbsI32Divisor(op->getOperand(1), matchedD64, dLo, dHi)) {
        auto tighten = [&](int64_t maxLane) -> SignedBounds {
          int64_t hi = maxLane;
          if (dLo >= 2)
            hi = maxLane == 0 ? 0 : (maxLane - 1) / dLo + 1;
          return checked(0, hi, type);
        };
        if (a.lo >= 0 && a.hi <= INT32_MAX)
          return tighten(a.hi);
        // Match remainder-shifted affine quotient:
        //   divui(splat(trunci(base - (base / d) * d)) + lane,
        //   splat(trunci(d)))
        // Since 0 <= r0 < d <= 2^31 and 0 <= lane <= H <= INT32_MAX,
        // r0 + lane < 2^32 (exact in u32) and floor((r0 + lane) / d) <= H.
        if (auto sum = op->getOperand(0).getDefiningOp<arith::AddIOp>()) {
          for (unsigned side = 0; side < 2; ++side) {
            Value rSide = stripSplatLike(sum->getOperand(side));
            Value laneSide = sum->getOperand(1 - side);
            auto laneBounds = get(laneSide, depth + 1);
            if (laneBounds.lo < 0 || laneBounds.hi > INT32_MAX)
              continue;
            auto rTrunc = rSide.getDefiningOp<arith::TruncIOp>();
            if (!rTrunc || !rTrunc.getIn().getType().isSignlessInteger(64))
              continue;
            auto rSub = rTrunc.getIn().getDefiningOp<arith::SubIOp>();
            if (!rSub)
              continue;
            auto rMul = rSub.getRhs().getDefiningOp<arith::MulIOp>();
            if (!rMul)
              continue;
            auto rDiv = rMul.getLhs().getDefiningOp<arith::DivSIOp>();
            Value rScale = rMul.getRhs();
            if (!rDiv) {
              rDiv = rMul.getRhs().getDefiningOp<arith::DivSIOp>();
              rScale = rMul.getLhs();
            }
            if (!rDiv || rDiv.getLhs() != rSub.getLhs() ||
                rDiv.getRhs() != rScale)
              continue;
            if (matchedD64 ? (rScale != matchedD64) : (constant(rScale) != dLo))
              continue;
            if (get(rSub.getLhs(), depth + 1).lo >= 0)
              return tighten(laneBounds.hi);
          }
        }
      }
      return full;
    }
    if (isa<arith::RemUIOp>(op)) {
      auto integer = dyn_cast<IntegerType>(element(type));
      if (!integer || !integer.isSignless() || integer.getWidth() > 32)
        return full;
      Value matchedD64;
      int64_t dLo = 0, dHi = 0;
      if (integer.getWidth() == 32 &&
          matchBoundedAbsI32Divisor(op->getOperand(1), matchedD64, dLo, dHi))
        return checked(0, std::min<int64_t>(INT32_MAX, dHi - 1), type);
      if (b.lo > 0)
        return checked(0, b.hi - 1, type);
      return full;
    }
    if (isa<arith::MulIOp>(op)) {
      __int128 products[] = {__int128(a.lo) * b.lo, __int128(a.lo) * b.hi,
                             __int128(a.hi) * b.lo, __int128(a.hi) * b.hi};
      return checked(*std::min_element(products, products + 4),
                     *std::max_element(products, products + 4), type);
    }
    if (isa<arith::MinSIOp>(op))
      return {std::min(a.lo, b.lo), std::min(a.hi, b.hi)};
    if (isa<arith::MaxSIOp>(op))
      return {std::max(a.lo, b.lo), std::max(a.hi, b.hi)};
    if (isa<arith::MinUIOp, arith::MaxUIOp>(op))
      return {std::min(a.lo, b.lo), std::max(a.hi, b.hi)};
    if (isa<arith::DivSIOp, arith::RemSIOp>(op)) {
      if (b.lo == 0 && b.hi == 0)
        return full;
      auto magnitude = [](int64_t x) {
        return x < 0 ? -__int128(x) : __int128(x);
      };
      __int128 limit = std::max(magnitude(a.lo), magnitude(a.hi));
      if (isa<arith::RemSIOp>(op))
        limit = std::min(limit, std::max(magnitude(b.lo), magnitude(b.hi)) - 1);
      else if (b.lo == b.hi) {
        __int128 x = __int128(a.lo) / b.lo, y = __int128(a.hi) / b.lo;
        return checked(std::min(x, y), std::max(x, y), type);
      }
      bool sameSign = a.lo >= 0 && b.lo >= 0;
      if (isa<arith::RemSIOp>(op))
        return checked(a.lo >= 0 ? 0 : -limit, a.hi <= 0 ? 0 : limit, type);
      return checked(sameSign ? 0 : -limit, limit, type);
    }
    if (isa<arith::AndIOp>(op)) {
      if (b.lo == b.hi && b.lo >= 0)
        return {0, b.hi};
      if (a.lo == a.hi && a.lo >= 0)
        return {0, a.hi};
    }
    if (isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op) && a.fitsI32() &&
        b.fitsI32())
      return {INT32_MIN, INT32_MAX};
    return full;
  }

public:
  explicit SignedIndexBounds(Operation *context) : context(context) {}

  bool safePredicate(Value value, unsigned depth = 0) {
    if (depth > 64)
      return false;
    Operation *op = value.getDefiningOp();
    if (!op)
      return true;
    if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      if (element(cmp.getLhs().getType()).isInteger(64))
        return wordDerived(cmp.getLhs(), depth + 1) &&
               wordDerived(cmp.getRhs(), depth + 1) &&
               get(cmp.getLhs()).fitsI32() && get(cmp.getRhs()).fitsI32();
      return true;
    }
    if (isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp, triton::SplatOp,
            triton::BroadcastOp, triton::ExpandDimsOp, triton::ReshapeOp,
            triton::TransOp>(op))
      return llvm::all_of(op->getOperands(), [&](Value input) {
        return safePredicate(input, depth + 1);
      });
    return true;
  }

  // This optimization does not add general i64 data or memory support to the
  // SDK. Keep unknown wide loads/arguments intact, even if an isolated mask
  // could bound a later result. Integer word inputs and literals are explicit
  // roots; scalar pointer bases remain on their existing wide path.
  bool wordDerived(Value value, unsigned depth = 0) {
    Type type = element(value.getType());
    if (auto integer = dyn_cast<IntegerType>(type)) {
      if (integer.getWidth() <= 32)
        return integer.getWidth() != 1 || safePredicate(value, depth + 1);
      if (integer.getWidth() != 64)
        return false;
    } else if (!isa<IndexType>(type)) {
      return false;
    }
    if (depth > 64 || !wordActive.insert(value).second)
      return false;
    auto found = wordCache.find(value);
    if (found != wordCache.end()) {
      wordActive.erase(value);
      return found->second;
    }
    Operation *op = value.getDefiningOp();
    bool result = false;
    if (auto arg = dyn_cast<BlockArgument>(value);
        arg && arg.getArgNumber() == 0) {
      if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp()))
        result = wordDerived(loop.getLowerBound(), depth + 1) &&
                 wordDerived(loop.getUpperBound(), depth + 1) &&
                 wordDerived(loop.getStep(), depth + 1);
    } else if (op && isa<arith::ConstantOp>(op)) {
      result = true;
    } else if (op && isa<arith::DivSIOp, arith::RemSIOp>(op)) {
      // A small quotient/remainder does not make a wide dividend executable
      // by the SDK's signed word divider. Keep that unsupported computation
      // out of all downstream word-derived narrowing proofs.
      auto divisor = constant(op->getOperand(1));
      result = divisor && *divisor > 0 && *divisor <= INT32_MAX &&
               get(op->getOperand(0)).fitsI32() &&
               wordDerived(op->getOperand(0), depth + 1);
    } else if (op &&
               isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::AndIOp,
                   arith::OrIOp, arith::XOrIOp, arith::MinSIOp, arith::MaxSIOp,
                   arith::MinUIOp, arith::MaxUIOp, arith::SelectOp,
                   arith::ExtSIOp, arith::ExtUIOp, arith::IndexCastOp,
                   arith::IndexCastUIOp, triton::SplatOp, triton::BroadcastOp,
                   triton::ExpandDimsOp, triton::ReshapeOp, triton::TransOp>(
                   op)) {
      result = llvm::all_of(op->getOperands(), [&](Value input) {
        return wordDerived(input, depth + 1);
      });
    }
    wordActive.erase(value);
    wordCache[value] = result;
    return result;
  }

  SignedBounds get(Value value, unsigned depth = 0) {
    if (auto integer = dyn_cast<IntegerType>(element(value.getType()));
        integer && integer.getWidth() > 64)
      return {};
    if (depth > 64 || !active.insert(value).second)
      return domain(value.getType());
    auto found = cache.find(value);
    SignedBounds bounds = found == cache.end()
                              ? constrained(value, infer(value, depth))
                              : found->second;
    active.erase(value);
    cache[value] = bounds;
    return bounds;
  }
};
} // namespace mlir::triton::evas::detail
#endif
