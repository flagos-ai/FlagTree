// Canonical forms understood by the KL3 SDNN activation matcher.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"

namespace mlir::triton {
namespace {

bool isSplat(Value v, double expected) {
  auto op = v.getDefiningOp<arith::ConstantOp>();
  if (!op)
    return false;
  auto attr = dyn_cast<DenseFPElementsAttr>(op.getValue());
  return attr && attr.isSplat() &&
         attr.getSplatValue<APFloat>().isExactlyValue(expected);
}

Value negatedInput(Value v) {
  if (auto sub = v.getDefiningOp<arith::SubFOp>()) {
    if (isSplat(sub.getLhs(), 0.) || isSplat(sub.getLhs(), -0.))
      return sub.getRhs();
  } else if (auto mul = v.getDefiningOp<arith::MulFOp>()) {
    if (isSplat(mul.getLhs(), -1.))
      return mul.getRhs();
    if (isSplat(mul.getRhs(), -1.))
      return mul.getLhs();
  } else if (auto neg = v.getDefiningOp<arith::NegFOp>()) {
    return neg.getOperand();
  }
  return {};
}
} // namespace

bool canonicalizeKL3Activations(ModuleOp module) {
  bool changed = false;
  module.walk([&](arith::DivFOp div) {
    auto type = dyn_cast<RankedTensorType>(div.getType());
    auto sum = div.getRhs().getDefiningOp<arith::AddFOp>();
    if (!type || !type.getElementType().isF32() || !sum)
      return;
    Value one = sum.getLhs(), term = sum.getRhs();
    if (!isSplat(one, 1.))
      std::swap(one, term);
    auto exp = term.getDefiningOp<math::ExpOp>();
    if (!isSplat(one, 1.) || !exp)
      return;
    Value x = negatedInput(exp.getOperand());
    bool reciprocal = isSplat(div.getLhs(), 1.);
    if (!x || (!reciprocal && div.getLhs() != x))
      return;

    // exp(+0) == exp(-0). Rebuild only the input to this exp, leaving
    // observable uses of -x (including the sign of zero) untouched.
    OpBuilder b(div);
    auto loc = div.getLoc();
    Value denom = sum;
    if (!exp.getOperand().getDefiningOp<arith::SubFOp>()) {
      auto zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(type));
      auto neg = arith::SubFOp::create(b, loc, zero, x);
      auto e = math::ExpOp::create(b, loc, neg);
      denom = arith::AddFOp::create(b, loc, e, one);
    } else if (reciprocal) {
      return;
    }

    // KL3's SiLU table extrapolates its last nonzero residual outside
    // [-8, 8]. The native sigmoid uses tanh(x/2) and saturates to 0 or 1.
    Value result = arith::DivFOp::create(b, loc, one, denom);
    if (!reciprocal)
      result = arith::MulFOp::create(b, loc, x, result);
    div.replaceAllUsesWith(result);
    div.erase();
    changed = true;
  });
  return changed;
}
} // namespace mlir::triton
