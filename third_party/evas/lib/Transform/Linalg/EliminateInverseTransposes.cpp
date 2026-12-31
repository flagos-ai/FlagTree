// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#include "evas/Dialect/Kernel/IR/Kernel.h"
#include "evas/Transform/Linalg/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::triton::evas {
#define GEN_PASS_DEF_ELIMINATEINVERSETRANSPOSES
#include "evas/Transform/Linalg/Passes.h.inc"

namespace {

bool isStaticTensor(Type type, size_t rank) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && tensor.hasStaticShape() &&
         static_cast<size_t>(tensor.getRank()) == rank;
}

bool isInversePermutation(ArrayRef<int64_t> a, ArrayRef<int64_t> b) {
  if (a.size() != b.size())
    return false;
  for (auto [i, dim] : llvm::enumerate(a)) {
    if (dim < 0 || static_cast<size_t>(dim) >= b.size() ||
        b[dim] != static_cast<int64_t>(i))
      return false;
  }
  return true;
}

bool isSplatTensorConstant(Operation *op, size_t rank) {
  auto constant = dyn_cast<arith::ConstantOp>(op);
  if (!constant || !isStaticTensor(constant.getType(), rank))
    return false;
  auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
  return dense && dense.isSplat();
}

bool hasUniformStaticShape(Operation *op, size_t rank) {
  ArrayRef<int64_t> shape;
  auto check = [&](Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (!tensor || !tensor.hasStaticShape() ||
        static_cast<size_t>(tensor.getRank()) != rank)
      return false;
    if (shape.empty())
      shape = tensor.getShape();
    else if (tensor.getShape() != shape)
      return false;
    return true;
  };
  return llvm::all_of(op->getOperandTypes(), check) &&
         llvm::all_of(op->getResultTypes(), check);
}

// Rank-changing reshapes do not generally commute with a permutation. Dynamic
// slice indices also need a separate proof; leave both cases unchanged.
bool canRemap(Operation *op, size_t rank) {
  if (isa<tensor::EmptyOp>(op))
    return op->getNumOperands() == 0 && op->getNumResults() == 1 &&
           isStaticTensor(op->getResult(0).getType(), rank);
  if (isSplatTensorConstant(op, rank))
    return true;
  if (auto fill = dyn_cast<linalg::FillOp>(op))
    return fill.getInputs().size() == 1 && fill.getOutputs().size() == 1 &&
           !isa<ShapedType>(fill.getInputs()[0].getType()) &&
           isStaticTensor(fill.getOutputs()[0].getType(), rank) &&
           isStaticTensor(fill.getResult(0).getType(), rank);
  if (isa<tensor::ExtractSliceOp, tensor::InsertSliceOp>(op))
    return llvm::all_of(
               op->getOperandTypes(),
               [&](Type type) { return isStaticTensor(type, rank); }) &&
           llvm::all_of(op->getResultTypes(),
                        [&](Type type) { return isStaticTensor(type, rank); });
  if (isa<linalg::AddOp, linalg::SubOp, linalg::MulOp, linalg::DivOp,
          linalg::MaxOp, linalg::MinOp, linalg::ExpOp, linalg::AbsOp,
          linalg::SqrtOp, linalg::RsqrtOp, linalg::TanhOp, linalg::LogOp,
          linalg::FloorOp, linalg::CeilOp, linalg::PowFOp, linalg::ErfOp,
          kernel::BitwiseAndOp, kernel::BitwiseOrOp, kernel::BitwiseXorOp,
          kernel::LogicalOrOp, kernel::ShiftLeftOp,
          kernel::ShiftRightArithmeticOp, kernel::ShiftRightLogicalOp,
          kernel::TruncdivOp, kernel::ModOp, kernel::WhereOp, kernel::EqualOp,
          kernel::NotEqualOp, kernel::LessOp, kernel::LessEqualOp,
          kernel::BitcastOp, kernel::CastOp, kernel::MaccOp, kernel::Exp2Op,
          kernel::Log2Op, kernel::SinOp, kernel::CosOp, kernel::TanOp,
          kernel::ArcSinOp, kernel::Log10Op, kernel::GeluOp, kernel::SigmoidOp>(
          op))
    return hasUniformStaticShape(op, rank);
  return false;
}

SmallVector<int64_t> unpermute(ArrayRef<int64_t> values,
                               ArrayRef<int64_t> permutation) {
  SmallVector<int64_t> result(permutation.size());
  for (auto [dim, target] : llvm::enumerate(permutation))
    result[target] = values[dim];
  return result;
}

struct TransposedSubgraph {
  SmallVector<linalg::TransposeOp> sources;
  SmallVector<Operation *> ordered;
  SmallVector<int64_t> inversePermutation;
};

// Validate the entire closed subgraph feeding `second` before inserting
// anything. Supporting multiple source transposes sharing the exact inverse
// permutation handles interleaved transposes and multi-input elementwise DAGs.
//
// Invariants enforced before any IR mutation:
// 1. Every intermediate op and source transpose lives in `second`'s block.
// 2. Every path backward through shaped operands terminates at a source
//    linalg.transpose whose permutation is the exact inverse of `second`.
//    (Scalar operands such as linalg.fill's fill value are
//    permutation-invariant and left untouched by IRMapping.)
// 3. No source transpose or non-empty/non-constant intermediate escapes outside
//    `members U {second}`.
FailureOr<TransposedSubgraph> collectSubgraph(linalg::TransposeOp second) {
  auto b = second.getPermutation();
  size_t rank = b.size();
  if (!isStaticTensor(second.getInput().getType(), rank) ||
      !isStaticTensor(second.getResult()[0].getType(), rank))
    return failure();

  SmallVector<int64_t> inversePerm(rank, -1);
  for (auto [i, dim] : llvm::enumerate(b)) {
    if (dim < 0 || static_cast<size_t>(dim) >= rank)
      return failure();
    inversePerm[dim] = static_cast<int64_t>(i);
  }
  if (!isInversePermutation(inversePerm, b))
    return failure();

  DenseSet<Operation *> members;
  DenseSet<Operation *> sourceSet;
  SmallVector<linalg::TransposeOp> sources;
  SmallVector<Value> pending{second.getInput()};
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    Operation *op = value.getDefiningOp();
    if (!op || op->getBlock() != second->getBlock())
      return failure();
    if (auto srcTrans = dyn_cast<linalg::TransposeOp>(op)) {
      if (!isInversePermutation(srcTrans.getPermutation(), b) ||
          !isStaticTensor(srcTrans.getInput().getType(), rank))
        return failure();
      if (sourceSet.insert(srcTrans).second)
        sources.push_back(srcTrans);
      continue;
    }
    if (!canRemap(op, rank))
      return failure();
    if (members.insert(op).second) {
      for (Value operand : op->getOperands())
        if (isa<ShapedType>(operand.getType()))
          pending.push_back(operand);
    }
  }
  if (sources.empty())
    return failure();

  auto staysInside = [&](Operation *user) {
    return user == second || members.contains(user);
  };
  for (linalg::TransposeOp srcTrans : sources) {
    if (!llvm::all_of(srcTrans.getResult()[0].getUsers(), staysInside))
      return failure();
  }
  for (Operation *op : members) {
    // Empty tensors and splat constants may also be shared outside the DAG.
    if (!isa<tensor::EmptyOp, arith::ConstantOp>(op) &&
        !llvm::all_of(op->getUsers(), staysInside))
      return failure();
  }

  SmallVector<Operation *> ordered;
  for (Operation &op : *second->getBlock())
    if (members.contains(&op))
      ordered.push_back(&op);
  return TransposedSubgraph{std::move(sources), std::move(ordered),
                            std::move(inversePerm)};
}

void remapSubgraph(ArrayRef<Operation *> ordered, ArrayRef<int64_t> permutation,
                   IRMapping &mapping, OpBuilder &builder) {
  for (Operation *op : ordered) {
    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
      auto type = cast<RankedTensorType>(constant.getType());
      auto newType = type.clone(unpermute(type.getShape(), permutation));
      auto dense = cast<DenseElementsAttr>(constant.getValue());
      auto newAttr =
          DenseElementsAttr::get(newType, dense.getSplatValue<Attribute>());
      auto copy = builder.create<arith::ConstantOp>(constant.getLoc(), newType,
                                                    newAttr);
      mapping.map(constant.getResult(), copy.getResult());
      continue;
    }
    Operation *copy = builder.clone(*op, mapping);
    for (Value result : copy->getResults()) {
      auto type = cast<RankedTensorType>(result.getType());
      result.setType(type.clone(unpermute(type.getShape(), permutation)));
    }
    if (isa<tensor::ExtractSliceOp, tensor::InsertSliceOp>(copy))
      for (StringRef name :
           {"static_offsets", "static_sizes", "static_strides"})
        copy->setAttr(
            name, builder.getDenseI64ArrayAttr(unpermute(
                      copy->getAttrOfType<DenseI64ArrayAttr>(name).asArrayRef(),
                      permutation)));
  }
}

bool tryEliminateSink(linalg::TransposeOp second,
                      DenseSet<Operation *> &erased) {
  auto subgraph = collectSubgraph(second);
  if (failed(subgraph))
    return false;
  IRMapping mapping;
  for (linalg::TransposeOp srcTrans : subgraph->sources)
    mapping.map(srcTrans.getResult()[0], srcTrans.getInput());
  OpBuilder builder(second);
  remapSubgraph(subgraph->ordered, subgraph->inversePermutation, mapping,
                builder);
  second.getResult()[0].replaceAllUsesWith(mapping.lookup(second.getInput()));
  erased.insert(second);
  second.erase();
  for (Operation *op : llvm::reverse(subgraph->ordered))
    if (op->use_empty()) {
      erased.insert(op);
      op->erase();
    }
  for (linalg::TransposeOp srcTrans : subgraph->sources)
    if (srcTrans->use_empty()) {
      erased.insert(srcTrans);
      srcTrans.erase();
    }
  return true;
}

struct EliminateInverseTransposesPass
    : public impl::EliminateInverseTransposesBase<
          EliminateInverseTransposesPass> {
  void runOnOperation() override {
    // Iterate to a fixed point so eliminating an inner inverse-transpose pair
    // can expose an enclosing pair. Termination is guaranteed because each
    // successful elimination removes at least two linalg.transpose operations.
    bool changed = true;
    while (changed) {
      changed = false;
      SmallVector<linalg::TransposeOp> transposes;
      getOperation()->walk(
          [&](linalg::TransposeOp op) { transposes.push_back(op); });
      DenseSet<Operation *> erased;
      for (linalg::TransposeOp op : transposes) {
        if (erased.contains(op))
          continue;
        if (tryEliminateSink(op, erased))
          changed = true;
      }
    }
  }
};
static PassRegistration<EliminateInverseTransposesPass> registration;
} // namespace

std::unique_ptr<Pass> createEliminateInverseTransposesPass() {
  return std::make_unique<EliminateInverseTransposesPass>();
}
} // namespace mlir::triton::evas
