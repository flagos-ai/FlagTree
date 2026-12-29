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

#include "triton/Analysis/ValueBounds.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton {

std::optional<ConditionalValues> getConditionalValues(Value result) {
  if (auto sel = result.getDefiningOp<arith::SelectOp>())
    return ConditionalValues{sel.getCondition(), sel.getTrueValue(),
                             sel.getFalseValue()};
  if (auto branch = result.getDefiningOp<scf::IfOp>()) {
    // An if with results always has an else region. Use the matching
    // yield operand on each edge, even for a multi-result branch.
    unsigned i = cast<OpResult>(result).getResultNumber();
    return ConditionalValues{branch.getCondition(),
                             branch.thenYield().getOperand(i),
                             branch.elseYield().getOperand(i)};
  }
  // Allocation and LLVM lowering run after SCF-to-CF. Recover the same
  // two incoming values for a diamond, including a folded empty arm. Do
  // not follow an arbitrary predecessor or a loop-carried block argument.
  auto arg = dyn_cast<BlockArgument>(result);
  if (!arg)
    return std::nullopt;
  Block *join = arg.getOwner();
  if (join->isEntryBlock() || !llvm::hasNItems(join->getPredecessors(), 2))
    return std::nullopt;
  Block *head = *join->pred_begin();
  if (isa<cf::BranchOp>(head->getTerminator()))
    head = head->getSinglePredecessor();
  if (!head || head == join)
    return std::nullopt;
  auto branch = dyn_cast<cf::CondBranchOp>(head->getTerminator());
  if (!branch)
    return std::nullopt;
  auto incoming = [&](Block *arm, OperandRange args) -> Value {
    if (arm != join) {
      if (arm == head || arm->getSinglePredecessor() != head)
        return {};
      auto br = dyn_cast<cf::BranchOp>(arm->getTerminator());
      if (!br || br.getDest() != join)
        return {};
      args = br.getDestOperands();
    }
    unsigned i = arg.getArgNumber();
    return i < args.size() && args[i].getType() == result.getType() ? args[i]
                                                                    : Value();
  };
  Value t = incoming(branch.getTrueDest(), branch.getTrueDestOperands());
  Value f = incoming(branch.getFalseDest(), branch.getFalseDestOperands());
  if (!t || !f)
    return std::nullopt;
  return ConditionalValues{branch.getCondition(), t, f};
}

// A while exits with exactly the values passed to scf.condition. These
// may be expressions, not necessarily block arguments in the original
// order. The after region receives the same operands on a taken edge.
std::optional<ForwardedValue> getForwardedValue(Value value) {
  auto arg = dyn_cast<BlockArgument>(value);
  if (auto loop = value.getDefiningOp<scf::WhileOp>())
    arg = loop.getAfterArguments()[cast<OpResult>(value).getResultNumber()];
  if (!arg)
    return std::nullopt;
  Block *block = arg.getOwner();
  unsigned i = arg.getArgNumber();
  if (auto loop = dyn_cast<scf::WhileOp>(block->getParentOp())) {
    if (block != &loop.getAfter().front())
      return std::nullopt;
    auto test = loop.getConditionOp();
    return ForwardedValue{test.getArgs()[i], test.getCondition()};
  }

  // Recover a single incoming edge after SCF-to-CF. A join or a backedge
  // needs separate reasoning, so never follow one of its arms in isolation.
  Block *from = block->getSinglePredecessor();
  if (!from || from == block)
    return std::nullopt;
  auto edge = dyn_cast<cf::CondBranchOp>(from->getTerminator());
  if (!edge || edge.getTrueDest() == edge.getFalseDest())
    return std::nullopt;
  auto args = edge.getTrueDest() == block ? edge.getTrueDestOperands()
                                          : edge.getFalseDestOperands();
  if (i >= args.size() || args[i].getType() != value.getType() ||
      !DominanceInfo().isReachableFromEntry(block))
    return std::nullopt;
  return ForwardedValue{args[i], edge.getCondition()};
}

std::optional<LoopValues> getLoopValues(Value value) {
  auto arg = dyn_cast<BlockArgument>(value);
  if (auto loop = value.getDefiningOp<scf::ForOp>())
    arg = loop.getRegionIterArgs()[cast<OpResult>(value).getResultNumber()];
  if (!arg)
    return std::nullopt;
  Block *block = arg.getOwner();
  unsigned i = arg.getArgNumber();
  if (auto loop = dyn_cast<scf::WhileOp>(block->getParentOp())) {
    if (block != &loop.getBefore().front())
      return std::nullopt;
    return LoopValues{arg,
                      loop.getInits()[i],
                      loop.getYieldOp().getOperand(i),
                      {loop.getConditionOp().getCondition()}};
  }
  if (auto loop = dyn_cast<scf::ForOp>(block->getParentOp())) {
    if (i == 0)
      return std::nullopt; // The induction variable is not a yielded value.
    return LoopValues{
        arg,
        loop.getInitArgs()[i - 1],
        block->getTerminator()->getOperand(i - 1),
        {loop.getLowerBound(), loop.getUpperBound(), loop.getStep()}};
  }

  // By the time we allocate scratch, SCF loops have been lowered. Require
  // exactly one entry and one dominated latch. Never depend on edge order.
  if (block->isEntryBlock() || block->empty() ||
      !llvm::hasNItems(block->getPredecessors(), 2))
    return std::nullopt;
  auto test = dyn_cast<cf::CondBranchOp>(block->back());
  if (!test)
    return std::nullopt;
  Value initial, update;
  DominanceInfo dom;
  for (Block *from : block->getPredecessors()) {
    auto edge = dyn_cast<cf::BranchOp>(from->getTerminator());
    if (!edge || i >= edge.getDestOperands().size() ||
        edge.getDestOperands()[i].getType() != arg.getType())
      return std::nullopt;
    Value &source = dom.dominates(block, from) ? update : initial;
    source = edge.getDestOperands()[i];
  }
  if (!initial || !update)
    return std::nullopt;
  return LoopValues{arg, initial, update, {test.getCondition()}};
}

// Equal values within each arm are not enough for source preselection:
// lanes must also take the same arm. Do not assume that an arbitrary
// scalar produced by inline assembly or a device load is warp-uniform.
bool isUniformBranch(Value condition) {
  SmallVector<Value> pending{condition};
  DenseSet<Value> seen;
  while (!pending.empty()) {
    Value v = pending.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    if (!isa<IntegerType>(v.getType()))
      return false;
    if (auto choice = getConditionalValues(v)) {
      pending.append({choice->condition, choice->onTrue, choice->onFalse});
      continue;
    }
    if (auto edge = getForwardedValue(v)) {
      pending.push_back(edge->condition);
      pending.push_back(edge->source);
      continue;
    }
    if (auto loop = getLoopValues(v)) {
      llvm::append_range(pending, loop->controls);
      pending.push_back(loop->initial);
      pending.push_back(loop->update);
      continue;
    }
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto *block = arg.getOwner();
      if (auto loop = dyn_cast<scf::ForOp>(block->getParentOp());
          loop && loop.getInductionVar() == arg) {
        pending.push_back(loop.getLowerBound());
        pending.push_back(loop.getUpperBound());
        pending.push_back(loop.getStep());
        continue;
      }
      auto fn = dyn_cast<FuncOp>(block->getParentOp());
      if (fn && fn.isPublic() && block->isEntryBlock())
        continue;
      return false;
    }
    auto *op = v.getDefiningOp();
    if (isa<GetProgramIdOp, GetNumProgramsOp, arith::ConstantOp>(op))
      continue;
    if (!isa<arith::ArithDialect>(op->getDialect()) || !op->getNumOperands())
      return false;
    llvm::append_range(pending, op->getOperands());
  }
  return true;
}

// A lane-local mask inside a select does not mask execution of the
// collective. Check actual enclosing control flow, both before and after
// SCF-to-CF. A condition on an unrecognized edge is never assumed uniform.
bool hasUniformControlFlow(Operation *op) {
  DenseSet<Block *> seen;
  for (; op; op = op->getParentOp()) {
    SmallVector<Block *> pending{op->getBlock()};
    while (!pending.empty()) {
      Block *block = pending.pop_back_val();
      if (!seen.insert(block).second)
        continue;
      for (Block *pred : block->getPredecessors()) {
        Operation *term = pred->getTerminator();
        if (auto br = dyn_cast<cf::CondBranchOp>(term)) {
          if (!isUniformBranch(br.getCondition()))
            return false;
        } else if (!isa<cf::BranchOp>(term)) {
          return false;
        }
        pending.push_back(pred);
      }
    }

    Operation *parent = op->getParentOp();
    if (isa<FuncOp>(parent))
      return true;
    if (auto branch = dyn_cast<scf::IfOp>(parent)) {
      if (!isUniformBranch(branch.getCondition()))
        return false;
    } else if (auto loop = dyn_cast<scf::ForOp>(parent)) {
      if (!isUniformBranch(loop.getLowerBound()) ||
          !isUniformBranch(loop.getUpperBound()) ||
          !isUniformBranch(loop.getStep()))
        return false;
    } else if (auto loop = dyn_cast<scf::WhileOp>(parent)) {
      if (!isUniformBranch(loop.getConditionOp().getCondition()))
        return false;
    } else {
      return false;
    }
  }
  return false;
}

} // namespace mlir::triton
