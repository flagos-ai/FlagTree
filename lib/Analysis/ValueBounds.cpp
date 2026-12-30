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
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/Utils/InferIntRangeCommon.h"
#include "triton/Analysis/IntegerRelations.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/Support/SaveAndRestore.h"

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
static FuncOp getUniformEnclosingFunction(Operation *op) {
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
            return {};
        } else if (!isa<cf::BranchOp>(term)) {
          return {};
        }
        pending.push_back(pred);
      }
    }

    Operation *parent = op->getParentOp();
    if (auto fn = dyn_cast<FuncOp>(parent))
      return fn;
    if (auto branch = dyn_cast<scf::IfOp>(parent)) {
      if (!isUniformBranch(branch.getCondition()))
        return {};
    } else if (auto loop = dyn_cast<scf::ForOp>(parent)) {
      if (!isUniformBranch(loop.getLowerBound()) ||
          !isUniformBranch(loop.getUpperBound()) ||
          !isUniformBranch(loop.getStep()))
        return {};
    } else if (auto loop = dyn_cast<scf::WhileOp>(parent)) {
      if (!isUniformBranch(loop.getConditionOp().getCondition()))
        return {};
    } else {
      return {};
    }
  }
  return {};
}

// An uninlined helper inherits the active lanes of every call site. Check
// each site before deduplicating the enclosing functions on the way up.
bool hasUniformControlFlow(Operation *op) {
  SmallVector<Operation *, 4> pending{op};
  DenseSet<Operation *> visited;
  while (!pending.empty()) {
    auto fn = getUniformEnclosingFunction(pending.pop_back_val());
    if (!fn)
      return false;
    if (fn.isPublic() || !visited.insert(fn).second)
      continue;
    if (!fn.isPrivate() || !isa_and_nonnull<ModuleOp>(fn->getParentOp()))
      return false;
    auto uses = SymbolTable::getSymbolUses(fn, fn->getParentOp());
    if (!uses)
      return false;
    for (const auto &use : *uses) {
      auto call = dyn_cast<CallOp>(use.getUser());
      if (!call || call.getCallee() != fn.getSymName())
        return false;
      pending.push_back(call);
    }
  }
  return true;
}

namespace {
// On-demand range analysis for the integer values reachable from one use.
// The memoized transfer functions are shared by the DAG and loop paths.
struct ElementRanges {
  using R = ConstantIntRanges;
  DenseMap<Value, R> computed;
  struct State {
    LoopValues loop;
    R range;
    bool widened = false;
  };
  SmallVector<State, 2> states;
  DenseMap<Value, unsigned> index;
  bool ignoreLoops = false;
  unsigned depth = 0;

  R solve(Value root) {
    while (true) {
      computed.clear();
      R result = get(root);
      SmallVector<std::pair<unsigned, R>> updates;
      // get() may discover more carried arguments. Copy the current state
      // and apply all updates at the end to keep feedback simultaneous.
      for (unsigned i = 0; i < states.size(); ++i) {
        auto [loop, range, widened] = states[i];
        R joined =
            range.rangeUnion(get(loop.initial)).rangeUnion(get(loop.update));
        if (joined == range)
          continue;
        if (widened) {
          // A growing recurrence must not be bounded by its first few
          // iterations. Forget all loop facts but retain explicit masks
          // and clamps that hold for arbitrary incoming values.
          ElementRanges unbounded;
          unbounded.ignoreLoops = true;
          R bound = unbounded.get(loop.initial)
                        .rangeUnion(unbounded.get(loop.update));
          joined = bound.rangeUnion(joined) == bound
                       ? bound
                       : R::maxRange(range.umax().getBitWidth());
        }
        updates.emplace_back(i, joined);
      }
      if (updates.empty())
        return result;
      for (auto &[i, range] : updates) {
        states[i].range = range;
        states[i].widened = true;
      }
    }
  }

  ConstantIntRanges get(Value v) {
    if (auto it = computed.find(v); it != computed.end())
      return it->second;
    // Keep long producer chains off the compiler stack, even if
    // widening causes a second evaluation of a recurrence.
    if (depth >= 128)
      return R::maxRange(cast<IntegerType>(getElementTypeOrSelf(v)).getWidth());
    llvm::SaveAndRestore<unsigned> guard(depth, depth + 1);
    auto result = infer(v);
    computed.try_emplace(v, result);
    return result;
  }

  ConstantIntRanges infer(Value v) {
    using R = ConstantIntRanges;
    auto bits = cast<IntegerType>(getElementTypeOrSelf(v)).getWidth();
    auto unknown = R::maxRange(bits);
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)))
      return R::constant(c);
    if (bits == 1)
      return unknown;
    if (auto edge = getForwardedValue(v))
      return get(edge->source);
    if (auto loop = getLoopValues(v)) {
      if (ignoreLoops)
        return unknown;
      auto key = loop->argument;
      if (auto it = index.find(key); it != index.end())
        return states[it->second].range;
      R seed = get(loop->initial);
      index.try_emplace(key, states.size());
      states.push_back({*loop, seed});
      return seed;
    }
    if (auto choice = getConditionalValues(v))
      return get(choice->onTrue).rangeUnion(get(choice->onFalse));
    auto *op = v.getDefiningOp();
    if (!op)
      return unknown;
    if (auto range = dyn_cast<triton::MakeRangeOp>(op))
      return R::fromSigned(APInt(bits, range.getStart()),
                           APInt(bits, range.getEnd() - 1));
    if (isa<triton::BroadcastOp, triton::SplatOp, triton::ReshapeOp,
            triton::ExpandDimsOp, triton::TransOp,
            triton::gpu::ConvertLayoutOp>(op))
      return get(op->getOperand(0));
    if (auto ext = dyn_cast<arith::ExtUIOp>(op))
      return intrange::extUIRange(get(ext.getIn()), bits);
    if (auto ext = dyn_cast<arith::ExtSIOp>(op))
      return intrange::extSIRange(get(ext.getIn()), bits);
    if (auto trunc = dyn_cast<arith::TruncIOp>(op))
      return intrange::truncRange(get(trunc.getIn()), bits);

    // Standard arith inference already knows about masks, shifts, unsigned
    // remainders, min/max and wraparound. Only feed it like-typed integers.
    auto iface = dyn_cast<InferIntRangeInterface>(op);
    if (!iface || !isa<arith::ArithDialect>(op->getDialect()) ||
        op->getNumResults() != 1 || op->getNumOperands() != 2 ||
        llvm::any_of(op->getOperands(),
                     [&](Value arg) { return arg.getType() != v.getType(); }))
      return unknown;
    SmallVector<R> args{get(op->getOperand(0)), get(op->getOperand(1))};
    iface.inferResultRanges(args, [&](Value result, const R &range) {
      if (result == v && range.umax().getBitWidth() == bits)
        unknown = range;
    });
    return unknown;
  }
};
} // namespace

std::optional<ConstantIntRanges> getElementRange(Value value) {
  if (!isa<IntegerType>(getElementTypeOrSelf(value)))
    return std::nullopt;
  ElementRanges ranges;
  auto range = ranges.solve(value);
  // Independent intervals lose correlations, for example in x - (x / d)*d.
  // A second proof can only tighten the existing interval, not widen it.
  if (auto *op = value.getDefiningOp();
      op && isa<arith::ArithDialect>(op->getDialect()) &&
      op->getNumOperands() >= 2 && !range.umax().ule(1)) {
    if (auto bound = getBitwiseUpperBound(value);
        bound && bound->ult(range.umax()))
      return range.intersection(ConstantIntRanges::fromUnsigned(
          APInt(bound->getBitWidth(), 0), *bound));
  }
  return range;
}

} // namespace mlir::triton
