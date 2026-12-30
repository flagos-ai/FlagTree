/*
 * Copyright 2025-     FlagOS Contributors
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

#ifndef TLE_TOOLS_FLAGCX_POINTER_ACCESS_H
#define TLE_TOOLS_FLAGCX_POINTER_ACCESS_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include <type_traits>

namespace mlir::triton::flagcx {

// Values at the flagcxGetIntraPointerWithAccessC boundary.
enum class Access : int32_t { ReadWrite = 0, WriteOnly = 1, ReadOnly = 2 };
constexpr llvm::StringLiteral accessAttr = "flagcx.access";

inline bool onlyTestsNull(PtrToIntOp cast) {
  return llvm::all_of(cast.getResult().getUsers(), [&](Operation *user) {
    auto cmp = dyn_cast<arith::CmpIOp>(user);
    if (!cmp || (cmp.getPredicate() != arith::CmpIPredicate::eq &&
                 cmp.getPredicate() != arith::CmpIPredicate::ne))
      return false;
    return matchPattern(cmp.getLhs() == cast.getResult() ? cmp.getRhs()
                                                         : cmp.getLhs(),
                        m_Zero());
  });
}

// A scalar condition applies to every lane until a vector select splits it.
inline Value broadcastCondition(OpBuilder &b, Location loc, Value value,
                                Type shape) {
  if (auto tensor = dyn_cast<RankedTensorType>(shape);
      tensor && !isa<RankedTensorType>(value.getType()))
    return b.create<SplatOp>(loc, tensor.clone(b.getI1Type()), value);
  return value;
}

// Record individual successor edges: both arms of a conditional branch can
// target the same block with different arguments.
struct IncomingPointer {
  BranchOpInterface branch;
  unsigned successor;
  Value input;
};
using IncomingEdges = DenseMap<BlockArgument, SmallVector<IncomingPointer, 2>>;

inline BlockArgument forwardedPointer(OpOperand &use, IncomingEdges &edges) {
  if (!isa<cf::BranchOp, cf::CondBranchOp>(use.getOwner()))
    return {};
  auto branch = cast<BranchOpInterface>(use.getOwner());
  auto arg = branch.getSuccessorBlockArgument(use.getOperandNumber());
  if (!arg)
    return {};
  if (!edges.count(*arg)) {
    SmallVector<IncomingPointer, 2> incoming;
    for (BlockOperand &edge : arg->getOwner()->getUses()) {
      // Only extend blocks whose incoming operands we can update on every edge.
      if (!isa<cf::BranchOp, cf::CondBranchOp>(edge.getOwner()))
        return {};
      auto pred = cast<BranchOpInterface>(edge.getOwner());
      unsigned index = edge.getOperandNumber();
      Value input = pred.getSuccessorOperands(index)[arg->getArgNumber()];
      incoming.push_back({pred, index, input});
    }
    edges.try_emplace(*arg, std::move(incoming));
  }
  return *arg;
}

// Compute validity for one remote base, independently of permissions. An
// unrelated select arm imposes no constraint on this base. Compute after
// discovering all paths so a diamond does not lose its second arm.
class MappingValidity {
  Value base;
  const llvm::SmallDenseSet<Value, 8> &derived;
  const IncomingEdges &edges;
  DenseMap<Value, Value> cache;
  SmallVector<BlockArgument> pending;

  Value blockValidity(BlockArgument arg) {
    // An induction pointer updated only by offsets keeps the original check.
    bool unchanged =
        llvm::all_of(edges.find(arg)->second, [&](const IncomingPointer &edge) {
          Value input = edge.input;
          while (isa_and_nonnull<AddPtrOp, BitcastOp>(input.getDefiningOp()))
            input = input.getDefiningOp()->getOperand(0);
          return input == base || input == arg;
        });
    if (unchanged)
      return get(base);

    // Break cycles before computing backedge predicates.
    Type type = IntegerType::get(arg.getContext(), 1);
    if (auto tensor = dyn_cast<RankedTensorType>(arg.getType()))
      type = tensor.clone(type);
    pending.push_back(arg);
    return arg.getOwner()->addArgument(type, arg.getLoc());
  }

public:
  MappingValidity(Value base, const llvm::SmallDenseSet<Value, 8> &derived,
                  const IncomingEdges &edges)
      : base(base), derived(derived), edges(edges) {}

  void finish() {
    // get() may discover more block arguments. Append in block argument order
    // and reacquire the operand range after each branch mutation.
    for (size_t i = 0; i < pending.size(); ++i) {
      BlockArgument arg = pending[i];
      for (auto [branch, successor, input] : edges.find(arg)->second) {
        OpBuilder b(branch);
        auto loc = branch.getLoc();
        Value valid =
            derived.contains(input)
                ? get(input)
                : b.create<arith::ConstantIntOp>(loc, 1, 1).getResult();
        valid = broadcastCondition(b, loc, valid, arg.getType());
        branch.getSuccessorOperands(successor).append(ValueRange{valid});
      }
    }
  }

  Value get(Value ptr) {
    if (Value known = cache.lookup(ptr))
      return known;
    if (auto arg = dyn_cast<BlockArgument>(ptr))
      return cache[ptr] = blockValidity(arg);
    auto *op = ptr.getDefiningOp();
    auto loc = op->getLoc();
    OpBuilder b(op);
    b.setInsertionPointAfter(op);
    Value result;
    if (ptr == base) {
      auto addr = b.create<PtrToIntOp>(loc, b.getI64Type(), base);
      result =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, addr,
                                  b.create<arith::ConstantIntOp>(loc, 0, 64));
    } else if (auto select = dyn_cast<arith::SelectOp>(op)) {
      auto arm = [&](Value value) -> Value {
        if (derived.contains(value))
          return get(value);
        return b.create<arith::ConstantIntOp>(loc, 1, 1);
      };
      Value yes = arm(select.getTrueValue()), no = arm(select.getFalseValue());
      if (yes == no)
        result = yes;
      else
        result = b.create<arith::SelectOp>(
            loc, select.getCondition(),
            broadcastCondition(b, loc, yes, ptr.getType()),
            broadcastCondition(b, loc, no, ptr.getType()));
    } else {
      result = get(op->getOperand(0));
      // A lane-dependent predicate must follow the pointer's shape/layout.
      // Offset arithmetic and pointer bitcasts leave the lanes unchanged.
      if (isa<RankedTensorType>(result.getType()) &&
          !isa<AddPtrOp, BitcastOp>(op)) {
        IRMapping mapping;
        mapping.map(op->getOperand(0), result);
        result = b.clone(*op, mapping)->getResult(0);
        result.setType(
            cast<RankedTensorType>(ptr.getType()).clone(b.getI1Type()));
      }
    }
    cache[ptr] = result;
    return result;
  }
};

inline void checkMapping(Value valid, Operation *user, Value mask) {
  OpBuilder b(user);
  auto loc = user->getLoc();
  if (mask) {
    valid = broadcastCondition(b, loc, valid, mask.getType());
    Value one = b.create<arith::ConstantIntOp>(loc, 1, 1);
    valid = b.create<arith::SelectOp>(
        loc, mask, valid, broadcastCondition(b, loc, one, valid.getType()));
  }
  b.create<AssertOp>(loc, valid,
                     b.getStringAttr("invalid FlagCX peer mapping"));
}

template <typename Op> bool getAccessMask(Operation *user, Value &mask) {
  if constexpr (!std::is_void_v<Op>) {
    if (auto access = dyn_cast<Op>(user)) {
      mask = access.getMask();
      return true;
    }
  }
  return false;
}

// Run before dialect conversion. Looking at users inside a conversion pattern
// would depend on which of the loads/stores have already been rewritten.
template <typename ExtraStore = void, typename AsyncCopy = void>
LogicalResult preparePointer(Operation *op, bool writeOnly = false) {
  Value base = op->getResult(0);
  SmallVector<Value> worklist{base};
  llvm::SmallDenseSet<Value, 8> visited;
  struct AccessSite {
    Operation *user;
    Value ptr, mask;
  };
  SmallVector<AccessSite> accesses;
  IncomingEdges edges;
  bool read = false, write = false;
  while (!worklist.empty()) {
    Value ptr = worklist.pop_back_val();
    if (!visited.insert(ptr).second)
      continue;
    for (OpOperand &use : ptr.getUses()) {
      Operation *user = use.getOwner();
      if (!writeOnly) {
        if (BlockArgument arg = forwardedPointer(use, edges)) {
          worklist.push_back(arg);
          continue;
        }
      }
      bool address = use.getOperandNumber() == 0;
      if (!writeOnly && !address && isa<arith::SelectOp>(user)) {
        worklist.push_back(user->getResult(0));
        continue;
      }
      if (address && (isa<AddPtrOp, SplatOp, BroadcastOp, ExpandDimsOp,
                          ReshapeOp, BitcastOp>(user) ||
                      (!writeOnly && isa<TransOp>(user)) ||
                      user->getName().getStringRef() == "ttg.convert_layout")) {
        worklist.push_back(user->getResult(0));
        continue;
      }
      if (auto cast = dyn_cast<PtrToIntOp>(user); cast && onlyTestsNull(cast))
        continue;

      Value mask;
      if (address && (getAccessMask<StoreOp>(user, mask) ||
                      getAccessMask<ExtraStore>(user, mask))) {
        write = true;
      } else if (writeOnly) {
        return user->emitOpError("XPU FlagCX remote pointers are write-only; "
                                 "only stores and null checks are supported");
      } else if (address && (getAccessMask<LoadOp>(user, mask) ||
                             getAccessMask<AsyncCopy>(user, mask))) {
        read = true;
      } else {
        // An opaque consumer can dereference the pointer or let it escape.
        // Keep RW and guard the selected base at that boundary. Known
        // propagation and null tests above never reach this fallback.
        read = write = true;
        if (auto rmw = dyn_cast<AtomicRMWOp>(user))
          mask = rmw.getMask();
        else if (auto store = dyn_cast<StoreOp>(user))
          mask = store.getMask();
      }
      accesses.push_back({user, ptr, mask});
    }
  }

  MappingValidity validity(base, visited, edges);
  // One check at the earliest equivalent use in a block. Do not hoist it
  // across control flow or merge accesses with different active lanes.
  DenseMap<std::pair<Block *, std::pair<Value, Value>>, Operation *> checks;
  for (auto [user, ptr, mask] : accesses) {
    auto &first = checks[{user->getBlock(), {validity.get(ptr), mask}}];
    if (!first || user->isBeforeInBlock(first))
      first = user;
  }
  validity.finish();
  for (auto &[key, first] : checks) {
    auto [valid, mask] = key.second;
    checkMapping(valid, first, mask);
  }
  Access intent = Access::ReadWrite;
  if (writeOnly || (write && !read))
    intent = Access::WriteOnly;
  else if (read && !write)
    intent = Access::ReadOnly;
  op->setAttr(accessAttr,
              OpBuilder(op).getI32IntegerAttr(static_cast<int32_t>(intent)));
  return success();
}
} // namespace mlir::triton::flagcx

#endif
