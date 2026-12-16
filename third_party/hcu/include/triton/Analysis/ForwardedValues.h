#ifndef TRITON_HCU_FORWARDED_VALUES_H
#define TRITON_HCU_FORWARDED_VALUES_H

#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <optional>

namespace mlir::triton::HCU {

// Return the existing SSA operands for every incoming CFG edge. Produced
// operands and entry arguments have no SSA forwarding proof.
inline std::optional<SmallVector<Value>> getForwardedValues(BlockArgument arg) {
  Block *block = arg.getOwner();
  SmallVector<Value> result;
  for (auto edge = block->pred_begin(); edge != block->pred_end(); ++edge) {
    auto branch = dyn_cast<BranchOpInterface>((*edge)->getTerminator());
    if (!branch)
      return std::nullopt;
    auto operands = branch.getSuccessorOperands(edge.getSuccessorIndex());
    unsigned produced = operands.getProducedOperandCount();
    unsigned number = arg.getArgNumber();
    if (number < produced ||
        number - produced >= operands.getForwardedOperands().size())
      return std::nullopt;
    Value next = operands.getForwardedOperands()[number - produced];
    if (next.getType() != arg.getType())
      return std::nullopt;
    result.push_back(next);
  }
  return result.empty() ? std::nullopt : std::optional(std::move(result));
}

// Resolve an argument only when every incoming edge names the same value.
inline Value resolveIdenticalForwarding(
    Value value, unsigned maxDepth,
    llvm::function_ref<std::optional<SmallVector<Value>>(BlockArgument)>
        getIncoming = getForwardedValues) {
  SmallVector<Value, 8> seen;
  for (unsigned depth = 0; depth < maxDepth; ++depth) {
    auto arg = dyn_cast<BlockArgument>(value);
    if (!arg)
      return value;
    if (llvm::is_contained(seen, value))
      return {};
    seen.push_back(value);
    auto edges = getIncoming(arg);
    if (!edges || edges->empty())
      return {};
    Value incoming = edges->front();
    if (!llvm::all_of(*edges, [&](Value next) { return next == incoming; }))
      return {};
    value = incoming;
  }
  return {};
}

} // namespace mlir::triton::HCU
#endif
