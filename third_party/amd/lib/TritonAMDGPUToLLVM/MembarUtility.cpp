#include "TritonAMDGPUToLLVM/MembarUtility.h"
#include "AsyncUtility.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#ifdef __TLE__
#include "mlir/IR/SymbolTable.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/ADT/TypeSwitch.h"
#endif

namespace mlir::triton::AMD {
namespace {
// Provenance:
// Adapted from upstream Triton 0d6a0508d431ddb09dca76e1a2b97566d5bf9058 (#9265)
// "[Backend][AMD] Change membarFilter to take bufferIDs into account"
// [triton-lang/triton main, 2026-01-22, Triton 3.6.0; first in release v3.7.0].
// Adapted: the allocation is bound by makeAllocationMembarFilter (a callback
// binding) instead of changing the shared MembarFilterFn type.
// Also:
// Ported from upstream Triton a772561da4d7eceee97b737fe072be45fd08f51a (#11719)
// "[AMD] Make the membar async-load filter direction-aware"
// [triton-lang/triton main, 2026-09-22, Triton 3.9.0; first in release v3.9.0].
// Returns true if op1 is an AsyncLoad and op2 a LocalLoad synced via AsyncWait
// (RAW) that access the same buffer.
bool filterAsyncLocalLoadsDependencies(Operation *op1, Operation *op2,
                                       Allocation *allocation) {
  auto isAsyncLoad = [](Operation *op) {
    return llvm::isa<triton::gpu::AsyncCopyGlobalToLocalOp,
                     triton::amdgpu::BufferLoadToLocalOp>(op);
  };
  auto isLocalLoadWithAsyncWaitToken = [](Operation *op) {
    auto localLoad = llvm::dyn_cast<triton::gpu::LocalLoadOp>(op);
    return localLoad && isSyncedViaAsyncWait(localLoad);
  };

  // Early return if neither or both operands are an AsyncLoad
  if (isAsyncLoad(op1) == isAsyncLoad(op2)) {
    return false;
  }

  // Only filter when both ops are known to access the same buffer. A
  // LocalLoad of a deallocated buffer can still be in flight when an AsyncCopy
  // writes into the reused memory, which needs a barrier (upstream #9265).
  auto getMemdesc = [](Operation *op) -> Value {
    if (auto copy = llvm::dyn_cast<triton::amdgpu::BufferLoadToLocalOp>(op))
      return copy.getDest();
    if (auto copy = llvm::dyn_cast<triton::gpu::AsyncCopyGlobalToLocalOp>(op))
      return copy.getResult();
    if (auto load = llvm::dyn_cast<triton::gpu::LocalLoadOp>(op))
      return load.getSrc();
    return Value();
  };
  Value memdesc1 = getMemdesc(op1);
  Value memdesc2 = getMemdesc(op2);
  if (!allocation || !memdesc1 || !memdesc2)
    return false;
  auto ids1 = allocation->getBufferIds(memdesc1);
  auto ids2 = allocation->getBufferIds(memdesc2);
  bool sameBuffer = llvm::any_of(ids1, [&](auto id) { return ids2.count(id); });
  if (!sameBuffer)
    return false;

  // The filter is called as filter(earlier op, later op) and only applies to
  // the RAW direction: an earlier async copy followed by a LocalLoad synced via
  // AsyncWait. The wait plus the barrier membar adds right after it already
  // order the copy before the read. The WAR direction (a synced LocalLoad
  // followed by an AsyncCopy refilling the same buffer) is not covered by the
  // wait, which only proves the copy completed, not that every thread has
  // finished reading; only a barrier orders that.
  return isAsyncLoad(op1) && isLocalLoadWithAsyncWaitToken(op2);
}

bool filterLDSMemoryBarriersDependencies(Operation *op1, Operation *op2) {
  auto isLDSMemoryBarrierOp = [](Operation *op) {
    return llvm::isa<triton::amdgpu::InitBarrierOp,
                     triton::amdgpu::ArriveBarrierOp,
                     triton::amdgpu::AsyncCopyMbarrierArriveOp,
                     triton::amdgpu::WaitBarrierOp>(op);
  };

  return (isLDSMemoryBarrierOp(op1) && isLDSMemoryBarrierOp(op2));
}

#ifdef __TLE__
// Only accesses with a single, explicit LDS descriptor are considered. Keep
// scratch and unknown pointer effects in the conservative analysis.
Value getAccessDescriptor(Operation *op) {
  return llvm::TypeSwitch<Operation *, Value>(op)
      .Case<gpu::LocalLoadOp>([](auto load) { return load.getSrc(); })
      .Case<gpu::LocalStoreOp>([](auto store) { return store.getDst(); })
      .Case<amdgpu::WaitBarrierOp, amdgpu::ArriveBarrierOp>(
          [](auto barrier) { return barrier.getAlloc(); })
      .Default([](Operation *) { return Value(); });
}

Value stripSlotIndex(Value descriptor) {
  while (auto index = descriptor.getDefiningOp<gpu::MemDescIndexOp>())
    descriptor = index.getSrc();
  return descriptor;
}

bool isEntryArgument(Value value, triton::FuncOp function) {
  auto argument = dyn_cast<BlockArgument>(value);
  return argument && argument.getOwner() == &function.getBody().front();
}

triton::CallOp getOnlyCallSite(triton::FuncOp function,
                               const SymbolUserMap &users) {
  ArrayRef<Operation *> callSites = users.getUsers(function);
  if (!function.isPrivate() || callSites.size() != 1)
    return {};
  return dyn_cast<triton::CallOp>(callSites.front());
}

// Outlined pipe helpers borrow the payload and barrier arrays from the same
// caller. Compare their allocations in that caller's LDS frame. A dynamic
// slot cannot escape its allocation, so the whole allocation suffices.
bool haveDisjointBorrowedAllocations(Value lhs, Value rhs,
                                     triton::FuncOp function,
                                     ModuleAllocation &allocation,
                                     const SymbolUserMap &users) {
  while (true) {
    lhs = stripSlotIndex(lhs);
    rhs = stripSlotIndex(rhs);
    if (lhs == rhs)
      return false;

    auto lhsAlloc = lhs.getDefiningOp<gpu::LocalAllocOp>();
    auto rhsAlloc = rhs.getDefiningOp<gpu::LocalAllocOp>();
    if (lhsAlloc && rhsAlloc) {
      auto *frame = allocation.getFuncData(function);
      auto lhsId = frame->getBufferId(lhs);
      auto rhsId = frame->getBufferId(rhs);
      auto lhsOffset =
          lhsAlloc->getAttrOfType<IntegerAttr>("allocation.offset");
      auto rhsOffset =
          rhsAlloc->getAttrOfType<IntegerAttr>("allocation.offset");
      if (lhsId == Allocation::InvalidBufferId ||
          rhsId == Allocation::InvalidBufferId || !lhsOffset || !rhsOffset)
        return false;
      size_t lhsStart = lhsOffset.getInt();
      size_t rhsStart = rhsOffset.getInt();
      Interval lhsRange(lhsStart, lhsStart + frame->getAllocatedSize(lhsId));
      Interval rhsRange(rhsStart, rhsStart + frame->getAllocatedSize(rhsId));
      return !lhsRange.intersects(rhsRange);
    }

    auto call = getOnlyCallSite(function, users);
    if (!call || !isEntryArgument(lhs, function) ||
        !isEntryArgument(rhs, function))
      return false;
    lhs = call.getOperand(cast<BlockArgument>(lhs).getArgNumber());
    rhs = call.getOperand(cast<BlockArgument>(rhs).getArgNumber());
    function = call->getParentOfType<triton::FuncOp>();
  }
}

// A single wave revisiting a fixed ring slot executes the same store with the
// same lane mapping. Distinct slots cannot overlap. Leave potentially
// replicated stores across different waves to ordinary dependency analysis.
bool isSameSlotStore(Operation *lhs, Operation *rhs, triton::FuncOp function,
                     const SymbolUserMap &users) {
  auto store = dyn_cast<gpu::LocalStoreOp>(lhs);
  if (lhs != rhs || !store || gpu::lookupNumWarps(store) != 1)
    return false;
  auto index = store.getDst().getDefiningOp<gpu::MemDescIndexOp>();
  if (!index)
    return false;
  if (!isa<gpu::SwizzledSharedEncodingAttr, gpu::NVMMASharedEncodingAttr>(
          index.getType().getEncoding()))
    return false;
  // The call must use a fixed backing allocation. An incoming subview could
  // move the ring between calls and cause partially overlapping slots.
  Value ring = index.getSrc();
  auto call = getOnlyCallSite(function, users);
  if (!call || !isEntryArgument(ring, function))
    return false;
  Value actualRing = call.getOperand(cast<BlockArgument>(ring).getArgNumber());
  auto alloc = actualRing.getDefiningOp<gpu::LocalAllocOp>();
  auto caller = call->getParentOfType<triton::FuncOp>();
  return alloc && alloc->getBlock() == &caller.getBody().front();
}
#endif
} // namespace

bool membarFilter(Operation *op1, Operation *op2, Allocation *allocation) {
  return (filterAsyncLocalLoadsDependencies(op1, op2, allocation) ||
          filterLDSMemoryBarriersDependencies(op1, op2));
}

// Not upstream: the callback binding of #9265 (see membarFilter above).
MembarFilterFn makeAllocationMembarFilter(ModuleAllocation &allocation) {
  return [&allocation](Operation *lhs, Operation *rhs) {
    auto function = lhs->getParentOfType<FunctionOpInterface>();
    Allocation *funcAllocation =
        function ? allocation.getFuncData(function) : nullptr;
    return membarFilter(lhs, rhs, funcAllocation);
  };
}

#ifdef __TLE__
MembarFilterFn makeMembarFilter(const SymbolUserMap &users,
                                ModuleAllocation &allocation) {
  return [&users, &allocation](Operation *lhs, Operation *rhs) {
    auto function = lhs->getParentOfType<triton::FuncOp>();
    Allocation *funcAllocation =
        function ? allocation.getFuncData(function) : nullptr;
    if (membarFilter(lhs, rhs, funcAllocation))
      return true;
    if (!function || function != rhs->getParentOfType<triton::FuncOp>())
      return false;
    Value lhsDescriptor = getAccessDescriptor(lhs);
    Value rhsDescriptor = getAccessDescriptor(rhs);
    return lhsDescriptor && rhsDescriptor &&
           (isSameSlotStore(lhs, rhs, function, users) ||
            haveDisjointBorrowedAllocations(lhsDescriptor, rhsDescriptor,
                                            function, allocation, users));
  };
}
#endif
} // namespace mlir::triton::AMD
