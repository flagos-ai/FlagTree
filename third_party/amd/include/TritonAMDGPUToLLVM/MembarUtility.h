#ifndef TRITON_THIRD_PARTY_AMD_INCLUDE_TRITONAMDGPUTOLLVM_MEMBARUTILITY_H_
#define TRITON_THIRD_PARTY_AMD_INCLUDE_TRITONAMDGPUTOLLVM_MEMBARUTILITY_H_

#include "mlir/IR/Operation.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/Membar.h"
#ifdef __TLE__
#include "mlir/IR/SymbolTable.h"
#endif

namespace mlir::triton::AMD {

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
//
// Filter function used in the AMDGPU backend to filter unnecessary barriers
// during Membar Analysis. Membar calls the filter with the pending (earlier)
// access as op1 and the current access as op2; the filter relies on that
// ordering to tell RAW from WAR. Filters applied by this function:
// 1) Do not create a barrier between an AsyncCopyGlobalToLocal and a LocalLoad
// that follows it into the same buffer, if the LocalLoad is synced by
// AsyncWait. Such a LocalLoad is ordered after the AsyncLoads its token waits
// for, so the barrier membar would add is redundant: membar cannot see that
// subviews from the same shared allocation do not alias when pipelining loads.
// See amdgpu_membar.mlir for examples.
// This filter is direction-aware and applies to the RAW direction only. The
// wait says nothing about what follows the read, so an AsyncCopyGlobalToLocal
// that refills the same buffer after a synced LocalLoad must still wait for
// every thread to finish reading it (WAR), and only a barrier orders that.
// Example membar input IR, where both barriers below are required and emitted:
//   %tile_a = ttg.memdesc_index
//   %1 = AsyncCopyGlobalToLocal %ptr %tile_a
//   scf.for
//     %2 = AsyncWait %1
//      # Membar will add a required gpu.barrier here
//     %3 = LocalLoad %tile_a
//      # WAR: membar will add the required gpu.barrier here
//     %4 = AsyncCopyGlobalToLocal %ptr_2 %tile_a
//     scf.yield
//
// The filter is only valid when the AsyncCopy and the LocalLoad access the SAME
// buffer. If an LDS range is deallocated and reused (e.g. by the buffers of the
// next loop), a LocalLoad of the old allocation can still be in flight when the
// AsyncCopy overwrites the reused memory, so a barrier is required there. This
// is why the filter needs the allocation (upstream triton #9265).
bool membarFilter(Operation *op1, Operation *op2, Allocation *allocation);
// membarFilter bound to the allocation of the function that contains the ops.
MembarFilterFn makeAllocationMembarFilter(ModuleAllocation &allocation);
#ifdef __TLE__
MembarFilterFn makeMembarFilter(const SymbolUserMap &users,
                                ModuleAllocation &allocation);
#endif
} // namespace mlir::triton::AMD

#endif
