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

#ifndef TRITON_TLE_TRANSFORM_ATTRS_H
#define TRITON_TLE_TRANSFORM_ATTRS_H

#include "llvm/ADT/StringRef.h"

namespace mlir::triton::tle {

// Marks direct async-copy producer ops that originate from TLE local-pointer
// staging canonicalization. Downstream TLE pipelining passes use this
// provenance to distinguish TLE-owned direct-async families from generic
// Triton async-copy loops.
inline constexpr llvm::StringLiteral
    kTleLocalPointerAsyncStoreAttr("tle.local_ptr_async_store");

// Marks async copies requested explicitly through tle.gpu.copy(...,
// is_async=True). These copies are a compiler/user schedule contract, so the
// invalid-copy legalization pass must reject them instead of silently
// replacing them with a synchronous load/store pair.
inline constexpr llvm::StringLiteral
    kTleRequiredAsyncCopyAttr("tle.required_async_copy");

// A user-submitted transport wait has an explicit group count and no SSA
// dependency token. Automatic pipeline token inference does not own that count.
inline constexpr llvm::StringLiteral
    kTleExplicitAsyncWaitGroupAttr("tle.explicit_async_wait_group");

// Marks a TLE pipe commit whose payload readiness is produced by prior
// cp.async copies. NVWS token lowering uses this to attach copy completion to
// the pipe full barrier instead of forcing a producer-side cp.async wait.
inline constexpr llvm::StringLiteral
    kTlePipeCommitCpAsyncAttr("tle.pipe_commit_cp_async");

// Marks a PPU wait inserted by CommonIR for an ordinary synchronous copy.
// The PPU pipe lowering may hand off completion of a stage copy to its commit.
inline constexpr llvm::StringLiteral
    kPPUCommonIRCopyWaitAttr("ppu.commonir_copy_wait");

// A reusable TLE pipe acquires the empty phase collectively in its writer role.
inline constexpr llvm::StringLiteral
    kTlePipeCollectiveAcquireAttr("tle.pipe_collective_acquire");

// Marks TMA store ops whose commit-group boundary is represented explicitly by
// a following tle.tma_store.commit_group op.
inline constexpr llvm::StringLiteral
    kTleTMAStoreExplicitCommitAttr("tle.tma_store_explicit_commit");

// Set on the module from a `# @hint: tma_store_pending=<n>` comment on a TLE
// TMA store: the number of store groups this kernel may keep in flight, the
// largest value any hint in it asks for. Consumed by the TLE TMA store
// scheduler, which otherwise waits for a group before committing the next.
inline constexpr llvm::StringLiteral
    kTleTMAStorePendingAttr("tle.tma_store_pending");

// Marks modules that may use TLE-specific encoding rematerialization hooks in
// native TritonGPU passes.
inline constexpr llvm::StringLiteral kTleEnableEncodingRematerializationAttr(
    "tle.enable_encoding_rematerialization");

// Marks scf.for loops (produced from tle.range(..., reorder=...)) whose loads
// should be issued ahead of other ops after the LoopUnroll pass unrolls the
// body. A BoolAttr `true` (reorder=True) clusters the loads of every unrolled
// iteration; an IntegerAttr k >= 1 (reorder=k) keeps the loads at most k
// iterations ahead of the compute that consumes them. Consumed by the TLE
// reorder-loop-loads hook in the upstream LoopUnroll pass. The name matches the
// frontend attribute set in code_generator.py.
inline constexpr llvm::StringLiteral kTleReorderLoopLoadsAttr("tt.reorder");

// Marks an async_wait whose distance a pipe lowering already chose. Pipeline
// and barrier analyses must not recompute or move it.
inline constexpr llvm::StringLiteral kTlePipeWaitAttr("tle.pipe_wait");

// Marks a gpu.barrier that TleInsertLocalPointerBarriers emitted to order the
// shared-memory accesses of tle.gpu.local_ptr. A backend whose plain barrier
// also drains global memory can lower it to a shared-memory-only barrier.
inline constexpr llvm::StringLiteral
    kTleSharedOnlyBarrierAttr("tle.shared_only");

// Transient tag the reorder-loop-loads hook puts on every top-level op that
// loopUnrollByFactor clones, holding the unrolled iteration it belongs to. It
// is removed before the LoopUnroll pass moves on to the next loop.
inline constexpr llvm::StringLiteral
    kTleReorderIterationAttr("tle.reorder_iteration");

} // namespace mlir::triton::tle

#endif // TRITON_TLE_TRANSFORM_ATTRS_H
