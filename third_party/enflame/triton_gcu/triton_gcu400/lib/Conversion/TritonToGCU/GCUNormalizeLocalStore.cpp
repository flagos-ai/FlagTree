/**
 * Copyright 2025-2026 Enflame. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *  http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Normalize the local stores into a TLE L1 tile so that the tile content is
// written in place instead of being staged in a private buffer and copied.
//
// Background
// ----------
// A TLE kernel publishes a computed block into L1 shared memory with
//   tl.store(tle.gpu.local_ptr(tile, offs), value)
// which reaches this backend as a `ttg.local_store` of a `ttg.local_alloc`
// based tile. The generic lowering computes `value` into a private buffer and
// copies it into the tile, with a barrier. When `value` has no other consumer
// and the tile can be addressed with per-warp views, the producer can write the
// tile directly instead: no private buffer, no copy, no barrier.
//
// That decision belongs to the conversion (it needs the converted destination,
// see getDirectStoreTarget). This pass only arranges the IR so the conversion
// can take it: the producer has to be lowered at the store's program point,
// with the destination view already converted.
//
// Supported
// ---------
// 1. Producer in the store's block, with no side-effecting op between the two
//    (`ttg.memdesc_index` / `ttg.memdesc_reinterpret` views only build a
//    descriptor, and memref alloc/alloca/dealloc only manage other buffers, so
//    neither counts as a side effect) and with none of its other results used
//    in between: move the producer down to the store, keeping the tile write
//    where the store used to be. A multi-result producer whose other result is
//    consumed above the store cannot move.
// 2. Multi-result producer (a scan also yields its carry) that cannot be moved
//    without breaking its other results: hoist the pure view chain that builds
//    the store's destination above the producer, all-or-nothing, so it is
//    converted before the producer.
// 3. Destination view already above the producer, including in an enclosing
//    block (a loop-invariant slot view hoisted by LICM): nothing to do, it
//    already dominates the producer.
// 4. Producer outside the store's block while the store runs inside a loop
//    (a lane-index seed hoisted out of the row loop by LICM, the usual
//    radix-sort shape): the value therefore has the same content on every
//    iteration, but the tile is rewritten by each iteration (the radix
//    ping-pong slots even alternate), so the store still has to write it every
//    time it executes. Lowering the producer where it is would publish the tile
//    once and leave the store with a staged copy per iteration. The value is
//    pure and this store is its only consumer, so sinking it into the store's
//    block has exactly the store's semantics - it is recomputed whenever the
//    store executes, straight into the tile - and it gives the value the shape
//    case 1 handles.
//
// Not supported (the IR is left alone, the store stays and stages the value)
// ---------------------------------------------------------------------------
// 1. A side-effecting op between producer and store (barrier, DMA, another
//    load or store - anything that may read or write the tile): publishing the
//    tile earlier would be observable.
// 2. The store is in a different block than the producer and the value has
//    other consumers, or is not pure, or cannot be written through per-warp
//    views: crossing the region boundary needs a copy per execution of the
//    store (case 4 is the shape that can be sunk instead).
// 3. The view chain reads a value defined after the producer (an index
//    constant emitted next to its use): hoisting it would use that value
//    before its definition. All-or-nothing, so the whole chain stays.
// 4. The result cannot be addressed through per-warp views (a dynamic slot, a
//    layout no warp owns contiguously, an i1 result, ...), see
//    canWriteResultInto and getDirectStoreTarget.
//
// There is no marker attribute: the `ttg.local_store` *is* the request, and the
// conversion re-derives the destination from it, so every shape stays
// expressible without the producer learning about memory placement.

#include <optional>
#include <utility>

#include "Constants.h"
#include "Dialect/TritonGCU/IR/TritonGCUDialect.h"
#include "Utility.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir {
#define GEN_PASS_DEF_GCUNORMALIZELOCALSTOREPASS
#include "Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;

namespace ttg = mlir::triton::gpu;
namespace ttgcu = mlir::triton::gcu;

namespace {

// `ttg.memdesc_index` / `ttg.memdesc_reinterpret` are pure views, so the chain
// that builds a store's destination can be moved above the producer. Nothing
// observable moves: no memory access is reordered, only the view arithmetic.
static void hoistDstViewsAbove(Operation *producer, Value dst) {
  SmallVector<Operation *> views;
  SmallPtrSet<Operation *, 4> chain;
  Operation *base = dst.getDefiningOp();
  while (base) {
    if (auto index = dyn_cast<ttg::MemDescIndexOp>(base)) {
      views.push_back(base);
      chain.insert(base);
      base = index.getSrc().getDefiningOp();
      continue;
    }
    if (auto reinterpret = dyn_cast<ttg::MemDescReinterpretOp>(base)) {
      views.push_back(base);
      chain.insert(base);
      base = reinterpret.getSrc().getDefiningOp();
      continue;
    }
    break;
  }
  if (views.empty())
    return;
  // The root of the chain (usually the local_alloc) has to stay above the
  // producer, otherwise the views cannot be hoisted.
  if (base && base->getBlock() == producer->getBlock() &&
      !base->isBeforeInBlock(producer))
    return;
  // Every other value the chain reads must dominate the producer as well. A
  // slot index or a reinterpret offset that was materialized between the
  // producer and the store (a constant emitted next to its use, say) would be
  // used before its definition once the view moves up. Hoisting is
  // all-or-nothing: leaving the chain where it is only costs the staged copy,
  // while a partial hoist would still miss the destination.
  for (Operation *view : views)
    for (Value operand : view->getOperands()) {
      Operation *def = operand.getDefiningOp();
      if (def && !chain.contains(def) &&
          def->getBlock() == producer->getBlock() &&
          !def->isBeforeInBlock(producer))
        return;
    }
  for (Operation *view : llvm::reverse(views)) {
    // A view that lives in an enclosing block (a loop-invariant slot view
    // hoisted out of the loop, say) already dominates the producer, so there is
    // nothing to move. Only same-block views can be out of order, and
    // isBeforeInBlock asserts that both ops share a block.
    if (view->getBlock() != producer->getBlock())
      continue;
    if (!view->isBeforeInBlock(producer))
      view->moveBefore(producer);
  }
}

// Case 4: a value published into a tile from inside a loop while the value
// itself was hoisted out of that loop (a lane-index seed built once by LICM).
// See the header. The value is pure and its only consumer is the store, so
// materialising it at the store's program point has exactly the store's
// semantics: it is recomputed whenever the store executes, into the tile, with
// no private buffer and no copy. This is the same direct write as case 1, just
// with the producer sunk into the store's block first.
static bool canSinkToStore(Operation *producer, ttg::LocalStoreOp store,
                           DominanceInfo &dom) {
  if (producer->getBlock() == store->getBlock())
    return false;
  if (producer->getNumResults() != 1)
    return false;
  Value result = producer->getResult(0);
  if (store.getSrc() != result || !result.hasOneUse())
    return false;
  auto tensorType = dyn_cast<RankedTensorType>(result.getType());
  if (!tensorType || tensorType.getElementType().isInteger(1))
    return false;
  // Only a producer whose lowering can write the tile in place. The width is
  // the one the conversion will use, so a misaligned destination bails here
  // instead of sinking a value that then has to stage a buffer per iteration.
  unsigned vectorLength = std::min<unsigned>(
      kOaccSizeInBytes / triton::gcu::getBpe(tensorType.getElementType()),
      triton::gcu::getTotalElemsPerThread(tensorType));
  if (!canWriteResultInto(store.getDst(), tensorType, vectorLength))
    return false;
  // Recomputing the value once per execution is only free of consequences for
  // a pure producer whose operands are all available where the store runs.
  if (!isMemoryEffectFree(producer))
    return false;
  if (!dom.dominates(producer, store.getOperation()))
    return false;
  for (Value operand : producer->getOperands()) {
    if (Operation *def = operand.getDefiningOp()) {
      if (!dom.dominates(def, store.getOperation()))
        return false;
    } else if (!dom.dominates(dyn_cast<BlockArgument>(operand).getOwner(),
                              store->getBlock())) {
      return false;
    }
  }
  return true;
}

// The producer is lowered at the store's program point, so moving it there is
// only legal when no other result of it is used in between: after the move
// those uses would come before their definition. A multi-result fusion region
// whose other result is consumed above the store has the same shape as a scan
// that yields its carry, and takes the hoist path instead.
static bool canMoveDownTo(Operation *producer, Operation *store) {
  for (Value result : producer->getResults())
    for (Operation *user : result.getUsers()) {
      // A user inside a nested region is dominated by the store only when the
      // ancestor that lives in the store's block comes after it (the store is
      // the user for this pair, and dominates itself).
      Operation *anchor = user;
      while (anchor && anchor->getBlock() != store->getBlock())
        anchor = anchor->getParentOp();
      if (!anchor || anchor->isBeforeInBlock(store))
        return false;
    }
  return true;
}

class GCUNormalizeLocalStorePass
    : public impl::GCUNormalizeLocalStorePassBase<
          GCUNormalizeLocalStorePass> {
public:
  using impl::GCUNormalizeLocalStorePassBase<
      GCUNormalizeLocalStorePass>::GCUNormalizeLocalStorePassBase;

  void runOnOperation() override {
    auto module = getOperation();

    // Case 4 first: sinking a value into the store's block gives it the case 1
    // shape the pair walk below handles.
    SmallVector<ttg::LocalStoreOp> stores;
    module.walk([&](ttg::LocalStoreOp store) { stores.push_back(store); });
    DominanceInfo dom(module);
    for (ttg::LocalStoreOp store : stores) {
      Operation *producer = store.getSrc().getDefiningOp();
      if (!producer || !isa<ttgcu::ElementwiseFusionRegionOp>(producer) ||
          !canSinkToStore(producer, store, dom))
        continue;
      producer->moveBefore(store.getOperation());
    }

    // Collect first: moving producers while walking invalidates the walk.
    SmallVector<std::pair<Operation *, ttg::LocalStoreOp>> pairs;
    module.walk([&](Operation *op) {
      if (auto pair = matchPair(op))
        pairs.push_back(*pair);
    });

    for (auto &[producer, store] : pairs) {
      if (isa<ttgcu::ElementwiseFusionRegionOp>(producer) &&
          canMoveDownTo(producer, store.getOperation())) {
        producer->moveBefore(store.getOperation());
        continue;
      }
      // A producer that cannot move - its other result is consumed between the
      // producer and this store, or it is a scan that also yields its carry -
      // stays where it is, so instead hoist the pure views that build the
      // store's destination above it (see case 2 of the header).
      hoistDstViewsAbove(producer, store.getDst());
    }
  }

private:
  // A producer whose single result is published into an L1 smem tile directly
  // addressable by that producer. `getDirectStoreTarget` holds the shape and
  // safety conditions shared with the conversion. It is asked without the
  // "destination already precedes the producer" condition, because arranging
  // exactly that is this pass's job: the conversion then re-checks it (with the
  // condition) before it writes the tile instead of staging the result.
  std::optional<std::pair<Operation *, ttg::LocalStoreOp>>
  matchPair(Operation *producer) const {
    for (unsigned i = 0; i < producer->getNumResults(); ++i)
      // Any vector width the result allows: the conversion still verifies the
      // alignment of the width it actually uses.
      if (auto store = getDirectStoreTarget(producer, i, /*vectorLength=*/0,
                                            /*requireReadyDst=*/false))
        return std::pair<Operation *, ttg::LocalStoreOp>{producer, *store};
    return std::nullopt;
  }
};

} // namespace
