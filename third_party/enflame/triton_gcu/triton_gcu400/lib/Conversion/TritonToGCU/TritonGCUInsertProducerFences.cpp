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

#include <utility>

#include "Conversion/TritonToGCU/Constants.h"
#include "Conversion/TritonToGCU/TritonToGCUPass.h"
#include "Dialect/GCU/IR/Dialect.h"
#include "Dialect/GCUWS/IR/Dialect.h"
#include "Dialect/TritonGCU/IR/TritonGCUDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir {
#define GEN_PASS_DEF_TRITONGCUINSERTPRODUCERFENCESPASS
#include "Conversion/Passes.h.inc"
} // namespace mlir

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttgcuws = mlir::triton::gcuws;
namespace ttgcu = mlir::triton::gcu;

using namespace mlir;

namespace {

// Check if an operation is a non-DTE store that writes to shared memory.
// DTE ops (copy_global_to_local, gather_global_to_local) are excluded —
// they notify the pipeline directly via hardware.
// For region ops (e.g., elementwise_fusion_region), walk inside to find
// any non-DTE store.
static bool hasNonDTEStore(Operation *op) {
  // DTE ops — safe, no fence needed.
  if (isa<ttgcu::CopyGlobalToLocalOp, ttgcu::GatherGlobalToLocalOp,
          ttgcu::StoreOp>(op))
    return false;

  // Direct non-DTE stores.
  if (isa<ttg::LocalStoreOp>(op))
    return true;
  if (isa<tt::StoreOp>(op))
    return true;
  if (isa<ttgcu::MaskedStoreOp>(op))
    return true;

  // Region ops (e.g., elementwise_fusion_region) — walk inside.
  if (op->getNumRegions() > 0) {
    bool found = false;
    op->walk([&](Operation *inner) {
      if (isa<ttg::LocalStoreOp, tt::StoreOp, ttgcu::MaskedStoreOp>(inner))
        found = true;
    });
    if (found)
      return true;
  }

  return false;
}

// Determine whether a fence is needed before `producer_commit`.
//
// Walk backward from `producer_commit` to the nearest `producer_acquire`
// in the same block. Check every op between them:
//   - If all ops are DTE (copy_global_to_local / gather_global_to_local)
//     or pure (arith, memdesc_index, etc.) → no fence needed.
//   - If any op is a non-DTE store (local_store, tt.store, maskedstore,
//     or elementwise_fusion_region containing such) → fence required.
//
// This approach is per-pipe: each producer_commit only checks the ops
// between it and its corresponding producer_acquire, so multiple pipes
// in the same partition are handled independently.
static bool needsFence(ttgcuws::ProducerCommitOp commitOp) {
  Block *block = commitOp->getBlock();

  for (auto it = block->rbegin(); it != block->rend(); ++it) {
    Operation &op = *it;

    // Skip the commit op itself.
    if (&op == commitOp.getOperation())
      continue;

    // Found the acquire — all ops between acquire and commit are checked.
    if (isa<ttgcuws::ProducerAcquireOp>(op))
      return false;

    // Check if this op is a non-DTE store.
    if (hasNonDTEStore(&op))
      return true;

    // Pure ops and DTE ops are skipped — continue backward walk.
  }

  // No producer_acquire found in this block — conservatively insert fence.
  return true;
}

// Does `v` dominate `anchor` (defined in `anchor`'s block chain, ahead of it)?
static bool valueDominates(Value v, Operation *anchor) {
  auto inChain = [&](Block *b0) {
    for (Block *b = anchor->getBlock(); b;) {
      if (b == b0)
        return true;
      Operation *parent = b->getParentOp();
      if (!parent)
        break;
      b = parent->getBlock();
    }
    return false;
  };
  if (auto arg = dyn_cast<BlockArgument>(v))
    return inChain(arg.getOwner());
  Operation *def = v.getDefiningOp();
  if (!def || !inChain(def->getBlock()))
    return false;
  return def->getBlock() != anchor->getBlock() || def->isBeforeInBlock(anchor);
}

// Rematerialize `v` before `anchor` when it does not dominate it, cloning the
// (side-effect-free, region-free) ops on its operand chain. Returns null on
// failure.
static Value rematBefore(Value v, Operation *anchor, OpBuilder &builder) {
  if (valueDominates(v, anchor))
    return v;
  Operation *def = v.getDefiningOp();
  if (!def || def->getNumResults() != 1 || def->getNumRegions() != 0 ||
      !mlir::isMemoryEffectFree(def))
    return Value();
  SmallVector<Value, 4> operands;
  for (Value o : def->getOperands()) {
    Value ro = rematBefore(o, anchor, builder);
    if (!ro)
      return Value();
    operands.push_back(ro);
  }
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(anchor);
  Operation *clone = builder.clone(*def);
  for (auto [i, o] : llvm::enumerate(operands))
    clone->setOperand(i, o);
  return clone->getResult(0);
}

// Pipeline stage the copy writes into: the index of the `memdesc_index` on its
// destination chain. In the shared form that memdesc_index sits inside the
// producer_acquire `scf.if` (a `t % capacity` over outer values), so it is
// rematerialized before `anchor`. Returns an index-typed value, or null.
static Value dstStageIndex(ttgcu::CopyGlobalToLocalOp copyOp, Operation *anchor,
                           OpBuilder &builder) {
  Value mem = copyOp.getDstMem();
  if (auto remote =
          dyn_cast_or_null<triton::gcu::RemoteMemDescOp>(mem.getDefiningOp()))
    mem = remote.getSrc();
  Operation *def = mem.getDefiningOp();
  Value slot;
  if (auto idx = dyn_cast_or_null<ttg::MemDescIndexOp>(def)) {
    slot = idx.getIndex();
  } else if (def) {
    def->walk([&](ttg::MemDescIndexOp idx) {
      if (!slot)
        slot = idx.getIndex();
    });
  }
  if (!slot)
    return Value();
  Value remat = rematBefore(slot, anchor, builder);
  if (!remat)
    return Value();
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(anchor);
  return builder.create<arith::IndexCastOp>(anchor->getLoc(),
                                            builder.getIndexType(), remat);
}

// Find the transport op that produced the pipe slot `commitOp` commits.
//
// This cannot reuse needsFence's same-block backward scan: the matching
// producer_acquire lives in a nested `scf.if` select region, and the payload
// copy sits in the commit's *parent* block, ahead of the commit's own
// `scf.if`. So step outward one region at a time, stopping at the
// warp-specialize partition body. Returns the nearest DTE copy
// (copy_global_to_local / gather_global_to_local); returns nullptr if a non-DTE
// store or the acquire is reached first.
static Operation *findDTEProducer(ttgcuws::ProducerCommitOp commitOp) {
  Operation *op = commitOp.getOperation();
  while (op) {
    Block *block = op->getBlock();
    for (auto it = Block::iterator(op); it != block->begin();) {
      --it;
      Operation *cand = &*it;
      if (isa<ttgcuws::ProducerAcquireOp>(cand))
        return nullptr;
      if (isa<ttgcu::CopyGlobalToLocalOp, ttgcu::GatherGlobalToLocalOp>(cand))
        return cand;
      if (hasNonDTEStore(cand))
        return nullptr;
    }
    op = block->getParentOp();
    if (!op || isa<ttg::WarpSpecializeOp>(op))
      break;
  }
  return nullptr;
}

struct TritonGCUInsertProducerFencesPass
    : public mlir::impl::TritonGCUInsertProducerFencesPassBase<
          TritonGCUInsertProducerFencesPass> {
  using Base::Base;

  // Insert an mfence before a non-DTE producer commit, per the pool
  // address space (Share for a cluster/Workgroup pipe, Local otherwise).
  static void fenceCommit(ttgcuws::ProducerCommitOp commitOp) {
    if (!needsFence(commitOp))
      return;
    auto pipelineAddressSpace =
        cast<ttgcuws::PipelineType>(commitOp.getPipeline().getType())
            .getAddressSpace()
            .getValue();
    OpBuilder builder(commitOp);
    if (pipelineAddressSpace == ttgcuws::AddressSpace::Workgroup)
      builder.create<mlir::gcu::MFenceOp>(commitOp.getLoc(),
                                          mlir::gcu::MFenceType::Share);
    else if (pipelineAddressSpace == ttgcuws::AddressSpace::Local)
      builder.create<mlir::gcu::MFenceOp>(commitOp.getLoc(),
                                          mlir::gcu::MFenceType::Local);
  }

  void runOnOperation() override {
    auto mod = getOperation();
    int32_t nextId = 0;
    // Pipe stage count -> copy id. Ids are shared by stage count, so all pipes
    // with the same capacity draw from one shared-tag run.
    llvm::DenseMap<int32_t, int32_t> idByStage;

    // For TLE WS, the producer may use either DTE (copy_global_to_local) or
    // non-DTE (local_store / maskedstore via pointer) transport.
    //
    // Only a shared (cluster-scoped) fast pipeline is advanced by the DTE
    // completion itself, so a DTE copy that fills one of its slots needs no
    // fence and carries the pipe/stage operands that bind the DTE to it. A
    // local (single-CTA) pipe is driven by producer_commit alone: its copy
    // keeps the classic transport (explicit completion wait) and the commit
    // still gets an mfence when a non-DTE store feeds it.
    //
    // A shared-pipe DTE copy is shared by the per-rank if/else chain of
    // producer_commits, so it feeds several pipes at once. Replicate it once
    // per commit (into that commit's branch) and drop the original: each
    // replica then has a single, unambiguous pipe, and the replicas keep the
    // same unique id so the lowering reserves one shared-tag run per logical
    // copy. The payload operands (ptr / shape / dst, including the
    // remote_memdesc of the acquire select) are all defined ahead of the
    // branches, so the replicas are plain clones.
    mod.walk([&](ttg::WarpSpecializeOp wsOp) {
      if (!wsOp->hasAttr("tle.warp_specialize"))
        return;

      SmallVector<ttgcuws::ProducerCommitOp> commits;
      wsOp.walk([&](ttgcuws::ProducerCommitOp commitOp) {
        commits.push_back(commitOp);
      });

      // Group first (a clone inserted before an earlier commit must not be
      // re-matched as the producer of a later commit).
      SmallVector<
          std::pair<ttgcuws::ProducerCommitOp, ttgcu::CopyGlobalToLocalOp>>
          plan;
      SmallVector<Operation *> originals;
      llvm::DenseSet<Operation *> seenOriginals;

      // How many of a copy's commits feed a local (single-CTA) pipe. Such a
      // pipe is not advanced by the DTE completion, so its copy keeps the
      // classic explicit-wait transport and must not be dropped.
      llvm::DenseMap<Operation *, unsigned> localPipeRefs;
      for (auto commit : commits) {
        auto copy = dyn_cast_or_null<ttgcu::CopyGlobalToLocalOp>(
            findDTEProducer(commit));
        plan.emplace_back(commit, copy);
        if (!copy)
          continue;
        if (seenOriginals.insert(copy).second)
          originals.push_back(copy);
        auto pipeAS =
            cast<ttgcuws::PipelineType>(commit.getPipeline().getType())
                .getAddressSpace()
                .getValue();
        if (pipeAS != ttgcuws::AddressSpace::Workgroup)
          ++localPipeRefs[copy];
      }

      for (auto &[commit, copy] : plan) {
        if (!copy) {
          fenceCommit(commit);
          continue;
        }
        // Only a shared (cluster-scoped) fast pipeline is advanced by the DTE
        // completion itself, so only its copy may carry pipeline/stage. A
        // local, single-CTA pipe keeps the classic transport: the copy stays
        // in place, is waited on explicitly where it is used, and the commit
        // still gets an mfence if a non-DTE store feeds it.
        auto pipeAS =
            cast<ttgcuws::PipelineType>(commit.getPipeline().getType())
                .getAddressSpace()
                .getValue();
        if (pipeAS != ttgcuws::AddressSpace::Workgroup) {
          fenceCommit(commit);
          continue;
        }
        // Copies whose pipes have the same stage count share one id (and so one
        // shared-tag run): the DTE slots only need to separate stages, and
        // every such pipe advances through the same t % capacity.
        int32_t stages = static_cast<int32_t>(
            cast<ttgcuws::PipelineType>(commit.getPipeline().getType())
                .getStageCount());
        auto [it, inserted] = idByStage.try_emplace(stages, nextId);
        if (inserted)
          ++nextId;
        OpBuilder builder(commit);
        auto clone = builder.clone(*copy.getOperation());
        clone->setAttr(kCopyGlobalToLocalId,
                       builder.getI32IntegerAttr(it->second));
        auto cloneCopy = cast<ttgcu::CopyGlobalToLocalOp>(clone);
        cloneCopy.getPipelineMutable().assign(commit.getPipeline());
        // The pipeline stage this branch writes into (also the DTE tag slot).
        if (Value stage = dstStageIndex(copy, clone, builder))
          cloneCopy.getStageMutable().assign(stage);
      }

      // Drop an original only once every commit it feeds has its own replica;
      // a copy still consumed by a local pipe stays for that pipe's path.
      for (Operation *copy : originals)
        if (localPipeRefs.lookup(copy) == 0)
          copy->erase();
    });
  }
};

} // namespace
