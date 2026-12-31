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

#include "Conversion/Passes.h"

#include "Constants.h"

#include "Utils/TritonVersionCompat.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/Support/DebugLog.h"

#define DEBUG_TYPE "gcu-allocate-warp-groups"

namespace mlir {
#define GEN_PASS_DEF_TRITONGCUALLOCATEWARPGROUPS
#include "Conversion/Passes.h.inc"
} // namespace mlir

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

namespace {

// TLE warp_specialize with an empty default region (only a bare
// ttg.warp_yield) marks in-place warp reuse: all worker partitions run on the
// enclosing kernel's own warps, in declaration order from warp 0, instead of
// allocating extra worker warps.
static bool isInPlaceWarpReuseOp(ttg::WarpSpecializeOp op) {
  if (!op->hasAttr("tle.warp_specialize"))
    return false;
  Region &defaultRegion = op.getDefaultRegion();
  if (!defaultRegion.hasOneBlock())
    return false;
  Block &block = defaultRegion.front();
  if (block.empty() || &block.front() != block.getTerminator())
    return false;
  auto yield = dyn_cast<ttg::WarpYieldOp>(block.getTerminator());
  return yield && yield->getNumOperands() == 0 && yield->getNumResults() == 0;
}

// 1 Given a `ttg.warp_specialize` with a certain number of existing warps, pad
// it with extra warps until it has the same number of full warp groups as the
// largest partitioning. This ensures that all threads can be present to
// surrender registers.
// 2 set warpGroupStartIds
// 3 set actualRegisters
static void padToMaxWarpGroups(WarpSpecializeOp op, int numExtraWarpGroups,
                               int numWarps) {
  int numExtraWarps = op.getTotalPartitionWarps();
  int warpsToAdd = numExtraWarpGroups * numWarps - numExtraWarps;
  assert(warpsToAdd >= 0);

  // Fill it with powers of 2.
  SmallVector<int> paddingPartitionSizes;
  while (warpsToAdd > 0) {
    int paddingSize = llvm::NextPowerOf2(warpsToAdd) / 2;
    paddingPartitionSizes.push_back(paddingSize);
    warpsToAdd -= paddingSize;
  }

  auto partitions = cast<WarpSpecializePartitionsOp>(
      op.getPartitionOpHolder().front().front());
#if TRITON_VERSION >= 37
  OperationState state(partitions.getLoc(), partitions.getOperationName(),
                       partitions.getOperands(), /*types=*/{});
#else
  OperationState state(partitions.getLoc(), partitions.getOperationName());
#endif
  for (Region *region : partitions.getRegions())
    state.addRegion()->takeBody(*region);

  SmallVector<int32_t> partitionNumWarps(op.getPartitionNumWarps());
  for (int paddingSize : paddingPartitionSizes) {
    partitionNumWarps.push_back(paddingSize);

    Block &body = state.addRegion()->emplaceBlock();
    for (Value capture : triton_gcu::compat::getWsExplicitCaptures(op))
      body.addArgument(capture.getType(), capture.getLoc());
    OpBuilder b(op.getContext());
    b.setInsertionPointToStart(&body);
    b.create<WarpReturnOp>(op.getLoc());
  }
  op.setPartitionNumWarps(partitionNumWarps);

  // Set the requested registers to low for the padded partitions that do
  // nothing.
  if (auto reqRegs = op.getRequestedRegisters()) {
    SmallVector<int32_t> newReqRegs(*reqRegs);
    newReqRegs.append(paddingPartitionSizes.size(), 16);
    op.setRequestedRegisters(newReqRegs);
  }

  OpBuilder b(partitions);
  b.create(state);
  partitions.erase();
}

class AllocateWarpGroupsPass
    : public mlir::impl::TritonGCUAllocateWarpGroupsBase<
          AllocateWarpGroupsPass> {
public:
  using mlir::impl::TritonGCUAllocateWarpGroupsBase<
      AllocateWarpGroupsPass>::TritonGCUAllocateWarpGroupsBase;

  void runOnOperation() override {
    mlir::gpu::GPUModuleOp mod = getOperation();

    // Warp number and register count are hardcoded for now.
    // const unsigned fixedNumWarps = 4;
    // const unsigned totalRegCount = 768;
    const unsigned minRegCount = 8;

    int numWarps = ttg::lookupNumWarps(mod);
    int defaultNumWarps = 1;
    int partitionStartId = 0;

    // First determine the maximum number of extra warps needed by default
    // partition + work partition WS ops. In-place warp reuse WS ops do not
    // allocate extra warps: their work partitions run on the kernel's own
    // warps, so keep them out of this budget.
    int maxExtraWarps = 0;
    bool hasInPlaceWarpReuse = false;
    bool isTleWarpSpecialize = false;
    mod.walk([&](ttg::WarpSpecializeOp op) {
      if (isInPlaceWarpReuseOp(op)) {
        hasInPlaceWarpReuse = true;
      } else {
        maxExtraWarps =
            std::max<int>(maxExtraWarps, op.getTotalPartitionWarps());
      }
      if (op->hasAttr("tle.warp_specialize")) {
        isTleWarpSpecialize = true;
      }
    });
    // TLE WS: ensure compute (dot/consumer) partitions always occupy lower
    // warp_ids (starting from 0), while DTE (load/producer) partitions get
    // higher warp_ids. This matches the hardware preference for placing
    // compute-intensive work on low warp_ids.
    //
    // In TLE WS, the default region's warp count equals the kernel's
    // num_warps. By convention, a DTE (load) partition typically uses 1 warp,
    // while a compute (dot) partition uses >1 warps. We use this to determine
    // which side is compute:
    // - If default has more warps (numWarps >= totalPartitionWarps):
    //   default is compute, gets warp_id 0; partitions (DTE) start after.
    // - If partitions have more warps (numWarps < totalPartitionWarps):
    //   partitions are compute, get warp_id 0; default (DTE) placed after.
    //
    // FIXME: The current heuristic (numWarps >= totalPartitionWarps) for
    // distinguishing compute vs DTE partitions is fragile. It will break when
    // SPMC is supported (multiple consumer partitions with different warp
    // counts). A more robust approach would be to inspect the partition's
    // actual operations (e.g., presence of tt.dot = compute, presence of
    // copy_global_to_local = DTE) or to carry explicit role metadata from
    // the TLE Python API.
    if (isTleWarpSpecialize) {
      defaultNumWarps = numWarps;
    }
    LDBG() << "maxExtraWarps: " << maxExtraWarps;
    if (maxExtraWarps == 0 && !hasInPlaceWarpReuse)
      return;

    // Round this up to the nearest warpgroup (multiple of numWarps) and then
    // pad each `ttg.warp_specialize` to the nearest warpgroup.
    // For TLE WS, skip padding — the producer partition uses exactly the warps
    // specified by worker_num_warps, no need to round up to a full warp group.
    // In-place reuse partitions intentionally divide the enclosing warps;
    // padding them would break that invariant.
    int numExtraWarpGroups = llvm::divideCeil(maxExtraWarps, numWarps);
    if (!isTleWarpSpecialize) {
      mod.walk([&](ttg::WarpSpecializeOp op) {
        if (!isInPlaceWarpReuseOp(op))
          padToMaxWarpGroups(op, numExtraWarpGroups, numWarps);
      });
    }

    // Define the data structures for the warp group information.
    struct WarpGroupInfo {
      SmallVector<Region *> partitions;
      int maxRequestedRegs = 0;
      unsigned numWarps = 0;
    };
    struct WarpGroupPartition {
      int startId;
      Region *partition;
      int32_t estRegs;
      int numWarps;
    };

    // Compute the total number of warps required at any given time.
    mod.walk([&](ttg::WarpSpecializeOp op) {
      ArrayRef<int32_t> arr = op.getPartitionNumWarps();

      // In-place reuse mode: every partition runs on the enclosing kernel's
      // own warps, in declaration order starting from warp 0. Partitions may
      // cover all kernel warps or leave the remaining high warps to the empty
      // default region (they fall through without work).
      if (isInPlaceWarpReuseOp(op)) {
        int totalPartitionWarps = op.getTotalPartitionWarps();
        if (totalPartitionWarps > numWarps) {
          op.emitError("in-place warp reuse partitions cover ")
              << totalPartitionWarps << " warps, but the kernel has "
              << numWarps << " warps";
          signalPassFailure();
          return;
        }
        SmallVector<int32_t> startIds(arr.size());
        int startId = 0;
        for (auto [i, size] : llvm::enumerate(arr)) {
          if (size <= 0 || !llvm::isPowerOf2_32(size)) {
            op.emitError("partition #") << i << " number of warps (" << size
                                        << ") must be a positive power of 2";
            signalPassFailure();
            return;
          }
          startIds[i] = startId;
          startId += size;
        }
        op.setWarpGroupStartIds(startIds);

        // GCU's warp-specialize-to-SCF lowering requires actualRegisters even
        // though it does not consume the values. In-place reuse ignores
        // worker_num_regs; round any requested budgets like the default TLE
        // path and otherwise record zeros.
        SmallVector<int32_t> maxnregsPerPartition(arr.size() + 1, 0);
        if (auto regsAttr = op.getRequestedRegisters()) {
          if (regsAttr->size() != arr.size()) {
            op.emitError("requestedRegisters size ")
                << regsAttr->size() << " does not match partition count "
                << arr.size();
            signalPassFailure();
            return;
          }
          for (auto [i, estRegs] : llvm::enumerate(*regsAttr)) {
            maxnregsPerPartition[i] =
                llvm::divideCeil(estRegs, minRegCount) * minRegCount;
          }
        }
        op.setActualRegisters(maxnregsPerPartition);
        return;
      }

      // For TLE WS, compute partitionStartId per-WS-op since each WS op
      // may have different total partition warps.
      if (isTleWarpSpecialize) {
        int tleTotalPartitionWarps = op.getTotalPartitionWarps();
        if (numWarps >= tleTotalPartitionWarps) {
          // Default is compute (e.g. consumer-default: 4 warps).
          partitionStartId = numWarps;
        } else {
          // Partitions are compute (e.g. producer-default: default 1 warp,
          // worker partition 4 warps).
          partitionStartId = 0;
        }
      }

      // Allocate the start IDs such that the largest warpgroups have lower
      // starting warp IDs.
      // For TLE warp_specialize, assign sequentially to ensure partitions
      // preserve their declaration order, starting from the dynamically
      // determined partitionStartId.
      SmallVector<std::pair<unsigned, int32_t>> idxAndSize;
      for (auto [i, size] : llvm::enumerate(arr))
        idxAndSize.emplace_back(i, size);
      if (!isTleWarpSpecialize) {
        llvm::sort(idxAndSize,
                   [&](auto lhs, auto rhs) { return lhs.second > rhs.second; });
      }

      SmallVector<int32_t> startIds(arr.size());
      int startId = partitionStartId;
      for (auto [i, size] : idxAndSize) {
        startIds[i] = startId;
        startId += size;
      }
      op.setWarpGroupStartIds(startIds);

      // Require that an estimate has been set and that we have even warpgroups.
      auto regsAttr = op.getRequestedRegisters();
      if (!regsAttr)
        return;

      // For TLE WS (no padding), set actualRegisters directly since partitions
      // don't align to warp group boundaries.
      if (isTleWarpSpecialize) {
        SmallVector<int32_t> maxnregsPerPartition;
        for (int32_t estRegs : *regsAttr) {
          int estRegsCeil =
              llvm::divideCeil(estRegs, minRegCount) * minRegCount;
          maxnregsPerPartition.push_back(estRegsCeil);
        }
        maxnregsPerPartition.push_back(0); // default warp group
        op.setActualRegisters(maxnregsPerPartition);
        return;
      }

      if (op.getTotalPartitionWarps() % numWarps != 0)
        return;

      // Group the partitions into warpgroups.
      SmallVector<WarpGroupPartition> orderedPartitions;
      for (auto [startId, partition, estRegs, numWarps] :
           llvm::zip(startIds, op.getPartitionRegions(), *regsAttr, arr))
        orderedPartitions.push_back({startId, partition, estRegs, numWarps});
      llvm::sort(orderedPartitions,
                 [&](auto lhs, auto rhs) { return lhs.startId < rhs.startId; });

      // Iterate over the partitions and assign them to warp groups. Determine
      // the maximum number of requested registers per warp group.
      SmallVector<WarpGroupInfo> warpGroups;
      for (auto [startId, partition, estRegs, numWarps] : orderedPartitions) {
        if (startId % numWarps == 0) {
          warpGroups.push_back(WarpGroupInfo{});
        }
        warpGroups.back().partitions.push_back(partition);
        // Round up the nearest multiple of minRegCount.
        int estRegsCeil = llvm::divideCeil(estRegs, minRegCount) * minRegCount;
        warpGroups.back().maxRequestedRegs =
            std::max<int>(warpGroups.back().maxRequestedRegs, estRegsCeil);
        warpGroups.back().numWarps += numWarps;
      }

      LLVM_DEBUG({
        LDBG() << "warpGroups info:";
        for (const WarpGroupInfo &wg : warpGroups) {
          LDBG() << "  numWarps: " << wg.numWarps;
          LDBG() << "  maxRequestedRegs: " << wg.maxRequestedRegs;
          for (Region *region : wg.partitions) {
            LDBG() << "  region: " << region->getRegionNumber();
          }
        }
      });

      // Generate setmaxnreg in each partition according to its warp group.
      SmallVector<int32_t> maxnregsPerPartition(1 + arr.size());
      for (const WarpGroupInfo &wg : warpGroups) {
        for (Region *region : wg.partitions) {
          maxnregsPerPartition[region->getRegionNumber()] = wg.maxRequestedRegs;
        }
      }

      // Set the register usage for the default warp group.
      maxnregsPerPartition.back() = 0;
      op.setActualRegisters(maxnregsPerPartition);
    });

    Builder b(&getContext());
    int totalNumWarps = isTleWarpSpecialize
                            ? (defaultNumWarps + maxExtraWarps)
                            : (defaultNumWarps + numExtraWarpGroups * numWarps);
    // In-place reuse partitions run on the kernel's own warps, so the launch
    // never needs more than the kernel's num_warps for them.
    if (hasInPlaceWarpReuse)
      totalNumWarps = std::max(totalNumWarps, numWarps);
    mod->setAttr(kTotalNumWarps, b.getI32IntegerAttr(totalNumWarps));
  }
};

} // namespace
