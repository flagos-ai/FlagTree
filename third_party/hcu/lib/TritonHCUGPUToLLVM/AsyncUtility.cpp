#include "AsyncUtility.h"

#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "TargetInfo.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir::triton::HCU {
namespace {
constexpr const char *syncedViaAsyncWaitAttrName =
    "ttg.hcug.syncedViaAsyncWait";
// Traverses the def-chain including control flow of the token and returns true
// if all defining operations are an AsyncWait
bool comesFromAsyncWait(Value token) {
  if (auto defOp = token.getDefiningOp()) {
    return isa<triton::gpu::AsyncWaitOp, hcugpu::AsyncWaitOp>(defOp);
  }

  auto blockArg = dyn_cast<BlockArgument>(token);
  // If the token has no defining op and is not an BlockArgument bail out
  if (!blockArg) {
    return false;
  }

  auto block = blockArg.getOwner();
  auto argId = blockArg.getArgNumber();

  auto destOperandFromAsyncWait = [argId](auto &&operands) {
    assert(argId < operands.size());
    return comesFromAsyncWait(operands[argId]);
  };

  // Check all predecessor block's terminator and follow the passed value at
  // argId to see if they are immediately an AsyncWait.
  for (auto *pred : block->getPredecessors()) {
    auto terminator = pred->getTerminator();
    if (auto br = dyn_cast<BranchOpInterface>(terminator)) {
      for (auto successor : llvm::enumerate(br->getSuccessors())) {
        if (block != successor.value())
          continue;
        auto operands = br.getSuccessorOperands(successor.index());
        if (!destOperandFromAsyncWait(operands))
          return false;
      }
    } else {
      return false;
    }
  }
  return true;
}
} // namespace

void addLocalBarrierAfterAmdGpuAsyncWait(ModuleOp mod) {
  auto *ctx = mod->getContext();

  SmallVector<hcugpu::AsyncWaitOp> waits;
  mod->walk([&waits](hcugpu::AsyncWaitOp waitOp) { waits.push_back(waitOp); });

  IRRewriter builder(mod.getContext());
  for (auto waitOp : waits) {
    // Explicit WS separates transport completion from the CTA hand-off.
    if (mod->hasAttr("ttg.hcu.explicit-ws") &&
        waitOp->getParentOfType<gpu::WarpSpecializeOp>())
      continue;
    if (isa<mlir::gpu::BarrierOp, gpu::LocalBarrierOp>(waitOp->getNextNode()))
      continue;

    builder.setInsertionPointAfter(waitOp);
    builder.create<triton::gpu::LocalBarrierOp>(waitOp->getLoc());
  }
  SmallVector<gpu::LocalLoadOp> explicitLoopLoads;
  mod.walk([&](gpu::LocalLoadOp load) {
    if (mod->hasAttr("ttg.hcu.explicit-ws") &&
        load->getParentOfType<gpu::WarpSpecializeOp>())
      return;
    if (load->hasAttr("tle.explicit_async_loop_load"))
      explicitLoopLoads.push_back(load);
  });
  for (auto load : explicitLoopLoads) {
    // The coalesced producer and the consumer can assign bytes to different
    // warps. Finish every LDS read before another warp starts the next copy
    // into the same loop-local buffer; the pre-load wait only orders writes.
    if (!isa<mlir::gpu::BarrierOp, gpu::LocalBarrierOp>(load->getNextNode())) {
      builder.setInsertionPointAfter(load);
      builder.create<gpu::LocalBarrierOp>(load.getLoc());
    }
    load->removeAttr("tle.explicit_async_loop_load");
  }
}

void annotateLocalLoadsSyncedViaAsyncWait(ModuleOp mod) {
  auto *ctx = mod->getContext();

  mod->walk([&](Operation *op) {
    TypeSwitch<Operation *, void>(op)
        .Case<triton::gpu::LocalLoadOp,
              triton::hcugpu::LocalLoadPackedTransposedOp>([&](auto loadOp) {
          if (loadOp->hasAttr(syncedViaAsyncWaitAttrName))
            return;
          Value token = loadOp.getToken();
          bool isSyncedViaAsyncWait = token && comesFromAsyncWait(token);
          loadOp->setAttr(syncedViaAsyncWaitAttrName,
                          BoolAttr::get(ctx, isSyncedViaAsyncWait));
        });
  });
}

bool isSyncedViaAsyncWait(Operation *op) {
  assert(op);

  auto attr = op->getAttr(syncedViaAsyncWaitAttrName);
  if (!attr) {
    op->emitRemark("has no async sync information attached to it which "
                   "might negatively affect performance. Run "
                   "annotateLocalLoadSyncedViaAsyncWait first");
    return false;
  }
  return cast<BoolAttr>(attr).getValue();
}

namespace {
LLVM::AliasScopeDomainAttr getLoadScopeDomain(MLIRContext *ctx) {
  Builder b(ctx);
  return b.getAttr<LLVM::AliasScopeDomainAttr>(
      b.getStringAttr("hcug.AsyncOps"),
      b.getStringAttr(
          "Domain to hold alias scopes to specify aliasing information between "
          "AsyncCopyGlobalToLocal, BufferLoadToLocal and LocalLoad ops"));
}

LLVM::AliasScopeAttr getAsyncCopyScope(MLIRContext *ctx) {
  Builder b(ctx);
  auto name = b.getStringAttr("hcug.AsyncCopies");
  auto desc = b.getStringAttr(
      "Scope containing all AsyncCopyGlobalToLocal and BufferLoadToLocal ops");
  return b.getAttr<LLVM::AliasScopeAttr>(name, getLoadScopeDomain(ctx), desc);
}

LLVM::AliasScopeAttr getLoadCopyScope(MLIRContext *ctx) {
  Builder b(ctx);
  auto name = b.getStringAttr("hcug.LocalLoads");
  auto desc = b.getStringAttr("Scope containing all LocalLoad ops");
  return b.getAttr<LLVM::AliasScopeAttr>(name, getLoadScopeDomain(ctx), desc);
}
} // namespace

void addAsyncCopyAliasScope(LLVM::AliasAnalysisOpInterface directToLdsOp) {
  auto ctx = directToLdsOp->getContext();
  Builder b(ctx);
  directToLdsOp.setAliasScopes(b.getArrayAttr(getAsyncCopyScope(ctx)));
}

void addLocalLoadNoAliasScope(Operation *localLoadOp,
                              LLVM::AliasAnalysisOpInterface llLoadOp) {
  if (!localLoadOp->hasTrait<OpTrait::LocalLoadTrait>())
    return;
  if (!isSyncedViaAsyncWait(localLoadOp))
    return;

  return addLocalLoadNoAliasScope(llLoadOp);
}

void addLocalLoadNoAliasScope(LLVM::AliasAnalysisOpInterface llLoadOp) {
  auto ctx = llLoadOp->getContext();

  // Do not alias with AsyncCopies
  auto noAliasScopes = ArrayAttr::get(ctx, getAsyncCopyScope(ctx));
  llLoadOp.setNoAliasScopes(noAliasScopes);

  // Add to different scope as ops without any scope alias with everything
  auto aliasScopes = ArrayAttr::get(ctx, getLoadCopyScope(ctx));
  llLoadOp.setAliasScopes(aliasScopes);
}

unsigned
fitToValidDirectToLdsVecSize(unsigned maxVecSize, unsigned elemBitwidth,
                             const triton::HCU::TargetInfo &targetInfo) {
  while (maxVecSize > 0 && !targetInfo.supportsDirectToLdsLoadBitWidth(
                               maxVecSize * elemBitwidth)) {
    maxVecSize /= 2;
  }
  return maxVecSize;
}

} // namespace mlir::triton::HCU
