#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "TritonHCUGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/Sys/GetEnv.hpp"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"
#include <optional>

namespace mlir {

#define GEN_PASS_DEF_TRITONHCUGPUOPTIMIZEFP8STAGING
#include "TritonHCUGPUTransforms/Passes.h.inc"

namespace {
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace hcugpu = mlir::triton::hcugpu;

// Prove offset(row,k) = uniform + row_term(row) + k. The hardware
// permutation must stay within a single row of the blocked encoding.
static bool hasLinearRow(hcugpu::BufferLoadToLocalOp copy, bool extended) {
  auto ty = cast<RankedTensorType>(copy.getOffsets().getType());
  auto blocked = dyn_cast<ttg::BlockedEncodingAttr>(ty.getEncoding());
  auto shared = dyn_cast<ttg::SwizzledSharedEncodingAttr>(
      copy.getDest().getType().getEncoding());
  if (!blocked || !shared || ty.getRank() != 2 || copy.getMask() ||
      !ty.getElementType().isInteger(32) ||
      (shared.getVec() != 16 && (!extended || shared.getVec() != 8)) ||
      blocked.getOrder() != shared.getOrder())
    return false;
  unsigned k = blocked.getOrder()[0];
  int64_t width = ty.getDimSize(k);
  if (width != 128 && (!extended || (width != 64 && width != 256)))
    return false;
  unsigned vec = copy.getContiguity();
  if (vec != 16 && (!extended || (vec != 4 && vec != 8)))
    return false;
  // One full K row per lane group. XOR only permutes vector
  // fragments within that group, so the source row base is invariant.
  unsigned lanes = width / vec;
  if (vec > shared.getVec() ||
      // A subgroup XOR (e.g. 16 of 32 lane positions) also stays
      // within a row. Both the row and phase counts are powers of two.
      shared.getMaxPhase() > width / shared.getVec() ||
      shared.getPerPhase() != (width == 64 ? 2u : 1u) ||
      blocked.getSizePerThread()[k] != vec ||
      blocked.getSizePerThread()[1 - k] != 1 ||
      blocked.getThreadsPerWarp()[k] != lanes ||
      blocked.getThreadsPerWarp()[1 - k] != 64 / lanes ||
      blocked.getWarpsPerCTA()[k] != 1 ||
      ty.getDimSize(1 - k) % ((64 / lanes) * blocked.getWarpsPerCTA()[1 - k]))
    return false;
  // Strip CTA and K-step offsets. Either operand may be a uniform
  // splat after canonicalization, including nested sums on the B side.
  auto inner = copy.getOffsets().getDefiningOp<arith::AddIOp>();
  while (inner) {
    if (inner.getLhs().getDefiningOp<tt::SplatOp>())
      inner = inner.getRhs().getDefiningOp<arith::AddIOp>();
    else if (inner.getRhs().getDefiningOp<tt::SplatOp>())
      inner = inner.getLhs().getDefiningOp<arith::AddIOp>();
    else
      break;
  }
  if (!inner)
    return false;
  auto row = inner.getLhs().getDefiningOp<tt::BroadcastOp>();
  auto col = inner.getRhs().getDefiningOp<tt::BroadcastOp>();
  if (row && col && col.getSrc().getType().getDimSize(k) == 1)
    std::swap(row, col);
  if (!row || !col || row.getSrc().getType().getDimSize(k) != 1)
    return false;
  auto expand = col.getSrc().getDefiningOp<tt::ExpandDimsOp>();
  return expand && expand.getAxis() == 1 - k &&
         col.getSrc().getType().getDimSize(k) == width &&
         expand.getSrc().getDefiningOp<tt::MakeRangeOp>();
}

// The general address proof excludes a fallback value. For a proven single
// slot we also support the original, narrower 128-byte row / 16-byte vector
// case. In both cases the load must be unmasked.
static void markLinearRow(hcugpu::BufferLoadToLocalOp copy, bool singleSlot) {
  if (!isa<Float8E4M3FNType>(copy.getDest().getType().getElementType()))
    return;
  if (!singleSlot && copy.getOther())
    return;
  if (hasLinearRow(copy, /*extended=*/!singleSlot))
    copy->setAttr("hcug.linear_row", UnitAttr::get(copy.getContext()));
}

struct StagingRing {
  ttg::LocalAllocOp alloc;
  ttg::MemDescIndexOp initial;
  ttg::MemDescIndexOp next;
};

// A prologue copy initializes the first view, each iteration yields the
// next one, and a final local load drains the loop result. Both views must
// belong to the same private allocation, with no escaping aliases.
static std::optional<StagingRing>
matchStagingRing(scf::ForOp loop, hcugpu::BufferLoadToLocalOp copy,
                 ttg::LocalLoadOp read) {
  auto arg = dyn_cast<BlockArgument>(read->getOperand(0));
  if (!arg || arg.getOwner() != loop.getBody() || !arg.hasOneUse() ||
      arg.getArgNumber() == 0)
    return std::nullopt;
  unsigned i = arg.getArgNumber() - 1;
  auto view = copy.getDest().getDefiningOp<ttg::MemDescIndexOp>();
  auto init = loop.getInitArgs()[i].getDefiningOp<ttg::MemDescIndexOp>();
  if (!view || !init || view.getSrc() != init.getSrc() ||
      loop.getBody()->getTerminator()->getOperand(i) != copy.getDest() ||
      !loop.getResult(i).hasOneUse() ||
      !isa<ttg::LocalLoadOp>(*loop.getResult(i).getUsers().begin()))
    return std::nullopt;
  auto alloc = view.getSrc().getDefiningOp<ttg::LocalAllocOp>();
  if (!alloc || alloc->getNumOperands())
    return std::nullopt;
  for (auto *user : view.getSrc().getUsers())
    if (user != view && user != init && !isa<ttg::LocalDeallocOp>(user))
      return std::nullopt;
  if (!copy.getDest().hasNUses(2) || !init->getResult(0).hasNUses(2))
    return std::nullopt;
  for (auto *user : init->getUsers())
    if (user != loop) {
      auto first = dyn_cast<hcugpu::BufferLoadToLocalOp>(user);
      if (!first || first.getMask() || first.getContiguity() != 16 ||
          first->getBlock() != loop->getBlock() ||
          !first->isBeforeInBlock(loop))
        return std::nullopt;
    }
  auto ty = cast<ttg::MemDescType>(view.getSrc().getType());
  auto shape = ty.getShape();
  if (shape.size() != 3 || shape[0] != 2 || shape != ty.getAllocShape() ||
      !isa<Float8E4M3FNType>(ty.getElementType()) ||
      !isa<ttg::SwizzledSharedEncodingAttr>(ty.getEncoding()))
    return std::nullopt;
  return StagingRing{alloc, init, view};
}

static void collapseRing(StagingRing ring) {
  Value buffer = ring.alloc->getResult(0);
  auto ty = cast<ttg::MemDescType>(buffer.getType());
  SmallVector<int64_t> shape(ty.getShape());
  shape[0] = 1;
  buffer.setType(ttg::MemDescType::get(shape, ty.getElementType(),
                                       ty.getEncoding(), ty.getMemorySpace(),
                                       ty.getMutableMemory()));
  OpBuilder b(ring.alloc);
  auto zero = arith::ConstantIntOp::create(b, ring.alloc.getLoc(), 0, 32);
  ring.initial->setOperand(1, zero);
  ring.next->setOperand(1, zero);
}

// Fold the shared rings of a uniform GEMM, including one private operand.
// Keep the existing wait for RAW and release slots after all shared reads.
static void trySingleSlot(scf::ForOp loop) {
  if (!isa<tt::FuncOp>(loop->getParentOp()))
    return;
  SmallVector<hcugpu::BufferLoadToLocalOp> copies;
  SmallVector<ttg::LocalLoadOp> reads;
  hcugpu::AsyncWaitOp wait;
  tt::DotOp dot;
  hcugpu::BufferLoadOp direct;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto w = dyn_cast<hcugpu::AsyncWaitOp>(op)) {
      if (wait || w.getNumInst() != 0)
        return;
      wait = w;
    } else if (auto c = dyn_cast<hcugpu::BufferLoadToLocalOp>(op))
      copies.push_back(c);
    else if (auto r = dyn_cast<ttg::LocalLoadOp>(op))
      reads.push_back(r);
    else if (auto ld = dyn_cast<hcugpu::BufferLoadOp>(op)) {
      if (direct || ld.getMask() || !ld->hasOneUse())
        return;
      direct = ld;
    } else if (auto d = dyn_cast<tt::DotOp>(op)) {
      if (dot)
        return;
      dot = d;
    } else if (!isa<ttg::AsyncCommitGroupOp>(op) && !isPure(&op))
      return;
  }
  if (!wait || !dot || reads.size() != copies.size() ||
      reads.size() != (direct ? 1u : 2u))
    return;
  // Accept only the private dot operand or its loop-carried prefetch.
  if (direct) {
    Value v = direct.getResult();
    auto yield = loop.getBody()->getTerminator();
    if (*v.getUsers().begin() == yield) {
      unsigned idx = v.use_begin()->getOperandNumber();
      v = loop.getRegionIterArg(idx);
    }
    if (!v.hasOneUse())
      return;
    auto cvt = dyn_cast<ttg::ConvertLayoutOp>(*v.getUsers().begin());
    if (!cvt || !cvt->hasOneUse() ||
        *cvt->getUsers().begin() != dot.getOperation())
      return;
  }
  // Prove all rings legal before modifying any allocation.
  SmallVector<StagingRing, 2> rings;
  for (auto [copy, read] : llvm::zip(copies, reads)) {
    if (!wait->isBeforeInBlock(copy) || !copy->isBeforeInBlock(dot) ||
        read->getNumOperands() != 2 ||
        read->getOperand(1) != wait->getResult(0) || !read->hasOneUse() ||
        *read->getUsers().begin() != dot.getOperation() || copy.getMask() ||
        copy.getContiguity() != 16)
      return;
    auto ring = matchStagingRing(loop, copy, read);
    if (!ring || (!rings.empty() && rings.front().alloc == ring->alloc))
      return;
    rings.push_back(*ring);
  }

  for (auto ring : rings)
    for (auto view : {ring.next, ring.initial})
      for (Operation *op : view->getUsers())
        if (auto copy = dyn_cast<hcugpu::BufferLoadToLocalOp>(op))
          markLinearRow(copy, /*singleSlot=*/true);

  for (auto ring : rings)
    collapseRing(ring);

  // All waves must finish reading the old panel before any overwrites it.
  Operation *last = wait;
  for (auto read : reads) {
    read->moveAfter(last);
    last = read;
  }
  OpBuilder b(loop.getContext());
  b.setInsertionPointAfter(last);
  gpu::BarrierOp::create(b, loop.getLoc());
}

// Estimate conflicts for ordinary vector reads only, not matrix reads.
static void dumpBankConflicts(ttg::LocalLoadOp read) {
  auto src = read.getSrc().getType();
  auto dst = read.getType();
  auto enc = dyn_cast_or_null<ttg::DotOperandEncodingAttr>(dst.getEncoding());
  auto sw =
      dyn_cast_or_null<ttg::SwizzledSharedEncodingAttr>(src.getEncoding());
  if (!enc || !sw || dst.getRank() != 2 || src.getRank() != 2 ||
      ttg::getNumCTAs(sw) != 1 || !isa<Float8E4M3FNType>(dst.getElementType()))
    return;
  auto reg = ttg::toLinearLayout(dst);
  auto shared = ttg::toLinearLayout(src);
  int cost = ttg::bankConflictsMemDesc(reg, shared, 8);
  llvm::errs() << "HCU_GEMM_LDS operand=" << enc.getOpIdx()
               << " vector_bank_conflicts=" << cost << " encoding=" << sw
               << "\n";
}

// Count physical slots at FP8 copy destinations, independently of numStages.
// 0 means no FP8 direct-to-LDS copy. -1 means mixed or unknown depth.
static int32_t getFP8LdsSlots(ModuleOp module) {
  int32_t slots = 0;
  module.walk([&](hcugpu::BufferLoadToLocalOp copy) {
    auto dst = copy.getDest();
    if (!isa<Float8E4M3FNType>(dst.getType().getElementType()))
      return;
    auto view = dst.getDefiningOp<ttg::MemDescIndexOp>();
    if (!view || view.getSrc().getType().getRank() != 3) {
      slots = -1;
      return;
    }
    auto depth = view.getSrc().getType().getShape().front();
    slots = !slots || slots == depth ? depth : -1;
  });
  return slots;
}

} // namespace

struct TritonHCUGPUOptimizeFP8StagingPass
    : impl::TritonHCUGPUOptimizeFP8StagingBase<
          TritonHCUGPUOptimizeFP8StagingPass> {
  using Base::Base;

  void runOnOperation() override {
    if (archGenerationName != "gfx938")
      return;

    ModuleOp module = getOperation();
    if (tt::tools::getBoolEnv("HCU_DUMP_GEMM_PLAN"))
      module.walk([](ttg::LocalLoadOp read) { dumpBankConflicts(read); });

    if (bufferMode != "default" && bufferMode != "sync" &&
        bufferMode != "single" && bufferMode != "double" &&
        !bufferMode.getValue().empty()) {
      module.emitError("invalid FP8 GEMM buffer mode: ")
          << bufferMode.getValue();
      return signalPassFailure();
    }

    if (bufferMode == "single" || bufferMode == "double") {
      // Fold addresses independently of the number of LDS slots.
      module.walk([](hcugpu::BufferLoadToLocalOp copy) {
        markLinearRow(copy, /*singleSlot=*/false);
      });
      if (numStages == 2 && bufferMode == "single")
        module.walk([](scf::ForOp loop) { trySingleSlot(loop); });
    }

    module->setAttr(
        "hcug.fp8_lds_slots",
        Builder(module.getContext()).getI32IntegerAttr(getFP8LdsSlots(module)));
  }
};

} // namespace mlir
