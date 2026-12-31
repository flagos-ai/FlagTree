#include "TritonHCUGPUToLLVM/MembarUtility.h"
#include "AsyncUtility.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include <cstdint>

namespace mlir::triton::HCU {
namespace {
// A whole allocation may back many disjoint LDS slots. Prove separation
// for direct writes only. A common SSA base plus different offsets alone
// is insufficient: the base can differ across waves or loop iterations.
// With a power-of-two stride, the low bits identify the slot even then.
struct SlotBits {
  uint32_t mask;
  uint32_t value;
};

SlotBits knownSlotBits(Value index) {
  llvm::APInt c;
  if (!index.getType().isInteger(32))
    return {0, 0};
  if (matchPattern(index, m_ConstantInt(&c)))
    return {UINT32_MAX, static_cast<uint32_t>(c.getZExtValue())};

  uint32_t offset = 0;
  if (auto add = index.getDefiningOp<arith::AddIOp>()) {
    if (!matchPattern(add.getRhs(), m_ConstantInt(&c)))
      return {0, 0};
    offset = c.getZExtValue();
    index = add.getLhs();
  }
  auto mul = index.getDefiningOp<arith::MulIOp>();
  if (!mul || !matchPattern(mul.getRhs(), m_ConstantInt(&c)) ||
      !c.isPowerOf2())
    return {0, 0};
  return {static_cast<uint32_t>(c.getZExtValue() - 1), offset};
}

bool disjointCopySlots(Operation *lhs, Operation *rhs) {
  auto a = dyn_cast<hcugpu::BufferLoadToLocalOp>(lhs);
  auto b = dyn_cast<hcugpu::BufferLoadToLocalOp>(rhs);
  if (!a || !b || lhs->getBlock() != rhs->getBlock() ||
      !lhs->getParentOfType<gpu::WarpSpecializeOp>())
    return false;
  auto mod = lhs->getParentOfType<ModuleOp>();
  if (!mod || !mod->hasAttr("ttg.hcu.explicit-ws"))
    return false;
  auto x = a.getDest().getDefiningOp<gpu::MemDescIndexOp>();
  auto y = b.getDest().getDefiningOp<gpu::MemDescIndexOp>();
  if (!x || !y || x.getSrc() != y.getSrc() || x.getType() != y.getType())
    return false;
  auto p = knownSlotBits(x.getIndex());
  auto q = knownSlotBits(y.getIndex());
  return ((p.value ^ q.value) & p.mask & q.mask) != 0;
}

// Returns true if one of the operands is a LocalLoad synced via AsyncWait.
bool filterAsyncLocalLoadsDependencies(Operation *op1, Operation *op2) {
  auto isAsyncLoad = [](Operation *op) {
    return llvm::isa<triton::gpu::AsyncCopyGlobalToLocalOp,
                     triton::hcugpu::MatrixLoadToLocalOp,
                     triton::hcugpu::BufferLoadToLocalOp>(op);
  };
  auto isLocalLoadWithAsyncWaitToken = [](Operation *op) {
    auto localLoad = llvm::dyn_cast<triton::gpu::LocalLoadOp>(op);
    return localLoad && isSyncedViaAsyncWait(localLoad);
  };

  // Early return if neither or both operands are an AsyncLoad
  if (isAsyncLoad(op1) == isAsyncLoad(op2)) {
    return false;
  }

  return isLocalLoadWithAsyncWaitToken(op1) ||
         isLocalLoadWithAsyncWaitToken(op2);
};

bool filterLDSMemoryBarriersDependencies(Operation *op1, Operation *op2) {
  auto isLDSMemoryBarrierOp = [](Operation *op) {
    return llvm::isa<triton::hcugpu::InitBarrierOp,
                     triton::hcugpu::ArriveBarrierOp,
                     triton::hcugpu::AsyncCopyMbarrierArriveOp,
                     triton::hcugpu::WaitBarrierOp>(op);
  };

  return (isLDSMemoryBarrierOp(op1) && isLDSMemoryBarrierOp(op2));
}
} // namespace

bool membarFilter(Operation *op1, Operation *op2) {
  return (disjointCopySlots(op1, op2) ||
          filterAsyncLocalLoadsDependencies(op1, op2) ||
          filterLDSMemoryBarriersDependencies(op1, op2));
}
} // namespace mlir::triton::HCU
