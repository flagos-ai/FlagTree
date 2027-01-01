//===----------------------------------------------------------------------===//
// TODO[dyq]: Pass Description
//===----------------------------------------------------------------------===//

#include "triton/Dialect/TritonXPU/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/Transforms/Passes.h"

#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SetVector.h"

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include <functional>

namespace mlir {
namespace triton {
namespace xpu {

#define GEN_PASS_DEF_TRITONXPULOOPGRID
#include "triton/Dialect/TritonXPU/Transforms/Passes.h.inc"

// Merge consecutive, independent programs only after proving their TTIR
// addresses. Keep the normal LoopGrid body for unsuitable runtime layouts.
// One slot is being consumed, the other can have one pending read.
bool emitDenseActivation(llvm::Module &m, int block, bool reversed,
                         bool multiplyInput) {
  llvm::Function *fn = nullptr;
  for (auto &f : m) {
    if (!f.isDeclaration()) {
      if (fn)
        return false;
      fn = &f;
    }
  }
  auto param = m.getFunction("llvm.xpu.load_param");
  auto core = m.getFunction("llvm.xpu.core_id");
  auto read = m.getFunction("llvm.xpu.gm2lm_v3");
  auto write = m.getFunction("llvm.xpu.lm2gm_v3");
  auto fence = m.getFunction("llvm.xpu.mfence.v2");
  if (!fn || !param || !core || !read || !write || !fence ||
      !fn->getReturnType()->isVoidTy() ||
      (fn->arg_size() != 5 && fn->arg_size() != 6) ||
      !m.getFunction("_ZN3xpu9vsigmoidfEDv16_f"))
    return false;
  for (unsigned i = 0; i < 2; ++i) {
    auto *ty = fn->getArg(i)->getType();
    if (!ty->isPointerTy() || ty->getPointerAddressSpace() != 1)
      return false;
  }
  for (unsigned i = 2; i < fn->arg_size(); ++i)
    if (!fn->getArg(i)->getType()->isIntegerTy(32))
      return false;

  auto &ctx = m.getContext();
  auto *fallback = &fn->getEntryBlock();
  auto *dispatch = llvm::BasicBlock::Create(ctx, "dense.check", fn, fallback);
  llvm::IRBuilder<> b(dispatch);
  auto make = [&](llvm::StringRef name) {
    return llvm::BasicBlock::Create(ctx, name, fn);
  };
  auto *init = make("dense.init");
  auto *body = make("dense.compute");
  auto *prefetch = make("dense.prefetch");
  auto *ready = make("dense.ready");
  auto *exit = make("dense.exit");
  auto c = [&](int n) { return b.getInt32(n); };
  auto *x = fn->getArg(reversed ? 1 : 0);
  auto *y = fn->getArg(reversed ? 0 : 1);
  unsigned g = fn->arg_size() - 3;
  auto *gx = fn->getArg(g);
  auto *n = b.CreateMul(gx, c(block));
  auto *step = b.CreateCall(param, {c(1)});
  auto *valid = b.CreateAnd(b.CreateICmpEQ(fn->getArg(g + 1), c(1)),
                            b.CreateICmpEQ(fn->getArg(g + 2), c(1)));
  valid = b.CreateAnd(valid, b.CreateICmpULE(gx, c(INT32_MAX / block)));
  if (g == 3)
    valid = b.CreateAnd(valid, b.CreateICmpSGE(fn->getArg(2), n));
  // 64 cores, two 2 KiB slots. Avoid setup costs on grids shorter than
  // two waves and keep incomplete tiles on the original masked path.
  constexpr int cores = 64, wide = 512, narrow = 256;
  auto *wideTiles = b.CreateUDiv(n, c(cores * wide));
  valid =
      b.CreateAnd(valid, b.CreateICmpUGE(wideTiles, b.CreateMul(step, c(2))));
  auto *whole = b.CreateICmpEQ(b.CreateAnd(n, c(cores * narrow - 1)), c(0));
  valid = b.CreateAnd(valid, whole);
  auto *px = b.CreatePtrToInt(x, b.getInt64Ty());
  auto *py = b.CreatePtrToInt(y, b.getInt64Ty());
  auto *size = b.CreateShl(b.CreateZExt(n, b.getInt64Ty()), 2);
  auto *separate = b.CreateAnd(b.CreateICmpUGE(b.CreateSub(px, py), size),
                               b.CreateICmpUGE(b.CreateSub(py, px), size));
  b.CreateCondBr(b.CreateAnd(valid, separate), init, fallback);
  b.SetInsertPoint(init);
  // Two half-width transfers cost slightly more than one wide one. Prefer
  // them when they eliminate a half-empty last wave on a short grid.
  auto *tail = b.CreateURem(wideTiles, step);
  auto *half = b.CreateAnd(b.CreateICmpNE(tail, c(0)),
                           b.CreateICmpULE(b.CreateMul(tail, c(2)), step));
  auto *shortGrid = b.CreateICmpULE(wideTiles, b.CreateMul(step, c(6)));
  auto *odd = b.CreateICmpNE(b.CreateAnd(n, c(cores * wide - 1)), c(0));
  auto *small = b.CreateOr(odd, b.CreateAnd(shortGrid, half));
  auto *width = b.CreateSelect(small, c(narrow), c(wide));
  auto *bytes = b.CreateMul(width, c(4));
  auto *limit =
      b.CreateSelect(small, b.CreateUDiv(n, c(cores * narrow)), wideTiles);
  auto *off = b.CreateMul(b.CreateCall(core), width);
  auto *chunk = b.CreateMul(width, c(cores));
  auto *slots = b.CreateAlloca(b.getFloatTy(), c(2 * wide), "dense.slots");
  slots->setAlignment(llvm::Align(64));
  auto *second = b.CreateGEP(b.getFloatTy(), slots, c(wide));
  auto gm = [&](llvm::Value *p, llvm::Value *id) {
    auto *idx = b.CreateAdd(b.CreateMul(id, chunk), off);
    return b.CreateGEP(b.getFloatTy(), p, idx);
  };
  auto wait = [&]() { b.CreateCall(fence, {c(1)}); };
  auto issue = [&](llvm::Value *id, llvm::Value *dst) {
    b.CreateCall(read, {dst, gm(x, id), c(0), bytes});
  };
  auto *first = b.CreateCall(param, {c(0)});
  issue(first, slots);
  wait();
  b.CreateBr(body);
  b.SetInsertPoint(body);
  auto *id = b.CreatePHI(b.getInt32Ty(), 2);
  auto *cur = b.CreatePHI(b.getPtrTy(), 2);
  auto *other = b.CreatePHI(b.getPtrTy(), 2);
  id->addIncoming(first, init);
  cur->addIncoming(slots, init);
  other->addIncoming(second, init);
  auto *next = b.CreateAdd(id, step);
  auto *more = b.CreateICmpULT(next, limit);
  b.CreateCondBr(more, prefetch, ready);
  b.SetInsertPoint(prefetch);
  issue(next, other);
  b.CreateBr(ready);
  b.SetInsertPoint(ready);
  auto compute =
      m.getOrInsertFunction("__xpu_vsigmoidf_lm", b.getVoidTy(), b.getPtrTy(),
                            b.getInt32Ty(), b.getInt32Ty());
  b.CreateCall(compute, {cur, width, c(multiplyInput)});
  wait();
  b.CreateCall(write, {gm(y, id), cur, c(0), bytes});
  wait();
  id->addIncoming(next, ready);
  cur->addIncoming(other, ready);
  other->addIncoming(cur, ready);
  b.CreateCondBr(more, body, exit);
  b.SetInsertPoint(exit);
  b.CreateRetVoid();
  return true;
}

struct TritonXPULoopGrid
    : public impl::TritonXPULoopGridBase<TritonXPULoopGrid> {

  using impl::TritonXPULoopGridBase<TritonXPULoopGrid>::TritonXPULoopGridBase;

  static unsigned int constexpr TRITON_PROGRAM_INFO_ARG_COUNT = 3;

  Value ceilDiv(OpBuilder &builder, Location loc, Value lhs, Value rhs) {
    auto c1 = builder.create<arith::ConstantIntOp>(loc, lhs.getType(), 1);
    auto sub = builder.create<arith::SubIOp>(loc, rhs, c1);
    auto add = builder.create<arith::AddIOp>(loc, lhs, sub);
    auto div = builder.create<arith::DivSIOp>(loc, add, rhs);
    return div.getResult();
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    m.walk([&](triton::FuncOp func) {
      OpBuilder b(func);

      auto i32Ty = b.getI32Type();
      auto origFuncType = func.getFunctionType();
      auto origInputTypes = origFuncType.getInputs();
      SmallVector<Type> newInputTypes(origInputTypes.begin(),
                                      origInputTypes.end());
      newInputTypes.append(TRITON_PROGRAM_INFO_ARG_COUNT, i32Ty);

      auto newFuncType =
          b.getFunctionType(newInputTypes, origFuncType.getResults());

      func.setType(newFuncType);

      auto &body = func.getBody().front();
      for (unsigned int i = 0; i < TRITON_PROGRAM_INFO_ARG_COUNT; i++) {
        body.addArgument(i32Ty, func.getLoc());
      }

      // Filter operations based on the condition
      SmallVector<Operation *> operations;
      for (auto &op : body.getOperations()) {
        if (!isa<triton::ReturnOp>(op)) {
          operations.push_back(&op);
        }
      }

      b.setInsertionPoint(&body, body.begin());
      auto loc = b.getUnknownLoc();
      auto idxTy = b.getIndexType();
      auto argIdx = func.getNumArguments() - TRITON_PROGRAM_INFO_ARG_COUNT;
      auto idxCluster = b.create<triton::xpu::GetClusterIdOp>(loc, i32Ty);
      auto numCluster = b.create<triton::xpu::GetNumClusterOp>(loc, i32Ty);
      auto gridX = func.getArgument(argIdx + 0);
      auto gridY = func.getArgument(argIdx + 1);
      auto gridZ = func.getArgument(argIdx + 2);
      auto gridXY = b.create<arith::MulIOp>(loc, gridX, gridY);
      auto gridXYZ = b.create<arith::MulIOp>(loc, gridXY, gridZ);
      auto numProgramsPerCluster = ceilDiv(b, loc, gridXYZ, numCluster);
      Value lower = b.create<arith::IndexCastOp>(loc, idxTy, idxCluster);
      Value upper = b.create<arith::IndexCastOp>(loc, idxTy, gridXYZ);
      Value step = b.create<arith::IndexCastOp>(loc, idxTy, numCluster);
      // Simulated updates to a shared extremum must see the previous store.
      // Give cluster zero all program ids and the others an empty range.
      //   before: scf.for %pid = %cluster to %grid step %clusters
      //   after:  scf.for %pid = 0 to select(%cluster == 0, %grid, 0) step 1
      if (func->removeAttr("triton_xpu.serial_grid")) {
        lower = b.create<arith::ConstantIndexOp>(loc, 0);
        auto zero = b.create<arith::ConstantIntOp>(loc, 0, 32);
        auto first = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                             idxCluster, zero);
        upper = b.create<arith::SelectOp>(loc, first, upper, lower);
        step = b.create<arith::ConstantIndexOp>(loc, 1);
      }
      auto loopGrid = b.create<scf::ForOp>(loc, lower, upper, step);

      // Determine which top-level ops must stay OUTSIDE the grid-stride loop.
      // Cluster-shared SM staging (tle_copy_g2l into a scope=smem local_alloc)
      // is loop-invariant: it copies the same GM data (loop-invariant desc,
      // constant offsets) into per-cluster SM, which persists across all
      // grid-stride iterations. If it were moved inside the loop it would
      // re-stage on every iteration -- wasting DMA and (without a leading
      // barrier) racing the previous iteration's SM reads ("sm rdwr conflict").
      // So hoist the staging copy, its smem alloc, and their memory-effect-free
      // operand cone (constants / index math) to before the loop => staged ONCE
      // per cluster. Pure LM kernels have no smem copy => hoistSet stays empty
      // => behaviour is byte-identical to before.
      llvm::SetVector<Operation *> hoistSet;
      // Collect the defining cone of `v` inside the loop body into `cone`.
      // Reject memory effects and values that depend on the loop's program ID.
      // Moving an op out while leaving an operand inside would break dominance.
      std::function<bool(Value, llvm::SetVector<Operation *> &)> collectCone =
          [&](Value v, llvm::SetVector<Operation *> &cone) -> bool {
        Operation *def = v.getDefiningOp();
        if (!def || def->getBlock() != &body)
          return true; // block arg or not a top-level body op: already
                       // dominates.
        if (hoistSet.contains(def) || cone.contains(def))
          return true;
        if (!isMemoryEffectFree(def) || isa<triton::GetProgramIdOp>(def))
          return false;
        cone.insert(def);
        for (Value operand : def->getOperands())
          if (!collectCone(operand, cone))
            return false;
        return true;
      };
      for (Operation *op : operations) {
        auto copy = dyn_cast<triton::xpu::TLECopyGlobalToLocalOp>(op);
        if (!copy)
          continue;
        Operation *dstDef = copy.getDstBuffer().getDefiningOp();
        if (!dstDef)
          continue;
        auto scope = dstDef->getAttrOfType<StringAttr>("xpu.mem_scope");
        if (!scope || scope.getValue() != "smem")
          continue;
        // The staging copy and its smem alloc are hoisted by construction;
        // everything they depend on must come from a PURE cone. If anything is
        // impure, keep this copy in the loop: still correct (it re-stages every
        // iteration, and the lowering's leading mfence + barrier makes that
        // race-free), just slower.
        llvm::SetVector<Operation *> cone;
        if (dstDef->getBlock() == &body)
          cone.insert(dstDef);
        bool hoistable = true;
        for (Value operand : copy->getOperands())
          hoistable &= collectCone(operand, cone);
        for (Value operand : dstDef->getOperands())
          hoistable &= collectCone(operand, cone);
        if (!hoistable)
          continue;
        hoistSet.insert(cone.begin(), cone.end());
        hoistSet.insert(copy);
      }

      for (auto op : operations) {
        if (hoistSet.contains(op))
          op->moveBefore(loopGrid); // stays before the loop: staged ONCE.
        else
          op->moveBefore(loopGrid.getBody()->getTerminator());
      }

      b.setInsertionPointToStart(loopGrid.getBody());
      Value index =
          b.create<arith::IndexCastOp>(loc, i32Ty, loopGrid.getInductionVar());
      auto pidZ = b.create<arith::RemSIOp>(loc, index, gridZ);
      index = b.create<arith::DivSIOp>(loc, index, gridZ);
      auto pidY = b.create<arith::RemSIOp>(loc, index, gridY);
      auto pidX = b.create<arith::DivSIOp>(loc, index, gridY);

      SmallVector<Value, 4> programId{pidX, pidY, pidZ};
      func.walk([&](triton::GetProgramIdOp op) {
        op.replaceAllUsesWith(programId[op.getAxisAsInt()]);
      });
      func.walk([&](triton::GetNumProgramsOp op) {
        op.replaceAllUsesWith(func.getArgument(argIdx + op.getAxisAsInt()));
      });
      func.walk([&](XPUPrintOp op) {
        OpBuilder replacer(op);
        Value outerIdx = replacer.create<arith::ExtSIOp>(
            op.getLoc(), replacer.getI64Type(), index);
        op->setOperand(3, outerIdx);
      });
    });
  }
};

} // namespace xpu
} // namespace triton
} // namespace mlir
