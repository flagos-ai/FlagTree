#include "TritonHCUGPUToLLVM/LLVMModuleTransforms.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Module.h"

namespace mlir::triton::HCU {
// Run after LLVM optimization and only for the affected native compiler.
unsigned preserveLdsBarrierOrder(llvm::Module *module,
                                 const std::string &arch) {
  if (arch != "gfx936")
    return 0;
  auto *type = llvm::FunctionType::get(
      llvm::Type::getVoidTy(module->getContext()), false);
  auto *fence = llvm::InlineAsm::get(type, "", "~{memory}", true);
  unsigned count = 0;
  for (auto &fn : *module)
    for (auto &block : fn)
      for (auto &inst : block) {
        auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
        auto *callee = call ? call->getCalledFunction() : nullptr;
        if (!callee || callee->getName() != "llvm.amdgcn.s.barrier")
          continue;
        llvm::IRBuilder<> builder(call);
        builder.SetCurrentDebugLocation(call->getDebugLoc());
        builder.CreateCall(fence);
        ++count;
      }
  return count;
}
// Preserve independently proved scalar descriptor indices after LLVM O3.
// Do not scalarize pointer bits or infer uniformity from a tensor/launch shape.
// DTK DAG selection can discard the x2 byte scale of a prefetched buffer
// load. Protect its element offset after LLVM optimization: earlier freezes
// are propagated away by LLVM 22 before the module reaches DTK.
unsigned preserveBufferLoadByteOffsets(llvm::Module *module,
                                       const std::string &arch) {
  if (arch != "gfx936")
    return 0;
  llvm::SmallSetVector<llvm::BinaryOperator *, 16> shifts;
  for (auto &fn : *module) {
    if (fn.getCallingConv() != llvm::CallingConv::AMDGPU_KERNEL)
      continue;
    for (auto &block : fn)
      for (auto &inst : block) {
        auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
        auto *callee = call ? call->getCalledFunction() : nullptr;
        if (!callee ||
            !callee->getName().starts_with(
                "llvm.amdgcn.raw.ptr.buffer.load.") ||
            callee->getName().starts_with(
                "llvm.amdgcn.raw.ptr.buffer.load.lds"))
          continue;
        llvm::SmallVector<llvm::Value *, 4> offsets{call->getArgOperand(1)};
        while (!offsets.empty()) {
          auto *offset = offsets.pop_back_val();
          if (auto *select = llvm::dyn_cast<llvm::SelectInst>(offset)) {
            offsets.push_back(select->getTrueValue());
            offsets.push_back(select->getFalseValue());
          } else if (auto *shift =
                         llvm::dyn_cast<llvm::BinaryOperator>(offset)) {
            auto *amount =
                llvm::dyn_cast<llvm::ConstantInt>(shift->getOperand(1));
            if (shift->getOpcode() == llvm::Instruction::Shl &&
                shift->getType()->isIntegerTy(32) && amount &&
                amount->isOne() &&
                !llvm::isa<llvm::FreezeInst>(shift->getOperand(0)))
              shifts.insert(shift);
          }
        }
      }
  }
  for (auto *shift : shifts) {
    llvm::IRBuilder<> builder(shift);
    builder.SetCurrentDebugLocation(shift->getDebugLoc());
    shift->setOperand(
        0, builder.CreateFreeze(shift->getOperand(0), "buffer.element.offset"));
  }
  return shifts.size();
}

} // namespace mlir::triton::HCU
