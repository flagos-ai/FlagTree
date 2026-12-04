#include "TritonHCUGPUToLLVM/LLVMModuleTransforms.h"
#include "TritonHCUGPUToLLVM/ShiftedDisjointOr.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include <algorithm>
#include <array>
#include <optional>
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
// The AS1 GEP and resource fields keep their exact per-lane bit values; only
// defined, wave-uniform integers receive the target's scalar register hint.
unsigned preserveUniformResourceIndices(llvm::Module *module,
                                        const std::string &arch) {
  if (arch != "gfx936")
    return 0; // The reused uniformity proof specifies this target ABI.
  unsigned changed = 0;
  for (auto &function : *module) {
    if (function.getCallingConv() != llvm::CallingConv::AMDGPU_KERNEL)
      continue;
    llvm::SmallVector<llvm::CallInst *, 8> resources;
    for (auto &block : function)
      for (auto &inst : block)
        if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
          auto *callee = call->getCalledFunction();
          if (callee && callee->isIntrinsic() &&
              callee->getName().starts_with("llvm.amdgcn.make.buffer.rsrc.") &&
              call->arg_size() == 4 && !call->getNumOperandBundles() &&
              !call->isMustTailCall())
            resources.push_back(call);
        }
    for (auto *call : resources) {
      // Imported markers can only disable this optimization, never prove it.
      if (call->getMetadata("hcu.uniform.resource.indices.done"))
        continue;
      auto *gep =
          llvm::dyn_cast<llvm::GetElementPtrInst>(call->getArgOperand(0));
      auto *pointer = llvm::dyn_cast<llvm::PointerType>(call->getType());
      auto *count = call->getArgOperand(2);
      if (!gep || gep->getPointerAddressSpace() != 1 || !pointer ||
          pointer->getAddressSpace() != 8 || !count->getType()->isIntegerTy(64))
        continue;
      flagtree::hcu::ProvedWaveUniformInteger proof(call);
      if (!proof.prove(count))
        continue;
      bool valid = true, nonconstant = !llvm::isa<llvm::ConstantInt>(count);
      for (llvm::Value *index : gep->indices()) {
        unsigned bits = index->getType()->getIntegerBitWidth();
        valid &= bits <= 64 && proof.prove(index);
        nonconstant |= !llvm::isa<llvm::ConstantInt>(index);
      }
      if (!valid || !nonconstant)
        continue;
      // The existing target resource count is u32. Keep its upper zero bits
      // explicit for the SDK ABI; never truncate an unproved wide count.
      auto known =
          llvm::computeKnownBits(count, module->getDataLayout(), nullptr, call);
      auto upper = llvm::APInt::getHighBitsSet(64, 32);
      if ((known.Zero & upper) != upper)
        continue;
      llvm::IRBuilder<> builder(call);
      builder.SetCurrentDebugLocation(call->getDebugLoc());
      auto *read = llvm::Intrinsic::getOrInsertDeclaration(
          module, llvm::Intrinsic::amdgcn_readfirstlane,
          {builder.getInt32Ty()});
      auto scalar = [&](llvm::Value *value) -> llvm::Value * {
        if (llvm::isa<llvm::ConstantInt>(value))
          return value;
        auto *type = value->getType();
        if (type->getIntegerBitWidth() <= 32) {
          auto *word = builder.CreateZExtOrTrunc(value, builder.getInt32Ty());
          return builder.CreateZExtOrTrunc(builder.CreateCall(read, {word}),
                                           type);
        }
        auto *low = builder.CreateTrunc(value, builder.getInt32Ty());
        auto *high = builder.CreateTrunc(builder.CreateLShr(value, 32),
                                         builder.getInt32Ty());
        low = builder.CreateCall(read, {low});
        high = builder.CreateCall(read, {high});
        return builder.CreateOr(
            builder.CreateZExt(low, type),
            builder.CreateShl(builder.CreateZExt(high, type), 32));
      };
      auto *copy = llvm::cast<llvm::GetElementPtrInst>(gep->clone());
      bool indexChanged = false;
      for (unsigned i = 1; i < copy->getNumOperands(); ++i) {
        auto *index = copy->getOperand(i);
        auto *replacement = scalar(index);
        indexChanged |= replacement != index;
        copy->setOperand(i, replacement);
      }
      if (indexChanged) {
        copy->insertBefore(
            call->getIterator()); // Retain all original GEP flags.
        call->setArgOperand(0, copy);
      } else {
        copy->deleteValue();
      }
      if (!llvm::isa<llvm::ConstantInt>(count)) {
        auto *word = builder.CreateTrunc(count, builder.getInt32Ty());
        call->setArgOperand(2,
                            builder.CreateZExt(scalar(word), count->getType()));
      }
      call->setMetadata("hcu.uniform.resource.indices.done",
                        llvm::MDNode::get(module->getContext(), {}));
      ++changed;
    }
  }
  return changed;
}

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
