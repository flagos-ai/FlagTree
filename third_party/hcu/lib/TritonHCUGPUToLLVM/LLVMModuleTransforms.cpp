#include "TritonHCUGPUToLLVM/LLVMModuleTransforms.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Support/SourceMgr.h"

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

// LLVM 22 models NUM_RECORDS as i64. DTK clang 18 still declares the same
// intrinsic with i32. Keep LLVM 22 IR valid through scheduling and adapt the
// final input to clang only when the upper bits are proved zero.
llvm::Expected<std::string>
adaptBufferResourcesForClang18(const std::string &source) {
  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  auto module = llvm::parseIR(llvm::MemoryBufferRef(source, "hcu-native-abi"),
                              diagnostic, context);
  if (!module)
    return llvm::createStringError("Invalid LLVM IR for HCU clang 18");

  llvm::SmallVector<llvm::Function *> descriptors;
  for (auto &fn : *module)
    if (fn.isDeclaration() &&
        fn.getName().starts_with("llvm.amdgcn.make.buffer.rsrc.") &&
        fn.arg_size() == 4 && fn.getArg(2)->getType()->isIntegerTy(64))
      descriptors.push_back(&fn);

  for (llvm::Function *descriptor : descriptors) {
    llvm::SmallVector<llvm::CallBase *> calls;
    for (llvm::User *user : descriptor->users()) {
      auto *call = llvm::dyn_cast<llvm::CallBase>(user);
      if (!call || call->getCalledFunction() != descriptor)
        return llvm::createStringError(
            "Unexpected use of HCU buffer resource intrinsic");
      llvm::KnownBits records = llvm::computeKnownBits(call->getArgOperand(2),
                                                       module->getDataLayout());
      if (records.Zero.countLeadingOnes() < 32)
        return llvm::createStringError(
            "HCU clang 18 requires a 32-bit buffer resource count");
      calls.push_back(call);
    }

    auto *originalType = descriptor->getFunctionType();
    llvm::SmallVector<llvm::Type *> args(originalType->params());
    args[2] = llvm::Type::getInt32Ty(context);
    auto *legacyType =
        llvm::FunctionType::get(originalType->getReturnType(), args, false);
    std::string name = descriptor->getName().str();
    descriptor->setName(name + ".llvm22");
    auto *legacy = llvm::Function::Create(legacyType, descriptor->getLinkage(),
                                          descriptor->getAddressSpace(), name,
                                          module.get());
    legacy->setAttributes(descriptor->getAttributes());
    legacy->setCallingConv(descriptor->getCallingConv());
    for (llvm::CallBase *call : calls) {
      llvm::IRBuilder<> builder(call);
      call->setArgOperand(2,
                          builder.CreateTrunc(call->getArgOperand(2), args[2]));
      call->setCalledFunction(legacy);
    }
    descriptor->eraseFromParent();
  }
  if (descriptors.empty())
    return source;
  std::string result;
  llvm::raw_string_ostream stream(result);
  module->print(stream, nullptr);
  return result;
}

} // namespace mlir::triton::HCU
