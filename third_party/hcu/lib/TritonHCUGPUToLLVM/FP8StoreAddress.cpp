#include "TritonHCUGPUToLLVM/FP8StoreAddress.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Instructions.h"

using namespace llvm;

namespace {
StringRef callee(Value *v) {
  auto *call = dyn_cast<CallInst>(v);
  if (!call || !call->getCalledFunction())
    return {};
  return call->getCalledFunction()->getName();
}

// Follow the two scales without changing their evaluation order. Masked
// scale loads may put the final MMAC in a predecessor of the stores.
bool isScaledAccumulator(Value *value, unsigned scales) {
  if (auto *extract = dyn_cast<ExtractElementInst>(value)) {
    auto name = callee(extract->getVectorOperand());
    return name.starts_with("llvm.hcu.mmac.f32.") && name.ends_with(".fp8.fp8");
  }
  auto *mul = dyn_cast<BinaryOperator>(value);
  if (!scales || !mul || mul->getOpcode() != Instruction::FMul)
    return false;
  return isScaledAccumulator(mul->getOperand(0), scales - 1) ||
         isScaledAccumulator(mul->getOperand(1), scales - 1);
}

// Keep the final row/column combination close to the masked byte offset.
// Shared bases, masks, data, and the order of all memory effects are unchanged.
bool sinkOffset(CallInst &store, Instruction *boundary) {
  if (store.arg_size() != 5 ||
      callee(store.getArgOperand(0)) != "llvm.hcu.cvt.bf16.f32")
    return false;
  auto *convert = cast<CallInst>(store.getArgOperand(0));
  if (convert->arg_empty() ||
      !isScaledAccumulator(convert->getArgOperand(0), 2))
    return false;
  auto *mask = dyn_cast<SelectInst>(store.getArgOperand(2));
  if (!mask || !mask->hasOneUse() || mask->getParent() != store.getParent() ||
      !isa<ConstantInt>(mask->getFalseValue()))
    return false;
  auto *scale = dyn_cast<BinaryOperator>(mask->getTrueValue());
  if (!scale || !scale->hasOneUse() || scale->getOpcode() != Instruction::Shl ||
      scale->getParent() != store.getParent() ||
      !scale->getType()->isIntegerTy(32))
    return false;
  auto *offset = dyn_cast<BinaryOperator>(scale->getOperand(0));
  if (!offset || offset->getOpcode() != Instruction::Add ||
      !offset->hasOneUse() || offset->getParent() != store.getParent() ||
      (boundary && !boundary->comesBefore(offset)))
    return false;
  if (offset->getNextNode() == scale)
    return false;
  offset->moveBefore(scale->getIterator());
  for (Value *v : offset->operands()) {
    auto *part = dyn_cast<BinaryOperator>(v);
    if (part && part->hasOneUse() && part->getParent() == store.getParent() &&
        (part->getOpcode() == Instruction::Or ||
         part->getOpcode() == Instruction::Add) &&
        (!boundary || boundary->comesBefore(part)))
      part->moveBefore(offset->getIterator());
  }
  return true;
}
} // namespace

unsigned mlir::triton::HCU::sinkFP8StoreAddresses(Function &fn) {
  unsigned count = 0;
  for (auto &bb : fn) {
    Instruction *boundary = nullptr;
    for (auto &inst : bb) {
      auto *call = dyn_cast<CallInst>(&inst);
      auto name = callee(&inst);
      if (name == "llvm.amdgcn.raw.ptr.buffer.store.i16") {
        count += sinkOffset(*call, boundary);
        continue;
      }
      if (inst.mayHaveSideEffects() || (call && call->isConvergent()))
        boundary = &inst;
    }
  }
  return count;
}
