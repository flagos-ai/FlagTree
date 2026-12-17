/*
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "tle/dialect/include/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::triton::tle {

#define GEN_PASS_DEF_TRITONTLEADDDISTRIBUTEDPARAMS
#include "tle/dialect/include/Transforms/Passes.h.inc"

namespace {

#ifdef TRITON_MTHREADS_BACKEND
// Fusion has already recorded the original local buffer ordinals. Keep the
// association with each operand, even when CSE shares its constant with an
// unrelated offset. Zero denotes an unused slot in the two-argument Lite ABI.
struct FlagCXLayout {
  SmallVector<int64_t> handles{0, 0}; // [mem0, comm, mem1, ...]
  llvm::SmallDenseMap<int64_t, unsigned, 4> memSlots;
  SmallVector<std::pair<OpOperand *, unsigned>> uses;

  LogicalResult record(Operation *op, unsigned index, bool isComm) {
    auto &operand = op->getOpOperand(index);
    APInt value;
    if (!matchPattern(operand.get(), m_ConstantInt(&value)))
      return success(); // Explicit runtime tensor handles are already dynamic.
    int64_t handle = value.getSExtValue();
    if (!handle)
      return op->emitOpError("expected a non-null FlagCX handle");

    unsigned slot = 1;
    if (isComm) {
      if (handles[1] && handles[1] != handle)
        return op->emitOpError(
            "MUSA Lite requires a shared FlagCX communicator");
      handles[1] = handle;
    } else {
      auto [it, inserted] =
          memSlots.try_emplace(handle, memSlots.empty() ? 0 : handles.size());
      slot = it->second;
      if (inserted) {
        if (slot == 0)
          handles[0] = handle;
        else
          handles.push_back(handle);
      }
    }
    uses.emplace_back(&operand, slot);
    return success();
  }

  LogicalResult collect(Operation *op) {
    if (isa<RemotePutOp, RemoteGetOp>(op)) {
      if (failed(record(op, 0, false)) || failed(record(op, 1, false)))
        return failure();
      return record(op, 2, true);
    }
    if (auto ptr = dyn_cast<RemotePointersOp>(op)) {
      if (ptr.getSpace() != "device")
        return success();
      if (!ptr.getSrc())
        return ptr.emitOpError("missing MUSA device memory handle");
      return record(op, 0, false);
    }
    if (isa<GetDeviceIdOp, GetWorldRankOp, GetNumPesOp, SignalOp, SignalWaitOp,
            DistributedBarrierOp>(op) &&
        op->getNumOperands())
      return record(op, 0, true);
    return success();
  }
};
#endif

LogicalResult addDistributedParams(ModuleOp module, mlir::triton::FuncOp func) {
  Builder builder(module.getContext());
  SmallVector<DictionaryAttr> attrs;
  auto addArg = [&](StringRef name) {
    attrs.push_back(builder.getDictionaryAttr(
        {builder.getNamedAttr("tt.name", builder.getStringAttr(name))}));
  };

#ifdef TRITON_MTHREADS_BACKEND
  FlagCXLayout layout;
  auto result = func.walk([&](Operation *op) {
    return failed(layout.collect(op)) ? WalkResult::interrupt()
                                      : WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();
  if (layout.uses.empty())
    return success();
  if (!func.isPublic() || module->hasAttr("musa.flagcx_handles"))
    return func.emitOpError(
        "MUSA Lite handles require a single inlined kernel");

  std::string encoded;
  llvm::raw_string_ostream os(encoded);
  llvm::interleaveComma(layout.handles, os);
  module->setAttr("musa.flagcx_handles", builder.getStringAttr(os.str()));
  addArg("device_mem_ptr");
  addArg("device_comm_ptr");
  for (unsigned i = 2; i < layout.handles.size(); ++i)
    addArg("device_mem_ptr_" + std::to_string(i - 1));
#else
  addArg("device_comm_ptr");
  addArg("device_mem_ptr");
#endif

  // FunctionOpInterface updates the signature, entry block and argument
  // attributes together, including functions without existing argument attrs.
  unsigned count = attrs.size();
  if (failed(func.insertArguments(
          SmallVector<unsigned>(count, 0),
          SmallVector<Type>(count, builder.getI64Type()), attrs,
          SmallVector<Location>(count, func.getLoc()))))
    return failure();
#ifdef TRITON_MTHREADS_BACKEND
  for (auto [operand, slot] : layout.uses) {
    Operation *constant = operand->get().getDefiningOp();
    operand->set(func.getArgument(slot));
    if (constant->use_empty())
      constant->erase();
  }
#endif
  return success();
}

struct TritonTleAddDistributedParams
    : public impl::TritonTleAddDistributedParamsBase<
          TritonTleAddDistributedParams> {
  void runOnOperation() override {
    ModuleOp m = getOperation();
    for (auto func : m.getOps<mlir::triton::FuncOp>())
      if (failed(addDistributedParams(m, func)))
        return signalPassFailure();
  }
};

} // namespace
} // namespace mlir::triton::tle
