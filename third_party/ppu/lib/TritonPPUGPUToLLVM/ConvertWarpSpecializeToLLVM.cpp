/*
 * Copyright (c) 2026 T-Head Semiconductor Co., Ltd. All rights reserved.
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

#include "BarrierUtility.h"
#include "TargetInfo.h"
#include "TritonPPUGPUToLLVM/Passes.h"
#include "Utility.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Conversion/TritonGPUToLLVM/TypeConverter.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include <limits>
#include <string>

namespace mlir::triton {
#define GEN_PASS_DEF_CONVERTWARPSPECIALIZETOLLVMPPU
#include "TritonPPUGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
using namespace mlir::triton::ppu;

// Lowering of `ttg.warp_specialize` for PPU, following the NVIDIA lowering
// (third_party/nvidia/.../ConvertWarpSpecializeToLLVM.cpp): the default warps
// run the kernel, the worker warps wait in a switch loop for the default warps
// to publish a partition state, and warp groups synchronize through hardware
// named barriers. PPU has no setmaxnreg, so `requestedRegisters` is ignored and
// every warp keeps the kernel's register budget.

//===----------------------------------------------------------------------===//
// convertOpTypes
//===----------------------------------------------------------------------===//

static void convertOpTypes(Operation *op, const TypeConverter &typeConverter) {
  ImplicitLocOpBuilder b(op->getLoc(), op);
  SmallVector<Value> operands = llvm::to_vector(op->getOperands());
  for (Value &operand : operands) {
    Type type = typeConverter.convertType(operand.getType());
    if (type != operand.getType()) {
      operand =
          UnrealizedConversionCastOp::create(b, type, operand).getResult(0);
    }
  }
  op->setOperands(operands);

  for (Region &region : op->getRegions()) {
    b.setInsertionPointToStart(&region.front());
    for (BlockArgument arg : llvm::to_vector(region.getArguments())) {
      Type type = typeConverter.convertType(arg.getType());
      BlockArgument newArg = region.addArgument(type, arg.getLoc());
      auto cast = UnrealizedConversionCastOp::create(b, arg.getType(), newArg);
      arg.replaceAllUsesWith(cast.getResult(0));
      region.eraseArgument(0);
    }
  }

  SmallVector<Type> resultTypes;
  (void)typeConverter.convertTypes(op->getResultTypes(), resultTypes);
  if (TypeRange(resultTypes) == op->getResultTypes())
    return;
  OperationState state(op->getLoc(), op->getName(), op->getOperands(),
                       resultTypes, op->getAttrs());
  for (Region &region : op->getRegions())
    state.addRegion()->takeBody(region);
  b.setInsertionPoint(op);
  Operation *newOp = b.create(state);

  SmallVector<Value> results;
  for (auto [i, result, type] :
       llvm::enumerate(newOp->getResults(), op->getResultTypes())) {
    auto cast = UnrealizedConversionCastOp::create(b, type, result);
    op->getResult(i).replaceAllUsesWith(cast.getResult(0));
  }
  op->erase();
}

//===----------------------------------------------------------------------===//
// Utilities
//===----------------------------------------------------------------------===//

// Reserve one barrier for the default warp group and one for the switch loop,
// as on NVIDIA. Partition barriers follow; TleAllocateNamedBarriers reserves
// the same ids and allocates the TLE named barriers of a kernel above them.
// Inside a warp-specialized kernel every CTA barrier becomes a warp-group
// barrier, so id 0 is free for the default warp group.
enum BarrierIndex {
  kDefaultWarpGroupBarrierIdx,
  kSwitchLoopBarrierIdx,

  kNumReservedBarriers,
  kNumBarriers = kPPUNumBarriers
};

// CTA-wide barriers inside warp-specialized code: `nvvm.barrier0` (full fence)
// and the shared-memory barrier calls the lowering emits (shared fence). Both
// become a barrier of the enclosing warp group with the same fence.
static bool isCtaBarrier(Operation *op) {
  if (isa<NVVM::Barrier0Op>(op))
    return true;
  auto call = dyn_cast<LLVM::CallOp>(op);
  return call && isPPUCtaBarrierCall(call);
}

// A CTA barrier inside a warp group synchronizes only that group. It keeps the
// fence of the original barrier: shared-memory stores for visibility, plus the
// outstanding global accesses for `nvvm.barrier0`.
static void retargetCtaBarrier(Operation *op, Value barIdx,
                               unsigned numThreads) {
  TritonLLVMIRRewriter b(op->getLoc(), op);
  unsigned fence = kPPUBarrierFenceAll;
  if (auto call = dyn_cast<LLVM::CallOp>(op))
    if (auto cst =
            call.getCalleeOperands()[2].getDefiningOp<LLVM::ConstantOp>())
      fence = cast<IntegerAttr>(cst.getValue()).getInt();
  createPPUBarrierSync(b, op->getLoc(), barIdx, numThreads, fence);
  op->erase();
}

static void retargetCtaBarrier(Operation *op, unsigned barIdx,
                               unsigned numThreads) {
  assert(barIdx < kNumBarriers && "not enough barriers");
  TritonLLVMIRRewriter b(op->getLoc(), op);
  retargetCtaBarrier(op, b.i32_val(barIdx), numThreads);
}

// Barrier of all warps of the CTA used to hand over the partition state and
// captures through shared memory, at every entry into and exit from a region.
// Like bar.sync, it also orders the global accesses of the warps before and
// after it.
static void createAllBarrier(TritonLLVMIRRewriter &b, unsigned barIdx,
                             unsigned totalNumThreads) {
  assert(barIdx < kNumBarriers && "not enough barriers");
  createPPUBarrierSync(b, b.getLoc(), barIdx, totalNumThreads,
                       kPPUBarrierFenceAll);
}

//===----------------------------------------------------------------------===//
// elideTrivialCaptures
//===----------------------------------------------------------------------===//

#ifdef __TLE__
static bool isCtaInvariantSpecialRegister(Operation *op) {
  return isa<NVVM::BlockIdXOp, NVVM::BlockIdYOp, NVVM::BlockIdZOp,
             NVVM::GridDimXOp, NVVM::GridDimYOp, NVVM::GridDimZOp,
             NVVM::ClusterIdXOp, NVVM::ClusterIdYOp, NVVM::ClusterIdZOp,
             NVVM::ClusterDimXOp, NVVM::ClusterDimYOp, NVVM::ClusterDimZOp,
             NVVM::BlockInClusterIdXOp, NVVM::BlockInClusterIdYOp,
             NVVM::BlockInClusterIdZOp>(op);
}
#endif

static LogicalResult findTrivialSubcomputation(LLVM::LLVMFuncOp func,
                                               Value capture,
                                               SetVector<Operation *> &ops) {
  SetVector<Value> worklist;
  worklist.insert(capture);
  for (unsigned i = 0; i != worklist.size(); ++i) {
    Value capture = worklist[i];
    // Check for a kernel argument.
    if (auto arg = dyn_cast<BlockArgument>(capture)) {
      if (arg.getOwner() == &func.getBody().front())
        continue;
      // Otherwise, this is some other block argument that cannot be elided.
      return failure();
    }

    Operation *op = capture.getDefiningOp();
#ifdef __TLE__
    // Special-register reads such as ctaid/nctaid are CTA-invariant values.
    // If they were explicitly captured by a warp-specialize op, preserve that
    // capture instead of rematerializing the read and its index arithmetic into
    // every partition.
    if (isCtaInvariantSpecialRegister(op))
      return failure();
#endif
    // Check if the defining op can be rematerialized. At the LLVM level,
    // checking for pure is probably a good enough heuristic.
    if (isPure(op)) {
      ops.insert(op);
      worklist.insert(op->operand_begin(), op->operand_end());
      continue;
    }
    // The op cannot be rematerialized.
    return failure();
  }

  // Cap the number of ops that can be rematerialized.
  // FIXME: This is arbitrary.
  return success(ops.size() <= 16);
}

static void elideTrivialCaptures(LLVM::LLVMFuncOp func,
                                 ArrayRef<WarpSpecializeOp> wsOps) {
  // The goal is to completely eliminate captures by hoisting or rematerializing
  // computations. We could minimize captures by rematerializing
  // subcomputations, but that is much more complicated. Prefer rematerializing
  // because that reduces liveranges. If subgraphs are duplicated more than
  // once, we will rely on CSE to clean them up.
  SetVector<Operation *> subgraph;
  for (WarpSpecializeOp wsOp : wsOps) {
    llvm::BitVector toErase(wsOp.getNumOperands());
    for (auto [i, capture] : llvm::enumerate(wsOp.getExplicitCaptures())) {
      subgraph.clear();
      if (failed(findTrivialSubcomputation(func, capture, subgraph)))
        continue;
      toErase.set(i);
      subgraph = topologicalSort(subgraph);

      for (Region *region : wsOp.getPartitionRegions()) {
        OpBuilder b(region);
        IRMapping mapping;
        for (Operation *op : subgraph) {
          b.clone(*op, mapping);
        }
        Value remat = capture;
        if (!subgraph.empty()) {
          unsigned resultIdx = cast<OpResult>(capture).getResultNumber();
          remat = mapping.lookup(subgraph.back())->getResult(resultIdx);
        }
        region->getArgument(i).replaceAllUsesWith(remat);
      }
    }

    wsOp->eraseOperands(toErase);
    for (Region *region : wsOp.getPartitionRegions()) {
      region->front().eraseArguments(toErase);
    }
  }
}

#ifdef __TLE__
static bool isHoistableCtaUniformLeaf(Operation *op) {
  return isCtaInvariantSpecialRegister(op) || isa<LLVM::ConstantOp>(op);
}

static LogicalResult findCtaUniformSubcomputation(LLVM::LLVMFuncOp func,
                                                  Value capture,
                                                  SetVector<Operation *> &ops) {
  SetVector<Value> worklist;
  worklist.insert(capture);
  for (unsigned i = 0; i != worklist.size(); ++i) {
    Value capture = worklist[i];
    if (auto arg = dyn_cast<BlockArgument>(capture)) {
      if (arg.getOwner() == &func.getBody().front())
        continue;
      return failure();
    }

    Operation *op = capture.getDefiningOp();
    if (!op)
      return failure();
    if (!op->getBlock() || op->getParentOfType<LLVM::LLVMFuncOp>() != func)
      return failure();

    // Only CTA-uniform special-register leaves may be hoisted into the common
    // warp-specialize header. Thread/lane/warp id reads are pure too, but they
    // are not CTA-uniform and must not be turned into shared partition values.
    if (op->getNumOperands() == 0 && !isHoistableCtaUniformLeaf(op))
      return failure();

    if (!isCtaInvariantSpecialRegister(op) && !isPure(op))
      return failure();

    ops.insert(op);
    worklist.insert(op->operand_begin(), op->operand_end());
  }

  return success(ops.size() <= 16);
}

static void hoistCtaUniformCapturesToHeader(LLVM::LLVMFuncOp func,
                                            ArrayRef<WarpSpecializeOp> wsOps,
                                            Block *header) {
  SetVector<Operation *> subgraph;
  for (WarpSpecializeOp wsOp : wsOps) {
    llvm::BitVector toErase(wsOp.getNumOperands());
    for (auto [i, capture] : llvm::enumerate(wsOp.getExplicitCaptures())) {
      subgraph.clear();
      if (failed(findCtaUniformSubcomputation(func, capture, subgraph)))
        continue;
      toErase.set(i);
      subgraph = topologicalSort(subgraph);

      Operation *terminator = header->getTerminator();
      for (Operation *op : subgraph) {
        if (op->getBlock() == header)
          continue;
        op->moveBefore(terminator);
      }

      for (Region *region : wsOp.getPartitionRegions())
        region->getArgument(i).replaceAllUsesWith(capture);
    }

    wsOp->eraseOperands(toErase);
    for (Region *region : wsOp.getPartitionRegions())
      region->front().eraseArguments(toErase);
  }
}
#endif

//===----------------------------------------------------------------------===//
// lowerWarpSpecialize
//===----------------------------------------------------------------------===//

static std::string mangleWarpSpecializeFunctionName(StringRef name) {
  return (name + "_ws").str();
}

// Outlined Triton helpers by name, with the warp count they were compiled for
// (ws_num_warps). A helper is specialized per warp group: the frontend
// mangles its name with the caller's warp count (_TLEWSNW<n> for TLE), and its
// barriers count that group's threads.
using InternalFunctions = DenseMap<StringAttr, unsigned>;

static bool isInternalCall(LLVM::CallOp callOp,
                           const InternalFunctions &internalFunctions) {
  auto callee = callOp.getCalleeAttr();
  return callee && internalFunctions.contains(callee.getAttr());
}

// A helper called from a group of another size would wait on the group's
// barrier for threads that never arrive, so the mismatch is a compile error.
static LogicalResult
checkCalleeNumWarps(LLVM::CallOp callOp, unsigned numWarps,
                    const InternalFunctions &internalFunctions) {
  unsigned calleeNumWarps =
      internalFunctions.lookup(callOp.getCalleeAttr().getAttr());
  if (calleeNumWarps == numWarps)
    return success();
  return callOp.emitError("helper '")
         << *callOp.getCallee() << "' is compiled for " << calleeNumWarps
         << " warps (ws_num_warps) but called from a warp group of " << numWarps
         << " warps";
}

static void forwardWarpGroupBarrier(LLVM::CallOp callOp, Value barrier) {
  callOp.setCallee(mangleWarpSpecializeFunctionName(*callOp.getCallee()));
  callOp.getCalleeOperandsMutable().append(barrier);
}

// Rewrite barriers and calls in a warp-specialized kernel. Calls receive the
// current warp-group barrier as a hidden argument, allowing the callee to stay
// out of line while preserving the caller's warp-specialization context.
static LogicalResult
rewriteKernelWarpGroupBarriers(LLVM::LLVMFuncOp func,
                               const InternalFunctions &internalFunctions,
                               unsigned threadsPerWarp) {
  unsigned defaultNumWarps = lookupNumWarps(func);
  SmallVector<WarpSpecializeOp> wsOps;

  WalkResult result = func.walk<mlir::WalkOrder::PreOrder>([&](Operation *op) {
    // Walk through the default path, but handle partition regions below so
    // each one receives its own barrier id and participant count.
    if (auto partitions = dyn_cast<WarpSpecializePartitionsOp>(op)) {
      wsOps.push_back(cast<WarpSpecializeOp>(partitions->getParentOp()));
      return WalkResult::skip();
    }
    if (isCtaBarrier(op)) {
      retargetCtaBarrier(op, kDefaultWarpGroupBarrierIdx,
                         defaultNumWarps * threadsPerWarp);
      // This is a pre-order walk, so do not visit an erased operation.
      return WalkResult::skip();
    }
    if (auto callOp = dyn_cast<LLVM::CallOp>(op)) {
      if (!isInternalCall(callOp, internalFunctions))
        return WalkResult::advance();
      if (failed(
              checkCalleeNumWarps(callOp, defaultNumWarps, internalFunctions)))
        return WalkResult::interrupt();
      TritonLLVMIRRewriter b(callOp.getLoc(), callOp);
      forwardWarpGroupBarrier(callOp, b.i32_val(kDefaultWarpGroupBarrierIdx));
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();

  // Each partition executes simultaneously, so each receives a distinct
  // hardware barrier id. Calls nested in structured control flow are found by
  // the recursive region walk and receive the same id as their partition.
  for (WarpSpecializeOp wsOp : wsOps) {
    for (auto [idx, partition] : llvm::enumerate(wsOp.getPartitionRegions())) {
      unsigned barIdx = idx + kNumReservedBarriers;
      if (barIdx >= kNumBarriers) {
        return func.emitError("cannot support more than ")
               << (kNumBarriers - kNumReservedBarriers)
               << " warp group partitions";
      }
      unsigned numWarps = wsOp.getPartitionNumWarps()[idx];
      unsigned numThreads = numWarps * threadsPerWarp;
      WalkResult partitionResult = partition->walk([&](Operation *op) {
        if (isCtaBarrier(op)) {
          retargetCtaBarrier(op, barIdx, numThreads);
          // Do not continue walking an operation that has just been erased.
          return WalkResult::skip();
        }
        if (auto callOp = dyn_cast<LLVM::CallOp>(op)) {
          if (!isInternalCall(callOp, internalFunctions))
            return WalkResult::advance();
          if (failed(checkCalleeNumWarps(callOp, numWarps, internalFunctions)))
            return WalkResult::interrupt();
          TritonLLVMIRRewriter b(callOp.getLoc(), callOp);
          forwardWarpGroupBarrier(callOp, b.i32_val(barIdx));
        }
        return WalkResult::advance();
      });
      if (partitionResult.wasInterrupted())
        return failure();
    }
  }

  return success();
}

static LogicalResult rewriteInnerFunctionWarpGroupBarriers(
    LLVM::LLVMFuncOp func, const InternalFunctions &internalFunctions,
    unsigned threadsPerWarp) {
  MLIRContext *ctx = func.getContext();
  Type barrierType = IntegerType::get(ctx, 32);

  LLVM::LLVMFunctionType type = func.getFunctionType();
  SmallVector<Type> inputTypes = llvm::to_vector(type.getParams());
  inputTypes.push_back(barrierType);
  func.setFunctionType(LLVM::LLVMFunctionType::get(
      type.getReturnType(), inputTypes, type.isVarArg()));
  Value barrier = func.getBody().addArgument(barrierType, func.getLoc());

  func.setSymName(mangleWarpSpecializeFunctionName(func.getSymName()));
  if (ArrayAttr argAttrs = func.getArgAttrsAttr()) {
    SmallVector<Attribute> attrs = llvm::to_vector(argAttrs.getValue());
    attrs.push_back(DictionaryAttr::get(ctx, {}));
    func.setArgAttrsAttr(ArrayAttr::get(ctx, attrs));
  }

  auto numWarpsAttr = func->getAttrOfType<IntegerAttr>("ws_num_warps");
  if (!numWarpsAttr)
    return func.emitError("function missing 'ws_num_warps' attribute");
  unsigned numWarps = numWarpsAttr.getInt();
  unsigned numThreads = numWarps * threadsPerWarp;

  WalkResult result = func.walk([&](Operation *op) {
    if (isCtaBarrier(op)) {
      retargetCtaBarrier(op, barrier, numThreads);
      return WalkResult::skip();
    }
    if (auto callOp = dyn_cast<LLVM::CallOp>(op)) {
      if (!isInternalCall(callOp, internalFunctions))
        return WalkResult::advance();
      // The helper runs in its caller's group, so a callee is held to the
      // same count.
      if (failed(checkCalleeNumWarps(callOp, numWarps, internalFunctions)))
        return WalkResult::interrupt();
      forwardWarpGroupBarrier(callOp, barrier);
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();

  return success();
}

// Assign hardware barriers to warp groups and preserve that assignment across
// internal function calls, as Triton's function-call-aware warp-specialize
// barrier lowering does.
static LogicalResult rewriteWarpGroupBarriers(ModuleOp module,
                                              unsigned threadsPerWarp) {
  SmallVector<LLVM::LLVMFuncOp> kernels;
  bool hasWarpSpecialize = false;
  for (LLVM::LLVMFuncOp func : module.getOps<LLVM::LLVMFuncOp>()) {
    if (func.getLinkage() == LLVM::Linkage::External)
      kernels.push_back(func);

    WalkResult hasWarpSpecializeInFunc =
        func.walk([&](WarpSpecializeOp) { return WalkResult::interrupt(); });
    if (!hasWarpSpecializeInFunc.wasInterrupted())
      continue;
    if (func.getLinkage() != LLVM::Linkage::External)
      return func.emitError(
          "only top-level kernel functions can be warp-specialized");
    hasWarpSpecialize = true;
  }
  if (!hasWarpSpecialize)
    return success();

  // Keyed by the name before mangling: calls still use it when their callee
  // has already been renamed.
  InternalFunctions internalFunctions;
  for (LLVM::LLVMFuncOp func : module.getOps<LLVM::LLVMFuncOp>()) {
    // Only Triton device functions carry this attribute. TLE Raw may
    // materialize other internal LLVM helpers whose ABI must remain unchanged.
    auto numWarps = func->getAttrOfType<IntegerAttr>("ws_num_warps");
    if (func.getLinkage() != LLVM::Linkage::External && numWarps)
      internalFunctions[func.getSymNameAttr()] = numWarps.getInt();
  }

  // Internal Triton helpers are renamed and gain a hidden barrier argument
  // below. Rewrite calls from every kernel in the module so a non-specialized
  // kernel cannot retain a reference to the old helper ABI.
  for (LLVM::LLVMFuncOp kernel : kernels) {
    if (failed(rewriteKernelWarpGroupBarriers(kernel, internalFunctions,
                                              threadsPerWarp)))
      return failure();
  }
  for (LLVM::LLVMFuncOp func : module.getOps<LLVM::LLVMFuncOp>()) {
    if (!internalFunctions.contains(func.getSymNameAttr()))
      continue;
    if (failed(rewriteInnerFunctionWarpGroupBarriers(func, internalFunctions,
                                                     threadsPerWarp)))
      return failure();
  }

  return success();
}

static void rewritePartitionRegions(WarpSpecializeOp ws, Block *switchLoop,
                                    const ppu::TargetInfo &targetInfo,
                                    unsigned totalNumThreads) {
  TritonLLVMIRRewriter b(ws.getLoc(), ws.getContext());

  for (Region *partition : ws.getPartitionRegions()) {
    // Load the explicit captures from shared memory and replace the block args
    // if there are any.
    b.setInsertionPointToStart(&partition->front());

    if (partition->getNumArguments()) {
      auto captureType = LLVM::LLVMStructType::getLiteral(
          b.getContext(), llvm::to_vector(partition->getArgumentTypes()),
          /*isPacked=*/true);
      Value capturePtr =
          LLVM::getSharedMemoryBase(b.getLoc(), b, targetInfo, ws);
      LLVM::LLVMPointerType ptrTy = ptr_ty(b.getContext(), 3);
      for (auto [i, arg] :
           llvm::zip(llvm::seq<int32_t>(partition->getNumArguments()),
                     partition->getArguments())) {
        Value ptr =
            b.gep(ptrTy, captureType, capturePtr, ArrayRef<LLVM::GEPArg>{0, i});
        // Each thread in the warp group needs a copy of the value.
        Value value = b.load(arg.getType(), ptr, /*align=*/1);
        arg.replaceAllUsesWith(value);
      }
      partition->front().eraseArguments([](auto) { return true; });
    }

    // The shared memory is only live for the entry into the region, so put
    // another barrier here.
    createAllBarrier(b, kSwitchLoopBarrierIdx, totalNumThreads);

    // Rewrite all warp returns.
    partition->walk([&](WarpReturnOp op) {
      TritonLLVMIRRewriter b(op.getLoc(), op);
      createAllBarrier(b, kSwitchLoopBarrierIdx, totalNumThreads);
      b.replaceOpWithNewOp<LLVM::BrOp>(op, switchLoop);
    });
  }
}

// LLVM's LICM will be tempted to hoist code out of the switch loop generated by
// the `ttg.warp_specialize` lowering, and ppu-llc does not rematerialize it
// back into the partition regions, resulting in long live ranges that can
// induce spilling. Prevent this by disabling LICM on the switch loop.
static void disableLICM(LLVM::BrOp latchBr) {
  Builder b(latchBr.getContext());
  MLIRContext *ctx = b.getContext();
  auto licmMD = LLVM::LoopLICMAttr::get(ctx, b.getBoolAttr(true), {});
  auto loopMD =
      LLVM::LoopAnnotationAttr::get(b.getContext(), {}, {}, {}, {}, {}, licmMD,
                                    {}, {}, {}, {}, {}, {}, {}, {}, {});
  latchBr.setLoopAnnotationAttr(loopMD);
}

static LogicalResult lowerWarpSpecialize(LLVM::LLVMFuncOp func,
                                         const ppu::TargetInfo &targetInfo) {
  SmallVector<WarpSpecializeOp> wsOps;
  func.walk([&](WarpSpecializeOp op) { wsOps.push_back(op); });
  // Nothing to do. This kernel is not warp specialized.
  if (wsOps.empty())
    return success();

  auto module = cast<ModuleOp>(func->getParentOp());
  unsigned threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(module);
  unsigned defaultNumWarps = lookupNumWarps(func);

  auto totalNumWarpsAttr =
      module->getAttrOfType<IntegerAttr>("ttg.total-num-warps");
  if (!totalNumWarpsAttr) {
    return mlir::emitError(module.getLoc(),
                           "module missing 'ttg.total-num-warps' attribute");
  }
  unsigned totalNumThreads = totalNumWarpsAttr.getInt() * threadsPerWarp;
  if (totalNumThreads > 1024)
    return func.emitError("warp specialization on PPU supports at most 1024 "
                          "threads per CTA, got ")
           << totalNumThreads;

  // Attempt to elide captures of trivial computations by hoisting them into the
  // header or rematerializing them into each partition.
  elideTrivialCaptures(func, wsOps);

  MLIRContext *ctx = func.getContext();
  TritonLLVMIRRewriter b(func.getLoc(), ctx);
  // The type macros (i32_ty, ...) build their types from `rewriter`.
  Builder rewriter(ctx);

  // Generate the function header.
  Block *entry = &func.getBody().front();
  SmallVector<Location> argLocs = llvm::to_vector(llvm::map_range(
      func.getArguments(), [](BlockArgument arg) { return arg.getLoc(); }));
  Block *header = b.createBlock(entry, func.getArgumentTypes(), argLocs);
  Block *switchLoop = b.createBlock(entry);
  b.setInsertionPointToStart(header);

  // This is the absolute thread ID.
  Value tid = NVVM::ThreadIdXOp::create(b, b.getLoc(), i32_ty);
  // ppu-llc treats threadIdx.x / 32 as warp-uniform
  // (--enable-threadIdx-x-div32-always-uniform).
  Value wid = b.udiv(tid, b.i32_val(threadsPerWarp));
  Value isDefault = b.icmp_ult(wid, b.i32_val(defaultNumWarps));
  LLVM::CondBrOp::create(b, b.getLoc(), isDefault, entry, switchLoop);

  // Forward arguments from the header into the old entry block.
  for (auto [arg, oldArg] :
       llvm::zip(header->getArguments(), entry->getArguments()))
    oldArg.replaceAllUsesWith(arg);
  entry->eraseArguments([](auto) { return true; });
#ifdef __TLE__
  hoistCtaUniformCapturesToHeader(func, wsOps, header);
#endif
  // ^switchLoop:
  //   barrier kSwitchLoopBarrierIdx (all warps)
  //   %state_ptr = getelementptr (ptr @shared), <offset>
  //   %rel_wid = sub %wid, <default_warp_group_size>
  b.setInsertionPointToStart(switchLoop);
  createAllBarrier(b, kSwitchLoopBarrierIdx, totalNumThreads);
  Value statePtr = LLVM::getSharedMemoryBase(b.getLoc(), b, targetInfo, func);
  Value relWid = b.sub(wid, b.i32_val(defaultNumWarps));

  // The default warp group will populate the state pointer with the state ID
  // for all warps.
  // %warp_state_ptr = getelementptr ptr %state_ptr[%rel_wid]
  // %warp_state = load i8 %warp_state_ptr
  LLVM::LLVMPointerType ptrTy = ptr_ty(ctx, 3);
  Value warpStatePtr = b.gep(ptrTy, i8_ty, statePtr, relWid);
  // All threads in a warp reading from the same smem address will not create
  // bank conflicts and is better than predicated load.
  Value warpState = b.load(i8_ty, warpStatePtr);

  // Pull the partition regions out. Switch based on the state ID to the right
  // partition.
  SmallVector<Block *> partitionBlocks;
  SmallVector<int32_t> partitionStates;
  int32_t partitionStateCounter = 0;
  // This represents the data that the default warp group will fill into the
  // state pointer before entering each `warp_specialize` region, which maps
  // a warp ID to a state ID in the switch.
  int32_t maxNumWarps = totalNumWarpsAttr.getInt() - defaultNumWarps;
  SmallVector<SmallVector<int32_t>> warpToState(
      wsOps.size(), SmallVector<int32_t>(maxNumWarps, -1));
  for (auto [op, stateMap] : llvm::zip(wsOps, warpToState)) {
    rewritePartitionRegions(op, switchLoop, targetInfo, totalNumThreads);
    for (auto [partition, partitionNumWarps, startId] :
         llvm::zip(op.getPartitionRegions(), op.getPartitionNumWarps(),
                   *op.getWarpGroupStartIds())) {
      partitionStates.push_back(partitionStateCounter++);
      partitionBlocks.push_back(&partition->front());
      for (int32_t &stateId : MutableArrayRef(stateMap).slice(
               startId - defaultNumWarps, partitionNumWarps))
        stateId = partitionStates.back();
    }
  }
  if (partitionStateCounter > std::numeric_limits<uint8_t>::max()) {
    return mlir::emitError(func.getLoc(),
                           "FIXME: too many warp group partitions");
  }

  // Splice them in reverse order so the IR is easier to read.
  Region::BlockListType &funcBlocks = func.getBody().getBlocks();
  for (Block *block : llvm::reverse(partitionBlocks)) {
    Region *region = block->getParent();
    funcBlocks.splice(std::next(switchLoop->getIterator()),
                      region->getBlocks());
  }

  // Default destination.
  Block *defaultBlock = new Block;
  funcBlocks.insert(std::next(switchLoop->getIterator()), defaultBlock);
  b.setInsertionPointToStart(defaultBlock);
  createAllBarrier(b, kSwitchLoopBarrierIdx, totalNumThreads);
  createAllBarrier(b, kSwitchLoopBarrierIdx, totalNumThreads);
  auto latchBr = LLVM::BrOp::create(b, b.getLoc(), switchLoop);
  disableLICM(latchBr);

  // Exit state.
  Block *switchExit = new Block;
  funcBlocks.insert(std::next(defaultBlock->getIterator()), switchExit);
  partitionBlocks.push_back(switchExit);
  partitionStates.push_back(partitionStateCounter);

  // Create the switch.
  b.setInsertionPointToEnd(switchLoop);
  SmallVector<APInt> caseValues;
  for (int32_t state : partitionStates)
    caseValues.push_back(APInt(8, state));
  LLVM::SwitchOp::create(b, b.getLoc(), warpState, defaultBlock, ValueRange(),
                         caseValues, partitionBlocks,
                         SmallVector<ValueRange>(partitionBlocks.size()));

  // Now add synchronization around the default regions.
  for (auto [ws, stateMap] : llvm::zip(wsOps, warpToState)) {
    Block *before = ws->getBlock();
    Block *after = b.splitBlock(before, ws->getIterator());
    TritonLLVMIRRewriter b(ws.getLoc(), OpBuilder::atBlockEnd(before));
    Value statePtr = LLVM::getSharedMemoryBase(b.getLoc(), b, targetInfo, func);
    for (auto [i, state] : llvm::enumerate(stateMap)) {
      Value stateVal = b.i8_val(state);
      b.store(stateVal, b.gep(ptrTy, i8_ty, statePtr, LLVM::GEPArg(i)));
    }

    // Store the captures if there are any.
    if (ws.getNumOperands()) {
      auto captureType = LLVM::LLVMStructType::getLiteral(
          b.getContext(), llvm::to_vector(ws.getOperandTypes()),
          /*isPacked=*/true);
      Value capturePtr =
          LLVM::getSharedMemoryBase(b.getLoc(), b, targetInfo, ws);
      for (auto [i, arg] : llvm::zip(llvm::seq<int32_t>(ws.getNumOperands()),
                                     ws.getOperands())) {
        Value ptr =
            b.gep(ptrTy, captureType, capturePtr, ArrayRef<LLVM::GEPArg>{0, i});
        b.store(arg, ptr, /*align=*/1);
      }
    }

    // First barrier releases the waiting warpgroups. The second barrier ensures
    // they have read the captures before the memory is released upon entry.
    createAllBarrier(b, kSwitchLoopBarrierIdx, totalNumThreads);
    createAllBarrier(b, kSwitchLoopBarrierIdx, totalNumThreads);
    LLVM::BrOp::create(b, b.getLoc(), &ws.getDefaultRegion().front());

    ws.getDefaultRegion().walk([&, ws = ws](WarpYieldOp op) mutable {
      TritonLLVMIRRewriter b(op.getLoc(), op);
      createAllBarrier(b, kSwitchLoopBarrierIdx, totalNumThreads);
      b.replaceOpWithNewOp<LLVM::BrOp>(op, op.getOperands(), after);
    });
    after->getParent()->getBlocks().splice(after->getIterator(),
                                           ws.getDefaultRegion().getBlocks());

    // Replace the results.
    auto outputs = after->addArguments(
        ws.getResultTypes(),
        SmallVector<Location>(ws.getNumResults(), ws.getLoc()));
    ws.replaceAllUsesWith(outputs);
    ws.erase();
  }

  // Signal all warp groups to exit.
  func.walk([&](LLVM::ReturnOp op) {
    TritonLLVMIRRewriter b(op.getLoc(), op);
    Value statePtr = LLVM::getSharedMemoryBase(b.getLoc(), b, targetInfo, func);
    Value cst = b.i8_val(partitionStateCounter);
    for (int32_t i : llvm::seq(maxNumWarps))
      b.store(cst, b.gep(ptrTy, i8_ty, statePtr, LLVM::GEPArg(i)));
    createAllBarrier(b, kSwitchLoopBarrierIdx, totalNumThreads);
  });
  b.setInsertionPointToStart(switchExit);
  LLVM::ReturnOp::create(b, b.getLoc(), ValueRange());

  return success();
}

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

namespace {
struct ConvertWarpSpecializeToLLVMPPU
    : public mlir::triton::impl::ConvertWarpSpecializeToLLVMPPUBase<
          ConvertWarpSpecializeToLLVMPPU> {
  using ConvertWarpSpecializeToLLVMPPUBase::ConvertWarpSpecializeToLLVMPPUBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    ppu::TargetInfo targetInfo(computeCapability);

    // Convert types and cleanup unrealized conversions.
    mlir::LowerToLLVMOptions option(&getContext());
    option.overrideIndexBitwidth(32);
    TritonGPUToLLVMTypeConverter typeConverter(&getContext(), option,
                                               targetInfo);
    mod.walk([&](Operation *op) {
      if (isa<WarpSpecializeOp, WarpSpecializePartitionsOp, WarpYieldOp>(op))
        convertOpTypes(op, typeConverter);
    });
    OpPassManager pm;
    pm.addPass(createReconcileUnrealizedCastsPass());
    if (failed(runPipeline(pm, mod)))
      return signalPassFailure();

    // Rewrite barrier context through outlined helper calls at module scope
    // before lowering the warp-specialize regions themselves.
    unsigned threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(mod);
    if (failed(rewriteWarpGroupBarriers(mod, threadsPerWarp)))
      return signalPassFailure();

    SmallVector<LLVM::LLVMFuncOp> kernels;
    for (auto func : mod.getOps<LLVM::LLVMFuncOp>()) {
      if (func.getLinkage() == LLVM::Linkage::External)
        kernels.push_back(func);
    }
    for (LLVM::LLVMFuncOp kernel : kernels)
      if (failed(lowerWarpSpecialize(kernel, targetInfo)))
        return signalPassFailure();
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createConvertWarpSpecializeToLLVMPPUPass(
    int32_t computeCapability) {
  return std::make_unique<ConvertWarpSpecializeToLLVMPPU>(
      ConvertWarpSpecializeToLLVMPPUOptions{computeCapability});
}
