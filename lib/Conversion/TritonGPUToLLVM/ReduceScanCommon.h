/*
 * Copyright 2018-2020 Philippe Tillet
 * Copyright 2020-2022 OpenAI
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

#ifndef TRITON_CONVERSION_TRITONGPU_TO_LLVM_REDUCESCANCOMMON_H
#define TRITON_CONVERSION_TRITONGPU_TO_LLVM_REDUCESCANCOMMON_H

// TODO: refactor so that it doesn't fail if Allocation.h
// is included after utility.h (due to conflict in `store` macro
// and <atomic>
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Transforms/DialectConversion.h"

//
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include <algorithm>
#include <iterator>
#include <numeric>
#include <type_traits>

#define DEBUG_TYPE "ttgpu_to_llvm"

using namespace mlir;
using namespace mlir::triton;

namespace mlir::triton {
class ReduceOp;
class ScanOp;

inline SmallVector<Value>
inlineCombineBlock(ConversionPatternRewriter &rewriter, Block &combineBlock,
                   Block *insertionBlock, Block::iterator insertionPoint,
                   ValueRange combineArgs) {
  auto returnOp = combineBlock.getTerminator();
  rewriter.inlineBlockBefore(&combineBlock, insertionBlock, insertionPoint,
                             combineArgs);

  auto results = SmallVector<Value>(returnOp->getOperands());

  // Delete the terminator, which is no longer used
  rewriter.eraseOp(returnOp);
  return results;
}

inline SmallVector<Value> applyCombineOp(Location loc,
                                         ConversionPatternRewriter &rewriter,
                                         Region &combineOp, ValueRange acc,
                                         ValueRange cur, Value pred = {}) {
  // Allows for passing an uninitialized acc and use cur as the neutral element
  if (acc.size() == 0) {
    return cur;
  }
  assert(cur.size() == acc.size());

  // Create a new copy of the combine block, and try to speculatively inline it
  Block *currentBlock = rewriter.getBlock();
  Region &parent = *currentBlock->getParent();

  rewriter.cloneRegionBefore(combineOp, parent,
                             std::next(currentBlock->getIterator()));
  Block &newCombine = *currentBlock->getNextNode();

  llvm::SmallVector<Value> combineArgs(2 * acc.size());
  for (unsigned i = 0; i < acc.size(); ++i) {
    combineArgs[i] = acc[i];
    combineArgs[acc.size() + i] = cur[i];
  }

  auto isRegionSpeculatable =
      std::all_of(newCombine.begin(), newCombine.end(),
                  [](auto &op) { return isSpeculatable(&op); });

  if (!pred || isRegionSpeculatable) {
    // Fast path, region has no side effects so we can unconditionally execute
    return inlineCombineBlock(rewriter, newCombine, currentBlock,
                              rewriter.getInsertionPoint(), combineArgs);
  }

  // Slow case, create an if to only execute region when pred is true
  // #currentBlock
  // if (pred) {
  //   #newCombine
  //   results = combineOp(cur, acc)
  //   yield results
  // } else {
  //    yield undef
  // }
  // #thenBlock
  Block *thenBlock =
      rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());

  auto returnOp = newCombine.getTerminator();
  auto results = SmallVector<Value>(returnOp->getOperands());

  rewriter.setInsertionPointToEnd(currentBlock);
  SmallVector<Value> thenBlockArgs;
  thenBlockArgs.reserve(results.size());
  for (auto result : results) {
    auto ty = result.getType();
    auto undef = LLVM::UndefOp::create(rewriter, loc, ty);
    thenBlockArgs.push_back(undef);
    thenBlock->addArgument(ty, loc);
  }
  LLVM::CondBrOp::create(rewriter, loc, pred, &newCombine, combineArgs,
                         thenBlock, thenBlockArgs);

  // Split a block after the call.
  rewriter.setInsertionPointToEnd(&newCombine);
  rewriter.replaceOpWithNewOp<LLVM::BrOp>(returnOp, results, thenBlock);
  rewriter.setInsertionPointToStart(thenBlock);
  return SmallVector<Value>(thenBlock->getArguments());
}

} // namespace mlir::triton

template <typename SourceOp>
class ConvertTritonGPUReduceScanToLLVMPattern
    : public ConvertOpToLLVMPattern<SourceOp> {
public:
  // Make sure the class is only instantiated with Reduce and Scan
  static_assert(std::is_same_v<SourceOp, ReduceOp> ||
                std::is_same_v<SourceOp, ScanOp>);

  using ConvertOpToLLVMPattern<SourceOp>::getTypeConverter;
  using ConvertOpToLLVMPattern<SourceOp>::ConvertOpToLLVMPattern;

  // Return the pointee type of the shared memory pointer for operand i.
  Type getElementType(SourceOp op, int i) const {
    auto ty = op.getInputTypes()[i].getElementType();
    return getTypeConverter()->convertType(ty);
  }

  // Return operand indices sorted by descending element bitwidth, breaking ties
  // deterministically by original operand index.
  SmallVector<unsigned> getSmemOperandOrder(SourceOp op) const {
    SmallVector<unsigned> indices(op.getNumOperands());
    std::iota(indices.begin(), indices.end(), 0);
    auto elemTypes = op.getElementTypes();
    std::sort(indices.begin(), indices.end(), [&](unsigned i, unsigned j) {
      unsigned bwI = elemTypes[i].getIntOrFloatBitWidth();
      unsigned bwJ = elemTypes[j].getIntOrFloatBitWidth();
      if (bwI != bwJ)
        return bwI > bwJ;
      return i < j;
    });
    return indices;
  }

  // Helper to compute the smem bases in both reductions and scans.
  // When `opBaseAligns` is non-null, also records the provable byte alignment
  // of each operand's base pointer from the exact same scratch layout.
  SmallVector<Value>
  getSmemBases(SourceOp op, unsigned elems, ConversionPatternRewriter &rewriter,
               const TargetInfoBase &targetInfo,
               SmallVectorImpl<unsigned> *opBaseAligns = nullptr) const {
    unsigned numOps = op.getNumOperands();
    if (numOps == 0) {
      if (opBaseAligns)
        opBaseAligns->clear();
      return {};
    }

    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    SmallVector<unsigned> indices = getSmemOperandOrder(op);
    auto basePtr =
        LLVM::getSharedMemoryBase(loc, rewriter, targetInfo, op.getOperation());

    unsigned curAlign = 1;
    if (opBaseAligns) {
      // Base alignment comes from `global_smem` (created with 16-byte alignment
      // in TritonGPUToLLVM.cpp::initSharedMemory) intersected with this op's
      // `allocation.offset` (128-byte aligned in Allocation.cpp, including
      // device-function call-site frames).
      if (auto mod = op->template getParentOfType<ModuleOp>()) {
        if (auto globalBase =
                mod.template lookupSymbol<LLVM::GlobalOp>("global_smem")) {
          if (auto align = globalBase.getAlignment())
            curAlign = static_cast<unsigned>(*align);
        }
      }
      if (auto func = op->template getParentOfType<FunctionOpInterface>();
          func && !triton::isKernel(func)) {
        curAlign = std::gcd(curAlign, 128u);
      }
      if (auto offsetAttr =
              op->template getAttrOfType<IntegerAttr>("allocation.offset")) {
        uint64_t offset = offsetAttr.getValue().getZExtValue();
        if (offset != 0)
          curAlign =
              static_cast<unsigned>(std::gcd<uint64_t>(curAlign, offset));
      }
      opBaseAligns->assign(numOps, 1);
    }

    // smemBases[k] is the base pointer for the k-th operand.
    SmallVector<Value> smemBases(numOps);
    for (unsigned i = 0; i < numOps; ++i) {
      unsigned idx = indices[i];
      if (i == 0) {
        smemBases[idx] = basePtr;
      } else {
        unsigned prevIdx = indices[i - 1];
        smemBases[idx] = b.gep(basePtr.getType(), getElementType(op, prevIdx),
                               smemBases[prevIdx], b.i32_val(elems));
      }
      if (opBaseAligns) {
        (*opBaseAligns)[idx] = curAlign;
        unsigned elemBytes =
            (getElementType(op, idx).getIntOrFloatBitWidth() + 7) / 8;
        curAlign = std::gcd(curAlign, elems * elemBytes);
      }
    }
    return smemBases;
  }
};

#endif
