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

#include "Dialect/TritonPPUGPU/IR/Dialect.h"
#include "TritonPPUGPUToLLVM/AIUUtility.h"
#include "TritonPPUGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {

#define GEN_PASS_DEF_TRITONPPUAIUROWSTRIDEDISPATCHPASS
#include "TritonPPUGPUTransforms/Passes.h.inc"

namespace {

struct RuntimeAIUCopyInfo {
  triton::ppu_gpu::AsyncAIUCopyGlobalToLocalOp op;
  unsigned rowDim;
  unsigned colDim;
  unsigned lhsArg;
  unsigned rhsArg;
};

static bool getRowDims(triton::ppu_gpu::AsyncAIUCopyGlobalToLocalOp op,
                       unsigned &rowDim, unsigned &colDim) {
  auto memTy = dyn_cast<triton::gpu::MemDescType>(op.getResult().getType());
  if (!memTy)
    return false;
  auto encoding =
      dyn_cast<triton::gpu::PPUAIUSharedEncodingAttr>(memTy.getEncoding());
  if (!encoding)
    return false;
  auto order = encoding.getOrder();
  unsigned rank = op.getCoord().size();
  if (rank != 2 || order.size() != 2)
    return false;
  rowDim = order[rank - 1] != 0 ? 1 : 0;
  colDim = 1 - rowDim;
  return true;
}

static std::optional<unsigned> traceToFunctionArg(triton::FuncOp func,
                                                  Value v) {
  while (true) {
    Value next = LLVM::PPU::stripAIUIntExtensions(v);
    if (auto trunc = next.getDefiningOp<arith::TruncIOp>()) {
      v = trunc.getIn();
      continue;
    }
    v = next;
    break;
  }
  auto arg = dyn_cast<BlockArgument>(v);
  if (!arg || arg.getOwner() != &func.getBody().front())
    return std::nullopt;
  return arg.getArgNumber();
}

class TritonPPUAIURowStrideDispatchPass
    : public impl::TritonPPUAIURowStrideDispatchPassBase<
          TritonPPUAIURowStrideDispatchPass> {
public:
  using impl::TritonPPUAIURowStrideDispatchPassBase<
      TritonPPUAIURowStrideDispatchPass>::TritonPPUAIURowStrideDispatchPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    IRRewriter rewriter(&getContext());

    SmallVector<triton::FuncOp> kernels;
    module.walk([&](triton::FuncOp func) {
      if (triton::isKernel(func))
        kernels.push_back(func);
    });

    std::string entries;
    for (triton::FuncOp func : kernels) {
      if (func->hasAttr("ppu.aiu.dispatch"))
        continue;
      SmallVector<RuntimeAIUCopyInfo> infos;
      bool resolvable = true;
      func.walk([&](triton::ppu_gpu::AsyncAIUCopyGlobalToLocalOp op) {
        unsigned rowDim, colDim;
        if (!getRowDims(op, rowDim, colDim))
          return;
        if (LLVM::PPU::getAIURowLayout(op.getStrides(), op.getShape(),
                                       rowDim) !=
            LLVM::PPU::AIURowLayout::Runtime)
          return;
        auto lhs = traceToFunctionArg(func, op.getStrides()[rowDim]);
        auto rhs = traceToFunctionArg(func, op.getShape()[colDim]);
        if (!lhs || !rhs) {
          resolvable = false;
          return;
        }
        infos.push_back({op, rowDim, colDim, *lhs, *rhs});
      });
      if (!resolvable || infos.empty())
        continue;

      std::string funcName = func.getSymName().str();
      std::string genericName = funcName + "__generic";
      if (module.lookupSymbol(genericName))
        continue;
      IRMapping map;
      rewriter.setInsertionPointAfter(func.getOperation());
      auto generic =
          cast<triton::FuncOp>(rewriter.clone(*func.getOperation(), map));
      generic.setSymName(genericName);

      // The fast kernel: every run-time row stride is known to equal its row
      // length on this path, so replace the stride operand with the row length
      // and lower the copy as a dense AIU copy with no run-time checks.
      SmallVector<std::pair<unsigned, unsigned>> checks;
      for (RuntimeAIUCopyInfo info : infos) {
        Value rowLength = info.op.getShape()[info.colDim];
        unsigned strideOperand = 1 + info.op.getCoord().size() +
                                 info.op.getShape().size() + info.rowDim;
        info.op->setOperand(strideOperand, rowLength);
        if (!llvm::is_contained(checks,
                                std::make_pair(info.lhsArg, info.rhsArg)))
          checks.push_back(std::make_pair(info.lhsArg, info.rhsArg));
      }

      std::string checkList;
      for (size_t i = 0; i < checks.size(); ++i) {
        if (i)
          checkList += ",";
        checkList += "[" + std::to_string(checks[i].first) + "," +
                     std::to_string(checks[i].second) + "]";
      }
      if (!entries.empty())
        entries += ",";
      entries += "\"" + funcName + "\":{\"generic\":\"" + genericName +
                 "\",\"checks\":[" + checkList + "]}";
      func->setAttr("ppu.aiu.dispatch", rewriter.getStringAttr("1"));
    }

    if (!entries.empty())
      module->setAttr("ppu.aiu.dispatch",
                      rewriter.getStringAttr("{" + entries + "}"));
  }
};

} // namespace
} // namespace mlir
