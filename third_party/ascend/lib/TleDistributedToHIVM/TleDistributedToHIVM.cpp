/* Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "ascend/include/TleDistributedToHIVM/Passes.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_TLEDISTRIBUTEDTOHIVM
#include "ascend/include/TleDistributedToHIVM/Passes.h.inc"
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace mlir::triton;
namespace tt = mlir::triton;
namespace tle = mlir::triton::tle;
namespace hivm = mlir::hivm;

namespace {

static bool functionHasDot(Operation *op) {
  auto func = op->getParentOfType<tt::FuncOp>();
  if (!func)
    return false;
  bool hasDot = false;
  func.walk([&](Operation *nested) {
    if (isa<tt::DotOp>(nested))
      hasDot = true;
  });
  return hasDot;
}

struct TleDistributedToHIVMPass
    : public mlir::triton::impl::TleDistributedToHIVMBase<TleDistributedToHIVMPass> {
  TleDistributedToHIVMPass() = default;
  explicit TleDistributedToHIVMPass(const std::string &path)
      : mlir::triton::impl::TleDistributedToHIVMBase<TleDistributedToHIVMPass>(
            TleDistributedToHIVMOptions{path}) {}

  hivm::CustomOp createFlagcxOp(IRRewriter &rewriter, Operation *srcOp,
                                StringRef symbol, ValueRange operands,
                                TypeRange resultTypes, bool isPure) {
    Location loc = srcOp->getLoc();
    std::string opName = ("dist." + symbol).str();
    auto customOp = rewriter.create<hivm::CustomOp>(
        loc, resultTypes, opName, operands, ValueRange{}, ValueRange{},
        isPure);
    auto *ctx = rewriter.getContext();
    customOp.setCoreType(functionHasDot(srcOp)
                             ? hivm::TCoreType::CUBE_AND_VECTOR
                             : hivm::TCoreType::VECTOR);
    customOp.setPipe(hivm::PIPE::PIPE_S);
    customOp.setVFMode(hivm::VFMode::SIMD);
    customOp->setAttr("hivm.is_distributed", rewriter.getUnitAttr());
    customOp->setAttr("symbol", rewriter.getStringAttr(symbol));
    std::string bcPath = bitcodePath;
    if (!bcPath.empty())
      customOp->setAttr("bitcode", rewriter.getStringAttr(bcPath));
    customOp->setAttr("gm_addr_args_indices",
                      DenseI32ArrayAttr::get(ctx, ArrayRef<int32_t>{}));
    return customOp;
  }

  LogicalResult lowerRankQuery(IRRewriter &rewriter, Operation *op,
                               StringRef symbol, Value comm) {
    if (!comm)
      return op->emitError()
             << "TLE distributed operation requires a communicator handle "
                "(pass a DistributedRtContext as device_dptr)";
    if (op->getNumResults() != 1)
      return op->emitError() << "expected a single result";
    auto customOp =
        createFlagcxOp(rewriter, op, symbol, ValueRange{comm},
                       TypeRange{op->getResult(0).getType()}, /*isPure=*/true);
    rewriter.replaceOp(op, customOp.getResults());
    return success();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<Operation *> ops;
    module.walk([&](Operation *op) {
      if (isa<tle::GetDeviceIdOp, tle::GetWorldRankOp, tle::GetNumPesOp>(op))
        ops.push_back(op);
    });

    IRRewriter rewriter(&getContext());
    bool hadFailure = false;
    for (Operation *op : ops) {
      rewriter.setInsertionPoint(op);
      LogicalResult res = success();
      if (auto getDevice = dyn_cast<tle::GetDeviceIdOp>(op)) {
        res = lowerRankQuery(rewriter, op, "flagcxDevCommGetIntraRank",
                             getDevice.getInput());
      } else if (auto getWorld = dyn_cast<tle::GetWorldRankOp>(op)) {
        res = lowerRankQuery(rewriter, op, "flagcxDevCommGetRank",
                             getWorld.getInput());
      } else if (auto getNumPes = dyn_cast<tle::GetNumPesOp>(op)) {
        res = lowerRankQuery(rewriter, op, "flagcxDevCommGetIntraSize",
                             getNumPes.getSrc());
      }
      if (failed(res)) {
        hadFailure = true;
        break;
      }
    }
    if (hadFailure)
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createTleDistributedToHIVMPass() {
  return std::make_unique<TleDistributedToHIVMPass>();
}

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createTleDistributedToHIVMPass(const std::string &bitcodePath) {
  return std::make_unique<TleDistributedToHIVMPass>(bitcodePath);
}
