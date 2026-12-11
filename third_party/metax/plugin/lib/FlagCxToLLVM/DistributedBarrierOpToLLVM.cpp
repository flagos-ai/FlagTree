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

#include "DistributedBarrierOpToLLVM.h"
#include "tle/dialect/include/Tools/FlagcxUtils.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <limits>
#include <optional>

namespace {

using namespace mlir;
using namespace mlir::triton;

constexpr llvm::StringLiteral kSpaceAttr = "space";
constexpr llvm::StringLiteral kOrderAttr = "order";
constexpr llvm::StringLiteral kIndexAttr = "barrier_index";
constexpr llvm::StringLiteral kContextIdAttr = "context_id";
constexpr llvm::StringLiteral kMemoryScopeAttr = "memory_scope";
constexpr llvm::StringLiteral kGroupKindAttr = "group_kind";

Value getDistDevicePtr(tle::DistributedBarrierOp op,
                       SmallVector<Value> &srcElems) {
  if (!srcElems.empty())
    return srcElems[0];
  else {
    auto func = op->getParentOfType<LLVM::LLVMFuncOp>();
    return func.getArgument(1);
  }
}

struct DistributedBarrierOpConversion
    : public ConvertOpToLLVMPattern<tle::DistributedBarrierOp> {
  // targetInfo stays in the signature because the shared populate helper keeps
  // a uniform API across backends; the communicator barrier itself does not
  // need it.
  DistributedBarrierOpConversion(LLVMTypeConverter &typeConverter,
                                 PatternBenefit benefit,
                                 const TargetInfoBase *targetInfo)
      : ConvertOpToLLVMPattern(typeConverter, benefit) {
    (void)targetInfo;
  }

  LogicalResult
  lowerFlagCxSpaceBarrier(tle::DistributedBarrierOp op, OpAdaptor adaptor,
                          ConversionPatternRewriter &rewriter) const {
    auto spaceAttr = op->getAttrOfType<StringAttr>(kSpaceAttr);
    auto kindAttr = op->getAttrOfType<StringAttr>(kGroupKindAttr);
    auto orderAttr = op.getOrderAttr();
    auto indexAttr = op->getAttrOfType<IntegerAttr>(kIndexAttr);
    auto contextIdAttr = op->getAttrOfType<IntegerAttr>(kContextIdAttr);
    auto memoryScopeAttr = op.getMemoryScopeAttr();
    auto loc = op.getLoc();
    SmallVector<Value> srcElems;
    auto getTeamKind =
        [](StringRef space) -> std::optional<tle::FlagCXTeamKind> {
      return llvm::StringSwitch<std::optional<tle::FlagCXTeamKind>>(space)
          .Case("device", tle::FlagCXTeamKind::INTRA)
          .Case("inter", tle::FlagCXTeamKind::INTER)
          .Case("world", tle::FlagCXTeamKind::WORLD)
          .Default(std::nullopt);
    };
    auto getCoopKind =
        [](StringRef kind) -> std::optional<tle::FlagCXCoopKind> {
      return llvm::StringSwitch<std::optional<tle::FlagCXCoopKind>>(kind)
          .Case("thread", tle::FlagCXCoopKind::THREAD)
          .Case("warp", tle::FlagCXCoopKind::WARP)
          .Case("block", tle::FlagCXCoopKind::BLOCK)
          .Default(std::nullopt);
    };

    auto teamKind = getTeamKind(spaceAttr.getValue());
    auto coopKind = getCoopKind(kindAttr.getValue());
    if (!teamKind)
      return rewriter.notifyMatchFailure(op, "invalid FlagCX team space");
    if (!coopKind)
      return rewriter.notifyMatchFailure(op, "invalid coop_kind");

    if (auto src = adaptor.getSrc())
      srcElems = unpackLLElements(loc, src, rewriter);

    auto comm = getDistDevicePtr(op, srcElems);
    auto teamKindAttr =
        tle::FlagCXTeamKindAttr::get(rewriter.getContext(), *teamKind);
    auto coopKindAttr =
        tle::FlagCXCoopKindAttr::get(rewriter.getContext(), *coopKind);
    auto barrierTypeAttr = op.getBarrierTypeAttr();
#ifdef FLAGCX_ENABLED
    rewriter.replaceOpWithNewOp<tle::FlagCxBarrierOp>(
        op, comm, barrierTypeAttr, teamKindAttr, coopKindAttr, indexAttr,
        contextIdAttr, orderAttr, memoryScopeAttr);
    return success();
#else
    return rewriter.notifyMatchFailure(
        op, "FlagCX support is required for communicator barriers");
#endif
  }
  LogicalResult
  matchAndRewrite(tle::DistributedBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op->getAttrOfType<StringAttr>(kSpaceAttr))
      return lowerFlagCxSpaceBarrier(op, adaptor, rewriter);

    // The cluster, grid and submesh spaces need NVVM/NVGPU/PTX and are lowered
    // by a separate translation unit that only backends with that stack build.
    // Without it no pattern claims those ops, and the conversion target reports
    // them as illegal, so the failure lands at legalization.
    return failure();
  }
};

} // namespace

void mlir::triton::tle::populateDistributedBarrierOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit, const TargetInfoBase *targetInfo) {
  patterns.add<DistributedBarrierOpConversion>(typeConverter, benefit,
                                               targetInfo);
}
