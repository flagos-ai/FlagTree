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
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
 * LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
 * OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
 * WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "TritonPPUGPUTransforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"

namespace mlir {
namespace triton {
namespace gpu {
namespace {

// The allocation extent of a memdesc view has to follow the view's order,
// otherwise the verifier rejects the result ("shape must be <= allocShape").
static SmallVector<int64_t> getPermutedAllocShape(MemDescType srcTy,
                                                  ArrayRef<int32_t> order) {
  SmallVector<int64_t> allocShape =
      applyPermutation(srcTy.getAllocShape().take_back(order.size()), order);
  allocShape.insert(allocShape.begin(), srcTy.getAllocShape().begin(),
                    srcTy.getAllocShape().end() - order.size());
  return allocShape;
}

// [FLAGTREE-PPU-DOT-ATTR] HGGCOptions.dot_k_chunk is published as the module
// attribute `ppu.dot_k_chunk`; the predicates below (rank/K/width/AIU-layout)
// keep every other dot inert.
class SplitDotKChunk : public OpRewritePattern<triton::DotOp> {
public:
  using OpRewritePattern::matchAndRewrite;
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::DotOp dot,
                                PatternRewriter &rewriter) const override {
    auto modOp = dot->getParentOfType<mlir::ModuleOp>();
    auto chunkAttr = modOp
                         ? modOp->getAttrOfType<IntegerAttr>("ppu.dot_k_chunk")
                         : IntegerAttr{};
    if (!chunkAttr || chunkAttr.getInt() <= 0)
      return failure();
    auto aTy = dyn_cast<RankedTensorType>(dot.getA().getType());
    auto bTy = dyn_cast<RankedTensorType>(dot.getB().getType());
    auto dTy = dyn_cast<RankedTensorType>(dot.getType());
    if (!aTy || !bTy || !dTy || aTy.getRank() != 2 || bTy.getRank() != 2)
      return failure();
    const int64_t K = aTy.getShape()[1];
    const int64_t C = chunkAttr.getInt();
    const int64_t minK =
        aTy.getElementType().getIntOrFloatBitWidth() == 8 ? 32 : 16;
    if (C <= 0 || C >= K || K % C != 0 || K % minK != 0 || C % minK != 0)
      return failure();
    // Conservative scope guard: only genuinely wide dots (>= 3 chunks) are
    // split.  Narrow chained dots (e.g. the K == 64 rope and accumulation
    // dots of flash_mla) keep their single-dot form, exactly matching the
    // scope the original per-dot opt-in was validated with.
    if (K <= 2 * C)
      return failure();

    auto aLoad = dot.getA().getDefiningOp<triton::gpu::LocalLoadOp>();
    auto bLoad = dot.getB().getDefiningOp<triton::gpu::LocalLoadOp>();
    if (!aLoad || !bLoad)
      return failure();
    auto aMemTy = dyn_cast<MemDescType>(aLoad.getSrc().getType());
    if (!aMemTy)
      return failure();
    // B is either `local_load(trans(mem))` or `local_load(mem)`; either way the
    // slice has to happen on the *untransposed* tile (verified pattern: MODE
    // 2).
    Value bPre = bLoad.getSrc();
    bool bTransposed = false;
    if (auto tr = bPre.getDefiningOp<triton::gpu::MemDescTransOp>()) {
      ArrayRef<int32_t> order = tr.getOrder();
      if (order.size() != 2 || order[0] != 1 || order[1] != 0)
        return failure();
      bPre = tr.getSrc();
      bTransposed = true;
    }
    auto bMemTy = dyn_cast<MemDescType>(bPre.getType());
    if (!bMemTy)
      return failure();
    // Only after AIU lowering on PPU0010 (v1): that is when the tile is
    // #ppu_aiu_shared, and SharedToDotOperandPPUAIUV1 is the only lowering
    // updated for memdesc_subslice cube offsets.
    auto aAiuEnc =
        dyn_cast<triton::gpu::PPUAIUSharedEncodingAttr>(aMemTy.getEncoding());
    auto bAiuEnc =
        dyn_cast<triton::gpu::PPUAIUSharedEncodingAttr>(bMemTy.getEncoding());
    if (!aAiuEnc || !bAiuEnc || !aAiuEnc.isPPU0010() || !bAiuEnc.isPPU0010())
      return failure();
    const int64_t M = aTy.getShape()[0];
    const int64_t N = bTy.getShape()[1];
    // `bPre` is the tile *before* the transpose view: [N, K] when the dot's B
    // is `local_load(trans(bPre))`, and [K, N] when it is read directly.
    if (bTransposed) {
      if (bMemTy.getShape()[0] != N || bMemTy.getShape()[1] != K)
        return failure();
    } else if (bMemTy.getShape()[0] != K || bMemTy.getShape()[1] != N) {
      return failure();
    }
    // Keep the slices contiguous in the parent extent.
    if (aMemTy.getRank() != 2 || bMemTy.getRank() != 2 ||
        aMemTy.getShape()[0] != M || aMemTy.getShape()[1] != K)
      return failure();

    auto subslice = [&](Value src, ArrayRef<int32_t> offs,
                        ArrayRef<int64_t> shape) -> Value {
      auto srcTy = cast<MemDescType>(src.getType());
      auto resTy =
          MemDescType::get(shape, srcTy.getElementType(), srcTy.getEncoding(),
                           srcTy.getMemorySpace(), srcTy.getMutableMemory(),
                           srcTy.getAllocShape());
      SmallVector<int32_t> offsetsVec(offs.begin(), offs.end());
      return triton::gpu::MemDescSubsliceOp::create(rewriter, dot.getLoc(),
                                                    resTy, src, offsetsVec);
    };

    Value acc = dot.getC();
    const int64_t nChunks = K / C;
    for (int64_t i = 0; i < nChunks; ++i) {
      Value aPiece =
          subslice(aLoad.getSrc(), {0, static_cast<int32_t>(i * C)}, {M, C});
      auto aPieceTy = RankedTensorType::get({M, C}, aTy.getElementType(),
                                            aTy.getEncoding());
      Value aLL = triton::gpu::LocalLoadOp::create(
          rewriter, dot.getLoc(), aPieceTy, aPiece, aLoad.getToken());

      Value bPiece;
      if (bTransposed) {
        // Pre-trans tile is [N, K]: slice the K axis, then transpose the piece.
        // The transposed piece carries the encoding of the *original* trans
        // result (that is the layout the dot operand was built against), and
        // keeps the parent allocation shape.
        bPiece = subslice(bPre, {0, static_cast<int32_t>(i * C)}, {N, C});
        auto origTransEnc =
            cast<MemDescType>(bLoad.getSrc().getType()).getEncoding();
        // A transposed view permutes the allocation extent too, otherwise the
        // verifier rejects the result ("shape must be <= allocShape").
        SmallVector<int64_t> pieceAlloc = getPermutedAllocShape(bMemTy, {1, 0});
        auto bPieceTyMd = MemDescType::get(
            {C, N}, bMemTy.getElementType(), origTransEnc,
            bMemTy.getMemorySpace(), bMemTy.getMutableMemory(), pieceAlloc);
        bPiece = triton::gpu::MemDescTransOp::create(rewriter, dot.getLoc(),
                                                     bPieceTyMd, bPiece,
                                                     ArrayRef<int32_t>{1, 0});
      } else {
        bPiece = subslice(bPre, {static_cast<int32_t>(i * C), 0}, {C, N});
      }
      auto bPieceTy = RankedTensorType::get({C, N}, bTy.getElementType(),
                                            bTy.getEncoding());
      Value bLL = triton::gpu::LocalLoadOp::create(
          rewriter, dot.getLoc(), bPieceTy, bPiece, bLoad.getToken());

      auto newDot = triton::DotOp::create(rewriter, dot.getLoc(), dTy, aLL, bLL,
                                          acc, dot.getInputPrecision(),
                                          dot.getMaxNumImpreciseAcc());
      acc = newDot.getResult();
    }
    rewriter.replaceOp(dot, acc);
    return success();
  }
};

} // namespace
} // namespace gpu
} // namespace triton

#define GEN_PASS_DEF_TRITONPPUSPLITDOTKCHUNKPASS
#include "TritonPPUGPUTransforms/Passes.h.inc"

class TritonPPUSplitDotKChunkPass
    : public impl::TritonPPUSplitDotKChunkPassBase<
          TritonPPUSplitDotKChunkPass> {
public:
  using impl::TritonPPUSplitDotKChunkPassBase<
      TritonPPUSplitDotKChunkPass>::TritonPPUSplitDotKChunkPassBase;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();
    // Belt and braces: the switch is also read by the pattern, so a module
    // without `ppu.dot_k_chunk` is a no-op even if this pass is scheduled.
    if (!m->getAttrOfType<IntegerAttr>("ppu.dot_k_chunk"))
      return;

    mlir::RewritePatternSet patterns(context);
    patterns.add<mlir::triton::gpu::SplitDotKChunk>(context);
    if (applyPatternsGreedily(m, std::move(patterns)).failed()) {
      signalPassFailure();
    }
  }
};

} // namespace mlir
