/*
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to permit
 * persons to whom the Software is furnished to do so, subject to the
 * following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include "TleFuseExtractTileStoreutils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "tle/dialect/include/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::triton::tle {

namespace ttg = mlir::triton::gpu;

#define GEN_PASS_DEF_TRITONTLEFUSEEXTRACTTILESTORE
#include "tle/dialect/include/Transforms/Passes.h.inc"

namespace {

/// Match the post-layout-selection form
///
///   %blocked = ttg.convert_layout %mma
///   %tile = tle.extract_tile %blocked[%index]
///   %stored = optional ttg.convert_layout %tile
///   ttg.local_store %stored, %dst
///
/// and replace it with a destination-style operation that never materializes
/// the intermediate blocked register tensor.
static bool tryFuseExtractTileStore(ttg::LocalStoreOp store,
                                    bool supportsStMatrix) {
  Value storedValue = store.getSrc();
  ttg::ConvertLayoutOp resultConvert =
      storedValue.getDefiningOp<ttg::ConvertLayoutOp>();
  if (resultConvert) {
    if (!resultConvert->hasOneUse())
      return false;
    storedValue = resultConvert.getSrc();
  }

  auto extract = storedValue.getDefiningOp<ExtractTileOp>();
  if (!extract || !extract->hasOneUse())
    return false;

  Value source = extract.getSrc();
  ttg::ConvertLayoutOp sourceConvert =
      source.getDefiningOp<ttg::ConvertLayoutOp>();
  if (sourceConvert) {
    // If another user still needs the converted full tensor, fusing this store
    // would not eliminate the expensive conversion and may duplicate work.
    if (!sourceConvert->hasOneUse())
      return false;
    source = sourceConvert.getSrc();
  }

  auto sourceTy = dyn_cast<RankedTensorType>(source.getType());
  auto dstTy = dyn_cast<ttg::MemDescType>(store.getDst().getType());
  auto tileShape = extract->getAttrOfType<DenseI64ArrayAttr>("tile_shape");
  if (!sourceTy || !dstTy || !tileShape)
    return false;
  if (!isa<ttg::NvidiaMmaEncodingAttr>(sourceTy.getEncoding()))
    return false;
  if (!isa<ttg::SharedMemorySpaceAttr>(dstTy.getMemorySpace()) ||
      !dstTy.getMutableMemory())
    return false;
  if (sourceTy.getElementType() != dstTy.getElementType() ||
      sourceTy.getRank() != dstTy.getRank() ||
      !llvm::equal(tileShape.asArrayRef(), dstTy.getShape()))
    return false;

  // Only fuse when the destination-style op is guaranteed to use stmatrix.
  // Scalar cases retain the original convert/extract/local_store chain.
  if (failed(detail::buildStMatrixStorePlan(sourceTy, dstTy, extract.getIndex(),
                                            tileShape.asArrayRef(), store,
                                            supportsStMatrix)))
    return false;

  OpBuilder builder(store);
  builder.create<ExtractTileStoreOp>(store.getLoc(), source, store.getDst(),
                                     extract.getIndex(), tileShape);

  store.erase();
  if (resultConvert && resultConvert->use_empty())
    resultConvert.erase();
  if (extract->use_empty())
    extract.erase();
  if (sourceConvert && sourceConvert->use_empty())
    sourceConvert.erase();
  return true;
}

// Follow arithmetic index expressions only; loop-carried state is deliberately
// not treated as a constant induction-variable expression.
static bool indexDependsOn(Value index, Value iv) {
  SmallVector<Value> worklist{index};
  llvm::SmallPtrSet<Operation *, 16> visited;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (value == iv)
      return true;
    Operation *def = value.getDefiningOp();
    if (!def || def->getName().getDialectNamespace() != "arith" ||
        !visited.insert(def).second)
      continue;
    llvm::append_range(worklist, def->getOperands());
  }
  return false;
}

static bool isSmallConstantLoop(scf::ForOp loop) {
  APInt lb, ub, step;
  if (!matchPattern(loop.getLowerBound(), m_ConstantInt(&lb)) ||
      !matchPattern(loop.getUpperBound(), m_ConstantInt(&ub)) ||
      !matchPattern(loop.getStep(), m_ConstantInt(&step)))
    return false;
  // Conservative range also avoids signed overflow in trip-count arithmetic.
  if (lb.getBitWidth() > 64 || ub.getBitWidth() > 64 ||
      step.getBitWidth() > 64 || lb.isNegative() || ub.isNegative() ||
      step.isNegative() || step.isZero() || ub.ule(lb))
    return false;
  uint64_t distance = ub.getZExtValue() - lb.getZExtValue();
  uint64_t stride = step.getZExtValue();
  uint64_t count = distance / stride + (distance % stride != 0);
  return count <= 16;
}

static LogicalResult unrollExtractTileStoreLoops(Operation *root) {
  SmallVector<scf::ForOp> loops;
  // Post-order is already inner-first: do NOT reverse this list.
  root->walk<WalkOrder::PostOrder>([&](scf::ForOp loop) {
    loops.push_back(loop);
  });
  bool changed = false;
  // Bound total expansion as well as per-loop trip count for nested loops.
  uint64_t remainingExpansion = 4096;
  for (scf::ForOp loop : loops) {
    if (!isSmallConstantLoop(loop))
      continue;
    bool relevant = false;
    loop.walk([&](ExtractTileStoreOp store) {
      relevant |= indexDependsOn(store.getIndex(), loop.getInductionVar());
    });
    if (!relevant)
      continue;
    uint64_t bodySize = 0;
    loop.walk([&](Operation *) { ++bodySize; });
    // Use the maximum factor as a conservative code-growth estimate.
    if (bodySize > remainingExpansion / 16)
      continue;
    if (succeeded(mlir::loopUnrollFull(loop))) {
      remainingExpansion -= bodySize * 16;
      changed = true;
    }
  }
  if (!changed)
    return success();
  // The greedy driver folds constants even with an empty pattern set. Keep
  // cleanup in this pass so LLVM lowering receives constant tile indices.
  RewritePatternSet patterns(root->getContext());
  return applyPatternsGreedily(root, std::move(patterns));
}

class FuseExtractTileStorePass
    : public impl::TritonTleFuseExtractTileStoreBase<
          FuseExtractTileStorePass> {
  void runOnOperation() override {
    auto target = getOperation()->getAttrOfType<StringAttr>("ttg.target");
    StringRef targetValue = target ? target.getValue() : StringRef();
    int capability = 0;
    bool supportsStMatrix = targetValue.consume_front("cuda:") &&
                            !targetValue.getAsInteger(10, capability) &&
                            capability >= 90;

    SmallVector<ttg::LocalStoreOp> stores;
    getOperation().walk(
        [&](ttg::LocalStoreOp store) { stores.push_back(store); });
    for (ttg::LocalStoreOp store : stores)
      if (store)
        (void)tryFuseExtractTileStore(store, supportsStMatrix);

    if (failed(unrollExtractTileStoreLoops(getOperation())))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::triton::tle
