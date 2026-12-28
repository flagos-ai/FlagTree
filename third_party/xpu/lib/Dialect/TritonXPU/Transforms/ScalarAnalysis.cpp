//===----------------------------------------------------------------------===//
// TritonXPUScalarAnalysis pass
//
// Drives the dataflow `ScalarAnalysis` (defined in xpu/include/Analysis/
// ScalarAnalysis.h) to classify every SSA value as Scalar / VectorContig /
// VectorOther starting from `tt.make_range` and `tt.splat`. Then, for every
// `triton_xpu.gm2lm` / `triton_xpu.lm2gm` whose pointer-tensor is
// `splat(scalar_base) + Contig(stride=1)`, mark `offsetState = Continuous`
// and `handwrittenOffsetState = true` so the downstream `OffsetAnalysis`
// preserves the result.
//===----------------------------------------------------------------------===//

#include "triton/Analysis/ScalarAnalysis.h"
#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Analysis/DataFlow/SparseAnalysis.h"
#include "triton/Analysis/NewAnalysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/Transforms/Passes.h"

#include "llvm/Support/Debug.h"
#include <climits>
#include <cstdlib>
#include <string>

#define DEBUG_TYPE "tritonxpu-scalar-analysis"

namespace mlir {
namespace triton {
namespace xpu {

#define GEN_PASS_DEF_TRITONXPUSCALARANALYSIS
#include "triton/Dialect/TritonXPU/Transforms/Passes.h.inc"

namespace {

struct TritonXPUScalarAnalysisPass
    : public impl::TritonXPUScalarAnalysisBase<TritonXPUScalarAnalysisPass> {

  using impl::TritonXPUScalarAnalysisBase<
      TritonXPUScalarAnalysisPass>::TritonXPUScalarAnalysisBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();

    // 1. Run the dataflow analysis over each function body.
    DataFlowSolver solver;
    solver.load<dataflow::DeadCodeAnalysis>();
    solver.load<dataflow::SparseConstantPropagation>();
    solver.load<ScalarAnalysis>();
    if (failed(solver.initializeAndRun(mod))) {
      signalPassFailure();
      return;
    }

    // 2. Walk gm2lm / lm2gm and stamp Continuous + handwritten when the
    //    pointer's classification is exactly VectorContig(stride = 1).
    auto isContig1 = [&](Value ptrTensor) -> bool {
      auto *lattice =
          solver.lookupState<dataflow::Lattice<ScalarValueState>>(ptrTensor);
      if (!lattice)
        return false;
      const ScalarValueState &v = lattice->getValue();
      return v.isContig() && v.stride == 1;
    };

    // The Block* lattice states (BlockScalar / BlockContig) and every
    // offsetState derived from them below (DiscreteSame / LocallyContinuous /
    // LocallyScalar) assume a row-major layout where axis 0 is the (outer) row
    // axis and the contiguous elements run along the innermost axis. The
    // marking helpers read sizePerCore[0] as the per-core row extent, which
    // holds in two cases:
    //   - 1-D order = [0]: a flattened-pointwise tensor (e.g. the view_54
    //     rms_dual_chain gather). There is only one axis, so no inner/outer
    //     inversion is possible and sizePerCore[0] is the per-core extent.
    //   - 2-D order = [1, 0]: axis 1 is the contiguous inner axis, axis 0 is
    //     the row axis; sizePerCore[0] is the per-core row extent.
    // For the transposed 2-D order = [0, 1] (reduce2d / softmax / layernorm
    // layouts where axis 0 is contiguous) the inner/outer roles invert, so
    // refuse to mark from a Block* state and let the gm2lm fall through to the
    // conservative (Unknown) path. This is the consuming-end twin of the order
    // guard in the broadcast transfer function (Analysis/ScalarAnalysis.cpp):
    // the producer refuses to create a Block* for a transposed 2-D broadcast,
    // and here the consumer refuses to act on a transposed 2-D pointer no
    // matter how it was produced (e.g. carried through an order-changing
    // convert_layout). The 1-D order = [0] case must NOT be rejected: it is
    // genuinely row-major and was correctly marked before this guard existed.
    auto isRowMajorLayout = [&](Value ptrTensor) -> bool {
      auto ty = dyn_cast<RankedTensorType>(ptrTensor.getType());
      if (!ty)
        return false;
      auto enc = dyn_cast<triton::xpu::ClusterLayoutAttr>(ty.getEncoding());
      if (!enc)
        return false;
      ArrayRef<unsigned> order = enc.getOrder();
      if (order.size() == 1)
        return order[0] == 0;
      return order.size() == 2 && order[0] == 1 && order[1] == 0;
    };

    // Returns rowLen (>= 2) when the pointer-tensor is BlockContig with
    // stride=1 AND it is a *genuine runtime gather* (its inter-row base comes
    // from a `triton_xpu.load`, the k89 embedding case) AND it is *not
    // provably unsafe* to mark as LocallyContinuous.
    //
    // The downstream lowering treats LocallyContinuous(rowLen=R, rowStride=-1)
    // as "iterate R-lane blocks in linear order, row base is data-dependent".
    // That is correct only for true gathers, where each R-lane row is still
    // walked in element order and the inter-row jump is a runtime value.
    //
    // It is NOT correct for Block* patterns built purely from arithmetic on
    // `arange`, e.g. the cat strided-copy offset `(idx/R)*S + (idx%R)` where
    // the inter-row stride S is a compile-time constant != R. Such patterns
    // can surface as BlockContig with an *unknown* blockStride after the
    // multi-dim index math is combined, which would slip past a "blockStride
    // known && != R" check. Requiring `blockFromLoad` excludes them: they are
    // left to OffsetAnalysis, which computes the correct fixed rowStride.
    //
    // blockFromLoad: true when the BlockContig's inter-row base originates
    // from a `triton_xpu.load` result (i.e., the row base address is truly
    // data-dependent at runtime, not derivable from arithmetic on arange).
    //
    // In aggressive mode (second run after OffsetAnalysis), the blockFromLoad
    // guard is skipped: if OffsetAnalysis already failed (offsetState=-1),
    // we accept arithmetic-derived BlockContig and mark LocallyContinuous as
    // a best-effort fallback.
    //
    // We still reject when blockStride is statically known and != rowLen
    // (e.g. flip's -R) as an extra guard.
    auto getBlockContigRowLen = [&](Value ptrTensor) -> int64_t {
      auto *lattice =
          solver.lookupState<dataflow::Lattice<ScalarValueState>>(ptrTensor);
      if (!lattice)
        return 0;
      const ScalarValueState &v = lattice->getValue();
      if (!v.isBlockContig() || v.stride != 1 || v.rowLen < 2)
        return 0;
      if (!isRowMajorLayout(ptrTensor))
        return 0; // Block* roles assume 1-D order=[0] or 2-D order=[1,0]; see
                  // isRowMajorLayout
      if (!aggressive && !v.blockFromLoad)
        return 0; // not a genuine runtime gather (e.g. cat strided copy)
      if (v.blockStrideKnown && v.blockStride != v.rowLen)
        return 0; // provably unsafe (e.g. flip's -R)
      return v.rowLen;
    };

    auto markContinuous = [&](Operation *op) {
      OpBuilder b(op);
      op->setAttr("offsetState", b.getSI32IntegerAttr(static_cast<int32_t>(
                                     OffsetState::Continuous)));
      op->setAttr("handwrittenOffsetState", b.getBoolAttr(true));
      // Stamp the auxiliary attributes that downstream OffsetAnalysis would
      // otherwise compute via the (now skipped) inference path. For the
      // VectorContig(stride=1) case these values are statically known:
      //   fixedStride = 1 (contiguous element stride)
      //   lrie        = 1 (no runs of identical elements)
      // rowLen / rowStride / tensorColSize remain -1 (only meaningful for
      // LocallyContinuous / multi-row patterns), matching what
      // `getOffsetState` produces for plain Continuous.
      if (isa<triton::xpu::GM2LMOp>(op)) {
        op->setAttr("fixedStride", b.getSI32IntegerAttr(1));
        op->setAttr("lrie", b.getSI32IntegerAttr(1));
      }
    };

    // Stamp LocallyContinuous with the detected rowLen. rowStride is left
    // at -1 because the inter-row stride is data-dependent (e.g. comes from
    // a gather index). The downstream LLVM lowering's LocallyContinuous path
    // handles rowStride==-1 (row-by-row DMA) and even upgrades to Continuous
    // when rowLen % numElems == 0.
    auto markLocallyContinuous = [&](Operation *op, int64_t rowLen) {
      OpBuilder b(op);
      op->setAttr("offsetState", b.getSI32IntegerAttr(static_cast<int32_t>(
                                     OffsetState::LocallyContinuous)));
      op->setAttr("handwrittenOffsetState", b.getBoolAttr(true));
      op->setAttr(
          "rowLen",
          b.getIntegerAttr(b.getIntegerType(64, /*isSigned=*/true), rowLen));
      op->setAttr(
          "rowStride",
          b.getIntegerAttr(b.getIntegerType(64, /*isSigned=*/true), -1));
    };

    // Returns rowLen (>= sizePerCore) when the pointer-tensor is BlockScalar,
    // meaning every `rowLen` lanes share the same address. Only mark when
    // rowLen >= sizePerCore so that within each core the address is uniform.
    auto getBlockScalarRowLen = [&](Value ptrTensor) -> int64_t {
      auto *lattice =
          solver.lookupState<dataflow::Lattice<ScalarValueState>>(ptrTensor);
      if (!lattice)
        return 0;
      const ScalarValueState &v = lattice->getValue();
      if (!v.isBlockScalar() || v.rowLen < 2)
        return 0;
      if (!isRowMajorLayout(ptrTensor))
        return 0; // Block* roles assume 1-D order=[0] or 2-D order=[1,0]; see
                  // isRowMajorLayout
      auto ty = dyn_cast<RankedTensorType>(ptrTensor.getType());
      if (!ty)
        return 0;
      auto enc = dyn_cast<triton::xpu::ClusterLayoutAttr>(ty.getEncoding());
      if (!enc)
        return 0;
      int64_t sizePerCore = enc.getSizePerCore()[0];
      if (sizePerCore <= 0 || v.rowLen % sizePerCore != 0)
        return 0;
      return v.rowLen;
    };

    auto markDiscreteSame = [&](Operation *op, int64_t /*rowLen*/) {
      OpBuilder b(op);
      op->setAttr("offsetState", b.getSI32IntegerAttr(static_cast<int32_t>(
                                     OffsetState::DiscreteSame)));
      op->setAttr("handwrittenOffsetState", b.getBoolAttr(true));
      op->setAttr("fixedStride", b.getSI32IntegerAttr(0));
      op->setAttr("rowLen", b.getIntegerAttr(
                                b.getIntegerType(64, /*isSigned=*/true), -1));
      op->setAttr(
          "rowStride",
          b.getIntegerAttr(b.getIntegerType(64, /*isSigned=*/true), -1));
    };

    // Returns rowLen when the pointer-tensor is BlockScalar and the per-core
    // lane window can be cut into row-aligned groups, i.e. the gm2lm can issue
    // one scalar DMA per group instead of falling back to the per-element
    // Unknown gather.
    //
    // DiscreteSame (getBlockScalarRowLen, tried first) covers the case where a
    // whole core is uniform: rowLen % sizePerCore == 0. The group size used by
    // the lowering is
    //
    //     g = gcd(rowLen, lanesPerCore)
    //
    // which is always row-aligned: a core's lane window starts at a multiple of
    // its lane count and row boundaries are multiples of rowLen, so both are
    // multiples of g and no g-lane group can straddle a row boundary.
    //
    // Two tiers:
    //   * rowLen < sizePerCore && sizePerCore % rowLen == 0 (g == rowLen) is
    //     claimed in both runs -- the long-standing behaviour.
    //   * any other rowLen with g >= 2 is claimed only in aggressive mode, i.e.
    //     only when OffsetAnalysis already gave up (offsetState == -1). This is
    //     the case the old code rejected outright, e.g. the MoE gate gather
    //     with rowLen=1232 / sizePerCore=128, which degenerated into one scalar
    //     DMA plus one i64 divide *per lane*. Restricting it to the aggressive
    //     run matters: for pointers OffsetAnalysis classifies as Discrete it
    //     already emits a single wide DMA plus LM re-indexing, which is cheaper
    //     than numElems/g scalar DMAs, so we must not take those over.
    //
    // The lowering recomputes the gcd against its own numElems (which may be a
    // sub-multiple of sizePerCore after unrolling) rather than trusting a group
    // size stamped here, so the attribute keeps the true rowLen.
    auto getLocalScalarRowLen = [&](Value ptrTensor) -> int64_t {
      // Parked on the FlagTree cluster layouts.
      //
      // With those layouts the state is claimed for shapes the lowering cannot
      // handle: beam_search_score's `offs // V` gather comes out as
      // rowLen=1024 over a 2048-element core (two groups), and
      // ConvertTritonXPUToLLVM then fails with
      //   block with no terminator, has llvm.bitcast (!llvm.ptr) -> !llvm.ptr
      // The same sources built from triton_3.6 (frozen leg f9c5517c) give
      // 1024-element cores there, so the pointer stays Continuous and is never
      // claimed. The 64-group cap below covers the pointwise_dynamic copy
      // kernels but not this one, which is why the cap alone is not enough.
      //
      // Until the lowering is shown to be safe for these layouts, keep the
      // pre-LocallyScalar behaviour (Unknown gather) for every pointer. The
      // rules below are kept intact so the state can be re-enabled here once
      // that is established.
      constexpr bool kEnableLocalScalar = false;
      if (!kEnableLocalScalar)
        return 0;
      auto *lattice =
          solver.lookupState<dataflow::Lattice<ScalarValueState>>(ptrTensor);
      if (!lattice)
        return 0;
      const ScalarValueState &v = lattice->getValue();
      if (!v.isBlockScalar() || v.rowLen < 2)
        return 0;
      if (!isRowMajorLayout(ptrTensor))
        return 0; // Block* roles assume 1-D order=[0] or 2-D order=[1,0]; see
                  // isRowMajorLayout
      auto ty = dyn_cast<RankedTensorType>(ptrTensor.getType());
      if (!ty)
        return 0;
      auto enc = dyn_cast<triton::xpu::ClusterLayoutAttr>(ty.getEncoding());
      if (!enc)
        return 0;
      int64_t sizePerCore = enc.getSizePerCore()[0];
      if (sizePerCore <= 0)
        return 0;
      auto gcd = [](int64_t a, int64_t b) {
        while (b != 0) {
          int64_t t = a % b;
          a = b;
          b = t;
        }
        return a;
      };
      // Cap how many scalar DMAs one core may be given.
      //
      // The lowering emits one DMA per gcd(rowLen, lanes) group, so a core
      // issues sizePerCore / gcd of them. That is the point of the state when
      // the count is small (XPUTC-7716 embedding gather, KTC-8017 MoE gate
      // gather with 1232/128 -> 8 groups per core), but it degrades fast as
      // rowLen shrinks: rowLen=2 over sizePerCore=1024 is 512 DMAs per core
      // per load, and on the FlagGems pointwise_dynamic copy kernels (rank 3
      // and rank 5) that expansion left ConvertTritonXPUToLLVM with
      //   block with no terminator, has llvm.bitcast (!llvm.ptr) -> !llvm.ptr
      // Past the cap the pointer falls back to the Unknown gather, which is
      // what FlagTree main does for every one of these shapes today.
      //
      // Measured on the 45 upstream repeat_interleave self_int cases, one
      // fresh compile cache per run:
      //   no cap / 512 groups   18 failed
      //   256 groups             8 failed
      //   128 groups            all pass
      //    64 groups            all pass
      // 128 is the largest value that passed, so take the next octave down to
      // leave a margin: the cost of being wrong here is a compile failure, not
      // a slow kernel.
      constexpr int64_t kMaxScalarDmaGroupsPerCore = 64;
      auto withinGroupCap = [&](int64_t rowLen) {
        int64_t g = gcd(rowLen, sizePerCore);
        if (g <= 0)
          return false;
        return sizePerCore / g <= kMaxScalarDmaGroupsPerCore;
      };
      if (v.rowLen < sizePerCore && sizePerCore % v.rowLen == 0)
        return withinGroupCap(v.rowLen) ? v.rowLen
                                        : 0; // whole blocks within a core
      if (aggressive && gcd(v.rowLen, sizePerCore) >= 2)
        return withinGroupCap(v.rowLen)
                   ? v.rowLen
                   : 0; // row-aligned groups, better than the Unknown gather
      return 0;
    };

    auto markLocallyScalar = [&](Operation *op, int64_t rowLen) {
      OpBuilder b(op);
      op->setAttr("offsetState", b.getSI32IntegerAttr(static_cast<int32_t>(
                                     OffsetState::LocallyScalar)));
      op->setAttr("handwrittenOffsetState", b.getBoolAttr(true));
      // INT32_MIN keeps the consuming load off the DiscreteSame(stride==0)
      // path; OffsetAnalysis stamps isDiscrete=true so it uses the per-lane LM
      // read.
      op->setAttr("fixedStride", b.getSI32IntegerAttr(INT32_MIN));
      op->setAttr(
          "rowLen",
          b.getIntegerAttr(b.getIntegerType(64, /*isSigned=*/true), rowLen));
      op->setAttr(
          "rowStride",
          b.getIntegerAttr(b.getIntegerType(64, /*isSigned=*/true), -1));
      // In aggressive mode OffsetAnalysis has already run, so it will not get
      // another chance to propagate the state onto the consuming load. The
      // grouped gm2lm hands out one LM slot per group instead of one per lane,
      // which is only read correctly by the per-lane (discrete) LM path -- a
      // vectorized load would read the unwritten slots inside each group. Stamp
      // the load here with exactly what OffsetAnalysis would have stamped.
      for (Operation *user : op->getResult(0).getUsers()) {
        if (auto loadOp = dyn_cast<triton::xpu::LoadOp>(user)) {
          loadOp->setAttr("stride", b.getSI32IntegerAttr(INT32_MIN));
          loadOp->setAttr("isDiscrete", b.getBoolAttr(true));
        }
      }
    };

    // In aggressive mode, only update ops where offsetState is still -1
    // (i.e., OffsetAnalysis failed to determine the state).
    auto shouldSkipInAggressive = [&](Operation *op) -> bool {
      if (!aggressive)
        return false;
      auto attr = op->getAttrOfType<IntegerAttr>("offsetState");
      if (!attr)
        return false; // no attr means not yet processed, ok to mark
      return attr.getValue().getSExtValue() !=
             -1; // already has valid state, skip
    };

    mod.walk([&](Operation *op) {
      if (auto gm2lm = dyn_cast<triton::xpu::GM2LMOp>(op)) {
        if (gm2lm.getHandwrittenOffsetState())
          return;
        if (shouldSkipInAggressive(op))
          return;
        if (isContig1(gm2lm.getPtr())) {
          markContinuous(op);
          return;
        }
        if (int64_t rl = getBlockContigRowLen(gm2lm.getPtr())) {
          markLocallyContinuous(op, rl);
          return;
        }
        if (int64_t rl = getBlockScalarRowLen(gm2lm.getPtr())) {
          markDiscreteSame(op, rl);
          return;
        }
        if (int64_t rl = getLocalScalarRowLen(gm2lm.getPtr())) {
          markLocallyScalar(op, rl);
          return;
        }
        return;
      }
      if (auto lm2gm = dyn_cast<triton::xpu::LM2GMOp>(op)) {
        if (lm2gm.getHandwrittenOffsetState())
          return;
        if (shouldSkipInAggressive(op))
          return;
        if (isContig1(lm2gm.getPtr())) {
          markContinuous(op);
          return;
        }
        // dont mark locally continuous or DiscreteSame for lm2gm
        // if (int64_t rl = getBlockContigRowLen(lm2gm.getPtr())) {
        //   markLocallyContinuous(op, rl);
        //   return;
        // }
        // if (int64_t rl = getBlockScalarRowLen(lm2gm.getPtr())) {
        //   markDiscreteSame(op, rl);
        // }
        return;
      }
    });

    // 3. Debug mode: stamp every tensor result with its lattice state.
    //    Enable via env TRITONXPU_SCALAR_ANALYSIS_DEBUG=1
    if (std::getenv("TRITONXPU_SCALAR_ANALYSIS_DEBUG")) {
      mod.walk([&](Operation *op) {
        for (Value res : op->getResults()) {
          auto *lattice =
              solver.lookupState<dataflow::Lattice<ScalarValueState>>(res);
          if (!lattice)
            continue;
          const ScalarValueState &v = lattice->getValue();
          std::string desc;
          llvm::raw_string_ostream os(desc);
          v.print(os);
          OpBuilder b(op);
          op->setAttr("scalar_state", b.getStringAttr(desc));
        }
      });
    }
  }
};

} // namespace
} // namespace xpu
} // namespace triton
} // namespace mlir
