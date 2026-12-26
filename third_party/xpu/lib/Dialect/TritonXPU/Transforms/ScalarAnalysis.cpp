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

    // Whether `v` has one value for every lane: a scalar, or a splat of one.
    auto isLaneUniform = [&](Value v) -> bool {
      if (!isa<RankedTensorType>(v.getType()))
        return true;
      if (auto splat = v.getDefiningOp<triton::SplatOp>())
        return !isa<RankedTensorType>(splat.getSrc().getType());
      if (auto cst = v.getDefiningOp<arith::ConstantOp>())
        if (auto dense = dyn_cast<DenseElementsAttr>(cst.getValue()))
          return dense.isSplat();
      return false;
    };
    auto isCast = [](Operation *def) {
      return isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
                 arith::IndexCastOp, triton::xpu::ConvertLayoutOp>(def);
    };
    auto stripCasts = [&](Value v) -> Value {
      while (v.getDefiningOp() && isCast(v.getDefiningOp()))
        v = v.getDefiningOp()->getOperand(0);
      return v;
    };

    // The index tensor behind the runs of a gather, i.e. of `x % N`.
    auto runIndexOf = [&](Value v) -> Value {
      Operation *rem = stripCasts(v).getDefiningOp();
      if (!isa<arith::RemSIOp, arith::RemUIOp>(rem) ||
          !isLaneUniform(rem->getOperand(1)))
        return Value();
      return stripCasts(rem->getOperand(0));
    };

    // The tensor an index is cut from: `y // c` and `y % c` with a
    // lane-uniform `c` are both cut from `y`.
    auto baseIndexOf = [&](Value v) -> Value {
      if (!v)
        return Value();
      v = stripCasts(v);
      while (auto *def = v.getDefiningOp()) {
        if (!isa<arith::RemSIOp, arith::RemUIOp, arith::DivSIOp,
                 arith::DivUIOp>(def) ||
            !isLaneUniform(def->getOperand(1)))
          break;
        v = stripCasts(def->getOperand(0));
      }
      return v;
    };

    // The index tensor behind the row number of a gather. From the row term
    // it follows integer arithmetic between operands cut from one index
    // tensor, the negative-index wrap of the loaded row, the load and the
    // gm2lm that read it, up to the division `y // c` that indexes the row
    // table; divisions and remainders on the loaded value are stepped
    // through. Null when the row number is not of that form.
    std::function<Value(Value)> rowIndexOf = [&](Value v) -> Value {
      v = stripCasts(v);
      Operation *def = v.getDefiningOp();
      if (!def)
        return Value();
      if (isa<arith::RemSIOp, arith::RemUIOp, arith::DivSIOp, arith::DivUIOp>(
              def)) {
        if (Value inner = rowIndexOf(def->getOperand(0)))
          return inner; // a division or remainder on the loaded value
        bool isDiv = isa<arith::DivSIOp, arith::DivUIOp>(def);
        if (isDiv && isLaneUniform(def->getOperand(1)))
          return stripCasts(def->getOperand(0)); // `y // c`
        return Value();
      }
      if (auto sel = dyn_cast<arith::SelectOp>(def)) {
        // `select(row < 0, row + size, row)` is a function of the loaded row.
        if (!isLoadedRowWrap(sel))
          return Value();
        return rowIndexOf(sel.getFalseValue());
      }
      if (auto load = dyn_cast<triton::xpu::LoadOp>(def))
        return rowIndexOf(load.getPtr());
      if (auto gm2lm = dyn_cast<triton::xpu::GM2LMOp>(def))
        return rowIndexOf(gm2lm.getPtr());
      if (auto mask = dyn_cast<triton::xpu::GM2LMMaskOp>(def))
        return rowIndexOf(mask.getPtr());
      if (auto addPtr = dyn_cast<triton::AddPtrOp>(def)) {
        if (!isLaneUniform(addPtr.getPtr()))
          return Value();
        return rowIndexOf(addPtr.getOffset());
      }
      if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def)) {
        // Every lane-varying operand is cut from the same index tensor. A row
        // term can have two, e.g. the column block `16 * ((x // 128) % 33)`
        // next to the rows `N * row` of a gather fused with a transposed
        // read, and a row table read through `8 * (x // 4224) + (x % 128) //
        // 16`.
        Value index;
        for (Value operand : def->getOperands()) {
          if (isLaneUniform(stripCasts(operand)))
            continue;
          Value inner = rowIndexOf(operand);
          if (!inner)
            return Value();
          inner = baseIndexOf(inner);
          if (index && index != inner)
            return Value(); // cut from two index tensors
          index = inner;
        }
        return index;
      }
      return Value();
    };

    // Whether the runs and the rows of the gather behind `pointer` come from
    // the same index tensor: the pointer is `base + (x % N + row term)` and
    // the row term is a row index `x // c` read from memory.
    auto cutFromSameIndex = [&](Value pointer) -> bool {
      auto addPtr = stripCasts(pointer).getDefiningOp<triton::AddPtrOp>();
      if (!addPtr)
        return false;
      Operation *sum = stripCasts(addPtr.getOffset()).getDefiningOp();
      if (!isa<arith::AddIOp, arith::SubIOp>(sum))
        return false;
      for (Value runTerm : {sum->getOperand(0), sum->getOperand(1)}) {
        Value rowTerm = sum->getOperand(1) == runTerm ? sum->getOperand(0)
                                                      : sum->getOperand(1);
        auto *runState =
            solver.lookupState<dataflow::Lattice<ScalarValueState>>(runTerm);
        auto *rowState =
            solver.lookupState<dataflow::Lattice<ScalarValueState>>(rowTerm);
        if (!runState || !rowState || !runState->getValue().isBlockContig() ||
            !rowState->getValue().isBlockScalar())
          continue;
        Value run = runIndexOf(runTerm), row = rowIndexOf(rowTerm);
        if (!run || !row)
          return false;
        run = baseIndexOf(run);
        row = baseIndexOf(row);
        return run == row;
      }
      return false;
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
      // The row term of a genuine gather is read from memory. The address is
      // `x % N + N * f(table[y // c])`, and the lattice keeps the N-lane runs
      // of `x % N` whenever N divides c, also when y is a shifted copy of x:
      // the rows then restart inside the runs, and a run copied from one
      // address would read the wrong row. So the runs and the rows have to be
      // cut from the same index tensor.
      if (v.blockFromLoad && !cutFromSameIndex(ptrTensor))
        return 0;
      if (!v.blockStrideKnown) {
        // Without an inter-row stride the lowering locates the runs on the lane
        // grid of a core: it takes lane i * rowLen as the start of run i when
        // rowLen divides the lanes of a core, and copies the whole core window
        // as one run when the lanes of a core divide rowLen. Either way the
        // runs have to restart on that grid. The restart granularity is the
        // baseAlign, e.g. 8 for `(x + 8) % 32`, whose runs start between the
        // lanes the lowering would read; baseAlign 0 is an exactly-zero base,
        // which restarts on every grid.
        auto enc = dyn_cast_or_null<triton::xpu::ClusterLayoutAttr>(
            cast<RankedTensorType>(ptrTensor.getType()).getEncoding());
        if (!enc)
          return 0;
        int64_t lanes = 1;
        for (int64_t n : enc.getSizePerCore())
          lanes *= n;
        if (lanes <= 0)
          return 0;
        auto covers = [&](int64_t unit) {
          return v.baseAlign == 0 || (v.baseAlign % unit) == 0;
        };
        if ((lanes % v.rowLen == 0 && !covers(v.rowLen)) ||
            (v.rowLen % lanes == 0 && !covers(lanes)))
          return 0;
      }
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
      // When rowLen is not trusted, it is not the number of lanes that share
      // a value (see ScalarValueState::constancy): a core that starts between
      // two multiples of rowLen sees the value change inside its lane window.
      // The core is uniform only when a constancy group covers all its lanes.
      if (!v.rowLenTrusted) {
        int64_t lanes = 1;
        for (int64_t n : enc.getSizePerCore())
          lanes *= n;
        if (v.constancy == 0 || v.constancy % lanes != 0)
          return 0;
      }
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

    // Calls `visit(user, v)` for every user `user` of a value `v` that the
    // gm2lm feeds, directly or through the ops that only pass an integer value
    // on (the load, casts, integer arithmetic, reshape-free layout changes).
    // Stops when `visit` returns true, and returns that value.
    auto forEachValueUser =
        [&](triton::xpu::GM2LMOp gm2lm,
            llvm::function_ref<bool(Operation *, Value)> visit) -> bool {
      llvm::SmallPtrSet<Operation *, 16> visited;
      llvm::SmallVector<Value> worklist{gm2lm.getResult()};
      while (!worklist.empty()) {
        Value v = worklist.pop_back_val();
        for (Operation *user : v.getUsers()) {
          if (visit(user, v))
            return true;
          if (isa<triton::xpu::LoadOp, triton::xpu::ConvertLayoutOp,
                  triton::ExpandDimsOp, triton::BroadcastOp,
                  triton::xpu::BroadcastOp, arith::AddIOp, arith::SubIOp,
                  arith::MulIOp, arith::DivSIOp, arith::DivUIOp, arith::RemSIOp,
                  arith::RemUIOp, arith::ExtSIOp, arith::ExtUIOp,
                  arith::TruncIOp, arith::IndexCastOp, arith::SelectOp,
                  arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::ShLIOp,
                  arith::ShRUIOp, arith::ShRSIOp>(user)) {
            if (visited.insert(user).second)
              for (Value res : user->getResults())
                worklist.push_back(res);
          }
        }
      }
      return false;
    };

    // Whether the value the gm2lm loads indexes another load, i.e. is the row
    // number of a gather `x % N + N * row`.
    auto indexesAnotherLoad = [&](triton::xpu::GM2LMOp gm2lm) -> bool {
      return forEachValueUser(gm2lm, [](Operation *user, Value v) {
        auto addPtr = dyn_cast<triton::AddPtrOp>(user);
        return addPtr && addPtr.getOffset() == v;
      });
    };

    // Whether a load the value of the gm2lm indexes carries a mask, i.e. is
    // read from its live lanes only.
    auto indexesMaskedLoad = [&](triton::xpu::GM2LMOp gm2lm) -> bool {
      return forEachValueUser(gm2lm, [&](Operation *user, Value v) {
        auto addPtr = dyn_cast<triton::AddPtrOp>(user);
        if (!addPtr || addPtr.getOffset() != v)
          return false;
        // The pointer may reach the load through layout bridges.
        llvm::SmallVector<Value> pointers{addPtr.getResult()};
        while (!pointers.empty()) {
          Value pointer = pointers.pop_back_val();
          for (Operation *u : pointer.getUsers()) {
            if (auto load = dyn_cast<triton::xpu::GM2LMOp>(u)) {
              if (load.getLen())
                return true;
            } else if (isa<triton::xpu::GM2LMMaskOp>(u)) {
              return true;
            } else if (isa<triton::xpu::ConvertLayoutOp>(u)) {
              pointers.push_back(u->getResult(0));
            }
          }
        }
        return false;
      });
    };

    // The gathers whose LocallyContinuous mark the aggressive run takes back
    // (markUndetermined). The main walk of that run leaves them undetermined.
    llvm::SetVector<Operation *> undeterminedGathers;

    // Row loads of the gathers that carry restartAlign (see
    // undoGathersOfMaskedRowLoad). Such a gather only reads the address of
    // lanes that are live, and a live lane carries its own row number however
    // its row load is lowered. So the row load may be grouped in the
    // aggressive run, which saves the per-lane read when OffsetAnalysis cannot
    // classify its index.
    llvm::SetVector<Operation *> rowLoadsOfCopiedRuns;

    // Smallest number of lanes over which a gm2lm is grouped by the constancy
    // of its pointer. A core then issues lanes / constancy scalar DMAs instead
    // of one wide DMA plus per-lane re-indexing, so the gain shrinks with the
    // group size. Measured on XPU3 with 128 lanes per core
    // (third_party/xpu/test/bench_divsi_uniform_group.py): with 8 and 16
    // lanes the load is 1.6-2.1x faster than with the wide DMA, 4 lanes gain
    // 5% on the one case above 1 ms, and for 2 lanes the difference changes
    // sign between runs. Indices with 528 / 1232 / 1584 rows all give 16.
    constexpr int64_t minUniformGroup = 8;

    // Returns the number of lanes over which the pointer-tensor is uniform
    // when the per-core lane window can be cut into aligned groups of that
    // many lanes, i.e. the gm2lm can issue one scalar DMA per group instead
    // of falling back to the per-element Unknown gather.
    //
    // DiscreteSame (getBlockScalarRowLen, tried first) covers the case where a
    // whole core is uniform: rowLen % sizePerCore == 0. The group size used by
    // the lowering is
    //
    //     g = gcd(len, lanesPerCore)
    //
    // where `len` is the number returned here. A core's lane window starts at
    // a multiple of its lane count and the pointer is uniform on every group
    // of `len` lanes counted from lane 0 of the tensor, so both are multiples
    // of g and no g-lane group straddles a change of the pointer.
    //
    // `len` is the rowLen of the BlockScalar, unless the state tracks a
    // constancy. That is the case for a quotient `x // c` whose index base is
    // not a multiple of c, and for arithmetic on it: a core that starts
    // between two multiples of c sees the value change at any lane, so
    // rowLen (= c) is more than a core can rely on, while the value is
    // constant on every group of constancy lanes wherever the core starts.
    // Such a pointer is grouped by its constancy when those groups are long
    // enough, and left to OffsetAnalysis otherwise; grouping it by rowLen
    // would read lanes that do not share an address.
    //
    // A load whose value indexes another load is left to OffsetAnalysis when
    // its rowLen cannot be relied on: a gather reads a few of the row values
    // per core only, and the block read OffsetAnalysis picks for such a load
    // is then cheaper than one scalar DMA per group. A row index whose base is
    // a multiple of c keeps the rules it had before. Two exceptions. A row
    // load of a gather that carries restartAlign, see rowLoadsOfCopiedRuns.
    // And an unmasked one that indexes unmasked loads only and that
    // OffsetAnalysis leaves undetermined: in the aggressive run it would be
    // read per lane, which the groups beat.
    //
    // Two tiers:
    //   * len < sizePerCore && sizePerCore % len == 0 (g == len) is claimed
    //     in both runs -- the long-standing behaviour.
    //   * any other len with g >= 2 is claimed only in aggressive mode, i.e.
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
    // size stamped here, so the attribute keeps `len`.
    auto getLocalScalarRowLen = [&](triton::xpu::GM2LMOp gm2lm) -> int64_t {
      Value ptrTensor = gm2lm.getPtr();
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
      if (!v.rowLenTrusted) {
        // rowLen is not the number of lanes that share a value: the constancy
        // is (see ScalarValueState::constancy). The group is cut to fit the
        // lanes of a core, so the threshold applies to that length.
        // The constancy is 0 when the state does not say how many lanes
        // share a value: nothing is grouped then.
        if (v.constancy == 0 || gcd(v.constancy, sizePerCore) < minUniformGroup)
          return 0;
        // In the aggressive run an unmasked row load that OffsetAnalysis left
        // undetermined would be read per lane when every load it indexes is
        // unmasked too, and the groups are faster than that.
        bool perLaneOtherwise =
            aggressive && !gm2lm.getLen() && !indexesMaskedLoad(gm2lm);
        if (indexesAnotherLoad(gm2lm) &&
            !rowLoadsOfCopiedRuns.contains(gm2lm.getOperation()) &&
            !perLaneOtherwise)
          return 0;
        int64_t len = v.constancy;
        if (len < sizePerCore && sizePerCore % len == 0)
          return withinGroupCap(len) ? len : 0; // whole groups within a core
        if (aggressive)
          return withinGroupCap(len)
                     ? len
                     : 0; // groups of gcd(len, sizePerCore) lanes
        return 0;
      }
      int64_t len = v.rowLen;
      if (len < sizePerCore && sizePerCore % len == 0)
        return withinGroupCap(len) ? len : 0; // whole blocks within a core
      if (aggressive && gcd(len, sizePerCore) >= 2)
        return withinGroupCap(len)
                   ? len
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

    // Take back the LocallyContinuous mark of a gather: it is lowered like any
    // op OffsetAnalysis did not determine, i.e. per lane. A gather whose state
    // was forced from the source carries a fixed stride of 1 after
    // OffsetAnalysis; left in place it would turn the per-lane copy into one
    // contiguous block from the address of lane 0.
    auto markUndetermined = [&](triton::xpu::GM2LMOp op) {
      OpBuilder b(op);
      undeterminedGathers.insert(op);
      op->setAttr("offsetState",
                  b.getSI32IntegerAttr(static_cast<int32_t>(-1)));
      op->setAttr("handwrittenOffsetState", b.getBoolAttr(false));
      op->setAttr("fixedStride", b.getSI32IntegerAttr(INT32_MIN));
      auto i64 = b.getIntegerType(64, /*isSigned=*/true);
      op->setAttr("rowLen", b.getIntegerAttr(i64, -1));
      op->setAttr("rowStride", b.getIntegerAttr(i64, -1));
    };

    // The lanes of a gather's core and the length of its runs.
    auto lanesAndRunLen =
        [&](triton::xpu::GM2LMOp gather) -> std::pair<int64_t, int64_t> {
      int64_t runLen = getBlockContigRowLen(gather.getPtr());
      auto ptrTy = dyn_cast<RankedTensorType>(gather.getPtr().getType());
      auto enc = dyn_cast_or_null<triton::xpu::ClusterLayoutAttr>(
          ptrTy ? ptrTy.getEncoding() : Attribute());
      if (!enc || runLen <= 0)
        return {0, 0};
      int64_t lanes = 1;
      for (int64_t n : enc.getSizePerCore())
        lanes *= n;
      return {lanes, runLen};
    };

    // The distance in lanes between the points where the runs of a gather can
    // restart inside a core: gcd(rowLen, baseAlign, lanes). The runs of `x % N`
    // restart only at multiples of the restart granularity baseAlign, which
    // are multiples of gcd(baseAlign, lanes) on the lane grid of a core.
    auto restartAlignOf = [&](triton::xpu::GM2LMOp gather) -> int64_t {
      auto [lanes, runLen] = lanesAndRunLen(gather);
      auto *lattice = solver.lookupState<dataflow::Lattice<ScalarValueState>>(
          gather.getPtr());
      uint64_t baseAlign =
          lattice ? lattice->getValue().baseAlign : uint64_t(1);
      int64_t group =
          baseAlign == 0 ? lanes : std::gcd<int64_t>(baseAlign, lanes);
      return std::gcd(group, runLen);
    };

    // What the aggressive run does about a masked row load of `gather`, a
    // LocallyContinuous gather with data-dependent rows. Its copy locates a
    // run from the address of a lane of that run. A lane the mask of the row
    // load turned off carries the address of its run only if the row load
    // still gives it its own row number, which is not guaranteed; a run that
    // is located from such a lane is read from the row of `other`.
    //
    //  - The mask stays a per-element predicate. The lanes it turns off are
    //    not the tail of a core, so a run with live lanes can be located from
    //    a lane the predicate turned off. Nothing is known about which lanes
    //    carry the address of their run: the gather is read lane by lane.
    //  - The mask becomes a suffix length and the gather has a one-dimensional
    //    layout in a core, whose lanes are consecutive indexes. The copy
    //    locates the runs from lanes that are live whenever
    //    their run has a live lane, unless the run length does not divide the
    //    lanes of a core: it then also locates a run from a lane in the middle
    //    of it, or from the last lane of the core. That is harmless while the
    //    row load gives a masked-off lane its own row number, which is the
    //    case when OffsetAnalysis lowers it as Discrete: it copies the row
    //    table from the address of lane 0, and a masked-off lane still
    //    re-indexes into the copy, and only while the address of the row load
    //    itself does not come from a masked load. Otherwise the gather
    //    carries restartAlign
    //    and its lowering locates every run from its first lane, which is live
    //    whenever the run has a live lane.
    //  - The mask becomes a suffix length and the gather has a two-dimensional
    //    layout in a core, which then holds several rows of it. Its lanes are
    //    not consecutive indexes and the suffix length counts per row, which
    //    neither copy reads: the gather is read lane by lane.
    //
    // The Mask pass runs after this pass, so whether a mask becomes a suffix
    // length is asked with the function that pass uses to decide it.
    // Whether the address of the gm2lm is computed from the value of a load
    // that carries a mask. Such a value is `other` on the lanes the mask
    // turned off, and so is the address computed from it.
    auto addressFromMaskedLoad = [&](triton::xpu::GM2LMOp gm2lm) -> bool {
      llvm::SmallPtrSet<Operation *, 16> visited;
      llvm::SmallVector<Value> work{gm2lm.getPtr()};
      while (!work.empty()) {
        Operation *def = stripCasts(work.pop_back_val()).getDefiningOp();
        if (!def)
          continue;
        if (auto load = dyn_cast<triton::xpu::GM2LMOp>(def)) {
          if (load.getLen())
            return true;
          work.push_back(load.getPtr());
        } else if (isa<triton::xpu::GM2LMMaskOp>(def)) {
          return true;
        } else if (auto load = dyn_cast<triton::xpu::LoadOp>(def)) {
          work.push_back(load.getPtr());
        } else if (isa<triton::SplatOp, arith::ConstantOp>(def)) {
          continue;
        } else if (visited.insert(def).second) {
          for (Value operand : def->getOperands())
            if (isa<RankedTensorType>(operand.getType()))
              work.push_back(operand);
        }
      }
      return false;
    };

    auto handleMaskedRowLoad = [&](triton::xpu::GM2LMOp rowLoad, bool suffix) {
      // The row load gives a masked-off lane its own row number only when
      // OffsetAnalysis lowers it as Discrete and its address does not come
      // from a masked load itself.
      bool rowLoadIsDiscrete =
          rowLoad.getOffsetState() ==
              static_cast<int32_t>(OffsetState::Discrete) &&
          !addressFromMaskedLoad(rowLoad);
      forEachValueUser(rowLoad, [&](Operation *user, Value v) {
        auto addPtr = dyn_cast<triton::AddPtrOp>(user);
        if (!addPtr || addPtr.getOffset() != v)
          return false;
        // The pointer may reach the gather through layout bridges.
        llvm::SmallVector<Value> pointers{addPtr.getResult()};
        while (!pointers.empty()) {
          Value pointer = pointers.pop_back_val();
          for (Operation *u : pointer.getUsers()) {
            if (auto gather = dyn_cast<triton::xpu::GM2LMOp>(u)) {
              auto attr = gather->getAttrOfType<IntegerAttr>("offsetState");
              if (!attr ||
                  attr.getValue().getSExtValue() !=
                      static_cast<int64_t>(OffsetState::LocallyContinuous))
                continue;
              auto ptrTy =
                  dyn_cast<RankedTensorType>(gather.getPtr().getType());
              auto enc = dyn_cast_or_null<triton::xpu::ClusterLayoutAttr>(
                  ptrTy ? ptrTy.getEncoding() : Attribute());
              bool oneRowPerCore = !enc || enc.getSizePerCore().size() <= 1 ||
                                   enc.getSizePerCore()[0] <= 1;
              auto [lanes, runLen] = lanesAndRunLen(gather);
              bool runLenDividesLanes = lanes > 0 && lanes % runLen == 0;
              if (!suffix || !oneRowPerCore) {
                markUndetermined(gather);
              } else if (!runLenDividesLanes && !rowLoadIsDiscrete) {
                OpBuilder b(gather);
                gather->setAttr(
                    "restartAlign",
                    b.getIntegerAttr(b.getIntegerType(64, /*isSigned=*/true),
                                     restartAlignOf(gather)));
                rowLoadsOfCopiedRuns.insert(rowLoad);
              }
            } else if (isa<triton::xpu::ConvertLayoutOp>(u)) {
              pointers.push_back(u->getResult(0));
            }
          }
        }
        return false;
      });
    };

    if (aggressive) {
      mod.walk([&](triton::xpu::GM2LMOp rowLoad) {
        Value mask = rowLoad.getLen();
        if (!mask)
          return; // every lane carries the row of its run
        handleMaskedRowLoad(rowLoad, maskBecomesSuffixLength(mask));
      });
    }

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
          if (!undeterminedGathers.contains(op))
            markLocallyContinuous(op, rl);
          return;
        }
        if (int64_t rl = getBlockScalarRowLen(gm2lm.getPtr())) {
          markDiscreteSame(op, rl);
          return;
        }
        if (int64_t rl = getLocalScalarRowLen(gm2lm)) {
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
