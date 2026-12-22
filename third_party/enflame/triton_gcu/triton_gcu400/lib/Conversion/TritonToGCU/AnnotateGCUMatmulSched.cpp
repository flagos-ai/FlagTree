/**
 * Copyright 2024-2026 Enflame. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *  http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
//===- AnnotateGCUMatmulSched.cpp - annotate HW MLI sched / L0.5 slots ===//
//
// This pass runs after convert-triton-to-gcu, i.e. while scf.for is still
// present, so the scheduler order and the L0.5 slot ids can be derived from
// the loop induction variables instead of a runtime counter (by the time
// -convert-gpu-to-gcu runs, scf.for has already been turned into a CFG).
//
// A matmul is scheduled only when all of these hold:
//   * its innermost loop is gated by shared (cluster-scoped) fast_pipeline
//     consumer_waits -- a local (single-CTA) pipe, or a mix of local and
//     shared pipes, leaves it on the legacy unscheduled path,
//   * the matmul sits in the *default* (compute) warp group of a
//     gcu.warp_specialize op -- not in a DTE/producer partition,
//   * it is the single schedulable OACC matmul of the function:
//     fp16 x fp16 -> fp32, 128x128 output tile, no bias, row-major rhs.
//
// For each such matmul the execution ordinal is the row-major linearization
// of ALL enclosing scf.for loops (innermost fastest), so a (mi, ni, k) nest
// gives (mi*N_LOOP + ni)*K_LOOP + k while any other depth still yields a
// unique, monotonic ordinal that is uniform across the compute sub-threads:
//     slot       = t % S
//     l0p5 ids   = 11+slot / 11+S+slot
//     sched_base = t*numWarps + subThreadId
// The three values become operands of gcu.matmul; the lowerer forwards them to
// tops_matmul_*_oacc_sched_m*, and lowers the gcu.l0p5_* / gcu.*_hw_sched ops
// below into the GCU builtin calls.
//===----------------------------------------------------------------------===//

#include <optional>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include "Dialect/GCU/IR/Dialect.h"

namespace mlir {
#define GEN_PASS_DEF_ANNOTATEGCUMATMULSCHEDPASS
#include "Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;
#define DEBUG_TYPE "annotate-gcu-matmul-sched"

namespace {

constexpr int64_t kL0p5BaseA = 11;
constexpr int64_t kHwSchedThreshold = 128;

/// Hardware MLI N granularity for one atom -- a host mirror of tte's
/// `mli_n<A_T, B_T, K>` in primo_plus_plus tte/atom/mma_gcu400.hpp.  For
/// half/half with atom K = 32 it is 64, hence
///   SchedTimes = atomN / mliN = 128 / 64 = 2,
/// i.e. every atom fma occupies two MLI order units.  When a new atom/dtype
/// pair is added here it must also be added to the builtin instantiations
/// (MATMUL_OACC_SCHED_IMPL_WRAPPER).
static std::optional<int64_t> getMliN(Type lhsET, Type rhsET, int64_t atomK) {
  auto isHalf = [](Type t) { return t.isF16(); };
  auto isBF16 = [](Type t) { return t.isBF16(); };
  auto isF32 = [](Type t) { return t.isF32(); };
  auto isI8 = [](Type t) { return t.isInteger(8); };
  auto isE4M3 = [](Type t) { return isa<Float8E4M3FNType>(t); };
  auto isE5M2 = [](Type t) { return isa<Float8E5M2Type>(t); };
  auto isTF32 = [](Type t) { return isa<FloatTF32Type>(t); };

  if (isHalf(lhsET) && isHalf(rhsET)) {
    if (atomK == 32)
      return 64;
    if (atomK == 64)
      return 32;
    return std::nullopt;
  }
  if (isBF16(lhsET) && isBF16(rhsET) && atomK == 32)
    return 64;
  if (isF32(lhsET) && isF32(rhsET) && atomK == 16)
    return 32;
  if (isI8(lhsET) && isI8(rhsET) && atomK == 64)
    return 64;
  if (isE4M3(lhsET) && isE4M3(rhsET) && atomK == 64)
    return 64;
  if (isE5M2(lhsET) && isE5M2(rhsET) && atomK == 64)
    return 64;
  if (isTF32(lhsET) && isTF32(rhsET) && atomK == 32)
    return 64;
  return std::nullopt;
}

/// Atom parameters of a scheduled OACC matmul.
struct SchedAtom {
  int64_t atomM;
  int64_t atomN;
  int64_t atomK;
  int64_t mliN;
  // One atom fma occupies atomN/mliN MLI order units.
  int64_t schedTimes() const { return atomN / mliN; }
};

/// Operand dtypes of one catalog entry.
enum class SchedDtype { F16F16F32 };

static bool matchesDtype(SchedDtype d, Type lhsET, Type rhsET, Type outET) {
  switch (d) {
  case SchedDtype::F16F16F32:
    return lhsET.isF16() && rhsET.isF16() && outET.isF32();
  }
  return false;
}

/// Catalog of the atoms the scheduled builtin is instantiated for.  One row
/// per MATMUL_OACC_SCHED_IMPL_WRAPPER instantiation in builtins_gcu4xx_2d.h.inc:
/// that macro asserts atom ShapeM/N/K == GEMM_M/N/K and encodes them in the
/// symbol name (_m<M>_n<N>_k<K>), so a row here and a wrapper instantiation are
/// the two ends of the same decision.  mliN is not listed: it follows from the
/// mli_n rule in getMliN.
struct SchedAtomEntry {
  SchedDtype dtype;
  int64_t atomM;
  int64_t atomN;
  int64_t atomK;
};

static constexpr SchedAtomEntry kSchedAtomCatalog[] = {
    // GCU400_128x128x32_F32F16F16_TT: fp16 x fp16 -> fp32, 128x128x32 atom.
    {SchedDtype::F16F16F32, /*atomM=*/128, /*atomN=*/128, /*atomK=*/32},
};

static std::optional<SchedAtom> getSchedAtom(MemRefType lhsTy, MemRefType rhsTy,
                                             MemRefType outTy) {
  Type lhsET = lhsTy.getElementType();
  Type rhsET = rhsTy.getElementType();
  Type outET = outTy.getElementType();
  for (const SchedAtomEntry &e : kSchedAtomCatalog) {
    if (!matchesDtype(e.dtype, lhsET, rhsET, outET))
      continue;
    std::optional<int64_t> mliN = getMliN(lhsET, rhsET, e.atomK);
    if (!mliN)
      continue;
    return SchedAtom{e.atomM, e.atomN, e.atomK, *mliN};
  }
  return std::nullopt;
}

static unsigned lookupComputeWarps(gpu::GPUModuleOp moduleOp) {
  // By the time convert-triton-to-gcu has run, ttg.num-warps usually lives on
  // the enclosing top-level module; gpu.module then only carries
  // ttg.total-num-warps, which includes the producer warp groups.
  if (auto a = moduleOp->getAttrOfType<IntegerAttr>("ttg.num-warps"))
    return static_cast<unsigned>(a.getInt());
  if (auto parent = moduleOp->getParentOfType<ModuleOp>())
    if (auto a = parent->getAttrOfType<IntegerAttr>("ttg.num-warps"))
      return static_cast<unsigned>(a.getInt());
  return 0;
}

/// Stage count of the shared (cluster-scoped) fast_pipeline that orders this
/// matmul, or 0 when the matmul must stay on the legacy unscheduled path.
///
/// The HW MLI scheduler / L0.5 slot plan only applies to the shared
/// fast_pipeline path, so this looks at the consumer_waits in the matmul's
/// innermost loop body: they must exist and all be shared (workgroup) pipes.
/// A local (single-CTA) pipe, or a mix of local and shared pipes, means the
/// operand ordering is not the shared pipeline's `slot = t % stages`, and the
/// matmul is left alone. A matmul whose operands are ordered by distinct
/// consumer counts (e.g. A by <2,1,8> and B by <2,1,12>) is still shared, and
/// all such pipes advance through the same `t % stages`.
static unsigned findSharedPipeStages(gcu::MatMulOp matmul) {
  scf::ForOp loop = matmul->getParentOfType<scf::ForOp>();
  if (!loop)
    return 0;
  unsigned stages = 0;
  bool sawPipe = false;
  bool sawLocalPipe = false;
  loop.walk([&](gcu::ConsumerWaitOp wait) {
    auto pty = dyn_cast<gcu::PipelineType>(wait.getPipeline().getType());
    if (!pty)
      return;
    sawPipe = true;
    if (pty.getAddressSpace().getValue() != gcu::AddressSpace::Workgroup) {
      sawLocalPipe = true;
      return;
    }
    if (!stages)
      stages = pty.getStageCount();
  });
  if (!sawPipe || sawLocalPipe)
    return 0;
  return stages;
}

/// Cluster barrier that follows the first shared (workgroup) pipeline init:
/// the point where the shared fast_pipeline (and its DSM buffers) is ready, so
/// HW scheduling may be enabled. Local pipeline inits only get a CTA barrier,
/// which must not be used as the anchor.
static Operation *findSharedInitAnchor(func::FuncOp funcOp) {
  bool seenSharedInit = false;
  for (Block &blk : funcOp.getBody()) {
    for (Operation &o : blk) {
      if (!seenSharedInit) {
        o.walk([&](gcu::InitPipelineOp init) {
          if (auto pty = dyn_cast<gcu::PipelineType>(
                  init.getPipeline().getType()))
            if (pty.getAddressSpace().getValue() ==
                gcu::AddressSpace::Workgroup)
              seenSharedInit = true;
        });
        continue;
      }
      if (isa<gcu::ClusterBarrierOp>(o))
        return &o;
    }
  }
  return nullptr;
}

/// The matmul must run in the default (compute) warp group: an enclosing
/// gcu.warp_specialize op, without gcu.warp_specialize_partitions in between
/// (those are the DTE/producer partitions).
static bool isInComputeWarpGroup(Operation *op) {
  for (Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
    if (isa<gcu::WarpSpecializePartitionsOp>(p))
      return false;
    if (isa<gcu::WarpSpecializeOp>(p))
      return true;
  }
  return false;
}

static bool isSchedMatmul(gcu::MatMulOp m,
                          std::optional<SchedAtom> &atom) {
  if (m.getRhsColumnMajorAttr())
    return false;
  // An acc-reuse GEMM materializes its in-place accumulator as the bias
  // operand, but the scheduled builtin accumulates through out_ptr + use_bias
  // and has no bias pointer at all (same as the legacy OACC builtin, whose
  // lowerer drops the bias once acc-reuse is on).  So a bias is fine as long
  // as it really is the in-place accumulator.
  if (m.getBias() && m.getBias() != m.getOut())
    return false;
  auto lhsTy = dyn_cast<MemRefType>(m.getLhs().getType());
  auto rhsTy = dyn_cast<MemRefType>(m.getRhs().getType());
  auto outTy = dyn_cast<MemRefType>(m.getOut().getType());
  if (!lhsTy || !rhsTy || !outTy)
    return false;
  // The scheduled builtin has ONE register accumulator tile and no store (the
  // caller stores), so a call must cover exactly one atom tile.
  atom = getSchedAtom(lhsTy, rhsTy, outTy);
  if (!atom)
    return false;
  if (outTy.getRank() != 2 || outTy.getShape()[0] != atom->atomM ||
      outTy.getShape()[1] != atom->atomN)
    return false;
  // Only the OACC (acc-reuse) dot path; same gate the GCU lowerer uses.
  if (auto s = m->getAttrOfType<StringAttr>("acc_reuse_candidate"))
    return s.getValue() == "acc_reuse_oacc";
  return m->hasAttr("acc_load");
}

static Value toI32(OpBuilder &b, Location loc, Value v) {
  if (v.getType().isInteger(32))
    return v;
  return b.create<arith::IndexCastOp>(loc, b.getI32Type(), v);
}

static Value loopTripCount(OpBuilder &b, Location loc, scf::ForOp f) {
  Value c1 = b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(1));
  Value lb = toI32(b, loc, f.getLowerBound());
  Value ub = toI32(b, loc, f.getUpperBound());
  Value step = toI32(b, loc, f.getStep());
  Value span = b.create<arith::SubIOp>(loc, ub, lb);
  span = b.create<arith::AddIOp>(loc, span,
                                 b.create<arith::SubIOp>(loc, step, c1));
  return b.create<arith::CeilDivSIOp>(loc, span, step);
}

static Value loopIndex(OpBuilder &b, Location loc, scf::ForOp f) {
  Value iv = toI32(b, loc, f.getInductionVar());
  Value lb = toI32(b, loc, f.getLowerBound());
  Value step = toI32(b, loc, f.getStep());
  Value off = b.create<arith::SubIOp>(loc, iv, lb);
  return b.create<arith::DivSIOp>(loc, off, step);
}

static std::optional<int64_t> constantInt(Value v) {
  if (auto c = v.getDefiningOp<arith::ConstantOp>())
    if (auto ia = dyn_cast<IntegerAttr>(c.getValue()))
      return ia.getInt();
  if (auto c = v.getDefiningOp<arith::ConstantIndexOp>())
    return c.value();
  return std::nullopt;
}

static std::optional<int64_t> constantTripCount(scf::ForOp f) {
  auto lb = constantInt(f.getLowerBound());
  auto ub = constantInt(f.getUpperBound());
  auto step = constantInt(f.getStep());
  if (!lb || !ub || !step || *step <= 0)
    return std::nullopt;
  if (*ub <= *lb)
    return 0;
  return (*ub - *lb + *step - 1) / *step;
}

static void annotateHwSched(gpu::GPUModuleOp moduleOp) {
  unsigned numWarps = lookupComputeWarps(moduleOp);
  if (!numWarps)
    return;

  SmallVector<gcu::MatMulOp> targets;
  DenseMap<Operation *, unsigned> schedPerFn;
  moduleOp.walk([&](gcu::MatMulOp m) {
    std::optional<SchedAtom> atom;
    if (!isSchedMatmul(m, atom))
      return;
    targets.push_back(m);
    if (auto f = m->getParentOfType<func::FuncOp>())
      ++schedPerFn[f.getOperation()];
  });
  if (targets.empty())
    return;

  SmallPtrSet<Operation *, 4> annotatedFns;
  DenseMap<Operation *, unsigned> stagesByFn;

  for (gcu::MatMulOp m : targets) {
    auto funcOp = m->getParentOfType<func::FuncOp>();
    if (!funcOp)
      continue;
    Operation *fn = funcOp.getOperation();
    // The scheduled builtin's band spacing assumes exactly one matmul per loop
    // iteration; several would hand out duplicate tokens.
    if (schedPerFn.lookup(fn) != 1)
      continue;
    // Warp-specialized compute warp group only.
    if (!isInComputeWarpGroup(m))
      continue;
    // Shared fast_pipeline only: the matmul's loop must be gated by shared
    // (cluster-scoped) consumer_waits. A local pipe keeps it unscheduled.
    unsigned stages = findSharedPipeStages(m);
    if (!stages)
      continue;
    stagesByFn[fn] = stages;

    std::optional<SchedAtom> atom;
    (void)isSchedMatmul(m, atom);
    assert(atom && "targets only holds schedulable matmuls");

    // All enclosing scf.for loops, innermost first.  No fixed depth is
    // assumed: the execution ordinal is their row-major linearization, so a
    // (mi, ni, k) nest gives (mi*N_LOOP + ni)*K_LOOP + k and any other shape
    // still gives a unique monotonic ordinal.
    SmallVector<scf::ForOp, 4> loops;
    for (Operation *p = m->getParentOp(); p; p = p->getParentOp()) {
      if (auto f = dyn_cast<scf::ForOp>(p))
        loops.push_back(f);
      if (isa<func::FuncOp, gpu::GPUFuncOp>(p))
        break;
    }
    // No loop nest -> no per-execution ordinal; leave this one on the legacy
    // path.
    if (loops.empty())
      continue;

    // With constant bounds, keep the 16-bit sched_order field safe.  Each
    // (m_tile, n_tile) K sweep is one order round, so the highest token is
    //   (nestSize*mTiles*nTiles*numWarps - 1) * kTiles*SchedTimes.
    auto outTy = cast<MemRefType>(m.getOut().getType());
    int64_t mDim = outTy.getShape()[0];
    int64_t nDim = outTy.getShape()[1];
    int64_t kDim = cast<MemRefType>(m.getLhs().getType()).getShape()[1];
    if (kDim > 0 && mDim > 0 && nDim > 0) {
      int64_t nestSize = 1;
      bool constantNest = true;
      for (scf::ForOp f : loops) {
        auto tc = constantTripCount(f);
        if (!tc) {
          constantNest = false;
          break;
        }
        nestSize *= *tc;
      }
      if (constantNest) {
        int64_t mTiles = (mDim + atom->atomM - 1) / atom->atomM;
        int64_t nTiles = (nDim + atom->atomN - 1) / atom->atomN;
        int64_t kTiles = (kDim + atom->atomK - 1) / atom->atomK;
        if (nestSize * numWarps * mTiles * nTiles * kTiles *
                atom->schedTimes() >
            0xFFFF)
          continue;
      }
    }

    Location loc = m.getLoc();
    OpBuilder b(m);
    auto cst = [&](int64_t v) {
      return b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(v))
          .getResult();
    };
    // outermost is most significant
    Value t = loopIndex(b, loc, loops.back());
    for (int j = static_cast<int>(loops.size()) - 2; j >= 0; --j) {
      Value trip = loopTripCount(b, loc, loops[j]);
      t = b.create<arith::MulIOp>(loc, t, trip);
      t = b.create<arith::AddIOp>(loc, t, loopIndex(b, loc, loops[j]));
    }

    Value slot;
    if ((stages & (stages - 1)) == 0)
      slot = b.create<arith::AndIOp>(loc, t, cst(stages - 1));
    else
      slot = b.create<arith::RemSIOp>(loc, t, cst(stages));
    Value aId = b.create<arith::AddIOp>(loc, cst(kL0p5BaseA), slot);
    Value bId = b.create<arith::AddIOp>(loc, cst(kL0p5BaseA + stages), slot);
    Value tid =
        toI32(b, loc, b.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x));
    Value base = b.create<arith::MulIOp>(loc, t, cst(numWarps));
    base = b.create<arith::AddIOp>(loc, base, tid);

    // Per-K-stage L0.5 invalidation, then the matmul consuming the new operands.
    b.create<gcu::L0P5InvOp>(loc, aId, cst(numWarps));
    b.create<gcu::L0P5InvOp>(loc, bId, cst(numWarps));

    auto newOp = b.create<gcu::MatMulOp>(
        loc, m.getOut(), m.getLhs(), m.getRhs(), m.getBias(), m.getUseBias(),
        aId, bId, base, m.getInputPrecisionAttr(), m.getRhsColumnMajorAttr());
    for (auto attr : m->getAttrs())
      if (attr.getName() != "operandSegmentSizes")
        newOp->setAttr(attr.getName(), attr.getValue());
    // Record the atom so the GCU lowerer can build the builtin symbol name
    // (_m<M>_n<N>_k<K>) without keeping its own copy of the catalog.
    newOp->setAttr("gcu.sched_atom",
                   b.getDenseI32ArrayAttr({static_cast<int32_t>(atom->atomM),
                                           static_cast<int32_t>(atom->atomN),
                                           static_cast<int32_t>(atom->atomK)}));
    annotatedFns.insert(fn);
    m->erase();
  }

  // Scheduler init (after the pipeline init + cluster barrier) and exit reset.
  for (Operation *fn : annotatedFns) {
    auto funcOp = cast<func::FuncOp>(fn);
    unsigned stages = stagesByFn.lookup(fn);
    Location loc = funcOp.getLoc();

    // Anchor: the cluster barrier that follows the shared pipeline init (the
    // init ops live inside scf.if regions, hence the nested walk). HW
    // scheduling is only enabled on the shared fast_pipeline path, so a
    // local pipeline init's CTA barrier is not an anchor.
    Operation *anchor = findSharedInitAnchor(funcOp);
    OpBuilder b(funcOp.getContext());
    if (anchor)
      b.setInsertionPointAfter(anchor);
    else
      b.setInsertionPointToStart(&funcOp.getBody().front());
    auto cst = [&](int64_t v) {
      return b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(v))
          .getResult();
    };
    for (unsigned s = 0; s < stages; ++s) {
      b.create<gcu::L0P5ClearOp>(loc, cst(kL0p5BaseA + s));
      b.create<gcu::L0P5ClearOp>(loc, cst(kL0p5BaseA + stages + s));
    }
    b.create<gcu::EnableHwSchedOp>(loc, cst(kHwSchedThreshold));

    SmallVector<func::ReturnOp> returns;
    funcOp.walk([&](func::ReturnOp r) { returns.push_back(r); });
    for (func::ReturnOp r : returns)
      OpBuilder(r).create<gcu::ResetHwSchedOp>(r.getLoc());
  }
}

struct AnnotateGCUMatmulSchedPass
    : public mlir::impl::AnnotateGCUMatmulSchedPassBase<AnnotateGCUMatmulSchedPass> {
  using Base::Base;

  void runOnOperation() override { annotateHwSched(getOperation()); }
};

}  // namespace
