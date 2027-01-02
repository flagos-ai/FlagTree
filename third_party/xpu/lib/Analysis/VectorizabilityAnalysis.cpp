#include "triton/Analysis/VectorizabilityAnalysis.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "triton/Tools/Sys/GetEnv.hpp"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "tritonxpu-vectorizability"

namespace mlir {
namespace triton {
namespace xpu {

bool vectorizedTyValid(Type elemTy) {
  if (elemTy.isF16() || elemTy.isF32() || elemTy.isBF16() ||
      elemTy.isInteger(8) || elemTy.isInteger(16) || elemTy.isInteger(32))
    return true;
  return false;
}

unsigned getVectorWidth(Type elemTy) {
  return 512 / elemTy.getIntOrFloatBitWidth();
}

// The integer combine ops (int arithmetic / compares in combine regions --
// integer max via select(cmp), int sums) are admitted for every kernel, not
// only TLE ones. They were gated to TLE kernels while the non-TLE parity
// surface was unverified; that gate is lifted here -- integer reductions
// vectorize wherever their combine region is interpretable.

namespace {
// Shared region-admission walk for reduce and scan combines. The two callers
// differ only in the region they hand in; the admission lists and the
// captured-operand rule are the contract Vectorize's retyping and the
// lowering's emitter (CombineEmit.cpp) both depend on, so it lives once.
bool regionCombineIsVectorizableImpl(Region &combine) {
  // The region lowering emits the combine region op by op
  // (CombineEmit.cpp interpretCombine) instead of applying the single defining
  // op of each output, so a wider set of ops has a vector form. This predicate
  // and Vectorize's retyping must widen together: that TypeSwitch ends in
  // llvm_unreachable, it does not fall back.
  bool region = reduceCombineRegionEnabled();
  for (Block &block : combine.getBlocks())
    for (auto &op : block) {
      if (region ? !isa<REDUCE_COMBINE_REGION_OP>(op)
                 : !isa<REDUCE_COMBINE_OP>(op))
        return false;
      // A value captured from outside the region is not retyped when Vectorize
      // retypes the region, so it would leave a vector op with a scalar
      // operand. Constants are the exception: Vectorize rematerializes those as
      // in-region splats.
      for (Value operand : op.getOperands())
        if (operand.getParentBlock() != &block &&
            !operand.getDefiningOp<arith::ConstantOp>())
          return false;
    }
  return true;
}
} // namespace

bool reduceCombineIsVectorizable(triton::xpu::ReduceOp redOp) {
  // Integer max/min/sum reductions stay scalar (not vectorized): on P800
  // vectorizing them is net-negative vs single-cycle scalar int ops -- the
  // vectorized path converges to ~one speed and loses to the fast scalar
  // reduction (KTC-148 A/B on i32: reduce_sum +21%, reduce_max/min +1.6%).
  // Scoped to the single-op int add/max/min combines that were measured; other
  // integer reductions (e.g. the and/or/xor bit reduction) keep their
  // vectorized load.
  Region &combine = redOp.getCombineOp();
  Block &body = combine.front();
  if (std::distance(body.without_terminator().begin(),
                    body.without_terminator().end()) == 1 &&
      isa<arith::AddIOp, arith::MaxSIOp, arith::MinSIOp, arith::MaxUIOp,
          arith::MinUIOp>(body.front()))
    return false;
  // The vectorized reduce runs all operands through one common 512-bit vector
  // encoding (512/elem-bits lanes), so they must share an element width -- the
  // triton_xpu.reduce verifier enforces "same encoding for all operands". A
  // mixed-width combine (argmax/argmin with an f16 value = 32 lanes beside an
  // i32 index = 16 lanes) cannot, so keep it scalar. Equal-width reduces stay
  // eligible and vectorize: f32/bf16 argmax (value+index both 32-bit; the
  // compare masks lower via convertVectorType's i1 case), plain sum/max/min,
  // fused sum+max, welford/pairmax, and the and/or/xor bit reduction.
  unsigned elemBits = 0;
  for (BlockArgument arg : body.getArguments()) {
    Type elemTy = getElementTypeOrSelf(arg.getType());
    if (!elemTy.isIntOrFloat())
      return false;
    unsigned bits = elemTy.getIntOrFloatBitWidth();
    if (elemBits == 0)
      elemBits = bits;
    else if (bits != elemBits)
      return false;
  }
  return regionCombineIsVectorizableImpl(combine);
}

bool scanCombineIsVectorizable(triton::xpu::ScanOp scanOp) {
  // Only a SINGLE associative float op the masked Hillis-Steele lane network
  // computes correctly: add/maxnumf/minnumf (svadd/svmax/svmin fast carry) and
  // mulf (cumprod; interpretCombine carry). Multi-operand or non-arith combines
  // (linear_recurrence, roll, get_first_element) computed wrong results once
  // admitted (test_scan2d f32 regression), so they stay scalar -- same
  // discipline as reduceCombineIsVectorizable. Gated to f32
  // (svsllp_f/vvor_f_mh, 16 lanes) / f16 (svsllp_hf/vvor_hf_mh, 32 lanes);
  // bf16/i32/i64/f64 or a value+index pair (mixed width) would feed svsllp a
  // wrong-width vector.
  Block &body = scanOp.getCombineOp().front();
  if (std::distance(body.without_terminator().begin(),
                    body.without_terminator().end()) != 1 ||
      !isa<arith::AddFOp, arith::MaxNumFOp, arith::MinNumFOp, arith::MulFOp>(
          body.front()))
    return false;
  for (auto arg : body.getArguments())
    if (!(arg.getType().isF32() || arg.getType().isF16()))
      return false;
  return regionCombineIsVectorizableImpl(scanOp.getCombineOp());
}

bool hasVectorForm(Operation *op) {
  if (!op)
    return false;
#define TTX_VF_HAS_CASE(SrcType, DstType)                                      \
  if (isa<SrcType>(op))                                                        \
    return true;
  TTX_SCALAR_TO_VECTOR_OPS(TTX_VF_HAS_CASE)
#undef TTX_VF_HAS_CASE
  return false;
}

VecTyCoverage processOpVecTyCoverage(Operation *op, bool allowSmemVec,
                                     bool allowTleVec) {
  if (!op)
    return VecTyCoverage::None;
  // Order matters: the two conditional kinds must be tested before the blanket
  // lists, or `arith::TruncIOp` would read as uncovered and
  // ExternElementwiseOp as fully covered.
  if (isa<triton::ExternElementwiseOp, arith::TruncIOp>(op))
    return VecTyCoverage::Conditional;
  // ScanOp: the processOpVecTy Case is total (results + combine-region
  // retype) while scanVecEnabled is on, and the closure walk vetoes the whole
  // tree when it is off, so the kind never reaches the rewrite uncovered
  // either way.
  if (isa<triton::xpu::ScanOp>(op))
    return scanVecEnabled() ? VecTyCoverage::Full : VecTyCoverage::None;
  // The one instance-aware arm. The arith::SelectOp Case builds a VSelectOp for
  // any element type, but VSelect only lowers f32/i32/f16 and is
  // `llvm_unreachable` otherwise (VectorizedOpToLLVM.cpp). The growth walk
  // never reached that because its own select gate (`vectorize()` below)
  // already requires f16/f32; the segment cut has no such gate, so dropout's i8
  // mask select was admitted and crashed ConvertTritonXPUToLLVM
  // (findings 1.71). Mirror the growth gate rather than VSelect's wider i32
  // support: f16/f32 is what has actually been exercised.
  if (auto selectOp = dyn_cast<arith::SelectOp>(op)) {
    Type elemTy = getElementTypeOrSelf(selectOp.getTrueValue().getType());
    return (elemTy.isF16() || elemTy.isF32()) ? VecTyCoverage::Full
                                              : VecTyCoverage::Conditional;
  }
  // The second instance-aware arm, same shape as the select above. `tt.load` is
  // only rewritable where the TLE path put it -- pointer produced by a
  // `tle_local_ptr` over an `ttg.local_alloc` buffer, which is what `tle_vload`
  // addresses -- so a global-pointer load gets the honest `None`. Classifying
  // per instance is what lets `cutVectorSegment` keep its `Full`-only rule.
  // An SM buffer additionally has to have an index `tle_vload` can address, or
  // the read stays on the scalar SM path.
  if (auto loadOp = dyn_cast<triton::LoadOp>(op)) {
    if (!allowTleVec)
      return VecTyCoverage::None;
    auto lp = triton::xpu::getTLELocalPtrThroughCvt(loadOp.getPtr());
    Value smOff;
    return (lp && (triton::xpu::tleSmemSliceOffset(lp, smOff, allowSmemVec) ||
                   (allowSmemVec && triton::xpu::tleSmemGather(lp))))
               ? VecTyCoverage::Full
               : VecTyCoverage::None;
  }
  // The TLE store, mirror of the load arm above: rewritable exactly where the
  // pointer comes from a `tle_local_ptr`, because `tle_vstore` addresses that
  // buffer and nothing else. A `tt.store` through a global pointer has no such
  // buffer, so `None` is again the honest answer.
  if (auto storeOp = dyn_cast<triton::StoreOp>(op)) {
    if (!allowTleVec)
      return VecTyCoverage::None;
    auto lp = storeOp.getPtr().getDefiningOp<triton::xpu::TLELocalPtrOp>();
    // Writing a cluster-shared buffer has no ownership rule, so it is not a
    // vectorizable store no matter what the value chain looks like.
    if (lp && triton::xpu::tleBufferIsSmem(lp.getBuffer()))
      return VecTyCoverage::None;
    // A bf16 memory boundary (`xpu.lm_bf16`) is written by the paired f32 ->
    // bf16 forms, which fold TWO f32 registers into one bf16 register, so the
    // f32 element count has to be an even number of 16-lane registers. An odd
    // count has no such form; the store stays scalar rather than reaching the
    // lowering's assert.
    // A TLE store's value type is unencoded (the tle_local_ptr it writes
    // through is), so the per-core count has to be asked of the encoded sibling
    // -- `getTotalElemsPerThread` on an unencoded type trips a dyn_cast assert.
    if (lp && storeOp->hasAttr("xpu.lm_bf16") &&
        (getTotalElemsPerThread(
             triton::xpu::tleEncodedFacingType(storeOp.getValue())) %
         (2 * (512 / 32))) != 0)
      return VecTyCoverage::None;
    return lp ? VecTyCoverage::Full : VecTyCoverage::None;
  }
  if (hasVectorForm(op) || isa<TTX_VECTORIZE_RETYPE_OPS>(op))
    return VecTyCoverage::Full;
  return VecTyCoverage::None;
}

const char *toString(VecTyCoverage coverage) {
  switch (coverage) {
  case VecTyCoverage::None:
    return "none";
  case VecTyCoverage::Full:
    return "full";
  case VecTyCoverage::Conditional:
    return "conditional";
  }
  return "?";
}

bool vecReportEnabled() {
  return mlir::triton::tools::getBoolEnv("TRITONXPU_VEC_REPORT");
}

void reportVecRoot(const char *stage, const char *site, Operation *root,
                   Type rootOpTy, bool eligible, int64_t closureSize,
                   int64_t cands) {
  StringRef kernel = "<unknown>";
  if (auto funcOp = root->getParentOfType<triton::FuncOp>())
    kernel = funcOp.getName();

  // Element count per core rather than the tensor type: it is the quantity
  // `vectorFitsRoot` divides by the vector width, so a report that printed the
  // type would hide why a root was rejected.
  int64_t elemsPerCore = 0;
  int64_t width = 0;
  if (isa<RankedTensorType>(rootOpTy)) {
    elemsPerCore = getTotalElemsPerThread(rootOpTy);
    Type elemTy = getElementTypeOrSelf(rootOpTy);
    if (!isa<VectorType>(elemTy) && vectorizedTyValid(elemTy))
      width = getVectorWidth(elemTy);
  }

  llvm::errs() << "[VecAnalysis] " << kernel << " stage=" << stage
               << " site=" << site << " root=" << root->getName()
               << " elemsPerCore=" << elemsPerCore << " vecWidth=" << width
               << " eligible=" << eligible << " closure=" << closureSize;
  if (cands >= 0)
    llvm::errs() << " cands=" << cands;
  llvm::errs() << " loc=" << root->getLoc() << "\n";
}

Fit vectorFitUnknown(Value value, FitQuery query, unsigned wantWidth) {
  return Fit::Unknown;
}

Fit VectorizabilityAnalysis::askFit(Value value, FitQuery query,
                                    unsigned wantWidth) {
  Fit fit = fitOracle(value, query, wantWidth);
  if (fit == Fit::Unknown)
    fitCandidates.push_back({value, query, wantWidth});
  return fit;
}

Operation *VectorizabilityAnalysis::getBlockArgumentOp(Value arg) {
  BlockArgument blockArg = mlir::dyn_cast<BlockArgument>(arg);
  Block *block = blockArg.getOwner();
  unsigned argIndex = blockArg.getArgNumber();

  if (auto forOp = dyn_cast<mlir::scf::ForOp>(block->getParentOp())) {
    // TODO[dyq]: check getIterOperands -> getInitArgs
    Value initValue =
        forOp.getInitArgs()[argIndex - forOp.getNumInductionVars()];
    return initValue.getDefiningOp();
  }
  llvm_unreachable(
      "[Vectorization]: Operand is Not a BlockArgument of scf::for.");
  return nullptr;
}

bool VectorizabilityAnalysis::binLikeOpVectorize(Value lhs, Value rhs,
                                                 OperationTree &visited,
                                                 OperationTree &vectorizedOps) {
  bool isFP32Ty = getElementTypeOrSelf(lhs.getType()).isF32() &&
                  getElementTypeOrSelf(rhs.getType()).isF32();
  bool isFP16Ty = getElementTypeOrSelf(lhs.getType()).isF16() &&
                  getElementTypeOrSelf(rhs.getType()).isF16();
  // bf16 shares f16's vector form -- `getVectorType` maps it to a 32-lane bf16
  // vector and the VV lowering has a bf16 arm -- but the table below listed
  // every other width and not this one, so `test_tle_vector_add_1d[bfloat16]`
  // stayed scalar while its f16 and f32 siblings vectorized. VV only: admitting
  // bf16 here is what makes the SV element-type guard in `collectVUser`
  // load-bearing, the SV lowering having no bf16 asm string.
  bool isBF16Ty = getElementTypeOrSelf(lhs.getType()).isBF16() &&
                  getElementTypeOrSelf(rhs.getType()).isBF16();
  bool isINT32Ty = getElementTypeOrSelf(lhs.getType()).isInteger(32) &&
                   getElementTypeOrSelf(rhs.getType()).isInteger(32);
  bool isINT16Ty = getElementTypeOrSelf(lhs.getType()).isInteger(16) &&
                   getElementTypeOrSelf(rhs.getType()).isInteger(16);
  bool isINT8Ty = getElementTypeOrSelf(lhs.getType()).isInteger(8) &&
                  getElementTypeOrSelf(rhs.getType()).isInteger(8);
  if (!isFP32Ty && !isFP16Ty && !isBF16Ty && !isINT32Ty && !isINT16Ty &&
      !isINT8Ty) {
    return false;
  }

  bool isVectorized = false;

  Operation *lhsOp = lhs.getDefiningOp();
  Operation *rhsOp = rhs.getDefiningOp();

  Operation *lhsLoopInitOp = nullptr;
  Operation *rhsLoopInitOp = nullptr;

  if (mlir::isa<BlockArgument>(lhs)) {
    lhsLoopInitOp = getBlockArgumentOp(lhs);
  }

  if (mlir::isa<BlockArgument>(rhs)) {
    rhsLoopInitOp = getBlockArgumentOp(rhs);
  }

  bool lhsVectorized = lhsOp ? vectorize(lhsOp, visited, vectorizedOps)
                             : vectorize(lhsLoopInitOp, visited, vectorizedOps);
  bool rhsVectorized = rhsOp ? vectorize(rhsOp, visited, vectorizedOps)
                             : vectorize(rhsLoopInitOp, visited, vectorizedOps);

  isVectorized = lhsVectorized && rhsVectorized;
  return isVectorized;
}

bool VectorizabilityAnalysis::vectorize(Operation *op, OperationTree &visited,
                                        OperationTree &vectorizedOps) {
  if (!op) {
    return false;
  }
  visited.insert(op);

  if (vectorizedOps.contains(op))
    return true;

  bool isVectorized = false;
  // Marks failedOps before the walk recurses into this op's operands: if the
  // count is unchanged at the veto below, no child was recorded and this op is
  // itself the blocker rather than a propagator of one.
  size_t failMark = failedOps.size();
  TypeSwitch<const Operation *>(op)
      .Case<triton::xpu::GM2LMOp>([&](auto gm2lmOp) { isVectorized = true; })
      .Case<triton::xpu::GM2LMMaskOp>(
          [&](auto gm2lmmaskOp) { isVectorized = true; })
      .Case<triton::xpu::LM2GMOp>([&](auto lm2gmOp) { isVectorized = true; })
      .Case<triton::xpu::LM2GMMaskOp>(
          [&](auto lm2gmmaskOp) { isVectorized = true; })
      .Case<triton::xpu::GetCoreIdOp>(
          [&](auto coreIdOp) { isVectorized = true; })
      .Case<triton::GetProgramIdOp>(
          [&](auto programIdOp) { isVectorized = true; })
      .Case<arith::ConstantOp>([&](auto constOp) { isVectorized = true; })
      .Case<arith::IndexCastOp>([&](auto unaryOp) { isVectorized = true; })
      .Case<triton::xpu::LoadOp>([&](auto loadOp) {
        Type elemTy = getElementTypeOrSelf(loadOp.getType());
        // Pointers and an already-vectorized element type have no bitwidth.
        if (!elemTy.isIntOrFloat())
          return;
        auto vectorWidth = 512 / elemTy.getIntOrFloatBitWidth();
        // This case has no E-independent half (§2.1.1): the footprint question
        // is all there is, so it goes to the oracle whole. Note it does not
        // consult `vectorizedTyValid` and does not factor out `rowsPerCore`,
        // unlike `vectorFitsRoot` -- inconsistencies #1 and #2, kept verbatim.
        isVectorized = askFit(loadOp.getResult(), FitQuery::WholeVectors,
                              vectorWidth) != Fit::No;
      })
      .Case<triton::xpu::StoreOp>([&](auto storeOp) {
        isVectorized = vectorize(storeOp.getValue().getDefiningOp(), visited,
                                 vectorizedOps);
      })
      // The TLE store, paired with the TLE leaf load below. Body is the xpu
      // store's, verbatim -- a store carries no footprint question of its own,
      // it just asks whether the value it writes can be produced in vector
      // form. The added guard is again the pointer's producer: without a
      // `tle_local_ptr` there is no per-core LM buffer for `tle_vstore` to
      // address, so the walk must veto instead of claiming the chain.
      .Case<triton::StoreOp>([&](triton::StoreOp storeOp) {
        if (!this->tleVec)
          return;
        auto lpS = storeOp.getPtr().getDefiningOp<triton::xpu::TLELocalPtrOp>();
        if (!lpS || triton::xpu::tleBufferIsSmem(lpS.getBuffer()))
          return;
        isVectorized = vectorize(storeOp.getValue().getDefiningOp(), visited,
                                 vectorizedOps);
      })
      // The TLE leaf load. On that path there is no GM2LM/xpu.load pair: the
      // pointer comes straight from a `tle_local_ptr` over an `ttg.local_alloc`
      // buffer and the `tt.load` survives into the compute segment, so without
      // a Case here the walk vetoes on it and takes the whole chain down. Body
      // is the xpu load's verbatim -- the footprint question is all there is --
      // plus a guard on the pointer's producer, mirroring
      // processOpVecTyCoverage.
      .Case<triton::LoadOp>([&](triton::LoadOp loadOp) {
        if (!this->tleVec)
          return;
        auto lp = triton::xpu::getTLELocalPtrThroughCvt(loadOp.getPtr());
        Value smOff;
        if (!lp ||
            !(triton::xpu::tleSmemSliceOffset(lp, smOff, this->tleSmemVec) ||
              (this->tleSmemVec && triton::xpu::tleSmemGather(lp))))
          return;
        Type elemTy = getElementTypeOrSelf(loadOp.getType());
        if (!elemTy.isIntOrFloat())
          return;
        auto vectorWidth = 512 / elemTy.getIntOrFloatBitWidth();
        isVectorized = askFit(loadOp.getResult(), FitQuery::WholeVectors,
                              vectorWidth) != Fit::No;
      })
      .Case<triton::xpu::ReduceOp>([&](auto reduceOp) {
        if (ReduceVec) {
          isVectorized = true;

          // The trailing operand is the loop index, so `size() - 1` counts the
          // inputs -- unsigned, hence the guard instead of a wrap.
          if (reduceOp.getOperands().size() < 2) {
            isVectorized = false;
            return;
          }

          for (int i = 0; i < reduceOp.getOperands().size() - 1; ++i) {
            auto reduceOperand = reduceOp.getOperands()[i];
            auto reduceOperandTy = reduceOperand.getType();

            if (!reduceOperandFits(reduceOp, reduceOperandTy)) {
              isVectorized = false;
            }
          }

          if (!reduceCombineIsVectorizable(reduceOp))
            isVectorized = false;

          // A multi-operand reduce is all-or-nothing under
          // SameOperandsEncoding, so this answer has to match what Vectorize
          // decides. The checks above only look at operand types: answering
          // yes for a reduce whose index chain has no vector form lets the walk
          // retype a producer it shares with another consumer, leaving one
          // vector and one scalar operand. Multi-operand only, so
          // single-operand reduces stay byte-identical.
          unsigned numData = reduceOp.getOperands().size() - 1;
          if (isVectorized && numData >= 2) {
            for (Value input : reduceOp.getOperands().take_front(numData)) {
              // A block argument has no producer in this closure. Retyping
              // only the index side would break SameOperandsEncoding.
              Operation *def = input.getDefiningOp();
              if (!def) {
                isVectorized = false;
                break;
              }
              isVectorized &= vectorize(def, visited, vectorizedOps);
            }
          }
        } else {
          isVectorized = false;
        }
      })
      .Case<triton::xpu::ScanOp>([&](auto scanOp) {
        // Unlike a reduce, a scan is width-preserving: its result must be
        // available in vector form for the users above it, so the walk treats
        // it as a pass-through -- gate on the same pair as the reduce (operand
        // fit + combine region), then keep walking into the data operands so
        // the whole store-rooted chain forms one closure. The last operand is
        // the loop index and is skipped.
        if (ReduceVec && scanVecEnabled() && scanOperandFits) {
          isVectorized = true;
          for (unsigned i = 0; i + 1 < scanOp.getOperands().size(); ++i) {
            if (!scanOperandFits(scanOp, scanOp.getOperands()[i].getType())) {
              isVectorized = false;
            }
          }
          if (!scanCombineIsVectorizable(scanOp))
            isVectorized = false;
          if (isVectorized) {
            for (unsigned i = 0; i + 1 < scanOp.getOperands().size(); ++i) {
              if (auto *defOp = scanOp.getOperands()[i].getDefiningOp())
                isVectorized &= vectorize(defOp, visited, vectorizedOps);
            }
          }
        } else {
          isVectorized = false;
        }
      })
      .Case<triton::xpu::UnpackOp>([&](auto unpackOp) {
        // The closure stops at the vector-to-scalar boundary.
        isVectorized = true;
      })
      .Case<triton::xpu::ExtractOp>([&](auto extractOp) {
        isVectorized = vectorize(extractOp.getTensor().getDefiningOp(), visited,
                                 vectorizedOps);
      })
      .Case<triton::SplatOp>([&](auto splatOp) {
        auto defineOp = splatOp.getSrc().getDefiningOp();
        if (!defineOp) { // some splatOp deal in_ptr
          isVectorized = true;
        } else if (!mlir::isa<RankedTensorType>(splatOp.getSrc().getType())) {
          // A scalar source holds one element per thread by construction
          // (ClusterLayoutAttr aside, Dialect.cpp:140-141), no distribution
          // involved -- that is this case's E-independent half.
          isVectorized = true;
        } else { // some splatOp deal tensor
          isVectorized = askFit(splatOp.getSrc(), FitQuery::SingleElem,
                                /*wantWidth=*/1) != Fit::No;
        }
      })
      .Case<triton::xpu::BroadcastOp>([&](auto broadCastOp) {
        // Some BroadcastOp From ReduceOp
        auto srcTy =
            mlir::dyn_cast<RankedTensorType>(broadCastOp.getSrc().getType());
        auto resTy =
            mlir::dyn_cast<RankedTensorType>(broadCastOp.getResult().getType());

        // Unranked or non-tensor operands cannot be reasoned about here; the
        // conservative answer is the `isVectorized = false` this case starts
        // with.
        if (!srcTy || !resTy)
          return;

        auto srcShape = srcTy.getShape();
        auto resShape = resTy.getShape();

        auto rank = srcTy.getRank();

        // The rank and the two shape relations are the E-independent half; the
        // element count is the oracle's. Testing them in this order only skips
        // oracle calls, both predicates are pure.
        if (rank == 2) {
          // srcShape[0] > 32: Scalar Calculations Perform Better than Vector
          // Calculations When The Data Size is Small. (Why > 32? Which Op?)
          if ((srcShape[0] == resShape[0] && srcShape[1] == 1) ||
              (srcShape[0] == 1 && srcShape[1] == resShape[1])) {
            // 16 regardless of element type: right for f32, wrong for f16/i8
            // (should be 32/64). Inconsistency #3 of §2.1.1, kept verbatim and
            // deliberately left at the call site rather than in the oracle.
            isVectorized =
                askFit(broadCastOp.getResult(), FitQuery::AtLeastWidth,
                       /*wantWidth=*/16) != Fit::No;
          }
        }
      })
      .Case<triton::ExpandDimsOp>([&](auto expandDimsOp) {
        isVectorized = vectorize(expandDimsOp.getOperand().getDefiningOp(),
                                 visited, vectorizedOps);
      })
      .Case<triton::AddPtrOp>([&](auto addPtrOp) {
        isVectorized = vectorize(addPtrOp.getPtr().getDefiningOp(), visited,
                                 vectorizedOps) &&
                       vectorize(addPtrOp.getOffset().getDefiningOp(), visited,
                                 vectorizedOps);
      })
      .Case<triton::xpu::ConvertLayoutOp>([&](auto cvtOp) {
        auto cvtResTy =
            mlir::dyn_cast<RankedTensorType>(cvtOp.getResult().getType());
        if (!cvtResTy)
          return;
        auto cvtOpResEncoding = cvtResTy.getEncoding();
        // A missing encoding is looked through like a cluster layout: the
        // explicit null arm is what admits it, because `isa_and_nonnull` on its
        // own rejects null. The TLE type conversion emits exactly this shape
        // to hand a value to `tt.store` (`convert_layout tensor<64x256xf16,
        // #cluster1> -> tensor<64x256xf16>`): no per-core reshuffle, only the
        // layout dropped so a plain triton op can take it. Vetoing there would
        // take the whole TLE store chain down, and it is not the case the guard
        // is aimed at -- that is a cvt into a *different* layout, which is a
        // real reshuffle.
        if (!cvtOpResEncoding ||
            isa_and_nonnull<triton::xpu::ClusterLayoutAttr>(cvtOpResEncoding)) {
          isVectorized = vectorize(cvtOp.getOperand().getDefiningOp(), visited,
                                   vectorizedOps);
        }
      })
      .Case<arith::SelectOp>([&](auto selectOp) {
        auto tv = selectOp.getTrueValue();
        auto fv = selectOp.getFalseValue();
        auto tType = getElementTypeOrSelf(tv.getType());
        auto fType = getElementTypeOrSelf(fv.getType());
        // Element gate matches what VSelectOpConversion actually lowers -- F16,
        // F32, i32 (the last is max-reduce's INT_MIN-fill masked select). bf16
        // rides the f32 promotion; i8/i16 have no vector select and abort
        // lowering, so they stay scalar. (Formerly f16/f32-only outside TLE.)
        bool elemOK = tType.isF16() || tType.isF32() || tType.isInteger(32);
        isVectorized = (tType == fType && elemOK &&
                        binLikeOpVectorize(tv, fv, visited, vectorizedOps));
      })
      .Case<arith::CmpIOp>([&](auto cmpIOp) {
        isVectorized = false;
        // TODO: Add vCmpIOp Support
        //   auto lhs = cmpIOp.getLhs();
        //   auto rhs = cmpIOp.getRhs();
        //   isVectorized = binLikeOpVectorize(lhs, rhs, visited,
        //   vectorizedOps);
      })
      .Case<arith::CmpFOp>([&](auto cmpFOp) {
        auto lhs = cmpFOp.getLhs();
        auto rhs = cmpFOp.getRhs();
        isVectorized = binLikeOpVectorize(lhs, rhs, visited, vectorizedOps);
      })
      .Case<arith::TruncIOp>([&](auto truncIOp) {
        isVectorized = false;
        if (auto extElemwiseOp = dyn_cast_or_null<triton::ExternElementwiseOp>(
                truncIOp.getIn().getDefiningOp())) {
          isVectorized =
              vectorize(extElemwiseOp.getOperands().front().getDefiningOp(),
                        visited, vectorizedOps);
        }
      })
      .Case<triton::xpu::CmpFOp>([&](auto cmpFOp) {
        auto lhs = cmpFOp.getLhs();
        auto rhs = cmpFOp.getRhs();
        isVectorized = binLikeOpVectorize(lhs, rhs, visited, vectorizedOps);
      })
      .Case<scf::IfOp>([&](auto ifOp) {
        // For then Region
        Region &thenRegion = ifOp.getThenRegion();
        // getTerminator() asserts on an empty region or a block that does not
        // end in a terminator, so a malformed region answers "not vectorizable"
        // rather than tripping the assert.
        if (thenRegion.empty() || !thenRegion.front().mightHaveTerminator())
          return;
        Block &thenBlock = thenRegion.front();
        Operation *thenTerminator = thenBlock.getTerminator();
        isVectorized = true;
        if (auto yieldOp = dyn_cast<scf::YieldOp>(thenTerminator)) {
          for (int i = 0; i < yieldOp.getOperands().size(); ++i) {
            if (auto yieldDef = yieldOp.getOperands()[i].getDefiningOp()) {
              isVectorized &= vectorize(yieldDef, visited, vectorizedOps);
            }
          }
        }

        // For Else Region
        if (!ifOp.getElseRegion().empty() &&
            ifOp.getElseRegion().front().mightHaveTerminator()) {
          Region &elseRegion = ifOp.getElseRegion();
          Block &elseBlock = elseRegion.front();
          Operation *elseTerminator = elseBlock.getTerminator();
          if (auto yieldOp = dyn_cast<scf::YieldOp>(elseTerminator)) {
            for (int i = 0; i < yieldOp.getOperands().size(); ++i) {
              if (auto yieldDef = yieldOp.getOperands()[i].getDefiningOp()) {
                isVectorized &= vectorize(yieldDef, visited, vectorizedOps);
              }
            }
          }
        }
      })
      .Case<scf::ForOp>([&](auto forOp) {
        // Retyping the loop also retypes its iter_args. Their users are
        // not users of the loop results, so the normal walk misses them.
        for (BlockArgument arg : forOp.getRegionIterArgs()) {
          for (Operation *user : arg.getUsers()) {
            auto reduce = dyn_cast<triton::xpu::ReduceOp>(user);
            if (reduce && reduce.getNumOperands() > 2) {
              isVectorized = false;
              return;
            }
          }
        }
        Region &region = forOp.getRegion();
        if (region.empty() || !region.front().mightHaveTerminator())
          return;
        Block &block = region.front();
        Operation *terminator = block.getTerminator();
        isVectorized = true;
        if (auto yieldOp = dyn_cast<scf::YieldOp>(terminator)) {
          for (int i = 0; i < yieldOp.getOperands().size(); ++i) {
            if (auto yieldDef = yieldOp.getOperands()[i].getDefiningOp()) {
              isVectorized &= vectorize(yieldDef, visited, vectorizedOps);
            }
          }
        }
      })
      .Case<scf::YieldOp>([&](auto yieldOp) {
        isVectorized = true;
        for (int i = 0; i < yieldOp.getOperands().size(); ++i) {
          if (auto yieldDef = yieldOp.getOperands()[i].getDefiningOp()) {
            isVectorized &= vectorize(yieldDef, visited, vectorizedOps);
          }
        }
      })
      .Case<triton::ExternElementwiseOp>([&](auto extElemwiseOp) {
        auto symbol = extElemwiseOp.getSymbol();
        // front() below reads the first operand, so check before, not after.
        if (extElemwiseOp.getOperands().empty()) {
          isVectorized = false;
          return;
        }
        auto prevOp = extElemwiseOp.getOperands().front().getDefiningOp();
        if (symbol == "_ZN3xpu5tanhfEf") {
          isVectorized = true;
          for (auto operand : extElemwiseOp.getOperands()) {
            isVectorized =
                isVectorized && vectorize(prevOp, visited, vectorizedOps);
          }
        } else if (symbol == "_ZN3xpu4tanfEf") {
          isVectorized = true;
          for (auto operand : extElemwiseOp.getOperands()) {
            isVectorized =
                isVectorized && vectorize(prevOp, visited, vectorizedOps);
          }
        } else if (symbol == "_ZN3xpu3erfEf") {
          isVectorized = true;
          for (auto operand : extElemwiseOp.getOperands()) {
            isVectorized =
                isVectorized && vectorize(prevOp, visited, vectorizedOps);
          }
        } else if (symbol == "_ZN3xpu5atanfEf") {
          isVectorized = true;
          for (auto operand : extElemwiseOp.getOperands()) {
            isVectorized =
                isVectorized && vectorize(prevOp, visited, vectorizedOps);
          }
        } else if (symbol == "_ZN3xpu5isinfEf") {
          isVectorized = false;
          // TODO: check visinf logic
          // isVectorized = true;
          // for (auto operand : extElemwiseOp.getOperands()) {
          //   isVectorized =
          //       isVectorized && vectorize(prevOp, visited, vectorizedOps);
          // }
        } else if (symbol == "_ZN3xpu5isnanEf") {
          isVectorized = true;
          for (auto operand : extElemwiseOp.getOperands()) {
            isVectorized = vectorize(prevOp, visited, vectorizedOps);
          }
        } else if (symbol == "_ZN3xpu6rsqrtfEf") {
          auto outType =
              getElementTypeOrSelf(extElemwiseOp.getResult().getType());
          for (auto operand : extElemwiseOp.getOperands()) {
            isVectorized =
                outType.isF32() && vectorize(prevOp, visited, vectorizedOps);
          }
        } else {
          isVectorized = false;
          LLVM_DEBUG(llvm::dbgs()
                     << "[Vectorization]: Unsupported LibDeviceOp Symbol"
                     << symbol << "\n");
        }
      })
      .Case<arith::SIToFPOp>([&](arith::SIToFPOp unaryOp) {
        Type inTy = getElementTypeOrSelf(unaryOp.getIn().getType());
        Type outTy = getElementTypeOrSelf(unaryOp.getResult().getType());
        // Same in/out gating as ExtF/TruncF below: VSIToFPOpConversion only
        // lowers i32 -> f32 (one 16-lane VREG each). i32 -> f16/bf16 has no
        // pack primitive (16 int lanes vs 32 narrow-float lanes) and would emit
        // an invalid `sitofp vector<16xi32> to vector<32xf16>`, so it stays
        // scalar.
        isVectorized = inTy.isInteger(32) && outTy.isF32() &&
                       vectorize(unaryOp.getOperand().getDefiningOp(), visited,
                                 vectorizedOps);
      })
      // The two lane-count-changing casts. `VExtF` turns one vector<32xf16>
      // into two vector<16xf32> and `VTruncF` folds the pair back, so the two
      // sides agree on the scalar element count and nothing else -- fine here
      // because processOpVecTy derives each op's vector type from its own
      // result type. The element-type pairs are what the two lowerings assert
      // on, so a wider pair admitted here would reach those asserts instead of
      // staying scalar.
      .Case<arith::ExtFOp>([&](arith::ExtFOp castOp) {
        Type inTy = getElementTypeOrSelf(castOp.getIn().getType());
        Type outTy = getElementTypeOrSelf(castOp.getResult().getType());
        isVectorized = (inTy.isF16() || inTy.isBF16()) && outTy.isF32() &&
                       vectorize(castOp.getOperand().getDefiningOp(), visited,
                                 vectorizedOps);
      })
      .Case<arith::TruncFOp>([&](arith::TruncFOp castOp) {
        Type inTy = getElementTypeOrSelf(castOp.getIn().getType());
        Type outTy = getElementTypeOrSelf(castOp.getResult().getType());
        isVectorized = inTy.isF32() && outTy.isF16() &&
                       vectorize(castOp.getOperand().getDefiningOp(), visited,
                                 vectorizedOps);
      })
      .Case<ARITH_BINARY_FLOAT_OP>([&](auto binOp) {
        auto lhs = binOp.getLhs();
        auto rhs = binOp.getRhs();
        isVectorized = binLikeOpVectorize(lhs, rhs, visited, vectorizedOps);
      })
      .Case<ARITH_BINARY_INT_OP>([&](auto binOp) {
        auto lhs = binOp.getLhs();
        auto rhs = binOp.getRhs();
        isVectorized = binLikeOpVectorize(lhs, rhs, visited, vectorizedOps);
      })
      .Case<MATH_UNARY_OP>([&](auto unaryOp) {
        isVectorized = vectorize(unaryOp.getOperand().getDefiningOp(), visited,
                                 vectorizedOps);
      });

  if (!isVectorized) {
    // Record only the intrinsic leaf: if a recursive call already appended a
    // culprit, that child is the real blocker and this op merely propagates it.
    if (failedOps.size() == failMark)
      failedOps.push_back(op);
    if (dumpFlag) {
      LLVM_DEBUG({
        op->dump();
        llvm_unreachable("[Vectorization]: Unsupported Operation");
      });
    }
    return false;
  }

  // Dont Need To Vectorize ReduceOp's Result
  if (auto reduceOp = dyn_cast<triton::xpu::ReduceOp>(op))
    return true;

  for (Operation *user : op->getUsers()) {
    if (visited.contains(user))
      continue;

    // FIXME: We've omitted the `other` value of LoadOp when create GM2LMOp
    // in the past. However, `other` value comes back as we are about to
    // separate GM2LMOp and LoadOp, and it will lead to a user LoadOp be in
    // the vectorization path. Actions should be taken to handle this case.
    // Here we workaround to skip LoadOp's `other` value.
    if (auto loadOp = dyn_cast<triton::xpu::LoadOp>(user)) {
      if (loadOp.getOther() && op == loadOp.getOther().getDefiningOp()) {
        continue;
      }
    }

    if (!vectorize(user, visited, vectorizedOps))
      return false;
  }

  vectorizedOps.insert(op);
  return true;
}

//===----------------------------------------------------------------------===//
// Vector-Flow analysis (step 2.1). See the header for why this is a partition
// and not a lattice climb.
//===----------------------------------------------------------------------===//

const char *toString(VState state) {
  switch (state) {
  case VState::Unset:
    return "Unset";
  case VState::Vector:
    return "Vector";
  case VState::Scalar:
    return "Scalar";
  case VState::Conflict:
    return "Conflict";
  }
  return "?";
}

bool vflowReportEnabled() {
  return mlir::triton::tools::getBoolEnv("TRITONXPU_VFLOW_REPORT");
}

namespace {
// Unset is the identity; two different pins are a boundary, not an error.
VState joinState(VState a, VState b) {
  if (a == b)
    return a;
  if (a == VState::Unset)
    return b;
  if (b == VState::Unset)
    return a;
  return VState::Conflict;
}

// Values that carry data whose representation is the question. Pointers, index
// and i1 plumbing are not: nothing retypes them, so putting them in classes
// would only inflate the counts.
bool isDataValue(Value value) {
  auto tensorTy = dyn_cast<RankedTensorType>(value.getType());
  if (!tensorTy)
    return false;
  Type elemTy = tensorTy.getElementType();
  return isa<VectorType>(elemTy) || elemTy.isIntOrFloat();
}
} // namespace

unsigned VectorFlowAnalysis::idOf(Value value) {
  auto it = ids.find(value);
  if (it != ids.end())
    return it->second;
  unsigned id = parent.size();
  ids.insert({value, id});
  parent.push_back(id);
  pins.push_back(VState::Unset);
  ++stats.values;
  return id;
}

unsigned VectorFlowAnalysis::find(unsigned id) {
  while (parent[id] != id) {
    parent[id] = parent[parent[id]];
    id = parent[id];
  }
  return id;
}

void VectorFlowAnalysis::unite(Value a, Value b) {
  if (!isDataValue(a) || !isDataValue(b))
    return;
  unsigned ra = find(idOf(a));
  unsigned rb = find(idOf(b));
  if (ra == rb)
    return;
  parent[rb] = ra;
  pins[ra] = joinState(pins[ra], pins[rb]);
  ++stats.unions;
}

void VectorFlowAnalysis::pin(Value value, VState state) {
  if (!isDataValue(value))
    return;
  unsigned root = find(idOf(value));
  pins[root] = joinState(pins[root], state);
  if (state == VState::Vector)
    ++stats.vectorPins;
  else if (state == VState::Scalar)
    ++stats.scalarPins;
}

VState VectorFlowAnalysis::stateOf(Value value) const {
  auto it = ids.find(value);
  if (it == ids.end())
    return VState::Unset;
  // `find` compresses, so do the walk read-only here.
  unsigned id = it->second;
  while (parent[id] != id)
    id = parent[id];
  return pins[id];
}

// Mirrors the closure walk's own gate (this file, the
// `.Case<triton::ExternElementwiseOp>` at ~:427), which is the source of truth
// for whether a libdevice call has a vector form: processOpVecTy's table
// (Vectorize.cpp:404-455) is wider -- it also rewrites isinf -- but the gate
// rejects isinf, so those entries are unreachable and admitting them here would
// pin Vector on a chain that cannot vectorize.
//
// Element type is checked the same way as for the element-wise table above: i1
// has no vector form, which drops isnan to Scalar. isnan is the one entry whose
// rewrite retypes to a vector of the *input* bitwidth (Vectorize.cpp:436-440),
// fused with the trunci that consumes it; that fused boundary is its own step
// (the `truncint` probe is its minimal shape), so keep the conservative answer.
static bool externSymbolHasVectorForm(triton::ExternElementwiseOp extOp) {
  if (extOp->getNumResults() != 1)
    return false;
  Type elemTy = getElementTypeOrSelf(extOp.getResult().getType());
  if (!isa<VectorType>(elemTy) && !vectorizedTyValid(elemTy))
    return false;
  StringRef symbol = extOp.getSymbol();
  if (symbol == "_ZN3xpu6rsqrtfEf")
    return elemTy.isF32(); // guarded by outType.isF32() in the gate
  return symbol == "_ZN3xpu5tanhfEf" || symbol == "_ZN3xpu4tanfEf" ||
         symbol == "_ZN3xpu3erfEf" || symbol == "_ZN3xpu5atanfEf" ||
         symbol == "_ZN3xpu5isnanEf";
}

void VectorFlowAnalysis::visit(Operation *op) {
  // Element-wise, per the single-sourced table. `select` and the two compares
  // ride along: they are retyped as one unit with their operands even though
  // the compare's result element type differs.
  if (hasVectorForm(op) ||
      isa<arith::SelectOp, arith::CmpFOp, triton::xpu::CmpFOp>(op)) {
    if (op->getNumResults() != 1)
      return;
    Value result = op->getResult(0);
    // A select's condition is not an equality edge. Vectorize builds VSelectOp
    // with `selectOp.getCondition()` passed straight through, unretyped
    // (Vectorize.cpp:332-335), so the mask follows its own producer: welford
    // holds both shapes in one kernel, a vcmpf-fed vselect taking
    // vector<16xi1> (welford.ttxir:110) and a mask-fed one taking a plain
    // tensor<1x4096xi1> (:103). Uniting it dragged welford's whole f32
    // accumulator class Scalar through that i1 mask -- the two disagreeing
    // roots step 2.1 measured. CmpFOp keeps the union: its result *is* retyped
    // to vector<16xi1> together with its operands (Vectorize.cpp:339-348).
    auto selectOp = dyn_cast<arith::SelectOp>(op);
    for (Value operand : op->getOperands()) {
      if (selectOp && operand == selectOp.getCondition())
        continue;
      unite(result, operand);
    }
    // Op kind is the table's business; element type is not. i1 has no vector
    // form, which is why a bool chain ends up Scalar here rather than Unset.
    Type elemTy = getElementTypeOrSelf(result.getType());
    if (!isa<VectorType>(elemTy) && !vectorizedTyValid(elemTy))
      pin(result, VState::Scalar);
    return;
  }

  TypeSwitch<Operation *>(op)
      .Case<triton::xpu::LoadOp>([&](auto loadOp) {
        // Seed, but only the E-independent half is decided here: the footprint
        // question goes to the oracle, and `Unknown` seeds nothing rather than
        // guessing (this analysis may end up running before CoreTiling).
        Value result = loadOp.getResult();
        Type elemTy = getElementTypeOrSelf(result.getType());
        if (!elemTy.isIntOrFloat() || !vectorizedTyValid(elemTy)) {
          pin(result, VState::Scalar);
          return;
        }
        unsigned width = getVectorWidth(elemTy);
        Fit fit = fitOracle(result, FitQuery::WholeVectors, width);
        if (fit == Fit::Yes)
          pin(result, VState::Vector);
        else if (fit == Fit::No)
          pin(result, VState::Scalar);
      })
      .Case<triton::xpu::StoreOp>(
          [&](auto storeOp) { pin(storeOp.getValue(), VState::Vector); })
      // The TLE store, seeded like the xpu store above so `cutVectorSegment`
      // can end a segment at it. A non-TLE `tt.store` gets nothing pinned:
      // there is no rewrite for it, and pinning its operand Vector would invite
      // the segment to end at an op that cannot consume a vector.
      .Case<triton::StoreOp>([&](triton::StoreOp storeOp) {
        auto lpS = storeOp.getPtr().getDefiningOp<triton::xpu::TLELocalPtrOp>();
        if (!this->tleVec || !lpS ||
            triton::xpu::tleBufferIsSmem(lpS.getBuffer())) {
          pin(storeOp.getValue(), VState::Scalar);
          return;
        }
        pin(storeOp.getValue(), VState::Vector);
      })
      // The TLE leaf load, seeded like the xpu load above. Non-TLE `tt.load` is
      // pinned Scalar rather than left Unset: `.Default` would have done that
      // anyway, and being explicit keeps the guard here the same shape as the
      // one in the closure walk and in processOpVecTyCoverage. All three have
      // to agree on which instances are rewritable.
      .Case<triton::LoadOp>([&](triton::LoadOp loadOp) {
        Value result = loadOp.getResult();
        if (!this->tleVec) {
          pin(result, VState::Scalar);
          return;
        }
        auto lp = triton::xpu::getTLELocalPtrThroughCvt(loadOp.getPtr());
        Value smOff;
        if (!lp ||
            !(triton::xpu::tleSmemSliceOffset(lp, smOff, this->tleSmemVec) ||
              (this->tleSmemVec && triton::xpu::tleSmemGather(lp)))) {
          pin(result, VState::Scalar);
          return;
        }
        Type elemTy = getElementTypeOrSelf(result.getType());
        if (!elemTy.isIntOrFloat() || !vectorizedTyValid(elemTy)) {
          pin(result, VState::Scalar);
          return;
        }
        unsigned width = getVectorWidth(elemTy);
        Fit fit = fitOracle(result, FitQuery::WholeVectors, width);
        if (fit == Fit::Yes)
          pin(result, VState::Vector);
        else if (fit == Fit::No)
          pin(result, VState::Scalar);
      })
      .Case<triton::xpu::ReduceOp>([&](auto reduceOp) {
        // The transfer function of step 2.2 (§3.1): operands may be Vector, the
        // entry is a boundary, the results are Scalar.
        //
        // Results, unconditionally: an XPU reduce yields one element per row
        // (`tensor<1xf32>`, welford.ttxir:135) under either lowering, so there
        // is no vector form for it to want. Note this is a pin on the *result*
        // class alone -- no edge joins it to the operands, and that absence is
        // what makes the entry a boundary instead of a Conflict.
        for (Value result : reduceOp.getResults())
          pin(result, VState::Scalar);

        // No pin on the data operands, in either direction.
        //
        // Step 2.1 pinned them Scalar whenever the combine region could not be
        // retyped, so that the partition would agree with the all-or-nothing
        // closure walk. That is the pin 2.2 removes: it asserts "the producer
        // chain must stay scalar", where the truth is "the chain may be Vector
        // and the reduce unpacks at its entry" -- the boundary this analysis
        // exists to report, and the one the closure walk structurally cannot
        // express. Pinning Vector instead would be just as wrong: a scalar
        // island producer (i1 chain, extern_elementwise) legitimately arrives
        // Scalar. So each operand keeps its own class, and the boundaries are
        // counted in `run` once the partition is final.
        //
        // Consequence to expect in the report, not to paper over: on a reduce
        // whose combine cannot be retyped, the walk says 0 and this says
        // Vector. That disagreement is the modelled boundary; VFlow's per-root
        // line classifies it as `kind=boundary` rather than folding it into
        // agree=1.
      })
      .Case<triton::xpu::ScanOp>([&](auto scanOp) {
        // Width-preserving: when the scan admits -- the same combine-region and
        // fit pair the closure walk gates on -- the result joins its data
        // operand's class, so all of them retype together and no boundary
        // exists. When it does not, only the result is pinned Scalar and the
        // operands keep their own class: the scan's entry becomes a boundary,
        // so a producer segment can still go Vector and end at an inserted
        // unpack (the pre-scan-vec shape). perOpDecisionSet intersects this
        // partition with the closure walk, so the two have to agree here --
        // a scan admitted by the walk but Scalar here would be dropped from
        // the rewrite set while its retyped producer breaks its verifier.
        unsigned numData = scanOp.getOperands().size() - 1; // skip loopIndex
        bool combineVec = scanVecEnabled() && scanCombineIsVectorizable(scanOp);
        for (unsigned i = 0; i < numData; ++i) {
          Value operand = scanOp.getOperands()[i];
          Type elemTy =
              getElementTypeOrSelf(getElementTypeOrSelf(operand.getType()));
          bool fits = false;
          if (elemTy.isIntOrFloat() && vectorizedTyValid(elemTy)) {
            Fit fit = fitOracle(operand, FitQuery::WholeVectors,
                                getVectorWidth(elemTy));
            fits = (fit == Fit::Yes);
          }
          if (combineVec && fits)
            unite(scanOp->getResult(i), operand);
          else
            pin(scanOp->getResult(i), VState::Scalar);
        }
      })
      .Case<triton::xpu::UnpackOp>([&](auto unpackOp) {
        pin(unpackOp.getSrc(), VState::Vector);
        pin(unpackOp.getResult(), VState::Scalar);
      })
      .Case<triton::xpu::PackOp>([&](auto packOp) {
        pin(packOp.getSrc(), VState::Scalar);
        pin(packOp.getResult(), VState::Vector);
      })
      .Case<triton::xpu::BroadcastOp>([&](auto bcOp) {
        // A broadcast that replicates along the innermost (vectorized) axis is
        // a Scalar -> Vector boundary, not an equality edge: processOpVecTy
        // retypes only the *result* (Vectorize.cpp:383-387), leaving the source
        // scalar, and SVOptimization_Cond recognises exactly this shape
        // (`srcShape[1] == 1`, Vectorize.cpp:693-701). Uniting here is what
        // made every reduce-consuming kernel report Conflict: the Scalar-pinned
        // reduce result reached the Vector-pinned elementwise chain through the
        // broadcast.
        auto srcTy = mlir::dyn_cast<RankedTensorType>(bcOp.getSrc().getType());
        auto resTy =
            mlir::dyn_cast<RankedTensorType>(bcOp.getResult().getType());
        if (srcTy && resTy && !srcTy.getShape().empty() &&
            !resTy.getShape().empty() && srcTy.getShape().back() == 1 &&
            resTy.getShape().back() > 1)
          return;
        unite(bcOp.getResult(), bcOp.getSrc());
      })
      .Case<triton::ExpandDimsOp, triton::xpu::ConvertLayoutOp,
            triton::xpu::ExtractOp>([&](Operation *passThrough) {
        // Retyped in place, so source and result share a state.
        if (passThrough->getNumResults() == 1 &&
            passThrough->getNumOperands() >= 1)
          unite(passThrough->getResult(0), passThrough->getOperand(0));
      })
      .Case<triton::SplatOp, arith::ConstantOp>([&](Operation *materialized) {
        // Rebuilt as VSplatOp / VConstOp with a scalar source, so the result is
        // free and no edge crosses into the source.
      })
      .Case<scf::ForOp>([&](auto forOp) {
        // init <-> iter_arg <-> yield <-> result, per index. These four are the
        // edges the closure walk cannot express, and the reason a loop-carried
        // value currently vetoes on the way in.
        auto yieldOp =
            dyn_cast<scf::YieldOp>(forOp.getRegion().front().getTerminator());
        for (unsigned i = 0, e = forOp.getInitArgs().size(); i < e; ++i) {
          Value iterArg = forOp.getRegionIterArgs()[i];
          unite(iterArg, forOp.getInitArgs()[i]);
          unite(iterArg, forOp.getResult(i));
          if (yieldOp && i < yieldOp.getOperands().size())
            unite(iterArg, yieldOp.getOperands()[i]);
        }
      })
      .Case<scf::IfOp>([&](auto ifOp) {
        for (Region *region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()}) {
          if (region->empty() || !region->front().mightHaveTerminator())
            continue;
          auto yieldOp =
              dyn_cast<scf::YieldOp>(region->front().getTerminator());
          if (!yieldOp)
            continue;
          for (unsigned i = 0, e = std::min(yieldOp.getOperands().size(),
                                            ifOp.getResults().size());
               i < e; ++i)
            unite(ifOp.getResult(i), yieldOp.getOperands()[i]);
        }
      })
      .Case<triton::ExternElementwiseOp>([&](auto extOp) {
        // The pin follows the symbol whitelist, not the op kind. Pinning every
        // extern Scalar (what step 2.1 did) mis-states a chain that vectorizes
        // *today*: `libdev` (tanhf) becomes vtanhf on
        // tensor<512xvector<16xf32>>, so the unconditional pin turned the store
        // class Conflict and would make a per-op decision either cut a boundary
        // mid-chain or drop the chain to scalar -- both regressions. Measured
        // in findings §1.54.
        bool vectorSymbol = externSymbolHasVectorForm(extOp);
        for (Value result : extOp->getResults()) {
          pin(result, vectorSymbol ? VState::Vector : VState::Scalar);
          ++stats.externPins;
        }
        // Equality edge, only on the shape the rewrite actually rewires: it
        // hands the vector symbol `extElemwiseOp.getOperands().front()`
        // (Vectorize.cpp:370-372) and the vector symbols are unary
        // (`...EDv16_f`), so a multi-operand extern gets the pin without the
        // edge rather than an edge the rewrite does not make.
        if (vectorSymbol && extOp->getNumOperands() == 1)
          unite(extOp->getResult(0), extOp->getOperand(0));
      })
      .Case<scf::YieldOp, triton::xpu::GM2LMOp, triton::xpu::GM2LMMaskOp,
            triton::xpu::LM2GMOp, triton::xpu::LM2GMMaskOp>(
          [&](Operation *handledElsewhere) {})
      .Default([&](Operation *other) {
        // Not modelled: pin whatever data it produces Scalar. A local scalar
        // island is the conservative answer and, unlike the closure walk's
        // veto, it stays local instead of propagating to the root.
        for (Value result : other->getResults()) {
          if (!isDataValue(result))
            continue;
          pin(result, VState::Scalar);
          ++stats.unknownPins;
        }
      });
}

bool rewriteNoopKind(Operation *op) {
  return isa<triton::xpu::GM2LMOp, triton::xpu::GM2LMMaskOp,
             triton::xpu::LM2GMOp, triton::xpu::LM2GMMaskOp,
             triton::xpu::StoreOp>(op);
}

bool sameActingSet(const OperationTree &lhs, const OperationTree &rhs) {
  auto acting = [](const OperationTree &set) {
    llvm::SmallVector<Operation *> ops;
    for (Operation *op : set)
      if (!rewriteNoopKind(op))
        ops.push_back(op);
    return ops;
  };
  llvm::SmallVector<Operation *> a = acting(lhs), b = acting(rhs);
  if (a.size() != b.size())
    return false;
  llvm::SmallPtrSet<Operation *, 16> seen(a.begin(), a.end());
  for (Operation *op : b)
    if (!seen.count(op))
      return false;
  return true;
}

VecSetDomain buildVecSetDomain(Value keyValue, const VectorFlowAnalysis &vflow,
                               const OperationTree &closure) {
  VecSetDomain domain;
  if (!keyValue)
    return domain;

  llvm::SmallVector<Value> worklist{keyValue};
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    Operation *def = value.getDefiningOp();
    if (!def || !domain.cone.insert(def))
      continue;
    for (Value operand : def->getOperands())
      worklist.push_back(operand);
    // Region-carrying ops contribute their terminator operands, matching the
    // closure walk's ForOp / YieldOp cases.
    for (Region &region : def->getRegions())
      for (Block &block : region)
        if (Operation *terminator = block.getTerminator())
          for (Value operand : terminator->getOperands())
            worklist.push_back(operand);
  }
  for (Operation *op : closure)
    if (!domain.cone.count(op)) {
      domain.offCone.insert(op);
      domain.cone.insert(op);
    }

  for (Operation *op : domain.cone) {
    bool wantsVector = false;
    for (Value result : op->getResults())
      wantsVector |= vflow.stateOf(result) == VState::Vector;
    if (op->getNumResults() == 0)
      for (Value operand : op->getOperands())
        wantsVector |= vflow.stateOf(operand) == VState::Vector;
    if (wantsVector)
      domain.term.insert(op);
  }
  return domain;
}

void VectorFlowAnalysis::run(triton::FuncOp func) {
  // Two passes so that the edges are all in place before the pins are counted
  // per class: pinning is order-independent only once the partition is final.
  func.walk([&](Operation *op) {
    if (hasVectorForm(op) ||
        isa<arith::SelectOp, arith::CmpFOp, triton::xpu::CmpFOp, scf::ForOp,
            scf::IfOp, triton::xpu::BroadcastOp, triton::ExpandDimsOp,
            triton::xpu::ConvertLayoutOp, triton::xpu::ExtractOp>(op))
      visit(op);
  });
  func.walk([&](Operation *op) {
    if (!(hasVectorForm(op) ||
          isa<arith::SelectOp, arith::CmpFOp, triton::xpu::CmpFOp, scf::ForOp,
              scf::IfOp, triton::xpu::BroadcastOp, triton::ExpandDimsOp,
              triton::xpu::ConvertLayoutOp, triton::xpu::ExtractOp>(op)))
      visit(op);
  });

  // Step 2.2: how many reduce entries actually are boundaries. Counted here
  // rather than in `visit` because a class is not final while the walk runs --
  // welford's accumulator operands only become Vector after the loop edges are
  // in place. `combineVec` decides whether the boundary costs a real unpack:
  // the region lowering consumes the vector operands inside the combine region,
  // the legacy one-op-per-output lowering cannot and needs the unpack in front.
  func.walk([&](triton::xpu::ReduceOp redOp) {
    if (redOp.getOperands().size() < 2)
      return;
    ++stats.reduceOps;
    bool combineVec = reduceCombineIsVectorizable(redOp);
    for (unsigned i = 0, e = redOp.getOperands().size() - 1; i < e; ++i) {
      if (stateOf(redOp.getOperands()[i]) != VState::Vector)
        continue;
      ++stats.reduceVectorEntries;
      if (!combineVec)
        ++stats.reduceEntryUnpacks;
    }
  });

  llvm::DenseSet<unsigned> roots;
  for (auto &entry : ids)
    roots.insert(find(entry.second));
  stats.classes = roots.size();
  for (unsigned root : roots) {
    switch (pins[root]) {
    case VState::Vector:
      ++stats.vectorClasses;
      break;
    case VState::Scalar:
      ++stats.scalarClasses;
      break;
    case VState::Conflict:
      ++stats.conflictClasses;
      break;
    case VState::Unset:
      ++stats.unsetClasses;
      break;
    }
  }
}

} // namespace xpu
} // namespace triton
} // namespace mlir
