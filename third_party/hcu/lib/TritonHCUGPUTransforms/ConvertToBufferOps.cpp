#include <functional>

#include "TritonHCUGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "third_party/hcu/include/Analysis/AxisInfoExt.h"
#include "third_party/hcu/include/Analysis/RangeAnalysis.h"
#include "third_party/hcu/include/Dialect/TritonHCUGPU/IR/Dialect.h"
#include "third_party/hcu/lib/TritonHCUGPUToLLVM/Utility.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/TypeSwitch.h"

#undef DEBUG_TYPE
#define DEBUG_TYPE "tritonhcugpu-convert-buffer-ops"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using ::mlir::LLVM::HCU::getVectorSize;
using mlir::triton::HCU::ISAFamily;

namespace ttg = mlir::triton::gpu;
namespace tt = mlir::triton;

namespace mlir {

#define GEN_PASS_DEF_TRITONHCUGPUCONVERTTOBUFFEROPS
#include "TritonHCUGPUTransforms/Passes.h.inc"

namespace {

// ========================== HCU Utility Functions ==========================
void collectAssumptionsForFuncArgPtr(
    ModuleOp mod, DenseMap<Value, SetVector<Operation *>> &assumptions) {
  mod.walk([&](LLVM::AssumeOp op) {
    if (auto cmpIOp = op.getCond().getDefiningOp<arith::CmpIOp>()) {
      /*  HCU: add ConvertToBufferOp with ptr's offset are always non-negative
       *support.
       *
       *     This is a trick method to annotate ptr's offset are always
       *non-negative. CanonicalizeationPointersPass only propagate the ptr &
       *ptr's user attributes, and this lead the attributes which tagged on the
       *offsets maybe abandoned. So we need to put the assume info in ptr, not
       *offsets. Besides, annotate_hint operations currently can only operate on
       *op, not block arguments. and tl.assume operation is mlir & llvm native
       *operation.
       *
       *  Eg, below code annotate all loaded offset calc from
       *sorted_token_ids_ptr are non-negative.
       *    tl.assume(sorted_token_ids_ptr.to(tl.int64) >= 0)
       *    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
       *    .....
       *    a_ptrs = a_ptr + (offs_token[:, None]
       *
       *  The pattern in triton ir is(%arg6 is the sorted_token_ids_ptr):
       *
       *    %1 = tt.ptr_to_int %arg6 : !tt.ptr<i32> -> i64
       *    %2 = arith.cmpi sge, %1, %c0_i64 : i64
       *    llvm.intr.assume %2 : i1
       *
       *  Here we detect the pattern and add the %arg6(sorted_token_ids_ptr) to
       *the assumption.
       **/
      bool isGe = (cmpIOp.getPredicate() == arith::CmpIPredicate::sge);
      if (isGe && cmpIOp->getOperand(0).getDefiningOp<triton::PtrToIntOp>()) {
        auto ptrToIntOp =
            cmpIOp->getOperand(0).getDefiningOp<triton::PtrToIntOp>();
        if (isa<BlockArgument>(ptrToIntOp->getOperand(0)) &&
            ptrToIntOp->getBlock()->isEntryBlock()) {
          assumptions[ptrToIntOp->getOperand(0)].insert(ptrToIntOp);
        }
      }
    }
  });
}

bool isFuncArgPtrWithNonNegativeAssumption(
    mlir::Value value,
    const DenseMap<Value, SetVector<Operation *>> &assumptions) {

  while (value.getDefiningOp() &&
         isa<triton::AddPtrOp>(value.getDefiningOp())) {
    value = value.getDefiningOp<triton::AddPtrOp>().getPtr();
  }

  if (value.getDefiningOp() || !isa<mlir::BlockArgument>(value))
    return false;

  mlir::BlockArgument blockArg = mlir::cast<mlir::BlockArgument>(value);
  auto blk = blockArg.getOwner();
  auto funcOp = dyn_cast_or_null<tt::FuncOp>(blk->getParentOp());

  if (funcOp && blk == &funcOp->getRegion(0).front()) {
    if (assumptions.contains(value))
      return true;

    // compatibility with 3.2.x to support easy gen buffer ops for triton.
    // i.e. if any ptr function argument has non-negative assumption, consider
    // this ptr as non-negative as well.
    for (Value arg : funcOp.getArguments()) {
      if (!isa<triton::PointerType>(arg.getType()))
        continue;
      if (assumptions.contains(arg))
        return true;
    }

    return false;
  }

  if (auto forOp = llvm::dyn_cast<scf::ForOp>(blk->getParentOp())) {
    if (blk == forOp.getBody()) {
      unsigned argNum = blockArg.getArgNumber();
      // scf.for body args: (iv, iter_args...)
      if (argNum == 0)
        return false;
      unsigned iterIdx = argNum - 1;
      auto initArgs = forOp.getInitArgs();
      if (iterIdx >= initArgs.size())
        return false;
      return isFuncArgPtrWithNonNegativeAssumption(initArgs[iterIdx],
                                                   assumptions);
    }
  }

  return false;
}
// ========================== HCU Utility Functions ==========================

// Return true iff the given value v is a tensor splatting from 1 (int).
// The usefulness of this func stems from the fact than if a buffer-op's mask
// operand is a all-1-tensor, it does not need to take this operand.
bool isSplatOneConstTensor(const Value v) {
  auto constantOp = v.getDefiningOp<arith::ConstantOp>();
  if (!constantOp)
    return false;

  if (auto denseAttr =
          dyn_cast<DenseIntElementsAttr>(constantOp.getValueAttr()))
    return denseAttr.isSplat() && denseAttr.getSplatValue<APInt>().isOne();

  return false;
}

bool isByteOffsetSmallerThan2GB(triton::AddPtrOp addPtrOp,
                                std::shared_ptr<DataFlowSolver> solver) {
  Value elemIdx = addPtrOp.getOffset();
  LDBG("Determing value-range of element-index: " << elemIdx);

  // step 1: Get the value range of the element index
  const auto *lattice =
      solver->lookupState<dataflow::IntegerValueRangeLattice>(elemIdx);
  if (!lattice) {
    // Note that it is not always able to get lattice, e.g. the element-index
    // is defined by a tt.load.
    LDBG("Cannot get lattice");
    return false;
  }

  const mlir::IntegerValueRange &vr = lattice->getValue();
  if (vr.isUninitialized() || HCU::isEmptyInitializedRange(vr.getValue())) {
    LDBG("Cannot get value range of the offset");
    return false;
  };

  const auto &smin = vr.getValue().smin();
  const auto &smax = vr.getValue().smax();

  LDBG("Element-index value-range: " << smin << " : " << smax);
  if (smin.isNegative() || smax.isNegative())
    return false;

  // step 2: Get element type and size.
  // e.g. addPtrOp.getType is tensor<64x64x!tt.ptr<f16>, then elemTy is
  // !tt.ptr<f16>, and dereferencing elemTy gets f16.
  // TODO: Not sure if we need to keep dereferencing in a loop.
  Type elemTy = getElementTypeOrSelf(addPtrOp.getType());
  while (auto ptrTy = dyn_cast<triton::PointerType>(elemTy))
    elemTy = ptrTy.getPointeeType();

  if (!elemTy || !elemTy.isIntOrFloat()) {
    LDBG("unknown element type: " << elemTy);
    return false;
  }

  // step 3: check of byte-offset is within 2G
  int64_t elemBitSz = elemTy.getIntOrFloatBitWidth();
  int64_t elemMaxIdx = smax.getSExtValue();
  int64_t byteOfst = (elemBitSz * elemMaxIdx + elemBitSz + 7) / 8;
  int64_t szLimit2GB = (1L << 31) - 1;

  LDBG("element bit sz:" << elemBitSz << ", max byte offset:" << byteOfst
                         << ((szLimit2GB > byteOfst) ? ", out of range"
                                                     : ", in range"));

  return byteOfst <= szLimit2GB;
}

bool isFuncArgWith32bitPtrRange(mlir::Value value) {
  if (value.getDefiningOp())
    return false;

  mlir::BlockArgument blockArg = mlir::cast<mlir::BlockArgument>(value);
  auto blk = blockArg.getOwner();
  auto funcOp = dyn_cast_or_null<tt::FuncOp>(blk->getParentOp());

  if (funcOp && blk == &funcOp->getRegion(0).front()) {
    for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
      if (arg != value)
        continue;
      auto attr = funcOp.getArgAttrOfType<IntegerAttr>(idx, "tt.pointer_range");
      return attr && attr.getInt() <= 32;
    }
  }

  return false;
}

// Quick analysis on the Triton IR to decide if we can safely use
// buffer operations
bool canUseBufferOps(Value ptr,
                     const DenseMap<Value, SetVector<Operation *>> &assumptions,
                     std::shared_ptr<DataFlowSolver> solver,
                     bool analyzeSmallTensorOfst) {
  // 1. Check if the pointer is uniform: i.e., if it comes from a uniform
  // pointer(splatted) and non-uniform offset addition

  LDBG("Buffer op checks for: " << ptr);
  // flagtree tle:
  // tt.store(smem_ptr + offsets) matches the buffer op rewrite pattern,
  // check the ptr's address space to avoid incorrectly matching a
  // shared-memory write as a buffer store.
  if (auto tensorTy = dyn_cast<RankedTensorType>(ptr.getType()))
    if (auto ptrTy = dyn_cast<triton::PointerType>(tensorTy.getElementType()))
      if (ptrTy.getAddressSpace() == 3) // 3 = shared/LDS
        return false;

  auto addPtrOp = ptr.getDefiningOp<triton::AddPtrOp>();
  if (!addPtrOp)
    return false;

  auto maybeSplatOp = addPtrOp.getPtr().getDefiningOp<triton::SplatOp>();
  if (!maybeSplatOp)
    return false;
  LDBG("Pattern matched");

  // 2. check if the offset is either 32 or 64-bit.
  Value offset = addPtrOp.getOffset();
  auto ofstBit =
      cast<RankedTensorType>(offset.getType()).getElementTypeBitWidth();
  LLVM_DEBUG(llvm::dbgs() << "offset bits:" << ofstBit << "\n");

  // TODO: step 3 and 4 can be reversed to further optimize for performance.
  // When the base-ptr is func argument and has tt.pointer_range=32 attribute,
  // it's safe to promote the mem-op into buffer-op even if offset is a 64-bit
  // value. If this is the case, offset need to be cast down to 32-bit.

  // 3. Bail out if ofst cannot fit in 32-bit.
  if (ofstBit != 32)
    return false;

  // 4. If the base is function formal argument which has attribute
  //  tt.point_range=32, then it's safe to promote this memory op into
  //  bufferOp. In this case, if offset is 64-bit, we should cast it down to
  //  32-bit.
  if (!analyzeSmallTensorOfst &&
      isFuncArgWith32bitPtrRange(maybeSplatOp.getSrc())) {
    LDBG("base-ptr as tt.pointer_range=32 attribute");
    return true;
  }

  // Note: seeem unnecessary to check this here. current reserve this feature
  // and need remove in future ?
  if (isFuncArgPtrWithNonNegativeAssumption(maybeSplatOp.getSrc(), assumptions))
    return true;

  return isByteOffsetSmallerThan2GB(addPtrOp, std::move(solver));
}

// Extract stride of the blocked offset of LD/ST ops.
Value getBlockStride(Location loc, Value offset, PatternRewriter &rewriter) {
  // canonicalize pointer pass sets block stride via
  // `offset:add-broadcast-muli-splat`, backtrace that pattern to reach the
  // stride.
  if (auto maybeAdd = offset.getDefiningOp<arith::AddIOp>())
    for (auto addOpr : maybeAdd.getOperands())
      if (auto maybeBC = addOpr.getDefiningOp<tt::BroadcastOp>()) {
        auto bcSrc = maybeBC.getSrc();
        if (auto maybeMul = bcSrc.getDefiningOp<arith::MulIOp>())
          for (auto mulOpr : maybeMul.getOperands())
            if (auto maybeSplat = mulOpr.getDefiningOp<tt::SplatOp>())
              return maybeSplat.getSrc();
      }
  return nullptr;
}

// /*-----------------AtomicCAS-------------------*/

struct ConvertTritonAtomicCASOpToBufferAtomicCAS
    : public mlir::OpRewritePattern<triton::AtomicCASOp> {
  using OpRewritePattern::OpRewritePattern;

  ConvertTritonAtomicCASOpToBufferAtomicCAS(
      mlir::MLIRContext *context,
      DenseMap<Value, SetVector<Operation *>> &assumptions,
      ModuleAxisInfoAnalysis &axisAnalysisPass,
      std::shared_ptr<DataFlowSolver> solver, bool analyzeSmallTensorOfst_)
      : mlir::OpRewritePattern<triton::AtomicCASOp>(context),
        assumptions(assumptions), axisAnalysisPass(axisAnalysisPass),
        solver(std::move(solver)),
        analyzeSmallTensorOfst(analyzeSmallTensorOfst_) {}

  mlir::LogicalResult
  matchAndRewrite(triton::AtomicCASOp op,
                  PatternRewriter &rewriter) const override {
    LDBG("Try to convert: " << op);
    Value ptr = op.getPtr();
    auto sem = op.getSem();
    auto scope = op.getScope();

    if (!canUseBufferOps(ptr, assumptions, solver, analyzeSmallTensorOfst)) {
      return rewriter.notifyMatchFailure(op, "canUseBufferOps check failed");
    }

    switch (scope) {
    case MemSyncScope::GPU:
    case MemSyncScope::CTA:
      break;
    default:
      return rewriter.notifyMatchFailure(op, "CAS with unsupported scope");
    }
    LDBG("CAS supported scope");

    switch (sem) {
    case MemSemantic::RELAXED:
    case MemSemantic::RELEASE:
    case MemSemantic::ACQUIRE:
    case MemSemantic::ACQUIRE_RELEASE:
      break;
    default:
      return rewriter.notifyMatchFailure(
          op, "CAS with unsupported memory ordering");
    }

    auto addPtrOp = ptr.getDefiningOp<triton::AddPtrOp>();
    Value tensorPtr = addPtrOp.getPtr();
    Value tensorOffset = addPtrOp.getOffset();
    auto splatOp = tensorPtr.getDefiningOp<triton::SplatOp>();
    Value basePtr = splatOp.getSrc();

    // Buffer atomic CAS only supports i32/i64
    auto checkType = getElementTypeOrSelf(op.getVal());
    bool isSupportedType = checkType.isInteger(32) || checkType.isInteger(64);
    if (!isSupportedType) {
      return rewriter.notifyMatchFailure(op, "AtomicCAS with unsupported type");
    }
    LDBG("AtomicCAS supported type");

    // Buffer atomics support 32 and 64-bit operations, so inputs must be at
    // least 32-bits. Otherwise, fall back to the existing path for atomics
    auto opValueType = op.getVal().getType();
    auto opBitWidth = 0;
    if (auto tensorType = dyn_cast<RankedTensorType>(opValueType)) {
      auto elemBitWidth = tensorType.getElementTypeBitWidth();
      opBitWidth =
          getVectorSize(basePtr, tensorOffset, axisAnalysisPass) * elemBitWidth;
    } else {
      opBitWidth = opValueType.getIntOrFloatBitWidth();
    }

    if (opBitWidth < 32) {
      return rewriter.notifyMatchFailure(
          op, "BufferAtomicCAS requires opBitWidth >= 32");
    }
    Value blockStride = getBlockStride(op->getLoc(), tensorOffset, rewriter);
    rewriter.replaceOpWithNewOp<triton::hcugpu::BufferAtomicCASOp>(
        op, op.getVal().getType(), basePtr, tensorOffset, op.getCmp(),
        op.getVal(), blockStride, sem, scope);
    return success();
  }

private:
  // Assumptions collected through the function
  const DenseMap<Value, SetVector<Operation *>> &assumptions;
  ModuleAxisInfoAnalysis &axisAnalysisPass;
  std::shared_ptr<DataFlowSolver> solver;
  bool analyzeSmallTensorOfst;
};

struct ConvertTritonAtomicRMWOpToBufferAtomicRMW
    : public mlir::OpRewritePattern<triton::AtomicRMWOp> {
  using OpRewritePattern::OpRewritePattern;

  ConvertTritonAtomicRMWOpToBufferAtomicRMW(
      mlir::MLIRContext *context,
      DenseMap<Value, SetVector<Operation *>> &assumptions,
      ModuleAxisInfoAnalysis &axisAnalysisPass,
      std::shared_ptr<DataFlowSolver> solver, ISAFamily isaFamily,
      bool analyzeSmallTensorOfst_)
      : mlir::OpRewritePattern<triton::AtomicRMWOp>(context),
        assumptions(assumptions), axisAnalysisPass(axisAnalysisPass),
        solver(std::move(solver)), isaFamily(isaFamily),
        analyzeSmallTensorOfst(analyzeSmallTensorOfst_) {}

  mlir::LogicalResult
  matchAndRewrite(triton::AtomicRMWOp op,
                  PatternRewriter &rewriter) const override {
    LDBG("Try to convert: " << op);
    Value ptr = op.getPtr();
    auto atomicRmwOp = op.getAtomicRmwOp();
    auto sem = op.getSem();
    auto scope = op.getScope();

    // In addition to the `canUserBufferOps` check, we should ensure that
    // 1. Perform the canUserBufferOps check
    if (!canUseBufferOps(ptr, assumptions, solver, analyzeSmallTensorOfst)) {
      return rewriter.notifyMatchFailure(op, "canUseBufferOps check failed");
    }

    // 2. Check the scope. We support GPU and CTA for now (SYSTEM scope is not
    // supported yet)
    switch (scope) {
    case MemSyncScope::GPU:
    case MemSyncScope::CTA:
      break;
    default:
      return rewriter.notifyMatchFailure(op, "RMW with unsupported scope");
    }
    LDBG("RMW supported scope");

    // 3. Check the memory ordering.
    //    TODO: support monotonic
    switch (sem) {
    case MemSemantic::RELAXED:
    case MemSemantic::RELEASE:
    case MemSemantic::ACQUIRE:
    case MemSemantic::ACQUIRE_RELEASE:
      break;
    default:
      return rewriter.notifyMatchFailure(
          op, "RMW with unsupported memory ordering");
    }

    auto addPtrOp = ptr.getDefiningOp<triton::AddPtrOp>();
    Value tensorPtr = addPtrOp.getPtr();
    Value tensorOffset = addPtrOp.getOffset();
    auto splatOp = tensorPtr.getDefiningOp<triton::SplatOp>();
    Value basePtr = splatOp.getSrc();

    // 4. Buffer atomic RMW does not support FP8 ops
    //    easier to just check what we support
    auto checkType = getElementTypeOrSelf(op.getVal());
    bool isSupportedType = checkType.isF16() || checkType.isBF16() ||
                           checkType.isF32() || checkType.isF64() ||
                           checkType.isInteger(32) || checkType.isInteger(64);
    if (!isSupportedType) {
      return rewriter.notifyMatchFailure(op, "RMW with unsupported type");
    }
    LDBG("RMW supported type");

    // float16 is the only 16-bit dtype supported by buffer atomic fadd on
    // gfx942
    if (isaFamily == ISAFamily::CDNA3 && checkType.isBF16() &&
        atomicRmwOp == RMWOp::FADD) {
      return rewriter.notifyMatchFailure(op, "RMW FADD does not support bf16");
    }
    LDBG("RMW FADD supported 16-bit type");

    auto vecSize = getVectorSize(ptr, axisAnalysisPass);
    if (auto mask = op.getMask()) {
      vecSize = std::min(vecSize, axisAnalysisPass.getMaskAlignment(mask));
    }
    // f16/bf16 dtypes could only be efficiently calculated using instructions
    // that pack 2 elements (e.g. @llvm.amdgcn.raw.buffer.atomic.fadd.v2f16)
    if (vecSize % 2 != 0 && (checkType.isF16() || checkType.isBF16())) {
      return rewriter.notifyMatchFailure(
          op, "RMW float 16 dtypes must be aligned by 2");
    }
    LDBG("RMW passed alignment check");

    // 5. Check if the RMWOp is supported
    switch (atomicRmwOp) {
    case RMWOp::AND:
    case RMWOp::OR:
    case RMWOp::XOR:
    case RMWOp::ADD:
    case RMWOp::FADD:
    case RMWOp::UMAX:
    case RMWOp::UMIN:
    case RMWOp::XCHG:
      break;
    case RMWOp::MAX:
    case RMWOp::MIN:
      // TODO: It likely means smax/smin, for now intrinsic
      // llvm.amdgcn.raw.ptr.buffer.atomic.{min|max} is emitted, and llvm get
      // confused as how to deal with {f|s|u}{min|max}.
      if (!checkType.isInteger())
        break;
      // else fall through
    default:
      auto rmwOpStr = stringifyRMWOp(atomicRmwOp).str();
      return rewriter.notifyMatchFailure(op, "RMW with unsupported op: " +
                                                 rmwOpStr);
    }
    LDBG("RMW supported Op");

    // 6. Buffer atomics support 32 and 64-bit operations, so inputs must be at
    //    least 32-bits. Otherwise, fall back to the existing path for atomics
    auto opValueType = op.getVal().getType();
    auto opBitWidth = 0;
    if (auto tensorType = dyn_cast<RankedTensorType>(opValueType)) {
      // We can't just compute the opBitWidth using the numElements *
      // elemBitWidth here. In cases such as tensor<2xf16...>, if the elements
      // are contiguous we can emit the buffer op. Otherwise, the buffer ops
      // lowering will try to emit individual (unsupported) f16/bf16 ops.
      auto elemBitWidth = tensorType.getElementTypeBitWidth();
      opBitWidth = vecSize * elemBitWidth;
    } else {
      opBitWidth = opValueType.getIntOrFloatBitWidth();
    }

    if (opBitWidth < 32) {
      return rewriter.notifyMatchFailure(op, "RMW requires opBitWidth >= 32");
    }

    Value maybeMask{};
    if (op.getMask() && !isSplatOneConstTensor(op.getMask()))
      maybeMask = op.getMask();
    Value blockStride = getBlockStride(op->getLoc(), tensorOffset, rewriter);
    rewriter.replaceOpWithNewOp<triton::hcugpu::BufferAtomicRMWOp>(
        op, op.getVal().getType(), atomicRmwOp, basePtr, tensorOffset,
        op.getVal(), blockStride, sem, scope, maybeMask);

    return success();
  }

private:
  // Assumptions collected through the function
  DenseMap<Value, SetVector<Operation *>> assumptions;
  ModuleAxisInfoAnalysis &axisAnalysisPass;
  std::shared_ptr<DataFlowSolver> solver;
  ISAFamily isaFamily;
  bool analyzeSmallTensorOfst;
};

// Workaround to allow static_assert(false) on older compilers as it was
// ill-formed before defect report CWG2518
// (https://cplusplus.github.io/CWG/issues/2518.html)
template <typename T> struct always_false : std::false_type {};

template <typename SourceOp>
struct ConvertTritonLoadToBufferLoad : public mlir::OpRewritePattern<SourceOp> {
  using OpRewritePattern<SourceOp>::OpRewritePattern;

  ConvertTritonLoadToBufferLoad(
      mlir::MLIRContext *context,
      DenseMap<Value, SetVector<Operation *>> &assumptions,
      std::shared_ptr<DataFlowSolver> solver, bool analyzeSmallTensorOfst_)
      : mlir::OpRewritePattern<SourceOp>(context), assumptions(assumptions),
        solver(std::move(solver)),
        analyzeSmallTensorOfst(analyzeSmallTensorOfst_) {}

  mlir::LogicalResult
  matchAndRewrite(SourceOp op, PatternRewriter &rewriter) const override {
    LDBG("Try to convert: " << op);
    if constexpr (std::is_same_v<SourceOp, triton::LoadOp>) {
      if (op->hasAttr("hcug.direct_lds"))
        return rewriter.notifyMatchFailure(
            op, "explicit direct-LDS load handled by ConvertDirectLDSLoad");
    }
    // Temporarily skip buffer conversion to preserve volatile semantics.
    if (op.getIsVolatile())
      return rewriter.notifyMatchFailure(
          op, "temporarily skipping buffer conversion for volatile loads");
    Value ptr = op.getOperand(0);

    if (toDodgeBug(op)) {
      LDBG("To dodge a llc bug arising from f32 load fed to tt.dot " << op);
      return rewriter.notifyMatchFailure(op, "Failed to convert LoadOp");
    }

    if (canUseBufferOps(ptr, assumptions, solver, analyzeSmallTensorOfst)) {
      auto addPtrOp = ptr.getDefiningOp<triton::AddPtrOp>();
      Value tensorPtr = addPtrOp.getPtr();
      Value tensorOffset = addPtrOp.getOffset();
      auto splatOp = tensorPtr.getDefiningOp<triton::SplatOp>();
      Value basePtr = splatOp.getSrc();
      Value maybeOther{};
      if (op.getOther() && !isZeroConst(op.getOther()))
        maybeOther = op.getOther();
      Value maybeMask{};
      if (op.getMask() && !isSplatOneConstTensor(op.getMask()))
        maybeMask = op.getMask();
      Value blockStride = getBlockStride(op->getLoc(), tensorOffset, rewriter);

      auto bufferLoadOp = [&]() {
        if constexpr (std::is_same_v<SourceOp, triton::LoadOp>) {
          return triton::hcugpu::BufferLoadOp::create(
              rewriter, op->getLoc(), op.getType(), basePtr, tensorOffset,
              blockStride, op.getCache(), maybeMask, maybeOther);
        } else if constexpr (std::is_same_v<
                                 SourceOp,
                                 triton::gpu::AsyncCopyGlobalToLocalOp>) {
          return triton::hcugpu::BufferLoadToLocalOp::create(
              rewriter, op->getLoc(), op.getType(), op.getResult(), basePtr,
              tensorOffset, maybeMask, maybeOther, blockStride, op.getCache(),
              op.getContiguity());
        } else {
          static_assert(always_false<SourceOp>::value,
                        "Unsupported type in ConvertTritonLoadToBufferLoad");
        }
      }();

      assert(bufferLoadOp);

      rewriter.replaceOp(op, bufferLoadOp);
      return success();
    }

    LDBG("Failed to convert: " << op);
    return rewriter.notifyMatchFailure(op, "Failed to convert LoadOp");
  }

private:
  // Currently, we need to dodge a LLC bug arising from f32 load fed to
  // tt.dot.
  mutable llvm::SmallMapVector<tt::FuncOp, std::optional<bool>, 2> hasDotOpMap;
  bool toDodgeBug(SourceOp ld) const {
    auto ty = getElementTypeOrSelf(ld.getResult());
    if (!ty.isF32())
      return false;

    auto func = ld->template getParentOfType<tt::FuncOp>();
    if (!func)
      return true;

    bool mayHaveDot = false;
    if (auto iter = hasDotOpMap.find(func); iter != hasDotOpMap.end()) {
      mayHaveDot = iter->second.value();
    } else {
      mayHaveDot = false;
      func.walk([&](tt::DotOp dot) { mayHaveDot = true; });
      hasDotOpMap.insert(std::make_pair(func, std::optional<bool>(mayHaveDot)));
    }
    return mayHaveDot;
  }

  // Assumptions collected through the function
  DenseMap<Value, SetVector<Operation *>> assumptions;
  std::shared_ptr<DataFlowSolver> solver;
  bool analyzeSmallTensorOfst;
};

struct ConvertTritonStoreToBufferStore
    : public mlir::OpRewritePattern<triton::StoreOp> {
  using OpRewritePattern::OpRewritePattern;

  ConvertTritonStoreToBufferStore(
      mlir::MLIRContext *context,
      DenseMap<Value, SetVector<Operation *>> &assumptions,
      std::shared_ptr<DataFlowSolver> solver, bool analyzeSmallTensorOfst_,
      HCU::ModuleAxisInfoAnalysis &axisInfo, bool enableLdsStore)
      : mlir::OpRewritePattern<triton::StoreOp>(context),
        assumptions(assumptions), solver(std::move(solver)),
        analyzeSmallTensorOfst(analyzeSmallTensorOfst_), axisInfo(axisInfo),
        enableLdsStore(enableLdsStore) {}

  mlir::LogicalResult
  matchAndRewrite(triton::StoreOp op,
                  PatternRewriter &rewriter) const override {
    LDBG("Try to convert: " << op);
    Value ptr = op.getPtr();

    if (enableLdsStore && succeeded(convertLdsStore(op, rewriter)))
      return success();

    if (canUseBufferOps(ptr, assumptions, solver, analyzeSmallTensorOfst)) {
      auto addPtrOp = ptr.getDefiningOp<triton::AddPtrOp>();
      Value tensorPtr = addPtrOp.getPtr();
      Value tensorOffset = addPtrOp.getOffset();
      auto splatOp = tensorPtr.getDefiningOp<triton::SplatOp>();
      Value basePtr = splatOp.getSrc();
      Value maybeMask{};
      if (op.getMask() && !isSplatOneConstTensor(op.getMask()))
        maybeMask = op.getMask();
      Value blockStride = getBlockStride(op->getLoc(), tensorOffset, rewriter);
      rewriter.replaceOpWithNewOp<triton::hcugpu::BufferStoreOp>(
          op, op.getValue(), basePtr, tensorOffset, blockStride, op.getCache(),
          maybeMask);
      return success();
    }
    LDBG("Failed to convert: " << op);
    return rewriter.notifyMatchFailure(op, "Failed to convert StoreOp");
  }

private:
  LogicalResult convertLdsStore(triton::StoreOp op,
                                PatternRewriter &rewriter) const {
    if (!isa<tt::FuncOp>(op->getParentOp()) ||
        (op.getMask() && !isSplatOneConstTensor(op.getMask())) ||
        op.getCache() != triton::CacheModifier::NONE ||
        op.getEvict() != triton::EvictionPolicy::NORMAL)
      return failure();
    Value value = op.getValue();
    while (auto cvt = value.getDefiningOp<ttg::ConvertLayoutOp>())
      value = cvt.getSrc();
    auto load = value.getDefiningOp<ttg::LocalLoadOp>();
    if (!load || load->getBlock() != op->getBlock())
      return failure();
    // Reading at the store must not observe a newer LDS value than the load.
    for (Operation *next = load->getNextNode(); next != op;
         next = next->getNextNode())
      if (!next || !isMemoryEffectFree(next))
        return failure();
    auto srcTy = cast<ttg::MemDescType>(load.getSrc().getType());
    auto ptrTy = cast<RankedTensorType>(op.getPtr().getType());
    auto globalPtrTy = cast<triton::PointerType>(ptrTy.getElementType());
    auto enc = dyn_cast<ttg::SwizzledSharedEncodingAttr>(srcTy.getEncoding());
    unsigned bits = srcTy.getElementType().getIntOrFloatBitWidth();
    unsigned numWarps = ttg::lookupNumWarps(op);
    auto *info = axisInfo.getAxisInfo(op.getPtr());
    auto numElements = product(srcTy.getShape());
    if (globalPtrTy.getAddressSpace() != 1 ||
        globalPtrTy.getPointeeType() != srcTy.getElementType() ||
        srcTy.getRank() != 1 || srcTy.getAllocShape().size() != 1 ||
        ptrTy.getShape() != srcTy.getShape() || !enc ||
        enc.getMaxPhase() != 1 || ttg::getNumCTAs(enc) != 1 ||
        !llvm::is_contained({8u, 16u, 32u}, bits) || !info ||
        info->getContiguity(0) < numElements || info->getDivisibility(0) < 4 ||
        numElements * bits % (numWarps * 64 * 32) != 0)
      return failure();
    // Prove LDS alignment too. An alias can start at any byte, independently
    // of the aligned global destination. Keep unproven views on the ordinary
    // local-load/global-store path instead of issuing a misaligned DWORD DMA.
    Value allocation = load.getSrc();
    while (auto view = allocation.getDefiningOp<ttg::MemDescSubsliceOp>()) {
      if (view.getOffsets()[0] * (bits / 8) % 4)
        return failure();
      allocation = view.getSrc();
    }
    if (!allocation.getDefiningOp<ttg::LocalAllocOp>())
      return failure();
    rewriter.replaceOpWithNewOp<triton::hcugpu::BufferStoreLdsOp>(
        op, load.getSrc(), op.getPtr());
    return success();
  }

  // Assumptions collected through the function
  DenseMap<Value, SetVector<Operation *>> assumptions;
  std::shared_ptr<DataFlowSolver> solver;
  bool analyzeSmallTensorOfst;
  HCU::ModuleAxisInfoAnalysis &axisInfo;
  bool enableLdsStore;
};

// Explicit direct-to-LDS for FlashMLA QK/KPE/PV tiles: lowers tt.load tagged
// with `hcug.direct_lds` into local_alloc(shared) +
// hcug.buffer_load_to_local {allowWideDirectLds = true}, then rewires QK uses
// via shared-linear memdesc_reinterpret + local_load and PV LocalAlloc/Dot
// consumers via HCUMlsSharedEncodingAttr memdesc_reinterpret (+ #hcug.pv_fast).
static Value findScalarBase(Value ptr) {
  while (ptr) {
    if (mlir::isa<triton::PointerType>(ptr.getType()))
      return ptr;
    if (auto add = ptr.getDefiningOp<tt::AddPtrOp>()) {
      ptr = add.getPtr();
      continue;
    }
    if (auto bc = ptr.getDefiningOp<tt::BroadcastOp>()) {
      ptr = bc.getSrc();
      continue;
    }
    if (auto sp = ptr.getDefiningOp<tt::SplatOp>()) {
      ptr = sp.getSrc();
      continue;
    }
    break;
  }
  return Value();
}

static FailureOr<Value> buildI32Offset(PatternRewriter &rewriter, Location loc,
                                       Value ptr, RankedTensorType targetTy) {
  if (mlir::isa<triton::PointerType>(ptr.getType()))
    return arith::ConstantOp::create(rewriter, loc, targetTy,
                                     rewriter.getZeroAttr(targetTy))
        .getResult();
  if (auto add = ptr.getDefiningOp<tt::AddPtrOp>()) {
    auto base = buildI32Offset(rewriter, loc, add.getPtr(), targetTy);
    if (failed(base))
      return failure();
    Value off = add.getOffset();
    if (off.getType() != targetTy) {
      auto offTy = dyn_cast<RankedTensorType>(off.getType());
      if (!offTy || offTy.getElementType() != targetTy.getElementType() ||
          offTy.getShape() == targetTy.getShape())
        return failure();
      off = tt::BroadcastOp::create(rewriter, loc, targetTy, off);
    }
    return arith::AddIOp::create(rewriter, loc, *base, off).getResult();
  }
  if (auto bc = ptr.getDefiningOp<tt::BroadcastOp>()) {
    auto off = buildI32Offset(rewriter, loc, bc.getSrc(), targetTy);
    if (failed(off))
      return failure();
    if (off->getType() != targetTy)
      off = tt::BroadcastOp::create(rewriter, loc, targetTy, *off).getResult();
    return *off;
  }
  if (ptr.getDefiningOp<tt::SplatOp>())
    return arith::ConstantOp::create(rewriter, loc, targetTy,
                                     rewriter.getZeroAttr(targetTy))
        .getResult();
  return failure();
}

static void groupDirectLdsLoads(mlir::ModuleOp mod) {
  mod.walk([&](mlir::scf::ForOp forOp) {
    SmallVector<triton::hcugpu::BufferLoadToLocalOp> directs;
    for (mlir::Operation &op : *forOp.getBody()) {
      if (auto bl = mlir::dyn_cast<triton::hcugpu::BufferLoadToLocalOp>(&op))
        if (bl.getAllowWideDirectLds())
          directs.push_back(bl);
    }
    if (directs.size() < 2)
      return;
    Operation *anchor = directs.front().getOperation();
    SmallVector<Operation *> bodyOps;
    for (mlir::Operation &op : *forOp.getBody())
      bodyOps.push_back(&op);
    for (unsigned i = 1; i < directs.size(); ++i)
      if (!anchor->isBeforeInBlock(directs[i].getOperation()))
        anchor = directs[i].getOperation();
    auto isMemDescView = [](Operation *op) {
      return isa<ttg::MemDescReinterpretOp, ttg::MemDescTransOp,
                 ttg::MemDescSubsliceOp, ttg::MemDescIndexOp,
                 ttg::MemDescReshapeOp>(op);
    };
    auto collectAliasValues = [&](Value root, DenseSet<Value> &aliases) {
      SmallVector<Value> worklist{root};
      while (!worklist.empty()) {
        Value cur = worklist.pop_back_val();
        if (!aliases.insert(cur).second)
          continue;
        for (Operation *user : cur.getUsers()) {
          if (isMemDescView(user)) {
            for (Value res : user->getResults())
              worklist.push_back(res);
          }
        }
      }
    };
    for (triton::hcugpu::BufferLoadToLocalOp bl : directs) {
      Operation *dop = bl.getOperation();
      if (dop == anchor)
        continue;
      DenseSet<Value> destAliases;
      collectAliasValues(bl.getDest(), destAliases);
      for (Operation *it = anchor->getNextNode(); it && it != dop;
           it = it->getNextNode()) {
        bool hasAliasUse = false;
        it->walk([&](Operation *nested) {
          if (isMemDescView(nested))
            return WalkResult::advance();
          for (Value operand : nested->getOperands()) {
            if (destAliases.contains(operand)) {
              hasAliasUse = true;
              return WalkResult::interrupt();
            }
          }
          return WalkResult::advance();
        });
        if (hasAliasUse)
          return;
      }
    }
    llvm::SmallPtrSet<Operation *, 32> visited;
    std::function<void(Operation *)> collect = [&](Operation *op) {
      for (Value operand : op->getOperands()) {
        Operation *def = operand.getDefiningOp();
        if (!def || def->getBlock() != forOp.getBody() || visited.contains(def))
          continue;
        if (!anchor->isBeforeInBlock(def))
          continue;
        if (!isMemoryEffectFree(def) && !isa<ttg::LocalAllocOp>(def))
          continue;
        visited.insert(def);
        collect(def);
      }
    };
    for (unsigned i = 0; i < directs.size(); ++i) {
      Operation *dop = directs[i].getOperation();
      visited.insert(dop);
      if (dop != anchor)
        collect(dop);
    }
    for (Operation *op : bodyOps)
      if (visited.contains(op) && op != anchor)
        op->moveBefore(anchor);
  });
}

static FailureOr<std::vector<std::vector<int32_t>>>
selectDirectLdsOffBases(Operation *diagOp, int64_t cols, StringRef layoutMode) {
  if (layoutMode == "kpe" && cols == 64) {
    return std::vector<std::vector<int32_t>>{{0, 1},  {0, 2},  {0, 4}, {0, 8},
                                             {0, 16}, {0, 32}, {1, 8}, {2, 0},
                                             {4, 0},  {8, 0}};
  }
  if (layoutMode == "sw3" && cols == 256) {
    return std::vector<std::vector<int32_t>>{
        {0, 1}, {0, 2}, {0, 4},  {0, 8},  {0, 16}, {4, 0},
        {8, 0}, {1, 8}, {2, 16}, {0, 32}, {0, 64}, {0, 128}};
  }
  diagOp->emitOpError("unsupported hcug.direct_lds_layout '")
      << layoutMode << "' for column count " << cols
      << "; expected ('kpe', 64) or ('sw3', 256)";
  return failure();
}

static triton::hcugpu::PvFastAttr
findPvFastAttrForLocalLoad(ttg::LocalLoadOp pv, StringRef directLdsLayout,
                           bool &contractInvalid) {
  contractInvalid = false;
  MLIRContext *ctx = pv.getContext();
  for (Operation *user : pv->getUsers()) {
    auto dot = dyn_cast<tt::DotOp>(user);
    if (!dot || !dot->hasAttr("hcug.pv_fast"))
      continue;
    StringAttr pvLayoutAttr =
        dot->getAttrOfType<StringAttr>("hcug.pv_fast_layout");
    if (!pvLayoutAttr)
      pvLayoutAttr = StringAttr::get(ctx, directLdsLayout);
    if (pvLayoutAttr.getValue() != directLdsLayout) {
      dot->emitOpError("hcug.pv_fast layout '")
          << pvLayoutAttr.getValue()
          << "' does not match direct-LDS load layout '" << directLdsLayout
          << "'";
      contractInvalid = true;
      return {};
    }
    auto barrierAttr = dot->getAttrOfType<IntegerAttr>("hcug.pv_fast_barrier");
    int32_t barrier =
        barrierAttr ? static_cast<int32_t>(barrierAttr.getInt()) : 0;
    return triton::hcugpu::PvFastAttr::get(ctx, pvLayoutAttr, barrier);
  }
  return {};
}

struct ConvertDirectLDSLoad : public OpRewritePattern<tt::LoadOp> {
  bool *hadError;

  ConvertDirectLDSLoad(MLIRContext *context, bool *hadError)
      : OpRewritePattern<tt::LoadOp>(context, /*benefit=*/10),
        hadError(hadError) {}

  LogicalResult matchAndRewrite(tt::LoadOp load,
                                PatternRewriter &rewriter) const override {
    if (!load->hasAttr("hcug.direct_lds"))
      return failure();
    if (*hadError)
      return failure();
    auto failDirectLds = [&]() {
      *hadError = true;
      return failure();
    };
    if (load.getMask() || load.getOther() || load.getIsVolatile()) {
      load.emitOpError("hcug.direct_lds does not support masked/volatile "
                       "loads");
      return failDirectLds();
    }
    auto srcTy = dyn_cast<RankedTensorType>(load.getType());
    if (!srcTy || srcTy.getRank() != 2 || srcTy.getShape()[0] != 16 ||
        (srcTy.getShape()[1] != 256 && srcTy.getShape()[1] != 64)) {
      load.emitOpError(
          "hcug.direct_lds expects rank-2 tensor with shape [16, 64] or "
          "[16, 256]");
      return failDirectLds();
    }
    auto srcEnc = dyn_cast<ttg::BlockedEncodingAttr>(srcTy.getEncoding());
    if (!srcEnc) {
      load.emitOpError("hcug.direct_lds expects BlockedEncodingAttr");
      return failDirectLds();
    }
    auto elemTy = srcTy.getElementType();
    if (!elemTy.isBF16() && !elemTy.isF16()) {
      load.emitOpError("hcug.direct_lds expects bf16 or f16 elements");
      return failDirectLds();
    }
    Value base = findScalarBase(load.getPtr());
    auto ptrTy =
        dyn_cast_or_null<triton::PointerType>(base ? base.getType() : Type());
    if (!ptrTy || ptrTy.getAddressSpace() != 1) {
      load.emitOpError("hcug.direct_lds expects scalar global base pointer");
      return failDirectLds();
    }

    StringRef layoutMode;
    if (auto layoutAttr =
            load->getAttrOfType<StringAttr>("hcug.direct_lds_layout"))
      layoutMode = layoutAttr.getValue();
    auto maybeOffBases = selectDirectLdsOffBases(
        load.getOperation(), srcTy.getShape()[1], layoutMode);
    if (failed(maybeOffBases))
      return failDirectLds();

    unsigned vecWidth = srcTy.getShape()[1] == 64 ? 4u : 8u;

    // Validate PV swizzle contracts before mutating any IR.
    SmallVector<ttg::LocalAllocOp> pvAllocs;
    SmallVector<ttg::ConvertLayoutOp> qkConverts;
    for (Operation *user : load.getResult().getUsers()) {
      if (auto allocOp = dyn_cast<ttg::LocalAllocOp>(user)) {
        pvAllocs.push_back(allocOp);
        continue;
      }
      if (auto cvt = dyn_cast<ttg::ConvertLayoutOp>(user)) {
        if (cvt->hasOneUse()) {
          if (auto allocOp =
                  dyn_cast<ttg::LocalAllocOp>(*cvt->getUsers().begin())) {
            pvAllocs.push_back(allocOp);
            continue;
          }
        }
        qkConverts.push_back(cvt);
      }
    }
    DenseMap<Operation *, triton::hcugpu::PvFastAttr> pvFastByLoad;
    for (ttg::LocalAllocOp allocOp : pvAllocs) {
      for (Operation *allocUser : allocOp->getUsers()) {
        auto pv = dyn_cast<ttg::LocalLoadOp>(allocUser);
        if (!pv)
          continue;
        bool contractInvalid = false;
        auto pvFast =
            findPvFastAttrForLocalLoad(pv, layoutMode, contractInvalid);
        if (contractInvalid)
          return failDirectLds();
        if (pvFast)
          pvFastByLoad[pv.getOperation()] = pvFast;
      }
    }

    auto offTy =
        RankedTensorType::get(srcTy.getShape(), rewriter.getI32Type(), srcEnc);
    auto offset = buildI32Offset(rewriter, load.getLoc(), load.getPtr(), offTy);
    if (failed(offset))
      return failure();

    auto ctx = load.getContext();
    auto smemSpace = ttg::SharedMemorySpaceAttr::get(ctx);
    auto order = ttg::getOrderForMemory(srcTy);
    auto cta = ttg::getCTALayout(srcEnc);
    auto sharedEnc = ttg::SwizzledSharedEncodingAttr::get(
        ctx, vecWidth, /*perPhase=*/1, /*maxPhase=*/1, order, cta);
    auto memdescTy = ttg::MemDescType::get(srcTy.getShape(), elemTy, sharedEnc,
                                           smemSpace, /*mutableMemory=*/true);
    rewriter.setInsertionPoint(load);
    auto alloc = ttg::LocalAllocOp::create(rewriter, load.getLoc(), memdescTy);
    auto tokenTy = ttg::AsyncTokenType::get(ctx);
    triton::hcugpu::BufferLoadToLocalOp::create(
        rewriter, load.getLoc(), tokenTy, alloc.getResult(), base, *offset,
        Value(), Value(), Value(), load.getCache(), /*contiguity=*/vecWidth,
        /*allowWideDirectLds=*/true);

    tt::LinearLayout::BasesT bases;
    bases[StringAttr::get(ctx, "offset")] = *maybeOffBases;
    bases[StringAttr::get(ctx, "block")] = {};
    SmallVector<StringAttr> outDims = {StringAttr::get(ctx, "dim0"),
                                       StringAttr::get(ctx, "dim1")};
    tt::LinearLayout tiledLL(std::move(bases), outDims);
    auto tiledEnc = ttg::SharedLinearEncodingAttr::get(ctx, tiledLL,
                                                       /*alignment=*/16);
    auto tiledTy = ttg::MemDescType::get(srcTy.getShape(), elemTy, tiledEnc,
                                         smemSpace, /*mutableMemory=*/true);
    auto qkView = ttg::MemDescReinterpretOp::create(rewriter, load.getLoc(),
                                                    tiledTy, alloc.getResult());

    // Rewire PV LocalLoadOp users to alias the direct-LDS buffer via
    // HCUMlsSharedEncodingAttr.
    for (ttg::LocalAllocOp srcAlloc : pvAllocs) {
      Value allocSrc = srcAlloc.getSrc();
      auto maybeDeadCvt = allocSrc.getDefiningOp<ttg::ConvertLayoutOp>();
      for (Operation *allocUser :
           llvm::make_early_inc_range(srcAlloc->getUsers())) {
        auto pv = dyn_cast<ttg::LocalLoadOp>(allocUser);
        if (!pv)
          continue;
        auto dstTy = dyn_cast<RankedTensorType>(pv.getType());
        auto dot =
            dstTy ? dyn_cast<ttg::DotOperandEncodingAttr>(dstTy.getEncoding())
                  : ttg::DotOperandEncodingAttr();
        if (!dot || dot.getOpIdx() != 1 || dot.getKWidth() != 4 ||
            dstTy.getShape().size() != 2 || dstTy.getShape()[1] != 256)
          continue;
        auto pvCta = ttg::getCTALayout(dstTy.getEncoding());
        SmallVector<unsigned> tile = {16, 32};
        SmallVector<unsigned> mlsOrder = {1, 0};
        auto mlsEnc = ttg::HCUMlsSharedEncodingAttr::get(
            ctx, /*opIdx=*/1, tile, /*elemBitWidth=*/16, /*alt2Kind=*/0,
            /*version=*/1, mlsOrder, pvCta);
        auto mdTy =
            ttg::MemDescType::get(dstTy.getShape(), dstTy.getElementType(),
                                  mlsEnc, smemSpace, /*mutableMemory=*/true);
        rewriter.setInsertionPoint(pv);
        auto pvView = ttg::MemDescReinterpretOp::create(
            rewriter, pv.getLoc(), mdTy, alloc.getResult());
        rewriter.modifyOpInPlace(pv, [&]() {
          pv.getSrcMutable().assign(pvView.getResult());
          if (auto pvFast = pvFastByLoad.lookup(pv.getOperation()))
            pv->setAttr("hcug.pv_fast", pvFast);
        });
      }
      if (srcAlloc.use_empty()) {
        rewriter.eraseOp(srcAlloc);
        if (maybeDeadCvt && maybeDeadCvt.use_empty())
          rewriter.eraseOp(maybeDeadCvt);
      }
    }

    for (ttg::ConvertLayoutOp cvt : qkConverts) {
      rewriter.setInsertionPoint(cvt);
      auto localLoad = ttg::LocalLoadOp::create(
          rewriter, cvt.getLoc(), cvt.getType(), qkView.getResult());
      rewriter.replaceOp(cvt, localLoad.getResult());
    }

    if (!load.use_empty()) {
      rewriter.setInsertionPointAfter(qkView);
      auto localLoad = ttg::LocalLoadOp::create(
          rewriter, load.getLoc(), load.getType(), qkView.getResult());
      rewriter.replaceAllUsesWith(load.getResult(), localLoad.getResult());
    }
    if (qkView.use_empty())
      rewriter.eraseOp(qkView);
    rewriter.eraseOp(load);
    return success();
  }
};

} // anonymous namespace

struct TritonHCUGPUConvertToBufferOpsPass
    : impl::TritonHCUGPUConvertToBufferOpsBase<
          TritonHCUGPUConvertToBufferOpsPass> {
  using Base::Base;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    ModuleOp mod = getOperation();
    auto arch = getHCUArch(mod);
    triton::HCU::TargetInfo targetInfo(arch ? arch->str() : "");

    // Collect assumptions in the function
    DenseMap<Value, SetVector<Operation *>> assumptions =
        HCU::TritonIntegerRangeAnalysis::collectAssumptions(getOperation());
    collectAssumptionsForFuncArgPtr(mod, assumptions);
    std::shared_ptr<DataFlowSolver> solver = createDataFlowSolver();

    HCU::TritonIntegerRangeAnalysis *rangeAnalysis =
        solver->load<HCU::TritonIntegerRangeAnalysis>(
            assumptions, &getAnalysis<DominanceInfo>());
    HCU::initializeFuncOps(mod, rangeAnalysis);
    if (failed(solver->initializeAndRun(getOperation())))
      return signalPassFailure();

    HCU::ModuleAxisInfoAnalysis axisInfoAnalysis(mod);
    patterns.add<ConvertTritonLoadToBufferLoad<tt::LoadOp>>(
        context, assumptions, solver, this->analyzeSmallTensorOfst);
    // Other architectures retain their existing path until validated on
    // hardware.
    patterns.add<ConvertTritonStoreToBufferStore>(
        context, assumptions, solver, this->analyzeSmallTensorOfst,
        axisInfoAnalysis, archGenerationName == "gfx936");
    bool hadDirectLdsError = false;
    // BufferLoadToLds is only supported on CDNA3 and CDNA4
    if (llvm::is_contained({ISAFamily::CDNA3, ISAFamily::CDNA4},
                           targetInfo.getISAFamily())) {
      patterns.add<ConvertDirectLDSLoad>(context, &hadDirectLdsError);
      patterns
          .add<ConvertTritonLoadToBufferLoad<ttg::AsyncCopyGlobalToLocalOp>>(
              context, assumptions, solver, this->analyzeSmallTensorOfst);
    }

    // Gate buffer atomics behind CDNA3 for now
    // GFX942-specific assumptions regarding cache coherence are made when
    // lowering to LLVM
    triton::HCU::ISAFamily isaFamily =
        triton::HCU::deduceISAFamily(archGenerationName);
    if (this->allowBufferAtomics &&
        (ISAFamily::CDNA3 == isaFamily || ISAFamily::CDNA4 == isaFamily))
      patterns.add<ConvertTritonAtomicRMWOpToBufferAtomicRMW>(
          context, assumptions, axisInfoAnalysis, solver, isaFamily,
          this->analyzeSmallTensorOfst);
    patterns.add<ConvertTritonAtomicCASOpToBufferAtomicCAS>(
        context, assumptions, axisInfoAnalysis, solver,
        this->analyzeSmallTensorOfst);

    if (applyPatternsGreedily(mod, std::move(patterns)).failed() ||
        hadDirectLdsError)
      return signalPassFailure();
    groupDirectLdsLoads(mod);
  }
};

} // namespace mlir
