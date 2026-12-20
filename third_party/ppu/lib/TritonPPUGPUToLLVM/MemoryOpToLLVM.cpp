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

#include "Dialect/PPUGPU/IR/Dialect.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "TritonPPUGPUToLLVM/AIUUtility.h"
#include "Utility.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"

namespace SharedToDotOperandPPUAIUV1 {
Value convertLayout(int opIdx, ConversionPatternRewriter &rewriter,
                    Location loc, Value tensor, DotOperandEncodingAttr encoding,
                    const SharedMemoryObject &smemObj,
                    const LLVMTypeConverter *typeConverter, Value thread,
                    ArrayRef<unsigned> aiuLoad);
}

namespace SharedToDotOperandPPUAIUV2 {
Value convertLayout(int opIdx, ConversionPatternRewriter &rewriter,
                    Location loc, Value tensor,
                    DotOperandEncodingAttr bEncoding,
                    const SharedMemoryObject &smemObj,
                    const LLVMTypeConverter *typeConverter, Value thread,
                    ArrayRef<unsigned> aiuLoad);
}

namespace {

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
using namespace mlir::triton::ppu;
using namespace mlir::LLVM::PPU;

LLVM::LLVMFuncOp getPPUMatTransB8Intrinsic(RewriterBase &rewriter, Location loc,
                                           ModuleOp module) {
  constexpr StringRef kName = "__flagtree_ppu_intrinsic__mat.trans.b8";
  if (Operation *existing = module.lookupSymbol(kName))
    return cast<LLVM::LLVMFuncOp>(existing);
  auto *ctx = rewriter.getContext();
  RewriterBase::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(module.getBody());
  auto funcTy = LLVM::LLVMFunctionType::get(i32_ty, {i32_ty});
  auto func = LLVM::LLVMFuncOp::create(rewriter, loc, kName, funcTy);
  func.setPassthroughAttr(
      rewriter.getArrayAttr({rewriter.getStringAttr("nounwind"),
                             rewriter.getStringAttr("convergent")}));
  func.setMemoryEffectsAttr(LLVM::MemoryEffectsAttr::get(
      ctx, LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::NoModRef,
      LLVM::ModRefInfo::NoModRef));
  return func;
}

struct PackedI8TransposePlan {
  LinearLayout layout;
  unsigned laneStart = 2;
  unsigned offsetIndex = 0;
  unsigned regCount = 0;
};

// Verify that both the shared-memory base address and any dynamic subslice XOR
// offset are provably 4-byte aligned, so 32-bit packed loads/stores are
// aligned and XORing affineOffset never permutes bytes within a 4-byte word.
bool hasProvenPackedI8AlignmentImpl(Value val, uint64_t requiredAlign,
                                    DenseSet<Value> &visited, bool &sawAlloc) {
  if (!val)
    return false;
  if (!visited.insert(val).second)
    return true;
  if (auto castOp = val.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (castOp.getInputs().size() != 1)
      return false;
    return hasProvenPackedI8AlignmentImpl(castOp.getInputs().front(),
                                          requiredAlign, visited, sawAlloc);
  }
  if (auto allocOp = val.getDefiningOp<LocalAllocOp>()) {
    if (!allocOp.isSharedMemoryAlloc())
      return false;
    int32_t align = allocOp.getAlignmentOrDefault();
    auto offAttr = allocOp->getAttrOfType<IntegerAttr>("allocation.offset");
    if (align <= 0 || (static_cast<uint64_t>(align) % requiredAlign) != 0 ||
        !offAttr || (offAttr.getValue().getZExtValue() % requiredAlign) != 0)
      return false;
    auto func = allocOp->getParentOfType<FunctionOpInterface>();
    auto mod = allocOp->getParentOfType<ModuleOp>();
    if (!func || !mod || !triton::isKernel(func))
      return false;
    if (auto llvmFn = dyn_cast<LLVM::LLVMFuncOp>(func.getOperation());
        llvmFn && llvmFn.getLinkage() != LLVM::Linkage::External)
      return false;
    auto globalBase = mod.lookupSymbol<LLVM::GlobalOp>("global_smem");
    if (!globalBase)
      return false;
    uint64_t gAlign = globalBase.getAlignment().value_or(1);
    if (gAlign < requiredAlign || (gAlign % requiredAlign) != 0)
      return false;
    sawAlloc = true;
    return true;
  }
  if (auto subsliceOp = val.getDefiningOp<MemDescSubsliceOp>()) {
    auto srcTy = subsliceOp.getSrc().getType();
    auto dstTy = subsliceOp.getType();
    auto offsets = subsliceOp.getOffsets();
    // Guard against MemDescSubsliceOp::verify() allowing non-zero offsets on
    // identity subslices (srcShape == dstShape).
    if (srcTy.getShape() == dstTy.getShape() &&
        llvm::any_of(offsets, [](int32_t off) { return off != 0; }))
      return false;
    for (auto [dim, off] : llvm::enumerate(offsets)) {
      int64_t dimSize = dstTy.getDimSize(dim);
      if (off < 0 || dimSize <= 0 || (off & (dimSize - 1)) != 0)
        return false;
    }
    auto order = getOrder(dstTy);
    if (!order.empty() && order[0] < offsets.size() &&
        (static_cast<uint64_t>(offsets[order[0]]) % requiredAlign) != 0)
      return false;
    return hasProvenPackedI8AlignmentImpl(subsliceOp.getSrc(), requiredAlign,
                                          visited, sawAlloc);
  }
  if (auto transOp = val.getDefiningOp<MemDescTransOp>())
    return hasProvenPackedI8AlignmentImpl(transOp.getSrc(), requiredAlign,
                                          visited, sawAlloc);
  if (auto indexOp = val.getDefiningOp<MemDescIndexOp>()) {
    auto dstTy = indexOp.getType();
    if (isa<PaddedSharedEncodingAttr>(dstTy.getEncoding()))
      return false;
    uint64_t sliceBits = static_cast<uint64_t>(product(getAllocationShapePerCTA(
                             dstTy.getEncoding(), dstTy.getShape()))) *
                         dstTy.getElementTypeBitWidth();
    if ((sliceBits % (requiredAlign * 8)) != 0)
      return false;
    return hasProvenPackedI8AlignmentImpl(indexOp.getSrc(), requiredAlign,
                                          visited, sawAlloc);
  }
  if (auto reshapeOp = val.getDefiningOp<MemDescReshapeOp>()) {
    auto srcTy = reshapeOp.getSrc().getType();
    auto dstTy = reshapeOp.getType();
    if (srcTy.getAllocShape().take_back(srcTy.getRank()) != srcTy.getShape() ||
        dstTy.getAllocShape().take_back(dstTy.getRank()) != dstTy.getShape())
      return false;
    return hasProvenPackedI8AlignmentImpl(reshapeOp.getSrc(), requiredAlign,
                                          visited, sawAlloc);
  }
  if (auto arg = dyn_cast<BlockArgument>(val)) {
    Block *owner = arg.getOwner();
    if (!owner || owner->hasNoPredecessors())
      return false;
    for (BlockOperand &use : owner->getUses()) {
      auto branch = dyn_cast<BranchOpInterface>(use.getOwner());
      if (!branch)
        return false;
      auto succOps = branch.getSuccessorOperands(use.getOperandNumber());
      if (arg.getArgNumber() >= succOps.size() ||
          succOps.isOperandProduced(arg.getArgNumber()))
        return false;
      if (!hasProvenPackedI8AlignmentImpl(succOps[arg.getArgNumber()],
                                          requiredAlign, visited, sawAlloc))
        return false;
    }
    return true;
  }
  return false;
}

bool hasProvenPackedI8Alignment(Value memDescVal, MemDescType memDescType,
                                uint64_t requiredAlign = 4) {
  if (!memDescVal ||
      memDescType.getAllocShape().size() < memDescType.getShape().size() ||
      memDescType.getAllocShape().size() - memDescType.getShape().size() > 1)
    return false;
  if (auto paddedEnc =
          dyn_cast<PaddedSharedEncodingAttr>(memDescType.getEncoding())) {
    auto isAligned = [requiredAlign](unsigned v) {
      return (v % requiredAlign) == 0;
    };
    if (!llvm::all_of(paddedEnc.getIntervals(), isAligned) ||
        !llvm::all_of(paddedEnc.getPaddings(), isAligned))
      return false;
  }
  if ((SharedMemoryObject::getMaskSpanOffsets(memDescType) &
       (requiredAlign - 1)) != 0)
    return false;
  DenseSet<Value> visited;
  bool sawAlloc = false;
  return hasProvenPackedI8AlignmentImpl(memDescVal, requiredAlign, visited,
                                        sawAlloc) &&
         sawAlloc;
}

// Return the largest power-of-two byte alignment in {1, 2, 4, 8, 16} provably
// guaranteed for an i8 shared-memory descriptor across all ranks and non-AIU
// shared layouts, or std::nullopt when no i8 alignment cap applies.
std::optional<uint64_t> getProvenI8SharedAlignment(Value memDescVal,
                                                   MemDescType memDescType) {
  if (!memDescType.getElementType().isInteger(8) ||
      isa<PPUAIUSharedEncodingAttr>(memDescType.getEncoding()))
    return std::nullopt;
  for (uint64_t align : {16u, 8u, 4u, 2u}) {
    if (hasProvenPackedI8Alignment(memDescVal, memDescType, align))
      return align;
  }
  return 1u;
}

std::optional<PackedI8TransposePlan> matchPackedI8TransposeLayout(
    MLIRContext *ctx, const LinearLayout &regLayout, MemDescType memDescType,
    ArrayRef<unsigned> candidateLanes, bool requireInvertibleRegLayout) {
  if (memDescType.getRank() != 2 ||
      !memDescType.getElementType().isInteger(8) ||
      !isa<SwizzledSharedEncodingAttr>(memDescType.getEncoding()) ||
      (requireInvertibleRegLayout && !regLayout.isInvertible()))
    return std::nullopt;
  auto key = [ctx](StringRef name) { return StringAttr::get(ctx, name); };
  auto kReg = key("register"), kLane = key("lane"), kOffset = key("offset");
  auto bases = regLayout.getBases();
  if (bases[kReg].size() < 2 || bases[kLane].size() < 4)
    return std::nullopt;
  unsigned count = regLayout.getInDimSize(kReg);
  if (count < 4 || count % 4 != 0)
    return std::nullopt;
  auto memLayout = toLinearLayout(memDescType);
  if (!memLayout.isInvertible())
    return std::nullopt;

  for (unsigned candidateLane : candidateLanes) {
    auto candidateBases = bases;
    std::swap(candidateBases[kReg][0], candidateBases[kLane][candidateLane]);
    std::swap(candidateBases[kReg][1],
              candidateBases[kLane][candidateLane + 1]);
    LinearLayout candidate(candidateBases, regLayout.getOutDims(), false);
    auto conversion = candidate.invertAndCompose(memLayout);
    auto names = llvm::to_vector(conversion.getOutDimNames());
    auto offsetIt = llvm::find(names, kOffset);
    if (offsetIt == names.end() || !conversion.hasInDim(kReg))
      continue;
    unsigned position = std::distance(names.begin(), offsetIt);
    // A packed 32-bit access is valid only when register bits 0..1 map to
    // contiguous bytes 1, 2 and every other basis preserves 4-byte alignment
    // on the shared-memory offset dimension.
    bool contiguous = true;
    for (const auto &entry : conversion.getBases()) {
      for (unsigned bit = 0; bit < entry.second.size(); ++bit) {
        const auto &basis = entry.second[bit];
        for (unsigned dim = 0; dim < names.size(); ++dim) {
          if (entry.first == kReg && bit < 2)
            contiguous &= basis[dim] == (dim == position ? (1 << bit) : 0);
          else if (dim == position)
            contiguous &= (basis[dim] & 3) == 0;
          else
            contiguous &= basis[dim] == 0;
        }
      }
    }
    if (contiguous)
      return PackedI8TransposePlan{std::move(conversion), candidateLane,
                                   position, count};
  }
  return std::nullopt;
}

Value emitPackedI8SmemAddress(Location loc, RewriterBase &rewriter,
                              TritonLLVMOpBuilder &b,
                              const PackedI8TransposePlan &plan,
                              unsigned regIndex, Value lane, Value warpId,
                              Value smemBase, Value affineOffset,
                              Type llvmElemTy) {
  auto *ctx = rewriter.getContext();
  auto key = [ctx](StringRef name) { return StringAttr::get(ctx, name); };
  auto offsets = applyLinearLayout(loc, rewriter, plan.layout,
                                   {{key("register"), b.i32_val(regIndex)},
                                    {key("lane"), lane},
                                    {key("warp"), warpId},
                                    {key("block"), b.i32_val(0)}});
  return b.gep(
      ptr_ty(ctx, 3), llvmElemTy, smemBase,
      b.xor_(offsets[plan.offsetIndex].second, affineOffset).getResult(),
      LLVM::GEPNoWrapFlags::inbounds);
}

LogicalResult lowerPackedI8SharedStore(
    Location loc, const LinearLayout &regLayout, MemDescType memDescType,
    ArrayRef<Value> values, Value smemBase, Value affineOffset,
    ConversionPatternRewriter &rewriter, const ppu::TargetInfo &targetInfo) {
  auto module = rewriter.getBlock()->getParent()->getParentOfType<ModuleOp>();
  if (targetInfo.getComputeCapability() != 80 ||
      memDescType.getAllocShape() != memDescType.getShape())
    return failure();
  APInt affine;
  if (!matchPattern(affineOffset, m_ConstantInt(&affine)) || !affine.isZero())
    return failure();
  // Native mat.trans.b8 exchanges register byte bits 0/1 with lane bits 2/3.
  // For lane bits 0/1, permute source lanes before the transpose and invert
  // that involution through the store addresses.
  auto plan = matchPackedI8TransposeLayout(rewriter.getContext(), regLayout,
                                           memDescType, {2u, 0u},
                                           /*requireInvertibleRegLayout=*/true);
  if (!plan || values.size() != plan->regCount)
    return failure();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto nativeTranspose = getPPUMatTransB8Intrinsic(rewriter, loc, module);
  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
  Value shuffledLane;
  if (plan->laneStart == 0) {
    shuffledLane =
        b.or_(b.and_(laneId, b.i32_val(16)),
              b.or_(b.shl(b.and_(laneId, b.i32_val(3)), b.i32_val(2)),
                    b.lshr(b.and_(laneId, b.i32_val(12)), b.i32_val(2))));
  }
  auto element = rewriter.getI8Type();
  auto packed = vec_ty(element, 4);
  Value storeLane = plan->laneStart == 0 ? shuffledLane : laneId;
  for (unsigned index = 0; index < plan->regCount; index += 4) {
    Value bytes = b.undef(packed);
    for (unsigned byte = 0; byte < 4; ++byte)
      bytes = b.insert_element(bytes, values[index + byte], b.i32_val(byte));
    Value word = b.bitcast(bytes, i32_ty);
    if (plan->laneStart == 0)
      word = LLVM::PPU::shuffleIdx(loc, rewriter, word, shuffledLane);
    Value changed =
        createLLVMCallOp(rewriter, loc, nativeTranspose, ValueRange{word})
            .getResult();
    Value address =
        emitPackedI8SmemAddress(loc, rewriter, b, *plan, index, storeLane,
                                warpId, smemBase, affineOffset, element);
    auto operation = b.store(changed, address);
    operation.setAlignment(4);
  }
  return success();
}

LogicalResult lowerLdStMatrix(
    Location loc, const LinearLayout &regLayout,
    std::optional<uint64_t> provenI8Align, MemDescType memDescType,
    SmallVector<Value> &vals, // Input for stmatrix, output for ldmatrix
    SharedMemoryObject smemObj, ConversionPatternRewriter &rewriter,
    const ppu::TargetInfo &targetInfo, const LLVMTypeConverter *typeConverter) {
  bool isStore = !vals.empty();

  // Remove broadcasting from regLayout
  auto removeBroadcast = actionRemoveBroadcastedRegs(regLayout);
  if (!removeBroadcast.isIdentity()) {
    if (isStore) {
      auto newRegLayout = removeBroadcast.apply(regLayout);
      vals = removeBroadcast.apply(vals);
      return lowerLdStMatrix(loc, newRegLayout, provenI8Align, memDescType,
                             vals, smemObj, rewriter, targetInfo,
                             typeConverter);
    } else {
      auto newRegLayout = removeBroadcast.apply(regLayout);
      auto result =
          lowerLdStMatrix(loc, newRegLayout, provenI8Align, memDescType, vals,
                          smemObj, rewriter, targetInfo, typeConverter);
      if (succeeded(result)) {
        vals = broadcastAs(vals, regLayout);
      }
      return result;
    }
  }
  auto paddedEnc =
      dyn_cast<PaddedSharedEncodingAttr>(memDescType.getEncoding());
  bool capI8Vec = provenI8Align && *provenI8Align < 16;
  if (paddedEnc && !capI8Vec) {
    return failure();
  }
  auto memLayout =
      paddedEnc ? paddedEnc.getLinearComponent() : toLinearLayout(memDescType);
  auto cvt = regLayout.invertAndCompose(memLayout);
  auto kBlock = StringAttr::get(loc.getContext(), "block");
  auto maybeSublayout = cvt.quotient({kBlock});
  if (!maybeSublayout) {
    return failure();
  }
  cvt = maybeSublayout.value();
  auto smemBase = smemObj.getBase();
  auto affineOffset = smemObj.getShmemOffset(loc, rewriter, memDescType);
  auto maskSpanAffineOffset = smemObj.getMaskSpanOffsets(memDescType);
  auto llvmElemTy = typeConverter->convertType(memDescType.getElementType());
  if (isStore && (!provenI8Align || *provenI8Align >= 4) &&
      succeeded(lowerPackedI8SharedStore(loc, regLayout, memDescType, vals,
                                         smemBase, affineOffset, rewriter,
                                         targetInfo)))
    return success();
  if (!paddedEnc && (!provenI8Align || *provenI8Align >= 16)) {
    for (bool transpose : {false, true}) {
      auto result = LLVM::PPU::lowerLdStMatrix(
          loc, cvt, transpose, vals, smemBase, affineOffset,
          maskSpanAffineOffset, llvmElemTy, rewriter, targetInfo);
      if (succeeded(result)) {
        return result;
      }
    }
  }
  if (capI8Vec) {
    // Generic lowering would infer vector width from the layout alone.
    // Cap it at the proven shared-memory alignment so wider misaligned
    // transactions are never emitted.
    int maxVecElems = static_cast<int>(*provenI8Align);
    if (paddedEnc)
      maxVecElems = std::min<int>(maxVecElems, paddedEnc.getMinInterval());
    auto calcPaddedOffset = [&](Value smemOffset) -> Value {
      if (!paddedEnc)
        return smemOffset;
      TritonLLVMOpBuilder b(loc, rewriter);
      Value padOffset = emitPadding(loc, rewriter, paddedEnc, /*bitwidth=*/8,
                                    smemOffset, /*offsetInBytes=*/true);
      return b.add(smemOffset, padOffset).getResult();
    };
    auto loaded =
        lowerLdStShared(loc, loc.getContext(), cvt, vals, llvmElemTy, smemBase,
                        calcPaddedOffset, affineOffset, maskSpanAffineOffset,
                        rewriter, targetInfo, /*maybeMaxVecElems=*/maxVecElems);
    if (!isStore)
      vals = std::move(loaded);
    return success();
  }
  return failure();
}

// Load packed INT8 operands through a register transpose. The shared-memory
// offset includes any swizzled subslice offset.
LogicalResult lowerPackedI8Transpose(Location loc, RankedTensorType tensorTy,
                                     MemDescType memDescType, Value &src,
                                     Value smemBase, Value affineOffset,
                                     Type llvmElemTy,
                                     ConversionPatternRewriter &rewriter,
                                     const ppu::TargetInfo &targetInfo,
                                     const LLVMTypeConverter *typeConverter) {
  auto *ctx = loc.getContext();
  if (targetInfo.getComputeCapability() != 80 ||
      minimalCvtLayout(memDescType, tensorTy)
          .hasInDim(StringAttr::get(ctx, "block")))
    return failure();
  auto regL = toLinearLayout(tensorTy.getShape(), tensorTy.getEncoding());
  auto plan =
      matchPackedI8TransposeLayout(ctx, regL, memDescType, {2u},
                                   /*requireInvertibleRegLayout=*/false);
  if (!plan)
    return failure();

  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto directModule =
      rewriter.getBlock()->getParent()->getParentOfType<ModuleOp>();
  auto nativeTranspose = getPPUMatTransB8Intrinsic(rewriter, loc, directModule);
  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
  SmallVector<Value> values;
  values.reserve(plan->regCount);
  for (unsigned index = 0; index < plan->regCount; index += 4) {
    Value address =
        emitPackedI8SmemAddress(loc, rewriter, b, *plan, index, laneId, warpId,
                                smemBase, affineOffset, llvmElemTy);
    auto loadOp = b.load(i32_ty, address);
    loadOp.setAlignment(4);
    Value changed = createLLVMCallOp(rewriter, loc, nativeTranspose,
                                     ValueRange{loadOp.getResult()})
                        .getResult();
    Value bytes = b.bitcast(changed, vec_ty(llvmElemTy, 4));
    for (unsigned byte = 0; byte < 4; ++byte)
      values.push_back(b.extract_element(llvmElemTy, bytes, b.i32_val(byte)));
  }
  auto packedType = LLVM::LLVMStructType::getLiteral(
      ctx, SmallVector<Type>(values.size(), llvmElemTy));
  src = packLLElements(loc, typeConverter, values, rewriter, packedType);
  return success();
}

LogicalResult lowerPPULdMatrix(
    Location loc, RankedTensorType tensorTy, MemDescType memDescType,
    std::optional<uint64_t> provenI8Align, bool transpose,
    Value &src, // Output for ldmatrix
    Value smemBase, Value affineOffset, Type llvmElemTy,
    ConversionPatternRewriter &rewriter, const ppu::TargetInfo &targetInfo,
    const LLVMTypeConverter *typeConverter,
    std::pair<size_t, Type> *const llvmOpCount = nullptr) {
  // Lower load via ppu.ldmatrix
  if (!targetInfo.supportLdMatrix() ||
      isa<PaddedSharedEncodingAttr>(memDescType.getEncoding()))
    return failure();

  bool isPPU0010 = false;
  bool isPPU0015 = false;
  auto dotEnc = dyn_cast<DotOperandEncodingAttr>(tensorTy.getEncoding());
  if (dotEnc) {
    auto mmaEncoding =
        dyn_cast<triton::gpu::PPUMmaEncodingAttr>(dotEnc.getParent());
    if (mmaEncoding && (mmaEncoding.isPPU0010() || mmaEncoding.isPPU0015())) {
      isPPU0010 = mmaEncoding.isPPU0010();
      isPPU0015 = mmaEncoding.isPPU0015();
    }
  }
  if (!isPPU0010 && !isPPU0015)
    return failure();

  auto rank = tensorTy.getRank();
  auto kOrder = dotEnc.getOpIdx() == 0 ? rank - 1 : rank - 2;
  auto nonKOrder = dotEnc.getOpIdx() == 0 ? rank - 2 : rank - 1;
  auto bitwidth = tensorTy.getElementTypeBitWidth();
  auto shape = tensorTy.getShape();

  // Limitation: check kWidth * bitwidth
  if (dotEnc.getKWidth() * bitwidth != 32)
    return failure();

  // On PPU0010 (cc == 80), prefer packed 32-bit loads + v.mat.trans.b8 over
  // legacy ppu.ldmatrix.sync.aligned.m16n16.x1.trans.b8.shared: the legacy
  // macro expands in ppu-llc into a tsmcnt(0) stall, 4 warp shuffles, masked
  // moves, and still 2 v.mat.trans.b8 ops, whereas packed transpose avoids
  // shuffles, pipelines TSM loads, and also supports Operand A and subslices.
  bool packedInt8Transpose = isPPU0010 && transpose && rank == 2 &&
                             tensorTy.getElementType().isInteger(8) &&
                             (!provenI8Align || *provenI8Align >= 4) &&
                             shape[kOrder] >= 32 && shape[nonKOrder] >= 16;
  if (packedInt8Transpose &&
      succeeded(lowerPackedI8Transpose(loc, tensorTy, memDescType, src,
                                       smemBase, affineOffset, llvmElemTy,
                                       rewriter, targetInfo, typeConverter)))
    return success();

  // Limitation: Only support 2d matrices now but we should
  // be able to support 3D minor changes
  if (rank > 2)
    return failure();

  // Limitation: a subslice (a view smaller than its allocation) is not
  // supported.
  if (memDescType.getAllocShape().take_back(rank) != memDescType.getShape())
    return failure();

  // Limitation: Minimum tile size
  if (bitwidth == 8) {
    if (shape[kOrder] < 32 || shape[nonKOrder] < 16)
      return failure();
  } else {
    if (shape[kOrder] < (8 * 16 / bitwidth) || shape[nonKOrder] < 8)
      return failure();
  }

  assert(llvmOpCount == nullptr && "NYI");
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto *ctx = tensorTy.getContext();
  auto cvt = minimalCvtLayout(memDescType, tensorTy);

  auto S = [ctx](StringRef v) { return StringAttr::get(ctx, v); };
  auto kReg = S("register");
  auto kLane = S("lane");
  auto kWarp = S("warp");
  auto kBlock = S("block");
  auto kOffset = S("offset");
  auto smemPtrTy = ptr_ty(ctx, 3);
  // In the transpose case, consecutive elements are not stored contiguously
  // so we cannot split an fp32
  // We could support bitwidth == 8, but it'd be a rather weird layout
  // so we don't do that for now
  // if ((!transpose && bitwidth > 32) || (transpose && bitwidth != 16))

  // support bitwidth == 8 on PPU
  if ((!transpose && bitwidth > 32) ||
      (transpose && bitwidth != 16 && bitwidth != 8))
    return failure();

  bool Opb8bLdmatrix =
      isPPU0010 && bitwidth == 8 && dotEnc.getOpIdx() == 1 && transpose;

  // Legacy ppu.ldmatrix issues 8-byte (b32x2) loads for Opb8bLdmatrix and
  // 16-byte (b32x4) loads for non-transposed i8 operands.
  if (provenI8Align && *provenI8Align < (Opb8bLdmatrix ? 8u : 16u))
    return failure();

  // Inter block stmatrix is not supported
  if (cvt.hasInDim(kBlock))
    return failure();

  // The legacy byte-transpose ldmatrix path only supports operand B.
  if (bitwidth == 8 && transpose && !Opb8bLdmatrix)
    return failure();

  auto srcVals = SmallVector<Value>{};

  std::optional<ColumnAction> maybePermutation;
  LinearLayout tile;
  if (!transpose) {
    tile = LinearLayout::identity1D(32 / bitwidth, kReg, kOffset) *
           LinearLayout::identity1D(4, kLane, kOffset);

    // Find if there is a register permutation that allows us to divideLeft
    // We need to pass the map from regs to offsets, as is cvt
    // maybePermutation = regPermForDivideLeft(cvt, tile);
    maybePermutation = regPermForDivide(cvt, tile, /*left=*/true);
    if (!maybePermutation.has_value()) {
      return failure();
    }
    auto permutation = maybePermutation.value();
    // Check if the action indeed allows us to divideLeft
    cvt = permutation.apply(cvt);
  }

  LinearLayout reps;
  if (!transpose) {
    auto maybeQuot = divideLeft(cvt, tile);
    if (!maybeQuot.has_value()) {
      return failure();
    }
    reps = zerosLike(tile) * maybeQuot.value();
  } else {
    // Division does not quite work here. To define this properly, we would need
    // to define a different multiplication that does:
    // A *' B = [[0, A], [B, 0]] and define leftDivision for it
    // We do it ad-hoc for now, as I beleive there's not much demand for this op
    // outside of this lowering.

    // We implement leftDivision as above for B = identity1D(8, kLane, kOffset)
    // Divisibility in the sense above is the same as regular divisibility
    // You need to see that the tile A is a sublayout of the matrix, and that
    // it has zeros above it and to its right.

    // In particular, offsets lanes 4, 8, 16 map to offsets 1, 2, 4...
    const auto &laneBases = cvt.getBases().find(kLane)->second;
    for (int i = 0; i < 3; ++i) {
      if (laneBases[i + 2][0] != (1 << i))
        return failure();
    }
    // ... and no other basis should depend on 1, 2, 4
    // Note that this gives us the usual alignment condition, but we have
    // translated it to checking that the matrix to the left of A is all zeros
    for (auto dim : cvt.getInDimNames()) {
      const auto &bases = cvt.getBases().find(dim)->second;
      for (auto [i, basis] : llvm::enumerate(bases)) {
        if (dim == kLane && i >= 2)
          continue;
        if (basis[0] & 0b111)
          return failure();
      }
    }

    // Hack: We are not going to use in the rest of the function reps[kLane][2:]
    // so we don't need to zero them out
    reps = cvt;
  }

  // We must have at least 2 register elements to use stmatrix.trans
  if (transpose && reps.getInDimSizeLog2(kReg) < llvm::Log2_32(32 / bitwidth)) {
    return failure();
  }

  // Choose up to 4 packs of 32-bit elements indexed by the next (at most) two
  // bases as the vectorisation factor. We don't consider the basis of the tile
  // for vectorisation so we substract them
  auto vec = std::min<int32_t>(2, reps.getInDimSizeLog2(kReg) -
                                      llvm::Log2_32(32 / bitwidth));

  // Map from kReg, kLane, kWarp to beginning of each tile
  assert(reps.getOutDimSize(kOffset) == cvt.getOutDimSize(kOffset));

  LinearLayout addrLayout = choosePPULdMatrixLayout(dotEnc, shape, transpose,
                                                    bitwidth, Opb8bLdmatrix);
  LinearLayout sharedLayout =
      triton::gpu::toLinearLayout(shape, memDescType.getEncoding());
  LinearLayout regToSharedLayout = addrLayout.invertAndCompose(sharedLayout);
  std::optional<int32_t> maxVecElems = 8 * 16 / bitwidth;
  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
  Value regBase = applyLinearLayout(loc, rewriter, regToSharedLayout,
                                    {{kReg, b.i32_val(0)},
                                     {kLane, laneId},
                                     {kWarp, warpId},
                                     {kBlock, b.i32_val(0)}})[0]
                      .second;

  // Elements per op
  auto nVecs = 1 << vec;
  if (isPPU0010 && Opb8bLdmatrix)
    nVecs = 2;
  auto elemsPerVec = 32 / bitwidth;
  auto step = nVecs * elemsPerVec;
  for (int i = 0; i < cvt.getInDimSize(kReg); i += step) {
    auto regIdx = reps.apply({{kReg, i}, {kLane, 0}, {kWarp, 0}})[0].second;
    Value offset = b.xor_(regBase, b.i32_val(regIdx));
    auto vecAddr = b.gep(smemPtrTy, llvmElemTy, smemBase, offset,
                         LLVM::GEPNoWrapFlags::inbounds);
    Type packedTy = vec_ty(llvmElemTy, 32 / bitwidth);
    Type matTy = nVecs == 1
                     ? i32_ty
                     : static_cast<Type>(LLVM::LLVMStructType::getLiteral(
                           ctx, SmallVector<Type>(nVecs, i32_ty)));
    Value res = rewriter
                    .create<triton::ppugpu::PPULoadMatrixOp>(
                        loc, matTy, vecAddr,
                        /*needTrans=*/transpose, Opb8bLdmatrix)
                    .getResult();

    // Extract result into srcVals
    bool needExchange = false;
    if (isPPU0015 && dotEnc && dotEnc.getOpIdx() == (transpose ? 0 : 1)) {
      needExchange = true;
    }
    if (needExchange) {
      auto resultType = cast<LLVM::LLVMStructType>(res.getType());
      assert(resultType.getBody().size() == 4 && "Unexpected vector size");
      SmallVector<Value> elemsI32;
      elemsI32.push_back(b.extract_val(i32_ty, res, 0));
      elemsI32.push_back(b.extract_val(i32_ty, res, 2));
      elemsI32.push_back(b.extract_val(i32_ty, res, 1));
      elemsI32.push_back(b.extract_val(i32_ty, res, 3));
      for (int j = 0; j < 4; j++) {
        Value output = b.bitcast(elemsI32[j], vec_ty(llvmElemTy, elemsPerVec));
        for (int k = 0; k < elemsPerVec; k++) {
          srcVals.push_back(
              b.extract_element(llvmElemTy, output, b.i32_val(k)));
        }
      }
    } else {
      for (int j = 0; j < nVecs; j++) {
        Value output = nVecs == 1 ? res : b.extract_val(i32_ty, res, j);
        output = b.bitcast(output, vec_ty(llvmElemTy, elemsPerVec));
        for (int k = 0; k < elemsPerVec; k++) {
          srcVals.push_back(
              b.extract_element(llvmElemTy, output, b.i32_val(k)));
        }
      }
    }
  }

  auto structTy = LLVM::LLVMStructType::getLiteral(
      ctx, SmallVector<Type>(srcVals.size(), llvmElemTy));
  src = packLLElements(loc, typeConverter, srcVals, rewriter, structTy);
  return success();
}

struct LocalLoadOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp> {
public:
  LocalLoadOpConversion(const LLVMTypeConverter &converter,
                        const ppu::TargetInfo &targetInfo,
                        PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp>(converter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getSrc())
      return failure();
    MemDescType memDescType = op.getSrc().getType();
    RankedTensorType dstTy = op.getType();
    Type llvmElemTy = typeConverter->convertType(dstTy.getElementType());
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        op.getLoc(), adaptor.getSrc(), llvmElemTy, rewriter);
    Value smemBase = smemObj.getBase();
    Attribute srcLayout = memDescType.getEncoding();

    // Try to lower to ppu.ldmatrix.swzl for AIU load
    if (auto sharedEnc = dyn_cast<PPUAIUSharedEncodingAttr>(srcLayout)) {
      Attribute dstLayout = dstTy.getEncoding();
      if (isa<DotOperandEncodingAttr>(dstLayout) &&
          isa<PPUMmaEncodingAttr>(
              cast<DotOperandEncodingAttr>(dstLayout).getParent())) {
        return lowerAIUSharedToPPUDotOperand(op, adaptor, getTypeConverter(),
                                             rewriter);
      } else {
        return lowerAIUSharedToDistributed(op, adaptor, getTypeConverter(),
                                           rewriter);
      }
    }

    // Prove i8 shared-memory alignment before selecting matrix or wide loads.
    std::optional<uint64_t> provenI8Align =
        getProvenI8SharedAlignment(op.getSrc(), memDescType);
    if (!provenI8Align || *provenI8Align >= 4) {
      Value affineOffset =
          smemObj.getShmemOffset(op.getLoc(), rewriter, memDescType);
      for (bool transpose : {false, true}) {
        Value val;
        if (succeeded(lowerPPULdMatrix(op.getLoc(), dstTy, memDescType,
                                       provenI8Align, transpose, val, smemBase,
                                       affineOffset, llvmElemTy, rewriter,
                                       targetInfo, getTypeConverter()))) {
          rewriter.replaceOp(op, val);
          return success();
        }
      }
    }

    auto *typeConverter = getTypeConverter();
    llvm::SmallVector<Value> values;
    auto regLayout = toLinearLayout(dstTy);
    auto result = lowerLdStMatrix(op.getLoc(), regLayout, provenI8Align,
                                  memDescType, values, smemObj, rewriter,
                                  targetInfo, getTypeConverter());
    if (failed(result))
      result = lowerLaneBroadcastLoad(op, regLayout, llvmElemTy, smemObj,
                                      values, rewriter);
    if (failed(result)) {
      return failure();
    }
    auto structTy = LLVM::LLVMStructType::getLiteral(
        op.getLoc().getContext(), SmallVector<Type>(values.size(), llvmElemTy));
    auto value =
        packLLElements(op.getLoc(), typeConverter, values, rewriter, structTy);
    rewriter.replaceOp(op, value);
    return success();
  }

  // A load whose layout is broadcast over the lanes of a warp (e.g. a slice
  // along the lane dimension): all lanes read the same addresses. They are
  // computed from a warp ID marked warp-uniform, so ppu-llc keeps the
  // addresses, and the loaded values, in scalar registers. Otherwise it only
  // proves this for some forms of threadIdx.x / 32, which LLVM may fold away.
  // The marking is a side-effecting builtin, emitted once per load. A dot
  // operand stays on the generic path: moving its elements to scalar registers
  // costs a move per element.
  LogicalResult
  lowerLaneBroadcastLoad(triton::gpu::LocalLoadOp op,
                         const LinearLayout &regLayout, Type llvmElemTy,
                         SharedMemoryObject smemObj, SmallVector<Value> &values,
                         ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    MLIRContext *ctx = rewriter.getContext();
    MemDescType memDescType = op.getSrc().getType();
    auto kReg = str_attr("register");
    auto kLane = str_attr("lane");
    auto kWarp = str_attr("warp");
    auto kBlock = str_attr("block");
    auto kOffset = str_attr("offset");
    if (isa<DotOperandEncodingAttr>(op.getType().getEncoding()) ||
        isa<PaddedSharedEncodingAttr>(memDescType.getEncoding()))
      return failure();
    LinearLayout cvt = regLayout.invertAndCompose(toLinearLayout(memDescType));
    if (!cvt.isTrivialOver({kBlock}))
      return failure();
    cvt = cvt.sublayout({kReg, kLane, kWarp}, {kOffset});
    if (llvm::any_of(cvt.getBases().lookup(kLane),
                     [](ArrayRef<int32_t> basis) { return basis[0] != 0; }))
      return failure();

    auto removeBroadcast = actionRemoveBroadcastedRegs(cvt);
    LinearLayout ldCvt = removeBroadcast.apply(cvt);
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    if (!matchPattern(warpId, m_Constant()))
      warpId = LLVM::PPU::toUniformB32(loc, rewriter, warpId);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto emitLd = [&](RewriterBase &rewriter, Location loc, ArrayRef<Value>,
                      Value shmemAddr, int, VectorType vecTy) {
      Value vec = targetInfo.loadDShared(rewriter, loc, shmemAddr, std::nullopt,
                                         vecTy, /*pred=*/b.true_val(), op);
      return unpackLLVector(loc, vec, rewriter);
    };
    values = lowerLdSt(
        loc, ctx, ldCvt, {}, llvmElemTy, smemObj.getBase(),
        [](Value offset) { return offset; },
        smemObj.getShmemOffset(loc, rewriter, memDescType),
        smemObj.getMaskSpanOffsets(memDescType), laneId, warpId, rewriter,
        targetInfo, /*maybeMaxVecElems=*/std::nullopt, emitLd);
    if (!removeBroadcast.isIdentity())
      values = broadcastAs(values, cvt);
    return success();
  }

  LogicalResult
  lowerAIUSharedToDistributed(triton::gpu::LocalLoadOp op,
                              triton::gpu::LocalLoadOpAdaptor adaptor,
                              const LLVMTypeConverter *typeConverter,
                              ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto srcTy = op.getSrc().getType();
    auto dstTy = op.getResult().getType();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getSrc(),
        typeConverter->convertType(srcTy.getElementType()), rewriter);
    auto elemTy = typeConverter->convertType(dstTy.getElementType());

    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto dstShape = dstTy.getShape();
    assert(dstShape.size() <= 2 &&
           "Unexpected rank of loadSharedToDistributed");
    auto dstDistributedLayout = dstTy.getEncoding();
    auto srcSharedLayout =
        cast<triton::gpu::PPUAIUSharedEncodingAttr>(srcTy.getEncoding());
    auto srcElemTy = srcTy.getElementType();
    auto dstElemTy = dstTy.getElementType();
    LDBG("loadSharedToDistributed elemTy "
         << elemTy << " srcElemTy " << srcElemTy << " dstElemTy " << dstElemTy);

    auto inOrd = llvm::to_vector(srcSharedLayout.getOrder());
    auto outOrd = triton::gpu::getOrder(dstTy);
    unsigned outVec =
        inOrd == outOrd ? triton::gpu::getContigPerThread(dstTy)[outOrd[0]] : 1;

    unsigned inVec = 128 / elemTy.getIntOrFloatBitWidth();
    unsigned minVec = std::min(outVec, inVec);
    unsigned outElems = triton::gpu::getTotalElemsPerThread(dstTy);
    SmallVector<Value> offsetVals = {
        LLVM::PPU::getStrides(smemObj, srcTy, loc, rewriter).size(),
        b.i32_val(0)};

    DenseMap<unsigned, Value> sharedPtrs;
    sharedPtrs = LLVM::PPU::getAIUSwizzledSharedPtrs(
        loc, targetInfo, outVec, dstTy, srcTy, srcSharedLayout, elemTy, smemObj,
        rewriter, offsetVals);

    assert(outElems % minVec == 0 && "Unexpected number of elements");
    unsigned numVecs = outElems / minVec;
    auto wordTy = vec_ty(elemTy, minVec);
    SmallVector<Value> outVals(outElems);
    for (unsigned i = 0; i < numVecs; ++i) {
      Value smemAddr = sharedPtrs[i * minVec];
      smemAddr = b.bitcast(smemAddr, ptr_ty(rewriter.getContext(), 3));
      auto valVec = b.load(wordTy, smemAddr);
      valVec.setAlignment(minVec * elemTy.getIntOrFloatBitWidth() / 8);
      for (unsigned v = 0; v < minVec; ++v) {
        Value currVal = b.extract_element(elemTy, valVec, b.i32_val(v));
        outVals[i * minVec + v] = currVal;
      }
    }

    Value result = packLLElements(loc, typeConverter, outVals, rewriter, dstTy);
    rewriter.replaceOp(op, result);
    return success();
  }

  LogicalResult
  lowerAIUSharedToPPUDotOperand(triton::gpu::LocalLoadOp op,
                                triton::gpu::LocalLoadOpAdaptor adaptor,
                                const LLVMTypeConverter *typeConverter,
                                ConversionPatternRewriter &rewriter) const {
    auto ctx = rewriter.getContext();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto src = op.getSrc();
    auto dstTy = cast<RankedTensorType>(op.getType());
    auto srcTy = cast<MemDescType>(op.getSrc().getType());
    auto dotEnc = cast<DotOperandEncodingAttr>(dstTy.getEncoding());
    auto mmaEncoding =
        dyn_cast<triton::gpu::PPUMmaEncodingAttr>(dotEnc.getParent());
    auto llvmElemTy = typeConverter->convertType(dstTy.getElementType());
    auto bitwidth = llvmElemTy.getIntOrFloatBitWidth();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                         llvmElemTy, rewriter);
    Value res;
    if (auto sharedEnc = cast<PPUAIUSharedEncodingAttr>(srcTy.getEncoding())) {
      auto aiuLoad = sharedEnc.getAIUStrategy();
      if (mmaEncoding.isPPU0010()) {
        res = SharedToDotOperandPPUAIUV1::convertLayout(
            dotEnc.getOpIdx(), rewriter, loc, src, dotEnc, smemObj,
            getTypeConverter(), getThreadId(rewriter, loc), aiuLoad);
      } else if (mmaEncoding.isPPU0015()) {
        res = SharedToDotOperandPPUAIUV2::convertLayout(
            dotEnc.getOpIdx(), rewriter, loc, src, dotEnc, smemObj,
            getTypeConverter(), getThreadId(rewriter, loc), aiuLoad);
      } else {
        assert(false && "Unsupported mma layout found");
      }
    } else if (auto sharedEnc =
                   cast<SwizzledSharedEncodingAttr>(srcTy.getEncoding())) {
      // TODO old version for compute the address
      assert(false && "Unsupported mma layout found");
    }

    auto elemsI32 = unpackLLElements(loc, res, rewriter);
    // Unpack i32 values to the original type
    SmallVector<Value> elems;
    auto numElemsPerVec = 32 / bitwidth;
    auto vecTy = vec_ty(llvmElemTy, numElemsPerVec);
    for (int v = 0; v < static_cast<int>(elemsI32.size()); ++v) {
      auto vec = b.bitcast(elemsI32[v], vecTy);
      for (int i = 0; i < numElemsPerVec; ++i)
        elems.push_back(b.extract_element(llvmElemTy, vec, b.i32_val(i)));
    }

    auto structTy = LLVM::LLVMStructType::getLiteral(
        ctx, SmallVector<Type>(elems.size(), llvmElemTy));
    auto ret = packLLElements(loc, typeConverter, elems, rewriter, structTy);
    rewriter.replaceOp(op, ret);
    return success();
  }

private:
  const ppu::TargetInfo &targetInfo;
};

struct LocalAllocOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalAllocOp> {
  LocalAllocOpConversion(const LLVMTypeConverter &converter,
                         const ppu::TargetInfo &targetInfo,
                         PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<triton::gpu::LocalAllocOp>(converter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalAllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getSrc())
      return failure();
    MemDescType memDescType = op.getType();
    RankedTensorType regTy = op.getSrc().getType();
    Type llvmElemTy = typeConverter->convertType(regTy.getElementType());
    Value smemBase =
        LLVM::getSharedMemoryBase(op.getLoc(), rewriter, targetInfo, op);
    auto smemObj = SharedMemoryObject(
        smemBase, llvmElemTy, memDescType.getRank(), op.getLoc(), rewriter);

    auto regLayout = toLinearLayout(regTy);
    auto values = unpackLLElements(op.getLoc(), adaptor.getSrc(), rewriter);
    std::optional<uint64_t> provenI8Align =
        getProvenI8SharedAlignment(op.getResult(), memDescType);
    auto result = lowerLdStMatrix(op.getLoc(), regLayout, provenI8Align,
                                  memDescType, values, smemObj, rewriter,
                                  targetInfo, getTypeConverter());
    if (failed(result)) {
      return failure();
    }

    auto retVal =
        getStructFromSharedMemoryObject(op.getLoc(), smemObj, rewriter);
    rewriter.replaceOp(op, retVal);
    return success();
  }

private:
  const ppu::TargetInfo &targetInfo;
};

struct LocalStoreOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalStoreOp> {
  LocalStoreOpConversion(const LLVMTypeConverter &converter,
                         const ppu::TargetInfo &targetInfo,
                         PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<triton::gpu::LocalStoreOp>(converter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MemDescType memDescType = op.getDst().getType();
    RankedTensorType srcTy = op.getSrc().getType();
    Type llvmElemTy = typeConverter->convertType(srcTy.getElementType());
    SharedMemoryObject smemObj = LLVM::getSharedMemoryObjectFromStruct(
        op.getLoc(), adaptor.getDst(), llvmElemTy, rewriter);

    auto regLayout = toLinearLayout(srcTy);
    auto values = unpackLLElements(op.getLoc(), adaptor.getSrc(), rewriter);
    std::optional<uint64_t> provenI8Align =
        getProvenI8SharedAlignment(op.getDst(), memDescType);
    auto result = lowerLdStMatrix(op.getLoc(), regLayout, provenI8Align,
                                  memDescType, values, smemObj, rewriter,
                                  targetInfo, getTypeConverter());
    if (failed(result)) {
      return failure();
    }
    rewriter.eraseOp(op);
    return success();
  }

private:
  const ppu::TargetInfo &targetInfo;
};
} // namespace

void mlir::triton::ppu::populateMemoryOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const TargetInfo &targetInfo,
    RewritePatternSet &patterns, PatternBenefit benefit) {
  // Backend optimized memory ops get higher benefit
  patterns.add<LocalAllocOpConversion>(typeConverter, targetInfo,
                                       benefit.getBenefit() + 1);
  patterns.add<LocalStoreOpConversion>(typeConverter, targetInfo,
                                       benefit.getBenefit() + 1);
  patterns.add<LocalLoadOpConversion>(typeConverter, targetInfo,
                                      benefit.getBenefit() + 1);
  mlir::triton::populateMemoryOpToLLVMPatterns(typeConverter, targetInfo,
                                               patterns, benefit);
}
