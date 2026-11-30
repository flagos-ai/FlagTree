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

//===----------------------------------------------------------------------===//
// Shared analysis for extract_tile_store fusion and NVIDIA LLVM lowering.
//===----------------------------------------------------------------------===//

#ifndef TRITON_TLE_FUSE_EXTRACT_TILE_STORE_UTILS_H
#define TRITON_TLE_FUSE_EXTRACT_TILE_STORE_UTILS_H

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace mlir::triton::tle::detail {

namespace ttg = mlir::triton::gpu;

// A generic function argument is not assumed uniform: this may be a device
// function called with lane-dependent data.
inline bool isUniformExtractTileStoreIndex(Value value, unsigned depth = 0) {
  if (depth > 24)
    return false;
  APInt constant;
  if (matchPattern(value, m_ConstantInt(&constant)))
    return true;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || arg.getArgNumber() != 0)
      return false;
    return isUniformExtractTileStoreIndex(loop.getLowerBound(), depth + 1) &&
           isUniformExtractTileStoreIndex(loop.getUpperBound(), depth + 1) &&
           isUniformExtractTileStoreIndex(loop.getStep(), depth + 1);
  }
  Operation *def = value.getDefiningOp();
  if (!def)
    return false;
  StringRef name = def->getName().getStringRef();
  if (name == "tt.get_program_id" || name == "tt.get_num_programs")
    return true;
  if (def->getName().getDialectNamespace() != "arith" ||
      def->getNumRegions() != 0 || def->getNumOperands() == 0)
    return false;
  return llvm::all_of(def->getOperands(), [&](Value operand) {
    return isUniformExtractTileStoreIndex(operand, depth + 1);
  });
}

inline bool hasUniformExtractTileStoreControlFlow(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (auto loop = dyn_cast<scf::ForOp>(parent)) {
      if (!isUniformExtractTileStoreIndex(loop.getLowerBound()) ||
          !isUniformExtractTileStoreIndex(loop.getUpperBound()) ||
          !isUniformExtractTileStoreIndex(loop.getStep()))
        return false;
    } else if (auto branch = dyn_cast<scf::IfOp>(parent)) {
      if (!isUniformExtractTileStoreIndex(branch.getCondition()))
        return false;
    } else if (isa<scf::WhileOp>(parent)) {
      bool insideWarpSpecialize = false;
      for (Operation *ancestor = parent->getParentOp(); ancestor;
           ancestor = ancestor->getParentOp()) {
        StringRef name = ancestor->getName().getStringRef();
        if (name == "ttg.warp_specialize" ||
            name == "ttg.warp_specialize.partitions") {
          insideWarpSpecialize = true;
          break;
        }
      }
      if (!insideWarpSpecialize)
        return false;
      continue;
    } else {
      StringRef name = parent->getName().getStringRef();
      if (name == "tt.func" || name == "llvm.func" ||
          name == "ttg.warp_specialize" ||
          name == "ttg.warp_specialize.partitions" || name == "builtin.module")
        continue;
      return false;
    }
  }
  return true;
}

/// This plan proves only ExtractTile register selection.  It makes no claim
/// that storeLayout is stmatrix-compatible.
struct ExtractTileRegisterPlan {
  LinearLayout storeLayout;
  std::vector<std::vector<unsigned>> sourceRegs;
};

inline FailureOr<ExtractTileRegisterPlan>
buildExtractTileRegisterPlan(RankedTensorType srcTy, ttg::MemDescType dstTy,
                             Value indexValue, ArrayRef<int64_t> shape,
                             Operation *controlFlowAnchor) {

  // These are operation/extraction correctness constraints, not stmatrix
  // feasibility checks, so they must remain outside lowerLdStMatrix().
  if (!srcTy || !dstTy || srcTy.getRank() != 2 || dstTy.getRank() != 2 ||
      !isa<ttg::NvidiaMmaEncodingAttr>(srcTy.getEncoding()) ||
      !isa<ttg::SharedMemorySpaceAttr>(dstTy.getMemorySpace()) ||
      !dstTy.getMutableMemory() ||
      srcTy.getElementType() != dstTy.getElementType() ||
      !isa<IntegerType, FloatType>(srcTy.getElementType()) ||
      isa<ttg::PaddedSharedEncodingAttr>(dstTy.getEncoding()) ||
      !hasUniformExtractTileStoreControlFlow(controlFlowAnchor))
    return failure();

  if (shape.size() != 2 || !llvm::equal(shape, dstTy.getShape()))
    return failure();

  auto allocShape = dstTy.getAllocShape();
  if (allocShape.size() < 2 || allocShape.size() > 3)
    return failure();

  // The index must be warp-uniform because stmatrix is a warp collective and
  // all lanes must select the same logical tile.
  std::optional<uint32_t> staticIndex;
  APInt index;
  if (matchPattern(indexValue, m_ConstantInt(&index)))
    staticIndex = uint32_t(index.zextOrTrunc(32).getZExtValue());
  else if (!isUniformExtractTileStoreIndex(indexValue))
    return failure();

  auto *ctx = srcTy.getContext();
  auto S = [ctx](StringRef name) { return StringAttr::get(ctx, name); };
  auto kReg = S("register");
  auto kLane = S("lane");
  auto kWarp = S("warp");
  auto kBlock = S("block");
  auto dimNames = standardOutDimNames(ctx, 2);

  LinearLayout srcLayout = ttg::toLinearLayout(srcTy).transposeOuts(dimNames);
  if (!srcLayout.hasInDim(kReg) || !srcLayout.hasInDim(kLane) ||
      !srcLayout.hasInDim(kWarp) || !srcLayout.hasInDim(kBlock) ||
      srcLayout.getInDimSize(kBlock) != 1 ||
      srcLayout.getInDimSize(kLane) != 32 || !srcLayout.isInjective() ||
      !srcLayout.isSurjective())
    return failure();
  for (StringAttr dim : srcLayout.getInDimNames())
    if (dim != kReg && dim != kLane && dim != kWarp && dim != kBlock)
      return failure();

  // The XOR-origin construction below relies on aligned power-of-two tiles:
  // tile-local coordinate bits and tile-origin bits are disjoint.
  auto powerOfTwo = [](int64_t size) {
    return size > 0 && llvm::isPowerOf2_64(uint64_t(size));
  };
  ArrayRef<int64_t> srcShape = srcTy.getShape();
  for (unsigned d = 0; d < 2; ++d)
    if (!powerOfTwo(srcShape[d]) || !powerOfTwo(shape[d]) ||
        srcShape[d] > (int64_t{1} << 30) || shape[d] > srcShape[d])
      return failure();

  // These are compile-time/code-size guards for enumerating sourceRegs, not
  // stmatrix layout checks.
  if (srcLayout.getInDimSizeLog2(kReg) > 12)
    return failure();
  uint64_t gridN = srcShape[1] / shape[1];
  uint64_t numTiles = (srcShape[0] / shape[0]) * gridN;
  if ((staticIndex && *staticIndex >= numTiles) ||
      (!staticIndex && numTiles > 8))
    return failure();

  LinearLayout tileLayout = ttg::toLinearLayout(shape, srcTy.getEncoding())
                                .transposeOuts(dimNames)
                                .removeZeroBasesAlongDim(kReg);
  if (!tileLayout.isInvertible() ||
      tileLayout.getInDimSize(kLane) != srcLayout.getInDimSize(kLane) ||
      tileLayout.getInDimSize(kWarp) != srcLayout.getInDimSize(kWarp) ||
      tileLayout.getInDimSize(kBlock) != 1)
    return failure();

  // Prove that mapping a tile owner back to the source changes register only:
  // source lane/warp/block are identical to tile lane/warp/block.
  LinearLayout srcInverse = srcLayout.invert();
  LinearLayout ownerMap = tileLayout.compose(srcInverse);
  auto registerMap = ownerMap.quotient({kLane, kWarp, kBlock});
  if (!registerMap || !registerMap->isInjective() ||
      !registerMap->hasInDim(kReg) || !registerMap->hasOutDim(kReg))
    return failure();

  auto coord = [](ArrayRef<std::pair<StringAttr, int32_t>> values,
                  StringAttr dim) -> int32_t {
    auto it = llvm::find_if(
        values, [&](const auto &entry) { return entry.first == dim; });
    assert(it != values.end());
    return it->second;
  };

  SmallVector<unsigned> zeroOriginRegs;
  for (unsigned reg = 0; reg < unsigned(tileLayout.getInDimSize(kReg)); ++reg) {
    auto sourceReg = registerMap->apply({{kReg, int32_t(reg)}});
    unsigned selected = unsigned(coord(sourceReg, kReg));
    if (selected >= unsigned(srcLayout.getInDimSize(kReg)))
      return failure();
    zeroOriginRegs.push_back(selected);
  }

  std::vector<std::vector<unsigned>> sourceRegs;
  unsigned rows = staticIndex ? 1 : unsigned(numTiles);
  sourceRegs.reserve(rows);
  for (unsigned row = 0; row < rows; ++row) {
    uint64_t tileIndex = staticIndex ? *staticIndex : row;
    int32_t originM = int32_t((tileIndex / gridN) * shape[0]);
    int32_t originN = int32_t((tileIndex % gridN) * shape[1]);
    auto owner =
        srcInverse.apply({{dimNames[0], originM}, {dimNames[1], originN}});

    // A tile origin is selectable locally only if it changes register and
    // leaves lane/warp/block unchanged.
    if (coord(owner, kLane) != 0 || coord(owner, kWarp) != 0 ||
        coord(owner, kBlock) != 0)
      return failure();

    unsigned originReg = unsigned(coord(owner, kReg));
    std::vector<unsigned> selected;
    selected.reserve(zeroOriginRegs.size());
    for (unsigned reg : zeroOriginRegs) {
      unsigned sourceReg = reg ^ originReg;
      if (sourceReg >= unsigned(srcLayout.getInDimSize(kReg)))
        return failure();
      selected.push_back(sourceReg);
    }
    sourceRegs.push_back(std::move(selected));
  }

  // Build tile-register -> physical shared offset. Stmatrix feasibility is
  // checked separately by the fusion preflight or by lowerLdStMatrix during
  // LLVM lowering.
  LinearLayout memLayout = ttg::toLinearLayout(dstTy);
  auto localCvt = tileLayout.invertAndCompose(memLayout).quotient({kBlock});
  if (!localCvt)
    return failure();

  return ExtractTileRegisterPlan{*localCvt, std::move(sourceRegs)};
}

inline FailureOr<ExtractTileRegisterPlan>
buildExtractTileRegisterPlan(ExtractTileStoreOp op) {
  return buildExtractTileRegisterPlan(
      dyn_cast<RankedTensorType>(op.getSrc().getType()),
      dyn_cast<ttg::MemDescType>(op.getDst().getType()), op.getIndex(),
      op.getTileShape(), op);
}

struct StMatrixStorePlan {
  LinearLayout storeLayout;
  std::vector<std::vector<unsigned>> sourceRegs;
  bool transpose;
};

// Equivalent to SharedMemoryObject::getMaskSpanOffsets, kept at the layout
// analysis level so the TTGIR fusion pass does not depend on LLVM conversion.
inline uint64_t getExtractTileStoreMaskSpan(ttg::MemDescType dstTy) {
  auto shape = dstTy.getShape();
  auto allocShape = dstTy.getAllocShape();
  if (allocShape.size() < shape.size() || allocShape.size() - shape.size() > 1)
    return ~uint64_t(0);
  allocShape = allocShape.take_back(shape.size());
  if (allocShape == shape)
    return 0;
  if (isa<ttg::PaddedSharedEncodingAttr>(dstTy.getEncoding()))
    return ~uint64_t(0);

  auto *ctx = dstTy.getContext();
  auto dimNames = standardOutDimNames(ctx, shape.size());
  auto kOffset = StringAttr::get(ctx, "offset");
  LinearLayout totalLayout =
      ttg::toLinearLayout(allocShape, dstTy.getEncoding());
  totalLayout = totalLayout.sublayout({kOffset}, dimNames);
  LinearLayout inverse = totalLayout.invert();
  SmallVector<std::pair<StringAttr, int32_t>> logicalOffsets;
  for (StringAttr dim : dimNames)
    logicalOffsets.push_back({dim, 0});

  uint64_t mask = 0;
  for (auto [dim, extents] : llvm::enumerate(llvm::zip(shape, allocShape))) {
    auto [viewExtent, allocExtent] = extents;
    for (int bit = llvm::Log2_32(viewExtent); bit < llvm::Log2_32(allocExtent);
         ++bit) {
      logicalOffsets[dim].second = 1 << bit;
      mask |= inverse.apply(logicalOffsets)[0].second;
    }
    logicalOffsets[dim].second = 0;
  }
  return mask;
}

// Match the fixed 16-bit NVIDIA stmatrix row/transpose candidates.
inline LogicalResult
matchExtractTileStoreStMatrixLayout(LinearLayout cvt, bool transpose,
                                    uint64_t maskSpanAffineOffset) {
  auto *ctx = cvt.getInDimNames().begin()->getContext();
  auto S = [ctx](StringRef name) { return StringAttr::get(ctx, name); };
  auto kReg = S("register"), kLane = S("lane"), kWarp = S("warp");
  auto kOffset = S("offset");
  if (cvt.hasInDim(S("block")) || !cvt.hasInDim(kReg) || !cvt.hasInDim(kLane) ||
      !cvt.hasInDim(kWarp) || cvt.getInDimSize(kLane) != 32 ||
      cvt.getNumOutDims() != 1 || !cvt.hasOutDim(kOffset))
    return failure();

  SmallVector<int32_t> laneContig =
      transpose ? SmallVector<int32_t>{2, 3, 4} : SmallVector<int32_t>{0, 1};
  SmallVector<int32_t> laneAddr =
      transpose ? SmallVector<int32_t>{0, 1} : SmallVector<int32_t>{2, 3, 4};
  SmallVector<size_t> laneOrder;
  for (int32_t laneBit : laneContig) {
    if (laneBit < 0 || laneBit >= cvt.getInDimSizeLog2(kLane) ||
        llvm::is_contained(laneOrder, size_t(laneBit)))
      return failure();
    laneOrder.push_back(laneBit);
  }
  for (int i = 0; i < cvt.getInDimSizeLog2(kLane); ++i)
    if (!llvm::is_contained(laneOrder, size_t(i)))
      laneOrder.push_back(i);
  cvt = ColumnAction(laneOrder, kLane, cvt.getInDimSizeLog2(kLane)).apply(cvt);

  constexpr int bitwidth = 16;
  int registerBases = llvm::Log2_32(128 / bitwidth) - laneContig.size();
  int addressRegisterBases = 3 - laneAddr.size();
  if (registerBases < 0 || addressRegisterBases < 0 ||
      registerBases + addressRegisterBases > cvt.getInDimSizeLog2(kReg))
    return failure();
  LinearLayout tile =
      LinearLayout::identity1D(1 << registerBases, kReg, kOffset) *
      LinearLayout::identity1D(1 << laneContig.size(), kLane, kOffset);
  auto permutation = regPermForDivide(cvt, tile, /*left=*/true);
  if (!permutation || !divideLeft(permutation->apply(cvt), tile))
    return failure();
  if (maskSpanAffineOffset & (tile.getOutDimSize(kOffset) - 1))
    return failure();
  return success();
}

// Keep fusion restricted to layouts accepted by the stmatrix preflight.
// Both fusion and LLVM lowering share the register-selection proof above.
inline FailureOr<StMatrixStorePlan>
buildStMatrixStorePlan(RankedTensorType srcTy, ttg::MemDescType dstTy,
                       Value indexValue, ArrayRef<int64_t> shape,
                       Operation *controlFlowAnchor, bool supportsStMatrix) {
  if (!supportsStMatrix || !srcTy ||
      !isa<IntegerType, FloatType>(srcTy.getElementType()) ||
      srcTy.getElementType().getIntOrFloatBitWidth() != 16)
    return failure();

  auto plan = buildExtractTileRegisterPlan(srcTy, dstTy, indexValue, shape,
                                           controlFlowAnchor);
  if (failed(plan))
    return failure();

  uint64_t maskSpan = getExtractTileStoreMaskSpan(dstTy);
  for (bool transpose : {false, true}) {
    if (succeeded(matchExtractTileStoreStMatrixLayout(plan->storeLayout,
                                                      transpose, maskSpan)))
      return StMatrixStorePlan{plan->storeLayout, std::move(plan->sourceRegs),
                               transpose};
  }
  return failure();
}

inline FailureOr<StMatrixStorePlan>
buildStMatrixStorePlan(ExtractTileStoreOp op, bool supportsStMatrix) {
  return buildStMatrixStorePlan(
      dyn_cast<RankedTensorType>(op.getSrc().getType()),
      dyn_cast<ttg::MemDescType>(op.getDst().getType()), op.getIndex(),
      op.getTileShape(), op, supportsStMatrix);
}

} // namespace mlir::triton::tle::detail

#endif // TRITON_TLE_FUSE_EXTRACT_TILE_STORE_UTILS_H

// Define TRITON_TLE_INCLUDE_NVIDIA_LOWERING before including this header to
// enable instruction emission and pattern registration. Fusion needs only
// the analysis above and must not depend on NVIDIA LLVM lowering helpers.
#if defined(TRITON_TLE_INCLUDE_NVIDIA_LOWERING) &&                             \
    !defined(TRITON_TLE_FUSE_EXTRACT_TILE_STORE_NVIDIA_LOWERING_H)
#define TRITON_TLE_FUSE_EXTRACT_TILE_STORE_NVIDIA_LOWERING_H

#include "../../../../nvidia/lib/TritonNVIDIAGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "../../../../nvidia/lib/TritonNVIDIAGPUToLLVM/Utility.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

namespace mlir::triton::tle::detail::nvidia_lowering {

/// Map a logical coordinate in the destination tile to a byte offset in the
/// concrete shared-memory object.  This mirrors LocalPointersOpToLLVM so that
/// memdesc views, swizzles, and padding are honored instead of treating the
/// destination as a flat scratch allocation.
inline FailureOr<Value>
computeSharedByteOffset(Location loc, ArrayRef<Value> tileCoords,
                        ttg::MemDescType memDescTy,
                        const SharedMemoryObject &smemObj, Type llvmElemTy,
                        ConversionPatternRewriter &rewriter) {
  auto *ctx = rewriter.getContext();
  TritonLLVMOpBuilder b(loc, rewriter);
  auto i32Ty = rewriter.getI32Type();
  auto ensureI32 = [&](Value value) -> Value {
    if (value.getType() == i32Ty)
      return value;
    auto intTy = dyn_cast<IntegerType>(value.getType());
    if (!intTy)
      return Value();
    if (intTy.getWidth() > 32)
      return rewriter.create<LLVM::TruncOp>(loc, i32Ty, value);
    if (intTy.isUnsigned())
      return rewriter.create<LLVM::ZExtOp>(loc, i32Ty, value);
    return rewriter.create<LLVM::SExtOp>(loc, i32Ty, value);
  };

  auto smemOffsets = smemObj.getOffsets();
  if (smemOffsets.size() != tileCoords.size())
    return failure();

  SmallVector<Value> logicalCoords;
  logicalCoords.reserve(tileCoords.size());
  for (auto [coord, offset] : llvm::zip_equal(tileCoords, smemOffsets)) {
    Value coordI32 = ensureI32(coord);
    Value offsetI32 = ensureI32(offset);
    if (!coordI32 || !offsetI32)
      return failure();
    logicalCoords.push_back(b.add(coordI32, offsetI32));
  }

  Value elemOffset;
  auto sharedEnc = cast<ttg::SharedEncodingTrait>(memDescTy.getEncoding());
  if (auto paddedEnc = dyn_cast<ttg::PaddedSharedEncodingAttr>(sharedEnc)) {
    SmallVector<unsigned> shape;
    for (int64_t dim : memDescTy.getShape())
      shape.push_back(static_cast<unsigned>(dim));
    auto order = ttg::getOrder(sharedEnc, memDescTy.getShape());
    elemOffset = LLVM::linearize(rewriter, loc, logicalCoords, shape, order);
  } else {
    auto kOffset = StringAttr::get(ctx, "offset");
    auto dimNames = standardOutDimNames(ctx, memDescTy.getRank());
    SmallVector<std::pair<StringAttr, Value>> namedCoords;
    for (auto [dim, coord] : llvm::zip_equal(dimNames, logicalCoords))
      namedCoords.push_back(std::make_pair(dim, coord));

    LinearLayout sharedLayout = ttg::toLinearLayout(memDescTy);
    sharedLayout = sharedLayout.sublayout({kOffset}, dimNames);
    LinearLayout inverse = sharedLayout.invert();

    SmallVector<std::pair<StringAttr, Value>> orderedCoords;
    orderedCoords.reserve(inverse.getNumInDims());
    for (StringAttr inDim : inverse.getInDimNames()) {
      auto it = llvm::find_if(
          namedCoords, [&](const auto &entry) { return entry.first == inDim; });
      if (it == namedCoords.end())
        return failure();
      orderedCoords.push_back(*it);
    }

    auto mapped = applyLinearLayout(loc, rewriter, inverse, orderedCoords);
    auto it = llvm::find_if(
        mapped, [&](const auto &entry) { return entry.first == kOffset; });
    if (it == mapped.end())
      return failure();
    elemOffset = it->second;
  }

  int elemBits = llvmElemTy.getIntOrFloatBitWidth();
  if (elemBits % 8 != 0)
    return failure();
  int elemBytes = elemBits / 8;
  Value byteOffset = elemOffset;
  if (elemBytes > 1)
    byteOffset = b.mul(byteOffset, b.i32_val(elemBytes));
  if (auto paddedEnc = dyn_cast<ttg::PaddedSharedEncodingAttr>(sharedEnc)) {
    Value padding = emitPadding(loc, rewriter, paddedEnc, elemBits, byteOffset,
                                /*offsetInBytes=*/true);
    byteOffset = b.add(byteOffset, padding);
  }
  return byteOffset;
}

struct ExtractTileStoreOpConversion
    : public ConvertOpToLLVMPattern<ExtractTileStoreOp> {
  ExtractTileStoreOpConversion(LLVMTypeConverter &typeConverter,
                               const TargetInfoBase &targetInfo,
                               PatternBenefit benefit)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(targetInfo) {
  }

  LogicalResult
  matchAndRewrite(ExtractTileStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto srcTy = dyn_cast<RankedTensorType>(op.getSrc().getType());
    auto dstTy = dyn_cast<ttg::MemDescType>(op.getDst().getType());
    if (!srcTy || !dstTy)
      return rewriter.notifyMatchFailure(op,
                                         "expected tensor and memdesc types");
    if (!isa<ttg::NvidiaMmaEncodingAttr>(srcTy.getEncoding()))
      return rewriter.notifyMatchFailure(op, "source is not an MMA layout");

    ArrayRef<int64_t> srcShape = srcTy.getShape();
    ArrayRef<int64_t> tileShape = op.getTileShape();
    int rank = srcTy.getRank();
    if (tileShape.size() != static_cast<size_t>(rank))
      return rewriter.notifyMatchFailure(op, "tile rank mismatch");

    Type llvmElemTy = getTypeConverter()->convertType(srcTy.getElementType());
    if (!llvmElemTy)
      return rewriter.notifyMatchFailure(op, "failed to convert element type");
    if (!isa<IntegerType, FloatType>(llvmElemTy))
      return rewriter.notifyMatchFailure(
          op, "expected an integer or float element");
    int elemBits = llvmElemTy.getIntOrFloatBitWidth();
    if (elemBits % 8 != 0)
      return rewriter.notifyMatchFailure(
          op, "element type is not byte addressable");
    int elemBytes = elemBits / 8;

    auto sourceValues = unpackLLElements(loc, adaptor.getSrc(), rewriter);
    auto sourceCoords =
        emitIndices(loc, rewriter, targetInfo, srcTy.getEncoding(), srcTy,
                    /*withCTAOffset=*/false);
    if (sourceValues.size() != sourceCoords.size())
      return rewriter.notifyMatchFailure(op,
                                         "source value/index count mismatch");

    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getDst(),
                                                         llvmElemTy, rewriter);
    auto i1Ty = rewriter.getI1Type();
    auto i8Ty = rewriter.getIntegerType(8);
    auto i32Ty = rewriter.getI32Type();
    auto smemPtrTy = LLVM::LLVMPointerType::get(
        rewriter.getContext(), targetInfo.getSharedAddressSpace());

    // Decode the row-major linear tile index exactly as extract_tile does.
    SmallVector<int64_t> logicalGrid(rank), suffix(rank, 1);
    for (int dim = 0; dim < rank; ++dim)
      logicalGrid[dim] = srcShape[dim] / tileShape[dim];
    for (int dim = rank - 2; dim >= 0; --dim)
      suffix[dim] = suffix[dim + 1] * logicalGrid[dim + 1];

    Value dynamicIndex = adaptor.getIndex();
    auto indexTy = dyn_cast<IntegerType>(dynamicIndex.getType());
    if (!indexTy)
      return rewriter.notifyMatchFailure(op,
                                         "index did not lower to an integer");
    if (indexTy.getWidth() > 32)
      dynamicIndex = rewriter.create<LLVM::TruncOp>(loc, i32Ty, dynamicIndex);
    else if (indexTy.getWidth() < 32)
      dynamicIndex = rewriter.create<LLVM::ZExtOp>(loc, i32Ty, dynamicIndex);

    SmallVector<Value> tileStarts(rank), tileEnds(rank);
    for (int dim = 0; dim < rank; ++dim) {
      Value suffixValue = rewriter.create<LLVM::ConstantOp>(
          loc, i32Ty, rewriter.getI32IntegerAttr(suffix[dim]));
      Value gridValue = rewriter.create<LLVM::ConstantOp>(
          loc, i32Ty, rewriter.getI32IntegerAttr(logicalGrid[dim]));
      Value extentValue = rewriter.create<LLVM::ConstantOp>(
          loc, i32Ty, rewriter.getI32IntegerAttr(tileShape[dim]));
      Value tileCoord =
          rewriter.create<LLVM::UDivOp>(loc, i32Ty, dynamicIndex, suffixValue);
      tileCoord =
          rewriter.create<LLVM::URemOp>(loc, i32Ty, tileCoord, gridValue);
      tileStarts[dim] =
          rewriter.create<LLVM::MulOp>(loc, i32Ty, tileCoord, extentValue);
      tileEnds[dim] = rewriter.create<LLVM::AddOp>(loc, i32Ty, tileStarts[dim],
                                                   extentValue);
    }

    // Every source owner writes its selected values straight to the final
    // memdesc.  There is no destination register layout and no relay readback.
    for (auto [sourceValue, coordinates] :
         llvm::zip_equal(sourceValues, sourceCoords)) {
      if (coordinates.size() != static_cast<size_t>(rank))
        return rewriter.notifyMatchFailure(op,
                                           "source coordinate rank mismatch");

      Value inTile = rewriter.create<LLVM::ConstantOp>(
          loc, i1Ty, rewriter.getIntegerAttr(i1Ty, 1));
      SmallVector<Value> tileCoords;
      tileCoords.reserve(rank);
      for (int dim = 0; dim < rank; ++dim) {
        Value ge = rewriter.create<LLVM::ICmpOp>(
            loc, LLVM::ICmpPredicate::uge, coordinates[dim], tileStarts[dim]);
        Value lt = rewriter.create<LLVM::ICmpOp>(
            loc, LLVM::ICmpPredicate::ult, coordinates[dim], tileEnds[dim]);
        inTile = rewriter.create<LLVM::AndOp>(
            loc, inTile, rewriter.create<LLVM::AndOp>(loc, ge, lt));
        tileCoords.push_back(rewriter.create<LLVM::SubOp>(
            loc, i32Ty, coordinates[dim], tileStarts[dim]));
      }

      FailureOr<Value> byteOffset = computeSharedByteOffset(
          loc, tileCoords, dstTy, smemObj, llvmElemTy, rewriter);
      if (failed(byteOffset))
        return rewriter.notifyMatchFailure(op,
                                           "failed to map destination layout");

      Block *current = rewriter.getInsertionBlock();
      Block *storeBlock =
          rewriter.splitBlock(current, rewriter.getInsertionPoint());
      Block *continuation =
          rewriter.splitBlock(storeBlock, storeBlock->begin());

      rewriter.setInsertionPointToEnd(current);
      rewriter.create<LLVM::CondBrOp>(loc, inTile, storeBlock, continuation);

      rewriter.setInsertionPointToStart(storeBlock);
      TritonLLVMOpBuilder b(loc, rewriter);
      Value base = b.bitcast(smemObj.getBase(), smemPtrTy);
      Value pointer = b.gep(smemPtrTy, i8Ty, base, *byteOffset,
                            LLVM::GEPNoWrapFlags::inbounds);
      rewriter.create<LLVM::StoreOp>(loc, sourceValue, pointer, elemBytes);
      rewriter.create<LLVM::BrOp>(loc, continuation);
      rewriter.setInsertionPointToStart(continuation);
    }

    rewriter.eraseOp(op);
    return success();
  }

private:
  const TargetInfoBase &targetInfo;
};

inline FailureOr<SmallVector<Value>>
selectTileValues(ExtractTileStoreOp op, ExtractTileStoreOp::Adaptor adaptor,
                 const ExtractTileRegisterPlan &plan,
                 ConversionPatternRewriter &rewriter) {
  Location loc = op.getLoc();
  auto srcTy = cast<RankedTensorType>(op.getSrc().getType());
  auto values = unpackLLElements(loc, adaptor.getSrc(), rewriter);
  auto kReg = StringAttr::get(op.getContext(), "register");
  if (values.size() != unsigned(ttg::toLinearLayout(srcTy).getInDimSize(kReg)))
    return failure();

  SmallVector<Value> tileValues;
  tileValues.reserve(plan.sourceRegs.front().size());
  for (unsigned reg : plan.sourceRegs.front())
    tileValues.push_back(values[reg]);

  if (plan.sourceRegs.size() == 1)
    return tileValues;

  Value dynamicIndex = adaptor.getIndex();
  auto indexTy = dyn_cast<IntegerType>(dynamicIndex.getType());
  if (!indexTy)
    return failure();
  auto i32Ty = rewriter.getI32Type();
  if (indexTy.getWidth() > 32)
    dynamicIndex = rewriter.create<LLVM::TruncOp>(loc, i32Ty, dynamicIndex);
  else if (indexTy.getWidth() < 32)
    dynamicIndex = rewriter.create<LLVM::ZExtOp>(loc, i32Ty, dynamicIndex);

  TritonLLVMOpBuilder b(loc, rewriter);
  dynamicIndex = b.urem(dynamicIndex, b.i32_val(plan.sourceRegs.size()));
  for (unsigned tile = 1; tile < plan.sourceRegs.size(); ++tile) {
    Value take = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq,
                                               dynamicIndex, b.i32_val(tile));
    for (unsigned reg = 0; reg < tileValues.size(); ++reg)
      tileValues[reg] = rewriter.create<LLVM::SelectOp>(
          loc, take, values[plan.sourceRegs[tile][reg]], tileValues[reg]);
  }
  return tileValues;
}

inline LogicalResult lowerExtractTileStoreByTryingLdStMatrix(
    ExtractTileStoreOp op, ExtractTileStoreOp::Adaptor adaptor,
    const ExtractTileRegisterPlan &plan, const LLVMTypeConverter *typeConverter,
    const mlir::triton::NVIDIA::TargetInfo &targetInfo,
    ConversionPatternRewriter &rewriter) {
  Location loc = op.getLoc();
  auto srcTy = cast<RankedTensorType>(op.getSrc().getType());
  auto dstTy = cast<ttg::MemDescType>(op.getDst().getType());
  Type llvmElemTy = typeConverter->convertType(srcTy.getElementType());
  if (!llvmElemTy)
    return failure();

  rewriter.setInsertionPoint(op);
  Operation *beforeAllAttempts = op->getPrevNode();
  auto rollbackTo = [&](Operation *before) {
    while (op->getPrevNode() != before)
      rewriter.eraseOp(op->getPrevNode());
    rewriter.setInsertionPoint(op);
  };

  // Build index-dependent selection once.  Each lowerLdStMatrix attempt gets
  // a fresh copy because it is allowed to permute the vals vector in place.
  auto maybeTileValues = selectTileValues(op, adaptor, plan, rewriter);
  if (failed(maybeTileValues)) {
    rollbackTo(beforeAllAttempts);
    return failure();
  }
  SmallVector<Value> selectedValues = std::move(*maybeTileValues);

  auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getDst(),
                                                       llvmElemTy, rewriter);
  Value affineOffset = smemObj.getShmemOffset(loc, rewriter, dstTy);
  uint64_t maskSpan = SharedMemoryObject::getMaskSpanOffsets(dstTy);
  Operation *beforeMatrixAttempt = op->getPrevNode();

  for (bool transpose : {false, true}) {
    SmallVector<Value> attemptValues = selectedValues;
    if (succeeded(LLVM::NVIDIA::lowerLdStMatrix(
            loc, plan.storeLayout, transpose, attemptValues, smemObj.getBase(),
            affineOffset, maskSpan, llvmElemTy, rewriter, targetInfo))) {
      rewriter.eraseOp(op);
      return success();
    }

    // lowerLdStMatrix may have emitted IR before discovering a late failure.
    // Remove only the current attempt; selectedValues/smemObj stay valid.
    rollbackTo(beforeMatrixAttempt);
  }

  // Restore the untouched ExtractTileStoreOp so the lower-benefit scalar
  // ExtractTileStoreOpConversion can match it.
  rollbackTo(beforeAllAttempts);
  return failure();
}

struct ExtractTileStoreMatrixConversionNoPreflight
    : ConvertOpToLLVMPattern<ExtractTileStoreOp> {
  ExtractTileStoreMatrixConversionNoPreflight(
      LLVMTypeConverter &converter,
      const mlir::triton::NVIDIA::TargetInfo &info, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(info) {}

  LogicalResult
  matchAndRewrite(ExtractTileStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto plan = buildExtractTileRegisterPlan(op);
    if (failed(plan))
      return failure();
    return lowerExtractTileStoreByTryingLdStMatrix(
        op, adaptor, *plan, getTypeConverter(), targetInfo, rewriter);
  }

  const mlir::triton::NVIDIA::TargetInfo &targetInfo;
};

} // namespace mlir::triton::tle::detail::nvidia_lowering

namespace mlir::triton::NVIDIA {

inline void populateExtractTileStoreOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const TargetInfo &targetInfo,
    RewritePatternSet &patterns, PatternBenefit benefit) {
  using namespace mlir::triton::tle::detail::nvidia_lowering;
  patterns.add<ExtractTileStoreMatrixConversionNoPreflight>(
      typeConverter, targetInfo, benefit.getBenefit() + 1);
  patterns.add<ExtractTileStoreOpConversion>(typeConverter, targetInfo,
                                             benefit.getBenefit());
}

} // namespace mlir::triton::NVIDIA

#endif // TRITON_TLE_FUSE_EXTRACT_TILE_STORE_NVIDIA_LOWERING_H
