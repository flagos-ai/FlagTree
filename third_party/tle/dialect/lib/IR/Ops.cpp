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

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "tle/dialect/include/IR/ExactSMEM.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallSet.h"
#include <cctype>
#include <limits>
#include <optional>

#include "tle/dialect/include/IR/NamedBarrierIds.h"
#include "tle/dialect/include/IR/VerifyUtils.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"

namespace mlir::triton::tle {

namespace {
// Triton shared-memory pointers map to LLVM address space 3 (NVVM shared).
constexpr int kSharedMemoryAddressSpace = 3;
// Cluster-shared pointers map to LLVM address space 7 (NVVM shared::cluster).
constexpr int kClusterSharedMemoryAddressSpace = 7;
} // namespace

// ============================================================================
// ExtractTileOp Builder
// ============================================================================
void ExtractTileOp::build(OpBuilder &builder, OperationState &state, Value src,
                          Value index, ArrayRef<int64_t> tileShape) {
  auto srcType = cast<RankedTensorType>(src.getType());
  auto resultType = RankedTensorType::get(tileShape, srcType.getElementType(),
                                          srcType.getEncoding());
  state.addOperands(src);
  state.addOperands(index);
  state.addAttribute("tile_shape", builder.getDenseI64ArrayAttr(tileShape));
  state.addTypes(resultType);
}

std::optional<int64_t> getStaticExtractTileIndex(ExtractTileOp op) {
  auto indexConstOp = op.getIndex().getDefiningOp<arith::ConstantOp>();
  if (!indexConstOp)
    return std::nullopt;
  return cast<IntegerAttr>(indexConstOp.getValue()).getInt();
}

bool isExtractTileCTAAligned(ExtractTileOp op, int64_t linearIndex) {
  auto srcTy = dyn_cast<RankedTensorType>(op.getSrc().getType());
  if (!srcTy)
    return false;
  auto blocked =
      dyn_cast_or_null<triton::gpu::BlockedEncodingAttr>(srcTy.getEncoding());
  auto tileShapeAttr = op->getAttrOfType<DenseI64ArrayAttr>("tile_shape");
  if (!blocked || !tileShapeAttr)
    return false;

  auto srcShape = srcTy.getShape();
  auto tileShape = tileShapeAttr.asArrayRef();
  if (srcShape.size() != tileShape.size())
    return false;

  auto sizePerThread = blocked.getSizePerThread();
  auto threadsPerWarp = blocked.getThreadsPerWarp();
  auto warpsPerCTA = blocked.getWarpsPerCTA();
  SmallVector<int64_t> logicalGrid(srcShape.size());
  SmallVector<int64_t> tileCoords(srcShape.size());
  for (size_t i = 0; i < srcShape.size(); ++i) {
    if (tileShape[i] <= 0 || srcShape[i] % tileShape[i] != 0)
      return false;
    logicalGrid[i] = srcShape[i] / tileShape[i];
  }

  int64_t remain = linearIndex;
  for (int i = static_cast<int>(srcShape.size()) - 1; i >= 0; --i) {
    tileCoords[i] = remain % logicalGrid[i];
    remain /= logicalGrid[i];
  }
  if (remain != 0 || linearIndex < 0)
    return false;

  for (size_t i = 0; i < srcShape.size(); ++i) {
    int64_t ctaTile = static_cast<int64_t>(sizePerThread[i]) *
                      static_cast<int64_t>(threadsPerWarp[i]) *
                      static_cast<int64_t>(warpsPerCTA[i]);
    int64_t offset = tileCoords[i] * tileShape[i];
    if (ctaTile <= 0 || tileShape[i] % ctaTile != 0 || offset % ctaTile != 0)
      return false;
  }
  return true;
}

// ============================================================================
// ExtractTileOp Verification
//
// For dynamic index (index operand is not arith.constant):
//   - Only check constraints that are known at compile time: tile_shape
//   positivity, divisibility, element type, rank match
//   - Skip out-of-bounds and CTA tile alignment checks (only known at runtime)
//
// For static index: perform full checks (same as original implementation)
// ============================================================================
LogicalResult ExtractTileOp::verify() {
  auto srcTy = cast<RankedTensorType>(getSrc().getType());
  auto dstTy = cast<RankedTensorType>(getResult().getType());
  auto srcShape = srcTy.getShape();
  auto dstShape = dstTy.getShape();

  // ---- Get tile_shape attribute ----
  auto tileShapeRawAttr = getOperation()->getAttr("tile_shape");
  SmallVector<int64_t> tileShape;
  if (auto denseArray64 =
          mlir::dyn_cast<mlir::DenseI64ArrayAttr>(tileShapeRawAttr)) {
    for (auto v : denseArray64.asArrayRef())
      tileShape.push_back(v);
  }

  // ---- Basic checks required for both static and dynamic index ----

  // Check 1: element types must match
  if (srcTy.getElementType() != dstTy.getElementType())
    return emitError("result element type must match source element type");

  // Check 2: rank must match
  if (srcTy.getRank() != dstTy.getRank())
    return emitError("result rank must equal source rank");

  // Check 3: tile_shape rank must match source rank
  if (tileShape.size() != srcShape.size())
    return emitOpError("tile_shape rank must match source rank");

  // Check 4: tile_shape must be positive in each dimension, divisible, and dst
  // shape must equal tile_shape
  for (size_t i = 0; i < srcShape.size(); ++i) {
    if (tileShape[i] <= 0)
      return emitOpError("tile_shape must be positive at dimension ") << i;
    if (srcShape[i] % tileShape[i] != 0)
      return emitOpError(
                 "source shape must be divisible by tile_shape at dimension ")
             << i << " (source=" << srcShape[i] << ", tile=" << tileShape[i]
             << ")";
    if (dstShape[i] != tileShape[i])
      return emitOpError("result shape must equal tile_shape at dimension ")
             << i;
  }

  // ---- Determine if index is a static constant ----
  // getDefiningOp<arith::ConstantOp>() returns nullptr for dynamic Value
  auto indexConstOp =
      getOperation()->getOperand(1).getDefiningOp<arith::ConstantOp>();

  if (!indexConstOp) {
    // Dynamic index: skip out-of-bounds and offset alignment checks, handled at
    // lowering stage
    return success();
  }

  // ---- Full checks for static index ----
  int64_t index =
      mlir::cast<mlir::IntegerAttr>(indexConstOp.getValue()).getInt();

  // Compute logical grid shape
  SmallVector<int64_t> logicalGridShape(srcShape.size(), 0);
  int64_t totalTiles = 1;
  for (size_t i = 0; i < srcShape.size(); ++i) {
    logicalGridShape[i] = srcShape[i] / tileShape[i];
    totalTiles *= logicalGridShape[i];
  }

  // Out-of-bounds check
  if (index < 0 || index >= totalTiles)
    return emitOpError("index out of bounds for tile grid: index=")
           << index << ", total_tiles=" << totalTiles;

  // Delinearize to per-dimension tile indices (row-major order)
  SmallVector<int64_t> tileIndices(srcShape.size(), 0);
  int64_t remain = index;
  for (int i = static_cast<int>(srcShape.size()) - 1; i >= 0; --i) {
    tileIndices[i] = remain % logicalGridShape[i];
    remain /= logicalGridShape[i];
  }

  // tile indices -> coordinate-level offsets
  SmallVector<int64_t> offsets(srcShape.size(), 0);
  for (size_t i = 0; i < srcShape.size(); ++i)
    offsets[i] = tileIndices[i] * tileShape[i];

  // Boundary check
  if (offsets.size() != static_cast<size_t>(srcTy.getRank()))
    return emitError("offsets size must match tensor rank");

  for (size_t i = 0; i < srcShape.size(); ++i) {
    if (dstShape[i] > srcShape[i])
      return emitOpError(
                 "result shape cannot exceed source shape at dimension ")
             << i;
    if (offsets[i] + dstShape[i] > srcShape[i])
      return emitOpError("invalid offset at dimension ")
             << i << ": offset(" << offsets[i] << ") + shape(" << dstShape[i]
             << ") > source(" << srcShape[i] << ")";
    if (offsets[i] < 0)
      return emitOpError("offset must be non-negative at dimension ") << i;
  }

  auto encoding = srcTy.getEncoding();
  if (!encoding)
    return success();
  return success();
}

LogicalResult MemDescWGMMAViewOp::verify() {
  auto srcType = getSrc().getType();
  auto resultType = getType();
  auto order = getOrder();

  if (srcType.getRank() != 2 || resultType.getRank() != 2)
    return emitOpError("expects rank-2 source and result memdesc types");
  if (order.size() != static_cast<size_t>(srcType.getRank()))
    return emitOpError("expects order rank to match source rank");
  llvm::SmallBitVector seen(order.size());
  for (int32_t dim : order) {
    if (dim < 0 || dim >= static_cast<int32_t>(order.size()) || seen[dim])
      return emitOpError("expects order to be a permutation");
    seen.set(dim);
  }
  if (srcType.getElementType() != resultType.getElementType())
    return emitOpError("expects source and result element types to match");
  if (srcType.getMemorySpace() != resultType.getMemorySpace())
    return emitOpError("expects source and result memory spaces to match");
  if (!isa<triton::gpu::SharedMemorySpaceAttr>(srcType.getMemorySpace()))
    return emitOpError("expects shared memory descriptors");
  if (mlir::product(srcType.getShape()) != mlir::product(resultType.getShape()))
    return emitOpError("expects source and result to cover the same number of "
                       "elements");
  if (!isa<triton::gpu::NVMMASharedEncodingAttr,
           triton::gpu::SharedLinearEncodingAttr>(resultType.getEncoding()))
    return emitOpError("expects result to use a WGMMA-compatible shared "
                       "encoding");
  return success();
}

static std::optional<int64_t>
getStaticMemDescByteSize(triton::gpu::MemDescType type) {
  int64_t numElements = 1;
  for (int64_t dim : type.getShape()) {
    if (ShapedType::isDynamic(dim) || dim < 0)
      return std::nullopt;
    if (dim != 0 && numElements > std::numeric_limits<int64_t>::max() / dim)
      return std::nullopt;
    numElements *= dim;
  }

  int64_t elementBits = type.getElementTypeBitWidth();
  int64_t elementBytes = (elementBits + 7) / 8;
  if (elementBytes <= 0)
    return std::nullopt;
  if (numElements > std::numeric_limits<int64_t>::max() / elementBytes)
    return std::nullopt;
  return numElements * elementBytes;
}

LogicalResult MemDescAliasOp::verify() {
  auto srcType = getSrc().getType();
  auto resultType = getType();
  int64_t offsetBytes = getOffsetBytesAttr().getInt();

  if (srcType.getMemorySpace() != resultType.getMemorySpace())
    return emitOpError("expects source and result memory spaces to match");
  if (!isa<triton::gpu::SharedMemorySpaceAttr>(srcType.getMemorySpace()))
    return emitOpError("expects shared memory descriptors");
  if (resultType.getMutableMemory() && !srcType.getMutableMemory())
    return emitOpError(
        "cannot create a mutable alias from an immutable source");
  if (offsetBytes < 0)
    return emitOpError("expects non-negative offset_bytes");
  if (offsetBytes > std::numeric_limits<int32_t>::max())
    return emitOpError("expects offset_bytes to fit in i32 for shared memory "
                       "lowering");

  int64_t resultElementBytes = (resultType.getElementTypeBitWidth() + 7) / 8;
  if (resultElementBytes <= 0)
    return emitOpError("expects byte-addressable result element type");
  if (offsetBytes % resultElementBytes != 0)
    return emitOpError("expects offset_bytes to be aligned to the result "
                       "element byte width");

  std::optional<int64_t> srcBytes = getStaticMemDescByteSize(srcType);
  std::optional<int64_t> resultBytes = getStaticMemDescByteSize(resultType);
  if (!srcBytes || !resultBytes)
    return emitOpError("expects static source and result memdesc byte sizes");
  if (*resultBytes > *srcBytes || offsetBytes > *srcBytes - *resultBytes)
    return emitOpError("result byte range must fit within the source view");

  return success();
}

LogicalResult WGMMASharedOperandFenceOp::verify() {
  if (getDeps().empty())
    return emitOpError("expects at least one shared-memory operand");

  for (Value dep : getDeps()) {
    auto type = cast<triton::gpu::MemDescType>(dep.getType());
    if (!isa<triton::gpu::SharedMemorySpaceAttr>(type.getMemorySpace()))
      return emitOpError("expects only shared-memory operands");
  }
  return success();
}

LogicalResult WGMMAOp::verify() {
  auto aType = cast<triton::gpu::TensorOrMemDesc>(getA().getType());
  auto bType = cast<triton::gpu::MemDescType>(getB().getType());
  auto cType = cast<RankedTensorType>(getC().getType());

  if (aType.getRank() != 2 || bType.getRank() != 2 || cType.getRank() != 2)
    return emitOpError("expects rank-2 A, B, and accumulator operands");
  if (!isa<triton::gpu::SharedMemorySpaceAttr>(bType.getMemorySpace()))
    return emitOpError("expects shared-memory B descriptor");
  if (auto aMemDescType =
          dyn_cast<triton::gpu::MemDescType>(getA().getType())) {
    if (!isa<triton::gpu::SharedMemorySpaceAttr>(aMemDescType.getMemorySpace()))
      return emitOpError("expects shared-memory A descriptor");
  }

  ArrayRef<int64_t> aShape = aType.getShape();
  ArrayRef<int64_t> bShape = bType.getShape();
  ArrayRef<int64_t> cShape = cType.getShape();
  if (aShape[1] != bShape[0])
    return emitOpError("expects A and B K dimensions to match");
  if (cShape[0] != aShape[0] || cShape[1] != bShape[1])
    return emitOpError("expects accumulator shape to be MxN from A and B");

  IntegerAttr activeN = getActiveNAttr();
  IntegerAttr activeK = getActiveKAttr();
  ExactSMEMStage tiledBStage = getExactSMEMStage(getB());
  ExactSMEMStage tiledAStage;
  if (isa<triton::gpu::MemDescType>(getA().getType()))
    tiledAStage = getExactSMEMStage(getA());

  // Keep the original verifier contract for ordinary WGMMA.  The stricter
  // type table and bounded-domain checks below are only for logical-domain
  // lowering, which is identified by an active extent or a tiled SMEM stage.
  if (!activeN && !activeK && !tiledBStage && !tiledAStage) {
    auto dType = cast<RankedTensorType>(getD().getType());
    if (dType.getShape() != cShape)
      return emitOpError("expects result shape to match accumulator shape");
    if (aShape[0] < 64 || aShape[0] % 64 != 0)
      return emitOpError("expects M dimension to be divisible by 64");
    if (bShape[1] < 8 || bShape[1] % 8 != 0)
      return emitOpError("expects N dimension to be divisible by 8");
    if (aShape[1] < 16)
      return emitOpError("expects K dimension to be at least 16");
    return success();
  }

  Type aElemType = aType.getElementType();
  Type bElemType = bType.getElementType();
  std::optional<int64_t> instructionK = getWGMMAInstructionK(aElemType);
  if (!instructionK || !isSupportedWGMMATypeCombination(aElemType, bElemType,
                                                        cType.getElementType(),
                                                        getInputPrecision()))
    return emitOpError(
        "has an unsupported Hopper WGMMA operand, accumulator, or input "
        "precision combination");

  if (aShape[0] < 64 || aShape[0] % 64 != 0)
    return emitOpError("expects M dimension to be divisible by 64");
  if (bShape[1] < 8 || bShape[1] % 8 != 0)
    return emitOpError("expects N dimension to be divisible by 8");
  if (aShape[1] < *instructionK)
    return emitOpError("expects K dimension to contain at least one WGMMA "
                       "instruction for its operand type");

  if (tiledAStage)
    return emitOpError(
        "does not permit a tiled SMEM stage as the WGMMA A operand");
  if (tiledBStage && !tiledBStage.viewTransposed &&
      !supportsWGMMAOperandTranspose(bElemType))
    return emitOpError(
        "TF32, FP8, and int8 tiled B require a transposed logical view so "
        "WGMMA consumes a column-major descriptor without PTX transpose "
        "operands");
  if (!activeN && !activeK) {
    if (tiledBStage &&
        (tiledBStage.getLogicalK() != tiledBStage.getCarrierK() ||
         tiledBStage.getLogicalN() != tiledBStage.getCarrierN()))
      return emitOpError(
          "fragmented tiled SMEM stage requires active_n or active_k");
    return success();
  }
  if (activeN && activeK)
    return emitOpError("active_n and active_k cannot be specified together");
  SmallVector<int64_t> cShapePerCTA = cType.getEncoding()
                                          ? triton::gpu::getShapePerCTA(cType)
                                          : SmallVector<int64_t>(cShape);
  if (activeN && !tiledBStage && activeN.getInt() == cShapePerCTA[1])
    return success();
  if (activeK && !tiledBStage && activeK.getInt() == aShape[1])
    return success();

  // The operand/accumulator combination was checked above. Active extents
  // additionally require one 32-bit accumulator element per register.
  if (cType.getElementTypeBitWidth() != 32)
    return emitOpError(
        "active extents require a supported Hopper WGMMA type combination "
        "with a 32-bit accumulator");
  if (aShape[0] != 64)
    return emitOpError("active extents currently require physical M=64");

  if (activeN) {
    int64_t activeNValue = activeN.getInt();
    if (activeNValue <= 0 || activeNValue % 8 != 0)
      return emitOpError("active_n must be a positive multiple of 8");
    if (activeNValue > bShape[1])
      return emitOpError("active_n exceeds the physical N carrier");
    int64_t maxInstructionN = aElemType.isInteger(8) ? 224 : 256;
    if (bShape[1] > maxInstructionN)
      return emitOpError(
          "active_n physical N carrier exceeds the WGMMA type limit");
    if (getOperation()->hasAttr("tle.wgmma_accumulator_chain_c"))
      return emitOpError(
          "active_n does not support tle.wgmma_accumulator_chain_c");
    if (tiledBStage) {
      if (activeNValue != tiledBStage.getLogicalN())
        return emitOpError(
            "active_n must equal the tiled stage logical N extent");
      if (tiledBStage.getLogicalK() != tiledBStage.getCarrierK() ||
          bShape[0] != tiledBStage.getCarrierK() ||
          bShape[1] != tiledBStage.getCarrierN())
        return emitOpError(
            "active_n carrier shape does not match the tiled stage");
      if (tiledBStage.getStorageTileN() % 8 != 0)
        return emitOpError(
            "active_n storage tile must select complete WGMMA N8 groups");
    }
  }

  if (activeK) {
    int64_t activeKValue = activeK.getInt();
    if (activeKValue <= 0 || activeKValue % *instructionK != 0)
      return emitOpError(
          "active_k must be a positive multiple of the operand type's "
          "WGMMA instruction K");
    if (activeKValue > aShape[1])
      return emitOpError("active_k exceeds the physical K carrier");
    if (aShape[1] % *instructionK != 0)
      return emitOpError(
          "active_k requires physical K divisible by the WGMMA instruction "
          "K");
    int64_t physicalSplits = aShape[1] / *instructionK;
    if ((physicalSplits & (physicalSplits - 1)) != 0)
      return emitOpError(
          "active_k physical carrier must contain a power-of-two number of "
          "WGMMA K instructions");
    if (tiledBStage) {
      if (activeKValue != tiledBStage.getLogicalK())
        return emitOpError(
            "active_k must equal the tiled stage logical K extent");
      if (tiledBStage.getLogicalN() != tiledBStage.getCarrierN() ||
          bShape[0] != tiledBStage.getCarrierK() ||
          bShape[1] != tiledBStage.getCarrierN())
        return emitOpError(
            "active_k carrier shape does not match the tiled stage");
      if (tiledBStage.getStorageTileK() % *instructionK != 0)
        return emitOpError("active_k storage tile must select complete WGMMA K "
                           "instructions");
    }
  }
  return success();
}

LogicalResult WGMMAWaitOp::verify() {
  auto pendings = getOperation()->getAttrOfType<IntegerAttr>("pendings");
  if (pendings.getInt() < 0)
    return emitOpError("expects non-negative pendings");
  return success();
}

static LogicalResult
verifyBarrierMemDesc(Operation *op, triton::gpu::MemDescType type, bool array) {
  if (!type.getElementType().isInteger(64))
    return op->emitOpError("expects i64 barrier storage");
  if (!isa<triton::gpu::SharedMemorySpaceAttr>(type.getMemorySpace()))
    return op->emitOpError("expects shared-memory barrier storage");
  if (!type.getMutableMemory())
    return op->emitOpError("expects mutable barrier storage");

  ArrayRef<int64_t> shape = type.getShape();
  if (array) {
    if (shape.size() != 2 || shape[0] <= 0 || shape[1] != 1)
      return op->emitOpError("expects barrier array type shaped Nx1xi64");
  } else {
    if (shape != ArrayRef<int64_t>({1}))
      return op->emitOpError("expects barrier slot type shaped 1xi64");
  }
  return success();
}

static LogicalResult verifyBarrierBackend(Operation *op, StringRef backend,
                                          bool hasPhase, int64_t namedId,
                                          int64_t namedNumThreads) {
  if (backend == "mbarrier") {
    if (!hasPhase)
      return op->emitOpError("mbarrier backend requires phase");
    return success();
  }
  if (backend != "named")
    return op->emitOpError("backend must be 'mbarrier' or 'named'");
  if (hasPhase)
    return op->emitOpError("named barrier backend does not accept phase");
  bool isPhysicalNamedId = namedId >= 1 && namedId <= 15;
  bool isVirtualNamedId = namedId >= kFirstVirtualNamedBarrierId;
  if (!isPhysicalNamedId && !isVirtualNamedId)
    return op->emitOpError("named barrier id must be a physical id in range "
                           "[1, 15] or a TLE virtual id >= ")
           << kFirstVirtualNamedBarrierId;
  if (namedNumThreads <= 0)
    return op->emitOpError("named barrier thread count must be positive");
  return success();
}

LogicalResult BarrierAllocOp::verify() {
  if (failed(verifyBarrierMemDesc(getOperation(), getResult().getType(),
                                  /*array=*/true)))
    return failure();
  auto resultTy = getResult().getType();
  if (getNumBarriers() <= 0)
    return emitOpError("num_barriers must be positive");
  if (getArriveCount() <= 0)
    return emitOpError("arrive_count must be positive");
  if (getInitPolarity() != 0 && getInitPolarity() != 1)
    return emitOpError("init_polarity must be 0 or 1");
  if (getNumBarriers() != resultTy.getShape()[0])
    return emitOpError("num_barriers must match result leading dimension");
  if (auto expectBytes =
          getOperation()->getAttrOfType<IntegerAttr>("expect_bytes")) {
    if (expectBytes.getInt() <= 0)
      return emitOpError("expect_bytes must be positive when present");
  }
  return success();
}

LogicalResult BarrierWaitOp::verify() {
  if (failed(verifyBarrierMemDesc(getOperation(), getBarrier().getType(),
                                  /*array=*/false)))
    return failure();
  StringRef backend =
      getOperation()->getAttrOfType<StringAttr>("backend").getValue();
  return verifyBarrierBackend(getOperation(), backend, bool(getPhase()),
                              getNamedId(), getNamedNumThreads());
}

LogicalResult BarrierArriveOp::verify() {
  if (failed(verifyBarrierMemDesc(getOperation(), getBarrier().getType(),
                                  /*array=*/false)))
    return failure();
  if (getArriveCount() <= 0)
    return emitOpError("arrive_count must be positive");
  StringRef backend =
      getOperation()->getAttrOfType<StringAttr>("backend").getValue();
  if (backend == "named" && getArriveCount() != 1)
    return emitOpError("named barrier arrive requires arrive_count = 1");
  return verifyBarrierBackend(getOperation(), backend, bool(getPhase()),
                              getNamedId(), getNamedNumThreads());
}

static bool isAsciiIdentStart(char c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

static bool isAsciiIdentChar(char c) {
  return isAsciiIdentStart(c) || (c >= '0' && c <= '9') || c == '_';
}

static bool isValidPublicPipeName(StringRef name) {
  if (name.empty() || name == "fields" || name == "readers" ||
      name.starts_with("_") || !isAsciiIdentStart(name.front()))
    return false;
  return llvm::all_of(name.drop_front(), isAsciiIdentChar);
}

static LogicalResult verifyPipeNameArray(Operation *op, ArrayAttr namesAttr,
                                         StringRef attrName, bool allowEmpty) {
  if (!allowEmpty && namesAttr.empty())
    return op->emitOpError("expects ")
           << attrName << " to contain at least one name";

  llvm::SmallSet<StringRef, 8> seenNames;
  for (Attribute attr : namesAttr) {
    auto nameAttr = dyn_cast<StringAttr>(attr);
    if (!nameAttr)
      return op->emitOpError("expects ")
             << attrName << " to contain only strings";
    StringRef name = nameAttr.getValue();
    if (!isValidPublicPipeName(name))
      return op->emitOpError("expects valid public pipe ")
             << attrName << " names";
    if (!seenNames.insert(name).second)
      return op->emitOpError("expects unique pipe ") << attrName << " names";
  }

  return success();
}

static LogicalResult verifyPipeAttrs(Operation *op, OperandRange fields) {
  auto capacityAttr = op->getAttrOfType<IntegerAttr>("capacity");
  if (!capacityAttr)
    return op->emitOpError("requires capacity attribute");
  int64_t capacity = capacityAttr.getInt();
  if (capacity <= 0)
    return op->emitOpError("requires positive capacity");

  auto scopeAttr = op->getAttrOfType<StringAttr>("scope");
  if (!scopeAttr)
    return op->emitOpError("requires scope attribute");
  if (scopeAttr.getValue() != "cta" && scopeAttr.getValue() != "cluster")
    return op->emitOpError("MVP supports only scope 'cta' or 'cluster'");

  auto fieldNamesAttr = op->getAttrOfType<ArrayAttr>("field_names");
  if (!fieldNamesAttr)
    return op->emitOpError("requires field_names attribute");
  if (fieldNamesAttr.size() != fields.size())
    return op->emitOpError("expects field_names size to match field operands");

  // Fieldless pipes carry control only, with either a cyclic or one-shot
  // protocol. Instance identity is independent of payload fields.
  if (failed(verifyPipeNameArray(op, fieldNamesAttr, "field", true)))
    return failure();

  if (auto readersAttr = op->getAttrOfType<ArrayAttr>("readers")) {
    if (failed(verifyPipeNameArray(op, readersAttr, "reader", false)))
      return failure();
  }

  if (auto readerNameAttr = op->getAttrOfType<StringAttr>("reader_name")) {
    if (!isValidPublicPipeName(readerNameAttr.getValue()))
      return op->emitOpError("expects valid public pipe reader_name");
  }

  llvm::SmallBitVector tiledFields(fields.size());
  if (auto tiledAttr =
          op->getAttrOfType<DenseI32ArrayAttr>("tiled_smem_fields")) {
    for (int32_t fieldIndex : tiledAttr.asArrayRef()) {
      if (fieldIndex < 0 || fieldIndex >= static_cast<int32_t>(fields.size()))
        return op->emitOpError(
            "tiled_smem_fields index is outside the field operand range");
      if (tiledFields.test(fieldIndex))
        return op->emitOpError("tiled_smem_fields indices must be unique");
      tiledFields.set(fieldIndex);
    }
    if (tiledFields.none())
      return op->emitOpError(
          "tiled_smem_fields must not be empty when present");
  }

  for (auto [fieldIndex, field] : llvm::enumerate(fields)) {
    if (tiledFields.test(fieldIndex)) {
      ExactSMEMRoot root = getExactSMEMRoot(field);
      if (failed(verifyExactSMEMRoot(op, root)))
        return failure();
      if (root.capacity != capacity)
        return op->emitOpError(
            "expects exact-SMEM field capacity to match pipe capacity");
      continue;
    }
    auto type = cast<triton::gpu::MemDescType>(field.getType());
    if (!isa<triton::gpu::SharedMemorySpaceAttr>(type.getMemorySpace()))
      return op->emitOpError("expects only shared-memory pipe fields");
    if (type.getRank() < 2)
      return op->emitOpError("expects pipe fields to have rank >= 2");
    if (type.getShape()[0] != capacity)
      return op->emitOpError("expects field leading dimension to equal "
                             "pipe capacity");
  }
  return success();
}

static LogicalResult verifyPipeStagePhase(Operation *op, Value stage,
                                          Value phase) {
  if (!stage.getType().isInteger(32))
    return op->emitOpError("expects stage to be i32");
  if (!phase.getType().isInteger(1))
    return op->emitOpError("expects phase to be i1");
  return success();
}

static LogicalResult verifyPipeStage(Operation *op, Value stage) {
  if (!stage.getType().isInteger(32))
    return op->emitOpError("expects stage to be i32");
  return success();
}

LogicalResult PipeCreateOp::verify() {
  return verifyPipeAttrs(getOperation(), getFields());
}

LogicalResult PipeCallBeginOp::verify() {
  if (getArguments().size() != getAliases().size())
    return emitOpError("expects one alias result for every call argument");
  for (auto [index, argument, alias] :
       llvm::enumerate(getArguments(), getAliases())) {
    if (argument.getType() != alias.getType())
      return emitOpError("expects call argument and alias result ")
             << index << " to have the same type";
  }
  return success();
}

LogicalResult PipeCallReturnOp::verify() {
  if (getValues().size() != getAliases().size())
    return emitOpError("expects one alias result for every returned value");
  for (auto [value, alias] : llvm::zip(getValues(), getAliases()))
    if (value.getType() != alias.getType())
      return emitOpError(
          "expects returned value and alias to have the same type");
  return success();
}

LogicalResult PipeWriterAcquireOp::verify() {
  if (failed(verifyPipeAttrs(getOperation(), getFields())))
    return failure();
  return verifyPipeStagePhase(getOperation(), getStage(), getPhase());
}

LogicalResult PipeWriterCommitOp::verify() {
  if (failed(verifyPipeAttrs(getOperation(), getFields())))
    return failure();
  return verifyPipeStage(getOperation(), getStage());
}

LogicalResult PipeWriterCloseOp::verify() {
  if (failed(verifyPipeAttrs(getOperation(), getFields())))
    return failure();
  return verifyPipeStagePhase(getOperation(), getStage(), getPhase());
}

LogicalResult PipeReaderWaitOp::verify() {
  if (failed(verifyPipeAttrs(getOperation(), getFields())))
    return failure();
  if (failed(verifyPipeStagePhase(getOperation(), getStage(), getPhase())))
    return failure();
  if (!getIsClosed().getType().isInteger(1))
    return emitOpError("expects is_closed result to be i1");
  return success();
}

LogicalResult PipeReaderReleaseOp::verify() {
  if (failed(verifyPipeAttrs(getOperation(), getFields())))
    return failure();
  return verifyPipeStage(getOperation(), getStage());
}

LogicalResult PipeDrainOp::verify() {
  return verifyPipeAttrs(getOperation(), getFields());
}

void PipeReaderReleaseOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Write::get());
  MutableOperandRange fields = getFieldsMutable();
  for (unsigned i = 0, e = fields.size(); i < e; ++i)
    effects.emplace_back(MemoryEffects::Free::get(), &fields[i],
                         triton::gpu::SharedMemory::get());
}

void PipeDrainOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Write::get());
  MutableOperandRange fields = getFieldsMutable();
  for (unsigned i = 0, e = fields.size(); i < e; ++i) {
    effects.emplace_back(MemoryEffects::Read::get(), &fields[i],
                         triton::gpu::SharedMemory::get());
    effects.emplace_back(MemoryEffects::Write::get(), &fields[i],
                         triton::gpu::SharedMemory::get());
  }
}

LogicalResult ExtractTileStoreOp::verify() {
  auto srcTy = dyn_cast<RankedTensorType>(getSrc().getType());
  auto dstTy = dyn_cast<triton::gpu::MemDescType>(getDst().getType());
  if (!srcTy || !dstTy)
    return emitOpError("expects a ranked tensor source and memdesc destination");

  if (!isa<triton::gpu::SharedMemorySpaceAttr>(dstTy.getMemorySpace()))
    return emitOpError("expects the destination to reside in shared memory");
  if (!dstTy.getMutableMemory())
    return emitOpError("expects a mutable destination memdesc");
  if (srcTy.getElementType() != dstTy.getElementType())
    return emitOpError("source and destination element types must match");
  if (srcTy.getRank() != dstTy.getRank())
    return emitOpError("source and destination ranks must match");

  ArrayRef<int64_t> tileShape = getTileShape();
  if (tileShape.size() != static_cast<size_t>(srcTy.getRank()))
    return emitOpError("tile_shape rank must match source rank");
  if (!llvm::equal(tileShape, dstTy.getShape()))
    return emitOpError("tile_shape must match destination shape");

  for (size_t dim = 0; dim < tileShape.size(); ++dim) {
    int64_t srcExtent = srcTy.getShape()[dim];
    int64_t tileExtent = tileShape[dim];
    if (tileExtent <= 0)
      return emitOpError("tile_shape must be positive at dimension ") << dim;
    if (srcExtent % tileExtent != 0)
      return emitOpError("source shape must be divisible by tile_shape at "
                         "dimension ")
             << dim;
  }

  if (auto constant = getIndex().getDefiningOp<arith::ConstantOp>()) {
    auto indexAttr = dyn_cast<IntegerAttr>(constant.getValue());
    if (!indexAttr)
      return emitOpError("constant index must be an integer");
    int64_t tileCount = 1;
    for (size_t dim = 0; dim < tileShape.size(); ++dim)
      tileCount *= srcTy.getShape()[dim] / tileShape[dim];
    int64_t index = indexAttr.getInt();
    if (index < 0 || index >= tileCount)
      return emitOpError("constant tile index is out of bounds");
  }
  return success();
}

// ============================================================================
// InsertTileOp Type Inference + Verification
// ============================================================================
LogicalResult InsertTileOp::inferReturnTypes(
    [[maybe_unused]] MLIRContext *context,
    [[maybe_unused]] std::optional<Location> location, ValueRange operands,
    [[maybe_unused]] DictionaryAttr attributes,
    [[maybe_unused]] OpaqueProperties properties,
    [[maybe_unused]] RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {

  // insert_tile(src, tile, index) -> result has the same type as src.
  if (operands.size() < 3)
    return failure();

  auto srcTy = dyn_cast<RankedTensorType>(operands[0].getType());
  auto tileTy = dyn_cast<RankedTensorType>(operands[1].getType());
  if (!srcTy || !tileTy)
    return failure();

  // Keep conservative checks here; full diagnostics are handled in verify().
  if (srcTy.getElementType() != tileTy.getElementType() ||
      srcTy.getRank() != tileTy.getRank())
    return failure();

  inferredReturnTypes.clear();
  inferredReturnTypes.push_back(srcTy);
  return success();
}

// ============================================================================
// InsertTileOp Verification
//
// For dynamic index (index operand is not arith.constant):
//   - Only check constraints that are known at compile time: tile_shape
//   positivity, divisibility, element type, rank/result shape match
//   - Skip out-of-bounds and insertion region boundary checks (only known at
//   runtime)
//
// For static index: perform full checks (same as original implementation)
// ============================================================================
LogicalResult InsertTileOp::verify() {
  auto srcTy = cast<RankedTensorType>(getSrc().getType());
  auto tileTy = cast<RankedTensorType>(getTile().getType());
  auto dstTy = cast<RankedTensorType>(getResult().getType());

  auto srcShape = srcTy.getShape();
  auto tileShape = tileTy.getShape();
  auto dstShape = dstTy.getShape();

  // --- Basic checks required for both static and dynamic index ---

  // Check 1: element types must match
  if (srcTy.getElementType() != tileTy.getElementType())
    return emitOpError("tile element type must match source element type");
  if (srcTy.getElementType() != dstTy.getElementType())
    return emitOpError("result element type must match source element type");

  // Check 2: rank must match
  if (srcTy.getRank() != tileTy.getRank())
    return emitOpError("tile rank must equal source rank");
  if (srcTy.getRank() != dstTy.getRank())
    return emitOpError("result rank must equal source rank");

  // Check 3: result shape must equal source shape
  if (dstShape != srcShape)
    return emitOpError("result shape must equal source shape");

  // Check 4: tile_shape must be positive in each dimension and divide source
  // shape
  SmallVector<int64_t> logicalGridShape(srcShape.size(), 0);
  int64_t totalTiles = 1;
  for (size_t i = 0; i < srcShape.size(); ++i) {
    if (tileShape[i] <= 0)
      return emitOpError("tile shape must be positive at dimension ") << i;
    if (srcShape[i] % tileShape[i] != 0)
      return emitOpError(
                 "source shape must be divisible by tile shape at dimension ")
             << i << " (source=" << srcShape[i] << ", tile=" << tileShape[i]
             << ")";
    logicalGridShape[i] = srcShape[i] / tileShape[i];
    totalTiles *= logicalGridShape[i];
  }

  // Check 5: insert_tile updates values but does not change global layout,
  // result encoding must match source encoding
  auto srcEnc = srcTy.getEncoding();
  auto dstEnc = dstTy.getEncoding();
  if (srcEnc && dstEnc && srcEnc != dstEnc)
    return emitOpError("result encoding must match source encoding");

  // --- Determine if index is a static constant ---
  // insert_tile index is the 3rd operand: (src, tile, index).
  auto idxDef =
      getOperation()->getOperand(2).getDefiningOp<arith::ConstantOp>();
  if (!idxDef) {
    // Dynamic index: skip out-of-bounds and insertion region boundary checks,
    // handled at lowering stage
    return success();
  }

  // --- Full checks for static index ---
  int64_t index = mlir::cast<mlir::IntegerAttr>(idxDef.getValue()).getInt();
  if (index < 0 || index >= totalTiles)
    return emitOpError("index out of bounds for tile grid: index=")
           << index << ", total_tiles=" << totalTiles;

  // Delinearize to per-dimension tile indices (row-major order)
  SmallVector<int64_t> tileIndices(srcShape.size(), 0);
  int64_t remain = index;
  for (int i = static_cast<int>(srcShape.size()) - 1; i >= 0; --i) {
    tileIndices[i] = remain % logicalGridShape[i];
    remain /= logicalGridShape[i];
  }

  // tile indices -> coordinate-level offsets
  SmallVector<int64_t> offsets(srcShape.size(), 0);
  for (size_t i = 0; i < srcShape.size(); ++i)
    offsets[i] = tileIndices[i] * tileShape[i];

  // Boundary check: the full insertion region must be within the source
  for (size_t i = 0; i < srcShape.size(); ++i) {
    if (offsets[i] < 0)
      return emitOpError("offset must be non-negative at dimension ") << i;
    else if (offsets[i] + tileShape[i] > srcShape[i])
      return emitOpError("invalid insertion region at dimension ")
             << i << ": offset(" << offsets[i] << ") + tile(" << tileShape[i]
             << ") > source(" << srcShape[i] << ")";
  }

  return success();
}

void DSLRegionOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  // TODO: Conservative memory effects on all dsl_region ops so empty deferred
  // bodies are not DCE'd before materialize lowering exists. Narrow this to
  // alias operands or deferred-only once materialize is implemented.
  effects.emplace_back(MemoryEffects::Read::get());
  effects.emplace_back(MemoryEffects::Write::get());
  for (OpOperand &operand : getOperation()->getOpOperands()) {
    if (isa<triton::gpu::MemDescType>(operand.get().getType())) {
      effects.emplace_back(MemoryEffects::Read::get(), &operand);
      effects.emplace_back(MemoryEffects::Write::get(), &operand);
    }
  }
}

LogicalResult DSLRegionOp::verify() {
  Region &body = getBody();
  const unsigned numOperands = getNumOperands();
  auto indices = getOutputOperandIndices();

  auto sourceAttr = (*this)->getAttr("tle_raw.source_id");
  auto sourceId = dyn_cast_if_present<StringAttr>(sourceAttr);
  if (sourceAttr && (!sourceId || sourceId.getValue().empty()))
    return emitOpError("tle_raw.source_id must be a non-empty string");

  auto wrapperAttr = (*this)->getAttr("tle_raw.wrapper_symbol");
  auto wrapper = dyn_cast_if_present<FlatSymbolRefAttr>(wrapperAttr);
  if (wrapperAttr && (!wrapper || wrapper.getValue().empty()))
    return emitOpError(
        "tle_raw.wrapper_symbol must be a non-empty flat symbol reference");

  auto infosAttr = (*this)->getAttr("tle_raw.arg_info_list");
  auto infos = dyn_cast_if_present<ArrayAttr>(infosAttr);
  if (infosAttr && !infos)
    return emitOpError("tle_raw.arg_info_list must be an array");
  if (wrapper && !infos)
    return emitOpError("wrapper calls require argument metadata");

  if (indices.size() != getNumResults())
    return emitOpError("output indices must match the number of results");
  for (auto [i, idx] : llvm::enumerate(indices)) {
    if (idx < 0 || static_cast<unsigned>(idx) >= numOperands)
      return emitOpError("output operand index is out of range for result ")
             << i << ": " << idx;
  }

  if (infos) {
    if (infos.size() != numOperands)
      return emitOpError("arg_info_list must match the number of operands");
    for (auto [i, attr] : llvm::enumerate(infos)) {
      if (!isa<StringAttr>(attr))
        return emitOpError("arg_info_list must contain only strings");
    }
  }

  if (body.empty()) {
    if (!sourceId && !wrapper)
      return emitOpError("empty body requires a deferred source or wrapper");
    return success();
  }

  unsigned numArguments = body.front().getNumArguments();
  if (numArguments != numOperands) {
    return emitOpError() << "expects number of operands (" << numOperands
                         << ") to match number of region arguments ("
                         << numArguments << ")";
  }
  for (auto [arg, operand] :
       llvm::zip(body.front().getArguments(), getOperands())) {
    if (arg.getType() != operand.getType()) {
      return emitOpError() << "expects the type of region argument "
                           << arg.getArgNumber() << " (" << arg.getType()
                           << ") to match the corresponding operand type ("
                           << operand.getType() << ")";
    }
  }
  return success();
}

void ExtractSizesOp::build(::mlir::OpBuilder &odsBuilder,
                           ::mlir::OperationState &odsState, size_t num,
                           Value tensor) {
  SmallVector<Type> tys(num, odsBuilder.getI64Type());
  build(odsBuilder, odsState, tys, tensor);
}

void ExtractStridesOp::build(::mlir::OpBuilder &odsBuilder,
                             ::mlir::OperationState &odsState, size_t num,
                             Value tensor) {
  SmallVector<Type> tys(num, odsBuilder.getI64Type());
  build(odsBuilder, odsState, tys, tensor);
}

LogicalResult PackOp::verify() {
  TypedValue<LLVM::LLVMStructType> input = getInput();
  ArrayRef<Type> body = input.getType().getBody();
  if (body.size() < 3 || body.size() % 2 != 1 ||
      !isa<LLVM::LLVMPointerType>(body[0]) ||
      !isa<LLVM::LLVMPointerType>(body[1])) {
    return emitOpError() << "expects input struct to have at least 3 elements, "
                            "with the first two being pointer types.";
  }
  return success();
}

LogicalResult GetDeviceIdOp::verify() {
  auto resultTy = getResult().getType();

  if (!resultTy.isInteger(32))
    return emitOpError("result type must be i32");

  return success();
}

LogicalResult GetWorldRankOp::verify() {
  auto resultTy = getResult().getType();

  if (!resultTy.isInteger(32))
    return emitOpError("result type must be i32");

  return success();
}

LogicalResult GetNumPesOp::verify() {
  auto resultTy = getResult().getType();

  if (!resultTy.isInteger(32))
    return emitOpError("result type must be i32");

  return success();
}

LogicalResult LocalPointersOp::verify() {
  auto memDescTy = dyn_cast<triton::gpu::MemDescType>(getSrc().getType());
  if (!memDescTy)
    return emitOpError() << "expects src operand to be a ttg.memdesc";

  auto resultTensorTy = dyn_cast<RankedTensorType>(getResult().getType());
  auto resultPtrTy = dyn_cast<triton::PointerType>(getResult().getType());
  if (!resultTensorTy && !resultPtrTy)
    return emitOpError()
           << "expects result to be either tensor<tt.ptr<...>> or tt.ptr";

  auto ptrTy =
      resultTensorTy
          ? dyn_cast<triton::PointerType>(resultTensorTy.getElementType())
          : resultPtrTy;
  if (!ptrTy)
    return emitOpError() << "expects result element type to be tt.ptr";

  if (ptrTy.getPointeeType() != memDescTy.getElementType())
    return emitOpError() << "expects pointer pointee type "
                         << ptrTy.getPointeeType()
                         << " to match memdesc element type "
                         << memDescTy.getElementType();

  if (ptrTy.getAddressSpace() != kSharedMemoryAddressSpace)
    return emitOpError() << "expects pointers to live in shared memory";

  auto indices = getIndices();
  if (indices.empty()) {
    if (resultTensorTy) {
      if (resultTensorTy.getShape() != memDescTy.getShape())
        return emitOpError()
               << "zero-index local_pointers expects tensor result shape to "
                  "match buffer shape";
      return success();
    }
    if (!memDescTy.getShape().empty())
      return emitOpError()
             << "zero-index scalar local_pointers is only valid for rank-0 "
                "buffers";
    return success();
  }

  if (indices.size() != memDescTy.getShape().size())
    return emitOpError() << "expects indices count to match buffer rank";

  if (resultTensorTy) {
    auto resultShape = resultTensorTy.getShape();
    Attribute resultEncoding = resultTensorTy.getEncoding();

    ArrayRef<int64_t> indexShape;
    for (Value val : indices) {
      auto indexTy = dyn_cast<RankedTensorType>(val.getType());
      if (!indexTy)
        return emitOpError()
               << "tensor result expects indices to be ranked tensors";
      if (!indexTy.getElementType().isInteger())
        return emitOpError() << "expects indices return tensors to have "
                                "integer element types";
      if (indexShape.empty())
        indexShape = indexTy.getShape();
      else if (indexTy.getShape() != indexShape)
        return emitOpError()
               << "expects indices return tensors to have identical shapes";
      if (resultEncoding && indexTy.getEncoding() &&
          resultEncoding != indexTy.getEncoding())
        return emitOpError()
               << "expects indices return tensors to match result encoding; "
               << "result encoding is " << resultEncoding
               << ", index encoding is " << indexTy.getEncoding();
    }

    if (indexShape != resultShape)
      return emitOpError()
             << "expects indices return tensor shape to match result shape";
    return success();
  }

  for (Value val : indices) {
    if (auto indexTy = dyn_cast<IntegerType>(val.getType())) {
      if (!indexTy.isSignlessInteger())
        return emitOpError()
               << "expects scalar indices to be signless integers";
      continue;
    }
    return emitOpError() << "scalar result expects scalar integer indices";
  }

  return success();
}

LogicalResult ExclusiveCumsumOp::verify() {
  auto srcTy = dyn_cast<RankedTensorType>(getSrc().getType());
  if (!srcTy)
    return emitOpError() << "expects src to be a ranked tensor";

  auto exclusiveTy = dyn_cast<RankedTensorType>(getExclusive().getType());
  if (!exclusiveTy)
    return emitOpError() << "expects exclusive result to be a ranked tensor";
  if (exclusiveTy != srcTy)
    return emitOpError() << "expects exclusive result type to match src type";

  // Keep semantics aligned with current DeepSeek topk use: scan over a single
  // per-block histogram vector.
  if (srcTy.getRank() != 1)
    return emitOpError() << "currently only rank-1 tensors are supported";
  int64_t axisExtent = srcTy.getShape()[0];
  if (ShapedType::isDynamic(axisExtent) || axisExtent <= 0)
    return emitOpError() << "currently only static, positive axis extent is "
                            "supported";
  if (axisExtent > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
    return emitOpError() << "axis extent is too large";

  const int64_t rank = srcTy.getRank();
  int64_t axis = static_cast<int64_t>(getAxis());
  if (axis < 0)
    axis += rank;
  if (axis != 0)
    return emitOpError() << "currently only axis=0 is supported";

  if (getTotal().getType() != srcTy.getElementType())
    return emitOpError() << "expects total result type to match src element "
                            "type";

  return success();
}

LogicalResult DistributedBarrierOp::verify() {
  auto *op = getOperation();
  auto spaceAttr = op->getAttrOfType<StringAttr>("space");

  if (spaceAttr) {
    StringRef space = spaceAttr.getValue();
    if (space == "chiplet")
      return success();
    if (space != "device" && space != "inter" && space != "world")
      return emitOpError()
             << "FlagCX space must be 'device', 'inter', or 'world', got '"
             << space << "'";
    return DistributedBarrier::verifyFlagCxSpace(*this, getSrc());
  }

  auto kindAttr = op->getAttrOfType<StringAttr>("group_kind");
  auto rankAttr = op->getAttrOfType<IntegerAttr>("group_rank");
  auto shapeAttr = op->getAttrOfType<DenseI32ArrayAttr>("group_shape");
  auto axesAttr = op->getAttrOfType<DenseI32ArrayAttr>("group_axes");
  auto maskAttr = op->getAttrOfType<DenseI32ArrayAttr>("group_mask");
  auto domainShapeAttr =
      op->getAttrOfType<DenseI32ArrayAttr>("group_domain_shape");

  const bool hasAnyGroupMeta = rankAttr || shapeAttr || axesAttr || maskAttr ||
                               domainShapeAttr || kindAttr;
  if (!hasAnyGroupMeta)
    return success();

  if (!kindAttr) {
    return emitOpError()
           << "group_kind is required when distributed barrier group metadata "
              "is provided";
  }

  StringRef kind = kindAttr.getValue();
  if (kind != "cluster" && kind != "submesh" && kind != "grid" &&
      kind != "grid_axis") {
    return emitOpError()
           << "group_kind must be 'cluster', 'submesh', 'grid', or "
              "'grid_axis', got '"
           << kind << "'";
  }

  if (kind == "cluster" || kind == "grid") {
    if (rankAttr || shapeAttr || axesAttr || maskAttr || domainShapeAttr) {
      return emitOpError() << kind
                           << " group_kind does not accept "
                              "group_rank/group_shape/group_axes/group_mask/"
                              "group_domain_shape attrs";
    }
    return success();
  }

  if (!rankAttr || !shapeAttr || !axesAttr ||
      (kind == "grid_axis" && !domainShapeAttr)) {
    return emitOpError()
           << kind << " group_kind requires group_rank/group_shape/group_axes"
           << (kind == "grid_axis" ? "/group_domain_shape" : "");
  }
  if (!rankAttr.getType().isInteger(32)) {
    return emitOpError() << "group_rank must be i32";
  }

  int32_t rank = static_cast<int32_t>(rankAttr.getInt());
  if (rank <= 0) {
    return emitOpError() << "group_rank must be > 0";
  }
  if (static_cast<int32_t>(shapeAttr.size()) != rank) {
    return emitOpError() << "group_shape length (" << shapeAttr.size()
                         << ") must match group_rank (" << rank << ")";
  }
  if (static_cast<int32_t>(axesAttr.size()) != rank) {
    return emitOpError() << "group_axes length (" << axesAttr.size()
                         << ") must match group_rank (" << rank << ")";
  }

  llvm::SmallSet<int32_t, 8> seenAxes;
  for (int32_t dim : shapeAttr.asArrayRef()) {
    if (dim <= 0)
      return emitOpError() << "group_shape entries must be > 0";
  }
  for (int32_t axis : axesAttr.asArrayRef()) {
    if (axis < 0)
      return emitOpError() << "group_axes entries must be >= 0";
    if (!seenAxes.insert(axis).second) {
      return emitOpError() << "group_axes entries must be unique";
    }
  }
  if (maskAttr) {
    if (kind == "grid_axis")
      return emitOpError() << "grid_axis group_kind does not accept group_mask";
    if (maskAttr.asArrayRef().empty())
      return emitOpError() << "group_mask cannot be empty";
    for (int32_t id : maskAttr.asArrayRef()) {
      if (id < 0)
        return emitOpError() << "group_mask entries must be >= 0";
    }
  }
  if (domainShapeAttr) {
    if (kind != "grid_axis")
      return emitOpError()
             << "group_domain_shape is only valid for grid_axis barriers";
    if (domainShapeAttr.asArrayRef().empty())
      return emitOpError() << "group_domain_shape cannot be empty";
    for (int32_t dim : domainShapeAttr.asArrayRef()) {
      if (dim <= 0)
        return emitOpError() << "group_domain_shape entries must be > 0";
    }
    for (auto [axis, extent] :
         llvm::zip(axesAttr.asArrayRef(), shapeAttr.asArrayRef())) {
      if (axis >= static_cast<int32_t>(domainShapeAttr.size()))
        return emitOpError() << "group axis " << axis
                             << " is outside group_domain_shape rank "
                             << domainShapeAttr.size();
      int32_t domainExtent = domainShapeAttr.asArrayRef()[axis];
      if (domainExtent % extent != 0)
        return emitOpError()
               << "group extent " << extent << " must divide domain extent "
               << domainExtent << " on axis " << axis;
    }
  }

  return success();
}

LogicalResult RemotePutOp::verify() {
  if (getSignalSlot()) {
    if (getTeamKind() != FlagCXTeamKind::WORLD)
      return emitOpError("signal_slot requires a WORLD peer");
    if (getOrder() != MemoryOrder::RELAXED)
      return emitOpError("a signaled network PUT requires relaxed order");
  }
  return verifyRemoteTransfer(getOperation(), getSrc(), getDstMem(), getComm(),
                              getPeer(), getSrcOffset(), getDstOffset(),
                              getNelems(), getContextIdAttr(),
                              getElemBytesAttr(), getCoopKind());
}

LogicalResult RemoteGetOp::verify() {
  return verifyRemoteTransfer(getOperation(), getSrc(), getDstMem(), getComm(),
                              getPeer(), getSrcOffset(), getDstOffset(),
                              getNelems(), getContextIdAttr(),
                              getElemBytesAttr(), getCoopKind());
}

LogicalResult RemotePointersOp::verify() {
  StringRef spaceAttr = getSpace();
  if (spaceAttr != "node" && (getSignalSlot() || getLocalMem()))
    return emitOpError("signal_slot and local_mem require node space");

  if (getTransfer() && spaceAttr != "device")
    return emitOpError() << "transfer marker attribute requires device space";

  if (getOrderAttr() && !isTransferMarker())
    return emitOpError() << "order requires a remote transfer marker";

  if (spaceAttr == "chiplet") {
    if (!getShardId().getType().isInteger(32))
      return emitOpError() << "expects shard_id to be i32";
    return success();
  }

  if (spaceAttr != "cluster" && spaceAttr != "device" && spaceAttr != "node")
    return emitOpError()
           << "expects space to be 'cluster', 'device', or 'node'";

  if (!getShardId().getType().isInteger(32))
    return emitOpError() << "expects shard_id to be i32";

  if (isTransferMarker())
    return RemotePointers::verifyTransferMarker(*this);

  auto coopKindAttr = getCoopKindAttr();
  if (getComm() || getContextIdAttr() || coopKindAttr)
    return emitOpError()
           << "cluster/device space does not accept transfer-only operands or "
              "attributes";
  if (!getResult())
    return emitOpError()
           << "cluster/device space must produce a remote pointer result";

  if (spaceAttr == "device") {
    if (failed(RemotePointers::verifyDeviceSpace(getSrc(), getResult())))
      return failure();
  } else {
    if (!getSrc())
      return emitOpError() << "cluster space requires a source pointer";

    Type srcTy = getSrc().getType();
    Type resultTy = getResult().getType();
    auto getPtrInfo = [&](Type ty, triton::PointerType &ptr, bool &isTensor,
                          ArrayRef<int64_t> &shape,
                          Attribute &encoding) -> LogicalResult {
      if (auto tensorTy = dyn_cast<RankedTensorType>(ty)) {
        ptr = dyn_cast<triton::PointerType>(tensorTy.getElementType());
        if (!ptr)
          return emitOpError()
                 << "expects tensor src/result element type to be tt.ptr";
        isTensor = true;
        shape = tensorTy.getShape();
        encoding = tensorTy.getEncoding();
        return success();
      }
      if (auto ptrTy = dyn_cast<triton::PointerType>(ty)) {
        ptr = ptrTy;
        isTensor = false;
        shape = ArrayRef<int64_t>();
        encoding = Attribute();
        return success();
      }
      return emitOpError() << "expects src/result to be tensor<tt.ptr<...>> or "
                              "tt.ptr";
    };

    triton::PointerType srcPtrTy;
    triton::PointerType resultPtrTy;
    bool srcIsTensor = false;
    bool resultIsTensor = false;
    ArrayRef<int64_t> srcShape;
    ArrayRef<int64_t> resultShape;
    Attribute srcEncoding;
    Attribute resultEncoding;
    if (failed(
            getPtrInfo(srcTy, srcPtrTy, srcIsTensor, srcShape, srcEncoding)) ||
        failed(getPtrInfo(resultTy, resultPtrTy, resultIsTensor, resultShape,
                          resultEncoding)))
      return failure();

    if (srcIsTensor != resultIsTensor)
      return emitOpError()
             << "expects src/result to both be scalar pointers or "
                "both be pointer tensors";
    if (srcIsTensor) {
      if (srcShape != resultShape)
        return emitOpError() << "expects src/result pointer tensor shapes to "
                                "match";
      if (srcEncoding && resultEncoding && srcEncoding != resultEncoding)
        return emitOpError()
               << "expects src/result pointer tensor encodings to match";
    }
    if (srcPtrTy.getPointeeType() != resultPtrTy.getPointeeType())
      return emitOpError() << "expects src/result pointer pointee types to "
                              "match";

    if (spaceAttr == "cluster" &&
        srcPtrTy.getAddressSpace() != kSharedMemoryAddressSpace)
      return emitOpError()
             << "expects src pointers to live in shared memory (addrspace=3)";
    if (spaceAttr == "cluster" &&
        resultPtrTy.getAddressSpace() != kClusterSharedMemoryAddressSpace)
      return emitOpError()
             << "expects result pointers to live in cluster shared memory "
                "(addrspace=7)";
  }

  bool hasOffset = getOffset() != nullptr;
  if (spaceAttr == "device") {
    if (!hasOffset)
      return emitOpError() << "device space remote pointers require an offset";
  } else {
    if (hasOffset)
      return emitOpError()
             << "offset is only supported for device space remote pointers";
  }

  if (hasOffset) {
    Type offsetTy = getOffset().getType();
    if (auto tensorTy = dyn_cast<RankedTensorType>(offsetTy)) {
      if (!tensorTy.getShape().empty())
        return emitOpError() << "expects offset to be a scalar";
      offsetTy = tensorTy.getElementType();
    }
    if (!offsetTy.isSignlessInteger(64))
      return emitOpError() << "expects offset to be i64";
  }

  return success();
}

LogicalResult SignalOp::verify() {
  if (auto err = Signal::verifySignalOp(getSignalOp(), getValue(), getScope()))
    return emitOpError() << *err;
  return success();
}

LogicalResult SignalWaitOp::verify() {
  if (auto err =
          Signal::verifySignalWaitOp(getWaitKind(), getTarget(), getOrder()))
    return emitOpError() << *err;
  return success();
}

} // namespace mlir::triton::tle
