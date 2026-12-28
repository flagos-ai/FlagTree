//===- TileSimdUtils.cpp - CommonIR SIMD tile layout utilities --*- C++ -*-===//

#include "TileSimdUtils.h"
#include "ascend/include/CommonIRToHIVM/SimdScopeUtils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

namespace mlir::triton::simd_scope {

const MemRefTrace &MemRefTraceCache::trace(Value memref) {
  auto it = cache.find(memref);
  if (it == cache.end())
    it = cache.insert({memref, traceMemRef(memref)}).first;
  return it->second;
}

MemRefTrace traceMemRef(Value memref) {
  MemRefTrace trace;
  Value current = memref;
  Type originalElem =
      cast<ShapedType>(memref.getType()).getElementType();
  bool offsetProvable = true;
  int64_t totalOffset = 0;

  while (Operation *def = current.getDefiningOp()) {
    if (auto subview = dyn_cast<memref::SubViewOp>(def)) {
      if (offsetProvable) {
        auto sourceType = dyn_cast<MemRefType>(subview.getSource().getType());
        if (!sourceType) {
          offsetProvable = false;
        } else {
          SmallVector<int64_t> sourceStrides;
          int64_t sourceOffset = 0;
          if (failed(sourceType.getStridesAndOffset(sourceStrides,
                                                    sourceOffset))) {
            (void)sourceOffset;
            offsetProvable = false;
          } else {
            auto offsets = subview.getMixedOffsets();
            if (offsets.size() != sourceStrides.size()) {
              offsetProvable = false;
            } else {
              for (auto [ofr, stride] : llvm::zip(offsets, sourceStrides)) {
                if (ShapedType::isDynamic(stride)) {
                  offsetProvable = false;
                  break;
                }
                auto constant = getConstantIntValue(ofr);
                if (!constant) {
                  offsetProvable = false;
                  break;
                }
                totalOffset += *constant * stride;
              }
            }
          }
        }
      }
      current = subview.getSource();
      continue;
    }
    if (auto cast = dyn_cast<memref::CastOp>(def)) {
      if (cast.getSource().getType().getElementType() != originalElem)
        offsetProvable = false;
      current = cast.getSource();
      continue;
    }
    if (auto reinterpret = dyn_cast<memref::ReinterpretCastOp>(def)) {
      offsetProvable = false;
      current = reinterpret.getSource();
      continue;
    }
    if (auto view = dyn_cast<memref::ViewOp>(def)) {
      offsetProvable = false;
      current = view.getSource();
      continue;
    }
    break;
  }

  trace.root = current;
  auto rootType = dyn_cast<MemRefType>(current.getType());
  if (rootType)
    trace.rootElementType = rootType.getElementType();
  if (offsetProvable && rootType &&
      rootType.getElementType() == originalElem) {
    SmallVector<int64_t> rootStrides;
    int64_t rootOffset = 0;
    if (failed(rootType.getStridesAndOffset(rootStrides, rootOffset)) ||
        ShapedType::isDynamic(rootOffset))
      offsetProvable = false;
    else
      totalOffset += rootOffset;
  } else {
    offsetProvable = false;
  }
  if (offsetProvable)
    trace.staticElementOffset = totalOffset;
  return trace;
}

Value getRootBuffer(Value memref) { return traceMemRef(memref).root; }

std::optional<int64_t> getStaticElementOffset(Value memref) {
  return traceMemRef(memref).staticElementOffset;
}

bool hasContiguousLayout(MemRefType type, int64_t *offsetOut,
                         bool *offsetStaticOut) {
  SmallVector<int64_t> strides;
  int64_t offset = 0;
  if (failed(type.getStridesAndOffset(strides, offset)))
    return false;
  bool offsetStatic = !ShapedType::isDynamic(offset);
  if (offsetOut)
    *offsetOut = offsetStatic ? offset : 0;
  if (offsetStaticOut)
    *offsetStaticOut = offsetStatic;
  int64_t expected = 1;
  for (int64_t i = type.getRank() - 1; i >= 0; --i) {
    int64_t size = type.getDimSize(i);
    if (size == 1)
      continue;
    if (ShapedType::isDynamic(strides[i]) || strides[i] != expected)
      return false;
    expected *= size;
  }
  return true;
}

LogicalResult checkTileAlignment(Operation *op, Value tile,
                                 MemRefType tileType,
                                 MemRefTraceCache *cache) {
  constexpr int64_t kBlockBits = 32 * 8;
  int64_t elemBits = tileType.getElementTypeBitWidth();
  SmallVector<int64_t> strides;
  int64_t layoutOffset = 0;
  if (failed(tileType.getStridesAndOffset(strides, layoutOffset)))
    return op->emitOpError()
           << "cannot verify 32-byte tile alignment: layout is not strided "
              "(rule V4)";
  for (auto [dim, stride] : llvm::enumerate(strides)) {
    if (tileType.getDimSize(dim) == 1 || stride == 1)
      continue;
    if (ShapedType::isDynamic(stride))
      return op->emitOpError()
             << "non-unit tile stride is dynamic; 32-byte alignment cannot be "
                "proven (rule V4)";
    if ((stride * elemBits) % kBlockBits != 0)
      return op->emitOpError()
             << "tile stride " << stride << " elements ("
             << (stride * elemBits)
             << " bits) is not a multiple of 32 bytes (rule V4)";
  }
  int64_t offsetElems = 0;
  if (!ShapedType::isDynamic(layoutOffset)) {
    offsetElems = layoutOffset;
  } else {
    const MemRefTrace &trace =
        cache ? cache->trace(tile) : traceMemRef(tile);
    if (!trace.staticElementOffset)
      return success();
    offsetElems = *trace.staticElementOffset;
  }
  int64_t offsetBits = offsetElems * elemBits;
  if (offsetElems < 0 || offsetBits % kBlockBits != 0)
    return op->emitOpError()
           << "tile base offset " << offsetElems << " elements (" << offsetBits
           << " bits) is not 32-byte aligned (rule V4); pad the UB buffer or "
              "shift the subview";
  return success();
}

LogicalResult checkRegisterReadable(Operation *op, Value tile,
                                    MemRefType tileType, int64_t requiredBits,
                                    MemRefTraceCache *cache) {
  if (requiredBits <= 0)
    return success();
  SmallVector<int64_t> tileStrides;
  int64_t tileOffset = 0;
  if (failed(tileType.getStridesAndOffset(tileStrides, tileOffset)))
    return success();
  const MemRefTrace &trace = cache ? cache->trace(tile) : traceMemRef(tile);
  if (ShapedType::isDynamic(tileOffset)) {
    if (!trace.staticElementOffset)
      return success();
    tileOffset = *trace.staticElementOffset;
  }
  if (tileOffset < 0)
    return success();
  auto rootType = dyn_cast<MemRefType>(trace.root.getType());
  if (!rootType || !rootType.hasStaticShape() ||
      rootType.getElementType() != tileType.getElementType())
    return success();
  int64_t rootOffset = 0;
  bool rootOffsetStatic = false;
  if (!hasContiguousLayout(rootType, &rootOffset, &rootOffsetStatic) ||
      !rootOffsetStatic || rootOffset != 0)
    return success();
  int64_t tileElements = tileType.getNumElements();
  int64_t rootElements = rootType.getNumElements();
  if (tileOffset + tileElements > rootElements) {
    return op->emitOpError()
           << "load accesses out of bounds: elements [" << tileOffset << ", "
           << (tileOffset + tileElements) << ") do not fit in the "
           << rootElements << "-element allocation; pad the UB buffer or "
           << "adjust the subview";
  }
  int64_t remainingBits = (rootElements - tileOffset) *
                          tileType.getElementTypeBitWidth();
  if (remainingBits >= requiredBits)
    return success();
  int64_t tileOffsetBits = tileOffset * tileType.getElementTypeBitWidth();
  int64_t totalBytes = (tileOffsetBits + requiredBits + 7) / 8;
  return op->emitOpError()
         << "load needs " << requiredBits
         << " readable bits behind the tile base, but only " << remainingBits
         << " readable bits remain behind its base in the "
         << rootType.getNumElements()
         << "-element allocation; pad the UB buffer to at least " << totalBytes
         << " bytes";
}

FailureOr<MemRefType> getTileType(Operation *op, Value tile,
                                   MemRefTraceCache *cache) {
  auto memref = dyn_cast<MemRefType>(tile.getType());
  if (!memref) {
    op->emitOpError("expects a memref tile; the buffer was not materialised");
    return failure();
  }
  if (!memref.hasStaticShape()) {
    op->emitOpError("expects a static tile");
    return failure();
  }
  auto space = dyn_cast_or_null<hivm::AddressSpaceAttr>(memref.getMemorySpace());
  if (!space || space.getAddressSpace() != hivm::AddressSpace::UB) {
    op->emitOpError("expects a UB tile");
    return failure();
  }
  if (memref.getNumElements() <= 0) {
    op->emitOpError("expects a non-empty tile (zero-element tiles are invalid)");
    return failure();
  }
  int64_t bits = memref.getNumElements() * memref.getElementTypeBitWidth();
  if (bits > kVectorRegisterBits) {
    op->emitOpError() << "tile is " << bits << " bits, but one SIMD register "
                      << "holds " << kVectorRegisterBits;
    return failure();
  }
  if (failed(checkTileAlignment(op, tile, memref, cache)))
    return failure();
  return memref;
}

VectorType toRegisterType(RankedTensorType tensor) {
  return VectorType::get({tensor.getNumElements()}, tensor.getElementType());
}

VectorType toTileVectorType(MemRefType memref) {
  return VectorType::get(memref.getShape(), memref.getElementType());
}

} // namespace mlir::triton::simd_scope
