//===- TileSimdUtils.h - CommonIR SIMD tile layout utilities ----*- C++ -*-===//

#ifndef TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_UTILS_H
#define TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_UTILS_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/DenseMap.h"
#include <optional>

namespace mlir::triton::simd_scope {

/// Result of walking a buffer value through subview/cast/reinterpret/view ops.
/// `staticElementOffset` is present only when every traversed offset/stride is
/// static and the element type is unchanged all the way to the root.
///
/// `memref.view` and `reinterpret_cast` chains are conservatively treated as
/// unprovable (dynamic contract) because their element-width or byte-offset
/// units differ; a future byte-normalized trace could keep the static offset
/// across same-size views.
struct MemRefTrace {
  Value root;
  std::optional<int64_t> staticElementOffset;
  Type rootElementType;
};

/// Per-lowering-session cache for memref chain traces, so alignment, V4b
/// readable-extent checks and repeated accesses share one chain walk.
class MemRefTraceCache {
public:
  const MemRefTrace &trace(Value memref);

private:
  llvm::DenseMap<Value, MemRefTrace> cache;
};

/// Follow buffer views back to the underlying allocation / block argument.
MemRefTrace traceMemRef(Value memref);

/// Root buffer for alias/hazard comparisons (follows all view-like ops).
Value getRootBuffer(Value memref);

/// Static element offset from the root when provable, otherwise nullopt.
std::optional<int64_t> getStaticElementOffset(Value memref);

/// True when the memref's elements are laid out contiguously in row-major order
/// (size-1 dimensions ignored).
bool hasContiguousLayout(MemRefType type, int64_t *offsetOut = nullptr,
                         bool *offsetStaticOut = nullptr);

/// Static V4 check: non-unit strides must be 32-byte multiples and provable base
/// offsets must be 32-byte aligned.
LogicalResult checkTileAlignment(Operation *op, Value tile,
                                 MemRefType tileType,
                                 MemRefTraceCache *cache = nullptr);

/// V4b readable-extent check for a sub-register load.
LogicalResult checkRegisterReadable(Operation *op, Value tile,
                                    MemRefType tileType, int64_t requiredBits,
                                    MemRefTraceCache *cache = nullptr);

/// Validate that `tile` is a static, non-empty UB memref fitting one register
/// and satisfying the V4 alignment contract.
FailureOr<MemRefType> getTileType(Operation *op, Value tile,
                                   MemRefTraceCache *cache = nullptr);

/// Flat register type for a logical tensor: one vector, lanes in tile order.
VectorType toRegisterType(RankedTensorType tensor);

/// Tile-shaped vector type used at the transfer boundary.
VectorType toTileVectorType(MemRefType memref);

} // namespace mlir::triton::simd_scope

#endif // TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_UTILS_H
