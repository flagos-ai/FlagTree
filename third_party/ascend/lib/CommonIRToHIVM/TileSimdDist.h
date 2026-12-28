//===- TileSimdDist.h - CommonIR SIMD distribution hint metadata -*- C++ -*-===//

#ifndef TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_DIST_H
#define TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_DIST_H

#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include <optional>

namespace mlir::triton::simd_scope {

enum class DistSide { Load, Store };

/// One row of the SIMD distribution metadata table. The table is the single
/// source of truth for hint names, sides, element-width suffixes, read extents,
/// multi-result distributions, and whether the direct hint path supports them.
struct DistInfo {
  StringLiteral name;
  DistSide side;
  bool supported;
  bool multiResult;
  bool oneElementTile;
  bool blockOriented;
  std::optional<int64_t> elemBits;
  int64_t requiredReadBits;
  std::optional<hivmave::LoadDist> loadPattern;
  std::optional<hivmave::StoreDist> storePattern;
};

const DistInfo *lookupDistHint(StringRef name, DistSide side);

/// Look up and validate a hint for the given side and tile. Emits the diagnostic
/// and returns failure for unknown, wrong-side, unsupported, width-mismatched,
/// shape-incompatible, or strided-store hints.
FailureOr<const DistInfo *> resolveDistHint(Operation *op, MemRefType tileType,
                                            StringAttr dist, DistSide side);

/// Number of readable bits required behind the tile base for a load hint.
int64_t requiredLoadReadableBits(const DistInfo *info);

} // namespace mlir::triton::simd_scope

#endif // TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_DIST_H
