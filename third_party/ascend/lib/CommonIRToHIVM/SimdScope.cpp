// Lower explicit tile SIMD regions in place. The lowering itself lives in the
// focused TileSimd* components (utils, dist metadata, barrier analysis, and the
// lowering driver) so the pass entry point stays a small scope walker.
#include "ascend/include/CommonIRToHIVM/SimdScopeUtils.h"
#include "TileSimdLowering.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir::triton {

LogicalResult lowerTileSimdScopes(ModuleOp module) {
  SmallVector<scope::ScopeOp> scopes;
  module.walk([&](scope::ScopeOp scope) {
    if (simd_scope::isSimdScope(scope) &&
        !scope->hasAttr("tle.simd.lowered"))
      scopes.push_back(scope);
  });
  for (auto scope : scopes) {
    simd_scope::TileSimdLowering lowering(scope);
    if (failed(lowering.run()))
      return failure();
  }
  return success();
}

} // namespace mlir::triton
