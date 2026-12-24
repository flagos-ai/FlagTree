// Lower an explicit tile SIMD region before tensor bufferization. Logical
// tensors live in the frontend; only the target region contains AVE vectors.
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir::triton {
namespace {
using namespace mlir::hivmave;

static bool supportedBuffer(Value value, bool reading) {
  auto ty = dyn_cast<MemRefType>(value.getType());
  if (!ty || ty.getRank() != 1 || ty.getDimSize(0) != 64)
    return false;
  auto space = dyn_cast_or_null<hivm::AddressSpaceAttr>(ty.getMemorySpace());
  SmallVector<int64_t> strides;
  int64_t offset;
  return space && space.getAddressSpace() == hivm::AddressSpace::UB &&
         succeeded(ty.getStridesAndOffset(strides, offset)) && strides[0] == 1 &&
         (ty.getElementType().isF32() || (!reading && ty.getElementType().isBF16()));
}

// Carry the SSA mapping through loops, retaining only scalar/index control
// flow and UB views. No live-outs, implicit scalarization or memory fallback.
static LogicalResult lowerScope(tile::SimdScopeOp src) {
  OpBuilder builder(src);
  auto loc = src.getLoc();
  auto *ctx = src.getContext();
  auto vf = builder.create<scope::ScopeOp>(loc, TypeRange{});
  vf->setAttr("outline", builder.getUnitAttr());
  vf->setAttr("no_inline", builder.getUnitAttr());
  vf->setAttr("vector_mode", builder.getStringAttr("vec"));
  vf->setAttr("hivm.vector_function", builder.getUnitAttr());
  vf->setAttr("hivm.func_core_type", hivm::TFuncCoreTypeAttr::get(ctx, hivm::TFuncCoreType::AIV));
  vf->setAttr("hivm.tcore_type", hivm::TCoreTypeAttr::get(ctx, hivm::TCoreType::VECTOR));
  vf->setAttr("hivm.vf_mode", hivm::VFModeAttr::get(ctx, hivm::VFMode::SIMD));
  // Work on a clone so diagnostics never leave a half-converted source region.
  IRMapping cloned;
  src.getBody().cloneInto(&vf->getRegion(0), cloned);
  auto &body = vf->getRegion(0).front();
  builder.setInsertionPointToStart(&body);
  auto f32 = VectorType::get({64}, builder.getF32Type());
  auto bf16 = VectorType::get({64}, builder.getBF16Type());
  auto predicate = [&](int64_t width, PgePattern pattern) -> Value {
    return builder.create<VFPgeOp>(loc, VectorType::get({width}, builder.getI1Type()),
                                   PgePatternAttr::get(ctx, pattern));
  };
  Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value active = predicate(64, PgePattern::ALL);
  IRMapping values;
  SmallVector<Operation *> erase;
  auto result = vf->walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
    if (op == vf.getOperation() || isa<VFPgeOp>(op)) return WalkResult::advance();
    auto fail = [&](StringRef reason) {
      op->emitError(reason);
      return WalkResult::interrupt();
    };
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (loop.getNumResults()) return fail("SIMD loop-carried values are unsupported");
      return WalkResult::advance();
    }
    if (isa<scf::YieldOp, memref::SubViewOp>(op)) return WalkResult::advance();
    if (isa<arith::ConstantOp, arith::IndexCastOp, arith::AddIOp, arith::MulIOp>(op) &&
        op->getResult(0).getType().isIntOrIndex()) return WalkResult::advance();
    builder.setInsertionPoint(op);
    auto at = op->getLoc();
    Value replacement;
    if (auto load = dyn_cast<tile::VLoadOp>(op)) {
      Value base = op->getOperand(0);
      if (!supportedBuffer(base, true)) return fail("vload requires a contiguous 64xf32 UB view");
      replacement = builder.create<VFLoadOp>(at, f32, base, zero).getResult(0);
    } else if (isa<arith::AddFOp, arith::MulFOp>(op)) {
      Value lhs = values.lookupOrNull(op->getOperand(0));
      Value rhs = values.lookupOrNull(op->getOperand(1));
      if (!lhs || !rhs || lhs.getType() != f32 || rhs.getType() != f32)
        return fail("expected two scope-local FP32 tiles");
      if (isa<arith::AddFOp>(op)) replacement = builder.create<VFAddOp>(at, f32, lhs, rhs, active);
      else replacement = builder.create<VFMulOp>(at, f32, lhs, rhs, active);
    } else if (auto trunc = dyn_cast<arith::TruncFOp>(op)) {
      Value x = values.lookupOrNull(trunc.getIn());
      auto ty = dyn_cast<RankedTensorType>(trunc.getType());
      if (!x || x.getType() != f32 || !ty || !ty.getElementType().isBF16() || trunc.getRoundingmodeAttr())
        return fail("SIMD narrowing requires default RTNE FP32 to BF16");
      replacement = builder.create<VFTruncFOp>(at, bf16, x, active,
          hivm::RoundModeAttr::get(ctx, hivm::RoundMode::RINT), builder.getBoolAttr(false),
          VCVT_PartTypeAttr::get(ctx, VCVT_PartType::PART_EVEN), VCVT_ModeTypeAttr{});
    } else if (isa<tile::VStoreOp>(op)) {
      Value base = op->getOperand(0), x = values.lookupOrNull(op->getOperand(1));
      if (!supportedBuffer(base, false) || !x || cast<MemRefType>(base.getType()).getElementType() !=
              cast<VectorType>(x.getType()).getElementType()) return fail("vstore requires a matching contiguous UB view");
      auto store = builder.create<VFMaskedStoreOp>(at, base, zero, active, x);
      // Narrowed values occupy even halfwords. AVE normalization lowers PK
      // to PK_B32 using the 64-lane source predicate, writing 128 bytes.
      if (x.getType() == bf16)
        store->setAttr("functionType", FunctionDistTypeAttr::get(ctx, FunctionDistType::PK));
    } else if (isa<tile::SimdYieldOp>(op)) {
      builder.create<scope::ReturnOp>(at, ValueRange{});
    } else {
      return fail("unsupported operation in SIMD scope on Ascend 950");
    }
    if (replacement) values.map(op->getResult(0), replacement);
    erase.push_back(op);
    return WalkResult::advance();
  });
  if (result.wasInterrupted()) { vf.erase(); return failure(); }
  for (Operation *op : llvm::reverse(erase)) op->erase();
  src.erase();
  return success();
}
} // namespace

LogicalResult lowerTileSimdScopes(ModuleOp module) {
  SmallVector<tile::SimdScopeOp> scopes;
  module.walk([&](tile::SimdScopeOp scope) { scopes.push_back(scope); });
  for (auto scope : scopes) if (failed(lowerScope(scope))) return failure();
  return success();
}
} // namespace mlir::triton
