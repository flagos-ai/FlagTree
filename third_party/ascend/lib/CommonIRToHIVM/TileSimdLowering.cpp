//===- TileSimdLowering.cpp - CommonIR SIMD scope lowering ----------------===//

#include "TileSimdLowering.h"
#include "TileSimdBarrierAnalysis.h"
#include "TileSimdDist.h"
#include "TileSimdUtils.h"
#include "ascend/include/CommonIRToHIVM/SimdScopeUtils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseMap.h"

namespace mlir::triton::simd_scope {
namespace {
using namespace mlir::hivmave;

/// Ops that are elementwise in the register and lower through
/// convert-arith-to-hivmave. Anything else is rejected rather than silently
/// miscompiled.
bool isRegisterElementwise(Operation *op) {
  return isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::MaximumFOp, arith::MinimumFOp, arith::NegFOp,
             arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
             arith::DivUIOp, arith::RemSIOp, arith::RemUIOp, arith::AndIOp,
             arith::OrIOp, arith::XOrIOp, arith::ShLIOp, arith::ShRUIOp,
             arith::ShRSIOp, arith::ExtFOp, arith::TruncFOp,
             arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::SIToFPOp,
             arith::FPToSIOp, arith::FPToUIOp, arith::UIToFPOp, arith::SelectOp,
             arith::CmpFOp, arith::CmpIOp, arith::MaxSIOp, arith::MaxUIOp,
             arith::MinSIOp, arith::MinUIOp>(op) ||
         isa<math::SqrtOp, math::RsqrtOp, math::ExpOp, math::LogOp, math::AbsFOp,
             math::AbsIOp, math::RoundOp, math::FmaOp>(op);
}

/// Predicate tiles are bit-packed in UB; their lane count selects the AVE
/// predicate density (`pb8` = 256 lanes, `pb16` = 128, `pb32` = 64).
std::optional<hivmave::FunctionDistType> getPredicateDensity(MemRefType type) {
  if (!type.getElementType().isInteger(1))
    return std::nullopt;
  switch (type.getNumElements()) {
  case 256:
    return hivmave::FunctionDistType::PB8;
  case 128:
    return hivmave::FunctionDistType::PB16;
  case 64:
    return hivmave::FunctionDistType::PB32;
  default:
    return std::nullopt;
  }
}

/// The register combining kind for a reduction's combiner op, or nothing.
std::optional<vector::CombiningKind> getCombiningKind(Operation *combiner) {
  if (!combiner)
    return std::nullopt;
  if (isa<arith::AddFOp, arith::AddIOp>(combiner))
    return vector::CombiningKind::ADD;
  if (isa<arith::MaxNumFOp>(combiner))
    return vector::CombiningKind::MAXNUMF;
  if (isa<arith::MinNumFOp>(combiner))
    return vector::CombiningKind::MINNUMF;
  if (isa<arith::MaximumFOp>(combiner))
    return vector::CombiningKind::MAXIMUMF;
  if (isa<arith::MinimumFOp>(combiner))
    return vector::CombiningKind::MINIMUMF;
  if (isa<arith::MaxSIOp>(combiner))
    return vector::CombiningKind::MAXSI;
  if (isa<arith::MaxUIOp>(combiner))
    return vector::CombiningKind::MAXUI;
  if (isa<arith::MinSIOp>(combiner))
    return vector::CombiningKind::MINSI;
  if (isa<arith::MinUIOp>(combiner))
    return vector::CombiningKind::MINUI;
  if (isa<arith::XOrIOp>(combiner))
    return vector::CombiningKind::XOR;
  return std::nullopt;
}

} // namespace

Value TileSimdLowering::getZeroIndex(Location loc) {
  if (!zeroIndex) {
    OpBuilder builder(entryBlock, entryBlock->begin());
    zeroIndex = builder.create<arith::ConstantIndexOp>(loc, 0);
  }
  return zeroIndex;
}

Value TileSimdLowering::getZeroScalar(Location loc, Type type) {
  auto it = zeroScalars.find(type);
  if (it != zeroScalars.end())
    return it->second;
  OpBuilder builder(entryBlock, entryBlock->begin());
  Value value =
      builder.create<arith::ConstantOp>(loc, builder.getZeroAttr(type));
  zeroScalars[type] = value;
  return value;
}

Value TileSimdLowering::getZeroVector(Location loc, VectorType type) {
  auto it = zeroVectors.find(type);
  if (it != zeroVectors.end())
    return it->second;
  OpBuilder builder(entryBlock, entryBlock->begin());
  SmallVector<Attribute, 1> zeros{
      builder.getZeroAttr(type.getElementType())};
  Value value = builder.create<arith::ConstantOp>(
      loc, DenseElementsAttr::get(type, ArrayRef<Attribute>(zeros)));
  zeroVectors[type] = value;
  return value;
}

Value TileSimdLowering::getAllTrueGatherMask(Location loc, int64_t lanes) {
  auto it = allTrueMasks.find(lanes);
  if (it != allTrueMasks.end())
    return it->second;
  OpBuilder builder(entryBlock, entryBlock->begin());
  VectorType maskType = VectorType::get({lanes}, builder.getI1Type());
  SmallVector<int64_t, 1> maskSizes{lanes};
  Value mask = builder.create<vector::ConstantMaskOp>(
      loc, maskType, ArrayRef<int64_t>(maskSizes));
  allTrueMasks[lanes] = mask;
  return mask;
}

Value TileSimdLowering::getAllTruePredicate(
    Location loc, VectorType type,
    std::optional<hivmave::FunctionDistType> density) {
  if (density) {
    auto it = allTrueDensityPredicates.find(type);
    if (it != allTrueDensityPredicates.end())
      return it->second;
    OpBuilder builder(entryBlock, entryBlock->begin());
    Value predicate = builder.create<VFPgeOp>(
        loc, type,
        PgePatternAttr::get(builder.getContext(), PgePattern::ALL));
    predicate.getDefiningOp()->setAttr(
        "functionType",
        FunctionDistTypeAttr::get(builder.getContext(), *density));
    allTrueDensityPredicates[type] = predicate;
    return predicate;
  }
  auto it = allTruePredicates.find(type);
  if (it != allTruePredicates.end())
    return it->second;
  OpBuilder builder(entryBlock, entryBlock->begin());
  Value predicate = builder.create<VFPgeOp>(
      loc, type,
      PgePatternAttr::get(builder.getContext(), PgePattern::ALL));
  allTruePredicates[type] = predicate;
  return predicate;
}

Value TileSimdLowering::materializeRegisterConstant(
    OpBuilder &builder, Location loc, arith::ConstantOp constant) {
  auto tensor = dyn_cast<RankedTensorType>(constant.getType());
  if (!tensor)
    return Value();
  auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
  if (!dense)
    return Value();
  VectorType regType = toRegisterType(tensor);
  auto values = llvm::to_vector(dense.getValues<Attribute>());
  return builder.create<arith::ConstantOp>(
      loc, regType, DenseElementsAttr::get(regType, values));
}

Value TileSimdLowering::materializeMakeRange(OpBuilder &builder, Location loc,
                                               triton::MakeRangeOp range) {
  auto tensor = dyn_cast<RankedTensorType>(range.getType());
  if (!tensor)
    return Value();
  VectorType regType = toRegisterType(tensor);
  SmallVector<Attribute> values;
  int64_t count = range.getEnd() - range.getStart();
  if (count != regType.getNumElements())
    return Value();
  for (int64_t i = 0; i < count; ++i)
    values.push_back(builder.getI32IntegerAttr(i));
  Value indexVector = builder.create<arith::ConstantOp>(
      loc, regType, DenseElementsAttr::get(regType, values));
  if (range.getStart() != 0) {
    Value start = builder.create<arith::ConstantOp>(
        loc, builder.getI32IntegerAttr(range.getStart()));
    Value splat = builder.create<vector::BroadcastOp>(loc, regType, start);
    indexVector = builder.create<arith::AddIOp>(loc, regType, indexVector, splat);
  }
  return indexVector;
}

FailureOr<Value> TileSimdLowering::getOrMaterializeRegister(
    Value logical, IRMapping &registers, Location loc, Operation *consumer) {
  if (Value mapped = registers.lookupOrNull(logical))
    return mapped;
  auto cached = materializedConstants.find(logical);
  if (cached != materializedConstants.end()) {
    registers.map(logical, cached->second);
    return cached->second;
  }
  Value materialized;
  OpBuilder cacheBuilder(entryBlock, entryBlock->begin());
  if (auto constant = logical.getDefiningOp<arith::ConstantOp>()) {
    materialized = materializeRegisterConstant(cacheBuilder, loc, constant);
  } else if (auto range = logical.getDefiningOp<triton::MakeRangeOp>()) {
    materialized = materializeMakeRange(cacheBuilder, loc, range);
  }
  if (materialized) {
    materializedConstants[logical] = materialized;
    registers.map(logical, materialized);
    return materialized;
  }
  InFlightDiagnostic diag =
      consumer->emitOpError()
      << "uses a tensor that is not register-resident; bring it in with "
         "tle.vload";
  if (Operation *def = logical.getDefiningOp())
    diag << " (operand defined by '" << def->getName() << "')";
  return failure();
}

Value TileSimdLowering::asTileVector(OpBuilder &builder, Location loc,
                                     Value value, VectorType tileType) {
  if (value.getType() == tileType)
    return value;
  return builder.create<vector::ShapeCastOp>(loc, tileType, value);
}

Value TileSimdLowering::asFlatVector(OpBuilder &builder, Location loc,
                                     Value value, VectorType flatType) {
  if (value.getType() == flatType)
    return value;
  return builder.create<vector::ShapeCastOp>(loc, flatType, value);
}

void TileSimdLowering::markVectorFunction() {
  auto *ctx = scopeOp.getContext();
  scopeOp->setAttr("outline", UnitAttr::get(ctx));
  scopeOp->setAttr("no_inline", UnitAttr::get(ctx));
  scopeOp->setAttr("vector_mode", StringAttr::get(ctx, "vec"));
  scopeOp->setAttr("hivm.vector_function", UnitAttr::get(ctx));
  scopeOp->setAttr("hivm.func_core_type",
                   hivm::TFuncCoreTypeAttr::get(ctx, hivm::TFuncCoreType::AIV));
  scopeOp->setAttr("hivm.tcore_type",
                   hivm::TCoreTypeAttr::get(ctx, hivm::TCoreType::VECTOR));
  scopeOp->setAttr("hivm.vf_mode",
                   hivm::VFModeAttr::get(ctx, hivm::VFMode::SIMD));
}

LogicalResult TileSimdLowering::inlineCallSite(
    triton::CallOp call, SmallVectorImpl<triton::CallOp> &worklist) {
  auto callee = dyn_cast_or_null<triton::FuncOp>(
      SymbolTable::lookupNearestSymbolFrom(call, call.getCalleeAttr()));
  if (!callee)
    return call.emitOpError("callee is not a tt.func");
  Region &body = callee.getBody();
  if (body.empty())
    return call.emitOpError("callee has no body to inline");
  Block &entry = body.front();
  for (Block &block : llvm::drop_begin(body))
    if (!block.hasNoPredecessors())
      return call.emitOpError("cannot inline a callee with control flow");
  auto ret = dyn_cast<triton::ReturnOp>(entry.getTerminator());
  if (!ret || ret.getNumOperands() != call.getNumResults())
    return call.emitOpError("callee does not return the call's results");

  IRMapping mapping;
  for (auto [argument, operand] :
       llvm::zip(entry.getArguments(), call.getOperands()))
    mapping.map(argument, operand);
  OpBuilder builder(call);
  for (Operation &op : entry.without_terminator()) {
    Operation *cloned = builder.clone(op, mapping);
    if (auto directCall = dyn_cast<triton::CallOp>(cloned))
      worklist.push_back(directCall);
    cloned->walk([&](triton::CallOp nestedCall) {
      if (nestedCall.getOperation() != cloned)
        worklist.push_back(nestedCall);
    });
  }
  for (auto [from, to] : llvm::zip(ret.getOperands(), call.getResults()))
    to.replaceAllUsesWith(mapping.lookupOrDefault(from));
  call.erase();
  return success();
}

LogicalResult TileSimdLowering::inlineCallsInScope() {
  SmallVector<triton::CallOp> worklist;
  scopeOp.walk([&](triton::CallOp call) { worklist.push_back(call); });
  constexpr int kMaxInlinedCalls = 256;
  int inlined = 0;
  while (!worklist.empty()) {
    triton::CallOp call = worklist.pop_back_val();
    if (++inlined > kMaxInlinedCalls)
      return scopeOp.emitError(
          "call inlining exceeded the limit inside a SIMD scope; recursive "
          "calls are not supported");
    if (failed(inlineCallSite(call, worklist)))
      return failure();
  }
  return success();
}

LogicalResult TileSimdLowering::lowerFor(OpBuilder &builder, scf::ForOp forOp,
                                         IRMapping &registers) {
  SmallVector<Value> inits;
  for (Value init : forOp.getInitArgs()) {
    Value mapped = registers.lookupOrNull(init);
    if (isa<RankedTensorType>(init.getType())) {
      auto initOr = getOrMaterializeRegister(init, registers, forOp.getLoc(),
                                             forOp);
      if (failed(initOr))
        return failure();
      mapped = *initOr;
      inits.push_back(mapped);
    } else {
      inits.push_back(mapped ? mapped : init);
    }
  }

  bool ok = true;
  auto newFor = builder.create<scf::ForOp>(
      forOp.getLoc(), registers.lookupOrDefault(forOp.getLowerBound()),
      registers.lookupOrDefault(forOp.getUpperBound()),
      registers.lookupOrDefault(forOp.getStep()), inits,
      [&](OpBuilder &bodyBuilder, Location, Value inductionVar,
          ValueRange iterArgs) {
        IRMapping inner = registers;
        inner.map(forOp.getInductionVar(), inductionVar);
        for (auto [oldArg, newArg] :
             llvm::zip(forOp.getRegionIterArgs(), iterArgs))
          inner.map(oldArg, newArg);

        SmallVector<Operation *> bodyOps;
        for (Operation &bodyOp : forOp.getBody()->without_terminator())
          bodyOps.push_back(&bodyOp);
        bodyBuilder.setInsertionPointToEnd(bodyBuilder.getBlock());
        if (failed(rewriteSequence(bodyBuilder, bodyOps, inner,
                                   /*insertBeforeEachOp=*/false))) {
          ok = false;
          return;
        }
        bodyBuilder.setInsertionPointToEnd(bodyBuilder.getBlock());

        auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
        SmallVector<Value> yields;
        for (Value operand : yield.getResults()) {
          Value mapped = inner.lookupOrNull(operand);
          if (isa<RankedTensorType>(operand.getType())) {
            auto operandOr = getOrMaterializeRegister(operand, inner,
                                                     yield.getLoc(), yield);
            if (failed(operandOr)) {
              ok = false;
              return;
            }
            mapped = *operandOr;
            yields.push_back(mapped);
          } else {
            yields.push_back(mapped ? mapped : operand);
          }
        }
        bodyBuilder.create<scf::YieldOp>(yield.getLoc(), yields);
      });
  if (!ok)
    return failure();
  newFor->setAttrs(forOp->getAttrs());
  for (auto [from, to] : llvm::zip(forOp.getResults(), newFor.getResults()))
    registers.map(from, to);
  return success();
}

LogicalResult TileSimdLowering::lowerLoad(
    OpBuilder &builder, tile::VLoadOp load, IRMapping &registers,
    SmallVectorImpl<Operation *> &replaced) {
  Location loc = load.getLoc();
  Value tile = registers.lookupOrDefault(load->getOperand(0));
  auto memref = getTileType(load, tile, &traceCache);
  if (failed(memref))
    return failure();
  auto tensor = dyn_cast<RankedTensorType>(load.getResult().getType());
  if (!tensor)
    return load.emitOpError("expects a ranked tensor result");
  if (memref->getRank() != tensor.getRank())
    return load.emitOpError()
           << "tile rank " << memref->getRank()
           << " does not match the tensor rank " << tensor.getRank()
           << "; a rank-reduced subview needs a permutation map, which is "
              "not supported yet";
  VectorType regType = toRegisterType(tensor);
  VectorType tileVecType = toTileVectorType(*memref);
  Value zero = getZeroIndex(loc);
  if (memref->getElementType().isInteger(1)) {
    if (load.getIndex())
      return load.emitOpError(
          "predicate tile load takes no index; pld is not a gather");
    if (memref->getRank() != 1)
      return load.emitOpError("predicate tile load requires a rank-1 tile");
    if (!hasContiguousLayout(*memref))
      return load.emitOpError(
          "predicate tile load requires a contiguous tile");
    auto density = getPredicateDensity(*memref);
    if (!density)
      return load.emitOpError()
             << "predicate tile must have 64, 128, or 256 elements "
                "(pb32/pb16/pb8), got "
             << memref->getNumElements();
    LoadDist pattern = LoadDist::NORM;
    int64_t requiredReadBits = 256;
    if (StringAttr dist = load.getDistAttr()) {
      StringRef value = dist.getValue();
      if (value == "NORM") {
        pattern = LoadDist::NORM;
      } else if (value == "US") {
        pattern = LoadDist::US;
      } else if (value == "DS") {
        pattern = LoadDist::DS;
        requiredReadBits = 512;
      } else {
        return load.emitOpError()
               << "predicate tile load only supports NORM, US, or DS dist "
                  "hints";
      }
    }
    if (failed(checkRegisterReadable(load, tile, *memref, requiredReadBits,
                                     &traceCache)))
      return failure();
    SmallVector<Value> indices{zero};
    auto read = builder.create<VFLoadOp>(
        loc, regType, LoadDistAttr::get(load.getContext(), pattern), tile,
        ValueRange(indices));
    read->setAttr("functionType",
                  FunctionDistTypeAttr::get(load.getContext(), *density));
    registers.map(load.getResult(), read.getResult(0));
    replaced.push_back(load);
    return success();
  }
  if (Value logicalIndex = load.getIndex()) {
    if (load.getDistAttr())
      return load.emitOpError("a dist hint cannot be combined with an indexed load");
    if (memref->getRank() != 1)
      return load.emitOpError(
          "indexed load (gather) requires a rank-1 tile; flatten the view first");
    if (!hasContiguousLayout(*memref))
      return load.emitOpError(
          "indexed load (gather) on a strided tile is not supported; use a "
          "contiguous tile instead");
    int64_t elemBits = memref->getElementTypeBitWidth();
    if (elemBits != 16 && elemBits != 32)
      return load.emitOpError(
          "gather supports 16- and 32-bit element types only");
    if (memref->getNumElements() * elemBits != kVectorRegisterBits)
      return load.emitOpError(
          "gather requires a full-register tile; sub-register gathers are "
          "not supported yet");
    auto indexOr =
        getOrMaterializeRegister(logicalIndex, registers, loc, load);
    if (failed(indexOr))
      return failure();
    Value indexVector = *indexOr;
    int64_t expectedIndexBits = elemBits == 16 ? 16 : 32;
    auto indexVecType = dyn_cast<VectorType>(indexVector.getType());
    if (!indexVecType || indexVecType.getRank() != 1 ||
        indexVecType.getElementTypeBitWidth() != expectedIndexBits ||
        indexVecType.getNumElements() != regType.getNumElements() ||
        indexVecType.getNumElements() * expectedIndexBits !=
            kVectorRegisterBits)
      return load.emitOpError()
             << "gather requires a full-register i" << expectedIndexBits
             << " index vector matching the tile lanes";
    Value passthrough = getZeroVector(loc, regType);
    Value mask = getAllTrueGatherMask(loc, regType.getNumElements());
    Value gathered = builder.create<vector::GatherOp>(
        loc, regType, tile, ValueRange{zero}, indexVector, mask, passthrough);
    registers.map(load.getResult(), gathered);
    replaced.push_back(load);
    return success();
  }
  if (!hasContiguousLayout(*memref))
    return load.emitOpError(
        "strided tile loads are not supported yet; copy the tile contiguously "
        "or express it as an explicit rank-1 gather");
  const DistInfo *distInfo = nullptr;
  if (StringAttr dist = load.getDistAttr()) {
    auto resolved = resolveDistHint(load, *memref, dist, DistSide::Load);
    if (failed(resolved))
      return failure();
    distInfo = *resolved;
  }
  if (failed(checkRegisterReadable(load, tile, *memref,
                                   requiredLoadReadableBits(distInfo),
                                   &traceCache)))
    return failure();
  Value padding = getZeroScalar(loc, tensor.getElementType());
  SmallVector<Value> indices(memref->getRank(), zero);
  if (distInfo) {
    auto read = builder.create<VFLoadOp>(loc, regType, tile, ValueRange(indices));
    read.setPattern(*distInfo->loadPattern);
    registers.map(load.getResult(), read.getResult(0));
    replaced.push_back(load);
    return success();
  }
  SmallVector<bool> inBounds(tileVecType.getRank(), true);
  auto read = builder.create<vector::TransferReadOp>(
      loc, tileVecType, tile, indices, padding, ArrayRef<bool>(inBounds));
  Value registerValue =
      asFlatVector(builder, loc, read.getResult(), regType);
  registers.map(load.getResult(), registerValue);
  replaced.push_back(load);
  return success();
}

LogicalResult TileSimdLowering::lowerStore(
    OpBuilder &builder, tile::VStoreOp store, IRMapping &registers,
    SmallVectorImpl<Operation *> &replaced) {
  Location loc = store.getLoc();
  Value tile = registers.lookupOrDefault(store->getOperand(0));
  auto memref = getTileType(store, tile, &traceCache);
  if (failed(memref))
    return failure();
  Value logical = store.getValue();
  Value value;
  if (isa<RankedTensorType>(logical.getType())) {
    auto resolved = getOrMaterializeRegister(logical, registers, loc, store);
    if (failed(resolved))
      return failure();
    value = *resolved;
  } else {
    value = registers.lookupOrDefault(logical);
  }
  VectorType tileVecType = toTileVectorType(*memref);
  if (memref->getElementType().isInteger(1)) {
    if (store.getIndex())
      return store.emitOpError("predicate tile store takes no index");
    if (store.getMask())
      return store.emitOpError(
          "predicate tile store is unmasked and takes no mask");
    if (!isa<RankedTensorType>(logical.getType()) ||
        !isa<VectorType>(value.getType()))
      return store.emitOpError(
          "predicate tile store requires a predicate tensor value");
    if (memref->getRank() != 1)
      return store.emitOpError("predicate tile store requires a rank-1 tile");
    if (!hasContiguousLayout(*memref))
      return store.emitOpError(
          "predicate tile store requires a contiguous tile");
    auto density = getPredicateDensity(*memref);
    if (!density)
      return store.emitOpError()
             << "predicate tile must have 64, 128, or 256 elements "
                "(pb32/pb16/pb8), got "
             << memref->getNumElements();
    if (StringAttr dist = store.getDistAttr()) {
      if (dist.getValue() != "NORM_B8")
        return store.emitOpError()
               << "predicate tile store only supports NORM_B8 or no dist "
                  "hint";
    }
    Value stored = asTileVector(builder, loc, value, tileVecType);
    Value predicate = getAllTruePredicate(loc, tileVecType, density);
    SmallVector<Value> indices{getZeroIndex(loc)};
    auto masked = builder.create<VFMaskedStoreOp>(
        loc, StoreDist::NORM_B8, tile, ValueRange(indices), predicate, stored);
    masked->setAttr("functionType",
                    FunctionDistTypeAttr::get(store.getContext(), *density));
    replaced.push_back(store);
    return success();
  }
  // Materialize scalar operands lazily: a plain scalar ONEPT store only
  // needs the tile-shaped broadcast for its transfer_write, while scatter and
  // dist-hinted stores use the one-lane flat vector form.
  Value scalarOrVector = value;
  auto getFlatValue = [&]() -> Value {
    if (isa<VectorType>(scalarOrVector.getType()))
      return scalarOrVector;
    return builder.create<vector::BroadcastOp>(
        loc, VectorType::get({1}, memref->getElementType()), scalarOrVector);
  };
  auto getTileValue = [&]() -> Value {
    if (!isa<VectorType>(scalarOrVector.getType()))
      return builder.create<vector::BroadcastOp>(loc, tileVecType,
                                                  scalarOrVector);
    return asTileVector(builder, loc, scalarOrVector, tileVecType);
  };
  Value mask;
  if (Value logicalMask = store.getMask()) {
    auto maskOr =
        getOrMaterializeRegister(logicalMask, registers, loc, store);
    if (failed(maskOr))
      return failure();
    mask = *maskOr;
    VectorType tileMaskType =
        VectorType::get(tileVecType.getShape(), builder.getI1Type());
    if (mask.getType() != tileMaskType)
      mask = builder.create<vector::ShapeCastOp>(loc, tileMaskType, mask);
  }
  Value zero = getZeroIndex(loc);
  SmallVector<Value> indices(memref->getRank(), zero);
  if (Value logicalIndex = store.getIndex()) {
    if (store.getDistAttr())
      return store.emitOpError("a dist hint cannot be combined with an indexed store");
    if (memref->getRank() != 1)
      return store.emitOpError(
          "indexed store (scatter) requires a rank-1 tile; flatten the view first");
    if (!hasContiguousLayout(*memref))
      return store.emitOpError(
          "indexed store (scatter) on a strided tile is not supported; use a "
          "contiguous tile instead");
    auto indexOr =
        getOrMaterializeRegister(logicalIndex, registers, loc, store);
    if (failed(indexOr))
      return failure();
    Value indexVector = *indexOr;
    Value flatValue = getFlatValue();
    auto flatType = dyn_cast<VectorType>(flatValue.getType());
    if (!flatType || flatType.getElementTypeBitWidth() != 32)
      return store.emitOpError("scatter supports 32-bit element types on Ascend 950");
    int64_t laneCount = flatType.getNumElements();
    if (laneCount * 32 != kVectorRegisterBits)
      return store.emitOpError("scatter requires a full register of data");
    VectorType predicateType = VectorType::get({laneCount}, builder.getI1Type());
    if (indexVector.getType() != VectorType::get({laneCount}, builder.getI32Type()))
      return store.emitOpError("scatter expects i32 lane indices for a 32-bit element");
    Value predicate = mask;
    if (!predicate)
      predicate = getAllTruePredicate(loc, predicateType);
    else if (predicate.getType() != predicateType)
      predicate = builder.create<vector::ShapeCastOp>(loc, predicateType, predicate);
    builder.create<VFScatterOp>(loc, tile, indices, indexVector, predicate, flatValue);
    replaced.push_back(store);
    return success();
  }
  SmallVector<bool> inBounds(tileVecType.getRank(), true);
  if (auto dist = store.getDistAttr()) {
    auto resolved = resolveDistHint(store, *memref, dist, DistSide::Store);
    if (failed(resolved))
      return failure();
    const DistInfo *distInfo = *resolved;
    Value flatValue = getFlatValue();
    int64_t laneCount = cast<VectorType>(flatValue.getType()).getNumElements();
    VectorType flatMaskType = VectorType::get({laneCount}, builder.getI1Type());
    Value predicate = mask;
    if (!predicate)
      predicate = getAllTruePredicate(loc, flatMaskType);
    else if (predicate.getType() != flatMaskType)
      predicate = builder.create<vector::ShapeCastOp>(loc, flatMaskType, predicate);
    auto masked = builder.create<VFMaskedStoreOp>(
        loc, tile, ValueRange(indices), predicate, flatValue);
    masked.setPattern(*distInfo->storePattern);
    replaced.push_back(store);
    return success();
  }
  Value tileValue = getTileValue();
  vector::TransferWriteOp write =
      mask ? builder.create<vector::TransferWriteOp>(
                 loc, tileValue, tile, indices,
                 AffineMapAttr::get(AffineMap::getMinorIdentityMap(
                     memref->getRank(), tileVecType.getRank(),
                     builder.getContext())),
                 mask, builder.getBoolArrayAttr(inBounds))
           : builder.create<vector::TransferWriteOp>(
                 loc, tileValue, tile, indices, ArrayRef<bool>(inBounds));
  (void)write;
  replaced.push_back(store);
  return success();
}

LogicalResult TileSimdLowering::lowerReduce(OpBuilder &builder,
                                            triton::ReduceOp reduce,
                                            IRMapping &registers) {
  Location loc = reduce.getLoc();
  if (reduce->getNumOperands() != 1 || reduce->getNumResults() != 1)
    return reduce.emitOpError("only a single-operand, single-result reduction is "
                              "supported");
  auto inputOr = getOrMaterializeRegister(reduce->getOperand(0), registers,
                                          loc, reduce);
  if (failed(inputOr))
    return failure();
  Value input = *inputOr;
  auto sourceTensor =
      dyn_cast<RankedTensorType>(reduce->getOperand(0).getType());
  Type resultType = reduce->getResult(0).getType();
  auto vectorType = dyn_cast<VectorType>(input.getType());
  if (!sourceTensor || sourceTensor.getRank() != 1 ||
      isa<RankedTensorType>(resultType) || reduce.getAxis() != 0 ||
      !vectorType || vectorType.getRank() != 1)
    return reduce.emitOpError(
        "only a full reduction of a rank-one tile to a scalar is "
        "supported; partial reductions are not implemented");
  auto combining = getCombiningKind(reduce.getSingleCombiner());
  if (!combining)
    return reduce.emitOpError(
        "unsupported reduction; expected add/max/min/xor (mul/and/or are "
        "not lowered by the AVE reduction pipeline)");
  Value reduced = builder.create<vector::ReductionOp>(loc, *combining, input);
  registers.map(reduce->getResult(0), reduced);
  return success();
}

LogicalResult TileSimdLowering::lowerJoinSplit(OpBuilder &builder, Operation *op,
                                               IRMapping &registers) {
  Location loc = op->getLoc();
  if (auto join = dyn_cast<triton::JoinOp>(op)) {
    auto lhsOr = getOrMaterializeRegister(join.getLhs(), registers, loc, join);
    if (failed(lhsOr))
      return failure();
    auto rhsOr = getOrMaterializeRegister(join.getRhs(), registers, loc, join);
    if (failed(rhsOr))
      return failure();
    registers.map(join.getResult(),
                  builder.create<vector::InterleaveOp>(loc, *lhsOr, *rhsOr));
    return success();
  }
  auto split = cast<triton::SplitOp>(op);
  auto srcOr = getOrMaterializeRegister(split.getSrc(), registers, loc, split);
  if (failed(srcOr))
    return failure();
  auto deinterleaved =
      builder.create<vector::DeinterleaveOp>(loc, *srcOr);
  registers.map(split.getOutLHS(), deinterleaved.getResult(0));
  registers.map(split.getOutRHS(), deinterleaved.getResult(1));
  return success();
}

LogicalResult TileSimdLowering::lowerBroadcast(OpBuilder &builder,
                                               triton::BroadcastOp broadcast,
                                               IRMapping &registers) {
  Location loc = broadcast.getLoc();
  auto srcTensor = dyn_cast<RankedTensorType>(broadcast.getSrc().getType());
  auto dstTensor = dyn_cast<RankedTensorType>(broadcast.getResult().getType());
  if (!srcTensor || !dstTensor)
    return broadcast.emitOpError("broadcast expects ranked tensor types");
  auto srcOr =
      getOrMaterializeRegister(broadcast.getSrc(), registers, loc, broadcast);
  if (failed(srcOr))
    return failure();
  VectorType srcTile =
      VectorType::get(srcTensor.getShape(), srcTensor.getElementType());
  VectorType dstTile =
      VectorType::get(dstTensor.getShape(), dstTensor.getElementType());
  VectorType regType = toRegisterType(dstTensor);
  Value shapedSrc = asTileVector(builder, loc, *srcOr, srcTile);
  Value broadcasted =
      builder.create<vector::BroadcastOp>(loc, dstTile, shapedSrc);
  Value flat = asFlatVector(builder, loc, broadcasted, regType);
  registers.map(broadcast.getResult(), flat);
  return success();
}

LogicalResult TileSimdLowering::lowerSplat(OpBuilder &builder,
                                           triton::SplatOp splat,
                                           IRMapping &registers) {
  auto tensor = dyn_cast<RankedTensorType>(splat.getType());
  if (!tensor)
    return splat.emitOpError("expects a ranked tensor result");
  Value broadcast = builder.create<vector::BroadcastOp>(
      splat.getLoc(), toRegisterType(tensor),
      registers.lookupOrDefault(splat.getSrc()));
  registers.map(splat.getResult(), broadcast);
  return success();
}

LogicalResult TileSimdLowering::lowerConstant(OpBuilder &builder,
                                              arith::ConstantOp constant,
                                              IRMapping &registers) {
  if (!isa<RankedTensorType>(constant.getType()))
    return success();
  Value materialized =
      materializeRegisterConstant(builder, constant.getLoc(), constant);
  if (!materialized)
    return constant.emitOpError("expects a dense tensor constant");
  registers.map(constant.getResult(), materialized);
  return success();
}

LogicalResult TileSimdLowering::lowerMakeRange(OpBuilder &builder,
                                               triton::MakeRangeOp range,
                                               IRMapping &registers) {
  Value indexVector =
      materializeMakeRange(builder, range.getLoc(), range);
  if (!indexVector)
    return range.emitOpError("expects a dense ranked lane-index result");
  registers.map(range.getResult(), indexVector);
  return success();
}

LogicalResult TileSimdLowering::lowerShapeChange(OpBuilder &builder,
                                                 Operation *op,
                                                 IRMapping &registers) {
  Location loc = op->getLoc();
  if (auto expand = dyn_cast<triton::ExpandDimsOp>(op)) {
    auto srcOr =
        getOrMaterializeRegister(expand.getSrc(), registers, loc, expand);
    if (failed(srcOr))
      return failure();
    registers.map(expand.getResult(), *srcOr);
    return success();
  }
  auto reshape = cast<triton::ReshapeOp>(op);
  auto srcOr =
      getOrMaterializeRegister(reshape.getSrc(), registers, loc, reshape);
  if (failed(srcOr))
    return failure();
  registers.map(reshape.getResult(), *srcOr);
  return success();
}

LogicalResult TileSimdLowering::lowerPureScalar(OpBuilder &builder,
                                                Operation *op,
                                                IRMapping &registers,
                                                bool insertBeforeEachOp) {
  StringRef dialect = op->getName().getDialect()->getNamespace();
  if (dialect != "arith" && dialect != "memref")
    return op->emitOpError()
           << "unsupported scalar operation in a SIMD scope (only arith/memref "
              "scalar ops are supported): '"
           << op->getName() << "'";
  if (!insertBeforeEachOp) {
    Operation *clone = op->clone();
    SmallVector<Value> clonedOperands;
    clonedOperands.reserve(op->getNumOperands());
    for (Value operand : op->getOperands())
      clonedOperands.push_back(registers.lookupOrDefault(operand));
    clone->setOperands(clonedOperands);
    builder.insert(clone);
    for (auto [from, to] : llvm::zip(op->getResults(), clone->getResults()))
      registers.map(from, to);
  } else {
    SmallVector<Value> operands;
    operands.reserve(op->getNumOperands());
    for (Value operand : op->getOperands())
      operands.push_back(registers.lookupOrDefault(operand));
    op->setOperands(operands);
  }
  return success();
}

LogicalResult TileSimdLowering::lowerElementwise(OpBuilder &builder,
                                                 Operation *op,
                                                 IRMapping &registers) {
  Location loc = op->getLoc();
  SmallVector<Value> operands;
  operands.reserve(op->getNumOperands());
  for (Value operand : op->getOperands()) {
    if (isa<RankedTensorType>(operand.getType())) {
      auto mapped =
          getOrMaterializeRegister(operand, registers, loc, op);
      if (failed(mapped))
        return failure();
      operands.push_back(*mapped);
    } else {
      operands.push_back(registers.lookupOrDefault(operand));
    }
  }
  Operation *clone = op->clone();
  clone->setOperands(operands);
  for (Value result : clone->getResults()) {
    if (auto tensor = dyn_cast<RankedTensorType>(result.getType()))
      result.setType(toRegisterType(tensor));
  }
  builder.insert(clone);
  for (auto [from, to] : llvm::zip(op->getResults(), clone->getResults()))
    registers.map(from, to);
  return success();
}

LogicalResult TileSimdLowering::rewriteSequence(OpBuilder &builder,
                                                ArrayRef<Operation *> ops,
                                                IRMapping &registers,
                                                bool insertBeforeEachOp) {
  SmallVector<Operation *> replaced;
  for (Operation *op : ops) {
    if (isa<scope::ReturnOp, scf::YieldOp>(op))
      continue;
    if (insertBeforeEachOp)
      builder.setInsertionPoint(op);
    Location loc = op->getLoc();

    bool hasTensorResult = llvm::any_of(op->getResultTypes(), [](Type type) {
      return isa<RankedTensorType>(type);
    });
    bool isControlFlow = isa<scf::ForOp>(op);
    if (!hasTensorResult &&
        !isa<tile::VStoreOp, triton::ReduceOp>(op) && !isControlFlow) {
      bool isKeptScalar = op->getNumRegions() == 0 &&
                          op->getNumSuccessors() == 0 &&
                          isMemoryEffectFree(op);
      if (isKeptScalar) {
        if (failed(lowerPureScalar(builder, op, registers,
                                   insertBeforeEachOp)))
          return failure();
        continue;
      }
      return op->emitOpError("unsupported operation in a SIMD scope: it produces "
                             "no tensor and is not address arithmetic");
    }

    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      if (failed(lowerFor(builder, forOp, registers)))
        return failure();
      replaced.push_back(op);
      continue;
    }
    if (auto load = dyn_cast<tile::VLoadOp>(op)) {
      if (failed(lowerLoad(builder, load, registers, replaced)))
        return failure();
      continue;
    }
    if (auto store = dyn_cast<tile::VStoreOp>(op)) {
      if (failed(lowerStore(builder, store, registers, replaced)))
        return failure();
      continue;
    }
    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
      if (failed(lowerConstant(builder, constant, registers)))
        return failure();
      if (isa<RankedTensorType>(constant.getType()))
        replaced.push_back(op);
      continue;
    }
    if (auto range = dyn_cast<triton::MakeRangeOp>(op)) {
      if (failed(lowerMakeRange(builder, range, registers)))
        return failure();
      replaced.push_back(op);
      continue;
    }
    if (auto broadcast = dyn_cast<triton::BroadcastOp>(op)) {
      if (failed(lowerBroadcast(builder, broadcast, registers)))
        return failure();
      replaced.push_back(op);
      continue;
    }
    if (auto splat = dyn_cast<triton::SplatOp>(op)) {
      if (failed(lowerSplat(builder, splat, registers)))
        return failure();
      replaced.push_back(op);
      continue;
    }
    if (auto reduce = dyn_cast<triton::ReduceOp>(op)) {
      if (failed(lowerReduce(builder, reduce, registers)))
        return failure();
      replaced.push_back(op);
      continue;
    }
    if (isa<triton::JoinOp, triton::SplitOp>(op)) {
      if (failed(lowerJoinSplit(builder, op, registers)))
        return failure();
      replaced.push_back(op);
      continue;
    }
    if (isa<triton::ExpandDimsOp, triton::ReshapeOp>(op)) {
      if (failed(lowerShapeChange(builder, op, registers)))
        return failure();
      replaced.push_back(op);
      continue;
    }
    if (isa<arith::MaxNumFOp, arith::MinNumFOp>(op))
      return op->emitOpError(
          "maxnumf/minnumf is not supported by the AVE register lowering; use "
          "tl.maximum/minimum(..., propagate_nan=tl.PropagateNan.ALL) or "
          "tl.where");
    if (!isRegisterElementwise(op))
      return op->emitOpError("unsupported operation in a SIMD scope");
    if (failed(lowerElementwise(builder, op, registers)))
      return failure();
    replaced.push_back(op);
  }
  if (insertBeforeEachOp)
    for (Operation *op : llvm::reverse(replaced))
      op->erase();
  return success();
}

LogicalResult TileSimdLowering::lowerBody() {
  if (!scopeOp.getRegion().hasOneBlock())
    return scopeOp.emitError("a SIMD scope must have a single block");
  entryBlock = &scopeOp.getRegion().front();
  SmallVector<Operation *> original;
  for (Operation &op : *entryBlock)
    original.push_back(&op);
  OpBuilder builder(entryBlock, entryBlock->begin());
  IRMapping registers;
  return rewriteSequence(builder, original, registers,
                         /*insertBeforeEachOp=*/true);
}

LogicalResult TileSimdLowering::run() {
  if (scopeOp.getNumResults() != 0)
    return scopeOp.emitError("a SIMD scope cannot yield values; "
                             "write them out with tle.vstore");
  if (failed(inlineCallsInScope()))
    return failure();
  if (failed(lowerBody()))
    return failure();
  insertStoreLoadBarriers(*entryBlock);
  markVectorFunction();
  scopeOp->setAttr("tle.simd.lowered", UnitAttr::get(scopeOp.getContext()));
  return success();
}

} // namespace mlir::triton::simd_scope
