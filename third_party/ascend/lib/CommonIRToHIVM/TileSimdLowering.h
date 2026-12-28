//===- TileSimdLowering.h - CommonIR SIMD scope lowering --------*- C++ -*-===//

#ifndef TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_LOWERING_H
#define TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_LOWERING_H

#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "TileSimdUtils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include <optional>

namespace mlir::triton::simd_scope {

/// Lowers one explicit SIMD `scope.scope` region in place: rewrites the tensor
/// chain to register vector ops, rebuilds loops, inserts VST_VLD barriers, and
/// marks the scope for outlining. The class owns per-scope lowering state and
/// reusable constants so the dispatcher stays focused on operation forms.
class TileSimdLowering {
public:
  explicit TileSimdLowering(scope::ScopeOp scopeOp) : scopeOp(scopeOp) {}
  LogicalResult run();

private:
  LogicalResult inlineCallsInScope();
  LogicalResult inlineCallSite(triton::CallOp call,
                               SmallVectorImpl<triton::CallOp> &worklist);
  LogicalResult lowerBody();
  LogicalResult rewriteSequence(OpBuilder &builder, ArrayRef<Operation *> ops,
                                IRMapping &registers,
                                bool insertBeforeEachOp);
  LogicalResult lowerFor(OpBuilder &builder, scf::ForOp forOp,
                         IRMapping &registers);
  LogicalResult lowerLoad(OpBuilder &builder, tile::VLoadOp load,
                          IRMapping &registers,
                          SmallVectorImpl<Operation *> &replaced);
  LogicalResult lowerStore(OpBuilder &builder, tile::VStoreOp store,
                           IRMapping &registers,
                           SmallVectorImpl<Operation *> &replaced);
  LogicalResult lowerReduce(OpBuilder &builder, triton::ReduceOp reduce,
                            IRMapping &registers);
  LogicalResult lowerJoinSplit(OpBuilder &builder, Operation *op,
                               IRMapping &registers);
  LogicalResult lowerBroadcast(OpBuilder &builder, triton::BroadcastOp broadcast,
                               IRMapping &registers);
  LogicalResult lowerSplat(OpBuilder &builder, triton::SplatOp splat,
                           IRMapping &registers);
  LogicalResult lowerConstant(OpBuilder &builder, arith::ConstantOp constant,
                              IRMapping &registers);
  LogicalResult lowerMakeRange(OpBuilder &builder, triton::MakeRangeOp range,
                               IRMapping &registers);
  LogicalResult lowerShapeChange(OpBuilder &builder, Operation *op,
                                 IRMapping &registers);
  LogicalResult lowerPureScalar(OpBuilder &builder, Operation *op,
                                IRMapping &registers,
                                bool insertBeforeEachOp);
  LogicalResult lowerElementwise(OpBuilder &builder, Operation *op,
                                 IRMapping &registers);

  Value materializeRegisterConstant(OpBuilder &builder, Location loc,
                                    arith::ConstantOp constant);
  Value materializeMakeRange(OpBuilder &builder, Location loc,
                             triton::MakeRangeOp range);
  FailureOr<Value> getOrMaterializeRegister(Value logical,
                                            IRMapping &registers, Location loc,
                                            Operation *consumer);
  Value asTileVector(OpBuilder &builder, Location loc, Value value,
                     VectorType tileType);
  Value asFlatVector(OpBuilder &builder, Location loc, Value value,
                     VectorType flatType);
  void markVectorFunction();

  // Reusable scope-level constants (inserted at the entry block head so they
  // dominate rebuilt loop bodies as well).
  Value getZeroIndex(Location loc);
  Value getZeroScalar(Location loc, Type type);
  Value getZeroVector(Location loc, VectorType type);
  Value getAllTrueGatherMask(Location loc, int64_t lanes);
  Value getAllTruePredicate(
      Location loc, VectorType type,
      std::optional<hivmave::FunctionDistType> density = std::nullopt);

  scope::ScopeOp scopeOp;
  Block *entryBlock = nullptr;
  MemRefTraceCache traceCache;
  DenseMap<Value, Value> materializedConstants;
  Value zeroIndex;
  DenseMap<Type, Value> zeroScalars;
  DenseMap<Type, Value> zeroVectors;
  DenseMap<int64_t, Value> allTrueMasks;
  DenseMap<Type, Value> allTruePredicates;
  DenseMap<Type, Value> allTrueDensityPredicates;
};

} // namespace mlir::triton::simd_scope

#endif // TRITON_ASCEND_COMMONIRTOHIVM_TILESIMD_LOWERING_H
