// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#include "evas/Conversion/TritonToEvas/TritonToEvasPipeline.h"
#include "evas/Conversion/StructuredToMemref/StructuredToMemref.h"
#include "evas/Conversion/UnstructuredMemory/UnstructuredMemory.h"

#include "evas/Transform/Linalg/Passes.h"
#include "evas/Transform/Triton/Passes.h"
#include "mlir/Conversion/ControlFlowToSCF/ControlFlowToSCF.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "triton-shared/Conversion/TritonPtrToMemref/TritonPtrToMemref.h"
#include "triton-shared/Conversion/TritonToStructured/TritonToStructured.h"
#include "triton-shared/Conversion/TritonToUnstructured/TritonToUnstructured.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::evas {

namespace {
// Keep unsupported input away from FLIR's pointer rewriting: the pinned
// version can create invalid pointer types for atomic operations. Do not fall
// back to a different frontend or approximate atomic operations with
// loads/stores.
struct VerifyEvasFLIRInputPass
    : PassWrapper<VerifyEvasFLIRInputPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyEvasFLIRInputPass)

  StringRef getArgument() const final { return "evas-verify-flir-input"; }
  StringRef getDescription() const final {
    return "Diagnose unsupported EVAS atomic and scalar memory inputs";
  }

  void runOnOperation() override {
    auto result = getOperation().walk([](Operation *op) {
      StringRef name = op->getName().getStringRef();
      if (name == "tt.atomic_rmw" || name == "tt.atomic_cas" ||
          name == "tts.indexed_atomic_rmw" || name == "tts.atomic_cas") {
        op->emitError(
            "EVAS FLIR does not support atomic operations yet; "
            "SDK lowering preserving memory semantics and scope is required");
        return WalkResult::interrupt();
      }
      Type accessType;
      if (auto load = dyn_cast<triton::LoadOp>(op))
        accessType = load.getType();
      if (auto store = dyn_cast<triton::StoreOp>(op))
        accessType = store.getValue().getType();
      if (accessType) {
        if (auto tensor = dyn_cast<RankedTensorType>(accessType)) {
          if (tensor.getElementType().isInteger(64)) {
            op->emitError("EVAS SDK does not preserve i64 tensor memory "
                          "values; its type conversion narrows memref<...xi64> "
                          "to 32-bit element strides");
            return WalkResult::interrupt();
          }
        } else {
          if (accessType.isInteger(64)) {
            op->emitError("EVAS SDK does not preserve i64 scalar memory "
                          "values; its scalar type conversion narrows them to "
                          "i32");
            return WalkResult::interrupt();
          }
          if (accessType.isInteger(1)) {
            op->emitError(
                "EVAS FLIR does not support scalar i1 pointer storage; "
                "use byte storage with an explicit boolean comparison");
            return WalkResult::interrupt();
          }
        }
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};

static PassRegistration<VerifyEvasFLIRInputPass> verifyFLIRInput;

// FLIR e64025a rewrites ptr_to_int's operand while iterating its source's
// use-list. Give each such cast an equivalent, private zero-offset pointer so
// that rewriting that use cannot skip other users of the original pointer.
// This must immediately precede TritonToUnstructured: CSE/canonicalization
// would merge/fold the aliases. Later cleanup removes the redundant additions.
struct IsolateEvasPtrToIntPass
    : PassWrapper<IsolateEvasPtrToIntPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(IsolateEvasPtrToIntPass)

  StringRef getArgument() const final { return "evas-isolate-ptr-to-int"; }
  StringRef getDescription() const final {
    return "Isolate shared pointer-to-integer uses before FLIR traversal";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, triton::TritonDialect>();
  }
  void runOnOperation() override {
    getOperation().walk([](triton::PtrToIntOp cast) {
      Value source = cast.getSrc();
      if (source.hasOneUse())
        return;
      OpBuilder builder(cast);
      Type offsetType = builder.getI32Type();
      if (auto tensor = dyn_cast<RankedTensorType>(source.getType()))
        offsetType = RankedTensorType::get(tensor.getShape(), offsetType,
                                           tensor.getEncoding());
      Value zero = builder.create<arith::ConstantOp>(
          cast.getLoc(), builder.getZeroAttr(offsetType));
      Value alias = builder.create<triton::AddPtrOp>(
          cast.getLoc(), source.getType(), source, zero);
      cast->setOperand(0, alias);
    });
  }
};
static PassRegistration<IsolateEvasPtrToIntPass> isolatePtrToInt;
} // namespace

void buildTritonToEvasPipeline(OpPassManager &pm) {
  // 1. Validate inputs, legalize Triton shapes/pointers, and extract
  // structured memory accesses.
  pm.addPass(std::make_unique<VerifyEvasFLIRInputPass>());
  pm.addPass(createLegalizeTritonOpsPass());
  pm.addPass(createNormalizePointerTypesPass());
  pm.addPass(triton::createTritonToStructuredPass());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());

  // 2. Normalize pointer control flow and lower remaining unstructured memory.
  pm.addPass(createNormalizeTritonPatternsPass());
  pm.addPass(std::make_unique<IsolateEvasPtrToIntPass>());
  pm.addPass(triton::createTritonToUnstructuredPass());
  // Re-prove narrowed i64 index expressions produced by unstructured pointer
  // lowering before byte-buffer views and named-op conversion consume them.
  pm.addPass(createNormalizeTritonPatternsPass());

  // 3. Infer byte-buffer views while comparisons are still explicit, then lower
  // compute (including EVAS TopK) to named Linalg/Kernel ops.
  pm.addPass(createLowerByteBufferViewsPass());
  pm.addPass(createTritonComputeToNamedOpsPass());
  pm.addPass(createEliminateInverseTransposesPass());
  pm.addPass(createCanonicalizerPass());

  // 4. Lower unstructured and structured memory to memrefs and reconcile casts.
  pm.addPass(createLowerUnstructuredMemoryPass());
  pm.addPass(createEvasStructuredToMemrefPass());
  pm.addPass(bufferization::createEmptyTensorToAllocTensorPass());
  pm.addPass(triton::createTritonPtrToMemrefPass());
  pm.addPass(createReconcileUnrealizedCastsPass());

  // 5. Lift control flow, clean up, and adapt/verify the SDK boundary.
  pm.addPass(createLiftControlFlowToSCFPass());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createPrepareSDKInputPass());
  pm.addPass(createVerifyEvasPointerBoundaryPass());
}

void registerTritonToEvasPipeline() {
  PassPipelineRegistration<>(
      "triton-to-evas", "Lower Triton IR through FLIR and EVAS backend passes",
      [](OpPassManager &pm) { buildTritonToEvasPipeline(pm); });
}

} // namespace mlir::triton::evas
