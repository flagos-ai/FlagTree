#ifndef TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_DIALECT_TRITONILUVATARGPU_UTILITY_COMMONUTILS_H_
#define TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_DIALECT_TRITONILUVATARGPU_UTILITY_COMMONUTILS_H_

#include "Dialect/TritonILUVATARGPU/IR/CorexCapabilities.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/OpInterfaces.h"
#include "triton/Tools/LinearLayout.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir::triton::ILUVATAR {
using ElemLocationKey = SmallVector<std::pair<StringAttr, int32_t>>;

// Whether this generation's default SME tile format can supply ordinary
// register readers. Special formats (e.g. CQ row swizzling) need separate
// checks.
bool supportsOrdinarySmeReaders(gpu::CorexGeneration generation,
                                Type elementType);

// Check load-user eligibility, including the MR mixed-transpose policy.
// The load result must be a ranked tensor; pointer element types are permitted.
bool canUseSmeForLoadUsers(Value value, bool hasMask, int computeCapability);

SmallVector<scf::ForOp> getLeafForOps(triton::FuncOp funcOp);

// [FIXME LL] Kill this function
SmallVector<unsigned> getShapePerCTATile(RankedTensorType tensorTy);

// Build element coordinates for a given register ID.
// All other hardware dimensions (lane, warp, block) are set to 0.
ElemLocationKey getElemCoordinatesFromRegisters(LinearLayout ll, unsigned regId,
                                                MLIRContext *ctx);

// Extract register ID from element coordinates.
// Returns std::nullopt if non-register dimensions are non-zero.
std::optional<int> getRegFromCoordinates(LinearLayout ll,
                                         ElemLocationKey coordinates,
                                         MLIRContext *ctx);

} // namespace mlir::triton::ILUVATAR

namespace mlir::LLVM::ILUVATAR {

struct DotChainInfo {
  bool isHeadDot = false;
  bool useAsA = false;
  bool useAsB = false;
  bool isTailDot = false;
  bool defAsA = false;
  bool defAsB = false;
};

// Visit the next dots reached through pure data operations and scf.for/scf.if
// values, stopping at each dot (including a C-only use). The reached value
// identifies the exact A/B/C operand. This is dataflow, not layout legality.
void walkFirstDotUsers(
    Value value,
    llvm::function_ref<void(mlir::triton::DotOpInterface, Value)> callback);

// Analyze direct dot-chain relationships, preserving structured-control-flow
// result slots and loop-carried values.
void analyzeDotChain(mlir::triton::DotOpInterface dotOp, DotChainInfo &info);

// Check if the result of this tl.dot is used as opA or opB of another tl.dot.
bool isChainDotHead(mlir::triton::DotOpInterface dotOp, unsigned opIdx = 0);

// Check if an operand of this tl.dot comes from another tl.dot.
bool isChainDotTail(mlir::triton::DotOpInterface dotOp);

} // namespace mlir::LLVM::ILUVATAR

#endif // TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_DIALECT_TRITONILUVATARGPU_UTILITY_COMMONUTILS_H_
