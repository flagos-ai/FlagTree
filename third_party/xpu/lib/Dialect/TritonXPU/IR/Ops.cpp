#include "triton/Dialect/TritonXPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
namespace triton {
namespace xpu {
// // -- MakeRangeOp --
// OpFoldResult MakeRangeOp::fold(FoldAdaptor adaptor) {
//   // make_range(start, start + 1) -> constant(start)
//   if (adaptor.getStart() + 1 == adaptor.getEnd()) {
//     auto shapedType = cast<ShapedType>(getType());
//     return SplatElementsAttr::get(shapedType, adaptor.getStartAttr());
//   }
//   return {};
// }

LogicalResult MakeRangeOp::verify() {
  int64_t start = getStartAttr().getInt();
  int64_t end = getEndAttr().getInt();
  if (start > end) {
    return this->emitOpError() << "start must be less than or equal to end";
  }
  auto ty = getType();
  if (ty.getShape().size() != 1) {
    return this->emitOpError() << "return type must be a 1D tensor";
  }
  if (end - start < ty.getShape()[0]) { // loopIdx change the verify logic
    return this->emitOpError()
           << "number of elements in returned tensor, " << ty.getShape()[0]
           << ", must not exceed the size of range [" << start << ", " << end
           << "), which has " << end - start << " elements";
  }
  if (!ty.getElementType().isInteger(32)) {
    return this->emitOpError() << "returned tensor must have i32 elements";
  }
  return success();
}

// //-- InterleaveOp --
// OpFoldResult InterleaveOp::fold(FoldAdaptor adaptor) {
//   // make_range(start, start + 1) -> constant(start)
//   if (adaptor.getStart() + 1 == adaptor.getEnd()) {
//     auto shapedType = cast<ShapedType>(getType());
//     return SplatElementsAttr::get(shapedType, adaptor.getStartAttr());
//   }
//   return {};
// }

LogicalResult InterleaveOp::verify() {
  int64_t start = getStartAttr().getInt();
  int64_t end = getEndAttr().getInt();
  if (start > end) {
    return this->emitOpError() << "start must be less than or equal to end";
  }
  auto ty = getType();
  if (ty.getShape().size() != 1) {
    return this->emitOpError() << "return type must be a 1D tensor";
  }
  if (end - start < ty.getShape()[0]) { // loopIdx change the verify logic
    return this->emitOpError()
           << "number of elements in returned tensor, " << ty.getShape()[0]
           << ", must not exceed the size of range [" << start << ", " << end
           << "), which has " << end - start << " elements";
  }
  if (!ty.getElementType().isInteger(32) &&
      !ty.getElementType().isInteger(64)) {
    return this->emitOpError() << "returned tensor must have i32/i64 elements";
  }
  return success();
}

//-- GM2LMOp / GM2LMMaskOp --
// The LLVM lowering treats `bufPtr` as the result: it unpacks the bufPtr
// struct, walks it with getTotalElemsPerThread(ptrTy) as the trip count, and
// repacks it into the struct type derived from the result type
// (LoadStoreOpToLLVM.cpp: `Value resultStruct = llLMPtr;` then
// `packLLElements(..., llvmResultStructTy)`). That gives two separate
// constraints:
//   * result and bufPtr must hold exactly the same number of elements per
//     core -- packLLElements report_fatal_error's on an arity mismatch;
//   * ptr must not hold *more* than bufPtr, or the copy walk indexes past the
//     end of the unpacked bufPtr vector. A deliberately oversized buffer is
//     fine and does occur (see tritonxpu-offset-analysis-chained-gm2lm.mlir).
//
// The per-core count is checked rather than the encoding itself: arity is what
// the lowering consumes, and two layouts that spell the same arity differently
// are harmless here.
static LogicalResult verifyGM2LMBufPtrArity(Operation *op, Value ptr,
                                            Value bufPtr, Value result) {
  if (!bufPtr)
    return success();
  unsigned bufElems = getTotalElemsPerThread(bufPtr.getType());
  unsigned resElems = getTotalElemsPerThread(result.getType());
  if (bufElems != resElems)
    return op->emitOpError()
           << "bufPtr holds " << bufElems
           << " element(s) per core but the result type declares " << resElems
           << "; the result aliases bufPtr, so the two must agree";
  unsigned ptrElems = getTotalElemsPerThread(ptr.getType());
  if (ptrElems > bufElems)
    return op->emitOpError()
           << "copies " << ptrElems
           << " element(s) per core into a bufPtr that holds " << bufElems;
  return success();
}

LogicalResult GM2LMOp::verify() {
  return verifyGM2LMBufPtrArity(*this, getPtr(), getBufPtr(), getResult());
}

LogicalResult GM2LMMaskOp::verify() {
  return verifyGM2LMBufPtrArity(*this, getPtr(), getBufPtr(), getResult());
}

//-- ReduceOp --
static LogicalResult
inferReduceReturnShape(const RankedTensorType &argTy, const Type &retEltTy,
                       int axis, SmallVectorImpl<Type> &inferredReturnTypes) {
  auto retShape = argTy.getShape().vec();
  retShape.erase(retShape.begin() + axis);
  if (retShape.empty()) {
    // 0d-tensor -> scalar
    inferredReturnTypes.push_back(retEltTy);
  } else {
    // nd-tensor where n >= 1
    // infer encoding
    Attribute argEncoding = argTy.getEncoding();
    Attribute retEncoding;
    if (argEncoding) {
      Dialect &dialect = argEncoding.getDialect();
      auto inferLayoutInterface =
          dyn_cast<DialectInferLayoutInterface>(&dialect);
      if (inferLayoutInterface
              ->inferReduceOpEncoding(argEncoding, axis, retEncoding,
                                      std::nullopt)
              .failed()) {
        llvm::report_fatal_error("failed to infer layout for ReduceOp");
        return failure();
      }
    }
    // create type
    inferredReturnTypes.push_back(
        RankedTensorType::get(retShape, retEltTy, retEncoding));
  }
  return success();
}

// Helpers for Reductions and Scans
template <class Op> LogicalResult verifyReduceScan(Op &op) {
  if (op.getOperands().empty()) {
    return op.emitOpError() << "must have at least 1 operand";
  }
  if ((op.getNumOperands() - 1) != op.getNumResults()) { // -1 for loopIndex
    return op.emitOpError() << "must have the same number of inputs as outputs";
  }

  auto getElementType = [](Type ty) {
    if (auto tensorType = dyn_cast<RankedTensorType>(ty)) {
      return tensorType.getElementType();
    }
    return ty;
  };

  for (auto [opElemTy, resTy] :
       llvm::zip(op.getElementTypes(), op.getResultTypes())) {
    // The reduce folds width: a vector operand element unwraps to the scalar
    // the narrow result carries. The scan is width-preserving: its operand
    // and result elements agree as-is, vector or scalar, so no unwrap.
    Type lhsElemTy;
    if (isa<ScanOp>(op.getOperation()))
      lhsElemTy = opElemTy;
    else
      lhsElemTy = getElementTypeOrSelf(opElemTy);
    if (lhsElemTy != getElementType(resTy)) {
      return op.emitOpError() << "operand types and result types must agree";
    }
  }
  return success();
}

template <class ReturnOp, class Op>
static LogicalResult verifyRegionsImpl(Op &op) {
  auto argElementTypes = op.getElementTypes();
  const auto &operands = op.getOperands();
  const auto numArgs = 2 * (operands.size() - 1); // -1 for loopIndex
  auto &block = *op.getBody();
  if (block.getNumArguments() != numArgs) {
    return op.emitOpError() << "nested block must take " << numArgs
                            << " arguments, but given block with "
                            << block.getNumArguments() << " arguments";
  }
  unsigned i = 0;
  const auto &blockArgTypes = block.getArgumentTypes();
  for (unsigned i = 0; i < numArgs; ++i) {
    const auto &blockArgTy = blockArgTypes[i];
    const auto &argElemTy =
        argElementTypes[i % (operands.size() - 1)]; // -1 for loopIndex
    if (blockArgTy != argElemTy) {
      return op.emitOpError()
             << "type mismatch on combine operation. Expected argument " << i
             << " to have type " << argElemTy << " but got " << blockArgTy;
    }
  }

  auto terminator = dyn_cast<ReturnOp>(block.getTerminator());
  if (!terminator) {
    return op.emitOpError()
           << "combine operation must be terminated "
           << "with a ReduceReturnOp but got " << block.getTerminator();
  }
  const auto &combineResults = terminator->getOperands();
  if (combineResults.size() != (operands.size() - 1)) { // -1 for loopIndex
    return op.emitOpError()
           << "expected combine operation to return " << operands.size()
           << " values but got " << combineResults.size();
  }
  for (unsigned i = 0; i < combineResults.size(); ++i) {
    const auto &resultTy = combineResults[i].getType();
    const auto &argElemTy = argElementTypes[i];
    if (resultTy != argElemTy) {
      return op.emitOpError()
             << "type mismatch on combine operation. Expected argument " << i
             << " to have type " << argElemTy << " but got " << resultTy;
    }
  }
  return success();
}

static llvm::SmallVector<RankedTensorType>
getInputTypesImpl(const Operation::operand_range &operands) {
  llvm::SmallVector<RankedTensorType> srcTys;
  srcTys.reserve(operands.size());
  for (const auto &[i, ty] : llvm::enumerate(operands.getTypes())) {
    if (i == (operands.size() - 1))
      continue; // skip loopIndex
    srcTys.push_back(cast<RankedTensorType>(ty));
  }
  return srcTys;
}

static llvm::SmallVector<Type>
getElementTypesImpl(const Operation::operand_range &operands) {
  llvm::SmallVector<Type> srcElemTys;
  srcElemTys.reserve(operands.size());
  for (const auto &[i, op] : llvm::enumerate(operands)) {
    if (i == (operands.size() - 1))
      continue; // skip loopIndex
    srcElemTys.push_back(cast<RankedTensorType>(op.getType()).getElementType());
  }
  return srcElemTys;
}

LogicalResult ReduceOp::verify() { return verifyReduceScan(*this); }

LogicalResult ReduceOp::verifyRegions() {
  return verifyRegionsImpl<ReduceReturnOp>(*this);
}

llvm::SmallVector<RankedTensorType> ReduceOp::getInputTypes() {
  return getInputTypesImpl(this->getOperands());
}

llvm::SmallVector<Type> ReduceOp::getElementTypes() {
  return getElementTypesImpl(this->getOperands());
}

unsigned ReduceOp::getNumOperands() { return this->getOperands().size(); }

LogicalResult ReduceOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, OpaqueProperties properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  Properties *prop = properties.as<Properties *>();
  int axis = prop->axis.getInt();
  for (auto [i, arg] : llvm::enumerate(operands)) {
    if (i == (operands.size() - 1))
      continue; // skip loopIndex
    auto argTy = cast<RankedTensorType>(arg.getType());
    auto retEltTy = getElementTypeOrSelf(argTy.getElementType());
    if (inferReduceReturnShape(argTy, retEltTy, axis, inferredReturnTypes)
            .failed()) {
      return failure();
    }
  }
  return success();
}

//-- ScanOp --

LogicalResult
ScanOp::inferReturnTypes(MLIRContext *context, std::optional<Location> location,
                         ValueRange operands, DictionaryAttr attributes,
                         OpaqueProperties properties, RegionRange regions,
                         SmallVectorImpl<Type> &inferredReturnTypes) {
  for (auto [i, arg] : llvm::enumerate(operands)) {
    if (i == (operands.size() - 1))
      continue; // skip loopIndex
    inferredReturnTypes.push_back(arg.getType());
  }
  return success();
}

LogicalResult ScanOp::verify() { return verifyReduceScan(*this); }

LogicalResult ScanOp::verifyRegions() {
  return verifyRegionsImpl<ScanReturnOp>(*this);
}

llvm::SmallVector<RankedTensorType> ScanOp::getInputTypes() {
  return getInputTypesImpl(this->getOperands());
}

llvm::SmallVector<Type> ScanOp::getElementTypes() {
  return getElementTypesImpl(this->getOperands());
}

unsigned ScanOp::getNumOperands() { return this->getOperands().size(); }

//-- BroadcastOp --
template <typename OpType>
LogicalResult canonicalizeViewOrBroadcast(OpType op,
                                          PatternRewriter &rewriter) {
  auto definingOp = op.getSrc().getDefiningOp();
  if (!definingOp) {
    return failure();
  }

  // view(view) -> view
  if (auto parentView = dyn_cast<OpType>(definingOp)) {
    rewriter.replaceOpWithNewOp<OpType>(op, TypeRange({op.getType()}),
                                        parentView->getOperands(),
                                        parentView->getAttrs());
    return success();
  }

  // view(splat) -> splat
  if (auto splat = dyn_cast<SplatOp>(definingOp)) {
    rewriter.replaceOpWithNewOp<SplatOp>(op, op.getType(), splat.getSrc());
    return success();
  }

  return failure();
}

LogicalResult BroadcastOp::canonicalize(BroadcastOp op,
                                        PatternRewriter &rewriter) {
  return canonicalizeViewOrBroadcast(op, rewriter);
}

OpFoldResult BroadcastOp::fold(FoldAdaptor adaptor) {
  if (getType() == getSrc().getType()) {
    // no-op
    return getSrc();
  }

  auto value = adaptor.getSrc();
  if (!value)
    return {};

  if (auto denseElemsAttr = dyn_cast<SplatElementsAttr>(value)) {
    auto shapedType = cast<ShapedType>(getType());
    return denseElemsAttr.resizeSplat(shapedType);
  }
  return {};
}

LogicalResult DistributedBarrierOp::verify() {
  auto kind = getKindAttr().getValue();
  bool directed = kind == "peer_ready" || kind == "peer_done";
  if (!directed && kind != "sync" && kind != "sync_remote" &&
      kind != "arrive" && kind != "wait" && kind != "rendezvous" &&
      kind != "rendezvous_arrive")
    return emitOpError("unknown distributed barrier kind");
  auto distance = getPeerDistanceAttr().getInt();
  if (directed && (distance <= 0 || getOrderAttr().getInt() != 3))
    return emitOpError("peer exchange requires positive distance and acq_rel");
  if (!directed && distance != 0)
    return emitOpError(
        "peerDistance is valid only for peer_ready and peer_done");
  auto coopKind = getCoopKindAttr().getInt();
  if (coopKind < 0 || coopKind > 2)
    return emitOpError("coopKind must be thread (0), warp (1), or block (2)");
  if (getBarrierIndexAttr().getInt() < 0)
    return emitOpError("barrierIndex must be non-negative");
  auto order = getOrderAttr().getInt();
  if (order < 0 || order > 3)
    return emitOpError(
        "order must be relaxed (0), acquire (1), release (2), or acq_rel (3)");
  if ((kind == "arrive" || kind == "rendezvous_arrive") && order == 1)
    return emitOpError("arrive cannot use acquire ordering");
  if (kind == "wait" && order == 2)
    return emitOpError("wait cannot use release ordering");
  return success();
}

LogicalResult SignalOp::verify() {
  auto kind = getSignalKindAttr().getValue();
  if (kind != "inc" && kind != "add")
    return emitOpError("signalKind must be inc or add");
  if ((kind == "add") != (getAddend() != nullptr))
    return emitOpError("add takes an addend operand and inc takes none");
  auto teamKind = getTeamKindAttr().getInt();
  if (teamKind < 0 || teamKind > 2)
    return emitOpError("teamKind must be intra (0), inter (1), or world (2)");
  auto coopKind = getCoopKindAttr().getInt();
  if (coopKind < 0 || coopKind > 2)
    return emitOpError("coopKind must be thread (0), warp (1), or block (2)");
  if (getContextIdAttr().getInt() < 0)
    return emitOpError("contextId must be non-negative");
  auto scope = getScopeAttr().getInt();
  if (scope < 0 || scope > 3)
    return emitOpError("scope must be system (0), device (1), block (2), or "
                       "thread (3)");
  return success();
}

LogicalResult SignalWaitOp::verify() {
  auto kind = getWaitKindAttr().getValue();
  if (kind != "signal" && kind != "counter" && kind != "shadow")
    return emitOpError("waitKind must be signal, counter, or shadow");
  if ((kind == "shadow") == (getLeast() != nullptr))
    return emitOpError("signal and counter take a least operand and shadow "
                       "takes none");
  auto coopKind = getCoopKindAttr().getInt();
  if (coopKind < 0 || coopKind > 2)
    return emitOpError("coopKind must be thread (0), warp (1), or block (2)");
  if (getContextIdAttr().getInt() < 0)
    return emitOpError("contextId must be non-negative");
  auto order = getOrderAttr().getInt();
  if (order < 0 || order > 3)
    return emitOpError(
        "order must be relaxed (0), acquire (1), release (2), or acq_rel (3)");
  return success();
}

LogicalResult RemotePointerOp::verify() {
  auto ptr = cast<triton::PointerType>(getResult().getType());
  if (ptr.getAddressSpace() != 1)
    return emitOpError("result must be a global pointer in address space 1");
  auto pointee = ptr.getPointeeType();
  if (!pointee.isIntOrFloat())
    return emitOpError("result pointee must be a scalar integer or float");
  unsigned bitWidth = pointee.getIntOrFloatBitWidth();
  if (bitWidth < 8 || bitWidth % 8 ||
      getElementBytesAttr().getInt() != bitWidth / 8)
    return emitOpError(
        "elementBytes must match the byte-addressable result pointee");
  return success();
}

} // namespace xpu
} // namespace triton
} // namespace mlir
