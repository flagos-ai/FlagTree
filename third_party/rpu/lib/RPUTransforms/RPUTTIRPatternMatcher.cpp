#include "RPUTTIRPatternMatcher.h"
#include "RPUProfileMatcher.h"

#include "RPUExecutableDirectElementwise1D.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"
#include <array>
#include <cmath>
#include <optional>

namespace mlir {
namespace rpu {

struct LoadRole {
  int64_t arg = -1;
  int64_t rows = 0;
  int64_t cols = 0;
  int64_t rowBase = 0;
  int64_t rowStride = 0;
};

struct DotShape {
  int64_t m = 0;
  int64_t k = 0;
  int64_t n = 0;
};

enum class ReductionKind { Max, Sum };

struct CompactVectorMemoryMatch {
  int64_t nElements = 0;
  int64_t logicalN = 0;
  bool masked = false;
  llvm::DenseMap<Value, int64_t> ptrToArg;
  llvm::DenseMap<Value, int64_t> loadToArg;
};

struct Elementwise1DValueGraphMatch {
  TraceAnchor anchor;
  int64_t n = 0;
  int64_t logicalN = 0;
  bool masked = false;
  int64_t outputArgIndex = -1;
  SmallVector<unsigned, 4> inputArgIndices;
  SmallVector<exec::ExecutableCompactVectorBinaryBuildOp, 4> ops;
};

std::string stringifyLocation(Location loc) {
  std::string output;
  llvm::raw_string_ostream os(output);
  loc.print(os);
  return output;
}

TraceAnchor moduleAnchor(ModuleOp module) {
  return TraceAnchor{"module", "builtin.module",
                     stringifyLocation(module.getLoc())};
}

TraceAnchor functionAnchor(triton::FuncOp func) {
  return TraceAnchor{"function", "tt.func", stringifyLocation(func.getLoc())};
}

TraceAnchor opAnchor(Operation *op) {
  return TraceAnchor{"op", op->getName().getStringRef().str(),
                     stringifyLocation(op->getLoc())};
}

TraceAttempt failedAttempt(StringRef pattern, StringRef reason,
                           const TraceAnchor &anchor) {
  return TraceAttempt{pattern.str(), "failed", reason.str(), anchor};
}

TraceAttempt matchedAttempt(StringRef pattern, const TraceAnchor &anchor) {
  return TraceAttempt{pattern.str(), "matched", "selected", anchor};
}

void appendAllFailedAttempts(SmallVectorImpl<TraceAttempt> &attempts,
                             StringRef reason, const TraceAnchor &anchor) {
  attempts.push_back(failedAttempt(kAddPattern, reason, anchor));
  attempts.push_back(failedAttempt(kGemmPattern, reason, anchor));
  attempts.push_back(failedAttempt(kFlashAttentionPattern, reason, anchor));
  attempts.push_back(failedAttempt(kSoftmaxPattern, reason, anchor));
  attempts.push_back(failedAttempt(kSqrtPattern, reason, anchor));
  attempts.push_back(failedAttempt(kReduceSumAllPattern, reason, anchor));
  attempts.push_back(failedAttempt(kResNetBlockPattern, reason, anchor));
  attempts.push_back(failedAttempt(kConvKxKPattern, reason, anchor));
  attempts.push_back(failedAttempt(kResNet50BottleneckPattern, reason, anchor));
}

bool isAllowedNNTopLevelOp(Operation &op);

bool isAllowedAddTopLevelOp(Operation &op) {
  return isa<triton::MakeRangeOp, triton::LoadOp, arith::AddFOp,
             triton::StoreOp, triton::SplatOp, triton::AddPtrOp,
             triton::ReturnOp, arith::ConstantOp, arith::CmpIOp,
             arith::TruncFOp>(&op);
}

bool isAllowedGemmTopLevelOp(Operation &op) {
  return isa<triton::LoadOp, triton::DotOp, triton::StoreOp,
             triton::MakeRangeOp, triton::ExpandDimsOp, triton::SplatOp,
             triton::AddPtrOp, triton::BroadcastOp, triton::ReturnOp,
             arith::ConstantOp, arith::MulIOp, arith::TruncFOp>(&op);
}

bool isAllowedSoftmaxTopLevelOp(Operation &op) {
  return isa<triton::MakeRangeOp, triton::LoadOp, triton::ReduceOp,
             arith::ExtFOp, arith::SubFOp, arith::DivFOp, arith::TruncFOp,
             triton::StoreOp, triton::SplatOp, triton::AddPtrOp,
             triton::ReturnOp>(&op) ||
         isa<math::ExpOp>(&op) || op.getName().getStringRef() == "math.exp";
}

bool isAllowedSqrtTopLevelOp(Operation &op) {
  return isa<triton::MakeRangeOp, triton::LoadOp, arith::ExtFOp,
             arith::TruncFOp, triton::StoreOp, triton::SplatOp,
             triton::AddPtrOp, triton::ReturnOp, arith::ConstantOp,
             arith::CmpIOp>(&op) ||
         isa<math::SqrtOp>(&op) || op.getName().getStringRef() == "math.sqrt";
}

bool isAllowedReduceSumAllTopLevelOp(Operation &op) {
  return isa<triton::MakeRangeOp, triton::LoadOp, triton::ReduceOp,
             triton::StoreOp, triton::SplatOp, triton::AddPtrOp,
             triton::ReturnOp, arith::ConstantOp, arith::CmpIOp,
             arith::TruncFOp>(&op);
}

bool isAllowedReluTopLevelOp(Operation &op) {
  return isa<triton::MakeRangeOp, triton::LoadOp, arith::ExtFOp,
             arith::TruncFOp, arith::MaxNumFOp, arith::MaximumFOp,
             triton::StoreOp, triton::SplatOp, triton::AddPtrOp,
             triton::ReturnOp, arith::ConstantOp, arith::CmpIOp>(&op);
}

bool isAllowedMaximumTopLevelOp(Operation &op) {
  return isa<triton::MakeRangeOp, triton::LoadOp, arith::ExtFOp,
             arith::TruncFOp, arith::MaxNumFOp, arith::MaximumFOp,
             triton::StoreOp, triton::SplatOp, triton::AddPtrOp,
             triton::ReturnOp, arith::ConstantOp, arith::CmpIOp>(&op);
}

bool isAllowedReduceSumAxisTopLevelOp(Operation &op) {
  return isa<triton::MakeRangeOp, triton::ExpandDimsOp, triton::BroadcastOp,
             triton::LoadOp, triton::ReduceOp, triton::StoreOp, triton::SplatOp,
             triton::AddPtrOp, triton::ReturnOp, arith::ConstantOp,
             arith::MulIOp, arith::AddIOp, arith::TruncFOp>(&op);
}

bool isAllowedBroadcastAddTopLevelOp(Operation &op) {
  return isa<triton::MakeRangeOp, triton::ExpandDimsOp, triton::BroadcastOp,
             triton::LoadOp, arith::AddFOp, triton::StoreOp, triton::SplatOp,
             triton::AddPtrOp, triton::ReturnOp, arith::ConstantOp,
             arith::MulIOp, arith::AddIOp, arith::TruncFOp>(&op);
}

TraceAnchor
rankedFailureAnchor(triton::FuncOp func,
                    llvm::function_ref<bool(Operation &)> isAllowed,
                    llvm::function_ref<int(Operation &)> priorityFor) {
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return functionAnchor(func);
  Block &entry = func.getBody().front();
  Operation *best = nullptr;
  int bestPriority = 1000000;
  for (Operation &op : entry.getOperations()) {
    if (!isAllowed(op))
      return opAnchor(&op);
    int priority = priorityFor(op);
    if (priority >= 0 && priority < bestPriority) {
      best = &op;
      bestPriority = priority;
    }
  }
  if (best)
    return opAnchor(best);
  return functionAnchor(func);
}

TraceAnchor addFailureAnchor(triton::FuncOp func) {
  return rankedFailureAnchor(func, isAllowedAddTopLevelOp,
                             [](Operation &op) -> int {
                               if (isa<triton::StoreOp>(&op))
                                 return 0;
                               if (isa<arith::AddFOp>(&op))
                                 return 1;
                               if (isa<triton::LoadOp>(&op))
                                 return 2;
                               return -1;
                             });
}

TraceAnchor gemmFailureAnchor(triton::FuncOp func) {
  return rankedFailureAnchor(func, isAllowedGemmTopLevelOp,
                             [](Operation &op) -> int {
                               if (isa<triton::DotOp>(&op))
                                 return 0;
                               if (isa<triton::StoreOp>(&op))
                                 return 1;
                               if (isa<triton::LoadOp>(&op))
                                 return 2;
                               return -1;
                             });
}

TraceAnchor flashAttentionFailureAnchor(triton::FuncOp func) {
  return functionAnchor(func);
}

TraceAnchor softmaxFailureAnchor(triton::FuncOp func) {
  return rankedFailureAnchor(
      func, isAllowedSoftmaxTopLevelOp, [](Operation &op) -> int {
        if (isa<triton::StoreOp>(&op))
          return 0;
        if (isa<triton::ReduceOp>(&op))
          return 1;
        if (isa<math::ExpOp>(&op) || op.getName().getStringRef() == "math.exp")
          return 2;
        if (isa<triton::LoadOp>(&op))
          return 3;
        return -1;
      });
}

TraceAnchor sqrtFailureAnchor(triton::FuncOp func) {
  return rankedFailureAnchor(func, isAllowedSqrtTopLevelOp,
                             [](Operation &op) -> int {
                               if (isa<triton::StoreOp>(&op))
                                 return 0;
                               if (isa<math::SqrtOp>(&op) ||
                                   op.getName().getStringRef() == "math.sqrt")
                                 return 1;
                               if (isa<triton::LoadOp>(&op))
                                 return 2;
                               return -1;
                             });
}

TraceAnchor reduceSumAllFailureAnchor(triton::FuncOp func) {
  return rankedFailureAnchor(func, isAllowedReduceSumAllTopLevelOp,
                             [](Operation &op) -> int {
                               if (isa<triton::StoreOp>(&op))
                                 return 0;
                               if (isa<triton::ReduceOp>(&op))
                                 return 1;
                               if (isa<triton::LoadOp>(&op))
                                 return 2;
                               return -1;
                             });
}

TraceAnchor reluFailureAnchor(triton::FuncOp func) {
  return rankedFailureAnchor(
      func, isAllowedReluTopLevelOp, [](Operation &op) -> int {
        if (isa<triton::StoreOp>(&op))
          return 0;
        if (isa<arith::MaxNumFOp>(&op) || isa<arith::MaximumFOp>(&op))
          return 1;
        if (isa<triton::LoadOp>(&op))
          return 2;
        return -1;
      });
}

TraceAnchor maximumFailureAnchor(triton::FuncOp func) {
  return rankedFailureAnchor(
      func, isAllowedMaximumTopLevelOp, [](Operation &op) -> int {
        if (isa<triton::StoreOp>(&op))
          return 0;
        if (isa<arith::MaxNumFOp>(&op) || isa<arith::MaximumFOp>(&op))
          return 1;
        if (isa<triton::LoadOp>(&op))
          return 2;
        return -1;
      });
}

TraceAnchor reduceSumAxisFailureAnchor(triton::FuncOp func) {
  return rankedFailureAnchor(func, isAllowedReduceSumAxisTopLevelOp,
                             [](Operation &op) -> int {
                               if (isa<triton::StoreOp>(&op))
                                 return 0;
                               if (isa<triton::ReduceOp>(&op))
                                 return 1;
                               if (isa<triton::LoadOp>(&op))
                                 return 2;
                               return -1;
                             });
}

TraceAnchor broadcastAddFailureAnchor(triton::FuncOp func) {
  return rankedFailureAnchor(func, isAllowedBroadcastAddTopLevelOp,
                             [](Operation &op) -> int {
                               if (isa<triton::StoreOp>(&op))
                                 return 0;
                               if (isa<arith::AddFOp>(&op))
                                 return 1;
                               if (isa<triton::LoadOp>(&op))
                                 return 2;
                               return -1;
                             });
}

TraceAnchor convKxKFailureAnchor(triton::FuncOp func) {
  return rankedFailureAnchor(func, isAllowedNNTopLevelOp,
                             [](Operation &op) -> int {
                               if (isa<triton::StoreOp>(&op))
                                 return 0;
                               if (isa<triton::DotOp>(&op))
                                 return 1;
                               if (isa<triton::LoadOp>(&op))
                                 return 2;
                               return -1;
                             });
}

TraceAnchor resNetBlockFailureAnchor(triton::FuncOp func) {
  return rankedFailureAnchor(func, isAllowedNNTopLevelOp,
                             [](Operation &op) -> int {
                               if (isa<triton::StoreOp>(&op))
                                 return 0;
                               if (isa<arith::AddFOp>(&op))
                                 return 1;
                               if (isa<triton::DotOp>(&op))
                                 return 2;
                               if (isa<triton::LoadOp>(&op))
                                 return 3;
                               return -1;
                             });
}

TraceAnchor resNet50BottleneckFailureAnchor(triton::FuncOp func) {
  return rankedFailureAnchor(func, isAllowedNNTopLevelOp,
                             [](Operation &op) -> int {
                               if (isa<triton::StoreOp>(&op))
                                 return 0;
                               if (isa<triton::DotOp>(&op))
                                 return 1;
                               if (isa<triton::LoadOp>(&op))
                                 return 2;
                               return -1;
                             });
}

FailureOr<triton::FuncOp> getSinglePublicFunc(ModuleOp module) {
  SmallVector<triton::FuncOp> publicFuncs;
  module.walk([&](triton::FuncOp func) {
    std::optional<StringRef> visibility = func.getSymVisibility();
    if (!visibility || *visibility == "public")
      publicFuncs.push_back(func);
  });

  if (publicFuncs.size() != 1)
    return failure();
  return publicFuncs.front();
}

bool isF16Ptr(Type type) {
  auto pointerType = dyn_cast<triton::PointerType>(type);
  return pointerType && pointerType.getPointeeType().isF16();
}

bool isRankedVectorOf(Value value, Type elementType, int64_t n) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.getRank() == 1 && type.getShape()[0] == n &&
         type.getElementType() == elementType;
}

bool isRankedTensorOf(Value value, Type elementType, ArrayRef<int64_t> shape) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.getShape() == shape &&
         type.getElementType() == elementType;
}

bool isRankedTensorOfF16Ptr(Value value, ArrayRef<int64_t> shape) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.getShape() == shape && isF16Ptr(type.getElementType());
}

std::optional<int64_t> getEntryBlockArgNumber(Value value, Block &entry) {
  auto blockArg = dyn_cast<BlockArgument>(value);
  if (!blockArg || blockArg.getOwner() != &entry)
    return std::nullopt;
  return blockArg.getArgNumber();
}

bool isRankedI32TensorOf(Value value, ArrayRef<int64_t> shape) {
  return isRankedTensorOf(value, IntegerType::get(value.getContext(), 32),
                          shape);
}

bool isZeroF32Tensor(Value value, ArrayRef<int64_t> shape) {
  if (!isRankedTensorOf(value, Float32Type::get(value.getContext()), shape))
    return false;

  auto constant = value.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return false;

  auto dense = dyn_cast<DenseFPElementsAttr>(constant.getValue());
  return dense && dense.isSplat() && dense.getSplatValue<APFloat>().isZero();
}

bool isMakeRange(Value value, int64_t nElements) {
  auto range = value.getDefiningOp<triton::MakeRangeOp>();
  return range && range.getStartAttr().getInt() == 0 &&
         range.getEndAttr().getInt() == nElements &&
         isRankedVectorOf(range.getResult(),
                          IntegerType::get(value.getContext(), 32), nElements);
}

bool isExpandedRange(Value value, int64_t nElements, uint32_t axis,
                     ArrayRef<int64_t> shape) {
  auto expand = value.getDefiningOp<triton::ExpandDimsOp>();
  return expand && expand.getAxis() == axis &&
         isRankedI32TensorOf(expand.getResult(), shape) &&
         isMakeRange(expand.getSrc(), nElements);
}

std::optional<int64_t> getSplatI32Constant(Value value);

std::optional<int64_t> getRowRangeBase(Value value, int64_t rows) {
  if (isExpandedRange(value, rows, /*axis=*/1, {rows, 1}))
    return 0;

  auto add = value.getDefiningOp<arith::AddIOp>();
  if (!add || !isRankedI32TensorOf(add.getResult(), {rows, 1}))
    return std::nullopt;

  std::optional<int64_t> lhsConstant = getSplatI32Constant(add.getLhs());
  std::optional<int64_t> rhsConstant = getSplatI32Constant(add.getRhs());
  if (lhsConstant) {
    std::optional<int64_t> base = getRowRangeBase(add.getRhs(), rows);
    if (base)
      return *lhsConstant + *base;
  }
  if (rhsConstant) {
    std::optional<int64_t> base = getRowRangeBase(add.getLhs(), rows);
    if (base)
      return *base + *rhsConstant;
  }
  return std::nullopt;
}

std::optional<int64_t> matchScaledRowOffsetBase(Value value, int64_t rows,
                                                int64_t stride) {
  if (!isRankedI32TensorOf(value, {rows, 1}))
    return std::nullopt;

  auto mul = value.getDefiningOp<arith::MulIOp>();
  if (!mul)
    return std::nullopt;

  std::optional<int64_t> lhsConstant = getSplatI32Constant(mul.getLhs());
  std::optional<int64_t> rhsConstant = getSplatI32Constant(mul.getRhs());
  Value rangeSide;
  if (lhsConstant && *lhsConstant == stride) {
    rangeSide = mul.getRhs();
  } else if (rhsConstant && *rhsConstant == stride) {
    rangeSide = mul.getLhs();
  } else {
    return std::nullopt;
  }

  return getRowRangeBase(rangeSide, rows);
}

bool isScaledRowOffset(Value value, int64_t rows, int64_t stride) {
  std::optional<int64_t> rowBase =
      matchScaledRowOffsetBase(value, rows, stride);
  return rowBase && *rowBase == 0;
}

std::optional<LoadRole>
matchRowMajorF16PointerAccess(Value pointer, Block &entry, int64_t rows,
                              int64_t cols, int64_t rowStride) {
  if (!isRankedTensorOfF16Ptr(pointer, {rows, cols}))
    return std::nullopt;

  auto finalAdd = pointer.getDefiningOp<triton::AddPtrOp>();
  if (!finalAdd)
    return std::nullopt;

  auto rowBroadcast = finalAdd.getPtr().getDefiningOp<triton::BroadcastOp>();
  auto colBroadcast = finalAdd.getOffset().getDefiningOp<triton::BroadcastOp>();
  if (!rowBroadcast || !colBroadcast ||
      !isRankedTensorOfF16Ptr(rowBroadcast.getResult(), {rows, cols}) ||
      !isRankedI32TensorOf(colBroadcast.getResult(), {rows, cols}) ||
      !isExpandedRange(colBroadcast.getSrc(), cols, /*axis=*/0, {1, cols}))
    return std::nullopt;

  auto rowAdd = rowBroadcast.getSrc().getDefiningOp<triton::AddPtrOp>();
  if (!rowAdd || !isRankedTensorOfF16Ptr(rowAdd.getResult(), {rows, 1}) ||
      !isRankedI32TensorOf(rowAdd.getOffset(), {rows, 1}))
    return std::nullopt;
  std::optional<int64_t> rowBase =
      matchScaledRowOffsetBase(rowAdd.getOffset(), rows, rowStride);
  if (!rowBase || *rowBase < 0)
    return std::nullopt;

  auto splat = rowAdd.getPtr().getDefiningOp<triton::SplatOp>();
  if (!splat || !isRankedTensorOfF16Ptr(splat.getResult(), {rows, 1}))
    return std::nullopt;
  std::optional<int64_t> arg = getEntryBlockArgNumber(splat.getSrc(), entry);
  if (!arg)
    return std::nullopt;
  return LoadRole{*arg, rows, cols, *rowBase, rowStride};
}

std::optional<int64_t> matchRowMajorF16Pointer(Value pointer, Block &entry,
                                               int64_t rows, int64_t cols,
                                               int64_t rowStride) {
  std::optional<LoadRole> access =
      matchRowMajorF16PointerAccess(pointer, entry, rows, cols, rowStride);
  if (!access || access->rowBase != 0)
    return std::nullopt;
  return access->arg;
}

std::optional<LoadRole> getLoadedF16MatrixRole(Value value, Block &entry,
                                               int64_t rowStride) {
  auto load = value.getDefiningOp<triton::LoadOp>();
  if (!load || load.getMask() || load.getOther())
    return std::nullopt;

  auto type = dyn_cast<RankedTensorType>(load.getResult().getType());
  if (!type || type.getRank() != 2 ||
      type.getElementType() != Float16Type::get(value.getContext()))
    return std::nullopt;

  return matchRowMajorF16PointerAccess(load.getPtr(), entry, type.getShape()[0],
                                       type.getShape()[1], rowStride);
}

std::optional<int64_t> deriveWindowInputWidth(ArrayRef<int64_t> rowBases,
                                              int64_t kernelSize) {
  int64_t kernelArea = kernelSize * kernelSize;
  if (kernelSize <= 1 || static_cast<int64_t>(rowBases.size()) != kernelArea ||
      rowBases.empty() || rowBases.front() != 0)
    return std::nullopt;

  int64_t inputWidth = rowBases[kernelSize];
  if (inputWidth < kernelSize)
    return std::nullopt;

  for (int64_t index = 0; index < kernelArea; ++index) {
    int64_t ky = index / kernelSize;
    int64_t kx = index % kernelSize;
    if (rowBases[index] != ky * inputWidth + kx)
      return std::nullopt;
  }
  return inputWidth;
}

std::optional<DotShape> getF16DotShape(triton::DotOp dot) {
  auto lhsType = dyn_cast<RankedTensorType>(dot.getA().getType());
  auto rhsType = dyn_cast<RankedTensorType>(dot.getB().getType());
  auto resultType = dyn_cast<RankedTensorType>(dot.getD().getType());
  if (!lhsType || !rhsType || !resultType || lhsType.getRank() != 2 ||
      rhsType.getRank() != 2 || resultType.getRank() != 2 ||
      lhsType.getElementType() != Float16Type::get(dot.getContext()) ||
      rhsType.getElementType() != Float16Type::get(dot.getContext()) ||
      resultType.getElementType() != Float32Type::get(dot.getContext()))
    return std::nullopt;

  int64_t m = lhsType.getShape()[0];
  int64_t k = lhsType.getShape()[1];
  int64_t rhsK = rhsType.getShape()[0];
  int64_t n = rhsType.getShape()[1];
  if (m <= 0 || k <= 0 || n <= 0 || rhsK != k ||
      resultType.getShape()[0] != m || resultType.getShape()[1] != n)
    return std::nullopt;

  return DotShape{m, k, n};
}

bool isZeroLike(Value value, ArrayRef<int64_t> shape) {
  return isZeroF32Tensor(value, shape);
}

std::optional<Value> getReluResult(Value source, ArrayRef<int64_t> shape) {
  Value found;
  for (Operation *user : source.getUsers()) {
    Value lhs;
    Value rhs;
    Value result;
    if (auto max = dyn_cast<arith::MaxNumFOp>(user)) {
      lhs = max.getLhs();
      rhs = max.getRhs();
      result = max.getResult();
    } else if (auto max = dyn_cast<arith::MaximumFOp>(user)) {
      lhs = max.getLhs();
      rhs = max.getRhs();
      result = max.getResult();
    } else {
      continue;
    }

    if (!isRankedTensorOf(result, Float32Type::get(source.getContext()), shape))
      return std::nullopt;
    bool matches = (lhs == source && isZeroLike(rhs, shape)) ||
                   (rhs == source && isZeroLike(lhs, shape));
    if (!matches || found)
      return std::nullopt;
    found = result;
  }
  if (!found)
    return std::nullopt;
  return found;
}

std::optional<Value> getTruncF16Result(Value source, ArrayRef<int64_t> shape) {
  Value found;
  for (Operation *user : source.getUsers()) {
    auto trunc = dyn_cast<arith::TruncFOp>(user);
    if (!trunc || trunc.getIn() != source)
      continue;
    if (!isRankedTensorOf(trunc.getResult(),
                          Float16Type::get(source.getContext()), shape) ||
        found)
      return std::nullopt;
    found = trunc.getResult();
  }
  if (!found)
    return std::nullopt;
  return found;
}

std::optional<Value> getReluTruncF16Result(Value source,
                                           ArrayRef<int64_t> shape) {
  std::optional<Value> relu = getReluResult(source, shape);
  if (!relu)
    return std::nullopt;
  return getTruncF16Result(*relu, shape);
}

bool isExtOf(Value value, Value source, ArrayRef<int64_t> shape) {
  auto ext = value.getDefiningOp<arith::ExtFOp>();
  return ext && ext.getIn() == source &&
         isRankedTensorOf(ext.getResult(), Float32Type::get(value.getContext()),
                          shape);
}

bool isAllowedNNTopLevelOp(Operation &op) {
  if (op.getNumRegions() != 0)
    return false;
  return isa<triton::MakeRangeOp, triton::ExpandDimsOp, triton::SplatOp,
             triton::AddPtrOp, triton::BroadcastOp, triton::LoadOp,
             triton::DotOp, triton::StoreOp, triton::ReturnOp,
             arith::ConstantOp, arith::MulIOp, arith::AddIOp, arith::AddFOp,
             arith::MaxNumFOp, arith::MaximumFOp, arith::ExtFOp,
             arith::TruncFOp>(&op);
}

FailureOr<triton::SplatOp> getSingleSplatUser(Value scalar, Type elementType,
                                              int64_t nElements) {
  triton::SplatOp found;
  for (Operation *user : scalar.getUsers()) {
    auto splat = dyn_cast<triton::SplatOp>(user);
    if (!splat || found ||
        !isRankedVectorOf(splat.getResult(), elementType, nElements))
      return failure();
    found = splat;
  }
  if (!found)
    return failure();
  return found;
}

bool isReduceBlockArgPair(Value lhs, Value rhs, Block &block) {
  auto lhsArg = dyn_cast<BlockArgument>(lhs);
  auto rhsArg = dyn_cast<BlockArgument>(rhs);
  if (!lhsArg || !rhsArg || lhsArg.getOwner() != &block ||
      rhsArg.getOwner() != &block)
    return false;
  return ((lhsArg.getArgNumber() == 0 && rhsArg.getArgNumber() == 1) ||
          (lhsArg.getArgNumber() == 1 && rhsArg.getArgNumber() == 0));
}

FailureOr<ReductionKind> classifyScalarReduction(triton::ReduceOp reduce) {
  if (reduce.getAxis() != 0 || reduce->getNumOperands() != 1 ||
      reduce->getNumResults() != 1 ||
      reduce->getResult(0).getType() != Float32Type::get(reduce.getContext()))
    return failure();

  Region &combine = reduce.getCombineOp();
  if (!combine.hasOneBlock())
    return failure();
  Block &block = combine.front();
  if (block.getNumArguments() != 2)
    return failure();
  for (BlockArgument arg : block.getArguments()) {
    if (arg.getType() != Float32Type::get(reduce.getContext()))
      return failure();
  }

  auto ret = dyn_cast<triton::ReduceReturnOp>(block.getTerminator());
  if (!ret || ret->getNumOperands() != 1)
    return failure();

  Operation *producer = ret->getOperand(0).getDefiningOp();
  if (!producer || producer->getBlock() != &block ||
      &block.front() != producer || producer->getNextNode() != ret)
    return failure();

  if (auto max = dyn_cast<arith::MaxNumFOp>(producer)) {
    if (isReduceBlockArgPair(max.getLhs(), max.getRhs(), block))
      return ReductionKind::Max;
  } else if (auto max = dyn_cast<arith::MaximumFOp>(producer)) {
    if (isReduceBlockArgPair(max.getLhs(), max.getRhs(), block))
      return ReductionKind::Max;
  } else if (auto add = dyn_cast<arith::AddFOp>(producer)) {
    if (isReduceBlockArgPair(add.getLhs(), add.getRhs(), block))
      return ReductionKind::Sum;
  }
  return failure();
}

// Return true when `value` is transitively computed from `target`.  The FA
// recognizer uses this only for dataflow proof; it never selects a profile from
// a name or a fixed shape.
static bool valueDependsOn(Value value, Value target,
                           llvm::DenseSet<Value> &seen) {
  if (value == target)
    return true;
  if (!seen.insert(value).second)
    return false;
  Operation *def = value.getDefiningOp();
  if (!def)
    return false;
  for (Value operand : def->getOperands())
    if (valueDependsOn(operand, target, seen))
      return true;
  return false;
}

static bool valueDependsOn(Value value, Value target) {
  llvm::DenseSet<Value> seen;
  return valueDependsOn(value, target, seen);
}

static FailureOr<ReductionKind>
classifyFlashAttentionRowReduction(triton::ReduceOp reduce) {
  if (reduce.getAxis() != 1 || reduce->getNumOperands() != 1 ||
      reduce->getNumResults() != 1)
    return failure();
  Value result = reduce->getResult(0);
  auto resultType = dyn_cast<RankedTensorType>(result.getType());
  if (!resultType || resultType.getRank() != 1 ||
      resultType.getElementType() != Float32Type::get(reduce.getContext()))
    return failure();
  Region &combine = reduce.getCombineOp();
  if (!combine.hasOneBlock())
    return failure();
  Block &block = combine.front();
  if (block.getNumArguments() != 2)
    return failure();
  for (BlockArgument arg : block.getArguments())
    if (arg.getType() != Float32Type::get(reduce.getContext()))
      return failure();
  auto ret = dyn_cast<triton::ReduceReturnOp>(block.getTerminator());
  if (!ret || ret->getNumOperands() != 1)
    return failure();
  Operation *producer = ret->getOperand(0).getDefiningOp();
  if (!producer || producer->getBlock() != &block)
    return failure();
  if (auto max = dyn_cast<arith::MaxNumFOp>(producer)) {
    if (isReduceBlockArgPair(max.getLhs(), max.getRhs(), block))
      return ReductionKind::Max;
  } else if (auto max = dyn_cast<arith::MaximumFOp>(producer)) {
    if (isReduceBlockArgPair(max.getLhs(), max.getRhs(), block))
      return ReductionKind::Max;
  } else if (auto add = dyn_cast<arith::AddFOp>(producer)) {
    if (isReduceBlockArgPair(add.getLhs(), add.getRhs(), block))
      return ReductionKind::Sum;
  }
  return failure();
}

static std::optional<ReductionKind>
classifyFlashAttentionReductionOperation(Operation *op) {
  if (auto reduce = dyn_cast<triton::ReduceOp>(op)) {
    FailureOr<ReductionKind> kind = classifyFlashAttentionRowReduction(reduce);
    if (succeeded(kind))
      return *kind;
    return std::nullopt;
  }
  auto call = dyn_cast<triton::CallOp>(op);
  if (!call || call->getNumOperands() != 1 || call->getNumResults() != 1)
    return std::nullopt;
  auto resultType = dyn_cast<RankedTensorType>(call->getResult(0).getType());
  auto inputType = dyn_cast<RankedTensorType>(call->getOperand(0).getType());
  if (!resultType || !inputType || resultType.getRank() != 1 ||
      inputType.getRank() != 2 ||
      resultType.getElementType() != Float32Type::get(call.getContext()) ||
      inputType.getElementType() != Float32Type::get(call.getContext()) ||
      resultType.getShape()[0] != inputType.getShape()[0])
    return std::nullopt;
  StringRef callee = call.getCallee();
  if (callee.contains(".max__"))
    return ReductionKind::Max;
  if (callee.contains(".sum__"))
    return ReductionKind::Sum;
  return std::nullopt;
}

static bool isNestedInFlashLoop(Operation *op, triton::FuncOp func) {
  for (Operation *parent = op->getParentOp(); parent && parent != func;
       parent = parent->getParentOp())
    if (isa<scf::ForOp>(parent))
      return true;
  return false;
}

static void collectFlashPointerArgs(Value value, Block &entry,
                                    SmallVectorImpl<int64_t> &args,
                                    llvm::DenseSet<Value> &seen) {
  if (!seen.insert(value).second)
    return;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (arg.getOwner() == &entry && isF16Ptr(arg.getType())) {
      int64_t index = static_cast<int64_t>(arg.getArgNumber());
      bool present = false;
      for (int64_t existing : args)
        present |= existing == index;
      if (!present)
        args.push_back(index);
    }
    return;
  }
  Operation *def = value.getDefiningOp();
  if (!def)
    return;
  for (Value operand : def->getOperands())
    collectFlashPointerArgs(operand, entry, args, seen);
}

static std::optional<int64_t> traceFlashPointerArg(Value value, Block &entry) {
  SmallVector<int64_t, 4> args;
  llvm::DenseSet<Value> seen;
  collectFlashPointerArgs(value, entry, args, seen);
  if (args.size() != 1)
    return std::nullopt;
  return args.front();
}

std::optional<int64_t> getSplatI32Constant(Value value) {
  // Triton emits i32 loop bounds through an identity arith.bitcast.  Follow
  // that cast while keeping the accepted form strictly scalar/splat-i32.
  if (auto bitcast = value.getDefiningOp<arith::BitcastOp>())
    return getSplatI32Constant(bitcast.getIn());
  auto constant = value.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return std::nullopt;

  Attribute attr = constant.getValue();
  if (auto intAttr = dyn_cast<IntegerAttr>(attr))
    return intAttr.getInt();

  auto dense = dyn_cast<DenseIntElementsAttr>(attr);
  if (!dense || !dense.isSplat())
    return std::nullopt;
  return dense.getSplatValue<APInt>().getSExtValue();
}

// Return the normalized PV division when the producer has one explicit,
// side-effect-free addf of a zero tensor around it.  Triton may materialize a
// harmless zero correction before the final truncation; accept only that
// exact form so arbitrary arithmetic around the result remains rejected.
static arith::DivFOp traceFlashNormalizedDivision(Value value) {
  if (auto div = value.getDefiningOp<arith::DivFOp>())
    return div;

  auto add = value.getDefiningOp<arith::AddFOp>();
  if (!add || add.getNumOperands() != 2 ||
      add.getLhs().getType() != add.getResult().getType() ||
      add.getRhs().getType() != add.getResult().getType())
    return arith::DivFOp();

  auto isZeroLike = [&](Value candidate, Value reference) {
    auto type = dyn_cast<RankedTensorType>(reference.getType());
    return type && isZeroF32Tensor(candidate, type.getShape());
  };
  bool lhsZero = isZeroLike(add.getLhs(), add.getRhs());
  bool rhsZero = isZeroLike(add.getRhs(), add.getLhs());
  if (lhsZero == rhsZero)
    return arith::DivFOp();
  Value normalized = lhsZero ? add.getRhs() : add.getLhs();
  return normalized.getDefiningOp<arith::DivFOp>();
}

std::optional<int64_t> getMaskLogicalN(Value mask, Value range,
                                       int64_t nElements) {
  auto cmp = mask.getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
      cmp.getLhs() != range)
    return std::nullopt;

  auto logicalN = getSplatI32Constant(cmp.getRhs());
  if (!logicalN || *logicalN <= 0 || *logicalN > nElements)
    return std::nullopt;
  return logicalN;
}

static FailureOr<CompactVectorMemoryMatch>
recognizeCompactVectorMemory(triton::FuncOp func, Block &entry,
                             ArrayRef<triton::MakeRangeOp> ranges,
                             ArrayRef<triton::LoadOp> loads,
                             triton::StoreOp store, int64_t expectedInputs) {
  FunctionType functionType = func.getFunctionType();
  if (functionType.getNumInputs() != expectedInputs ||
      functionType.getNumResults() != 0)
    return failure();

  for (Type input : functionType.getInputs()) {
    if (!isF16Ptr(input))
      return failure();
  }

  if (ranges.size() != 1)
    return failure();

  triton::MakeRangeOp range = ranges.front();
  int64_t nElements = range.getEndAttr().getInt();
  if (range.getStartAttr().getInt() != 0 || nElements <= 0 ||
      !isRankedVectorOf(range.getResult(),
                        IntegerType::get(func.getContext(), 32), nElements))
    return failure();

  CompactVectorMemoryMatch match;
  match.nElements = nElements;
  match.logicalN = nElements;

  llvm::DenseMap<Value, int64_t> splatToArg;
  for (Operation &op : entry.getOperations()) {
    if (auto splat = dyn_cast<triton::SplatOp>(&op)) {
      Value src = splat.getSrc();
      if (auto blockArg = dyn_cast<BlockArgument>(src)) {
        if (blockArg.getOwner() == &entry)
          splatToArg[splat.getResult()] = blockArg.getArgNumber();
      }
    }
  }

  for (Operation &op : entry.getOperations()) {
    if (auto addPtr = dyn_cast<triton::AddPtrOp>(&op)) {
      auto found = splatToArg.find(addPtr.getPtr());
      if (found != splatToArg.end() && addPtr.getOffset() == range.getResult())
        match.ptrToArg[addPtr.getResult()] = found->second;
    }
  }

  Value mask = store.getMask();
  match.masked = static_cast<bool>(mask);
  if (match.masked) {
    auto maybeLogicalN = getMaskLogicalN(mask, range.getResult(), nElements);
    if (!maybeLogicalN || nElements % 16 != 0)
      return failure();
    match.logicalN = *maybeLogicalN;
  } else if (nElements % 16 != 0) {
    return failure();
  }

  for (triton::LoadOp load : loads) {
    auto found = match.ptrToArg.find(load.getPtr());
    if (found == match.ptrToArg.end())
      return failure();
    if (load.getMask() != mask)
      return failure();
    match.loadToArg[load.getResult()] = found->second;
  }

  return match;
}

static bool matchAddOp(Operation &op, Value &lhs, Value &rhs, Value &result) {
  auto add = dyn_cast<arith::AddFOp>(&op);
  if (!add)
    return false;
  lhs = add.getLhs();
  rhs = add.getRhs();
  result = add.getResult();
  return true;
}

static std::optional<exec::ExecutableCompactVectorBinaryOpcode>
classifyElementwise1DBinaryOp(Operation &op, Value &lhs, Value &rhs,
                              Value &result) {
  if (auto add = dyn_cast<arith::AddFOp>(&op)) {
    lhs = add.getLhs();
    rhs = add.getRhs();
    result = add.getResult();
    return exec::ExecutableCompactVectorBinaryOpcode::Add;
  }
  if (auto mul = dyn_cast<arith::MulFOp>(&op)) {
    lhs = mul.getLhs();
    rhs = mul.getRhs();
    result = mul.getResult();
    return exec::ExecutableCompactVectorBinaryOpcode::Mul;
  }
  return std::nullopt;
}

FailureOr<AddOperands> recognizeAdd(triton::FuncOp func) {
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();

  Block &entry = func.getBody().front();

  SmallVector<triton::MakeRangeOp> ranges;
  SmallVector<triton::LoadOp> loads;
  SmallVector<Operation *> binaryOps;
  SmallVector<triton::StoreOp> stores;
  for (Operation &op : entry.getOperations()) {
    if (op.getNumRegions() != 0)
      return failure();
    if (auto range = dyn_cast<triton::MakeRangeOp>(&op))
      ranges.push_back(range);
    else if (auto load = dyn_cast<triton::LoadOp>(&op))
      loads.push_back(load);
    else {
      Value lhs;
      Value rhs;
      Value result;
      if (matchAddOp(op, lhs, rhs, result))
        binaryOps.push_back(&op);
      else if (auto store = dyn_cast<triton::StoreOp>(&op))
        stores.push_back(store);
      else if (isa<triton::SplatOp, triton::AddPtrOp, triton::ReturnOp,
                   arith::ConstantOp, arith::CmpIOp, arith::TruncFOp>(&op))
        continue;
      else
        return failure();
    }
  }

  if (ranges.size() != 1 || loads.size() != 2 || binaryOps.size() != 1 ||
      stores.size() != 1)
    return failure();

  triton::StoreOp store = stores.front();
  FailureOr<CompactVectorMemoryMatch> memory =
      recognizeCompactVectorMemory(func, entry, ranges, loads, store,
                                   /*expectedInputs=*/3);
  if (failed(memory))
    return failure();
  int64_t nElements = memory->nElements;

  Value binaryLhs;
  Value binaryRhs;
  Value binaryResult;
  if (!matchAddOp(*binaryOps.front(), binaryLhs, binaryRhs, binaryResult))
    return failure();
  if (!isRankedVectorOf(binaryResult, Float16Type::get(func.getContext()),
                        nElements))
    return failure();

  if (store.getValue() != binaryResult)
    return failure();

  auto lhs = memory->loadToArg.find(binaryLhs);
  auto rhs = memory->loadToArg.find(binaryRhs);
  auto out = memory->ptrToArg.find(store.getPtr());
  if (lhs == memory->loadToArg.end() || rhs == memory->loadToArg.end() ||
      out == memory->ptrToArg.end())
    return failure();

  AddOperands operands;
  operands.anchor = opAnchor(store.getOperation());
  operands.n = nElements;
  operands.logicalN = memory->logicalN;
  operands.masked = memory->masked;
  operands.out = out->second;
  operands.lhs = lhs->second;
  operands.rhs = rhs->second;
  return operands;
}

static FailureOr<Elementwise1DValueGraphMatch>
recognizeElementwise1DValueGraph(triton::FuncOp func) {
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();

  Block &entry = func.getBody().front();

  SmallVector<triton::MakeRangeOp> ranges;
  SmallVector<triton::LoadOp> loads;
  SmallVector<Operation *> binaryOps;
  SmallVector<triton::StoreOp> stores;
  for (Operation &op : entry.getOperations()) {
    if (op.getNumRegions() != 0)
      return failure();
    if (auto range = dyn_cast<triton::MakeRangeOp>(&op)) {
      ranges.push_back(range);
    } else if (auto load = dyn_cast<triton::LoadOp>(&op)) {
      loads.push_back(load);
    } else {
      Value lhs;
      Value rhs;
      Value result;
      if (classifyElementwise1DBinaryOp(op, lhs, rhs, result))
        binaryOps.push_back(&op);
      else if (auto store = dyn_cast<triton::StoreOp>(&op))
        stores.push_back(store);
      else if (isa<triton::SplatOp, triton::AddPtrOp, triton::ReturnOp,
                   arith::ConstantOp, arith::CmpIOp, arith::TruncFOp>(&op))
        continue;
      else
        return failure();
    }
  }

  if (loads.size() < 2 || loads.size() > 4 || binaryOps.empty() ||
      binaryOps.size() > 3 || stores.size() != 1)
    return failure();

  triton::StoreOp store = stores.front();
  FailureOr<CompactVectorMemoryMatch> memory =
      recognizeCompactVectorMemory(func, entry, ranges, loads, store,
                                   /*expectedInputs=*/loads.size() + 1);
  // 256 = one full V256 (the hardware vector width), the largest contig
  // load_contig<1> on real hardware via the board NVEC fallback (see
  // RPU_BOARD_LOAD_CONTIG_NVEC gate in RPUExecutableEmitter::emitLoadContig).
  // The default legacy path emits load_contig<n> with n in element count, so
  // 256 still fits in that path's tile shape.
  if (failed(memory) || memory->nElements > 256)
    return failure();

  Elementwise1DValueGraphMatch graph;
  graph.anchor = opAnchor(store.getOperation());
  graph.n = memory->nElements;
  graph.logicalN = memory->logicalN;
  graph.masked = memory->masked;

  llvm::DenseMap<Value, int64_t> valueToSlot;
  for (triton::LoadOp load : loads) {
    auto found = memory->loadToArg.find(load.getResult());
    if (found == memory->loadToArg.end())
      return failure();
    valueToSlot[load.getResult()] = graph.inputArgIndices.size();
    graph.inputArgIndices.push_back(static_cast<unsigned>(found->second));
  }

  Value finalResult;
  for (Operation *op : binaryOps) {
    Value lhsValue;
    Value rhsValue;
    Value resultValue;
    std::optional<exec::ExecutableCompactVectorBinaryOpcode> opcode =
        classifyElementwise1DBinaryOp(*op, lhsValue, rhsValue, resultValue);
    if (!opcode ||
        !isRankedVectorOf(resultValue, Float16Type::get(func.getContext()),
                          memory->nElements))
      return failure();

    auto lhs = valueToSlot.find(lhsValue);
    auto rhs = valueToSlot.find(rhsValue);
    if (lhs == valueToSlot.end() || rhs == valueToSlot.end())
      return failure();

    graph.ops.push_back(exec::ExecutableCompactVectorBinaryBuildOp{
        *opcode, lhs->second, rhs->second});
    valueToSlot[resultValue] =
        graph.inputArgIndices.size() + graph.ops.size() - 1;
    finalResult = resultValue;
  }

  if (!finalResult || store.getValue() != finalResult)
    return failure();

  auto out = memory->ptrToArg.find(store.getPtr());
  if (out == memory->ptrToArg.end())
    return failure();
  graph.outputArgIndex = out->second;
  return graph;
}

FailureOr<Elementwise16ValueMapLoweringRequest>
recognizeElementwise16ValueMapRequest(triton::FuncOp func) {
  FailureOr<Elementwise1DValueGraphMatch> graph =
      recognizeElementwise1DValueGraph(func);
  if (failed(graph))
    return failure();

  Elementwise16ValueMapLoweringRequest request;
  request.n = graph->n;
  request.logicalN = graph->logicalN;
  request.masked = graph->masked;
  request.outputArgIndex = static_cast<unsigned>(graph->outputArgIndex);
  request.inputArgIndices = graph->inputArgIndices;
  request.ops.append(graph->ops.begin(), graph->ops.end());
  return request;
}

FailureOr<Elementwise1DExecutableRequest>
recognizeElementwise1DExecutableRequest(triton::FuncOp func) {
  FailureOr<Elementwise1DValueGraphMatch> graph =
      recognizeElementwise1DValueGraph(func);
  if (failed(graph))
    return failure();

  Elementwise1DExecutableRequest request;
  request.anchor = graph->anchor;
  request.n = graph->n;
  request.logicalN = graph->logicalN;
  request.masked = graph->masked;
  request.outputArgIndex = static_cast<unsigned>(graph->outputArgIndex);
  request.inputArgIndices = graph->inputArgIndices;
  request.ops.append(graph->ops.begin(), graph->ops.end());
  return request;
}

FailureOr<GemmOperands> recognizeGemm(triton::FuncOp func) {
  if (func->getParentOfType<ModuleOp>()->hasAttr("rpu.pl_m") ||
      (func.getNumArguments() && func.getArgAttr(0, "tt.rpu.pl_profile"))) {
    auto pl = pl_detail::recognize(func);
    if (!pl)
      return failure();
    return GemmOperands{functionAnchor(func),
                        pl->m,
                        pl->localN(),
                        pl->localK(),
                        pl->fullKAccumulation ? 0 : 4,
                        pl->fullKAccumulation ? 1 : 0,
                        pl->fullKAccumulation ? 2 : 1,
                        *pl};
  }
  FunctionType functionType = func.getFunctionType();
  if (functionType.getNumInputs() != 3 || functionType.getNumResults() != 0)
    return failure();

  for (Type input : functionType.getInputs()) {
    if (!isF16Ptr(input))
      return failure();
  }
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();

  Block &entry = func.getBody().front();

  SmallVector<triton::LoadOp> loads;
  SmallVector<triton::DotOp> dots;
  SmallVector<triton::StoreOp> stores;
  for (Operation &op : entry.getOperations()) {
    if (op.getNumRegions() != 0)
      return failure();
    if (auto load = dyn_cast<triton::LoadOp>(&op))
      loads.push_back(load);
    else if (auto dot = dyn_cast<triton::DotOp>(&op))
      dots.push_back(dot);
    else if (auto store = dyn_cast<triton::StoreOp>(&op))
      stores.push_back(store);
    else if (isa<triton::MakeRangeOp, triton::ExpandDimsOp, triton::SplatOp,
                 triton::AddPtrOp, triton::BroadcastOp, triton::ReturnOp,
                 arith::ConstantOp, arith::MulIOp, arith::TruncFOp>(&op))
      continue;
    else
      return failure();
  }

  if (loads.size() != 2 || dots.size() != 1 || stores.size() != 1)
    return failure();

  triton::DotOp dot = dots.front();
  auto lhsType = dyn_cast<RankedTensorType>(dot.getA().getType());
  auto rhsType = dyn_cast<RankedTensorType>(dot.getB().getType());
  auto resultType = dyn_cast<RankedTensorType>(dot.getD().getType());
  if (!lhsType || !rhsType || !resultType || lhsType.getRank() != 2 ||
      rhsType.getRank() != 2 || resultType.getRank() != 2 ||
      lhsType.getElementType() != Float16Type::get(func.getContext()) ||
      rhsType.getElementType() != Float16Type::get(func.getContext()) ||
      resultType.getElementType() != Float32Type::get(func.getContext()))
    return failure();

  int64_t m = lhsType.getShape()[0];
  int64_t k = lhsType.getShape()[1];
  int64_t rhsK = rhsType.getShape()[0];
  int64_t n = rhsType.getShape()[1];
  if (m <= 0 || k <= 0 || n <= 0 || rhsK != k ||
      resultType.getShape()[0] != m || resultType.getShape()[1] != n)
    return failure();
  if (!isZeroF32Tensor(dot.getC(), {m, n}))
    return failure();

  llvm::DenseMap<Value, triton::LoadOp> loadByResult;
  for (triton::LoadOp load : loads) {
    if (load.getMask())
      return failure();
    loadByResult[load.getResult()] = load;
  }

  auto lhsLoad = loadByResult.find(dot.getA());
  auto rhsLoad = loadByResult.find(dot.getB());
  if (lhsLoad == loadByResult.end() || rhsLoad == loadByResult.end())
    return failure();
  if (!isRankedTensorOf(lhsLoad->second.getResult(),
                        Float16Type::get(func.getContext()), {m, k}) ||
      !isRankedTensorOf(rhsLoad->second.getResult(),
                        Float16Type::get(func.getContext()), {k, n}))
    return failure();

  triton::StoreOp store = stores.front();
  if (store.getMask())
    return failure();

  Value storeValue = store.getValue();
  if (storeValue != dot.getD()) {
    auto trunc = storeValue.getDefiningOp<arith::TruncFOp>();
    if (!trunc || trunc.getIn() != dot.getD() ||
        !isRankedTensorOf(trunc.getResult(),
                          Float16Type::get(func.getContext()), {m, n}))
      return failure();
  }
  if (!isRankedTensorOfF16Ptr(store.getPtr(), {m, n}))
    return failure();

  std::optional<int64_t> lhsArg =
      matchRowMajorF16Pointer(lhsLoad->second.getPtr(), entry, m, k,
                              /*rowStride=*/k);
  std::optional<int64_t> rhsArg =
      matchRowMajorF16Pointer(rhsLoad->second.getPtr(), entry, k, n,
                              /*rowStride=*/n);
  std::optional<int64_t> outArg =
      matchRowMajorF16Pointer(store.getPtr(), entry, m, n, /*rowStride=*/n);
  if (!lhsArg || !rhsArg || !outArg)
    return failure();

  GemmOperands operands;
  operands.anchor = opAnchor(store.getOperation());
  operands.m = m;
  operands.n = n;
  operands.k = k;
  operands.out = *outArg;
  operands.lhs = *lhsArg;
  operands.rhs = *rhsArg;
  return operands;
}

FailureOr<SoftmaxOperands> recognizeSoftmax(triton::FuncOp func) {
  FunctionType functionType = func.getFunctionType();
  if (functionType.getNumInputs() != 2 || functionType.getNumResults() != 0)
    return failure();

  for (Type input : functionType.getInputs()) {
    if (!isF16Ptr(input))
      return failure();
  }
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();

  Block &entry = func.getBody().front();

  SmallVector<triton::MakeRangeOp> ranges;
  SmallVector<triton::LoadOp> loads;
  SmallVector<triton::ReduceOp> reductions;
  SmallVector<arith::ExtFOp> exts;
  SmallVector<arith::SubFOp> subs;
  SmallVector<Operation *> exps;
  SmallVector<arith::DivFOp> divs;
  SmallVector<arith::TruncFOp> truncs;
  SmallVector<triton::StoreOp> stores;

  for (Operation &op : entry.getOperations()) {
    if (auto range = dyn_cast<triton::MakeRangeOp>(&op))
      ranges.push_back(range);
    else if (auto load = dyn_cast<triton::LoadOp>(&op))
      loads.push_back(load);
    else if (auto reduce = dyn_cast<triton::ReduceOp>(&op))
      reductions.push_back(reduce);
    else if (op.getNumRegions() != 0)
      return failure();
    else if (auto ext = dyn_cast<arith::ExtFOp>(&op))
      exts.push_back(ext);
    else if (auto sub = dyn_cast<arith::SubFOp>(&op))
      subs.push_back(sub);
    else if (isa<math::ExpOp>(&op) || op.getName().getStringRef() == "math.exp")
      exps.push_back(&op);
    else if (auto div = dyn_cast<arith::DivFOp>(&op))
      divs.push_back(div);
    else if (auto trunc = dyn_cast<arith::TruncFOp>(&op))
      truncs.push_back(trunc);
    else if (auto store = dyn_cast<triton::StoreOp>(&op))
      stores.push_back(store);
    else if (isa<triton::SplatOp, triton::AddPtrOp, triton::ReturnOp>(&op))
      continue;
    else
      return failure();
  }

  if (ranges.size() != 1 || loads.size() != 1 || reductions.size() != 2 ||
      exts.size() != 1 || subs.size() != 1 || exps.size() != 1 ||
      truncs.size() != 1 || stores.size() != 1)
    return failure();

  triton::MakeRangeOp range = ranges.front();
  int64_t nElements = range.getEndAttr().getInt();
  if (range.getStartAttr().getInt() != 0 || nElements <= 0 ||
      nElements % 16 != 0 ||
      !isRankedVectorOf(range.getResult(),
                        IntegerType::get(func.getContext(), 32), nElements))
    return failure();

  triton::LoadOp load = loads.front();
  if (load.getMask() || load.getOther() ||
      !isRankedVectorOf(load.getResult(), Float16Type::get(func.getContext()),
                        nElements))
    return failure();

  arith::ExtFOp ext = exts.front();
  if (ext.getIn() != load.getResult() ||
      !isRankedVectorOf(ext.getResult(), Float32Type::get(func.getContext()),
                        nElements))
    return failure();

  Value maxScalar;
  Value sumScalar;
  for (triton::ReduceOp reduce : reductions) {
    FailureOr<ReductionKind> kind = classifyScalarReduction(reduce);
    if (failed(kind))
      return failure();
    if (*kind == ReductionKind::Max) {
      if (maxScalar || reduce->getOperand(0) != ext.getResult())
        return failure();
      maxScalar = reduce->getResult(0);
    }
  }
  if (!maxScalar)
    return failure();

  FailureOr<triton::SplatOp> maybeMaxSplat = getSingleSplatUser(
      maxScalar, Float32Type::get(func.getContext()), nElements);
  if (failed(maybeMaxSplat))
    return failure();
  triton::SplatOp maxSplat = *maybeMaxSplat;

  arith::SubFOp sub = subs.front();
  if (sub.getLhs() != ext.getResult() || sub.getRhs() != maxSplat.getResult() ||
      !isRankedVectorOf(sub.getResult(), Float32Type::get(func.getContext()),
                        nElements))
    return failure();

  Operation *exp = exps.front();
  if (exp->getNumOperands() != 1 || exp->getNumResults() != 1 ||
      exp->getOperand(0) != sub.getResult() ||
      !isRankedVectorOf(exp->getResult(0), Float32Type::get(func.getContext()),
                        nElements))
    return failure();

  for (triton::ReduceOp reduce : reductions) {
    FailureOr<ReductionKind> kind = classifyScalarReduction(reduce);
    if (failed(kind))
      return failure();
    if (*kind == ReductionKind::Sum) {
      if (sumScalar || reduce->getOperand(0) != exp->getResult(0))
        return failure();
      sumScalar = reduce->getResult(0);
    }
  }
  if (!sumScalar)
    return failure();

  FailureOr<triton::SplatOp> maybeSumSplat = getSingleSplatUser(
      sumScalar, Float32Type::get(func.getContext()), nElements);
  if (failed(maybeSumSplat))
    return failure();
  triton::SplatOp sumSplat = *maybeSumSplat;

  if (divs.size() != 1)
    return failure();
  arith::DivFOp div = divs.front();
  if (div.getLhs() != exp->getResult(0) || div.getRhs() != sumSplat.getResult())
    return failure();
  Value normalized = div.getResult();
  if (!isRankedVectorOf(normalized, Float32Type::get(func.getContext()),
                        nElements))
    return failure();

  arith::TruncFOp trunc = truncs.front();
  if (trunc.getIn() != normalized ||
      !isRankedVectorOf(trunc.getResult(), Float16Type::get(func.getContext()),
                        nElements))
    return failure();

  triton::StoreOp store = stores.front();
  if (store.getMask() || store.getValue() != trunc.getResult() ||
      !isRankedTensorOfF16Ptr(store.getPtr(), {nElements}))
    return failure();

  llvm::DenseMap<Value, int64_t> ptrToArg;
  for (Operation &op : entry.getOperations()) {
    if (auto splat = dyn_cast<triton::SplatOp>(&op)) {
      if (std::optional<int64_t> arg =
              getEntryBlockArgNumber(splat.getSrc(), entry))
        ptrToArg[splat.getResult()] = *arg;
    } else if (auto addPtr = dyn_cast<triton::AddPtrOp>(&op)) {
      auto found = ptrToArg.find(addPtr.getPtr());
      if (found != ptrToArg.end() && addPtr.getOffset() == range.getResult())
        ptrToArg[addPtr.getResult()] = found->second;
    }
  }

  auto inputArg = ptrToArg.find(load.getPtr());
  auto outArg = ptrToArg.find(store.getPtr());
  if (inputArg == ptrToArg.end() || outArg == ptrToArg.end())
    return failure();

  SoftmaxOperands operands;
  operands.anchor = opAnchor(store.getOperation());
  operands.n = nElements;
  operands.out = outArg->second;
  operands.input = inputArg->second;
  return operands;
}

FailureOr<ConvKxKOperands> recognizeConvKxK(triton::FuncOp func) {
  FunctionType functionType = func.getFunctionType();
  if (functionType.getNumInputs() != 3 || functionType.getNumResults() != 0)
    return failure();
  for (Type input : functionType.getInputs()) {
    if (!isF16Ptr(input))
      return failure();
  }
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();

  Block &entry = func.getBody().front();
  SmallVector<triton::DotOp> dots;
  SmallVector<triton::StoreOp> stores;
  for (Operation &op : entry.getOperations()) {
    if (!isAllowedNNTopLevelOp(op))
      return failure();
    if (auto dot = dyn_cast<triton::DotOp>(&op))
      dots.push_back(dot);
    else if (auto store = dyn_cast<triton::StoreOp>(&op))
      stores.push_back(store);
  }

  int64_t kernelArea = dots.size();
  int64_t kernelSize = 0;
  while (kernelSize * kernelSize < kernelArea)
    ++kernelSize;
  if (kernelArea <= 1 || kernelSize * kernelSize != kernelArea ||
      stores.size() != 1)
    return failure();

  std::optional<DotShape> firstShape = getF16DotShape(dots.front());
  if (!firstShape)
    return failure();
  int64_t m = firstShape->m;
  int64_t inChannels = firstShape->k;
  int64_t outChannels = firstShape->n;

  std::optional<LoadRole> firstInput =
      getLoadedF16MatrixRole(dots.front().getA(), entry, inChannels);
  std::optional<LoadRole> firstWeight =
      getLoadedF16MatrixRole(dots.front().getB(), entry, outChannels);
  if (!firstInput || !firstWeight || firstInput->rows != m ||
      firstInput->cols != inChannels || firstInput->rowBase != 0 ||
      firstWeight->rows != inChannels || firstWeight->cols != outChannels ||
      firstWeight->rowBase != 0)
    return failure();

  std::optional<Value> acc;
  SmallVector<int64_t> inputRowBases;
  for (auto [dotIndex, dot] : llvm::enumerate(dots)) {
    std::optional<DotShape> shape = getF16DotShape(dot);
    if (!shape || shape->m != m || shape->k != inChannels ||
        shape->n != outChannels)
      return failure();

    std::optional<LoadRole> input =
        getLoadedF16MatrixRole(dot.getA(), entry, inChannels);
    std::optional<LoadRole> weight =
        getLoadedF16MatrixRole(dot.getB(), entry, outChannels);
    if (!input || !weight || input->arg != firstInput->arg ||
        input->rows != m || input->cols != inChannels ||
        weight->arg != firstWeight->arg || weight->rows != inChannels ||
        weight->cols != outChannels ||
        weight->rowBase != static_cast<int64_t>(dotIndex) * inChannels)
      return failure();
    inputRowBases.push_back(input->rowBase);

    if (acc) {
      if (dot.getC() != *acc)
        return failure();
    } else if (!isZeroLike(dot.getC(), {m, outChannels})) {
      return failure();
    }
    acc = dot.getD();
  }
  std::optional<int64_t> inputWidth =
      deriveWindowInputWidth(inputRowBases, kernelSize);
  if (!inputWidth)
    return failure();

  triton::StoreOp store = stores.front();
  if (store.getMask())
    return failure();
  auto trunc = store.getValue().getDefiningOp<arith::TruncFOp>();
  if (!trunc || trunc.getIn() != *acc ||
      !isRankedTensorOf(trunc.getResult(), Float16Type::get(func.getContext()),
                        {m, outChannels}))
    return failure();

  std::optional<LoadRole> outAccess = matchRowMajorF16PointerAccess(
      store.getPtr(), entry, m, outChannels, outChannels);
  if (!outAccess || outAccess->rowBase != 0)
    return failure();

  ConvKxKOperands operands;
  operands.anchor = opAnchor(store.getOperation());
  operands.kernelSize = kernelSize;
  operands.m = m;
  operands.inChannels = inChannels;
  operands.outChannels = outChannels;
  operands.inputWidth = *inputWidth;
  operands.out = outAccess->arg;
  operands.input = firstInput->arg;
  operands.weight = firstWeight->arg;
  return operands;
}

FailureOr<ResNetBlockOperands> recognizeResNetBlock(triton::FuncOp func) {
  FunctionType functionType = func.getFunctionType();
  if (functionType.getNumInputs() != 4 || functionType.getNumResults() != 0)
    return failure();
  for (Type input : functionType.getInputs()) {
    if (!isF16Ptr(input))
      return failure();
  }
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();

  Block &entry = func.getBody().front();
  SmallVector<triton::DotOp> dots;
  SmallVector<triton::StoreOp> stores;
  for (Operation &op : entry.getOperations()) {
    if (!isAllowedNNTopLevelOp(op))
      return failure();
    if (auto dot = dyn_cast<triton::DotOp>(&op))
      dots.push_back(dot);
    else if (auto store = dyn_cast<triton::StoreOp>(&op))
      stores.push_back(store);
  }
  if (dots.size() != 2 || stores.size() != 1)
    return failure();

  std::optional<DotShape> dot1Shape = getF16DotShape(dots[0]);
  std::optional<DotShape> dot2Shape = getF16DotShape(dots[1]);
  if (!dot1Shape || !dot2Shape)
    return failure();
  int64_t m = dot1Shape->m;
  int64_t channels = dot1Shape->k;
  int64_t hidden = dot1Shape->n;
  if (dot2Shape->m != m || dot2Shape->k != hidden || dot2Shape->n != channels)
    return failure();

  std::optional<LoadRole> x =
      getLoadedF16MatrixRole(dots[0].getA(), entry, channels);
  std::optional<LoadRole> w1 =
      getLoadedF16MatrixRole(dots[0].getB(), entry, hidden);
  std::optional<LoadRole> w2 =
      getLoadedF16MatrixRole(dots[1].getB(), entry, channels);
  if (!x || !w1 || !w2 || x->rows != m || x->cols != channels ||
      x->rowBase != 0 || w1->rows != channels || w1->cols != hidden ||
      w1->rowBase != 0 || w2->rows != hidden || w2->cols != channels ||
      w2->rowBase != 0)
    return failure();

  std::optional<Value> relu1Fp16 =
      getReluTruncF16Result(dots[0].getD(), {m, hidden});
  if (!relu1Fp16 || dots[1].getA() != *relu1Fp16)
    return failure();

  Value skipF32;
  for (Operation *user : dots[0].getA().getUsers()) {
    if (auto ext = dyn_cast<arith::ExtFOp>(user)) {
      if (isExtOf(ext.getResult(), dots[0].getA(), {m, channels})) {
        if (skipF32)
          return failure();
        skipF32 = ext.getResult();
      }
    }
  }
  if (!skipF32)
    return failure();

  if (!isZeroLike(dots[0].getC(), {m, hidden}) || dots[1].getC() != skipF32)
    return failure();

  std::optional<Value> relu2 = getReluResult(dots[1].getD(), {m, channels});
  if (!relu2)
    return failure();
  std::optional<Value> storeValue = getTruncF16Result(*relu2, {m, channels});
  if (!storeValue)
    return failure();

  triton::StoreOp store = stores.front();
  if (store.getMask() || store.getValue() != *storeValue)
    return failure();
  std::optional<LoadRole> outAccess = matchRowMajorF16PointerAccess(
      store.getPtr(), entry, m, channels, channels);
  if (!outAccess || outAccess->rowBase != 0)
    return failure();

  ResNetBlockOperands operands;
  operands.anchor = opAnchor(store.getOperation());
  operands.m = m;
  operands.channels = channels;
  operands.hidden = hidden;
  operands.out = outAccess->arg;
  operands.x = x->arg;
  operands.w1 = w1->arg;
  operands.w2 = w2->arg;
  return operands;
}

FailureOr<ResNet50BottleneckOperands>
recognizeResNet50Bottleneck(triton::FuncOp func) {
  FunctionType functionType = func.getFunctionType();
  if (functionType.getNumInputs() != 5 || functionType.getNumResults() != 0)
    return failure();
  for (Type input : functionType.getInputs()) {
    if (!isF16Ptr(input))
      return failure();
  }
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();

  Block &entry = func.getBody().front();
  SmallVector<triton::DotOp> dots;
  SmallVector<triton::StoreOp> stores;
  for (Operation &op : entry.getOperations()) {
    if (!isAllowedNNTopLevelOp(op))
      return failure();
    if (auto dot = dyn_cast<triton::DotOp>(&op))
      dots.push_back(dot);
    else if (auto store = dyn_cast<triton::StoreOp>(&op))
      stores.push_back(store);
  }
  if (dots.size() < 3 || (dots.size() - 1) % 2 != 0 || stores.size() != 1)
    return failure();

  int64_t kernelArea = (dots.size() - 1) / 2;
  int64_t kernelSize = 0;
  while (kernelSize * kernelSize < kernelArea)
    ++kernelSize;
  if (kernelSize * kernelSize != kernelArea || kernelSize != 3)
    return failure();

  std::optional<DotShape> firstShape = getF16DotShape(dots[0]);
  if (!firstShape)
    return failure();
  int64_t m = firstShape->m;
  int64_t channels = firstShape->k;
  int64_t bottleneck = firstShape->n;

  std::optional<LoadRole> firstInput =
      getLoadedF16MatrixRole(dots[0].getA(), entry, channels);
  std::optional<LoadRole> w1 =
      getLoadedF16MatrixRole(dots[0].getB(), entry, bottleneck);
  if (!firstInput || !w1 || firstInput->rows != m ||
      firstInput->cols != channels || firstInput->rowBase != 0 ||
      w1->rows != channels || w1->cols != bottleneck || w1->rowBase != 0)
    return failure();

  std::optional<LoadRole> skipInput;
  std::optional<Value> conv2Acc;
  SmallVector<int64_t> inputRowBases;
  for (int64_t pairIndex = 0; pairIndex < kernelArea; ++pairIndex) {
    triton::DotOp conv1 = dots[pairIndex * 2];
    triton::DotOp conv2 = dots[pairIndex * 2 + 1];
    std::optional<DotShape> conv1Shape = getF16DotShape(conv1);
    std::optional<DotShape> conv2Shape = getF16DotShape(conv2);
    if (!conv1Shape || !conv2Shape || conv1Shape->m != m ||
        conv1Shape->k != channels || conv1Shape->n != bottleneck ||
        conv2Shape->m != m || conv2Shape->k != bottleneck ||
        conv2Shape->n != bottleneck)
      return failure();

    std::optional<LoadRole> input =
        getLoadedF16MatrixRole(conv1.getA(), entry, channels);
    std::optional<LoadRole> conv1W =
        getLoadedF16MatrixRole(conv1.getB(), entry, bottleneck);
    std::optional<LoadRole> conv2W =
        getLoadedF16MatrixRole(conv2.getB(), entry, bottleneck);
    if (!input || !conv1W || !conv2W || input->arg != firstInput->arg ||
        input->rows != m || input->cols != channels || conv1W->arg != w1->arg ||
        conv1W->rows != channels || conv1W->cols != bottleneck ||
        conv1W->rowBase != 0 || conv2W->rows != bottleneck ||
        conv2W->cols != bottleneck || conv2W->rowBase != pairIndex * bottleneck)
      return failure();
    inputRowBases.push_back(input->rowBase);
    if (pairIndex == 0) {
      skipInput = input;
    }

    std::optional<Value> relu1Fp16 =
        getReluTruncF16Result(conv1.getD(), {m, bottleneck});
    if (!relu1Fp16 || conv2.getA() != *relu1Fp16)
      return failure();

    if (!isZeroLike(conv1.getC(), {m, bottleneck}))
      return failure();
    if (conv2Acc) {
      if (conv2.getC() != *conv2Acc)
        return failure();
    } else if (!isZeroLike(conv2.getC(), {m, bottleneck})) {
      return failure();
    }
    conv2Acc = conv2.getD();
  }
  std::optional<int64_t> inputWidth =
      deriveWindowInputWidth(inputRowBases, kernelSize);
  if (!inputWidth)
    return failure();

  std::optional<LoadRole> w2 =
      getLoadedF16MatrixRole(dots[1].getB(), entry, bottleneck);
  if (!w2)
    return failure();
  for (int64_t pairIndex = 0; pairIndex < kernelArea; ++pairIndex) {
    std::optional<LoadRole> conv2W = getLoadedF16MatrixRole(
        dots[pairIndex * 2 + 1].getB(), entry, bottleneck);
    if (!conv2W || conv2W->arg != w2->arg || conv2W->rows != bottleneck ||
        conv2W->cols != bottleneck || conv2W->rowBase != pairIndex * bottleneck)
      return failure();
  }

  std::optional<Value> relu2Fp16 =
      getReluTruncF16Result(*conv2Acc, {m, bottleneck});
  if (!relu2Fp16)
    return failure();

  triton::DotOp finalDot = dots.back();
  std::optional<DotShape> finalShape = getF16DotShape(finalDot);
  std::optional<LoadRole> w3 =
      getLoadedF16MatrixRole(finalDot.getB(), entry, channels);
  if (!finalShape || finalShape->m != m || finalShape->k != bottleneck ||
      finalShape->n != channels || finalDot.getA() != *relu2Fp16 || !w3 ||
      w3->rows != bottleneck || w3->cols != channels || w3->rowBase != 0)
    return failure();

  Value skipF32;
  for (Operation *user : dots[0].getA().getUsers()) {
    if (auto ext = dyn_cast<arith::ExtFOp>(user)) {
      if (isExtOf(ext.getResult(), dots[0].getA(), {m, channels})) {
        if (skipF32)
          return failure();
        skipF32 = ext.getResult();
      }
    }
  }
  if (!skipF32)
    return failure();

  if (finalDot.getC() != skipF32)
    return failure();

  std::optional<Value> relu3 = getReluResult(finalDot.getD(), {m, channels});
  if (!relu3)
    return failure();
  std::optional<Value> storeValue = getTruncF16Result(*relu3, {m, channels});
  if (!storeValue)
    return failure();

  triton::StoreOp store = stores.front();
  if (store.getMask() || store.getValue() != *storeValue)
    return failure();
  std::optional<LoadRole> outAccess = matchRowMajorF16PointerAccess(
      store.getPtr(), entry, m, channels, channels);
  if (!outAccess || outAccess->rowBase != 0 || !skipInput)
    return failure();

  ResNet50BottleneckOperands operands;
  operands.anchor = opAnchor(store.getOperation());
  operands.kernelSize = kernelSize;
  operands.m = m;
  operands.channels = channels;
  operands.bottleneck = bottleneck;
  operands.inputWidth = *inputWidth;
  operands.out = outAccess->arg;
  operands.input = skipInput->arg;
  operands.w1 = w1->arg;
  operands.w2 = w2->arg;
  operands.w3 = w3->arg;
  return operands;
}

FailureOr<SqrtOperands> recognizeSqrt(triton::FuncOp func) {
  FunctionType functionType = func.getFunctionType();
  if (functionType.getNumInputs() != 2 || functionType.getNumResults() != 0)
    return failure();

  for (Type input : functionType.getInputs()) {
    if (!isF16Ptr(input))
      return failure();
  }
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();

  Block &entry = func.getBody().front();

  SmallVector<triton::MakeRangeOp> ranges;
  SmallVector<triton::LoadOp> loads;
  SmallVector<arith::ExtFOp> exts;
  SmallVector<Operation *> sqrts;
  SmallVector<arith::TruncFOp> truncs;
  SmallVector<triton::StoreOp> stores;

  for (Operation &op : entry.getOperations()) {
    if (auto range = dyn_cast<triton::MakeRangeOp>(&op))
      ranges.push_back(range);
    else if (auto load = dyn_cast<triton::LoadOp>(&op))
      loads.push_back(load);
    else if (op.getNumRegions() != 0)
      return failure();
    else if (auto ext = dyn_cast<arith::ExtFOp>(&op))
      exts.push_back(ext);
    else if (isa<math::SqrtOp>(&op) ||
             op.getName().getStringRef() == "math.sqrt")
      sqrts.push_back(&op);
    else if (auto trunc = dyn_cast<arith::TruncFOp>(&op))
      truncs.push_back(trunc);
    else if (auto store = dyn_cast<triton::StoreOp>(&op))
      stores.push_back(store);
    else if (isa<triton::SplatOp, triton::AddPtrOp, triton::ReturnOp,
                 arith::ConstantOp, arith::CmpIOp>(&op))
      continue;
    else
      return failure();
  }

  if (ranges.size() != 1 || loads.size() != 1 || exts.size() != 1 ||
      sqrts.size() != 1 || truncs.size() != 1 || stores.size() != 1)
    return failure();

  triton::StoreOp store = stores.front();
  FailureOr<CompactVectorMemoryMatch> memory =
      recognizeCompactVectorMemory(func, entry, ranges, loads, store,
                                   /*expectedInputs=*/2);
  if (failed(memory))
    return failure();
  int64_t nElements = memory->nElements;
  if (nElements <= 0 || nElements % 16 != 0)
    return failure();

  triton::LoadOp load = loads.front();
  if (load.getMask() || load.getOther() ||
      !isRankedVectorOf(load.getResult(), Float16Type::get(func.getContext()),
                        nElements))
    return failure();

  arith::ExtFOp ext = exts.front();
  if (ext.getIn() != load.getResult() ||
      !isRankedVectorOf(ext.getResult(), Float32Type::get(func.getContext()),
                        nElements))
    return failure();

  Operation *sqrt = sqrts.front();
  if (sqrt->getNumOperands() != 1 || sqrt->getNumResults() != 1 ||
      sqrt->getOperand(0) != ext.getResult() ||
      !isRankedVectorOf(sqrt->getResult(0), Float32Type::get(func.getContext()),
                        nElements))
    return failure();

  arith::TruncFOp trunc = truncs.front();
  if (trunc.getIn() != sqrt->getResult(0) ||
      !isRankedVectorOf(trunc.getResult(), Float16Type::get(func.getContext()),
                        nElements))
    return failure();

  if (store.getMask() || store.getValue() != trunc.getResult())
    return failure();

  auto inputArg = memory->loadToArg.find(load.getResult());
  auto outArg = memory->ptrToArg.find(store.getPtr());
  if (inputArg == memory->loadToArg.end() || outArg == memory->ptrToArg.end())
    return failure();

  SqrtOperands operands;
  operands.anchor = opAnchor(store.getOperation());
  operands.n = nElements;
  operands.out = outArg->second;
  operands.input = inputArg->second;
  return operands;
}

FailureOr<ReduceSumAllOperands> recognizeReduceSumAll(triton::FuncOp func) {
  FunctionType functionType = func.getFunctionType();
  if (functionType.getNumInputs() != 2 || functionType.getNumResults() != 0)
    return failure();

  for (Type input : functionType.getInputs()) {
    if (!isF16Ptr(input))
      return failure();
  }
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();

  Block &entry = func.getBody().front();

  SmallVector<triton::MakeRangeOp> ranges;
  SmallVector<triton::LoadOp> loads;
  SmallVector<triton::ReduceOp> reductions;
  SmallVector<triton::StoreOp> stores;

  for (Operation &op : entry.getOperations()) {
    if (auto range = dyn_cast<triton::MakeRangeOp>(&op))
      ranges.push_back(range);
    else if (auto load = dyn_cast<triton::LoadOp>(&op))
      loads.push_back(load);
    else if (auto reduce = dyn_cast<triton::ReduceOp>(&op))
      reductions.push_back(reduce);
    else if (op.getNumRegions() != 0)
      return failure();
    else if (auto store = dyn_cast<triton::StoreOp>(&op))
      stores.push_back(store);
    else if (isa<triton::SplatOp, triton::AddPtrOp, triton::ReturnOp,
                 arith::ConstantOp, arith::CmpIOp, arith::TruncFOp>(&op))
      continue;
    else
      return failure();
  }

  if (ranges.size() != 1 || loads.size() != 1 || reductions.size() != 1 ||
      stores.size() != 1)
    return failure();

  triton::MakeRangeOp range = ranges.front();
  int64_t nElements = range.getEndAttr().getInt();
  if (range.getStartAttr().getInt() != 0 || nElements <= 0 ||
      nElements % 16 != 0 ||
      !isRankedVectorOf(range.getResult(),
                        IntegerType::get(func.getContext(), 32), nElements))
    return failure();

  triton::LoadOp load = loads.front();
  if (load.getMask() || load.getOther() ||
      !isRankedVectorOf(load.getResult(), Float16Type::get(func.getContext()),
                        nElements))
    return failure();

  triton::ReduceOp reduce = reductions.front();
  Type f16 = Float16Type::get(func.getContext());
  if (reduce.getAxis() != 0 || reduce->getNumOperands() != 1 ||
      reduce->getNumResults() != 1 ||
      reduce->getOperand(0) != load.getResult() ||
      reduce->getResult(0).getType() != f16)
    return failure();

  Region &combine = reduce.getCombineOp();
  if (!combine.hasOneBlock())
    return failure();
  Block &block = combine.front();
  if (block.getNumArguments() != 2)
    return failure();
  for (BlockArgument arg : block.getArguments()) {
    if (arg.getType() != f16)
      return failure();
  }
  auto ret = dyn_cast<triton::ReduceReturnOp>(block.getTerminator());
  if (!ret || ret->getNumOperands() != 1)
    return failure();
  Operation *producer = ret->getOperand(0).getDefiningOp();
  if (!producer || producer->getBlock() != &block ||
      &block.front() != producer || producer->getNextNode() != ret)
    return failure();
  auto add = dyn_cast<arith::AddFOp>(producer);
  if (!add || !isReduceBlockArgPair(add.getLhs(), add.getRhs(), block))
    return failure();

  triton::StoreOp store = stores.front();
  if (store.getMask() || store.getValue() != reduce->getResult(0) ||
      store.getValue().getType() != f16)
    return failure();

  // Map load pointer (which goes through MakeRange/Splat/AddPtr) to its
  // source block argument, and require the store pointer to be a raw block
  // argument from the function entry.
  llvm::DenseMap<Value, int64_t> splatBlockArg;
  for (Operation &op : entry.getOperations()) {
    if (auto splat = dyn_cast<triton::SplatOp>(&op)) {
      if (auto blockArg = dyn_cast<BlockArgument>(splat.getSrc())) {
        if (blockArg.getOwner() == &entry)
          splatBlockArg[splat.getResult()] = blockArg.getArgNumber();
      }
    }
  }
  llvm::DenseMap<Value, int64_t> ptrToArg;
  for (Operation &op : entry.getOperations()) {
    if (auto addPtr = dyn_cast<triton::AddPtrOp>(&op)) {
      auto found = splatBlockArg.find(addPtr.getPtr());
      if (found != splatBlockArg.end() &&
          addPtr.getOffset() == range.getResult())
        ptrToArg[addPtr.getResult()] = found->second;
    }
  }

  auto inputArgIt = ptrToArg.find(load.getPtr());
  if (inputArgIt == ptrToArg.end())
    return failure();
  std::optional<int64_t> outArg = getEntryBlockArgNumber(store.getPtr(), entry);
  if (!outArg)
    return failure();

  ReduceSumAllOperands operands;
  operands.anchor = opAnchor(store.getOperation());
  operands.n = nElements;
  operands.out = *outArg;
  operands.input = inputArgIt->second;
  return operands;
}

FailureOr<ReluOperands> recognizeRelu(triton::FuncOp func) {
  FunctionType functionType = func.getFunctionType();
  if (functionType.getNumInputs() != 2 || functionType.getNumResults() != 0)
    return failure();

  for (Type input : functionType.getInputs()) {
    if (!isF16Ptr(input))
      return failure();
  }
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();

  Block &entry = func.getBody().front();

  SmallVector<triton::MakeRangeOp> ranges;
  SmallVector<triton::LoadOp> loads;
  SmallVector<arith::ExtFOp> exts;
  SmallVector<Operation *> maxes;
  SmallVector<arith::TruncFOp> truncs;
  SmallVector<triton::StoreOp> stores;

  for (Operation &op : entry.getOperations()) {
    if (auto range = dyn_cast<triton::MakeRangeOp>(&op))
      ranges.push_back(range);
    else if (auto load = dyn_cast<triton::LoadOp>(&op))
      loads.push_back(load);
    else if (op.getNumRegions() != 0)
      return failure();
    else if (auto ext = dyn_cast<arith::ExtFOp>(&op))
      exts.push_back(ext);
    else if (isa<arith::MaxNumFOp>(&op) || isa<arith::MaximumFOp>(&op))
      maxes.push_back(&op);
    else if (auto trunc = dyn_cast<arith::TruncFOp>(&op))
      truncs.push_back(trunc);
    else if (auto store = dyn_cast<triton::StoreOp>(&op))
      stores.push_back(store);
    else if (isa<triton::SplatOp, triton::AddPtrOp, triton::ReturnOp,
                 arith::ConstantOp, arith::CmpIOp>(&op))
      continue;
    else
      return failure();
  }

  if (ranges.size() != 1 || loads.size() != 1 || exts.size() != 1 ||
      maxes.size() != 1 || truncs.size() != 1 || stores.size() != 1)
    return failure();

  triton::StoreOp store = stores.front();
  FailureOr<CompactVectorMemoryMatch> memory =
      recognizeCompactVectorMemory(func, entry, ranges, loads, store,
                                   /*expectedInputs=*/2);
  if (failed(memory))
    return failure();
  int64_t nElements = memory->nElements;
  if (nElements <= 0 || nElements % 16 != 0)
    return failure();

  triton::LoadOp load = loads.front();
  Type f16 = Float16Type::get(func.getContext());
  Type f32 = Float32Type::get(func.getContext());
  if (load.getMask() || load.getOther() ||
      !isRankedVectorOf(load.getResult(), f16, nElements))
    return failure();

  arith::ExtFOp ext = exts.front();
  if (ext.getIn() != load.getResult() ||
      !isRankedVectorOf(ext.getResult(), f32, nElements))
    return failure();

  std::optional<Value> reluResult = getReluResult(ext.getResult(), {nElements});
  if (!reluResult || *reluResult != maxes.front()->getResult(0))
    return failure();

  arith::TruncFOp trunc = truncs.front();
  if (trunc.getIn() != *reluResult ||
      !isRankedVectorOf(trunc.getResult(), f16, nElements))
    return failure();

  if (store.getMask() || store.getValue() != trunc.getResult())
    return failure();

  auto inputArg = memory->loadToArg.find(load.getResult());
  auto outArg = memory->ptrToArg.find(store.getPtr());
  if (inputArg == memory->loadToArg.end() || outArg == memory->ptrToArg.end())
    return failure();

  ReluOperands operands;
  operands.anchor = opAnchor(store.getOperation());
  operands.n = nElements;
  operands.out = outArg->second;
  operands.input = inputArg->second;
  return operands;
}

FailureOr<MaximumOperands> recognizeMaximum(triton::FuncOp func) {
  FunctionType functionType = func.getFunctionType();
  if (functionType.getNumInputs() != 3 || functionType.getNumResults() != 0)
    return failure();

  for (Type input : functionType.getInputs()) {
    if (!isF16Ptr(input))
      return failure();
  }
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();

  Block &entry = func.getBody().front();

  SmallVector<triton::MakeRangeOp> ranges;
  SmallVector<triton::LoadOp> loads;
  SmallVector<Operation *> maxes;
  SmallVector<triton::StoreOp> stores;

  for (Operation &op : entry.getOperations()) {
    if (auto range = dyn_cast<triton::MakeRangeOp>(&op))
      ranges.push_back(range);
    else if (auto load = dyn_cast<triton::LoadOp>(&op))
      loads.push_back(load);
    else if (op.getNumRegions() != 0)
      return failure();
    else if (isa<arith::MaxNumFOp>(&op) || isa<arith::MaximumFOp>(&op))
      maxes.push_back(&op);
    else if (auto store = dyn_cast<triton::StoreOp>(&op))
      stores.push_back(store);
    else if (isa<triton::SplatOp, triton::AddPtrOp, triton::ReturnOp,
                 arith::ConstantOp, arith::CmpIOp>(&op))
      continue;
    else
      return failure();
  }

  if (ranges.size() != 1 || loads.size() != 2 || maxes.size() != 1 ||
      stores.size() != 1)
    return failure();

  triton::StoreOp store = stores.front();
  FailureOr<CompactVectorMemoryMatch> memory =
      recognizeCompactVectorMemory(func, entry, ranges, loads, store,
                                   /*expectedInputs=*/3);
  if (failed(memory))
    return failure();
  int64_t nElements = memory->nElements;
  if (nElements <= 0 || nElements % 16 != 0)
    return failure();

  Type f16 = Float16Type::get(func.getContext());
  for (triton::LoadOp load : loads) {
    if (load.getMask() || load.getOther() ||
        !isRankedVectorOf(load.getResult(), f16, nElements))
      return failure();
  }

  Operation *max = maxes.front();
  if (max->getNumOperands() != 2 || max->getNumResults() != 1 ||
      !isRankedVectorOf(max->getResult(0), f16, nElements))
    return failure();

  Value lhsV = max->getOperand(0);
  Value rhsV = max->getOperand(1);
  if (lhsV == rhsV)
    return failure();
  if (max->getResult(0).getType() != lhsV.getType() ||
      max->getResult(0).getType() != rhsV.getType())
    return failure();

  auto lhsLoadIt = memory->loadToArg.find(lhsV);
  auto rhsLoadIt = memory->loadToArg.find(rhsV);
  if (lhsLoadIt == memory->loadToArg.end() ||
      rhsLoadIt == memory->loadToArg.end())
    return failure();

  if (store.getMask() || store.getValue() != max->getResult(0))
    return failure();

  auto outArg = memory->ptrToArg.find(store.getPtr());
  if (outArg == memory->ptrToArg.end())
    return failure();

  MaximumOperands operands;
  operands.anchor = opAnchor(store.getOperation());
  operands.n = nElements;
  operands.out = outArg->second;
  operands.lhs = lhsLoadIt->second;
  operands.rhs = rhsLoadIt->second;
  return operands;
}

// Verify the combine region of a tt.reduce: must be a 2-arg block with
// arith.addf(arg0, arg1) -> tt.reduce.return.
static bool isReduceAddCombine(triton::ReduceOp reduce, Type elementType) {
  Region &combine = reduce.getCombineOp();
  if (!combine.hasOneBlock())
    return false;
  Block &block = combine.front();
  if (block.getNumArguments() != 2)
    return false;
  for (BlockArgument arg : block.getArguments()) {
    if (arg.getType() != elementType)
      return false;
  }
  auto ret = dyn_cast<triton::ReduceReturnOp>(block.getTerminator());
  if (!ret || ret->getNumOperands() != 1)
    return false;
  Operation *producer = ret->getOperand(0).getDefiningOp();
  if (!producer || producer->getBlock() != &block ||
      &block.front() != producer || producer->getNextNode() != ret)
    return false;
  auto add = dyn_cast<arith::AddFOp>(producer);
  if (!add || !isReduceBlockArgPair(add.getLhs(), add.getRhs(), block))
    return false;
  return true;
}

FailureOr<ReduceSumAxisOperands> recognizeReduceSumAxis(triton::FuncOp func,
                                                        int64_t axis) {
  if (axis != 0 && axis != 1)
    return failure();
  FunctionType functionType = func.getFunctionType();
  if (functionType.getNumInputs() != 2 || functionType.getNumResults() != 0)
    return failure();
  for (Type input : functionType.getInputs()) {
    if (!isF16Ptr(input))
      return failure();
  }
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();
  Block &entry = func.getBody().front();

  triton::LoadOp load;
  triton::ReduceOp reduce;
  triton::StoreOp store;
  for (Operation &op : entry.getOperations()) {
    if (auto ld = dyn_cast<triton::LoadOp>(&op)) {
      if (load)
        return failure();
      load = ld;
    } else if (auto rd = dyn_cast<triton::ReduceOp>(&op)) {
      if (reduce)
        return failure();
      reduce = rd;
    } else if (auto st = dyn_cast<triton::StoreOp>(&op)) {
      if (store)
        return failure();
      store = st;
    } else if (!isAllowedReduceSumAxisTopLevelOp(op)) {
      return failure();
    }
  }
  if (!load || !reduce || !store)
    return failure();
  if (load.getMask() || load.getOther())
    return failure();

  auto loadType = dyn_cast<RankedTensorType>(load.getResult().getType());
  if (!loadType || loadType.getRank() != 2 ||
      !loadType.getElementType().isF16())
    return failure();
  int64_t rows = loadType.getShape()[0];
  int64_t cols = loadType.getShape()[1];
  if (rows <= 0 || cols <= 0)
    return failure();

  if (reduce.getAxis() != static_cast<uint32_t>(axis) ||
      reduce->getNumOperands() != 1 || reduce->getNumResults() != 1 ||
      reduce->getOperand(0) != load.getResult())
    return failure();
  int64_t outDim = axis == 0 ? cols : rows;
  Type f16 = Float16Type::get(func.getContext());
  if (!isRankedVectorOf(reduce->getResult(0), f16, outDim))
    return failure();
  if (!isReduceAddCombine(reduce, f16))
    return failure();

  if (store.getMask() || store.getValue() != reduce->getResult(0))
    return failure();

  // The store pointer is `out + tl.arange(0, outDim)` — an AddPtrOp whose
  // base is splat of arg0 and offset is a make_range of outDim.
  auto addPtr = store.getPtr().getDefiningOp<triton::AddPtrOp>();
  if (!addPtr)
    return failure();
  auto splat = addPtr.getPtr().getDefiningOp<triton::SplatOp>();
  if (!splat)
    return failure();
  auto blockArg = dyn_cast<BlockArgument>(splat.getSrc());
  if (!blockArg || blockArg.getOwner() != &entry)
    return failure();
  int64_t outArg = blockArg.getArgNumber();

  // The load pointer should resolve to arg1. Walk back through addptr and
  // broadcast ops to find the underlying splat of the block argument.
  std::optional<int64_t> inputArg;
  {
    Value ptr = load.getPtr();
    bool progress = true;
    while (progress) {
      progress = false;
      if (auto add = ptr.getDefiningOp<triton::AddPtrOp>()) {
        ptr = add.getPtr();
        progress = true;
      } else if (auto bcast = ptr.getDefiningOp<triton::BroadcastOp>()) {
        ptr = bcast.getSrc();
        progress = true;
      } else if (auto expand = ptr.getDefiningOp<triton::ExpandDimsOp>()) {
        ptr = expand.getSrc();
        progress = true;
      }
    }
    if (auto splatIn = ptr.getDefiningOp<triton::SplatOp>()) {
      if (auto inArg = dyn_cast<BlockArgument>(splatIn.getSrc())) {
        if (inArg.getOwner() == &entry)
          inputArg = inArg.getArgNumber();
      }
    }
  }
  if (!inputArg)
    return failure();

  ReduceSumAxisOperands operands;
  operands.anchor = opAnchor(store.getOperation());
  operands.rows = rows;
  operands.cols = cols;
  operands.axis = axis;
  operands.out = outArg;
  operands.input = *inputArg;
  return operands;
}

FailureOr<BroadcastAddOperands> recognizeBroadcastAdd(triton::FuncOp func) {
  FunctionType functionType = func.getFunctionType();
  if (functionType.getNumInputs() != 3 || functionType.getNumResults() != 0)
    return failure();
  for (Type input : functionType.getInputs()) {
    if (!isF16Ptr(input))
      return failure();
  }
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();
  Block &entry = func.getBody().front();

  SmallVector<triton::LoadOp> loads;
  SmallVector<arith::AddFOp> adds;
  triton::StoreOp store;
  for (Operation &op : entry.getOperations()) {
    if (auto ld = dyn_cast<triton::LoadOp>(&op))
      loads.push_back(ld);
    else if (auto add = dyn_cast<arith::AddFOp>(&op))
      adds.push_back(add);
    else if (auto st = dyn_cast<triton::StoreOp>(&op)) {
      if (store)
        return failure();
      store = st;
    } else if (!isAllowedBroadcastAddTopLevelOp(op))
      return failure();
  }
  if (loads.size() != 2 || adds.size() != 1 || !store)
    return failure();
  Type f16 = Float16Type::get(func.getContext());

  triton::LoadOp matLoad;
  triton::LoadOp vecLoad;
  for (triton::LoadOp ld : loads) {
    if (ld.getMask() || ld.getOther())
      return failure();
    auto type = dyn_cast<RankedTensorType>(ld.getResult().getType());
    if (!type || !type.getElementType().isF16())
      return failure();
    if (type.getRank() == 2) {
      if (matLoad)
        return failure();
      matLoad = ld;
    } else if (type.getRank() == 1) {
      if (vecLoad)
        return failure();
      vecLoad = ld;
    } else {
      return failure();
    }
  }
  if (!matLoad || !vecLoad)
    return failure();

  auto matType = cast<RankedTensorType>(matLoad.getResult().getType());
  auto vecType = cast<RankedTensorType>(vecLoad.getResult().getType());
  int64_t rows = matType.getShape()[0];
  int64_t cols = matType.getShape()[1];
  if (vecType.getShape()[0] != rows || rows <= 0 || cols <= 0)
    return failure();

  // Trace add.rhs back through broadcast/expand_dims to the vector load.
  arith::AddFOp add = adds.front();
  if (add.getLhs() != matLoad.getResult())
    return failure();
  if (!isRankedTensorOf(add.getResult(), f16, ArrayRef<int64_t>{rows, cols}))
    return failure();
  Value rhs = add.getRhs();
  auto broadcast = rhs.getDefiningOp<triton::BroadcastOp>();
  if (!broadcast)
    return failure();
  if (!isRankedTensorOf(broadcast.getResult(), f16,
                        ArrayRef<int64_t>{rows, cols}))
    return failure();
  Value expandSrc = broadcast.getSrc();
  auto expand = expandSrc.getDefiningOp<triton::ExpandDimsOp>();
  if (!expand)
    return failure();
  if (!isRankedTensorOf(expand.getResult(), f16, ArrayRef<int64_t>{rows, 1}))
    return failure();
  if (expand.getSrc() != vecLoad.getResult())
    return failure();

  if (store.getMask() || store.getValue() != add.getResult())
    return failure();

  // Walk through addptr/broadcast/expand_dims to find the base block-arg
  // that's been splatted (the original pointer kernel arg).
  auto tracePtrToBlockArg = [&](Value ptr) -> std::optional<int64_t> {
    bool progress = true;
    while (progress) {
      progress = false;
      if (auto add = ptr.getDefiningOp<triton::AddPtrOp>()) {
        ptr = add.getPtr();
        progress = true;
      } else if (auto bcast = ptr.getDefiningOp<triton::BroadcastOp>()) {
        ptr = bcast.getSrc();
        progress = true;
      } else if (auto expand = ptr.getDefiningOp<triton::ExpandDimsOp>()) {
        ptr = expand.getSrc();
        progress = true;
      }
    }
    if (auto splat = ptr.getDefiningOp<triton::SplatOp>()) {
      if (auto blockArg = dyn_cast<BlockArgument>(splat.getSrc())) {
        if (blockArg.getOwner() == &entry)
          return static_cast<int64_t>(blockArg.getArgNumber());
      }
    }
    return std::nullopt;
  };

  std::optional<int64_t> outArg = tracePtrToBlockArg(store.getPtr());
  if (!outArg)
    return failure();
  std::optional<int64_t> rhsArg = tracePtrToBlockArg(vecLoad.getPtr());
  if (!rhsArg)
    return failure();
  std::optional<int64_t> lhsArg = tracePtrToBlockArg(matLoad.getPtr());
  if (!lhsArg)
    return failure();

  BroadcastAddOperands operands;
  operands.anchor = opAnchor(store.getOperation());
  operands.rows = rows;
  operands.cols = cols;
  operands.out = *outArg;
  operands.lhs = *lhsArg;
  operands.rhs = *rhsArg;
  return operands;
}

// Prove logical tensor addresses before lowering them to the packed DDR ABI.
// Coefficients: pid.x, pid.y, KV induction, row, column, constant, scalar,
// image=floor(pid.x/blocksPerImage) for the minibatch storage mapping.
// This intentionally accepts affine operations emitted by the shared family,
// rather than trusting a layout/profile annotation to stand in for addressing.
using FAAddress = std::array<int64_t, 8>;
static std::optional<FAAddress>
faAddress(Value value, ArrayRef<FAAddress> coordinates, Value induction,
          unsigned depth = 0, Value scalar = {}, int64_t blocksPerImage = 0) {
  if (depth > 64)
    return std::nullopt;
  FAAddress result{};
  if (scalar && value == scalar) {
    result[6] = 1;
    return result;
  }
  if (value == induction) {
    result[2] = 1;
    return result;
  }
  if (auto c = getSplatI32Constant(value)) {
    result[5] = *c;
    return result;
  }
  Operation *op = value.getDefiningOp();
  if (!op)
    return std::nullopt;
  if (auto pid = dyn_cast<triton::GetProgramIdOp>(op)) {
    unsigned axis = static_cast<unsigned>(pid.getAxis());
    if (axis > 1)
      return std::nullopt;
    result[axis] = 1;
    return result;
  }
  if (auto range = dyn_cast<triton::MakeRangeOp>(op)) {
    if (coordinates.size() != 1 || range.getStart() != 0)
      return std::nullopt;
    return coordinates.front();
  }
  if (blocksPerImage > 0 && isa<arith::DivSIOp, arith::DivUIOp>(op)) {
    auto pid = op->getOperand(0).getDefiningOp<triton::GetProgramIdOp>();
    auto divisor = getSplatI32Constant(op->getOperand(1));
    if (!pid || static_cast<unsigned>(pid.getAxis()) != 0 || !divisor ||
        *divisor != blocksPerImage)
      return std::nullopt;
    result[7] = 1;
    return result;
  }
  if (isa<triton::SplatOp>(op))
    return faAddress(op->getOperand(0), {}, induction, depth + 1, scalar,
                     blocksPerImage);
  if (auto expand = dyn_cast<triton::ExpandDimsOp>(op)) {
    SmallVector<FAAddress> inner(coordinates.begin(), coordinates.end());
    if (expand.getAxis() >= inner.size())
      return std::nullopt;
    inner.erase(inner.begin() + expand.getAxis());
    return faAddress(expand.getSrc(), inner, induction, depth + 1, scalar,
                     blocksPerImage);
  }
  if (isa<triton::BroadcastOp>(op)) {
    auto srcType = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    if (!srcType || srcType.getRank() != coordinates.size())
      return std::nullopt;
    SmallVector<FAAddress> inner(coordinates.begin(), coordinates.end());
    for (unsigned i = 0; i < inner.size(); ++i)
      if (srcType.getDimSize(i) == 1)
        inner[i] = FAAddress{};
    return faAddress(op->getOperand(0), inner, induction, depth + 1, scalar,
                     blocksPerImage);
  }
  if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op))
    return std::nullopt;
  auto a = faAddress(op->getOperand(0), coordinates, induction, depth + 1,
                     scalar, blocksPerImage);
  auto b = faAddress(op->getOperand(1), coordinates, induction, depth + 1,
                     scalar, blocksPerImage);
  if (!a || !b)
    return std::nullopt;
  if (isa<arith::AddIOp, arith::SubIOp>(op)) {
    for (unsigned i = 0; i < result.size(); ++i)
      if (isa<arith::SubIOp>(op)
              ? __builtin_sub_overflow((*a)[i], (*b)[i], &result[i])
              : __builtin_add_overflow((*a)[i], (*b)[i], &result[i]))
        return std::nullopt;
  } else {
    auto constant = [](const FAAddress &v) {
      return v[6] == 0 && v[7] == 0 &&
             llvm::all_of(ArrayRef<int64_t>(v.data(), 5),
                          [](int64_t x) { return x == 0; });
    };
    if (!constant(*a) && !constant(*b))
      return std::nullopt;
    if (!constant(*b))
      std::swap(a, b);
    for (unsigned i = 0; i < result.size(); ++i)
      if (__builtin_mul_overflow((*a)[i], (*b)[5], &result[i]))
        return std::nullopt;
  }
  return result;
}

static bool faPointerHasAddress(Value pointer, Block &entry, int64_t arg,
                                Value induction, const FAAddress &expected,
                                int64_t blocksPerImage = 0) {
  SmallVector<FAAddress> coordinates(2);
  coordinates[0][3] = 1;
  coordinates[1][4] = 1;
  while (auto broadcast = pointer.getDefiningOp<triton::BroadcastOp>()) {
    auto type = dyn_cast<RankedTensorType>(broadcast.getSrc().getType());
    if (!type || type.getRank() != 2)
      return false;
    for (unsigned i = 0; i < 2; ++i)
      if (type.getDimSize(i) == 1)
        coordinates[i] = FAAddress{};
    pointer = broadcast.getSrc();
  }
  auto add = pointer.getDefiningOp<triton::AddPtrOp>();
  if (!add)
    return false;
  auto splat = add.getPtr().getDefiningOp<triton::SplatOp>();
  if (!splat || splat.getSrc() != entry.getArgument(arg))
    return false;
  auto address =
      faAddress(add.getOffset(), coordinates, induction, 0, {}, blocksPerImage);
  return address && *address == expected;
}

// Check the actual relative-image and physical-lane masks, not just pointer
// arithmetic. Absolute packed KV rows are not bounded by per-image context.
using FABound = std::pair<FAAddress, int64_t>;
static bool faBoundsMask(Value value, ArrayRef<FAAddress> coordinates,
                         Value induction, ArrayRef<FABound> bounds,
                         unsigned &seen, unsigned depth = 0) {
  if (!value || depth > 32)
    return false;
  auto *op = value.getDefiningOp();
  if (!op)
    return false;
  if (auto both = dyn_cast<arith::AndIOp>(op))
    return faBoundsMask(both.getLhs(), coordinates, induction, bounds, seen,
                        depth + 1) &&
           faBoundsMask(both.getRhs(), coordinates, induction, bounds, seen,
                        depth + 1);
  if (auto expand = dyn_cast<triton::ExpandDimsOp>(op)) {
    SmallVector<FAAddress> inner(coordinates.begin(), coordinates.end());
    if (expand.getAxis() >= inner.size())
      return false;
    inner.erase(inner.begin() + expand.getAxis());
    return faBoundsMask(expand.getSrc(), inner, induction, bounds, seen,
                        depth + 1);
  }
  if (auto broadcast = dyn_cast<triton::BroadcastOp>(op)) {
    auto type = dyn_cast<RankedTensorType>(broadcast.getSrc().getType());
    if (!type || type.getRank() != coordinates.size())
      return false;
    SmallVector<FAAddress> inner(coordinates.begin(), coordinates.end());
    for (unsigned i = 0; i < inner.size(); ++i)
      if (type.getDimSize(i) == 1)
        inner[i] = FAAddress{};
    return faBoundsMask(broadcast.getSrc(), inner, induction, bounds, seen,
                        depth + 1);
  }
  auto cmp = dyn_cast<arith::CmpIOp>(op);
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt)
    return false;
  auto lhs = faAddress(cmp.getLhs(), coordinates, induction);
  auto rhs = getSplatI32Constant(cmp.getRhs());
  if (!lhs || !rhs)
    return false;
  for (unsigned i = 0; i < bounds.size(); ++i)
    if (*lhs == bounds[i].first && *rhs == bounds[i].second) {
      seen |= 1u << i;
      return true;
    }
  return false;
}

// Strip only row-preserving broadcast/expand operations. Arithmetic is never
// treated as a transparent dependency in the online attention proof.
static Value faRowSource(Value value) {
  while (value) {
    if (auto b = value.getDefiningOp<triton::BroadcastOp>()) {
      auto src = dyn_cast<RankedTensorType>(b.getSrc().getType());
      auto dst = dyn_cast<RankedTensorType>(value.getType());
      if (!src || !dst || src.getRank() != 2 || dst.getRank() != 2 ||
          src.getShape()[0] != dst.getShape()[0] || src.getShape()[1] != 1)
        return value;
      value = b.getSrc();
    } else if (auto e = value.getDefiningOp<triton::ExpandDimsOp>()) {
      if (e.getAxis() != 1)
        return value;
      value = e.getSrc();
    } else
      break;
  }
  return value;
}

static bool faFloatConstant(Value value, bool negativeInfinity) {
  value = faRowSource(value);
  auto c = value.getDefiningOp<arith::ConstantOp>();
  auto dense =
      c ? dyn_cast<DenseFPElementsAttr>(c.getValue()) : DenseFPElementsAttr{};
  if (!dense || !dense.isSplat() || !dense.getElementType().isF32())
    return false;
  auto f = dense.getSplatValue<APFloat>();
  return negativeInfinity ? f.isInfinity() && f.isNegative() : f.isZero();
}

bool hasFlashAttentionOnlineRecurrence(Operation *loopOp, Operation *pvOp,
                                       Operation *maxReduce,
                                       Operation *sumReduce,
                                       Operation *probabilityExp,
                                       Operation *alphaExp, Operation *division,
                                       bool allowZeroMassPrefix) {
  auto loop = dyn_cast_or_null<scf::ForOp>(loopOp);
  auto pv = dyn_cast_or_null<triton::DotOp>(pvOp);
  auto div = dyn_cast_or_null<arith::DivFOp>(division);
  if (!pv || !div || !maxReduce || !sumReduce || !probabilityExp || !alphaExp)
    return false;
  auto alphaSub = alphaExp->getOperand(0).getDefiningOp<arith::SubFOp>();
  auto probSub = probabilityExp->getOperand(0).getDefiningOp<arith::SubFOp>();
  auto probCast = pv.getA().getDefiningOp<arith::TruncFOp>();
  if (!alphaSub || !probSub || !probCast ||
      probCast.getIn() != probabilityExp->getResult(0) ||
      sumReduce->getOperand(0) != probabilityExp->getResult(0) ||
      probSub.getLhs() != maxReduce->getOperand(0) ||
      faRowSource(probSub.getRhs()) != alphaSub.getRhs())
    return false;
  Value oldMax = alphaSub.getLhs();
  Value newMax = alphaSub.getRhs();
  if (auto safe = newMax.getDefiningOp<arith::SelectOp>()) {
    auto cmp = safe.getCondition().getDefiningOp<arith::CmpFOp>();
    if (!allowZeroMassPrefix || !cmp ||
        cmp.getPredicate() != arith::CmpFPredicate::OEQ ||
        !faFloatConstant(safe.getTrueValue(), false))
      return false;
    newMax = safe.getFalseValue();
    if (!((cmp.getLhs() == newMax && faFloatConstant(cmp.getRhs(), true)) ||
          (cmp.getRhs() == newMax && faFloatConstant(cmp.getLhs(), true))))
      return false;
  }
  Operation *maximum = newMax.getDefiningOp();
  if (!maximum || maximum->getName().getStringRef() != "arith.maxnumf" ||
      maximum->getNumOperands() != 2 ||
      !((maximum->getOperand(0) == oldMax &&
         maximum->getOperand(1) == maxReduce->getResult(0)) ||
        (maximum->getOperand(1) == oldMax &&
         maximum->getOperand(0) == maxReduce->getResult(0))))
    return false;
  Value nextSum = faRowSource(div.getRhs());
  Value oldSum, oldAcc;
  if (loop) {
    if (loop.getInitArgs().size() != 3 || loop.getNumResults() != 3 ||
        !faFloatConstant(loop.getInitArgs()[0], true) ||
        !faFloatConstant(loop.getInitArgs()[1], false) ||
        !faFloatConstant(loop.getInitArgs()[2], false) ||
        oldMax != loop.getRegionIterArgs()[0] ||
        div.getLhs() != loop.getResult(2) || nextSum != loop.getResult(1))
      return false;
    auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
    if (!yield || yield.getNumOperands() != 3 ||
        yield.getOperand(0) != newMax || yield.getOperand(2) != pv.getD())
      return false;
    oldSum = loop.getRegionIterArgs()[1];
    oldAcc = loop.getRegionIterArgs()[2];
    nextSum = yield.getOperand(1);
  } else if (!faFloatConstant(oldMax, true) || div.getLhs() != pv.getD())
    return false;
  auto matchesCarry = [&](Value value, Value old) {
    auto mul = faRowSource(value).getDefiningOp<arith::MulFOp>();
    if (!mul)
      return false;
    for (unsigned side = 0; side < 2; ++side) {
      Value state = faRowSource(mul->getOperand(side));
      Value factor = faRowSource(mul->getOperand(1 - side));
      if (factor == alphaExp->getResult(0) &&
          (old ? state == old : faFloatConstant(state, false)))
        return true;
    }
    return false;
  };
  auto sum = nextSum.getDefiningOp<arith::AddFOp>();
  if (!sum ||
      !((sum.getLhs() == sumReduce->getResult(0) &&
         matchesCarry(sum.getRhs(), oldSum)) ||
        (sum.getRhs() == sumReduce->getResult(0) &&
         matchesCarry(sum.getLhs(), oldSum))) ||
      !matchesCarry(pv.getC(), oldAcc))
    return false;
  return true;
}

static bool faMiniMask(Value value, ArrayRef<FAAddress> coordinates,
                       Value induction, int64_t qBlock, int64_t rowLimit,
                       int64_t kBlock, int64_t storage, bool query,
                       unsigned &seen) {
  FAAddress column{};
  column[4] = 1;
  FAAddress row{};
  row[3] = 1;
  FAAddress limitRow = row;
  limitRow[query ? 0 : 2] = query ? qBlock : (induction ? 1 : 0);
  SmallVector<FABound> bounds{{column, storage}, {limitRow, rowLimit}};
  if (!query)
    bounds.push_back({row, kBlock});
  const bool valid = faBoundsMask(value, coordinates, induction, bounds, seen);
  seen &= 3;
  return valid;
}

FailureOr<FlashAttentionOperands> recognizeFlashAttention(triton::FuncOp func) {
  FunctionType functionType = func.getFunctionType();
  if (functionType.getNumInputs() < 4 || functionType.getNumResults() != 0 ||
      func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();
  Block &entry = func.getBody().front();

  auto intAttr = [&](unsigned arg, StringRef name) -> std::optional<int64_t> {
    if (auto attr = func.getArgAttrOfType<IntegerAttr>(arg, name))
      return attr.getInt();
    return std::nullopt;
  };
  auto stringAttr = [&](unsigned arg,
                        StringRef name) -> std::optional<std::string> {
    if (auto attr = func.getArgAttrOfType<StringAttr>(arg, name))
      return attr.getValue().str();
    // The current Triton/RPU producer exposes ABI-stable enum attributes as
    // integers.  Decode only the documented finite enum values; arbitrary
    // integers never become semantic strings.
    auto attr = func.getArgAttrOfType<IntegerAttr>(arg, name);
    if (!attr)
      return std::nullopt;
    int64_t value = attr.getInt();
    if (name == "tt.rpu.fa_profile") {
      if (value == 101)
        return "fa_univ_dp";
      if (value == 102)
        return "fa_univ_vctxlen";
      if (value == 103)
        return "fa_univ_vctxlen_minibatch";
      return value > 0 ? (Twine("profile") + Twine(value)).str()
                       : std::optional<std::string>();
    }
    if (name == "tt.rpu.fa_mask") {
      if (value == 0)
        return "none";
      if (value == 1)
        return "causal";
      if (value == 2)
        return "padding";
      if (value >= 3 && value <= 6)
        return (Twine("additive_") + Twine(value - 2) + "d").str();
      return std::nullopt;
    }
    if (name == "tt.rpu.fa_memory_domain") {
      if (value == 0)
        return "public_ddr";
      if (value == 1)
        return "spm";
      if (value == 2)
        return "mixed";
      return std::nullopt;
    }
    if (name == "tt.rpu.fa_abi_variant") {
      if (value == 0)
        return "dsl";
      if (value == 1)
        return "board";
      return std::nullopt;
    }
    if (name == "tt.rpu.fa_layout") {
      if (value == 0)
        return "row_major";
      if (value == 1)
        return "col_major";
      if (value == 2)
        return "packed";
      return std::nullopt;
    }
    if (name == "tt.rpu.fa_sync") {
      if (value == 0)
        return "tile_fence";
      if (value == 1)
        return "fence";
      return std::nullopt;
    }
    if (name == "tt.rpu.fa_accumulate_rounding") {
      if (value == 0)
        return "fp32_rne";
      if (value == 1)
        return "fp32_rtz";
      return std::nullopt;
    }
    if (name == "tt.rpu.fa_qk_accum" || name == "tt.rpu.fa_softmax_accum" ||
        name == "tt.rpu.fa_pv_accum") {
      if (value == 0)
        return "f32";
      if (value == 1)
        return "f16";
      return std::nullopt;
    }
    if (name == "tt.rpu.fa_mma_internal") {
      if (value == 0)
        return "f32";
      return std::nullopt;
    }
    if (name == "tt.rpu.fa_tile_carry") {
      if (value == 0)
        return "f16";
      return std::nullopt;
    }
    if (name == "tt.rpu.fa_abi") {
      if (value == 0)
        return "O,Q,K,V";
      if (value == 1)
        return "O,Q,K,V,Mask,s_qry_acc,K_spm,V_spm";
      return std::nullopt;
    }
    if (name == "tt.rpu.fa_emission_feature") {
      if (value == 0)
        return "flash_attention";
      return std::nullopt;
    }
    return std::nullopt;
  };
  auto requirePositive = [&](StringRef name, int64_t &out) -> bool {
    auto value = intAttr(0, name);
    if (!value || *value <= 0)
      return false;
    out = *value;
    return true;
  };
  auto requireString = [&](StringRef name, std::string &out) -> bool {
    auto value = stringAttr(0, name);
    if (!value || value->empty())
      return false;
    out = *value;
    return true;
  };

  std::string profile, mask, memoryDomain, abi, abiVariant, sync, rounding;
  std::string qkAccum, softmaxAccum, pvAccum, mmaInternal, tileCarry,
      emissionFeature;
  if (!requireString("tt.rpu.fa_profile", profile) ||
      !requireString("tt.rpu.fa_mask", mask) ||
      !requireString("tt.rpu.fa_memory_domain", memoryDomain) ||
      !requireString("tt.rpu.fa_abi", abi) ||
      !requireString("tt.rpu.fa_abi_variant", abiVariant) ||
      !requireString("tt.rpu.fa_sync", sync) ||
      !requireString("tt.rpu.fa_accumulate_rounding", rounding) ||
      !requireString("tt.rpu.fa_qk_accum", qkAccum) ||
      !requireString("tt.rpu.fa_softmax_accum", softmaxAccum) ||
      !requireString("tt.rpu.fa_pv_accum", pvAccum) ||
      !requireString("tt.rpu.fa_mma_internal", mmaInternal) ||
      !requireString("tt.rpu.fa_tile_carry", tileCarry) ||
      !requireString("tt.rpu.fa_emission_feature", emissionFeature))
    return failure();

  int64_t batch = 0, seqQ = 0, seqK = 0, qHeads = 0, kvHeads = 0;
  int64_t cores = 0, qBlock = 0, kBlock = 0, gridQ = 0, gridKV = 0;
  int64_t warps = 0;
  if (!requirePositive("tt.rpu.fa_batch", batch) ||
      !requirePositive("tt.rpu.fa_seq_q", seqQ) ||
      !requirePositive("tt.rpu.fa_seq_k", seqK) ||
      !requirePositive("tt.rpu.fa_q_heads", qHeads) ||
      !requirePositive("tt.rpu.fa_kv_heads", kvHeads) ||
      !requirePositive("tt.rpu.fa_cores", cores) ||
      !requirePositive("tt.rpu.fa_block_q", qBlock) ||
      !requirePositive("tt.rpu.fa_block_kv", kBlock) ||
      !requirePositive("tt.rpu.fa_grid_x", gridQ) ||
      !requirePositive("tt.rpu.fa_grid_y", gridKV) ||
      !requirePositive("tt.rpu.fa_warps_per_core", warps))
    return failure();

  auto noScale = intAttr(0, "tt.rpu.fa_no_scale");
  auto kvPrepackedK = intAttr(0, "tt.rpu.fa_kv_prepacked");
  auto headDimAttr = intAttr(0, "tt.rpu.fa_head_dim");
  if (!noScale || (*noScale != 0 && *noScale != 1))
    return failure();
  if (!headDimAttr || *headDimAttr <= 0)
    return failure();
  auto logicalHeadDimAttr = intAttr(0, "tt.rpu.fa_logical_head_dim");
  auto physicalHeadDimAttr = intAttr(0, "tt.rpu.fa_physical_head_dim");
  auto contextLenAttr = intAttr(0, "tt.rpu.fa_context_len");
  auto perImageCtxAttr = intAttr(0, "tt.rpu.fa_per_image_ctx");
  auto imageBatchAttr = intAttr(0, "tt.rpu.fa_image_batch_count");
  auto physicalSeqQAttr = intAttr(0, "tt.rpu.fa_physical_seq_q");
  auto maskPhysicalKAttr = intAttr(0, "tt.rpu.fa_mask_physical_k");
  if (profile.rfind("fa_univ_", 0) == 0) {
    if (!physicalHeadDimAttr || *physicalHeadDimAttr <= 0)
      return failure();
    if (!logicalHeadDimAttr || !contextLenAttr || !imageBatchAttr ||
        *logicalHeadDimAttr <= 0 || *contextLenAttr <= 0 ||
        *imageBatchAttr <= 0)
      return failure();
    if (profile == "fa_univ_vctxlen_minibatch" &&
        (!perImageCtxAttr || *perImageCtxAttr <= 0 || !physicalSeqQAttr ||
         *physicalSeqQAttr <= 0))
      return failure();
  }
  auto abiParameterCount = intAttr(0, "tt.rpu.fa_abi_parameter_count");
  auto dslParameterCount = intAttr(0, "tt.rpu.fa_dsl_parameter_count");
  auto boardParameterCount = intAttr(0, "tt.rpu.fa_board_parameter_count");
  if (!abiParameterCount || *abiParameterCount != functionType.getNumInputs() ||
      !dslParameterCount || *dslParameterCount <= 0 || !boardParameterCount ||
      *boardParameterCount <= 0)
    return failure();

  SmallVector<triton::DotOp, 4> dots;
  SmallVector<Operation *, 4> reductions;
  SmallVector<Operation *, 4> exps;
  SmallVector<scf::ForOp, 2> loops;
  SmallVector<triton::StoreOp, 2> stores;
  func.walk([&](Operation *op) {
    if (auto dot = dyn_cast<triton::DotOp>(op))
      dots.push_back(dot);
    else if (isa<triton::ReduceOp>(op))
      reductions.push_back(op);
    else if (auto call = dyn_cast<triton::CallOp>(op)) {
      StringRef callee = call.getCallee();
      if (callee.contains(".max__") || callee.contains(".sum__"))
        reductions.push_back(op);
    } else if (isa<math::ExpOp>(op) ||
               op->getName().getStringRef() == "math.exp")
      exps.push_back(op);
    else if (auto loop = dyn_cast<scf::ForOp>(op))
      loops.push_back(loop);
    else if (auto store = dyn_cast<triton::StoreOp>(op))
      stores.push_back(store);
  });
  // A single KV tile is semantically online but the canonicalizer is allowed
  // to remove its one-trip scf.for.  Keep the same dataflow checks below and
  // only permit this loopless form when the contract has exactly one tile.
  auto qkLoopAttr = intAttr(0, "tt.rpu.fa_qk_loop");
  auto pvLoopAttr = intAttr(0, "tt.rpu.fa_pv_loop");
  // One KV tile can be canonicalized out for any launch shape. The dot,
  // softmax, pointer and final normalization checks below still prove the
  // body; neither a profile name nor the metadata alone establishes a match.
  const bool singleTile = loops.empty() && seqK <= kBlock && qkLoopAttr &&
                          *qkLoopAttr == 1 && pvLoopAttr && *pvLoopAttr == 1;
  if (dots.size() != 2 || reductions.size() != 2 || exps.size() != 2 ||
      stores.size() != 1 || (!singleTile && loops.size() != 1))
    return failure();
  if (loops.empty() && !singleTile)
    return failure();

  int qkIndex = -1;
  for (unsigned index = 0; index < dots.size(); ++index) {
    auto lhsArg = traceFlashPointerArg(dots[index].getA(), entry);
    auto rhsArg = traceFlashPointerArg(dots[index].getB(), entry);
    if (lhsArg && rhsArg && *lhsArg != *rhsArg) {
      if (qkIndex != -1)
        return failure();
      qkIndex = static_cast<int>(index);
    }
  }
  if (qkIndex < 0)
    return failure();
  int pvIndex = qkIndex == 0 ? 1 : 0;
  auto qArg = traceFlashPointerArg(dots[qkIndex].getA(), entry);
  auto kArg = traceFlashPointerArg(dots[qkIndex].getB(), entry);
  auto vArg = traceFlashPointerArg(dots[pvIndex].getB(), entry);
  if (!qArg || !kArg || !vArg || *qArg == *kArg || *qArg == *vArg ||
      *kArg == *vArg)
    return failure();

  auto qkShape = getF16DotShape(dots[qkIndex]);
  auto pvShape = getF16DotShape(dots[pvIndex]);
  if (!qkShape || !pvShape || qkShape->m != pvShape->m ||
      qkShape->n != pvShape->k || qkShape->k != pvShape->n ||
      qkShape->m != qBlock || qkShape->n != kBlock ||
      (!singleTile && (!isNestedInFlashLoop(dots[qkIndex], func) ||
                       !isNestedInFlashLoop(dots[pvIndex], func))))
    return failure();

  Operation *maxReduce = nullptr;
  Operation *sumReduce = nullptr;
  for (Operation *reduce : reductions) {
    auto kind = classifyFlashAttentionReductionOperation(reduce);
    if (!kind)
      return failure();
    if (*kind == ReductionKind::Max) {
      if (maxReduce)
        return failure();
      maxReduce = reduce;
    } else {
      if (sumReduce)
        return failure();
      sumReduce = reduce;
    }
  }
  if (!maxReduce || !sumReduce ||
      !valueDependsOn(maxReduce->getOperand(0), dots[qkIndex].getD()))
    return failure();
  triton::LoadOp additiveMaskLoad;
  const bool additiveMask = mask.rfind("additive_", 0) == 0;
  if (profile.rfind("fa_univ_", 0) == 0) {
    // Follow the selected score through masks, then prove the actual QK
    // scale. Shape metadata cannot authorize a different arithmetic graph.
    Value score = maxReduce->getOperand(0);
    while (auto selected = score.getDefiningOp<arith::SelectOp>())
      score = selected.getTrueValue();
    const bool unitScale =
        *noScale || (logicalHeadDimAttr && *logicalHeadDimAttr == 1);
    bool fusedMask = false;
    if (additiveMask) {
      auto maskLoad = [&](Value term) -> triton::LoadOp {
        if (auto ext = term.getDefiningOp<arith::ExtFOp>())
          term = ext.getIn();
        auto load = term.getDefiningOp<triton::LoadOp>();
        auto arg =
            load ? traceFlashPointerArg(load.getPtr(), entry) : std::nullopt;
        return load && arg && *arg == 4 ? load : triton::LoadOp{};
      };
      if (auto sum = score.getDefiningOp<arith::AddFOp>()) {
        for (unsigned side = 0; side < 2; ++side)
          if (auto load = maskLoad(sum->getOperand(side))) {
            if (additiveMaskLoad)
              return failure();
            additiveMaskLoad = load;
            score = sum->getOperand(1 - side);
          }
      } else if (unitScale && score == dots[qkIndex].getD()) {
        // Triton's dot/add fusion uses the bias as the FP32 MMA seed.
        additiveMaskLoad = maskLoad(dots[qkIndex].getC());
        fusedMask = true;
      }
      if (!additiveMaskLoad)
        return failure();
    }
    if (!fusedMask && !isZeroF32Tensor(dots[qkIndex].getC(), {qBlock, kBlock}))
      return failure();
    if (unitScale) {
      if (score != dots[qkIndex].getD())
        return failure();
    } else {
      auto scaled = score.getDefiningOp<arith::MulFOp>();
      if (!scaled || !logicalHeadDimAttr || *logicalHeadDimAttr <= 0)
        return failure();
      Value constant;
      if (scaled.getLhs() == dots[qkIndex].getD())
        constant = scaled.getRhs();
      else if (scaled.getRhs() == dots[qkIndex].getD())
        constant = scaled.getLhs();
      else
        return failure();
      auto c = constant.getDefiningOp<arith::ConstantOp>();
      auto dense = c ? dyn_cast<DenseFPElementsAttr>(c.getValue())
                     : DenseFPElementsAttr{};
      const float expected = static_cast<float>(
          1.0 / std::sqrt(static_cast<double>(*logicalHeadDimAttr)));
      if (!dense || !dense.isSplat() ||
          dense.getSplatValue<APFloat>().convertToFloat() != expected)
        return failure();
    }
  }

  Operation *probabilityExp = nullptr;
  Operation *alphaExp = nullptr;
  for (Operation *exp : exps) {
    if (exp->getNumResults() != 1)
      return failure();
    auto type = dyn_cast<RankedTensorType>(exp->getResult(0).getType());
    if (!type)
      return failure();
    if (type.getRank() == 2 &&
        valueDependsOn(exp->getResult(0), dots[qkIndex].getD()))
      probabilityExp = exp;
    if (type.getRank() == 1 &&
        valueDependsOn(exp->getResult(0), maxReduce->getResult(0)))
      alphaExp = exp;
  }
  if (!probabilityExp || !alphaExp ||
      !valueDependsOn(sumReduce->getOperand(0), probabilityExp->getResult(0)) ||
      !valueDependsOn(dots[pvIndex].getA(), probabilityExp->getResult(0)))
    return failure();

  // The mixed precision boundary is part of the graph, not a profile-only
  // promise: the probability matrix is explicitly narrowed before the PV
  // dot, matching the DSL/ASM family contract's half tile carry.
  auto probabilityCast = dots[pvIndex].getA().getDefiningOp<arith::TruncFOp>();
  if (!probabilityCast ||
      !isRankedTensorOf(probabilityCast.getIn(),
                        Float32Type::get(func.getContext()),
                        {qBlock, kBlock}) ||
      !isRankedTensorOf(probabilityCast.getResult(),
                        Float16Type::get(func.getContext()), {qBlock, kBlock}))
    return failure();

  // Multi-tile attention must expose one loop carrying max, denominator and
  // PV accumulator.  For one tile the same states are represented by the
  // canonicalized values in the function body, so no synthetic loop result
  // is introduced.
  scf::ForOp loop;
  if (!singleTile) {
    loop = loops.front();
    auto lower = getSplatI32Constant(loop.getLowerBound());
    auto upper = getSplatI32Constant(loop.getUpperBound());
    auto step = getSplatI32Constant(loop.getStep());
    if (!lower || !upper || !step || *lower != 0 || *upper != seqK ||
        *step != kBlock || loop.getInitArgs().size() != 3 ||
        loop.getNumResults() != 3 || loop.getRegionIterArgs().size() != 3)
      return failure();
    auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
    if (!yield || yield.getNumOperands() != 3)
      return failure();
    if (!valueDependsOn(yield.getOperand(0), maxReduce->getResult(0)) ||
        !valueDependsOn(yield.getOperand(1), sumReduce->getResult(0)) ||
        !valueDependsOn(yield.getOperand(2), dots[pvIndex].getD()))
      return failure();
  }

  Value induction = loop ? loop.getInductionVar() : Value{};
  triton::StoreOp store = stores.front();
  auto outArg = traceFlashPointerArg(store.getPtr(), entry);
  if (!outArg || *outArg == *qArg || *outArg == *kArg || *outArg == *vArg)
    return failure();
  Value stored = store.getValue();
  auto trunc = stored.getDefiningOp<arith::TruncFOp>();
  arith::DivFOp div = trunc ? traceFlashNormalizedDivision(trunc.getIn())
                            : traceFlashNormalizedDivision(stored);
  if (!div)
    return failure();
  if (singleTile) {
    // Check the actual final division sources in the canonicalized body;
    // never manufacture loop results for a one-tile contract.
    if (!valueDependsOn(div.getLhs(), dots[pvIndex].getResult()) ||
        !valueDependsOn(div.getRhs(), sumReduce->getResult(0)))
      return failure();
  } else if (!valueDependsOn(div.getLhs(), loop.getResult(2)) ||
             !valueDependsOn(div.getRhs(), loop.getResult(1))) {
    return failure();
  }

  if (!hasFlashAttentionOnlineRecurrence(
          loop ? loop.getOperation() : nullptr, dots[pvIndex].getOperation(),
          maxReduce, sumReduce, probabilityExp, alphaExp, div.getOperation(),
          additiveMask))
    return failure();

  if (mask != "none" && !additiveMask) {
    bool hasMask = false;
    func.walk([&](Operation *op) {
      auto select = dyn_cast<arith::SelectOp>(op);
      if (select &&
          valueDependsOn(maxReduce->getOperand(0), select.getResult()))
        hasMask = true;
    });
    if (!hasMask)
      return failure();
  }

  if ((profile == "fa_univ_dp" || profile == "fa_univ_vctxlen") &&
      seqK % kBlock != 0) {
    auto selected = maxReduce->getOperand(0).getDefiningOp<arith::SelectOp>();
    Value condition = selected ? selected.getCondition() : Value{};
    while (condition &&
           isa_and_nonnull<triton::BroadcastOp, triton::ExpandDimsOp>(
               condition.getDefiningOp()))
      condition = condition.getDefiningOp()->getOperand(0);
    auto cmp =
        condition ? condition.getDefiningOp<arith::CmpIOp>() : arith::CmpIOp{};
    auto rejected =
        selected ? selected.getFalseValue().getDefiningOp<arith::ConstantOp>()
                 : arith::ConstantOp{};
    auto bits = rejected ? dyn_cast<DenseFPElementsAttr>(rejected.getValue())
                         : DenseFPElementsAttr{};
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
        getSplatI32Constant(cmp.getRhs()) != std::optional<int64_t>(seqK) ||
        !bits || !bits.isSplat() ||
        !bits.getSplatValue<APFloat>().isInfinity() ||
        !bits.getSplatValue<APFloat>().isNegative())
      return failure();
    SmallVector<FAAddress> coordinates(2);
    coordinates[0][3] = 1;
    coordinates[1][4] = 1;
    const FAAddress key{0, 0, singleTile ? 0 : 1, 0, 1, 0, 0};
    auto address = faAddress(cmp.getLhs(), coordinates, induction, 0,
                             entry.getArgument(5));
    if (!address || *address != key)
      return failure();
  }

  if ((profile == "fa_univ_dp" || profile == "fa_univ_vctxlen") &&
      mask == "causal") {
    // Prove the launcher's context - query length causal offset in the
    // actual graph, not merely the scalar name in the contract.
    if (mask != "causal" || entry.getNumArguments() != 8)
      return failure();
    SmallVector<FAAddress> coordinates(2);
    coordinates[0][3] = 1;
    coordinates[1][4] = 1;
    const FAAddress query{
        qBlock, 0, 0, 1, 0, profile == "fa_univ_vctxlen" ? -seqQ : 0, 1};
    const FAAddress key{0, 0, singleTile ? 0 : 1, 0, 1, 0, 0};
    bool proven = false;
    func.walk([&](arith::SelectOp select) {
      if (!valueDependsOn(maxReduce->getOperand(0), select.getResult()))
        return;
      auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::sge)
        return;
      auto rejected = select.getFalseValue().getDefiningOp<arith::ConstantOp>();
      auto rejectedValue =
          rejected ? dyn_cast<DenseFPElementsAttr>(rejected.getValue())
                   : DenseFPElementsAttr{};
      if (!rejectedValue || !rejectedValue.isSplat() ||
          !rejectedValue.getSplatValue<APFloat>().isInfinity() ||
          !rejectedValue.getSplatValue<APFloat>().isNegative() ||
          !valueDependsOn(select.getTrueValue(), dots[qkIndex].getD()))
        return;
      auto lhs = faAddress(cmp.getLhs(), coordinates, induction, 0,
                           entry.getArgument(5));
      auto rhs = faAddress(cmp.getRhs(), coordinates, induction, 0,
                           entry.getArgument(5));
      proven |= lhs && rhs && *lhs == query && *rhs == key;
    });
    if (!proven)
      return failure();
  }

  if (additiveMask) {
    if ((profile != "fa_univ_dp" && profile != "fa_univ_vctxlen") ||
        !maskPhysicalKAttr || *maskPhysicalKAttr < seqK ||
        intAttr(0, "tt.rpu.fa_mask_arg") != std::optional<int64_t>(4))
      return failure();
    const int64_t rowStride = mask == "additive_1d" ? 0 : *maskPhysicalKAttr;
    int64_t headStride = 0, tileStride = 0;
    if (__builtin_mul_overflow(qBlock, rowStride, &tileStride) ||
        ((mask == "additive_3d" || mask == "additive_4d") &&
         __builtin_mul_overflow(seqQ, rowStride, &headStride)))
      return failure();
    FAAddress address{tileStride, headStride, singleTile ? 0 : 1,
                      rowStride,  1,          0};
    if (!faPointerHasAddress(additiveMaskLoad.getPtr(), entry, 4, induction,
                             address, 0))
      return failure();
    SmallVector<FAAddress> coordinates(2);
    coordinates[0][3] = 1;
    coordinates[1][4] = 1;
    FAAddress query{qBlock, 0, 0, 1, 0, 0};
    FAAddress key{0, 0, singleTile ? 0 : 1, 0, 1, 0};
    FAAddress lane{0, 0, 0, 0, 1, 0};
    SmallVector<FABound> bounds{
        {query, seqQ}, {key, *maskPhysicalKAttr}, {lane, kBlock}};
    unsigned seen = 0;
    if (!faBoundsMask(additiveMaskLoad.getMask(), coordinates, induction,
                      bounds, seen) ||
        (seen & 3) != 3)
      return failure();
  }

  auto layoutFor = [&](int64_t arg) -> std::optional<std::string> {
    if (arg < 0 || arg >= functionType.getNumInputs())
      return std::nullopt;
    return stringAttr(static_cast<unsigned>(arg), "tt.rpu.fa_layout");
  };
  auto qLayout = layoutFor(*qArg);
  auto kLayout = layoutFor(*kArg);
  auto vLayout = layoutFor(*vArg);
  auto outLayout = layoutFor(*outArg);
  if (!qLayout || !kLayout || !vLayout || !outLayout || qLayout->empty() ||
      kLayout->empty() || vLayout->empty() || outLayout->empty())
    return failure();

  RPUProfileContract contract;
  contract.family = "flash_attention";
  contract.profile = profile;
  contract.batch = batch;
  contract.qHeads = qHeads;
  contract.kvHeads = kvHeads;
  contract.seqQ = seqQ;
  contract.seqK = seqK;
  const int64_t physicalHeadDim =
      physicalHeadDimAttr ? *physicalHeadDimAttr : qkShape->k;
  if (*headDimAttr > qkShape->k || *headDimAttr % 16 != 0 ||
      physicalHeadDim != qkShape->k || physicalHeadDim < *headDimAttr ||
      physicalHeadDim % 16 != 0)
    return failure();
  contract.headDim = *headDimAttr;
  contract.physicalHeadDim = physicalHeadDim;
  if (profile == "fa_univ_dp" || profile == "fa_univ_vctxlen" ||
      profile == "fa_univ_vctxlen_minibatch") {
    if (qHeads % cores != 0 || qHeads / cores != gridKV)
      return failure();
    const bool minibatch = profile == "fa_univ_vctxlen_minibatch";
    const int64_t stride = *headDimAttr;
    const int64_t blocksPerImage = minibatch ? *perImageCtxAttr / qBlock : 0;
    int64_t rowStride, tileStride, kvStride;
    if (__builtin_mul_overflow(qHeads / cores, stride, &rowStride) ||
        __builtin_mul_overflow(qBlock, rowStride, &tileStride) ||
        __builtin_mul_overflow(minibatch ? seqQ : seqK, stride, &kvStride))
      return failure();
    FAAddress qo{tileStride, stride, 0, rowStride, 1, 0};
    FAAddress kv{0, 0, singleTile ? 0 : stride, stride, 1, 0};
    if (minibatch) {
      // A single KV block is canonicalized out of scf.for. The same image,
      // head, bounds and normalization proofs below still apply at offset0.
      if (blocksPerImage < 2)
        return failure();
      kv[1] = kvStride;
      if (__builtin_mul_overflow(*perImageCtxAttr, stride, &kv[7]))
        return failure();
    }
    SmallVector<triton::LoadOp> qkvLoads;
    func.walk([&](triton::LoadOp load) {
      auto arg = traceFlashPointerArg(load.getPtr(), entry);
      if (arg && (*arg == *qArg || *arg == *kArg || *arg == *vArg))
        qkvLoads.push_back(load);
    });
    if (qkvLoads.size() != 3 ||
        !faPointerHasAddress(store.getPtr(), entry, *outArg, induction, qo,
                             blocksPerImage))
      return failure();
    {
      SmallVector<FAAddress> coordinates(2);
      coordinates[0][3] = 1;
      coordinates[1][4] = 1;
      unsigned seen = 0;
      if (!faMiniMask(store.getMask(), coordinates, induction, qBlock, seqQ,
                      kBlock, stride, true, seen) ||
          seen != 3)
        return failure();
    }
    for (auto load : qkvLoads) {
      auto arg = traceFlashPointerArg(load.getPtr(), entry);
      if (!faPointerHasAddress(load.getPtr(), entry, *arg, induction,
                               *arg == *qArg ? qo : kv, blocksPerImage))
        return failure();
      {
        // Padded dot lanes must contribute zero, not merely be out of bounds.
        auto other = load.getOther()
                         ? load.getOther().getDefiningOp<arith::ConstantOp>()
                         : arith::ConstantOp{};
        auto zeros = other ? dyn_cast<DenseFPElementsAttr>(other.getValue())
                           : DenseFPElementsAttr{};
        if (!zeros || !zeros.isSplat() ||
            !zeros.getSplatValue<APFloat>().isZero())
          return failure();
        SmallVector<FAAddress> coordinates(2);
        coordinates[0][3] = 1;
        coordinates[1][4] = 1;
        unsigned seen = 0;
        const bool query = *arg == *qArg;
        if (!faMiniMask(load.getMask(), coordinates, induction, qBlock,
                        query ? seqQ : (minibatch ? *perImageCtxAttr : seqK),
                        kBlock, stride, query, seen) ||
            seen != 3)
          return failure();
      }
    }
    contract.storageHeadDim = stride;
    contract.qHeadStride = stride;
    contract.kvHeadStride = kvStride;
  }
  contract.logicalHeadDim =
      logicalHeadDimAttr ? *logicalHeadDimAttr : contract.headDim;
  contract.contextLen = contextLenAttr ? *contextLenAttr : contract.seqK;
  contract.perImageCtxLen = perImageCtxAttr ? *perImageCtxAttr : 0;
  contract.imageBatchCount = imageBatchAttr ? *imageBatchAttr : 1;
  contract.physicalSeqQ = physicalSeqQAttr ? *physicalSeqQAttr : contract.seqQ;
  contract.maskPhysicalK =
      maskPhysicalKAttr ? *maskPhysicalKAttr : contract.seqK;
  contract.qBlock = qBlock;
  contract.kBlock = kBlock;
  contract.qkLoop = (seqK + kBlock - 1) / kBlock;
  contract.pvLoop = contract.qkLoop;
  if (auto attr = intAttr(0, "tt.rpu.fa_qk_loop");
      attr && *attr != contract.qkLoop)
    return failure();
  if (auto attr = intAttr(0, "tt.rpu.fa_pv_loop");
      attr && *attr != contract.pvLoop)
    return failure();
  contract.looplessSingleTile = singleTile;
  contract.gridX = gridQ;
  contract.gridY = gridKV;
  contract.cores = cores;
  contract.warps = warps;
  contract.qkAccum = qkAccum;
  contract.softmaxAccum = softmaxAccum;
  contract.pvAccum = pvAccum;
  contract.mmaInternal = mmaInternal;
  contract.tileCarry = tileCarry;
  contract.mask = mask;
  contract.scale = *noScale == 0;
  contract.memoryDomain = memoryDomain;
  contract.qLayout = *qLayout;
  contract.kLayout = *kLayout;
  contract.vLayout = *vLayout;
  contract.outputLayout = *outLayout;
  if (kvPrepackedK) {
    if (*kvPrepackedK != 0 && *kvPrepackedK != 1)
      return failure();
    contract.kvPrepacked = *kvPrepackedK != 0;
  }
  contract.abi = abi;
  contract.abiVariant = abiVariant;
  contract.abiParameterCount = *abiParameterCount;
  contract.dslParameterCount = *dslParameterCount;
  contract.boardParameterCount = *boardParameterCount;
  contract.sync = sync;
  contract.accumulateRounding = rounding;
  contract.emissionFeature = emissionFeature;
  contract.qArg = *qArg;
  contract.kArg = *kArg;
  contract.vArg = *vArg;
  contract.outArg = *outArg;
  auto optionalArg = [&](StringRef name) -> int64_t {
    if (auto attr = intAttr(0, name))
      return *attr;
    return -1;
  };
  contract.maskArg = optionalArg("tt.rpu.fa_mask_arg");
  contract.qAccArg = optionalArg("tt.rpu.fa_q_acc_arg");
  contract.kScratchArg = optionalArg("tt.rpu.fa_k_scratch_arg");
  contract.vScratchArg = optionalArg("tt.rpu.fa_v_scratch_arg");
  if (contract.validate(functionType.getNumInputs()))
    return failure();

  FlashAttentionOperands operands;
  operands.anchor = opAnchor(store.getOperation());
  operands.contract = std::move(contract);
  return operands;
}

} // namespace rpu
} // namespace mlir
