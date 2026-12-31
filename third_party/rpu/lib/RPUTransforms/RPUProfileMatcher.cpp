// Match the existing packed storage layouts and scalar launch conventions.
#include "RPUProfileMatcher.h"
#include "RPUDSLSourceBuilder.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include <cmath>
#include <optional>
namespace mlir {
namespace rpu {
namespace packed_compat {
struct DotShape {
  int64_t m = 0, k = 0, n = 0;
};
enum class ReductionKind { Max, Sum };

std::string stringifyLocation(Location loc) {
  std::string output;
  llvm::raw_string_ostream os(output);
  loc.print(os);
  return output;
}

TraceAnchor opAnchor(Operation *op) {
  return TraceAnchor{"op", op->getName().getStringRef().str(),
                     stringifyLocation(op->getLoc())};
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

bool isMakeRange(Value value, int64_t nElements) {
  auto range = value.getDefiningOp<triton::MakeRangeOp>();
  return range && range.getStartAttr().getInt() == 0 &&
         range.getEndAttr().getInt() == nElements &&
         isRankedVectorOf(range.getResult(),
                          IntegerType::get(value.getContext(), 32), nElements);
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

bool isReduceBlockArgPair(Value lhs, Value rhs, Block &block) {
  auto lhsArg = dyn_cast<BlockArgument>(lhs);
  auto rhsArg = dyn_cast<BlockArgument>(rhs);
  if (!lhsArg || !rhsArg || lhsArg.getOwner() != &block ||
      rhsArg.getOwner() != &block)
    return false;
  return ((lhsArg.getArgNumber() == 0 && rhsArg.getArgNumber() == 1) ||
          (lhsArg.getArgNumber() == 1 && rhsArg.getArgNumber() == 0));
}

std::optional<int64_t> getSplatI32Constant(Value value) {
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

std::optional<double> getSplatFPConstant(Value value) {
  auto constant = value.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return std::nullopt;
  Attribute attr = constant.getValue();
  if (auto fp = dyn_cast<FloatAttr>(attr))
    return fp.getValue().convertToDouble();
  auto dense = dyn_cast<DenseFPElementsAttr>(attr);
  if (!dense || !dense.isSplat())
    return std::nullopt;
  return dense.getSplatValue<APFloat>().convertToDouble();
}

bool isExactPhysicalD80LaneMask(Value value) {
  if (auto broadcast = value.getDefiningOp<triton::BroadcastOp>())
    value = broadcast.getSrc();
  auto cmp = value.getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
      getSplatI32Constant(cmp.getRhs()) != 80)
    return false;
  Value lanes = cmp.getLhs();
  if (auto expand = lanes.getDefiningOp<triton::ExpandDimsOp>())
    lanes = expand.getSrc();
  auto range = lanes.getDefiningOp<triton::MakeRangeOp>();
  return range && range.getStartAttr().getInt() == 0 &&
         range.getEndAttr().getInt() == 128;
}

bool isExactZeroPaddingOther(triton::LoadOp load) {
  if (!load.getOther())
    return false;
  std::optional<double> other = getSplatFPConstant(load.getOther());
  return other && *other == 0.0;
}

bool valueDependsOn(Value value, Value target, llvm::DenseSet<Value> &seen) {
  if (value == target)
    return true;
  if (!seen.insert(value).second)
    return false;
  Operation *def = value.getDefiningOp();
  if (!def)
    return false;
  for (Value operand : def->getOperands()) {
    if (valueDependsOn(operand, target, seen))
      return true;
  }
  return false;
}

bool valueDependsOn(Value value, Value target) {
  llvm::DenseSet<Value> seen;
  return valueDependsOn(value, target, seen);
}

void collectRootLoads(Value value, SmallVectorImpl<triton::LoadOp> &loads,
                      llvm::DenseSet<Value> &seen) {
  if (!seen.insert(value).second)
    return;
  if (auto load = value.getDefiningOp<triton::LoadOp>()) {
    if (!llvm::is_contained(loads, load))
      loads.push_back(load);
    return;
  }
  Operation *def = value.getDefiningOp();
  if (!def)
    return;
  for (Value operand : def->getOperands())
    collectRootLoads(operand, loads, seen);
}

SmallVector<triton::LoadOp> collectRootLoads(Value value) {
  SmallVector<triton::LoadOp> loads;
  llvm::DenseSet<Value> seen;
  collectRootLoads(value, loads, seen);
  return loads;
}

void collectEntryPointerArgs(Value value, Block &entry,
                             SmallVectorImpl<int64_t> &args,
                             llvm::DenseSet<Value> &seen) {
  if (!seen.insert(value).second)
    return;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (arg.getOwner() == &entry && isF16Ptr(arg.getType()) &&
        !llvm::is_contained(args, static_cast<int64_t>(arg.getArgNumber())))
      args.push_back(arg.getArgNumber());
    return;
  }
  Operation *def = value.getDefiningOp();
  if (!def)
    return;
  for (Value operand : def->getOperands())
    collectEntryPointerArgs(operand, entry, args, seen);
}

std::optional<int64_t> traceUniqueEntryPointerArg(Value value, Block &entry) {
  SmallVector<int64_t> args;
  llvm::DenseSet<Value> seen;
  collectEntryPointerArgs(value, entry, args, seen);
  if (args.size() != 1)
    return std::nullopt;
  return args.front();
}

FailureOr<ReductionKind> classifyRowReduction(triton::ReduceOp reduce) {
  if (reduce.getAxis() != 1 || reduce->getNumOperands() != 1 ||
      reduce->getNumResults() != 1)
    return failure();
  Region &combine = reduce.getCombineOp();
  if (!combine.hasOneBlock())
    return failure();
  Block &block = combine.front();
  if (block.getNumArguments() != 2)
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

bool isNestedInLoop(Operation *op, triton::FuncOp func) {
  for (Operation *parent = op->getParentOp(); parent && parent != func;
       parent = parent->getParentOp()) {
    if (parent->getName().getStringRef() == "scf.for")
      return true;
  }
  return false;
}

bool isExactScalarTileBase(Value value, Value pid, int64_t tile,
                           int64_t extra) {
  if (extra != 0) {
    auto add = value.getDefiningOp<arith::AddIOp>();
    if (!add)
      return false;
    if (getSplatI32Constant(add.getLhs()) == extra)
      return isExactScalarTileBase(add.getRhs(), pid, tile, 0);
    if (getSplatI32Constant(add.getRhs()) == extra)
      return isExactScalarTileBase(add.getLhs(), pid, tile, 0);
    return false;
  }
  auto mul = value.getDefiningOp<arith::MulIOp>();
  if (!mul)
    return false;
  return (mul.getLhs() == pid && getSplatI32Constant(mul.getRhs()) == tile) ||
         (mul.getRhs() == pid && getSplatI32Constant(mul.getLhs()) == tile);
}

bool isExactProgramTiledRange(Value value, Value pid, int64_t extent,
                              int64_t tile, int64_t extra) {
  auto add = value.getDefiningOp<arith::AddIOp>();
  if (!add)
    return false;
  auto match = [&](Value base, Value range) {
    auto splat = base.getDefiningOp<triton::SplatOp>();
    return splat && isMakeRange(range, extent) &&
           isExactScalarTileBase(splat.getSrc(), pid, tile, extra);
  };
  return match(add.getLhs(), add.getRhs()) || match(add.getRhs(), add.getLhs());
}

bool isExactScalarMul(Value value, Value variable, int64_t factor) {
  auto mul = value.getDefiningOp<arith::MulIOp>();
  if (!mul)
    return false;
  return (mul.getLhs() == variable &&
          getSplatI32Constant(mul.getRhs()) == factor) ||
         (mul.getRhs() == variable &&
          getSplatI32Constant(mul.getLhs()) == factor);
}

bool isExactPackedAImageBaseScalar(Value value, Value pidQ) {
  auto mul = value.getDefiningOp<arith::MulIOp>();
  if (!mul)
    return false;
  Value image;
  if (getSplatI32Constant(mul.getLhs()) == 256)
    image = mul.getRhs();
  else if (getSplatI32Constant(mul.getRhs()) == 256)
    image = mul.getLhs();
  if (!image)
    return false;
  auto div = image.getDefiningOp<arith::DivSIOp>();
  return div && div.getLhs() == pidQ && getSplatI32Constant(div.getRhs()) == 2;
}

bool isExactPackedAImageLoopScalar(Value value, Value pidQ, Value loopIV) {
  auto add = value.getDefiningOp<arith::AddIOp>();
  if (!add)
    return false;
  return (add.getLhs() == loopIV &&
          isExactPackedAImageBaseScalar(add.getRhs(), pidQ)) ||
         (add.getRhs() == loopIV &&
          isExactPackedAImageBaseScalar(add.getLhs(), pidQ));
}

bool isExactPackedAHeadVector(Value value, Value pidH) {
  auto splat = value.getDefiningOp<triton::SplatOp>();
  return splat && isRankedI32TensorOf(splat.getResult(), {256}) &&
         isExactScalarMul(splat.getSrc(), pidH, 768);
}

bool isExactPackedARowsVector(Value value, Value pidQ, Value loopIV) {
  auto add = value.getDefiningOp<arith::AddIOp>();
  if (!add || !isRankedI32TensorOf(add.getResult(), {256}))
    return false;
  auto match = [&](Value base, Value range) {
    auto splat = base.getDefiningOp<triton::SplatOp>();
    return splat && isRankedI32TensorOf(splat.getResult(), {256}) &&
           isExactPackedAImageLoopScalar(splat.getSrc(), pidQ, loopIV) &&
           isMakeRange(range, 256);
  };
  return match(add.getLhs(), add.getRhs()) || match(add.getRhs(), add.getLhs());
}

bool isExactPackedAKVLinearVector(Value value, Value pidQ, Value pidH,
                                  Value loopIV) {
  auto add = value.getDefiningOp<arith::AddIOp>();
  if (!add || !isRankedI32TensorOf(add.getResult(), {256}))
    return false;
  return (isExactPackedAHeadVector(add.getLhs(), pidH) &&
          isExactPackedARowsVector(add.getRhs(), pidQ, loopIV)) ||
         (isExactPackedAHeadVector(add.getRhs(), pidH) &&
          isExactPackedARowsVector(add.getLhs(), pidQ, loopIV));
}

bool isExactPackedAColBroadcast(Value value, int64_t rows) {
  auto broadcast = value.getDefiningOp<triton::BroadcastOp>();
  if (!broadcast || !isRankedI32TensorOf(broadcast.getResult(), {rows, 128}))
    return false;
  auto expand = broadcast.getSrc().getDefiningOp<triton::ExpandDimsOp>();
  return expand && expand.getAxis() == 0 &&
         isRankedI32TensorOf(expand.getResult(), {1, 128}) &&
         isMakeRange(expand.getSrc(), 128);
}

bool isExactPackedAKVRowBroadcast(Value value, Value pidQ, Value pidH,
                                  Value loopIV) {
  auto broadcast = value.getDefiningOp<triton::BroadcastOp>();
  if (!broadcast || !isRankedI32TensorOf(broadcast.getResult(), {256, 128}))
    return false;
  auto mul = broadcast.getSrc().getDefiningOp<arith::MulIOp>();
  if (!mul || !isRankedI32TensorOf(mul.getResult(), {256, 1}))
    return false;
  auto match = [&](Value rows, Value stride) {
    auto expand = rows.getDefiningOp<triton::ExpandDimsOp>();
    return expand && expand.getAxis() == 1 &&
           isRankedI32TensorOf(expand.getResult(), {256, 1}) &&
           isExactPackedAKVLinearVector(expand.getSrc(), pidQ, pidH, loopIV) &&
           getSplatI32Constant(stride) == 80;
  };
  return match(mul.getLhs(), mul.getRhs()) || match(mul.getRhs(), mul.getLhs());
}

bool isExactPackedAKVPointer(Value pointer, Block &entry, int64_t expectedArg,
                             Value pidQ, Value pidH, Value loopIV) {
  if (!isRankedTensorOfF16Ptr(pointer, {256, 128}))
    return false;
  auto addPtr = pointer.getDefiningOp<triton::AddPtrOp>();
  if (!addPtr)
    return false;
  auto base = addPtr.getPtr().getDefiningOp<triton::SplatOp>();
  if (!base || !isRankedTensorOfF16Ptr(base.getResult(), {256, 128}) ||
      getEntryBlockArgNumber(base.getSrc(), entry) != expectedArg)
    return false;
  auto offsets = addPtr.getOffset().getDefiningOp<arith::AddIOp>();
  if (!offsets || !isRankedI32TensorOf(offsets.getResult(), {256, 128}))
    return false;
  return (isExactPackedAKVRowBroadcast(offsets.getLhs(), pidQ, pidH, loopIV) &&
          isExactPackedAColBroadcast(offsets.getRhs(), 256)) ||
         (isExactPackedAKVRowBroadcast(offsets.getRhs(), pidQ, pidH, loopIV) &&
          isExactPackedAColBroadcast(offsets.getLhs(), 256));
}

bool isExactPackedAQORowBroadcast(Value value, Value pidQ, Value pidH) {
  auto broadcast = value.getDefiningOp<triton::BroadcastOp>();
  if (!broadcast || !isRankedI32TensorOf(broadcast.getResult(), {128, 128}))
    return false;
  auto add = broadcast.getSrc().getDefiningOp<arith::AddIOp>();
  if (!add || !isRankedI32TensorOf(add.getResult(), {128, 1}))
    return false;
  auto matchRows = [&](Value value) {
    auto mul = value.getDefiningOp<arith::MulIOp>();
    if (!mul || !isRankedI32TensorOf(mul.getResult(), {128, 1}))
      return false;
    auto match = [&](Value rows, Value stride) {
      auto expand = rows.getDefiningOp<triton::ExpandDimsOp>();
      return expand && expand.getAxis() == 1 &&
             isRankedI32TensorOf(expand.getResult(), {128, 1}) &&
             isExactProgramTiledRange(expand.getSrc(), pidQ, 128, 128, 0) &&
             getSplatI32Constant(stride) == 160;
    };
    return match(mul.getLhs(), mul.getRhs()) ||
           match(mul.getRhs(), mul.getLhs());
  };
  auto matchHead = [&](Value value) {
    auto splat = value.getDefiningOp<triton::SplatOp>();
    return splat && isRankedI32TensorOf(splat.getResult(), {128, 1}) &&
           isExactScalarMul(splat.getSrc(), pidH, 80);
  };
  return (matchRows(add.getLhs()) && matchHead(add.getRhs())) ||
         (matchRows(add.getRhs()) && matchHead(add.getLhs()));
}

bool isExactPackedAQOPointer(Value pointer, Block &entry, int64_t expectedArg,
                             Value pidQ, Value pidH) {
  if (!isRankedTensorOfF16Ptr(pointer, {128, 128}))
    return false;
  auto addPtr = pointer.getDefiningOp<triton::AddPtrOp>();
  if (!addPtr)
    return false;
  auto base = addPtr.getPtr().getDefiningOp<triton::SplatOp>();
  if (!base || !isRankedTensorOfF16Ptr(base.getResult(), {128, 128}) ||
      getEntryBlockArgNumber(base.getSrc(), entry) != expectedArg)
    return false;
  auto offsets = addPtr.getOffset().getDefiningOp<arith::AddIOp>();
  if (!offsets || !isRankedI32TensorOf(offsets.getResult(), {128, 128}))
    return false;
  return (isExactPackedAQORowBroadcast(offsets.getLhs(), pidQ, pidH) &&
          isExactPackedAColBroadcast(offsets.getRhs(), 128)) ||
         (isExactPackedAQORowBroadcast(offsets.getRhs(), pidQ, pidH) &&
          isExactPackedAColBroadcast(offsets.getLhs(), 128));
}

void collectCmpRoots(Value value, SmallVectorImpl<arith::CmpIOp> &roots,
                     llvm::DenseSet<Value> &seen) {
  if (!seen.insert(value).second)
    return;
  if (auto cmp = value.getDefiningOp<arith::CmpIOp>()) {
    roots.push_back(cmp);
    return;
  }
  if (Operation *def = value.getDefiningOp())
    for (Value operand : def->getOperands())
      collectCmpRoots(operand, roots, seen);
}

bool isExactPACKED_BQRows(Value value, Value pidQ) {
  return isExactProgramTiledRange(value, pidQ, 128, 128, 0);
}

bool isExactPACKED_BLoopRows(Value value, Value loopIV) {
  auto add = value.getDefiningOp<arith::AddIOp>();
  if (!add || !isRankedI32TensorOf(add.getResult(), {128}))
    return false;
  auto match = [&](Value base, Value lanes) {
    auto splat = base.getDefiningOp<triton::SplatOp>();
    return splat && splat.getSrc() == loopIV && isMakeRange(lanes, 128);
  };
  return match(add.getLhs(), add.getRhs()) || match(add.getRhs(), add.getLhs());
}

bool isExactPACKED_BEffectiveKVRows(Value value, Value pidH, Value loopIV) {
  auto add = value.getDefiningOp<arith::AddIOp>();
  if (!add || !isRankedI32TensorOf(add.getResult(), {128}))
    return false;
  auto matchHead = [&](Value head) {
    auto splat = head.getDefiningOp<triton::SplatOp>();
    return splat && isExactScalarMul(splat.getSrc(), pidH, 800);
  };
  return (matchHead(add.getLhs()) &&
          isExactPACKED_BLoopRows(add.getRhs(), loopIV)) ||
         (matchHead(add.getRhs()) &&
          isExactPACKED_BLoopRows(add.getLhs(), loopIV));
}

bool isExactPACKED_BColBroadcast(Value value, int64_t rows, int64_t columns) {
  auto broadcast = value.getDefiningOp<triton::BroadcastOp>();
  if (!broadcast ||
      !isRankedI32TensorOf(broadcast.getResult(), {rows, columns}))
    return false;
  auto expand = broadcast.getSrc().getDefiningOp<triton::ExpandDimsOp>();
  return expand && expand.getAxis() == 0 &&
         isRankedI32TensorOf(expand.getResult(), {1, columns}) &&
         isMakeRange(expand.getSrc(), columns);
}

bool isExactPACKED_BRowStrideBroadcast(Value value, Value rows, int64_t extent,
                                       int64_t columns, int64_t stride) {
  auto broadcast = value.getDefiningOp<triton::BroadcastOp>();
  if (!broadcast ||
      !isRankedI32TensorOf(broadcast.getResult(), {extent, columns}))
    return false;
  auto mul = broadcast.getSrc().getDefiningOp<arith::MulIOp>();
  if (!mul || !isRankedI32TensorOf(mul.getResult(), {extent, 1}))
    return false;
  auto match = [&](Value rowValue, Value strideValue) {
    auto expand = rowValue.getDefiningOp<triton::ExpandDimsOp>();
    return expand && expand.getAxis() == 1 && expand.getSrc() == rows &&
           getSplatI32Constant(strideValue) == stride;
  };
  return match(mul.getLhs(), mul.getRhs()) || match(mul.getRhs(), mul.getLhs());
}

bool isExactPACKED_BDensePointer(Value pointer, Block &entry,
                                 int64_t expectedArg, Value rows,
                                 int64_t extent, int64_t columns,
                                 int64_t stride) {
  if (!isRankedTensorOfF16Ptr(pointer, {extent, columns}))
    return false;
  auto addPtr = pointer.getDefiningOp<triton::AddPtrOp>();
  if (!addPtr)
    return false;
  auto base = addPtr.getPtr().getDefiningOp<triton::SplatOp>();
  if (!base || getEntryBlockArgNumber(base.getSrc(), entry) != expectedArg)
    return false;
  auto offsets = addPtr.getOffset().getDefiningOp<arith::AddIOp>();
  if (!offsets)
    return false;
  return (isExactPACKED_BRowStrideBroadcast(offsets.getLhs(), rows, extent,
                                            columns, stride) &&
          isExactPACKED_BColBroadcast(offsets.getRhs(), extent, columns)) ||
         (isExactPACKED_BRowStrideBroadcast(offsets.getRhs(), rows, extent,
                                            columns, stride) &&
          isExactPACKED_BColBroadcast(offsets.getLhs(), extent, columns));
}

bool isExactPACKED_BQOPointer(Value pointer, Block &entry, int64_t expectedArg,
                              Value pidQ) {
  auto addPtr = pointer.getDefiningOp<triton::AddPtrOp>();
  if (!addPtr)
    return false;
  // Recover the row vector from the exact row-stride side and then require
  // pid_q*128 + arange(0,128), with no accepted extra offset.
  auto offsets = addPtr.getOffset().getDefiningOp<arith::AddIOp>();
  if (!offsets)
    return false;
  for (Value side : {offsets.getLhs(), offsets.getRhs()}) {
    auto broadcast = side.getDefiningOp<triton::BroadcastOp>();
    auto mul = broadcast ? broadcast.getSrc().getDefiningOp<arith::MulIOp>()
                         : arith::MulIOp{};
    if (!mul)
      continue;
    for (Value candidate : {mul.getLhs(), mul.getRhs()}) {
      auto expand = candidate.getDefiningOp<triton::ExpandDimsOp>();
      if (expand && isExactPACKED_BQRows(expand.getSrc(), pidQ) &&
          isExactPACKED_BDensePointer(pointer, entry, expectedArg,
                                      expand.getSrc(), 128, 256, 256))
        return true;
    }
  }
  return false;
}

bool isExactPACKED_BKVPointer(Value pointer, Block &entry, int64_t expectedArg,
                              Value pidH, Value loopIV) {
  auto addPtr = pointer.getDefiningOp<triton::AddPtrOp>();
  if (!addPtr)
    return false;
  auto offsets = addPtr.getOffset().getDefiningOp<arith::AddIOp>();
  if (!offsets)
    return false;
  for (Value side : {offsets.getLhs(), offsets.getRhs()}) {
    auto broadcast = side.getDefiningOp<triton::BroadcastOp>();
    auto mul = broadcast ? broadcast.getSrc().getDefiningOp<arith::MulIOp>()
                         : arith::MulIOp{};
    if (!mul)
      continue;
    for (Value candidate : {mul.getLhs(), mul.getRhs()}) {
      auto expand = candidate.getDefiningOp<triton::ExpandDimsOp>();
      if (expand &&
          isExactPACKED_BEffectiveKVRows(expand.getSrc(), pidH, loopIV) &&
          isExactPACKED_BDensePointer(pointer, entry, expectedArg,
                                      expand.getSrc(), 128, 256, 256))
        return true;
    }
  }
  return false;
}

bool isExactPACKED_BQBoundCmp(arith::CmpIOp cmp, Block &entry, Value pidQ) {
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
      !isExactPACKED_BQRows(cmp.getLhs(), pidQ))
    return false;
  auto bound = cmp.getRhs().getDefiningOp<triton::SplatOp>();
  return bound && getEntryBlockArgNumber(bound.getSrc(), entry) == 5;
}

bool isExactPACKED_BKVLaneCmp(arith::CmpIOp cmp) {
  return cmp && cmp.getPredicate() == arith::CmpIPredicate::slt &&
         isMakeRange(cmp.getLhs(), 128) &&
         getSplatI32Constant(cmp.getRhs()) == 80;
}

bool hasExactPACKED_BCmpRoots(Value mask, Block &entry, Value pidQ, bool needQ,
                              bool needKV) {
  if (!mask)
    return false;
  SmallVector<arith::CmpIOp> roots;
  llvm::DenseSet<Value> seen;
  collectCmpRoots(mask, roots, seen);
  bool hasQ = false;
  bool hasKV = false;
  for (arith::CmpIOp cmp : roots) {
    if (isExactPACKED_BQBoundCmp(cmp, entry, pidQ))
      hasQ = true;
    else if (isExactPACKED_BKVLaneCmp(cmp))
      hasKV = true;
    else
      return false;
  }
  return hasQ == needQ && hasKV == needKV &&
         roots.size() == static_cast<size_t>(needQ + needKV);
}

bool isExactPACKED_BMaskPointer(Value pointer, Block &entry, Value pidQ,
                                Value loopIV) {
  if (!isRankedTensorOfF16Ptr(pointer, {128, 128}))
    return false;
  auto addPtr = pointer.getDefiningOp<triton::AddPtrOp>();
  if (!addPtr)
    return false;
  auto base = addPtr.getPtr().getDefiningOp<triton::SplatOp>();
  if (!base || !isRankedTensorOfF16Ptr(base.getResult(), {128, 128}) ||
      getEntryBlockArgNumber(base.getSrc(), entry) != 4)
    return false;
  auto offsets = addPtr.getOffset().getDefiningOp<arith::AddIOp>();
  if (!offsets)
    return false;
  auto matchQ = [&](Value value) {
    auto broadcast = value.getDefiningOp<triton::BroadcastOp>();
    auto mul = broadcast ? broadcast.getSrc().getDefiningOp<arith::MulIOp>()
                         : arith::MulIOp{};
    if (!mul)
      return false;
    auto match = [&](Value rows, Value stride) {
      auto expand = rows.getDefiningOp<triton::ExpandDimsOp>();
      return expand && expand.getAxis() == 1 &&
             isExactPACKED_BQRows(expand.getSrc(), pidQ) &&
             getSplatI32Constant(stride) == 800;
    };
    return match(mul.getLhs(), mul.getRhs()) ||
           match(mul.getRhs(), mul.getLhs());
  };
  auto matchKV = [&](Value value) {
    auto broadcast = value.getDefiningOp<triton::BroadcastOp>();
    auto expand = broadcast
                      ? broadcast.getSrc().getDefiningOp<triton::ExpandDimsOp>()
                      : triton::ExpandDimsOp{};
    return expand && expand.getAxis() == 0 &&
           isExactPACKED_BLoopRows(expand.getSrc(), loopIV);
  };
  return (matchQ(offsets.getLhs()) && matchKV(offsets.getRhs())) ||
         (matchQ(offsets.getRhs()) && matchKV(offsets.getLhs()));
}

bool isExactPackedCQRows(Value value, Value pidQ) {
  return isExactProgramTiledRange(value, pidQ, 64, 64, 0);
}

bool isExactPackedCLoopRows(Value value, Value loopIV) {
  auto add = value.getDefiningOp<arith::AddIOp>();
  if (!add || !isRankedI32TensorOf(add.getResult(), {256}))
    return false;
  auto match = [&](Value base, Value lanes) {
    auto splat = base.getDefiningOp<triton::SplatOp>();
    return splat && splat.getSrc() == loopIV && isMakeRange(lanes, 256);
  };
  return match(add.getLhs(), add.getRhs()) || match(add.getRhs(), add.getLhs());
}

bool isExactPackedCEffectiveKVRows(Value value, Value pidH, Value loopIV) {
  auto add = value.getDefiningOp<arith::AddIOp>();
  if (!add || !isRankedI32TensorOf(add.getResult(), {256}))
    return false;
  auto matchHead = [&](Value head) {
    auto splat = head.getDefiningOp<triton::SplatOp>();
    return splat && isExactScalarMul(splat.getSrc(), pidH, 864);
  };
  return (matchHead(add.getLhs()) &&
          isExactPackedCLoopRows(add.getRhs(), loopIV)) ||
         (matchHead(add.getRhs()) &&
          isExactPackedCLoopRows(add.getLhs(), loopIV));
}

bool isExactPackedCQOPointer(Value pointer, Block &entry, int64_t expectedArg,
                             Value pidQ) {
  auto addPtr = pointer.getDefiningOp<triton::AddPtrOp>();
  auto offsets = addPtr ? addPtr.getOffset().getDefiningOp<arith::AddIOp>()
                        : arith::AddIOp{};
  if (!offsets)
    return false;
  for (Value side : {offsets.getLhs(), offsets.getRhs()}) {
    auto broadcast = side.getDefiningOp<triton::BroadcastOp>();
    auto mul = broadcast ? broadcast.getSrc().getDefiningOp<arith::MulIOp>()
                         : arith::MulIOp{};
    if (!mul)
      continue;
    for (Value candidate : {mul.getLhs(), mul.getRhs()}) {
      auto expand = candidate.getDefiningOp<triton::ExpandDimsOp>();
      if (expand && isExactPackedCQRows(expand.getSrc(), pidQ) &&
          isExactPACKED_BDensePointer(pointer, entry, expectedArg,
                                      expand.getSrc(), 64, 256, 256))
        return true;
    }
  }
  return false;
}

bool isExactPackedCKVPointer(Value pointer, Block &entry, int64_t expectedArg,
                             Value pidH, Value loopIV) {
  auto addPtr = pointer.getDefiningOp<triton::AddPtrOp>();
  auto offsets = addPtr ? addPtr.getOffset().getDefiningOp<arith::AddIOp>()
                        : arith::AddIOp{};
  if (!offsets)
    return false;
  for (Value side : {offsets.getLhs(), offsets.getRhs()}) {
    auto broadcast = side.getDefiningOp<triton::BroadcastOp>();
    auto mul = broadcast ? broadcast.getSrc().getDefiningOp<arith::MulIOp>()
                         : arith::MulIOp{};
    if (!mul)
      continue;
    for (Value candidate : {mul.getLhs(), mul.getRhs()}) {
      auto expand = candidate.getDefiningOp<triton::ExpandDimsOp>();
      if (expand &&
          isExactPackedCEffectiveKVRows(expand.getSrc(), pidH, loopIV) &&
          isExactPACKED_BDensePointer(pointer, entry, expectedArg,
                                      expand.getSrc(), 256, 256, 256))
        return true;
    }
  }
  return false;
}

bool isExactPackedCQBoundCmp(arith::CmpIOp cmp, Value pidQ) {
  return cmp && cmp.getPredicate() == arith::CmpIPredicate::slt &&
         isExactPackedCQRows(cmp.getLhs(), pidQ) &&
         getSplatI32Constant(cmp.getRhs()) == 50;
}

bool isExactPackedCLaneCmp(arith::CmpIOp cmp) {
  return cmp && cmp.getPredicate() == arith::CmpIPredicate::slt &&
         isMakeRange(cmp.getLhs(), 256) &&
         getSplatI32Constant(cmp.getRhs()) == 176;
}

bool isExactPackedCKVBoundCmp(arith::CmpIOp cmp, Value loopIV, int64_t bound) {
  return cmp && cmp.getPredicate() == arith::CmpIPredicate::slt &&
         isExactPackedCLoopRows(cmp.getLhs(), loopIV) &&
         getSplatI32Constant(cmp.getRhs()) == bound;
}

bool hasExactPackedCCmpRoots(Value mask, Value pidQ, Value loopIV, bool needQ,
                             bool needLane, bool needLogicalK,
                             bool needPhysicalK) {
  if (!mask)
    return false;
  SmallVector<arith::CmpIOp> roots;
  llvm::DenseSet<Value> seen;
  collectCmpRoots(mask, roots, seen);
  bool hasQ = false;
  bool hasLane = false;
  bool hasLogicalK = false;
  bool hasPhysicalK = false;
  for (arith::CmpIOp cmp : roots) {
    if (isExactPackedCQBoundCmp(cmp, pidQ))
      hasQ = true;
    else if (isExactPackedCLaneCmp(cmp))
      hasLane = true;
    else if (isExactPackedCKVBoundCmp(cmp, loopIV, 850))
      hasLogicalK = true;
    else if (isExactPackedCKVBoundCmp(cmp, loopIV, 864))
      hasPhysicalK = true;
    else
      return false;
  }
  return hasQ == needQ && hasLane == needLane && hasLogicalK == needLogicalK &&
         hasPhysicalK == needPhysicalK &&
         roots.size() == static_cast<size_t>(needQ + needLane + needLogicalK +
                                             needPhysicalK);
}

bool isExactPackedCMaskPointer(Value pointer, Block &entry, Value pidQ,
                               Value loopIV) {
  if (!isRankedTensorOfF16Ptr(pointer, {64, 256}))
    return false;
  auto addPtr = pointer.getDefiningOp<triton::AddPtrOp>();
  if (!addPtr)
    return false;
  auto base = addPtr.getPtr().getDefiningOp<triton::SplatOp>();
  if (!base || getEntryBlockArgNumber(base.getSrc(), entry) != 4)
    return false;
  auto offsets = addPtr.getOffset().getDefiningOp<arith::AddIOp>();
  if (!offsets)
    return false;
  auto matchQ = [&](Value value) {
    auto broadcast = value.getDefiningOp<triton::BroadcastOp>();
    auto mul = broadcast ? broadcast.getSrc().getDefiningOp<arith::MulIOp>()
                         : arith::MulIOp{};
    if (!mul)
      return false;
    auto match = [&](Value rows, Value stride) {
      auto expand = rows.getDefiningOp<triton::ExpandDimsOp>();
      return expand && expand.getAxis() == 1 &&
             isExactPackedCQRows(expand.getSrc(), pidQ) &&
             getSplatI32Constant(stride) == 864;
    };
    return match(mul.getLhs(), mul.getRhs()) ||
           match(mul.getRhs(), mul.getLhs());
  };
  auto matchKV = [&](Value value) {
    auto broadcast = value.getDefiningOp<triton::BroadcastOp>();
    auto expand = broadcast
                      ? broadcast.getSrc().getDefiningOp<triton::ExpandDimsOp>()
                      : triton::ExpandDimsOp{};
    return expand && expand.getAxis() == 0 &&
           isExactPackedCLoopRows(expand.getSrc(), loopIV);
  };
  return (matchQ(offsets.getLhs()) && matchKV(offsets.getRhs())) ||
         (matchQ(offsets.getRhs()) && matchKV(offsets.getLhs()));
}

SmallVector<arith::CmpIOp> collectCmpRoots(Value value) {
  SmallVector<arith::CmpIOp> roots;
  llvm::DenseSet<Value> seen;
  collectCmpRoots(value, roots, seen);
  return roots;
}
// namespace

FailureOr<FlashAttentionOperands> recognizeFlashAttention(triton::FuncOp func) {
  auto intAttr = [&](unsigned arg,
                     llvm::StringRef name) -> std::optional<int64_t> {
    if (auto attr = func.getArgAttrOfType<IntegerAttr>(arg, name))
      return attr.getInt();
    return std::nullopt;
  };
  const std::optional<int64_t> profileAttr = intAttr(0, "tt.rpu.fa_profile");
  if (!profileAttr || (*profileAttr != 1 && *profileAttr != 2 &&
                       *profileAttr != 3 && *profileAttr != 4))
    return failure();
  const bool packed_aMinibatch = *profileAttr == 2;
  const bool packed_bC400 = *profileAttr == 3;
  const bool packed_cQ50 = *profileAttr == 4;

  FunctionType functionType = func.getFunctionType();
  // Packed FlashAttention ABI:
  // O,Q,K,V,Mask,s_qry_acc,Kspm,Vspm.  K/V become DDR_large in emitted
  // RPU DSL; the scalar is the 32-bit accumulated query offset.
  if (functionType.getNumInputs() != 8 || functionType.getNumResults() != 0)
    return failure();
  for (unsigned i = 0; i < functionType.getNumInputs(); ++i) {
    Type input = functionType.getInput(i);
    if (i == 5) {
      auto integer = dyn_cast<IntegerType>(input);
      if (!integer || integer.getWidth() != 32)
        return failure();
    } else if (!isF16Ptr(input)) {
      return failure();
    }
  }
  if (func.getBody().empty() || !func.getBody().hasOneBlock())
    return failure();
  Block &entry = func.getBody().front();

  auto checkRequired = [&](ArrayRef<RequiredAttr> required) {
    for (const RequiredAttr &item : required) {
      if (intAttr(item.arg, item.name) != item.value)
        return false;
    }
    return true;
  };
  const ProfileRequiredRow *profileRow = nullptr;
  for (const ProfileRequiredRow &row : kProfileRequiredRows)
    if (row.profile == *profileAttr) {
      profileRow = &row;
      break;
    }
  const bool exactProfileAttrs =
      profileRow && checkRequired(profileRow->required) &&
      (!profileRow->namedLayout || checkRequired(namedLayoutRequired));
  const bool exactDescriptorRejectsNamedPolicy =
      (!packed_bC400 && !packed_cQ50) ||
      (!intAttr(2, "tt.rpu.fa_prepacked_layout") &&
       !intAttr(3, "tt.rpu.fa_prepacked_layout"));
  if (!checkRequired(abiRequired) || !exactProfileAttrs ||
      !exactDescriptorRejectsNamedPolicy) {
    func.emitError("fixed FlashAttention requires the configured "
                   "shape/layout/grid/core/ABI contract");
    return failure();
  }

  SmallVector<triton::DotOp> dots;
  SmallVector<triton::ReduceOp> reductions;
  SmallVector<triton::LoadOp> loads;
  SmallVector<triton::StoreOp> stores;
  SmallVector<triton::GetProgramIdOp> programIds;
  SmallVector<Operation *> exps;
  SmallVector<arith::SelectOp> selects;
  SmallVector<arith::MulFOp> floatMuls;
  SmallVector<scf::ForOp> loops;
  func.walk([&](Operation *op) {
    if (auto dot = dyn_cast<triton::DotOp>(op))
      dots.push_back(dot);
    else if (auto reduce = dyn_cast<triton::ReduceOp>(op))
      reductions.push_back(reduce);
    else if (auto load = dyn_cast<triton::LoadOp>(op))
      loads.push_back(load);
    else if (auto store = dyn_cast<triton::StoreOp>(op))
      stores.push_back(store);
    else if (auto pid = dyn_cast<triton::GetProgramIdOp>(op))
      programIds.push_back(pid);
    else if (isa<math::ExpOp>(op) || op->getName().getStringRef() == "math.exp")
      exps.push_back(op);
    else if (auto select = dyn_cast<arith::SelectOp>(op))
      selects.push_back(select);
    else if (auto mul = dyn_cast<arith::MulFOp>(op))
      floatMuls.push_back(mul);
    if (auto loop = dyn_cast<scf::ForOp>(op))
      loops.push_back(loop);
  });
  const size_t expectedLoads = packed_aMinibatch ? 3 : 4;
  if (dots.size() != 2 || reductions.size() != 2 ||
      loads.size() != expectedLoads || stores.size() != 1 ||
      programIds.size() != 2 || exps.size() != 2 ||
      (!packed_aMinibatch && !packed_bC400 && !packed_cQ50 &&
       selects.empty()) ||
      loops.size() != 1)
    return failure();

  Value pidQ, pidH;
  for (triton::GetProgramIdOp pid : programIds) {
    if (pid.getAxisAsInt() == 0)
      pidQ = pid.getResult();
    else if (pid.getAxisAsInt() == 1)
      pidH = pid.getResult();
    else
      return failure();
  }
  if (!pidQ || !pidH)
    return failure();

  std::optional<DotShape> qkShape = getF16DotShape(dots[0]);
  std::optional<DotShape> pvShape = getF16DotShape(dots[1]);
  const int64_t expectedKV = (packed_aMinibatch || packed_cQ50) ? 256 : 128;
  // Triton block dimensions are power-of-two. The PackedA source witnesses the
  // physical D80 ABI with D128 blocks whose lanes 80..127 are masked to zero.
  const int64_t expectedD = (packed_bC400 || packed_cQ50) ? 256 : 128;
  const int64_t expectedQTile = packed_cQ50 ? 64 : 128;
  if (!qkShape || !pvShape || qkShape->m != expectedQTile ||
      qkShape->n != expectedKV || qkShape->k != expectedD ||
      pvShape->m != expectedQTile || pvShape->k != expectedKV ||
      pvShape->n != expectedD || !isNestedInLoop(dots[0], func) ||
      !isNestedInLoop(dots[1], func))
    return failure();

  triton::ReduceOp maxReduce;
  triton::ReduceOp sumReduce;
  for (triton::ReduceOp reduce : reductions) {
    FailureOr<ReductionKind> kind = classifyRowReduction(reduce);
    if (failed(kind))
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
      !valueDependsOn(maxReduce->getOperand(0), dots[0].getD()))
    return failure();

  Operation *probabilityExp = nullptr;
  Operation *alphaExp = nullptr;
  for (Operation *exp : exps) {
    auto type = dyn_cast<RankedTensorType>(exp->getResult(0).getType());
    if (!type)
      return failure();
    if (type.getRank() == 2 &&
        valueDependsOn(exp->getResult(0), dots[0].getD()))
      probabilityExp = exp;
    if (type.getRank() == 1 &&
        valueDependsOn(exp->getResult(0), maxReduce->getResult(0)))
      alphaExp = exp;
  }
  if (!probabilityExp || !alphaExp ||
      !valueDependsOn(sumReduce->getOperand(0), probabilityExp->getResult(0)) ||
      !valueDependsOn(dots[1].getA(), probabilityExp->getResult(0)))
    return failure();

  arith::MulFOp exactScaleMul;
  if (packed_aMinibatch || packed_bC400 || packed_cQ50) {
    bool hasExactScale = false;
    const double expectedScale =
        (packed_bC400 || packed_cQ50)
            ? 0.0625
            : static_cast<double>(static_cast<float>(1.0 / std::sqrt(72.0)));
    for (arith::MulFOp mul : floatMuls) {
      Value scaleValue;
      if (mul.getLhs() == dots[0].getD())
        scaleValue = mul.getRhs();
      else if (mul.getRhs() == dots[0].getD())
        scaleValue = mul.getLhs();
      std::optional<double> scale =
          scaleValue ? getSplatFPConstant(scaleValue) : std::nullopt;
      if (scale && *scale == expectedScale) {
        hasExactScale = true;
        exactScaleMul = mul;
        break;
      }
    }
    if (!hasExactScale)
      return failure();
  }

  scf::ForOp loop = loops.front();
  const int64_t loopStep =
      packed_aMinibatch ? 256 : (packed_bC400 ? 80 : (packed_cQ50 ? 176 : 128));
  if (getSplatI32Constant(loop.getLowerBound()) != 0 ||
      (packed_aMinibatch
           ? loop.getUpperBound() != entry.getArgument(5)
           : getSplatI32Constant(loop.getUpperBound()) !=
                 (packed_bC400 ? 800 : (packed_cQ50 ? 850 : 512))) ||
      getSplatI32Constant(loop.getStep()) != loopStep ||
      loop.getInitArgs().size() != 3 || loop.getNumResults() != 3 ||
      loop.getRegionIterArgs().size() != 3)
    return failure();
  auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
  if (!yield || yield.getNumOperands() != 3)
    return failure();
  Value oldMax = loop.getRegionIterArgs()[0];
  Value oldSum = loop.getRegionIterArgs()[1];
  Value oldAcc = loop.getRegionIterArgs()[2];
  if (!valueDependsOn(yield.getOperand(0), oldMax) ||
      !valueDependsOn(yield.getOperand(0), maxReduce->getResult(0)) ||
      !valueDependsOn(alphaExp->getResult(0), oldMax) ||
      !valueDependsOn(alphaExp->getResult(0), yield.getOperand(0)) ||
      !valueDependsOn(yield.getOperand(1), oldSum) ||
      !valueDependsOn(yield.getOperand(1), alphaExp->getResult(0)) ||
      !valueDependsOn(yield.getOperand(1), sumReduce->getResult(0)) ||
      !valueDependsOn(yield.getOperand(2), oldAcc) ||
      !valueDependsOn(yield.getOperand(2), alphaExp->getResult(0)) ||
      !valueDependsOn(yield.getOperand(2), dots[1].getD()))
    return failure();

  SmallVector<triton::LoadOp> qRoots = collectRootLoads(dots[0].getA());
  SmallVector<triton::LoadOp> kRoots = collectRootLoads(dots[0].getB());
  SmallVector<triton::LoadOp> vRoots = collectRootLoads(dots[1].getB());
  if (qRoots.size() != 1 || kRoots.size() != 1 || vRoots.size() != 1 ||
      traceUniqueEntryPointerArg(qRoots.front().getPtr(), entry) != 1 ||
      traceUniqueEntryPointerArg(kRoots.front().getPtr(), entry) != 2 ||
      traceUniqueEntryPointerArg(vRoots.front().getPtr(), entry) != 3)
    return failure();
  if (packed_aMinibatch &&
      (!isExactPackedAQOPointer(qRoots.front().getPtr(), entry, 1, pidQ,
                                pidH) ||
       !isExactPackedAKVPointer(kRoots.front().getPtr(), entry, 2, pidQ, pidH,
                                loop.getInductionVar()) ||
       !isExactPackedAKVPointer(vRoots.front().getPtr(), entry, 3, pidQ, pidH,
                                loop.getInductionVar()) ||
       !isExactPhysicalD80LaneMask(qRoots.front().getMask()) ||
       !isExactPhysicalD80LaneMask(kRoots.front().getMask()) ||
       !isExactPhysicalD80LaneMask(vRoots.front().getMask()) ||
       !isExactZeroPaddingOther(qRoots.front()) ||
       !isExactZeroPaddingOther(kRoots.front()) ||
       !isExactZeroPaddingOther(vRoots.front())))
    return failure();
  if (packed_bC400 &&
      (!isExactPACKED_BQOPointer(qRoots.front().getPtr(), entry, 1, pidQ) ||
       !isExactPACKED_BKVPointer(kRoots.front().getPtr(), entry, 2, pidH,
                                 loop.getInductionVar()) ||
       !isExactPACKED_BKVPointer(vRoots.front().getPtr(), entry, 3, pidH,
                                 loop.getInductionVar()) ||
       !hasExactPACKED_BCmpRoots(qRoots.front().getMask(), entry, pidQ,
                                 /*needQ=*/true, /*needKV=*/false) ||
       !hasExactPACKED_BCmpRoots(kRoots.front().getMask(), entry, pidQ,
                                 /*needQ=*/false, /*needKV=*/true) ||
       !hasExactPACKED_BCmpRoots(vRoots.front().getMask(), entry, pidQ,
                                 /*needQ=*/false, /*needKV=*/true) ||
       !isExactZeroPaddingOther(qRoots.front()) ||
       !isExactZeroPaddingOther(kRoots.front()) ||
       !isExactZeroPaddingOther(vRoots.front())))
    return failure();
  if (packed_cQ50 &&
      (!isExactPackedCQOPointer(qRoots.front().getPtr(), entry, 1, pidQ) ||
       !isExactPackedCKVPointer(kRoots.front().getPtr(), entry, 2, pidH,
                                loop.getInductionVar()) ||
       !isExactPackedCKVPointer(vRoots.front().getPtr(), entry, 3, pidH,
                                loop.getInductionVar()) ||
       !hasExactPackedCCmpRoots(qRoots.front().getMask(), pidQ,
                                loop.getInductionVar(),
                                /*needQ=*/true, /*needLane=*/false,
                                /*needLogicalK=*/false,
                                /*needPhysicalK=*/false) ||
       !hasExactPackedCCmpRoots(kRoots.front().getMask(), pidQ,
                                loop.getInductionVar(),
                                /*needQ=*/false, /*needLane=*/true,
                                /*needLogicalK=*/true,
                                /*needPhysicalK=*/false) ||
       !hasExactPackedCCmpRoots(vRoots.front().getMask(), pidQ,
                                loop.getInductionVar(),
                                /*needQ=*/false, /*needLane=*/true,
                                /*needLogicalK=*/true,
                                /*needPhysicalK=*/false) ||
       !isExactZeroPaddingOther(qRoots.front()) ||
       !isExactZeroPaddingOther(kRoots.front()) ||
       !isExactZeroPaddingOther(vRoots.front())))
    return failure();

  triton::LoadOp maskLoad;
  for (triton::LoadOp load : loads) {
    std::optional<int64_t> arg =
        traceUniqueEntryPointerArg(load.getPtr(), entry);
    if (arg && *arg == 4) {
      if (maskLoad)
        return failure();
      maskLoad = load;
    }
  }
  if (!packed_aMinibatch && !maskLoad)
    return failure();

  if (packed_bC400 || packed_cQ50) {
    const bool exactMaskPointer =
        packed_bC400 ? isExactPACKED_BMaskPointer(maskLoad.getPtr(), entry,
                                                  pidQ, loop.getInductionVar())
                     : isExactPackedCMaskPointer(maskLoad.getPtr(), entry, pidQ,
                                                 loop.getInductionVar());
    const bool exactMaskRoots =
        packed_bC400
            ? hasExactPACKED_BCmpRoots(maskLoad.getMask(), entry, pidQ,
                                       /*needQ=*/true, /*needKV=*/true)
            : hasExactPackedCCmpRoots(maskLoad.getMask(), pidQ,
                                      loop.getInductionVar(),
                                      /*needQ=*/true, /*needLane=*/true,
                                      /*needLogicalK=*/false,
                                      /*needPhysicalK=*/true);
    if (!exactMaskPointer || !exactMaskRoots)
      return failure();
    std::optional<double> maskOther =
        maskLoad.getOther() ? getSplatFPConstant(maskLoad.getOther())
                            : std::nullopt;
    if (!maskOther || !std::isinf(*maskOther) || *maskOther >= 0.0)
      return failure();
    auto additive = maxReduce->getOperand(0).getDefiningOp<arith::AddFOp>();
    auto isExactMaskValue = [&](Value value) {
      auto ext = value.getDefiningOp<arith::ExtFOp>();
      const int64_t rows = packed_cQ50 ? 64 : 128;
      const int64_t columns = packed_cQ50 ? 256 : 128;
      return ext && ext.getIn() == maskLoad.getResult() &&
             isRankedTensorOf(ext.getIn(), Float16Type::get(func.getContext()),
                              {rows, columns}) &&
             isRankedTensorOf(ext.getOut(), Float32Type::get(func.getContext()),
                              {rows, columns});
    };
    if (!additive || !exactScaleMul ||
        !((additive.getLhs() == exactScaleMul.getResult() &&
           isExactMaskValue(additive.getRhs())) ||
          (additive.getRhs() == exactScaleMul.getResult() &&
           isExactMaskValue(additive.getLhs()))))
      return failure();
  } else if (packed_aMinibatch &&
             maxReduce->getOperand(0) != exactScaleMul.getResult()) {
    return failure();
  }

  arith::SelectOp causalSelect;
  for (arith::SelectOp select : selects) {
    auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
    if (cmp && cmp.getPredicate() == arith::CmpIPredicate::sge &&
        valueDependsOn(select.getTrueValue(), dots[0].getD()) &&
        valueDependsOn(select.getCondition(), entry.getArgument(5))) {
      if (causalSelect)
        return failure();
      causalSelect = select;
    }
  }
  if (!packed_aMinibatch && !packed_bC400 && !packed_cQ50 &&
      (!causalSelect ||
       !valueDependsOn(maxReduce->getOperand(0), causalSelect.getResult()) ||
       !valueDependsOn(causalSelect.getTrueValue(), maskLoad.getResult())))
    return failure();

  triton::StoreOp store = stores.front();
  if (traceUniqueEntryPointerArg(store.getPtr(), entry) != 0 ||
      !valueDependsOn(store.getPtr(), pidQ) ||
      (!packed_bC400 && !packed_cQ50 &&
       !valueDependsOn(store.getPtr(), pidH)) ||
      (packed_aMinibatch &&
       (!isExactPackedAQOPointer(store.getPtr(), entry, 0, pidQ, pidH) ||
        !isExactPhysicalD80LaneMask(store.getMask()))) ||
      (packed_bC400 &&
       (!isExactPACKED_BQOPointer(store.getPtr(), entry, 0, pidQ) ||
        !hasExactPACKED_BCmpRoots(store.getMask(), entry, pidQ,
                                  /*needQ=*/true, /*needKV=*/false))) ||
      (packed_cQ50 &&
       (!isExactPackedCQOPointer(store.getPtr(), entry, 0, pidQ) ||
        !hasExactPackedCCmpRoots(store.getMask(), pidQ, loop.getInductionVar(),
                                 /*needQ=*/true, /*needLane=*/false,
                                 /*needLogicalK=*/false,
                                 /*needPhysicalK=*/false))))
    return failure();
  auto trunc = store.getValue().getDefiningOp<arith::TruncFOp>();
  auto div =
      trunc ? trunc.getIn().getDefiningOp<arith::DivFOp>() : arith::DivFOp{};
  if (!trunc || !div || !valueDependsOn(div.getLhs(), loop.getResult(2)) ||
      !valueDependsOn(div.getRhs(), loop.getResult(1)) ||
      valueDependsOn(div.getLhs(), loop.getResult(1)) ||
      valueDependsOn(div.getRhs(), loop.getResult(2)))
    return failure();

  if (!mlir::rpu::hasFlashAttentionOnlineRecurrence(
          loop.getOperation(), dots[1].getOperation(), maxReduce.getOperation(),
          sumReduce.getOperation(), probabilityExp, alphaExp,
          div.getOperation(), false))
    return failure();

  FlashAttentionOperands operands;
  operands.anchor = opAnchor(store.getOperation());
  operands.profile = *profileAttr;
  const PackedLayoutRow *layout = nullptr;
  for (const PackedLayoutRow &row : kPackedLayoutRows)
    if (row.profile == *profileAttr) {
      layout = &row;
      break;
    }
  if (!layout)
    return failure();
  operands.batch = layout->batch;
  operands.seqQ = layout->seqQ;
  operands.seqK = layout->seqK;
  operands.physicalSeqQ = layout->physicalSeqQ;
  operands.maskPhysicalK = layout->maskPhysicalK;
  operands.headDim = layout->headDim;
  operands.logicalHeadDim = layout->logicalHeadDim;
  operands.perImageCtx = layout->perImageCtx;
  operands.qHeads = layout->qHeads;
  operands.kvHeads = layout->kvHeads;
  operands.logicalKvHeads = layout->logicalKvHeads;
  operands.cores = 8;
  operands.blockQ = layout->blockQ;
  operands.blockKV = layout->blockKV;
  operands.gridX = layout->gridX;
  operands.gridY = layout->gridY;
  operands.warpsPerCore = 8;
  operands.cacheLen = layout->cacheLen;
  operands.maskKind = layout->maskKind;
  operands.tailQ = layout->tailQ;
  operands.tailK = layout->tailK;
  operands.causal = layout->causal;
  operands.noScale = layout->noScale;
  operands.online = true;
  operands.out = 0;
  operands.q = 1;
  operands.k = 2;
  operands.v = 3;
  operands.mask = 4;
  operands.sQryAcc = 5;
  operands.kScratch = 6;
  operands.vScratch = 7;
  auto &contract = operands.contract;
  contract.family = "flash_attention";
  contract.profile = "packed_" + std::to_string(operands.profile);
  contract.batch = operands.batch;
  contract.seqQ = operands.seqQ;
  contract.seqK = operands.seqK;
  contract.headDim = operands.headDim;
  contract.logicalHeadDim = operands.logicalHeadDim;
  contract.physicalHeadDim = operands.headDim;
  contract.physicalSeqQ = operands.physicalSeqQ;
  contract.maskPhysicalK = operands.maskPhysicalK;
  contract.qHeads = operands.qHeads;
  contract.kvHeads = operands.kvHeads;
  contract.cores = operands.cores;
  contract.warps = operands.warpsPerCore;
  contract.gridX = operands.gridX;
  contract.gridY = operands.gridY;
  contract.qBlock = operands.blockQ;
  contract.kBlock = operands.blockKV;
  contract.qkLoop = contract.pvLoop =
      (operands.seqK + operands.blockKV - 1) / operands.blockKV;
  contract.mask = operands.maskKind == 2
                      ? "additive_2d"
                      : (operands.causal ? "causal" : "none");
  contract.scale = !operands.noScale;
  contract.memoryDomain = "mixed";
  contract.qArg = operands.q;
  contract.kArg = operands.k;
  contract.vArg = operands.v;
  contract.outArg = operands.out;
  contract.maskArg = operands.mask;
  contract.qAccArg = operands.sQryAcc;
  contract.kScratchArg = operands.kScratch;
  contract.vScratchArg = operands.vScratch;
  if (auto error = contract.validate(func.getNumArguments())) {
    func.emitError("invalid PACKED FA profile contract: ") << *error;
    return failure();
  }
  return operands;
}

RPUPlan makeFlashAttentionPlan(triton::FuncOp func,
                               const FlashAttentionOperands &operands) {
  const auto &contract = operands.contract;
  RPUPlan plan;
  plan.kernelName = func.getSymName().str();
  plan.pattern = "flashattention";
  plan.shape = {
      {"batch", operands.batch},        {"seq_q", operands.seqQ},
      {"seq_k", operands.seqK},         {"head_dim", operands.headDim},
      {"q_heads", operands.qHeads},     {"kv_heads", operands.kvHeads},
      {"cores", contract.cores},        {"block_q", operands.blockQ},
      {"block_kv", operands.blockKV},   {"grid_x", contract.gridX},
      {"grid_y", contract.gridY},       {"warps_per_core", contract.warps},
      {"cache_len", operands.cacheLen},
  };
  plan.args = {
      {"out", operands.out},
      {"q", operands.q},
      {"k", operands.k},
      {"v", operands.v},
      {"mask", operands.mask},
      {"s_qry_acc", operands.sQryAcc},
      {"k_scratch", operands.kScratch},
      {"v_scratch", operands.vScratch},
  };
  plan.layout = llvm::json::Object{
      {"contract", operands.profile == 2
                       ? "packed_a_hd80_minibatch_exact"
                       : (operands.profile == 3
                              ? "packed_b_hd256_c400_exact"
                              : (operands.profile == 4
                                     ? "packed_c_hd256_q50_k850_exact"
                                     : "flashattention_rpu_board_fixed"))},
      {"memory", "local_spm_ddr_large_shared_spm"},
      {"q_o_memory", "per_core_local_spm"},
      {"q_o_order", "[seq_q, heads_per_core, head_dim]"},
      {"k_memory", "ddr_large"},
      {"v_memory", "ddr_large"},
      {"k_prepacked_layout", "kv_cache_k"},
      {"v_prepacked_layout", "kv_cache_v"},
      {"scratch_memory", "shared_per_core_spm"},
  };
  if (operands.profile == 2) {
    // rpu_plan.kernel v1 requires the historical s_qry_acc slot.  Record the
    // minibatch ABI role as an explicit alias at the same index.
    plan.args["per_image_ctx"] = operands.sQryAcc;
    plan.shape["profile"] = operands.profile;
    plan.shape["logical_head_dim"] = operands.logicalHeadDim;
    plan.shape["per_image_ctx"] = operands.perImageCtx;
    plan.layout["image_isolation"] = "three_disjoint_kv_slices";
    plan.layout["kv_head_mapping"] = "global_head=core_id*2+pid_h";
    plan.layout["kv_physical_head_axes"] =
        "head_chunk=global_head/2;head_vector=global_head%2";
    plan.layout["kv_descriptor"] = "explicit_h16_d80_writer_geometry";
    plan.layout["kv_section_size_v128"] = 160;
    plan.layout["padding_contract"] = "logical_d72_zero_padded_to_physical_d80";
    plan.layout["runtime_scalar"] = "arg5_per_image_ctx_exact_256";
    plan.mask = llvm::json::Object{{"masked", false}, {"kind", "none"}};
  } else if (operands.profile == 3) {
    plan.shape["profile"] = operands.profile;
    plan.shape["logical_head_dim"] = operands.logicalHeadDim;
    plan.shape["logical_kv_heads"] = operands.logicalKvHeads;
    plan.shape["tail_q"] = operands.tailQ;
    plan.layout["q_o_memory"] = "per_core_local_spm_independent_args";
    plan.layout["q_o_order"] = "[seq_q, head_dim]";
    plan.layout["q_o_alias"] = "independent_args_required";
    plan.layout["kv_descriptor"] = "explicit_bkv80_d256";
    plan.layout["kv_replication"] = "logical_kvh1_to_effective8";
    plan.layout["kv_head_mapping"] = "effective_head=core_id";
    plan.layout["k_prepacked_layout"] = "explicit_k_bkv80_d256";
    plan.layout["v_prepacked_layout"] = "explicit_v_bkv80_d256";
    plan.layout["mask_layout"] = "row_major_q400_k800_fp16";
    plan.layout["runtime_scalar"] = "arg5_s_qry_acc_exact_400";
    plan.mask =
        llvm::json::Object{{"masked", true}, {"kind", "additive_2d_fp16"}};
  } else if (operands.profile == 4) {
    plan.shape["profile"] = operands.profile;
    plan.shape["physical_seq_q"] = operands.physicalSeqQ;
    plan.shape["mask_physical_k"] = operands.maskPhysicalK;
    plan.shape["logical_head_dim"] = operands.logicalHeadDim;
    plan.shape["logical_kv_heads"] = operands.logicalKvHeads;
    plan.shape["tail_q"] = operands.tailQ;
    plan.shape["tail_k"] = operands.tailK;
    plan.layout["q_o_memory"] = "per_core_local_spm_independent_args";
    plan.layout["q_o_order"] = "[physical_q64, head_dim]";
    plan.layout["q_o_alias"] = "independent_args_required";
    plan.layout["logical_read"] = "q50_k850";
    plan.layout["physical_padding"] = "q64_maskk864";
    plan.layout["kv_descriptor"] = "explicit_bkv176_d256";
    plan.layout["kv_replication"] = "logical_kvh1_to_effective8";
    plan.layout["kv_head_mapping"] = "effective_head=core_id";
    plan.layout["k_prepacked_layout"] = "explicit_k_physical864_d256";
    plan.layout["v_prepacked_layout"] = "explicit_v_physical864_d256";
    plan.layout["mask_layout"] = "row_major_q64_k864_fp16";
    plan.layout["padding_contract"] =
        "q50_64_other0_store_masked;k850_864_kv0_mask_neg_inf";
    plan.layout["runtime_scalar"] = "arg5_s_qry_acc_exact_800";
    plan.mask =
        llvm::json::Object{{"masked", true}, {"kind", "additive_2d_fp16"}};
  } else {
    plan.mask = llvm::json::Object{{"masked", true}, {"kind", "causal_ltm"}};
  }
  if (operands.profile == 2 || operands.profile == 3 || operands.profile == 4) {
    plan.requiredDslFeatures = {
        "rpu.VcfgContext",
        "rpu.Array",
        "DDR_large",
        "rpu.tile::swizzle::KVCacheParams",
        "rpu.tile::load_explicit_2d",
        "ctx.mma",
        "ctx.reduce_max<1>",
        "ctx.reduce_sum<1>",
        "rpu.exp",
    };
  } else {
    plan.requiredDslFeatures = {
        "rpu.VcfgContext",
        "rpu.Array",
        "DDR_large",
        "rpu.layout::prepacked<KVCacheK>",
        "rpu.layout::prepacked<KVCacheV>",
        "ctx.mma",
        "ctx.reduce_max<1>",
        "ctx.reduce_sum<1>",
        "rpu.exp",
        "rpu.sync_warps<0,8,Core>",
    };
  }
  plan.emission = llvm::json::Object{
      {"kind", "flashattention"},
      {"fixed_flashattention", 1},
      {"batch", operands.batch},
      {"seq_q", operands.seqQ},
      {"seq_k", operands.seqK},
      {"head_dim", operands.headDim},
      {"q_heads", operands.qHeads},
      {"kv_heads", operands.kvHeads},
      {"cores", contract.cores},
      {"block_q", operands.blockQ},
      {"block_kv", operands.blockKV},
      {"grid_x", contract.gridX},
      {"grid_y", contract.gridY},
      {"warps_per_core", contract.warps},
      {"cache_len", operands.cacheLen},
      {"causal", operands.causal},
      {"no_scale", operands.noScale},
      {"online_witness", operands.online},
      {"out", operands.out},
      {"q", operands.q},
      {"k", operands.k},
      {"v", operands.v},
      {"mask", operands.mask},
      {"s_qry_acc", operands.sQryAcc},
      {"k_scratch", operands.kScratch},
      {"v_scratch", operands.vScratch},
  };
  if (operands.profile == 3 || operands.profile == 4) {
    plan.emission["profile"] = operands.profile;
    plan.emission["logical_head_dim"] = operands.logicalHeadDim;
    plan.emission["logical_kv_heads"] = operands.logicalKvHeads;
    plan.emission["mask_kind"] = operands.maskKind;
    plan.emission["tail_q"] = operands.tailQ;
    if (operands.profile == 4) {
      plan.emission["physical_seq_q"] = operands.physicalSeqQ;
      plan.emission["mask_physical_k"] = operands.maskPhysicalK;
      plan.emission["tail_k"] = operands.tailK;
    }
  }
  plan.signatureParams = {
      llvm::json::Object{{"index", 0},
                         {"name", "arg0"},
                         {"kind", "ptr"},
                         {"element_type", "f16"}},
      llvm::json::Object{{"index", 1},
                         {"name", "arg1"},
                         {"kind", "ptr"},
                         {"element_type", "f16"}},
      llvm::json::Object{{"index", 2},
                         {"name", "arg2"},
                         {"kind", "ddr_large"},
                         {"element_type", "f16"}},
      llvm::json::Object{{"index", 3},
                         {"name", "arg3"},
                         {"kind", "ddr_large"},
                         {"element_type", "f16"}},
      llvm::json::Object{{"index", 4},
                         {"name", "arg4"},
                         {"kind", "ptr"},
                         {"element_type", "f16"}},
      llvm::json::Object{{"index", 5},
                         {"name", "arg5"},
                         {"kind", "scalar"},
                         {"element_type", "u32"}},
      llvm::json::Object{{"index", 6},
                         {"name", "arg6"},
                         {"kind", "ptr"},
                         {"element_type", "f16"}},
      llvm::json::Object{{"index", 7},
                         {"name", "arg7"},
                         {"kind", "ptr"},
                         {"element_type", "f16"}},
  };
  if (operands.profile == 2) {
    plan.emission["profile"] = operands.profile;
    plan.emission["logical_head_dim"] = operands.logicalHeadDim;
    plan.emission["per_image_ctx"] = operands.perImageCtx;
    plan.emission["per_image_ctx_arg"] = operands.sQryAcc;
    plan.signatureParams[5]["name"] = "per_image_ctx";
    plan.signatureParams[5]["exact_value"] = operands.perImageCtx;
  } else if (operands.profile == 3 || operands.profile == 4) {
    plan.signatureParams[5]["name"] = "s_qry_acc";
    plan.signatureParams[5]["exact_value"] =
        operands.profile == 4 ? operands.cacheLen : operands.seqQ;
  }
  return plan;
}

static FailureOr<int64_t> getIntegerField(plan::KernelOp op,
                                          const llvm::json::Object &object,
                                          llvm::StringRef name) {
  std::optional<int64_t> value = object.getInteger(name);
  if (!value) {
    op.emitError("direct .rc emission requires integer emission field ")
        << name;
    return failure();
  }
  return *value;
}

static FailureOr<bool> getBooleanField(plan::KernelOp op,
                                       const llvm::json::Object &object,
                                       llvm::StringRef name) {
  std::optional<bool> value = object.getBoolean(name);
  if (!value) {
    op.emitError("direct .rc emission requires boolean emission field ")
        << name;
    return failure();
  }
  return *value;
}

FailureOr<std::string> emitFlashAttentionProgram(plan::KernelOp op,
                                                 const RPUPlan &plan) {
  FailureOr<int64_t> fixed =
      getIntegerField(op, plan.emission, "fixed_flashattention");
  const int64_t profile = plan.emission.getInteger("profile").value_or(1);
  FailureOr<int64_t> batch = getIntegerField(op, plan.emission, "batch");
  FailureOr<int64_t> seqQ = getIntegerField(op, plan.emission, "seq_q");
  FailureOr<int64_t> seqK = getIntegerField(op, plan.emission, "seq_k");
  FailureOr<int64_t> headDim = getIntegerField(op, plan.emission, "head_dim");
  const int64_t logicalHeadDim =
      plan.emission.getInteger("logical_head_dim").value_or(128);
  const int64_t perImageCtx =
      plan.emission.getInteger("per_image_ctx").value_or(0);
  const int64_t logicalKvHeads =
      plan.emission.getInteger("logical_kv_heads").value_or(0);
  const int64_t maskKind = plan.emission.getInteger("mask_kind").value_or(0);
  const int64_t tailQ = plan.emission.getInteger("tail_q").value_or(0);
  const int64_t physicalSeqQ =
      plan.emission.getInteger("physical_seq_q").value_or(0);
  const int64_t maskPhysicalK =
      plan.emission.getInteger("mask_physical_k").value_or(0);
  const int64_t tailK = plan.emission.getInteger("tail_k").value_or(0);
  FailureOr<int64_t> qHeads = getIntegerField(op, plan.emission, "q_heads");
  FailureOr<int64_t> kvHeads = getIntegerField(op, plan.emission, "kv_heads");
  FailureOr<int64_t> cores = getIntegerField(op, plan.emission, "cores");
  FailureOr<int64_t> blockQ = getIntegerField(op, plan.emission, "block_q");
  FailureOr<int64_t> blockKV = getIntegerField(op, plan.emission, "block_kv");
  FailureOr<int64_t> gridX = getIntegerField(op, plan.emission, "grid_x");
  FailureOr<int64_t> gridY = getIntegerField(op, plan.emission, "grid_y");
  FailureOr<int64_t> warpsPerCore =
      getIntegerField(op, plan.emission, "warps_per_core");
  FailureOr<int64_t> cacheLen = getIntegerField(op, plan.emission, "cache_len");
  FailureOr<bool> causal = getBooleanField(op, plan.emission, "causal");
  FailureOr<bool> noScale = getBooleanField(op, plan.emission, "no_scale");
  FailureOr<bool> online = getBooleanField(op, plan.emission, "online_witness");
  FailureOr<int64_t> out = getIntegerField(op, plan.emission, "out");
  FailureOr<int64_t> q = getIntegerField(op, plan.emission, "q");
  FailureOr<int64_t> k = getIntegerField(op, plan.emission, "k");
  FailureOr<int64_t> v = getIntegerField(op, plan.emission, "v");
  FailureOr<int64_t> mask = getIntegerField(op, plan.emission, "mask");
  StringRef runtimeScalarField =
      profile == 2 ? "per_image_ctx_arg" : "s_qry_acc";
  FailureOr<int64_t> sQryAcc =
      getIntegerField(op, plan.emission, runtimeScalarField);
  FailureOr<int64_t> kScratch = getIntegerField(op, plan.emission, "k_scratch");
  FailureOr<int64_t> vScratch = getIntegerField(op, plan.emission, "v_scratch");
  if (failed(fixed) || failed(batch) || failed(seqQ) || failed(seqK) ||
      failed(headDim) || failed(qHeads) || failed(kvHeads) || failed(cores) ||
      failed(blockQ) || failed(blockKV) || failed(gridX) || failed(gridY) ||
      failed(warpsPerCore) || failed(cacheLen) || failed(causal) ||
      failed(noScale) || failed(online) || failed(out) || failed(q) ||
      failed(k) || failed(v) || failed(mask) || failed(sQryAcc) ||
      failed(kScratch) || failed(vScratch))
    return failure();

  const int64_t headsPerCore = *qHeads / *cores;
  const int64_t qBlocks = (profile == 3 || profile == 4)
                              ? (*seqQ + *blockQ - 1) / *blockQ
                              : *seqQ / *blockQ;
  const int64_t kvBlocks = *seqK / *blockKV;
  if (profile == 2) {
    if (*fixed != 1 || *batch != 3 || *seqQ != 768 || *seqK != 256 ||
        *headDim != 80 || logicalHeadDim != 72 || perImageCtx != 256 ||
        *qHeads != 16 || *kvHeads != 16 || *cores != 8 || *blockQ != 128 ||
        *blockKV != 256 || *gridX != 6 || *gridY != 2 || *warpsPerCore != 8 ||
        *cacheLen != 0 || *causal || *noScale || !*online || *out != 0 ||
        *q != 1 || *k != 2 || *v != 3 || *mask != 4 || *sQryAcc != 5 ||
        *kScratch != 6 || *vScratch != 7 || qBlocks != 6 || headsPerCore != 2 ||
        kvBlocks != 1) {
      op.emitError("direct FlashAttention emitter received a non-exact "
                   "Packed-A profile");
      return failure();
    }

    std::string source;
    llvm::raw_string_ostream os(source);
    os << "// Auto-emitted from the semantically recognized Packed-A "
          "FlashAttention.\n"
       << "// Exact ABI: three disjoint K/V slices, MASK_NONE, logical D72 "
          "zero-padded to physical D80.\n"
       << "// rpu-required-grid: x=6 y=2 cores=8 warps_per_core=8\n"
       << "#include \"rpu_tile.h\"\n"
       << "using namespace rpu;\n"
       << "constexpr short BM = 128;\n"
       << "constexpr short BD = 80;\n"
       << "constexpr short LOGICAL_D = 72;\n"
       << "constexpr short PAD_D = 8;\n"
       << "constexpr short SEQ_Q = 768;\n"
       << "constexpr short PER_IMAGE_CTX = 256;\n"
       << "constexpr short IMAGE_COUNT = 3;\n"
       << "constexpr short BLOCK_KV = 256;\n"
       << "constexpr short BASE_TILE_KV = 128;\n"
       << "constexpr short HEADS_PER_CORE = 2;\n"
       << "constexpr short BLOCKS_PER_IMAGE = 2;\n"
       << "constexpr short Q_ROW_STRIDE = 160;\n"
       << "// validated layout's named KVCache policy is intentionally fixed "
          "to "
          "KVH8. PackedA is MHA16, so use an explicit descriptor "
          "primitive with the exact writer geometry instead of misdeclaring "
          "the payload as KVH8.\n"
       << "constexpr rpu::tile::swizzle::KVCacheParams PACKED_A_KV_PARAMS{\n"
       << "    2, 16, 80, 160}; // fp16, 8 chunks, D80, 2 head vectors\n"
       << "__rprog__ void " << plan.kernelName
       << "(half* arg0, half* arg1, DDR_large arg2, DDR_large arg3, "
          "half* arg4, unsigned int per_image_ctx\n"
       << "#ifdef RPU_BOARD\n"
       << "                   , half* arg6, half* arg7\n"
       << "#endif\n"
       << "                   ) {\n"
       << "    VcfgContext ctx;\n"
       << "    Array<half, 2> Q_arr{arg1, SEQ_Q, Q_ROW_STRIDE};\n"
       << "    Array<half, 2> O_arr{arg0, SEQ_Q, Q_ROW_STRIDE};\n"
       << "    const short qi = (short)blockIdx.x;\n"
       << "    const short hi = (short)blockIdx.y;\n"
       << "    const short core = (short)(coreId_u & 7);\n"
       << "    const short global_head = (short)(core * HEADS_PER_CORE + hi);\n"
       << "    // The writer stores logical head h as [chunk=h/2, "
          "vector=h%2], i.e. chunk=core and vector=local grid-y head.\n"
       << "    const short head_chunk = (short)(global_head / "
          "HEADS_PER_CORE);\n"
       << "    const short head_vector = (short)(global_head % "
          "HEADS_PER_CORE);\n"
       << "    const short image_idx = (short)(qi / BLOCKS_PER_IMAGE);\n"
       << "    const short image_q_block = (short)(qi % BLOCKS_PER_IMAGE);\n"
       << "    const short q_start = (short)(image_idx * PER_IMAGE_CTX + "
          "image_q_block * BM);\n"
       << "    const int image_kv_base = (int)image_idx * (int)per_image_ctx;\n"
       << "    auto Q_tile = ctx.load<half, BM, BD>(Q_arr, "
          "IndexList<2>{q_start, (short)(hi * BD)});\n"
       << "    auto m_i = ctx.full<half, BM, 1>((half)(-65504.0f));\n"
       << "    auto l_i = ctx.zeros<half, BM, 1>();\n"
       << "    auto O_acc = ctx.zeros<half, BM, BD>();\n"
       << "    #pragma rpu_hwloop_ul\n"
       << "    // validated layout base tile exposes 128-row descriptor "
          "slices; two "
          "slices implement the K256 tile without changing the "
          "grid.\n"
       << "    for (short j = 0; j < 2; ++j) {\n"
       << "        auto loop_scope = ctx.scope_guard();\n"
       << "        const int kv_start = image_kv_base + (int)j * "
          "(int)BASE_TILE_KV;\n"
       << "        const int kv_base = rpu::tile::swizzle::kv_base_offset(\n"
       << "            PACKED_A_KV_PARAMS, (short)0, head_vector, kv_start / "
          "16, "
          "head_chunk);\n"
       << "        const auto k_desc = "
          "rpu::tile::swizzle::make_kv_cache_desc<\n"
       << "            "
          "rpu::tile::swizzle::KVCacheOrder::K>(PACKED_A_KV_PARAMS, "
          "(short)8, (short)5);\n"
       << "        auto K_chunk = rpu::tile::load_explicit_2d<half, "
          "BASE_TILE_KV, BD>(arg2, kv_base, k_desc, &ctx);\n"
       << "        auto S_ij = ctx.zeros<half, BM, BASE_TILE_KV>();\n"
       << "        {\n"
       << "            auto scale_scope = "
          "ctx.set_scale(0.11785113019775793f);\n"
       << "            ctx.mma<BM, BD, BASE_TILE_KV>(Q_tile, K_chunk, S_ij);\n"
       << "        }\n"
       << "        auto m_block = ctx.reduce_max<1>(S_ij);\n"
       << "        auto m_new = rpu::max_binop(m_i, m_block);\n"
       << "        auto alpha = exp(m_i - m_new);\n"
       << "        S_ij -= m_new;\n"
       << "        S_ij = exp(S_ij);\n"
       << "        auto rsum_P = ctx.reduce_sum<1>(S_ij);\n"
       << "        l_i *= alpha;\n"
       << "        l_i += rsum_P;\n"
       << "        O_acc *= alpha;\n"
       << "        const auto v_desc = "
          "rpu::tile::swizzle::make_kv_cache_desc<\n"
       << "            "
          "rpu::tile::swizzle::KVCacheOrder::V>(PACKED_A_KV_PARAMS, "
          "(short)8, (short)5);\n"
       << "        auto V_chunk = rpu::tile::load_explicit_2d<half, BD, "
          "BASE_TILE_KV>(arg3, kv_base, v_desc, &ctx);\n"
       << "        ctx.mma<BM, BASE_TILE_KV, BD>(S_ij, V_chunk, O_acc);\n"
       << "        rpu::copy_to(m_i, m_new);\n"
       << "    }\n"
       << "    auto O_final = O_acc / l_i;\n"
       << "    ctx.store<half, BM, BD>(O_arr, "
          "IndexList<2>{q_start, (short)(hi * BD)}, O_final);\n"
       << "}\n";
    return os.str();
  }

  if (profile == 3) {
    if (*fixed != 1 || *batch != 1 || *seqQ != 400 || *seqK != 800 ||
        *headDim != 256 || logicalHeadDim != 256 || *qHeads != 8 ||
        *kvHeads != 8 || logicalKvHeads != 1 || *cores != 8 || *blockQ != 128 ||
        *blockKV != 80 || *gridX != 4 || *gridY != 1 || *warpsPerCore != 8 ||
        *cacheLen != 0 || *causal || *noScale || maskKind != 2 || tailQ != 16 ||
        !*online || *out != 0 || *q != 1 || *k != 2 || *v != 3 || *mask != 4 ||
        *sQryAcc != 5 || *kScratch != 6 || *vScratch != 7 || qBlocks != 4 ||
        headsPerCore != 1 || kvBlocks != 10) {
      op.emitError("direct FlashAttention emitter received a non-exact "
                   "Packed-B C400 profile");
      return failure();
    }

    std::string source;
    llvm::raw_string_ostream os(source);
    os << "// Auto-emitted from the semantically recognized Packed-B "
          "FlashAttention.\n"
       << "// Exact ABI: one C400 query chunk reads full K800, additive "
          "MASK_2D, logical KVH1 replicated to one effective head per core.\n"
       << "// Q and O are independent ABI arguments; no in-place alias is "
          "assumed.\n"
       << "// rpu-required-grid: x=4 y=1 cores=8 warps_per_core=8\n"
       << "#include \"rpu_tile.h\"\n"
       << "using namespace rpu;\n"
       << "constexpr short D = 256;\n"
       << "constexpr short SEQ_Q = 400;\n"
       << "constexpr short SEQ_K = 800;\n"
       << "constexpr short BM = 128;\n"
       << "constexpr short TAIL_BM = 16;\n"
       << "constexpr short BKV = 80;\n"
       << "constexpr short BKV_SLICE = 16;\n"
       << "constexpr short BKV_SLICES = 5;\n"
       << "constexpr short KV_BLOCKS = 10;\n"
       << "constexpr short Q_STRIDE = 256;\n"
       << "constexpr rpu::tile::swizzle::KVCacheParams PACKED_B_KV_PARAMS{\n"
       << "    2, 16, 256, 256};\n"
       << "template <short BLOCK_M>\n"
       << "RPU_INLINE void packed_b_block(VcfgContext &ctx, half *out, half "
          "*q,\n"
       << "                          DDR_large k, DDR_large v, half *mask,\n"
       << "#ifdef RPU_BOARD\n"
       << "                          half *kspm, half *vspm,\n"
       << "#endif\n"
       << "                          short q_start) {\n"
       << "    Array<half, 2> Q_arr{q, SEQ_Q, Q_STRIDE};\n"
       << "    Array<half, 2> O_arr{out, SEQ_Q, Q_STRIDE};\n"
       << "    Array<half, 2> Mask_arr{mask, SEQ_Q, SEQ_K};\n"
       << "    const short effective_head = (short)(coreId_u & 7);\n"
       << "#ifdef RPU_BOARD\n"
       << "    Array<half, 2> Kspm{kspm, BKV, D};\n"
       << "    Array<half, 2> Vspm{vspm, D, BKV};\n"
       << "#endif\n"
       << "    auto Q_tile = ctx.load<half, BLOCK_M, D>(\n"
       << "        Q_arr, IndexList<2>{q_start, (short)0});\n"
       << "    auto m_i = ctx.full<half, BLOCK_M, 1>((half)-65504.0f);\n"
       << "    auto l_i = ctx.zeros<half, BLOCK_M, 1>();\n"
       << "    auto O_acc = ctx.zeros<half, BLOCK_M, D>();\n"
       << "    for (short j = 0; j < KV_BLOCKS; ++j) {\n"
       << "        auto loop_scope = ctx.scope_guard();\n"
       << "        const int kv_block_start = (int)j * (int)BKV;\n"
       << "#ifdef RPU_BOARD\n"
       << "        // Four Q warps cooperatively stage five physical 16-row "
          "KV\n"
       << "        // slices once per BKV80 block. Warp 0 owns the fifth "
          "slice.\n"
       << "        {\n"
       << "            auto load_scope = ctx.scope_guard();\n"
       << "            const short owned_slice = (short)blockIdx.x;\n"
       << "            const int owned_start = kv_block_start +\n"
       << "                                    (int)owned_slice * BKV_SLICE;\n"
       << "            const int owned_base = "
          "rpu::tile::swizzle::kv_base_offset(\n"
       << "                PACKED_B_KV_PARAMS, (short)0, (short)0, owned_start "
          "/ "
          "16,\n"
       << "                effective_head);\n"
       << "            const auto k_slice_desc =\n"
       << "                rpu::tile::swizzle::make_kv_cache_desc<\n"
       << "                    rpu::tile::swizzle::KVCacheOrder::K>(\n"
       << "                        PACKED_B_KV_PARAMS, (short)1, (short)16);\n"
       << "            const auto v_slice_desc =\n"
       << "                rpu::tile::swizzle::make_kv_cache_desc<\n"
       << "                    rpu::tile::swizzle::KVCacheOrder::V>(\n"
       << "                        PACKED_B_KV_PARAMS, (short)1, (short)16);\n"
       << "            auto K_owned = rpu::tile::load_explicit_2d<half,\n"
       << "                BKV_SLICE, D>(k, owned_base, k_slice_desc, &ctx);\n"
       << "            ctx.store<half, BKV_SLICE, D>(\n"
       << "                Kspm, IndexList<2>{(short)(owned_slice * "
          "BKV_SLICE),\n"
       << "                                      (short)0}, K_owned);\n"
       << "            auto V_owned = rpu::tile::load_explicit_2d<half,\n"
       << "                D, BKV_SLICE>(v, owned_base, v_slice_desc, &ctx);\n"
       << "            ctx.store<half, D, BKV_SLICE>(\n"
       << "                Vspm, IndexList<2>{(short)0,\n"
       << "                                      (short)(owned_slice * "
          "BKV_SLICE)},\n"
       << "                V_owned);\n"
       << "            if (owned_slice == 0) {\n"
       << "                const int tail_start = kv_block_start + 4 * "
          "BKV_SLICE;\n"
       << "                const int tail_base =\n"
       << "                    rpu::tile::swizzle::kv_base_offset(\n"
       << "                        PACKED_B_KV_PARAMS, (short)0, (short)0,\n"
       << "                        tail_start / 16, effective_head);\n"
       << "                auto K_tail = rpu::tile::load_explicit_2d<half,\n"
       << "                    BKV_SLICE, D>(k, tail_base, k_slice_desc, "
          "&ctx);\n"
       << "                ctx.store<half, BKV_SLICE, D>(\n"
       << "                    Kspm, IndexList<2>{(short)(4 * BKV_SLICE),\n"
       << "                                          (short)0}, K_tail);\n"
       << "                auto V_tail = rpu::tile::load_explicit_2d<half,\n"
       << "                    D, BKV_SLICE>(v, tail_base, v_slice_desc, "
          "&ctx);\n"
       << "                ctx.store<half, D, BKV_SLICE>(\n"
       << "                    Vspm, IndexList<2>{(short)0,\n"
       << "                                          (short)(4 * BKV_SLICE)},\n"
       << "                    V_tail);\n"
       << "            }\n"
       << "        }\n"
       << "        rpu::sync_warps<0, 4, rpu::Scope::Core>();\n"
       << "#endif\n"
       << "#ifdef RPU_BOARD\n"
       << "        auto S_ij = ctx.zeros<half, BLOCK_M, BKV>();\n"
       << "        {\n"
       << "            auto k_scope = ctx.scope_guard();\n"
       << "            auto K_chunk = ctx.load<half, BKV, D>(\n"
       << "                Kspm, IndexList<2>{(short)0, (short)0});\n"
       << "            auto scale_scope = ctx.set_scale(0.0625f);\n"
       << "            ctx.mma<BLOCK_M, D, BKV>(Q_tile, K_chunk, S_ij);\n"
       << "        }\n"
       << "        {\n"
       << "            auto mask_scope = ctx.scope_guard();\n"
       << "            auto mask_tile = ctx.load<half, BLOCK_M, BKV>(\n"
       << "                Mask_arr, IndexList<2>{q_start, "
          "(short)kv_block_start});\n"
       << "            S_ij += mask_tile;\n"
       << "        }\n"
       << "        {\n"
       << "            auto normalize_scope = ctx.scope_guard();\n"
       << "            auto m_block = ctx.reduce_max<1>(S_ij);\n"
       << "            auto m_new = rpu::max_binop(m_i, m_block);\n"
       << "            auto alpha = exp(m_i - m_new);\n"
       << "            l_i *= alpha;\n"
       << "            O_acc *= alpha;\n"
       << "            S_ij -= m_new;\n"
       << "            rpu::copy_to(m_i, m_new);\n"
       << "        }\n"
       << "        {\n"
       << "            auto probability_scope = ctx.scope_guard();\n"
       << "            auto P_ij = exp(S_ij);\n"
       << "            rpu::copy_to(S_ij, P_ij);\n"
       << "        }\n"
       << "        {\n"
       << "            auto sum_scope = ctx.scope_guard();\n"
       << "            if constexpr (BLOCK_M == 16) {\n"
       << "                #pragma unroll\n"
       << "                for (short slice = 0; slice < BKV_SLICES; ++slice) "
          "{\n"
       << "                    auto partial_scope = ctx.scope_guard();\n"
       << "                    auto part = rpu::local_tile<16, 16>(\n"
       << "                        S_ij, IndexList<2>{(short)0, (short)(slice "
          "* 16)});\n"
       << "                    auto partial = ctx.reduce_sum<1>(part);\n"
       << "                    l_i += partial;\n"
       << "                }\n"
       << "            } else {\n"
       << "                auto rsum_P = ctx.reduce_sum<1>(S_ij);\n"
       << "                l_i += rsum_P;\n"
       << "            }\n"

       << "        }\n"
       << "        {\n"
       << "            auto v_scope = ctx.scope_guard();\n"
       << "            auto V_chunk = ctx.load<half, D, BKV>(\n"
       << "                Vspm, IndexList<2>{(short)0, (short)0});\n"
       << "            ctx.mma<BLOCK_M, BKV, D>(S_ij, V_chunk, O_acc);\n"
       << "        }\n"
       << "#else\n"
       << "        #pragma unroll\n"
       << "        for (short slice = 0; slice < BKV_SLICES; ++slice) {\n"
       << "        auto slice_scope = ctx.scope_guard();\n"
       << "        const int kv_start = kv_block_start +\n"
       << "                             (int)slice * (int)BKV_SLICE;\n"
       << "#ifdef RPU_BOARD\n"
       << "        auto K_chunk = ctx.load<half, BKV_SLICE, D>(\n"
       << "            Kspm, IndexList<2>{(short)(slice * BKV_SLICE), "
          "(short)0});\n"
       << "#else\n"
       << "        const int kv_base = "
          "rpu::tile::swizzle::kv_base_offset(\n"
       << "            PACKED_B_KV_PARAMS, (short)0, (short)0, kv_start / 16,\n"
       << "            effective_head);\n"
       << "        const auto k_desc = "
          "rpu::tile::swizzle::make_kv_cache_desc<\n"
       << "            rpu::tile::swizzle::KVCacheOrder::K>(\n"
       << "                PACKED_B_KV_PARAMS, (short)1, (short)16);\n"
       << "        auto K_chunk = rpu::tile::load_explicit_2d<half, BKV_SLICE, "
          "D>(\n"
       << "            k, kv_base, k_desc, &ctx);\n"
       << "#endif\n"
       << "        auto S_ij = ctx.zeros<half, BLOCK_M, BKV_SLICE>();\n"
       << "        {\n"
       << "            auto scale_scope = ctx.set_scale(0.0625f);\n"
       << "            ctx.mma<BLOCK_M, D, BKV_SLICE>(Q_tile, K_chunk, S_ij);\n"
       << "        }\n"
       << "        {\n"
       << "            auto mask_scope = ctx.scope_guard();\n"
       << "            auto mask_tile = ctx.load<half, BLOCK_M, BKV_SLICE>(\n"
       << "                Mask_arr, IndexList<2>{q_start, (short)kv_start});\n"
       << "            S_ij += mask_tile;\n"
       << "        }\n"
       << "        auto m_block = ctx.reduce_max<1>(S_ij);\n"
       << "        auto m_new = rpu::max_binop(m_i, m_block);\n"
       << "        auto alpha = exp(m_i - m_new);\n"
       << "        S_ij -= m_new;\n"
       << "        S_ij = exp(S_ij);\n"
       << "        auto rsum_P = ctx.reduce_sum<1>(S_ij);\n"
       << "        l_i *= alpha;\n"
       << "        l_i += rsum_P;\n"
       << "        O_acc *= alpha;\n"
       << "#ifdef RPU_BOARD\n"
       << "        auto V_chunk = ctx.load<half, D, BKV_SLICE>(\n"
       << "            Vspm, IndexList<2>{(short)0,\n"
       << "                                   (short)(slice * BKV_SLICE)});\n"
       << "#else\n"
       << "        const auto v_desc = "
          "rpu::tile::swizzle::make_kv_cache_desc<\n"
       << "            rpu::tile::swizzle::KVCacheOrder::V>(\n"
       << "                PACKED_B_KV_PARAMS, (short)1, (short)16);\n"
       << "        auto V_chunk = rpu::tile::load_explicit_2d<half, D, "
          "BKV_SLICE>(\n"
       << "            v, kv_base, v_desc, &ctx);\n"
       << "#endif\n"
       << "        ctx.mma<BLOCK_M, BKV_SLICE, D>(S_ij, V_chunk, O_acc);\n"
       << "        rpu::copy_to(m_i, m_new);\n"
       << "        }\n"
       << "#endif\n"
       << "#ifdef RPU_BOARD\n"
       << "        rpu::sync_warps<0, 4, rpu::Scope::Core>();\n"
       << "#endif\n"
       << "    }\n"
       << "    auto O_final = O_acc / l_i;\n"
       << "    ctx.store<half, BLOCK_M, D>(\n"
       << "        O_arr, IndexList<2>{q_start, (short)0}, O_final);\n"
       << "}\n"
       << "__rprog__ void " << plan.kernelName
       << "(half* arg0, half* arg1, DDR_large arg2, DDR_large arg3,\n"
       << "                   half* arg4, unsigned int s_qry_acc\n"
       << "#ifdef RPU_BOARD\n"
       << "                   , half* arg6, half* arg7\n"
       << "#endif\n"
       << "                   ) {\n"
       << "    VcfgContext ctx;\n"
       << "    const short qi = (short)blockIdx.x;\n"
       << "    if (qi < 3)\n"
       << "        packed_b_block<128>(ctx, arg0, arg1, arg2, arg3, arg4,\n"
       << "#ifdef RPU_BOARD\n"
       << "                       arg6, arg7,\n"
       << "#endif\n"
       << "                       (short)(qi * BM));\n"
       << "    else\n"
       << "        packed_b_block<16>(ctx, arg0, arg1, arg2, arg3, arg4,\n"
       << "#ifdef RPU_BOARD\n"
       << "                      arg6, arg7,\n"
       << "#endif\n"
       << "                      (short)384);\n"
       << "    (void)s_qry_acc;\n"
       << "}\n";
    return os.str();
  }

  if (profile == 4) {
    const int64_t outerKVBlocks = (*seqK + *blockKV - 1) / *blockKV;
    if (*fixed != 1 || *batch != 1 || *seqQ != 50 || physicalSeqQ != 64 ||
        *seqK != 850 || maskPhysicalK != 864 || *headDim != 256 ||
        logicalHeadDim != 256 || *qHeads != 8 || *kvHeads != 8 ||
        logicalKvHeads != 1 || *cores != 8 || *blockQ != 64 ||
        *blockKV != 176 || *gridX != 1 || *gridY != 1 || *warpsPerCore != 8 ||
        *cacheLen != 800 || *causal || *noScale || maskKind != 2 ||
        tailQ != 14 || tailK != 14 || !*online || *out != 0 || *q != 1 ||
        *k != 2 || *v != 3 || *mask != 4 || *sQryAcc != 5 || *kScratch != 6 ||
        *vScratch != 7 || qBlocks != 1 || headsPerCore != 1 ||
        outerKVBlocks != 5) {
      op.emitError("direct FlashAttention emitter received a non-exact "
                   "Packed-C Q50/K850 profile");
      return failure();
    }

    std::string source;
    llvm::raw_string_ostream os(source);
    os << "// Auto-emitted from the semantically recognized Packed-C "
          "FlashAttention.\n"
       << "// Logical contract is Q50/readK850. Physical Q64/K864 padding "
          "is non-contributing and must never change plan/runtime lengths.\n"
       << "// rpu-required-grid: x=1 y=1 cores=8 warps_per_core=8\n"
       << "#include \"rpu_tile.h\"\n"
       << "using namespace rpu;\n"
       << "constexpr short D = 256;\n"
       << "constexpr short LOGICAL_Q = 50;\n"
       << "constexpr short PHYSICAL_Q = 64;\n"
       << "constexpr short LOGICAL_K = 850;\n"
       << "constexpr short PHYSICAL_K = 864;\n"
       << "constexpr short OUTER_BKV = 176;\n"
       << "constexpr short FULL_OUTER_BLOCKS = 4;\n"
       << "constexpr rpu::tile::swizzle::KVCacheParams PACKED_C_KV_PARAMS{\n"
       << "    2, 16, 256, 256};\n"
       << "template <short NK>\n"
       << "RPU_INLINE void packed_c_block(\n"
       << "    VcfgContext &ctx, half *mask, DDR_large k, DDR_large v,\n"
       << "    short kv_start, short core,\n"
       << "    decltype(ctx.zeros<half, PHYSICAL_Q, D>()) &q_tile,\n"
       << "    decltype(ctx.full<half, PHYSICAL_Q, 1>(\n"
          "        (half)-65504.0f)) &row_max,\n"
       << "    decltype(ctx.zeros<half, PHYSICAL_Q, 1>()) &row_sum,\n"
       << "    decltype(ctx.zeros<half, PHYSICAL_Q, D>()) &acc) {\n"
       << "    auto scope = ctx.scope_guard();\n"
       << "    Array<half, 2> Mask_arr{mask, PHYSICAL_Q, PHYSICAL_K};\n"
       << "    const int kv_base = rpu::tile::swizzle::kv_base_offset(\n"
       << "        PACKED_C_KV_PARAMS, (short)0, (short)0, kv_start / 16, "
          "core);\n"
       << "    auto S_ij = ctx.zeros<half, PHYSICAL_Q, NK>();\n"
       << "    {\n"
       << "        auto k_scope = ctx.scope_guard();\n"
       << "        const auto k_desc = "
          "rpu::tile::swizzle::make_kv_cache_desc<\n"
       << "            rpu::tile::swizzle::KVCacheOrder::K>(\n"
       << "                PACKED_C_KV_PARAMS, (short)(NK / 16), (short)16);\n"
       << "        auto K_chunk = rpu::tile::load_explicit_2d<half, NK, D>(\n"
       << "            k, kv_base, k_desc, &ctx);\n"
       << "        auto scale_scope = ctx.set_scale(0.0625f);\n"
       << "        ctx.mma<PHYSICAL_Q, D, NK>(q_tile, K_chunk, S_ij);\n"
       << "    }\n"
       << "    {\n"
       << "        auto mask_scope = ctx.scope_guard();\n"
       << "        auto mask_tile = ctx.load<half, PHYSICAL_Q, NK>(\n"
       << "            Mask_arr, IndexList<2>{(short)0, kv_start});\n"
       << "        S_ij += mask_tile;\n"
       << "    }\n"
       << "    {\n"
       << "        auto normalize_scope = ctx.scope_guard();\n"
       << "        auto m_block = ctx.reduce_max<1>(S_ij);\n"
       << "        auto m_new = rpu::max_binop(row_max, m_block);\n"
       << "        auto alpha = exp(row_max - m_new);\n"
       << "        row_sum *= alpha;\n"
       << "        acc *= alpha;\n"
       << "        S_ij -= m_new;\n"
       << "        rpu::copy_to(row_max, m_new);\n"
       << "    }\n"
       << "    {\n"
       << "        auto probability_scope = ctx.scope_guard();\n"
       << "        auto P_ij = exp(S_ij);\n"
       << "        rpu::copy_to(S_ij, P_ij);\n"
       << "    }\n"
       << "    {\n"
       << "        auto sum_scope = ctx.scope_guard();\n"
       << "        auto rsum_P = ctx.reduce_sum<1>(S_ij);\n"
       << "        row_sum += rsum_P;\n"
       << "    }\n"
       << "    const auto v_desc = "
          "rpu::tile::swizzle::make_kv_cache_desc<\n"
       << "        rpu::tile::swizzle::KVCacheOrder::V>(\n"
       << "            PACKED_C_KV_PARAMS, (short)(NK / 16), (short)16);\n"
       << "    auto V_chunk = rpu::tile::load_explicit_2d<half, D, NK>(\n"
       << "        v, kv_base, v_desc, &ctx);\n"
       << "    ctx.mma<PHYSICAL_Q, NK, D>(S_ij, V_chunk, acc);\n"
       << "}\n"
       << "__rprog__ void " << plan.kernelName
       << "(half* arg0, half* arg1, DDR_large arg2, DDR_large arg3,\n"
       << "                   half* arg4, unsigned int s_qry_acc\n"
       << "#ifdef RPU_BOARD\n"
       << "                   , half* arg6, half* arg7\n"
       << "#endif\n"
       << "                   ) {\n"
       << "    VcfgContext ctx;\n"
       << "    Array<half, 2> Q_arr{arg1, PHYSICAL_Q, D};\n"
       << "    Array<half, 2> O_arr{arg0, PHYSICAL_Q, D};\n"
       << "    const short core = (short)(coreId_u & 7);\n"
       << "    auto Q_tile = ctx.load<half, PHYSICAL_Q, D>(\n"
       << "        Q_arr, IndexList<2>{(short)0, (short)0});\n"
       << "    auto m_i = ctx.full<half, PHYSICAL_Q, 1>((half)-65504.0f);\n"
       << "    auto l_i = ctx.zeros<half, PHYSICAL_Q, 1>();\n"
       << "    auto O_acc = ctx.zeros<half, PHYSICAL_Q, D>();\n"
       << "    #pragma rpu_hwloop_ul\n"
       << "    for (short outer = 0; outer < FULL_OUTER_BLOCKS; ++outer) {\n"
       << "        packed_c_block<176>(ctx, arg4, arg2, arg3,\n"
       << "            (short)(outer * OUTER_BKV), core,\n"
       << "            Q_tile, m_i, l_i, O_acc);\n"
       << "    }\n"
       << "    packed_c_block<160>(ctx, arg4, arg2, arg3, (short)704, core,\n"
       << "                      Q_tile, m_i, l_i, O_acc);\n"
       << "    auto O_final = O_acc / l_i;\n"
       << "    // base tile stores the physical tile; Triton/plan semantics "
          "expose\n"
       << "    // only q<50 and board validation must ignore/preserve no "
          "logical\n"
       << "    // result in rows 50:64.\n"
       << "    ctx.store<half, PHYSICAL_Q, D>(\n"
       << "        O_arr, IndexList<2>{(short)0, (short)0}, O_final);\n"
       << "    (void)s_qry_acc;\n"
       << "#ifdef RPU_BOARD\n"
       << "    (void)arg6;\n"
       << "    (void)arg7;\n"
       << "#endif\n"
       << "}\n";
    return os.str();
  }

  if (*fixed != 1 || *batch != 1 || *seqQ != 512 || *seqK != 512 ||
      *headDim != 128 || *qHeads != 16 || *kvHeads != 8 || *cores != 8 ||
      *blockQ != 128 || *blockKV != 128 || *gridX != 4 || *gridY != 2 ||
      *warpsPerCore != 8 || *cacheLen != 0 || !*causal || !*noScale ||
      !*online || *out != 0 || *q != 1 || *k != 2 || *v != 3 || *mask != 4 ||
      *sQryAcc != 5 || *kScratch != 6 || *vScratch != 7 || qBlocks != 4 ||
      headsPerCore != 2 || kvBlocks != 4) {
    op.emitError("direct FlashAttention emitter received an unsupported "
                 "profile; recognizer/emitter contract drift");
    return failure();
  }

  std::string source;
  llvm::raw_string_ostream os(source);
  os << "// Auto-emitted from a semantically recognized Triton "
        "FlashAttention.\n"
     << "// ABI: O,Q local SPM; K,V UnifiedDDR prepacked KV caches; mask; "
        "shared K/V SPM scratch.\n"
     << "// rpu-required-grid: x=" << qBlocks << " y=" << headsPerCore
     << " cores=" << *cores << " warps_per_core=8\n"
     << "#include \"rpu_tile.h\"\n"
     << "using namespace rpu;\n"
     << "constexpr short BM = " << *blockQ << ";\n"
     << "constexpr short BD = " << *headDim << ";\n"
     << "constexpr short SEQ_Q = " << *seqQ << ";\n"
     << "constexpr short SEQ_K = " << *seqK << ";\n"
     << "constexpr short BLOCK_KV = " << *blockKV << ";\n"
     << "constexpr short HEADS_PER_CORE = " << headsPerCore << ";\n"
     << "constexpr short Q_BLOCKS = " << qBlocks << ";\n"
     << "constexpr short KV_BLOCKS = " << kvBlocks << ";\n"
     << "constexpr short Q_ROW_STRIDE = " << headsPerCore * *headDim << ";\n"
     << "__rprog__ void " << plan.kernelName
     << "(half* arg0, half* arg1, DDR_large arg2, DDR_large arg3, "
        "half* arg4, unsigned int arg5\n"
     << "#ifdef RPU_BOARD\n"
     << "                   , half* arg6, half* arg7\n"
     << "#endif\n"
     << "                   ) {\n"
     << "    VcfgContext ctx;\n"
     << "    const unsigned int context_len = arg5 + (unsigned int)SEQ_Q;\n"
     << "    const short kv_blocks = (short)((context_len + "
        "(unsigned int)BLOCK_KV - 1u) / (unsigned int)BLOCK_KV);\n"
     << "    Array<half, 2> Q_arr{arg" << *q << ", SEQ_Q, Q_ROW_STRIDE};\n"
     << "    Array<half, 2> O_arr{arg" << *out << ", SEQ_Q, Q_ROW_STRIDE};\n"
     << "    Array<half, 2> Mask_arr{arg" << *mask << ", BM, BLOCK_KV};\n"
     << "    Array<half, 4, MemScope::UnifiedDDR, "
        "layout::prepacked<KVCacheK>> K_arr{reinterpret_cast<half*>(arg"
     << *k << ".addr), 1, " << *kvHeads << ", (int)context_len, BD};\n"
     << "    Array<half, 4, MemScope::UnifiedDDR, "
        "layout::prepacked<KVCacheV>> V_arr{reinterpret_cast<half*>(arg"
     << *v << ".addr), 1, " << *kvHeads << ", (int)context_len, BD};\n"
     << "    const short core_k = (short)(coreId_u & 7);\n"
     << "    const short qi = (short)blockIdx.x;\n"
     << "    const short hi = (short)blockIdx.y;\n"
     << "    const short q_start = (short)(qi * BM);\n"
     << "    const unsigned int q_global_start = "
        "arg5 + (unsigned int)(unsigned short)q_start;\n"
     << "    auto Q_tile = ctx.load<half, BM, BD>(Q_arr, "
        "IndexList<2>{q_start, (short)(hi * BD)});\n"
     << "    auto m_i = ctx.full<half, BM, 1>((half)(-65504.0f));\n"
     << "    auto l_i = ctx.full<half, BM, 1>((half)0.0f);\n"
     << "    auto O_acc = ctx.zeros<half, BM, BD>();\n"
     << "#ifdef RPU_BOARD\n"
     << "    Array<half, 2> Kspm{arg" << *kScratch << ", BLOCK_KV, BD};\n"
     << "    Array<half, 2> Vspm{arg" << *vScratch << ", BD, BLOCK_KV};\n"
     << "    const short w = (short)(qi * HEADS_PER_CORE + hi);\n"
     << "    #pragma rpu_hwloop_ul\n"
     << "    for (short j = 0; j < kv_blocks; ++j) {\n"
     << "        auto loop_scope = ctx.scope_guard();\n"
     << "        const int kv_start = (int)j * (int)BLOCK_KV;\n";
  if (*causal)
    os << "        const int diag = (int)q_global_start - kv_start;\n";
  os << "        {\n"
     << "            auto load_scope = ctx.scope_guard();\n"
     << "            auto K_slice = ctx.load<half, 16, BD>(K_arr, "
        "IndexList<4>{(short)0, core_k, kv_start + (int)w * 16, (short)0});\n"
     << "            ctx.store<half, 16, BD>(Kspm, "
        "IndexList<2>{(short)(w * 16), (short)0}, K_slice);\n"
     << "            auto V_slice = ctx.load<half, 16, BLOCK_KV>(V_arr, "
        "IndexList<4>{(short)0, core_k, kv_start, (short)(w * 16)});\n"
     << "            ctx.store<half, 16, BLOCK_KV>(Vspm, "
        "IndexList<2>{(short)(w * 16), (short)0}, V_slice);\n"
     << "        }\n"
     << "        rpu::sync_warps<0, 8, rpu::Scope::Core>();\n";
  if (*causal)
    os << "        if (diag > -(BLOCK_KV - 1)) {\n";
  else
    os << "        {\n";
  os << "            auto S_ij = ctx.zeros<half, BM, BLOCK_KV>();\n"
     << "            {\n"
     << "                auto k_scope = ctx.scope_guard();\n"
     << "                auto K_chunk = ctx.load<half, BLOCK_KV, BD>(Kspm, "
        "IndexList<2>{(short)0, (short)0});\n"
     << "                auto scale_scope = ctx.set_scale(1.0f);\n"
     << "                ctx.mma<BM, BD, BLOCK_KV>(Q_tile, K_chunk, S_ij);\n"
     << "            }\n";
  if (*causal)
    os << "            if (diag < BM - 1) {\n"
       << "                auto mask_scope = ctx.scope_guard();\n"
       << "                auto xtri = ctx.load<half, BM, BLOCK_KV>(Mask_arr, "
          "IndexList<2>{(short)0, (short)0});\n"
       << "                S_ij += xtri;\n"
       << "            }\n";
  os << "            auto m_block = ctx.reduce_max<1>(S_ij);\n"
     << "            auto m_new = rpu::max_binop(m_i, m_block);\n"
     << "            auto alpha = exp(m_i - m_new);\n"
     << "            S_ij -= m_new;\n"
     << "            S_ij = exp(S_ij);\n"
     << "            auto rsum_P = ctx.reduce_sum<1>(S_ij);\n"
     << "            l_i *= alpha;\n"
     << "            l_i += rsum_P;\n"
     << "            O_acc *= alpha;\n"
     << "            {\n"
     << "                auto v_scope = ctx.scope_guard();\n"
     << "                auto V_chunk = ctx.load<half, BD, BLOCK_KV>(Vspm, "
        "IndexList<2>{(short)0, (short)0});\n"
     << "                ctx.mma<BM, BLOCK_KV, BD>(S_ij, V_chunk, O_acc);\n"
     << "            }\n"
     << "            rpu::copy_to(m_i, m_new);\n"
     << "        }\n"
     << "        rpu::sync_warps<0, 8, rpu::Scope::Core>();\n"
     << "    }\n"
     << "#else\n"
     << "    #pragma rpu_hwloop_ul\n"
     << "    for (short j = 0; j < kv_blocks; ++j) {\n"
     << "        auto loop_scope = ctx.scope_guard();\n"
     << "        const int kv_start = (int)j * (int)BLOCK_KV;\n";
  if (*causal)
    os << "        const int diag = (int)q_global_start - kv_start;\n"
       << "        if (diag <= -(BLOCK_KV - 1)) continue;\n";
  os << "        auto S_ij = ctx.zeros<half, BM, BLOCK_KV>();\n"
     << "        {\n"
     << "            auto k_scope = ctx.scope_guard();\n"
     << "            auto K_chunk = ctx.load<half, BLOCK_KV, BD>(K_arr, "
        "IndexList<4>{(short)0, core_k, kv_start, (short)0});\n"
     << "            auto scale_scope = ctx.set_scale(1.0f);\n"
     << "            ctx.mma<BM, BD, BLOCK_KV>(Q_tile, K_chunk, S_ij);\n"
     << "        }\n";
  if (*causal)
    os << "        if (diag < BM - 1) {\n"
       << "            auto mask_scope = ctx.scope_guard();\n"
       << "            auto xtri = ctx.load<half, BM, BLOCK_KV>(Mask_arr, "
          "IndexList<2>{(short)0, (short)0});\n"
       << "            S_ij += xtri;\n"
       << "        }\n";
  os << "        auto m_block = ctx.reduce_max<1>(S_ij);\n"
     << "        auto m_new = rpu::max_binop(m_i, m_block);\n"
     << "        auto alpha = exp(m_i - m_new);\n"
     << "        S_ij -= m_new;\n"
     << "        S_ij = exp(S_ij);\n"
     << "        auto rsum_P = ctx.reduce_sum<1>(S_ij);\n"
     << "        l_i *= alpha;\n"
     << "        l_i += rsum_P;\n"
     << "        O_acc *= alpha;\n"
     << "        {\n"
     << "            auto v_scope = ctx.scope_guard();\n"
     << "            auto V_chunk = ctx.load<half, BD, BLOCK_KV>(V_arr, "
        "IndexList<4>{(short)0, core_k, kv_start, (short)0});\n"
     << "            ctx.mma<BM, BLOCK_KV, BD>(S_ij, V_chunk, O_acc);\n"
     << "        }\n"
     << "        rpu::copy_to(m_i, m_new);\n"
     << "    }\n"
     << "#endif\n"
     << "    auto O_final = O_acc / l_i;\n"
     << "    ctx.store<half, BM, BD>(O_arr, "
        "IndexList<2>{q_start, (short)(hi * BD)}, O_final);\n"
     << "}\n";
  return os.str();
}
} // namespace packed_compat
} // namespace rpu
} // namespace mlir
