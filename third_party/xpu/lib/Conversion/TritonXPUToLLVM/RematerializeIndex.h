// Rebuild side-effect-free integer index arithmetic in the layout that
// consumes it. A different core can own a logical coordinate after a
// convert_layout, so repeating the old register slots can change its value.
#pragma once
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"

namespace {
using namespace mlir;

static bool uniformIndexScalar(Value value, DenseSet<Value> &seen);

static bool uniformIndexControl(Block *block, DenseSet<Value> &seen,
                                DenseSet<Block *> &blocks) {
  if (!blocks.insert(block).second)
    return true;
  if (isa<FunctionOpInterface>(block->getParentOp()) && block->isEntryBlock())
    return true;
  if (block->hasNoPredecessors())
    return false;
  for (Block *pred : block->getPredecessors()) {
    Operation *term = pred->getTerminator();
    if (auto branch = dyn_cast<cf::CondBranchOp>(term)) {
      if (!uniformIndexScalar(branch.getCondition(), seen))
        return false;
    } else if (!isa<cf::BranchOp>(term)) {
      return false;
    }
    if (!uniformIndexControl(pred, seen, blocks))
      return false;
  }
  return true;
}

static bool uniformIndexScalar(Value value, DenseSet<Value> &seen) {
  if (isa<ShapedType>(value.getType()))
    return false;
  if (!seen.insert(value).second)
    return true; // Inspect every non-cyclic incoming dependency below.
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    Block *block = arg.getOwner();
    if (auto function = dyn_cast<FunctionOpInterface>(block->getParentOp()))
      if (block->isEntryBlock())
        return SymbolTable::getSymbolVisibility(function) ==
               SymbolTable::Visibility::Public;
    if (block->hasNoPredecessors())
      return false;
    // Uniform incoming values do not imply a uniform phi when the cores
    // choose different incoming edges. Inspect the controlling CFG too.
    DenseSet<Block *> blocks;
    if (!uniformIndexControl(block, seen, blocks))
      return false;
    for (Block *pred : block->getPredecessors()) {
      Operation *term = pred->getTerminator();
      if (auto branch = dyn_cast<cf::BranchOp>(term)) {
        if (!uniformIndexScalar(branch.getDestOperands()[arg.getArgNumber()],
                                seen))
          return false;
      } else if (auto branch = dyn_cast<cf::CondBranchOp>(term)) {
        if (!uniformIndexScalar(branch.getCondition(), seen))
          return false;
        if (branch.getTrueDest() == block &&
            !uniformIndexScalar(
                branch.getTrueDestOperands()[arg.getArgNumber()], seen))
          return false;
        if (branch.getFalseDest() == block &&
            !uniformIndexScalar(
                branch.getFalseDestOperands()[arg.getArgNumber()], seen))
          return false;
      } else {
        return false;
      }
    }
    return true;
  }
  Operation *def = value.getDefiningOp();
  if (!def || def->getNumRegions())
    return false;
  StringRef name = def->getName().getStringRef();
  if (name == "tt.get_program_id" || name == "tt.get_num_programs" ||
      name == "triton_xpu.get_cluster_id" ||
      name == "triton_xpu.get_num_cluster")
    return true;
  if (auto load = dyn_cast<triton::LoadOp>(def)) {
    auto pointer = dyn_cast<triton::PointerType>(load.getPtr().getType());
    if (!pointer || pointer.getAddressSpace() != 1 || load.getIsVolatile())
      return false;
    // Reuse the existing SSA load result; never duplicate or move the read.
    // Only a common GM address, mask and fallback under uniform control can
    // supply the same scalar to every core. Equal LM addresses are private.
    DenseSet<Block *> blocks;
    return uniformIndexControl(def->getBlock(), seen, blocks) &&
           llvm::all_of(def->getOperands(), [&](Value input) {
             return uniformIndexScalar(input, seen);
           });
  }
  if ((def->getName().getDialectNamespace() != "arith" &&
       !isa<triton::AddPtrOp>(def)) ||
      !isMemoryEffectFree(def))
    return false;
  return llvm::all_of(def->getOperands(), [&](Value operand) {
    return uniformIndexScalar(operand, seen);
  });
}

class IndexRematerializer {
  OpBuilder builder;
  SmallVector<Operation *> created;
  DenseMap<std::pair<Value, Type>, Value> memo;

  Value clone(Operation *def, RankedTensorType want, ValueRange operands) {
    IRMapping mapping;
    for (auto [old, replacement] : llvm::zip(def->getOperands(), operands))
      mapping.map(old, replacement);
    Operation *copy = builder.clone(*def, mapping);
    copy->getResult(0).setType(want);
    if (auto constant = dyn_cast<arith::ConstantOp>(copy)) {
      auto attr = cast<DenseElementsAttr>(constant.getValue());
      constant.setValueAttr(
          DenseElementsAttr::get(want, attr.getSplatValue<Attribute>()));
    }
    created.push_back(copy);
    return copy->getResult(0);
  }

  Value build(Value value, RankedTensorType want) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type || type.getShape() != want.getShape() ||
        type.getElementType() != want.getElementType() ||
        !isa<IntegerType>(type.getElementType()))
      return {};
    auto key = std::make_pair(value, Type(want));
    if (Value cached = memo.lookup(key))
      return cached;
    Operation *def = value.getDefiningOp();
    if (!def || def->getNumResults() != 1 || def->getNumRegions() ||
        !isMemoryEffectFree(def))
      return {};
    SmallVector<Value> operands;
    if (auto cvt = dyn_cast<triton::xpu::ConvertLayoutOp>(def)) {
      return build(cvt.getSrc(), want);
    } else if (auto constant = dyn_cast<arith::ConstantOp>(def)) {
      auto attr = dyn_cast<DenseElementsAttr>(constant.getValue());
      if (!attr || !attr.isSplat())
        return {};
    } else if (isa<triton::MakeRangeOp>(def)) {
      auto layout = want.getEncoding();
      if (auto slice = dyn_cast_or_null<triton::gpu::SliceEncodingAttr>(layout))
        layout = slice.getParent();
      if (!isa_and_nonnull<triton::xpu::ClusterLayoutAttr>(layout))
        return {};
    } else if (auto splat = dyn_cast<triton::SplatOp>(def)) {
      DenseSet<Value> seen;
      if (!uniformIndexScalar(splat.getSrc(), seen))
        return {};
      operands.push_back(splat.getSrc());
    } else if (auto expand = dyn_cast<triton::ExpandDimsOp>(def)) {
      auto parent =
          dyn_cast_or_null<triton::xpu::ClusterLayoutAttr>(want.getEncoding());
      if (!parent)
        return {};
      auto source = cast<RankedTensorType>(expand.getSrc().getType());
      auto slice = triton::gpu::SliceEncodingAttr::get(
          builder.getContext(), expand.getAxis(),
          cast<triton::gpu::DistributedEncodingTrait>(Attribute(parent)));
      Value input =
          build(expand.getSrc(),
                RankedTensorType::get(source.getShape(),
                                      source.getElementType(), slice));
      if (!input)
        return {};
      operands.push_back(input);
    } else if (isa<triton::BroadcastOp, triton::xpu::BroadcastOp>(def)) {
      auto parent =
          dyn_cast_or_null<triton::xpu::ClusterLayoutAttr>(want.getEncoding());
      if (!parent)
        return {};
      auto source = cast<RankedTensorType>(def->getOperand(0).getType());
      if (source.getRank() != want.getRank())
        return {};
      auto spc = llvm::to_vector(parent.getSizePerCore());
      for (unsigned dim = 0; dim < spc.size(); ++dim)
        spc[dim] = std::min<int64_t>(spc[dim], source.getShape()[dim]);
      auto layout = triton::xpu::ClusterLayoutAttr::get(
          builder.getContext(), spc, parent.getCoresPerGroup(),
          parent.getGroupsPerCluster(), parent.getOrder());
      Value input =
          build(def->getOperand(0),
                RankedTensorType::get(source.getShape(),
                                      source.getElementType(), layout));
      if (!input)
        return {};
      operands.push_back(input);
    } else if (def->getName().getDialectNamespace() == "arith" &&
               def->hasTrait<OpTrait::Elementwise>()) {
      for (Value input : def->getOperands()) {
        if (auto inputType = dyn_cast<RankedTensorType>(input.getType())) {
          if (inputType.getShape() != want.getShape())
            return {};
          input = build(input, RankedTensorType::get(inputType.getShape(),
                                                     inputType.getElementType(),
                                                     want.getEncoding()));
          if (!input)
            return {};
        } else {
          DenseSet<Value> seen;
          if (!uniformIndexScalar(input, seen))
            return {};
        }
        operands.push_back(input);
      }
    } else {
      return {};
    }
    Value result = clone(def, want, operands);
    memo[key] = result;
    return result;
  }

public:
  explicit IndexRematerializer(Operation *before) : builder(before) {}

  Value run(Value source, RankedTensorType want) {
    Value result = build(source, want);
    if (!result)
      for (Operation *op : llvm::reverse(created))
        op->erase();
    return result;
  }
};

static void rematerializeIndexConversions(triton::FuncOp function) {
  SmallVector<triton::xpu::ConvertLayoutOp> conversions;
  function.walk(
      [&](triton::xpu::ConvertLayoutOp op) { conversions.push_back(op); });
  for (auto op : conversions) {
    auto want = dyn_cast<RankedTensorType>(op.getType());
    if (!want || !isa<IntegerType>(want.getElementType()) ||
        !want.getEncoding() || want == op.getSrc().getType())
      continue;
    IndexRematerializer rematerializer(op);
    if (Value replacement = rematerializer.run(op.getSrc(), want)) {
      op.replaceAllUsesWith(replacement);
      op.erase();
    }
  }
}
} // namespace
