#include "triton/Analysis/NewAnalysis/Utility.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
namespace {
// Looks through the ops that only re-tag a value: integer width casts and
// the layout bridge.
static Value stripRetag(Value v) {
  while (auto *def = v.getDefiningOp()) {
    if (isa<mlir::arith::ExtSIOp, mlir::arith::ExtUIOp, mlir::arith::TruncIOp,
            triton::xpu::ConvertLayoutOp>(def))
      v = def->getOperand(0);
    else
      break;
  }
  return v;
}

// Whether a load, or the gm2lm that feeds it, is masked. Both take the
// pointer first and then, when masked, the mask and the `other` value.
static bool loadOperandIsMasked(Operation *op) {
  auto seg = op->getAttrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
  return !seg || seg.size() < 3 || seg[1] != 0 || seg[2] != 0;
}

// Whether `v` is the result of a load that every lane performs for itself:
// neither the load nor the gm2lm behind it is masked. A masked lane gets
// `other` instead of its own row, so the lanes of a row cannot be read from
// one address.
static bool isUnmaskedRowLoad(Value v) {
  auto load = v.getDefiningOp<triton::xpu::LoadOp>();
  if (!load || loadOperandIsMasked(load))
    return false;
  auto gm2lm = stripRetag(load.getPtr()).getDefiningOp<triton::xpu::GM2LMOp>();
  return gm2lm && !loadOperandIsMasked(gm2lm);
}

// The ops whose result varies with an operand exactly where that operand
// does, when the other operands are the same for all lanes: integer
// arithmetic and comparisons.
static bool isRowExpression(Operation *op) {
  return isa<mlir::arith::AddIOp, mlir::arith::SubIOp, mlir::arith::MulIOp,
             mlir::arith::DivSIOp, mlir::arith::DivUIOp, mlir::arith::RemSIOp,
             mlir::arith::RemUIOp, mlir::arith::AndIOp, mlir::arith::OrIOp,
             mlir::arith::XOrIOp, mlir::arith::ShLIOp, mlir::arith::ShRUIOp,
             mlir::arith::ShRSIOp, mlir::arith::CmpIOp>(op);
}

// Whether `v` is the same for all lanes: a scalar, a splat of a scalar or of
// a constant, or one of the row expressions between such values.
static bool isLaneUniform(Value v) {
  v = stripRetag(v);
  if (!isa<RankedTensorType>(v.getType()))
    return true;
  auto *def = v.getDefiningOp();
  if (!def)
    return false;
  if (auto cst = dyn_cast<mlir::arith::ConstantOp>(def)) {
    auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
    return dense && dense.isSplat();
  }
  if (auto splat = dyn_cast<triton::SplatOp>(def))
    return !isa<RankedTensorType>(splat.getSrc().getType());
  return isRowExpression(def) &&
         llvm::all_of(def->getOperands(), isLaneUniform);
}

// Whether `v` is a row expression over values that are the same for all
// lanes and over loaded values, and adds those loaded values to `leaves`.
static bool laneVaryingLeaves(Value v, llvm::SmallPtrSetImpl<Value> &leaves) {
  v = stripRetag(v);
  if (isLaneUniform(v))
    return true;
  auto *def = v.getDefiningOp();
  if (!def)
    return false;
  if (isRowExpression(def))
    return llvm::all_of(def->getOperands(), [&](Value operand) {
      return laneVaryingLeaves(operand, leaves);
    });
  leaves.insert(v);
  return true;
}
} // namespace

bool isLoadedRowWrap(arith::SelectOp sel) {
  // The condition and both arms are row expressions over values that are
  // the same for all lanes and over one loaded value.
  llvm::SmallPtrSet<Value, 4> leaves;
  if (!laneVaryingLeaves(sel.getCondition(), leaves) ||
      !laneVaryingLeaves(sel.getTrueValue(), leaves) ||
      !laneVaryingLeaves(sel.getFalseValue(), leaves) || leaves.size() != 1)
    return false;
  Value row = *leaves.begin();
  auto tensor = dyn_cast<RankedTensorType>(row.getType());
  if (!tensor || !isa<IntegerType>(tensor.getElementType()))
    return false;
  return isUnmaskedRowLoad(row);
}

std::map<Operation *, unsigned> ReduceOpHelper::reduceIdMap;
unsigned ReduceOpHelper::reduceNum = 0;
std::map<unsigned, std::unique_ptr<redSMOffsetInfo>>
    ReduceOpHelper::reduceSMOffsetMap;

std::map<Operation *, unsigned> ScanLoweringHelper::scanIdMap;
unsigned ScanLoweringHelper::scanNum = 0;
std::map<unsigned, std::unique_ptr<redSMOffsetInfo>>
    ScanLoweringHelper::scanSMOffsetMap;

bool ReduceOpHelper::isCoreSynchronous() {
  auto srcLayout = getSrcLayout();
  auto srcShape = getSrcShape();
  return triton::xpu::getCoresPerClusterWithUniqueData(srcLayout,
                                                       srcShape)[axis] == 1;
}

unsigned ReduceOpHelper::getIntraGroupSizeWithUniqueData() {
  auto srcReduceDimSize = static_cast<unsigned>(srcShape[axis]);
  unsigned elementPerThreads =
      triton::xpu::getUniqueContigPerCore(getSrcLayout(), getSrcShape())[axis];
  return std::min(srcReduceDimSize / elementPerThreads,
                  triton::xpu::getCoresPerGroupWithUniqueData(
                      getSrcLayout(), getSrcShape())[axis]);
}

SmallVector<unsigned> ReduceOpHelper::getXPUScratchConfig() {
  SmallVector<unsigned> smemShape;
  smemShape = convertType<unsigned>(getSrcShape());
  smemShape[axis] = 64;
  return smemShape;
}

unsigned ReduceOpHelper::getXPUScratchSizeInBytes() {
  auto smemShape = getXPUScratchConfig();
  auto elems = product<unsigned>(smemShape);

  unsigned bytesPerElem = 0;
  for (const auto &ty : srcElementTypes) {
    bytesPerElem +=
        ceil<unsigned>(getElementTypeOrSelf(ty).getIntOrFloatBitWidth(), 8);
  }
  // ReduceOpToLLVM::getSmemBases places one persistent loop-result-cache slot
  // per operand just past the partials when the reduce carries a loopIndex;
  // count it so later buffers cannot overlap the cache.
  unsigned cacheSlots = xpu_op.getLoopIndex() ? 1 : 0;
  return bytesPerElem * (elems + cacheSlots);
}

bool ScanLoweringHelper::isCoreSynchronous() { return false; }

unsigned ScanLoweringHelper::getIntraGroupSizeWithUniqueData() {
  auto srcReduceDimSize = static_cast<unsigned>(srcShape[getXPUAxis()]);
  unsigned elementPerThreads = triton::xpu::getUniqueContigPerCore(
      getSrcLayout(), getShape())[getXPUAxis()];
  return std::min(srcReduceDimSize / elementPerThreads,
                  triton::xpu::getCoresPerGroupWithUniqueData(
                      getSrcLayout(), getShape())[getXPUAxis()]);
}

triton::xpu::ClusterLayoutAttr ScanLoweringHelper::getXPUEncoding() {
  return cast<triton::xpu::ClusterLayoutAttr>(srcEncoding);
}

unsigned ScanLoweringHelper::getAxisNumElementsPerThreadXPU() {
  return getXPUEncoding().getSizePerCore()[getAxis()];
}

unsigned ScanLoweringHelper::getScratchSizeInElemsXPU() { return 64; }

std::map<Operation *, int64_t> SMHelper::smOffsetMap;

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const OffsetState &state) {
  switch (state) {
  case OffsetState::Unknown:
    os << "Unknown";
    break;
  case OffsetState::DiscreteSame:
    os << "Discrete Same";
    break;
  case OffsetState::Continuous:
    os << "Continuous";
    break;
  case OffsetState::Discrete:
    os << "Discrete";
    break;
  case OffsetState::LocallyContinuous:
    os << "Locally Continuous";
    break;
  case OffsetState::LocallyScalar:
    os << "Locally Scalar";
    break;
  default:
    os << "Invalid State";
    break;
  }
  return os;
}

size_t previousPowerOf2(size_t n) {
  size_t exp = std::log2(n);
  return std::pow(2, exp);
}

Type addrspaceCast(Type type, int addressSpace) {
  if (auto tensorType = mlir::dyn_cast<RankedTensorType>(type)) {
    auto elemTy = tensorType.getElementType();
    auto ptrTy = mlir::cast<triton::PointerType>(elemTy);
    auto valTy = ptrTy.getPointeeType();
    auto ptrTyWithNewAS = triton::PointerType::get(valTy, addressSpace);
    return RankedTensorType::get(tensorType.getShape(), ptrTyWithNewAS,
                                 tensorType.getEncoding());
  } else if (auto pointerType = mlir::dyn_cast<triton::PointerType>(type)) {
    auto valTy = pointerType.getPointeeType();
    auto ptrTyWithNewAS = triton::PointerType::get(valTy, addressSpace);
    return ptrTyWithNewAS;
  } else {
    llvm_unreachable("`type` must be a PointerType or RankedTensorType whose "
                     "element type is PointerType.");
  }
}

bool inOpChain(llvm::SetVector<Operation *> &opChain, Operation *op) {
  if (!op || opChain.empty())
    return false;
  for (int i = 0; i < opChain.size(); ++i) {
    if (op == opChain[i]) {
      return true;
    }
  }
  return false;
}

void getOpChainBwd(llvm::SetVector<Operation *> &opChain, Operation *op) {
  if (!op) {
    return;
  }
  opChain.insert(op);

  int noDefCnt = 0;
  for (auto operand : op->getOperands()) {
    if (!operand.getDefiningOp()) {
      noDefCnt++;
    }
  }

  if (isa<mlir::arith::ConstantOp>(op) || isa<triton::xpu::StoreOp>(op) ||
      noDefCnt == op->getNumOperands()) {
    return;
  }

  for (auto operand : op->getOperands()) {
    getOpChainBwd(opChain, operand.getDefiningOp());
  }
}

void getOpChainFwd(llvm::SetVector<Operation *> &opChain, Operation *op) {
  opChain.insert(op);

  if (isa<triton::xpu::LM2GMOp, triton::xpu::LM2GMMaskOp>(op)) {
    return;
  }

  for (auto userOp : op->getUsers()) {
    if (!opChain.contains(userOp)) {
      getOpChainFwd(opChain, userOp);
    }
  }
}

void getOpTreeBwd(llvm::SetVector<Operation *> &opTree,
                  llvm::SetVector<Operation *> &visitedOps, Operation *op,
                  const llvm::SmallPtrSetImpl<mlir::Value> *stopValues) {
  if (!op) {
    return;
  }
  visitedOps.insert(op);
  opTree.insert(op);

  if (isa<mlir::arith::ConstantOp>(op)) {
    // Do nothing
  } else {
    for (auto operand : op->getOperands()) {
      // A stop value is a loop-invariant leaf (e.g. a prior accumulate loop's
      // carried total): keep the op that consumes it, but do not pull its
      // backward cone, or the scf.for that produced it lands in this tile tree.
      if (stopValues && operand && stopValues->contains(operand))
        continue;
      if (!visitedOps.contains(operand.getDefiningOp())) {
        getOpTreeBwd(opTree, visitedOps, operand.getDefiningOp(), stopValues);
      }
    }
  }

  for (auto userOp : op->getUsers()) {
    if (!visitedOps.contains(userOp)) {
      getOpTreeBwd(opTree, visitedOps, userOp, stopValues);
    }
  }

  return;
}

void getOpTreeBwd(llvm::SetVector<Operation *> &opTree,
                  llvm::SetVector<Operation *> &visitedOps, Operation *op,
                  Block *block,
                  const llvm::SmallPtrSetImpl<mlir::Value> *stopValues) {
  if (!op) {
    return;
  }
  visitedOps.insert(op);

  if (isa<mlir::arith::ConstantOp>(op)) {
    // Do nothing
  } else {
    // An scf.for/scf.while body can use values produced outside the loop, and
    // those producers are neither an operand nor a user of the loop op itself.
    // Descend into the regions so their def-chains join the tree and get
    // sliced with the rest of it.
    if (isa<mlir::scf::ForOp, mlir::scf::WhileOp, mlir::scf::IfOp>(op)) {
      op->walk([&](Operation *innerOp) {
        if (!visitedOps.contains(innerOp)) {
          getOpTreeBwd(opTree, visitedOps, innerOp, block, stopValues);
        }
      });
    }
    for (auto operand : op->getOperands()) {
      if (stopValues && operand && stopValues->contains(operand))
        continue;
      if (!visitedOps.contains(operand.getDefiningOp())) {
        getOpTreeBwd(opTree, visitedOps, operand.getDefiningOp(), block,
                     stopValues);
      }
    }
  }

  for (auto userOp : op->getUsers()) {
    if (!visitedOps.contains(userOp)) {
      getOpTreeBwd(opTree, visitedOps, userOp, block, stopValues);
    }
  }
  if (op->getBlock() == block) {
    opTree.insert(op);
  }
  return;
}

llvm::SmallVector<Operation *>
sortOpTreeBwd(llvm::SmallVector<Operation *> &opTree) {
  auto compareOps = [](Operation *op1, Operation *op2) {
    auto *block1 = op1->getBlock();
    auto *block2 = op2->getBlock();

    if (block1 == block2) {
      return op2->isBeforeInBlock(op1);
    }

    auto *region = block1->getParent();
    assert(region == block2->getParent() &&
           "Operations are in different regions!");
    return std::distance(region->begin(), Region::iterator(block1)) >
           std::distance(region->begin(), Region::iterator(block2));
  };
  auto sortedOpTree = opTree;
  llvm::stable_sort(sortedOpTree, compareOps);
  return sortedOpTree;
}

llvm::SetVector<Operation *>
sortOpTreeBwd(llvm::SetVector<Operation *> &opTree) {
  auto compareOps = [](Operation *op1, Operation *op2) {
    auto *block1 = op1->getBlock();
    auto *block2 = op2->getBlock();

    if (block1 == block2) {
      return op2->isBeforeInBlock(op1);
    }

    auto *region = block1->getParent();
    assert(region == block2->getParent() &&
           "Operations are in different regions!");
    return std::distance(region->begin(), Region::iterator(block1)) >
           std::distance(region->begin(), Region::iterator(block2));
  };
  llvm::SmallVector<Operation *> opTreeVec;
  for (auto op : opTree) {
    opTreeVec.emplace_back(op);
  }
  llvm::stable_sort(opTreeVec, compareOps);
  llvm::SetVector<Operation *> sortedOpTree;
  for (auto op : opTreeVec) {
    sortedOpTree.insert(op);
  }
  return sortedOpTree;
}

llvm::SetVector<Operation *> sortOpTree(llvm::SetVector<Operation *> &opTree) {
  auto compareOps = [](Operation *op1, Operation *op2) {
    auto *parentOp1 = op1;
    auto *parentOp2 = op2;
    for (mlir::Block *block1 = parentOp1->getBlock(); block1 != nullptr;) {
      for (mlir::Block *block2 = parentOp2->getBlock(); block2 != nullptr;) {
        if (block1 == block2) {
          return parentOp1->isBeforeInBlock(parentOp2);
        }
        parentOp2 = block2->getParentOp();
        if (parentOp2 == nullptr) {
          break;
        }
        block2 = parentOp2->getBlock();
      }
      parentOp2 = op2; // reset for next iteration
      parentOp1 = block1->getParentOp();
      if (parentOp1 == nullptr) {
        break;
      }
      block1 = parentOp1->getBlock();
    }
    assert(0 && "Sort Op Tree Failed!");
    return false;
  };
  llvm::SmallVector<Operation *> opTreeVec;
  for (auto op : opTree) {
    opTreeVec.emplace_back(op);
  }
  llvm::stable_sort(opTreeVec, compareOps);
  llvm::SetVector<Operation *> sortedOpTree;
  for (auto op : opTreeVec) {
    sortedOpTree.insert(op);
  }
  return sortedOpTree;
}

// Only Create Loop Once If StoreOp in SCF.IF
bool inSameSCFIfBlock(llvm::SetVector<Operation *> &storeOps,
                      Operation *storeOp) {
  auto block1 = storeOp->getBlock();
  Operation *parentOp1 = block1->getParentOp();

  for (auto otherStoreOp : storeOps) {
    auto block2 = otherStoreOp->getBlock();
    Operation *parentOp2 = block2->getParentOp();
    if (parentOp1 == parentOp2 && dyn_cast<scf::IfOp>(parentOp1) &&
        dyn_cast<scf::IfOp>(parentOp2)) {
      return true;
    }
  }
  return false;
}

void checkShapeMatch(Value value) {
  Operation *defOp = value.getDefiningOp();
  if (!defOp)
    return;

  auto tensorType = mlir::dyn_cast<TensorType>(value.getType());
  if (!tensorType)
    return;

  ArrayRef<int64_t> defShape = tensorType.getShape();

  for (OpOperand &use : value.getUses()) {
    Operation *useOp = use.getOwner();

    auto useType = mlir::dyn_cast<TensorType>(use.get().getType());
    if (!useType) {
      useOp->emitError("Use is not a tensor type.");
      continue;
    }

    ArrayRef<int64_t> useShape = useType.getShape();

    if (defShape != useShape) {
      useOp->emitError("Shape mismatch between def and use:")
          << "\nDef shape: " << defShape << "\nUse shape: " << useShape;
    }
  }
}

void traverseAndCheckDefUse(Operation *op) {
  for (Value result : op->getResults()) {
    checkShapeMatch(result);
  }

  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      for (Operation &childOp : block) {
        traverseAndCheckDefUse(&childOp);
      }
    }
  }
}

void checkDefUseShapeMatch(ModuleOp &m, MLIRContext *context) {
  for (Operation &op : m.getOps()) {
    traverseAndCheckDefUse(&op);
  }
}

void getOpLine(ModuleOp &m, DenseMap<mlir::Operation *, unsigned> &op2Line) {
  unsigned line = 0;
  m.walk([&](mlir::Operation *op) { op2Line[op] = line++; });
}

int64_t getTensorSize(Type type) {
  if (auto tensorTy = dyn_cast<RankedTensorType>(type))
    return product(tensorTy.getShape());
  else
    return 1;
}

} // namespace mlir
