/**
 * Copyright 2024-2026 Enflame. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *  http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <map>
#include <string>
#include <utility>

#include "Analysis/PtrAnalysis.h"

#include "Analysis/AxisInfoEx.h"
#include "Analysis/MaskAnalysis.h"
#include "Analysis/OpFoldResultUtils.h"
#include "Conversion/TritonToGCU/Constants.h"
#include "Dialect/TritonGCU/IR/TritonGCUDialect.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"

#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#ifdef ENABLE_TRITON_DISTRIBUTED
#include "TritonDistributed/Dialect/Distributed/IR/Dialect.h"
#endif

#define DEBUG_TYPE "ptr-analysis"

namespace mlir {
namespace triton {
namespace gcu {

static llvm::DenseSet<Operation *> addedAssertOps;
static int64_t kIndentSpaceNum = 0;
const char *const kSkipDte = "skip_dte";

static void printBeforeVisit(Operation *op) {
  auto spaces = std::string(kIndentSpaceNum, ' ');
  kIndentSpaceNum += 3;

  LLVM_DEBUG({
    llvm::dbgs() << spaces << "=== visit operand of " << op->getName()
                 << " ENTER ===\n";
    llvm::dbgs() << spaces;
    op->print(llvm::dbgs(), OpPrintingFlags().printGenericOpForm());
    llvm::dbgs() << "\n";
  });
}

static void printAfterVisit(Operation *op) {
  kIndentSpaceNum -= 3;
  auto spaces = std::string(kIndentSpaceNum, ' ');

  LLVM_DEBUG({
    llvm::dbgs() << spaces << "=== visit operand of " << op->getName()
                 << " EXIT ===\n";
  });

  if (kIndentSpaceNum == 0) {
    LLVM_DEBUG(llvm::dbgs() << "\n");
  }
}

int64_t PtrState::getRank() const {
  assert(offsets.size() == sizes.size() && offsets.size() == strides.size());
  return offsets.size();
}

bool PtrState::isEmpty() const {
  return (getRank() == 0 && !source && !scalar);
}

void PtrState::addState(OpBuilder &builder, Location loc,
                        const PtrState &lhsState, const PtrState &rhsState) {
  assert(isEmpty() && lhsState.getRank() == rhsState.getRank());

  // at most one of lhs and rhs should have valid source, since otherwise we
  // will be losing information
  assert(!(lhsState.source && rhsState.source));
  this->source = lhsState.source ? lhsState.source : rhsState.source;

  if (lhsState.scalar && rhsState.scalar) {
    // Both scalars are i64 by contract, so this never routes through index.
    this->scalar =
        builder.create<arith::AddIOp>(loc, lhsState.scalar, rhsState.scalar)
            .getResult();
  } else if (lhsState.getRank() == 0) {
    this->scalar = lhsState.scalar ? lhsState.scalar : rhsState.scalar;
  }

  for (uint64_t i = 0; i < lhsState.sizes.size(); ++i) {
    auto newOffset =
        addOFRs(builder, loc, lhsState.offsets[i], rhsState.offsets[i]);
    this->offsets.push_back(newOffset);

    auto newStride =
        addOFRs(builder, loc, lhsState.strides[i], rhsState.strides[i]);
    this->strides.push_back(newStride);

    this->sizes.push_back(lhsState.sizes[i]);
  }
}

void PtrState::mulState(OpBuilder &builder, Location loc,
                        const PtrState &lhsState, const PtrState &rhsState) {
  assert(isEmpty() && lhsState.getRank() == rhsState.getRank());

  if (lhsState.scalar && rhsState.scalar) {
    LLVM_DEBUG(llvm::dbgs() << "both PtrStates are scalars\n");
    for (uint64_t i = 0; i < lhsState.sizes.size(); ++i) {
      this->offsets.push_back(
          mulOFRValue(builder, loc, lhsState.offsets[i], rhsState.scalar));
      this->strides.push_back(
          mulOFRValue(builder, loc, lhsState.strides[i], rhsState.scalar));
      this->sizes.push_back(lhsState.sizes[i]);
    }
    return;
  }

  bool rhsScalar = true;
  // neither lhs nor rhs should have source, since multiplying base pointer
  // does not make sense
  assert(!(lhsState.source && rhsState.source));
  this->source = lhsState.source ? lhsState.source : rhsState.source;

  assert((lhsState.scalar || rhsState.scalar) &&
         !(lhsState.scalar && rhsState.scalar) &&
         "currently does not support both tensors are effectively non-scalar");
  if (!rhsState.scalar && lhsState.scalar)
    rhsScalar = false;

  for (uint64_t i = 0; i < lhsState.sizes.size(); ++i) {
    OpFoldResult newOffset;
    OpFoldResult newStride;
    if (rhsScalar) {
      newOffset =
          mulOFRValue(builder, loc, lhsState.offsets[i], rhsState.scalar);
      newStride =
          mulOFRValue(builder, loc, lhsState.strides[i], rhsState.scalar);
    } else {
      newOffset =
          mulOFRValue(builder, loc, rhsState.offsets[i], lhsState.scalar);
      newStride =
          mulOFRValue(builder, loc, rhsState.strides[i], lhsState.scalar);
    }
    this->offsets.push_back(newOffset);
    this->strides.push_back(newStride);
    this->sizes.push_back(lhsState.sizes[i]);
  }
}

void PtrState::remState(OpBuilder &builder, Location loc,
                        const PtrState &lhsState, const PtrState &rhsState) {
  assert(isEmpty() && lhsState.getRank() == rhsState.getRank());
  assert(!lhsState.source && !rhsState.source);

  this->source = lhsState.source;
  for (uint64_t i = 0; i < lhsState.sizes.size(); ++i) {
    auto newOffset =
        remOFRs(builder, loc, lhsState.offsets[i], rhsState.offsets[i]);
    this->offsets.push_back(newOffset);

    this->strides.push_back(lhsState.strides[i]);
    this->sizes.push_back(lhsState.sizes[i]);
  }
}

void PtrState::divState(OpBuilder &builder, Location loc,
                        const PtrState &lhsState, const PtrState &rhsState) {
  assert(isEmpty() && lhsState.getRank() == rhsState.getRank());
  assert(!lhsState.source && !rhsState.source);

  this->source = lhsState.source;
  for (uint64_t i = 0; i < lhsState.sizes.size(); ++i) {
    auto newOffset =
        divOFRs(builder, loc, lhsState.offsets[i], rhsState.offsets[i]);
    this->offsets.push_back(newOffset);

    this->strides.push_back(lhsState.strides[i]);
    this->sizes.push_back(lhsState.sizes[i]);
  }
}

void PtrState::setState(OpBuilder &builder, Location loc,
                        const PtrState &srcState) {
  if (srcState.source)
    this->source = srcState.source;
  if (srcState.scalar)
    this->scalar = srcState.scalar;
  for (uint64_t i = 0; i < srcState.sizes.size(); ++i) {
    this->offsets.push_back(srcState.offsets[i]);
    this->strides.push_back(srcState.strides[i]);
    this->sizes.push_back(srcState.sizes[i]);
  }
}

bool isZeroStride(OpBuilder &builder, Location loc, const OpFoldResult ofr) {
  if (auto attr = getIntAttr(ofr)) {
    return attr.value() == 0;
  }

  // Assume stride can not be changed, if it is an argument of ForOp and it is
  // value is 0, then take it as zero stride.
  auto value = getValue(builder, loc, ofr);
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (auto forOp = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp())) {
      auto argIndex = arg.getArgNumber() - forOp.getNumInductionVars();
      assert(argIndex < forOp.getInitArgs().size());

      auto initArg = forOp.getInitArgs()[argIndex];
      // The init arg can be a block argument (e.g. a kernel argument), which
      // has no defining op; treat that as a non-constant stride.
      if (auto constOp = dyn_cast_or_null<arith::ConstantIndexOp>(
              initArg.getDefiningOp())) {
        return constOp.value() == 0;
      }
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(arg.getOwner()->getParentOp())) {
      auto idx = arg.getArgNumber();
      if (idx < whileOp.getInits().size()) {
        auto initArg = whileOp.getInits()[idx];
        if (auto constOp = dyn_cast_or_null<arith::ConstantIndexOp>(
                initArg.getDefiningOp())) {
          return constOp.value() == 0;
        }
      }
    }
  }

  return false;
}

PtrInfo PtrState::getPtrInfo(OpBuilder &builder, Location loc,
                             const MaskState &mstate,
                             bool foldMaskStartIntoBase,
                             bool exposeMaskStartOffset) {
  PtrInfo ptrInfo;

  assert(isa<triton::PointerType>(this->source.getType()));
  auto elemType =
      cast<triton::PointerType>(this->source.getType()).getPointeeType();
  auto bpe = elemType.getIntOrFloatBitWidth() / 8;

  auto offsets = getValues(builder, loc, this->offsets);
  auto strides = getValues(builder, loc, this->strides);
  auto sizes = getValues(builder, loc, this->sizes);

  auto rank = getRank();
  auto zero = builder.create<arith::ConstantIndexOp>(loc, 0);
  auto one = builder.create<arith::ConstantIndexOp>(loc, 1);

  // The mask's within-tile start (mstate.starts) may be non-zero for a `>=`
  // mask (the valid region begins at starts[d] within the tile). When
  // foldMaskStartIntoBase is set (loads) each start is folded into the base
  // pointer as starts[d] * strides[d] * bpe so the DMA reads the valid memory
  // block. When exposeMaskStartOffset is set (stores, and DMA loads whose
  // mask carries a non-zero start) the start is ALSO exposed via `offsets` so
  // the DMA lowering can place the data at the right tile / memory position.
  auto foldMaskStartsIntoBase = [&](Value base) -> Value {
    if (!foldMaskStartIntoBase || mstate.starts.empty())
      return base;
    auto bpeVal = builder.create<arith::ConstantIntOp>(loc, bpe, /*width=*/64);
    for (int64_t d = 0; d < static_cast<int64_t>(mstate.starts.size()); ++d) {
      if (auto attr = getIntAttr(mstate.starts[d]))
        if (attr.value() == 0)
          continue;
      auto startI64 = castOffsetToI64(builder, loc,
                                      getValue(builder, loc, mstate.starts[d]));
      auto strideI64 = castOffsetToI64(
          builder, loc, getValue(builder, loc, this->strides[d]));
      auto elems = builder.create<arith::MulIOp>(loc, startI64, strideI64);
      base = builder.create<arith::AddIOp>(
          loc, base, builder.create<arith::MulIOp>(loc, elems, bpeVal));
    }
    return base;
  };

  // Per-dimension within-tile mask start (the tile coordinate at which the
  // valid region begins). Only exposed when exposeMaskStartOffset is set
  // (stores / DMA masked loads); the DMA lowering consumes it as the per-warp
  // source slice offset (store) or the result-tile write offset (load).
  auto getMaskStart = [&](int64_t i) -> Value {
    if (exposeMaskStartOffset &&
        i < static_cast<int64_t>(mstate.starts.size())) {
      auto startValue = getValue(builder, loc, mstate.starts[i]);
      if (!startValue.getType().isIndex())
        startValue = builder.create<arith::IndexCastOp>(
            loc, builder.getIndexType(), startValue);
      return startValue;
    }
    return zero.getResult();
  };

  auto getDimOffset = [&](int64_t i) -> Value {
    return exposeMaskStartOffset ? getMaskStart(i) : zero.getResult();
  };

  auto addr = builder.create<triton::PtrToIntOp>(loc, builder.getI64Type(),
                                                 this->source);
  Value base = builder.create<arith::AddIOp>(
      loc, addr,
      builder.create<arith::MulIOp>(
          loc, builder.create<arith::ConstantIntOp>(loc, bpe, /*width=*/64),
          castOffsetToI64(builder, loc, offsets[0])));
  if (rank == 1) {
    base = foldMaskStartsIntoBase(base);
    ptrInfo.base = builder.create<IntToPtrOp>(
        loc, PtrType::get(builder.getContext(), elemType), base);
    ptrInfo.shape.push_back(builder.create<arith::IndexCastOp>(
        loc, builder.getIndexType(),
        (mstate.isEmpty() ? sizes[0]
                          : getValues(builder, loc, mstate.dims)[0])));
    ptrInfo.offsets.push_back(getDimOffset(0));
    if (!isZeroStride(builder, loc, this->strides[0])) {
      ptrInfo.strides.push_back(builder.create<arith::IndexCastOp>(
          loc, builder.getIndexType(), strides[0]));
    } else {
      ptrInfo.strides.push_back(one);
      ptrInfo.broadcastDims.insert(0);
    }
  } else if (rank >= 2 && rank <= 4) {
    for (int i = 1; i < rank; ++i) {
      base = builder.create<arith::AddIOp>(
          loc, base,
          builder.create<arith::MulIOp>(
              loc, builder.create<arith::ConstantIntOp>(loc, bpe, /*width=*/64),
              castOffsetToI64(builder, loc, offsets[i])));
    }
    base = foldMaskStartsIntoBase(base);
    ptrInfo.base = builder.create<IntToPtrOp>(
        loc, PtrType::get(builder.getContext(), elemType), base);
    for (int i = rank - 1; i >= 0; --i) {
      // Insert at the front so offsets align with shape/strides (both built
      // with insert(begin, ...)): offset[d], stride[d], shape[d] share the
      // same dimension d.
      ptrInfo.offsets.insert(ptrInfo.offsets.begin(), getDimOffset(i));

      auto shapeBegin = ptrInfo.shape.begin();
      if (!mstate.isEmpty()) {
        ptrInfo.shape.insert(shapeBegin,
                             builder.create<arith::IndexCastOp>(
                                 loc, builder.getIndexType(),
                                 getValues(builder, loc, mstate.dims)[i]));
      } else {
        ptrInfo.shape.insert(shapeBegin,
                             builder.create<arith::IndexCastOp>(
                                 loc, builder.getIndexType(), sizes[i]));
      }

      auto strideBegin = ptrInfo.strides.begin();
      if (!isZeroStride(builder, loc, this->strides[i])) {
        ptrInfo.strides.insert(strideBegin,
                               builder.create<arith::IndexCastOp>(
                                   loc, builder.getIndexType(), strides[i]));
      } else {
        ptrInfo.broadcastDims.insert(i);
        ptrInfo.strides.insert(strideBegin, zero);
      }
    }
  } else {
    // not support
    assert(false && "not support rank >= 5");
  }
  return ptrInfo;
}

bool PtrAnalysis::visitOperand(
    PatternRewriter &rewriter, Location loc, Value operand, PtrState &state,
    llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  LLVM_DEBUG(llvm::dbgs() << std::string(kIndentSpaceNum, ' ')
                          << "enter visitOperand" << operand << "\n");
  if (knownPtrs.find(operand) != knownPtrs.end()) {
    state = knownPtrs.lookup(operand);
    LLVM_DEBUG(llvm::dbgs() << std::string(kIndentSpaceNum, ' ')
                            << "operand is a known ptr " << operand << "\n");
    return true;
  }
  if (isa<IntegerType>(operand.getType())) {
    state.scalar = castScalarToI64(rewriter, loc, operand);
    LLVM_DEBUG(llvm::dbgs() << std::string(kIndentSpaceNum, ' ')
                            << "operand is an integer " << operand << "\n");
    return true;
  }

  if (auto arg = dyn_cast<BlockArgument>(operand)) {
    LLVM_DEBUG(llvm::dbgs() << std::string(kIndentSpaceNum, ' ')
                            << "operand is block argument " << arg << "\n");
    visitBlockArgument(rewriter, loc, arg, state, knownPtrs);
    return true;
  }
  // Supported ops
  if (auto op = operand.getDefiningOp<arith::ConstantOp>()) {
    printBeforeVisit(op);
    visitOperandConstSplat(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<arith::AddIOp>()) {
    printBeforeVisit(op);
    visitOperandAdd(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<arith::MulIOp>()) {
    printBeforeVisit(op);
    visitOperandMul(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<arith::RemSIOp>()) {
    printBeforeVisit(op);
    visitOperandRem(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<arith::DivSIOp>()) {
    printBeforeVisit(op);
    visitOperandDiv(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<arith::SelectOp>()) {
    printBeforeVisit(op);
    visitOperandSelect(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<arith::ExtSIOp>()) {
    printBeforeVisit(op);
    visitOperandExtsi(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<arith::ExtUIOp>()) {
    printBeforeVisit(op);
    visitOperandExtui(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<triton::MakeRangeOp>()) {
    printBeforeVisit(op);
    visitOperandMakeRange(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<triton::BroadcastOp>()) {
    printBeforeVisit(op);
    visitOperandBroadcast(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<triton::SplatOp>()) {
    printBeforeVisit(op);
    visitOperandSplat(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<triton::ExpandDimsOp>()) {
    printBeforeVisit(op);
    visitOperandExpandDims(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<triton::AddPtrOp>()) {
    printBeforeVisit(op);
    visitOperandAddptr(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<triton::BitcastOp>()) {
    printBeforeVisit(op);
    visitOperandBitcast(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<triton::TransOp>()) {
    printBeforeVisit(op);
    visitOperandTrans(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<triton::DotOp>()) {
    printBeforeVisit(op);
    visitOperandDot(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<triton::ReduceOp>()) {
    printBeforeVisit(op);
    visitOperandReduce(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<triton::LoadOp>()) {
    printBeforeVisit(op);
    visitOperandLoad(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else if (auto op = operand.getDefiningOp<triton::gcu::MemDescToPtrOp>()) {
    printBeforeVisit(op);
    visitOperandMemDescToPtr(rewriter, loc, op, state, knownPtrs);
    printAfterVisit(op);
  } else {
    operand.dump();
    return false;
  }
  return true;
}

void PtrAnalysis::visitBlockArgument(
    PatternRewriter &rewriter, Location loc, BlockArgument blockArg,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  assert(state.isEmpty());

  // A scalar pointer carried by a loop is a valid opaque base: the DMA access
  // is materialised inside the loop body, where the block argument already
  // holds this iteration's pointer.  Pointer tiles (tensors) must be folded
  // by rewriteForOp/rewriteWhileOp before reaching this point.
  assert((!isa<scf::ForOp, scf::WhileOp>(blockArg.getOwner()->getParentOp()) ||
          isa<triton::PointerType>(blockArg.getType())) &&
         "unexpected pointer tile as a loop block argument");

  // Resolve redundant block arguments (single-predecessor blocks) to their
  // incoming values. This prevents dangling Value references when Region
  // Simplification later erases these block arguments via
  // dropRedundantArguments.
  Value source = blockArg;
  llvm::SmallPtrSet<Value, 4> visited;
  while (auto arg = dyn_cast<BlockArgument>(source)) {
    if (!visited.insert(source).second)
      break;
    Block *block = arg.getOwner();
    Block *pred = block->getSinglePredecessor();
    if (!pred)
      break;
    auto *terminator = pred->getTerminator();
    unsigned argNum = arg.getArgNumber();
    if (auto condBr = dyn_cast<cf::CondBranchOp>(terminator)) {
      auto operands = (condBr.getTrueDest() == block)
                          ? condBr.getTrueDestOperands()
                          : condBr.getFalseDestOperands();
      if (argNum >= operands.size())
        break;
      source = operands[argNum];
    } else if (auto br = dyn_cast<cf::BranchOp>(terminator)) {
      auto operands = br.getDestOperands();
      if (argNum >= operands.size())
        break;
      source = operands[argNum];
    } else {
      break;
    }
  }
  state.source = source;
}

void PtrAnalysis::visitOperandConstSplat(
    PatternRewriter &rewriter, Location loc, arith::ConstantOp op,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  assert(state.isEmpty());

  // this condition is to handle cases where tt.broadcast and tt.splat are
  // folded
  auto attr = cast<DenseElementsAttr>(op.getValue());
  assert(attr.isSplat() && isa<IntegerType>(attr.getElementType()));
  auto values = attr.getValues<IntegerAttr>();
  auto value = values[0].getValue();
  auto constOp = rewriter.create<arith::ConstantOp>(
      loc, rewriter.getI64IntegerAttr(value.getSExtValue()));

  state.scalar = constOp;

  auto resultType = cast<ShapedType>(op.getResult().getType());
  for (uint64_t i = 0; i < resultType.getShape().size(); ++i) {
    if (i == 0) {
      state.offsets.push_back(constOp.getResult());
    } else {
      state.offsets.push_back(rewriter.getIndexAttr(0));
    }

    state.sizes.push_back(rewriter.getIndexAttr(resultType.getShape()[i]));
    state.strides.push_back(rewriter.getIndexAttr(0));
  }
}

void PtrAnalysis::visitOperandAdd(
    PatternRewriter &rewriter, Location loc, arith::AddIOp addOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  PtrState lhsState;
  visitOperand(rewriter, loc, addOp.getLhs(), lhsState, knownPtrs);

  PtrState rhsState;
  visitOperand(rewriter, loc, addOp.getRhs(), rhsState, knownPtrs);

  state.addState(rewriter, loc, lhsState, rhsState);
}

void PtrAnalysis::visitOperandMul(
    PatternRewriter &rewriter, Location loc, arith::MulIOp mulOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  PtrState lhsState;
  visitOperand(rewriter, loc, mulOp.getLhs(), lhsState, knownPtrs);

  PtrState rhsState;
  visitOperand(rewriter, loc, mulOp.getRhs(), rhsState, knownPtrs);

  state.mulState(rewriter, loc, lhsState, rhsState);
}

void PtrAnalysis::visitOperandRem(
    PatternRewriter &rewriter, Location loc, arith::RemSIOp remOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  PtrState lhsState;
  visitOperand(rewriter, loc, remOp.getLhs(), lhsState, knownPtrs);

  PtrState rhsState;
  visitOperand(rewriter, loc, remOp.getRhs(), rhsState, knownPtrs);

  state.remState(rewriter, loc, lhsState, rhsState);
}

void PtrAnalysis::visitOperandDiv(
    PatternRewriter &rewriter, Location loc, arith::DivSIOp divOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  PtrState lhsState;
  visitOperand(rewriter, loc, divOp.getLhs(), lhsState, knownPtrs);

  PtrState rhsState;
  visitOperand(rewriter, loc, divOp.getRhs(), rhsState, knownPtrs);

  state.divState(rewriter, loc, lhsState, rhsState);
}

void PtrAnalysis::visitOperandSelect(
    PatternRewriter &rewriter, Location loc, arith::SelectOp selectOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  assert(state.isEmpty());

  PtrState trueState;
  visitOperand(rewriter, loc, selectOp.getTrueValue(), trueState, knownPtrs);

  PtrState falseState;
  visitOperand(rewriter, loc, selectOp.getFalseValue(), falseState, knownPtrs);

  // now selectop is bypass, the state is unuse; In the future, we will analyze
  // it under certain constraints.
  state.setState(rewriter, loc, trueState);
}

void PtrAnalysis::visitOperandMakeRange(
    PatternRewriter &rewriter, Location loc, triton::MakeRangeOp rangeOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  assert(state.isEmpty());

  auto shape = cast<ShapedType>(rangeOp.getType()).getShape();

  auto start = rangeOp.getStart();
  auto end = rangeOp.getEnd();
  auto stride = (end - start + shape[0] - 1) / shape[0];

  state.offsets.push_back(rewriter.getIndexAttr(start));
  state.sizes.push_back(rewriter.getIndexAttr(shape[0]));
  state.strides.push_back(rewriter.getIndexAttr(stride));
}

void PtrAnalysis::visitOperandExpandDims(
    PatternRewriter &rewriter, Location loc, triton::ExpandDimsOp expandDimsOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  assert(state.isEmpty());

  visitOperand(rewriter, loc, expandDimsOp.getSrc(), state, knownPtrs);

  auto axis = expandDimsOp.getAxis();

  assert(
      cast<ShapedType>(expandDimsOp.getResult().getType()).getShape()[axis] ==
          1 &&
      "expect changed dimension to be 1 in expand_dims");

  // insert dimension info
  state.offsets.insert(state.offsets.begin() + axis, rewriter.getIndexAttr(0));
  state.sizes.insert(state.sizes.begin() + axis, rewriter.getIndexAttr(1));
  state.strides.insert(state.strides.begin() + axis, rewriter.getIndexAttr(0));
}

void PtrAnalysis::visitOperandBroadcast(
    PatternRewriter &rewriter, Location loc, triton::BroadcastOp broadcastOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  assert(state.isEmpty());

  auto src = broadcastOp.getSrc();
  auto dst = broadcastOp.getResult();
  assert(isa<ShapedType>(src.getType()) &&
         "input to tt.broadcast should be a tensor");

  auto srcShape = cast<ShapedType>(src.getType()).getShape();
  auto dstShape = cast<ShapedType>(dst.getType()).getShape();
  assert(srcShape.size() == dstShape.size() &&
         "rank of source and destination should match");

  visitOperand(rewriter, loc, src, state, knownPtrs);

  for (uint64_t i = 0; i < srcShape.size(); ++i) {
    if (srcShape[i] == dstShape[i])
      continue;
    else if (srcShape[i] < dstShape[i])
      state.sizes[i] = rewriter.getIndexAttr(dstShape[i]);
    else
      llvm_unreachable("unexpected dimensions used in broadcast");
  }
}

void PtrAnalysis::visitOperandSplat(
    PatternRewriter &rewriter, Location loc, triton::SplatOp splatOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  assert(state.isEmpty());

  auto src = splatOp.getSrc();
  auto dst = splatOp.getResult();
  auto dstShape = cast<ShapedType>(dst.getType()).getShape();

  visitOperand(rewriter, loc, src, state, knownPtrs);

  if (isa<IntegerType>(src.getType()) ||
      isa<triton::PointerType>(src.getType())) {
    for (auto s : dstShape) {
      state.offsets.push_back(rewriter.getIndexAttr(0));
      state.sizes.push_back(rewriter.getIndexAttr(s));
      state.strides.push_back(rewriter.getIndexAttr(0));
    }
  } else {
    llvm_unreachable("unexpected src type used in splat");
  }

  // If we splat a integer value, scalar should become the offset of the outer
  // most dimension
  if (state.scalar) {
    state.offsets[0] = state.scalar;
  }
}

void PtrAnalysis::visitOperandAddptr(
    PatternRewriter &rewriter, Location loc, triton::AddPtrOp addptrOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  assert(state.isEmpty());

  PtrState ptrState;
  visitOperand(rewriter, loc, addptrOp.getPtr(), ptrState, knownPtrs);

  PtrState offsetState;
  visitOperand(rewriter, loc, addptrOp.getOffset(), offsetState, knownPtrs);

  assert(ptrState.source && "ptr field should provide source / base pointer");
  assert(ptrState.getRank() == offsetState.getRank() &&
         "ptr and offset field should have the same rank");

  state.addState(rewriter, loc, ptrState, offsetState);
}

void PtrAnalysis::visitOperandBitcast(
    PatternRewriter &rewriter, Location loc, triton::BitcastOp bitcastOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  assert(state.isEmpty());
  auto src = bitcastOp.getSrc();
  auto dst = bitcastOp.getResult();
  if ((!state.source) && isa<triton::PointerType>(src.getType())) {
    assert(isa<triton::PointerType>(dst.getType()) &&
           "input is pointer output should also a pointer");
    PtrState srcState;
    visitOperand(rewriter, loc, src, srcState, knownPtrs);
    for (uint64_t i = 0; i < srcState.sizes.size(); ++i) {
      state.offsets.push_back(srcState.offsets[i]);
      state.sizes.push_back(srcState.sizes[i]);
      state.strides.push_back(srcState.strides[i]);
    }
    state.scalar = srcState.scalar;

    auto newBitcastOp =
        rewriter.create<triton::BitcastOp>(loc, dst.getType(), srcState.source);
    state.source = newBitcastOp.getResult();
    return;
  }
  assert(isa<ShapedType>(src.getType()) &&
         "input to tt.bitcast should be a tensor");

  PtrState srcState;
  visitOperand(rewriter, loc, src, srcState, knownPtrs);

  auto dstElemType = cast<ShapedType>(dst.getType()).getElementType();
  assert(isa<triton::PointerType>(
      cast<ShapedType>(src.getType()).getElementType()));

  for (uint64_t i = 0; i < srcState.sizes.size(); ++i) {
    state.offsets.push_back(srcState.offsets[i]);
    state.sizes.push_back(srcState.sizes[i]);
    state.strides.push_back(srcState.strides[i]);
  }
  state.scalar = srcState.scalar;

  auto newBitcastOp =
      rewriter.create<triton::BitcastOp>(loc, dstElemType, srcState.source);
  state.source = newBitcastOp.getResult();
}

void PtrAnalysis::visitOperandTrans(
    PatternRewriter &rewriter, Location loc, triton::TransOp transOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  assert(state.isEmpty());
  auto src = transOp.getSrc();

  PtrState srcState;
  visitOperand(rewriter, loc, src, srcState, knownPtrs);
  llvm::ArrayRef<int32_t> transOrder = transOp.getOrder();

  for (uint64_t i = 0; i < transOrder.size(); ++i) {
    state.offsets.push_back(srcState.offsets[transOrder[i]]);
    state.sizes.push_back(srcState.sizes[transOrder[i]]);
    state.strides.push_back(srcState.strides[transOrder[i]]);
  }
  state.scalar = srcState.scalar;
  state.source = srcState.source;
}

void PtrAnalysis::visitOperandDot(
    PatternRewriter &rewriter, Location loc, triton::DotOp dotOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  auto src = dotOp.getC();

  PtrState srcState;
  visitOperand(rewriter, loc, src, srcState, knownPtrs);

  state.setState(rewriter, loc, srcState);
}

void PtrAnalysis::visitOperandReduce(
    PatternRewriter &rewriter, Location loc, triton::ReduceOp reduceOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  assert(state.isEmpty());
  auto src = reduceOp.getSrcs()[0];
  auto axis = reduceOp.getAxis();

  PtrState srcState;
  visitOperand(rewriter, loc, src, srcState, knownPtrs);

  state.scalar = srcState.scalar;
  state.source = srcState.source;
  for (uint32_t i = 0; i < srcState.offsets.size(); ++i) {
    if (i != axis) {
      state.offsets.push_back(srcState.offsets[i]);
      state.sizes.push_back(srcState.sizes[i]);
      state.strides.push_back(srcState.strides[i]);
    }
  }
}

void PtrAnalysis::visitOperandLoad(
    PatternRewriter &rewriter, Location loc, triton::LoadOp loadOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {

  auto src = loadOp.getPtr();
  PtrState srcState;
  visitOperand(rewriter, loc, src, srcState, knownPtrs);

  state.setState(rewriter, loc, srcState);
}

void PtrAnalysis::visitOperandExtsi(
    PatternRewriter &rewriter, Location loc, arith::ExtSIOp extsiOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  assert(state.isEmpty());
  auto src = extsiOp.getIn();

  PtrState srcState;
  visitOperand(rewriter, loc, src, srcState, knownPtrs);

  state.setState(rewriter, loc, srcState);
}

void PtrAnalysis::visitOperandExtui(
    PatternRewriter &rewriter, Location loc, arith::ExtUIOp extuiOp,
    PtrState &state, llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  assert(state.isEmpty());
  auto src = extuiOp.getIn();

  PtrState srcState;
  visitOperand(rewriter, loc, src, srcState, knownPtrs);

  state.setState(rewriter, loc, srcState);
}

void PtrAnalysis::visitOperandMemDescToPtr(
    PatternRewriter &rewriter, Location loc,
    triton::gcu::MemDescToPtrOp memdescToPtrOp, PtrState &state,
    llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  assert(state.isEmpty());
  state.source = memdescToPtrOp.getResult();
}

bool isPtrFromLoad(Value v, llvm::DenseMap<Value, bool> &valueFromLoads);
bool isMaskCandidate(Value v, llvm::DenseMap<Value, bool> &valueToCandiates);

static bool canAnalyzePtrValue(Value value, llvm::DenseSet<Value> &visited) {
  if (!visited.insert(value).second)
    return true;
  if (isa<IntegerType>(value.getType()) || isa<BlockArgument>(value))
    return true;

  Operation *op = value.getDefiningOp();
  if (!op)
    return false;

  return TypeSwitch<Operation *, bool>(op)
      .Case<arith::ConstantOp, triton::MakeRangeOp,
            triton::gcu::MemDescToPtrOp>([](auto) { return true; })
      .Case<arith::AddIOp, arith::MulIOp, arith::RemSIOp, arith::DivSIOp>(
          [&](auto binaryOp) {
            return canAnalyzePtrValue(binaryOp.getLhs(), visited) &&
                   canAnalyzePtrValue(binaryOp.getRhs(), visited);
          })
      .Case<arith::SelectOp>([&](auto selectOp) {
        return canAnalyzePtrValue(selectOp.getTrueValue(), visited) &&
               canAnalyzePtrValue(selectOp.getFalseValue(), visited);
      })
      .Case<arith::ExtSIOp, arith::ExtUIOp>([&](auto extOp) {
        return canAnalyzePtrValue(extOp.getIn(), visited);
      })
      .Case<triton::BroadcastOp, triton::SplatOp, triton::ExpandDimsOp,
            triton::BitcastOp, triton::TransOp>([&](auto unaryOp) {
        return canAnalyzePtrValue(unaryOp.getSrc(), visited);
      })
      .Case<triton::AddPtrOp>([&](auto addPtrOp) {
        return canAnalyzePtrValue(addPtrOp.getPtr(), visited) &&
               canAnalyzePtrValue(addPtrOp.getOffset(), visited);
      })
      .Case<triton::DotOp>(
          [&](auto dotOp) { return canAnalyzePtrValue(dotOp.getC(), visited); })
      .Case<triton::ReduceOp>([&](auto reduceOp) {
        return !reduceOp.getSrcs().empty() &&
               canAnalyzePtrValue(reduceOp.getSrcs()[0], visited);
      })
      .Case<triton::LoadOp>([&](auto loadOp) {
        return canAnalyzePtrValue(loadOp.getPtr(), visited);
      })
      .Default([](Operation *) { return false; });
}

static bool canAnalyzePtrValue(Value value) {
  llvm::DenseSet<Value> visited;
  return canAnalyzePtrValue(value, visited);
}

// Push a mask range bound (per-dimension start or end) as a new loop/condition
// operand, so the mask's valid range can be carried across scf::ForOp /
// scf::WhileOp boundaries.
static Value pushMaskBoundOperand(PatternRewriter &rewriter, Location loc,
                                  OpFoldResult bound) {
  if (auto sIntAttr = getIntAttr(bound)) {
    auto constOp = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getIndexAttr(sIntAttr.value()));
    return constOp.getResult();
  }
  return rewriter
      .create<arith::IndexCastOp>(loc, rewriter.getIndexType(),
                                  cast<Value>(bound))
      .getResult();
}

static Value pushPtrOperand(PatternRewriter &rewriter, Location loc,
                            OpFoldResult ofr) {
  if (auto intAttr = getIntAttr(ofr))
    return rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI64IntegerAttr(intAttr.value()));
  return castScalarToI64(rewriter, loc, cast<Value>(ofr));
}

void PtrAnalysis::rewriteYieldOp(
    PatternRewriter &rewriter, scf::YieldOp op, ArrayRef<int> ptrSlotIndices,
    llvm::SmallDenseMap<Value, PtrState> &knownPtrs,
    llvm::SmallDenseMap<Value, MaskState> &knownMasks) {
  // any inserted instruction should be before this yield
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(op);

  auto adaptor = scf::YieldOp::Adaptor(op);
  llvm::SmallVector<PtrState> yieldArgState;
  llvm::SmallVector<MaskState> yieldArgMaskState;
  llvm::SmallVector<Value> operands(adaptor.getOperands());

  LLVM_DEBUG(llvm::dbgs() << "ptr rewriteYieldOp start: \n");
  auto loc = op.getLoc();
  // For each of the init arg that we added additional Values in for loop, we
  // need to add corresponding Values as yield operands. The loop below gathers
  // PtrState for those values.
  for (int i : ptrSlotIndices) {
    assert(i >= 0 && static_cast<size_t>(i) < operands.size());
    Value v = operands[i];
    PtrState state;
    bool analyzed = visitOperand(rewriter, loc, v, state, knownPtrs);
    assert(analyzed && "validated PtrState loop slot must remain analyzable");
    if (!analyzed)
      return;
    yieldArgState.push_back(state);
    LLVM_DEBUG(llvm::dbgs()
               << "ptr yieldArgState size:" << yieldArgState.size() << "\n");
  }

  // mask info process
  for (auto [i, v] : llvm::enumerate(operands)) {
    auto tType = dyn_cast<TensorType>(v.getType());
    if (tType && ((tType.getElementType().isIntOrIndex() &&
                   !tType.getElementType().isInteger(1)))) {
      llvm::DenseMap<Value, bool> valueToCandiates;
      if (isMaskCandidate(v, valueToCandiates)) {
        MaskState state;
        gcu::MaskAnalysis::parse(rewriter, loc, v, state, knownMasks);
        yieldArgMaskState.push_back(state);
        LLVM_DEBUG(llvm::dbgs() << "ptr yieldArgMaskState size:"
                                << yieldArgMaskState.size() << "\n");
      }
    }
    (void)i;
  }

  // For each of the PtrState recorded in the last step, extract value
  // that correspond to offset and stride for each dimension and append
  // them to yield operands.
  LLVM_DEBUG(llvm::dbgs() << "operands size:" << operands.size() << "\n");

  for (auto state : yieldArgState) {
    if (state.scalar) {
      operands.push_back(state.scalar);
    }
    for (auto s : state.offsets) {
      // offsets can be IntAttr zeroes, since reinterpret_cast collapses them
      // for the input memref, and the for loop may not update offsets other
      // than offsets[0]. Create constants Values for those zeroes.
      operands.push_back(pushPtrOperand(rewriter, loc, s));
    }

    for (auto s : state.strides) {
      assert(!getIntAttr(s) &&
             "PtrState strides for yield within for loop not expected to be "
             "attribute.");
      operands.push_back(pushPtrOperand(rewriter, loc, s));
    }
  }
  LLVM_DEBUG(llvm::dbgs() << "after ptr operands size:" << operands.size()
                          << "\n");
  // mask info process
  for (auto state : yieldArgMaskState) {
    for (auto s : state.starts)
      operands.push_back(pushMaskBoundOperand(rewriter, loc, s));
    for (auto s : state.ends)
      operands.push_back(pushMaskBoundOperand(rewriter, loc, s));
  }
  LLVM_DEBUG(llvm::dbgs() << "after mask operands size:" << operands.size()
                          << "\n");
  // Yield is a terminator op that must be at the end of the function
  rewriter.setInsertionPointAfter(op);
  rewriter.replaceOpWithNewOp<scf::YieldOp>(op, operands);
  assert(op->getNumResults() == 0);
}

bool PtrAnalysis::byPassForOp(PatternRewriter &rewriter, scf::ForOp op,
                              const SmallVector<Operation *, 8> &candidateOps) {
  bool bypass = true;
  op.walk<WalkOrder::PreOrder>([&](mlir::Operation *_op) {
    bypass = mlir::TypeSwitch<mlir::Operation *, bool>(_op)
                 .Case<triton::LoadOp, triton::StoreOp>([&](auto loadstoreOp) {
                   auto iter =
                       std::find(candidateOps.begin(), candidateOps.end(),
                                 loadstoreOp.getOperation());
                   return iter == candidateOps.end();
                 })
                 .Default([&](auto op) { return true; });
    return !bypass ? WalkResult::interrupt() : WalkResult::advance();
  });

  return bypass;
}

LogicalResult PtrAnalysis::rewriteForOp(
    PatternRewriter &rewriter, scf::ForOp op,
    SmallDenseMap<Value, PtrState> &knownPtrs,
    SmallDenseMap<Value, MaskState> &knownMasks,
    SmallVector<Operation *, 8> &candidateOps,
    SmallDenseMap<Operation *, SmallVector<int32_t>> &candidateHints) {
  llvm::SmallVector<Value> newInitArgs;
  llvm::SmallVector<std::pair<int, PtrState>> initArgIndexState;
  llvm::SmallVector<std::pair<int, MaskState>> initmaskIndexState;

  LLVM_DEBUG(llvm::dbgs() << "rewriteForOp: \n");
  auto loc = op.getLoc();
  // Create a new list of init args
  for (auto [i, arg] : llvm::enumerate(op.getInitArgs())) {
    newInitArgs.push_back(arg);
    // Only parse those args whose type is ptr or int tensor, since they will
    // be possible of operands of triton::AddPtrOp
    LLVM_DEBUG(llvm::dbgs() << "i: " << i << "\n");
    auto tType = dyn_cast<TensorType>(arg.getType());
    if (tType && ((tType.getElementType().isIntOrIndex() &&
                   !tType.getElementType().isInteger(1)) ||
                  isa<triton::PointerType>(tType.getElementType()))) {
      llvm::DenseMap<Value, bool> valueFromLoads;
      Value yieldValue = op.getYieldedValues()[i];
      if (!isPtrFromLoad(op.getRegionIterArg(i), valueFromLoads) &&
          canAnalyzePtrValue(arg) && canAnalyzePtrValue(yieldValue)) {
        PtrState state;
        if (!visitOperand(rewriter, loc, arg, state, knownPtrs))
          continue;
        // Record the PtrState for later processing
        initArgIndexState.push_back(std::make_pair(i, state));
        LLVM_DEBUG(llvm::dbgs() << "ptr initArgIndexState size:"
                                << initArgIndexState.size() << "\n");
      }
    }
  }
  // mask info process
  for (auto [i, arg] : llvm::enumerate(op.getInitArgs())) {
    auto tType = dyn_cast<TensorType>(arg.getType());
    if (tType && ((tType.getElementType().isIntOrIndex() &&
                   !tType.getElementType().isInteger(1)))) {
      llvm::DenseMap<Value, bool> valueToCandiates;
      if (isMaskCandidate(op.getRegionIterArg(i), valueToCandiates)) {
        MaskState state;
        gcu::MaskAnalysis::parse(rewriter, loc, arg, state, knownMasks);
        initmaskIndexState.push_back(std::make_pair(i, state));
        LLVM_DEBUG(llvm::dbgs() << "ptr initmaskIndexState size:"
                                << initmaskIndexState.size() << "\n");
      }
    }
  }

  if (initmaskIndexState.size() == 0 && initArgIndexState.size() == 0)
    return failure();

  // Set insertion point to be before the for loop for new variables passed
  // into the new loop.
  auto origIp = rewriter.saveInsertionPoint();
  rewriter.setInsertionPoint(op);

  LLVM_DEBUG(llvm::dbgs() << "newInitArgs size:" << newInitArgs.size() << "\n");
  // For each of the PtrState recorded in the last step, insert new
  // instructions to describe offset and stride for each dimension and append
  // them to init args
  for (auto [i, state] : initArgIndexState) {
    // For each dimension, if the corresponding offset and stride is an
    // integer attribute, create a constant value and append them at the end
    // of init arg list.
    (void)i;
    if (state.scalar) {
      newInitArgs.push_back(state.scalar);
    }
    for (auto [j, s] : llvm::enumerate(state.offsets)) {
      newInitArgs.push_back(pushPtrOperand(rewriter, loc, s));
      state.offsets[j] = newInitArgs.back();
    }

    for (auto [j, s] : llvm::enumerate(state.strides)) {
      newInitArgs.push_back(pushPtrOperand(rewriter, loc, s));
      state.strides[j] = newInitArgs.back();
    }
  }
  LLVM_DEBUG(llvm::dbgs() << "after ptr newInitArgs size:" << newInitArgs.size()
                          << "\n");
  // mask info process
  for (auto [i, state] : initmaskIndexState) {
    (void)i;
    for (auto &s : state.starts)
      newInitArgs.push_back(pushMaskBoundOperand(rewriter, loc, s));
    for (auto &s : state.ends)
      newInitArgs.push_back(pushMaskBoundOperand(rewriter, loc, s));
  }
  LLVM_DEBUG(llvm::dbgs() << "after mask newInitArgs size:"
                          << newInitArgs.size() << "\n");

  rewriter.restoreInsertionPoint(origIp);

  // Create a new scf::ForOp that uses updated init args and same loop body
  auto newOp = rewriter.create<scf::ForOp>(
      loc, op.getLowerBound(), op.getUpperBound(), op.getStep(), newInitArgs,
      [&](OpBuilder &builder, Location loc, Value iv, ValueRange args) {
        IRMapping mapping;
        mapping.map(op.getInductionVar(), iv);
        mapping.map(op.getInitArgs(), newInitArgs);
        mapping.map(op.getRegionIterArgs(), args);
        for (Operation &bodyOp : op.getBody()->getOperations()) {
          Operation *newOp = builder.clone(bodyOp, mapping);
          if (candidateHints.contains(&bodyOp)) {
            auto strideHint = candidateHints[&bodyOp];
            candidateHints.erase(&bodyOp);
            candidateHints.insert(std::make_pair(newOp, strideHint));

            auto it =
                std::find(candidateOps.begin(), candidateOps.end(), &bodyOp);
            assert(it != candidateOps.end());

            candidateOps.erase(it);
            candidateOps.push_back(newOp);
          }
        }
      });
  newOp->setAttrs(op->getAttrs());
  // Convert the book-keeping data structure to use the correct key and value.
  // Key is converted from init arg index to newly created block arg, and
  // Value's PtrState fields are converted from init arg to newly created block
  // arg
  int cnt = op.getRegionIterArgs().size();
  LLVM_DEBUG(llvm::dbgs() << "rewriteForOp RegionIterArgs init size: " << cnt
                          << "\n");

  for (auto [i, state] : initArgIndexState) {
    if (state.scalar) {
      state.scalar = newOp.getRegionIterArgs()[cnt];
      cnt++;
    }
    for (auto it = state.offsets.begin(); it != state.offsets.end(); it++) {
      *it = newOp.getRegionIterArgs()[cnt];
      cnt++;
    }

    for (auto it = state.strides.begin(); it != state.strides.end(); it++) {
      *it = newOp.getRegionIterArgs()[cnt];
      cnt++;
    }

    LLVM_DEBUG(llvm::dbgs()
               << "rewriteForOp ptr RegionIterArgs loop size: " << cnt << "\n");
    auto key = newOp.getRegionIterArgs()[i];
    knownPtrs.insert(std::make_pair(key, state));
  }

  // mask info process
  for (auto [i, state] : initmaskIndexState) {
    for (auto &s : state.starts) {
      s = newOp.getRegionIterArgs()[cnt];
      cnt++;
    }
    for (auto &s : state.ends) {
      s = newOp.getRegionIterArgs()[cnt];
      cnt++;
    }
    LLVM_DEBUG(llvm::dbgs() << "rewriteForOp mask RegionIterArgs loop size: "
                            << cnt << "\n");
    auto key = newOp.getRegionIterArgs()[i];
    knownMasks.insert(std::make_pair(key, state));
  }

  assert(static_cast<size_t>(cnt) == newOp.getRegionIterArgs().size() &&
         "expect to remap all new block args");
  LLVM_DEBUG(llvm::dbgs() << "rewriteForOp getNumResults size: "
                          << op.getNumResults() << "\n");
  // Replace only the results that correspond to the original scf.for
  auto resultsToReplaceWith = ResultRange(
      newOp.result_begin(), newOp.result_begin() + op.getNumResults());
  rewriter.replaceOp(op, resultsToReplaceWith);
  if (newOp.getNumRegionIterArgs()) {
    LLVM_DEBUG(llvm::dbgs() << "newOp getNumRegionIterArgs size: "
                            << newOp.getNumRegionIterArgs() << "\n");
    auto yieldOp = cast<scf::YieldOp>(newOp.getBody()->getTerminator());
    llvm::SmallVector<int> ptrSlotIndices;
    for (auto &[i, state] : initArgIndexState) {
      (void)state;
      ptrSlotIndices.push_back(i);
    }
    rewriteYieldOp(rewriter, yieldOp, ptrSlotIndices, knownPtrs, knownMasks);
  }
  LLVM_DEBUG({
    llvm::dbgs() << "ptr analysis create new for\n";
    newOp.getOperation()->print(llvm::dbgs(),
                                OpPrintingFlags().printGenericOpForm());
    llvm::dbgs() << "\n";
  });
  return success();
}

void PtrAnalysis::foldAwayForOp(
    PatternRewriter &rewriter, scf::ForOp forOp,
    llvm::SmallDenseMap<Value, PtrState> &knownPtrs) {
  LLVM_DEBUG(llvm::dbgs() << "foldAwayForOp: \n");
  for (auto it : llvm::zip(forOp.getInitArgs(), forOp.getRegionIterArgs(),
                           forOp.getResults(), forOp.getYieldedValues())) {
    // mlir's std canonicalize pass will handle this case
    bool forwarded =
        ((std::get<1>(it) == std::get<3>(it)) ||
         (std::get<1>(it).use_empty() &&
          (std::get<0>(it) == std::get<3>(it) || std::get<2>(it).use_empty())));
    if (forwarded || !std::get<1>(it).hasOneUse())
      continue;

    // Note: try to support more patterns
    for (auto op : std::get<1>(it).getUsers()) {
      size_t totalUsers = 0;
      for (OpResult result : op->getResults()) {
        auto userRange = result.getUsers();
        totalUsers += std::distance(userRange.begin(), userRange.end());
      }

      if (totalUsers == 1 && op->getResult(0) == std::get<3>(it) &&
          std::get<2>(it).use_empty()) {
        op->getResult(0).replaceAllUsesWith(std::get<1>(it));
      }
    }
  }
}

bool PtrAnalysis::byPassWhileOp(
    PatternRewriter & /*rewriter*/, scf::WhileOp op,
    const SmallVector<Operation *, 8> &candidateOps) {
  bool bypass = true;

  op.walk<WalkOrder::PreOrder>([&](mlir::Operation *_op) {
    bypass = mlir::TypeSwitch<mlir::Operation *, bool>(_op)
                 .Case<triton::LoadOp, triton::StoreOp>([&](auto loadstoreOp) {
                   auto iter =
                       std::find(candidateOps.begin(), candidateOps.end(),
                                 loadstoreOp.getOperation());
                   return iter == candidateOps.end();
                 })
                 .Default([&](auto /*op*/) { return true; });
    return !bypass ? WalkResult::interrupt() : WalkResult::advance();
  });

  return bypass;
}

void PtrAnalysis::rewriteConditionOp(
    PatternRewriter &rewriter, scf::ConditionOp op,
    ArrayRef<int> ptrSlotIndices,
    llvm::SmallDenseMap<Value, PtrState> &knownPtrs,
    llvm::SmallDenseMap<Value, MaskState> &knownMasks) {
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(op);

  Value condition = op.getCondition();
  auto args = op.getArgs();
  llvm::SmallVector<PtrState> condArgState;
  llvm::SmallVector<MaskState> condArgMaskState;
  llvm::SmallVector<Value> operands(args.begin(), args.end());

  LLVM_DEBUG(llvm::dbgs() << "ptr rewriteConditionOp start: \n");
  auto loc = op.getLoc();

  for (int i : ptrSlotIndices) {
    assert(i >= 0 && static_cast<size_t>(i) < operands.size());
    Value v = operands[i];
    PtrState state;
    bool analyzed = visitOperand(rewriter, loc, v, state, knownPtrs);
    assert(analyzed && "validated PtrState while slot must remain analyzable");
    if (!analyzed)
      return;
    condArgState.push_back(state);
    LLVM_DEBUG(llvm::dbgs()
               << "ptr condArgState size:" << condArgState.size() << "\n");
  }

  for (auto [i, v] : llvm::enumerate(operands)) {
    auto tType = dyn_cast<TensorType>(v.getType());
    if (tType && ((tType.getElementType().isIntOrIndex() &&
                   !tType.getElementType().isInteger(1)))) {
      llvm::DenseMap<Value, bool> valueToCandiates;
      if (isMaskCandidate(v, valueToCandiates)) {
        MaskState state;
        gcu::MaskAnalysis::parse(rewriter, loc, v, state, knownMasks);
        condArgMaskState.push_back(state);
        LLVM_DEBUG(llvm::dbgs() << "ptr condArgMaskState size:"
                                << condArgMaskState.size() << "\n");
      }
    }
    (void)i;
  }

  for (auto state : condArgState) {
    if (state.scalar) {
      operands.push_back(state.scalar);
    }
    for (auto s : state.offsets) {
      operands.push_back(pushPtrOperand(rewriter, loc, s));
    }

    for (auto s : state.strides) {
      assert(!getIntAttr(s) &&
             "PtrState strides for condition within while loop not expected "
             "to be attribute.");
      operands.push_back(pushPtrOperand(rewriter, loc, s));
    }
  }

  for (auto state : condArgMaskState) {
    for (auto s : state.starts)
      operands.push_back(pushMaskBoundOperand(rewriter, loc, s));
    for (auto s : state.ends)
      operands.push_back(pushMaskBoundOperand(rewriter, loc, s));
  }

  rewriter.setInsertionPointAfter(op);
  rewriter.replaceOpWithNewOp<scf::ConditionOp>(op, condition, operands);
}

LogicalResult PtrAnalysis::rewriteWhileOp(
    PatternRewriter &rewriter, scf::WhileOp op,
    SmallDenseMap<Value, PtrState> &knownPtrs,
    SmallDenseMap<Value, MaskState> &knownMasks,
    SmallVector<Operation *, 8> &candidateOps,
    SmallDenseMap<Operation *, SmallVector<int32_t>> &candidateHints) {
  llvm::SmallVector<Value> newInitArgs;
  llvm::SmallVector<std::pair<int, PtrState>> initArgIndexState;
  llvm::SmallVector<std::pair<int, MaskState>> initMaskIndexState;

  LLVM_DEBUG(llvm::dbgs() << "rewriteWhileOp: " << *op.getOperation() << "\n");

  auto beforeArgs = op.getBeforeArguments();
  auto loc = op.getLoc();

  for (auto [i, arg] : llvm::enumerate(op.getInits())) {
    newInitArgs.push_back(arg);
    LLVM_DEBUG(llvm::dbgs() << "i: " << i << "\n");
    auto tType = dyn_cast<TensorType>(arg.getType());
    if (tType && ((tType.getElementType().isIntOrIndex() &&
                   !tType.getElementType().isInteger(1)) ||
                  isa<triton::PointerType>(tType.getElementType()))) {
      llvm::DenseMap<Value, bool> valueFromLoads;
      auto conditionOp =
          cast<scf::ConditionOp>(op.getBefore().front().getTerminator());
      auto yieldOp = cast<scf::YieldOp>(op.getAfter().front().getTerminator());
      Value conditionValue = conditionOp.getArgs()[i];
      Value yieldValue = yieldOp.getOperands()[i];
      if (!isPtrFromLoad(beforeArgs[i], valueFromLoads) &&
          canAnalyzePtrValue(arg) && canAnalyzePtrValue(conditionValue) &&
          canAnalyzePtrValue(yieldValue)) {
        PtrState state;
        if (!visitOperand(rewriter, loc, arg, state, knownPtrs))
          continue;
        initArgIndexState.push_back(std::make_pair(i, state));
      }
    }
  }

  for (auto [i, arg] : llvm::enumerate(op.getInits())) {
    LLVM_DEBUG(llvm::dbgs() << "mask i: " << i << "\n");
    auto tType = dyn_cast<TensorType>(arg.getType());
    if (tType && ((tType.getElementType().isIntOrIndex() &&
                   !tType.getElementType().isInteger(1)))) {
      llvm::DenseMap<Value, bool> valueToCandiates;
      if (isMaskCandidate(beforeArgs[i], valueToCandiates)) {
        MaskState state;
        gcu::MaskAnalysis::parse(rewriter, loc, arg, state, knownMasks);
        initMaskIndexState.push_back(std::make_pair(i, state));
      }
    }
  }

  if (initArgIndexState.size() == 0 && initMaskIndexState.size() == 0)
    return failure();

  auto origIp = rewriter.saveInsertionPoint();
  rewriter.setInsertionPoint(op);

  for (auto &[i, state] : initArgIndexState) {
    (void)i;
    if (state.scalar)
      newInitArgs.push_back(state.scalar);
    for (auto [j, s] : llvm::enumerate(state.offsets)) {
      newInitArgs.push_back(pushPtrOperand(rewriter, loc, s));
      state.offsets[j] = newInitArgs.back();
    }
    for (auto [j, s] : llvm::enumerate(state.strides)) {
      newInitArgs.push_back(pushPtrOperand(rewriter, loc, s));
      state.strides[j] = newInitArgs.back();
    }
  }

  for (auto &[i, state] : initMaskIndexState) {
    (void)i;
    for (auto &s : state.starts)
      newInitArgs.push_back(pushMaskBoundOperand(rewriter, loc, s));
    for (auto &s : state.ends)
      newInitArgs.push_back(pushMaskBoundOperand(rewriter, loc, s));
  }
  rewriter.restoreInsertionPoint(origIp);

  SmallVector<Type> newResultTypes;
  for (auto arg : newInitArgs)
    newResultTypes.push_back(arg.getType());

  auto newOp = rewriter.create<scf::WhileOp>(loc, newResultTypes, newInitArgs);

  unsigned originalArgCount = op.getBeforeArguments().size();

  {
    Block *newBeforeBlock =
        rewriter.createBlock(&newOp.getBefore(), newOp.getBefore().begin());
    for (auto t : newResultTypes)
      newBeforeBlock->addArgument(t, loc);

    rewriter.setInsertionPointToStart(newBeforeBlock);
    IRMapping beforeMapping;
    auto origBeforeArgs = op.getBeforeArguments();
    auto newBeforeArgs = newBeforeBlock->getArguments();
    for (unsigned i = 0; i < origBeforeArgs.size(); ++i)
      beforeMapping.map(origBeforeArgs[i], newBeforeArgs[i]);

    for (auto &bodyOp : op.getBefore().front().getOperations()) {
      Operation *newBodyOp = rewriter.clone(bodyOp, beforeMapping);
      if (candidateHints.contains(&bodyOp)) {
        auto strideHint = candidateHints[&bodyOp];
        candidateHints.erase(&bodyOp);
        candidateHints.insert(std::make_pair(newBodyOp, strideHint));
        auto it = std::find(candidateOps.begin(), candidateOps.end(), &bodyOp);
        if (it != candidateOps.end()) {
          candidateOps.erase(it);
          candidateOps.push_back(newBodyOp);
        }
      }
    }
  }

  {
    Block *newAfterBlock =
        rewriter.createBlock(&newOp.getAfter(), newOp.getAfter().begin());
    for (auto t : newResultTypes)
      newAfterBlock->addArgument(t, loc);

    rewriter.setInsertionPointToStart(newAfterBlock);
    IRMapping afterMapping;
    auto origAfterArgs = op.getAfterArguments();
    auto newAfterArgs = newAfterBlock->getArguments();
    for (unsigned i = 0; i < origAfterArgs.size(); ++i)
      afterMapping.map(origAfterArgs[i], newAfterArgs[i]);

    for (auto &bodyOp : op.getAfter().front().getOperations()) {
      Operation *newBodyOp = rewriter.clone(bodyOp, afterMapping);
      if (candidateHints.contains(&bodyOp)) {
        auto strideHint = candidateHints[&bodyOp];
        candidateHints.erase(&bodyOp);
        candidateHints.insert(std::make_pair(newBodyOp, strideHint));
        auto it = std::find(candidateOps.begin(), candidateOps.end(), &bodyOp);
        if (it != candidateOps.end()) {
          candidateOps.erase(it);
          candidateOps.push_back(newBodyOp);
        }
      }
    }
  }

  {
    int cnt = originalArgCount;
    LLVM_DEBUG(llvm::dbgs()
               << "rewriteWhileOp BeforeArguments init size: " << cnt << "\n");
    for (auto &[i, state] : initArgIndexState) {
      PtrState beforeState;
      beforeState.source = state.source;
      if (state.scalar) {
        beforeState.scalar = newOp.getBeforeArguments()[cnt];
        cnt++;
      }
      for (size_t j = 0; j < state.offsets.size(); j++) {
        beforeState.offsets.push_back(newOp.getBeforeArguments()[cnt]);
        cnt++;
      }
      for (size_t j = 0; j < state.strides.size(); j++) {
        beforeState.strides.push_back(newOp.getBeforeArguments()[cnt]);
        cnt++;
      }
      for (auto s : state.sizes)
        beforeState.sizes.push_back(s);

      auto key = newOp.getBeforeArguments()[i];
      knownPtrs.insert(std::make_pair(key, beforeState));
    }
    for (auto &[i, state] : initMaskIndexState) {
      MaskState beforeMaskState;
      for (uint64_t k = 0; k < state.starts.size(); ++k) {
        beforeMaskState.starts.push_back(newOp.getBeforeArguments()[cnt]);
        cnt++;
      }
      for (uint64_t k = 0; k < state.ends.size(); ++k) {
        beforeMaskState.ends.push_back(newOp.getBeforeArguments()[cnt]);
        cnt++;
      }
      beforeMaskState.dims = state.dims;
      auto key = newOp.getBeforeArguments()[i];
      knownMasks.insert(std::make_pair(key, beforeMaskState));
    }
    assert(static_cast<size_t>(cnt) == newOp.getBeforeArguments().size() &&
           "expect to remap all new before block args");
  }

  llvm::SmallVector<int> ptrSlotIndices;
  for (auto &[i, state] : initArgIndexState) {
    (void)state;
    ptrSlotIndices.push_back(i);
  }

  {
    auto condOp =
        cast<scf::ConditionOp>(newOp.getBefore().front().getTerminator());
    rewriteConditionOp(rewriter, condOp, ptrSlotIndices, knownPtrs, knownMasks);
  }

  {
    int cnt = originalArgCount;
    LLVM_DEBUG(llvm::dbgs()
               << "rewriteWhileOp AfterArguments init size: " << cnt << "\n");
    for (auto &[i, state] : initArgIndexState) {
      PtrState afterState;
      afterState.source = state.source;
      if (state.scalar) {
        afterState.scalar = newOp.getAfterArguments()[cnt];
        cnt++;
      }
      for (size_t j = 0; j < state.offsets.size(); j++) {
        afterState.offsets.push_back(newOp.getAfterArguments()[cnt]);
        cnt++;
      }
      for (size_t j = 0; j < state.strides.size(); j++) {
        afterState.strides.push_back(newOp.getAfterArguments()[cnt]);
        cnt++;
      }
      for (auto s : state.sizes)
        afterState.sizes.push_back(s);

      auto key = newOp.getAfterArguments()[i];
      knownPtrs.insert(std::make_pair(key, afterState));
    }
    for (auto &[i, state] : initMaskIndexState) {
      MaskState afterMaskState;
      for (uint64_t k = 0; k < state.starts.size(); ++k) {
        afterMaskState.starts.push_back(newOp.getAfterArguments()[cnt]);
        cnt++;
      }
      for (uint64_t k = 0; k < state.ends.size(); ++k) {
        afterMaskState.ends.push_back(newOp.getAfterArguments()[cnt]);
        cnt++;
      }
      afterMaskState.dims = state.dims;
      auto key = newOp.getAfterArguments()[i];
      knownMasks.insert(std::make_pair(key, afterMaskState));
    }
    assert(static_cast<size_t>(cnt) == newOp.getAfterArguments().size() &&
           "expect to remap all new after block args");
  }

  if (newOp.getAfterArguments().size()) {
    LLVM_DEBUG(llvm::dbgs() << "newOp getAfterArguments size: "
                            << newOp.getAfterArguments().size() << "\n");
    auto yieldOp = cast<scf::YieldOp>(newOp.getAfter().front().getTerminator());
    rewriteYieldOp(rewriter, yieldOp, ptrSlotIndices, knownPtrs, knownMasks);
  }

  LLVM_DEBUG(llvm::dbgs() << "rewriteWhileOp getNumResults size: "
                          << op.getNumResults() << "\n");
  auto resultsToReplaceWith = ResultRange(
      newOp.result_begin(), newOp.result_begin() + op.getNumResults());
  rewriter.replaceOp(op, resultsToReplaceWith);

  LLVM_DEBUG({
    llvm::dbgs() << "ptr analysis create new while\n";
    newOp.getOperation()->print(llvm::dbgs(),
                                OpPrintingFlags().printGenericOpForm());
    llvm::dbgs() << "\n";
  });
  return success();
}

bool checkElemType(Type t) {
  if (!isa<TensorType>(t))
    return false;

  auto tensorType = dyn_cast<TensorType>(t);
  if (!tensorType.getElementType().isIntOrFloat() ||
      tensorType.getElementType().getIntOrFloatBitWidth() > 32)
    return false;

  // Note: add other limits if needed
  return true;
}

bool checkNoScalar(Type t) {
  if (!isa<TensorType>(t))
    return false;

  auto tensorType = dyn_cast<TensorType>(t);
  auto shape = tensorType.getShape();
  if (std::all_of(shape.begin(), shape.end(), [](int i) { return i == 1; })) {
    return false;
  }

  // Note: add other limits if needed
  return true;
}

bool checkPtrType(Type t) {
  if (!isa<TensorType>(t))
    return false;

  if (isa<triton::PointerType>(t) &&
      isa<RankedTensorType>(
          dyn_cast<triton::PointerType>(t).getPointeeType())) {
    return false;
  }

  // Note: add other limits if needed
  return true;
}

// If load/store's ptr operand (actually the offsets) is from other load op,
// then bypass this load/store op. Since the offsets are dynamic, there is no
// way to check whether offsets are continuous
bool isPtrFromLoad(Value v, llvm::DenseMap<Value, bool> &valueFromLoads) {
  if (valueFromLoads.contains(v)) {
    return valueFromLoads.at(v);
  }

  if (isa<IntegerType>(v.getType())) {
    valueFromLoads.insert(std::make_pair(v, false));
    return false;
  }

  bool bypass = false;
  // need more check if it is the block argument of ForOp or WhileOp
  if (!v.getDefiningOp()) {
    auto blockArgOp = dyn_cast_or_null<mlir::BlockArgument>(v);
    if (blockArgOp && isa<scf::ForOp>(blockArgOp.getOwner()->getParentOp())) {
      auto forOp = dyn_cast<scf::ForOp>(blockArgOp.getOwner()->getParentOp());
      auto idx = blockArgOp.getArgNumber() - forOp.getNumInductionVars();

      auto initValue = forOp.getInitArgs()[idx];
      if (auto initBlockArg = dyn_cast<mlir::BlockArgument>(initValue)) {
        if (isa<triton::FuncOp>(initBlockArg.getOwner()->getParentOp())) {
          bypass = false;
        } else {
          bypass = isPtrFromLoad(initValue, valueFromLoads);
        }
      } else if (initValue.getDefiningOp()) {
        bypass = isPtrFromLoad(initValue, valueFromLoads);
      } else {
        bypass = true;
      }

      /// yieldOp maybe use the block argument which produce infinite loop.
      valueFromLoads.insert(std::make_pair(v, bypass));

      /// if already bypass, no need to analysis yield.
      if (!bypass) {
        auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
        auto yieldValue = yieldOp.getOperands()[idx];
        bool yieldBypass = isPtrFromLoad(yieldValue, valueFromLoads);
        bypass = bypass || yieldBypass;

        valueFromLoads[v] = bypass;
      }
    } else if (blockArgOp &&
               isa<scf::WhileOp>(blockArgOp.getOwner()->getParentOp())) {
      auto whileOp =
          dyn_cast<scf::WhileOp>(blockArgOp.getOwner()->getParentOp());
      auto idx = blockArgOp.getArgNumber();
      Block *ownerBlock = blockArgOp.getOwner();

      if (ownerBlock == &whileOp.getBefore().front()) {
        auto initValue = whileOp.getInits()[idx];
        bypass = initValue.getDefiningOp()
                     ? isPtrFromLoad(initValue, valueFromLoads)
                     : true;
        valueFromLoads.insert(std::make_pair(v, bypass));
        if (!bypass) {
          auto yieldOp =
              cast<scf::YieldOp>(whileOp.getAfter().front().getTerminator());
          if (idx < yieldOp.getOperands().size()) {
            auto yieldValue = yieldOp.getOperands()[idx];
            bool yieldBypass = isPtrFromLoad(yieldValue, valueFromLoads);
            bypass = bypass || yieldBypass;
          } else {
            bypass = true;
          }
          valueFromLoads[v] = bypass;
        }
      } else {
        auto condOp =
            cast<scf::ConditionOp>(whileOp.getBefore().front().getTerminator());
        if (idx < condOp.getArgs().size()) {
          auto condValue = condOp.getArgs()[idx];
          bypass = isPtrFromLoad(condValue, valueFromLoads);
        } else {
          bypass = true;
        }
        valueFromLoads.insert(std::make_pair(v, bypass));
      }
    } else {
      valueFromLoads.insert(std::make_pair(v, bypass));
    }

    return bypass;
  }
  TypeSwitch<Operation *>(v.getDefiningOp())
      .Case<triton::LoadOp>([&](auto op) { bypass = true; })
      .Case<arith::ConstantOp, arith::ConstantIndexOp, triton::MakeRangeOp>(
          [&](auto op) { bypass = false; })
#ifdef ENABLE_TRITON_DISTRIBUTED
      .Case<triton::distributed::SymmAtOp>(
          [&](triton::distributed::SymmAtOp op) {
            bypass = isPtrFromLoad(op.getSymmAddr(), valueFromLoads);
          })
      .Case<triton::distributed::ConsumeTokenOp>(
          [&](triton::distributed::ConsumeTokenOp op) {
            bypass = isPtrFromLoad(op.getInput(), valueFromLoads);
          })
#endif
      .Case<triton::AddPtrOp>([&](triton::AddPtrOp op) {
        bypass = isPtrFromLoad(op.getPtr(), valueFromLoads) ||
                 isPtrFromLoad(op.getOffset(), valueFromLoads);
      })
      .Case<triton::SplatOp, triton::ExpandDimsOp, triton::BitcastOp,
            triton::BroadcastOp, triton::TransOp>(
          [&](auto op) { bypass = isPtrFromLoad(op.getSrc(), valueFromLoads); })
      .Case<arith::AddIOp, arith::MulIOp, arith::CmpIOp, arith::OrIOp>(
          [&](auto op) {
            bypass = isPtrFromLoad(op.getLhs(), valueFromLoads) ||
                     isPtrFromLoad(op.getRhs(), valueFromLoads);
          })
      .Case<arith::ExtSIOp, arith::ExtUIOp>(
          [&](auto op) { bypass = isPtrFromLoad(op.getIn(), valueFromLoads); })
      .Case<triton::ScanOp>([&](auto op) {
        for (auto src : op.getSrcs()) {
          bypass |= isPtrFromLoad(src, valueFromLoads);
        }
      })
      .Case<arith::SelectOp, arith::DivSIOp, arith::SubIOp, arith::RemSIOp,
            arith::RemUIOp, arith::MinSIOp, arith::FPToSIOp, arith::FPToUIOp,
            arith::XOrIOp, arith::AndIOp, triton::DotOp, triton::ReduceOp,
            triton::ReshapeOp, triton::gpu::ConvertLayoutOp,
            triton::HistogramOp, triton::CatOp, triton::IntToPtrOp>(
          [&](auto op) {
            // Now bypass SelectOP, SubIOp, DivSIOp, RemSIOp and RemUIOp.
            // Optimization will be considered in subsequent steps
            LLVM_DEBUG(llvm::dbgs()
                       << "bypass from :" << op->getName().getStringRef().str()
                       << "\n");
            bypass = true;
          })
      .Case<scf::ForOp, scf::IfOp, scf::WhileOp>([&](auto op) {
        // Now bypass ForOp, WhileOp, IfOp op
        LLVM_DEBUG(llvm::dbgs() << "bypass from :"
                                << op->getName().getStringRef().str() << "\n");
        bypass = true;
      })
      .Case<triton::gcu::MemDescToPtrOp>([&](auto op) { bypass = false; })
      .Default([&](auto op) {
        LLVM_DEBUG(llvm::dbgs()
                   << "bypass from :" << op->getName().getStringRef().str()
                   << " need add logic to support\n");
        bypass = true;
      });
  valueFromLoads.insert(std::make_pair(v, bypass));
  return bypass;
}

bool isPtrCandidate(Value v, const gcu::AxisInfoEx *axisInfoEx,
                    SmallVector<int32_t> &strideHint) {
  if (!axisInfoEx) {
    LLVM_DEBUG(llvm::dbgs() << "bypass load/store op not get axisInfoEx: \n");
    return false;
  }

  llvm::DenseMap<Value, bool> valueFromLoads;
  if (isPtrFromLoad(v, valueFromLoads)) {
    LLVM_DEBUG(llvm::dbgs() << "bypass load/store op is isPtrFromLoad: \n");
    return false;
  }

  if (!isa<RankedTensorType>(v.getType())) {
    LLVM_DEBUG(llvm::dbgs() << "bypass load/store op is type error: \n");
    return false;
  }

  assert(isa<RankedTensorType>(v.getType()));
  auto tensorType = dyn_cast<RankedTensorType>(v.getType());
  auto tshape = tensorType.getShape();
  assert(tshape.size() == static_cast<unsigned>(axisInfoEx->getRank()));

  auto rank = axisInfoEx->getRank();
  if (rank >= 5)
    return false;

  bool bCheckNotZero = false;
  bool bCheckOne = false;

  for (int idx = 0; idx < rank; ++idx) {
    if (axisInfoEx->getContinualInterval(idx) != 0) {
      bCheckNotZero = true;
    }
    if (axisInfoEx->getContinualInterval(idx) == 1) {
      bCheckOne = true;
    }
  }

  if (rank >= 4 && !bCheckOne) {
    LLVM_DEBUG(llvm::dbgs()
               << "bypass load/store op no stride == 1 when rank >=4 \n");
    return false;
  }

  // assert((rank == 1 || bCheckNotZero) && "not support all stride is zero");
  // Note: try to check mismatch shape&stride

  for (int i = 0; i < rank - 1; ++i) {
    if (axisInfoEx->getContinualInterval(i) <= 0)
      continue;
    for (int j = i + 1; j < rank; ++j) {
      if (axisInfoEx->getContinualInterval(j) <= 0)
        continue;
      if ((axisInfoEx->getContinualInterval(i) %
               axisInfoEx->getContinualInterval(j) !=
           0) &&
          (axisInfoEx->getContinualInterval(j) %
               axisInfoEx->getContinualInterval(i) !=
           0)) {
        LLVM_DEBUG(llvm::dbgs()
                   << "bypass load/store op static stride is not ratio: \n");
        return false;
      }
    }
  }

  for (int i = 0; i < rank; ++i) {
    int32_t stride = axisInfoEx->getContinualInterval(i);
    if (stride == AxisInfoEx::kDefaultContinualInterval) {
      strideHint.push_back(
          Dynamic_stride_symbol); // hint for dynamic stride, acceptable
    } else if (stride < 0) {
      return false; // actual negative stride, reject
    } else {
      strideHint.push_back(stride);
    }
  }

  int broadcastDimCount = 0;
  for (int i = 0; i < rank; ++i) {
    if (strideHint[i] == 0 && tshape[i] > 1)
      ++broadcastDimCount;
  }
  if (broadcastDimCount > 1) {
    LLVM_DEBUG(llvm::dbgs()
               << "bypass load/store op with more than one broadcast dim: \n");
    return false;
  }

  if (std::count(strideHint.begin(), strideHint.end(), 1) > 1) {
    LLVM_DEBUG(llvm::dbgs()
               << "bypass load/store op including two dim with stride 1: \n");
    return false;
  }

  for (int i = 0; i < rank; ++i) {
    if (!axisInfoEx->isContinualDim(tshape, i)) {
      LLVM_DEBUG(llvm::dbgs()
                 << "bypass load/store op is not continue shape: \n");
      return false;
    }
  }

  LLVM_DEBUG(llvm::dbgs() << "ptr contiguous true:\n");
  for (int k = 0; k < rank; ++k) {
    LLVM_DEBUG(llvm::dbgs() << "dim: " << k << "\n"
                            << "axisInfoEx.divisibility: "
                            << axisInfoEx->getDivisibility(k) << "\n"
                            << "axisInfoEx.continualsize: "
                            << axisInfoEx->getContinualSize(k) << "\n"
                            << "axisInfoEx.continualinterval: "
                            << axisInfoEx->getContinualInterval(k) << "\n"
                            << "tensor shape: " << tshape[k] << "\n"
                            << "stride hint: " << strideHint[k] << "\n");
  }

  return true;
}

bool isMaskCandidate(Value v, llvm::DenseMap<Value, bool> &valueToCandiates) {
  if (valueToCandiates.contains(v)) {
    return valueToCandiates.at(v);
  }

  if (isa<IntegerType>(v.getType())) {
    valueToCandiates.insert(std::make_pair(v, true));
    return true;
  }

  bool candidate = true;
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    auto blockArgOp = dyn_cast_or_null<mlir::BlockArgument>(v);
    if (blockArgOp && isa<scf::ForOp>(blockArgOp.getOwner()->getParentOp())) {
      auto forOp = dyn_cast<scf::ForOp>(blockArgOp.getOwner()->getParentOp());
      auto idx = blockArgOp.getArgNumber() - forOp.getNumInductionVars();

      auto initValue = forOp.getInitArgs()[idx];
      candidate = initValue.getDefiningOp()
                      ? isMaskCandidate(initValue, valueToCandiates)
                      : false;

      /// yieldOp maybe use the block argument which produce infinite loop.
      valueToCandiates.insert(std::make_pair(v, candidate));
      /// if already not be candidate, no need to analysis yield.
      if (candidate) {
        auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
        auto yieldValue = yieldOp.getOperands()[idx];
        bool yieldCandidate = isMaskCandidate(yieldValue, valueToCandiates);
        candidate = candidate && yieldCandidate;

        valueToCandiates[v] = candidate;
      }
    } else if (blockArgOp &&
               isa<scf::WhileOp>(blockArgOp.getOwner()->getParentOp())) {
      auto whileOp =
          dyn_cast<scf::WhileOp>(blockArgOp.getOwner()->getParentOp());
      auto idx = blockArgOp.getArgNumber();
      Block *ownerBlock = blockArgOp.getOwner();

      if (ownerBlock == &whileOp.getBefore().front()) {
        auto initValue = whileOp.getInits()[idx];
        candidate = initValue.getDefiningOp()
                        ? isMaskCandidate(initValue, valueToCandiates)
                        : false;
        valueToCandiates.insert(std::make_pair(v, candidate));
        if (candidate) {
          auto yieldOp =
              cast<scf::YieldOp>(whileOp.getAfter().front().getTerminator());
          if (idx < yieldOp.getOperands().size()) {
            auto yieldValue = yieldOp.getOperands()[idx];
            bool yieldCandidate = isMaskCandidate(yieldValue, valueToCandiates);
            candidate = candidate && yieldCandidate;
          } else {
            candidate = false;
          }
          valueToCandiates[v] = candidate;
        }
      } else {
        auto condOp =
            cast<scf::ConditionOp>(whileOp.getBefore().front().getTerminator());
        if (idx < condOp.getArgs().size()) {
          auto condValue = condOp.getArgs()[idx];
          candidate = isMaskCandidate(condValue, valueToCandiates);
        } else {
          candidate = false;
        }
        valueToCandiates.insert(std::make_pair(v, candidate));
      }
    } else {
      valueToCandiates.insert(std::make_pair(v, candidate));
    }
    return candidate;
  }

  candidate = false;
  TypeSwitch<Operation *>(v.getDefiningOp())
      .Case<triton::LoadOp>([&](auto op) { candidate = false; })
      .Case<arith::ConstantOp, arith::ConstantIndexOp, triton::MakeRangeOp>(
          [&](auto op) { candidate = true; })
      .Case<triton::ExpandDimsOp, triton::BitcastOp, triton::BroadcastOp>(
          [&](auto op) {
            candidate = isMaskCandidate(op.getSrc(), valueToCandiates);
          })
      .Case<arith::AddIOp>([&](auto op) {
        // Reject addi whose rhs is a negative constant,
        // which produces backwards indices that cannot be converted
        // to dte. Look through splat for tensor constants.
        Value rhs = op.getRhs();
        if (auto splatOp = rhs.getDefiningOp<triton::SplatOp>())
          rhs = splatOp.getSrc();
        if (auto constRhs = getConstantIntValue(rhs);
            constRhs && *constRhs < 0) {
          LLVM_DEBUG(llvm::dbgs()
                     << "bypass addi with negative constant rhs\n");
          candidate = false;
          return;
        }
        candidate = isMaskCandidate(op.getLhs(), valueToCandiates) &&
                    isMaskCandidate(op.getRhs(), valueToCandiates);
      })
      .Case<arith::AndIOp>([&](auto op) {
        candidate = isMaskCandidate(op.getLhs(), valueToCandiates) &&
                    isMaskCandidate(op.getRhs(), valueToCandiates);
      })
      .Case<arith::ExtSIOp, arith::ExtUIOp>([&](auto op) {
        candidate = isMaskCandidate(op.getIn(), valueToCandiates);
      })
      .Case<arith::SelectOp, arith::DivSIOp, arith::SubIOp, arith::RemSIOp,
            arith::MulIOp, arith::RemUIOp, arith::FPToSIOp, arith::FPToUIOp,
            arith::XOrIOp, triton::ReduceOp, triton::DotOp, triton::ReshapeOp,
            triton::HistogramOp, triton::CatOp>([&](auto op) {
        // bypass DivSIOp, which is completely discontiguous index operation,
        // and cannot be converted to dte
        LLVM_DEBUG(llvm::dbgs() << "bypass from :"
                                << op->getName().getStringRef().str() << "\n");
        candidate = false;
      })
      .Case<scf::ForOp, scf::IfOp, scf::WhileOp>([&](auto op) {
        // bypass ForOp, IfOp, WhileOp,
        // which is maybe discontiguous index operation.
        LLVM_DEBUG(llvm::dbgs() << "bypass from :"
                                << op->getName().getStringRef().str() << "\n");
        candidate = false;
      })
      .Case<triton::SplatOp>([&](auto op) {
        assert(isa<IntegerType>(op.getSrc().getType()) &&
               "splat source must be an integer scalar for load/store masks");
        candidate = isMaskCandidate(op.getSrc(), valueToCandiates);
      })
      .Case<arith::CmpIOp>([&](auto op) {
        if (op.getPredicate() == arith::CmpIPredicate::slt ||
            op.getPredicate() == arith::CmpIPredicate::ult ||
            op.getPredicate() == arith::CmpIPredicate::sge ||
            op.getPredicate() == arith::CmpIPredicate::uge ||
            op.getPredicate() == arith::CmpIPredicate::sgt ||
            op.getPredicate() == arith::CmpIPredicate::ugt) {
          if (auto tensorType = dyn_cast<TensorType>(op.getLhs().getType())) {
            auto shape = tensorType.getShape();
            if (shape.size() >= 2 &&
                std::all_of(shape.begin(), shape.end(),
                            [](int i) { return i != 1; })) {
              candidate = false;
            } else {
              candidate = isMaskCandidate(op.getLhs(), valueToCandiates) &&
                          isMaskCandidate(op.getRhs(), valueToCandiates);
            }
          } else {
            candidate = isMaskCandidate(op.getLhs(), valueToCandiates) &&
                        isMaskCandidate(op.getRhs(), valueToCandiates);
          }
        } else {
          candidate = false;
        }
      })
      .Default([&](auto op) {
        candidate = false;
        LLVM_DEBUG(llvm::dbgs()
                   << "bypass from :" << op->getName().getStringRef().str()
                   << " add logic to support\n");
      });

  valueToCandiates.insert(std::make_pair(v, candidate));
  return candidate;
}

void PtrAnalysis::collectCandidateLoadStoreOps(
    ModuleOp &moduleOp, llvm::SmallVector<Operation *, 8> &candidates,
    llvm::SmallDenseMap<Operation *, SmallVector<int32_t>> &candidateHints) {
  gcu::ModuleAxisInfoExAnalysis axisInfoExAnalysis(moduleOp);

  llvm::SmallVector<Operation *, 8> loadstoreOps;
  moduleOp.walk([&](triton::FuncOp funcOp) {
    funcOp.walk([&](Operation *op) {
      // Note: try to support nested for loop if needed
      auto attr = op->getAttr(triton::gcu::kSkipDte);
      if (!attr || !cast<BoolAttr>(attr).getValue()) {
        TypeSwitch<Operation *>(op).Case<triton::LoadOp, triton::StoreOp>(
            [&](auto matchOp) {
              loadstoreOps.push_back(matchOp.getOperation());
            });
        // Note: try to support other cases like func call if needed
      }
    });
  });

  for (auto op : loadstoreOps) {
    if (auto loadOp = dyn_cast<triton::LoadOp>(op)) {
      auto ptr = loadOp.getPtr();
      auto axisInfoEx = axisInfoExAnalysis.getAxisInfoEx(ptr);

      if (!checkNoScalar(loadOp.getType())) {
        LLVM_DEBUG(llvm::dbgs() << "bypass load op due to scalar data type: "
                                << loadOp << "\n");
        continue;
      }

      if (!checkElemType(loadOp.getType())) {
        LLVM_DEBUG(llvm::dbgs()
                   << "bypass load op due to noncandidate element type: "
                   << loadOp << "\n");
        continue;
      }

      if (!checkPtrType(ptr.getType())) {
        LLVM_DEBUG(llvm::dbgs()
                   << "bypass load op due to noncandidate ptr type: " << loadOp
                   << "\n");
        continue;
      }
      SmallVector<int32_t> strideHint;
      if (!isPtrCandidate(ptr, axisInfoEx, strideHint)) {
        LLVM_DEBUG(llvm::dbgs() << "bypass load op due to noncandidate ptr: "
                                << loadOp << "\n");
        continue;
      }
      llvm::DenseMap<Value, bool> valueToCandiates;
      if (loadOp.getMask() &&
          !isMaskCandidate(loadOp.getMask(), valueToCandiates)) {
        LLVM_DEBUG(llvm::dbgs() << "bypass load op due to noncandidate mask: "
                                << loadOp << "\n");
        continue;
      }

      // Great to arrive here
      LLVM_DEBUG(llvm::dbgs() << "candidate load op " << loadOp << "\n");
      candidates.push_back(op);
      candidateHints.insert(std::make_pair(op, strideHint));
    } else {
      assert(isa<triton::StoreOp>(op));
      auto storeOp = dyn_cast<triton::StoreOp>(op);
      auto ptr = storeOp.getPtr();
      auto axisInfoEx = axisInfoExAnalysis.getAxisInfoEx(ptr);

      if (!checkNoScalar(storeOp.getValue().getType())) {
        LLVM_DEBUG(llvm::dbgs() << "bypass store op due to scalar data type: "
                                << storeOp << "\n");
        continue;
      }

      if (!checkElemType(storeOp.getValue().getType())) {
        LLVM_DEBUG(llvm::dbgs()
                   << "bypass store op due to noncandidate element type: "
                   << storeOp << "\n");
        continue;
      }

      if (!checkPtrType(ptr.getType())) {
        LLVM_DEBUG(llvm::dbgs()
                   << "bypass store op due to noncandidate ptr type: "
                   << storeOp << "\n");
        continue;
      }

      SmallVector<int32_t> strideHint;
      if (!isPtrCandidate(ptr, axisInfoEx, strideHint)) {
        LLVM_DEBUG(llvm::dbgs() << "bypass store op due to noncandidate ptr: "
                                << storeOp << "\n");
        continue;
      }
      llvm::DenseMap<Value, bool> valueToCandiates;
      if (storeOp.getMask() &&
          !isMaskCandidate(storeOp.getMask(), valueToCandiates)) {
        LLVM_DEBUG(llvm::dbgs() << "bypass store op due to noncandidate mask: "
                                << storeOp << "\n");
        continue;
      }

      // Great to arrive here
      LLVM_DEBUG(llvm::dbgs() << "candidate store op " << storeOp << "\n");
      candidates.push_back(op);
      candidateHints.insert(std::make_pair(op, strideHint));
    }
  }
}

bool rewriteForBlocks(triton::FuncOp originalFunc, Value &condition) {
  Region &originalBody = originalFunc.getBody();
  Location loc = originalFunc.getLoc();
  LLVM_DEBUG(llvm::dbgs() << "modifyFuncEntry start -------------------- \n");

  SmallVector<Block *> originalBlocks;
  for (Block &block : originalBody)
    originalBlocks.push_back(&block);
  auto original_size = originalBlocks.size();
  Block *originalEntry = originalBlocks[0];
  LLVM_DEBUG(llvm::dbgs() << "collect info end -------------------- \n");
  OpBuilder builder(originalFunc);
  Block *elseEntry = nullptr;
  std::map<Block *, Block *> mapBlock;
  IRMapping mapperBlock;
  for (size_t i = 0; i < original_size; ++i) {
    Block *cloneBlock = originalBlocks[i];
    Block *newBlock = builder.createBlock(&originalFunc.getBody());
    if (!elseEntry)
      elseEntry = newBlock;
    builder.setInsertionPointToStart(newBlock);
    for (BlockArgument arg : cloneBlock->getArguments()) {
      BlockArgument newArg = newBlock->addArgument(arg.getType(), arg.getLoc());
      mapperBlock.map(arg, newArg);
    }

    for (auto &op : *cloneBlock) {
      Operation *clonedOp = builder.clone(op, mapperBlock);
      clonedOp->walk([&](Operation *subOp) {
        subOp->setAttr(triton::gcu::kSkipDte, builder.getBoolAttr(true));
      });
      for (unsigned i = 0; i < op.getNumResults(); ++i)
        mapperBlock.map(op.getResult(i), clonedOp->getResult(i));
    }
    mapBlock[cloneBlock] = newBlock;
  }

  LLVM_DEBUG(llvm::dbgs() << "clone block end -------------------- \n");
  for (auto iter : mapBlock) {
    Block *clonedBlock = iter.second;
    for (auto &op : *clonedBlock) {
      if (auto condbrOp = dyn_cast<cf::CondBranchOp>(&op)) {
        builder.setInsertionPoint(&op);
        builder.create<cf::CondBranchOp>(
            loc, condbrOp.getCondition(), mapBlock[condbrOp.getTrueDest()],
            condbrOp.getTrueDestOperands(), mapBlock[condbrOp.getFalseDest()],
            condbrOp.getFalseDestOperands());
        op.erase();
        break;
      }
    }
  }

  LLVM_DEBUG(llvm::dbgs() << "update cond_br-------------------- \n");
  Block *newEntryBlock = builder.createBlock(&originalFunc.getBody(),
                                             originalFunc.getBody().begin());
  for (Type argType : originalFunc.getFunctionType().getInputs()) {
    newEntryBlock->addArgument(argType, loc);
  }
  builder.setInsertionPointToStart(newEntryBlock);
  LLVM_DEBUG(llvm::dbgs() << "create new entry block end--------------- \n");

  condition = builder.create<arith::ConstantIntOp>(loc, 1, 1);
  LLVM_DEBUG(llvm::dbgs() << "create temp condition \n");

  SmallVector<Value> entryArgs;
  for (BlockArgument arg : newEntryBlock->getArguments()) {
    entryArgs.push_back(arg);
  }

  builder.create<cf::CondBranchOp>(loc, condition, originalEntry, entryArgs,
                                   elseEntry, entryArgs);
  LLVM_DEBUG(llvm::dbgs() << "modifyFuncEntry end -------------------- \n");
  return true;
}

bool rewriteForOneBlock(triton::FuncOp originalFunc, Value &condition) {
  Block &originalEntryBlock = originalFunc.getBody().front();
  OpBuilder builder(&originalEntryBlock, originalEntryBlock.begin());
  Location loc = originalFunc.getLoc();

  Operation *originalTerminator = originalEntryBlock.getTerminator();
  assert(originalTerminator && "no terminator");

  llvm::SmallSetVector<Operation *, 8> skipCloneOps;
  skipCloneOps.insert(originalTerminator);

  Value tmp_condition = builder.create<arith::ConstantIntOp>(loc, 1, 1);
  condition = tmp_condition;
  skipCloneOps.insert(tmp_condition.getDefiningOp());
  SmallVector<Value> callArgs;
  for (auto arg : originalFunc.getArguments())
    callArgs.push_back(arg);
  SmallVector<Type, 4> resultTypes;
  for (auto resultType : originalFunc.getFunctionType().getResults())
    resultTypes.push_back(resultType);

  // if region
  auto ifOp = builder.create<scf::IfOp>(loc, resultTypes, tmp_condition, true);
  skipCloneOps.insert(ifOp.getOperation());
  builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
  IRMapping mapperIfRegion;
  for (unsigned i = 0; i < originalFunc.getNumArguments(); ++i)
    mapperIfRegion.map(originalFunc.getArgument(i), callArgs[i]);

  for (auto &op : originalEntryBlock) {
    if (skipCloneOps.contains(&op))
      continue;
    Operation *clonedOp = builder.clone(op, mapperIfRegion);
    for (unsigned i = 0; i < op.getNumResults(); ++i)
      mapperIfRegion.map(op.getResult(i), clonedOp->getResult(i));
  }

  SmallVector<Value> terminatorIfOperands;
  for (Value operand : originalTerminator->getOperands()) {
    terminatorIfOperands.push_back(mapperIfRegion.lookupOrDefault(operand));
  }
  if (terminatorIfOperands.size() > 0)
    builder.create<scf::YieldOp>(loc, terminatorIfOperands);

  // else region
  builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
  IRMapping mapperElseRegion;
  for (unsigned i = 0; i < originalFunc.getNumArguments(); ++i)
    mapperElseRegion.map(originalFunc.getArgument(i), callArgs[i]);
  for (auto &op : originalEntryBlock) {
    if (skipCloneOps.contains(&op))
      continue;
    Operation *clonedOp = builder.clone(op, mapperElseRegion);
    // load/store to scatter/gather, no dte analysis
    clonedOp->walk([&](Operation *subOp) {
      subOp->setAttr(triton::gcu::kSkipDte, builder.getBoolAttr(true));
    });
    for (unsigned i = 0; i < op.getNumResults(); ++i)
      mapperElseRegion.map(op.getResult(i), clonedOp->getResult(i));
  }

  SmallVector<Value> terminatorElseOperands;
  for (Value operand : originalTerminator->getOperands()) {
    terminatorElseOperands.push_back(mapperElseRegion.lookupOrDefault(operand));
  }
  if (terminatorElseOperands.size() > 0)
    builder.create<scf::YieldOp>(loc, terminatorElseOperands);

  // clear original ops
  SmallVector<Operation *> opsToRemove;
  for (auto &op : originalEntryBlock) {
    if (!skipCloneOps.contains(&op))
      opsToRemove.push_back(&op);
  }

  for (Operation *op : opsToRemove) {
    op->dropAllDefinedValueUses();
    op->erase();
  }

  if (originalTerminator)
    originalTerminator->setOperands(ifOp.getResults());

  LLVM_DEBUG(llvm::dbgs() << "Successfully modified original function "
                          << originalFunc.getName()
                          << " with runtime condition check\n");
  return true;
}

bool modifyFuncEntry(triton::FuncOp originalFunc, Value &condition) {
  if (originalFunc.getBody().getBlocks().size() == 1)
    return rewriteForOneBlock(originalFunc, condition);
  else
    return rewriteForBlocks(originalFunc, condition);
}

bool PtrAnalysis::preProcessEntry(ModuleOp &moduleOp, Value &condition) {
  llvm::SmallSetVector<Operation *, 8> needCloneFuncs;
  moduleOp.walk([&](triton::FuncOp funcOp) {
    funcOp.walk([&](Operation *op) {
      TypeSwitch<Operation *>(op).Case<triton::LoadOp, triton::StoreOp>(
          [&](auto matchOp) {
            needCloneFuncs.insert(funcOp.getOperation());
            return mlir::WalkResult::interrupt();
          });
    });
  });
  LLVM_DEBUG(llvm::dbgs() << "collectCloneFuncOps size:"
                          << needCloneFuncs.size() << " \n");
  for (auto func : needCloneFuncs) {
    if (auto funcOp = dyn_cast<triton::FuncOp>(func)) {
      if (!modifyFuncEntry(funcOp, condition))
        return false;
    }
  }
  LLVM_DEBUG(llvm::dbgs() << "rewriteFuncEntry success\n ");
  return true;
}

// Trace through type-cast ops (IndexCastOp, ExtSIOp, ExtUIOp, TruncIOp)
// to find the original BlockArgument. Returns nullptr if not found.
static Value traceToBlockArg(Value v) {
  while (v) {
    if (isa<BlockArgument>(v))
      return v;
    auto *defOp = v.getDefiningOp();
    if (!defOp)
      return nullptr;
    if (auto indexCast = dyn_cast<arith::IndexCastOp>(defOp))
      v = indexCast.getIn();
    else if (auto extsi = dyn_cast<arith::ExtSIOp>(defOp))
      v = extsi.getIn();
    else if (auto extui = dyn_cast<arith::ExtUIOp>(defOp))
      v = extui.getIn();
    else if (auto trunci = dyn_cast<arith::TruncIOp>(defOp))
      v = trunci.getIn();
    else
      return nullptr;
  }
  return nullptr;
}

// PtrState keeps offsets/strides as i64 since TR-69371 (4GB+ addressing), but
// the stride-0 guard still compared them as i32.  Normalize every scalar
// stride to i64 so the cmp/rem below never mix widths and never build an
// `arith.index_cast` on a non-index operand (which fails the verifier).
// Returns a null Value when the input is not a scalar integer - callers skip
// such strides.
static Value normalizeStrideToI64(OpBuilder &builder, Location loc, Value v) {
  Type ty = v.getType();
  if (auto intTy = dyn_cast<IntegerType>(ty)) {
    unsigned width = intTy.getWidth();
    if (width == 64)
      return v;
    if (width < 64)
      return builder.create<arith::ExtSIOp>(loc, builder.getI64Type(), v);
    return builder.create<arith::TruncIOp>(loc, builder.getI64Type(), v);
  }
  if (isa<IndexType>(ty))
    return builder.create<arith::IndexCastOp>(loc, builder.getI64Type(), v);
  return Value();
}

Value CheckStrideRatio(OpBuilder builder, Location loc,
                       SmallVector<SmallVector<Operation *>> &strideRatioOps,
                       DominanceInfo &dom, Operation *anchor) {
  Value CheckCondition = builder.create<arith::ConstantIntOp>(loc, 1, 1);
  for (auto ratioOps : strideRatioOps) {
    SmallVector<Value> strides;
    for (auto strideOp : ratioOps) {
      Value stride;
      if (auto blockArg = traceToBlockArg(strideOp->getResult(0))) {
        if (isa<IntegerType>(blockArg.getType()))
          stride = blockArg;
      } else if (auto constStride = dyn_cast<arith::ConstantOp>(strideOp)) {
        stride = constStride.getResult();
      }
      if (!stride)
        continue;
      // The guard is built at the function entry (after the temporary
      // condition).  Strides carried by a nested region (e.g. an scf.for
      // iter_arg) cannot be referenced there, so leave them out instead of
      // building an op that does not dominate its use.
      if (!dom.dominates(stride, anchor))
        continue;
      if (Value normalized = normalizeStrideToI64(builder, loc, stride))
        strides.push_back(normalized);
    }
    auto zero = builder.create<arith::ConstantIntOp>(loc, 0, 64);
    for (size_t i = 0; i < strides.size(); ++i) {
      for (size_t j = i + 1; j < strides.size(); ++j) {
        // auto cmp = builder.create<arith::CmpIOp>(loc,
        //           arith::CmpIPredicate::sgt, strides[i], strides[j]);
        // auto curCond = builder.create<scf::IfOp>(loc, cmp,
        // [&](OpBuilder &ifBuilder, Location loc) {
        //   auto remOp = ifBuilder.create<arith::RemSIOp>(loc, strides[i],
        //     strides[j]);
        //   auto result = ifBuilder.create<arith::CmpIOp>(loc,
        //     arith::CmpIPredicate::eq, remOp, zero);
        //   ifBuilder.create<scf::YieldOp>(loc, ValueRange{result});
        // },
        // [&](OpBuilder &elseBuilder, Location loc) {
        //   auto remOp = elseBuilder.create<arith::RemSIOp>(loc, strides[j],
        //     strides[i]);
        //   auto result = elseBuilder.create<arith::CmpIOp>(loc,
        //     arith::CmpIPredicate::eq, remOp, zero);
        //   elseBuilder.create<scf::YieldOp>(loc, ValueRange{result});
        // }).getResult(0);
        auto remOp_1 =
            builder.create<arith::RemSIOp>(loc, strides[i], strides[j]);
        auto remOp_2 =
            builder.create<arith::RemSIOp>(loc, strides[j], strides[i]);
        auto curCond = builder.create<arith::OrIOp>(
            loc,
            builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                          remOp_1, zero),
            builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                          remOp_2, zero));
        CheckCondition =
            builder.create<arith::AndIOp>(loc, CheckCondition, curCond);
      }
    }
  }
  return CheckCondition;
}

void PtrAnalysis::postProcessEntry(ModuleOp &moduleOp, Value &condition,
                                   bool bStaticCondition, bool bEnableStride0) {
  if (!condition)
    return;
  SmallVector<SmallVector<Operation *>> strideRatioOps;
  LLVM_DEBUG(llvm::dbgs() << "postProcessEntry start\n ");
  moduleOp.walk([&](triton::FuncOp funcOp) {
    Block &funcBlock = funcOp.getBody().front();
    OpBuilder builder(&funcBlock, funcBlock.begin());
    Location loc = funcOp.getLoc();
    Operation *anchor = condition.getDefiningOp();
    // preProcessEntry keeps only the last cloned function's condition; for a
    // multi-function module the anchor lives in another function and cannot
    // be extended from here.
    if (!anchor ||
        anchor->getParentOfType<triton::FuncOp>() != funcOp.getOperation())
      return;
    builder.setInsertionPointAfter(anchor);
    DominanceInfo dom(funcOp);
    Value trueCondition = builder.create<arith::ConstantIntOp>(loc, 1, 1);
    Value falseCondition = builder.create<arith::ConstantIntOp>(loc, 0, 1);
    auto zero = builder.create<arith::ConstantIntOp>(loc, 0, 64);
    if (!bStaticCondition) {
      condition.replaceAllUsesWith(falseCondition);
    } else {
      auto newCondition = trueCondition;
      if (bEnableStride0) {
        funcOp.walk([&](Operation *op) {
          TypeSwitch<Operation *>(op)
              .Case<mlir::triton::gcu::LoadOp>([&](auto LoadOp) {
                SmallVector<Operation *> loadStrideOps;
                for (auto stride : LoadOp.getStrides())
                  if (stride.getDefiningOp())
                    loadStrideOps.push_back(stride.getDefiningOp());
                if (loadStrideOps.size() > 0)
                  strideRatioOps.push_back(loadStrideOps);
              })
              .Case<mlir::triton::gcu::StoreOp>([&](auto StoreOp) {
                SmallVector<Operation *> storeStrideOps;
                for (auto stride : StoreOp.getStrides())
                  if (stride.getDefiningOp())
                    storeStrideOps.push_back(stride.getDefiningOp());
                if (storeStrideOps.size() > 0)
                  strideRatioOps.push_back(storeStrideOps);
              });
        });

        for (auto ratioOps : strideRatioOps) {
          for (auto strideOp : ratioOps) {
            if (auto blockArg = traceToBlockArg(strideOp->getResult(0))) {
              if (isa<IntegerType>(blockArg.getType()) &&
                  dom.dominates(blockArg, anchor)) {
                auto castArg = normalizeStrideToI64(builder, loc, blockArg);
                if (!castArg)
                  continue;
                auto curCondition = builder.create<arith::CmpIOp>(
                    loc, arith::CmpIPredicate::sgt, castArg, zero);
                newCondition = builder.create<arith::AndIOp>(loc, newCondition,
                                                             curCondition);
              }
            }
          }
        }
        auto checkValue =
            CheckStrideRatio(builder, loc, strideRatioOps, dom, anchor);
        newCondition =
            builder.create<arith::AndIOp>(loc, newCondition, checkValue);
      }
      condition.replaceAllUsesWith(newCondition);
    }
  });
}

} // namespace gcu
} // namespace triton
} // namespace mlir
