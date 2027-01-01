//===----------------------------------------------------------------------===//
// TODO: Pass Description
//===----------------------------------------------------------------------===//

#include "PredicateDMALayout.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "triton/Analysis/NewAnalysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/Transforms/Passes.h"

#include <climits>
#include <limits>
#include <optional>

#define DEBUG_TYPE "tritonxpu-offset-analysis"

namespace mlir {

using OffsetStateTransitionTable =
    std::map<OffsetState, std::map<OffsetState, OffsetState>>;

namespace triton {
namespace xpu {

#define GEN_PASS_DEF_TRITONXPUOFFSETANALYSIS
#include "triton/Dialect/TritonXPU/Transforms/Passes.h.inc"

struct TritonXPUOffsetAnalysisPass
    : public impl::TritonXPUOffsetAnalysisBase<TritonXPUOffsetAnalysisPass> {

public:
  using impl::TritonXPUOffsetAnalysisBase<
      TritonXPUOffsetAnalysisPass>::TritonXPUOffsetAnalysisBase;

  TritonXPUOffsetAnalysisPass() = default;
  // NOTE: the `dumpFlag` traces below print through llvm::errs(), not
  // LLVM_DEBUG. The shipped build (TritonRelBuildWithAsserts) has NDEBUG set,
  // so LLVM_DEBUG compiles to nothing and dumpFlag=1 used to be silent there --
  // exactly the build one needs the offset states from. The flag defaults to 0,
  // so a normal compile stays quiet.
  TritonXPUOffsetAnalysisPass(bool dumpFlag, unsigned bufferSize) {
    this->dumpFlag = dumpFlag;
    this->bufferSize = bufferSize;
  }

  // Program ids walked by the offset mock: the physical cluster count, plus a
  // few tiles picked for the wraps that fall outside that dense range.
  static constexpr int numMockProgramIds = 12;
  static constexpr size_t maxExtraProgramIds = 4;

  struct MockData {
    Operation *mockOp;
    int mockVal;
    SmallVector<int> mockVals;

    MockData(Operation *op, int val, SmallVector<int> &vals) {
      mockOp = op;
      mockVal = val;
      mockVals = vals;
    }

    std::string getToken() {
      std::string prefix = "";
      TypeSwitch<Operation *>(mockOp)
          .Case<arith::IndexCastOp>(
              [&](auto indexCastOp) { prefix = "index_"; })
          .Case<mlir::gpu::ThreadIdOp>(
              [&](auto threadIdOp) { prefix = "coreId_"; })
          .Case<triton::GetProgramIdOp>(
              [&](auto getProgramIdOp) { prefix = "clusterId_"; })
          .Case<triton::xpu::GM2LMOp>([&](auto gm2lmOp) { prefix = "gm2lm_"; })
          .Case<triton::xpu::GM2LMMaskOp>(
              [&](auto gm2lmOp) { prefix = "gm2lm_mask_"; });
      return prefix + std::to_string(mockVal);
    }
  };

  template <class T, std::enable_if_t<is_xpu_memory_op<T>::value, bool> = true>
  void legalizeOffset(T memoryOp) {
    Value ptr = memoryOp.getPtr();
    Operation *ptrOp = findDefOpBwd<triton::AddPtrOp>(ptr);
    if (ptrOp) {
      if (auto memAddPtrOp = dyn_cast<triton::AddPtrOp>(ptrOp)) {
        SetVector<Operation *> ptrOpChain;
        getPtrChainBwd(ptrOpChain, memAddPtrOp, memAddPtrOp);
        if (ptrOpChain.size() < 2) {
          return;
        }
        Value addIRes = memAddPtrOp.getOffset();
        OpBuilder builder(memAddPtrOp);
        auto loc = memAddPtrOp.getLoc();
        for (auto op : ptrOpChain) {
          if (auto addPtrOp = dyn_cast<triton::AddPtrOp>(op)) {
            auto addPtrDefOp = addPtrOp.getPtr().getDefiningOp();
            if (addPtrDefOp) {
              if (auto preAddPtrOp = dyn_cast<triton::AddPtrOp>(addPtrDefOp)) {
                if (getElementTypeOrSelf(addIRes).getIntOrFloatBitWidth() ==
                        32 &&
                    getElementTypeOrSelf(preAddPtrOp.getOffset())
                            .getIntOrFloatBitWidth() == 64) {
                  auto extIntOp = builder.create<arith::ExtSIOp>(
                      loc, preAddPtrOp.getOffset().getType(), addIRes);
                  auto addIOp = builder.create<arith::AddIOp>(
                      loc, preAddPtrOp.getOffset().getType(), extIntOp,
                      preAddPtrOp.getOffset());
                  addIRes = addIOp.getResult();
                } else if (getElementTypeOrSelf(addIRes)
                                   .getIntOrFloatBitWidth() == 64 &&
                           getElementTypeOrSelf(preAddPtrOp.getOffset())
                                   .getIntOrFloatBitWidth() == 32) {
                  auto extIntOp = builder.create<arith::ExtSIOp>(
                      loc, addIRes.getType(), preAddPtrOp.getOffset());
                  auto addIOp = builder.create<arith::AddIOp>(
                      loc, addIRes.getType(), addIRes, extIntOp);
                  addIRes = addIOp.getResult();
                } else {
                  auto addIOp = builder.create<arith::AddIOp>(
                      loc, addPtrOp.getOffset().getType(), addIRes,
                      preAddPtrOp.getOffset());
                  addIRes = addIOp.getResult();
                }
              } else {
                memAddPtrOp.setOperand(0, addPtrOp.getPtr());
              }
            } else {
              memAddPtrOp.setOperand(0, addPtrOp.getPtr());
            }
          }
        }
        memAddPtrOp.setOperand(1, addIRes);
      }
    }
  }

  void getPtrChainBwd(llvm::SetVector<Operation *> &opChain,
                      triton::AddPtrOp startOp, Operation *op) {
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

    if (isa<mlir::arith::ConstantOp>(op) || noDefCnt == op->getNumOperands()) {
      return;
    }

    if (auto addptrOp = dyn_cast<triton::AddPtrOp>(op)) {
      if (startOp.getResult().getType() == addptrOp.getResult().getType()) {
        getPtrChainBwd(opChain, startOp, addptrOp.getPtr().getDefiningOp());
      }
    }
    return;
  }

  void getOpChainBwdBFS(llvm::SetVector<Operation *> &opChain,
                        Operation *startOp) {
    if (!startOp) {
      return;
    }
    std::queue<Operation *> opQueue;
    opQueue.push(startOp);

    while (!opQueue.empty()) {
      Operation *currentOp = opQueue.front();
      opQueue.pop();

      if (!opChain.insert(currentOp)) {
        continue;
      }

      if (isa<triton::xpu::InterleaveOp>(currentOp) ||
          isa<triton::MakeRangeOp>(currentOp) ||
          isa<arith::ConstantOp>(currentOp) ||
          (isa<triton::xpu::GM2LMOp, triton::xpu::GM2LMMaskOp>(currentOp) &&
           currentOp != startOp)) {
        continue;
      }

      if (isa<triton::xpu::LoadOp>(currentOp)) {
        opQueue.push(currentOp->getOperands()[0].getDefiningOp());
        continue;
      }

      for (auto operand : currentOp->getOperands()) {
        if (Operation *operandOp = operand.getDefiningOp()) {
          opQueue.push(operandOp);
        }
      }
    }
  }

  llvm::SetVector<Operation *>
  sortByLine(llvm::SetVector<Operation *> &opChain) {
    auto compareOpsByLine = [&](mlir::Operation *op1, mlir::Operation *op2) {
      return op2Line[op1] > op2Line[op2];
    };

    llvm::SmallVector<Operation *> opChainVec;
    for (auto op : opChain) {
      opChainVec.emplace_back(op);
    }
    llvm::sort(opChainVec, compareOpsByLine);
    llvm::SetVector<Operation *> sortedOpChain;
    for (auto op : opChainVec) {
      sortedOpChain.insert(op);
    }
    return sortedOpChain;
  }

  void dumpOpChain(SetVector<Operation *> &opChain) {
    for (auto it = opChain.rbegin(), eit = opChain.rend(); it != eit; ++it) {
      Operation *op = *it;
      if (op)
        op->dump();
    }
  }

  // Constant integer behind `v`, either a scalar or a splatted tensor. 0 when
  // `v` is not a constant.
  int64_t getConstIntVal(Value v) {
    auto constOp = v.getDefiningOp<arith::ConstantOp>();
    if (!constOp)
      return 0;
    if (auto splatAttr = dyn_cast<SplatElementsAttr>(constOp.getValue()))
      return splatAttr.getSplatValue<APInt>().getSExtValue();
    if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue()))
      return intAttr.getInt();
    return 0;
  }

  // True when `v` is the program id itself, up to the casts that may wrap it.
  // Deliberately not transitive: an index rebuilt from the program id (e.g.
  // `(pid * tile + lane) / D`) is scaled by a stride of the tensor, not by the
  // distance between two program ids.
  bool isProgramId(Value v) {
    Operation *op = v.getDefiningOp();
    while (op && isa<arith::IndexCastOp, arith::ExtSIOp, arith::TruncIOp>(op))
      op = op->getOperand(0).getDefiningOp();
    return op && isa<triton::GetProgramIdOp>(op);
  }

  // Linear-index distance between two consecutive program ids: the constant the
  // program id is scaled by in `pid * tile_size + tl.arange(0, tile_size)`, or
  // the range width when that multiply is not a constant.
  int64_t getProgramIdStride(const SetVector<Operation *> &opChain) {
    int64_t rangeSpan = 0;
    for (auto *op : opChain) {
      if (auto rangeOp = dyn_cast<triton::MakeRangeOp>(op))
        rangeSpan =
            std::max<int64_t>(rangeSpan, rangeOp.getEnd() - rangeOp.getStart());
    }
    for (auto *op : opChain) {
      auto mulOp = dyn_cast<arith::MulIOp>(op);
      if (!mulOp)
        continue;
      int64_t scale = getConstIntVal(mulOp.getRhs());
      Value scaled = mulOp.getLhs();
      if (scale == 0) {
        scale = getConstIntVal(mulOp.getLhs());
        scaled = mulOp.getRhs();
      }
      if (scale > 0 && isProgramId(scaled))
        return scale;
    }
    return rangeSpan;
  }

  // Linear-index positions where a multi-dimensional index reconstruction can
  // break the offset sequence. `i = (idx / D) % C` holds still for D
  // consecutive indices, so the offsets it feeds can only jump at a multiple of
  // D -- or of D * C, where the next dimension out advances.
  SmallVector<int64_t> getWrapPeriods(const SetVector<Operation *> &opChain) {
    SmallVector<int64_t> periods;
    for (auto *op : opChain) {
      if (!isa<arith::DivSIOp, arith::RemSIOp>(op))
        continue;
      int64_t modulus = getConstIntVal(op->getOperand(1));
      if (modulus <= 1)
        continue;
      // Divisors already applied to the value this op consumes: the index
      // reconstruction divides the linear index down one dimension at a time.
      int64_t divisor = 1;
      Operation *lhsOp = op->getOperand(0).getDefiningOp();
      while (auto divOp = dyn_cast_or_null<arith::DivSIOp>(lhsOp)) {
        int64_t step = getConstIntVal(divOp.getRhs());
        if (step <= 1)
          break;
        divisor *= step;
        lhsOp = divOp.getLhs().getDefiningOp();
      }
      periods.emplace_back(divisor);
      periods.emplace_back(divisor * modulus);
    }
    return periods;
  }

  SmallVector<MockData> getMockDataItems(SetVector<Operation *> opChain) {
    // The mocked program ids cover the physical cluster count, so the sampled
    // linear index only reaches numMockProgramIds * <program id stride>. The
    // launcher wraps the kernel in a cluster loop, which makes
    // tt.get_program_id the *logical* tile id, so a wider grid can wrap an
    // index reconstruction outside that window: every sampled tile then looks
    // perfectly continuous and the gm2lm burst keeps reading past the wrap
    // instead of restarting at the row the wrap points at. Sample the tiles
    // that hold such a wrap too.
    auto getExtraProgramIdMockVals = [&]() {
      SmallVector<int> extraVals;
      int64_t pidStride = getProgramIdStride(opChain);
      if (pidStride <= 0)
        return extraVals;
      // Keep the mocked offsets far away from the int32 the mock walks them in.
      int64_t maxPeriod = std::numeric_limits<int32_t>::max() / 4;
      for (int64_t period : getWrapPeriods(opChain)) {
        if (period <= 0 || period > maxPeriod)
          continue;
        int pid = period / pidStride;
        if (pid < numMockProgramIds || llvm::is_contained(extraVals, pid))
          continue; // already sampled by the dense range below
        extraVals.emplace_back(pid);
        if (extraVals.size() == maxExtraProgramIds)
          break;
      }
      llvm::sort(extraVals);
      return extraVals;
    };

    auto getProgramIdMockVals = [&]() {
      SmallVector<int> mockVals(numMockProgramIds);
      std::iota(mockVals.begin(), mockVals.end(), 0);
      for (int extraVal : getExtraProgramIdMockVals())
        mockVals.emplace_back(extraVal);
      return mockVals;
    };

    auto getNumProgramsMockVals = []() {
      SmallVector<int> mockVals(1, 1);
      return mockVals;
    };

    auto getThreadIdMockVals = []() {
      SmallVector<int> mockVals(/*core_num*/ 64);
      std::iota(mockVals.begin(), mockVals.end(), 0);
      return mockVals;
    };

    auto getIndexMockVals = [](Operation *indexCastOp) {
      // Get forOp
      Value arg = indexCastOp->getOperand(0); // only have one operand
      BlockArgument blockArg = mlir::dyn_cast<BlockArgument>(arg);
      Block *block = blockArg.getOwner();
      auto forOp = cast<scf::ForOp>(block->getParentOp());

      // Get Induction Vars
      auto lowerBoundOp =
          forOp.getLowerBound().getDefiningOp<arith::ConstantOp>();
      auto stepOp = forOp.getStep().getDefiningOp<arith::ConstantOp>();
      auto upperBoundOp =
          forOp.getUpperBound().getDefiningOp<arith::ConstantOp>();

      // Get mockVals
      SmallVector<int> mockVals;
      if (lowerBoundOp && stepOp && upperBoundOp) {
        auto lowerBoundVal = mlir::cast<IntegerAttr>(lowerBoundOp.getValue())
                                 .getValue()
                                 .getZExtValue();
        auto stepVal = mlir::cast<IntegerAttr>(stepOp.getValue())
                           .getValue()
                           .getZExtValue();
        auto upperBoundVal = mlir::cast<IntegerAttr>(upperBoundOp.getValue())
                                 .getValue()
                                 .getZExtValue();

        for (auto i = lowerBoundVal; i < upperBoundVal; i += stepVal)
          mockVals.emplace_back(i);
      }

      return mockVals;
    };

    auto getGM2LMOpMockVals = []() {
      SmallVector<int> mockVals(1, 1);
      return mockVals;
    };

    SmallVector<MockData> mockDataItems;
    for (auto it = opChain.rbegin(), eit = opChain.rend(); it != eit; ++it) {
      TypeSwitch<Operation *>(*it)
          .Case<arith::IndexCastOp>([&](auto indexCastOp) {
            SmallVector<int> mockVals = getIndexMockVals(indexCastOp);
            mockDataItems.emplace_back(MockData(indexCastOp, 0, mockVals));
          })
          .Case<mlir::gpu::ThreadIdOp>([&](auto threadIdOp) {
            SmallVector<int> mockVals = getThreadIdMockVals();
            mockDataItems.emplace_back(MockData(threadIdOp, 0, mockVals));
          })
          .Case<triton::GetProgramIdOp>([&](auto getProgramIdOp) {
            SmallVector<int> mockVals = getProgramIdMockVals();
            mockDataItems.emplace_back(MockData(getProgramIdOp, 0, mockVals));
          })
          .Case<triton::GetNumProgramsOp>([&](auto getNumProgramsOp) {
            SmallVector<int> mockVals = getNumProgramsMockVals();
            mockDataItems.emplace_back(MockData(getNumProgramsOp, 0, mockVals));
          })
          .Case<triton::xpu::GM2LMOp>([&](auto gm2lmOp) {
            SmallVector<int> mockVals = getGM2LMOpMockVals();
            mockDataItems.emplace_back(MockData(gm2lmOp, 0, mockVals));
          })
          .Case<triton::xpu::GM2LMMaskOp>([&](auto gm2lmOp) {
            SmallVector<int> mockVals = getGM2LMOpMockVals();
            mockDataItems.emplace_back(MockData(gm2lmOp, 0, mockVals));
          });
    }
    return mockDataItems;
  };

  SmallVector<int>
  constOpCalFunc(arith::ConstantOp op,
                 DenseMap<Operation *, SmallVector<int>> &op2OffsetVal) {
    auto type = op.getResult().getType();
    int intValue;

    if (auto tensorType = mlir::dyn_cast<RankedTensorType>(type)) { // tensor
      auto shape = tensorType.getShape();
      unsigned rank = shape.size();
      unsigned numElems = shape[rank - 1];

      auto denseAttr = mlir::dyn_cast<DenseElementsAttr>(op.getValue());

      auto elementType = tensorType.getElementType();
      if (elementType.isF32()) {
        intValue = *denseAttr.getValues<float>().begin();
      } else if (elementType.isInteger(32)) {
        intValue = *denseAttr.getValues<int32_t>().begin();
      } else if (elementType.isInteger(64)) {
        intValue = *denseAttr.getValues<int64_t>().begin();
      } else if (elementType.isInteger(1)) {
        intValue = *denseAttr.getValues<bool>().begin();
      } else {
        llvm_unreachable(
            "[Offset Analysis] Unsupported Element Type in ConstOp");
      }

      return SmallVector<int>(numElems, intValue);
    }

    if (type.isF32()) {
      auto doubleVal = mlir::cast<FloatAttr>(op.getValue()).getValueAsDouble();
      intValue = static_cast<int>(doubleVal);
    } else {
      intValue =
          mlir::cast<IntegerAttr>(op.getValue()).getValue().getZExtValue();
    }

    return SmallVector<int>(1, intValue);
  }

  SmallVector<int>
  indexCastOpCalFunc(arith::IndexCastOp op,
                     DenseMap<Operation *, SmallVector<int>> &op2OffsetVal,
                     int mockVal = 0) {
    return SmallVector<int>(1, mockVal);
  }

  SmallVector<int>
  threadIdOpCalFunc(mlir::gpu::ThreadIdOp op,
                    DenseMap<Operation *, SmallVector<int>> &op2OffsetVal,
                    int mockVal = 0) {
    return SmallVector<int>(1, mockVal);
  }

  SmallVector<int>
  getProgramIdOpCalFunc(triton::GetProgramIdOp op,
                        DenseMap<Operation *, SmallVector<int>> &op2OffsetVal,
                        int mockVal = 0) {
    return SmallVector<int>(1, mockVal);
  }

  SmallVector<int>
  xpuGm2lmOpCalFunc(triton::xpu::GM2LMOp op,
                    DenseMap<Operation *, SmallVector<int>> &op2OffsetVal,
                    int mockVal = 0) {

    auto offsetState = static_cast<OffsetState>(op.getOffsetState());
    int32_t op_lrie = op.getLrie();
    assert((offsetState == OffsetState::DiscreteSame || op_lrie > 1) &&
           "Mocked GM2LMOp must be DiscreteSame");

    auto result = op.getResult();
    auto resTy = mlir::dyn_cast<RankedTensorType>(result.getType());
    auto resShape = resTy.getShape();
    unsigned numElems = resShape[resShape.size() - 1];

    return SmallVector<int>(numElems, mockVal);
  }

  SmallVector<int>
  xpuGm2lmmaskOpCalFunc(triton::xpu::GM2LMMaskOp op,
                        DenseMap<Operation *, SmallVector<int>> &op2OffsetVal,
                        int mockVal = 0) {

    auto offsetState = static_cast<OffsetState>(op.getOffsetState());
    int32_t op_lrie = op.getLrie();
    assert((offsetState == OffsetState::DiscreteSame || op_lrie > 1) &&
           "Mocked GM2LMOp must be DiscreteSame");

    auto result = op.getResult();
    auto resTy = mlir::dyn_cast<RankedTensorType>(result.getType());
    auto resShape = resTy.getShape();
    unsigned numElems = resShape[resShape.size() - 1];

    return SmallVector<int>(numElems, mockVal);
  }

  SmallVector<int>
  xpuLoadOpCalFunc(triton::xpu::LoadOp op,
                   DenseMap<Operation *, SmallVector<int>> &op2OffsetVal,
                   int mockVal = 0) {
    auto ptr = op.getPtr();
    auto ptrOp = ptr.getDefiningOp();
    return op2OffsetVal[ptrOp];
  }

  SmallVector<int>
  makeRangeOpCalFunc(triton::MakeRangeOp op,
                     DenseMap<Operation *, SmallVector<int>> &op2OffsetVal) {

    auto start = op.getStart();
    auto end = op.getEnd();

    SmallVector<int> res;
    for (size_t i = start; i < end; ++i) {
      res.push_back(i);
    }
    return res;
  }

  SmallVector<int>
  splatOpCalFunc(triton::SplatOp op,
                 DenseMap<Operation *, SmallVector<int>> &op2OffsetVal) {

    auto operand = op.getOperand();
    Operation *operandOp;
    SmallVector<int> prevValue;
    if (mlir::isa<BlockArgument>(operand)) {
      prevValue.push_back(0);
    } else {
      operandOp = operand.getDefiningOp();
      assert(operandOp && op2OffsetVal.find(operandOp) != op2OffsetVal.end() &&
             "Operands must be present in op2OffsetVal map");
      prevValue = op2OffsetVal[operandOp];
    }

    assert(prevValue.size() == 1 && "[splatOpCalFunc] Only support 1->N splat");

    auto src = op.getSrc();
    auto res = op.getResult();
    auto srcTy = mlir::dyn_cast<RankedTensorType>(src.getType());
    auto resTy = mlir::dyn_cast<RankedTensorType>(res.getType());
    auto resShape = resTy.getShape();

    unsigned rank = resShape.size();
    unsigned numElems = resShape[rank - 1];

    return SmallVector<int>(numElems, prevValue[0]);
  }

  SmallVector<int>
  expandDimsOpCalFunc(triton::ExpandDimsOp op,
                      DenseMap<Operation *, SmallVector<int>> &op2OffsetVal) {

    auto operand = op.getOperand();
    auto operandOp = operand.getDefiningOp();
    assert(operandOp && op2OffsetVal.find(operandOp) != op2OffsetVal.end() &&
           "Operands must be present in op2OffsetVal map");

    auto src = op.getSrc();
    auto res = op.getResult();
    auto srcTy = mlir::dyn_cast<RankedTensorType>(src.getType());
    auto resTy = mlir::dyn_cast<RankedTensorType>(res.getType());
    auto srcShape = srcTy.getShape();
    auto resShape = resTy.getShape();

    if (srcShape.size() == 1 && resShape.size() == 2 &&
        resShape[resShape.size() - 1] == 1) { // xmask make_range
      return SmallVector<int>(1, 0);
    }

    return op2OffsetVal[operandOp];
  }

  // std::nullopt means "this broadcast shape cannot be expanded here", which is
  // an analysis gap on valid IR, not a malformed module.
  std::optional<SmallVector<int>>
  broadcastOpCalFunc(triton::xpu::BroadcastOp op,
                     DenseMap<Operation *, SmallVector<int>> &op2OffsetVal) {

    auto operand = op.getOperand();
    auto operandOp = operand.getDefiningOp();
    assert(operandOp && op2OffsetVal.find(operandOp) != op2OffsetVal.end() &&
           "Operands must be present in op2OffsetVal map");

    auto src = op.getSrc();
    auto res = op.getResult();
    auto srcTy = mlir::dyn_cast<RankedTensorType>(src.getType());
    auto resTy = mlir::dyn_cast<RankedTensorType>(res.getType());
    auto srcShape = srcTy.getShape();
    auto resShape = resTy.getShape();

    if (!srcTy && resTy) { // [f32 -> 1xf32]
      unsigned numElems = resShape[resShape.size() - 1];
      assert(op2OffsetVal[operandOp].size() == 1 &&
             "[broadcastOpCalFunc] Error Input Shape [f32 -> "
             "1xf32]");
      return SmallVector<int>(numElems, op2OffsetVal[operandOp][0]);
    }

    if (srcShape.size() != resShape.size()) {
      return op2OffsetVal[operandOp];
    }

    int broadNum = 0;
    for (size_t i = 0; i < srcShape.size(); ++i) {
      if (srcShape[i] != resShape[i]) {
        if (++broadNum > 1) { // [1x1xf32 -> NxNxf32]
          // TTX_BroadcastOp allows widening several size-1 dims at once, so
          // this is valid IR the mock just cannot expand.
          return std::nullopt;
        }
      }
    }

    for (size_t i = 0; i < srcShape.size(); ++i) {
      if (srcShape[i] != resShape[i]) {
        if (srcShape[i] == 1) { // [1xNxf32 -> MxNxf32] or [Mx1xf32 -> MxNxf32]
          unsigned numElems = resShape[resShape.size() - 1];
          if (i == srcShape.size() - 1) {
            SmallVector<int> res;
            for (int v : op2OffsetVal[operandOp])
              res.append(numElems, v);
            return res;
          } else {
            return op2OffsetVal[operandOp];
          }
        } else { // [1x2xf32 -> 1xNxf32]
          // Widening a non-1 dim breaks TTX_BroadcastOp's own contract; the op
          // verifier is the right place to reject it, so only bail out here.
          return std::nullopt;
        }
      }
    }

    return op2OffsetVal[operandOp];
  }

  SmallVector<int> xpuConvertLayoutOpCalFunc(
      triton::xpu::ConvertLayoutOp op,
      DenseMap<Operation *, SmallVector<int>> &op2OffsetVal) {

    auto operand = op.getOperand();
    auto operandOp = operand.getDefiningOp();
    assert(operandOp && op2OffsetVal.find(operandOp) != op2OffsetVal.end() &&
           "Operands must be present in op2OffsetVal map");

    return op2OffsetVal[operandOp];
  }

  template <typename T>
  SmallVector<int>
  unaryOpCalFunc(T op, DenseMap<Operation *, SmallVector<int>> &op2OffsetVal) {
    auto operand = op.getOperand();

    auto unaryOp = operand.getDefiningOp();
    if (!unaryOp) {
      LLVM_DEBUG(llvm::dbgs() << "Operand Must Be Defined by Operations\n");
      findUnsupportedOp = true;
      return {};
    }
    assert(op2OffsetVal.find(unaryOp) != op2OffsetVal.end() &&
           "Operand Must Be Present in op2OffsetVal map");

    SmallVector<int> operandVal = op2OffsetVal[unaryOp];

    SmallVector<int> res;
    if constexpr (std::is_same_v<T, arith::ExtSIOp>) {
      for (size_t i = 0; i < operandVal.size(); ++i) {
        res.push_back(operandVal[i]);
      }
    } else {
      llvm_unreachable("Unknown binOpCalFunc Type");
    }
    return res;
  }

  template <typename T>
  SmallVector<int>
  binOpCalFunc(T op, DenseMap<Operation *, SmallVector<int>> &op2OffsetVal) {
    auto operands = op.getOperands();
    assert(operands.size() == 2 &&
           "Expected binary operation with two operands");

    auto lhsOp = operands[0].getDefiningOp();
    auto rhsOp = operands[1].getDefiningOp();
    if (!lhsOp || !rhsOp) {
      findUnsupportedOp = true;
      return {};
    }
    assert(op2OffsetVal.find(lhsOp) != op2OffsetVal.end() &&
           op2OffsetVal.find(rhsOp) != op2OffsetVal.end() &&
           "Operands must be present in op2OffsetVal map");

    SmallVector<int> lhs = op2OffsetVal[lhsOp];
    SmallVector<int> rhs = op2OffsetVal[rhsOp];
    if (lhs.size() != rhs.size()) {
      LLVM_DEBUG(llvm::dbgs() << "lhs.size(): " << lhs.size()
                              << "/ rhs.size(): " << rhs.size() << "\n");
      // TODO: Define consistent sample domains for uniform offset expressions.
      findUnsupportedOp = true;
      return {};
    }

    SmallVector<int> res;
    if constexpr (std::is_same_v<T, arith::AddIOp>) {
      for (size_t i = 0; i < lhs.size(); ++i) {
        res.push_back(lhs[i] + rhs[i]);
      }
    } else if constexpr (std::is_same_v<T, arith::SubIOp>) {
      for (size_t i = 0; i < lhs.size(); ++i) {
        res.push_back(lhs[i] - rhs[i]);
      }
    } else if constexpr (std::is_same_v<T, arith::DivSIOp>) {
      for (size_t i = 0; i < lhs.size(); ++i) {
        if (rhs[i] == 0) {
          LLVM_DEBUG(llvm::dbgs()
                     << "Div 0, Return OffsetState::Unknown for Protection\n");
          findUnsupportedOp = true;
          return {};
        }
        res.push_back(lhs[i] / rhs[i]);
      }
    } else if constexpr (std::is_same_v<T, arith::MulIOp>) {
      for (size_t i = 0; i < lhs.size(); ++i) {
        res.push_back(lhs[i] * rhs[i]);
      }
    } else if constexpr (std::is_same_v<T, arith::RemSIOp>) {
      for (size_t i = 0; i < lhs.size(); ++i) {
        if (rhs[i] == 0) {
          LLVM_DEBUG(llvm::dbgs()
                     << "Rem 0, Return OffsetState::Unknown for Protection\n");
          findUnsupportedOp = true;
          return {};
        }
        res.push_back(lhs[i] % rhs[i]);
      }
    } else {
      llvm_unreachable("Unknown binOpCalFunc Type");
    }
    return res;
  }

  SmallVector<int> getOffset(const SetVector<Operation *> &opChain,
                             Operation *offsetDefineOp,
                             const SmallVector<MockData> &mockDataItems) {
    auto hasDynamicInput = [](Operation *op) -> bool {
      for (auto operand : op->getOperands()) {
        if (mlir::isa<BlockArgument>(operand)) {
          return true;
        }
        auto operandOp = operand.getDefiningOp();
        if (!operandOp) {
          return true;
        }
      }
      return false;
    };

    bool findGM2LMOp =
        llvm::find_if(opChain, [](Operation *op) {
          if (auto gm2lmOp = dyn_cast<triton::xpu::GM2LMOp>(op)) {
            auto offsetState =
                static_cast<OffsetState>(gm2lmOp.getOffsetState());
            // We can mock DiscreteSame OffsetState
            return offsetState != OffsetState::DiscreteSame;
          } else if (auto gm2lmOp = dyn_cast<triton::xpu::GM2LMMaskOp>(op)) {
            auto offsetState =
                static_cast<OffsetState>(gm2lmOp.getOffsetState());
            // We can mock DiscreteSame OffsetState
            return offsetState != OffsetState::DiscreteSame;
          }
          return false;
        }) != opChain.end();

    // Step 1. Pruning
    if (opChain.empty() || findGM2LMOp)
      return {};

    // Step 2. collect mock value
    DenseMap<Operation *, int> op2MockVal;
    for (auto mockData : mockDataItems)
      op2MockVal[mockData.mockOp] = mockData.mockVal;

    // Step 3. get offset result
    DenseMap<Operation *, SmallVector<int>> op2OffsetVal;
    for (auto it = opChain.rbegin(), eit = opChain.rend(); it != eit; ++it) {
      if (op2OffsetVal.find(*it) == op2OffsetVal.end()) {
        TypeSwitch<Operation *>(*it)
            .Case<arith::IndexCastOp>([&](auto indexCastOp) {
              auto mockVal = op2MockVal[indexCastOp];
              op2OffsetVal[indexCastOp] =
                  indexCastOpCalFunc(indexCastOp, op2OffsetVal, mockVal);
            })
            .Case<mlir::gpu::ThreadIdOp>([&](auto threadIdOp) {
              auto mockVal = op2MockVal[threadIdOp];
              op2OffsetVal[threadIdOp] =
                  threadIdOpCalFunc(threadIdOp, op2OffsetVal, mockVal);
            })
            .Case<triton::GetProgramIdOp>([&](auto getProgramIdOp) {
              auto mockVal = op2MockVal[getProgramIdOp];
              op2OffsetVal[getProgramIdOp] =
                  getProgramIdOpCalFunc(getProgramIdOp, op2OffsetVal, mockVal);
            })
            .Case<triton::GetNumProgramsOp>([&](auto getNumProgramsOp) {
              auto mockVal = op2MockVal[getNumProgramsOp];
              op2OffsetVal[getNumProgramsOp] = SmallVector<int>(1, mockVal);
            })
            .Case<triton::xpu::GM2LMOp>([&](auto xpuGm2lmOp) {
              auto mockVal = op2MockVal[xpuGm2lmOp];
              op2OffsetVal[xpuGm2lmOp] =
                  xpuGm2lmOpCalFunc(xpuGm2lmOp, op2OffsetVal, mockVal);
            })
            .Case<triton::xpu::GM2LMMaskOp>([&](auto xpuGm2lmOp) {
              auto mockVal = op2MockVal[xpuGm2lmOp];
              op2OffsetVal[xpuGm2lmOp] =
                  xpuGm2lmmaskOpCalFunc(xpuGm2lmOp, op2OffsetVal, mockVal);
            })
            .Case<triton::xpu::LoadOp>([&](auto xpuLoadOp) {
              auto mockVal = op2MockVal[xpuLoadOp];
              op2OffsetVal[xpuLoadOp] =
                  xpuLoadOpCalFunc(xpuLoadOp, op2OffsetVal, mockVal);
            })
            .Case<arith::ConstantOp>([&](auto constOp) {
              op2OffsetVal[constOp] = constOpCalFunc(constOp, op2OffsetVal);
            })
            .Case<ARITH_PTR_UNARY_OP>([&](auto unaryOp) {
              op2OffsetVal[unaryOp] = unaryOpCalFunc(unaryOp, op2OffsetVal);
            })
            .Case<ARITH_PTR_BINARY_OP>([&](auto binOp) {
              op2OffsetVal[binOp] = binOpCalFunc(binOp, op2OffsetVal);
            })
            .Case<triton::MakeRangeOp>([&](auto makeRangeOp) {
              op2OffsetVal[makeRangeOp] =
                  makeRangeOpCalFunc(makeRangeOp, op2OffsetVal);
            })
            .Case<triton::SplatOp>([&](auto splatOp) {
              auto operand = splatOp.getOperand();
              if (mlir::isa<BlockArgument>(operand)) {
                bool usedInMul = false;
                for (auto user : splatOp.getResult().getUsers()) {
                  if (isa<arith::MulIOp>(user)) {
                    usedInMul = true;
                    break;
                  }
                }
                if (usedInMul) {
                  findUnsupportedOp = true;
                  return;
                }
              } else if (hasDynamicInput(splatOp)) {
                findUnsupportedOp = true;
                return;
              }
              op2OffsetVal[splatOp] = splatOpCalFunc(splatOp, op2OffsetVal);
            })
            .Case<triton::ExpandDimsOp>([&](auto expandDimsOp) {
              op2OffsetVal[expandDimsOp] =
                  expandDimsOpCalFunc(expandDimsOp, op2OffsetVal);
            })
            .Case<triton::xpu::BroadcastOp>([&](auto broadcastOp) {
              if (hasDynamicInput(broadcastOp)) {
                findUnsupportedOp = true;
                return;
              }
              auto offsetVal = broadcastOpCalFunc(broadcastOp, op2OffsetVal);
              if (!offsetVal) {
                findUnsupportedOp = true;
                return;
              }
              op2OffsetVal[broadcastOp] = *offsetVal;
            })
            .Case<triton::xpu::ConvertLayoutOp>([&](auto convertLayoutOp) {
              op2OffsetVal[convertLayoutOp] =
                  xpuConvertLayoutOpCalFunc(convertLayoutOp, op2OffsetVal);
            })
            .Default([&](auto &op) {
              findUnsupportedOp = true;
              LLVM_DEBUG(llvm::dbgs()
                         << "[OffsetState]: Unsupported Operation Type: "
                         << op->getName().getStringRef()
                         << ". Return OffsetState::Unknown for Protection.\n");
            });
        if (findUnsupportedOp) {
          return {};
        }
      }
    }

    assert(op2OffsetVal.find(offsetDefineOp) != op2OffsetVal.end() &&
           "Operands Must Be Present in op2OffsetVal Map\n");

    SmallVector<int> res = op2OffsetVal[offsetDefineOp];
    return res;
  }

  void getAllOffset(
      std::unordered_map<std::string, SmallVector<int>> &allOffsetResults,
      SmallVector<std::string> &sortedTokens,
      SmallVector<MockData> &mockDataItems, size_t curOpIndex,
      std::string token, Operation *offsetDefineOp,
      const SetVector<Operation *> &opChain) {

    if (curOpIndex == mockDataItems.size()) {
      sortedTokens.emplace_back(token);
      allOffsetResults[token] =
          getOffset(opChain, offsetDefineOp, mockDataItems);
      return;
    }

    for (int val : mockDataItems[curOpIndex].mockVals) {
      mockDataItems[curOpIndex].mockVal = val;
      getAllOffset(allOffsetResults, sortedTokens, mockDataItems,
                   curOpIndex + 1,
                   token + mockDataItems[curOpIndex].getToken() + "-",
                   offsetDefineOp, opChain);
    }
  }

  OffsetState memoryStateTransfer(const OffsetState &state1,
                                  const OffsetState &state2) {
    auto state1_it = offsetstate_transition_table.find(state1);
    if (state1_it != offsetstate_transition_table.end()) {
      auto state2_it = state1_it->second.find(state2);
      if (state2_it != state1_it->second.end()) {
        return state2_it->second;
      }
    }
    llvm_unreachable("Invalid OffsetState Transition");
    return OffsetState::Unknown;
  }

  OffsetState checkOffset(const SmallVector<int> &res,
                          const unsigned &numElems) {

    auto isEquallyStride = [](const SmallVector<int> &res,
                              size_t numElems) -> bool {
      int step = res[1] - res[0];
      for (size_t start = 0; start < res.size(); start += numElems) {
        for (size_t i = 2; i < numElems; ++i) {
          if (start + i < res.size())
            if ((res[start + i] - res[start + i - 1]) != step) {
              return false;
            }
        }
      }
      return true;
    };

    if (numElems == 1 || res.empty())
      return OffsetState::Unknown;

    SmallVector<int> offsets(res.size());
    bool multiBank = false;
    for (size_t start = 0; start < res.size(); start += numElems) {
      for (size_t i = 0; i < numElems; ++i) {
        if (start + i < res.size()) {
          offsets[start + i] = res[start + i] - res[start];
          // check online
          if (offsets[start + i] >= numElems) {
            multiBank = true;
          }
          if (offsets[start + i] < 0) {
            LLVM_DEBUG(llvm::dbgs()
                       << "[OffsetState]: The 0th Address Is Not the Beginning "
                          "of the Bank.\n");
            fixedStride = INT32_MIN;
            return OffsetState::Unknown;
          }
        }
      }
    }

    if (multiBank) {
      if (isEquallyStride(res, numElems)) {
        fixedStride = res[1] - res[0];
        LLVM_DEBUG(llvm::dbgs()
                   << "[OffsetState]: Addresses Are Not in the Same Bank, "
                      "but Have Fixed Stride-"
                   << fixedStride << ".\n");
        return OffsetState::Unknown;
      } else {
        LLVM_DEBUG(llvm::dbgs()
                   << "[OffsetState]: Addresses Are Not in the Same Bank.\n");
        fixedStride = INT32_MIN;
        return OffsetState::Unknown;
      }
    }

    bool hasDiscreateSame = false;
    bool hasDiscrete = false;
    for (size_t start = 0; start < res.size(); start += numElems) {
      SmallVector<int> coreOffset;
      for (size_t i = 0; i < numElems; ++i) {
        if (start + i < res.size()) {
          if (offsets[start + i] != 0 && offsets[start + i] != i)
            return OffsetState::Discrete;

          coreOffset.push_back(offsets[start + i]);
        }
      }
      auto allZeros = std::all_of(coreOffset.begin(), coreOffset.end(),
                                  [](int num) { return num == 0; });
      if (allZeros) {
        hasDiscreateSame = true;
      } else {
        hasDiscrete = true;
      }
    }

    if (hasDiscreateSame && hasDiscrete)
      return OffsetState::Discrete;

    fixedStride = res[1] - res[0];
    return offsets[1] == 1 ? OffsetState::Continuous
                           : OffsetState::DiscreteSame;
  }

  void lrieDiscreteSameAnalysis(const SmallVector<int> &res) {
    analysisFlag = true;

    if (res.size() == 0)
      return;

    SmallVector<int> seq_lens;

    auto getSeqLens = [&]() {
      int cur_val = res[0];
      int count = 1;

      for (size_t i = 1; i < res.size(); ++i) {
        if (res[i] == cur_val) {
          ++count;
        } else {
          seq_lens.push_back(count);
          cur_val = res[i];
          count = 1;
        }
      }
      seq_lens.push_back(count);
    };
    // Step 1. Get All Same Sequence Lengths
    getSeqLens();

    // for (int i = 0; i < seq_lens.size(); ++i) {
    //   LLVM_DEBUG(llvm::dbgs()
    //              << "seq_lens[" << i << "]: " << seq_lens[i] << "\n");
    // }

    // Step 2. Get Sequence Lengths' GCD
    auto gcd = [](int a, int b) {
      while (b != 0) {
        int t = b;
        b = a % b;
        a = t;
      }
      return a;
    };

    lrie = seq_lens[0];
    for (size_t i = 1; i < seq_lens.size(); i++) {
      lrie = gcd(lrie, seq_lens[i]);
      if (lrie == 1)
        break;
    }

    lrie = gcd(bufferSize, lrie);

    if (dumpFlag && lrie > 1) {
      llvm::errs() << "lrie: " << lrie << "\n";
    }

    return;
  }

  OffsetState locallyContinity(
      std::unordered_map<std::string, SmallVector<int>> &allOffsetResults,
      SmallVector<std::string> &sortedTokens, const int64_t numElems) {

    auto isLocallyContinuous = [](const SmallVector<int> &res,
                                  const int64_t numElems, int64_t &rowLen,
                                  int64_t &rowStride) -> bool {
      if (res.size() < 2) {
        return false;
      }
      int64_t step = res[1] - res[0];
      if (step != 1) {
        return false;
      }
      int64_t currRowLen = 2;
      int64_t currRowStride = 1;
      bool isFirst = true;
      const int64_t base = res[0];
      auto gcd = [](int64_t a, int64_t b) {
        while (b != 0) {
          int64_t t = b;
          b = a % b;
          a = t;
        }
        return a;
      };
      for (int64_t i = 2; i < res.size(); i++) {
        if (res[i] < base) {
          rowLen = -1;
          return false;
        }
        if (res[i] - res[i - 1] == 1) {
          currRowLen++;
        } else {
          currRowStride = res[i] - res[i - 1] + currRowLen - 1;
          if (currRowStride < 0) {
            rowStride = -1;
            rowLen = gcd(rowLen, currRowLen);
            currRowLen = 1;
            currRowStride = 1;
            continue;
          }

          if (isFirst) {
            rowLen = currRowLen;
            rowStride = currRowStride;
            isFirst = false;
          } else {
            if (rowStride == -1 && currRowStride % rowLen != 0) {
              rowLen = -1;
              return false;
            }
            if (currRowStride != rowStride) {
              rowStride = -1;
            }
            rowLen = gcd(rowLen, currRowLen);
          }
          currRowLen = 1;
          currRowStride = 1;
        }
      }
      bool _isLocallyContinuous = false;
      if (rowLen >= 2 && rowLen % numElems != 0) {
        _isLocallyContinuous = true;
      }
      return _isLocallyContinuous;
    };

    SmallVector<int> _allOffsets;
    for (auto token : sortedTokens) {
      for (auto offset : allOffsetResults[token]) {
        _allOffsets.emplace_back(offset);
      }
    }
    if (isLocallyContinuous(_allOffsets, numElems, rowLen, rowStride)) {
      LLVM_DEBUG(
          llvm::dbgs()
          << "[OffsetState]: The Address is Locally Continuous, rowLen is "
          << rowLen << ", rowStride is " << rowStride << "\n");
      return OffsetState::LocallyContinuous;
    }
    return OffsetState::Unknown;
  }

  template <class T, std::enable_if_t<is_xpu_memory_op<T>::value, bool> = true>
  int64_t findForcedRowLen(T memoryOp) {
    Value ptr = memoryOp.getPtr();
    Operation *ptrOp = ptr.getDefiningOp();
    while (ptrOp &&
           (isa<triton::BitcastOp>(ptrOp) || isa<triton::SplatOp>(ptrOp)))
      ptrOp = ptrOp->getOperand(0).getDefiningOp();
    auto addPtrOp = dyn_cast_or_null<triton::AddPtrOp>(ptrOp);
    if (!addPtrOp)
      return -1;
    Operation *offsetDefineOp = addPtrOp.getOperand(1).getDefiningOp();
    if (!offsetDefineOp)
      return -1;
    llvm::SetVector<Operation *> opChain;
    getOpChainBwdBFS(opChain, offsetDefineOp);
    for (auto *op : opChain) {
      auto remOp = dyn_cast<arith::RemSIOp>(op);
      if (!remOp)
        continue;
      auto constOp = remOp.getRhs().getDefiningOp<arith::ConstantOp>();
      if (!constOp)
        continue;
      int64_t remConst = 0;
      if (auto splatAttr = dyn_cast<SplatElementsAttr>(constOp.getValue()))
        remConst = splatAttr.getSplatValue<APInt>().getSExtValue();
      else if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue()))
        remConst = intAttr.getInt();
      if (remConst > 1)
        return remConst;
    }
    return -1;
  }

  // Recognize a canonical nonnegative tile before allocating any mock vectors.
  // Work in the original index type. In particular, a sign extension after a
  // wrapping i32 multiply is not equivalent to widening the program id first.
  bool isLinearTile(Value index, int64_t span) {
    Value lane = index;
    if (auto add = index.getDefiningOp<arith::AddIOp>()) {
      Value base = add.getLhs();
      lane = add.getRhs();
      if (!base.getDefiningOp<triton::SplatOp>())
        std::swap(base, lane);
      auto splat = base.getDefiningOp<triton::SplatOp>();
      if (!splat || !splat.getSrc().getType().isInteger(64))
        return false;
      auto mul = splat.getSrc().getDefiningOp<arith::MulIOp>();
      if (!mul || getConstIntVal(mul.getRhs()) != span)
        return false;
      auto ext = mul.getLhs().getDefiningOp<arith::ExtSIOp>();
      if (!ext || !ext.getIn().getDefiningOp<triton::GetProgramIdOp>())
        return false;
    }
    if (auto ext = lane.getDefiningOp<arith::ExtSIOp>())
      lane = ext.getIn();
    auto range = lane.getDefiningOp<triton::MakeRangeOp>();
    return range && range.getStart() == 0 && range.getEnd() == span;
  }

  // For i = pid * span + lane the quotient and remainder have the same
  // origin. A matching pitch reconstructs i exactly. A zero pitch repeats
  // the row. Otherwise each boundary advances by pitch - period + 1.
  // Preserve the existing signed-remainder guard even for dense reads.
  std::optional<OffsetState> classifyTile(Value offset, bool read) {
    auto ty = dyn_cast<RankedTensorType>(offset.getType());
    if (!ty || ty.getRank() != 1 || !ty.hasStaticShape() ||
        !(ty.getElementType().isInteger(32) ||
          ty.getElementType().isInteger(64)))
      return std::nullopt;
    auto layout = dyn_cast_or_null<ClusterLayoutAttr>(ty.getEncoding());
    if (!layout || layout.getSizePerCore().size() != 1)
      return std::nullopt;
    int64_t width = layout.getSizePerCore()[0];
    int64_t span = ty.getDimSize(0);
    if (width < 4 || span <= 0 || span > INT32_MAX || span % width)
      return std::nullopt;

    int64_t period = 0, pitch = 0;
    if (!isLinearTile(offset, span)) {
      Value col = offset, row;
      if (auto add = offset.getDefiningOp<arith::AddIOp>()) {
        col = add.getLhs();
        row = add.getRhs();
        if (!col.getDefiningOp<arith::RemSIOp>())
          std::swap(col, row);
      }
      auto rem = col.getDefiningOp<arith::RemSIOp>();
      if (!rem || !isLinearTile(rem.getLhs(), span))
        return std::nullopt;
      period = getConstIntVal(rem.getRhs());
      if (period < 2 || period > INT32_MAX)
        return std::nullopt;
      if (row) {
        auto mul = row.getDefiningOp<arith::MulIOp>();
        if (!mul)
          return std::nullopt;
        auto div = mul.getLhs().getDefiningOp<arith::DivSIOp>();
        if (!div || div.getLhs() != rem.getLhs() ||
            div.getRhs() != rem.getRhs())
          return std::nullopt;
        pitch = getConstIntVal(mul.getRhs());
        if (pitch < period || pitch > INT32_MAX)
          return std::nullopt;
      }
    }

    if (pitch != period) {
      // Require at least two complete rows in the first tile and at most one
      // boundary per packet. Keep small repeats, sparse wraps and non-dense
      // writes on the existing path. Check the largest possible row start
      // without multiplying a possibly overflowing quotient by its pitch.
      if (!read || period < width || period > span / 2)
        return std::nullopt;
      int64_t maxIndex = span - 1;
      if (ty.getElementType().isInteger(64))
        maxIndex += int64_t(INT32_MAX) * span;
      int64_t maxOffset =
          ty.getElementType().isInteger(64) ? INT64_MAX : INT32_MAX;
      if (pitch && maxIndex / period > (maxOffset - period + 1) / pitch)
        return std::nullopt;
      if (period % width) {
        rowLen = period;
        rowStride = pitch;
        fixedStride = INT32_MIN;
        return OffsetState::LocallyContinuous;
      }
    }
    fixedStride = 1;
    rowStride = -1;
    rowLen = read && period > width ? period : -1;
    return rowLen > 0 ? OffsetState::LocallyContinuous
                      : OffsetState::Continuous;
  }

  // -1         for Unknown
  // 0          for DiscreteSame
  // 1          for Continuous
  // 2          for Discrete
  // 3          for LocallyContinuous
  template <class T, std::enable_if_t<is_xpu_memory_op<T>::value, bool> = true>
  OffsetState getOffsetState(T memoryOp) {
    Value ptr = memoryOp.getPtr();
    Operation *ptrOp = ptr.getDefiningOp();
    if (!ptrOp) {
      // Case 1. inptr -> gm2lm
      return OffsetState::Continuous;
    } else if (isa<triton::BitcastOp>(ptrOp) || isa<triton::SplatOp>(ptrOp)) {
      // Case 2. inptr -> cal -> addptr -> bitcast -> gm2lm
      // Case 3. inptr -> cal -> addptr -> splat -> gm2lm
      bool isSplat = isa<triton::SplatOp>(ptrOp);
      Value prevVal = ptrOp->getOperand(0);
      ptrOp = prevVal.getDefiningOp();
      if (!ptrOp)
        // splat(scalar_ptr) -> gm2lm : all lanes read the same address
        // (uniform broadcast, no addptr). This must not be treated as
        // Continuous, otherwise gm2lm reads contiguous garbage. Aligns with
        // Triton 3.0 which keeps addptr(ptr,0) and yields Unknown here.
        return isSplat ? OffsetState::Unknown : OffsetState::Continuous;
    } else if (!isa<triton::AddPtrOp>(ptrOp)) {
      // Case 4. inptr -> unknown -> gm2lm
      LLVM_DEBUG(
          llvm::dbgs()
          << "[OffsetAnalysis]: Unsupported Offset Calculation Pattern\n");
      return OffsetState::Unknown;
    }

    if (!isa<triton::AddPtrOp>(ptrOp)) {
      // Case 5. inptr -> bitcast/splat -> unknown -> gm2lm
      LLVM_DEBUG(llvm::dbgs()
                 << "[OffsetAnalysis]: Unsupported Offset Calculation "
                    "Pattern with Bitcast/Splat\n");
      return OffsetState::Unknown;
    }

    // Case Normal. inptr -> cal -> addptr -> gm2lm
    Value offset = ptrOp->getOperand(1);
    Operation *offsetDefineOp = offset.getDefiningOp();

    if (!memoryOp.getAtomicSim() && memoryOp.getTensorColSize() == -1 &&
        !memoryOp.getHandwrittenOffsetState() &&
        isa<triton::xpu::GM2LMOp, triton::xpu::LM2GMOp>(memoryOp) &&
        ptr.getDefiningOp<triton::AddPtrOp>() &&
        ptrOp->getOperand(0).getDefiningOp<triton::SplatOp>()) {
      if (auto state =
              classifyTile(offset, isa<triton::xpu::GM2LMOp>(memoryOp))) {
        if (dumpFlag)
          llvm::errs() << "[OffsetAnalysis] symbolic tile, stride "
                       << fixedStride << ", row length " << rowLen << ", pitch "
                       << rowStride << "\n";
        return *state;
      }
    }

    // Step 1. Get Offset opChain
    SetVector<Operation *> opChain;
    getOpChainBwdBFS(opChain, offsetDefineOp);
    opChain = sortByLine(opChain);

    if (dumpFlag)
      dumpOpChain(opChain);

    // Step 2. Cal offsetMock
    // Step 2.1. Get All Mockdata Items
    // [arith::IndexCastOp, mlir::gpu::ThreadIdOp, triton::GetProgramIdOp]
    SmallVector<MockData> mockDataItems = getMockDataItems(opChain);

    // Step 2.2. Check && Pruning Before getAllOffset
    auto checkMockDataList = [](SmallVector<MockData> &mockDataItems) {
      for (auto mockData : mockDataItems) {
        if (mockData.mockVals.empty())
          return false;
      }
      return true;
    };
    if (!checkMockDataList(mockDataItems))
      return OffsetState::Unknown;

    // Step 2.3. Get allOffsetResults With Own Token
    // token(key)-offsetResult(value)
    std::unordered_map<std::string, SmallVector<int>> allOffsetResults;
    SmallVector<std::string> sortedTokens;
    getAllOffset(allOffsetResults, sortedTokens, mockDataItems, 0, "",
                 offsetDefineOp, opChain);
    if (findUnsupportedOp) {
      // Returning here keeps Step 3/4 from consuming the empty samples and from
      // leaving the shared members holding the previous access's stride. lrie
      // is memoized by analysisFlag, so dropping one without the other would
      // deny later supported accesses both the cached value and a
      // recomputation.
      fixedStride = INT32_MIN;
      rowLen = -1;
      rowStride = -1;
      lrie = -1;
      analysisFlag = false;
      if (dumpFlag)
        llvm::errs()
            << "\n[OffsetState]: offset chain not analyzable, rejected "
               "to Unknown: "
            << memoryOp << "\n";
      return OffsetState::Unknown;
    }

    // Step 3. Get OffsetState by Offset
    // Step 3.1. calculate numElems
    bool atomicSim = memoryOp.getAtomicSim();
    unsigned numElems = 1;
    if (auto offsetTy = mlir::dyn_cast<RankedTensorType>(offset.getType())) {
      auto offsetShape = offsetTy.getShape();
      unsigned rank = offsetShape.size();
      auto gEncoding =
          mlir::cast<triton::xpu::ClusterLayoutAttr>(offsetTy.getEncoding());
      auto sizePerCore = gEncoding.getSizePerCore();
      auto coresPerGroup = gEncoding.getCoresPerGroup();
      auto groupsPerCluster = gEncoding.getGroupsPerCluster();

      if (atomicSim) {
        numElems = lrie > 1 ? lrie : 1;
      } else {
        numElems = product(sizePerCore);
      }

      // We Can Only Check 1st Row Ptr Offset While Small ColSize Opt Hit
      if (memoryOp.getTensorColSize() != -1)
        numElems = std::min(numElems, (unsigned)offsetShape[rank - 1]);
    }

    // Step 3.2. Calculate all the offsetStates for each token, and then
    // combine these offsetStates through memoryStateTransfer.
    OffsetState memoryState =
        checkOffset(allOffsetResults[sortedTokens[0]], numElems);
    std::unordered_map<std::string, OffsetState> allOffsetStateResult;
    for (auto token : sortedTokens) {
      auto offsetMock = allOffsetResults[token];
      allOffsetStateResult[token] = checkOffset(offsetMock, numElems);
      if (dumpFlag)
        llvm::errs() << "\n"
                     << token << ":" << allOffsetStateResult[token]
                     << ", offsetMock.size() = " << offsetMock.size()
                     << ", numElems = " << numElems << "\n";
      memoryState =
          memoryStateTransfer(memoryState, allOffsetStateResult[token]);
    }

    // Monkey patch: if memoryState is Continuous/Discrete but the offset chain
    // contains remsi by a constant, the mock pid range (0-11) may not have
    // observed the wrap.
    //   - Continuous: model x % C as LocallyContinuous with an unfixed row
    //     stride so the lowering splits DMA by the actual pointer sequence at
    //     wrap boundaries.
    //   - Discrete: its invariant is that every lane of a core lies within
    //     [base, base + numElems) of that core's first lane (see checkOffset's
    //     multiBank / negative-offset guards). At the wrap the sequence jumps
    //     backwards by C, so the invariant breaks for the tiles the mock never
    //     visited. UnrollControl::findDiscretePtrChain trusts it and rewrites
    //     the gather into `contiguous gm2lm + lmPtr[offset - offset0]`, which
    //     then indexes far outside the LM buffer and traps the kernel
    //     (err_code -714). Fall back to Unknown so the safe per-element gather
    //     path is used instead.
    // Only apply to gm2lm — for lm2gm the LocallyContinuous unfixed-stride
    // lowering path does not handle all patterns correctly yet.
    if ((memoryState == OffsetState::Continuous ||
         memoryState == OffsetState::Discrete) &&
        isa<triton::xpu::GM2LMOp>(memoryOp)) {
      for (auto *op : opChain) {
        if (auto remOp = dyn_cast<arith::RemSIOp>(op)) {
          if (auto constOp =
                  remOp.getRhs().getDefiningOp<arith::ConstantOp>()) {
            int64_t remConst = 0;
            if (auto splatAttr =
                    dyn_cast<SplatElementsAttr>(constOp.getValue()))
              remConst = splatAttr.getSplatValue<APInt>().getSExtValue();
            else if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue()))
              remConst = intAttr.getInt();
            if (remConst > 0 && remConst > (int64_t)numElems) {
              if (memoryState == OffsetState::Discrete) {
                fixedStride = INT32_MIN;
                rowLen = -1;
                rowStride = -1;
                LLVM_DEBUG(llvm::dbgs()
                           << "[OffsetState]: Detected remsi pattern, override "
                              "Discrete to Unknown (wrap period "
                           << remConst << ")\n");
                return OffsetState::Unknown;
              }
              rowLen = remConst;
              rowStride = -1;
              fixedStride = 1;
              memoryState = OffsetState::LocallyContinuous;
              break;
            }
          }
        }
      }
    }

    bool canBeLrie = findUserOp<triton::AddPtrOp>(memoryOp) &&
                     !findUserOp<arith::SelectOp>(memoryOp);
    if (atomicSim && !analysisFlag && canBeLrie) {
      // analysis only once
      lrieDiscreteSameAnalysis(allOffsetResults[sortedTokens[0]]);
      if (lrie > 1) {
        fixedStride = 0;
        return OffsetState::DiscreteSame;
      }
    }

    // Step 4. Optimize to OffsetState::LocallyContinuous
    if (memoryState == OffsetState::Unknown &&
        memoryOp.getTensorColSize() == -1) {
      return locallyContinity(allOffsetResults, sortedTokens, numElems);
    }

    return memoryState;
  }

  void runOnOperation() override {
    mlir::ModuleOp m = getOperation();
    mlir::ModuleOp mod = getOperation();

    if (this->isUseMaskZero) {
      mod.walk([&](mlir::Operation *op) {
        TypeSwitch<const Operation *>(op).Case<XPU_MEMORY_MASK_OP>(
            [&](auto memoryOp) { legalizeOffset(memoryOp); });
      });
    } else {
      mod.walk([&](mlir::Operation *op) {
        TypeSwitch<const Operation *>(op).Case<XPU_MEMORY_OP>(
            [&](auto memoryOp) { legalizeOffset(memoryOp); });
      });
    }

    mod.walk([&](mlir::Operation *op) { op2Line[op] = line++; });

    auto recoverForcedOffsetState =
        [&](auto memoryOp, bool handwritten, OffsetState &offsetState,
            int32_t &opFixedStride, int64_t &opRowLen, int64_t &opRowStride,
            int32_t &opLrie) {
          if (!handwritten)
            return;
          if (offsetState == OffsetState::Continuous) {
            if (opFixedStride == INT32_MIN)
              opFixedStride = 1;
            if (opLrie <= 0)
              opLrie = 1;
            return;
          }
          if (offsetState != OffsetState::LocallyContinuous || opRowLen > 0)
            return;
          int64_t modLen = findForcedRowLen(memoryOp);
          if (modLen > 1) {
            opRowLen = modLen;
            opRowStride = -1;
            opFixedStride = 1;
            return;
          }
          OffsetState inferred = getOffsetState(memoryOp);
          opFixedStride = fixedStride;
          opRowLen = rowLen;
          opRowStride = rowStride;
          opLrie = lrie;
          if (inferred != OffsetState::LocallyContinuous)
            offsetState = inferred;
          fixedStride = INT32_MIN;
          rowLen = -1;
          rowStride = -1;
          lrie = -1;
        };

    mod.walk([&](triton::xpu::GM2LMOp gm2lmOp) {
      if (dumpFlag)
        llvm::errs() << "\n=======================================\n";
      bool handwritten = gm2lmOp.getHandwrittenOffsetState();
      OffsetState offsetState =
          handwritten ? static_cast<OffsetState>(gm2lmOp.getOffsetState())
                      : getOffsetState(gm2lmOp);
      int32_t opFixedStride =
          handwritten ? gm2lmOp.getFixedStride() : fixedStride;
      int64_t opRowLen = handwritten ? gm2lmOp.getRowLen() : rowLen;
      int64_t opRowStride = handwritten ? gm2lmOp.getRowStride() : rowStride;
      int32_t opLrie = handwritten ? gm2lmOp.getLrie() : lrie;
      recoverForcedOffsetState(gm2lmOp, handwritten, offsetState, opFixedStride,
                               opRowLen, opRowStride, opLrie);
      if (dumpFlag) {
        llvm::errs() << "\n"
                     << gm2lmOp << "\n[OffsetState]: " << offsetState
                     << "\n=======================================\n";
      }
      if (!handwritten) {
        if (offsetState == OffsetState::Discrete) {
          opFixedStride = INT32_MIN;
        } else if (offsetState == OffsetState::Unknown &&
                   (opFixedStride == 1 | opFixedStride == 0)) {
          opFixedStride = INT32_MIN;
        }
      }

      OpBuilder builder(gm2lmOp);
      int32_t offsetStateInt = static_cast<int32_t>(offsetState);
      gm2lmOp->setAttr("offsetState",
                       builder.getSI32IntegerAttr(offsetStateInt));
      gm2lmOp->setAttr("fixedStride",
                       builder.getSI32IntegerAttr(opFixedStride));
      gm2lmOp->setAttr(
          "rowLen",
          builder.getIntegerAttr(builder.getIntegerType(64, true), opRowLen));
      gm2lmOp->setAttr("rowStride",
                       builder.getIntegerAttr(builder.getIntegerType(64, true),
                                              opRowStride));
      gm2lmOp->setAttr("lrie", builder.getSI32IntegerAttr(opLrie));
      // A gm2lm normally feeds a load; chained gm2lm breaks that, and the chain
      // tail annotates the load instead -- skipping here is safe, but keep it
      // visible.
      if (auto loadOp =
              dyn_cast_or_null<triton::xpu::LoadOp>(gm2lmOp->getNextNode())) {
        loadOp->setOperand(0, gm2lmOp);
        loadOp->setAttr("stride", builder.getSI32IntegerAttr(opFixedStride));
        loadOp->setAttr(
            "isDiscrete",
            builder.getBoolAttr(offsetState == OffsetState::Discrete ||
                                offsetState == OffsetState::LocallyScalar));
      } else {
        LLVM_DEBUG(llvm::dbgs()
                   << "[offset-analysis] gm2lm not followed by load; load-side "
                      "annotation skipped: "
                   << *gm2lmOp << "\n");
        ++gm2lmNoLoadConsumer;
      }
      // The exact i1 transfer stores a dense LM view even if the
      // source GM addresses have a non-unit or zero stride.
      applyDensePredicateLayout(gm2lmOp);
      if (!handwritten) {
        fixedStride = INT32_MIN;
        rowLen = -1;
        rowStride = -1;
      }
      findUnsupportedOp = false;
    });

    mod.walk([&](triton::xpu::LM2GMOp lm2gmOp) {
      if (dumpFlag)
        llvm::errs() << "\n=======================================\n";
      bool handwritten = lm2gmOp.getHandwrittenOffsetState();
      OffsetState offsetState =
          handwritten ? static_cast<OffsetState>(lm2gmOp.getOffsetState())
                      : getOffsetState(lm2gmOp);
      if (offsetState != OffsetState::Continuous &&
          offsetState != OffsetState::LocallyContinuous) {
        offsetState = OffsetState::Unknown;
      }
      int64_t opRowLen = handwritten ? lm2gmOp.getRowLen() : rowLen;
      int64_t opRowStride = handwritten ? lm2gmOp.getRowStride() : rowStride;
      if (dumpFlag) {
        llvm::errs() << "\n"
                     << lm2gmOp << "\n[OffsetState]: " << offsetState
                     << "\n=======================================\n";
      }
      OpBuilder builder(lm2gmOp);
      int32_t offsetStateInt = static_cast<int32_t>(offsetState);
      lm2gmOp->setAttr("offsetState",
                       builder.getSI32IntegerAttr(offsetStateInt));
      lm2gmOp->setAttr(
          "rowLen",
          builder.getIntegerAttr(builder.getIntegerType(64, true), opRowLen));
      lm2gmOp->setAttr("rowStride",
                       builder.getIntegerAttr(builder.getIntegerType(64, true),
                                              opRowStride));
      findUnsupportedOp = false;
      if (!handwritten) {
        rowLen = -1;
        rowStride = -1;
      }
    });

    mod.walk([&](triton::xpu::SM2GMOp sm2gmOp) {
      // TODO: Deal with other offset states in SM2GM, especially 2D case in
      // reduction
      OffsetState offsetState = OffsetState::Continuous;
      if (dumpFlag) {
        llvm::errs() << "\n=======================================\n"
                     << sm2gmOp << "\n[OffsetState]: " << offsetState
                     << "\n=======================================\n";
      }

      OpBuilder builder(sm2gmOp);
      int32_t offsetStateInt = static_cast<int32_t>(offsetState);
      sm2gmOp->setAttr("offsetState",
                       builder.getSI32IntegerAttr(offsetStateInt));
      findUnsupportedOp = false; // reset
    });

    mod.walk([&](triton::xpu::GM2LMMaskOp gm2lmOp) {
      if (dumpFlag)
        llvm::errs() << "\n=======================================\n";
      bool handwritten = gm2lmOp.getHandwrittenOffsetState();
      OffsetState offsetState =
          handwritten ? static_cast<OffsetState>(gm2lmOp.getOffsetState())
                      : getOffsetState(gm2lmOp);
      int32_t opFixedStride =
          handwritten ? gm2lmOp.getFixedStride() : fixedStride;
      int64_t opRowLen = handwritten ? gm2lmOp.getRowLen() : rowLen;
      int64_t opRowStride = handwritten ? gm2lmOp.getRowStride() : rowStride;
      int32_t opLrie = handwritten ? gm2lmOp.getLrie() : lrie;
      recoverForcedOffsetState(gm2lmOp, handwritten, offsetState, opFixedStride,
                               opRowLen, opRowStride, opLrie);
      if (dumpFlag) {
        llvm::errs() << "\n"
                     << gm2lmOp << "\n[OffsetState]: " << offsetState
                     << "\n=======================================\n";
      }
      if (!handwritten) {
        if (offsetState == OffsetState::Discrete) {
          opFixedStride = INT32_MIN;
        } else if (offsetState == OffsetState::Unknown &&
                   (opFixedStride == 1 | opFixedStride == 0)) {
          opFixedStride = INT32_MIN;
        }
      }

      OpBuilder builder(gm2lmOp);
      int32_t offsetStateInt = static_cast<int32_t>(offsetState);
      gm2lmOp->setAttr("offsetState",
                       builder.getSI32IntegerAttr(offsetStateInt));
      gm2lmOp->setAttr("fixedStride",
                       builder.getSI32IntegerAttr(opFixedStride));
      gm2lmOp->setAttr(
          "rowLen",
          builder.getIntegerAttr(builder.getIntegerType(64, true), opRowLen));
      gm2lmOp->setAttr("rowStride",
                       builder.getIntegerAttr(builder.getIntegerType(64, true),
                                              opRowStride));
      gm2lmOp->setAttr("lrie", builder.getSI32IntegerAttr(opLrie));
      // A gm2lm normally feeds a load; chained gm2lm breaks that, and the chain
      // tail annotates the load instead -- skipping here is safe, but keep it
      // visible.
      if (auto loadOp =
              dyn_cast_or_null<triton::xpu::LoadOp>(gm2lmOp->getNextNode())) {
        loadOp->setOperand(0, gm2lmOp);
        loadOp->setAttr("stride", builder.getSI32IntegerAttr(opFixedStride));
        loadOp->setAttr(
            "isDiscrete",
            builder.getBoolAttr(offsetState == OffsetState::Discrete ||
                                offsetState == OffsetState::LocallyScalar));
      } else {
        LLVM_DEBUG(llvm::dbgs()
                   << "[offset-analysis] gm2lm not followed by load; load-side "
                      "annotation skipped: "
                   << *gm2lmOp << "\n");
        ++gm2lmNoLoadConsumer;
      }
      if (!handwritten) {
        fixedStride = INT32_MIN;
        rowLen = -1;
        rowStride = -1;
      }
      findUnsupportedOp = false;
    });

    mod.walk([&](triton::xpu::LM2GMMaskOp lm2gmOp) {
      if (dumpFlag)
        llvm::errs() << "\n=======================================\n";
      bool handwritten = lm2gmOp.getHandwrittenOffsetState();
      OffsetState offsetState =
          handwritten ? static_cast<OffsetState>(lm2gmOp.getOffsetState())
                      : getOffsetState(lm2gmOp);
      // Only able to handle continuous and unknown cases.
      if (offsetState != OffsetState::Continuous &&
          offsetState != OffsetState::LocallyContinuous) {
        offsetState = OffsetState::Unknown;
      }
      int64_t opRowLen = handwritten ? lm2gmOp.getRowLen() : rowLen;
      int64_t opRowStride = handwritten ? lm2gmOp.getRowStride() : rowStride;
      if (dumpFlag) {
        llvm::errs() << "\n"
                     << lm2gmOp << "\n[OffsetState]: " << offsetState
                     << "\n=======================================\n";
      }
      OpBuilder builder(lm2gmOp);
      // offsetState = OffsetState::Continuous;
      int32_t offsetStateInt = static_cast<int32_t>(offsetState);
      lm2gmOp->setAttr("offsetState",
                       builder.getSI32IntegerAttr(offsetStateInt));
      lm2gmOp->setAttr(
          "rowLen",
          builder.getIntegerAttr(builder.getIntegerType(64, true), opRowLen));
      lm2gmOp->setAttr("rowStride",
                       builder.getIntegerAttr(builder.getIntegerType(64, true),
                                              opRowStride));
      findUnsupportedOp = false; // reset
      if (!handwritten) {
        rowLen = -1;
        rowStride = -1;
      }
    });

    mod.walk([&](triton::xpu::SM2GMMaskOp sm2gmOp) {
      // TODO: Deal with other offset states in SM2GM, especially 2D case in
      // reduction
      OffsetState offsetState = OffsetState::Continuous;
      if (dumpFlag) {
        llvm::errs() << "\n=======================================\n"
                     << sm2gmOp << "\n[OffsetState]: " << offsetState
                     << "\n=======================================\n";
      }

      OpBuilder builder(sm2gmOp);
      int32_t offsetStateInt = static_cast<int32_t>(offsetState);
      sm2gmOp->setAttr("offsetState",
                       builder.getSI32IntegerAttr(offsetStateInt));
      findUnsupportedOp = false; // reset
    });

    if (dumpFlag && gm2lmNoLoadConsumer)
      llvm::errs() << "[offset-analysis] gm2lm ops with no load consumer: "
                   << gm2lmNoLoadConsumer << "\n";
  }

private:
  llvm::DenseMap<mlir::Operation *, int32_t> op2Line;
  int32_t line = 0;
  int32_t fixedStride = INT32_MIN;
  int64_t rowLen = -1;
  int64_t rowStride = -1;
  int32_t lrie = -1; // Longest Run Of Identical Elements
  bool analysisFlag = false;
  bool findUnsupportedOp = false;

  // gm2lm ops whose next node was not a LoadOp: the load-side
  // annotation is skipped for them (see the guard above).
  unsigned gm2lmNoLoadConsumer = 0;

  /*                   OffsetState Transition Table
   *
   * +---------------+----------+----------+--------------+-----------+
   * |               | Unknown  | Discrete | Discrete Same| Continuous|
   * +---------------+----------+----------+--------------+-----------+
   * | Unknown       | Unknown  | Unknown  | Unknown      | Unknown   |
   * +---------------+----------+----------+--------------+-----------+
   * | Discrete      | Unknown  | Discrete | Discrete     | Discrete  |
   * +---------------+----------+----------+--------------+-----------+
   * | Discrete Same | Unknown  | Discrete | Discrete Same| Discrete  |
   * +---------------+----------+----------+--------------+-----------+
   * | Continuous    | Unknown  | Discrete | Discrete     | Continuous|
   * +---------------+----------+----------+--------------+-----------+
   *
   * Unknown Case:
   *   1. The Offset Mock Result's Size <= 1
   *   2. The 0th Address Is Not the Beginning of the Bank.
   *   3. Addresses Are Not in the Same Bank.
   *   4. MockDataList Check Failed (Empty MockData)
   */

  OffsetStateTransitionTable offsetstate_transition_table = {
      {OffsetState::Unknown,
       {
           {OffsetState::Unknown, OffsetState::Unknown},
           {OffsetState::Discrete, OffsetState::Unknown},
           {OffsetState::DiscreteSame, OffsetState::Unknown},
           {OffsetState::Continuous, OffsetState::Unknown},
           {OffsetState::LocallyContinuous, OffsetState::Unknown},
       }},
      {OffsetState::Discrete,
       {
           {OffsetState::Unknown, OffsetState::Unknown},
           {OffsetState::Discrete, OffsetState::Discrete},
           {OffsetState::DiscreteSame, OffsetState::Discrete},
           {OffsetState::Continuous, OffsetState::Discrete},
           {OffsetState::LocallyContinuous, OffsetState::Discrete},
       }},
      {OffsetState::DiscreteSame,
       {
           {OffsetState::Unknown, OffsetState::Unknown},
           {OffsetState::Discrete, OffsetState::Discrete},
           {OffsetState::DiscreteSame, OffsetState::DiscreteSame},
           {OffsetState::Continuous, OffsetState::Discrete},
           {OffsetState::LocallyContinuous, OffsetState::Discrete},
       }},
      {OffsetState::Continuous,
       {
           {OffsetState::Unknown, OffsetState::Unknown},
           {OffsetState::Discrete, OffsetState::Discrete},
           {OffsetState::DiscreteSame, OffsetState::Discrete},
           {OffsetState::Continuous, OffsetState::Continuous},
           {OffsetState::LocallyContinuous, OffsetState::LocallyContinuous},
       }},
      {OffsetState::LocallyContinuous,
       {
           {OffsetState::Unknown, OffsetState::Unknown},
           {OffsetState::Discrete, OffsetState::Discrete},
           {OffsetState::DiscreteSame, OffsetState::Discrete},
           {OffsetState::Continuous, OffsetState::LocallyContinuous},
           {OffsetState::LocallyContinuous, OffsetState::LocallyContinuous},
       }}};
};

} // namespace xpu
} // namespace triton
} // namespace mlir
