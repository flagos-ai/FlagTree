//===----------------------------------------------------------------------===//
// TODO: Pass Description
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Math/IR/Math.h"
#include "triton/Dialect/TritonXPU/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/Transforms/Passes.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"
#include <tuple>

#define DEBUG_TYPE "tritonxpu-core-tiling"

namespace mlir {

namespace triton {
namespace xpu {

#define GEN_PASS_DEF_TRITONXPUCORETILING
#include "triton/Dialect/TritonXPU/Transforms/Passes.h.inc"

// Recognize the load, expression and store before per-core offsets are split.
// Return (logical block, output comes first, multiply by the input). The grid
// pass uses the number of arguments to distinguish the bounded form.
std::tuple<int, bool, bool> planDenseActivation(ModuleOp mod) {
  auto funcs = mod.getOps<triton::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return {};
  auto fn = *funcs.begin();
  const bool bounded = fn.getNumArguments() == 3;
  if ((!bounded && fn.getNumArguments() != 2) ||
      !llvm::hasSingleElement(fn.getBody()) ||
      fn.getFunctionType().getNumResults() ||
      (bounded && !fn.getArgument(2).getType().isInteger(32)))
    return {};
  for (unsigned i = 0; i < 2; ++i) {
    auto p = dyn_cast<triton::PointerType>(fn.getArgument(i).getType());
    if (!p || p.getAddressSpace() != 1 || !p.getPointeeType().isF32())
      return {};
  }
  triton::StoreOp store;
  triton::LoadOp load;
  for (Operation &op : fn.getBody().front()) {
    if (auto s = dyn_cast<triton::StoreOp>(op)) {
      if (store || s.getCache() != triton::CacheModifier::NONE ||
          s.getEvict() != triton::EvictionPolicy::NORMAL)
        return {};
      store = s;
    } else if (auto l = dyn_cast<triton::LoadOp>(op)) {
      if (load || l.getIsVolatile() ||
          l.getCache() != triton::CacheModifier::NONE ||
          l.getEvict() != triton::EvictionPolicy::NORMAL)
        return {};
      load = l;
    } else if (!isa<triton::ReturnOp, triton::MakeRangeOp, triton::SplatOp,
                    triton::GetProgramIdOp, triton::AddPtrOp, arith::ConstantOp,
                    arith::MulIOp, arith::AddIOp, arith::CmpIOp, arith::AddFOp,
                    arith::DivFOp, arith::SubFOp, arith::MulFOp, math::ExpOp>(
                   op)) {
      return {};
    }
  }
  if (!store || !load || load.getMask() != store.getMask() ||
      static_cast<bool>(load.getMask()) != bounded)
    return {};
  auto in = load.getPtr().getDefiningOp<triton::AddPtrOp>();
  auto out = store.getPtr().getDefiningOp<triton::AddPtrOp>();
  if (!in || !out || in.getOffset() != out.getOffset())
    return {};
  auto splatOf = [](Value v, Value arg) {
    auto s = v.getDefiningOp<triton::SplatOp>();
    return s && s->getOperand(0) == arg;
  };
  bool reversed = splatOf(in.getPtr(), fn.getArgument(1));
  if (!splatOf(in.getPtr(), fn.getArgument(reversed ? 1 : 0)) ||
      !splatOf(out.getPtr(), fn.getArgument(reversed ? 0 : 1)))
    return {};
  if (bounded) {
    auto cmp = load.getMask().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
        cmp.getLhs() != in.getOffset() ||
        !splatOf(cmp.getRhs(), fn.getArgument(2)))
      return {};
  }
  // Accept sigmoid and SiLU, including commuted addition and multiplication.
  // Never reassociate x / (1 + exp(-x)) into x * (1 / (1 + exp(-x))).
  Value value = store.getValue();
  auto mul = value.getDefiningOp<arith::MulFOp>();
  if (mul) {
    if (mul.getLhs() == load.getResult())
      value = mul.getRhs();
    else if (mul.getRhs() == load.getResult())
      value = mul.getLhs();
    else
      return {};
  }
  auto fp = [](Value v, double expected) {
    auto c = v.getDefiningOp<arith::ConstantOp>();
    if (!c)
      return false;
    auto a = dyn_cast<DenseFPElementsAttr>(c.getValue());
    return a && a.isSplat() &&
           a.getSplatValue<APFloat>().isExactlyValue(expected);
  };
  auto div = value.getDefiningOp<arith::DivFOp>();
  if (!div || !fp(div.getLhs(), 1.0))
    return {};
  auto sum = div.getRhs().getDefiningOp<arith::AddFOp>();
  if (!sum)
    return {};
  auto lhs = sum.getLhs(), rhs = sum.getRhs();
  if (!fp(lhs, 1.0))
    std::swap(lhs, rhs);
  auto exp = rhs.getDefiningOp<math::ExpOp>();
  if (!fp(lhs, 1.0) || !exp)
    return {};
  auto sub = exp->getOperand(0).getDefiningOp<arith::SubFOp>();
  if (!sub || !fp(sub.getLhs(), 0.0) || sub.getRhs() != load.getResult())
    return {};
  auto at = in.getOffset().getDefiningOp<arith::AddIOp>();
  if (!at)
    return {};
  for (unsigned i : {0u, 1u}) {
    auto range = at->getOperand(i).getDefiningOp<triton::MakeRangeOp>();
    auto splat = at->getOperand(1 - i).getDefiningOp<triton::SplatOp>();
    if (!range || !splat || range.getStart() != 0)
      continue;
    int block = range.getEnd();
    if (block < 1024 || block > 65536 || !llvm::isPowerOf2_32(block))
      continue;
    auto scale = splat->getOperand(0).getDefiningOp<arith::MulIOp>();
    if (!scale || !scale.getType().isInteger(32))
      continue;
    for (unsigned j : {0u, 1u}) {
      auto id = scale->getOperand(j).getDefiningOp<triton::GetProgramIdOp>();
      auto c = scale->getOperand(1 - j).getDefiningOp<arith::ConstantIntOp>();
      if (id && id.getAxisAsInt() == 0 && c && c.value() == block)
        return {block, reversed, static_cast<bool>(mul)};
    }
  }
  return {};
}

struct TritonXPUCoreTilingPass
    : public impl::TritonXPUCoreTilingBase<TritonXPUCoreTilingPass> {

  using impl::TritonXPUCoreTilingBase<
      TritonXPUCoreTilingPass>::TritonXPUCoreTilingBase;

  TritonXPUCoreTilingPass() = default;
  TritonXPUCoreTilingPass(bool dumpFlag, unsigned bufferSize, unsigned coreNum,
                          unsigned groupsPerCluster,
                          bool tritonAutoCoreTiling) {
    this->dumpFlag = dumpFlag;
    this->bufferSize = bufferSize;
    this->coreNum = coreNum;
    this->groupsPerCluster = groupsPerCluster;
    this->tritonAutoCoreTiling = tritonAutoCoreTiling;
  }

  inline bool isAxisNone(triton::ReduceOp &reduceOp) {
    ReduceOpHelper helper(reduceOp);
    auto reduceOpTensorShape = helper.getSrcShape();
    for (auto src : reduceOp.getSrcs()) {
      if (auto defOp = src.getDefiningOp()) {
        if (auto reshapeOp = dyn_cast<triton::ReshapeOp>(defOp)) {
          if (auto reshapeResTy =
                  dyn_cast<RankedTensorType>(reshapeOp.getResult().getType())) {
            if (reshapeResTy.getShape().size() == 1) {
              assert(reduceOp.getAxis() == 0);
              return true;
            }
          }
        }
      }
    }
    return false;
  }

  inline bool ifInChain(SetVector<Operation *> chain, Operation *iOp) {
    return std::find(chain.begin(), chain.end(), iOp) != chain.end();
  }

  Attribute getOptimizedGEncoding(MLIRContext *context, RankedTensorType type,
                                  SetVector<Operation *> &innerChain,
                                  SetVector<Operation *> &outerChain,
                                  Operation *op, unsigned ngroup,
                                  unsigned groupsize) {
    Attribute newEncoding;
    auto shape = type.getShape();
    unsigned rank = shape.size();
    if (auto globalEncoding =
            dyn_cast<triton::xpu::ClusterLayoutAttr>(type.getEncoding())) {
      std::vector<unsigned> newSizePerCore;
      std::vector<unsigned> newCoresPerGroup;
      std::vector<unsigned> newGroupsPerCluster;
      std::vector<unsigned> order;

      if (rank == 1) {
        order = {0};
        if (!ifInChain(outerChain, op) || ifInChain(innerChain, op)) {
          newSizePerCore = {ceil<unsigned>(shape[0], groupsize)};
          newCoresPerGroup = {groupsize};
          newGroupsPerCluster = {1};
        } else {
          newSizePerCore = {ceil<unsigned>(shape[0], ngroup)};
          newCoresPerGroup = {1};
          newGroupsPerCluster = {ngroup};
        }
      } else if (rank == 2) {
        newCoresPerGroup = {1, groupsize};
        newGroupsPerCluster = {ngroup, 1};
        order = {0, 1};
        if (rowsPerCore > 1 && shape[0] != 1) {
          newSizePerCore = {rowsPerCore, ceil<unsigned>(shape[1], groupsize)};
        } else {
          newSizePerCore = {1, ceil<unsigned>(shape[1], groupsize)};
        }
        if (rowsPerCore > 1) {
          if (auto broadcastOp = dyn_cast<triton::xpu::BroadcastOp>(op)) {
            // BroadcastOp specifies the element size directly using the
            // sizePerThread value.
            order = {1, 0};
          }
        }
      } else {
        llvm_unreachable("Reduce Optimization With Rank > 2 Unsupported");
      }
      newEncoding = triton::xpu::ClusterLayoutAttr::get(
          context, newSizePerCore, newCoresPerGroup, newGroupsPerCluster,
          order);
    }

    return newEncoding;
  }

  bool getTensorColSize(ModuleOp &mod) {
    mod.walk([&](arith::CmpIOp cmpiOp) {
      auto lhs = cmpiOp.getLhs();
      auto rhs = cmpiOp.getRhs();

      if (auto lhsTensorTy = dyn_cast<RankedTensorType>(lhs.getType())) {
        auto lhsShape = lhsTensorTy.getShape();
        if (cmpiOp.getPredicate() == arith::CmpIPredicate::slt &&
            lhsShape.size() == 2 && lhsShape[0] == 1) { // inner Cmp Calculation
          if (auto rhsOp = rhs.getDefiningOp<arith::ConstantOp>()) {
            if (auto denseAttr =
                    mlir::dyn_cast<DenseElementsAttr>(rhsOp.getValue())) {
              auto values = denseAttr.getValues<mlir::APInt>();
              if (!values.empty()) {
                rawColSize = values[0].getZExtValue();
              }
            }
          }
        }
      }
    });

    return rawColSize ? true : false;
  }

  int roundupPow2(int n) {
    int ret = 1;
    while (n > ret) {
      ret *= 2;
    }
    return ret;
  };

  // Get ReduceOps' Shape To Check If Can Be Optimized
  bool canBeOptimized(ModuleOp &mod) {
    bool canBeOpt = false;
    bool allReducesOptimizable = true;
    int colSize = 0;

    auto checkGroupInfo = [&](RankedTensorType &tensorType) {
      if (auto globalEncoding = dyn_cast<triton::xpu::ClusterLayoutAttr>(
              tensorType.getEncoding())) {
        auto shape = tensorType.getShape();
        size_t _ngroup = product(globalEncoding.getGroupsPerCluster());
        size_t _groupsize = product(globalEncoding.getCoresPerGroup());
        size_t _sizePerCore = product(globalEncoding.getSizePerCore());
        size_t ncore = _ngroup * _groupsize;
        size_t m = shape.front();
        size_t n = shape.back();
        size_t newgroupsize = ceil<size_t>(n, static_cast<size_t>(bufferSize));
        newgroupsize = roundupPow2(newgroupsize);
        // min is for not using the whole 64 cores case
        size_t newngroup = std::min(ceil<size_t>(ncore, newgroupsize), m);
        newgroupsize = std::min(ceil<size_t>(ncore, newngroup), n);

        if (newngroup == 1 && newgroupsize == 64)
          canBeOpt = false;
      }
    };

    mod.walk([&](triton::ReduceOp reduceOp) {
      ReduceOpHelper helper(reduceOp);
      auto reduceOpTensorShape = helper.getSrcShape();

      if (reduceOpTensorShape.size() == 2) {
        if (reduceOp.getAxis() == 1) {
          colSize = std::max(colSize, static_cast<int>(reduceOpTensorShape[1]));
          canBeOpt = true;

          // rowsPerCore Upper = [128 / 16, 128 / 32, 128 / 64]
          unsigned rowsPerCoreUpper = this->bufferSize / reduceOpTensorShape[1];
          unsigned rowsPerCoreLower = 1;

          unsigned rowsPerCoreCal;
          for (rowsPerCoreCal = rowsPerCoreUpper;
               rowsPerCoreCal > rowsPerCoreLower; rowsPerCoreCal /= 2) {
            if (reduceOpTensorShape[0] % (rowsPerCoreCal * core_num) == 0)
              break;
          }

          rowsPerCore = std::min<unsigned>(rowsPerCoreUpper, rowsPerCoreCal);
          rowsPerCore = std::max<unsigned>(rowsPerCore, rowsPerCoreLower);
          if (!getTensorColSize(mod) || colSize < rawColSize)
            rowsPerCore = 1;

          auto tensorType =
              cast<RankedTensorType>(reduceOp.getOperandTypes()[0]);
          checkGroupInfo(tensorType);
        } else {
          // 2D reductions along axis 0 do not fit the optimized tiling.
          allReducesOptimizable = false;
        }
      } else if (isAxisNone(reduceOp)) {
        canBeOpt = true;
      } else {
        // A reduce outside the optimized patterns (e.g. rank-1) is mixed
        // with optimized ones: disable the tiling optimization for the
        // module instead of aborting the compiler.
        allReducesOptimizable = false;
      }
    });

    if (!getTensorColSize(mod) || colSize < rawColSize)
      rowsPerCore = 1;

    return canBeOpt && allReducesOptimizable;
  }

  mlir::Operation *findRootOp(mlir::Operation *op) {
    mlir::Operation *rootOp = op;
    while (rootOp->getParentOp()) {
      rootOp = rootOp->getParentOp();
      if (rootOp->getParentOp() && isa<triton::FuncOp>(rootOp->getParentOp())) {
        return rootOp;
      }
    }
    return op;
  }

  void getOpUserChainFwd(llvm::SetVector<Operation *> &opChain, Operation *op,
                         Operation *curentOp) {
    opChain.insert(op);

    if (isa<triton::xpu::LM2GMOp, triton::xpu::LM2GMMaskOp,
            triton::xpu::BroadcastOp, triton::ExpandDimsOp, triton::SplatOp>(
            op) &&
        op != curentOp) {
      return;
    }

    for (auto userOp : op->getUsers()) {
      if (!opChain.contains(userOp)) {
        getOpUserChainFwd(opChain, userOp, curentOp);
      }
    }
  }

  void getOpDefChainBwd(llvm::SetVector<Operation *> &opChain, Operation *op,
                        Operation *curentOp) {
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

    if ((isa<mlir::arith::ConstantOp, triton::xpu::BroadcastOp,
             triton::ExpandDimsOp, triton::SplatOp, triton::ReduceOp>(op) ||
         noDefCnt == op->getNumOperands()) &&
        op != curentOp) {
      return;
    }

    // A loop-carried value is produced by the body's yield, not by the
    // scf.for's own operands. Cross that edge so a reduce feeding an
    // accumulator is still collected onto this chain; otherwise its 1-D store
    // chain is misclassified and gets the wrong (group-split) layout.
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      if (Operation *yieldOp = forOp.getBody()->getTerminator()) {
        for (auto operand : yieldOp->getOperands()) {
          getOpDefChainBwd(opChain, operand.getDefiningOp(), curentOp);
        }
      }
    }

    for (auto operand : op->getOperands()) {
      getOpDefChainBwd(opChain, operand.getDefiningOp(), curentOp);
    }
  }

  // findDefOpBwd, but crossing scf.for region edges: a loop-carried value is
  // produced by the body's yield, not by the for's operands. The accumulator
  // also passes through more arithmetic before the store (trapz does
  // `acc * dx`), so resolving only direct scf.for results is not enough.
  template <typename OpTy>
  static OpTy findDefOpBwdThruLoop(Value val,
                                   llvm::SmallPtrSetImpl<Operation *> &seen) {
    if (!val)
      return nullptr;
    Operation *op = val.getDefiningOp();
    if (!op || !seen.insert(op).second)
      return nullptr;
    if (auto found = dyn_cast<OpTy>(op))
      return found;
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      if (Operation *yieldOp = forOp.getBody()->getTerminator()) {
        for (auto operand : yieldOp->getOperands()) {
          if (auto found = findDefOpBwdThruLoop<OpTy>(operand, seen))
            return found;
        }
      }
    }
    for (auto operand : op->getOperands()) {
      if (auto found = findDefOpBwdThruLoop<OpTy>(operand, seen))
        return found;
    }
    return nullptr;
  }

  template <typename OpTy> static OpTy findDefOpBwdThruLoop(Value val) {
    llvm::SmallPtrSet<Operation *, 16> seen;
    return findDefOpBwdThruLoop<OpTy>(val, seen);
  }

  void dumpOpChain(bool dumpFlag, Operation *op,
                   SetVector<Operation *> &innerChain,
                   SetVector<Operation *> &outerChain) {
    if (dumpFlag) {
      LLVM_DEBUG({
        llvm::dbgs() << "\n[Current Op]:\n";
        op->dump();
        llvm::dbgs() << "\n[innerChain]:\n";
        for (auto innerOp : innerChain) {
          innerOp->dump();
        }
        llvm::dbgs() << "\n[outerChain]:\n";
        for (auto outerOp : outerChain) {
          outerOp->dump();
        }
      });
    }
  }

  // Split the ops in the module into two def-use chains by logical axis:
  //   - innerChain: ops assigned to the inner axis (axis 0)
  //   - outerChain: ops assigned to the outer axis (axis 1)
  //
  // The split starts from "anchor ops" (whose axis is known) and walks their
  // producer chains backwards via getOpDefChainBwd:
  //
  //   Walk 1 (anchor classification):
  //     * tt.expand_dims          -> axis decided directly by getAxis()
  //                                  (axis 0 -> inner, axis 1 -> outer);
  //                                  expand_dims itself is not part of the
  //                                  chain, only its producer is.
  //     * triton_xpu.broadcast    -> inferred by comparing src / result shape:
  //                                  broadcasting dim 0 means inner-axis chain,
  //                                  otherwise outer-axis chain.
  //     * triton_xpu.lm2gm[_mask] -> if the stored value comes from tt.reduce,
  //                                  the reduce's axis decides inner / outer.
  //
  //   Walk 2 (fallback classification for stores):
  //     For lm2gm[_mask] ops Walk 1 could not classify, walk up to the
  //     tt.make_range producer and inherit its chain.  Handles stores not fed
  //     by a reduce.
  //
  // The resulting innerChain / outerChain are used by later passes (e.g.
  // recoverMakeRange) to assign different encodings per inner / outer axis.
  void getChain(ModuleOp &mod, SetVector<Operation *> &innerChain,
                SetVector<Operation *> &outerChain) {
    // Walk 1: classify ops via unambiguous anchors.
    mod.walk([&](mlir::Operation *op) {
      llvm::TypeSwitch<Operation *>(op)
          .Case<triton::ExpandDimsOp>([&](triton::ExpandDimsOp expandDimOp) {
            auto srcTy =
                dyn_cast<RankedTensorType>(expandDimOp.getSrc().getType());
            auto resTy =
                dyn_cast<RankedTensorType>(expandDimOp.getResult().getType());
            if (!srcTy || !resTy)
              return;
            if (expandDimOp.getAxis() == 0) {
              getOpDefChainBwd(innerChain, expandDimOp, expandDimOp);
              innerChain.remove(expandDimOp);
            } else if (expandDimOp.getAxis() == 1) {
              getOpDefChainBwd(outerChain, expandDimOp, expandDimOp);
              outerChain.remove(expandDimOp);
            } else {
              llvm_unreachable("expand dim axis must be 0 or 1");
            }
            dumpOpChain(dumpFlag, expandDimOp, innerChain, outerChain);
          })
          .Case<triton::xpu::BroadcastOp>(
              [&](triton::xpu::BroadcastOp broadcastOp) {
                auto srcTy =
                    dyn_cast<RankedTensorType>(broadcastOp.getSrc().getType());
                auto resTy = dyn_cast<RankedTensorType>(
                    broadcastOp.getResult().getType());
                if (srcTy && resTy) {
                  auto srcShape = srcTy.getShape();
                  auto resShape = resTy.getShape();
                  assert(srcShape.size() <= 2);
                  assert(resShape.size() <= 2);
                  assert(srcShape.size() == resShape.size());
                  if (srcShape[0] != resShape[0]) {
                    // Unequal dim 0 shape means in the inner axis op chain.
                    getOpDefChainBwd(innerChain, broadcastOp, broadcastOp);
                    innerChain.remove(broadcastOp);
                  } else {
                    getOpDefChainBwd(outerChain, broadcastOp, broadcastOp);
                    outerChain.remove(broadcastOp);
                  }
                }
                dumpOpChain(dumpFlag, broadcastOp, innerChain, outerChain);
              })
          .Case<triton::xpu::LM2GMOp, triton::xpu::LM2GMMaskOp>(
              [&](auto lm2gmOp) {
                auto reduceOp =
                    findDefOpBwdThruLoop<triton::ReduceOp>(lm2gmOp.getValue());
                if (!reduceOp)
                  return;
                if (reduceOp.getAxis() == 0) {
                  getOpDefChainBwd(innerChain, lm2gmOp, lm2gmOp);
                } else if (reduceOp.getAxis() == 1) {
                  getOpDefChainBwd(outerChain, lm2gmOp, lm2gmOp);
                } else {
                  llvm_unreachable("reduce axis must be 0 or 1");
                }
              });
    });
    // Walk 2: fallback for lm2gm[_mask] not classified by Walk 1; inherit
    // chain membership from a backward MakeRangeOp producer.
    mod.walk([&](mlir::Operation *op) {
      llvm::TypeSwitch<Operation *>(op)
          .Case<triton::xpu::LM2GMOp, triton::xpu::LM2GMMaskOp>(
              [&](auto lm2gmOp) {
                // Skip if already classified by Walk 1 (e.g., via ReduceOp).
                if (innerChain.contains(lm2gmOp) ||
                    outerChain.contains(lm2gmOp))
                  return;
                auto rangeOp = findDefOpBwdThruLoop<triton::MakeRangeOp>(
                    lm2gmOp.getValue());
                if (!rangeOp)
                  return;
                if (innerChain.contains(rangeOp)) {
                  getOpDefChainBwd(innerChain, lm2gmOp, lm2gmOp);
                } else if (outerChain.contains(rangeOp)) {
                  getOpDefChainBwd(outerChain, lm2gmOp, lm2gmOp);
                }
                dumpOpChain(dumpFlag, lm2gmOp, innerChain, outerChain);
              });
    });
  }

  // The common mrOp will be shared while row_size = col_size.
  // In this case, we need to create a new mrOp for innerChain.
  // The two mrOp will be modified with different [inner/outer] encodings.
  void recoverMakeRange(ModuleOp &mod) {
    mod.walk([&](triton::MakeRangeOp rangeOp) {
      OpBuilder builder(rangeOp);
      auto loc = rangeOp.getLoc();
      // Get the Value (the result of the MakeRangeOp)
      mlir::Value rangeValue = rangeOp.getResult();
      // Use a list to hold the operands to modify. Iterating over users
      // while modifying is generally unsafe/tricky.
      llvm::SmallVector<mlir::OpOperand *> usesToChange;
      // Collect all uses (mlir::OpOperand*) except the first one (i=0)
      for (auto &&[i, use] : llvm::enumerate(rangeValue.getUses())) {
        if (i > 0) {
          usesToChange.push_back(&use);
        }
      }
      // Now, iterate over the collected OpOperands and perform the fix
      for (mlir::OpOperand *operandToChange : usesToChange) {
        // 1. Clone the operation
        auto newRangeOp = builder.create<triton::MakeRangeOp>(
            loc, rangeOp.getType(), rangeOp.getStart(), rangeOp.getEnd());
        // 2. Set the operand to use the new operation's result
        operandToChange->set(newRangeOp.getResult());
      }
    });
  }

  // Modify All Op Encoding
  void modifyOpEncoding(ModuleOp &mod, MLIRContext *context,
                        SetVector<Operation *> &innerChain,
                        SetVector<Operation *> &outerChain) {
    size_t ngroup = 1;
    size_t groupsize = 64;
    bool isFirst = true;

    auto getGroupInfo = [&](RankedTensorType tensorType) {
      if (auto globalEncoding = dyn_cast<triton::xpu::ClusterLayoutAttr>(
              tensorType.getEncoding())) {
        auto shape = tensorType.getShape();
        size_t _ngroup = product(globalEncoding.getGroupsPerCluster());
        size_t _groupsize = product(globalEncoding.getCoresPerGroup());
        size_t _sizePerCore = product(globalEncoding.getSizePerCore());
        size_t ncore = _ngroup * _groupsize;
        size_t m = shape.front();
        size_t n = shape.back();
        size_t newgroupsize =
            ceil<size_t>(n, static_cast<size_t>(this->bufferSize));
        newgroupsize = roundupPow2(newgroupsize);
        // min is for not using the whole 64 cores case
        size_t newngroup = std::min(ceil<size_t>(ncore, newgroupsize), m);
        newgroupsize = std::min(ceil<size_t>(ncore, newngroup), n);
        if (isFirst) {
          ngroup = newngroup;
          groupsize = newgroupsize;
        } else {
          assert(ngroup == newngroup && "reduce ngroup is not consistent");
          assert(groupsize == newgroupsize &&
                 "reduce groupsize is not consistent");
        }
        isFirst = false;
      }
    };

    // Step 0. Get Group Info
    if (this->groupsPerCluster > 1) {
      ngroup = this->groupsPerCluster;
      assert(this->coreNum % ngroup == 0 &&
             "groups_per_cluster only could be 1, 2, 4, 8, 16, 32, 64");
      groupsize = ceil<size_t>(this->coreNum, ngroup);
    } else {
      mod.walk([&](triton::ReduceOp reduceOp) {
        auto tensorType =
            dyn_cast<RankedTensorType>(reduceOp.getOperandTypes()[0]);
        if (!tensorType)
          return;

        if (tensorType.getShape().size() == 2) {
          getGroupInfo(tensorType);
          return;
        }

        if (!isAxisNone(reduceOp))
          return;

        auto reshapeOp =
            reduceOp.getSrcs()[0].getDefiningOp<triton::ReshapeOp>();
        if (!reshapeOp)
          return;

        auto reshapeResTy =
            dyn_cast<RankedTensorType>(reshapeOp.getResult().getType());
        if (!reshapeResTy || reshapeResTy.getShape().size() != 1)
          return;

        getGroupInfo(cast<RankedTensorType>(reshapeOp.getOperand().getType()));
      });
    }
    LLVM_DEBUG(llvm::dbgs() << "[Reduction SoftGroup]: "
                            << "GroupNum = " << ngroup
                            << ", GroupSize = " << groupsize << "\n");

    // 3.6: Keep module-level ttg.threads-per-warp / ttg.num-warps consistent
    // with the new ClusterLayout we are about to install.
    // upstream TritonGPUVerifyTensorLayoutInterface (lib/Dialect/TritonGPU/IR/
    // Dialect.cpp:3268) runs between every pass with verify_each=true and
    // checks ttg.slice<{parent=#triton_xpu.cluster}> against these module
    // attrs. coresPerGroup product == threads-per-warp, groupsPerCluster
    // product == num-warps. 3.0 had no such verifier; 3.6 enforces it.
    {
      Builder b(context);
      mod->setAttr(::mlir::triton::gpu::AttrNumThreadsPerWarp,
                   b.getI32IntegerAttr(static_cast<int32_t>(groupsize)));
      mod->setAttr(::mlir::triton::gpu::AttrNumWarpsName,
                   b.getI32IntegerAttr(static_cast<int32_t>(ngroup)));
    }

    // Step 1. Modify All Op Encoding
    mod.walk([&](mlir::Operation *op) {
      auto opResults = op->getResults();
      for (auto opResult : opResults) {
        if (auto resTy = dyn_cast<RankedTensorType>(opResult.getType())) {
          auto shape = resTy.getShape();
          auto elemTy = resTy.getElementType();
          auto encoding = resTy.getEncoding();
          Attribute newEncoding; // newEncoding

          if (auto globalEncoding =
                  dyn_cast<triton::xpu::ClusterLayoutAttr>(encoding)) {
            newEncoding = getOptimizedGEncoding(
                context, resTy, innerChain, outerChain, op, ngroup, groupsize);
          } else if (auto sliceEncoding =
                         dyn_cast<triton::gpu::SliceEncodingAttr>(encoding)) {
            // must be globalEncoding
            if (auto parentEncoding = dyn_cast<triton::xpu::ClusterLayoutAttr>(
                    sliceEncoding.getParent())) {
              // Build a padded 2D type with the parent ClusterLayoutAttr so
              // that getOptimizedGEncoding can process it (it requires
              // ClusterLayoutAttr encoding, not SliceEncodingAttr).
              auto paddedShape = sliceEncoding.paddedShape(shape);
              auto paddedTy =
                  RankedTensorType::get(paddedShape, elemTy, parentEncoding);
              auto newParentEncoding =
                  getOptimizedGEncoding(context, paddedTy, innerChain,
                                        outerChain, op, ngroup, groupsize);
              // Pass paddedTy (not resTy): getOptimizedGEncoding only matches
              // ClusterLayoutAttr, so handing it resTy (which carries
              // SliceEncoding) returns null. The null guard stays as a
              // safety net because 3.6 requires the parent to be a
              // DistributedEncodingTrait, and casting null would abort;
              // Step 2.2/2.4 overwrite the encoding later anyway.
              if (newParentEncoding) {
                newEncoding = triton::gpu::SliceEncodingAttr::get(
                    context, sliceEncoding.getDim(),
                    cast<triton::gpu::DistributedEncodingTrait>(
                        static_cast<Attribute>(newParentEncoding)));
              }
            } else {
              llvm_unreachable("Unsupported SliceEncoding's Parent Attribute");
            }
          } else {
            llvm_unreachable("Unsupported Encoding Attribute");
          }
          if (!newEncoding)
            continue;
          auto newResTy = RankedTensorType::get(shape, elemTy, newEncoding);
          opResult.setType(newResTy);
        }
      }
    });

    if (dumpFlag) {
      bool dump_module = true;
      LLVM_DEBUG(bool dump_module = true;
                 llvm::dbgs() << "\n after modify encoding module \n";
                 mod.walk([&](mlir::Operation *op) {
                   if (dump_module) {
                     mlir::ModuleOp module =
                         op->getParentOfType<mlir::ModuleOp>();
                     module.dump();
                     dump_module = false;
                     llvm::dbgs() << "\n";
                   }
                 }););
    }

    // Step 2. Special Modification For [constOp, expandDimsOp, reduceOp,
    // forOp] Step 2.1. ConstOp: value's encoding is not modified before
    // this walk
    mod.walk([&](arith::ConstantOp constOp) {
      auto newValue = constOp.getValue();
      if (auto attr = dyn_cast<mlir::DenseElementsAttr>(constOp.getValue())) {
        newValue = DenseElementsAttr::getFromRawBuffer(
            mlir::cast<ShapedType>(constOp.getType()), attr.getRawData());
      }
      OpBuilder builder(constOp);
      auto loc = constOp.getLoc();
      auto newConstOp = builder.create<mlir::arith::ConstantOp>(
          loc, constOp.getType(), newValue);

      constOp.replaceAllUsesWith(newConstOp.getResult());
      constOp.erase();
    });

    // Step 2.2. ExpandDimsOp: it expands the data dimension, so its prev
    // cvtOp's correct encoding should be inferd by its operand. cvtOp is
    // actually generated after expandDimsOp, so we need to modify the
    // encoding of the previous cvtOp after determining the shape of
    // expandDimsOp.
    mod.walk([&](triton::ExpandDimsOp expandOp) {
      auto expandOpType = cast<RankedTensorType>(expandOp.getType());
      auto globalEncoding =
          cast<triton::xpu::ClusterLayoutAttr>(expandOpType.getEncoding());

      if (auto cvtOp =
              expandOp.getSrc().getDefiningOp<triton::xpu::ConvertLayoutOp>()) {
        auto cvtOpType = cast<RankedTensorType>(cvtOp.getType());
        auto sliceEncoding =
            cast<triton::gpu::SliceEncodingAttr>(cvtOpType.getEncoding());

        auto newSliceEncoding = triton::gpu::SliceEncodingAttr::get(
            context, sliceEncoding.getDim(),
            cast<triton::gpu::DistributedEncodingTrait>(
                static_cast<Attribute>(globalEncoding)));
        auto newResTy = RankedTensorType::get(
            cvtOpType.getShape(), cvtOpType.getElementType(), newSliceEncoding);

        cvtOp->getResult(0).setType(newResTy);
      } else {
        llvm_unreachable("ExpandDimsOp With Error Operand");
      }
    });

    // Step 2.3. ForOp: we need to modify forOp's argTy, args can't be
    // walked.
    mod.walk([&](scf::ForOp forOp) {
      auto forBody = forOp.getBody();
      // modify forOp's argTy
      auto forArgs = forBody->getArguments();
      for (auto forArg : forArgs) {
        if (auto argTy = dyn_cast<RankedTensorType>(forArg.getType())) {
          auto shape = argTy.getShape();
          auto elemTy = argTy.getElementType();
          auto argEncoding =
              cast<triton::xpu::ClusterLayoutAttr>(argTy.getEncoding());

          auto newArgEncoding = getOptimizedGEncoding(
              context, argTy, innerChain, outerChain, forOp, ngroup, groupsize);
          auto newArgTy = RankedTensorType::get(shape, elemTy, newArgEncoding);

          forArg.setType(newArgTy);
        }
      }

      // modify forOp's resTy
      auto forResults = forOp->getResults();
      for (auto forRes : forResults) {
        if (auto argTy = dyn_cast<RankedTensorType>(forRes.getType())) {
          auto shape = argTy.getShape();
          auto elemTy = argTy.getElementType();
          auto argEncoding =
              cast<triton::xpu::ClusterLayoutAttr>(argTy.getEncoding());

          auto newArgEncoding = getOptimizedGEncoding(
              context, argTy, innerChain, outerChain, forOp, ngroup, groupsize);
          auto newArgTy = RankedTensorType::get(shape, elemTy, newArgEncoding);

          forRes.setType(newArgTy);
        }
      }
    });

    // Step 2.4. ReduceOp: it reduces the data dimension, so its correct
    // encoding should be inferd by its input type.
    mod.walk([&](triton::ReduceOp redOp) {
      assert(redOp->getNumResults() == redOp->getNumOperands());
      for (int i = 0; i < redOp->getNumResults(); ++i) {
        if (auto resTy =
                dyn_cast<RankedTensorType>(redOp.getResult()[i].getType())) {
          // auto resTy =
          // cast<RankedTensorType>(redOp.getResult()[i].getType());
          auto srcTy = cast<RankedTensorType>(redOp.getOperandTypes()[i]);

          auto resSliceEncoding =
              cast<triton::gpu::SliceEncodingAttr>(resTy.getEncoding());
          auto srcGlobalEncoding =
              cast<triton::xpu::ClusterLayoutAttr>(srcTy.getEncoding());

          auto newEncoding = triton::gpu::SliceEncodingAttr::get(
              context, resSliceEncoding.getDim(),
              cast<triton::gpu::DistributedEncodingTrait>(
                  static_cast<Attribute>(srcGlobalEncoding)));
          auto newResTy = RankedTensorType::get(
              resTy.getShape(), resTy.getElementType(), newEncoding);

          redOp->getResult(i).setType(newResTy);
        }
      }
    });

    // Step 2.5. ReshapeOp: it changes the data dimension, so its correct
    // encoding should be inferd by its input type.
    mod.walk([&](triton::ReshapeOp reshapeOp) {
      if (auto reshapeResTy =
              dyn_cast<RankedTensorType>(reshapeOp.getResult().getType())) {
        auto reshapeResShape = reshapeResTy.getShape();
        if (reshapeResShape.size() == 1) {
          unsigned ncore = ngroup * groupsize;
          std::vector<unsigned> newSizePerCore = {
              ceil<unsigned>(reshapeResShape[0], ncore)};
          std::vector<unsigned> newCoresPerGroup = {ncore};
          std::vector<unsigned> newGroupsPerCluster = {1};
          std::vector<unsigned> order = {0};
          Attribute newReshapeResEncoding = triton::xpu::ClusterLayoutAttr::get(
              context, newSizePerCore, newCoresPerGroup, newGroupsPerCluster,
              order);
          auto newReshapeResTy = RankedTensorType::get(
              reshapeResShape, reshapeResTy.getElementType(),
              newReshapeResEncoding);
          reshapeOp.getResult().setType(newReshapeResTy);
        }
      }
    });
  }

  // Add ConvertLayout For Braoadcast
  void addCvtForBCOp(ModuleOp &mod, MLIRContext *context) {
    mod.walk([&](triton::xpu::BroadcastOp bcOp) {
      auto resTy = cast<RankedTensorType>(bcOp.getResult().getType());
      auto resEncoding =
          cast<triton::xpu::ClusterLayoutAttr>(resTy.getEncoding());
      auto finEncoding = triton::xpu::ClusterLayoutAttr::get(
          context, resEncoding.getSizePerCore(), resEncoding.getCoresPerGroup(),
          resEncoding.getGroupsPerCluster(), {0, 1});
      auto finTy = RankedTensorType::get(
          resTy.getShape(), getElementTypeOrSelf(resTy), finEncoding);

      OpBuilder builder(bcOp);
      auto newBCOp = builder.create<triton::xpu::BroadcastOp>(
          bcOp->getLoc(), resTy, bcOp.getSrc());
      auto cvt = builder.create<triton::xpu::ConvertLayoutOp>(bcOp->getLoc(),
                                                              finTy, newBCOp);

      bcOp.replaceAllUsesWith(cvt.getResult());
      bcOp->erase();
    });
  }

  void computeAutoGroupsPerCluster(ModuleOp &mod) {
    int64_t maxNumElements = 0;
    unsigned maxN = 0;
    unsigned maxElemBytes = 0;

    auto updateMaxTensor = [&](Type type) {
      auto tensorType = dyn_cast<RankedTensorType>(type);
      if (!tensorType || tensorType.getShape().size() != 2)
        return;

      auto elemTy = tensorType.getElementType();
      if (!elemTy.isIntOrFloat())
        return;

      auto shape = tensorType.getShape();
      if (shape[0] <= 0 || shape[1] <= 0)
        return;

      int64_t numElements = shape[0] * shape[1];
      if (numElements <= maxNumElements)
        return;

      maxNumElements = numElements;
      maxN = shape[1];
      maxElemBytes = std::max<unsigned>(elemTy.getIntOrFloatBitWidth() / 8, 1);
    };

    mod.walk([&](Operation *op) {
      if (isa<triton::xpu::ConvertLayoutOp, triton::ExpandDimsOp,
              triton::xpu::BroadcastOp>(op))
        return;
      for (auto result : op->getResults())
        updateMaxTensor(result.getType());
      for (auto operand : op->getOperands())
        updateMaxTensor(operand.getType());
    });

    if (!maxNumElements)
      return;

    unsigned elemNumPerBuffer =
        std::max<unsigned>(this->bufferSize / maxElemBytes, 1);
    unsigned ngroupnum = roundupPow2(ceil<unsigned>(maxN, elemNumPerBuffer));
    ngroupnum = std::min<unsigned>(ngroupnum, this->coreNum);
    this->groupsPerCluster = this->coreNum / ngroupnum;
  }

  void addTensorColSizeForMemoryOp(ModuleOp &mod, MLIRContext *context) {
    mod.walk([&](triton::xpu::GM2LMOp gm2lmOp) {
      auto resTy = cast<RankedTensorType>(gm2lmOp.getResult().getType());
      auto resShape = resTy.getShape();

      if (resShape.size() == 2 && resShape[0] > core_num) {
        OpBuilder builder(gm2lmOp);
        gm2lmOp->setAttr("tensorColSize",
                         builder.getSI32IntegerAttr(
                             std::min((unsigned)resShape[1], rawColSize)));
      }
    });

    mod.walk([&](triton::xpu::LM2GMOp lm2gmOp) {
      auto resTy = cast<RankedTensorType>(lm2gmOp.getValue().getType());
      auto resShape = resTy.getShape();

      if (resShape.size() == 2 && resShape[0] > core_num) {
        OpBuilder builder(lm2gmOp);
        lm2gmOp->setAttr("tensorColSize",
                         builder.getSI32IntegerAttr(
                             std::min((unsigned)resShape[1], rawColSize)));
      }
    });

    mod.walk([&](triton::xpu::GM2LMMaskOp gm2lmOp) {
      auto resTy = cast<RankedTensorType>(gm2lmOp.getResult().getType());
      auto resShape = resTy.getShape();

      if (resShape.size() == 2 && resShape[0] > core_num) {
        OpBuilder builder(gm2lmOp);
        gm2lmOp->setAttr("tensorColSize",
                         builder.getSI32IntegerAttr(
                             std::min((unsigned)resShape[1], rawColSize)));
      }
    });

    mod.walk([&](triton::xpu::LM2GMMaskOp lm2gmOp) {
      auto resTy = cast<RankedTensorType>(lm2gmOp.getValue().getType());
      auto resShape = resTy.getShape();

      if (resShape.size() == 2 && resShape[0] > core_num) {
        OpBuilder builder(lm2gmOp);
        lm2gmOp->setAttr("tensorColSize",
                         builder.getSI32IntegerAttr(
                             std::min((unsigned)resShape[1], rawColSize)));
      }
    });

    mod.walk([&](triton::xpu::LoadOp loadOp) {
      auto resTy = cast<RankedTensorType>(loadOp.getResult().getType());
      auto resShape = resTy.getShape();

      if (resShape.size() == 2 && resShape[0] > core_num) {
        OpBuilder builder(loadOp);
        loadOp->setAttr("tensorColSize",
                        builder.getSI32IntegerAttr(resShape[1]));
      }
    });

    mod.walk([&](triton::xpu::StoreOp storeOp) {
      auto resTy = cast<RankedTensorType>(storeOp.getValue().getType());
      auto resShape = resTy.getShape();

      if (resShape.size() == 2 && resShape[0] > core_num) {
        OpBuilder builder(storeOp);
        storeOp->setAttr("tensorColSize",
                         builder.getSI32IntegerAttr(resShape[1]));
      }
    });
  }

  // ---------------------------------------------------------------------
  // Reconcile ClusterLayout encodings so that every elementwise op and every
  // scf.for region-carried value has operands and results that agree on one
  // encoding.
  //
  // modifyOpEncoding() assigns an encoding to each op result independently,
  // from the axis chain that op belongs to. A value consumed by ops on
  // different chains therefore reaches a consumer carrying an encoding that
  // differs from the one the consumer uses. This routine walks those edges and
  // inserts a triton_xpu.convert_layout to bring each operand into the encoding
  // its consumer expects -- the same mechanism addCvtForBCOp / Step 2.2 use.
  //
  // A convert is inserted only where an operand's encoding actually differs
  // from the target, so operands that already agree are left untouched.
  // ---------------------------------------------------------------------
  bool requiresUniformEncoding(Operation *op) {
    // Ops whose verifier enforces operand==result encoding must be reconciled:
    // CoreTiling assigns encodings per axis-chain, so an operand can reach such
    // an op on a different chain than its result. tt.addptr is the trigger (a
    // 1-D store offset reusing a row index routed onto the 2-D address chain);
    // shape-changing ops (splat/broadcast/expand_dims) carry the trait too but
    // are skipped by Pass A's same-shape guard, so including them is a no-op.
    if (op->hasTrait<mlir::OpTrait::SameOperandsAndResultEncoding>())
      return true;
    // Elementwise arith/math ops require all tensor operands and the result to
    // share one encoding; those are the ops this routine unifies. Structural
    // ops (expand_dims/broadcast/reduce/reshape/convert_layout/for/yield) carry
    // their own encoding handling and are left to it.
    if (auto *d = op->getDialect()) {
      StringRef ns = d->getNamespace();
      return ns == "arith" || ns == "math";
    }
    return false;
  }

  // Insert a convert_layout so `use` sees `targetEnc` (same shape + elem type).
  // No-op when the operand is not a ranked tensor, has no target, or already
  // carries the target encoding.
  void bridgeOperandEncoding(OpOperand &use, Attribute targetEnc) {
    auto opndTy = dyn_cast<RankedTensorType>(use.get().getType());
    if (!opndTy || !targetEnc || opndTy.getEncoding() == targetEnc)
      return;
    Operation *owner = use.getOwner();
    OpBuilder builder(owner);
    auto targetTy = RankedTensorType::get(opndTy.getShape(),
                                          opndTy.getElementType(), targetEnc);
    auto cvt = builder.create<triton::xpu::ConvertLayoutOp>(
        owner->getLoc(), targetTy, use.get());
    use.set(cvt.getResult());
  }

  void reconcileClusterEncodings(ModuleOp &mod, MLIRContext *context) {
    // Pass A: elementwise ops -> unify every same-shape tensor operand to the
    // op's first ranked-tensor result encoding.
    mod.walk([&](Operation *op) {
      if (!requiresUniformEncoding(op))
        return;
      RankedTensorType resTy;
      for (auto res : op->getResults()) {
        if (auto rt = dyn_cast<RankedTensorType>(res.getType())) {
          resTy = rt;
          break;
        }
      }
      if (!resTy)
        return;
      Attribute target = resTy.getEncoding();
      if (!target)
        return;
      for (auto &operand : op->getOpOperands()) {
        auto opndTy = dyn_cast<RankedTensorType>(operand.get().getType());
        if (!opndTy)
          continue;
        // Only pure encoding differences (same shape); a differing shape is
        // not an elementwise encoding mismatch and must not be touched.
        if (opndTy.getShape() != resTy.getShape())
          continue;
        bridgeOperandEncoding(operand, target);
      }
    });

    // Pass B: scf.for region-carried values. The loop verifier requires
    // init == iterArg == result == yield encodings. Step 2.3 already set
    // iterArg and result to the same (forOp) encoding, so bridge the init
    // operands and the yield operands to that encoding.
    mod.walk([&](scf::ForOp forOp) {
      unsigned ctrl = forOp.getNumControlOperands();
      auto iterArgs = forOp.getRegionIterArgs();
      for (auto &&[idx, iterArg] : llvm::enumerate(iterArgs)) {
        auto argTy = dyn_cast<RankedTensorType>(iterArg.getType());
        if (!argTy)
          continue;
        bridgeOperandEncoding(forOp->getOpOperand(ctrl + idx),
                              argTy.getEncoding());
      }
    });
    mod.walk([&](scf::YieldOp yieldOp) {
      Operation *parent = yieldOp->getParentOp();
      if (!parent || !isa<scf::ForOp, scf::IfOp>(parent))
        return;
      for (auto &operand : yieldOp->getOpOperands()) {
        unsigned i = operand.getOperandNumber();
        if (i >= parent->getNumResults())
          continue;
        auto resTy = dyn_cast<RankedTensorType>(parent->getResult(i).getType());
        if (!resTy)
          continue;
        bridgeOperandEncoding(operand, resTy.getEncoding());
      }
    });
  }

  void runOnOperation() override {
    mlir::MLIRContext *context = &getContext();
    mlir::ModuleOp mod = getOperation();

    if (this->tritonAutoCoreTiling) {
      computeAutoGroupsPerCluster(mod);
      LLVM_DEBUG(llvm::dbgs() << "CoreTiling AutoTiling: "
                              << this->groupsPerCluster << "\n");
    }

    // Step 1. Check If Can Be Optimized
    if (!canBeOptimized(mod) && this->groupsPerCluster == 1)
      return;

    // Step 2. Recover MakeRange If It's A Common Op
    recoverMakeRange(mod);

    // Step . Collect innerChain && outerChain
    SetVector<Operation *> innerChain;
    SetVector<Operation *> outerChain;
    getChain(mod, innerChain, outerChain);

    // Step 3. Modify All Op Encoding With Optimization Rules
    modifyOpEncoding(mod, context, innerChain, outerChain);

    // Step 4. Add ConvertLayout For Braoadcast
    // This step can be eliminated if we set sizePerBank with its shape
    if (rowsPerCore > 1) {
      addCvtForBCOp(mod, context);
    }

    // Step 5. Add tensorColSize Attr for GM2LMOp
    // This step can be eliminated if we set sizePerBank with its shape
    if (rowsPerCore > 1) {
      addTensorColSizeForMemoryOp(mod, context);
    }

    // Step 6. Reconcile ClusterLayout encodings across op/region edges.
    reconcileClusterEncodings(mod, context);

    if (rowsPerCore == 1)
      LLVM_DEBUG(llvm::dbgs() << "Core Tiling M-ColSize Opt Hit!\n");
    else if (rowsPerCore > 1)
      LLVM_DEBUG(llvm::dbgs() << "Core Tiling S-ColSize Opt Hit!\n");
  }

private:
  unsigned rowsPerCore = 1;
  unsigned rawColSize = 0;
  unsigned core_num = 64;
};

} // namespace xpu
} // namespace triton

} // namespace mlir
