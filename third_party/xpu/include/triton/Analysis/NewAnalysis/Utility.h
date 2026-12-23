#ifndef TRITONXPU_ANALYSIS_UTILITY_H
#define TRITONXPU_ANALYSIS_UTILITY_H

#include "third_party/xpu/include/triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"

#include "triton/Dialect/TritonXPU/IR/Dialect.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/Casting.h"
#include <unordered_set>
#include <vector>

namespace mlir {

#define XPU_MEMORY_OP                                                          \
  triton::xpu::GM2LMOp, triton::xpu::LM2GMOp, triton::xpu::SM2GMOp

template <class T> struct is_xpu_memory_op {
  static const bool value = false;
};
template <> struct is_xpu_memory_op<triton::xpu::GM2LMOp> {
  static const bool value = true;
};
template <> struct is_xpu_memory_op<triton::xpu::LM2GMOp> {
  static const bool value = true;
};
template <> struct is_xpu_memory_op<triton::xpu::SM2GMOp> {
  static const bool value = true;
};

#define XPU_MEMORY_MASK_OP                                                     \
  triton::xpu::GM2LMMaskOp, triton::xpu::LM2GMMaskOp, triton::xpu::SM2GMMaskOp

template <class T> struct is_xpu_memory_mask_op {
  static const bool value = false;
};
template <> struct is_xpu_memory_op<triton::xpu::GM2LMMaskOp> {
  static const bool value = true;
};
template <> struct is_xpu_memory_op<triton::xpu::LM2GMMaskOp> {
  static const bool value = true;
};
template <> struct is_xpu_memory_op<triton::xpu::SM2GMMaskOp> {
  static const bool value = true;
};

#define ARITH_PTR_UNARY_OP arith::ExtSIOp

#define ARITH_PTR_BINARY_OP                                                    \
  arith::DivSIOp, arith::RemSIOp, arith::MulIOp, arith::AddIOp, arith::SubIOp

#define XPU_VVECTORIZED_BINARY_OP                                              \
  triton::xpu::VvaddFOp, triton::xpu::VvmulFOp, triton::xpu::VvsubFOp,         \
      triton::xpu::VvmaxFOp, triton::xpu::VvxorIOp

#define XPU_SVECTORIZED_BINARY_OP                                              \
  triton::xpu::SvaddFOp, triton::xpu::SvmulFOp, triton::xpu::SvsubFOp,         \
      triton::xpu::SvmaxFOp

#define COMBINE_BINARY_OP                                                      \
  arith::AddFOp, arith::MulFOp, arith::MaxNumFOp, arith::MinNumFOp,            \
      arith::OrIOp, arith::XOrIOp, arith::AndIOp

// The full combine-region op set for reduce/scan vectorization. The integer ops
// (cmpi, int arithmetic, signed/unsigned int max/min, int div) and the
// NaN-propagating float max/min were once gated to TLE kernels only; that gate
// is lifted (KTC-148) -- they are admitted for every kernel. The retype Cases
// in Vectorize.cpp and the emitCombineOp arms in ReduceOpToLLVM.cpp already
// list them, and the select element-type gate in VectorizabilityAnalysis
// matches what VSelectOpConversion lowers (F16/F32/i32; i8/i16 have no vector
// select).
#define COMBINE_OP                                                             \
  COMBINE_BINARY_OP, arith::CmpFOp, arith::CmpIOp, arith::AddIOp,              \
      arith::SubIOp, arith::MulIOp, arith::MaxSIOp, arith::MinSIOp,            \
      arith::MaxUIOp, arith::MinUIOp, arith::MaximumFOp, arith::MinimumFOp,    \
      arith::DivSIOp, arith::DivUIOp

enum class OffsetState {
  Unknown = -1,
  DiscreteSame = 0,
  Continuous = 1,
  Discrete = 2,
  LocallyContinuous = 3,
  LocallyScalar = 4
};

enum class ElemState {
  SS = 0, /*00*/
  SV = 1, /*01*/
  VS = 2, /*10*/
  VV = 3  /*11*/
};

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const OffsetState &state);

enum class AtomicMaskCond {
  PostiveCond = 1,
  NegativeCond = -1,
  NonActivate = 0,
};

enum class AtomicMaskType {
  NaiveMask = 1,
  OptimizationMask = 2,
};

enum class XPUArch { XPU2 = 2, XPU3 = 3 };

enum class MemCpyType { GM2LM = 0, LM2GM = 1, GM2SM = 2, SM2GM = 3 };

class SMHelper {
public:
  explicit SMHelper(Operation *op) : op(op) {}

  void setOffset(int64_t offset) { smOffsetMap[op] = offset; }

  int64_t getOffset() {
    int64_t offset = 0;
    if (hasOffset()) {
      offset = smOffsetMap[op];
    }
    return offset;
  }

  bool hasOffset() { return smOffsetMap.find(op) != smOffsetMap.end(); }

private:
  Operation *op;
  static std::map<Operation *, int64_t> smOffsetMap;
};

size_t previousPowerOf2(size_t n);

Type addrspaceCast(Type type, int addressSpace);

bool inOpChain(llvm::SetVector<Operation *> &opChain, Operation *op);

void getOpChainBwd(llvm::SetVector<Operation *> &opChain, Operation *op);
void getOpChainFwd(llvm::SetVector<Operation *> &opChain, Operation *op);
void getOpTreeBwd(
    llvm::SetVector<Operation *> &opTree,
    llvm::SetVector<Operation *> &visitedOps, Operation *op,
    const llvm::SmallPtrSetImpl<mlir::Value> *stopValues = nullptr);
void getOpTreeBwd(
    llvm::SetVector<Operation *> &opTree,
    llvm::SetVector<Operation *> &visitedOps, Operation *op, Block *block,
    const llvm::SmallPtrSetImpl<mlir::Value> *stopValues = nullptr);
void checkDefUseShapeMatch(ModuleOp &m, MLIRContext *context);

llvm::SmallVector<Operation *>
sortOpTreeBwd(llvm::SmallVector<Operation *> &opTree);
llvm::SetVector<Operation *>
sortOpTreeBwd(llvm::SetVector<Operation *> &opTree);
llvm::SetVector<Operation *> sortOpTree(llvm::SetVector<Operation *> &opTree);

bool inSameSCFIfBlock(llvm::SetVector<Operation *> &storeOps,
                      Operation *storeOp);

void getOpLine(ModuleOp &m, DenseMap<mlir::Operation *, unsigned> &op2Line);

int64_t getTensorSize(Type type);

template <typename... opTypes>
Operation *findUserOpImpl(Operation *op,
                          llvm::SetVector<Operation *> &visitedOps) {
  if (!op || op->use_empty() || visitedOps.contains(op))
    return nullptr;

  visitedOps.insert(op);

  if (isa<opTypes...>(op)) {
    return op;
  }

  for (Operation *user : op->getUsers()) {
    Operation *userOp = findUserOpImpl<opTypes...>(user, visitedOps);
    if (userOp) {
      return userOp;
    }
  }

  return nullptr;
}

template <typename... opTypes> Operation *findUserOp(Operation *op) {
  llvm::SetVector<Operation *> visitedOps;
  return findUserOpImpl<opTypes...>(op, visitedOps);
}

template <typename opType>
std::vector<Operation *> findAllTypeUserOps(Operation *startOp) {
  std::vector<Operation *> found;
  if (!startOp)
    return found;

  std::unordered_set<Operation *> visited;
  std::deque<Operation *> q;

  visited.insert(startOp);
  q.push_back(startOp);

  while (!q.empty()) {
    Operation *cur = q.front();
    q.pop_front();

    for (Value res : cur->getResults()) {
      for (Operation *userOp : res.getUsers()) {
        if (!userOp)
          continue;
        if (visited.insert(userOp).second) {
          if (llvm::dyn_cast<opType>(userOp)) {
            found.emplace_back(userOp);
          }
          q.push_back(userOp);
        }
      }
    }
  }

  return found;
}

template <typename opType>
opType findDefOpBwdImpl(const Value &val,
                        llvm::SmallPtrSetImpl<Operation *> &visited) {
  if (!val || !val.getDefiningOp()) {
    return nullptr;
  }
  Operation *op = val.getDefiningOp();
  // Without memoisation the walk enumerates every path through the def DAG.
  // Shared subexpressions (e.g. the inlined fp64 pow/sin/cos chains) make that
  // exponential: one vander kernel spent 85 s here.  A visited node whose
  // subtree was already explored cannot contain a match, so skipping it keeps
  // the same first-match result.
  if (!visited.insert(op).second) {
    return nullptr;
  }
  if (isa<opType>(op)) {
    return cast<opType>(op);
  }
  for (auto operand : op->getOperands()) {
    if (auto found = findDefOpBwdImpl<opType>(operand, visited)) {
      return found;
    }
  }
  return nullptr;
}

template <typename opType> opType findDefOpBwd(const Value &val) {
  llvm::SmallPtrSet<Operation *, 16> visited;
  return findDefOpBwdImpl<opType>(val, visited);
}

/// Whether `sel` is the negative-index wrap Inductor emits for an advanced
/// index whose row number is read from memory, `select(v < 0, v + size, v)`
/// and its variants. The condition compares the loaded row `v` with a value
/// that is the same for all lanes, and both arms are integer arithmetic over
/// `v` and such values. `v` is the result of a load that is not masked. The
/// condition follows `v` only, so the select takes one arm for all the lanes
/// of a row and keeps the pattern of the row. The transfer rule of the select
/// and the checks before a gather is marked LocallyContinuous both ask this.
bool isLoadedRowWrap(arith::SelectOp sel);

} // namespace mlir

namespace mlir::triton::xpu {
// Whether this mask is replaced with a prefix length by the XPU mask pass.
bool maskBecomesSuffixLength(Value mask);
} // namespace mlir::triton::xpu

#endif // TRITONXPU_ANALYSIS_UTILITY_H
