#include "Dialect/TritonILUVATARGPU/Utility/CommonUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::triton::ILUVATAR {
SmallVector<scf::ForOp> getLeafForOps(triton::FuncOp funcOp) {
  SmallVector<scf::ForOp> allOps;
  funcOp->walk([&](scf::ForOp forOp) { allOps.push_back(forOp); });

  SmallVector<scf::ForOp> leafOps;
  for (scf::ForOp forOp : allOps) {
    auto searchResult = forOp.getBody()->walk(
        [](scf::ForOp) { return WalkResult::interrupt(); });
    if (!searchResult.wasInterrupted())
      leafOps.push_back(forOp);
  }
  return leafOps;
}

SmallVector<unsigned> getShapePerCTATile(RankedTensorType tensorTy) {
  auto llEnc = triton::gpu::toLinearEncoding(tensorTy);
  auto sizePerThread = llEnc.getSizePerThread();
  auto threadsPerWarp = llEnc.getThreadsPerWarp();
  auto warpsPerCTA = llEnc.getWarpsPerCTA();
  SmallVector<unsigned> shape;
  for (auto [size, thread, warp] :
       llvm::zip(sizePerThread, threadsPerWarp, warpsPerCTA)) {
    shape.push_back(size * thread * warp);
  }
  return shape;
}

ElemLocationKey getElemCoordinatesFromRegisters(triton::LinearLayout ll,
                                                unsigned regId,
                                                MLIRContext *ctx) {
  StringAttr kReg = StringAttr::get(ctx, "register");
  StringAttr kLane = StringAttr::get(ctx, "lane");
  StringAttr kWarp = StringAttr::get(ctx, "warp");
  StringAttr kBlock = StringAttr::get(ctx, "block");

  SmallVector<std::pair<StringAttr, int32_t>> hardwareLocation = {
      {kReg, static_cast<int32_t>(regId)},
      {kLane, 0},
      {kWarp, 0},
      {kBlock, 0},
  };

  return ll.apply(hardwareLocation);
}

std::optional<int> getRegFromCoordinates(triton::LinearLayout ll,
                                         ElemLocationKey coordinates,
                                         MLIRContext *ctx) {
  auto dims = ll.pseudoinvert().apply(coordinates);
  StringAttr kReg = StringAttr::get(ctx, "register");
  assert(dims[0].first == kReg && "First dimension must be 'register'");

  int regId = dims[0].second; // "register"
  if (dims[1].second != 0 || dims[2].second != 0 || dims[3].second != 0)
    return std::nullopt;
  return regId;
}
bool supportsOrdinarySmeReaders(gpu::CorexGeneration generation,
                                Type elementType) {
  // LLVM lowering may temporarily analyze loads whose elements are pointers.
  return generation == gpu::CorexGeneration::MR && elementType.isIntOrFloat() &&
         elementType.getIntOrFloatBitWidth() == 16;
}

namespace {
struct SmeUserInfo {
  bool hasSmeConsumer = false;
  bool allUsersSupportSme = true;
  bool hasTransposedSmeConsumer = false;
};

static SmeUserInfo analyzeSmeUsers(const Value &value) {
  SmeUserInfo info;

  for (Operation *user : value.getUsers()) {
    if (auto convert = dyn_cast<triton::gpu::ConvertLayoutOp>(user)) {
      auto resultTy = dyn_cast<RankedTensorType>(convert.getType());
      Attribute encoding = resultTy ? resultTy.getEncoding() : Attribute();
      if (encoding && isa<triton::gpu::DotOperandEncodingAttr,
                          triton::gpu::SharedEncodingTrait>(encoding)) {
        info.hasSmeConsumer = true;
        continue;
      }
      SmeUserInfo nested = analyzeSmeUsers(convert.getResult());
      info.hasSmeConsumer |= nested.hasSmeConsumer;
      info.hasTransposedSmeConsumer |= nested.hasTransposedSmeConsumer;
      // Preserve the legacy policy on targets that cannot share one SME
      // producer: a conversion to an ordinary register layout rejects SME,
      // even if another conversion later reaches a dot operand.
      info.allUsersSupportSme = false;
      continue;
    }
    if (auto trans = dyn_cast<triton::TransOp>(user)) {
      SmeUserInfo nested = analyzeSmeUsers(trans.getResult());
      info.hasSmeConsumer |= nested.hasSmeConsumer;
      info.allUsersSupportSme &= nested.allUsersSupportSme;
      info.hasTransposedSmeConsumer |= nested.hasSmeConsumer;
      continue;
    }
    // fp16 load -> extf -> f32 dot keeps the memory element type. The cast
    // does not consume the tile, so keep looking at whoever reads the f32.
    if (auto ext = dyn_cast<arith::ExtFOp>(user)) {
      SmeUserInfo nested = analyzeSmeUsers(ext.getOut());
      info.hasSmeConsumer |= nested.hasSmeConsumer;
      info.allUsersSupportSme &= nested.allUsersSupportSme;
      info.hasTransposedSmeConsumer |= nested.hasTransposedSmeConsumer;
      continue;
    }
    info.allUsersSupportSme = false;
  }
  return info;
}

} // namespace

bool canUseSmeForLoadUsers(Value value, bool hasMask, int computeCapability) {
  auto generation = gpu::corexGenerationFromCapability(computeCapability);
  auto elementType = cast<RankedTensorType>(value.getType()).getElementType();
  bool allowMixedConsumers =
      supportsOrdinarySmeReaders(generation, elementType);
  bool isMR = generation == gpu::CorexGeneration::MR;
  // A masked transfer leaves the masked-off lanes holding whatever the tile
  // gathered, so it needs a fixup that patches SLB afterwards. No corex
  // generation carries that today, MR included, so a mask denies SME outright.
  if (hasMask)
    return false;
  SmeUserInfo info = analyzeSmeUsers(value);
  // MR can share its useTcu allocation with ordinary readers, but mixing
  // those readers with a transposed dot can introduce scalar 16-bit S2R
  // loads. Keep the legacy path until that read layout is profitable.
  // Pure dot consumers, including transposes, retain their existing support.
  if (isMR && !info.allUsersSupportSme && info.hasTransposedSmeConsumer)
    return false;
  return allowMixedConsumers ? info.hasSmeConsumer : info.allUsersSupportSme;
}

} // namespace mlir::triton::ILUVATAR

namespace tt = mlir::triton;

namespace mlir::LLVM::ILUVATAR {
namespace {
using FirstDotCallback = llvm::function_ref<void(tt::DotOpInterface, Value)>;

// Values, rather than operations, keep independent region results separate.
// A dot is a boundary even when the value reaches only its C accumulator.
void visitFirstDotUsers(Value value, SetVector<Value> &visited,
                        FirstDotCallback callback) {
  if (!visited.insert(value))
    return;
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    if (auto dot = dyn_cast<tt::DotOpInterface>(user)) {
      callback(dot, value);
      continue;
    }
    if (auto loop = dyn_cast<scf::ForOp>(user)) {
      for (auto [idx, init] : llvm::enumerate(loop.getInitArgs())) {
        if (init != value)
          continue;
        visitFirstDotUsers(loop.getRegionIterArgs()[idx], visited, callback);
        // Include the zero-trip path as well as yielded values.
        visitFirstDotUsers(loop.getResult(idx), visited, callback);
      }
      continue;
    }
    if (auto yield = dyn_cast<scf::YieldOp>(user)) {
      Operation *parent = yield->getParentOp();
      unsigned idx = use.getOperandNumber();
      if (isa<scf::ForOp, scf::IfOp>(parent)) {
        visitFirstDotUsers(parent->getResult(idx), visited, callback);
        if (auto loop = dyn_cast<scf::ForOp>(parent))
          visitFirstDotUsers(loop.getRegionIterArgs()[idx], visited, callback);
      }
      continue;
    }
    if (!isMemoryEffectFree(user) ||
        (user->getNumRegions() && !isa<tt::ReduceOp>(user)))
      continue;
    for (Value result : user->getResults())
      visitFirstDotUsers(result, visited, callback);
  }
}

bool hasDotProducer(Value value, SetVector<Value> &visited) {
  if (!visited.insert(value))
    return false;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || arg.getArgNumber() == 0)
      return false;
    unsigned idx = arg.getArgNumber() - 1;
    return hasDotProducer(loop.getInitArgs()[idx], visited) ||
           hasDotProducer(loop.getBody()->getTerminator()->getOperand(idx),
                          visited);
  }
  Operation *def = value.getDefiningOp();
  if (!def)
    return false;
  if (isa<tt::DotOpInterface>(def))
    return true;
  if (auto loop = dyn_cast<scf::ForOp>(def)) {
    unsigned idx = cast<OpResult>(value).getResultNumber();
    return hasDotProducer(loop.getInitArgs()[idx], visited) ||
           hasDotProducer(loop.getBody()->getTerminator()->getOperand(idx),
                          visited);
  }
  if (auto ifOp = dyn_cast<scf::IfOp>(def)) {
    unsigned idx = cast<OpResult>(value).getResultNumber();
    return hasDotProducer(ifOp.thenYield().getOperand(idx), visited) ||
           hasDotProducer(ifOp.elseYield().getOperand(idx), visited);
  }
  if (!isMemoryEffectFree(def) ||
      (def->getNumRegions() && !isa<tt::ReduceOp>(def)))
    return false;
  return llvm::any_of(def->getOperands(), [&](Value operand) {
    return hasDotProducer(operand, visited);
  });
}
} // namespace

void walkFirstDotUsers(Value value, FirstDotCallback callback) {
  SetVector<Value> visited;
  visitFirstDotUsers(value, visited, callback);
}

void analyzeDotChain(tt::DotOpInterface dotOp, DotChainInfo &info) {
  info = {};
  for (Value result : dotOp->getResults())
    walkFirstDotUsers(result, [&](tt::DotOpInterface consumer, Value reached) {
      info.useAsA |= consumer.getA() == reached;
      info.useAsB |= consumer.getB() == reached;
    });
  info.isHeadDot = info.useAsA || info.useAsB;

  SetVector<Value> aVisited, bVisited;
  info.defAsA = hasDotProducer(dotOp.getA(), aVisited);
  info.defAsB = hasDotProducer(dotOp.getB(), bVisited);
  info.isTailDot = info.defAsA || info.defAsB;
}

bool isChainDotHead(tt::DotOpInterface dotOp, unsigned opIdx) {
  DotChainInfo info;
  analyzeDotChain(dotOp, info);
  if (!info.isHeadDot)
    return false;
  return opIdx == 0 ? info.useAsA : info.useAsB;
}

bool isChainDotTail(tt::DotOpInterface dotOp) {
  DotChainInfo info;
  analyzeDotChain(dotOp, info);
  return info.isTailDot;
}

} // namespace mlir::LLVM::ILUVATAR
