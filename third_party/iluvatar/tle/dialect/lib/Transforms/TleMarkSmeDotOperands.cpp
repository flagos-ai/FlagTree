#include "IR/Dialect.h"
#include "Transforms/Passes.h"

#include "Dialect/TritonILUVATARGPU/IR/CorexCapabilities.h"
#include "Dialect/TritonILUVATARGPU/IR/CorexConstants.h"
#include "TritonILUVATARGPUTransforms/CorexSmeTile.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "llvm/ADT/DenseMap.h"

namespace mlir::triton::iluvatar_tle {

#define GEN_PASS_DEF_TRITONILUVATARTLEMARKSMEDOTOPERANDS
#include "Transforms/Passes.h.inc"

namespace {

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

static Value stripConvertLayouts(Value value) {
  Value current = value;
  while (auto cvt = current.getDefiningOp<ttg::ConvertLayoutOp>())
    current = cvt.getSrc();
  return current;
}

// Views keep the encoding of the allocation they slice, so comparing roots is
// what tells whether a local_load reads a tile some SME copy wrote.
static Value getRootMemDesc(Value memDesc) {
  Value current = memDesc;
  while (Operation *def = current.getDefiningOp()) {
    if (auto subslice = dyn_cast<ttg::MemDescSubsliceOp>(def)) {
      current = subslice.getSrc();
      continue;
    }
    if (auto index = dyn_cast<ttg::MemDescIndexOp>(def)) {
      current = index.getSrc();
      continue;
    }
    if (auto trans = dyn_cast<ttg::MemDescTransOp>(def)) {
      current = trans.getSrc();
      continue;
    }
    if (auto reshape = dyn_cast<ttg::MemDescReshapeOp>(def)) {
      current = reshape.getSrc();
      continue;
    }
    break;
  }
  return current;
}

// The rowxfb8 shared layout SME writes is only GF(2)-linear up to a bit-7
// correction that LocalLoadOpConversion applies through
// isIluvatarRowXfb8LocalLoad, which requires a non-zero dot-operand useSme. No
// other element width needs the marking, so leave those layouts alone.
static bool needsRowXfb8Marking(ttg::LocalLoadOp load) {
  auto srcTy = cast<ttg::MemDescType>(load.getSrc().getType());
  if (!srcTy.getElementType().isInteger(8))
    return false;
  auto shared = dyn_cast<ttg::SwizzledSharedEncodingAttr>(srcTy.getEncoding());
  return shared && shared.getUseTcu() && shared.getOrder()[0] != 0;
}

static unsigned
smeRowStrideForStagedLoad(ttg::LocalAllocOp alloc, unsigned useSme,
                          ModuleAxisInfoAnalysis &axisInfoAnalysis) {
  // Only the staging promote-local-store-staging created: elsewhere a zero
  // useSme can be AccelerateMatmul deliberately rejecting the load, and
  // overriding that would issue an SME transfer it already ruled out.
  if (!alloc->hasAttr("iluvatar_tle.promoted_staging"))
    return 0;
  Value src = alloc.getSrc();
  if (!src)
    return 0;
  auto load = stripConvertLayouts(src).getDefiningOp<tt::LoadOp>();
  if (!load || load.getMask() || load.getOther() || load.getIsVolatile() ||
      !load.getBoundaryCheck().empty())
    return 0;
  if (!load->hasOneUse())
    return 0;

  auto dstTy = cast<ttg::MemDescType>(alloc.getType());
  if (dstTy.getRank() != 2)
    return 0;
  auto shared = dyn_cast<ttg::SwizzledSharedEncodingAttr>(dstTy.getEncoding());
  if (!shared || !shared.getUseTcu())
    return 0;

  Type elemTy = dstTy.getElementType();
  if (!elemTy.isIntOrFloat())
    return 0;
  unsigned bitwidth = elemTy.getIntOrFloatBitWidth();
  if (bitwidth != 8 && bitwidth != 16 && bitwidth != 32)
    return 0;

  auto ptrTy = dyn_cast<RankedTensorType>(load.getPtr().getType());
  if (!ptrTy)
    return 0;
  auto blocked = dyn_cast<ttg::BlockedEncodingAttr>(ptrTy.getEncoding());
  if (!blocked || blocked.getIsSme())
    return 0;
  auto order = blocked.getOrder();
  if (order.size() != 2 || shared.getOrder()[0] != order[0])
    return 0;
  if (!useSme)
    return 0;

  auto mod = load->getParentOfType<ModuleOp>();
  auto smeEnc = ttg::getSmeTileEncoding(
      ptrTy.getContext(), elemTy, ptrTy.getShape(), order,
      ttg::lookupNumWarps(mod), ttg::TritonGPUDialect::getNumCTAs(mod),
      ttg::CorexLoadSME);
  auto smeWpt = smeEnc.getSmeWarpsPerCTA();
  if (smeWpt.size() != 2)
    return 0;
  SmallVector<unsigned, 2> tile({ttg::kSmeTileRows, ttg::kSmeTileRows});
  tile[order[0]] = ttg::kSmeTileContigBits / bitwidth;
  for (unsigned dim = 0; dim < 2; ++dim) {
    unsigned covered = smeWpt[dim] * tile[dim];
    if (covered == 0 || ptrTy.getShape()[dim] % covered != 0)
      return 0;
  }
  return ttg::getSmeRowStride(load.getPtr(), axisInfoAnalysis, order, bitwidth);
}

// The stride an already-issued SME copy walks, which is what its readers have
// to carry too. The copy carries it as an operand, but a dot operand only has
// room for the number, and that operand is often a kernel argument rather than
// a constant, so take the declared stride instead.
//
// Returning 0 here would leave an int8 reader without the rowxfb8 correction,
// which reads the wrong bytes rather than failing. That cannot happen for any
// producer of an SME blocked encoding that exists: SmeLoad only builds one once
// getCorexAttr returned a declared stride, the async-store fusion only builds
// one once getSmeRowStride did, and an explicit Gluon SME layout arrives with a
// non-zero useSme already on the operand, which the walk below skips. A new
// producer has to keep that property.
static unsigned smeRowStrideForCopy(ttg::AsyncCopyGlobalToLocalOp copy,
                                    ModuleAxisInfoAnalysis &axisInfoAnalysis) {
  auto srcTy = dyn_cast<RankedTensorType>(copy.getSrc().getType());
  if (!srcTy)
    return 0;
  auto blocked = dyn_cast<ttg::BlockedEncodingAttr>(srcTy.getEncoding());
  if (!blocked || blocked.getOrder().size() != 2)
    return 0;
  auto dstTy = cast<ttg::MemDescType>(copy.getResult().getType());
  Type elemTy = dstTy.getElementType();
  if (!elemTy.isIntOrFloat())
    return 0;
  return ttg::getSmeRowStride(copy.getSrc(), axisInfoAnalysis,
                              blocked.getOrder(),
                              elemTy.getIntOrFloatBitWidth());
}

struct MarkSmeDotOperandsPass
    : public impl::TritonIluvatarTleMarkSmeDotOperandsBase<
          MarkSmeDotOperandsPass> {
  using impl::TritonIluvatarTleMarkSmeDotOperandsBase<
      MarkSmeDotOperandsPass>::TritonIluvatarTleMarkSmeDotOperandsBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    ModuleAxisInfoAnalysis axisInfoAnalysis(module);

    llvm::DenseMap<Value, unsigned> copyStrideByRoot;
    module.walk([&](ttg::AsyncCopyGlobalToLocalOp copy) {
      if (!copy.isIluvatarSmeAsyncCopy())
        return;
      unsigned stride = smeRowStrideForCopy(copy, axisInfoAnalysis);
      if (!stride)
        return;
      copyStrideByRoot[getRootMemDesc(copy.getResult())] = stride;
    });
    llvm::DenseMap<Value, unsigned> stagedStrideByRoot;
    module.walk([&](ttg::LocalAllocOp alloc) {
      if (unsigned stride =
              smeRowStrideForStagedLoad(alloc, useSme, axisInfoAnalysis))
        stagedStrideByRoot[getRootMemDesc(alloc.getResult())] = stride;
    });
    if (copyStrideByRoot.empty() && stagedStrideByRoot.empty())
      return;

    module.walk([&](ttg::LocalLoadOp load) {
      auto resultTy = dyn_cast<RankedTensorType>(load.getType());
      if (!resultTy)
        return;
      auto dot = dyn_cast<ttg::DotOperandEncodingAttr>(resultTy.getEncoding());
      if (!dot || dot.getUseSme() != 0)
        return;
      Value root = getRootMemDesc(load.getSrc());

      unsigned stride = 0;
      if (auto it = stagedStrideByRoot.find(root);
          it != stagedStrideByRoot.end()) {
        // The staged shape needs the stride for every element width, because
        // SmeLoad refuses to issue the SME transfer without it.
        stride = it->second;
      } else if (needsRowXfb8Marking(load)) {
        auto it = copyStrideByRoot.find(root);
        if (it != copyStrideByRoot.end())
          stride = it->second;
      }
      if (!stride)
        return;

      auto marked = ttg::DotOperandEncodingAttr::get(
          &getContext(), dot.getOpIdx(), dot.getParent(), dot.getKWidth(),
          stride, dot.getKRotate());
      load.getResult().setType(RankedTensorType::get(
          resultTy.getShape(), resultTy.getElementType(), marked));
    });
  }
};

} // namespace
} // namespace mlir::triton::iluvatar_tle
