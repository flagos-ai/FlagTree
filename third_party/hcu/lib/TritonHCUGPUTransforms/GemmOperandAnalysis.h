#pragma once
#include "third_party/hcu/include/Analysis/AxisInfoExt.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/Support/JSON.h"
#include <cstdlib>

namespace mlir::triton::hcugpu {
namespace gemm_plan {
namespace gpuir = mlir::triton::gpu;
using llvm::json::Array;
using llvm::json::Object;

// Preserve the exact GF(2) input bases; diagnostic consumers can reconstruct
// every wave/lane without emitting per-element tables during compilation.
inline Object describe(const LinearLayout &layout) {
  Object result;
  for (auto key : layout.getInDimNames()) {
    Array bits;
    for (int i = 0; i < layout.getInDimSizeLog2(key); ++i) {
      auto xy = layout.getBasis(key, i);
      bits.push_back(Array{xy[0], xy[1]});
    }
    result[key.getValue()] = std::move(bits);
  }
  return result;
}

// For a fixed physical lane, every coordinate in its register span is
// available without a shuffle. Compare the source and consumer subspaces.
inline StringRef exchange(const LinearLayout &src, const LinearLayout &dst,
                          MLIRContext *ctx) {
  auto reg = StringAttr::get(ctx, "register");
  auto lane = StringAttr::get(ctx, "lane");
  auto warp = StringAttr::get(ctx, "warp");
  auto bit = [](const LinearLayout &l, StringAttr d, int i) -> uint64_t {
    auto xy = l.getBasis(d, i);
    return (uint64_t(xy[0]) << 32) | uint32_t(xy[1]);
  };
  if (src.getInDimSize(lane) != dst.getInDimSize(lane) ||
      src.getInDimSize(warp) != dst.getInDimSize(warp))
    return "unknown";
  uint64_t span[64] = {};
  auto reduce = [&](uint64_t v, bool insert) {
    for (int b = 63; b >= 0 && v; --b)
      if (v & (uint64_t(1) << b)) {
        if (!span[b] && insert)
          span[b] = v;
        v ^= span[b];
      }
    return v;
  };
  auto add = [&](StringAttr dim) {
    for (int i = 0; i < src.getInDimSizeLog2(dim); ++i)
      reduce(bit(src, dim, i), true);
  };
  auto covered = [&](bool sameLane) {
    for (auto dim : {reg, lane, warp})
      for (int i = 0; i < dst.getInDimSizeLog2(dim); ++i) {
        auto v = bit(dst, dim, i);
        if (dim == warp || (sameLane && dim == lane))
          v ^= bit(src, dim, i);
        if (reduce(v, false))
          return false;
      }
    return true;
  };
  add(reg);
  if (covered(true))
    return "lane_local";
  add(lane);
  return covered(false) ? "cross_lane" : "cross_wave";
}

inline bool canRebuildAddress(Value v, bool guardedRows, unsigned depth = 0) {
  if (!isa<RankedTensorType>(v.getType()))
    return true;
  Operation *op = v.getDefiningOp();
  if (!op || depth >= 16)
    return false;
  if (auto c = dyn_cast<arith::ConstantOp>(op)) {
    auto value = dyn_cast<DenseElementsAttr>(c.getValue());
    return value && value.isSplat();
  }
  // A guarded row index may select row zero before forming a pointer.
  // Visit both arms; never look through a tensor load or an unknown op.
  if (!isa<AddPtrOp, SplatOp, MakeRangeOp, ExpandDimsOp, BroadcastOp,
           gpuir::ConvertLayoutOp, arith::AddIOp, arith::MulIOp, arith::ExtSIOp,
           arith::ExtUIOp>(op) &&
      !(guardedRows && isa<arith::SelectOp, arith::CmpIOp, arith::AndIOp>(op)))
    return false;
  return llvm::all_of(op->getOperands(), [&](Value operand) {
    return canRebuildAddress(operand, guardedRows, depth + 1);
  });
}

enum class OperandRole { A, B };
enum class TransferPath { Unchanged, Shared, Private };

struct OperandPlan {
  OperandRole role;
  TransferPath path = TransferPath::Unchanged;
  gpuir::ConvertLayoutOp conversion;
  LoadOp load;
  std::optional<LinearLayout> loadLayout, mmaLayout;
  unsigned vectorBytes = 0, crossWaveReuse = 0;
  unsigned contiguity = 0, alignment = 0;
  int64_t fragmentVGPR = 0, ldsBytes = 0;
  StringRef existingExchange = "unknown";
  StringRef reason = "unsupported";
  bool requiresLaneShuffle = false;
  bool requiresLayoutConversion = false;
  explicit OperandPlan(OperandRole role) : role(role) {}
};

inline OperandPlan analyzeOperand(Value value, unsigned side, unsigned reuse,
                                  HCU::ModuleAxisInfoAnalysis &axis) {
  OperandPlan p(side == 0 ? OperandRole::A : OperandRole::B);
  p.crossWaveReuse = reuse;
  auto ty = dyn_cast<RankedTensorType>(value.getType());
  if (!ty || ty.getRank() != 2 || !isa<Float8E4M3FNType>(ty.getElementType()))
    return p;
  auto enc = dyn_cast_or_null<gpuir::DotOperandEncodingAttr>(ty.getEncoding());
  if (!enc || enc.getOpIdx() != side)
    return p;
  p.mmaLayout = gpuir::toLinearLayout(ty);
  // In B @ A.T the private load is still in [M,K] coordinates. The
  // transpose is a register view, so plan the load in its source layout.
  auto trans = value.getDefiningOp<TransOp>();
  if (trans && (reuse != 1 || !trans->hasOneUse() ||
                trans.getOrder() != ArrayRef<int32_t>{1, 0}))
    return p;
  auto cvt =
      (trans ? trans.getSrc() : value).getDefiningOp<gpuir::ConvertLayoutOp>();
  if (!cvt)
    return p;
  auto ld = cvt.getSrc().getDefiningOp<LoadOp>();
  if (!ld || !isa<RankedTensorType>(ld.getPtr().getType()))
    return p;
  auto srcTy = cast<RankedTensorType>(ld.getType());
  if (!isa<gpuir::BlockedEncodingAttr>(srcTy.getEncoding()))
    return p;
  auto *info = axis.getAxisInfo(ld.getPtr());
  if (!info)
    return p;
  auto ctx = value.getContext();
  p.conversion = cvt;
  p.load = ld;
  p.loadLayout = gpuir::toLinearLayout(srcTy);
  auto target = *p.mmaLayout;
  if (trans) {
    target = transposeLinearLayout(target, trans.getOrder());
    if (gpuir::toLinearLayout(cast<RankedTensorType>(cvt.getType())) != target)
      return p;
  }
  p.existingExchange = exchange(*p.loadLayout, target, ctx);
  p.requiresLaneShuffle = p.existingExchange == "cross_lane";
  p.requiresLayoutConversion = *p.loadLayout != target;
  // Preserve wave-local transposes. They need no shared scratch space.
  if (trans && p.existingExchange != "cross_wave") {
    p.reason = "no_cross_wave_transpose";
    return p;
  }
  unsigned k = trans ? side : 1 - side;
  p.contiguity = info->getContiguity(k);
  p.alignment = info->getDivisibility(k);
  auto reg = StringAttr::get(ctx, "register");
  p.fragmentVGPR = (p.mmaLayout->getInDimSize(reg) + 3) / 4;
  unsigned width = enc.getKWidth();
  unsigned limit = std::min({16u, p.contiguity, p.alignment});
  if (!ld->hasOneUse() || !cvt->hasOneUse() || ld.getMask() || ld.getOther() ||
      ld.getIsVolatile() || !canRebuildAddress(ld.getPtr(), bool(trans))) {
    p.reason = "unproven_address_or_use";
    return p;
  }
  p.ldsBytes = ty.getNumElements();
  p.path = TransferPath::Shared;
  p.vectorBytes = limit >= 16 ? 16 : limit >= 8 ? 8 : limit >= 4 ? 4 : 0;
  if (reuse > 1) {
    p.reason = "cross_wave_reuse";
    return p;
  }
  if ((width != 8 && width != 16) || limit < width ||
      srcTy.getDimSize(k) % 32 || p.mmaLayout->getInDimSize(reg) < width) {
    p.reason = "unsupported_vector";
    return p;
  }
  // A vector must already be contiguous in the consuming lane. With
  // kWidth=8 the next K bit can belong to the lane, not the register.
  for (unsigned i = 0; (1u << i) < width; ++i) {
    auto xy = target.getBasis(reg, i);
    if (xy[k] != (1 << i) || xy[1 - k] != 0) {
      p.reason = "fragment_not_contiguous";
      return p;
    }
  }
  p.loadLayout = std::move(target);
  p.ldsBytes = 0;
  p.vectorBytes = width;
  p.path = TransferPath::Private;
  p.requiresLaneShuffle = p.requiresLayoutConversion = false;
  p.reason = "lane_local";
  return p;
}

inline Object describePlan(const OperandPlan &p) {
  Object obj;
  obj["path"] = p.path == TransferPath::Private  ? "private"
                : p.path == TransferPath::Shared ? "shared_candidate"
                                                 : "unchanged";
  obj["reason"] = p.reason;
  obj["reuse"] = p.crossWaveReuse;
  obj["vector_bytes"] = p.vectorBytes;
  obj["k_contiguity"] = p.contiguity;
  obj["alignment"] = p.alignment;
  obj["fragment_vgpr"] = p.fragmentVGPR;
  obj["lds_payload_per_slot"] = p.ldsBytes;
  obj["original_exchange"] = p.existingExchange;
  obj["lane_shuffle"] = p.requiresLaneShuffle;
  obj["convert_layout"] = p.requiresLayoutConversion;
  if (p.loadLayout)
    obj["load"] = describe(*p.loadLayout);
  if (p.mmaLayout)
    obj["consumer"] = describe(*p.mmaLayout);
  return obj;
}
} // namespace gemm_plan
} // namespace mlir::triton::hcugpu
