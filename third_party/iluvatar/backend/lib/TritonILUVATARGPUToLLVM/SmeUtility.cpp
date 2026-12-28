/*
 * Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
 * All Rights Reserved.
 *
 *    Licensed under the Apache License, Version 2.0 (the "License"); you may
 *    not use this file except in compliance with the License. You may obtain
 *    a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 *    Unless required by applicable law or agreed to in writing, software
 *    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *    License for the specific language governing permissions and limitations
 *    under the License.
 */

#include "TritonILUVATARGPUToLLVM/SmeUtility.h"
#include "Dialect/TritonILUVATARGPU/IR/CorexConstants.h"
#include "TritonILUVATARGPUToLLVM/Utility.h"

#include "Dialect/TritonILUVATARGPU/IR/CorexCapabilities.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/ErrorHandling.h"

namespace mlir {

namespace {

using triton::gpu::CorexGeneration;

// Geometry of a Corex global->shared transfer. One intrinsic call moves one
// hardware tile of 16 rows x 64 contiguous bytes, and every generation cuts the
// CTA tile into warp tiles the same way, so this is derived from the encoding
// alone and shared by all three emitters below.
struct CorexSmeTileGeometry {
  triton::gpu::BlockedEncodingAttr enc;
  ArrayRef<int64_t> shape;
  unsigned elemBytes;
  bool isRowMajor;
  // Element extent of one hardware tile along each dimension.
  unsigned offset0, offset1;
  // Element extent of the CTA tile all the warps cover together.
  SmallVector<unsigned> shapePerCTA;
  // Per-register element offsets of the transferred tensor.
  SmallVector<SmallVector<unsigned>> regOffsets;
};

std::optional<CorexSmeTileGeometry>
getCorexSmeTileGeometry(RankedTensorType tensorTy, Type elemTy) {
  auto enc = dyn_cast<triton::gpu::BlockedEncodingAttr>(tensorTy.getEncoding());
  if (!enc || !enc.getIsSme())
    return std::nullopt;

  CorexSmeTileGeometry geom;
  geom.enc = enc;
  geom.shape = tensorTy.getShape();
  geom.elemBytes = elemTy.getIntOrFloatBitWidth() / 8;
  geom.isRowMajor = enc.getOrder()[0] != 0;
  // Row-major: dim1 is contiguous. Col-major: dim0 is contiguous.
  geom.offset0 = geom.isRowMajor
                     ? triton::gpu::kSmeTileRows
                     : triton::gpu::kSmeTileContigBytes / geom.elemBytes;
  geom.offset1 = geom.isRowMajor
                     ? triton::gpu::kSmeTileContigBytes / geom.elemBytes
                     : triton::gpu::kSmeTileRows;
  auto smeWpt = enc.getSmeWarpsPerCTA();
  geom.shapePerCTA = {smeWpt[0] * geom.offset0, smeWpt[1] * geom.offset1};

  geom.regOffsets = emitOffsetForLayout(enc, tensorTy);
  return geom;
}

// The register holding the origin of the (m, k) tile, whose in-warp offset is
// that tile's CTA-level repetition. MakeRangeOpToLLVM drops the lane component
// under an SME encoding, so this element is the warp-uniform address the engine
// needs.
//
// Every SME distribution reaching here makes one warp tile one hardware tile
// (SmeLoad.cpp getSmeTileDistribution), so the origin is always present; a miss
// means the distribution and the warp grid were built from different shapes,
// which would silently transfer the wrong rows.
unsigned getCorexSmeTileOriginReg(const CorexSmeTileGeometry &geom, unsigned m,
                                  unsigned k) {
  unsigned wantRow = m * geom.shapePerCTA[0], wantCol = k * geom.shapePerCTA[1];
  for (auto [reg, off] : llvm::enumerate(geom.regOffsets))
    if (off[0] == wantRow && off[1] == wantCol)
      return reg;
  llvm::report_fatal_error("Corex SME tile origin is not an element of the "
                           "pointer tensor: the blocked distribution and the "
                           "SME warp grid disagree on the tile count");
}

// Where a participating warp sits in the SME warp grid, and the block the warps
// that do not participate branch to.
struct CorexSmeWarpRegion {
  Value warp0, warp1;
  Block *afterBlock = nullptr;
  Value pred;
};

CorexSmeWarpRegion enterCorexSmeWarpRegion(Location loc,
                                           const CorexSmeTileGeometry &geom,
                                           RewriterBase &rewriter,
                                           bool usePredIntrinsic,
                                           Value warpId) {
  TritonLLVMOpBuilder b(loc, rewriter);
  auto smeWpt = geom.enc.getSmeWarpsPerCTA();

  CorexSmeWarpRegion region;
  unsigned activeSmeWarps = product<unsigned>(smeWpt);
  unsigned totalWarps = product<unsigned>(geom.enc.getWarpsPerCTA());
  bool partial = activeSmeWarps < totalWarps;
  if (usePredIntrinsic) {
    if (partial)
      region.pred = b.icmp_ult(warpId, b.i32_val(activeSmeWarps));
  } else if (partial) {
    Value activePred = b.icmp_ult(warpId, b.i32_val(activeSmeWarps));
    Block *currentBlock = rewriter.getInsertionBlock();
    region.afterBlock =
        rewriter.splitBlock(currentBlock, rewriter.getInsertionPoint());
    Block *smeBlock = rewriter.createBlock(region.afterBlock);
    rewriter.setInsertionPointToEnd(currentBlock);
    LLVM::CondBrOp::create(rewriter, loc, activePred, smeBlock,
                           region.afterBlock);
    rewriter.setInsertionPointToStart(smeBlock);
  }
  // Place the warp in the grid the way the encoding's LinearLayout does, with
  // the contiguous dimension varying fastest. The tile origins the emitters
  // read out of the pointer tensor are laid out by that layout, so a different
  // order here would pair a warp's tile with another warp's address.
  auto order = geom.enc.getOrder();
  unsigned fast = order[0], slow = order[1];
  Value idxFast = b.urem(warpId, b.i32_val(smeWpt[fast]));
  Value idxSlow =
      b.urem(b.udiv(warpId, b.i32_val(smeWpt[fast])), b.i32_val(smeWpt[slow]));
  region.warp0 = fast == 0 ? idxFast : idxSlow;
  region.warp1 = fast == 0 ? idxSlow : idxFast;
  return region;
}

void leaveCorexSmeWarpRegion(Location loc, const CorexSmeWarpRegion &region,
                             RewriterBase &rewriter) {
  if (!region.afterBlock)
    return;
  LLVM::BrOp::create(rewriter, loc, region.afterBlock);
  rewriter.setInsertionPointToStart(region.afterBlock);
}

// A compile-time prefix mask leaves the tiles beyond its extent with nothing to
// transfer; skipping them is also what keeps the transfer inside the mask's
// bounds.
bool isCorexSmeTileDead(const CorexSmeTileGeometry &geom, unsigned m,
                        unsigned k,
                        std::optional<unsigned> validContiguousElems) {
  if (!validContiguousElems.has_value())
    return false;
  unsigned contiguousGroupStart =
      geom.isRowMajor ? k * geom.shapePerCTA[1] : m * geom.shapePerCTA[0];
  return contiguousGroupStart >= *validContiguousElems;
}

// Where the (m, k) tile this warp moves lands in shared memory, in elements
// from the shared base. The global side needs no counterpart: the tile origin
// comes out of the pointer tensor (getCorexSmeTileOriginReg).
Value getCorexSmeTileSmemOffset(Location loc, const CorexSmeTileGeometry &geom,
                                const CorexSmeWarpRegion &region, unsigned m,
                                unsigned k, RewriterBase &rewriter) {
  TritonLLVMOpBuilder b(loc, rewriter);
  ArrayRef<int64_t> shape = geom.shape;
  ArrayRef<unsigned> shapePerCTA = geom.shapePerCTA;
  unsigned offset0 = geom.offset0, offset1 = geom.offset1;
  Value warp0 = region.warp0, warp1 = region.warp1;

  Value tileOff, warpOff;
  if (geom.isRowMajor) {
    tileOff = b.add(b.mul(b.i32_val(m), b.i32_val(shape[1] * shapePerCTA[0])),
                    b.mul(b.i32_val(k), b.i32_val(offset0 * shapePerCTA[1])));
    warpOff =
        b.add(b.mul(warp0, b.mul(b.i32_val(offset0), b.i32_val(shape[1]))),
              b.mul(warp1, b.mul(b.i32_val(offset1), b.i32_val(offset0))));
  } else {
    tileOff = b.add(b.mul(b.i32_val(m), b.i32_val(shapePerCTA[0] * offset1)),
                    b.mul(b.mul(b.i32_val(k), b.i32_val(shapePerCTA[1])),
                          b.i32_val(shape[0])));
    warpOff =
        b.add(b.mul(warp0, b.mul(b.i32_val(offset0), b.i32_val(offset1))),
              b.mul(warp1, b.mul(b.i32_val(shape[0]), b.i32_val(offset1))));
  }
  return b.add(tileOff, warpOff);
}

// Cache-operation hint comes from CorexConstants.h
// (kCorexLoadKopCacheAll). MR applies the width-specific reorg on the way
// into shared memory, so the element width and the major order each pick a
// different intrinsic.
StringRef getCorexSmeLoadIntrinsicName(unsigned bitwidth, bool isRowMajor) {
  if (isRowMajor) {
    if (bitwidth == 8)
      return "llvm.bi.sme.load.16x1b64.rowxfb8";
    if (bitwidth == 16)
      return "llvm.bi.sme.load.16x1b64.rowxfb16";
    if (bitwidth == 32)
      return "llvm.bi.sme.load.16x1b64";
  } else {
    if (bitwidth == 8)
      return "llvm.bi.sme.load.16x1b64.colxfb8";
    if (bitwidth == 16)
      return "llvm.bi.sme.load.16x1b64.colxfb16";
    if (bitwidth == 32)
      return "llvm.bi.sme.load.16x1b64.colxfb32";
  }
  llvm_unreachable("SME intrinsic only supports i8/fp16/bf16/fp32");
}

// MR (IVCore11), the sme.load.16x1b64.* family: the SLB address is a plain i32,
// and the global base travels with the row stride in one packed <4 x i32>
// descriptor.
LogicalResult emitCorexSmeTileLoadsMR(
    Location loc, MLIRContext *ctx, RankedTensorType tensorTy, Type elemTy,
    Value smemBase, ArrayRef<Value> gPtrs, Value stride, Value warpId,
    RewriterBase &rewriter, std::optional<unsigned> validContiguousElems) {
  auto geom = getCorexSmeTileGeometry(tensorTy, elemTy);
  if (!geom)
    return failure();

  TritonLLVMOpBuilder b(loc, rewriter);
  auto region = enterCorexSmeWarpRegion(loc, *geom, rewriter,
                                        /*usePredIntrinsic=*/false, warpId);

  Value strideBytes =
      b.mul(stride, b.i32_val(static_cast<int32_t>(geom->elemBytes)));
  auto i32x4Ty = vec_ty(i32_ty, 4);
  auto makeABase = [&](Value gPtr) {
    Value gPtrAsInt = b.ptrtoint(i64_ty, gPtr);
    Value abaseVal = b.undef(i32x4Ty);
    abaseVal = b.insert_element(i32x4Ty, abaseVal, b.trunc(i32_ty, gPtrAsInt),
                                b.i32_val(0));
    abaseVal = b.insert_element(
        i32x4Ty, abaseVal, b.trunc(i32_ty, b.lshr(gPtrAsInt, b.i64_val(32))),
        b.i32_val(1));
    abaseVal = b.insert_element(i32x4Ty, abaseVal, b.i32_val(-1), b.i32_val(2));
    return b.insert_element(i32x4Ty, abaseVal, strideBytes, b.i32_val(3));
  };

  StringRef intrinsic = getCorexSmeLoadIntrinsicName(
      elemTy.getIntOrFloatBitWidth(), geom->isRowMajor);
  // The address is truncated to i32 below, so this GEP's address space does not
  // reach the intrinsic.
  Type elemPtrTy = ptr_ty(ctx, 1);
  for (unsigned m = 0; m < geom->shape[0] / geom->shapePerCTA[0]; m++) {
    for (unsigned k = 0; k < geom->shape[1] / geom->shapePerCTA[1]; k++) {
      if (isCorexSmeTileDead(*geom, m, k, validContiguousElems))
        continue;
      Value smemOff =
          getCorexSmeTileSmemOffset(loc, *geom, region, m, k, rewriter);
      Value smemPtr = b.gep(elemPtrTy, elemTy, smemBase, smemOff);
      // The tile origin already carries the tile and warp offsets, so what is
      // left for the byte offset is nothing.
      Value gPtr = gPtrs[getCorexSmeTileOriginReg(*geom, m, k)];
      SmallVector<Value> args = {b.ptrtoint(i32_ty, smemPtr), makeABase(gPtr),
                                 b.i32_val(0),
                                 b.i32_val(triton::gpu::kCorexLoadKopCacheAll)};
      LLVM::createLLVMIntrinsicCallOp(rewriter, loc, intrinsic, TypeRange{},
                                      args);
    }
  }
  leaveCorexSmeWarpRegion(loc, region, rewriter);
  return success();
}

// QS (IVCore20). Its G2S engine is driven by async_cp rather than by MR's
// sme.load family (CorexLoadAsyncCp in CorexCapabilities.h) and that lowering
// does not exist yet, so an SME layout reaching here is a bug upstream.
//
// This reports rather than returning failure. Failure is safe at the
// async_copy caller, which turns it into an unlegalized op, but the local_alloc
// and local_store patterns would merely decline the match and hand the tensor
// to the generic register->shared store -- which writes a layout no SME
// consumer can read back, silently producing wrong numerics.
LogicalResult emitCorexSmeTileLoadsQS(
    Location loc, MLIRContext *ctx, RankedTensorType tensorTy, Type elemTy,
    Value smemBase, ArrayRef<Value> gPtrs, Value stride, RewriterBase &rewriter,
    std::optional<unsigned> validContiguousElems) {
  llvm::report_fatal_error("Corex QS (ivcore20) global->shared is not "
                           "implemented: the async_cp path is missing, so SME "
                           "layouts must not reach the LLVM lowering here");
}

} // namespace

LogicalResult emitIluvatarSmeTileLoads(
    Location loc, MLIRContext *ctx, RankedTensorType tensorTy, Type elemTy,
    Value smemBase, ArrayRef<Value> gPtrs, Value stride, RewriterBase &rewriter,
    CorexGeneration corexGen, std::optional<unsigned> validContiguousElems) {
  switch (corexGen) {
  case CorexGeneration::MR: {
    Value warpId = LLVM::ILUVATAR::getOrCreateUniformWarpId(rewriter);
    return emitCorexSmeTileLoadsMR(loc, ctx, tensorTy, elemTy, smemBase, gPtrs,
                                   stride, warpId, rewriter,
                                   validContiguousElems);
  }
  case CorexGeneration::QS:
    return emitCorexSmeTileLoadsQS(loc, ctx, tensorTy, elemTy, smemBase, gPtrs,
                                   stride, rewriter, validContiguousElems);
  case CorexGeneration::CQ:
  case CorexGeneration::Unknown:
    assert(false && "this Corex generation has no SME tile load path");
    return failure();
  }
  llvm_unreachable("unhandled Corex generation");
}

bool isIluvatarRowXfb8LocalLoad(Operation *op) {
  auto localLoad = dyn_cast_or_null<triton::gpu::LocalLoadOp>(op);
  if (!localLoad)
    return false;
  auto srcTy = cast<triton::gpu::MemDescType>(localLoad.getSrc().getType());
  auto dstTy = cast<RankedTensorType>(localLoad.getType());
  auto shared =
      dyn_cast<triton::gpu::SwizzledSharedEncodingAttr>(srcTy.getEncoding());
  auto dot = dyn_cast<triton::gpu::DotOperandEncodingAttr>(dstTy.getEncoding());
  // Auto SME marks a dot operand. A non-dot load from this useTcu rowxfb8
  // shared layout is the explicit Gluon SME path.
  bool isSmeConsumer = !dot || dot.getUseSme() != 0;
  return srcTy.getElementType().isInteger(8) && shared && shared.getUseTcu() &&
         shared.getOrder()[0] != 0 && isSmeConsumer;
}

LinearLayout
iluvatarRowXfb8ToLinearLayout(ArrayRef<int64_t> shape,
                              triton::gpu::SwizzledSharedEncodingAttr shared) {
  MLIRContext *ctx = shared.getContext();
  auto shapePerCTA = triton::gpu::getShapePerCTA(shared, shape);
  int rank = shape.size();
  auto outDimNames = standardOutDimNames(ctx, rank);
  int colDim = shared.getOrder()[0];
  int rowDim = shared.getOrder()[1];
  int numCols = shapePerCTA[colDim];
  int numRows = shapePerCTA[rowDim];
  StringAttr kOffset = StringAttr::get(ctx, "offset");

  unsigned elemBitWidth = shared.getVec() ? 512u / shared.getVec() : 0;
  assert(rank >= 2 && shared.getUseTcu() && elemBitWidth == 8 && colDim != 0 &&
         numCols >= 64 && numRows >= 16);

  // The first ten bases are the GF(2)-linear part of the 16x64 int8 rowxfb8
  // hardware tile; inter-tile bits follow lowerSmeStore's row-major placement.
  // The exact hardware map differs only when offset bits 6 and 8 are both set,
  // which adjustIluvatarRowXfb8Offset corrects by toggling bit 7. That is why
  // this layout lives here rather than in toLinearLayout(): a caller that takes
  // the surrogate without the correction reads the wrong bytes, so generic
  // layout conversion must never reach it.
  std::vector<std::vector<int>> bases2D = {
      {1, 0}, {2, 0}, {0, 1}, {0, 2},   {0, 4},
      {0, 8}, {4, 0}, {8, 0}, {12, 16}, {8, 32},
  };
  for (int b = 64; b < numCols; b *= 2)
    bases2D.push_back({0, b});
  for (int b = 16; b < numRows; b *= 2)
    bases2D.push_back({b, 0});

  LinearLayout ctaLayout({{kOffset, bases2D}},
                         {outDimNames[rowDim], outDimNames[colDim]});
  for (int i = 2; i < rank; i++) {
    int dim = shared.getOrder()[i];
    ctaLayout *=
        LinearLayout::identity1D(shapePerCTA[dim], kOffset, outDimNames[dim]);
  }
  return triton::gpu::combineCtaCgaWithShape(ctaLayout, shared.getCTALayout(),
                                             shape);
}

Value adjustIluvatarRowXfb8Offset(Location loc, RewriterBase &rewriter,
                                  Value smemOffset) {
  // The GF(2)-linear rowxfb8 surrogate differs from the exact hardware layout
  // only when offset bits 6 and 8 are both set. In that case, toggling bit 7
  // maps the surrogate offset to the physical address. The transform is
  // self-inverse and was exhaustively verified over the complete 16x64 int8
  // hardware tile.
  TritonLLVMOpBuilder b(loc, rewriter);
  Value bit6 = b.and_(b.lshr(smemOffset, b.i32_val(6)), b.i32_val(1));
  Value bit8 = b.and_(b.lshr(smemOffset, b.i32_val(8)), b.i32_val(1));
  Value correction = b.shl(b.and_(bit6, bit8), b.i32_val(7));
  return b.xor_(smemOffset, correction);
}

std::optional<bool> getIluvatarSmeConstantMask(Value mask) {
  while (mask) {
    if (auto cst = mask.getDefiningOp<arith::ConstantOp>()) {
      if (auto dense = dyn_cast<DenseIntElementsAttr>(cst.getValue());
          dense && dense.isSplat())
        return !dense.getSplatValue<APInt>().isZero();
      if (auto value = dyn_cast<IntegerAttr>(cst.getValue()))
        return !value.getValue().isZero();
      return std::nullopt;
    }
    Operation *def = mask.getDefiningOp();
    if (!def)
      return std::nullopt;
    if (auto splat = dyn_cast<triton::SplatOp>(def)) {
      mask = splat.getSrc();
      continue;
    }
    if (isa<triton::BroadcastOp, triton::ExpandDimsOp,
            triton::gpu::ConvertLayoutOp>(def)) {
      mask = def->getOperand(0);
      continue;
    }
    return std::nullopt;
  }
  return std::nullopt;
}

std::optional<unsigned> getIluvatarSmeConstantMaskExtent(Value mask) {
  while (mask) {
    Operation *def = mask.getDefiningOp();
    if (!def)
      return std::nullopt;
    if (isa<triton::BroadcastOp, triton::ExpandDimsOp,
            triton::gpu::ConvertLayoutOp>(def)) {
      mask = def->getOperand(0);
      continue;
    }
    break;
  }

  auto cmp = mask ? mask.getDefiningOp<arith::CmpIOp>() : nullptr;
  if (!cmp || (cmp.getPredicate() != arith::CmpIPredicate::slt &&
               cmp.getPredicate() != arith::CmpIPredicate::ult))
    return std::nullopt;

  std::function<bool(Value)> isPlainRange = [&](Value value) {
    Operation *def = value.getDefiningOp();
    if (!def)
      return false;
    if (auto range = dyn_cast<triton::MakeRangeOp>(def)) {
      if (range.getStart() != 0)
        return false;
      auto ty = dyn_cast<RankedTensorType>(range.getType());
      if (!ty)
        return false;
      auto layout = ty.getEncoding();
      if (auto slice = dyn_cast<triton::gpu::SliceEncodingAttr>(layout))
        layout = slice.getParent();
      if (auto blocked = dyn_cast<triton::gpu::BlockedEncodingAttr>(layout))
        return blocked.getSmeMask();
      return false;
    }
    if (isa<triton::BroadcastOp, triton::ExpandDimsOp,
            triton::gpu::ConvertLayoutOp>(def))
      return isPlainRange(def->getOperand(0));
    return false;
  };
  if (!isPlainRange(cmp.getLhs()))
    return std::nullopt;

  auto cst = cmp.getRhs().getDefiningOp<arith::ConstantOp>();
  if (!cst)
    return std::nullopt;
  if (auto dense = dyn_cast<DenseIntElementsAttr>(cst.getValue());
      dense && dense.isSplat())
    return static_cast<unsigned>(dense.getSplatValue<APInt>().getZExtValue());
  if (auto value = dyn_cast<IntegerAttr>(cst.getValue()))
    return static_cast<unsigned>(value.getValue().getZExtValue());
  return std::nullopt;
}

LogicalResult lowerIluvatarSmeMaskFixup(
    Location loc, RankedTensorType srcTy, Type llvmElemTy,
    triton::gpu::MemDescType dstTy, SharedMemoryObject smemObj, Value llvmMask,
    Value llvmOther, RewriterBase &rewriter, const TargetInfoBase &targetInfo) {
  if (!llvmMask)
    return success();

  auto maskVals = unpackLLElements(loc, llvmMask, rewriter);
  if (maskVals.empty())
    return failure();

  SmallVector<Value> otherVals;
  if (llvmOther) {
    otherVals = unpackLLElements(loc, llvmOther, rewriter);
  } else {
    Value zero = LLVM::ConstantOp::create(rewriter, loc, llvmElemTy,
                                          rewriter.getZeroAttr(llvmElemTy));
    otherVals.assign(maskVals.size(), zero);
  }
  if (otherVals.size() != maskVals.size())
    return failure();

  auto regLayout = triton::gpu::toLinearLayout(srcTy);
  auto sharedEnc =
      dyn_cast<triton::gpu::SwizzledSharedEncodingAttr>(dstTy.getEncoding());
  bool isRowXfb8 = srcTy.getElementType().isInteger(8) && sharedEnc &&
                   sharedEnc.getUseTcu() && sharedEnc.getOrder()[0] != 0;
  auto sharedLayout =
      isRowXfb8 ? iluvatarRowXfb8ToLinearLayout(dstTy.getShape(), sharedEnc)
                : triton::gpu::toLinearLayout(dstTy);
  auto cvt = regLayout.invertAndCompose(sharedLayout);

  auto *ctx = rewriter.getContext();
  auto kReg = str_attr("register");
  auto kLane = str_attr("lane");
  auto kWarp = str_attr("warp");
  auto kOffset = str_attr("offset");
  auto kBlock = str_attr("block");
  if (!cvt.isTrivialOver({kBlock}))
    return failure();
  cvt = cvt.sublayout({kReg, kLane, kWarp}, {kOffset});

  // Keep other and its predicate under exactly the same LinearLayout
  // permutations by packaging them as one opaque SSA value. lowerLdSt only
  // interprets llvmElemTy for address calculation, and the callback unpacks
  // the pair before emitting the scalar predicated store.
  auto pairTy = LLVM::LLVMStructType::getLiteral(
      rewriter.getContext(), {llvmElemTy, rewriter.getI1Type()});
  SmallVector<Value> pairs;
  pairs.reserve(maskVals.size());
  for (auto [other, mask] : llvm::zip_equal(otherVals, maskVals)) {
    Value pair = LLVM::UndefOp::create(rewriter, loc, pairTy);
    pair = LLVM::InsertValueOp::create(rewriter, loc, pairTy, pair, other,
                                       ArrayRef<int64_t>({0}));
    pair = LLVM::InsertValueOp::create(rewriter, loc, pairTy, pair, mask,
                                       ArrayRef<int64_t>({1}));
    pairs.push_back(pair);
  }

  auto removeBroadcastSrc = actionRemoveBroadcastedRegs(cvt);
  if (!removeBroadcastSrc.isIdentity()) {
    cvt = removeBroadcastSrc.apply(cvt);
    pairs = removeBroadcastSrc.apply(pairs);
  }

  auto affineOffset = smemObj.getShmemOffset(loc, rewriter, dstTy);
  auto maskSpanAffineOffset = smemObj.getMaskSpanOffsets(dstTy);
  auto calcPhysicalOffset = [&](Value smemOffset) -> Value {
    if (!isRowXfb8)
      return smemOffset;
    return adjustIluvatarRowXfb8Offset(loc, rewriter, smemOffset);
  };

  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
  auto emitStore = [&](RewriterBase &nestedRewriter, Location nestedLoc,
                       ArrayRef<Value> vals, Value shmemAddr, int idx,
                       VectorType vecTy) -> SmallVector<Value> {
    assert(vecTy.getNumElements() == 1 &&
           "masked SME fixup must use scalar predicates");
    Value pair = vals[idx];
    Value other =
        LLVM::ExtractValueOp::create(nestedRewriter, nestedLoc, pair, 0);
    Value mask =
        LLVM::ExtractValueOp::create(nestedRewriter, nestedLoc, pair, 1);
    TritonLLVMOpBuilder b(nestedLoc, nestedRewriter);
    Value pred = b.icmp_eq(mask, b.false_val());
    Value packedOther =
        packLLVector(nestedLoc, ArrayRef<Value>({other}), nestedRewriter);
    targetInfo.storeDShared(nestedRewriter, nestedLoc, shmemAddr, std::nullopt,
                            packedOther, pred);
    return {};
  };

  (void)lowerLdSt(loc, rewriter.getContext(), cvt, pairs, llvmElemTy,
                  smemObj.getBase(), calcPhysicalOffset, affineOffset,
                  maskSpanAffineOffset, laneId, warpId, rewriter, targetInfo,
                  /*maybeMaxVecElems=*/1, emitStore);
  return success();
}

} // namespace mlir
