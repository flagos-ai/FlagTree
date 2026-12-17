/*
 * Copyright 2018-2020 Philippe Tillet
 * Copyright 2020-2022 OpenAI
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

//===----------------------------------------------------------------------===//
// CommonIRToHIVM — Lowers CommonIR dialect ops to HIVM (Ascend NPU) dialect
// ops.
//
// Strategy: greedy rewrite runs patterns iteratively to fixed point.
//   Step 1: tile.alloc → memref.alloc with #hivm.address_space.
//   Step 2: tile.to_tensor → UnrealizedConversionCast bridging memref to
//   tensor. Step 3: tile.copy → hivm.copy (tile.* src, on-chip DMA)
//                    or memref.copy (!tt.ptr src, GM↔local DMA; the ptr is
//                    bridged to memref via UnrealizedConversionCast)
//           tile.store_tensor → hivm.copy.
//   Step 4: tile.load/store → hivm.load/store
//   Step 5: sync ops → hivm sync ops
//===----------------------------------------------------------------------===//

#include "ascend/include/CommonIRToHIVM/Passes.h"
#include "ascend/include/CommonIRToHIVM/TensorViewAccessAnalysis.h"
#include "ascend/include/CommonIRToHIVM/TensorViewLowering.h"
#include "ascend/include/CommonIRToHIVM/Utils.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton-shared/Dialect/TensorView/IR/TensorViewBuilder.h"
#include "triton-shared/Dialect/TensorView/IR/TensorViewDialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::triton;

namespace hivm = mlir::hivm;

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_COMMONIRTVPTRLEGALIZE
#define GEN_PASS_DEF_COMMONIRTOHIVM
#include "ascend/include/CommonIRToHIVM/Passes.h.inc"
} // namespace triton
} // namespace mlir

// =============================================================================
// Common Helpers
// =============================================================================

static bool isOneToOne(UnrealizedConversionCastOp op) {
  return op.getInputs().size() == 1 && op->getNumResults() == 1;
}

/// Return true if \p op is an annotation.mark operation.
static bool isAnnotationMark(Operation *op) {
  return op->getName().getStringRef() == "annotation.mark";
}

static Value castDefaultMemrefToGM(Value value, Location loc,
                                   PatternRewriter &rewriter) {
  auto memrefTy = dyn_cast<MemRefType>(value.getType());
  if (!memrefTy || memrefTy.getMemorySpace())
    return value;

  auto gmSpace = hivm::AddressSpaceAttr::get(rewriter.getContext(),
                                             hivm::AddressSpace::GM);
  auto gmTy = MemRefType::get(memrefTy.getShape(), memrefTy.getElementType(),
                              memrefTy.getLayout(), gmSpace);
  return rewriter.create<memref::MemorySpaceCastOp>(loc, gmTy, value);
}

static hivm::AddressSpace mapMemSpaceToHIVM(tile::MemorySpace tileSpace) {
  switch (tileSpace) {
  case tile::MemorySpace::GM:
    return hivm::AddressSpace::GM;
  case tile::MemorySpace::L1:
    return hivm::AddressSpace::L1;
  case tile::MemorySpace::L0A:
    return hivm::AddressSpace::L0A;
  case tile::MemorySpace::L0B:
    return hivm::AddressSpace::L0B;
  case tile::MemorySpace::L0C:
    return hivm::AddressSpace::L0C;
  case tile::MemorySpace::UB:
    return hivm::AddressSpace::UB;
  // Generic GPU memory spaces (Global/Shared/Local/Register) have no HIVM
  // counterpart and should never reach this lowering pass.
  case tile::MemorySpace::Global:
  case tile::MemorySpace::Shared:
  case tile::MemorySpace::Local:
  case tile::MemorySpace::Register:
    llvm_unreachable(
        "unsupported generic memory space in CommonIR-to-HIVM lowering");
  }
  llvm_unreachable("unknown CommonIR memory space");
}

static MemRefType convertBufToMemRef(tile::BufType bufTy) {
  auto shape = bufTy.getShape();
  auto elemTy = bufTy.getElementType();
  auto space = bufTy.getMemorySpace();
  auto *ctx = elemTy.getContext();
  return MemRefType::get(
      llvm::SmallVector<int64_t>(shape), elemTy, MemRefLayoutAttrInterface{},
      hivm::AddressSpaceAttr::get(ctx, mapMemSpaceToHIVM(space)));
}

static MemRefType convertTensorToMemRef(tile::TensorType tensorTy) {
  auto shape = tensorTy.getShape();
  auto elemTy = tensorTy.getElementType();
  auto space = tensorTy.getMemorySpace();
  auto *ctx = elemTy.getContext();
  return MemRefType::get(
      llvm::SmallVector<int64_t>(shape), elemTy, MemRefLayoutAttrInterface{},
      hivm::AddressSpaceAttr::get(ctx, mapMemSpaceToHIVM(space)));
}

/// Get the underlying memref value, converting tile/builtin tensor types to
/// memref.
static Value getAsMemRef(Value val, PatternRewriter &rewriter) {
  if (isa<MemRefType>(val.getType()))
    return val;
  // Look through UnrealizedConversionCast
  if (auto cast = val.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (cast->getNumResults() == 1 && cast->getNumOperands() == 1) {
      auto inner = cast->getOperand(0);
      if (isa<MemRefType>(inner.getType()))
        return inner;
    }
  }
  // Convert tile/builtin types to memref
  Type targetTy;
  if (auto bufTy = dyn_cast<tile::BufType>(val.getType()))
    targetTy = convertBufToMemRef(bufTy);
  else if (auto tensorTy = dyn_cast<tile::TensorType>(val.getType()))
    targetTy = convertTensorToMemRef(tensorTy);
  else if (auto rankedTy = dyn_cast<RankedTensorType>(val.getType())) {
    auto elemTy = rankedTy.getElementType();
    if (auto ptrElemTy = dyn_cast<triton::PointerType>(elemTy)) {
      auto gmSpace = hivm::AddressSpaceAttr::get(val.getType().getContext(),
                                                 hivm::AddressSpace::GM);
      targetTy =
          MemRefType::get(rankedTy.getShape(), ptrElemTy.getPointeeType(),
                          MemRefLayoutAttrInterface{}, gmSpace);
    } else {
      targetTy = MemRefType::get(rankedTy.getShape(), elemTy);
    }
  } else if (auto ptrTy = dyn_cast<triton::PointerType>(val.getType())) {
    // tt.ptr<tensor<...>> → memref<...>
    auto pointeeTy = ptrTy.getPointeeType();
    auto gmSpace = hivm::AddressSpaceAttr::get(val.getType().getContext(),
                                               hivm::AddressSpace::GM);
    if (auto rankedTy = dyn_cast<RankedTensorType>(pointeeTy))
      targetTy = MemRefType::get(rankedTy.getShape(), rankedTy.getElementType(),
                                 MemRefLayoutAttrInterface{}, gmSpace);
    else
      targetTy = MemRefType::get({ShapedType::kDynamic}, pointeeTy,
                                 MemRefLayoutAttrInterface{}, gmSpace);
  } else
    return val;
  return rewriter
      .create<UnrealizedConversionCastOp>(val.getLoc(), targetTy, val)
      ->getResult(0);
}

static bool isTensorOfPointer(Type ty) {
  auto rankedTy = dyn_cast<RankedTensorType>(ty);
  return rankedTy && isa<triton::PointerType>(rankedTy.getElementType());
}

// ============================================================================
// TensorView tile.load / tile.store direct lowering.
//
// A `tile.load`/`tile.store` whose operand is a `tv.tensor_view` is lowered
// here. Dense views use the dense lowering helpers; gather_scatter views use
// strategy-selected per-index payload DMA or scalar transfer.
// Both carry the explicit dst_space/src_space memory space.
// ============================================================================

/// Map TensorView padding to the access-analysis padding enum.
inline PaddingValue getPaddingValue(tv::PaddingValue value) {
  PaddingValue pad = PaddingValue::ZERO;
  switch (value) {
  case tv::PaddingValue::ZERO:
    pad = PaddingValue::ZERO;
    break;
  case tv::PaddingValue::NAN_VALUE:
    pad = PaddingValue::NAN_VALUE;
    break;
  case tv::PaddingValue::POS_INF:
    pad = PaddingValue::POS_INF;
    break;
  case tv::PaddingValue::NEG_INF:
    pad = PaddingValue::NEG_INF;
    break;
  default:
    break;
  }
  return pad;
}

// Trace a `tile.load`/`tile.store` operand back to the `tv.make_*_view` that
// produced it and gather the tile geometry. Handles both partition and strided
// encodings; for a partition view the traversal stride equals the tile size.
static TensorViewAccessInfo traceView(Value view, PatternRewriter &rewriter) {
  TensorViewAccessInfo info;
  auto viewTy = dyn_cast<tv::TensorViewType>(view.getType());
  if (!viewTy)
    return info;
  Attribute enc = viewTy.getEncoding();

  ArrayRef<int64_t> tile;
  ArrayRef<int64_t> dimMap;
  SmallVector<int64_t> dimMapStorage;
  SmallVector<int64_t> traversal;
  SmallVector<int64_t> sparseDims;
  PaddingValue padding = PaddingValue::ZERO;
  Value source;

  if (auto pv = dyn_cast_or_null<tv::PartitionViewAttr>(enc)) {
    auto make = view.getDefiningOp<tv::MakePartitionViewOp>();
    if (!make)
      return info;
    tile = pv.getTile();
    dimMap = pv.getDimMap();
    padding = getPaddingValue(pv.getPaddingValue());
    traversal.assign(tile.begin(), tile.end()); // step == size
    source = make.getSource();
  } else if (auto sv = dyn_cast_or_null<tv::StridedViewAttr>(enc)) {
    auto make = view.getDefiningOp<tv::MakeStridedViewOp>();
    if (!make)
      return info;
    tile = sv.getTile();
    dimMap = sv.getDimMap();
    padding = getPaddingValue(sv.getPaddingValue());
    ArrayRef<int64_t> ts = sv.getTraversalStrides();
    traversal.assign(ts.begin(), ts.end());
    source = make.getSource();
  } else if (auto gs = dyn_cast_or_null<tv::GatherScatterViewAttr>(enc)) {
    auto make = view.getDefiningOp<tv::MakeGatherScatterViewOp>();
    if (!make)
      return info;
    tile = gs.getTile();
    padding = getPaddingValue(gs.getPaddingValue());
    traversal.assign(tile.begin(), tile.end()); // contiguous step per dim
    sparseDims.assign(gs.getSparseDim().begin(), gs.getSparseDim().end());
    info.boundsCheck = gs.getBoundsCheck();
    // A gather_scatter view keeps the base dimension order, so the tile
    // dimensions map onto the base dimensions identically.
    dimMapStorage.resize(tile.size());
    for (unsigned i = 0; i < tile.size(); ++i)
      dimMapStorage[i] = i;
    dimMap = dimMapStorage;
    source = make.getSource();
  } else {
    return info;
  }

  auto makeView = source.getDefiningOp<tv::MakeTensorViewOp>();
  auto baseTy = dyn_cast<tv::TensorViewType>(source.getType());
  if (!makeView || !baseTy)
    return info;

  if (tile.empty() || tile.size() != dimMap.size() ||
      tile.size() != traversal.size() ||
      makeView.getSizes().size() != makeView.getStrides().size() ||
      makeView.getSizes().size() != baseTy.getStrides().size())
    return info;

  Value base = getAsMemRef(makeView.getSource(), rewriter);
  if (!isa<MemRefType>(base.getType()))
    return info;
  base = castDefaultMemrefToGM(base, makeView.getLoc(), rewriter);

  for (int64_t tileSize : tile)
    if (tileSize <= 0)
      return TensorViewAccessInfo();
  for (int64_t step : traversal)
    if (step <= 0)
      return TensorViewAccessInfo();
  for (unsigned i = 0; i < dimMap.size(); ++i) {
    int64_t d = dimMap[i];
    if (d < 0 || static_cast<size_t>(d) >= makeView.getSizes().size())
      return TensorViewAccessInfo();
    for (unsigned j = 0; j < i; ++j)
      if (dimMap[j] == d)
        return TensorViewAccessInfo();
  }

  info.base = base;
  info.padding = padding;

  if (isa<tv::GatherScatterViewAttr>(enc))
    info.kind = TensorViewKind::GatherScatter;
  else if (isa<tv::StridedViewAttr>(enc))
    info.kind = TensorViewKind::Strided;
  else
    info.kind = TensorViewKind::Partition;

  info.elementType = viewTy.getElementType();
  info.tile.assign(tile.begin(), tile.end());
  info.traversal = std::move(traversal);
  info.dimMap.assign(dimMap.begin(), dimMap.end());
  info.sparseDims = std::move(sparseDims);
  info.shape.assign(makeView.getSizes().begin(), makeView.getSizes().end());
  info.staticShape.assign(baseTy.getShape().begin(), baseTy.getShape().end());
  info.strides.assign(makeView.getStrides().begin(),
                      makeView.getStrides().end());

  // The view *type*'s strides are usually all-dynamic even when the operands
  // are built from constants (a make_tensor_view on a runtime pointer carries
  // `strides=[?, ?]`), so fold each operand's constant value in here. Without
  // this, any contiguity test over `staticStrides` is unsatisfiable in
  // practice.
  info.staticStrides.assign(baseTy.getStrides().begin(),
                            baseTy.getStrides().end());
  for (unsigned d = 0; d < info.staticStrides.size(); ++d) {
    if (!ShapedType::isDynamic(info.staticStrides[d]))
      continue;
    if (auto c = getConstantIntValue(info.strides[d]))
      info.staticStrides[d] = *c;
  }

  info.ok = true;
  return info;
}

// Compute the flat element offset of the tile selected by `indices`, and
// optionally the per-dimension valid (in-bounds) lengths used for tail padding.
// The tile *starts* at `index * traversal` along each view dimension; its
// extent is `tile`. For a partition view traversal == tile, so this reduces to
// the familiar `index * tile` start. Valid length always clamps against the
// tile extent, independent of the traversal stride.
static Value emitViewGeometry(OpBuilder &builder, Location loc,
                              const TensorViewAccessInfo &info,
                              ValueRange indices,
                              SmallVectorImpl<Value> *validLengths) {
  Value offset;
  for (unsigned viewDim = 0; viewDim < info.rank(); ++viewDim) {
    unsigned baseDim = static_cast<unsigned>(info.dimMap[viewDim]);
    Value index = asIndexValue(builder, loc, indices[viewDim]);
    Value step =
        builder.create<arith::ConstantIndexOp>(loc, info.traversal[viewDim]);
    Value logical = builder.create<arith::MulIOp>(loc, index, step);

    if (validLengths) {
      Value tileSize =
          builder.create<arith::ConstantIndexOp>(loc, info.tile[viewDim]);
      Value extent = asIndexValue(builder, loc, info.shape[baseDim]);
      Value remaining = builder.create<arith::SubIOp>(loc, extent, logical);
      Value length = builder.create<arith::MinSIOp>(loc, remaining, tileSize);
      Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
      validLengths->push_back(
          builder.create<arith::MaxSIOp>(loc, length, zero));
    }

    Value stride = asIndexValue(builder, loc, info.strides[baseDim]);
    Value physical = builder.create<arith::MulIOp>(loc, logical, stride);
    offset = offset ? builder.create<arith::AddIOp>(loc, offset, physical)
                    : physical;
  }
  return offset;
}

// Build the GM-side memref for one tile via reinterpret_cast. The tile shape is
// `tile` (the traversal stride only moved the start offset, not the extent),
// so this helper is identical for partition and strided views.
static Value emitViewGmTile(OpBuilder &builder, Location loc,
                            const TensorViewAccessInfo &info, Value offset) {
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides;
  SmallVector<int64_t> staticStrides;
  for (unsigned viewDim = 0; viewDim < info.rank(); ++viewDim) {
    unsigned baseDim = static_cast<unsigned>(info.dimMap[viewDim]);
    sizes.push_back(builder.getIndexAttr(info.tile[viewDim]));
    int64_t stride = info.staticStrides[baseDim];
    staticStrides.push_back(stride);
    if (stride == ShapedType::kDynamic)
      strides.push_back(info.strides[baseDim]);
    else
      strides.push_back(builder.getIndexAttr(stride));
  }

  auto layout = StridedLayoutAttr::get(builder.getContext(),
                                       ShapedType::kDynamic, staticStrides);
  auto gmSpace =
      hivm::AddressSpaceAttr::get(builder.getContext(), hivm::AddressSpace::GM);
  auto gmTy = MemRefType::get(info.tile, info.elementType, layout, gmSpace);
  return builder.create<memref::ReinterpretCastOp>(
      loc, gmTy, info.base, OpFoldResult(offset), sizes, strides);
}

// Restrict a full tile memref to its in-bounds prefix along every dimension so
// only valid lanes are moved; the padding fill covers the rest.
static Value emitPrefixSubview(OpBuilder &builder, Location loc, Value source,
                               ValueRange validLengths) {
  SmallVector<OpFoldResult> offsets;
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides;
  for (Value length : validLengths) {
    offsets.push_back(builder.getIndexAttr(0));
    sizes.push_back(OpFoldResult(length));
    strides.push_back(builder.getIndexAttr(1));
  }
  return builder.create<memref::SubViewOp>(loc, source, offsets, sizes,
                                           strides);
}

// Resolve the on-chip memory space carried by a tile.load/tile.store into a
// HIVM address space. A null/absent attribute means the DSL did not specify a
// space, so we default to UB (the Vector working buffer). Generic GPU spaces
// are rejected: they never occur on the Ascend lowering path.
static hivm::AddressSpace
resolveTileSpace(std::optional<tile::MemorySpace> space) {
  if (!space)
    return hivm::AddressSpace::UB;
  return mapMemSpaceToHIVM(*space);
}

// Build the constant used to fill a tile's out-of-bounds lanes according to the
// view's padding value: the tail lanes of a dense boundary tile or the
// out-of-range lanes of a gather_scatter gather. Float element types support
// the IEEE special pads (nan / +inf / -inf); integers only support zero.
static Value emitPadConstant(OpBuilder &builder, Location loc, Type elementType,
                             PaddingValue padding) {
  if (auto floatTy = dyn_cast<FloatType>(elementType)) {
    const llvm::fltSemantics &sem = floatTy.getFloatSemantics();
    llvm::APFloat value = llvm::APFloat::getZero(sem);
    switch (padding) {
    case PaddingValue::NAN_VALUE:
      value = llvm::APFloat::getNaN(sem);
      break;
    case PaddingValue::POS_INF:
      value = llvm::APFloat::getInf(sem, /*Negative=*/false);
      break;
    case PaddingValue::NEG_INF:
      value = llvm::APFloat::getInf(sem, /*Negative=*/true);
      break;
    default:
      break;
    }
    return builder.create<arith::ConstantOp>(
        loc, builder.getFloatAttr(elementType, value));
  }
  return builder.create<arith::ConstantOp>(loc,
                                           builder.getZeroAttr(elementType));
}

// A tile.load/tile.store lowers through the TensorView path when its operand
// carries a partition, strided, or gather_scatter encoding and the index
// count matches the tile rank. The dense encodings share the contiguous DMA
// lowering; a gather_scatter view adds the discrete access path.
static bool isViewLowerable(tv::TensorViewType viewTy, size_t numIndices) {
  Attribute enc = viewTy.getEncoding();
  if (auto pv = dyn_cast_or_null<tv::PartitionViewAttr>(enc))
    return numIndices == pv.getTile().size();
  if (auto sv = dyn_cast_or_null<tv::StridedViewAttr>(enc))
    return numIndices == sv.getTile().size();
  if (auto gs = dyn_cast_or_null<tv::GatherScatterViewAttr>(enc))
    return numIndices == gs.getTile().size();
  return false;
}

// A dense tile is fully in bounds when every dimension's valid length
// (computed by emitViewGeometry) covers the whole tile extent. The base
// view's shape is a runtime value, so this can only be decided at runtime,
// not from the static tile size alone.
static Value emitAllInBounds(OpBuilder &b, Location loc,
                             const TensorViewAccessInfo &info,
                             ValueRange validLengths) {
  Value allIn = b.create<arith::ConstantIntOp>(loc, 1, /*width=*/1);
  for (unsigned d = 0; d < info.rank(); ++d) {
    Value tileSize = b.create<arith::ConstantIndexOp>(loc, info.tile[d]);
    Value full = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                         validLengths[d], tileSize);
    allIn = b.create<arith::AndIOp>(loc, allIn, full);
  }
  return allIn;
}

// Load a dense (partition/strided) tile, choosing at runtime between a
// whole-tile DMA and the padded boundary path. Whether the tile stays in
// bounds is a runtime property of the base view's shape, so scf.if picks the
// branch once per tile invocation rather than at compile time. Both branches
// fill the same UB buffer, which keeps the scf.if result-free and gives the
// tile a single definition regardless of which one ran. A boundary tile's
// in-bounds region is a rectangle, so the whole UB tile is filled with the
// padding value once and the prefix is copied in as one strided subview; only
// a tile with no in-bounds element on some dimension takes the per-element
// gather, because there is no prefix to copy.
static Value emitDenseTileLoad(OpBuilder &b, Location loc,
                               const TensorViewAccessInfo &info,
                               ValueRange indices, Value offset,
                               ValueRange validLengths,
                               hivm::AddressSpace dstSpace,
                               RankedTensorType resultTy, Value pad) {
  Value ub = b.create<memref::AllocOp>(
      loc,
      makeSpaceMemref(b.getContext(), info.tile, info.elementType, dstSpace));
  Value allInBounds = emitAllInBounds(b, loc, info, validLengths);
  Value gm = emitViewGmTile(b, loc, info, offset);
  b.create<scf::IfOp>(
      loc, allInBounds,
      [&](OpBuilder &nested, Location nestedLoc) {
        nested.create<hivm::LoadOp>(nestedLoc, TypeRange{}, gm, ub);
        nested.create<scf::YieldOp>(nestedLoc);
      },
      [&](OpBuilder &nested, Location nestedLoc) {
        // Boundary tile: fill the whole UB tile with the padding value, then
        // copy the in-bounds prefix out of the base view. The copy carries the
        // strided prefix subviews, so the backend picks a legal transfer for
        // any alignment without a per-element scatter.
        Value nonEmpty =
            nested.create<arith::ConstantIntOp>(nestedLoc, 1, /*width=*/1);
        for (unsigned d = 0; d < info.rank(); ++d) {
          Value zero = nested.create<arith::ConstantIndexOp>(nestedLoc, 0);
          Value dimNonEmpty = nested.create<arith::CmpIOp>(
              nestedLoc, arith::CmpIPredicate::sgt, validLengths[d], zero);
          nonEmpty =
              nested.create<arith::AndIOp>(nestedLoc, nonEmpty, dimNonEmpty);
        }
        nested.create<scf::IfOp>(
            nestedLoc, nonEmpty,
            [&](OpBuilder &inner, Location innerLoc) {
              inner.create<hivm::VBrcOp>(innerLoc, TypeRange{}, pad, ub);
              Value gmPrefix =
                  emitPrefixSubview(inner, innerLoc, gm, validLengths);
              Value ubPrefix =
                  emitPrefixSubview(inner, innerLoc, ub, validLengths);
              inner.create<memref::CopyOp>(innerLoc, gmPrefix, ubPrefix);
              inner.create<scf::YieldOp>(innerLoc);
            },
            [&](OpBuilder &inner, Location innerLoc) {
              emitElementwiseFill(inner, innerLoc, info, indices, ub, pad);
              inner.create<scf::YieldOp>(innerLoc);
            });
        nested.create<scf::YieldOp>(nestedLoc);
      });
  return b.create<bufferization::ToTensorOp>(loc, resultTy, ub, true, false);
}

// A gather_scatter view pairs each sparse dimension with a tensor-valued index
// and every other dimension with a scalar index; a dense view (empty
// sparseDims) therefore expects all-scalar indices. Reject a mismatched operand
// so the element-access emitters can assume the pairing holds.
static bool viewIndicesWellTyped(const TensorViewAccessInfo &info,
                                 ValueRange indices) {
  for (unsigned d = 0; d < indices.size(); ++d) {
    bool isSparse =
        llvm::is_contained(info.sparseDims, static_cast<int64_t>(d));
    bool isTensor = isa<RankedTensorType>(indices[d].getType());
    if (isSparse != isTensor)
      return false;
  }
  return true;
}

// lowerViewLoad/lowerViewStore below call emitGatherLoad/emitScatterStore from
// TensorViewLowering.cpp. The generated .inc is not included here: it defines a
// second copy of helpers under the same names, so an edit to one copy would not
// reach the other. It stays in the tree because it also carries the affine
// helpers emitAffineGmTile, which folds the index step into the sparse dim's
// stride, and emitAffineRunInBounds, which range-checks both ends of a run once
// per tile; emitSingleAffineGather/Scatter will build on them once that
// strategy is selected.

// Lower a `tile.load` off a TensorView. Dense views use emitDenseTileLoad;
// gather_scatter views use emitGatherLoad to select payload DMA or scalar
// transfer with bounds handling. The tile geometry comes from `traceView`.

static LogicalResult lowerViewLoad(tile::LoadOp op, PatternRewriter &rewriter) {
  auto resultTy = dyn_cast<RankedTensorType>(op.getResult().getType());
  if (!resultTy)
    return rewriter.notifyMatchFailure(op, "expected ranked tensor result");

  TensorViewAccessInfo info = traceView(op.getSrc(), rewriter);
  if (!info.ok || op.getIndices().size() != info.rank() ||
      resultTy.getRank() != static_cast<int64_t>(info.rank()) ||
      resultTy.getElementType() != info.elementType ||
      resultTy.getShape() != ArrayRef<int64_t>(info.tile))
    return rewriter.notifyMatchFailure(op, "unsupported TensorView load shape");
  if (!viewIndicesWellTyped(info, op.getIndices()))
    return rewriter.notifyMatchFailure(
        op,
        "TensorView load: sparse dims need tensor indices, dense dims scalar");

  Location loc = op.getLoc();
  // Only the GM -> UB DMA is lowered here; other on-chip spaces
  // (L1/L0A/L0B/L0C) are unsupported.
  hivm::AddressSpace space = resolveTileSpace(op.getDstSpace());
  if (space != hivm::AddressSpace::UB)
    return rewriter.notifyMatchFailure(
        op, "TensorView load: dst_space other than UB is unsupported");

  Value pad = emitPadConstant(rewriter, loc, info.elementType, info.padding);

  // PartitionView/StridedView
  if (!info.isSparse()) {
    SmallVector<Value> validLengths;
    Value offset =
        emitViewGeometry(rewriter, loc, info, op.getIndices(), &validLengths);
    Value tensor =
        emitDenseTileLoad(rewriter, loc, info, op.getIndices(), offset,
                          validLengths, space, resultTy, pad);
    rewriter.replaceOp(op, tensor);
    return success();
  }

  // GatherScatterView selects per-index payload DMA when the strategy permits,
  // otherwise scalar transfer. Out-of-bounds elements take the padding value.
  // emitGatherLoad covers every lowerable gather: its own ScalarTransfer
  // branch is the element-wise path, so there is no fallback to add here.
  // A failure means the view is not lowerable at all, which leaves the
  // tile.load for whoever can handle it rather than being quietly dropped.
  // GatherScatterView
  auto gathered = emitGatherLoad(rewriter, loc, info, op.getIndices(), resultTy,
                                 space, pad);
  if (failed(gathered))
    return rewriter.notifyMatchFailure(op, "TensorView load: view is not "
                                           "lowerable as a gather");
  rewriter.replaceOp(op, *gathered);
  return success();
}

// Lower a `tile.store` into a TensorView. GatherScatterView selects per-index
// payload DMA or scalar transfer and leaves out-of-bounds elements unwritten;
// dense views use the dense store path below.
static LogicalResult lowerViewStore(tile::StoreOp op,
                                    PatternRewriter &rewriter) {
  auto valueTy = dyn_cast<RankedTensorType>(op.getSrc().getType());
  if (!valueTy)
    return rewriter.notifyMatchFailure(op, "expected ranked tensor source");

  TensorViewAccessInfo info = traceView(op.getDst(), rewriter);
  if (!info.ok || op.getIndices().size() != info.rank() ||
      valueTy.getRank() != static_cast<int64_t>(info.rank()) ||
      valueTy.getElementType() != info.elementType ||
      valueTy.getShape() != ArrayRef<int64_t>(info.tile))
    return rewriter.notifyMatchFailure(op,
                                       "unsupported TensorView store shape");
  if (!viewIndicesWellTyped(info, op.getIndices()))
    return rewriter.notifyMatchFailure(
        op,
        "TensorView store: sparse dims need tensor indices, dense dims scalar");

  Location loc = op.getLoc();
  // Only the UB -> GM DMA is lowered here; other on-chip spaces
  // (L1/L0A/L0B/L0C) are unsupported.
  hivm::AddressSpace srcSpace = resolveTileSpace(op.getSrcSpace());
  if (srcSpace != hivm::AddressSpace::UB)
    return rewriter.notifyMatchFailure(
        op, "TensorView store: src_space other than UB is unsupported");

  // A gather_scatter view writes valid payloads or scalar elements to their
  // indexed coordinates. As on the load side, emitScatterStore's
  // ScalarTransfer branch *is* the element-wise scatter, so a failure means
  // the view is not lowerable rather than "take the slow path".
  if (!info.sparseDims.empty()) {
    if (failed(emitScatterStore(rewriter, loc, info, op.getIndices(),
                                op.getSrc(), srcSpace)))
      return rewriter.notifyMatchFailure(op, "TensorView store: view is not "
                                             "lowerable as a scatter");
    rewriter.eraseOp(op);
    return success();
  }

  SmallVector<Value> validLengths;
  Value offset =
      emitViewGeometry(rewriter, loc, info, op.getIndices(), &validLengths);
  Value gm = emitViewGmTile(rewriter, loc, info, offset);
  Value ub = rewriter.create<memref::AllocOp>(
      loc, makeSpaceMemref(rewriter.getContext(), info.tile, info.elementType,
                           srcSpace));
  // Stage the whole tile in UB with static shapes and clip only the UB -> GM
  // DMA to the in-bounds prefix. Slicing the source tensor to the prefix first
  // would hand the rest of the pipeline a dynamically shaped tensor, which
  // fails to compile for any computed store value.
  auto materialize = rewriter.create<bufferization::MaterializeInDestinationOp>(
      loc, op.getSrc(), ub);
  materialize->setAttr("writable", rewriter.getUnitAttr());
  Value gmSub = emitPrefixSubview(rewriter, loc, gm, validLengths);
  Value ubSub = emitPrefixSubview(rewriter, loc, ub, validLengths);
  rewriter.create<hivm::StoreOp>(loc, TypeRange{}, ubSub, gmSub);
  rewriter.eraseOp(op);
  return success();
}

static void lowerScatteredLoad(tile::CopyOp op, Value ptr, Value buf,
                               PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value loaded = rewriter.create<triton::LoadOp>(
      loc, ptr, Value(), Value(), ArrayRef<int32_t>{},
      std::optional<triton::PaddingOption>(), triton::CacheModifier::NONE,
      triton::EvictionPolicy::NORMAL, false);

  auto ty = cast<RankedTensorType>(loaded.getType());
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  Value mem = rewriter.create<bufferization::ToMemrefOp>(
      loc, MemRefType::get(ty.getShape(), ty.getElementType()), loaded);
#else
  Value mem = rewriter.create<bufferization::ToBufferOp>(
      loc, MemRefType::get(ty.getShape(), ty.getElementType()), loaded);
#endif

  rewriter.create<hivm::CopyOp>(loc, TypeRange{}, mem,
                                getAsMemRef(buf, rewriter));
  rewriter.eraseOp(op);
}

static void lowerScatteredStore(tile::CopyOp op, Value buf, Value ptr,
                                PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value mem = getAsMemRef(buf, rewriter);
  auto m = cast<MemRefType>(mem.getType());

  Value t = rewriter.create<bufferization::ToTensorOp>(
      loc, RankedTensorType::get(m.getShape(), m.getElementType()), mem, true,
      false);

  rewriter.replaceOpWithNewOp<triton::StoreOp>(
      op, ptr, t, Value(), ArrayRef<int32_t>{}, triton::CacheModifier::NONE,
      triton::EvictionPolicy::NORMAL);
}

static bool isTritonPointerLike(Type ty) {
  if (isa<triton::PointerType>(ty))
    return true;
  if (auto rankedTy = dyn_cast<RankedTensorType>(ty))
    return isa<triton::PointerType>(rankedTy.getElementType());
  return false;
}

static hivm::PIPE mapPipe(int64_t tilePipe) {
  switch (static_cast<tile::Pipe>(tilePipe)) {
  case tile::Pipe::PIPE_M:
    return hivm::PIPE::PIPE_M;
  case tile::Pipe::PIPE_V:
    return hivm::PIPE::PIPE_V;
  case tile::Pipe::PIPE_MTE1:
    return hivm::PIPE::PIPE_MTE1;
  case tile::Pipe::PIPE_MTE2:
    return hivm::PIPE::PIPE_MTE2;
  case tile::Pipe::PIPE_MTE3:
    return hivm::PIPE::PIPE_MTE3;
  case tile::Pipe::PIPE_FIX:
    return hivm::PIPE::PIPE_FIX;
  case tile::Pipe::PIPE_S:
    return hivm::PIPE::PIPE_S;
  }
  llvm_unreachable("unknown CommonIR pipe");
}

static hivm::EVENT mapEvent(int64_t tileEvent) {
  return static_cast<hivm::EVENT>(tileEvent);
}

// =============================================================================
// Step 1: tile.alloc → memref.alloc + #hivm.address_space
// =============================================================================
struct TileAllocToMemRef : OpRewritePattern<tile::AllocOp> {
  using OpRewritePattern<tile::AllocOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::AllocOp op,
                                PatternRewriter &rewriter) const final {
    auto bufTy = op.getResult().getType();
    rewriter.replaceOpWithNewOp<memref::AllocOp>(op, convertBufToMemRef(bufTy));
    return success();
  }
};

// =============================================================================
// step 1.5
// =============================================================================

struct TileSubviewToMemrefSubview : public OpRewritePattern<tile::SubViewOp> {
  using OpRewritePattern<tile::SubViewOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::SubViewOp op,
                                PatternRewriter &rewriter) const override {
    // 1. Convert the source buffer and deduce the result type
    Value sourceMemRef = getAsMemRef(op.getOperand(0), rewriter);
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
    auto sourceMemRefType = sourceMemRef.getType().cast<MemRefType>();
#else
    auto sourceMemRefType = mlir::cast<MemRefType>(sourceMemRef.getType());
#endif

    // 2. Map dynamic offsets directly to OpFoldResult
    SmallVector<OpFoldResult> mixedOffsets = llvm::to_vector<4>(llvm::map_range(
        op.getOffsets(), [](Value v) { return OpFoldResult(v); }));

    // 3. Unpack static sizes and strides into OpFoldResult arrays
    SmallVector<OpFoldResult> mixedSizes = getAsOpFoldResult(op.getSizesAttr());
    SmallVector<OpFoldResult> mixedStrides =
        getAsOpFoldResult(op.getStridesAttr());

    auto targetShape = op.getType().getShape();
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
    auto inferredType = memref::SubViewOp::inferRankReducedResultType(
                            targetShape, sourceMemRefType, mixedOffsets,
                            mixedSizes, mixedStrides)
                            .cast<MemRefType>();
#else
    auto inferredType =
        mlir::cast<MemRefType>(memref::SubViewOp::inferRankReducedResultType(
            targetShape, sourceMemRefType, mixedOffsets, mixedSizes,
            mixedStrides));
#endif

    // 4. Replace the old op with the standard memref.subview
    auto memrefSubview = rewriter.create<memref::SubViewOp>(
        op.getLoc(), inferredType, sourceMemRef, mixedOffsets, mixedSizes,
        mixedStrides);

    rewriter.replaceOp(op, memrefSubview.getResult());

    return success();
  }
};

// =============================================================================
// Step 2: tile.to_tensor → UnrealizedConversionCast (memref → tensor)
// =============================================================================
struct TileToTensorEliminate : OpRewritePattern<tile::ToTensorOp> {
  using OpRewritePattern<tile::ToTensorOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::ToTensorOp op,
                                PatternRewriter &rewriter) const final {
    // Convert !tile.buf operands (e.g. helper-function arguments before Step N
    // rewrites function signatures) to memref before emitting to_tensor.
    Value src = getAsMemRef(op.getOperand(), rewriter);
    auto resultTy = op.getResult().getType();
    if (op->getAttr("writable")) {
      // The caller (tle.dsa.to_tensor defaults to writable=True) expects an
      // in-place view: custom ops use such a tensor as a DPS out and write
      // the results back into the source buffer. Lower it to a writable
      // bufferization.to_tensor; a plain cast would make One-Shot
      // Bufferization copy the out into a fresh UB allocation that
      // hivm-plan-memory cannot plan, which ends up as a `call @malloc` in
      // the device code (AICore link failure) and a broken dataflow.
      rewriter.replaceOpWithNewOp<bufferization::ToTensorOp>(
          op, cast<RankedTensorType>(resultTy), src,
          /*restrict=*/true, /*writable=*/true);
      return success();
    }
    if (src.getType() != resultTy) {
      auto cast = rewriter.create<UnrealizedConversionCastOp>(op.getLoc(),
                                                              resultTy, src);
      rewriter.replaceOp(op, cast->getResult(0));
    } else {
      rewriter.replaceOp(op, src);
    }
    return success();
  }
};

// =============================================================================
// Step 3: tile.copy → hivm.copy / memref.copy
//   - tile.* source  → hivm.copy (on-chip buffer DMA)
//   - !tt.ptr source → memref.copy (GM→local DMA; later passes lower it)
// =============================================================================
struct TileCopyToHIVM : OpRewritePattern<tile::CopyOp> {
  using OpRewritePattern<tile::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::CopyOp op,
                                PatternRewriter &rewriter) const final {
    Value src = op.getOperand(0);
    Value dst = op.getOperand(1);

    if (isTensorOfPointer(src.getType())) {
      lowerScatteredLoad(op, src, dst, rewriter);
      return success();
    }
    if (isTensorOfPointer(dst.getType())) {
      lowerScatteredStore(op, src, dst, rewriter);
      return success();
    }

    Value srcMem = getAsMemRef(src, rewriter);
    Value dstMem = getAsMemRef(dst, rewriter);
    if (isTritonPointerLike(src.getType())) {
      rewriter.replaceOpWithNewOp<memref::CopyOp>(op, srcMem, dstMem);
      return success();
    }
    rewriter.create<hivm::CopyOp>(op.getLoc(), TypeRange{}, srcMem, dstMem);
    rewriter.eraseOp(op);
    return success();
  }
};

struct TileStoreTensorToHIVM : OpRewritePattern<tile::StoreTensorOp> {
  using OpRewritePattern<tile::StoreTensorOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::StoreTensorOp op,
                                PatternRewriter &rewriter) const final {
    Value dstMem = getAsMemRef(op.getOperand(1), rewriter);
    Value srcMem = op.getOperand(0);
    if (!isa<MemRefType>(srcMem.getType())) {
      auto tensorTy = dyn_cast<RankedTensorType>(srcMem.getType());
      if (!tensorTy)
        return failure();
      auto memrefTy =
          MemRefType::get(tensorTy.getShape(), tensorTy.getElementType());
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
      srcMem = rewriter.create<bufferization::ToMemrefOp>(op.getLoc(), memrefTy,
                                                          srcMem);
#else
      srcMem = rewriter.create<bufferization::ToBufferOp>(op.getLoc(), memrefTy,
                                                          srcMem);
#endif
    }

    rewriter.create<hivm::CopyOp>(op.getLoc(), TypeRange{}, srcMem, dstMem);
    rewriter.eraseOp(op);
    return success();
  }
};

// =============================================================================
// Step 4: tile.load → hivm.load
// =============================================================================
struct TileLoadToHIVM : OpRewritePattern<tile::LoadOp> {
  using OpRewritePattern<tile::LoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::LoadOp op,
                                PatternRewriter &rewriter) const final {
    // TensorView operand -> direct lowering (dense DMA or gather_scatter
    // gather).
    if (auto viewTy = dyn_cast<tv::TensorViewType>(op.getSrc().getType())) {
      if (isViewLowerable(viewTy, op.getIndices().size()))
        return lowerViewLoad(op, rewriter);
      return failure();
    }
    auto resultTy = op.getResult().getType();
    if (auto t = dyn_cast<tile::TensorType>(resultTy)) {
      auto memrefTy = convertTensorToMemRef(t);
      rewriter.replaceOpWithNewOp<hivm::LoadOp>(op, memrefTy, op.getSrc());
      return success();
    }
    return failure();
  }
};

// =============================================================================
// Step 4: tile.store → hivm.store
// =============================================================================
struct TileStoreToHIVM : OpRewritePattern<tile::StoreOp> {
  using OpRewritePattern<tile::StoreOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::StoreOp op,
                                PatternRewriter &rewriter) const final {
    // TensorView destination -> direct lowering (dense DMA or gather_scatter
    // scatter).
    if (auto viewTy = dyn_cast<tv::TensorViewType>(op.getDst().getType())) {
      if (isViewLowerable(viewTy, op.getIndices().size()))
        return lowerViewStore(op, rewriter);
      return failure();
    }
    if (!op.getIndices().empty())
      return failure();
    Value src = getAsMemRef(op.getSrc(), rewriter);
    rewriter.replaceOpWithNewOp<hivm::StoreOp>(op, Type(), src, op.getDst());
    return success();
  }
};

// =============================================================================
// Step 5: Sync ops
// =============================================================================
struct TileSetFlagToHIVM : OpRewritePattern<tile::SetFlagOp> {
  using OpRewritePattern<tile::SetFlagOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(tile::SetFlagOp op,
                                PatternRewriter &rewriter) const final {
    auto *ctx = op->getContext();
    rewriter.replaceOpWithNewOp<hivm::SetFlagOp>(
        op,
        hivm::PipeAttr::get(ctx,
                            mapPipe(static_cast<int64_t>(op.getProducer()))),
        hivm::PipeAttr::get(ctx,
                            mapPipe(static_cast<int64_t>(op.getConsumer()))),
        hivm::EventAttr::get(ctx,
                             mapEvent(static_cast<int64_t>(op.getEvent()))),
        Value());
    return success();
  }
};

struct TileWaitFlagToHIVM : OpRewritePattern<tile::WaitFlagOp> {
  using OpRewritePattern<tile::WaitFlagOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(tile::WaitFlagOp op,
                                PatternRewriter &rewriter) const final {
    auto *ctx = op->getContext();
    rewriter.replaceOpWithNewOp<hivm::WaitFlagOp>(
        op,
        hivm::PipeAttr::get(ctx,
                            mapPipe(static_cast<int64_t>(op.getProducer()))),
        hivm::PipeAttr::get(ctx,
                            mapPipe(static_cast<int64_t>(op.getConsumer()))),
        hivm::EventAttr::get(ctx,
                             mapEvent(static_cast<int64_t>(op.getEvent()))),
        Value());
    return success();
  }
};

struct TilePipeBarrierToHIVM : OpRewritePattern<tile::PipeBarrierOp> {
  using OpRewritePattern<tile::PipeBarrierOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(tile::PipeBarrierOp op,
                                PatternRewriter &rewriter) const final {
    auto *ctx = op->getContext();
    rewriter.replaceOpWithNewOp<hivm::PipeBarrierOp>(
        op,
        hivm::PipeAttr::get(ctx, mapPipe(static_cast<int64_t>(op.getPipe()))));
    return success();
  }
};

struct TileCubeWaitToHIVM : OpRewritePattern<tile::CubeWaitOp> {
  using OpRewritePattern<tile::CubeWaitOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(tile::CubeWaitOp op,
                                PatternRewriter &rewriter) const final {
    auto *ctx = op->getContext();
    rewriter.replaceOpWithNewOp<hivm::SyncBlockWaitOp>(
        op, hivm::TCoreTypeAttr::get(ctx, hivm::TCoreType::VECTOR),
        hivm::PipeAttr::get(ctx, hivm::PIPE::PIPE_FIX),
        hivm::PipeAttr::get(ctx, hivm::PIPE::PIPE_MTE3),
        OpFoldResult(rewriter.getIndexAttr(0)));
    return success();
  }
};

struct TileGmOffsetToHIVM : OpRewritePattern<tile::GmOffsetOp> {
  using OpRewritePattern<tile::GmOffsetOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(tile::GmOffsetOp op,
                                PatternRewriter &rewriter) const final {
    auto loc = op.getLoc();
    Value result = op.getBase();
    auto indices = op.getIndices();
    auto strides = op.getStrides();
    for (size_t i = 0; i < indices.size(); ++i) {
      Value off = rewriter.create<arith::MulIOp>(loc, indices[i], strides[i]);
      result = rewriter.create<arith::AddIOp>(loc, result, off);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern A: !tt.ptr<tensor<>> -> memref<>
//===----------------------------------------------------------------------===//
struct LowerPtrTensorCastToMemref
    : public OpRewritePattern<UnrealizedConversionCastOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(UnrealizedConversionCastOp op,
                                PatternRewriter &rewriter) const override {
    if (!isOneToOne(op))
      return failure();
    Value in = op.getInputs().front();
    auto ptrTy = dyn_cast<triton::PointerType>(in.getType());
    if (!ptrTy)
      return failure();
    auto tensorPointee = dyn_cast<RankedTensorType>(ptrTy.getPointeeType());
    if (!tensorPointee)
      return failure();
    auto outMemref = dyn_cast<MemRefType>(op->getResult(0).getType());
    if (!outMemref)
      return failure();
    if (outMemref.getShape() != tensorPointee.getShape() ||
        outMemref.getElementType() != tensorPointee.getElementType())
      return failure();

    Location loc = op.getLoc();
    // %t = tt.load %ptr : !tt.ptr<tensor<...>> (tensor-pointer overload)
    Value loaded = rewriter.create<triton::LoadOp>(
        loc, in, /*boundaryCheck=*/ArrayRef<int32_t>{},
        /*padding=*/std::optional<triton::PaddingOption>(),
        triton::CacheModifier::NONE, triton::EvictionPolicy::NORMAL,
        /*isVolatile=*/false);
    // %m = bufferization.to_memref %t
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
    Value asMemref =
        rewriter.create<bufferization::ToMemrefOp>(loc, outMemref, loaded);
#else
    Value asMemref =
        rewriter.create<bufferization::ToBufferOp>(loc, outMemref, loaded);
#endif
    rewriter.replaceOp(op, asMemref);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern B: memref<..., #space> -> tensor<...>
//===----------------------------------------------------------------------===//
struct LowerMemrefCastToTensor
    : public OpRewritePattern<UnrealizedConversionCastOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(UnrealizedConversionCastOp op,
                                PatternRewriter &rewriter) const override {
    if (!isOneToOne(op))
      return failure();
    Value in = op.getInputs().front();
    auto memrefTy = dyn_cast<MemRefType>(in.getType());
    if (!memrefTy)
      return failure();
    auto tensorOut = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!tensorOut)
      return failure();
    if (memrefTy.getShape() != tensorOut.getShape() ||
        memrefTy.getElementType() != tensorOut.getElementType())
      return failure();

    Location loc = op.getLoc();
    // %t = bufferization.to_tensor %m restrict
    Value asTensor = rewriter.create<bufferization::ToTensorOp>(
        loc, tensorOut, in, /*restrict=*/true, /*writable=*/false);
    rewriter.replaceOp(op, asTensor);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern C (utility): simplify chains of one-to-one unrealized casts whose
// outer source type equals the outer result type.  This catches cases like
//   %a = unrealized_conversion_cast %x : memref -> tensor
//   %b = unrealized_conversion_cast %a : tensor -> memref
// which arise after the linalg pass partially converts surrounding ops.
//===----------------------------------------------------------------------===//
struct FoldRoundtripCast : public OpRewritePattern<UnrealizedConversionCastOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(UnrealizedConversionCastOp op,
                                PatternRewriter &rewriter) const override {
    if (!isOneToOne(op))
      return failure();
    Value in = op.getInputs().front();
    auto prev = in.getDefiningOp<UnrealizedConversionCastOp>();
    if (!prev || !isOneToOne(prev))
      return failure();
    Value origin = prev.getInputs().front();
    if (origin.getType() != op->getResult(0).getType())
      return failure();
    rewriter.replaceOp(op, origin);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Rewrite pattern: fold staging alloc + copy1 + to_tensor + copy2
//===----------------------------------------------------------------------===//
struct FoldStagingCopyPattern : public OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    Value stage = copyOp.getSource();
    auto stageCast = stage.getDefiningOp<memref::MemorySpaceCastOp>();
    if (stageCast)
      stage = stageCast.getSource();
    Value dst = copyOp.getTarget();

    // ① Destination must have an explicit memory space (on-chip buffer).
    auto dstType = dyn_cast<MemRefType>(dst.getType());
    if (!dstType || !dstType.getMemorySpace())
      return failure();

    // ② Source must be a staging memref.alloc in default/GM address space.
    auto stageAlloc = stage.getDefiningOp<memref::AllocOp>();
    if (!stageAlloc)
      return failure();
    auto stageType = stageAlloc.getType();
    if (auto stageSpace = stageType.getMemorySpace()) {
      auto stageAddr = dyn_cast<hivm::AddressSpaceAttr>(stageSpace);
      if (!stageAddr || stageAddr.getAddressSpace() != hivm::AddressSpace::GM)
        return failure();
    }

    // ③ Enumerate the source copy: memref.copy %src, %stage.
    //    Collect all users of %stage to verify the expected pattern.
    memref::CopyOp srcCopy;
    Operation *stageMark = nullptr;
    bufferization::ToTensorOp toTensor;
    Operation *tensorMark = nullptr;
    SmallVector<Operation *> otherUses;

    for (Operation *user : stage.getUsers()) {
      if (auto c = dyn_cast<memref::CopyOp>(user)) {
        if (c.getTarget() == stage) {
          if (srcCopy)
            return failure(); // multiple incoming copies — ambiguous
          srcCopy = c;
        } else if (c == copyOp.getOperation()) {
          continue; // the outgoing copy we are folding
        } else {
          otherUses.push_back(user);
        }
      } else if (isAnnotationMark(user)) {
        if (stageMark)
          otherUses.push_back(user);
        else
          stageMark = user;
      } else if (stageCast && user == stageCast.getOperation()) {
        continue;
      } else if (auto tt = dyn_cast<bufferization::ToTensorOp>(user)) {
        if (toTensor)
          otherUses.push_back(user);
        else
          toTensor = tt;
      } else {
        otherUses.push_back(user);
      }
    }

    // srcCopy is mandatory; toTensor is optional (Flavour A has it, B doesn't).
    if (!srcCopy || !otherUses.empty())
      return failure();

    // Collect annotation.mark users of the tensor value (only if toTensor
    // exists — Flavour A path).
    if (toTensor) {
      Value tensorVal = toTensor.getResult();
      for (Operation *user : tensorVal.getUsers()) {
        if (isAnnotationMark(user) && !tensorMark)
          tensorMark = user;
      }
    }

    Location loc = copyOp.getLoc();
    Value src = castDefaultMemrefToGM(srcCopy.getSource(), loc, rewriter);
    Value dstCbuf = dst;

    // ④ Create the merged copy: memref.copy %src, %dst(#space)
    rewriter.create<memref::CopyOp>(loc, src, dstCbuf);

    // ⑤ If there was an annotation.mark on %stage, move it to %dst.
    if (stageMark) {
      OperationState state(loc, "annotation.mark");
      state.addOperands(dstCbuf);
      for (auto &namedAttr : stageMark->getAttrs())
        state.addAttribute(namedAttr.getName(), namedAttr.getValue());
      rewriter.create(state);
    }

    // ⑥ For Flavour A: drop the address space via memory_space_cast and
    //    re-create the to_tensor pointing at the cbuf alloc.
    //    For Flavour B: nothing to do — the tensor path never existed.
    if (toTensor) {
      auto genericType =
          MemRefType::get(dstType.getShape(), dstType.getElementType());
      Value cast =
          rewriter.create<memref::MemorySpaceCastOp>(loc, genericType, dstCbuf);
      Value tensor = rewriter.create<bufferization::ToTensorOp>(
          toTensor.getLoc(), toTensor.getType(), cast, toTensor.getRestrict(),
          toTensor.getWritable());

      // ⑦ If there was an annotation.mark on the tensor value, re-create it.
      if (tensorMark) {
        OperationState state(loc, "annotation.mark");
        state.addOperands(tensor);
        for (auto &namedAttr : tensorMark->getAttrs())
          state.addAttribute(namedAttr.getName(), namedAttr.getValue());
        rewriter.create(state);
      }

      rewriter.replaceOp(toTensor, tensor);
    }

    // ⑧ Erase the dead ops.
    rewriter.eraseOp(copyOp);
    rewriter.eraseOp(srcCopy);
    if (stageCast)
      rewriter.eraseOp(stageCast);
    if (stageMark)
      rewriter.eraseOp(stageMark);
    if (tensorMark)
      rewriter.eraseOp(tensorMark);

    return success();
  }
};

static Value getToTensorBuffer(bufferization::ToTensorOp op) {
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  return op.getMemref();
#else
  return op.getBuffer();
#endif
}

static Value getToBufferSourceTensor(Operation *op) {
  if (!op)
    return Value();
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  if (auto toMemref = dyn_cast<bufferization::ToMemrefOp>(op))
    return toMemref.getTensor();
#else
  if (auto toBuffer = dyn_cast<bufferization::ToBufferOp>(op))
    return toBuffer.getTensor();
#endif
  return Value();
}

static bool isOnChipMemSpace(Attribute space) {
  auto addr = dyn_cast_or_null<hivm::AddressSpaceAttr>(space);
  return addr && addr.getAddressSpace() != hivm::AddressSpace::GM;
}

static bool isInCubeScope(Operation *op) {
  if (auto scopeOp = op->getParentOfType<scope::ScopeOp>()) {
    if (auto coreType =
            scopeOp->getAttrOfType<hivm::TCoreTypeAttr>("hivm.tcore_type"))
      return coreType.getTcoretype() == hivm::TCoreType::CUBE;
  }
  return false;
}

static bool areEquivalentMemRefs(Value a, Value b) {
  if (a == b)
    return true;
  auto svA = a.getDefiningOp<memref::SubViewOp>();
  auto svB = b.getDefiningOp<memref::SubViewOp>();
  if (!svA || !svB)
    return false;
  if (!areEquivalentMemRefs(svA.getSource(), svB.getSource()))
    return false;
  return svA.getMixedOffsets() == svB.getMixedOffsets() &&
         svA.getMixedSizes() == svB.getMixedSizes() &&
         svA.getMixedStrides() == svB.getMixedStrides();
}

// BiShengIR >= 2.0 (CANN 9.2.1) lowers materialize_in_destination back to a
// copy, which cannot target L0C. Keep an explicit CC allocation on both sides
// of MMAD and Fixpipe when the tensor views refer to a private, non-aliased
// buffer.
static bool isPrivateL0C(Value buffer) {
  // Before TritonToLinalg, custom operands still require ranked tensors.
  auto alloc = buffer.getDefiningOp<memref::AllocOp>();
  if (!alloc || !alloc->getParentOfType<func::FuncOp>())
    return false;
  auto space = dyn_cast_or_null<hivm::AddressSpaceAttr>(
      alloc.getType().getMemorySpace());
  if (!space || space.getAddressSpace() != hivm::AddressSpace::L0C)
    return false;
  return llvm::all_of(buffer.getUsers(), [](Operation *user) {
    return isa<bufferization::ToTensorOp,
               bufferization::MaterializeInDestinationOp, hivm::CustomOp,
               memref::DeallocOp>(user);
  });
}

static bool touchesBetween(Value buffer, Operation *first, Operation *last) {
  if (first->getBlock() != last->getBlock())
    return true;
  for (Operation *user : buffer.getUsers()) {
    auto *op = first->getBlock()->findAncestorOpInBlock(*user);
    if (op && op != first && op != last && first->isBeforeInBlock(op) &&
        op->isBeforeInBlock(last))
      return true;
  }
  return false;
}

static bool isOverwritingMmadInit(Operation *op, Value dst) {
  auto tt = dyn_cast<bufferization::ToTensorOp>(op);
  if (!tt || getToTensorBuffer(tt) != dst || !tt.getWritable() ||
      !tt.getResult().hasOneUse())
    return false;
  auto mmad = dyn_cast<hivm::MmadL1Op>(*tt.getResult().getUsers().begin());
  if (!mmad || mmad.getC() != tt.getResult())
    return false;
  auto initConst = getConstantIntValue(mmad.getInitCondition());
  return initConst && *initConst != 0;
}

static bool opOrNestedUses(Operation *op, Value v) {
  bool found = false;
  op->walk([&](Operation *nested) {
    if (llvm::is_contained(nested->getOperands(), v)) {
      found = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

static std::optional<int64_t> tryGetConstIntValue(Value v) {
  if (auto c = getConstantIntValue(v))
    return c;
  if (auto ext = v.getDefiningOp<arith::ExtSIOp>())
    return getConstantIntValue(ext.getIn());
  if (auto ext = v.getDefiningOp<arith::ExtUIOp>()) {
    if (auto c = getConstantIntValue(ext.getIn())) {
      unsigned width = cast<IntegerType>(ext.getIn().getType()).getWidth();
      if (width < 64)
        return *c & ((int64_t{1} << width) - 1);
      return c;
    }
  }
  return std::nullopt;
}

// Lower `__builtin_nd2nz` (emitted by `tle.dsa.ascend.nd2nz`) to native
// `hivm.hir.nd2nz {dst_continuous}` after TritonToLinalg lowers the GM pointer
// operand to a memref.
struct LowerBuiltinND2NZ : public OpRewritePattern<hivm::CustomOp> {
  using OpRewritePattern<hivm::CustomOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hivm::CustomOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getName() != "__builtin_nd2nz")
      return failure();
    if (op.getInputs().size() != 4 || op.getOutputs().size() != 1 ||
        op->getNumResults() != 1)
      return failure();

    Value src = op.getInputs()[0];
    auto srcTy = dyn_cast<MemRefType>(src.getType());
    if (!srcTy)
      return failure();

    auto toTensor =
        op.getOutputs()[0].getDefiningOp<bufferization::ToTensorOp>();
    if (!toTensor)
      return failure();
    Value dst = getToTensorBuffer(toTensor);
    auto dstTy = dyn_cast<MemRefType>(dst.getType());
    if (!dstTy || !dstTy.hasStaticShape())
      return failure();
    auto dstSpace =
        dyn_cast_or_null<hivm::AddressSpaceAttr>(dstTy.getMemorySpace());
    if (!dstSpace || dstSpace.getAddressSpace() != hivm::AddressSpace::L1)
      return failure();
    if (dstTy.getElementType() != srcTy.getElementType())
      return failure();

    Value res = op->getResult(0);
    if (!res.hasOneUse())
      return failure();
    auto matOp = dyn_cast<bufferization::MaterializeInDestinationOp>(
        *res.getUsers().begin());
    if (!matOp || matOp->getNumResults() != 0 ||
        !areEquivalentMemRefs(matOp.getDest(), dst))
      return failure();

    Location loc = op.getLoc();
    Value dst4D = dst;
    if (dstTy.getRank() == 3) {
      int64_t c1 = dstTy.getDimSize(0);
      int64_t mAlloc = dstTy.getDimSize(1);
      int64_t c0 = dstTy.getDimSize(2);
      if (mAlloc <= 0 || mAlloc % 16 != 0)
        return failure();
      SmallVector<int64_t> dstStrides;
      int64_t dstOffset = 0;
      if (failed(dstTy.getStridesAndOffset(dstStrides, dstOffset)) ||
          ShapedType::isDynamic(dstStrides[1]))
        return failure();
      SmallVector<int64_t> expShape = {c1, mAlloc / 16, 16, c0};
      SmallVector<int64_t> expStrides = {dstStrides[0], dstStrides[1] * 16,
                                         dstStrides[1], dstStrides[2]};
      MemRefLayoutAttrInterface expLayout;
      if (!dstTy.getLayout().isIdentity()) {
        expLayout = StridedLayoutAttr::get(rewriter.getContext(), dstOffset,
                                           expStrides);
      }
      auto expTy = MemRefType::get(expShape, dstTy.getElementType(), expLayout,
                                   dstTy.getMemorySpace());
      SmallVector<ReassociationIndices> reassoc = {{0}, {1, 2}, {3}};
      dst4D = rewriter.create<memref::ExpandShapeOp>(loc, expTy, dst, reassoc);
    } else if (dstTy.getRank() != 4) {
      return failure();
    }

    auto asIndexFoldResult = [&](Value val,
                                 int64_t &staticVal) -> OpFoldResult {
      if (auto c = tryGetConstIntValue(val)) {
        staticVal = *c;
        return rewriter.getIndexAttr(*c);
      }
      staticVal = ShapedType::kDynamic;
      return rewriter
          .create<arith::IndexCastOp>(loc, rewriter.getIndexType(), val)
          .getResult();
    };

    int64_t rowsStatic = ShapedType::kDynamic;
    int64_t colsStatic = ShapedType::kDynamic;
    int64_t strideStatic = ShapedType::kDynamic;
    OpFoldResult rowsOfr = asIndexFoldResult(op.getInputs()[1], rowsStatic);
    OpFoldResult colsOfr = asIndexFoldResult(op.getInputs()[2], colsStatic);
    OpFoldResult strideOfr = asIndexFoldResult(op.getInputs()[3], strideStatic);

    Value base = src;
    if (auto msCast = base.getDefiningOp<memref::MemorySpaceCastOp>())
      base = msCast.getSource();
    memref::ReinterpretCastOp srcReinterpret;
    OpFoldResult baseOffset;
    int64_t offsetStatic = 0;
    if (auto rc = base.getDefiningOp<memref::ReinterpretCastOp>()) {
      srcReinterpret = rc;
      base = rc.getSource();
      baseOffset = rc.getMixedOffsets()[0];
      if (auto c = getConstantIntValue(baseOffset)) {
        offsetStatic = *c;
        baseOffset = rewriter.getIndexAttr(*c);
      } else {
        offsetStatic = ShapedType::kDynamic;
      }
    } else {
      auto baseTy = cast<MemRefType>(base.getType());
      SmallVector<int64_t> baseStrides;
      int64_t staticOff = 0;
      if (succeeded(baseTy.getStridesAndOffset(baseStrides, staticOff)) &&
          !ShapedType::isDynamic(staticOff)) {
        offsetStatic = staticOff;
        baseOffset = rewriter.getIndexAttr(staticOff);
      } else {
        auto meta =
            rewriter.create<memref::ExtractStridedMetadataOp>(loc, base);
        base = meta.getBaseBuffer();
        baseOffset = meta.getOffset();
        offsetStatic = ShapedType::kDynamic;
      }
    }

    auto baseTy = cast<MemRefType>(base.getType());
    auto gmLayout = StridedLayoutAttr::get(rewriter.getContext(), offsetStatic,
                                           {strideStatic, 1});
    auto gmTy =
        MemRefType::get({rowsStatic, colsStatic}, srcTy.getElementType(),
                        gmLayout, baseTy.getMemorySpace());
    Value gmView = rewriter.create<memref::ReinterpretCastOp>(
        loc, gmTy, base, baseOffset, ArrayRef<OpFoldResult>{rowsOfr, colsOfr},
        ArrayRef<OpFoldResult>{strideOfr, rewriter.getIndexAttr(1)});

    rewriter.create<hivm::ND2NZOp>(loc, TypeRange{}, gmView, dst4D,
                                   rewriter.getUnitAttr());

    rewriter.eraseOp(matOp);
    rewriter.eraseOp(op);
    if (toTensor->use_empty())
      rewriter.eraseOp(toTensor);
    if (srcReinterpret && srcReinterpret->use_empty())
      rewriter.eraseOp(srcReinterpret);
    return success();
  }
};

// Native `hivm.hir.mmadL1` keeps tensor semantics through BiShengIR
// bufferization (pre-bufferizing it to memref crashes NormalizeMatmul), while
// BiShengIR >= 2.0 rejects `materialize_in_destination` targeting L0C (`#cc`).
// Forward an `mmadL1` result bound back to a private L0C buffer directly to
// subsequent `bufferization.to_tensor` readers up to the next overwrite, then
// drop the redundant `materialize_in_destination`.
struct ForwardMmadL1OnL0C
    : public OpRewritePattern<bufferization::MaterializeInDestinationOp> {
  using OpRewritePattern<
      bufferization::MaterializeInDestinationOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(bufferization::MaterializeInDestinationOp store,
                                PatternRewriter &rewriter) const override {
    Value dst = store.getDest();
    if (store->getNumResults() != 0 || !isPrivateL0C(dst))
      return failure();

    Value res = store.getSource();
    auto mmadOp = res.getDefiningOp<hivm::MmadL1Op>();
    if (!mmadOp || mmadOp->getBlock() != store->getBlock())
      return failure();

    Value root = res;
    while (auto prev = root.getDefiningOp<hivm::MmadL1Op>()) {
      if (prev->getBlock() != store->getBlock())
        return failure();
      root = prev.getC();
    }
    auto init = root.getDefiningOp<bufferization::ToTensorOp>();
    if (!init || getToTensorBuffer(init) != dst ||
        touchesBetween(dst, init, store))
      return failure();

    SmallVector<bufferization::ToTensorOp> readersToForward;
    bool killedInBlock = false;
    for (Operation *cur = store->getNextNode(); cur; cur = cur->getNextNode()) {
      if (auto mat = dyn_cast<bufferization::MaterializeInDestinationOp>(cur)) {
        if (mat.getDest() == dst) {
          killedInBlock = true;
          break;
        }
      }
      if (isOverwritingMmadInit(cur, dst)) {
        killedInBlock = true;
        break;
      }
      if (auto tt = dyn_cast<bufferization::ToTensorOp>(cur)) {
        if (getToTensorBuffer(tt) == dst) {
          if (!tt.getWritable()) {
            readersToForward.push_back(tt);
            continue;
          }
          if (readersToForward.empty() && tt.getResult().hasOneUse()) {
            if (auto nextMmad = dyn_cast<hivm::MmadL1Op>(
                    *tt.getResult().getUsers().begin());
                nextMmad && nextMmad.getC() == tt.getResult()) {
              readersToForward.push_back(tt);
              killedInBlock = true;
              break;
            }
          }
          return failure();
        }
      }
      if (isa<memref::DeallocOp>(cur))
        continue;
      if (opOrNestedUses(cur, dst))
        return failure();
    }

    if (!killedInBlock) {
      Block *dstBlock = dst.getParentBlock();
      Block *curBlock = store->getBlock();
      while (curBlock != dstBlock) {
        Operation *parent = curBlock->getParentOp();
        if (!parent)
          return failure();
        if (isa<LoopLikeOpInterface>(parent)) {
          // Next loop iteration must overwrite `dst` before any read.
          bool overwrittenFirst = false;
          for (Operation &op : *curBlock) {
            if (isa<memref::DeallocOp>(&op))
              continue;
            if (!opOrNestedUses(&op, dst))
              continue;
            overwrittenFirst = isOverwritingMmadInit(&op, dst);
            break;
          }
          if (!overwrittenFirst)
            return failure();
        }
        for (Operation *after = parent->getNextNode(); after;
             after = after->getNextNode()) {
          if (isa<memref::DeallocOp>(after))
            continue;
          if (!opOrNestedUses(after, dst))
            continue;
          if (isOverwritingMmadInit(after, dst))
            break;
          if (auto mat =
                  dyn_cast<bufferization::MaterializeInDestinationOp>(after);
              mat && mat.getDest() == dst)
            break;
          return failure();
        }
        curBlock = parent->getBlock();
      }
    }

    for (auto reader : readersToForward)
      rewriter.replaceOp(reader, res);
    rewriter.eraseOp(store);
    return success();
  }
};

struct BindMmadToL0C
    : public OpRewritePattern<bufferization::MaterializeInDestinationOp> {
  using OpRewritePattern<
      bufferization::MaterializeInDestinationOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(bufferization::MaterializeInDestinationOp store,
                                PatternRewriter &rewriter) const override {
    Value dst = store.getDest();
    if (store->getNumResults() || !isPrivateL0C(dst))
      return failure();
    SmallVector<hivm::CustomOp> chain;
    Value value = store.getSource();
    while (auto op = value.getDefiningOp<hivm::CustomOp>()) {
      auto symbol = op->getAttrOfType<StringAttr>("symbol");
      if (!symbol ||
          !(symbol.getValue().starts_with("custom_mmad_s8_r") ||
            symbol.getValue().starts_with("custom_mmad_bf16_r")) ||
          !value.hasOneUse() || op->getNumResults() != 1 ||
          op->getBlock() != store->getBlock())
        return failure();
      auto dps = cast<DestinationStyleOpInterface>(op.getOperation());
      if (dps.getNumDpsInits() != 1 ||
          dps.getDpsInitOperand(0)->getOperandNumber() + 1 !=
              op->getNumOperands())
        return failure();
      value = dps.getDpsInitOperand(0)->get();
      chain.push_back(op);
    }
    auto init = value.getDefiningOp<bufferization::ToTensorOp>();
    if (chain.empty() || !init || !value.hasOneUse() ||
        getToTensorBuffer(init) != dst || !init.getWritable() ||
        touchesBetween(dst, init, store))
      return failure();
    for (auto op : llvm::reverse(chain)) {
      rewriter.setInsertionPoint(op);
      SmallVector<Value> operands(op->getOperands());
      operands.back() = dst;
      OperationState state(op.getLoc(), op->getName(), operands, TypeRange{},
                           op->getAttrs());
      rewriter.create(state);
    }
    rewriter.eraseOp(store);
    for (auto op : chain)
      rewriter.eraseOp(op);
    if (init->use_empty())
      rewriter.eraseOp(init);
    return success();
  }
};

struct ReadFixpipeFromL0C : public OpRewritePattern<hivm::CustomOp> {
  using OpRewritePattern<hivm::CustomOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hivm::CustomOp op,
                                PatternRewriter &rewriter) const override {
    auto symbol = op->getAttrOfType<StringAttr>("symbol");
    if (!symbol || !symbol.getValue().starts_with("custom_fixpipe_l0c2gm_") ||
        op->getNumOperands() < 2 || op->getNumResults())
      return failure();
    auto view = op->getOperand(1).getDefiningOp<bufferization::ToTensorOp>();
    if (!view)
      return failure();
    Value src = getToTensorBuffer(view);
    if (!isPrivateL0C(src))
      return failure();
    // Defer to ForwardMmadL1OnL0C whenever `src` has any pending native
    // hivm::MmadL1Op writer (either before or after FoldInPlaceSelfCopyPattern)
    // so ReadFixpipeFromL0C does not steal the to_tensor view before forwarding
    // eliminates the L0C materialize_in_destination.
    for (auto *user : src.getUsers()) {
      if (auto mat = dyn_cast<bufferization::MaterializeInDestinationOp>(user);
          mat && mat.getDest() == src &&
          mat.getSource().getDefiningOp<hivm::MmadL1Op>())
        return failure();
      if (auto copy = dyn_cast<hivm::CopyOp>(user);
          copy && copy.getDst() == src) {
        if (Value srcTensor =
                getToBufferSourceTensor(copy.getSrc().getDefiningOp());
            srcTensor && srcTensor.getDefiningOp<hivm::MmadL1Op>())
          return failure();
      }
    }
    // A tile may feed multiple Fixpipes in nested loops. A read-only
    // sequence after the last writer keeps the same allocation throughout.
    auto *scope = view->getBlock()->findAncestorOpInBlock(*op);
    if (!scope)
      return failure();
    for (auto *user : src.getUsers()) {
      auto *other = view->getBlock()->findAncestorOpInBlock(*user);
      if (!other || other == view || other->isBeforeInBlock(view) ||
          scope->isBeforeInBlock(other))
        continue;
      auto read = dyn_cast<hivm::CustomOp>(user);
      if (!read || read->getNumOperands() < 2 || read->getOperand(1) != src ||
          !read->getAttrOfType<StringAttr>("symbol") ||
          !read->getAttrOfType<StringAttr>("symbol").getValue().starts_with(
              "custom_fixpipe_l0c2gm_"))
        return failure();
    }
    rewriter.modifyOpInPlace(op, [&] { op->setOperand(1, src); });
    if (view->use_empty())
      rewriter.eraseOp(view);
    return success();
  }
};

/// Fold self-copies where a DPS op (e.g. `hivm.hir.custom`) already takes
/// `bufferization.to_tensor %dst` as its DPS init operand and the caller
/// writes its tensor result back to `%dst` via `tle.dsa.to_buffer`:
///   %t   = bufferization.to_tensor %dst restrict writable
///   %res = dps_op ins(...) outs(%t) -> tensor<...>
///   %buf = bufferization.to_buffer %res
///   hivm.hir.copy ins(%buf) outs(%dst)
/// Rewrite the trailing `to_buffer + hivm.hir.copy` to
/// `bufferization.materialize_in_destination %res in writable %dst {restrict}`
/// so downstream one-shot bufferization updates `%dst` in-place without buffer
/// cloning or illegal on-chip self-copies (e.g. cbuf->cbuf, cc->cc).
struct FoldInPlaceSelfCopyPattern : public OpRewritePattern<hivm::CopyOp> {
  using OpRewritePattern<hivm::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hivm::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    Value dst = copyOp.getDst();
    auto dstMemRefTy = dyn_cast<MemRefType>(dst.getType());
    if (!dstMemRefTy || !isOnChipMemSpace(dstMemRefTy.getMemorySpace()))
      return failure();

    Operation *toBufOp = copyOp.getSrc().getDefiningOp();
    Value res = getToBufferSourceTensor(toBufOp);
    if (!res)
      return failure();

    auto dpsOp = res.getDefiningOp<DestinationStyleOpInterface>();
    if (!dpsOp)
      return failure();

    unsigned resIdx = cast<OpResult>(res).getResultNumber();
    if (resIdx >= dpsOp.getNumDpsInits())
      return failure();

    // A sequence of MMADs can accumulate into a single L0C tile before
    // the caller binds the last result. Follow only single-use MMAD edges.
    Value initial = dpsOp.getDpsInitOperand(resIdx)->get();
    while (true) {
      if (auto prev = initial.getDefiningOp<hivm::CustomOp>()) {
        auto symbol = prev->getAttrOfType<StringAttr>("symbol");
        if (!symbol || !symbol.getValue().starts_with("custom_mmad_") ||
            !initial.hasOneUse() || prev->getBlock() != copyOp->getBlock())
          return failure();
        auto producer = cast<DestinationStyleOpInterface>(prev.getOperation());
        if (producer.getNumDpsInits() != 1)
          return failure();
        initial = producer.getDpsInitOperand(0)->get();
        continue;
      }
      if (auto prevMmad = initial.getDefiningOp<hivm::MmadL1Op>()) {
        if (!initial.hasOneUse() || prevMmad->getBlock() != copyOp->getBlock())
          return failure();
        initial = prevMmad.getC();
        continue;
      }
      break;
    }
    auto toTensorOp = initial.getDefiningOp<bufferization::ToTensorOp>();
    if (!toTensorOp ||
        !areEquivalentMemRefs(getToTensorBuffer(toTensorOp), dst))
      return failure();

    rewriter.modifyOpInPlace(toTensorOp, [&]() {
      toTensorOp.setRestrict(true);
      toTensorOp.setWritable(true);
    });
    rewriter.create<bufferization::MaterializeInDestinationOp>(
        copyOp.getLoc(), Type{}, res, dst, /*restrict=*/true,
        /*writable=*/true);
    rewriter.eraseOp(copyOp);
    if (toBufOp->use_empty())
      rewriter.eraseOp(toBufOp);
    return success();
  }
};

// =============================================================================
// view base pointer signature legalization
// =============================================================================

// Convert a view base pointer to memref<?xT, GM> (a ranked pointee keeps its
// shape; otherwise a dynamic 1-D memref). The GM address space is preserved so
// the downstream lowering sees a global-memory buffer.
static MemRefType convertPtrToMemRef(Type ptrTy) {
  auto pointeeTy = tv::getPtrPointeeType(ptrTy);
  auto *ctx = pointeeTy.getContext();
  auto gmSpace = hivm::AddressSpaceAttr::get(ctx, hivm::AddressSpace::GM);
  if (auto rankedTy = dyn_cast<RankedTensorType>(pointeeTy))
    return MemRefType::get(rankedTy.getShape(), rankedTy.getElementType(),
                           MemRefLayoutAttrInterface{}, gmSpace);
  return MemRefType::get({ShapedType::kDynamic}, pointeeTy,
                         MemRefLayoutAttrInterface{}, gmSpace);
}

// Whether \p arg is a pointer this pass should convert: every use has to be a
// view construction. Deciding here rather than in the frontend builder is what
// makes the check sound: the whole body is already built, so the uses are all
// visible.
//
// A pointer that also feeds ordinary pointer arithmetic is left alone, and the
// mixed case consequently does not compile. Converting it was measured and is
// not the fix: the entry argument becomes a GM memref bridged back with an
// unrealized cast, which reads correctly after this pass, but the cast does not
// survive for the arithmetic users -- `tt.splat` ends up back on a bare
// `tt.ptr` and TritonToUnstructure fails. Not converting instead leaves
// `traceView` to bridge `tt.ptr` to memref at the point of use, which
// TritonToLinalg reports as a live materialization. Both directions fail, so
// supporting mixed use means giving the view its own buffer without retyping
// the argument.
static bool isExclusiveViewBasePtr(BlockArgument arg) {
  if (!isa<triton::PointerType>(arg.getType()))
    return false;
  if (arg.use_empty())
    return false;
  return llvm::all_of(arg.getUsers(), [](Operation *user) {
    return isa<tv::MakeTensorViewOp>(user);
  });
}

// Rewrite each kernel argument of \p func that only feeds view constructions to
// memref<?xT, GM>. The retyped entry-block argument is bridged back to its
// original pointer type with an unrealized_conversion_cast so that the
// make_tensor_view ops still consuming it keep verifying; the CommonIR-to-HIVM
// lowering recovers the memref through that cast.
//
// Without this the cast runs the other way: `getAsMemRef` would bridge a
// `tt.ptr` argument to a memref at the point of use, and nothing downstream
// resolves that direction -- TritonToLinalg reports the materialization as
// still live. Converting the argument itself is what gives the view a GM
// buffer.
static LogicalResult legalizeViewBasePtrSignature(triton::FuncOp func,
                                                  ModuleOp module) {
  if (func.empty())
    return success();

  Block &entry = func.front();
  SmallVector<Type> newInputs(func.getFunctionType().getInputs());
  SmallVector<BlockArgument> toConvert;
  for (BlockArgument arg : entry.getArguments()) {
    if (!isExclusiveViewBasePtr(arg))
      continue;
    toConvert.push_back(arg);
    newInputs[arg.getArgNumber()] = convertPtrToMemRef(arg.getType());
  }

  if (toConvert.empty())
    return success();

  // Changing the signature would break any tt.call that targets this function:
  // the call operands keep their pointer type and no longer match. Converting
  // them here is not a fix either -- a cast from the caller's pointer to a
  // memref is the direction nothing downstream resolves. Entry kernels have no
  // callers, and an inlinable callee is already gone by this point, so the
  // remaining case is a noinline helper that builds a view on its own pointer
  // parameter. Report that instead of emitting a module that fails to verify.
  if (!SymbolTable::symbolKnownUseEmpty(func, module))
    return func.emitError()
           << "cannot legalize view base pointer arguments of '"
           << func.getName()
           << "': the function is called, and its call sites would keep the "
              "original pointer type. Allow this helper to be inlined (drop "
              "`noinline`) or build the view in the caller";

  func.setFunctionType(FunctionType::get(func.getContext(), newInputs,
                                         func.getFunctionType().getResults()));

  OpBuilder builder(&entry, entry.begin());
  for (BlockArgument arg : toConvert) {
    Type origTy = arg.getType();
    arg.setType(newInputs[arg.getArgNumber()]);
    auto cast =
        builder.create<UnrealizedConversionCastOp>(func.getLoc(), origTy, arg);
    arg.replaceAllUsesExcept(cast.getResult(0), cast);
  }
  return success();
}

namespace {
struct CommonIRTvPtrLegalizePass
    : public mlir::triton::impl::CommonIRTvPtrLegalizeBase<
          CommonIRTvPtrLegalizePass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto result = module.walk([&](triton::FuncOp func) {
      return failed(legalizeViewBasePtrSignature(func, module))
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createCommonIRTvPtrLegalizePass() {
  return std::make_unique<CommonIRTvPtrLegalizePass>();
}

// =============================================================================
// Pass
// =============================================================================
namespace {
struct CommonIRToHIVMPass
    : public mlir::triton::impl::CommonIRToHIVMBase<CommonIRToHIVMPass> {
  void runOnOperation() override;
};
} // namespace

void CommonIRToHIVMPass::runOnOperation() {
  auto module = getOperation();

  // Use greedy rewrite to iteratively apply patterns to fixed point.
  // This avoids the type-conversion complexity of the dialect conversion
  // framework: tile.alloc → memref.alloc replaces !tile.buf with memref,
  // then tile.copy (now seeing memref operands) → hivm.copy, etc.

// apply pattern separately to ensure their relative order
// template lambda is a C++ 20 feature, so we'll have to use MACRO
#define APPLY_REWRITE_PATTERN(...)                                             \
  {                                                                            \
    RewritePatternSet patterns(&getContext());                                 \
    patterns.add<__VA_ARGS__>(&getContext());                                  \
    if (failed(applyPatternsAndFoldGreedily(module, std::move(patterns)))) {   \
      return signalPassFailure();                                              \
    }                                                                          \
  }

  APPLY_REWRITE_PATTERN(TileAllocToMemRef);
  APPLY_REWRITE_PATTERN(TileSubviewToMemrefSubview);
  APPLY_REWRITE_PATTERN(TileToTensorEliminate);
  APPLY_REWRITE_PATTERN(TileCopyToHIVM);
  APPLY_REWRITE_PATTERN(TileStoreTensorToHIVM);
  APPLY_REWRITE_PATTERN(TileLoadToHIVM);
  APPLY_REWRITE_PATTERN(TileStoreToHIVM);
  APPLY_REWRITE_PATTERN(TileSetFlagToHIVM);
  APPLY_REWRITE_PATTERN(TileWaitFlagToHIVM);
  APPLY_REWRITE_PATTERN(TilePipeBarrierToHIVM);
  APPLY_REWRITE_PATTERN(TileCubeWaitToHIVM);
  APPLY_REWRITE_PATTERN(TileGmOffsetToHIVM);

  // Step N: After all tile ops are lowered, convert !tile.buf types remaining
  // in tt.func signatures and tt.call ops (these arise when tile.alloc results
  // are passed across function boundaries).
  module.walk([](triton::FuncOp funcOp) {
    auto funcType = funcOp.getFunctionType();
    bool changed = false;

    // Convert input types
    SmallVector<Type> newInputs;
    for (auto ty : funcType.getInputs()) {
      if (auto bufTy = dyn_cast<tile::BufType>(ty)) {
        newInputs.push_back(convertBufToMemRef(bufTy));
        changed = true;
      } else {
        newInputs.push_back(ty);
      }
    }

    // Convert result types
    SmallVector<Type> newResults;
    for (auto ty : funcType.getResults()) {
      if (auto bufTy = dyn_cast<tile::BufType>(ty)) {
        newResults.push_back(convertBufToMemRef(bufTy));
        changed = true;
      } else {
        newResults.push_back(ty);
      }
    }

    if (!changed)
      return;

    // Update function type
    auto newFuncType =
        FunctionType::get(funcOp.getContext(), newInputs, newResults);
    funcOp.setFunctionType(newFuncType);

    // Update block argument types
    if (!funcOp.empty()) {
      Block &entry = funcOp.front();
      for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
        if (auto bufTy =
                dyn_cast<tile::BufType>(entry.getArgument(i).getType())) {
          entry.getArgument(i).setType(convertBufToMemRef(bufTy));
        }
      }
    }
  });

  // Update tt.call result types to match new function signatures.
  module.walk([](triton::CallOp callOp) {
    for (unsigned i = 0; i < callOp->getNumResults(); ++i) {
      if (auto bufTy =
              dyn_cast<tile::BufType>(callOp->getResult(i).getType())) {
        callOp->getResult(i).setType(convertBufToMemRef(bufTy));
      }
    }
  });

  APPLY_REWRITE_PATTERN(LowerPtrTensorCastToMemref);
  APPLY_REWRITE_PATTERN(LowerMemrefCastToTensor);
  APPLY_REWRITE_PATTERN(FoldRoundtripCast);

  // Finally, fold any residual A<->B unrealized cast chains.
  SmallVector<UnrealizedConversionCastOp> casts;
  module->walk([&](UnrealizedConversionCastOp c) { casts.push_back(c); });
  reconcileUnrealizedCasts(casts);

  APPLY_REWRITE_PATTERN(FoldInPlaceSelfCopyPattern);
  APPLY_REWRITE_PATTERN(LowerBuiltinND2NZ);
  APPLY_REWRITE_PATTERN(ForwardMmadL1OnL0C);
  APPLY_REWRITE_PATTERN(BindMmadToL0C, ReadFixpipeFromL0C);

  // Infer mix_mode when TritonToLinalg defaulted to "aiv" (e.g. kernels using
  // explicit CUBE scopes, CUBE custom ops, or L1/L0C allocations without
  // tt.dot).
  module.walk([](func::FuncOp funcOp) {
    auto mixMode = funcOp->getAttrOfType<StringAttr>("mix_mode");
    if (!mixMode || mixMode.getValue() != "aiv")
      return;
    bool hasCube = false;
    bool hasVector = false;
    funcOp.walk([&](Operation *op) {
      if (auto scopeOp = dyn_cast<scope::ScopeOp>(op)) {
        if (auto ct = scopeOp->getAttrOfType<hivm::TCoreTypeAttr>(
                "hivm.tcore_type")) {
          if (ct.getTcoretype() == hivm::TCoreType::CUBE)
            hasCube = true;
          else if (ct.getTcoretype() == hivm::TCoreType::VECTOR)
            hasVector = true;
        }
      } else if (auto customOp = dyn_cast<hivm::CustomOp>(op)) {
        if (auto ct = customOp->getAttrOfType<hivm::TCoreTypeAttr>(
                "hivm.tcore_type")) {
          if (ct.getTcoretype() == hivm::TCoreType::CUBE)
            hasCube = true;
          else if (ct.getTcoretype() == hivm::TCoreType::VECTOR)
            hasVector = true;
        }
      } else if (isa<hivm::ND2NZOp, hivm::MmadL1Op>(op)) {
        hasCube = true;
      } else if (auto allocOp = dyn_cast<memref::AllocOp>(op)) {
        if (auto space = dyn_cast_or_null<hivm::AddressSpaceAttr>(
                allocOp.getType().getMemorySpace())) {
          auto addrSpace = space.getAddressSpace();
          if (addrSpace == hivm::AddressSpace::L1 ||
              addrSpace == hivm::AddressSpace::L0A ||
              addrSpace == hivm::AddressSpace::L0B ||
              addrSpace == hivm::AddressSpace::L0C)
            hasCube = true;
          else if (addrSpace == hivm::AddressSpace::UB)
            hasVector = true;
        }
      } else if (isa<linalg::LinalgOp>(op) && !isa<linalg::MatmulOp>(op)) {
        if (!isInCubeScope(op))
          hasVector = true;
      }
    });
    if (hasCube) {
      funcOp->setAttr("mix_mode", StringAttr::get(funcOp.getContext(),
                                                  hasVector ? "mix" : "aic"));
    }
  });

  APPLY_REWRITE_PATTERN(FoldStagingCopyPattern);
}

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createCommonIRToHIVMPass() {
  return std::make_unique<CommonIRToHIVMPass>();
}
