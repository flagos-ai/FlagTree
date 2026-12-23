/*
 * Copyright (c) 2026 T-Head Semiconductor Co., Ltd. All rights reserved.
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
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
 * LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
 * OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
 * WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

// [FLAGTREE-PPU-AUTO-AIU] HGGCOptions.auto_aiu_shared (default off).
//
// Standard TLE fills a shared tile with
//
//   buf = tle.gpu.alloc(shape, dtype, scope = tle.gpu.smem)
//   tle.gpu.copy(global_ptr_tile, buf, shape, is_async = True)
//   b = buf.load()
//
// which lowers to `ttg.local_alloc` + `ttg.async_copy_global_to_local` +
// `ttg.local_load`.  This pass rewrites *only* that trio, and only when the
// module asked for it, into the tile the AIU path uses: the allocation is
// retagged with PPUAIUSharedEncodingAttr (AIULayout.cpp) and the copy becomes
// `ppu_gpu.async_aiu_copy_global_to_local`, the `vmem.aiu` bulk transfer.  The
// dot operands it feeds are then read by the existing
// SharedToDotOperandPPUAIUV1 / PPUMMAv1 lowering, which is what lets
// HGGCOptions.dot_k_chunk (SplitDotKChunk) and HGGCOptions.dot_b_inline
// (InlineDotOp) apply.
//
// Every check below is a "leave it alone" test: a copy that fails any of them
// keeps its ordinary lowering, so opting in can never corrupt a kernel the AIU
// cannot serve.

#include "Dialect/TritonPPUGPU/IR/AIULayout.h"
#include "Dialect/TritonPPUGPU/IR/Dialect.h"
#include "TritonPPUGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"

namespace mlir {
namespace triton {
namespace gpu {
namespace {

//===----------------------------------------------------------------------===//
// Readers for the canonical pointer tile the TLE frontend emits for
//     base + rows[:, None] * stride + (cols + off)[None, :]
// None of them builds IR, so they are safe to call while only inspecting.
//===----------------------------------------------------------------------===//

// `coalesce_async_copy` re-distributes the pointer tensor before the copy;
// the layout cast does not change any address, so it is transparent here.
Value stripConverts(Value v) {
  while (auto cvt = v.getDefiningOp<ConvertLayoutOp>())
    v = cvt.getSrc();
  return v;
}

bool constInt(Value v, int64_t &out) {
  v = stripConverts(v);
  auto c = v.getDefiningOp<arith::ConstantOp>();
  if (!c)
    return false;
  if (auto ia = dyn_cast<IntegerAttr>(c.getValue())) {
    out = ia.getInt();
    return true;
  }
  if (auto dea = dyn_cast<DenseIntElementsAttr>(c.getValue())) {
    std::optional<int64_t> first;
    for (auto e : dea.getValues<IntegerAttr>()) {
      int64_t val = e.getInt();
      if (!first)
        first = val;
      else if (*first != val)
        return false;
    }
    if (!first)
      return false;
    out = *first;
    return true;
  }
  return false;
}

// The row iota `expand_dims(make_range{0, rows}, axis = 1)`.
bool isRowIota(Value v, int64_t rows) {
  v = stripConverts(v);
  auto ed = v.getDefiningOp<triton::ExpandDimsOp>();
  if (!ed || ed.getAxis() != 1)
    return false;
  auto rng = stripConverts(ed.getSrc()).getDefiningOp<triton::MakeRangeOp>();
  return rng && rng.getStart() == 0 && static_cast<int64_t>(rng.getEnd()) == rows;
}

// A value that does not vary over the tile: either an SSA scalar or a constant
// that has to be materialised later.
struct Uniform {
  Value val;
  std::optional<int64_t> konst;
};

bool matchUniform(Value v, Uniform &out) {
  v = stripConverts(v);
  if (auto splat = v.getDefiningOp<triton::SplatOp>()) {
    Value src = stripConverts(splat.getSrc());
    int64_t k = 0;
    if (isa<IntegerType>(src.getType())) {
      out.val = src;
      return true;
    }
    if (constInt(src, k)) {
      out.konst = k;
      return true;
    }
    return false;
  }
  int64_t k = 0;
  if (constInt(v, k)) {
    out.konst = k;
    return true;
  }
  return false;
}

// I[i] == i * stride + off  on a tensor<rows x 1 x i32>.
struct RowAffine {
  Uniform stride;
  int64_t off = 0;
};

bool matchRowAffine(Value v, int64_t rows, RowAffine &out) {
  v = stripConverts(v);
  if (auto add = v.getDefiningOp<arith::AddIOp>()) {
    RowAffine inner;
    int64_t k = 0;
    if (matchRowAffine(add.getLhs(), rows, inner) && constInt(add.getRhs(), k)) {
      out = inner;
      out.off += k;
      return true;
    }
    if (constInt(add.getLhs(), k) && matchRowAffine(add.getRhs(), rows, inner)) {
      out = inner;
      out.off += k;
      return true;
    }
    return false;
  }
  if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
    if (isRowIota(mul.getLhs(), rows))
      return matchUniform(mul.getRhs(), out.stride);
    if (isRowIota(mul.getRhs(), rows))
      return matchUniform(mul.getLhs(), out.stride);
    return false;
  }
  if (isRowIota(v, rows)) {
    out.stride.konst = 1;
    out.off = 0;
    return true;
  }
  return false;
}

// The column iota `make_range{0, cols}` possibly shifted by a constant.
bool matchColOffset1D(Value v, int64_t cols, int64_t &off) {
  v = stripConverts(v);
  if (auto rng = v.getDefiningOp<triton::MakeRangeOp>()) {
    if (rng.getStart() != 0 || static_cast<int64_t>(rng.getEnd()) != cols)
      return false;
    off = 0;
    return true;
  }
  if (auto add = v.getDefiningOp<arith::AddIOp>()) {
    int64_t a = 0, k = 0;
    if (matchColOffset1D(add.getLhs(), cols, a) && constInt(add.getRhs(), k)) {
      off = a + k;
      return true;
    }
    if (constInt(add.getLhs(), k) && matchColOffset1D(add.getRhs(), cols, a)) {
      off = a + k;
      return true;
    }
    return false;
  }
  return false;
}

// J[i, j] == j + colOff on a tensor<rows x cols x i32>, independent of i.
bool matchColOffset(Value v, int64_t cols, int64_t &off) {
  v = stripConverts(v);
  if (auto bc = v.getDefiningOp<triton::BroadcastOp>()) {
    Value src = stripConverts(bc.getSrc());
    if (auto ed = src.getDefiningOp<triton::ExpandDimsOp>()) {
      if (ed.getAxis() != 0)
        return false;
      src = stripConverts(ed.getSrc());
    }
    return matchColOffset1D(src, cols, off);
  }
  return false;
}

struct TileSource {
  Value base;   // scalar global pointer, address space 1
  Uniform rowStride;
  int64_t rowOff = 0;
  int64_t colOff = 0;
};

// The row half of the tile: broadcast(addptr(splat(base), i * stride + off)).
bool matchRowPtrTensor(Value p, int64_t rows, TileSource &out) {
  p = stripConverts(p);
  auto bc = p.getDefiningOp<triton::BroadcastOp>();
  if (!bc)
    return false;
  auto addptr = stripConverts(bc.getSrc()).getDefiningOp<triton::AddPtrOp>();
  if (!addptr)
    return false;
  auto splat = stripConverts(addptr.getPtr()).getDefiningOp<triton::SplatOp>();
  if (!splat)
    return false;
  auto ptrTy = dyn_cast<triton::PointerType>(splat.getSrc().getType());
  if (!ptrTy || ptrTy.getAddressSpace() != 1)
    return false;
  RowAffine row;
  if (!matchRowAffine(addptr.getOffset(), rows, row))
    return false;
  out.base = splat.getSrc();
  out.rowStride = row.stride;
  out.rowOff = row.off;
  return true;
}

// The whole tile: p[i, j] = base + i * stride + (j + colOff).
bool matchTileSource(Value p, ArrayRef<int64_t> tileShape, TileSource &out) {
  if (tileShape.size() != 2)
    return false;
  p = stripConverts(p);
  auto ptrTy = dyn_cast<RankedTensorType>(p.getType());
  if (!ptrTy || ptrTy.getRank() != 2)
    return false;
  auto pointee = dyn_cast<triton::PointerType>(ptrTy.getElementType());
  if (!pointee || pointee.getAddressSpace() != 1)
    return false;
  if (ptrTy.getShape()[0] != tileShape[0] ||
      ptrTy.getShape()[1] != tileShape[1])
    return false;

  auto add = p.getDefiningOp<triton::AddPtrOp>();
  if (!add)
    return false;
  if (!matchRowPtrTensor(add.getPtr(), tileShape[0], out))
    return false;
  return matchColOffset(add.getOffset(), tileShape[1], out.colOff);
}

//===----------------------------------------------------------------------===//
// Legality of the copy itself.
//===----------------------------------------------------------------------===//

// The AIU bulk copy moves .b8/.b16/.b32 payloads and the PPU dot path consumes
// bf16 / f16 / fp8, i.e. 8- and 16-bit floats.  Integers and 32-bit floats are
// deliberately not promoted.
bool isAIUSharedElementType(Type elemTy) {
  if (isa<Float8E4M3FNType, Float8E5M2Type, Float8E4M3FNUZType,
          Float8E5M2FNUZType, Float8E4M3B11FNUZType>(elemTy))
    return true;
  if (!elemTy.isIntOrFloat() || isa<IntegerType>(elemTy))
    return false;
  unsigned bitWidth = elemTy.getIntOrFloatBitWidth();
  return bitWidth == 8 || bitWidth == 16;
}

bool isPowerOfTwoDim(int64_t dim) { return dim > 0 && (dim & (dim - 1)) == 0; }

// Rank-2 power-of-two tile: both the AIU descriptor and the #ppu_aiu_shared
// layout (AIULayout.cpp) are defined only for that shape family.
bool hasLegalTileShape(MemDescType ty) {
  if (ty.getRank() != 2)
    return false;
  return llvm::all_of(ty.getShape(), isPowerOfTwoDim);
}

// No predicate, no fill value, no volatile read, no cache/eviction override:
// the AIU descriptor has none of them.
bool hasPlainCopySemantics(AsyncCopyGlobalToLocalOp op) {
  if (op.getMask() || op.getOther())
    return false;
  if (op.getIsVolatile())
    return false;
  if (op.getCache() != triton::CacheModifier::NONE)
    return false;
  if (op.getEvict() != triton::EvictionPolicy::NORMAL)
    return false;
  return true;
}

// The buffer must be a plain `tle.gpu.alloc(..., scope = smem)` that only the
// copies, the `buf.load()` and the transpose view the dot fuses into it touch:
// retagging anything else would silently change what it sees.
bool hasOnlyCopyLoadOrTransUsers(Value alloc) {
  if (!alloc.getDefiningOp<LocalAllocOp>())
    return false;
  for (Operation *user : alloc.getUsers()) {
    if (isa<AsyncCopyGlobalToLocalOp, LocalLoadOp, MemDescTransOp>(user))
      continue;
    return false;
  }
  return true;
}

} // namespace
} // namespace gpu
} // namespace triton

#define GEN_PASS_DEF_TRITONPPUAUTOAIUSHAREDPASS
#include "TritonPPUGPUTransforms/Passes.h.inc"

class TritonPPUAutoAIUSharedPass
    : public impl::TritonPPUAutoAIUSharedPassBase<
          TritonPPUAutoAIUSharedPass> {
public:
  using impl::TritonPPUAutoAIUSharedPassBase<
      TritonPPUAutoAIUSharedPass>::TritonPPUAutoAIUSharedPassBase;

  void runOnOperation() override {
    ModuleOp m = getOperation();
    // The whole pass is gated on the default-off HGGCOptions switch: without
    // `ppu.auto_aiu_shared = true` on the module not a single op is touched.
    auto gate = m->getAttrOfType<BoolAttr>("ppu.auto_aiu_shared");
    if (!gate || !gate.getValue())
      return;

    SmallVector<triton::gpu::AsyncCopyGlobalToLocalOp> toPromote;
    m.walk([&](triton::gpu::AsyncCopyGlobalToLocalOp op) {
      if (isPromotable(op))
        toPromote.push_back(op);
    });

    for (triton::gpu::AsyncCopyGlobalToLocalOp op : toPromote)
      promote(op);
  }

private:
  static bool isPromotable(triton::gpu::AsyncCopyGlobalToLocalOp op) {
    auto memTy = dyn_cast<triton::gpu::MemDescType>(op.getResult().getType());
    if (!memTy)
      return false;
    if (!mlir::triton::gpu::hasLegalTileShape(memTy))
      return false;
    if (!mlir::triton::gpu::isAIUSharedElementType(memTy.getElementType()))
      return false;
    if (!mlir::triton::gpu::hasPlainCopySemantics(op))
      return false;
    auto alloc = op.getResult().getDefiningOp<triton::gpu::LocalAllocOp>();
    if (!alloc || alloc.getSrc())
      return false;
    if (!mlir::triton::gpu::hasOnlyCopyLoadOrTransUsers(op.getResult()))
      return false;
    // Every copy filling this buffer has to be convertible, otherwise the
    // retagged buffer would still be written by an ordinary copy.
    for (Operation *user : op.getResult().getUsers()) {
      auto other = dyn_cast<triton::gpu::AsyncCopyGlobalToLocalOp>(user);
      if (!other)
        continue;
      if (!mlir::triton::gpu::hasPlainCopySemantics(other))
        return false;
      mlir::triton::gpu::TileSource probe;
      if (!mlir::triton::gpu::matchTileSource(other.getSrc(), memTy.getShape(),
                                              probe))
        return false;
    }
    return true;
  }

  static void promote(triton::gpu::AsyncCopyGlobalToLocalOp op) {
    MLIRContext *ctx = op.getContext();
    Location loc = op.getLoc();
    auto memTy = cast<triton::gpu::MemDescType>(op.getResult().getType());

    OpBuilder b(op);
    mlir::triton::gpu::TileSource src;
    if (!mlir::triton::gpu::matchTileSource(op.getSrc(), memTy.getShape(), src))
      return;

    Type i32 = IntegerType::get(ctx, 32);
    Type i64 = IntegerType::get(ctx, 64);
    auto constant = [&](Type ty, int64_t value) -> Value {
      return b.create<arith::ConstantOp>(loc, IntegerAttr::get(ty, value));
    };

    Value stride;
    if (src.rowStride.val) {
      stride = src.rowStride.val;
      if (stride.getType().getIntOrFloatBitWidth() < 64)
        stride = b.create<arith::ExtSIOp>(loc, i64, stride);
    } else {
      stride = constant(i64, *src.rowStride.konst);
    }

    // The transpose views the dot fused over this buffer were built from the
    // old encoding; collect them so they can be rebuilt against the AIU one.
    SmallVector<triton::gpu::MemDescTransOp> transViews;
    for (Operation *user : op.getResult().getUsers())
      if (auto view = dyn_cast<triton::gpu::MemDescTransOp>(user))
        transViews.push_back(view);

    // Same choice AIULowering makes: v1 on compute capability 80, else v2.
    auto mod = op->getParentOfType<ModuleOp>();
    unsigned version = (getPPUComputeCapability(mod) == 80) ? 1u : 2u;
    int numWarps = triton::gpu::lookupNumWarps(op);
    // Row-major: the column axis of the source tile is the contiguous one,
    // which is exactly what matchTileSource verified (column stride 1).
    SmallVector<int32_t> order{1, 0};
    Attribute encoding = mlir::triton::ppu::createAIUSharedLayout(
        ctx, memTy.getShape(), memTy.getElementType(), numWarps, order, version);
    auto newTy = triton::gpu::MemDescType::get(
        memTy.getShape(), memTy.getElementType(), encoding,
        memTy.getMemorySpace(), memTy.getMutableMemory(), memTy.getAllocShape());
    // Retag the allocation in place: its remaining users (the copy being
    // replaced and every buf.load()) pick the new encoding up.
    op.getResult().setType(newTy);

    // Rebuild the transpose views so their inferred type follows the new
    // encoding (inferTransOpEncoding derives the transposed AIU view).
    for (triton::gpu::MemDescTransOp view : transViews) {
      OpBuilder vb(view);
      auto newView = triton::gpu::MemDescTransOp::create(
          vb, view.getLoc(), op.getResult(), view.getOrder());
      view.getResult().replaceAllUsesWith(newView.getResult());
      view->erase();
    }

    Value coordRow = constant(i32, src.rowOff);
    Value coordCol = constant(i32, src.colOff);
    Value shapeRow = constant(i64, memTy.getShape()[0]);
    // The descriptor's `shape` describes the *source* tensor, like the operands
    // of `tt.make_tensor_ptr`; the destination tile extent already lives in the
    // memdesc type.  A matched pointer tile `base + i * stride + (j + colOff)`
    // is a window into a row-major tensor whose rows are `stride` elements
    // apart, so the source row length is the row stride.  Reporting the
    // destination tile width instead made `getAIURowLayout` compare the row
    // stride with a constant tile width, which classifies every promoted copy
    // with a run-time stride as `AIURowLayout::Runtime`: the lowering then also
    // emits a per-thread fallback copy next to the bulk transfer, and those
    // extra live values in the loop body overflow the register file (a 60B
    // private stack spill on flash_mla, +358 ISA instructions).
    Value shapeCol = stride;
    Value strideCol = constant(i64, 1);

    auto aiuCopy = triton::ppu_gpu::AsyncAIUCopyGlobalToLocalOp::create(
        b, loc, src.base, ValueRange{coordRow, coordCol},
        ValueRange{shapeRow, shapeCol}, ValueRange{stride, strideCol},
        DenseI32ArrayAttr::get(ctx, {}), op.getResult());
    op->getResult(0).replaceAllUsesWith(aiuCopy->getResult(0));
    op->erase();
  }
};

} // namespace mlir
