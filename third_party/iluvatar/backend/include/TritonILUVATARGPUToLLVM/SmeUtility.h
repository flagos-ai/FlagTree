#ifndef TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_TRITONILUVATARGPUTOLLVM_SMEUTILITY_H_
#define TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_TRITONILUVATARGPUTOLLVM_SMEUTILITY_H_

#include "TritonILUVATARGPUToLLVM/TargetUtils.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

// Corex global->shared (SME on MR) and the shared-side fixups that go with it.
//
// Everything here stays in namespace mlir alongside the generic conversion
// helpers it is called from.
namespace mlir {

// Emit the Corex global->shared transfer for a full CTA tile, in the intrinsic
// family `corexGen` selects. Every generation moves the same geometry -- one
// intrinsic per hardware tile of 16 rows x 64 contiguous bytes, one tile per
// warp per CTA-level repetition -- and differs only in how a tile is addressed,
// so SmeUtility.cpp has one emitter per device (MR, QS) over shared offset
// arithmetic. QS has no implementation: its engine is driven by async_cp, which
// does not exist here yet, so that emitter reports instead of returning failure
// (see its definition for why declining would be unsafe).
//
// `gPtrs` is the whole pointer tensor, and each tile is addressed by its own
// element of it. SmeLoad.cpp shapes an SME load so that one warp tile is one
// hardware tile, which makes MakeRangeOpToLLVM.cpp put a warp-uniform tile
// origin in every register; addressing a tile therefore never goes through the
// row stride, and pointer arithmetic the stride cannot describe -- a gathered
// set of rows, say -- addresses correctly too. `stride` only reaches the
// hardware descriptor, which still needs it to walk within a tile.
//
// `validContiguousElems`, when set, is a compile-time prefix extent along the
// tile's contiguous dimension; tiles starting past it are skipped rather than
// transferred.
LogicalResult emitIluvatarSmeTileLoads(
    Location loc, MLIRContext *ctx, RankedTensorType tensorTy, Type elemTy,
    Value smemBase, ArrayRef<Value> gPtrs, Value stride, RewriterBase &rewriter,
    triton::gpu::CorexGeneration corexGen,
    std::optional<unsigned> validContiguousElems = {});

// Whether this is the physical rowxfb8 shared-to-register boundary of an SME
// dot operand. Non-SME int8 row shared layouts must not use the correction.
bool isIluvatarRowXfb8LocalLoad(Operation *op);

// The GF(2)-linear part of the int8 rowxfb8 physical shared layout.
// Deliberately not reachable through toLinearLayout(): rowxfb8 is only exact
// once adjustIluvatarRowXfb8Offset is applied to the offsets this produces.
LinearLayout
iluvatarRowXfb8ToLinearLayout(ArrayRef<int64_t> shape,
                              triton::gpu::SwizzledSharedEncodingAttr shared);

// Map an offset produced by the rowxfb8 linear surrogate to the address the
// hardware actually placed the element at. Belongs with whoever asked for the
// surrogate: applying one without the other reads the wrong bytes.
Value adjustIluvatarRowXfb8Offset(Location loc, RewriterBase &rewriter,
                                  Value smemOffset);

// Return a compile-time uniform predicate after looking through layout-only
// wrappers, or std::nullopt for a dynamic/non-uniform mask.
std::optional<bool> getIluvatarSmeConstantMask(Value mask);

// Recognize a compile-time prefix mask of the form broadcast(arange < C).
// The returned extent is relative to the load tile's contiguous dimension.
std::optional<unsigned> getIluvatarSmeConstantMaskExtent(Value mask);

// Patch the masked-off elements of an SME global-to-shared transfer in place.
// `llvmMask` and `llvmOther` use `srcTy`'s distributed layout. The helper maps
// them directly to `dstTy`'s physical shared offsets, avoiding a register-side
// blocked-to-dot conversion.
LogicalResult lowerIluvatarSmeMaskFixup(
    Location loc, RankedTensorType srcTy, Type llvmElemTy,
    triton::gpu::MemDescType dstTy, SharedMemoryObject smemObj, Value llvmMask,
    Value llvmOther, RewriterBase &rewriter, const TargetInfoBase &targetInfo);

} // namespace mlir

#endif // TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_TRITONILUVATARGPUTOLLVM_SMEUTILITY_H_
