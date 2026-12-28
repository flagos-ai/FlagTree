#ifndef TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_TRITONILUVATARGPUTRANSFORMS_COREXSMETILE_H_
#define TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_TRITONILUVATARGPUTRANSFORMS_COREXSMETILE_H_

#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

// What a Corex global->shared (SME) transfer requires of the tensors feeding
// it. Both the backend's own SmeLoad pass and the TLE passes that fuse a
// tle.gpu.copy into an async copy have to agree on these, so they live here
// rather than in either pass.
namespace mlir::triton::gpu {

struct SmeTileDistribution {
  SmallVector<unsigned> sizePerThread, threadsPerWarp, warpsPerCTA;
};

// Distribute a tensor so that one warp tile is one hardware tile, which is what
// emitIluvatarSmeTileLoads assumes when it reads a tile origin out of the
// pointer tensor. Warps left over after covering the tile grid go along the
// strided dimension.
SmeTileDistribution getSmeTileDistribution(MLIRContext *ctx, Type eltTy,
                                           ArrayRef<int64_t> shape,
                                           ArrayRef<unsigned> order,
                                           unsigned numWarps, unsigned numCTAs,
                                           unsigned loadType);

// The blocked encoding for that distribution. A pointer tensor whose
// warpsPerCTA disagrees with its smeWarpsPerCTA pairs each warp with another
// warp's tile origin, so SME pointers must carry this encoding.
BlockedEncodingAttr getSmeTileEncoding(MLIRContext *ctx, Type eltTy,
                                       ArrayRef<int64_t> shape,
                                       ArrayRef<unsigned> order,
                                       unsigned numWarps, unsigned numCTAs,
                                       unsigned loadType);

// The same encoding, but null unless the warp tiles tile `shape` exactly. One
// transfer moves 16 rows x 64 bytes, so a shape the grid covers only partly
// would leave the rest of the tile unwritten rather than fail.
BlockedEncodingAttr getSmeTransferEncoding(MLIRContext *ctx, Type eltTy,
                                           ArrayRef<int64_t> shape,
                                           ArrayRef<unsigned> order,
                                           unsigned numWarps, unsigned numCTAs,
                                           unsigned loadType);

// The row stride an SME transfer from `ptr` should walk, or 0 when the pointer
// is not eligible. Eligibility is read off the alignment lattice exactly as
// AccelerateMatmul's getCorexAttr reads it: `tt.corex_stride` declares the
// stride on the base pointer, and a pointer the caller did not declare keeps an
// unknown flag, which is what denies SME. The launch-time `use_sme` is only a
// global switch; this is the per-pointer decision.
unsigned getSmeRowStride(Value ptr, ModuleAxisInfoAnalysis &axisInfoAnalysis,
                         ArrayRef<unsigned> order, unsigned elemBitWidth);

} // namespace mlir::triton::gpu

#endif // TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_TRITONILUVATARGPUTRANSFORMS_COREXSMETILE_H_
