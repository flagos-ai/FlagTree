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

#include "TritonILUVATARGPUTransforms/CorexSmeTile.h"
#include "Dialect/TritonILUVATARGPU/IR/CorexConstants.h"

namespace mlir::triton::gpu {

SmeTileDistribution getSmeTileDistribution(MLIRContext *ctx, Type eltTy,
                                           ArrayRef<int64_t> shape,
                                           ArrayRef<unsigned> order,
                                           unsigned numWarps, unsigned numCTAs,
                                           unsigned loadType) {
  unsigned contigDim = order[0], stridedDim = order[1];
  unsigned contigElems = kSmeTileContigBits / eltTy.getIntOrFloatBitWidth();

  SmeTileDistribution dist;
  dist.sizePerThread.assign(2, 1);
  dist.threadsPerWarp.assign(2, 1);
  dist.threadsPerWarp[contigDim] = kSmeThreadsPerWarpContig;
  dist.threadsPerWarp[stridedDim] = kSmeThreadsPerWarpStrided;
  dist.sizePerThread[contigDim] = contigElems / kSmeThreadsPerWarpContig;

  auto probe = BlockedEncodingAttr::get(
      ctx, /*smeMask=*/false, numWarps, eltTy, shape, order, dist.sizePerThread,
      dist.threadsPerWarp,
      /*warpsPerCTA=*/SmallVector<unsigned>(2, 1), numCTAs, loadType);
  dist.warpsPerCTA = llvm::to_vector(probe.getSmeWarpsPerCTA());
  dist.warpsPerCTA[stridedDim] *=
      numWarps / (dist.warpsPerCTA[0] * dist.warpsPerCTA[1]);
  return dist;
}

BlockedEncodingAttr getSmeTileEncoding(MLIRContext *ctx, Type eltTy,
                                       ArrayRef<int64_t> shape,
                                       ArrayRef<unsigned> order,
                                       unsigned numWarps, unsigned numCTAs,
                                       unsigned loadType) {
  auto dist = getSmeTileDistribution(ctx, eltTy, shape, order, numWarps,
                                     numCTAs, loadType);
  return BlockedEncodingAttr::get(
      ctx, /*smeMask=*/false, numWarps, eltTy, shape, order, dist.sizePerThread,
      dist.threadsPerWarp, dist.warpsPerCTA, numCTAs, loadType);
}

BlockedEncodingAttr getSmeTransferEncoding(MLIRContext *ctx, Type eltTy,
                                           ArrayRef<int64_t> shape,
                                           ArrayRef<unsigned> order,
                                           unsigned numWarps, unsigned numCTAs,
                                           unsigned loadType) {
  auto enc =
      getSmeTileEncoding(ctx, eltTy, shape, order, numWarps, numCTAs, loadType);
  ArrayRef<unsigned> smeWarpsPerCTA = enc.getSmeWarpsPerCTA();
  if (smeWarpsPerCTA.size() != 2)
    return {};

  SmallVector<unsigned, 2> tile(2, kSmeTileRows);
  tile[order[0]] = kSmeTileContigBits / eltTy.getIntOrFloatBitWidth();
  for (unsigned dim = 0; dim < 2; ++dim) {
    unsigned covered = smeWarpsPerCTA[dim] * tile[dim];
    if (covered == 0 || shape[dim] % covered != 0)
      return {};
  }
  return enc;
}

unsigned getSmeRowStride(Value ptr, ModuleAxisInfoAnalysis &axisInfoAnalysis,
                         ArrayRef<unsigned> order, unsigned elemBitWidth) {
  if (order.size() < 2 || elemBitWidth == 0)
    return 0;
  AxisInfo *axisInfo = axisInfoAnalysis.getAxisInfo(ptr);
  if (!axisInfo || axisInfo->getRank() < 2)
    return 0;

  unsigned smeElems = kSmeTileContigBits / elemBitWidth;
  int64_t contigFlag = axisInfo->getCorexFlag(order[0]);
  int64_t stridedFlag = axisInfo->getCorexFlag(order[1]);
  int64_t stride = axisInfo->getStride();
  if (contigFlag == AxisInfo::kUnknownCorexFlag || contigFlag == 0 ||
      contigFlag % smeElems != 0)
    return 0;
  // The engine steps whole 64-byte rows, so a stride that is not a multiple of
  // one is not expressible; transferring anyway scrambles every tile.
  if (stridedFlag != stride || stride <= 0 || stride % smeElems != 0)
    return 0;
  return static_cast<unsigned>(stride);
}

} // namespace mlir::triton::gpu
