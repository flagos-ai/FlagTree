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
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "Dialect/TritonPPUGPU/IR/AIULayout.h"
#include "TritonPPUGPUToLLVM/AIUUtility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"

namespace mlir {
namespace triton {
namespace ppu {

Attribute createAIUSharedLayout(MLIRContext *ctx, ArrayRef<int64_t> shape,
                                Type elementType, unsigned numWarps,
                                ArrayRef<int32_t> order, unsigned version) {
  unsigned rank = shape.size();
  if (rank != 2)
    llvm::report_fatal_error("AIU shared layout requires rank-2 shape");
  if (order.size() != rank ||
      !((order[0] == 1 && order[1] == 0) || (order[0] == 0 && order[1] == 1)))
    llvm::report_fatal_error(
        "AIU shared layout requires order (1, 0) or (0, 1)");
  for (int64_t dim : shape) {
    if (dim <= 0 || !llvm::isPowerOf2_64(static_cast<uint64_t>(dim)))
      llvm::report_fatal_error(
          "AIU shared layout shape dimensions must be positive powers of two");
  }
  if (numWarps == 0 || !llvm::isPowerOf2_32(numWarps))
    llvm::report_fatal_error(
        "AIU shared layout numWarps must be a positive power of two");
  if (version != 1 && version != 2)
    llvm::report_fatal_error("AIU shared layout version must be 1 or 2");

  unsigned elemBytes = elementType.getIntOrFloatBitWidth() / 8;
  if (elemBytes != 1 && elemBytes != 2 && elemBytes != 4)
    llvm::report_fatal_error(
        "AIU shared layout supports only 1, 2, or 4-byte elements");

  // The AIU load strategy is expressed in the tile's (W, C) terms: the
  // fastest-varying dimension first.  Mirror AIULowering.cpp, which picks them
  // from the result type using the requested order.
  unsigned tileC = shape[rank - 1];
  unsigned tileW = shape[rank - 2];
  SmallVector<unsigned> ord(order.begin(), order.end());
  if (static_cast<unsigned>(order[rank - 1]) != 0) {
    tileC = shape[rank - 2];
    tileW = shape[rank - 1];
  }

  auto strategy = mlir::LLVM::PPU::AIULoadStrategy(numWarps, tileW, tileC,
                                                   elemBytes, version);
  auto cta = triton::gpu::CTAEncodingAttr::getDefault(ctx, rank);
  return triton::gpu::PPUAIUSharedEncodingAttr::get(ctx, version, strategy, ord,
                                                    cta);
}

} // namespace ppu
} // namespace triton
} // namespace mlir
