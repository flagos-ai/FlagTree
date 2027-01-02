/*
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

#ifndef TLE_TOOLS_FLAGCX_MEMORY_ORDER_H
#define TLE_TOOLS_FLAGCX_MEMORY_ORDER_H

#include "llvm/Support/ErrorHandling.h"
#include <cstdint>

namespace mlir::triton {

// Shared TLE, Iluvatar and XPU encode the same four orders in their IR.
// FlagCX reserves 0 for Weak. Translate only at the device call boundary.
constexpr int32_t toFlagcxMemoryOrder(int32_t order) {
  switch (order) {
  case 0: // Relaxed
    return 1;
  case 1: // Acquire
    return 2;
  case 2: // Release
    return 3;
  case 3: // AcqRel
    return 4;
  default:
    llvm_unreachable("invalid TLE memory order");
  }
}

} // namespace mlir::triton

#endif // TLE_TOOLS_FLAGCX_MEMORY_ORDER_H
