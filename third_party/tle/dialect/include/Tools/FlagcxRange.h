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

#ifndef TLE_TOOLS_FLAGCX_RANGE_H
#define TLE_TOOLS_FLAGCX_RANGE_H

#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include <algorithm>
#include <cstdint>

namespace mlir::triton::flagcx {

// Maximum representable end of a transfer, expressed in whole elements.
// Unlike an individual TLE operand, the sum need not fit in signed i64.
inline uint64_t transferLimit(int64_t width) { return UINT64_MAX / width; }

// TLE offsets use nonnegative signed i64 elements. The C ABI uses size_t,
// except for the XPU bitcode entry point which takes a signed i64 byte offset.
inline int64_t elementLimit(int64_t width, bool signedOffset = false) {
  const uint64_t maxBytes = signedOffset ? INT64_MAX : UINT64_MAX;
  return std::min<uint64_t>(INT64_MAX, maxBytes / width);
}

inline LogicalResult verifyElementRange(Operation *op, Value value,
                                        StringRef name, int64_t width,
                                        bool signedOffset = false) {
  APInt n;
  if (matchPattern(value, m_ConstantInt(&n)) &&
      (n.isNegative() || n.ugt(elementLimit(width, signedOffset))))
    return op->emitOpError()
           << "constant " << name << " is outside the FlagCX byte range";
  return success();
}

inline LogicalResult verifyPointer(Operation *op, Value offset) {
  auto ptr = dyn_cast<PointerType>(op->getResult(0).getType());
  if (!ptr || ptr.getAddressSpace() != 1)
    return op->emitOpError(
        "device remote pointer must be a scalar global pointer");
  Type elem = ptr.getPointeeType();
  if (!elem.isIntOrFloat() || elem.getIntOrFloatBitWidth() % 8 != 0)
    return op->emitOpError(
        "device remote pointer requires a byte-addressable scalar");
  return verifyElementRange(op, offset, "offset",
                            elem.getIntOrFloatBitWidth() / 8);
}
} // namespace mlir::triton::flagcx

#endif
