// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_SUPPORT_COMPILERLIMITS_H
#define EVAS_SUPPORT_COMPILERLIMITS_H

#include <cstdint>

namespace mlir::triton::evas::limits {

// A bound on each exported address tensor, controlling host analysis work.
// Exceeding it disables local-window analysis and retains the shared ABI.
// This is a software policy, not a DDR/SRAM or instruction capacity.
inline constexpr int64_t kMaxAddressTensorElements = 65536;

// SDK i32 cumsum accumulates through fp32. Each 8-bit chunk and its incoming
// carry must fit in fp32's 24 significant bits. This bound keeps all four
// chunk scans exact, including the worst-case carry; it is not a tuning knob.
inline constexpr unsigned kI32CumsumChunkBits = 8;
inline constexpr int64_t kMaxExactI32CumsumElements =
    int64_t{1} << (24 - kI32CumsumChunkBits);

} // namespace mlir::triton::evas::limits

#endif // EVAS_SUPPORT_COMPILERLIMITS_H
