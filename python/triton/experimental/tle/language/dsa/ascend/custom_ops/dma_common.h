// Copyright 2026- Xcoresigma Technology Co., Ltd

// Shared by the operators that move rows from GM into UB: the row gather and
// the paged FP8 dequantisation. Only the burst DMA itself is common to them --
// the index traversal above it differs (a flat row index against a page/slot
// map with run folding), so that stays in each operator.
#ifndef TLE_ASCEND_CUSTOM_OPS_DMA_COMMON_H
#define TLE_ASCEND_CUSTOM_OPS_DMA_COMMON_H

#include "Utils.h"

namespace {
// One GM -> UB copy of `burst_cnt` bursts of `burst_len` bytes. Each burst
// starts at a 32-byte boundary in UB, which is why a row that is not a whole
// number of 32-byte blocks cannot be copied as one burst.
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_gm_to_ub_burst(__gm__ T *gm_ptr, __ubuf__ T *ub_ptr, uint16_t burst_cnt,
                    uint32_t burst_len, uint32_t src_gap, uint32_t dst_gap) {
  // burst_len is a byte count either way; the intrinsic differs only in the
  // alignment it assumes, so a 1-byte element type needs the b8 form.
  if constexpr (sizeof(T) == 1) {
    copy_gm_to_ubuf_align_b8(ub_ptr, gm_ptr, 0, burst_cnt, burst_len, 0, 0,
                             src_gap, dst_gap);
  } else {
    copy_gm_to_ubuf_align_b16(ub_ptr, gm_ptr, 0, burst_cnt, burst_len, 0, 0,
                              src_gap, dst_gap);
  }
}
} // namespace

#endif // TLE_ASCEND_CUSTOM_OPS_DMA_COMMON_H
