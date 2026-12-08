/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */
#include "Utils.h"

// CANN 9.1 dav_c220/kernel_operator_mm_impl.h:
// MmadCal(c, a, b, MmadParams).
// Field order matches AscendC::MmadParams in kernel_struct_mm.h.
template <typename DstT, typename InT, int Rank>
__aicore__ __attribute__((always_inline)) void
mmad_impl(uint32_t fm, uint32_t filter, uint16_t m, uint16_t n, uint16_t k,
          bool isBias, int32_t fmOffset, bool enSsparse, bool enWinogradA,
          bool enWinogradB, uint8_t unitFlag, bool kDirectionAlign,
          bool cmatrixSource, bool cmatrixInitVal,
          memref_t<__cc__ DstT, Rank> *dst) {
  if (fmOffset != 0 || enSsparse || enWinogradA || enWinogradB) {
    return;
  }
  bool initVal = cmatrixInitVal && (!isBias);
  __cc__ DstT *c = dst->aligned + dst->offset;
  __ca__ InT *a = reinterpret_cast<__ca__ InT *>(static_cast<uint64_t>(fm));
  __cb__ InT *b = reinterpret_cast<__cb__ InT *>(static_cast<uint64_t>(filter));
  mad(c, a, b, m, k, n, unitFlag, kDirectionAlign, cmatrixSource, initVal);
}

#define DEFINE_MMAD_OP(SUFFIX, DST_T, IN_T, RANK)                              \
  extern "C" __aicore__ __attribute__((always_inline)) void                    \
      _mlir_ciface_custom_mmad_##SUFFIX##_r##RANK(                             \
          uint32_t fm, uint32_t filter, uint16_t m, uint16_t n, uint16_t k,    \
          bool isBias, int32_t fmOffset, bool enSsparse, bool enWinogradA,     \
          bool enWinogradB, uint8_t unitFlag, bool kDirectionAlign,            \
          bool cmatrixSource, bool cmatrixInitVal,                             \
          memref_t<__cc__ DST_T, RANK> *dst) {                                 \
    mmad_impl<DST_T, IN_T, RANK>(fm, filter, m, n, k, isBias, fmOffset,        \
                                 enSsparse, enWinogradA, enWinogradB,          \
                                 unitFlag, kDirectionAlign, cmatrixSource,     \
                                 cmatrixInitVal, dst);                         \
  }

#define DEFINE_MMAD_ALL_RANKS(SUFFIX, DST_T, IN_T)                             \
  DEFINE_MMAD_OP(SUFFIX, DST_T, IN_T, 1)                                       \
  DEFINE_MMAD_OP(SUFFIX, DST_T, IN_T, 2)                                       \
  DEFINE_MMAD_OP(SUFFIX, DST_T, IN_T, 3)

DEFINE_MMAD_ALL_RANKS(s8, int32_t, int8_t)
DEFINE_MMAD_ALL_RANKS(f16, float, half)
DEFINE_MMAD_ALL_RANKS(bf16, float, bfloat16_t)
DEFINE_MMAD_ALL_RANKS(f32, float, float)

#undef DEFINE_MMAD_ALL_RANKS
#undef DEFINE_MMAD_OP
