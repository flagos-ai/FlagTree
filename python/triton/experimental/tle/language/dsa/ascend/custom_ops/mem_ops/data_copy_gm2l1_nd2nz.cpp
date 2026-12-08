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

// CANN 9.1 dav_c220/kernel_operator_data_copy_impl.h:
// DataCopyGM2L1ND2NZImplBase(dst, src, Nd2NzParams).
// Field order matches AscendC::Nd2NzParams in kernel_struct_data_copy.h.
template <typename T, int Rank>
__aicore__ __attribute__((always_inline)) void
data_copy_gm2l1_nd2nz_impl(uint64_t src, uint16_t ndNum, uint16_t nValue,
                           uint16_t dValue, uint16_t srcNdMatrixStride,
                           uint16_t srcDValue, uint16_t dstNzC0Stride,
                           uint16_t dstNzNStride, uint16_t dstNzMatrixStride,
                           memref_t<__cbuf__ T, Rank> *dst) {
  __cbuf__ T *dstPtr = dst->aligned + dst->offset;
  __gm__ T *srcPtr = reinterpret_cast<__gm__ T *>(src);
  if constexpr (sizeof(T) == 1) {
    copy_gm_to_cbuf_multi_nd2nz_b8(dstPtr, srcPtr, 0, ndNum, nValue, dValue,
                                   srcNdMatrixStride, srcDValue, dstNzC0Stride,
                                   dstNzNStride, dstNzMatrixStride);
  } else if constexpr (sizeof(T) == 2) {
    copy_gm_to_cbuf_multi_nd2nz_b16(dstPtr, srcPtr, 0, ndNum, nValue, dValue,
                                    srcNdMatrixStride, srcDValue, dstNzC0Stride,
                                    dstNzNStride, dstNzMatrixStride);
  } else if constexpr (sizeof(T) == 4) {
    copy_gm_to_cbuf_multi_nd2nz_b32s(
        dstPtr, srcPtr, 0, ndNum, nValue, dValue, srcNdMatrixStride, srcDValue,
        dstNzC0Stride, dstNzNStride, dstNzMatrixStride);
  }
}

#define DEFINE_ND2NZ_OP(SUFFIX, CTYPE, RANK)                                   \
  extern "C" __aicore__ __attribute__((always_inline)) void                    \
      _mlir_ciface_custom_data_copy_gm2l1_nd2nz_##SUFFIX##_r##RANK(            \
          uint64_t src, uint16_t ndNum, uint16_t nValue, uint16_t dValue,      \
          uint16_t srcNdMatrixStride, uint16_t srcDValue,                      \
          uint16_t dstNzC0Stride, uint16_t dstNzNStride,                       \
          uint16_t dstNzMatrixStride, memref_t<__cbuf__ CTYPE, RANK> *dst) {   \
    data_copy_gm2l1_nd2nz_impl<CTYPE, RANK>(                                   \
        src, ndNum, nValue, dValue, srcNdMatrixStride, srcDValue,              \
        dstNzC0Stride, dstNzNStride, dstNzMatrixStride, dst);                  \
  }

#define DEFINE_ND2NZ_ALL_RANKS(SUFFIX, CTYPE)                                  \
  DEFINE_ND2NZ_OP(SUFFIX, CTYPE, 1)                                            \
  DEFINE_ND2NZ_OP(SUFFIX, CTYPE, 2)                                            \
  DEFINE_ND2NZ_OP(SUFFIX, CTYPE, 3)                                            \
  DEFINE_ND2NZ_OP(SUFFIX, CTYPE, 4)

DEFINE_ND2NZ_ALL_RANKS(b8, int8_t)
DEFINE_ND2NZ_ALL_RANKS(b16, uint16_t)
DEFINE_ND2NZ_ALL_RANKS(b32, uint32_t)

#undef DEFINE_ND2NZ_ALL_RANKS
#undef DEFINE_ND2NZ_OP
