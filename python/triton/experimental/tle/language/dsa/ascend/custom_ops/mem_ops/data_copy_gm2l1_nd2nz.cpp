// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#include "Utils.h"

// Based on CANN 9.1 dav_c220/kernel_operator_data_copy_impl.h:
// DataCopyGM2L1ND2NZImplBase(dst, src, Nd2NzParams).
// Scalar parameter order matches AscendC::Nd2NzParams member declarations in
// basic_api/kernel_struct_data_copy.h. Pipeline barriers are the caller's
// responsibility; this op inserts none.
template <typename T, int SrcRank, int DstRank>
__aicore__ __attribute__((always_inline)) void
data_copy_gm2l1_nd2nz_impl(memref_t<__gm__ T, SrcRank> *src, uint16_t ndNum,
                           uint16_t nValue, uint16_t dValue,
                           uint16_t srcNdMatrixStride, uint16_t srcDValue,
                           uint16_t dstNzC0Stride, uint16_t dstNzNStride,
                           uint16_t dstNzMatrixStride,
                           memref_t<__cbuf__ T, DstRank> *dst) {
  __cbuf__ T *dstPtr = dst->aligned + dst->offset;
  __gm__ T *srcPtr = src->aligned + src->offset;
  if constexpr (sizeof(T) == 1) {
    copy_gm_to_cbuf_multi_nd2nz_b8(dstPtr, srcPtr, 0, ndNum, nValue, dValue,
                                   srcNdMatrixStride, srcDValue, dstNzC0Stride,
                                   dstNzNStride, dstNzMatrixStride);
  } else if constexpr (sizeof(T) == 2) {
    copy_gm_to_cbuf_multi_nd2nz_b16(dstPtr, srcPtr, 0, ndNum, nValue, dValue,
                                    srcNdMatrixStride, srcDValue, dstNzC0Stride,
                                    dstNzNStride, dstNzMatrixStride);
  }
}

#define DEFINE_ND2NZ_OP(SUFFIX, CTYPE, SRC_RANK, DST_RANK)                     \
  extern "C" __aicore__ __attribute__((always_inline)) void                    \
      _mlir_ciface_custom_data_copy_gm2l1_nd2nz_##SUFFIX##_s##SRC_RANK##_d##DST_RANK( \
          memref_t<__gm__ CTYPE, SRC_RANK> *src, uint16_t ndNum,               \
          uint16_t nValue, uint16_t dValue, uint16_t srcNdMatrixStride,        \
          uint16_t srcDValue, uint16_t dstNzC0Stride, uint16_t dstNzNStride,   \
          uint16_t dstNzMatrixStride,                                          \
          memref_t<__cbuf__ CTYPE, DST_RANK> *dst) {                           \
    data_copy_gm2l1_nd2nz_impl<CTYPE, SRC_RANK, DST_RANK>(                     \
        src, ndNum, nValue, dValue, srcNdMatrixStride, srcDValue,              \
        dstNzC0Stride, dstNzNStride, dstNzMatrixStride, dst);                  \
  }

#define DEFINE_ND2NZ_DST_RANKS(SUFFIX, CTYPE, SRC_RANK)                        \
  DEFINE_ND2NZ_OP(SUFFIX, CTYPE, SRC_RANK, 1)                                  \
  DEFINE_ND2NZ_OP(SUFFIX, CTYPE, SRC_RANK, 2)                                  \
  DEFINE_ND2NZ_OP(SUFFIX, CTYPE, SRC_RANK, 3)                                  \
  DEFINE_ND2NZ_OP(SUFFIX, CTYPE, SRC_RANK, 4)

#define DEFINE_ND2NZ_ALL_RANKS(SUFFIX, CTYPE)                                  \
  DEFINE_ND2NZ_DST_RANKS(SUFFIX, CTYPE, 1)                                     \
  DEFINE_ND2NZ_DST_RANKS(SUFFIX, CTYPE, 2)

DEFINE_ND2NZ_ALL_RANKS(b8, int8_t)
DEFINE_ND2NZ_ALL_RANKS(b16, uint16_t)

#undef DEFINE_ND2NZ_ALL_RANKS
#undef DEFINE_ND2NZ_DST_RANKS
#undef DEFINE_ND2NZ_OP
