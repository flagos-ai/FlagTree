// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#include "Utils.h"

// Based on CANN 9.1 dav_c220/kernel_operator_mm_impl.h:
// LoadData2DL12L0ACal, LoadData2DL12L0BCal (LoadData2DParams), and
// LoadData2DL12L0BTransposeCal (LoadData2dTransposeParams).
// Scalar parameter order matches member declarations in
// basic_api/kernel_struct_mm.h. dst is a 32-bit L0A/L0B byte offset because
// BiShengIR 1.2.0 only supports UB/L1/L0C memref allocations. Pipeline
// barriers are the caller's responsibility; this op inserts none.
template <typename T, int Rank>
__aicore__ __attribute__((always_inline)) void
load_data_l12l0a_impl(uint32_t dst, memref_t<__cbuf__ T, Rank> *src,
                      uint16_t startIndex, uint16_t dstGap, uint16_t srcStride,
                      bool ifTranspose, uint8_t repeatTimes, uint8_t sid,
                      uint8_t addrMode) {
#ifdef ENABLE_CPU_TRACE_INTRINSIC
  assert((addrMode == 0) &&
         "load_data_l12l0a: only addrMode=0 (inc) is supported on dav-c220");
#endif
  (void)addrMode;
  __ca__ T *dstPtr = reinterpret_cast<__ca__ T *>(static_cast<uint64_t>(dst));
  __cbuf__ T *srcPtr = src->aligned + src->offset;
  if (ifTranspose) {
    load_cbuf_to_ca(dstPtr, srcPtr, startIndex, repeatTimes, srcStride, dstGap,
                    sid, 1, inc);
  } else {
    load_cbuf_to_ca(dstPtr, srcPtr, startIndex, repeatTimes, srcStride, dstGap,
                    sid, 0, inc);
  }
}

template <typename T, int Rank>
__aicore__ __attribute__((always_inline)) void
load_data_l12l0b_impl(uint32_t dst, memref_t<__cbuf__ T, Rank> *src,
                      uint16_t startIndex, uint16_t dstGap, uint16_t srcStride,
                      bool ifTranspose, uint8_t repeatTimes, uint8_t sid,
                      uint8_t addrMode) {
#ifdef ENABLE_CPU_TRACE_INTRINSIC
  assert((addrMode == 0) &&
         "load_data_l12l0b: only addrMode=0 (inc) is supported on dav-c220");
#endif
  (void)addrMode;
  __cb__ T *dstPtr = reinterpret_cast<__cb__ T *>(static_cast<uint64_t>(dst));
  __cbuf__ T *srcPtr = src->aligned + src->offset;
  if (ifTranspose) {
    load_cbuf_to_cb(dstPtr, srcPtr, startIndex, repeatTimes, srcStride, dstGap,
                    sid, 1, inc);
  } else {
    load_cbuf_to_cb(dstPtr, srcPtr, startIndex, repeatTimes, srcStride, dstGap,
                    sid, 0, inc);
  }
}

template <typename T, int Rank>
__aicore__ __attribute__((always_inline)) void
load_data_l12l0b_transpose_impl(uint32_t dst, memref_t<__cbuf__ T, Rank> *src,
                                uint16_t startIndex, uint8_t repeatTimes,
                                uint16_t srcStride, uint16_t dstGap,
                                uint16_t dstFracGap, uint8_t addrMode) {
#ifdef ENABLE_CPU_TRACE_INTRINSIC
  assert((addrMode == 0) &&
         "load_data_l12l0b_transpose: only addrMode=0 (inc) is supported on "
         "dav-c220");
#endif
  (void)addrMode;
  __cb__ T *dstPtr = reinterpret_cast<__cb__ T *>(static_cast<uint64_t>(dst));
  __cbuf__ T *srcPtr = src->aligned + src->offset;
  load_cbuf_to_cb_transpose(dstPtr, srcPtr, startIndex, repeatTimes, srcStride,
                            dstGap, inc, dstFracGap);
}

#define DEFINE_LOAD_DATA_OPS(SUFFIX, CTYPE, RANK)                              \
  extern "C" __aicore__ __attribute__((always_inline)) void                    \
      _mlir_ciface_custom_load_data_l12l0a_##SUFFIX##_r##RANK(                 \
          uint32_t dst, memref_t<__cbuf__ CTYPE, RANK> *src,                   \
          uint16_t startIndex, uint16_t dstGap, uint16_t srcStride,            \
          bool ifTranspose, uint8_t repeatTimes, uint8_t sid,                  \
          uint8_t addrMode) {                                                  \
    load_data_l12l0a_impl<CTYPE, RANK>(dst, src, startIndex, dstGap,           \
                                       srcStride, ifTranspose, repeatTimes,    \
                                       sid, addrMode);                         \
  }                                                                            \
  extern "C" __aicore__ __attribute__((always_inline)) void                    \
      _mlir_ciface_custom_load_data_l12l0b_##SUFFIX##_r##RANK(                 \
          uint32_t dst, memref_t<__cbuf__ CTYPE, RANK> *src,                   \
          uint16_t startIndex, uint16_t dstGap, uint16_t srcStride,            \
          bool ifTranspose, uint8_t repeatTimes, uint8_t sid,                  \
          uint8_t addrMode) {                                                  \
    load_data_l12l0b_impl<CTYPE, RANK>(dst, src, startIndex, dstGap,           \
                                       srcStride, ifTranspose, repeatTimes,    \
                                       sid, addrMode);                         \
  }

#define DEFINE_LOAD_DATA_TRANSPOSE_OP(SUFFIX, CTYPE, RANK)                     \
  extern "C" __aicore__ __attribute__((always_inline)) void                    \
      _mlir_ciface_custom_load_data_l12l0b_transpose_##SUFFIX##_r##RANK(       \
          uint32_t dst, memref_t<__cbuf__ CTYPE, RANK> *src,                   \
          uint16_t startIndex, uint8_t repeatTimes, uint16_t srcStride,        \
          uint16_t dstGap, uint16_t dstFracGap, uint8_t addrMode) {            \
    load_data_l12l0b_transpose_impl<CTYPE, RANK>(                              \
        dst, src, startIndex, repeatTimes, srcStride, dstGap, dstFracGap,      \
        addrMode);                                                             \
  }

#define DEFINE_LOAD_DATA_ALL_RANKS(SUFFIX, CTYPE)                              \
  DEFINE_LOAD_DATA_OPS(SUFFIX, CTYPE, 1)                                       \
  DEFINE_LOAD_DATA_OPS(SUFFIX, CTYPE, 2)                                       \
  DEFINE_LOAD_DATA_OPS(SUFFIX, CTYPE, 3)                                       \
  DEFINE_LOAD_DATA_OPS(SUFFIX, CTYPE, 4)

#define DEFINE_LOAD_DATA_TRANSPOSE_ALL_RANKS(SUFFIX, CTYPE)                    \
  DEFINE_LOAD_DATA_TRANSPOSE_OP(SUFFIX, CTYPE, 1)                              \
  DEFINE_LOAD_DATA_TRANSPOSE_OP(SUFFIX, CTYPE, 2)                              \
  DEFINE_LOAD_DATA_TRANSPOSE_OP(SUFFIX, CTYPE, 3)                              \
  DEFINE_LOAD_DATA_TRANSPOSE_OP(SUFFIX, CTYPE, 4)

DEFINE_LOAD_DATA_ALL_RANKS(s8, int8_t)
DEFINE_LOAD_DATA_ALL_RANKS(bf16, bfloat16_t)
DEFINE_LOAD_DATA_TRANSPOSE_ALL_RANKS(s8, int8_t)

#undef DEFINE_LOAD_DATA_TRANSPOSE_ALL_RANKS
#undef DEFINE_LOAD_DATA_TRANSPOSE_OP
#undef DEFINE_LOAD_DATA_ALL_RANKS
#undef DEFINE_LOAD_DATA_OPS
