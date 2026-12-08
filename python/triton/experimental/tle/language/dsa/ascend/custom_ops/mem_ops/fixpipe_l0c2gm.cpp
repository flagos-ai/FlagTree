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

// CANN 9.1 dav_c220/kernel_operator_fixpipe_v2_impl.h:
// FixpipeL0C2GMImpl and FixpipeL0cToOut, CFG_ROW_MAJOR scalar overloads.
// Field order matches AscendC::FixpipeParamsV220 in kernel_struct_fixpipe.h.
template <typename DstT, typename SrcT, QuantMode_t QMode, int Rank>
__aicore__ __attribute__((always_inline)) void
fixpipe_l0c2gm_impl(uint64_t dst, memref_t<__cc__ SrcT, Rank> *src,
                    uint16_t nSize, uint16_t mSize, uint16_t srcStride,
                    uint32_t dstStride, int32_t quantPre, uint64_t deqScalar,
                    uint16_t ndNum, uint16_t srcNdStride, uint16_t dstNdStride,
                    bool reluEn, uint8_t unitFlag, bool isChannelSplit) {
  if (quantPre != static_cast<int32_t>(QMode) || isChannelSplit) {
    return;
  }
  uint64_t ndPara = static_cast<uint64_t>(dstNdStride) << 32;
  ndPara |= static_cast<uint64_t>(srcNdStride) << 16;
  ndPara |= static_cast<uint64_t>(ndNum);
  // Omit pipe_barrier(PIPE_FIX) so back-to-back transfers across
  // double-buffered L0C banks can overlap (matching AscendNPU-IR Fixpipe.cpp
  // and FixpipeL0C2L1Impl); callers needing an explicit drain call
  // tle.dsa.tile_pipe_barrier(5) (CommonIR PIPE_FIX).
  set_nd_para(ndPara);
  if constexpr (QMode == QuantMode_t::DEQF16) {
    set_quant_pre(deqScalar);
  }
  __cc__ SrcT *srcPtr = src->aligned + src->offset;
  copy_matrix_cc_to_gm(reinterpret_cast<__gm__ DstT *>(dst), srcPtr, 0, nSize,
                       mSize, dstStride, srcStride, unitFlag, QMode,
                       static_cast<uint8_t>(reluEn), false, true);
}

#define DEFINE_FIXPIPE_OP(SUFFIX, DST_T, SRC_T, QMODE, RANK)                   \
  extern "C" __aicore__ __attribute__((always_inline)) void                    \
      _mlir_ciface_custom_fixpipe_l0c2gm_##SUFFIX##_r##RANK(                   \
          uint64_t dst, memref_t<__cc__ SRC_T, RANK> *src, uint16_t nSize,     \
          uint16_t mSize, uint16_t srcStride, uint32_t dstStride,              \
          int32_t quantPre, uint64_t deqScalar, uint16_t ndNum,                \
          uint16_t srcNdStride, uint16_t dstNdStride, bool reluEn,             \
          uint8_t unitFlag, bool isChannelSplit) {                             \
    fixpipe_l0c2gm_impl<DST_T, SRC_T, QMODE, RANK>(                            \
        dst, src, nSize, mSize, srcStride, dstStride, quantPre, deqScalar,     \
        ndNum, srcNdStride, dstNdStride, reluEn, unitFlag, isChannelSplit);    \
  }

#define DEFINE_FIXPIPE_ALL_RANKS(SUFFIX, DST_T, SRC_T, QMODE)                  \
  DEFINE_FIXPIPE_OP(SUFFIX, DST_T, SRC_T, QMODE, 1)                            \
  DEFINE_FIXPIPE_OP(SUFFIX, DST_T, SRC_T, QMODE, 2)                            \
  DEFINE_FIXPIPE_OP(SUFFIX, DST_T, SRC_T, QMODE, 3)

DEFINE_FIXPIPE_ALL_RANKS(s32_noquant, int32_t, int32_t, QuantMode_t::NoQuant)
DEFINE_FIXPIPE_ALL_RANKS(s32_deqf16, half, int32_t, QuantMode_t::DEQF16)
DEFINE_FIXPIPE_ALL_RANKS(f32_noquant, float, float, QuantMode_t::NoQuant)
DEFINE_FIXPIPE_ALL_RANKS(f32_f322f16, half, float, QuantMode_t::F322F16)
DEFINE_FIXPIPE_ALL_RANKS(f32_f322bf16, bfloat16_t, float, QuantMode_t::F322BF16)

#undef DEFINE_FIXPIPE_ALL_RANKS
#undef DEFINE_FIXPIPE_OP
