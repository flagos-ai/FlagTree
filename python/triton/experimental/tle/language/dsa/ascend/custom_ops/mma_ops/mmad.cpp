// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#include "Utils.h"

// Based on CANN 9.1 dav_c220/kernel_operator_mm_impl.h:
// MmadCal(c, a, b, MmadParams).
// Scalar parameter order matches AscendC::MmadParams member declarations in
// basic_api/kernel_struct_mm.h. fm and filter are 32-bit L0A/L0B byte offsets
// because BiShengIR 1.2.0 only supports UB/L1/L0C memref allocations. Pipeline
// barriers are the caller's responsibility; this op inserts none.
template <typename DstT, typename InT, int Rank>
__aicore__ __attribute__((always_inline)) void
mmad_impl(uint32_t fm, uint32_t filter, uint16_t m, uint16_t n, uint16_t k,
          bool isBias, int32_t fmOffset, bool enSsparse, bool enWinogradA,
          bool enWinogradB, uint8_t unitFlag, bool kDirectionAlign,
          bool cmatrixSource, bool cmatrixInitVal,
          memref_t<__cc__ DstT, Rank> *dst) {
#ifdef ENABLE_CPU_TRACE_INTRINSIC
  assert((fmOffset == 0) && "mmad: fmOffset must be 0 on dav-c220");
  assert((!enSsparse) && "mmad: structured sparsity is not supported");
  assert((!enWinogradA && !enWinogradB) &&
         "mmad: Winograd modes are not supported");
#endif
  (void)fmOffset;
  (void)enSsparse;
  (void)enWinogradA;
  (void)enWinogradB;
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
  DEFINE_MMAD_OP(SUFFIX, DST_T, IN_T, 3)                                       \
  DEFINE_MMAD_OP(SUFFIX, DST_T, IN_T, 4)

DEFINE_MMAD_ALL_RANKS(s8, int32_t, int8_t)
DEFINE_MMAD_ALL_RANKS(bf16, float, bfloat16_t)

#undef DEFINE_MMAD_ALL_RANKS
#undef DEFINE_MMAD_OP
