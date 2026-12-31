// Copyright 2026- FlagOS Contributors

// Compiled standalone (AIC/Cube) into its own bitcode.
// Atomic TLE primitives:
//   - `ascend_fixpipe_l0c_to_gm` (CORE.CUBE, PIPE_FIX)
//   - `ascend_fixpipe_l0c_to_l1` (CORE.CUBE, PIPE_FIX)
#if defined(__has_include) && __has_include("Utils.h")
#include "Utils.h"
#else
#include <stdint.h>
template <typename T, int N> struct memref_t {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[N];
  int64_t strides[N];
};
#endif

#define INTRINSIC(NAME, ...) NAME(__VA_ARGS__)

namespace {

enum class FixpipeCast { kF32ToF16, kF32ToBF16, kNoQuant };

template <typename DstT, FixpipeCast Cast>
__aicore__ __attribute__((always_inline)) void
fixpipe_l0c_to_gm_impl(memref_t<__gm__ DstT, 1> *dst_gm, int32_t l0c_byte_off,
                       int64_t dst_elem_off, int32_t m_size, int32_t n_size,
                       int32_t src_stride_rows, int32_t dst_stride_elems,
                       int32_t relu_mode, int32_t nz2nd_en) {
  __cc__ float *src_l0c =
      reinterpret_cast<__cc__ float *>(static_cast<uintptr_t>(l0c_byte_off));
  __gm__ DstT *dst = dst_gm->aligned + dst_gm->offset + dst_elem_off;
  if constexpr (Cast == FixpipeCast::kF32ToF16) {
    INTRINSIC(copy_matrix_cc_to_gm, dst, src_l0c, static_cast<uint8_t>(0),
              static_cast<uint16_t>(n_size), static_cast<uint16_t>(m_size),
              static_cast<uint32_t>(dst_stride_elems),
              static_cast<uint16_t>(src_stride_rows), static_cast<uint8_t>(0),
              F322F16, static_cast<uint8_t>(relu_mode), false, nz2nd_en != 0);
  } else if constexpr (Cast == FixpipeCast::kF32ToBF16) {
    INTRINSIC(copy_matrix_cc_to_gm, dst, src_l0c, static_cast<uint8_t>(0),
              static_cast<uint16_t>(n_size), static_cast<uint16_t>(m_size),
              static_cast<uint32_t>(dst_stride_elems),
              static_cast<uint16_t>(src_stride_rows), static_cast<uint8_t>(0),
              F322BF16, static_cast<uint8_t>(relu_mode), false, nz2nd_en != 0);
  } else {
    INTRINSIC(copy_matrix_cc_to_gm, dst, src_l0c, static_cast<uint8_t>(0),
              static_cast<uint16_t>(n_size), static_cast<uint16_t>(m_size),
              static_cast<uint32_t>(dst_stride_elems),
              static_cast<uint16_t>(src_stride_rows), static_cast<uint8_t>(0),
              NoQuant, static_cast<uint8_t>(relu_mode), false, nz2nd_en != 0);
  }
}

template <typename DstT, FixpipeCast Cast>
__aicore__ __attribute__((always_inline)) void
fixpipe_l0c_to_l1_impl(memref_t<__cbuf__ DstT, 1> *dst_l1, int32_t l0c_byte_off,
                       int32_t dst_elem_off, int32_t m_size, int32_t n_size,
                       int32_t src_stride_rows, int32_t dst_stride_elems,
                       int32_t relu_mode, int32_t nz2nd_en) {
  __cc__ float *src_l0c =
      reinterpret_cast<__cc__ float *>(static_cast<uintptr_t>(l0c_byte_off));
  __cbuf__ DstT *dst = dst_l1->aligned + dst_l1->offset + dst_elem_off;
  if constexpr (Cast == FixpipeCast::kF32ToF16) {
    INTRINSIC(copy_matrix_cc_to_cbuf, dst, src_l0c, static_cast<uint8_t>(0),
              static_cast<uint16_t>(n_size), static_cast<uint16_t>(m_size),
              static_cast<uint32_t>(dst_stride_elems),
              static_cast<uint16_t>(src_stride_rows), static_cast<uint8_t>(0),
              F322F16, static_cast<uint8_t>(relu_mode), false, nz2nd_en != 0);
  } else {
    INTRINSIC(copy_matrix_cc_to_cbuf, dst, src_l0c, static_cast<uint8_t>(0),
              static_cast<uint16_t>(n_size), static_cast<uint16_t>(m_size),
              static_cast<uint32_t>(dst_stride_elems),
              static_cast<uint16_t>(src_stride_rows), static_cast<uint8_t>(0),
              F322BF16, static_cast<uint8_t>(relu_mode), false, nz2nd_en != 0);
  }
}

} // namespace

#define DEFINE_FIXPIPE_GM_OP(SUFFIX, DST_T, DONE_T, CAST)                      \
  __aicore__ __attribute__((always_inline)) void                               \
      _mlir_ciface_custom_fixpipe_l0c_to_gm_##SUFFIX(                          \
          memref_t<__cbuf__ float, 1> *c_tok, memref_t<__gm__ DST_T, 1> *dst,  \
          int32_t l0c_byte_off, int64_t dst_elem_off, int32_t m_size,          \
          int32_t n_size, int32_t src_stride_rows, int32_t dst_stride_elems,   \
          int32_t relu_mode, int32_t nz2nd_en,                                 \
          memref_t<__cbuf__ DONE_T, 2> *done_l1) {                             \
    (void)c_tok;                                                               \
    (void)done_l1;                                                             \
    fixpipe_l0c_to_gm_impl<DST_T, CAST>(                                       \
        dst, l0c_byte_off, dst_elem_off, m_size, n_size, src_stride_rows,      \
        dst_stride_elems, relu_mode, nz2nd_en);                                \
  }

#define DEFINE_FIXPIPE_L1_OP(SUFFIX, DST_T, CAST)                              \
  __aicore__ __attribute__((always_inline)) void                               \
      _mlir_ciface_custom_fixpipe_l0c_to_l1_##SUFFIX(                          \
          memref_t<__cbuf__ float, 1> *c_tok, int32_t l0c_byte_off,            \
          int32_t dst_elem_off, int32_t m_size, int32_t n_size,                \
          int32_t src_stride_rows, int32_t dst_stride_elems,                   \
          int32_t relu_mode, int32_t nz2nd_en,                                 \
          memref_t<__cbuf__ DST_T, 1> *dst_l1) {                               \
    (void)c_tok;                                                               \
    fixpipe_l0c_to_l1_impl<DST_T, CAST>(                                       \
        dst_l1, l0c_byte_off, dst_elem_off, m_size, n_size, src_stride_rows,   \
        dst_stride_elems, relu_mode, nz2nd_en);                                \
  }

extern "C" {
DEFINE_FIXPIPE_GM_OP(half, half, half, FixpipeCast::kF32ToF16)
DEFINE_FIXPIPE_GM_OP(bf16, bfloat16_t, bfloat16_t, FixpipeCast::kF32ToBF16)
DEFINE_FIXPIPE_GM_OP(float, float, half, FixpipeCast::kNoQuant)
DEFINE_FIXPIPE_L1_OP(half, half, FixpipeCast::kF32ToF16)
DEFINE_FIXPIPE_L1_OP(bf16, bfloat16_t, FixpipeCast::kF32ToBF16)
}

#undef DEFINE_FIXPIPE_GM_OP
#undef DEFINE_FIXPIPE_L1_OP
