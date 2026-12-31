// Copyright 2026- FlagOS Contributors

// Compiled standalone (AIC/Cube) into its own bitcode.
// Atomic TLE primitives:
//   - `ascend_load3d_l1_to_l0a` (CORE.CUBE, PIPE_MTE1)
//   - `ascend_load3d_l1_to_l0b` (CORE.CUBE, PIPE_MTE1)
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

__aicore__ __attribute__((always_inline)) uint64_t
pack_fmatrix(int32_t l1_h, int32_t l1_w, int32_t pad_left, int32_t pad_right,
             int32_t pad_top, int32_t pad_bot) {
  return static_cast<uint64_t>(static_cast<uint16_t>(l1_w)) |
         (static_cast<uint64_t>(static_cast<uint16_t>(l1_h)) << 16) |
         (static_cast<uint64_t>(static_cast<uint8_t>(pad_left)) << 32) |
         (static_cast<uint64_t>(static_cast<uint8_t>(pad_right)) << 40) |
         (static_cast<uint64_t>(static_cast<uint8_t>(pad_top)) << 48) |
         (static_cast<uint64_t>(static_cast<uint8_t>(pad_bot)) << 56);
}

template <typename Scalar, typename IntrinT, bool ToL0B>
__aicore__ __attribute__((always_inline)) void load3d_l1_to_l0_impl(
    memref_t<__cbuf__ Scalar, 1> *src_l1, int32_t src_elem_off,
    int32_t l0_byte_off, int32_t l1_h, int32_t l1_w, int32_t channel_size,
    int32_t pad_left, int32_t pad_right, int32_t pad_top, int32_t pad_bot,
    int32_t kh, int32_t kw, int32_t sh, int32_t sw, int32_t dh, int32_t dw,
    int32_t m_start, int32_t k_start, int32_t m_ext, int32_t k_ext) {
  __cbuf__ IntrinT *src = reinterpret_cast<__cbuf__ IntrinT *>(
      src_l1->aligned + src_l1->offset + src_elem_off);
  const uint64_t fmatrix =
      pack_fmatrix(l1_h, l1_w, pad_left, pad_right, pad_top, pad_bot);
  if constexpr (ToL0B) {
    __cb__ IntrinT *dst =
        reinterpret_cast<__cb__ IntrinT *>(static_cast<uintptr_t>(l0_byte_off));
    INTRINSIC(set_fmatrix_b, fmatrix);
    INTRINSIC(set_padding, static_cast<uint64_t>(0));
    INTRINSIC(img2colv2_cbuf_to_cb, dst, src, static_cast<uint16_t>(k_ext),
              static_cast<uint16_t>(m_ext), static_cast<uint16_t>(k_start),
              static_cast<uint16_t>(m_start), static_cast<uint8_t>(sw),
              static_cast<uint8_t>(sh), static_cast<uint8_t>(kw),
              static_cast<uint8_t>(kh), static_cast<uint8_t>(dw),
              static_cast<uint8_t>(dh), false, false, false, true,
              static_cast<uint16_t>(channel_size));
  } else {
    __ca__ IntrinT *dst =
        reinterpret_cast<__ca__ IntrinT *>(static_cast<uintptr_t>(l0_byte_off));
    INTRINSIC(set_fmatrix, fmatrix);
    INTRINSIC(set_padding, static_cast<uint64_t>(0));
    INTRINSIC(img2colv2_cbuf_to_ca, dst, src, static_cast<uint16_t>(k_ext),
              static_cast<uint16_t>(m_ext), static_cast<uint16_t>(k_start),
              static_cast<uint16_t>(m_start), static_cast<uint8_t>(sw),
              static_cast<uint8_t>(sh), static_cast<uint8_t>(kw),
              static_cast<uint8_t>(kh), static_cast<uint8_t>(dw),
              static_cast<uint8_t>(dh), false, false, false, false,
              static_cast<uint16_t>(channel_size));
  }
}

} // namespace

#define DEFINE_LOAD3D_OP(SUFFIX, SCALAR, INTRIN_T, TO_L0B)                     \
  __aicore__ __attribute__((always_inline)) void                               \
      _mlir_ciface_custom_load3d_l1_to_##SUFFIX(                               \
          memref_t<__cbuf__ SCALAR, 1> *src_l1, int32_t src_elem_off,          \
          int32_t l0_byte_off, int32_t l1_h, int32_t l1_w,                     \
          int32_t channel_size, int32_t pad_left, int32_t pad_right,           \
          int32_t pad_top, int32_t pad_bot, int32_t kh, int32_t kw,            \
          int32_t sh, int32_t sw, int32_t dh, int32_t dw, int32_t m_start,     \
          int32_t k_start, int32_t m_ext, int32_t k_ext,                       \
          memref_t<__cbuf__ SCALAR, 1> *l0_tok) {                              \
    (void)l0_tok;                                                              \
    load3d_l1_to_l0_impl<SCALAR, INTRIN_T, TO_L0B>(                            \
        src_l1, src_elem_off, l0_byte_off, l1_h, l1_w, channel_size, pad_left, \
        pad_right, pad_top, pad_bot, kh, kw, sh, sw, dh, dw, m_start, k_start, \
        m_ext, k_ext);                                                         \
  }

extern "C" {
DEFINE_LOAD3D_OP(l0a_half, half, half, false)
DEFINE_LOAD3D_OP(l0a_bf16, bfloat16_t, half, false)
DEFINE_LOAD3D_OP(l0a_float, float, float, false)
DEFINE_LOAD3D_OP(l0b_half, half, half, true)
DEFINE_LOAD3D_OP(l0b_bf16, bfloat16_t, half, true)
DEFINE_LOAD3D_OP(l0b_float, float, float, true)
}

#undef DEFINE_LOAD3D_OP
