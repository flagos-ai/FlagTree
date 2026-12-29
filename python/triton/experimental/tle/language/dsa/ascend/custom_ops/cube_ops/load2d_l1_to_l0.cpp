// Copyright 2026- FlagOS Contributors

// Compiled standalone (AIC/Cube) into its own bitcode.
// Atomic TLE primitives:
//   - `ascend_load2d_l1_to_l0a` (CORE.CUBE, PIPE_MTE1)
//   - `ascend_load2d_l1_to_l0b` (CORE.CUBE, PIPE_MTE1)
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

template <typename Scalar, bool ToL0B>
__aicore__ __attribute__((always_inline)) void
load2d_l1_to_l0_impl(memref_t<__cbuf__ Scalar, 1> *src_l1, int32_t src_elem_off,
                     int32_t l0_byte_off, int32_t repeat_times,
                     int32_t src_stride_512b, int32_t transpose) {
  __cbuf__ half *src = reinterpret_cast<__cbuf__ half *>(
      src_l1->aligned + src_l1->offset + src_elem_off);
  const auto rep = static_cast<uint8_t>(repeat_times);
  const auto stride = static_cast<uint16_t>(src_stride_512b);
  if constexpr (ToL0B) {
    __cb__ half *dst =
        reinterpret_cast<__cb__ half *>(static_cast<uintptr_t>(l0_byte_off));
    if constexpr (sizeof(Scalar) == 2) {
      if (transpose != 0) {
        INTRINSIC(load_cbuf_to_cb, dst, src, static_cast<uint16_t>(0), rep,
                  stride, static_cast<uint8_t>(0), true);
        return;
      }
    }
    INTRINSIC(load_cbuf_to_cb, dst, src, static_cast<uint16_t>(0), rep, stride,
              static_cast<uint8_t>(0), false);
  } else {
    __ca__ half *dst =
        reinterpret_cast<__ca__ half *>(static_cast<uintptr_t>(l0_byte_off));
    if constexpr (sizeof(Scalar) == 2) {
      if (transpose != 0) {
        INTRINSIC(load_cbuf_to_ca, dst, src, static_cast<uint16_t>(0), rep,
                  stride, static_cast<uint8_t>(0), true);
        return;
      }
    }
    INTRINSIC(load_cbuf_to_ca, dst, src, static_cast<uint16_t>(0), rep, stride,
              static_cast<uint8_t>(0), false);
  }
}

} // namespace

#define DEFINE_LOAD2D_OP(SUFFIX, SCALAR, TO_L0B)                               \
  __aicore__ __attribute__((always_inline)) void                               \
      _mlir_ciface_custom_load2d_l1_to_##SUFFIX(                               \
          memref_t<__cbuf__ SCALAR, 1> *src_l1, int32_t src_elem_off,          \
          int32_t l0_byte_off, int32_t repeat_times, int32_t src_stride_512b,  \
          int32_t transpose, memref_t<__cbuf__ SCALAR, 1> *l0_tok) {           \
    (void)l0_tok;                                                              \
    load2d_l1_to_l0_impl<SCALAR, TO_L0B>(src_l1, src_elem_off, l0_byte_off,    \
                                         repeat_times, src_stride_512b,        \
                                         transpose);                           \
  }

extern "C" {
DEFINE_LOAD2D_OP(l0a_half, half, false)
DEFINE_LOAD2D_OP(l0a_bf16, bfloat16_t, false)
DEFINE_LOAD2D_OP(l0a_float, float, false)
DEFINE_LOAD2D_OP(l0b_half, half, true)
DEFINE_LOAD2D_OP(l0b_bf16, bfloat16_t, true)
DEFINE_LOAD2D_OP(l0b_float, float, true)
}

#undef DEFINE_LOAD2D_OP
