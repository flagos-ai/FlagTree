// Copyright 2026- FlagOS Contributors

// Compiled standalone (AIC/Cube) into its own bitcode.
// Atomic TLE primitive: `ascend_mmad_l0` (CORE.CUBE, PIPE_M).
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

template <typename Scalar>
__aicore__ __attribute__((always_inline)) void
mmad_l0_impl(int32_t l0a_byte_off, int32_t l0b_byte_off, int32_t l0c_byte_off,
             int32_t m, int32_t k, int32_t n, int32_t init_c) {
  __ca__ Scalar *a_l0 =
      reinterpret_cast<__ca__ Scalar *>(static_cast<uintptr_t>(l0a_byte_off));
  __cb__ Scalar *b_l0 =
      reinterpret_cast<__cb__ Scalar *>(static_cast<uintptr_t>(l0b_byte_off));
  __cc__ float *c_l0 =
      reinterpret_cast<__cc__ float *>(static_cast<uintptr_t>(l0c_byte_off));
  INTRINSIC(mad, c_l0, a_l0, b_l0, static_cast<uint16_t>(m),
            static_cast<uint16_t>(k), static_cast<uint16_t>(n),
            static_cast<uint8_t>(0), false, false, init_c != 0);
}

} // namespace

extern "C" {

__aicore__ __attribute__((always_inline)) void _mlir_ciface_custom_mmad_l0_half(
    memref_t<__cbuf__ half, 1> *a_tok, memref_t<__cbuf__ half, 1> *b_tok,
    int32_t l0a_byte_off, int32_t l0b_byte_off, int32_t l0c_byte_off, int32_t m,
    int32_t k, int32_t n, int32_t init_c, memref_t<__cbuf__ float, 1> *c_tok) {
  (void)a_tok;
  (void)b_tok;
  (void)c_tok;
  mmad_l0_impl<half>(l0a_byte_off, l0b_byte_off, l0c_byte_off, m, k, n, init_c);
}

__aicore__ __attribute__((always_inline)) void _mlir_ciface_custom_mmad_l0_bf16(
    memref_t<__cbuf__ bfloat16_t, 1> *a_tok,
    memref_t<__cbuf__ bfloat16_t, 1> *b_tok, int32_t l0a_byte_off,
    int32_t l0b_byte_off, int32_t l0c_byte_off, int32_t m, int32_t k, int32_t n,
    int32_t init_c, memref_t<__cbuf__ float, 1> *c_tok) {
  (void)a_tok;
  (void)b_tok;
  (void)c_tok;
  mmad_l0_impl<bfloat16_t>(l0a_byte_off, l0b_byte_off, l0c_byte_off, m, k, n,
                           init_c);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_custom_mmad_l0_float(memref_t<__cbuf__ float, 1> *a_tok,
                                  memref_t<__cbuf__ float, 1> *b_tok,
                                  int32_t l0a_byte_off, int32_t l0b_byte_off,
                                  int32_t l0c_byte_off, int32_t m, int32_t k,
                                  int32_t n, int32_t init_c,
                                  memref_t<__cbuf__ float, 1> *c_tok) {
  (void)a_tok;
  (void)b_tok;
  (void)c_tok;
  // On Ascend 910B (dav-c220), Cube mad on float executes in hardware HF32
  // (10-bit mantissa) with fp32 accumulation, matching torch_npu default.
  mmad_l0_impl<float>(l0a_byte_off, l0b_byte_off, l0c_byte_off, m, k, n,
                      init_c);
}
}
