// Copyright 2026- FlagOS Contributors

// Compiled standalone (AIC/Cube) into its own bitcode.
// Atomic TLE primitive: `ascend_copy_gm_to_l1` (CORE.CUBE, PIPE_MTE2).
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
copy_gm_to_l1_impl(memref_t<__gm__ Scalar, 1> *src_gm, int64_t src_elem_off,
                   int32_t dst_elem_off, int32_t n_burst, int32_t len_burst_32b,
                   int32_t src_gap_32b, int32_t dst_gap_32b,
                   memref_t<__cbuf__ Scalar, 1> *dst_l1) {
  __gm__ half *src = reinterpret_cast<__gm__ half *>(
      src_gm->aligned + src_gm->offset + src_elem_off);
  __cbuf__ half *dst = reinterpret_cast<__cbuf__ half *>(
      dst_l1->aligned + dst_l1->offset + dst_elem_off);
  INTRINSIC(copy_gm_to_cbuf, dst, src, static_cast<uint8_t>(0),
            static_cast<uint16_t>(n_burst),
            static_cast<uint16_t>(len_burst_32b),
            static_cast<uint16_t>(src_gap_32b),
            static_cast<uint16_t>(dst_gap_32b), PAD_NONE);
}

} // namespace

extern "C" {

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_custom_copy_gm_to_l1_half(memref_t<__gm__ half, 1> *src_gm,
                                       int64_t src_elem_off,
                                       int32_t dst_elem_off, int32_t n_burst,
                                       int32_t len_burst_32b,
                                       int32_t src_gap_32b, int32_t dst_gap_32b,
                                       memref_t<__cbuf__ half, 1> *dst_l1) {
  copy_gm_to_l1_impl<half>(src_gm, src_elem_off, dst_elem_off, n_burst,
                           len_burst_32b, src_gap_32b, dst_gap_32b, dst_l1);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_custom_copy_gm_to_l1_bf16(
    memref_t<__gm__ bfloat16_t, 1> *src_gm, int64_t src_elem_off,
    int32_t dst_elem_off, int32_t n_burst, int32_t len_burst_32b,
    int32_t src_gap_32b, int32_t dst_gap_32b,
    memref_t<__cbuf__ bfloat16_t, 1> *dst_l1) {
  copy_gm_to_l1_impl<bfloat16_t>(src_gm, src_elem_off, dst_elem_off, n_burst,
                                 len_burst_32b, src_gap_32b, dst_gap_32b,
                                 dst_l1);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_custom_copy_gm_to_l1_float(memref_t<__gm__ float, 1> *src_gm,
                                        int64_t src_elem_off,
                                        int32_t dst_elem_off, int32_t n_burst,
                                        int32_t len_burst_32b,
                                        int32_t src_gap_32b,
                                        int32_t dst_gap_32b,
                                        memref_t<__cbuf__ float, 1> *dst_l1) {
  copy_gm_to_l1_impl<float>(src_gm, src_elem_off, dst_elem_off, n_burst,
                            len_burst_32b, src_gap_32b, dst_gap_32b, dst_l1);
}
}
