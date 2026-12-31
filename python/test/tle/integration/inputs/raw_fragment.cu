#if defined(__HIP__)
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
using BFloat16 = __hip_bfloat16;
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
using BFloat16 = __nv_bfloat16;
#endif
#include <stdint.h>
#include <tle_raw.hpp>

using tle_raw::Fragment;
using tle_raw::StridedBuffer;

#define DEVICE __attribute__((device, always_inline))
#define GLOBAL __attribute__((address_space(1)))

// Separate, non-overloaded entry points keep decltype(&function) unambiguous.
#define ABI_CASE(NAME, TYPE)                                                   \
  DEVICE void Copy_##NAME(Fragment<TYPE> dst, Fragment<const TYPE> src) {      \
    for (int64_t i = 0; i < dst.size && i < src.size; ++i)                     \
      dst[i] = src[i];                                                         \
  }                                                                            \
  DEVICE void Scalar_##NAME(Fragment<TYPE> f, TYPE value, GLOBAL TYPE *s) {    \
    __syncthreads();                                                           \
    for (int64_t i = 0; i < f.size; ++i)                                       \
      f[i] = value;                                                            \
    __builtin_memcpy(s + threadIdx.x, &value, sizeof(value));                  \
  }

ABI_CASE(Bool, bool)
ABI_CASE(I8, int8_t)
ABI_CASE(U8, uint8_t)
ABI_CASE(I16, int16_t)
ABI_CASE(U16, uint16_t)
ABI_CASE(I32, int32_t)
ABI_CASE(U32, uint32_t)
ABI_CASE(I64, int64_t)
ABI_CASE(U64, uint64_t)
ABI_CASE(F16, __half)
ABI_CASE(BF16, BFloat16)
ABI_CASE(F32, float)
ABI_CASE(F64, double)

DEVICE void BoolByte(Fragment<int32_t> out, Fragment<const bool> mask,
                     bool scalar) {
  for (int64_t i = 0; i < out.size && i < mask.size; ++i)
    out[i] = __builtin_bit_cast(uint8_t, mask[i]) +
             10 * __builtin_bit_cast(uint8_t, scalar);
}

DEVICE void Step(Fragment<float> x, float delta, bool forward) {
  for (int64_t i = 0; i < x.size; ++i)
    x[i] += forward ? delta : -delta;
}

DEVICE void MaskedModify(Fragment<float> x, Fragment<const bool> mask) {
  for (int64_t i = 0; i < x.size && i < mask.size; ++i) {
    if (mask[i])
      x[i] = x[i] * 2.0f + 0.5f;
  }
}

DEVICE void MixedReturns(Fragment<float> x, Fragment<int32_t> y,
                         Fragment<bool> mask) {
  for (int64_t i = 0; i < x.size; ++i)
    x[i] += 0.5f;
  for (int64_t i = 0; i < y.size; ++i)
    y[i] = 2 * y[i] + 3;
  for (int64_t i = 0; i < mask.size; ++i)
    mask[i] = !mask[i];
}

DEVICE void Swap(Fragment<float> x, Fragment<float> y) {
  for (int64_t i = 0; i < x.size && i < y.size; ++i) {
    float value = x[i];
    x[i] = y[i];
    y[i] = value;
  }
}

DEVICE void Stamp(Fragment<int32_t> x) {
  for (int64_t i = 0; i < x.size; ++i)
    x[i] += static_cast<int32_t>(threadIdx.x) * 1000 +
            static_cast<int32_t>(i) * 1000000;
}

DEVICE void Stamp2(Fragment<int32_t> x, Fragment<int32_t> y) {
  Stamp(x);
  for (int64_t i = 0; i < y.size; ++i)
    y[i] += static_cast<int32_t>(threadIdx.x) * 1000 +
            static_cast<int32_t>(i) * 1000000 + 1;
}

DEVICE void InspectFragment(Fragment<const int32_t> x, GLOBAL int32_t *observed,
                            GLOBAL int32_t *lengths, int32_t capacity) {
  lengths[threadIdx.x] = static_cast<int32_t>(x.size);
  // A wrong fragment length must fail an assertion, not overrun the output.
  for (int64_t i = 0; i < x.size && i < capacity; ++i)
    observed[static_cast<int64_t>(threadIdx.x) * capacity + i] = x[i];
}

DEVICE void StoreOnly(Fragment<const int32_t> x, GLOBAL int32_t *out) {
  for (int64_t i = 0; i < x.size; ++i)
    out[threadIdx.x + i * blockDim.x] = x[i] + 7;
}

// Fragment + ordinary tensor descriptor + rank-two buffered descriptor +
// float/bool/int scalars + a global pointer, all in one signature.
DEVICE void MixedMemory(Fragment<float> fragment,
                        StridedBuffer<1, float> tensor,
                        StridedBuffer<2, float> buffer, float scale, bool flag,
                        int32_t bias, GLOBAL float *side) {
  const int64_t cols = buffer.sizes[1];
  for (int64_t i = 0; i < fragment.size; ++i) {
    int64_t col = threadIdx.x + i * blockDim.x;
    if (col < tensor.sizes[0] && col < buffer.sizes[0] * cols) {
      float value = fragment[i] + tensor.at(col) * scale + bias;
      if (!flag)
        value = -value;
      fragment[i] = value;
      tensor.at(col) = value + 1.0f;
      buffer.at(col / cols, col % cols) = value + 2.0f;
      side[col] = value + 3.0f;
    }
  }
  __syncthreads();
}
