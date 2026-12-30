#include <tle_raw.hpp>

__device__ auto MatMul(tle_raw::StridedBuffer<2, float> output,
                       tle_raw::StridedBuffer<2, __fp16> a,
                       tle_raw::StridedBuffer<2, __fp16> b) {
  const int idx = threadIdx.x;
  const int bdimx = blockDim.x;
  const int m = output.sizes[0];
  const int n = output.sizes[1];
  const int k = a.sizes[1];

  for (int i = idx; i < m * n; i += bdimx) {
    int row = i / n;
    int col = i % n;
    float acc = 0;
    for (int j = 0; j < k; j++) {
      acc += a.at(row, j) * b.at(j, col);
    }
    output.at(row, col) += acc;
  }

  __syncthreads();

  return output;
}
