// Standalone NPU entry for ftt::hexagon::norm_apply_row.
// Buffers: source [M, N], stats [M] (row square sums), weight [N], bias [N], result [M, N].
// result[m] = source[m] * rsqrt(stats[m] / N + epsilon) * weight + bias
#include <ftt/ftt.h>
#include "norm_hvx.h"

#include <stdint.h>
#include <string.h>
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "qurt.h"

namespace {
constexpr int kRows = 16;
constexpr int kCols = 1024;
constexpr float kEpsilon = 1e-6f;
constexpr int kBuffers = 5;
} // namespace

// Request: u32 count, then count x {i32 fd, u32 reserved, u64 offset}.
// Reply: i32 status, u32 0, u64 microseconds.
extern "C" int hexagon_forward_buffers(const unsigned char *in, int in_len, unsigned char *out, int out_len,
                                       unsigned long long *us) {
    const uint64_t t0 = HAP_perf_get_time_us();
    uint32_t count;
    memcpy(&count, in, 4);
    if (count != kBuffers) return 1;

    int fd[kBuffers];
    float *buf[kBuffers];
    for (int i = 0; i < kBuffers; ++i) {
        uint64_t offset, phys;
        void *base = nullptr;
        memcpy(&fd[i], in + 4 + 16 * i, 4);
        memcpy(&offset, in + 12 + 16 * i, 8);
        if (HAP_mmap_get(fd[i], &base, &phys)) return 2;
        buf[i] = reinterpret_cast<float *>(static_cast<char *>(base) + offset);
    }
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);

    const float *source = buf[0], *stats = buf[1], *weight = buf[2], *bias = buf[3];
    float *result = buf[4];
    int32_t status = 0;
    for (int m = 0; m < kRows; ++m) {
        const float inverse = ftt::rsqrt(stats[m] / kCols + kEpsilon);
        if (!ftt::hexagon::norm_apply_row<kCols>(source + m * kCols, weight, bias, result + m * kCols, 0.0f,
                                                 inverse))
            status = 1;
    }

    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    for (int i = 0; i < kBuffers; ++i) HAP_mmap_put(fd[i]);

    *us = HAP_perf_get_time_us() - t0;
    memset(out, 0, out_len);
    memcpy(out, &status, 4);
    memcpy(out + 8, us, 8);
    return 0;
}
