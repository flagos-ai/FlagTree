#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "qurt.h"
#include "clike_threads.h"
#include "clike_mem.h"

template <class T, class F> static inline T clike_bitcast(F from) {
    T to; memcpy(&to, &from, sizeof(T)); return to;
}

static void rms_norm_apply(float *source_ptr, float *stats_ptr, float *weight_ptr, float *bias_ptr, float *result_ptr, int32_t M, int32_t N, float epsilon) {
    auto tid_body = [&](int32_t tid) {
        for (int32_t m = tid; m < M; m += int32_t(4)) {
            const HVX_Vector zero = Q6_V_vzero();
            const float square_sum = *(stats_ptr + m);
            const float v0 = static_cast<float>(N);
            const float v1 = square_sum / v0;
            const float v2 = v1 + epsilon;
            const float v3 = sqrtf(v2);
            const float inverse = 1.0f / v3;
            const int32_t v4 = clike_bitcast<int32_t>(inverse);
            const HVX_Vector inv = Q6_V_vsplat_R(v4);
            for (int32_t start = int32_t(0); start < N; start += int32_t(128)) {
                HVX_Vector x[4];
                HVX_Vector w[4];
                HVX_Vector b[4];
                const int32_t v5 = start + int32_t(0);
                const int32_t v6 = m * N;
                const HVX_Vector v7 = *reinterpret_cast<const HVX_UVector *>(((source_ptr + v6) + v5));
                x[int32_t(0)] = v7;
                const HVX_Vector v8 = *reinterpret_cast<const HVX_UVector *>((weight_ptr + v5));
                w[int32_t(0)] = v8;
                const HVX_Vector v9 = *reinterpret_cast<const HVX_UVector *>((bias_ptr + v5));
                b[int32_t(0)] = v9;
                const int32_t v10 = start + int32_t(32);
                const int32_t v11 = m * N;
                const HVX_Vector v12 = *reinterpret_cast<const HVX_UVector *>(((source_ptr + v11) + v10));
                x[int32_t(1)] = v12;
                const HVX_Vector v13 = *reinterpret_cast<const HVX_UVector *>((weight_ptr + v10));
                w[int32_t(1)] = v13;
                const HVX_Vector v14 = *reinterpret_cast<const HVX_UVector *>((bias_ptr + v10));
                b[int32_t(1)] = v14;
                const int32_t v15 = start + int32_t(64);
                const int32_t v16 = m * N;
                const HVX_Vector v17 = *reinterpret_cast<const HVX_UVector *>(((source_ptr + v16) + v15));
                x[int32_t(2)] = v17;
                const HVX_Vector v18 = *reinterpret_cast<const HVX_UVector *>((weight_ptr + v15));
                w[int32_t(2)] = v18;
                const HVX_Vector v19 = *reinterpret_cast<const HVX_UVector *>((bias_ptr + v15));
                b[int32_t(2)] = v19;
                const int32_t v20 = start + int32_t(96);
                const int32_t v21 = m * N;
                const HVX_Vector v22 = *reinterpret_cast<const HVX_UVector *>(((source_ptr + v21) + v20));
                x[int32_t(3)] = v22;
                const HVX_Vector v23 = *reinterpret_cast<const HVX_UVector *>((weight_ptr + v20));
                w[int32_t(3)] = v23;
                const HVX_Vector v24 = *reinterpret_cast<const HVX_UVector *>((bias_ptr + v20));
                b[int32_t(3)] = v24;
                const HVX_Vector v25 = x[int32_t(0)];
                const HVX_Vector n_qf = Q6_Vqf32_vmpy_VsfVsf(v25, inv);
                const HVX_Vector v26 = w[int32_t(0)];
                const HVX_Vector w_qf = Q6_Vqf32_vadd_VsfVsf(v26, zero);
                const HVX_Vector s_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(n_qf, w_qf);
                const HVX_Vector v27 = b[int32_t(0)];
                const HVX_Vector r_qf = Q6_Vqf32_vadd_Vqf32Vsf(s_qf, v27);
                const HVX_Vector v28 = Q6_Vsf_equals_Vqf32(r_qf);
                x[int32_t(0)] = v28;
                const HVX_Vector v29 = x[int32_t(1)];
                const HVX_Vector n_qf_1 = Q6_Vqf32_vmpy_VsfVsf(v29, inv);
                const HVX_Vector v30 = w[int32_t(1)];
                const HVX_Vector w_qf_1 = Q6_Vqf32_vadd_VsfVsf(v30, zero);
                const HVX_Vector s_qf_1 = Q6_Vqf32_vmpy_Vqf32Vqf32(n_qf_1, w_qf_1);
                const HVX_Vector v31 = b[int32_t(1)];
                const HVX_Vector r_qf_1 = Q6_Vqf32_vadd_Vqf32Vsf(s_qf_1, v31);
                const HVX_Vector v32 = Q6_Vsf_equals_Vqf32(r_qf_1);
                x[int32_t(1)] = v32;
                const HVX_Vector v33 = x[int32_t(2)];
                const HVX_Vector n_qf_2 = Q6_Vqf32_vmpy_VsfVsf(v33, inv);
                const HVX_Vector v34 = w[int32_t(2)];
                const HVX_Vector w_qf_2 = Q6_Vqf32_vadd_VsfVsf(v34, zero);
                const HVX_Vector s_qf_2 = Q6_Vqf32_vmpy_Vqf32Vqf32(n_qf_2, w_qf_2);
                const HVX_Vector v35 = b[int32_t(2)];
                const HVX_Vector r_qf_2 = Q6_Vqf32_vadd_Vqf32Vsf(s_qf_2, v35);
                const HVX_Vector v36 = Q6_Vsf_equals_Vqf32(r_qf_2);
                x[int32_t(2)] = v36;
                const HVX_Vector v37 = x[int32_t(3)];
                const HVX_Vector n_qf_3 = Q6_Vqf32_vmpy_VsfVsf(v37, inv);
                const HVX_Vector v38 = w[int32_t(3)];
                const HVX_Vector w_qf_3 = Q6_Vqf32_vadd_VsfVsf(v38, zero);
                const HVX_Vector s_qf_3 = Q6_Vqf32_vmpy_Vqf32Vqf32(n_qf_3, w_qf_3);
                const HVX_Vector v39 = b[int32_t(3)];
                const HVX_Vector r_qf_3 = Q6_Vqf32_vadd_Vqf32Vsf(s_qf_3, v39);
                const HVX_Vector v40 = Q6_Vsf_equals_Vqf32(r_qf_3);
                x[int32_t(3)] = v40;
                const int32_t v41 = start + int32_t(0);
                const int32_t v42 = m * N;
                const HVX_Vector v43 = x[int32_t(0)];
                *reinterpret_cast<HVX_UVector *>(((result_ptr + v42) + v41)) = v43;
                const int32_t v44 = start + int32_t(32);
                const int32_t v45 = m * N;
                const HVX_Vector v46 = x[int32_t(1)];
                *reinterpret_cast<HVX_UVector *>(((result_ptr + v45) + v44)) = v46;
                const int32_t v47 = start + int32_t(64);
                const int32_t v48 = m * N;
                const HVX_Vector v49 = x[int32_t(2)];
                *reinterpret_cast<HVX_UVector *>(((result_ptr + v48) + v47)) = v49;
                const int32_t v50 = start + int32_t(96);
                const int32_t v51 = m * N;
                const HVX_Vector v52 = x[int32_t(3)];
                *reinterpret_cast<HVX_UVector *>(((result_ptr + v51) + v50)) = v52;
            }
        }
    };
    clike::start(0, 4, tid_body);
    clike::join(0, 4);
}

extern "C" int hexagon_forward_buffers(const unsigned char *in, int in_len, unsigned char *out, int out_len, unsigned long long *us) {
    const uint64_t t0 = HAP_perf_get_time_us();
    uint32_t count;
    memcpy(&count, in, 4);
    if (count != 6) return 1;
    int fd[6];
    void *buf[6];
    for (int i = 0; i < 6; ++i) {
        uint64_t offset, phys;
        void *base = nullptr;
        memcpy(&fd[i], in + 4 + 16 * i, 4);
        memcpy(&offset, in + 12 + 16 * i, 8);
        if (HAP_mmap_get(fd[i], &base, &phys)) return 2;
        buf[i] = static_cast<char *>(base) + offset;
    }
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    const char *scalars = static_cast<const char *>(buf[5]);
    (void)scalars;
    int32_t s5;
    memcpy(&s5, scalars + 0, sizeof(s5));
    int32_t s6;
    memcpy(&s6, scalars + 8, sizeof(s6));
    float s7;
    memcpy(&s7, scalars + 16, sizeof(s7));
    rms_norm_apply(static_cast<float *>(buf[0]), static_cast<float *>(buf[1]), static_cast<float *>(buf[2]), static_cast<float *>(buf[3]), static_cast<float *>(buf[4]), s5, s6, s7);
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    for (int i = 0; i < 6; ++i) HAP_mmap_put(fd[i]);
    const int32_t status = 0;
    *us = HAP_perf_get_time_us() - t0;
    memset(out, 0, out_len);
    memcpy(out, &status, 4);
    memcpy(out + 8, us, 8);
    return 0;
}
