/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once
// norm_apply over one dense FP32 row on HVX: out = (x - mean) * inverse_std *
// scale + bias, with the row statistics computed once by the caller (the
// generic loop recomputes them per element). IEEE FP32 lanes; the scalar
// form may fuse the final multiply-add, so results can differ by one ulp.
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

namespace ftt {
namespace hexagon {

inline HVX_Vector hvx_splat_f32(float value) {
    int32_t bits;
    memcpy(&bits, &value, 4);
    return Q6_V_vsplat_R(bits);
}

template <int64_t N, class Src, class Scale, class Bias, class Res>
inline bool norm_apply_row(const Src *source, const Scale *scale, const Bias *bias, Res *result, float mean,
                           float inverse_std) {
    using s = std::remove_cv_t<Src>;
    using w = std::remove_cv_t<Scale>;
    using b = std::remove_cv_t<Bias>;
    using r = std::remove_cv_t<Res>;
    if constexpr (!(std::is_same_v<s, float> && std::is_same_v<w, float> && std::is_same_v<b, float>
                    && std::is_same_v<r, float> && N % 32 == 0)) {
        return false;
    } else {
        const HVX_Vector m = hvx_splat_f32(mean), inv = hvx_splat_f32(inverse_std);
        // Four vectors per step: loads, arithmetic, then stores (result may
        // alias source; per lane the same operations).
        constexpr int64_t G = N % 128 == 0 ? 4 : 1;
        for (int64_t i = 0; i < N; i += 32 * G) {
            HVX_Vector x[G], w[G], b[G];
            for (int64_t j = 0; j < G; ++j) {
                x[j] = *reinterpret_cast<const HVX_UVector *>(source + i + 32 * j);
                w[j] = *reinterpret_cast<const HVX_UVector *>(scale + i + 32 * j);
                b[j] = *reinterpret_cast<const HVX_UVector *>(bias + i + 32 * j);
            }
            for (int64_t j = 0; j < G; ++j) {
#if defined(FTT_HEXAGON_NOIEEE)
                const HVX_Vector d = mean == 0.0f ? x[j] : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x[j], m));
                const HVX_Vector n_qf = Q6_Vqf32_vmpy_VsfVsf(d, inv);
                const HVX_Vector w_qf = Q6_Vqf32_vadd_VsfVsf(w[j], Q6_V_vzero());
                x[j] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(n_qf, w_qf), b[j]));
#else
                x[j] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(x[j], m), inv), w[j]), b[j]);
#endif
            }
            for (int64_t j = 0; j < G; ++j) *reinterpret_cast<HVX_UVector *>(result + i + 32 * j) = x[j];
        }
        return true;
    }
}

// Fused 2-row RMSNorm/LayerNorm directly into VTCM FP16 activation handoff tiles (optionally also writing DDR).
// Eliminates re-reading 2 rows from DDR/L2 in act_handoff_pair and skips dead DDR writes when consumers use VTCM.
template <int64_t N, bool WriteDdr = true, class Src, class Scale, class Bias, class Res>
inline bool norm_apply_pair_handoff(const Src *src0, const Src *src1, const Scale *scale, const Bias *bias,
                                    Res *dst0, Res *dst1, float mean0, float inv0, float mean1, float inv1,
                                    unsigned char *vtcm, uint32_t ho_offset, int64_t row0) {
    using s = std::remove_cv_t<Src>;
    using w = std::remove_cv_t<Scale>;
    using b = std::remove_cv_t<Bias>;
    using r = std::remove_cv_t<Res>;
    if constexpr (!(std::is_same_v<s, float> && std::is_same_v<w, float> && std::is_same_v<b, float>
                    && std::is_same_v<r, float> && N % 32 == 0)) {
        return false;
    } else {
        const HVX_Vector m0 = hvx_splat_f32(mean0), i0 = hvx_splat_f32(inv0);
        const HVX_Vector m1 = hvx_splat_f32(mean1), i1 = hvx_splat_f32(inv1);
        const bool zero_mean = (mean0 == 0.0f && mean1 == 0.0f);
        const int64_t rt = row0 / 32, p = (row0 % 32) / 2, k_tiles = N / 32;
        unsigned char *const tile_base = vtcm + ho_offset + rt * k_tiles * 2048;
        const HVX_Vector zero_v = Q6_V_vzero();
        const bool aligned_in = !((reinterpret_cast<uintptr_t>(src0) | reinterpret_cast<uintptr_t>(src1)
                                   | reinterpret_cast<uintptr_t>(scale) | reinterpret_cast<uintptr_t>(bias)) & 127);
        auto run_loop = [&](auto load_fn) __attribute__((always_inline)) {
            for (int64_t kt = 0; kt < k_tiles; ++kt) {
                const int64_t off = kt * 32;
                const HVX_Vector x0 = load_fn(src0 + off);
                const HVX_Vector x1 = load_fn(src1 + off);
                const HVX_Vector wv = load_fn(scale + off);
                const HVX_Vector bv = load_fn(bias + off);
#if defined(FTT_HEXAGON_NOIEEE)
                const HVX_Vector d0 = zero_mean ? x0 : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x0, m0));
                const HVX_Vector d1 = zero_mean ? x1 : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x1, m1));
                const HVX_Vector w_qf = Q6_Vqf32_vadd_VsfVsf(wv, zero_v);
                const HVX_Vector r0_qf = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d0, i0), w_qf), bv);
                const HVX_Vector r1_qf = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d1, i1), w_qf), bv);
                reinterpret_cast<HVX_Vector *>(tile_base + kt * 2048)[p] =
                    Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1_qf, r0_qf));
                if constexpr (WriteDdr) {
                    *reinterpret_cast<HVX_UVector *>(dst0 + off) = Q6_Vsf_equals_Vqf32(r0_qf);
                    *reinterpret_cast<HVX_UVector *>(dst1 + off) = Q6_Vsf_equals_Vqf32(r1_qf);
                }
#else
                const HVX_Vector r0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(x0, m0), i0), wv), bv);
                const HVX_Vector r1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(x1, m1), i1), wv), bv);
                reinterpret_cast<HVX_Vector *>(tile_base + kt * 2048)[p] = Q6_Vhf_vcvt_VsfVsf(r0, r1);
                if constexpr (WriteDdr) {
                    *reinterpret_cast<HVX_UVector *>(dst0 + off) = r0;
                    *reinterpret_cast<HVX_UVector *>(dst1 + off) = r1;
                }
#endif
            }
        };
        if (aligned_in)
            run_loop([](const float *ptr) { return *reinterpret_cast<const HVX_Vector *>(ptr); });
        else
            run_loop([](const float *ptr) { return *reinterpret_cast<const HVX_UVector *>(ptr); });
        return true;
    }
}

} // namespace hexagon
} // namespace ftt
