/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once
// QCS8550 (Hexagon v73 without IEEE-float HVX arithmetic) compatibility layer.
// Force-included when building with FLAGMEGA_HEXAGON_NOIEEE=1 (-mhvx-qfloat -mno-hvx-ieee-fp).
// Every IEEE-float HVX arithmetic/conversion intrinsic is mapped to instructions that
// QCS8550 cDSP executes (qfloat Vqf32/Vqf16, integer HVX, Vsf<->Vw, Vhf=Vh, vmax/vmin).
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <hexagon_protos.h>

static inline HVX_Vector ftt_noieee_sf_add(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}
static inline HVX_Vector ftt_noieee_sf_sub(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}
static inline HVX_Vector ftt_noieee_sf_mpy(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}
// Fast hf -> sf via Wqf32_vmpy(v, 1.0h): 3 instructions, max_rel = 1.19e-7 across all 65536 FP16 values,
// exact 0 and subnormals, same lane order (lo = even halves, hi = odd halves) as Q6_Wsf_vcvt_Vhf.
static inline HVX_VectorPair ftt_noieee_wsf_vcvt_vhf(HVX_Vector v) {
    const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v, Q6_Vh_vsplat_R(0x3c00));
    return Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)));
}
// vcvt hf.sf(Vu, Vv): even halves from Vu, odd halves from Vv.
static inline HVX_Vector ftt_noieee_vhf_vcvt_vsfvsf(HVX_Vector u, HVX_Vector v) {
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vzero()),
                                                Q6_Vqf32_vadd_VsfVsf(u, Q6_V_vzero())));
}
static inline HVX_Vector ftt_noieee_vhf_vcvt_vh(HVX_Vector v) { return Q6_Vhf_equals_Vh(v); }
static inline HVX_Vector ftt_noieee_vhf_vmpy(HVX_Vector a, HVX_Vector b) {
    return Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(a, b));
}
static inline HVX_Vector ftt_noieee_vhf_vsub(HVX_Vector a, HVX_Vector b) {
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(a, b));
}
static inline HVX_Vector ftt_noieee_vhf_vadd(HVX_Vector a, HVX_Vector b) {
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a, b));
}

#ifndef FTT_NOIEEE_NO_OVERRIDE
#undef Q6_Vsf_vadd_VsfVsf
#undef Q6_Vsf_vsub_VsfVsf
#undef Q6_Vsf_vmpy_VsfVsf
#undef Q6_Wsf_vcvt_Vhf
#undef Q6_Vhf_vcvt_VsfVsf
#undef Q6_Vhf_vcvt_Vh
#undef Q6_Vhf_vmpy_VhfVhf
#undef Q6_Vhf_vsub_VhfVhf
#undef Q6_Vhf_vadd_VhfVhf
#define Q6_Vsf_vadd_VsfVsf(a, b) ftt_noieee_sf_add(a, b)
#define Q6_Vsf_vsub_VsfVsf(a, b) ftt_noieee_sf_sub(a, b)
#define Q6_Vsf_vmpy_VsfVsf(a, b) ftt_noieee_sf_mpy(a, b)
#define Q6_Wsf_vcvt_Vhf(v) ftt_noieee_wsf_vcvt_vhf(v)
#define Q6_Vhf_vcvt_VsfVsf(u, v) ftt_noieee_vhf_vcvt_vsfvsf(u, v)
#define Q6_Vhf_vcvt_Vh(v) ftt_noieee_vhf_vcvt_vh(v)
#define Q6_Vhf_vmpy_VhfVhf(a, b) ftt_noieee_vhf_vmpy(a, b)
#define Q6_Vhf_vsub_VhfVhf(a, b) ftt_noieee_vhf_vsub(a, b)
#define Q6_Vhf_vadd_VhfVhf(a, b) ftt_noieee_vhf_vadd(a, b)
#endif
