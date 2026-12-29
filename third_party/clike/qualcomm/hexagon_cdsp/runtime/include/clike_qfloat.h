#pragma once
// Map IEEE-float HVX intrinsics onto the qfloat instructions available on QCS8550.
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <hexagon_protos.h>

static inline HVX_Vector clike_qf32(HVX_Vector v) { return Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vzero()); }

static inline HVX_Vector clike_sf_add(HVX_Vector a, HVX_Vector b) { return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b)); }
static inline HVX_Vector clike_sf_sub(HVX_Vector a, HVX_Vector b) { return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b)); }
static inline HVX_Vector clike_sf_mpy(HVX_Vector a, HVX_Vector b) { return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b)); }
static inline HVX_Vector clike_hf_add(HVX_Vector a, HVX_Vector b) { return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a, b)); }
static inline HVX_Vector clike_hf_sub(HVX_Vector a, HVX_Vector b) { return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(a, b)); }
static inline HVX_Vector clike_hf_mpy(HVX_Vector a, HVX_Vector b) { return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a, b)); }

static inline HVX_VectorPair clike_hf_to_sf(HVX_Vector v) {
    const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v, Q6_Vh_vsplat_R(0x3c00));
    return Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)));
}
static inline HVX_Vector clike_sf_to_hf(HVX_Vector u, HVX_Vector v) {
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(clike_qf32(v), clike_qf32(u)));
}

#undef Q6_Vsf_vadd_VsfVsf
#undef Q6_Vsf_vsub_VsfVsf
#undef Q6_Vsf_vmpy_VsfVsf
#undef Q6_Vhf_vadd_VhfVhf
#undef Q6_Vhf_vsub_VhfVhf
#undef Q6_Vhf_vmpy_VhfVhf
#undef Q6_Wsf_vcvt_Vhf
#undef Q6_Vhf_vcvt_VsfVsf
#undef Q6_Vhf_vcvt_Vh
#define Q6_Vsf_vadd_VsfVsf(a, b) clike_sf_add(a, b)
#define Q6_Vsf_vsub_VsfVsf(a, b) clike_sf_sub(a, b)
#define Q6_Vsf_vmpy_VsfVsf(a, b) clike_sf_mpy(a, b)
#define Q6_Vhf_vadd_VhfVhf(a, b) clike_hf_add(a, b)
#define Q6_Vhf_vsub_VhfVhf(a, b) clike_hf_sub(a, b)
#define Q6_Vhf_vmpy_VhfVhf(a, b) clike_hf_mpy(a, b)
#define Q6_Wsf_vcvt_Vhf(v) clike_hf_to_sf(v)
#define Q6_Vhf_vcvt_VsfVsf(u, v) clike_sf_to_hf(u, v)
#define Q6_Vhf_vcvt_Vh(v) Q6_Vhf_equals_Vh(v)
