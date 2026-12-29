/* Every floating point instruction that a DSP before v79 lacks, on the same inputs: prints one line of results a vector. ops.py compares the versions. */
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "hexagon_standalone.h"
static uint32_t s = 7; static uint32_t rnd(void) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static void show(const char *n, int k, HVX_Vector v) { uint32_t w[32] __attribute__((aligned(128))); *(HVX_Vector *)w = v; printf("%s %d", n, k); for (int i = 0; i < 32; i++) printf(" %08x", (unsigned)w[i]); printf("\n"); }
static void two(const char *n, int k, HVX_VectorPair p) { char m[32]; snprintf(m, sizeof m, "%s.lo", n); show(m, k, Q6_V_lo_W(p)); snprintf(m, sizeof m, "%s.hi", n); show(m, k, Q6_V_hi_W(p)); }
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; static uint32_t a[32] __attribute__((aligned(128))), b[32] __attribute__((aligned(128))); static uint16_t x[64] __attribute__((aligned(128))), y[64] __attribute__((aligned(128))), z[64] __attribute__((aligned(128)));
    for (int k = 0; k < 24; k++) { /* sf: exponents within 2^+-span; hf: normal numbers whose products stay in range; some zeros */
        const int span = k < 12 ? 8 : 30;
        for (int i = 0; i < 32; i++) { a[i] = (rnd() & 0x807FFFFFu) | (uint32_t)(127 - span + (int)(rnd() % (2u * span))) << 23; b[i] = (rnd() & 0x807FFFFFu) | (uint32_t)(127 - span + (int)(rnd() % (2u * span))) << 23; if (rnd() % 16u == 0) a[i] = 0; }
        for (int i = 0; i < 64; i++) { x[i] = (uint16_t)((rnd() & 0x83FFu) | (12u + rnd() % 8u) << 10); y[i] = (uint16_t)((rnd() & 0x83FFu) | (12u + rnd() % 8u) << 10); z[i] = (uint16_t)((rnd() & 0x83FFu) | (13u + rnd() % 17u) << 10); if (rnd() % 16u == 0) x[i] = 0; if (k >= 18 && rnd() % 2u) x[i] = (uint16_t)(rnd() & 0x83FFu); } /* the last six: halves below 2^-14, too */
        const HVX_Vector A = *(HVX_Vector *)a, B = *(HVX_Vector *)b, X = *(HVX_Vector *)x, Y = *(HVX_Vector *)y, Z = *(HVX_Vector *)z;
        show("in.a", k, A); show("in.b", k, B); show("in.x", k, X); show("in.y", k, Y);
        show("sf.add", k, Q6_Vsf_vadd_VsfVsf(A, B)); show("sf.sub", k, Q6_Vsf_vsub_VsfVsf(A, B)); show("sf.mpy", k, Q6_Vsf_vmpy_VsfVsf(A, B)); show("sf.max", k, Q6_Vsf_vfmax_VsfVsf(A, B)); show("sf.min", k, Q6_Vsf_vfmin_VsfVsf(A, B)); show("sf.abs", k, Q6_Vsf_vabs_Vsf(A));
        show("hf.mpy", k, Q6_Vhf_vmpy_VhfVhf(X, Y)); show("hf.add", k, Q6_Vhf_vadd_VhfVhf(X, Y)); show("hf.sub", k, Q6_Vhf_vsub_VhfVhf(X, Y)); show("hf.max", k, Q6_Vhf_vfmax_VhfVhf(X, Y)); show("hf.min", k, Q6_Vhf_vfmin_VhfVhf(X, Y)); show("hf.fromint", k, Q6_Vhf_vcvt_Vh(X)); show("i16.fromhf", k, Q6_Vh_vcvt_Vhf(Z)); { static uint16_t t[64] __attribute__((aligned(128))); /* halves of odd and even numbers, both signs, small, and beyond 16 bits */
            for (int i = 0; i < 64; i++) { const union { __fp16 f; uint16_t u; } c = { .f = (__fp16)(((int)(rnd() % 1023u) - 511) + 0.5f) }; t[i] = i % 8 == 7 ? (uint16_t)(rnd() & 0x83FFu) : i % 8 == 6 ? (uint16_t)(0x7800u | (rnd() & 0x83FFu)) : c.u; } show("i16.ties", k, Q6_Vh_vcvt_Vhf(*(HVX_Vector *)t)); }
        two("sf.wmpy", k, Q6_Wsf_vmpy_VhfVhf(X, Y)); two("sf.wmpyacc", k, Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_W_vcombine_VV(B, A), X, Y)); two("sf.widen", k, Q6_Wsf_vcvt_Vhf(X)); show("sf.vdpa", k, Q6_Vsf_vdmpyacc_VsfVhfVhf(B, X, Y));
        const HVX_Vector sm = Q6_V_vsplat_R(0x3A800000); show("hf.narrow", k, Q6_Vhf_vcvt_VsfVsf(k < 12 ? A : Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vfmin_VsfVsf(A, Q6_V_vsplat_R(0x49000000)), sm), k < 12 ? B : Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(B, 17))));
        show("i32.fromsf", k, Q6_Vw_equals_Vsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(A, 12)), Q6_V_vsplat_R(0x3F000000)))); show("sf.fromint", k, Q6_Vsf_equals_Vw(A));
    }
    printf("OPS_DONE\n"); return 0;
}
