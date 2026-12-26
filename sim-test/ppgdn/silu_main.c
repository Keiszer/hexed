/* silu() of sc3_pp_gdn_in.c for every finite half, against the exact x / (1 + exp(-x)). */
#include <math.h>
#include <stdio.h>
#include <hexagon_standalone.h>
#include "sc3_pp_gdn_in.c"
int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t n, qurt_mem_cache_op_t o, qurt_mem_cache_type_t t) { return 0; }
static uint8_t tab[384] __attribute__((aligned(128)));
/* 2 n / (1 + exp(-g)) of 64 halves in single precision, in the lanes of Q6_Wsf_vcvt_Vhf. Twice, as 2^-14 is the smallest normal half. */
INL HVX_VectorPair gate2(HVX_Vector n, HVX_Vector g, const HVX_Vector *t) { return Q6_Wsf_vmpy_VhfVhf(n, Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(gate15(g, t)), Q6_Vh_vsplat_R(0x0400))); }
/* as the step did it until 2026-12-24, with gate2, for one vector */
static void before(HVX_Vector y[2], const HVX_Vector z[2], const HVX_Vector *t) { for (int k = 0; k < 2; k++) { const HVX_VectorPair r = gate2(z[k], z[k], t); y[k] = Q6_Vhf_vcvt_VsfVsf(MUL(Q6_V_lo_W(r), fl(0.5f)), MUL(Q6_V_hi_W(r), fl(0.5f))); } }
static double ga, at, small; static int n, bad;
static void all(int old, const HVX_Vector *t, HVX_Vector t2) { ga = at = small = 0; n = bad = 0;
    for (int b = 0; b < 65536; b += 128) { __fp16 x[128] __attribute__((aligned(128))), y[128] __attribute__((aligned(128))); for (int i = 0; i < 128; i++) ((uint16_t *)x)[i] = b + i; if (old) before((HVX_Vector *)y, (const HVX_Vector *)x, t); else silu((HVX_Vector *)y, (const HVX_Vector *)x, t, t2);
        for (int i = 0; i < 128; i++) { const double v = x[i]; if (((b + i) & 0x7C00) == 0x7C00) continue; n++; const double e = fabs(y[i] - v / (1 + exp(-v))); if (y[i] != y[i]) { bad++; continue; }
            if (fabs(v) < 1e-3) { if (e > small) small = e; } else if (e / fabs(v) > ga) ga = e / fabs(v), at = v; } } }
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; gate_table(tab); const HVX_Vector *t = (const HVX_Vector *)tab, t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), t[2]);
    all(1, t, t2); const double og = ga, os = small; const int on = bad; printf("before: error over |x| %.2e at %.4g, below 0.001 %.1e in all, %d not a number\n", ga, at, small, bad); all(0, t, t2);
    printf("%s %d halves, %d not a number; error over |x| %.2e at %.4g, below 0.001 %.1e in all\n", n == 63488 && !bad && !on && ga < 1.1e-3 && ga < 1.1 * og && small < 1.1 * os + 6.2e-5 ? "PASS" : "FAIL", n, bad, ga, at, small); return 0; /* 1.1e-3: 3.4e-4 of the table's end at 8, two roundings to halves */
}
