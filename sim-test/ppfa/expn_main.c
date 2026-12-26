/* expn of sc3_pp_fa.c: exp(v - top) for halves against exact values (Taylor by libm of the simulator), several tops */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "sc3_pp_fa.h"
#include "sc3_pp_hvx.h"
#include "expn.inc"
#include <hexagon_standalone.h>
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; static const float T[] = { 16.4f, 0.37f, 3.1f, -2.6f, 45.0f, 0.0f }; int bad = 0; static __fp16 v[64] __attribute__((aligned(128))), w[64] __attribute__((aligned(128))), tv[64] __attribute__((aligned(128)));
    for (int t = 0; t < 6; t++) { const __fp16 top = T[t]; double rel = 0, ab = 0, at = 0, aa = 0, low = 0, al = 0; for (int i = 0; i < 64; i++) tv[i] = top;
        for (int k = 0; k < 400; k++) { for (int i = 0; i < 64; i++) v[i] = (__fp16)((float)top - (k * 64 + i) * (k * 64 + i) * 4e-8f); *(HVX_Vector *)w = expn(*(HVX_Vector *)v, *(HVX_Vector *)tv);
            for (int i = 0; i < 64; i++) { const double d = (double)top - (double)v[i], e = exp(-d), x = (double)w[i], q = fabs(x - e); if (d < 9.0 && q / e > rel) { rel = q / e; at = d; } if (q > ab) { ab = q; aa = d; } if (d >= 9.0 && q > low) { low = q; al = d; } } }
        const int f = rel > 1.2e-2 || ab > 1e-3 || low > 1.2e-6; bad |= f; printf("top %.2f: worst relative %.2e at %.3f, absolute %.2e at %.3f, small ones %.1e at %.3f%s\n", (double)top, rel, at, ab, aa, low, al, f ? "  TOO MUCH" : ""); }
    for (int i = 0; i < 64; i++) { v[i] = -16384; tv[i] = i & 1 ? 16.f : 16384.f; } *(HVX_Vector *)w = expn(*(HVX_Vector *)v, *(HVX_Vector *)tv); for (int i = 0; i < 64; i++) if (w[i] != 0) { bad = 1; printf("hidden position weighs %g\n", (double)w[i]); break; }
    printf("%s\n", bad ? "FAIL" : "PASS"); return 0; }
