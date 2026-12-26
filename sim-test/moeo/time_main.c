/* Cycles of the pieces of the one-token MoE block, one thread, data in the cache: weight kernels by format, router strip, softmax share, choice, SwiGLU share, gate dot product.
 * The weights are random bytes: the time does not depend on them. */
#include <stdio.h>
#include <stdlib.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "../../candidate/engine/sc2/sc3_session_dsp/sc3_qwen4_moe_opt.c"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
#define AL __attribute__((aligned(4096)))
static uint8_t w[262144] AL, act[1u << 20] AL; static float x[2048] AL, y[2048] AL, z[2048] AL; static HVX_Vector out[64]; static struct sc3_moep_job J;
static unsigned long long now(void) { return hexagon_sim_read_pcycles(); }
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; uint32_t s = 1; for (unsigned i = 0; i < sizeof w / 4; i++) { s = s * 1664525u + 1013904223u; ((uint32_t *)w)[i] = s ^ s >> 15; } for (int i = 0; i < 2048; i++) { s = s * 1664525u + 1013904223u; x[i] = (float)(int32_t)s * 1e-9f; y[i] = x[i] * .5f; }
    static const uint32_t M[] = { 761, 762, 740, 745, 753, 649, 748 };
    for (int m = 0; m < 7; m++) { uint32_t b = 64u * sc3_qk_tile_bytes(M[m]); if (b > sizeof w) continue; if (sc3_qk_act(M[m], x, act, 0, 8)) printf("act?\n"); unsigned long long a[3], t;
        for (int k = 0; k < 2; k++) { t = now(); sc3_qk_strips(M[m], w, act, 2048, 1, out); a[0] = now() - t; } for (int k = 0; k < 2; k++) { t = now(); sc3_qk_strips(M[m], w, act, 512, 4, out); a[1] = now() - t; } t = now(); sc3_qk_act(M[m], x, act, 0, 1); a[2] = now() - t;
        printf("CYC %u: %u B a tile; strip of 64 tiles %.1f a tile, four strips of 16 tiles %.1f a tile; staging 256 inputs %llu\n", (unsigned)M[m], (unsigned)sc3_qk_tile_bytes(M[m]), a[0] / 64.0, a[1] / 64.0, a[2]); }
    unsigned long long t; for (int k = 0; k < 2; k++) { t = now(); out[0] = strip_701(w, act); t = now() - t; } printf("CYC router strip %.1f a tile\n", t / 64.0);
    { static uint16_t bw[65536] AL; for (int i = 0; i < 65536; i++) { const float f = x[(i * 7) & 2047]; uint32_t u; memcpy(&u, &f, 4); bw[i] = u >> 16; } sc3_qk_act(701u, x, act, 0, 8); float r[32] AL, g[32] AL; *(HVX_Vector *)r = strip_701((uint8_t *)bw, act); for (int k = 0; k < 2; k++) { t = now(); out[1] = sc3_bf16_strip_fast((uint8_t *)bw, act, 2048); t = now() - t; } *(HVX_Vector *)g = out[1];
      double wo = 0, wn = 0; for (int i = 0; i < 32; i++) { double s = 0, n = 0; for (int c = 0; c < 2048; c++) { const uint32_t u = (uint32_t)bw[c / 32 * 1024 + (c % 32) * 32 + i] << 16; float f; memcpy(&f, &u, 4); s += (double)f * x[c]; n += fabs((double)f * x[c]); } wo = fmax(wo, fabs(r[i] - s) / n); wn = fmax(wn, fabs(g[i] - s) / n); }
      printf("CYC with four sums %.1f a tile; %s: largest error %.1e of the terms' size (one chain %.1e)\n", t / 64.0, wn < 1e-6 ? "PASS" : "FAIL", wn, wo); }
    static struct sc3_moeo o; static float probs[256] AL, lg[256] AL; for (int i = 0; i < 256; i++) lg[i] = x[i] * 2; J.logits = lg; o.j = &J; o.probs = probs; for (int k = 0; k < 2; k++) for (uint32_t i = 0; i < 8; i++) { t = now(); exp_share(&o, i); t = now() - t; } printf("CYC softmax share of a thread %llu\n", t);
    uint32_t ids[8]; float wt[8]; for (int k = 0; k < 2; k++) { t = now(); sc3_moeo_select(probs, ids, wt); t = now() - t; } printf("CYC choice %llu\n", t);
    for (int k = 0; k < 2; k++) { t = now(); sc3_moeo_pick(lg, ids, wt); t = now() - t; } printf("CYC route with vectors %llu\n", t);
    for (int k = 0; k < 2; k++) { t = now(); elem_swiglu(x, y, z, 256); t = now() - t; } printf("CYC SwiGLU of 256 %llu\n", t);
    { static float a[2048] AL, b[2048] AL; double w = 0; for (int i = 0; i < 2048; i++) { a[i] = x[i] * (i % 3 ? 4.0f : 30.0f); } a[5] = 0; a[6] = -200; a[7] = 200; for (int k = 0; k < 2; k++) { t = now(); for (int v = 0; v < 8; v += 4) swiglu4((HVX_Vector *)a + v, (HVX_Vector *)y + v, (HVX_Vector *)b + v); t = now() - t; }
      for (int v = 0; v < 64; v += 4) swiglu4((HVX_Vector *)a + v, (HVX_Vector *)y + v, (HVX_Vector *)b + v); double top = 0; for (int i = 0; i < 2048; i++) { const double r = (double)a[i] * y[i] / (1 + exp(-(double)a[i])); w = fmax(w, fabs(b[i] - r) / (fabs(r) + 1e-4 * fabs((double)y[i]))); }
      printf("CYC SwiGLU four at a time %llu; %s: largest error %.1e\n", t, w < 2e-5 ? "PASS" : "FAIL", w); }
    for (int k = 0; k < 2; k++) { t = now(); float d = 0; for (uint32_t i = 0; i < 2048; i++) d = Q6_R_sfmpyacc_RR(d, x[i], y[i]); z[0] = d; t = now() - t; } printf("CYC gate dot product %llu\n", t);
    printf("DONE\n"); return 0;
}
