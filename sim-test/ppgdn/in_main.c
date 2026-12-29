/* The vector work of sc3_pp_gdn_in.c, all shares; in_ref compares. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_gdn_layer.h"
#ifndef JUNK
#define JUNK 0x7E
#endif
#define A __attribute__((aligned(4096)))
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[]; static __fp16 y[(MM + 1) * 12288] A; static float ring[3 * 8192] A, b[(MM + 31) / 32 * 1024] A, g[(MM + 31) / 32 * 1024] A; static struct sc3_ppl o; static uint8_t vt[SC3_PPL_END + 128] A;
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static unsigned cleaned; int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t n, qurt_mem_cache_op_t o_, qurt_mem_cache_type_t t) { cleaned += n; return 0; }
#ifdef SC3_PP_INT
int sc3_qk_bytes_ok(uint32_t m, uint32_t K, uint32_t ord) { return m == 753u || (m == 762u && ord); } int sc3_ppx_ints(uint32_t m, uint32_t K, uint32_t R) { return m == 753u || m == 762u; }
#endif
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) {}
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; const uint8_t *p = kase; memcpy(ring, p, sizeof ring); p += sizeof ring; o.conv = (const float *)p; p += 131072; o.ba = (const uint16_t *)p; p += 262144; o.dt = (const float *)p; o.a = o.dt + 32; p += 256; memcpy(y, p, MM * 24576); memset(y + MM * 12288, 0x7E, 24576); o.bav = (__fp16 *)(p + MM * 24576);
    o.vtcm = vt; memset(vt, JUNK, sizeof vt); /* what an earlier request leaves: NaN in half precision; 0xFF in single, too */ memset(vt + (INL ? SC3_PPL_CV_END : SC3_PP_VEC * SC3_PPL_CONV_B), 0xA5, 128); o.vtcm_size = sizeof vt; const __fp16 *in = (const __fp16 *)p; unsigned long long spent = 0; o.M = MM; o.eps = 1e-6f; static uint8_t near_[7 * SC3_PPG_NEAR_B] __attribute__((aligned(128))); o.near = near_; o.ring = ring; o.qkvz = y; o.beta = b; o.d = g; unsigned long long t0 = hexagon_sim_read_pcycles(), t1, t2, t3; for (int t = 0; t < SC3_PP_VEC; t++) if (sc3_ppl_tiles(&o, t)) { printf("FAIL refused\n"); return 1; } t1 = hexagon_sim_read_pcycles();
#ifdef SC3_PP_INT /* the second matrix as bytes: every weight within a step, sums and scales as they say */
    { static uint8_t keep[262144] A; memcpy(keep, vt + SC3_PPL_BW, sizeof keep); for (int turned = 0; turned < 2; turned++) { o.in_mode = turned ? 762 : 753; for (int t = 0; t < SC3_PP_VEC; t++) if (sc3_ppl_tiles(&o, t)) { printf("FAIL refused\n"); return 1; }
        for (int r = 0; r < 64; r++) { double top = 0, bad_ = 0; static double got[2048]; memset(got, 0, sizeof got); double step[2]; for (int k = 0; k < 2048; k++) { uint32_t w = (uint32_t)o.ba[r * 2048 + k] << 16; float f; memcpy(&f, &w, 4); if (fabsf(f) > top) top = fabsf(f); }
            for (int dg = 0; dg < 2; dg++) { int32_t s1 = 0; const __fp16 *sc = (const __fp16 *)(vt + SC3_PPL_BB + 1024 + (2 * dg + r / 32) * 128); const uint32_t *bk = (const uint32_t *)(vt + SC3_PPL_BB + (2 * dg + r / 32) * 256); const int8_t *wt = (const int8_t *)vt + (dg ? SC3_PPX_FREE(1) : SC3_PPL_BW); step[dg] = sc[2 * (r % 32)] / 512.0;
                for (int k = 0; k < 2048; k++) { const int l = k % 32, q = turned ? l / 16 * 16 + l % 4 * 4 + l % 16 / 4 : l, v = wt[k / 32 * 2048 + r / 32 * 1024 + q / 4 * 128 + r % 32 * 4 + q % 4]; s1 += v; got[k] += v * step[dg]; if (v == -128) { printf("FAIL -128\n"); return 1; } }
                if (bk[r % 32] != 9u << 10 || (int32_t)bk[32 + r % 32] != (1 << 22) + (1 << 6) - 128 * s1 || sc[2 * (r % 32)] != sc[2 * (r % 32) + 1]) { printf("FAIL second matrix, digit %d: bank or scale of row %d\n", dg, r); return 1; } }
            for (int k = 0; k < 2048; k++) { uint32_t w = (uint32_t)o.ba[r * 2048 + k] << 16; float f; memcpy(&f, &w, 4); const double e = fabs(got[k] - f); if (e > bad_) bad_ = e; }
            if (bad_ > 1.2e-3 * top + 1e-9) { printf("FAIL second matrix as bytes: row %d order %d, off by %g of %g\n", r, turned, bad_, top); return 1; } } }
      memcpy(vt + SC3_PPL_BW, keep, sizeof keep); o.in_mode = 0; }
#endif
    if (INL) { /* the matrix's results as it leaves them, passes of 64 tokens, chunks of one head */
        struct sc3_ppx *m = &o.u.mat; m->vtcm = vt; m->M = MM; m->P = 64; m->np = (MM + 63) / 64; m->nc = 96; m->nt = 4; m->y = y; m->ys = 12288; m->nout = 64; m->arg = &o;
#ifdef SC3_PP_INT
        double big = 0; for (int i = 0; i < MM * 12288; i++) if (fabs((double)in[i]) > big) big = fabs((double)in[i]); m->ints = 1; const double unit = ldexp(1.0, (int)ceil(log2(big / 28000))); /* results in 16 bits: channel s's scale and token r's factor vary */
#endif
        memset(y, 0x55, MM * 24576);
        for (uint32_t c = 0; c < m->np * 96; c++) { const uint32_t q = c / 96, j = c % 96, n = MM - q * 64 < 64 ? MM - q * 64 : 64; HVX_Vector *d = (HVX_Vector *)(vt + SC3_PPX_OUT + c % SC3_PPX_NO * SC3_PPX_OUT_B); const __fp16 *x = in + (q * 64) * 12288 + j * 128;
            if (j >= 64) { for (uint32_t r = 0; r < n; r++) memcpy(y + (q * 64 + r) * 12288 + j * 128, x + r * 12288, 256); continue; }
            for (uint32_t r = 0; r < n; r += 2) for (uint32_t s = 0; s < 2; s++) { const HVX_Vector a = *(const HVX_UVector *)(x + r * 12288 + s * 64), b_ = r + 1 < n ? *(const HVX_UVector *)(x + (r + 1) * 12288 + s * 64) : Q6_V_vsplat_R(0x7E007E00); const HVX_VectorPair w_ = Q6_W_vshuff_VVR(b_, a, -2); HVX_Vector *e = d + (r / 32 * 4 + 2 * s) * 16 + r % 32 / 2; e[0] = Q6_V_lo_W(w_); e[16] = Q6_V_hi_W(w_); }
#ifdef SC3_PP_INT
            for (uint32_t i = 0; i < 128; i++) ((__fp16 *)(vt + SC3_PPX_SW(c)))[2 * i] = ((__fp16 *)(vt + SC3_PPX_SW(c)))[2 * i + 1] = (__fp16)(unit * (1 + 0.01 * (i % 50)) * 1024.0);
            for (uint32_t r = 0; r < n; r++) { const int e = (int)(r % 3) - 10; m->kf[SC3_PPX_KF(q)][r] = (uint16_t)(e << 10); uint16_t *e0 = (uint16_t *)d; for (uint32_t i = 0; i < 128; i++) { const double v = (double)x[r * 12288 + i] / ((double)((__fp16 *)(vt + SC3_PPX_SW(c)))[2 * i] * ldexp(1.0, e)); e0[(r / 32 * 4 + i / 32) * 1024 + r % 32 / 2 * 64 + i % 32 * 2 + (r & 1)] = (uint16_t)(32768 + (int)lrint(v)); } }
#endif
            const unsigned long long a0 = hexagon_sim_read_pcycles(); for (int t = (int)SC3_PP_VEC - 1; t >= 0; t--) sc3_ppl_conv_out(m, c, t); spent += hexagon_sim_read_pcycles() - a0; }
        o.last = m->np & 1; for (int t = 0; t < SC3_PP_VEC; t++) sc3_ppl_conv_end(&o, t); }
    else for (int t = 0; t < SC3_PP_VEC; t++) sc3_ppl_conv(&o, t);
    t2 = hexagon_sim_read_pcycles(); if (INL) t1 = t2 - spent; for (int t = 0; t < SC3_PP_VEC; t++) sc3_ppl_coef(&o, t); t3 = hexagon_sim_read_pcycles();
    for (int i = 0; i < 128; i++) if (vt[(INL ? SC3_PPL_CV_END : SC3_PP_VEC * SC3_PPL_CONV_B) + i] != 0xA5) { printf("FAIL wrote past the VTCM map\n"); return 1; }
    for (int i = 0; i < 128; i++) if (((uint8_t *)vt)[SC3_PPL_BO + i] != JUNK) { printf("FAIL tiles past their place\n"); return 1; }
    static float bad[32] A; memcpy(bad, o.a, 128); bad[31] = 0; o.a = bad; if (sc3_ppl_tiles(&o, 0) != -56) { printf("FAIL decay parameter accepted\n"); return 1; } for (int i = 0; i < 12288; i += 64) if (((uint16_t *)y)[MM * 12288 + i] != 0x7E7E) { printf("FAIL wrote past the end\n"); return 1; }
    FILE *f = fopen(CASE ".out" NAME, "wb"); fwrite(vt + SC3_PPL_BW, 1, 262144, f); fwrite(y, 24576, MM, f); fwrite(ring, 1, sizeof ring, f); for (int k = 0; k < 2; k++) for (int t = 0; t < MM; t++) for (int h = 0; h < 32; h++) fwrite((k ? g : b) + t / 32 * 1024 + h * 32 + t % 32, 4, 1, f); fclose(f); printf("all threads: tiles %llu cycles; a token: convolution %llu, beta and decay %llu\nDONE\n", INL ? 0ull : t1 - t0, (t2 - t1) / MM, (t3 - t2) / MM); return 0; }
