/* A whole attention layer with its real matrices for 1 to 8 tokens: SC3_FEW_ATT on (strips by thread, sc3_pp_mat_few.h) against off, byte for byte, in several orders of the threads, before and
 * past the 2,048 positions where lists begin (LISTS). The matrix unit's products are software. Transfers may read inputs only after they were written back from the cache. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_fa.h"
#include "sc3_pp_small.h"
#define A __attribute__((aligned(4096)))
#define SEQ 128
#define IN(name, file) asm(".section .rodata\n.p2align 12\n.globl " #name "\n" #name ":\n.incbin \"" file "\"\n.previous\n"); extern const uint8_t name[];
IN(w_q, "att-q.bin") IN(w_k, "att-k.bin") IN(w_v, "att-v.bin") IN(w_o, "att-o.bin")
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
#define MAXM 8
#ifndef KIND /* SC3_KV_TYPES: the cache in 5 or 4 bits */
#define KIND 0u
#endif
static uint8_t vt[0x800000 + 128] A, work[SC3_PPA_WORK(MAXM, 0) + 128] A, near_[7 * SC3_PPA_NEAR_B] A, kc[2 * SEQ * 288] A, vc[2 * SEQ * 288] A, kc0[sizeof kc], vc0[sizeof vc], kc1[sizeof kc], vc1[sizeof vc]; static __fp16 x[MAXM * 2048] A, y[MAXM * 2048 + 64] A, y1[MAXM * 2048] A; static float qn[256] A, kn[256] A, rope[MAXM * 64] A; static struct sc3_ppa o; static unsigned long long soft; static uint32_t now;
/* transfers; dirty: what this step wrote through the cache and nobody wrote back */
static struct { uint8_t *d; const uint8_t *s; size_t n, ss, ds, c; } fq[8][256]; static dma_ring rg[8]; static int looks[8], early; static int64_t xback, gback; static unsigned tail_[8], head_[8];
bool sim_push2(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n, size_t ss, size_t ds, size_t c) { const int i = (int)(r - rg); const unsigned k = head_[i]++ % 256; if (head_[i] - tail_[i] > 255) { printf("FAIL ring full\n"); exit(9); } const uint8_t *p = (const uint8_t *)(uintptr_t)s;
    if (p >= (const uint8_t *)x && p < (const uint8_t *)x + sizeof x && !xback) early |= 1; if (p >= (const uint8_t *)o.gated && p < (const uint8_t *)o.gated + o.M * 8192u && !gback) early |= 2;
    fq[i][k].d = (uint8_t *)(uintptr_t)d; fq[i][k].s = p; fq[i][k].n = n; fq[i][k].ss = ss; fq[i][k].ds = ds; fq[i][k].c = c; for (size_t j = 0; j < c; j++) memset(fq[i][k].d + j * ds, 0x7F, n); return true; }
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { return sim_push2(r, d, s, n, n, n, 1); }
int sim_pop(dma_ring *r, uint64_t us) { const int i = (int)(r - rg); if (head_[i] == tail_[i]) return 0; const unsigned k = tail_[i]++ % 256; for (size_t j = 0; j < fq[i][k].c; j++) memcpy(fq[i][k].d + j * fq[i][k].ds, fq[i][k].s + j * fq[i][k].ss, fq[i][k].n); looks[i] = 0; return 1; }
int sim_landed(dma_ring *r) { return ++looks[r - rg] > 2; } int sim_pop_few(dma_ring *r) { return sim_pop(r, 0) ? 0 : -41; } unsigned int sim_dmpoll(void) { return 0; }
int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t n, qurt_mem_cache_op_t op, qurt_mem_cache_type_t ty) { const uint8_t *p = (const uint8_t *)(uintptr_t)a; if (p == (const uint8_t *)x && n >= o.M * 4096u) xback = 1; if (p == (const uint8_t *)o.gated && n >= o.M * 8192u) { gback = 1; for (int t = 0; t < 8; t++) if (o.th[t].phase < SC3_PPA_ATT && !o.th[t].there) early |= 4; } return 0; }
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { const unsigned long long t0 = hexagon_sim_read_pcycles(); if (*(const uint32_t *)scl != 0x3C00u) { printf("FAIL scale\n"); exit(9); }
    for (uint32_t m = 0; m < mt; m++) for (uint32_t r = 0; r < 32; r++) for (uint32_t n = 0; n < nt; n++) { const uint16_t *a = (const uint16_t *)(act + m * kt * 2048) + r / 2 * 64 + (r & 1); __fp16 *q = (__fp16 *)(out + (m * nt + n) * 2048) + r / 2 * 64 + (r & 1); float f[32] __attribute__((aligned(128))); HVX_Vector s = Q6_V_vzero(); const HVX_Vector *v = (const HVX_Vector *)(w + n * kt * 2048);
        if (r < now) for (uint32_t k = 0; k < kt; k++) for (int c = 0; c < 16; c++) s = Q6_Vsf_vdmpyacc_VsfVhfVhf(s, v[k * 16 + c], Q6_V_vsplat_R(a[k * 1024 + 4 * c] | (uint32_t)a[k * 1024 + 4 * c + 2] << 16));
        *(HVX_Vector *)f = s; for (int j = 0; j < 32; j++) q[2 * j] = (__fp16)f[j]; }
    soft += hexagon_sim_read_pcycles() - t0; }
static uint32_t twice_clipped[2];
#define INT_TWICE
#define INT_ROWS now
#define INT_SKIP(kt, row, strip) ((row) >= now)
#include "../hmx_int_soft.h"
extern uint32_t sc3_few_off; uint32_t sc3_few_off;
static uint32_t rnd(void) { static uint32_t s = 7; s = s * 1103515245u + 12345u; return s >> 16; }
static int go(uint32_t order) { uint32_t done = 0, idle = 0, t = order == 1 ? 7 : 0, s = order * 77777u; int rc;
    while (done != 255u) { rc = 0; if (!(done >> t & 1)) rc = sc3_ppa_poll(&o, rg + t, t); if (rc < 0) return rc; if (rc == 2) done |= 1u << t; idle = rc ? 0 : idle + 1; if (idle > 4000) { printf("FAIL no thread can go on\n"); return -99; }
        if (order == 0) t = (t + 1) % 8; else if (order == 1) t = (t + 7) % 8; else if (order == 2) { if (rc != 1) t = (t + 3) % 8; } else { s = s * 1103515245u + 12345u; t = s >> 16 & 7; } }
    return 0; }
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; int fails = 0; for (uint32_t i = 0; i < MAXM * 2048; i++) x[i] = (__fp16)(((int)(rnd() % 2001) - 1000) * 1e-3f * (i % 97 ? 1.0f : 6.0f)); for (int i = 0; i < 256; i++) { qn[i] = 0.9f + i * 1e-3f; kn[i] = 1.1f - i * 1e-3f; } for (int i = 0; i < MAXM * 64; i++) rope[i] = i % 64 < 32 ? 0.8f : 0.6f;
    for (int i = 0; i < 2 * SEQ; i++) { for (int j = 0; j < 256; j++) { kc0[i * 288 + j] = (uint8_t)(int8_t)((int)(rnd() % 255) - 127); vc0[i * 288 + j] = (uint8_t)(int8_t)((int)(rnd() % 255) - 127); } for (int j = 0; j < 8; j++) ((float *)(kc0 + i * 288 + 256))[j] = 1e-3f, ((float *)(vc0 + i * 288 + 256))[j] = 2e-3f; }
    for (int m = 0; KIND && m < 2; m++) { const uint32_t t = m ? SC3_KV_V(KIND) : SC3_KV_K(KIND); uint8_t *c = m ? vc0 : kc0; static uint8_t was[sizeof kc0]; static float r[256] A; if (!t) continue; memcpy(was, c, sizeof was); memset(c, 0x7E, sizeof kc0);
        for (int h = 0; h < 2; h++) for (int p = 0; p < POS; p++) { const uint8_t *q = was + (h * SEQ + p) * 288; for (int j = 0; j < 256; j++) r[j] = (int8_t)q[j] * ((const float *)(const void *)(q + 256))[j / 32]; sc3_kv_store(t, r, c + h * sc3_kv_plane(t, SEQ), (uint32_t)p); } }
    static const uint32_t ms[] = { TOKENS };
    for (uint32_t c = 0; c < sizeof ms / sizeof ms[0]; c++) for (int k = -1; k < 3; k++) { const uint32_t M = now = ms[c], order = k < 0 ? 0u : (uint32_t)k + 1u + (k == 2) * M; memset(&o, 0, sizeof o); memset(vt, 0x7E, sizeof vt); memset(work, 0x7E, sizeof work); memset(y, 0x7E, sizeof y); memcpy(kc, kc0, sizeof kc); memcpy(vc, vc0, sizeof vc); memset(head_, 0, sizeof head_); memset(tail_, 0, sizeof tail_); xback = gback = 0; early = 0;
        o.vtcm = vt; o.vtcm_size = 0x800000; o.M = M; o.pos = POS; o.seq_max = SEQ; o.x = x; o.y = y; o.eps = 1e-6f; o.scale = 0.0625f; o.k_cache = kc; o.v_cache = vc; o.kinds = KIND; o.near = near_; o.work = work; o.q_norm = qn; o.k_norm = kn; o.rope = rope; o.w[0] = (uint64_t)(uintptr_t)w_q; o.w[1] = (uint64_t)(uintptr_t)w_k; o.w[2] = (uint64_t)(uintptr_t)w_v; o.w[3] = (uint64_t)(uintptr_t)w_o; o.mode[0] = 752u; o.mode[1] = o.mode[2] = 701u; o.mode[3] = 753u;
#if LISTS
        static uint32_t list[MAXM * 512] A; for (uint32_t t = 0; t < M; t++) for (uint32_t i = 0; i < LISTS; i++) list[t * 512 + i] = i + (i >= LISTS / 2u) + 3u * (t & 1u) * (i + 1u == LISTS); o.list = list;
#endif
        sc3_few_off = k < 0 ? SC3_FEW_ATT : 0u; if (sc3_ppa_reset(&o)) { printf("FAIL reset\n"); return 1; } if (o.few_on != (k >= 0)) { printf("FAIL which way\n"); return 1; }
#ifdef BADX
        x[(M - 1) * 2048 + 700] = BADX;
#endif
        const int rc = go(order);
#ifdef BADX
        if (rc != -55) { printf("FAIL not refused: %d\n", rc); fails++; } continue;
#endif
        if (rc) { printf("FAIL rc %d\n", rc); return 1; } for (int t = 0; t < 8; t++) if (head_[t] != tail_[t]) { printf("FAIL transfers left\n"); fails++; }
        if (early) { printf("FAIL %u tokens: inputs not written back before their transfer (%d)\n", M, early); fails++; }
        for (int i = 0; i < 64; i++) if (((uint16_t *)y)[M * 2048 + i] != 0x7E7E) { printf("FAIL wrote past the result\n"); fails++; break; } for (int i = 0; i < 128; i++) if (vt[0x800000 + i] != 0x7E) { printf("FAIL wrote past the map\n"); fails++; break; }
        if (k < 0) { memcpy(y1, y, sizeof y1); memcpy(kc1, kc, sizeof kc); memcpy(vc1, vc, sizeof vc); float s = 0; for (uint32_t i = 0; i < M * 2048; i++) s += (float)y[i] * y[i]; printf("PART %u tokens: mean square %.3e\n", M, s / (M * 2048)); if (!(s > 0 && s < 1e12f)) { printf("FAIL no numbers\n"); fails++; } continue; }
        if (memcmp(y1, y, M * 4096u) || memcmp(kc1, kc, sizeof kc) || memcmp(vc1, vc, sizeof vc)) { printf("FAIL %u tokens, order %u: other bytes (y %d, keys %d, values %d)\n", M, order, memcmp(y1, y, M * 4096u) != 0, memcmp(kc1, kc, sizeof kc) != 0, memcmp(vc1, vc, sizeof vc) != 0); fails++; } }
    printf("%s\n", fails ? "FAIL" : "PASS"); return fails != 0; }
