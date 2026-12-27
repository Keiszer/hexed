/* sc3_pp_hc_few.inc, the mix for up to 8 tokens: byte-equal with the way for whole batches and within its limits of the exact result, for every number of tokens in TOKENS and
 * several orders of the threads. The matrix unit's products are software, transfers deliver junk until they are waited for. The case has MM tokens; fewer are its first ones. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.h"
#include "sc3_pp_hc.h"
#ifdef QUICK
#include <stddef.h>
#include "sc3_pp_small.h"
uint32_t sc3_few_off;
#endif
#define A __attribute__((aligned(4096)))
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static unsigned long long soft, busy; /* cycles of the stand-ins for transfers and products; of the vector threads without them */
static struct { uint8_t *d; const uint8_t *s; uint32_t n, ss, ds, c; } fq[8][64]; static dma_ring rg[8]; static int ring_of(dma_ring *r) { return (int)(r - rg); }
bool sim_push2(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n, size_t ss, size_t ds, size_t c) { const unsigned long long t0 = hexagon_sim_read_pcycles(); const int i = ring_of(r), k = r->push_idx & 63; if (((k + 1) & 63) == r->pop_idx) { printf("FAIL ring full\n"); exit(9); }
    fq[i][k].d = (uint8_t *)(uintptr_t)d; fq[i][k].s = (const uint8_t *)(uintptr_t)s; fq[i][k].n = n; fq[i][k].ss = ss; fq[i][k].ds = ds; fq[i][k].c = c; for (size_t j = 0; j < c; j++) memset(fq[i][k].d + j * ds, 0x7F, n); r->push_idx = (r->push_idx + 1) & 63; soft += hexagon_sim_read_pcycles() - t0; return true; }
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { return sim_push2(r, d, s, n, n, n, 1); }
int sim_pop(dma_ring *r, uint64_t us) { if (r->push_idx == r->pop_idx) return 0; const unsigned long long t0 = hexagon_sim_read_pcycles(); const int i = ring_of(r), k = r->pop_idx; for (uint32_t j = 0; j < fq[i][k].c; j++) memcpy(fq[i][k].d + j * fq[i][k].ds, fq[i][k].s + j * fq[i][k].ss, fq[i][k].n); r->pop_idx = (r->pop_idx + 1) & 63; soft += hexagon_sim_read_pcycles() - t0; return 1; } unsigned int sim_dmpoll(void) { return 0; }
static uint32_t looks[8], slow_; int sim_landed(dma_ring *r) { const int i = ring_of(r); if (r->push_idx == r->pop_idx) { printf("FAIL looks for nothing\n"); exit(9); } if (looks[i]++ < slow_ * (1u + (i == 3))) return 0; looks[i] = 0; return 1; } /* thread 3's come later */
static uint8_t vt[SC3_PPH_VTCM + 128] A, keep[SC3_PPH_KEEP_B + 128] A; static float res[MM * 8192] A, inj[MM * 32] A, res0[MM * 8192] A, inj0[MM * 32] A; static __fp16 y[MM * 2048] A, x[MM * 2048 + 64] A, x0[MM * 2048] A; static struct sc3_pph o; static uint32_t now;
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { printf("FAIL half-precision product\n"); exit(9); }
#define INT_SKIP(kt, row, strip) ((row) >= now || ((kt) == 256 && (strip) == 9))
#include "../hmx_int_soft.h"
static double rel(const float *a, const float *e, int n) { double p = 0, q = 0; for (int i = 0; i < n; i++) { const double d = (double)a[i] - e[i]; p += d * d; q += (double)e[i] * e[i]; } const double r = sqrt(p / q); return r < 1e9 ? r : 1e9; }
/* order: 0 the threads by turns, 1 backwards, 2 one thread as long as it can go on, 3 and more by chance */
static int go(uint32_t order, unsigned *steps) { uint32_t done = 0, idle = 0, t = 0, s = order * 77777u; int rc = 0; *steps = 0;
    while (done != 255u) { if (done >> t & 1) rc = 0; else { const unsigned long long a = hexagon_sim_read_pcycles(), s1 = soft; rc = sc3_pph_poll(&o, rg + t, t); if (t < 7) busy += hexagon_sim_read_pcycles() - a - (soft - s1); ++*steps; }
        if (rc < 0) return rc; if (rc == 2) done |= 1u << t; idle = rc ? 0 : idle + 1; if (idle > 400) { printf("FAIL no thread can go on\n"); return -99; }
        if (order == 0) t = (t + 1) % 8; else if (order == 1) t = (t + 7) % 8; else if (order == 2) { if (rc != 1) t = (t + 3) % 8; } else { s = s * 1103515245u + 12345u; t = s >> 16 & 7; } }
    return 0; }
int main(void) {
    const uint8_t *w = kase + 4096; const float *r0 = (const float *)(w + 2654208 + 32768 + 2228224), *y0 = r0 + MM * 8192, *i0 = y0 + MM * 2048, *re = i0 + MM * 32, *ie = re + MM * 8192, *xe = ie + MM * 32; int fails = 0; unsigned steps;
    if (*(const uint32_t *)kase != MM) { printf("FAIL case\n"); return 1; } SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (uint32_t i = 0; i < MM * 2048; i++) y[i] = (__fp16)y0[i]; memset(vt, 0xFF, SC3_PPH_VTCM); memset(vt + SC3_PPH_VTCM, 0xA5, 128); memset(keep, 0xA5, sizeof keep);
    o.vtcm = vt; o.vtcm_size = SC3_PPH_VTCM; o.down = w; o.gamma = (const float *)(w + 2654208); o.up = w + 2654208 + 32768; o.groups = 9; o.up_mode = 753; o.eps = 1e-6f; o.res = res; o.inj = inj; o.x = x;
    const unsigned long long k0 = hexagon_sim_read_pcycles(); if (sc3_pph_keep(&o, keep)) { printf("FAIL keep\n"); return 1; } printf("PART once a site: %llu cycles\n", hexagon_sim_read_pcycles() - k0);
    static const uint32_t ms[] = { TOKENS };
    for (uint32_t c = 0; c < sizeof ms / sizeof ms[0]; c++) for (int none = 0; none <= (ms[c] == 3u); none++) { const uint32_t M = now = ms[c]; uint64_t cyc[2] = { 0, 0 }; double wr = 0, wi = 0, wx = 0; o.M = M; o.y = none ? NULL : y; /* 3 tokens without a block before, too */
        for (int k = -1; k < 12; k++) { const int j = k > 7 ? k - 8 : k > 3 ? k - 4 : k; const uint32_t there_ = k > 7 ? 42u - 7u * (uint32_t)(k - 8) + (k == 9) : k > 3 ? SC3_PPH_CARRY_U - 8u * (uint32_t)(k - 4) : 0u; const uint32_t order = k < 0 ? 0u : (uint32_t)j + (j == 3) * M; /* from 4 on the first units are in VTCM already, from 8 on they are still on their way when the mix begins */ memset(vt, k & 1 ? 0xFF : 0x7E, SC3_PPH_VTCM); memset(x, 0x7E, sizeof x); memcpy(res, r0, sizeof res); memcpy(inj, i0, sizeof inj); memset(rg, 0, sizeof rg); busy = 0;
            o.keep = k < 0 ? NULL : keep; o.carried = there_; o.late = k > 7; if (k > 3 && k < 8) memcpy(vt + SC3_PPH_CARRY_AT, o.down, o.carried * (SC3_PPH_CARRY_B / SC3_PPH_CARRY_U));
            slow_ = 3u * (uint32_t)(k & 3) * (uint32_t)(k & 3); memset(looks, 0, sizeof looks); if (k > 7) for (uint32_t u = 0; u < there_; u++) sim_push2(rg + u % 7u, (uintptr_t)(vt + SC3_PPH_CARRY_AT + u * 41472u), (uintptr_t)(o.down + u * 41472u), 10368u, 10368u, 10368u, 4u);
#ifdef QUICK /* as the engine leaves it with SC3_FEW_QUICK: junk from err on */
            sc3_few_off = k < 0 ? 0u : SC3_FEW_QUICK; if (k >= 0) memset((uint8_t *)&o + offsetof(struct sc3_pph, err), 0xA5, sizeof o - offsetof(struct sc3_pph, err));
#endif
            if (sc3_pph_reset(&o)) { printf("FAIL reset\n"); return 1; } if (o.few != (k >= 0) || !o.ints || o.carried != there_ || o.late != (k > 7)) { printf("FAIL which way\n"); return 1; }
#ifdef BADX
            res[(M - 1) * 8192 + 5000] = BADX;
#endif
            const int rc = go(order, &steps); 
#ifdef BADX
            if (rc != -55) { printf("FAIL not refused: %d\n", rc); fails++; } continue;
#endif
            if (rc) { printf("FAIL rc %d\n", rc); return 1; } if (k <= 0) cyc[k + 1] = busy;
            for (int t = 0; t < 8; t++) if (rg[t].push_idx != rg[t].pop_idx) { printf("FAIL transfers left\n"); fails++; }
            for (int i = 0; i < 64; i++) if (((uint16_t *)x)[M * 2048 + i] != 0x7E7E) { printf("FAIL wrote past the result\n"); fails++; break; } for (int i = 0; i < 128; i++) if (vt[SC3_PPH_VTCM + i] != 0xA5 || keep[SC3_PPH_KEEP_B + i] != 0xA5) { printf("FAIL wrote past the map\n"); fails++; break; }
            if (k < 0) { memcpy(res0, res, sizeof res); memcpy(inj0, inj, sizeof inj); memcpy(x0, x, sizeof x0); if (!none) for (uint32_t t = 0; t < M; t++) { float g[2048]; for (int i = 0; i < 2048; i++) g[i] = x[t * 2048 + i]; wr = fmax(wr, rel(res + t * 8192, re + t * 8192, 8192)); wi = fmax(wi, rel(inj + t * 32, ie + t * 32, 4)); wx = fmax(wx, rel(g, xe + t * 2048, 2048)); } continue; }
            if (memcmp(res0, res, sizeof res) || memcmp(inj0, inj, sizeof inj) || memcmp(x0, x, sizeof x0)) { uint32_t n = 0; for (uint32_t i = 0; i < M * 2048; i++) n += ((uint16_t *)x)[i] != ((uint16_t *)x0)[i]; printf("FAIL %u tokens, order %u%s: other bytes (x: %u of %u, residuals %d, scatter %d)\n", M, order, k > 7 ? ", units on their way" : k > 3 ? ", units there" : "", n, M * 2048, memcmp(res0, res, sizeof res) != 0, memcmp(inj0, inj, sizeof inj) != 0); fails++; } }
#ifndef BADX
        if (clipped || !(wr < 1e-4 && wi < 0.02 && wx < 0.04)) { printf("FAIL accuracy or clipped\n"); fails++; }
        printf("PART %u tokens%s: against exact: residual %.1e scatter %.1e x %.1e; cycles of the vector threads before %llu, now %llu\n", M, none ? " without y" : "", wr, wi, wx, cyc[0], cyc[1]);
#endif
    }
    printf("%s\n", fails ? "FAIL" : "PASS"); return fails != 0; }
