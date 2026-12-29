/* sc3_pp_hc against exact results, eight threads by turns, the matrix unit's multiplication in software (as in sim-test/ppmat). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.h"
#include "sc3_pp_hc.h"
#define A __attribute__((aligned(4096)))
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
/* a transfer first delivers junk, and the data when waited for */
static struct { uint8_t *d; const uint8_t *s; uint32_t n, ss, ds, c; } fq[8][64]; static dma_ring rg[8]; static int ring_of(dma_ring *r) { return (int)(r - rg); }
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { const int i = ring_of(r), k = r->push_idx & 63; fq[i][k].d = (uint8_t *)(uintptr_t)d; fq[i][k].s = (const uint8_t *)(uintptr_t)s; fq[i][k].n = n; fq[i][k].c = 1; memset(fq[i][k].d, 0x7F, n); r->push_idx = (r->push_idx + 1) & 63; return true; }
bool sim_push2(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n, size_t ss, size_t ds, size_t c) { const int i = ring_of(r), k = r->push_idx & 63; sim_push(r, d, s, n); fq[i][k].ss = ss; fq[i][k].ds = ds; fq[i][k].c = c; for (size_t j = 0; j < c; j++) memset(fq[i][k].d + j * ds, 0x7F, n); return true; }
int sim_pop(dma_ring *r, uint64_t us) { if (r->push_idx == r->pop_idx) return 0; const int i = ring_of(r), k = r->pop_idx; for (uint32_t j = 0; j < fq[i][k].c; j++) memcpy(fq[i][k].d + j * fq[i][k].ds, fq[i][k].s + j * fq[i][k].ss, fq[i][k].n); r->pop_idx = (r->pop_idx + 1) & 63; return 1; } unsigned int sim_dmpoll(void) { return 0; }
static uint8_t vt[SC3_PPH_VTCM + 128] A; static float res[MM * 8192] A, inj[MM * 32] A; static __fp16 y[MM * 2048] A, x[MM * 2048 + 64] A; static struct sc3_pph o; static unsigned long long soft, busy[SC3_PPH_N + 1];
/* rows beyond the batch are skipped after a look at them; infinities do not come out, as on the DSP */
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { const unsigned long long t0 = hexagon_sim_read_pcycles(); if (*(const uint32_t *)scl != 0x3C00u) { printf("FAIL scale\n"); exit(9); }
    for (uint32_t m = 0; m < mt; m++) for (uint32_t r = 0; r < 32; r++) { const uint16_t *a = (const uint16_t *)(act + m * kt * 2048) + r / 2 * 64 + (r & 1); int nz = 0; for (uint32_t k = 0; k < kt && !nz; k++) for (int c = 0; c < 32; c += 5) nz |= a[k * 1024 + 2 * c];
        for (uint32_t n = 0; n < nt; n++) { HVX_Vector s = Q6_V_vzero(); const HVX_Vector *v = (const HVX_Vector *)(w + n * kt * 2048); if (nz) for (uint32_t k = 0; k < kt; k++) for (int c = 0; c < 16; c++) s = Q6_Vsf_vdmpyacc_VsfVhfVhf(s, v[k * 16 + c], Q6_V_vsplat_R(a[k * 1024 + 4 * c] | (uint32_t)a[k * 1024 + 4 * c + 2] << 16));
            float f[32] __attribute__((aligned(128))); *(HVX_Vector *)f = s; __fp16 *q = (__fp16 *)(out + (m * nt + n) * 2048) + r / 2 * 64 + (r & 1); for (int j = 0; j < 32; j++) { q[2 * j] = (__fp16)f[j]; uint16_t u; memcpy(&u, q + 2 * j, 2); if ((u & 0x7C00) == 0x7C00) { u = (u & 0x8000) | 0x7BFF; memcpy(q + 2 * j, &u, 2); } } } }
    soft += hexagon_sim_read_pcycles() - t0; }
#ifdef SC3_PP_INT
static uint32_t p_down, p_up; /* the first matrix has 8,192 inputs and an unused tenth strip; products come pass by pass */
#define INT_MULS uint32_t *const pn = kt == 256 ? &p_down : &p_up; const uint32_t rows_ = (++*pn) * 32 > MM ? MM - (*pn - 1) * 32 : 32
#define INT_SKIP(kt, row, strip) ((row) >= rows_ || (kt == 256 && (strip) == 9))
#include "../hmx_int_soft.h"
#endif
static double rel(const float *a, const float *e, int n) { double p = 0, q = 0; for (int i = 0; i < n; i++) { const double d = (double)a[i] - e[i]; p += d * d; q += (double)e[i] * e[i]; } const double r = sqrt(p / q); return r < 1e9 ? r : 1e9; }
int main(void) {
    const uint32_t M = *(const uint32_t *)kase; const uint8_t *w = kase + 4096; const float *r0 = (const float *)(w + 2654208 + 32768 + 2228224), *y0 = r0 + M * 8192, *i0 = y0 + M * 2048, *re = i0 + M * 32, *ie = re + M * 8192, *xe = ie + M * 32; int fails = 0;
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; memcpy(res, r0, sizeof res); memcpy(inj, i0, sizeof inj); for (uint32_t i = 0; i < M * 2048; i++) y[i] = (__fp16)y0[i]; memset(vt, 0xA5, sizeof vt); memset(vt, 0xFF, SC3_PPH_VTCM); /* not numbers: what other steps leave there must not matter */ memset(x, 0x7E, sizeof x);
    o.vtcm = vt; o.vtcm_size = SC3_PPH_VTCM; o.M = M; o.down = w; o.gamma = (const float *)(w + 2654208); o.up = w + 2654208 + 32768; o.groups = 9; o.up_mode = 753; o.eps = 1e-6f; o.res = res; o.inj = inj; o.y = y; o.x = x;
#ifdef BADX
    res[(M - 1) * 8192 + 5000] = BADX;
#endif
#ifdef ONLY_ADD
    o.x = 0;
#endif
#ifdef FAR
    o.far = 1;
#endif
    if (sc3_pph_reset(&o)) { printf("FAIL reset\n"); return 1; }
#ifdef FAR
    if (!o.far) { printf("FAIL not by DMA\n"); return 1; }
#endif
    uint32_t done = 0, idle = 0; int rc = 0;
    while (done != (2u << SC3_PP_VEC) - 1u && rc >= 0) { int moved = 0; for (unsigned t = 0; t <= SC3_PP_VEC && rc >= 0; t++) { if (done >> t & 1) continue; const uint32_t k = sc3_pph_kind(&o, t); const unsigned long long a = hexagon_sim_read_pcycles(), s1 = soft; rc = sc3_pph_poll(&o, rg + t, t); if (t < SC3_PP_VEC) busy[k] += hexagon_sim_read_pcycles() - a - (soft - s1); if (rc == 2) done |= 1u << t; moved |= rc != 0; }
        idle = moved ? 0 : idle + 1; if (idle > 40) { printf("FAIL no thread can go on\n"); return 1; } }
#ifdef BADX
    printf("rc %d\n%s\n", rc, rc == -55 ? "PASS" : "FAIL"); return rc != -55;
#endif
    if (rc < 0) { printf("FAIL rc %d\n", rc); return 1; }
    double wr = 0, wi = 0, wx = 0; for (uint32_t t = 0; t < M; t++) { float g[2048]; wr = fmax(wr, rel(res + t * 8192, re + t * 8192, 8192)); if (o.x) { wi = fmax(wi, rel(inj + t * 32, ie + t * 32, 4)); for (int i = 0; i < 2048; i++) g[i] = x[t * 2048 + i]; wx = fmax(wx, rel(g, xe + t * 2048, 2048)); } }
    for (int i = 0; i < 64; i++) if (((uint16_t *)x)[M * 2048 + i] != 0x7E7E) { printf("FAIL wrote past the result\n"); fails++; break; } for (int i = 0; i < 128; i++) if (vt[SC3_PPH_VTCM + i] != 0xA5) { printf("FAIL wrote past the map\n"); fails++; break; }
#ifdef SC3_PP_INT
    if (o.x) { printf("integers %u, largest result %d of 32768, clipped %u\n", o.ints, (int)peak, clipped); if (clipped || !o.ints) { printf("FAIL integers\n"); fails++; } }
#ifndef WORST_I
#define WORST_I 0.02
#define WORST_X 0.04
#endif
#else
#define WORST_I 2e-3
#define WORST_X 3e-3
#endif
    if (!(wr < 1e-4 /* the weights of the injected block are halves: 2^-12 of each; the weights themselves are off by some 1e-3 */ && wi < WORST_I && wx < WORST_X)) { printf("FAIL accuracy\n"); fails++; }
    { unsigned long long h = 1469598103934665603ull; for (size_t i = 0; i < (size_t)M * 4096u; i++) h = (h ^ ((const uint8_t *)x)[i]) * 1099511628211ull; for (size_t i = 0; i < (size_t)M * 32768u; i++) h = (h ^ ((const uint8_t *)o.res)[i]) * 1099511628211ull; for (size_t i = 0; i < (size_t)M * 128u; i++) h = (h ^ ((const uint8_t *)o.inj)[i]) * 1099511628211ull; printf("bytes %016llx\n", h); }
    printf("error against exact, worst token: residual %.1e scatter %.1e x %.1e; cycles of all threads: down tiles %llu, down %llu, mid %llu, up %llu, add %llu\n%s\n", wr, wi, wx, busy[0], busy[1], busy[2], busy[3], busy[4], fails ? "FAIL" : "PASS"); return fails != 0; }
