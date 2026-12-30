/* sc3_pp_mat against the exact products, eight threads by turns, the matrix unit's multiplication in software. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_mat.h"
#define A __attribute__((aligned(4096)))
#ifdef FEW /* the way for 1 to 8 tokens takes all of it */
#define VT_END 0x800000u
#elif defined SC3_STEPS && defined SC3_PP_INT && MK > 4096 /* the wide map */
#define VT_END SC3_PPX_WEND
#else
#define VT_END SC3_PPX_VTCM
#endif
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static uint8_t vt[VT_END + 128] A, rm[8][32768] A; static __fp16 x[MM * MK] A, y[MM * MR + 64] A; static dma_ring *R[8]; static struct sc3_ppx o; static struct { uint8_t *d; uint64_t s; uint32_t n, ss, ds, c; } P[8][256]; static uint8_t w2[2 * (MK / 32) * 2048] A, o2[32 * 2 * 2048 + 128] A; static __fp16 y2[MM * 64 + 64] A; static unsigned long long soft, busy[SC3_PPX_T_N];
static int rid(dma_ring *r) { for (int i = 0; i < 8; i++) if (R[i] == r) return i; printf("FAIL unknown ring\n"); exit(3); }
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { const int i = rid(r), k = (int)r->push_idx; if (((uintptr_t)d & 127) || (((uint32_t)s | n) & 63) /* strips of 367.5 vectors, as single tokens send them on the NPU */ || (uintptr_t)d < (uintptr_t)vt || (uintptr_t)d + n > (uintptr_t)vt + VT_END) { printf("FAIL transfer\n"); exit(7); }
    for (int j = 0; j < 8; j++) for (uint32_t q = R[j]->pop_idx; q != R[j]->push_idx; q = (q + 1) & R[j]->idx_mask) if (n > 4096u && P[j][q].c == 1 && P[j][q].d < (uint8_t *)(uintptr_t)d + n && (uint8_t *)(uintptr_t)d < P[j][q].d + P[j][q].n) { printf("FAIL two transfers under way to one place\n"); exit(8); } /* whole chunks */
    P[i][k].d = (uint8_t *)(uintptr_t)d; P[i][k].s = s; P[i][k].n = n; P[i][k].c = 1; memset(P[i][k].d, 0xA5, n); r->push_idx = (r->push_idx + 1) & r->idx_mask; return true; }
bool sim_push2(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n, size_t ss, size_t ds, size_t c) { const int i = rid(r), k = (int)r->push_idx; if (((k + 1) & r->idx_mask) == r->pop_idx) return false; if ((n | ss | ds | c) >> 16 || (uintptr_t)d + (c - 1) * ds + n > (uintptr_t)vt + VT_END) { printf("FAIL transfer\n"); exit(7); } sim_push(r, d, s, n); P[i][k].ss = ss; P[i][k].ds = ds; P[i][k].c = c; for (size_t j = 0; j < c; j++) memset(P[i][k].d + j * ds, 0xFF, n); return true; } /* not a number until waited for */
int sim_pop(dma_ring *r, uint64_t us) { const int i = rid(r), k = (int)r->pop_idx; if (r->push_idx == r->pop_idx) { printf("FAIL waiting with nothing queued\n"); exit(5); } for (uint32_t j = 0; j < P[i][k].c; j++) memcpy(P[i][k].d + j * P[i][k].ds, (const void *)(uintptr_t)(P[i][k].s + j * P[i][k].ss), P[i][k].n); r->pop_idx = (r->pop_idx + 1) & r->idx_mask; return 1; }
unsigned int sim_dmpoll(void) { return 0; }
#ifdef FEW
int sim_landed(dma_ring *r) { static uint32_t n; return ++n % 3u == 0u; } int sim_pop_few(dma_ring *r) { return sim_pop(r, 1) > 0 ? 0 : -41; }
static __fp16 y0[MM * MR + 64] A; static struct sc3_pxf few;
/* the same product once more by sc3_pp_mat_few.h, the threads in several orders: every byte the same */
static int by_few(void) { int bad = 0; memcpy(y0, y, sizeof y);
    for (uint32_t w = 0; w < 5u; w++) { uint32_t done = 0, idle = 0, rs = 77u + w, last = 0; memset(vt, 0xA5, sizeof vt); memset(y, 0x7E, sizeof y); if (sc3_ppx_reset(&o, 8u << 20)) return 1; o.dma = w == 4u; if (sc3_pxf_reset_any(&few, &o, 8u << 20)) { printf("FAIL refused\n"); return 1; }
        if (!w) printf("places %u of %u, %u strips each\n", few.ns, few.np, few.q);
        while (done != 255u) { rs = rs * 1103515245u + 12345u; const uint32_t t = w == 0u ? last++ % 8u : w == 1u ? 7u - last++ % 8u : w == 2u ? (rs >> 16) % 8u : (rs >> 16) % 4u ? last : (last = (rs >> 20) % 8u); if (done >> t & 1u) { if (w == 3u || w == 4u) last = (rs >> 20) % 8u; continue; }
            const int rc = sc3_pxf_poll(&few, R[t], t); if (rc < 0) { printf("FAIL rc %d\n", rc); return 1; } if (rc == 2) done |= 1u << t; idle = rc ? 0u : idle + 1u; if (idle > 20000u) { printf("FAIL no thread can go on, order %u\n", w); return 1; } }
        for (int i = 0; i < 8; i++) if (R[i]->push_idx != R[i]->pop_idx) { printf("FAIL transfers left\n"); return 1; }
        for (int i = 0; i < 128; i++) if (vt[VT_END + i] != 0xA5) { printf("FAIL wrote past the map\n"); return 1; }
        if (memcmp(y, y0, sizeof y)) { uint32_t i = 0; while (((uint16_t *)y)[i] == ((uint16_t *)y0)[i]) i++; printf("FAIL order %u: token %u, output %u is another\n", w, i / MR, i % MR); bad = 1; } }
    memcpy(y, y0, sizeof y); return bad; }
#endif
/* rows beyond the batch are skipped after a look at them; infinities do not come out, as on the DSP */
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { const unsigned long long t0 = hexagon_sim_read_pcycles(); if (*(const uint32_t *)scl != 0x3C00u) { printf("FAIL scale\n"); exit(9); }
    for (uint32_t m = 0; m < mt; m++) for (uint32_t r = 0; r < 32; r++) { const uint16_t *a = (const uint16_t *)(act + m * kt * 2048) + r / 2 * 64 + (r & 1); int nz = 0; for (uint32_t k = 0; k < kt && !nz; k++) for (int c = 0; c < 32; c += 5) nz |= a[k * 1024 + 2 * c];
        for (uint32_t n = 0; n < nt; n++) { HVX_Vector s = Q6_V_vzero(); const HVX_Vector *v = (const HVX_Vector *)(w + n * kt * 2048); if (nz) for (uint32_t k = 0; k < kt; k++) for (int c = 0; c < 16; c++) s = Q6_Vsf_vdmpyacc_VsfVhfVhf(s, v[k * 16 + c], Q6_V_vsplat_R(a[k * 1024 + 4 * c] | (uint32_t)a[k * 1024 + 4 * c + 2] << 16));
            float f[32] __attribute__((aligned(128))); *(HVX_Vector *)f = s; __fp16 *q = (__fp16 *)(out + (m * nt + n) * 2048) + r / 2 * 64 + (r & 1); for (int j = 0; j < 32; j++) { q[2 * j] = (__fp16)f[j]; uint16_t u; memcpy(&u, q + 2 * j, 2); if ((u & 0x7C00) == 0x7C00) { u = (u & 0x8000) | 0x7BFF; memcpy(q + 2 * j, &u, 2); } } } }
    soft += hexagon_sim_read_pcycles() - t0; }
#ifdef SC3_PP_INT
#include "../hmx_int_soft.h"
#include "sc3_pp_hvx.h"
#include "sc3_pp_int.h"
#endif
#if !defined SC3_STEPS || !defined SC3_PP_INT
#define MORE
#elif defined QUASAR
#define MORE sc3_qk_more = 0 /* a library with steps, but a session of Quasar: the same BITS as without STEPS */
#else
#define MORE sc3_qk_more = 1
#endif
int main(void) { const uint32_t *h = (const uint32_t *)kase, K = h[1], RR = h[2], M = h[3]; const uint8_t *w = kase + 128; const float *fx = (const float *)(((uintptr_t)w + h[4] + 127) & ~127ul), *fy = fx + M * K; int fails = 0; MORE; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256);
    const uint32_t ys = (RR + 63u) & ~63u; for (uint32_t i = 0; i < M * K; i++) x[i] = (__fp16)fx[i]; memset(vt, 0xA5, sizeof vt); memset(y, 0x7E, sizeof y);
    o.vtcm = vt; o.M = M; o.K = o.xs = K; o.R = RR; o.ys = ys; o.mode = h[0]; o.w = (uintptr_t)w; o.x = x; o.y = y; o.check = 1;
#ifdef FEW
    o.half = FEW == 1;
#endif
    if (!sc3_ppx_reset(&o, SC3_PPX_VTCM - 1u) || sc3_ppx_reset(&o, 8u << 20)) { printf("FAIL reset\n"); return 1; }
#ifdef LONG
    { const uint32_t p0 = o.P; sc3_ppx_long(&o); if (!o.one || o.P != 2u * p0) { printf("FAIL no long passes\n"); return 1; } }
#endif
#ifdef DMA
    printf("passes %u of %u tokens\n", o.np, o.P); o.dma = 1u; memset(o2, 0xA5, sizeof o2); memset(y2, 0x7E, sizeof y2); if (o.nc >= 3u && RR >= 64u) { 
#ifdef SC3_PP_INT
        static uint8_t bk[1024] A; static float sc[64] A; static int32_t su[64] A; if (o.ints) { const uint32_t sb = h[4] / (RR / 32u); static uint8_t one[2][262144] A; /* each strip on a vector of its own, as the engine has them */
            for (int s = 0; s < 2; s++) { memcpy(one[s], w + s * sb, sb); sc3_qk_bytes(h[0], one[s] - s * sb, K, o.ord, s, s + 1, w2, sc, su); } for (int s = 0; s < 2; s++) int_bank(bk + s * 256, (HVX_Vector *)(bk + 512) + s, su + 32 * s, sc + 32 * s, int_e(K), 1.0f); o.bank2 = bk; o.scale2 = bk + 512; } else
#endif
        sc3_qk_tiles_f16(h[0], w, K, NULL, 0, 2u * (K / 256u), w2); o.w2 = w2; o.out2 = o2; o.y2 = y2; o.ys2 = 64u; } /* its first 64 outputs once more */
#endif
#ifdef BADX
    x[(M - 1) * K + 77] = (__fp16)BADX;
#endif
    uint32_t done = 0, idle = 0; int rc = 0;
    while (done != (2u << SC3_PP_VEC) - 1u && rc >= 0) { int moved = 0; for (unsigned t = 0; t <= SC3_PP_VEC; t++) { if (done >> t & 1) continue; const uint32_t kd = sc3_ppx_kind(&o, t); const unsigned long long a = hexagon_sim_read_pcycles(), s1 = soft; rc = sc3_ppx_poll(&o, R[t], t); if (rc == 1) busy[kd] += hexagon_sim_read_pcycles() - a - (soft - s1); if (rc < 0) break; if (rc == 2) done |= 1u << t; moved |= rc; }
        idle = moved ? 0 : idle + 1; if (idle > 40) { printf("FAIL no thread can go on\n"); return 1; } }
#ifdef BADX
    printf("rc %d\n%s\n", rc, rc == -55 ? "PASS" : "FAIL"); return rc != -55;
#endif
    if (rc < 0) { printf("FAIL rc %d\n", rc); return 1; }
    { uint32_t b = 2166136261u; for (uint32_t i = 0; i < M * ys; i++) b = (b ^ ((uint16_t *)y)[i]) * 16777619u; printf("BITS %08x%s\n", b, o.w2 ? " and the second matrix" : ""); }
    if (o.w2) for (uint32_t m = 0; m <= M; m++) for (int i = 0; i < 64; i++) if (((uint16_t *)y2)[m * 64 + i] != (m < M ? ((uint16_t *)y)[m * ys + i] : 0x7E7E)) { printf("FAIL second matrix, token %u\n", m); fails++; m = M; break; }
#ifdef FEW
    fails += by_few();
#endif
    double worst = 0; for (uint32_t m = 0; m < M; m++) { double n = 0, d = 0; for (uint32_t i = 0; i < RR; i++) { const double g = y[m * ys + i], e = fy[m * RR + i]; n += (g - e) * (g - e); d += e * e; } const double q = sqrt(n / d); if (!(q < 1e9)) worst = 1e9; worst = fmax(worst, q); for (uint32_t i = RR; i < ys; i++) if (((uint16_t *)y)[m * ys + i] != 0x7E7E) { printf("FAIL wrote beside a row\n"); fails++; break; } }
    for (int i = 0; i < 64; i++) if (((uint16_t *)y)[M * ys + i] != 0x7E7E) { printf("FAIL wrote past the result\n"); fails++; break; }
    for (int i = 0; i < 128; i++) if (vt[VT_END + i] != 0xA5) { printf("FAIL wrote past the map\n"); fails++; break; }
#ifdef SC3_PP_INT
    printf("integers %u order %u, format %u, largest result %d of 32768, clipped %u\n", o.ints, o.ord, h[0], (int)peak, clipped); if (clipped || (o.half ? o.ints : !o.ints && sc3_ppx_ints(o.mode, o.K, o.R)) /* a format without bytes goes in half precision */) { printf("FAIL integers\n"); fails++; }
#define WORST 0.06
#else
#define WORST 3e-3
#endif
#if defined SC3_PP_INT && defined SPLIT /* where the error comes from, first 64 outputs: the bytes times the exact inputs, in double, against the exact result; and what the engine got against that */
    { static uint8_t wb[2 * 65536 * 2] A; static float sc[64] A; static int32_t su[64] A; sc3_qk_bytes(h[0], w, K, o.ord, 0, 2, wb, sc, su); double ew = 0, er = 0, all = 0, ea = 0; const uint32_t mm = M < 4 ? M : 4;
      for (uint32_t r = 0; r < 64; r++) { long sum = 0; double o_w = 0, o_r = 0, o_a = 0, o_n = 0; for (uint32_t m = 0; m < mm; m++) { double g = 0; for (uint32_t i = 0; i < K; i++) { const uint32_t k = i / 32, l = i % 32, q = o.ord ? l / 16 * 16 + l % 4 * 4 + l % 16 / 4 : l; const int8_t b = ((int8_t *)wb)[(size_t)(2 * k + r / 32) * 1024 + r % 32 * 4 + q / 4 * 128 + q % 4]; g += (double)b * x[(size_t)m * K + i]; if (!m) sum += b; }
          g *= sc[r]; const double e = fy[m * RR + r], y0 = y[m * ys + r]; o_w += (g - e) * (g - e); o_r += (y0 - g) * (y0 - g); o_a += (y0 - e) * (y0 - e); o_n += e * e; }
        if (sum != su[r]) printf("PART output %u: sum of bytes %ld, given %d\n", r, sum, su[r]); if (r < 6) printf("PART output %u: bytes %.4f, results after them %.4f, together %.4f, scale %.3e\n", r, sqrt(o_w / o_n), sqrt(o_r / o_n), sqrt(o_a / o_n), sc[r]); ew += o_w; er += o_r; ea += o_a; all += o_n; }
      { static float back[64 * 4096]; for (uint32_t r = 0; r < 64; r++) for (uint32_t i = 0; i < K; i++) { const uint32_t k = i / 32, l = i % 32, q = o.ord ? l / 16 * 16 + l % 4 * 4 + l % 16 / 4 : l; back[r * K + i] = sc[r] * ((int8_t *)wb)[(size_t)(2 * k + r / 32) * 1024 + r % 32 * 4 + q / 4 * 128 + q % 4]; } FILE *f = fopen("weights.f32", "wb"); fwrite(back, 4, 64 * K, f); fclose(f); }
      printf("PART 64 outputs, %u tokens: bytes %.4f, results after them %.4f, together %.4f\n", mm, sqrt(ew / all), sqrt(er / all), sqrt(ea / all)); }
#endif
    if (!(worst < WORST)) { printf("FAIL accuracy\n"); fails++; } printf("error against exact: worst token %.2e; cycles of all threads: inputs %llu unpack %llu results %llu\n%s\n", worst, busy[0], busy[1], busy[2], fails ? "FAIL" : "PASS"); return fails != 0; }
