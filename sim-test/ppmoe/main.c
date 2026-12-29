/* The batched MoE block against the exact result, all threads by turns, the matrix unit's multiplication in software. ORDER: who goes first in a round; 4: a slow matrix unit. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_moe.h"
#define A __attribute__((aligned(4096)))
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
#ifndef BADV
#define BADV INFINITY
#endif
#ifndef MT
#define MT 64
#endif
static uint8_t vt[SC3_PPM_VTCM + 128] A, rm[8][32768] A; static float gv[2048] A, pr[7 * 256] A; static __fp16 x[MT * 2048] A, y[MT * 2048 + 64] A, rows[9 * MT * 2048] A;
static uint32_t list[9 * MT] A, where[9 * MT] A, ids[8 * MT] A; static float wgt[8 * MT] A, shw[MT] A; static struct sc3_ppm_pass ps[SC3_PPM_MAX_PASS(MT)]; static dma_ring *R[8]; static struct sc3_ppm o;
static struct { uint8_t *d; uint64_t s; uint32_t n, ss, ds, k; } P[8][256]; static const uint32_t *h; static const uint8_t *ex[3][256]; static unsigned long long soft, busy[8], muls;
static int rid(dma_ring *r) { for (int i = 0; i < 8; i++) if (R[i] == r) return i; printf("FAIL unknown ring\n"); exit(3); }
/* expert weights are at made-up addresses: role 1 to 3 << 32 | offset */
static const uint8_t *real(uint64_t a) { const uint32_t r = (uint32_t)(a >> 32), off = (uint32_t)a; if (!r) return (const uint8_t *)(uintptr_t)a; const uint32_t e = off / h[8 + r]; for (uint32_t i = 0; i < h[7]; i++) if (h[32 + i] == e) return ex[r - 1][i] + off % h[8 + r]; printf("FAIL expert %u is not in the reference\n", (unsigned)e); exit(8); }
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { const int i = rid(r), k = (int)r->push_idx; if ((((uintptr_t)d | (uint32_t)s | n) & 127) || (uintptr_t)d < (uintptr_t)vt || (uintptr_t)d + n > (uintptr_t)vt + SC3_PPM_VTCM) { printf("FAIL transfer\n"); exit(7); }
    P[i][k].d = (uint8_t *)(uintptr_t)d; P[i][k].s = s; P[i][k].n = n; P[i][k].k = 1; memset(P[i][k].d, 0xA5, n); r->push_idx = (r->push_idx + 1) & r->idx_mask; return true; }
/* rows on their way out of the map: the destination holds junk until the transfer is waited for */
static int out_from(uint32_t a, uint32_t n) { /* where results may leave from: the slots, and with DEEP the last 8 KB of every 64 KB of G, U, HID and OUT */
    if (a >= SC3_PPM_SLOT && a + n <= SC3_PPM_VTCM) return 1;
#ifdef DEEP
    const uint32_t from = a >= SC3_PPM_HID ? 0x38000u : 0xE000u, size = a >= SC3_PPM_HID ? 0x40000u : 0x10000u; if (a >= SC3_PPM_G && a + n <= SC3_PPM_OUT + 4u * SC3_PPM_OUT_B) return a % size >= from && a % size + n <= size;
#endif
    return 0; }
static int in_rows(uintptr_t d, size_t n) { /* where results may go: rows, with LEAN 8 a token, the shared expert's then where the inputs were */
#ifdef LEAN
    if (d >= (uintptr_t)x && d + n <= (uintptr_t)x + (size_t)h[15] * 4096u) return 1;
    return d >= (uintptr_t)rows && d + n <= (uintptr_t)rows + (size_t)h[15] * 32768u;
#else
    return d >= (uintptr_t)rows && d + n <= (uintptr_t)rows + sizeof rows;
#endif
}
bool sim_push2(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n, size_t ss, size_t ds, size_t c) { if (ss >> 24 || ds >> 24) { printf("FAIL stride\n"); exit(7); } const int i0 = rid(r), k0 = (int)r->push_idx; /* rows into the map, evenly spaced */
    if (!(n == ss && n == ds) && (uintptr_t)d >= (uintptr_t)vt && (uintptr_t)d + (c - 1) * ds + n <= (uintptr_t)vt + SC3_PPM_VTCM) { if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) return false; P[i0][k0].d = (uint8_t *)(uintptr_t)d; P[i0][k0].s = s; P[i0][k0].n = n; P[i0][k0].ss = ss; P[i0][k0].ds = ds; P[i0][k0].k = c; for (size_t q = 0; q < c; q++) memset(P[i0][k0].d + q * ds, 0xA5, n); r->push_idx = (r->push_idx + 1) & r->idx_mask; return true; }
    if (n == ss && n == ds && (uintptr_t)d >= (uintptr_t)vt && (uintptr_t)d < (uintptr_t)vt + SC3_PPM_VTCM) return sim_push(r, d, s, n * c);
#ifdef SC3_PP_INT
    if ((uintptr_t)d >= (uintptr_t)x && (uintptr_t)d + c * ds <= (uintptr_t)x + sizeof x && (uintptr_t)s >= (uintptr_t)vt + SC3_PPM_XQ && (uintptr_t)s + c * ss <= (uintptr_t)vt + SC3_PPM_XQ + 14 * 16384) { if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) return false; P[i0][k0].d = (uint8_t *)(uintptr_t)d; P[i0][k0].s = s; P[i0][k0].n = n; P[i0][k0].ss = ss; P[i0][k0].ds = ds; P[i0][k0].k = c; r->push_idx = (r->push_idx + 1) & r->idx_mask; return true; }
#endif
    const int i = rid(r), k = (int)r->push_idx; if (!in_rows((uintptr_t)d, (c - 1) * ds + n) || !out_from((uint32_t)((uintptr_t)s - (uintptr_t)vt), (uint32_t)((c - 1) * ss + n))) { printf("FAIL store\n"); exit(7); } if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) return false;
    P[i][k].d = (uint8_t *)(uintptr_t)d; P[i][k].s = s; P[i][k].n = n; P[i][k].ss = ss; P[i][k].ds = ds; P[i][k].k = c; for (size_t q = 0; q < c; q++) memset(P[i][k].d + q * ds, 0xA5, n); r->push_idx = (r->push_idx + 1) & r->idx_mask; return true; }
int sim_pop(dma_ring *r, uint64_t us) { const int i = rid(r), k = (int)r->pop_idx; if (r->push_idx == r->pop_idx) { printf("FAIL waiting with nothing queued\n"); exit(5); } for (uint32_t q = 0; q < P[i][k].k; q++) memcpy(P[i][k].d + q * P[i][k].ds, real(P[i][k].s) + q * P[i][k].ss, P[i][k].n); r->pop_idx = (r->pop_idx + 1) & r->idx_mask; return 1; }
/* another thread looks whether a transfer is done: it is at every third look, before its owner waits for it */
int sim_landed(dma_ring *r, uint32_t k) { static uint32_t looks; const int i = rid(r); if (++looks % 3u) return 0; for (uint32_t q = 0; q < P[i][k].k; q++) memcpy(P[i][k].d + q * P[i][k].ds, real(P[i][k].s) + q * P[i][k].ss, P[i][k].n); return 1; }
unsigned int sim_dmpoll(void) { return 0; }
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { const unsigned long long t0 = hexagon_sim_read_pcycles(); muls++;
    if (*(const uint32_t *)scl != 0x3C00u) { printf("FAIL scale\n"); exit(9); }
    for (uint32_t m = 0; m < mt; m++) for (uint32_t r = 0; r < 32; r++) { const uint16_t *a = (const uint16_t *)(act + m * kt * 2048) + r / 2 * 64 + (r & 1); int nz = 0; for (uint32_t k = 0; k < kt && !nz; k++) for (int c = 0; c < 32; c += 5) nz |= a[k * 1024 + 2 * c];
        for (uint32_t n = 0; n < nt; n++) { HVX_Vector s = Q6_V_vzero(); const HVX_Vector *v = (const HVX_Vector *)(w + n * kt * 2048); if (nz) for (uint32_t k = 0; k < kt; k++) for (int c = 0; c < 16; c++) s = Q6_Vsf_vdmpyacc_VsfVhfVhf(s, v[k * 16 + c], Q6_V_vsplat_R(a[k * 1024 + 4 * c] | (uint32_t)a[k * 1024 + 4 * c + 2] << 16));
            float f[32] __attribute__((aligned(128))); *(HVX_Vector *)f = s; __fp16 *q = (__fp16 *)(out + (m * nt + n) * 2048) + r / 2 * 64 + (r & 1); for (int j = 0; j < 32; j++) { q[2 * j] = (__fp16)f[j]; uint16_t u; memcpy(&u, q + 2 * j, 2); if ((u & 0x7C00) == 0x7C00) { u = (u & 0x8000) | 0x7BFF; memcpy(q + 2 * j, &u, 2); } } /* as the DSP did on 2026-12-23: no infinity comes out */ } }
    soft += hexagon_sim_read_pcycles() - t0; }
#ifdef SC3_PP_INT
#define INT_MULS muls++
#include "../hmx_int_soft.h"
#endif
int main(void) { h = (const uint32_t *)kase; const uint32_t M = h[15]; int fails = 0; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; if (M > MT) return 2; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256);
    const uint8_t *p = kase + 1280; memcpy(gv, p, 8192); p += 8192; const float *fx = (const float *)p; p += M * 8192; const float *fy = (const float *)p; p += M * 8192; const uint32_t *rid_ = (const uint32_t *)p; p += M * 32; const float *rw = (const float *)p; p += M * 32;
    for (uint32_t i = 0; i < M * 2048; i++) x[i] = (__fp16)fx[i];
    for (int k = 0; k < 7; k++) for (uint32_t e = 0; e < (k >= 1 && k <= 3 ? h[7] : 1); e++) { p = (const uint8_t *)(((uintptr_t)p + 127) & ~127ul); if (k == 0) o.router = (uintptr_t)p; else if (k <= 3) ex[k - 1][e] = p; else o.base[1][k - 4] = (uintptr_t)p; p += h[8 + k]; }
#ifdef DEEP
    o.deep = 1u;
#endif
#ifdef LEAN
    o.lean = 1u;
#endif
    for (int r = 0; r < 3; r++) { o.base[0][r] = (uint64_t)(r + 1) << 32; o.stride[r] = h[9 + r]; o.mode[0][r] = h[1 + r]; o.mode[1][r] = h[4 + r]; }
    o.router_mode = h[0]; o.vtcm = vt; o.M = M; o.n_exp = 256; o.gate_vec = gv; o.x = x;
#ifdef LEAN
    o.y = x;
#else
    o.y = y;
#endif
    o.rows = rows; o.list = list; o.where = where; o.ids = ids; o.wgt = wgt; o.shw = shw; o.probs = pr; o.pass = ps;
    memset(vt, 0xA5, sizeof vt); memset(rows, 0x7E, sizeof rows); memset(y, 0x7E, sizeof y); if (!sc3_ppm_ok(&o, 8u << 20) || sc3_ppm_ok(&o, SC3_PPM_VTCM - 1u)) { printf("FAIL ok\n"); return 1; }
#ifdef BADX
    x[(M - 1) * 2048 + 77] = (__fp16)BADV;
#endif
    sc3_ppm_reset(&o); uint32_t done = 0, idle = 0; int rc = 0; unsigned rnd = ORDER * 2654435761u + 1u, rounds = 0;
    while (done != (2u << SC3_PP_VEC) - 1u && rc >= 0) { int moved = 0; const unsigned s0 = ORDER ? (rnd = rnd * 1103515245u + 12345u) >> 16 : 0;
        for (unsigned i = 0; i <= SC3_PP_VEC; i++) { const unsigned nt = SC3_PP_VEC + 1u, t = (ORDER & 1) ? (s0 % nt + nt - i) % nt : (s0 + i) % nt; if (done >> t & 1) continue; if (ORDER == 4 ? t == SC3_PP_VEC && (rounds & 3) != 0 : ORDER > 1 && ((rnd >> t) & 3) == 0) { moved |= 2; continue; } /* sits this round out; order 4: only the matrix unit, three rounds of four */
            const unsigned long long a = hexagon_sim_read_pcycles(), s1 = soft; rc = sc3_ppm_poll(&o, R[t], t); busy[t] += hexagon_sim_read_pcycles() - a - (soft - s1); if (rc < 0) break; if (rc == 2) done |= 1u << t; if (rc) moved |= 1; }
        idle = (moved & 1) ? 0 : idle + 1; if (idle > 40) { printf("FAIL no thread can go on: tasks"); for (int t = 0; t <= SC3_PP_VEC; t++) printf(" %u", (unsigned)o.th[t].seq); printf("\n"); return 1; } rounds++;
        if (rounds % 10 == 0) { printf("round %u: task %u of %u, matrix unit %u\n", rounds, (unsigned)o.th[0].seq, (unsigned)(o.np ? 7u + (o.np + 1u) * 18u : 0u), (unsigned)o.th[SC3_PP_VEC].seq); fflush(stdout); } }
#ifdef BADX
    printf("rc %d\n%s\n", rc, rc == -55 ? "PASS" : "FAIL"); return rc != -55;
#endif
    if (rc < 0) { printf("FAIL rc %d\n", rc); return 1; }
#ifdef LEAN
    memcpy(y, x, (size_t)M * 4096u);
#endif
    { uint64_t u = 1469598103934665603ull; for (size_t i = 0; i < (size_t)M * 2048u; i++) u = (u ^ ((const uint16_t *)y)[i]) * 1099511628211ull; printf("passes' sum %016llx\n", (unsigned long long)u); }
    double worst = 0, sum = 0, ww = 0; unsigned diff = 0; for (uint32_t t = 0; t < M; t++) { double n = 0, d = 0; int same = 1; for (int k = 0; k < 8; k++) { if (ids[t * 8 + k] != rid_[t * 8 + k]) same = 0; else ww = fmax(ww, fabs((double)wgt[t * 8 + k] - rw[t * 8 + k])); }
        if (!same) { diff++; continue; } for (int i = 0; i < 2048; i++) { const double g = y[t * 2048 + i], e = fy[t * 2048 + i]; n += (g - e) * (g - e); d += e * e; } const double q = sqrt(n / d); if (!(q < 1e9)) worst = 1e9; worst = fmax(worst, q); sum += q; }
    for (int i = 0; i < 64; i++) if (((uint16_t *)y)[M * 2048 + i] != 0x7E7E) { printf("FAIL wrote past the result\n"); fails++; break; }
    for (int i = 0; i < 128; i++) if (vt[SC3_PPM_VTCM + i] != 0xA5) { printf("FAIL wrote past the map\n"); fails++; break; }
    { unsigned long long f = 1469598103934665603ull; for (size_t i = 0; i < (size_t)M * 4096u; i++) f = (f ^ ((const uint8_t *)y)[i]) * 1099511628211ull; for (size_t i = 0; i < (size_t)M * 32u; i++) f = (f ^ ((const uint8_t *)wgt)[i]) * 1099511628211ull; for (uint32_t i = 0; i < M * 8u; i++) f = (f ^ (uint32_t)ids[i]) * 1099511628211ull; printf("bytes %016llx\n", f); } /* result, weights and choice */
    unsigned long long mx = 0; for (int t = 0; t < 7; t++) if (busy[t] > mx) mx = busy[t];
#ifdef SC3_PP_INT
    printf("integers %u, order %u %u, largest result %d of 32768, clipped %u\n", (unsigned)o.ints, (unsigned)o.ord[0], (unsigned)o.ord[1], (int)peak, (unsigned)clipped); if (clipped || !o.ints) { printf("FAIL integers\n"); fails++; }
#define WORST 0.05
#else
#define WORST 4e-3
#endif
    if (!(worst < WORST) || ww > 4e-3 || diff * 20 > M) { printf("FAIL accuracy\n"); fails++; }
    printf("passes %u, error against exact: worst token %.2e, mean %.2e; weights %.1e; other experts chosen for %u of %u tokens; busiest HVX thread %llu cycles a pass\n%s\n", (unsigned)o.np, worst, sum / (M - diff), ww, diff, (unsigned)M, mx / o.np, fails ? "FAIL" : "PASS"); return fails != 0; }
