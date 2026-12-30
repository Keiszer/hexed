/* sc3_pp_rows.c in the simulator: seven threads by turns, transfers that land late. MM tokens at PP, HH heads of DD, width WW, the TOP best rows. GG: scores of so many tokens at once; writes CASE.out. FAST: the way with the matrix unit, here plain vectors */
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sim_dma.h"
#include "sc3_pp_rows.h"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; } int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t n, qurt_mem_cache_op_t o, qurt_mem_cache_type_t t) { return 0; }
static struct { uint8_t *d; const uint8_t *s; uint32_t row, ss, ds, n; } fq[8][256]; static dma_ring rg[8]; static unsigned long long aside; /* what the stand-ins take */
void sim_dmpoll(void) { }
int sim_landed(dma_ring *r, uint32_t k) { return 0; }
bool sim_push2d(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t row, size_t ss, size_t ds, size_t n) { const unsigned long long t_ = hexagon_sim_read_pcycles(); const int i = r - rg, k = r->push_idx; if (((k + 1) & 255) == r->pop_idx) return false; fq[i][k].d = (uint8_t *)(uintptr_t)d; fq[i][k].s = (const uint8_t *)(uintptr_t)s; fq[i][k].row = row; fq[i][k].ss = ss; fq[i][k].ds = ds; fq[i][k].n = n; for (uint32_t j = 0; j < n; j++) memset(fq[i][k].d + j * ds, 0xFF, row); r->push_idx = (k + 1) & 255; aside += hexagon_sim_read_pcycles() - t_; return true; }
int sim_pop(dma_ring *r, uint64_t us) { const unsigned long long t_ = hexagon_sim_read_pcycles(); const int i = r - rg, k = r->pop_idx; if (r->push_idx == r->pop_idx) return 0; for (uint32_t j = 0; j < fq[i][k].n; j++) memcpy(fq[i][k].d + j * fq[i][k].ds, fq[i][k].s + j * fq[i][k].ss, fq[i][k].row); r->pop_idx = (k + 1) & 255; aside += hexagon_sim_read_pcycles() - t_; return 1; }
#define A __attribute__((aligned(4096)))
#ifdef FAST
#define VT 0x7F0000u
#define SC_FLOATS (SC3_PPR_FAST_B(N) / 4u * ((GG + 31u) & ~31u))
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { const unsigned long long t_ = hexagon_sim_read_pcycles(); if (*(const uint32_t *)scl != 0x3C00u) printf("FAIL scale\n");
    for (uint32_t m = 0; m < mt; m++) for (uint32_t r = 0; r < 32; r += 2) for (uint32_t n = 0; n < nt; n++) { HVX_Vector s[2] = { Q6_V_vzero(), Q6_V_vzero() };
        for (int o = 0; o < 2; o++) { const uint16_t *a = (const uint16_t *)(act + m * kt * 2048) + r / 2 * 64 + o; const HVX_Vector *v = (const HVX_Vector *)(w + n * kt * 2048); for (uint32_t k = 0; k < kt; k++) for (int c = 0; c < 16; c++) s[o] = Q6_Vsf_vdmpyacc_VsfVhfVhf(s[o], v[k * 16 + c], Q6_V_vsplat_R(a[k * 1024 + 4 * c] | (uint32_t)a[k * 1024 + 4 * c + 2] << 16)); }
        *(HVX_Vector *)(out + (m * nt + n) * 2048 + r * 64) = Q6_Vhf_vcvt_VsfVsf(s[0], s[1]); } aside += hexagon_sim_read_pcycles() - t_; }
#else
#define VT SC3_PPR_VTCM
#define SC_FLOATS (GG * ROWS)
#endif
#define N (PP + MM)
#define ROWS SC3_PPR_ROWS(N)
#define WORDS SC3_PPR_WORDS(N)
#define BLOCKS ((N + 31u) / 32u)
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
static uint8_t vt[VT + 128] A, kc[BLOCKS * (DD / 32u) * 2048u + 128] A; static __fp16 y[MM * WW + 64] A, k[MM * DD] A, flat[N * DD] A; static float wt[MM * 32u + 32] A, sc[SC_FLOATS + 32] A, all[MM * ROWS] A; static uint32_t keep[MM * WORDS + 32] A; static struct sc3_ppr o; static unsigned long long cy[7];
static uint16_t *key_at(uint32_t p, uint32_t i) { return (uint16_t *)kc + (size_t)(p / 32u) * (DD / 32u) * 1024u + i / 32u * 1024u + i % 32u / 2u * 64u + 2u * (p % 32u) + i % 2u; }
static int phase(uint32_t what) { o.what = what; int rc = sc3_ppr_reset(&o); if (rc) { printf("FAIL reset %d of %u\n", rc, (unsigned)what); exit(1); } const unsigned long long t0 = hexagon_sim_read_pcycles(); aside = 0; uint32_t done = 0; for (uint32_t t = 0; done != 255u; t = (t + 5u) % 8u) if (!(done >> t & 1u)) { rc = sc3_ppr_poll(&o, rg + t, t); if (rc == 2) done |= 1u << t; else if (rc != 1 && (rc || what != SC3_PPR_FSCORE)) return rc; } cy[what] += hexagon_sim_read_pcycles() - t0 - aside; return 0; }
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; const uint8_t *p = kase; int bad = 0, rc = 0;
#define TAKE(T, name, n) const T *name = (const T *)p; p += ((n) * sizeof(T) + 127u) & ~127u;
    TAKE(__fp16, x, MM * WW) TAKE(__fp16, q0, MM * HH * DD) TAKE(__fp16, k0, MM * DD) TAKE(float, nq, WW) TAKE(float, bq, WW) TAKE(float, nk, DD) TAKE(float, bk, DD) TAKE(float, pr, HH * WW) TAKE(uint16_t, old, (size_t)PP * DD)
    static __fp16 q[MM * HH * DD] A; memcpy(q, q0, sizeof q); /* the fast way overwrites them, and what is const the compiler may take as unchanged */
    for (int i = 0; i < 8; i++) rg[i].idx_mask = 255; memset(vt, 0xA5, sizeof vt); memset(kc, 0xA5, sizeof kc); memset(keep, 0xA5, sizeof keep); memset(sc, 0xA5, sizeof sc); memset(wt, 0, sizeof wt); memset(y, 0xA5, sizeof y); memcpy(k, k0, sizeof k); for (uint32_t r = 0; r < PP; r++) for (uint32_t i = 0; i < DD; i++) *key_at(r, i) = old[(size_t)r * DD + i];
    o = (struct sc3_ppr){ .vtcm = vt, .vtcm_size = VT, .M = MM, .pos = PP, .W = WW, .H = HH, .d = DD, .top = TOP, .x = x, .y = y, .proj = pr, .eps = 1e-6f, .wt = wt, .k = k, .kc = kc, .q = q, .scores = sc, .keep = keep };
#ifdef BADX
    ((uint16_t *)k)[(MM - 1) * DD + 3] = 0x7E00;
#endif
#ifdef BADQ
    ((uint16_t *)q)[(MM - 1) * HH * DD + 3] = 0x7E00;
#endif
    { const struct sc3_ppr s = o; o.what = SC3_PPR_SCORE; o.T = 1; o.norm = nq; o.bias = bq; o.top = N; bad += sc3_ppr_reset(&o) != -77; o = s; o.what = 0; bad += sc3_ppr_reset(&o) != -77; o = s; o.norm = nk; o.bias = bk; o.what = SC3_PPR_KEYS; o.d = 96; bad += sc3_ppr_reset(&o) != -77; o = s; }
    o.norm = nk; o.bias = bk; if ((rc = phase(SC3_PPR_KEYS)) != 0) { printf("%s rc %d\n", rc == -557 ? "DONE refused" : "FAIL", rc); return 0; } o.norm = nq; o.bias = bq; if (phase(SC3_PPR_INPUT)) { printf("FAIL input\n"); return 1; }
#ifdef FAST
    static float was[MM * 32u] A; memcpy(was, wt, sizeof was); o.k_norm = nk; o.k_bias = bk; if (!sc3_ppr_fits(&o)) { printf("FAIL does not fit\n"); return 1; } const uint32_t fs = SC3_PPR_FAST_B(N) / 2u;
    for (o.t0 = PP < TOP ? (TOP - PP) & ~31u : 0u; o.t0 < MM; o.t0 += o.T) { o.T = MM - o.t0 < GG ? MM - o.t0 : GG; if ((rc = phase(SC3_PPR_FSCORE)) != 0) { printf("%s rc %d\n", rc == -557 ? "DONE refused" : "FAIL", rc); return 0; }
        for (uint32_t t = 0; t < o.T; t++) for (uint32_t r = 0; r < PP + o.t0 + t + 1u; r++) { int v = ((const int16_t *)sc)[(size_t)(t / 2u) * fs * 2u + 2u * r + t % 2u]; const uint16_t h = v < 0 ? 0x8000 - v : v; __fp16 z; memcpy(&z, &h, 2); all[(size_t)(o.t0 + t) * ROWS + r] = z; }
        if ((rc = phase(SC3_PPR_FPICK)) != 0) { printf("FAIL pick %d\n", rc); return 1; } } memcpy(wt, was, sizeof was); cy[3] = cy[5]; cy[4] = cy[6]; printf("chunks of %u, ring of %u\n", (unsigned)o.nb, (unsigned)o.ring_n);
#else
    for (o.t0 = PP < TOP ? TOP - PP : 0u; o.t0 < MM; o.t0 += o.T) { o.T = MM - o.t0 < GG ? MM - o.t0 : GG; if (phase(SC3_PPR_SCORE)) { printf("FAIL score\n"); return 1; } memcpy(all + (size_t)o.t0 * ROWS, sc, (size_t)o.T * ROWS * 4u); if ((rc = phase(SC3_PPR_PICK)) != 0) { printf("FAIL pick %d\n", rc); return 1; } }
#endif
    for (int i = 0; i < 8; i++) if (rg[i].push_idx != rg[i].pop_idx) { printf("FAIL transfers left\n"); bad++; } for (int i = 0; i < 128; i++) bad += vt[VT + i] != 0xA5 || kc[sizeof kc - 128 + i] != 0xA5 || ((uint8_t *)(y + MM * WW))[i] != 0xA5 || ((uint8_t *)(keep + MM * WORDS))[i] != 0xA5 || ((uint8_t *)(sc + SC_FLOATS))[i] != 0xA5;
    for (uint32_t r = 0; r < N; r++) for (uint32_t i = 0; i < DD; i++) ((uint16_t *)flat)[(size_t)r * DD + i] = *key_at(r, i);
    FILE *f = fopen(CASE ".out", "wb"); if (!f) { printf("FAIL no file\n"); return 1; } fwrite(y, 2, MM * WW, f); fwrite(wt, 4, MM * 32u, f); fwrite(flat, 2, (size_t)N * DD, f); fwrite(all, 4, (size_t)MM * ROWS, f); fwrite(keep, 4, MM * WORDS, f); fclose(f);
    printf("%s cycles a token: input %llu, key %llu, scores %llu, choice %llu\n", bad ? "FAIL" : "DONE", cy[1] / MM, cy[2] / MM, cy[3] / MM, cy[4] / MM); return bad != 0; }
