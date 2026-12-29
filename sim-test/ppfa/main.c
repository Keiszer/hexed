/* NORM, TILES and ATT of sc3_pp_fa.c in the simulator, eight threads by turns, HMX in software (as in sim-test/ppmat). The matrices are tested there. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_fa.h"
#define A __attribute__((aligned(4096)))
#define SEQ 128
#include "lists.h"
#ifndef SCALE
#define SCALE 0.0625f
#endif
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
/* transfers below */ unsigned int sim_dmpoll(void) { return 0; }
int sc3_ppx_reset(struct sc3_ppx *o, uint32_t n) { return 0; } int sc3_ppx_poll(struct sc3_ppx *o, dma_ring *r, uint32_t tid) { return 2; } /* tested in sim-test/ppmat */
static uint8_t kc[2 * SEQ * 288] A, vc[2 * SEQ * 288] A;
/* KIND (SC3_KV_TYPES): the cache in 5 or 4 bits. It lies in pl; kc and vc take the same rows in 8 bits before and after, for ref.c */
#ifndef KIND
#define KIND 0u
#endif
static uint8_t pl[2][2 * SEQ * 288 + 128] A, was[2][2 * SEQ * 288] A; static uint32_t kind_of(int m) { return m ? SC3_KV_V(KIND) : SC3_KV_K(KIND); }
static void whole(int m, uint8_t *to) { const uint32_t t = kind_of(m); for (int h = 0; h < 2; h++) sc3_kv_full(t, pl[m] + h * sc3_kv_plane(t, SEQ), to + h * SEQ * 288, SEQ / 4); }
static void pack_rows(void) { memset(pl, 0x7E, sizeof pl); for (int m = 0; m < 2; m++) for (int h = 0; h < 2; h++) for (int p = 0; p < PP; p++) { const uint8_t *r = (m ? vc : kc) + (h * SEQ + p) * 288; const uint32_t t = kind_of(m); uint8_t *to = pl[m] + h * sc3_kv_plane(t, SEQ);
    static float x[256] A; for (int i = 0; i < 256; i++) x[i] = ((const int8_t *)r)[i] * ((const float *)(const void *)(r + 256))[i / 32]; if (t) sc3_kv_store(t, x, to, p); else memcpy(to + p * 288, r, 288); } whole(0, was[0]); whole(1, was[1]); }
/* Transfers arrive when they are waited for. They read what is in memory: rows of this batch only after they were written back (seen: one flag for 32 bytes) */
static struct { dma_addr_t d, s; size_t n, ss, ds, rows; } tr[8][256]; static uint32_t in[8], out[8]; static uint8_t back[2][2 * SEQ * 9]; static int badrow; static unsigned long long moves, strided;
bool sim_push2d(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n, size_t ss, size_t ds, size_t rows) { const unsigned t = (unsigned)(uintptr_t)r - 1; if (in[t] - out[t] >= 255) return false; const unsigned k = in[t]++ % 256; tr[t][k].d = d; tr[t][k].s = s; tr[t][k].n = n; tr[t][k].ss = ss; tr[t][k].ds = ds; tr[t][k].rows = rows; strided += rows > 1 && ss != n; return true; }
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { return sim_push2d(r, d, s, n, n, n, 1); }
int sim_pop(dma_ring *r, uint64_t us) { const unsigned t = (unsigned)(uintptr_t)r - 1; if (in[t] == out[t]) return 0; const unsigned k = out[t]++ % 256; moves++;
    for (size_t j = 0; j < tr[t][k].rows; j++) { const uint8_t *s = (const uint8_t *)(uintptr_t)tr[t][k].s + j * tr[t][k].ss;
    if (KIND) { const int m = s >= pl[1]; const size_t g = sc3_kv_group(kind_of(m)), a = (size_t)(s - pl[m]); if (s < pl[0] || a + tr[t][k].n > sizeof pl[0] || a % g || tr[t][k].n % g) badrow |= 2; else for (size_t i = a; i < a + tr[t][k].n; i += 32) { const unsigned row = i / g % (SEQ / 4) * 4; if (row + 3 >= PP && row < PP + MM && !back[m][i / 32]) badrow |= 1; }
      memcpy((uint8_t *)(uintptr_t)tr[t][k].d + j * tr[t][k].ds, s, tr[t][k].n); continue; }
    const uint8_t *c = s >= vc && s < vc + sizeof vc ? vc : kc;
    if (s < c || s + tr[t][k].n > c + sizeof kc) badrow |= 2; else for (size_t i = 0; i < tr[t][k].n; i += 288) { const unsigned row = (unsigned)(s + i - c) / 288; if (row % SEQ >= PP && row % SEQ < PP + MM) for (int b = 0; b < 9; b++) if (!back[c == vc][row * 9 + b]) badrow |= 1; }
    memcpy((uint8_t *)(uintptr_t)tr[t][k].d + j * tr[t][k].ds, s, tr[t][k].n); } return 1; }
int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t n, qurt_mem_cache_op_t op, qurt_mem_cache_type_t ty) { const uint8_t *s = (const uint8_t *)(uintptr_t)a, *c = KIND ? s >= pl[1] ? pl[1] : pl[0] : s >= vc && s < vc + sizeof vc ? vc : kc; if (KIND) { if (s < c || s + n > c + sizeof kc || (s - c) % 32 || n % 32) { badrow |= 4; return 1; } memset(back[c == pl[1]] + (s - c) / 32, 1, n / 32); return 0; } if (s < c || s + n > c + sizeof kc || op != QURT_MEM_CACHE_FLUSH || ty != QURT_MEM_DCACHE) { badrow |= 4; return 1; } memset(back[c == vc] + (s - c) / 32, 1, n / 32); return 0; }
#ifndef LEAN
#define LEAN 0 /* 1: queries normalized in place, results where the inputs were */
#endif
static uint8_t vt[SC3_PPA_VTCM + 128] A, work[SC3_PPA_WORK(MM, LEAN) + 128] A; static __fp16 x[MM * 2048] A, y[MM * 2048] A; static struct sc3_ppa o; static unsigned long long soft, busy[SC3_PPA_N + 1];
/* rows beyond the batch are skipped after a look at them; infinities do not come out, as on the DSP */
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { const unsigned long long t0 = hexagon_sim_read_pcycles(); if (*(const uint32_t *)scl != 0x3C00u) { printf("FAIL scale\n"); exit(9); }
    for (uint32_t m = 0; m < mt; m++) for (uint32_t r = 0; r < 32; r++) { const uint16_t *a = (const uint16_t *)(act + m * kt * 2048) + r / 2 * 64 + (r & 1); int nz = 0; for (uint32_t k = 0; k < kt && !nz; k++) for (int c = 0; c < 32; c++) nz |= a[k * 1024 + 2 * c];
        for (uint32_t n = 0; n < nt; n++) { HVX_Vector s = Q6_V_vzero(); const HVX_Vector *v = (const HVX_Vector *)(w + n * kt * 2048); if (nz) for (uint32_t k = 0; k < kt; k++) for (int c = 0; c < 16; c++) s = Q6_Vsf_vdmpyacc_VsfVhfVhf(s, v[k * 16 + c], Q6_V_vsplat_R(a[k * 1024 + 4 * c] | (uint32_t)a[k * 1024 + 4 * c + 2] << 16));
            float f[32] __attribute__((aligned(128))); *(HVX_Vector *)f = s; __fp16 *q = (__fp16 *)(out + (m * nt + n) * 2048) + r / 2 * 64 + (r & 1); for (int j = 0; j < 32; j++) { q[2 * j] = (__fp16)f[j]; uint16_t u; memcpy(&u, q + 2 * j, 2); if ((u & 0x7C00) == 0x7C00) { u = (u & 0x8000) | 0x7BFF; memcpy(q + 2 * j, &u, 2); } } } }
    soft += hexagon_sim_read_pcycles() - t0; }
#ifdef SC3_PP_INT
static uint32_t twice_clipped[2]; static int rows_now(void); /* rows of the block under way */
#define INT_TWICE
#define INT_ROWS rows_now()
#define INT_SKIP(kt, row, strip) ((row) >= rows_now())
#include "../hmx_int_soft.h"
static int rows_now(void) { return *(const uint32_t *)((const uint8_t *)o.y + (size_t)o.bt * 4096u); } /* struct plan starts with n */
#endif
int main(void) {
    const uint8_t *q = kase; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; memset(vt, 0xFF, sizeof vt); memset(vt + SC3_PPA_VTCM, 0xA5, 128); /* fast memory starts as NaN */ memset(work, 0x7E, sizeof work);
    memcpy(work, q, MM * 18432); q += MM * 18432; o.q_norm = (const float *)q; o.k_norm = o.q_norm + 256; o.rope = o.q_norm + 512; q += 2048 + MM * 256; memcpy(kc, q, sizeof kc); memcpy(vc, q + sizeof kc, sizeof vc);
#ifdef BADX
    ((__fp16 *)work)[(MM - 1) * 8192 + 700] = BADX;
#endif
    o.vtcm = vt; o.vtcm_size = SC3_PPA_VTCM; o.M = MM; o.pos = PP; o.seq_max = SEQ; o.x = x; o.lean = LEAN; o.y = LEAN ? x : y; o.eps = 1e-6f; o.scale = SCALE; o.k_cache = kc; o.v_cache = vc; static uint8_t near_[8 * SC3_PPA_NEAR_B] A; o.near = near_;
#ifdef TWO
    o.two = 1u;
#endif
#ifdef DIRECT
    o.direct = 1u;
#ifdef TABLE
    o.table = 1u;
#endif
#endif
#ifdef HELP
    o.help = 1u; /* the thread of the matrix unit does vector work, too */
#endif
 o.work = work;
#if LISTS
    static uint32_t list[MM * 512] A; for (int t = 0; t < MM; t++) if ((PP + t + 1) / 4 > LISTS) for (int k = 0; k < LISTS; k++) list[t * 512 + k] = pick(PP + t, k); o.list = list;
#endif
    if (KIND) { pack_rows(); o.k_cache = pl[0]; o.v_cache = pl[1]; o.kinds = KIND; }
#ifdef KVONLY
    static uint8_t before[2][sizeof kc], full[2][sizeof kc]; const size_t kb = KIND ? sizeof pl[0] < sizeof kc ? sizeof pl[0] : sizeof kc : sizeof kc; memcpy(before[0], o.k_cache, kb); memcpy(before[1], o.v_cache, kb); int again = 0;
AGAIN:;
#endif
    if (sc3_ppa_reset(&o)) { printf("FAIL reset\n"); return 1; }
#ifdef SC3_PP_INT
    if (o.ints != (LISTS > 0 && o.list != NULL)) { printf("FAIL integers %u\n", o.ints); return 1; }
#endif
    uint32_t done = 0, idle = 0; int rc = 0;
    while (done != (2u << SC3_PP_VEC) - 1u && rc >= 0) { int moved = 0; for (unsigned t = 0; t <= SC3_PP_VEC && rc >= 0; t++) { if (done >> t & 1) continue; const uint32_t p = o.th[t].phase < SC3_PPA_N ? o.th[t].phase : SC3_PPA_ATT; const unsigned long long a = hexagon_sim_read_pcycles(), s1 = soft; rc = sc3_ppa_poll(&o, (dma_ring *)(uintptr_t)(t + 1), t); if (t < SC3_PP_VEC) busy[p] += hexagon_sim_read_pcycles() - a - (soft - s1); if (rc == 2) done |= 1u << t; moved |= rc != 0; }
        idle = moved ? 0 : idle + 1; if (idle > 40) { printf("FAIL no thread can go on\n"); return 1; } }
#ifdef BADX
    printf("rc %d\n%s\n", rc, rc == -55 ? "PASS" : "FAIL"); return rc != -55;
#endif
    if (rc < 0) { printf("FAIL rc %d\n", rc); return 1; }
#ifdef KVONLY /* first the whole layer, then only its keys and values from the same state, with NaN for queries: the same cache */
    if (!again) { again = 1; memcpy(full[0], o.k_cache, kb); memcpy(full[1], o.v_cache, kb); memcpy(o.k_cache, before[0], kb); memcpy(o.v_cache, before[1], kb); memset(work, 0x7E, MM * 16384); memset(o.gated, 0x7E, MM * 8192); o.list = NULL; o.only_kv = 1u; for (int t = 0; t < 8; t++) in[t] = out[t] = 0; goto AGAIN; }
    int d = 0; for (size_t i = 0; i < kb; i++) d += o.k_cache[i] != full[0][i] || o.v_cache[i] != full[1][i]; int w = 0; for (size_t i = 0; i < MM * 8192u; i++) w += ((uint8_t *)o.gated)[i] != 0x7E; int ch = 0; for (size_t i = 0; i < kb; i++) ch += full[0][i] != before[0][i];
    printf("%s keys and values alone: %d bytes differ, %d bytes of results written, %d bytes of keys new\n", d || w || !ch ? "FAIL" : "PASS", d, w, ch); return d || w || !ch;
#endif
    for (int t = 0; t < 8; t++) if (in[t] != out[t]) badrow |= 8;
    if (badrow) { printf("FAIL transfers: %d (1 rows not written back, 2 outside the cache, 4 write-back outside it, 8 left over)\n", badrow); return 1; }
    for (int i = 0; i < 128; i++) if (vt[SC3_PPA_VTCM + i] != 0xA5 || work[SC3_PPA_WORK(MM, LEAN) + i] != 0x7E) { printf("FAIL wrote past the end\n"); return 1; }
    if (KIND) { whole(0, kc); whole(1, vc); for (int m = 0; m < 2; m++) for (int h = 0; h < 2; h++) for (int p = 0; p < SEQ; p++) if ((p < PP || p >= PP + MM) && memcmp((m ? vc : kc) + (h * SEQ + p) * 288, was[m] + (h * SEQ + p) * 288, 288)) { printf("FAIL another row changed: %d %d %d\n", m, h, p); return 1; } }
    FILE *f = fopen(OUTF, "wb"); fwrite(o.gated, 8192, MM, f); fwrite(kc, 1, sizeof kc, f); fwrite(vc, 1, sizeof vc, f); fclose(f);
#ifdef SC3_PP_INT
    if (twice_clipped[1]) { printf("FAIL %u coarse sums clipped\n", twice_clipped[1]); return 1; }
    printf("cycles: %u fine sums clipped, %u scores clipped\n", twice_clipped[0], clipped);
#endif
    printf("cycles of all threads: norm %llu, tiles %llu, attention %llu; transfers %llu, %llu of them in pairs\nDONE\n", busy[SC3_PPA_NORM], busy[SC3_PPA_TILES], busy[SC3_PPA_ATT], moves, strided); return 0; }
