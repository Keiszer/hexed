/* heads.c SEED: which thread may touch which head when, with real threads and no data (sc3_ppg_poll taken from sc3_pp_gdn.c by heads.py) */
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef uint64_t dma_addr_t; typedef struct { uint32_t push_idx, pop_idx, idx_mask; struct { _Atomic int wait, state, stuck; uint32_t h, e, c; } d[256]; } dma_ring;
#include "sc3_pp_gdn.h"
#define T 32u
enum { AC, KQ, S16, GH, KT, XO, HD, DL, U, DS, KB = 0x35800, QB = 0x37800, VB = 0x39800, ZB = 0x3B800, OB = 0x3D800 };
static uint32_t le(uint32_t a, uint32_t b) { return a < b ? a : b; }
static _Atomic int bad, table, at[32], in[32]; static uint32_t NC, HN, MT; static uint8_t *V; static __thread uint32_t rs;
static void wait_(void) { rs = rs * 1103515245u + 12345u; for (volatile uint32_t i = 0; i < (rs >> 20); i++) ; if (!(rs >> 28)) sched_yield(); }
#define FAIL(...) do { if (!atomic_exchange(&bad, 1)) { printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
/* steps of a head: 0 load, then for every chunk prep, HMX 1, solve, HMX 2, outputs, update; at last store */
static void step(uint32_t h, int k, const char *w) { if (atomic_exchange(&in[h], 1)) FAIL("two threads in head %u at %s", h, w); if (h && !atomic_load(&table)) FAIL("head %u before the scale is written", h);
    const int n = atomic_load(&at[h]), want = k == 0 ? 0 : k == 7 ? (int)(1 + 6 * NC) : n > 0 && (n - 1) % 6 == k - 1 && n <= (int)(6 * NC) ? n : -1; if (n != want) FAIL("%s of head %u out of turn (%d)", w, h, n); wait_(); atomic_store(&at[h], n + 1); atomic_store(&in[h], 0); }
/* the five buffers of a head: 1000 + c holds chunk c, -1 a transfer is under way. Memory is only addresses: BASE[e] + row and column. */
#define BASE(e) (0x100000000ull * ((e) + 1u))
static _Atomic int buf[32][5]; static _Atomic int stored[32][16]; static dma_ring rg[8]; static __thread dma_ring *mine; static int allstuck;
/* as on the DSP: a transfer that meets a page outside the TLB pauses, and with it all later ones of its thread, until that thread runs dmpoll */
static void gg_dmpoll(void) { for (uint32_t k = mine->pop_idx; k != mine->push_idx; k = (k + 1u) & 255u) atomic_store(&mine->d[k].stuck, 0); }
static uint32_t os_ = 4096, qs_ = 12288;
static bool gg_push2d(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t row, size_t ss, size_t ds, size_t n) {
    const uint32_t k = r->push_idx; if (((k + 1u) & 255u) == r->pop_idx) return false; const int out = d - (uintptr_t)V >= SC3_PPG_VTCM; const uint64_t vt = (out ? s : d) - (uintptr_t)V, m = out ? d : s; const uint32_t h = vt / SC3_PPG_HEAD, e = (vt % SC3_PPG_HEAD - KB) / 8192u, pitch = 2u * (e == 4u ? os_ : qs_);
    const uint64_t off = m - BASE(e); const uint32_t c = off / pitch / T; if (h >= HN || e > 4u || out != (e == 4u) || off % ((uint64_t)pitch * T) != (e < 2u ? h & 15u : h) * 256u || row != 256u || (out ? ds : ss) != pitch || (out ? ss : ds) != 256u || c >= NC || n != le(T, MT - c * T)) FAIL("transfer %u of head %u is wrong", e, h);
    atomic_store(&buf[h][e], out ? 2000 + (int)c : -1); r->d[k].h = h; r->d[k].e = e; r->d[k].c = c; atomic_store(&r->d[k].state, 0); atomic_store(&r->d[k].stuck, allstuck || !(rs >> 13 & 3u) || (k != r->pop_idx && atomic_load(&r->d[(k - 1u) & 255u].stuck))); atomic_store(&r->d[k].wait, 1 + (rs >> 16) % 5u); r->push_idx = (k + 1u) & 255u; return true; }
static int landed_(dma_ring *r, uint32_t k) { if (atomic_load(&r->d[k].state) == 2) return 1; if (atomic_load(&r->d[k].stuck)) return 0; if (atomic_fetch_sub(&r->d[k].wait, 1) != 1) return atomic_load(&r->d[k].state) == 2;
    const uint32_t h = r->d[k].h, e = r->d[k].e, c = r->d[k].c; if (e == 4u) { if (atomic_load(&buf[h][4]) != 2000 + (int)c) FAIL("head %u: chunk %u overwritten before it is stored", h, c); atomic_store(&buf[h][4], 0); atomic_fetch_add(&stored[h][c], 1); } else atomic_store(&buf[h][e], 1000 + (int)c); atomic_store(&r->d[k].state, 2); return 1; }
#define SC3_PPG_LANDED(r, k) landed_(r, k)
static int gg_pop_timeout(dma_ring *r, uint64_t us) { if (r->push_idx == r->pop_idx) return 0; while (!landed_(r, r->pop_idx)) { gg_dmpoll(); sched_yield(); } r->pop_idx = (r->pop_idx + 1u) & 255u; return 1; }
static void holds(uint32_t h, uint32_t e, uint32_t t0) { if (atomic_load(&buf[h][e]) != 1000 + (int)(t0 / T)) FAIL("head %u: buffer %u holds %d, not chunk %u", h, e, atomic_load(&buf[h][e]), t0 / T); }
static void gate_table(uint8_t *t) { for (int i = 0; i < 20; i++) { wait_(); sched_yield(); } atomic_store(&table, 1); }
static void state_in(const float *s, uint8_t *w) { step((uint32_t)((w - V) / SC3_PPG_HEAD), 0, "load"); } static void state_out(float *s, uint8_t *w) { step((uint32_t)((w - V) / SC3_PPG_HEAD), 7, "store"); }
static void prep(const struct sc3_ppg *o, uint8_t *w, uint32_t h, uint32_t t0, uint32_t n) { if (n != le(T, o->M - t0) || t0 != T * ((uint32_t)at[h] - 1u) / 6u / 1u * 1u && t0 / T != ((uint32_t)at[h] - 1u) / 6u) FAIL("wrong chunk"); holds(h, 0, t0); holds(h, 1, t0); step(h, 1, "prep"); holds(h, 0, t0); holds(h, 1, t0); }
static void solve(struct sc3_ppg *o, uint8_t *w, uint32_t h, uint32_t t0, uint32_t n) { holds(h, 2, t0); step(h, 3, "solve"); holds(h, 2, t0); } static void outputs(struct sc3_ppg *o, uint8_t *w, uint32_t h, uint32_t t0, uint32_t n) { if (atomic_load(&buf[h][4])) FAIL("head %u: outputs of chunk %u over unsaved ones", h, t0 / T); holds(h, 3, t0); step(h, 5, "outputs"); holds(h, 3, t0); } static void update(struct sc3_ppg *o, uint8_t *w, uint32_t h) { step(h, 6, "update"); }
static void hmx_mul(uint8_t *a, const uint8_t *b, const uint8_t *c, const uint8_t *s, uint32_t x, uint32_t y, uint32_t z) { const uint32_t h = (uint32_t)((a - V) / SC3_PPG_HEAD), k = (uint32_t)((a - V) % SC3_PPG_HEAD); if (k == GH) step(h, 2, "HMX 1"); if (k == U) step(h, 4, "HMX 2"); }
#define ask_state(...) ((void)0)
#define INL static inline
#include SRC
static struct sc3_ppg o; static int seed; static pthread_barrier_t start_;
static double secs(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void *run(void *p) { const uint32_t tid = (uint32_t)(size_t)p; rs = (uint32_t)seed * 7919u + tid * 104729u; int rc; double last = secs(); mine = rg + tid; pthread_barrier_wait(&start_); while ((rc = sc3_ppg_poll(&o, rg + tid, tid)) != 2) { if (rc < 0 || atomic_load(&bad)) return NULL; if (rc) last = secs(); else { sched_yield(); if (secs() - last > 3) { FAIL("thread %u waits for ever", tid); return NULL; } } } return NULL; }
int main(int c, char **a) { seed = atoi(a[1]); allstuck = seed % 4 == 3; static const uint32_t MM[] = { 1, 32, 33, 100, 200 }, HH[] = { 32, 32, 9, 2, 1 }; o.M = MM[seed % 5]; HN = o.heads = HH[seed / 5 % 5]; NC = (o.M + 31u) / 32u;
    V = aligned_alloc(128, (SC3_PPG_VTCM + 127u) & ~127u); static float st[32]; static __fp16 q[64]; o.vtcm = V; o.qs = qs_; o.os = os_; MT = o.M; for (int i = 0; i < 8; i++) rg[i].idx_mask = 255; o.state = (float *)V; o.k = (const __fp16 *)BASE(0); o.q = (const __fp16 *)BASE(1); o.v = (const __fp16 *)BASE(2); o.z = (const __fp16 *)BASE(3); o.norm = (const float *)V; o.out = (__fp16 *)BASE(4); (void)st; (void)q;
    if (sc3_ppg_reset(&o, 8u << 20)) { printf("FAIL reset\n"); return 1; } pthread_barrier_init(&start_, NULL, 8); pthread_t t[8]; for (size_t i = 0; i < 8; i++) pthread_create(&t[i], NULL, run, (void *)i); for (int i = 0; i < 8; i++) pthread_join(t[i], NULL);
    for (uint32_t h = 0; h < HN && !bad; h++) if (at[h] != (int)(2 + 6 * NC)) FAIL("head %u stopped at %d", h, at[h]); for (uint32_t h = 0; h < HN && !bad; h++) for (uint32_t c = 0; c < NC; c++) if (stored[h][c] != 1) FAIL("head %u: chunk %u stored %d times", h, c, stored[h][c]); if (!bad) printf("PASS\n"); return bad; }
