/* The control code of the drafter with eight real threads on the processor (ctl.sh): every block, section, group and result carries a stamp, and who uses it looks at the stamp. usage: ctl SEED n M pos */
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sched.h>
typedef uint64_t dma_addr_t; typedef struct { uint32_t push_idx, pop_idx, idx_mask; struct { uint64_t d, s; uint32_t row, ss, ds, n, wait; } q[256]; } dma_ring;
#include "sc3_dflash2.h"
#define TILE 2048u
#define INL static inline
INL uint32_t le(uint32_t a, uint32_t b) { return a < b ? a : b; }
static atomic_int fails; static __thread uint32_t rs; static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static void nap(void) { for (volatile uint32_t i = rnd() % 3000; i; i--) ; if (rnd() % 8 == 0) sched_yield(); }
static uint32_t ld(const void *p) { return atomic_load_explicit((const _Atomic uint32_t *)p, memory_order_relaxed); } static void st(void *p, uint32_t v) { atomic_store_explicit((_Atomic uint32_t *)p, v, memory_order_relaxed); }
static void bad(const char *f, ...) { if (atomic_fetch_add(&fails, 1) < 4) { va_list a; va_start(a, f); char b[300]; vsnprintf(b, sizeof b, f, a); va_end(a); printf("FAIL %s\n", b); } }
static struct sc3_df2_file file_; static struct sc3_df2 o; static uint8_t *vt; static const uint64_t W = 1ull << 60, KV = 2ull << 60; static _Atomic uint32_t back_[SC3_DF2_NL], used_blocks;
static bool gg_push2d(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t row, size_t ss, size_t ds, size_t n) { const uint32_t k = r->push_idx; if (((k + 1) & 255) == r->pop_idx) return false; r->q[k].d = d; r->q[k].s = s; r->q[k].row = row; r->q[k].ss = ss; r->q[k].ds = ds; r->q[k].n = n; r->q[k].wait = rnd() % 6 + (d >= KV ? 200 : s >= KV ? rnd() % 60 : 0); r->push_idx = (k + 1) & 255;
    if (d < KV) for (size_t j = 0; j < n; j++) st((void *)(uintptr_t)(d + j * ds), 0x0BADBAD0u); return true; }
static int landed(dma_ring *r) { const uint32_t k = r->pop_idx; if (r->q[k].wait) { r->q[k].wait--; return 0; } return 1; }
static int gg_pop_timeout(dma_ring *r, uint64_t us) { const uint32_t k = r->pop_idx; const uint64_t s = r->q[k].s, d = r->q[k].d; void *to = (void *)(uintptr_t)d;
    if (d >= KV) { const uint32_t l = (d - KV) / SC3_DF2_KV_LAYER; for (uint32_t j = 0; j < r->q[k].n; j++) { const uint32_t v = ld((void *)(uintptr_t)(s + (uint64_t)j * r->q[k].ss)); if (v != 0x4B000000u + l) bad("stored for layer %x: %x", l, v); } atomic_fetch_add(&back_[l], 1); }
    else if (s >= KV) for (uint32_t j = 0; j < r->q[k].n; j++) st((void *)(uintptr_t)(d + (uint64_t)j * r->q[k].ds), 0x4B000000u + (uint32_t)((s - KV) / SC3_DF2_KV_LAYER));
    else if (s >= W + file_.stream) st(to, (uint32_t)((s - W - file_.stream) / SC3_DF2_BLK));
    else { uint32_t i = 6; while (s - W < file_.sec[i]) i--; st(to, 0x5E000000u + i); }
    atomic_thread_fence(memory_order_release); r->pop_idx = (k + 1) & 255; return 1; }
#define SC3_DF2_LANDED(r) landed(r)
#define SC3_PPM_SOFT_HMX 1
#include "ctl_body.inc"
/* the unit takes every block of the schedule once, in order; a short piece belongs to A */
static uint32_t next_, pair_; void df2_pair(uint8_t *out, const uint8_t *act, uint8_t *const *w, uint32_t loops, uint32_t range, const uint8_t *bank, uint32_t four) {
    for (int t = 0; t < 7; t++) if (get(&o.prog[t]) <= o.th[7].s) bad("the unit multiplies in phase %x, thread %x has not finished it", o.th[7].s, t);
    if (range == SC3_DF2_BLK) { const uint32_t m0 = blk_of(&o, next_); uint32_t m = 0; while (m + 1 < SC3_DF2_NM && file_.m[m + 1].blk <= m0) m++; const uint32_t s = sc3_df2_sec(m); LOOK(vt + O_PAR + (s & 1u) * SC3_DF2_PAR_B, 0x5E000000u + s, "%sbank of section %x for %x", ""); for (int i = 0; i < 2; i++) { for (uint32_t l = 0; l < loops; l++) LOOK(w[l] - (l & four) * 32768u, blk_of(&o, next_ + (l >> four)), "%sweights: block %x for %x", ""); if (rnd() % 64 == 0) nap(); } next_ += loops >> four; st(out, 0xD0000000u + m); st(out + 2048, 0xD0000000u + m); }
    else { const uint32_t b = pair_ / o.pb, gr = four ? 16u : 32u, per = (gr - 1u) << four, g = next_ + b / per * gr; LOOK(vt + O_RING + g % SLOTS * SC3_DF2_BLK, blk_of(&o, g), "%sbank: block %x for %x", ""); const uint8_t *at = w[0] - (pair_ % o.pb) * (range >> four) - (b % per & four) * 32768u; LOOK(at, blk_of(&o, g + 1u + (b % per >> four)), "%sshort matrix: block %x for %x", ""); if (pair_ % o.pb == 0) st(out, 0xA0000000u + b); pair_++; } }
static dma_ring rg[8]; static uint32_t seed; static atomic_int done_;
static void *run(void *p) { const uint32_t t = (uint32_t)(uintptr_t)p; rs = seed * 7919u + t * 104729u + 1u; uint32_t still = 0; for (;;) { const int rc = sc3_df2_poll(&o, &rg[t], t); if (rc == 1) { still = 0; continue; } if (rc) { if (rc < 0) bad("thread %x: %x", t, (uint32_t)rc); break; } if (++still > 40000000u) { bad("thread %x stands still in phase %x", t, o.th[t].s); sc3_df2_fail(&o, -38); break; } if (still % 64 == 0) sched_yield(); }
    if (atomic_load(&o.err) == 0 && t < 7 && rg[t].push_idx != rg[t].pop_idx) bad("transfers left in thread %x", t); atomic_fetch_add(&done_, 1); return NULL; }
int main(int c, char **v) { if (c < 5) return 2; seed = atoi(v[1]); file_.magic = SC3_DF2_MAGIC; file_.version = SC3_DF2_VERSION; if (getenv("FOUR")) for (uint32_t i = 0; i < SC3_DF2_NM; i++) if (i != SC3_DF2_SEL && i != SC3_DF2_P) file_.four[i / 32u] |= 1u << i % 32u;
    if (!sc3_df2_layout(&file_, 248320, 512) || !sc3_df2_file_ok(&file_, file_.bytes)) return 3; vt = aligned_alloc(65536, 8u << 20); memset(vt, 0, 8u << 20); static float a_[8] __attribute__((aligned(128)));
    o.vtcm = vt; o.vtcm_size = 8u << 20; o.f = &file_; o.w = W; o.kv = KV; o.n = atoi(v[2]); o.M = atoi(v[3]); o.pos = atoi(v[4]); o.taps = (void *)a_; o.cs = o.emb = o.gate = a_; if (sc3_df2_reset(&o)) return 4; for (int i = 0; i < 8; i++) rg[i].idx_mask = 255;
    pthread_t h[8]; for (uintptr_t t = 0; t < 8; t++) pthread_create(&h[t], NULL, run, (void *)t); for (int t = 0; t < 8; t++) pthread_join(h[t], NULL);
    if (!fails) { uint32_t want = o.nseq - (o.M ? file_.m[SC3_DF2_A].nblk : 0); if (next_ != want || (o.M && pair_ != 3880)) bad("the unit took %x blocks and %x pairs", next_, pair_); for (int l = 0; l < 5; l++) if (back_[l] != 4 * o.ntg) bad("layer %x: %x transfers back", l, back_[l]); }
    puts(fails ? "FAIL" : "PASS"); return fails != 0; }
