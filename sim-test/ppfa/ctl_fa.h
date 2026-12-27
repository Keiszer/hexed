/* stands in for the data steps of sc3_pp_fa.c: who touches which buffer when */
#include <stdio.h>
#include <stdlib.h>
#include <sched.h>
#include <unistd.h>
#define SYNC() ((void)0)
#define R_ SC3_PPA_RING
typedef void dma_ring;
static atomic_int bad, mat_at = -1, mat_n[8], normed[2048], tiled[2][64], st[R_], part[R_], n_out[1024]; static int FAIL_AT = -1, REFUSE = -1, dry = 1; static _Thread_local unsigned rs;
static void nap(void) { rs = rs * 1103515245u + 12345u; const unsigned r = rs >> 16 & 63; if ((rs >> 8) % 1500u == 0u) usleep(1500); /* now and then a thread falls far behind */ else if (r < 4) sched_yield(); else for (volatile unsigned i = 0; i < r * 8; i++); }
#define BAD(...) do { if (!atomic_exchange(&bad, 1)) { printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
static int matrix(struct sc3_ppa *o, uint32_t i, const __fp16 *x, uint32_t K, __fp16 *y, uint32_t R, uint32_t check) { if (REFUSE == (int)i) return -77; if (check != (i == (o->only_kv ? 1u : 0u))) BAD("check of matrix %u", i); if (o->only_kv && i != 1u && i != 2u) BAD("matrix %u without need", i); if (!dry) for (int k = 0; k < 8; k++) if (atomic_exchange(&mat_n[k], 0)) BAD("matrix prepared while in use"); mat_at = i; return 0; }
#define sc3_ppx_poll(m, r, tid) mat_poll(tid, p)
static int mat_poll(uint32_t tid, uint32_t p) { static const int w[7] = { 0, 1, 2, -1, -1, -1, 3 }; if (mat_at != w[p]) BAD("phase %u with matrix %d", p, (int)mat_at); nap(); if (FAIL_AT == 3000 + (int)p && tid == 3) return -41; if (atomic_fetch_add(&mat_n[tid], 1) < 3) return 1; atomic_store(&mat_n[tid], 0); return 2; }
static int norm_token(const struct sc3_ppa *o, uint32_t t, uint32_t tid) { static atomic_int own[1024]; const uint32_t g = (o->pos + t) / 4 % 1024; if (atomic_fetch_add(&own[g], 1)) BAD("two threads in one group of rows"); nap(); atomic_fetch_sub(&own[g], 1); if (FAIL_AT == (int)t) return -55; atomic_fetch_add(&normed[t], 1); return 1; }
static void bias(const struct sc3_ppa *o) {}
static void tile_block(const struct sc3_ppa *o, uint32_t kv, uint32_t b) { for (uint32_t t = 0; t < o->M; t++) if (normed[t] != 1) { BAD("token %u in the cache %d times", t, (int)normed[t]); break; } atomic_fetch_add(&tiled[kv][b], 1); }
/* st: unit * 8 + stage: 1 inputs, 2 scores, 3 sums, 0 free */
static void unit_in(const struct sc3_ppa *o, uint32_t u) { for (int k = 0; k < 2; k++) for (uint32_t b = 0; b < (o->pos + o->M + 31) / 32; b++) if (tiled[k][b] != 1) { BAD("tiles %d %u", k, b); return; } if (st[u % R_]) BAD("unit %u overwrites", u); nap(); st[u % R_] = u * 8 + 1; }
static void unit_scores(const struct sc3_ppa *o, uint32_t u) { if (st[u % R_] != u * 8 + 1) BAD("scores of %u too early", u); nap(); st[u % R_] = u * 8 + 2; }
static int unit_soft(const struct sc3_ppa *o, uint32_t u, uint32_t q) { if (st[u % R_] != u * 8 + 2) BAD("softmax of %u at the wrong time", u); if (FAIL_AT == 4000 + (int)u) return -55; nap(); if (atomic_fetch_or(&part[u % R_], 1 << q) >> q & 1) BAD("part %u twice", q); return 1; }
static void unit_sums(const struct sc3_ppa *o, uint32_t u) { if (st[u % R_] != u * 8 + 2 || atomic_exchange(&part[u % R_], 0) != 0xFFFF) BAD("sums of %u too early", u); nap(); st[u % R_] = u * 8 + 3; }
static void unit_out(const struct sc3_ppa *o, uint32_t u) { if (st[u % R_] != u * 8 + 3) BAD("results of %u too early", u); nap(); st[u % R_] = 0; atomic_fetch_add(&n_out[u], 1); }
int sc3_ppa_poll(struct sc3_ppa *o, dma_ring *r, uint32_t tid);
#ifdef SC3_QWEN4_QSA_BLOCKS
int sc3_ppa_poll_lists(struct sc3_ppa *o, dma_ring *r, uint32_t tid);
/* over lists: what each step of a block and head finds done. Segments of 64 tokens; their blocks have 32, 16 or 8 tokens and up to 24 groups of new pools */
struct plan { uint32_t n, words, groups, news; }; static struct plan PL[1024]; static atomic_int planned[32], biased, ring[SC3_PPL_RING]; static struct { atomic_int key[24], val[24], qry[8], sc[8], part[8], sm[8], gate[8]; } E[1024][2];
#define SC3_CTL_SEG 64u
static struct plan *plan_at(const struct sc3_ppa *o, uint32_t t) { return &PL[t]; }
static uint32_t plan_seg(const struct sc3_ppa *o) { return SC3_CTL_SEG; }
static void list_bias(const struct sc3_ppa *o) { nap(); biased = 1; }
static void plan_blocks(const struct sc3_ppa *o, uint32_t k) { uint32_t t = k * SC3_CTL_SEG; const uint32_t end = le(o->M, t + SC3_CTL_SEG), cut = 32u >> (k % 3); nap(); for (uint32_t i = 0; i < o->M; i++) if (normed[i] != 1) { BAD("plan before the cache is full"); break; } for (; t < end; t += cut) { PL[t].groups = (t * 7 + 3) % 25; PL[t].n = le(cut, end - t); } atomic_fetch_add(&planned[k], 1); }
static int gated(const struct sc3_ppa *o, uint32_t t, uint32_t kv) { const uint32_t n = PL[t].n; for (int h = 0; h < 8; h++) if (E[t][kv].gate[h] != (int)((n + 7) / 8)) return 0; return 1; }
static void fresh(const struct sc3_ppa *o) { const uint32_t t = o->bt; for (uint32_t k = 0; k * SC3_CTL_SEG < o->M; k++) if (planned[k] != 1) BAD("segment %u planned %d times", k, (int)planned[k]); if (!biased) BAD("no bias"); if (t || o->kv) { uint32_t p = (t ? t : o->M) - 1; while (!PL[p].n) p--; if (!gated(o, p, t ? o->kv : 0)) BAD("block %u starts before the one before it ends", t); } }
static void list_query(const struct sc3_ppa *o, uint32_t h) { fresh(o); nap(); atomic_fetch_add(&E[o->bt][o->kv].qry[h], 1); }
static atomic_int flushed; static _Thread_local struct { int g, value, t, kv, left; } SL[8]; static _Thread_local int sent_, popped_;
static void list_flush(const struct sc3_ppa *o, uint32_t k) { for (uint32_t i = 0; i < o->M; i++) if (normed[i] != 1) { BAD("rows written back before they are there"); break; } nap(); if (atomic_fetch_or(&flushed, 1 << k) >> k & 1) BAD("written back twice"); }
static uint8_t *list_slot(const struct sc3_ppa *o, uint32_t tid, uint32_t s) { return (uint8_t *)(uintptr_t)s; }
static void list_full(const struct sc3_ppa *o, uint8_t *slot, uint32_t g, uint32_t value) {} /* rows of fewer bits: unpacked where they lie */
static int list_load(const struct sc3_ppa *o, dma_ring *r, uint8_t *slot, uint32_t g, uint32_t value) { const uint32_t s = (uint32_t)(uintptr_t)slot; if (flushed != 15) BAD("loads before the rows are written back"); if (s >= SC3_PPL_LD || SL[s].left) BAD("slot %u in use", s); if (g >= PL[o->bt].groups) BAD("group %u of %u", g, PL[o->bt].groups); nap(); const int n = 1 + g % 8; SL[s].g = g; SL[s].value = value; SL[s].t = o->bt; SL[s].kv = o->kv; sent_ += n; SL[s].left = sent_; if (FAIL_AT == 5000 && g == 3) return -41; return n; }
static int list_wait(dma_ring *r, uint32_t n) { popped_ += n; if (popped_ > sent_) BAD("waits for more than was sent"); nap(); return 0; }
static void list_tile(const struct sc3_ppa *o, uint32_t tid, uint32_t s_, uint32_t g, uint32_t value) { const uint32_t t = o->bt, kv = o->kv; if (!SL[s_].left || SL[s_].left > popped_ || SL[s_].g != g || SL[s_].value != value || SL[s_].t != t || SL[s_].kv != kv) BAD("group %u from the wrong rows", g); SL[s_].left = 0; fresh(o); nap(); atomic_fetch_add(value == 1 ? &E[t][kv].val[g] : &E[t][kv].key[g], 1); }
static void list_scores(const struct sc3_ppa *o, uint32_t h) { const uint32_t t = o->bt, kv = o->kv; for (uint32_t g = 0; g < PL[t].groups; g++) if (E[t][kv].key[g] != 1 || E[t][kv].val[g] != 1) BAD("scores of %u before group %u", t, g); if (E[t][kv].qry[h] != 1) BAD("scores without query"); if (ring[h % SC3_PPL_RING]) BAD("scores of head %u over weights in use", h); ring[h % SC3_PPL_RING] = h + 1; nap(); atomic_fetch_add(&E[t][kv].sc[h], 1); }
static int list_soft(const struct sc3_ppa *o, uint32_t h, uint32_t q) { const uint32_t t = o->bt, kv = o->kv; if (E[t][kv].sc[h] != 1 || ring[h % SC3_PPL_RING] != h + 1) BAD("softmax of %u head %u too early", t, h); if (FAIL_AT == 4000 + (int)t) return -55; nap(); if (atomic_fetch_or(&E[t][kv].part[h], 1 << q) >> q & 1) BAD("part twice"); return 1; }
static void list_sums(const struct sc3_ppa *o, uint32_t h) { const uint32_t t = o->bt, kv = o->kv; if (E[t][kv].part[h] != 0xFFFF || ring[h % SC3_PPL_RING] != h + 1) BAD("sums of %u without weights", t); nap(); ring[h % SC3_PPL_RING] = 0; atomic_fetch_add(&E[t][kv].sm[h], 1); }
static void list_gate(const struct sc3_ppa *o, uint32_t h, uint32_t r, uint32_t e) { const uint32_t t = o->bt, kv = o->kv; if (E[t][kv].sm[h] != 1) BAD("gate of %u too early", t); if (r % 8 || e > PL[t].n) BAD("rows %u to %u", r, e); nap(); atomic_fetch_add(&E[t][kv].gate[h], 1); }
#ifdef SC3_PP_INT /* integers: masks and banks, too; a group's keys and values come and are arranged together */
static atomic_int masked[1024][2], banked;
static void ai_query(const struct sc3_ppa *o, uint32_t h) { list_query(o, h); }
static void ai_masks(const struct sc3_ppa *o, uint32_t q) { fresh(o); nap(); if (atomic_fetch_or(&masked[o->bt][o->kv], 1 << q) >> q & 1) BAD("mask %u twice", q); }
static void ai_banks(const struct sc3_ppa *o) { fresh(o); nap(); if (atomic_fetch_add(&banked, 1)) BAD("banks twice"); }
static uint8_t *ai_slot(const struct sc3_ppa *o, uint32_t tid, uint32_t s) { return list_slot(o, tid, s); }
static int ai_load(const struct sc3_ppa *o, dma_ring *r, uint32_t tid, uint32_t s, uint32_t g) { return list_load(o, r, list_slot(o, tid, s), g, 2); }
static void ai_group(const struct sc3_ppa *o, uint32_t tid, uint32_t s, uint32_t g) { list_tile(o, tid, s, g, 2); atomic_fetch_add(&E[o->bt][o->kv].val[g], 1); }
static void ai_scores(const struct sc3_ppa *o, uint32_t h) { if (banked != 1) BAD("no banks"); list_scores(o, h); }
static int ai_soft(const struct sc3_ppa *o, uint32_t tid, uint32_t h, uint32_t q) { (void)tid; if (masked[o->bt][o->kv] != 0xFFFF) BAD("softmax without masks"); return list_soft(o, h, q); }
static void ai_sums(const struct sc3_ppa *o, uint32_t h) { if (banked != 1) BAD("no banks"); list_sums(o, h); }
static void ai_gate(const struct sc3_ppa *o, uint32_t h, uint32_t r, uint32_t e) { list_gate(o, h, r, e); }
#endif
#endif
