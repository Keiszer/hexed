/* The shares of sc3_pp_mat.c and sc3_pp_mat_few.inc without data, for ctl.c. Every buffer carries the name of what it should hold; a reader looks before and after a pause. And every access is
 * checked for its order: each thread has a clock for all threads, the counters hand clocks over from release to acquire as the C memory model says, and an access that the last write, or a write that
 * an earlier read, does not come before in that sense is an error even when it happened to go well: on the DSP it need not. */
#define INT_ON(p) 1
#ifndef SC3_QK_BYTES_K
#define SC3_QK_BYTES_K 8192u
#endif
static int sc3_qk_bytes_ok(uint32_t m, uint32_t K, uint32_t o) { return o; }
#include "../ppmat/ctl_shares.h"
#include <pthread.h>
#include <unistd.h>
typedef struct { uint32_t v, wt, wc, rd[8]; } tag; static pthread_mutex_t big = PTHREAD_MUTEX_INITIALIZER; static uint32_t clk[8][8]; static __thread uint32_t me; static struct { const void *c; uint32_t k[8]; } cnt[1024]; /* a thread's clock counts from 1 */
static tag f_rest[8]; static int f_half; static tag f_raw[8][3], f_place[64][2], f_scl[1152], f_out[576], f_side[8], f_in[4]; static _Atomic uint32_t f_unit[144], f_part[32], f_other[16], f_strip[1152]; static int BAD_POP = -1; /* the thread whose transfer never lands */
static inline uint32_t few_place(const struct sc3_pxf *o, uint32_t p); static _Atomic uint32_t f_after[8];
static void err_(const char *n, uint32_t g, uint32_t v) { if (!atomic_fetch_add(&bad, 1)) { printf("FAIL %s holds %u instead of %u\n", n, g, v); fflush(stdout); } }
static void rd(tag *t, uint32_t v, const char *n) { pthread_mutex_lock(&big); if (t->v != v) err_(n, t->v, v); else if (t->wc > clk[me][t->wt]) { if (!atomic_fetch_add(&bad, 1)) printf("FAIL %s: nothing orders the read after its write\n", n); } t->rd[me] = clk[me][me]; pthread_mutex_unlock(&big); }
static void wr(tag *t, uint32_t v, const char *n) { pthread_mutex_lock(&big); int e = t->wc > clk[me][t->wt]; for (int i = 0; i < 8; i++) e |= t->rd[i] > clk[me][i]; if (e && !atomic_fetch_add(&bad, 1)) printf("FAIL %s: overwritten without order\n", n); t->v = v; t->wt = me; t->wc = clk[me][me]; pthread_mutex_unlock(&big); }
static uint32_t *of(const void *c) { uint32_t i = ((uintptr_t)c >> 2) % 1024u; while (cnt[i].c && cnt[i].c != c) i = (i + 1u) % 1024u; cnt[i].c = c; return cnt[i].k; }
static void merge(uint32_t *a, const uint32_t *b) { for (int i = 0; i < 8; i++) if (a[i] < b[i]) a[i] = b[i]; }
/* with a gap one pair comes late, the last one in the gap or one before it, and a thread that has nothing left to unpack then sleeps on the old count: the rare orders in which a thread could take a place too soon, or leave without asking */
static const struct sc3_pxf *lag_o; static uint32_t lag_pair, lag_me; static __thread int lagged;
static uint32_t few_get(atomic_uint *c) { pthread_mutex_lock(&big); const uint32_t v = atomic_load(c); merge(clk[me], of(c)); pthread_mutex_unlock(&big);
    if (lag_o && !lagged && me == lag_me && c == &lag_o->mul && v < lag_o->ns && v + 8u > lag_o->ns && atomic_load(&lag_o->strip) >= 2u * lag_o->np && lag_o->th[me].nload == lag_o->th[me].ndec) { lagged = 1; usleep(60000); } return v; }
static void few_add(atomic_uint *c) { pthread_mutex_lock(&big); merge(of(c), clk[me]); clk[me][me]++; atomic_fetch_add(c, 1u); pthread_mutex_unlock(&big); }
static void few_put(atomic_uint *c, uint32_t v) { pthread_mutex_lock(&big); memcpy(of(c), clk[me], 32); clk[me][me]++; atomic_store(c, v); pthread_mutex_unlock(&big); }
#define GETF(c) few_get(c)
static uint32_t few_up(uint32_t v, uint32_t a) { return (v + a - 1u) / a * a; }
static uint32_t dice(void) { rs = rs * 1103515245u + 12345u; return rs >> 16; }
static int few_there(dma_ring *r) { if (r->in == r->out) err_("a look at an empty ring", 0, 1); return dice() % 3u == 0u; }
static int few_push_strip(const struct sc3_pxf *o, dma_ring *r, uint32_t tid, uint32_t k, uint32_t s) { wr(&f_raw[tid][k], ~0u, "raw buffer"); atomic_fetch_add(&f_strip[s], 1u); queue_(r, 0x40000000u | tid << 20 | k << 16 | s); return 0; }
static int few_push_side(const struct sc3_pxf *o, dma_ring *r, uint32_t tid) { queue_(r, 0x20000000u | tid); return 0; }
static int few_pop(dma_ring *r) { if (r->in == r->out) { err_("a wait for nothing", 0, 1); return -41; } const uint32_t g = r->q[r->out % 256];
    r->out++; if (g >> 31) { nap(); if (g & 1u) wr(&f_in[g >> 1 & 3u], 1u, "inputs"); return 0; } nap(); if (g >> 30) { if ((g >> 20 & 7u) == (uint32_t)BAD_POP && (g & 0xFFFFu) > 40u) return -41; wr(&f_raw[g >> 20 & 7u][g >> 16 & 3u], g & 0xFFFFu, "raw buffer"); } else wr(&f_side[g & 7u], 1u, "the other work's matrix"); return 0; }
static void few_unpack(const struct sc3_pxf *o, uint32_t tid, uint32_t k, uint32_t s) { const uint32_t q = o->q; tag *p = &f_place[few_place(o, s / q)][s % q]; rd(&f_raw[tid][k], s, "stored strip"); if (lag_o && s == 2u * lag_pair) usleep(20000); wr(p, ~0u, "a pair's place"); nap(); if (q == 2u) wr(&f_scl[s], s + 1u, "scales"); wr(p, s, "a pair's place"); rd(&f_raw[tid][k], s, "stored strip (late)"); }
static void few_mul(const struct sc3_pxf *o, uint32_t p, uint32_t n) { if (few_place(o, p) + n > o->ns) err_("places beyond the last", 0, 1); for (int k = 0; k < 2; k++, nap()) { for (uint32_t t = 0; t < (o->m->M + 1u) / 2u; t++) rd(&f_in[t], 2u, "inputs"); if (o->q == 1u) for (uint32_t t = 0; t < 7u; t++) rd(&f_rest[t], t ? 1u : 2u, "the rest of the tile and the ones"); const uint32_t q = o->q; for (uint32_t i = q * p; i < q * (p + n); i++) rd(&f_place[few_place(o, p) + i / q - p][i % q], i, k ? "unpacked strip (late)" : "unpacked strip"); } while (n--) wr(&f_out[p + n], p + n + 1u, "results"); }
static void few_take(const struct sc3_pxf *o, uint32_t u, uint32_t tid) { for (uint32_t t = 0; t < (o->m->M + 1u) / 2u; t++) rd(&f_in[t], 2u, "the tokens' factors"); for (uint32_t p = u * o->ps; p < le(o->np, (u + 1u) * o->ps); p++) { rd(&f_out[p], p + 1u, "results"); if (o->q == 1u) continue; rd(&f_scl[2u * p], 2u * p + 1u, "scales"); rd(&f_scl[2u * p + 1u], 2u * p + 2u, "scales"); } nap(); atomic_fetch_add(&f_unit[u], 1u); }
static void few_store(const struct sc3_pxf *o, uint32_t u) { if (u < o->ntake) err_("a unit that is not to be stored", 0, 1); few_take(o, u, 0u); }
/* a later step takes the places that the gap has freed, each thread one of them, and nobody may touch them again */
static int few_after(const struct sc3_pxf *o, void *r, uint32_t tid) { const uint32_t s = (o->nf + tid + o->rot) % o->ns; if (atomic_fetch_add(&f_after[tid], 1u)) err_("asked again", 0, 1); if (o->nf + tid < o->ns) for (int h = 0; h < 2; h++) wr(&f_place[s][h], 0xAAAAu, "a freed place"); return 0; }
static void few_ahead(const struct sc3_pxf *o, uint32_t k) { atomic_fetch_add(&f_part[k], 1u); }
static void few_side(const struct sc3_pxf *o, uint32_t k, uint32_t tid) { for (int t = 0; t < 8; t++) rd(&f_side[t], 1u, "the other work's matrix"); nap(); atomic_fetch_add(&f_other[k], 1u); }
/* the inputs, in place of those of ../ppmat/ctl_shares.h, which know nothing of the order */
static void few_near_in(const struct sc3_ppx *m, uint32_t q) { wr(&f_in[q], 1u, "inputs"); } static void few_ones(const struct sc3_pxf *o) { wr(&f_rest[0], 2u, "the ones"); }
static int few_act(uint32_t M, uint32_t tid) { if (f_half) { nap(); wr(&f_rest[tid], 1u, "the rest of the tile"); } if (2u * tid < M) { rd(&f_in[tid], 1u, "inputs"); nap(); wr(&f_in[tid], 2u, "inputs"); } return 1; }
#define act_share(o, p, tid) few_act((o)->M, tid)
