/* The shares of sc3_pp_mat.c without data: every buffer carries the name of what it should hold. A reader looks before and after a pause,
 * so a writer that comes too early is seen; every result is counted. */
#include <stdio.h>
#include <stdlib.h>
#include <sched.h>
typedef struct { uint32_t q[256], in, out; } dma_ring; int sc3_ppx_poll(struct sc3_ppx *o, dma_ring *r, uint32_t tid);
static _Atomic uint32_t t_act[2][7], t_raw[SC3_PPX_NRAW], t_f16[SC3_PPX_NF][7], t_out[SC3_PPX_NO]; static _Atomic uint32_t *got, *got2, t_in[2][512], t_out2; /* inputs by DMA, and the second matrix */ static _Atomic uint32_t ahead, late; static _Atomic uint32_t bad; static __thread uint32_t rs;
static _Atomic uint32_t t_kf[4][7], t_sw[8][7]; /* with integers: the tokens' factors a pass, written and read by the same thread (the hook reads all), and the outputs' scales a chunk */
#ifndef SC3_PPX_KF
#define SC3_PPX_KF(p) ((p) & 3u)
#define SC3_PPX_KEEP 8u
#endif
static uint32_t BAD_P = ~0u; /* the pass that holds an infinity */
#define SC3_QK_ROW_SCALED(m) 0
#define TILES_OK(m, K) sc3_qk_tiles_ok(m, K)
static int sc3_qk_tiles_ok(uint32_t m, uint32_t K) { return K % 256u == 0; }
static uint32_t sc3_qk_tile_bytes(uint32_t m) { return m; }
static void nap(void) { rs = rs * 1103515245u + 12345u; const uint32_t k = rs >> 16; if (k % 97 == 0) sched_yield(); for (volatile uint32_t i = 0; i < k % 400u; i++) ; }
static void want(_Atomic uint32_t *t, uint32_t v, const char *n) { const uint32_t g = atomic_load(t); if (g != v && !atomic_fetch_add(&bad, 1)) { printf("FAIL %s holds %u instead of %u\n", n, g, v); fflush(stdout); } }
#define put(c, x) atomic_store_explicit(&(c)->v, x, memory_order_release)
static int act_share(const struct sc3_ppx *o, uint32_t p, uint32_t tid) { if (o->dma) for (uint32_t q = tid; 2u * q < rows(o, p); q += 7u) want(&t_in[buf(o, p)][q], p, "inputs"); atomic_store(&t_act[buf(o, p)][tid], ~0u); nap(); atomic_store(&t_kf[SC3_PPX_KF(p)][tid], p); atomic_store(&t_act[buf(o, p)][tid], p); return p == BAD_P && tid == 3 ? -55 : 1; }
static void queue_(dma_ring *r, uint32_t v) { if (r->in - r->out >= 255) { printf("FAIL ring full\n"); fflush(stdout); abort(); } r->q[r->in++ % 256] = v; }
static int load_chunk(struct sc3_ppx *o, dma_ring *r, uint32_t c) { atomic_store(&t_raw[c % SC3_PPX_NRAW], ~0u); queue_(r, c); return 1; }
static int load_pair(const struct sc3_ppx *o, dma_ring *r, uint32_t p, uint32_t q) { const uint32_t k = 2u * q + 1u < rows(o, p) ? 2u : 1u; atomic_store(&t_in[buf(o, p)][q], ~0u); atomic_store(&t_act[buf(o, p)][q % 7u], ~0u); for (uint32_t i = 0; i < k; i++) queue_(r, 0x80000000u | p << 12 | q << 1 | (i + 1u == k)); return (int)k; }
static int pop_one(struct sc3_ppx *o, dma_ring *r) { if (r->in == r->out) { atomic_fetch_add(&bad, 1); printf("FAIL nothing queued\n"); return -41; } const uint32_t g = r->q[r->out++ % 256]; if (g >> 31) { if (g & 1u) { if (g % 16u == 1u) nap(); atomic_store(&t_in[buf(o, g >> 12 & 0x7FFFFu)][g >> 1 & 511u], g >> 12 & 0x7FFFFu); } return 0; } nap(); atomic_store(&t_raw[g % SC3_PPX_NRAW], g); return 0; }
static void decode_share(struct sc3_ppx *o, uint32_t c, uint32_t tid) { want(&t_raw[c % SC3_PPX_NRAW], c, "stored chunk"); atomic_store(&t_f16[c % SC3_PPX_NF][tid], ~0u); nap(); atomic_store(&t_sw[c % SC3_PPX_KEEP][tid], c); atomic_store(&t_f16[c % SC3_PPX_NF][tid], c); want(&t_raw[c % SC3_PPX_NRAW], c, "stored chunk (late)"); }
static void mul_chunk(struct sc3_ppx *o, uint32_t c) { atomic_store(&t_out[c % SC3_PPX_NO], ~0u); for (int k = 0; k < 2; k++) { for (int t = 0; t < 7; t++) { want(&t_act[buf(o, c / o->nc)][t], c / o->nc, "activations"); want(&t_f16[c % SC3_PPX_NF][t], c, "unpacked chunk"); } nap(); } atomic_store(&t_out[c % SC3_PPX_NO], c); }
/* results taken by a hook, as a GDN layer's convolution: it reads the history pass p - 1 left (its last thread) and leaves another for p + 1 */
static _Atomic uint32_t t_hist[2][8192], hooked;
static void out_share(struct sc3_ppx *o, uint32_t c, uint32_t tid);
static void hook(const struct sc3_ppx *o, uint32_t c, uint32_t tid) { const uint32_t p = c / o->nc, j = c % o->nc; if (j >= o->nout || o->arg != &hooked) want(&bad, ~0u, "a chunk that is not the hook's");
    want(&t_hist[p & 1u][j], p, "history"); for (int t = 0; t < 7; t++) want(&t_kf[SC3_PPX_KF(p)][t], p, "factors of all tokens"); out_share((struct sc3_ppx *)o, c, tid); if (tid == 6u) { atomic_store(&t_hist[~p & 1u][j], ~0u); nap(); atomic_store(&t_hist[~p & 1u][j], p + 1u); } want(&t_hist[p & 1u][j], p, "history (late)"); atomic_fetch_add(&hooked, 1u); }
static void mul_second(struct sc3_ppx *o, uint32_t p) { atomic_store(&t_out2, ~0u); for (int t = 0; t < 7; t++) want(&t_act[buf(o, p)][t], p, "activations (second matrix)"); nap(); atomic_store(&t_out2, p); }
static void second_share(struct sc3_ppx *o, uint32_t p, uint32_t tid) { want(&t_out2, p, "results of the second matrix"); want(&t_kf[SC3_PPX_KF(p)][tid], p, "factors (second matrix)"); nap(); want(&t_out2, p, "results of the second matrix (late)"); atomic_fetch_add(&got2[p], 1u << 4 * tid); }
static void out_share(struct sc3_ppx *o, uint32_t c, uint32_t tid) { want(&t_out[c % SC3_PPX_NO], c, "results"); nap(); for (int t = 0; t < 7; t++) want(&t_sw[c % SC3_PPX_KEEP][t], c, "scales"); want(&t_kf[SC3_PPX_KF(c / o->nc)][tid], c / o->nc, "factors"); want(&t_out[c % SC3_PPX_NO], c, "results (late)"); atomic_fetch_add(&got[c], 1u << 4 * tid); (void)strips; (void)rows; }
