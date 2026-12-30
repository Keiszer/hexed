/* The order of steps of FSCORE (sc3_pp_rows_fast.inc) with eight real threads on the CPU, under the thread checker. In place of numbers there are marks: which chunk, unit and block something came from.
 * Transfers land only when their thread waits for them, and read their source then. ORDER: the lines of the file that the test takes, see rows_ctl.sh */
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define SC3_PPT_CTL
#include "sc3_pp_rows.h"
typedef struct { _Alignas(128) uint32_t w[32]; } HVX_Vector; typedef uintptr_t dma_addr_t; typedef struct dma_ring { struct { uint8_t *d; const uint8_t *s; uint32_t row, ss, ds, n; } q[256]; uint32_t in, out; } dma_ring;
#define INL static inline
#define TILE 2048u
#define SYNC() ((void)0)
#define END(o) ((o)->pos + (o)->M)
#define NOT_FINITE (-557)
INL uint32_t le(uint32_t a, uint32_t b) { return a < b ? a : b; }
INL HVX_Vector Q6_V_vsplat_R(uint32_t x) { HVX_Vector v; for (int i = 0; i < 32; i++) v.w[i] = x; return v; }
#define Q6_V_vzero() Q6_V_vsplat_R(0u)
static atomic_int wrong; static _Thread_local unsigned rs; static void nap(void) { rs = rs * 1103515245u + 12345u; for (unsigned n = rs >> 28; n > 11u; n--) sched_yield(); }
#define CK(c, ...) do { if (!(c)) { if (!atomic_fetch_add(&wrong, 1)) printf(__VA_ARGS__); } } while (0)
static bool gg_push2d(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t row, size_t ss, size_t ds, size_t n) { if (r->in - r->out >= 250u) return false; r->q[r->in % 256u].d = (uint8_t *)d; r->q[r->in % 256u].s = (const uint8_t *)s; r->q[r->in % 256u].row = row; r->q[r->in % 256u].ss = ss; r->q[r->in % 256u].ds = ds; r->q[r->in++ % 256u].n = n; return true; }
static int gg_pop_timeout(dma_ring *r, uint64_t us) { if (r->in == r->out) return 0; nap(); const uint32_t k = r->out++ % 256u; for (uint32_t j = 0; j < r->q[k].n; j++) for (uint32_t b = 0; b < r->q[k].row; b += 128u) memcpy(r->q[k].d + j * r->q[k].ds + b, r->q[k].s + j * r->q[k].ss + b, 8); return 1; } /* the first two words of every line */
#include "order_defs.h"
static uint32_t SEEN_BY[8192]; static struct sc3_ppr *cur;
static int scale_token(struct sc3_ppr *o, uint32_t t) { nap(); SEEN_BY[t]++; return 1; }
static void f_queries(struct sc3_ppr *o, uint32_t u) { nap(); for (uint32_t t = (o->u0 + u) * 32u; t < le((o->u0 + u + 1u) * 32u, o->T); t++) CK(SEEN_BY[o->t0 + t] == 1u, "queries of token %u before they were scaled\n", t); for (uint32_t i = 0; i < o->H * (o->d / 32u); i++) ((uint32_t *)(F_PLACE(o, u) + (size_t)i * TILE))[0] = 1u + o->u0 + u; }
static void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *wgt, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { nap(); const uint32_t q = *(const uint32_t *)act, k = *(const uint32_t *)wgt; CK(*(const uint32_t *)scl == 0x3C00u, "scale\n"); CK(k == cur->c0 + 1u, "keys of block %u, not %u\n", k - 1u, cur->c0);
    for (uint32_t i = 0; i < mt * kt; i++) CK(*(const uint32_t *)(act + (size_t)i * TILE) == q, "queries of two units\n"); for (uint32_t n = 0; n < nt; n++) for (uint32_t i = 0; i < kt; i++) CK(*(const uint32_t *)(wgt + (size_t)(n * kt + i) * TILE) == k + n, "keys: block %u at %u\n", *(const uint32_t *)(wgt + (size_t)(n * kt + i) * TILE), n);
    for (uint32_t m = 0; m < mt * nt; m++) for (uint32_t j = 0; j < 16u; j++) { uint32_t *w = (uint32_t *)(out + (size_t)m * TILE + j * 128u); w[0] = q; w[1] = k + m % nt; } }
static void f_join(HVX_Vector *y, const HVX_Vector *s, const uint32_t *sign, uint32_t H, uint32_t hs, uint32_t nb) { nap(); for (uint32_t b = 0; b < nb; b++) { for (uint32_t h = 0; h < H; h++) CK(s[h * hs + 16u * b].w[0] == s->w[0] && s[h * hs + 16u * b].w[1] == s->w[1] + b, "scores of two units\n"); y[b].w[0] = s[16u * b].w[0]; y[b].w[1] = s[16u * b].w[1]; } }
#include "order.h"
static struct sc3_ppr o; static dma_ring rg[8]; static int rcs[8];
static void *run(void *p) { const uint32_t t = (uint32_t)(uintptr_t)p; rs = rs + 77u * t + 1u; int rc; unsigned long idle = 0; while ((rc = fast_score(&o, rg + t, t)) == 0 || rc == 1) { if (atomic_load(&wrong)) { rc = -1; break; } if (rc) idle = 0; else { sched_yield(); if (++idle > 3000000ul) { CK(0, "thread %u stands still in phase %u\n", t, atomic_load(&o.phase)); rc = -38; break; } } } rcs[t] = rc; return NULL; }
int main(int c, char **v) { const int seeds = c > 1 ? atoi(v[1]) : 20; static const uint32_t cs[][7] = { /* M pos H d T nb ring */ { 160, 900, 4, 128, 160, 8, 10 }, { 100, 300, 2, 64, 64, 4, 9 }, { 400, 0, 1, 64, 400, 2, 8 }, { 33, 1000, 3, 128, 33, 16, 10 } };
    for (int s = 0; s < seeds; s++) { const uint32_t *k = cs[s % 4]; const uint32_t all = (k[0] + k[1] + 31u) / 32u, n = k[3] / 32u; memset(&o, 0, sizeof o); memset(rg, 0, sizeof rg); cur = &o; rs = 1u + 7919u * s; o.M = k[0]; o.pos = k[1]; o.H = k[2]; o.d = k[3]; o.nb = k[5]; o.ring_n = k[6]; o.what = SC3_PPR_FSCORE;
        uint8_t *vt = aligned_alloc(4096, 8u << 20), *kc = aligned_alloc(4096, (size_t)all * n * TILE + 4096u & ~4095ull); const size_t sb = (size_t)SC3_PPR_FAST_B(END(&o)) * ((k[4] + 31u) & ~31u); uint8_t *sc = aligned_alloc(4096, sb + 4095u & ~4095ull); float *wt = calloc(o.M, 128); memset(vt, 0xEE, 8u << 20); for (uint32_t b = 0; b < all; b++) for (uint32_t i = 0; i < n; i++) *(uint32_t *)(kc + (size_t)(b * n + i) * TILE) = b + 1u;
        o.vtcm = vt; o.vtcm_size = 8u << 20; o.kc = kc; o.scores = (float *)sc; o.wt = wt; o.k_norm = o.k_bias = (const float *)vt;
        for (o.t0 = 0; o.t0 < o.M && !atomic_load(&wrong); o.t0 += o.T) { o.T = le(o.M - o.t0, k[4]); memset(SEEN_BY, 0, sizeof SEEN_BY); memset(sc, 0xEE, sb); if (fast_reset(&o)) { puts("FAIL reset"); return 1; } atomic_store(&o.next, 0u); memset(o.th, 0, sizeof o.th);
            pthread_t th[8]; for (uintptr_t t = 0; t < 8u; t++) pthread_create(th + t, NULL, run, (void *)t); for (int t = 0; t < 8; t++) { pthread_join(th[t], NULL); CK(rcs[t] == 2 && rg[t].in == rg[t].out, "thread %d: %d, %u transfers left\n", t, rcs[t], rg[t].in - rg[t].out); }
            for (uint32_t t = 0; t < o.T; t += 2u) { const uint32_t rows = o.pos + o.t0 + le(t + 2u, o.T); for (uint32_t b = 0; b < (rows + 31u) / 32u; b++) { const uint32_t *w = (const uint32_t *)(sc + ((size_t)(t / 2u) * F_STRIDE(&o) + b) * 128u); CK(w[0] == t / 32u + 1u && w[1] == b + 1u, "scores of tokens %u and block %u: unit %d, block %d\n", t, b, (int)w[0] - 1, (int)w[1] - 1); } } }
        free(vt); free(kc); free(sc); free(wt); if (atomic_load(&wrong)) { printf("FAIL seed %d\n", s); return 1; } }
    printf("PASS %d\n", seeds); return 0; }
