/* The batched MoE block's control code with eight real threads on this computer. The shares only label what they write and check the labels of what they read;
 * vector clocks travel with the counters, so every access that no counter orders after the one before it is found, whatever the timing. usage: ctl M KIND SEED; KIND: how experts are chosen: 0 evenly, 1 a few very popular, 2 the same 8 for all */
#include <pthread.h>
#ifndef SC3_YIELD /* twins/twins.h: two shares on one thread */
#define SC3_YIELD() ((void)0)
#endif
#include <stdatomic.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
typedef uint64_t dma_addr_t; typedef struct { uint64_t d[2048], s[2048]; uint32_t n[2048], len[2048], real[2048], id[2048]; atomic_int done[2048]; int in, out, load; } dma_ring; /* load: transfers as the engine counts them, 8 rows of results in one; its ring holds 255 */ typedef struct { char b[128]; } HVX_Vector;
#define SC3_QUASAR_KERN_H
#define SC3_QK_ROW_SCALED(m) 0
static uint32_t sc3_qk_tile_bytes(uint32_t m) { return m; } static int sc3_qk_tiles_ok(uint32_t m, uint32_t K) { return m != 0; }
#ifndef SC3_PP_INT /* with it: a layer in integers (sc3_pp_moe_int.inc) */
#define SC3_PPM_NFI SC3_PPM_NF
#define NDEC_ SC3_PPM_NF
#define F_B SC3_PPM_F16_B
#else
#define NDEC_ SC3_PPM_NFI
#define F_B SC3_PPM_INT_B
#endif
#define __fp16 uint16_t
#include "pp_moe_h.h"
#define INL static inline
INL uint32_t le(uint32_t a, uint32_t b) { return a < b ? a : b; }
#define DIE(...) do { printf("FAIL " __VA_ARGS__); printf("\n"); fflush(stdout); _Exit(1); } while (0)
enum { HV = SC3_PPM_HVX }; static uint32_t M, E = 256, *truth, TBX = 472; /* bytes of an experts' tile; the shared expert has the widest */
#define SC3_PPM_NEXT(r) ((uint32_t)(r)->in & 2047u)
#define SC3_PPM_LANDED(r, k) landed(r, k)
#ifndef ENGINE
static struct sc3_ppm PPM;
#else /* the engine's own request, wake-up, hand-over and worker loop around the same shares: engine.inc */
#include "engine_ctx.h"
#define PPM ctx.ppm
#endif
/* ---- order: clk[t][u] = how far thread u had come in what t knows; a cell remembers its last writer and the readers since ---- */
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static __thread uint32_t me; static uint32_t clk[8][8], with[sizeof(struct sc3_ppm) / 128 + 1][8];
struct cell { uint32_t wt, we, r[8]; }; static struct cell c_rwraw, c_rw[8], c_act[2][8], c_ld[2][8], c_turn[2][8], c_lg[2], c_raw[4], c_f16[12][8], c_gu[8], c_hid[8], c_sw[4][3][8], c_hs[4][8], c_out[4], c_sort, c_cnt[8], c_put[8], c_phase, *c_row, *c_ids;
static uint32_t (*ctr_clk(struct sc3_ppm_ctr *c))[8] { return &with[((char *)c - (char *)&PPM) / 128]; }
static uint32_t get(struct sc3_ppm_ctr *c) { pthread_mutex_lock(&mu); const uint32_t v = atomic_load(&c->v); for (int i = 0; i < 8; i++) if ((*ctr_clk(c))[i] > clk[me][i]) clk[me][i] = (*ctr_clk(c))[i]; pthread_mutex_unlock(&mu); return v; }
static void put(struct sc3_ppm_ctr *c, uint32_t v) { pthread_mutex_lock(&mu); for (int i = 0; i < 8; i++) if (clk[me][i] > (*ctr_clk(c))[i]) (*ctr_clk(c))[i] = clk[me][i]; atomic_store(&c->v, v); clk[me][me]++; pthread_mutex_unlock(&mu); }
static void add(struct sc3_ppm_ctr *c) { pthread_mutex_lock(&mu); for (int i = 0; i < 8; i++) { if (clk[me][i] > (*ctr_clk(c))[i]) (*ctr_clk(c))[i] = clk[me][i]; else clk[me][i] = (*ctr_clk(c))[i]; } atomic_fetch_add(&c->v, 1u); clk[me][me]++; pthread_mutex_unlock(&mu); }
static void access_(struct cell *c, int write, const char *what) { pthread_mutex_lock(&mu); if (c->we > clk[me][c->wt]) DIE("RACE on %s: thread %u after thread %u", what, me, c->wt);
    if (write) for (int i = 0; i < 8; i++) if (c->r[i] > clk[me][i]) DIE("RACE on %s: thread %u overwrites what thread %d reads", what, me, i);
    if (write == 1) { c->wt = me; c->we = clk[me][me]; memset(c->r, 0, sizeof c->r); } else if (!write) c->r[me] = clk[me][me]; pthread_mutex_unlock(&mu); }
#define RD(c) access_(&(c), 0, #c)
#define WR(c) access_(&(c), 1, #c)
#define SORTED do { RD(c_sort); for (int t_ = 0; t_ < HV; t_++) RD(c_put[t_]); } while (0) /* the passes are known and every thread has placed its tokens */
#define ROUTING RD(c_phase)                    /* routing uses the same memory as the passes */
#define PASSES access_(&c_phase, 2, "routing memory")
static uint32_t rwraw, rwf[HV], act[2][HV], ld[2][256], turned[2][HV], lg[2], rawt[4], rawid[4], f16t[12][HV], swt[4][3][HV], hst[4][HV], gu[8], hid[HV], outt[4], *rowt /* [9M][4] */, done_sum[SC3_PPM_MAX_M], sum_n; static uint8_t vt[SC3_PPM_VTCM];
static uint32_t slot(uint64_t a, uint32_t b, uint32_t z) { return (uint32_t)((a - (uint64_t)(uintptr_t)vt - b) / z); }
/* stored chunks: a transfer lands at any moment after it was queued, whether or not its owner looks; its order counts from the queueing */
static uint32_t raw_find(uint64_t a, uint32_t len) { const uint64_t lo = a - (uint64_t)(uintptr_t)vt - SC3_PPM_RAW; if (lo % SC3_PPM_RAW_B || lo / SC3_PPM_RAW_B >= 4u || len > SC3_PPM_RAW_B) DIE("chunk at no slot"); return (uint32_t)(lo / SC3_PPM_RAW_B); }
static pthread_mutex_t ml = PTHREAD_MUTEX_INITIALIZER;
static void land(dma_ring *r, uint32_t k) { pthread_mutex_lock(&ml); if (!atomic_load(&r->done[k])) { const uint32_t z = raw_find(r->d[k], r->len[k]); if (rawid[z] != r->id[k]) DIE("a transfer lands in a slot that is used again"); rawt[z] = (uint32_t)r->s[k]; atomic_store(&r->done[k], 1); } pthread_mutex_unlock(&ml); }
/* STUCK: every transfer pauses until its own thread waits for it, which runs dmpoll (a page outside the TLB on the DSP): the step must still come to its end */
#ifndef STUCK
#define STUCK 0
#endif
static int landed(dma_ring *r, uint32_t k) { if (!STUCK && !atomic_load(&r->done[k]) && rand() % 2) land(r, k); return atomic_load(&r->done[k]); }
/* a transfer: the router, inputs of a pass (row of the buffer), stored weights, or a quarter of results on their way to o->rows */
enum { T_RW, T_IN, T_RAW, T_OUT };
static bool gg_push2d(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t row, size_t ss, size_t ds, size_t n) { if (r->load >= 255) return false; r->load++; r->real[r->in & 2047] = 1; r->d[r->in & 2047] = d; r->s[r->in & 2047] = s; r->n[r->in & 2047] = T_RAW; if (d == (uintptr_t)vt + SC3_PPM_RWRAW) { ROUTING; WR(c_rwraw); rwraw = 0; r->n[r->in & 2047] = T_RW; } else { static atomic_uint ids; const uint32_t k = r->in & 2047, z = raw_find(d, (uint32_t)(row * n)); PASSES; WR(c_raw[z]); pthread_mutex_lock(&ml); rawt[z] = 0; r->len[k] = (uint32_t)(row * n); rawid[z] = r->id[k] = atomic_fetch_add(&ids, 1u) + 1u; atomic_store(&r->done[k], 0); pthread_mutex_unlock(&ml); } r->in++; return true; }
static void queue(dma_ring *r, uint32_t kind, uint64_t d, uint64_t s, uint32_t real) { if (r->load + (int)real > 255 || r->in - r->out >= 2047) DIE("ring full"); r->load += (int)real; r->real[r->in & 2047] = real; r->d[r->in & 2047] = d; r->s[r->in & 2047] = s; r->n[r->in++ & 2047] = kind; }
static atomic_int dma_fail; /* the n-th wait from now runs out of time */
static int gg_pop_timeout(dma_ring *r, uint64_t us) { if (atomic_load(&dma_fail) && atomic_fetch_sub(&dma_fail, 1) == 1) return -1; if (r->in == r->out) DIE("waiting with nothing queued"); const int k = r->out++ & 2047; r->load -= (int)r->real[k]; for (int i = rand() % 3; i > 0; i--) sched_yield();
    switch (r->n[k]) { case T_RW: WR(c_rwraw); rwraw = 1; break; case T_RAW: land(r, (uint32_t)k); break;
    case T_IN: WR(c_ld[r->d[k] >> 8][me]); __atomic_store_n(&ld[r->d[k] >> 8][r->d[k] & 255], (uint32_t)r->s[k], __ATOMIC_RELAXED); break;
    default: { const uint32_t z = (uint32_t)r->d[k]; WR(c_row[z]); if (rowt[z]) DIE("row %u written twice", z / 4u); rowt[z] = (uint32_t)r->s[k]; } } return 1; }
/* a weight address names expert, role and part */
static uint32_t name(uint32_t e, uint32_t role, uint32_t j) { return e == E ? 0xC0000000u + (role << 24) + j * SC3_PPM_RAW_B : (e * 12u + role * 4u + j + 1u) * 256u * TBX; }
static void sc3_qk_tiles_f16(uint32_t mode, const uint8_t *s, uint32_t K, const float *mul, uint32_t q0, uint32_t q1, void *d) { ROUTING; RD(c_rwraw); WR(c_rw[me]); if (!rwraw) DIE("router decoded before it was loaded"); if (q0 != 64u * me / HV || q1 != 64u * (me + 1u) / HV) DIE("router share"); rwf[me] = 1; }
static uint32_t poison; /* the token before this one holds an infinity */
static int act_share(const struct sc3_ppm *a, uint32_t first, uint32_t n, uint8_t *dst, uint32_t tid) { ROUTING; WR(c_act[slot((uintptr_t)dst, 0, SC3_PPM_ACT_B)][tid]); act[slot((uintptr_t)dst, 0, SC3_PPM_ACT_B)][tid] = first + 1u; return !poison || poison <= first || poison > first + n; }
static int load_rows(struct sc3_ppm *a, dma_ring *r, uint32_t p, uint32_t tid) { const uint32_t b = p & 1u, n = a->pass[p].n;
#ifdef ENGINE
    if (!atomic_load(&flushed)) DIE("inputs by DMA without a cache flush");
#endif
    PASSES; SORTED; for (int t = 0; t < HV; t++) access_(&c_turn[b][t], 2, "inputs in use"); WR(c_ld[b][tid]);
    for (uint32_t i0 = 2u * tid; i0 < n; i0 += 2u * HV) for (uint32_t i = i0; i < le(n, i0 + 2u); i++) { if (i && a->list[a->pass[p].first + i] <= a->list[a->pass[p].first + i - 1]) DIE("tokens of a pass out of order"); __atomic_store_n(&ld[b][i], 0u, __ATOMIC_RELAXED); queue(r, T_IN, b << 8 | i, a->pass[p].first + i + 1u, i == i0); a->th[tid].pushed++; } a->th[tid].in[b] = a->th[tid].pushed; return 0; }
static void turn_share(struct sc3_ppm *a, uint32_t p, uint32_t tid) { const uint32_t b = p & 1u; for (int t = 0; t < HV; t++) RD(c_ld[b][t]); for (uint32_t i = 0; i < a->pass[p].n; i++) if (__atomic_load_n(&ld[b][i], __ATOMIC_RELAXED) != a->pass[p].first + i + 1u) DIE("pass %u: input %u not loaded", p, i); WR(c_turn[b][tid]); turned[b][tid] = p + 1u; }

static int route_share(struct sc3_ppm *a, dma_ring *r_, uint32_t p, uint32_t tid) { ROUTING; RD(c_lg[p & 1u]); if (lg[p & 1u] != p + 1u) DIE("scores of pass %u not ready", p); const uint32_t f = p * SC3_PPM_ROWS, n = le(SC3_PPM_ROWS, a->M - f); for (uint32_t r = n * tid / HV; r < n * (tid + 1u) / HV; r++) { WR(c_ids[f + r]); memcpy(a->ids + (f + r) * 8u, truth + (f + r) * 8u, 32); } return 0; }
static void decode_share(struct sc3_ppm *a, uint32_t c, uint32_t tid); static void hidden_share(struct sc3_ppm *a, uint32_t p, uint32_t tid); static int out_share(struct sc3_ppm *a, dma_ring *r, uint32_t p, uint32_t j, uint32_t tid); static int sum_share(struct sc3_ppm *a, dma_ring *r, uint32_t tid);
static void hmx_mul(uint8_t *out, const uint8_t *in, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt);
#ifdef SC3_PP_INT /* what the integer step leaves for later: scales by the unpacking, the tokens' new factors by the hidden step */
static void decode_int(struct sc3_ppm *a, uint32_t c, uint32_t tid); static void hidden_int(struct sc3_ppm *a, uint32_t p, uint32_t tid);
#define hmx_int(o, i, w, b, m, n, k) hmx_mul(o, i, w, NULL, m, n, k)
static void ints_reset(struct sc3_ppm *a) { a->ints = 1u; a->nf = SC3_PPM_NFI; }
#endif
static int sort_count(const struct sc3_ppm *a, uint32_t tid); static void sort_plan(struct sc3_ppm *a), sort_place(struct sc3_ppm *a, uint32_t tid);
static int count_seen(const struct sc3_ppm *a, uint32_t tid) { for (uint32_t t = a->M * tid / HV; t < a->M * (tid + 1u) / HV; t++) RD(c_ids[t]); WR(c_cnt[tid]); return sort_count(a, tid); }
static void plan_seen(struct sc3_ppm *a) { PASSES; for (int t = 0; t < HV; t++) WR(c_cnt[t]); WR(c_sort); sort_plan(a); }
static void place_seen(struct sc3_ppm *a, uint32_t tid) { if (rand() % 4 == 0) usleep(rand() % 200); RD(c_sort); WR(c_cnt[tid]); for (uint32_t t = a->M * tid / HV; t < a->M * (tid + 1u) / HV; t++) RD(c_ids[t]); WR(c_put[tid]); sort_place(a, tid); }
#include "ctl_body.inc"
static uint32_t from(uint32_t c) { uint32_t p = c / NCH; while (NDEC_ == NCH && p && PPM.pass[p].e == PPM.pass[p - 1u].e) p--; return p * NCH + c % NCH; } /* the chunk whose unpacking this one uses */
static uint32_t want(const struct sc3_ppm *a, uint32_t c) { return name(a->pass[c / NCH].e, c % NCH / 4u, c % 4u); }
static void decode_share(struct sc3_ppm *a, uint32_t c, uint32_t tid) { PASSES; if (rand() % 16 == 0) usleep(rand() % 100); /* a slow thread, so that a missing wait shows */ SORTED; const uint32_t z = raw_find((uintptr_t)raw_at(a, c), a->pass[c / NCH].e == E ? SC3_PPM_RAW_B : 256u * TBX); RD(c_raw[z]); WR(c_f16[c % NDEC_][tid]); if (rawt[z] != want(a, c)) DIE("chunk %u: other weights in its slot", c); f16t[c % NDEC_][tid] = c + 1u; }
#ifdef SC3_PP_INT
static void sw_all(uint32_t p, uint32_t role) { for (int t = 0; t < HV; t++) { RD(c_sw[PPM.pass[p].set % SC3_PPM_KEEP][role][t]); if (swt[PPM.pass[p].set % SC3_PPM_KEEP][role][t] != PPM.pass[p].e + 1u) DIE("pass %u: scales of role %u are of another", p, role); } }
static void decode_int(struct sc3_ppm *a, uint32_t c, uint32_t tid) { const uint32_t p = c / NCH, role = c % NCH / 4u; decode_share(a, c, tid); WR(c_sw[a->pass[p].set % SC3_PPM_KEEP][role][tid]); swt[a->pass[p].set % SC3_PPM_KEEP][role][tid] = a->pass[p].e + 1u; }
#endif
static void hidden_share(struct sc3_ppm *a, uint32_t p, uint32_t tid) { PASSES; WR(c_hid[tid]); for (int i = 0; i < 8; i++) { RD(c_gu[i]); if (gu[i] != p + 1u) DIE("pass %u: product %d not ready", p, i); } hid[tid] = p + 1u; }
#ifdef SC3_PP_INT
static void hidden_int(struct sc3_ppm *a, uint32_t p, uint32_t tid) { sw_all(p, 0u); sw_all(p, 1u); hidden_share(a, p, tid); WR(c_hs[p % SC3_PPM_KEEP][tid]); hst[p % SC3_PPM_KEEP][tid] = p + 1u; }
#endif
static void hmx_mul(uint8_t *out, const uint8_t *in, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { const uint32_t i = PPM.th[HV].seq, A = npa(&PPM); if (rand() % 3 == 0) usleep(rand() % 200); /* at times slower than the others, so that a missing wait shows */ if (nt == 8u) { ROUTING; WR(c_lg[i & 1u]); for (int t = 0; t < HV; t++) if (RD(c_rw[t]), RD(c_act[i & 1u][t]), !rwf[t] || act[i & 1u][t] != i * SC3_PPM_ROWS + 1u) DIE("routing pass %u not ready", i); lg[i & 1u] = i + 1u; return; }
    const uint32_t c = i - A, p = c / NCH, j = c % NCH; PASSES; SORTED; if (mt != (PPM.pass[p].n + 31u) / 32u) DIE("rows of pass %u", p); for (int t = 0; t < HV; t++) { RD(c_f16[c % NDEC_][t]); if (j < 8u) RD(c_turn[p & 1u][t]); else RD(c_hid[t]); if (f16t[slot((uintptr_t)w, SC3_PPM_F16, F_B)][t] != from(c) + 1u) DIE("chunk %u not decoded", c); if (j < 8u ? turned[slot((uintptr_t)in, 0, SC3_PPM_ACT_B)][t] != p + 1u : hid[t] != p + 1u) DIE("chunk %u: input not ready", c); }
    if (j < 8u) { if (out != vt + SC3_PPM_G + j * 0x10000u) DIE("product %u in another place", j); WR(c_gu[j]); gu[j] = p + 1u; } else { WR(c_out[j - 8u]); } if (j >= 8u) outt[slot((uintptr_t)out, SC3_PPM_OUT, SC3_PPM_OUT_B)] = p + 1u; }
static int out_share(struct sc3_ppm *a, dma_ring *r, uint32_t p, uint32_t j, uint32_t tid) { PASSES; SORTED; RD(c_out[j]); if (outt[j] != p + 1u) DIE("pass %u: result %u not there", p, j);
#ifdef SC3_PP_INT
    sw_all(p, 2u); for (int t = 0; t < HV; t++) { RD(c_hs[p % SC3_PPM_KEEP][t]); if (hst[p % SC3_PPM_KEEP][t] != p + 1u) DIE("pass %u: the tokens' factors are of another", p); }
#endif
    const uint32_t n = a->pass[p].n, pr = (n + 1u) / 2u; for (uint32_t q = 2u * (pr * tid / HV); q < le(n, 2u * (pr * (tid + 1u) / HV)); q++) { const uint32_t z = a->pass[p].first + q; queue(r, T_OUT, z * 4u + j, (a->list[z] << 9 | a->pass[p].e) + 1u, (q - 2u * (pr * tid / HV)) % SC3_PPM_SLOT_R == 0u); a->th[tid].pushed++; } return 0; }
static int sum_share(struct sc3_ppm *a, dma_ring *r, uint32_t tid) { SORTED; if (r->in != r->out) DIE("results still on their way"); for (uint32_t t = a->M * tid / HV; t < a->M * (tid + 1u) / HV; t++) { for (uint32_t k = 0; k < SC3_PPM_ENT; k++) for (int j = 0; j < 4; j++) if (RD(c_row[a->where[t * SC3_PPM_ENT + k] * 4u + j]), rowt[a->where[t * SC3_PPM_ENT + k] * 4u + j] != (t << 9 | (k < 8u ? truth[t * 8u + k] : E)) + 1u) DIE("token %u rank %u has another result", t, k); done_sum[t]++; }
#ifdef ENGINE
    if (tid == 0u) atomic_store(&flushed, 0);
#endif
    return 0; }
#ifndef ENGINE
static dma_ring R[8]; static int idle_[8];
static void *run(void *v) { const uint32_t t = (uint32_t)(uintptr_t)v; me = t; long idle = 0; for (;;) { const int rc = sc3_ppm_poll(&PPM, &R[t], t); if (rc == 2) return NULL; if (rc < 0) DIE("thread %u rc %d", t, rc); if (!rc) { SC3_YIELD(); sched_yield(); if (++idle > 40000000) DIE("thread %u stuck at task %u", t, PPM.th[t].seq); } else idle = 0; } }
int main(int ac, char **av) { M = (uint32_t)atoi(av[1]); const int kind = atoi(av[2]); srand((unsigned)atoi(av[3])); { static const uint32_t w[4] = { 472, 552, 1088, 408 }; TBX = w[atoi(av[3]) % 4]; } c_row = calloc(M * 36u, sizeof *c_row); c_ids = calloc(M, sizeof *c_ids); for (int t = 0; t < 8; t++) clk[t][t] = 1; truth = malloc(M * 32u); rowt = calloc(M * 36u, 4);
    for (uint32_t t = 0; t < M; t++) for (int k = 0; k < 8; k++) { again:; const uint32_t e = kind == 2 ? (uint32_t)(k * 31) : kind == 1 && rand() % 4 ? (uint32_t)rand() % 12u : (uint32_t)rand() % E; for (int q = 0; q < k; q++) if (truth[t * 8 + q] == e) goto again; truth[t * 8 + k] = e; }
    PPM.vtcm = vt; PPM.M = M; PPM.n_exp = E; PPM.router_mode = 16; for (int r = 0; r < 3; r++) { PPM.mode[0][r] = TBX; PPM.mode[1][r] = 1088; PPM.base[0][r] = name(0, r, 0); PPM.stride[r] = 12u * 256u * TBX; PPM.base[1][r] = name(E, r, 0); }
    PPM.ids = malloc(M * 32u); PPM.wgt = malloc(M * 32u); PPM.list = malloc(M * 36u); PPM.where = malloc(M * 36u); PPM.shw = malloc(M * 4u); PPM.pass = malloc(SC3_PPM_MAX_PASS(M) * sizeof *PPM.pass);
    if (!sc3_ppm_ok(&PPM, 8u << 20)) DIE("refused"); sc3_ppm_reset(&PPM); pthread_t p[8]; for (uintptr_t t = 0; t < 8; t++) pthread_create(&p[t], NULL, run, (void *)t); for (int t = 0; t < 8; t++) pthread_join(p[t], NULL);
    for (uint32_t t = 0; t < M; t++) if (done_sum[t] != 1u) DIE("token %u added up %u times", t, done_sum[t]); for (int t = 0; t < 8; t++) if (R[t].in != R[t].out) DIE("transfers left"); if (PPM.np > SC3_PPM_MAX_PASS(M)) DIE("too many passes");
    uint64_t rows = 0; for (uint32_t i = 0; i < PPM.np; i++) rows += (PPM.pass[i].n + 31u) / 32u * 32u; printf("PASS %u tokens, %u passes, HMX rows used %.0f%%\n", M, PPM.np, 100.0 * M * 9 / rows); return 0; }
#else
#include "engine_main.h"
#endif
