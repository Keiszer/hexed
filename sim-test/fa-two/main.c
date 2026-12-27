/* Attention and indexer for two tokens per request against one at a time, byte for byte, with the engine's control code: outputs, queries, both
 * caches, the indexer's whole state. Matrices as in the model (Q5_K, BF16, BF16, Q6_K), made by qk_ref; the caches start filled with made-up rows.
 * argv[1]: 0 = from an empty cache, 1 = across a block of 16 rows, 2 = across 2,051 rows (own row list per token; not in the default
 * cases while attention over selected rows is being reworked), 3 = refusals. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.h"
#include "elem_hvx.h"
#include "sc3_session_layout.h"
#include "sc3_qwen4_indexer_hvx.h"
#ifdef SC3_QWEN4_QSA_ATTN
#include "sc3_qwen4_qsa_attn.h"
#define SC3_FA_DECODE(q, g, k, v, n, s, sc, pg, go, ti, nth) (c->fa_kv ? sc3_fa_kv_decode_worker(q, g, k, v, n, s, sc, pg, go, c->fa_sel, c->fa_kv, ti) : sc3_fa_opt_decode_worker(q, g, k, v, n, s, sc, pg, go, c->fa_sel, ti, nth))
#else
#define SC3_FA_DECODE(q, g, k, v, n, s, sc, pg, go, ti, nth) (c->fa_kv ? sc3_fa_kv_decode_worker(q, g, k, v, n, s, sc, pg, go, NULL, c->fa_kv, ti) : sc3_fa_opt_decode_worker(q, g, k, v, n, s, sc, pg, go, ti, nth))
#endif
#include "sc3_fa_tokens.h"
#ifndef KIND /* SC3_KV_TYPES: the cache in 5 or 4 bits */
#define KIND 0u
#endif
#define SC3_QSA_PF(s) ((void)0)
#undef SC3_S_PTR
#define SC3_S_PTR(c, off) ((c)->s_base + (off))
#undef SC3_W_PTR64
#define SC3_W_PTR64(c, d) ((uint64_t)(uintptr_t)sc3_w_ptr((c), (d)))
#undef SC3_S_OK
#define SC3_S_OK(c, Sva, p) (!((const uint8_t *)(p) < (Sva) || (const uint8_t *)(p) > (Sva) + (c)->s_size))
#undef SC3_S_OFF
#define SC3_S_OFF(c, Sva, p) ((uint64_t)((const uint8_t *)(p) - (Sva)))
#undef SC3_P3_NWORKERS
#define SC3_P3_NWORKERS 7u
#define SC3_N_W(c) 8u
#define SC3_QK_JOB_ACT map.act_off
#define A __attribute__((aligned(4096)))
#define INC(n, f) asm(".section .rodata\n.p2align 12\n.globl " #n "\n" #n ":\n.incbin \"" f "\"\n.previous\n"); extern const uint8_t n[];
#ifndef CHEAP
INC(m_q, DIR "/q.bin") INC(m_k, DIR "/k.bin") INC(m_v, DIR "/v.bin") INC(m_o, DIR "/o.bin")
#endif
unsigned long long qurt_timer_timetick_to_us(unsigned long long t){ return 0; }
unsigned long long qurt_timer_get_ticks(void){ return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m){ return 0; } int qurt_hvx_unlock(void){ return 0; }
int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t s_, qurt_mem_cache_op_t o, qurt_mem_cache_type_t t){ return 0; }
#define qurt_sem_up(p) ((void)(p))
struct sc3_p3_job { uint32_t job_kind; };
struct sc3_ctx { struct sc3_qk_job qk_job; struct sc3_qk_job2 qk_job2; struct sc3_qk_top qk_top[8], qk_top2[8]; atomic_uint qk_ready, pool_active, guard_refusals, bad_packets, gemv_bad, gemv_calls; atomic_int qk_err; uint32_t qk_flush;
  struct sc3_header *hdr; struct sc3_p3_job p3_job; atomic_int pool_done, pool_bad, pool_gen; int pool_go[8]; dma_ring *ring; uint32_t last_act_mode, last_act_K, last_act_off_v, nth, pool_created;
  uint8_t *vtcm_base, *s_base, *w_base, *arena_base[8]; uint64_t arena_size[8], s_size, vtcm_size;
  const float *fa_qgate, *fa_k_in, *fa_q_norm, *fa_k_norm, *fa_cos, *fa_sin, *fa_q_normed; const uint8_t *fa_k_cache, *fa_v_cache; uint32_t fa_kv; float *fa_q_out, *fa_k_out, *fa_pregate, *fa_gated; uint32_t fa_n_vis, fa_seq_max, fa_peak;
  const float *fa_v_in; uint8_t *fa_k_dst, *fa_v_dst; uint32_t fa_pos; float fa_eps, fa_scale; const uint32_t *fa_sel; uint32_t qsa_sel_at[16], fa_sel0[SC3_QSA_MAX_SEL], fa_sel0_n, fa_sel0_li, fa_sel0_at; struct sc3_fa2 fa2;
  struct sc3_qsa_job qsa_job; uint32_t qsa_no_scores; };
#ifndef SC3_QSA_ATTN_LAYERS
#define SC3_QSA_ATTN_LAYERS 16u
#endif
static inline void sc3_lean_in(const void *p, size_t n) {} static inline void sc3_lean_out(const void *p, size_t n) {}
static inline uint8_t *sc3_w_ptr(const struct sc3_ctx *c, const struct sc3_desc *d) { return c->arena_base[d->arena_id] + d->blob_off; }
static dma_ring *R[8]; static unsigned long long qt; static unsigned long long HAP_perf_get_qtimer_count(void){ return qt += 1000000ull; }
/* A matrix job needs all eight shares started before any finishes, so the caller's share does all eight; the workers' turns do nothing. */
static int sc3_qk_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) { int rc[8], err = 0; if (tid != 7u) return 0;
  for (int t = 0; t < 8; t++) if ((rc[t] = sc3_qk_start(&c->qk_job, R[t], t))) err = rc[t];
  for (int t = 0; t < 8; t++) { if (err) { if (!rc[t]) sc3_qk_cancel(&c->qk_job, R[t]); } else if ((rc[t] = sc3_qk_finish(&c->qk_job, R[t], t))) return rc[t]; } return err; }
static int sc3_tok_share(struct sc3_ctx *c, uint32_t kind, dma_ring *r, uint32_t tid) {
  if (kind == 35u) return sc3_fa2_share(&c->fa2, tid, c->nth);
  if (kind != 32u) return -99; if (tid != 7u) return 0; int rc[8], err = 0;
  for (int t = 0; t < 8; t++) if ((rc[t] = sc3_qk_start2(&c->qk_job2, R[t], t))) err = rc[t];
  for (int t = 0; t < 8; t++) { if (err) { if (!rc[t]) sc3_qk_cancel2(&c->qk_job2, R[t]); } else if ((rc[t] = sc3_qk_finish2(&c->qk_job2, R[t], t))) return rc[t]; } return err; }
static int seen_gen, held; static void workers(struct sc3_ctx *c);
static int sc3_main_hvx_enter(struct sc3_ctx *c) { workers(c); return 0; }
static void sc3_main_hvx_exit(struct sc3_ctx *c) {}
/* The indexer publishes its jobs while it already holds HVX, so its waits run the workers too. */
#define HAP_perf_get_qtimer_count() (workers(c), HAP_perf_get_qtimer_count())
#ifdef CHEAP /* a quick stand-in for the matrices: 2 inputs per output, chosen and weighted by matrix and row. Their kernels have tests of their own. */
static int sess_gemv_qk(struct sc3_ctx *c, const struct sc3_desc *d, const float *x, float *out, int reuse, struct sc3_qk_top *top) {
  static const float *was; static float copy[4]; static uint32_t wasK; if (reuse && (was != x || wasK != d->K || memcmp(copy, x, 16))) return -90; was = x; wasK = d->K; memcpy(copy, x, 16);
  uint32_t h = 77u + d->arena_id * 1000003u; for (uint32_t r = 0; r < d->R; r++) { float a = 0; for (int j = 0; j < 2; j++) { h = h * 1664525u + 1013904223u; a += x[(h >> 12) & (d->K - 1u)] * (float)(int)((h >> 5 & 15) - 7); } out[r] = a * .2f; } return 0; }
static int sess_gemv_qk2(struct sc3_ctx *c, const struct sc3_desc *d, const float *x, const float *x2, float *out, float *out2, struct sc3_qk_top *top, struct sc3_qk_top *top2) { int rc = sess_gemv_qk(c, d, x, out, 0, top); return rc ? rc : sess_gemv_qk(c, d, x2, out2, 0, top2); }
#endif
#include "engine_fa.h"
static void workers(struct sc3_ctx *c) { const int g = atomic_load(&c->pool_gen); if (g == seen_gen) return; seen_gen = g; const uint32_t k = c->p3_job.job_kind;
  for (int t = 6; t >= 0; t--) { int rc = 0;
    if (k == 21u) { sc3_fa_qk_norm_rope_worker(c->fa_qgate, c->fa_k_in, c->fa_q_norm, c->fa_k_norm, c->fa_cos, c->fa_sin, c->fa_eps, c->fa_q_out, c->fa_k_out, t, c->nth);
      if (t < 2) sc3_fa_kv_append(c->fa_k_out, c->fa_v_in, c->fa_k_dst, c->fa_v_dst, c->fa_pos, c->fa_seq_max, t, c->fa_kv); }
    else if (k == 22u) rc = SC3_FA_DECODE(c->fa_q_normed, c->fa_qgate, c->fa_k_cache, c->fa_v_cache, c->fa_n_vis, c->fa_seq_max, c->fa_scale, c->fa_pregate, c->fa_gated, t, c->nth);
    else if (k == 23u) rc = sc3_qsa_opt_proj_worker(&c->qsa_job, R[t], t, c->nth); else if (k == 24u) rc = sc3_qsa_hvx_score_worker(&c->qsa_job, t, c->nth);
    else rc = k >= 31u ? sc3_tok_share(c, k, R[t], t) : k == 30u ? sc3_qk_share(c, R[t], t) : -98;
    if (rc) atomic_store(&c->pool_bad, rc); atomic_fetch_add(&c->pool_done, 1); } }
static uint64_t dstk[1024] __attribute__((aligned(128))); static volatile int dstop;
static void dma_thread(void*u){ uint32_t at[8]={0}; while(!dstop) for(int i=0;i<8;i++){ dma_ring*r=R[i]; while(*(volatile uint32_t*)&r->push_idx!=at[i]){ volatile dma_descriptor_2d*d=&r->desc[at[i]]; asm volatile("":::"memory"); unsigned rows=d->nrows_lo|((unsigned)d->nrows_hi<<8),n=d->row_size; const uint8_t*sp=(const uint8_t*)d->src; uint8_t*dp=(uint8_t*)d->dst;
   for(unsigned k=0;k<rows;k++,sp+=d->src_stride,dp+=d->dst_stride){ uint64_t*q=(uint64_t*)dp; const uint64_t*z=(const uint64_t*)sp; for(unsigned e=0;e<n/8;e++) q[e]=z[e]; }
   asm volatile("":::"memory"); d->done=1; at[i]=(at[i]+1)&r->idx_mask; } if (i == 7) asm volatile("pause(#200)"); } thread_stop(); }
static uint32_t s = 2654435769u; static uint32_t rn(void){ s^=s<<13; s^=s>>17; s^=s<<5; return s; } static float rf(void){ return ((rn()>>8)/16777216.f-.5f)*2; }
#ifndef CAP
#define CAP 64u
#endif
#define KV (2u * CAP * 288u)
struct state { struct sc3_qsa_state st; uint16_t raw[CAP * 128], pools[CAP / 4 * 128]; uint32_t meta[CAP * 2], sel[2112]; float sc[CAP / 4]; uint8_t pad[128]; uint8_t k[KV], v[KV]; };
static struct state now A, start_ A, want[4] A; /* now is the engine's; want[i]: after token i + 1 */
static uint8_t vt[0x800000] A, rm[8][16384] A, w0[65536] A, sb[9u << 20] A; static uint16_t iw[640 * 2048] A; static float rope[CAP * 64] A;
static struct sc3_header hd A; static struct sc3_ctx ctx;
#define N 4
static float ox[N][2048], oy[N][2048], oq[N][512]; static uint32_t on[N];
static int fails;
#define CK(c_, ...) do { if (!(c_)) { fails++; printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
#ifdef CHEAP
#define m_q 0
#define m_k 0
#define m_v 0
#define m_o 0
static uint32_t desc(int i, int k, uint32_t mode, uint32_t R_, uint32_t K_) { hd.desc[i] = (struct sc3_desc){ .mode = mode, .R = R_, .K = K_, .arena_id = 2 + i }; return i; }
#else
static uint32_t desc(int i, const uint8_t *k, uint32_t mode, uint32_t R_, uint32_t K_) { const uint64_t *h = (const uint64_t *)k; if (h[0] != mode || h[1] != R_ || h[2] != K_) { printf("FAIL matrix %d is %u %u x %u\n", i, (unsigned)h[0], (unsigned)h[1], (unsigned)h[2]); exit(2); }
  hd.desc[i] = (struct sc3_desc){ .mode = mode, .R = R_, .K = K_, .arena_id = 2 + i, .blob_off = 0 }; ctx.arena_base[2 + i] = (uint8_t *)(((uintptr_t)(k + 128 + K_ * 4 + R_ * 16) + 127) & ~127ul); ctx.arena_size[2 + i] = h[3]; return i; }
#endif
static void fill(uint32_t v) { memset(&start_, 0, sizeof start_); start_.st = (struct sc3_qsa_state){ .magic = SC3_QSA_STATE_MAGIC, .version = 1, .valid = v, .pools = v / 4, .sel_count = v < SC3_QSA_MAX_SEL ? v : SC3_QSA_MAX_SEL }; static uint16_t k[1024]; for (int i = 0; i < 1024; i++) k[i] = (uint16_t)(0x3000u + (rn() & 0x8BFFu));
  for (uint32_t i = 0; i < v; i++) memcpy(start_.raw + i * 128, k + (rn() % 896), 256); for (uint32_t i = 0; i < v / 4; i++) memcpy(start_.pools + i * 128, k + (rn() % 896), 256); for (uint32_t i = 0; i < v; i++) { start_.meta[2*i] = start_.meta[2*i+1] = i; if (i < 2051) start_.sel[i] = i; }
  for (uint32_t h = 0; h < 2; h++) for (uint32_t i = 0; i < v; i++) for (int z = 0; z < 2; z++) { uint8_t *r = (z ? start_.v : start_.k) + ((size_t)h * CAP + i) * 288u; for (int e = 0; e < 64; e++) ((uint32_t *)r)[e] = rn() & 0xFEFEFEFEu; for (int e = 0; e < 8; e++) ((float *)(r + 256))[e] = .01f + .002f * rf(); }
  for (int z = 0; KIND && z < 2; z++) { const uint32_t t = z ? SC3_KV_V(KIND) : SC3_KV_K(KIND); static float w[256] __attribute__((aligned(128))); if (t) for (uint32_t h = 0; h < 2; h++) for (uint32_t i = 0; i < v; i++) { for (int e = 0; e < 256; e++) w[e] = 1.2f * rf(); sc3_kv_store(t, w, (z ? start_.v : start_.k) + h * (size_t)sc3_kv_plane(t, CAP), i); } } }
static int same(const struct state *a, const struct state *b, const char *what, uint32_t pos) { const int f0 = fails;
  CK(!memcmp(&a->st, &b->st, 128), "%s at %u: indexer header differs", what, (unsigned)pos); CK(!memcmp(a->raw, b->raw, sizeof a->raw) && !memcmp(a->pools, b->pools, sizeof a->pools) && !memcmp(a->meta, b->meta, sizeof a->meta), "%s at %u: indexer keys or pools differ", what, (unsigned)pos);
  CK(!memcmp(a->sel, b->sel, a->st.sel_count * 4u), "%s at %u: selection differs", what, (unsigned)pos); CK(!memcmp(a->k, b->k, KV) && !memcmp(a->v, b->v, KV), "%s at %u: keys or values differ", what, (unsigned)pos); return fails == f0; }
int main(int argc, char **argv) {
  const int part = argc > 1 ? atoi(argv[1]) : 0; const uint32_t from = part == 0 ? 0 : part == 1 ? 14 : part == 2 ? 2049 : 21;
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); thread_create(dma_thread, dstk + 1020, 1, 0);
  struct sc3_ctx *c = &ctx; c->hdr = &hd; c->ring = R[7]; c->nth = 8; c->pool_created = 7; c->vtcm_base = vt; c->vtcm_size = sizeof vt; c->s_base = sb; c->s_size = sizeof sb; c->w_base = w0; c->arena_base[0] = w0; c->arena_size[0] = sizeof w0; c->arena_base[1] = (uint8_t *)&now; c->arena_size[1] = sizeof now;
  desc(0, m_q, 752, 8192, 2048); desc(1, m_k, 701, 512, 2048); desc(2, m_v, 701, 512, 2048); desc(3, m_o, 756, 2048, 4096); c->arena_base[6] = (uint8_t *)iw; c->arena_size[6] = sizeof iw; c->arena_base[7] = (uint8_t *)rope; c->arena_size[7] = sizeof rope;
  hd.desc[4] = (struct sc3_desc){ .mode = 703, .R = 512, .K = 2048, .arena_id = 6 }; hd.desc[5] = (struct sc3_desc){ .mode = 703, .R = 128, .K = 2048, .arena_id = 6, .blob_off = 512 * 4096 };
  static uint16_t tb[8192]; for (int i = 0; i < 8192; i++) tb[i] = (uint16_t)(0x3C00u + (rn() & 0x80FFu)); for (uint32_t i = 0; i < 640; i++) memcpy(iw + i * 2048, tb + i * 9 + (rn() & 255), 4096);
  float fr[32]; for (int i = 0; i < 32; i++) fr[i] = 1 / powf(10000.f, i / 32.f); for (uint32_t p = from; p < from + N; p++) for (int i = 0; i < 32; i++) { rope[p * 64 + i] = cosf(p * fr[i]); rope[p * 64 + 32 + i] = sinf(p * fr[i]); }
  float *nm = (float *)(w0 + 8192); for (int i = 0; i < 1024; i++) nm[i] = 1 + .3f * rf(); const float eps = 1e-6f, scale = .0625f;
  struct sc3_fa_layer *fl = (struct sc3_fa_layer *)(w0 + 1024); struct sc3_qsa_layer *ql = (struct sc3_qsa_layer *)(w0 + 2048); hd.fa_tab_off = 1024; hd.qsa_tab_off = 2048; hd.ma_flags = SC3_MA_FLAG_FA | SC3_MA_FLAG_QSA;
#define AT(m) ((uint32_t)((uint8_t *)now.m - (uint8_t *)&now))
  *fl = (struct sc3_fa_layer){ .wq_desc = 0, .wk_desc = 1, .wv_desc = 2, .wo_desc = 3, .q_norm_off = 8192, .k_norm_off = 9216, .kv_arena = 1, .k_cache_off = AT(k), .v_cache_off = AT(v), .rope_arena = 7, .rope_max_pos = CAP, .kv_seq_max = CAP, .head_dim = 256, .n_head = 16, .n_kv_head = 2, .n_rot = 64, .kv_type = KIND }; memcpy(&fl->eps_bits, &eps, 4); memcpy(&fl->scale_bits, &scale, 4);
  *ql = (struct sc3_qsa_layer){ .iq_desc = 4, .ik_desc = 5, .q_norm_off = 10240, .k_norm_off = 10752, .cache_arena = 1, .state_off = 0, .raw_off = AT(raw), .pool_off = AT(pools), .meta_off = AT(meta), .score_off = AT(sc), .sel_off = AT(sel), .capacity = CAP, .rope_arena = 7 }; memcpy(&ql->eps_bits, &eps, 4);
  hd.raw_act_f32_off = 0; hd.raw_out_off = 16384; hd.raw_act_off = 32768; hd.kv_k_off = 65536; hd.x_off = sizeof sb;
  float *x[2] = { (float *)sb, (float *)(sb + SC3_HC_TOK_OFF(&hd) + SC3_HC_TOK_X) }, *y[2] = { (float *)(sb + 16384), (float *)(sb + SC3_FA_TOK_Y_OFF(&hd)) }, *q[2] = { (float *)(sb + 32768), (float *)(sb + SC3_FA_TOK_QN_OFF(&hd)) };
  fill(from); now = start_; printf("set up %llu\n", (unsigned long long)hexagon_sim_read_pcycles() / 3); fflush(stdout);
  for (int t = 0; t < N; t++) for (int i = 0; i < 2048; i++) ox[t][i] = 1.5f * rf();
  uint64_t one = 0, two = 0, t0;
  for (int t = 0; t < N; t++) { memcpy(x[0], ox[t], 8192); int rc = sc3_qsa_run_token(c, ql, from + t, 0, x[0], q[0]); CK(!rc, "one-token indexer rc %d", rc); t0 = hexagon_sim_read_pcycles(); rc = sc3_fa_run_token(c, fl, from + t, x[0], y[0]); one += hexagon_sim_read_pcycles() - t0; CK(!rc, "one-token attention rc %d", rc);
    memcpy(oy[t], y[0], 8192); memcpy(oq[t], q[0], 2048); on[t] = now.st.sel_count; want[t] = now; int bad = 0; float big = 0; for (int i = 0; i < 2048; i++) { bad += !isfinite(oy[t][i]); if (fabsf(oy[t][i]) > big) big = fabsf(oy[t][i]); } CK(!bad && big > 0, "one-token output is empty or not finite"); }
  printf("one-token steps done %llu\n", (unsigned long long)hexagon_sim_read_pcycles() / 3); fflush(stdout);
  if (part == 2) printf("rows selected: %u %u %u %u\n", (unsigned)on[0], (unsigned)on[1], (unsigned)on[2], (unsigned)on[3]);
  struct sc3_rsp rsp; struct sc3_req rq = { .mode = 2 };
  if (part < 3) for (int off = 0; off < 2; off++) { now = off ? want[0] : start_; memset(sb, 0xA5, hd.kv_k_off); memset(c->qsa_sel_at, 0, sizeof c->qsa_sel_at); c->last_act_mode = 0; /* off 1: pairs start one token later */
    for (int t = off; t + 1 < N; t += 2) { for (int i = 0; i < 2; i++) { memcpy(x[i], ox[t + i], 8192); memset(y[i], 0xA5, 8192); memset(q[i], 0xA5, 2048); } rq.pos = from + t; memset(&rsp, 0, sizeof rsp);
      sc3_fa_pair_request(c, &rq, &rsp, 1); CK(rsp.status == SC3_ST_OK, "pair indexer at %u: status %d aux %u", (unsigned)rq.pos, (int)rsp.status, (unsigned)rsp.aux); for (int i = 0; i < 2; i++) CK(!memcmp(q[i], oq[t + i], 2048), "pair at %u: queries of token %d differ", (unsigned)rq.pos, i);
      t0 = hexagon_sim_read_pcycles(); sc3_fa_pair_request(c, &rq, &rsp, 0); two += hexagon_sim_read_pcycles() - t0; CK(rsp.status == SC3_ST_OK, "pair attention at %u: status %d aux %u", (unsigned)rq.pos, (int)rsp.status, (unsigned)rsp.aux);
      for (int i = 0; i < 2; i++) CK(!memcmp(y[i], oy[t + i], 8192), "pair at %u: output of token %d differs", (unsigned)rq.pos, i); same(&now, &want[t + 1], "pair", rq.pos); } }
  else { now = start_; rq.pos = from; memset(c->qsa_sel_at, 0, sizeof c->qsa_sel_at);
    for (int ix = 1; ix >= 0; ix--) for (int n = 0; n < 2; n++) { memcpy(x[0], ox[0], 8192); memcpy(x[1], ox[1], 8192); x[n][2047] = NAN; sc3_fa_pair_request(c, &rq, &rsp, ix); CK(rsp.status == SC3_ST_GEMV_BAD && rsp.aux == 55, "NaN in token %d: status %d aux %u", n, (int)rsp.status, (unsigned)rsp.aux); same(&now, &start_, "after NaN", from); }
    memcpy(x[1], ox[1], 8192); rq.pos = CAP - 1; for (int ix = 0; ix < 2; ix++) { sc3_fa_pair_request(c, &rq, &rsp, ix); CK(rsp.status == SC3_ST_POS_RANGE, "last place taken for two (%d)", ix); } rq.pos = from + 1; sc3_fa_pair_request(c, &rq, &rsp, 1); CK(rsp.status == SC3_ST_POS_RANGE && rsp.aux == 62, "a gap was accepted"); same(&now, &start_, "after bad positions", from);
    rq.pos = from;
#ifdef SC3_QWEN4_QSA_ATTN
    if (from > SC3_QSA_MAX_SEL) { sc3_fa_pair_request(c, &rq, &rsp, 0); CK(rsp.status == SC3_ST_GEMV_BAD && rsp.aux == 65, "no selection: status %d aux %u", (int)rsp.status, (unsigned)rsp.aux); same(&now, &start_, "after no selection", from);
    /* the two indexer steps one at a time: the first token's list is gone, so the pair must refuse */
    CK(!sc3_qsa_run_token(c, ql, from, 0, x[0], q[0]) && !sc3_qsa_run_token(c, ql, from + 1, 0, x[1], q[1]), "one-token indexer"); sc3_fa_pair_request(c, &rq, &rsp, 0); CK(rsp.status == SC3_ST_GEMV_BAD && rsp.aux == 65, "first list lost: status %d aux %u", (int)rsp.status, (unsigned)rsp.aux); now = start_; }
#endif
    sc3_fa_pair_request(c, &rq, &rsp, 1); sc3_fa_pair_request(c, &rq, &rsp, 0); CK(rsp.status == SC3_ST_OK && !memcmp(y[0], oy[0], 8192) && !memcmp(y[1], oy[1], 8192), "good pair after refusals"); same(&now, &want[1], "after refusals", from); printf("refusals done\n"); }
  for (int i = 0; i < 8; i++) CK(R[i]->push_idx == R[i]->pop_idx, "ring %d left busy", i);
  if (part < 3) printf("packets per attention: one token %llu, two tokens %llu (all threads in turn)\n", (unsigned long long)one / N / 3, (unsigned long long)two / 3 / 3);
  dstop = 1; printf("%s part=%d fails=%d\n", fails ? "FAIL" : "PASS", part, fails); return fails != 0; }
