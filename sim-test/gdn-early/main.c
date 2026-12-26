/* The engine's GDN step on real packed layers, the ordinary path beside the early one (SC3_QWEN4_GDN_EARLY), both with the library's own kernels.
 * Tokens: good, refused (NaN input), refused (bad ssm_a), good. Output, history, state and return codes must be equal, refused tokens must leave the state alone,
 * and every queue must be empty between tokens. The ordinary path is what the engine takes when DSP memory is short. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_gdn_opt.h"
#include "sc3_session_layout.h"
#include "sc3_quasar_kern.h"
#undef SC3_S_PTR
#define SC3_S_PTR(c, off) ((c)->s_base + (off))
#undef SC3_P3_NWORKERS
#undef SC3_P3_NTHREADS
#define SC3_P3_NWORKERS 7u
#define SC3_P3_NTHREADS 8u
#define SC3_N_W(c) 2u
#define SC3_S_OK(c, Sva, p) 1
#define SC3_S_OFF(c, Sva, p) ((uint64_t)((const uint8_t *)(p) - (Sva)))
#define SC3_W_PTR64(c, d) ((uint64_t)(uintptr_t)sc3_w_ptr(c, d))
#define SC3_QK_MODE(m) (sc3_qk_tile_bytes(m) != 0u && (m) != 701u && (m) != 702u)
#define A __attribute__((aligned(4096)))
unsigned long long qurt_timer_timetick_to_us(unsigned long long t){ return 0; }
unsigned long long qurt_timer_get_ticks(void){ return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m){return 0;} int qurt_hvx_unlock(void){return 0;}
int qurt_mem_cache_clean(qurt_addr_t a,qurt_size_t s,qurt_mem_cache_op_t o,qurt_mem_cache_type_t t){return 0;}
#ifdef SC3_QWEN4_AHEAD
#include "sc3_qwen4_hc.h"
#include "ahead_struct.h"
#define SC3_MOEO_SH 0x513000u
#endif
struct sc3_p3_job { uint32_t job_kind; const uint8_t *gdn_w; const float *gdn_x; float *gdn_y; uint32_t gdn_R, gdn_K, gdn_mode; float *gdn_ring; const float *gdn_conv_w; float *gdn_conv_out, *gdn_state;
  const float *gdn_q, *gdn_k, *gdn_v, *gdn_g, *gdn_beta, *gdn_z, *gdn_norm; float *gdn_out; float gdn_eps; const float *gdn_dt, *gdn_a; float *gdn_g_out, *gdn_beta_out, *gdn_step_out; int32_t *gdn_err; };
struct sc3_ctx { struct sc3_header *hdr; struct sc3_p3_job p3_job; dma_ring *ring; uint32_t nth, last_act_mode, pool_created; uint8_t *vtcm_base, *s_base, *w_base, *arena_base[8]; uint64_t vtcm_size, s_size, arena_size[8];
#ifdef SC3_QWEN4_GDN_LATE_Z
#ifdef SC3_QWEN4_AHEAD
  struct sc3_ahead ahead; struct sc3_qk_job gdn_z_job; struct sc3_gdn_late { struct sc3_qk_fifo f; struct sc3_qk_run i, z, o, p; uint32_t st; uint8_t apart[128]; } gdn_late[8];
#else
  struct sc3_qk_job gdn_z_job; struct sc3_gdn_late { struct sc3_qk_fifo f; struct sc3_qk_run i, z, o; uint32_t st; uint8_t apart[128]; } gdn_late[8];
#endif
#endif
#ifdef SC3_QWEN4_GDN_LAZY
  struct sc3_gdn_lazy *gdn_lazy, *gdn_lz; uint32_t gdn_lazy_none; atomic_uint pool_active;
#endif
  struct sc3_qk_job qk_job, gdn_out_job; atomic_uint qk_ready; atomic_int qk_err; };
static uint8_t *sc3_w_ptr(const struct sc3_ctx *c, const struct sc3_desc *d) { return c->arena_base[d->arena_id] + d->blob_off; }
asm(".section .data\n.balign 4096\n.globl blob\nblob:\n.incbin \"" CASE "\"\n.previous\n"); extern uint8_t blob[]; /* 4,096 bytes with the two formats and sizes, both matrices, beta/alpha */
static dma_ring *R[8]; static uint8_t vt[8 << 20] A, rm[8][16384] A, sb[1 << 18] A, w0[1 << 19] A, st[2][3 << 20] A; static float x[2048] A; static struct sc3_header hd A; static struct sc3_ctx ctx;
static uint32_t s = 2654435769u; static uint32_t rn(void){ s^=s<<13; s^=s>>17; s^=s<<5; return s; } static float rf(void){ return ((rn()>>8)/16777216.f-.5f)*2; }
static int fails, tok, early, nearly, nstrips, nmix;
/* Threads that wait for each other inside a step (SC3_QWEN4_AHEAD): eight stacks, and whoever looks at the clock while waiting lets the next one go on. */
#include <setjmp.h>
static uint8_t costk[8][32768] A; static jmp_buf cj[8], mj; static int cur = -1, codone[8], corc[8], waits;
static __attribute__((noinline)) unsigned long long HAP_perf_get_qtimer_count(void){ if (cur >= 0) { waits++; if (!setjmp(cj[cur])) longjmp(mj, 1); } return 0; }
static void busy(const char *w) { for (int i = 0; i < 8; i++) if (R[i]->push_idx != R[i]->pop_idx) { fails++; printf("FAIL token %d early %d: ring %d not empty %s\n", tok, early, i, w); while (R[i]->push_idx != R[i]->pop_idx) gg_pop_timeout(R[i], 1); } }
/* The big multiplications of the ordinary path, thread after thread. */
static int sess_gemv(struct sc3_ctx *c, uint32_t d, const float *xi, void *u, float *o, uint32_t *b, int e, int f) {
  const struct sc3_desc *q = &c->hdr->desc[d]; struct sc3_qk_job j = { .vtcm = c->vtcm_base, .w = SC3_W_PTR64(c, q), .x = xi, .out = o, .mode = q->mode, .R = q->R, .K = q->K }; int rc = 0, ok[8];
  busy("before a multiplication"); for (int t = 0; t < 8; t++) { ok[t] = sc3_qk_start(&j, R[t], t); if (ok[t]) rc = ok[t]; }
  for (int t = 0; t < 8; t++) if (rc) { if (!ok[t]) sc3_qk_cancel(&j, R[t]); } else if ((f = sc3_qk_finish(&j, R[t], t))) return f;
  return rc; }
static int sc3_gdn_opt_phase(struct sc3_ctx *c, uint32_t kind);
#ifdef SC3_QWEN4_GDN_LAZY /* postponed state updates round differently: outputs and, after a settle at the end, the state within a tolerance */
static void sc3_moe_pool_wake(struct sc3_ctx *c) {}
static float keep[2048] A, keepg[4096] A; static double off(const float *a, const float *b, int n) { double e = 0, w = 0; for (int i = 0; i < n; i++) { e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); w += (double)b[i] * b[i]; } return sqrt(e / (w + 1e-300)); }
#endif
#include "engine_gdn.h"
static struct sc3_ctx *coc; static int (*cof)(struct sc3_ctx *, const struct sc3_p3_job *, dma_ring *, uint32_t);
static __attribute__((noinline)) void co_entry(void) { const int t = cur; corc[t] = cof(coc, &coc->p3_job, R[t], t); codone[cur] = 1; longjmp(mj, 1); }
static int together(struct sc3_ctx *c, int (*f)(struct sc3_ctx *, const struct sc3_p3_job *, dma_ring *, uint32_t)) { static volatile int left, t, begun[8]; coc = c; cof = f; for (int i = 0; i < 8; i++) codone[i] = begun[i] = 0;
  for (left = 8; left;) for (t = 7; t >= 0; t--) { if (codone[t]) continue; if (!setjmp(mj)) { cur = t; if (begun[t]) longjmp(cj[t], 1); begun[t] = 1; uint8_t *sp = costk[t] + sizeof costk[t] - 256; asm volatile("{ r29 = %0; r30 = #0 }\n jumpr %1\n" :: "r"(sp), "r"(co_entry)); __builtin_unreachable(); } if (codone[t]) left--; }
  cur = -1; for (int i = 7; i >= 0; i--) if (corc[i]) return corc[i]; return 0; }
/* Threads one after another; the phases with a meeting point in two rounds. */
static int sc3_gdn_opt_phase(struct sc3_ctx *c, uint32_t kind) {
  int rc = 0, e; c->p3_job.job_kind = kind; if (kind >= 40u) nearly++;
  if (kind == 54u) nearly--; if (kind == 40u || kind == 42u) { if ((rc = together(c, sc3_gdn_early_a))) return rc; return together(c, sc3_gdn_early_b); }
  for (int t = 7; t >= 0; t--) if ((e = kind >= 40u ? sc3_gdn_early_share(c, &c->p3_job, R[t], t) : sc3_gdn_opt_share(c, &c->p3_job, R[t], t))) rc = e;
  return rc; }
static uint64_t dstk[1024] __attribute__((aligned(128))); static volatile int dstop;
static void vset(void *p, uint32_t b, uint32_t n) { HVX_Vector *v = p, x = Q6_Vb_vsplat_R(b); for (uint32_t i = 0; i < n / 128u; i++) v[i] = x; }
static void dma_thread(void*u){ uint32_t at[8]={0}; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; while(!dstop) for(int i=0;i<8;i++){ dma_ring*r=R[i]; while(*(volatile uint32_t*)&r->push_idx!=at[i]){ volatile dma_descriptor_2d*d=&r->desc[at[i]]; asm volatile("":::"memory"); unsigned rows=d->nrows_lo|((unsigned)d->nrows_hi<<8),n=d->row_size; const uint8_t*sp=(const uint8_t*)d->src; uint8_t*dp=(uint8_t*)d->dst;
   for(unsigned k=0;k<rows;k++,sp+=d->src_stride,dp+=d->dst_stride){ HVX_UVector*q=(HVX_UVector*)dp; const HVX_UVector*z=(const HVX_UVector*)sp; for(unsigned e=0;e<n/128;e++) q[e]=z[e]; }
   asm volatile("":::"memory"); d->done=1; at[i]=(at[i]+1)&r->idx_mask; } } thread_stop(); }
static uint64_t fnv(const void *p, uint32_t n) { const uint64_t *q = p; uint64_t h = 14695981039346656037ull; for (uint32_t i = 0; i < n / 8; i++) h = (h ^ q[i]) * 1099511628211ull; return h; }
#define SAY(...) do { printf(__VA_ARGS__); fflush(stdout); } while (0)
int main(void) {
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); thread_create(dma_thread, dstk + 1020, 1, 0);
  const uint32_t *h4 = (const uint32_t *)blob; uint8_t *big = blob + 4096; memcpy(w0, big + h4[2] + h4[3], 262144);
  SAY("loaded\n"); struct sc3_ctx *c = &ctx; c->hdr = &hd; c->ring = R[7]; c->nth = 8; c->pool_created = 7; c->vtcm_base = vt; c->s_base = sb; c->s_size = sizeof sb; c->w_base = w0; c->arena_base[0] = big; c->arena_size[0] = h4[2] + h4[3]; c->arena_base[1] = w0; c->arena_size[1] = sizeof w0; hd.kv_k_off = 0;
  hd.desc[0] = (struct sc3_desc){ .mode = h4[0], .R = 12288, .K = 2048, .blob_off = 0, .arena_id = 0 }; hd.desc[2] = (struct sc3_desc){ .mode = h4[1], .R = 2048, .K = 4096, .blob_off = h4[2], .arena_id = 0 };
  hd.desc[1] = (struct sc3_desc){ .mode = SC3_MODE_BF16_PROBE, .R = 64, .K = 2048, .blob_off = 0, .arena_id = 1 }; float *cw = (float *)(w0 + 262144), *dt = (float *)(w0 + 393216), *sa = dt + 32, *nm = dt + 64;
  for (int i = 0; i < 32768; i++) cw[i] = rf() * .5f; for (int i = 0; i < 32; i++) { dt[i] = rf(); sa[i] = -1.f - .1f * i; } for (int i = 0; i < 128; i++) nm[i] = 1 + rf() * .1f;
  for (int i = 0; i < (98304 + 2097152) / 4; i++) ((float *)st[0])[i] = rf() * .1f; memcpy(st[1], st[0], sizeof st[0]);
  float eps = 1e-6f; struct sc3_gdn_layer gl = { .qkvz_desc = 0, .ba_desc = 1, .ssm_out_desc = 2, .conv1d_arena = 1, .conv1d_off = 262144, .dt_bias_off = 393216, .ssm_a_off = 393344, .ssm_norm_off = 393472, .state_arena = 2, .ring_off = 0, .state_off = 98304 }; memcpy(&gl.eps_bits, &eps, 4);
#ifdef SC3_QWEN4_GDN_LAZY
  hd.gdn_n_layers = 3; hd.gdn_tab_off = 400000 / 128 * 128; struct sc3_gdn_layer *gp = (struct sc3_gdn_layer *)(w0 + hd.gdn_tab_off) + 2; *gp = gl; struct sc3_gdn_lazy *lists = 0; double worst = 0; /* layer 2: folds at its third token first */
#else
  struct sc3_gdn_layer *gp = &gl;
#endif
  static const int want[16] = { 0, -55, -56, 0 }; /* TOKS: how many of them */ uint64_t before = fnv(st[0], 98304 + 2097152);
  for (tok = 0; tok < TOKS; tok++) { uint64_t o[2], h[2]; int rc[2]; double dy = 0, dq = 0; (void)dy; (void)dq;
    for (int i = 0; i < 2048; i++) x[i] = rf(); if (tok == 1) x[1717] = NAN; if (tok == 2) sa[30] = 0.5f;
    for (early = 0; early < 2; early++) { vset(vt, 0x5A + tok, sizeof vt); memset(sb, 0x7F, sizeof sb); memcpy(sb + 163840, x, 8192); c->arena_base[2] = st[early]; c->vtcm_size = early ? sizeof vt : 0x700000u; float *y = (float *)(sb + 196608); nearly = 0; c->last_act_mode = 7;
      SAY("run %d %d\n", tok, early);
#ifdef SC3_QWEN4_GDN_LAZY
      if (early) c->gdn_lazy = lists; else { lists = c->gdn_lazy; c->gdn_lazy = 0; }
#endif
#ifdef SC3_QWEN4_AHEAD /* as in sc3_chain_run: the mix before has queued the first input strips, and GDN queues the next mix's chunks unless it stores the states */
      int mixq = 0; if (early) { struct sc3_ahead *a = &c->ahead; memset(a->got, 0, 8); a->have = SC3_AHEAD_NONE;
        if (sc3_gdn_early_plan(c, gp, (float *)(sb + 163840), y)) { a->want = SC3_AHEAD_GDN; atomic_store(&a->used, 0u); for (int t = 0; t < 8; t++) if (sc3_ahead_queue(c, R[t], t)) { fails++; printf("FAIL early strips\n"); } a->have = SC3_AHEAD_GDN; nstrips += c->gdn_late[0].p.n; }
        memset(a->got, 0, 8); a->want = SC3_AHEAD_NONE; const struct sc3_gdn_lazy *lz = sc3_gdn_lazy_of(c, gp); mixq = lz && lz->n + 1u < lz->cap;
        if (mixq) { a->want = SC3_AHEAD_MIX; a->groups = 9u; a->down = blob; a->gamma = (const float *)blob; a->more = 1u; memset(a->in, 0, 8); } }
#endif
      rc[early] = sc3_gdn_run_one_token(c, gp, (float *)(sb + 163840), y);
#ifdef SC3_QWEN4_AHEAD
      if (early) { c->ahead.have = SC3_AHEAD_NONE; c->ahead.want = SC3_AHEAD_NONE; if (mixq && !rc[1]) { nmix++; for (int t = 0; t < 8; t++) { const uint32_t h = (R[t]->push_idx - R[t]->pop_idx) & R[t]->idx_mask; if (h != 1u + SC3_HC_MORE + SC3_HC_PRE) { fails++; printf("FAIL token %d: ring %d holds %u\n", tok, t, (unsigned)h); } while (R[t]->push_idx != R[t]->pop_idx) gg_pop_timeout(R[t], 1);
        const uint32_t n = SC3_HC_CHUNK * 9u * SC3_HC_TILE; const uint8_t *src = blob + (size_t)t * (32u / SC3_HC_CHUNK) * n, *pre = vt + SC3_AHEAD_MIX_AT + t * SC3_HC_PRE_T; /* all of it lies where the mix looks for it, unharmed */
        if (memcmp(pre, blob + t * 4096u, 4096) || memcmp(pre + 4096, src, SC3_HC_PRE * n) || memcmp(vt + SC3_AHEAD_MORE_AT + t * SC3_HC_MORE_T, src + SC3_HC_PRE * n, SC3_HC_MORE * n)) { fails++; printf("FAIL token %d: the next mix's chunks of thread %d\n", tok, t); } } } c->ahead.more = 0u; }
#endif
 busy("after a token"); if (!early != !nearly) { fails++; printf("FAIL token %d: wrong path\n", tok); }

#ifdef SC3_QWEN4_GDN_LAZY
      { const float *gated = (const float *)(sb + hd.kv_k_off + 98560u); if (!early) { memcpy(keep, y, 8192); memcpy(keepg, gated, 16384); } else if (!rc[1] && !rc[0]) { dy = off(gated, keepg, 4096); dq = off(y, keep, 2048); } }
#endif
      o[early] = rc[early] ? 0 : fnv(y, 8192); h[early] = fnv(st[early], 98304 + 2097152); if (!rc[early]) for (int i = 0; i < 2048; i++) if (y[i] - y[i] != 0) { fails++; printf("FAIL not finite\n"); break; } if (early && c->last_act_mode == 7) { fails++; printf("FAIL staged input still claimed\n"); } }
    if (tok == 2) sa[30] = -4.f;
#ifdef SC3_QWEN4_GDN_LAZY
    if (rc[0] != want[tok] || rc[1] != rc[0] || (want[tok] ? h[0] != before : h[0] == before) || !(dy < 1e-5) || !(dq < 1e-3)) { fails++; printf("FAIL token %d: rc %d %d, state step off by %.2e, output by %.2e\n", tok, rc[0], rc[1], dy, dq); } /* the output matrix rounds its input to 8 bits: one number that falls to the other side makes about 3e-4 */ worst = fmax(worst, dy);
    printf("token %d rc %d state step off by %.2e, output by %.2e, %u in the list\n", tok, rc[1], dy, dq, (unsigned)c->gdn_lazy[2].n); before = h[0]; } /* the ordinary path's state */
  { c->arena_base[2] = st[1]; const int e = sc3_gdn_lazy_settle(c, gp); busy("after a settle"); const double ds = off((float *)st[1], (float *)st[0], (98304 + 2097152) / 4); if (e || !(ds < 1e-5) || c->gdn_lazy[2].n) fails++; printf("%s settle rc %d: state off by %.2e; worst state step %.2e\n", e || !(ds < 1e-5) ? "FAIL" : "good", e, ds, worst); }
#ifdef SC3_QWEN4_AHEAD
  if (!nstrips || !nmix) fails++; printf("early strips %d, tokens that queued the next mix %d, waits %d\n", nstrips, nmix, waits);
#endif
  { uint64_t cy; asm volatile("%0 = C15:14" : "=r"(cy)); printf("cycles %llu\n", (unsigned long long)cy); }
  dstop = 1; printf("%s fails=%d\n", fails ? "FAIL" : "PASS", fails); return fails != 0; }
#else
    if (rc[0] != want[tok] || rc[1] != rc[0] || o[0] != o[1] || h[0] != h[1] || (want[tok] ? h[0] != before : h[0] == before)) { fails++; printf("FAIL token %d: rc %d %d, out %016llx %016llx, state %016llx %016llx\n", tok, rc[0], rc[1], o[0], o[1], h[0], h[1]); }
    printf("token %d rc %d out %016llx state %016llx\n", tok, rc[1], o[1], h[1]); before = h[0]; }
  { uint64_t cy; asm volatile("%0 = C15:14" : "=r"(cy)); printf("cycles %llu\n", (unsigned long long)cy); }
  dstop = 1; printf("%s fails=%d\n", fails ? "FAIL" : "PASS", fails); return fails != 0; }
#endif
