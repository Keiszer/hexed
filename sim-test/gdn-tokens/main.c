/* The engine's real GDN control code and kernels on five tokens: good, refused (NaN input), good, refused (bad ssm_a), good.
 * Prints a hash of the output, history and state after each; the current and the new version must print the same. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_gdn_opt.h"
#include "sc3_gdn_tokens.h"
#include "sc3_session_layout.h"
#undef SC3_S_PTR
#define SC3_S_PTR(c, off) ((c)->s_base + (off))
#undef SC3_P3_NWORKERS
#undef SC3_P3_NTHREADS
#define SC3_P3_NWORKERS 7u
#define SC3_P3_NTHREADS 8u
#define A __attribute__((aligned(4096)))
unsigned long long qurt_timer_timetick_to_us(unsigned long long t){ return 0; }
unsigned long long qurt_timer_get_ticks(void){ return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m){return 0;} int qurt_hvx_unlock(void){return 0;}
int qurt_mem_cache_clean(qurt_addr_t a,qurt_size_t s,qurt_mem_cache_op_t o,qurt_mem_cache_type_t t){return 0;}
struct sc3_p3_job { uint32_t job_kind; const uint8_t *gdn_w; const float *gdn_x; float *gdn_y; uint32_t gdn_R, gdn_K, gdn_mode; float *gdn_ring; const float *gdn_conv_w; float *gdn_conv_out, *gdn_state;
  const float *gdn_q, *gdn_k, *gdn_v, *gdn_g, *gdn_beta, *gdn_z, *gdn_norm; float *gdn_out; float gdn_eps; const float *gdn_dt, *gdn_a; float *gdn_g_out, *gdn_beta_out, *gdn_step_out; int32_t *gdn_err; };
struct sc3_ctx { const struct sc3_gdn_tokens *gdn_tokens; struct sc3_header *hdr; struct sc3_p3_job p3_job; atomic_int pool_done, pool_bad, pool_gen; dma_ring *ring; uint32_t nth, last_act_mode; uint8_t *vtcm_base, *s_base, *w_base, *arena_base[8]; uint64_t vtcm_size; };
static uint8_t *sc3_w_ptr(const struct sc3_ctx *c, const struct sc3_desc *d) { return c->arena_base[d->arena_id] + d->blob_off; }
static dma_ring *R[8]; static uint8_t vt[8*0x40000] A, rm[8][16384] A, sb[1<<19] A, w0[1<<19] A, st[4*0x220000] A; static float x[2048] A, y[2048] A; static struct sc3_header hd A; static struct sc3_ctx ctx;
static uint32_t s = 2654435769u; static uint32_t rn(void){ s^=s<<13; s^=s>>17; s^=s<<5; return s; } static float rf(void){ return ((rn()>>8)/16777216.f-.5f)*2; }
static int fails, tok, ngemv; static unsigned long long qt; static unsigned long long HAP_perf_get_qtimer_count(void){ return qt += 1000000ull; }
/* Stands in for the big multiplications: fills the output and, like them, overwrites DSP memory. */
static int sess_gemv(struct sc3_ctx *c, uint32_t d, const float *xi, void *u, float *o, uint32_t *b, int e, int f) {
  for (int i = 0; i < 8; i++) if (R[i]->push_idx != R[i]->pop_idx) { fails++; printf("FAIL token %d: ring %d not empty before a multiplication\n", tok, i); R[i]->pop_idx = R[i]->push_idx; }
  memset(vt, 0x5A + ngemv++, sizeof vt); c->last_act_mode = 7;
  if (d == 0) for (int i = 0; i < 12288; i++) o[i] = xi[i & 2047] == xi[i & 2047] ? .3f * xi[i & 2047] + .001f * (i >> 11) : .5f; else memcpy(o, xi, 8192);
  return 0; }
static int sc3_gdn_opt_share(struct sc3_ctx *c, const struct sc3_p3_job *j, dma_ring *r, uint32_t tid);
static int sc3_tok_share(struct sc3_ctx *c, uint32_t kind, dma_ring *r, uint32_t tid) { if (kind != 31u) return -99; return sc3_gdn_tokens_share(c->gdn_tokens, r, c->vtcm_base + (uint64_t)tid * SC3_GDN_OPT_VTCM_T, tid, c->nth); }
static int sess_gemv_tokens(struct sc3_ctx *c, uint32_t d, uint32_t n, const float *const *x, float *const *o) { for (uint32_t i = 0; i < n; i++) { int rc = sess_gemv(c, d, x[i], NULL, o[i], NULL, 0, 0); if (rc) return rc; } return 0; }
/* The seven workers, one after another, each with its own copy of the job. */
static int sc3_main_hvx_enter(struct sc3_ctx *c) { for (int t = 6; t >= 0; t--) { struct sc3_p3_job j = c->p3_job; int rc = j.job_kind >= 31u ? sc3_tok_share(c, j.job_kind, R[t], t) : sc3_gdn_opt_share(c, &j, R[t], t); if (rc) atomic_store(&c->pool_bad, rc); atomic_fetch_add(&c->pool_done, 1); } return 0; }
static void sc3_main_hvx_exit(struct sc3_ctx *c) {}
#include "engine_gdn.h"
static uint64_t dstk[1024] __attribute__((aligned(128))); static volatile int dstop;
static void dma_thread(void*u){ uint32_t at[8]={0}; while(!dstop) for(int i=0;i<8;i++){ dma_ring*r=R[i]; while(*(volatile uint32_t*)&r->push_idx!=at[i]){ volatile dma_descriptor_2d*d=&r->desc[at[i]]; asm volatile("":::"memory"); unsigned rows=d->nrows_lo|((unsigned)d->nrows_hi<<8),n=d->row_size; const uint8_t*sp=(const uint8_t*)d->src; uint8_t*dp=(uint8_t*)d->dst;
   for(unsigned k=0;k<rows;k++,sp+=d->src_stride,dp+=d->dst_stride){ uint64_t*q=(uint64_t*)dp; const uint64_t*z=(const uint64_t*)sp; for(unsigned e=0;e<n/8;e++) q[e]=z[e]; }
   asm volatile("":::"memory"); d->done=1; at[i]=(at[i]+1)&r->idx_mask; } } thread_stop(); }
static uint64_t fnv(const void *p, uint32_t n) { const uint64_t *q = p; uint64_t h = 14695981039346656037ull; for (uint32_t i = 0; i < n / 8; i++) h = (h ^ q[i]) * 1099511628211ull; return h; }
static float xs[8][2048] A, ys[4][2048] A;
#define SLOT 0x220000u
int main(int argc, char **argv) {
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); thread_create(dma_thread, dstk + 1020, 1, 0);
  struct sc3_ctx *c = &ctx; c->hdr = &hd; c->ring = R[7]; c->nth = 8; c->vtcm_base = vt; c->vtcm_size = sizeof vt; c->s_base = sb; c->w_base = w0; c->arena_base[0] = w0; c->arena_base[1] = st; hd.kv_k_off = 0;
  hd.desc[1] = (struct sc3_desc){ .mode = SC3_MODE_BF16_PROBE, .R = 64, .K = 2048, .blob_off = 0, .arena_id = 0 }; uint16_t *bf = (uint16_t *)w0; float *cw = (float *)(w0 + 262144), *dt = (float *)(w0 + 393216), *sa = dt + 32, *nm = dt + 64;
  for (int i = 0; i < 64*2048; i++) bf[i] = 0x3C00 + (rn() & 0x80ff); for (int i = 0; i < 32768; i++) cw[i] = rf() * .5f; for (int i = 0; i < 32; i++) { dt[i] = rf(); sa[i] = -1.f - .1f * i; } for (int i = 0; i < 128; i++) nm[i] = 1 + rf() * .1f;
  float eps = 1e-6f; struct sc3_gdn_layer gl = { .qkvz_desc = 0, .ba_desc = 1, .ssm_out_desc = 2, .conv1d_arena = 0, .conv1d_off = 262144, .dt_bias_off = 393216, .ssm_a_off = 393344, .ssm_norm_off = 393472, .state_arena = 1, .ring_off = 0, .state_off = 98304 }; memcpy(&gl.eps_bits, &eps, 4);

  /* reference: eight tokens one at a time */
  /* case k: tokens per pass, whether copies are kept, how many tokens stand; then one more token goes on from there. Case 9: refusals. */
  static const struct { int n, keep, take; } P[] = { {2,1,2}, {2,1,1}, {3,1,2}, {2,0,2}, {4,1,1}, {4,0,4}, {3,1,3} };
  const int part = argc > 1 ? atoi(argv[1]) : 0; enum { NT = 5 }; const int nref = part == 9 ? 2 : P[part].take + 1 > P[part].n ? P[part].take + 1 : P[part].n; static uint64_t ho[NT], hs[NT]; static uint8_t start[98304 + 2097152] A; memcpy(start, st, sizeof start);
  #define CK(c, ...) do { if (!(c)) { fails++; printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
  #define RINGS(w) for (int q = 0; q < 8; q++) CK(R[q]->push_idx == R[q]->pop_idx, "%s left ring %d busy", w, q)
  for (int i = 0; i < NT * 2048; i++) xs[0][i] = rf();
  uint64_t t1 = hexagon_sim_read_pcycles();
  for (tok = 0; tok < nref; tok++) { int rc = sc3_gdn_run_one_token(c, &gl, xs[tok], ys[0]); CK(rc == 0, "one-token rc %d", rc); ho[tok] = fnv(ys[0], 8192); hs[tok] = fnv(st, sizeof start); }
  t1 = hexagon_sim_read_pcycles() - t1; (void)t1; RINGS("one token");
  if (part != 9) { memcpy(st, start, sizeof start); int cur = 0, pos = 0;
   for (int k = part, go = 0; go < 2; go++) { const int n = go ? 1 : P[k].n;
    struct sc3_gdn_tokens t = { .n = n }; float *y4[4]; int at[4];
    for (int i = 0; i < n; i++) { at[i] = P[k].keep ? (cur + i) & 3 : cur; uint8_t *b = st + at[i] * (size_t)SLOT; t.x[i] = xs[pos + i]; t.ws[i] = sb + i * SC3_GDN_TOK_WS; y4[i] = ys[i]; t.ring[i] = i && !P[k].keep ? NULL : (float *)b; t.state[i] = i && !P[k].keep ? NULL : (float *)(b + 98304); }
    tok = pos; int rc = sc3_gdn_run_tokens(c, &gl, &t, y4); CK(rc == 0, "pass %d rc %d", k, rc); RINGS("pass");
    for (int i = 0; i < n; i++) { CK(fnv(ys[i], 8192) == ho[pos + i], "pass %d token %d output", k, i); if (P[k].keep || i == n - 1) CK(fnv(st + at[i] * (size_t)SLOT, sizeof start) == hs[pos + i], "pass %d token %d state", k, i); }
    printf("pass n=%d keep=%d from token %d, %d stand\n", n, P[k].keep, pos, P[k].take); if (!go) { pos += P[k].take; cur = P[k].keep ? at[P[k].take - 1] : 0; } } }
  else { /* refusals leave everything alone; bad arguments are refused */
    memcpy(st, start, sizeof start); struct sc3_gdn_tokens t = { .n = 2, .x = { xs[0], xs[1] }, .ws = { sb, sb + SC3_GDN_TOK_WS }, .ring = { (float *)st, (float *)(st + SLOT) }, .state = { (float *)(st + 98304), (float *)(st + SLOT + 98304) } }; float *y4[4] = { ys[0], ys[1], ys[2], ys[3] };
    float keep = xs[1][17]; xs[1][17] = NAN; int rc = sc3_gdn_run_tokens(c, &gl, &t, y4); xs[1][17] = keep; CK(rc == -55, "NaN in token 1 gave %d", rc); RINGS("refusal"); CK(!memcmp(st, start, sizeof start), "refusal changed the state");
    keep = sa[30]; sa[30] = .5f; rc = sc3_gdn_run_tokens(c, &gl, &t, y4); sa[30] = keep; CK(rc == -56, "bad ssm_a gave %d", rc); RINGS("refusal 2"); CK(!memcmp(st, start, sizeof start), "refusal 2 changed the state");
    t.ring[1] = NULL; CK(sc3_gdn_run_tokens(c, &gl, &t, y4) == -51, "half a copy accepted"); t.ring[1] = (float *)(st + SLOT); t.n = 5; CK(sc3_gdn_run_tokens(c, &gl, &t, y4) == -51, "five tokens accepted"); t.n = 0; CK(sc3_gdn_run_tokens(c, &gl, &t, y4) == -51, "no tokens accepted");
    t.n = 2; tok = 0; CK(sc3_gdn_run_tokens(c, &gl, &t, y4) == 0, "good pass after refusals"); CK(fnv(ys[1], 8192) == ho[1] && fnv(st + SLOT, sizeof start) == hs[1] && fnv(st, sizeof start) == hs[0], "good pass after refusals differs"); printf("refusals done\n"); }
  dstop = 1; printf("%s part=%d fails=%d\n", fails ? "FAIL" : "PASS", part, fails); return fails != 0; }
