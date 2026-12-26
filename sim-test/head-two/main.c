/* The engine's output layer for two tokens against one at a time, byte for byte: the mix with random weights, then a
 * packed score matrix (CASE, made by qk_ref) and each token's top score. argv[1]: 0 = two residuals, 3 = refusals. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_qwen4_hc.h"
#include "sc3_quasar_kern.h"
#include "sc3_session_layout.h"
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
#define SC3_HC_DOWN sc3_hc_opt_down_worker
#define SC3_HC_UP sc3_hc_opt_up_worker
#define SC3_HC_FINISH sc3_hc_opt_down_finish
#define SC3_N_W(c) 1u
#define SC3_QK_JOB_ACT map.act_off
#define A __attribute__((aligned(4096)))
#define INC(n, f) asm(".section .rodata\n.p2align 12\n.globl " #n "\n" #n ":\n.incbin \"" f "\"\n.previous\n"); extern const uint8_t n[];
INC(kase, CASE)
unsigned long long qurt_timer_timetick_to_us(unsigned long long t){ return 0; }
unsigned long long qurt_timer_get_ticks(void){ return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m){ return 0; } int qurt_hvx_unlock(void){ return 0; }
int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t s_, qurt_mem_cache_op_t o, qurt_mem_cache_type_t t){ return 0; }
struct sc3_p3_job { uint32_t job_kind; };
struct sc3_ctx { struct sc3_hc_job hc_job, hc_job2; struct sc3_qk_job qk_job; struct sc3_qk_job2 qk_job2; struct sc3_qk_top qk_top[8], qk_top2[8]; atomic_uint qk_ready; atomic_int qk_err; uint32_t qk_flush;
  struct sc3_header *hdr; struct sc3_p3_job p3_job; atomic_int pool_done, pool_bad, pool_gen; dma_ring *ring; uint32_t last_act_mode, last_act_K, last_act_off_v, nth, pool_created;
  uint8_t *vtcm_base, *s_base, *w_base, *arena_base[8]; uint64_t arena_size[8], s_size, vtcm_size; };
static inline uint8_t *sc3_w_ptr(const struct sc3_ctx *c, const struct sc3_desc *d) { return c->arena_base[d->arena_id] + d->blob_off; }
static dma_ring *R[8]; static unsigned long long qt; static unsigned long long HAP_perf_get_qtimer_count(void){ return qt += 1000000ull; }
static int sc3_hc_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
/* A matrix job needs all eight shares started before any finishes, so the caller's share does all eight; the workers' turns do nothing. */
static int sc3_qk_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid) { int rc[8], err = 0; if (tid != 7u) return 0;
  for (int t = 0; t < 8; t++) if ((rc[t] = sc3_qk_start(&c->qk_job, R[t], t))) err = rc[t];
  for (int t = 0; t < 8; t++) { if (err) { if (!rc[t]) sc3_qk_cancel(&c->qk_job, R[t]); } else if ((rc[t] = sc3_qk_finish(&c->qk_job, R[t], t))) return rc[t]; } return err; }
static int sc3_tok_share(struct sc3_ctx *c, uint32_t kind, dma_ring *r, uint32_t tid) {
  if (kind == 34u) { struct sc3_hc_job *const j[2] = { &c->hc_job, &c->hc_job2 }; uint8_t *vt = c->vtcm_base + (uint64_t)tid * SC3_HC_VTCM_T; return c->hc_job.phase ? sc3_hc_opt_up2_worker(j, r, vt, tid) : sc3_hc_opt_down2_worker(j, r, vt, tid); }
  if (kind != 32u) return -99; if (tid != 7u) return 0; int rc[8], err = 0;
  for (int t = 0; t < 8; t++) if ((rc[t] = sc3_qk_start2(&c->qk_job2, R[t], t))) err = rc[t];
  for (int t = 0; t < 8; t++) { if (err) { if (!rc[t]) sc3_qk_cancel2(&c->qk_job2, R[t]); } else if ((rc[t] = sc3_qk_finish2(&c->qk_job2, R[t], t))) return rc[t]; } return err; }
static int seen_gen;
static int sc3_main_hvx_enter(struct sc3_ctx *c) { const int g = atomic_load(&c->pool_gen); if (g == seen_gen) return 0; seen_gen = g; const uint32_t k = c->p3_job.job_kind;
  for (int t = 6; t >= 0; t--) { int rc = k >= 31u ? sc3_tok_share(c, k, R[t], t) : k == 30u ? sc3_qk_share(c, R[t], t) : sc3_hc_share(c, R[t], t); if (rc) atomic_store(&c->pool_bad, rc); atomic_fetch_add(&c->pool_done, 1); } return 0; }
static void sc3_main_hvx_exit(struct sc3_ctx *c) {}
#include "engine_head.h"
static uint64_t dstk[1024] __attribute__((aligned(128))); static volatile int dstop;
static void dma_thread(void*u){ uint32_t at[8]={0}; while(!dstop) for(int i=0;i<8;i++){ dma_ring*r=R[i]; while(*(volatile uint32_t*)&r->push_idx!=at[i]){ volatile dma_descriptor_2d*d=&r->desc[at[i]]; asm volatile("":::"memory"); unsigned rows=d->nrows_lo|((unsigned)d->nrows_hi<<8),n=d->row_size; const uint8_t*sp=(const uint8_t*)d->src; uint8_t*dp=(uint8_t*)d->dst;
   for(unsigned k=0;k<rows;k++,sp+=d->src_stride,dp+=d->dst_stride){ uint64_t*q=(uint64_t*)dp; const uint64_t*z=(const uint64_t*)sp; for(unsigned e=0;e<n/8;e++) q[e]=z[e]; }
   asm volatile("":::"memory"); d->done=1; at[i]=(at[i]+1)&r->idx_mask; } } thread_stop(); }
static uint32_t s = 2654435769u; static uint32_t rn(void){ s^=s<<13; s^=s>>17; s^=s<<5; return s; } static float rf(void){ return ((rn()>>8)/16777216.f-.5f)*2; }
static uint16_t half(void) { return (uint16_t)(((rn() & 0x8000u)) | (0x1800u + (rn() & 0x3ffu))); }
#define DOWN_BYTES (8u * 256u * 1152u)
#define W_HC (32768u + DOWN_BYTES + SC3_HC_UP8_BYTES)
static uint8_t vt[0x800000] A, rm[8][16384] A, w0[65536] A, w[W_HC + (8u << 20)] A, sb[6u << 20] A, q80[256 * 256 * 34];
static struct sc3_header hd A; static struct sc3_ctx ctx;
static float ores[2][8192], ox[2][2048], olg[2][4096]; static uint32_t otok[2];
static int fails;
#define CK(c_, ...) do { if (!(c_)) { fails++; printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
#define RINGS(n) for (int q = 0; q < 8; q++) CK(R[q]->push_idx == R[q]->pop_idx, "%s left ring %d busy", n, q)
int main(int argc, char **argv) {
  const int part = argc > 1 ? atoi(argv[1]) : 0; const uint64_t *h = (const uint64_t *)kase; const uint32_t m = h[0], RR = h[1], K = h[2], RP = (RR + 31u) & ~31u;
  const uint8_t *blob = (const uint8_t *)((uintptr_t)(kase + 128 + K * 4 + RR * 16 + 127) & ~127ul);
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); thread_create(dma_thread, dstk + 1020, 1, 0);
  struct sc3_ctx *c = &ctx; c->hdr = &hd; c->ring = R[7]; c->nth = 8; c->pool_created = 7; c->vtcm_base = vt; c->vtcm_size = sizeof vt; c->s_base = sb; c->s_size = sizeof sb; c->w_base = w0; c->arena_base[0] = w; c->arena_size[0] = sizeof w;
  if (K != 2048u || RP > 4096u || h[3] > 8u << 20) { printf("FAIL case\n"); return 1; }
  memcpy(w + W_HC, blob, h[3]);
  const float eps = 1e-6f; float *gam = (float *)w; for (int i = 0; i < 8192; i++) gam[i] = 1.f + .3f * rf();
  for (uint32_t i = 0; i < 256u * 256u; i++) { uint8_t *b = q80 + i * 34; uint16_t hh = half(); memcpy(b, &hh, 2); for (int k = 0; k < 32; k++) b[2 + k] = (uint8_t)rn(); }
  CK(!sc3_hc_pack_down(w + 32768, q80, 256u), "pack");
  for (int st = 0; st < 256; st++) { uint8_t *p = w + 32768 + DOWN_BYTES + st * 8704u; for (int i = 0; i < 8192; i++) p[i] = (uint8_t)rn(); for (int i = 0; i < 256; i++) ((uint16_t *)(p + 8192))[i] = half(); }
  struct sc3_hc_site *hs = (struct sc3_hc_site *)w0; *hs = (struct sc3_hc_site){ .arena = 0, .gamma_off = 0, .down_off = 32768, .up_off = 32768 + DOWN_BYTES, .groups = 8, .reserved = { 753u, 0 } }; memcpy(&hs->eps_bits, &eps, 4);
  hd.kv_k_off = 0; hd.hc_tab_off = 0; hd.head_site = 0; hd.head_desc = 0; hd.vocab = RR; hd.raw_act_f32_off = 262144; hd.logits_off = 286720 - 4u * RR; /* the scores start at logits_off + 4 * vocab, which must be 128-byte aligned */
  hd.desc[0] = (struct sc3_desc){ .mode = m, .R = RR, .K = K, .blob_off = W_HC, .arena_id = 0 };
  for (int n = 0; n < 2; n++) for (int i = 0; i < 8192; i++) ores[n][i] = 4.f * rf() * (1 + n);
  float *res0 = (float *)(sb + SC3_HC_RES_OFF(&hd)), *res1 = (float *)(sb + SC3_HC_TOK_OFF(&hd)), *x0 = (float *)(sb + hd.raw_act_f32_off), *x1 = (float *)(sb + SC3_HC_TOK_OFF(&hd) + SC3_HC_TOK_X);
  float *l0 = (float *)(sb + SC3_HEAD_LOGITS_OFF(&hd)), *l1 = (float *)(sb + SC3_HEAD_TOK_OFF(&hd));
  uint64_t t1 = 0, t2 = 0, t0;
  for (int n = 0; n < 2; n++) { memset(sb, 0, sizeof sb); memcpy(res0, ores[n], 32768); t0 = hexagon_sim_read_pcycles();
    int rc = sc3_head_run(c, &otok[n]); t1 += hexagon_sim_read_pcycles() - t0; CK(rc == 0, "one-token rc %d", rc); RINGS("one token"); memcpy(ox[n], x0, 8192); memcpy(olg[n], l0, RP * 4u);
    uint32_t b = 0; for (uint32_t i = 1; i < RR; i++) if (olg[n][i] > olg[n][b]) b = i; CK(b == otok[n], "one-token top %u, its scores say %u", otok[n], b);
    int nz = 0; for (uint32_t i = 0; i < RR; i++) nz += olg[n][i] != 0; CK(nz > (int)RR * 9 / 10, "one-token scores mostly zero (%d)", nz); }
  CK(otok[0] != otok[1] && memcmp(olg[0], olg[1], RR * 4u), "the two tokens look the same (top %u %u)", otok[0], otok[1]);
  if (part == 0) for (int go = 0; go < 2; go++) { /* second time: swapped */
    memset(sb, 0, sizeof sb); memcpy(res0, ores[go], 32768); memcpy(res1, ores[1 - go], 32768); memset(l0, 0xA5, RP * 4u); memset(l1, 0xA5, RP * 4u); uint32_t tok[2] = { ~0u, ~0u };
    t0 = hexagon_sim_read_pcycles(); int rc = sc3_head_run_pair(c, tok); if (!go) t2 = hexagon_sim_read_pcycles() - t0; CK(rc == 0, "pair rc %d", rc); RINGS("pair");
    for (int n = 0; n < 2; n++) { const int of = go ? 1 - n : n; CK(!memcmp(n ? x1 : x0, ox[of], 8192), "order %d token %d: mixed input differs", go, n); CK(!memcmp(n ? l1 : l0, olg[of], RP * 4u), "order %d token %d: scores differ", go, n); CK(tok[n] == otok[of], "order %d token %d: top %u, alone %u", go, n, tok[n], otok[of]); } }
  else { uint32_t tok[2];
    for (int n = 0; n < 2; n++) { memcpy(res0, ores[0], 32768); memcpy(res1, ores[1], 32768); (n ? res1 : res0)[2048 * 3 + 77] = NAN; int rc = sc3_head_run_pair(c, tok); CK(rc == -55, "NaN in token %d gave %d", n, rc); RINGS("refusal"); }
    memcpy(res0, ores[0], 32768); memcpy(res1, ores[1], 32768); CK(!sc3_head_run_pair(c, tok) && tok[0] == otok[0] && tok[1] == otok[1] && !memcmp(l1, olg[1], RP * 4u), "good pass after refusals differs"); printf("refusals done\n"); }
  if (part == 0) printf("packets: two one-token heads %llu, one pair %llu (all threads in turn)\n", (unsigned long long)t1 / 3, (unsigned long long)t2 / 3);
  dstop = 1; printf("%s part=%d fails=%d\n", fails ? "FAIL" : "PASS", part, fails); return fails != 0; }
