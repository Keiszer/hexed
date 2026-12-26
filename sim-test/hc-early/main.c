/* The hyper-connection mix in one hand-off (SC3_QWEN4_HC_EARLY) against the ordinary one, byte for byte, with the engine's control code.
 * argv[1]: 0 = Q8_0 up, 9 groups; 1 = Q6_K up, 9 groups; 2 = Q8_0 up, 8 groups (head); 3 = a refusal in between. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_qwen4_hc.h"
#include "sc3_session_layout.h"
#undef SC3_S_PTR
#define SC3_S_PTR(c, off) ((c)->s_base + (off))
#undef SC3_P3_NWORKERS
#define SC3_P3_NWORKERS 7u
#define SC3_HC_DOWN sc3_hc_opt_down_worker
#define SC3_HC_UP sc3_hc_opt_up_worker
#define SC3_HC_FINISH sc3_hc_opt_down_finish
#define A __attribute__((aligned(4096)))
unsigned long long qurt_timer_timetick_to_us(unsigned long long t){ return 0; }
unsigned long long qurt_timer_get_ticks(void){ return 0; }
struct sc3_p3_job { uint32_t job_kind; };
#ifdef SC3_QWEN4_AHEAD
#include "sc3_quasar_kern.h"
#include "ahead_struct.h"
#define SC3_GDN_EARLY_STATE 0x600000u
#define SC3_GDN_EARLY_VTCM 0x800000u
#define SC3_GDN_LATE_IN 0x300000u
#define SC3_MOEO_SH 0x513000u
/* GDN's strips (../gdn-early tests them): one transfer a thread that fills their whole place */
static uint8_t *gdn_to[8]; static uint32_t gdn_n; static const uint8_t *gdn_from;
void sc3_qk_run_init(struct sc3_qk_run *q, const struct sc3_qk_job *j, uint32_t t, uint8_t *a, uint32_t an, uint8_t *b, uint32_t bn, const uint8_t *act) { gdn_to[t] = a; gdn_n = an; q->done = t; q->n = q->na = 1u; }
int sc3_qk_run_push(struct sc3_qk_run *q, struct sc3_qk_fifo *f) { return gg_push(f->r, (dma_addr_t)(uintptr_t)gdn_to[q->done], (dma_addr_t)(uintptr_t)(gdn_from + q->done * 4096u), gdn_n) ? 0 : -41; }
#endif
struct sc3_ctx { struct sc3_hc_job hc_job; const float *hc_y; struct sc3_header *hdr; struct sc3_p3_job p3_job; atomic_uint qk_ready; atomic_int qk_err, pool_done, pool_bad, pool_gen; dma_ring *ring; uint32_t last_act_mode, vtcm_size; uint8_t *vtcm_base, *s_base, *arena_base[2];
#ifdef SC3_QWEN4_AHEAD
  struct sc3_ahead ahead; struct sc3_qk_job qk_job; struct sc3_gdn_late { struct sc3_qk_fifo f; struct sc3_qk_run p; } gdn_late[8];
#endif
};
static dma_ring *R[8]; static unsigned long long qt; static unsigned long long HAP_perf_get_qtimer_count(void){ return qt += 1000000ull; }
static int sc3_hc_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
/* The seven workers, one after another, when a new job has been published; the caller then runs the eighth share. */
static int seen_gen;
static int sc3_main_hvx_enter(struct sc3_ctx *c) { const int g = atomic_load(&c->pool_gen); if (g == seen_gen) return 0; seen_gen = g;
  if (c->p3_job.job_kind == 46u) { atomic_store(&c->pool_done, 7); return 0; }
  for (int t = 6; t >= 0; t--) { int rc = sc3_hc_share(c, R[t], t); if (rc) atomic_store(&c->pool_bad, rc); atomic_fetch_add(&c->pool_done, 1); } return 0; }
static void sc3_main_hvx_exit(struct sc3_ctx *c) {}
#ifdef SC3_QWEN4_AHEAD
#include "sc3_ahead.inc"
#endif
#include "engine_hc.h"
static uint64_t dstk[1024] __attribute__((aligned(128))); static volatile int dstop;
static void dma_thread(void*u){ uint32_t at[8]={0}; while(!dstop) for(int i=0;i<8;i++){ dma_ring*r=R[i]; while(*(volatile uint32_t*)&r->push_idx!=at[i]){ volatile dma_descriptor_2d*d=&r->desc[at[i]]; asm volatile("":::"memory"); unsigned rows=d->nrows_lo|((unsigned)d->nrows_hi<<8),n=d->row_size; const uint8_t*sp=(const uint8_t*)d->src; uint8_t*dp=(uint8_t*)d->dst;
   for(unsigned k=0;k<rows;k++,sp+=d->src_stride,dp+=d->dst_stride){ uint64_t*q=(uint64_t*)dp; const uint64_t*z=(const uint64_t*)sp; for(unsigned e=0;e<n/8;e++) q[e]=z[e]; }
   asm volatile("":::"memory"); d->done=1; at[i]=(at[i]+1)&r->idx_mask; } } thread_stop(); }
static uint32_t s = 2654435769u; static uint32_t rn(void){ s^=s<<13; s^=s>>17; s^=s<<5; return s; } static float rf(void){ return ((rn()>>8)/16777216.f-.5f)*2; }
#define DOWN_BYTES (9u * 256u * 1152u)
#ifdef SC3_QWEN4_AHEAD
#define VTB 0x800000u
#else
#define VTB (8 * (SC3_HC_VTCM_T + SC3_HC_EARLY_UP_T) + SC3_HC_EARLY_WS)
#endif
static uint8_t vt[VTB] A, rm[8][16384] A, w[32768 + DOWN_BYTES + SC3_HC_UP8_BYTES] A, sb[1 << 19] A, q80[260 * 256 * 34];
static float res0[8192] A, res[8192] A, x[2048] A, y[4][2048] A;
static struct sc3_header hd A; static struct sc3_ctx ctx;
static int fails, early_used, routers;
#define CK(c, ...) do { if (!(c)) { fails++; printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
#define SEEN(t) (((t) * 5 + part) % 13) /* of the twelve chunks after the first */
#define GDNS (way == 1 && n == 3)
#define RINGS(n) for (int q = 0; q < 8; q++) CK(R[q]->push_idx == R[q]->pop_idx, "%s left ring %d busy", n, q)
static uint16_t half(void) { return (uint16_t)(((rn() & 0x8000u)) | (0x1800u + (rn() & 0x3ffu))); } /* about +-0.002 to 0.004 */
int main(int argc, char **argv) {
  const int part = argc > 1 ? atoi(argv[1]) : 0;
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); thread_create(dma_thread, dstk + 1020, 1, 0);
  struct sc3_ctx *c = &ctx; c->hdr = &hd; c->ring = R[7]; c->vtcm_base = vt; c->s_base = sb; c->arena_base[0] = w; hd.kv_k_off = 0;
  const uint32_t q8 = part != 1, G = part == 2 ? 8u : 9u; const float eps = 1e-6f;
  float *gam = (float *)w; for (int i = 0; i < 8192; i++) gam[i] = 1.f + .3f * rf();
  for (uint32_t i = 0; i < 260u * 256u; i++) { uint8_t *b = q80 + i * 34; uint16_t h = half(); memcpy(b, &h, 2); for (int k = 0; k < 32; k++) b[2 + k] = (uint8_t)rn(); }
  CK(!sc3_hc_pack_down(w + 32768, q80, G == 9u ? 260u : 256u), "pack");
  uint8_t *up = w + 32768 + DOWN_BYTES;
  if (q8) for (int st = 0; st < 256; st++) { uint8_t *p = up + st * 8704u; for (int i = 0; i < 8192; i++) p[i] = (uint8_t)rn(); for (int i = 0; i < 256; i++) ((uint16_t *)(p + 8192))[i] = half(); }
  else for (int t = 0; t < 2048; t++) { uint8_t *p = up + t * 896u; for (int i = 0; i < 768; i++) p[i] = (uint8_t)rn(); for (int i = 0; i < 64; i++) ((uint16_t *)(p + 768))[i] = half(); }
  struct sc3_hc_site hs = { .arena = 0, .gamma_off = 0, .down_off = 32768, .up_off = 32768 + DOWN_BYTES, .groups = G, .reserved = { q8 ? 753u : 0u, 0 } }; memcpy(&hs.eps_bits, &eps, 4);
  for (int i = 0; i < 8192; i++) res0[i] = 4.f * rf(); for (int n = 0; n < 4; n++) for (int i = 0; i < 2048; i++) y[n][i] = 2.f * rf() * (1 + n);
  /* Four mixes in a row with a combine between them. way 0: the ordinary path; 1: early, the combine taken along; 2: early, combine apart; 3: too little memory, so the ordinary path with the combine taken along. */
  static float kx[4][2048] A, kr[4][8192] A; static uint8_t kw[4][SC3_HC_WS_BYTES] A, ki[4][16]; uint64_t cyc[4] = {0};
  uint8_t *ws = sb + SC3_HC_WS_OFF(&hd), *inj = sb + SC3_HC_INJ_OFF(&hd);
  for (int way = 0; way < 4; way++) { memcpy(res, res0, sizeof res); memset(sb, 0xA5, sizeof sb); memset(vt, 0x5A, sizeof vt); c->vtcm_size = way == 0 || way == 3 ? 8 * SC3_HC_VTCM_T : sizeof vt;
    for (int n = 0; n < 4; n++) { memset(x, 0xA5, sizeof x);
      if (n && part != 2) { if (way & 1) c->hc_y = y[n]; else sc3_hc_combine(res, y[n], (float *)inj); }
      if (part == 3 && n == 2) { const float was = res[2048 * 3 + 77]; res[2048 * 3 + 77] = NAN; int rc = sc3_hc_mix(c, &hs, res, x); CK(rc == -55, "way %d: NaN gave %d", way, rc); RINGS("refusal"); CK(c->hc_y == NULL, "combine left pending");
        if (way == 0) { memcpy(res, kr[1], sizeof res); } else memcpy(res, kr[1], sizeof res); memcpy(inj, ki[1], 16); if (way & 1) c->hc_y = y[n]; else sc3_hc_combine(res, y[n], (float *)inj); (void)was; }

#ifdef SC3_QWEN4_AHEAD /* mixes 0 and 2 queue for 1 and 3, as a block before a mix does */
      const int q = way && way != 3 && !(n & 1); if (q) { c->ahead.want = SC3_AHEAD_MIX; c->ahead.down = w + 32768; c->ahead.gamma = (const float *)w; c->ahead.groups = G; memset(c->ahead.got, 0, 8); memset(vt + SC3_AHEAD_MORE_AT, 0xC3, VTB - SC3_AHEAD_MORE_AT);
        /* mix 0 as GDN does it (way 1: eight more chunks) or the attention (way 2); mix 2 as the experts do it: gamma and the first chunks, then some of the others are queued and seen to
         * arrive before, a different number by every thread */
        c->ahead.more = n == 2 || way == 1; c->ahead.first = n == 2; memset(c->ahead.in, 0, 8);
        if (n == 2) for (int t = 0; t < 8; t++) { CK(sc3_ahead_first(c, R[t], t) == 5, "first"); for (int k = 0; k < 5; k++) while (gg_pop_timeout(R[t], 1) <= 0) { } for (int k = 0; k < SEEN(t); k++) { CK(sc3_ahead_more(c, R[t], t) == 1, "more"); while (gg_pop_timeout(R[t], 1) <= 0) { } } } }
      const int e = way && way != 3 && (n & 1); if (e) { c->ahead.want = GDNS ? SC3_AHEAD_GDN : SC3_AHEAD_EXPERTS; gdn_from = w + 65536; c->ahead.router = (uint64_t)(uintptr_t)(w + 65536); memset(c->ahead.got, 0, 8); } /* mixes 1 and 3 queue the router's strips or, mix 3 in way 1, GDN's, where chunks of their own were */
#endif
      uint64_t t0 = hexagon_sim_read_pcycles(); int rc = sc3_hc_mix(c, &hs, res, x); cyc[way] += hexagon_sim_read_pcycles() - t0;
      CK(rc == 0, "way %d mix %d rc %d", way, n, rc);
#ifdef SC3_QWEN4_AHEAD
      c->ahead.have = SC3_AHEAD_NONE; if (q) { for (int t = 0; t < 8; t++) CK(((R[t]->push_idx - R[t]->pop_idx) & R[t]->idx_mask) == (n == 2 ? SC3_HC_REST + SC3_HC_MORE - SEEN(t) : 1u + SC3_HC_PRE + (way == 1 ? SC3_HC_MORE : 0u)) && c->ahead.got[t], "way %d mix %d: ring %d holds %u", way, n, t, (unsigned)((R[t]->push_idx - R[t]->pop_idx) & R[t]->idx_mask)); c->ahead.want = SC3_AHEAD_NONE; c->ahead.have = SC3_AHEAD_MIX; c->ahead.had = c->ahead.more; c->ahead.had_first = c->ahead.first; c->ahead.more = c->ahead.first = 0u; early_used++; } else if (e) { c->ahead.want = SC3_AHEAD_NONE; c->ahead.had = c->ahead.had_first = 0u;
        for (int t = 0; t < 8; t++) { CK(((R[t]->push_idx - R[t]->pop_idx) & R[t]->idx_mask) == 1u && c->ahead.got[t], "way %d mix %d: ring %d without one router strip", way, n, t); while (R[t]->push_idx != R[t]->pop_idx) gg_pop_timeout(R[t], 1); CK(GDNS ? !memcmp(vt + SC3_AHEAD_GDN_AT + t * SC3_AHEAD_GDN_T, w + 65536 + t * 4096, SC3_AHEAD_GDN_T) : !memcmp(vt + SC3_AHEAD_RT_AT + t * SC3_AHEAD_RT_T, w + 65536 + t * 131072, 131072), "way %d mix %d: router strip %d", way, n, t); } routers++; } else
#endif
      RINGS("mix");
      if (way == 0) { memcpy(kx[n], x, 8192); memcpy(kr[n], res, 32768); memcpy(kw[n], ws, SC3_HC_WS_BYTES); memcpy(ki[n], inj, 16);
        int nz = 0; for (int i = 0; i < 2048; i++) nz += x[i] != 0 && fabsf(x[i]) < 1e30f; CK(nz > 1900, "x mostly zero or not finite (%d)", nz); if (n && part != 2) CK(memcmp(kr[n], kr[n - 1], 32768), "combine did nothing"); continue; }
      CK(!memcmp(x, kx[n], 8192), "way %d mix %d: x differs", way, n); CK(!memcmp(res, kr[n], 32768), "way %d mix %d: residual differs", way, n); CK(!memcmp(inj, ki[n], 16), "way %d mix %d: weights differ", way, n);
      CK(!memcmp(ws, kw[n], 1024), "way %d mix %d: lo differs", way, n); for (int t = 0; t < 8; t++) CK(!memcmp((uint8_t *)c->hc_job.part + t * 1152, kw[n] + 1024 + t * 1152, G * 128), "way %d mix %d: part %d differs", way, n, t);
      CK(!memcmp(c->hc_job.u, kw[n] + 10240, 32768) && !memcmp(c->hc_job.gated, kw[n] + 43008, 32768) && (way == 3) == ((uint8_t *)c->hc_job.u == ws + 10240), "way %d mix %d: u or gated differs", way, n); } }
  printf("packets per mix: ordinary %llu, early with combine %llu, early %llu (all threads in turn)\n", (unsigned long long)cyc[0] / 12, (unsigned long long)cyc[1] / 12, (unsigned long long)cyc[2] / 12);
#ifdef SC3_QWEN4_AHEAD
  CK(early_used == 4 && routers == 4, "early chunks used %d times, router strips queued %d times", early_used, routers); printf("early chunks used %d times, router strips queued %d times\n", early_used, routers);
#endif
  dstop = 1; printf("%s part=%d fails=%d\n", fails ? "FAIL" : "PASS", part, fails); return fails != 0; }
