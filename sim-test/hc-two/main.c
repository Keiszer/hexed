/* The engine's hyper-connection control code and kernels: two tokens per pass against one at a time, byte for byte.
 * Random weights and inputs. argv[1]: 0 = Q8_0 up, 9 groups; 1 = Q6_K up, 9 groups; 2 = Q8_0 up, 8 groups (head); 3 = refusals. */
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
struct sc3_ctx { struct sc3_hc_job hc_job, hc_job2; struct sc3_header *hdr; struct sc3_p3_job p3_job; atomic_int pool_done, pool_bad, pool_gen; dma_ring *ring; uint32_t last_act_mode; uint8_t *vtcm_base, *s_base, *arena_base[8]; };
static dma_ring *R[8]; static unsigned long long qt; static unsigned long long HAP_perf_get_qtimer_count(void){ return qt += 1000000ull; }
static int sc3_hc_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
static int sc3_tok_share(struct sc3_ctx *c, uint32_t kind, dma_ring *r, uint32_t tid);
/* The seven workers, one after another, when a new job has been published; the caller then runs the eighth share. */
static int seen_gen;
static int sc3_main_hvx_enter(struct sc3_ctx *c) { const int g = atomic_load(&c->pool_gen); if (g == seen_gen) return 0; seen_gen = g;
  for (int t = 6; t >= 0; t--) { int rc = c->p3_job.job_kind == 34u ? sc3_tok_share(c, 34u, R[t], t) : sc3_hc_share(c, R[t], t); if (rc) atomic_store(&c->pool_bad, rc); atomic_fetch_add(&c->pool_done, 1); } return 0; }
static void sc3_main_hvx_exit(struct sc3_ctx *c) {}
#include "engine_hc.h"
static uint64_t dstk[1024] __attribute__((aligned(128))); static volatile int dstop;
static void dma_thread(void*u){ uint32_t at[8]={0}; while(!dstop) for(int i=0;i<8;i++){ dma_ring*r=R[i]; while(*(volatile uint32_t*)&r->push_idx!=at[i]){ volatile dma_descriptor_2d*d=&r->desc[at[i]]; asm volatile("":::"memory"); unsigned rows=d->nrows_lo|((unsigned)d->nrows_hi<<8),n=d->row_size; const uint8_t*sp=(const uint8_t*)d->src; uint8_t*dp=(uint8_t*)d->dst;
   for(unsigned k=0;k<rows;k++,sp+=d->src_stride,dp+=d->dst_stride){ uint64_t*q=(uint64_t*)dp; const uint64_t*z=(const uint64_t*)sp; for(unsigned e=0;e<n/8;e++) q[e]=z[e]; }
   asm volatile("":::"memory"); d->done=1; at[i]=(at[i]+1)&r->idx_mask; } } thread_stop(); }
static uint32_t s = 2654435769u; static uint32_t rn(void){ s^=s<<13; s^=s>>17; s^=s<<5; return s; } static float rf(void){ return ((rn()>>8)/16777216.f-.5f)*2; }
#define DOWN_BYTES (9u * 256u * 1152u)
static uint8_t vt[8 * SC3_HC_VTCM_T] A, rm[8][16384] A, w[32768 + DOWN_BYTES + SC3_HC_UP8_BYTES] A, sb[1 << 19] A, q80[260 * 256 * 34];
static float res[2][8192] A, x[2][2048] A, inj[2][32] A; static uint8_t ws[2][SC3_HC_WS_BYTES] A;
static float ox[2][2048] A, oinj[2][4]; static uint8_t ows[2][SC3_HC_WS_BYTES] A;
static struct sc3_header hd A; static struct sc3_ctx ctx;
static int fails;
#define CK(c, ...) do { if (!(c)) { fails++; printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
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
  for (int n = 0; n < 2; n++) for (int i = 0; i < 8192; i++) res[n][i] = 4.f * rf() * (1 + n);
  const float *pr[2] = { res[0], res[1] }; float *px[2] = { x[0], x[1] }, *pi[2] = { inj[0], inj[1] }; uint8_t *pw[2] = { ws[0], ws[1] };
  uint64_t t1 = 0, t2 = 0, t0;
  for (int n = 0; n < 2; n++) { /* one at a time, in the engine's own workspace at SC3_HC_WS_OFF */
    memset(sb, 0, sizeof sb); t0 = hexagon_sim_read_pcycles();
    int rc = sc3_hc_mix(c, &hs, res[n], ox[n]); t1 += hexagon_sim_read_pcycles() - t0; CK(rc == 0, "one-token rc %d", rc); RINGS("one token");
    memcpy(oinj[n], sb + SC3_HC_INJ_OFF(&hd), 16); memcpy(ows[n], sb + SC3_HC_WS_OFF(&hd), SC3_HC_WS_BYTES);
    for (int i = 0; i < 2048; i++) if (!(fabsf(ox[n][i]) < 1e30f)) { CK(0, "one-token x[%d] not finite", i); break; }
    int nz = 0; for (int i = 0; i < 2048; i++) nz += ox[n][i] != 0; CK(nz > 1900, "one-token x mostly zero (%d)", nz); }
  CK(memcmp(ox[0], ox[1], 8192), "the two tokens have the same result");
  if (part != 3) for (int go = 0; go < 2; go++) { /* second time: swapped, so each job sees the other token */
    const float *qr[2] = { res[go], res[1 - go] }; memset(ws, 0xA5, sizeof ws); memset(x, 0xA5, sizeof x); memset(inj, 0xA5, sizeof inj);
    t0 = hexagon_sim_read_pcycles(); int rc = sc3_hc_mix_pair(c, &hs, qr, px, pi, pw); if (!go) t2 = hexagon_sim_read_pcycles() - t0; CK(rc == 0, "pair rc %d", rc); RINGS("pair");
    for (int n = 0; n < 2; n++) { const int of = go ? 1 - n : n;
      CK(!memcmp(x[n], ox[of], 8192), "order %d job %d: x differs", go, n); CK(!memcmp(inj[n], oinj[of], 16), "order %d job %d: inj differs", go, n);
      CK(!memcmp(ws[n], ows[of], 1024), "order %d job %d: lo differs", go, n);
      for (int t = 0; t < 8; t++) CK(!memcmp(ws[n] + 1024 + t * 1152, ows[of] + 1024 + t * 1152, G * 128), "order %d job %d: part of thread %d differs", go, n, t);
      CK(!memcmp(ws[n] + 10240, ows[of] + 10240, 65536), "order %d job %d: u or gated differs", go, n); } }
  else { /* a bad value in either token is refused; the next pass is right again */
    for (int n = 0; n < 2; n++) { const float was = res[n][2048 * 3 + 77]; res[n][2048 * 3 + 77] = NAN; int rc = sc3_hc_mix_pair(c, &hs, pr, px, pi, pw); CK(rc == -55, "NaN in token %d gave %d", n, rc); RINGS("refusal"); res[n][2048 * 3 + 77] = was; }
    CK(!sc3_hc_mix_pair(c, &hs, pr, px, pi, pw), "good pass after refusals"); CK(!memcmp(x[0], ox[0], 8192) && !memcmp(x[1], ox[1], 8192), "good pass after refusals differs"); printf("refusals done\n"); }
  if (part != 3) printf("packets: two one-token mixes %llu, one pair %llu (all threads in turn)\n", (unsigned long long)t1 / 3, (unsigned long long)t2 / 3);
  dstop = 1; printf("%s part=%d fails=%d\n", fails ? "FAIL" : "PASS", part, fails); return fails != 0; }
