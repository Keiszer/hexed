/* The engine's full attention for one token on real packed layers, the ordinary path beside the single hand-off (SC3_QWEN4_FA_EARLY), both with the
 * library's own kernels. Tokens at positions FROM..: good, refused (NaN input, before anything is cached), good, refused by the decode (a cached score is not finite,
 * after the row is cached), good. Output, both caches and return codes must be equal and every queue empty. The ordinary path is what the engine takes when DSP memory is short.
 * With SC3_QWEN4_QSA_ATTN (run.sh SPARSE=1) the attention reads the indexer's rows, positions are past 2,051, and the tokens are: good, NaN, good with a list that
 * leaves out the newest row, refused by a spoiled row in the list, good with a spoiled row outside it, refused because the list is stale (nothing cached), good.
 * With SC3_QWEN4_AHEAD (run.sh AHEAD=1) the single hand-off finds the query matrix's first strips queued, as the indexer's threads leave them,
 * and stands beside the single hand-off without them: with SC3_QWEN4_MOE_LEAN the ordinary path rounds the key and value matrices differently. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.h"
#include "sc3_session_layout.h"
#include "sc3_qwen4_fa.h"
#include "sc3_kv_rows.h"
/* KIND (SC3_KV_TYPES): the second way's cache in 5 or 4 bits, the first way's holds the same rows in 8 bits, those of the tokens as well: then all results must be equal as they are without it. Needs AHEAD, ROWS */
#ifndef KIND
#define KIND 0u
#endif
#ifndef ORD /* 1: the second way is the ordinary path as well, only its cache differs; without AHEAD */
#define ORD 0
#endif
static uint32_t kind_of(int m) { return m ? SC3_KV_V(KIND) : SC3_KV_K(KIND); }
static int early; static void test_append(const float *k, const float *v, uint8_t *kc, uint8_t *vc, uint32_t pos, uint32_t cap, uint32_t kv, uint32_t types);
#define sc3_fa_kv_append test_append
#ifdef SC3_QWEN4_QSA_ATTN
#include "sc3_qwen4_qsa_attn.h"
#define SC3_FA_DECODE(q, g, k, v, n, s, sc, pg, go, ti, nth) (c->fa_kv ? sc3_fa_kv_decode_worker(q, g, k, v, n, s, sc, pg, go, c->fa_sel, c->fa_kv, ti) : sc3_fa_opt_decode_worker(q, g, k, v, n, s, sc, pg, go, c->fa_sel, ti, nth))
#define SC3_QSA_ATTN_LAYERS 16u
#else
#define SC3_FA_DECODE(q, g, k, v, n, s, sc, pg, go, ti, nth) (c->fa_kv ? sc3_fa_kv_decode_worker(q, g, k, v, n, s, sc, pg, go, NULL, c->fa_kv, ti) : sc3_fa_opt_decode_worker(q, g, k, v, n, s, sc, pg, go, ti, nth))
#endif
#undef SC3_S_PTR
#define SC3_S_PTR(c, off) ((c)->s_base + (off))
#undef SC3_P3_NWORKERS
#define SC3_P3_NWORKERS 7u
#define SC3_N_W(c) 2u
#define SC3_S_OK(c, Sva, p) (!((const uint8_t *)(p) < (Sva) || (const uint8_t *)(p) > (Sva) + (c)->s_size))
#define SC3_S_OFF(c, Sva, p) ((uint64_t)((const uint8_t *)(p) - (Sva)))
#define SC3_W_PTR64(c, d) ((uint64_t)(uintptr_t)sc3_w_ptr(c, d))
#define SC3_QK_MODE(m) (sc3_qk_tile_bytes(m) != 0u && (m) != 701u && (m) != 702u)
#define SC3_GDN_EARLY_VTCM 0x800000u
#define A __attribute__((aligned(4096)))
#ifdef SC3_QWEN4_AHEAD
#define ONE_WAY 1
#else
#define ONE_WAY 0
#endif
#ifdef SC3_QWEN4_FA_ROWS
#define ROWS 1
#else
#define ROWS 0
#endif
#ifdef SC3_QWEN4_FA_TILES
#define TILES 1
#include "sc3_qwen4_fa_tiles.h"
#include <hexagon_protos.h>
static void at_step(int t); /* the stand-ins take far longer than the matrix unit: no transfer gains from that */
static int hmx_held; static int HAP_compute_res_hmx_lock(uint32_t x) { return hmx_held++ ? -1 : 0; } static int HAP_compute_res_hmx_unlock(uint32_t x) { return --hmx_held; }
/* the matrix unit in single precision, a result rounded to a half; w: a tile's inputs in pairs of rows */
static float half(uint16_t h) { __fp16 f; memcpy(&f, &h, 2); return (float)f; }
static float vsum_(HVX_Vector a) { float f[32] __attribute__((aligned(128))), s = 0; *(HVX_Vector *)f = a; for (int i = 0; i < 32; i++) s += f[i]; return s; }
static HVX_Vector splat(float f) { int32_t i; memcpy(&i, &f, 4); return Q6_V_vsplat_R(i); }
static HVX_Vector mla(HVX_Vector s, HVX_Vector a, HVX_Vector b) { return Q6_Vsf_vadd_VsfVsf(s, Q6_Vsf_vmpy_VsfVsf(a, b)); }
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { static float q[8][256] __attribute__((aligned(128))); const float e = half(*(const uint16_t *)scl); if (!hmx_held) *(volatile int *)0 = 0; at_step(-1);
  for (int c = 0; c < 8; c++) for (int k = 0; k < 256; k++) q[c][k] = half(((const uint16_t *)(w + k / 32 * 2048 + k % 32 / 2 * 128))[2 * c + (k & 1)]);
  for (uint32_t m = 0; m < mt; m++) for (int r = 0; r < 16; r++) { HVX_VectorPair p[8]; for (int k = 0; k < 8; k++) p[k] = Q6_Wsf_vcvt_Vhf(((const HVX_Vector *)(act + (m * 8 + k) * 2048))[r]);
    for (int c = 0; c < 8; c++) { HVX_Vector a = Q6_V_vzero(), b = a; for (int k = 0; k < 8; k++) { const HVX_Vector v = ((const HVX_Vector *)q[c])[k]; a = mla(a, Q6_V_lo_W(p[k]), v); b = mla(b, Q6_V_hi_W(p[k]), v); }
      __fp16 *o = (__fp16 *)(out + m * 2048 + r * 128) + 2 * c; o[0] = (__fp16)(vsum_(a) * e); o[1] = (__fp16)(vsum_(b) * e); } }  at_step(7); }
void sc3_fat_soft_sums(uint8_t *o, const uint8_t *const *w, const uint8_t *const *v, const uint8_t *scl, uint32_t nb) { const float e = half(*(const uint16_t *)scl); if (!hmx_held) *(volatile int *)0 = 0; at_step(-1);
  for (int d = 0; d < 8; d++) for (int q = 0; q < 8; q++) { HVX_Vector s = Q6_V_vzero(); for (uint32_t b = 0; b < nb; b++) { const uint16_t *a = (const uint16_t *)(w[b] + q / 2 * 128) + (q & 1); for (int k = 0; k < 16; k++) { const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(((const HVX_Vector *)(v[b] + d * 2048))[k]); s = mla(mla(s, Q6_V_lo_W(p), splat(half(a[4 * k]))), Q6_V_hi_W(p), splat(half(a[4 * k + 2]))); } }
    float f[32] __attribute__((aligned(128))); *(HVX_Vector *)f = s; for (int c = 0; c < 32; c++) ((__fp16 *)(o + d * 2048 + q / 2 * 128))[2 * c + (q & 1)] = (__fp16)(f[c] * e); }  at_step(7); }
#define SIDE (4u * SC3_FAT_TAB)
#else
#define TILES 0
#define SIDE 2359296u
#endif
#ifndef DBG
#define DBG 0
#endif
unsigned long long qurt_timer_timetick_to_us(unsigned long long t){ return 0; }
unsigned long long qurt_timer_get_ticks(void){ return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m){return 0;} int qurt_hvx_unlock(void){return 0;}
static int flushed(uintptr_t a, uint32_t n);
/* the rows side by side (SC3_FAK_BYTES), and what of them is in memory */
static uint8_t side[SIDE] __attribute__((aligned(4096))), side_mem[SIDE] __attribute__((aligned(4096))), small[2][32768] __attribute__((aligned(128))); static int nsmall, cleaned, fromside, toside, swapped;
static void *test_alloc(size_t a, size_t n) { return n == sizeof side ? (void *)side : nsmall < 2 && n <= sizeof small[0] ? (void *)small[nsmall++] : NULL; }
static void side_clean(const uint8_t *p) { const size_t at = (size_t)(p - side) & ~(size_t)63; if (at < sizeof side) { for (int i = 0; i < 16; i++) ((uint32_t *)(side_mem + at))[i] = ((uint32_t *)(side + at))[i]; cleaned++; } }
#define memalign(a, n) test_alloc(a, n)
#define SC3_FAK_CLEAN(p) side_clean(p)
int qurt_mem_cache_clean(qurt_addr_t a,qurt_size_t s,qurt_mem_cache_op_t o,qurt_mem_cache_type_t t){return flushed(a, s);}
struct sc3_p3_job { uint32_t job_kind; };
#ifdef SC3_QWEN4_AHEAD
#include "sc3_qwen4_hc.h"
#include "sc3_qwen4_indexer_hvx.h"
#include "ahead_struct.h"
#define SC3_GDN_EARLY_STATE 0x600000u
#define SC3_GDN_LATE_IN 0x300000u
#define SC3_MOEO_SH 0x513000u
#endif
struct sc3_ctx { struct sc3_header *hdr; struct sc3_p3_job p3_job; dma_ring *ring; uint32_t nth, last_act_mode, pool_created; uint8_t *vtcm_base, *s_base, *w_base, *arena_base[8]; uint64_t vtcm_size, s_size, arena_size[8];
  atomic_uint qk_ready; atomic_int qk_err, pool_done, pool_bad, pool_gen;
  const float *fa_qgate, *fa_k_in, *fa_q_norm, *fa_k_norm, *fa_cos, *fa_sin, *fa_q_normed; const uint8_t *fa_k_cache, *fa_v_cache; uint32_t fa_kv; float *fa_q_out, *fa_k_out, *fa_pregate, *fa_gated; uint32_t fa_n_vis, fa_seq_max;
  const float *fa_v_in; uint8_t *fa_k_dst, *fa_v_dst; uint32_t fa_pos; float fa_eps, fa_scale; const uint32_t *fa_sel; uint32_t qsa_sel_at[16];
  struct sc3_qk_job fa_job[4];
#define SC3_FAE_LOADS 9u
  struct sc3_fa_loads { const uint32_t *sel; size_t head; uint32_t kv, b0, n, pushed, done, slots, copied, seq[SC3_FAE_LOADS]; const uint8_t *at[SC3_FAE_LOADS][2][8]; }; uint32_t fa_mem, fak_none, qsa_plain[16];
  struct sc3_fa_keep { uint32_t group[512] __attribute__((aligned(128))), sel[2048 + 32]; uint8_t fresh[512]; uint32_t *place, pools, next, news; uint8_t *rows; } *fa_keep[16], *fa_kept;
#ifdef SC3_QWEN4_FA_TILES
  uint32_t vtcm_rctx;
#include "fat_struct.h"
#endif
  struct sc3_fa_early { struct sc3_qk_fifo f; struct sc3_qk_run m[4], p[2]; struct sc3_fa_loads rows; uint8_t apart[128]; } fa_early[8];
#ifdef SC3_QWEN4_AHEAD
  struct sc3_ahead ahead; struct sc3_qk_job qk_job; struct sc3_gdn_late { struct sc3_qk_fifo f; struct sc3_qk_run p; } gdn_late[8];
#endif
};
static uint8_t *sc3_w_ptr(const struct sc3_ctx *c, const struct sc3_desc *d) { return c->arena_base[d->arena_id] + d->blob_off; }
asm(".section .data\n.balign 4096\n.globl blob\nblob:\n.incbin \"" CASE "\"\n.previous\n"); extern uint8_t blob[]; /* 4,096 bytes with the four formats and sizes, then the matrices */
#ifdef SC3_QWEN4_QSA_ATTN
#define CAP 2560u
#else
#define CAP 64u
#endif
#define KV (2u * CAP * 288u)
static dma_ring *R[8]; static uint8_t vt[8 << 20] A, rm[8][16384] A, sb[1 << 20] A, w0[65536] A; static struct { uint8_t k[KV], v[KV]; } st[3] A; /* 2: both paths' caches before the token */ static struct { uint8_t k[KV], v[KV]; } mem A; static int moved; /* what of st[1] is in memory; rows moved by transfer */
static int flushed(uintptr_t a, uint32_t n) { const uintptr_t b = (uintptr_t)&st[1]; if (a >= b && a + n <= b + sizeof st[1]) memcpy((uint8_t *)&mem + (a - b), (void *)a, n); return 0; }
 static float rope[CAP * 64] A; static struct { struct sc3_qsa_state st; uint32_t sel[SC3_QSA_MAX_SEL + 1]; } ix A; static float x[2048] A; static struct sc3_header hd A; static struct sc3_ctx ctx;
static uint32_t s = 2654435769u; static uint32_t rn(void){ s^=s<<13; s^=s>>17; s^=s<<5; return s; } static float rf(void){ return ((rn()>>8)/16777216.f-.5f)*2; }
static int fails, tok, nearly, seen; static unsigned nstrips; static unsigned long long HAP_perf_get_qtimer_count(void){ return 0; }
static void busy(const char *w) { for (int i = 0; i < 8; i++) if (R[i]->push_idx != R[i]->pop_idx) { fails++; printf("FAIL token %d early %d: ring %d not empty %s\n", tok, early, i, w); while (R[i]->push_idx != R[i]->pop_idx) gg_pop_timeout(R[i], 1); } }
/* The big multiplications of the ordinary path, thread after thread. */
static int sess_gemv(struct sc3_ctx *c, uint32_t d, const float *xi, void *u, float *o, uint32_t *b, int e, int f) {
  const struct sc3_desc *q = &c->hdr->desc[d]; struct sc3_qk_job j = { .vtcm = c->vtcm_base, .w = SC3_W_PTR64(c, q), .x = xi, .out = o, .mode = q->mode, .R = q->R, .K = q->K }; int rc = 0, ok[8];
  busy("before a multiplication"); for (int t = 0; t < 8; t++) { ok[t] = sc3_qk_start(&j, R[t], t); if (ok[t]) rc = ok[t]; }
  for (int t = 0; t < 8; t++) if (rc) { if (!ok[t]) sc3_qk_cancel(&j, R[t]); } else if ((f = sc3_qk_finish(&j, R[t], t))) return f;
  return rc; }
/* The ordinary path's own hand-offs: the workers' turns run when the caller enters. */
static int sc3_main_hvx_enter(struct sc3_ctx *c) { const int g = atomic_load(&c->pool_gen); if (g == seen) return 0; seen = g;
  for (int t = 6; t >= 0; t--) { int rc = 0; if (c->p3_job.job_kind == 21u) { sc3_fa_qk_norm_rope_worker(c->fa_qgate, c->fa_k_in, c->fa_q_norm, c->fa_k_norm, c->fa_cos, c->fa_sin, c->fa_eps, c->fa_q_out, c->fa_k_out, t, 8);
      if (t < 2) sc3_fa_kv_append(c->fa_k_out, c->fa_v_in, c->fa_k_dst, c->fa_v_dst, c->fa_pos, c->fa_seq_max, t, c->fa_kv); }
    else rc = SC3_FA_DECODE(c->fa_q_normed, c->fa_qgate, c->fa_k_cache, c->fa_v_cache, c->fa_n_vis, c->fa_seq_max, c->fa_scale, c->fa_pregate, c->fa_gated, t, 8);
    if (rc) atomic_store(&c->pool_bad, rc); atomic_fetch_add(&c->pool_done, 1); } return 0; }
static void sc3_main_hvx_exit(struct sc3_ctx *c) {}
static int sc3_gdn_opt_phase(struct sc3_ctx *c, uint32_t kind);
#ifdef SC3_QWEN4_AHEAD
#include "sc3_ahead.inc"
#endif
#include "engine_fa.h"
#ifdef SC3_QWEN4_FA_TILES
/* With the rows as tiles: which thread is in a step, since when. A transfer is carried out only when its thread has been in a step for 60,000 cycles, that is when it waits (but on
 * every third token at once); then all that this queue holds are, on odd tokens the last one first. In part 3 the threads take their steps in a random order. */
static volatile int lazy, cur_t; static volatile unsigned long long cur_from; static uint32_t mix = 0x1234567u;
static void at_step(int t) { cur_t = -1; cur_from = hexagon_sim_read_pcycles(); asm volatile("" ::: "memory"); cur_t = t; }
static int held(int i) { return lazy && !(cur_t == i && hexagon_sim_read_pcycles() - cur_from > 60000ull); }
static void vset(void *p, uint32_t b, uint32_t n);
static int tiles_phase(struct sc3_ctx *c) { int rc = 0, e; lazy = tok % 3 != 2;
  for (uint32_t p = 0; p < SC3_FAE_PARTS; p++) {
    if (p == 5u) vset(vt + SC3_AHEAD_MIX_AT, 0x35, 0x800000u - SC3_AHEAD_MIX_AT); /* the next mix's first chunks */
    if (p != 3u) { for (int i = 0; i < 8 && rc != -99; i++) { const int t = p & 1u ? i : 7 - i; at_step(t); if ((e = sc3_fa_early_part(c, p, R[t], t))) rc = e; } }
    else { int left = 8, idle = 0; uint8_t end[8] = { 0 }; for (int t = 0; t < 8; t++) { at_step(t); if ((e = sc3_fat_begin(c, t))) rc = e; }
      while (left && !rc) { mix ^= mix << 13; mix ^= mix >> 17; mix ^= mix << 5; const int t = mix >> 8 & 7; if (end[t]) continue; at_step(t); e = sc3_fat_step(c, t); if (e == 1) { end[t] = 1; left--; } else if (e < 0) rc = e; idle = e ? 0 : idle + 1; if (idle > 1000) { printf("FAIL the threads wait for each other\n"); fails++; rc = -38; } }
      for (int t = 0; t < 8; t++) sc3_fat_end(c, t); }
    if (rc) { printf("part %u: rc %d\n", (unsigned)p, rc); break; } }
  cur_t = -1; lazy = 0; return rc; }
#else
#define held(i) 0
#endif
/* Part after part, the threads one after another, forwards and backwards in turn. */
static int sc3_gdn_opt_phase(struct sc3_ctx *c, uint32_t kind) { int rc = 0, e; nearly++;
  if (kind == 45u || kind == 43u) { for (int t = 0; t < 8; t++) while (R[t]->push_idx != R[t]->pop_idx) if (gg_pop_timeout(R[t], 1) <= 0) return -41; return 0; }
#ifdef SC3_QWEN4_FA_TILES
  if (c->fat) return tiles_phase(c);
#endif
  for (uint32_t p = 0; p < SC3_FAE_PARTS; p++) { if (DBG) for (int t = 0; t < 8; t++) printf("part %u ring %d holds %u (%u %u mask %u)\n", (unsigned)p, t, (unsigned)((R[t]->push_idx - R[t]->pop_idx) & R[t]->idx_mask), (unsigned)R[t]->push_idx, (unsigned)R[t]->pop_idx, (unsigned)R[t]->idx_mask); for (int i = 0; i < 8; i++) { const int t = p & 1u ? i : 7 - i; if ((e = sc3_fa_early_part(c, p, R[t], t))) { if (!rc) { const struct sc3_qk_run *m = c->fa_early[t].m; printf("part %u thread %d: rc %d; runs (n pushed done):", (unsigned)p, t, e); for (int k = 0; k < 6; k++) printf(" %u %u %u,", (unsigned)m[k].n, (unsigned)m[k].pushed, (unsigned)m[k].done); printf(" queue in %u out %u, held %u\n", (unsigned)c->fa_early[t].f.in, (unsigned)c->fa_early[t].f.out, (unsigned)((R[t]->push_idx - R[t]->pop_idx) & R[t]->idx_mask)); } rc = e; } } if (rc) return rc; }
  return rc; }
static uint64_t dstk[1024] __attribute__((aligned(128))); static volatile int dstop;
static void vset(void *p, uint32_t b, uint32_t n) { HVX_Vector *v = p, x = Q6_Vb_vsplat_R(b); for (uint32_t i = 0; i < n / 128u; i++) v[i] = x; }
/* One transfer. What lies in the cached rows or the rows side by side is read from and written to memory, not the cache's view of it. */
static void transfer(volatile dma_descriptor_2d *d) { unsigned rows=d->nrows_lo|((unsigned)d->nrows_hi<<8),n=d->row_size; const uint8_t*sp=(const uint8_t*)d->src; uint8_t*dp=(uint8_t*)d->dst;
   if(sp>=(uint8_t*)&st[1]&&sp<(uint8_t*)&st[2]){ sp=(const uint8_t*)&mem+(sp-(const uint8_t*)&st[1]); moved+=(int)(rows*n/288u); } else if(sp>=(uint8_t*)&st[0]&&sp<(uint8_t*)&st[1]) moved=-1000000; else if(sp>=side&&sp<side+sizeof side){ sp=side_mem+(sp-side); fromside++; }
   if(dp>=side&&dp<side+sizeof side){ dp=side_mem+(dp-side); toside+=(int)rows; }
   for(unsigned k=0;k<rows;k++,sp+=d->src_stride,dp+=d->dst_stride){ HVX_UVector*q=(HVX_UVector*)dp; const HVX_UVector*z=(const HVX_UVector*)sp; for(unsigned e=0;e<n/128;e++) q[e]=z[e]; if(n%128) memcpy(dp+n/128*128,sp+n/128*128,n%128); }
   asm volatile("":::"memory"); d->done=1; }
/* Transfers of one queue have no order (order=0): of two that wait the second goes first, except on even tokens. */
static void dma_thread(void*u){ uint32_t at[8]={0}; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; while(!dstop) for(int i=0;i<8;i++){ dma_ring*r=R[i]; uint32_t p; while((p=*(volatile uint32_t*)&r->push_idx)!=at[i]){ asm volatile("":::"memory"); if(held(i)) break;
#ifdef SC3_QWEN4_FA_TILES
   if(lazy&&(tok&1)){ for(uint32_t q=p;q!=at[i];){ q=(q-1)&r->idx_mask; transfer(&r->desc[q]); swapped++; } at[i]=p; continue; }
#endif
   if((tok&1)&&((p-at[i])&r->idx_mask)>=2u){ transfer(&r->desc[(at[i]+1)&r->idx_mask]); swapped++; transfer(&r->desc[at[i]]); at[i]=(at[i]+2)&r->idx_mask; } else { transfer(&r->desc[at[i]]); at[i]=(at[i]+1)&r->idx_mask; } } } thread_stop(); }
static int veq(const void *a, const void *b, uint32_t n) { const HVX_Vector *p = a, *q = b; HVX_Vector d = Q6_V_vzero(); for (uint32_t i = 0; i < n / 128u; i++) d = Q6_V_vor_VV(d, Q6_V_vxor_VV(p[i], q[i]));
  uint32_t w[32] __attribute__((aligned(128))), o = 0; *(HVX_Vector *)w = d; for (int i = 0; i < 32; i++) o |= w[i]; return o == 0; }
static void vcp(void *a, const void *b, uint32_t n) { HVX_Vector *p = a; const HVX_Vector *q = b; for (uint32_t i = 0; i < n / 128u; i++) p[i] = q[i]; }
static float first[2048] A, before[4096] A; /* the ordinary way's result, and its input for the output matrix */ static int news;
#ifdef DUMP
/* What halves.py needs to compute a token's sums with every rounding of the tiles: queries, scale, places, the visible rows of both heads, and the sums of both ways. */
static void dump(const struct sc3_ctx *c, const struct sc3_fa_tiles *K, uint32_t n) { char name[300]; snprintf(name, sizeof name, "%s%d.bin", DUMP, tok); FILE *f = fopen(name, "wb"); if (!f) { printf("FAIL no file %s\n", name); return; }
  const uint32_t h[4] = { n, K->m, K->open, K->last }; fwrite(h, 4, 4, f); fwrite(&c->fa_scale, 4, 1, f); fwrite(K->group, 4, 512, f); fwrite(c->fa_q_normed, 4, 4096, f); fwrite(c->fa_pregate, 4, 4096, f); fwrite(before, 4, 4096, f); fwrite(c->fa_gated, 4, 4096, f);
  for (int m = 0; m < 4; m++) for (uint32_t s = 0; s < K->m + (K->open != 0u); s++) fwrite((m & 2 ? st[0].v : st[0].k) + (m & 1) * (KV / 2u) + (size_t)(s < K->m ? K->group[s] : K->last) * 1152u, 1, 1152, f);
  fclose(f); }
#endif
/* the rows of st[1] (or mem) in 8 bits, and one row or scale there */
static uint8_t *plane_of(void *s, int m, int h) { return (uint8_t *)s + (m ? KV : 0u) + h * (size_t)sc3_kv_plane(kind_of(m), CAP); }
static struct { uint8_t k[KV], v[KV]; } wide_ A; static void widen(void *s) { for (int m = 0; m < 2; m++) for (int h = 0; h < 2; h++) sc3_kv_full(kind_of(m), plane_of(s, m, h), (uint8_t *)&wide_ + (m ? KV : 0u) + h * (KV / 2u), CAP / 4u); }
static void put_row(void *s, int m, int h, uint32_t row, const float *x) { const uint32_t t = kind_of(m); if (t) sc3_kv_store(t, x, plane_of(s, m, h), row); else sc3_fa_opt_row(x, plane_of(s, m, h) + row * 288u); }
static float scale_of(void *s, uint32_t row, const float *set) { const uint32_t t = SC3_KV_K(KIND); uint8_t *g = plane_of(s, 0, 0) + (row / 4u) * sc3_kv_group(t); float f; if (!t) { float *q = (float *)(g + row % 4u * 288u + 256u) + 2; f = *q; if (set) *q = *set; return f; } __fp16 *q = (__fp16 *)(g + sc3_kv_group(t) - 64u + row % 4u * 16u) + 2; f = *q; if (set) *q = (__fp16)*set; return f; } /* number 2 of the first key head */
#undef sc3_fa_kv_append
void sc3_fa_kv_append(const float *k, const float *v, uint8_t *kc, uint8_t *vc, uint32_t pos, uint32_t cap, uint32_t kv, uint32_t types);
static void test_append(const float *k, const float *v, uint8_t *kc, uint8_t *vc, uint32_t pos, uint32_t cap, uint32_t kv, uint32_t types) {
  if (!KIND || early) { sc3_fa_kv_append(k, v, kc, vc, pos, cap, kv, types); return; }
  for (int m = 0; m < 2; m++) { static uint8_t g[2][SC3_KV_FULL + 128] A, w[2][SC3_KV_FULL] A; const float *x = (m ? v : k) + kv * 256u; uint8_t *to = (m ? vc : kc) + kv * (KV / 2u) + pos * 288u; const uint32_t t = kind_of(m); if (!t) { sc3_fa_opt_row(x, to); continue; }
    memset(g[kv], 0, sizeof g[kv]); sc3_kv_store(t, x, g[kv], pos % 4u); sc3_kv_full(t, g[kv], w[kv], 1u); memcpy(to, w[kv] + pos % 4u * 288u, 288); } }
enum { GOOD, NANX, OLD, SPOILED, OUTSIDE, STALE };
/* The indexer's list for pos: 512 whole pools of 4 rows, then the newest rows of the unfinished pool. OLD: without the newest row's pool. */
static uint32_t pick(uint32_t pos, int kind) { const uint32_t vis = pos + 1u, tail = vis % 4u, pools = vis / 4u, skip = kind == OLD && !tail; uint32_t left = 512u, n = 0; ix.st = (struct sc3_qsa_state){ .magic = SC3_QSA_STATE_MAGIC, .version = 1, .valid = vis, .pools = pools };
  for (uint32_t p = 0; p < pools - skip && left; p++) if (rn() % (pools - skip - p) < left) { for (int i = 0; i < 4; i++) ix.sel[n++] = p * 4u + i; left--; }
  if (kind != OLD) for (uint32_t i = 0; i < tail; i++) ix.sel[n++] = pools * 4u + i; ix.st.sel_count = n; return n; }
static uint64_t fnv(const void *p, uint32_t n) { const uint64_t *q = p; uint64_t h = 14695981039346656037ull; for (uint32_t i = 0; i < n / 8; i++) h = (h ^ q[i]) * 1099511628211ull; return h; }
#define SAY(...) do { printf(__VA_ARGS__); fflush(stdout); } while (0)
int main(void) {
  SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; vset(side, 0x7E, sizeof side); vset(side_mem, 0x7E, sizeof side_mem); /* as fresh memory may be: not numbers */ for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); thread_create(dma_thread, dstk + 1020, 1, 0);
  const uint32_t *h4 = (const uint32_t *)blob; uint8_t *big = blob + 4096; static const uint32_t rr[4] = { 8192, 512, 512, 2048 }, kk[4] = { 2048, 2048, 2048, 4096 };
  struct sc3_ctx *c = &ctx; c->hdr = &hd; c->ring = R[7]; c->nth = 8; c->pool_created = 7; c->vtcm_base = vt; c->s_base = sb; c->s_size = sizeof sb; c->w_base = w0; c->arena_base[0] = big; c->arena_base[1] = w0; c->arena_size[1] = sizeof w0;
  uint32_t off = 0; for (int i = 0; i < 4; i++) { hd.desc[i] = (struct sc3_desc){ .mode = h4[i], .R = rr[i], .K = kk[i], .blob_off = off, .arena_id = 0 }; off += h4[4 + i]; } c->arena_size[0] = off; hd.kv_k_off = 65536;
  float *nm = (float *)(w0 + 8192); for (int i = 0; i < 1024; i++) nm[i] = 1 + .3f * rf(); const float eps = 1e-6f, scale = .0625f;
  for (uint32_t p = FROM; p < FROM + 8u; p++) for (int i = 0; i < 32; i++) { const float a = p / powf(10000.f, i / 32.f); rope[p * 64 + i] = cosf(a); rope[p * 64 + 32 + i] = sinf(a); }
  struct sc3_fa_layer *fl = (struct sc3_fa_layer *)(w0 + 1024);
  *fl = (struct sc3_fa_layer){ .wq_desc = 0, .wk_desc = 1, .wv_desc = 2, .wo_desc = 3, .q_norm_off = 8192, .k_norm_off = 9216, .kv_arena = 2, .k_cache_off = 0, .v_cache_off = KV, .rope_arena = 4, .rope_tab_off = 0, .rope_max_pos = CAP, .kv_seq_max = CAP }; memcpy(&fl->eps_bits, &eps, 4); memcpy(&fl->scale_bits, &scale, 4);
  for (uint32_t i = 0; i < 2 * KV; i += 288) { uint8_t *r = (uint8_t *)&st[0] + i; for (int e = 0; e < 64; e++) ((uint32_t *)r)[e] = rn() & 0xFEFEFEFEu; for (int e = 0; e < 8; e++) ((float *)r)[64 + e] = .01f * (1 + rf() * .5f); }
  if (KIND) { static float r[256] A; for (int m = 0; m < 2; m++) for (int h = 0; h < 2; h++) for (uint32_t p = 0; p < CAP; p++) { for (int i = 0; i < 256; i++) r[i] = 1.2f * rf(); put_row(&st[1], m, h, p, r); } widen(&st[1]); vcp(&st[0], &wide_, sizeof wide_); vcp(&mem, &st[1], sizeof mem);
    for (int m = 0; m < 2; m++) for (int h = 0; h < 2; h++) { const uint32_t g = sc3_kv_group(kind_of(m)); for (uint32_t i = (FROM & ~31u) / 4u; i < CAP / 4u; i++) memset(plane_of(&mem, m, h) + i * g, 0x3E, g); } vcp(&st[2], &st[0], sizeof st[0]); } else {
  vcp(&st[1], &st[0], sizeof st[0]); vcp(&st[2], &st[0], sizeof st[0]); vcp(&mem, &st[0], sizeof st[0]);
  for (uint32_t i = FROM & ~31u; i < CAP; i++) { memset(mem.k + i * 288u, 0x3E, 288); memset(mem.v + i * 288u, 0x3E, 288); } } /* the newest rows are only in the cache */
  c->arena_size[2] = sizeof st[0]; c->arena_base[3] = (uint8_t *)&ix; c->arena_base[4] = (uint8_t *)rope;
#ifdef SC3_QWEN4_QSA_ATTN
#ifdef KEEP
  static const int kind[9] = { GOOD, GOOD, GOOD, GOOD, GOOD, SPOILED, GOOD, NANX, GOOD }; /* old and new groups together: tokens 1, 3, 4 */
#else
  static const int kind[7] = { GOOD, NANX, OLD, SPOILED, OUTSIDE, STALE, GOOD };
#endif
  struct sc3_qsa_layer *ql = (struct sc3_qsa_layer *)(w0 + 2048); *ql = (struct sc3_qsa_layer){ .cache_arena = 3, .state_off = 0, .sel_off = (uint32_t)((uint8_t *)ix.sel - (uint8_t *)&ix), .capacity = CAP }; hd.fa_tab_off = 1024; hd.qsa_tab_off = 2048; hd.ma_flags = SC3_MA_FLAG_FA | SC3_MA_FLAG_QSA;
#else
  static const int kind[7] = { GOOD, NANX, GOOD, SPOILED, GOOD, GOOD, GOOD };
#endif
  static const int want[6] = { 0, -55, 0, -55, 0, -65 }; /* by kind */ uint32_t pos = FROM;
  for (tok = FIRST; tok < FIRST + TOKS; tok++) { const int kd = kind[tok]; uint64_t o[2]; int rc[2]; for (int i = 0; i < 2048; i++) x[i] = 1.5f * rf(); if (kd == NANX) x[1717] = NAN;
    uint32_t row = 0, n = pos + 1u;
#ifdef SC3_QWEN4_QSA_ATTN
    n = pick(pos, kd); c->qsa_sel_at[0] = kd == STALE ? pos : pos + 1u;
#ifdef KEEP
    c->qsa_plain[0] = kd == STALE || kd == OLD ? 0u : pos + 1u; /* as the indexer says it */
#endif
    if (kd == SPOILED) row = ix.sel[n / 2u]; if (kd == OUTSIDE) for (uint32_t i = 0; i < n && ix.sel[i] == row; i++) row++; /* the lowest row that is not in the list */
#endif
    float keep = 0, keep1 = 0; const float inf_ = INFINITY; if (KIND && (kd == SPOILED || kd == OUTSIDE)) { float *q = (float *)(st[0].k + row * 288u + 256u); keep = q[2]; q[2] = INFINITY; keep1 = scale_of(&st[1], row, &inf_); scale_of(&mem, row, &inf_); } else if (kd == SPOILED || kd == OUTSIDE) for (int i = 0; i < 2; i++) { float *q = (float *)(st[i].k + row * 288u + 256u); keep = q[2]; q[2] = INFINITY; if (i) ((float *)(mem.k + row * 288u + 256u))[2] = INFINITY; } /* of the first key head */
#if TILES
    if (c->fa_tiles[0] && kd == SPOILED) c->fa_tiles[0]->next = 0u;
#ifdef KEEP
    if (c->fa_tiles[0] && tok == FIRST + 2 && n >= 2048u) { uint32_t g = 0; int was = 0; for (int j = 200; j < 512 && !was; j++) { g = ix.sel[4 * j] >> 2; for (int i = 0; i < 512; i++) was |= c->fa_tiles[0]->group[i] == g; } if (!was) { fails++; printf("FAIL group not held\n"); }
      if (KIND) { static float r[256] A; for (int j = 0; j < 4; j++) { for (int i = 0; i < 256; i++) r[i] = 1.2f * rf(); put_row(&st[1], 1, 0, 4u * g + j, r); put_row(&mem, 1, 0, 4u * g + j, r); } widen(&st[1]); vcp(st[0].v, wide_.v, KV); vcp(st[2].v, wide_.v, KV); } else
      for (int j = 0; j < 288; j++) { const uint32_t w = rn() & 0xFEFEFEFEu; if (j % 72 < 64) { const size_t at = (size_t)g * 1152u + 4u * j; for (int i = 0; i < 3; i++) *(uint32_t *)(st[i].v + at) = w; *(uint32_t *)(mem.v + at) = w; } } c->fa_tiles[0]->next = 0u; }
#endif
#elif defined(KEEP)
    if (c->fa_keep[0] && kd == SPOILED) c->fa_keep[0]->next = 0u; /* rows changed by others: sc3_chain_run says so like this */
    if (c->fa_keep[0] && tok == FIRST + 2) { uint32_t g = 0; int was = 0; for (int j = 200; j < 512 && !was; j++) { g = ix.sel[4 * j] >> 2; for (int i = 0; i < 512; i++) was |= c->fa_keep[0]->group[i] == g; } if (!was) { fails++; printf("FAIL group not held\n"); }
      for (int j = 0; j < 288; j++) { const uint32_t w = rn() & 0xFEFEFEFEu; if (j % 72 < 64) { const size_t at = (size_t)g * 1152u + 4u * j; for (int i = 0; i < 3; i++) *(uint32_t *)(st[i].v + at) = w; *(uint32_t *)(mem.v + at) = w; } } c->fa_keep[0]->next = 0u; }
#endif
    if (KIND) for (int m = 0; m < 2; m++) for (int h = 0; h < 2; h++) { const uint32_t g = sc3_kv_group(kind_of(m)); for (uint32_t i = pos / 4u + 1u; i < CAP / 4u; i++) { uint8_t *p = plane_of(&st[1], m, h) + (size_t)i * g; memset(p, 0xFF, g - 64u); memset(p + g - 64u, 0x3C, 64u); } } if (KIND) { widen(&st[1]); vcp(&st[0], &wide_, sizeof wide_); vcp(&st[2], &wide_, sizeof wide_); } /* behind the text's last group lie
      * an earlier conversation's rows: good scales, and codes that are no number where someone takes them for the scales of a row in 8 bits (fault q: the engine up to 2026-12-27) */
    for (early = 0; early < 2; early++) { vset(vt, 0x5A + tok, sizeof vt); memset(sb, 0x7F, sizeof sb); memcpy(sb, x, 8192); c->arena_base[2] = (uint8_t *)&st[early]; c->vtcm_size = (early && !ORD) || ONE_WAY ? sizeof vt : 0x700000u; nearly = 0; c->fa_mem = early ? (pos & ~31u) + (TILES && pos < 32u) : 0u; /* the tiles ask only whether it is 0; the engine starts them at 32 rows */ c->last_act_mode = 7; float *y = (float *)(sb + 16384);
#ifdef SC3_QWEN4_AHEAD
      c->ahead.have = SC3_AHEAD_NONE; if (early) { memset(c->ahead.got, 0, 8); c->ahead.want = SC3_AHEAD_NONE; sc3_ahead_attention(c, fl, (float *)sb); if (c->ahead.want != SC3_AHEAD_QUERY) { fails++; printf("FAIL no early strips\n"); }
        for (int t = 0; t < 8; t++) if (sc3_ahead_queue(c, R[t], t) || sc3_ahead_queue(c, R[t], t)) { fails++; printf("FAIL early strips\n"); } /* the second call does nothing */
        nstrips = c->fa_early[3].p[0].n * 100u + c->fa_early[3].p[1].n; c->ahead.have = SC3_AHEAD_QUERY; c->ahead.want = SC3_AHEAD_NONE; }
#endif
      fl->kv_type = early ? KIND : 0u; SAY("run %d %d\n", tok, early); rc[early] = sc3_fa_run_token(c, fl, pos, (float *)sb, y);
#ifdef SC3_QWEN4_AHEAD
      if (rc[early] && c->ahead.have) (void)sc3_gdn_opt_phase(c, 43u); /* as sc3_chain_run does */
#endif
      busy("after a token"); if (kd != STALE && !((early && !ORD) || ONE_WAY) != !nearly) { fails++; printf("FAIL token %d: wrong path\n", tok); }
      if (!early) { memcpy(first, y, 8192); memcpy(before, sb + 65536u + SC3_FA_WS_GATED_OFF, 16384); }
      o[early] = rc[early] ? 0 : fnv(y, 8192); if (!rc[early]) for (int i = 0; i < 2048; i++) if (y[i] - y[i] != 0) { fails++; printf("FAIL not finite\n"); break; } if (early && !ORD && kd != STALE && c->last_act_mode == 7) { fails++; printf("FAIL staged input still marked\n"); } }
#if TILES
    if (hmx_held) { fails++; printf("FAIL HMX still held\n"); hmx_held = 0; }
    { const struct sc3_fa_tiles *K = c->fa_tiles[0]; if (!rc[1] && !(K && K->next == pos + 1u)) { fails++; printf("FAIL token %d: not as tiles\n", tok); }
      if (!rc[1] && K) { const float *y = (float *)(sb + 16384); double num = 0, den = 0; for (int i = 0; i < 2048; i++) { num += (y[i] - first[i]) * (y[i] - first[i]); den += first[i] * first[i]; }
        const float *g = (const float *)(sb + 65536u + SC3_FA_WS_GATED_OFF); double worst = 0, n2 = 0, d2 = 0; for (int q = 0; q < 16; q++) { double a = 0, b = 0; for (int i = 0; i < 256; i++) { const double x = before[q * 256 + i], z = g[q * 256 + i] - x; a += z * z; b += x * x; } n2 += a; d2 += b; if (a / b > worst) worst = a / b; }
        printf("token %d: off from the vector way: sums %.2e, the worst query's %.2e, result %.2e; %u new groups\n", tok, sqrt(n2 / d2), sqrt(worst), sqrt(num / den), (unsigned)K->news); /* 4e-3 for a query, 2.5e-3 for all: half-precision rounding, recalculated independently (halves.py) to within 3.2e-4 for about 2,048 rows, 5.3e-4 for about 32. Only a guard against faults; whether the accuracy is good enough is for the comparison on texts to say */ if (!(worst <= 1.6e-5) || !(n2 <= 6.25e-6 * d2) || !(num <= 1e-4 * den)) { fails++; printf("FAIL token %d: far from the usual way\n", tok); }
#ifdef DUMP
        dump(c, K, n);
#endif
        if (tok == FIRST + 1 && K->news > 200u) { fails++; printf("FAIL token %d: nearly all groups new\n", tok); }
        news += (int)K->news; static uint8_t t[SC3_FAT_BLOCK] A; int bad = 0; for (uint32_t s = 0; s < K->m; s++) for (uint32_t m = 0; m < 2u; m++) for (uint32_t h = 0; h < 2u; h++) { sc3_fat_arrange((m ? st[0].v : st[0].k) + h * (KV / 2u) + (size_t)K->group[s] * 1152u, 4u, s % 8u, t);
          for (uint32_t j = 0; j < 8u; j++) bad += !veq(t + j * 2048u + s % 8u * 256u, side_mem + (2u * m + h) * (size_t)SC3_FAT_TAB + s / 8u * (size_t)SC3_FAT_BLOCK + j * 2048u + s % 8u * 256u, 256u); }
        if (bad) { fails++; printf("FAIL token %d: %d parts of the tables in memory are not the cache's rows\n", tok, bad); } o[1] = o[0]; } }
#elif defined(KEEP)
    if (!rc[1] && !(c->fa_keep[0] && c->fa_keep[0]->next == pos + 1u)) { fails++; printf("FAIL token %d: not side by side\n", tok); }
    if (!rc[1] && c->fa_keep[0]) { /* the rows side by side: the same bits as the same list read from the cache; and nearly those of the indexer's order */
      const struct sc3_fa_keep *K = c->fa_keep[0]; news += (int)K->news; const float *y = (float *)(sb + 16384); double num = 0, den = 0; for (int i = 0; i < 2048; i++) { num += (y[i] - first[i]) * (y[i] - first[i]); den += first[i] * first[i]; } const float *g = (const float *)(sb + 65536u + SC3_FA_WS_GATED_OFF); double n2 = 0, d2 = 0; for (int i = 0; i < 4096; i++) { n2 += (g[i] - before[i]) * (g[i] - before[i]); d2 += before[i] * before[i]; }
      /* the output matrix rounds its input to 8 bits: a change of 1e-4 there turns some of those over, and one is worth 4e-4 of the result */
      printf("token %d: other order, sums off by %.2e, result by %.2e\n", tok, sqrt(n2 / d2), sqrt(num / den)); if (!(n2 <= 2.5e-7 * d2) || !(num <= 2.5e-5 * den)) { fails++; printf("FAIL token %d: far from the usual order\n", tok); }
      static uint32_t was[SC3_QSA_MAX_SEL + 1]; memcpy(was, ix.sel, sizeof was); int bad = 0; for (uint32_t i = 0; i < n; i++) bad += i >= 2048u && K->sel[i] != was[i];
      { static uint8_t in[CAP]; memset(in, 0, sizeof in); for (uint32_t i = 0; i < n; i++) in[was[i]] |= 1u; for (uint32_t i = 0; i < n; i++) in[K->sel[i]] ^= 2u; for (uint32_t i = 0; i < CAP; i++) bad += in[i] == 1u || in[i] == 2u; } /* the same rows, each once */ memcpy(ix.sel, K->sel, 4u * n); if (n == 2048u && ix.sel[n - 1u] > pos) bad++; if (bad) { fails++; printf("FAIL list\n"); }
      c->fak_none = 1; c->fa_mem = pos & ~31u; vset(vt, 0x33, sizeof vt); memcpy(sb, x, 8192); const int r3 = sc3_fa_run_token(c, fl, pos, (float *)sb, (float *)(sb + 16384)); c->fak_none = 0; busy("after the same order");
      const uint64_t o3 = r3 ? 1 : fnv(sb + 16384, 8192); if (o3 != o[1]) { fails++; printf("FAIL token %d: side by side %016llx, from the cache %016llx (rc %d)\n", tok, o[1], o3, r3); } memcpy(ix.sel, was, sizeof was); o[1] = o[0]; }
#endif
    if (KIND && (kd == SPOILED || kd == OUTSIDE)) { ((float *)(st[0].k + row * 288u + 256u))[2] = keep; scale_of(&st[1], row, &keep1); scale_of(&mem, row, &keep1); } else if (kd == SPOILED || kd == OUTSIDE) for (int i = 0; i < 2; i++) { ((float *)(st[i].k + row * 288u + 256u))[2] = keep; if (i) ((float *)(mem.k + row * 288u + 256u))[2] = keep; }
    if (KIND) widen(&st[1]);
    const int same = veq(&st[0], KIND ? (void *)&wide_ : (void *)&st[1], sizeof st[0]), kept = veq(&st[0], &st[2], sizeof st[0]);
    if (rc[0] != want[kd] || rc[1] != rc[0] || o[0] != o[1] || !same || kept != (kd == NANX || kd == STALE)) { fails++; printf("FAIL token %d: rc %d %d, out %016llx %016llx, caches %s, %s\n", tok, rc[0], rc[1], o[0], o[1], same ? "equal" : "differ", kept ? "unchanged" : "changed"); }
    printf("token %d kind %d at %u: %u rows, row %u spoiled, rc %d out %016llx\n", tok, kd, (unsigned)pos, (unsigned)n, (unsigned)(kd == SPOILED || kd == OUTSIDE ? row : 0), rc[1], o[1]); if (!rc[0]) pos++; vcp(&st[2], &st[0], sizeof st[0]); }
  printf("rows by transfer: %d\n", moved); if (moved < 0 || (moved == 0 && ROWS && FROM >= 32 && !(KIND && !TILES))) fails++;
  printf("side by side: %d blocks and %d groups by transfer, %d lines written back, %d new groups; %d transfers out of order\n", fromside, toside, cleaned, news, swapped);
#ifdef KEEP
  if (!fromside || !news || (!toside && (SC3_FAK_DMA & 2u)) || !swapped) fails++;
#endif
  if (nstrips) printf("early strips a thread: %u and %u\n", nstrips / 100u, nstrips % 100u);
  dstop = 1; printf("%s fails=%d\n", fails ? "FAIL" : "PASS", fails); return fails != 0; }
