/* The engine's batched engram step and indexer keys (sc3_pp_ie.{c,inc}) against its one-token steps, in the simulator. Threads run one after another, forwards or backwards.
 * The two engram matrices are a quick stand-in (sim-test/ppmat tests them). Engram: sc3_ple_step on the same matrix results; indexer: the same bytes. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "sc3_session_layout.h"
#include "sc3_quasar_kern.h"
#include "sc3_pp_mat.h"
#include "sc3_pp_gdn_layer.h"
#include "sc3_pp_ie.h"
#include "sc3_qwen4_ple.h"
#include "sc3_qwen4_indexer_hvx.h"
#include <qurt.h>
int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t b, qurt_mem_cache_op_t op, qurt_mem_cache_type_t t) { return 0; }
#define A __attribute__((aligned(4096)))
#undef SC3_S_PTR
#define SC3_S_PTR(c, off) ((c)->s_base + (off))
#undef SC3_P3_NWORKERS
#define SC3_P3_NWORKERS 7u
#define SC3_PP_STALL 1ull
#define SC3_QSA_ATTN_LAYERS 4u
struct sc3_ctx { struct sc3_header *hdr; uint8_t *s_base, *w_base, *arena_base[4], *vtcm_base; uint32_t vtcm_size, vtcm_rctx, last_act_mode, pool_created, nth, qsa_sel_at[4], pp_opt; struct sc3_ppx ppx; struct sc3_ppe ppe; uint64_t pp_ticks[8][12]; };
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
static unsigned long long HAP_perf_get_qtimer_count(void) { return hexagon_sim_read_pcycles(); } static int HAP_compute_res_hmx_lock(unsigned r) { return 0; } static void HAP_compute_res_hmx_unlock(unsigned r) {}
static int sc3_moeo_drain(dma_ring *r) { return 0; } static int sc3_moe_slice_va(struct sc3_ctx *c, const struct sc3_desc *d, uint64_t o, uint64_t *va) { *va = (uint64_t)(d - c->hdr->desc) + 1; return 0; }
int sc3_ppx_poll(struct sc3_ppx *o, dma_ring *r, uint32_t t) { return -99; } uint32_t sc3_ppx_kind(const struct sc3_ppx *o, uint32_t t) { return 0; } void sc3_ppx_fail(struct sc3_ppx *o, int rc) {} int sc3_ppx_reset(struct sc3_ppx *o, uint32_t v) { return 0; }
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { memcpy((void *)(uintptr_t)d, (const void *)(uintptr_t)s, n); r->push_idx = (r->push_idx + 1) & 63; return true; }
int sim_pop(dma_ring *r, uint64_t us) { if (r->push_idx == r->pop_idx) return 0; r->pop_idx = (r->pop_idx + 1) & 63; return 1; } unsigned int sim_dmpoll(void) { return 0; }
static __fp16 pat[2][8192] A; /* a result block of 64 is another block of the input times a pattern */
static void mat(uint32_t id, const __fp16 *x, __fp16 *y, uint32_t R) { for (uint32_t b = 0; b < R / 64; b++) { const HVX_Vector v = ((const HVX_Vector *)x)[(b * 7 + id * 5 + b / 32) % 32]; /* like HMX, infinities and NaN are not handed on */
    const HVX_VectorPred q = Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(0x7C00), Q6_V_vand_VV(v, Q6_Vh_vsplat_R(0x7FFF))); ((HVX_Vector *)y)[b] = Q6_Vhf_vmpy_VhfVhf(Q6_V_vand_QV(q, v), ((const HVX_Vector *)pat[id - 1])[b]); } }
static int back; static unsigned long long worst; static int sc3_pp_ie_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid); static int sc3_pp_mat_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid);
static int sc3_tok_phase(struct sc3_ctx *c, uint32_t kind) { int bad = 0;
    if (kind == 52u) { const struct sc3_ppx *o = &c->ppx; if (!o->check || o->K != 2048 || o->xs != 2048 || o->ys != o->R || o->M > 64) return -98; for (uint32_t t = 0; t < o->M; t++) mat((uint32_t)o->w, o->x + t * 2048, o->y + t * o->ys, o->R); return 0; }
    if (kind != 53u) return -97; unsigned long long m = 0;
    for (int i = 0; i < 8; i++) { const unsigned long long t0 = hexagon_sim_read_pcycles(); const int rc = sc3_pp_ie_share(c, 0, back ? 7 - i : i); const unsigned long long d = hexagon_sim_read_pcycles() - t0; if (rc) bad = rc; m += d; } worst += m; return bad; }
#include "sc3_pp_ie.inc"
#define N 20
#define CAP 64u
#if PART == 2 /* the choice of rows, past 2,051 tokens */
#include "sc3_qsa_blocks.h"
#undef N
#define N 12
#undef CAP
#define CAP 16u
#define IC 2432u
#else
#define IC 64u
#endif
static uint32_t S = 2463534242u; static float rf(void) { S ^= S << 13; S ^= S >> 17; S ^= S << 5; return ((S >> 8) / 16777216.f - .5f) * 2; }
#ifndef JUNK
#define JUNK 0xA5 /* what an earlier step or another program left in fast memory */
#endif
static uint8_t w0[PART == 2 ? 4u << 20 : 1u << 20] A, wt[262144] A, st[SC3_PLE_STATE_BYTES + 4096] A, sb[8u << 20] A, vt[PART == 2 ? SC3_PPE_PICK_VTCM : (PART == 2 ? 6u << 20 : 1u << 20)] A; static struct sc3_header hd A; static struct sc3_ctx ctx A;
static float emb[N][2048] A, in[N][8192] A, out[N][8192] A, res[N][8192] A, eng[N][2048] A, h1[9 * 8192] A, key[8192] A, val[2048] A, keep[9 * 8192] A; static __fp16 xh[N][2048] A; static int fails;
#define CK(c_, ...) do { if (!(c_)) { fails++; printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
static float vs(HVX_Vector a) { float f[32] A, x = 0; *(HVX_Vector *)f = a; for (int i = 0; i < 32; i++) x += f[i]; return x; }
static float off(const float *a, const float *b, const float *from, int n) { HVX_Vector d = Q6_V_vzero(), s = d; for (int i = 0; i < n / 32; i++) { const HVX_Vector p = ((HVX_Vector *)a)[i], q = ((HVX_Vector *)b)[i], e = Q6_Vsf_vsub_VsfVsf(p, q), f = from ? Q6_Vsf_vsub_VsfVsf(q, ((HVX_Vector *)from)[i]) : q;
    d = Q6_Vsf_vadd_VsfVsf(d, Q6_Vsf_vmpy_VsfVsf(e, e)); s = Q6_Vsf_vadd_VsfVsf(s, Q6_Vsf_vmpy_VsfVsf(f, f)); } return sqrtf(vs(d) / (vs(s) + 1e-30f)); }
#ifdef SC3_QWEN4_QSA_Q8 /* rows, then their 8-bit blocks */
#include "sc3_qsa_q8.h"
#define PB (SC3_QSA8_POOL_BYTES(IC) / 2)
#define WHOLE 1
#define PUT(p, i, h) (memcpy((p) + (size_t)(i) * 128, h, 256), sc3_qsa8_put(SC3_QSA8_OF(p, IC), i, h))
#else
#define PB ((IC / 4 + 31) / 32 * 4096)
#define WHOLE (PART == 2)
#define PUT(p, i, h) sc3_qsab_put(p, i, h)
#endif
static struct side { struct sc3_qsa_state st; uint16_t raw[IC * 128], pools[PB] A; uint32_t meta[IC * 2], sel[2112]; float sc[(IC / 4 + 31) / 32 * 32] A; } o1 A, n1 A, k1 A; static dma_ring *R; static uint8_t rm[32768] A;
static float q_out[512] A, kp[128] A, qd[512] A, xf[2048] A;
#if PART == 2
#define WQ (wk + 262144)
#define QN (kn + 128)
#else
#define WQ wk
#define QN kn
#endif
static int one_key(struct side *s, uint32_t pos, const __fp16 *x, const uint16_t *wk, const float *kn, const float *rope) { sc3_pp_to_sf(xf, x);
    struct sc3_qsa_job j = { .wq = WQ, .wk = wk, .q_norm = QN, .k_norm = kn, .x = xf, .rope_tab = rope, .eps = 1e-6f, .pos = pos, .capacity = IC, .st = &s->st, .raw = s->raw, .pools = s->pools, .meta = s->meta, .sel = s->sel, .scores = s->sc, .q_out = q_out, .kproj = kp, .q_deal = qd, .vtcm = vt };
    int rc = sc3_qsa_opt_start(&j, 0); if (rc) return rc; for (int t = 0; t < 8; t++) if ((rc = sc3_qsa_opt_proj_worker(&j, R, t, 8)) != 0) return rc; if ((rc = sc3_qsa_hvx_commit(&j)) != 0) return rc;
#if PART == 2
    if (!j.keys_only) for (int t = 0; t < 8; t++) if ((rc = sc3_qsa_blk_score_worker(&j, R, t, 8)) != 0) return rc;
#endif
    return sc3_qsa_opt_finish(&j); }
static int same(const struct side *a, const struct side *b) { const uint32_t v = a->st.valid; return !memcmp(&a->st, &b->st, 128) && !memcmp(a->raw, b->raw, v * 256) && !memcmp(a->pools, b->pools, WHOLE ? sizeof a->pools : v / 4 * 256) && !memcmp(a->meta, b->meta, v * 8) && !memcmp(a->sel, b->sel, a->st.sel_count * 4); }
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; struct sc3_ctx *c = &ctx; int rc; R = (dma_ring *)rm; const float eps = 1e-6f;
  memset(vt, JUNK, sizeof vt); memset(sb, JUNK, sizeof sb); /* what an earlier step or another program left */
  c->hdr = &hd; c->nth = 8; c->pool_created = 7; c->s_base = sb; c->w_base = w0; c->vtcm_base = vt; c->vtcm_size = sizeof vt; c->arena_base[0] = w0; c->arena_base[1] = wt; c->arena_base[2] = st; c->arena_base[3] = (uint8_t *)&n1;
  hd.raw_resid_off = 0; if (SC3_PP_X_OFF(&hd) + SC3_PP_BYTES(CAP, hd.ma_flags) > sizeof sb) return 9;
  hd.desc[0] = (struct sc3_desc){ .R = 8192, .K = 2048, .mode = 701 }; hd.desc[1] = (struct sc3_desc){ .R = 2048, .K = 2048, .mode = 701 }; hd.desc[2] = (struct sc3_desc){ .R = 128, .K = 2048, .mode = 703, .arena_id = 0, .blob_off = 65536 };
unsigned long long cy = 0;
#if PART == 0 /* engram step */
  hd.ple_off = 1024;
#ifdef FAST
  c->pp_opt = SC3_PP_ENG_FAST;
#endif
  struct sc3_ple *p = (struct sc3_ple *)(w0 + 1024); *p = (struct sc3_ple){ .key_desc = 0, .value_desc = 1, .arena = 1, .norm_key_off = 0, .norm_query_off = 32768, .norm_conv_off = 65536, .conv_off = 98304, .state_arena = 2, .state_off = 128 }; memcpy(&p->eps_bits, &eps, 4);
  for (int i = 0; i < 24576; i++) ((float *)wt)[i] = 1 + .3f * rf(); for (int i = 0; i < 32768; i++) ((float *)(wt + 98304))[i] = .5f * rf();
  for (int t = 0; t < N; t++) { for (int i = 0; i < 2048; i++) emb[t][i] = .4f * rf(); for (int i = 0; i < 8192; i++) in[t][i] = 3 * rf(); }
  uint32_t *seen = (uint32_t *)(st + 128); float *hist = (float *)(st + 256); static __fp16 row[2048] A, kh[8192] A, vh[2048] A; for (int i = 0; i < 8192; i++) pat[0][i] = 2 * rf(), pat[1][i] = 2 * rf();
  for (int t = 0; t < N; t++) { sc3_pp_to_hf(row, emb[t]); mat(1, row, kh, 8192); mat(2, row, vh, 2048); for (int b = 0; b < 4; b++) sc3_pp_to_sf(key + b * 2048, kh + b * 2048); sc3_pp_to_sf(val, vh); memcpy(out[t], in[t], 32768);
    struct sc3_ple_job j = { .key = key, .val = val, .nk = (float *)wt, .nq = (float *)(wt + 32768), .nc = (float *)(wt + 65536), .conv = (float *)(wt + 98304), .hist = h1, .res = out[t], .slot = t % 9, .eps = eps }; CK(!sc3_ple_step(&j), "one-token step"); }
  float w = 0; static const int cut[] = { 2, 11, 1, 6 }; memcpy(res, in, sizeof res); memcpy(eng, emb, sizeof eng);
  for (int k = 0, at = 0; k < 4; at += cut[k++]) { back = k & 1; worst = 0; rc = sc3_pp_engram_run(c, eng[at], res[at], cut[k], CAP); CK(!rc, "engram rc %d", rc); CK(*seen == (uint32_t)(at + cut[k]), "tokens seen %u", *seen); cy = worst / cut[k]; }
  for (int t = 0; t < N; t++) { const float e = off(res[t], out[t], in[t], 8192); if (e > w) w = e; if (!(e < 1e-4)) { CK(0, "token %d is %.3g off", t, e); break; } }
  const float eh = off(hist, h1, NULL, 9 * 8192); CK(eh < 1e-4, "history is %.3g off", eh); printf("engram: worst %.3g, history %.3g, vector work %llu cycles a token, all threads together\n", w, eh, cy);
  for (int k = 0; k < 4; k++) { memcpy(res, in, sizeof res); memcpy(eng, emb, sizeof eng); memcpy(keep, hist, sizeof keep); if (k == 0) eng[3][77] = NAN; else if (k == 1) eng[5][0] = 1e6f; else if (k == 2) res[4][8191] = INFINITY; else res[0][0] = NAN;
    static float r0[6][8192] A; memcpy(r0, res, sizeof r0); const uint32_t s = *seen; rc = sc3_pp_engram_run(c, eng[0], res[0], 6, CAP); CK(rc == -55, "bad engram input %d gave %d", k, rc); CK(!memcmp(keep, hist, sizeof keep) && !memcmp(r0, res, sizeof r0) && s == *seen, "bad engram input %d changed something", k); }
#elif PART == 2 /* the choice of rows: lists and state against one token at a time. FROM: first token */
  hd.desc[3] = (struct sc3_desc){ .R = 512, .K = 2048, .mode = 703, .arena_id = 0, .blob_off = 1048576 + 524288 }; hd.desc[2].blob_off = 1048576; hd.qsa_tab_off = 2048; struct sc3_qsa_layer *q = (struct sc3_qsa_layer *)(w0 + 2048) + 1;
  *q = (struct sc3_qsa_layer){ .iq_desc = 3, .ik_desc = 2, .k_norm_off = 4096, .q_norm_off = 4608, .cache_arena = 3, .state_off = 0, .raw_off = offsetof(struct side, raw), .pool_off = offsetof(struct side, pools), .meta_off = offsetof(struct side, meta), .score_off = offsetof(struct side, sc), .sel_off = offsetof(struct side, sel), .capacity = IC, .rope_arena = 0, .rope_tab_off = 8192 }; memcpy(&q->eps_bits, &eps, 4);
  const uint16_t *wk = (uint16_t *)(w0 + 1048576); float *kn = (float *)(w0 + 4096), *rope = (float *)(w0 + 8192); static uint16_t tb[8192]; for (int i = 0; i < 8192; i++) { const float f = .05f * rf(); uint32_t b; memcpy(&b, &f, 4); tb[i] = b >> 16; }
  for (int i = 0; i < 640; i++) memcpy((uint16_t *)wk + i * 2048, tb + i * 9, 4096); for (int i = 0; i < 256; i++) kn[i] = 1 + .3f * rf();
  for (int t = FROM - 4; t < FROM + N + 2; t++) for (int i = 0; i < 32; i++) { const float a = (float)((t * (i + 1) * 37) % 6283) * 1e-3f; rope[t * 64 + i] = cosf(a); rope[t * 64 + 32 + i] = sinf(a); }
  __fp16 *X = (__fp16 *)(sb + SC3_PP_X_OFF(&hd)); for (int t = 0; t < N; t++) { for (int i = 0; i < 64; i++) xh[t][i] = 2 * rf(); for (int i = 64; i < 2048; i++) xh[t][i] = xh[t][(i * 7 + t) % 64]; }
  o1.st = (struct sc3_qsa_state){ .magic = SC3_QSA_STATE_MAGIC, .version = 1, .valid = FROM, .pools = FROM / 4, .sel_count = FROM <= 2051 ? FROM : 0 }; static float f[128] A; static uint16_t h[128] A;
  for (uint32_t i = 0; i < FROM; i++) { o1.meta[2 * i] = o1.meta[2 * i + 1] = i; if (i < 2051) o1.sel[i] = i; if (i % 4 == 0) { for (int k = 0; k < 128; k++) f[k] = 1.7f * rf(); sc3_qsa_opt_f32_to_f16(f, h); if (i / 4 < FROM / 4) PUT(o1.pools, i / 4, h); } memcpy(o1.raw + i * 128, h, 256); }
  memcpy(&n1, &o1, sizeof n1); /* few steps a run: the one-token steps are slow here */ const int cut2[2] = { FROM == 2048 ? 5 : 3, FROM == 2048 ? 1 : 0 }; uint32_t pos = FROM; const uint32_t *list = (const uint32_t *)(sb + SC3_PP_WORK_OFF(&hd, CAP) + SC3_PPE_LIST_AT(CAP, 0)); int lists = 0;
  for (int k = 0; k < 2 && cut2[k]; k++) { back = k & 1; worst = 0; memcpy(X, xh[pos - FROM], cut2[k] * 4096); rc = sc3_pp_idx_run(c, 1, pos, cut2[k], CAP, 0); CK(!rc, "indexer rc %d", rc); if (rc) break; cy = worst / cut2[k];
    for (int t = 0; t < cut2[k]; t++) { CK(!(rc = one_key(&o1, pos + t, xh[pos - FROM + t], wk, kn, rope)), "one-token indexer rc %d", rc); if (o1.st.pools > 512) { lists++; int d = 0; for (int i = 0; i < 512; i++) d += list[t * 512 + i] * 4 != o1.sel[4 * i]; CK(!d, "list of token %u: %d pools differ", pos + t, d); } }
    pos += cut2[k]; CK(same(&o1, &n1), "indexer state differs after %u tokens", pos); CK(c->qsa_sel_at[1] == pos, "choice not marked"); }
  CK(lists > 2, "only %d lists", lists); if (FROM != 2048) CK(!one_key(&o1, pos, xh[pos - FROM], wk, kn, rope) && !one_key(&n1, pos, xh[pos - FROM], wk, kn, rope) && same(&o1, &n1), "one token after a batch");
  /* only the keys, no lists (SC3_PP_NO_RESULT): the same state but for the list, and the next token on its own chooses the same rows */
  { static struct side s0 A, s1 A; static uint8_t l0[8192]; const uint32_t p0 = n1.st.valid; memcpy(&s0, &n1, sizeof s0); memcpy(X, xh[p0 - FROM], 8192); CK(!sc3_pp_idx_run(c, 1, p0, 2, CAP, 0), "whole step"); memcpy(&s1, &n1, sizeof s1); memcpy(&n1, &s0, sizeof n1); memset((void *)(uintptr_t)list, 0x5A, sizeof l0); memcpy(l0, list, sizeof l0); memcpy(X, xh[p0 - FROM], 8192); CK(!sc3_pp_idx_run(c, 1, p0, 2, CAP, 1), "keys alone");
    CK(!memcmp(l0, list, sizeof l0), "keys alone wrote lists"); CK(n1.st.valid == p0 + 2 && n1.st.pools == s1.st.pools && !memcmp(n1.raw, s1.raw, sizeof n1.raw) && !memcmp(n1.pools, s1.pools, sizeof n1.pools) && !memcmp(n1.meta, s1.meta, sizeof n1.meta), "keys alone: another state"); CK(n1.st.sel_count == ((p0 + 2) / 4 > 512 ? 0 : p0 + 2), "keys alone: %u rows in the list", n1.st.sel_count);
    CK(!one_key(&n1, p0 + 2, xh[0], wk, kn, rope) && !one_key(&s1, p0 + 2, xh[0], wk, kn, rope) && same(&s1, &n1), "one token after keys alone"); }
  printf("indexer: %d lists the same, %llu cycles a token, all threads together\n", lists, cy);
#else /* indexer */
  hd.qsa_tab_off = 2048; struct sc3_qsa_layer *q = (struct sc3_qsa_layer *)(w0 + 2048) + 1; *q = (struct sc3_qsa_layer){ .ik_desc = 2, .k_norm_off = 4096, .cache_arena = 3, .state_off = 0, .raw_off = offsetof(struct side, raw), .pool_off = offsetof(struct side, pools), .meta_off = offsetof(struct side, meta), .score_off = offsetof(struct side, sc), .sel_off = offsetof(struct side, sel), .capacity = IC, .rope_arena = 0, .rope_tab_off = 8192 }; memcpy(&q->eps_bits, &eps, 4);
  const uint16_t *wk = (uint16_t *)(w0 + 65536); float *kn = (float *)(w0 + 4096), *rope = (float *)(w0 + 8192); for (int i = 0; i < 262144; i++) { const float f = .05f * rf(); uint32_t b; memcpy(&b, &f, 4); ((uint16_t *)wk)[i] = b >> 16; }
  for (int i = 0; i < 128; i++) kn[i] = 1 + .3f * rf(); for (int t = 0; t < 64; t++) for (int i = 0; i < 32; i++) { const float a = t * powf(10000.f, -i / 32.f); rope[t * 64 + i] = cosf(a); rope[t * 64 + 32 + i] = sinf(a); }
  __fp16 *X = (__fp16 *)(sb + SC3_PP_X_OFF(&hd)); for (int t = 0; t < N; t++) for (int i = 0; i < 2048; i++) xh[t][i] = 2 * rf();
  o1.st.magic = SC3_QSA_STATE_MAGIC; o1.st.version = 1; static const int cut2[] = { 3, 1, 8, 5 }; uint32_t pos = 0;
  for (int k = 0; k < 4; k++) { back = k & 1; worst = 0; memcpy(X, xh[pos], cut2[k] * 4096); rc = sc3_pp_idx_run(c, 1, pos, cut2[k], CAP, 0); CK(!rc, "indexer rc %d", rc); for (int t = 0; t < cut2[k]; t++) CK(!(rc = one_key(&o1, pos + t, xh[pos + t], wk, kn, rope)), "one-token indexer rc %d", rc); pos += cut2[k]; CK(same(&o1, &n1), "indexer state differs after %u tokens", pos); CK(c->qsa_sel_at[1] == pos, "choice not marked"); cy = worst / cut2[k]; }
  CK(!one_key(&o1, pos, xh[pos], wk, kn, rope) && !one_key(&n1, pos, xh[pos], wk, kn, rope) && same(&o1, &n1), "one token after a batch"); pos++;
  o1.st.sel_count = n1.st.sel_count = 5; memset(o1.sel, 0x11, sizeof o1.sel); memset(n1.sel, 0x11, sizeof n1.sel); memcpy(X, xh[pos], 8192); CK(!sc3_pp_idx_run(c, 1, pos, 2, CAP, 0) && !one_key(&o1, pos, xh[pos], wk, kn, rope) && !one_key(&o1, pos + 1, xh[pos + 1], wk, kn, rope) && same(&o1, &n1), "list not rebuilt"); pos += 2;
  printf("indexer: %u tokens the same bytes, %llu cycles a token, all threads together\n", pos, cy); memcpy(&k1, &n1, sizeof k1);
  memcpy(X, xh[0], 16384); X[3 * 2048 + 9] = NAN; CK(sc3_pp_idx_run(c, 1, pos, 4, CAP, 0) == -55 && same(&k1, &n1) && !c->qsa_sel_at[1], "NaN taken by the indexer"); CK(sc3_pp_idx_run(c, 1, pos + 1, 2, CAP, 0) == -62 && sc3_pp_idx_run(c, 1, pos, 60, CAP, 0) == -61 && sc3_pp_idx_run(c, 1, 2047, 2, CAP, 0) < 0 && same(&k1, &n1), "wrong position taken");
#endif
  printf("%s fails=%d\n", fails ? "FAIL" : "PASS", fails); return fails != 0; }
