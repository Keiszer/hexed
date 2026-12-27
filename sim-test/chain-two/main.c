/* The layer sequence for two tokens against one at a time, with the engine's control code and stand-ins for the blocks, on the CPU.
 * Every stand-in reads its inputs, scribbles over the whole scratch memory the real block may use, then writes its results, so a buffer that
 * lies in another one's scratch, a wrong order, position or input shows up. The blocks themselves are tested by their own simulator tests. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "sc3_session_layout.h"
#undef SC3_S_PTR
#define SC3_S_PTR(c, off) ((c)->s_base + (off))
#undef SC3_P3_NWORKERS
#define SC3_P3_NWORKERS 7u
#define SC3_GDN_TOK_WS 115328u
#define SC3_PF_MARK(x) ((void)0)
#ifndef SC3_HC_NT
#define SC3_HC_NT 8u
#endif
#ifndef SC3_HC_VTCM_T
#define SC3_HC_VTCM_T 1u
#endif
struct sc3_gdn_tokens { uint32_t n; const float *x[4]; uint8_t *ws[4]; float *ring[4], *state[4]; };
struct sc3_ctx { struct sc3_header *hdr; uint64_t s_size; uint8_t *s_base, *w_base, *arena_base[4]; uint32_t n_w_arenas, qsa_no_scores, pool_created, nth, vtcm_size; void *gdn_tokens; };
static uint8_t *S, *W, *ST; static int fails, pair_ok, ready = 1;
static unsigned long long qt; static unsigned long long HAP_perf_get_qtimer_count(void) { return qt += 7; }
static int sc3_main_hvx_enter(struct sc3_ctx *c) { return 0; } static void sc3_main_hvx_exit(struct sc3_ctx *c) {} static const uint8_t *flushed_; static size_t flushed_n; static void sc3_lean_out(const void *p, size_t n) { flushed_ = p; flushed_n = n;
#ifdef SC3_DFLASH2
    extern void df2_seen(const void *, size_t); df2_seen(p, n);
#endif
}
#ifdef SC3_DFLASH2
static void sc3_pp_to_hf(__fp16 *y, const float *x) { for (int i = 0; i < 2048; i++) y[i] = (__fp16)x[i]; } static void sc3_df2_copy(__fp16 *y, const __fp16 *x) { memcpy(y, x, 4096); }
enum { DT = 12, DL = 8 }; static float seen_x[DL][DT][2048]; static uint32_t mix_pos; static uint8_t wrote[2048][5]; static uint8_t *df2_at; void df2_seen(const void *p, size_t n) { const uint8_t *b = p; if (df2_at && b >= df2_at && b < df2_at + SC3_DF2_TAP_BYTES && n == 4096) wrote[(b - df2_at) / 20480][(b - df2_at) % 20480 / 4096]++; }
#endif
static uint32_t noise = 1; static void junk(void *p, size_t n) { uint32_t *q = p; for (size_t i = 0; i < n / 4; i++) { noise = noise * 1664525u + 1013904223u; q[i] = 0x40000000u | (noise >> 9); } }
static int fin(const float *x, int n) { for (int i = 0; i < n; i++) if (!isfinite(x[i])) return 0; return 1; }
/* a block: y = mix of x, its state and a tag; the state moves on */
static void block(const float *x, float *st, float tag, float *y) { static float t[2048]; for (int i = 0; i < 2048; i++) { st[i] = .5f * st[i] + .25f * x[(i * 5 + 1) & 2047] + tag; t[i] = .75f * x[i] - .5f * st[(i + 9) & 2047]; } memcpy(y, t, 8192); }
static float *state(int k) { return (float *)(ST + (size_t)k * 8192u); } /* 0-9 GDN, 10-19 attention, 20-29 indexer, 30 engram */
static void ple1(struct sc3_ctx *c, float *res, const float *e, uint8_t *ws) { static float y[2048]; block(e, state(30), 1.5f, y); junk(ws, SC3_HC_WS_BYTES); for (int i = 0; i < 8192; i++) res[i] += y[i & 2047]; }
static int sc3_ple_run(struct sc3_ctx *c) { ple1(c, (float *)(S + SC3_HC_RES_OFF(c->hdr)), (float *)(S + SC3_PLE_IN_OFF(c->hdr)), S + SC3_HC_WS_OFF(c->hdr)); return 0; }
static int sc3_ple_run_pair(struct sc3_ctx *c) { sc3_ple_run(c); uint8_t *t = S + SC3_HC_TOK_OFF(c->hdr); ple1(c, (float *)t, (float *)(S + SC3_PLE_IN2_OFF(c->hdr)), t + SC3_HC_TOK_WS); return 0; }
static int mix1(const struct sc3_hc_site *hs, const float *res, float *x, float *inj, uint8_t *ws) { static float t[2048]; const float g = (float)hs->groups; if (!fin(res, 8192)) return -55; for (int i = 0; i < 2048; i++) t[i] = .4f * res[i] + .3f * res[2048 + i] - .2f * res[4096 + i] + .1f * res[6144 + ((i + 3) & 2047)] + .01f * g; if (res[77] == 12345.f) t[3] = INFINITY; for (int s = 0; s < 4; s++) inj[s] = .1f * g + .2f * res[s * 2048 + 5]; junk(ws, SC3_HC_WS_BYTES); memcpy(x, t, 8192); return 0; }
#ifdef SC3_DFLASH2
static int mix1_(const struct sc3_hc_site *hs, const float *res, float *x, float *inj, uint8_t *ws) { const int rc = mix1(hs, res, x, inj, ws); if (!rc && (hs->groups & 1) && mix_pos < DT) memcpy(seen_x[hs->groups / 2][mix_pos], x, 8192); return rc; }
#define mix1 mix1_
#endif
static int sc3_hc_mix(struct sc3_ctx *c, const struct sc3_hc_site *hs, float *res, float *x) { return mix1(hs, res, x, (float *)(S + SC3_HC_INJ_OFF(c->hdr)), S + SC3_HC_WS_OFF(c->hdr)); }
static int sc3_hc_mix_pair(struct sc3_ctx *c, const struct sc3_hc_site *hs, const float *const *res, float *const *x, float *const *inj, uint8_t *const *ws) { for (int i = 1; i >= 0; i--) {
#ifdef SC3_DFLASH2
    mix_pos += (uint32_t)i;
#endif
    const int rc = mix1(hs, res[i], x[i], inj[i], ws[i]);
#ifdef SC3_DFLASH2
    mix_pos -= (uint32_t)i;
#endif
    if (rc) return rc; } return 0; }
static void sc3_hc_combine(float *res, const float *y, const float *inj) { for (int s = 0; s < 4; s++) for (int i = 0; i < 2048; i++) res[s * 2048 + i] = .5f * res[s * 2048 + i] + inj[s] * y[i]; }
static int sc3_gdn_run_one_token(struct sc3_ctx *c, const struct sc3_gdn_layer *g, const float *x, float *y) { if (!fin(x, 2048)) return -55; block(x, (float *)(ST + g->state_off), 2.f, y); junk(S + c->hdr->kv_k_off, SC3_GDN_TOK_WS); return 0; }
static int sc3_gdn_run_tokens(struct sc3_ctx *c, const struct sc3_gdn_layer *g, struct sc3_gdn_tokens *t, float *const *y) {
    if (t->n != 2 || !t->state[0] || !t->ring[0] || t->state[1] || t->ring[1] || (uint8_t *)t->state[0] != ST + g->state_off || (uint8_t *)t->ring[0] != ST + g->ring_off) return -51; if (!fin(t->x[0], 2048) || !fin(t->x[1], 2048)) return -55;
    static float o[2][2048]; for (int i = 0; i < 2; i++) block(t->x[i], t->state[0], 2.f, o[i]); memcpy(y[0], o[0], 8192); memcpy(y[1], o[1], 8192); /* outputs go first here: they must survive the workspace */ for (int i = 0; i < 2; i++) junk(t->ws[i], SC3_GDN_TOK_WS); return 0; }
static int want_quiet; static int sc3_qsa_run_token(struct sc3_ctx *c, const struct sc3_qsa_layer *q, uint32_t pos, int rep, const float *x, float *qn) { static float y[2048]; if (!fin(x, 2048)) return -55; if (c->qsa_no_scores != 1) want_quiet++; block(x, state(20 + (int)(q - (struct sc3_qsa_layer *)(W + c->hdr->qsa_tab_off))), .1f * pos, y); memcpy(qn, y, 2048); return 0; }
static int sc3_tok_finite(struct sc3_ctx *c, const float *const x[2]) { return fin(x[0], 2048) && fin(x[1], 2048) ? 0 : -55; }
static int sc3_qsa_run_pair(struct sc3_ctx *c, const struct sc3_qsa_layer *q, uint32_t pos, const float *const x[2], float *const qn[2]) { if (sc3_tok_finite(c, x)) return -55; for (int i = 0; i < 2; i++) sc3_qsa_run_token(c, q, pos + (uint32_t)i, 0, x[i], qn[i]); return 0; }
static void fa1(struct sc3_ctx *c, const struct sc3_fa_layer *f, uint32_t pos, const float *x, float *y) { const int l = (int)(f - (struct sc3_fa_layer *)(W + c->hdr->fa_tab_off)); block(x, state(10 + l), .2f * pos + state(20 + l)[7] * 0.f, y); }
static int sc3_fa_run_token(struct sc3_ctx *c, const struct sc3_fa_layer *f, uint32_t pos, const float *x, float *y) { fa1(c, f, pos, x, y); junk(S + c->hdr->kv_k_off, SC3_FA_WS_GATED_OFF + 16384u); return 0; }
static int sc3_fa_run_pair(struct sc3_ctx *c, const struct sc3_fa_layer *f, uint32_t pos, const float *const x[2], float *const y[2], uint8_t *const ws[2]) { static float o[2][2048]; for (int i = 0; i < 2; i++) fa1(c, f, pos + (uint32_t)i, x[i], o[i]); for (int i = 0; i < 2; i++) memcpy(y[i], o[i], 8192); for (int i = 0; i < 2; i++) junk(ws[i], SC3_FA_WS_GATED_OFF + 16384u); return 0; }
static void moe1(uint32_t l, const float *x, float *y) { static float t[2048]; for (int i = 0; i < 2048; i++) t[i] = .6f * x[(i * 3 + 1) & 2047] + .05f * (float)l; memcpy(y, t, 8192); }
static int sc3_moe_block(struct sc3_ctx *c, uint32_t l, uint32_t *ng) { const struct sc3_header *h = c->hdr; float *x = (float *)(S + h->raw_act_f32_off), *y = (float *)(S + h->raw_out_off); if (!fin(x, 2048)) return -55; moe1(l, x, y); junk(x, 14336); junk(S + h->logits_off, 8192); junk(S + h->raw_resid_off, 8192); return 0; }
#define SC3_QWEN4_PLE 1
#define SC3_QWEN4_QSA_OPT 1
#include "engine_chain.h"
static int sc3_moe_pair_ok(struct sc3_ctx *c, const struct sc3_moe_layer *ml) { return pair_ok == 2 ? (int)((ml - (const struct sc3_moe_layer *)(W + c->hdr->moe_tab_off)) & 1) : pair_ok; }
static int sc3_moe_run_pair(struct sc3_ctx *c, const struct sc3_moe_layer *ml, const float *const x[2], float *const lg[2], float *const pr[2], float *const y[2]) {
    static float o[2][2048]; const uint32_t l = (uint32_t)(ml - (const struct sc3_moe_layer *)(W + c->hdr->moe_tab_off)); if (sc3_tok_finite(c, x)) return -55;
    for (int i = 0; i < 2; i++) moe1(l, x[i], o[i]); for (int i = 0; i < 2; i++) memcpy(y[i], o[i], 8192); for (int i = 0; i < 2; i++) { junk(lg[i], 1024); junk(pr[i], 1024); } return 0; }
#define CK(c_, ...) do { if (!(c_)) { fails++; if (fails < 12) { printf("FAIL " __VA_ARGS__); printf("\n"); } } } while (0)
enum { T = 12, NL = 8 }; static float in[T][8192], em[T][2048], one[T][8192];
#ifdef SC3_DFLASH2
#define DF2_MORE SC3_DF2_AREA
static const uint8_t tap_at[5] = { 1, 2, 4, 5, 6 }; /* layer 1 runs the engram step, too */
static void taps(struct sc3_ctx *c, uint32_t t0, uint32_t n, const char *what) { for (uint32_t t = 0; t < 2048; t++) for (int k = 0; k < 5; k++) { const __fp16 *y = (const __fp16 *)df2_at + ((size_t)t * 5 + k) * 2048; int bad = 0;
        if (t >= t0 && t < t0 + n) { for (int i = 0; i < 2048; i++) bad += !(y[i] == (__fp16)seen_x[tap_at[k]][t][i]); CK(!bad && wrote[t][k] == 1, "%s: value %d of token %u: %d differ, written back %d times", what, k, t, bad, wrote[t][k]); } else CK(!wrote[t][k], "%s: row %u written", what, t); } memset(wrote, 0, sizeof wrote); memset(df2_at, 0, SC3_DF2_TAP_BYTES); }
#define TAPS(...) taps(c, __VA_ARGS__)
#define AT(p) (mix_pos = (uint32_t)(p))
#else
#define DF2_MORE 0
#define TAPS(...) ((void)0)
#define AT(p) ((void)0)
#endif
int main(void) { static struct sc3_ctx ctx; struct sc3_ctx *c = &ctx; const size_t sz = SC3_S_TOTAL_BYTES + 65536 + DF2_MORE, stz = 40u * 8192u; S = aligned_alloc(4096, (sz + 4095) & ~4095ul); W = calloc(1, 1 << 18); ST = calloc(1, stz); junk(S, sz);
    static struct sc3_header hd; struct sc3_header *h = &hd; h->kv_k_off = SC3_S_KV_K_OFF; h->kv_v_off = SC3_S_KV_V_OFF; h->stage_off = SC3_S_STAGE_OFF; h->x_off = SC3_S_X_OFF; h->logits_off = SC3_S_LOGITS_OFF; h->raw_act_f32_off = SC3_S_RAW_ACT_F32_OFF; h->raw_act_off = SC3_S_RAW_ACT_OFF; h->raw_out_off = SC3_S_RAW_OUT_OFF; h->raw_resid_off = SC3_S_RAW_RESID_OFF;
    h->ma_flags = SC3_MA_FLAG_PLE | SC3_MA_FLAG_HC; h->vocab = 1024; h->chain_n = NL; h->chain_tab_off = 4096; h->hc_tab_off = 8192; h->gdn_tab_off = 16384; h->fa_tab_off = 32768; h->qsa_tab_off = 65536; h->moe_tab_off = 98304;
    c->hdr = h; c->s_base = S; c->w_base = c->arena_base[0] = W; c->arena_base[1] = ST; c->pool_created = 7; c->nth = 8; c->vtcm_size = 8u << 20;
    struct sc3_chain_layer *cl = (void *)(W + 4096); struct sc3_hc_site *ht = (void *)(W + 8192); struct sc3_gdn_layer *g = (void *)(W + 16384); struct sc3_fa_layer *fa = (void *)(W + 32768); struct sc3_qsa_layer *q = (void *)(W + 65536);
    uint32_t ng = 0, nf = 0; for (uint32_t l = 0; l < NL; l++) { const int f = l % 4 == 3; ht[2 * l].groups = 2 * l + 1; ht[2 * l + 1].groups = 2 * l + 2; cl[l] = (struct sc3_chain_layer){ .kind = f ? SC3_CHAIN_FA : SC3_CHAIN_GDN, .moe = l, .hc_attn = 2 * l, .hc_ffn = 2 * l + 1, .flags = l == 1 ? SC3_CHAIN_F_PLE : l == 3 ? SC3_CHAIN_F_INDEXER : 0 };
        if (f) { cl[l].attn = nf; fa[nf].rope_max_pos = fa[nf].kv_seq_max = 100; q[nf++].capacity = 100; } else { cl[l].attn = ng; g[ng].state_arena = 1; g[ng].state_off = ng * 8192; g[ng].ring_off = ng * 8192 + 4096; ng++; } }
    for (int t = 0; t < T; t++) { junk(in[t], 32768); junk(em[t], 8192); for (int i = 0; i < 8192; i++) in[t][i] = in[t][i] * .1f - .3f; }
    float *res[2] = { (float *)(S + SC3_HC_RES_OFF(h)), (float *)(S + SC3_HC_TOK_OFF(h)) }, *e[2] = { (float *)(S + SC3_PLE_IN_OFF(h)), (float *)(S + SC3_PLE_IN2_OFF(h)) }; uint32_t at; uint8_t *end = malloc(stz), *aft = malloc(stz), *odd = malloc(stz);
    CK(SC3_CHAIN_TOK_Y_OFF(h) + SC3_CHAIN_TOK_BYTES <= SC3_HC_TOK_OFF(h) && SC3_GDN_TOK_WS_OFF(h, 1) + SC3_GDN_TOK_WS <= SC3_CHAIN_TOK_Y_OFF(h) && SC3_PLE_IN2_OFF(h) + 8192 <= SC3_GDN_TL_ACT_OFF(h) && SC3_CHAIN_TICKS_OFF(h) >= SC3_HC_WS_OFF(h) + SC3_HC_WS_BYTES, "areas overlap");
#ifdef SC3_DFLASH2
    h->s_size = (uint32_t)sz; c->s_size = sz; h->ma_flags |= SC3_MA_FLAG_DF2; for (int k = 0; k < 5; k++) cl[tap_at[k]].flags |= SC3_CHAIN_F_TAP(k); df2_at = S + SC3_DF2_TAP_OFF(h);
#ifdef SC3_DF2_OWN /* in an area of its own, the last */
    c->arena_base[2] = df2_at = aligned_alloc(4096, SC3_DF2_AREA + 4095u & ~4095ull); c->n_w_arenas = 3; h->ma_flags |= SC3_MA_FLAG_DF2_OWN;
#endif
    memset(df2_at, 0, SC3_DF2_TAP_BYTES);
#endif
    for (int t = 0; t < T; t++) { AT(t); memcpy(res[0], in[t], 32768); memcpy(e[0], em[t], 8192); const int rc = sc3_chain_run(c, 0, NL, (uint32_t)t, &at); CK(!rc, "one-token rc %d", rc); memcpy(one[t], res[0], 32768); CK(fin(one[t], 8192), "not finite"); if (!t) memcpy(aft, ST, stz); if (t == T - 2) memcpy(odd, ST, stz); }
    memcpy(end, ST, stz); TAPS(0, T, "one at a time");
    for (pair_ok = 0; pair_ok < 3; pair_ok++) for (int split = 0; split < 2; split++) for (int from = 0; from < 2; from++) { if (from) memcpy(ST, aft, stz); else memset(ST, 0, stz); junk(S, sz);
        for (int t = from; t + 1 < T; t += 2) { for (int i = 0; i < 2; i++) { memcpy(res[i], in[t + i], 32768); memcpy(e[i], em[t + i], 8192); } AT(t); int rc = split ? sc3_chain_run_pair(c, 0, 3, (uint32_t)t, &at) : sc3_chain_run_pair(c, 0, NL, (uint32_t)t, &at); if (split && !rc) rc = sc3_chain_run_pair(c, 3, NL - 3, (uint32_t)t, &at);
            CK(!rc && at == NL - 1, "pair rc %d at %u", rc, at); for (int i = 0; i < 2; i++) CK(!memcmp(res[i], one[t + i], 32768), "moe %d split %d: residual of token %d differs", pair_ok, split, t + i); const uint32_t *tk = (const uint32_t *)(S + SC3_CHAIN_TICKS_OFF(h)); CK(tk[0] && tk[2] && tk[6] && !tk[7], "ticks"); }
        TAPS((uint32_t)from, (T - (uint32_t)from) / 2 * 2, "pairs");
        CK(!memcmp(ST, from ? odd : end, stz), "moe %d split %d from %d: saved state differs", pair_ok, split, from); }
    CK(!want_quiet, "indexer ran with scores"); pair_ok = 1;
    for (int k = 0; k < 2; k++) for (int l = 0; l < NL; l++) { memcpy(ST, aft, stz); for (int i = 0; i < 2; i++) memcpy(res[i], in[1 + i], 32768); res[k][4097] = NAN; const int rc = sc3_chain_run_pair(c, (uint32_t)l, NL - (uint32_t)l, 1, &at); CK(rc == -55 && (l == 1 || (at == (uint32_t)l && !memcmp(ST, aft, stz))), "NaN in token %d, layer %d: rc %d at %u", k, l, rc, at); }
    /* a block input that is not finite although the residual is must not reach an attention cache */
    for (int l = 3; l < NL; l += 4) for (int k = 0; k < 2; k++) { memcpy(ST, aft, stz); for (int i = 0; i < 2; i++) memcpy(res[i], in[1 + i], 32768); res[k][77] = 12345.f; const int rc = sc3_chain_run_pair(c, (uint32_t)l, 1, 1, &at); CK(rc == -55 && !memcmp(ST, aft, stz), "infinite input of token %d at layer %d: rc %d", k, l, rc); }
    struct sc3_req r = { .token = 0, .pos = 98 }; CK(sc3_chain_check_pair(c, &r, NL, 1) == SC3_ST_OK, "last pair refused"); r.pos = 99; CK(sc3_chain_check_pair(c, &r, NL, 1) == SC3_ST_POS_RANGE, "pair past the end accepted"); CK(sc3_chain_check_pair(c, &r, 3, 1) == SC3_ST_OK, "layers without positions refused"); r.R = 1; CK(sc3_chain_check_pair(c, &r, 3, 1) == SC3_ST_BAD_ARG, "R accepted"); r.R = 0; h->vocab = 2000000; CK(sc3_chain_check_pair(c, &r, 3, 1) == SC3_ST_BAD_ARG && sc3_chain_check_pair(c, &r, 3, 0) == SC3_ST_OK, "scores without room accepted");
#ifdef SC3_DFLASH2 /* batches: across the ring's end, and longer than the ring */
    { static __fp16 bx[2300][2048]; memset(wrote, 0, sizeof wrote); for (int t = 0; t < 2300; t++) for (int i = 0; i < 2048; i++) bx[t][i] = (__fp16)(t + i % 7 * .125f);
      const uint32_t cs[3][2] = { { 2040, 20 }, { 5000, 1 }, { 777, 2300 } }; for (int q = 0; q < 3; q++) for (uint32_t k = 0; k < 5; k += 3) { CK(!sc3_df2_tap_batch(c, k, cs[q][0], cs[q][1], bx[0]), "batch"); uint32_t n = 0;
          for (uint32_t t = 0; t < cs[q][1]; t++) if (t + 2048 >= cs[q][1]) { const uint32_t p = (cs[q][0] + t) % 2048; const __fp16 *y = (const __fp16 *)df2_at + ((size_t)p * 5 + k) * 2048; CK(!memcmp(y, bx[t], 4096) && wrote[p][k] == 1, "batch of %u at %u: token %u", cs[q][1], cs[q][0], t); n++; }
          for (int p = 0; p < 2048; p++) for (int j = 0; j < 5; j++) n -= wrote[p][j]; CK(!n, "batch of %u at %u: other rows written", cs[q][1], cs[q][0]); memset(wrote, 0, sizeof wrote); } }
#endif
    printf("%s fails=%d\n", fails ? "FAIL" : "PASS", fails); return fails != 0; }
