/* On the host: the real sc3_chain_run with stand-in blocks, with the switch on and off. Everything that reads the residual must see the same numbers. argv: none. */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#define SC3_QWEN4_PLE 1
#define SC3_CHAIN_STAGES 8u
#define SC3_CHAIN_GDN 0u
#define SC3_CHAIN_FA 1u
#define SC3_CHAIN_F_PLE 1u
#define SC3_CHAIN_F_INDEXER 2u
#define SC3_HC_RES_OFF(h) 0u
#define SC3_HC_INJ_OFF(h) 64u
#define SC3_CHAIN_TICKS_OFF(h) 4096u
#define SC3_FA_WS_GATED_OFF 0u
#define SC3_S_PTR(c, off) ((c)->s + (off))
#define SC3_PF_MARK(x) ((void)0)
struct sc3_header { uint32_t chain_tab_off, hc_tab_off, raw_act_f32_off, raw_out_off, gdn_tab_off, qsa_tab_off, fa_tab_off, raw_act_off, kv_k_off; };
struct sc3_chain_layer { uint32_t kind, flags, hc_attn, hc_ffn, attn, moe; };
struct sc3_hc_site { uint32_t id; }; struct sc3_gdn_layer { uint32_t a; }; struct sc3_fa_layer { uint32_t a; }; struct sc3_qsa_layer { uint32_t a; };
struct sc3_ctx { const struct sc3_header *hdr; uint8_t *w_base, *s; const float *hc_y; };
static double seen[4096]; static int n_seen; static float *RES, *INJ, *Y;
static uint64_t HAP_perf_get_qtimer_count(void) { static uint64_t t; return ++t; }
static int sc3_main_hvx_enter(struct sc3_ctx *c) { return 0; } static void sc3_main_hvx_exit(struct sc3_ctx *c) {} static void sc3_lean_out(const void *p, size_t n) {}
static void sc3_hc_combine(float *res, const float *y, const float *inj) { res[0] += inj[0] * y[0]; }
static int sc3_hc_mix(struct sc3_ctx *c, const struct sc3_hc_site *h, const float *res, float *x) { if (c->hc_y) { sc3_hc_combine((float *)res, c->hc_y, INJ); c->hc_y = 0; } seen[n_seen++] = res[0]; x[0] = res[0] * .5f + h->id; INJ[0] = 1.f / (1.f + h->id); return 0; }
static int block(const float *x, float *y, float k) { y[0] = x[0] * .7f + k; return 0; }
static int sc3_ple_run(struct sc3_ctx *c) { seen[n_seen++] = RES[0]; RES[0] = RES[0] * 1.25f + 3.f; return 0; }
static int sc3_gdn_run_one_token(struct sc3_ctx *c, const struct sc3_gdn_layer *g, const float *x, float *y) { return block(x, y, 1.f); }
static int sc3_qsa_run_token(struct sc3_ctx *c, const struct sc3_qsa_layer *q, uint32_t pos, int a, const float *x, float *o) { return 0; }
static int sc3_fa_run_token(struct sc3_ctx *c, const struct sc3_fa_layer *g, uint32_t pos, const float *x, float *y) { return block(x, y, 2.f); }
static int sc3_moe_block(struct sc3_ctx *c, uint32_t l, uint32_t *n) { return block((float *)(c->s + c->hdr->raw_act_f32_off), Y, 3.f + l); }
#include "chain_run.h"
int main(void) { static struct sc3_header h = { 0, 2048, 256, 512, 3000, 3000, 3000, 1024, 0 }; static uint8_t w[65536] __attribute__((aligned(128))), s[65536] __attribute__((aligned(128))); struct sc3_ctx c = { &h, w, s, 0 };
  struct sc3_chain_layer *cl = (void *)w; struct sc3_hc_site *ht = (void *)(w + 2048); RES = (float *)s; INJ = (float *)(s + 64); Y = (float *)(s + 512); for (uint32_t i = 0; i < 12; i++) { cl[i] = (struct sc3_chain_layer){ i % 4 == 3, i == 2 ? 1u : i % 4 == 3 ? 2u : 0u, 2 * i, 2 * i + 1, i, i }; ht[2 * i].id = i; ht[2 * i + 1].id = i + 20; }
  for (uint32_t a = 0; a < 12; a++) for (uint32_t n = 1; a + n <= 12; n++) { uint32_t at; RES[0] = 1.f + a; n_seen = 0; int rc = sc3_chain_run(&c, a, n, 5, &at); printf("%u+%u rc %d res %.9g pending %d :", a, n, rc, RES[0], c.hc_y != 0); for (int i = 0; i < n_seen; i++) printf(" %.9g", seen[i]); printf("\n"); }
  return 0; }
