/* The engram step for two tokens per request against one at a time, byte for byte, with the engine's control code: residuals and the whole history
 * after 12 tokens in pairs, starting at token 0 and at token 1 (every place of the ring of 9 comes up in both roles), then refusals.
 * The two matrices are a quick stand-in; their kernels are tested by sim-test/qk/run2.sh. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_session_layout.h"
#include "sc3_qwen4_ple.h"
#undef SC3_S_PTR
#define SC3_S_PTR(c, off) ((c)->s_base + (off))
#undef SC3_P3_NWORKERS
#define SC3_P3_NWORKERS 7u
#define A __attribute__((aligned(4096)))
struct sc3_p3_job { uint32_t job_kind; };
struct sc3_ctx { struct sc3_header *hdr; struct sc3_p3_job p3_job; atomic_int pool_done, pool_bad, pool_gen; void *ring; uint32_t nth; uint8_t *s_base, *w_base, *arena_base[4]; struct sc3_ple2 ple2; };
static int seen_gen; static int sc3_tok_share(struct sc3_ctx *c, uint32_t kind, void *r, uint32_t tid) { if (kind != 36u) return -99; sc3_ple2_share(&c->ple2, tid); return 0; }
static int sc3_main_hvx_enter(struct sc3_ctx *c) { const int g = atomic_load(&c->pool_gen); if (g == seen_gen) return 0; seen_gen = g; for (int t = 6; t >= 0; t--) { const int rc = sc3_tok_share(c, c->p3_job.job_kind, 0, t); if (rc) atomic_store(&c->pool_bad, rc); atomic_fetch_add(&c->pool_done, 1); } return 0; }
static void sc3_main_hvx_exit(struct sc3_ctx *c) {} static unsigned long long qt; static unsigned long long HAP_perf_get_qtimer_count(void) { return qt += 1000000ull; }
static int sc3_qk_two_ok(uint32_t m) { return 0; }
static int sess_gemv_qk2(struct sc3_ctx *c, const struct sc3_desc *d, const float *x, const float *x2, float *o, float *o2, void *t, void *t2) { return -98; }
static int sess_gemv(struct sc3_ctx *c, uint32_t i, const float *x, const float *resid, float *out, uint32_t *asc, int alone, int reuse) { const struct sc3_desc *d = &c->hdr->desc[i]; uint32_t h = 77u + i * 1000003u; for (uint32_t r = 0; r < d->R; r++) { h = h * 1664525u + 1013904223u; out[r] = x[h >> 21] * .7f - x[(h >> 9) & 2047u] * .4f; } return 0; }
#include "engine_ple.h"
static uint32_t s = 2654435769u; static float rf(void) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return ((s >> 8) / 16777216.f - .5f) * 2; }
#define N 12
static uint8_t w0[65536] A, wt[262144] A, st[SC3_PLE_STATE_BYTES + 4096] A, sb[5u << 20] A, after1[SC3_PLE_STATE_BYTES], end_[SC3_PLE_STATE_BYTES], odd[SC3_PLE_STATE_BYTES], keep[SC3_PLE_STATE_BYTES]; static struct sc3_header hd A; static struct sc3_ctx ctx;
static float emb[N][2048], in[N][8192], out[N][8192]; static int fails;
#define CK(c_, ...) do { if (!(c_)) { fails++; printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; struct sc3_ctx *c = &ctx; c->hdr = &hd; c->nth = 8; c->s_base = sb; c->w_base = w0; c->arena_base[0] = w0; c->arena_base[1] = wt; c->arena_base[2] = st;
  hd.ple_off = 1024; hd.kv_k_off = 0; hd.desc[0] = (struct sc3_desc){ .R = 8192, .K = 2048 }; hd.desc[1] = (struct sc3_desc){ .R = 2048, .K = 2048 }; struct sc3_ple *p = (struct sc3_ple *)(w0 + 1024); const float eps = 1e-6f;
  *p = (struct sc3_ple){ .key_desc = 0, .value_desc = 1, .arena = 1, .norm_key_off = 0, .norm_query_off = 32768, .norm_conv_off = 65536, .conv_off = 98304, .state_arena = 2, .state_off = 128 }; memcpy(&p->eps_bits, &eps, 4);
  for (int i = 0; i < 24576; i++) ((float *)wt)[i] = 1 + .3f * rf(); for (int i = 0; i < 32768; i++) ((float *)(wt + 98304))[i] = .5f * rf();
  for (int t = 0; t < N; t++) { for (int i = 0; i < 2048; i++) emb[t][i] = rf(); for (int i = 0; i < 8192; i++) in[t][i] = 3 * rf(); }
  float *res[2] = { (float *)(sb + SC3_HC_RES_OFF(&hd)), (float *)(sb + SC3_HC_TOK_OFF(&hd)) }, *e[2] = { (float *)(sb + SC3_PLE_IN_OFF(&hd)), (float *)(sb + SC3_PLE_IN2_OFF(&hd)) }; uint8_t *h = st + 128; uint64_t one = 0, two = 0, t0;
  for (int t = 0; t < N; t++) { memcpy(res[0], in[t], 32768); memcpy(e[0], emb[t], 8192); t0 = hexagon_sim_read_pcycles(); int rc = sc3_ple_run(c); one += hexagon_sim_read_pcycles() - t0; CK(!rc, "one-token rc %d", rc); memcpy(out[t], res[0], 32768); if (!t) memcpy(after1, h, sizeof after1); if (t == N - 2) memcpy(odd, h, sizeof odd); }
  memcpy(end_, h, sizeof end_); int moved = 0; for (int i = 0; i < 8192; i++) moved += out[N - 2][i] != in[N - 2][i] && isfinite(out[N - 2][i]); CK(moved > 8000, "one-token step changed only %d values", moved);
  for (int from = 0; from < 2; from++) { if (from) memcpy(h, after1, sizeof after1); else memset(h, 0, sizeof after1);
    for (int t = from; t + 1 < N; t += 2) { for (int i = 0; i < 2; i++) { memcpy(res[i], in[t + i], 32768); memcpy(e[i], emb[t + i], 8192); } t0 = hexagon_sim_read_pcycles(); int rc = sc3_ple_run_pair(c); two += hexagon_sim_read_pcycles() - t0; CK(!rc, "pair rc %d", rc); for (int i = 0; i < 2; i++) CK(!memcmp(res[i], out[t + i], 32768), "pair at %d: residual of token %d differs", t, i); }
    CK(!memcmp(h, from ? odd : end_, sizeof end_), "history differs, pairs from %d", from); }
  memcpy(h, after1, sizeof after1); memcpy(keep, h, sizeof keep); static float kr[2][8192];
  for (int k = 0; k < 6; k++) { for (int i = 0; i < 2; i++) { memcpy(res[i], in[1 + i], 32768); memcpy(e[i], emb[1 + i], 8192); } if (k < 2) for (int i = 0; i < 2048; i++) e[k][i] = i & 1 ? NAN : e[k][i]; else if (k < 4) res[k - 2][5000] = NAN; else res[k - 4][8191] = INFINITY; for (int i = 0; i < 2; i++) memcpy(kr[i], res[i], 32768);
    const int rc = sc3_ple_run_pair(c); CK(rc == -55, "bad input %d gave %d", k, rc); CK(!memcmp(h, keep, sizeof keep) && !memcmp(kr[0], res[0], 32768) && !memcmp(kr[1], res[1], 32768), "bad input %d changed something", k); }
  for (int i = 0; i < 2; i++) { memcpy(res[i], in[1 + i], 32768); memcpy(e[i], emb[1 + i], 8192); } CK(!sc3_ple_run_pair(c) && !memcmp(res[0], out[1], 32768) && !memcmp(res[1], out[2], 32768), "wrong after a refusal");
  printf("cycles per step, matrices included: one token %llu, two tokens %llu (all threads in turn)\n%s fails=%d\n", (unsigned long long)one / N / 3, (unsigned long long)two / (N - 1) / 3, fails ? "FAIL" : "PASS", fails); return fails != 0; }
