/* The output layer of a draft in few large slices (SC3_FEW_SLICE) against slices of 12,288 outputs: the engine's own loop (sc3_pp_head.inc) and sc3_pp_mat_few.inc, eight threads by turns, products of the
 * matrix unit in software. Every byte of the scores must be the same. slice.sh puts main.c's threads, transfers and products in front of this file (all up to its "early_n"). */
#include <stddef.h>
#include "sc3_session_layout.h"
#undef SC3_S_PTR
#define SC3_S_PTR(c, off) ((c)->s_base + (off))
#define VOCAB (36864u + 9472u) /* a large slice and a rest */
struct sc3_ctx { const struct sc3_header *hdr; uint8_t *s_base, *w_base, *vtcm_base; uint32_t vtcm_size, pxf_on, last_act_mode; uint64_t pp_ticks[1]; };
static struct sc3_ppx *const pp_ = &o.u.mat; static struct sc3_pxf *const pf_ = &o.few; /* where main.c's transfers look for them */
#define ppx_ (*pp_)
#define pxf_ (*pf_)
static uint8_t *weights; static uint32_t phases, order, tokens, at_token;
static int sc3_moe_slice_va(struct sc3_ctx *c, const struct sc3_desc *d, uint64_t extra, uint64_t *va) { *va = (uintptr_t)weights + extra; return 0; }
static int sc3_hc_mix(struct sc3_ctx *c, const struct sc3_hc_site *s, const float *res, float *one) { at_token = (uint32_t)(((uintptr_t)res - 4096u) / 32768u); return 0; }
static int sc3_main_hvx_enter(struct sc3_ctx *c) { return 0; } static void sc3_main_hvx_exit(struct sc3_ctx *c) {}
static void my_to_hf(__fp16 *d, const float *s) { copy(d, x + at_token * 2048u, 4096u); }
static int sc3_tok_phase(struct sc3_ctx *c, uint32_t kind) {
    if (kind != 52u || !c->pxf_on) { printf("FAIL the phase\n"); exit(1); } fill(vt, 0xA5, VT); MM = tokens; k_ = 1; phases++; uint32_t done = 0, idle = 0; int last = 7, moved = 0;
    for (uint32_t n = 0; done != 255u; n++) { const int t = pick(order, n, last, moved); if (done >> t & 1) { moved = 0; last = t; if (++idle > 100000) break; continue; } turn = last = t; const int rc = sc3_pxf_poll(&pxf_, R[t], t); if (rc < 0) return rc; moved = rc == 1; idle = moved ? 0 : idle + 1; if (rc == 2) done |= 1u << t; if (idle > 100000) break; }
    if (done != 255u) { printf("FAIL no thread can go on\n"); exit(1); } for (int i = 0; i < 8; i++) if (R[i]->push_idx != R[i]->pop_idx) { printf("FAIL transfers left\n"); exit(1); } return 0; }
#include "head_code.inc"
static uint8_t big[(size_t)VOCAB / 32u * SB + 128] A; static __fp16 out[2][8 * VOCAB + 64] A; static uint8_t area[8192 + SC3_PP_BYTES(512, 0)] A;
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); const uint32_t *h = (const uint32_t *)kase; const uint8_t *p = kase + 128; int fails = 0;
    if (h[2] != SB) { printf("FAIL the test was built for %u bytes a strip, not %u\n", (unsigned)SB, (unsigned)h[2]); return 1; }
    for (uint32_t s = 0; s < VOCAB / 32u; s++) copy(big + (size_t)s * SB, p + (size_t)((s * 7u + s / 384u) % 384u) * SB, SB); weights = big; /* no slice is like the one before */
    copy(x, p + ((384 * h[2] + 127) & ~127u) + ((64 * h[3] + 127) & ~127u) + 262144 + 131072 + 256 + 512 + sizeof ring[0] + sizeof state[0], sizeof x);
    static struct sc3_header hdr; static struct sc3_ctx c; const uint32_t cap = 512u; hdr.ma_flags = SC3_MA_FLAG_HEAD; hdr.vocab = VOCAB; hdr.desc[0].K = 2048; hdr.desc[0].R = VOCAB; hdr.desc[0].mode = h[0]; c.hdr = &hdr; c.vtcm_base = vt; c.vtcm_size = VT; c.w_base = c.s_base = area;
    static const int todo[][2] = { TODO };
    for (unsigned i = 0; i < sizeof todo / sizeof todo[0]; i++) { const uint32_t M = tokens = todo[i][0]; uint32_t n[2]; order = todo[i][1]; const size_t bytes = (size_t)M * VOCAB * 2u; __fp16 *y = (__fp16 *)(area + sc3_pp_head_off(&hdr, cap)); if (!sc3_pp_head_ok(&c, M, cap, hdr.chain_n)) { printf("FAIL refused\n"); return 1; }
        for (int k = 0; k < 2; k++) { sc3_few_off = k ? 0u : SC3_FEW_SLICE; phases = 0; fill(y, 0x7E, bytes); rs = 77 + i; const int rc = sc3_pp_head_run(&c, (const float *)4096, M, cap); if (rc) { printf("FAIL %u tokens: %d\n", (unsigned)M, rc); return 1; } copy(out[k], y, bytes); n[k] = phases; }
        size_t j = 0; const uint8_t *a = (const uint8_t *)out[0], *b = (const uint8_t *)out[1]; while (j < bytes && a[j] == b[j]) j++; double sum = 0; for (uint32_t q = 0; q < M * VOCAB; q += 97) sum += (double)out[1][q] * out[1][q];
        const int bad = j < bytes || n[0] != 4u || n[1] != 2u || !(sum > 0 && sum < 1e12); fails += bad; if (j < bytes) printf("FAIL %u tokens, order %u: score %u of token %u\n", (unsigned)M, (unsigned)order, (unsigned)(j / 2u % VOCAB), (unsigned)(j / 2u / VOCAB));
        for (int q = 0; q < 128; q++) if (vt[VT + q]) { printf("FAIL wrote past VTCM\n"); fails++; break; } printf("%u tokens, order %u: %u and %u slices: %s\n", (unsigned)M, (unsigned)order, (unsigned)n[0], (unsigned)n[1], bad ? "DIFFERENT" : "same"); }
    printf("%s\n", fails ? "FAIL" : "PASS"); return fails != 0; }
