/* The expert step's vector parts one by one against plain C: turning the inputs, the choice with its softmax and gate, silu, storing, adding up. See shares.sh. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_moe.h"
/* transfers deliver junk first, and the data when waited for */
static struct { uint8_t *d; const uint8_t *s; uint32_t n, ss, ds, c; } fq[256]; static uint32_t moved, dry;
static int copy2(dma_ring *r, dma_addr_t d, dma_addr_t s, uint32_t n, uint32_t ss, uint32_t ds, uint32_t c) { if (ss >> 24 || ds >> 24 || c >> 16 || !c) { printf("FAIL a stride or count that does not fit\n"); exit(1); } if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) return 0; const uint32_t k = r->push_idx & 255;
    fq[k].d = (uint8_t *)(uintptr_t)d; fq[k].s = (const uint8_t *)(uintptr_t)s; fq[k].n = n; fq[k].ss = ss; fq[k].ds = ds; fq[k].c = c; for (uint32_t i = 0; i < c && !dry; i++) memset(fq[k].d + i * ds, 0x7D, n); moved++; r->push_idx = (r->push_idx + 1) & r->idx_mask; return 1; }
static int pop_done(dma_ring *r) { if (r->push_idx == r->pop_idx) { printf("FAIL waiting with nothing queued\n"); exit(1); } const uint32_t k = r->pop_idx & 255; for (uint32_t i = 0; i < fq[k].c && !dry; i++) memcpy(fq[k].d + i * fq[k].ds, fq[k].s + i * fq[k].ss, fq[k].n); r->pop_idx = (r->pop_idx + 1) & r->idx_mask; return 1; }
#define gg_push2d copy2
#define gg_pop_timeout(r, t) pop_done(r)
#include "sc3_pp_moe.c"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
#define A __attribute__((aligned(4096)))
#define T 75u /* tokens: 11, 10 or 11 a thread, so groups of four and a rest */
static uint8_t vt[SC3_PPM_VTCM + 128] A, ringm[32768] A; static float gv[2048] A; static __fp16 x[T * 2048] A, y[T * 2048 + 64] A, rows[9 * T * 2048] A; static uint32_t list[9 * T] A, where[9 * T] A, ids[8 * T + 32] A; static float wgt[8 * T + 32] A, shw[T + 32] A; static struct sc3_ppm_pass ps[SC3_PPM_MAX_PASS(T)]; static struct sc3_ppm o; static dma_ring *R;
static uint32_t seed = SEED; static uint32_t rnd(void) { return (seed = seed * 1103515245u + 12345u) >> 12; }
#define hf(u) (((union { uint16_t b; __fp16 f; }){ .b = (uint16_t)(u) }).f)
static uint32_t small_(void) { const uint32_t k = rnd(); return 0x2800u + k % 0x1800u + (k >> 14 & 1u) * 0x8000u; } /* 0.03 to 2, both signs */
#define small() hf(small_())
static double mx(double a, double b) { return b != b || a != a ? 1e9 : fmax(a, b); } /* fmax drops what is not a number */
static int fails; static void say(const char *n, int bad, double worst) { printf("%-7s %s, worst error %.1e\n", n, bad ? "FAIL" : "good", worst); fflush(stdout); fails += bad != 0; }
static void all(int (*f)(uint32_t)) { for (uint32_t i = 0; i < SC3_PPM_HVX; i++) { const uint32_t t = i * 3u % SC3_PPM_HVX; const int rc = f(t); if (rc) { printf("FAIL rc %d\n", rc); exit(1); } if (pop_to(&o, R, t, o.th[t].pushed)) exit(1); } }
static int f_load(uint32_t t) { return load_rows(&o, R, 1, t); } static int f_turn(uint32_t t) { turn_share(&o, 1, t); return 0; } static int f_route(uint32_t t) { return route_share(&o, 0, t); } static int f_hid(uint32_t t) { hidden_share(&o, 0, t); return 0; }
static int f_out(uint32_t t) { for (uint32_t j = 0; j < 4; j++) { const int rc = out_share(&o, R, 1, j, t); if (rc) return rc; } return 0; } static int f_sum(uint32_t t) { return sum_share(&o, R, t); }
/* an element of a tile: rows in pairs, the two rows' values side by side */
static uint32_t at(uint32_t tile, uint32_t r, uint32_t c) { return tile * 1024u + r / 2u * 64u + 2u * c + (r & 1u); }
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; R = gg_ring_init(ringm, 256); int bad = 0; double worst = 0;
    o.vtcm = vt; o.M = T; o.n_exp = 256; o.gate_vec = gv; o.x = x; o.y = y; o.rows = rows; o.list = list; o.where = where; o.ids = ids; o.wgt = wgt; o.shw = shw; o.pass = ps; o.np = 2; memset(vt + SC3_PPM_VTCM, 0xA5, 128);
    for (uint32_t i = 0; i < T * 2048; i++) x[i] = small(); for (uint32_t i = 0; i < 2048; i++) gv[i] = (float)small() * 0.0237f; for (uint32_t i = 0; i < 9 * T; i++) list[i] = (i * 7u + 3u) % T;
    /* inputs: pass 1 has 43 tokens from place 5 of the list, in rising order with gaps */
    for (uint32_t i = 0; i < 43; i++) list[5 + i] = i * 7u / 4u;
    ps[0] = (struct sc3_ppm_pass){ 0, 0, 5 }; ps[1] = (struct sc3_ppm_pass){ 1, 5, 43 }; memset(vt + SC3_PPM_ACT_B, 0x7D, 64u * 4096u); all(f_load); all(f_turn); { const __fp16 *a = (const __fp16 *)(vt + SC3_PPM_ACT_B);
        for (uint32_t r = 0; r < 64u; r++) for (uint32_t k = 0; k < 2048; k += 1 + (r & 1) * 2) { const __fp16 e = r < 43 ? x[(size_t)list[5 + r] * 2048 + k] : 0; if (memcmp(&a[at(r / 32u * 64u + k / 32u, r % 32u, k % 32u)], &e, 2)) bad++; } } say("turn", bad || moved != 22, moved); /* 43 tokens in 22 transfers */ ps[1].n = T;
    /* choice: scores of many ties, of few, and of large ones */
    { __fp16 *l = (__fp16 *)(vt + SC3_PPM_LOG); static __fp16 sc[T][256]; bad = 0; worst = 0; double ws = 0; memset(ids, 0x7E, sizeof ids); memset(wgt, 0x7E, sizeof wgt); memset(shw, 0x7E, sizeof shw);
        for (uint32_t t = 0; t < T; t++) for (uint32_t i = 0; i < 256; i++) { const uint32_t k = rnd(); sc[t][i] = t % 3 == 0 ? (__fp16)((int)(k % 21) - 10) * 0.25f : t % 3 == 1 ? small() : hf(0x4000u + k % 0x3000u + (k >> 14 & 1u) * 0x8000u); l[at(t / 32u * 8u + i / 32u, t % 32u, i % 32u)] = sc[t][i]; }
        all(f_route);
        for (uint32_t t = 0; t < T; t++) { uint8_t used[256] = { 0 }; double e[8], s = 0, dot = 0; for (int k = 0; k < 8; k++) { int b = -1; for (int i = 0; i < 256; i++) if (!used[i] && (b < 0 || sc[t][i] > sc[t][b])) b = i; used[b] = 1; if (ids[t * 8 + k] != (uint32_t)b) bad++; e[k] = exp((double)sc[t][b] - (double)sc[t][ids[t * 8]]); s += e[k]; }
            for (int k = 0; k < 8; k++) worst = mx(worst, fabs(wgt[t * 8 + k] - e[k] / s)); if (t % 3 == 1) continue; for (int i = 0; i < 2048; i++) dot += (double)x[t * 2048 + i] * gv[i]; ws = mx(ws, fabs(shw[t] - 1 / (1 + exp(-dot)))); }
        for (int i = 0; i < 32; i++) if (ids[8 * T + i] != 0x7E7E7E7Eu || memcmp(&wgt[8 * T + i], &ids[8 * T], 4) || memcmp(&shw[T + i], &ids[8 * T], 4)) bad++; /* nothing past the end */
        say("choice", bad || !(worst < 2e-6), worst); say("gate", !(ws < 1.2e-4), ws); /* half a step of a half at 0.5, which is how the sum takes it */
        l[at((T - 1) / 32u * 8u + 1, (T - 1) % 32u, 5)] = hf(0x7C00u); int rc = 0; for (uint32_t t = 0; t < SC3_PPM_HVX; t++) if (route_share(&o, 0, t) == -55) rc++; say("refuse", rc != 1, rc); }
    /* silu: gates from all of the halves, one in 7 of 49,152 products */
    { __fp16 *g = (__fp16 *)(vt + SC3_PPM_G), *u = (__fp16 *)(vt + SC3_PPM_U), *h = (__fp16 *)(vt + SC3_PPM_HID); ps[0].n = T; gate_table(vt + SC3_PPM_TAB); bad = 0; worst = 0;
        for (uint32_t i = 0; i < 4 * 32768; i++) { uint16_t v = (uint16_t)(i * 40503u + (i >> 16)); if ((v & 0x7C00) == 0x7C00) v ^= 0x4000; g[i] = hf(v); u[i] = small(); } memset(h, 0x7E, 48 * 2048); all(f_hid);
        for (uint32_t n = 0; n < 16; n++) for (uint32_t m = 0; m < 3; m++) for (uint32_t i = 0; i < 1024; i += 7) { const uint32_t q = (n / 4u * 32u + m * 4u + n % 4u) * 1024u + i; const double a = g[q], w = u[q], e = a / (1 + exp(-a)) * w, d = fabs(h[(m * 16 + n) * 1024 + i] - e); if (fabs(e) > 60000) continue; worst = mx(worst, d / (1e-3 * fabs(e) + 2.8e-3 * fabs(w) + 1e-7)); }
        say("silu, share of what is allowed", !(worst < 1), worst); } /* 1e-3 of the result, and 2.8e-3 of the factor: silu(-8) is taken as 0 */
    /* storing: rows of pass 1 */
    { const __fp16 *s = (const __fp16 *)(vt + SC3_PPM_OUT); for (uint32_t i = 0; i < 4 * SC3_PPM_OUT_B / 2; i += 1024) for (int k = 0; k < 1024; k++) ((__fp16 *)(vt + SC3_PPM_OUT))[i + k] = hf(0x3000u + (i / 1024 * 37 + k) % 0x0C00u); memset(rows, 0x7E, sizeof rows); all(f_out); bad = 0; uint16_t e7 = 0x7E7E;
        for (uint32_t t = 0; t < T; t++) for (uint32_t k = 0; k < 2048; k++) if (memcmp(&rows[(5 + t) * 2048 + k], &s[k / 512u * (SC3_PPM_OUT_B / 2) + at(t / 32u * 16u + k % 512u / 32u, t % 32u, k % 32u)], 2)) bad++;
        for (uint32_t k = 0; k < 2048; k++) if (memcmp(&rows[4 * 2048 + k], &e7, 2) || memcmp(&rows[(5 + T) * 2048 + k], &e7, 2)) bad++; say("store", bad, bad); }
    /* adding up: real lists of 75 tokens from 24 experts, 10 or 11 tokens a thread */
    { o.M = T; o.n_exp = 24; for (uint32_t t = 0; t < T; t++) { uint8_t used[24] = { 0 }; for (int k = 0; k < 8; k++) { uint32_t e; do e = rnd() * (rnd() & 7u) / 7u % 24u; while (used[e]); used[e] = 1; ids[t * 8 + k] = e; wgt[t * 8 + k] = expf(-(float)(rnd() % 1000) / 90); } shw[t] = (rnd() % 1000) / 1000.0f; }
      if (sort_all(&o)) return 1; static uint32_t pl[9 * T]; memcpy(pl, where, sizeof pl); for (uint32_t i = 0; i < 9 * T * 2048; i++) rows[i] = small(); memset(y, 0x7E, sizeof y); memset(o.th, 0, sizeof o.th); const uint32_t m0 = moved; all(f_sum); worst = 0; bad = 0;
        for (uint32_t t = 0; t < T; t++) { double n = 0, d = 0; for (uint32_t i = t % 11; i < 2048; i += 11) { double e = 0; for (int k = 0; k < 9; k++) e += (double)rows[pl[t * 9 + k] * 2048 + i] * (k < 8 ? wgt[t * 8 + k] : shw[t]); n += (y[t * 2048 + i] - e) * (y[t * 2048 + i] - e); d += e * e; } worst = mx(worst, sqrt(n / d)); }
        for (int i = 0; i < 64; i++) if (((uint16_t *)y)[T * 2048 + i] != 0x7E7E) bad++; say("sum", bad || !(worst < 6e-4), worst); /* weights and results are rounded to halves, 2.4e-4 each at worst */ printf("transfers a token when adding up: %.2f\n", (double)(moved - m0) / T); }
    /* rows far apart, as with 4,096 tokens: only what is asked for, no data */
    { static uint32_t ord[64]; uint8_t pos[64]; bad = 0; dry = 1; uint32_t pair = 0; memset(o.th, 0, sizeof o.th); for (int q = 0; q < 200; q++) { uint32_t p = rnd() % 900u; const uint32_t g = 1u + rnd() % 8u, n = g * 8u; for (uint32_t i = 0; i < n; i++) { ord[i] = p << 6 | (i * 11u + 3u) % n; /* the tokens in any order */ p += 1u + (rnd() % 4u ? rnd() % 700u : 3900u + rnd() % 400u); if (rnd() % 5u == 0) p = (p + 15u) & ~15u; }
            const uint32_t a = R->push_idx; if (load_group(&o, R, 0, ord, g, 77u, vt, pos)) return 1; uint32_t k = a, i = 0; for (; k != R->push_idx; k = (k + 1) & R->idx_mask) for (uint32_t c = 0; c < fq[k].c; c++, i++) { const uint32_t w = i < n ? ord[i] >> 6 : 77u + i - n; pair += c == 1 && i < n; if (fq[k].d + c * fq[k].ds != vt + i * 4096u || fq[k].s + (size_t)c * fq[k].ss != (const uint8_t *)(rows + (size_t)w * 2048u) || fq[k].n != 4096u || (i < n && pos[ord[i] & 63u] != i)) { if (!bad++) printf("first wrong row: %u of %u, place %u, to %ld, from %ld, position %u\n", i, n, w, (long)(fq[k].d + c * fq[k].ds - vt) / 4096, (long)((uintptr_t)fq[k].s + c * fq[k].ss - (uintptr_t)rows) / 4096, i < n ? pos[ord[i] & 63u] : 0); } }
            if (i != n + g) bad++; pop_to(&o, R, 0, o.th[0].pushed); } dry = 0; say("far", bad || pair < 2000, pair); }
    for (int i = 0; i < 128; i++) if (vt[SC3_PPM_VTCM + i] != 0xA5) fails++;
    printf("%s\n", fails ? "FAIL" : "PASS"); return fails != 0; }
