/* The attention's cached rows shared out among the threads (sc3_qwen4_fa_rows.c), one thread after the other in the simulator, against a plain recomputation in double, and beside
 * the older code's error. usage: PART: 0 few rows, 1 a long list, 2 a list in pools, 3 all rows of a long text, 4 scores that are not finite, 5 one very large value, 6 one list and 129 rows;
 * 9: cycles of one thread with the simulator's cache timing, old and new */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_qwen4_fa.h"
#include "sc3_quasar_attn_ref.h"
enum { CAP = 4096, NT = 8, STRIDE = 0x10000 };
#define AL __attribute__((aligned(128)))
static float q[4096] AL, gate[8192] AL, p0[4096] AL, g0[4096] AL, p1[4096] AL, g1[4096] AL, p2[4096] AL, g2[4096] AL;
static uint8_t K[2 * CAP * 288 + 128] AL, V[2 * CAP * 288 + 128] AL, W[NT * STRIDE] AL; static uint32_t sel[2064];
static uint32_t sd = 7; static uint32_t next(void) { sd = sd * 1664525u + 1013904223u; return sd ^ sd >> 15; }
static float rnd(void) { sd = sd * 1664525u + 1013904223u; return ((int32_t)sd) / 2147483648.0f; }
static float gs(void) { return (rnd() + rnd() + rnd()) * 0.9f; }
static uint8_t *at(uint8_t *b, int kv, uint32_t t) { return b + ((size_t)kv * CAP + t) * 288u; }
static void pick(uint32_t n, uint32_t vis) { const uint32_t tail = vis % 4u, pools = vis / 4u; uint32_t left = (n - tail) / 4u, k = 0; for (uint32_t p = 0; p < pools && left; p++) if (next() % (pools - p) < left) { for (int i = 0; i < 4; i++) sel[k++] = p * 4u + i; left--; } for (uint32_t i = 0; i < tail; i++) sel[k++] = pools * 4u + i; }
static int bad;
static int rows(uint32_t n, const uint32_t *list, float *p, float *g) { int rc = 0; memset(W, 0x5A, sizeof W); for (uint32_t t = 0; t < NT; t++) { const int r = sc3_fa_rows_worker(q, K, V, n, CAP, 0.0625f, list, (struct sc3_fa_part *)(W + t * STRIDE), t, NT); if (r) rc = r; }
    if (rc) return rc; for (uint32_t t = 0; t < NT; t++) if ((rc = sc3_fa_rows_merge((const struct sc3_fa_part *)W, STRIDE, gate, p, g, t, NT)) != 0) return rc; return 0; }
static void one(const char *what, uint32_t n, const uint32_t *list) {
    memset(p1, 0x11, sizeof p1); memset(g1, 0x11, sizeof g1); int r0 = 0; const int r1 = rows(n, list, p1, g1), r2 = rows(n, list, p2, g2); double old = 0, new = 0, og = 0;
    for (uint32_t t = 0; t < NT; t++) r0 |= sc3_fa_opt_decode_worker(q, gate, K, V, n, CAP, 0.0625f, p0, g0, list, t, NT);
    for (int h = n > 1000u ? 3 : 0; h < 16; h += n > 1000u ? 9 : 1) { const int kv = h / 8; old = fmax(old, sc3_attn_ref_err(q + h * 256, at(K, kv, 0), at(V, kv, 0), list, n, 0.0625, p0 + h * 256)); new = fmax(new, sc3_attn_ref_err(q + h * 256, at(K, kv, 0), at(V, kv, 0), list, n, 0.0625, p1 + h * 256));
        double a = 0, b = 0; for (int i = 0; i < 256; i++) { const double y = p1[h * 256 + i] / (1.0 + exp(-(double)gate[h * 512 + 256 + i])), d = y - g1[h * 256 + i]; a += d * d; b += y * y; } og = fmax(og, sqrt(a / (b + 1e-300))); }
    const int same = !memcmp(p1, p2, sizeof p1) && !memcmp(g1, g2, sizeof g1), ok = !r0 && !r1 && !r2 && same && new < 1.5e-3 && og < 1e-5; printf("%s %s: %u rows, worst query: error %.2e (older code %.2e), gate %.1e; repeated: %s; rc %d %d\n", ok ? "PASS" : "FAIL", what, (unsigned)n, new, old, og, same ? "same bits" : "OTHER BITS", r0, r1); bad |= !ok;
}
int main(int ac, char **av) {
    setvbuf(stdout, NULL, _IONBF, 0); const int part = atoi(av[1]); SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
    for (int kv = 0; kv < 2; kv++) for (uint32_t t = 0; t < CAP; t++) for (int m = 0; m < 2; m++) { uint8_t *w = at(m ? V : K, kv, t); for (int i = 0; i < 64; i++) ((uint32_t *)w)[i] = next() & 0x7F7F7F7Fu; for (int i = 0; i < 256; i += 3) w[i] = (uint8_t)-(int8_t)w[i]; for (int g = 0; g < 8; g++) ((float *)(w + 256))[g] = (m ? 0.004f : 0.02f) * (1.1f + rnd()); }
    for (int i = 0; i < 8192; i++) gate[i] = gs() * 3; for (int i = 0; i < 4096; i++) q[i] = gs() * 1.5f;
    if (part == 0) { static const uint32_t n[9] = { 1, 4, 15, 16, 17, 33, 100, 128, 129 }; for (int i = 0; i < 9; i++) one("first rows", n[i], NULL); pick(20, 403); one("list", 20, sel); }
    if (part == 6) { pick(20, 403); one("list", 20, sel); one("first rows", 129, NULL); } /* short, for the faults */
    if (part == 1) { pick(2051, 3999); one("list", 2051, sel); } if (part == 2) { pick(2048, 2304); one("dense list", 2048, sel); } if (part == 3) one("all rows", 2051, NULL);
    if (part == 4) { static const uint32_t r[4] = { 0, 17, 1000, 2050 }; for (int i = 0; i < 4; i++) for (int kv = 0; kv < 2; kv++) { float *s = (float *)(at(K, kv, r[i]) + 256 + 4 * (i * 2 + kv)), o = *s; *s = i & 1 ? INFINITY : NAN; const int rc = rows(2051, NULL, p1, g1); *s = o; printf("%s row %u of head %d not finite: rc %d\n", rc == -55 ? "PASS" : "FAIL", (unsigned)r[i], kv, rc); bad |= rc != -55; } one("after it", 200, NULL); }
    if (part == 5) { float *s = (float *)(at(V, 0, 3) + 256); for (int g = 0; g < 8; g++) s[g] *= 5000.0f; s = (float *)(at(V, 1, 40) + 256); for (int g = 0; g < 8; g++) s[g] *= 1e-4f; one("one large and one tiny value row", 600, NULL); }
    if (part == 9) { const uint32_t n = 1024; uint8_t *junk = memalign(4096, 2u << 20); memset(junk, 1, 2u << 20); unsigned long long t0 = hexagon_sim_read_pcycles(); int r = sc3_fa_opt_decode_worker(q, gate, K, V, n, CAP, 0.0625f, p0, g0, NULL, 0, NT); unsigned long long t1 = hexagon_sim_read_pcycles(); memset(junk, 2, 2u << 20); unsigned long long t2 = hexagon_sim_read_pcycles(); r |= sc3_fa_rows_worker(q, K, V, n, CAP, 0.0625f, NULL, (struct sc3_fa_part *)W, 0, NT); unsigned long long t3 = hexagon_sim_read_pcycles(); r |= sc3_fa_rows_merge((const struct sc3_fa_part *)W, STRIDE, gate, p1, g1, 0, NT); unsigned long long t4 = hexagon_sim_read_pcycles();
        printf("CYC rc=%d, thread 0 of 8, %u rows: old %llu (%.0f a row), new %llu (%.0f a row and key/value head it serves), merge %llu; new all / old %.2f\n", r, (unsigned)n, t1 - t0, (double)(t1 - t0) / n, t3 - t2, (double)(t3 - t2) / (2.0 * n / NT), t4 - t3, (double)(t4 - t2) / (t1 - t0)); return r != 0; }
    printf("%s\n", bad ? "FAIL" : "ALL PASS"); return bad;
}
