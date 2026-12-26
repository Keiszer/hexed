/* Hyper-connection kernels against the fp64 references of hc_ref.c, on the
 * library build's own object. argv[1] = 0 accuracy + instruction counts, 1 errors. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_qwen4_hc.h"
#ifdef SC3_QWEN4_HC_OPT
#define sc3_hc_down_worker sc3_hc_opt_down_worker
#define sc3_hc_up_worker sc3_hc_opt_up_worker
#define sc3_hc_down_finish sc3_hc_opt_down_finish
#endif
#define A __attribute__((aligned(4096)))
#define INC(n, f) asm(".section .rodata\n.p2align 12\n.globl " #n "\n" #n ":\n.incbin \"" f "\"\n.previous\n"); extern const uint8_t n[];
INC(site, SITE) INC(cases, CASES)
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; }
unsigned long long qurt_timer_get_ticks(void) { return 0; }
static uint8_t wdn[9 * 256 * 1152] A, wup[2228224] A, vt[8 * SC3_HC_VTCM_T] A, rm[8][16384] A;
static float gam[8192] A, res[8192] A, y[2048] A, u[8192] A, part[8 * 9 * 32] A, lo[256] A, gated[8192] A, gate[8192] A, x[2048] A, res0[8192] A;
static dma_ring *R[8]; static int fails;
static uint64_t stk[1024] __attribute__((aligned(128))); static volatile int stop;
/* The simulator has no user DMA: this hardware thread performs the queued transfers. */
static void dma_thread(void *p) { uint32_t at[8] = {0}; while (!stop) for (int i = 0; i < 8; i++) { dma_ring *r = R[i]; while (*(volatile uint32_t *)&r->push_idx != at[i]) {
    volatile dma_descriptor_2d *d = &r->desc[at[i]]; asm volatile("" ::: "memory"); unsigned n = d->row_size, rows = d->nrows_lo | ((unsigned)d->nrows_hi << 8); const uint8_t *s = (const uint8_t *)d->src; uint8_t *q = (uint8_t *)d->dst;

    for (unsigned k = 0; k < rows; k++, s += d->src_stride, q += d->dst_stride) { const uint64_t *a = (const uint64_t *)s; uint64_t *b = (uint64_t *)q; for (unsigned e = 0; e < n / 8; e++) b[e] = a[e]; }
    asm volatile("" ::: "memory"); d->done = 1; at[i] = (at[i] + 1) & r->idx_mask; } } thread_stop(); }
static double rel(const float *a, const float *r, int n) { double d = 0, s = 0; for (int i = 0; i < n; i++) { double e = (double)a[i] - r[i]; d += e * e; s += (double)r[i] * r[i]; } return sqrt(d / (s + 1e-300)); }
#define CK(c, ...) do { if (!(c)) { fails++; printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
static unsigned long long md, mu, mf, mc;
#define TM(m, e) do { uint64_t _t = hexagon_sim_read_pcycles(); e; _t = (hexagon_sim_read_pcycles() - _t) / 3; if (_t > m) m = _t; } while (0)
static struct sc3_hc_job J;
static int mix(float *w) { int rc = 0, e;
    for (int t = 7; t >= 0; t--) { TM(md, e = sc3_hc_down_worker(&J, R[t], vt + t * SC3_HC_VTCM_T, t)); rc |= e; }
    if (rc) return rc; TM(mf, e = sc3_hc_down_finish(&J, w)); if (e) return e;
    for (int t = 7; t >= 0; t--) { TM(mu, e = sc3_hc_up_worker(&J, R[t], vt + t * SC3_HC_VTCM_T, t)); rc |= e; }
    TM(mf, sc3_hc_up_finish(&J)); for (int t = 0; t < 8; t++) CK(R[t]->push_idx == R[t]->pop_idx, "dma left pending"); return rc; }
int main(int c, char **v) {
    int p = c > 1 ? atoi(v[1]) : 0; float w[4]; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
    for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); thread_create(dma_thread, stk + 1020, 1, 0);
    const uint32_t *h = (const uint32_t *)site; memcpy(gam, site + 32, 32768); memcpy(wdn, site + 32800, h[1]); memcpy(wup, site + 32800 + h[1], h[2]);
    J = (struct sc3_hc_job){ .down = wdn, .up = wup, .gamma = gam, .res = res, .u = u, .part = part, .lo = lo, .gated = gated, .gate = gate, .x = x, .eps = 1e-6f, .groups = sc3_hc_groups(h[0]), .up8 = h[3] };
    const uint32_t F = 8192 + 2048 + 256 + 4 + 8192 + 2048 + 8192 + 2048; const float *k = (const float *)cases;
    const int n0 = c > 2 ? atoi(v[2]) : 0, n1 = c > 3 ? atoi(v[3]) : 6;
    if (p == 0) k += n0 * F;
    if (p == 0) for (int n = n0; n < n1; n++, k += F) {
        memcpy(res, k, 32768); memcpy(y, k + 8192, 8192); const float *r = k + 10240;
        int rc = mix(w); double el = rel(lo, r, 256), ei = h[0] == 260 ? rel(w, r + 256, 4) : 0, eg = rel(gate, r + 260, 8192), ex = rel(x, r + 8452, 2048);
        J.gate = NULL; memcpy(res0, x, 8192); CK(!mix(w) && !memcmp(res0, x, 8192), "repeat differs"); J.gate = gate;
        TM(mc, sc3_hc_combine(res, y, w)); double er = rel(res, r + 10500, 8192);
        printf("case%d rc=%d error vs fp64: lo %.1e inj %.1e gate %.1e x %.1e res %.1e\n", n, rc, el, ei, eg, ex, er);
        CK(!rc && el < 1e-4 && ei < 1e-4 && eg < 1e-3 && ex < 1e-3 && er < 1e-5, "accuracy case %d", n); }
    if (p == 0) printf("packets: down %llu up %llu (busiest thread), main thread %llu, combine %llu\n", md, mu, mf, mc);
    if (p == 1) { float bad[3] = { NAN, INFINITY, 1e30f };
        for (int i = 0; i < 3; i++) { memcpy(res, k, 32768); res[2048 * i + 77] = bad[i]; CK(mix(w) == -55, "bad input %d accepted", i); }
        memcpy(res, k, 32768); CK(!mix(w), "clean run after errors"); CK(rel(x, k + 10240 + 8452, 2048) < 1e-3, "accuracy after errors");
        memset(res, 0, 32768); CK(!mix(w), "zero input"); for (int i = 0; i < 2048; i++) if (x[i] != 0) { CK(0, "zero input gives %g", x[i]); break; } }
    stop = 1; printf("%s part=%d fails=%d\n", fails ? "FAIL" : "PASS", p, fails); return fails != 0; }
