/* One matrix through sc3_qk_start/finish on 8 simulated shares, against qk_ref's doubles; then the NaN refusal. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.h"
#define A __attribute__((aligned(4096)))
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; }
unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static uint8_t vt[0x700000] A, rm[8][32768] A; static float x[16384] A, out[16384 + 96] A, add[16384 + 96] A, was[16384] A; static dma_ring *R[8];
static uint64_t stk[1024] __attribute__((aligned(128))); static volatile int stop;
static void dma_thread(void *p) { uint32_t at[8] = {0}; while (!stop) for (int i = 0; i < 8; i++) { dma_ring *r = R[i]; while (*(volatile uint32_t *)&r->push_idx != at[i]) {
    volatile dma_descriptor_2d *d = &r->desc[at[i]]; asm volatile("" ::: "memory"); const uint64_t *a = (const uint64_t *)d->src; uint64_t *b = (uint64_t *)d->dst;
    for (unsigned e = 0, n = d->row_size / 8; e < n; e++) b[e] = a[e];
    asm volatile("" ::: "memory"); d->done = 1; at[i] = (at[i] + 1) & r->idx_mask; } } thread_stop(); }
#if __HVX_ARCH__ >= 79
#define SUM_WRONG(o, p, a) ((o) != (p) + (a))
#else /* no IEEE products and sums: within three to four last places of the larger operand */
#define SUM_WRONG(o, p, a) (!(fabs((double)(o) - ((double)(p) + (double)(a))) <= 4e-7 * fmax(fabs((double)(p)), fabs((double)(a)))))
#endif
int main(void) {
    const uint64_t *h = (const uint64_t *)kase; const uint32_t m = h[0], RR = h[1], K = h[2]; int fails = 0; unsigned long long cs = 0, cf = 0;
    const double *ref = (const double *)(kase + 128 + K * 4), *mag = ref + RR; const uint8_t *blob = (const uint8_t *)((uintptr_t)(kase + 128 + K * 4 + RR * 16 + 127) & ~127ul);
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); thread_create(dma_thread, stk + 1020, 1, 0);
    const uint32_t S = (RR + 31) / 32, RP = S * 32; const struct sc3_qk_map map = sc3_qk_map_of(m, K); printf("map act %x slot %x need %x\n", (unsigned)map.act_off, (unsigned)map.slot_t, (unsigned)map.need); if (!map.need) { printf("FAIL too wide\n"); return 1; }
    memcpy(x, kase + 128, K * 4); for (unsigned i = 0; i < RP + 64; i++) out[i] = -7.5f;
    { volatile uint64_t sum = 0; for (uint64_t i = 0; i < h[3]; i += 64) sum += *(const volatile uint64_t *)(blob + i); } /* first touch from this thread: the simulator mixes up new pages when the DMA thread meets them first */
    struct sc3_qk_job j = { .vtcm = vt, .w = (uintptr_t)blob, .x = x, .out = out, .mode = m, .R = RR, .K = K };
    static struct sc3_qk_top top[8]; if (m != 701u && m != 702u) j.top = top;
    for (int pass = 0; pass < 2; pass++) { j.reuse = pass; /* second pass keeps the staged input */
        for (int t = 7; t >= 0; t--) { uint64_t c = hexagon_sim_read_pcycles(); int e = sc3_qk_start(&j, R[t], t); c = hexagon_sim_read_pcycles() - c; if (c > cs) cs = c; if (e) { fails++; printf("FAIL start %d\n", e); } }
        for (int t = 7; t >= 0; t--) { uint64_t c = hexagon_sim_read_pcycles(); int e = sc3_qk_finish(&j, R[t], t); c = hexagon_sim_read_pcycles() - c; if (c > cf) cf = c; if (e) { fails++; printf("FAIL finish %d\n", e); } if (R[t]->push_idx != R[t]->pop_idx) { fails++; printf("FAIL dma left\n"); } }
        double w = 0; int at = 0; for (unsigned r = 0; r < RR; r++) { double e = fabs(out[r] - ref[r]) / (mag[r] + 1e-300); if (!(e <= w)) { w = e; at = r; } }
        printf("mode %u %ux%u pass %d worst %.2e of row magnitude (row %d: %.8g vs %.8g)\n", (unsigned)m, (unsigned)RR, (unsigned)K, pass, w, at, out[at], ref[at]); if (!(w < 5e-7)) { fails++; printf("FAIL accuracy\n"); }
        if (j.top) for (unsigned t = 0; t < 8; t++) { unsigned b = S * t / 8 * 32, e = S * (t + 1) / 8 * 32; if (e > RR) e = RR; if (b >= e) continue; for (unsigned r = b; r < e; r++) if (out[r] > out[b]) b = r; if (top[t].row != b || top[t].v != out[b]) { fails++; printf("FAIL top of share %u: row %u, want %u\n", t, (unsigned)top[t].row, b); } }
        for (int i = 0; i < 64; i++) if (out[RP + i] != -7.5f) { fails++; printf("FAIL wrote past the end\n"); break; }
        if (pass == 0) memcpy(was, out, RR * 4);
        for (unsigned r = 0; r < RR; r++) out[r] = 9e9f; }
    for (unsigned r = 0; r < RR; r++) add[r] = 0.37f * (float)(r % 91) - 11.0f;
    static float mul[16384 + 96] A; for (unsigned r = 0; r < RR; r++) mul[r] = 0.5f + 0.03125f * (float)(r % 53);
    j.mul = mul; j.add = add; j.top = 0; for (int t = 0; t < 8; t++) if (sc3_qk_start(&j, R[t], t)) fails++; for (int t = 0; t < 8; t++) if (sc3_qk_finish(&j, R[t], t)) fails++;
    for (unsigned r = 0; r < RR; r++) { volatile float pr = was[r] * mul[r]; if (SUM_WRONG(out[r], pr, add[r])) { fails++; printf("FAIL add row %u\n", r); break; } } j.add = 0; j.mul = 0;
    j.reuse = 0; x[K - 3] = NAN; int bad = 0; for (int t = 0; t < 8; t++) { int e = sc3_qk_start(&j, R[t], t); if (e == -55) bad++; else if (e == 0) sc3_qk_cancel(&j, R[t]); if (R[t]->push_idx != R[t]->pop_idx) { fails++; printf("FAIL dma left after NaN\n"); } }
    if (bad != 1) { fails++; printf("FAIL NaN seen by %d shares\n", bad); }
    printf("cycles per share: start %llu finish %llu, per tile %.1f\n%s\n", cs, cf, (double)cf / (RR / 256.0 * K / 32), fails ? "FAIL" : "PASS"); stop = 1; return fails != 0; }
