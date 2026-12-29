/* sc3_qk_bytes_few against sc3_qk_bytes: every strip of both matrices of a case of run.sh, bytes, scales and sums, in both orders of the inputs where the format has them.
 * 752: a factor that lies almost on a half may be rounded the other way (sc3_fmt_bytes_few.inc). near() counts such bytes: at most 2 steps, at most 1 in 5,000 in a matrix, and the sums have to follow them exactly.
 * With known largest weights every byte is the same as without. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "sc3_quasar_kern.h"
#ifndef SUMS
#define SUMS 1
#endif
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
unsigned int sim_dmpoll(void) { return 0; } bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { return false; } bool sim_push2(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n, size_t ss, size_t ds, size_t c) { return false; } int sim_pop(dma_ring *r, uint64_t us) { return 0; }
/* 1: the first n bytes differ. What a strip leaves out keeps the strip before, or 0x55 */
static int differ(const uint8_t *a, const uint8_t *b, uint32_t n) { const HVX_Vector *p = (const HVX_Vector *)a, *q = (const HVX_Vector *)b; HVX_Vector d = Q6_V_vzero(); for (uint32_t i = 0; i < n / 128; i++) d = Q6_V_vor_VV(d, Q6_V_vxor_VV(p[i], q[i])); int32_t v[32] __attribute__((aligned(128))), r = 0; *(HVX_Vector *)v = d; for (int i = 0; i < 32; i++) r |= v[i]; return r != 0; }
static uint32_t moved, seen; static int most;
/* strip r of o, two strips side by side by 8 vectors: 1 if it breaks the rules above */
static int near(const int8_t *a, const int8_t *b, const int32_t *sa, const int32_t *sb, uint32_t K, uint32_t r) { int32_t d[32] = { 0 }; int bad = 0;
    for (uint32_t v = 0; v < K / 2u; v++) { if ((v >> 3 & 1u) != r) continue; seen += 128u; if (!differ((const uint8_t *)a + v * 128u, (const uint8_t *)b + v * 128u, 128u)) continue; for (int i = 0; i < 128; i++) { const int e = b[v * 128u + i] - a[v * 128u + i]; if (e) { moved++; d[i >> 2] += e; if (abs(e) > most) most = abs(e); } } }
    for (int i = 0; i < 32; i++) if (sb[32 * r + i] - sa[32 * r + i] != d[i] * SUMS) bad = 1; return bad || most > 2; }
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; static uint8_t o[3][262144 + 256] __attribute__((aligned(4096))); static float sc[3][96] __attribute__((aligned(128))); static int32_t su[3][96] __attribute__((aligned(128))); const uint32_t *h = (const uint32_t *)kase; const uint8_t *w = kase + 128; int fails = 0; memset(o, 0x55, sizeof o); /* SUMS: what a step in a byte is in the sum */
    for (int k = 0; k < 2; k++) { const uint32_t K = k ? 4096 : 2048, n = k ? 64 : 384, step = STEP; memset(o, 0x55, sizeof o); memset(sc, 0, sizeof sc); memset(su, 0, sizeof su); unsigned long long c[2] = { 0, 0 }, kept = 0;
        for (uint32_t ord = !sc3_qk_bytes_ok(h[k], K, 0); ord < 2u; ord++) for (uint32_t s = ord; s < n; s += step) { const uint32_t r = s & 1u; const uint8_t *q = w + (size_t)(s - r) * h[2 + k];
            unsigned long long t = hexagon_sim_read_pcycles(); sc3_qk_bytes(h[k], q, K, ord, r, r + 1, o[0], sc[0], su[0]); c[0] += hexagon_sim_read_pcycles() - t; t = hexagon_sim_read_pcycles(); sc3_qk_bytes_few(h[k], q, K, ord, r, o[1], sc[1], su[1]); c[1] += hexagon_sim_read_pcycles() - t;
            if (h[k] == 752u) { static uint8_t top[128] __attribute__((aligned(128))); for (int have = 0; have < 2; have++) { memset(o[2] + r * 1024, 0x33, 64); memset(sc[2] + 32 * r, 0, 128); memset(su[2] + 32 * r, 0, 128); t = hexagon_sim_read_pcycles(); sc3_qk_bytes_kept(h[k], q, K, ord, r, o[2], sc[2], su[2], top, have); if (have) kept += hexagon_sim_read_pcycles() - t;
                    if (differ(o[1], o[2], K * 64 + 128) || memcmp(sc[1], sc[2], sizeof sc[0]) || memcmp(su[1], su[2], sizeof su[0])) { if (fails++ < 4) printf("FAIL kept weights, have %d, order %u, strip %u\n", have, ord, s); } }
                if (near((const int8_t *)o[0], (const int8_t *)o[1], su[0], su[1], K, r) || memcmp(sc[0], sc[1], sizeof sc[0])) { if (fails++ < 4) printf("FAIL format 752, order %u, strip %u: up to %d steps; sum %d, not %d; scale %g, %g\n", ord, s, most, su[1][32 * r], su[0][32 * r], sc[1][32 * r], sc[0][32 * r]); }
                continue; }
            if (differ(o[0], o[1], K * 64 + 128) || memcmp(sc[0], sc[1], sizeof sc[0]) || memcmp(su[0], su[1], sizeof su[0])) { if (fails++ < 4) { uint32_t i = 0; while (i < sizeof o[0] && o[0][i] == o[1][i]) i++; printf("FAIL format %u, order %u, strip %u: byte %u is %d, not %d; scale %g, %g\n", h[k], ord, s, i, (int8_t)o[1][i], (int8_t)o[0][i], sc[1][32 * r], sc[0][32 * r]); } } }
        if (h[k] == 752u) { if (moved > seen / 5000u) { fails++; printf("FAIL too many bytes moved\n"); } printf("format 752: %u of %u bytes moved, by at most %d;\n", moved, seen, most); moved = seen = 0; most = 0; }
        printf("format %u, %u inputs: %s, cycles %llu and %llu, with kept weights %llu\n", h[k], K, fails ? "DIFFERENT" : "the same", c[0], c[1], kept); w += (n * h[2 + k] + 127) & ~127u; }
    printf("%s\n", fails ? "FAIL" : "PASS"); return fails != 0; }
