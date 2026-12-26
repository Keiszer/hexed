/* sc3_qk_bytes_few against sc3_qk_bytes: every strip of both matrices of a case of run.sh, bytes, scales and sums, in both orders of the inputs where the format has them */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "sc3_quasar_kern.h"
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
unsigned int sim_dmpoll(void) { return 0; } bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { return false; } bool sim_push2(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n, size_t ss, size_t ds, size_t c) { return false; } int sim_pop(dma_ring *r, uint64_t us) { return 0; }
/* 1: the first n bytes differ. What a strip leaves out keeps the strip before, or 0x55 */
static int differ(const uint8_t *a, const uint8_t *b, uint32_t n) { const HVX_Vector *p = (const HVX_Vector *)a, *q = (const HVX_Vector *)b; HVX_Vector d = Q6_V_vzero(); for (uint32_t i = 0; i < n / 128; i++) d = Q6_V_vor_VV(d, Q6_V_vxor_VV(p[i], q[i])); int32_t v[32] __attribute__((aligned(128))), r = 0; *(HVX_Vector *)v = d; for (int i = 0; i < 32; i++) r |= v[i]; return r != 0; }
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; static uint8_t o[2][262144 + 256] __attribute__((aligned(4096))); static float sc[2][96] __attribute__((aligned(128))); static int32_t su[2][96] __attribute__((aligned(128))); const uint32_t *h = (const uint32_t *)kase; const uint8_t *w = kase + 128; int fails = 0; memset(o, 0x55, sizeof o);
    for (int k = 0; k < 2; k++) { const uint32_t K = k ? 4096 : 2048, n = k ? 64 : 384, step = STEP; unsigned long long c[2] = { 0, 0 };
        for (uint32_t ord = !sc3_qk_bytes_ok(h[k], K, 0); ord < 2u; ord++) for (uint32_t s = ord; s < n; s += step) { const uint32_t r = s & 1u; const uint8_t *q = w + (size_t)(s - r) * h[2 + k];
            unsigned long long t = hexagon_sim_read_pcycles(); sc3_qk_bytes(h[k], q, K, ord, r, r + 1, o[0], sc[0], su[0]); c[0] += hexagon_sim_read_pcycles() - t; t = hexagon_sim_read_pcycles(); sc3_qk_bytes_few(h[k], q, K, ord, r, o[1], sc[1], su[1]); c[1] += hexagon_sim_read_pcycles() - t;
            if (differ(o[0], o[1], K * 64 + 128) || memcmp(sc[0], sc[1], sizeof sc[0]) || memcmp(su[0], su[1], sizeof su[0])) { if (fails++ < 4) { uint32_t i = 0; while (i < sizeof o[0] && o[0][i] == o[1][i]) i++; printf("FAIL format %u, order %u, strip %u: byte %u is %d, not %d; scale %g, %g\n", h[k], ord, s, i, (int8_t)o[1][i], (int8_t)o[0][i], sc[1][32 * r], sc[0][32 * r]); } } }
        printf("format %u, %u inputs: %s, cycles %llu and %llu\n", h[k], K, fails ? "DIFFERENT" : "the same", c[0], c[1]); w += (n * h[2 + k] + 127) & ~127u; }
    printf("%s\n", fails ? "FAIL" : "PASS"); return fails != 0; }
