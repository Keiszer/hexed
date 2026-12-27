/* A scheduled IQ2 kernel against the plain one on the same weights and inputs: every result must have the same bits. Then cycles of both, without transfers.
 * OLD, NEW: modes. BO, BN: files made by ../qk/qk_ref. FLIP: byte of the new strips to change (bit FBIT); then the results must differ. */
#include <stdio.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.h"
#define A __attribute__((aligned(4096)))
asm(".section .data\n.p2align 12\n.globl ko\nko:\n.incbin \"" BO "\"\n.space 4096\n.p2align 12\n.globl kn\nkn:\n.incbin \"" BN "\"\n.space 4096\n.previous\n"); extern uint8_t ko[], kn[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static HVX_Vector ao[(8192 / 256 + 1) * 80] A, an[(8192 / 256 + 1) * 80] A; static HVX_Vector ro[130] A, rn[130] A; static float x[8192] A;
static uint8_t *strips(uint8_t *k, uint32_t R, uint32_t K) { return (uint8_t *)(((uintptr_t)k + 128 + K * 4 + R * 16 + 127) & ~127ul); }
int main(void) {
    const uint64_t *h = (const uint64_t *)kn; const uint32_t R = h[1], K = h[2], n = R / 32, nb = K / 256; int bad = 0; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
    uint8_t *so = strips(ko, R, K), *sn = strips(kn, R, K); if (h[0] != NEW || ((const uint64_t *)ko)[0] != OLD || memcmp(ko + 128, kn + 128, K * 4 + R * 8)) { printf("FAIL the two files are not of the same matrix\n"); return 1; }
#ifdef FLIP
    sn[FLIP] ^= 1 << FBIT;
#endif
    uint32_t s = 12345; int wrong = 0, rows = 0, finite = 0;
    for (int pass = 0; pass < 6; pass++) { memcpy(x, ko + 128, K * 4);
        if (pass) for (uint32_t i = 0; i < K; i++) { s = s * 1664525u + 1013904223u; const float f = (float)((int32_t)s >> 8) / 8388608.0f; x[i] = pass == 1 ? f : pass == 2 ? f * f * f : pass == 3 ? (s & 0x7000 ? f * 1e-3f : f * 50.0f) : pass == 4 ? f * (float)(1 << (i / 32 % 16)) : (i / 32) % 3 ? f : 0.0f; }
        if (sc3_qk_act(OLD, x, (uint8_t *)ao, 0, nb) || sc3_qk_act(NEW, x, (uint8_t *)an, 0, nb)) { printf("FAIL input\n"); return 1; }
        for (uint32_t i = 0; i < n + 2; i++) ro[i] = rn[i] = Q6_V_vsplat_R(0x55AA55AA);
        for (int again = 0; again < 2; again++) {
            uint64_t a = hexagon_sim_read_pcycles(); sc3_qk_strips(OLD, so, (const uint8_t *)ao, K, n, ro); uint64_t b = hexagon_sim_read_pcycles(); sc3_qk_strips(NEW, sn, (const uint8_t *)an, K, n, rn); uint64_t c = hexagon_sim_read_pcycles();
            if (pass == 1 && again) printf("CYCLES a tile: %d %.1f, %d %.1f\n", OLD, (double)(b - a) / (n * nb * 8), NEW, (double)(c - b) / (n * nb * 8)); }
        const uint32_t *u = (const uint32_t *)ro, *v = (const uint32_t *)rn; for (uint32_t r = 0; r < R; r++) { rows++; finite += (u[r] & 0x7F800000) != 0x7F800000 && (u[r] << 1); if (u[r] != v[r]) { if (!wrong++) printf("first difference: pass %d row %u %08x %08x\n", pass, (unsigned)r, (unsigned)u[r], (unsigned)v[r]); } }
        for (uint32_t i = 32 * n; i < 32 * n + 64; i++) if (v[i] != 0x55AA55AA) { printf("FAIL wrote past the end\n"); bad = 1; break; } }
    if (finite < rows * 9 / 10) { printf("FAIL results of no use\n"); bad = 1; }
    printf("%d of %d results differ\n%s\n", wrong, rows, bad || wrong ? "FAIL" : "PASS"); return bad || wrong; }
