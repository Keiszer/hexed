/* 761 and 762 with scalar inputs (sc3_iq3_scalar.inc) against the scheduled loops for one input: every result bit for bit, one to eight inputs, three widths, by the engine's own doors as well; refusals; nothing written past the ends.
 * Then cycles a tile. Both ways are in this file's object; sc3_qk_iq3s says which. */
#include <stdio.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.c"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
#define U 8u /* more than a loop takes: sc3_qk_strips_many shares them out */
#define A __attribute__((aligned(128)))
static uint8_t w[8u * 128u * 472u] __attribute__((aligned(4096))), a0[U][16u * 72u * 128u] A, a1[U][16u * 18u * 128u + 128u] A; static float x[U][4096] A; static HVX_Vector ref[U][9], out[U][9];
static uint32_t r = 5; static uint32_t rnd(void) { r = r * 1664525u + 1013904223u; return r >> 8; }
#define TM(e) ({ unsigned long long t = 0; for (int i = 0; i < 3; i++) { t = hexagon_sim_read_pcycles(); e; t = hexagon_sim_read_pcycles() - t; } (double)t; })
typedef void (*fn)(const uint8_t *, const uint8_t *const *, uint32_t, uint32_t, HVX_Vector *const *);
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; int bad = 0, cases = 0; static const uint32_t KS[] = { 512, 2048, 1024 }; static const fn F[2][3] = { { iqs_761_1, iqs_761_2, iqs_761_3 }, { iqs_762_1, iqs_762_2, iqs_762_3 } };
    for (uint32_t q = 0; q < 6u; q++) { const uint32_t f = q / 3u, M = 761u + f, K = KS[q % 3u], nb = K / 256u, tb = sc3_qk_tile_bytes(M), sb = K / 32u * tb, n = K == 2048u ? 2u : 8u, bv = f ? 29u : 25u;
        for (uint32_t i = 0; i < n * sb / 4u; i++) ((uint32_t *)w)[i] = rnd() << 8 ^ rnd();
        for (uint32_t s = 0; s < n; s++) { uint16_t *d = (uint16_t *)(w + s * sb + nb * bv * 128u); for (uint32_t i = 0; i < nb * 32u; i++) d[i] = (uint16_t)((rnd() & 0x83FFu) | (9u + rnd() % 8u) << 10); }
        for (uint32_t u = 0; u < U; u++) { for (uint32_t i = 0; i < K; i++) x[u][i] = (float)((int)(rnd() % 20001u) - 10000) * (u == 2u && i / 32u % 5u == 1u ? 0.0f : 1e-3f * (float)(1u + i / 32u % 7u)); if (u == 1u) for (uint32_t i = 0; i < 64u; i++) x[u][i] = i & 32u ? -3.0f : 3.0f;
            memset(a1[u], 0x5A, sizeof a1[u]); if ((sc3_qk_iq3s = 0u, sc3_qk_act(M, x[u], a0[u], 0, nb)) || sc3_iq3s_act(x[u], a1[u], 0, nb)) { bad++; printf("FAIL refused\n"); } for (uint32_t i = 0; i < 128u; i++) if (a1[u][nb * IQS_AV * 128u + i] != 0x5A) { bad++; printf("FAIL staged past the end\n"); break; }
            sc3_qk_iq3s = 0u; sc3_qk_strips(M, w, a0[u], K, n, ref[u]); }
        const uint8_t *act[U], *act0[U]; HVX_Vector *o[U], *g[U]; for (uint32_t u = 0; u < U; u++) { act[u] = a1[u]; act0[u] = a0[u]; o[u] = out[u]; g[u] = ref[u]; }
        for (uint32_t u = 1; u <= U; u++) { memset(out, 0x5A, sizeof out); sc3_iq3s_strips(M, w, act, K, n, o, u); cases++;
            for (uint32_t i = 0; i < U; i++) { if (i < u ? memcmp(out[i], ref[i], n * 128u) != 0 : ((uint8_t *)out[i])[0] != 0x5A) { bad++; printf("FAIL %u K %u, %u inputs, input %u: %08x %08x\n", (unsigned)M, (unsigned)K, (unsigned)u, (unsigned)i, ((unsigned *)out[i])[3], ((unsigned *)ref[i])[3]); } if (((uint8_t *)(out[i] + n))[0] != 0x5A) { bad++; printf("FAIL past the end\n"); } } }
        const double t = n * K / 32.0; sc3_qk_iq3s = 0u; printf("%u K %u: today one %.1f two %.1f, now", (unsigned)M, (unsigned)K, TM(sc3_qk_strips(M, w, a0[0], K, n, g[0])) / t, TM(sc3_qk_strips2(M, w, act0, K, n, g)) / t);
        sc3_qk_iq3s = 1u; for (uint32_t u = 1; u <= U; u += u < 4u ? 1u : 2u) printf(" %u: %.1f", (unsigned)u, TM(u <= 3u ? F[f][u - 1u](w, act, nb, n, o) : sc3_iq3s_strips(M, w, act, K, n, o, u)) / t); printf(" cycles a tile; input %.0f -> %.0f a block\n", (sc3_qk_iq3s = 0u, TM(sc3_qk_act(M, x[0], a0[0], 0, nb))) / nb, TM(sc3_iq3s_act(x[0], a1[0], 0, nb)) / nb);
        const uint32_t nan = 0x7FC00000u, inf = 0xFF800000u; const float keep = x[0][K - 3u]; memcpy(&x[0][K - 3u], q & 1u ? &nan : &inf, 4); if (sc3_iq3s_act(x[0], a1[0], 0, nb) != -55) { bad++; printf("FAIL not refused\n"); } x[0][K - 3u] = keep; }
    printf("%d cases\n%s\n", cases, bad ? "FAIL" : "PASS"); return bad != 0; }
