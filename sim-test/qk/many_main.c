/* 740 with scalar inputs (SC3_QK_SCALAR) against the ordinary one-token kernel (old_*, the same source without the switch): every result bit for bit, for 1 to 7 inputs, three widths, whole and
 * single strips; refusals alike; nothing written past the ends. Then cycles a tile. */
#include <stdio.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.h"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
int old_sc3_qk_act(uint32_t, const float *, uint8_t *, uint32_t, uint32_t); void old_sc3_qk_strips(uint32_t, const uint8_t *, const uint8_t *, uint32_t, uint32_t, HVX_Vector *); uint32_t old_sc3_qk_act_bytes(uint32_t, uint32_t);
void old_sc3_qk_strips2(uint32_t, const uint8_t *, const uint8_t *const *, uint32_t, uint32_t, HVX_Vector *const *);
#define M 740u
#define U 7u
#define A __attribute__((aligned(128)))
static uint8_t w[8u * 128u * 456u] __attribute__((aligned(4096))), a0[U][16u * 88u * 128u] A, a1[U][16u * 88u * 128u + 128u] A; static float x[U][4096] A; static HVX_Vector ref[U][9], out[U][9];
static uint32_t r = 5; static uint32_t rnd(void) { r = r * 1664525u + 1013904223u; return r >> 8; }
#define TM(e) ({ unsigned long long t = 0; for (int i = 0; i < 3; i++) { t = hexagon_sim_read_pcycles(); e; t = hexagon_sim_read_pcycles() - t; } (double)t; })
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; int bad = 0, cases = 0; static const uint32_t KS[] = { 512, 2048, 4096, 768 };
#ifdef SC3_QK_SWITCH /* one library, both ways: the second round with the inputs prepared the old way, and in both also everything with the scalars off */
#define WAYS 2u
#define WAY(off) sc3_qk_off = (off) | (k >= 4u ? SC3_QK_P_ACT : 0u)
#else
#define WAYS 1u
#define WAY(off) (void)0
#endif
    for (uint32_t k = 0; k < 4u * WAYS; k++) { WAY(0u); const uint32_t K = KS[k % 4u], nb = K / 256u, sb = K / 32u * 456u, n = K == 512u || K == 768u ? 8u : 2u;
        for (uint32_t i = 0; i < n * sb / 4u; i++) ((uint32_t *)w)[i] = rnd() << 8 ^ rnd();
        for (uint32_t s = 0; s < n; s++) { uint16_t *d = (uint16_t *)(w + s * sb + nb * 28u * 128u); for (uint32_t i = 0; i < nb * 32u; i++) d[i] = (uint16_t)((rnd() & 0x83FFu) | (9u + rnd() % 8u) << 10); }
        for (uint32_t u = 0; u < U; u++) { for (uint32_t i = 0; i < K; i++) x[u][i] = (float)((int)(rnd() % 20001u) - 10000) * (u == 3u && i / 32u % 5u == 1u ? 0.0f : 1e-3f * (float)(1u + i / 32u % 7u)); memset(a1[u], 0x5A, sizeof a1[u]);
            const int e0 = old_sc3_qk_act(M, x[u], a0[u], 0, nb), e1 = sc3_qk_act(M, x[u], a1[u], 0, nb); if (e0 || e1) { bad++; printf("FAIL refused\n"); } const uint32_t end = sc3_qk_act_bytes(M, K); for (uint32_t i = 0; i < 128u; i++) if (a1[u][end + i] != 0x5A) { bad++; printf("FAIL staged past the end\n"); break; }
            old_sc3_qk_strips(M, w, a0[u], K, n, ref[u]); }
        const uint8_t *act[U], *act0[U]; HVX_Vector *o[U], *f[U]; for (uint32_t u = 0; u < U; u++) { act[u] = a1[u]; act0[u] = a0[u]; o[u] = out[u]; f[u] = ref[u]; }
        for (uint32_t u = 1; u <= U; u++) for (uint32_t one = 0; one < 2u; one++) { memset(out, 0x5A, sizeof out);
            if (one) for (uint32_t s = 0; s < n; s++) { HVX_Vector *p[U]; for (uint32_t i = 0; i < U; i++) p[i] = out[i] + s; sc3_qk_strips_many(M, w + s * sb, act, K, 1u, p, u); } else sc3_qk_strips_many(M, w, act, K, n, o, u);
            cases++; for (uint32_t i = 0; i < U; i++) { if (i < u ? memcmp(out[i], ref[i], n * 128u) != 0 : ((uint8_t *)out[i])[0] != 0x5A) { bad++; printf("FAIL K %u, %u inputs, input %u\n", (unsigned)K, (unsigned)u, (unsigned)i); } if (((uint8_t *)(out[i] + n))[0] != 0x5A) { bad++; printf("FAIL past the end\n"); } } }
        memset(out, 0x5A, sizeof out); sc3_qk_strips(M, w, a1[0], K, n, out[0]); cases++; if (memcmp(out[0], ref[0], n * 128u)) { bad++; printf("FAIL sc3_qk_strips\n"); }
        sc3_qk_strips2(M, w, act, K, n, o); cases++; if (memcmp(out[0], ref[0], n * 128u) || memcmp(out[1], ref[1], n * 128u)) { bad++; printf("FAIL sc3_qk_strips2\n"); }
#ifdef SC3_QK_SWITCH
        if (sc3_qk_many(M) != 5u) { bad++; printf("FAIL many\n"); }
        WAY(SC3_QK_P_SCALAR); if (sc3_qk_many(M) != 0u) { bad++; printf("FAIL many, off\n"); }
        for (uint32_t u = 0; u < 2u; u++) { memset(a1[u], 0x5A, sizeof a1[u]); if (sc3_qk_act(M, x[u], a1[u], 0, nb) || memcmp(a1[u], a0[u], nb * 88u * 128u) || a1[u][nb * 88u * 128u] != 0x5A) { bad++; printf("FAIL off: input\n"); } }
        memset(out, 0x5A, sizeof out); sc3_qk_strips(M, w, a1[0], K, n, out[0]); cases++; if (memcmp(out[0], ref[0], n * 128u)) { bad++; printf("FAIL off: sc3_qk_strips\n"); }
        memset(out, 0x5A, sizeof out); sc3_qk_strips2(M, w, act, K, n, o); cases++; if (memcmp(out[0], ref[0], n * 128u) || memcmp(out[1], ref[1], n * 128u)) { bad++; printf("FAIL off: sc3_qk_strips2\n"); }
        WAY(0u); for (uint32_t u = 0; u < U; u++) (void)sc3_qk_act(M, x[u], a1[u], 0, nb);
#endif
        { static uint8_t nr[U][4096] A; const uint8_t *np[U]; for (uint32_t u = 0; u < U; u++) { memset(nr[u], 0x5A, sizeof nr[u]); for (uint32_t b = 0; b < nb; b++) sc3_qk_near_put(a1[u], nr[u], b, b + 1u); np[u] = nr[u]; if (K < 4096u && nr[u][K] != 0x5A) { bad++; printf("FAIL near: wrote too far\n"); } }
          for (uint32_t u = 1; u <= U; u++) { memset(out, 0x5A, sizeof out); sc3_qk_strips_near(M, w, act, np, K, n, o, u); cases++; for (uint32_t i = 0; i < U; i++) if (i < u ? memcmp(out[i], ref[i], n * 128u) != 0 : ((uint8_t *)out[i])[0] != 0x5A) { bad++; printf("FAIL near: K %u, %u inputs, input %u\n", (unsigned)K, (unsigned)u, (unsigned)i); } }
          printf("near: one %.1f two %.1f cycles a tile\n", TM(sc3_qk_strips_near(M, w, act, np, K, n, o, 1)) / (n * K / 32.0), TM(sc3_qk_strips_near(M, w, act, np, K, n, o, 2)) / (n * K / 32.0)); if (sc3_qk_near(M) != 1 || sc3_qk_near(761u)) { bad++; printf("FAIL near: mode\n"); } }
        const double t = n * K / 32.0; printf("K %u: today one %.1f two %.1f, now", (unsigned)K, TM(old_sc3_qk_strips(M, w, a0[0], K, n, f[0])) / t, TM(old_sc3_qk_strips2(M, w, act0, K, n, f)) / t);
        for (uint32_t u = 1; u <= U; u++) printf(" %u: %.1f", (unsigned)u, TM(sc3_qk_strips_many(M, w, act, K, n, o, u)) / t); printf(" cycles a tile; input %.0f -> %.0f a block\n", TM(old_sc3_qk_act(M, x[0], a0[0], 0, nb)) / nb, TM(sc3_qk_act(M, x[0], a1[0], 0, nb)) / nb);
        const uint32_t nan = 0x7FC00000u, inf = 0xFF800000u; const float keep = x[0][K - 3u]; memcpy(&x[0][K - 3u], k & 1u ? &nan : &inf, 4); if (sc3_qk_act(M, x[0], a1[0], 0, nb) != -55 || old_sc3_qk_act(M, x[0], a0[0], 0, nb) != -55) { bad++; printf("FAIL not refused\n"); } x[0][K - 3u] = keep; }
    printf("%d cases\n%s\n", cases, bad ? "FAIL" : "PASS"); return bad != 0; }
