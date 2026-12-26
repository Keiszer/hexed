/* plan_sets against the scalar plan_blocks: every plan byte for byte, and the cycles. For hexagon-sim. */
#include <stdio.h>
#include <stdlib.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_fa.c"
#ifndef CASES_
#define CASES_ 30
#endif
#define MM 160
static uint8_t *vt; static uint8_t y[2][MM * 4096] __attribute__((aligned(4096))), gated[MM * 8192] __attribute__((aligned(4096))), chosen[262145]; static uint32_t list[MM * 512] __attribute__((aligned(4096)));
static uint32_t rnd(void) { static unsigned long long x = 88172645463325252ull; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (uint32_t)(x >> 20); }
void scalar_plan(const struct sc3_ppa *o, uint32_t k);
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; int fails = 0; unsigned int vb; asm volatile("r0 = cfgbase\n r0 = asl(r0, #5)\n r1 = #0x38\n r0 = memw_phys(r1, r0)\n %0 = asl(r0, #16)" : "=r"(vb) :: "r0", "r1"); vt = (uint8_t *)(uintptr_t)vb; for (int i = 0; i < 2; i++) add_translation_fixed(1 + i, (void *)(uintptr_t)(vb + i * 0x400000u), (void *)(uintptr_t)(vb + i * 0x400000u), 6, 7); /* the simulator's VTCM: gather and scatter work nowhere else */
    static const uint32_t P[] = { 0, 2000, 2051, 14000, 87000, 261000 }, N[] = { MM, 129, MM - 3, 33, 2 };
    for (int c = 0; c < CASES_; c++) { static struct sc3_ppa o; memset(&o, 0, sizeof o); 
#ifdef SC3_PP_INT
        o.ints = 1;
#endif
        o.M = N[c % 5]; o.pos = P[c % 6] / 2u * 2u; o.vtcm = vt; o.gated = (void *)gated; o.list = list; o.blocks = (o.M + 31) / 32; const int near = c % 3;
        for (uint32_t t = 0; t < o.M; t++) { const uint32_t np = (o.pos + t + 1) / 4; if (np <= 512) continue; uint32_t *l = list + t * 512, n = 0; memset(chosen, 0, np); if (t && near < 2 && (o.pos + t) / 4 > 512) for (uint32_t k = 0; k < 512; k++) if (rnd() % 100 > (near ? 45u : 4u)) chosen[l[(int)k - 512]] = 1, n++;
            while (n < 512) { const uint32_t p = rnd() % np; if (!chosen[p]) { chosen[p] = 1; n++; } } n = 0; for (uint32_t p = 0; p < np; p++) if (chosen[p]) l[n++] = p; }
        const uint32_t seg = plan_seg(&o), S = (o.M + seg - 1) / seg; unsigned long long t[2]; memset(y, 0x5A, sizeof y);
        for (int w = 0; w < 2; w++) { o.y = (void *)y[w]; memset(gated, 0x33, sizeof gated); t[w] = hexagon_sim_read_pcycles(); for (uint32_t k = S; k--;) if (w) plan_blocks(&o, k); else scalar_plan(&o, k); t[w] = hexagon_sim_read_pcycles() - t[w]; }
        uint32_t blocks = 0, bad = 0; for (uint32_t a = 0; a < o.M && !bad;) { struct plan *p[2]; for (int w = 0; w < 2; w++) { o.y = (void *)y[w]; p[w] = plan_at(&o, a); } blocks++;
            if (p[0]->n != p[1]->n || p[0]->words != p[1]->words || p[0]->news != p[1]->news || p[0]->bits != p[1]->bits || p[0]->groups != p[1]->groups || memcmp(p[0]->group, p[1]->group, 2 * p[0]->groups + 2) || memcmp(p[0]->tok, p[1]->tok, 2 * p[0]->n)) bad = 1; else if (memcmp(plan_news(p[0]), plan_news(p[1]), 4 * p[0]->news)) bad = 2; else if (memcmp(plan_bits(p[0], 0), plan_bits(p[1], 0), 4 * p[0]->n * p[0]->words)) bad = 3; if (bad) printf("FAIL position %u, %u tokens: plan at %u differs (%u)\n", o.pos, o.M, a, bad); a += p[0]->n ? p[0]->n : 1; }
        fails += bad != 0; fflush(stdout); printf("PART position %6u, %3u tokens, %3u blocks: scalar %6llu cycles a token, sets %6llu\n", o.pos, o.M, blocks, t[0] / o.M, t[1] / o.M); }
    printf(fails ? "SETS FAIL\n" : "SETS PASS\n"); return fails != 0; }
