/* Pools in 4 bits by tables (ai_pool_t4) against ai_pool_q4: every byte of keys, values and banks of a tile, on random codes and scales of either sign, 0 and very small and large ones; then cycles a pool. FAULT=n plants a fault */
#include <stdio.h>
#include <stdlib.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_fa.c"
static uint8_t *vt, a_[65536u + 5u * 16384u + 2048u] __attribute__((aligned(128)));
/* to and from VTCM only with vectors: every other access takes it hundreds of cycles */
static void vcopy(void *d, const void *s, size_t n) { for (size_t i = 0; i < n / 128u; i++) ((HVX_Vector *)d)[i] = ((const HVX_Vector *)s)[i]; }
static void vfill(void *d, uint32_t x, size_t n) { for (size_t i = 0; i < n / 128u; i++) ((HVX_Vector *)d)[i] = Q6_V_vsplat_R(x); }
static uint32_t x = 12345; static uint32_t rnd(void) { x = x * 1664525u + 1013904223u; return x ^ x >> 13; }
/* what tiles 0 to 7 have: keys, values and sums of the five pairs of strips, banks */
static uint8_t *part(uint32_t i, uint32_t *n) { if (!i) { *n = 65536u; return vt + AI_KEY; } if (i < 6u) { *n = 16384u; return vt + AI_VAL + (i - 1u) * AI_TB; } *n = 2048u; return vt + AI_KB; }
static void fill(void) { for (uint32_t i = 0, n; i < 7u; i++) { uint8_t *q = part(i, &n); vfill(q, 0x55555555u, n); } }
static void keep(struct sc3_ppa *o) { uint8_t *d = a_; for (uint32_t i = 0, n; i < 7u; i++, d += n) { uint8_t *q = part(i, &n); vcopy(d, q, n); } }
static void check(struct sc3_ppa *o, uint32_t *bad, uint32_t *seen) { const uint32_t *d = (const uint32_t *)a_; for (uint32_t i = 0, n; i < 7u; i++, d += n / 4u) { static uint32_t q[16384] __attribute__((aligned(128))); { const uint8_t *g = part(i, &n); vcopy(q, g, n); } for (uint32_t j = 0; j < n / 4u; j++) { *bad += d[j] != q[j]; *seen += d[j] != 0x55555555u; } } }
#ifndef TILES
#define TILES 24u /* tiles compared; 1 where cycles are counted, which takes the simulator 100 times as long */
#endif
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; 
#ifdef REAL_VTCM /* counting cycles, the simulator stops for ever in some loops with loads from it */
    { unsigned int vb; asm volatile("r0 = cfgbase\n r0 = asl(r0, #5)\n r1 = #0x38\n r0 = memw_phys(r1, r0)\n %0 = asl(r0, #16)" : "=r"(vb) :: "r0", "r1"); vt = (uint8_t *)(uintptr_t)vb; for (int i = 0; i < 2; i++) add_translation_fixed(1 + i, (void *)(uintptr_t)(vb + i * 0x400000u), (void *)(uintptr_t)(vb + i * 0x400000u), 6, 7); }
#else
    { static uint8_t mem[0x800000] __attribute__((aligned(4096))); vt = mem; }
#endif
    static uint8_t near_[7 * SC3_PPA_NEAR_B] __attribute__((aligned(128))); struct sc3_ppa *o = calloc(1, sizeof *o); o->near = near_; o->vtcm = vt; o->pos = 100000; o->M = 32; o->kinds = SC3_KV_TYPES(2, 2); o->direct = 1;
    struct plan *p = plan_at(o, 0); uint8_t *z = ai_slot(o, 0, 0); uint32_t bad = 0, seen = 0; p->group[0] = 0;
    for (uint32_t t = 0; t < TILES; t++) { const uint32_t n = 1u + t % 8u, off = rnd() % (9u - n), tile = (rnd() % 8u); p->group[1] = n; for (uint32_t i = 0; i < n; i++) plan_news(p)[i] = (tile * 8u + off + i) << 18 | (1000 + i * 9);
        for (uint32_t i = 0; i < 16u; i++) { static uint8_t c[1152] __attribute__((aligned(128))); for (uint32_t j = 0; j < 128u; j++) ((uint32_t *)c)[j] = rnd(); __fp16 *h = (__fp16 *)(c + 512u);
            for (uint32_t j = 0; j < 32u; j++) { const uint32_t r = rnd(); const float g[8] = { 1.f, 0.f, 1e-4f, 60.f, 0.3f, 2.f, 0.01f, -0.f }; h[j] = (t < 8u ? 1.f : g[r >> 9 & 7u]) * (float)((int)(r % 2001u) - 1000) / 1000.f; } vcopy(z + i * 1152u, c, 1152u); }
        for (uint32_t w = 0; w < 2u; w++) { fill(); o->table = w; ai_group(o, 0, 0, 0); if (!w) keep(o); else check(o, &bad, &seen); } }
    printf("PART %s: %u words of %u differ\n", bad ? "FAIL" : "PASS", (unsigned)bad, (unsigned)seen);
    for (uint32_t n = 1; n < 9u; n = n == 1u ? 2u : n == 2u ? 3u : n == 3u ? 4u : n == 4u ? 8u : 9u) { unsigned c[2]; p->group[1] = n; for (uint32_t i = 0; i < n; i++) plan_news(p)[i] = i << 18 | (1000 + i * 9);
        for (uint32_t w = 0; w < 2u; w++) { o->table = w; ai_group(o, 0, 0, 0); const unsigned long long t0 = hexagon_sim_read_pcycles(); ai_group(o, 0, 0, 0); c[w] = (unsigned)(hexagon_sim_read_pcycles() - t0); }
        printf("PART %u new pools: %u -> %u cycles a pool\n", (unsigned)n, c[0] / (unsigned)n, c[1] / (unsigned)n); }
    printf("DONE\n"); return 0; }
