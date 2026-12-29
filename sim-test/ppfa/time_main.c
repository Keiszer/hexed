/* cycles of a softmax part (two tokens, 188 tiles), of a gated row and of arranging new pools, with stalls; the code of SRC */
#include <stdio.h>
#include <stdlib.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_fa.c"
static uint8_t *vt; static __fp16 qg[2 * 8192] __attribute__((aligned(128))), ga[2 * 4096] __attribute__((aligned(128))), y[8192] __attribute__((aligned(128)));
/* to and from VTCM only with vectors: every other access takes it hundreds of cycles */
static void vcopy(void *d, const void *s, size_t n) { for (size_t i = 0; i < n / 128u; i++) ((HVX_Vector *)d)[i] = ((const HVX_Vector *)s)[i]; }
static void vfill(void *d, uint32_t x, size_t n) { for (size_t i = 0; i < n / 128u; i++) ((HVX_Vector *)d)[i] = Q6_V_vsplat_R(x); }
static uint8_t big[65536] __attribute__((aligned(128)));
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; 
#ifdef REAL_VTCM /* counting cycles, the simulator stops for ever in some loops with loads from it */
    { unsigned int vb; asm volatile("r0 = cfgbase\n r0 = asl(r0, #5)\n r1 = #0x38\n r0 = memw_phys(r1, r0)\n %0 = asl(r0, #16)" : "=r"(vb) :: "r0", "r1"); vt = (uint8_t *)(uintptr_t)vb; for (int i = 0; i < 2; i++) add_translation_fixed(1 + i, (void *)(uintptr_t)(vb + i * 0x400000u), (void *)(uintptr_t)(vb + i * 0x400000u), 6, 7); }
#else
    { static uint8_t mem[0x800000] __attribute__((aligned(4096))); vt = mem; }
#endif
    static uint8_t near_[7 * SC3_PPA_NEAR_B] __attribute__((aligned(128))); struct sc3_ppa *o = calloc(1, sizeof *o); o->near = near_; for (size_t i = 0; i < sizeof near_; i += 32u) *(volatile uint32_t *)(near_ + i) = 1u; uint32_t x = 12345; const uint32_t W = 64; /* tiles; the simulator counts only some 100,000 cycles a second: little data, and that repeated */ o->vtcm = vt; o->qg = qg; o->gated = ga; o->y = y; o->M = 2; list_bias(o);
#ifdef ROWS
    o->pos = 100000; o->M = 32; struct plan *p = plan_at(o, 0); { uint32_t *d = (uint32_t *)list_slot(o, 0, 0); for (uint32_t i = 0; i < 2304; i++) d[i] = i % 72 < 64 ? i * 0x01030507u : 0x3A800000u + i * 4096u; }
    { const uint32_t n = ROWS; p->group[0] = 0; p->group[1] = n; for (uint32_t i = 0; i < n; i++) plan_news(p)[i] = i * 8 / n << 18 | (1000 + i * 9); 
#ifndef SC3_PP_INT
    unsigned long long u[3]; list_tile(o, 0, 0, 0, 0); list_tile(o, 0, 0, 0, 1); u[0] = hexagon_sim_read_pcycles(); list_tile(o, 0, 0, 0, 0); u[1] = hexagon_sim_read_pcycles(); list_tile(o, 0, 0, 0, 1); u[2] = hexagon_sim_read_pcycles(); printf("PART %u new pools in a tile: keys %d, values %d cycles\n", (unsigned)n, (int)(u[1] - u[0]), (int)(u[2] - u[1])); 
#endif
    }
#ifdef SC3_PP_INT
#ifdef NEW_ROWS /* rows in 4 and 5 bits: first unpacked in VTCM, or taken apart where they are used */
    for (uint32_t kd = 1; kd < 3; kd++) for (uint32_t d = 0; d < 2; d++) { const uint32_t n = ROWS; o->kinds = SC3_KV_TYPES(kd, kd); o->direct = d; unsigned long long t0 = 0, t1 = 0; uint8_t *z = ai_slot(o, 0, 0);
        for (int k = 0; k < 2; k++) { memcpy(z, list_slot(o, 0, 1), 9216); memcpy(z + 9216, list_slot(o, 0, 1), 9216); t0 = hexagon_sim_read_pcycles(); if (!d) { list_full(o, z, 0, 0); list_full(o, z + 9216, 0, 1); } ai_group(o, 0, 0, 0); t1 = hexagon_sim_read_pcycles(); }
        printf("PART %s bits, %s: %u new pools, %d cycles a pool\n", kd == 1 ? "5" : "4", d ? "in place" : "unpacked first", (unsigned)n, (int)(t1 - t0) / (int)n); }
    o->kinds = 0; o->direct = 0;
#endif
    { const uint32_t n = ROWS; uint8_t *z = ai_slot(o, 0, 0); memcpy(z, list_slot(o, 0, 0), 9216); memcpy(z + 9216, list_slot(o, 0, 0), 9216); ai_group(o, 0, 0, 0); const unsigned long long a = hexagon_sim_read_pcycles(); ai_group(o, 0, 0, 0); printf("PART integers: %u new pools, keys and values %d cycles, %d a pool\n", (unsigned)n, (int)(hexagon_sim_read_pcycles() - a), (int)(hexagon_sim_read_pcycles() - a) / (int)n); }
#endif
    printf("DONE\n"); return 0;
#else
    struct plan *p = plan_at(o, 0); p->n = 2; p->words = W; p->bits = 512; for (uint32_t i = 0; i < 4 * W; i++) { x = x * 1664525u + 1013904223u; plan_bits(p, 0)[i] = x ^ x >> 13; }
    { __fp16 *s = (__fp16 *)big; for (uint32_t i = 0; i < 4096u; i++) { x = x * 1664525u + 1013904223u; s[i] = (float)(x >> 20) / 256.f - 4.f; } for (uint32_t t = 0; t < W * 2048u; t += 8192u) vcopy(list_sc(o, 0) + t, big, 8192u); } for (int i = 0; i < 2 * 4096; i++) qg[i] = (i * 7 % 97 - 48) / 8.f; { __fp16 *t = (__fp16 *)big; for (int i = 0; i < 8 * 1024; i++) t[i] = (i * 5 % 89 - 44) / 16.f; vcopy(vt + SC3_PPL_OT, big, 16384); }
    unsigned long long a = hexagon_sim_read_pcycles(); int rc = list_soft(o, 0, 0); unsigned long long b = hexagon_sim_read_pcycles(); list_gate(o, 0, 0, 2); list_gate(o, 0, 0, 2); unsigned long long c = hexagon_sim_read_pcycles(); list_gate(o, 0, 0, 2); unsigned long long d = hexagon_sim_read_pcycles();
    printf("PART softmax %.1f cycles a tile (rc %d), gate %.0f a row\nDONE\n", (double)(b - a) / W, rc, (double)(d - c) / 2);
#ifdef SC3_PP_INT
    ai_banks(o); uint16_t *z = (uint16_t *)big; for (int i = 0; i < 20 * 1024; i++) z[i] = 32768 + (i * 5 % 8900 - 4400); vcopy(AI(o, AI_OT), big, 40960); for (uint32_t i = 0; i < 4096u; i++) { x = x * 1664525u + 1013904223u; z[i] = 30000 + (x >> 19); }
#define SCORES_IN for (uint32_t t = 0; t < W * 2048u; t += 8192u) vcopy(ai_sc(o, 0) + t, big, 8192u)
    SCORES_IN; o->qn = (__fp16 *)y;
    ai_masks(o, 0); a = hexagon_sim_read_pcycles(); ai_masks(o, 0); const unsigned long long a1 = hexagon_sim_read_pcycles(); (void)ai_soft(o, 0, 0, 0); SCORES_IN;  b = hexagon_sim_read_pcycles(); rc = ai_soft(o, 1, 0, 0); c = hexagon_sim_read_pcycles(); p->n = 4; SCORES_IN; ai_masks(o, 1); (void)ai_soft2(o, 1, 0, 0); SCORES_IN; /* once before, as for the others: code and masks are then in the cache */ const unsigned long long t2 = hexagon_sim_read_pcycles(); (void)ai_soft2(o, 1, 0, 0); printf("PART integers: softmax, two pairs together %.1f cycles a tile and pair\n", (double)(hexagon_sim_read_pcycles() - t2) / (2 * W)); p->n = 2; c = c - b; b = hexagon_sim_read_pcycles(); c += b; ai_gate(o, 0, 0, 2); d = hexagon_sim_read_pcycles(); ai_gate(o, 0, 0, 2); const unsigned long long f = hexagon_sim_read_pcycles(); ai_query(o, 0); const unsigned long long g = hexagon_sim_read_pcycles(); ai_query(o, 0);
    printf("PART integers: mask %.1f and softmax %.1f cycles a tile (rc %d), gate %.0f a row, query %.0f a row\nDONE\n", (double)(a1 - a) / W, (double)(c - b) / W, rc, (double)(f - d) / 2, (double)(hexagon_sim_read_pcycles() - g) / 2);
#endif
    return 0;
#endif
}
