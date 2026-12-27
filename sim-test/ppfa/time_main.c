/* cycles of a softmax part (two tokens, 188 tiles), of a gated row and of arranging new pools, with stalls; the code of SRC */
#include <stdio.h>
#include <stdlib.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_fa.c"
static uint8_t vt[0x800000] __attribute__((aligned(4096))); static __fp16 qg[2 * 8192] __attribute__((aligned(128))), ga[2 * 4096] __attribute__((aligned(128))), y[8192] __attribute__((aligned(128)));
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; static uint8_t near_[7 * SC3_PPA_NEAR_B] __attribute__((aligned(128))); struct sc3_ppa *o = calloc(1, sizeof *o); o->near = near_; uint32_t x = 12345; const uint32_t W = 188; o->vtcm = vt; o->qg = qg; o->gated = ga; o->y = y; o->M = 2; list_bias(o);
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
    struct plan *p = plan_at(o, 0); p->n = 2; p->words = W; p->bits = 512; for (uint32_t i = 0; i < 2 * W; i++) { x = x * 1664525u + 1013904223u; plan_bits(p, 0)[i] = x ^ x >> 13; }
    __fp16 *s = (__fp16 *)list_sc(o, 0); for (uint32_t i = 0; i < W * 1024; i++) { x = x * 1664525u + 1013904223u; s[i] = (float)(x >> 20) / 256.f - 4.f; } for (int i = 0; i < 2 * 8192; i++) qg[i] = (i * 7 % 97 - 48) / 8.f; __fp16 *t = (__fp16 *)(vt + SC3_PPL_OT); for (int i = 0; i < 8 * 1024; i++) t[i] = (i * 5 % 89 - 44) / 16.f;
    unsigned long long a = hexagon_sim_read_pcycles(); int rc = list_soft(o, 0, 0); unsigned long long b = hexagon_sim_read_pcycles(); list_gate(o, 0, 0, 2); list_gate(o, 0, 0, 2); unsigned long long c = hexagon_sim_read_pcycles(); list_gate(o, 0, 0, 2); unsigned long long d = hexagon_sim_read_pcycles();
    printf("PART softmax %.1f cycles a tile (rc %d), gate %.0f a row\nDONE\n", (double)(b - a) / W, rc, (double)(d - c) / 2);
#ifdef SC3_PP_INT
    ai_banks(o); uint16_t *z = (uint16_t *)ai_sc(o, 0); for (uint32_t i = 0; i < W * 1024; i++) { x = x * 1664525u + 1013904223u; z[i] = 30000 + (x >> 19); } uint16_t *e = (uint16_t *)AI(o, AI_OT); for (int i = 0; i < 20 * 1024; i++) e[i] = 32768 + (i * 5 % 8900 - 4400); o->qn = (__fp16 *)y;
    ai_masks(o, 0); a = hexagon_sim_read_pcycles(); ai_masks(o, 0); b = hexagon_sim_read_pcycles(); rc = ai_soft(o, 0, 0, 0); c = hexagon_sim_read_pcycles(); ai_gate(o, 0, 0, 2); d = hexagon_sim_read_pcycles(); ai_gate(o, 0, 0, 2); const unsigned long long f = hexagon_sim_read_pcycles(); ai_query(o, 0); const unsigned long long g = hexagon_sim_read_pcycles(); ai_query(o, 0);
    printf("PART integers: mask %.1f and softmax %.1f cycles a tile (rc %d), gate %.0f a row, query %.0f a row\nDONE\n", (double)(b - a) / W, (double)(c - b) / W, rc, (double)(f - d) / 2, (double)(hexagon_sim_read_pcycles() - g) / 2);
#endif
    return 0;
#endif
}
