/* sc3_qk_bytes against sc3_qk_bytes_few on whole matrices as prompt batches unpack them, for K = 512, 2,048 and 4,096: same bytes, scales and sums? and cycles a tile. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_quasar_kern.h"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static uint8_t w[512u << 10] __attribute__((aligned(4096))), o[2][256u << 10] __attribute__((aligned(4096))); static float sc[2][64] __attribute__((aligned(128))); static int32_t su[2][64] __attribute__((aligned(128)));
#ifndef FEW_BUG
#define FEW_BUG 0 /* 1 the other order, 2 the wrong strip, 3 one scale wrong in its last bit, 4 one sum too high */
#endif
#define ONE(m, w, K, d, r, o, sc, su) SC3_QK_BYTES_ONE(m, w, K, d, r, o, sc, su) /* the way the engine calls it */
#define TM(e) ({ unsigned long long t = 0; for (int i = 0; i < 3; i++) { t = hexagon_sim_read_pcycles(); e; t = hexagon_sim_read_pcycles() - t; } (double)t / (2.0 * K / 32); })
int main(int ac, char **av) { const uint32_t only = ac > 1 ? (uint32_t)atoi(av[1]) : 0u; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; static const uint32_t M[] = { 752, 753, 646, 740, 756, 761, 762 }, KS[] = { 256, 512, 2048, 4096 }; uint32_t r = 3; int bad = 0, seen = 0;
    for (uint32_t i = 0; i < sizeof w / 2; i++) { r = r * 1664525u + 1013904223u; ((uint16_t *)w)[i] = (uint16_t)((r >> 8 & 0x83FF) | (11 + (r >> 26) % 6) << 10); } /* every half a usable scale */
    for (uint32_t i = 0; i < 7u; i++) for (uint32_t k = 0; k < 4u; k++) { const uint32_t m = M[i], K = KS[k]; for (uint32_t d = 0; d < 2u; d++) { if ((only && m != only) || !sc3_qk_bytes_ok(m, K, d) || !sc3_qk_tiles_ok(m, K)) continue; /* the engine asks both: strips that are not whole vectors (K = 256 in most formats) are read wrongly by either way, and refused */ seen++; memset(o, 0, sizeof o);
        const double a = TM({ sc3_qk_bytes(m, w, K, d, 0, 1, o[0], sc[0], su[0]); sc3_qk_bytes(m, w, K, d, 1, 2, o[0], sc[0], su[0]); }), b = TM({ ONE(m, w, K, d, 0, o[1], sc[1], su[1]); ONE(m, w, K, d ^ (FEW_BUG == 1), FEW_BUG != 2, o[1], sc[1], su[1]); if (FEW_BUG == 3) ((uint32_t *)sc[1])[37] ^= 1u; if (FEW_BUG == 4) su[1][K / 32u % 64u]++; });
        { /* the ordinary way reads a strip that begins inside a vector as it reads an aligned one */
            static uint8_t al[256u << 10] __attribute__((aligned(4096))), o2[256u << 10] __attribute__((aligned(4096))); static float s2[64] __attribute__((aligned(128))); static int32_t u2[64] __attribute__((aligned(128))); const size_t sb = K / 32u * sc3_qk_tile_bytes(m);
            memset(o2, 0, sizeof o2); memcpy(al, w, sb); sc3_qk_bytes(m, al, K, d, 0, 1, o2, s2, u2); memcpy(al, w + sb, sb); sc3_qk_bytes(m, al - sb, K, d, 1, 2, o2, s2, u2);
            if (memcmp(o2, o[0], sizeof o2) || memcmp(s2, sc[0], 256) || memcmp(u2, su[0], 256)) { bad = 1; printf("bytes %u K %u order %u: the ordinary way DIFFERS from aligned strips\n", (unsigned)m, (unsigned)K, (unsigned)d); } }
        const int e = memcmp(o[0], o[1], sizeof o[0]) || memcmp(sc[0], sc[1], 256) || memcmp(su[0], su[1], 256); bad |= e; printf("bytes %u K %u order %u: %.1f -> %.1f cycles a tile %s\n", (unsigned)m, (unsigned)K, (unsigned)d, a, b, e ? "DIFFERS" : "equal"); } }
    printf("%d cases\n%s\n", seen, bad ? "FAIL" : "PASS"); return bad; }
