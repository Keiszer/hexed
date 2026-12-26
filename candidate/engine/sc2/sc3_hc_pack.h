#ifndef SC3_HC_PACK_H
#define SC3_HC_PACK_H
/* Host-side packing of a hyper-connection down matrix (GGUF Q8_0, K = 8192,
 * R = 260 with the inject rows or 256 for the head) for sc3_qwen4_hc.c.
 *
 * Rows are grouped by 32 (R = 260 pads the ninth group with zero rows). One
 * tile is 32 rows x 32 columns: int8 [column][row] (1024 B), then the 32 row
 * scales as f32 (128 B). Tiles run over the groups first, then the columns, so
 * each of 8 threads reads one contiguous eighth of the columns. */
#include <stdint.h>
#include <string.h>
#define SC3_HC_K      8192u
#define SC3_HC_TILE   1152u
#define SC3_HC_NKT    (SC3_HC_K / 32u)
static inline uint32_t sc3_hc_groups(uint32_t R) { return (R + 31u) / 32u; }
static inline uint64_t sc3_hc_down_bytes(uint32_t R) { return (uint64_t)sc3_hc_groups(R) * SC3_HC_NKT * SC3_HC_TILE; }
/* 0, or -1 if a block scale is Inf or NaN. */
static inline int sc3_hc_pack_down(uint8_t *dst, const uint8_t *src, uint32_t R) {
    const uint32_t G = sc3_hc_groups(R);
    const uint64_t row = (uint64_t)SC3_HC_NKT * 34u;
    memset(dst, 0, sc3_hc_down_bytes(R));
    for (uint32_t kt = 0; kt < SC3_HC_NKT; kt++)
        for (uint32_t r = 0; r < R; r++) {
            uint8_t *t = dst + ((uint64_t)kt * G + r / 32u) * SC3_HC_TILE;
            const uint8_t *b = src + r * row + kt * 34u;
            uint32_t h = (uint32_t)b[0] | (uint32_t)b[1] << 8, e = (h >> 10) & 31u, m = h & 1023u, u;
            if (e == 31u) return -1;
            if (e == 0u) { float f = (float)m * 5.9604644775390625e-8f; memcpy(&u, &f, 4); } /* m * 2^-24 */
            else u = (e + 112u) << 23 | m << 13;
            u |= (h & 0x8000u) << 16;
            for (uint32_t c = 0; c < 32u; c++) t[c * 32u + r % 32u] = b[2u + c];
            memcpy(t + 1024u + (r % 32u) * 4u, &u, 4);
        }
    return 0;
}
#endif
