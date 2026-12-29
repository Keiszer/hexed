#ifndef SC3_PP_ORDER_H
#define SC3_PP_ORDER_H
#include <stdint.h>
/* The list a batch leaves for the next single token: the 512 different pools at l, all below most (at most 262,144), in rising order, and at sel their rows, four each. One thread does this once an
 * attention layer while the others wait, so nothing is compared: up to 65,536 pools a bit for each, read in order; above that by counting, in two rounds of nine bits. Room for both: sel, 2,048 words */
static inline void sc3_ppe_order(uint32_t *restrict l, uint32_t *restrict sel, uint32_t most) {
    uint32_t rising = 1u; for (uint32_t i = 1; i < 512u; i++) rising &= (uint32_t)(l[i - 1u] < l[i]);
    if (!rising && most <= 65536u) {
        uint64_t *restrict m = (uint64_t *)(void *)sel; const uint32_t n = (most + 63u) / 64u; uint32_t g = 0;
        for (uint32_t i = 0; i < n; i++) m[i] = 0u;
        for (uint32_t i = 0; i < 512u; i++) m[l[i] >> 6] |= 1ull << (l[i] & 63u);
        for (uint32_t i = 0; i < n; i++) for (uint64_t w = m[i]; w; w &= w - 1u) l[g++] = i * 64u + (uint32_t)__builtin_ctzll(w);
    } else if (!rising) {
        uint32_t *restrict t = sel, *restrict c = sel + 512u, *restrict d = c + 512u, x = 0, y = 0;
        for (uint32_t i = 0; i < 1024u; i += 2u) *(uint64_t *)(void *)(c + i) = 0u;
        for (uint32_t i = 0; i < 512u; i++) { const uint32_t v = l[i]; c[v & 511u]++; d[v >> 9]++; }
        for (uint32_t i = 0; i < 512u; i++) { const uint32_t p = c[i], q = d[i]; c[i] = x; d[i] = y; x += p; y += q; }
        for (uint32_t i = 0; i < 512u; i++) { const uint32_t v = l[i]; t[c[v & 511u]++] = v; }
        for (uint32_t i = 0; i < 512u; i++) { const uint32_t v = t[i]; l[d[v >> 9]++] = v; }
    }
    uint64_t *restrict s = (uint64_t *)(void *)sel;
    for (uint32_t k = 0; k < 512u; k++) { const uint64_t v = l[k] * 4u, w = v | (v | 1u) << 32; s[2u * k] = w; s[2u * k + 1u] = w | 0x200000002ull; }
}
#endif
