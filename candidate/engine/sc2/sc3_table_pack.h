/* The packers of kernels 761, 762 and 765 to 769 (IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S) by tables: the same bytes as iq3_pack and iq2_pack, which go weight by weight, several times as fast.
 * A tile of 32 weights of a row leaves up to 16 bytes in a strip. Each of its 4 or 8 grid numbers, 4 groups of signs and, with 768, its scale changes bits of its own: the bytes are those of a tile of zeros, changed (XOR) by one table entry
 * for each of them. The tables are made with the ordinary packers, so there is no second description of a layout. Host only; include after sc3_iq2_pack.h and sc3_iq3_pack.h. Test: sim-test/iq2/table_pack.c */
#ifndef SC3_TABLE_PACK_H
#define SC3_TABLE_PACK_H
#include <pthread.h>
typedef struct { uint64_t a, b; } tp_16; /* a: the tile's first two vectors; b: the third (761, 762), above it the bits that several tiles share (762, 767, 769), as tile 0 has them */
struct tp_tab { tp_16 zero, idx[8][1024], sign[4][256], scale[16]; };
static struct tp_tab *tp_of[8]; static pthread_once_t tp_once = PTHREAD_ONCE_INIT;
#define TP_KIND(m) ((m) == 761 ? 0 : (m) == 762 ? 1 : (m) >= 765 && (m) <= 769 ? (int)(m) - 763 : -1)
#define TP_S(m) ((m) == 767 || (m) == 769) /* IQ2_S */
static uint64_t tp_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint8_t *tp_tile(uint32_t m, uint8_t *B, int t) { return m == 761 ? B + 384 * t : m == 762 ? B + (t >> 1) * 896 + 128 + (t & 1) * 384 : m == 767 ? B + (t / 4 * 9 + 1 + t % 4 * 2) * 128 : m == 769 ? B + (t / 2 * 5 + 1 + t % 2 * 2) * 128 : B + 256 * t; }
static tp_16 tp_make1(uint32_t m, const uint8_t *q) { /* what the ordinary packer leaves of tile 0 of block q */
    uint8_t s[8192] = { 0 }; (m == 761 || m == 762 ? iq3_pack : iq2_pack)(m, q, 0, s, 1, 0, 0); const uint8_t *w = tp_tile(m, s, 0);
    return (tp_16){ tp_u32(w) | tp_u32(w + 128) << 32, m == 761 ? tp_u32(w + 256) : m == 762 ? tp_u32(w + 256) | (tp_u32(s) & 0x55555555u) << 32 : m == 767 ? (tp_u32(s) & 0x03030303u) << 32 : m == 769 ? (tp_u32(s) & 0x0F0F0F0Fu) << 32 : 0u }; } /* of the shared bits only tile 0's: the zeros of the other tiles have bits there, too */
static tp_16 tp_xor(tp_16 x, tp_16 y) { return (tp_16){ x.a ^ y.a, x.b ^ y.b }; }
static void tp_make(void) {
    static const uint32_t M[7] = { 761, 762, 765, 766, 767, 768, 769 };
    for (int n = 0; n < 7; n++) { const uint32_t m = M[n]; struct tp_tab *T = calloc(1, sizeof *T); if (!T) continue; uint8_t q[128] = { 0 }; T->zero = tp_make1(m, q);
        const int iq3 = m == 761 || m == 762, ng = iq3 ? 8 : 4, ni = TP_S(m) ? 1024 : m == 762 || m == 766 ? 512 : 256, ns = m == 762 || TP_S(m) ? 256 : 128;
        for (int i = 0; i < ng; i++) for (int e = 0; e < ni; e++) { memset(q, 0, sizeof q); if (m == 766) { q[2 + 2 * i] = (uint8_t)e; q[3 + 2 * i] = (uint8_t)(e >> 8); } else { q[2 + i] = (uint8_t)e; if (m == 762) q[66] = (uint8_t)((e >> 8) << i); if (TP_S(m)) q[66] = (uint8_t)((e >> 8) << 2 * i); }
            T->idx[i][e] = tp_xor(tp_make1(m, q), T->zero); }
        for (int g = 0; g < 4; g++) for (int e = 0; e < ns; e++) { memset(q, 0, sizeof q); const uint32_t aux = (uint32_t)e << (7 * g); if (m == 762) q[74 + g] = (uint8_t)e; else if (TP_S(m)) q[34 + g] = (uint8_t)e; else if (m == 766) q[3 + 2 * g] = (uint8_t)(e << 1); else memcpy(q + (m == 761 ? 66 : 6), &aux, 4);
            T->sign[g][e] = tp_xor(tp_make1(m, q), T->zero); }
        if (m == 768) for (uint32_t e = 0; e < 16u; e++) { memset(q, 0, sizeof q); const uint32_t aux = e << 28; memcpy(q + 6, &aux, 4); T->scale[e] = tp_xor(tp_make1(m, q), T->zero); }
        tp_of[TP_KIND(m)] = T; }
}
#define TP_IN(e) do { const tp_16 *const e_ = &(e); a ^= e_->a; b ^= e_->b; } while (0)
static inline __attribute__((always_inline)) void tp_block(const uint32_t m, const struct tp_tab *T, const uint8_t *q, uint8_t *strip, uint64_t nblk, uint64_t b_, uint32_t j) { /* as iq2_pack and iq3_pack, for one block */
    const uint64_t bv = m == 761 ? 24 : m == 762 ? 28 : m == 767 ? 18 : m == 769 ? 20 : 16, sv = m == 768 ? 0 : m == 766 || TP_S(m) ? 2 : 1; uint8_t *const B = strip + b_ * bv * 128 + 4 * j, *const S = strip + (nblk * bv + b_ * sv) * 128 + 4 * j;
    const int hp = j < 16 ? 2 * (int)j : 2 * ((int)j - 16) + 1; uint32_t u[2] = { 0, 0 }; memcpy(strip + nblk * (bv + sv) * 128 + b_ * 64 + 2 * hp, q, 2);
    for (int t = 0; t < 8; t++) { uint64_t a = T->zero.a, b = T->zero.b; uint32_t x = 0;
        if (m == 761 || m == 762) { const uint8_t *g = q + 2 + 8 * t; const uint32_t h = m == 762 ? q[66 + t] : 0u;
            #pragma GCC unroll 8
            for (int i = 0; i < 8; i++) TP_IN(T->idx[i][g[i] | (h >> i & 1u) << 8]);
            if (m == 761) memcpy(&x, q + 66 + 4 * t, 4);
            const uint32_t sc = m == 761 ? x >> 28 : (uint32_t)(q[106 + (t >> 1)] >> (4 * (t & 1))) & 15u; u[0] |= (sc & 7u) << (4 * t + 1) | (sc >> 3) << ((4 * t + 4) & 31);
            for (int i = 0; i < 4; i++) TP_IN(T->sign[i][m == 762 ? q[74 + 4 * t + i] : x >> 7 * i & 127u]); }
        else if (m == 766 || TP_S(m)) { const uint8_t sc = q[(TP_S(m) ? 74 : 66) + t]; u[0] |= (uint32_t)(sc & 15) << (4 * t); u[1] |= (uint32_t)(sc >> 4) << (4 * t);
            for (int i = 0; i < 4; i++) if (TP_S(m)) { TP_IN(T->idx[i][q[2 + 4 * t + i] | (uint32_t)(q[66 + t] >> 2 * i & 3) << 8]); TP_IN(T->sign[i][q[34 + 4 * t + i]]); }
                else { const uint32_t v = q[2 + 8 * t + 2 * i] | (uint32_t)q[3 + 8 * t + 2 * i] << 8; TP_IN(T->idx[i][v & 511u]); TP_IN(T->sign[i][v >> 9]); } }
        else { memcpy(&x, q + 6 + 8 * t, 4); for (int i = 0; i < 4; i++) { TP_IN(T->idx[i][q[2 + 8 * t + i]]); TP_IN(T->sign[i][x >> 7 * i & 127u]); } if (m == 768) TP_IN(T->scale[x >> 28]); else u[0] |= (x >> 28) << (4 * t); }
        uint8_t *const w = tp_tile(m, B, t); uint32_t v = (uint32_t)a; memcpy(w, &v, 4); v = (uint32_t)(a >> 32); memcpy(w + 128, &v, 4);
        if (m == 761 || m == 762) { v = (uint32_t)b; memcpy(w + 256, &v, 4); }
        if (m == 762 || TP_S(m)) { uint8_t *const h = m == 762 ? B + (t >> 1) * 896 : m == 769 ? B + (t >> 1) * 640 : B + t / 4 * 1152; v = (uint32_t)tp_u32(h) | (uint32_t)(b >> 32) << (m == 762 ? t & 1 : m == 769 ? 4 * (t & 1) : 2 * (t % 4)); memcpy(h, &v, 4); } }
    if (sv) memcpy(S, u, 4);
    if (sv == 2) memcpy(S + 128, u + 1, 4);
}
/* a whole matrix, dst all zeros; st: bytes of a strip, rp: rows a share, nt: strips a share. 0: another layout, or no memory for the tables: the ordinary way */
static int tp_pack(int m, const uint8_t *src, uint8_t *dst, uint64_t R, uint64_t nb, uint64_t rp, uint64_t nt, uint64_t st) {
    const int k = TP_KIND(m); if (k < 0) return 0;
    pthread_once(&tp_once, tp_make); const struct tp_tab *const T = tp_of[k]; if (!T) return 0;
#define TP_ALL(M, BB) case M: for (uint64_t r = 0; r < R; r++) for (uint64_t b = 0; b < nb; b++) tp_block(M, T, src + (r * nb + b) * BB, dst + (r / rp * nt + r % rp / 32) * st, nb, b, (uint32_t)(r % rp % 32)); return 1
    switch (m) { TP_ALL(761, 98); TP_ALL(762, 110); TP_ALL(765, 66); TP_ALL(766, 74); TP_ALL(767, 82); TP_ALL(768, 66); TP_ALL(769, 82); }
#undef TP_ALL
    return 0;
}
#endif
