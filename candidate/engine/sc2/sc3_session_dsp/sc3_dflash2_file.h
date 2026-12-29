#ifndef SC3_DFLASH2_FILE_H
#define SC3_DFLASH2_FILE_H
/* The weights of the DFlash2 drafter as the NPU reads them (SC3_DFLASH2, default OFF). Written by cli/quasar/df2_pack.c, read by sc3_dflash2.c; for host and DSP.
 *
 * A header page, then 7 sections of parameters (fc; the five layers; the end), then the stream: all matrices in the order of use, in blocks of 64 KB.
 * A matrix is stored as sc3_pp_int.h multiplies it: pairs of strips of 32 outputs, a pair has K / 32 tiles of 2,048 bytes: 1,024 of the first strip, then of the second; there word j of
 * vector v holds the inputs 4 v .. 4 v + 3 of output j as signed bytes, w = round(weight / s), |w| <= 127, s an output's own scale.
 * Behind it in the section: each strip's bank, 256 bytes, then each strip's scales, 128 bytes: s 2^(sh - 6) in half precision, twice a word. sh: the smallest exponent for which no
 * sum of inputs of at most 2^17.5 as a vector can leave 16 bits (int_bank_fit).
 * A matrix with 4 bits (four): |w| <= 7, 1,024 bytes a tile: 512 of the first strip, then of the second; there byte b (0 .. 3) of word j of vector v (0 .. 3) holds input 8 v + b of output j in its lower
 * half and input 8 v + 4 + b in the upper one. So the matrix unit takes it as weight.n:deep, with the same results as the same numbers in bytes (xbench kind 10, 8 Elite, 2026-12-28).
 * The short output matrix A comes in groups of 32 blocks: one with the banks of the group and, from its middle, the scales, then 31 of weights; with 4 bits 16 and 15. */
#include <stdint.h>
#define SC3_DF2_MAGIC   0x32464453u
#define SC3_DF2_VERSION 1u
#define SC3_DF2_NL      5u
#define SC3_DF2_D       2048u
#define SC3_DF2_H       128u
#define SC3_DF2_QH      16u
#define SC3_DF2_KH      2u
#define SC3_DF2_KV      (SC3_DF2_KH * SC3_DF2_H)
#define SC3_DF2_FF      6144u
#define SC3_DF2_TAPS    5u
#define SC3_DF2_WIN     2048u   /* sliding window, a block's own positions included */
#define SC3_DF2_RANK    256u    /* of the selector */
#define SC3_DF2_TOPK    16u
#define SC3_DF2_BLK     65536u
#define SC3_DF2_GROUP   32u     /* blocks a group of A */
#define SC3_DF2_PAR_B   393216u /* the most a section holds */
/* matrices: fc, then ten a layer, then three */
enum { SC3_DF2_AP, SC3_DF2_Q, SC3_DF2_K, SC3_DF2_V, SC3_DF2_O, SC3_DF2_MP, SC3_DF2_UP, SC3_DF2_GATE, SC3_DF2_DOWN, SC3_DF2_PER };
#define SC3_DF2_FC      0u
#define SC3_DF2_M(l, m) (1u + (l) * SC3_DF2_PER + (m))
#define SC3_DF2_SEL     SC3_DF2_M(SC3_DF2_NL, 0u)
#define SC3_DF2_P       (SC3_DF2_SEL + 1u)
#define SC3_DF2_A       (SC3_DF2_SEL + 2u)
#define SC3_DF2_NM      (SC3_DF2_SEL + 3u)
#define SC3_DF2_NSEC    7u
struct sc3_df2_mat { uint32_t R, K, blk, nblk, bank, scale; }; /* first block in the stream, how many; places in its section (A: 0, in the blocks) */
/* floats at the start of a section. fc: hidden_norm; the end: norm. A layer: as below */
struct sc3_df2_floats { float in[2048], post[2048], ab[2][2][2048], mb[2][2][2048], qn[128], kn[128]; }; /* base kernels: [before, after][this token, the one before it] */
struct sc3_df2_file {
    uint32_t magic, version, vocab, rank;       /* rank: inputs of A */
    uint32_t nblk, four[2], spare; uint64_t bytes, stream; /* of the file; the stream's place */
    uint64_t sec[SC3_DF2_NSEC]; uint32_t sec_b[SC3_DF2_NSEC], spare2;
    struct sc3_df2_mat m[SC3_DF2_NM];
};
_Static_assert(sizeof(struct sc3_df2_file) <= 4096u && sizeof(struct sc3_df2_floats) == 82944u, "header page of the drafter");
static inline uint32_t sc3_df2_four(const struct sc3_df2_file *f, uint32_t m) { return f->four[m / 32u] >> m % 32u & 1u; } /* the matrix has 4 bits a weight */
static inline uint32_t sc3_df2_group(const struct sc3_df2_file *f) { return sc3_df2_four(f, SC3_DF2_A) ? SC3_DF2_GROUP / 2u : SC3_DF2_GROUP; }
static inline uint32_t sc3_df2_sec(uint32_t m) { return m == SC3_DF2_FC ? 0u : m >= SC3_DF2_SEL ? 6u : 1u + (m - 1u) / SC3_DF2_PER; }
/* the layout, from vocab, rank and what f->four says: fills all but magic, version and four. 0 if they do not fit */
static inline int sc3_df2_layout(struct sc3_df2_file *f, uint32_t vocab, uint32_t rank) {
    static const uint16_t rk[SC3_DF2_PER][2] = { { 512, 2048 }, { 2048, 2048 }, { 256, 2048 }, { 256, 2048 }, { 2048, 2048 }, { 512, 2048 }, { 6144, 2048 }, { 6144, 2048 }, { 2048, 6144 } };
    if (!vocab || vocab % 64u || (rank != 512u && rank != 1024u)) return 0;
    uint32_t blk = 0u, use[SC3_DF2_NSEC]; for (uint32_t s = 0; s < SC3_DF2_NSEC; s++) use[s] = s && s < 6u ? (uint32_t)sizeof(struct sc3_df2_floats) : 8192u;
    f->vocab = vocab; f->rank = rank;
    for (uint32_t i = 0; i < SC3_DF2_NM; i++) {
        struct sc3_df2_mat *m = &f->m[i]; const uint32_t s = sc3_df2_sec(i); m->blk = blk; m->bank = m->scale = 0u;
        if (i == SC3_DF2_FC) { m->R = 2048u; m->K = 10240u; } else if (i == SC3_DF2_SEL) { m->R = 256u; m->K = 2048u; } else if (i == SC3_DF2_P) { m->R = rank; m->K = 2048u; } else if (i == SC3_DF2_A) { m->R = vocab; m->K = rank; }
        else { m->R = rk[(i - 1u) % SC3_DF2_PER][0]; m->K = rk[(i - 1u) % SC3_DF2_PER][1]; }
        const uint32_t w = (uint32_t)((((uint64_t)m->R * m->K >> sc3_df2_four(f, i)) + SC3_DF2_BLK - 1u) / SC3_DF2_BLK), gr = sc3_df2_group(f); if (sc3_df2_four(f, i) && i != SC3_DF2_A && m->K % 2048u) return 0;
        if (i == SC3_DF2_A) m->nblk = w + (w + gr - 2u) / (gr - 1u);
        else { m->nblk = w; m->bank = use[s]; m->scale = use[s] + m->R / 32u * 256u; use[s] = m->scale + m->R / 32u * 128u; }
        blk += m->nblk;
    }
    f->nblk = blk; uint64_t at = 4096u;
    for (uint32_t s = 0; s < SC3_DF2_NSEC; s++) { if (use[s] > SC3_DF2_PAR_B) return 0; f->sec[s] = at; f->sec_b[s] = use[s]; at = (at + use[s] + 4095u) & ~4095ull; }
    f->stream = (at + SC3_DF2_BLK - 1u) & ~(uint64_t)(SC3_DF2_BLK - 1u); f->bytes = f->stream + (uint64_t)blk * SC3_DF2_BLK; return 1;
}
#endif
