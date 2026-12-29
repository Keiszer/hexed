/* for ctl.c: the phases as checks of what must be there while they run */
#define LOOK(p, want, ...) do { const uint32_t v_ = ld(p); if (v_ != (want)) bad(__VA_ARGS__, v_, (uint32_t)(want)); } while (0)
static void secs_here(struct sc3_df2 *o, uint32_t s, const char *what) { const uint32_t b = (o->f->sec_b[s] / 7u + 128u) & ~127u; for (uint32_t a = 0; a < o->f->sec_b[s]; a += b) LOOK(o->vtcm + O_PAR + (s & 1u) * SC3_DF2_PAR_B + a, 0x5E000000u + s, "%s: section %x for %x", what); }
/* the last results of matrix m, at the place out */
static void results_here(struct sc3_df2 *o, uint32_t m, uint32_t out, const char *what) { LOOK(o->vtcm + out + (o->f->m[m].R / 64u - 1u) * 4096u, 0xD0000000u + m, "%s: results of matrix %x for %x", what); }
static int p_init(struct sc3_df2 *o, uint32_t tid) { if (o->n) secs_here(o, 0u, "start"); nap(); if (o->n) secs_here(o, 0u, "start"); return 0; }
static int p_norm(struct sc3_df2 *o, uint32_t l, uint32_t tid) { if (l && o->M) results_here(o, SC3_DF2_M(l - 1u, SC3_DF2_DOWN), O_OUT, "norm"); if (!l && o->n) results_here(o, SC3_DF2_FC, O_OUT, "norm"); for (int i = 0; i < 2; i++) { secs_here(o, 1u + l, "norm"); if (l || o->n) secs_here(o, l, "norm, the layer before"); nap(); } return 0; }
static int p_conv(struct sc3_df2 *o, uint32_t l, uint32_t tid, uint32_t mlp) { if (o->M) results_here(o, SC3_DF2_M(l, mlp ? SC3_DF2_MP : SC3_DF2_AP), O_OUT, "conv"); nap(); secs_here(o, 1u + l, "conv"); return 0; }
static void keys_here(struct sc3_df2 *o, uint32_t l, const char *what) { for (uint32_t h = 0; h < 2; h++) for (uint32_t g = 1; g < o->kt; g++) for (uint32_t d = 0; d < 4; d++) { LOOK(o->vtcm + O_KEY + ((h * o->kt + g) * 4u + d) * TILE, 0x4B000000u + l, "%s: key of layer %x for %x", what); LOOK(o->vtcm + O_VAL + ((h * 4u + d) * o->kt + g) * TILE, 0x4B000000u + l, "%s: value of layer %x for %x", what); } }
static int p_heads(struct sc3_df2 *o, uint32_t l, uint32_t tid) { keys_here(o, l, "heads"); if (o->M) results_here(o, SC3_DF2_M(l, SC3_DF2_Q), O_OUT, "heads"); results_here(o, SC3_DF2_M(l, SC3_DF2_V), O_KVO + 8u * TILE, "heads"); nap(); keys_here(o, l, "heads"); return 0; }
static int p_sums(struct sc3_df2 *o, uint32_t tid) { nap(); return 0; }
static int p_norm2(struct sc3_df2 *o, uint32_t l, uint32_t tid) { results_here(o, SC3_DF2_M(l, SC3_DF2_O), O_OUT, "norm2"); nap(); secs_here(o, 1u + l, "norm2"); return 0; }
static int p_glu(struct sc3_df2 *o, uint32_t l, uint32_t tid) { results_here(o, SC3_DF2_M(l, SC3_DF2_GATE), O_UG + 192u * TILE, "glu"); results_here(o, SC3_DF2_M(l, SC3_DF2_UP), O_UG, "glu"); nap(); return 0; }
static int p_last(struct sc3_df2 *o, uint32_t tid) { secs_here(o, 6u, "last"); nap(); secs_here(o, SC3_DF2_NL, "last"); return 0; }
static int p_short(struct sc3_df2 *o, uint32_t tid) { results_here(o, SC3_DF2_P, O_OUT, "short"); results_here(o, SC3_DF2_SEL, O_KVO, "short"); nap(); return 0; }
static void thin(struct sc3_df2 *o, uint32_t t, uint32_t *to) { if (o->nc[t] != o->nb) bad("row %x saw %x blocks", t, o->nc[t], 0); }
static void p_strips(struct sc3_df2 *o) {}
static int p_exact(struct sc3_df2 *o, dma_ring *r, uint32_t tid) { return 0; }
static void p_out(struct sc3_df2 *o, uint32_t tid) {}
static int select_step(struct sc3_df2 *o, uint32_t tid) { const uint32_t b = get(&o->anext[tid]), t = tid + 1u; if (b >= o->nb) return 2; if (get(&o->adone) <= b) return 0; const uint32_t first = o->nseq - o->f->m[SC3_DF2_A].nblk, gr = sc3_df2_group(o->f), g = first + b / ((gr - 1u) << sc3_df2_four(o->f, SC3_DF2_A)) * gr;
    for (int i = 0; i < 2; i++) { LOOK(o->vtcm + O_AOUT + b % SLOTS * 8192u, 0xA0000000u + b, "%sresults of block %x for %x", ""); LOOK(o->vtcm + O_RING + g % SLOTS * SC3_DF2_BLK, blk_of(o, g), "%sscales: block %x for %x", ""); if (b % 16 == 5) nap(); }
    o->nc[t]++; put(&o->anext[tid], b + 1u); return 1; }
