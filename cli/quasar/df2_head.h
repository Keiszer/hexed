#ifndef DF2_HEAD_H
#define DF2_HEAD_H
/* The header of a drafter's file (.df2, version 2), written by "hexed brew" (cli/hexed/df2_file.h says what follows it) and read by the engine's host program. It says everything about the
 * drafter: sizes, which layers of the main model it reads, its mask token. Nothing about a drafter is known in any other way.
 * df2_fit: whether THIS engine can draft with it. The engine's own program for the NPU is still built for one size (sc3_dflash2_file.h); that is a property of the engine, not of the file.
 * For C and C++. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef __cplusplus
#define _Static_assert static_assert
#endif
#include "../../candidate/engine/sc2/sc3_session_dsp/sc3_dflash2_file.h"
#define DF2_VERSION 2u
#define DF2_VERSION_FOUR 3u /* as 2, with matrices of 4 bits (four): engines before 2026-12-28 say that they cannot read it */
#define DF2_MAX_TAPS 32u
struct df2_mat { uint32_t R, K, blk, nblk, bank, scale, rows, cols; }; /* stored outputs and inputs; first block and how many; places in the section; real outputs and inputs */
struct df2_sec { uint64_t at; uint32_t bytes, spare; };
struct df2_head {
    uint32_t magic, version, header, n_mat, n_sec, mat_at, sec_at, nblk; uint64_t bytes, stream;
    uint32_t layers, width, heads, kv_heads, head, ff, window, block, conv_group, sel_rank, top_k, causal, mask, vocab, rank, n_taps;
    float theta, eps, embd_scale, logit_scale; uint32_t taps[DF2_MAX_TAPS]; uint32_t mixed, four[2], spare[57]; /* four: a bit for each matrix whose weights have 4 bits, sc3_dflash2_file.h */ /* mixed: of a main model with several streams it reads the next layer's own mix of them, not their mean */
};
_Static_assert(sizeof(struct df2_head) == 496 && sizeof(struct df2_mat) == 32 && sizeof(struct df2_sec) == 16, "header of a drafter's file");
/* page: the first 4,096 bytes of the file, size: of the whole file. 1: the engine can use it; page is then the header the engine reads, and *mask the drafter's mask token. 0: why says why not.
 * Version 1 has no sizes in it; it was only ever made for the engine's own size, with the mask token old_mask. */
static inline int df2_fit(uint8_t *page, uint64_t size, uint32_t vocab, uint32_t old_mask, uint32_t *mask, char *why, size_t cap) {
    static const uint32_t taps[] = { 19u, 23u, 27u, 31u, 35u }; /* the main model's layers whose results this engine keeps for a drafter (SC3_CHAIN_F_TAP) */
    struct df2_head h; struct sc3_df2_file f; memcpy(&h, page, sizeof h); if (size < 4096u || h.magic != SC3_DF2_MAGIC) { snprintf(why, cap, "it is no drafter's file"); return 0; }
    if (h.version == SC3_DF2_VERSION) { memcpy(&f, page, sizeof f); if (f.four[0] | f.four[1]) { snprintf(why, cap, "it has no valid header"); return 0; } if (f.bytes != size || f.vocab != vocab) { snprintf(why, cap, f.bytes != size ? "it is not complete" : "it belongs to another main model"); return 0; } *mask = old_mask; return 1; }
    if (h.version != DF2_VERSION && h.version != DF2_VERSION_FOUR) { snprintf(why, cap, "it has version %u of the format, this engine reads 1 to 3", h.version); return 0; }
    if ((h.version == DF2_VERSION && (h.four[0] | h.four[1])) || h.four[1] >> (SC3_DF2_NM - 32u)) { snprintf(why, cap, "it has no valid header"); return 0; }
    if (h.bytes != size) { snprintf(why, cap, "it is not complete"); return 0; } if (h.vocab != vocab) { snprintf(why, cap, "it belongs to another main model: it knows %u tokens, this one has %u", h.vocab, vocab); return 0; }
    const struct { const char *what; uint32_t is, can; } t[] = { { "layers", h.layers, SC3_DF2_NL }, { "width", h.width, SC3_DF2_D }, { "attention heads", h.heads, SC3_DF2_QH }, { "key heads", h.kv_heads, SC3_DF2_KH }, { "numbers a head", h.head, SC3_DF2_H }, { "inner values", h.ff, SC3_DF2_FF },
        { "tokens of window", h.window, SC3_DF2_WIN }, { "tokens a block", h.block, 8u }, { "channels a convolution", h.conv_group, 16u }, { "numbers in the selector", h.sel_rank, SC3_DF2_RANK }, { "candidates", h.top_k, SC3_DF2_TOPK }, { "looking back only", h.causal, 1u }, { "layers read", h.n_taps, SC3_DF2_TAPS } };
    for (size_t i = 0; i < sizeof t / sizeof t[0]; i++) if (t[i].is != t[i].can) { snprintf(why, cap, "this engine cannot draft with its size yet (%s: %u, the engine is built for %u)", t[i].what, t[i].is, t[i].can); return 0; }
    for (uint32_t i = 0; i < SC3_DF2_TAPS; i++) if (h.taps[i] != taps[i]) { snprintf(why, cap, "it reads layer %u of the main model, this engine keeps layer %u for it", h.taps[i], taps[i]); return 0; }
    if (h.mixed != 1u) { snprintf(why, cap, "it reads the mean of the main model's streams, this engine keeps each layer's own mix of them"); return 0; }
    if (h.theta != 1e7f || h.eps != 1e-6f || h.embd_scale != 1.f || h.logit_scale != 1.f || h.mask >= vocab) { snprintf(why, cap, "it calculates with other constants than this engine"); return 0; }
    memset(&f, 0, sizeof f); f.magic = SC3_DF2_MAGIC; f.version = SC3_DF2_VERSION; f.four[0] = h.four[0]; f.four[1] = h.four[1]; int same = sc3_df2_layout(&f, vocab, h.rank) && f.bytes == h.bytes && f.stream == h.stream && f.nblk == h.nblk && h.header == 4096u && h.n_mat == SC3_DF2_NM && h.n_sec == SC3_DF2_NSEC && h.mat_at + h.n_mat * sizeof(struct df2_mat) <= 4096u && h.sec_at + h.n_sec * sizeof(struct df2_sec) <= 4096u;
    for (uint32_t i = 0; same && i < h.n_mat; i++) { struct df2_mat m; memcpy(&m, page + h.mat_at + i * sizeof m, sizeof m); same = m.R == f.m[i].R && m.K == f.m[i].K && m.blk == f.m[i].blk && m.nblk == f.m[i].nblk && m.bank == f.m[i].bank && m.scale == f.m[i].scale; }
    for (uint32_t i = 0; same && i < h.n_sec; i++) { struct df2_sec s; memcpy(&s, page + h.sec_at + i * sizeof s, sizeof s); same = s.at == f.sec[i] && s.bytes == f.sec_b[i]; }
    if (!same) { snprintf(why, cap, "its parts lie elsewhere than this engine looks for them"); return 0; }
    *mask = h.mask; memset(page, 0, 4096u); memcpy(page, &f, sizeof f); return 1;
}
#endif
