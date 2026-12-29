/* Consecutive real layers of a mixed-format model in one session, from the loader's pack.
 *   1. every stage of every layer as its own packet, fed with the reference's input: error against sim-test/quasar_ref (double)
 *   2. all layers in one CHAIN call against separate packets: outputs and saved state byte for byte
 *   3. refused input, then a clean repeat
 *   4. timing, DSP and host clock
 *   1b. with an embedding file: the engram step before its layer, against the reference
 *   5. with a head pack: the output layer against sim-test/head_ref, layers and output layer in one call, refusals, timing
 * usage: <so> <pack dir> <ref file> <out dir> [<head pack dir> <head ref file>] [<embedding file>]
 * HEAD_ONLY=1: part 5 only (CPU stand-in only).
 * EXT=1: a full-size session: experts in extended memory, the rest in ordinary memory, on-chip memory handed back between requests (needs SC3_MULTI_PD_EXTVA)
 * CAP_TEST=1: table sizes only: the pack's layers repeated to 20, session setup, nothing else (CPU stand-in only). */
#define Q4MIX_MAIN q4mix_unused_main
#ifndef _GNU_SOURCE
#define _GNU_SOURCE /* memfd_create, madvise, fallocate: sc3_heap_join.h, also with -std=c11 (build_sc3_session.sh) */
#endif
#pragma GCC diagnostic ignored "-Wmisleading-indentation" /* several statements a line, here and in the headers below; build_sc3_session.sh compiles with -Wall -Werror */
#include "sc3_q4mix_main.c"
#undef main
#include <sys/stat.h>
#include <sys/mman.h>
#include "sc3_quasar_attn_ref.h"
#include "sc3_power.h"
#include "sc3_kv_rows.h"
static uint32_t g_kinds; /* how the attention's keys and values are stored: SC3_KV_TYPES */

#define QL_MAX 20
static uint64_t idx_at[QL_MAX][6]; /* saved indexer: state, keys, pools, positions, scores, selection */
#ifndef KV_CAP
#define KV_CAP 1024u
#endif
static struct ent { char name[80]; int mode; uint64_t K, R, n, off, bytes; int xa; uint64_t xo; } man[1024]; static int n_man;
#ifdef SC3_DFLASH2
#include "../../../cli/quasar/df2_head.h"
static int df2_ar = -1; /* the drafter's area */
#endif
#include "sc3_session_dsp/sc3_twostage_file.h"
static int ts_ar = -1; static struct sc3_ts_file ts_head; /* the area with the small matrix of the output layer in two stages (SC3_TWO_STAGE), its header */
static int df2_own = -1; /* what it keeps between requests, in an area of its own: ordinary memory, although it comes after the experts (SC3_DF2_OWN) */
#define AR_EXPERTS(i) (ext && (i) >= xa0 && (i) != df2_own)
static int first_blk, n_blk, NL; static int n_ar; /* weight arenas, the header and state included */
/* Extended memory: the DSP maps only whole multiples of 2 MiB (anything else: stage 44, arena_rc 1001 + area; first seen in Q1-4).
 * Up to 512 MiB each (project limit), through domain nsp1000 as in every run that worked. More than 8 areas: session_add_arenas takes the rest, S last. */
#include "sc3_quasar_areas.h"
#include "sc3_heap_2mb.h"
#include "sc3_area_join.h"
#define EXT_MAX 536870912ull
#define EXT_UNIT 2097152ull
enum { AR_MAX = 33 }; static int st_ar, n_st = 1, st_of[QL_MAX]; /* saved state: the first of n_st areas, and the area of each layer (a layer is never split) */
#ifndef ST_MAX
#define ST_MAX 1900000000ull /* bytes in one state area */
#endif
static uint32_t dom = CDSP_DOMAIN_ID;
static uint8_t *ar[AR_MAX]; static uint64_t asz[AR_MAX]; static int afd[AR_MAX]; static int jfd[AR_MAX]; /* dma-buf + 1 of an area in joined pieces (sc3_area_join.h), 0: from the system heap */ static uint64_t lay_off[QL_MAX]; static int lay_ar[QL_MAX];
static uint32_t moe_used = 8; /* experts per token, from the model */
static const struct ent *ent_of(int b, const char *n) { char s[96]; snprintf(s, sizeof s, "blk.%d.%s", b, n); for (int i = 0; i < n_man; i++) if (!strcmp(man[i].name, s)) return man + i; return NULL; }
enum { SPARE_AR = 6 }; static int spare0 = -1; /* the first of the empty areas that area_split may fill */
/* Area i has found no place on the NPU: its tensors behind the best cut go into the empty area j, both in new memory, and the matrices' descriptions follow. 1 if done; nothing is mapped yet */
static int area_split(struct sc3_header *H, int i, int j) {
    uint64_t cut = 0, end = 0, best = asz[i]; const int nd = (int)H->n_desc;
    for (int a = 0; a < n_man; a++) if (man[a].n > 1 && man[a].xa == i) { const uint64_t e = man[a].xo + align128(man[a].n * man[a].bytes); if (e > end) end = e; }
    for (int a = 0; a < n_man; a++) if (man[a].n > 1 && man[a].xa == i && man[a].xo) { const uint64_t x = man[a].xo, m = x > end - x ? x : end - x; if (m < best) { best = m; cut = x; } } /* tensors follow one another without gaps: qa_pack */
    if (!cut) return 0;
    const uint64_t zi = (cut + EXT_UNIT - 1u) / EXT_UNIT * EXT_UNIT, zj = (end - cut + EXT_UNIT - 1u) / EXT_UNIT * EXT_UNIT; uint8_t *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, zi), *q = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, zj);
    if (!p || !q) { if (p) rpcmem_free(p); if (q) rpcmem_free(q); return 0; }
    memcpy(p, ar[i], cut); memset(p + cut, 0, zi - cut); memcpy(q, ar[i] + cut, end - cut); memset(q + (end - cut), 0, zj - (end - cut));
    for (int a = 0; a < n_man; a++) if (man[a].n > 1 && man[a].xa == i && man[a].xo >= cut) { man[a].xa = j; man[a].xo -= cut; }
    for (int d = 0; d < nd; d++) if (H->desc[d].arena_id == (uint32_t)i && H->desc[d].blob_off >= cut) { H->desc[d].arena_id = (uint32_t)j; H->desc[d].blob_off -= (uint32_t)cut; }
    uint64_t tot = (uint64_t)H->ma_total_hi << 32 | H->ma_total_lo; tot = tot - asz[i] - asz[j] + zi + zj; H->ma_total_lo = (uint32_t)tot; H->ma_total_hi = (uint32_t)(tot >> 32);
    struct sc3_arena *t = (struct sc3_arena *)(ar[0] + H->ma_arena_table_off); t[i].size = zi; t[j].size = zj;
    rpcmem_free(ar[i]); rpcmem_free(ar[j]); ar[i] = p; ar[j] = q; asz[i] = zi; asz[j] = zj; return 1;
}
static uint8_t *st_at(int l) { return ar[st_of[l]]; } /* idx_at counts from here */
static const char *head_dir; static struct ent hm[4]; static int n_hm; static uint32_t VOC = SC3_VOCAB, HEAD_SITE; /* output layer */
static const struct ent *hent(const char *n) { for (int i = 0; i < n_hm; i++) if (!strcmp(hm[i].name, n)) return hm + i; printf("missing %s\n", n); exit(1); }
static const char *emb_file; static float *emb; static int ext; static int far_ok = 1; /* 0: a DSP before v81 without addresses beyond 4 GB: the areas are the same, all of them in ordinary memory */ static void (*hook_ready)(void); static void (*hook_last)(const uint8_t *); /* for sc3_quasar_pair_main */ static int PL = -1; /* engram: float[ref_t][2048], and its layer */
static int is_fa(int l) { return ent_of(first_blk + l % n_blk, "attn_q.weight") != NULL; }
#define QFAIL(...) do { fails++; printf("QUASAR_FAIL " __VA_ARGS__); printf("\n"); } while (0)

/* weights packed while loading (quasar_gen without --pack; ext only): the list of the session's or the output layer's tensors, and the packing itself */
static int (*live_list)(int head, struct ent *e, int max); static int (*live_fill)(const struct ent *const *e, uint8_t *const *dst, int n);
#ifdef SC3_PP_BATCH
static int pp_whole; /* and for whole layers */ static uint32_t pp_cap; /* room for batches of this many prompt tokens */ static uint32_t pp_flags; /* SC3_MA_FLAG_PP_*: a smaller room */
#endif
/* The work area (S). s_fd: one for all sessions of quasar_gen, a buffer made before its processes part (they never work at the same time, and a request leaves nothing there
 * that a later one needs); -1: each has its own. All must then lay it out alike, so every session takes the vocabulary of the one with the output layer. */
static int s_fd = -1; static uint32_t s_voc;
/* quasar_gen's he_start.h; NULL: nothing. at_step: what is about to happen; touch: a new area, instead of memset; read_pace: bytes read from another file; before_open: not 0: stop */
static void (*at_step)(const char *what, int k, uint64_t bytes); static void (*touch)(uint8_t *p, uint64_t n, int zero); static void (*read_pace)(uint64_t bytes); static int (*before_open)(void);
#define STEP(what, k, n) do { if (at_step) at_step(what, k, n); } while (0)
static int area_fd(int i) { return jfd[i] ? jfd[i] - 1 : rpcmem_to_fd(ar[i]); }
static void area_free(int i) { if (jfd[i]) { aj_free(ar[i], asz[i], jfd[i]); jfd[i] = 0; } else rpcmem_free(ar[i]); }
/* QUASAR_JOIN=MS: the weights lie in pieces of 2 MB that the kernel joins, for MS at most in each process; it takes 0.2 s when large blocks are there. 12000 is the default on v81 (NPU 2026-12-29, eight loads on scattered memory, the same bytes: with all weights joined checks of 5 tokens and prompt reading 1.6 % faster, single tokens not clear); 0: not, the default on other chips, where it has not been measured, and in the stand-in. Only with QUASAR_ALIGN=1 or 3 */
#ifdef MOCK_QUASAR
#define JOIN_MS 0.
#else
#define JOIN_MS (far_ok ? 12000. : 0.)
#endif
static double join_ms(void) { const char *const e = getenv("QUASAR_JOIN"); const double v = e ? atof(e) : JOIN_MS; return v > 0 && v <= 60000 ? v : 0; }
static uint64_t later_mats; /* quasar_gen: bytes that the sessions still to come read with every token */ static int (*room_for)(uint64_t bytes); /* quasar_gen: is there memory for the next area? Not 0: no, and it has said so */
#ifndef RAW_ACT /* steps_gen: by its own matrices */
#define RAW_ACT ((uint32_t)align128(262144ull + 8ull)) /* BF16 and F32 inputs stage 4096 bytes per 32 */
#endif
/* bytes left out of the work area (SC3_S_LEAN, sc3_session_layout.h). QUASAR_S_LEAN=0: none, to compare */
static uint32_t s_cut(void) {
#ifdef SC3_S_LEAN
    static int on = -1; if (on < 0) { const char *e = getenv("QUASAR_S_LEAN"); on = !e || *e != '0'; } if (on) return SC3_S_LEAN_CUT;
#endif
    return 0;
}
static uint64_t df2_tail; /* SC3_DF2_AREA where every session shares one work area with room for a drafter at its end (before v81): layers 20 to 36 lie in several sessions there, and each writes its part of what the drafter reads; the last one drafts */
static uint64_t s_plain(uint32_t voc);
static uint64_t s_bytes(uint32_t voc) { return s_plain(voc) + df2_tail; }
static uint64_t s_plain(uint32_t voc) {
    const uint64_t own = SC3_S_LOGITS_OFF - s_cut() + 2ull * voc * 4u + 8192u + SC3_S_TRIG_BYTES + 262144u + 512u + 24576u + RAW_ACT + voc * 4ull + 4096u + 8192u;
#ifdef SC3_PP_BATCH
    if (pp_cap) return SC3_PP_AL(own) + SC3_PP_BYTES(pp_cap, pp_flags) + (pp_whole ? SC3_PP_CHAIN_BYTES(pp_cap, pp_flags) : 0);
#endif
    return own;
}
/* 32 cosines and 32 sines per position, in parts: ggml_rotate works in 32 MB, too little for one call past about 16,000 positions */
static void rope_table(float *to, uint32_t n) {
    enum { PART = 4096 }; static float basis[256], y[PART * 256]; static uint32_t pos[PART]; for (int i = 0; i < 32; i++) basis[i] = 1;
    for (uint32_t at = 0; at < n; at += PART) { const uint32_t k = n - at < PART ? n - at : PART; for (uint32_t i = 0; i < k; i++) pos[i] = at + i; ggml_rotate(basis, y, (int)k, pos); for (uint32_t i = 0; i < k; i++) memcpy(to + (size_t)(at + i) * 64u, y + (size_t)i * 256u, 256); }
}
static int qsetup(const char *so, const char *pack, int cap_test) {
    char p[1100], ln[400]; FILE *f = NULL; if (live_list && (!ext || cap_test)) return 1;
    if (live_list) { n_man = live_list(0, man, 1024); if (n_man < 1) return 1; }
    else { snprintf(p, sizeof p, "%s/manifest.tsv", pack); f = fopen(p, "r"); if (!f || !fgets(ln, sizeof ln, f)) return 1; }
    while (f && fgets(ln, sizeof ln, f)) { struct ent *e = man + n_man; char fmt[32], lay[32]; unsigned long long v[5];
        if (n_man >= 1024 || sscanf(ln, "%79s %31s %31s %llu %llu %llu %llu %llu", e->name, fmt, lay, v, v+1, v+2, v+3, v+4) != 8) return 1;
        e->mode = !strcmp(lay, "raw") ? 0 : !strcmp(lay, "hc") ? 900 : atoi(lay); e->K = v[0]; e->R = v[1]; e->n = v[2]; e->off = v[3]; e->bytes = v[4]; n_man++; }
    if (f) fclose(f);
    int hi = -1; first_blk = 1 << 30; uint64_t b0[64], b1[64]; for (int i = 0; i < 64; i++) { b0[i] = ~0ull; b1[i] = 0; }
    for (int i = 0; i < n_man; i++) { int b; if (sscanf(man[i].name, "blk.%d.", &b) != 1 || b > 63) return 1; if (b < first_blk) first_blk = b; if (b > hi) hi = b; const uint64_t e = man[i].off + man[i].n * man[i].bytes; if (man[i].off < b0[b]) b0[b] = man[i].off; if (e > b1[b]) b1[b] = e; }
    uint64_t hbytes = 0; if (head_dir && live_list) { n_hm = live_list(1, hm, 4); if (n_hm < 1) return 1; for (int i = 0; i < n_hm; i++) if (hm[i].off + hm[i].n * hm[i].bytes > hbytes) hbytes = hm[i].off + hm[i].n * hm[i].bytes; VOC = (uint32_t)hent("output.weight")->R; }
    else if (head_dir) { snprintf(p, sizeof p, "%s/manifest.tsv", head_dir); f = fopen(p, "r"); if (!f || !fgets(ln, sizeof ln, f)) return 1;
        while (fgets(ln, sizeof ln, f)) { struct ent *e = hm + n_hm; char fmt[32], lay[32]; unsigned long long v[5]; if (n_hm >= 4 || sscanf(ln, "%79s %31s %31s %llu %llu %llu %llu %llu", e->name, fmt, lay, v, v+1, v+2, v+3, v+4) != 8) return 1;
            e->mode = !strcmp(lay, "raw") ? 0 : !strcmp(lay, "hc") ? 900 : atoi(lay); e->K = v[0]; e->R = v[1]; e->n = v[2]; e->off = v[3]; e->bytes = v[4]; if (e->off + e->bytes > hbytes) hbytes = e->off + e->bytes; n_hm++; }
        fclose(f); VOC = (uint32_t)hent("output.weight")->R; }
    n_blk = hi - first_blk + 1; NL = cap_test ? QL_MAX : n_blk; if (NL > QL_MAX) return 1;
#ifdef SC3_QWEN4_PLE
    if (emb_file) for (int l = 0; l < n_blk; l++) if (ent_of(first_blk + l, "ple_key.weight")) PL = l;
#endif
    if (emb_file && PL < 1) { printf("no engram layer after the first one, or a library without the step\n"); return 1; }
    /* weights: layers in order, a new arena when the next one would pass 1.9 GB; per layer also conv1d by taps (GDN) */
    n_ar = 1; asz[1] = 0; for (int l = 0; l < NL; l++) { const int b = first_blk + l % n_blk; const uint64_t need = align128(b1[b] - b0[b]) + 131072u + (l == PL ? 131072u : 0u); if (asz[n_ar] + need > 1900000000ull) asz[++n_ar] = 0; lay_ar[l] = n_ar; lay_off[l] = asz[n_ar]; asz[n_ar] += need; }
    uint64_t cvo[QL_MAX]; for (int l = 0; l < NL; l++) cvo[l] = lay_off[l] + align128(b1[first_blk + l % n_blk] - b0[first_blk + l % n_blk]);
    const uint64_t sl[8] = { align128(2u * sc3_kv_plane(SC3_KV_K(g_kinds), KV_CAP)), align128(2u * sc3_kv_plane(SC3_KV_V(g_kinds), KV_CAP)), sizeof(struct sc3_qsa_state), KV_CAP * 256ull, (KV_CAP / 4u + 31u) / 32u * 12416ull /* whole blocks of 32 pools: 8,192 bytes, and 4,224 for SC3_QWEN4_QSA_Q8 */, KV_CAP * 8ull, KV_CAP / 4u * 4ull, SC3_QSA_MAX_SEL * 4ull };
    uint64_t so_[QL_MAX], z[QL_MAX + 1] = { 0 }, fo[QL_MAX][8]; int sa = 0; if (KV_CAP < 16u || KV_CAP % 16u) return 1;
    for (int l = 0; l < NL; l++) { uint64_t need = 98304u + 2097152u + 128u; if (is_fa(l)) { need = 0; for (int i = 0; i < 8; i++) need += align128(sl[i]); }
        if (need > ST_MAX) { printf("one layer's state needs %.2f GB\n", (double)need / 1e9); return 1; } if (z[sa] + need > ST_MAX || (ext && !far_ok && z[sa] && z[sa] + need > QA_STATE)) sa++;
        st_of[l] = sa; so_[l] = z[sa]; if (is_fa(l)) for (int i = 0; i < 8; i++) { fo[l][i] = z[sa]; z[sa] = align128(z[sa] + sl[i]); } else z[sa] = align128(z[sa] + 98304u + 2097152u); }
    for (int l = 0; l < NL; l++) if (is_fa(l)) for (int i = 0; i < 6; i++) idx_at[l][i] = fo[l][2 + i];
#ifdef SC3_QWEN4_PLE
    const uint64_t ple_so = z[sa]; const int ple_sa = sa; if (PL >= 0) z[sa] += SC3_PLE_STATE_BYTES;
#endif
    n_st = sa + 1; const int xa0 = 2 + n_st; /* ext: the first area of experts */
    if (ext) { /* arena 1: everything but the experts; then the state; from xa0: experts */
#ifndef SC3_SESSION_YIELD
        printf("EXT needs the extended-memory library\n"); return 1;
#endif
        if (cap_test) return 1;
        asz[1] = 0; n_ar = xa0; asz[xa0] = 0;
        if (!far_ok) { /* before v81 they have to lie close: sc3_quasar_areas.h */
            static uint64_t z_[1024], o_[1024], a_[32]; static uint8_t w_[1024]; int k = 0; for (int i = 0; i < n_man; i++) if (man[i].n > 1) { if (k == 1024) return 1; z_[k++] = align128(man[i].n * man[i].bytes); }
            const int na = qa_pack(z_, k, EXT_MAX, 32 - xa0 - SPARE_AR, w_, o_, a_); if (na < 1) { printf("the experts do not go into %d areas\n", 32 - xa0 - SPARE_AR); return 1; }
            k = 0; for (int i = 0; i < n_man; i++) { struct ent *e = man + i; if (e->n > 1) { e->xa = xa0 + w_[k]; e->xo = o_[k++]; } else { e->xa = 1; e->xo = asz[1]; asz[1] += align128(e->n * e->bytes); } }
            for (int a = 0; a < na; a++) asz[xa0 + a] = a_[a];
            spare0 = xa0 + na; /* empty, for area_split */
            for (int a = 0; a < SPARE_AR; a++) asz[xa0 + na + a] = 4096u;
            n_ar = xa0 + na - 1 + SPARE_AR;
        } else
        for (int i = 0; i < n_man; i++) { struct ent *e = man + i; const uint64_t need = align128(e->n * e->bytes); if (e->n > 1 && asz[n_ar] + need > EXT_MAX) { if (n_ar == 31) { printf("too many arenas\n"); return 1; } asz[++n_ar] = 0; } e->xa = e->n > 1 ? n_ar : 1; e->xo = asz[e->xa]; asz[e->xa] += need; }
        for (int l = 0; l < NL; l++) { lay_ar[l] = 1; cvo[l] = asz[1]; asz[1] += 131072u + (l == PL ? 131072u : 0u); }
        if (asz[1] + align128(hbytes) + KV_CAP * 256ull > 1900000000ull) return 1;
    }
    const int last_w = n_ar; if (ext) n_ar = 1; /* the output layer and the rope table stay in ordinary memory */
    if (asz[n_ar] + align128(hbytes) > 1900000000ull) asz[++n_ar] = 0;
    const int head_ar = n_ar; const uint64_t head_off = asz[n_ar]; asz[n_ar] += align128(hbytes);
    const int rope_ar = n_ar; const uint64_t rope_off = asz[n_ar]; asz[n_ar] += KV_CAP * 256ull; if (ext) { if (n_ar != 1) return 1; st_ar = 2; n_ar = last_w; } else { st_ar = n_ar + 1; n_ar += n_st; }
    n_ar++; /* now a count */
#ifdef SC3_DFLASH2 /* QUASAR_DFLASH=F: the session with blocks 20 to 36 drafts, too: F, from df2_pack.c, in an area of its own */
    { const char *q = getenv("QUASAR_DFLASH"); struct stat fs; df2_ar = -1; if (q && pp_cap && (df2_tail ? head_dir != NULL : first_blk <= 20 && first_blk + NL > 36)) { if (!ext || (!far_ok && !df2_tail) || stat(q, &fs) || fs.st_size < 4096 || (uint64_t)fs.st_size > EXT_MAX) { printf("drafter %s: no such file, or no extended memory\n", q); return 1; } df2_ar = n_ar; asz[n_ar++] = (uint64_t)fs.st_size; } }
#endif
    { const char *q = getenv("QUASAR_TWO_STAGE"); struct stat fs; ts_ar = -1; if (q && *q && head_dir && pp_cap) { /* QUASAR_TWO_STAGE=F: the session with the output layer has the file of sim-test/head2/make.py in an area of its own. Without it all works as ever */
        const int f = ext ? open(q, O_RDONLY) : -1; /* before v81 in ordinary memory, like the experts */ const int ok = f >= 0 && !fstat(f, &fs) && (uint64_t)fs.st_size <= EXT_MAX && pread(f, &ts_head, sizeof ts_head, 0) == (ssize_t)sizeof ts_head && ts_head.magic == SC3_TS_MAGIC && ts_head.version == 1u && ts_head.bytes == (uint64_t)fs.st_size && ts_head.vocab == VOC;
        if (f >= 0) close(f);
        if (ok) { ts_ar = n_ar; asz[n_ar++] = ts_head.bytes; } else printf("two stages: %s is no such file for %u tokens, or this session has no areas for it\n", q, VOC); } }
#ifdef SC3_DFLASH2 /* QUASAR_DF2=1: the session with blocks 20 to 36 keeps what the drafter reads: at the end of its work area or, where the sessions share that, in the last area */
    int df2 = 0; { const char *e = getenv("QUASAR_DF2"); df2 = df2_tail ? 1 : ((e && *e == '1') || df2_ar >= 0) && pp_cap && first_blk <= 20 && first_blk + NL > 36; } df2_own = -1;
    if (df2 && s_fd >= 0 && !df2_tail) {
#ifdef SC3_DF2_OWN
        df2_own = n_ar; asz[n_ar++] = SC3_DF2_AREA;
#else
        printf("a drafter needs a work area of its own: its context stays there between requests\n"); return 1;
#endif
    }
#endif
    if (n_ar > (ext ? 32 : 8)) return 1;
    if (s_fd >= 0) { if (head_dir && VOC != s_voc) { printf("output layer of %u tokens, not %u\n", VOC, s_voc); return 1; } VOC = s_voc; }
    const uint32_t raw_act = RAW_ACT;
    /* sc3_probe_s_fill_regs, for this vocabulary */
    const uint32_t zero_off = SC3_S_LOGITS_OFF - s_cut() + 2u * VOC * 4u, trig_off = zero_off + 8192u, rc_off = trig_off + SC3_S_TRIG_BYTES, rci_off = rc_off + 262144u, af_off = rci_off + 512u, act_off = af_off + 24576u;
    const uint32_t raw_out = act_off + raw_act, raw_resid = raw_out + VOC * 4u + 4096u;
    asz[0] = align4k(131072u + (uint64_t)NL * 4096u); for (int i = 0; i < n_st; i++) asz[st_ar + i] = z[i]; for (int l = 0; l < NL; l++) st_of[l] += st_ar; for (int i = 1; i < n_ar; i++) asz[i] = AR_EXPERTS(i) && !(spare0 >= 0 && i >= spare0 && i < spare0 + SPARE_AR) ? (asz[i] + EXT_UNIT - 1u) / EXT_UNIT * EXT_UNIT : align4k(asz[i] + 4096);
    if (ext) { printf(far_ok ? "EXTENDED areas (MB):" : "EXPERT areas (MB), ordinary memory:"); for (int i = xa0; i < n_ar; i++) if (AR_EXPERTS(i) && asz[i] > 8192u) printf(" %.1f", (double)asz[i] / 1e6); printf(" through domain %u\n", dom); for (int i = xa0; i < n_ar; i++) if (AR_EXPERTS(i) && (!asz[i] || asz[i] > EXT_MAX || (far_ok && asz[i] % EXT_UNIT))) { printf("bad extended area %d\n", i); return 1; }
        if (!far_ok) { printf("OTHER areas (MB):"); for (int i = 0; i < n_ar; i++) if (i < xa0 || i > last_w) printf(" %.1f", (double)asz[i] / 1e6); printf(", work area %.1f\n", (double)s_bytes(VOC) / 1e6); } } S.sz[3] = s_bytes(VOC);
#ifdef SC3_DFLASH2
    if (df2 && df2_own < 0 && !df2_tail) S.sz[3] += SC3_DF2_AREA;
#endif
    /* QUASAR_ALIGN: 1, the default from v81 on (NPU 2026-12-28): all weights begin on 2 MB (sc3_heap_2mb.h) and are asked for first, one process at a time; what every token reads before the experts, and while those are asked for, large blocks are held for what every token reads in the process that comes next. 2: a test, all of them shifted by 1 MB. 3, the default before v81 (NPU 2026-12-28): only the matrices, the drafter and the small matrix of the output layer, not the experts, since a token reads few of those, and large blocks are short; 4: the same, shifted. 0: as ever, by number */
    int ord[AR_MAX + 1], n_hot = 0, two = 0; { const char *e = getenv("QUASAR_ALIGN"); two = !ext ? 0 : e ? atoi(e) : far_ok ? 1 : 3; if (two < 1 || two > 4) two = 0; } const int mats = two > 2; if (mats) two -= 2;
#ifdef MOCK_QUASAR
#define NOFILL(n) (getenv("MOCK_NOFILL") && (n) > 1u << 26) /* the CPU stand-in: large new areas are empty pages, and writing zeros would take the memory for them */
#else
#define NOFILL(n) 0
#endif
#define ZERO(i) do { uint8_t *const q_ = (i) < n_ar ? ar[i] : S.b[3]; const uint64_t n_ = (i) < n_ar ? asz[i] : S.sz[3]; const int zero = !(cap_test && (i) && (i) < st_ar) && !(AR_EXPERTS(i) && (i) < n_ar); if (NOFILL(n_)) break; if (touch) touch(q_, n_, zero); else if (zero) memset(q_, 0, n_); } while (0)
#ifdef SC3_DFLASH2
#define DRAFTER(i) ((i) == df2_ar)
#else
#define DRAFTER(i) 0
#endif
#define ALWAYS(i) ((i) < n_ar && ((i) == 1 || (i) == ts_ar || DRAFTER(i)) && asz[i] >= EXT_UNIT)
#define HOT(i) (ALWAYS(i) || (!mats && (i) < n_ar && AR_EXPERTS(i) && asz[i] >= EXT_UNIT))
    int n_mat; { int k = 0; for (int i = 0; i <= n_ar; i++) if (two && ALWAYS(i)) ord[k++] = i; n_mat = k; for (int i = 0; i <= n_ar; i++) if (two && HOT(i) && !ALWAYS(i)) ord[k++] = i; n_hot = k; for (int i = 0; i <= n_ar; i++) if (!(two && HOT(i))) ord[k++] = i; }
    const double t_ask = two ? h2_now() : 0; double t_have = t_ask; uint64_t hot = 0, whole = 0; int on2 = 0, held = 0, kept = 0, lent = 0; for (int k = 0; k < n_hot; k++) hot += asz[ord[k]]; const uint64_t hot_all = hot;
    if (two) { STEP("wait until the other process has its memory", -1, 0); if (!h2_lock()) { printf("ALIGN %d: the heap is busy or missing, areas as they come\n", two); two = 0; } t_have = h2_now(); }
    if (two == 1 && join_ms() > 0) { uint64_t rest = H2_KEEP; for (int k = n_hot; k <= n_ar; k++) rest += ord[k] < n_ar ? asz[ord[k]] : s_fd >= 0 ? 0 : S.sz[3]; STEP("join memory into pieces of 2 MB", -1, hot); const int joined = aj_areas(ar, asz, jfd, ord, n_mat, n_hot, mats ? 0 : later_mats, rest, join_ms());
        printf("JOIN: %d of %d areas of weights in pieces of 2 MB; %.2f of %.2f GB joined in %.2f s and %d rounds (%s), %.0f MB swapped out, %.2f GB held for the parts to come\n", joined, n_hot, (double)aj_pool.got * (double)aj_pool.piece / 1e9, (double)hot / 1e9, aj_pool.ms / 1e3, aj_pool.rounds, aj_pool.end, aj_pool.swapped / 1e6, (double)aj_spare() / 1e9); }
    for (int k = 0; k <= n_ar; k++) { const int i = ord[k], much = two && k < n_hot; uint8_t **q = i < n_ar ? ar + i : S.b + 3; const uint64_t n = i < n_ar ? asz[i] : S.sz[3]; struct h2_free v = { 0, 0 };
        if (i == n_ar && s_fd >= 0) { *q = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED, s_fd, 0); if (*q == MAP_FAILED) { fprintf(stderr, "the shared work area cannot be mapped\n"); return 1; } remote_register_buf(*q, (int)n, s_fd); continue; } /* new, so all zero; as rpcmem_alloc does it */
        if (two && !mats && k == n_mat && later_mats && aj_spare() < later_mats && h2_avail() > later_mats + hot + H2_KEEP) lent = h2_take((long)((later_mats + 1048575u) >> 20)) ? h2.n : 0; /* held until this process has asked for everything: else its states would use them up */
        if (two && k == n_hot) { held = h2.n; if (mats && later_mats) kept = h2_keep_only(later_mats); else if (lent) h2_only(lent - 1); else h2_release(); } /* the rest uses up the loose pieces; large blocks for the sessions to come are held until this one has its experts */
        if (i < n_ar && jfd[i]) { hot -= n; on2++; whole += n;
#ifdef MOCK_QUASAR
            remote_register_buf(*q, (int)n, jfd[i] - 1); /* the stand-in finds an area by its file number */
#endif
            if (touch) ZERO(i); continue; }
        if (room_for && room_for(n)) return 1;
        if (much) { const int ok = h2_align(hot); on2 += ok && (two == 1 || h2_take(1)); hot -= n; v = h2_free(); }
        STEP("allocate area", i, n); *q = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)n); if (!*q) { fprintf(stderr, "rpcmem_alloc %d (%llu bytes) failed\n", i, (unsigned long long)n); return 1; }
        if (much) { const long less = v.large - h2_free().large; const uint64_t cut = less > 0 ? (uint64_t)less * EXT_UNIT : 0u; whole += cut < n ? cut : n; }
        if (!two || touch) ZERO(i); } /* aligned: after all have been asked for, since other processes wait for the heap; but a start at a set pace (he_start.h) takes and fills one area after the other */
    const int aj_spared = aj_spare() > 0; aj_done(); /* what was held for the sessions to come goes back before they may ask */
    if (two) { if (kept) h2_let_ask(); else h2_unlock(); /* kept: until this session has loaded (quasar_gen, h2_release()): while it reads the model's file, the file cache would take the blocks */ printf("ALIGN %d: %d of %d areas of weights %s, %.2f of %.2f GB cut from blocks of 2 MB and more; pieces held %d; %.2f GB kept for the parts to come: %s; waited %.2f s for the other process, asked for %.2f s\n", two, on2, n_hot, two == 1 ? "begin on 2 MB" : "are shifted by 1 MB on purpose", (double)whole / 1e9, (double)hot_all / 1e9, held, (double)later_mats / 1e9, kept || lent || aj_spared ? "yes" : "no", t_have - t_ask, h2_now() - t_have); }
#undef HOT
#undef ALWAYS
    if (two && !touch) for (int i = 0; i <= n_ar; i++) if (i < n_ar || s_fd < 0) ZERO(i);
#undef ZERO
#ifdef SC3_DFLASH2
    if (df2_ar >= 0) { STEP("read the drafter into area", df2_ar, asz[df2_ar]); const int q = open(getenv("QUASAR_DFLASH"), O_RDONLY); uint64_t at = 0; ssize_t g; while (q >= 0 && at < asz[df2_ar] && (g = pread(q, ar[df2_ar] + at, asz[df2_ar] - at > 1u << 26 ? 1u << 26 : asz[df2_ar] - at, (off_t)at)) > 0) { at += (uint64_t)g; if (read_pace) read_pace((uint64_t)g); } if (q >= 0) close(q); if (at < 4096u) { printf("drafter: cannot read\n"); return 1; } memset(ar[df2_ar] + at, 0, asz[df2_ar] - at); { char why[200]; uint32_t mask; struct df2_head h; memcpy(&h, ar[df2_ar], sizeof h); /* the host has checked the file already (he_draft.h, dr_check) */ if (h.version != SC3_DF2_VERSION && !df2_fit(ar[df2_ar], at, h.vocab, 0, &mask, why, sizeof why)) { printf("drafter: %s\n", why); return 1; } } printf("DRAFTER %.1f MB in area %d\n", (double)at / 1e6, df2_ar); }
#endif
    if (ts_ar >= 0) { const int q = open(getenv("QUASAR_TWO_STAGE"), O_RDONLY); uint64_t at = 0; ssize_t g; while (q >= 0 && at < ts_head.bytes && (g = pread(q, ar[ts_ar] + at, ts_head.bytes - at > 1u << 26 ? 1u << 26 : ts_head.bytes - at, (off_t)at)) > 0) { at += (uint64_t)g; if (read_pace) read_pace((uint64_t)g); }
        if (q >= 0) close(q);
        if (at != ts_head.bytes || memcmp(ar[ts_ar], &ts_head, sizeof ts_head)) { printf("two stages: cannot read the file\n"); return 1; } memset(ar[ts_ar] + at, 0, asz[ts_ar] - at); printf("TWO STAGES %.1f MB in area %d\n", (double)at / 1e6, ts_ar); }
    S.b[0] = ar[0]; S.sz[0] = asz[0]; S.b[2] = ar[st_ar]; S.sz[2] = asz[st_ar]; /* what the shared helpers expect */
    int fd = -1; if (!live_list) { snprintf(p, sizeof p, "%s/weights.bin", pack); fd = open(p, O_RDONLY); if (fd < 0) return 1; }
    H = (struct sc3_header *)ar[0]; uint8_t *w0 = ar[0]; uint32_t eps, sc; float ef = 1e-6f, sf = 0.0625f; memcpy(&eps, &ef, 4); memcpy(&sc, &sf, 4);
    H->magic = SC3_MAGIC_ARENA; H->version = SC3_VERSION_MA; H->power_mode = sc3_power_mode; H->header_bytes = sizeof *H; H->nth = 8; H->d_model = SC3_D_MODEL; H->n_layer = SC3_N_LAYER; H->n_head = SC3_N_HEAD; H->n_kv_head = SC3_N_KV_HEAD; H->head_dim = SC3_HEAD_DIM; H->ffn_dim = SC3_FFN_DIM;
    H->vocab = VOC; H->seq_max = SC3_SEQ_MAX; H->eps_bits = SC3_EPS_BITS; H->theta_bits = SC3_THETA_BITS; H->kv_blocks = SC3_KV_NBLOCKS; H->kv_layout = SC3_KV_LAYOUT_STAGED; H->kv_type = SC3_KV_TYPE_ACTIVE; H->w_size = (uint32_t)asz[0]; H->s_size = (uint32_t)S.sz[3];
    H->kv_table_off = SC3_S_KV_TABLE_OFF; H->kv_k_off = SC3_S_KV_K_OFF; H->kv_v_off = SC3_S_KV_V_OFF; H->stage_off = SC3_S_STAGE_OFF; H->x_off = SC3_S_X_OFF; H->stage_emb_off = SC3_S_STAGE_EMB_OFF; H->xfin_off = SC3_S_XFIN_OFF; H->logits_off = SC3_S_LOGITS_OFF;
    if (s_cut()) { H->x_off -= s_cut(); H->stage_emb_off -= s_cut(); H->xfin_off -= s_cut(); H->logits_off -= s_cut(); }
#ifdef SC3_S_LEAN
    if (s_cut()) { H->kv_v_off = SC3_S_LEAN_V; H->stage_off = SC3_S_LEAN_STAGE; }
#endif
    H->zero_off = zero_off; H->trig_off = trig_off; H->rowcache_off = rc_off; H->rowcache_ids_off = rci_off; H->raw_act_f32_off = af_off; H->raw_act_off = act_off; H->raw_out_off = raw_out; H->raw_resid_off = raw_resid;
    struct sc3_kv_block *kv = (struct sc3_kv_block *)(S.b[3] + SC3_S_KV_TABLE_OFF);
    for (uint32_t i = 0; i < SC3_KV_NBLOCKS; i++) kv[i] = (struct sc3_kv_block){ .layer = i / (SC3_N_KV_HEAD * SC3_KV_BLOCKS_PER_HEAD), .kv_head = (i / SC3_KV_BLOCKS_PER_HEAD) % SC3_N_KV_HEAD, .pos_lo = (i % SC3_KV_BLOCKS_PER_HEAD) * SC3_KV_BLOCK_TOKENS, .type_k = SC3_KV_TYPE_ACTIVE, .type_v = SC3_KV_TYPE_ACTIVE, .k_plane_off = SC3_S_KV_K_OFF + i * SC3_KV_BLOCK_BYTES, .v_plane_off = H->kv_v_off + i * SC3_KV_BLOCK_BYTES };
    uint32_t *ids = (uint32_t *)(S.b[3] + rci_off); for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++) ids[i] = H->rowcache_ids_hdr[i] = 0xFFFFFFFFu;
    int ng = 0, nf = 0; for (int l = 0; l < NL; l++) if (is_fa(l)) nf++; else ng++;
    H->ma_flags = 1u | SC3_MA_FLAG_PROBE | SC3_MA_FLAG_PROBE_S | SC3_MA_FLAG_MOE | SC3_MA_FLAG_HC | SC3_MA_FLAG_CHAIN | (ng ? SC3_MA_FLAG_GDN : 0) | (nf ? SC3_MA_FLAG_FA | SC3_MA_FLAG_QSA : 0) | (head_dir ? SC3_MA_FLAG_HEAD : 0) | (ext ? (far_ok ? SC3_MA_FLAG_EXTVA : 0u) | SC3_MA_FLAG_YIELD : 0);
#ifdef SC3_DFLASH2
    if (df2) H->ma_flags |= SC3_MA_FLAG_DF2;
#ifdef SC3_DF2_OWN
    if (df2_own >= 0) H->ma_flags |= SC3_MA_FLAG_DF2_OWN;
#endif
#endif
#ifdef SC3_S_LEAN
    if (s_cut()) H->ma_flags |= SC3_MA_FLAG_S_LEAN;
#endif
#ifdef SC3_PP_BATCH
    if (pp_cap) H->ma_flags |= pp_flags;
#endif
    H->ma_arena_table_off = (uint32_t)align128(sizeof *H); H->ma_n_weight_arenas = (uint32_t)n_ar; H->ma_n_arenas_total = (uint32_t)n_ar + 1u; H->ma_n_s_arenas = 1; uint64_t tot = 0; for (int i = 0; i < n_ar; i++) tot += asz[i]; H->ma_total_lo = (uint32_t)tot; H->ma_total_hi = (uint32_t)(tot >> 32);
    struct sc3_arena *at = (struct sc3_arena *)(w0 + H->ma_arena_table_off); for (int i = 0; i <= n_ar; i++) at[i] = (struct sc3_arena){ .id = (uint32_t)i, .kind = i == n_ar ? SC3_ARENA_KIND_S_NORMAL : i >= st_ar && i < st_ar + n_st ? SC3_ARENA_KIND_STATE_NORMAL : far_ok && AR_EXPERTS(i) ? SC3_ARENA_KIND_W_EXT : SC3_ARENA_KIND_W_NORMAL, .size = i == n_ar ? S.sz[3] : asz[i] };
    uint32_t o = H->ma_arena_table_off + ((uint32_t)n_ar + 1u) * (uint32_t)sizeof *at;
#define TAB(field, type, cnt) (H->field = (uint32_t)align128(o), o = H->field + (uint32_t)(cnt) * (uint32_t)sizeof(type), (type *)(w0 + H->field))
    struct sc3_moe_layer *mt = TAB(moe_tab_off, struct sc3_moe_layer, NL); struct sc3_gdn_layer *gt = ng ? TAB(gdn_tab_off, struct sc3_gdn_layer, ng) : NULL; struct sc3_fa_layer *ft = nf ? TAB(fa_tab_off, struct sc3_fa_layer, nf) : NULL; struct sc3_qsa_layer *qt = nf ? TAB(qsa_tab_off, struct sc3_qsa_layer, nf) : NULL;
    struct sc3_hc_site *ht = TAB(hc_tab_off, struct sc3_hc_site, 2 * NL + (head_dir ? 1 : 0)); struct sc3_chain_layer *ct = TAB(chain_tab_off, struct sc3_chain_layer, NL);
#ifdef SC3_QWEN4_PLE
    struct sc3_ple *pt = PL >= 0 ? TAB(ple_off, struct sc3_ple, 1) : NULL; if (pt) H->ma_flags |= SC3_MA_FLAG_PLE;
#endif
    if (o > 131072u) return 1;
    H->moe_n_layers = (uint32_t)NL; H->gdn_n_layers = (uint32_t)ng; H->fa_n_layers = (uint32_t)nf; H->hc_n_sites = HEAD_SITE = 2u * (uint32_t)NL; if (head_dir) H->hc_n_sites++; H->chain_n = (uint32_t)NL;
    if (nf) rope_table((float *)(ar[rope_ar] + rope_off), KV_CAP);
    uint32_t nd = 7u * (uint32_t)NL; int gi = 0, fi = 0;
    for (int l = 0; l < NL; l++) {
        const int b = first_blk + l % n_blk; const uint32_t A = (uint32_t)lay_ar[l]; const uint64_t base = lay_off[l];
        if (live_list) { static const struct ent *le[1024]; static uint8_t *ld[1024]; int k = 0; for (int i = 0; i < n_man; i++) { int q; if (sscanf(man[i].name, "blk.%d.", &q) == 1 && q == b) { le[k] = man + i; ld[k++] = ar[man[i].xa] + man[i].xo; } } STEP("read and pack layer", b, b1[b] - b0[b]); if (live_fill(le, ld, k)) return 1; }
        else if (ext) { for (int i = 0; i < n_man; i++) { int q; if (sscanf(man[i].name, "blk.%d.", &q) == 1 && q == b) rd(fd, ar[man[i].xa] + man[i].xo, man[i].n * man[i].bytes, (off_t)man[i].off); } posix_fadvise(fd, (off_t)b0[b], (off_t)(b1[b] - b0[b]), POSIX_FADV_DONTNEED); }
        else if (!cap_test) rd(fd, ar[A] + base, b1[b] - b0[b], (off_t)b0[b]);
        const uint32_t nb = 131072u + (uint32_t)l * 4096u; const struct ent *e;
#define EN(n) (e = ent_of(b, n)) ? e : (printf("missing %s\n", n), exit(1), e)
#define OFF(n) (e = EN(n), (uint32_t)(ext ? e->xo : base + e->off - b0[b]))
#define PUT(at_, n, len) do { const uint32_t q_ = OFF(n); if (e->bytes != (len)) return 1; if (!cap_test) memcpy(w0 + (at_), ar[A] + q_, len); else rd(fd, w0 + (at_), len, (off_t)e->off); } while (0)
        static const char *role[7] = { "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight" }; uint64_t st[7];
#define DESC(i, n, md) do { const uint32_t q_ = OFF(n); H->desc[i] = (struct sc3_desc){ .blob_off = q_, .R = (uint32_t)e->R, .K = (uint32_t)e->K, .mode = (md) ? (md) : (uint32_t)e->mode, .arena_id = ext ? (uint32_t)e->xa : A }; } while (0)
        for (uint32_t k = 0; k < 7; k++) { DESC(7u * (uint32_t)l + k, role[k], 0u); st[k] = e->bytes; }
        const uint32_t d7 = 7u * (uint32_t)l; mt[l] = (struct sc3_moe_layer){ d7, d7 + 1, d7 + 2, d7 + 3, d7 + 4, d7 + 5, d7 + 6, OFF("ffn_gate_inp_shexp.weight"), (uint32_t)st[1], (uint32_t)st[2], (uint32_t)st[3], 0, 256, 8, 1, A };
        { const struct ent *x = ent_of(b, "ffn_gate_exps.weight"), *s = ent_of(b, "ffn_gate_shexp.weight"); /* other sizes: the block that takes them from the matrices (needs SC3_MOE_ANY in the engine; it refuses the layer otherwise) */
          mt[l].n_experts = (uint32_t)x->n; mt[l].topk = moe_used;
          if (x->n != 256 || moe_used != 8 || x->R != 512 || x->K != 2048 || s->R != 512 || getenv("QUASAR_MOE_ANY")) mt[l].layout_tag = 2; }
        for (int h = 0; h < 2; h++) { char n[3][64]; snprintf(n[0], 64, "hc_%s_norm.weight", h ? "ffn" : "attn"); snprintf(n[1], 64, "hc_%s_down_inject.weight", h ? "ffn" : "attn"); snprintf(n[2], 64, "hc_%s_up.weight", h ? "ffn" : "attn");
            struct sc3_hc_site s = { .arena = A, .gamma_off = OFF(n[0]), .groups = 9, .eps_bits = eps }; s.down_off = OFF(n[1]); s.up_off = OFF(n[2]); s.reserved[0] = e->mode == 753 ? 753u : 0u; ht[2 * l + h] = s; }
        ct[l] = (struct sc3_chain_layer){ .kind = is_fa(l) ? SC3_CHAIN_FA : SC3_CHAIN_GDN, .attn = (uint32_t)(is_fa(l) ? fi : gi), .moe = (uint32_t)l, .hc_attn = 2u * (uint32_t)l, .hc_ffn = 2u * (uint32_t)l + 1u, .flags = is_fa(l) ? SC3_CHAIN_F_INDEXER : 0u };
#ifdef SC3_DFLASH2
        const uint32_t tap = df2 && first_blk + l >= 20 && first_blk + l <= 36 && (first_blk + l) % 4 == 0 ? SC3_CHAIN_F_TAP((first_blk + l - 20) / 4) : 0u; if (tap && is_fa(l)) return 1; ct[l].flags |= tap;
#endif
#ifdef SC3_QWEN4_PLE
        if (l == PL) { const uint32_t cv = (uint32_t)cvo[l] + 131072u; const uint32_t co = OFF("ple_conv1d.weight"); if (e->K != 4 || e->R != 8192 || e->bytes != 65536) return 1; /* fp16 */
            if (!cap_test) { static float q[32768]; ggml_fp16_to_fp32_row((const ggml_fp16_t *)(ar[A] + co), q, 32768); float *w = (float *)(ar[A] + cv); for (int c = 0; c < 8192; c++) for (int t = 0; t < 4; t++) w[t * 8192 + c] = q[c * 4 + t]; }
            DESC(nd, "ple_key.weight", 0u); DESC(nd + 1, "ple_value.weight", 0u); *pt = (struct sc3_ple){ .key_desc = nd, .value_desc = nd + 1, .arena = A, .conv_off = cv, .state_arena = (uint32_t)(st_ar + ple_sa), .state_off = (uint32_t)ple_so, .eps_bits = eps }; nd += 2;
            pt->norm_key_off = OFF("ple_norm_key.weight"); pt->norm_query_off = OFF("ple_norm_query.weight"); pt->norm_conv_off = OFF("ple_norm_conv.weight"); ct[l].flags |= SC3_CHAIN_F_PLE; }
#endif
        if (!is_fa(l)) {
            const uint32_t cv = (uint32_t)cvo[l]; if (!cap_test) { const float *q = (const float *)(ar[A] + OFF("ssm_conv1d.weight")); float *w = (float *)(ar[A] + cv); for (int c = 0; c < 8192; c++) for (int t = 0; t < 4; t++) w[t * 8192 + c] = q[c * 4 + t]; }
            PUT(nb, "ssm_dt.bias", 128); PUT(nb + 128, "ssm_a", 128); PUT(nb + 256, "ssm_norm.weight", 512);
            DESC(nd, "attn_qkv_gate.weight", 0u); DESC(nd + 1, "ssm_beta_alpha.weight", 701u); DESC(nd + 2, "ssm_out.weight", 0u);
            gt[gi++] = (struct sc3_gdn_layer){ .qkvz_desc = nd, .ba_desc = nd + 1, .ssm_out_desc = nd + 2, .conv1d_arena = A, .conv1d_off = cv, .dt_bias_off = nb, .ssm_a_off = nb + 128, .ssm_norm_off = nb + 256, .state_arena = (uint32_t)st_of[l], .ring_off = (uint32_t)so_[l], .state_off = (uint32_t)so_[l] + 98304u, .eps_bits = eps, .d_conv = 4, .s_v = 128 }; nd += 3;
        } else {
            PUT(nb, "attn_q_norm.weight", 1024); PUT(nb + 1024, "attn_k_norm.weight", 1024); PUT(nb + 2048, "indexer.q_norm.weight", 512); PUT(nb + 2560, "indexer.k_norm.weight", 512);
            DESC(nd, "attn_q.weight", 0u); DESC(nd + 1, "attn_k.weight", 0u); DESC(nd + 2, "attn_v.weight", 0u); DESC(nd + 3, "attn_output.weight", 0u); DESC(nd + 4, "indexer.q_proj.weight", 703u); DESC(nd + 5, "indexer.k_proj.weight", 703u);
            ft[fi] = (struct sc3_fa_layer){ .wq_desc = nd, .wk_desc = nd + 1, .wv_desc = nd + 2, .wo_desc = nd + 3, .q_norm_off = nb, .k_norm_off = nb + 1024, .kv_arena = (uint32_t)st_of[l], .k_cache_off = (uint32_t)fo[l][0], .v_cache_off = (uint32_t)fo[l][1], .rope_arena = (uint32_t)rope_ar, .rope_tab_off = (uint32_t)rope_off, .rope_max_pos = KV_CAP, .kv_seq_max = KV_CAP, .eps_bits = eps, .scale_bits = sc, .head_dim = 256, .n_head = 16, .n_kv_head = 2, .n_rot = 64, .kv_type = g_kinds };
            qt[fi++] = (struct sc3_qsa_layer){ .iq_desc = nd + 4, .ik_desc = nd + 5, .q_norm_off = nb + 2048, .k_norm_off = nb + 2560, .cache_arena = (uint32_t)st_of[l], .state_off = (uint32_t)fo[l][2], .raw_off = (uint32_t)fo[l][3], .pool_off = (uint32_t)fo[l][4], .meta_off = (uint32_t)fo[l][5], .score_off = (uint32_t)fo[l][6], .sel_off = (uint32_t)fo[l][7], .capacity = KV_CAP, .eps_bits = eps, .rope_arena = (uint32_t)rope_ar, .rope_tab_off = (uint32_t)rope_off }; nd += 6;
        }
    }
    if (fd >= 0) close(fd);
    if (head_dir) { /* the head pack sits whole in its arena */
        if (live_list) { const struct ent *le[4]; uint8_t *ld[4]; for (int i = 0; i < n_hm; i++) { le[i] = hm + i; ld[i] = ar[head_ar] + head_off + hm[i].off; } STEP("read and pack the output layer", -1, hbytes); if (live_fill(le, ld, n_hm)) return 1; }
        else { snprintf(p, sizeof p, "%s/weights.bin", head_dir); const int hf_ = open(p, O_RDONLY); if (hf_ < 0) return 1; if (!cap_test) rd(hf_, ar[head_ar] + head_off, hbytes, 0); close(hf_); }
        const struct ent *u = hent("output_hc_up.weight"), *w = hent("output.weight"); if (hent("output_hc_down.weight")->mode != 900 || hent("output_hc_down.weight")->R != 256) return 1;
        ht[HEAD_SITE] = (struct sc3_hc_site){ .arena = (uint32_t)head_ar, .gamma_off = (uint32_t)(head_off + hent("output_hc_norm.weight")->off), .down_off = (uint32_t)(head_off + hent("output_hc_down.weight")->off), .up_off = (uint32_t)(head_off + u->off), .groups = 8, .eps_bits = eps, .reserved = { u->mode == 753 ? 753u : 0u, 0u } };
        H->head_site = HEAD_SITE; H->head_desc = nd; H->desc[nd++] = (struct sc3_desc){ .blob_off = (uint32_t)(head_off + w->off), .R = (uint32_t)w->R, .K = (uint32_t)w->K, .mode = (uint32_t)w->mode, .arena_id = (uint32_t)head_ar };
    }
    H->n_desc = nd; { int g = 0; for (int l = 0; l < NL; l++) g += mt[l].layout_tag == 2; if (g) printf("MOE %d layers take their sizes from the matrices\n", g); }
    char uri[1200]; snprintf(uri, sizeof uri, "file:///%s?engine_iface_skel_handle_invoke&_modver=1.0&_dom=%s&_session=0", so, ext && far_ok ? "nsp1000" : "cdsp");
    if (before_open && before_open()) return 1;
    STEP("create the program on the NPU (remote open)", -1, 0); int rc = engine_iface_open(uri, &S.h); if (rc) { fprintf(stderr, "open rc=%d\n", rc); return 1; }
    struct remote_rpc_control_latency lat = { .enable = 1 }; (void)remote_handle64_control(S.h, DSPRPC_CONTROL_LATENCY, &lat, sizeof lat);
    S.fd[3] = s_fd >= 0 ? s_fd : rpcmem_to_fd(S.b[3]);
    { /* Before v81 a program on the NPU reaches 4 GB, and the kernel puts every area at a multiple of the next power of two: one of 300 MB takes 512 MiB, seven of those fit. So the largest go first there: a small one that came before them can lie in
       * the middle of such a place. Even so one is refused now and then ("failed to map buffer"; AYN Odin 3: 1 of 12 programs with seven such areas, 2026-12-28; the same sizes fit the next time): then experts go into two areas of half the size
       * (area_split). Within a power of two therefore first what cannot be split. With extended memory: as ever, the work area last */
      int at_[33], n = 0, sp = 0; for (int i = 0; i <= n_ar; i++) at_[n++] = i;
      const char *e_ = getenv("QUASAR_MAP_TEST"); int refuse = e_ ? atoi(e_) : 0; /* tests: so many areas of experts are treated as refused */
#define MAP_SZ(i) ((i) == n_ar ? S.sz[3] : (i) == ts_ar ? asz[0] + 1u /* what can be left out comes last but for the header */ : asz[i])
#define MAP_KEY(i) ((64u - (uint64_t)__builtin_clzll(MAP_SZ(i) - 1u)) << 40 | (uint64_t)!CAN_SPLIT(i) << 39 | MAP_SZ(i))
#define CAN_SPLIT(i) (spare0 >= 0 && (i) >= xa0 && (i) < spare0 + SPARE_AR)
      for (int k = 0; k < n; k++) {
        if (!far_ok) for (int a = k + 1; a < n; a++) if (MAP_KEY(at_[a]) > MAP_KEY(at_[k])) { const int t = at_[a]; at_[a] = at_[k]; at_[k] = t; }
        const int i = at_[k];
        if (i == n_ar) { STEP("map the work area", n_ar, S.sz[3]); if (fastrpc_mmap((int)dom, S.fd[3], S.b[3], 0, S.sz[3], FASTRPC_MAP_FD_DELAYED)) { fprintf(stderr, "mmap of the work area failed\n"); return 1; } continue; }
        if (i == ts_ar && !far_ok) { /* no room for the small matrix: an empty area in its place, and the engine refuses the two stages (ts_set), which then do without. QUASAR_TWO_STAGE_TEST=refuse: tests */
            const char *t = getenv("QUASAR_TWO_STAGE_TEST"); STEP("map area", i, asz[i]); afd[i] = area_fd(i); if (!(t && *t == 'r') && !fastrpc_mmap((int)dom, afd[i], ar[i], 0, asz[i], FASTRPC_MAP_FD_DELAYED)) continue;
            struct sc3_arena *e = (struct sc3_arena *)(ar[0] + H->ma_arena_table_off) + i; uint64_t tot = (uint64_t)H->ma_total_hi << 32 | H->ma_total_lo; area_free(i); ar[i] = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, EXT_UNIT); if (!ar[i]) return 1;
            memset(ar[i], 0, EXT_UNIT); tot -= asz[i] - EXT_UNIT; asz[i] = EXT_UNIT; e->size = EXT_UNIT; H->ma_total_lo = (uint32_t)tot; H->ma_total_hi = (uint32_t)(tot >> 32); printf("two stages: no room for the small matrix in this session\n"); }
        STEP(AR_EXPERTS(i) && far_ok ? "map extended area" : "map area", i, asz[i]); afd[i] = area_fd(i); const int can = CAN_SPLIT(i) && !far_ok;
        if (!(can && refuse > 0 && asz[i] > EXT_UNIT) && !fastrpc_mmap((int)dom, afd[i], ar[i], 0, asz[i], far_ok && AR_EXPERTS(i) ? FASTRPC_MAP_FD_DELAYED_EXTENDED : FASTRPC_MAP_FD_DELAYED)) continue;
        refuse--; const double mb = (double)asz[i] / 1e6; if (!can || sp == SPARE_AR || !area_split(H, i, spare0 + sp)) { fprintf(stderr, "mmap %d failed\n", i); return 1; }
        printf("area %d of %.1f MB found no place on the NPU, now %.1f and %.1f MB\n", i, mb, (double)asz[i] / 1e6, (double)asz[spare0 + sp] / 1e6); sp++; k--; /* both are in the list, neither is mapped */ } }
#undef MAP_KEY
#undef MAP_SZ
#undef CAN_SPLIT
    STEP("create the queue", -1, 0); if (dspqueue_create((int)dom, 0, 16384, 16384, NULL, NULL, NULL, &S.q)) return 1;
    uint64_t qid = 0; dspqueue_export(S.q, &qid);
    int32_t stage = -1; uint32_t imp = 0, pwr = 0, vrc = 0, arc = 0, wt = 0, vsz = 0; uint64 vb = 0, wv = 0, sv = 0; uint32_t F_[8] = {0}; uint64_t Z_[8] = {0}; const int now = n_ar < 8 ? n_ar : 8, more = n_ar > 8; for (int i = 0; i < now; i++) { F_[i] = (uint32_t)afd[i]; Z_[i] = asz[i]; }
    STEP("start the session: VTCM, clocks, threads, areas", now, 0); rc = engine_iface_session_init_ma(S.h, qid, 8, F_[0], Z_[0], F_[1], Z_[1], F_[2], Z_[2], F_[3], Z_[3], F_[4], Z_[4], F_[5], Z_[5], F_[6], Z_[6], F_[7], Z_[7], more ? 0u : (uint32_t)S.fd[3], more ? 0u : S.sz[3], &stage, &imp, &pwr, &vrc, &arc, &wt, &vb, &vsz, &wv, &sv);
    for (int at_ = 8; !rc && stage == SC3_STAGE_INCOMPLETE && at_ <= n_ar; at_ += 8) { /* the rest in table order, S last */
        memset(F_, 0, sizeof F_); memset(Z_, 0, sizeof Z_); int k = 0; uint64 v0 = 0; for (; k < 8 && at_ + k <= n_ar; k++) { const int i = at_ + k; F_[k] = (uint32_t)(i < n_ar ? afd[i] : S.fd[3]); Z_[k] = i < n_ar ? asz[i] : S.sz[3]; }
        STEP("more areas for the session, from", at_, 0); rc = engine_iface_session_add_arenas(S.h, (uint32_t)at_, (uint32_t)k, F_[0], Z_[0], F_[1], Z_[1], F_[2], Z_[2], F_[3], Z_[3], F_[4], Z_[4], F_[5], Z_[5], F_[6], Z_[6], F_[7], Z_[7], &stage, &arc, &v0);
    }
    uint64_t st_b = 0, near_b = S.sz[3]; for (int i = 0; i < n_st; i++) st_b += asz[st_ar + i]; for (int i = 0; i < n_ar; i++) if (!far_ok || !AR_EXPERTS(i)) near_b += asz[i];
    printf("SESSION rc=%d stage=%d arena_rc=%u power_rc=%u vtcm=%u layers=%d (blk %d-%d) matrices=%u weights=%.2f GB areas=%d\n", rc, stage, arc, pwr, vsz, NL, first_blk, first_blk + n_blk - 1, nd, (double)(tot - st_b) / 1e9, n_ar);
    printf("CONTEXT %u tokens, state %.3f GB in %d area%s, ordinary memory %.3f GB\n", (unsigned)KV_CAP, (double)st_b / 1e9, n_st, n_st > 1 ? "s" : "", (double)near_b / 1e9);
    return rc != 0 || stage != SC3_STAGE_OK;
}

enum { REC = 8192 + 2048 + 4 + 2048 + 8192 }; /* res, x, inj, y, res after */
static float *ref; static uint32_t ref_t;
static const float *rec(uint32_t t, int l, int half) { return ref + ((size_t)t * (size_t)(2 * NL) + (size_t)(2 * l + half)) * REC; }
/* The indexer's saved state. A chained layer may leave the pool scores alone (nothing reads them), so they are blanked before
 * states are compared; idx_dump writes all of it as the separate requests left it, for a comparison between two libraries. */
static void no_scores(uint8_t *st) { for (int l = 0; l < NL; l++) if (is_fa(l)) memset(st + idx_at[l][4], 0, KV_CAP); }
static void idx_dump(const uint8_t *st) {
    for (int l = 0; l < NL; l++) if (is_fa(l)) { const struct sc3_qsa_state *q = (const void *)(st + idx_at[l][0]); const uint64_t v = q->valid, p = q->pools, n[6] = { sizeof *q, v * 256u, p * 256u, v * 8u, p * 4u, q->sel_count * 4u };
        if (v > KV_CAP || p > v / 4u || q->sel_count > SC3_QSA_MAX_SEL) { QFAIL("indexer state of layer %d is damaged", l); continue; }
        for (int i = 0; i < 6; i++) fwrite(st + idx_at[l][i], 1, n[i], fout);
        printf("INDEXER blk %d: %u rows, %u pools, %u selected\n", first_blk + l, q->valid, q->pools, q->sel_count); }
}
static int attn_packets(int l, uint32_t pos, struct sc3_rsp *r) {
    const struct sc3_chain_layer *c = (const struct sc3_chain_layer *)(S.b[0] + H->chain_tab_off) + l;
    if (c->kind == SC3_CHAIN_GDN) return packet(SC3_OP_QWEN4_GDN_DECODE, c->attn, 0, 0, r);
    int rc = packet(SC3_OP_QWEN4_QSA_DECODE, c->attn, pos, 0, r); return rc ? rc : packet(SC3_OP_QWEN4_FA_DECODE, c->attn, pos, 0, r);
}
/* ATTN_CHECK: after a separate attention request, recompute every head's output here, once over the rows the indexer
 * selected and once over all rows. compare the printed errors: a library with SC3_QWEN4_QSA_ATTN must be near the
 * selected rows, one without it near all rows. */
static void attn_check(int l, uint32_t pos) {
    const struct sc3_chain_layer *c = (const struct sc3_chain_layer *)(S.b[0] + H->chain_tab_off) + l;
    const struct sc3_fa_layer *fl = (const struct sc3_fa_layer *)(S.b[0] + H->fa_tab_off) + c->attn;
    const struct sc3_qsa_layer *ql = (const struct sc3_qsa_layer *)(S.b[0] + H->qsa_tab_off) + c->attn;
    sync_state();
    const struct sc3_qsa_state *st = (const void *)(S.b[2] + ql->state_off); const uint32_t *sel = (const void *)(S.b[2] + ql->sel_off);
    if (g_kinds) { printf("ATTN blk %d pos %u: not compared, the rows are not in 8 bits\n", first_blk + l, pos); return; }
    const uint8_t *ws = S.b[3] + H->kv_k_off; const float *q = (const void *)(ws + 36864u), *out = (const void *)(ws + SC3_FA_WS_PREGATE_OFF);
    double es = 0, ea = 0;
    for (int h = 0; h < 16; h++) {
        const uint8_t *k = S.b[2] + fl->k_cache_off + (size_t)(h / 8) * (fl->kv_seq_max / 16u) * 4608u, *v = S.b[2] + fl->v_cache_off + (size_t)(h / 8) * (fl->kv_seq_max / 16u) * 4608u;
        const double a = sc3_attn_ref_err(q + h * 256, k, v, sel, st->sel_count, 0.0625, out + h * 256);
        const double b = sc3_attn_ref_err(q + h * 256, k, v, NULL, pos + 1u, 0.0625, out + h * 256);
        es = !(a <= es) ? a : es;
        ea = !(b <= ea) ? b : ea;
    }
    printf("ATTN blk %d pos %u: %u selected of %u, worst head error against selected rows %.2e, against all rows %.2e\n", first_blk + l, pos, st->sel_count, pos + 1u, es, ea);
}

static void input(float *res, uint32_t i) { fill(0x9E37u * i + 5u, 8192); const float *b = rec(i % ref_t, 0, 0); for (int k = 0; k < 8192; k++) res[k] = b[k] * (1.f + in_buf[k]); }

/* the step's own packet, for separate-packet passes; and its input, for both kinds */
static void emb_in(uint32_t t) {
#ifdef SC3_QWEN4_PLE
    if (PL >= 0) memcpy(S.b[3] + SC3_PLE_IN_OFF(H), emb + (size_t)(t % ref_t) * 2048u, 8192);
#else
    (void)t;
#endif
}
static int ple_packet(int l, struct sc3_rsp *r) {
#ifdef SC3_QWEN4_PLE
    if (l == PL) return packet(SC3_OP_QWEN4_PLE, 0, 0, 0, r);
#else
    (void)l; (void)r;
#endif
    return 0;
}
#ifdef SC3_QWEN4_PLE
/* Error of what the step added to the residual, not of the residual itself. */
static double derr(const float *a, const float *want, const float *before) { double d = 0, s = 0; for (int i = 0; i < 8192; i++) { const double e = (double)a[i] - want[i], w = (double)want[i] - before[i]; d += e * e; s += w * w; } return sqrt(d / (s + 1e-300)); }
static void ple_test(const uint8_t *zero) {
    struct sc3_rsp r; uint8_t *b = S.b[3]; float *res = (float *)(b + SC3_HC_RES_OFF(H)), *in = (float *)(b + SC3_PLE_IN_OFF(H)); const struct sc3_ple *p = (const struct sc3_ple *)(S.b[0] + H->ple_off); const uint8_t *st = S.b[2] + p->state_off; double w = 0; int rc;
    sync_state(); memcpy(S.b[2], zero, S.sz[2]);
    for (uint32_t t = 0; t < ref_t; t++) { const float *before = rec(t, PL - 1, 1) + 8192 + 2048 + 4 + 2048, *want = rec(t, PL, 0); memcpy(res, before, 32768); emb_in(t); if ((rc = packet(SC3_OP_QWEN4_PLE, 0, 0, 0, &r))) QFAIL("engram token %u status %d aux %u", t, rc, r.aux); const double e = derr(res, want, before); if (!(e <= w)) w = e; fwrite(res, 1, 32768, fout); }
    printf("ENGRAM worst of %u tokens: %.1e of what it adds\n", ref_t, w); if (!(w < 1e-3)) QFAIL("engram accuracy %.2e", w);
    sync_state(); uint32_t n; memcpy(&n, st, 4); if (n != ref_t) QFAIL("engram history counts %u tokens", n);
    /* refused requests change neither the residual nor the history */
    uint8_t *keep = malloc(SC3_PLE_STATE_BYTES); float *kr = malloc(32768); memcpy(keep, st, SC3_PLE_STATE_BYTES); const float *before = rec(0, PL - 1, 1) + 8192 + 2048 + 4 + 2048;
    for (int k = 0; k < 6; k++) { memcpy(res, before, 32768); emb_in(0); if (k == 3) in[1500] = NAN; if (k == 4) in[0] = INFINITY; if (k == 5) res[5000] = NAN; memcpy(kr, res, 32768); rc = packet(SC3_OP_QWEN4_PLE, k == 0, k == 1, k == 2, &r); if (rc != (k < 3 ? SC3_ST_BAD_ARG : SC3_ST_GEMV_BAD)) QFAIL("engram refusal %d: status %d aux %u", k, rc, r.aux); sync_state(); if (memcmp(kr, res, 32768) || memcmp(keep, st, SC3_PLE_STATE_BYTES)) QFAIL("refused engram request %d changed something", k); }
    /* and the next token is as if they had not happened */
    float *a = malloc(32768); memcpy(res, before, 32768); emb_in(0); rc = packet(SC3_OP_QWEN4_PLE, 0, 0, 0, &r); memcpy(a, res, 32768); sync_state(); memcpy(S.b[2] + p->state_off, keep, SC3_PLE_STATE_BYTES); memcpy(res, before, 32768); emb_in(0); rc |= packet(SC3_OP_QWEN4_PLE, 0, 0, 0, &r); if (rc || memcmp(a, res, 32768)) QFAIL("engram step differs after a restore");
    enum { N = 64 }; const int m = getenv("QUASAR_NT") ? atoi(getenv("QUASAR_NT")) : N; static double d[N], h[N]; for (int i = 0; i < m && i < N; i++) { memcpy(res, before, 32768); emb_in((uint32_t)i); if (packet(SC3_OP_QWEN4_PLE, 0, 0, 0, &r)) QFAIL("timing engram"); d[i] = last_dsp; h[i] = last_host; }
    qsort(d, (size_t)m, 8, cmpd); qsort(h, (size_t)m, 8, cmpd); printf("TIMING engram alone n=%d dsp_med=%.1f dsp_min=%.1f host_med=%.1f host_min=%.1f us\n", m, d[m/2], d[0], h[m/2], h[0]); free(keep); free(kr); free(a);
}
#endif
static uint32_t first_top(const float *v) { uint32_t b = 0; for (uint32_t i = 1; i < VOC; i++) if (v[i] > v[b]) b = i; return b; }
/* The output layer after the last layer of the pack; zero = the state arena of a fresh session. */
static void head_test(const char *ref_file, const uint8_t *zero) {
    struct sc3_rsp r; uint8_t *b = S.b[3]; float *res = (float *)(b + SC3_HC_RES_OFF(H)), *x = (float *)(b + H->raw_act_f32_off), *lg = (float *)(b + SC3_HEAD_LOGITS_OFF(H)); const size_t lb = (size_t)VOC * 4u, one = 8192u + lb;
    uint32_t h[4]; const int f = open(ref_file, O_RDONLY); if (f < 0) { QFAIL("no head reference"); return; } rd(f, h, 16, 0); if (h[0] != 0x44414548u || h[1] != ref_t || h[2] != VOC) { QFAIL("head reference is for something else"); close(f); return; }
    float *hr = malloc(one), *keep = malloc(lb); double wx = 0, wy = 0; int tops = 0;
    for (uint32_t t = 0; t < ref_t; t++) { rd(f, hr, one, 16 + (off_t)(t * one)); const float *want = hr + 2048;
        memcpy(res, rec(t, NL - 1, 1) + 8192 + 2048 + 4 + 2048, 32768); memset(x, 0xA5, 8192); memset(lg, 0xA5, lb);
        if (packet(SC3_OP_QWEN4_HEAD, 0, 0, 0, &r) || r.logits_off != SC3_HEAD_LOGITS_OFF(H)) QFAIL("head token %u status %d aux %u", t, r.status, r.aux);
        const double ex = rerr(x, hr, 2048), ey = rerr(lg, want, (int)VOC); if (!(ex <= wx)) wx = ex; if (!(ey <= wy)) wy = ey; fwrite(lg, 1, lb, fout);
        if (r.argmax != first_top(lg)) QFAIL("head token %u: reported top %u is not the top of its own scores", t, r.argmax);
        if (r.argmax == first_top(want)) tops++; else QFAIL("head token %u: top %u, reference %u", t, r.argmax, first_top(want)); }
    close(f); printf("HEAD vocab %u worst of %u tokens: mix %.1e scores %.1e, top token matches %d/%u\n", VOC, ref_t, wx, wy, tops, ref_t); if (!(wx < 1e-3)) QFAIL("head mix %.2e", wx); if (!(wy < 5e-3)) QFAIL("head scores %.2e", wy);
    /* layers and output layer in one call, against two */
    enum { HTK = 8 }; float *out = malloc(HTK * lb), *ro = malloc(HTK * 32768u); uint32_t top[HTK]; int bad = 0;
    for (int pass = 0; pass < 2; pass++) { sync_state(); memcpy(S.b[2], zero, S.sz[2]);
        for (uint32_t t = 0; t < HTK; t++) { input(res, t); emb_in(t); memset(lg, 0xA5, lb); int rc = packet(SC3_OP_QWEN4_CHAIN, 0, t, (uint32_t)NL | (pass ? SC3_CHAIN_HEAD : 0u), &r); if (!pass) rc |= packet(SC3_OP_QWEN4_HEAD, 0, 0, 0, &r);
            if (rc) QFAIL("%s token %u status %d aux %u at %u", pass ? "chain with head" : "chain, head", t, rc, r.aux, r.argmax);
            if (!pass) { memcpy(out + (size_t)t * VOC, lg, lb); memcpy(ro + t * 8192u, res, 32768); top[t] = r.argmax; fwrite(&top[t], 1, 4, fout); fwrite(lg, 1, lb, fout); }
            else if (memcmp(out + (size_t)t * VOC, lg, lb) || memcmp(ro + t * 8192u, res, 32768) || top[t] != r.argmax || r.logits_off != SC3_HEAD_LOGITS_OFF(H)) bad++; } }
    if (bad) QFAIL("%d of %d calls with the head differ", bad, HTK);
    printf("HEAD %d layers and output layer x %d tokens, one call vs two: outputs differ %d\n", NL, HTK, bad);
    /* refusals leave the scores alone and the session usable */
    memcpy(keep, lg, lb); int rc;
    if ((rc = packet(SC3_OP_QWEN4_HEAD, 1, 0, 0, &r)) != SC3_ST_BAD_ARG) QFAIL("head with an index: status %d", rc);
    if ((rc = packet(SC3_OP_QWEN4_HEAD, 0, 0, 1, &r)) != SC3_ST_BAD_ARG) QFAIL("head with a flag: status %d", rc);
    if ((rc = packet(SC3_OP_QWEN4_CHAIN, 0, 0, (uint32_t)NL | 0x200u, &r)) != SC3_ST_BAD_ARG) QFAIL("chain with an unknown flag: status %d", rc);
    if ((rc = packet(SC3_OP_QWEN4_CHAIN, 0, 0, SC3_CHAIN_HEAD, &r)) != SC3_ST_BAD_ARG) QFAIL("head without layers: status %d", rc);
    if (memcmp(keep, lg, lb)) QFAIL("a refused request changed the scores");
    input(res, 0); res[5000] = NAN; if ((rc = packet(SC3_OP_QWEN4_HEAD, 0, 0, 0, &r)) != SC3_ST_GEMV_BAD || r.aux != 55u) QFAIL("NaN into the head: status %d aux %u", rc, r.aux);
    memcpy(res, ro, 32768); if (packet(SC3_OP_QWEN4_HEAD, 0, 0, 0, &r) || memcmp(out, lg, lb) || r.argmax != top[0]) QFAIL("head not usable after a refused input");
    /* timing: head alone, its mix alone, then layers with the head */
    enum { NH = 64 }; const int n = getenv("QUASAR_NT") ? atoi(getenv("QUASAR_NT")) : NH; static double d[3][NH], ho[3][NH], in[NH]; if (n < 1 || n > NH) { QFAIL("QUASAR_NT"); return; }
    for (int i = 0; i < n; i++) { memcpy(res, ro + (i % HTK) * 8192u, 32768); if (packet(SC3_OP_QWEN4_HEAD, 0, 0, 0, &r)) QFAIL("timing head"); d[0][i] = last_dsp; ho[0][i] = last_host; if (packet(SC3_OP_QWEN4_HC, HEAD_SITE, 0, 0, &r)) QFAIL("timing mix"); d[1][i] = last_dsp; ho[1][i] = last_host; }
    for (int i = 0; i < n; i++) { input(res, 300u + (uint32_t)i); emb_in((uint32_t)i); if (packet(SC3_OP_QWEN4_CHAIN, 0, HTK + (uint32_t)i, (uint32_t)NL | SC3_CHAIN_HEAD, &r)) QFAIL("timing chain with head"); d[2][i] = last_dsp; ho[2][i] = last_host; in[i] = ((const uint32_t *)(b + SC3_CHAIN_TICKS_OFF(H)))[(uint32_t)NL * SC3_CHAIN_STAGES - 1u] / 19.2; }
    static const char *nm[3] = { "head alone", "head mix alone", "layers and head" }; for (int k = 0; k < 3; k++) { qsort(d[k], (size_t)n, sizeof(double), cmpd); qsort(ho[k], (size_t)n, sizeof(double), cmpd); printf("TIMING %s n=%d dsp_med=%.1f dsp_min=%.1f host_med=%.1f host_min=%.1f us\n", nm[k], n, d[k][n/2], d[k][0], ho[k][n/2], ho[k][0]); }
    qsort(in, (size_t)n, sizeof(double), cmpd); printf("TIMING head inside the call, before its scores are flushed: med=%.1f min=%.1f us\n", in[n/2], in[0]);
    free(hr); free(keep); free(out); free(ro);
}

#ifndef QUASAR_MAIN
#define QUASAR_MAIN main
#endif
int QUASAR_MAIN(int argc, char **argv) {
    if (argc == 6 || argc == 8) emb_file = argv[--argc];
    if (argc != 5 && argc != 7) { fprintf(stderr, "usage: %s <so> <pack dir> <ref file> <out dir> [<head pack dir> <head ref file>] [<embedding file>]\n", argv[0]); return 2; }
    if (argc == 7) head_dir = argv[5];
    out_dir = argv[4]; lean = 1; setvbuf(stdout, NULL, _IOLBF, 0); const int cap = getenv("CAP_TEST") != NULL; ext = getenv("EXT") != NULL;
    char p[1100]; snprintf(p, sizeof p, "%s/outputs.bin", out_dir); fout = fopen(p, "wb"); if (!fout) return 2;
    if (ext) { struct remote_rpc_effective_domain_id q = { .domain_name = (char *)"nsp1000", .domain_name_len = 7, .session_id = 0 }; if (remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &q, sizeof q) || !q.effective_domain_id) { printf("no effective domain\n"); return 1; } dom = q.effective_domain_id; }
    struct remote_rpc_control_unsigned_module um = { .domain = dom, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    rpcmem_init(); if (qsetup(argv[1], argv[2], cap)) { printf("QUASAR_OVERALL=FAIL setup\n"); return 1; }
    if (hook_ready) hook_ready();
    if (cap) { printf("QUASAR_OVERALL=PASS table sizes\n"); return 0; }
    uint32_t h[4]; int f = open(argv[3], O_RDONLY); if (f < 0) return 2; rd(f, h, 16, 0); ref_t = h[2]; if (h[0] != (uint32_t)first_blk || h[1] != (uint32_t)NL || !ref_t || ref_t > 64) { printf("reference is for other layers\n"); return 2; }
    const size_t rn = (size_t)ref_t * (size_t)(2 * NL) * REC; ref = malloc(rn * 4); rd(f, ref, rn * 4, 16); close(f);
    if (emb_file) { f = open(emb_file, O_RDONLY); struct stat sb; if (f < 0 || fstat(f, &sb) || sb.st_size != (off_t)ref_t * 8192) { printf("embedding file is for something else\n"); return 2; } emb = malloc((size_t)ref_t * 8192u); rd(f, emb, (size_t)ref_t * 8192u, 0); close(f); }
    struct sc3_rsp r; uint8_t *b = S.b[3]; float *res = (float *)(b + SC3_HC_RES_OFF(H)), *x = (float *)(b + H->raw_act_f32_off), *y = (float *)(b + H->raw_out_off), *inj = (float *)(b + SC3_HC_INJ_OFF(H));
    uint8_t *zero = malloc(S.sz[2]), *end = malloc(S.sz[2]); sync_state(); memcpy(zero, S.b[2], S.sz[2]);
    if (getenv("HEAD_ONLY")) { if (head_dir) head_test(argv[6], zero); printf("QUASAR_HEAD_ONLY=%s\n", fails ? "FAIL" : "PASS"); return fails != 0; } /* CPU stand-in only */
    if (!getenv("LAST_ONLY")) { /* CPU stand-in only: straight to the two-session part */
    /* 1: stages against the reference */
    static const double lim[4] = { 1e-3, 5e-3, 1e-3, 5e-3 }; double top[4] = {0}; /* mix, attention, scatter weights, MoE */
    for (int l = 0; l < NL; l++) { double w[2][3] = {{0}};
        for (uint32_t t = 0; t < ref_t; t++) for (int half = 0; half < 2; half++) { const float *c = rec(t, l, half); int rc;
            memcpy(res, c, 32768); if (hc_op(2u * (uint32_t)l + (uint32_t)half, 0, &r)) QFAIL("mix layer %d status %d aux %u", l, r.status, r.aux); const double ex = rerr(x, c + 8192, 2048), ei = rerr(inj, c + 10240, 4); fwrite(x, 1, 8192, fout);
            memcpy(x, c + 8192, 8192); memset(y, 0xA5, 8192); rc = half ? packet(SC3_OP_QWEN4_MOE, (uint32_t)l, 0, 0, &r) : attn_packets(l, t, &r); if (rc) QFAIL("%s layer %d token %u status %d aux %u", half ? "MoE" : "attention", l, t, rc, r.aux);
            const double ey = rerr(y, c + 10244, 2048); fwrite(y, 1, 8192, fout); if (!(ex <= w[half][0])) w[half][0] = ex; if (!(ei <= w[half][1])) w[half][1] = ei; if (!(ey <= w[half][2])) w[half][2] = ey; }
        printf("STAGES blk %d worst of %u tokens: mix %.1e %s %.1e | mix %.1e moe %.1e | scatter %.1e %.1e\n", first_blk + l, ref_t, w[0][0], is_fa(l) ? "full_attention" : "gdn", w[0][2], w[1][0], w[1][2], w[0][1], w[1][1]);
        const double v[4] = { w[0][0] > w[1][0] ? w[0][0] : w[1][0], w[0][2], w[0][1] > w[1][1] ? w[0][1] : w[1][1], w[1][2] }; for (int k = 0; k < 4; k++) { if (!(v[k] < lim[k])) QFAIL("accuracy layer %d stage %d: %.2e", l, k, v[k]); if (v[k] > top[k]) top[k] = v[k]; } }
    printf("STAGES worst mix %.1e attention %.1e scatter %.1e moe %.1e\n", top[0], top[1], top[2], top[3]);
    if (!getenv("STAGES_ONLY")) { /* CPU stand-in only */
#ifdef SC3_QWEN4_PLE
    if (PL >= 0) ple_test(zero);
#endif
    /* 2: one call against separate packets, from the same state */
    enum { CTK = 12 }; float *out = malloc(CTK * 32768u); int bad = 0;
    for (int pass = 0; pass < 2; pass++) { sync_state(); memcpy(S.b[2], zero, S.sz[2]);
        for (uint32_t t = 0; t < CTK; t++) { input(res, t); emb_in(t); int rc = 0;
            if (!pass) for (int l = 0; l < NL; l++) { const uint32_t s = 2u * (uint32_t)l; rc |= ple_packet(l, &r); rc |= hc_op(s, 0, &r); rc |= attn_packets(l, t, &r); rc |= hc_op(s, 1, &r); rc |= hc_op(s + 1, 0, &r); rc |= packet(SC3_OP_QWEN4_MOE, (uint32_t)l, 0, 0, &r); rc |= hc_op(s + 1, 1, &r); }
            else rc = packet(SC3_OP_QWEN4_CHAIN, 0, t, (uint32_t)NL, &r);
            if (rc) QFAIL("%s token %u status %d aux %u layer %u", pass ? "chain" : "separate", t, rc, r.aux, r.argmax);
            for (int i = 0; i < 8192; i++) if (!isfinite(res[i])) { QFAIL("non-finite output"); break; }
            if (!pass) { memcpy(out + t * 8192u, res, 32768); fwrite(res, 1, 32768, fout); } else if (memcmp(out + t * 8192u, res, 32768)) bad++; }
        sync_state(); if (!pass) idx_dump(S.b[2]); no_scores(S.b[2]); if (!pass) memcpy(end, S.b[2], S.sz[2]); else if (memcmp(end, S.b[2], S.sz[2])) QFAIL("saved state differs after the chained call"); }
    if (bad) QFAIL("%d of %d chained outputs differ", bad, CTK);
    printf("CHAIN %d layers x %d tokens, one call vs separate: outputs differ %d\n", NL, CTK, bad);
    /* 3: a NaN input is refused and leaves the session usable */
    sync_state(); memcpy(S.b[2], zero, S.sz[2]); input(res, 0); res[4097] = NAN; int rc = packet(SC3_OP_QWEN4_CHAIN, 0, 0, (uint32_t)NL, &r); if (rc != SC3_ST_GEMV_BAD || r.aux != 55u) QFAIL("NaN: status %d aux %u", rc, r.aux);
    { memcpy(x, rec(0, 0, 1) + 8192, 8192); x[900] = NAN; rc = packet(SC3_OP_QWEN4_MOE, 0, 0, 0, &r); if (rc != SC3_ST_GEMV_BAD) QFAIL("NaN into MoE: status %d", rc); }
    sync_state(); memcpy(S.b[2], zero, S.sz[2]); input(res, 0); emb_in(0); if (packet(SC3_OP_QWEN4_CHAIN, 0, 0, (uint32_t)NL, &r) || memcmp(out, res, 32768)) QFAIL("not usable after a refused input");
    /* 4: timing */
    enum { NTM = 64 }; const int NT = getenv("QUASAR_NT") ? atoi(getenv("QUASAR_NT")) : NTM; if (NT < 1 || NT > NTM) return 2; static double td[NTM], th[NTM], tk[QL_MAX][SC3_CHAIN_STAGES][NTM]; sync_state(); memcpy(S.b[2], end, S.sz[2]);
    for (int i = 0; i < NT; i++) { input(res, 100u + (uint32_t)i); emb_in((uint32_t)i); if (packet(SC3_OP_QWEN4_CHAIN, 0, CTK + (uint32_t)i, (uint32_t)NL, &r)) { QFAIL("timing step %d", i); break; } td[i] = last_dsp; th[i] = last_host; const uint32_t *q = (const uint32_t *)(b + SC3_CHAIN_TICKS_OFF(H)); for (int l = 0; l < NL; l++) for (int k = 0; k < (int)SC3_CHAIN_STAGES; k++) tk[l][k][i] = q[(size_t)l * SC3_CHAIN_STAGES + (size_t)k] / 19.2; }
    qsort(td, (size_t)NT, sizeof *td, cmpd); qsort(th, (size_t)NT, sizeof *th, cmpd); printf("TIMING chain %d layers n=%d dsp_med=%.1f dsp_min=%.1f host_med=%.1f host_min=%.1f us\n", NL, NT, td[NT/2], td[0], th[NT/2], th[0]);
    static const char *sn[7] = { "mix", "indexer", "attention", "combine", "mix", "moe", "combine" }; for (int l = 0; l < NL; l++) { double s = 0; printf("TIMING blk %d %s:", first_blk + l, is_fa(l) ? "full_attention" : "gdn"); for (int k = 0; k < 7; k++) { qsort(tk[l][k], (size_t)NT, sizeof(double), cmpd); s += tk[l][k][NT/2]; printf(" %s %.1f", k == 1 && l == PL ? "engram" : sn[k], tk[l][k][NT/2]); } printf(" | sum %.1f us\n", s); }
    /* 5: the same across 2,051 tokens, where the selection stops being every row: chained up to there, then one call against separate requests */
    if (KV_CAP >= 2064u && !getenv("NO_LONG")) { enum { LTK = 8 }; const uint32_t from = getenv("LONG_AT") ? (uint32_t)atoi(getenv("LONG_AT")) : 2048u; if (from + LTK > KV_CAP) return 2; uint8_t *mid = malloc(S.sz[2]); int far = 0; double ix[LTK]; memset(ix, 0, sizeof ix);
        sync_state(); memcpy(S.b[2], zero, S.sz[2]); for (uint32_t t = 0; t < from; t++) { input(res, t); emb_in(t); if (packet(SC3_OP_QWEN4_CHAIN, 0, t, (uint32_t)NL, &r)) { QFAIL("long: token %u status %d aux %u layer %u", t, r.status, r.aux, r.argmax); break; } }
        sync_state(); no_scores(S.b[2]); memcpy(mid, S.b[2], S.sz[2]);
        for (int pass = 0; pass < 2; pass++) { sync_state(); memcpy(S.b[2], mid, S.sz[2]);
            for (uint32_t t = from; t < from + LTK; t++) { input(res, t); emb_in(t); int rc = 0;
                if (!pass) for (int l = 0; l < NL; l++) { const uint32_t s = 2u * (uint32_t)l; rc |= ple_packet(l, &r); rc |= hc_op(s, 0, &r); rc |= attn_packets(l, t, &r); if (getenv("ATTN_CHECK") && is_fa(l) && !rc) attn_check(l, t); rc |= hc_op(s, 1, &r); rc |= hc_op(s + 1, 0, &r); rc |= packet(SC3_OP_QWEN4_MOE, (uint32_t)l, 0, 0, &r); rc |= hc_op(s + 1, 1, &r); }
                else { rc = packet(SC3_OP_QWEN4_CHAIN, 0, t, (uint32_t)NL, &r); const uint32_t *q = (const uint32_t *)(b + SC3_CHAIN_TICKS_OFF(H)); for (int l = 0; l < NL; l++) if (is_fa(l)) ix[t - from] = q[(size_t)l * SC3_CHAIN_STAGES + 1u] / 19.2; }
                if (rc) QFAIL("long %s token %u status %d aux %u", pass ? "chain" : "separate", t, rc, r.aux);
                if (!pass) { memcpy(out + (t - from) * 8192u, res, 32768); fwrite(res, 1, 32768, fout); } else if (memcmp(out + (t - from) * 8192u, res, 32768)) far++; }
            sync_state(); if (!pass) idx_dump(S.b[2]); no_scores(S.b[2]); if (!pass) memcpy(end, S.b[2], S.sz[2]); else if (memcmp(end, S.b[2], S.sz[2])) QFAIL("saved state differs after the long run"); }
        if (far) QFAIL("%d of %d outputs differ after the long run", far, LTK);
        printf("LONG tokens %u to %u, one call vs separate: outputs differ %d; indexer us", from, from + LTK - 1u, far); for (int i = 0; i < LTK; i++) printf(" %.1f", ix[i]); printf("\n"); free(mid); }
    if (head_dir) head_test(argv[6], zero);
    else if (packet(SC3_OP_QWEN4_HEAD, 0, 0, 0, &r) != SC3_ST_BAD_OP || packet(SC3_OP_QWEN4_CHAIN, 0, 0, (uint32_t)NL | SC3_CHAIN_HEAD, &r) != SC3_ST_BAD_ARG) QFAIL("output layer request accepted without one");
    } }
    if (hook_last) hook_last(zero);
    packet(SC3_OP_QUIT, 0, 0, 0, &r); int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk); dspqueue_close(S.q);
    for (int i = 0; i < n_ar; i++) fastrpc_munmap((int)dom, afd[i], ar[i], asz[i]);
    fastrpc_munmap((int)dom, S.fd[3], S.b[3], S.sz[3]); engine_iface_close(S.h); for (int i = 0; i < n_ar; i++) area_free(i); rpcmem_free(S.b[3]);
    if (fclose(fout)) fails++;
    if (n_clk) { const int e = n_clk < 20 ? n_clk : 20; double a[20], z[20]; memcpy(a, clk_mhz, (size_t)e * 8); memcpy(z, clk_mhz + n_clk - e, (size_t)e * 8); qsort(a, (size_t)e, 8, cmpd); qsort(z, (size_t)e, 8, cmpd); qsort(clk_mhz, (size_t)n_clk, 8, cmpd);
        printf("CLOCK MHz n=%d first20=%.0f last20=%.0f min=%.0f p5=%.0f med=%.0f max=%.0f\n", n_clk, a[e/2], z[e/2], clk_mhz[0], clk_mhz[n_clk/20], clk_mhz[n_clk/2], clk_mhz[n_clk-1]); }
    printf("QUASAR_OVERALL=%s\n", fails ? "FAIL" : "PASS"); return fails != 0;
}
