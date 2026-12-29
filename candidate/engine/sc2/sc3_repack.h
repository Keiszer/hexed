/* S-C3 Phase 1 host repack (the sc3-repack design note,
 * superseded in part by errata).
 *
 * This header + sc3_repack.c are NEW Phase-1 files. They contain the
 * checked GGUF parser, the pack sizing switch, the 731/670 writers and
 * arena-plan arithmetic. The independent validator
 * (sc3_validate_main.c) deliberately does NOT link this file: it
 * carries its own parser, its own fp16 conversions and its own
 * inverse readers so a writer bug cannot validate itself.
 *
 * Pinned contract (Qwen3-1.7B Q4_0 GGUF, sha256 in the pack CLI):
 *   310 tensors: 193x Q4_0 -> mode 628, 3x Q4_1 ffn_down (blk.0/1/2)
 *   -> mode 731 explicit (static coef m, NEVER folded 682), 1x Q6_K
 *   token_embd (tied) -> mode 670 single blob, 113x F32 1-D norms ->
 *   raw copies. Repacked pack size is exactly 1072795648 bytes.
 *   Arena metadata: primary one <=1GiB arena (131072 B header reserve)
 *   plus the ordered THREE-arena 512MiB layer-boundary fallback of
 *   The strict-order 2x512MiB plan is recorded INFEASIBLE
 *   (scan); the relocated 2x512MiB partition is recorded
 *   as FEASIBLE_NONSTRICT metadata only (gives up the strict
 *   order; margin0 is exactly 0). Pack bytes are one strict-order
 *   stream regardless of arena metadata.
 *
 * Claim boundary: host repack only. No arena registration/mapping,
 * no DSP execution, no graph wiring, no accuracy/rate claim.
 */
#ifndef ENGINE_SC2_SC3_REPACK_H
#define ENGINE_SC2_SC3_REPACK_H

#include <stdint.h>
#include <stddef.h>

#define SC3_NTH 8u
#define SC3_HEADER_RESERVE_BYTES 131072ull
#define SC3_ALIGN_PACK 128ull
#define SC3_EXPECTED_TENSORS 310u
#define SC3_EXPECTED_PACK_BYTES 1072795648ull
#define SC3_EXPECTED_NATIVE_BYTES 1050830848ull
#define SC3_EXPECTED_GGUF_SIZE 1056782912ull
#define SC3_ONE_GIB (1ull << 30)
#define SC3_512_MIB (1ull << 29)

#define SC3_MODE_RAW_1D 0u /* manifest string "RAW_1D"; not a DSP mode */
#define SC3_MODE_Q40_PACK 628u
#define SC3_MODE_Q41_PACK 731u /* explicit production form; 682 forbidden */
#define SC3_MODE_Q6K_PACK 670u
#define SC3_MODE_IQ4NL_PACK 647u /* Q1-2: IQ4_NL (split layout, m2 647 form) */
#define SC3_MODE_Q50_PACK 650u   /* Q1-2: Q5_0 (in-tile 704B, m2 650 form) */
#define SC3_MODE_Q80_PACK 510u   /* Q1-2: Q8_0 host leg (padded-native, see .c) */
#define SC3_MODE_BF16_PACK 701u  /* Q1-2: BF16 (m2 701 tile form) */

typedef struct {
    char name[160];
    uint32_t idx;          /* GGUF tensor-directory order */
    uint32_t type_id;
    uint32_t ndims;
    uint64_t dims[4];
    uint64_t elems;
    uint64_t nbytes;       /* native bytes from traits */
    uint64_t file_offset;  /* data_start + offset, checked */
    int64_t layer;         /* planner rank: token_embd -2, blk.N N, output 9999 */
    /* pack assignment (filled by the pack driver) */
    uint32_t mode_pack;    /* 628 | 731 | 670 | SC3_MODE_RAW_1D */
    uint32_t tb;           /* tile bytes; 0 for RAW_1D */
    uint64_t ntiles_per_seg;
    uint64_t pad_rows_total;
    uint64_t pack_offset;
    uint64_t pack_nbytes;
    uint32_t arena_1gib_id;
    uint64_t arena_1gib_off;
    uint32_t arena_512x3_id;
    uint64_t arena_512x3_off;
    uint32_t arena_2x512_reloc_id; /* metadata only  */
    uint64_t arena_2x512_reloc_off;
    uint32_t repacked;     /* cli/gguf_repacked.h: the slices are packed already, for this kernel; type_id is the format they were made from. 0: no */
    uint64_t plain_nbytes; /* then: their size in that format; nbytes is what they take in this file */
} sc3_tensor_t;

typedef struct {
    sc3_tensor_t *tensors;
    uint64_t n_tensors;
    uint64_t alignment;
    uint64_t data_start;
    uint64_t header_end;
    uint64_t file_size;
    uint64_t n_kv;
    /* Q1-2: split metadata when present in this shard (any int kv type). */
    int has_split;
    int64_t split_no, split_count, split_tensors_count;
    uint32_t repacked_version, repacked_chip; /* 0: not a repacked file */
} sc3_gguf_t;

/* Checked GGUF parser. Derives every source range itself with
 * bounds/overflow checks; writes a loud tensor-named reason into err
 * (when non-NULL) and returns -1 on any refusal. On success the
 * caller owns gguf->tensors. */
int sc3_parse_gguf(const char *path, sc3_gguf_t *gguf, char *err, size_t errcap);
/* Q1-2 multi-shard parser: like sc3_parse_gguf but records split.*
 * metadata, has NO 2-D shape gate (per-mode shape validation is the
 * pack driver's job; the synthetic HC tensor R=260 and K=4 conv
 * tensors must parse), and falls back to a small q1b trait table for
 * type ids sc2_loader does not map (IQ4_NL). Same W11-strict span-gap
 * invariant. Returns 0/-1 with the same err discipline. */
int sc3_parse_gguf_q1b(const char *path, sc3_gguf_t *gguf, char *err, size_t errcap);
void sc3_free_gguf(sc3_gguf_t *gguf);

/* SHA-256 of a whole file (streaming). 0 ok, -1 error. */
int sc3_sha256_file(const char *path, char out_hex[65]);
/* MemAvailable from /proc/meminfo in bytes, or (uint64_t)-1. */
uint64_t sc3_mem_available_bytes(void);

/* Pack sizing switch: {628:576, 731:768, 670:896, 702:4096}; anything
 * else (including 682, which is never a pack mode) refuses with -1. */
int sc3_tb_for_mode(uint32_t mode, uint32_t *tb_out);
/* blob = nth * ceil((R/nth)/32) * (K/32) * tb, checked in __int128.
 * Refuses unless R%nth==0 (rows_per exact) -- the K%256 shape gate is
 * the caller's check (sc2_loader_shape_gate). */
int sc3_blob_bytes_checked(uint64_t R, uint64_t K, uint32_t mode, uint32_t nth,
                           uint64_t *out_bytes, uint64_t *ntiles_per_seg_out,
                           uint64_t *rows_per_out);
const char *sc3_mode_name(uint32_t mode_pack); /* "628"|"731"|"670"|"RAW_1D"|"UNKNOWN" */

/* Pack-mode selection per GGUF type for this contract. F32 is only
 * accepted as 1-D raw (the pinned file has zero 2-D F32 tensors);
 * Q4_1 selects 731 explicitly. Returns 0/-1. */
int sc3_pack_mode_for_type(uint32_t type_id, uint32_t ndims, uint32_t *mode_out);

/* Writers (blob region must be zeroed by the caller; pad rows stay 0).
 * Geometry ported from host_main.c 731 arm (static coef) and 670
 * arm (lo/hi planes + fp16 dv), segment order t,ti,kt as in
 * sc2_writers.h / host_main.c tiled620 loops. */
void sc3_write_blob_731(uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K, uint32_t nth);
void sc3_write_blob_670(uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K, uint32_t nth);
/* Q1-2 writers. Blob region must be zeroed by the caller.
 * 647: m2 split layout (weights kt*512, fp16 d sequential per kt at
 *   seg+nkt*512+kt*64), segment order t,ti,kt (host_main.c 647 arm).
 * 650: m2 in-tile 704B layout ([512B nibbles][128B plane @512][fp16 d
 *   @640], plane bit set iff qh bit==0) (host_main.c 650 arm).
 * 701: m2 BF16 tile (vec cp halfword at cp*128 + 2*(pp*32+j)).
 * 510: host-leg padded-native layout pinned by the Q1-2 fixture bytes
 *   (per-row native Q8_0 blocks, rows padded to a multiple of 8 with
 *   zero rows; m2 510 is a non-tiled split-stream form with no tiled
 *   blob format — Q1-3 must re-derive DSP consumption, see q1b pack). */
void sc3_write_blob_647(uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K, uint32_t nth);
void sc3_write_blob_650(uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K, uint32_t nth);
void sc3_write_blob_701(uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K, uint32_t nth);
void sc3_write_blob_510(uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K);

/* Packer-side fp16 conversions (compiler _Float16 casts, RNE). The
 * validator re-implements both conversions with integer code. */
float sc3_fp16_to_f32(uint16_t hv);
uint16_t sc3_f32_to_fp16_rne(float f);

/* Arena plan metadata over tensors already in pack order with
 * pack_offset/pack_nbytes assigned. header = per-arena reserve.
 * 1GiB plan: all arena 0 at header+pack_offset.
 * 512MiB x3: layer-boundary splits after blk.8 and blk.26,
 *   token_embd with blk.0-8 in arena 0, blk.9-26 arena 1,
 *   blk.27+output_norm arena 2.
 * Relocated 2x512 (metadata only): arena 0 = header +
 *   token_embd + blk.0-8 GEMV tensors + blk.9 attn_k/attn_v;
 *   everything else arena 1. Returns 0/-1 (overflow). */
int sc3_assign_arena_plans(sc3_tensor_t *ordered, uint64_t n, uint64_t header_reserve);
/* Strict-order 2x512MiB feasibility scan: counts boundaries
 * where prefix+header<=512MiB and suffix(+header if header_in_both)
 * <=512MiB. Pinned file must yield 0 for every header tried. */
uint64_t sc3_strict2_feasible_count(const sc3_tensor_t *ordered, uint64_t n,
                                    uint64_t header_reserve, int header_in_both);

#endif /* ENGINE_SC2_SC3_REPACK_H */
