/* SC3 S1 session shared layout (host gcc + DSP hexagon-clang).
 *
 * Isolated native dspqueue session contract:
 * the sc3-session design note. New namespace SC3;
 * shipped sc2_layout.h / SC2_VERSION are untouched.
 *
 * Model shape (runtime header fields; never compile-time synth dims):
 * NL=28, 197 descriptors {628:193, 731:3, 670:1}, D=2048, H=16, NKV=8,
 * HD=128, FFN=6144, VOCAB=151936, SEQ_MAX=32 (field), eps bits for
 * 1e-6 (0x358637bd), theta bits for 1e6 (0x49742400), BF16 KV, STAGED
 * layout tag 0, block = 16 positions, 448 KV blocks.
 *
 * Corrected BF16 KV arithmetic: per kind
 * 28*8*32*128*2 = 1,835,008 B; K+V planes = 3,670,016 B (NOT the
 * explores' 36,700,160 B, which is 10x too large).
 *
 * The header lives in W arena's 131,072 B reserve. All fields are
 * uint32_t so host/DSP layouts are identical with no padding; the
 * Python plan tool mirrors this exact field order (dual lock, and
 * the host probe re-validates header.bin against session_plan.tsv
 * before any allocation).
 */
#ifndef ENGINE_SC3_SESSION_LAYOUT_H
#define ENGINE_SC3_SESSION_LAYOUT_H

#include <stdint.h>
#include <stddef.h>

#define SC3_MAGIC_ARENA   0x53433341u /* "SC3A" */
#define SC3_MAGIC_PKT     0x53433350u /* "SC3P" */
#define SC3_VERSION       1u
/* Q1-1 multi-arena (SC3_MULTI_ARENA, default OFF): header v2 reuses
 * the v1 struct size; version field must be 2, w_size := arena0 size,
 * and the reserved tail carries the arena-table fields below. The
 * arena table lives in arena0's reserve at ma_arena_table_off. */
#define SC3_VERSION_MA    2u
#define SC3_MA_MAX_W_ARENAS 32u /* layout bound; IDL fixed slots cap effective n_w */
#define SC3_MA_N_SLOTS_W  8u    /* Q1-2: effective IDL slot cap (w0..w7) */
#define SC3_MA_FLAG_PROBE 2u    /* Q1-2: ma_flags bit1 probe-plan session */
#define SC3_MA_FLAG_PROBE_S 4u  /* Q1-3: ma_flags bit2 probe-S layout session */
#define SC3_MA_FLAG_EXTVA 8u    /* Q1-4: ma_flags bit3 ext-VA arenas present */
#define SC3_MA_FLAG_MOE 16u     /* Q2-1: ma_flags bit4 MoE FFN-block session (probe-S) */
#define SC3_MA_FLAG_GDN 32u     /* Q3-1: ma_flags bit5 GDN linear-attention session (probe-S) */
#define SC3_MA_FLAG_FA  64u     /* Q4a: ma_flags bit6 full-attention hd=256 session (probe-S) */
#define SC3_MA_FLAG_QSA 128u    /* Q4b: ma_flags bit7 QSA indexer stacked on FA (probe-S) */
#define SC3_MA_FLAG_HC  256u    /* bit8 hyper-connection table (needs SC3_QWEN4_HC and _MIXED) */
#define SC3_MA_FLAG_HEAD 1024u /* bit10 output layer: head_desc and head_site (needs SC3_QWEN4_QUASAR) */
#define SC3_MA_FLAG_PLE  2048u /* bit11 engram step: ple_off (needs SC3_QWEN4_PLE) */
#define SC3_MA_FLAG_YIELD 4096u /* bit12 VTCM is held only while a request runs, so two sessions can alternate (SC3_SESSION_YIELD) */
#define SC3_MA_FLAG_DF2 8192u /* bit13 memory for a drafter at the end of the session, SC3_DF2_AREA bytes (needs SC3_DFLASH2) */
#define SC3_MA_FLAG_CHAIN 512u /* bit9 layer table for SC3_OP_QWEN4_CHAIN (needs SC3_QWEN4_CHAIN) */
#define SC3_MA_MAX_S_ARENAS 4u  /* Q1-4: split-S FD bound (32K Q8 needs 2) */
#define SC3_ARENA_KIND_W_NORMAL 0u
#define SC3_ARENA_KIND_W_EXT    1u /* refused in Q1-1 (deferred Q1-4) */
#define SC3_ARENA_KIND_S_NORMAL 2u
#define SC3_ARENA_KIND_STATE_NORMAL 3u /* unused in Q1-1 */
struct sc3_arena {
    uint32_t id;
    uint32_t kind;
    uint64_t va;   /* host img: 0; DSP fills after its own mmap */
    uint64_t size; /* per-FD bytes; must be < 2 GiB */
};

#define SC3_N_LAYER       28u
#define SC3_N_DESC        197u /* 28*7 + 1 head */
#ifdef SC3_QWEN4_QUASAR
#ifdef SC3_STEPS
#define SC3_DESC_SLOTS    513u /* 40 layers with experts use about 260 */
#else
#define SC3_DESC_SLOTS    257u /* 20 Qwen4 layers use 215 */
#endif
#define SC3_MOE_MAX_LAYERS 20u
#else
#define SC3_DESC_SLOTS    SC3_N_DESC
#define SC3_MOE_MAX_LAYERS 4u
#endif
#define SC3_D_MODEL       2048u
#define SC3_N_HEAD        16u
#define SC3_N_KV_HEAD     8u
#define SC3_HEAD_DIM      128u
#define SC3_FFN_DIM       6144u
#define SC3_VOCAB         151936u
#define SC3_ROWCACHE_SLOTS 32u
#if defined(SC3_LIVE_SEQ32768)
#define SC3_SEQ_MAX       32768u
#elif defined(SC3_LIVE_SEQ1024)
#define SC3_SEQ_MAX       1024u
#elif defined(SC3_LIVE_SEQ512)
#define SC3_SEQ_MAX       512u
#else
#define SC3_SEQ_MAX       32u
#endif
#define SC3_NTH           8u
#define SC3_EPS_BITS      0x358637bdu /* f32 9.99999997e-07 */
#define SC3_THETA_BITS    0x49742400u /* f32 1000000.0 exact */

#define SC3_KV_BF16         1u
#define SC3_KV_Q8_0         2u
#define SC3_KV_LAYOUT_STAGED 0u
#define SC3_KV_BLOCK_TOKENS 16u
#define SC3_KV_BLOCKS_PER_HEAD (SC3_SEQ_MAX / SC3_KV_BLOCK_TOKENS) /* 2 */
#define SC3_KV_NBLOCKS (SC3_N_LAYER * SC3_N_KV_HEAD * SC3_KV_BLOCKS_PER_HEAD) /* 448 */
#define SC3_KV_BLOCK_ELEMS (SC3_KV_BLOCK_TOKENS * SC3_HEAD_DIM) /* 2048 bf16 */
#ifdef SC3_M6_KV_Q8
/* Per 16-token block: int8_t q[16][128] (2048 B) + float d[16][4] (256 B) = 2304 B (128B aligned). */
#define SC3_KV_BLOCK_BYTES (SC3_KV_BLOCK_TOKENS * (SC3_HEAD_DIM + 4u * 4u)) /* 2304 */
#define SC3_KV_TYPE_ACTIVE SC3_KV_Q8_0
#else
#define SC3_KV_BLOCK_BYTES (SC3_KV_BLOCK_ELEMS * 2u) /* 4096 */
#define SC3_KV_TYPE_ACTIVE SC3_KV_BF16
#endif
#define SC3_KV_PLANE_BYTES (SC3_KV_NBLOCKS * SC3_KV_BLOCK_BYTES) /* per kind */
#define SC3_KV_TOTAL_BYTES (2u * SC3_KV_PLANE_BYTES) /* K+V */

/* Descriptor kinds: index L*7+k, head at 196. */
enum {
    SC3_DK_Q = 0, SC3_DK_K, SC3_DK_V, SC3_DK_O,
    SC3_DK_GATE, SC3_DK_UP, SC3_DK_DOWN, SC3_DK_NKIND
};
#define SC3_DESC_HEAD_IDX (SC3_N_LAYER * SC3_DK_NKIND) /* 196 */
#define SC3_DESC_L(L, K) ((((uint32_t)(L)) * SC3_DK_NKIND) + (uint32_t)(K))

#define SC3_MODE_Q40_STAT  628u
#define SC3_MODE_Q41_STAT  731u
#define SC3_MODE_Q6K       670u
#define SC3_MODE_IQ4NL     647u /* Q1-2: MA-probe branch only (never graph) */
#define SC3_MODE_Q50_HOST  650u /* Q1-3 probe-S only (never PC/graph DSP dispatch) */
#define SC3_MODE_Q80_GDN   510u /* Q3-1: session-local 510-class Q8_0 GEMV */
#define SC3_MODE_BF16_PROBE 701u /* Q1-3 probe-S only (cls5 f32-splat prep) */
#define SC3_MODE_F32_PROBE 702u /* Q1-3 probe-S only (cls5 f32-splat prep) */
/* Zero-line-cost probe acceptance for sess_gemv (macro-OFF expands to
 * the constant 0 so the legacy condition folds to itself). Q1-3
 * generalizes the Q1-2 SC3_PROBE647_OK macro: 647 under PC/PS, plus
 * 650/701/702 under PS only. One-line definitions (FARF __LINE__). */
#ifdef SC3_MULTI_ARENA
#define SC3_PROBE_OK(mode, hdr) (((mode) == 647u && ((hdr)->ma_flags & SC3_MA_FLAG_PROBE)) || ((((mode) == 650u) || ((mode) == 701u) || ((mode) == 702u)) && ((hdr)->ma_flags & SC3_MA_FLAG_PROBE_S)))
#define SC3_PROBE647_OK(mode, hdr) SC3_PROBE_OK(mode, hdr)
#define SC3_PROBE_S_GEMV_OK(hdr, R) (((hdr)->ma_flags & SC3_MA_FLAG_PROBE_S) && ((uint64_t)(R) * 4ull + 4096ull <= (uint64_t)((hdr)->raw_resid_off - (hdr)->raw_out_off)))
#define SC3_PROBE_S_FILL_REGS(hdr, regs, totalp) sc3_probe_s_fill_regs((hdr), (void *)(regs), (totalp))
#define SC3_S48_EXPECTED_TOTAL(hdr, regs, ps_total) (ps_total)
#define SC3_REGS_STORAGE
#else
#define SC3_PROBE_OK(mode, hdr) 0
#define SC3_PROBE647_OK(mode, hdr) 0
#define SC3_PROBE_S_GEMV_OK(hdr, R) 0
#define SC3_PROBE_S_FILL_REGS(hdr, regs, totalp) do { } while (0)
#define SC3_S48_EXPECTED_TOTAL(hdr, regs, ps_total) SC3_S_TOTAL_BYTES
#define SC3_REGS_STORAGE static const
#endif
/* Q1-4 OFF-folding resolver/fill macros (one-line definitions; MA-off
 * expansions are the legacy expressions so macro-OFF codegen folds to
 * the validated donor shapes; helpers sc3_s_ptr/sc3_w_ptr64/sc3_s_ok/
 * sc3_s_off/sc3_s_fd_* are defined in sc3session_impl.c under MA). */
#ifdef SC3_MULTI_ARENA
struct sc3_ctx;
struct sc3_desc;
uint8_t *sc3_s_ptr(const struct sc3_ctx *c, uint64_t off);
uint64_t sc3_s_fd_off(const struct sc3_ctx *c, uint64_t off);
uint8_t *sc3_s_fd_base(const struct sc3_ctx *c, uint64_t off);
uint64_t sc3_s_fd_size(const struct sc3_ctx *c, uint64_t off);
int sc3_s_ok(const struct sc3_ctx *c, const void *p);
uint64_t sc3_s_off(const struct sc3_ctx *c, const void *p);
uint64_t sc3_w_ptr64(const struct sc3_ctx *c, const struct sc3_desc *d);
#define SC3_S_PTR(c, off) sc3_s_ptr((c), (off))
#define SC3_W_PTR64(c, d) sc3_w_ptr64((c), (d))
#define SC3_S_OK(c, Sva, p) sc3_s_ok((c), (p))
#define SC3_S_OFF(c, Sva, p) sc3_s_off((c), (p))
#define SC3_S_AT(base, c, off) sc3_s_ptr((c), (off))
#define SC3_S_AP_BASE(c, off) sc3_s_fd_base((c), (off))
#define SC3_S_AP_SIZE(c, off) sc3_s_fd_size((c), (off))
#define SC3_S_FD_OFF(c, off) sc3_s_fd_off((c), (off))
#define SC3_MA_PACKET_REFUSE(c, req) (((c)->fault_terminal && (req).op != SC3_OP_QUIT) || ((c)->hdr && (c)->hdr->version == SC3_VERSION_MA && !atomic_load(&(c)->ma_complete) && (req).op != SC3_OP_QUIT))
#define SC3_MA_PACKET_STATUS(c, req) (((c)->fault_terminal && (req).op != SC3_OP_QUIT) ? SC3_ST_FAULT_TERMINAL : SC3_ST_NOT_READY)
#define SC3_MA_GUARD_INC(c, req) (SC3_MA_PACKET_REFUSE((c), (req)) && !((c)->fault_terminal && (req).op != SC3_OP_QUIT) ? 1u : 0u)
#define SC3_MA_FAULT_INC(c, req) (((c)->fault_terminal && (req).op != SC3_OP_QUIT) ? 1u : 0u)
#define SC3_MA_MARK_DISPATCHED(c, touched) do { if (touched) atomic_store(&(c)->ma_dispatched, 1); } while (0)
#else
#define SC3_S_PTR(c, off) ((c)->s_base + (off))
#define SC3_W_PTR64(c, d) ((uint64_t)(uintptr_t)sc3_w_ptr((c), (d)))
#define SC3_S_OK(c, Sva, p) (!((const uint8_t *)(p) < (Sva) || (const uint8_t *)(p) > (Sva) + (c)->s_size))
#define SC3_S_OFF(c, Sva, p) ((uint64_t)((const uint8_t *)(p) - (Sva)))
#define SC3_S_AT(base, c, off) ((base) + (off))
#define SC3_S_AP_BASE(c, off) ((c)->s_base)
#define SC3_S_AP_SIZE(c, off) ((c)->s_size)
#define SC3_S_FD_OFF(c, off) 0ull
#define SC3_MA_PACKET_REFUSE(c, req) ((c)->fault_terminal && (req).op != SC3_OP_QUIT)
#define SC3_MA_PACKET_STATUS(c, req) SC3_ST_FAULT_TERMINAL
#define SC3_MA_GUARD_INC(c, req) 0u
#define SC3_MA_FAULT_INC(c, req) 1u
#define SC3_MA_MARK_DISPATCHED(c, touched) do { } while (0)
#endif
#if defined(SC3_MULTI_PD_EXTVA) && defined(SC3_QWEN4_QUASAR)
#define SC3_SESSION_YIELD 1 /* full-size Quasar sessions */
#endif
#ifdef SC3_MULTI_PD_EXTVA
#define SC3_JOB_W64 uint64_t w_ddr64;
#define SC3_JOB_FUSED_W64 uint64_t fused_w_ddr64[3];
#else
#define SC3_JOB_W64
#define SC3_JOB_FUSED_W64
#endif
#ifdef SC3_MULTI_PD_EXTVA
#define SC3_W_DDR_ASSIGN(w, c, d) do { (w).ddr64 = sc3_w_ptr64((c), (d)); } while (0)
#define SC3_W_DDR_FROM_JOB(w, j) do { (w).ddr64 = (j)->w_ddr64; } while (0)
#define SC3_W_DDR_FROM_FUSED(w, j, sub) do { (w).ddr64 = (j)->fused_w_ddr64[(sub)]; } while (0)
#define SC3_JOB_W_ASSIGN(c, d) do { (c)->p3_job.w_ddr = sc3_w_ptr((c), (d)); (c)->p3_job.w_ddr64 = sc3_w_ptr64((c), (d)); } while (0)
#define SC3_JOB_FUSED_ASSIGN(c, i, d) do { (c)->p3_job.fused_w_ddr[(i)] = sc3_w_ptr((c), (d)); (c)->p3_job.fused_w_ddr64[(i)] = sc3_w_ptr64((c), (d)); } while (0)
#else
#define SC3_W_DDR_ASSIGN(w, c, d) do { (w).ddr = sc3_w_ptr((c), (d)); } while (0)
#define SC3_W_DDR_FROM_JOB(w, j) do { (w).ddr = (j)->w_ddr; } while (0)
#define SC3_W_DDR_FROM_FUSED(w, j, sub) do { (w).ddr = (j)->fused_w_ddr[(sub)]; } while (0)
#define SC3_JOB_W_ASSIGN(c, d) do { (c)->p3_job.w_ddr = sc3_w_ptr((c), (d)); } while (0)
#define SC3_JOB_FUSED_ASSIGN(c, i, d) do { (c)->p3_job.fused_w_ddr[(i)] = sc3_w_ptr((c), (d)); } while (0)
#endif
#ifdef SC3_MULTI_ARENA
#define SC3_DESC_IS_EXT(c, d) ((c)->arena_kind[(d)->arena_id] == SC3_ARENA_KIND_W_EXT)
#else
#define SC3_DESC_IS_EXT(c, d) 0
#endif
#define SC3_MODE_Q40_ACTB  734u
#define SC3_MODE_Q41_ACTB  735u
#define SC3_MODE_Q6K_ACTB  736u
#define SC3_MODE_BF16_QSA  703u /* Q4b: indexer raw BF16 weights (desc validation only) */

/* Desc record (20 B): arena_id is 0 (W) in v1; reserved so a future
 * multi-arena production form need not bump this layout. cls and
 * epilogue are DERIVED from mode at each site (never stored):
 * cls {628:1, 731:0, 670:1}; epilogue {628 in-body mode2
 * resid+asc*vacc; 731 probe post resid+asc*vacc; 670 probe post
 * asc*vacc} (S0-corrected table). */
struct sc3_desc {
    uint32_t mode;
    uint32_t R, K;
    uint32_t blob_off; /* W arena offset == manifest off_in_arena_1gib */
    uint32_t arena_id; /* 0 = W */
};

/* One KV block-table entry (pattern-cloned from shipped sc2_kv_block):
 * (layer, kv-head, block of 16 positions); bitmap bit t <=> position
 * pos_lo+t has been appended. Plane offsets are S-arena relative. */
struct sc3_kv_block {
    uint32_t layer;
    uint32_t kv_head;
    uint32_t pos_lo;
    uint32_t bitmap;
    uint32_t type_k; /* SC3_KV_BF16 */
    uint32_t type_v; /* SC3_KV_BF16 */
    uint32_t k_plane_off;
    uint32_t v_plane_off;
};

/* Per-layer stage plane sub-offsets (derived from SC3_S_STAGE_OFF +
 * layer*SC3_STAGE_LAYER_BYTES + sub; never stored one by one).
 * 131,072 B of graph stages + four reserved debug planes (S2 J3
 * gates) = 155,648 B/layer. */
enum {
    SC3_STG_XN  = 0,
    SC3_STG_XN2 = 8192,
    SC3_STG_X1  = 16384,
    SC3_STG_X2  = 24576,
    SC3_STG_Q   = 32768,
    SC3_STG_K   = 40960,
    SC3_STG_V   = 45056,
    SC3_STG_ATTN = 49152,
    SC3_STG_GATE = 57344,
    SC3_STG_UP   = 81920,
    SC3_STG_SWI  = 106496,
    SC3_STG_QPRE = 131072,
    SC3_STG_QN   = 139264,
    SC3_STG_KPRE = 147456,
    SC3_STG_KN   = 151552,
    SC3_STAGE_LAYER_BYTES = 155648
};

/* S arena layout (seq32, canonical v1; every region 128 B aligned).
 * The Python plan tool recomputes these from first principles and
 * the host/DSP both assert equality with the emitted header. */
#define SC3_S_KV_TABLE_OFF    0u
#define SC3_S_KV_TABLE_BYTES  (SC3_KV_NBLOCKS * 32u) /* 14,336 */
#define SC3_S_KV_K_OFF        (SC3_S_KV_TABLE_OFF + SC3_S_KV_TABLE_BYTES)
#define SC3_S_KV_V_OFF        (SC3_S_KV_K_OFF + SC3_KV_PLANE_BYTES)
#define SC3_S_STAGE_OFF       (SC3_S_KV_V_OFF + SC3_KV_PLANE_BYTES)
#define SC3_S_STAGE_BYTES     (SC3_N_LAYER * SC3_STAGE_LAYER_BYTES) /* 4,358,144 */
#define SC3_S_X_OFF           (SC3_S_STAGE_OFF + SC3_S_STAGE_BYTES)
#define SC3_S_STAGE_EMB_OFF   (SC3_S_X_OFF + 8192u)
#define SC3_S_XFIN_OFF        (SC3_S_STAGE_EMB_OFF + 8192u)
#define SC3_S_LOGITS_OFF      (SC3_S_XFIN_OFF + 8192u) /* 2 slots of VOCAB*4 */
#define SC3_S_LOGITS_BYTES    (2u * SC3_VOCAB * 4u) /* 1,215,488 */
#define SC3_S_ZERO_OFF        (SC3_S_LOGITS_OFF + SC3_S_LOGITS_BYTES)
#define SC3_S_TRIG_OFF        (SC3_S_ZERO_OFF + 8192u) /* SEQ_MAX*2*64*4 */
#define SC3_S_TRIG_BYTES      (SC3_SEQ_MAX * SC3_HEAD_DIM * 4u)
#define SC3_S_ROWCACHE_OFF    (SC3_S_TRIG_OFF + SC3_S_TRIG_BYTES) /* 32 slots * 8192 */
#define SC3_S_ROWCACHE_IDS_OFF (SC3_S_ROWCACHE_OFF + 262144u) /* alloc 512 */
#define SC3_S_RAW_ACT_F32_OFF (SC3_S_ROWCACHE_IDS_OFF + 512u) /* K6144 max */
#define SC3_S_RAW_ACT_OFF     (SC3_S_RAW_ACT_F32_OFF + 24576u) /* staged+stats */
#ifdef SC3_ACTB_B
#define SC3_S_RAW_ACT_BYTES   245952u /* align128(245760 + 8) for cls7 K=6144 */
#else
#define SC3_S_RAW_ACT_BYTES   221312u /* align128(221184 + 64) */
#endif
#define SC3_S_RAW_OUT_OFF     (SC3_S_RAW_ACT_OFF + SC3_S_RAW_ACT_BYTES)
#define SC3_S_RAW_OUT_BYTES   (SC3_VOCAB * 4u + 4096u) /* usable + guard */
#define SC3_S_RAW_RESID_OFF   (SC3_S_RAW_OUT_OFF + SC3_S_RAW_OUT_BYTES)
#ifdef SC3_ACTB_B
#define SC3_S_TOTAL_BYTES     (SC3_S_RAW_RESID_OFF + 8192u) /* 10,460,352 */
#else
#define SC3_S_TOTAL_BYTES     (SC3_S_RAW_RESID_OFF + 8192u) /* 10,435,712 */
#endif

#if defined(SC3_LIVE_SEQ32768)
#ifdef SC3_M6_KV_Q8
_Static_assert(SC3_KV_TOTAL_BYTES == 2113929216u, "Q8_0 KV seq32768 total");
_Static_assert(SC3_S_KV_TABLE_BYTES == 14680064u, "kv table bytes seq32768");
_Static_assert(SC3_KV_NBLOCKS == 458752u, "kv blocks seq32768");
#ifdef SC3_ACTB_B
_Static_assert(SC3_S_TOTAL_BYTES == 2152146112u, "S arena ACTB Q8_0 seq32768 total");
#endif
#else
_Static_assert(SC3_KV_TOTAL_BYTES == 3757907968u, "BF16 KV seq32768 total");
_Static_assert(SC3_S_KV_TABLE_BYTES == 14680064u, "kv table bytes seq32768");
_Static_assert(SC3_KV_NBLOCKS == 458752u, "kv blocks seq32768");
#ifdef SC3_ACTB_B
_Static_assert(SC3_S_TOTAL_BYTES == 3796313280u, "S arena ACTB BF16 seq32768 total");
#endif
#endif
#elif defined(SC3_LIVE_SEQ1024)
#ifdef SC3_M6_KV_Q8
_Static_assert(SC3_KV_TOTAL_BYTES == 66060288u, "Q8_0 KV seq1024 total");
_Static_assert(SC3_S_KV_TABLE_BYTES == 458752u, "kv table bytes seq1024");
#ifdef SC3_ACTB_B
_Static_assert(SC3_S_TOTAL_BYTES == 73802944u, "S arena ACTB Q8_0 seq1024 total");
#endif
#else
_Static_assert(SC3_KV_TOTAL_BYTES == 117440512u, "BF16 KV seq1024 total");
_Static_assert(SC3_S_KV_TABLE_BYTES == 458752u, "kv table bytes seq1024");
#ifdef SC3_ACTB_B
_Static_assert(SC3_S_TOTAL_BYTES == 125183168u, "S arena ACTB BF16 seq1024 total");
#endif
#endif
#elif defined(SC3_LIVE_SEQ512)
#ifdef SC3_M6_KV_Q8
_Static_assert(SC3_KV_TOTAL_BYTES == 33030144u, "Q8_0 KV seq512 total");
_Static_assert(SC3_S_KV_TABLE_BYTES == 229376u, "kv table bytes seq512");
#ifdef SC3_ACTB_B
_Static_assert(SC3_S_TOTAL_BYTES == 40281280u, "S arena ACTB Q8_0 seq512 total");
#endif
#else
_Static_assert(SC3_KV_TOTAL_BYTES == 58720256u, "BF16 KV seq512 total");
_Static_assert(SC3_S_KV_TABLE_BYTES == 229376u, "kv table bytes seq512");
#ifdef SC3_ACTB_B
_Static_assert(SC3_S_TOTAL_BYTES == 65971392u, "S arena ACTB seq512 total");
#endif
#endif
#else
#ifdef SC3_M6_KV_Q8
_Static_assert(SC3_KV_TOTAL_BYTES == 2064384u, "Q8_0 KV seq32 total");
#ifdef SC3_ACTB_B
_Static_assert(SC3_S_TOTAL_BYTES == 8854720u, "S arena ACTB Q8_0 seq32 total");
#endif
_Static_assert(SC3_S_KV_TABLE_BYTES == 14336u, "kv table bytes");
#else
_Static_assert(SC3_KV_TOTAL_BYTES == 3670016u, "BF16 KV seq32 total corrected");
#ifdef SC3_ACTB_B
_Static_assert(SC3_S_TOTAL_BYTES == 10460352u, "S arena ACTB total changed: update plan tool");
#else
_Static_assert(SC3_S_TOTAL_BYTES == 10435712u, "S arena total changed: update plan tool");
#endif
_Static_assert(SC3_S_KV_TABLE_BYTES == 14336u, "kv table bytes");
#endif
#endif
_Static_assert(SC3_S_STAGE_BYTES == 4358144u, "per-layer stages x28");

/* Header in W reserve (all u32; header_bytes == sizeof below). */
struct sc3_header {
    uint32_t magic;         /* SC3_MAGIC_ARENA */
    uint32_t version;       /* SC3_VERSION */
    uint32_t nth;           /* 8 */
    uint32_t w_size;        /* W arena bytes (fits u32; < 2 GiB) */
    uint32_t s_size;        /* S arena bytes */
    uint32_t header_bytes;  /* sizeof(struct sc3_header) */
    uint32_t n_layer;       /* 28 */
    uint32_t n_desc;        /* 197 */
    uint32_t d_model;       /* 2048 */
    uint32_t n_head;        /* 16 */
    uint32_t n_kv_head;     /* 8 */
    uint32_t head_dim;      /* 128 */
    uint32_t ffn_dim;       /* 6144 */
    uint32_t vocab;         /* 151936 */
    uint32_t seq_max;       /* 32 */
    uint32_t eps_bits;      /* SC3_EPS_BITS */
    uint32_t theta_bits;    /* SC3_THETA_BITS */
    uint32_t kv_blocks;     /* 448 */
    uint32_t kv_layout;     /* SC3_KV_LAYOUT_STAGED */
    uint32_t kv_type;       /* SC3_KV_BF16 */
    uint32_t cache_mode;    /* 0 none (S1); 1 prefilled ladder (S2) */
    uint32_t vtcm_need_force; /* neg hook: 0 = off */
    uint32_t vtcm_need_host;  /* host-plan advisory; DSP recomputes */
    uint32_t power_mode;      /* sc3_power.h; 0 = burst. Was reserved0 */
    struct sc3_desc desc[SC3_DESC_SLOTS];
    uint32_t attn_norm_off[SC3_N_LAYER]; /* W offsets, len 8192 each */
    uint32_t ffn_norm_off[SC3_N_LAYER];  /* W offsets, len 8192 each */
    uint32_t q_norm_off[SC3_N_LAYER];    /* W offsets, len 512 each */
    uint32_t k_norm_off[SC3_N_LAYER];    /* W offsets, len 512 each */
    uint32_t out_norm_off;               /* W offset, len 8192 */
    /* S region bases (canonical v1 equalities asserted DSP-side). */
    uint32_t kv_table_off;   /* == SC3_S_KV_TABLE_OFF */
    uint32_t kv_k_off;       /* == SC3_S_KV_K_OFF */
    uint32_t kv_v_off;       /* == SC3_S_KV_V_OFF */
    uint32_t stage_off;      /* == SC3_S_STAGE_OFF */
    uint32_t trig_off;       /* == SC3_S_TRIG_OFF */
    uint32_t x_off;          /* == SC3_S_X_OFF */
    uint32_t stage_emb_off;  /* == SC3_S_STAGE_EMB_OFF */
    uint32_t xfin_off;       /* == SC3_S_XFIN_OFF */
    uint32_t logits_off;     /* == SC3_S_LOGITS_OFF (slot = pos&1) */
    uint32_t zero_off;       /* == SC3_S_ZERO_OFF */
    uint32_t rowcache_off;   /* == SC3_S_ROWCACHE_OFF */
    uint32_t rowcache_ids_off; /* == SC3_S_ROWCACHE_IDS_OFF */
    uint32_t raw_act_f32_off;  /* == SC3_S_RAW_ACT_F32_OFF */
    uint32_t raw_act_off;      /* == SC3_S_RAW_ACT_OFF */
    uint32_t raw_out_off;      /* == SC3_S_RAW_OUT_OFF */
    uint32_t raw_resid_off;    /* == SC3_S_RAW_RESID_OFF */
    uint32_t rowcache_ids_hdr[SC3_ROWCACHE_SLOTS]; /* mirrored ids (S2) */
#ifdef SC3_MULTI_ARENA
    /* v2 tail (replaces 6 of 16 reserved words; size unchanged). */
    uint32_t ma_n_weight_arenas;
    uint32_t ma_n_arenas_total;   /* weight arenas + S entry */
    uint32_t ma_arena_table_off;  /* arena0-relative, >= sizeof header */
    uint32_t ma_total_lo;         /* total_weight_bytes (u64 split) */
    uint32_t ma_total_hi;
    uint32_t ma_flags;            /* bit0: arena table present */
    uint32_t ma_n_s_arenas;       /* Q1-4: S FD count (split-S); was reserved_ma[0] */
    uint32_t ma_pd_id;            /* Q1-4: owning PD id (witness record); was reserved_ma[1] */
    uint32_t ma_n_pds;            /* Q1-4: total PDs (witness record); was reserved_ma[2] */
    uint32_t moe_tab_off;         /* Q2-1: arena0-relative MoE table offset (128-aligned); was reserved_ma[3] */
    uint32_t moe_n_layers;        /* Q2-1: MoE layer count in table; was reserved_ma[4] */
    uint32_t gdn_tab_off;         /* Q3-1: arena0-relative GDN table offset (128-aligned) */
    uint32_t gdn_n_layers;        /* Q3-1: GDN linear-layer count in table */
    uint32_t fa_tab_off;          /* Q4a: arena0-relative FA table offset (128-aligned) */
    uint32_t fa_n_layers;         /* Q4a: FA full-attention layer count in table */
    uint32_t qsa_tab_off;         /* Q4b: arena0-relative QSA table offset (128-aligned); n == fa_n_layers */
#ifdef SC3_QWEN4_HC
    uint32_t hc_tab_off;          /* arena0-relative hyper-connection table offset (128-aligned) */
    uint32_t hc_n_sites;          /* entries: one per mix (two per layer, one for the head) */
#ifdef SC3_QWEN4_CHAIN
    uint32_t chain_tab_off;       /* arena0-relative layer table offset (128-aligned) */
    uint32_t chain_n;             /* layers in the table, in model order */
#endif
#ifdef SC3_QWEN4_QUASAR
    uint32_t head_desc;           /* output matrix: vocab x 2048 in a loader format */
    uint32_t head_site;           /* the final mix (groups == 8) */
#ifdef SC3_QWEN4_PLE
    uint32_t ple_off;             /* arena0-relative struct sc3_ple (128-aligned) */
#endif
#endif
#endif
#else
    uint32_t reserved[16];
#endif
};
#ifdef SC3_MULTI_ARENA
/* Q2-1 per-layer MoE table entry (64 B, arena0 reserve; dev-pinned
 * layout). Desc indices index hdr->desc[]; strides are per-expert
 * slice bytes (tensor-major); layout_tag 1 = tensor-major.
 * shexp_gate_arena must be 0 (gate vectors live in arena0 reserve);
 * with SC3_QWEN4_QUASAR it may also name a W-normal arena.
 * shexp_gate_vec_off is arena0-relative. */
struct sc3_moe_layer {
    uint32_t router_desc;
    uint32_t gate_desc;
    uint32_t up_desc;
    uint32_t down_desc;
    uint32_t shexp_gate_desc;
    uint32_t shexp_up_desc;
    uint32_t shexp_down_desc;
    uint32_t shexp_gate_vec_off;
    uint32_t stride_gate;
    uint32_t stride_up;
    uint32_t stride_down;
    uint32_t w_scale_bits;
    uint32_t n_experts;
    uint32_t topk;
    uint32_t layout_tag;
    uint32_t shexp_gate_arena;
};
_Static_assert(sizeof(struct sc3_moe_layer) == 64, "sc3_moe_layer must be 64 B");
/* layout_tag 1: Quasar's sizes. 2 (SC3_MOE_ANY): sizes from the matrices, see sc3_moe_any.h; the shared
 * expert's descriptors, or only its gate vector offset, may be SC3_MOE_NONE. */
#define SC3_MOE_NONE 0xFFFFFFFFu
/* Q3-1 per-layer GDN table entry (64 B, arena0 reserve).
 * Every projection stores its own hdr->desc[] index (per-layer mode,
 * supporting both 20gbfit uniform quants and Quasar mixed per-layer quants). */
struct sc3_gdn_layer {
    uint32_t qkvz_desc;       /* hdr->desc[] index (mode 650 on 20gbfit) */
    uint32_t ba_desc;         /* hdr->desc[] index (mode 510 on 20gbfit; 701 BF16 on Quasar) */
    uint32_t ssm_out_desc;    /* hdr->desc[] index (mode 736 frozen twin) */
    uint32_t conv1d_arena;    /* weight arena id */
    uint32_t conv1d_off;      /* tap-major f32[4][8192] = 131,072 B, 128-aligned */
    uint32_t dt_bias_off;     /* arena 0 pinned, f32[32] = 128 B */
    uint32_t ssm_a_off;       /* arena 0 pinned, f32[32] = 128 B (all strictly negative) */
    uint32_t ssm_norm_off;    /* arena 0 pinned, f32[128] = 512 B */
    uint32_t state_arena;     /* kind=3 SC3_ARENA_KIND_STATE_NORMAL arena id */
    uint32_t ring_off;        /* offset in state_arena, f32[3][8192] = 98,304 B, 128-aligned */
    uint32_t state_off;       /* offset in state_arena, f32[32][128][128] = 2,097,152 B, 128-aligned */
    uint32_t eps_bits;        /* IEEE-754 f32 bits of f_norm_rms_eps (must be non-zero) */
    uint32_t flags;           /* bit0: kda (refused); bit1: separate_form (refused) */
    uint32_t d_conv;          /* must be 4 */
    uint32_t s_v;             /* must be 128 */
    uint32_t reserved;        /* must be 0 */
};
_Static_assert(sizeof(struct sc3_gdn_layer) == 64, "sc3_gdn_layer must be 64 B");
/* Q4a per-layer full-attention hd=256 table entry (80 B, arena0 reserve).
 * Every projection stores its own hdr->desc[] index (per-layer mode,
 * supporting both 20gbfit Q6_K and Quasar mixed IQ4_NL/Q5_K/Q4_K/BF16/Q8_0). */
struct sc3_fa_layer {
    uint32_t wq_desc;         /* hdr->desc[] index: [8192, 2048] ([q|gate] interleaved per head) */
    uint32_t wk_desc;         /* hdr->desc[] index: [512, 2048] */
    uint32_t wv_desc;         /* hdr->desc[] index: [512, 2048] */
    uint32_t wo_desc;         /* hdr->desc[] index: [2048, 4096] */
    uint32_t q_norm_off;      /* arena 0 pinned (>=131072), f32[256] = 1024 B */
    uint32_t k_norm_off;      /* arena 0 pinned (>=131072), f32[256] = 1024 B */
    uint32_t kv_arena;        /* kind=3 SC3_ARENA_KIND_STATE_NORMAL arena id */
    uint32_t k_cache_off;     /* offset in kv_arena, blocked Q8_0 hd256 (288 B/row, 16 tok/blk) */
    uint32_t v_cache_off;     /* offset in kv_arena, blocked Q8_0 hd256 (288 B/row, 16 tok/blk) */
    uint32_t rope_arena;      /* arena id holding host-built fp64 cos/sin table */
    uint32_t rope_tab_off;    /* offset in rope_arena, f32[rope_max_pos][64] (32 cos + 32 sin) */
    uint32_t rope_max_pos;    /* max pos supported by rope table */
    uint32_t kv_seq_max;      /* max sequence length (must be multiple of 16) */
    uint32_t eps_bits;        /* IEEE-754 f32 bits of rms_eps (must be non-zero) */
    uint32_t scale_bits;      /* IEEE-754 f32 bits of kq_scale (must be non-zero; 0.0625f) */
    uint32_t head_dim;        /* must be 256 */
    uint32_t n_head;          /* must be 16 */
    uint32_t n_kv_head;       /* must be 2 (G=8) */
    uint32_t n_rot;           /* must be 64 */
    uint32_t kv_type;         /* SC3_KV_TYPES(keys, values) of sc3_kv_rows.h; 0: both in 8 bits */
};
_Static_assert(sizeof(struct sc3_fa_layer) == 80, "sc3_fa_layer must be 80 B");
/* Q4b per-layer QSA indexer table entry (64 B, arena0 reserve).
 * Cache lives in a kind=3 state arena: 128 B state header followed by
 * full raw F16 keys, compact pooled F16 keys, sequence-ordered
 * (position, physical cell) metadata pairs, FP32 score scratch and the
 * cache-ordered uint32 selection list (<= 2051 rows). */
#define SC3_QSA_HEAD_DIM      128u
#define SC3_QSA_N_HEAD        4u
#define SC3_QSA_KPOOL         4u
#define SC3_QSA_TOP_K         2048u
#define SC3_QSA_MAX_SEL       2051u
#define SC3_QSA_STATE_MAGIC   0x51534131u /* "QSA1" */
struct sc3_qsa_state {
    uint32_t magic;
    uint32_t version;
    uint32_t valid;        /* raw sequence rows */
    uint32_t pools;        /* complete 4-row pools */
    uint32_t generation;
    uint32_t sel_count;    /* <= SC3_QSA_MAX_SEL */
    uint32_t reserved[26];
};
_Static_assert(sizeof(struct sc3_qsa_state) == 128, "sc3_qsa_state must be 128 B");
struct sc3_qsa_layer {
    uint32_t iq_desc;      /* hdr->desc[] index: BF16 [512,2048], mode 703 */
    uint32_t ik_desc;      /* hdr->desc[] index: BF16 [128,2048], mode 703 */
    uint32_t q_norm_off;   /* arena 0 pinned, f32[128] = 512 B */
    uint32_t k_norm_off;   /* arena 0 pinned, f32[128] = 512 B */
    uint32_t cache_arena;  /* kind=3 state-normal arena id */
    uint32_t state_off;    /* offset of sc3_qsa_state in cache_arena (128-aligned) */
    uint32_t raw_off;      /* f16[capacity][128], 256 B/row */
    uint32_t pool_off;     /* f16[capacity/4][128], 256 B/pool */
    uint32_t meta_off;     /* u32[capacity][2]: (position, physical cell), order */
    uint32_t score_off;    /* f32[capacity/4] */
    uint32_t sel_off;      /* u32[SC3_QSA_MAX_SEL] */
    uint32_t capacity;     /* max raw rows, multiple of 4 */
    uint32_t eps_bits;     /* IEEE-754 f32 bits of rms_eps */
    uint32_t rope_arena;   /* arena id holding host-built rope table */
    uint32_t rope_tab_off; /* f32[fa_layer.rope_max_pos][64] */
    uint32_t flags;        /* must be 0 (fixed ratio=4, top_k=2048) */
};
_Static_assert(sizeof(struct sc3_qsa_layer) == 64, "sc3_qsa_layer must be 64 B");
#ifdef SC3_QWEN4_HC
/* One hyper-connection mix. down: sc3_hc_pack_down blob; up: mode-670 blob. */
struct sc3_hc_site {
    uint32_t arena;        /* W-normal arena holding all three */
    uint32_t gamma_off;    /* f32[8192] */
    uint32_t down_off;     /* groups * 256 tiles of 1152 B */
    uint32_t up_off;       /* 8192 x 256 Q6_K, 1835008 B */
    uint32_t groups;       /* 9 = down_inject (260 rows), 8 = head (256 rows, no combine) */
    uint32_t eps_bits;
    uint32_t reserved[2];  /* 0; [0] with SC3_QWEN4_QUASAR: 0 = up is Q6_K, 753 = up is a Q8_0 strip blob */
};
_Static_assert(sizeof(struct sc3_hc_site) == 32, "sc3_hc_site must be 32 B");
#define SC3_HC_UP_BYTES 1835008u
#define SC3_HC_UP8_BYTES 2228224u /* 753 */
/* S areas, clear of the GDN and FA workspaces (kv_k_off + 0..115328) */
#define SC3_HC_RES_OFF(h)   ((uint64_t)(h)->kv_k_off + 131072ull)  /* f32[4][2048], host-visible */
#define SC3_HC_INJ_OFF(h)   ((uint64_t)(h)->kv_k_off + 163840ull)  /* f32[4] scatter weights of the last mix */
#define SC3_HC_WS_OFF(h)    ((uint64_t)(h)->kv_k_off + 163968ull)  /* lo 1024, part 9216, u 32768, gated 32768 */
#define SC3_HC_WS_BYTES     75776u
/* SC3_TWO_TOK: the second token of a two-token mix, after the GDN loop's workspaces (SC3_GDN_TOK_WS_OFF):
 * f32 res[4][2048], x[2048], inj[4] (128 B), then the workspace. */
#define SC3_HC_TOK_OFF(h)   ((uint64_t)(h)->kv_k_off + 4822912ull)
#define SC3_HC_TOK_X        32768u
#define SC3_HC_TOK_INJ      40960u
#define SC3_HC_TOK_WS       41088u
#define SC3_HC_TOK_BYTES    (SC3_HC_TOK_WS + SC3_HC_WS_BYTES)
/* f32[vocab rounded up to 32]: the second token's scores of a two-token output layer */
#define SC3_HEAD_TOK_OFF(h) (SC3_HC_TOK_OFF(h) + SC3_HC_TOK_BYTES)
#ifdef SC3_QWEN4_PLE
/* Engram step: rows of the table, gathered by the host (sc3_ple_host.h), change the residual before one layer. */
struct sc3_ple {
    uint32_t key_desc;       /* 8192 x 2048 */
    uint32_t value_desc;     /* 2048 x 2048 */
    uint32_t arena;          /* W-normal arena of the next four */
    uint32_t norm_key_off, norm_query_off, norm_conv_off; /* f32[8192] */
    uint32_t conv_off;       /* f32[4][8192], oldest tap first */
    uint32_t state_arena;    /* STATE arena */
    uint32_t state_off;      /* u32 tokens so far, then at +128 f32[9][8192] */
    uint32_t eps_bits;
    uint32_t reserved[6];    /* 0 */
};
_Static_assert(sizeof(struct sc3_ple) == 64, "sc3_ple must be 64 B");
#define SC3_PLE_STATE_BYTES 295040u
#define SC3_PLE_IN_OFF(h) ((uint64_t)(h)->kv_k_off + 241152ull) /* f32[2048] from the host, before every request that runs the step */
#define SC3_PLE_IN2_OFF(h) (SC3_PLE_IN_OFF(h) + 8192ull) /* SC3_TWO_TOK: the second token's, for SC3_OP_QWEN4_PLE with mode = 2 (its residual at SC3_HC_TOK_OFF) */
#endif
/* One whole layer: mix, attention, combine, mix, MoE, combine. */
#define SC3_CHAIN_GDN 0u
#define SC3_CHAIN_FA  1u
#define SC3_CHAIN_F_PLE 2u /* GDN layer: run the engram step before the layer (needs SC3_QWEN4_PLE) */
#define SC3_CHAIN_F_INDEXER 1u /* FA layer: run the indexer step first */
#define SC3_CHAIN_MAX    40u
#define SC3_CHAIN_COUNT_MASK 0xFFu
#define SC3_CHAIN_HEAD   0x100u /* in the request's flags: run the output layer after the last layer */
/* f32[vocab], the second logits slot: the first is the MoE router's scratch */
#define SC3_HEAD_LOGITS_OFF(h) ((uint64_t)(h)->logits_off + (uint64_t)(h)->vocab * 4ull)
#define SC3_CHAIN_STAGES 8u
struct sc3_chain_layer {
    uint32_t kind;         /* SC3_CHAIN_GDN or SC3_CHAIN_FA */
    uint32_t attn;         /* GDN table index, or FA and indexer table index */
    uint32_t moe;          /* MoE table index */
    uint32_t hc_attn, hc_ffn; /* sc3_hc_site indices */
    uint32_t flags;        /* SC3_CHAIN_F_* */
    uint32_t reserved[2];  /* 0 */
};
_Static_assert(sizeof(struct sc3_chain_layer) == 32, "sc3_chain_layer must be 32 B");
/* u32 [layer of the call][8]: qtimer ticks of mix, indexer or engram step, attention, combine, mix, MoE, combine, output layer (last layer only) */
#define SC3_CHAIN_TICKS_OFF(h) ((uint64_t)(h)->kv_k_off + 239744ull)
/* SC3_QK_PROF: u32 [SC3_PF_SLOTS][SC3_PF_F] in the tick rows of layers 20 to 39, summed over the call's layers:
 * qtimer ticks; of the 7 workers: cycles in jobs, of those waiting for transfers; bytes queued by all eight threads; the main thread's cycles waiting for transfers; cycles with an empty queue, all eight */
enum { SC3_PF_MIX, SC3_PF_ENGRAM, SC3_PF_GDN, SC3_PF_INDEXER, SC3_PF_FA, SC3_PF_COMBINE, SC3_PF_ROUTER, SC3_PF_SHARED, SC3_PF_EXPERT_GU, SC3_PF_SWIGLU, SC3_PF_DOWN, SC3_PF_MOE_REST, SC3_PF_HEAD,
       SC3_PF_MOEO, /* the steps of the one-phase MoE block (SC3_MOEO_*), and then the parts of the early attention, summed over the eight threads, in units of 64 cycles: work,
                     * of that waiting for transfers, waiting for the other threads, of the work in weight kernels; thread 7's work; 0 */
       SC3_PF_FAE = SC3_PF_MOEO + 6,
       SC3_PF_QSA = SC3_PF_FAE + 6, /* the main thread's time in the indexer's six steps, in units of 64 cycles: start; query and key; norms, this token's rows; scores; choice; list */
       SC3_PF_SLOTS };
#define SC3_PF_F 6u
#define SC3_PF_LAYERS 20u
#define SC3_PF_OFF(h) (SC3_CHAIN_TICKS_OFF(h) + SC3_PF_LAYERS * SC3_CHAIN_STAGES * 4ull)
#endif
/* Q1-3 probe-S stage-48 helper (defined in sc3session_impl.c, MA only):
 * when hdr carries SC3_MA_FLAG_PROBE_S, rewrites the stage-48 regs[]
 * canon/bytes entries to the probe-S formula layout and *total_out to
 * the probe-S s_total; otherwise a no-op. */
void sc3_probe_s_fill_regs(const struct sc3_header *hdr, void *regs, uint32_t *total_out);
#endif
_Static_assert(sizeof(struct sc3_arena) == 24, "sc3_arena must be 24 B");
_Static_assert(sizeof(struct sc3_desc) == 20, "sc3_desc must be 20 B");
_Static_assert(sizeof(struct sc3_kv_block) == 32, "sc3_kv_block must be 32 B");
_Static_assert(sizeof(struct sc3_header) <= 131072u, "header must fit W reserve");

/* dspqueue packet protocol (message-only; no attached buffers). */
#define SC3_OP_SUBMIT_TOKEN  1u
#define SC3_OP_SESSION_GEMV  2u /* token=desc_idx; mode/R/K cross-checked */
#define SC3_OP_FAULT_INJECT  3u
#define SC3_OP_QUIT          4u
#define SC3_OP_PREFILL_BATCH 5u /* pos=pos0; token=M (1..64); flags=SC3_FLAG_LIVE_EMB */
#define SC3_OP_QWEN4_MOE 6u /* Q2-1: token=MoE layer idx; pos/flags unused (0) */
#define SC3_OP_QWEN4_MOE_TOKENLOOP 7u /* Q2-3: token=layer; pos=M (1..256); flags=pos0; with SC3_TWO_TOK mode = tokens per pass (0, 1 or 2) */
#define SC3_OP_QWEN4_GDN_DECODE    8u /* Q3-1: token=gdn_layer_idx; pos=0; flags=0(block)|1(unit) */
#define SC3_OP_QWEN4_GDN_TOKENLOOP 9u /* Q3-3: token=gdn_layer_idx; pos=M(1..256); flags=pos0 */
#define SC3_OP_QWEN4_FA_DECODE     10u /* Q4a: token=fa_layer_idx; pos=pos; flags=0(block)|1(mrope-unit) */
#define SC3_OP_QWEN4_QSA_DECODE    11u /* Q4b: token=fa/qsa layer idx; pos; flags=0(append)|1(regroup suffix) */
#define SC3_OP_QWEN4_HC            13u /* token=site; flags=0 mix (res -> raw_act_f32, inj) | 1 combine (res += inj * raw_out); pos=0; with SC3_TWO_TOK mode = 2 mixes two tokens (SC3_HC_TOK_OFF) */
#define SC3_OP_QWEN4_CHAIN         14u /* token=first layer, flags=count, pos; res -> res. On GEMV_BAD: aux=code, argmax=layer; earlier layers have advanced.
    * With SC3_TWO_TOK mode = 2 takes the tokens at pos and pos + 1 (R = 0): second residual at SC3_HC_TOK_OFF, table rows at SC3_PLE_IN2_OFF, with SC3_CHAIN_HEAD
    * scores at SC3_HEAD_TOK_OFF and top token in aux. Caches are updated in place. */
#define SC3_OP_QWEN4_HEAD          15u /* token=flags=pos=0; res -> f32 scores at rsp.logits_off, rsp.argmax = first highest token; with SC3_TWO_TOK mode = 2 does two tokens (second residual at SC3_HC_TOK_OFF, scores at SC3_HEAD_TOK_OFF, top in rsp.aux) */
#define SC3_OP_QWEN4_PLE           16u /* token=flags=pos=0; SC3_PLE_IN_OFF, res -> res; advances its history */
#define SC3_OP_QWEN4_MOE_BATCH     17u /* SC3_PP_BATCH: token=MoE layer, pos=M (1..R), R=tokens the area after the session has room for (SC3_PP_*), flags=0 */
#define SC3_OP_QWEN4_GDN_BATCH     18u /* SC3_PP_BATCH: the same for a GDN layer; its history and state are updated. After a refusal (aux 55, 56) they are unchanged */
#define SC3_OP_QWEN4_CHAIN_BATCH   19u /* SC3_PP_BATCH: whole layers for mode=M tokens (even, 2..R) at pos, pos + 1, ...: token=first layer, flags=count, R=tokens the area has room for; residuals and engram rows at SC3_PP_RES_OFF and SC3_PP_ENG_OFF, residuals back in place. No output layer. Errors as in SC3_OP_QWEN4_CHAIN */
/* with SC3_PP_SMALL a flag in mode: the batch is a draft, 2 to 8 tokens, also an odd number. The position of the next CHAIN or CHAIN_BATCH, inside or right behind it, tells how many are kept */
#define SC3_PP_DRAFT               0x10000u
#define SC3_PP_IS_DRAFT(req)       ((req)->mode >> 16 & 1u)
/* and, in the session with the output layer, up to its last layer: the scores of all tokens of the draft, fp16[M][vocab] at rsp.logits_off. The area needs room for them (R of 112 and more) */
#define SC3_PP_SCORES              0x20000u
#define SC3_PP_HAS_SCORES(req)     ((req)->mode >> 17 & 1u)
/* tests: parts of sc3_pp_small.h from 256 on that are off for this batch */
#define SC3_PP_FEW_MORE(off)       (((off) >> 8 & 0xFFu) << 18)
/* parts of sc3_pp_small.h from 0x1000000 on that this batch asks for; an engine that does not know them refuses the batch */
#define SC3_PP_ASK(bits)           (((bits) >> 24 & 0x3Fu) << 26)
/* R of SC3_OP_QWEN4_CHAIN for single tokens, beside the bits of SC3_QK_P_ALL: code asked for ahead (sc3_one.inc), off unless asked for. What was asked for comes back in rsp.reserved[3]: SC3_ONE_DID | pieces by
 * the main thread | by the threads << 8 | kernels << 16; 0 from an engine without it. A pair with this bit is refused. */
#define SC3_ONE_CODE 32768u
#define SC3_ONE_EVEN 65536u /* the experts' slots begin at 16 KB each (sc3_moeo_even), off unless asked for */
/* Early requests to the next session, for sessions that share their work area and take turns with the fast memory (SC3_MA_FLAG_YIELD); from the 8 Elite session's e3eb6caa. Bits of K of SC3_OP_QWEN4_CHAIN for one
 * token and of SC3_OP_QWEN4_CHAIN_BATCH for a draft. PASS: a session that is done leaves its tag + 1 at SC3_EARLY_OFF before it gives the fast memory away. WAITS: the request may come while the session before is
 * still at work: it waits for the fast memory inside the NPU and goes on only if its own tag lies there; else SC3_ST_NOT_READY, nothing changed, ask again when the other one has answered.
 * Tag: for one token the bits SC3_EARLY_TAG of K, token count << 4 | session. A draft's K has only six bits left (count << 2 | session); its position is the rest. rsp.reserved[4] = SC3_EARLY_DID says that the
 * engine knows all this: never send either bit with a draft, or WAITS at all, to one that has not said so */
#define SC3_EARLY_WAITS 0x80000000u
#define SC3_EARLY_PASS  0x40000000u
#define SC3_EARLY_TAG   0x3FFFFFFFu
#define SC3_EARLY_SMALL 0x3F000000u
#define SC3_EARLY_DID   0x4541524Cu
#define SC3_EARLY_OFF(h) (SC3_HC_INJ_OFF(h) + 64ull) /* u32; the rest of a line of which 16 bytes are used */
#define SC3_EARLY_OF(batch, K, pos) ((batch) ? 0x80000000u | ((pos) & 0x1FFFFFFu) << 6 | ((K) >> 24 & 63u) : (K) & SC3_EARLY_TAG)
/* resid_scale_bits of SC3_OP_QWEN4_CHAIN for one token, engines with SC3_TWINS or SC3_CHAIN_PAIR: not 0: the engram rows (SC3_PLE_IN_OFF) are still on their way from the storage. The step before layer 1 waits until the host has left this
 * number at SC3_ROWS_OFF, a line that only the host writes, behind the rows; with SC3_ROWS_BAD they could not be read. rsp.reserved[5] = SC3_ROWS_DID says that the engine knows this: never send it to one that has not.
 * The same for a draft (SC3_OP_QWEN4_CHAIN_BATCH): the rows of all its tokens (SC3_PP_ENG_OFF). An engine that knows it says so in the answer to every batch; one that says it only for single tokens does not wait here */
#define SC3_ROWS_BAD 0x80000000u
#define SC3_ROWS_DID 0x53574F52u
#define SC3_ROWS_OFF(h) (SC3_PLE_IN2_OFF(h) + 8192ull) /* u32; free up to SC3_GDN_TL_ACT_OFF */
#define SC3_ONE_DID  0x1000000u
#define SC3_PP_K_FEW 0xFF0000u /* and SC3_FEW_UNIT_ONCE, SC3_FEW_QUICK, SC3_FEW_STEPS, SC3_FEW_CODE, SC3_FEW_AHEAD, SC3_FEW_GDN_CODE, SC3_FEW_TIGHT, SC3_FEW_TOPS for a draft (sc3_pp_small.h); the other bits from 16 on are refused */
#define SC3_PP_K_FEW_ON 0xBF0000u /* those that the programs ask for by themselves */
#define SC3_OP_QWEN4_DRAFT         21u /* SC3_DFLASH2: token = M + 256 n: the n tokens before pos become the drafter's context (their inner values are at SC3_DF2_TAP_OFF), then it proposes M - 1 tokens
    * behind the known one at pos; M = 0: only context; n + M <= 16. flags = the weight area that holds the file of cli/quasar/df2_pack.c from its beginning. On GEMV_BAD: aux = code */
#define SC3_OP_QWEN4_TWO_STAGE     22u /* SC3_TWO_STAGE: the output layer in two stages from now on. token = candidates, 32 to 512 in steps of 32, 0: off, and above them (<< 16) the place up to which the best scores have to be certain, 0: 20, at most 256; flags = the weight area that holds the file of hexed brew --two-stage from
    * its beginning, whose first 128 bytes are at SC3_HEAD_LOGITS_OFF, too; pos = bits of a float: how many error sizes the score at that place has to be above what was left out (sc3_twostage.h). A CHAIN with
    * output layer or a CHAIN_BATCH with SC3_PP_SCORES then answers with rsp.reserved0 = rows, and at rsp.logits_off a struct sc3_ts_out each; reserved0 = 0: scores of all tokens, as ever */
#define SC3_OP_POWER               20u /* token = a level of sc3_power.h: the session asks the DSP for that one from now on, e.g. once the model is loaded. aux: a bit per request the DSP refused */
#define SC3_OP_QWEN4_STATE_SYNC    12u /* lean-cache builds: full D-cache flush before the host touches state arenas. aux SC3_SYNC_SETTLED: postponed updates of the GDN states are written out, too */
#define SC3_SYNC_SETTLED           0x534E5953u
#define SC3_SYNC_AT                1u  /* token of a STATE_SYNC: pos says how many tokens the state holds, so that rejected ones of the last draft go before it is written out */
#define SC3_FA_KV_ROW_BYTES        288u /* engine-blocked Q8_0 hd256: 256 int8 + 8 fp32 scales */
#define SC3_FA_KV_BLOCK_TOKS       16u
#define SC3_FA_KV_BLOCK_BYTES      (SC3_FA_KV_BLOCK_TOKS * SC3_FA_KV_ROW_BYTES)
#define SC3_FA_WS_PREGATE_OFF      55296u /* offset from kv_k_off: f32[4096] pre-gate attn output */
#define SC3_FA_WS_GATED_OFF        71680u /* offset from kv_k_off: f32[4096] post-gate output */
#define SC3_GDN_TL_MAX_M           256u
#define SC3_GDN_TL_ACT_OFF(h)      ((uint64_t)(h)->kv_k_off + 262144ull)
#define SC3_GDN_TL_OUT_OFF(h)      ((uint64_t)(h)->kv_k_off + 262144ull + 2097152ull)
/* Several tokens per pass (SC3_TWO_TOK). sc3_gdn_layer.reserved = bytes from one state slot to the next (0: only one slot),
 * flags bits 8-11 = slots besides the first; each slot has the history at ring_off and the state at state_off.
 * SC3_OP_QWEN4_GDN_TOKENLOOP: mode = tokens per pass (0, 1: one at a time), R = 1 keeps a copy after every token of a pass.
 * The loop starts from slot 0. With copies, a pass of n tokens ends n-1 slots further on, going round. */
#define SC3_GDN_SPARE(gl)          (((gl)->flags >> 8) & 15u)
#define SC3_GDN_TOK_WS_OFF(h, i)   ((uint64_t)(h)->kv_k_off + ((i) ? 4476928ull + ((uint64_t)(i) - 1ull) * 115328ull : 0ull)) /* token i's workspace; ends before x_off */
/* SC3_OP_QWEN4_FA_DECODE and SC3_OP_QWEN4_QSA_DECODE with mode = 2 take the tokens at pos and pos + 1 (index both first, then attend). Second token:
 * input at SC3_HC_TOK_OFF + SC3_HC_TOK_X, workspace laid out as the first one's, then its output and normalized indexer queries. */
#define SC3_FA_TOK_WS_OFF(h)       SC3_GDN_TOK_WS_OFF(h, 1)
#define SC3_FA_TOK_Y_OFF(h)        (SC3_FA_TOK_WS_OFF(h) + 88064ull)
#define SC3_FA_TOK_QN_OFF(h)       (SC3_FA_TOK_WS_OFF(h) + 96256ull)
/* A two-token SC3_OP_QWEN4_CHAIN: the second token's block output f32[2048] and router scores f32[256], in the workspace of a third token */
#define SC3_CHAIN_TOK_Y_OFF(h)      SC3_GDN_TOK_WS_OFF(h, 2)
#define SC3_CHAIN_TOK_ROUTER_OFF(h) (SC3_CHAIN_TOK_Y_OFF(h) + 8192ull)
#define SC3_CHAIN_TOK_BYTES         9216u

#define SC3_MOE_TL_MAX_M        256u
#define SC3_MOE_TL_ACT_OFF(h)    ((uint64_t)(h)->kv_k_off + 0ull)
#define SC3_MOE_TL_OUT_OFF(h)    ((uint64_t)(h)->kv_k_off + 2097152ull)
#define SC3_MOE_TL_IDS_OFF(h)    ((uint64_t)(h)->kv_k_off + 4194304ull)
#define SC3_MOE_TL_WGT_OFF(h)    ((uint64_t)(h)->kv_k_off + 4202496ull)
#define SC3_MOE_TL_LOGITS_OFF(h) ((uint64_t)(h)->kv_k_off + 4210688ull)
#define SC3_MOE_TL_RTICKS_OFF(h) ((uint64_t)(h)->kv_k_off + 4472832ull)
#define SC3_MOE_TL_TICKS_OFF(h)  ((uint64_t)(h)->kv_k_off + 4474880ull)
#define SC3_MOE_TL_BYTES         4476928u
/* SC3_PP_BATCH: an area for batches of up to cap prompt tokens after the end of the session: input fp16[cap][2048], output the same, chosen experts u32[cap][8],
 * their weights f32[cap][8], times u64[256] (ticks of the block, passes or 0, then [thread][12]: SC3_PPM_T_* of the MoE block; of a GDN layer the work in its 6 phases, then the waiting in them), work space. The host adds SC3_PP_BYTES(cap) to the session's size. */
#define SC3_PP_MAX_M              16384u /* the steps' own limits, too: SC3_PPM_MAX_M, SC3_PPX_MAX_M and in the resets of sc3_pp_{hc,fa,gdn,gdn_layer}.c */
#define SC3_PP_AL(n)              (((uint64_t)(n) + 4095ull) & ~4095ull)
#define SC3_PP_X_OFF(h)           SC3_PP_AL((uint64_t)(h)->raw_resid_off + 8192ull)
/* Two ways to a smaller area, flags of the session that the host sets and both sides go by; the results are the same bytes.
 * SC3_MA_FLAG_PP_LEAN: what is never needed at the same time shares its place, 8,192 bytes a token less. A step has read all its inputs before it stores the first result, so Y is X (up to SC3_PP_LEAN_APART tokens,
 * drafts, keep a place of their own behind X, for steps that work otherwise); the shared expert's results, the last ones, go where the inputs were; a GDN layer's outputs replace the gates they are made with;
 * normalized queries replace the queries. That leaves 32,768 bytes a token of work space, which the experts need.
 * SC3_MA_FLAG_PP_BF16: the engram rows lie there as BF16, as in the table: 4,096 bytes a token less. */
#define SC3_MA_FLAG_PP_LEAN 65536u  /* bit16 */
#define SC3_MA_FLAG_PP_BF16 131072u /* bit17 */
/* Bits 19 and 20, with SC3_MA_FLAG_PP_LEAN: more work space for the choice of rows by levels (SC3_PP_LEVELS), whose notes about a token grow with the text. The space of a lean area does for 8 portions of
 * 24,576 tokens; e = 1, 2, 3 brings 2, 5 and 8 KB a token of a batch more, for 9, 10 and 11 of them, 262,144 tokens. The host sets it by the context length. Without it such texts still work: smaller
 * batches, which leave more room for a token, go by levels all the same, the others by the way before it */
#define SC3_MA_FLAG_PP_LV    1572864u
#define SC3_PP_LV_OF(ctx)         ((ctx) <= 196608u ? 0u : (ctx) <= 221184u ? 1u << 19 : (ctx) <= 245760u ? 2u << 19 : 3u << 19)
#define SC3_PP_LV_B(flags)        ((flags) & SC3_MA_FLAG_PP_LV ? ((flags) >> 19 & 3u) * 3072ull - 1024ull : 0ull)
#define SC3_PP_LEAN_APART         8u
#define SC3_PP_IS_LEAN(h)         (((h)->ma_flags & SC3_MA_FLAG_PP_LEAN) != 0u)
#define SC3_PP_ENG_B(flags)       ((flags) & SC3_MA_FLAG_PP_BF16 ? 4096ull : 8192ull) /* a token's engram row */
#define SC3_PP_Y_OFF(h, cap, M)   (SC3_PP_X_OFF(h) + (!SC3_PP_IS_LEAN(h) ? (uint64_t)(cap) * 4096ull : (M) <= SC3_PP_LEAN_APART && (cap) >= 2u * SC3_PP_LEAN_APART ? SC3_PP_LEAN_APART * 4096ull : 0ull)) /* for a batch of M */
#define SC3_PP_IDS_OFF(h, cap)    (SC3_PP_X_OFF(h) + (uint64_t)(cap) * (SC3_PP_IS_LEAN(h) ? 4096ull : 8192ull))
#define SC3_PP_WGT_OFF(h, cap)    (SC3_PP_IDS_OFF(h, cap) + SC3_PP_AL((cap) * 32ull))
#define SC3_PP_TICKS_OFF(h, cap)  (SC3_PP_WGT_OFF(h, cap) + SC3_PP_AL((cap) * 32ull))
#define SC3_PP_USE_OFF(h, cap)    (SC3_PP_TICKS_OFF(h, cap) + 2048ull) /* SC3_OP_QWEN4_CHAIN_BATCH: u64[7][4] by stage (as SC3_CHAIN_TICKS_OFF, attention at 3): ticks, HMX at work, seven vector threads at work, steps */
/* with SC3_PP_SMALL, u32[4], what the engine did with K of a draft's request, for tests: the bits of SC3_PP_K_FEW it went by, and which from 0x1000000 on it knows (SC3_FEW_ASKS), so that a program asks for them only then; how often it took the matrix unit, from bit 16 on the experts' steps that shared the inputs of format 740; steps set up the short way, from bit 8 on GDN layers that used kept largest weights, from bit 16 on mixes that found units on their way, from bit 24 on GDN layers whose code was asked for ahead; SC3_PP_DID */
#define SC3_PP_DID                0x44494421u
#define SC3_PP_DID_OFF(h, cap)    (SC3_PP_USE_OFF(h, cap) + 1088ull)
/* with SC3_PP_PROF, u64[SC3_PP_EDGE_K][SC3_PP_EDGE_N], ticks of a request summed by job: experts of a few tokens, GDN, mix, attention, a matrix (output layer, engram step), indexer, others. 0 how many; 1 since
 * the hand-over before had ended (one thread alone); 2 from the hand-over to a worker's start, summed over seven, 3 the latest of them; 4 taking the main thread's vector unit; 5, 6 taking and giving back the
 * matrix unit; 7 from a thread's end to the last one's, summed over eight; 8 the whole; 9 from the last thread's end to the return */
#define SC3_PP_EDGE_K 7u
#define SC3_PP_EDGE_N 12u
#define SC3_PP_EDGE_OFF(h, cap)   (SC3_PP_USE_OFF(h, cap) + 1152ull)
/* behind them u32[SC3_PP_EDGE_K][SC3_PP_ALONE_N]: column 1 in parts: 0 the end of the step before, 1 between the two, 2 clearing, 3 setting up, 4 the reset, 5 the cache and what has no mark */
#define SC3_PP_ALONE_N 6u
/* and behind those u32[3]: the stack of the thread that runs the requests, which the queue's library makes: its size as QuRT gives it (0: unknown), bytes left below the frame of the request, 1 */
#define SC3_PP_STACK_OFF(h, cap)  (SC3_PP_ALONE_OFF(h, cap) + SC3_PP_EDGE_K * SC3_PP_ALONE_N * 4ull)
#define SC3_PP_ALONE_OFF(h, cap)  (SC3_PP_EDGE_OFF(h, cap) + SC3_PP_EDGE_K * SC3_PP_EDGE_N * 8ull)
#define SC3_PP_WORK_OFF(h, cap)   (SC3_PP_TICKS_OFF(h, cap) + 4096ull)
#define SC3_PP_BARE(cap, flags)   ((uint64_t)(cap) * ((flags) & SC3_MA_FLAG_PP_LEAN ? 36864ull + SC3_PP_LV_B(flags) : 45056ull) + 2ull * SC3_PP_AL((cap) * 32ull) + 3ull * SC3_PP_AL((cap) * 36ull) + 290816ull)
#ifdef SC3_PP_PROF /* behind it the pools each token of the batch chose, u16[SC3_PP_PICKS_N][cap][512] by attention layer of the session: the expert step overwrites the lists themselves. For calculations about attention */
#define SC3_PP_PICKS_N            8u
#define SC3_PP_PICKS_OFF(h, cap)  (SC3_PP_X_OFF(h) + SC3_PP_BARE(cap, (h)->ma_flags))
#define SC3_PP_BYTES(cap, flags)  (SC3_PP_BARE(cap, flags) + SC3_PP_AL((uint64_t)(cap) * SC3_PP_PICKS_N * 1024ull))
#else
#define SC3_PP_BYTES(cap, flags)  SC3_PP_BARE(cap, flags)
#endif
/* for whole layers, after that area: residuals f32[cap][4][2048], engram rows f32[cap][2048], scatter weights f32[cap][32] */
#define SC3_PP_RES_OFF(h, cap)    (SC3_PP_X_OFF(h) + SC3_PP_BYTES(cap, (h)->ma_flags))
#define SC3_PP_ENG_OFF(h, cap)    (SC3_PP_RES_OFF(h, cap) + (uint64_t)(cap) * 32768ull)
#define SC3_PP_INJ_OFF(h, cap)    (SC3_PP_ENG_OFF(h, cap) + (uint64_t)(cap) * SC3_PP_ENG_B((h)->ma_flags))
#define SC3_PP_CHAIN_BYTES(cap, flags) ((uint64_t)(cap) * (32768ull + SC3_PP_ENG_B(flags)) + SC3_PP_AL((uint64_t)(cap) * 128ull))
/* 1 if a session of z bytes, base without the area, has the area for some cap, with or without the part for whole layers */
static inline int sc3_pp_size_ok(uint64_t z, uint64_t base, uint32_t flags) {
    const uint64_t a = SC3_PP_AL(base);
    for (uint64_t c = 1u; c <= SC3_PP_MAX_M; c++) if (a + SC3_PP_BYTES(c, flags) == z || a + SC3_PP_BYTES(c, flags) + SC3_PP_CHAIN_BYTES(c, flags) == z) return 1;
    return 0;
}

/* Bits of K in a CHAIN_BATCH; also in builds without a drafter (v79), whose engine and host know them, too */
#define SC3_PP_NO_TAP 1u /* SC3_DFLASH2, in K of a CHAIN_BATCH: do not keep the inner values of this batch, 2,048 tokens or more of the prompt still follow it. A library that does not know it keeps them */
#define SC3_PP_NO_RESULT 2u /* in K of a CHAIN_BATCH: nobody asks what comes out of the request's last layer. Of it only what later tokens need is made: keys and values, the indexer's keys, or a GDN state. The residuals then hold nothing of use. A library that does not know it makes everything */
#define SC3_PP_HELP      4u /* the same place: the thread that drives the matrix unit takes vector work of attention while it would only wait. The same results */
#define SC3_PP_LEVELS   16u /* the same place: for prompts between 24,576 and 262,144 tokens the choice of rows sorts HMX's scores into 15 levels around the 512th best and takes the first of those in its own level: a few pools with nearly the same score change places */
#define SC3_PP_DEEP     64u /* the same place: the experts' results leave VTCM through 7 slots a thread instead of 2, see SC3_PPM_DEEP; same bytes */
#define SC3_PP_QUICK    32u /* the same place: the choice of rows goes by the scores from HMX alone (off by at most 0.016). Without it those near a token's 512th best are scored again as the one-token step does, from memory */
#define SC3_PP_PICK_INT 128u /* the same place, with SC3_PP_LEVELS and SC3_PP_QUICK: the scores for the choice of rows are products of whole numbers, the pooled keys in 8 bits as the one-token step has them. Rounding differs, so pools with nearly the same score change places */
#define SC3_PP_ADD_DMA 256u /* the same place: a block's results that no mix takes up (before the engram step, after the last layer) are added to residuals that come and go by DMA. The same bytes */
#define SC3_PP_ENG_FAST 512u /* the same place, not for a draft: the engram step's vector loops in the DSP's own number format. Other last digits */
#define SC3_PP_SOFT_TWO 2048u /* the same place: the softmax of attention over lists in whole numbers takes two pairs of tokens at a time, the maximum of the second in the loop that makes the weights of the first. The same bytes */
#define SC3_PP_KV_TABLE 1024u /* the same place, with SC3_PP_DIRECT: where the values, or keys and values, have 4 bits, attention over lists looks the finished bytes up in tables. The same bytes */
#define SC3_PP_DIRECT    8u /* the same place: attention over lists with whole numbers takes rows in 5 and 4 bits apart while it arranges them, not before. The same results */
#ifdef SC3_DFLASH2
/* The drafter's memory (sc3_dflash2.h), the last bytes of a session with SC3_MA_FLAG_DF2, page-aligned: what it reads from the target, fp16[2048][5][2048], the row of position p
 * at p % 2048 (sc3_dflash2_tap.inc writes it for every token the session reads); its keys and values; inputs and results of a drafting request. */
#define SC3_DF2_TAP_ROW     20480ull
#define SC3_DF2_TAP_BYTES   (2048ull * SC3_DF2_TAP_ROW)
#define SC3_DF2_KV_BYTES    10485760ull
#define SC3_DF2_IO_BYTES    45056ull
#define SC3_DF2_AREA        (SC3_DF2_TAP_BYTES + SC3_DF2_KV_BYTES + SC3_DF2_IO_BYTES)
#define SC3_DF2_TAP_OFF(h)  ((uint64_t)(h)->s_size - SC3_DF2_AREA)
#define SC3_DF2_KV_OFF(h)   (SC3_DF2_TAP_OFF(h) + SC3_DF2_TAP_BYTES)
#define SC3_DF2_IO_OFF(h)   (SC3_DF2_KV_OFF(h) + SC3_DF2_KV_BYTES)
/* a drafting request's places from there on: the first page of the weight file; f32[2][2048], embeddings of the known token and of the mask (248,077); f32[n + M][2][64], cos and sin of
 * position pos - n + i times (float)10^(-7 j / 64); results: u32[M][16] and f32[M][16], tokens and scores, falling; f32[M][256] of the selector. Row 0 of the results is not written */
#define SC3_DF2_IO_EMB      4096u
#define SC3_DF2_IO_CS       20480u
#define SC3_DF2_IO_IDS      28672u
#define SC3_DF2_IO_SCORE    29184u
#define SC3_DF2_IO_GATE     29696u
/* in a chain layer's flags (GDN layers only): the input of its attention step is the drafter's value k, 0 to 4 */
#define SC3_CHAIN_F_TAP(k)  (((uint32_t)(k) + 1u) << 4)
#define SC3_CHAIN_TAP(f)    ((f) >> 4 & 7u) /* 0 or k + 1 */
#define SC3_CHAIN_REST(f)   ((f) & ~0x70u)
#ifdef SC3_DF2_OWN
/* The drafter's memory in an area of its own instead, so that the sessions can share the rest: the last weight area, ordinary memory. SC3_DF2_*_OFF then only count within it. */
#define SC3_MA_FLAG_DF2_OWN 32768u /* bit15; only together with SC3_MA_FLAG_DF2 */
#define SC3_DF2_OWN_BLK     | SC3_MA_FLAG_DF2_OWN
#define SC3_DF2_TAIL(flags) (((flags) & (SC3_MA_FLAG_DF2 | SC3_MA_FLAG_DF2_OWN)) == SC3_MA_FLAG_DF2)
#define SC3_DF2_PTR(c, off) (((c)->hdr->ma_flags & SC3_MA_FLAG_DF2_OWN) ? (c)->arena_base[(c)->n_w_arenas - 1u] + (size_t)((uint64_t)(off) - SC3_DF2_TAP_OFF((c)->hdr)) : SC3_S_PTR(c, off))
#define SC3_DF2_OWN_BAD(c)  (((c)->hdr->ma_flags & SC3_MA_FLAG_DF2_OWN) && (!((c)->hdr->ma_flags & SC3_MA_FLAG_DF2) || (c)->n_w_arenas < 2u || (c)->arena_kind[(c)->n_w_arenas - 1u] != SC3_ARENA_KIND_W_NORMAL || (c)->arena_size[(c)->n_w_arenas - 1u] < SC3_DF2_AREA || (c)->hdr->s_size < SC3_DF2_AREA))
#else
#define SC3_DF2_OWN_BLK
#define SC3_DF2_TAIL(flags) ((flags) & SC3_MA_FLAG_DF2)
#define SC3_DF2_PTR(c, off) SC3_S_PTR(c, off)
#define SC3_DF2_OWN_BAD(c)  0
#endif
#define SC3_S_END(c)        ((c)->s_size - (SC3_DF2_TAIL((c)->hdr->ma_flags) ? SC3_DF2_AREA : 0ull)) /* where the rest of the session ends */
#define SC3_CHAIN_TAP_OK(f, m) (SC3_CHAIN_TAP(f) <= 5u && (!SC3_CHAIN_TAP(f) || ((m) & SC3_MA_FLAG_DF2)))
#else
#define SC3_S_END(c)        ((c)->s_size)
#define SC3_CHAIN_REST(f)   (f)
#define SC3_CHAIN_TAP_OK(f, m) 1
#endif
#ifdef SC3_S_LEAN
/* A work area without the cache of Qwen3-1.7B, 64 MB less: Quasar's chained layers use only the first 6 MB of its keys (for their own workspaces) and nothing of its values and stages. Everything behind
 * them moves up. The table of cache blocks stays, but its entries point nowhere: a session with this flag has cache_mode 0, which refuses every request that would read them. */
#define SC3_MA_FLAG_S_LEAN  16384u /* bit14; counts only together with SC3_MA_FLAG_CHAIN */
#define SC3_S_LEAN_K        6291456u /* bytes left for the workspaces from kv_k_off on */
#define SC3_S_LEAN_V        (SC3_S_KV_K_OFF + SC3_S_LEAN_K)
#define SC3_S_LEAN_STAGE    (SC3_S_LEAN_V + 4096u)
#define SC3_S_LEAN_CUT      (SC3_S_X_OFF - (SC3_S_LEAN_STAGE + 4096u)) /* x_off and what follows lies so much earlier */
#define SC3_S_IS_LEAN(flags) (((flags) & (SC3_MA_FLAG_S_LEAN | SC3_MA_FLAG_CHAIN)) == (SC3_MA_FLAG_S_LEAN | SC3_MA_FLAG_CHAIN))
#define SC3_S_LEAN_BLK      | SC3_MA_FLAG_S_LEAN | SC3_MA_FLAG_PP_LEAN | SC3_MA_FLAG_PP_BF16 | SC3_MA_FLAG_PP_LV
_Static_assert(SC3_S_LEAN_K >= 4822912u + SC3_HC_TOK_BYTES + 262144u * 4u && SC3_S_LEAN_K >= SC3_MOE_TL_BYTES && SC3_S_LEAN_K >= 262144u + 2u * 2097152u, "workspaces of a lean session: SC3_HEAD_TOK_OFF for 262,144 tokens, the loops for one layer");
_Static_assert(SC3_KV_PLANE_BYTES > SC3_S_LEAN_K && !(SC3_S_LEAN_K & 4095u) && !(SC3_S_LEAN_CUT & 127u), "a lean session is smaller");
#define SC3_S_CUT(h)        (SC3_S_IS_LEAN((h)->ma_flags) ? SC3_S_LEAN_CUT : 0u)
/* the regions of stage 48, in its order: 1 keys, 2 values, 3 stages, 5 x, 6 stage_emb, 7 xfin, 8 logits; the later ones are counted from the logits */
#define SC3_S_LEAN_REGS(h, r) if (SC3_S_IS_LEAN((h)->ma_flags)) { (r)[1].bytes = SC3_S_LEAN_K; (r)[2].canon = SC3_S_LEAN_V; (r)[3].canon = SC3_S_LEAN_STAGE; (r)[2].bytes = (r)[3].bytes = 4096u; for (int i_ = 5; i_ < 9; i_++) (r)[i_].canon -= SC3_S_LEAN_CUT; }
#else
#define SC3_S_CUT(h)        0u
#define SC3_S_LEAN_REGS(h, r)
#define SC3_S_LEAN_BLK
#endif
#define SC3_FLAG_TRANSPORT_ONLY 1u /* SUBMIT bit0; zero inference */
#define SC3_FLAG_LIVE_EMB       4u /* SUBMIT bit2; host-staged embedding in stage_emb_off */

#define SC3_ST_OK              0
#define SC3_ST_BAD_MAGIC       (-1001)
#define SC3_ST_BAD_OP          (-1004)
#define SC3_ST_SEQ             (-1010)
#define SC3_ST_TOKEN_RANGE     (-1011)
#define SC3_ST_POS_RANGE       (-1012)
#define SC3_ST_MODE_GUARD      (-1014)
#define SC3_ST_SHAPE_GUARD     (-1015)
#define SC3_ST_GEMV_BAD        (-1016)
#define SC3_ST_BAD_ARG         (-1017)
#define SC3_ST_VTCM_NEED       (-1018)
#define SC3_ST_NOT_READY       (-1020) /* S1 compute submit refusal */
#define SC3_ST_FAULT_TERMINAL  (-2001)

/* Request (40 B = 10 words, field-identical to shipped sc2_req;
 * the contract's "36 B" is corrected: ten u32 fields, as shipped). */
struct sc3_req {
    uint32_t seq;
    uint32_t op;
    uint32_t flags;
    uint32_t magic;            /* SC3_MAGIC_PKT */
    uint32_t token;            /* SUBMIT: token id; GEMV: desc_idx */
    uint32_t pos;              /* SUBMIT position */
    uint32_t mode;             /* GEMV: must equal desc.mode */
    uint32_t R, K;             /* GEMV: must equal desc.R/K */
    uint32_t resid_scale_bits; /* unused in S1 (asc comes from prep) */
};

/* Response (256 B). First fields mirror shipped sc2_rsp through
 * tokens_done; S1 appends transport_tokens / gemv_calls /
 * fault_latched. Every other byte (incl. reserved) is zero on every
 * packet; the host asserts that. No pooled/timing fields carried. */
struct sc3_rsp {
    uint32_t seq;
    uint32_t op;
    int32_t  status;      /* SC3_ST_* */
    uint32_t argmax;
    uint32_t logits_off;
    uint32_t aux;         /* GEMV success: asc_bits */
    uint64_t dsp_ticks;
    uint64_t tokens_done; /* compute tokens (0 in S1) */
    uint64_t transport_tokens;
    uint64_t gemv_calls;
    uint32_t fault_latched;
    uint32_t reserved0;
    uint64_t reserved[24];
};
_Static_assert(sizeof(struct sc3_req) == 40, "sc3_req must be 40 B (10 u32 words)");
_Static_assert(sizeof(struct sc3_rsp) == 256, "sc3_rsp must be 256 B");

/* session_init stage map (reuses shipped SC2 numbers where they
 * exist; stage 44 covers either arena map with arena_rc subcodes
 * 1001=W / 1002=S, the "44a/44b" pair). PASS requires stage == 8. */
#define SC3_STAGE_DEGRADED   4
#define SC3_STAGE_VTCM_ACQ   5
#define SC3_STAGE_IMPORT     6
#define SC3_STAGE_OK         8
#define SC3_STAGE_NTH        41
#define SC3_STAGE_VTCM_NEED  42
#define SC3_STAGE_SIZE       43
#define SC3_STAGE_MAP        44
#define SC3_STAGE_HEADER     45
#define SC3_STAGE_DESC       46
#define SC3_STAGE_RINGMEM    47
#define SC3_STAGE_KV         48
#define SC3_STAGE_INCOMPLETE 49 /* Q1-4: init mapped first batch; adder pending */
#define SC3_STAGE_BUSY       90

#ifdef SC3_STEPS
#include "sc3_steps.h"
#else
#define SC3_STEPS_DECL
#define SC3_STEPS_CTX
#define SC3_STEPS_HEAD_JOB
#define SC3_STEPS_HEAD_T0
#define SC3_STEPS_HEAD_T1
#define SC3_STEPS_SHARE
#define SC3_STEPS_POOL(k)
#define SC3_STEPS_RANGE
#define SC3_STEPS_OR(run) run
#define SC3_STEPS_BATCH
#define SC3_STEPS_LEAN
#define SC3_STEPS_BEGAN
#define SC3_STEPS_PER(h) 2u
#define SC3_STEPS_INIT
#define SC3_STEPS_BLK
#define SC3_STEPS_NEAR(i)
#define SC3_STEPS_HEAD_OR(mix) mix
#define SC3_STEPS_SKIP
#define SC3_STEPS_ROUTER(i)
#define SC3_STEPS_K256(K)
#define SC3_STEPS_ROUTER_EXT(i, d, ext)
#define SC3_STEPS_VOCAB
#define SC3_STEPS_KMAX 4096u
#endif
#endif /* ENGINE_SC3_SESSION_LAYOUT_H */
