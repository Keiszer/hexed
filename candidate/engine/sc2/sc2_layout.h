/* S-C2 shared layout + packet protocol (host gcc and DSP hexagon-clang).
 *
 * N-layer generalization of sc1_layout.h (S-C1, 1 layer, f32 KV scratch,
 * naive scalar attention). S-C2 changes, all additive in a NEW header
 * (sc1 files untouched):
 *  - n_layer runtime field (1..8; synth gate is 2, L=3 is an exploratory
 *    compounding probe, not a gate). Descriptor table is per-layer:
 *    desc[L*7 + {Q,K,V,O,GATE,UP,DOWN}] plus one head descriptor at
 *    index n_layer*7. Host builds the whole table ONCE per session;
 *    the DSP walks it per token (steady-state per-token host copy = 0).
 *  - KV arena manager: bf16 default arm (D2). Block table from day 1:
 *    one entry per (layer, kv-head, 16-token block) carrying a validity
 *    bitmap + per-block K/V storage type. Append = direct HVX stores
 *    of the packed bf16 row + targeted cache clean of the append range
 *    only (no full flush on the append path).
 *  - KV layout STAGED BARRIER: kv_layout_tag == SC2_KV_LAYOUT_STAGED (0)
 *    means "production A/B/A' layout NOT frozen" (Stage-0 DMA sweep is
 *    the decider, kv notes sec.5.2/G0). The synthetic in-arena plane
 *    order used HERE is head-major [layer][kv][pos][dim] bf16, reached
 *    ONLY through the block-table offsets, so freezing a different
 *    production layout later changes the accessor/host fill, not the
 *    graph. No production layout claim is made by this header.
 *  - q8 KV arm: kv type code exists (SC2_KV_Q8_FLAGGATED) and session
 *    mode validation accepts the code in the table enum, but NO q8
 *    append/attention code path is built in S-C2 (flag-gated behind
 *    a decision that has not been taken; no
 *    q8/KV rate claim anywhere). q4 KV is not built (type code absent).
 *  - Logits double-buffer slot: logits_off[2], slot = pos & 1.
 *  - Packet ops E6 (DMA depth bench) and D9 (fused-vs-separate QKV
 *    bench) and a VTCM-need guard probe ride the same message-only
 *    dspqueue discipline as S-C1 (invokes never carry token data).
 *
 * Sequence discipline identical to S-C1: every valid-magic packet
 * carries seq == next expected; DSP advances expected seq on EVERY
 * valid-magic packet; bad magic does not advance. Host mirrors it.
 */
#ifndef ENGINE_SC2_LAYOUT_H
#define ENGINE_SC2_LAYOUT_H

#include <stdint.h>

#define SC2_MAGIC_ARENA   0x53433241u /* "SC2A" */
#define SC2_MAGIC_PKT     0x53433250u /* "SC2P" */
#define SC2_VERSION       5u /* v5: NLMAX 3->8 + build-time dims (#ifndef
                                below; defaults unchanged synth2). The
                                arena header grows (~+820B, still under
                                the 4096B data-offset floor) so a v4
                                host/DSP pair is refused at stage 45
                                instead of being silently reinterpreted.
                                v4 fields keep their offsets; the 256B
                                rsp ABI is unchanged. Host+DSP MUST be
                                rebuilt as a pair. */

/* Synthetic dims (== tests/synth_model.h; host asserts equality).
 * Each dim is #ifndef-wrapped so the cal-only build pair can pass the
 * bounded combined shape (D2048/NL8/FFN2048/V4096/H16/KV8/HD128/SEQ64)
 * via -D defines; defaults are the synth2 shape, bit-identical. */
#ifndef SC2_D_MODEL
#define SC2_D_MODEL   512u
#endif
#ifndef SC2_N_HEAD
#define SC2_N_HEAD    4u
#endif
#ifndef SC2_N_KV_HEAD
#define SC2_N_KV_HEAD 2u
#endif
#ifndef SC2_HEAD_DIM
#define SC2_HEAD_DIM  128u
#endif
#ifndef SC2_FFN_DIM
#define SC2_FFN_DIM   1024u
#endif
#ifndef SC2_VOCAB
#define SC2_VOCAB     2112u
#endif
#ifndef SC2_SEQ_MAX
#define SC2_SEQ_MAX   64u
#endif
#define SC2_NTH       8u
#define SC2_N_LAYER_MAX 8u
#define SC2_EPS       1e-5f

#define SC2_DQ        (SC2_N_HEAD * SC2_HEAD_DIM)    /* 512 */
#define SC2_DKV       (SC2_N_KV_HEAD * SC2_HEAD_DIM) /* 256 */
#define SC2_GQA_GROUP (SC2_N_HEAD / SC2_N_KV_HEAD)   /* 2 */

/* Per-layer descriptor kinds and indices. */
enum {
    SC2_DK_Q = 0, SC2_DK_K, SC2_DK_V, SC2_DK_O,
    SC2_DK_GATE, SC2_DK_UP, SC2_DK_DOWN, SC2_DK_NKIND
};
#define SC2_DESC_L(L, K) ((((uint32_t)(L)) * SC2_DK_NKIND) + (uint32_t)(K))
#define SC2_N_DESC_MAX   (SC2_N_LAYER_MAX * SC2_DK_NKIND + 1u) /* + head */

/* Modes wired for S-C2 (explicit-select only; no default, no alias).
 * 730/731/732 are loader-dispatch codes (WP-B3) but are NOT session
 * graph modes in S-C2: session_init refuses them (stage 40). */
#define SC2_MODE_F32 702u
#define SC2_MODE_Q40 628u

/* KV storage types (block-table type_k/type_v). */
#define SC2_KV_BF16         1u /* default arm (D2), built */
#define SC2_KV_Q8_FLAGGATED 2u /* code reserved; NO code path built in
                                  S-C2 (not enabled); refused at
                                  session validation if used now */
#define SC2_KV_TYPE_NONE    0u

/* KV layout barrier tags. */
#define SC2_KV_LAYOUT_STAGED 0u /* undecided: Stage-0 sweep decides A/B/A' */
#define SC2_KV_LAYOUT_A      1u
#define SC2_KV_LAYOUT_B      2u
#define SC2_KV_LAYOUT_APRIME 3u

#define SC2_KV_BLOCK_TOKENS 16u
#define SC2_KV_BLOCKS_PER_HEAD (SC2_SEQ_MAX / SC2_KV_BLOCK_TOKENS) /* 4 */
#define SC2_KV_NBLOCKS_MAX (SC2_N_LAYER_MAX * SC2_N_KV_HEAD * SC2_KV_BLOCKS_PER_HEAD)

struct sc2_desc {
    uint32_t mode;     /* must equal the session mode (no-default guard) */
    uint32_t R, K;
    uint32_t blob_off; /* tiled blob offset in the arena (nth=8 layout) */
};

/* One KV block-table entry: (layer, kv-head, block of 16 positions).
 * k_plane_off/v_plane_off are arena byte offsets of this block's first
 * bf16 row (position pos_lo). bitmap bit t set <=> position pos_lo+t
 * has been appended (durable validity, not mere cursor arithmetic). */
struct sc2_kv_block {
    uint32_t layer;
    uint32_t kv_head;
    uint32_t pos_lo;      /* first position of this block */
    uint32_t bitmap;      /* bit t: pos_lo+t valid */
    uint32_t type_k;      /* SC2_KV_* */
    uint32_t type_v;      /* SC2_KV_* */
    uint32_t k_plane_off; /* bf16 [block][HD] at this offset */
    uint32_t v_plane_off;
};

/* Arena header: host-built once per session, DSP-walked per token.
 * All fields uint32_t so host/DSP layouts are identical. */
struct sc2_arena_header {
    uint32_t magic;        /* SC2_MAGIC_ARENA */
    uint32_t version;      /* SC2_VERSION */
    uint32_t mode;         /* session mode 702|628 */
    uint32_t nth;          /* must be SC2_NTH */
    uint32_t arena_size;   /* total arena bytes (fd size) */
    uint32_t n_layer;      /* 1..8 (synth gate 2; cal shape 8) */
    uint32_t n_desc;       /* n_layer*7 + 1 */
    uint32_t n_kv_blocks;  /* n_layer * n_kv * blocks/head */
    uint32_t kv_layout_tag;/* SC2_KV_LAYOUT_STAGED (not frozen) */
    uint32_t kv_type;      /* arena-wide default: SC2_KV_BF16 */
    uint32_t vtcm_need_force; /* test hook: 0=off; if nonzero, session_init
                                 must refuse (need > VTCM) loudly (WP-B guard
                                 test). Production hosts leave 0. */
    uint32_t vtcm_need;    /* host-computed VTCM byte need (advisory mirror;
                              DSP recomputes its own and refuses oversize) */
    struct sc2_desc desc[SC2_N_DESC_MAX];
    uint32_t emb_off;      /* f32 [VOCAB][D] */
    uint32_t out_norm_off; /* f32 [D] */
    uint32_t trig_off;     /* f32 [SEQ_MAX][2][HD/2] host double cos/sin */
    uint32_t attn_norm_off[SC2_N_LAYER_MAX];
    uint32_t ffn_norm_off[SC2_N_LAYER_MAX];
    uint32_t kv_table_off; /* struct sc2_kv_block[n_kv_blocks] */
    uint32_t kv_k_plane_off;/* bf16 [L][NKV][SEQ_MAX][HD] (staged order) */
    uint32_t kv_v_plane_off;/* bf16 [L][NKV][SEQ_MAX][HD] */
    /* Per-layer stage snapshots (host-compared after each token). */
    uint32_t x_off;        /* f32 [D] embedding gather (layer chain head) */
    uint32_t stage_emb_off;/* f32 [D] snapshot of x at token start */
    uint32_t xn_off[SC2_N_LAYER_MAX];    /* attn-norm y */
    uint32_t xn2_off[SC2_N_LAYER_MAX];   /* ffn-norm y */
    uint32_t x1_off[SC2_N_LAYER_MAX];    /* resid1 out */
    uint32_t x2_off[SC2_N_LAYER_MAX];    /* resid2 out */
    uint32_t q_off[SC2_N_LAYER_MAX];     /* post-RoPE [DQ] */
    uint32_t k_off[SC2_N_LAYER_MAX];     /* post-RoPE [DKV] */
    uint32_t v_off[SC2_N_LAYER_MAX];     /* [DKV] */
    uint32_t attn_off[SC2_N_LAYER_MAX];  /* [DQ] */
    uint32_t gate_off[SC2_N_LAYER_MAX];  /* [FFN] */
    uint32_t up_off[SC2_N_LAYER_MAX];
    uint32_t swi_off[SC2_N_LAYER_MAX];
    uint32_t xfin_off;     /* f32 [D] final-norm y */
    uint32_t logits_off[2];/* f32 [VOCAB] double buffer, slot = pos&1 */
    uint32_t zero_off;     /* f32 [VOCAB] always-zero (628 scale epilogue) */
    uint32_t guard_v_off;  /* f32 [HD] C1 guard probe vector */
    uint32_t guard_freq_off;/* f32 [HD/2] theta^(-2i/hd) */
    uint32_t raw_blob_off; /* parity scratch: tiled blob */
    uint32_t raw_act_off;  /* parity scratch: staged acts */
    uint32_t raw_out_off;  /* parity scratch: f32 out */
    uint32_t raw_resid_off;/* parity scratch: resid vector */
    uint32_t raw_size;     /* scratch region bytes */
    uint32_t dma_src_off;  /* E6 bench: src chunk (>=128KiB) */
    uint32_t dma_dst_off;  /* E6 bench: dst slots (depth * chunk) */
    uint32_t dma_bytes;    /* E6 bench scratch bytes available at dst */
};

/* dspqueue packet protocol (message-only; no attached buffers). */
#define SC2_OP_SUBMIT_TOKEN     1u
#define SC2_OP_RAW_GEMV         2u
#define SC2_OP_GUARD_SELFTRIG   3u
#define SC2_OP_FAULT_INJECT     4u
#define SC2_OP_QUIT             5u
#define SC2_OP_FOLD_DUMP        6u /* diag: fold x/attn_norm[0] -> raw_act/y */
#define SC2_OP_DMA_BENCH        7u /* E6: flags=depth(2/8/32), R=chunk_bytes, K=reps */
#define SC2_OP_QKV_BENCH        8u /* D9: flags 0=separate 1=fused(shared prep), R=reps */
#define SC2_OP_VTCM_GUARD       9u /* R=need_bytes probe vs acquired VTCM */
#define SC2_OP_POOL_STATS      10u /* probe-only: copy sc2_pool_stats to raw_out_off */
#define SC2_OP_GRAPH_RESET     11u /* clear KV block bitmaps only (planes
                                    * untouched; stale rows unread because
                                    * attention requires bitmap bits).
                                    * flags must be 0. Does NOT reset
                                    * tokens_computed/expected_seq/pool_gen. */
#define SC2_POOL_STATS_MAGIC   0x41305053u /* "A0PS" */
/* v2 (A0-residual test build only; shipping tree keeps v1): appends
 * resid_b[5] dispatcher sub-brackets + farf_success_on. Host+DSP are
 * rebuilt as a pair; the 256B rsp ABI (SC2_VERSION 5) is unchanged.
 * v3 (A0-attribution measurement-only test build): appends the 9
 * session-cumulative u64 aggregates below (7 pooled-only join-time
 * segment/sync aggregates + timed fold sub1 ticks/count). Same pair
 * rebuild rule; the 256B rsp ABI is unchanged.
 * v4 (A0-prep amax-split measurement-only test build): appends
 * fold_amax_ticks/cnt after fold_sub1_cnt. Same pair rebuild rule;
 * the 256B rsp ABI is unchanged.
 * v5 (A0-vtresid seq pricing measurement-only test build): appends
 * vt_drain_fence_*, vt_drain_init_*, vt_cons_fence_*, vt_swiglu_*
 * and vt_off_* (ticks+cnt each) after fold_amax_cnt. Same pair
 * rebuild rule; the 256B rsp ABI is unchanged.
 * v6 (A0-PRIV-R1 bench-only, SC2_A0_PRIV_BENCH): appends priv_*
 * fields after vt_off_cnt (816B total). Production builds keep v5
 * (736B) byte-identical; host/DSP must be rebuilt as a pair. */
#if defined(SC2_A0_PRIV_BENCH)
#define SC2_POOL_STATS_VERSION 6u
#else
#define SC2_POOL_STATS_VERSION 5u
#endif
/* A0-PRIV-R1 bench boundary setter codes (SC2_OP_POOL_STATS flags;
 * bench builds only, codes 3/4 are BAD_ARG in production): */
#if defined(SC2_A0_PRIV_BENCH)
#define SC2_A0_PRIV_SET_OFF 3u
#define SC2_A0_PRIV_SET_ON  4u
#endif

#define SC2_FLAG_TRANSPORT_ONLY 1u
#define SC2_FLAG_TRIG_SELFTRIG  2u
/* A0 opt-in timing (default OFF): SUBMIT_TOKEN flag bit 2, or RAW_GEMV
 * flag bit 2 (low 2 bits remain resid_mode 0/1/2). When set, the DSP
 * fills the a0_* rsp append fields for that packet; when clear, the
 * a0 fields stay zero and no qtimer brackets are taken (one branch
 * per site). Numerics are identical either way. */
#define SC2_FLAG_A0_TIMING      4u
/* A0 persistent-pool opt-in. RAW_GEMV and SUBMIT_TOKEN share bit 3
 * and the bits 4-6 slot, which carry the SAME log2 CODE semantics
 * (0->1, 1->2, 2->4, 3->8; codes 4-7 refused MODE_GUARD) via
 * SC2_GRAPH_POOL_CODE below. A literal active count must NEVER be
 * shifted into bits 4-6: literal 8 would land on probe bit 7
 * (decode as fail-create worker 0, not active=8) and literal 1/2
 * would silently re-decode as active 2/4 under the log2 code.
 * RAW pooled additionally REQUIRES the bit-11 marker
 * (SC2_A0_POOL_RAW_MARKER): pre-log2 literal RAW requests (which
 * have no marker) are refused MODE_GUARD instead of being silently
 * reinterpreted, and the marker without the pooled bit is refused
 * too. Bits >=12 are refused on RAW. SUBMIT keeps its own rules:
 * probe bits 7-10 must be 0 (worker-delay/fail-create injection is
 * RAW/debug-only, never in graph perf), bit 11 = E1 skip-postattn
 * (SC2_FLAG_A0_SKIP_POSTATN, above), bit 12 = Phase-2A gateup
 * selector (SC2_FLAG_A0_GATEUP, above; SUBMIT compute only, refused
 * with transport/selftrig/skip-postattn), bit 13 = O1 QKV-reuse
 * selector (SC2_FLAG_A0_QKVREUSE, below; SUBMIT compute only, refused
 * with transport/selftrig/skip-postattn/probe-bits and whenever the
 * Q/K/V act offsets are not provably identical, checked pre-token),
 * bit 14 = A0-VT-output selector (SC2_FLAG_A0_VTOUT, below; SUBMIT
 * compute only, refused with transport/selftrig/skip-postattn/
 * gateup/qkvreuse/probe-bits), bit 15 = A0-DEFER-UP selector
 * (SC2_FLAG_A0_DEFER, below; SUBMIT compute only, SEQUENTIAL only,
 * refused with transport/selftrig/skip-postattn/gateup/qkvreuse/
 * vtout/probe-bits and pooled), bits >=16 refused, and pooled +
 * transport/selftrig refused.
 * Graph dispatch defaults are
 * unchanged (pooled stays opt-in). HVX lock form is fixed A
 * (dispatcher unlocks before publish, relocks after join, workers
 * lock individually); there is no lock-form selector bit.
 * Flag layout on RAW_GEMV (low 2 bits remain resid_mode):
 *   bit 2     SC2_FLAG_A0_TIMING (opt-in timing)
 *   bit 3     SC2_FLAG_A0_POOLED
 *   bits 4-6  log2 active CODE (0->1, 1->2, 2->4, 3->8)
 *   bits 7-10 probe-only selector (0=none; 1..8=fail thread creation at
 *             worker index code-1; 9=worker0 1.5s delay injection;
 *             10=worker0 4.0s pre-kernel delay for the separate terminal
 *             st31 process test). Probe codes are REFUSED
 *             (SC2_ST_MODE_GUARD) outside 0..10 and removed at promotion.
 *             Pool + timing bits are independent.
 *   bit 11    SC2_A0_POOL_RAW_MARKER (required iff RAW pooled)
 * RAW refuses bits >=12, so neither bit12 nor bit13 nor bit14 nor
 * bit15 can leak there. */
#define SC2_FLAG_A0_POOLED      8u
/* A0-cache E1 opt-in (default OFF), SUBMIT_TOKEN only: bit 11 skips the
 * post-attention full flush in sc2_compute_token (the O-GEMV prep flush
 * in eng_gemv_prepped stays unconditional). Never decoded on RAW_GEMV,
 * where bit 11 is SC2_A0_POOL_RAW_MARKER above (different op, untouched).
 * An old DSP refuses bit 11 on SUBMIT ((flags>>12) check); an old host
 * never sets it, so a mismatched pair flushes or refuses loudly. */
#define SC2_FLAG_A0_SKIP_POSTATN (1u << 11)
/* A0 Phase-2A gate/up opt-in (default OFF), SUBMIT_TOKEN only: bit 12
 * selects the cached-act path for the UP GEMV only (gate folds once
 * into VTCM act_lo; up reuses the identical staged act + carried prep
 * bits, still flushing per eng_gemv_prepped). Valid ONLY on
 * SUBMIT_TOKEN compute tokens: refused MODE_GUARD combined with
 * TRANSPORT_ONLY, TRIG_SELFTRIG, or A0_SKIP_POSTATN, and (except
 * the later bit13/bit14 selectors) bits >=13 are refused on SUBMIT.
 * RAW_GEMV still refuses bits >=12, so the
 * selector can never leak onto the RAW path. Stock dispatch when
 * clear is byte-for-byte the pre-existing behaviour. */
#define SC2_FLAG_A0_GATEUP (1u << 12)
/* O1 QKV once-only reuse opt-in (default OFF), SUBMIT_TOKEN only:
 * bit 13 selects the cached-act path for the K and V GEMVs only (Q
 * folds once into VTCM act_lo with the identical cur/attn_norm input;
 * K/V reuse that complete staged act + carried prep bits, still
 * flushing per eng_gemv_prepped). Valid ONLY on SUBMIT_TOKEN compute
 * tokens: refused MODE_GUARD combined with TRANSPORT_ONLY,
 * TRIG_SELFTRIG, A0_SKIP_POSTATN, or nonzero pool probe bits; bits
 * >=14 are refused on SUBMIT except bit14 VTOUT (below). Activation
 * is fail-closed pre-token:
 * the DSP also requires the Q and K/V act_lo offsets (and shared act
 * span bounds) to be identical for the session mode/shape, refusing
 * MODE_GUARD otherwise -- for 702/628 the offsets are provably
 * K-only (rows-independent wbuf), hence equal. Independent of bit12
 * gateup (combinable; folds/token = 5*NL+1 - NL (gateup) - 2*NL
 * (qkvreuse): NL8 stock/gateup-only/qkvreuse-only/both = 41/33/25/17).
 * RAW_GEMV still refuses bits >=12, so the selector can never leak
 * onto the RAW path. Stock dispatch when clear is byte-for-byte the
 * pre-existing behaviour. */
#define SC2_FLAG_A0_QKVREUSE (1u << 13)
/* VT-UP1D direct-VTCM UP pilot (default OFF), SUBMIT_TOKEN only:
 * bit 14 selects the direct-VTCM output path for the UP GEMV only
 * (SC2_DK_UP, every layer): strip kernels store contiguous slices
 * into a disjoint VTCM tail beyond every GEMV need and the fused-QKV
 * tmp end, elem_swiglu reads the VTCM intermediate, and one bulk DMA
 * drain per layer materializes the poisoned DDR `up` slot (no stage
 * check exempted). Valid ONLY on SUBMIT_TOKEN compute tokens:
 * refused MODE_GUARD combined with TRANSPORT_ONLY, TRIG_SELFTRIG,
 * A0_SKIP_POSTATN (E1 -- no flush retirement smuggled in),
 * A0_GATEUP, A0_QKVREUSE, or nonzero pool probe bits; bits >=16 are
 * refused on SUBMIT (bit15 DEFER is the separate selector below).
 * Activation is fail-closed pre-token on the
 * pilot geometry ((FFN/nth)%32==0 and the tail bound, checked in
 * sc2_impl.c). RAW_GEMV still refuses bits >=12, so the selector can
 * never leak onto the RAW path. Stock dispatch when clear is
 * byte-for-byte the pre-existing behaviour. */
#define SC2_FLAG_A0_VTOUT (1u << 14)
/* DEFER-UP1 same-ring deferred-push pilot (default OFF), SUBMIT_TOKEN
 * only, SEQUENTIAL path only: bit 15 selects, for the UP GEMV only
 * (SC2_DK_UP, every layer), deferring each strip's VTCM->DDR output
 * push to the end of eng_gemv_run on the SAME drained ring the
 * kernels used, then popping all nth descriptors in order before
 * return (one OUTSYNC bracket per GEMV, CNT_OUTPUT_POPS += nth;
 * physical descriptors and DDR round-trips unchanged). No separate
 * output ring (m2 one-chain-per-thread deadlock), no deferred pop
 * (kernel pop_idx blindness), no pooled scope, no new VTCM placement:
 * the per-strip oV slots (scr_base+t*scr_bytes+1024, rows_per*4 B)
 * are disjoint and unwritten between kernel return and the batch
 * (next writer is the next GEMV after eng_gemv_run returns). Valid
 * ONLY on SUBMIT_TOKEN compute tokens, sequential: refused
 * MODE_GUARD combined with TRANSPORT_ONLY, TRIG_SELFTRIG,
 * A0_SKIP_POSTATN, A0_GATEUP, A0_QKVREUSE, A0_VTOUT, nonzero pool
 * probe bits, or the pooled selector; bits >=16 are refused on
 * SUBMIT. sc2_req.flags is uint32_t end to end, so bit16 genuinely
 * reaches the DSP and is refused there (host probes assert this
 * pre-send; an old DSP refuses bit15 via its (flags>>15) check, an
 * old host never sets it -- fail-closed pair mismatch). RAW_GEMV
 * still refuses bits >=12. Stock dispatch when clear is
 * byte-for-byte the pre-existing behaviour. */
#define SC2_FLAG_A0_DEFER (1u << 15)
#define SC2_A0_POOL_ACTIVE_SHIFT 4u
#define SC2_A0_POOL_PROBE_SHIFT  7u
#define SC2_A0_POOL_RAW_MARKER  (1u << 11) /* RAW log2-encoding marker */
#define SC2_A0_POOL_ACTIVE1     1u
#define SC2_A0_POOL_ACTIVE2     2u
#define SC2_A0_POOL_PROBE_NONE  0u
#define SC2_A0_POOL_PROBE_FAIL_CREATE_AT(idx_) ((uint32_t)(idx_) + 1u) /* idx 0..7 */
#define SC2_A0_POOL_PROBE_WORKER_DELAY 9u
#define SC2_A0_POOL_PROBE_WORKER_DELAY_LONG 10u /* separate terminal st31 test */
/* SC2_A0_POOL_FLAGS (RAW pooled) is defined after SC2_GRAPH_POOL_CODE
 * below so the log2 code + bit-11 marker construction is in one
 * place; see the encoding note above. */
/* SUBMIT_TOKEN pooled-graph selector: log2 code in bits 4-6 (see the
 * encoding note above). Encoding is frozen for codes 0..3; advancement
 * across actives is gated procedurally (fresh process per new active,
 * 0->1->2->4->8, stop on any fail), not by wire churn. */
#define SC2_GRAPH_POOL_CODE(active_) \
    ((active_) == 1u ? 0u : (active_) == 2u ? 1u : (active_) == 4u ? 2u : \
     (active_) == 8u ? 3u : 7u)
#define SC2_GRAPH_POOL_FLAGS(active_) \
    (SC2_FLAG_A0_POOLED | \
     (SC2_GRAPH_POOL_CODE(active_) << SC2_A0_POOL_ACTIVE_SHIFT))
/* RAW_GEMV pooled flags: log2 CODE in bits 4-6 + bit-11 marker +
 * probe bits 7-10. Host+DSP are always rebuilt/run as a pair
 * (hashes recorded by runners); the marker makes any pre-log2
 * literal request fail loudly (MODE_GUARD) rather than silently
 * decoding to a different active count. */
#define SC2_A0_POOL_FLAGS(active_, probe_) \
    (SC2_FLAG_A0_POOLED | SC2_A0_POOL_RAW_MARKER | \
     (SC2_GRAPH_POOL_CODE(active_) << SC2_A0_POOL_ACTIVE_SHIFT) | \
     (((uint32_t)(probe_)) << SC2_A0_POOL_PROBE_SHIFT))
static inline uint32_t sc2_graph_pool_decode_active(uint32_t code_)
{
    return code_ == 0u ? 1u : code_ == 1u ? 2u : code_ == 2u ? 4u :
           code_ == 3u ? 8u : 0u;
}
/* a0_reserved0 pool summary word (pooled packets only; sequential
 * packets leave it 0 and the host asserts that):
 *   bits 0-3 active, bits 8-11 created, bits 16-23 bad-segment mask,
 *   bits 24-25 lockform (0 = A unlock/relock). */

struct sc2_req {
    uint32_t seq;
    uint32_t op;
    uint32_t flags;       /* SUBMIT flags; RAW_GEMV resid_mode; DMA depth; QKV mode */
    uint32_t magic;       /* SC2_MAGIC_PKT */
    uint32_t token;       /* SUBMIT_TOKEN */
    uint32_t pos;         /* SUBMIT_TOKEN / GUARD_SELFTRIG */
    uint32_t mode;        /* RAW_GEMV explicit mode (no default) */
    uint32_t R, K;        /* RAW_GEMV shape; bench params per op */
    uint32_t resid_scale_bits; /* RAW_GEMV f32 bits (resid_mode 2) */
};

/* Response status codes (0 = success; negatives on wire as uint32). */
#define SC2_ST_OK              0
#define SC2_ST_BAD_MAGIC       (-1001)
#define SC2_ST_BAD_OP          (-1004)
#define SC2_ST_SEQ             (-1010)
#define SC2_ST_TOKEN_RANGE     (-1011)
#define SC2_ST_POS_RANGE       (-1012)
#define SC2_ST_POS_LIMIT       (-1013) /* self-trig pos>8191 refused (C1) */
#define SC2_ST_MODE_GUARD      (-1014) /* mode 0/unknown/mismatched refused */
#define SC2_ST_SHAPE_GUARD     (-1015) /* R/K/nth/shape refused */
#define SC2_ST_FAULT_TERMINAL  (-2001) /* session-terminal (fault-injected) */
#define SC2_ST_GEMV_BAD        (-1016)
#define SC2_ST_BAD_ARG         (-1017)
#define SC2_ST_VTCM_NEED       (-1018) /* VTCM-need guard refusal (loud) */
#define SC2_ST_KV_TYPE         (-1019) /* KV type not built (q8 gated / q4) */

/* A0 qtimer buckets (raw HAP qtimer ticks; no frequency conversion is
 * published by this code -- shares/identity are frequency-free).
 * Exclusive buckets partition the packet timeline:
 *   dsp_ticks (legacy, frozen definition: packet read-end .. just
 *   before the final flush, +1) == sum(exclusive excl. FINAL_FLUSH)
 *   + RESIDUAL.
 *   dsp_ticks_v2 (packet read-end .. after the final flush, +1) ==
 *   sum(all exclusive incl. FINAL_FLUSH) + RESIDUAL (same residual).
 * SUB_* buckets are nested inside their parent exclusive bucket and
 * are NEVER added to either identity (adding them would double-count
 * the same wall time).
 * Pooled RAW_GEMV redefinition (sequential definition unchanged):
 * GEMV_KERNEL = dispatcher wall (publish -> join-complete,qtimer);
 * GEMV_OUTSYNC exclusive = 0 (worker outsync is inside the wall);
 * SUB_GEMV_INNER_DMA = MAX over workers of per-generation inner-wait
 * ticks (counts stay summed). Worker sum/max/window/sync ride the
 * dedicated a0_pool_* append fields below -- never the identity.
 * NOTE (review R6): worker span sum/window include HVX lock waits and
 * output DMA waits, so they are NOT true kernel overlap evidence; they
 * are retained only as coarse worker-busy spans. Per-segment kernel
 * intervals excluding lock/output waits (and their remaining inner
 * dmpoll-wait ticks) are exposed by SC2_OP_POOL_STATS
 * (struct sc2_pool_stats below); host/analyzer must not draw a
 * conclusive overlap claim from worker span window/sum alone. */
#define SC2_A0_FLUSH_FULL        0u /* cache_flush_invalidate_all in compute */
#define SC2_A0_PREP_FOLD         1u /* w2_prep_rmsnorm_fold (act_kind 0
                                   * executions only; gateup/qkvreuse
                                   * kind 2 adds nothing here) */
#define SC2_A0_PREP_STAGE        2u /* w2_prep_stage (act_kind 1) */
#define SC2_A0_GEMV_KERNEL       3u /* gemv_kernels_run_tiled per strip */
#define SC2_A0_GEMV_OUTSYNC      4u /* oV push+pop (VTCM->DDR) per strip */
#define SC2_A0_ATTN              5u /* sc2_attention_grouped call */
#define SC2_A0_KV_APPEND         6u /* sc2_kv_append call */
#define SC2_A0_ACT_DMA           7u /* eng_act_dma push+pop (RAW_GEMV only) */
#define SC2_A0_FINAL_FLUSH       8u /* post-legacy-timestamp final flush */
#define SC2_A0_RESIDUAL          9u /* derived: legacy - sum(excl. final) */
#define SC2_A0_SUB_GEMV_INNER_DMA 10u /* SUB in GEMV_KERNEL: dmpoll waits */
#define SC2_A0_SUB_ATTN_DMA      11u /* SUB in ATTN: KV ring+push+pops */
#define SC2_A0_SUB_FLUSH_TARGETED 12u /* SUB in KV_APPEND: targeted cleans */
#define SC2_A0_NTICKS            13u

/* A0 per-packet counters (only valid when a0_timing_on != 0). */
#define SC2_A0_CNT_FLUSH_FULL        0u
#define SC2_A0_CNT_FLUSH_TARGETED    1u /* SUB count (sites inside KV_APPEND) */
#define SC2_A0_CNT_FINAL_FLUSH       2u
#define SC2_A0_CNT_GEMV_CALLS        3u /* eng_gemv_run entries reaching strips */
#define SC2_A0_CNT_STRIPS            4u /* gemv_kernels_run_tiled calls */
#define SC2_A0_CNT_OUTPUT_POPS       5u /* successful oV gg_pop_timeout */
#define SC2_A0_CNT_FOLDS             6u /* act_kind 0 fold executions
                                   * (gateup/qkvreuse cached-act kind 2
                                   * is NOT counted: stock 5*NL+1
                                   * folds/token, gateup-only 4*NL+1,
                                   * qkvreuse-only 3*NL+1, both 2*NL+1) */
#define SC2_A0_CNT_PREP_STAGE        7u /* act_kind 1 prep calls */
#define SC2_A0_CNT_ATTN_CALLS        8u
#define SC2_A0_CNT_ATTN_DMA_POPS     9u /* SUB count inside ATTN */
#define SC2_A0_CNT_KV_APPEND_CALLS   10u
#define SC2_A0_CNT_INNER_DMA_WAITS   11u /* SUB count inside GEMV_KERNEL */
#define SC2_A0_NCOUNTS               12u

struct sc2_rsp {
    uint32_t seq;
    uint32_t op;
    int32_t  status;      /* SC2_ST_* */
    uint32_t argmax;      /* SUBMIT compute: argmax logit; TRANSPORT_ONLY: ~0 */
    uint32_t logits_off;  /* arena offset of the logits slot used (compute) */
    uint32_t aux;         /* op-specific (guard rc / gemv bad / vtcm size) */
    uint64_t dsp_ticks;   /* legacy (frozen): ..just before final flush, +1 */
    uint64_t tokens_done; /* compute tokens completed this session */
    /* --- A0 timing append (SC2_VERSION 3; host+DSP rebuilt as a pair) --- */
    uint64_t dsp_ticks_v2;                    /* ..after final flush, +1 */
    uint64_t a0_ticks[SC2_A0_NTICKS];
    uint32_t a0_counts[SC2_A0_NCOUNTS];
    uint32_t a0_timing_on;                    /* 1 iff brackets were taken */
    uint32_t a0_reserved0;                    /* pool summary word (above) */
    /* --- A0 pool append (SC2_VERSION 4; valid ONLY on pooled packets
     * (SC2_FLAG_A0_POOLED set): RAW_GEMV carries last-GEMV values,
     * SUBMIT_TOKEN pooled graph carries per-token aggregates over the
     * token's pooled GEMVs (wall/sum/window/sync = sums, worker_max =
     * max, arrived = sum, reserved1 = sum of kernel-only overlap
     * pairs computed at join from settled segment intervals (0 when
     * timing off), reserved2 = completed pooled GEMV count). Zero on
     * every sequential packet.
     * All values are raw HAP qtimer ticks from one packet-thread bracket
     * plus per-worker stamps -- NEVER added into the a0 identity:
     *   wall:  dispatcher publish -> join-complete (== the GEMV_KERNEL
     *          bucket delta when a0_timing_on; measured regardless so
     *          timing-off pooled packets still publish it).
     *   sum:   coarse worker-busy span sum: first-worker-kernel-start..
     *          last-worker-outpop (INCLUDES HVX lock waits and output
     *          DMA waits; NOT pure kernel overlap evidence).
     *   window: max(t1) - min(t0) over coarse worker-busy spans.
     *   sync:  wall - window (saturating): publish/join/sync tail inside
     *          the wall but outside every worker busy span.
     *   worker_max: max per-worker coarse elapsed.
     * On a dispatcher-timeout pooled packet wall/summary are real; NO
     * live worker slots are read: sum/window/sync/worker_max and all
     * worker-derived SUB/counts are 0 (workers may still be live). */
    uint64_t a0_pool_wall_ticks;
    uint64_t a0_pool_worker_sum_ticks;
    uint64_t a0_pool_window_ticks;
    uint64_t a0_pool_sync_ticks;
    uint32_t a0_pool_worker_max_ticks;
    uint32_t a0_pool_arrived;      /* workers that stamped a kernel start */
    uint32_t a0_pool_reserved1;
    uint32_t a0_pool_reserved2;
};
_Static_assert(sizeof(struct sc2_rsp) == 256, "sc2_rsp size changed: update host/DSP pair together");

/* Probe-only pool stats pushed to the host via SC2_OP_POOL_STATS
 * (written to arena raw_out_off; existing rsp ABI stays v4 256B).
 * Includes real create/prio/tid/join evidence (FARF is unavailable on
 * this host), lock error/fault latches, per-segment kernel intervals
 * (excluding HVX lock waits and output DMA waits) plus each segment's
 * remaining inner dmpoll-wait ticks, and the derived cross-worker
 * interval overlap pair count. Host validates magic/version/size and
 * the per-rep values before using them. */
#define SC2_POOL_STATS_MAX_THREADS 8u
#define SC2_POOL_STATS_MAX_SEGS    8u
struct sc2_pool_stats {
    uint32_t magic;
    uint32_t version;
    uint32_t size;
    uint32_t use_callbacks;
    uint32_t created;
    uint32_t prio;
    uint32_t join_ok;          /* all created workers exit-confirmed+joined */
    uint32_t join_cursor;
    uint32_t exited_cnt;
    uint32_t lock_errors;      /* HVX lock/unlock rc failures (worker+dispatcher) */
    uint32_t fault;            /* any pool fault latched */
    uint32_t last_timed_out;
    int32_t  create_rc[SC2_POOL_STATS_MAX_THREADS];
    int32_t  join_rc[SC2_POOL_STATS_MAX_THREADS];
    int32_t  join_st[SC2_POOL_STATS_MAX_THREADS];
    uint32_t worker_tid[SC2_POOL_STATS_MAX_THREADS];
    uint64_t gen;
    uint64_t wall;
    uint64_t worker_sum;       /* coarse worker-busy spans (includes waits) */
    uint64_t worker_window;
    uint64_t worker_sync;
    uint32_t worker_max;
    uint32_t arrived;
    uint32_t seg_ran_mask;
    uint32_t seg_worker[SC2_POOL_STATS_MAX_SEGS];
    uint64_t seg_k0[SC2_POOL_STATS_MAX_SEGS]; /* kernel-only start (after lock) */
    uint64_t seg_k1[SC2_POOL_STATS_MAX_SEGS]; /* kernel-only end (before unlock/out) */
    uint64_t seg_inner_ticks[SC2_POOL_STATS_MAX_SEGS]; /* dmpoll inside kernel */
    uint32_t seg_inner_waits[SC2_POOL_STATS_MAX_SEGS];
    uint64_t kernel_sum;       /* sum(seg_k1-seg_k0) over segments that ran */
    uint64_t kernel_window;    /* max(seg_k1) - min(seg_k0) over ran segments */
    uint64_t kernel_inner_sum; /* sum seg_inner_ticks (remaining inner waits) */
    uint32_t overlap_pairs;    /* distinct-worker segment interval overlap pairs */
    uint32_t reserved42;
    /* --- A0-residual test build append (stats v2) --- */
    uint64_t resid_b[5];       /* cumulative dispatcher sub-brackets
                                * (qtimer ticks, packet thread only,
                                * timing-gated): [0]=entry..pre-unlock
                                * setup, [1]=unlock, [2]=relock,
                                * [3]=success-FARF span (or its skip
                                * branch when farf_success_on==0),
                                * [4]=post-join rest (= (ret-t_join)
                                * - B3 - B4 per dispatch). Steady path
                                * only; refusal/timeout returns add
                                * nothing to [4]. */
    uint32_t farf_success_on;  /* 1 = per-GEMV success FARF emitted
                                * (session default ON); 0 = suppressed.
                                * FARF(ERROR) fault paths unaffected. */
    uint32_t resid_pad0;
    /* --- A0-attribution measurement-only append (stats v3) ---
     * Session-cumulative, packet-thread only, timing-gated; host arm
     * deltas are taken via boundary snapshots (like resid_b). The
     * first 7 fields accrue ONLY on timing-on pooled-graph dispatches
     * (pool_graph_cur, success path, at join): per dispatch over ran
     * segments, min/max/sum of seg inner ticks, straggler count
     * (max > 2*min, min>0), seg-kernel window (max(k1)-min(k0)), and
     * sync head (coarse-tmin - t_pub) / tail (t_join - coarse-tmax,
     * skipped when no coarse window). All 7 are 0 on sequential arms
     * and on every timing-off arm. fold_sub1_* accrue on EVERY
     * timing-on fold (seq and pooled alike; 0 when timing off, when
     * the fold sink is NULL): sub1 is inv+amax ticks inside
     * w2_prep_rmsnorm_fold (entry..post-amax). Straggler count may
     * legitimately be 0 on pooled timing-on arms.
     * --- A0-prep amax-split append (stats v4) ---
     * fold_amax_* accrue beside fold_sub1_* on every timing-on fold
     * (seq and pooled alike; 0 when timing off, when the amax sink
     * is NULL): amax is ONLY the scalar amax loop inside
     * w2_prep_rmsnorm_fold_timed (post-inv..post-amax), ticks <=
     * fold_sub1_ticks always, cnt == fold_sub1_cnt always. inv is
     * derived host-side as fold_sub1 - fold_amax; no new bracket
     * changes the sub1 definition.
     * --- A0-vtresid pricing append (stats v5) ---
     * Session-cumulative, packet-thread only, timing-gated (A0_T0:
     * timing-off reads nothing and accrues nothing); host arm deltas
     * via boundary snapshots (like resid_b). vt_drain_fence_* =
     * drain acq_rel fence only, vt_drain_init_* = drain gg_ring_init
     * only (shared qtimer endpoints; VT-sequential drain sites,
     * plus pooled drains which this run does not price), vt_cons_fence_*
     * = consumer fence interval on BOTH arms (stock arm is the empty
     * dummy-baseline interval), vt_swiglu_* = elem_swiglu call on
     * both arms (signed VT-stock delta is the VTCM-vs-DDR load
     * delta), vt_off_* = vt_interm_off internal span over every call
     * (defense + consumer + SUBMIT geometry). Exact seq cnt
     * formulas per 16-token arm are gated host-side; pooled arms
     * carry only the timing-off-zero gate in this run. These are
     * pricing fields only -- NEVER a0_ticks buckets (the derived
     * RESIDUAL identity is unchanged). */
    uint64_t seginner_min_sum;
    uint64_t seginner_max_sum;
    uint64_t seginner_sum;
    uint64_t seginner_straggler_cnt;
    uint64_t segkernel_window_sum;
    uint64_t sync_head_sum;
    uint64_t sync_tail_sum;
    uint64_t fold_sub1_ticks;
    uint64_t fold_sub1_cnt;
    uint64_t fold_amax_ticks;
    uint64_t fold_amax_cnt;
    /* --- A0-vtresid pricing append (stats v5) --- */
    uint64_t vt_drain_fence_ticks;
    uint64_t vt_drain_fence_cnt;
    uint64_t vt_drain_init_ticks;
    uint64_t vt_drain_init_cnt;
    uint64_t vt_cons_fence_ticks;
    uint64_t vt_cons_fence_cnt;
    uint64_t vt_swiglu_ticks;
    uint64_t vt_swiglu_cnt;
    uint64_t vt_off_ticks;
    uint64_t vt_off_cnt;
    /* --- A0-PRIV-R1 bench append (stats v6, SC2_A0_PRIV_BENCH only) ---
     * priv_on/off/bytes are latch readback (never timing-gated);
     * drain_* are session-cumulative packet-thread counters,
     * timing-gated via A0_T0/a0_on (timing-off accrual must be 0;
     * drain data path identical either way). priv_drain_pops counts
     * successful (rc==1) drain pops only. Production struct keeps
     * the v5 tail above unchanged (736B; v6 = 816B). */
#if defined(SC2_A0_PRIV_BENCH)
    uint32_t priv_on;
    uint32_t priv_drain_unconfirmed;
    int32_t  priv_drain_fail_rc;
    uint64_t priv_off;
    uint64_t priv_bytes;
    uint64_t priv_drain_ticks;
    uint64_t priv_drain_pops;
    uint64_t priv_drain_fence_ticks;
    uint64_t priv_drain_fence_cnt;
    uint64_t priv_drain_init_ticks;
    uint64_t priv_drain_init_cnt;
#endif
};
_Static_assert(sizeof(struct sc2_pool_stats) <= 2048, "pool stats must fit raw_out scratch");

#endif /* ENGINE_SC2_LAYOUT_H */
