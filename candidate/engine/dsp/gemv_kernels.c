/* Contains code adapted from ggml / ggml-hexagon (llama.cpp): MIT, Copyright (c) 2023-2026 The ggml authors, see THIRD_PARTY_NOTICES.md. M4-1 factored tiled GEMV kernels (engine/dsp/gemv_kernels.c).
 *
 * WHAT THIS IS
 *   Factored copies of the production tiled GEMV kernels from the shipped
 *   m2 harness DSP source, per the engine-integration-plan design note
 *   sec.4/4.3 (M4-1): "Extract tiled_* + tables into gemv_kernels.c; m2
 *   untouched" and sec.4 layout (engine/dsp/gemv_kernels.c). The
 *   harness source is not modified; this file is a copy
 *   (duplication is deliberate -- the harness stays the regression
 *   reference until a later change switches the engine over). The e1 engine
 *   .so links this TU but never calls it yet (no dispatch/IDL change), so
 *   shipped e1 behavior is unchanged; the m2 binary is unaffected because
 *   m2_impl.c is untouched.
 *
 * PROVENANCE / LINE MAP (m2_impl.c, 1-indexed):
 *   Every block below is VERBATIM from the cited m2_impl.c lines except
 *   (a) `static` dropped on tiled_*_run / w2_actprep_mode732 definitions
 *   (export; bodies untouched), and (b) the PRUNED list at the end
 *   (compiler-proven unused in this TU: legacy-path-only helpers/tables
 *   with no caller among the factored kernels; removing them changes no
 *   factored arithmetic). Fidelity check: a kernel harness log.
 *   - LUT tables iq4nl_lut/fp4_lut/iq3_xxs_lut/iq3_s_lut: lines 216-248
 *     (DIAG mode503 pattern tables 207-215 excluded: only retired legacy
 *     diag modes used them).
 *   - Mode tables: vvec1 + chunk_rows_for_t + ppb_for + sb_for +
 *     full_staging/packed/tile predicates + tiled_mode /
 *     tiled_act_per_kt / tiled_tile_bytes / tiled_act_bytes /
 *     wbuf_bytes_for / sbuf_bytes_for: lines 274-458 minus PRUNED.
 *     (gp/gstk/g_arrived worker globals at 270-272 excluded: session
 *     state belongs to the future engine_impl.c, not the kernels.)
 *   - Inline helpers: u16a/u32a, fp16x32seq_to_fp32, q6k_unpack_group,
 *     tiled_q40_tile/tiled_q41_tile/tiled_q41p_tile: lines 460-573 minus
 *     PRUNED (interstitial comments retained verbatim where they do not
 *     belong solely to a pruned item).
 *   - Tables c_eightB/c_fourB (877-887), iq2_lut/iq2fac_lut/c_eighthW/
 *     c_maskLo16W (1182-1200), c_03b (1648-1652): pulled ahead of their
 *     m2 positions so every helper below sees its tables (declaration
 *     order only; contents byte-identical).
 *   - Tiled accum helpers iq3_rnib_tile_sum, hvx_q5_0_or_neg,
 *     hvx_q5k_or_hibit, load128u_q5, accum_q5k_32x1_aligned,
 *     hvx_q51_or_hibit, accum_q51_32x1_aligned,
 *     accum_q5_0_32x1_packed/_pre/_aligned: lines 574-690.
 *   - ub8_to_sf_vunpack (1587-1591): tiled-run dependency living in the
 *     legacy-helper region of m2_impl.c.
 *   - TILED_STRIP_OPEN/CLOSE/OPEN_P/CLOSE_P macros: lines 1960-2090
 *     (only change: `static` dropped in macro-generated definitions).
 *   - All tiled_*_run strip loops: lines 2091-5129 contiguous verbatim
 *     (30 dedicated noinline runs 2091-4586; macro-instantiated runs
 *     4588-5129 incl. 620/621/622/627/623/650/651/660/661/670/681 and the
 *     dead-generic groupings). Only change: `static` dropped (export).
 *   - W2 mode-732 act-prep (w2_round_halfaway_scalar ...
 *     w2_actprep_mode732): lines 2567-2833, inside the span above in m2
 *     order (between tiled_731_run and tiled_683_run). Factored here
 *     with the GEMV kernels because the 730/731 production DSPPREP path
 *     invokes 732 before the GEMV; plan sec.4 puts the production W2
 *     home in dsp/act_prep.c -- a later change may split it out
 *     (disclosed residual). Only change: `static` dropped (export).
 *   - Mode dispatch + public table wrappers at the end are NEW code
 *     (not copies): they replicate the tiled branch of gemv_worker
 *     (m2_impl.c lines 5563-5633) -- same vector-constant setup subset
 *     the tiled runs consume, same mode-to-run mapping, same 684
 *     fp4-LUT load, same dead-generic grouping and short-form 623/627
 *     calls -- so a future engine_impl.c worker can call
 *     gemv_kernels_run_tiled() with identical numerics/layout. Worker
 *     session machinery (VTCM sizing/thread spawn/timing in gemv_worker
 *     + m2_iface_test) is NOT factored here.
 *
 * PRUNED from the cited spans (unused in this TU per hexagon-clang
 * -Wunused-function/-Wunused-const-variable on the unpruned extraction;
 * each is used only by legacy non-tiled paths that stay in m2):
 *   fp16_to_f32 (249-261), chunk_rows_for (285-287), pipe_depth_for +
 *   pipe_chunk_target + their comment (288-293), dma_only_mode
 *   (337-339), fp16_to_f32_bl (463-473), c_maskLo4W (489-490),
 *   c_maskLo8W (492-493), fp16x8_to_fp32 (494-497), q4_k_lut + comment
 *   (873-876), c_maskHi8W16 (1201-1203), ub8_to_sf_sbp (1481-1485),
 *   asum_of (1529-1535). NOTE: c_maskLo16W (kept, used by tiled runs)
 *   retains its pre-existing excess-initializer warning, identical to
 *   the m2 baseline build warning at m2_impl.c:1200.
 *
 * EXCLUDED wholesale (still shipped only in m2): legacy non-tiled
 * compute_rows_* kernels and block_contrib_* helpers, legacy DMA-only /
 * compute-only diagnostic kin, diag_q4k6, gyro696/bench_gather probes,
 * q4_0_lut + c_ramp128/c_63b/c_bmask03/47/8b/cb + c_maskW0/c_onesb/
 * c_repl4ctrl tables (no tiled run references them).
 *
 * BEHAVIOR: extraction only. No mode numbers, defaults, aliases, tile
 * layouts, act layouts, or arithmetic changed. The m2 binary does not
 * link this file; the engine e1 .so links it uncalled (see the measurements).
 */
#include "gemv_kernels.h"
#include <HAP_perf.h> /* A0: HAP_perf_get_qtimer_count for 628/702 nested DMA-wait sub-bucket */

/* ===== LUT tables (m2_impl.c:216-248 verbatim) ===== */
static const uint8_t __attribute__((aligned(128))) iq4nl_lut[128] = {
    0x81,0,0x98,0,0xAD,0,0xBF,0,0xCF,0,0xDD,0,0xEA,0,0xF6,0,
    0x01,0,0x0D,0,0x19,0,0x26,0,0x35,0,0x45,0,0x59,0,0x71,0
};
/* MXFP4 fp4 LUT (same even-byte vlut32 layout): entries are the
   doubled E2M1 ints kvalues_fp4 {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12}
   (ggml-common.h, as int8: -1=0xFF,-2=0xFE,-3=0xFD,-4=0xFC,-6=0xFA,
   -8=0xF8,-12=0xF4) in even bytes, odd bytes zero; content identical to
   baseline kvalues_mxfp4_lut (matmul-ops.c) in the first 32 B.
   Stage-0 LUTCHECK: mismatch=0. */
static const uint8_t __attribute__((aligned(128))) fp4_lut[128] = {
    0x00,0,0x01,0,0x02,0,0x03,0,0x04,0,0x06,0,0x08,0,0x0C,0,
    0x00,0,0xFF,0,0xFE,0,0xFD,0,0xFC,0,0xFA,0,0xF8,0,0xF4,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
};
/* IQ3_XXS signed LUT (same even-byte vlut32 layout): nibble 0..7 =
   +{4,12,20,28,36,44,52,62}, nibble 8..15 = -{4,12,20,28,36,44,52,62}
   (host packs magcode | sign<<3; ggml iq3xxs_grid magnitudes, census-
   verified {4,12,20,28,36,44,52,62}, no zero). */
static const uint8_t __attribute__((aligned(128))) iq3_xxs_lut[128] = {
    0x04,0,0x0C,0,0x14,0,0x1C,0,0x24,0,0x2C,0,0x34,0,0x3E,0,
    0xFC,0,0xF4,0,0xEC,0,0xE4,0,0xDC,0,0xD4,0,0xCC,0,0xC2,0
};
/* IQ3_S signed LUT (same even-byte vlut32 layout): nibble 0..7 =
   +{1,3,5,7,9,11,13,15}, nibble 8..15 = -{1,3,5,7,9,11,13,15}
   (host packs magcode | sign<<3; ggml iq3s_grid[512] magnitudes,
   census-verified {1,3,5,7,9,11,13,15}, no zero). */
static const uint8_t __attribute__((aligned(128))) iq3_s_lut[128] = {
    0x01,0,0x03,0,0x05,0,0x07,0,0x09,0,0x0B,0,0x0D,0,0x0F,0,
    0xFF,0,0xFD,0,0xFB,0,0xF9,0,0xF7,0,0xF5,0,0xF3,0,0xF1,0
};

/* ===== mode tables (m2_impl.c:274-458 verbatim minus PRUNED) ===== */
typedef HVX_Vector vvec1 __attribute__((aligned(1),may_alias));
/* Round-3 repacked layout (PLAN \u00a74.2): payload tile = 128 B qs only (8 B
   header stripped), scales = separate sequential side-stream of 32 B/block
   (8 fp32 dl values, precomputed at load/repack time by the host). Total
   160 B/block vs round-2's 136 B/block (+17.6% transferred bytes). */
static uint32_t chunk_rows_for_t(uint64_t nb, uint32_t nrows, uint64_t ppb, uint64_t target) {
    uint32_t cr = (uint32_t)(target/(nb*ppb));
    uint32_t cap = (target>=262144ull)?256:64;
    if (cr<4) cr=4; if (cr>cap) cr=cap; if (cr>nrows) cr=nrows;
    return cr;
}
static uint64_t ppb_for(uint32_t mode) {
    if (mode==700) return 512; /* F16: native fp16 weights, 512 B/256 = payload = native (2048B tiles) */
    if (mode==701) return 512; /* BF16: native bf16 weights, 512 B/256 = payload = native-eq (2048B tiles) */
    if (mode==702) return 1024; /* F32: native f32 payload basis (1024 B/256 = transferred = native-eq) */
    if (mode==703) return 256; /* F8_E4M3: native u8 payload basis (256 B/256 = transferred = native-eq) */
    if (mode==663 || mode==664 || mode==667 || mode==668) return 64; /* Q2_K ppb=64 (2-bit plane basis); 667 int-accum shares */ /* Q2_K: 2-bit plane payload basis; q2kopt: 664 fp16 shares ppb (accepted fp16 class, SIMQ2K 1.63x, explicit-select only); 668 diag kin shares 663 ppb */
    if (mode==686) return 64; /* Q2_0: 2-bit plane payload basis (64 B/256; native 72/256) */
    if (mode==705) return 64; /* Q2_0 pair variant: same 2-bit plane payload basis (64 B/256; native 72/256) */
    if (mode==687) return 32; /* Q1_0: 1-bit plane payload basis (32 B/256; native 36/256) */
    if (mode>=690 && mode<=695) return 256; /* gyro + remainder int8-expand payload basis (codes); 696 = Stage-A probe below */
    if (mode==696) return 256; /* gyro Stage-A gather probe (bench; see 696 branch) */
    if (mode==600) return 256; /* Q8_0 tile-paced (r16) */
    if (mode>=510 && mode<520) return 256; /* Q8_0 */
    if (mode>=530 && mode<540) return 256; /* ceiling: stream Q8 payload */
    return 128; /* IQ4_XS, Q4_0 */
}
static uint64_t sb_for(uint32_t mode) {
    if (mode==700) return 0; /* F16: no scales/side-stream (block size 1) */
    if (mode==701) return 0; /* BF16: no scales/side-stream (block size 1) */
    if (mode==702) return 0; /* F32: no scales/side-stream (tiles carry raw f32) */
    if (mode==703) return 0; /* F8_E4M3: no scales/side-stream (block size 1, tiles carry raw codes) */
    if (mode>=690 && mode<=695) return 32; /* gyro + remainder: 8 tiles x 4B fp32 eff scale per 256 (in-tile; padded total 288 B/256) */
    if (mode>=580 && mode<583) return 36; /* Q4_K r10 fp16-int: (d,dmin) word + 8 (sc,m) fp16 pairs */
    if (mode>=583 && mode<586) return 20; /* Q4_K r10 byte-int: 8 sc bytes + 8 m bytes + fp16 d/dmin */
    if (mode>=563 && mode<566) return 16; /* Q4_K r9 native-v2: 12B packed + fp16 d/dmin */
    if (mode==601 || mode==621) return 32; /* IQ4_XS fp32 tile-paced */
    if (mode==603 || mode==622) return 64; /* Q4_K fp32 tile-paced / tiled-r18 */
    if (mode>=500 && mode<503) return 32; /* IQ4_XS fp32 dl side-stream */
    if (mode>=550 && mode<553) return 64; /* Q4_K r6: fp32 d*sc (32B) + fp32 dmin*m*sum_qa (32B) */
    if (mode>=553 && mode<556) return 32; /* Q4_K r7 fp16 dv/ev pairs (16B->32B? no: 8 pairs x 4B = 32B) */
    if (mode==620) return 32; /* tiled Q4_0: fp32 scales in tile */
    if (mode==660) return 64; /* Q3_K tiled: 16 fp32 eff. scales/256 (2 per 32-col tile) */
    if (mode==661) return 32; /* Q3_K tiled exact-int: 16 sc bytes + d fp16 x8 tiles repeated = 32 B/256 equiv */
    if (mode>=543 && mode<546) return 32; /* Q4_0 r7 fp32 d side-stream */
    if (mode>=560 && mode<570) return 32; /* IQ2_XS r8: 16 fp16 db scales/256 */
    if (mode==710 || mode==712 || mode==713) return 32; /* IQ2_XS T160 (+diag kin): 16 fp16 db/256 */
    if (mode==711 || mode==714 || mode==715 || mode==718) return 10; /* IQ2_XS T138 (+diag kin): d 2B + 16 scale nibbles 8B per 256; mode718 IQ2_S rider (same) */
    if (mode==717) return 10; /* IQ2_XXS R-NIB4: d 2B + 8 embedded sub-scale bytes per 256 (tile-equiv accounting; tiled modes keep scales in-strip) */
    return 16; /* Q4_K r7 native (12B packed + d/dmin fp16), Q4_0 fp16, IQ fp16, Q8 */
}
static int full_staging_mode(uint32_t mode) {
    return mode==501 || mode==506 || mode==511 || mode==541 || mode==544 || mode==547 || mode==551 || mode==554 || mode==557 || mode==559 || mode==561 || mode==564 || mode==581 || mode==584 || (mode>=571 && mode<=579);
}
/* Round-14 packed-chunk modes: 590 = Q4pair packed full kernel,
   591 = packed DMA-only diag. DDR layout per thread segment is a
   sequence of packed chunks [payload chunk][scale chunk]; one DMA
   descriptor per chunk into a [payload|scales] VTCM slot, so the
   existing compute_rows_* see buf/sbuf exactly as in the 2-stream
   pipeline. Host packing in host_main.c (chunk_rows replicated). */
static int packed_mode(uint32_t mode) { return mode==590 || mode==591; }
/* Round-16 landA tile-paced full kernels: 600 Q8_0, 601 IQ4_XS(fp32dl),
   602 Q4pair, 603 Q4_K550-form. Native-packed tile-row buffer (host
   repack: per-thread segment of [payload tile][scale tile] units,
   tile=32 rows), ONE 1D descriptor per tile, depth=2 slots with
   32KiB-aligned stride, dmpoll-only pops, compute-paced pushes
   (push tile t+2 after compute(t) into its slot), no buffer touch.
   The 129.36-class streaming form of mode538, with compute. */
static int tile_mode(uint32_t mode) { return mode>=600 && mode<=603; }
/* tiled-lane modes: 620 Q4_0 fp32 scales, 621 IQ4_XS, 622 Q4_K,
   623 Q4_0 fp16 scales (KNOWN-BROKEN, see branch). 624 Q4_0 /
   625 IQ4_XS / 626 Q4_K fp16 scales (vcvt mask/rotate, host-permuted
   halves). Tile bytes: 620/621=640, 622=768, 623/624/625=576, 626=640.
   Q4_0: 627 pair-interleaved fp16 scales (576B/tile), 628 dedicated
   pair loop (same layout).
   IQ4_XS (FINAL): 640 (was 631) fp16-dl dedicated pair loop — opt-in
   flag M2_IQ4XS_FP16_DL, default OFF (509 -> 621 exact); 641 (was 632)
   exact-class fp32 dedicated pair loop (not adopted); 642 (was 630) DEAD
   generic pair-scales; 643 (was 629) DEAD generic fp16 + depth-4;
   644 (was 628) DEAD generic-loop fp16; 645 (was 627) DEAD depth-4.
   Q5_0 (assigned block 650-655): 650 fp16 dedicated-accum (HEADLINE,
   704B), 651 fp32 dedicated-accum (768B), 652 preload (DEAD), 653 fp16
   vcvt-seq generic (DEAD), 654 fp16 landA generic (DEAD), 655 fp32
   generic (DEAD). DEAD = retained for reference only.
   Q3_K (this round): 660 nibble payload + fp32 eff scales (768 B tile,
   192 B/256), 661 nibble payload + exact int8 sc[2]/row + fp16 d/row
   in tile (640 B tile, 160 B/256; d converted once per 256 super-block).
   Q4_K (block 680-685): 680 = dedicated
   branch-free Q4_K loop (winner; was local 629), 681 = generic
   interleaved-pair loop (was local 627, RETIRED). fp16 dv/ev INTERLEAVED
   IQ3_XXS (this round): 648 R-NIB4 dedicated loop (split strip,
   552B/tile-equiv; per-superblock 320B compact scales [d fp16 permuted
   64B | sub bytes 256B]; scale-law epilogue db=d*(0.5+sub)*0.5 in DSP).
   IQ3_S (this round): 649 R-NIB4 dedicated pair loop (split strip,
   536B/tile-equiv = 134 B/256; per-superblock 192B compact scales
   [d fp16 permuted 64B | packed scale bytes 128B]; scale-law epilogue
   db=d*(1+2*nibble), lo/hi nibble selected per 32-tile pair).
   pairs in a contiguous 640 B tile — one vcvt gives dv=lo / ev=hi, no
   mask/rotate split regions or temp copies. 626 generic fp16 epilogue
   also RETIRED from the flag path (kept direct-selectable for the record). */
/* IQ4_XS : 646 exact-class
   dedicated pair loop (552B/tile-equiv split strip; d fp16 +
   int8 (ls-32) on-DSP dl construction, pre-dot pipelined), explicit-
   select only -- alias 509 unchanged (621 default, 640 flag ON).
   IQ2_XS: 710 T160 fp16-db (640B/
   tile-equiv, 160 B/256, non-default research record -- keep-710
   decision) / 711 T138 exact-class (552B/tile-equiv,
   138 B/256, canonical of the pair), Design-B lo16/hi16 split with
   separate sa/sb scale epilogue; 712/714 compute-only diag kin
   (32 compute repeats/strip), 713/715 DMA-only diag kin
   (pop+touch, host VERDICT FAIL by design). Explicit-select only. */
/* Q4_1 (mode 682): exact-class
   dedicated pair loop, contiguous 768B tile [512 nib][fp32 dv@512]
   [fp32 ev@640], 192 B/256 transferred (payload 128, native 160),
   +ev epilogue. */
static int tiled_mode(uint32_t mode) { return (mode>=620 && mode<=628) || (mode>=640 && mode<=645) || mode==646 || mode==647 || mode==684 || mode==682 || mode==683 || (mode>=650 && mode<=655) || mode==670 || mode==660 || mode==661 || mode==680 || mode==681 || mode==665 || mode==666 || mode==663 || mode==664 || mode==667 || mode==668 || mode==686 || mode==687 || mode==705 || mode==648 || mode==649 || (mode>=690 && mode<=695) || (mode>=710 && mode<=715) || mode==702 || mode==700 || mode==701 || mode==703 || mode==718 || mode==717 || mode==730 || mode==731
#if defined(SC3_ACTB_B)
 || mode==734 || mode==735 || mode==736
#endif /* defined(SC3_ACTB_B) */
; } /* E3/W1: 730 Q4_K + 731 Q4_1 production static-coef forms (dedicated runs below) */ /* Wave2: +703 F8_E4M3 (dedicated tiled_703_run) */ /* iq2merge: +718 IQ2_S rider +717 IQ2_XXS (dedicated tiled_717_run) */ /* Q2_0pair: 705 (dedicated tiled_705_run) */ /* 700 F16 Class-E chunked-strip (dedicated tiled_700_run) */ /* 702 F32 chunked-strip (dedicated tiled_702_run; design note) */ /* 686 Q2_0 tiled */ /* +693-695 gyro remainder (696 probe NOT tiled_mode, untouched) */ /* 663 Q2_K tiled + 665 Q5_K tiled; +666 Q5_K fp16 (accepted, SIMQ5K 1.52x, KLD open) +664 Q2_K fp16 (gate overridden) +667 Q2_K exact int-accum +668 DIAGNOSTIC-ONLY diag kin */ /* IQ3: 648 IQ3_XXS tiled, 649 IQ3_S tiled (merge union) */ /* 660/661 Q3_K tiled */ /* 670 Q6_K tiled */ /* 680/681 Q4_K tiled */ /* 647 IQ4_NL tiled */ /* 684 MXFP4 tiled */ /* Q1_0: +687 (dedicated tiled_687_run) */ /* Wave2: +701 BF16 (dedicated tiled_701_run) */
static uint64_t tiled_act_per_kt(uint32_t mode) {
#if defined(SC3_ACTB_B)
    if (mode==734) return 1152ull; /* S-C3 ACTB M2: 628-B cls6 */
    if (mode==735) return 1280ull; /* S-C3 ACTB M2: 731-B cls7 */
    if (mode==736) return 1152ull; /* S-C3 ACTB M2: 670-B cls8 */
#endif /* defined(SC3_ACTB_B) */
    return ((mode==667)||(mode==730)||(mode==731))?1152ull:((mode==701||mode==702)?4096ull:((mode==700||mode==703)?2048ull:1024ull)); } /* Wave2: 703 splat f16 acts 2048B/kt (same as 700: 16 vecs/kt) */ /* 667 act 1152B/kt (8 broadcast vecs + vec8 asum16 pairs) */ /* merge-gate canonical act sizing (union of f32 tiled_act_bytes per-kt factor and f16 tiled_act_per_kt): 702 f32 splat 4096B/kt, 700 f16 splat 2048B/kt, shipped tiled int8 acts 1024B/kt. tiled_act_bytes(mode,K) below = (K/32)*tiled_act_per_kt(mode); 700/702 math unchanged vs branches. */ /* Wave2: 701 f32 splat acts 4096B/kt (701||702 arm; 700=2048, 702=4096, 703=2048 preserved) */
static uint64_t tiled_tile_bytes(uint32_t mode) {
    if (mode==700) return 2048ull; /* F16: 32 rows x 32 K fp16 = 2048B (512 B/256) */
    if (mode==701) return 2048ull; /* BF16: 32 rows x 32 K bf16 = 2048B (512 B/256) */
    if (mode==702) return 4096ull; /* F32: 32x32 f32 tile (vec k = 32 rows x f32), 1024 B/256 */
    if (mode==703) return 1024ull; /* F8_E4M3: 32 rows x 32 K u8 codes = 1024B (256 B/256) */
    if (mode>=690 && mode<=695) return 1152ull; /* gyro + remainder int8-expand: 1024B codes (8 vec) + 128B fp32 eff scales */
    if (mode==665) return 896ull; /* 665 Q5_K fp32 dv/ev (512 nib + 128 plane + 128 dv + 128 ev; 224 B/256) */
    if (mode==666) return 768ull; /* 666 Q5_K fp16 interleaved dv/ev (512 nib + 128 plane + 128 fp16 pairs; 192 B/256). Explicit-select non-default as an accepted fp16-class variant; SIMQ5K 1.52x margin recorded, KLD open */
    if (mode==730 || mode==731) return 768ull; /* E3/W1 production: 512 nib + fp32 dv @512 + fp32 static coef (dmin*m / m) @640, 192 B/256 transferred; asum32 in act vec8 */
    if (mode==682) return 768ull; /* Q4_1 exact fp32 dv/ev: 512 nib + 128 dv @512 + 128 ev @640 (192 B/256 transferred, payload 128, native 160) */
    if (mode==683) return 896ull; /* Q5_1 exact fp32 dv/ev: 512 nib + 128 plane @512 + 128 dv @640 + 128 ev @768 (224 B/256 transferred, payload 160, native 192; byte-identical tile offsets to 665). Host ppb=160 (DSP ppb_for unused on tiled path, 665-identical). */
    if (mode==670) return 896ull; /* 670=896B Q6_K tile (768B data + 128B fp16 dv) */
    if (mode==660) return 768ull; /* 660 Q3_K fp32 eff scales (192 B/256) */
    if (mode==661) return 640ull; /* 661 Q3_K exact int8 sc + fp16 d (160 B/256) */
    if (mode==667) return 384ull; /* q2kopt: 667 Q2_K exact int-accum, baseline tile geometry (336B nominal @384 padded stride; 96 B/256 transferred) */
    if (mode==664) return 512ull; /* q2kopt: 664 Q2_K fp16 interleaved dv/ev pairs (256 plane + 128 pairsA + 128 pairsB; 128 B/256) */
    if (mode==663 || mode==668) return 768ull; /* 663 Q2_K exact fp32 dv/ev (192 B/256); 668 diag kin shares 768B tile */
    if (mode==686) return 512ull; /* 686 Q2_0 exact fp32 dv/ev (256B plane + 128B dv + 128B ev; 128 B/256 transferred, native 72/256) */
    if (mode==705) return 384ull; /* 705 Q2_0 exact pair tile-equiv per 32-col tile (640B pair tile [512B plane][128B dv] + 128B asum64 broadcast-expanded side per 64 cols = 768B/2048 = 384B/32col; 96 B/256 transferred, native 72/256) */
    if (mode==687) return 256ull; /* Q1_0 exact fp32 dv (128B 1-bit plane + 128B dv; 64 B/256 transferred, native 36/256) */
    if (mode==646) return 552ull; /* 646 IQ4_XS split strip: 512B weights + 32B ls/kt + 8B d amortized = 552B/tile-equiv (138 B/256) */
    if (mode==647) return 576ull; /* 647 IQ4_NL 512B nibbles + 64B fp16 d = 144 B/256 native (explicit; mode>=623 fallback would also give 576) */
    if (mode==684) return 576ull; /* 684 MXFP4 512B nibbles + 64B fp16 HALF(e) = 144 B/256 transferred (136 native; explicit) */
    if (mode==710 || mode==712 || mode==713) return 640ull; /* IQ2_XS T160: 512B weights + 128B fp16 db scales/kt = 640B/tile-equiv (160 B/256) */
    if (mode==711 || mode==714 || mode==715 || mode==718) return 552ull; /* IQ2_XS T138: 512B weights + 32B scale-nibble/kt + 8B d amortized = 552B/tile-equiv (138 B/256); mode718 IQ2_S rider identical */
    if (mode==717) return 552ull; /* 717 IQ2_XXS R-NIB4 split strip (711-form): 512B weights + 32B sub-byte/kt + 8B d amortized = 552B/tile-equiv (138 B/256 transferred vs 66 native) */
    if (mode==648) return 552ull; /* 648 IQ3_XXS split strip: 512B weights + (320B scales/8 tiles) = 552B/tile-equiv (138 B/256) */
    if (mode==649) return 536ull; /* 649 IQ3_S split strip: 512B weights + (192B scales/8 tiles) = 536B/tile-equiv (134 B/256) */
    if (mode==622 || mode==655 || mode==651) return 768ull;
    if (mode==654 || mode==653 || mode==650 || mode==652) return 704ull;
    if (mode==626 || mode==641 || mode==645 || mode==680 || mode==681) return 640ull; /* Q4_K: 680 dedicated / 681 generic interleaved-pair, 640B tiles */
#if defined(SC3_ACTB_B)
    if (mode==734) return 576ull; /* S-C3 ACTB M2: 628-B Q4_0 */
    if (mode==735) return 768ull; /* S-C3 ACTB M2: 731-B Q4_1 */
    if (mode==736) return 896ull; /* S-C3 ACTB M2: 670-B Q6_K */
#endif /* defined(SC3_ACTB_B) */
    if (mode>=623) return 576ull;
    return 640ull;
} /* Q5_0: 655/651 fp32 scales 768B, 654/653/650/652 fp16 scales 704B packed; Q4_0 627/628 576B; IQ4_XS 640/642/643/644 576B, 641/645 640B */
/* tiled-act VTCM/DDR bytes. Shipped tiled modes stage int8 tiled acts
   (1024 B per 32-col tile); 702 stages f32 splat acts (4096 B per 32-col
   tile: one 128B splat vec per k). Cold-path helper (sizing/DMA enqueue). */
static uint64_t tiled_act_bytes(uint32_t mode, uint64_t K) { return (K/32ull)*tiled_act_per_kt(mode); } /* merge-gate canonical helper: (K/32)*per-kt (702:4096, 700:2048, else:1024) -- identical bytes to both branch helpers */
static uint64_t wbuf_bytes_for(uint32_t mode, uint64_t nb, uint32_t nrows, uint64_t ppb, uint64_t target, uint32_t depth) {
    if (mode==701) { uint64_t strip701 = (uint64_t)nb*8ull*2048ull; uint64_t chunk701 = strip701<131072ull?strip701:131072ull; uint64_t stride701 = ((chunk701+32767ull)/32768ull)*32768ull; return 2ull*stride701; } /* BF16 chunked strip: depth-2 ring of <=128KiB K-chunks (64 tiles), accumulator persists across chunks (700 arm cloned; full-K strip would be 512KiB/slot at K8192) */
    if (mode==700) { uint64_t strip700 = (uint64_t)nb*8ull*2048ull; uint64_t chunk700 = strip700<131072ull?strip700:131072ull; uint64_t stride700 = ((chunk700+32767ull)/32768ull)*32768ull; return 2ull*stride700; } /* F16 chunked strip: depth-2 ring of <=128KiB K-chunks (64 tiles), accumulator persists across chunks; full-K strip would be 512KiB/slot at K8192 (8MiB VTCM saturating) */
    if (mode==702) { /* F32 chunked strip (design note): full-K strip would be 1 MiB/thread-slot-set at K8192 (depth2 x nth8 = 16 MiB > VTCM); DMA fixed 128 KiB K-chunks (32 tiles), accumulator persists across chunks. Slot stride = round32K(chunk bytes). */ uint64_t nkt = nb*8ull; uint64_t ct = nkt<32ull?nkt:32ull; uint64_t cbytes = ct*4096ull; uint64_t stride = ((cbytes+32767ull)/32768ull)*32768ull; return 2ull*stride; }
    if (mode==703) { uint64_t strip703 = (uint64_t)nb*8ull*1024ull; uint64_t chunk703 = strip703<131072ull?strip703:131072ull; uint64_t stride703 = ((chunk703+32767ull)/32768ull)*32768ull; return 2ull*stride703; } /* F8_E4M3 chunked strip: depth-2 ring of <=128KiB K-chunks (128 tiles), accumulator persists across chunks (700 form) */
    if (tiled_mode(mode)) { uint64_t strip = (uint64_t)nb*8ull*tiled_tile_bytes(mode); uint64_t stride = ((strip+32767ull)/32768ull)*32768ull; uint64_t tdepth = (mode==645||mode==643)?4ull:2ull; /* pace-fix: NO +128B slack for any tiled mode. The r20-Q5 R3 slack (added in a3edf29 for ALL tiled modes) shifts every thread's VTCM slot/act layout by 128B and collapses tiled pace ~30% (micro-mechanism inferred; measured: removing it restores 621 101.2/628 111.2/650 ~106-110 payload, paired ~0.9-1.0; with slack scoped to Q5 only, 650 stayed at 78.7). */
        return tdepth*stride; } /* tiled strip slots; IQ: 643/645 depth-4 (DEAD). slack removed for ALL tiled modes incl. 704B Q5 (650/652/653/654): the R3 final-tile scale-load overread (<=64B past strip end when strip_bytes is an exact 32KiB multiple) lands in mapped VTCM (next-slot padding / act region) and only discarded lanes beyond the 64B of fp16 scales are read -- verified identical 650 signature at K=16384 with/without slack (an unpublished log). */
    if (tile_mode(mode)) { uint64_t unit = 32ull*nb*(ppb+sb_for(mode)); uint64_t stride = ((unit+32767ull)/32768ull)*32768ull; return 2ull*stride; }
    if (full_staging_mode(mode)) return (uint64_t)nrows*nb*ppb; /* full staging */
    if (packed_mode(mode)) return (uint64_t)depth*(uint64_t)chunk_rows_for_t(nb,nrows,ppb,target)*nb*(ppb+sb_for(mode)); /* packed slots hold payload+scales */
    return (uint64_t)depth*(uint64_t)chunk_rows_for_t(nb,nrows,ppb,target)*nb*ppb;
}
static uint64_t sbuf_bytes_for(uint32_t mode, uint64_t nb, uint32_t nrows, uint64_t ppb, uint64_t target, uint32_t depth) {
    if (tile_mode(mode) || tiled_mode(mode)) return 0; /* scales live inside the tile slots */
    if (packed_mode(mode)) return 0; /* scales live inside the packed W slots */
    if (full_staging_mode(mode)) return (uint64_t)nrows*nb*sb_for(mode);
    return (uint64_t)depth*(uint64_t)chunk_rows_for_t(nb,nrows,ppb,target)*nb*sb_for(mode);
}

/* ===== inline helpers (m2_impl.c:460-573 verbatim minus PRUNED) ===== */
/* Round-2 v3 in-register scale construction (see make_dl below). */
typedef uint16_t u16a __attribute__((aligned(1),may_alias));
typedef uint32_t u32a __attribute__((aligned(1),may_alias));
/* Round-2 v4 epilogue scale construction:
   PURE vector from one vector header load. Every scalar-touching variant
   measured 2.6-6 GB/s (vsplat CVI_VX_LATE ~230 cyc/block; scalar hdr load
   feeding vector ops ~70 cyc/block; scalar compute+store ~600 cyc/block)
   while a stubbed make_dl ran 81 GB/s, so v4 keeps the header entirely
   in the vector domain. fp16_to_f32_bl above is now unused (kept out of
   the hot path; v4 converts d with vcvt). No VTCM table, no build pass. */
/* Round-3 scale side-stream: mask keeping fp32 lanes 0..7 (the 8 group
   dl values), zeroing lanes 8..31 (which in the compact 32 B/block stream
   hold the NEXT blocks' dl values loaded by the same 128 B vector load). */
/* Round-4: vcvt_sf_hf pair splits halves even->lo, odd->hi (measured via
   diag dump: lo lanes = halves 0,2,4.., hi lanes = halves 1,3,5..).
   Repack group order is [g0,g2,g4,g6,g1,g3,g5,g7] in dot lanes0..7, so
   dl lanes0..7 = [lo0..lo3, hi0..hi3]: vand lo/hi to lanes0..3, rotate
   hi left 4 lanes, vor. Ops: vcvt+2*vand+ror+vor = 5 (vmpy in caller). */
/* Round-3 fp32 dl mask: keep lanes 0..7 (8 group dl values). */
/* Round-19: 32 sequential fp16 scales in the first 64 B of a 128 B load
   (upper halves are next-tile bytes, discarded by mask). vcvt splits
   even halves->lo, odd halves->hi (measured r3/r4). Host packs halves
   permuted [s0,s16,s1,s17,...] so lo lanes0..15 = s0..s15 and hi
   lanes0..15 = s16..s31; vor(vand(lo,M16), vror(vand(hi,M16),64B))
   reassembles sequential order. Ops: vcvt+2*vand+ror+vor = 5. */
static inline HVX_Vector fp16x32seq_to_fp32(HVX_Vector raw, HVX_Vector maskLo16W) {
    HVX_VectorPair pr = Q6_Wsf_vcvt_Vhf(raw);
    return Q6_V_vor_VV(Q6_V_vand_VV(Q6_V_lo_W(pr), maskLo16W), (HVX_Vector)Q6_V_vror_VR(Q6_V_vand_VV(Q6_V_hi_W(pr), maskLo16W), 64));
}
/* Q6_K (mode670) group unpack, baseline tile layout: vlo holds two
   groups' lo nibbles (lo nibble = even group, hi nibble = odd group),
   vhi holds four groups' hi 2-bit fields (field t at bits 2t). Returns
   signed bytes (u-32), byte lanes = (row, col-in-group-of-4). Ops:
   lo extract 1 + hi shift (0 if t==0) + vand + vasl<<4 + vor + vsub = 5-6;
   the vasl is word-wise but the pre-mask to 0x03 makes carries zero, so
   it is bytewise <<4 (same idiom as baseline unpack_q6_k_group). */
static inline __attribute__((always_inline)) HVX_Vector q6k_unpack_group(HVX_Vector vlo, HVX_Vector vhi, int odd, int t, HVX_Vector mask0F, HVX_Vector mask03, HVX_Vector i32v) {
    HVX_Vector lo = odd ? Q6_Vub_vlsr_VubR(vlo, 4) : Q6_V_vand_VV(vlo, mask0F);
    HVX_Vector hi = t ? Q6_Vub_vlsr_VubR(vhi, 2*t) : vhi;
    hi = Q6_Vw_vasl_VwR(Q6_V_vand_VV(hi, mask03), 4);
    return Q6_Vb_vsub_VbVb(Q6_V_vor_VV(lo, hi), i32v);
}
/* Round-20 (628): one 32x32 Q4_0 tile, arithmetic decode, fp32 scale vector
   supplied by caller. vacc-in/out. Used twice per kt pair by the 628 loop. */
static inline HVX_Vector tiled_q40_tile(const HVX_Vector *wp, const HVX_Vector *ap, HVX_Vector ssc, HVX_Vector vacc,
                                        HVX_Vector mask0F, HVX_Vector eightB, HVX_Vector zero) {
    HVX_Vector s0 = zero, s1 = zero;
    #pragma unroll
    for (int i=0;i<4;i++) {
        HVX_Vector v = wp[i];
        HVX_Vector W0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(v, mask0F), eightB);
        HVX_Vector W1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(v, 4), eightB);
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    HVX_Vector vsum = Q6_Vw_vadd_VwVw(s0, s1);
    return Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vsum), ssc));
}
/* Q4_1 (mode682): one 32x32 tile, unsigned nibble decode (vand/vlsr,
   622/680 form -- drop tiled_q40_tile's vsub8 centering), fp32 dv/ev
   supplied by caller, +ev epilogue (622 form, sign flipped:
   vacc += vsf*dv + ev). Used twice per kt pair by tiled_682_run. */
static inline HVX_Vector tiled_q41_tile(const HVX_Vector *wp, const HVX_Vector *ap, HVX_Vector dv, HVX_Vector ev, HVX_Vector vacc,
                                        HVX_Vector mask0F, HVX_Vector zero) {
    HVX_Vector s0 = zero, s1 = zero;
    #pragma unroll
    for (int i=0;i<4;i++) {
        HVX_Vector v = wp[i];
        HVX_Vector W0 = Q6_V_vand_VV(v, mask0F);
        HVX_Vector W1 = Q6_Vub_vlsr_VubR(v, 4);
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    HVX_Vector vsum = Q6_Vw_vadd_VwVw(s0, s1);
    return Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vsum), dv), ev));
}
/* E3/W1 production Q4_1 (mode731): tiled_q41_tile twin where the @640
   vector is the STATIC coef m (not host-folded ev=m*asum): epilogue term
   ev = coef * (float)asum32(ap[8] vec8 int32 splat). Same two fp32
   roundings as host-folded ev -> bit-identical per-tile terms (sim). */
static inline HVX_Vector tiled_q41p_tile(const HVX_Vector *wp, const HVX_Vector *ap, HVX_Vector dv, HVX_Vector coef, HVX_Vector vacc,
                                        HVX_Vector mask0F, HVX_Vector zero) {
    HVX_Vector s0 = zero, s1 = zero;
    #pragma unroll
    for (int i=0;i<4;i++) {
        HVX_Vector v = wp[i];
        HVX_Vector W0 = Q6_V_vand_VV(v, mask0F);
        HVX_Vector W1 = Q6_Vub_vlsr_VubR(v, 4);
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    HVX_Vector vsum = Q6_Vw_vadd_VwVw(s0, s1);
    HVX_Vector ev = Q6_Vsf_vmpy_VsfVsf(coef, Q6_Vsf_equals_Vw(ap[8]));
    return Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vsum), dv), ev));
}

/* ===== tiled tables pulled ahead (m2_impl.c:877-887, 1182-1200, 1648-1652 verbatim) ===== */
static const int32_t __attribute__((aligned(128))) c_eightB[32] = {
    0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,
    0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,
    0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,
    0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,0x08080808,0x08080808 };
/* Q3_K: centred value = q_u(0..7) - 4 (byte splat 4). */
static const int32_t __attribute__((aligned(128))) c_fourB[32] = {
    0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,
    0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,
    0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,
    0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,0x04040404,0x04040404 };
static const uint8_t __attribute__((aligned(128))) iq2_lut[128] = {
    0xD5,0,0xE7,0,0xF8,0,0x08,0,0x19,0,0x2B,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0 };
/* IQ2_XS T138 (mode 711) scale-factor LUT for vlut32_VbVbI (index-0
   even-byte layout as iq2_lut): entry n (0..15) = 2n+1, the odd integer
   with db = d*(2n+1)/8. Factor bytes 1..31 are positive signed bytes, so
   the Wh_vunpack_Vb chain sign-extends them losslessly. */
static const uint8_t __attribute__((aligned(128))) iq2fac_lut[128] = {
    1,0,3,0,5,0,7,0,9,0,11,0,13,0,15,0,
    17,0,19,0,21,0,23,0,25,0,27,0,29,0,31,0 };
/* fp32 0.125 splat words (1/8) for the 711 per-block dvec prescale. */
static const int32_t __attribute__((aligned(128))) c_eighthW[32] = {
    0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,
    0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,
    0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,
    0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000,0x3E000000 };
static const int32_t __attribute__((aligned(128))) c_maskLo16W[32] = {
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0 };
static const uint8_t __attribute__((aligned(128))) c_03b[128] = {
    3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
    3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
    3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
    3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3 };

/* ===== tiled accum helpers (m2_impl.c:574-690 verbatim) ===== */
/* IQ3 R-NIB4 tile dot (648 front-end, factored for the 649 pair
   loop): vlut32-decode both nibbles of the 4 weight vectors with the
   caller's signed LUT, vrmpyacc against the 8 broadcast act vectors,
   return the int32 lane sum s0+s1 (rows 0..31 in lanes). */
static inline HVX_Vector iq3_rnib_tile_sum(const HVX_Vector *wp, const HVX_Vector *ap, HVX_Vector lut, HVX_Vector mask0F, HVX_Vector zero) {
    HVX_Vector s0 = zero, s1 = zero;
    #pragma unroll
    for (int i=0;i<4;i++) {
        HVX_Vector v = wp[i];
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v, mask0F), lut, 0), ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v, 4), lut, 0), ap[2*i+1]);
    }
    return Q6_Vw_vadd_VwVw(s0, s1);
}
/* Round-20 Q5_0 (landA hvx_q5_0_or_neg verbatim idiom): OR 0xF0 into a
   nibble byte where plane flag j is set (5th bit clear), giving signed
   code-16 (-16..15) directly: hb=0 -> lo|0xF0 = lo-16, hb=1 -> lo. */
static inline HVX_Vector hvx_q5_0_or_neg(HVX_Vector v, HVX_Vector plane, int j) {
    HVX_VectorPred q = Q6_Q_vand_VR(plane, (int32_t)(0x01010101u << (uint32_t)j));
    return Q6_V_vandor_VQR(v, q, (int32_t)0xF0F0F0F0u);
}
/* Q5_K (baseline hvx_q5k_or_hibit idiom): OR 0x10 into a nibble byte
   where plane flag j is set (5th bit SET, polarity flipped vs Q5_0),
   giving unsigned code 0..31 directly. No centering (ev carries -min). */
static inline HVX_Vector hvx_q5k_or_hibit(HVX_Vector v, HVX_Vector plane, int j) {
    HVX_VectorPred q = Q6_Q_vand_VR(plane, (int32_t)(0x01010101u << (uint32_t)j));
    return Q6_V_vandor_VQR(v, q, (int32_t)0x10101010u);
}
static inline HVX_Vector load128u_q5(const void *p) { HVX_Vector v; memcpy(&v, p, 128); return v; } /* packed 704B tiles: may be 64B-misaligned on odd kt */
/* dedicated Q5 accumulators (landA accum_q5_0_32x1 form, small function
   for register allocation; modes 650 packed/fp16, 651 aligned/fp32). */
/* Q5_K dedicated accumulator: clone of accum_q5_0_32x1_aligned with
   hvx_q5k_or_hibit (OR 0x10). Tiles are 128B-aligned (896/768B), so
   plain aligned vector loads wp[0..4] (plane=wp[4]) — no packed loads. */
static inline HVX_Vector accum_q5k_32x1_aligned(const HVX_Vector *wp, const HVX_Vector *ap) {
    HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector vplane = wp[4];
    #pragma unroll
    for (int i=0;i<4;i++) {
        HVX_Vector vsrc = wp[i];
        HVX_Vector W0 = hvx_q5k_or_hibit(Q6_V_vand_VV(vsrc, mask_h4), vplane, 2*i);
        HVX_Vector W1 = hvx_q5k_or_hibit(Q6_Vub_vlsr_VubR(vsrc, 4), vplane, 2*i+1);
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    return Q6_Vw_vadd_VwVw(s0, s1);
}
/* Q5_1 (mode683): hvx_q51_or_hibit + accumulator CLONED from the
   hvx_q5k_or_hibit / accum_q5k_32x1_aligned forms above (NOT a mode
   branch inside the 665 loop/helper; 665 code untouched). OR 0x10 into a
   nibble byte where plane flag j is set (5th bit SET, polarity flipped
   vs Q5_0), giving unsigned codes 0..31 directly. No centering, no
   vsub (the +m term is carried by ev in tiled_683_run). */
static inline HVX_Vector hvx_q51_or_hibit(HVX_Vector v, HVX_Vector plane, int j) {
    HVX_VectorPred q = Q6_Q_vand_VR(plane, (int32_t)(0x01010101u << (uint32_t)j));
    return Q6_V_vandor_VQR(v, q, (int32_t)0x10101010u);
}
static inline HVX_Vector accum_q51_32x1_aligned(const HVX_Vector *wp, const HVX_Vector *ap) {
    HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector vplane = wp[4];
    #pragma unroll
    for (int i=0;i<4;i++) {
        HVX_Vector vsrc = wp[i];
        HVX_Vector W0 = hvx_q51_or_hibit(Q6_V_vand_VV(vsrc, mask_h4), vplane, 2*i);
        HVX_Vector W1 = hvx_q51_or_hibit(Q6_Vub_vlsr_VubR(vsrc, 4), vplane, 2*i+1);
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    return Q6_Vw_vadd_VwVw(s0, s1);
}
static inline HVX_Vector accum_q5_0_32x1_packed(const uint8_t *tile, const HVX_Vector *ap) {
    HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector vplane = load128u_q5(tile+512);
    #pragma unroll
    for (int i=0;i<4;i++) {
        HVX_Vector vsrc = load128u_q5(tile+(uint64_t)i*128ull);
        HVX_Vector W0 = hvx_q5_0_or_neg(Q6_V_vand_VV(vsrc, mask_h4), vplane, 2*i);
        HVX_Vector W1 = hvx_q5_0_or_neg(Q6_Vub_vlsr_VubR(vsrc, 4), vplane, 2*i+1);
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    return Q6_Vw_vadd_VwVw(s0, s1);
}
/* 652 DEAD (preload variant, no consistent paired gain over 650): packed accum with all weight/plane loads issued before decode. */
static inline HVX_Vector accum_q5_0_32x1_packed_pre(const uint8_t *tile, const HVX_Vector *ap) {
    HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector wv[4];
    for (int i=0;i<4;i++) wv[i] = load128u_q5(tile+(uint64_t)i*128ull);
    HVX_Vector vplane = load128u_q5(tile+512);
    #pragma unroll
    for (int i=0;i<4;i++) {
        HVX_Vector vsrc = wv[i];
        HVX_Vector W0 = hvx_q5_0_or_neg(Q6_V_vand_VV(vsrc, mask_h4), vplane, 2*i);
        HVX_Vector W1 = hvx_q5_0_or_neg(Q6_Vub_vlsr_VubR(vsrc, 4), vplane, 2*i+1);
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    return Q6_Vw_vadd_VwVw(s0, s1);
}
static inline HVX_Vector accum_q5_0_32x1_aligned(const HVX_Vector *wp, const HVX_Vector *ap) {
    HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector vplane = wp[4];
    #pragma unroll
    for (int i=0;i<4;i++) {
        HVX_Vector vsrc = wp[i];
        HVX_Vector W0 = hvx_q5_0_or_neg(Q6_V_vand_VV(vsrc, mask_h4), vplane, 2*i);
        HVX_Vector W1 = hvx_q5_0_or_neg(Q6_Vub_vlsr_VubR(vsrc, 4), vplane, 2*i+1);
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    return Q6_Vw_vadd_VwVw(s0, s1);
}

/* ===== ub8_to_sf_vunpack (m2_impl.c:1587-1591 verbatim) ===== */
static inline HVX_Vector ub8_to_sf_vunpack(HVX_Vector bv) {
    HVX_VectorPair p16 = Q6_Wuh_vunpack_Vub(bv);
    HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
    return Q6_Vsf_equals_Vw(Q6_V_lo_W(p32));
}

/* ===== TILED_STRIP macros (m2_impl.c:1960-2090; static dropped for export) ===== */
/* ===== pace-fix: tiled modes factored out of gemv_worker =====
   Round-21 audit: merging modes 650-655 (a3edf29) into the single
   huge gemv_worker collapsed every tiled mode in the merged main
   binary (621 payload -52%, 622 -47%, dedicated 628/640/680 -21..31%)
   while the 510 control (separate compute_rows_* helpers) held pace.
   Diagnosis (bisect-proven introducing commit, mechanism inferred):
   whole-function register allocation/scheduling sensitivity of the
   one giant worker to added live values/branches in the generic
   tiled loop. Fix: each tiled mode family below is a separate
   static __attribute__((noinline)) strip-loop function with its own
   register allocation; gemv_worker only dispatches by mode.
   Arithmetic is byte-identical to the pre-fix branches (same ops,
   same order, same strip/DMA machinery) -- no algorithmic or output
   change; only the function boundaries moved. Acceptance modes
   (620/621/622/627/628/640/641/650/651/660/661/670/680/681) get
   branch-free per-mode bodies; retained DEAD/retired generic modes
   (624-626, 642-645, 652-655) share three grouped helpers with their
   original uniform mode branches (623/627 are exceptions: verbatim
   generic bodies, see their comment). TILED_STRIP_OPEN/CLOSE factored
   the shared strip skeleton (depth-2 slots, dmpoll pop, push-next
   after compute) so the per-mode bodies differ only in tile compute.
   Modes 623 (known-broken inf/NaN) and 627 (negative control) keep
   their exact pre-fix bodies/logic, signatures included. */
#define TILED_STRIP_OPEN(fname, depth_expr) \
    __attribute__((noinline)) int fname(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows) { \
        const HVX_Vector mask0F __attribute__((unused)) = Q6_Vb_vsplat_R(0x0F); \
        const HVX_Vector one16 __attribute__((unused)) = Q6_Vh_vsplat_R(0x3C00); \
        const HVX_Vector lut __attribute__((unused)) = *(const HVX_Vector *)iq4nl_lut; \
        const HVX_Vector zero = Q6_V_vzero(); \
        const HVX_Vector eightB __attribute__((unused)) = *(const HVX_Vector *)c_eightB; \
        const HVX_Vector fourB __attribute__((unused)) = *(const HVX_Vector *)c_fourB; \
        const HVX_Vector f32_32 __attribute__((unused)) = Q6_V_vsplat_R(0x42000000); \
        const HVX_Vector maskLo16W __attribute__((unused)) = *(const HVX_Vector *)c_maskLo16W; \
        const HVX_Vector mask03b __attribute__((unused)) = *(const HVX_Vector *)c_03b; \
        const HVX_Vector q6_i32 __attribute__((unused)) = Q6_Vb_vsplat_R(32); \
        const HVX_Vector q6_onehf __attribute__((unused)) = Q6_Vh_vsplat_R(0x3C00); \
        const uint64_t nkt = w->K/32; \
        const uint64_t tiled_tb = tiled_tile_bytes(w->mode); \
        const uint64_t strip_bytes = nkt*tiled_tb; \
        const uint64_t tstride = ((strip_bytes+32767ull)/32768ull)*32768ull; \
        const uint64_t ntiles = ((uint64_t)nrows+31ull)/32ull; \
        const uint64_t seglen = ntiles*strip_bytes; \
        const uint64_t segbase = (uint64_t)w->tidx*seglen; \
        const uint64_t total_strips = (uint64_t)w->reps*ntiles; \
        uint8_t *tslots = myW; \
        const int tdepth = (depth_expr); \
        int tbad = 0; uint64_t pushed = 0; \
        while (pushed<total_strips && pushed<(uint64_t)tdepth && !tbad) { \
            uint64_t off = (pushed%ntiles)*strip_bytes; \
            if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots+(pushed%(uint64_t)tdepth)*tstride),(dma_addr_t)(uintptr_t)(w->ddr+segbase+off),(size_t)strip_bytes)) tbad=2; else pushed++; \
        } \
        for (uint64_t sidx=0; sidx<total_strips && !tbad; sidx++) { \
            { volatile dma_descriptor_2d *d = &r->desc[r->pop_idx]; while (!d->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; } \
            uint8_t *slot = tslots + (sidx%(uint64_t)tdepth)*tstride; \
            uint32_t ti = (uint32_t)(sidx%ntiles); uint32_t r0 = ti*32; \
            uint32_t cnt = nrows-r0<32?(nrows-r0):32; \
            HVX_Vector vacc = zero; \
            HVX_Vector sc_hi_saved __attribute__((unused)) = zero; \
            HVX_Vector ssc_next __attribute__((unused)) = zero; \
            HVX_Vector q3_dvec __attribute__((unused)) = zero; uint64_t q3_sb __attribute__((unused)) = ~(uint64_t)0; \
            for (uint64_t kt=0; kt<nkt; kt++) { \
                const uint8_t *tile = slot + kt*tiled_tb; \
                const HVX_Vector *wp __attribute__((unused)) = (const HVX_Vector *)(((w->mode>=624 && w->mode<=626) || w->mode==642 || w->mode==643 || w->mode==644)?(slot + kt*512ull):tile); \
                const HVX_Vector *ap = (const HVX_Vector *)(act_lo + kt*1024);
#define TILED_STRIP_CLOSE \
            } \
            if (cnt==32) { memcpy(oV+r0, &vacc, 128); } \
            else { memcpy(vtmp, &vacc, 128); for (uint32_t j=0;j<cnt;j++) oV[r0+j] = ((float *)vtmp)[j]; } \
            if (pushed<total_strips) { \
                uint64_t off = (pushed%ntiles)*strip_bytes; \
                if (!gg_push(r,(dma_addr_t)(uintptr_t)slot,(dma_addr_t)(uintptr_t)(w->ddr+segbase+off),(size_t)strip_bytes)) tbad=2; else pushed++; \
            } \
        } \
        return tbad; \
    }
/* pace-fix v2: constants as PARAMETERS (compute_rows_* pattern).
   Disasm of v1 helpers showed the allocator spilling lut/mask0F/zero to
   frame slots and reloading them per tile (vmem(r29+#k) x16-24/loop vs 0
   in healthy loops) -- rematerializable locals were not kept resident.
   Params arrive in vector regs and are callee-saved by the allocator.
   623/627 above keep the load-locals macro: their verbatim bodies must
   compile exactly as baseline (broken-mode exact-output preservation). */
/* pace-fix v3 (OPEN_P/CLOSE_P): call-free hot helpers. v2 (params)
   still spilled constants per tile: the strip loop contained calls
   (__hexagon_umoddi3 for %ntiles, memcpy tail store, tiled_tile_bytes at
   entry), and the allocator spilled HVX constants to frame slots and
   reloaded them in the kt loop (vmem(r29+#k), 16-24/loop vs 0 in healthy
   loops and in call-free compute_rows_q8). v3: tiled_tb is a parameter,
   tile/push offsets are incremental counters (no modulo), tail store is
   a direct HVX store. No calls remain in the hot helpers (gg_push/pop
   are inline asm). 623/627 keep the v1 macro above, untouched. */
#define TILED_STRIP_OPEN_P(fname, depth_expr) \
    __attribute__((noinline)) int fname(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) { \
        const uint64_t nkt = w->K/32; \
        const uint64_t strip_bytes = nkt*tiled_tb; \
        const uint64_t tstride = ((strip_bytes+32767ull)/32768ull)*32768ull; \
        const uint64_t ntiles = ((uint64_t)nrows+31ull)/32ull; \
        const uint64_t seglen = ntiles*strip_bytes; \
        const uint64_t segbase = (uint64_t)w->tidx*seglen; \
        const uint64_t total_strips = (uint64_t)w->reps*ntiles; \
        uint8_t *tslots = myW; \
        const int tdepth = (depth_expr); \
        int tbad = 0; uint64_t pushed = 0; uint64_t push_off = 0; uint64_t ti_ctr = 0; \
        while (pushed<total_strips && pushed<(uint64_t)tdepth && !tbad) { \
            if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots+(pushed%(uint64_t)tdepth)*tstride),(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; } \
        } \
        for (uint64_t sidx=0; sidx<total_strips && !tbad; sidx++) { \
            { volatile dma_descriptor_2d *d = &r->desc[r->pop_idx]; while (!d->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; } \
            uint8_t *slot = tslots + (sidx%(uint64_t)tdepth)*tstride; \
            uint32_t ti = (uint32_t)ti_ctr; ti_ctr++; if (ti_ctr>=ntiles) ti_ctr=0; \
            uint32_t r0 = ti*32; \
            uint32_t cnt = nrows-r0<32?(nrows-r0):32; \
            HVX_Vector vacc = zero; \
            HVX_Vector sc_hi_saved __attribute__((unused)) = zero; \
            HVX_Vector ssc_next __attribute__((unused)) = zero; \
            HVX_Vector q3_dvec __attribute__((unused)) = zero; uint64_t q3_sb __attribute__((unused)) = ~(uint64_t)0; \
            for (uint64_t kt=0; kt<nkt; kt++) { \
                const uint8_t *tile = slot + kt*tiled_tb; \
                const HVX_Vector *wp __attribute__((unused)) = (const HVX_Vector *)(((w->mode>=624 && w->mode<=626) || w->mode==642 || w->mode==643 || w->mode==644)?(slot + kt*512ull):tile); \
                const HVX_Vector *ap = (const HVX_Vector *)(act_lo + kt*1024);
#define TILED_STRIP_CLOSE_P \
            } \
            if (cnt==32) { *(HVX_Vector *)(oV+r0) = vacc; } \
            else { *(HVX_Vector *)vtmp = vacc; for (uint32_t j=0;j<cnt;j++) oV[r0+j] = ((float *)vtmp)[j]; } \
            if (pushed<total_strips) { \
                if (!gg_push(r,(dma_addr_t)(uintptr_t)slot,(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; } \
            } \
        } \
        return tbad; \
    }


/* S-C1 WP-A3: the elementwise epilogue primitives (elem_hvx.h) are
   consumed by the fused oV-stores in tiled_628_run/tiled_702_run below
   and by the w2_prep_rmsnorm_fold entry after w2_actprep_mode732. The
   include sits HERE (after the c_maskLo16W table) so the pre-existing
   excess-initializer warning keeps its shipped line (430) untouched. */
#include "elem_hvx.h"

/* ===== tiled_*_run kernels + W2 mode732 (m2_impl.c:2091-5129 verbatim; static dropped for export) ===== */
__attribute__((noinline)) int tiled_628_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)lut;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    /* Round-20 dedicated pair loop for 627's layout (pair-interleaved
       fp16 scales, split strip 576B/tile): ONE load+vcvt per kt pair,
       lo_W consumed by tile 2p and hi_W by tile 2p+1 INSIDE the pair
       iteration — no kt&1 branch, no cross-iteration live register
       (627 measured -23% payload vs 620; this isolates branch/liveness
       from vcvt throughput). Strip/DMA machinery identical to 620.
       PRECONDITION (review F5): nkt=K/32 must be EVEN — the pair
       loop p<nkt/2 would silently drop an odd last tile. Guaranteed
       via the shipped host path by its K%256 guard (nkt%8==0,
       host_main.c); a direct DSP call with odd nkt is unsupported. */
    const uint64_t nkt = w->K/32;
    const uint64_t strip_bytes = nkt*tiled_tb;
    const uint64_t tstride = ((strip_bytes+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen = ntiles*strip_bytes;
    const uint64_t segbase = (uint64_t)w->tidx*seglen;
    const uint64_t total_strips = (uint64_t)w->reps*ntiles;
    uint8_t *tslots = myW;
    int tbad = 0; uint64_t pushed = 0; uint64_t push_off = 0; uint64_t ti_ctr = 0;
    while (pushed<total_strips && pushed<2 && !tbad) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots+(pushed%2)*tstride),(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
    }
    for (uint64_t sidx=0; sidx<total_strips && !tbad; sidx++) {
        { volatile dma_descriptor_2d *d = &r->desc[r->pop_idx]; uint64_t a0_wt0 = w->a0_timing_on ? HAP_perf_get_qtimer_count() : 0; while (!d->done) { gg_dmpoll(); } if (w->a0_timing_on) { w->a0_inner_dma_wait_ticks += HAP_perf_get_qtimer_count() - a0_wt0; w->a0_inner_dma_waits++; } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot = tslots + (sidx%2)*tstride;
        uint32_t ti = (uint32_t)ti_ctr; ti_ctr++; if (ti_ctr>=ntiles) ti_ctr=0; uint32_t r0 = ti*32;
        uint32_t cnt = nrows-r0<32?(nrows-r0):32;
        HVX_Vector vacc = zero;
        for (uint64_t p=0; p<nkt/2; p++) {
            HVX_VectorPair pr = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(slot + nkt*512ull + p*128ull));
            vacc = tiled_q40_tile((const HVX_Vector *)(slot + (2*p)*512ull), (const HVX_Vector *)(act_lo + (2*p)*1024ull), Q6_V_lo_W(pr), vacc, mask0F, eightB, zero);
            vacc = tiled_q40_tile((const HVX_Vector *)(slot + (2*p+1)*512ull), (const HVX_Vector *)(act_lo + (2*p+1)*1024ull), Q6_V_hi_W(pr), vacc, mask0F, eightB, zero);
        }
        /* S-C1 WP-A3 W6 in-body epilogue at the oV store (resid_mode 0
           is the shipped store, byte-identical). NOTE nit R2 arg order:
           unscaled helper takes (vacc, resid); scaled helper takes
           (resid, vacc, scale) -- reversed. cnt<32 tails go through
           vtmp with the same fold applied per element. */
        if (cnt==32) { if (w->resid_mode==1) vacc = elem_epilogue_add_resid_vacc(vacc, w->resid + r0); else if (w->resid_mode==2) vacc = elem_epilogue_resid_plus_scaled(w->resid + r0, vacc, w->resid_scale); *(HVX_Vector *)(oV+r0) = vacc; }
        else { *(HVX_Vector *)vtmp = vacc; for (uint32_t j=0;j<cnt;j++) { float vv=((float *)vtmp)[j]; if (w->resid_mode==1) oV[r0+j] = vv + w->resid[r0+j]; else if (w->resid_mode==2) { volatile float prod = w->resid_scale*vv; oV[r0+j] = w->resid[r0+j] + prod; } else oV[r0+j] = vv; } }
        if (pushed<total_strips) {

            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot,(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
        }
    }
    return tbad;
}

/* Q4_1 (mode682) dedicated loop, cloned from tiled_628_run above
   (628 pair-loop driver in pace-fix v3 form: constants-as-params,
   incremental push/ti counters, HVX tail store, depth-2 dmpoll strips,
   dispatch once per worker -- NOT in gemv_worker's generic tiled loop).
   Divergence from 628: tile is CONTIGUOUS 768B
   [512B nibbles][fp32 dv @+512][fp32 ev @+640], not 628's split layout --
   exact fp32 dv/ev has no vcvt to amortize over a kt pair, and 768B tiles
   are 128B-aligned by construction (680/665 lesson). The pair driver
   (tiled_q41_tile consumed for tiles 2p/2p+1, no cross-iteration live
   scale register) is retained. PRECONDITION (628 F5 form): nkt=K/32 must
   be EVEN -- guaranteed by the host K%256 guard (nkt%8==0, host_main.c);
   a direct DSP call with odd nkt is unsupported. tiled_tb (=768 via
   tiled_tile_bytes(682)), this loop's tile offsets and host tb620 move
   together. */
__attribute__((noinline)) int tiled_682_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nkt = w->K/32;
    const uint64_t strip_bytes = nkt*tiled_tb;
    const uint64_t tstride = ((strip_bytes+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen = ntiles*strip_bytes;
    const uint64_t segbase = (uint64_t)w->tidx*seglen;
    const uint64_t total_strips = (uint64_t)w->reps*ntiles;
    uint8_t *tslots = myW;
    int tbad = 0; uint64_t pushed = 0; uint64_t push_off = 0; uint64_t ti_ctr = 0;
    while (pushed<total_strips && pushed<2 && !tbad) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots+(pushed%2)*tstride),(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
    }
    for (uint64_t sidx=0; sidx<total_strips && !tbad; sidx++) {
        { volatile dma_descriptor_2d *d = &r->desc[r->pop_idx]; while (!d->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot = tslots + (sidx%2)*tstride;
        uint32_t ti = (uint32_t)ti_ctr; ti_ctr++; if (ti_ctr>=ntiles) ti_ctr=0; uint32_t r0 = ti*32;
        uint32_t cnt = nrows-r0<32?(nrows-r0):32;
        HVX_Vector vacc = zero;
        for (uint64_t p=0; p<nkt/2; p++) {
            const uint8_t *tile0 = slot + (2*p)*tiled_tb;
            const uint8_t *tile1 = slot + (2*p+1)*tiled_tb;
            vacc = tiled_q41_tile((const HVX_Vector *)tile0, (const HVX_Vector *)(act_lo + (2*p)*1024ull),
                                  *(const HVX_Vector *)(tile0+512), *(const HVX_Vector *)(tile0+640), vacc, mask0F, zero);
            vacc = tiled_q41_tile((const HVX_Vector *)tile1, (const HVX_Vector *)(act_lo + (2*p+1)*1024ull),
                                  *(const HVX_Vector *)(tile1+512), *(const HVX_Vector *)(tile1+640), vacc, mask0F, zero);
        }
        if (cnt==32) { *(HVX_Vector *)(oV+r0) = vacc; }
        else { *(HVX_Vector *)vtmp = vacc; for (uint32_t j=0;j<cnt;j++) oV[r0+j] = ((float *)vtmp)[j]; }
        if (pushed<total_strips) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot,(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
        }
    }
    return tbad;
}

__attribute__((noinline)) int tiled_640_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    /* DEDICATED pair loop (the form that won for Q4_0 r20
       cross-format: generic-loop pair variant failed, dedicated loop
       won): kt step 2, two independent accum chains interleaved per
       iteration; one mode-invariant branch per tile pair selects the
       scale source (640 vs 641) — otherwise branch-free.
       PRECONDITION (R4): nkt must be even — kt+1 is read
       unconditionally. Guaranteed by the host harness gate K%256
       (host_main.c bad-dims check) => nkt%8==0; a direct DSP call
       with odd nkt would overread the strip. Same for mode 642.
       640: fp16 pair-scales, split layout (576B/tile-equiv).
       641: fp32 in-tile scales (640B/tile), dedicated form of 621. */
    const uint64_t nkt = w->K/32;
    const uint64_t strip_bytes = nkt*tiled_tb;
    const uint64_t tstride = ((strip_bytes+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen = ntiles*strip_bytes;
    const uint64_t segbase = (uint64_t)w->tidx*seglen;
    const uint64_t total_strips = (uint64_t)w->reps*ntiles;
    uint8_t *tslots = myW;
    int tbad = 0; uint64_t pushed = 0; uint64_t push_off = 0; uint64_t ti_ctr = 0;
    while (pushed<total_strips && pushed<2 && !tbad) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots+(pushed%2)*tstride),(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
    }
    for (uint64_t sidx=0; sidx<total_strips && !tbad; sidx++) {
        { volatile dma_descriptor_2d *d = &r->desc[r->pop_idx]; while (!d->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot = tslots + (sidx%2)*tstride;
        uint32_t ti = (uint32_t)ti_ctr; ti_ctr++; if (ti_ctr>=ntiles) ti_ctr=0; uint32_t r0 = ti*32;
        uint32_t cnt = nrows-r0<32?(nrows-r0):32;
        HVX_Vector vacc = zero;
        for (uint64_t kt=0; kt<nkt; kt+=2) {
            const HVX_Vector *wp0 = (const HVX_Vector *)(slot + kt*512ull);
            const HVX_Vector *wp1 = (const HVX_Vector *)(slot + (kt+1)*512ull);
            const HVX_Vector *ap0 = (const HVX_Vector *)(act_lo + kt*1024);
            const HVX_Vector *ap1 = (const HVX_Vector *)(act_lo + (kt+1)*1024);
            HVX_Vector sa0 = zero, sb0 = zero, sa1 = zero, sb1 = zero;
            #pragma unroll
            for (int i=0;i<4;i++) {
                HVX_Vector v0 = wp0[i];
                sa0 = Q6_Vw_vrmpyacc_VwVbVb(sa0, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v0, mask0F), lut, 0), ap0[2*i]);
                sb0 = Q6_Vw_vrmpyacc_VwVbVb(sb0, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v0, 4), lut, 0), ap0[2*i+1]);
                HVX_Vector v1 = wp1[i];
                sa1 = Q6_Vw_vrmpyacc_VwVbVb(sa1, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v1, mask0F), lut, 0), ap1[2*i]);
                sb1 = Q6_Vw_vrmpyacc_VwVbVb(sb1, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v1, 4), lut, 0), ap1[2*i+1]);
            }
            HVX_Vector vsf0 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(sa0, sb0));
            HVX_Vector vsf1 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(sa1, sb1));
            HVX_Vector ssc0, ssc1;
            HVX_Vector raw = *(const HVX_Vector *)(slot + nkt*512ull + kt*64ull);
            HVX_VectorPair pr = Q6_Wsf_vmpy_VhfVhf(raw, one16);
            HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_V_hi_W(pr), Q6_V_lo_W(pr), -4);
            ssc0 = Q6_V_lo_W(sh); ssc1 = Q6_V_hi_W(sh);
            vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf0, ssc0));
            vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf1, ssc1));
        }
        if (cnt==32) { *(HVX_Vector *)(oV+r0) = vacc; }
        else { *(HVX_Vector *)vtmp = vacc; for (uint32_t j=0;j<cnt;j++) oV[r0+j] = ((float *)vtmp)[j]; }
        if (pushed<total_strips) {

            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot,(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
        }
    }
    return tbad;
}

__attribute__((noinline)) int tiled_641_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    /* DEDICATED pair loop (the form that won for Q4_0 r20
       cross-format: generic-loop pair variant failed, dedicated loop
       won): kt step 2, two independent accum chains interleaved per
       iteration; one mode-invariant branch per tile pair selects the
       scale source (640 vs 641) — otherwise branch-free.
       PRECONDITION (R4): nkt must be even — kt+1 is read
       unconditionally. Guaranteed by the host harness gate K%256
       (host_main.c bad-dims check) => nkt%8==0; a direct DSP call
       with odd nkt would overread the strip. Same for mode 642.
       640: fp16 pair-scales, split layout (576B/tile-equiv).
       641: fp32 in-tile scales (640B/tile), dedicated form of 621. */
    const uint64_t nkt = w->K/32;
    const uint64_t strip_bytes = nkt*tiled_tb;
    const uint64_t tstride = ((strip_bytes+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen = ntiles*strip_bytes;
    const uint64_t segbase = (uint64_t)w->tidx*seglen;
    const uint64_t total_strips = (uint64_t)w->reps*ntiles;
    uint8_t *tslots = myW;
    int tbad = 0; uint64_t pushed = 0; uint64_t push_off = 0; uint64_t ti_ctr = 0;
    while (pushed<total_strips && pushed<2 && !tbad) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots+(pushed%2)*tstride),(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
    }
    for (uint64_t sidx=0; sidx<total_strips && !tbad; sidx++) {
        { volatile dma_descriptor_2d *d = &r->desc[r->pop_idx]; while (!d->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot = tslots + (sidx%2)*tstride;
        uint32_t ti = (uint32_t)ti_ctr; ti_ctr++; if (ti_ctr>=ntiles) ti_ctr=0; uint32_t r0 = ti*32;
        uint32_t cnt = nrows-r0<32?(nrows-r0):32;
        HVX_Vector vacc = zero;
        for (uint64_t kt=0; kt<nkt; kt+=2) {
            const uint8_t *tile0 = slot + kt*tiled_tb;
            const uint8_t *tile1 = slot + (kt+1)*tiled_tb;
            const HVX_Vector *wp0 = (const HVX_Vector *)tile0;
            const HVX_Vector *wp1 = (const HVX_Vector *)tile1;
            const HVX_Vector *ap0 = (const HVX_Vector *)(act_lo + kt*1024);
            const HVX_Vector *ap1 = (const HVX_Vector *)(act_lo + (kt+1)*1024);
            HVX_Vector sa0 = zero, sb0 = zero, sa1 = zero, sb1 = zero;
            #pragma unroll
            for (int i=0;i<4;i++) {
                HVX_Vector v0 = wp0[i];
                sa0 = Q6_Vw_vrmpyacc_VwVbVb(sa0, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v0, mask0F), lut, 0), ap0[2*i]);
                sb0 = Q6_Vw_vrmpyacc_VwVbVb(sb0, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v0, 4), lut, 0), ap0[2*i+1]);
                HVX_Vector v1 = wp1[i];
                sa1 = Q6_Vw_vrmpyacc_VwVbVb(sa1, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v1, mask0F), lut, 0), ap1[2*i]);
                sb1 = Q6_Vw_vrmpyacc_VwVbVb(sb1, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v1, 4), lut, 0), ap1[2*i+1]);
            }
            HVX_Vector vsf0 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(sa0, sb0));
            HVX_Vector vsf1 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(sa1, sb1));
            HVX_Vector ssc0, ssc1;
            ssc0 = *(const HVX_Vector *)(tile0+512);
            ssc1 = *(const HVX_Vector *)(tile1+512);
            vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf0, ssc0));
            vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf1, ssc1));
        }
        if (cnt==32) { *(HVX_Vector *)(oV+r0) = vacc; }
        else { *(HVX_Vector *)vtmp = vacc; for (uint32_t j=0;j<cnt;j++) oV[r0+j] = ((float *)vtmp)[j]; }
        if (pushed<total_strips) {

            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot,(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
        }
    }
    return tbad;
}

__attribute__((noinline)) int tiled_680_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nkt9 = w->K/32;
    const uint64_t strip_bytes9 = nkt9*640ull;
    const uint64_t tstride9 = ((strip_bytes9+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles9 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen9 = ntiles9*strip_bytes9;
    const uint64_t segbase9 = (uint64_t)w->tidx*seglen9;
    const uint64_t total_strips9 = (uint64_t)w->reps*ntiles9;
    uint8_t *tslots9 = myW;
    int tbad9 = 0; uint64_t pushed9 = 0; uint64_t push_off9 = 0; uint64_t ti_ctr9 = 0;
    while (pushed9<total_strips9 && pushed9<2 && !tbad9) {

        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots9+(pushed9%2)*tstride9),(dma_addr_t)(uintptr_t)(w->ddr+segbase9+push_off9),(size_t)strip_bytes9)) tbad9=2; else { pushed9++; push_off9+=strip_bytes9; if (push_off9>=seglen9) push_off9=0; }
    }
    for (uint64_t sidx9=0; sidx9<total_strips9 && !tbad9; sidx9++) {
        { volatile dma_descriptor_2d *d9 = &r->desc[r->pop_idx]; while (!d9->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot9 = tslots9 + (sidx9%2)*tstride9;
        uint32_t ti9 = (uint32_t)ti_ctr9; ti_ctr9++; if (ti_ctr9>=ntiles9) ti_ctr9=0; uint32_t r09 = ti9*32;
        uint32_t cnt9 = nrows-r09<32?(nrows-r09):32;
        HVX_Vector vacc9 = zero;
        for (uint64_t kt9=0; kt9<nkt9; kt9++) {
            const uint8_t *tile9 = slot9 + kt9*640ull;
            const HVX_Vector *wp9 = (const HVX_Vector *)tile9;
            const HVX_Vector *ap9 = (const HVX_Vector *)(act_lo + kt9*1024);
            HVX_VectorPair psc9 = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(tile9+512));
            HVX_Vector s09 = zero, s19 = zero;
            for (int i9=0;i9<4;i9++) {
                HVX_Vector vsrc9 = wp9[i9];
                s09 = Q6_Vw_vrmpyacc_VwVbVb(s09, Q6_V_vand_VV(vsrc9, mask0F), ap9[2*i9]);
                s19 = Q6_Vw_vrmpyacc_VwVbVb(s19, Q6_Vub_vlsr_VubR(vsrc9, 4), ap9[2*i9+1]);
            }
            HVX_Vector vsf9 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(s09, s19));
            vacc9 = Q6_Vsf_vadd_VsfVsf(vacc9, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsf9, Q6_V_lo_W(psc9)), Q6_V_hi_W(psc9)));
        }
        if (cnt9==32) { *(HVX_Vector *)(oV+r09) = vacc9; }
        else { *(HVX_Vector *)vtmp = vacc9; for (uint32_t j9=0;j9<cnt9;j9++) oV[r09+j9] = ((float *)vtmp)[j9]; }
        if (pushed9<total_strips9) {

            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot9,(dma_addr_t)(uintptr_t)(w->ddr+segbase9+push_off9),(size_t)strip_bytes9)) tbad9=2; else { pushed9++; push_off9+=strip_bytes9; if (push_off9>=seglen9) push_off9=0; }
        }
    }
    return tbad9;
}
/* E3/W1 production Q4_K (mode730): clone of tiled_680_run driver with
   622-geometry 768B tiles [512 nib][fp32 dv @512][fp32 coef @640] where
   coef = dmin*m_sb is STATIC (host repack writes coef, NOT coef*asum);
   act stride 1152B/kt, vec8 = asum32(kt) int32 splat (act-prep side
   stream, once per GEMV input). Epilogue: vacc += vsf*dv - coef*(float)
   asum -- same two fp32 roundings as host-folded 622 ev, bit-identical
   per-tile terms (sim). Exact-class (no fp16 rounding anywhere). */
__attribute__((noinline)) int tiled_730_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb; (void)lut; (void)eightB; (void)fourB; (void)f32_32; (void)maskLo16W; (void)mask03b; (void)q6_i32; (void)q6_onehf; (void)one16;
    const uint64_t nkt9 = w->K/32;
    const uint64_t strip_bytes9 = nkt9*768ull;
    const uint64_t tstride9 = ((strip_bytes9+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles9 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen9 = ntiles9*strip_bytes9;
    const uint64_t segbase9 = (uint64_t)w->tidx*seglen9;
    const uint64_t total_strips9 = (uint64_t)w->reps*ntiles9;
    uint8_t *tslots9 = myW;
    int tbad9 = 0; uint64_t pushed9 = 0; uint64_t push_off9 = 0; uint64_t ti_ctr9 = 0;
    while (pushed9<total_strips9 && pushed9<2 && !tbad9) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots9+(pushed9%2)*tstride9),(dma_addr_t)(uintptr_t)(w->ddr+segbase9+push_off9),(size_t)strip_bytes9)) tbad9=2; else { pushed9++; push_off9+=strip_bytes9; if (push_off9>=seglen9) push_off9=0; }
    }
    for (uint64_t sidx9=0; sidx9<total_strips9 && !tbad9; sidx9++) {
        { volatile dma_descriptor_2d *d9 = &r->desc[r->pop_idx]; while (!d9->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot9 = tslots9 + (sidx9%2)*tstride9;
        uint32_t ti9 = (uint32_t)ti_ctr9; ti_ctr9++; if (ti_ctr9>=ntiles9) ti_ctr9=0; uint32_t r09 = ti9*32;
        uint32_t cnt9 = nrows-r09<32?(nrows-r09):32;
        HVX_Vector vacc9 = zero;
        for (uint64_t kt9=0; kt9<nkt9; kt9++) {
            const uint8_t *tile9 = slot9 + kt9*768ull;
            const HVX_Vector *wp9 = (const HVX_Vector *)tile9;
            const HVX_Vector *ap9 = (const HVX_Vector *)(act_lo + kt9*1152);
            HVX_Vector s09 = zero, s19 = zero;
            for (int i9=0;i9<4;i9++) {
                HVX_Vector vsrc9 = wp9[i9];
                s09 = Q6_Vw_vrmpyacc_VwVbVb(s09, Q6_V_vand_VV(vsrc9, mask0F), ap9[2*i9]);
                s19 = Q6_Vw_vrmpyacc_VwVbVb(s19, Q6_Vub_vlsr_VubR(vsrc9, 4), ap9[2*i9+1]);
            }
            HVX_Vector vsf9 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(s09, s19));
            HVX_Vector dv9 = *(const HVX_Vector *)(tile9+512);
            HVX_Vector cf9 = *(const HVX_Vector *)(tile9+640);
            HVX_Vector asf9 = Q6_Vsf_equals_Vw(ap9[8]);
            vacc9 = Q6_Vsf_vadd_VsfVsf(vacc9, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsf9, dv9), Q6_Vsf_vmpy_VsfVsf(cf9, asf9)));
        }
        if (cnt9==32) { *(HVX_Vector *)(oV+r09) = vacc9; }
        else { *(HVX_Vector *)vtmp = vacc9; for (uint32_t j9=0;j9<cnt9;j9++) oV[r09+j9] = ((float *)vtmp)[j9]; }
        if (pushed9<total_strips9) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot9,(dma_addr_t)(uintptr_t)(w->ddr+segbase9+push_off9),(size_t)strip_bytes9)) tbad9=2; else { pushed9++; push_off9+=strip_bytes9; if (push_off9>=seglen9) push_off9=0; }
        }
    }
    return tbad9;
}
/* Q5_K: dedicated
   branch-free 665 loop in the tiled_680_run form above (fully separate
   strip loop, noinline helper, dispatch once per worker — NOT an inline
   block in gemv_worker and NOT in the generic tiled loop; the pace
   audit proved additions there collapse sibling modes). Skeleton is the
   pace-fix v3 form of tiled_680_run (constants-as-params, incremental
   push/ti counters instead of %ntiles, HVX tail store instead of memcpy);
   arithmetic is identical to the block it came from: 896B tiles [512 nib][128
   plane][fp32 dv @640][fp32 ev @768], accum_q5k_32x1_aligned (650 decode
   clone, plane polarity flipped) + 622 epilogue (vacc += vsf*dv - ev).
   665 mode built here stays canonical exact (666 fp16 variant: dedicated
   tiled_666_run below). The 896ull literal, tiled_tile_bytes(665) and host
   tb620 move together. */
__attribute__((noinline)) int tiled_665_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)mask0F;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nktq = w->K/32;
    const uint64_t strip_bytesq = nktq*896ull;
    const uint64_t tstrideq = ((strip_bytesq+32767ull)/32768ull)*32768ull;
    const uint64_t ntilesq = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglenq = ntilesq*strip_bytesq;
    const uint64_t segbaseq = (uint64_t)w->tidx*seglenq;
    const uint64_t total_stripsq = (uint64_t)w->reps*ntilesq;
    uint8_t *tslotsq = myW;
    int tbadq = 0; uint64_t pushedq = 0; uint64_t push_offq = 0; uint64_t ti_ctrq = 0;
    while (pushedq<total_stripsq && pushedq<2 && !tbadq) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslotsq+(pushedq%2)*tstrideq),(dma_addr_t)(uintptr_t)(w->ddr+segbaseq+push_offq),(size_t)strip_bytesq)) tbadq=2; else { pushedq++; push_offq+=strip_bytesq; if (push_offq>=seglenq) push_offq=0; }
    }
    for (uint64_t sidxq=0; sidxq<total_stripsq && !tbadq; sidxq++) {
        { volatile dma_descriptor_2d *d9q = &r->desc[r->pop_idx]; while (!d9q->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slotq = tslotsq + (sidxq%2)*tstrideq;
        uint32_t tiq = (uint32_t)ti_ctrq; ti_ctrq++; if (ti_ctrq>=ntilesq) ti_ctrq=0; uint32_t r0q = tiq*32;
        uint32_t cntq = nrows-r0q<32?(nrows-r0q):32;
        HVX_Vector vaccq = zero;
        for (uint64_t ktq=0; ktq<nktq; ktq++) {
            const uint8_t *tileq = slotq + ktq*896ull;
            const HVX_Vector *wpq = (const HVX_Vector *)tileq;
            const HVX_Vector *apq = (const HVX_Vector *)(act_lo + ktq*1024);
            HVX_Vector vsumq = accum_q5k_32x1_aligned(wpq, apq);
            HVX_Vector vsfq = Q6_Vsf_equals_Vw(vsumq);
            HVX_Vector dvq = *(const HVX_Vector *)(tileq+640);
            HVX_Vector evq = *(const HVX_Vector *)(tileq+768);
            vaccq = Q6_Vsf_vadd_VsfVsf(vaccq, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsfq, dvq), evq));
        }
        if (cntq==32) { *(HVX_Vector *)(oV+r0q) = vaccq; }
        else { *(HVX_Vector *)vtmp = vaccq; for (uint32_t j9q=0;j9q<cntq;j9q++) oV[r0q+j9q] = ((float *)vtmp)[j9q]; }
        if (pushedq<total_stripsq) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slotq,(dma_addr_t)(uintptr_t)(w->ddr+segbaseq+push_offq),(size_t)strip_bytesq)) tbadq=2; else { pushedq++; push_offq+=strip_bytesq; if (push_offq>=seglenq) push_offq=0; }
        }
    }
    return tbadq;
}
/* Q5_1 (mode 683, Wave 2): dedicated branch-free loop CLONED from
   tiled_665_run above in pace-fix form (fully separate strip loop,
   noinline helper, dispatch once per worker -- NOT a branch in 665's
   loop, NOT in the generic tiled loop). 896B tiles byte-identical
   offsets to 665: [512 nib][128 plane @512][fp32 dv @640][fp32 ev @768]
   (224 B/256 transferred, payload 160, native 192). Decode clones
   accum_q5k_32x1_aligned as accum_q51_32x1_aligned (unsigned 0..31, no
   centering/vsub); epilogue clones 665's with the ONE sign change for
   Q5_1: vacc += vsf*dv + ev (+ev; dv=d, ev=m*asum32 host-folded --
   682-class harness caveat, production needs DSP act block-sums).
   52 ops/tile incl. act loads (identical to 665). The 896ull literal,
   tiled_tile_bytes(683) and host tb620 move together. Slack-free
   wbuf via tiled_mode (no +128B slack, pace-fix invariant). */
/* E3/W1 production Q4_1 (mode731): clone of tiled_682_run pair driver;
   tile @640 = static coef m fp32 (host repack writes m, NOT m*asum);
   act stride 1152B/kt, vec8 = asum32(kt) int32 splat (act-prep side
   stream, computed once per GEMV input, shared over all rows).
   Epilogue vacc += vsf*dv + coef*(float)asum -- bit-identical terms to
   host-folded 682 ev (sim: per-element maxdiff 0). */
__attribute__((noinline)) int tiled_731_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)lut; (void)eightB; (void)fourB; (void)f32_32; (void)maskLo16W; (void)mask03b; (void)q6_i32; (void)q6_onehf; (void)one16;
    const uint64_t nkt = w->K/32;
    const uint64_t strip_bytes = nkt*tiled_tb;
    const uint64_t tstride = ((strip_bytes+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen = ntiles*strip_bytes;
    const uint64_t segbase = (uint64_t)w->tidx*seglen;
    const uint64_t total_strips = (uint64_t)w->reps*ntiles;
    uint8_t *tslots = myW;
    int tbad = 0; uint64_t pushed = 0; uint64_t push_off = 0; uint64_t ti_ctr = 0;
    while (pushed<total_strips && pushed<2 && !tbad) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots+(pushed%2)*tstride),(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
    }
    for (uint64_t sidx=0; sidx<total_strips && !tbad; sidx++) {
        { volatile dma_descriptor_2d *d = &r->desc[r->pop_idx]; while (!d->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot = tslots + (sidx%2)*tstride;
        uint32_t ti = (uint32_t)ti_ctr; ti_ctr++; if (ti_ctr>=ntiles) ti_ctr=0; uint32_t r0 = ti*32;
        uint32_t cnt = nrows-r0<32?(nrows-r0):32;
        HVX_Vector vacc = zero;
        for (uint64_t p=0; p<nkt/2; p++) {
            const uint8_t *tile0 = slot + (2*p)*tiled_tb;
            const uint8_t *tile1 = slot + (2*p+1)*tiled_tb;
            vacc = tiled_q41p_tile((const HVX_Vector *)tile0, (const HVX_Vector *)(act_lo + (2*p)*1152ull),
                                  *(const HVX_Vector *)(tile0+512), *(const HVX_Vector *)(tile0+640), vacc, mask0F, zero);
            vacc = tiled_q41p_tile((const HVX_Vector *)tile1, (const HVX_Vector *)(act_lo + (2*p+1)*1152ull),
                                  *(const HVX_Vector *)(tile1+512), *(const HVX_Vector *)(tile1+640), vacc, mask0F, zero);
        }
        if (cnt==32) { *(HVX_Vector *)(oV+r0) = vacc; }
        else { *(HVX_Vector *)vtmp = vacc; for (uint32_t j=0;j<cnt;j++) oV[r0+j] = ((float *)vtmp)[j]; }
        if (pushed<total_strips) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot,(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
        }
    }
    return tbad;
}
/* ===== W2 (explicit-select only): DSP activation prep, mode 732 =====
   Production-shaped DSP quantize+layout/permute+asum for one GEMV activation
   vector (computed ONCE per GEMV, shared over all rows), bit-parity target =
   host harness prep in host_main.c (act f32 -> amax -> asc=amax/127 ->
   qa[i]=clamp(lroundf(act[i]/asc),+-127) -> per-class staging below).
   Mode 732 is a standalone prep invoke (no GEMV): arg0 = class | (loop<<8)
   (loop 1..255 identical prep repeats for timing; output = last rep),
   arg1 = K (mult of 256), arg2 = in_off | (out_off<<32) byte offsets into the
   mapped buffer (both 128B-aligned). Input: f32 act[K] at in_off. Output at
   out_off by class:
     0 T1152  (K/32)*1152B: 730/731 tiled acts, 8 broadcast vecs + vec8 asum32 splat
     1 T1024  (K/32)*1024B: generic tiled int acts (628/622/680/682/670/663...),
              8 broadcast vecs (no asum; 628/670 center in-kernel, folded
              modes carry host-computed ev in the weight tile)
     2 Q8L    K bytes: q8-layout act_lo (is_q8layout non-tiled modes 510s/600)
     3 HSPLIT K bytes packed: act_lo staging [0,K/2) then act_hi staging
            [K/2,K) half-split (non-tiled
              is_q4/is_q4k/is_iq2/is_q5 modes 540s/550s layout)
     4 F16A   (K/32)*2048B: f16-act splat (700/703; actf16=fp16(act), no quantize)
     5 F32A   (K/32)*4096B: f32-act splat (701/702; true f32 acts)
   Stats: uint64 timeticks[loop] at out_off+align128(out_bytes);
   *out0 = mean prep us (QURT_TIMER_TIMETICK_TO_US of mean ticks),
   *out1 = QURT_TIMER_TIMETICK_TO_US(100000000) (us per 1e8 ticks, for host
   conversion of the ticks array), *out2 = asc_bits (quant classes; amax bits
   for F16A/F32A) | class<<32. *stage: 6 ok, 8 bad params, 3 mmap fail.
   Quantizer exactness vs host lroundf(act/asc): y=act*recip (recip=fl(1/asc))
   differs from fl(act/asc) by <= ~2.3e-5 absolute at |y|<=127.01 (normal
   asc; <=1.8e-7 relative even if both roundings truncate), so round(y)
   can differ from round(act/asc) only when |frac(y)| is within 0.001 of
   0.5 (guard band >40x the error bound); those lanes (plus ALL
   lanes when asc<1e-30, where the bound is unprovable) are redone scalar with
   a true division and a manual trunc+frac half-away-from-zero round --
   the exact lroundf semantics (exact
   subtraction + exact compares, rounding-mode independent). Vector round
   is trunc(vconv.w.sf) + frac adjust for |frac|>0.5 (tie lanes go scalar);
   the 2^23-magic alternative measured wrong on-device (see w2_quant32
   note). Clamp +-127
   after rounding, matching host. All-zero act (amax=0) -> qa all zero
   (matches host glibc lroundf(0/0)=0 class). Precondition: finite act
   values (production hidden states); NaN/Inf lanes are out of contract.
   NO shipped kernel body is modified; this is additive and reachable only
   via mode 732 (host cfg-bit7 DSPPREP orchestration invokes it before the
   untouched 730/731/etc GEMV invoke). */
static inline int32_t w2_round_halfaway_scalar(float q) { /* round to nearest, ties AWAY from zero -- the C lroundf semantics the host prep uses (lroundf is half-away by definition, NOT ties-to-even; verified on-device: host qa(-14.5f)=-15, qa(96.5f)=97). Rounding-mode independent (cast truncates toward zero per C semantics; q-(float)n is exact for |q|<2^23). */
    int32_t n = (int32_t)q;
    float frac = q - (float)n;
    if (frac>=0.5f) n+=1;
    else if (frac<=-0.5f) n-=1;
    return n;
}
static inline uint32_t w2_fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float w2_frd32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint64_t w2_actprep_out_bytes(uint32_t cls, uint32_t K) {
    switch (cls) {
        case 0: return (uint64_t)(K/32)*1152ull;
        case 1: return (uint64_t)(K/32)*1024ull;
        case 2: return (uint64_t)K;
        case 3: return (uint64_t)K; /* packed staging image: act_lo bytes [0,K/2) then act_hi bytes [K/2,K) -- the only bytes the non-tiled consumers read (harness DDR pads each buffer to K) */
        case 4: return (uint64_t)(K/32)*2048ull;
        case 5: return (uint64_t)(K/32)*4096ull;
        default: return 0;
    }
}
static uint32_t w2_amax_bits(const float *in, uint32_t K) { /* exact max|in| as float bits (finite inputs) */
    const HVX_Vector absmask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector vmaxv = Q6_V_vsplat_R(0);
    for (uint32_t i=0;i<K;i+=32) {
        HVX_Vector v = *(const HVX_Vector *)(in+i);
        vmaxv = Q6_Vw_vmax_VwVw(vmaxv, Q6_V_vand_VV(v, absmask)); /* abs-magnitude bits are <2^31, signed max == unsigned max */
    }
    uint32_t tmpw[32];
    *(HVX_Vector *)tmpw = vmaxv;
    uint32_t ab=0;
    for (int j=0;j<32;j++) if (tmpw[j]>ab) ab=tmpw[j];
    return ab;
}
/* Quantize 32 cols: packed[0..31] = qa bytes (natural col order), *asum_out = exact int32 sum.
   Vector path: y=x*recip; trunc(vconv.w.sf)+frac-adjust rounding; clamp;
   byte-pack via vpackwh/vpackbh; asum via vror-add tree (asum_of form).
   Danger lanes (|frac(y)| within 0.001 of 0.5, where recip-vs-divide could
   flip the rounding vs host lroundf(x/asc)) are detected by a vector mask
   and redone scalar with a true division (rare: ~0.2% of lanes). */
static inline void w2_quant32(const float *xp, float asc, HVX_Vector recipv, HVX_Vector halfv, HVX_Vector neghalfv,
                              HVX_Vector v_lo, HVX_Vector v_hi, HVX_Vector absmaskv, HVX_Vector onesBv,
                              HVX_Vector lim127, HVX_Vector limn127, int scalar_all, int amax_zero,
                              uint8_t *packed, int32_t *asum_out) {
    HVX_Vector v = *(const HVX_Vector *)xp;
    HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(v, recipv);
    /* Round y to integral: trunc via vconv.w.sf, then +-1 adjust where
       |frac|>0.5 (ties left at trunc; danger lanes go scalar below).
       Correct whether vconv.w.sf chops (adjust does the rounding) or
       rounds RNE (frac in [-0.5,0.5], adjust never fires).
       Rounding-mode independent: frac subtraction is exact, compares exact.
       NOTE: the classic (y+2^23)-2^23 magic round was tried first and
       measured WRONG on-device (qa off-by-one toward trunc on ~79% of
       lanes, K256 pattern0) despite the add/sub surviving compilation --
       HVX sf-add rounding here is not IEEE-RNE at the ulp=1 scale. */
    HVX_Vector nv = Q6_Vw_equals_Vsf(y);
    HVX_Vector nf = Q6_Vsf_equals_Vw(nv);
    HVX_Vector fracv = Q6_Vsf_vsub_VsfVsf(y, nf);
    HVX_Vector adjv = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(fracv, halfv), Q6_V_vsplat_R(1), Q6_V_vzero());
    adjv = Q6_Vw_vadd_VwVw(adjv, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(neghalfv, fracv), Q6_V_vsplat_R(-1), Q6_V_vzero()));
    HVX_Vector qv = Q6_Vw_vadd_VwVw(nv, adjv);
    qv = Q6_Vw_vmin_VwVw(qv, lim127);
    qv = Q6_Vw_vmax_VwVw(qv, limn127);
    /* byte pack: qa int32 lanes -> halfwords (low16) -> bytes (low8), lo halves */
    HVX_Vector hv = Q6_Vh_vpack_VwVw_sat(qv, qv);
    HVX_Vector bv = Q6_Vb_vpack_VhVh_sat(hv, hv);
    uint8_t packed128[128];
    *(HVX_Vector *)packed128 = bv;
    /* danger mask: |frac| in (0.499, 0.501), or all lanes when scalar_all */
    HVX_Vector dmask;
    if (amax_zero) dmask = Q6_V_vzero();
    else if (scalar_all) dmask = Q6_V_vsplat_R(-1);
    else {
        HVX_Vector af = Q6_V_vand_VV(fracv, absmaskv);
        HVX_Vector g1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(af, v_lo), Q6_V_vsplat_R(-1), Q6_V_vzero());
        HVX_Vector g2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v_hi, af), Q6_V_vsplat_R(-1), Q6_V_vzero());
        dmask = Q6_V_vand_VV(g1, g2);
    }
    /* asum via vrmpyacc byte-sum (asum_of idiom): sv lane g = sum of the
       4 signed qa bytes in bv word g; bv words 0..7 are qa groups 0..7
       (words 8+ are vpack duplicates, ignored). Danger lanes are redone
       scalar with true division + scalar half-away round and asum adjusted.
       (A vror-tree horizontal sum was tried first and measured wrong
       on-device -- lane0 came back 296 vs true -92 at K4096/kt0.) */
    int32_t dtmp[32];
    *(HVX_Vector *)dtmp = dmask;
    HVX_Vector sv = Q6_Vw_vrmpyacc_VwVbVb(Q6_V_vzero(), onesBv, bv);
    int32_t stmp[32];
    *(HVX_Vector *)stmp = sv;
    int32_t asum = stmp[0]+stmp[1]+stmp[2]+stmp[3]+stmp[4]+stmp[5]+stmp[6]+stmp[7];
    uint32_t dany=0;
    for (int j=0;j<32;j++) dany |= (uint32_t)dtmp[j];
    if (dany!=0) {
        for (int j=0;j<32;j++) if (dtmp[j]!=0) {
            float qd = xp[j] / asc;
            int32_t vq = w2_round_halfaway_scalar(qd);
            if (vq>127) vq=127; else if (vq<-127) vq=-127;
            asum += vq - (int32_t)(int8_t)packed128[j];
            packed128[j] = (uint8_t)vq;
        }
    }
    memcpy(packed, packed128, 32);
    *asum_out = asum;
}
static void w2_prep_quant(const float *in, uint8_t *out, uint32_t K, uint32_t cls, uint32_t *asc_bits_out) {
    uint32_t ab = w2_amax_bits(in, K);
    float amax = w2_frd32(ab);
    float asc = amax / 127.0f; /* scalar IEEE division, correctly rounded (same inputs => same asc bits as host) */
    *asc_bits_out = w2_fbits(asc);
    const int amax_zero = (ab==0);
    const int scalar_all = amax_zero || !(asc >= 1e-30f); /* tiny/zero asc: reciprocal error bound unprovable -> all-exact scalar division */
    float recip = (scalar_all || amax_zero) ? 1.0f : 1.0f/asc;
    const HVX_Vector recipv = Q6_V_vsplat_R((int32_t)w2_fbits(recip));
    const HVX_Vector halfv = Q6_V_vsplat_R(0x3F000000); /* 0.5f */
    const HVX_Vector neghalfv = Q6_V_vsplat_R((int32_t)0xBF000000); /* -0.5f */
    const HVX_Vector v_lo = Q6_V_vsplat_R((int32_t)w2_fbits(0.499f)); /* danger guard band edges (0.001 half-width vs <=2.3e-5 recip error bound) */
    const HVX_Vector v_hi = Q6_V_vsplat_R((int32_t)w2_fbits(0.501f));
    const HVX_Vector absmaskv = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector onesBv = Q6_V_vsplat_R(0x01010101); /* byte 1s for vrmpyacc asum */
    const HVX_Vector lim127 = Q6_V_vsplat_R(127);
    const HVX_Vector limn127 = Q6_V_vsplat_R(-127);
    const uint32_t nkt = K/32;
    for (uint32_t kt=0;kt<nkt;kt++) {
        uint8_t packed[32];
        int32_t asum=0;
        w2_quant32(in + (uint64_t)kt*32, asc, recipv, halfv, neghalfv, v_lo, v_hi, absmaskv, onesBv, lim127, limn127, scalar_all, amax_zero, packed, &asum);
        uint32_t words[8];
        memcpy(words, packed, 32); /* word g = qa bytes [4g..4g+3] little-endian */
        if (cls==0 || cls==1) { /* tiled broadcast-vec staging (host atiled form): vec 2i = qa[8i..8i+3] splat, vec 2i+1 = qa[8i+4..8i+7] splat */
            const uint64_t stride = (cls==0)?1152ull:1024ull;
            uint8_t *dst = out + (uint64_t)kt*stride;
            for (int g=0;g<8;g++) *(HVX_Vector *)(dst + (uint64_t)g*128ull) = Q6_V_vsplat_R((int32_t)words[g]);
            if (cls==0) *(HVX_Vector *)(dst + 1024) = Q6_V_vsplat_R(asum); /* vec8: asum32 int32 splat (730/731 contract) */
        } else if (cls==2) { /* q8-layout act_lo: word g (p=4g..4g+3) -> block + half*128 + (g%4)*32 + lane*4 */
            const uint32_t sb = kt & 7u;
            const uint32_t lane = ((sb&1u)?4u:0u) + (sb>>1);
            uint8_t *blk = out + (uint64_t)(kt>>3)*256ull;
            for (int g=0;g<8;g++) {
                uint8_t *dst = blk + (g>=4?128u:0u) + (uint32_t)(g&3)*32u + lane*4u;
                *(uint32_t *)dst = words[g];
            }
        } else { /* cls==3 half-split packed image (K bytes): act_lo staging [0,K/2), act_hi staging [K/2,K); word g -> base+(g%4)*32+lane*4 (g<4 lo, g>=4 hi) */
            const uint32_t sb = kt & 7u;
            const uint32_t lane = ((sb&1u)?4u:0u) + (sb>>1);
            uint8_t *lo = out + (uint64_t)(kt>>3)*128ull;
            uint8_t *hi = lo + (K/2);
            for (int g=0;g<4;g++) {
                *(uint32_t *)(lo + (uint32_t)g*32u + lane*4u) = words[g];
                *(uint32_t *)(hi + (uint32_t)g*32u + lane*4u) = words[g+4];
            }
        }
    }
}
static void w2_prep_f16(const float *in, uint8_t *out, uint32_t K, uint32_t *amax_bits_out) {
    *amax_bits_out = w2_amax_bits(in, K);
    const uint32_t nkt = K/32;
    for (uint32_t kt=0;kt<nkt;kt++) {
        HVX_Vector v = *(const HVX_Vector *)(in + (uint64_t)kt*32);
        /* vcvt_hf_sf(Vu,Vv) interleaves: halfword 2j = cvt(Vu lane j), 2j+1 = cvt(Vv lane j) (measured on-device: vcvt(v,v) gives [c0,c0,c1,c1,...]). Deinterleave cols into even/odd sf vecs so halfwords[0..31] = fp16(cols 0..31) in order. Upper lanes of ev/ov are converted but discarded. */
        float xt[32];
        float et[32];
        float ot2[32];
        *(HVX_Vector *)xt = v;
        memset(et, 0, sizeof(et));
        memset(ot2, 0, sizeof(ot2));
        for (int j=0;j<16;j++) { et[j]=xt[2*j]; ot2[j]=xt[2*j+1]; }
        HVX_Vector hv = Q6_Vhf_vcvt_VsfVsf(*(const HVX_Vector *)et, *(const HVX_Vector *)ot2);
        uint16_t htmp[64];
        *(HVX_Vector *)htmp = hv;
        uint8_t *dst = out + (uint64_t)kt*2048ull;
        for (int cp=0;cp<16;cp++) { /* vec cp = broadcast word [h(2cp) | h(2cp+1)<<16] (700/703 splat-pair form) */
            uint32_t w = (uint32_t)htmp[2*cp] | ((uint32_t)htmp[2*cp+1]<<16);
            *(HVX_Vector *)(dst + (uint64_t)cp*128ull) = Q6_V_vsplat_R((int32_t)w);
        }
    }
}
static void w2_prep_f32(const float *in, uint8_t *out, uint32_t K, uint32_t *amax_bits_out) {
    *amax_bits_out = w2_amax_bits(in, K);
    const uint32_t nkt = K/32;
    for (uint32_t kt=0;kt<nkt;kt++) {
        const float *xp = in + (uint64_t)kt*32;
        uint8_t *dst = out + (uint64_t)kt*4096ull;
        for (int k=0;k<32;k++) *(HVX_Vector *)(dst + (uint64_t)k*128ull) = Q6_V_vsplat_R((int32_t)w2_fbits(xp[k])); /* vec k = act[kt*32+k] splat (701/702 form) */
    }
}
int32_t w2_actprep_mode732(uint8_t *ddr, uint64_t size, uint64_t arg0, uint64_t arg1, uint64_t arg2,
                                  uint64_t *out0, uint64_t *out1, uint64_t *out2) {
    const uint32_t cls = (uint32_t)(arg0 & 0xffull);
    uint32_t loop = (uint32_t)((arg0>>8) & 0xffull);
    if (loop==0) loop=1;
    if ((arg0>>16)!=0) return 8;
    if ((arg1>>32)!=0) return 8;
    const uint32_t K = (uint32_t)arg1;
    if (K==0 || (K%256u)!=0 || K>(1u<<20)) return 8;
    const uint64_t in_off = arg2 & 0xffffffffull;
    const uint64_t out_off = arg2 >> 32;
    if (((in_off|out_off) & 127ull)!=0) return 8;
    const uint64_t out_bytes = w2_actprep_out_bytes(cls, K);
    if (out_bytes==0) return 8;
    const uint64_t stats_off = out_off + ((out_bytes+127ull) & ~127ull);
    if (in_off + (uint64_t)K*4ull > size) return 8;
    if (stats_off + (uint64_t)loop*8ull > size) return 8;
    const float *in = (const float *)(ddr + in_off);
    uint8_t *out = ddr + out_off;
    uint64_t ticks[256];
    uint32_t asc_bits=0, amax_bits=0;
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    uint64_t sum=0;
    for (uint32_t rep=0;rep<loop;rep++) {
        uint64_t t0 = qurt_timer_get_ticks();
        if (cls<=3) w2_prep_quant(in, out, K, cls, &asc_bits);
        else if (cls==4) w2_prep_f16(in, out, K, &amax_bits);
        else w2_prep_f32(in, out, K, &amax_bits);
        uint64_t t1 = qurt_timer_get_ticks();
        ticks[rep] = t1-t0;
        sum += ticks[rep];
    }
    qurt_hvx_unlock();
    uint64_t *st = (uint64_t *)(ddr + stats_off);
    for (uint32_t rep=0;rep<loop;rep++) st[rep] = ticks[rep];
    *out0 = QURT_TIMER_TIMETICK_TO_US(sum/loop);
    *out1 = QURT_TIMER_TIMETICK_TO_US(100000000ull); /* us per 1e8 ticks (host ticks->us calibration) */
    *out2 = (uint64_t)((cls<=3) ? asc_bits : amax_bits) | ((uint64_t)cls<<32);
    return 6;
}

/* ===== S-C1 WP-A3 additive entries (shipped mode-732 body above untouched) =====
   w2_prep_stage / w2_prep_rmsnorm_fold: explicit cls only (1=T1024 int8
   broadcast for 628, 5=f32 splat for 702; no default), caller holds the
   HVX lock. The fold computes the RMSNorm inv ONCE (elem_rmsnorm_inv),
   takes the amax GLOBAL over the whole K normalized stream (nit R4:
   asc = global_amax/127 exactly as w2_prep_quant:1320-1323 does over
   its input, never a per-chunk asc), then per 32-wide chunk forms
   y[j]=in[j]*inv*gamma[j] in a stack buffer (the elem_rmsnorm_apply
   association) and hands that chunk to the shipped w2_quant32 (cls1,
   including its guard-band scalar redo) or the f32 splat (cls5).
   out_y (if non-NULL) receives the same y stream. */
int32_t w2_prep_stage(const float *in, uint8_t *out, uint32_t K, uint32_t cls,
                      uint32_t *bits_out) {
    if (!in || !out || !bits_out || K==0 || (K%256u)!=0)
        return -1;
    if (cls==1) { w2_prep_quant(in, out, K, 1, bits_out); return 0; }
    if (cls==5) { w2_prep_f32(in, out, K, bits_out); return 0; }
    return -1;
}
int32_t w2_prep_rmsnorm_fold_timed(const float *in, const float *gamma,
                                   uint8_t *out, uint32_t K, uint32_t cls,
                                   float eps, float *out_y,
                                   uint32_t *bits_out, uint64_t *sub1_out,
                                   uint64_t *amax_out) {
    if (!in || !gamma || !out || !bits_out || K==0 || (K%256u)!=0 ||
        (cls!=1 && cls!=5))
        return -1;
    const uint64_t a0_sub1_t0 = sub1_out ? HAP_perf_get_qtimer_count() : 0;
    const float inv = elem_rmsnorm_inv(in, K, eps);
    /* A0-prep amax-only bracket: t_inv immediately after inv; the
     * post-amax read below is shared with sub1 (single t_amax), so
     * *sub1_out keeps its exact entry..post-amax definition and
     * *amax_out times only the scalar amax loop. Both reads are
     * guarded by their sink being non-NULL: timing-off (NULL,NULL,
     * the shipped wrapper) takes no qtimer read at all. */
    const uint64_t a0_t_inv = amax_out ? HAP_perf_get_qtimer_count() : 0;
    /* global amax over y (nit R4) -- bits compare is exact for finite y */
    uint32_t amax_bits = 0;
    for (uint32_t i=0;i<K;i++) {
        float y = in[i] * inv * gamma[i];
        uint32_t ab = w2_fbits(y) & 0x7fffffffu;
        if (ab > amax_bits) amax_bits = ab;
    }
    const float amax = w2_frd32(amax_bits);
    const uint64_t a0_t_amax =
        (sub1_out || amax_out) ? HAP_perf_get_qtimer_count() : 0;
    if (sub1_out) *sub1_out += a0_t_amax - a0_sub1_t0;
    if (amax_out) *amax_out += a0_t_amax - a0_t_inv;
    const uint32_t nkt = K/32;
    if (cls==5) {
        *bits_out = amax_bits;
        for (uint32_t kt=0;kt<nkt;kt++) {
            const uint32_t base = kt*32;
            float ybuf[32] __attribute__((aligned(128)));
            for (int j=0;j<32;j++) ybuf[j] = in[base+j] * inv * gamma[base+j];
            if (out_y) memcpy(out_y+base, ybuf, sizeof(ybuf));
            uint8_t *dst = out + (uint64_t)kt*4096ull;
            for (int k=0;k<32;k++)
                *(HVX_Vector *)(dst + (uint64_t)k*128ull) =
                    Q6_V_vsplat_R((int32_t)w2_fbits(ybuf[k]));
        }
        return 0;
    }
    /* cls==1: replicate w2_prep_quant's asc/recip setup verbatim, then
       quantize the folded y chunks with the shipped w2_quant32. */
    const float asc = amax / 127.0f;
    *bits_out = w2_fbits(asc);
    const int amax_zero = (amax_bits==0);
    const int scalar_all = amax_zero || !(asc >= 1e-30f);
    const float recip = (scalar_all || amax_zero) ? 1.0f : 1.0f/asc;
    const HVX_Vector recipv = Q6_V_vsplat_R((int32_t)w2_fbits(recip));
    const HVX_Vector halfv = Q6_V_vsplat_R(0x3F000000);
    const HVX_Vector neghalfv = Q6_V_vsplat_R((int32_t)0xBF000000);
    const HVX_Vector v_lo = Q6_V_vsplat_R((int32_t)w2_fbits(0.499f));
    const HVX_Vector v_hi = Q6_V_vsplat_R((int32_t)w2_fbits(0.501f));
    const HVX_Vector absmaskv = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector onesBv = Q6_V_vsplat_R(0x01010101);
    const HVX_Vector lim127 = Q6_V_vsplat_R(127);
    const HVX_Vector limn127 = Q6_V_vsplat_R(-127);
    for (uint32_t kt=0;kt<nkt;kt++) {
        const uint32_t base = kt*32;
        float ybuf[32] __attribute__((aligned(128))); /* HVX load in w2_quant32 */
        for (int j=0;j<32;j++) ybuf[j] = in[base+j] * inv * gamma[base+j];
        if (out_y) memcpy(out_y+base, ybuf, sizeof(ybuf));
        uint8_t packed[32];
        int32_t asum = 0;
        w2_quant32(ybuf, asc, recipv, halfv, neghalfv, v_lo, v_hi, absmaskv,
                   onesBv, lim127, limn127, scalar_all, amax_zero, packed, &asum);
        (void)asum; /* the 628 act form carries no asum vec (cls1) */
        uint32_t words[8];
        memcpy(words, packed, 32);
        uint8_t *dst = out + (uint64_t)kt*1024ull;
        for (int g=0;g<8;g++)
            *(HVX_Vector *)(dst + (uint64_t)g*128ull) =
                Q6_V_vsplat_R((int32_t)words[g]);
    }
    return 0;
}
/* Shipped entry preserved verbatim as a NULL-sink wrapper: every
 * pre-existing caller (sc1, sc2 bench/diagnostic sites) is unchanged
 * and takes no qtimer read. */
int32_t w2_prep_rmsnorm_fold(const float *in, const float *gamma, uint8_t *out,
                             uint32_t K, uint32_t cls, float eps, float *out_y,
                             uint32_t *bits_out) {
    return w2_prep_rmsnorm_fold_timed(in, gamma, out, K, cls, eps, out_y,
                                      bits_out, NULL, NULL);
}
#if defined(SC3_ACTB_B)
/* ===== S-C3 ACTB M1 guarded additive B prep (cls 6/7/8) =====
   Blockwise B-form activation prep, additive beside the shipped
   mode-732/WP-A3 bodies above (untouched, even in source, when
   SC3_ACTB_B is undefined; only the actb DSP target defines it).
   Arithmetic is the pinned replay-B law (engine/sc2 replay
   quant_b_q80/q81/q8k, sha 6b889d36...):
     cls6 Q8_0 per-32: dpre=f32(amax/127), id=f32(1/dpre),
       prod=f32(x*id) (HVX vmpy), qa=RNE(prod) ties-to-even via
       trunc+frac scalar adjust, clamp +-127; da=fp16(dpre) widened.
     cls7 Q8_1 per-32: same, plus asum=sum(qa) exact int and
       sa=fp16(f32(dpre*f32(asum))) widened -- from UNROUNDED dpre,
       never from stored da (the amax=100 discriminator:
       sa bits 0x57d3 correct vs 0x57d4 da-form).
     cls8 Q8_K per-256: signed first-max scalar scan (strict >
       magnitude update), iscale=f32(-127/signed_max),
       qa=RNE(f32(x*iscale)) with UPPER clamp 127 only,
       da=f32(1/iscale) (no fp16), repeated into each kt vec8.
   Zero block (amax==0 / signed_max==0): qa all zero, da=sa=0.
   NO danger-lane true-division redo (that is the G law; B is
   reciprocal-multiply by definition). RNE adjust is trunc+frac:
   cast truncates toward zero (C), frac subtraction is exact for
   |prod|<2^23, compares exact -- rounding-mode independent.
   Staging strides: cls6 1152/kt (vec8 da@1024), cls7 1280/kt
   (vec8 da@1024, vec9 sa@1152), cls8 1152/kt (vec8 da256@1024).
   Entry w2_actprep_b mirrors w2_actprep_mode732 in shape/locking/
   stats (*out2 lo word = 0 for B classes); the caller must not hold
   the HVX lock across the call. Finite inputs precondition (as
   shipped prep). */
static float sc3b_fp16_to_f32_bits(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1f;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 31) bits = sign | (0xffu << 23) | (frac << 13);
    else if (exp == 0) {
        if (!frac) return w2_frd32(sign);
        int e = -14;
        while (!(frac & 0x400u)) { frac <<= 1; e--; }
        frac &= 0x3ffu;
        bits = sign | ((uint32_t)(e + 127) << 23) | (frac << 13);
    } else bits = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
    return w2_frd32(bits);
}
static uint16_t sc3b_f32_to_fp16_rne(float f) {
    uint32_t x = w2_fbits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int xf = (int)((x >> 23) & 0xff);
    int e = xf - 112;
    uint32_t m = x & 0x7fffffu;
    if (xf == 255) {
        if (!m) return (uint16_t)(sign | 0x7c00u);
        uint32_t p = m >> 13; if (!p) p = 1;
        return (uint16_t)(sign | 0x7c00u | p);
    }
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        m |= 0x800000u;
        int shift = 14 - e;
        if (shift > 24) return (uint16_t)sign;
        uint32_t res = m >> shift;
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (res & 1u))) res++;
        return (uint16_t)(sign | res);
    }
    uint32_t res = ((uint32_t)e << 10) | (m >> 13);
    uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) res++;
    return (uint16_t)(sign | res);
}
static inline int32_t sc3b_rne_scalar(float prod) {
    int32_t n = (int32_t)prod; /* C cast truncates toward zero */
    float frac = prod - (float)n; /* exact for |prod| < 2^23 */
    if (frac > 0.5f || (frac == 0.5f && (n % 2 != 0))) n += 1;
    else if (frac < -0.5f || (frac == -0.5f && (n % 2 != 0))) n -= 1;
    return n;
}
static uint32_t sc3b_block_amax_bits(const float *xp, uint32_t n) {
    uint32_t ab = 0;
    for (uint32_t j = 0; j < n; j++) {
        uint32_t b = w2_fbits(xp[j]) & 0x7fffffffu;
        if (b > ab) ab = b;
    }
    return ab;
}
static void sc3b_quant32_b(const float *xp, uint8_t *packed, float *da_out, float *sa_out) {
    uint32_t ab = sc3b_block_amax_bits(xp, 32);
    if (ab == 0) {
        memset(packed, 0, 32);
        *da_out = 0.0f;
        if (sa_out) *sa_out = 0.0f;
        return;
    }
    float amax = w2_frd32(ab);
    float dpre = amax / 127.0f; /* scalar IEEE division (shipped-prep idiom) */
    float id = 1.0f / dpre;
    HVX_Vector xv = *(const HVX_Vector *)xp;
    HVX_Vector idv = Q6_V_vsplat_R((int32_t)w2_fbits(id));
    HVX_Vector pv = Q6_Vsf_vmpy_VsfVsf(xv, idv); /* prod = f32(x*id) */
    float prod[32];
    *(HVX_Vector *)prod = pv;
    int32_t asum = 0;
    for (int j = 0; j < 32; j++) {
        volatile float pf = prod[j]; /* f32 store discipline */
        int32_t v = sc3b_rne_scalar(pf);
        if (v > 127) v = 127; else if (v < -127) v = -127;
        packed[j] = (uint8_t)(int8_t)v;
        asum += v;
    }
    *da_out = sc3b_fp16_to_f32_bits(sc3b_f32_to_fp16_rne(dpre));
    if (sa_out) {
        volatile float sp = dpre * (float)asum; /* UNROUNDED dpre, by law */
        *sa_out = sc3b_fp16_to_f32_bits(sc3b_f32_to_fp16_rne(sp));
    }
}
static void sc3b_quant256_b(const float *xp, uint8_t *packed256, float *da_out) {
    uint32_t best_bits = 0;
    int best_idx = 0;
    for (int j = 0; j < 256; j++) { /* signed first-max: strict > keeps first */
        uint32_t b = w2_fbits(xp[j]) & 0x7fffffffu;
        if (b > best_bits) { best_bits = b; best_idx = j; }
    }
    if (best_bits == 0) {
        memset(packed256, 0, 256);
        *da_out = 0.0f;
        return;
    }
    float smax = xp[best_idx];
    float iscale = -127.0f / smax;
    *da_out = 1.0f / iscale; /* f32, no fp16 (Q8_K law) */
    const HVX_Vector iv = Q6_V_vsplat_R((int32_t)w2_fbits(iscale));
    for (int base = 0; base < 256; base += 32) {
        HVX_Vector xv = *(const HVX_Vector *)(xp + base);
        HVX_Vector pv = Q6_Vsf_vmpy_VsfVsf(xv, iv);
        float prod[32];
        *(HVX_Vector *)prod = pv;
        for (int j = 0; j < 32; j++) {
            volatile float pf = prod[j];
            int32_t v = sc3b_rne_scalar(pf);
            if (v > 127) v = 127; /* upper clamp only; |v|<=127 by construction */
            packed256[base + j] = (uint8_t)(int8_t)v;
        }
    }
}
static void sc3b_prep_stage_b(const float *in, uint8_t *out, uint32_t K, uint32_t cls) {
    if (cls == 8) {
        uint32_t nb = K / 256;
        for (uint32_t b = 0; b < nb; b++) {
            uint8_t packed[256];
            float da = 0.0f;
            sc3b_quant256_b(in + (uint64_t)b * 256, packed, &da);
            for (uint32_t kt = 0; kt < 8; kt++) {
                uint32_t words[8];
                memcpy(words, packed + (uint64_t)kt * 32, 32);
                uint8_t *dst = out + (uint64_t)(b * 8 + kt) * 1152ull;
                for (int g = 0; g < 8; g++)
                    *(HVX_Vector *)(dst + (uint64_t)g * 128ull) = Q6_V_vsplat_R((int32_t)words[g]);
                *(HVX_Vector *)(dst + 1024) = Q6_V_vsplat_R((int32_t)w2_fbits(da));
            }
        }
        return;
    }
    const uint64_t stride = (cls == 7) ? 1280ull : 1152ull;
    const uint32_t nkt = K / 32;
    for (uint32_t kt = 0; kt < nkt; kt++) {
        uint8_t packed[32];
        float da = 0.0f, sa = 0.0f;
        sc3b_quant32_b(in + (uint64_t)kt * 32, packed, &da, (cls == 7) ? &sa : NULL);
        uint32_t words[8];
        memcpy(words, packed, 32);
        uint8_t *dst = out + (uint64_t)kt * stride;
        for (int g = 0; g < 8; g++)
            *(HVX_Vector *)(dst + (uint64_t)g * 128ull) = Q6_V_vsplat_R((int32_t)words[g]);
        *(HVX_Vector *)(dst + 1024) = Q6_V_vsplat_R((int32_t)w2_fbits(da));
        if (cls == 7)
            *(HVX_Vector *)(dst + 1152) = Q6_V_vsplat_R((int32_t)w2_fbits(sa));
    }
}
uint64_t w2_actprep_b_out_bytes(uint32_t cls, uint32_t K) {
    switch (cls) {
        case 6: return (uint64_t)(K / 32) * 1152ull;
        case 7: return (uint64_t)(K / 32) * 1280ull;
        case 8: return (uint64_t)(K / 32) * 1152ull;
        default: return 0;
    }
}
int32_t w2_actprep_b(uint8_t *ddr, uint64_t size, uint64_t arg0, uint64_t arg1, uint64_t arg2,
                     uint64_t *out0, uint64_t *out1, uint64_t *out2) {
    const uint32_t cls = (uint32_t)(arg0 & 0xffull);
    uint32_t loop = (uint32_t)((arg0 >> 8) & 0xffull);
    if (loop == 0) loop = 1;
    if ((arg0 >> 16) != 0) return 8;
    if ((arg1 >> 32) != 0) return 8;
    if (cls < 6 || cls > 8) return 8;
    const uint32_t K = (uint32_t)arg1;
    if (K == 0 || (K % 256u) != 0 || K > (1u << 20)) return 8;
    const uint64_t in_off = arg2 & 0xffffffffull;
    const uint64_t out_off = arg2 >> 32;
    if (((in_off | out_off) & 127ull) != 0) return 8;
    const uint64_t out_bytes = w2_actprep_b_out_bytes(cls, K);
    if (out_bytes == 0) return 8;
    const uint64_t stats_off = out_off + ((out_bytes + 127ull) & ~127ull);
    if (in_off + (uint64_t)K * 4ull > size) return 8;
    if (out_off > size || out_bytes > size - out_off) return 8;
    if (stats_off + (uint64_t)loop * 8ull > size) return 8;
    const float *in = (const float *)(ddr + in_off);
    uint8_t *out = ddr + out_off;
    uint64_t ticks[256];
    qurt_hvx_lock(QURT_HVX_MODE_128B); /* self-locking (mode-732 shape) */
    uint64_t sum = 0;
    for (uint32_t rep = 0; rep < loop; rep++) {
        uint64_t t0 = qurt_timer_get_ticks();
        sc3b_prep_stage_b(in, out, K, cls);
        uint64_t t1 = qurt_timer_get_ticks();
        ticks[rep] = t1 - t0;
        sum += ticks[rep];
    }
    qurt_hvx_unlock();
    uint64_t *st = (uint64_t *)(ddr + stats_off);
    for (uint32_t rep = 0; rep < loop; rep++) st[rep] = ticks[rep];
    *out0 = QURT_TIMER_TIMETICK_TO_US(sum / loop);
    *out1 = QURT_TIMER_TIMETICK_TO_US(100000000ull);
    *out2 = ((uint64_t)cls << 32); /* lo word 0: no global asc for B classes */
    return 6;
}

/* ===== S-C3 ACTB M2 guarded GEMV twins: 734 (628-B), 735 (731-B), 736 (670-B) ===== */
__attribute__((noinline)) int tiled_734_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)lut; (void)fourB; (void)f32_32; (void)maskLo16W; (void)mask03b; (void)q6_i32; (void)q6_onehf; (void)one16;
    const uint64_t nkt = w->K/32;
    const uint64_t strip_bytes = nkt*tiled_tb;
    const uint64_t tstride = ((strip_bytes+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen = ntiles*strip_bytes;
    const uint64_t segbase = (uint64_t)w->tidx*seglen;
    const uint64_t total_strips = (uint64_t)w->reps*ntiles;
    uint8_t *tslots = myW;
#ifdef SC3_P3_W4_DEPTH4
    const uint64_t tdepth = 4ull;
#else
    const uint64_t tdepth = 2ull;
#endif
    int tbad = 0; uint64_t pushed = 0; uint64_t push_off = 0; uint64_t ti_ctr = 0;
    while (pushed<total_strips && pushed<tdepth && !tbad) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots+(pushed%tdepth)*tstride),(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
    }
    for (uint64_t sidx=0; sidx<total_strips && !tbad; sidx++) {
        { volatile dma_descriptor_2d *d = &r->desc[r->pop_idx]; while (!d->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot = tslots + (sidx%tdepth)*tstride;
        uint32_t ti = (uint32_t)ti_ctr; ti_ctr++; if (ti_ctr>=ntiles) ti_ctr=0; uint32_t r0 = ti*32;
        uint32_t cnt = nrows-r0<32?(nrows-r0):32;
        HVX_Vector vacc = zero;
        for (uint64_t p=0; p<nkt/2; p++) {
            HVX_VectorPair pr = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(slot + nkt*512ull + p*128ull));
            const HVX_Vector *ap0 = (const HVX_Vector *)(act_lo + (2*p)*1152ull);
            const HVX_Vector *ap1 = (const HVX_Vector *)(act_lo + (2*p+1)*1152ull);
            HVX_Vector ssc0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pr), ap0[8]);
            HVX_Vector ssc1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pr), ap1[8]);
            vacc = tiled_q40_tile((const HVX_Vector *)(slot + (2*p)*512ull), ap0, ssc0, vacc, mask0F, eightB, zero);
            vacc = tiled_q40_tile((const HVX_Vector *)(slot + (2*p+1)*512ull), ap1, ssc1, vacc, mask0F, eightB, zero);
        }
        if (cnt==32) { if (w->resid_mode==1) vacc = elem_epilogue_add_resid_vacc(vacc, w->resid + r0); else if (w->resid_mode==2) vacc = elem_epilogue_resid_plus_scaled(w->resid + r0, vacc, w->resid_scale); *(HVX_Vector *)(oV+r0) = vacc; }
        else { *(HVX_Vector *)vtmp = vacc; for (uint32_t j=0;j<cnt;j++) { float vv=((float *)vtmp)[j]; if (w->resid_mode==1) oV[r0+j] = vv + w->resid[r0+j]; else if (w->resid_mode==2) { volatile float prod = w->resid_scale*vv; oV[r0+j] = w->resid[r0+j] + prod; } else oV[r0+j] = vv; } }
        if (pushed<total_strips) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot,(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
        }
    }
    return tbad;
}

__attribute__((noinline)) int tiled_735_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)lut; (void)eightB; (void)fourB; (void)f32_32; (void)maskLo16W; (void)mask03b; (void)q6_i32; (void)q6_onehf; (void)one16;
    const uint64_t nkt = w->K/32;
    const uint64_t strip_bytes = nkt*tiled_tb;
    const uint64_t tstride = ((strip_bytes+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen = ntiles*strip_bytes;
    const uint64_t segbase = (uint64_t)w->tidx*seglen;
    const uint64_t total_strips = (uint64_t)w->reps*ntiles;
    uint8_t *tslots = myW;
#ifdef SC3_P3_W4_DEPTH4
    const uint64_t tdepth = 4ull;
#else
    const uint64_t tdepth = 2ull;
#endif
    int tbad = 0; uint64_t pushed = 0; uint64_t push_off = 0; uint64_t ti_ctr = 0;
    while (pushed<total_strips && pushed<tdepth && !tbad) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots+(pushed%tdepth)*tstride),(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
    }
    for (uint64_t sidx=0; sidx<total_strips && !tbad; sidx++) {
        { volatile dma_descriptor_2d *d = &r->desc[r->pop_idx]; while (!d->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot = tslots + (sidx%tdepth)*tstride;
        uint32_t ti = (uint32_t)ti_ctr; ti_ctr++; if (ti_ctr>=ntiles) ti_ctr=0; uint32_t r0 = ti*32;
        uint32_t cnt = nrows-r0<32?(nrows-r0):32;
        HVX_Vector vacc = zero;
        for (uint64_t p=0; p<nkt/2; p++) {
            const uint8_t *tile0 = slot + (2*p)*tiled_tb;
            const uint8_t *tile1 = slot + (2*p+1)*tiled_tb;
            const HVX_Vector *ap0 = (const HVX_Vector *)(act_lo + (2*p)*1280ull);
            const HVX_Vector *ap1 = (const HVX_Vector *)(act_lo + (2*p+1)*1280ull);
            HVX_Vector dv0 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(tile0+512), ap0[8]);
            HVX_Vector ev0 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(tile0+640), ap0[9]);
            vacc = tiled_q41_tile((const HVX_Vector *)tile0, ap0, dv0, ev0, vacc, mask0F, zero);
            HVX_Vector dv1 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(tile1+512), ap1[8]);
            HVX_Vector ev1 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(tile1+640), ap1[9]);
            vacc = tiled_q41_tile((const HVX_Vector *)tile1, ap1, dv1, ev1, vacc, mask0F, zero);
        }
        if (cnt==32) { *(HVX_Vector *)(oV+r0) = vacc; }
        else { *(HVX_Vector *)vtmp = vacc; for (uint32_t j=0;j<cnt;j++) oV[r0+j] = ((float *)vtmp)[j]; }
        if (pushed<total_strips) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot,(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
        }
    }
    return tbad;
}

__attribute__((noinline)) int tiled_736_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)lut; (void)eightB; (void)fourB; (void)f32_32; (void)maskLo16W; (void)one16;
    const uint64_t nkt = w->K/32;
    const uint64_t strip_bytes = nkt*tiled_tb;
    const uint64_t tstride = ((strip_bytes+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen = ntiles*strip_bytes;
    const uint64_t segbase = (uint64_t)w->tidx*seglen;
    const uint64_t total_strips = (uint64_t)w->reps*ntiles;
    uint8_t *tslots = myW;
#ifdef SC3_P3_W4_DEPTH4
    const uint64_t tdepth = 4ull;
#else
    const uint64_t tdepth = 2ull;
#endif
    int tbad = 0; uint64_t pushed = 0; uint64_t push_off = 0; uint64_t ti_ctr = 0;
    while (pushed<total_strips && pushed<tdepth && !tbad) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots+(pushed%tdepth)*tstride),(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
    }
    for (uint64_t sidx=0; sidx<total_strips && !tbad; sidx++) {
        { volatile dma_descriptor_2d *d = &r->desc[r->pop_idx]; while (!d->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot = tslots + (sidx%tdepth)*tstride;
        uint32_t ti = (uint32_t)ti_ctr; ti_ctr++; if (ti_ctr>=ntiles) ti_ctr=0;
        uint32_t r0 = ti*32;
        uint32_t cnt = nrows-r0<32?(nrows-r0):32;
        HVX_Vector vacc = zero;
        for (uint64_t kt=0; kt<nkt; kt++) {
            const uint8_t *tile = slot + kt*tiled_tb;
            const HVX_Vector *ap = (const HVX_Vector *)(act_lo + kt*1152ull);
            const HVX_Vector *vp = (const HVX_Vector *)tile;
            HVX_Vector qs_lo = zero, qs_hi = zero;
            qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[0], vp[4], 0, 0, mask0F, mask03b, q6_i32), ap[0]);
            qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[0], vp[4], 1, 1, mask0F, mask03b, q6_i32), ap[1]);
            qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[1], vp[4], 0, 2, mask0F, mask03b, q6_i32), ap[2]);
            qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[1], vp[4], 1, 3, mask0F, mask03b, q6_i32), ap[3]);
            qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[2], vp[5], 0, 0, mask0F, mask03b, q6_i32), ap[4]);
            qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[2], vp[5], 1, 1, mask0F, mask03b, q6_i32), ap[5]);
            qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[3], vp[5], 0, 2, mask0F, mask03b, q6_i32), ap[6]);
            qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[3], vp[5], 1, 3, mask0F, mask03b, q6_i32), ap[7]);
            HVX_VectorPair scp = Q6_Wsf_vmpy_VhfVhf(vp[6], q6_onehf);
            HVX_VectorPair scs = Q6_W_vshuff_VVR(Q6_V_hi_W(scp), Q6_V_lo_W(scp), -4);
            HVX_Vector da = ap[8];
            HVX_Vector sclo = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(scs), da);
            HVX_Vector schi = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(scs), da);
            vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(qs_lo), sclo));
            vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(qs_hi), schi));
        }
        if (cnt==32) { *(HVX_Vector *)(oV+r0) = vacc; }
        else { *(HVX_Vector *)vtmp = vacc; for (uint32_t j=0;j<cnt;j++) oV[r0+j] = ((float *)vtmp)[j]; }
        if (pushed<total_strips) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot,(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
        }
    }
    return tbad;
}
#endif /* defined(SC3_ACTB_B) */
__attribute__((noinline)) int tiled_683_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)mask0F;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nktz = w->K/32;
    const uint64_t strip_bytesz = nktz*896ull;
    const uint64_t tstridez = ((strip_bytesz+32767ull)/32768ull)*32768ull;
    const uint64_t ntilesz = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglenz = ntilesz*strip_bytesz;
    const uint64_t segbasez = (uint64_t)w->tidx*seglenz;
    const uint64_t total_stripsz = (uint64_t)w->reps*ntilesz;
    uint8_t *tslotsz = myW;
    int tbadz = 0; uint64_t pushedz = 0; uint64_t push_offz = 0; uint64_t ti_ctrz = 0;
    while (pushedz<total_stripsz && pushedz<2 && !tbadz) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslotsz+(pushedz%2)*tstridez),(dma_addr_t)(uintptr_t)(w->ddr+segbasez+push_offz),(size_t)strip_bytesz)) tbadz=2; else { pushedz++; push_offz+=strip_bytesz; if (push_offz>=seglenz) push_offz=0; }
    }
    for (uint64_t sidxz=0; sidxz<total_stripsz && !tbadz; sidxz++) {
        { volatile dma_descriptor_2d *dz = &r->desc[r->pop_idx]; while (!dz->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slotz = tslotsz + (sidxz%2)*tstridez;
        uint32_t tiz = (uint32_t)ti_ctrz; ti_ctrz++; if (ti_ctrz>=ntilesz) ti_ctrz=0; uint32_t r0z = tiz*32;
        uint32_t cntz = nrows-r0z<32?(nrows-r0z):32;
        HVX_Vector vaccz = zero;
        for (uint64_t ktz=0; ktz<nktz; ktz++) {
            const uint8_t *tilez = slotz + ktz*896ull;
            const HVX_Vector *wpz = (const HVX_Vector *)tilez;
            const HVX_Vector *apz = (const HVX_Vector *)(act_lo + ktz*1024);
            HVX_Vector vsumz = accum_q51_32x1_aligned(wpz, apz);
            HVX_Vector vsfz = Q6_Vsf_equals_Vw(vsumz);
            HVX_Vector dvz = *(const HVX_Vector *)(tilez+640);
            HVX_Vector evz = *(const HVX_Vector *)(tilez+768);
            vaccz = Q6_Vsf_vadd_VsfVsf(vaccz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsfz, dvz), evz));
        }
        if (cntz==32) { *(HVX_Vector *)(oV+r0z) = vaccz; }
        else { *(HVX_Vector *)vtmp = vaccz; for (uint32_t jz=0;jz<cntz;jz++) oV[r0z+jz] = ((float *)vtmp)[jz]; }
        if (pushedz<total_stripsz) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slotz,(dma_addr_t)(uintptr_t)(w->ddr+segbasez+push_offz),(size_t)strip_bytesz)) tbadz=2; else { pushedz++; push_offz+=strip_bytesz; if (push_offz>=seglenz) push_offz=0; }
        }
    }
    return tbadz;
}
/* Q5_K fp16 variant (mode 666): dedicated branch-free loop
   in the tiled_665_run pace-fix form above (separate strip loop, noinline
   helper, dispatch once per worker -- NOT in gemv_worker's generic tiled
   loop). 768B tiles [512 nib][128 plane @512][128B interleaved fp16 dv/ev
   pairs @640] (192 B/256 transferred, ppb 160, native 176): same 52
   ops/tile as 665; epilogue clones tiled_680_run's vcvt split (lo=even
   halves=dv, hi=odd halves=ev; vacc += vsf*dv - ev). FP16 dv/ev accuracy
   class (680 precedent): built as explicit-select NON-DEFAULT variant
   as an accepted variant (SIMQ5K margin 1.52x < 2x plan gate, comparable to
   shipped 680 1.47x); real-tensor KLD is an OPEN item, no alias/default
   flip. 665 stays canonical exact. Stage-0: an unpublished log. */
__attribute__((noinline)) int tiled_666_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)mask0F;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nkt6 = w->K/32;
    const uint64_t strip_bytes6 = nkt6*768ull;
    const uint64_t tstride6 = ((strip_bytes6+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles6 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen6 = ntiles6*strip_bytes6;
    const uint64_t segbase6 = (uint64_t)w->tidx*seglen6;
    const uint64_t total_strips6 = (uint64_t)w->reps*ntiles6;
    uint8_t *tslots6 = myW;
    int tbad6 = 0; uint64_t pushed6 = 0; uint64_t push_off6 = 0; uint64_t ti_ctr6 = 0;
    while (pushed6<total_strips6 && pushed6<2 && !tbad6) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots6+(pushed6%2)*tstride6),(dma_addr_t)(uintptr_t)(w->ddr+segbase6+push_off6),(size_t)strip_bytes6)) tbad6=2; else { pushed6++; push_off6+=strip_bytes6; if (push_off6>=seglen6) push_off6=0; }
    }
    for (uint64_t sidx6=0; sidx6<total_strips6 && !tbad6; sidx6++) {
        { volatile dma_descriptor_2d *d6 = &r->desc[r->pop_idx]; while (!d6->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot6 = tslots6 + (sidx6%2)*tstride6;
        uint32_t ti6 = (uint32_t)ti_ctr6; ti_ctr6++; if (ti_ctr6>=ntiles6) ti_ctr6=0; uint32_t r06 = ti6*32;
        uint32_t cnt6 = nrows-r06<32?(nrows-r06):32;
        HVX_Vector vacc6 = zero;
        for (uint64_t kt6=0; kt6<nkt6; kt6++) {
            const uint8_t *tile6 = slot6 + kt6*768ull;
            const HVX_Vector *wp6 = (const HVX_Vector *)tile6;
            const HVX_Vector *ap6 = (const HVX_Vector *)(act_lo + kt6*1024);
            HVX_Vector vsum6 = accum_q5k_32x1_aligned(wp6, ap6);
            HVX_Vector vsf6 = Q6_Vsf_equals_Vw(vsum6);
            HVX_VectorPair psc6 = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(tile6+640));
            vacc6 = Q6_Vsf_vadd_VsfVsf(vacc6, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsf6, Q6_V_lo_W(psc6)), Q6_V_hi_W(psc6)));
        }
        if (cnt6==32) { *(HVX_Vector *)(oV+r06) = vacc6; }
        else { *(HVX_Vector *)vtmp = vacc6; for (uint32_t j6=0;j6<cnt6;j6++) oV[r06+j6] = ((float *)vtmp)[j6]; }
        if (pushed6<total_strips6) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot6,(dma_addr_t)(uintptr_t)(w->ddr+segbase6+push_off6),(size_t)strip_bytes6)) tbad6=2; else { pushed6++; push_off6+=strip_bytes6; if (push_off6>=seglen6) push_off6=0; }
        }
    }
    return tbad6;
}
/* F16 (mode 700, Class-E): dedicated chunked-strip loop as a noinline
   helper in the tiled_665_run form (separate strip loop, dispatch once per
   worker -- not in the generic tiled loop). Design per
   the float-kernels-plan design note: 2048B tiles
   (32 rows x 32 K fp16, vec cp = rows x cols {2cp,2cp+1}, halfword
   2*row+pair), HVX Wsf_vmpyacc f16xf16->f32 pair accumulate against
   splat f16 acts (vec cp = [a(k0),a(k1)] x32), lo+hi added once per
   strip (baseline tiled_vec_dot_f16_32x1 form). Full-K strips would be
   512KiB at K8192, so the strip is DMA'd in 64-tile (128KiB) K-chunks
   into a depth-2 ring (wbuf_bytes_for mode700 arm; chunk_stride here
   must match it: round32k(min(strip,128KiB))). Accumulator persists
   across chunks within a strip. 512 B/256 transferred = native.
   The 2048ull literal, tiled_tile_bytes(700), ppb_for(700)=512,
   tiled_act_per_kt(700)=2048 and host tb620 move together. */
__attribute__((noinline)) int tiled_700_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb; (void)mask0F; (void)lut; (void)eightB; (void)fourB; (void)f32_32;
    (void)maskLo16W; (void)mask03b; (void)q6_i32; (void)q6_onehf; (void)one16; (void)zero;
    const uint64_t nktr = w->K/32;
    const uint64_t strip_bytesr = nktr*2048ull;
    const uint64_t chunk_bytesr = strip_bytesr<131072ull?strip_bytesr:131072ull;
    const uint64_t cstrider = ((chunk_bytesr+32767ull)/32768ull)*32768ull;
    const uint64_t nchunksr = (nktr+63ull)/64ull;
    const uint64_t ntilesr = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglenr = ntilesr*strip_bytesr;
    const uint64_t segbaser = (uint64_t)w->tidx*seglenr;
    const uint64_t total_chunksr = (uint64_t)w->reps*ntilesr*nchunksr;
    uint8_t *tslotsr = myW;
    int tbadr = 0; uint64_t pushedr = 0; uint64_t ti_ctrr = 0;
    while (pushedr<total_chunksr && pushedr<2 && !tbadr) {
        uint64_t sr = pushedr/nchunksr; uint32_t tir = (uint32_t)(sr%ntilesr); uint64_t cir = pushedr%nchunksr;
        uint64_t tiler = nktr-cir*64ull; if (tiler>64ull) tiler=64ull;
        uint8_t *slotr = tslotsr + (pushedr%2)*cstrider;
        if (!gg_push(r,(dma_addr_t)(uintptr_t)slotr,(dma_addr_t)(uintptr_t)(w->ddr+segbaser+(uint64_t)tir*strip_bytesr+cir*131072ull),(size_t)(tiler*2048ull))) tbadr=2; else pushedr++;
    }
    HVX_VectorPair accr = Q6_W_vzero();
    for (uint64_t cidxr=0; cidxr<total_chunksr && !tbadr; cidxr++) {
        uint64_t cir2 = cidxr%nchunksr;
        uint64_t tiler2 = nktr-cir2*64ull; if (tiler2>64ull) tiler2=64ull;
        { volatile dma_descriptor_2d *d9r = &r->desc[r->pop_idx]; while (!d9r->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slotr2 = tslotsr + (cidxr%2)*cstrider;
        if (cir2==0) accr = Q6_W_vzero();
        for (uint64_t tr=0; tr<tiler2; tr++) {
            const HVX_Vector *wpr = (const HVX_Vector *)(slotr2 + tr*2048ull);
            const HVX_Vector *apr = (const HVX_Vector *)(act_lo + (cir2*64ull+tr)*2048ull);
            #pragma unroll
            for (int cp=0;cp<16;cp++) accr = Q6_Wsf_vmpyacc_WsfVhfVhf(accr, wpr[cp], apr[cp]);
        }
        if (cir2==nchunksr-1) {
            uint32_t tir2 = (uint32_t)ti_ctrr; ti_ctrr++; if (ti_ctrr>=ntilesr) ti_ctrr=0;
            uint32_t r0r = tir2*32;
            uint32_t cntr = nrows-r0r<32?(nrows-r0r):32;
            HVX_Vector vaccr = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(accr), Q6_V_hi_W(accr));
            if (cntr==32) { *(HVX_Vector *)(oV+r0r) = vaccr; }
            else { *(HVX_Vector *)vtmp = vaccr; for (uint32_t jr=0;jr<cntr;jr++) oV[r0r+jr] = ((float *)vtmp)[jr]; }
        }
        if (pushedr<total_chunksr) {
            uint64_t sr2 = pushedr/nchunksr; uint32_t tir3 = (uint32_t)(sr2%ntilesr); uint64_t cir3 = pushedr%nchunksr;
            uint64_t tiler3 = nktr-cir3*64ull; if (tiler3>64ull) tiler3=64ull;
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slotr2,(dma_addr_t)(uintptr_t)(w->ddr+segbaser+(uint64_t)tir3*strip_bytesr+cir3*131072ull),(size_t)(tiler3*2048ull))) tbadr=2; else pushedr++;
        }
    }
    return tbadr;
}
/* F8_E4M3->F16 branchless bit construction, baseline clone
   (b12977 matmul-internal.h:310-322 f8_e4m3_to_f16; 13 ops/64 codes).
   Splats are hoisted params (computed once per worker call in
   tiled_703_run). Finite codes exact vs ggml_f8_e4m3_to_fp32 (Stage-0
   exhaustive probe an unpublished log: 254/254 bit-exact); NaN codes
   {0x7F,0xFF} -> +0 disclosed (baseline vmux semantics; unreachable
   from quantize_row_f8_e4m3_ref on finite input). */
static inline HVX_Vector f8_e4m3_to_f16_c(HVX_Vector v_code, HVX_Vector v_mask, HVX_Vector v_signmask, HVX_Vector v_rebias, HVX_Vector v_subscale, HVX_Vector v_minnorm) {
    HVX_Vector v_abs = Q6_V_vand_VV(v_code, v_mask);
    HVX_Vector v_sign = Q6_Vh_vasl_VhR(Q6_V_vand_VV(v_code, v_signmask), 8);
    HVX_Vector v_norm = Q6_Vh_vadd_VhVh(Q6_Vh_vasl_VhR(v_abs, 7), v_rebias);
    HVX_Vector v_sub = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_abs), v_subscale));
    HVX_VectorPred q_sub = Q6_Q_vcmp_gt_VhVh(v_minnorm, v_abs);
    HVX_VectorPred q_nan = Q6_Q_vcmp_eq_VhVh(v_abs, v_mask);
    return Q6_V_vmux_QVV(q_nan, Q6_V_vzero(), Q6_V_vor_VV(Q6_V_vmux_QVV(q_sub, v_sub, v_norm), v_sign));
}
/* F8_E4M3 (mode 703, Wave 2; the float-kernels-plan design note
   ): dedicated chunked-strip loop as a noinline helper
   in the tiled_700_run form (separate strip loop, dispatch once per
   worker -- not in the generic tiled loop; 700/702 helpers untouched).
   Tile = 1024 B (32 rows x 32 K u8 codes; vec p = 4-K group, byte
   row*4+jj = w[row, kt*32+4p+jj] -- baseline repack_f8_e4m3_to_tiled
   verbatim). Inner per vec: vunpack ub->uh pair + vdeal(-4) -> two
   64-lane u16 code vectors -> f8_e4m3_to_f16_c each -> 2x Wsf_vmpyacc
   vs splat f16 acts (act vecs 2p = ks {4p,4p+1}, 2p+1 = ks {4p+2,4p+3},
   same 2048 B/kt splat layout as 700; baseline tiled_vec_dot_f8_e4m3_32x1
   clone). 264 ops/tile incl loads (8 w + 16 a loads; 8x(1 vunpack +
   1 vdeal + 26 convert + 2 mpyacc)) -- compute-bound by design
   (expected 28-41 native-eq). Full-K strip would be 256 KiB at K8192,
   so DMA moves 128 KiB K-chunks (128 tiles) into a depth-2 ring
   (wbuf_bytes_for mode703 arm; chunk_stride must match: round32k(
   min(strip,128KiB))). Accumulator persists across chunks; lo+hi
   added once per strip. 256 B/256 transferred = native. No host
   repack/downconversion (703b host-repack variant NOT built).
   The 1024ull literals, tiled_tile_bytes(703), ppb_for(703)=256,
   tiled_act_per_kt(703)=2048 and host tb620 move together.
   Stage-0: an unpublished log (exhaustive convert PASS, repack/act
   round-trip 0, SIMF8 margins >2000x).
   Kill-gate re-derive: first build with #pragma unroll on
   the vec loop measured 23.94 GB/s payload rotated-median (below the
   <25 kill line; disassembly observed during development showed the
   fully-unrolled convert chain spilling act vectors to the stack
   frame under register pressure). Provenance: that
   rotated-median log and the disassembly output were NOT retained
   (overwritten under identical filenames by the shipped-form batch);
   archived unrolled evidence is the single-run re-measure 24.270 GB/s
   (a kernel harness log). Removing the
   unroll pragma (rolled vec loop; math/order unchanged, headline
   signature bit-identical 5.69504e-06) measured 63.77 GB/s payload
   reps10 single-run -- the shipped form is the rolled loop.
   Realized issue at 63.8: ~16.7 Gops/s aggregate (264 ops/tile),
   above the plan's 7.3-10.6 assumed range. */
__attribute__((noinline)) int tiled_703_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb; (void)mask0F; (void)lut; (void)eightB; (void)fourB; (void)f32_32;
    (void)maskLo16W; (void)mask03b; (void)q6_i32; (void)q6_onehf; (void)one16; (void)zero;
    const HVX_Vector m7f_e = Q6_Vh_vsplat_R(0x7F);
    const HVX_Vector s80_e = Q6_Vh_vsplat_R(0x80);
    const HVX_Vector reb_e = Q6_Vh_vsplat_R(0x2000);
    const HVX_Vector sub_e = Q6_Vh_vsplat_R(0x1800);
    const HVX_Vector min_e = Q6_Vh_vsplat_R(0x08);
    const uint64_t nkte = w->K/32;
    const uint64_t strip_byteste = nkte*1024ull;
    const uint64_t chunk_byteste = strip_byteste<131072ull?strip_byteste:131072ull;
    const uint64_t cstridee = ((chunk_byteste+32767ull)/32768ull)*32768ull;
    const uint64_t nchunkse = (nkte+127ull)/128ull;
    const uint64_t ntilese = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglene = ntilese*strip_byteste;
    const uint64_t segbasee = (uint64_t)w->tidx*seglene;
    const uint64_t total_chunkse = (uint64_t)w->reps*ntilese*nchunkse;
    uint8_t *tslotse = myW;
    int tbade = 0; uint64_t pushede = 0; uint64_t ti_ctre = 0;
    while (pushede<total_chunkse && pushede<2 && !tbade) {
        uint64_t sre = pushede/nchunkse; uint32_t tire = (uint32_t)(sre%ntilese); uint64_t cire = pushede%nchunkse;
        uint64_t tilere = nkte-cire*128ull; if (tilere>128ull) tilere=128ull;
        uint8_t *slote = tslotse + (pushede%2)*cstridee;
        if (!gg_push(r,(dma_addr_t)(uintptr_t)slote,(dma_addr_t)(uintptr_t)(w->ddr+segbasee+(uint64_t)tire*strip_byteste+cire*131072ull),(size_t)(tilere*1024ull))) tbade=2; else pushede++;
    }
    HVX_VectorPair acce = Q6_W_vzero();
    for (uint64_t cidxe=0; cidxe<total_chunkse && !tbade; cidxe++) {
        uint64_t cire2 = cidxe%nchunkse;
        uint64_t tilere2 = nkte-cire2*128ull; if (tilere2>128ull) tilere2=128ull;
        { volatile dma_descriptor_2d *d9e = &r->desc[r->pop_idx]; while (!d9e->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slote2 = tslotse + (cidxe%2)*cstridee;
        if (cire2==0) acce = Q6_W_vzero();
        for (uint64_t tre=0; tre<tilere2; tre++) {
            const HVX_Vector *wpe = (const HVX_Vector *)(slote2 + tre*1024ull);
            const HVX_Vector *ape = (const HVX_Vector *)(act_lo + (cire2*128ull+tre)*2048ull);
            for (int ie=0;ie<8;ie++) {
                HVX_VectorPair upe = Q6_Wuh_vunpack_Vub(wpe[ie]);
                HVX_VectorPair kpe = Q6_W_vdeal_VVR(Q6_V_hi_W(upe), Q6_V_lo_W(upe), -4);
                HVX_Vector w0e = f8_e4m3_to_f16_c(Q6_V_lo_W(kpe), m7f_e, s80_e, reb_e, sub_e, min_e);
                HVX_Vector w1e = f8_e4m3_to_f16_c(Q6_V_hi_W(kpe), m7f_e, s80_e, reb_e, sub_e, min_e);
                acce = Q6_Wsf_vmpyacc_WsfVhfVhf(acce, w0e, ape[2*ie]);
                acce = Q6_Wsf_vmpyacc_WsfVhfVhf(acce, w1e, ape[2*ie+1]);
            }
        }
        if (cire2==nchunkse-1) {
            uint32_t tire2 = (uint32_t)ti_ctre; ti_ctre++; if (ti_ctre>=ntilese) ti_ctre=0;
            uint32_t r0e = tire2*32;
            uint32_t cnte = nrows-r0e<32?(nrows-r0e):32;
            HVX_Vector vacce = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(acce), Q6_V_hi_W(acce));
            if (cnte==32) { *(HVX_Vector *)(oV+r0e) = vacce; }
            else { *(HVX_Vector *)vtmp = vacce; for (uint32_t je=0;je<cnte;je++) oV[r0e+je] = ((float *)vtmp)[je]; }
        }
        if (pushede<total_chunkse) {
            uint64_t sre2 = pushede/nchunkse; uint32_t tire3 = (uint32_t)(sre2%ntilese); uint64_t cire3 = pushede%nchunkse;
            uint64_t tilere3 = nkte-cire3*128ull; if (tilere3>128ull) tilere3=128ull;
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slote2,(dma_addr_t)(uintptr_t)(w->ddr+segbasee+(uint64_t)tire3*strip_byteste+cire3*131072ull),(size_t)(tilere3*1024ull))) tbade=2; else pushede++;
        }
    }
    return tbade;
}
/* BF16 (mode 701, Wave 2, the float-kernels-plan design note
   ): dedicated chunked-strip loop as a noinline helper
   cloned from tiled_700_run (shipped 128KiB chunked-strip skeleton:
   64-tile chunks, depth-2 ring, accumulator persists across chunks,
   incremental push/ti counters, HVX tail store; generic tiled loop
   untouched, no condition added there). Tile = 2048B (32 rows x 32 K
   bf16, vec cp = cols {2cp,2cp+1} x rows, halfword pair*32+row).
   DEVIATION from the planned sketch (code reality): Q6_Ww_vunpack_Vh
   is SPLIT-HALF (lo_W = first 32 halfwords, hi_W = last 32), not
   even/odd like vcvt/mpyacc -- proven by the shipped 646 vunpack
   chain (lo=kt, hi=kt+1 over sequential host layout) and by the
   baseline flat kernel's consecutive-k pairing; first smoke with
   the sketch's even/odd (700) layout measured cosine=-0.109 FAIL
   (probe log not published), fixed by the pair*32+row host layout
   (op count/tile unchanged). Inner per cp (baseline
   flat_vec_dot_bf16_f32 form, hvx-mm-kernels-float.h:259-261,
   re-laned to rows):
   p = Ww_vunpack_Vh(w[cp]) (lo_W = k0 rows, hi_W = k1 rows),
   w0 = Vw_vasl(lo,16), w1 = Vw_vasl(hi,16) (exact bf16->f32 <<16),
   vacc += vmpy(w0, asplat[2cp]) + vmpy(w1, asplat[2cp+1]) with f32
   splat acts (vec v = act[kt*32+v] in all lanes, 4096B/kt like 702).
   160 ops/tile incl loads (16w+32a loads, 16 vunpack + 32 vasl +
   32 vmpy + 32 vadd). Exact class: bf16 weights exact <<16, f32 acts
   exact, f32 accumulate (Stage-0 probe an unpublished log: exhaustive
   65536 codes bit-exact vs ggml_bf16_to_fp32_row, headline SIM margin
   325x). NO host downconversion to f16 (deliberate divergence from
   baseline tiled F32/BF16->f16 lossy repack). 512 B/256
   transferred = payload = native-eq; ppb_for(701)=512,
   tiled_tile_bytes(701)=2048, tiled_act_per_kt(701)=4096 (700/702
   canonical values unchanged), wbuf mode-701 arm = 700 clone. The
   2048ull literals here, tiled_tile_bytes(701), ppb_for(701) and host
   tb620 move together. Explicit-select only; no alias/default flip. */
__attribute__((noinline)) int tiled_701_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb; (void)mask0F; (void)lut; (void)eightB; (void)fourB; (void)f32_32;
    (void)maskLo16W; (void)mask03b; (void)q6_i32; (void)q6_onehf; (void)one16;
    const uint64_t nktb = w->K/32;
    const uint64_t strip_bytesb = nktb*2048ull;
    const uint64_t chunk_bytesb = strip_bytesb<131072ull?strip_bytesb:131072ull;
    const uint64_t cstrideb = ((chunk_bytesb+32767ull)/32768ull)*32768ull;
    const uint64_t nchunksb = (nktb+63ull)/64ull;
    const uint64_t ntilesb = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglenb = ntilesb*strip_bytesb;
    const uint64_t segbaseb = (uint64_t)w->tidx*seglenb;
    const uint64_t total_chunksb = (uint64_t)w->reps*ntilesb*nchunksb;
    uint8_t *tslotsb = myW;
    int tbadb = 0; uint64_t pushedb = 0; uint64_t ti_ctrb = 0;
    while (pushedb<total_chunksb && pushedb<2 && !tbadb) {
        uint64_t sb = pushedb/nchunksb; uint32_t tib = (uint32_t)(sb%ntilesb); uint64_t cib = pushedb%nchunksb;
        uint64_t tileb = nktb-cib*64ull; if (tileb>64ull) tileb=64ull;
        uint8_t *slotb = tslotsb + (pushedb%2)*cstrideb;
        if (!gg_push(r,(dma_addr_t)(uintptr_t)slotb,(dma_addr_t)(uintptr_t)(w->ddr+segbaseb+(uint64_t)tib*strip_bytesb+cib*131072ull),(size_t)(tileb*2048ull))) tbadb=2; else pushedb++;
    }
    HVX_Vector vaccb = zero;
    for (uint64_t cidxb=0; cidxb<total_chunksb && !tbadb; cidxb++) {
        uint64_t cib2 = cidxb%nchunksb;
        uint64_t tileb2 = nktb-cib2*64ull; if (tileb2>64ull) tileb2=64ull;
        { volatile dma_descriptor_2d *d9b = &r->desc[r->pop_idx]; while (!d9b->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slotb2 = tslotsb + (cidxb%2)*cstrideb;
        if (cib2==0) vaccb = zero;
        for (uint64_t trb=0; trb<tileb2; trb++) {
            const HVX_Vector *wpb = (const HVX_Vector *)(slotb2 + trb*2048ull);
            const HVX_Vector *apb = (const HVX_Vector *)(act_lo + (cib2*64ull+trb)*4096ull);
            #pragma unroll
            for (int cp=0;cp<16;cp++) {
                HVX_VectorPair pb = Q6_Ww_vunpack_Vh(wpb[cp]);
                HVX_Vector w0b = Q6_Vw_vasl_VwR(Q6_V_lo_W(pb), 16);
                HVX_Vector w1b = Q6_Vw_vasl_VwR(Q6_V_hi_W(pb), 16);
                vaccb = Q6_Vsf_vadd_VsfVsf(vaccb, Q6_Vsf_vmpy_VsfVsf(w0b, apb[2*cp]));
                vaccb = Q6_Vsf_vadd_VsfVsf(vaccb, Q6_Vsf_vmpy_VsfVsf(w1b, apb[2*cp+1]));
            }
        }
        if (cib2==nchunksb-1) {
            uint32_t tib2 = (uint32_t)ti_ctrb; ti_ctrb++; if (ti_ctrb>=ntilesb) ti_ctrb=0;
            uint32_t r0b = tib2*32;
            uint32_t cntb = nrows-r0b<32?(nrows-r0b):32;
            if (cntb==32) { *(HVX_Vector *)(oV+r0b) = vaccb; }
            else { *(HVX_Vector *)vtmp = vaccb; for (uint32_t jb=0;jb<cntb;jb++) oV[r0b+jb] = ((float *)vtmp)[jb]; }
        }
        if (pushedb<total_chunksb) {
            uint64_t sb2 = pushedb/nchunksb; uint32_t tib3 = (uint32_t)(sb2%ntilesb); uint64_t cib3 = pushedb%nchunksb;
            uint64_t tileb3 = nktb-cib3*64ull; if (tileb3>64ull) tileb3=64ull;
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slotb2,(dma_addr_t)(uintptr_t)(w->ddr+segbaseb+(uint64_t)tib3*strip_bytesb+cib3*131072ull),(size_t)(tileb3*2048ull))) tbadb=2; else pushedb++;
        }
    }
    return tbadb;
}
/* Q2_K:
  dedicated 663 loop as a noinline helper in the
   tiled_665_run form above (fully separate strip loop, dispatch once per
   worker — NOT an inline block in gemv_worker and NOT in the generic
   tiled loop; the pace audit proved additions there collapse sibling
   modes, and the Q5_K merge applied the same adaptation to 665).
   Skeleton is the pace-fix v3 form (constants-as-params, incremental
   push/ti counters instead of %ntiles, HVX tail store instead of memcpy);
   arithmetic/decode identical to the block it came from: 768B tiles [256B 2-bit
   plane][dvA fp32 @256][evA @384][dvB @512][evB @640], low2 extraction
   (g0..3 -> sA, g4..7 -> sB) + 660 one-add epilogue extended with
   -(evA+evB). 664 fp16 variant BUILT (separate helper below): Stage-0 SIMQ2K margin 1.63x < 2x gate overridden deliberately (probe log not published). The 768ull literal,
   tiled_tile_bytes(663), ppb_for(663)=64 and host tb620 move together. */
__attribute__((noinline)) int tiled_663_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)mask0F;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nktq2 = w->K/32;
    const uint64_t strip_bytesq2 = nktq2*768ull;
    const uint64_t tstrideq2 = ((strip_bytesq2+32767ull)/32768ull)*32768ull;
    const uint64_t ntilesq2 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglenq2 = ntilesq2*strip_bytesq2;
    const uint64_t segbaseq2 = (uint64_t)w->tidx*seglenq2;
    const uint64_t total_stripsq2 = (uint64_t)w->reps*ntilesq2;
    uint8_t *tslotsq2 = myW;
    int tbadq2 = 0; uint64_t pushedq2 = 0; uint64_t push_offq2 = 0; uint64_t ti_ctrq2 = 0;
    while (pushedq2<total_stripsq2 && pushedq2<2 && !tbadq2) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslotsq2+(pushedq2%2)*tstrideq2),(dma_addr_t)(uintptr_t)(w->ddr+segbaseq2+push_offq2),(size_t)strip_bytesq2)) tbadq2=2; else { pushedq2++; push_offq2+=strip_bytesq2; if (push_offq2>=seglenq2) push_offq2=0; }
    }
    for (uint64_t sidxq2=0; sidxq2<total_stripsq2 && !tbadq2; sidxq2++) {
        { volatile dma_descriptor_2d *d9q2 = &r->desc[r->pop_idx]; while (!d9q2->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slotq2 = tslotsq2 + (sidxq2%2)*tstrideq2;
        uint32_t tiq2 = (uint32_t)ti_ctrq2; ti_ctrq2++; if (ti_ctrq2>=ntilesq2) ti_ctrq2=0; uint32_t r0q2 = tiq2*32;
        uint32_t cntq2 = nrows-r0q2<32?(nrows-r0q2):32;
        HVX_Vector vaccq2 = zero;
        for (uint64_t ktq2=0; ktq2<nktq2; ktq2++) {
            const uint8_t *tileq2 = slotq2 + ktq2*768ull;
            const HVX_Vector *wpq2 = (const HVX_Vector *)tileq2;
            const HVX_Vector *apq2 = (const HVX_Vector *)(act_lo + ktq2*1024);
            HVX_Vector v0q2 = wpq2[0], v1q2 = wpq2[1]; /* plane vecs: g0..3 / g4..7 */
            HVX_Vector sAq2 = zero, sBq2 = zero;
            sAq2 = Q6_Vw_vrmpyacc_VwVbVb(sAq2, Q6_V_vand_VV(v0q2, mask03b), apq2[0]);
            sAq2 = Q6_Vw_vrmpyacc_VwVbVb(sAq2, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v0q2, 2), mask03b), apq2[1]);
            sAq2 = Q6_Vw_vrmpyacc_VwVbVb(sAq2, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v0q2, 4), mask03b), apq2[2]);
            sAq2 = Q6_Vw_vrmpyacc_VwVbVb(sAq2, Q6_Vub_vlsr_VubR(v0q2, 6), apq2[3]);
            sBq2 = Q6_Vw_vrmpyacc_VwVbVb(sBq2, Q6_V_vand_VV(v1q2, mask03b), apq2[4]);
            sBq2 = Q6_Vw_vrmpyacc_VwVbVb(sBq2, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v1q2, 2), mask03b), apq2[5]);
            sBq2 = Q6_Vw_vrmpyacc_VwVbVb(sBq2, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v1q2, 4), mask03b), apq2[6]);
            sBq2 = Q6_Vw_vrmpyacc_VwVbVb(sBq2, Q6_Vub_vlsr_VubR(v1q2, 6), apq2[7]);
            { /* 663 exact epilogue (660 one-add form extended with -ev, 8 ops: equals2+vmpy2+vadd(products)+vadd(evs)+vsub+vadd(vacc)): vacc += (sf(sA)*dvA+sf(sB)*dvB) - (evA+evB). One vacc rounding per tile (660 form); the two-add form measured signature 5.66e-4 vs this form's target 3-5e-4 band (an unpublished log). */
                HVX_Vector dvAq2 = *(const HVX_Vector *)(tileq2+256);
                HVX_Vector evAq2 = *(const HVX_Vector *)(tileq2+384);
                HVX_Vector dvBq2 = *(const HVX_Vector *)(tileq2+512);
                HVX_Vector evBq2 = *(const HVX_Vector *)(tileq2+640);
                HVX_Vector pq2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sAq2), dvAq2), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sBq2), dvBq2));
                vaccq2 = Q6_Vsf_vadd_VsfVsf(vaccq2, Q6_Vsf_vsub_VsfVsf(pq2, Q6_Vsf_vadd_VsfVsf(evAq2, evBq2)));
            }
        }
        if (cntq2==32) { *(HVX_Vector *)(oV+r0q2) = vaccq2; }
        else { *(HVX_Vector *)vtmp = vaccq2; for (uint32_t jq2=0;jq2<cntq2;jq2++) oV[r0q2+jq2] = ((float *)vtmp)[jq2]; }
        if (pushedq2<total_stripsq2) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slotq2,(dma_addr_t)(uintptr_t)(w->ddr+segbaseq2+push_offq2),(size_t)strip_bytesq2)) tbadq2=2; else { pushedq2++; push_offq2+=strip_bytesq2; if (push_offq2>=seglenq2) push_offq2=0; }
        }
    }
    return tbadq2;
}
/* Q2_K fp16 (mode 664, q2kopt; accepted for the fp16 dv/ev
   accuracy class: SIMQ2K margin 1.63x < plan 2x gate, logs/
   r22q2kopt-probe.txt; explicit-select ONLY -- no alias/default flip,
   663 remains canonical exact, untouched): dedicated noinline helper
   in the tiled_663_run pace-fix form (separate strip loop, dispatch
   once per worker, slack-free wbuf via the generic tiled path,
   constants-as-params, incremental counters, HVX tail store; generic
   tiled loop untouched). 512B tiles [256B 2-bit plane][128B fp16
   pairs [dvA,evA] @256][128B pairs [dvB,evB] @384] = 128 B/256
   transferred (vs 663's 768B/192). Decode identical to 663 (12
   low2 + 8 vrmpyacc); epilogue clones 680: one Wsf_vcvt per pair vec
   (lo=dvs, hi=evs) + 663 one-add form = 10 ops (2 vcvt + 2 equals +
   2 vmpy + vadd(prod) + vadd(evs) + vsub + vadd(vacc)); 42 ops/tile
   incl loads (12 loads [2w+8a+2s]). NOT exact-class (fp16 dv/ev
   rounding, 680 class); signature must match host SIMQ2K-664.
   The 512ull literal, tiled_tile_bytes(664), ppb_for(664)=64 and host
   tb620 move together. */
__attribute__((noinline)) int tiled_664_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)mask0F;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nktx4 = w->K/32;
    const uint64_t strip_bytesx4 = nktx4*512ull;
    const uint64_t tstridex4 = ((strip_bytesx4+32767ull)/32768ull)*32768ull;
    const uint64_t ntilesx4 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglenx4 = ntilesx4*strip_bytesx4;
    const uint64_t segbasex4 = (uint64_t)w->tidx*seglenx4;
    const uint64_t total_stripsx4 = (uint64_t)w->reps*ntilesx4;
    uint8_t *tslotsx4 = myW;
    int tbadx4 = 0; uint64_t pushedx4 = 0; uint64_t push_offx4 = 0; uint64_t ti_ctrx4 = 0;
    while (pushedx4<total_stripsx4 && pushedx4<2 && !tbadx4) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslotsx4+(pushedx4%2)*tstridex4),(dma_addr_t)(uintptr_t)(w->ddr+segbasex4+push_offx4),(size_t)strip_bytesx4)) tbadx4=2; else { pushedx4++; push_offx4+=strip_bytesx4; if (push_offx4>=seglenx4) push_offx4=0; }
    }
    for (uint64_t sidxq4=0; sidxq4<total_stripsx4 && !tbadx4; sidxq4++) {
        { volatile dma_descriptor_2d *d9x4 = &r->desc[r->pop_idx]; while (!d9x4->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slotx4 = tslotsx4 + (sidxq4%2)*tstridex4;
        uint32_t tiq4 = (uint32_t)ti_ctrx4; ti_ctrx4++; if (ti_ctrx4>=ntilesx4) ti_ctrx4=0; uint32_t r0q4 = tiq4*32;
        uint32_t cntq4 = nrows-r0q4<32?(nrows-r0q4):32;
        HVX_Vector vaccq4 = zero;
        for (uint64_t ktq4=0; ktq4<nktx4; ktq4++) {
            const uint8_t *tileq4 = slotx4 + ktq4*512ull;
            const HVX_Vector *wpq4 = (const HVX_Vector *)tileq4;
            const HVX_Vector *apq4 = (const HVX_Vector *)(act_lo + ktq4*1024);
            HVX_Vector v0q4 = wpq4[0], v1q4 = wpq4[1]; /* plane vecs: g0..3 / g4..7 */
            HVX_Vector sAq4 = zero, sBq4 = zero;
            sAq4 = Q6_Vw_vrmpyacc_VwVbVb(sAq4, Q6_V_vand_VV(v0q4, mask03b), apq4[0]);
            sAq4 = Q6_Vw_vrmpyacc_VwVbVb(sAq4, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v0q4, 2), mask03b), apq4[1]);
            sAq4 = Q6_Vw_vrmpyacc_VwVbVb(sAq4, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v0q4, 4), mask03b), apq4[2]);
            sAq4 = Q6_Vw_vrmpyacc_VwVbVb(sAq4, Q6_Vub_vlsr_VubR(v0q4, 6), apq4[3]);
            sBq4 = Q6_Vw_vrmpyacc_VwVbVb(sBq4, Q6_V_vand_VV(v1q4, mask03b), apq4[4]);
            sBq4 = Q6_Vw_vrmpyacc_VwVbVb(sBq4, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v1q4, 2), mask03b), apq4[5]);
            sBq4 = Q6_Vw_vrmpyacc_VwVbVb(sBq4, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v1q4, 4), mask03b), apq4[6]);
            sBq4 = Q6_Vw_vrmpyacc_VwVbVb(sBq4, Q6_Vub_vlsr_VubR(v1q4, 6), apq4[7]);
            { /* 664 fp16 epilogue (680 vcvt split + 663 one-add form, 10 ops) */
                HVX_VectorPair pAq4 = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(tileq4+256));
                HVX_VectorPair pBq4 = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(tileq4+384));
                HVX_Vector pq4 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sAq4), Q6_V_lo_W(pAq4)), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sBq4), Q6_V_lo_W(pBq4)));
                vaccq4 = Q6_Vsf_vadd_VsfVsf(vaccq4, Q6_Vsf_vsub_VsfVsf(pq4, Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(pAq4), Q6_V_hi_W(pBq4))));
            }
        }
        if (cntq4==32) { *(HVX_Vector *)(oV+r0q4) = vaccq4; }
        else { *(HVX_Vector *)vtmp = vaccq4; for (uint32_t jq4=0;jq4<cntq4;jq4++) oV[r0q4+jq4] = ((float *)vtmp)[jq4]; }
        if (pushedx4<total_stripsx4) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slotx4,(dma_addr_t)(uintptr_t)(w->ddr+segbasex4+push_offx4),(size_t)strip_bytesx4)) tbadx4=2; else { pushedx4++; push_offx4+=strip_bytesx4; if (push_offx4>=seglenx4) push_offx4=0; }
        }
    }
    return tbadx4;
}
/* Q2_K exact int-accum (mode 667, q2kopt; EXACT class): dedicated
   noinline helper in the tiled_663_run pace-fix form (separate strip
   loop, dispatch once per worker, slack-free wbuf, incremental
   counters, HVX tail store; generic tiled loop untouched). Baseline
   int-accum design (research S2.1 stretch): 384B padded tiles (336B
   nominal: 256B 2-bit plane @0 [663 layout] + raw scale bytes @256
   [byteA rows @256, byteB rows @288] + dd scatter @320 [d/-dmin fp16
   halves], @336..383 zero pad) = 96 B/256 transferred (vs 663
   768B/192). Per tile: low2 decode + vrmpy dots (identical to 663),
   baseline q2_k_scale_pairs extraction, vshuffe dot pairing +
   vdmpy_sat halfword-pair accumulation of isum=SUM sc*(q.a) and
   msum=SUM m*asum16 (asum16 from act-stream vec8 -- production
   act-sum form, baseline v_act[9] analogue; NO host-folded ev in
   the weight tile, unlike 663/664/665/680 harness form). Per
   super-block (8 tiles, unrolled inner loop): baseline
   q2_k_load_dmin vmux/vror gather -> d/-dmin fp32 vecs, epilogue
   vacc += d*isum + (-dmin)*msum (int32 accumulators reset per
   super-block). ~46 ops/tile incl loads + amortized gather/epilogue
   (12+8+4+5 + ~4.6). Gate evidence: compute-only issue probe 668
   measured 11.82 Gops/s >= 9.5 (probe log not published);
   vdmpy_sat saturation (saturates, no wrap) + halfword lane probes
   PASS (probe log not published). Legit ranges cannot
   saturate: |dot16|<=6096, |isum|<=182880/SB, |msum|<=60960/SB.
   The 384ull literals, tiled_tile_bytes(667)=384, ppb_for(667)=64,
   tiled_act_per_kt(667)=1152 and host tb620 move together. */
__attribute__((noinline)) int tiled_667_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)q6_i32;
    (void)q6_onehf;
    const uint64_t nkt7 = w->K/32; /* multiple of 8 (host K%256 gate) */
    const uint64_t strip_bytes7 = nkt7*384ull;
    const uint64_t tstride7 = ((strip_bytes7+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles7 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen7 = ntiles7*strip_bytes7;
    const uint64_t segbase7 = (uint64_t)w->tidx*seglen7;
    const uint64_t total_strips7 = (uint64_t)w->reps*ntiles7;
    uint8_t *tslots7 = myW;
    int tbad7 = 0; uint64_t pushed7 = 0; uint64_t push_off7 = 0; uint64_t ti_ctr7 = 0;
    while (pushed7<total_strips7 && pushed7<2 && !tbad7) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots7+(pushed7%2)*tstride7),(dma_addr_t)(uintptr_t)(w->ddr+segbase7+push_off7),(size_t)strip_bytes7)) tbad7=2; else { pushed7++; push_off7+=strip_bytes7; if (push_off7>=seglen7) push_off7=0; }
    }
    for (uint64_t sidx7=0; sidx7<total_strips7 && !tbad7; sidx7++) {
        { volatile dma_descriptor_2d *d97 = &r->desc[r->pop_idx]; while (!d97->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot7 = tslots7 + (sidx7%2)*tstride7;
        uint32_t ti7 = (uint32_t)ti_ctr7; ti_ctr7++; if (ti_ctr7>=ntiles7) ti_ctr7=0; uint32_t r07 = ti7*32;
        uint32_t cnt7 = nrows-r07<32?(nrows-r07):32;
        HVX_Vector vacc7 = zero;
        for (uint64_t ktb7=0; ktb7<nkt7; ktb7+=8) {
            HVX_Vector isum7 = zero, msum7 = zero;
            #pragma unroll
            for (int sub7=0; sub7<8; sub7++) {
                const uint64_t kt7 = ktb7 + (uint64_t)sub7;
                const uint8_t *tile7 = slot7 + kt7*384ull;
                const HVX_Vector *wp7 = (const HVX_Vector *)tile7;
                const HVX_Vector *ap7 = (const HVX_Vector *)(act_lo + kt7*1152);
                HVX_Vector v07 = wp7[0], v17 = wp7[1]; /* plane vecs: g0..3 / g4..7 */
                HVX_Vector sA7 = zero, sB7 = zero;
                sA7 = Q6_Vw_vrmpyacc_VwVbVb(sA7, Q6_V_vand_VV(v07, mask03b), ap7[0]);
                sA7 = Q6_Vw_vrmpyacc_VwVbVb(sA7, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v07, 2), mask03b), ap7[1]);
                sA7 = Q6_Vw_vrmpyacc_VwVbVb(sA7, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v07, 4), mask03b), ap7[2]);
                sA7 = Q6_Vw_vrmpyacc_VwVbVb(sA7, Q6_Vub_vlsr_VubR(v07, 6), ap7[3]);
                sB7 = Q6_Vw_vrmpyacc_VwVbVb(sB7, Q6_V_vand_VV(v17, mask03b), ap7[4]);
                sB7 = Q6_Vw_vrmpyacc_VwVbVb(sB7, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v17, 2), mask03b), ap7[5]);
                sB7 = Q6_Vw_vrmpyacc_VwVbVb(sB7, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v17, 4), mask03b), ap7[6]);
                sB7 = Q6_Vw_vrmpyacc_VwVbVb(sB7, Q6_Vub_vlsr_VubR(v17, 6), ap7[7]);
                { /* baseline q2_k_scale_pairs + q2_k_int_accum (probe669-verified lanes) */
                    HVX_Vector vh7 = Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(*(const HVX_Vector *)(tile7+256))));
                    HVX_Vector sc27 = Q6_V_vand_VV(vh7, Q6_Vh_vsplat_R(0x000F));
                    HVX_Vector mn27 = Q6_Vuh_vlsr_VuhR(vh7, 4);
                    HVX_VectorPair sp7 = Q6_W_vcombine_VV(sB7, sA7);
                    HVX_Vector s27 = Q6_Vh_vshuffe_VhVh(Q6_V_hi_W(sp7), Q6_V_lo_W(sp7));
                    isum7 = Q6_Vw_vadd_VwVw(isum7, Q6_Vw_vdmpy_VhVh_sat(s27, sc27));
                    msum7 = Q6_Vw_vadd_VwVw(msum7, Q6_Vw_vdmpy_VhVh_sat(mn27, ap7[8])); /* vec8 = [asumA,asumB] pairs */
                }
            }
            { /* per-super-block epilogue: baseline q2_k_load_dmin gather (probe669-verified) + int_scale form (no act-scale factor: qa units) */
                HVX_Vector vdd7 = zero, vd7, vm7;
                #pragma unroll
                for (int j7=0;j7<8;j7++) {
                    HVX_Vector v7 = *(const HVX_Vector *)(slot7 + (ktb7+(uint64_t)j7)*384ull + 256);
                    vdd7 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(16*j7), vdd7, (HVX_Vector)Q6_V_vror_VR(v7, (64-16*j7)&127));
                }
                { HVX_VectorPred qlo7 = Q6_Q_vsetq_R(64); HVX_Vector vr7 = (HVX_Vector)Q6_V_vror_VR(vdd7, 64); vd7 = Q6_V_vmux_QVV(qlo7, vdd7, vr7); vm7 = Q6_V_vmux_QVV(qlo7, vr7, vdd7); }
                HVX_Vector d327 = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vd7), one16));
                HVX_Vector m327 = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vm7), one16));
                vacc7 = Q6_Vsf_vadd_VsfVsf(vacc7, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(isum7), d327), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(msum7), m327)));
            }
        }
        if (cnt7==32) { *(HVX_Vector *)(oV+r07) = vacc7; }
        else { *(HVX_Vector *)vtmp = vacc7; for (uint32_t j7=0;j7<cnt7;j7++) oV[r07+j7] = ((float *)vtmp)[j7]; }
        if (pushed7<total_strips7) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot7,(dma_addr_t)(uintptr_t)(w->ddr+segbase7+push_off7),(size_t)strip_bytes7)) tbad7=2; else { pushed7++; push_off7+=strip_bytes7; if (push_off7>=seglen7) push_off7=0; }
        }
    }
    return tbad7;
}
/* diag kin 668 (compute-only issue probe for the 667 gate, sub100
   plan S4.4/S8: proceed with 667 only if measured issue >=9.5 Gops/s):
   verbatim clone of tiled_663_run loop body (42 ops/tile incl loads)
   inside a 32x compute-repeat loop per DMA'd strip; vacc reset per
   repeat, only the last repeat's result is stored (identical math to
   663, signature must match 663 exactly). DMA fetched once per strip,
   so elapsed time at reps>=1 measures the loop's compute issue rate
   (ops = tiles x 32 x 42) with the 192 B/256 DMA cap removed. Kept as
   a separate helper so tiled_663_run codegen/pace is untouched
   (712/714 diag-kin precedent). */
__attribute__((noinline)) int tiled_668diag_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)mask0F;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nkt8d = w->K/32;
    const uint64_t strip_bytes8d = nkt8d*768ull;
    const uint64_t tstride8d = ((strip_bytes8d+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles8d = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen8d = ntiles8d*strip_bytes8d;
    const uint64_t segbase8d = (uint64_t)w->tidx*seglen8d;
    const uint64_t total_strips8d = (uint64_t)w->reps*ntiles8d;
    uint8_t *tslots8d = myW;
    int tbad8d = 0; uint64_t pushed8d = 0; uint64_t push_off8d = 0; uint64_t ti_ctr8d = 0;
    while (pushed8d<total_strips8d && pushed8d<2 && !tbad8d) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots8d+(pushed8d%2)*tstride8d),(dma_addr_t)(uintptr_t)(w->ddr+segbase8d+push_off8d),(size_t)strip_bytes8d)) tbad8d=2; else { pushed8d++; push_off8d+=strip_bytes8d; if (push_off8d>=seglen8d) push_off8d=0; }
    }
    for (uint64_t sidx8d=0; sidx8d<total_strips8d && !tbad8d; sidx8d++) {
        { volatile dma_descriptor_2d *d98d = &r->desc[r->pop_idx]; while (!d98d->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot8d = tslots8d + (sidx8d%2)*tstride8d;
        uint32_t ti8d = (uint32_t)ti_ctr8d; ti_ctr8d++; if (ti_ctr8d>=ntiles8d) ti_ctr8d=0; uint32_t r08d = ti8d*32;
        uint32_t cnt8d = nrows-r08d<32?(nrows-r08d):32;
        HVX_Vector vacc8d = zero;
        for (uint32_t crep8d=0; crep8d<32; crep8d++) {
        vacc8d = zero;
        for (uint64_t kt8d=0; kt8d<nkt8d; kt8d++) {
            const uint8_t *tile8d = slot8d + kt8d*768ull;
            const HVX_Vector *wp8d = (const HVX_Vector *)tile8d;
            const HVX_Vector *ap8d = (const HVX_Vector *)(act_lo + kt8d*1024);
            HVX_Vector v08d = wp8d[0], v18d = wp8d[1]; /* plane vecs: g0..3 / g4..7 (663 clone) */
            HVX_Vector sA8d = zero, sB8d = zero;
            sA8d = Q6_Vw_vrmpyacc_VwVbVb(sA8d, Q6_V_vand_VV(v08d, mask03b), ap8d[0]);
            sA8d = Q6_Vw_vrmpyacc_VwVbVb(sA8d, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v08d, 2), mask03b), ap8d[1]);
            sA8d = Q6_Vw_vrmpyacc_VwVbVb(sA8d, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v08d, 4), mask03b), ap8d[2]);
            sA8d = Q6_Vw_vrmpyacc_VwVbVb(sA8d, Q6_Vub_vlsr_VubR(v08d, 6), ap8d[3]);
            sB8d = Q6_Vw_vrmpyacc_VwVbVb(sB8d, Q6_V_vand_VV(v18d, mask03b), ap8d[4]);
            sB8d = Q6_Vw_vrmpyacc_VwVbVb(sB8d, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v18d, 2), mask03b), ap8d[5]);
            sB8d = Q6_Vw_vrmpyacc_VwVbVb(sB8d, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v18d, 4), mask03b), ap8d[6]);
            sB8d = Q6_Vw_vrmpyacc_VwVbVb(sB8d, Q6_Vub_vlsr_VubR(v18d, 6), ap8d[7]);
            {
                HVX_Vector dvA8d = *(const HVX_Vector *)(tile8d+256);
                HVX_Vector evA8d = *(const HVX_Vector *)(tile8d+384);
                HVX_Vector dvB8d = *(const HVX_Vector *)(tile8d+512);
                HVX_Vector evB8d = *(const HVX_Vector *)(tile8d+640);
                HVX_Vector p8d = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sA8d), dvA8d), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sB8d), dvB8d));
                vacc8d = Q6_Vsf_vadd_VsfVsf(vacc8d, Q6_Vsf_vsub_VsfVsf(p8d, Q6_Vsf_vadd_VsfVsf(evA8d, evB8d)));
            }
        }
        } /* crep8d */
        if (cnt8d==32) { *(HVX_Vector *)(oV+r08d) = vacc8d; }
        else { *(HVX_Vector *)vtmp = vacc8d; for (uint32_t j8d=0;j8d<cnt8d;j8d++) oV[r08d+j8d] = ((float *)vtmp)[j8d]; }
        if (pushed8d<total_strips8d) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot8d,(dma_addr_t)(uintptr_t)(w->ddr+segbase8d+push_off8d),(size_t)strip_bytes8d)) tbad8d=2; else { pushed8d++; push_off8d+=strip_bytes8d; if (push_off8d>=seglen8d) push_off8d=0; }
        }
    }
    return tbad8d;
}
/* F32 (mode 702, the float-kernels-plan design note):
   independent fp32 dot/strip kernel in the tiled_663_run pace-fix form
   (noinline helper, constants-as-params, incremental push/ti counters,
   HVX tail store; generic tiled loop untouched). Tile = 4096 B (32 vecs:
   vec k lanes = w[row,k] f32, rows in lanes); act vec k = host-staged f32
   splat of act[kt*32+k]. Inner: 32x (vmpy+vadd f32) per tile (128 ops/tile
   incl. loads) -- HVX v81 has no fused f32 MAC. CHUNKED STRIP:
   full-K strip at K8192 = 1 MiB (depth2 x nth8 = 16 MiB > 8 MiB VTCM), so
   DMA moves fixed 128 KiB K-chunks (32 tiles; partial final chunk natural
   for K%1024 != 0, host gate K%256), vacc persists across chunks of a
   strip and stores only after the last chunk. wbuf_bytes_for(702) sizes
   the 2 chunk slots; tiled_act_bytes(702) sizes the shared f32 act area.
   Exact class: weights/acts native f32, f32 accumulate (Stage-0 probe
   an unpublished log: pack round-trip bit-exact, headline sim margin
   298x). The 4096ull literals, tiled_tile_bytes(702), ppb_for(702)=1024
   and host tb620 move together. */
__attribute__((noinline)) int tiled_702_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)mask0F;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nktf = w->K/32;
    const uint64_t ctf = nktf<32?nktf:32ull; /* 128 KiB chunk = 32 tiles */
    const uint64_t tstridef = (((ctf*4096ull)+32767ull)/32768ull)*32768ull;
    const uint64_t ntilesf = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglenf = ntilesf*nktf*4096ull;
    const uint64_t segbasef = (uint64_t)w->tidx*seglenf;
    const uint64_t nchunksf = (nktf+ctf-1ull)/ctf;
    const uint64_t total_unitsf = (uint64_t)w->reps*ntilesf*nchunksf;
    uint8_t *tslotsf = myW;
    int tbadf = 0; uint64_t pushedf = 0; uint64_t push_offf = 0; uint64_t ti_ctrf = 0; uint64_t ch_ctrf = 0;
    while (pushedf<total_unitsf && pushedf<2 && !tbadf) {
        uint64_t kt0f = (pushedf%nchunksf)*ctf; uint64_t cntf = nktf-kt0f<ctf?nktf-kt0f:ctf;
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslotsf+(pushedf%2)*tstridef),(dma_addr_t)(uintptr_t)(w->ddr+segbasef+push_offf),(size_t)(cntf*4096ull))) tbadf=2; else { pushedf++; push_offf+=cntf*4096ull; if (push_offf>=seglenf) push_offf=0; }
    }
    HVX_Vector vaccf = zero;
    for (uint64_t sidxf=0; sidxf<total_unitsf && !tbadf; sidxf++) {
        { volatile dma_descriptor_2d *d9f = &r->desc[r->pop_idx]; uint64_t a0_wt0f = w->a0_timing_on ? HAP_perf_get_qtimer_count() : 0; while (!d9f->done) { gg_dmpoll(); } if (w->a0_timing_on) { w->a0_inner_dma_wait_ticks += HAP_perf_get_qtimer_count() - a0_wt0f; w->a0_inner_dma_waits++; } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slotf = tslotsf + (sidxf%2)*tstridef;
        const uint64_t kt0f = ch_ctrf*ctf; const uint64_t cntf = nktf-kt0f<ctf?nktf-kt0f:ctf;
        if (ch_ctrf==0) vaccf = zero;
        for (uint64_t ltf=0; ltf<cntf; ltf++) {
            const uint64_t ktgf = kt0f+ltf;
            const HVX_Vector *wpf = (const HVX_Vector *)(slotf + ltf*4096ull);
            const HVX_Vector *apf = (const HVX_Vector *)(act_lo + ktgf*4096ull);
            #pragma unroll
            for (int kf=0;kf<32;kf++) vaccf = Q6_Vsf_vadd_VsfVsf(vaccf, Q6_Vsf_vmpy_VsfVsf(wpf[kf], apf[kf]));
        }
        ch_ctrf++;
        if (ch_ctrf>=nchunksf) {
            ch_ctrf=0;
            uint32_t tif = (uint32_t)ti_ctrf; ti_ctrf++; if (ti_ctrf>=ntilesf) ti_ctrf=0; uint32_t r0f = tif*32;
            uint32_t cntqf = nrows-r0f<32?(nrows-r0f):32;
            /* S-C1 WP-A3 W6 in-body epilogue at the oV store (resid_mode
               0 is the shipped store, byte-identical). NOTE nit R2 arg
               order: unscaled (vacc, resid) vs scaled (resid, vacc,
               scale) -- reversed. Tails fold per element via vtmp. */
            if (cntqf==32) { if (w->resid_mode==1) vaccf = elem_epilogue_add_resid_vacc(vaccf, w->resid + r0f); else if (w->resid_mode==2) vaccf = elem_epilogue_resid_plus_scaled(w->resid + r0f, vaccf, w->resid_scale); *(HVX_Vector *)(oV+r0f) = vaccf; }
            else { *(HVX_Vector *)vtmp = vaccf; for (uint32_t jf=0;jf<cntqf;jf++) { float vf=((float *)vtmp)[jf]; if (w->resid_mode==1) oV[r0f+jf] = vf + w->resid[r0f+jf]; else if (w->resid_mode==2) { volatile float prod = w->resid_scale*vf; oV[r0f+jf] = w->resid[r0f+jf] + prod; } else oV[r0f+jf] = vf; } }
        }
        if (pushedf<total_unitsf) {
            uint64_t kt0pf = (pushedf%nchunksf)*ctf; uint64_t cntpf = nktf-kt0pf<ctf?nktf-kt0pf:ctf;
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slotf,(dma_addr_t)(uintptr_t)(w->ddr+segbasef+push_offf),(size_t)(cntpf*4096ull))) tbadf=2; else { pushedf++; push_offf+=cntpf*4096ull; if (push_offf>=seglenf) push_offf=0; }
        }
    }
    return tbadf;
}

/* Q2_0 (mode 686): dedicated loop as a noinline helper in
   the tiled_663_run/tiled_665_run form above (fully separate strip
   loop, dispatch once per worker - NOT in the generic tiled loop).
   Skeleton is the pace-fix v3 form (constants-as-params, incremental
   push/ti counters, HVX tail store); arithmetic is the 663 low2 plane
   decode collapsed to ONE partial sum (d is constant over the 64-col
   block, hence over the whole 32-col tile - no sA/sB split): 512B
   tiles [256B 2-bit plane][dv fp32 @256][ev fp32 @384], unsigned
   codes 0..3 (the -1 lives in ev=d*asum32(tile), host-folded in the
   tile), epilogue vacc += sf(s)*dv - ev (4 ops). Exact-class: dv is
   fp32(fp16 d) widening (exact), ev one fp32 product of exact
   operands (622/663 class). 36 ops/tile incl. loads (12 decode +
   8 vrmpyacc + 4 epilogue + 12 loads); native 288B/tile (72 B/256)
   vs 512B transferred (128 B/256, ppb 64): compute/issue-bound by
   construction at 2.25 bpw (design note framing - honest
   bound reported as such, not a DMA miss). The 512ull literal,
   tiled_tile_bytes(686), ppb_for(686)=64 and host tb620 move
   together. 687 Q1_0 built in Wave 2 as tiled_687_run below. */
__attribute__((noinline)) int tiled_686_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)mask0F;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nkt20 = w->K/32;
    const uint64_t strip_bytes20 = nkt20*512ull;
    const uint64_t tstride20 = ((strip_bytes20+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles20 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen20 = ntiles20*strip_bytes20;
    const uint64_t segbase20 = (uint64_t)w->tidx*seglen20;
    const uint64_t total_strips20 = (uint64_t)w->reps*ntiles20;
    uint8_t *tslots20 = myW;
    int tbad20 = 0; uint64_t pushed20 = 0; uint64_t push_off20 = 0; uint64_t ti_ctr20 = 0;
    while (pushed20<total_strips20 && pushed20<2 && !tbad20) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots20+(pushed20%2)*tstride20),(dma_addr_t)(uintptr_t)(w->ddr+segbase20+push_off20),(size_t)strip_bytes20)) tbad20=2; else { pushed20++; push_off20+=strip_bytes20; if (push_off20>=seglen20) push_off20=0; }
    }
    for (uint64_t sidx20=0; sidx20<total_strips20 && !tbad20; sidx20++) {
        { volatile dma_descriptor_2d *d920 = &r->desc[r->pop_idx]; while (!d920->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot20 = tslots20 + (sidx20%2)*tstride20;
        uint32_t ti20 = (uint32_t)ti_ctr20; ti_ctr20++; if (ti_ctr20>=ntiles20) ti_ctr20=0; uint32_t r020 = ti20*32;
        uint32_t cnt20 = nrows-r020<32?(nrows-r020):32;
        HVX_Vector vacc20 = zero;
        for (uint64_t kt20=0; kt20<nkt20; kt20++) {
            const uint8_t *tile20 = slot20 + kt20*512ull;
            const HVX_Vector *wp20 = (const HVX_Vector *)tile20;
            const HVX_Vector *ap20 = (const HVX_Vector *)(act_lo + kt20*1024);
            HVX_Vector v020 = wp20[0], v120 = wp20[1]; /* plane vecs: g0..3 / g4..7 (lk cols 0..15 / 16..31) */
            HVX_Vector s20 = zero;
            s20 = Q6_Vw_vrmpyacc_VwVbVb(s20, Q6_V_vand_VV(v020, mask03b), ap20[0]);
            s20 = Q6_Vw_vrmpyacc_VwVbVb(s20, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v020, 2), mask03b), ap20[1]);
            s20 = Q6_Vw_vrmpyacc_VwVbVb(s20, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v020, 4), mask03b), ap20[2]);
            s20 = Q6_Vw_vrmpyacc_VwVbVb(s20, Q6_Vub_vlsr_VubR(v020, 6), ap20[3]);
            s20 = Q6_Vw_vrmpyacc_VwVbVb(s20, Q6_V_vand_VV(v120, mask03b), ap20[4]);
            s20 = Q6_Vw_vrmpyacc_VwVbVb(s20, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v120, 2), mask03b), ap20[5]);
            s20 = Q6_Vw_vrmpyacc_VwVbVb(s20, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v120, 4), mask03b), ap20[6]);
            s20 = Q6_Vw_vrmpyacc_VwVbVb(s20, Q6_Vub_vlsr_VubR(v120, 6), ap20[7]);
            { /* 686 exact epilogue (4 ops: equals+vmpy+vsub+vadd): vacc += sf(s)*dv - ev, dv/ev fp32 row vectors from the tile (dv duplicated over the 64-block's two tiles; ev split per tile host-side). */
                HVX_Vector dv20 = *(const HVX_Vector *)(tile20+256);
                HVX_Vector ev20 = *(const HVX_Vector *)(tile20+384);
                vacc20 = Q6_Vsf_vadd_VsfVsf(vacc20, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(s20), dv20), ev20));
            }
        }
        if (cnt20==32) { *(HVX_Vector *)(oV+r020) = vacc20; }
        else { *(HVX_Vector *)vtmp = vacc20; for (uint32_t j20=0;j20<cnt20;j20++) oV[r020+j20] = ((float *)vtmp)[j20]; }
        if (pushed20<total_strips20) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot20,(dma_addr_t)(uintptr_t)(w->ddr+segbase20+push_off20),(size_t)strip_bytes20)) tbad20=2; else { pushed20++; push_off20+=strip_bytes20; if (push_off20>=seglen20) push_off20=0; }
        }
    }
    return tbad20;
}

/* Q1_0 (mode 687, Wave 2): dedicated loop as a noinline helper
   in the tiled_686_run form (fully separate strip loop, dispatch once per
   worker - NOT in the generic tiled loop). Skeleton is the pace-fix v3 form
   (constants-as-params, incremental push/ti counters, HVX tail store);
   arithmetic is the baseline unpack_q1_0_group verbatim
   (matmul-internal.h: vand predicate 0x01010101<<g + vmux select between
   splat(+1)/splat(-1) byte vectors) collapsed to ONE partial sum (d is
   constant over the 128-col block, hence over the whole 32-col tile):
   256B tiles [128B 1-bit plane][dv fp32 @128], +-1 codes (NO ev term - the
   block is already centered), epilogue vacc += sf(s)*dv (3 ops).
   Exact-class: dv is fp32(fp16 d) widening (exact); +-1 bytes exact.
   37 ops/tile incl. loads (16 decode + 8 vrmpyacc + 3 epilogue + 10 loads);
   native 144B/tile (36 B/256) vs 256B transferred (64 B/256, ppb 32):
   compute/issue-bound by construction at 1.125 bpw (design note kill
   framing - honest bound reported as such, not a DMA miss). The 256ull
   literal, tiled_tile_bytes(687), ppb_for(687)=32 and host tb620 move
   together. Group g feeds broadcast act vec ap[g] = cols 4g..4g+3 of the
   tile (ap[2i]=8i..8i+3 / ap[2i+1]=8i+4..8i+7 in the tiled act layout).
   688/689 fp16-d stretch slots NOT built here. 686 canonical untouched. */
__attribute__((noinline)) int tiled_687_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)mask0F;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nkt10 = w->K/32;
    const uint64_t strip_bytes10 = nkt10*256ull;
    const uint64_t tstride10 = ((strip_bytes10+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles10 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen10 = ntiles10*strip_bytes10;
    const uint64_t segbase10 = (uint64_t)w->tidx*seglen10;
    const uint64_t total_strips10 = (uint64_t)w->reps*ntiles10;
    uint8_t *tslots10 = myW;
    HVX_Vector pos1_10 = Q6_Vb_vsplat_R(1); /* baseline unpack_q1_0_group splats, hoisted once per worker */
    HVX_Vector neg1_10 = Q6_Vb_vsplat_R(-1);
    int tbad10 = 0; uint64_t pushed10 = 0; uint64_t push_off10 = 0; uint64_t ti_ctr10 = 0;
    while (pushed10<total_strips10 && pushed10<2 && !tbad10) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots10+(pushed10%2)*tstride10),(dma_addr_t)(uintptr_t)(w->ddr+segbase10+push_off10),(size_t)strip_bytes10)) tbad10=2; else { pushed10++; push_off10+=strip_bytes10; if (push_off10>=seglen10) push_off10=0; }
    }
    for (uint64_t sidx10=0; sidx10<total_strips10 && !tbad10; sidx10++) {
        { volatile dma_descriptor_2d *d910 = &r->desc[r->pop_idx]; while (!d910->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot10 = tslots10 + (sidx10%2)*tstride10;
        uint32_t ti10 = (uint32_t)ti_ctr10; ti_ctr10++; if (ti_ctr10>=ntiles10) ti_ctr10=0; uint32_t r010 = ti10*32;
        uint32_t cnt10 = nrows-r010<32?(nrows-r010):32;
        HVX_Vector vacc10 = zero;
        for (uint64_t kt10=0; kt10<nkt10; kt10++) {
            const uint8_t *tile10 = slot10 + kt10*256ull;
            const HVX_Vector *wp10 = (const HVX_Vector *)tile10;
            const HVX_Vector *ap10 = (const HVX_Vector *)(act_lo + kt10*1024);
            HVX_Vector vplane10 = wp10[0]; /* 1-bit plane vec: byte 4*row+(lk&3), bit lk>>2 */
            HVX_Vector s10 = zero;
            s10 = Q6_Vw_vrmpyacc_VwVbVb(s10, Q6_V_vmux_QVV(Q6_Q_vand_VR(vplane10, (int32_t)(0x01010101u<<0)), pos1_10, neg1_10), ap10[0]);
            s10 = Q6_Vw_vrmpyacc_VwVbVb(s10, Q6_V_vmux_QVV(Q6_Q_vand_VR(vplane10, (int32_t)(0x01010101u<<1)), pos1_10, neg1_10), ap10[1]);
            s10 = Q6_Vw_vrmpyacc_VwVbVb(s10, Q6_V_vmux_QVV(Q6_Q_vand_VR(vplane10, (int32_t)(0x01010101u<<2)), pos1_10, neg1_10), ap10[2]);
            s10 = Q6_Vw_vrmpyacc_VwVbVb(s10, Q6_V_vmux_QVV(Q6_Q_vand_VR(vplane10, (int32_t)(0x01010101u<<3)), pos1_10, neg1_10), ap10[3]);
            s10 = Q6_Vw_vrmpyacc_VwVbVb(s10, Q6_V_vmux_QVV(Q6_Q_vand_VR(vplane10, (int32_t)(0x01010101u<<4)), pos1_10, neg1_10), ap10[4]);
            s10 = Q6_Vw_vrmpyacc_VwVbVb(s10, Q6_V_vmux_QVV(Q6_Q_vand_VR(vplane10, (int32_t)(0x01010101u<<5)), pos1_10, neg1_10), ap10[5]);
            s10 = Q6_Vw_vrmpyacc_VwVbVb(s10, Q6_V_vmux_QVV(Q6_Q_vand_VR(vplane10, (int32_t)(0x01010101u<<6)), pos1_10, neg1_10), ap10[6]);
            s10 = Q6_Vw_vrmpyacc_VwVbVb(s10, Q6_V_vmux_QVV(Q6_Q_vand_VR(vplane10, (int32_t)(0x01010101u<<7)), pos1_10, neg1_10), ap10[7]);
            { /* 687 exact epilogue (3 ops: equals+vmpy+vadd): vacc += sf(s)*dv, dv fp32 row vector from the tile (dv duplicated over the 128-block's four tiles; NO ev term). */
                HVX_Vector dv10 = *(const HVX_Vector *)(tile10+128);
                vacc10 = Q6_Vsf_vadd_VsfVsf(vacc10, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(s10), dv10));
            }
        }
        if (cnt10==32) { *(HVX_Vector *)(oV+r010) = vacc10; }
        else { *(HVX_Vector *)vtmp = vacc10; for (uint32_t j10=0;j10<cnt10;j10++) oV[r010+j10] = ((float *)vtmp)[j10]; }
        if (pushed10<total_strips10) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot10,(dma_addr_t)(uintptr_t)(w->ddr+segbase10+push_off10),(size_t)strip_bytes10)) tbad10=2; else { pushed10++; push_off10+=strip_bytes10; if (push_off10>=seglen10) push_off10=0; }
        }
    }
    return tbad10;
}

/* Q2_0 pair variant (mode 705; research
   the efficiency design note): dedicated
   loop as a noinline helper cloned from tiled_686_run in the pace-fix form
   (constants-as-params, incremental push/ti counters, HVX tail store,
   slack-free wbuf; dispatch once per worker -- NEVER a condition in the
   generic tiled loop / gemv_worker). 64-col pair block sharing ONE fp32 dv
   across the two 32-col tiles, redundant ev vector eliminated:
   ev = dv*asum, so the pair epilogue is vacc += (sf(s64)-asum64_bc)*dv
   with s64 the single partial sum over all 64 cols and asum64 a per-K-tile
   scalar (fp32, exact int; logical 4B) carried broadcast-expanded in a
   128B/kt64 side region after the weights region (vector-domain load;
   the 4B-scalar+vsplat form measured ~230cyc/tile and collapsed to
   ~23 GB/s payload in perf r1/r2 -- scalar-vsplat logs retained).
   Split strip: [weights nkt64*640B][asum64 vectors nkt64*128B]; pair
   tile = [512B plane (2x 686 256B planes)][128B dv fp32 @512] = 640B,
   strip = nkt64*768 = 384B/32col-equiv (96 B/256 transferred vs 686's
   128; payload basis 64, native 72). 66 ops/pair-tile incl loads
   (22 loads + 24 decode + 16 vrmpyacc + 4 epilogue) = 33 per 1024-elem
   equiv. Exact-class: sf(s64)-asum64 is an exact
   small-int fp32 (== centered dot), dv=fp32(fp16 d) exact widening; the
   only rounding is the dv product + vacc adds (Stage-0 probe
   an unpublished log: float DSP-order sim reproduces the 686 exact
   signature 3.05176e-05). HARNESS CAVEAT (explicit, same class as 686's
   host-folded ev): asum64 is host-folded from qa in the static blob; a
   production engine emits this 4B/ktile scalar from its act quantizer
   (zero DSP ops) instead of the per-row ev vector -- but THIS harness does
   not, so 705 is not claimed production-clean. (DSP-side asum from the
   broadcast act vecs costs 16 vrmpyacc/pair-tile -- measured-prohibitive
   by construction, see the measurements) tiled_tile_bytes(705)=384 (per-32 equiv
   for wbuf/blob sizing) moves with the 640+128 literals here and host tb620.
   686 canonical is untouched/byte-identical. */
__attribute__((noinline)) int tiled_705_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)mask0F;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nkt64 = w->K/64;
    const uint64_t strip_bytes5 = nkt64*768ull; /* 640 weights + 128B asum64-as-vector side */
    const uint64_t tstride5 = ((strip_bytes5+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles5 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen5 = ntiles5*strip_bytes5;
    const uint64_t segbase5 = (uint64_t)w->tidx*seglen5;
    const uint64_t total_strips5 = (uint64_t)w->reps*ntiles5;
    uint8_t *tslots5 = myW;
    int tbad5 = 0; uint64_t pushed5 = 0; uint64_t push_off5 = 0; uint64_t ti_ctr5 = 0;
    while (pushed5<total_strips5 && pushed5<2 && !tbad5) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots5+(pushed5%2)*tstride5),(dma_addr_t)(uintptr_t)(w->ddr+segbase5+push_off5),(size_t)strip_bytes5)) tbad5=2; else { pushed5++; push_off5+=strip_bytes5; if (push_off5>=seglen5) push_off5=0; }
    }
    for (uint64_t sidx5=0; sidx5<total_strips5 && !tbad5; sidx5++) {
        { volatile dma_descriptor_2d *d95 = &r->desc[r->pop_idx]; while (!d95->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot5 = tslots5 + (sidx5%2)*tstride5;
        uint32_t ti5 = (uint32_t)ti_ctr5; ti_ctr5++; if (ti_ctr5>=ntiles5) ti_ctr5=0; uint32_t r05 = ti5*32;
        uint32_t cnt5 = nrows-r05<32?(nrows-r05):32;
        HVX_Vector vacc5 = zero;
        const uint8_t *asumreg5 = slot5 + nkt64*640ull; /* asum64 broadcast-expanded fp32 vectors, 128B/kt64 */
        for (uint64_t kt5=0; kt5<nkt64; kt5++) {
            const uint8_t *tile5 = slot5 + kt5*640ull;
            const HVX_Vector *wp5 = (const HVX_Vector *)tile5;
            const HVX_Vector *ap5 = (const HVX_Vector *)(act_lo + kt5*2048ull);
            HVX_Vector s5 = zero;
            { HVX_Vector v5 = wp5[0];
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_V_vand_VV(v5, mask03b), ap5[0]);
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v5, 2), mask03b), ap5[1]);
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v5, 4), mask03b), ap5[2]);
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_Vub_vlsr_VubR(v5, 6), ap5[3]); }
            { HVX_Vector v5 = wp5[1];
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_V_vand_VV(v5, mask03b), ap5[4]);
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v5, 2), mask03b), ap5[5]);
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v5, 4), mask03b), ap5[6]);
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_Vub_vlsr_VubR(v5, 6), ap5[7]); }
            { HVX_Vector v5 = wp5[2];
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_V_vand_VV(v5, mask03b), ap5[8]);
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v5, 2), mask03b), ap5[9]);
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v5, 4), mask03b), ap5[10]);
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_Vub_vlsr_VubR(v5, 6), ap5[11]); }
            { HVX_Vector v5 = wp5[3];
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_V_vand_VV(v5, mask03b), ap5[12]);
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v5, 2), mask03b), ap5[13]);
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v5, 4), mask03b), ap5[14]);
            s5 = Q6_Vw_vrmpyacc_VwVbVb(s5, Q6_Vub_vlsr_VubR(v5, 6), ap5[15]); }
            { /* 705 exact pair epilogue (equals+vsub+vmpy+vadd): vacc += (sf(s64)-asum64)*dv, dv shared over the 64-block, ev vector eliminated (ev64=dv*asum64; asum64 carried as broadcast-expanded fp32 side vector, loaded in vector domain). */
                HVX_Vector dv5 = *(const HVX_Vector *)(tile5+512);
                HVX_Vector asf5 = *(const HVX_Vector *)(asumreg5 + kt5*128ull); /* vector-domain load: scalar vsplat measured ~230cyc/tile (705 attempts r1/r2 payload ~23 GB/s) -- see the measurements */
                vacc5 = Q6_Vsf_vadd_VsfVsf(vacc5, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(s5), asf5), dv5));
            }
        }
        if (cnt5==32) { *(HVX_Vector *)(oV+r05) = vacc5; }
        else { *(HVX_Vector *)vtmp = vacc5; for (uint32_t j5=0;j5<cnt5;j5++) oV[r05+j5] = ((float *)vtmp)[j5]; }
        if (pushed5<total_strips5) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot5,(dma_addr_t)(uintptr_t)(w->ddr+segbase5+push_off5),(size_t)strip_bytes5)) tbad5=2; else { pushed5++; push_off5+=strip_bytes5; if (push_off5>=seglen5) push_off5=0; }
        }
    }
    return tbad5;
}

/* IQ3:
  dedicated 648 loop as a noinline helper in the
   tiled_665_run form above (fully separate strip loop, dispatch once per
   worker — NOT an inline block in gemv_worker and NOT in the generic
   tiled loop; the pace audit proved additions there collapse sibling
   modes, and the Q5_K/Q2_K merges applied the same adaptation to 665/663).
   Skeleton is the pace-fix v3 form (constants-as-params, incremental
   push/ti counters instead of %ntiles-scaled offsets, HVX tail store
   instead of memcpy); arithmetic/decode identical to the block it came from:
   split strip [512B weights at kt*512][per-256-superblock 320B compact
   scales: d fp16 permuted halves 64B | sub byte per (row,sub-tile) 8*32B],
   strip = nkt*552 (138 B/256 transferred, 134 abstract); nibble skeleton
   (vand/vlut32 + vlsr/vlut32 + vrmpyacc x8/tile, iq3_xxs_lut) with the
   IQ3 scale-law epilogue db = d*(0.5f+sub)*0.5f in fp32 (ggml order,
   dvec rebuilt once per superblock). PRECONDITION nkt%8==0 (host K%256
   gate). Slack-free wbuf (pace-fix): the final sub-tile load128u reads
   <=96B past the last scale record, always inside the 32KiB-rounded
   stride padding for feasible K (strip exact-multiple only at nkt
   multiple of 4096) and discarded lanes are dropped by ub8 unpack —
   same argument as pace-fix 650@K16384. The 552ull literal,
   tiled_tile_bytes(648) and host tb620 move together. */
__attribute__((noinline)) int tiled_648_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nkt3 = w->K/32;
    const uint64_t strip_bytes3 = nkt3*552ull;
    const uint64_t tstride3 = ((strip_bytes3+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles3 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen3 = ntiles3*strip_bytes3;
    const uint64_t segbase3 = (uint64_t)w->tidx*seglen3;
    const uint64_t total_strips3 = (uint64_t)w->reps*ntiles3;
    const HVX_Vector iq3lut3 = *(const HVX_Vector *)iq3_xxs_lut;
    const HVX_Vector f32_half3 = Q6_V_vsplat_R(0x3F000000); /* 0.5f */
    uint8_t *tslots3 = myW;
    int tbad3 = 0; uint64_t pushed3 = 0; uint64_t push_off3 = 0; uint64_t ti_ctr3 = 0;
    while (pushed3<total_strips3 && pushed3<2 && !tbad3) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots3+(pushed3%2)*tstride3),(dma_addr_t)(uintptr_t)(w->ddr+segbase3+push_off3),(size_t)strip_bytes3)) tbad3=2; else { pushed3++; push_off3+=strip_bytes3; if (push_off3>=seglen3) push_off3=0; }
    }
    for (uint64_t sidx3=0; sidx3<total_strips3 && !tbad3; sidx3++) {
        { volatile dma_descriptor_2d *d93 = &r->desc[r->pop_idx]; while (!d93->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot3 = tslots3 + (sidx3%2)*tstride3;
        uint32_t ti3 = (uint32_t)ti_ctr3; ti_ctr3++; if (ti_ctr3>=ntiles3) ti_ctr3=0; uint32_t r0_3 = ti3*32;
        uint32_t cnt3 = nrows-r0_3<32?(nrows-r0_3):32;
        HVX_Vector vacc3 = zero;
        const uint8_t *screg3 = slot3 + nkt3*512ull;
        for (uint64_t sb3=0; sb3<nkt3/8; sb3++) {
            HVX_Vector dvec3 = fp16x32seq_to_fp32(load128u_q5(screg3 + sb3*320ull), maskLo16W);
            for (int subkt3=0; subkt3<8; subkt3++) {
                uint64_t kt3 = sb3*8 + (uint64_t)subkt3;
                const HVX_Vector *wp3 = (const HVX_Vector *)(slot3 + kt3*512ull);
                const HVX_Vector *ap3 = (const HVX_Vector *)(act_lo + kt3*1024);
                HVX_Vector s03 = zero, s13 = zero;
                #pragma unroll
                for (int i3=0;i3<4;i3++) {
                    HVX_Vector v3 = wp3[i3];
                    s03 = Q6_Vw_vrmpyacc_VwVbVb(s03, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v3, mask0F), iq3lut3, 0), ap3[2*i3]);
                    s13 = Q6_Vw_vrmpyacc_VwVbVb(s13, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v3, 4), iq3lut3, 0), ap3[2*i3+1]);
                }
                HVX_Vector subf3 = ub8_to_sf_vunpack(load128u_q5(screg3 + sb3*320ull + 64ull + (uint64_t)subkt3*32ull));
                HVX_Vector db3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(dvec3, Q6_Vsf_vadd_VsfVsf(subf3, f32_half3)), f32_half3);
                vacc3 = Q6_Vsf_vadd_VsfVsf(vacc3, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(s03, s13)), db3));
            }
        }
        if (cnt3==32) { *(HVX_Vector *)(oV+r0_3) = vacc3; }
        else { *(HVX_Vector *)vtmp = vacc3; for (uint32_t j93=0;j93<cnt3;j93++) oV[r0_3+j93] = ((float *)vtmp)[j93]; }
        if (pushed3<total_strips3) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot3,(dma_addr_t)(uintptr_t)(w->ddr+segbase3+push_off3),(size_t)strip_bytes3)) tbad3=2; else { pushed3++; push_off3+=strip_bytes3; if (push_off3>=seglen3) push_off3=0; }
        }
    }
    return tbad3;
}
/* IQ3: dedicated
   649 loop as a noinline helper in the tiled_665_run form (see the 648
   comment above). Skeleton is the pace-fix v3 form; arithmetic/decode
   identical to the block it came from: split strip [512B weights at kt*512]
   [per-256-superblock 192B compact scales: d fp16 permuted halves 64B |
   packed scale byte per (row,64-group) 4*32B], strip = nkt*536
   (134 B/256 transferred = abstract); 648 nibble skeleton factored as
   iq3_rnib_tile_sum with iq3_s_lut, pair-looped over the two 32-tiles of
   each 64-group; scale-law epilogue db = dvec*(1+2*nib) in sf (ggml
   order), packed byte loaded once per pair, even tile vand 0x0F / odd
   tile vlsr 4 (branch-free). PRECONDITION nkt%8==0 (host K%256 gate).
   Slack-free wbuf: final packb load128u overreads <=96B into the
   32KiB-rounded stride padding (exact-multiple only at nkt multiple of
   4096), discarded lanes dropped by ub8 unpack. The 536ull literal,
   tiled_tile_bytes(649) and host tb620 move together. */
__attribute__((noinline)) int tiled_649_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nkt4 = w->K/32;
    const uint64_t strip_bytes4 = nkt4*536ull;
    const uint64_t tstride4 = ((strip_bytes4+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles4 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen4 = ntiles4*strip_bytes4;
    const uint64_t segbase4 = (uint64_t)w->tidx*seglen4;
    const uint64_t total_strips4 = (uint64_t)w->reps*ntiles4;
    const HVX_Vector iq3slut4 = *(const HVX_Vector *)iq3_s_lut;
    const HVX_Vector f32_one4 = Q6_V_vsplat_R(0x3F800000); /* 1.0f */
    const HVX_Vector f32_two4 = Q6_V_vsplat_R(0x40000000); /* 2.0f */
    uint8_t *tslots4 = myW;
    int tbad4 = 0; uint64_t pushed4 = 0; uint64_t push_off4 = 0; uint64_t ti_ctr4 = 0;
    while (pushed4<total_strips4 && pushed4<2 && !tbad4) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots4+(pushed4%2)*tstride4),(dma_addr_t)(uintptr_t)(w->ddr+segbase4+push_off4),(size_t)strip_bytes4)) tbad4=2; else { pushed4++; push_off4+=strip_bytes4; if (push_off4>=seglen4) push_off4=0; }
    }
    for (uint64_t sidx4=0; sidx4<total_strips4 && !tbad4; sidx4++) {
        { volatile dma_descriptor_2d *d94 = &r->desc[r->pop_idx]; while (!d94->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot4 = tslots4 + (sidx4%2)*tstride4;
        uint32_t ti4 = (uint32_t)ti_ctr4; ti_ctr4++; if (ti_ctr4>=ntiles4) ti_ctr4=0; uint32_t r0_4 = ti4*32;
        uint32_t cnt4 = nrows-r0_4<32?(nrows-r0_4):32;
        HVX_Vector vacc4 = zero;
        const uint8_t *screg4 = slot4 + nkt4*512ull;
        for (uint64_t sb64=0; sb64<nkt4/8; sb64++) {
            const uint8_t *sc4 = screg4 + sb64*192ull;
            HVX_Vector dvec4 = fp16x32seq_to_fp32(load128u_q5(sc4), maskLo16W);
            for (int pair4=0; pair4<4; pair4++) {
                HVX_Vector packb4 = load128u_q5(sc4 + 64ull + (uint64_t)pair4*32ull);
                uint64_t kt04 = sb64*8 + (uint64_t)(2*pair4);
                { /* even 32-tile of the 64-group: low scale nibble */
                    HVX_Vector nibf4 = ub8_to_sf_vunpack(Q6_V_vand_VV(packb4, mask0F));
                    HVX_Vector db4 = Q6_Vsf_vmpy_VsfVsf(dvec4, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(nibf4, f32_two4), f32_one4));
                    HVX_Vector vsum4 = iq3_rnib_tile_sum((const HVX_Vector *)(slot4 + kt04*512ull), (const HVX_Vector *)(act_lo + kt04*1024ull), iq3slut4, mask0F, zero);
                    vacc4 = Q6_Vsf_vadd_VsfVsf(vacc4, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vsum4), db4));
                }
                { /* odd 32-tile of the 64-group: high scale nibble */
                    HVX_Vector nibf4 = ub8_to_sf_vunpack(Q6_Vub_vlsr_VubR(packb4, 4));
                    HVX_Vector db4 = Q6_Vsf_vmpy_VsfVsf(dvec4, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(nibf4, f32_two4), f32_one4));
                    HVX_Vector vsum4 = iq3_rnib_tile_sum((const HVX_Vector *)(slot4 + (kt04+1)*512ull), (const HVX_Vector *)(act_lo + (kt04+1)*1024ull), iq3slut4, mask0F, zero);
                    vacc4 = Q6_Vsf_vadd_VsfVsf(vacc4, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vsum4), db4));
                }
            }
        }
        if (cnt4==32) { *(HVX_Vector *)(oV+r0_4) = vacc4; }
        else { *(HVX_Vector *)vtmp = vacc4; for (uint32_t j94=0;j94<cnt4;j94++) oV[r0_4+j94] = ((float *)vtmp)[j94]; }
        if (pushed4<total_strips4) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot4,(dma_addr_t)(uintptr_t)(w->ddr+segbase4+push_off4),(size_t)strip_bytes4)) tbad4=2; else { pushed4++; push_off4+=strip_bytes4; if (push_off4>=seglen4) push_off4=0; }
        }
    }
    return tbad4;
}
/* gyro:
   dedicated 690-692 int8-expand loop as a noinline helper in the
   tiled_665_run/tiled_649_run pace-fix form (separate strip loop, dispatch
   once per worker — NOT an inline block in gemv_worker and NOT in the
   generic tiled loop; the pace audit proved additions there collapse
   sibling modes, and the Q5_K/Q2_K/IQ3 merges applied the same adaptation).
   Skeleton is the pace-fix v3 form (constants-as-params, incremental
   push/ti counters instead of %ntiles, HVX tail store instead of memcpy);
   arithmetic verbatim from the original block: 1152B tiles [1024B int8 codes:
   vec c = cols 4c..4c+3 of the 32-col tile, byte 4*row+jj][fp32 eff scale
   d/32 @+1024, one per row], 8x vrmpyacc (signed byte x byte, no unpack) +
   equals + sf-mpy by eff scale + vacc add; activation broadcast vec c =
   rotated-activation cols 4c..4c+3 (host H(D(x)) then qa, atiled layout).
   DSP kernel is identical for 690=TQ2_T(144)/691=TQP6(148)/692=TQP7(149) and
   remainder 693=TQK6(145)/694=TQK7(146)/695=TQP5(147); host generation
   differs only by trellis type (native 52/60/84 B/256 for the remainder). Accuracy class INT8-CODEBOOK
   (host census RMS 0.85% vs fp16 codebook; tol 3e-2*maxref is_gyro-guarded
   in host_main, NOT exact class). Logical tile 288 B/256; effective
   transferred 292.6 B/256 at the main shape incl. tile-row padding.
   The 1152ull literal, tiled_tile_bytes(690-692), ppb_for(690-692)=256 /
   sb_for=32, and host tb620 move together. Explicit-select only. */
__attribute__((noinline)) int tiled_690_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)mask0F;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nktg7 = w->K/32;
    const uint64_t strip_bytesg7 = nktg7*1152ull;
    const uint64_t tstrideg7 = ((strip_bytesg7+32767ull)/32768ull)*32768ull;
    const uint64_t ntilesg7 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t segleng7 = ntilesg7*strip_bytesg7;
    const uint64_t segbaseg7 = (uint64_t)w->tidx*segleng7;
    const uint64_t total_stripsg7 = (uint64_t)w->reps*ntilesg7;
    uint8_t *tslotsg7 = myW;
    int tbadg7 = 0; uint64_t pushedg7 = 0; uint64_t push_offg7 = 0; uint64_t ti_ctrg7 = 0;
    while (pushedg7<total_stripsg7 && pushedg7<2 && !tbadg7) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslotsg7+(pushedg7%2)*tstrideg7),(dma_addr_t)(uintptr_t)(w->ddr+segbaseg7+push_offg7),(size_t)strip_bytesg7)) tbadg7=2; else { pushedg7++; push_offg7+=strip_bytesg7; if (push_offg7>=segleng7) push_offg7=0; }
    }
    for (uint64_t sidxg7=0; sidxg7<total_stripsg7 && !tbadg7; sidxg7++) {
        { volatile dma_descriptor_2d *dg7 = &r->desc[r->pop_idx]; while (!dg7->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slotg7 = tslotsg7 + (sidxg7%2)*tstrideg7;
        uint32_t tig7 = (uint32_t)ti_ctrg7; ti_ctrg7++; if (ti_ctrg7>=ntilesg7) ti_ctrg7=0; uint32_t r0g7 = tig7*32;
        uint32_t cntg7 = nrows-r0g7<32?(nrows-r0g7):32;
        HVX_Vector vaccg7 = zero;
        for (uint64_t ktg7=0; ktg7<nktg7; ktg7++) {
            const uint8_t *tileg7 = slotg7 + ktg7*1152ull;
            const HVX_Vector *wpg7 = (const HVX_Vector *)tileg7;
            const HVX_Vector *apg7 = (const HVX_Vector *)(act_lo + ktg7*1024);
            HVX_Vector sintg7 = zero;
            #pragma unroll
            for (int cg7=0;cg7<8;cg7++) sintg7 = Q6_Vw_vrmpyacc_VwVbVb(sintg7, wpg7[cg7], apg7[cg7]);
            HVX_Vector vsfg7 = Q6_Vsf_equals_Vw(sintg7);
            HVX_Vector sscg7 = *(const HVX_Vector *)(tileg7+1024);
            vaccg7 = Q6_Vsf_vadd_VsfVsf(vaccg7, Q6_Vsf_vmpy_VsfVsf(vsfg7, sscg7));
        }
        if (cntg7==32) { *(HVX_Vector *)(oV+r0g7) = vaccg7; }
        else { *(HVX_Vector *)vtmp = vaccg7; for (uint32_t jg7=0;jg7<cntg7;jg7++) oV[r0g7+jg7] = ((float *)vtmp)[jg7]; }
        if (pushedg7<total_stripsg7) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slotg7,(dma_addr_t)(uintptr_t)(w->ddr+segbaseg7+push_offg7),(size_t)strip_bytesg7)) tbadg7=2; else { pushedg7++; push_offg7+=strip_bytesg7; if (push_offg7>=segleng7) push_offg7=0; }
        }
    }
    return tbadg7;
}

/* IQ4_XS 646 and IQ2_XS 710/711:
 
   dedicated 646/710/711 loops as noinline helpers in the
   tiled_665_run/tiled_640_run pace-fix v3 form (separate strip
   loops, dispatch once per worker -- NOT inline blocks in
   gemv_worker and NOT in the generic tiled loop; the pace
   audit proved additions there collapse sibling modes, and the
   Q5_K/Q2_K/IQ3/gyro merges applied the same adaptation).
   Arithmetic verbatim from the original blocks (branch-free
   per-mode bodies: 640/641/646 scale sources split, IQ2 T160/T138
   split; diag kin share their layout helper via comp_reps).
   Slack-free wbuf preserved (pace-fix): an earlier note said
   retain main's +128 slot slack -- STALE, superseded by the
   pace-fix (removed for ALL tiled modes); the final 128B d/scale
   loads below read <=64B past the strip-end region into the
   32KiB-rounded stride padding (exact-multiple only at huge nkt)
   and discarded lanes are dropped by maskLo16W -- same argument
   as pace-fix 650@K16384 and the 648 helper. PRECONDITION
   nkt%8==0 (host K%256 gate); pair loop reads kt+1 unconditionally.
   The 552ull/640ull literals, tiled_tile_bytes(646/710-715) and
   host tb620 move together. Explicit-select only, no flips. */
__attribute__((noinline)) int tiled_646_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nkt646 = w->K/32;
    const uint64_t strip_bytes646 = nkt646*552ull;
    const uint64_t tstride646 = ((strip_bytes646+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles646 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen646 = ntiles646*strip_bytes646;
    const uint64_t segbase646 = (uint64_t)w->tidx*seglen646;
    const uint64_t total_strips646 = (uint64_t)w->reps*ntiles646;
    uint8_t *tslots646 = myW;
    int tbad646 = 0; uint64_t pushed646 = 0; uint64_t push_off646 = 0; uint64_t ti_ctr646 = 0;
    while (pushed646<total_strips646 && pushed646<2 && !tbad646) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots646+(pushed646%2)*tstride646),(dma_addr_t)(uintptr_t)(w->ddr+segbase646+push_off646),(size_t)strip_bytes646)) tbad646=2; else { pushed646++; push_off646+=strip_bytes646; if (push_off646>=seglen646) push_off646=0; }
    }
    for (uint64_t sidx646=0; sidx646<total_strips646 && !tbad646; sidx646++) {
        { volatile dma_descriptor_2d *d9646 = &r->desc[r->pop_idx]; while (!d9646->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot646 = tslots646 + (sidx646%2)*tstride646;
        uint32_t ti646 = (uint32_t)ti_ctr646; ti_ctr646++; if (ti_ctr646>=ntiles646) ti_ctr646=0; uint32_t r0646 = ti646*32;
        uint32_t cnt646 = nrows-r0646<32?(nrows-r0646):32;
        HVX_Vector vacc646 = zero;
        HVX_Vector dvec646 = zero, rawL646 = zero; /* per-256-block d fp32 (held 8 tiles) + held 4-tile ls load */
        for (uint64_t kt646=0; kt646<nkt646; kt646+=2) {
            const HVX_Vector *wp0646 = (const HVX_Vector *)(slot646 + kt646*512ull);
            const HVX_Vector *wp1646 = (const HVX_Vector *)(slot646 + (kt646+1)*512ull);
            const HVX_Vector *ap0646 = (const HVX_Vector *)(act_lo + kt646*1024);
            const HVX_Vector *ap1646 = (const HVX_Vector *)(act_lo + (kt646+1)*1024);
            HVX_Vector ssc0646 = zero, ssc1646 = zero;
            if ((kt646&7ull)==0) { /* new 256-block: rebuild dvec (even-block aligned load; odd block via vror64) */
                uint64_t b256646 = kt646>>3;
                HVX_Vector rawD646 = *(const HVX_Vector *)(slot646 + nkt646*512ull + nkt646*32ull + (b256646&~1ull)*64ull);
                if (b256646&1ull) rawD646 = (HVX_Vector)Q6_V_vror_VR(rawD646, 64);
                dvec646 = fp16x32seq_to_fp32(rawD646, maskLo16W);
            }
            if ((kt646&3ull)==0) rawL646 = *(const HVX_Vector *)(slot646 + nkt646*512ull + kt646*32ull); /* aligned: kt*32 mult of 128 */
            { HVX_Vector rawS646 = ((kt646&3ull)==0)?rawL646:(HVX_Vector)Q6_V_vror_VR(rawL646, 64);
              HVX_VectorPair p16646 = Q6_Wh_vunpack_Vb(rawS646); /* signed bytes -> signed halves, sequential */
              HVX_VectorPair p32646 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16646)); /* lo=kt ints, hi=kt+1 ints */
              ssc0646 = Q6_Vsf_vmpy_VsfVsf(dvec646, Q6_Vsf_equals_Vw(Q6_V_lo_W(p32646)));
              ssc1646 = Q6_Vsf_vmpy_VsfVsf(dvec646, Q6_Vsf_equals_Vw(Q6_V_hi_W(p32646))); }
            HVX_Vector sa0646 = zero, sb0646 = zero, sa1646 = zero, sb1646 = zero;
            #pragma unroll
            for (int i646=0;i646<4;i646++) {
                HVX_Vector v0646 = wp0646[i646];
                sa0646 = Q6_Vw_vrmpyacc_VwVbVb(sa0646, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v0646, mask0F), lut, 0), ap0646[2*i646]);
                sb0646 = Q6_Vw_vrmpyacc_VwVbVb(sb0646, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v0646, 4), lut, 0), ap0646[2*i646+1]);
                HVX_Vector v1646 = wp1646[i646];
                sa1646 = Q6_Vw_vrmpyacc_VwVbVb(sa1646, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v1646, mask0F), lut, 0), ap1646[2*i646]);
                sb1646 = Q6_Vw_vrmpyacc_VwVbVb(sb1646, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v1646, 4), lut, 0), ap1646[2*i646+1]);
            }
            HVX_Vector vsf0646 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(sa0646, sb0646));
            HVX_Vector vsf1646 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(sa1646, sb1646));
            vacc646 = Q6_Vsf_vadd_VsfVsf(vacc646, Q6_Vsf_vmpy_VsfVsf(vsf0646, ssc0646));
            vacc646 = Q6_Vsf_vadd_VsfVsf(vacc646, Q6_Vsf_vmpy_VsfVsf(vsf1646, ssc1646));
        }
        if (cnt646==32) { *(HVX_Vector *)(oV+r0646) = vacc646; }
        else { *(HVX_Vector *)vtmp = vacc646; for (uint32_t j646=0;j646<cnt646;j646++) oV[r0646+j646] = ((float *)vtmp)[j646]; }
        if (pushed646<total_strips646) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot646,(dma_addr_t)(uintptr_t)(w->ddr+segbase646+push_off646),(size_t)strip_bytes646)) tbad646=2; else { pushed646++; push_off646+=strip_bytes646; if (push_off646>=seglen646) push_off646=0; }
        }
    }
    return tbad646;
}
/* IQ4_NL: 647 exact-class 144 B/256.
   See tiled_647_run comment below. Slack-free wbuf preserved
   (pace-fix): final-tile scale load reads <=64B of fp16 d at strip
   end; same 32KiB-stride-padding argument as 650@K16384 / 648. */
__attribute__((noinline)) int tiled_647_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    /* IQ4_NL (branch inline block in the 640/641
       dedicated pair loop) ported to pace-fix v3 noinline form: separate
       strip loop, dispatch once per worker, constants-as-params,
       incremental counters, HVX tail store, slack-free wbuf (tiled_mode
       gate; NO +128ull). Arithmetic verbatim from the branch block /
       tiled_640_run: per kt pair, nibble vlut32 decode with iq4nl LUT
       (vand mask0F lo / vlsr 4 hi, vrmpyacc into sa/sb chains), then
       ONE fp16-pair load from the split scale stream (slot +
       nkt*512 + kt*64) converted via Q6_Wsf_vmpy_VhfVhf(raw, one16)
       + vshuff -4; ssc0/ssc1 applied to vsf0/vsf1 respectively. For
       647 the scale VALUES are the native fp16 d per 32 cols
       (exact fp16->fp32 conversion, no dl rounding anywhere -- unlike
       640's rounded fp16 dl); layout is 640's split layout (weights
       kt*512, scales sequential per kt at +nkt*512+kt*64), 576 B
       tile-equiv = 144 B/256 native. PRECONDITION nkt even (host
       K%256 gate => nkt%8==0); pair loop reads kt+1 unconditionally.
       Explicit-select only: no alias/flag/default change (509
       unchanged: OFF->621, ON->640). */
    const uint64_t nkt = w->K/32;
    const uint64_t strip_bytes = nkt*tiled_tb;
    const uint64_t tstride = ((strip_bytes+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen = ntiles*strip_bytes;
    const uint64_t segbase = (uint64_t)w->tidx*seglen;
    const uint64_t total_strips = (uint64_t)w->reps*ntiles;
    uint8_t *tslots = myW;
    int tbad = 0; uint64_t pushed = 0; uint64_t push_off = 0; uint64_t ti_ctr = 0;
    while (pushed<total_strips && pushed<2 && !tbad) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots+(pushed%2)*tstride),(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
    }
    for (uint64_t sidx=0; sidx<total_strips && !tbad; sidx++) {
        { volatile dma_descriptor_2d *d = &r->desc[r->pop_idx]; while (!d->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot = tslots + (sidx%2)*tstride;
        uint32_t ti = (uint32_t)ti_ctr; ti_ctr++; if (ti_ctr>=ntiles) ti_ctr=0; uint32_t r0 = ti*32;
        uint32_t cnt = nrows-r0<32?(nrows-r0):32;
        HVX_Vector vacc = zero;
        for (uint64_t kt=0; kt<nkt; kt+=2) {
            const HVX_Vector *wp0 = (const HVX_Vector *)(slot + kt*512ull);
            const HVX_Vector *wp1 = (const HVX_Vector *)(slot + (kt+1)*512ull);
            const HVX_Vector *ap0 = (const HVX_Vector *)(act_lo + kt*1024);
            const HVX_Vector *ap1 = (const HVX_Vector *)(act_lo + (kt+1)*1024);
            HVX_Vector sa0 = zero, sb0 = zero, sa1 = zero, sb1 = zero;
            #pragma unroll
            for (int i=0;i<4;i++) {
                HVX_Vector v0 = wp0[i];
                sa0 = Q6_Vw_vrmpyacc_VwVbVb(sa0, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v0, mask0F), lut, 0), ap0[2*i]);
                sb0 = Q6_Vw_vrmpyacc_VwVbVb(sb0, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v0, 4), lut, 0), ap0[2*i+1]);
                HVX_Vector v1 = wp1[i];
                sa1 = Q6_Vw_vrmpyacc_VwVbVb(sa1, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v1, mask0F), lut, 0), ap1[2*i]);
                sb1 = Q6_Vw_vrmpyacc_VwVbVb(sb1, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v1, 4), lut, 0), ap1[2*i+1]);
            }
            HVX_Vector vsf0 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(sa0, sb0));
            HVX_Vector vsf1 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(sa1, sb1));
            HVX_Vector ssc0, ssc1;
            HVX_Vector raw = *(const HVX_Vector *)(slot + nkt*512ull + kt*64ull);
            HVX_VectorPair pr = Q6_Wsf_vmpy_VhfVhf(raw, one16);
            HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_V_hi_W(pr), Q6_V_lo_W(pr), -4);
            ssc0 = Q6_V_lo_W(sh); ssc1 = Q6_V_hi_W(sh);
            vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf0, ssc0));
            vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf1, ssc1));
        }
        if (cnt==32) { *(HVX_Vector *)(oV+r0) = vacc; }
        else { *(HVX_Vector *)vtmp = vacc; for (uint32_t j=0;j<cnt;j++) oV[r0+j] = ((float *)vtmp)[j]; }
        if (pushed<total_strips) {

            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot,(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
        }
    }
    return tbad;
}
/* MXFP4 (684, option d): verbatim tiled_647_run arithmetic with
   the fp4 LUT swapped in (pace-fix v3 form: separate strip loop,
   dispatch once per worker, constants-as-params, incremental
   counters, HVX tail store, slack-free wbuf -- NO +128ull; final-
   tile scale load reads <=64B at strip end into the 32KiB-stride
   padding, same argument as 647/650@K16384): per kt pair, nibble
   vlut32 decode with fp4_lut (vand mask0F lo / vlsr 4 hi, vrmpyacc
   into sa/sb chains), then ONE fp16-pair load from the split scale
   stream (slot + nkt*512 + kt*64) converted via
   Q6_Wsf_vmpy_VhfVhf(raw, one16) + vshuff -4; ssc0/ssc1 applied to
   vsf0/vsf1 respectively. Scale VALUES are fp16(HALF(e8m0)) -- exact
   iff e in [104,143] (host rejects outside at load; Stage-0 census
   an unpublished log). Layout is 647's split layout (weights
   kt*512, scales sequential per kt at +nkt*512+kt*64), 576 B
   tile-equiv = 144 B/256 transferred (136 B/256 native).
   PRECONDITION nkt even (host K%256 gate => nkt%8==0); pair loop
   reads kt+1 unconditionally. Explicit-select only: no
   alias/flag/default change. */
__attribute__((noinline)) int tiled_684_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    const uint64_t nkt = w->K/32;
    const uint64_t strip_bytes = nkt*tiled_tb;
    const uint64_t tstride = ((strip_bytes+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen = ntiles*strip_bytes;
    const uint64_t segbase = (uint64_t)w->tidx*seglen;
    const uint64_t total_strips = (uint64_t)w->reps*ntiles;
    uint8_t *tslots = myW;
    int tbad = 0; uint64_t pushed = 0; uint64_t push_off = 0; uint64_t ti_ctr = 0;
    while (pushed<total_strips && pushed<2 && !tbad) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots+(pushed%2)*tstride),(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
    }
    for (uint64_t sidx=0; sidx<total_strips && !tbad; sidx++) {
        { volatile dma_descriptor_2d *d = &r->desc[r->pop_idx]; while (!d->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot = tslots + (sidx%2)*tstride;
        uint32_t ti = (uint32_t)ti_ctr; ti_ctr++; if (ti_ctr>=ntiles) ti_ctr=0; uint32_t r0 = ti*32;
        uint32_t cnt = nrows-r0<32?(nrows-r0):32;
        HVX_Vector vacc = zero;
        for (uint64_t kt=0; kt<nkt; kt+=2) {
            const HVX_Vector *wp0 = (const HVX_Vector *)(slot + kt*512ull);
            const HVX_Vector *wp1 = (const HVX_Vector *)(slot + (kt+1)*512ull);
            const HVX_Vector *ap0 = (const HVX_Vector *)(act_lo + kt*1024);
            const HVX_Vector *ap1 = (const HVX_Vector *)(act_lo + (kt+1)*1024);
            HVX_Vector sa0 = zero, sb0 = zero, sa1 = zero, sb1 = zero;
            #pragma unroll
            for (int i=0;i<4;i++) {
                HVX_Vector v0 = wp0[i];
                sa0 = Q6_Vw_vrmpyacc_VwVbVb(sa0, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v0, mask0F), lut, 0), ap0[2*i]);
                sb0 = Q6_Vw_vrmpyacc_VwVbVb(sb0, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v0, 4), lut, 0), ap0[2*i+1]);
                HVX_Vector v1 = wp1[i];
                sa1 = Q6_Vw_vrmpyacc_VwVbVb(sa1, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v1, mask0F), lut, 0), ap1[2*i]);
                sb1 = Q6_Vw_vrmpyacc_VwVbVb(sb1, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v1, 4), lut, 0), ap1[2*i+1]);
            }
            HVX_Vector vsf0 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(sa0, sb0));
            HVX_Vector vsf1 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(sa1, sb1));
            HVX_Vector ssc0, ssc1;
            HVX_Vector raw = *(const HVX_Vector *)(slot + nkt*512ull + kt*64ull);
            HVX_VectorPair pr = Q6_Wsf_vmpy_VhfVhf(raw, one16);
            HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_V_hi_W(pr), Q6_V_lo_W(pr), -4);
            ssc0 = Q6_V_lo_W(sh); ssc1 = Q6_V_hi_W(sh);
            vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf0, ssc0));
            vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf1, ssc1));
        }
        if (cnt==32) { *(HVX_Vector *)(oV+r0) = vacc; }
        else { *(HVX_Vector *)vtmp = vacc; for (uint32_t j=0;j<cnt;j++) oV[r0+j] = ((float *)vtmp)[j]; }
        if (pushed<total_strips) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot,(dma_addr_t)(uintptr_t)(w->ddr+segbase+push_off),(size_t)strip_bytes)) tbad=2; else { pushed++; push_off+=strip_bytes; if (push_off>=seglen) push_off=0; }
        }
    }
    return tbad;
}
/* IQ2_XS T160 (710) + diag kin 712/713 (same helper, see header
   above): fp16 [db_lo|db_hi] per kt via 640's Wsf_vmpy+W_vshuff(-4)
   idiom pre-dot (2 loads/pair); epilogue scales sa (cols0-15) by
   db_lo and sb (cols16-31) by db_hi separately. 712 = 32 compute
   repeats per DMA'd strip (store last); 713 = DMA-only pop+touch. */
__attribute__((noinline)) int tiled_710_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)maskLo16W;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    const uint64_t nkt710 = w->K/32;
    const uint64_t strip_bytes710 = nkt710*640ull;
    const uint64_t tstride710 = ((strip_bytes710+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles710 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen710 = ntiles710*strip_bytes710;
    const uint64_t segbase710 = (uint64_t)w->tidx*seglen710;
    const uint64_t total_strips710 = (uint64_t)w->reps*ntiles710;
    const HVX_Vector iq2lut710 = *(const HVX_Vector *)iq2_lut;
    const int dmaonly710 = (w->mode==713); /* diag kin 713: no compute, no store */
    const uint32_t comp_reps710 = dmaonly710?0u:((w->mode==712)?32u:1u); /* diag kin 712: 32 compute repeats/strip */
    uint8_t *tslots710 = myW;
    int tbad710 = 0; uint64_t pushed710 = 0; uint64_t push_off710 = 0; uint64_t ti_ctr710 = 0;
    while (pushed710<total_strips710 && pushed710<2 && !tbad710) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots710+(pushed710%2)*tstride710),(dma_addr_t)(uintptr_t)(w->ddr+segbase710+push_off710),(size_t)strip_bytes710)) tbad710=2; else { pushed710++; push_off710+=strip_bytes710; if (push_off710>=seglen710) push_off710=0; }
    }
    for (uint64_t sidx710=0; sidx710<total_strips710 && !tbad710; sidx710++) {
        { volatile dma_descriptor_2d *d9710 = &r->desc[r->pop_idx]; while (!d9710->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot710 = tslots710 + (sidx710%2)*tstride710;
        uint32_t ti710 = (uint32_t)ti_ctr710; ti_ctr710++; if (ti_ctr710>=ntiles710) ti_ctr710=0; uint32_t r0710 = ti710*32;
        uint32_t cnt710 = nrows-r0710<32?(nrows-r0710):32;
        if (dmaonly710) { volatile uint8_t tx0710 = slot710[0]; volatile uint8_t tx1710 = slot710[strip_bytes710-1]; (void)tx0710; (void)tx1710; } /* diag 713 */
        for (uint32_t crep710=0; crep710<comp_reps710; crep710++) {
        HVX_Vector vacc710 = zero;
        for (uint64_t kt710=0; kt710<nkt710; kt710+=2) {
            const HVX_Vector *wp0710 = (const HVX_Vector *)(slot710 + kt710*512ull);
            const HVX_Vector *wp1710 = (const HVX_Vector *)(slot710 + (kt710+1)*512ull);
            const HVX_Vector *ap0710 = (const HVX_Vector *)(act_lo + kt710*1024);
            const HVX_Vector *ap1710 = (const HVX_Vector *)(act_lo + (kt710+1)*1024);
            HVX_Vector ssc0710 = zero, ssc1710 = zero, ssc0h710 = zero, ssc1h710 = zero;
            { HVX_Vector raw0710 = *(const HVX_Vector *)(slot710 + nkt710*512ull + kt710*128ull);
              HVX_VectorPair pr0710 = Q6_Wsf_vmpy_VhfVhf(raw0710, one16);
              HVX_VectorPair sh0710 = Q6_W_vshuff_VVR(Q6_V_hi_W(pr0710), Q6_V_lo_W(pr0710), -4);
              ssc0710 = Q6_V_lo_W(sh0710); ssc0h710 = Q6_V_hi_W(sh0710); }
            { HVX_Vector raw1710 = *(const HVX_Vector *)(slot710 + nkt710*512ull + (kt710+1)*128ull);
              HVX_VectorPair pr1710 = Q6_Wsf_vmpy_VhfVhf(raw1710, one16);
              HVX_VectorPair sh1710 = Q6_W_vshuff_VVR(Q6_V_hi_W(pr1710), Q6_V_lo_W(pr1710), -4);
              ssc1710 = Q6_V_lo_W(sh1710); ssc1h710 = Q6_V_hi_W(sh1710); }
            HVX_Vector sa0710 = zero, sb0710 = zero, sa1710 = zero, sb1710 = zero;
            #pragma unroll
            for (int i710=0;i710<4;i710++) {
                HVX_Vector v0710 = wp0710[i710];
                sa0710 = Q6_Vw_vrmpyacc_VwVbVb(sa0710, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v0710, mask0F), iq2lut710, 0), ap0710[2*i710]);
                sb0710 = Q6_Vw_vrmpyacc_VwVbVb(sb0710, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v0710, 4), iq2lut710, 0), ap0710[2*i710+1]);
                HVX_Vector v1710 = wp1710[i710];
                sa1710 = Q6_Vw_vrmpyacc_VwVbVb(sa1710, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v1710, mask0F), iq2lut710, 0), ap1710[2*i710]);
                sb1710 = Q6_Vw_vrmpyacc_VwVbVb(sb1710, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v1710, 4), iq2lut710, 0), ap1710[2*i710+1]);
            }
            vacc710 = Q6_Vsf_vadd_VsfVsf(vacc710, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sa0710), ssc0710));
            vacc710 = Q6_Vsf_vadd_VsfVsf(vacc710, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sb0710), ssc0h710));
            vacc710 = Q6_Vsf_vadd_VsfVsf(vacc710, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sa1710), ssc1710));
            vacc710 = Q6_Vsf_vadd_VsfVsf(vacc710, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sb1710), ssc1h710));
        }
        if (crep710+1==comp_reps710) { /* store only the last compute repeat (diag 712 discards earlier ones) */
            if (cnt710==32) { *(HVX_Vector *)(oV+r0710) = vacc710; }
            else { *(HVX_Vector *)vtmp = vacc710; for (uint32_t j710=0;j710<cnt710;j710++) oV[r0710+j710] = ((float *)vtmp)[j710]; }
        }
        } /* crep710 */
        if (pushed710<total_strips710) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot710,(dma_addr_t)(uintptr_t)(w->ddr+segbase710+push_off710),(size_t)strip_bytes710)) tbad710=2; else { pushed710++; push_off710+=strip_bytes710; if (push_off710>=seglen710) push_off710=0; }
        }
    }
    return tbad710;
}
/* IQ2_XS T138 (711) + diag kin 714/715 (same helper): pre-dot
   construct cloned from 646 grouping (dvec=d/8 per 256-block, one
   scale-nibble load per 4 kt, vlut factors (2n+1), signed-unpack
   chain, equals x dvec); sa/sb scaled by db_lo/db_hi separately.
   714 = 32 compute repeats/strip; 715 = DMA-only pop+touch.
   mode718 IQ2_S T138 rider (the iq2s-xxs-plan design note
   Sec.3): this helper verbatim -- IQ2_S shares the per-16 scale law
   db=d*(0.5+nib)*0.25, the {+-8,+-25,+-43} codes and the 552B split
   strip (host-only expansion: 10-bit idx10 + direct sign byte);
   dmaonly/comp_reps predicates below match only 715/714, so 718 runs
   the plain 711 path. Mode 717 IQ2_XXS built at iq2merge union (dedicated tiled_717_run below). */
__attribute__((noinline)) int tiled_711_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nkt711 = w->K/32;
    const uint64_t strip_bytes711 = nkt711*552ull;
    const uint64_t tstride711 = ((strip_bytes711+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles711 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen711 = ntiles711*strip_bytes711;
    const uint64_t segbase711 = (uint64_t)w->tidx*seglen711;
    const uint64_t total_strips711 = (uint64_t)w->reps*ntiles711;
    const HVX_Vector iq2lut711 = *(const HVX_Vector *)iq2_lut;
    const HVX_Vector faclut711 = *(const HVX_Vector *)iq2fac_lut;
    const HVX_Vector eighthF711 = *(const HVX_Vector *)c_eighthW;
    const int dmaonly711 = (w->mode==715); /* diag kin 715: no compute, no store */
    const uint32_t comp_reps711 = dmaonly711?0u:((w->mode==714)?32u:1u); /* diag kin 714: 32 compute repeats/strip */
    uint8_t *tslots711 = myW;
    int tbad711 = 0; uint64_t pushed711 = 0; uint64_t push_off711 = 0; uint64_t ti_ctr711 = 0;
    while (pushed711<total_strips711 && pushed711<2 && !tbad711) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots711+(pushed711%2)*tstride711),(dma_addr_t)(uintptr_t)(w->ddr+segbase711+push_off711),(size_t)strip_bytes711)) tbad711=2; else { pushed711++; push_off711+=strip_bytes711; if (push_off711>=seglen711) push_off711=0; }
    }
    for (uint64_t sidx711=0; sidx711<total_strips711 && !tbad711; sidx711++) {
        { volatile dma_descriptor_2d *d9711 = &r->desc[r->pop_idx]; while (!d9711->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot711 = tslots711 + (sidx711%2)*tstride711;
        uint32_t ti711 = (uint32_t)ti_ctr711; ti_ctr711++; if (ti_ctr711>=ntiles711) ti_ctr711=0; uint32_t r0711 = ti711*32;
        uint32_t cnt711 = nrows-r0711<32?(nrows-r0711):32;
        if (dmaonly711) { volatile uint8_t tx0711 = slot711[0]; volatile uint8_t tx1711 = slot711[strip_bytes711-1]; (void)tx0711; (void)tx1711; } /* diag 715 */
        for (uint32_t crep711=0; crep711<comp_reps711; crep711++) {
        HVX_Vector vacc711 = zero;
        HVX_Vector dvec711 = zero, rawL711 = zero; /* d/8 per 256-block (held 8 tiles) + held 4-kt nibble load */
        for (uint64_t kt711=0; kt711<nkt711; kt711+=2) {
            const HVX_Vector *wp0711 = (const HVX_Vector *)(slot711 + kt711*512ull);
            const HVX_Vector *wp1711 = (const HVX_Vector *)(slot711 + (kt711+1)*512ull);
            const HVX_Vector *ap0711 = (const HVX_Vector *)(act_lo + kt711*1024);
            const HVX_Vector *ap1711 = (const HVX_Vector *)(act_lo + (kt711+1)*1024);
            HVX_Vector ssc0711 = zero, ssc1711 = zero, ssc0h711 = zero, ssc1h711 = zero;
            if ((kt711&7ull)==0) { /* new 256-block: dvec = d/8 (even-block aligned load; odd block via vror64) */
                uint64_t b256711 = kt711>>3;
                HVX_Vector rawD711 = *(const HVX_Vector *)(slot711 + nkt711*512ull + nkt711*32ull + (b256711&~1ull)*64ull);
                if (b256711&1ull) rawD711 = (HVX_Vector)Q6_V_vror_VR(rawD711, 64);
                dvec711 = Q6_Vsf_vmpy_VsfVsf(fp16x32seq_to_fp32(rawD711, maskLo16W), eighthF711);
            }
            if ((kt711&3ull)==0) rawL711 = *(const HVX_Vector *)(slot711 + nkt711*512ull + kt711*32ull); /* scale-nibble bytes, aligned: kt*32 mult of 128 */
            { HVX_Vector rawS711 = ((kt711&3ull)==0)?rawL711:(HVX_Vector)Q6_V_vror_VR(rawL711, 64);
              HVX_Vector vloB711 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(rawS711, mask0F), faclut711, 0); /* lo nibbles -> (2n+1) bytes */
              HVX_Vector vhiB711 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(rawS711, 4), faclut711, 0); /* hi nibbles -> (2n+1) bytes */
              HVX_VectorPair p16l711 = Q6_Wh_vunpack_Vb(vloB711);
              HVX_VectorPair p32l711 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16l711)); /* lo=kt factors, hi=kt+1 factors */
              HVX_VectorPair p16h711 = Q6_Wh_vunpack_Vb(vhiB711);
              HVX_VectorPair p32h711 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16h711));
              ssc0711  = Q6_Vsf_vmpy_VsfVsf(dvec711, Q6_Vsf_equals_Vw(Q6_V_lo_W(p32l711)));
              ssc1711  = Q6_Vsf_vmpy_VsfVsf(dvec711, Q6_Vsf_equals_Vw(Q6_V_hi_W(p32l711)));
              ssc0h711 = Q6_Vsf_vmpy_VsfVsf(dvec711, Q6_Vsf_equals_Vw(Q6_V_lo_W(p32h711)));
              ssc1h711 = Q6_Vsf_vmpy_VsfVsf(dvec711, Q6_Vsf_equals_Vw(Q6_V_hi_W(p32h711))); }
            HVX_Vector sa0711 = zero, sb0711 = zero, sa1711 = zero, sb1711 = zero;
            #pragma unroll
            for (int i711=0;i711<4;i711++) {
                HVX_Vector v0711 = wp0711[i711];
                sa0711 = Q6_Vw_vrmpyacc_VwVbVb(sa0711, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v0711, mask0F), iq2lut711, 0), ap0711[2*i711]);
                sb0711 = Q6_Vw_vrmpyacc_VwVbVb(sb0711, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v0711, 4), iq2lut711, 0), ap0711[2*i711+1]);
                HVX_Vector v1711 = wp1711[i711];
                sa1711 = Q6_Vw_vrmpyacc_VwVbVb(sa1711, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v1711, mask0F), iq2lut711, 0), ap1711[2*i711]);
                sb1711 = Q6_Vw_vrmpyacc_VwVbVb(sb1711, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v1711, 4), iq2lut711, 0), ap1711[2*i711+1]);
            }
            vacc711 = Q6_Vsf_vadd_VsfVsf(vacc711, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sa0711), ssc0711));
            vacc711 = Q6_Vsf_vadd_VsfVsf(vacc711, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sb0711), ssc0h711));
            vacc711 = Q6_Vsf_vadd_VsfVsf(vacc711, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sa1711), ssc1711));
            vacc711 = Q6_Vsf_vadd_VsfVsf(vacc711, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sb1711), ssc1h711));
        }
        if (crep711+1==comp_reps711) { /* store only the last compute repeat (diag 714 discards earlier ones) */
            if (cnt711==32) { *(HVX_Vector *)(oV+r0711) = vacc711; }
            else { *(HVX_Vector *)vtmp = vacc711; for (uint32_t j711=0;j711<cnt711;j711++) oV[r0711+j711] = ((float *)vtmp)[j711]; }
        }
        } /* crep711 */
        if (pushed711<total_strips711) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot711,(dma_addr_t)(uintptr_t)(w->ddr+segbase711+push_off711),(size_t)strip_bytes711)) tbad711=2; else { pushed711++; push_off711+=strip_bytes711; if (push_off711>=seglen711) push_off711=0; }
        }
    }
    return tbad711;
}

/* IQ2_XXS R-NIB4 (717; option B per research
    -- native vgather option A NOT built, gyro Stage-A verdict):
   pre-dot construct cloned from tiled_711_run (pair loop, Design-B
   lo16/hi16 tile bytes + acts, iq2_lut codes 0..5, iq2fac_lut factors
   (2n+1), dvec=d/8 per 256-block via c_eighthW). SINGLE scale per
   32-tile (IQ2_XXS has one embedded sub per 32, unlike IQ2_XS lo/hi
   pair): scale byte per (row,kt) = sub nibble (hi nibble 0, unused);
   only the lo factor chain is constructed; epilogue sums the lo+hi
   int dots first, then one equals x db per tile (2 terms/pair vs
   711's 4). Exact-class: db=(d/8)*(2*sub+1) bitwise == ggml
   d*(0.5+sub)*0.25 for all fp16 d x sub 0..15 (Stage-0 probe corners,
   an unpublished log). Strip = nkt*552 (512B weights at kt*512
   + 32B/kt sub bytes + 64B/256-block permuted d), host layout in
   host_main.c mode==717 tiled writer. PRECONDITION nkt%8==0 (host
   K%256 gate), same as 711. The 552ull literal, tiled_tile_bytes(717)
   and host tb620 move together. */
__attribute__((noinline)) int tiled_717_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb;
    (void)lut;
    (void)eightB;
    (void)fourB;
    (void)f32_32;
    (void)mask03b;
    (void)q6_i32;
    (void)q6_onehf;
    (void)one16;
    const uint64_t nkt717 = w->K/32;
    const uint64_t strip_bytes717 = nkt717*552ull;
    const uint64_t tstride717 = ((strip_bytes717+32767ull)/32768ull)*32768ull;
    const uint64_t ntiles717 = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglen717 = ntiles717*strip_bytes717;
    const uint64_t segbase717 = (uint64_t)w->tidx*seglen717;
    const uint64_t total_strips717 = (uint64_t)w->reps*ntiles717;
    const HVX_Vector iq2lut717 = *(const HVX_Vector *)iq2_lut;
    const HVX_Vector faclut717 = *(const HVX_Vector *)iq2fac_lut;
    const HVX_Vector eighthF717 = *(const HVX_Vector *)c_eighthW;
    uint8_t *tslots717 = myW;
    int tbad717 = 0; uint64_t pushed717 = 0; uint64_t push_off717 = 0; uint64_t ti_ctr717 = 0;
    while (pushed717<total_strips717 && pushed717<2 && !tbad717) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots717+(pushed717%2)*tstride717),(dma_addr_t)(uintptr_t)(w->ddr+segbase717+push_off717),(size_t)strip_bytes717)) tbad717=2; else { pushed717++; push_off717+=strip_bytes717; if (push_off717>=seglen717) push_off717=0; }
    }
    for (uint64_t sidx717=0; sidx717<total_strips717 && !tbad717; sidx717++) {
        { volatile dma_descriptor_2d *d9717 = &r->desc[r->pop_idx]; while (!d9717->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slot717 = tslots717 + (sidx717%2)*tstride717;
        uint32_t ti717 = (uint32_t)ti_ctr717; ti_ctr717++; if (ti_ctr717>=ntiles717) ti_ctr717=0; uint32_t r0717 = ti717*32;
        uint32_t cnt717 = nrows-r0717<32?(nrows-r0717):32;
        HVX_Vector vacc717 = zero;
        HVX_Vector dvec717 = zero, rawL717 = zero; /* d/8 per 256-block (held 8 tiles) + held 4-kt sub load */
        for (uint64_t kt717=0; kt717<nkt717; kt717+=2) {
            const HVX_Vector *wp0717 = (const HVX_Vector *)(slot717 + kt717*512ull);
            const HVX_Vector *wp1717 = (const HVX_Vector *)(slot717 + (kt717+1)*512ull);
            const HVX_Vector *ap0717 = (const HVX_Vector *)(act_lo + kt717*1024);
            const HVX_Vector *ap1717 = (const HVX_Vector *)(act_lo + (kt717+1)*1024);
            HVX_Vector ssc0717 = zero, ssc1717 = zero;
            if ((kt717&7ull)==0) { /* new 256-block: dvec = d/8 (even-block aligned load; odd block via vror64) */
                uint64_t b256717 = kt717>>3;
                HVX_Vector rawD717 = *(const HVX_Vector *)(slot717 + nkt717*512ull + nkt717*32ull + (b256717&~1ull)*64ull);
                if (b256717&1ull) rawD717 = (HVX_Vector)Q6_V_vror_VR(rawD717, 64);
                dvec717 = Q6_Vsf_vmpy_VsfVsf(fp16x32seq_to_fp32(rawD717, maskLo16W), eighthF717);
            }
            if ((kt717&3ull)==0) rawL717 = *(const HVX_Vector *)(slot717 + nkt717*512ull + kt717*32ull); /* sub bytes, aligned: kt*32 mult of 128 */
            { HVX_Vector rawS717 = ((kt717&3ull)==0)?rawL717:(HVX_Vector)Q6_V_vror_VR(rawL717, 64);
              HVX_Vector vloB717 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(rawS717, mask0F), faclut717, 0); /* sub nibble (lo; hi nibble 0 unused) -> (2n+1) bytes */
              HVX_VectorPair p16l717 = Q6_Wh_vunpack_Vb(vloB717);
              HVX_VectorPair p32l717 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16l717)); /* lo=kt factors, hi=kt+1 factors */
              ssc0717  = Q6_Vsf_vmpy_VsfVsf(dvec717, Q6_Vsf_equals_Vw(Q6_V_lo_W(p32l717)));
              ssc1717  = Q6_Vsf_vmpy_VsfVsf(dvec717, Q6_Vsf_equals_Vw(Q6_V_hi_W(p32l717))); }
            HVX_Vector sa0717 = zero, sb0717 = zero, sa1717 = zero, sb1717 = zero;
            #pragma unroll
            for (int i717=0;i717<4;i717++) {
                HVX_Vector v0717 = wp0717[i717];
                sa0717 = Q6_Vw_vrmpyacc_VwVbVb(sa0717, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v0717, mask0F), iq2lut717, 0), ap0717[2*i717]);
                sb0717 = Q6_Vw_vrmpyacc_VwVbVb(sb0717, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v0717, 4), iq2lut717, 0), ap0717[2*i717+1]);
                HVX_Vector v1717 = wp1717[i717];
                sa1717 = Q6_Vw_vrmpyacc_VwVbVb(sa1717, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v1717, mask0F), iq2lut717, 0), ap1717[2*i717]);
                sb1717 = Q6_Vw_vrmpyacc_VwVbVb(sb1717, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v1717, 4), iq2lut717, 0), ap1717[2*i717+1]);
            }
            vacc717 = Q6_Vsf_vadd_VsfVsf(vacc717, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(sa0717, sb0717)), ssc0717));
            vacc717 = Q6_Vsf_vadd_VsfVsf(vacc717, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(sa1717, sb1717)), ssc1717));
        }
        if (cnt717==32) { *(HVX_Vector *)(oV+r0717) = vacc717; }
        else { *(HVX_Vector *)vtmp = vacc717; for (uint32_t j717=0;j717<cnt717;j717++) oV[r0717+j717] = ((float *)vtmp)[j717]; }
        if (pushed717<total_strips717) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)(tslots717+(pushed717%2)*tstride717),(dma_addr_t)(uintptr_t)(w->ddr+segbase717+push_off717),(size_t)strip_bytes717)) tbad717=2; else { pushed717++; push_off717+=strip_bytes717; if (push_off717>=seglen717) push_off717=0; }
        }
    }
    return tbad717;
}

TILED_STRIP_OPEN_P(tiled_620_run, 2)
    HVX_Vector s0 = zero, s1 = zero;
    for (int i=0;i<4;i++) {
        HVX_Vector vsrc = wp[i];
        HVX_Vector W0, W1;
        W0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vsrc, mask0F), eightB);
        W1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vsrc, 4), eightB);
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    HVX_Vector vsum = Q6_Vw_vadd_VwVw(s0, s1);
    HVX_Vector vsf = Q6_Vsf_equals_Vw(vsum);
    HVX_Vector ssc = *(const HVX_Vector *)(tile+512);
    vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
TILED_STRIP_CLOSE_P

TILED_STRIP_OPEN_P(tiled_621_run, 2)
    HVX_Vector s0 = zero, s1 = zero;
    for (int i=0;i<4;i++) {
        HVX_Vector vsrc = wp[i];
        HVX_Vector W0, W1;
        W0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vsrc, mask0F), lut, 0);
        W1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vsrc, 4), lut, 0);
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    HVX_Vector vsum = Q6_Vw_vadd_VwVw(s0, s1);
    HVX_Vector vsf = Q6_Vsf_equals_Vw(vsum);
    HVX_Vector ssc = *(const HVX_Vector *)(tile+512);
    vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
TILED_STRIP_CLOSE_P

TILED_STRIP_OPEN_P(tiled_622_run, 2)
    HVX_Vector s0 = zero, s1 = zero;
    for (int i=0;i<4;i++) {
        HVX_Vector vsrc = wp[i];
        HVX_Vector W0, W1;
        W0 = Q6_V_vand_VV(vsrc, mask0F);
        W1 = Q6_Vub_vlsr_VubR(vsrc, 4);
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    HVX_Vector vsum = Q6_Vw_vadd_VwVw(s0, s1);
    HVX_Vector vsf = Q6_Vsf_equals_Vw(vsum);
    HVX_Vector dvv = *(const HVX_Vector *)(tile+512);
    HVX_Vector evv = *(const HVX_Vector *)(tile+640);
    vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsf, dvv), evv));
TILED_STRIP_CLOSE_P

TILED_STRIP_OPEN(tiled_627_run, 2)
    if (w->mode==670) { /* Q6_K tiled: tile = lo plane vp[0..3] (512B) + hi plane vp[4..5] (256B) + fp16 dv vp[6] (128B, [sub0 rows][sub1 rows]). Groups g=0..7 = 4-col groups; g0..3 sum into qs_lo with dv0, g4..7 into qs_hi with dv1. */
        const HVX_Vector *vp = (const HVX_Vector *)tile;
        HVX_Vector qs_lo = zero, qs_hi = zero;
        qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[0], vp[4], 0, 0, mask0F, mask03b, q6_i32), ap[0]);
        qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[0], vp[4], 1, 1, mask0F, mask03b, q6_i32), ap[1]);
        qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[1], vp[4], 0, 2, mask0F, mask03b, q6_i32), ap[2]);
        qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[1], vp[4], 1, 3, mask0F, mask03b, q6_i32), ap[3]);
        qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[2], vp[5], 0, 0, mask0F, mask03b, q6_i32), ap[4]);
        qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[2], vp[5], 1, 1, mask0F, mask03b, q6_i32), ap[5]);
        qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[3], vp[5], 0, 2, mask0F, mask03b, q6_i32), ap[6]);
        qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[3], vp[5], 1, 3, mask0F, mask03b, q6_i32), ap[7]);
        HVX_VectorPair scp = Q6_Wsf_vmpy_VhfVhf(vp[6], q6_onehf);
        HVX_VectorPair scs = Q6_W_vshuff_VVR(Q6_V_hi_W(scp), Q6_V_lo_W(scp), -4);
        HVX_Vector sclo = Q6_V_lo_W(scs), schi = Q6_V_hi_W(scs);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(qs_lo), sclo));
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(qs_hi), schi));
    } else {
    HVX_Vector rawsc_q5 = zero;
    if (w->mode==652) rawsc_q5 = load128u_q5(tile+640); /* preloaded scale raw for 652 */
    HVX_Vector sA = zero, sB = zero; /* Q3_K: int sums per 16-col sub-block (i<2 -> sA, i>=2 -> sB) */
    HVX_Vector vsum = zero;
    if (w->mode==660 || w->mode==661) { /* Q3 dedicated path (restructure): dispatch once per tile, split i-loops, no inner mode branches. */
        for (int i=0;i<2;i++) {
            HVX_Vector vsrc = wp[i];
            HVX_Vector W0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vsrc, mask0F), fourB);
            HVX_Vector W1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vsrc, 4), fourB);
            sA = Q6_Vw_vrmpyacc_VwVbVb(sA, W0, ap[2*i]);
            sA = Q6_Vw_vrmpyacc_VwVbVb(sA, W1, ap[2*i+1]);
        }
        for (int i=2;i<4;i++) {
            HVX_Vector vsrc = wp[i];
            HVX_Vector W0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vsrc, mask0F), fourB);
            HVX_Vector W1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vsrc, 4), fourB);
            sB = Q6_Vw_vrmpyacc_VwVbVb(sB, W0, ap[2*i]);
            sB = Q6_Vw_vrmpyacc_VwVbVb(sB, W1, ap[2*i+1]);
        }
    }
    else if (w->mode==652) { vsum = accum_q5_0_32x1_packed_pre(tile, ap); }
    else if (w->mode==650) { vsum = accum_q5_0_32x1_packed(tile, ap); }
    else if (w->mode==651) { vsum = accum_q5_0_32x1_aligned(wp, ap); }
    else {
    HVX_Vector s0 = zero, s1 = zero;
    HVX_Vector vplane = zero;
    if (w->mode==655) vplane = wp[4];
    else if (w->mode==654 || w->mode==653) vplane = load128u_q5(tile+512);
    for (int i=0;i<4;i++) {
        HVX_Vector vsrc = (w->mode==654 || w->mode==653) ? load128u_q5(tile+(uint64_t)i*128ull) : wp[i];
        HVX_Vector W0, W1;
        if (w->mode==621 || w->mode==625 || w->mode==642 || w->mode==643 || w->mode==644 || w->mode==645) { /* IQ4_XS: iq4nl LUT decode (not code-8); 625 r19; 642-645 r20 */
            W0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vsrc, mask0F), lut, 0);
            W1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vsrc, 4), lut, 0);
        } else if (w->mode==622 || w->mode==626 || w->mode==681) { /* Q4_K: uncentered nibble 0..15 (q4_k_lut identity; ev term carries offset); 626 r19, 681 (was 627) added */
            W0 = Q6_V_vand_VV(vsrc, mask0F);
            W1 = Q6_Vub_vlsr_VubR(vsrc, 4);
        } else if (w->mode==655 || w->mode==654 || w->mode==653) { /* Q5_0: code-16 signed via predicated OR of 0xF0 from plane (r20) */
            W0 = hvx_q5_0_or_neg(Q6_V_vand_VV(vsrc, mask0F), vplane, 2*i);
            W1 = hvx_q5_0_or_neg(Q6_Vub_vlsr_VubR(vsrc, 4), vplane, 2*i+1);
        } else {
            W0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vsrc, mask0F), eightB);
            W1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vsrc, 4), eightB);
        }
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    vsum = Q6_Vw_vadd_VwVw(s0, s1);
    } /* else (non-dedicated) */
    HVX_Vector vsf = zero;
    if (!(w->mode==660 || w->mode==661)) vsf = Q6_Vsf_equals_Vw(vsum);
    if (w->mode==660) { /* Q3_K fp32 eff scales: vacc += sf(sA)*dvA + sf(sB)*dvB, dv=d*(sc_u-32) exact fp32 */
        HVX_Vector dvA = *(const HVX_Vector *)(tile+512);
        HVX_Vector dvB = *(const HVX_Vector *)(tile+640);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sA), dvA), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sB), dvB)));
    } else if (w->mode==661) { /* Q3_K exact int scales: tile+512 = [scA_u 32B | scB_u 32B | d fp16 64B permuted]; sc via ub8->sf vunpack chain (3 ops ea) -32, d via vcvt mask/rotate once per 256 */
        HVX_Vector S = *(const HVX_Vector *)(tile+512);
        if ((kt>>3) != q3_sb) { q3_sb = kt>>3; q3_dvec = fp16x32seq_to_fp32((HVX_Vector)Q6_V_vror_VR(S, 64), maskLo16W); }
        HVX_Vector dvA = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(ub8_to_sf_vunpack(S), f32_32), q3_dvec);
        HVX_Vector dvB = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(ub8_to_sf_vunpack((HVX_Vector)Q6_V_vror_VR(S, 32)), f32_32), q3_dvec);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sA), dvA), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sB), dvB)));
    } else if (w->mode==622) { /* Q4_K: vacc += vsf*dv - ev (fp32 scale pairs in tile) */
        HVX_Vector dvv = *(const HVX_Vector *)(tile+512);
        HVX_Vector evv = *(const HVX_Vector *)(tile+640);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsf, dvv), evv));
    } else if (w->mode==681) { /* RETIRED generic-loop epilogue (was 627): contiguous 640B tile, scale vec at +512 = fp16 pairs [dv0,ev0,dv1,ev1,..]. ONE vcvt: even halves->lo=dv, odd halves->hi=ev. Superseded by dedicated 680; kept direct-selectable for the record only (generic loop degraded in builds). */
        HVX_VectorPair psc = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(tile+512));
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsf, Q6_V_lo_W(psc)), Q6_V_hi_W(psc)));
    } else if (w->mode==626) { /* RETIRED (from flag path; was Q4_K fp16 dv/ev 640B/strip-tile): vacc += vsf*dv - ev via vcvt mask/rotate; scales in split region, copied to aligned temp (odd-kt scale offsets are 64B-misaligned for direct HVX load). Degraded in generic builds; superseded by dedicated 680. Direct-selectable for the record only. */
        uint8_t stmp[128] __attribute__((aligned(128)));
        memcpy(stmp, slot + nkt*512ull + kt*64ull, 64); /* R4: bound copy to 64B consumed (final-kt no overread) */
        HVX_Vector dvv = fp16x32seq_to_fp32(*(const HVX_Vector *)stmp, maskLo16W);
        memcpy(stmp, slot + nkt*512ull + nkt*64ull + kt*64ull, 64);
        HVX_Vector evv = fp16x32seq_to_fp32(*(const HVX_Vector *)stmp, maskLo16W);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsf, dvv), evv));
    } else if (w->mode==627) { /* Q4_0 pair-interleaved fp16 scales: ONE 128B load + ONE vcvt per kt PAIR at slot+nkt*512+(kt/2)*128; even halves=even-kt rows ->lo_W, odd halves=odd-kt rows ->hi_W (r3/r4 vcvt semantics, lane-probe exact). No mask/rotate, no temp copy: 1 op/tile vs 624's 5+copy. DO NOT USE as a kernel/default (review F7): NEGATIVE CONTROL — this generic-loop form measured -23..-29% payload vs 620 across two sessions (mechanism unisolated); use mode 628 (same layout, dedicated pair loop). */
        HVX_Vector ssc;
        if ((kt & 1ull) == 0) { HVX_VectorPair pr = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(slot + nkt*512ull + (kt/2)*128ull)); ssc = Q6_V_lo_W(pr); sc_hi_saved = Q6_V_hi_W(pr); }
        else ssc = sc_hi_saved;
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==642) { /* IQ fp16 PAIR scales: one aligned 128B load (kt,kt+1 scales) + one Wsf_vmpy-by-one + one W_vshuff(-4) per PAIR; lo(sh)=even tile, hi(sh)=odd tile (verified: signature == 644). Halves vmpy/vshuff/load vs 644. DEAD (review: generic-loop pair-scales, -11..-24% vs 621; superseded by dedicated 640). PRECONDITION: nkt even via host K%256 gate (odd nkt would use stale ssc_next / overread). */
        HVX_Vector ssc;
        if ((kt&1ull)==0) {
            HVX_Vector raw = *(const HVX_Vector *)(slot + nkt*512ull + kt*64ull);
            HVX_VectorPair pr = Q6_Wsf_vmpy_VhfVhf(raw, one16);
            HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_V_hi_W(pr), Q6_V_lo_W(pr), -4);
            ssc = Q6_V_lo_W(sh); ssc_next = Q6_V_hi_W(sh);
        } else ssc = ssc_next;
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==644 || w->mode==643) { /* DEAD IQ fp16 scales (generic loop), baseline v81 idiom: aligned load (+vror64 on odd kt) + Wsf_vmpy-by-one pair + W_vshuff(-4) lower32 = 2-3 ops, sequential fp16 host layout, NO memcpy temp / NO vcvt mask-rotate (625 tax). Split-region layout as 625 (weights kt*512 aligned, scales after). */
        const uint8_t *scp = slot + nkt*512ull + kt*64ull;
        HVX_Vector raw = *(const HVX_Vector *)(scp - (uint64_t)(kt&1ull)*64ull);
        if (kt&1ull) raw = (HVX_Vector)Q6_V_vror_VR(raw, 64);
        HVX_VectorPair pr = Q6_Wsf_vmpy_VhfVhf(raw, one16);
        HVX_Vector ssc = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(pr), Q6_V_lo_W(pr), -4));
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==624 || w->mode==625) { /* fp16 row scales: vcvt even->lo/odd->hi + mask/rotate reassembly, host-permuted halves; split-region scales via aligned temp */
        uint8_t stmp[128] __attribute__((aligned(128)));
        memcpy(stmp, slot + nkt*512ull + kt*64ull, 64); /* R4: bound to 64B consumed */
        HVX_Vector ssc = fp16x32seq_to_fp32(*(const HVX_Vector *)stmp, maskLo16W);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==623) { /* KNOWN-BROKEN (R6): Q4_0 fp16 scales via landA mul_pair idiom (vmpy by 1.0 + vshuff -4) gives inf/NaN all rows — vcvt pair lane order unmatched. Retained in place for reference; DO NOT USE as a kernel. Superseded by 624. */
        HVX_VectorPair mp = Q6_Wsf_vmpy_VhfVhf(*(const HVX_Vector *)(tile+512), Q6_Vh_vsplat_R(0x3C00));
        HVX_VectorPair mpc = Q6_W_vshuff_VVR(Q6_V_hi_W(mp), Q6_V_lo_W(mp), -4);
        HVX_Vector ssc = Q6_V_lo_W(mpc);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==655 || w->mode==651) { /* Q5_0 fp32 row scales at +640 (768B tile) */
        HVX_Vector ssc = *(const HVX_Vector *)(tile+640);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==654 || w->mode==650 || w->mode==652) { /* Q5_0 fp16 row scales, landA vmpy-by-1.0 pair idiom (704B packed tile); sequential halves */
        HVX_VectorPair mp = Q6_Wsf_vmpy_VhfVhf((w->mode==652)?rawsc_q5:load128u_q5(tile+640), Q6_Vh_vsplat_R(0x3C00));
        HVX_VectorPair mpc = Q6_W_vshuff_VVR(Q6_V_hi_W(mp), Q6_V_lo_W(mp), -4);
        HVX_Vector ssc = Q6_V_lo_W(mpc);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==653) { /* DEAD reference: Q5_0 fp16 row scales, proven vcvt mask/rotate seq conversion (host permuted halves in first 64B) */
        HVX_Vector ssc = fp16x32seq_to_fp32(load128u_q5(tile+640), maskLo16W);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else { /* 620 Q4_0 / 621 IQ: fp32 row scales in tile */
        HVX_Vector ssc = *(const HVX_Vector *)(tile+512);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    }
    } /* close else (existing 620-655 tiled body) */
TILED_STRIP_CLOSE
/* 623 (KNOWN-BROKEN inf/NaN) and 627 (negative-control FAIL) keep the VERBATIM generic-loop kt body inside the skeleton:
   a clean per-mode simplification reproduced every PASS-mode signature exactly but changed these broken
   modes' garbage outputs (627 maxabs 1164.48 -> 1241.21 when simplified; verbatim reproduces baseline
   bit-exact). Exact-output preservation wins over branchiness for FAIL modes. */
TILED_STRIP_OPEN(tiled_623_run, 2)
    if (w->mode==670) { /* Q6_K tiled: tile = lo plane vp[0..3] (512B) + hi plane vp[4..5] (256B) + fp16 dv vp[6] (128B, [sub0 rows][sub1 rows]). Groups g=0..7 = 4-col groups; g0..3 sum into qs_lo with dv0, g4..7 into qs_hi with dv1. */
        const HVX_Vector *vp = (const HVX_Vector *)tile;
        HVX_Vector qs_lo = zero, qs_hi = zero;
        qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[0], vp[4], 0, 0, mask0F, mask03b, q6_i32), ap[0]);
        qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[0], vp[4], 1, 1, mask0F, mask03b, q6_i32), ap[1]);
        qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[1], vp[4], 0, 2, mask0F, mask03b, q6_i32), ap[2]);
        qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[1], vp[4], 1, 3, mask0F, mask03b, q6_i32), ap[3]);
        qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[2], vp[5], 0, 0, mask0F, mask03b, q6_i32), ap[4]);
        qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[2], vp[5], 1, 1, mask0F, mask03b, q6_i32), ap[5]);
        qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[3], vp[5], 0, 2, mask0F, mask03b, q6_i32), ap[6]);
        qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[3], vp[5], 1, 3, mask0F, mask03b, q6_i32), ap[7]);
        HVX_VectorPair scp = Q6_Wsf_vmpy_VhfVhf(vp[6], q6_onehf);
        HVX_VectorPair scs = Q6_W_vshuff_VVR(Q6_V_hi_W(scp), Q6_V_lo_W(scp), -4);
        HVX_Vector sclo = Q6_V_lo_W(scs), schi = Q6_V_hi_W(scs);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(qs_lo), sclo));
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(qs_hi), schi));
    } else {
    HVX_Vector rawsc_q5 = zero;
    if (w->mode==652) rawsc_q5 = load128u_q5(tile+640); /* preloaded scale raw for 652 */
    HVX_Vector sA = zero, sB = zero; /* Q3_K: int sums per 16-col sub-block (i<2 -> sA, i>=2 -> sB) */
    HVX_Vector vsum = zero;
    if (w->mode==660 || w->mode==661) { /* Q3 dedicated path (restructure): dispatch once per tile, split i-loops, no inner mode branches. */
        for (int i=0;i<2;i++) {
            HVX_Vector vsrc = wp[i];
            HVX_Vector W0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vsrc, mask0F), fourB);
            HVX_Vector W1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vsrc, 4), fourB);
            sA = Q6_Vw_vrmpyacc_VwVbVb(sA, W0, ap[2*i]);
            sA = Q6_Vw_vrmpyacc_VwVbVb(sA, W1, ap[2*i+1]);
        }
        for (int i=2;i<4;i++) {
            HVX_Vector vsrc = wp[i];
            HVX_Vector W0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vsrc, mask0F), fourB);
            HVX_Vector W1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vsrc, 4), fourB);
            sB = Q6_Vw_vrmpyacc_VwVbVb(sB, W0, ap[2*i]);
            sB = Q6_Vw_vrmpyacc_VwVbVb(sB, W1, ap[2*i+1]);
        }
    }
    else if (w->mode==652) { vsum = accum_q5_0_32x1_packed_pre(tile, ap); }
    else if (w->mode==650) { vsum = accum_q5_0_32x1_packed(tile, ap); }
    else if (w->mode==651) { vsum = accum_q5_0_32x1_aligned(wp, ap); }
    else {
    HVX_Vector s0 = zero, s1 = zero;
    HVX_Vector vplane = zero;
    if (w->mode==655) vplane = wp[4];
    else if (w->mode==654 || w->mode==653) vplane = load128u_q5(tile+512);
    for (int i=0;i<4;i++) {
        HVX_Vector vsrc = (w->mode==654 || w->mode==653) ? load128u_q5(tile+(uint64_t)i*128ull) : wp[i];
        HVX_Vector W0, W1;
        if (w->mode==621 || w->mode==625 || w->mode==642 || w->mode==643 || w->mode==644 || w->mode==645) { /* IQ4_XS: iq4nl LUT decode (not code-8); 625 r19; 642-645 r20 */
            W0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vsrc, mask0F), lut, 0);
            W1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vsrc, 4), lut, 0);
        } else if (w->mode==622 || w->mode==626 || w->mode==681) { /* Q4_K: uncentered nibble 0..15 (q4_k_lut identity; ev term carries offset); 626 r19, 681 (was 627) added */
            W0 = Q6_V_vand_VV(vsrc, mask0F);
            W1 = Q6_Vub_vlsr_VubR(vsrc, 4);
        } else if (w->mode==655 || w->mode==654 || w->mode==653) { /* Q5_0: code-16 signed via predicated OR of 0xF0 from plane (r20) */
            W0 = hvx_q5_0_or_neg(Q6_V_vand_VV(vsrc, mask0F), vplane, 2*i);
            W1 = hvx_q5_0_or_neg(Q6_Vub_vlsr_VubR(vsrc, 4), vplane, 2*i+1);
        } else {
            W0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vsrc, mask0F), eightB);
            W1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vsrc, 4), eightB);
        }
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    vsum = Q6_Vw_vadd_VwVw(s0, s1);
    } /* else (non-dedicated) */
    HVX_Vector vsf = zero;
    if (!(w->mode==660 || w->mode==661)) vsf = Q6_Vsf_equals_Vw(vsum);
    if (w->mode==660) { /* Q3_K fp32 eff scales: vacc += sf(sA)*dvA + sf(sB)*dvB, dv=d*(sc_u-32) exact fp32 */
        HVX_Vector dvA = *(const HVX_Vector *)(tile+512);
        HVX_Vector dvB = *(const HVX_Vector *)(tile+640);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sA), dvA), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sB), dvB)));
    } else if (w->mode==661) { /* Q3_K exact int scales: tile+512 = [scA_u 32B | scB_u 32B | d fp16 64B permuted]; sc via ub8->sf vunpack chain (3 ops ea) -32, d via vcvt mask/rotate once per 256 */
        HVX_Vector S = *(const HVX_Vector *)(tile+512);
        if ((kt>>3) != q3_sb) { q3_sb = kt>>3; q3_dvec = fp16x32seq_to_fp32((HVX_Vector)Q6_V_vror_VR(S, 64), maskLo16W); }
        HVX_Vector dvA = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(ub8_to_sf_vunpack(S), f32_32), q3_dvec);
        HVX_Vector dvB = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(ub8_to_sf_vunpack((HVX_Vector)Q6_V_vror_VR(S, 32)), f32_32), q3_dvec);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sA), dvA), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sB), dvB)));
    } else if (w->mode==622) { /* Q4_K: vacc += vsf*dv - ev (fp32 scale pairs in tile) */
        HVX_Vector dvv = *(const HVX_Vector *)(tile+512);
        HVX_Vector evv = *(const HVX_Vector *)(tile+640);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsf, dvv), evv));
    } else if (w->mode==681) { /* RETIRED generic-loop epilogue (was 627): contiguous 640B tile, scale vec at +512 = fp16 pairs [dv0,ev0,dv1,ev1,..]. ONE vcvt: even halves->lo=dv, odd halves->hi=ev. Superseded by dedicated 680; kept direct-selectable for the record only (generic loop degraded in builds). */
        HVX_VectorPair psc = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(tile+512));
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsf, Q6_V_lo_W(psc)), Q6_V_hi_W(psc)));
    } else if (w->mode==626) { /* RETIRED (from flag path; was Q4_K fp16 dv/ev 640B/strip-tile): vacc += vsf*dv - ev via vcvt mask/rotate; scales in split region, copied to aligned temp (odd-kt scale offsets are 64B-misaligned for direct HVX load). Degraded in generic builds; superseded by dedicated 680. Direct-selectable for the record only. */
        uint8_t stmp[128] __attribute__((aligned(128)));
        memcpy(stmp, slot + nkt*512ull + kt*64ull, 64); /* R4: bound copy to 64B consumed (final-kt no overread) */
        HVX_Vector dvv = fp16x32seq_to_fp32(*(const HVX_Vector *)stmp, maskLo16W);
        memcpy(stmp, slot + nkt*512ull + nkt*64ull + kt*64ull, 64);
        HVX_Vector evv = fp16x32seq_to_fp32(*(const HVX_Vector *)stmp, maskLo16W);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsf, dvv), evv));
    } else if (w->mode==627) { /* Q4_0 pair-interleaved fp16 scales: ONE 128B load + ONE vcvt per kt PAIR at slot+nkt*512+(kt/2)*128; even halves=even-kt rows ->lo_W, odd halves=odd-kt rows ->hi_W (r3/r4 vcvt semantics, lane-probe exact). No mask/rotate, no temp copy: 1 op/tile vs 624's 5+copy. DO NOT USE as a kernel/default (review F7): NEGATIVE CONTROL — this generic-loop form measured -23..-29% payload vs 620 across two sessions (mechanism unisolated); use mode 628 (same layout, dedicated pair loop). */
        HVX_Vector ssc;
        if ((kt & 1ull) == 0) { HVX_VectorPair pr = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(slot + nkt*512ull + (kt/2)*128ull)); ssc = Q6_V_lo_W(pr); sc_hi_saved = Q6_V_hi_W(pr); }
        else ssc = sc_hi_saved;
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==642) { /* IQ fp16 PAIR scales: one aligned 128B load (kt,kt+1 scales) + one Wsf_vmpy-by-one + one W_vshuff(-4) per PAIR; lo(sh)=even tile, hi(sh)=odd tile (verified: signature == 644). Halves vmpy/vshuff/load vs 644. DEAD (review: generic-loop pair-scales, -11..-24% vs 621; superseded by dedicated 640). PRECONDITION: nkt even via host K%256 gate (odd nkt would use stale ssc_next / overread). */
        HVX_Vector ssc;
        if ((kt&1ull)==0) {
            HVX_Vector raw = *(const HVX_Vector *)(slot + nkt*512ull + kt*64ull);
            HVX_VectorPair pr = Q6_Wsf_vmpy_VhfVhf(raw, one16);
            HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_V_hi_W(pr), Q6_V_lo_W(pr), -4);
            ssc = Q6_V_lo_W(sh); ssc_next = Q6_V_hi_W(sh);
        } else ssc = ssc_next;
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==644 || w->mode==643) { /* DEAD IQ fp16 scales (generic loop), baseline v81 idiom: aligned load (+vror64 on odd kt) + Wsf_vmpy-by-one pair + W_vshuff(-4) lower32 = 2-3 ops, sequential fp16 host layout, NO memcpy temp / NO vcvt mask-rotate (625 tax). Split-region layout as 625 (weights kt*512 aligned, scales after). */
        const uint8_t *scp = slot + nkt*512ull + kt*64ull;
        HVX_Vector raw = *(const HVX_Vector *)(scp - (uint64_t)(kt&1ull)*64ull);
        if (kt&1ull) raw = (HVX_Vector)Q6_V_vror_VR(raw, 64);
        HVX_VectorPair pr = Q6_Wsf_vmpy_VhfVhf(raw, one16);
        HVX_Vector ssc = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(pr), Q6_V_lo_W(pr), -4));
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==624 || w->mode==625) { /* fp16 row scales: vcvt even->lo/odd->hi + mask/rotate reassembly, host-permuted halves; split-region scales via aligned temp */
        uint8_t stmp[128] __attribute__((aligned(128)));
        memcpy(stmp, slot + nkt*512ull + kt*64ull, 64); /* R4: bound to 64B consumed */
        HVX_Vector ssc = fp16x32seq_to_fp32(*(const HVX_Vector *)stmp, maskLo16W);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==623) { /* KNOWN-BROKEN (R6): Q4_0 fp16 scales via landA mul_pair idiom (vmpy by 1.0 + vshuff -4) gives inf/NaN all rows — vcvt pair lane order unmatched. Retained in place for reference; DO NOT USE as a kernel. Superseded by 624. */
        HVX_VectorPair mp = Q6_Wsf_vmpy_VhfVhf(*(const HVX_Vector *)(tile+512), Q6_Vh_vsplat_R(0x3C00));
        HVX_VectorPair mpc = Q6_W_vshuff_VVR(Q6_V_hi_W(mp), Q6_V_lo_W(mp), -4);
        HVX_Vector ssc = Q6_V_lo_W(mpc);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==655 || w->mode==651) { /* Q5_0 fp32 row scales at +640 (768B tile) */
        HVX_Vector ssc = *(const HVX_Vector *)(tile+640);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==654 || w->mode==650 || w->mode==652) { /* Q5_0 fp16 row scales, landA vmpy-by-1.0 pair idiom (704B packed tile); sequential halves */
        HVX_VectorPair mp = Q6_Wsf_vmpy_VhfVhf((w->mode==652)?rawsc_q5:load128u_q5(tile+640), Q6_Vh_vsplat_R(0x3C00));
        HVX_VectorPair mpc = Q6_W_vshuff_VVR(Q6_V_hi_W(mp), Q6_V_lo_W(mp), -4);
        HVX_Vector ssc = Q6_V_lo_W(mpc);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==653) { /* DEAD reference: Q5_0 fp16 row scales, proven vcvt mask/rotate seq conversion (host permuted halves in first 64B) */
        HVX_Vector ssc = fp16x32seq_to_fp32(load128u_q5(tile+640), maskLo16W);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else { /* 620 Q4_0 / 621 IQ: fp32 row scales in tile */
        HVX_Vector ssc = *(const HVX_Vector *)(tile+512);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    }
    } /* close else (existing 620-655 tiled body) */
TILED_STRIP_CLOSE


TILED_STRIP_OPEN_P(tiled_681_run, 2)
    HVX_Vector s0 = zero, s1 = zero;
    for (int i=0;i<4;i++) {
        HVX_Vector vsrc = wp[i];
        HVX_Vector W0, W1;
        W0 = Q6_V_vand_VV(vsrc, mask0F);
        W1 = Q6_Vub_vlsr_VubR(vsrc, 4);
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    HVX_Vector vsum = Q6_Vw_vadd_VwVw(s0, s1);
    HVX_Vector vsf = Q6_Vsf_equals_Vw(vsum);
    HVX_VectorPair psc = Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(tile+512));
    vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsf, Q6_V_lo_W(psc)), Q6_V_hi_W(psc)));
TILED_STRIP_CLOSE_P

TILED_STRIP_OPEN_P(tiled_650_run, 2)
    HVX_Vector vsum = accum_q5_0_32x1_packed(tile, ap);
    HVX_Vector vsf = Q6_Vsf_equals_Vw(vsum);
    HVX_VectorPair mp = Q6_Wsf_vmpy_VhfVhf(load128u_q5(tile+640), Q6_Vh_vsplat_R(0x3C00));
    HVX_VectorPair mpc = Q6_W_vshuff_VVR(Q6_V_hi_W(mp), Q6_V_lo_W(mp), -4);
    HVX_Vector ssc = Q6_V_lo_W(mpc);
    vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
TILED_STRIP_CLOSE_P

TILED_STRIP_OPEN_P(tiled_651_run, 2)
    HVX_Vector vsum = accum_q5_0_32x1_aligned(wp, ap);
    HVX_Vector vsf = Q6_Vsf_equals_Vw(vsum);
    HVX_Vector ssc = *(const HVX_Vector *)(tile+640);
    vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
TILED_STRIP_CLOSE_P

TILED_STRIP_OPEN_P(tiled_660_run, 2)
    HVX_Vector sA = zero, sB = zero;
    for (int i=0;i<2;i++) {
        HVX_Vector vsrc = wp[i];
        HVX_Vector W0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vsrc, mask0F), fourB);
        HVX_Vector W1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vsrc, 4), fourB);
        sA = Q6_Vw_vrmpyacc_VwVbVb(sA, W0, ap[2*i]);
        sA = Q6_Vw_vrmpyacc_VwVbVb(sA, W1, ap[2*i+1]);
    }
    for (int i=2;i<4;i++) {
        HVX_Vector vsrc = wp[i];
        HVX_Vector W0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vsrc, mask0F), fourB);
        HVX_Vector W1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vsrc, 4), fourB);
        sB = Q6_Vw_vrmpyacc_VwVbVb(sB, W0, ap[2*i]);
        sB = Q6_Vw_vrmpyacc_VwVbVb(sB, W1, ap[2*i+1]);
    }
    HVX_Vector dvA = *(const HVX_Vector *)(tile+512);
    HVX_Vector dvB = *(const HVX_Vector *)(tile+640);
    vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sA), dvA), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sB), dvB)));
TILED_STRIP_CLOSE_P

TILED_STRIP_OPEN_P(tiled_661_run, 2)
    HVX_Vector sA = zero, sB = zero;
    for (int i=0;i<2;i++) {
        HVX_Vector vsrc = wp[i];
        HVX_Vector W0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vsrc, mask0F), fourB);
        HVX_Vector W1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vsrc, 4), fourB);
        sA = Q6_Vw_vrmpyacc_VwVbVb(sA, W0, ap[2*i]);
        sA = Q6_Vw_vrmpyacc_VwVbVb(sA, W1, ap[2*i+1]);
    }
    for (int i=2;i<4;i++) {
        HVX_Vector vsrc = wp[i];
        HVX_Vector W0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vsrc, mask0F), fourB);
        HVX_Vector W1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vsrc, 4), fourB);
        sB = Q6_Vw_vrmpyacc_VwVbVb(sB, W0, ap[2*i]);
        sB = Q6_Vw_vrmpyacc_VwVbVb(sB, W1, ap[2*i+1]);
    }
    HVX_Vector S = *(const HVX_Vector *)(tile+512);
    if ((kt>>3) != q3_sb) { q3_sb = kt>>3; q3_dvec = fp16x32seq_to_fp32((HVX_Vector)Q6_V_vror_VR(S, 64), maskLo16W); }
    HVX_Vector dvA = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(ub8_to_sf_vunpack(S), f32_32), q3_dvec);
    HVX_Vector dvB = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(ub8_to_sf_vunpack((HVX_Vector)Q6_V_vror_VR(S, 32)), f32_32), q3_dvec);
    vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sA), dvA), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sB), dvB)));
TILED_STRIP_CLOSE_P

TILED_STRIP_OPEN_P(tiled_670_run, 2)
    const HVX_Vector *vp = (const HVX_Vector *)tile;
    HVX_Vector qs_lo = zero, qs_hi = zero;
    qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[0], vp[4], 0, 0, mask0F, mask03b, q6_i32), ap[0]);
    qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[0], vp[4], 1, 1, mask0F, mask03b, q6_i32), ap[1]);
    qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[1], vp[4], 0, 2, mask0F, mask03b, q6_i32), ap[2]);
    qs_lo = Q6_Vw_vrmpyacc_VwVbVb(qs_lo, q6k_unpack_group(vp[1], vp[4], 1, 3, mask0F, mask03b, q6_i32), ap[3]);
    qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[2], vp[5], 0, 0, mask0F, mask03b, q6_i32), ap[4]);
    qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[2], vp[5], 1, 1, mask0F, mask03b, q6_i32), ap[5]);
    qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[3], vp[5], 0, 2, mask0F, mask03b, q6_i32), ap[6]);
    qs_hi = Q6_Vw_vrmpyacc_VwVbVb(qs_hi, q6k_unpack_group(vp[3], vp[5], 1, 3, mask0F, mask03b, q6_i32), ap[7]);
    HVX_VectorPair scp = Q6_Wsf_vmpy_VhfVhf(vp[6], q6_onehf);
    HVX_VectorPair scs = Q6_W_vshuff_VVR(Q6_V_hi_W(scp), Q6_V_lo_W(scp), -4);
    HVX_Vector sclo = Q6_V_lo_W(scs), schi = Q6_V_hi_W(scs);
    vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(qs_lo), sclo));
    vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(qs_hi), schi));
TILED_STRIP_CLOSE_P

TILED_STRIP_OPEN_P(tiled_dead_g_run, 2)
    HVX_Vector s0 = zero, s1 = zero;
    for (int i=0;i<4;i++) {
        HVX_Vector vsrc = wp[i];
        HVX_Vector W0, W1;
        if (w->mode==625) {
            W0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vsrc, mask0F), lut, 0);
            W1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vsrc, 4), lut, 0);
        } else if (w->mode==626) {
            W0 = Q6_V_vand_VV(vsrc, mask0F);
            W1 = Q6_Vub_vlsr_VubR(vsrc, 4);
        } else {
            W0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vsrc, mask0F), eightB);
            W1 = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vsrc, 4), eightB);
        }
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    HVX_Vector vsum = Q6_Vw_vadd_VwVw(s0, s1);
    HVX_Vector vsf = Q6_Vsf_equals_Vw(vsum);
    if (w->mode==626) {
        uint8_t stmp[128] __attribute__((aligned(128)));
        memcpy(stmp, slot + nkt*512ull + kt*64ull, 64); /* R4: bound copy to 64B consumed (final-kt no overread) */
        HVX_Vector dvv = fp16x32seq_to_fp32(*(const HVX_Vector *)stmp, maskLo16W);
        memcpy(stmp, slot + nkt*512ull + nkt*64ull + kt*64ull, 64);
        HVX_Vector evv = fp16x32seq_to_fp32(*(const HVX_Vector *)stmp, maskLo16W);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsf, dvv), evv));
    } else if (w->mode==624 || w->mode==625) {
        uint8_t stmp[128] __attribute__((aligned(128)));
        memcpy(stmp, slot + nkt*512ull + kt*64ull, 64); /* R4: bound to 64B consumed */
        HVX_Vector ssc = fp16x32seq_to_fp32(*(const HVX_Vector *)stmp, maskLo16W);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==623) {
        HVX_VectorPair mp = Q6_Wsf_vmpy_VhfVhf(*(const HVX_Vector *)(tile+512), Q6_Vh_vsplat_R(0x3C00));
        HVX_VectorPair mpc = Q6_W_vshuff_VVR(Q6_V_hi_W(mp), Q6_V_lo_W(mp), -4);
        HVX_Vector ssc = Q6_V_lo_W(mpc);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else {
        HVX_Vector ssc = *(const HVX_Vector *)(tile+512);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    }
TILED_STRIP_CLOSE_P

TILED_STRIP_OPEN_P(tiled_dead_iq_run, ((w->mode==645||w->mode==643)?4:2))
    HVX_Vector s0 = zero, s1 = zero;
    for (int i=0;i<4;i++) {
        HVX_Vector vsrc = wp[i];
        HVX_Vector W0, W1;
        W0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vsrc, mask0F), lut, 0);
        W1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vsrc, 4), lut, 0);
        s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
        s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
    }
    HVX_Vector vsum = Q6_Vw_vadd_VwVw(s0, s1);
    HVX_Vector vsf = Q6_Vsf_equals_Vw(vsum);
    if (w->mode==642) {
        HVX_Vector ssc;
        if ((kt&1ull)==0) {
            HVX_Vector raw = *(const HVX_Vector *)(slot + nkt*512ull + kt*64ull);
            HVX_VectorPair pr = Q6_Wsf_vmpy_VhfVhf(raw, one16);
            HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_V_hi_W(pr), Q6_V_lo_W(pr), -4);
            ssc = Q6_V_lo_W(sh); ssc_next = Q6_V_hi_W(sh);
        } else ssc = ssc_next;
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==644 || w->mode==643) {
        const uint8_t *scp = slot + nkt*512ull + kt*64ull;
        HVX_Vector raw = *(const HVX_Vector *)(scp - (uint64_t)(kt&1ull)*64ull);
        if (kt&1ull) raw = (HVX_Vector)Q6_V_vror_VR(raw, 64);
        HVX_VectorPair pr = Q6_Wsf_vmpy_VhfVhf(raw, one16);
        HVX_Vector ssc = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(pr), Q6_V_lo_W(pr), -4));
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else {
        HVX_Vector ssc = *(const HVX_Vector *)(tile+512);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    }
TILED_STRIP_CLOSE_P

TILED_STRIP_OPEN_P(tiled_dead_q5_run, 2)
    HVX_Vector rawsc_q5 = zero;
    if (w->mode==652) rawsc_q5 = load128u_q5(tile+640);
    HVX_Vector vsum = zero;
    if (w->mode==652) { vsum = accum_q5_0_32x1_packed_pre(tile, ap); }
    else {
        HVX_Vector s0 = zero, s1 = zero;
        HVX_Vector vplane = zero;
        if (w->mode==655) vplane = wp[4];
        else if (w->mode==654 || w->mode==653) vplane = load128u_q5(tile+512);
        for (int i=0;i<4;i++) {
            HVX_Vector vsrc = (w->mode==654 || w->mode==653) ? load128u_q5(tile+(uint64_t)i*128ull) : wp[i];
            HVX_Vector W0, W1;
            W0 = hvx_q5_0_or_neg(Q6_V_vand_VV(vsrc, mask0F), vplane, 2*i);
            W1 = hvx_q5_0_or_neg(Q6_Vub_vlsr_VubR(vsrc, 4), vplane, 2*i+1);
            s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, W0, ap[2*i]);
            s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, W1, ap[2*i+1]);
        }
        vsum = Q6_Vw_vadd_VwVw(s0, s1);
    }
    HVX_Vector vsf = Q6_Vsf_equals_Vw(vsum);
    if (w->mode==655) {
        HVX_Vector ssc = *(const HVX_Vector *)(tile+640);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==654 || w->mode==652) {
        HVX_VectorPair mp = Q6_Wsf_vmpy_VhfVhf((w->mode==652)?rawsc_q5:load128u_q5(tile+640), Q6_Vh_vsplat_R(0x3C00));
        HVX_VectorPair mpc = Q6_W_vshuff_VVR(Q6_V_hi_W(mp), Q6_V_lo_W(mp), -4);
        HVX_Vector ssc = Q6_V_lo_W(mpc);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    } else if (w->mode==653) {
        HVX_Vector ssc = fp16x32seq_to_fp32(load128u_q5(tile+640), maskLo16W);
        vacc = Q6_Vsf_vadd_VsfVsf(vacc, Q6_Vsf_vmpy_VsfVsf(vsf, ssc));
    }
TILED_STRIP_CLOSE_P
/* ===== public table wrappers (new; delegate to the verbatim helpers) ===== */
int gemv_kernels_packed_mode(uint32_t mode) { return packed_mode(mode); }
int gemv_kernels_tile_mode(uint32_t mode) { return tile_mode(mode); }
int gemv_kernels_is_tiled(uint32_t mode) { return tiled_mode(mode); }
uint64_t gemv_kernels_ppb_for(uint32_t mode) { return ppb_for(mode); }
uint64_t gemv_kernels_sb_for(uint32_t mode) { return sb_for(mode); }
uint64_t gemv_kernels_tiled_act_per_kt(uint32_t mode) { return tiled_act_per_kt(mode); }
uint64_t gemv_kernels_tiled_tile_bytes(uint32_t mode) { return tiled_tile_bytes(mode); }
uint64_t gemv_kernels_tiled_act_bytes(uint32_t mode, uint64_t K) { return tiled_act_bytes(mode, K); }
uint64_t gemv_kernels_wbuf_bytes_for(uint32_t mode, uint64_t nb, uint32_t nrows, uint64_t ppb, uint64_t target, uint32_t depth) { return wbuf_bytes_for(mode, nb, nrows, ppb, target, depth); }
uint64_t gemv_kernels_sbuf_bytes_for(uint32_t mode, uint64_t nb, uint32_t nrows, uint64_t ppb, uint64_t target, uint32_t depth) { return sbuf_bytes_for(mode, nb, nrows, ppb, target, depth); }

/* ===== factored tiled mode dispatch (new; replicates the tiled branch
 * of gemv_worker, m2_impl.c:5563-5633) =====
 * Vector-constant setup is the subset of gemv_worker's locals that the
 * tiled runs consume (mask0F/one16/lut/zero/eightB/fourB/f32_32/q6_i32/
 * q6_onehf/mask03b/maskLo16W, plus the 684-only fp4lut load) with
 * identical splats/table loads. Mode->run mapping, call order, the
 * short-form 623/627 calls, the 690-695 group, the 710/711 diag-kin
 * groupings, and the dead-generic fallback (642-645 / 652-655 / rest)
 * are verbatim. Difference vs gemv_worker: returns tb directly instead
 * of writing through to the next legacy branch; w->bad is set exactly
 * when a run returns nonzero (gemv_worker: `if (tb) w->bad = tb;`). */
int gemv_kernels_run_tiled(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows) {
    const HVX_Vector mask0F = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector one16 = Q6_Vh_vsplat_R(0x3C00); /* fp16 1.0 splat passed to tiled helpers */
    const HVX_Vector lut = *(const HVX_Vector *)iq4nl_lut;
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector eightB = *(const HVX_Vector *)c_eightB;
    const HVX_Vector fourB = *(const HVX_Vector *)c_fourB; /* passed to tiled helpers (Q3_K) */
    const HVX_Vector f32_32 = Q6_V_vsplat_R(0x42000000); /* passed to tiled helpers (661) */
    const HVX_Vector q6_i32 = Q6_Vb_vsplat_R(32); /* passed to tiled helpers (670) */
    const HVX_Vector q6_onehf = Q6_Vh_vsplat_R(0x3C00); /* passed to tiled helpers (670) */
    const HVX_Vector mask03b = *(const HVX_Vector *)c_03b;
    const HVX_Vector maskLo16W = *(const HVX_Vector *)c_maskLo16W;
    int tb;
    if (w->mode==628) { tb = tiled_628_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==682) { tb = tiled_682_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* Q4_1 exact 768B tile, dedicated pair loop (628 driver form) */
    else if (w->mode==730) { tb = tiled_730_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* E3/W1 production Q4_K fp32 static-coef + act-vec8 asum32 */
    else if (w->mode==731) { tb = tiled_731_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* E3/W1 production Q4_1 fp32 static-coef + act-vec8 asum32 */
    else if (w->mode==683) { tb = tiled_683_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* Q5_1 exact 896B tile, dedicated loop cloned from 665 (accum_q51 clone, +ev epilogue); explicit-select only, no alias/default flip */
    else if (w->mode==640) { tb = tiled_640_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==641) { tb = tiled_641_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==680) { tb = tiled_680_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==620) { tb = tiled_620_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==621) { tb = tiled_621_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==622) { tb = tiled_622_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==627) { tb = tiled_627_run(w, r, myW, act_lo, oV, vtmp, nrows); } /* pace-fix v1 macro form (verbatim generic body) */
    else if (w->mode==650) { tb = tiled_650_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==651) { tb = tiled_651_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==660) { tb = tiled_660_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==661) { tb = tiled_661_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==670) { tb = tiled_670_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==665) { tb = tiled_665_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==666) { tb = tiled_666_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==663) { tb = tiled_663_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==664) { tb = tiled_664_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==667) { tb = tiled_667_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==668) { tb = tiled_668diag_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==702) { tb = tiled_702_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==686) { tb = tiled_686_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==687) { tb = tiled_687_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==705) { tb = tiled_705_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==648) { tb = tiled_648_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==649) { tb = tiled_649_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode>=690 && w->mode<=695) { tb = tiled_690_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* gyro + remainder (693-695) int8-expand 1152B tiles (288 B/256 logical), INT8-CODEBOOK class (3e-2 tol, not exact), explicit-select only; 696 Stage-A probe has its own early branch above, untouched */
    else if (w->mode==646) { tb = tiled_646_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* IQ4_XS exact-class 552B tile-equiv (138 B/256), explicit-select only; alias 509 unchanged (621 default, 640 flag) */
    else if (w->mode==684) { const HVX_Vector fp4lut = *(const HVX_Vector *)fp4_lut; tb = tiled_684_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, fp4lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* MXFP4 exact-class (window-conditional, e in [104,143]) 576B tile-equiv (144 B/256 transferred, 136 native), explicit-select only; no alias/default change */
    else if (w->mode==647) { tb = tiled_647_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* IQ4_NL exact-class 576B tile-equiv (144 B/256 native fp16 d), explicit-select only; alias 509 unchanged */
    else if (w->mode==710 || w->mode==712 || w->mode==713) { tb = tiled_710_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* IQ2_XS T160 fp16-db 640B tile-equiv (160 B/256), non-default research record (keep-710 decision); 712 compute-only diag x32, 713 DMA-only diag */
    else if (w->mode==711 || w->mode==714 || w->mode==715 || w->mode==718) { tb = tiled_711_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* IQ2_XS T138 exact-class 552B tile-equiv (138 B/256), canonical of the pair, explicit-select only; 714 compute-only diag, 715 DMA-only diag; mode718 IQ2_S T138 rider: same helper verbatim (host expansion only, research Sec.3.3), explicit-select only */
    else if (w->mode==717) { tb = tiled_717_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* IQ2_XXS R-NIB4 exact-class 552B tile-equiv (138 B/256 transferred vs 66 native, +109%), single-scale pair loop (711 clone), explicit-select only; 718 IQ2_S built at iq2merge union via the 711-rider dispatch above */
    else if (w->mode==700) { tb = tiled_700_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* F16 Class-E: 2048B tiles, Wsf_vmpyacc f16xf16->f32, 128KiB chunked strip, explicit-select only */
    else if (w->mode==703) { tb = tiled_703_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* Wave2 F8_E4M3: 1024B tiles, on-DSP e4m3->f16 convert + Wsf_vmpyacc, 128KiB chunked strip, explicit-select only; 703b host-repack NOT built */
    else if (w->mode==701) { tb = tiled_701_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* BF16 exact <<16 widen, f32 splat acts, 2048B tiles, 128KiB chunked strip, explicit-select only */
    else if (w->mode==681) { tb = tiled_681_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); }
    else if (w->mode==623) { tb = tiled_623_run(w, r, myW, act_lo, oV, vtmp, nrows); } /* verbatim generic body (broken-mode exact-output preservation) */
#if defined(SC3_ACTB_B)
    else if (w->mode==734) { tb = tiled_734_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* S-C3 ACTB M2: 628-B */
    else if (w->mode==735) { tb = tiled_735_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* S-C3 ACTB M2: 731-B */
    else if (w->mode==736) { tb = tiled_736_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); } /* S-C3 ACTB M2: 670-B */
#endif /* defined(SC3_ACTB_B) */
    else if (tiled_mode(w->mode)) { /* remaining retained DEAD generic modes (624-626, 642-645, 652-655) in grouped helpers */
        if (w->mode>=642 && w->mode<=645) tb = tiled_dead_iq_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero);
        else if (w->mode>=652 && w->mode<=655) tb = tiled_dead_q5_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero);
        else tb = tiled_dead_g_run(w, r, myW, act_lo, oV, vtmp, nrows, tiled_tile_bytes(w->mode), mask0F, lut, eightB, fourB, f32_32, maskLo16W, mask03b, q6_i32, q6_onehf, one16, zero); /* 624-626 */
    } else {
        return -1; /* not a tiled mode: caller must gate (cf. gemv_kernels_is_tiled) */
    }
    if (tb) w->bad = tb;
    return tb;
}
