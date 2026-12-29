#ifndef SC3_PP_SMALL_H
#define SC3_PP_SMALL_H
/* The parts that make batches of up to 8 tokens fast (SC3_PP_SMALL, default OFF), to check a draft. Each has a bit here, so that one engine can measure every part alone and all of
 * them together: the top 8 bits of a batch request's R, and for the bits from 256 on SC3_PP_FEW_MORE in its mode, switch parts OFF for that batch (cli/quasar/quasar_gen.c: QUASAR_FEW). With SC3_PP_SMALL_FIXED, and in the simulator tests, all are on. */
#define SC3_FEW_MIX      1u   /* mixes: weights by DMA (sc3_pp_hc_int.inc); with MIX2 on: drafts empty the whole cache only where it is needed (sc3_pp_hc_run) */
#define SC3_FEW_EXPERTS  2u   /* experts multiplied directly (sc3_moe_few.h) */
#define SC3_FEW_STATE    4u   /* GDN: the state as activations (sc3_pp_gdn.c) */
#define SC3_FEW_BA       8u   /* GDN: beta and alpha directly (sc3_pp_gdn_in.c) */
#define SC3_FEW_MATRIX   16u  /* GDN: the two big matrices */
#define SC3_FEW_MIX2     32u  /* mixes: cheaper conversion of the weights */
#define SC3_FEW_ATT      64u  /* attention */
#define SC3_FEW_EXPERTS2 128u /* experts: further kernels */
#define SC3_FEW_OUT_EARLY 256u /* GDN, drafts: the output matrix begins to load during the state step (sc3_pp_gdn_layer.c) */
#define SC3_FEW_CARRY     512u /* experts: up to three quarters of the next mix's first matrix come during SwiGLU, when transfers have nothing else to do (sc3_moe_few.h) */
#define SC3_FEW_ROUTER    1024u /* experts: the router takes two tokens at a time (sc3_bf16_strip.h) */
/* 2048 to 16384: SC3_QK_P_* in sc3_quasar_kern.h */
#define SC3_FEW_SLICE     32768u /* output layer of a draft: slices of 36,864 outputs instead of 12,288, so 7 hand-overs instead of 21 (sc3_pp_head.inc). The last bit the request has room for */
/* Bits from 65536 on are the other way round: a check has these parts only when it asks for them, with the same bits in K of its request (SC3_PP_K_FEW). Without SC3_PP_SMALL_SWITCH they are left out. */
#define SC3_FEW_UNIT_ONCE 0x10000u /* the matrix unit is taken by the first step that needs it and given back at the request's end (sc3_unit_lock) */
#define SC3_FEW_QUICK     0x20000u /* less for the main thread to do alone between two steps: no times by step (USE lines), structures cleared only where the reset does not do it anyway */
#define SC3_FEW_TIGHT     0x400000u /* experts: a layer whose map is too large for VTCM is laid out a second time, closer (sc3_moef.tight), before it goes the way of whole batches: with 8 tokens 6 of 40 layers of the IQ3_S file. The scores change, because the direct way gives other last bits than batches */
#define SC3_FEW_TOPS      0x800000u /* GDN: the largest weights of the input matrix's strips are kept, format 752 (sc3_pp_tops.inc). On for drafts since 2026-12-27: 0.42 ms a check of 5 tokens */
#define SC3_FEW_GDN_CODE  0x200000u /* the mix before a GDN layer asks for that layer's code (sc3_pp_code.inc) */
#define SC3_FEW_AHEAD     0x100000u /* GDN: the first units of the mix behind it load while the output matrix ends, and go on loading across the border of the two steps (sc3_ppl.carry, sc3_pph.late) */
#define SC3_FEW_CODE      0x80000u /* experts: the code of the layer's kernels is asked for before it runs (sc3_moef_code); needs SC3_QK_SWITCH. on for drafts since 2026-12-27: 0.87 ms a check of 5 tokens. */
#define SC3_FEW_STEPS     0x40000u /* the code of the mixes, attention, the indexer and the experts' step is asked for ahead (sc3_pp_code.inc) */
/* Bits from 0x1000000 to 0x20000000 are asked for as well, but by any batch, not only a check: they travel in the top six bits of its mode (SC3_PP_ASK). No byte of any result depends on them. */
#define SC3_FEW_CALM      0x1000000u /* a thread that waits in a mix, GDN, attention, the indexer or a matrix reads the timer in every 1,024th round only: eight threads that read it in every round slow all transfers from 127.4 to 114.5 GB/s (2026-12-25). There are no times by step then, only whole steps */
#define SC3_FEW_IQ3S      0x2000000u /* experts of up to 8 tokens: the kernel that is fastest for each number of users (SC3_IQ3_SCALAR; sc3_quasar_kern.h) */
#define SC3_FEW_ATT_CLEAN 0x4000000u /* a check: the mixes before and behind attention clean by address what they load, instead of emptying the whole cache, which threw out code and tables, too, 20 times a check. The indexer and attention write their results through the cache only, and clean themselves what they load by DMA (x, gated, new rows of keys, values and pools). The first mix of a check and the one behind the engram step still empty it all */
#ifdef SC3_IQ3_SCALAR
#define SC3_FEW_ASKS      (SC3_FEW_CALM | SC3_FEW_IQ3S | SC3_FEW_ATT_CLEAN) /* all of these that this engine knows */
#else
#define SC3_FEW_ASKS      (SC3_FEW_CALM | SC3_FEW_ATT_CLEAN)
#endif
#ifdef SC3_PP_SMALL_SWITCH
#include <stdint.h>
extern uint32_t sc3_few_off;
#define FEW_ON(part) (!(sc3_few_off & (part)))
#define FEW_ASKED(part) (sc3_few_off & (part))
#else
#define FEW_ON(part) 1
#define FEW_ASKED(part) 0u
#endif
#endif
