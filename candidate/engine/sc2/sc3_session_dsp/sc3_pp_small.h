#ifndef SC3_PP_SMALL_H
#define SC3_PP_SMALL_H
/* The parts that make batches of up to 8 tokens fast (SC3_PP_SMALL, default OFF), to check a draft. Each has a bit here, so that one engine can measure every part alone and all of
 * them together: the top 8 bits of a batch request's R switch parts OFF for that batch (cli/quasar/quasar_gen.c: QUASAR_FEW). With SC3_PP_SMALL_FIXED, and in the simulator tests, all are on. */
#define SC3_FEW_MIX      1u   /* mixes: weights by DMA (sc3_pp_hc_int.inc); with MIX2 on: drafts empty the whole cache only where it is needed (sc3_pp_hc_run) */
#define SC3_FEW_EXPERTS  2u   /* experts multiplied directly (sc3_moe_few.h) */
#define SC3_FEW_STATE    4u   /* GDN: the state as activations (sc3_pp_gdn.c) */
#define SC3_FEW_BA       8u   /* GDN: beta and alpha directly (sc3_pp_gdn_in.c) */
#define SC3_FEW_MATRIX   16u  /* GDN: the two big matrices */
#define SC3_FEW_MIX2     32u  /* mixes: cheaper conversion of the weights */
#define SC3_FEW_ATT      64u  /* attention */
#define SC3_FEW_EXPERTS2 128u /* experts: further kernels */
#ifdef SC3_PP_SMALL_SWITCH
#include <stdint.h>
extern uint32_t sc3_few_off;
#define FEW_ON(part) (!(sc3_few_off & (part)))
#else
#define FEW_ON(part) 1
#endif
#endif
