#ifndef SC3_MOE_TWO_H
#define SC3_MOE_TWO_H
/* The one-phase MoE block (sc3_qwen4_moe_opt.h) for two tokens (SC3_TWO_TOK, default OFF; needs SC3_QWEN4_MOE_OPT).
 *
 * Every matrix is loaded once: router and shared expert serve both tokens, and an expert that both tokens chose is loaded once
 * and multiplied by both inputs, with a two-token kernel where its format has one. Experts run in the order token 0 ranked
 * them, then those only token 1 chose. Their results are kept and added up in each token's own order, so both tokens get
 * the bits the one-token block gives them. */
#include "sc3_qwen4_moe_opt.h"
#define SC3_MOE2_SLOT   0x14000u                              /* 4 per thread; the router's strip uses the first two */
#define SC3_MOE2_SH     (SC3_MOEP_NTH * 4u * SC3_MOE2_SLOT)   /* shared gate and up strips, 4 per thread */
#define SC3_MOE2_ACT_R  (SC3_MOE2_SH + SC3_MOEP_NTH * 4u * SC3_MOEO_SH_SLOT) /* the router's staged inputs, 256 KiB each */
#define SC3_MOE2_ACT_X  (SC3_MOE2_ACT_R + 2u * 0x40000u)      /* staged x, 4 per token */
#define SC3_MOE2_ACT_X_T SC3_MOEQ_ACT_X_T
#define SC3_MOE2_ACT_H  (SC3_MOE2_ACT_X + 8u * SC3_MOE2_ACT_X_T) /* staged hidden vectors, one per result number */
#define SC3_MOE2_ACT_H_T SC3_MOEQ_ACT_H_T
#define SC3_MOE2_NRES   18u                                   /* results: token * 8 + rank, then 16 + token for the shared expert */
#define SC3_MOE2_GU     (SC3_MOE2_ACT_H + SC3_MOE2_NRES * SC3_MOE2_ACT_H_T)
#define SC3_MOE2_DN     (SC3_MOE2_GU + SC3_MOE2_NRES * 4096u) /* down results, 16 x 8 vectors per thread */
#define SC3_MOE2_VTCM   (SC3_MOE2_DN + SC3_MOEP_NTH * 0x4000u)
_Static_assert(2u * SC3_MOE2_SLOT >= 131072u && (SC3_MOE2_GU & 127u) == 0u && SC3_MOE2_VTCM <= 0x800000u, "two-token MoE map");
struct sc3_moe2 {
    struct sc3_moeo sync;            /* err, routed and the steps' meeting points; route: see sc3_moe2_route */
    atomic_uint next, second;        /* second: token 1's choice is made */
    uint8_t *vtcm;
    uint32_t mode[7];                /* SC3_MOEQ_* */
    uint64_t router, sh_gate, sh_up, sh_down;
    const float *gate_vec, *x[2];    /* 128-aligned, as everything below */
    float *logits[2], *probs[2], *out[2];
    uint32_t ids[2][SC3_MOEP_TOPK];
    float wgt[2][SC3_MOEP_TOPK], g[2];
    uint32_t ne, expert[2u * SC3_MOEP_TOPK]; /* the distinct experts in loading order */
    uint8_t rank[2][2u * SC3_MOEP_TOPK];     /* what expert[i] is to each token: its rank, or 0xFF */
    uint64_t gate[2u * SC3_MOEP_TOPK], up[2u * SC3_MOEP_TOPK], down[2u * SC3_MOEP_TOPK];
};
int sc3_moe2_ok(const uint32_t mode[7], uint32_t vtcm_size);
void sc3_moe2_reset(struct sc3_moe2 *o); /* before the threads start */
int sc3_moe2_run(struct sc3_moe2 *o, dma_ring *r, uint32_t tid); /* as sc3_moeo_run */
int sc3_moe2_step(struct sc3_moe2 *o, dma_ring *r, uint32_t tid, uint32_t step); /* as sc3_moeo_step */
/* After both choices: the distinct experts, then sync.route(sync.ctx), which must fill gate, up and down for them. */
int sc3_moe2_route(struct sc3_moe2 *o);
#endif
