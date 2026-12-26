#ifndef SC3_GDN_H
#define SC3_GDN_H

#include <stdint.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "gemv_kernels.h"
#include "elem_hvx.h"

/* Q3-1 Gated DeltaNet linear-attention decode kernels (compiled only under SC3_QWEN4_GDN=1, default OFF).
 *
 * SHARED-SILU OWNERSHIP (Contract §6.3):
 *   Q3-1 freezes first and OWNS the single session-local SiLU composition
 *   sc3_gdn_silu_hvx(x) = x * elem_sigmoid_hvx(x) below.
 *   Q5-1 consumes this composition by sha pin; no divergent SiLU is permitted. */
static inline HVX_Vector sc3_gdn_silu_hvx(HVX_Vector x) {
    return Q6_Vsf_vmpy_VsfVsf(x, elem_sigmoid_hvx(x));
}

/* Softplus (stable form, exact x return for x > 20.0f; gated-delta-net-ops.c:3514-3522). */
float sc3_gdn_softplus_f32(float x);

/* Op 2: Session-local 510-class Q8_0 GEMV (20gbfit, native 34B blocks, R mult of 8)
 * and 701-class BF16 GEMV (Quasar deployment target, native 2B/elem, R mult of 8). */
void sc3_gdn_q80_gemv_worker(const uint8_t *w_q80, const float *x, float *y,
                             uint32_t R, uint32_t K, uint32_t tid, uint32_t nth);
void sc3_gdn_bf16_gemv_worker(const uint16_t *w_bf16, const float *x, float *y,
                              uint32_t R, uint32_t K, uint32_t tid, uint32_t nth);

/* Op 3: Scalar gate-prep (32 V-heads). Returns 0 on success, -55 on NaN/Inf, -56 on non-negative ssm_a. */
int sc3_gdn_gate_prep_scalar(const float *ba_raw, const float *dt_bias, const float *ssm_a,
                             float *beta_out, float *g_out);

/* Op 4+5+6: Depthwise causal conv K=4 + Shared-SiLU + ring store-back (8192 ch, 8-thread HVX). */
void sc3_gdn_conv_silu_worker(float *conv_ring, const float *qkv_in, const float *conv_w,
                              float *conv_out, uint32_t tid, uint32_t nth);

/* Op 7+8: Per-head L2-norm on q (16x128) and k (16x128) in-place: x / sqrt(sum(x^2) + eps). */
void sc3_gdn_l2norm_qk_worker(float *q_base, float *k_base, float eps,
                              uint32_t tid, uint32_t nth);

/* Op 9: Scalar recurrent step (32 V-heads, 128x128 FP32 state, h%16 q/k, DMA-stage 576 KiB/8T VTCM).
 * Returns 0 on success, -41 on DMA timeout/error. */
int sc3_gdn_step_dma_worker(dma_ring *r, uint8_t *vtcm_slot,
                            float *state_base,
                            const float *q_base, const float *k_base,
                            const float *v_base, const float *g_base,
                            const float *beta_base, float *out_base,
                            uint32_t tid, uint32_t nth);

/* Op 10: Gated RMSNorm with sigmoid(z) (NOT SiLU!), 32 V-heads x 128-dim (8-thread HVX). */
void sc3_gdn_gated_rmsnorm_worker(const float *step_out, const float *z_in,
                                  const float *ssm_norm, float *gated_out,
                                  float eps, uint32_t tid, uint32_t nth);

#endif /* SC3_GDN_H */
