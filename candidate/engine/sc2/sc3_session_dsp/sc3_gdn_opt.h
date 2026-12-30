#ifndef SC3_GDN_OPT_H
#define SC3_GDN_OPT_H
/* Faster GDN decode stages (SC3_QWEN4_GDN_OPT, default OFF). Outputs are
 * bit-identical to the sc3_gdn.c stages as the session library compiles them.
 *
 * sc3_gdn_opt.c is built with -fno-lto: its machine code is then the same in
 * the library and in the simulator tests, whatever else is linked. */
#include "sc3_gdn.h"

#define SC3_GDN_OPT_VTCM_T 0x40000u /* per thread: four 64 KiB state heads */

/* Scale n floats (n % 32 == 0, 128-byte aligned) as the scalar loop does. */
void sc3_gdn_opt_scale(float *p, uint32_t n, float a);

/* beta/alpha projection and gate prep for the V-heads of one thread.
 * err[h] gets 0, -55 or -56; the first non-zero one in head order is the
 * code the scalar gate prep would return. bf16 != 0: 701-class weights. */
void sc3_gdn_opt_ba_gate_worker(const uint8_t *w, int bf16, const float *x, float *ba,
                                const float *dt_bias, const float *ssm_a,
                                float *beta_out, float *g_out, int32_t *err,
                                uint32_t tid, uint32_t nth);

/* conv + SiLU on this thread's channels, then L2-norm of its q/k heads. */
void sc3_gdn_opt_conv_norm_worker(float *ring, const float *qkv, const float *conv_w,
                                  float *conv_out, float eps, uint32_t tid, uint32_t nth);

/* Recurrent step with all state loads queued up front, then the gated
 * RMSNorm of each finished head. nth must be 8. 0, or -41 on DMA failure. */
int sc3_gdn_opt_step_norm_worker(dma_ring *r, uint8_t *vtcm, float *state,
                                 const float *q, const float *k, const float *v,
                                 const float *g, const float *beta, float *step_out,
                                 const float *z, const float *ssm_norm, float *gated,
                                 float eps, uint32_t tid, uint32_t nth);

/* SC3_QWEN4_GDN_OPT2: the state loads are queued in the beta/alpha phase, so
 * they run while the gate and the convolution compute. The step worker then
 * only waits for them. After an error between the two, every thread must call
 * the drain before its ring is used again. Outputs stay bit-identical. */
int sc3_gdn_opt2_load_state(dma_ring *r, uint8_t *vtcm, const float *state, uint32_t tid, uint32_t nth);
int sc3_gdn_opt2_drain(dma_ring *r, uint32_t nth);
/* Prefetch this thread's beta/alpha rows and convolution weights into L2. */
void sc3_gdn_opt2_prefetch(const uint8_t *ba_w, int bf16, const float *conv_w, uint32_t tid, uint32_t nth);
void sc3_gdn_opt2_prefetch_ring(const float *ring, uint32_t tid, uint32_t nth);
#ifdef SC3_QWEN4_GDN_EARLY
/* The step for heads [4*tid, 4*tid+4), which are also this thread's share of the output matrix's input. Their loads are
 * the next transfers in the queue; the four stores are left in it. */
int sc3_gdn_early_step_worker(dma_ring *r, uint8_t *vtcm, float *state, const float *q, const float *k, const float *v,
                              const float *g, const float *beta, float *step_out, const float *z, const float *ssm_norm,
                              float *gated, float eps, uint32_t tid, uint32_t nth);
#ifdef SC3_QWEN4_GDN_LATE_Z
/* One head whose state lies in m; its store is left in the queue. 0, -41 */
int sc3_gdn_late_head(dma_ring *r, uint8_t *m, float *state, const float *q, const float *k, const float *v, const float *g, const float *beta,
                      float *step_out, const float *z, const float *ssm_norm, float *gated, float eps, uint32_t h);
#ifdef SC3_QWEN4_GDN_LAZY
/* The state step with postponed updates (default off). A token changes a head's state S to d S + delta k^T, 64 KiB read and written. Here S stays as it is in memory for up to
 * SC3_GDN_LAZY_T tokens; the updates wait in a list, and S k and S q are put together from the stored state and the list:
 *   S x = D S0 x + sum over the list of c_j (k_j . x) delta_j,   D and c_j: the decays since then.
 * Every SC3_GDN_LAZY_T-th token folds the list into the state and stores it. Same algebra as before, other rounding. One struct a layer. */
#define SC3_GDN_LAZY_T 8u
struct sc3_gdn_lazy {
    float del[SC3_GDN_LAZY_T][4096], k[SC3_GDN_LAZY_T][2048]; /* by token: delta of the 32 heads, k of the 16 */
    float c[32][SC3_GDN_LAZY_T], d[32];                       /* by head, each written by the thread that has the head */
#ifdef SC3_PP_SMALL
    float dec[32][SC3_GDN_LAZY_T];                            /* after a checked batch (sc3_ppg.next): every token's decay, so that c and d can be made for the accepted ones */
#endif
    uint32_t n, cap, fold, pad[29];                           /* tokens in the list; fold at so many; fold with the present token: set between the phases */
};
_Static_assert(sizeof(struct sc3_gdn_lazy) % 128u == 0u, "lists of the state step");
void sc3_gdn_lazy_init(struct sc3_gdn_lazy *z, uint32_t layer); /* layers fold at different tokens */
#ifdef SC3_PP_SMALL
void sc3_gdn_lazy_take(struct sc3_gdn_lazy *z, uint32_t n); /* the first n tokens of a checked batch are accepted: the list holds them, the others are gone */
#endif
void sc3_gdn_lazy_ahead(const struct sc3_gdn_lazy *z, uint32_t tid, uint32_t nth);
void sc3_gdn_lazy_ahead_of(const struct sc3_gdn_lazy *z, uint32_t h, uint32_t n); /* heads h to h + n - 1 */
/* One token of head h; M: its state in fast memory. Its update goes to the end of the list. */
void sc3_gdn_lazy_step(const HVX_Vector *M, struct sc3_gdn_lazy *z, const float *q, const float *k, const float *v, float g, float beta, float *out, uint32_t h);
void sc3_gdn_lazy_fold_half(HVX_Vector *M, struct sc3_gdn_lazy *z, uint32_t h, uint32_t n); /* DeltaProduct: values of 64, keys of its own for each head (SC3_PP_SMALL with SC3_STEPS_MULTI) */
void sc3_gdn_lazy_fold(HVX_Vector *M, struct sc3_gdn_lazy *z, uint32_t h, uint32_t n, const float *del, const float *k); /* the first n of the list, then del and k (128-aligned) if not NULL, into M */
/* sc3_gdn_late_head with it; *stored: a store is in the queue */
int sc3_gdn_lazy_head(dma_ring *r, uint8_t *m, float *state, struct sc3_gdn_lazy *z, const float *q, const float *k, const float *v, const float *g, const float *beta,
                      float *step_out, const float *zz, const float *ssm_norm, float *gated, float eps, uint32_t h, uint32_t *stored);
/* This thread's four heads: state from memory, list folded in, state stored. The ring is empty before and after. */
int sc3_gdn_lazy_settle_share(dma_ring *r, uint8_t *vtcm, float *state, struct sc3_gdn_lazy *z, uint32_t tid, uint32_t nth);
#endif
#endif
#endif
#endif
