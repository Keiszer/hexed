#ifndef SC3_PP_GDN_H
#define SC3_PP_GDN_H
/* The recurrent step and gated norm of a GDN layer for a batch of prompt tokens (SC3_PP_BATCH, default OFF).
 *
 * One token at a time: S = d S; a = beta (v - S k); S += a k^T; out = S q. Here 32 tokens of a head go through at once, which is the same
 * algebra in another order. With D(j,t) the decays after token j up to t, S0 the state before the chunk and the tokens as rows:
 *   HMX 1:  A = K S0^T, C = Q S0^T, G = K K^T, H = Q K^T
 *   HVX:    a_t = beta_t (v_t - D(-1,t) A_t - sum over j < t of D(j,t) G_tj a_j), in the order of t
 *   HMX 2:  X = (H o D, j <= t) a,  U = K^T (a_j D(j,T))
 *   HVX:    out_t = D(-1,t) C_t + X_t;  S = D(-1,T) S0 + U, in single precision
 * The heads are independent. Whichever of the 7 HVX threads is free takes the next head that can go on, while HMX has the others.
 * The states of all 32 heads stay in VTCM for the whole batch. A chunk's rows of k, q, v, z and of the output move by DMA between memory and
 * buffers of the head: asked for a chunk ahead, and a head whose rows are not there yet is passed over. DMA goes past the cache, so the caller
 * writes it back and empties it before the step. */
#include <stdatomic.h>
#include <stdint.h>
#ifndef SC3_PPG_CTL
#include "sc3_quasar_kern.h" /* dma_ring */
#endif
#include "sc3_pp_vec.h"
#define SC3_PPG_HVX  SC3_PP_VEC
#define SC3_PPG_HEAD 260096u /* VTCM per head: the state twice, its chunk's work, and five buffers of 32 rows */
#define SC3_PPG_SCL  (32u * SC3_PPG_HEAD)
#define SC3_PPG_VTCM (SC3_PPG_SCL + 256u + 384u) /* the scale and the gate's table (sc3_pp_gate.h) */
#define SC3_PPG_NEAR_B 12288u
#define SC3_PPG_FEW 8u /* with SC3_PP_SMALL: up to so many tokens take the ways for small batches */
#include "sc3_pp_small.h"
#define SC3_PPG_TIGHT_B (32u * 0x20000u) /* see sc3_ppg.load */
#define SC3_PPG_SMALL(M) ((M) <= SC3_PPG_FEW && FEW_ON(SC3_FEW_STATE))
struct sc3_ppg {
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm;
    uint32_t M, heads;                      /* tokens, 1 to 8,192; heads, 32 in a real layer, fewer in tests */
    float *state;                           /* [32][128][128], updated */
    const __fp16 *q, *k, *v, *z; uint32_t qs; /* rows of qs numbers a token: q and k [16][128], normalized; v and z [32][128] */
    uint8_t *near; /* SC3_PPG_NEAR_B bytes a vector thread, in cached memory */
    const float *beta, *d;                  /* [chunk of 32 tokens][32 heads][32 tokens]; d: the decay of a token, 0 to 1. The last chunk has room for 32 tokens, too */
    const float *norm; float eps;           /* [128] */
#ifdef SC3_PP_SMALL
    /* To check a draft, whose tokens may be rejected: state stays without these tokens; their updates go to the list next (sc3_gdn_opt.h), and sc3_gdn_lazy_take keeps the accepted
     * ones. past: the list of the batch before, folded into the state here, or NULL. Two lists, because two heads share their keys. next NULL: the state is updated at once. Up to 8 tokens. */
    struct sc3_gdn_lazy *past, *next;
    /* Or NULL: asks for transfers that belong to the step behind this one, one at a call: 1 asked, 0 nothing left, negative: an error. The vector threads call it after each head's first part, thread 7
     * after its first products. Those of the vector threads have landed at the end, thread 7's need not have. It may use VTCM from SC3_PPG_TIGHT_B to SC3_PPG_SCL: with next the heads lie closer then */
    int (*load)(void *arg, dma_ring *r, uint32_t tid); void *arg;
#endif
    __fp16 *out; uint32_t os;               /* [M][os]: [32][128], normalized and gated */
#ifdef SC3_STEPS_MULTI
    /* DeltaProduct (sc3_pp_gdp.h). own: every value head has its own key head, q and k are [heads][128]. every: M are updates, so many of them a token, and only the last one's result is wanted:
     * out[token] is S q as it comes, neither scaled nor normalized nor gated (z and norm are not read); q is read in those rows only. Not with load; past and next only where both are set (sc3_gdn_lazy_fold_half). 0: as without SC3_STEPS_MULTI.
     * With every, values have 64 numbers: v and out are rows of [heads][64], state is [heads][64][128]. */
    uint32_t own, every;
    uint32_t n_past, hold; /* n_past: so many lists one behind the other in past, the first one not empty; 0: one. hold: they are the tokens before these in the same check: the state in memory stays without them */
#endif
#ifdef SC3_PP_PROF
    uint64_t (*pf)[48];                     /* times by thread, SC3_PPG_D_*; or NULL */
#endif
    /* state */
    atomic_int err; atomic_uint ready; /* the scale and the gate's table are written */
    struct { _Alignas(128) atomic_uint want; _Alignas(128) atomic_uint done; _Alignas(128) atomic_uint busy; _Alignas(128) uint32_t chunk, stage; dma_ring *r[5]; uint32_t k[5]; float p[32]; } h[32]; /* busy: 1 while a thread has the head, which alone may use the rest; 2 when it is finished. It can go on when want = done. */
    struct { _Alignas(128) uint32_t next; } th[SC3_PP_VEC_MOST + 1u];
};
/* Runs a part of the step; with SC3_PP_PROF its time (19.2 MHz ticks) is added to column k of the thread. */
enum { SC3_PPG_D_CONV = 6, SC3_PPG_D_COEF, SC3_PPG_D_IN, SC3_PPG_D_PREP, SC3_PPG_D_SOLVE, SC3_PPG_D_OUT, SC3_PPG_D_UPD, SC3_PPG_D_BACK };
#ifdef SC3_PP_PROF
static inline uint64_t sc3_ppg_now(void) { uint64_t t; asm volatile("%0 = c31:30" : "=r"(t)); return t; }
#define SC3_PPG_PART(pf, tid, k, ...) do { const uint64_t a_ = sc3_ppg_now(); __VA_ARGS__; if (pf) (pf)[tid][k] += sc3_ppg_now() - a_; } while (0)
#else
#define SC3_PPG_PART(pf, tid, k, ...) do { __VA_ARGS__; } while (0)
#endif
int sc3_ppg_reset(struct sc3_ppg *o, uint32_t vtcm_size); /* 0 or -77 */
int sc3_ppg_check(const struct sc3_ppg *o, uint32_t vtcm_size); /* only whether the reset would refuse */
int sc3_ppg_poll(struct sc3_ppg *o, dma_ring *r, uint32_t tid); /* r: the ring of an HVX thread, empty at first and in the end; as sc3_ppx_poll: 0 waiting, 1 advanced, 2 finished, negative: an error */
#endif
