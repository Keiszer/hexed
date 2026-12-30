#ifndef SC3_PP_GDN_ANY_H
#define SC3_PP_GDN_ANY_H
/* What a GDN layer of any size needs around its matrices and its recurrent step (SC3_STEPS, SC3_STEP_GDNX), for a batch of 1 to 8,192 tokens. Quasar's own sizes run in sc3_pp_gdn_layer.h; the arithmetic is the same.
 *   Q key heads and V value heads of 128 channels; value head h reads key head h % Q, and Q is 16, as sc3_pp_gdn.h has it. A token's row: q [Q][128], k [Q][128], v [V][128].
 *   SC3_PPD_CONV   in place: x[t][c] = silu(sum of taps[i][c] x[t - 3 + i][c]), then q and k by their heads' norms; the last three inputs of every channel become the history
 *   SC3_PPD_COEF   beta = sigmoid(b), d = exp2(log2(e) a softplus(alpha + dt)), a head's 32 tokens side by side; a block [chunk of 32 tokens][32 heads][32 tokens] for every 32 heads, one block after the other
 *   SC3_PPD_GATE   x[t][c] *= z[t][c] for V heads: the state step gates its result with sigmoid(z); times z that is SiLU, which some models have there
 * The threads 0 to 6 share out heads, or chunks. The state step takes at most 32 heads, whose states fill VTCM: it runs once a block, and since 32 is a multiple of Q every block begins with key head 0. */
#include <stdatomic.h>
#include <stdint.h>
#define SC3_PPD_Q 16u
#define SC3_PPD_MAX_V 96u
#define SC3_PPD_ROUNDS(V) (((V) + 31u) / 32u)
#define SC3_PPD_COEF_B(M) (((uint64_t)(M) + 31u) / 32u * 4096u) /* bytes of beta, or of d, a block */
enum { SC3_PPD_CONV = 1, SC3_PPD_COEF, SC3_PPD_GATE };
struct sc3_ppd {
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm; uint32_t what, M, V;
    __fp16 *x; uint32_t xs;             /* [M][xs], xs >= (2 Q + V) 128, a multiple of 64 */
    const float *taps; float *ring;     /* [4][(2 Q + V) 128], [3][the same]; oldest first */
    const __fp16 *hist; __fp16 *keep;   /* or NULL, for a batch that may be taken back. hist: in place of ring, [3][(2 Q + V) 128] in halves. keep: [3 + M][the same] in halves gets the history and the inputs, and the ring stays as it is; hist may lie in it, at any row */
    float eps;                          /* under the root, with the sum of a head's squares */
    const __fp16 *z; uint32_t zs;       /* GATE: [M][zs]; x is [M][xs], xs >= 128 V then */
    const __fp16 *ba; uint32_t bs;      /* [M][bs]: V values for beta, then V for alpha; readable up to 32 values past them, bs a multiple of 64 */
    const float *dt, *a;                /* [V], and readable up to a multiple of 32 */
    float *beta, *d;                    /* SC3_PPD_ROUNDS(V) blocks each */
    /* state */
    _Alignas(128) atomic_uint next;
};
int sc3_ppd_reset(struct sc3_ppd *o);                /* by one thread with HVX before the others start: 0, or -77; -56: a value of a is not negative */
int sc3_ppd_poll(struct sc3_ppd *o, uint32_t tid);   /* 1 advanced, 2 finished */
#endif
