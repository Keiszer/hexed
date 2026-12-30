#ifndef SC3_PP_ELEM_H
#define SC3_PP_ELEM_H
/* What stands between the matrices of two steps (SC3_STEPS, sc3_steps.h), for a batch of prompt tokens. The matrices themselves go through sc3_pp_mat.h.
 *   SC3_PPC_GATED  a dense layer: b = act(a) b, both [M][W]; act: SiLU, or with act = SC3_PPC_GELU the tanh form of GELU. from, a multiple of 64: only so many columns count, b becomes 0 behind them whatever stands there; 0: all
 *                  act = SC3_PPC_RELU2 (SC3_STEPS_MULTI): no gate, b = (relu(16 tanh(a / 16)))^2, whatever b held
 *   SC3_PPC_CONV   a short convolution: a = [M][3 W], the parts b, c, x of a token one after the other; out[t][i] = c[t][i] * sum over k < len of taps[k][i] (b x)[t - len + 1 + k][i].
 *                  The b x of the len - 1 tokens before the batch are the state, oldest first. It is read only: sc3_ppc_state gives the next one, once every thread has ended
 *   SC3_PPC_MOVE   after a convolution of one token: the state moves on by it, in place; instead of sc3_ppc_state, by all threads. b is not used
 *   for experts, with the rows of the tokens that chose one (list[k]: the token of row k, each at most once): all by rows
 *   SC3_PPC_TAKE   b[k] = a[list[k]]      SC3_PPC_CLEAR  sum[k] = 0      SC3_PPC_GIVE   sum[list[k]] += wgt[k] a[k]      SC3_PPC_HALF   b[k] = sum[k]
 *   SC3_PPC_ADD    b[k] += taps[0]: the same numbers to every row, what attention's matrices have as bias. By rows, too
 *   SC3_PPC_PART   b[k] = the W values at a + k from           SC3_PPC_INPUTS b[k] += a[k], normalized len numbers at a time and times taps[0][len]; W is a multiple of len. By rows, both
 * With one token the threads share out its width (not for these four). Threads 0 to 6 take blocks of tokens from one counter; the matrix unit is not used. All through the cache. Values that are not finite pass on to the next matrix step, which refuses them. */
#include "sc3_pp_vec.h"
#include <stdatomic.h>
#include <stdint.h>
#define SC3_PPC_HVX   SC3_PP_VEC
#define SC3_PPC_BLOCK 16u                                /* tokens a thread takes at a time in a convolution */
#define SC3_PPC_MAX_L 16u
#define SC3_PPC_MAX_W 8192u
#define SC3_PPC_ROWS_B (SC3_PPC_BLOCK + SC3_PPC_MAX_L - 1u) /* rows of b x a thread holds in VTCM */
#define SC3_PPC_TAB   0u                                 /* sc3_pp_gate.h */
#define SC3_PPC_ROWS(W, tid) (4096u + (tid) * SC3_PPC_ROWS_B * (W) * 4u)
#define SC3_PPC_VTCM(W) SC3_PPC_ROWS(W, SC3_PP_VEC_MOST)
#define SC3_PPC_GELU  2u
#define SC3_PPC_RELU2 3u
enum { SC3_PPC_GATED = 1, SC3_PPC_CONV, SC3_PPC_MOVE, SC3_PPC_TAKE, SC3_PPC_CLEAR, SC3_PPC_GIVE, SC3_PPC_HALF, SC3_PPC_ADD, SC3_PPC_PART, SC3_PPC_INPUTS };
struct sc3_ppc {
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm; uint32_t vtcm_size, M, W, what, len, act;  /* tokens; width, a multiple of 128; SC3_PPC_*; tokens the filter reaches over, 2 to SC3_PPC_MAX_L */
    const __fp16 *a; __fp16 *b;                          /* CONV: b is the result, [M][W] */
    const float *taps, *state;                           /* [len][W], [len - 1][W], oldest first */
    const uint32_t *list; const float *wgt; float *sum;  /* [M], [M], [any][W] */
    uint32_t from; float eps;                            /* PART: values from a row of a to the next; GATED: the columns that count; INPUTS */
    /* state */
    _Alignas(128) atomic_uint next;
};
int  sc3_ppc_reset(struct sc3_ppc *o);                   /* before the threads start, by one with HVX: 0, or -77 */
int  sc3_ppc_poll(struct sc3_ppc *o, uint32_t tid);      /* 1 advanced, 2 finished */
void sc3_ppc_wide(float *restrict d, const __fp16 *restrict s, uint32_t n); void sc3_ppc_half(__fp16 *restrict d, const float *restrict s, uint32_t n); /* a row to floats and back; n a multiple of 128, both 128-aligned */
void sc3_ppc_rows(const struct sc3_ppc *o, float *rows, int32_t first, uint32_t n); /* b x of n tokens, `first` counted from the batch's first one, from 1 - len on; rows may lie before the state they are read from, or be it. By one thread with HVX */
void sc3_ppc_state(const struct sc3_ppc *o, float *state); /* the state after the batch; may be o->state. By one thread with HVX */
#endif
