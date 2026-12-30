#ifndef SC3_PP_NORM_H
#define SC3_PP_NORM_H
/* Between two steps of a model with a plain residual (SC3_STEPS, sc3_steps.h), for a batch of prompt tokens: closes the step before and opens the next one, a token at a time.
 *   v = y, or what is held (y NULL)            the last step's results; NULL and no held: nothing to close
 *   v = v / rms(v) * g_out                     with g_out
 *   SC3_PPN_KEEP   held = v                    the first of several parts
 *   SC3_PPN_MORE   held += v                   another one
 *   SC3_PPN_ADD    res += v, with SC3_PPN_HELD also what is held; then res *= scale, if scale is not 0
 *   x = res / rms(res) * g_in, or res itself   the next step's input, in half precision; x NULL: there is none
 *   x2 = res / rms(res) * g_in2                a second one, for a router that has norm weights of its own; x2 NULL: there is none. Only with x
 * With SC3_STEPS_MULTI and streams n = 2 or 3 the residual is n streams, res + j far for stream j, and numbers that are the same everywhere mix them:
 *   SC3_PPN_ADD    S_j = sum of mix[j][k] S_k + write[j] v       mixed: read [3], write [3], mix [3][3] of the step that is closed; scale is not used
 *   x = r / rms(r) * g_in, r = sum of reads[j] S_j               reads: those three numbers of the step that is opened; x NULL and reads given: r goes to stream 0, where the output layer looks for a plain residual
 *   spread: before all that, stream 0 is copied to the others: the beginning of a text's embeddings. x2 is not for streams
 * Threads 0 to 6 take two tokens at a time from one counter; the matrix unit is not used, thread 7 has nothing to do. Everything goes through the cache: the caller sees to it that y,
 * which other steps store by DMA, is not in it, and writes x back before a step that loads it by DMA. -55: a value is not finite; residuals may have changed by then. */
#include "sc3_pp_vec.h"
#include <stdatomic.h>
#include <stdint.h>
#define SC3_PPN_HVX   SC3_PP_VEC
#define SC3_PPN_MAX_W 8192u
#define SC3_PPN_ROW_B 32768u                          /* a thread's row in VTCM, f32[width] */
#define SC3_PPN_VTCM  (SC3_PP_VEC_MOST * SC3_PPN_ROW_B)
enum { SC3_PPN_KEEP = 1, SC3_PPN_MORE = 2, SC3_PPN_ADD = 4, SC3_PPN_HELD = 8 };
struct sc3_ppn {
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm; uint32_t vtcm_size, M, W, what;    /* tokens; width, a multiple of 64; SC3_PPN_* */
    const __fp16 *y; float *res, *held; __fp16 *x, *x2;    /* [M][W] each */
    const float *g_out, *g_in, *g_in2; float eps_out, eps_in, scale;
#ifdef SC3_STEPS_MULTI
    uint32_t streams, spread; size_t far; const float *mixed, *reads; /* streams 0 or 1: a plain residual */
#endif
    /* state */
    atomic_int err; _Alignas(128) atomic_uint next;
};
int sc3_ppn_reset(struct sc3_ppn *o);                 /* before the threads start: 0, or -77 */
int sc3_ppn_poll(struct sc3_ppn *o, uint32_t tid);    /* one step: 1 advanced, 2 finished, negative: the first error of any thread */
void sc3_ppn_fail(struct sc3_ppn *o, int rc);
void sc3_ppn_near(const float *g, uint32_t W);        /* asks for norm weights that one token will need soon; g NULL: nothing. At most two such requests in a row */
void sc3_ppn_scale(float *r, float s, uint32_t W);     /* one row, for single tokens */
#endif
