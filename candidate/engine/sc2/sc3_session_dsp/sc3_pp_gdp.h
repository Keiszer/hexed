#ifndef SC3_PP_GDP_H
#define SC3_PP_GDP_H
/* DeltaProduct (SC3_STEPS_MULTI): GDN with r updates of the state a token, H heads with keys of their own (128 numbers) and values of 64, for a batch of M tokens. What surrounds the matrices and the state step.
 * The state step (sc3_pp_gdn.h) does r M updates in place of M tokens: update t belongs to token t / r; the decay is that of the token before its first update and 1 before the others, and the result
 * is read behind the last one, where q stands. Values have 64 numbers there, too.
 *   SC3_PPDP_CONV    y = silu(convolution of x over 4 tokens), q and k by their heads' norms, laid out by updates; the last three inputs of every channel become the history
 *   SC3_PPDP_COEF    beta = sigmoid(b), d = exp(max(a softplus(alpha + dt), decay_min)) or 1; a head's 32 updates side by side, as the state step wants them
 *   SC3_PPDP_ALONG   both in one go, for up to 32 updates
 *   SC3_PPDP_FINISH  out = norm x (s silu(z)) / rms by heads, with s what the state step gave
 * sim-test/gdp holds all of it against plain C, and that against ggml. */
#include <stdatomic.h>
#include <stdint.h>
#define SC3_PPDP_C(H, r)  ((H) * (128u + (r) * 192u)) /* channels of the convolution: q [H][128], k [r][H][128], v [r][H][64] */
#define SC3_PPDP_ROW(H)   ((H) * 320u)                /* numbers of an update's row: q and k [H][128] each, v [H][64] */
#define SC3_PPDP_NEAR 16384u                          /* fast memory a thread, behind 1 KB for the table */
#define SC3_PPDP_VTCM (1024u + 7u * SC3_PPDP_NEAR)
enum { SC3_PPDP_CONV = 1, SC3_PPDP_COEF, SC3_PPDP_FINISH, SC3_PPDP_ALONG };
struct sc3_ppdp {
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm; uint32_t what, M, H, r;
    const __fp16 *x; uint32_t xs;       /* CONV: [M][xs], xs >= SC3_PPDP_C, a multiple of 64 */
    __fp16 *y; uint32_t ys;             /* [r M][ys], ys >= SC3_PPDP_ROW; q is written in every r-th row only */
    const float *taps; __fp16 *ring;     /* [4][C], [3][C]; oldest first */
    const __fp16 *hist; __fp16 *keep;   /* or NULL, for a batch that may be taken back. hist: in place of ring, [3][C] in halves. keep: [3 + M][C] in halves gets the history and the inputs, and the ring stays as it is; hist may lie in it, at any row */
    float eps;                          /* under the root, with the sum of a head's squares */
    const __fp16 *b, *al; uint32_t bs;  /* COEF: rows [M][bs] of beta [r][H] and of alpha [H], al at any place; readable up to 64 numbers past them */
    const float *dt, *a; float decay_min; /* [H], and readable up to 32; decay_min 0: none */
    float *beta, *d;                    /* [updates / 32, rounded up][32][32] */
    const __fp16 *s, *z; uint32_t ss, zs; /* FINISH: [M][ss] and [M][zs] with [H][64] */
    const float *norm; float eps_out;   /* [H][64] */
    __fp16 *out; uint32_t os;           /* [M][os]: [H][64] */
    /* state */
    _Alignas(128) atomic_uint next; atomic_uint near; /* a bit for every thread that has asked for its row; 0 before a new layer */
};
int sc3_ppdp_reset(struct sc3_ppdp *o);              /* by one thread with HVX before the others start: 0, or -77; -56: a value of a is not negative */
void sc3_ppdp_near(struct sc3_ppdp *o, uint32_t tid); /* asks for a seventh of the taps and the history, one of their seven rows, thread 7 for dt, a and, if it is set, norm; can be called as soon as M, H, r, taps and ring are set, while other work runs */
int sc3_ppdp_poll(struct sc3_ppdp *o, uint32_t tid); /* 1 advanced, 2 finished */
#endif
