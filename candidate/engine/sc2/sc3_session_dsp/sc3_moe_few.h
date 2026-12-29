#ifndef SC3_MOE_FEW_H
#define SC3_MOE_FEW_H
/* The MoE block for a few tokens, 1 to SC3_MOEF_M, to check a draft (SC3_PP_SMALL, default OFF; needs SC3_QWEN4_MOE_OPT, SC3_QWEN4_MOE_LEAN and SC3_TWO_TOK).
 *
 * The block for whole batches (sc3_pp_moe.h) turns every weight into a matrix tile first, which costs about as much as multiplying it with two tokens directly, and most experts
 * have only one or two tokens here. So this one multiplies directly, with the kernels of single tokens: every matrix is loaded once, its tokens are served two at a time where the
 * format has a two-token kernel. Each token gets the bits that sc3_moeo_run (SC3_QWEN4_MOE_LEAN) gives it for the same input, before its result is rounded to 16 bits.
 *
 * A piece is a thread's whole share of a matrix, 128 tiles; four are under way in each thread. The parts of the map are as large as the layer's formats need them, and parts that
 * are not needed at the same time share their place: the inputs of gate and up with the shared expert's down, whose transfers begin when those are done, and the router's inputs and the
 * shared gate and up with the hidden values and the results of down, which begin after the meeting point behind SC3_MOEO_GU.
 *
 * The shared expert has all tokens, so from SC3_MOEU_LEAST tokens on, if it is stored as 753, it goes through the matrix unit (bit SC3_FEW_EXPERTS2, needs SC3_PP_INT; sc3_moe_unit.inc), with the
 * numbers of the prompt batches: 16-bit inputs, 8-bit weights. The tokens' results then are not the bits of single tokens. The steps stay the same; the vector threads turn the stored strips
 * into bytes where they multiplied them before, and thread 7 multiplies all pairs at once when it finds them ready between two pieces of its own. To make up for that the others unpack its strips.
 * Nobody waits for these products but at the end of a step: gate's and up's are read after the meeting point behind SC3_MOEO_GU, and the shared down comes behind the experts' first pieces
 * instead of last. Its transfers therefore begin with SC3_MOEO_SWIGLU, in room that is free then.
 *
 * With carry the mix behind this block finds the first carry_u of the 64 units of its first matrix in VTCM (SC3_PPH_CARRY_* in sc3_pp_hc.h): each thread asks for its eighth when SwiGLU begins, behind the
 * pieces of down that are under way already, and waits for it before the first piece that it asked for later. Then the map has a gap from SC3_MOEO_SWIGLU on, which before that only holds what gate, up
 * and the router need. carry_u is 48, or as many eights fewer as the map needs, 16 at least. If that does not fit either, carry is set to 0.
 *
 * tight (SC3_FEW_TIGHT, only when nothing else fits, never with carry): the results of gate and up lie where those of down come later, instead of having a place of their own. They are written in
 * SC3_MOEO_GU, over the router's inputs, which nobody reads after SC3_MOEO_ROUTER, and behind the pairs of the matrix unit; read in SC3_MOEO_SWIGLU, which writes the hidden values below them; and down
 * writes over them in SC3_MOEO_DOWN. Between any two steps all threads meet. A script checks all places against the steps in which they live. */
#include "sc3_qwen4_moe_opt.h"
#include "sc3_pp_small.h"
#define SC3_MOEF_CARRY_AT 0x280000u /* as SC3_PPH_CARRY_AT and _B (sc3session_impl.c compares them) */
#define SC3_MOEF_CARRY_U  48u
#define SC3_MOEF_UNIT_B   41472u
#define SC3_MOEF_M    8u
#if defined SC3_PP_INT
#define SC3_MOEU 1
#define SC3_MOEU_LEAST 3u
#endif
#define SC3_MOEF_NE   (SC3_MOEF_M * SC3_MOEP_TOPK)
struct sc3_moef {
    struct sc3_moeo sync;                 /* err, routed and the steps' meeting points */
    atomic_uint next, chosen;             /* SwiGLU's work; tokens whose experts are picked */
    atomic_uint pick;
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm; uint32_t vtcm_size, M, n_exp, mode[7]; /* mode: SC3_MOEQ_* */
    uint64_t carry; /* address of the next mix's first matrix, or 0; sc3_moef_ok clears it when there is no room */ uint32_t carry_u; /* by sc3_moef_ok: units of it that are loaded, a multiple of 8 */
    uint64_t router, sh[3], base[3], stride[3]; /* gate, up, down; stride: from one expert to the next */
    const float *gate_vec; const __fp16 *x; __fp16 *y; /* [M][2048] */
#ifdef SC3_PP_PROF
    uint64_t pf[8][SC3_MOEO_NSTEP][3]; uint32_t ps[8]; uint64_t pk[8][2][2][2][2], pq[8][3]; /* KERN: ticks, pieces; requests for transfers: ticks, how many; the shared expert on the matrix unit */
#endif
    /* results */
    uint32_t ids[SC3_MOEF_M][SC3_MOEP_TOPK]; float wgt[SC3_MOEF_M][SC3_MOEP_TOPK], g[SC3_MOEF_M];
    /* state */
#ifdef SC3_TWINS
    uint32_t cnt[8]; atomic_uint ended, sums; /* pieces of each share, of gate and up as of down (sc3_moe_few_deal.h); shares whose down is done; the next part of the sums */
#endif
    uint32_t ne, expert[SC3_MOEF_NE]; uint8_t users[SC3_MOEF_NE], user[SC3_MOEF_NE][SC3_MOEF_M]; /* the distinct experts in loading order; for each the results it gives: token * 8 + rank */
    uint32_t tight, nx, at_x[7], slot_b, sh_b, shd_b, act_x_b, act_h_b, x3, dn3, o_x3, o_sh, o_x, o_xf, o_lg, o_r, o_h, o_gu, o_dn, o_shd, need; /* o_shd: the shared down that is multiplied directly; x3: every token's input is there a second time, at o_x3, for sc3_iq3s_strips, dn3: down's inputs are there for it only */
    struct { _Alignas(128) uint32_t due; } cw[8]; /* the thread's part of carry has not been waited for */
#ifdef SC3_MOEU
    uint32_t unit; /* 1: the shared expert goes through the matrix unit, whose lock thread 7 then holds. Places: the inputs, x and hidden values; results, banks and scales of its products; pairs of strips of gate and up; stored strips and pairs of down */
    uint32_t u_ax, u_ah, u_out, u_bank, u_scl, u_pair, u_raw, u_dpair; int u_kx[SC3_MOEF_M], u_kh[SC3_MOEF_M]; /* exponents of the tokens' factors */
    struct { _Alignas(128) atomic_uint bytes, there, done; } us[2]; /* SC3_MOEO_GU and SC3_MOEO_DOWN: strips turned into bytes; 1: thread 7's stored strips have landed; 1: the products are made */
    struct { _Alignas(128) uint32_t i, k, first, helped; } ut[8][2]; /* a thread in these steps: its next piece, its stored shares taken; 1: asked for the experts' first pieces, 1: took a strip of thread 7 */
#endif
};
#ifdef SC3_TWINS
void sc3_moef_by_work(const uint8_t *thread); /* which thread carries each share: the experts are dealt out evenly among the threads; NULL: eight equal shares. Only while nobody works */
#endif
int sc3_moef_ok(struct sc3_moef *o);      /* 1 if the formats and the number of tokens fit; lays out the map */
void sc3_moef_reset(struct sc3_moef *o);  /* before the threads start */
/* SC3_FEW_CODE: asks for the code of this layer's kernels, which has left the cache since they ran last (first pieces took 3 to 5 us longer then, NPU 2026-12-27: about 200 ns a line of 128 bytes).
 * part 0: what prepares gate's inputs, by the main thread before anything else; 1 to 8: one of the others each, by the threads when they begin. One request a thread: a second one may replace the first. */
void sc3_moef_code(const struct sc3_moef *o, uint32_t part);
int sc3_moef_run(struct sc3_moef *o, dma_ring *r, uint32_t tid); /* as sc3_moeo_run */
/* For tests that run the threads one after another: */
int sc3_moef_step(struct sc3_moef *o, dma_ring *r, uint32_t tid, uint32_t step); /* as sc3_moeo_step */
int sc3_moef_choose(struct sc3_moef *o);  /* before SC3_MOEO_GU: picks the experts of tokens that nobody has taken yet */
int sc3_moef_route(struct sc3_moef *o);   /* then the distinct experts */
#ifdef SC3_MOEU
#include <hexagon_types.h>
/* With unit SC3_MOEO_GU and SC3_MOEO_DOWN are not for sc3_moef_step but go piece by piece: 1 something done, 0 waiting for another thread, 2 finished, negative: an error. */
int sc3_moef_poll(struct sc3_moef *o, dma_ring *r, uint32_t tid, uint32_t step);
/* sc3_moe_unit.inc */
int sc3_moeu_x(struct sc3_moef *o, uint32_t t); int sc3_moeu_h(struct sc3_moef *o, uint32_t t, const float *hid); /* the inputs of token t; -55: not finite */
void sc3_moeu_gu_strip(const struct sc3_moef *o, uint32_t t, uint32_t up, uint32_t h); void sc3_moeu_dn_strip(const struct sc3_moef *o, uint32_t t, uint32_t h); /* strip h of thread t's share */
void sc3_moeu_gu_mul(const struct sc3_moef *o); void sc3_moeu_dn_mul(const struct sc3_moef *o);
void sc3_moeu_gu(const struct sc3_moef *o, uint32_t t, uint32_t up, float *d); void sc3_moeu_dn(const struct sc3_moef *o, uint32_t t, uint32_t tid, HVX_Vector *d); /* results of token t: 512, or thread tid's 256 */
#endif
#endif
