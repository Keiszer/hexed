#ifndef SC3_PP_GDN_LAYER_H
#define SC3_PP_GDN_LAYER_H
/* A whole GDN layer for a batch of prompt tokens (SC3_PP_BATCH, default OFF): y = layer(x), half precision, history and state updated.
 *
 * Phases, each finished by all eight threads before the next begins:
 *   TILES  the small beta/alpha matrix as weight tiles          IN    x times the input matrix: q, k, v, z of every token; and times beta/alpha
 *   CONV   convolution, SiLU, norms of q and k; beta and decay
 * When a chunk of the input matrix is one head of 128 channels (all formats but F16 and F32), the convolution is done in IN on the results while
 * they are in VTCM, and CONV has only the history left to store. Same arithmetic.
 *   STATE  the recurrent step and gated norm (sc3_pp_gdn.h)     OUT   times the output matrix
 * x must be in memory and not in the cache: the matrices take their inputs by DMA. The thread that arrives last prepares the next phase. Infinities and NaN in x are refused with -55 in IN, a decay parameter that is not
 * negative with -56 in TILES: history and state are then as before. After any other error they are not usable. */
#include <stdatomic.h>
#ifndef SC3_PPL_CTL
#include "sc3_pp_mat.h"
#include "sc3_pp_gdn.h"
#endif
#include "sc3_pp_vec.h"
#define SC3_PPL_HVX SC3_PP_VEC
#define SC3_PPL_NEXT_AT 0x280000u /* as SC3_PPH_CARRY_AT; a unit as there (sc3_pp_session.inc compares them) */
#define SC3_PPL_NEXT_U  42u
#define SC3_PPL_NEXT_B  41472u
#define SC3_PPL_CONV_N (2u * ((64u + SC3_PP_VEC_LEAST - 1u) / SC3_PP_VEC_LEAST)) /* vectors of a thread's heads in CONV, at most */
#define SC3_PPL_CONV_B ((7u * SC3_PPL_CONV_N + 59u) * 128u) /* bytes of VTCM a thread in CONV: 7 rows of them, the gate's table, 40 vectors of results and 16 of squares */
/* the convolution in IN, behind the matrix's VTCM: history [2][3][8192] halves, of even and of odd passes; the gate's table; 32 tokens of results and squares a thread */
#define SC3_PPL_CV ((SC3_PPX_VTCM + 2047u) & ~2047u)
#define SC3_PPL_CV_GATE (SC3_PPL_CV + 98304u)
#define SC3_PPL_CV_END (SC3_PPL_CV_GATE + 384u)
/* beta/alpha in IN: 128 weight tiles, and 64 outputs of 1,024 tokens */
#define SC3_PPL_BW ((SC3_PPL_CV_END + 2047u) & ~2047u)
#define SC3_PPL_BB (SC3_PPL_BW + 131072u) /* with integers: behind the bytes, two bias banks and scales */
#define SC3_PPL_BO (SC3_PPL_BW + 262144u)
#define SC3_PPL_END (SC3_PPL_BO + 131072u)
/* o->lean: the state step's outputs replace the gates in qkvz, which it has read by then: 8,192 bytes a token less. Not for few tokens, whose rows stay in the cache */
#define SC3_PPL_WORK(cap) ((uint64_t)(cap) * (24576ull + 128ull + 8192ull) + (((uint64_t)(cap) + 31ull) & ~31ull) * 256ull + 7ull * SC3_PPG_NEAR_B) /* bytes of scratch for cap tokens */
enum { SC3_PPL_TILES, SC3_PPL_IN, SC3_PPL_CONV, SC3_PPL_STATE, SC3_PPL_OUT, SC3_PPL_N };
/* Times of a layer with SC3_PP_PROF, ticks of 19.2 MHz: 0 the whole layer. The seven vector threads summed: work 1 TILES, 2 to 4 IN (activations,
 * unpacking, results), 5 BA, 6 to 13 as SC3_PPG_D_*, 14 to 16 OUT as IN; waiting inside a phase 17 to 19 IN, 20 BA, 21 STATE, 22 to 24 OUT; from 25
 * waiting for the other threads at the end of each phase. Phases are counted with a former one for beta/alpha (BA) after IN, whose places stay zero. HMX: from 31 its work and from 37 its waiting, by phase. 43 cache handling before; 44 all work in STATE of the vector threads. */
enum { SC3_PPL_D_ALL, SC3_PPL_D_TILES, SC3_PPL_D_INW, SC3_PPL_D_BA = 5, SC3_PPL_D_OUTW = 14, SC3_PPL_D_WIN = 17, SC3_PPL_D_WBA = 20, SC3_PPL_D_WST, SC3_PPL_D_WOUT, SC3_PPL_D_END = 25, SC3_PPL_D_HMX = 31, SC3_PPL_D_HWAIT = 37, SC3_PPL_D_PRE = 43, SC3_PPL_D_STATE, SC3_PPL_D_N };
struct sc3_ppl {
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm; uint32_t vtcm_size, M;
    const __fp16 *x; __fp16 *y;             /* [M][2048] */
    uint64_t in_w, out_w; uint32_t in_mode, out_mode;
    const uint16_t *ba;                     /* BF16 [64][2048]: beta, then alpha */
    const float *conv, *dt, *a, *norm;      /* [4][8192], [32], [32], [128] */
    float *ring, *state; float eps;         /* [3][8192] with the oldest token first, [32][128][128] */
    uint8_t *work;                          /* SC3_PPL_WORK(M) */
#ifdef SC3_PP_SMALL
    struct sc3_gdn_lazy *past, *next;       /* a draft: see sc3_pp_gdn.h; or NULL */
    __fp16 *keep;                           /* a draft, up to 8 tokens: [11][8192], the convolution's inputs: the three tokens before, then these. sc3_ppl_keep_take; or NULL */
#endif
#ifdef SC3_PP_PROF
    uint64_t (*pf)[48];                     /* times by thread, SC3_PPL_D_*; or NULL */
#endif
    uint64_t carry;                         /* a draft: address of the next mix's first matrix, or 0: bit SC3_FEW_AHEAD */
    uint8_t *in_top; uint32_t in_top_have;  /* or NULL: the input matrix's largest weights, sc3_pxf.top: bit SC3_FEW_TOPS. They were used or written if few_in is set at the end and nothing failed */
    /* state */
    uint32_t carry_on;                      /* by the reset: SC3_PPL_NEXT_U units of it load when the last strips of the output matrix are on their way, unit k by thread k % 7, and lie at SC3_PPL_NEXT_AT. They are still in the
                                             * rings when this layer is done, in front of whatever comes next: that mix waits for them (sc3_pph.late), or the caller empties the rings */
    __fp16 *qkvz, *bav, *gated; float *beta, *d; uint8_t *near; /* see sc3_pp_gdn.h */ uint32_t inl, last, dry; /* dry: the state step is only checked, in sc3_ppl_reset; inl: the convolution is done in IN; last: its history of the end, 0 or 1 */
    uint32_t lean, gs;                    /* lean: set by the caller; gs: from one token of gated to the next */
    atomic_int err; _Alignas(128) atomic_uint phase; _Alignas(128) atomic_uint here;
    struct { _Alignas(128) uint32_t phase, there; } th[SC3_PP_VEC_MOST + 1u];
    union { struct sc3_ppx mat; struct sc3_ppg st; } u;
#ifdef SC3_PXF
    /* A draft, bit SC3_FEW_OUT_EARLY: the output matrix's first strips come during the state step, into the buffers where OUT unpacks them. In the state step transfers have room, in OUT the threads
     * wait for them. on: this layer does so; strips are taken in the order in which the threads ask; row: bytes of four tiles */
    struct { uint32_t on, raw, sb, row; atomic_uint strip; struct { _Alignas(128) uint32_t n, strip[SC3_PXF_NRAW]; } th[SC3_PXF_T]; } early;
    struct sc3_pxf few; uint32_t few_in, few_out; /* a few tokens: these matrices go through sc3_pp_mat_few.h; with few_in beta, alpha and the convolution are done there, too, and its history is in its place after IN */
#endif
};
int sc3_ppl_reset(struct sc3_ppl *o); /* before the threads start: 0, or -77 */
#ifndef SC3_PPL_CTL
int sc3_ppl_poll(struct sc3_ppl *o, dma_ring *r, uint32_t tid); /* as sc3_ppx_poll */
/* the shares of TILES and CONV; for tests too */
int sc3_ppl_tiles(const struct sc3_ppl *o, uint32_t tid);
void sc3_ppl_conv(const struct sc3_ppl *o, uint32_t tid);
/* the convolution in IN: chunk c (one head, one pass) and, afterwards, the history */
void sc3_ppl_conv_out(const struct sc3_ppx *m, uint32_t c, uint32_t tid);
void sc3_ppl_conv_end(const struct sc3_ppl *o, uint32_t tid);
void sc3_ppl_coef(const struct sc3_ppl *o, uint32_t tid);
#ifdef SC3_PP_SMALL
void sc3_ppl_keep_take(float *ring, const __fp16 *keep, uint32_t n); /* the history when n tokens of the draft stay */
void sc3_ppl_ba_few(const struct sc3_ppl *o, uint32_t tid); /* up to SC3_PPG_FEW tokens: beta and alpha before their functions, without the matrix unit; a share of TILES */
#endif
#ifdef SC3_PXF
void sc3_ppl_conv_few(const struct sc3_pxf *f, uint32_t j, uint32_t tid); /* head j of the input matrix's results for all tokens; its history */
void sc3_ppl_conv_ahead(const struct sc3_pxf *f, uint32_t k);             /* asks for the inputs (k = 0), then for the weights or the history of eight heads; k of SC3_PPL_AHEAD */
void sc3_ppl_ba_side(const struct sc3_pxf *f, uint32_t k, uint32_t tid);  /* part k of 2 M of beta and alpha, the matrix in VTCM */
#define SC3_PPL_AHEAD 17u
#endif
void sc3_ppl_flush(void); /* writes the whole data cache back and empties it */
/* 2,048 numbers, half <-> single precision */
void sc3_pp_to_hf(__fp16 *y, const float *x);
void sc3_pp_to_hf_pair(__fp16 *y, const float *x); /* 64 values */
void sc3_pp_to_sf(float *y, const __fp16 *x);
#endif
void sc3_ppl_fail(struct sc3_ppl *o, int rc);
#endif
