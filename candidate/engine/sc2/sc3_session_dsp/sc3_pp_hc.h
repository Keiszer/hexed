#ifndef SC3_PP_HC_H
#define SC3_PP_HC_H
/* A hyper-connection mix for a batch of prompt tokens (SC3_PP_BATCH, default OFF): the block's inputs x and scatter weights inj of every
 * token from its residual. With y, the block before is first added to the residual: res[s] += inj[s] * y, which saves reading it twice.
 *
 * In rounds of up to 2,048 tokens, each matrix stays unpacked in VTCM for a whole round. Phases, each finished by all threads before the next:
 *   DOWN_W  the 8192 x 260 matrix as fp16 weight tiles    DOWN  add y, normalize; times that matrix on HMX, 32 tokens a pass
 *   MID     SiLU of the 256 values, inj; the 256 x 8192 matrix as tiles   UP  gates on HMX, 32 tokens a pass; the gated sum of the streams
 * Without x there is only ADD, the first half of DOWN; with far the residuals and y come and go by DMA there, too. Threads 0 to 6 take two tokens at a time from one counter, thread 7 drives HMX.
 * With x the residuals come and go by DMA, past the cache: every thread has three buffers of two tokens, one in work, one loading, one being
 * stored. y comes by DMA too, to where the last stream of the same two tokens will be written as activations, unless the matrix unit still
 * reads that buffer when the pair is queued: then through the cache. The caller must have written back and dropped all cached residuals and y
 * before (sc3_pp_hc_run flushes the whole cache). ADD, weights and x go through the cache. A residual that is not finite is refused with -55;
 * residuals may have changed by then. */
#include <stdatomic.h>
#include <stdint.h>
#ifndef SC3_PPH_CTL
#include "sc3_quasar_kern.h"
#endif
#include "sc3_pp_vec.h"
#define SC3_PPH_HVX   SC3_PP_VEC
#define SC3_PPH_ROUND 2048u
#define SC3_PPH_ACT   0x480000u  /* two buffers of 32 tokens */
#define SC3_PPH_ACT_B 0x80000u
#define SC3_PPH_SLOTS 3u
#define SC3_PPH_SLOT(i) ((i) < 16u ? 0x580000u + (i) * 0x10000u : 0x7B0000u + ((i) - 16u) * 0x10000u) /* 21 of 64 KB */
#define SC3_PPH_LO    0x680000u  /* [64][9] tiles: 256 values and 4 scatter weights of 32 tokens */
#define SC3_PPH_BIAS  0x7A0000u
#define SC3_PPH_GAM   0x7A0100u  /* a copy of gamma */
#define SC3_PPH_TAB   0x7A8100u  /* the gates' table */
#define SC3_PPH_NONE  0x7A8300u  /* 4 KB: inputs of the token that a last pair lacks */
#define SC3_PPH_VTCM  0x800000u
#define SC3_PPH_GATE  0x400000u  /* 3 buffers of 256 tiles, below the slots */
#define SC3_PPH_NG    3u
#define SC3_PPH_ADD_Y(i) ((i) * 0x2000u) /* 21 of 8 KB: y of two tokens in ADD, which has no weights */
enum { SC3_PPH_DOWN_W, SC3_PPH_DOWN, SC3_PPH_MID, SC3_PPH_UP, SC3_PPH_ADD, SC3_PPH_N };
struct sc3_pph {
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm; uint32_t vtcm_size, M;
    const uint8_t *down, *up; uint32_t groups, up_mode; const float *gamma; float eps; /* 9 groups of 1,152 B tiles; stored layout 753 or another of sc3_qk_tiles_f16 */
    float *res;             /* [M][4][2048] */
    float *inj;             /* [M][32]: 0 to 3 read with y, then written; 4 to 7 factors of the normalization, from DOWN to UP */
    const __fp16 *y;        /* [M][2048] or NULL */
    __fp16 *x;              /* [M][2048], or NULL: only add y */
    uint32_t far;           /* without x: 1: by DMA, the same bytes; needs the VTCM and what is said above about the cache. The reset clears it where it does not apply */
#ifdef SC3_PP_PROF
    uint64_t (*pf)[48];     /* times by thread, SC3_PPH_D_LOAD and the next; or NULL */
#endif
    /* state */
#ifdef SC3_PP_INT /* both products with integers and in one phase, sc3_pp_hc_int.inc; two passes are under way, so 32 pairs */
    uint32_t ints, up_ord; int k0; uint16_t ka[32]; int8_t kq[32]; uint32_t kh[32];
    _Alignas(128) atomic_uint low; _Alignas(128) atomic_uint gates; _Alignas(128) atomic_uint nmid; _Alignas(128) atomic_uint nemit; /* passes multiplied by the first and the second matrix; passes and pairs taken for steps 2 and 3 */
    struct { _Alignas(128) atomic_uint in, mid; } pass[4]; _Alignas(128) atomic_uint out[32]; /* pairs in place; pass + 1 after step 2; pair + 1 after step 3 */
#ifdef SC3_PP_SMALL /* sc3_pp_hc_few.inc */
    uint32_t carried, late; _Alignas(128) atomic_uint nturn; _Alignas(128) atomic_uint turned; /* carried: set by the caller, see SC3_PPH_CARRY_U, 0 to it; those units taken, and turned. late: set by the caller, 1: they are still on their way, unit k the k / 7 + 1st transfer in the ring of thread k % 7, before all others */
    const uint8_t *keep; uint32_t few; /* keep: set by the caller, sc3_pph_keep's block or NULL; few: this mix goes that way */
    _Alignas(128) atomic_uint jobs; _Alignas(128) atomic_uint there; _Alignas(128) atomic_uint cols; _Alignas(128) atomic_uint filled; _Alignas(128) atomic_uint fmid; _Alignas(128) atomic_uint strips[64]; /* what the threads begin with; parts of keep in VTCM, a bit each; units of the first matrix turned, pairs filled in, SiLU done; units of the second matrix */
    struct { _Alignas(128) uint32_t begun, job, held, cur, unit[2], in[2], fill, kept, landed; } ft[SC3_PP_VEC_MOST]; struct { _Alignas(128) atomic_uint v; } land[SC3_PP_VEC_MOST]; /* land, landed: how many of the thread's late units are there */ /* a thread's units on their way; in, fill, kept: how many of its transfers have to end first, 0: nothing (left) to do */
#endif
#endif
    atomic_int err; _Alignas(128) atomic_uint phase; _Alignas(128) atomic_uint here; _Alignas(128) atomic_uint next; _Alignas(128) atomic_uint hmx;
    struct { _Alignas(128) atomic_uint v; } full[SC3_PPH_ROUND / 32u];
    struct { _Alignas(128) uint32_t phase, there, q[SC3_PPH_SLOTS], in[SC3_PPH_SLOTS], out[SC3_PPH_SLOTS], placed[SC3_PPH_SLOTS], cur, held, end, pushed, popped; } th[SC3_PP_VEC_MOST + 1u]; /* pairs in the slots, which transfer of the thread filled or stored each, and whether y came by DMA */
};
#ifdef SC3_PP_SMALL
#define SC3_PP_SMALL_M 8u /* tokens of a small batch */
#define SC3_PPH_KEEP_B 0x29B80u /* what sc3_pp_hc_few.inc keeps for a site */
/* The first units of the first matrix may be in VTCM already when a mix with keep begins (carried, at most SC3_PPH_CARRY_U), one after another as in memory: where the second matrix goes later. The step
 * before has loaded them (sc3_moe_few.h) */
#define SC3_PPH_CARRY_AT 0x280000u
#define SC3_PPH_CARRY_U  48u
#define SC3_PPH_CARRY_B  (SC3_PPH_CARRY_U * 41472u)
int sc3_pph_keep(struct sc3_pph *o, uint8_t *dst); /* fills them in with vtcm, down, up, up_mode, groups and gamma set: 0, or -77 (these mixes go the ordinary way). By one thread with HVX; overwrites VTCM */
#endif
/* Times with SC3_PP_PROF, all mixes of a request summed, ticks of 19.2 MHz: 0 the mixes, 1 how many, 2 writing the cache back before them. By phase (DOWN_W to UP) the seven vector threads'
 * work from 3, their waiting from 7, HMX's work from 11 and waiting from 15. Inside the vector threads' work: 19 and 20 waiting for residuals to load in DOWN and UP, 21 for a buffer to
 * be stored, 22 for the last ones, 23 fill_pair, 24 queueing stores, 25 emit_pair, 26 queueing loads. 27 tokens, 28 pairs whose y came by DMA.
 * Mixes that go the way of sc3_pp_hc_few.inc have only the first phase: 19 waiting for transfers there, 20 SiLU, 21 turning weights, the others as above */
enum { SC3_PPH_D_ALL, SC3_PPH_D_COUNT, SC3_PPH_D_FLUSH, SC3_PPH_D_WORK, SC3_PPH_D_WAIT = 7, SC3_PPH_D_HMX = 11, SC3_PPH_D_LOAD = 19, SC3_PPH_D_FREE = 21, SC3_PPH_D_LAST, SC3_PPH_D_FILL, SC3_PPH_D_STORE, SC3_PPH_D_EMIT, SC3_PPH_D_QUEUE, SC3_PPH_D_M, SC3_PPH_D_PLACED, SC3_PPH_D_N };
#ifdef SC3_PP_PROF
static inline uint64_t sc3_pph_now(void) { uint64_t t; asm volatile("%0 = c31:30" : "=r"(t)); return t; }
#define SC3_PPH_PART(o, tid, k, ...) do { const uint64_t a_ = sc3_pph_now(); __VA_ARGS__; if ((o)->pf) (o)->pf[tid][k] += sc3_pph_now() - a_; } while (0)
#else
#define SC3_PPH_PART(o, tid, k, ...) do { __VA_ARGS__; } while (0)
#endif
int sc3_pph_reset(struct sc3_pph *o); /* before the threads start: 0, or -77 */
int sc3_pph_poll(struct sc3_pph *o, dma_ring *r, uint32_t tid); /* one step: 0 waiting, 1 advanced, 2 finished, negative: the first error of any thread (its ring may still hold transfers) */
uint32_t sc3_pph_kind(const struct sc3_pph *o, uint32_t tid); /* the phase the thread is in; SC3_PPH_N at the end */
void sc3_pph_fail(struct sc3_pph *o, int rc);
#endif
