#ifndef SC3_QUASAR_KERN_H
#define SC3_QUASAR_KERN_H
/* Weight kernels for mixed-format Qwen4 models (SC3_QWEN4_QUASAR, default OFF).
 *
 *   646 IQ4_XS  649 IQ3_S  740 Q3_K  748 IQ3_XXS  752 Q5_K  753 Q8_0  756 Q6_K
 *   733 Q4_K  745 IQ2_S
 *   750 IQ3_XXS, 751 IQ3_S, 757 IQ2_S: smaller, slower layouts
 * 757: per tile, vector c = columns 16c..16c+15, byte h = columns 4h..4h+3 as the rank (0..40) of its four magnitudes among the
 * patterns with the same parity of middle values. Even bytes (c=0) or odd bytes (c=1) hold that parity in bit 6; the grid makes
 * the other label of each 8 weights share it. Bit 7 = sign of position 3, bit 6 of the short labels = sign of position 2; the
 * other signs are in five vectors after the 16 of a block, bit 5t + {2c+k for k=0,1; 4 for k=2}.
 *   701 BF16 and 702 F32: the shipped kernels, behind the same interface
 *
 * Stored layouts are the loader's (docs/kernel-pairs.tsv). A matrix is 8 row
 * shares of 32-row strips; a strip is K/32 tiles.
 *
 * Unlike the shipped integer kernels, inputs are scaled per 256 columns (per
 * 32 for Q8_0), as llama.cpp scales them, and the scale is applied inside the
 * kernel: outputs are true values and need no epilogue.
 *
 * sc3_quasar_kern.c is built with -fno-lto, like sc3_gdn_opt.c. */
#include <stdint.h>
#include "gemv_kernels.h"

/* A long hardware loop whose last packet begins on a 128-byte line can end wrongly on the X2 (docs/development.md: add_squares, 7 of 11 passes). Where a loop lies depends on all code before it,
 * unless its function begins on such a line: then the offsets are fixed. Checked for v81 with sim-test/loops.py; strips2_756 needs a packet more. Only in builds with one of the switches below. */
#if defined SC3_QK_SCALAR || defined SC3_QK_ACT_FAST || defined SC3_PP_BYTES_FAST || defined SC3_CALM_WAITS
#define SC3_LOOP_PLACE __attribute__((aligned(128)))
#define SC3_LOOP_NOP __asm__ __volatile__("{ nop }");
#else
#define SC3_LOOP_PLACE
#define SC3_LOOP_NOP
#endif
#ifndef SC3_V73_PAD /* v81: sc3_chip_old.h is not there */
#define SC3_V73_PAD(n)
#endif
#ifndef SC3_OLD_SHIFT /* before v81 some functions are longer (sc3_chip_old.h), and a long loop then ends on a 128-byte line: n * 32 bytes of nop in front (sim-test/loop-starts.py). Nothing on v81 */
#if defined SC3_ALIGN128 && __HVX_ARCH__ < 81
#define SC3_OLD_SHIFT(n) __asm__ __volatile__(".rept 8 * " #n "\n{ nop }\n.endr");
#else
#define SC3_OLD_SHIFT(n)
#endif
#endif
/* Faster ways of the kernels, each with a build switch. With SC3_QK_SWITCH both ways are in the library and a request says which run (sc3_qk_off: the parts that are OFF, constant within a
 * request), so that one load of the model measures them all: bits of QUASAR_FEW for batches (sc3_pp_small.h has the ones below), R of SC3_OP_QWEN4_CHAIN for single tokens and pairs. */
#define SC3_QK_P_SCALAR 2048u  /* SC3_QK_SCALAR */
#define SC3_QK_P_ACT    4096u  /* SC3_QK_ACT_FAST */
#define SC3_QK_P_BYTES  8192u  /* SC3_PP_BYTES_FAST */
#define SC3_QK_P_CALM   16384u /* SC3_CALM_WAITS */
#define SC3_QK_P_ALL    30720u
/* SC3_IQ3_SCALAR: kernels for 761 and 762 with inputs in scalar registers, up to three at a time (sc3_iq3_scalar.inc), and 740 for three and more inputs in one go, where they are the faster ones.
 * Only the experts' step of small batches uses them (sc3_moe_few.inc). 1 while a request runs that asked for it. */
#ifdef SC3_IQ3_SCALAR
extern uint32_t sc3_qk_iq3s;
#define SC3_IQ3S_ACT(K) ((K) / 256u * 2304u) /* bytes of an input as sc3_iq3s_act prepares it, the same for both formats; K 512 to 2,048 */
int sc3_iq3s_act(const float *x, uint8_t *act, uint32_t b0, uint32_t b1);
void sc3_iq3s_strips(uint32_t mode, const uint8_t *strip, const uint8_t *const *act, uint32_t K, uint32_t n, HVX_Vector *const *out, uint32_t users);
#define SC3_QK_IQ3S sc3_qk_iq3s
#else
#define SC3_QK_IQ3S 0u
#endif
#ifdef SC3_QK_SWITCH
extern uint32_t sc3_qk_off;
#define SC3_QK_ON(part) (!(sc3_qk_off & (part)))
#else
#define SC3_QK_ON(part) 1
#endif
#define SC3_QK_NT       SC3_POOL_THREADS /* gemv_kernels.h */
#ifdef SC3_ALL_FORMATS /* every fast and --compact pick of the table (sc3_fmt_kern.inc), any row count, wide matrices */
#define SC3_QK_AV_MAX   129u
#else
#define SC3_QK_AV_MAX   73u        /* input vectors per 256 columns */
#endif
#define SC3_QK_SLOT_T   0x60000u   /* weight slots per thread */
#define SC3_QK_ACT_OFF  0x300000u  /* staged input, 512 KiB */
#define SC3_QK_VTCM     0x380000u
#define SC3_QK_KMAX     4096u

#ifdef SC3_ALL_FORMATS
/* Memory map of one job: the fixed one above when the matrix fits it, else the same parts spread over 7 MiB. */
struct sc3_qk_map { uint32_t act_off, slot_t, need; }; /* need 0 = too wide for this format */
struct sc3_qk_map sc3_qk_map_of(uint32_t mode, uint32_t K);
#endif
#ifdef SC3_ALL_FORMATS
/* These two formats come with a factor per row, stored right after the strips: one float per row, rows rounded up to 32. */
#define SC3_QK_ROW_SCALED(m) ((m) == 685u || (m) == 719u)
#endif
/* Bytes of one 32x32 tile, or 0 if the mode is not handled here. */
uint32_t sc3_qk_tile_bytes(uint32_t mode);
#ifdef SC3_ALL_FORMATS
/* The batched prompt path: weights as fp16 matrix tiles (sc3_fmt_tiles.inc). */
int  sc3_qk_tiles_ok(uint32_t mode, uint32_t K);
#ifdef SC3_PP_INT /* sc3_fmt_bytes.inc: strips [r0, r1) as signed bytes for HMX */
void sc3_qk_bytes(uint32_t mode, const uint8_t *strips, uint32_t K, uint32_t ord, uint32_t r0, uint32_t r1, void *out, float *scale, int32_t *sums);
int sc3_qk_bytes_ok(uint32_t mode, uint32_t K, uint32_t ord);
#ifdef SC3_STEPS /* the most inputs */
#define SC3_QK_BYTES_K 8192u
extern uint32_t sc3_qk_more; /* 1: Q4_0, Q4_K and more than 4,096 inputs in bytes, too. Set when a session opens, for models that are a list of steps; at first 0: then sc3_qk_bytes_ok answers as in a library without SC3_STEPS, so that other models keep their results to the last bit */
#else
#define SC3_QK_BYTES_K 4096u
#endif
#if defined SC3_PP_SMALL || defined SC3_PP_BYTES_FAST
void sc3_qk_bytes_few(uint32_t mode, const uint8_t *strips, uint32_t K, uint32_t ord, uint32_t r, void *out, float *scale, int32_t *sums); /* one strip, the same bytes in less time (sc3_fmt_bytes_few.inc) */
void sc3_qk_bytes_kept(uint32_t mode, const uint8_t *strips, uint32_t K, uint32_t ord, uint32_t r, void *out, float *scale, int32_t *sums, void *top, uint32_t have); /* 752: with the strip's largest weights kept */
#endif
#ifdef SC3_PP_BYTES_FAST /* prompt batches take that way, too */
#define SC3_QK_BYTES_ONE(mode, strips, K, ord, r, out, scale, sums) (SC3_QK_ON(SC3_QK_P_BYTES) ? sc3_qk_bytes_few(mode, strips, K, ord, r, out, scale, sums) : sc3_qk_bytes(mode, strips, K, ord, r, (r) + 1u, out, scale, sums))
#else
#define SC3_QK_BYTES_ONE(mode, strips, K, ord, r, out, scale, sums) sc3_qk_bytes(mode, strips, K, ord, r, (r) + 1u, out, scale, sums)
#endif
#endif
void sc3_qk_tiles_f16(uint32_t mode, const uint8_t *strips, uint32_t K, const float *mul, uint32_t q0, uint32_t q1, void *dst);
#endif
/* Bytes of the staged input for K columns. */
uint32_t sc3_qk_act_bytes(uint32_t mode, uint32_t K);
/* Stage 256-column blocks [b0, b1) of x. 0, or -55 for Inf/NaN. */
int sc3_qk_act(uint32_t mode, const float *x, uint8_t *act, uint32_t b0, uint32_t b1);
/* n consecutive strips -> n vectors of 32 row results. Integer modes only. */
void sc3_qk_strips(uint32_t mode, const uint8_t *strip, const uint8_t *act, uint32_t K, uint32_t n, HVX_Vector *out);

#if defined SC3_QK_SCALAR && defined SC3_ALL_FORMATS
/* sc3_qk_strips for any number of staged inputs (sc3_qk_scalar.inc). sc3_qk_many: how many inputs one pass over the weights serves at most, 0 = not this mode */
uint32_t sc3_qk_many(uint32_t mode);
void sc3_qk_strips_many(uint32_t mode, const uint8_t *strip, const uint8_t *const *act, uint32_t K, uint32_t n, HVX_Vector *const *out, uint32_t users);
#endif

/* Synchronous row range: nstrips strips from src, `per` strips per transfer,
 * `pushed` transfers already queued in slots 0.. by the caller. 0 or -41. */
int sc3_qk_rows(dma_ring *r, uint8_t *slots, uint32_t slot_bytes, uint32_t depth, uint32_t pushed,
                uint32_t mode, uint32_t K, uint64_t src, uint32_t nstrips, uint32_t per,
                const uint8_t *act, HVX_Vector *out);

/* One matrix on all 8 threads. Every thread runs start; once all have
 * returned 0 every thread runs finish. If any start failed, every thread
 * whose own start returned 0 runs cancel instead. */
struct sc3_qk_top { float v; uint32_t row; }; /* the lowest row on a tie */
struct sc3_qk_job {
    uint8_t *vtcm;
    uint64_t w;         /* weight VA, DMA source */
    const float *x;     /* [K], 128-byte aligned */
    float *out;         /* [R], 128-byte aligned, written through the cache */
    uint32_t mode, R, K;
    uint32_t reuse;     /* the staged input of the previous job is this one's */
    uint32_t cut;       /* sc3_qk_run_init: strips by sc3_qk_by_work instead of eight equal parts */
#ifdef SC3_ALL_FORMATS
    const float *mul;   /* NULL, or [R] rounded up to 32: a factor per row, applied before add */
    const float *add;   /* NULL, or [R] added to the result; out then holds R rounded up to 32 */
#endif
    struct sc3_qk_top *top; /* NULL, or [SC3_QK_NT]: finish also reports each share's highest row */
};
int  sc3_qk_start(const struct sc3_qk_job *j, dma_ring *r, uint32_t tid);   /* 0, -41, -55 */
int  sc3_qk_finish(const struct sc3_qk_job *j, dma_ring *r, uint32_t tid);  /* 0, -40, -41 */
void sc3_qk_cancel(const struct sc3_qk_job *j, dma_ring *r);
#ifdef SC3_QWEN4_GDN_EARLY /* needs SC3_ALL_FORMATS. Transfers of a neighbouring step in the same queue; formats of sc3_qk_strips only */
/* n blocks of rows x row_bytes, back to back on both sides */
struct sc3_qk_next { uint8_t *dst; uint64_t src; uint32_t n, row_bytes, rows; };
int  sc3_qk_next_push(const struct sc3_qk_next *x, dma_ring *r);            /* 0, -41 (nothing of x left queued) */
/* sc3_qk_finish that queues nx as soon as its last weights are queued; on success nx is still in the queue. */
int  sc3_qk_finish_next(const struct sc3_qk_job *j, dma_ring *r, uint32_t tid, const struct sc3_qk_next *nx);
/* A matrix whose first strips are queued before its input exists, in slots of its own. */
struct sc3_qk_ahead { uint32_t slot_t, act_off; };                          /* slots per thread, staged input */
uint32_t sc3_qk_ahead_depth(const struct sc3_qk_job *j, const struct sc3_qk_ahead *a); /* strips that fit, 0 = format not handled */
int  sc3_qk_ahead_push(const struct sc3_qk_job *j, const struct sc3_qk_ahead *a, dma_ring *r, uint32_t tid);
int  sc3_qk_ahead_stage(const struct sc3_qk_job *j, const struct sc3_qk_ahead *a, uint32_t tid);      /* 0, -55 */
/* mid: transfers the caller queued after sc3_qk_ahead_push; they are complete when this returns 0. */
int  sc3_qk_ahead_finish(const struct sc3_qk_job *j, const struct sc3_qk_ahead *a, dma_ring *r, uint32_t tid, uint32_t mid);
#endif
#ifdef SC3_QK_RUN /* SC3_QWEN4_GDN_LATE_Z, SC3_QWEN4_FA_EARLY */
/* One thread's queue: every transfer pushed adds 1 to in, every one taken out adds 1 to out. */
struct sc3_qk_fifo { dma_ring *r; uint32_t in, out; };
int sc3_qk_fifo_to(struct sc3_qk_fifo *f, uint32_t seq);                    /* take out until transfer seq is complete: 0, -41 */
/* One thread's strips of a matrix. Strip i goes to slot i % (na + nb): na slots at a, nb at b. Modes of sc3_qk_strips, and 701. */
struct sc3_qk_run { uint64_t src; uint8_t *a, *b; const uint8_t *act; float *out; uint32_t mode, K, bytes, step, na, nb, n, cap, pushed, done, at[8]; };
uint32_t sc3_qk_run_slots(uint32_t mode, uint32_t K, uint32_t bytes);       /* slots in so many bytes, 0 = format not handled */
/* share tid of 8, nothing queued yet. b may be NULL; cap (settable later) is how many strips may be queued in all. */
/* Eight equal shares on five or six threads: some threads carry two, and all wait for those (SC3_TWINS). For jobs with cut a share that has its thread to itself gets twice the strips of one that has not.
 * thread: which thread carries each share; NULL: equal shares. Only while nobody works */
void sc3_qk_by_work(const uint8_t *thread);
void sc3_qk_run_init(struct sc3_qk_run *q, const struct sc3_qk_job *j, uint32_t tid, uint8_t *a, uint32_t a_bytes, uint8_t *b, uint32_t b_bytes, const uint8_t *act);
void sc3_qk_run_part(struct sc3_qk_run *q, const struct sc3_qk_job *j, uint32_t first, uint32_t n); /* right after init: these n strips instead of the share's */
int sc3_qk_run_push(struct sc3_qk_run *q, struct sc3_qk_fifo *f);           /* all that fit: 0, -41 */
int sc3_qk_run_take(struct sc3_qk_run *q, struct sc3_qk_fifo *f);           /* wait for and multiply the next strip: 0, -41 */
#endif
#ifdef SC3_TWO_TOK /* sc3_two_tok.inc; needs SC3_ALL_FORMATS */
struct sc3_qk_job2 { struct sc3_qk_job j; const float *x2; float *out2; struct sc3_qk_top *top2; }; /* j.top and top2: both NULL or both [SC3_QK_NT] */
int sc3_qk_two_ok(uint32_t mode);
/* sc3_qk_strips for two staged inputs, for the modes of sc3_qk_two_ok */
void sc3_qk_strips2(uint32_t mode, const uint8_t *strip, const uint8_t *const act[2], uint32_t K, uint32_t n, HVX_Vector *const out[2]);
#ifdef SC3_QK_SWITCH
/* Where the machine code lies that runs for a format, and its lines of 128 bytes, for l2fetch; 0: not known. what: 0 sc3_qk_act, 1 sc3_qk_strips, 2 sc3_qk_strips2. Only a hint: a wrong place costs time, never a result.
 * sim-test/checkgap/code.py compares the lengths with a finished library. */
uint32_t sc3_qk_code(uint32_t mode, uint32_t what, const void **at);
#endif
struct sc3_qk_map sc3_qk_map2_of(uint32_t mode, uint32_t K);
int sc3_qk_start2(const struct sc3_qk_job2 *q, dma_ring *r, uint32_t tid);
int sc3_qk_finish2(const struct sc3_qk_job2 *q, dma_ring *r, uint32_t tid);
void sc3_qk_cancel2(const struct sc3_qk_job2 *q, dma_ring *r);
#endif
#endif
