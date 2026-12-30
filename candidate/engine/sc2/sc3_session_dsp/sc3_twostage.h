#ifndef SC3_TWOSTAGE_H
#define SC3_TWOSTAGE_H
/* The output layer in two stages (SC3_TWO_STAGE, default OFF): rough scores of all tokens from a small matrix, exact ones, with the target's own output matrix, for the K best of them and the
 * 31 tokens beside each in its strip. Sampling needs the best few; the rest of the matrix, 248,320 x 2,048 weights with QUASAR, is not read. For any model whose width is a multiple of 256.
 * Studies: sim-test/head2 (tv.py, bits.py; anyrow.py for other models and files made without texts).
 *
 * The small matrix: score of token i = s_i . w_i (P x), P K inputs -> cols directions, sorted by how much they matter; the first n8 have weights of 8 bits, n4 of 4 and n2 of 2, each kind
 * with a scale a token. Vector threads only, no matrix unit.
 *
 * Phases, all threads in each, a meeting point behind: P x; inputs of the big matrix and whole numbers of P x, a row a thread; rough scores, every thread keeps the best of its own; the K best
 * of a row, a row a thread; which strips; exact scores.
 *
 * A guard: if the exact score at place `top` (20, as long as nobody asks for more) is not `far` error sizes above the best rough score that was left out (the error as seen with the K), or a score is not a number, the row is not certain
 * and the caller takes the whole matrix. With `span` instead of a place (min-p without top-k) the best exact score minus span has to lie that far above it: then no token within span of the best has been left out. */
#include <stdatomic.h>
#include <stdint.h>
#include "sc3_quasar_kern.h"
#include "sc3_twostage_file.h"
#define SC3_TS_NT   8u    /* threads at most */
#define SC3_TS_CAP  (2u * SC3_TS_K)
#define SC3_TS_COLS SC3_TS_WIDE
#define SC3_TS_BUF  66048u /* a buffer: one strip of P, or some of A, or one of the big matrix; larger for wide models (step) */
#define SC3_TS_STEP 81920u /* from one buffer to the next: each begins at 16 KB. Slots between such places cost another step of the engine 30 % (NPU, small models, 2026-12-27) */
#define SC3_TS_NBUF 8u
#define SC3_TS_ACT  131072u /* a row's input for the big matrix; larger for wide models (act) */
#define SC3_TS_VTCM (SC3_TS_ROWS * SC3_TS_ACT + SC3_TS_NT * SC3_TS_NBUF * SC3_TS_STEP)
struct sc3_ts_row { int32_t p_hi[SC3_TS_WIDE / 4u], p_lo[SC3_TS_WIDE / 4u], h8[SC3_TS_EIGHT / 4u], l8[SC3_TS_EIGHT / 4u], w4[SC3_TS_COLS / 4u], w2[SC3_TS_COLS / 4u]; float pu, u8, u4, u2, po, o8, o4, o2; float y[SC3_TS_COLS] __attribute__((aligned(128))); }; /* l8 right behind h8: strip_r reads both by one pointer */
_Static_assert(__builtin_offsetof(struct sc3_ts_row, l8) - __builtin_offsetof(struct sc3_ts_row, h8) == SC3_TS_EIGHT, "");
struct sc3_ts_list { float v[SC3_TS_CAP]; uint32_t id[SC3_TS_CAP], n; float thr, out; }; /* out: the best that was thrown away */
struct sc3_ts {
    /* set by the caller */
    uint8_t *vtcm; uint32_t vtcm_size, nt, M, K, top; float far, span; /* K: candidates, a multiple of 32, 32 to 512; top: the guard's place, below K, 0 = 20; far: 0 = only scores that are no numbers are uncertain; span: 0 = the place counts */
    const struct sc3_ts_file *f; uint64_t w, head; uint32_t head_mode; /* the header in ordinary memory; the file and the big matrix for DMA */
    const float *x[SC3_TS_ROWS];  /* [f->K], 128-aligned */
    struct sc3_ts_out *out;       /* [M], 128-aligned */
    /* own */
    float credit; uint32_t rest, pause, keep; /* sc3_ts_may, sc3_ts_learn */
    uint32_t per, np, na, bytes, act, step, nbuf; /* strips of A a buffer; pieces of P and A; bytes of a strip of the big matrix; from one row's input to the next, from one buffer to the next, buffers a thread */
    _Alignas(128) atomic_uint next, _p1[31], met, _p2[31], turn, _p3[31]; atomic_int err;
    struct sc3_ts_row row[SC3_TS_ROWS]; struct sc3_ts_list list[SC3_TS_NT][SC3_TS_ROWS];
    uint32_t nitem; struct { uint16_t strip, rows; uint16_t slot[SC3_TS_ROWS]; } item[SC3_TS_ROWS * SC3_TS_K]; float cand[SC3_TS_ROWS][SC3_TS_K]; uint32_t cid[SC3_TS_ROWS][SC3_TS_K]; float av[SC3_TS_ROWS][SC3_TS_NT * SC3_TS_K]; uint32_t ai[SC3_TS_ROWS][SC3_TS_NT * SC3_TS_K]; uint16_t *at; /* [vocab / 32] scratch */
    float xs[SC3_TS_ROWS][2048] __attribute__((aligned(128))); /* room for the inputs of a draft's check (sc3_pp_head.inc: 2,048 wide) */
    uint32_t us[SC3_TS_NT][6]; /* ticks by phase, for the bench */
};
/* Rows that are not certain cost the short way and the whole matrix. Where that happens too often to be worth it, the short way rests: 64 rows, then 128, then 256 at a time; a try or two in between show whether it pays again.
 * credit counts whole matrices saved, from 4 down to 0: a certain row adds what it did not read, another one takes away what it read for nothing. keep: never rest (tests) */
#define SC3_TS_CREDIT 4.f
static inline void sc3_ts_fresh(struct sc3_ts *o, uint32_t keep) { o->credit = SC3_TS_CREDIT; o->rest = o->pause = 0u; o->keep = keep; }
static inline int sc3_ts_may(struct sc3_ts *o, uint32_t M) { if (!o->rest) return 1; o->rest -= o->rest < M ? o->rest : M; return 0; }
static inline void sc3_ts_learn(struct sc3_ts *o, uint32_t M, int sure) { /* behind sc3_ts_reset */
    if (o->keep) return; const uint32_t all = o->f->vocab / 32u, n = M * o->K < all ? M * o->K : all; float cost = (float)o->f->bytes / ((float)all * (float)o->bytes) + (float)n / (float)all; if (cost > .9f) cost = .9f;
    o->credit += sure ? 1.f - cost : -cost; if (o->credit >= SC3_TS_CREDIT) { o->credit = SC3_TS_CREDIT; o->pause = 0u; }
    if (o->credit <= 0.f) { o->pause = !o->pause ? 64u : o->pause < 256u ? 2u * o->pause : 256u; o->rest = o->pause; o->credit = 1.5f * cost; } }
int sc3_ts_file_ok(const struct sc3_ts_file *f, uint64_t bytes);
int sc3_ts_reset(struct sc3_ts *o); /* before the threads start; 0, or -77: cannot run this way */
int sc3_ts_run(struct sc3_ts *o, dma_ring *r, uint32_t tid); /* every thread, its queue empty: 0, or the first error of any (then a queue may still hold transfers) */
#endif
