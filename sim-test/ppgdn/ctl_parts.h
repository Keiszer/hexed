/* The parts of a GDN layer without data, for ctl.c: each takes a random number of steps on every thread and checks that it is its turn. */
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sched.h>
#define SC3_PPG_PART(pf, tid, k, ...) do { __VA_ARGS__; } while (0) /* as sc3_pp_gdn.h without SC3_PP_PROF */
#ifndef SC3_PPG_SMALL
#define SC3_PPG_SMALL(M) 0u /* likewise, without SC3_PP_SMALL */
#endif
#ifndef ENGINE
typedef struct { int in, out; } dma_ring;
#endif
static _Atomic int bad, turn[8], run_now = -1; static int FAILS = -1, REFUSES = -1; static __thread uint32_t rs;
static uint32_t rnd(void) { return (rs = rs * 1103515245u + 12345u) >> 16; }
#define BAD(...) do { if (!atomic_fetch_add(&bad, 1)) { printf("FAIL " __VA_ARGS__); printf("\n"); fflush(stdout); } } while (0)
struct part { int id; _Atomic uint32_t left[8]; };
#define SC3_PPX_VTCM 0x750100u
#define SC3_PPG_NEAR_B 12288u
struct sc3_ppx { struct part p; uint32_t rest[4]; /* what a matrix leaves where the state step has own, every, n_past and hold: both lie in one union, which nobody clears */ void (*out)(const struct sc3_ppx *, uint32_t, uint32_t); uint32_t nout, nt, np, nc, dma, ys2, one; const uint8_t *w2; uint8_t *out2; __fp16 *y2; const void *arg; uint8_t *vtcm; uint32_t M, K, R, mode, check, xs, ys; uint64_t w; const __fp16 *x; __fp16 *y; }; struct sc3_ppg { struct part p; uint32_t own, every, n_past, hold; uint8_t *vtcm; uint32_t M, heads; float *state; const __fp16 *q, *k, *v, *z; uint32_t qs, os; const float *beta, *d, *norm; float eps; __fp16 *out;  uint8_t *near; };
static _Atomic int inside, dry = 1;
static int begin(struct part *p, int id) { if (atomic_load(&inside)) BAD("part %d prepared while part %d runs", id, atomic_load(&run_now)); p->id = id; for (int t = 0; t < 8; t++) atomic_store(p->left + t, 1u + rnd() % 40u); if (!dry) atomic_store(&run_now, id); return id == REFUSES ? -77 : 0; }
static int step(struct part *p, uint32_t tid) { atomic_fetch_add(&inside, 1); int rc = 1; if (((p->id == 1 && ((const struct sc3_ppx *)p)->nt == 4u) != (((const struct sc3_ppx *)p)->out != NULL)) && p->id != 4) BAD("part %d: the convolution hook is wrong", p->id); if (p->id != 4) { const struct sc3_ppx *m = (const struct sc3_ppx *)p; if (!m->dma) BAD("part %d: its inputs do not come by DMA", p->id); if ((p->id == 1) != (m->w2 != NULL && m->out2 != NULL && m->y2 != NULL && m->ys2 == 64u)) BAD("part %d: beta and alpha are wrong", p->id); } if (p->id != atomic_load(&run_now)) BAD("thread %u in part %d, not %d", tid, p->id, atomic_load(&run_now)); if (rnd() % 8 == 0) sched_yield(); if (p->id == FAILS && tid == 5 && atomic_load(p->left + tid) == 1) rc = -41; else if (rnd() % 3 == 0) rc = 0; else if (atomic_fetch_sub(p->left + tid, 1u) == 1u) { rc = 2; atomic_fetch_add(&turn[p->id], 1); } atomic_fetch_sub(&inside, 1); return rc; }
static int sc3_ppx_reset(struct sc3_ppx *o, uint32_t n) { const int id = o->R == 12288 ? 1 : 5; if (o->check != (id == 1) || o->K != (id == 5 ? 4096 : 2048)) BAD("matrix %d set up wrongly", id); memset(o->rest, 0xA5, sizeof o->rest); o->out = NULL; o->dma = 0; o->w2 = NULL; o->nt = o->M & 1u ? 4u : 2u; o->nc = o->R / 32u / o->nt; o->np = (o->M + 511u) / 512u; return begin(&o->p, id); }
static int sc3_ppx_poll(struct sc3_ppx *o, dma_ring *r, uint32_t tid) { const int rc = step(&o->p, tid); if (r && rc == 1 && tid < 7u) r->in++; if (r && rc == 2) r->out = r->in; return rc; } /* transfers of a matrix */ static int sc3_ppg_check(const struct sc3_ppg *o, uint32_t n) { return 0; } static int sc3_ppg_reset(struct sc3_ppg *o, uint32_t n) {
#ifdef SC3_STEPS_MULTI
    if (o->own | o->every | o->n_past | o->hold) BAD("the state step finds what the matrix before it left");
#endif
    return begin(&o->p, 4); } static _Atomic int flushed, before_, after_;
#ifdef ENGINE
static int no_unit(void);
#endif
static void sc3_ppl_flush(void) { /* the engine's before and after the layer, and the layer's own */
#ifdef ENGINE
    if (atomic_load(&turn[0]) == 0) { atomic_fetch_add(&before_, 1); return; } if (atomic_load(&turn[5]) == 8) { atomic_fetch_add(&after_, 1); return; } if ((FAILS >= 0 || no_unit()) && atomic_load(&turn[3]) != 7) return; /* a layer that failed before its own */ if (FAILS == 5 && atomic_load(&flushed)) return;
#endif
    if (atomic_load(&turn[3]) != 7 || atomic_load(&run_now) != 1) BAD("cache emptied at the wrong time"); atomic_fetch_add(&flushed, 1); }
static int sc3_ppg_poll(struct sc3_ppg *o, dma_ring *r, uint32_t tid) { if (atomic_load(&flushed) != 1) BAD("state step with %d cache flushes", atomic_load(&flushed)); return step(&o->p, tid); }
static void sc3_ppx_long(struct sc3_ppx *o) { if (!o->dma) BAD("long passes before the inputs come by DMA"); o->one = 1; o->np = (o->M + 1023u) / 1024u; }
struct sc3_ppl; static int own(int id, uint32_t tid) { atomic_fetch_add(&inside, 1); if (id == 3 && atomic_load(&turn[1]) != 8) BAD("convolution before the matrix is done"); for (volatile uint32_t i = 0; i < rnd() % 3000u; i++) ; atomic_fetch_add(&turn[id], 1); atomic_fetch_sub(&inside, 1); return id == FAILS && tid == 0 ? -56 : 0; }
static int sc3_ppl_tiles(const struct sc3_ppl *o, uint32_t tid) { return own(0, tid); } static void sc3_ppl_conv(const struct sc3_ppl *o, uint32_t tid); static void sc3_ppl_conv_end(const struct sc3_ppl *o, uint32_t tid); static void sc3_ppl_conv_out(const struct sc3_ppx *m, uint32_t c, uint32_t tid) {} static void sc3_ppl_coef(const struct sc3_ppl *o, uint32_t tid) {} static int sc3_ppl_poll(struct sc3_ppl *o, dma_ring *r, uint32_t tid);
