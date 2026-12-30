#ifndef SC3_PP_EXPS_H
#define SC3_PP_EXPS_H
/* All experts of a layer for a batch of prompt tokens in one stream, for any number and size of them (SC3_STEPS, sc3_steps_exp.inc): sum[t] += wgt * down(act(gate x[t]) * up x[t]), or without a gate down(act(up x[t])).
 * The same numbers as sc3_pp_mat.h and sc3_pp_elem.h give expert by expert, to the last bit, but nobody waits between experts: while one is multiplied the next are loaded and unpacked, and what
 * stands between the matrices stays in VTCM. In integers only (sc3_pp_int.h); for other formats sc3_pps_plan says no.
 *
 * A pass is an expert with up to P of its tokens. Its weights are nc chunks: ng of the gate, nu of up, nd of down; chunk c of all belongs to pass c / nc. Thread 7 multiplies them in that order.
 * Threads 0 to 6 all go through the same list, each with its share of every task:
 *   ACT p   the inputs in 16 bits              before the first chunk of p; the matrix unit has done gate and up of p - 2, whose place this is: this thread has done HID p - 2
 *   DEC c   chunk c to bytes                   chunk c - NF is multiplied
 *   HID p   act(gate) up, to 16 bits, in place as late as the NF places allow: before chunk (end of p's gate and up) + NF, and before ACT p + 2
 *   OUT p   the results times wgt to the sums  before chunk (end of p) + NF, and before HID p + 1
 * Experts that are not all in memory: fetch says where pass p lies, spent that it has been read. They are called for one pass after the other, by any vector thread, but never by two at once; while an
 * expert is on its way from the file, those that are here go on. An expert of several passes is asked for several times and spent after its last one.
 * So OUT p is over in every thread before down of p + 1 begins: one place for results is enough, and a token's sum is never touched by two threads at once.
 * With turns the matrix unit does not wait for HID: gate and up of p + 1 come before down of p, so the order is up 0, up 1, down 0, up 2, down 1, ... Then HID and OUT are done as soon as the unit has what they
 * need, there are two places for gate and hidden values, and down of p begins when every thread has done HID p and OUT p - 1. */
#include <stdatomic.h>
#include <stdint.h>
#ifndef SC3_PPS_CTL
#include "sc3_quasar_kern.h"
#endif
#include "sc3_pp_vec.h"
#define SC3_PPS_NF     8u        /* unpacked chunks */
#define SC3_PPS_F16_B  0x40000u  /* 256 tiles of bytes */
#define SC3_PPS_NRAW   4u        /* stored chunks */
#define SC3_PPS_RAW_B  278528u   /* 256 tiles of Q8_0 */
#define SC3_PPS_NT     16u       /* strips a chunk at most */
#define SC3_PPS_AHEAD  8u        /* passes fetched and not spent */
#define SC3_PPS_KEEP   3u        /* passes whose scales and tokens' factors stay */
#ifndef SC3_PPS_MAX_P            /* tests take fewer, for more passes an expert */
#define SC3_PPS_MAX_P  512u
#endif
#define SC3_PPS_TAB    (SC3_PPS_NF * SC3_PPS_F16_B + SC3_PPS_NRAW * SC3_PPS_RAW_B) /* sc3_pp_gate.h; then banks, scales, the threads' rows, inputs, gate, hidden, results */
struct sc3_pps_pass { uint64_t w[3]; uint32_t first, n, e, none; }; /* addresses of gate, up, down; its tokens in list; the expert, for fetch and spent */
struct sc3_pps {
    /* set by the caller; pointers 128-aligned */
    uint8_t *vtcm;
    uint32_t W, F, own, act, mode[3], turns; /* width in and out; hidden values, and how many of them are not padding (a multiple of 64); SC3_PPC_* activation; formats of gate, up, down; the next pass between the two halves of one */
    const __fp16 *x; float *sum;         /* [tokens][W] */
    const uint32_t *list; const float *wgt; /* the tokens of every pass and what the expert counts there; in a pass each token once */
    struct sc3_pps_pass *pass; uint32_t np;
    int (*fetch)(void *who, uint32_t p, uint64_t w[3]); /* NULL: the passes have their addresses. 0, 1: not yet, or an error */ void (*spent)(void *who, uint32_t p); void *who;
    /* by sc3_pps_plan */
    uint32_t P, ng, nu, nd, nc, nt[2], tb[3], ord[2]; /* tokens a pass; chunks; strips a chunk of gate and up, of down; bytes a tile; order of the inputs */
    uint32_t at_bank, at_scale, at_rows, at_act, act_b, at_gate, at_hid, hid_b, at_out;
    /* state */
    atomic_int err; uint32_t gone; atomic_uint busy; /* gone: passes spent, by whoever is busy with fetch and spent */
    struct { _Alignas(128) atomic_uint v; } hmx, here, raw[SC3_PPS_NRAW];
    struct { _Alignas(128) atomic_uint act, dec, hid, out; } prog[SC3_PP_VEC_MOST]; /* tasks of each kind a thread has done */
    struct { _Alignas(128) uint32_t c, act, hid, out, sub, pushed, popped, wq[SC3_PPS_NRAW]; } th[SC3_PP_VEC_MOST + 1u];
    uint16_t kx[SC3_PPS_KEEP][SC3_PPS_MAX_P + 2u], kh[SC3_PPS_KEEP][SC3_PPS_MAX_P + 2u]; /* the tokens' factors, of inputs and hidden values */
};
int sc3_pps_plan(struct sc3_pps *o, uint32_t vtcm_size); /* from W, F, own, act, mode, turns: 0, or -77: not this way */
int sc3_pps_reset(struct sc3_pps *o);                    /* then, with everything set, before the threads start, by one with HVX: 0 or -77 */
#ifndef SC3_PPS_CTL
int sc3_pps_poll(struct sc3_pps *o, dma_ring *r, uint32_t tid); /* as sc3_ppx_poll: 0 waiting, 1 advanced, 2 finished, negative: an error */
#endif
void sc3_pps_fail(struct sc3_pps *o, int rc);
enum { SC3_PPS_ACT, SC3_PPS_DEC, SC3_PPS_HID, SC3_PPS_OUT, SC3_PPS_HMX, SC3_PPS_WAIT, SC3_PPS_KINDS, SC3_PPS_END = SC3_PPS_KINDS };
uint32_t sc3_pps_kind(const struct sc3_pps *o, uint32_t tid); /* what the thread's next step does, for timing */
#endif
