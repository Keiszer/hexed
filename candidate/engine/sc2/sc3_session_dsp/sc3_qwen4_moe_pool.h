/* Threaded Qwen4 MoE FFN block (SC3_QWEN4_MOE_POOL, default OFF).
 * Same arithmetic, in the same per-element order, as the scalar-dispatch
 * sc3_moe_block; only the work split, the DMA schedule and the number of
 * act-preps/cache cleans differ. Shapes are fixed because session init
 * already refuses anything else (nth 8, d 2048, ffn 512, top-8 of 256). */
#ifndef SC3_QWEN4_MOE_POOL_H
#define SC3_QWEN4_MOE_POOL_H
#include <stdatomic.h>
#include <stdint.h>
#include "gemv_kernels.h"
#ifdef SC3_QWEN4_QUASAR
#include "sc3_quasar_kern.h"
#endif

#define SC3_MOEP_NTH 8u
#define SC3_MOEP_TOPK 8u
#define SC3_MOEP_D 2048u
#define SC3_MOEP_FF 512u
/* VTCM map, relative to vtcm_base (nothing in it outlives the block). */
#define SC3_MOEP_W_STRIDE   0x40000u  /* per-thread weight slots */
#define SC3_MOEP_ACT_F32    0x200000u /* router splat act, 256 KiB */
#define SC3_MOEP_ACT_X      0x240000u /* int8 act of x, 64 KiB */
#define SC3_MOEP_ACT_H      0x250000u /* int8 act of hid, 9 x 16 KiB */
#define SC3_MOEP_GU         0x274000u /* gate|up per expert, 9 x 4 KiB */
#define SC3_MOEP_SCR        0x27D000u /* per-thread vtmp + kernel out, 8 x 2 KiB */
#define SC3_MOEP_VTCM_BYTES 0x281000u

#ifdef SC3_QWEN4_QUASAR
/* Map for layers in the loader's formats (the router phase keeps the map above). */
#ifdef SC3_ALL_FORMATS
#define SC3_MOEQ_SLOT       0x20000u  /* 4 per thread, SC3_MOEQ_SLOT_T apart; the widest expert strip is F16 */
#define SC3_MOEQ_SLOT_T     0x80000u
#define SC3_MOEQ_ACT_X      0x400000u
#define SC3_MOEQ_ACT_X_T    0x20400u
#define SC3_MOEQ_ACT_H      0x481000u
#define SC3_MOEQ_ACT_H_T    0x8100u
#define SC3_MOEQ_GU         0x4C9900u
#define SC3_MOEQ_VTCM_BYTES 0x4D2900u
#else
#define SC3_MOEQ_SLOT_T     SC3_QK_SLOT_T
#define SC3_MOEQ_SLOT       0x14000u  /* 4 per thread, SC3_QK_SLOT_T apart */
#define SC3_MOEQ_ACT_X      0x340000u /* staged x for gate, up, shared gate, shared up */
#define SC3_MOEQ_ACT_X_T    0x12400u /* 8 blocks x SC3_QK_AV_MAX vectors */
#define SC3_MOEQ_ACT_H      0x389000u /* staged hid, one per expert and the shared one */
#define SC3_MOEQ_ACT_H_T    0x4900u  /* 2 blocks */
#define SC3_MOEQ_GU         0x3B2100u
#define SC3_MOEQ_VTCM_BYTES 0x3BB100u
#endif
_Static_assert(8u * SC3_QK_AV_MAX * 128u <= SC3_MOEQ_ACT_X_T && 2u * SC3_QK_AV_MAX * 128u <= SC3_MOEQ_ACT_H_T, "staged input overlaps its neighbour");
_Static_assert(4u * SC3_MOEQ_SLOT <= SC3_MOEQ_SLOT_T && SC3_QK_NT * SC3_MOEQ_SLOT_T <= SC3_MOEQ_ACT_X && SC3_MOEQ_ACT_X + 4u * SC3_MOEQ_ACT_X_T <= SC3_MOEQ_ACT_H &&
               SC3_MOEQ_ACT_H + 9u * SC3_MOEQ_ACT_H_T <= SC3_MOEQ_GU && SC3_MOEQ_GU + 9u * 4096u <= SC3_MOEQ_VTCM_BYTES, "MoE map overlaps");
/* index into sc3_moep_job.mode */
enum { SC3_MOEQ_ROUTER = 0, SC3_MOEQ_GATE, SC3_MOEQ_UP, SC3_MOEQ_DOWN, SC3_MOEQ_SH_GATE, SC3_MOEQ_SH_UP, SC3_MOEQ_SH_DOWN };
#endif
enum { SC3_MOEP_ROUTER = 0, SC3_MOEP_SHARED_GU, SC3_MOEP_EXPERT_GU,
       SC3_MOEP_SWIGLU, SC3_MOEP_DOWN,
       SC3_MOEP_ALL }; /* sc3_qwen4_moe_opt.h */

struct sc3_moep_job {
    uint32_t phase;
    atomic_uint next;            /* task claim for SHARED_GU and SWIGLU */
    uint8_t *vtcm;
    uint64_t router, sh_gate, sh_up, sh_down; /* weight VAs (64-bit in ext) */
    uint64_t gate[SC3_MOEP_TOPK], up[SC3_MOEP_TOPK], down[SC3_MOEP_TOPK];
    float wgt[SC3_MOEP_TOPK];
    const float *x, *gate_vec;   /* 128-aligned x */
    float *logits, *gate_out, *up_out, *hid_out, *down_out, *moe_out;
    float asc_x, asc_h[SC3_MOEP_TOPK + 1u];
    float dot, g;
#ifdef SC3_QWEN4_QUASAR
    uint32_t q;                  /* 1: weights in the loader's formats, one mode per role */
    uint32_t mode[7];
#endif
#ifdef SC3_QWEN4_AHEAD
    const uint8_t *router_at;    /* the router's strips are already queued, router_t bytes apart by thread; or NULL */
    uint32_t router_t;
#endif
#ifdef SC3_QWEN4_MOE_STREAM
    struct sc3_moep_slots { uint32_t slot, depth, at, sh, on; } lay; /* a thread's slots, by sc3_moeo_reset: bytes between two shares, how many, where the shared ones begin, bytes between those two; 1: this layer goes by whole shares */
#endif
};
/* Prepare both act images of x. Caller holds HVX. 0 or negative. */
int sc3_moep_begin(struct sc3_moep_job *j);
/* One thread's share of j->phase. Caller holds HVX. 0 or negative. */
int sc3_moep_worker(struct sc3_moep_job *j, dma_ring *r, uint32_t tid);
#endif
