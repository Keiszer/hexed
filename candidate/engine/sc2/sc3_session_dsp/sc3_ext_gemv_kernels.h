/* Contains code adapted from ggml / ggml-hexagon (llama.cpp): MIT, Copyright (c) 2023-2026 The ggml authors, see THIRD_PARTY_NOTICES.md. */ #ifndef ENGINE_GEMV_KERNELS_H
#define ENGINE_GEMV_KERNELS_H
/* M4-1 factored tiled-GEMV kernel interface (engine/dsp).
   Provenance: verbatim factored copies from m2_impl.c
   (the shipped m2 harness source). The harness is left as it is
   ("kernels are factored copies, never edits in place"; it
   stays the regression reference). Bodies are byte-identical to the m2
   originals except: (a) `static` dropped on tiled_*_run and
   w2_actprep_mode732 definitions so the symbols are exported from this
   TU, (b) dma-ring helpers are `static inline` in this header
   (multi-TU safe when engine_impl.c includes it; arithmetic unchanged).
   See the gemv_kernels.c header comment for the exact source line map.
   DSP-only header (Hexagon intrinsics); not host-compilable. */
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include <qurt_timer.h>

/* Threads that compute, one per vector unit: v81 and v79 have eight; for v73 the build says four (SC3_HVX4). */
#ifndef SC3_POOL_THREADS
#define SC3_POOL_THREADS 8u
#endif
/* ===== ggml dma ring (same descriptors/submission as m1, trimmed) ===== */
typedef uint64_t dma_addr_t;
/* v81 takes 40-bit addresses. Before that the same fields are reserved and stay 0: an address above 4 GB is refused, as if the ring were full. Before v75
 * sizes and strides have 16 bits; one block goes as a 1D descriptor with 24. */
#if __HVX_ARCH__ < 81
#define GG_DMA_TOO_FAR(dst, src) ((((dst) | (src)) >> 32) != 0)
#endif
#if __HVX_ARCH__ < 75
typedef struct {
    void *next;
    uint32_t dst_stride_1d:24; uint32_t desc_size:2; uint32_t dst_comp:1; uint32_t src_comp:1; /* the first 24 bits: 1D: bytes; 2D: 0 */
    uint32_t dst_bypass:1; uint32_t src_bypass:1; uint32_t order:1; uint32_t done:1;
    uint32_t src; uint32_t dst;
    uint32_t desc_type:8; uint32_t reserved1:24;
    uint32_t row_size:16; uint32_t nrows:16; uint32_t src_stride:16; uint32_t dst_stride:16; uint32_t src_offset:16; uint32_t dst_offset:16;
} dma_descriptor_2d;
#else
typedef struct {
    void *next;
    uint32_t dst_stride:24; uint32_t desc_size:2; uint32_t dst_comp:1; uint32_t src_comp:1;
    uint32_t dst_bypass:1; uint32_t src_bypass:1; uint32_t order:1; uint32_t done:1;
    uint32_t src; uint32_t dst;
    uint32_t desc_type:8; uint32_t src_upper:8; uint32_t dst_upper:8; uint32_t allocation:2;
    uint32_t reserved0:2; uint32_t transform:4;
    uint32_t row_size:24; uint32_t nrows_lo:8; uint32_t nrows_hi:8;
    uint32_t src_stride:24; uint32_t offset:24; uint32_t reserved1:8;
} dma_descriptor_2d;
#endif
typedef struct { dma_addr_t dst; dma_addr_t src; } dma_data;
#include "sc3_twin.h"
typedef struct dma_ring_s dma_ring;
struct dma_ring_s {
    dma_descriptor_2d *desc; dma_descriptor_2d *tail; dma_data *data;
    uint32_t push_idx, pop_idx, capacity, idx_mask;
#ifdef SC3_TWINS
    dma_descriptor_2d **at; /* the last descriptor of the thread: its own tail, or that of the share beside it */
#endif
#if __HVX_ARCH__ < 75
    dma_descriptor_2d *side; /* GG_SIDE spare descriptors a slot (gg_pieces) */
#endif
#ifdef SC3_QK_PROF
    uint64_t pf_wait, pf_busy, pf_bytes; /* this thread: cycles waiting for transfers, cycles inside jobs, bytes queued */
    uint64_t pf_empty, pf_empty_at; /* cycles with nothing queued, seen when the next transfer is queued; since when */
#endif
};
#ifdef SC3_QK_PROF
static inline uint64_t sc3_pf_cycles(void) { uint64_t v; asm volatile("%0 = c15:14" : "=r"(v)); return v; }
#define SC3_PF_BYTES(r, n) do { (r)->pf_bytes += (uint64_t)(n); if ((r)->push_idx == (r)->pop_idx && (r)->pf_empty_at) (r)->pf_empty += sc3_pf_cycles() - (r)->pf_empty_at; } while (0)
#else
#define SC3_PF_BYTES(r, n) ((void)0)
#endif
static inline void gg_dmlink(void *cur, void *next) {
    asm volatile(" release(%0):at" : : "r"(next));
    asm volatile(" dmlink(%0, %1)" : : "r"(cur), "r"(next));
}
static inline unsigned int gg_dmpoll(void) { unsigned int r=0; asm volatile(" %0 = dmpoll" : "=r"(r) : : "memory"); return r; }
static inline uint32_t gg_pow2_ceil(uint32_t x) { if (x<=1) return 1; int p=2; x--; while (x>>=1) p<<=1; return p; }
static inline uintptr_t gg_align_up(uintptr_t a, size_t al) { return (a+al-1) & ~(uintptr_t)(al-1); }
static inline size_t gg_ring_sizeof(size_t capacity) {
    capacity = gg_pow2_ceil((uint32_t)capacity);
    size_t off_desc = gg_align_up(sizeof(dma_ring), 128);
    size_t off_data = gg_align_up(off_desc + capacity*sizeof(dma_descriptor_2d), 128);
#if __HVX_ARCH__ < 75
    return gg_align_up(off_data + capacity*sizeof(dma_data), 128) + capacity*15u*sizeof(dma_descriptor_2d); /* GG_SIDE */
#else
    return off_data + capacity*sizeof(dma_data);
#endif
}
static inline dma_ring *gg_ring_init(void *ptr, size_t capacity) {
    capacity = gg_pow2_ceil((uint32_t)capacity);
    size_t off_desc = gg_align_up(sizeof(dma_ring), 128);
    size_t off_data = gg_align_up(off_desc + capacity*sizeof(dma_descriptor_2d), 128);
    memset(ptr, 0, off_data + capacity*sizeof(dma_data));
    dma_ring *r = (dma_ring *)ptr;
    r->capacity = (uint32_t)capacity; r->idx_mask = (uint32_t)capacity-1;
    r->push_idx = 0; r->pop_idx = 0;
    r->desc = (dma_descriptor_2d *)((uintptr_t)ptr + off_desc);
    r->data = (dma_data *)((uintptr_t)ptr + off_data);
    r->tail = &r->desc[capacity-1];
#ifdef SC3_TWINS
    r->at = &r->tail;
#endif
#if __HVX_ARCH__ < 75
    r->side = (dma_descriptor_2d *)((uintptr_t)ptr + gg_align_up(off_data + capacity*sizeof(dma_data), 128));
#endif
    return r;
}
#if __HVX_ARCH__ < 75
/* Before v75 a 2D transfer whose row, strides or row count do not fit their 16 bits goes as up to GG_SIDE + 1 pieces: 2D blocks of at most 65,535 rows, or
 * single rows as 1D blocks. The pieces before the last come from the slot's own spare descriptors and are linked in front of the ring's slot, which holds the
 * last piece: the engine runs them in order, so the slot is done when all are, and pushing, popping and counting stay as they are (one slot a transfer). */
#define GG_SIDE 15u
static inline dma_descriptor_2d *gg_pieces(dma_ring *r, dma_descriptor_2d *slot, dma_addr_t dst, dma_addr_t src, size_t row_size, size_t src_stride, size_t dst_stride, size_t nrows) {
    const int rows2d = ((row_size | src_stride | dst_stride) >> 16) == 0; const size_t per = rows2d ? 65535u : 1u, n = (nrows + per - 1u) / per;
    if (n > GG_SIDE + 1u || (!rows2d && row_size >= (1u << 24))) return NULL;
    dma_descriptor_2d *const side = r->side + (size_t)r->push_idx * GG_SIDE, *first = NULL, *prev = NULL;
    for (size_t i = 0; i < n; i++) {
        dma_descriptor_2d *d = i + 1u == n ? slot : side + i; const size_t k = nrows - i * per < per ? nrows - i * per : per; memset(d, 0, sizeof *d);
        if (rows2d && k > 1u) { d->desc_size = 1; d->row_size = (uint32_t)row_size; d->nrows = (uint32_t)k; d->src_stride = (uint32_t)src_stride; d->dst_stride = (uint32_t)dst_stride; }
        else d->dst_stride_1d = (uint32_t)(row_size * k); /* k == 1, or 2D rows that are one block */
        d->src = (uint32_t)(src + i * per * src_stride); d->dst = (uint32_t)(dst + i * per * dst_stride); d->src_bypass = 1; d->dst_bypass = 1;
        if (prev) prev->next = d; else first = d; prev = d;
    }
    return first;
}
static inline bool gg_link(dma_ring *r, dma_descriptor_2d *d, dma_addr_t dst, dma_addr_t src) {
    SC3_PF_BYTES(r, d->desc_size ? d->row_size * d->nrows : d->dst_stride_1d); d->src=(uint32_t)src; d->dst=(uint32_t)dst; d->src_bypass=1; d->dst_bypass=1; r->data[r->push_idx].dst=dst; r->data[r->push_idx].src=src;
    gg_dmlink(GG_TAIL(r), d); GG_TAIL(r)=d; r->push_idx=(r->push_idx+1)&r->idx_mask; return true;
}
static inline bool gg_push(dma_ring *r, dma_addr_t dst, dma_addr_t src, size_t size) {
    if (((r->push_idx+1) & r->idx_mask) == r->pop_idx || GG_DMA_TOO_FAR(dst, src) || size >= (1u<<24)) return false;
    dma_descriptor_2d *d = &r->desc[r->push_idx]; memset(d, 0, sizeof *d); d->dst_stride_1d=(uint32_t)size; return gg_link(r, d, dst, src);
}
static inline bool gg_push2d(dma_ring *r, dma_addr_t dst, dma_addr_t src, size_t row_size, size_t src_stride, size_t dst_stride, size_t nrows) {
    if (nrows == 1 || (row_size == src_stride && row_size == dst_stride)) return gg_push(r, dst, src, row_size * nrows);
    if (((r->push_idx+1) & r->idx_mask) == r->pop_idx || GG_DMA_TOO_FAR(dst, src)) return false;
    if ((row_size | src_stride | dst_stride | nrows) >> 16) { /* in pieces */
        dma_descriptor_2d *const slot = &r->desc[r->push_idx], *const first = gg_pieces(r, slot, dst, src, row_size, src_stride, dst_stride, nrows); if (!first) return false;
        SC3_PF_BYTES(r, row_size * nrows); r->data[r->push_idx].dst = dst; r->data[r->push_idx].src = src; gg_dmlink(GG_TAIL(r), first); GG_TAIL(r) = slot; r->push_idx = (r->push_idx + 1) & r->idx_mask; return true; }
    dma_descriptor_2d *d = &r->desc[r->push_idx]; memset(d, 0, sizeof *d); d->desc_size=1; d->row_size=(uint32_t)row_size; d->nrows=(uint32_t)nrows; d->src_stride=(uint32_t)src_stride; d->dst_stride=(uint32_t)dst_stride;
    return gg_link(r, d, dst, src);
}
#else
static inline bool gg_push(dma_ring *r, dma_addr_t dst, dma_addr_t src, size_t size) {
    if (((r->push_idx+1) & r->idx_mask) == r->pop_idx) return false;
#ifdef GG_DMA_TOO_FAR
    if (GG_DMA_TOO_FAR(dst, src)) return false;
#endif
    dma_descriptor_2d *desc = &r->desc[r->push_idx];
    const uint32_t src_hi = (uint32_t)(src>>32), dst_hi = (uint32_t)(dst>>32);
    const bool is_ext = (src_hi|dst_hi)!=0;
    desc->next=NULL; desc->reserved1=0; desc->desc_size=1;
    desc->src_bypass=1; desc->dst_bypass=1; desc->src_comp=0; desc->dst_comp=0;
    desc->order=0; desc->done=0;
    desc->src_stride=(uint32_t)size; desc->dst_stride=(uint32_t)size;
    desc->src=(uint32_t)src; desc->dst=(uint32_t)dst;
    desc->row_size=(uint32_t)size; desc->src_upper=src_hi; desc->dst_upper=dst_hi;
    desc->allocation=0; desc->reserved0=0; desc->transform=0;
    desc->desc_type=is_ext?10:9;
    desc->nrows_lo=1; desc->nrows_hi=0; desc->offset=0;
    SC3_PF_BYTES(r, size);
    r->data[r->push_idx].dst=dst; r->data[r->push_idx].src=src;
    gg_dmlink(GG_TAIL(r), desc); GG_TAIL(r)=desc;
    r->push_idx=(r->push_idx+1)&r->idx_mask;
    return true;
}
static inline bool gg_push2d(dma_ring *r, dma_addr_t dst, dma_addr_t src, size_t row_size, size_t src_stride, size_t dst_stride, size_t nrows) {
    if (((r->push_idx+1) & r->idx_mask) == r->pop_idx) return false;
#ifdef GG_DMA_TOO_FAR
    if (GG_DMA_TOO_FAR(dst, src)) return false;
#endif
    dma_descriptor_2d *desc = &r->desc[r->push_idx];
    const uint32_t src_hi = (uint32_t)(src>>32), dst_hi = (uint32_t)(dst>>32);
    const bool is_ext = (src_hi|dst_hi)!=0;
    desc->next=NULL; desc->reserved1=0; desc->desc_size=1;
    desc->src_bypass=1; desc->dst_bypass=1; desc->src_comp=0; desc->dst_comp=0;
    desc->order=0; desc->done=0;
    desc->src_stride=(uint32_t)src_stride; desc->dst_stride=(uint32_t)dst_stride;
    desc->src=(uint32_t)src; desc->dst=(uint32_t)dst;
    desc->row_size=(uint32_t)row_size; desc->src_upper=src_hi; desc->dst_upper=dst_hi;
    desc->allocation=0; desc->reserved0=0; desc->transform=0;
    desc->desc_type=is_ext?10:9;
    desc->nrows_lo=(uint32_t)(nrows&0xff); desc->nrows_hi=(uint32_t)((nrows>>8)&0xff); desc->offset=0;
    SC3_PF_BYTES(r, row_size * nrows);
    r->data[r->push_idx].dst=dst; r->data[r->push_idx].src=src;
    gg_dmlink(GG_TAIL(r), desc); GG_TAIL(r)=desc;
    r->push_idx=(r->push_idx+1)&r->idx_mask;
    return true;
}
#endif /* before v75 */
static inline int gg_pop_timeout(dma_ring *r, uint64_t timeout_us) {
    if (r->push_idx==r->pop_idx) return 0;
    volatile dma_descriptor_2d *desc = &r->desc[r->pop_idx];
    /* The timer only every 1,024th round: read in every round, eight waiting threads slow the transfers themselves down,
     * 114.5 instead of 127.4 GB/s (2026-12-25-a1-hxwait-dev). So a timeout is late by up to 1,024 rounds. */
    uint64_t t0=0; uint32_t rounds=0;
#ifdef SC3_QK_PROF
    const uint64_t pf0 = sc3_pf_cycles();
#endif
    while (!desc->done) {
        gg_dmpoll(); SC3_YIELD();
        if ((++rounds & 1023u) == 0u) { const uint64_t t=qurt_timer_get_ticks(); if (t0==0) t0=t; else if (QURT_TIMER_TIMETICK_TO_US(t-t0)>timeout_us) return -1; }
    }
#ifdef SC3_QK_PROF
    const uint64_t pf1 = sc3_pf_cycles(); r->pf_wait += pf1 - pf0;
#endif
    r->pop_idx=(r->pop_idx+1)&r->idx_mask;
#ifdef SC3_QK_PROF
    if (r->push_idx==r->pop_idx) r->pf_empty_at = pf1;
#endif
    return 1;
}

struct gemv_params {
    uint8_t *vtcm; uint64_t ddr64; /* Q1-4 ext copy: u64 weight source */
    uint64_t R, K, wbytes, out_off;
    uint32_t rows0, rows1, tidx, nth, reps, mode, cfg;
    uint64_t elapsed_us, t0_tick, t1_tick;
    int bad;
    /* S-C1 WP-A3 in-body epilogue fields (additive; zero = shipped
       behavior). resid_mode: 0 = plain oV store (every mode, byte-
       identical to the pre-S-C1 bodies), 1 = vacc+resid, 2 =
       resid+resid_scale*vacc. resid points at THIS WORKER's first
       row of the residual tensor (the tiled bodies add the strip-local
       row offset). Only the 628/702 bodies consume these fields in
       S-C1; arg-order trap (M4-3fix nit R2): the scaled form's helper
       is elem_epilogue_resid_plus_scaled(resid, vacc, scale) -- resid
       FIRST -- while the unscaled form is
       elem_epilogue_add_resid_vacc(vacc, resid) -- vacc FIRST. */
    const float *resid;
    float resid_scale;
    uint32_t resid_mode;
    /* A0 nested DMA-wait sub-bucket (additive; zero = off, shipped
       behavior). When a0_timing_on, the 628/702 strip loops accumulate
       the dmpoll wait ticks/count into these fields; the caller adds
       them to a SUB bucket inside its GEMV_KERNEL bracket (never to
       the exclusive identity). Callers zero-init via memset as before. */
    uint64_t a0_inner_dma_wait_ticks;
    uint32_t a0_inner_dma_waits;
    uint32_t a0_timing_on;
};

/* Mode tables (wrappers over the verbatim m2 helpers ppb_for/sb_for/
   tiled_mode/tiled_act_per_kt/tiled_tile_bytes/tiled_act_bytes/
   wbuf_bytes_for/sbuf_bytes_for in gemv_kernels.c). Same return values
   for every mode; no default/alias semantics live here. */
int gemv_kernels_packed_mode(uint32_t mode);
int gemv_kernels_tile_mode(uint32_t mode);
int gemv_kernels_is_tiled(uint32_t mode);
uint64_t gemv_kernels_ppb_for(uint32_t mode);
uint64_t gemv_kernels_sb_for(uint32_t mode);
uint64_t gemv_kernels_tiled_act_per_kt(uint32_t mode);
uint64_t gemv_kernels_tiled_tile_bytes(uint32_t mode);
uint64_t gemv_kernels_tiled_act_bytes(uint32_t mode, uint64_t K);
uint64_t gemv_kernels_wbuf_bytes_for(uint32_t mode, uint64_t nb, uint32_t nrows, uint64_t ppb, uint64_t target, uint32_t depth);
uint64_t gemv_kernels_sbuf_bytes_for(uint32_t mode, uint64_t nb, uint32_t nrows, uint64_t ppb, uint64_t target, uint32_t depth);

/* Factored tiled strip-loop kernels (42 long-form + 2 short-form). */
__attribute__((noinline)) int tiled_628_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_682_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_640_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_641_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_680_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_730_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_665_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_731_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_683_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_666_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_700_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_703_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_701_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_663_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_664_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_667_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_668diag_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_702_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_686_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_687_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_705_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_648_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_649_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_690_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_646_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_647_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_684_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_710_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_711_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_717_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_620_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_621_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_622_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_650_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_651_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_660_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_661_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_670_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_681_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_dead_g_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_dead_iq_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_dead_q5_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero);
__attribute__((noinline)) int tiled_623_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows);
__attribute__((noinline)) int tiled_627_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows);

/* W2 production act-prep companion factored with the 730/731 production
   forms (plan W2 home is dsp/act_prep.c; factored here in M4-1 because
   the 730/731 DSPPREP path invokes mode 732 before the GEMV -- verbatim
   copy, see gemv_kernels.c; stage return: 6 ok, 8 bad params). */
int32_t w2_actprep_mode732(uint8_t *ddr, uint64_t size, uint64_t arg0, uint64_t arg1, uint64_t arg2,
                           uint64_t *out0, uint64_t *out1, uint64_t *out2);
/* S-C1 WP-A3 additive act-prep entries (the shipped mode-732 entry above
   is unchanged). Both require the caller to hold qurt_hvx_lock(128B)
   (elem_hvx precondition) and K%256==0, K>0. cls is explicit-select
   only: 1 = T1024 broadcast int8 (the 628 act form), 5 = f32 splat
   (the 702 act form); anything else returns -1 (no default).
   w2_prep_stage: quantize/splat `in` into staged act at `out`
     (the w2_prep_quant/w2_prep_f32 bodies, unchanged);
     *bits_out = asc bits (cls1) or amax bits (cls5).
   w2_prep_rmsnorm_fold: W3 RMSNorm folded into the prep load --
     y[i]=in[i]*inv*gamma[i] (elem_rmsnorm_inv, eps explicit) is
     computed in-register per 32-wide chunk and handed to the SAME
     w2_quant32/splat machinery, so the normalized vector is never
     materialized as a K-length buffer (out_y, if non-NULL, receives a
     diagnostic copy of that same y stream). The asc/amax reduction is
     GLOBAL over K before any chunk is quantized (M4-3fix nit R4: a
     per-chunk asc would diverge from W2/host). 0 ok, -1 bad args. */
int32_t w2_prep_stage(const float *in, uint8_t *out, uint32_t K, uint32_t cls,
                      uint32_t *bits_out);
int32_t w2_prep_rmsnorm_fold(const float *in, const float *gamma, uint8_t *out,
                             uint32_t K, uint32_t cls, float eps, float *out_y,
                             uint32_t *bits_out);
/* A0-attribution timed variant: identical body/numerics, plus when
   sub1_out != NULL exactly two qtimer reads (entry, just after the
   global amax) bracketing the inv+amax (sub1) portion, added into
   *sub1_out. A0-prep amax split: when amax_out != NULL one additional
   qtimer read immediately after elem_rmsnorm_inv brackets ONLY the
   scalar amax loop (inv..post-amax interval subtracted), added into
   *amax_out; *sub1_out definition is unchanged (inv+amax), so inv is
   derivable host-side as sub1-amax. NULL sinks (the shipped wrapper
   above, every other caller) take no qtimer read and are
   byte-behaviour identical. *bits_out contract above is unchanged. */
int32_t w2_prep_rmsnorm_fold_timed(const float *in, const float *gamma,
                                   uint8_t *out, uint32_t K, uint32_t cls,
                                   float eps, float *out_y,
                                   uint32_t *bits_out, uint64_t *sub1_out,
                                   uint64_t *amax_out);
#if defined(SC3_ACTB_B)
/* S-C3 ACTB M1 guarded additive B-prep entries (cls 6/7/8 only; the
   shipped mode-732 entry above is unchanged source-for-source when
   SC3_ACTB_B is undefined). w2_actprep_b mirrors the mode-732 entry
   shape: arg0 = cls | (loop<<8), arg1 = K (mult of 256), arg2 =
   in_off | (out_off<<32); self-locks HVX (caller must NOT hold it);
   stats ticks at out_off+align128(out_bytes); *out2 = 0 | cls<<32
   (lo word 0: B classes have no global asc). Returns 6 ok, 8 bad
   params. w2_actprep_b_out_bytes: 6->1152*nkt, 7->1280*nkt,
   8->1152*nkt, else 0. */
uint64_t w2_actprep_b_out_bytes(uint32_t cls, uint32_t K);
int32_t w2_actprep_b(uint8_t *ddr, uint64_t size, uint64_t arg0, uint64_t arg1, uint64_t arg2,
                     uint64_t *out0, uint64_t *out1, uint64_t *out2);
#endif /* defined(SC3_ACTB_B) */

/* Factored mode dispatch (replicates the tiled branch of gemv_worker in
   m2_impl.c lines 5563-5633: same vector constants, same
   mode-to-run mapping incl. 684 fp4 LUT load and dead-generic grouping).
   Caller contract mirrors gemv_worker: w fields K/tidx/reps/mode/ddr
   set, act already staged in VTCM at act_lo, myW = this thread's VTCM
   strip slots, oV = f32 row accumulator (>= nrows floats). Returns the
   run tbad (0 ok); sets w->bad on dispatch hit (as gemv_worker does).
   Returns -1 without touching w->bad if mode is not a tiled mode. */
int gemv_kernels_run_tiled(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows);

#endif /* ENGINE_GEMV_KERNELS_H */
