/* Contains code adapted from ggml / ggml-hexagon (llama.cpp): MIT, Copyright (c) 2023-2026 The ggml authors, see THIRD_PARTY_NOTICES.md. 
 * S-C3 M5 Stage 3: Reusable HMX FP16 Prefill GEMM Module for mode 734 (628-class Q4_0)
 *
 * Reuses the proven Stage 2 3-stage double-buffered VTCM pipeline:
 *   - All HMX crouton VTCM buffers aligned to 2048 B boundaries.
 *   - Single unified Hexagon v81 2D DMA ring on the coordinator thread.
 *   - Cooperative HVX worker pool (up to 6 threads) for A interleave,
 *     mode 734 Q4_0 -> HMX FP16 dequant, and C unpack.
 *   - Dedicated HMX thread (HAP_compute_res_hmx_lock with weak qurt_hmx_lock
 *     fallback; NEVER holds an HVX lock).
 */
#include "sc3_hmx_prefill.h"
#ifdef SC3_ALL_FORMATS
#include "sc3_quasar_kern.h"
#endif

#include <AEEStdErr.h>
#include <HAP_compute_res.h>
#include <HAP_farf.h>
#include <HAP_perf.h>
#include <HAP_power.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <qurt_event.h>
#ifdef SC3_M5_HMX_RESIDENT
#include <qurt_sem.h>
#endif
#include <qurt_hmx.h>
#include <qurt_hvx.h>
#include <qurt_thread.h>
#pragma weak qurt_hmx_lock
#pragma weak qurt_hmx_unlock
#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define SC3_HMX_STACK_SIZE     16384u
#define SC3_HVX_STACK_SIZE     16384u
#define SC3_HMX_VTCM_DEFAULT   (8u * 1024u * 1024u)
#define SC3_HMX_TIMEOUT_US     10000000u
#define SC3_QURT_LOWEST_PRIO   254
#define SC3_MAX_NHVX           6u

#define SC3_M734_TILE_BYTES    576u
#define SC3_M735_TILE_BYTES    768u
#define SC3_F16_TILE_ELMS      1024u
#define SC3_F16_TILE_BYTES     2048u

#define SC3_DMA_RING_CAP       16u
#define SC3_DMA_TAG_W          1u
#define SC3_DMA_TAG_C          2u

#define SC3_HVX_JOB_NONE       0u
#define SC3_HVX_JOB_ACT        1u
#define SC3_HVX_JOB_DEQUANT    2u
#define SC3_HVX_JOB_UNPACK     3u
#define SC3_HVX_JOB_STOP       4u

#define SC3_VMEM(ptr)  (*((HVX_Vector *) (ptr)))
#define SC3_CVMEM(ptr) (*((const HVX_Vector *) (ptr)))

static inline uintptr_t sc3_align_up(uintptr_t v, uintptr_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static inline void sc3_hex_pause(void) {
    asm volatile(" pause(#255)\n");
}

static inline void sc3_syncht(void) {
    asm volatile(" syncht\n" ::: "memory");
}

#include "sc3_dma_old.inc" /* ===== Hexagon v81 2D DMA ring ===== */
typedef uint64_t sc3_dma_addr_t;

typedef struct {
    void    *next;
    uint32_t dst_stride:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
    uint32_t desc_type:8;
    uint32_t src_upper:8;
    uint32_t dst_upper:8;
    uint32_t allocation:2;
    uint32_t reserved0:2;
    uint32_t transform:4;
    uint32_t row_size:24;
    uint32_t nrows_lo:8;
    uint32_t nrows_hi:8;
    uint32_t src_stride:24;
    uint32_t offset:24;
    uint32_t reserved1:8;
} sc3_dma_desc_2d_t;

typedef struct {
    sc3_dma_desc_2d_t *desc;
    sc3_dma_desc_2d_t *tail;
    uint32_t          *tag;
    uint32_t           push_idx;
    uint32_t           pop_idx;
    uint32_t           capacity;
    uint32_t           idx_mask;
} sc3_dma_ring_t;

static inline void sc3_dmlink(void *cur, void *next) {
    asm volatile(" release(%0):at" : : "r"(next));
    asm volatile(" dmlink(%0, %1)" : : "r"(cur), "r"(next));
}

static inline unsigned int sc3_dmpoll(void) {
    unsigned int r = 0;
    asm volatile(" %0 = dmpoll" : "=r"(r) : : "memory");
    return r;
}

static sc3_dma_ring_t *sc3_dma_ring_create(uint32_t capacity, void **raw_out) {
    size_t off_desc = sc3_align_up(sizeof(sc3_dma_ring_t), 128u);
    size_t off_tag  = sc3_align_up(off_desc + (size_t) capacity * sizeof(sc3_dma_desc_2d_t), 128u);
    size_t total    = off_tag + (size_t) capacity * sizeof(uint32_t);
    void *raw = memalign(128u, total);
    if (!raw) return NULL;
    memset(raw, 0, total);
    sc3_dma_ring_t *r = (sc3_dma_ring_t *) raw;
    r->desc     = (sc3_dma_desc_2d_t *) ((uintptr_t) raw + off_desc);
    r->tag      = (uint32_t *) ((uintptr_t) raw + off_tag);
    r->capacity = capacity;
    r->idx_mask = capacity - 1u;
    r->push_idx = 0u;
    r->pop_idx  = 0u;
    r->tail     = &r->desc[capacity - 1u];
    *raw_out = raw;
    return r;
}

static inline void sc3_dma_ring_reset(sc3_dma_ring_t *r) {
    memset(r->desc, 0, (size_t) r->capacity * sizeof(sc3_dma_desc_2d_t));
    memset(r->tag, 0, (size_t) r->capacity * sizeof(uint32_t));
    r->push_idx = 0u;
    r->pop_idx  = 0u;
    r->tail     = &r->desc[r->capacity - 1u];
}

static inline uint32_t sc3_dma_depth(const sc3_dma_ring_t *r) {
    return (r->push_idx - r->pop_idx) & r->idx_mask;
}

static inline bool sc3_dma_push2d(sc3_dma_ring_t *r,
                                  sc3_dma_addr_t dst,
                                  sc3_dma_addr_t src,
                                  uint32_t row_size,
                                  uint32_t src_stride,
                                  uint32_t dst_stride,
                                  uint32_t nrows,
                                  uint32_t tag) {
    if (((r->push_idx + 1u) & r->idx_mask) == r->pop_idx) return false; SC3_DMA_OLD(r, dst, src, row_size, src_stride, dst_stride, nrows, tag)
    sc3_dma_desc_2d_t *desc = &r->desc[r->push_idx];
    const uint32_t src_hi = (uint32_t) (src >> 32);
    const uint32_t dst_hi = (uint32_t) (dst >> 32);
    const bool is_ext = (src_hi | dst_hi) != 0u;
    desc->next       = NULL;
    desc->reserved1  = 0;
    desc->desc_size  = 1;
    desc->src_bypass = 1;
    desc->dst_bypass = 1;
    desc->src_comp   = 0;
    desc->dst_comp   = 0;
    desc->order      = 0;
    desc->done       = 0;
    desc->src_stride = src_stride;
    desc->dst_stride = dst_stride;
    desc->src        = (uint32_t) src;
    desc->dst        = (uint32_t) dst;
    desc->row_size   = row_size;
    desc->src_upper  = src_hi;
    desc->dst_upper  = dst_hi;
    desc->allocation = 0;
    desc->reserved0  = 0;
    desc->transform  = 0;
    desc->desc_type  = is_ext ? 10 : 9;
    desc->nrows_lo   = nrows & 0xFFu;
    desc->nrows_hi   = (nrows >> 8) & 0xFFu;
    desc->offset     = 0;
    r->tag[r->push_idx] = tag;
    sc3_dmlink(r->tail, desc);
    r->tail = desc;
    r->push_idx = (r->push_idx + 1u) & r->idx_mask;
    return true;
}

static inline bool sc3_dma_head_done(sc3_dma_ring_t *r, uint32_t *tag_out) {
    if (r->push_idx == r->pop_idx) return false;
    volatile sc3_dma_desc_2d_t *desc = &r->desc[r->pop_idx];
    if (!desc->done) return false;
    if (tag_out) *tag_out = r->tag[r->pop_idx];
    r->pop_idx = (r->pop_idx + 1u) & r->idx_mask;
    return true;
}

static inline void sc3_dma_wait_all(sc3_dma_ring_t *r) {
    while (r->push_idx != r->pop_idx) {
        volatile sc3_dma_desc_2d_t *desc = &r->desc[r->pop_idx];
        while (!desc->done) {
            sc3_dmpoll();
        }
        r->pop_idx = (r->pop_idx + 1u) & r->idx_mask;
    }
}

/* ===== HVX Kernels ===== */

/* Exact match to ggml-hexagon/htp/hmx-mm-f16-kernels.h (4-K-grouped Q4_0 tile) */
static inline void sc3_dequant_q4_0_tile(const uint8_t *restrict tile_src,
                                         __fp16 *restrict dst_ptr,
                                         HVX_Vector v_scale,
                                         HVX_Vector mask_h4,
                                         HVX_Vector i8) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector     vq    = SC3_CVMEM(tile_src + i * 128);
        HVX_Vector     v_lo  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq, mask_h4), i8);
        HVX_Vector     v_hi  = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq, 4), i8);
        HVX_VectorPair vp_lo = Q6_Wh_vunpack_Vb(v_lo);
        HVX_VectorPair vp_k0 = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_lo), Q6_V_lo_W(vp_lo), -4);
        HVX_VectorPair vp_hi = Q6_Wh_vunpack_Vb(v_hi);
        HVX_VectorPair vp_k1 = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_hi), Q6_V_lo_W(vp_hi), -4);

        SC3_VMEM(dst_ptr + (4 * i + 0) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_k0)), v_scale));
        SC3_VMEM(dst_ptr + (4 * i + 1) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_k0)), v_scale));
        SC3_VMEM(dst_ptr + (4 * i + 2) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_k1)), v_scale));
        SC3_VMEM(dst_ptr + (4 * i + 3) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_k1)), v_scale));
    }
}

/* Dequantize a range of mode 734 tile pairs [start_pair, end_pair) across a chunk.
 * Each 32-row strip has:
 *   [0 .. k_tiles*512 - 1]         : 4-K-grouped Q4_0 nibbles (512 B per kt tile)
 *   [k_tiles*512 .. k_tiles*576-1] : pair-interleaved FP16 scales (128 B per pair p)
 *                                    uint32 word j = (scale(row=j, kt=2p+1) << 16) | scale(row=j, kt=2p)
 */
static void sc3_dequant_m734_pairs(const uint8_t *restrict w_m734_chunk,
                                   __fp16 *restrict w_f16_chunk,
                                   uint32_t k_tiles,
                                   uint32_t start_pair,
                                   uint32_t end_pair) {
    if (start_pair >= end_pair) return;
    const HVX_Vector mask_h4   = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector i8        = Q6_Vb_vsplat_R(8);
    const HVX_Vector mask_lo16 = Q6_V_vsplat_R(0x0000FFFF);

    const uint32_t n_pairs     = k_tiles >> 1;
    const size_t   strip_bytes = (size_t) k_tiles * SC3_M734_TILE_BYTES;
    const size_t   nib_bytes   = (size_t) k_tiles * 512u;

    uint32_t c_loc = start_pair / n_pairs;
    uint32_t p     = start_pair - c_loc * n_pairs;
    const uint8_t *restrict strip = w_m734_chunk + (size_t) c_loc * strip_bytes;

    for (uint32_t gp = start_pair; gp < end_pair; ++gp) {
        const HVX_Vector sc_pair = SC3_CVMEM(strip + nib_bytes + (size_t) p * 128u);

        const HVX_Vector lo16     = Q6_V_vand_VV(sc_pair, mask_lo16);
        const HVX_Vector v_scale0 = Q6_V_vor_VV(lo16, Q6_Vw_vasl_VwR(lo16, 16));
        const HVX_Vector hi16     = Q6_Vuw_vlsr_VuwR(sc_pair, 16);
        const HVX_Vector v_scale1 = Q6_V_vor_VV(hi16, Q6_Vw_vasl_VwR(hi16, 16));

        const uint8_t *restrict src0 = strip + (size_t) (2u * p) * 512u;
        const uint8_t *restrict src1 = src0 + 512u;
        __fp16 *restrict dst0 = w_f16_chunk + ((size_t) c_loc * k_tiles + 2u * p) * SC3_F16_TILE_ELMS;
        __fp16 *restrict dst1 = dst0 + SC3_F16_TILE_ELMS;

        sc3_dequant_q4_0_tile(src0, dst0, v_scale0, mask_h4, i8);
        sc3_dequant_q4_0_tile(src1, dst1, v_scale1, mask_h4, i8);

        p++;
        if (p == n_pairs) {
            p = 0u;
            c_loc++;
            strip += strip_bytes;
        }
    }
}

/* Exact match to ggml-hexagon/htp/hmx-mm-f16-kernels.h (4-K-grouped Q4_1 tile).
 * Unsigned nibbles q in [0, 15]; dequant w = d * q + m. */
static inline void sc3_dequant_q4_1_tile(const uint8_t *restrict tile_src,
                                         __fp16 *restrict dst_ptr,
                                         HVX_Vector v_scale,
                                         HVX_Vector v_offset,
                                         HVX_Vector mask_h4) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector     vq    = SC3_CVMEM(tile_src + i * 128);
        HVX_Vector     v_lo  = Q6_V_vand_VV(vq, mask_h4);
        HVX_Vector     v_hi  = Q6_Vub_vlsr_VubR(vq, 4);
        HVX_VectorPair vp_lo = Q6_Wh_vunpack_Vb(v_lo);
        HVX_VectorPair vp_k0 = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_lo), Q6_V_lo_W(vp_lo), -4);
        HVX_VectorPair vp_hi = Q6_Wh_vunpack_Vb(v_hi);
        HVX_VectorPair vp_k1 = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_hi), Q6_V_lo_W(vp_hi), -4);

        SC3_VMEM(dst_ptr + (4 * i + 0) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_k0)), v_scale), v_offset));
        SC3_VMEM(dst_ptr + (4 * i + 1) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_k0)), v_scale), v_offset));
        SC3_VMEM(dst_ptr + (4 * i + 2) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_k1)), v_scale), v_offset));
        SC3_VMEM(dst_ptr + (4 * i + 3) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_k1)), v_scale), v_offset));
    }
}

/* Dequantize a range of mode 735 (731-class Q4_1) tiles [start_tile, end_tile) across a chunk.
 * Each 32x32 tile is contiguous (768 B):
 *   [0 .. 511]   : 4-K-grouped unsigned Q4_1 nibbles (q in 0..15)
 *   [512 .. 639] : 32 FP32 scales d[row]
 *   [640 .. 767] : 32 FP32 minimums m[row]
 */
static void sc3_dequant_m735_tiles(const uint8_t *restrict w_m735_chunk,
                                   __fp16 *restrict w_f16_chunk,
                                   uint32_t start_tile,
                                   uint32_t end_tile) {
    if (start_tile >= end_tile) return;
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector vzero   = Q6_V_vzero();

    const uint8_t *restrict src = w_m735_chunk + (size_t) start_tile * SC3_M735_TILE_BYTES;
    __fp16 *restrict dst        = w_f16_chunk  + (size_t) start_tile * SC3_F16_TILE_ELMS;

    for (uint32_t gt = start_tile; gt < end_tile; ++gt) {
        const HVX_Vector v_d_sf = SC3_CVMEM(src + 512u);
        const HVX_Vector v_m_sf = SC3_CVMEM(src + 640u);
        const HVX_Vector q_d    = Q6_Vqf32_vadd_VsfVsf(v_d_sf, vzero);
        const HVX_Vector q_m    = Q6_Vqf32_vadd_VsfVsf(v_m_sf, vzero);
        /* Q6_Vhf_equals_Wqf32(combine(q, q)) places f16(q[j]) in both halfwords of word j */
        const HVX_Vector v_scale  = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q_d, q_d));
        const HVX_Vector v_offset = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q_m, q_m));

        sc3_dequant_q4_1_tile(src, dst, v_scale, v_offset, mask_h4);

        src += SC3_M735_TILE_BYTES;
        dst += SC3_F16_TILE_ELMS;
    }
}

#ifdef SC3_ALL_FORMATS
#define SC3_M754_TILE_BYTES    640u
static void sc3_dequant_m754_tiles(const uint8_t *restrict w_m754_chunk,
                                   __fp16 *restrict w_f16_chunk,
                                   uint32_t start_tile,
                                   uint32_t end_tile) {
    if (start_tile >= end_tile) return;
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector lo16    = Q6_V_vsplat_R(0x0000FFFF);

    const uint8_t *restrict src = w_m754_chunk + (size_t) start_tile * SC3_M754_TILE_BYTES;
    __fp16 *restrict dst        = w_f16_chunk  + (size_t) start_tile * SC3_F16_TILE_ELMS;

    for (uint32_t gt = start_tile; gt < end_tile; ++gt) {
        const HVX_Vector dm = SC3_CVMEM(src + 512u); /* word j: d of row j, then m */
        const HVX_Vector lo = Q6_V_vand_VV(dm, lo16), hi = Q6_Vuw_vlsr_VuwR(dm, 16);
        const HVX_Vector v_scale  = Q6_V_vor_VV(lo, Q6_Vw_vasl_VwR(lo, 16));
        const HVX_Vector v_offset = Q6_V_vor_VV(hi, Q6_Vw_vasl_VwR(hi, 16));

        sc3_dequant_q4_1_tile(src, dst, v_scale, v_offset, mask_h4);

        src += SC3_M754_TILE_BYTES;
        dst += SC3_F16_TILE_ELMS;
    }
}
#endif

static void sc3_interleave_act_strip(__fp16 *restrict dst_tile_row,
                                     const __fp16 *restrict src_strip,
                                     uint32_t valid_rows,
                                     uint32_t K,
                                     uint32_t tid,
                                     uint32_t n_hvx) {
    const HVX_Vector vzero = Q6_V_vzero();
    for (uint32_t p = tid; p < 16u; p += n_hvx) {
        const uint32_t r = p << 1;
        const bool r0_ok = (r + 0u) < valid_rows;
        const bool r1_ok = (r + 1u) < valid_rows;
        const __fp16 *row0 = src_strip + (size_t) r * K;
        const __fp16 *row1 = row0 + K;

        for (uint32_t c = 0; c < K; c += 64u) {
            HVX_Vector v0 = r0_ok ? SC3_CVMEM(row0 + c) : vzero;
            HVX_Vector v1 = r1_ok ? SC3_CVMEM(row1 + c) : vzero;
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
            const uint32_t c0 = c >> 5;
            HVX_Vector *tile0 = (HVX_Vector *) (dst_tile_row + (size_t) c0 * SC3_F16_TILE_ELMS);
            HVX_Vector *tile1 = (HVX_Vector *) (dst_tile_row + (size_t) (c0 + 1u) * SC3_F16_TILE_ELMS);
            tile0[p] = Q6_V_lo_W(vp);
            tile1[p] = Q6_V_hi_W(vp);
        }
    }
}

static void sc3_unpack_out_chunk_mt(__fp16 *restrict dst_raw,
                                    const __fp16 *restrict src_tiles,
                                    uint32_t M,
                                    uint32_t m_tiles,
                                    uint32_t nc,
                                    uint32_t tid,
                                    uint32_t n_hvx) {
    const uint32_t col_elems = nc * 32u;
    const uint32_t total_pairs = m_tiles * 16u;
    const uint32_t nc_aligned = nc & ~1u;

    for (uint32_t rp = tid; rp < total_pairs; rp += n_hvx) {
        const uint32_t mt = rp >> 4;
        const uint32_t p  = rp & 15u;
        const uint32_t r  = mt * 32u + (p << 1);
        if (r >= M) continue;
        const bool r1_ok = (r + 1u) < M;
        const __fp16 *row_base = src_tiles + (size_t) mt * nc * SC3_F16_TILE_ELMS;
        __fp16 *out0 = dst_raw + (size_t) r * col_elems;
        __fp16 *out1 = out0 + col_elems;

        for (uint32_t c0 = 0; c0 < nc_aligned; c0 += 2u) {
            HVX_Vector v_t0 = ((const HVX_Vector *) (row_base + (size_t) c0 * SC3_F16_TILE_ELMS))[p];
            HVX_Vector v_t1 = ((const HVX_Vector *) (row_base + (size_t) (c0 + 1u) * SC3_F16_TILE_ELMS))[p];
            HVX_VectorPair vp = Q6_W_vdeal_VVR(v_t1, v_t0, -2);
            SC3_VMEM(out0 + c0 * 32u) = Q6_V_lo_W(vp);
            if (r1_ok) {
                SC3_VMEM(out1 + c0 * 32u) = Q6_V_hi_W(vp);
            }
        }
        if (nc_aligned < nc) {
            const uint32_t c0 = nc_aligned;
            HVX_Vector v_t0 = ((const HVX_Vector *) (row_base + (size_t) c0 * SC3_F16_TILE_ELMS))[p];
            HVX_VectorPair vp = Q6_W_vdeal_VVR(Q6_V_vzero(), v_t0, -2);
            uint8_t tmp0[128] __attribute__((aligned(128)));
            SC3_VMEM(tmp0) = Q6_V_lo_W(vp);
            memcpy(out0 + c0 * 32u, tmp0, 64u);
            if (r1_ok) {
                SC3_VMEM(tmp0) = Q6_V_hi_W(vp);
                memcpy(out1 + c0 * 32u, tmp0, 64u);
            }
        }
    }
}

/* ===== HMX tile dot chunk (chunked into <=32 K-tile deep packets) ===== */
static inline void sc3_hmx_dot_chunk(uint8_t *out_base,
                                     const uint8_t *act_base,
                                     const uint8_t *wgt_base,
                                     const uint8_t *scales_vtcm,
                                     uint32_t m_tiles,
                                     uint32_t n_tiles,
                                     uint32_t k_tiles) {
    const size_t dot_bytes = (size_t) k_tiles * SC3_F16_TILE_BYTES;
    const uint32_t n_loops = k_tiles / 32u;
    const uint32_t rem     = k_tiles % 32u;
    const uint32_t rem_range = (rem > 0u) ? (2048u * rem - 1u) : 0u;

    asm volatile("bias = mxmem2(%0)\n" :: "r"(scales_vtcm) : "memory");

    for (uint32_t mt = 0; mt < m_tiles; mt++) {
        const uint8_t *row_base = act_base + (size_t) mt * dot_bytes;
        const uint8_t *col_base = wgt_base;
        uint8_t *out_tile = out_base + (size_t) mt * n_tiles * SC3_F16_TILE_BYTES;
        for (uint32_t ct = 0; ct < n_tiles; ct++) {
            const uint8_t *rp = row_base;
            const uint8_t *cp = col_base;
            asm volatile("mxclracc.hf\n" ::: "memory");
            for (uint32_t l = 0; l < n_loops; l++) {
                asm volatile(
                    "{\n"
                    "    activation.hf = mxmem(%0, %1):deep\n"
                    "    weight.hf = mxmem(%2, %1)\n"
                    "}\n"
                    :
                    : "r"(rp), "r"(65535u), "r"(cp)
                    : "memory");
                rp += 65536u;
                cp += 65536u;
            }
            if (rem > 0u) {
                asm volatile(
                    "{\n"
                    "    activation.hf = mxmem(%0, %1):deep\n"
                    "    weight.hf = mxmem(%2, %1)\n"
                    "}\n"
                    :
                    : "r"(rp), "r"(rem_range), "r"(cp)
                    : "memory");
            }
            asm volatile("mxmem(%0, %1):after.hf = acc\n"
                         :
                         : "r"(out_tile), "r"(0u)
                         : "memory");
            col_base += dot_bytes;
            out_tile += SC3_F16_TILE_BYTES;
        }
    }
    sc3_syncht();
}

/* ===== Context & Pipeline State ===== */
struct sc3_hmx_prefill {
    unsigned int    rctx;
    uint8_t        *vtcm_base;
    size_t          vtcm_size;
    int             owns_rctx;
    int             vtcm_cached_acquired;
    int             hmx_powered;
    int             prio;
    uint32_t        n_hvx;

    void           *dma_raw;
    sc3_dma_ring_t *dma_q;
    void           *hmx_stack;
    void           *hvx_stacks[SC3_MAX_NHVX];

#ifdef SC3_M5_HMX_RESIDENT
    /* Stage-2 resident state (heap/ctx only, zero new VTCM). */
    void           *res_pipe;        /* sc3_pipe_t* while chunk-resident */
    qurt_thread_t   res_hmx_tid;
    qurt_thread_t   res_hvx_tids[SC3_MAX_NHVX];
    void           *res_hvx_args_mem; /* sc3_hvx_arg_t[SC3_MAX_NHVX] */
    int             res_hmx_started;
    uint32_t        res_hvx_started;
    uint32_t        res_wakes;
#endif
};

typedef struct {
    sc3_hmx_prefill_t *ctx;
    uint32_t mode, tile_bytes, strip_bytes;
    uint32_t M, N, K, reps;
    uint32_t m_tiles, n_tiles, k_tiles;
    uint32_t n_chunk_tiles, n_chunks;
    uint32_t n_hvx;

#ifdef SC3_ALL_FORMATS
    const float *row_mul; /* a factor per row of W, or NULL */
#endif
    uint8_t *scales_vtcm;
    uint8_t *a_raw_vtcm[2];
    uint8_t *a_vtcm;
    uint8_t *w_m734_vtcm[2];
    uint8_t *w_f16_vtcm[2];
    uint8_t *c_vtcm[2];
    uint8_t *c_raw_vtcm[2];

    _Alignas(128) atomic_uint cnt_act_dma_done;
    _Alignas(128) atomic_uint cnt_act_prep_done;
    _Alignas(128) atomic_uint cnt_dma_w_done;
    _Alignas(128) atomic_uint cnt_deq_done;
    _Alignas(128) atomic_uint cnt_hmx_done;
    _Alignas(128) atomic_uint cnt_unpack_done;
    _Alignas(128) atomic_uint cnt_dma_c_done;

    _Alignas(128) atomic_uint rep_gen;
    _Alignas(128) atomic_uint rep_stop;
    _Alignas(128) atomic_uint hvx_rep_done;
    _Alignas(128) atomic_uint hmx_rep_done;

    _Alignas(128) atomic_uint hvx_job_gen;
    _Alignas(128) atomic_uint hvx_done_cnt;
    uint32_t hvx_job_kind;
    uint32_t hvx_job_arg;

    int32_t  hmx_lock_rc;
    int32_t  used_qurt_lock;
    int32_t  qurt_lock_rc;
#ifdef SC3_M5_HMX_RESIDENT
    /* Stage-2 park state (pool form, HMX-owned semaphores). */
    uint32_t    res_mode;
    qurt_sem_t  res_sem_hvx[SC3_MAX_NHVX];
    qurt_sem_t  res_sem_hmx;
    atomic_uint res_wake_gen;
    atomic_uint res_park_req;
    atomic_uint res_stop;
    atomic_uint res_ready_cnt;
    atomic_uint res_parked_cnt;
    atomic_uint res_lock_fail_hvx;
    atomic_uint res_lock_fail_hmx;
    uint32_t    res_next_gen;
#endif
    uint64_t ticks_act_prep;
    uint64_t ticks_dequant;
    uint64_t ticks_hmx;
    uint64_t ticks_out_pack;
} sc3_pipe_t;

typedef struct {
    sc3_pipe_t *p;
    uint32_t    tid;
} sc3_hvx_arg_t;

static inline uint32_t sc3_chunk_nc(const sc3_pipe_t *p, uint32_t c) {
    uint32_t start = c * p->n_chunk_tiles;
    uint32_t rem   = p->n_tiles - start;
    return (rem < p->n_chunk_tiles) ? rem : p->n_chunk_tiles;
}

static void sc3_hvx_exec_job(sc3_pipe_t *p, uint32_t tid, uint32_t kind, uint32_t arg) {
    if (kind == SC3_HVX_JOB_ACT) {
        const uint32_t mt = arg;
        const uint32_t r0 = mt * 32u;
        const uint32_t valid_rows = (p->M > r0) ? ((p->M - r0 < 32u) ? (p->M - r0) : 32u) : 0u;
        __fp16 *dst = (__fp16 *) (p->a_vtcm + (size_t) mt * p->k_tiles * SC3_F16_TILE_BYTES);
        const __fp16 *src = (const __fp16 *) p->a_raw_vtcm[mt & 1u];
        sc3_interleave_act_strip(dst, src, valid_rows, p->K, tid, p->n_hvx);
        sc3_syncht();
    } else if (kind == SC3_HVX_JOB_DEQUANT) {
        const uint32_t c = arg;
        const uint32_t nc = sc3_chunk_nc(p, c);
        if (p->mode == SC3_HMX_MODE_734) {
            const uint32_t tot_pairs = nc * (p->k_tiles >> 1);
            const uint32_t per = (tot_pairs + p->n_hvx - 1u) / p->n_hvx;
            const uint32_t p0 = tid * per;
            uint32_t p1 = p0 + per;
            if (p1 > tot_pairs) p1 = tot_pairs;
            if (p0 < tot_pairs) {
                sc3_dequant_m734_pairs(p->w_m734_vtcm[c & 1u],
                                       (__fp16 *) p->w_f16_vtcm[c & 1u],
                                       p->k_tiles, p0, p1);
                sc3_syncht();
            }
#ifdef SC3_ALL_FORMATS
        } else if (p->mode != SC3_HMX_MODE_735 && p->mode != SC3_HMX_MODE_754) { /* any other format: 8 tiles at a time */
            const uint32_t tot = nc * (p->k_tiles >> 3), per = (tot + p->n_hvx - 1u) / p->n_hvx, q0 = tid * per, q1 = q0 + per < tot ? q0 + per : tot;
            if (q0 < tot) {
                sc3_qk_tiles_f16(p->mode, p->w_m734_vtcm[c & 1u], p->K, p->row_mul ? p->row_mul + (size_t) c * p->n_chunk_tiles * 32u : NULL, q0, q1, p->w_f16_vtcm[c & 1u]);
                sc3_syncht();
            }
#endif
        } else {
            const uint32_t tot_tiles = nc * p->k_tiles;
            const uint32_t per = (tot_tiles + p->n_hvx - 1u) / p->n_hvx;
            const uint32_t t0 = tid * per;
            uint32_t t1 = t0 + per;
            if (t1 > tot_tiles) t1 = tot_tiles;
            if (t0 < tot_tiles) {
#ifdef SC3_ALL_FORMATS
                if (p->mode == SC3_HMX_MODE_754)
                    sc3_dequant_m754_tiles(p->w_m734_vtcm[c & 1u], (__fp16 *) p->w_f16_vtcm[c & 1u], t0, t1);
                else
#endif
                sc3_dequant_m735_tiles(p->w_m734_vtcm[c & 1u],
                                       (__fp16 *) p->w_f16_vtcm[c & 1u],
                                       t0, t1);
                sc3_syncht();
            }
        }
    } else if (kind == SC3_HVX_JOB_UNPACK) {
        const uint32_t c = arg;
        const uint32_t nc = sc3_chunk_nc(p, c);
        sc3_unpack_out_chunk_mt((__fp16 *) p->c_raw_vtcm[c & 1u],
                                (const __fp16 *) p->c_vtcm[c & 1u],
                                p->M, p->m_tiles, nc, tid, p->n_hvx);
        sc3_syncht();
    }
}

static inline void sc3_hvx_dispatch(sc3_pipe_t *p, uint32_t *local_gen, uint32_t kind, uint32_t arg) {
    p->hvx_job_kind = kind;
    p->hvx_job_arg  = arg;
    atomic_store_explicit(&p->hvx_done_cnt, 0u, memory_order_relaxed);
    uint32_t next_gen = (*local_gen) + 1u;
    *local_gen = next_gen;
    atomic_store_explicit(&p->hvx_job_gen, next_gen, memory_order_release);

    if (kind == SC3_HVX_JOB_STOP) {
        return;
    }

    sc3_hvx_exec_job(p, 0u, kind, arg);
    atomic_fetch_add_explicit(&p->hvx_done_cnt, 1u, memory_order_acq_rel);
    while (atomic_load_explicit(&p->hvx_done_cnt, memory_order_acquire) < p->n_hvx) {
        if (atomic_load_explicit(&p->hvx_rep_done, memory_order_acquire) == 0xFFFFFFFFu) {
            break;
        }
        sc3_hex_pause();
    }
}

#ifdef SC3_M5_HMX_RESIDENT
/* Stage-2 resident HVX worker (semaphore-park form): parked =
 * semaphore-sleeping with HVX unlocked; wake = generation publish,
 * relock, generation recheck before any job. The leader rep body and
 * worker job dispatch are the verbatim existing logic; only the
 * wait/park discipline around rep_gen/hvx_job_gen changes. */
static void sc3_res_hvx_worker(sc3_hvx_arg_t *ha) {
    sc3_pipe_t *p = ha->p;
    const uint32_t tid = ha->tid;
    uint32_t my_wake = 0u;
    uint32_t my_rep = 0u;
    uint32_t local_gen = 0u;
    for (;;) {
        atomic_fetch_add_explicit(&p->res_parked_cnt, 1u, memory_order_release);
        while (!atomic_load_explicit(&p->res_stop, memory_order_acquire) &&
               atomic_load_explicit(&p->res_wake_gen, memory_order_acquire) == my_wake) {
            (void)qurt_sem_down_timed(&p->res_sem_hvx[tid], 10000u);
        }
        if (atomic_load_explicit(&p->res_stop, memory_order_acquire)) return;
        my_wake = atomic_load_explicit(&p->res_wake_gen, memory_order_acquire);
        int lrc = qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (lrc != 0) {
            atomic_fetch_add_explicit(&p->res_lock_fail_hvx, 1u, memory_order_release);
            atomic_store_explicit(&p->hvx_rep_done, 0xFFFFFFFFu, memory_order_release);
            continue; /* re-park unlocked (counts this epoch's park) */
        }
        atomic_fetch_add_explicit(&p->res_ready_cnt, 1u, memory_order_release);
        if (tid == 0u) {
            while (!atomic_load_explicit(&p->res_park_req, memory_order_acquire) &&
                   !atomic_load_explicit(&p->res_stop, memory_order_acquire)) {
                if (atomic_load_explicit(&p->rep_gen, memory_order_acquire) > my_rep) {
                    my_rep++;
                    for (uint32_t mt = 0; mt < p->m_tiles; mt++) {
                        while (atomic_load_explicit(&p->cnt_act_dma_done, memory_order_acquire) <= mt) {
                            sc3_hex_pause();
                        }
                        uint64_t t0 = HAP_perf_get_qtimer_count();
                        sc3_hvx_dispatch(p, &local_gen, SC3_HVX_JOB_ACT, mt);
                        p->ticks_act_prep += HAP_perf_get_qtimer_count() - t0;
                        atomic_store_explicit(&p->cnt_act_prep_done, mt + 1u, memory_order_release);
                    }
                    uint32_t d = 0u, u = 0u;
                    while (d < p->n_chunks || u < p->n_chunks) {
                        bool did = false;
                        if (u < p->n_chunks &&
                            atomic_load_explicit(&p->cnt_hmx_done, memory_order_acquire) > u &&
                            (u < 2u || atomic_load_explicit(&p->cnt_dma_c_done, memory_order_acquire) > u - 2u)) {
                            uint64_t t0 = HAP_perf_get_qtimer_count();
                            sc3_hvx_dispatch(p, &local_gen, SC3_HVX_JOB_UNPACK, u);
                            p->ticks_out_pack += HAP_perf_get_qtimer_count() - t0;
                            u++;
                            atomic_store_explicit(&p->cnt_unpack_done, u, memory_order_release);
                            did = true;
                        } else if (d < p->n_chunks &&
                                   atomic_load_explicit(&p->cnt_dma_w_done, memory_order_acquire) > d &&
                                   (d < 2u || atomic_load_explicit(&p->cnt_hmx_done, memory_order_acquire) > d - 2u)) {
                            uint64_t t0 = HAP_perf_get_qtimer_count();
                            sc3_hvx_dispatch(p, &local_gen, SC3_HVX_JOB_DEQUANT, d);
                            p->ticks_dequant += HAP_perf_get_qtimer_count() - t0;
                            d++;
                            atomic_store_explicit(&p->cnt_deq_done, d, memory_order_release);
                            did = true;
                        }
                        if (!did) {
                            sc3_hex_pause();
                        }
                    }
                    atomic_store_explicit(&p->hvx_rep_done, my_rep, memory_order_release);
                } else {
                    sc3_hex_pause();
                }
            }
        } else {
            while (!atomic_load_explicit(&p->res_park_req, memory_order_acquire) &&
                   !atomic_load_explicit(&p->res_stop, memory_order_acquire)) {
                if (atomic_load_explicit(&p->hvx_job_gen, memory_order_acquire) != local_gen) {
                    local_gen++;
                    uint32_t kind = p->hvx_job_kind;
                    uint32_t jarg = p->hvx_job_arg;
                    if (kind == SC3_HVX_JOB_STOP) break;
                    sc3_hvx_exec_job(p, tid, kind, jarg);
                    atomic_fetch_add_explicit(&p->hvx_done_cnt, 1u, memory_order_acq_rel);
                } else {
                    sc3_hex_pause();
                }
            }
        }
        (void)qurt_hvx_unlock();
        if (atomic_load_explicit(&p->res_stop, memory_order_acquire)) return;
    }
}
#endif /* SC3_M5_HMX_RESIDENT */

static void sc3_hvx_worker_fn(void *arg) {
    sc3_hvx_arg_t *ha = (sc3_hvx_arg_t *) arg;
    sc3_pipe_t *p = ha->p;
    const uint32_t tid = ha->tid;

#ifdef SC3_M5_HMX_RESIDENT
    if (p->res_mode) { sc3_res_hvx_worker(ha); return; }
#endif
    int lrc = qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (lrc != 0) {
        FARF(ERROR, "sc3_hmx: tid=%u qurt_hvx_lock failed rc=%d", tid, lrc);
        atomic_store_explicit(&p->hvx_rep_done, 0xFFFFFFFFu, memory_order_release);
        return;
    }

    if (tid == 0u) {
        uint32_t my_rep = 0u;
        uint32_t local_gen = 0u;
        while (1) {
            while (1) {
                if (atomic_load_explicit(&p->rep_stop, memory_order_acquire)) {
                    sc3_hvx_dispatch(p, &local_gen, SC3_HVX_JOB_STOP, 0u);
                    qurt_hvx_unlock();
                    return;
                }
                if (atomic_load_explicit(&p->rep_gen, memory_order_acquire) > my_rep) {
                    my_rep++;
                    break;
                }
                sc3_hex_pause();
            }

            /* 1. Activation interleave overlapped with A DMA */
            for (uint32_t mt = 0; mt < p->m_tiles; mt++) {
                while (atomic_load_explicit(&p->cnt_act_dma_done, memory_order_acquire) <= mt) {
                    sc3_hex_pause();
                }
                uint64_t t0 = HAP_perf_get_qtimer_count();
                sc3_hvx_dispatch(p, &local_gen, SC3_HVX_JOB_ACT, mt);
                p->ticks_act_prep += HAP_perf_get_qtimer_count() - t0;
                atomic_store_explicit(&p->cnt_act_prep_done, mt + 1u, memory_order_release);
            }

            /* 2. Pipelined dequant + output unpack (prioritize unpack to free C_vtcm for HMX) */
            uint32_t d = 0u, u = 0u;
            while (d < p->n_chunks || u < p->n_chunks) {
                bool did = false;
                if (u < p->n_chunks &&
                    atomic_load_explicit(&p->cnt_hmx_done, memory_order_acquire) > u &&
                    (u < 2u || atomic_load_explicit(&p->cnt_dma_c_done, memory_order_acquire) > u - 2u)) {
                    uint64_t t0 = HAP_perf_get_qtimer_count();
                    sc3_hvx_dispatch(p, &local_gen, SC3_HVX_JOB_UNPACK, u);
                    p->ticks_out_pack += HAP_perf_get_qtimer_count() - t0;
                    u++;
                    atomic_store_explicit(&p->cnt_unpack_done, u, memory_order_release);
                    did = true;
                } else if (d < p->n_chunks &&
                           atomic_load_explicit(&p->cnt_dma_w_done, memory_order_acquire) > d &&
                           (d < 2u || atomic_load_explicit(&p->cnt_hmx_done, memory_order_acquire) > d - 2u)) {
                    uint64_t t0 = HAP_perf_get_qtimer_count();
                    sc3_hvx_dispatch(p, &local_gen, SC3_HVX_JOB_DEQUANT, d);
                    p->ticks_dequant += HAP_perf_get_qtimer_count() - t0;
                    d++;
                    atomic_store_explicit(&p->cnt_deq_done, d, memory_order_release);
                    did = true;
                }
                if (!did) {
                    sc3_hex_pause();
                }
            }

            atomic_store_explicit(&p->hvx_rep_done, my_rep, memory_order_release);
        }
    } else {
        uint32_t local_gen = 0u;
        while (1) {
            while (atomic_load_explicit(&p->hvx_job_gen, memory_order_acquire) == local_gen) {
                sc3_hex_pause();
            }
            local_gen++;
            uint32_t kind = p->hvx_job_kind;
            uint32_t jarg = p->hvx_job_arg;
            if (kind == SC3_HVX_JOB_STOP) {
                break;
            }
            sc3_hvx_exec_job(p, tid, kind, jarg);
            atomic_fetch_add_explicit(&p->hvx_done_cnt, 1u, memory_order_acq_rel);
        }
        qurt_hvx_unlock();
    }
}

#ifdef SC3_M5_HMX_RESIDENT
/* Stage-2 resident HMX thread: parked = semaphore-sleeping with HMX
 * unlocked; wake = generation recheck, relock (HAP, qurt fallback
 * exactly as the existing path), ready signal. */
static void sc3_res_hmx_worker(sc3_pipe_t *p) {
    uint32_t my_wake = 0u;
    uint32_t my_rep = 0u;
    for (;;) {
        atomic_fetch_add_explicit(&p->res_parked_cnt, 1u, memory_order_release);
        while (!atomic_load_explicit(&p->res_stop, memory_order_acquire) &&
               atomic_load_explicit(&p->res_wake_gen, memory_order_acquire) == my_wake) {
            (void)qurt_sem_down_timed(&p->res_sem_hmx, 10000u);
        }
        if (atomic_load_explicit(&p->res_stop, memory_order_acquire)) return;
        my_wake = atomic_load_explicit(&p->res_wake_gen, memory_order_acquire);
        int used_qurt = 0;
        int rc = HAP_compute_res_hmx_lock(p->ctx->rctx);
        p->hmx_lock_rc = rc;
        if (rc != 0) {
            int qrc = -404;
            if (qurt_hmx_lock && qurt_hmx_unlock) {
                qrc = qurt_hmx_lock();
            }
            p->qurt_lock_rc = qrc;
            if (qrc != 0) {
                atomic_fetch_add_explicit(&p->res_lock_fail_hmx, 1u, memory_order_release);
                atomic_store_explicit(&p->hmx_rep_done, 0xFFFFFFFFu, memory_order_release);
                continue; /* re-park unlocked */
            }
            used_qurt = 1;
        }
        p->used_qurt_lock = used_qurt;
        atomic_fetch_add_explicit(&p->res_ready_cnt, 1u, memory_order_release);
        while (!atomic_load_explicit(&p->res_park_req, memory_order_acquire) &&
               !atomic_load_explicit(&p->res_stop, memory_order_acquire)) {
            if (atomic_load_explicit(&p->rep_gen, memory_order_acquire) > my_rep) {
                my_rep++;
                for (uint32_t h = 0u; h < p->n_chunks; h++) {
                    while (atomic_load_explicit(&p->cnt_deq_done, memory_order_acquire) <= h ||
                           (h >= 2u && atomic_load_explicit(&p->cnt_unpack_done, memory_order_acquire) <= h - 2u)) {
                        sc3_hex_pause();
                    }
                    const uint32_t nc = sc3_chunk_nc(p, h);
                    uint64_t t0 = HAP_perf_get_qtimer_count();
                    sc3_hmx_dot_chunk(p->c_vtcm[h & 1u],
                                      p->a_vtcm,
                                      p->w_f16_vtcm[h & 1u],
                                      p->scales_vtcm,
                                      p->m_tiles, nc, p->k_tiles);
                    p->ticks_hmx += HAP_perf_get_qtimer_count() - t0;
                    atomic_store_explicit(&p->cnt_hmx_done, h + 1u, memory_order_release);
                }
                atomic_store_explicit(&p->hmx_rep_done, my_rep, memory_order_release);
            } else {
                sc3_hex_pause();
            }
        }
        if (used_qurt) qurt_hmx_unlock();
        else HAP_compute_res_hmx_unlock(p->ctx->rctx);
        if (atomic_load_explicit(&p->res_stop, memory_order_acquire)) return;
    }
}
#endif /* SC3_M5_HMX_RESIDENT */

/* Dedicated HMX thread -- NEVER holds HVX lock (qurt_hmx.h). */
static void sc3_hmx_pipe_fn(void *arg) {
    sc3_pipe_t *p = (sc3_pipe_t *) arg;
#ifdef SC3_M5_HMX_RESIDENT
    if (p->res_mode) { sc3_res_hmx_worker(p); return; }
#endif
    p->used_qurt_lock = 0;
    p->qurt_lock_rc = -1;

    int rc = HAP_compute_res_hmx_lock(p->ctx->rctx);
    p->hmx_lock_rc = rc;
    if (rc != 0) {
        int qrc = -404;
        if (qurt_hmx_lock && qurt_hmx_unlock) {
            qrc = qurt_hmx_lock();
        }
        p->qurt_lock_rc = qrc;
        if (qrc != 0) {
            FARF(ERROR, "sc3_hmx: HMX lock failed hmx_rc=%d qurt_rc=%d", rc, qrc);
            atomic_store_explicit(&p->hmx_rep_done, 0xFFFFFFFFu, memory_order_release);
            return;
        }
        p->used_qurt_lock = 1;
    }

    uint32_t my_rep = 0u;
    while (1) {
        while (1) {
            if (atomic_load_explicit(&p->rep_stop, memory_order_acquire)) {
                if (p->used_qurt_lock) qurt_hmx_unlock();
                else HAP_compute_res_hmx_unlock(p->ctx->rctx);
                return;
            }
            if (atomic_load_explicit(&p->rep_gen, memory_order_acquire) > my_rep) {
                my_rep++;
                break;
            }
            sc3_hex_pause();
        }

        for (uint32_t h = 0u; h < p->n_chunks; h++) {
            while (atomic_load_explicit(&p->cnt_deq_done, memory_order_acquire) <= h ||
                   (h >= 2u && atomic_load_explicit(&p->cnt_unpack_done, memory_order_acquire) <= h - 2u)) {
                sc3_hex_pause();
            }
            const uint32_t nc = sc3_chunk_nc(p, h);
            uint64_t t0 = HAP_perf_get_qtimer_count();
            sc3_hmx_dot_chunk(p->c_vtcm[h & 1u],
                              p->a_vtcm,
                              p->w_f16_vtcm[h & 1u],
                              p->scales_vtcm,
                              p->m_tiles, nc, p->k_tiles);
            p->ticks_hmx += HAP_perf_get_qtimer_count() - t0;
            atomic_store_explicit(&p->cnt_hmx_done, h + 1u, memory_order_release);
        }

        atomic_store_explicit(&p->hmx_rep_done, my_rep, memory_order_release);
    }
}

static unsigned int sc3_query_vtcm_size(void) {
    unsigned int vtcm_size = SC3_HMX_VTCM_DEFAULT;
    unsigned int vtcm_avail = 0;
    compute_res_vtcm_page_t total_layout, avail_layout;
    memset(&total_layout, 0, sizeof(total_layout));
    memset(&avail_layout, 0, sizeof(avail_layout));
    int rc = HAP_compute_res_query_VTCM(0, &vtcm_size, &total_layout, &vtcm_avail, &avail_layout);
    if (rc != 0 || vtcm_size == 0) {
        vtcm_size = SC3_HMX_VTCM_DEFAULT;
    }
    return vtcm_size;
}

int sc3_hmx_prefill_init(sc3_hmx_prefill_t **out_ctx,
                         const sc3_hmx_prefill_cfg_t *cfg) {
    if (!out_ctx) return AEE_EBADPARM;
    *out_ctx = NULL;

    sc3_hmx_prefill_t *ctx = (sc3_hmx_prefill_t *) calloc(1, sizeof(*ctx));
    if (!ctx) return AEE_ENOMEMORY;

    int prio = (cfg && cfg->thread_prio > 0) ? cfg->thread_prio : qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) prio = 1;
    if (prio > SC3_QURT_LOWEST_PRIO) prio = SC3_QURT_LOWEST_PRIO;
    ctx->prio = prio;

    uint32_t hw_nhvx = (uint32_t) ((qurt_hvx_get_units() >> 8) & 0xFF);
    qurt_sysenv_max_hthreads_t mhwt;
    memset(&mhwt, 0, sizeof(mhwt));
    uint32_t hw_nth = 6u;
    if (qurt_sysenv_get_max_hw_threads(&mhwt) == QURT_EOK && mhwt.max_hthreads > 0) {
        hw_nth = (uint32_t) mhwt.max_hthreads;
    }
    if (hw_nhvx == 0u) hw_nhvx = 4u;
    uint32_t n_hvx = (cfg && cfg->n_hvx_threads > 0u) ? cfg->n_hvx_threads : hw_nhvx;
    if (n_hvx > hw_nhvx) n_hvx = hw_nhvx;
    if (n_hvx > SC3_MAX_NHVX) n_hvx = SC3_MAX_NHVX;
    if (hw_nth > 2u && n_hvx > hw_nth - 2u) n_hvx = hw_nth - 2u;
    if (n_hvx == 0u) n_hvx = 1u;
    ctx->n_hvx = n_hvx;

    if (cfg && cfg->rctx != 0u && cfg->vtcm_base != NULL && cfg->vtcm_size > 0u) {
        if (cfg->vtcm_size < 256u * 1024u) {
            free(ctx);
            return AEE_EBADPARM;
        }
        ctx->rctx      = cfg->rctx;
        ctx->vtcm_base = cfg->vtcm_base;
        ctx->vtcm_size = cfg->vtcm_size;
        ctx->owns_rctx = 0;
    } else {
        ctx->owns_rctx = 1;
        if (!cfg || cfg->manage_power) {
            HAP_power_request_t req;
            memset(&req, 0, sizeof(req));
            req.type                 = HAP_power_set_HMX_v2;
            req.hmx_v2.set_power     = TRUE;
            req.hmx_v2.power_up      = TRUE;
            req.hmx_v2.set_clock     = TRUE;
            req.hmx_v2.min_corner    = HAP_DCVS_EXP_VCORNER_MAX;
            req.hmx_v2.max_corner    = HAP_DCVS_EXP_VCORNER_MAX;
            req.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
            req.hmx_v2.perf_mode     = HAP_CLK_PERF_HIGH;
            int err = HAP_power_set((void *) ctx, &req);
            if (err != 0) {
                sc3_hmx_prefill_fini(ctx);
                return err;
            }
            ctx->hmx_powered = 1;
        }

        unsigned int vtcm_size = sc3_query_vtcm_size();
        compute_res_attr_t attr;
        HAP_compute_res_attr_init(&attr);
        HAP_compute_res_attr_set_serialize(&attr, 0);
        HAP_compute_res_attr_set_cache_mode(&attr, 1);
        HAP_compute_res_attr_set_vtcm_param_v2(&attr, vtcm_size, vtcm_size, vtcm_size);
        HAP_compute_res_attr_set_hmx_param(&attr, 1);

        unsigned int rctx = HAP_compute_res_acquire(&attr, 1000000u);
        if (!rctx) {
            sc3_hmx_prefill_fini(ctx);
            return AEE_ENOMEMORY;
        }
        ctx->rctx = rctx;

        void *vtcm_ptr = NULL;
        unsigned int got_size = 0;
        int err = HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vtcm_ptr, &got_size);
        if (err != 0 || !vtcm_ptr || got_size < 256u * 1024u) {
            sc3_hmx_prefill_fini(ctx);
            return AEE_ENOMEMORY;
        }

        err = HAP_compute_res_acquire_cached(rctx, SC3_HMX_TIMEOUT_US);
        if (err != 0) {
            sc3_hmx_prefill_fini(ctx);
            return err;
        }
        ctx->vtcm_cached_acquired = 1;
        ctx->vtcm_base = (uint8_t *) vtcm_ptr;
        ctx->vtcm_size = (size_t) got_size;
    }

    ctx->dma_q = sc3_dma_ring_create(SC3_DMA_RING_CAP, &ctx->dma_raw);
    if (!ctx->dma_q) {
        sc3_hmx_prefill_fini(ctx);
        return AEE_ENOMEMORY;
    }

    ctx->hmx_stack = memalign(128u, SC3_HMX_STACK_SIZE);
    if (!ctx->hmx_stack) {
        sc3_hmx_prefill_fini(ctx);
        return AEE_ENOMEMORY;
    }
    memset(ctx->hmx_stack, 0, SC3_HMX_STACK_SIZE);

    for (uint32_t i = 0u; i < ctx->n_hvx; i++) {
        ctx->hvx_stacks[i] = memalign(128u, SC3_HVX_STACK_SIZE);
        if (!ctx->hvx_stacks[i]) {
            sc3_hmx_prefill_fini(ctx);
            return AEE_ENOMEMORY;
        }
        memset(ctx->hvx_stacks[i], 0, SC3_HVX_STACK_SIZE);
    }

    *out_ctx = ctx;
    return AEE_SUCCESS;
}

#ifdef SC3_M5_HMX_RESIDENT
int sc3_hmx_resident_end(sc3_hmx_prefill_t *ctx);
#endif

void sc3_hmx_prefill_fini(sc3_hmx_prefill_t *ctx) {
    if (!ctx) return;
#ifdef SC3_M5_HMX_RESIDENT
    /* Backstop: never free stacks/pipe under live resident threads. */
    if (ctx->res_pipe) (void)sc3_hmx_resident_end(ctx);
#endif

    free(ctx->hmx_stack);
    for (uint32_t i = 0u; i < SC3_MAX_NHVX; i++) {
        free(ctx->hvx_stacks[i]);
    }
    free(ctx->dma_raw);

    if (ctx->owns_rctx) {
        if (ctx->rctx) {
            if (ctx->vtcm_cached_acquired) {
                HAP_compute_res_release_cached(ctx->rctx);
                ctx->vtcm_cached_acquired = 0;
            }
            HAP_compute_res_release(ctx->rctx);
            ctx->rctx = 0;
        }
        if (ctx->hmx_powered) {
            HAP_power_request_t req;
            memset(&req, 0, sizeof(req));
            req.type = HAP_power_set_HMX_v2;
            req.hmx_v2.set_power = TRUE;
            req.hmx_v2.power_up = FALSE;
            HAP_power_set((void *) ctx, &req);
            ctx->hmx_powered = 0;
        }
    }
    free(ctx);
}

typedef struct {
    uint32_t    mode;
    uint32_t    tile_bytes;
    uint32_t    strip_bytes;
    uint32_t    M, N, K;
    uint32_t    m_tiles, n_tiles, k_tiles;
    uint32_t    n_chunk_tiles, n_chunks;
    const void *W;
    const void *A_f16;
    void       *C_f16;

    uint8_t *scales_vtcm;
    uint8_t *a_raw_vtcm[2];
    uint8_t *a_vtcm;
    uint8_t *w_vtcm[2];
    uint8_t *w_f16_vtcm[2];
    uint8_t *c_vtcm[2];
    uint8_t *c_raw_vtcm[2];
} sc3_gemm_plan_t;

static int sc3_plan_gemm(const sc3_hmx_prefill_t *ctx,
                         uint32_t mode,
                         uint32_t M,
                         uint32_t N,
                         uint32_t K,
                         const void *W,
                         const void *A_f16,
                         void *C_f16,
                         sc3_gemm_plan_t *out) {
    if (!ctx || !W || !A_f16 || !C_f16 || !out) {
        return AEE_EBADPARM;
    }
    uint32_t tile_bytes = 0u;
    if (mode == SC3_HMX_MODE_734) {
        /* mode 734 requires nth=8 strips (N%256==0) and even nkt (K%64==0)
         * for pair-interleaved FP16 scales. */
        if (M == 0u || M > 256u || N < 256u || (N & 255u) != 0u ||
            K < 64u || (K & 63u) != 0u) {
            return AEE_EBADPARM;
        }
        tile_bytes = SC3_M734_TILE_BYTES;
    } else if (mode == SC3_HMX_MODE_735) {
        /* mode 735 (731-class Q4_1) stores 768 B per 32x32 tile contiguously. */
        if (M == 0u || M > 256u || N < 256u || (N & 255u) != 0u ||
            K < 32u || (K & 31u) != 0u) {
            return AEE_EBADPARM;
        }
        tile_bytes = SC3_M735_TILE_BYTES;
#ifdef SC3_ALL_FORMATS
    } else if (mode == SC3_HMX_MODE_754) { /* same limits as 735 */
        if (M == 0u || M > 256u || N < 256u || (N & 255u) != 0u || K < 32u || (K & 31u) != 0u) return AEE_EBADPARM;
        tile_bytes = SC3_M754_TILE_BYTES;
    } else if (sc3_qk_tiles_ok(mode, K)) {
        if (M == 0u || M > 256u || N < 256u || (N & 255u) != 0u) return AEE_EBADPARM;
        tile_bytes = sc3_qk_tile_bytes(mode);
#endif
    } else {
        return AEE_EBADPARM;
    }

    const uint32_t m_tiles     = (M + 31u) / 32u;
    const uint32_t n_tiles     = N / 32u;
    const uint32_t k_tiles     = K / 32u;
    const uint32_t strip_bytes = k_tiles * tile_bytes;

    /* Select N chunk width (tiles) to fit double-buffered VTCM with 2048 B alignment */
    const uintptr_t vtcm_end = (uintptr_t) ctx->vtcm_base + ctx->vtcm_size;
    uint32_t n_chunk_tiles = (n_tiles <= 8u) ? 4u : 8u;
    if (n_chunk_tiles > n_tiles) n_chunk_tiles = n_tiles;

    uintptr_t cur = 0;
    uintptr_t scl_addr = 0, a_raw0 = 0, a_raw1 = 0, a_addr = 0;
    uintptr_t w_0 = 0, w_1 = 0, w_f16_0 = 0, w_f16_1 = 0;
    uintptr_t c_v0 = 0, c_v1 = 0, c_r0 = 0, c_r1 = 0;

    while (1) {
        cur = sc3_align_up((uintptr_t) ctx->vtcm_base, 2048u);
        scl_addr = cur;
        cur = sc3_align_up(cur + 256u, 2048u);

        size_t a_raw_sz  = (size_t) 32u * K * 2u;
        size_t a_vtcm_sz = (size_t) m_tiles * k_tiles * SC3_F16_TILE_BYTES;
        size_t w_sz      = (size_t) n_chunk_tiles * strip_bytes;
        size_t w_f16_sz  = (size_t) n_chunk_tiles * k_tiles * SC3_F16_TILE_BYTES;
        size_t c_vtcm_sz = (size_t) m_tiles * n_chunk_tiles * SC3_F16_TILE_BYTES;
        size_t c_raw_sz  = (size_t) m_tiles * 32u * n_chunk_tiles * 32u * 2u;

        a_raw0  = cur; cur = sc3_align_up(cur + a_raw_sz, 2048u);
        a_raw1  = cur; cur = sc3_align_up(cur + a_raw_sz, 2048u);
        a_addr  = cur; cur = sc3_align_up(cur + a_vtcm_sz, 2048u);
        w_0     = cur; cur = sc3_align_up(cur + w_sz, 2048u);
        w_1     = cur; cur = sc3_align_up(cur + w_sz, 2048u);
        w_f16_0 = cur; cur = sc3_align_up(cur + w_f16_sz, 2048u);
        w_f16_1 = cur; cur = sc3_align_up(cur + w_f16_sz, 2048u);
        c_v0    = cur; cur = sc3_align_up(cur + c_vtcm_sz, 2048u);
        c_v1    = cur; cur = sc3_align_up(cur + c_vtcm_sz, 2048u);
        c_r0    = cur; cur = sc3_align_up(cur + c_raw_sz, 2048u);
        c_r1    = cur; cur = sc3_align_up(cur + c_raw_sz, 2048u);

        if (cur <= vtcm_end) break;
        if (n_chunk_tiles <= 2u) {
            FARF(ERROR, "sc3_hmx: VTCM overflow mode=%u M=%u N=%u K=%u need=%zu avail=%zu",
                 mode, M, N, K, (size_t) (cur - (uintptr_t) ctx->vtcm_base), ctx->vtcm_size);
            return AEE_ENOMEMORY;
        }
        n_chunk_tiles = (n_chunk_tiles + 1u) / 2u;
        if ((n_chunk_tiles & 1u) && n_chunk_tiles > 1u) n_chunk_tiles--;
    }

    memset(out, 0, sizeof(*out));
    out->mode          = mode;
    out->tile_bytes    = tile_bytes;
    out->strip_bytes   = strip_bytes;
    out->M             = M;
    out->N             = N;
    out->K             = K;
    out->m_tiles       = m_tiles;
    out->n_tiles       = n_tiles;
    out->k_tiles       = k_tiles;
    out->n_chunk_tiles = n_chunk_tiles;
    out->n_chunks      = (n_tiles + n_chunk_tiles - 1u) / n_chunk_tiles;
    out->W             = W;
    out->A_f16         = A_f16;
    out->C_f16         = C_f16;
    out->scales_vtcm   = (uint8_t *) scl_addr;
    out->a_raw_vtcm[0] = (uint8_t *) a_raw0;
    out->a_raw_vtcm[1] = (uint8_t *) a_raw1;
    out->a_vtcm        = (uint8_t *) a_addr;
    out->w_vtcm[0]     = (uint8_t *) w_0;
    out->w_vtcm[1]     = (uint8_t *) w_1;
    out->w_f16_vtcm[0] = (uint8_t *) w_f16_0;
    out->w_f16_vtcm[1] = (uint8_t *) w_f16_1;
    out->c_vtcm[0]     = (uint8_t *) c_v0;
    out->c_vtcm[1]     = (uint8_t *) c_v1;
    out->c_raw_vtcm[0] = (uint8_t *) c_r0;
    out->c_raw_vtcm[1] = (uint8_t *) c_r1;
    return AEE_SUCCESS;
}

static inline void sc3_apply_plan(sc3_pipe_t *p, const sc3_gemm_plan_t *pl) {
    p->mode           = pl->mode;
#ifdef SC3_ALL_FORMATS
    p->row_mul        = SC3_QK_ROW_SCALED(pl->mode) ? (const float *) ((const uint8_t *) pl->W + (size_t) pl->n_tiles * pl->strip_bytes) : NULL;
#endif
    p->tile_bytes     = pl->tile_bytes;
    p->strip_bytes    = pl->strip_bytes;
    p->M              = pl->M;
    p->N              = pl->N;
    p->K              = pl->K;
    p->m_tiles        = pl->m_tiles;
    p->n_tiles        = pl->n_tiles;
    p->k_tiles        = pl->k_tiles;
    p->n_chunk_tiles  = pl->n_chunk_tiles;
    p->n_chunks       = pl->n_chunks;
    p->scales_vtcm    = pl->scales_vtcm;
    p->a_raw_vtcm[0]  = pl->a_raw_vtcm[0];
    p->a_raw_vtcm[1]  = pl->a_raw_vtcm[1];
    p->a_vtcm         = pl->a_vtcm;
    p->w_m734_vtcm[0] = pl->w_vtcm[0];
    p->w_m734_vtcm[1] = pl->w_vtcm[1];
    p->w_f16_vtcm[0]  = pl->w_f16_vtcm[0];
    p->w_f16_vtcm[1]  = pl->w_f16_vtcm[1];
    p->c_vtcm[0]      = pl->c_vtcm[0];
    p->c_vtcm[1]      = pl->c_vtcm[1];
    p->c_raw_vtcm[0]  = pl->c_raw_vtcm[0];
    p->c_raw_vtcm[1]  = pl->c_raw_vtcm[1];
}

static inline void sc3_init_unit_scales(uint8_t *scales_vtcm) {
    volatile uint32_t *scl_u32 = (volatile uint32_t *) scales_vtcm;
    for (size_t i = 0; i < 32u; i++) scl_u32[i] = 0x00003C00u;
    for (size_t i = 32u; i < 64u; i++) scl_u32[i] = 0x00000000u;
    sc3_syncht();
}

static int sc3_exec_one_rep(sc3_pipe_t *p,
                            sc3_dma_ring_t *dma_q,
                            const sc3_gemm_plan_t *pl,
                            uint32_t gen,
                            uint64_t *dma_wait_accum) {
    int run_err = AEE_SUCCESS;
    const uint8_t *ddr_w = (const uint8_t *) pl->W;
    const uint8_t *ddr_a = (const uint8_t *) pl->A_f16;
    uint8_t *ddr_c       = (uint8_t *) pl->C_f16;
    const uint32_t M            = pl->M;
    const uint32_t a_row_bytes  = pl->K * 2u;
    const uint32_t c_ddr_stride = pl->N * 2u;
    const uint32_t strip_bytes  = pl->strip_bytes;

    atomic_store_explicit(&p->cnt_act_dma_done, 0u, memory_order_relaxed);
    atomic_store_explicit(&p->cnt_act_prep_done, 0u, memory_order_relaxed);
    atomic_store_explicit(&p->cnt_dma_w_done, 0u, memory_order_relaxed);
    atomic_store_explicit(&p->cnt_deq_done, 0u, memory_order_relaxed);
    atomic_store_explicit(&p->cnt_hmx_done, 0u, memory_order_relaxed);
    atomic_store_explicit(&p->cnt_unpack_done, 0u, memory_order_relaxed);
    atomic_store_explicit(&p->cnt_dma_c_done, 0u, memory_order_relaxed);

    atomic_store_explicit(&p->rep_gen, gen, memory_order_release);

    /* Stage 0: Stream activation strips A (DDR -> a_raw_vtcm[0..1]) */
    uint32_t a_push = 0u, a_pop = 0u;
    while (a_pop < p->m_tiles) {
        uint32_t tag = 0u;
        while (sc3_dma_head_done(dma_q, &tag)) {
            a_pop++;
            atomic_store_explicit(&p->cnt_act_dma_done, a_pop, memory_order_release);
        }
        if (a_push < p->m_tiles && (a_push - a_pop) < 2u &&
            (a_push < 2u || atomic_load_explicit(&p->cnt_act_prep_done, memory_order_acquire) > a_push - 2u)) {
            uint32_t r0 = a_push * 32u;
            uint32_t nrows = (M - r0 < 32u) ? (M - r0) : 32u;
            uint32_t bytes = nrows * a_row_bytes;
            sc3_dma_push2d(dma_q,
                           (sc3_dma_addr_t) (uintptr_t) p->a_raw_vtcm[a_push & 1u],
                           (sc3_dma_addr_t) (uintptr_t) (ddr_a + (size_t) r0 * a_row_bytes),
                           bytes, bytes, bytes, 1u, SC3_DMA_TAG_W);
            a_push++;
        } else if (a_pop < a_push) {
            uint64_t tw0 = HAP_perf_get_qtimer_count();
            sc3_dmpoll();
            *dma_wait_accum += HAP_perf_get_qtimer_count() - tw0;
        } else {
            sc3_hex_pause();
        }
        if (atomic_load_explicit(&p->hmx_rep_done, memory_order_acquire) == 0xFFFFFFFFu ||
            atomic_load_explicit(&p->hvx_rep_done, memory_order_acquire) == 0xFFFFFFFFu) {
            run_err = AEE_EFAILED;
            sc3_dma_wait_all(dma_q);
            return run_err;
        }
    }

    /* Main 3-stage pipeline loop for contiguous mode 734/735 W chunks + C writes */
    uint32_t w_push = 0u, w_pop = 0u;
    uint32_t c_push = 0u, c_pop = 0u;
    while (c_pop < p->n_chunks) {
        bool progressed = false;
        uint32_t tag = 0u;
        while (sc3_dma_head_done(dma_q, &tag)) {
            if (tag == SC3_DMA_TAG_W) {
                w_pop++;
                atomic_store_explicit(&p->cnt_dma_w_done, w_pop, memory_order_release);
            } else if (tag == SC3_DMA_TAG_C) {
                c_pop++;
                atomic_store_explicit(&p->cnt_dma_c_done, c_pop, memory_order_release);
            }
            progressed = true;
        }
        if (c_push < p->n_chunks &&
            sc3_dma_depth(dma_q) + 1u < dma_q->capacity &&
            atomic_load_explicit(&p->cnt_unpack_done, memory_order_acquire) > c_push) {
            uint32_t ct0 = c_push * p->n_chunk_tiles;
            uint32_t nc  = sc3_chunk_nc(p, c_push);
            uint32_t row_bytes = nc * 32u * 2u;
            sc3_dma_push2d(dma_q,
                           (sc3_dma_addr_t) (uintptr_t) (ddr_c + (size_t) ct0 * 32u * 2u),
                           (sc3_dma_addr_t) (uintptr_t) p->c_raw_vtcm[c_push & 1u],
                           row_bytes, row_bytes, c_ddr_stride, M, SC3_DMA_TAG_C);
            c_push++;
            progressed = true;
        }
        if (w_push < p->n_chunks &&
            (w_push - w_pop) < 2u &&
            sc3_dma_depth(dma_q) + 1u < dma_q->capacity &&
            (w_push < 2u || atomic_load_explicit(&p->cnt_deq_done, memory_order_acquire) > w_push - 2u)) {
            uint32_t ct0 = w_push * p->n_chunk_tiles;
            uint32_t nc  = sc3_chunk_nc(p, w_push);
            uint32_t chunk_bytes = nc * strip_bytes;
            sc3_dma_push2d(dma_q,
                           (sc3_dma_addr_t) (uintptr_t) p->w_m734_vtcm[w_push & 1u],
                           (sc3_dma_addr_t) (uintptr_t) (ddr_w + (size_t) ct0 * strip_bytes),
                           chunk_bytes, chunk_bytes, chunk_bytes, 1u,
                           SC3_DMA_TAG_W);
            w_push++;
            progressed = true;
        }
        if (!progressed) {
            if (atomic_load_explicit(&p->hmx_rep_done, memory_order_acquire) == 0xFFFFFFFFu ||
                atomic_load_explicit(&p->hvx_rep_done, memory_order_acquire) == 0xFFFFFFFFu) {
                run_err = AEE_EFAILED;
                sc3_dma_wait_all(dma_q);
                return run_err;
            }
            if (sc3_dma_depth(dma_q) > 0u) {
                uint64_t tw0 = HAP_perf_get_qtimer_count();
                sc3_dmpoll();
                *dma_wait_accum += HAP_perf_get_qtimer_count() - tw0;
            } else {
                sc3_hex_pause();
            }
        }
    }

    while (atomic_load_explicit(&p->hvx_rep_done, memory_order_acquire) < gen) {
        sc3_hex_pause();
    }
    while (atomic_load_explicit(&p->hmx_rep_done, memory_order_acquire) < gen) {
        sc3_hex_pause();
    }
    return AEE_SUCCESS;
}

static int sc3_spawn_workers(sc3_hmx_prefill_t *ctx,
                             sc3_pipe_t *p,
                             qurt_thread_t *hmx_tid,
                             qurt_thread_t hvx_tids[SC3_MAX_NHVX],
                             sc3_hvx_arg_t hvx_args[SC3_MAX_NHVX],
                             int *hmx_started,
                             uint32_t *hvx_started) {
    *hmx_started = 0;
    *hvx_started = 0u;
    int spawn_err = 0;
    {
        qurt_thread_attr_t ta;
        qurt_thread_attr_init(&ta);
        qurt_thread_attr_set_stack_addr(&ta, ctx->hmx_stack);
        qurt_thread_attr_set_stack_size(&ta, SC3_HMX_STACK_SIZE);
        qurt_thread_attr_set_priority(&ta, (unsigned short) ctx->prio);
        qurt_thread_attr_set_name(&ta, "sc3-hmx");
        spawn_err = qurt_thread_create(hmx_tid, &ta, sc3_hmx_pipe_fn, p);
        if (spawn_err == 0) *hmx_started = 1;
    }
    for (uint32_t i = 0u; i < p->n_hvx && !spawn_err; i++) {
        hvx_args[i].p = p;
        hvx_args[i].tid = i;
        qurt_thread_attr_t ta;
        qurt_thread_attr_init(&ta);
        qurt_thread_attr_set_stack_addr(&ta, ctx->hvx_stacks[i]);
        qurt_thread_attr_set_stack_size(&ta, SC3_HVX_STACK_SIZE);
        qurt_thread_attr_set_priority(&ta, (unsigned short) ctx->prio);
        qurt_thread_attr_set_name(&ta, "sc3-hvx");
        spawn_err = qurt_thread_create(&hvx_tids[i], &ta, sc3_hvx_worker_fn, &hvx_args[i]);
        if (spawn_err == 0) (*hvx_started)++;
    }
    return spawn_err;
}

static void sc3_stop_and_join_workers(sc3_pipe_t *p,
                                      qurt_thread_t hmx_tid,
                                      qurt_thread_t hvx_tids[SC3_MAX_NHVX],
                                      int hmx_started,
                                      uint32_t hvx_started) {
    atomic_store_explicit(&p->rep_stop, 1u, memory_order_release);
    if (hmx_started) {
        int st = 0;
        qurt_thread_join(hmx_tid, &st);
    }
    for (uint32_t i = 0u; i < hvx_started; i++) {
        int st = 0;
        qurt_thread_join(hvx_tids[i], &st);
    }
}

static int sc3_hmx_gemm_common(sc3_hmx_prefill_t *ctx,
                               uint32_t mode,
                               uint32_t M,
                               uint32_t N,
                               uint32_t K,
                               const void *W,
                               const void *A_f16,
                               void *C_f16,
                               uint32_t reps,
                               sc3_hmx_prefill_stats_t *stats_out) {
    if (!ctx || reps == 0u) return AEE_EBADPARM;

    sc3_gemm_plan_t pl;
    int err = sc3_plan_gemm(ctx, mode, M, N, K, W, A_f16, C_f16, &pl);
    if (err != AEE_SUCCESS) return err;

    sc3_init_unit_scales(pl.scales_vtcm);

    sc3_dma_ring_t *dma_q = ctx->dma_q;
    sc3_dma_ring_reset(dma_q);

    sc3_pipe_t *p = (sc3_pipe_t *) memalign(128u, sizeof(sc3_pipe_t));
    if (!p) return AEE_ENOMEMORY;
    memset(p, 0, sizeof(*p));

    sc3_apply_plan(p, &pl);
    p->ctx   = ctx;
    p->reps  = reps;
    p->n_hvx = ctx->n_hvx;

    atomic_init(&p->cnt_act_dma_done, 0u);
    atomic_init(&p->cnt_act_prep_done, 0u);
    atomic_init(&p->cnt_dma_w_done, 0u);
    atomic_init(&p->cnt_deq_done, 0u);
    atomic_init(&p->cnt_hmx_done, 0u);
    atomic_init(&p->cnt_unpack_done, 0u);
    atomic_init(&p->cnt_dma_c_done, 0u);
    atomic_init(&p->rep_gen, 0u);
    atomic_init(&p->rep_stop, 0u);
    atomic_init(&p->hvx_rep_done, 0u);
    atomic_init(&p->hmx_rep_done, 0u);
    atomic_init(&p->hvx_job_gen, 0u);
    atomic_init(&p->hvx_done_cnt, 0u);

    qurt_thread_t hmx_tid;
    qurt_thread_t hvx_tids[SC3_MAX_NHVX];
    sc3_hvx_arg_t hvx_args[SC3_MAX_NHVX];
    int hmx_started = 0;
    uint32_t hvx_started = 0u;
#ifdef SC3_HMX_LIFE_PROBE
    uint64_t lp_t0 = HAP_perf_get_qtimer_count();
#endif
    int run_err = sc3_spawn_workers(ctx, p, &hmx_tid, hvx_tids, hvx_args,
                                    &hmx_started, &hvx_started);
#ifdef SC3_HMX_LIFE_PROBE
    uint64_t lp_spawn_ticks = HAP_perf_get_qtimer_count() - lp_t0;
    lp_t0 = HAP_perf_get_qtimer_count();
#endif

    uint64_t t_dma_wait = 0u;
    uint64_t t_total_0 = 0u, t_total_1 = 0u;
    if (!run_err) {
        t_total_0 = HAP_perf_get_qtimer_count();
        for (uint32_t r = 1u; r <= reps; r++) {
            run_err = sc3_exec_one_rep(p, dma_q, &pl, r, &t_dma_wait);
            if (run_err != AEE_SUCCESS) break;
        }
        t_total_1 = HAP_perf_get_qtimer_count();
    }

#ifdef SC3_HMX_LIFE_PROBE
    lp_t0 = HAP_perf_get_qtimer_count();
#endif
    sc3_stop_and_join_workers(p, hmx_tid, hvx_tids, hmx_started, hvx_started);
#ifdef SC3_HMX_LIFE_PROBE
    sc3_hmx_life_probe_add_spawn_join(lp_spawn_ticks,
                                      HAP_perf_get_qtimer_count() - lp_t0);
#endif

    if (stats_out) {
        stats_out->hmx_lock_rc    = p->hmx_lock_rc;
        stats_out->n_hvx_threads  = p->n_hvx;
        stats_out->n_chunk_tiles  = p->n_chunk_tiles;
        stats_out->ticks_total    = (t_total_1 >= t_total_0) ? (t_total_1 - t_total_0) : 0u;
        stats_out->ticks_act_prep = p->ticks_act_prep;
        stats_out->ticks_dma_wait = t_dma_wait;
        stats_out->ticks_dequant  = p->ticks_dequant;
        stats_out->ticks_hmx      = p->ticks_hmx;
        stats_out->ticks_out_pack = p->ticks_out_pack;
    }

    free(p);
    return run_err;
}

int sc3_hmx_gemm_m734(sc3_hmx_prefill_t *ctx,
                      uint32_t M,
                      uint32_t N,
                      uint32_t K,
                      const void *W_m734,
                      const void *A_f16,
                      void *C_f16,
                      uint32_t reps,
                      sc3_hmx_prefill_stats_t *stats_out) {
    return sc3_hmx_gemm_common(ctx, SC3_HMX_MODE_734, M, N, K,
                               W_m734, A_f16, C_f16, reps, stats_out);
}

int sc3_hmx_gemm_m735(sc3_hmx_prefill_t *ctx,
                      uint32_t M,
                      uint32_t N,
                      uint32_t K,
                      const void *W_m735,
                      const void *A_f16,
                      void *C_f16,
                      uint32_t reps,
                      sc3_hmx_prefill_stats_t *stats_out) {
    return sc3_hmx_gemm_common(ctx, SC3_HMX_MODE_735, M, N, K,
                               W_m735, A_f16, C_f16, reps, stats_out);
}

#ifdef SC3_HMX_LIFE_PROBE
/* Dev-only Stage-0 probe accumulators (see sc3_hmx_prefill.h). */
static sc3_hmx_life_probe_t sc3_hmx_life_probe = { .fail_at_proj = -1 };

void sc3_hmx_life_probe_reset(void) {
    memset(&sc3_hmx_life_probe, 0, sizeof(sc3_hmx_life_probe));
    sc3_hmx_life_probe.fail_at_proj = -1; /* NC-H7 inert by default */
}

void sc3_hmx_life_probe_get(sc3_hmx_life_probe_t *out) {
    if (out) *out = sc3_hmx_life_probe;
}

void sc3_hmx_life_probe_add_spawn_join(uint64_t spawn_ticks, uint64_t join_ticks) {
    sc3_hmx_life_probe.spawn_ticks += spawn_ticks;
    sc3_hmx_life_probe.join_ticks += join_ticks;
}

void sc3_hmx_life_probe_set_fail_at(int32_t proj_idx) {
    sc3_hmx_life_probe.fail_at_proj = proj_idx;
}

void sc3_hmx_life_probe_set_poison_after_first(uint32_t on) {
    sc3_hmx_life_probe.poison_after_first = on;
}
#ifdef SC3_M5_HMX_RESIDENT
void sc3_hmx_life_probe_set_res_force_wake_fail_at(uint32_t wake_idx) {
    sc3_hmx_life_probe.res_force_wake_fail_at = wake_idx;
}
void sc3_hmx_life_probe_set_res_skip_scales(uint32_t on) {
    sc3_hmx_life_probe.res_skip_scales = on;
}
#endif /* SC3_M5_HMX_RESIDENT */
#endif /* SC3_HMX_LIFE_PROBE */

int sc3_hmx_prefill_multi_gemm(sc3_hmx_prefill_t *ctx,
                               uint32_t M,
                               const sc3_hmx_prefill_proj_t *projs,
                               uint32_t n_projs,
                               uint32_t reps,
                               sc3_hmx_prefill_stats_t *proj_stats,
                               sc3_hmx_prefill_stats_t *total_stats) {
    if (!ctx || !projs || reps == 0u || n_projs == 0u ||
        n_projs > SC3_HMX_LAYER_NPROJ) return AEE_EBADPARM;

#ifdef SC3_HMX_LIFE_PROBE
    sc3_hmx_life_probe.calls++;
    uint64_t lp_t0 = HAP_perf_get_qtimer_count();
#endif
    sc3_gemm_plan_t plans[SC3_HMX_LAYER_NPROJ];
    for (uint32_t j = 0u; j < n_projs; j++) {
        int err = sc3_plan_gemm(ctx, projs[j].mode, M, projs[j].N, projs[j].K,
                                projs[j].W, projs[j].A_f16, projs[j].C_f16, &plans[j]);
        if (err != AEE_SUCCESS) return err;
    }
#ifdef SC3_HMX_LIFE_PROBE
    sc3_hmx_life_probe.plan_ticks += HAP_perf_get_qtimer_count() - lp_t0;
    lp_t0 = HAP_perf_get_qtimer_count();
#endif

    if (proj_stats) memset(proj_stats, 0, sizeof(sc3_hmx_prefill_stats_t) * n_projs);
    if (total_stats) memset(total_stats, 0, sizeof(*total_stats));

    /* All plans place unit scales at the same aligned start of VTCM */
    sc3_init_unit_scales(plans[0].scales_vtcm);

    sc3_dma_ring_t *dma_q = ctx->dma_q;
    sc3_dma_ring_reset(dma_q);

    sc3_pipe_t *p = (sc3_pipe_t *) memalign(128u, sizeof(sc3_pipe_t));
    if (!p) return AEE_ENOMEMORY;
    memset(p, 0, sizeof(*p));

    sc3_apply_plan(p, &plans[0]);
    p->ctx   = ctx;
    p->reps  = reps * n_projs;
    p->n_hvx = ctx->n_hvx;

    atomic_init(&p->cnt_act_dma_done, 0u);
    atomic_init(&p->cnt_act_prep_done, 0u);
    atomic_init(&p->cnt_dma_w_done, 0u);
    atomic_init(&p->cnt_deq_done, 0u);
    atomic_init(&p->cnt_hmx_done, 0u);
    atomic_init(&p->cnt_unpack_done, 0u);
    atomic_init(&p->cnt_dma_c_done, 0u);
    atomic_init(&p->rep_gen, 0u);
    atomic_init(&p->rep_stop, 0u);
    atomic_init(&p->hvx_rep_done, 0u);
    atomic_init(&p->hmx_rep_done, 0u);
    atomic_init(&p->hvx_job_gen, 0u);
    atomic_init(&p->hvx_done_cnt, 0u);
#ifdef SC3_HMX_LIFE_PROBE
    sc3_hmx_life_probe.setup_ticks += HAP_perf_get_qtimer_count() - lp_t0;
    lp_t0 = HAP_perf_get_qtimer_count();
#endif

    qurt_thread_t hmx_tid;
    qurt_thread_t hvx_tids[SC3_MAX_NHVX];
    sc3_hvx_arg_t hvx_args[SC3_MAX_NHVX];
    int hmx_started = 0;
    uint32_t hvx_started = 0u;
    int run_err = sc3_spawn_workers(ctx, p, &hmx_tid, hvx_tids, hvx_args,
                                    &hmx_started, &hvx_started);
#ifdef SC3_HMX_LIFE_PROBE
    sc3_hmx_life_probe.spawn_ticks += HAP_perf_get_qtimer_count() - lp_t0;
    lp_t0 = HAP_perf_get_qtimer_count();
#endif

    uint64_t t_dma_wait_tot = 0u;
    uint64_t t_act_tot = 0u, t_deq_tot = 0u, t_hmx_tot = 0u, t_out_tot = 0u;
    uint64_t t_total_0 = 0u, t_total_1 = 0u;

    if (!run_err) {
        uint32_t gen = 0u;
        t_total_0 = HAP_perf_get_qtimer_count();
        for (uint32_t r = 0u; r < reps && !run_err; r++) {
            for (uint32_t j = 0u; j < n_projs; j++) {
#ifdef SC3_HMX_LIFE_PROBE
                /* NC-H7 dev-only failure injection (inert unless fail_at
                 * armed by the dev probe harness): fail before this
                 * projection, preserving immediate-break semantics. */
                if (r == 0u && sc3_hmx_life_probe.fail_at_proj >= 0 &&
                    (int32_t)j == sc3_hmx_life_probe.fail_at_proj) {
                    run_err = AEE_EBADPARM;
                    break;
                }
#endif
                gen++;
                /* Workers are parked waiting on rep_gen > my_rep; safe to swap plan. */
                sc3_apply_plan(p, &plans[j]);
                p->ticks_act_prep = 0u;
                p->ticks_dequant  = 0u;
                p->ticks_hmx      = 0u;
                p->ticks_out_pack = 0u;

                uint64_t t_p0 = HAP_perf_get_qtimer_count();
                uint64_t t_dw = 0u;
                run_err = sc3_exec_one_rep(p, dma_q, &plans[j], gen, &t_dw);
                uint64_t t_p1 = HAP_perf_get_qtimer_count();
                if (run_err != AEE_SUCCESS) break;

                t_dma_wait_tot += t_dw;
                t_act_tot += p->ticks_act_prep;
                t_deq_tot += p->ticks_dequant;
                t_hmx_tot += p->ticks_hmx;
                t_out_tot += p->ticks_out_pack;

                if (proj_stats) {
                    proj_stats[j].hmx_lock_rc    = p->hmx_lock_rc;
                    proj_stats[j].n_hvx_threads  = p->n_hvx;
                    proj_stats[j].n_chunk_tiles  = plans[j].n_chunk_tiles;
                    proj_stats[j].ticks_total   += (t_p1 >= t_p0) ? (t_p1 - t_p0) : 0u;
                    proj_stats[j].ticks_act_prep += p->ticks_act_prep;
                    proj_stats[j].ticks_dma_wait += t_dw;
                    proj_stats[j].ticks_dequant  += p->ticks_dequant;
                    proj_stats[j].ticks_hmx      += p->ticks_hmx;
                    proj_stats[j].ticks_out_pack += p->ticks_out_pack;
                }
#ifdef SC3_HMX_LIFE_PROBE
                /* NC-H5 dev-only stale-A poison (inert unless armed by the
                 * dev probe harness): CPU-mutate the shared A in place
                 * after the first projection, WITHOUT any cache flush, so
                 * later projections DMA whatever the flush semantics dictate. */
                if (r == 0u && j == 0u && n_projs > 1u &&
                    sc3_hmx_life_probe.poison_after_first) {
                    uint16_t *pa = (uint16_t *)(uintptr_t)projs[0].A_f16;
                    uint32_t na = M * projs[0].K;
                    for (uint32_t aidx = 0u; aidx < na; aidx++)
                        pa[aidx] = (uint16_t)(pa[aidx] ^ 0xFFFFu);
                }
#endif
            }
        }
        t_total_1 = HAP_perf_get_qtimer_count();
    }

#ifdef SC3_HMX_LIFE_PROBE
    lp_t0 = HAP_perf_get_qtimer_count();
#endif
    sc3_stop_and_join_workers(p, hmx_tid, hvx_tids, hmx_started, hvx_started);
#ifdef SC3_HMX_LIFE_PROBE
    sc3_hmx_life_probe.join_ticks += HAP_perf_get_qtimer_count() - lp_t0;
#endif

    if (total_stats) {
        total_stats->hmx_lock_rc    = p->hmx_lock_rc;
        total_stats->n_hvx_threads  = p->n_hvx;
        total_stats->n_chunk_tiles  = plans[n_projs - 1u].n_chunk_tiles;
        total_stats->ticks_total    = (t_total_1 >= t_total_0) ? (t_total_1 - t_total_0) : 0u;
        total_stats->ticks_act_prep = t_act_tot;
        total_stats->ticks_dma_wait = t_dma_wait_tot;
        total_stats->ticks_dequant  = t_deq_tot;
        total_stats->ticks_hmx      = t_hmx_tot;
        total_stats->ticks_out_pack = t_out_tot;
    }

    free(p);
    return run_err;
}

int sc3_hmx_prefill_layer_gemms(sc3_hmx_prefill_t *ctx,
                                uint32_t M,
                                const sc3_hmx_prefill_proj_t projs[SC3_HMX_LAYER_NPROJ],
                                uint32_t reps,
                                sc3_hmx_prefill_stats_t proj_stats[SC3_HMX_LAYER_NPROJ],
                                sc3_hmx_prefill_stats_t *total_stats) {
    return sc3_hmx_prefill_multi_gemm(ctx, M, projs, SC3_HMX_LAYER_NPROJ, reps,
                                      proj_stats, total_stats);
}

#ifdef SC3_M5_HMX_RESIDENT
/* ===== Stage-2 chunk-resident coordinator (semaphore-park form) ===== */
#define SC3_RES_WAIT_TIMEOUT_TICKS 38400000ull /* 2 s at 19.2 MHz, bounded */

static inline uint32_t sc3_res_ntotal(const sc3_pipe_t *p) {
    return p->n_hvx + 1u;
}

static void sc3_res_sem_up_all(const sc3_hmx_prefill_t *ctx, const sc3_pipe_t *p) {
    for (uint32_t i = 0u; i < ctx->res_hvx_started && i < p->n_hvx; i++)
        (void)qurt_sem_up(&p->res_sem_hvx[i]);
    if (ctx->res_hmx_started) (void)qurt_sem_up(&p->res_sem_hmx);
}

/* Bounded wait until a cumulative counter reaches target (or a worker
 * lock failure sentinel appears). Returns 0 ok, -1 timeout, -2 fail. */
static int sc3_res_wait_count(atomic_uint *cnt, uint32_t target,
                              sc3_pipe_t *p, int abort_on_fail) {
    uint64_t t0 = HAP_perf_get_qtimer_count();
    while (atomic_load_explicit(cnt, memory_order_acquire) < target) {
        if (abort_on_fail &&
            (atomic_load_explicit(&p->hvx_rep_done, memory_order_acquire) == 0xFFFFFFFFu ||
             atomic_load_explicit(&p->hmx_rep_done, memory_order_acquire) == 0xFFFFFFFFu))
            return -2;
        if (HAP_perf_get_qtimer_count() - t0 > SC3_RES_WAIT_TIMEOUT_TICKS)
            return -1;
        sc3_hex_pause();
    }
    return 0;
}

static void sc3_res_stop_join(sc3_hmx_prefill_t *ctx, sc3_pipe_t *p) {
    atomic_store_explicit(&p->res_stop, 1u, memory_order_release);
    atomic_store_explicit(&p->res_park_req, 1u, memory_order_release);
    sc3_res_sem_up_all(ctx, p);
    if (ctx->res_hmx_started) {
        int st = 0;
        qurt_thread_join(ctx->res_hmx_tid, &st);
    }
    for (uint32_t i = 0u; i < ctx->res_hvx_started; i++) {
        int st = 0;
        qurt_thread_join(ctx->res_hvx_tids[i], &st);
    }
}

void sc3_hmx_resident_scales_reinit(sc3_hmx_prefill_t *ctx) {
    if (!ctx || !ctx->vtcm_base) return;
    sc3_init_unit_scales((uint8_t *) sc3_align_up((uintptr_t) ctx->vtcm_base, 2048u));
}

int sc3_hmx_resident_active(sc3_hmx_prefill_t *ctx) {
    return (ctx && ctx->res_pipe) ? 1 : 0;
}

int sc3_hmx_resident_begin(sc3_hmx_prefill_t *ctx) {
    if (!ctx) return AEE_EBADPARM;
    if (ctx->res_pipe) return AEE_EBADPARM;
#ifdef SC3_HMX_LIFE_PROBE
    uint64_t lp_t0 = HAP_perf_get_qtimer_count();
#endif
    sc3_pipe_t *p = (sc3_pipe_t *) memalign(128u, sizeof(sc3_pipe_t));
    if (!p) return AEE_ENOMEMORY;
    memset(p, 0, sizeof(*p));
    ctx->res_hvx_args_mem = memalign(128u, sizeof(sc3_hvx_arg_t) * SC3_MAX_NHVX);
    if (!ctx->res_hvx_args_mem) { free(p); return AEE_ENOMEMORY; }
    memset(ctx->res_hvx_args_mem, 0, sizeof(sc3_hvx_arg_t) * SC3_MAX_NHVX);
    p->ctx = ctx;
    p->n_hvx = ctx->n_hvx;
    p->res_mode = 1u;
    atomic_init(&p->cnt_act_dma_done, 0u);
    atomic_init(&p->cnt_act_prep_done, 0u);
    atomic_init(&p->cnt_dma_w_done, 0u);
    atomic_init(&p->cnt_deq_done, 0u);
    atomic_init(&p->cnt_hmx_done, 0u);
    atomic_init(&p->cnt_unpack_done, 0u);
    atomic_init(&p->cnt_dma_c_done, 0u);
    atomic_init(&p->rep_gen, 0u);
    atomic_init(&p->rep_stop, 0u);
    atomic_init(&p->hvx_rep_done, 0u);
    atomic_init(&p->hmx_rep_done, 0u);
    atomic_init(&p->hvx_job_gen, 0u);
    atomic_init(&p->hvx_done_cnt, 0u);
    atomic_init(&p->res_wake_gen, 0u);
    atomic_init(&p->res_park_req, 1u);
    atomic_init(&p->res_stop, 0u);
    atomic_init(&p->res_ready_cnt, 0u);
    atomic_init(&p->res_parked_cnt, 0u);
    atomic_init(&p->res_lock_fail_hvx, 0u);
    atomic_init(&p->res_lock_fail_hmx, 0u);
    for (uint32_t i = 0u; i < SC3_MAX_NHVX; i++)
        qurt_sem_init_val(&p->res_sem_hvx[i], 0u);
    qurt_sem_init_val(&p->res_sem_hmx, 0u);
    ctx->res_pipe = p;
    ctx->res_hmx_started = 0;
    ctx->res_hvx_started = 0u;
    ctx->res_wakes = 0u;
    int run_err = sc3_spawn_workers(ctx, p, &ctx->res_hmx_tid, ctx->res_hvx_tids,
                                    (sc3_hvx_arg_t *) ctx->res_hvx_args_mem,
                                    &ctx->res_hmx_started, &ctx->res_hvx_started);
#ifdef SC3_HMX_LIFE_PROBE
    sc3_hmx_life_probe.spawn_ticks += HAP_perf_get_qtimer_count() - lp_t0;
    sc3_hmx_life_probe.res_spawns++;
#endif
    if (!run_err) {
        run_err = sc3_res_wait_count(&p->res_parked_cnt, sc3_res_ntotal(p), p, 0);
        if (run_err) run_err = AEE_EFAILED;
    }
    if (run_err) {
        sc3_res_stop_join(ctx, p);
        ctx->res_pipe = NULL;
        free(ctx->res_hvx_args_mem);
        ctx->res_hvx_args_mem = NULL;
        free(p);
        return run_err;
    }
    return AEE_SUCCESS;
}

int sc3_hmx_resident_end(sc3_hmx_prefill_t *ctx) {
    if (!ctx || !ctx->res_pipe) return AEE_SUCCESS;
    sc3_pipe_t *p = (sc3_pipe_t *) ctx->res_pipe;
#ifdef SC3_HMX_LIFE_PROBE
    uint64_t lp_t0 = HAP_perf_get_qtimer_count();
#endif
    sc3_res_stop_join(ctx, p);
#ifdef SC3_HMX_LIFE_PROBE
    sc3_hmx_life_probe.join_ticks += HAP_perf_get_qtimer_count() - lp_t0;
    sc3_hmx_life_probe.res_joins++;
    sc3_hmx_life_probe.res_lock_fail_hvx =
        atomic_load_explicit(&p->res_lock_fail_hvx, memory_order_acquire);
    sc3_hmx_life_probe.res_lock_fail_hmx =
        atomic_load_explicit(&p->res_lock_fail_hmx, memory_order_acquire);
#endif
    for (uint32_t i = 0u; i < SC3_MAX_NHVX; i++)
        qurt_sem_destroy(&p->res_sem_hvx[i]);
    qurt_sem_destroy(&p->res_sem_hmx);
    ctx->res_pipe = NULL;
    ctx->res_hmx_started = 0;
    ctx->res_hvx_started = 0u;
    free(ctx->res_hvx_args_mem);
    ctx->res_hvx_args_mem = NULL;
    free(p);
    return AEE_SUCCESS;
}

int sc3_hmx_resident_wake(sc3_hmx_prefill_t *ctx,
                          uint32_t M,
                          const sc3_hmx_prefill_proj_t *projs,
                          uint32_t n_projs,
                          sc3_hmx_prefill_stats_t *proj_stats,
                          sc3_hmx_prefill_stats_t *total_stats) {
    if (!ctx || !projs || n_projs == 0u || n_projs > SC3_HMX_LAYER_NPROJ)
        return AEE_EBADPARM;
    sc3_pipe_t *p = (sc3_pipe_t *) ctx->res_pipe;
    if (!p) return AEE_EBADPARM;
    const uint32_t wake_idx = ctx->res_wakes + 1u;
    const uint32_t ntot = sc3_res_ntotal(p);
    sc3_dma_ring_t *dma_q = ctx->dma_q;

    sc3_gemm_plan_t plans[SC3_HMX_LAYER_NPROJ];
#ifdef SC3_HMX_LIFE_PROBE
    uint64_t lp_t0 = HAP_perf_get_qtimer_count();
#endif
    for (uint32_t j = 0u; j < n_projs; j++) {
        int err = sc3_plan_gemm(ctx, projs[j].mode, M, projs[j].N, projs[j].K,
                                projs[j].W, projs[j].A_f16, projs[j].C_f16, &plans[j]);
        if (err != AEE_SUCCESS) return err;
    }
#ifdef SC3_HMX_LIFE_PROBE
    sc3_hmx_life_probe.plan_ticks += HAP_perf_get_qtimer_count() - lp_t0;
    lp_t0 = HAP_perf_get_qtimer_count();
#endif
    sc3_dma_ring_reset(dma_q);
    sc3_apply_plan(p, &plans[0]);
#ifdef SC3_HMX_LIFE_PROBE
    sc3_hmx_life_probe.setup_ticks += HAP_perf_get_qtimer_count() - lp_t0;
#endif
    if (proj_stats) memset(proj_stats, 0, sizeof(sc3_hmx_prefill_stats_t) * n_projs);
    if (total_stats) memset(total_stats, 0, sizeof(*total_stats));

    /* Wake segment: scales re-init + wake publish + relock barrier.
     * Ticks here land in s15 by construction (s14 bracket opens after
     * the ready barrier, mirroring today's after-spawn bracket). */
    uint64_t tw0 = HAP_perf_get_qtimer_count();
#ifdef SC3_HMX_LIFE_PROBE
    const int force_timeout =
        (sc3_hmx_life_probe.res_force_wake_fail_at == wake_idx);
#else
    const int force_timeout = 0;
#endif
    uint64_t ts0 = HAP_perf_get_qtimer_count();
#ifdef SC3_HMX_LIFE_PROBE
    if (!sc3_hmx_life_probe.res_skip_scales)
#endif
    sc3_init_unit_scales(plans[0].scales_vtcm);
    uint64_t ts1 = HAP_perf_get_qtimer_count();
    int wrc;
    if (force_timeout) {
        /* T4 dev knob: bounded wait that never wakes (workers stay
         * parked); the short deadline proves timeout => error. */
        uint64_t t0 = HAP_perf_get_qtimer_count();
        while (atomic_load_explicit(&p->res_ready_cnt, memory_order_acquire) <
               wake_idx * ntot) {
            if (HAP_perf_get_qtimer_count() - t0 > 19200ull) break;
            sc3_hex_pause();
        }
        wrc = -1;
    } else {
        atomic_store_explicit(&p->res_park_req, 0u, memory_order_release);
        atomic_store_explicit(&p->res_wake_gen, wake_idx, memory_order_release);
        sc3_res_sem_up_all(ctx, p);
        wrc = sc3_res_wait_count(&p->res_ready_cnt, wake_idx * ntot, p, 1);
    }
    uint64_t tw1 = HAP_perf_get_qtimer_count();
    ctx->res_wakes = wake_idx;
#ifdef SC3_HMX_LIFE_PROBE
    {
        uint64_t wsamp = tw1 - tw0;
        sc3_hmx_life_probe.res_wakes++;
        sc3_hmx_life_probe.res_scales_ticks_total += ts1 - ts0;
        sc3_hmx_life_probe.res_wake_ticks_total += wsamp;
        if (sc3_hmx_life_probe.res_wake_n < 256u)
            sc3_hmx_life_probe.res_wake_samples[sc3_hmx_life_probe.res_wake_n++] = wsamp;
        if (wrc) sc3_hmx_life_probe.res_wake_timeouts++;
    }
#endif
    if (wrc) {
        if (!force_timeout) {
            /* Park whoever relocked (lock-fail workers already re-parked
             * and count toward this epoch); bounded, then loud error. */
            atomic_store_explicit(&p->res_park_req, 1u, memory_order_release);
            sc3_res_sem_up_all(ctx, p);
            (void)sc3_res_wait_count(&p->res_parked_cnt, (wake_idx + 1u) * ntot, p, 0);
        }
        return AEE_EFAILED;
    }

    uint64_t t_dma_wait_tot = 0u;
    uint64_t t_act_tot = 0u, t_deq_tot = 0u, t_hmx_tot = 0u, t_out_tot = 0u;
    uint64_t t_total_0 = HAP_perf_get_qtimer_count();
    uint64_t t_total_1 = t_total_0;
    int run_err = AEE_SUCCESS;
    for (uint32_t j = 0u; j < n_projs; j++) {
#ifdef SC3_HMX_LIFE_PROBE
        if (sc3_hmx_life_probe.fail_at_proj >= 0 &&
            (int32_t)j == sc3_hmx_life_probe.fail_at_proj) {
            run_err = AEE_EBADPARM;
            break;
        }
#endif
        p->res_next_gen++;
        uint32_t gen = p->res_next_gen;
        sc3_apply_plan(p, &plans[j]);
        p->ticks_act_prep = 0u;
        p->ticks_dequant = 0u;
        p->ticks_hmx = 0u;
        p->ticks_out_pack = 0u;
        uint64_t t_p0 = HAP_perf_get_qtimer_count();
        uint64_t t_dw = 0u;
        run_err = sc3_exec_one_rep(p, dma_q, &plans[j], gen, &t_dw);
        uint64_t t_p1 = HAP_perf_get_qtimer_count();
        if (run_err != AEE_SUCCESS) break;
        t_dma_wait_tot += t_dw;
        t_act_tot += p->ticks_act_prep;
        t_deq_tot += p->ticks_dequant;
        t_hmx_tot += p->ticks_hmx;
        t_out_tot += p->ticks_out_pack;
        if (proj_stats) {
            proj_stats[j].hmx_lock_rc = p->hmx_lock_rc;
            proj_stats[j].n_hvx_threads = p->n_hvx;
            proj_stats[j].n_chunk_tiles = plans[j].n_chunk_tiles;
            proj_stats[j].ticks_total += (t_p1 >= t_p0) ? (t_p1 - t_p0) : 0u;
            proj_stats[j].ticks_act_prep += p->ticks_act_prep;
            proj_stats[j].ticks_dma_wait += t_dw;
            proj_stats[j].ticks_dequant += p->ticks_dequant;
            proj_stats[j].ticks_hmx += p->ticks_hmx;
            proj_stats[j].ticks_out_pack += p->ticks_out_pack;
        }
    }
    t_total_1 = HAP_perf_get_qtimer_count();

    /* Park-all: workers unlock HVX/HMX and sleep before any pool
     * window (stage-3/RMSNorm/SwiGLU) may run. */
    atomic_store_explicit(&p->res_park_req, 1u, memory_order_release);
    sc3_res_sem_up_all(ctx, p);
    int prc = sc3_res_wait_count(&p->res_parked_cnt, (wake_idx + 1u) * ntot, p, 0);
    if (run_err == AEE_SUCCESS && prc) run_err = AEE_EFAILED;

    if (total_stats) {
        total_stats->hmx_lock_rc = p->hmx_lock_rc;
        total_stats->n_hvx_threads = p->n_hvx;
        total_stats->n_chunk_tiles = plans[n_projs - 1u].n_chunk_tiles;
        total_stats->ticks_total = (t_total_1 >= t_total_0) ? (t_total_1 - t_total_0) : 0u;
        total_stats->ticks_act_prep = t_act_tot;
        total_stats->ticks_dma_wait = t_dma_wait_tot;
        total_stats->ticks_dequant = t_deq_tot;
        total_stats->ticks_hmx = t_hmx_tot;
        total_stats->ticks_out_pack = t_out_tot;
    }
    return run_err;
}
#endif /* SC3_M5_HMX_RESIDENT */
