/* See sc3_qwen4_moe_pool.h. DSP-only. */
#include "sc3_qwen4_moe_pool.h"
#include "elem_hvx.h"

#define TB647 576u                  /* bytes per 32x32 tile */
#define CHUNK 36864u                /* half of one thread's share of a matrix */
#define SLOT  0x10000u
#define DEPTH 4u
#define DMA_US 20000000ull

/* Copy of gemv_kernels.c iq4nl_lut (static there). */
static const uint8_t __attribute__((aligned(128))) iq4nl_lut[128] = {
    0x81,0,0x98,0,0xAD,0,0xBF,0,0xCF,0,0xDD,0,0xEA,0,0xF6,0,
    0x01,0,0x0D,0,0x19,0,0x26,0,0x35,0,0x45,0,0x59,0,0x71,0
};

/* qf32 steps, bit-identical to the compiled scalar block and 647 kernel.
 * A qf32 value loses precision when it is spilled to memory, and the inlined
 * strip loop is short of registers, so the compiler must never hold one: each
 * chain runs inside one asm block and only sf values leave it. */
static inline HVX_Vector mul_qf(HVX_Vector v, HVX_Vector s) {
    HVX_Vector o;
    __asm__("{ %0.qf32 = vmpy(%1.sf,%2.sf) }\n\t{ %0.sf = %0.qf32 }" : "=&v"(o) : "v"(s), "v"(v));
    return o;
}
/* sf(s * v + acc) */
static inline HVX_Vector mac_qf(HVX_Vector acc, HVX_Vector v, HVX_Vector s) {
    HVX_Vector o;
    __asm__("{ %0.qf32 = vmpy(%1.sf,%2.sf) }\n\t{ %0.qf32 = vadd(%0.qf32,%3.sf) }\n\t{ %0.sf = %0.qf32 }"
            : "=&v"(o) : "v"(s), "v"(v), "v"(acc));
    return o;
}
/* sf((acc + p0) + a1 * b1), as tiled_647_run compiles */
static inline HVX_Vector acc2_qf(HVX_Vector acc, HVX_Vector p0, HVX_Vector a1, HVX_Vector b1) {
    HVX_Vector o, t;
    __asm__("{ %0.qf32 = vadd(%2.sf,%3.sf) }\n\t{ %1.qf32 = vmpy(%4.sf,%5.sf) }\n\t"
            "{ %0.qf32 = vadd(%0.qf32,%1.qf32) }\n\t{ %0.sf = %0.qf32 }"
            : "=&v"(o), "=&v"(t) : "v"(acc), "v"(p0), "v"(a1), "v"(b1));
    return o;
}

/* fp16 scales to sf (one = 1.0 hf), again without exposing the qf32 pair */
static inline HVX_VectorPair widen_qf(HVX_Vector h, HVX_Vector one) {
    HVX_Vector lo, hi;
    __asm__("{ v31:30.qf32 = vmpy(%2.hf,%3.hf) }\n\t{ %0.sf = v30.qf32 }\n\t{ %1.sf = v31.qf32 }"
            : "=&v"(lo), "=&v"(hi) : "v"(h), "v"(one) : "v30", "v31");
    return Q6_W_vcombine_VV(hi, lo);
}
/* One 32-row strip: same arithmetic as tiled_647_run. */
static inline HVX_Vector tile_647(const uint8_t *slot, const uint8_t *act, uint32_t nkt) {
    const HVX_Vector mask0F = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector one16 = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector lut = *(const HVX_Vector *)iq4nl_lut;
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector vacc = zero;
    for (uint32_t kt = 0; kt < nkt; kt += 2) {
        const HVX_Vector *wp0 = (const HVX_Vector *)(slot + kt * 512u);
        const HVX_Vector *wp1 = wp0 + 4;
        const HVX_Vector *ap0 = (const HVX_Vector *)(act + kt * 1024u);
        const HVX_Vector *ap1 = ap0 + 8;
        HVX_Vector sa0 = zero, sb0 = zero, sa1 = zero, sb1 = zero;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            HVX_Vector v0 = wp0[i], v1 = wp1[i];
            sa0 = Q6_Vw_vrmpyacc_VwVbVb(sa0, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v0, mask0F), lut, 0), ap0[2 * i]);
            sb0 = Q6_Vw_vrmpyacc_VwVbVb(sb0, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v0, 4), lut, 0), ap0[2 * i + 1]);
            sa1 = Q6_Vw_vrmpyacc_VwVbVb(sa1, Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v1, mask0F), lut, 0), ap1[2 * i]);
            sb1 = Q6_Vw_vrmpyacc_VwVbVb(sb1, Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v1, 4), lut, 0), ap1[2 * i + 1]);
        }
        HVX_Vector vsf0 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(sa0, sb0));
        HVX_Vector vsf1 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(sa1, sb1));
        HVX_VectorPair pr = widen_qf(*(const HVX_Vector *)(slot + nkt * 512u + kt * 64u), one16);
        HVX_VectorPair sh = Q6_W_vshuff_VVR(Q6_V_hi_W(pr), Q6_V_lo_W(pr), -4);
        vacc = acc2_qf(vacc, mul_qf(Q6_V_lo_W(sh), vsf0), vsf1, Q6_V_hi_W(sh));
    }
    return vacc;
}
static inline HVX_Vector splat_sf(float f) {
    int32_t b; memcpy(&b, &f, 4); return Q6_V_vsplat_R(b);
}
static inline uint8_t *slots(const struct sc3_moep_job *j, uint32_t tid) { return j->vtcm + tid * SC3_MOEP_W_STRIDE; }
static inline float *gu_buf(const struct sc3_moep_job *j, uint32_t e, uint32_t up) {
    return (float *)(j->vtcm + SC3_MOEP_GU + e * 4096u) + up * SC3_MOEP_FF;
}
static inline uint8_t *hid_act(const struct sc3_moep_job *j, uint32_t e) { return j->vtcm + SC3_MOEP_ACT_H + e * 0x4000u; }

/* Shipped kernel for one row-share t (702 and 670); returns its output. */
static const HVX_Vector *kernel_share(const struct sc3_moep_job *j, dma_ring *r, uint32_t tid, uint32_t t,
                                      uint32_t mode, uint64_t w_va, uint32_t R, uint32_t K, uint8_t *act) {
    struct gemv_params w;
    const uint32_t rows = R / SC3_MOEP_NTH;
    uint8_t *scr = j->vtcm + SC3_MOEP_SCR + tid * 2048u;
    memset(&w, 0, sizeof(w));
    w.vtcm = j->vtcm;
#ifdef SC3_MULTI_PD_EXTVA
    w.ddr64 = w_va;
#else
    w.ddr = (uint8_t *)(uintptr_t)w_va;
#endif
    w.R = R; w.K = K; w.mode = mode; w.nth = SC3_MOEP_NTH; w.reps = 1;
    w.rows0 = t * rows; w.rows1 = w.rows0 + rows; w.tidx = t;
    if (gemv_kernels_run_tiled(&w, r, slots(j, tid), act, (float *)(scr + 1024), scr, rows) != 0 || w.bad) return NULL;
    return (const HVX_Vector *)(scr + 1024);
}

/* Weight stream over a list of matrices: two CHUNKs per matrix, DEPTH in
 * flight, so the pipeline never drains between matrices. */
struct stream { dma_ring *r; uint8_t *w; const uint64_t *base; uint64_t share; uint32_t n, pushed; };
static int stream_push(struct stream *s) {
    const uint32_t i = s->pushed;
    if (i >= s->n) return 0;
    if (!gg_push(s->r, (dma_addr_t)(uintptr_t)(s->w + (i % DEPTH) * SLOT),
                 (dma_addr_t)(s->base[i >> 1] + s->share + (i & 1u) * CHUNK), CHUNK)) return -41;
    s->pushed++;
    return 0;
}
static int stream_open(struct stream *s, dma_ring *r, uint8_t *w, const uint64_t *base, uint32_t n_mat, uint32_t tid) {
    s->r = r; s->w = w; s->base = base; s->share = (uint64_t)tid * 2u * CHUNK; s->n = 2u * n_mat; s->pushed = 0;
    for (uint32_t i = 0; i < DEPTH; i++) if (stream_push(s)) return -41;
    return 0;
}

static int run_shared_gu(struct sc3_moep_job *j, dma_ring *r, uint32_t tid) {
    const HVX_Vector a = splat_sf(j->asc_x);
    for (;;) {
        uint32_t k = atomic_fetch_add_explicit(&j->next, 1, memory_order_acq_rel);
        if (k > 2u * SC3_MOEP_NTH) return 0;
        if (k == 0) { /* longest serial task first */
            float dot = 0.0f;
            for (uint32_t i = 0; i < SC3_MOEP_D; i++) dot = Q6_R_sfmpyacc_RR(dot, j->gate_vec[i], j->x[i]);
            j->dot = dot;
            continue;
        }
        const uint32_t up = (k - 1u) >> 3, t = (k - 1u) & 7u;
        const HVX_Vector *o = kernel_share(j, r, tid, t, 670u, up ? j->sh_up : j->sh_gate,
                                           SC3_MOEP_FF, SC3_MOEP_D, j->vtcm + SC3_MOEP_ACT_X);
        if (!o) return -40;
        HVX_Vector *d = (HVX_Vector *)(gu_buf(j, SC3_MOEP_TOPK, up) + t * 64u);
        d[0] = mul_qf(o[0], a); d[1] = mul_qf(o[1], a);
    }
}
static int run_expert_gu(struct sc3_moep_job *j, dma_ring *r, uint32_t tid) {
    const HVX_Vector a = splat_sf(j->asc_x);
    uint64_t base[2u * SC3_MOEP_TOPK];
    struct stream s;
    for (uint32_t e = 0; e < SC3_MOEP_TOPK; e++) { base[2u * e] = j->gate[e]; base[2u * e + 1u] = j->up[e]; }
    if (stream_open(&s, r, slots(j, tid), base, 2u * SC3_MOEP_TOPK, tid)) return -41;
    for (uint32_t i = 0; i < s.n; i++) { /* chunk == one 32-row strip */
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        HVX_Vector v = tile_647(s.w + (i % DEPTH) * SLOT, j->vtcm + SC3_MOEP_ACT_X, SC3_MOEP_D / 32u);
        *(HVX_Vector *)(gu_buf(j, i >> 2, (i >> 1) & 1u) + tid * 64u + (i & 1u) * 32u) = mul_qf(v, a);
        if (stream_push(&s)) return -41;
    }
    return 0;
}
static int run_swiglu(struct sc3_moep_job *j) {
    /* cached, not VTCM: act-prep may re-read single lanes with scalar loads */
    float hid[SC3_MOEP_FF] __attribute__((aligned(128)));
    for (;;) {
        uint32_t e = atomic_fetch_add_explicit(&j->next, 1, memory_order_acq_rel), b = 0;
        if (e > SC3_MOEP_TOPK) return 0;
        const float *gate = gu_buf(j, e, 0), *up = gu_buf(j, e, 1);
        elem_swiglu(gate, up, hid, SC3_MOEP_FF);
        if (w2_prep_stage(hid, hid_act(j, e), SC3_MOEP_FF, 1u, &b) != 0) return -38;
        memcpy(&j->asc_h[e], &b, 4);
        if (e == SC3_MOEP_TOPK) /* the scalar block leaves the shared expert's buffers behind */
            for (uint32_t i = 0; i < SC3_MOEP_FF; i += 32u) {
                *(HVX_Vector *)(j->gate_out + i) = *(const HVX_Vector *)(gate + i);
                *(HVX_Vector *)(j->up_out + i) = *(const HVX_Vector *)(up + i);
                *(HVX_Vector *)(j->hid_out + i) = *(const HVX_Vector *)(hid + i);
            }
    }
}
static int run_down(struct sc3_moep_job *j, dma_ring *r, uint32_t tid) {
    HVX_Vector acc[8];
    struct stream s;
    for (uint32_t q = 0; q < 8u; q++) acc[q] = Q6_V_vzero();
    if (stream_open(&s, r, slots(j, tid), j->down, SC3_MOEP_TOPK, tid)) return -41;
    for (uint32_t i = 0; i < s.n; i++) { /* chunk == four 32-row strips; experts in routed order */
        const uint32_t e = i >> 1;
        const HVX_Vector a = splat_sf(j->asc_h[e]), wgt = splat_sf(j->wgt[e]);
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        for (uint32_t q = 0; q < 4u; q++) {
            HVX_Vector *o = &acc[(i & 1u) * 4u + q];
            HVX_Vector v = tile_647(s.w + (i % DEPTH) * SLOT + q * (CHUNK / 4u), hid_act(j, e), SC3_MOEP_FF / 32u);
            *o = mac_qf(*o, mul_qf(v, a), wgt);
        }
        if (stream_push(&s)) return -41;
    }
    const HVX_Vector *o = kernel_share(j, r, tid, tid, 670u, j->sh_down, SC3_MOEP_D, SC3_MOEP_FF, hid_act(j, SC3_MOEP_TOPK));
    if (!o) return -40;
    const HVX_Vector a = splat_sf(j->asc_h[SC3_MOEP_TOPK]), g = splat_sf(j->g);
    HVX_Vector *dn = (HVX_Vector *)(j->down_out + tid * 256u), *mo = (HVX_Vector *)(j->moe_out + tid * 256u);
    for (uint32_t q = 0; q < 8u; q++) {
        HVX_Vector v = mul_qf(o[q], a);
        dn[q] = v;
        mo[q] = mac_qf(acc[q], v, g);
    }
    return 0;
}
#ifdef SC3_QWEN4_QUASAR
/* ---- layers in the loader's formats: kernels return true values, so there are no input scales to apply ---- */
static inline uint32_t act_role(const struct sc3_moep_job *j, uint32_t role) { /* first x role with the same input layout */
    for (uint32_t k = SC3_MOEQ_GATE; ; k++) if (k != SC3_MOEQ_DOWN && j->mode[k] == j->mode[role]) return k;
}
static inline uint8_t *q_act_x(const struct sc3_moep_job *j, uint32_t role) {
    const uint32_t k = act_role(j, role);
    return j->vtcm + SC3_MOEQ_ACT_X + (k < SC3_MOEQ_DOWN ? k - 1u : k - 2u) * SC3_MOEQ_ACT_X_T;
}
static inline uint8_t *q_act_h(const struct sc3_moep_job *j, uint32_t e) { return j->vtcm + SC3_MOEQ_ACT_H + e * SC3_MOEQ_ACT_H_T; }
static inline float *q_gu(const struct sc3_moep_job *j, uint32_t e, uint32_t up) { return (float *)(j->vtcm + SC3_MOEQ_GU + e * 4096u) + up * SC3_MOEP_FF; }
static inline uint8_t *q_slots(const struct sc3_moep_job *j, uint32_t tid) { return j->vtcm + tid * SC3_MOEQ_SLOT_T; }

/* One transfer per item: a 32-row strip of gate or up, or four strips of down. Both are 64 tiles. */
struct q_item { uint64_t va; uint32_t bytes; };
static int q_push(dma_ring *r, uint8_t *w, const struct q_item *it, uint32_t i) {
    return gg_push(r, (dma_addr_t)(uintptr_t)(w + (i % DEPTH) * SC3_MOEQ_SLOT), (dma_addr_t)it[i].va, it[i].bytes) ? 0 : -41;
}
static int q_shared(const struct sc3_moep_job *j, dma_ring *r, uint32_t tid, uint32_t t, uint32_t role, uint64_t va, uint32_t R, uint32_t K,
                    const uint8_t *act, HVX_Vector *out) {
    const uint32_t n = R / 256u, per = K == SC3_MOEP_D ? 1u : 4u;
    const uint64_t src = va + (uint64_t)t * n * (K / 32u) * sc3_qk_tile_bytes(j->mode[role]);
    return sc3_qk_rows(r, q_slots(j, tid), SC3_MOEQ_SLOT, DEPTH, 0u, j->mode[role], K, src, n, per, act, out);
}
static int q_shared_gu(struct sc3_moep_job *j, dma_ring *r, uint32_t tid) {
    for (;;) {
        uint32_t k = atomic_fetch_add_explicit(&j->next, 1, memory_order_acq_rel);
        if (k > 2u * SC3_MOEP_NTH) return 0;
        if (k == 0) {
            float dot = 0.0f;
            for (uint32_t i = 0; i < SC3_MOEP_D; i++) dot = Q6_R_sfmpyacc_RR(dot, j->gate_vec[i], j->x[i]);
            j->dot = dot;
            continue;
        }
        const uint32_t up = (k - 1u) >> 3, t = (k - 1u) & 7u, role = up ? SC3_MOEQ_SH_UP : SC3_MOEQ_SH_GATE;
        if (q_shared(j, r, tid, t, role, up ? j->sh_up : j->sh_gate, SC3_MOEP_FF, SC3_MOEP_D, q_act_x(j, role),
                     (HVX_Vector *)(q_gu(j, SC3_MOEP_TOPK, up) + t * 64u))) return -41;
    }
}
static int q_expert_gu(struct sc3_moep_job *j, dma_ring *r, uint32_t tid) {
    struct q_item it[4u * SC3_MOEP_TOPK];
    uint8_t *w = q_slots(j, tid);
    for (uint32_t i = 0; i < 4u * SC3_MOEP_TOPK; i++) {
        const uint32_t e = i >> 2, up = (i >> 1) & 1u;
        it[i].bytes = SC3_MOEP_D / 32u * sc3_qk_tile_bytes(j->mode[up ? SC3_MOEQ_UP : SC3_MOEQ_GATE]);
        it[i].va = (up ? j->up[e] : j->gate[e]) + (uint64_t)(2u * tid + (i & 1u)) * it[i].bytes;
    }
    for (uint32_t i = 0; i < DEPTH; i++) if (q_push(r, w, it, i)) return -41;
    for (uint32_t i = 0; i < 4u * SC3_MOEP_TOPK; i++) {
        const uint32_t up = (i >> 1) & 1u, role = up ? SC3_MOEQ_UP : SC3_MOEQ_GATE;
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        sc3_qk_strips(j->mode[role], w + (i % DEPTH) * SC3_MOEQ_SLOT, q_act_x(j, role), SC3_MOEP_D, 1u,
                      (HVX_Vector *)(q_gu(j, i >> 2, up) + tid * 64u + (i & 1u) * 32u));
        if (i + DEPTH < 4u * SC3_MOEP_TOPK && q_push(r, w, it, i + DEPTH)) return -41;
    }
    return 0;
}
static int q_swiglu(struct sc3_moep_job *j) {
    float hid[SC3_MOEP_FF] __attribute__((aligned(128)));
    for (;;) {
        uint32_t e = atomic_fetch_add_explicit(&j->next, 1, memory_order_acq_rel);
        if (e > SC3_MOEP_TOPK) return 0;
        const float *gate = q_gu(j, e, 0), *up = q_gu(j, e, 1);
        elem_swiglu(gate, up, hid, SC3_MOEP_FF);
        int rc = sc3_qk_act(j->mode[e == SC3_MOEP_TOPK ? SC3_MOEQ_SH_DOWN : SC3_MOEQ_DOWN], hid, q_act_h(j, e), 0u, SC3_MOEP_FF / 256u);
        if (rc) return rc;
        if (e == SC3_MOEP_TOPK)
            for (uint32_t i = 0; i < SC3_MOEP_FF; i += 32u) {
                *(HVX_Vector *)(j->gate_out + i) = *(const HVX_Vector *)(gate + i);
                *(HVX_Vector *)(j->up_out + i) = *(const HVX_Vector *)(up + i);
                *(HVX_Vector *)(j->hid_out + i) = *(const HVX_Vector *)(hid + i);
            }
    }
}
static int q_down(struct sc3_moep_job *j, dma_ring *r, uint32_t tid) {
    struct q_item it[2u * SC3_MOEP_TOPK];
    HVX_Vector acc[8], o[8];
    uint8_t *w = q_slots(j, tid);
    const uint32_t bytes = 4u * SC3_MOEP_FF / 32u * sc3_qk_tile_bytes(j->mode[SC3_MOEQ_DOWN]);
    for (uint32_t q = 0; q < 8u; q++) acc[q] = Q6_V_vzero();
    for (uint32_t i = 0; i < 2u * SC3_MOEP_TOPK; i++) { it[i].bytes = bytes; it[i].va = j->down[i >> 1] + (uint64_t)(2u * tid + (i & 1u)) * bytes; }
    for (uint32_t i = 0; i < DEPTH; i++) if (q_push(r, w, it, i)) return -41;
    for (uint32_t i = 0; i < 2u * SC3_MOEP_TOPK; i++) {
        const uint32_t e = i >> 1, h = (i & 1u) * 4u;
        const HVX_Vector wgt = splat_sf(j->wgt[e]);
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        sc3_qk_strips(j->mode[SC3_MOEQ_DOWN], w + (i % DEPTH) * SC3_MOEQ_SLOT, q_act_h(j, e), SC3_MOEP_FF, 4u, o);
        for (uint32_t q = 0; q < 4u; q++) acc[h + q] = mac_qf(acc[h + q], o[q], wgt);
        if (i + DEPTH < 2u * SC3_MOEP_TOPK && q_push(r, w, it, i + DEPTH)) return -41;
    }
    if (q_shared(j, r, tid, tid, SC3_MOEQ_SH_DOWN, j->sh_down, SC3_MOEP_D, SC3_MOEP_FF, q_act_h(j, SC3_MOEP_TOPK), o)) return -41;
    const HVX_Vector g = splat_sf(j->g);
    HVX_Vector *dn = (HVX_Vector *)(j->down_out + tid * 256u), *mo = (HVX_Vector *)(j->moe_out + tid * 256u);
    for (uint32_t q = 0; q < 8u; q++) { dn[q] = o[q]; mo[q] = mac_qf(acc[q], o[q], g); }
    return 0;
}
/* This thread's 256 inputs in every layout the x matrices need; the end of the router phase is the barrier. */
static int q_stage_x(const struct sc3_moep_job *j, uint32_t tid) {
    for (uint32_t k = SC3_MOEQ_GATE; k <= SC3_MOEQ_SH_UP; k++) {
        if (k == SC3_MOEQ_DOWN || act_role(j, k) != k) continue;
        int rc = sc3_qk_act(j->mode[k], j->x, q_act_x(j, k), tid, tid + 1u);
        if (rc) return rc;
    }
    return 0;
}
#endif
int sc3_moep_begin(struct sc3_moep_job *j) {
    uint32_t b = 0;
    if (w2_prep_stage(j->x, j->vtcm + SC3_MOEP_ACT_F32, SC3_MOEP_D, 5u, &b) != 0) return -38;
#ifdef SC3_QWEN4_QUASAR
    if (j->q) return 0;
#endif
    if (w2_prep_stage(j->x, j->vtcm + SC3_MOEP_ACT_X, SC3_MOEP_D, 1u, &b) != 0) return -38;
    memcpy(&j->asc_x, &b, 4);
    return 0;
}
int sc3_moep_worker(struct sc3_moep_job *j, dma_ring *r, uint32_t tid) {
#ifdef SC3_QWEN4_QUASAR
    if (j->q) switch (j->phase) {
    case SC3_MOEP_ROUTER: {
        const HVX_Vector *o = kernel_share(j, r, tid, tid, j->mode[SC3_MOEQ_ROUTER], j->router, 256u, SC3_MOEP_D, j->vtcm + SC3_MOEP_ACT_F32);
        if (!o) return -40;
        *(HVX_Vector *)(j->logits + tid * 32u) = *o;
        return q_stage_x(j, tid);
    }
    case SC3_MOEP_SHARED_GU: return q_shared_gu(j, r, tid);
    case SC3_MOEP_EXPERT_GU: return q_expert_gu(j, r, tid);
    case SC3_MOEP_SWIGLU:    return q_swiglu(j);
    case SC3_MOEP_DOWN:      return q_down(j, r, tid);
    default: return -40;
    }
#endif
    switch (j->phase) {
    case SC3_MOEP_ROUTER: {
        const HVX_Vector *o = kernel_share(j, r, tid, tid, 702u, j->router, 256u, SC3_MOEP_D, j->vtcm + SC3_MOEP_ACT_F32);
        if (!o) return -40;
        *(HVX_Vector *)(j->logits + tid * 32u) = *o;
        return 0;
    }
    case SC3_MOEP_SHARED_GU: return run_shared_gu(j, r, tid);
    case SC3_MOEP_EXPERT_GU: return run_expert_gu(j, r, tid);
    case SC3_MOEP_SWIGLU:    return run_swiglu(j);
    case SC3_MOEP_DOWN:      return run_down(j, r, tid);
    default: return -40;
    }
}
