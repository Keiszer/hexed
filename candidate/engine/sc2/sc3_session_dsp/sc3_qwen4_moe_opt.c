/* See sc3_qwen4_moe_opt.h. DSP-only. */
#include "sc3_qwen4_moe_opt.h"
#include "sc3_moe_route.h"
#include "elem_hvx.h"
#include <math.h>
#include <string.h>

#define DEPTH   4u
#define DMA_US  20000000ull
#define NGU     (4u * SC3_MOEP_TOPK)          /* expert strips per thread: gate 2, up 2 */
#define NDOWN   (2u * SC3_MOEP_TOPK)          /* four-strip pieces of down */
#define SF(q)   Q6_Vsf_equals_Vqf32(q)
#define MUL(a, b)  Q6_Vqf32_vmpy_VsfVsf(a, b)
#define ADDQ(a, b) Q6_Vqf32_vadd_Vqf32Vqf32(a, b)

#ifdef SC3_QK_PROF
uint64_t sc3_moeo_pf[8][8][4] __attribute__((aligned(128)));
#define KERN(tid, step, ...) do { const uint64_t a_ = sc3_pf_cycles(); __VA_ARGS__; sc3_moeo_pf[tid][step][3] += sc3_pf_cycles() - a_; } while (0)
#else
#define KERN(tid, step, ...) do { __VA_ARGS__; } while (0)
#endif
static inline HVX_Vector splat_sf(float f) { int32_t b; memcpy(&b, &f, 4); return Q6_V_vsplat_R(b); }
/* sf(s * v + acc), as in sc3_qwen4_moe_pool.c */
static inline HVX_Vector mac_qf(HVX_Vector acc, HVX_Vector v, HVX_Vector s) {
    HVX_Vector o;
    __asm__("{ %0.qf32 = vmpy(%1.sf,%2.sf) }\n\t{ %0.qf32 = vadd(%0.qf32,%3.sf) }\n\t{ %0.sf = %0.qf32 }"
            : "=&v"(o) : "v"(s), "v"(v), "v"(acc));
    return o;
}
static inline uint32_t act_role(const struct sc3_moep_job *j, uint32_t role) {
    for (uint32_t k = SC3_MOEQ_GATE; ; k++) if (k != SC3_MOEQ_DOWN && j->mode[k] == j->mode[role]) return k;
}
static inline uint8_t *act_x(const struct sc3_moep_job *j, uint32_t role) {
    const uint32_t k = act_role(j, role);
    return j->vtcm + SC3_MOEQ_ACT_X + (k < SC3_MOEQ_DOWN ? k - 1u : k - 2u) * SC3_MOEQ_ACT_X_T;
}
static inline uint8_t *act_h(const struct sc3_moep_job *j, uint32_t e) { return j->vtcm + SC3_MOEQ_ACT_H + e * SC3_MOEQ_ACT_H_T; }
static inline float *gu(const struct sc3_moep_job *j, uint32_t e, uint32_t up) { return (float *)(j->vtcm + SC3_MOEQ_GU + e * 4096u) + up * SC3_MOEP_FF; }
static inline uint8_t *slot(const struct sc3_moep_job *j, uint32_t tid, uint32_t i) { return j->vtcm + tid * SC3_MOEQ_SLOT_T + (i % DEPTH) * SC3_MOEQ_SLOT; }
static inline uint8_t *sh_slot(const struct sc3_moep_job *j, uint32_t tid, uint32_t s) { return j->vtcm + SC3_MOEO_SH + (tid * 4u + s) * SC3_MOEO_SH_SLOT; }
static inline int push(dma_ring *r, uint8_t *d, uint64_t va, uint32_t n) { return gg_push(r, (dma_addr_t)(uintptr_t)d, (dma_addr_t)va, n) ? 0 : -41; }

int sc3_moeo_ok(const struct sc3_moep_job *j, uint32_t vtcm_size) {
    return j->q && j->mode[SC3_MOEQ_ROUTER] == 701u && SC3_MOEO_VTCM <= vtcm_size &&
           64u * sc3_qk_tile_bytes(j->mode[SC3_MOEQ_SH_GATE]) <= SC3_MOEO_SH_SLOT && 64u * sc3_qk_tile_bytes(j->mode[SC3_MOEQ_SH_UP]) <= SC3_MOEO_SH_SLOT;
}
#ifdef SC3_QWEN4_MOE_STREAM
static struct sc3_moep_slots slots_of(const struct sc3_moep_job *j);
#endif
void sc3_moeo_reset(struct sc3_moeo *o) {
#ifdef SC3_QWEN4_MOE_STREAM
    o->j->lay = slots_of(o->j);
#endif
    atomic_store_explicit(&o->err, 0, memory_order_relaxed);
    atomic_store_explicit(&o->routed, 0u, memory_order_relaxed);
    atomic_store_explicit(&o->j->next, 0u, memory_order_relaxed);
    for (uint32_t k = 0; k < SC3_MOEO_NSTEP; k++) {
        atomic_store_explicit(&o->arrived[k], 0u, memory_order_relaxed);
        atomic_store_explicit(&o->open[k], 0u, memory_order_relaxed);
        o->stop[k] = 0;
    }
#ifdef SC3_QWEN4_MOE_STREAM
    for (uint32_t e = 0; e <= SC3_MOEP_TOPK; e++) { atomic_store_explicit(&o->rows[e][0], 0u, memory_order_relaxed); atomic_store_explicit(&o->rows[e][1], 0u, memory_order_relaxed); atomic_store_explicit(&o->ready[e], 0u, memory_order_relaxed); }
#endif
#ifdef SC3_QWEN4_AHEAD
    memset(o->extra, 0, sizeof o->extra);
#endif
}
/* In a loop that waits for another thread: has it taken longer than us since t0? With SC3_CALM_WAITS the timer is read in every 1,024th round only: read in every round by several
 * threads it slows the transfers that run beside it (docs/development.md: eight threads, 114.5 instead of 127.4 GB/s). */
#ifdef SC3_CALM_WAITS
static inline int too_late(uint64_t t0, uint64_t us, uint32_t *n) { return (!SC3_QK_ON(SC3_QK_P_CALM) || (++*n & 1023u) == 0u) && QURT_TIMER_TIMETICK_TO_US(qurt_timer_get_ticks() - t0) > us; }
#define ROUNDS uint32_t rounds = 0u;
#define TOO_LATE(t0, us) too_late(t0, us, &rounds)
#else
#define ROUNDS
#define TOO_LATE(t0, us) (QURT_TIMER_TIMETICK_TO_US(qurt_timer_get_ticks() - t0) > us)
#endif
int sc3_moeo_drain(dma_ring *r) {
    while (r->push_idx != r->pop_idx) if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
    return 0;
}

/* The thread's transfers after the shared strips, in order: experts' gate and up, experts' down, the shared down. */
static void piece(const struct sc3_moep_job *j, uint32_t tid, uint32_t i, uint64_t *va, uint32_t *n) {
    if (i < NGU) {
        const uint32_t up = (i >> 1) & 1u;
        *n = 64u * sc3_qk_tile_bytes(j->mode[up ? SC3_MOEQ_UP : SC3_MOEQ_GATE]);
        *va = (up ? j->up[i >> 2] : j->gate[i >> 2]) + (uint64_t)(2u * tid + (i & 1u)) * *n;
    } else {
        const uint32_t d = i - NGU, sh = d >= NDOWN;
        *n = 64u * sc3_qk_tile_bytes(j->mode[sh ? SC3_MOEQ_SH_DOWN : SC3_MOEQ_DOWN]);
        *va = (sh ? j->sh_down : j->down[d >> 1]) + (uint64_t)(2u * tid + (d & 1u)) * *n;
    }
}
#define NPIECE (NGU + NDOWN + 2u)
static int push_piece(const struct sc3_moep_job *j, dma_ring *r, uint32_t tid, uint32_t i) {
    uint64_t va; uint32_t n;
    if (i >= NPIECE) return 0;
    piece(j, tid, i, &va, &n);
    return push(r, slot(j, tid, i), va, n);
}

/* The shared expert's gate: gate_vec . x */
static float gate_dot(const struct sc3_moep_job *j) {
    float dot = 0.0f;
#ifdef SC3_QWEN4_MOE_LEAN /* 32 sums side by side: one after the other they kept the other threads waiting */
    const HVX_UVector *gv = (const HVX_UVector *)j->gate_vec, *xv = (const HVX_UVector *)j->x; HVX_Vector a = MUL(gv[0], xv[0]), b = MUL(gv[1], xv[1]);
    for (uint32_t i = 2; i < SC3_MOEP_D / 32u; i += 2u) { a = ADDQ(a, MUL(gv[i], xv[i])); b = ADDQ(b, MUL(gv[i + 1u], xv[i + 1u])); }
    a = SF(ADDQ(a, b)); for (int s = 64; s >= 4; s >>= 1) a = Q6_Vsf_vadd_VsfVsf(a, Q6_V_vror_VR(a, s));
    const int32_t w = Q6_R_vextract_VR(a, 0); memcpy(&dot, &w, 4);
#else
    for (uint32_t i = 0; i < SC3_MOEP_D; i++) dot = Q6_R_sfmpyacc_RR(dot, j->gate_vec[i], j->x[i]);
#endif
    return dot;
}
#ifdef SC3_QWEN4_MOE_STREAM
/* bytes of a thread's share (two strips, or eight of down) of the largest matrix of an expert, and how many fit in its memory */
static inline uint32_t share_b(const struct sc3_moep_job *j, uint32_t role) { return 128u * sc3_qk_tile_bytes(j->mode[role]); }
/* A thread's slots: the experts' shares in turn from the start, and at the end the shared gate's and up's, then the shared down where the gate was. What lies behind
 * SC3_MOEO_SH is not used this way: the mix before may load the router's strips there. */
#define SHARED_AT (SC3_MOEQ_SLOT_T - 4u * SC3_MOEO_SH_SLOT)
_Static_assert(SC3_MOEQ_SLOT_T >= 0x80000u, "whole shares need the slots of SC3_ALL_FORMATS");
uint32_t sc3_moeo_even; /* 1: every slot begins at 16 KB, in layers that keep three slots that way: 3 instead of 4 with 750, 751, 761 and 762 (SC3_ONE_EVEN). Set between two requests only */
__attribute__((noinline)) static struct sc3_moep_slots slots_of(const struct sc3_moep_job *j) {
    uint32_t n = share_b(j, SC3_MOEQ_GATE); const uint32_t u = share_b(j, SC3_MOEQ_UP), d = share_b(j, SC3_MOEQ_DOWN); if (u > n) n = u; if (d > n) n = d; if (!n) return (struct sc3_moep_slots){ 0u, 0u, 0u, 0u, 0u };
    struct sc3_moep_slots l = { (n + 127u) & ~127u, 0u, SHARED_AT, 2u * SC3_MOEO_SH_SLOT, 0u }; l.depth = l.at / l.slot; if (l.depth > 8u) l.depth = 8u;
    if (sc3_moeo_even) { const uint32_t g = share_b(j, SC3_MOEQ_SH_GATE), v = share_b(j, SC3_MOEQ_SH_UP), h = ((g > v ? g : v) + 16383u) & ~16383u, e = (n + 16383u) & ~16383u;
        if (2u * h < SC3_MOEQ_SLOT_T && share_b(j, SC3_MOEQ_SH_DOWN) <= 2u * h) { const uint32_t at = SC3_MOEQ_SLOT_T - 2u * h; uint32_t k = at / e; if (k > 8u) k = 8u; if (k >= 3u || k >= l.depth) l = (struct sc3_moep_slots){ e, k, at, h, 0u }; } }
    l.on = l.depth >= 3u && share_b(j, SC3_MOEQ_SH_DOWN) <= 2u * l.sh; return l;
}
static inline uint8_t *shared_share(const struct sc3_moep_job *j, uint32_t tid, uint32_t up) { return j->vtcm + tid * SC3_MOEQ_SLOT_T + j->lay.at + up * j->lay.sh; }
static inline uint32_t share_depth(const struct sc3_moep_job *j) { return j->lay.depth; }
static inline int stream(const struct sc3_moep_job *j) { return (int)j->lay.on; }
#ifdef SC3_QWEN4_AHEAD
int sc3_moeo_stream_ok(const struct sc3_moep_job *j, uint32_t vtcm_size) { return sc3_moeo_ok(j, vtcm_size) && slots_of(j).on; } /* before the reset, too */
static inline const uint8_t *router_strip(const struct sc3_moep_job *j, uint32_t tid) { return j->router_at ? j->router_at + tid * j->router_t : slot(j, tid, 0); }
#else
static inline const uint8_t *router_strip(const struct sc3_moep_job *j, uint32_t tid) { return slot(j, tid, 0); }
#endif
#define NSHARE (3u * SC3_MOEP_TOPK + 1u) /* gate and up of the experts, their down, the shared down */
static inline uint8_t *share_at(const struct sc3_moep_job *j, uint32_t tid, uint32_t i) {
    return j->vtcm + tid * SC3_MOEQ_SLOT_T + (i + 1u == NSHARE ? j->lay.at : i % j->lay.depth * j->lay.slot);
}
static int push_share(const struct sc3_moep_job *j, dma_ring *r, uint32_t tid, uint32_t i) {
    if (i >= NSHARE) return 0;
    const uint32_t gu_ = i < 2u * SC3_MOEP_TOPK, sh = i + 1u == NSHARE, up = i & 1u, e = gu_ ? i >> 1 : i - 2u * SC3_MOEP_TOPK;
    const uint32_t n = share_b(j, gu_ ? (up ? SC3_MOEQ_UP : SC3_MOEQ_GATE) : sh ? SC3_MOEQ_SH_DOWN : SC3_MOEQ_DOWN);
    return push(r, share_at(j, tid, i), (gu_ ? (up ? j->up[e] : j->gate[e]) : sh ? j->sh_down : j->down[e]) + (uint64_t)tid * n, n);
}
#endif
static int stage(struct sc3_moep_job *j, dma_ring *r, uint32_t tid) {
#ifdef SC3_QWEN4_AHEAD
    int rc = j->router_at ? 0 : push(r, slot(j, tid, 0), j->router + tid * 131072ull, 131072u);
#else
    int rc = push(r, slot(j, tid, 0), j->router + tid * 131072ull, 131072u);
#endif
#ifdef SC3_QWEN4_MOE_STREAM
    if (stream(j)) {
        for (uint32_t up = 0; up < 2u && rc == 0; up++) { const uint32_t n = share_b(j, up ? SC3_MOEQ_SH_UP : SC3_MOEQ_SH_GATE); rc = push(r, shared_share(j, tid, up), (up ? j->sh_up : j->sh_gate) + (uint64_t)tid * n, n); }
        if (tid == 6u) { j->dot = gate_dot(j); j->g = elem_sigmoid_f32(j->dot); }
    } else
#endif
    for (uint32_t s = 0; s < 4u && rc == 0; s++) {
        const uint32_t up = s >> 1, n = 64u * sc3_qk_tile_bytes(j->mode[up ? SC3_MOEQ_SH_UP : SC3_MOEQ_SH_GATE]);
        rc = push(r, sh_slot(j, tid, s), (up ? j->sh_up : j->sh_gate) + (uint64_t)(2u * tid + (s & 1u)) * n, n);
    }
    if (rc == 0) rc = sc3_qk_act(701u, j->x, j->vtcm + SC3_MOEO_ACT_R, tid, tid + 1u);
    for (uint32_t k = SC3_MOEQ_GATE; k <= SC3_MOEQ_SH_UP && rc == 0; k++)
        if (k != SC3_MOEQ_DOWN && act_role(j, k) == k) rc = sc3_qk_act(j->mode[k], j->x, act_x(j, k), tid, tid + 1u);
    return rc;
}
/* One 32-row BF16 strip with the rounding of the shipped 701 kernel: qf32 inside a tile, sf from tile to tile. */
static HVX_Vector strip_701(const uint8_t *w, const uint8_t *act) {
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t t = 0; t < 64u; t++) {
        const HVX_Vector *wp = (const HVX_Vector *)(w + t * 2048u), *ap = (const HVX_Vector *)(act + t * 4096u);
        HVX_VectorPair p = Q6_Ww_vunpack_Vh(wp[0]);
        HVX_Vector q = Q6_Vqf32_vadd_Vqf32Vsf(MUL(Q6_Vw_vasl_VwR(Q6_V_lo_W(p), 16), ap[0]), acc);
        q = ADDQ(q, MUL(Q6_Vw_vasl_VwR(Q6_V_hi_W(p), 16), ap[1]));
        #pragma unroll
        for (uint32_t c = 1; c < 16u; c++) {
            p = Q6_Ww_vunpack_Vh(wp[c]);
            q = ADDQ(q, MUL(Q6_Vw_vasl_VwR(Q6_V_lo_W(p), 16), ap[2u * c]));
            q = ADDQ(q, MUL(Q6_Vw_vasl_VwR(Q6_V_hi_W(p), 16), ap[2u * c + 1u]));
        }
        acc = SF(q);
    }
    return acc;
}
#ifdef SC3_QWEN4_MOE_LEAN
#include "sc3_bf16_strip.h"
#define ROUTER_STRIP(w, act) sc3_bf16_strip_fast(w, act, SC3_MOEP_D)
#else
#define ROUTER_STRIP(w, act) strip_701(w, act)
#endif
/* This thread's 32 softmax terms, as sc3_moe_route_row calculates them. */
static int exp_share(const struct sc3_moeo *o, uint32_t tid) {
    const HVX_Vector *l = (const HVX_Vector *)o->j->logits;
    float t[32] __attribute__((aligned(128)));
    HVX_Vector m = l[0];
    for (uint32_t i = 0; i < 32u; i++) { uint32_t u; memcpy(&u, &o->j->logits[tid * 32u + i], 4); if ((u & 0x7F800000u) == 0x7F800000u) return SC3_MOE_ROUTE_ENAN; }
    for (uint32_t i = 1; i < 8u; i++) m = Q6_Vsf_vmax_VsfVsf(m, l[i]);
    for (uint32_t s = 64u; s >= 4u; s >>= 1) m = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, s));
    *(HVX_Vector *)t = m;
    for (uint32_t i = 0; i < 32u; i++) o->probs[tid * 32u + i] = expf(Q6_R_sfsub_RR(o->j->logits[tid * 32u + i], t[0]));
    return 0;
}
int sc3_moeo_select(const float *p, uint32_t *ids, float *weights) {
    float sum = 0.0f, top[8], sel = 0.0f, q[256];
    uint32_t n = 0, cand[256];
    for (uint32_t i = 0; i < 256u; i++) sum = Q6_R_sfadd_RR(sum, p[i]);
    for (uint32_t s = 0; s < 8u; s++) top[s] = -1.0f; /* the eight largest terms, descending */
    for (uint32_t i = 0; i < 256u; i++) {
        if (!(p[i] > top[7])) continue;
        uint32_t s = 7u;
        for (; s > 0u && p[i] > top[s - 1u]; s--) top[s] = top[s - 1u];
        top[s] = p[i];
    }
    /* Dividing keeps the order but can make neighbours equal, and then the lower index wins: so divide everything that could
     * tie with the eighth, and pick from those as the original does. */
    const float lim = top[7] * 0.999999f;
    for (uint32_t i = 0; i < 256u; i++) if (p[i] >= lim) { cand[n] = i; q[n++] = p[i] / sum; }
    for (uint32_t s = 0; s < 8u; s++) {
        uint32_t b = 0;
        for (uint32_t i = 1; i < n; i++) if (q[i] > q[b]) b = i;
        ids[s] = cand[b]; weights[s] = q[b]; sel = Q6_R_sfadd_RR(sel, q[b]); q[b] = -1.0f;
    }
    sel = sc3_moe_clamp_sel_sum(sel);
    for (uint32_t s = 0; s < 8u; s++) weights[s] /= sel;
    return 0;
}
#ifdef SC3_QWEN4_MOE_LEAN
int sc3_moeo_pick(const float *logits, uint32_t *ids, float *weights) {
    static const int32_t ramp[32] __attribute__((aligned(128))) = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    const HVX_Vector ex = Q6_V_vsplat_R(0x7F800000), low = Q6_V_vsplat_R((int32_t)0xFF7FFFFF), none = Q6_V_vsplat_R(256);
    HVX_Vector l[8], at[8], bad = Q6_V_vzero(); float z[32] __attribute__((aligned(128)));
    #pragma unroll
    for (int i = 0; i < 8; i++) { l[i] = ((const HVX_Vector *)logits)[i]; at[i] = Q6_Vw_vadd_VwVw(*(const HVX_Vector *)ramp, Q6_V_vsplat_R(32 * i)); bad = Q6_V_vor_VV(bad, Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(l[i], ex), ex), -1)); }
    for (int s = 64; s >= 4; s >>= 1) bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, s));
    if (Q6_R_vextract_VR(bad, 0)) return SC3_MOE_ROUTE_ENAN;
    for (uint32_t k = 0; k < 8u; k++) {
        HVX_Vector m = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(l[0], l[1]), Q6_Vsf_vmax_VsfVsf(l[2], l[3])), Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(l[4], l[5]), Q6_Vsf_vmax_VsfVsf(l[6], l[7])));
        for (int s = 64; s >= 4; s >>= 1) m = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, s));
        HVX_Vector n = none; /* the first place with that value */
        #pragma unroll
        for (int i = 0; i < 8; i++) n = Q6_Vw_vmin_VwVw(n, Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(l[i], m), at[i], none));
        for (int s = 64; s >= 4; s >>= 1) n = Q6_Vw_vmin_VwVw(n, Q6_V_vror_VR(n, s));
        #pragma unroll
        for (int i = 0; i < 8; i++) l[i] = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(at[i], n), low, l[i]);
        const int32_t b = Q6_R_vextract_VR(m, 0); memcpy(&z[k], &b, 4); ids[k] = (uint32_t)Q6_R_vextract_VR(n, 0);
    }
    for (uint32_t k = 0; k < 8u; k++) if (ids[k] > 255u) return SC3_MOE_ROUTE_ENAN;
    for (uint32_t k = 8; k < 32u; k++) z[k] = z[0];
    *(HVX_Vector *)z = elem_exp2_hvx(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(*(HVX_Vector *)z, splat_sf(z[0])), splat_sf(1.4426950409f)));
    float sum = 0.0f; for (uint32_t k = 0; k < 8u; k++) sum += z[k];
    const float r = 1.0f / sum; for (uint32_t k = 0; k < 8u; k++) weights[k] = z[k] * r;
    return 0;
}
#endif
static int gate_up(struct sc3_moeo *o, dma_ring *r, uint32_t tid) {
    struct sc3_moep_job *j = o->j;
    uint32_t pushed = 0, f = 0;
    for (uint32_t s = 0; ; s++) { /* four shared strips, already queued; the experts' strips follow once the route is known */
        if (f == 0) f = atomic_load_explicit(&o->routed, memory_order_acquire);
        if (f == 1u && pushed == 0) for (; pushed < DEPTH; pushed++) if (push_piece(j, r, tid, pushed)) return -41;
        if (s == 4u) break;
        const uint32_t up = s >> 1, role = up ? SC3_MOEQ_SH_UP : SC3_MOEQ_SH_GATE;
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        KERN(tid, SC3_MOEO_GU, sc3_qk_strips(j->mode[role], sh_slot(j, tid, s), act_x(j, role), SC3_MOEP_D, 1u, (HVX_Vector *)(gu(j, SC3_MOEP_TOPK, up) + tid * 64u + (s & 1u) * 32u)));
    }
    if (f == 0) {
        const uint64_t t0 = qurt_timer_get_ticks(); ROUNDS
        while ((f = atomic_load_explicit(&o->routed, memory_order_acquire)) == 0)
            if (SC3_YIELD(), TOO_LATE(t0, DMA_US)) return -38;
    }
    if (f != 1u) return 0; /* the error is thread 7's */
    for (; pushed < DEPTH; pushed++) if (push_piece(j, r, tid, pushed)) return -41;
    for (uint32_t i = 0; i < NGU; i++) {
        const uint32_t up = (i >> 1) & 1u, role = up ? SC3_MOEQ_UP : SC3_MOEQ_GATE;
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        KERN(tid, SC3_MOEO_GU, sc3_qk_strips(j->mode[role], slot(j, tid, i), act_x(j, role), SC3_MOEP_D, 1u, (HVX_Vector *)(gu(j, i >> 2, up) + tid * 64u + (i & 1u) * 32u)));
        if (push_piece(j, r, tid, i + DEPTH)) return -41;
    }
    return 0; /* the first DEPTH pieces of down are on their way */
}
#ifdef SC3_QWEN4_MOE_LEAN
/* elem_swiglu, four vectors side by side and in the DSP's own number format in between: g u / (1 + exp(-g)), within 1e-5 of the exact value; the result is rounded to 8 bits next. */
static inline __attribute__((always_inline)) void swiglu4(const HVX_Vector *g, const HVX_Vector *u, HVX_Vector *o) {
    const HVX_Vector k = splat_sf(-1.4426950409f), top = splat_sf(100.0f), low = splat_sf(-100.0f), off = splat_sf(128.0f), i128 = Q6_V_vsplat_R(128), one = splat_sf(1.0f), two = splat_sf(2.0f), magic = Q6_V_vsplat_R(0x7EF311C3), sign = Q6_V_vsplat_R((int32_t)0x80000000);
    const HVX_Vector c0 = splat_sf(1.0f), c1 = splat_sf(0.693146987f), c2 = splat_sf(0.240229796f), c3 = splat_sf(0.0554835257f), c4 = splat_sf(0.00967847075f), c5 = splat_sf(0.00124430975f), c6 = splat_sf(0.000216905558f); HVX_Vector e[4], f[4], p[4], d[4], y[4];
#define EACH(...) _Pragma("unroll") for (int i = 0; i < 4; i++) { __VA_ARGS__ }
    EACH(const HVX_Vector z = SF(Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_vfmin_VsfVsf(Q6_Vsf_vfmax_VsfVsf(SF(MUL(g[i], k)), low), top), off)); e[i] = Q6_Vw_equals_Vsf(z); f[i] = SF(Q6_Vqf32_vsub_VsfVsf(z, Q6_Vsf_equals_Vw(e[i])));)
    EACH(p[i] = SF(Q6_Vqf32_vadd_Vqf32Vsf(MUL(c6, f[i]), c5));) EACH(p[i] = SF(Q6_Vqf32_vadd_Vqf32Vsf(MUL(p[i], f[i]), c4));) EACH(p[i] = SF(Q6_Vqf32_vadd_Vqf32Vsf(MUL(p[i], f[i]), c3));)
    EACH(p[i] = SF(Q6_Vqf32_vadd_Vqf32Vsf(MUL(p[i], f[i]), c2));) EACH(p[i] = SF(Q6_Vqf32_vadd_Vqf32Vsf(MUL(p[i], f[i]), c1));) EACH(p[i] = SF(Q6_Vqf32_vadd_Vqf32Vsf(MUL(p[i], f[i]), c0));)
    EACH(d[i] = SF(Q6_Vqf32_vadd_VsfVsf(Q6_Vw_vadd_VwVw(p[i], Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(e[i], i128), 23)), one)); y[i] = Q6_Vw_vsub_VwVw(magic, d[i]); d[i] = Q6_V_vxor_VV(d[i], sign);)
    for (int n = 0; n < 3; n++) EACH(y[i] = SF(MUL(y[i], SF(Q6_Vqf32_vadd_Vqf32Vsf(MUL(d[i], y[i]), two))));)
    EACH(o[i] = SF(MUL(SF(MUL(g[i], u[i])), y[i]));)
#undef EACH
}
#endif
#ifdef SC3_QWEN4_MOE_STREAM
/* This thread's 64 rows of expert e (SC3_MOEP_TOPK: the shared one): gate and up are there, what down reads replaces gate's. */
static int own_rows(struct sc3_moeo *o, uint32_t tid, uint32_t e) {
    struct sc3_moep_job *j = o->j; const uint32_t at = tid * 64u, b = tid >> 2;
    HVX_Vector *g = (HVX_Vector *)(gu(j, e, 0) + at); const HVX_Vector *u = (const HVX_Vector *)(gu(j, e, 1) + at), G[4] = { g[0], g[1], g[0], g[1] }, U[4] = { u[0], u[1], u[0], u[1] }; HVX_Vector h[4];
    swiglu4(G, U, h);
    if (e == SC3_MOEP_TOPK) for (uint32_t i = 0; i < 2u; i++) { ((HVX_Vector *)(j->gate_out + at))[i] = G[i]; ((HVX_Vector *)(j->up_out + at))[i] = U[i]; ((HVX_Vector *)(j->hid_out + at))[i] = h[i]; }
    g[0] = h[0]; g[1] = h[1];
    if (atomic_fetch_add_explicit(&o->rows[e][b], 1u, memory_order_acq_rel) != 3u) return 0;
    const int rc = sc3_qk_act(j->mode[e == SC3_MOEP_TOPK ? SC3_MOEQ_SH_DOWN : SC3_MOEQ_DOWN], gu(j, e, 0), act_h(j, e), b, b + 1u);
    atomic_fetch_add_explicit(&o->ready[e], 1u, memory_order_release);
    return rc;
}
/* Shares and, between them, pieces of the block after this one (o->more): a thread waits for them in the order it queued them. */
#ifdef SC3_QWEN4_AHEAD
static inline int dry(dma_ring *r) { /* all this thread has queued is there */
    const volatile dma_descriptor_2d *last = &r->desc[(r->push_idx - 1u) & r->idx_mask]; if (r->push_idx == r->pop_idx || last->done) return 1;
    gg_dmpoll(); return last->done; }
static int more_before(struct sc3_moeo *o, dma_ring *r, uint32_t tid, uint32_t i) { /* one piece, waited for before share i */
    const int rc = o->more(o->then_arg, r, tid); if (rc > 0) o->extra[tid][i]++; return rc < 0 ? rc : 0; }
#endif
static int next_share(struct sc3_moeo *o, dma_ring *r, uint32_t tid, uint32_t i) {
#ifdef SC3_QWEN4_AHEAD
    const int more = o->more && i + 1u < NSHARE && dry(r); /* behind the last share comes o->then */
#endif
    if (push_share(o->j, r, tid, i)) return -41;
#ifdef SC3_QWEN4_AHEAD
    if (more) return more_before(o, r, tid, i + 1u);
#endif
    return 0;
}
static int wait_share(struct sc3_moeo *o, dma_ring *r, uint32_t tid, uint32_t i) {
#ifdef SC3_QWEN4_AHEAD
    for (uint32_t n = o->extra[tid][i]; n; n--) if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
#else
    (void)o; (void)tid; (void)i;
#endif
    return gg_pop_timeout(r, DMA_US) <= 0 ? -41 : 0;
}
static int gate_up_stream(struct sc3_moeo *o, dma_ring *r, uint32_t tid) {
    struct sc3_moep_job *j = o->j; const uint32_t depth = share_depth(j); uint32_t pushed = 0, f = 0; int rc;
    for (uint32_t s = 0; ; s++) { /* the shared expert's two, already queued; the experts' follow once the route is known */
        if (f == 0) f = atomic_load_explicit(&o->routed, memory_order_acquire);
        if (f == 1u && pushed == 0) for (; pushed < depth; pushed++) if ((rc = next_share(o, r, tid, pushed)) != 0) return rc;
#ifdef SC3_QWEN4_AHEAD
        if (f == 0u && o->more && dry(r) && (rc = more_before(o, r, tid, 0u)) != 0) return rc;
#endif
        if (s == 2u) break;
        const uint32_t role = s ? SC3_MOEQ_SH_UP : SC3_MOEQ_SH_GATE;
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        KERN(tid, SC3_MOEO_GU, sc3_qk_strips(j->mode[role], shared_share(j, tid, s), act_x(j, role), SC3_MOEP_D, 2u, (HVX_Vector *)(gu(j, SC3_MOEP_TOPK, s) + tid * 64u)));
    }
    if ((rc = own_rows(o, tid, SC3_MOEP_TOPK)) != 0) return rc;
    if (f == 0) {
        const uint64_t t0 = qurt_timer_get_ticks(); ROUNDS
        while ((f = atomic_load_explicit(&o->routed, memory_order_acquire)) == 0) {
#ifdef SC3_QWEN4_AHEAD
            if (o->more && dry(r) && (rc = more_before(o, r, tid, 0u)) != 0) return rc;
#endif
            if (SC3_YIELD(), TOO_LATE(t0, DMA_US)) return -38;
        }
    }
    if (f != 1u) return 0; /* the error is thread 7's */
    for (; pushed < depth; pushed++) if ((rc = next_share(o, r, tid, pushed)) != 0) return rc;
    for (uint32_t i = 0; i < 2u * SC3_MOEP_TOPK; i++) {
        const uint32_t up = i & 1u, role = up ? SC3_MOEQ_UP : SC3_MOEQ_GATE;
        if ((rc = wait_share(o, r, tid, i)) != 0) return rc;
        KERN(tid, SC3_MOEO_GU, sc3_qk_strips(j->mode[role], share_at(j, tid, i), act_x(j, role), SC3_MOEP_D, 2u, (HVX_Vector *)(gu(j, i >> 1, up) + tid * 64u)));
        if ((rc = next_share(o, r, tid, i + depth)) != 0) return rc;
        if (up && (rc = own_rows(o, tid, i >> 1)) != 0) return rc;
    }
    return 0;
}
static int down_stream(struct sc3_moeo *o, dma_ring *r, uint32_t tid) {
    struct sc3_moep_job *j = o->j; const uint32_t depth = share_depth(j); HVX_Vector acc[8], w[8];
    for (uint32_t q = 0; q < 8u; q++) acc[q] = Q6_V_vzero();
    for (uint32_t e = 0; e <= SC3_MOEP_TOPK; e++) {
        const uint32_t sh = e == SC3_MOEP_TOPK, i = 2u * SC3_MOEP_TOPK + e;
        if (atomic_load_explicit(&o->ready[e], memory_order_acquire) != 2u) {
            const uint64_t t0 = qurt_timer_get_ticks(); ROUNDS
            while (atomic_load_explicit(&o->ready[e], memory_order_acquire) != 2u) {
                if (atomic_load_explicit(&o->err, memory_order_relaxed)) return 0; /* another thread has stopped */
                if (SC3_YIELD(), TOO_LATE(t0, DMA_US)) return -38;
            }
        }
        int rc = wait_share(o, r, tid, i); if (rc) return rc;
        KERN(tid, SC3_MOEO_DOWN, sc3_qk_strips(j->mode[sh ? SC3_MOEQ_SH_DOWN : SC3_MOEQ_DOWN], share_at(j, tid, i), act_h(j, e), SC3_MOEP_FF, 8u, w));
        if (!sh) { const HVX_Vector wgt = splat_sf(j->wgt[e]); for (uint32_t q = 0; q < 8u; q++) acc[q] = mac_qf(acc[q], w[q], wgt); }
        if ((rc = next_share(o, r, tid, i + depth)) != 0) return rc;
#ifdef SC3_QWEN4_AHEAD
        if (o->then && i + depth + 1u >= NSHARE) { rc = o->then(o->then_arg, r, tid); if (rc) return rc; }
#endif
    }
    const HVX_Vector g = splat_sf(j->g); HVX_Vector *dn = (HVX_Vector *)(j->down_out + tid * 256u), *mo = (HVX_Vector *)(j->moe_out + tid * 256u);
    for (uint32_t q = 0; q < 8u; q++) { dn[q] = w[q]; mo[q] = mac_qf(acc[q], w[q], g); }
    return 0;
}
#ifdef SC3_MOEO_BY_WORK
/* Shares by work, see sc3_moeo_by_work. A share's pieces in the order in which they come: gate and up of its 64 rows of an expert, expert by expert, then its strips of down, up to eight a piece, and those of the shared down */
static struct { uint8_t on, n[SC3_MOEP_NTH], gu[SC3_MOEP_NTH], lo[SC3_MOEP_NTH], rows[SC3_MOEP_NTH]; struct { uint8_t role, e, at, n; } p[SC3_MOEP_NTH][SC3_MOEO_ITEMS]; } ev;
#define EV_DOWN 16u /* strips of down that a share can have */
int sc3_moeo_by_work(const uint8_t *thread) {
    uint32_t load[SC3_MOEP_NTH] = { 0 }, own[SC3_MOEP_NTH] = { 0 }, k[SC3_MOEP_NTH] = { 0 }, nt = 0; ev.on = 0; if (!thread) return 0;
    for (uint32_t s = 0; s < SC3_MOEP_NTH; s++) { if (thread[s] >= SC3_MOEP_NTH) return -1; load[thread[s]]++; if (thread[s] >= nt) nt = thread[s] + 1u; } /* the shared expert's gate and up stay as they are: about half a piece a share */
    uint32_t with[SC3_MOEP_NTH]; for (uint32_t t = 0; t < nt; t++) { with[t] = load[t]; if (!load[t]) return -1; }
    for (uint32_t e = 0; e < SC3_MOEP_TOPK; e++) for (uint32_t at = 0; at < SC3_MOEP_NTH; at++) {
        uint32_t t = 0, s = SC3_MOEP_NTH; for (uint32_t i = 1; i < nt; i++) if (load[i] < load[t]) t = i;
        for (uint32_t i = 0; i < SC3_MOEP_NTH; i++) if (thread[i] == t && (s == SC3_MOEP_NTH || own[i] < own[s])) s = i;
        load[t] += 2u; own[s]++; if (k[s] + 2u > SC3_MOEO_ITEMS) return -1;
        for (uint32_t up = 0; up < 2u; up++) { ev.p[s][k[s]].role = up ? SC3_MOEQ_UP : SC3_MOEQ_GATE; ev.p[s][k[s]].e = (uint8_t)e; ev.p[s][k[s]].at = (uint8_t)(2u * at); ev.p[s][k[s]++].n = 2u; }
    }
    uint32_t lo = 0, seen[SC3_MOEP_NTH] = { 0 };
    for (uint32_t s = 0; s < SC3_MOEP_NTH; s++) { /* 64 strips of down */
        const uint32_t t = thread[s], all = 64u * (t + 1u) / nt - 64u * t / nt, i = seen[t]++, n = all * (i + 1u) / with[t] - all * i / with[t], c = n > 8u ? 2u : 1u;
        if (!n || n > EV_DOWN || k[s] + (SC3_MOEP_TOPK + 1u) * c > SC3_MOEO_ITEMS) return -1;
        ev.gu[s] = (uint8_t)k[s]; ev.lo[s] = (uint8_t)lo; ev.rows[s] = (uint8_t)n;
        for (uint32_t e = 0; e <= SC3_MOEP_TOPK; e++) for (uint32_t q = 0; q < c; q++) { const uint32_t a = n * q / c, b = n * (q + 1u) / c;
            ev.p[s][k[s]].role = e == SC3_MOEP_TOPK ? SC3_MOEQ_SH_DOWN : SC3_MOEQ_DOWN; ev.p[s][k[s]].e = (uint8_t)e; ev.p[s][k[s]].at = (uint8_t)(lo + a); ev.p[s][k[s]++].n = (uint8_t)(b - a); }
        ev.n[s] = (uint8_t)k[s]; lo += n;
    }
    if (lo != 64u) return -1;
    ev.on = 1; return 0;
}
/* the shared down of a share lies in one piece where the shared gate and up were: up to EV_DOWN strips have to fit there. With F16 and the like they do not: equal shares then */
static inline int ev_fits(const struct sc3_moep_job *j) { return ev.on && EV_DOWN * 16u * sc3_qk_tile_bytes(j->mode[SC3_MOEQ_SH_DOWN]) <= 2u * j->lay.sh; }
static inline uint32_t ev_strip(const struct sc3_moep_job *j, uint32_t tid, uint32_t i) { return (i < ev.gu[tid] ? 64u : 16u) * sc3_qk_tile_bytes(j->mode[ev.p[tid][i].role]); }
static inline uint8_t *ev_at(const struct sc3_moep_job *j, uint32_t tid, uint32_t i) {
    if (ev.p[tid][i].role == SC3_MOEQ_SH_DOWN) return shared_share(j, tid, 0u) + (ev.p[tid][i].at - ev.lo[tid]) * ev_strip(j, tid, i); /* where the shared gate and up were: room for 16 strips */
    return j->vtcm + tid * SC3_MOEQ_SLOT_T + i % j->lay.depth * j->lay.slot;
}
static int ev_next(struct sc3_moeo *o, dma_ring *r, uint32_t tid, uint32_t i) { /* next_share for these pieces */
    if (i >= ev.n[tid]) return 0;
    const struct sc3_moep_job *j = o->j; const int more = o->more && i + 1u < ev.n[tid] && dry(r); const uint32_t e = ev.p[tid][i].e, role = ev.p[tid][i].role, b = ev_strip(j, tid, i);
    const uint64_t from = role == SC3_MOEQ_GATE ? j->gate[e] : role == SC3_MOEQ_UP ? j->up[e] : role == SC3_MOEQ_DOWN ? j->down[e] : j->sh_down;
    if (push(r, ev_at(j, tid, i), from + (uint64_t)ev.p[tid][i].at * b, ev.p[tid][i].n * b)) return -41;
    return more ? more_before(o, r, tid, i + 1u) : 0;
}
static __attribute__((noinline)) int gate_up_even(struct sc3_moeo *o, dma_ring *r, uint32_t tid) { /* gate_up_stream for these pieces */
    struct sc3_moep_job *j = o->j; const uint32_t depth = share_depth(j); uint32_t pushed = 0, f = 0; int rc;
    for (uint32_t s = 0; ; s++) {
        if (f == 0) f = atomic_load_explicit(&o->routed, memory_order_acquire);
        if (f == 1u && pushed == 0) for (; pushed < depth; pushed++) if ((rc = ev_next(o, r, tid, pushed)) != 0) return rc;
        if (f == 0u && o->more && dry(r) && (rc = more_before(o, r, tid, 0u)) != 0) return rc;
        if (s == 2u) break;
        const uint32_t role = s ? SC3_MOEQ_SH_UP : SC3_MOEQ_SH_GATE;
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        KERN(tid, SC3_MOEO_GU, sc3_qk_strips(j->mode[role], shared_share(j, tid, s), act_x(j, role), SC3_MOEP_D, 2u, (HVX_Vector *)(gu(j, SC3_MOEP_TOPK, s) + tid * 64u)));
    }
    if ((rc = own_rows(o, tid, SC3_MOEP_TOPK)) != 0) return rc;
    if (f == 0) {
        const uint64_t t0 = qurt_timer_get_ticks(); ROUNDS
        while ((f = atomic_load_explicit(&o->routed, memory_order_acquire)) == 0) {
            if (o->more && dry(r) && (rc = more_before(o, r, tid, 0u)) != 0) return rc;
            if (SC3_YIELD(), TOO_LATE(t0, DMA_US)) return -38;
        }
    }
    if (f != 1u) return 0;
    for (; pushed < depth; pushed++) if ((rc = ev_next(o, r, tid, pushed)) != 0) return rc;
    for (uint32_t i = 0; i < ev.gu[tid]; i++) {
        const uint32_t role = ev.p[tid][i].role, up = role == SC3_MOEQ_UP, e = ev.p[tid][i].e, at = ev.p[tid][i].at;
        if ((rc = wait_share(o, r, tid, i)) != 0) return rc;
        KERN(tid, SC3_MOEO_GU, sc3_qk_strips(j->mode[role], ev_at(j, tid, i), act_x(j, role), SC3_MOEP_D, 2u, (HVX_Vector *)(gu(j, e, up) + at * 32u)));
        if ((rc = ev_next(o, r, tid, i + depth)) != 0) return rc;
        if (up && (rc = own_rows(o, at >> 1, e)) != 0) return rc; /* by rows, not by share: whoever finishes a block's fourth part rounds it */
    }
    return 0;
}
static __attribute__((noinline)) int down_even(struct sc3_moeo *o, dma_ring *r, uint32_t tid) { /* down_stream for these pieces */
    struct sc3_moep_job *j = o->j; const uint32_t depth = share_depth(j), lo = ev.lo[tid], rows = ev.rows[tid]; HVX_Vector acc[EV_DOWN], w[EV_DOWN];
    for (uint32_t q = 0; q < rows; q++) acc[q] = Q6_V_vzero();
    for (uint32_t i = ev.gu[tid]; i < ev.n[tid]; i++) {
        const uint32_t e = ev.p[tid][i].e, sh = e == SC3_MOEP_TOPK, a = ev.p[tid][i].at - lo, n = ev.p[tid][i].n;
        if (atomic_load_explicit(&o->ready[e], memory_order_acquire) != 2u) {
            const uint64_t t0 = qurt_timer_get_ticks(); ROUNDS
            while (atomic_load_explicit(&o->ready[e], memory_order_acquire) != 2u) {
                if (atomic_load_explicit(&o->err, memory_order_relaxed)) return 0;
                if (SC3_YIELD(), TOO_LATE(t0, DMA_US)) return -38;
            }
        }
        int rc = wait_share(o, r, tid, i); if (rc) return rc;
        KERN(tid, SC3_MOEO_DOWN, sc3_qk_strips(j->mode[ev.p[tid][i].role], ev_at(j, tid, i), act_h(j, e), SC3_MOEP_FF, n, w + a));
        if (!sh) { const HVX_Vector wgt = splat_sf(j->wgt[e]); for (uint32_t q = a; q < a + n; q++) acc[q] = mac_qf(acc[q], w[q], wgt); }
        if ((rc = ev_next(o, r, tid, i + depth)) != 0) return rc;
        if (o->then && i + depth + 1u >= ev.n[tid]) { rc = o->then(o->then_arg, r, tid); if (rc) return rc; }
    }
    const HVX_Vector g = splat_sf(j->g); HVX_Vector *dn = (HVX_Vector *)(j->down_out + lo * 32u), *mo = (HVX_Vector *)(j->moe_out + lo * 32u);
    for (uint32_t q = 0; q < rows; q++) { dn[q] = w[q]; mo[q] = mac_qf(acc[q], w[q], g); }
    return 0;
}
#endif
#endif
static int swiglu(struct sc3_moep_job *j) {
    float hid[SC3_MOEP_FF] __attribute__((aligned(128)));
    for (;;) {
        const uint32_t k = atomic_fetch_add_explicit(&j->next, 1, memory_order_acq_rel);
        if (k > 2u * (SC3_MOEP_TOPK + 1u)) return 0;
        if (k == 0) { /* longest serial task first */
            const float dot = gate_dot(j);
            j->dot = dot; j->g = elem_sigmoid_f32(dot);
            continue;
        }
        const uint32_t e = (k - 1u) >> 1, b = (k - 1u) & 1u, at = b * 256u;
        const float *g = gu(j, e, 0), *u = gu(j, e, 1);
#ifdef SC3_QWEN4_MOE_LEAN
        for (uint32_t v = 0; v < 8u; v += 4u) swiglu4((const HVX_Vector *)(g + at) + v, (const HVX_Vector *)(u + at) + v, (HVX_Vector *)(hid + at) + v);
#else
        elem_swiglu(g + at, u + at, hid + at, 256u);
#endif
        const int rc = sc3_qk_act(j->mode[e == SC3_MOEP_TOPK ? SC3_MOEQ_SH_DOWN : SC3_MOEQ_DOWN], hid, act_h(j, e), b, b + 1u);
        if (rc) return rc;
        if (e == SC3_MOEP_TOPK)
            for (uint32_t i = at; i < at + 256u; i += 32u) {
                *(HVX_Vector *)(j->gate_out + i) = *(const HVX_Vector *)(g + i);
                *(HVX_Vector *)(j->up_out + i) = *(const HVX_Vector *)(u + i);
                *(HVX_Vector *)(j->hid_out + i) = *(const HVX_Vector *)(hid + i);
            }
    }
}
static int down(struct sc3_moep_job *j, dma_ring *r, uint32_t tid) {
    HVX_Vector acc[8], o[8];
    for (uint32_t q = 0; q < 8u; q++) acc[q] = Q6_V_vzero();
    for (uint32_t i = 0; i < NDOWN + 2u; i++) {
        const uint32_t e = i >> 1, h = (i & 1u) * 4u, sh = i >= NDOWN;
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        KERN(tid, SC3_MOEO_DOWN, sc3_qk_strips(j->mode[sh ? SC3_MOEQ_SH_DOWN : SC3_MOEQ_DOWN], slot(j, tid, NGU + i), act_h(j, e), SC3_MOEP_FF, 4u, o + h));
        if (!sh) { const HVX_Vector wgt = splat_sf(j->wgt[e]); for (uint32_t q = h; q < h + 4u; q++) acc[q] = mac_qf(acc[q], o[q], wgt); }
        if (push_piece(j, r, tid, NGU + i + DEPTH)) return -41;
    }
    const HVX_Vector g = splat_sf(j->g);
    HVX_Vector *dn = (HVX_Vector *)(j->down_out + tid * 256u), *mo = (HVX_Vector *)(j->moe_out + tid * 256u);
    for (uint32_t q = 0; q < 8u; q++) { dn[q] = o[q]; mo[q] = mac_qf(acc[q], o[q], g); }
    return 0;
}
#ifdef SC3_QWEN4_MOE_STREAM
#define ROUTER_AT(j, tid) router_strip(j, tid)
#else
#define ROUTER_AT(j, tid) slot(j, tid, 0)
#endif
int sc3_moeo_step(struct sc3_moeo *o, dma_ring *r, uint32_t tid, uint32_t step) {
    struct sc3_moep_job *j = o->j;
    switch (step) {
    case SC3_MOEO_STAGE:
#ifdef SC3_QWEN4_AHEAD
    {   const int rc = stage(j, r, tid), n = rc == 0 && o->first && stream(j) ? o->first(o->then_arg, r, tid) : 0; if (n > 0) o->extra[tid][0] = (uint8_t)(o->extra[tid][0] + n); return rc ? rc : n < 0 ? n : 0; }
#else
        return stage(j, r, tid);
#endif
    case SC3_MOEO_ROUTER:
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        KERN(tid, SC3_MOEO_ROUTER, *(HVX_Vector *)(j->logits + tid * 32u) = ROUTER_STRIP(ROUTER_AT(j, tid), j->vtcm + SC3_MOEO_ACT_R));
        return 0;
    case SC3_MOEO_EXP:    return exp_share(o, tid);
#ifdef SC3_QWEN4_MOE_STREAM
#ifdef SC3_MOEO_BY_WORK
    case SC3_MOEO_GU:     return stream(j) ? ev_fits(j) ? gate_up_even(o, r, tid) : gate_up_stream(o, r, tid) : gate_up(o, r, tid);
#else
    case SC3_MOEO_GU:     return stream(j) ? gate_up_stream(o, r, tid) : gate_up(o, r, tid);
#endif
    case SC3_MOEO_SWIGLU: return stream(j) ? 0 : swiglu(j);
#ifdef SC3_MOEO_BY_WORK
    case SC3_MOEO_DOWN:   return stream(j) ? ev_fits(j) ? down_even(o, r, tid) : down_stream(o, r, tid) : down(j, r, tid);
#else
    case SC3_MOEO_DOWN:   return stream(j) ? down_stream(o, r, tid) : down(j, r, tid);
#endif
#else
    case SC3_MOEO_GU:     return gate_up(o, r, tid);
    case SC3_MOEO_SWIGLU: return swiglu(j);
    case SC3_MOEO_DOWN:   return down(j, r, tid);
#endif
    default: return -40;
    }
}
/* Wait for all threads at the end of a step. Every thread arrives at every step until one of them reports a stop. */
static int meet(struct sc3_moeo *o, uint32_t step, int rc) {
    int none = 0;
    if (rc) (void)atomic_compare_exchange_strong(&o->err, &none, rc);
    if (atomic_fetch_add_explicit(&o->arrived[step], 1u, memory_order_acq_rel) == SC3_MOEP_NTH - 1u) {
        o->stop[step] = atomic_load(&o->err);
        atomic_store_explicit(&o->open[step], 1u, memory_order_release);
    } else {
        const uint64_t t0 = qurt_timer_get_ticks(); ROUNDS
        while (atomic_load_explicit(&o->open[step], memory_order_acquire) == 0u)
            if (SC3_YIELD(), TOO_LATE(t0, 2u * DMA_US)) return -38;
    }
    return o->stop[step];
}
int sc3_moeo_run(struct sc3_moeo *o, dma_ring *r, uint32_t tid) {
    int stop = 0;
    for (uint32_t s = 0; s < SC3_MOEO_NSTEP && stop == 0; s++) {
        int rc = 0;
#ifdef SC3_QWEN4_MOE_LEAN
        if (s == SC3_MOEO_EXP) continue; /* the route starts from the logits */
#endif
#ifdef SC3_QK_PROF
        const uint64_t c0 = sc3_pf_cycles(), w0 = r->pf_wait;
#endif
        if (s == SC3_MOEO_GU && tid == SC3_MOEP_NTH - 1u) {
            rc = o->route(o->ctx);
            atomic_store_explicit(&o->routed, rc ? 2u : 1u, memory_order_release);
        }
        const int src = sc3_moeo_step(o, r, tid, s);
#ifdef SC3_QK_PROF
        const uint64_t c1 = sc3_pf_cycles(); sc3_moeo_pf[tid][s][0] += c1 - c0; sc3_moeo_pf[tid][s][1] += r->pf_wait - w0;
#endif
#ifdef SC3_QWEN4_MOE_STREAM
        if (s == SC3_MOEO_GU && stream(o->j)) { /* on to down without a stop; an error ends the others' waiting, and all threads meet after down */
            if ((rc = rc ? rc : src) != 0) { int none = 0; atomic_compare_exchange_strong(&o->err, &none, rc); s = SC3_MOEO_DOWN; stop = meet(o, s, rc); } else s = SC3_MOEO_SWIGLU;
        } else
#endif
        stop = meet(o, s, rc ? rc : src);
#ifdef SC3_QK_PROF
        sc3_moeo_pf[tid][s][2] += sc3_pf_cycles() - c1;
#endif
    }
    if (stop) { const int drc = sc3_moeo_drain(r); return drc ? drc : stop; }
    return 0;
}
#ifdef SC3_TWO_TOK
#include "sc3_moe_two.inc"
#ifdef SC3_PP_SMALL
#include "sc3_moe_few.inc"
#endif
#endif
