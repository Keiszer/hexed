/* See sc3_moe_two.h. Included at the end of sc3_qwen4_moe_opt.c, whose helpers it uses. */
#include "sc3_moe_two.h"
#define SHARED(t) (16u + (t))
static inline uint32_t act_role2(const struct sc3_moe2 *o, uint32_t role) {
    for (uint32_t k = SC3_MOEQ_GATE; ; k++) if (k != SC3_MOEQ_DOWN && o->mode[k] == o->mode[role]) return k;
}
static inline uint8_t *act_x2(const struct sc3_moe2 *o, uint32_t role, uint32_t t) {
    const uint32_t k = act_role2(o, role);
    return o->vtcm + SC3_MOE2_ACT_X + (t * 4u + (k < SC3_MOEQ_DOWN ? k - 1u : k - 2u)) * SC3_MOE2_ACT_X_T;
}
static inline uint8_t *act_h2(const struct sc3_moe2 *o, uint32_t res) { return o->vtcm + SC3_MOE2_ACT_H + res * SC3_MOE2_ACT_H_T; }
static inline float *gu2(const struct sc3_moe2 *o, uint32_t res, uint32_t up) { return (float *)(o->vtcm + SC3_MOE2_GU + res * 4096u) + up * SC3_MOEP_FF; }
static inline HVX_Vector *dn2(const struct sc3_moe2 *o, uint32_t tid, uint32_t res) { return (HVX_Vector *)(o->vtcm + SC3_MOE2_DN + tid * 0x4000u + res * 1024u); }
static inline uint8_t *slot2(const struct sc3_moe2 *o, uint32_t tid, uint32_t i) { return o->vtcm + (tid * DEPTH + i % DEPTH) * SC3_MOE2_SLOT; }
static inline uint8_t *sh_slot2(const struct sc3_moe2 *o, uint32_t tid, uint32_t s) { return o->vtcm + SC3_MOE2_SH + (tid * 4u + s) * SC3_MOEO_SH_SLOT; }

int sc3_moe2_ok(const uint32_t mode[7], uint32_t vtcm_size) {
    if (mode[SC3_MOEQ_ROUTER] != 701u || SC3_MOE2_VTCM > vtcm_size) return 0;
    for (uint32_t k = SC3_MOEQ_GATE; k <= SC3_MOEQ_SH_DOWN; k++) {
        const uint32_t dn = k == SC3_MOEQ_DOWN || k == SC3_MOEQ_SH_DOWN, sh = k == SC3_MOEQ_SH_GATE || k == SC3_MOEQ_SH_UP;
        if (sc3_qk_tile_bytes(mode[k]) == 0u || 64u * sc3_qk_tile_bytes(mode[k]) > (sh ? SC3_MOEO_SH_SLOT : SC3_MOE2_SLOT) ||
            sc3_qk_act_bytes(mode[k], dn ? SC3_MOEP_FF : SC3_MOEP_D) > (dn ? SC3_MOE2_ACT_H_T : SC3_MOE2_ACT_X_T)) return 0;
    }
    return 1;
}
void sc3_moe2_reset(struct sc3_moe2 *o) {
    atomic_store_explicit(&o->sync.err, 0, memory_order_relaxed);
    atomic_store_explicit(&o->sync.routed, 0u, memory_order_relaxed);
    atomic_store_explicit(&o->next, 0u, memory_order_relaxed);
    atomic_store_explicit(&o->second, 0u, memory_order_relaxed);
    for (uint32_t k = 0; k < SC3_MOEO_NSTEP; k++) {
        atomic_store_explicit(&o->sync.arrived[k], 0u, memory_order_relaxed);
        atomic_store_explicit(&o->sync.open[k], 0u, memory_order_relaxed);
        o->sync.stop[k] = 0;
    }
}
/* One set of rows for the tokens whose input is given. */
static void strips_for(uint32_t mode, const uint8_t *w, const uint8_t *const act[2], uint32_t K, uint32_t n, HVX_Vector *out[2]) {
    if (act[0] && act[1] && sc3_qk_two_ok(mode)) { sc3_qk_strips2(mode, w, act, K, n, out); return; }
    for (uint32_t t = 0; t < 2u; t++) if (act[t]) sc3_qk_strips(mode, w, act[t], K, n, out[t]);
}
/* The thread's transfers after the shared strips, in order: experts' gate and up, experts' down, the shared down. */
static int push_piece2(const struct sc3_moe2 *o, dma_ring *r, uint32_t tid, uint32_t i) {
    const uint32_t ngu = 4u * o->ne, ndown = 2u * o->ne;
    uint64_t va; uint32_t n;
    if (i >= ngu + ndown + 2u) return 0;
    if (i < ngu) {
        const uint32_t up = (i >> 1) & 1u;
        n = 64u * sc3_qk_tile_bytes(o->mode[up ? SC3_MOEQ_UP : SC3_MOEQ_GATE]);
        va = (up ? o->up[i >> 2] : o->gate[i >> 2]) + (uint64_t)(2u * tid + (i & 1u)) * n;
    } else {
        const uint32_t d = i - ngu, sh = d >= ndown;
        n = 64u * sc3_qk_tile_bytes(o->mode[sh ? SC3_MOEQ_SH_DOWN : SC3_MOEQ_DOWN]);
        va = (sh ? o->sh_down : o->down[d >> 1]) + (uint64_t)(2u * tid + (d & 1u)) * n;
    }
    return push(r, slot2(o, tid, i), va, n);
}
static int stage2(struct sc3_moe2 *o, dma_ring *r, uint32_t tid) {
    int rc = push(r, slot2(o, tid, 0), o->router + tid * 131072ull, 131072u);
    for (uint32_t s = 0; s < 4u && rc == 0; s++) {
        const uint32_t up = s >> 1, n = 64u * sc3_qk_tile_bytes(o->mode[up ? SC3_MOEQ_SH_UP : SC3_MOEQ_SH_GATE]);
        rc = push(r, sh_slot2(o, tid, s), (up ? o->sh_up : o->sh_gate) + (uint64_t)(2u * tid + (s & 1u)) * n, n);
    }
    for (uint32_t t = 0; t < 2u && rc == 0; t++) {
        rc = sc3_qk_act(701u, o->x[t], o->vtcm + SC3_MOE2_ACT_R + t * 0x40000u, tid, tid + 1u);
        for (uint32_t k = SC3_MOEQ_GATE; k <= SC3_MOEQ_SH_UP && rc == 0; k++)
            if (k != SC3_MOEQ_DOWN && act_role2(o, k) == k) rc = sc3_qk_act(o->mode[k], o->x[t], act_x2(o, k, t), tid, tid + 1u);
    }
    return rc;
}
/* exp_share for one token */
static int exp_share2(const float *logits, float *probs, uint32_t tid) {
    const HVX_Vector *l = (const HVX_Vector *)logits;
    float t[32] __attribute__((aligned(128)));
    HVX_Vector m = l[0];
    for (uint32_t i = 0; i < 32u; i++) { uint32_t u; memcpy(&u, &logits[tid * 32u + i], 4); if ((u & 0x7F800000u) == 0x7F800000u) return SC3_MOE_ROUTE_ENAN; }
    for (uint32_t i = 1; i < 8u; i++) m = Q6_Vsf_vmax_VsfVsf(m, l[i]);
    for (uint32_t s = 64u; s >= 4u; s >>= 1) m = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, s));
    *(HVX_Vector *)t = m;
    for (uint32_t i = 0; i < 32u; i++) probs[tid * 32u + i] = expf(Q6_R_sfsub_RR(logits[tid * 32u + i], t[0]));
    return 0;
}
int sc3_moe2_route(struct sc3_moe2 *o) {
    memset(o->rank, 0xFF, sizeof o->rank); o->ne = 0;
    for (uint32_t t = 0; t < 2u; t++) for (uint32_t s = 0; s < SC3_MOEP_TOPK; s++) {
        uint32_t i = 0;
        while (i < o->ne && o->expert[i] != o->ids[t][s]) i++;
        if (i == o->ne) o->expert[o->ne++] = o->ids[t][s];
        o->rank[t][i] = (uint8_t)s;
    }
    return o->sync.route(o->sync.ctx);
}
static int gate_up2(struct sc3_moe2 *o, dma_ring *r, uint32_t tid) {
    uint32_t pushed = 0, f = 0;
    for (uint32_t s = 0; ; s++) { /* as gate_up */
        if (f == 0) f = atomic_load_explicit(&o->sync.routed, memory_order_acquire);
        if (f == 1u && pushed == 0) for (; pushed < DEPTH; pushed++) if (push_piece2(o, r, tid, pushed)) return -41;
        if (s == 4u) break;
        const uint32_t up = s >> 1, role = up ? SC3_MOEQ_SH_UP : SC3_MOEQ_SH_GATE, at = tid * 64u + (s & 1u) * 32u;
        const uint8_t *const act[2] = { act_x2(o, role, 0), act_x2(o, role, 1) };
        HVX_Vector *out[2] = { (HVX_Vector *)(gu2(o, SHARED(0), up) + at), (HVX_Vector *)(gu2(o, SHARED(1), up) + at) };
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        strips_for(o->mode[role], sh_slot2(o, tid, s), act, SC3_MOEP_D, 1u, out);
    }
    if (f == 0) {
        const uint64_t t0 = qurt_timer_get_ticks();
        while ((f = atomic_load_explicit(&o->sync.routed, memory_order_acquire)) == 0)
            if (SC3_YIELD(), QURT_TIMER_TIMETICK_TO_US(qurt_timer_get_ticks() - t0) > DMA_US) return -38;
    }
    if (f != 1u) return 0; /* the error is thread 7's */
    for (; pushed < DEPTH; pushed++) if (push_piece2(o, r, tid, pushed)) return -41;
    for (uint32_t i = 0; i < 4u * o->ne; i++) {
        const uint32_t up = (i >> 1) & 1u, role = up ? SC3_MOEQ_UP : SC3_MOEQ_GATE, at = tid * 64u + (i & 1u) * 32u;
        const uint8_t *act[2]; HVX_Vector *out[2];
        for (uint32_t t = 0; t < 2u; t++) {
            const uint32_t k = o->rank[t][i >> 2];
            act[t] = k == 0xFFu ? NULL : act_x2(o, role, t); out[t] = k == 0xFFu ? NULL : (HVX_Vector *)(gu2(o, t * 8u + k, up) + at);
        }
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        strips_for(o->mode[role], slot2(o, tid, i), act, SC3_MOEP_D, 1u, out);
        if (push_piece2(o, r, tid, i + DEPTH)) return -41;
    }
    return 0; /* the first DEPTH pieces of down are on their way */
}
static int swiglu2(struct sc3_moe2 *o) {
    float hid[SC3_MOEP_FF] __attribute__((aligned(128)));
    for (;;) {
        const uint32_t k = atomic_fetch_add_explicit(&o->next, 1, memory_order_acq_rel);
        if (k >= 2u + 2u * SC3_MOE2_NRES) return 0;
        if (k < 2u) { /* longest serial tasks first */
            float dot = 0.0f;
            for (uint32_t i = 0; i < SC3_MOEP_D; i++) dot = Q6_R_sfmpyacc_RR(dot, o->gate_vec[i], o->x[k][i]);
            o->g[k] = elem_sigmoid_f32(dot);
            continue;
        }
        const uint32_t e = (k - 2u) >> 1, b = k & 1u, at = b * 256u;
        elem_swiglu(gu2(o, e, 0) + at, gu2(o, e, 1) + at, hid + at, 256u);
        const int rc = sc3_qk_act(o->mode[e >= SHARED(0) ? SC3_MOEQ_SH_DOWN : SC3_MOEQ_DOWN], hid, act_h2(o, e), b, b + 1u);
        if (rc) return rc;
    }
}
static int down2(struct sc3_moe2 *o, dma_ring *r, uint32_t tid) {
    const uint32_t ngu = 4u * o->ne, ndown = 2u * o->ne;
    HVX_Vector sh[2][8];
    for (uint32_t i = 0; i < ndown + 2u; i++) {
        const uint32_t h = (i & 1u) * 4u, s = i >= ndown;
        const uint8_t *act[2]; HVX_Vector *out[2];
        for (uint32_t t = 0; t < 2u; t++) {
            const uint32_t k = s ? 0u : o->rank[t][i >> 1], e = s ? SHARED(t) : t * 8u + k;
            act[t] = k == 0xFFu ? NULL : act_h2(o, e); out[t] = k == 0xFFu ? NULL : (s ? sh[t] : dn2(o, tid, e)) + h;
        }
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        strips_for(o->mode[s ? SC3_MOEQ_SH_DOWN : SC3_MOEQ_DOWN], slot2(o, tid, ngu + i), act, SC3_MOEP_FF, 4u, out);
        if (push_piece2(o, r, tid, ngu + i + DEPTH)) return -41;
    }
    for (uint32_t t = 0; t < 2u; t++) { /* each token's sum in its own order */
        HVX_Vector acc[8], *mo = (HVX_Vector *)(o->out[t] + tid * 256u);
        for (uint32_t q = 0; q < 8u; q++) acc[q] = Q6_V_vzero();
        for (uint32_t k = 0; k < SC3_MOEP_TOPK; k++) {
            const HVX_Vector wgt = splat_sf(o->wgt[t][k]), *v = dn2(o, tid, t * 8u + k);
            for (uint32_t q = 0; q < 8u; q++) acc[q] = mac_qf(acc[q], v[q], wgt);
        }
        const HVX_Vector g = splat_sf(o->g[t]);
        for (uint32_t q = 0; q < 8u; q++) mo[q] = mac_qf(acc[q], sh[t][q], g);
    }
    return 0;
}
int sc3_moe2_step(struct sc3_moe2 *o, dma_ring *r, uint32_t tid, uint32_t step) {
    int rc = 0;
    switch (step) {
    case SC3_MOEO_STAGE:  return stage2(o, r, tid);
    case SC3_MOEO_ROUTER:
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        for (uint32_t t = 0; t < 2u; t++) *(HVX_Vector *)(o->logits[t] + tid * 32u) = strip_701(slot2(o, tid, 0), o->vtcm + SC3_MOE2_ACT_R + t * 0x40000u);
        return 0;
    case SC3_MOEO_EXP:
        for (uint32_t t = 0; t < 2u && rc == 0; t++) rc = exp_share2(o->logits[t], o->probs[t], tid);
        return rc;
    case SC3_MOEO_GU:     return gate_up2(o, r, tid);
    case SC3_MOEO_SWIGLU: return swiglu2(o);
    case SC3_MOEO_DOWN:   return down2(o, r, tid);
    default: return -40;
    }
}
int sc3_moe2_run(struct sc3_moe2 *o, dma_ring *r, uint32_t tid) {
    int stop = 0;
    for (uint32_t s = 0; s < SC3_MOEO_NSTEP && stop == 0; s++) {
        int rc = 0;
        if (s == SC3_MOEO_GU && tid == SC3_MOEP_NTH - 2u) { /* token 1's choice, while thread 7 makes token 0's */
            (void)sc3_moeo_select(o->probs[1], o->ids[1], o->wgt[1]);
            atomic_store_explicit(&o->second, 1u, memory_order_release);
        }
        if (s == SC3_MOEO_GU && tid == SC3_MOEP_NTH - 1u) {
            rc = sc3_moeo_select(o->probs[0], o->ids[0], o->wgt[0]);
            const uint64_t t0 = qurt_timer_get_ticks();
            while (rc == 0 && atomic_load_explicit(&o->second, memory_order_acquire) == 0u)
                if (SC3_YIELD(), QURT_TIMER_TIMETICK_TO_US(qurt_timer_get_ticks() - t0) > DMA_US) rc = -38;
            if (rc == 0) rc = sc3_moe2_route(o);
            atomic_store_explicit(&o->sync.routed, rc ? 2u : 1u, memory_order_release);
        }
        const int src = sc3_moe2_step(o, r, tid, s);
        stop = meet(&o->sync, s, rc ? rc : src);
    }
    if (stop) { const int drc = sc3_moeo_drain(r); return drc ? drc : stop; }
    return 0;
}
