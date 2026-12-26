/* See sc3_moe_any.h. DSP-only. */
#include "sc3_moe_any.h"
#include "elem_hvx.h"
#include <string.h>

#define NT      SC3_QK_NT
#define DMA_US  20000000ull
#define PER_MAX 4u              /* strips per transfer */
#define XFER    0x20000u        /* wider strips still go one per transfer */

static inline HVX_Vector splat_sf(float f) { int32_t b; memcpy(&b, &f, 4); return Q6_V_vsplat_R(b); }
/* sf(s * v + acc), as in sc3_qwen4_moe_pool.c */
static inline HVX_Vector mac_qf(HVX_Vector acc, HVX_Vector v, HVX_Vector s) {
    HVX_Vector o;
    __asm__("{ %0.qf32 = vmpy(%1.sf,%2.sf) }\n\t{ %0.qf32 = vadd(%0.qf32,%3.sf) }\n\t{ %0.sf = %0.qf32 }"
            : "=&v"(o) : "v"(s), "v"(v), "v"(acc));
    return o;
}
static inline int float_mode(uint32_t m) { return m == 701u || m == 702u; }
static inline uint32_t strip_bytes(uint32_t mode, uint32_t K) { return K / 32u * sc3_qk_tile_bytes(mode); }

int sc3_moea_plan(const struct sc3_moea_size *z, uint32_t vtcm_size, struct sc3_moea_map *m) {
    memset(m, 0, sizeof(*m));
    if (z->n_experts == 0u || z->n_experts > SC3_MOEA_NEXP) return SC3_MOEA_E_EXPERTS;
    if (z->topk == 0u || z->topk > SC3_MOEA_TOPK || z->topk > z->n_experts) return SC3_MOEA_E_USED;
    if (z->D == 0u || z->D % 256u || z->D > SC3_MOEA_WIDTH) return SC3_MOEA_E_WIDTH;
    if (z->FF == 0u || z->FF % 256u || z->FF > SC3_MOEA_WIDTH) return SC3_MOEA_E_FFN;
    if (z->SH % 256u || z->SH > SC3_MOEA_WIDTH) return SC3_MOEA_E_SHARED;
    const uint32_t nr = z->SH ? 7u : 4u;
    uint32_t wide = 0;
    for (uint32_t k = SC3_MOEA_GATE; k < nr; k++) {
        const uint32_t K = k == SC3_MOEA_DOWN ? z->FF : k == SC3_MOEA_SH_DOWN ? z->SH : z->D;
        if (!sc3_qk_tile_bytes(z->mode[k]) || float_mode(z->mode[k])) return SC3_MOEA_E_FORMAT;
#ifdef SC3_ALL_FORMATS
        if (SC3_QK_ROW_SCALED(z->mode[k])) return SC3_MOEA_E_FORMAT;
#endif
        const uint32_t b = (strip_bytes(z->mode[k], K) + 127u) & ~127u;
        if (b > wide) wide = b;
    }
    if (!sc3_qk_tile_bytes(z->mode[SC3_MOEA_ROUTER])) return SC3_MOEA_E_ROUTER;
#ifdef SC3_ALL_FORMATS
    const uint32_t rneed = sc3_qk_map_of(z->mode[SC3_MOEA_ROUTER], z->D).need;
    if (SC3_QK_ROW_SCALED(z->mode[SC3_MOEA_ROUTER]) || rneed == 0u || rneed > vtcm_size) return SC3_MOEA_E_ROUTER;
#else
    if (SC3_QK_VTCM > vtcm_size) return SC3_MOEA_E_ROUTER;
#endif
    /* staged inputs and gate/up from the top down, the weight slots in what is left; 64-bit sums, checked once */
    uint64_t used = 0;
    uint32_t at[7] = {0};
#define TAKE(n) (used += ((uint64_t)(n) + 127u) & ~127ull, used)
    const uint64_t h_step = sc3_qk_act_bytes(z->mode[SC3_MOEA_DOWN], z->FF);
    const uint64_t gu = TAKE((uint64_t)z->topk * 8u * z->FF + 8ull * z->SH), h = TAKE(z->topk * h_step);
    const uint64_t sh = z->SH ? TAKE(sc3_qk_act_bytes(z->mode[SC3_MOEA_SH_DOWN], z->SH)) : used;
    for (uint32_t k = SC3_MOEA_GATE; k < nr; k++) {
        uint32_t same = 0;
        if (k == SC3_MOEA_DOWN || k == SC3_MOEA_SH_DOWN) continue;
        for (uint32_t q = SC3_MOEA_GATE; q < k; q++) if (q != SC3_MOEA_DOWN && z->mode[q] == z->mode[k]) { same = q; break; }
        if (same) { at[k] = at[same]; continue; }
        TAKE(sc3_qk_act_bytes(z->mode[k], z->D));
        if (used > vtcm_size) return SC3_MOEA_E_FIT;
        at[k] = (uint32_t)used;
    }
#undef TAKE
    if (used >= vtcm_size) return SC3_MOEA_E_FIT;
    m->slot_t = (uint32_t)((vtcm_size - used) / NT) & ~127u;
    m->depth = m->slot_t / wide;
    if (m->depth < 2u) return SC3_MOEA_E_FIT;
    if (m->depth > 4u) m->depth = 4u;
    m->slot = (m->slot_t / m->depth) & ~127u;
    m->gu = (uint32_t)(vtcm_size - gu) & ~127u; m->act_h = (uint32_t)(vtcm_size - h) & ~127u; m->act_h_step = (uint32_t)h_step;
    m->act_sh = (uint32_t)(vtcm_size - sh) & ~127u;
    for (uint32_t k = SC3_MOEA_GATE; k < nr; k++) if (at[k]) m->act_x[k] = (vtcm_size - at[k]) & ~127u;
    m->need = vtcm_size;
    return SC3_MOEA_OK;
}

static inline float *gu_of(const struct sc3_moea *j, uint32_t e, uint32_t up) { /* e == topk: the shared expert */
    return (float *)(j->vtcm + j->m.gu) + (uint64_t)e * 2u * j->z.FF + up * (e == j->z.topk ? j->z.SH : j->z.FF);
}
static inline uint8_t *act_h(const struct sc3_moea *j, uint32_t e) {
    return j->vtcm + (e == j->z.topk ? j->m.act_sh : j->m.act_h + e * j->m.act_h_step);
}

/* A thread's transfers of one phase: its rows of each matrix in turn, up to four strips at a time. */
struct piece { uint32_t mat, first, n; };      /* n 0: no more */
struct walk { uint32_t mat, at; };
struct matrix { uint64_t w; uint32_t mode, R, K, e, up; };
static uint32_t n_mats(const struct sc3_moea *j) { return (j->phase == SC3_MOEA_PH_GU ? 2u : 1u) * (j->z.topk + (j->z.SH ? 1u : 0u)); }
static struct matrix mat_of(const struct sc3_moea *j, uint32_t i) {
    struct matrix a;
    const uint32_t gu = j->phase == SC3_MOEA_PH_GU;
    a.e = gu ? i >> 1 : i; a.up = gu ? i & 1u : 0u;
    const uint32_t sh = a.e == j->z.topk, ff = sh ? j->z.SH : j->z.FF;
    if (gu) {
        a.R = ff; a.K = j->z.D;
        a.mode = j->z.mode[(sh ? SC3_MOEA_SH_GATE : SC3_MOEA_GATE) + a.up];
        a.w = sh ? (a.up ? j->sh_up : j->sh_gate) : a.up ? j->up[a.e] : j->gate[a.e];
    } else {
        a.R = j->z.D; a.K = ff;
        a.mode = j->z.mode[sh ? SC3_MOEA_SH_DOWN : SC3_MOEA_DOWN];
        a.w = sh ? j->sh_down : j->down[a.e];
    }
    return a;
}
static inline uint32_t share(uint32_t strips, uint32_t tid) { return strips * tid / NT; }
static struct piece step(const struct sc3_moea *j, uint32_t tid, struct walk *k) {
    struct piece p = { 0, 0, 0 };
    for (; k->mat < n_mats(j); k->mat++, k->at = 0) {
        const struct matrix a = mat_of(j, k->mat);
        const uint32_t s0 = share(a.R / 32u, tid) + k->at, s1 = share(a.R / 32u, tid + 1u), b = strip_bytes(a.mode, a.K);
        if (s0 >= s1) continue;
        uint32_t per = (j->m.slot < XFER ? j->m.slot : XFER) / b;
        if (per > PER_MAX) per = PER_MAX;
        /* The plan made a slot at least one strip. With an odd number of 256-column blocks the strips of some formats end
         * inside a vector, and the next one would start there: such strips each get their own slot. */
        if (per == 0u || b % 128u) per = 1u;
        p.mat = k->mat; p.first = s0; p.n = s1 - s0 < per ? s1 - s0 : per;
        k->at += p.n;
        break;
    }
    return p;
}
static int drained(dma_ring *r, int rc) {
    while (r->push_idx != r->pop_idx) if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
    return rc;
}
/* Streams the phase's weights and hands each piece to the kernels; the queue stays filled from matrix to matrix. */
static int stream(struct sc3_moea *j, dma_ring *r, uint32_t tid, HVX_Vector *acc, HVX_Vector *last) {
    uint8_t *slots = j->vtcm + tid * j->m.slot_t;
    struct walk in = { 0, 0 }, done = { 0, 0 };
    uint32_t pushed = 0, popped = 0, more = 1;
    HVX_Vector o[PER_MAX];
    for (;;) {
        while (more && pushed < popped + j->m.depth) {
            const struct piece p = step(j, tid, &in);
            if (p.n == 0u) { more = 0; break; }
            const struct matrix a = mat_of(j, p.mat);
            const uint32_t b = strip_bytes(a.mode, a.K);
            if (!gg_push(r, (dma_addr_t)(uintptr_t)(slots + (pushed % j->m.depth) * j->m.slot), (dma_addr_t)(a.w + (uint64_t)p.first * b), p.n * b))
                return drained(r, -41);
            pushed++;
        }
        if (popped == pushed) return 0;
        const struct piece p = step(j, tid, &done);
        const struct matrix a = mat_of(j, p.mat);
        const uint8_t *w = slots + (popped % j->m.depth) * j->m.slot;
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        popped++;
        if (j->phase == SC3_MOEA_PH_GU) {
            const uint32_t role = (a.e == j->z.topk ? SC3_MOEA_SH_GATE : SC3_MOEA_GATE) + a.up;
            sc3_qk_strips(a.mode, w, j->vtcm + j->m.act_x[role], a.K, p.n, (HVX_Vector *)(gu_of(j, a.e, a.up) + p.first * 32u));
            continue;
        }
        const uint32_t q0 = p.first - share(a.R / 32u, tid);
        sc3_qk_strips(a.mode, w, act_h(j, a.e), a.K, p.n, o);
        if (a.e == j->z.topk) { for (uint32_t q = 0; q < p.n; q++) last[q0 + q] = o[q]; continue; }
        const HVX_Vector wgt = splat_sf(j->wgt[a.e]);
        for (uint32_t q = 0; q < p.n; q++) acc[q0 + q] = mac_qf(acc[q0 + q], o[q], wgt);
    }
}
static int stage_x(const struct sc3_moea *j, uint32_t tid) {
    const uint32_t nb = j->z.D / 256u, nr = j->z.SH ? SC3_MOEA_SH_DOWN : SC3_MOEA_DOWN;
    for (uint32_t k = SC3_MOEA_GATE; k < nr; k++) {
        uint32_t dup = 0;
        if (k == SC3_MOEA_DOWN) continue;
        for (uint32_t q = SC3_MOEA_GATE; q < k; q++) dup |= q != SC3_MOEA_DOWN && j->m.act_x[q] == j->m.act_x[k];
        if (dup) continue;
        const int rc = sc3_qk_act(j->z.mode[k], j->x, j->vtcm + j->m.act_x[k], share(nb, tid), share(nb, tid + 1u));
        if (rc) return rc;
    }
    return 0;
}
/* gate, up -> staged hidden values, 256 columns at a time */
static int swiglu(struct sc3_moea *j) {
    float hid[256] __attribute__((aligned(128)));
    const uint32_t per = j->z.FF / 256u, n = j->z.topk * per + j->z.SH / 256u;
    for (;;) {
        uint32_t k = atomic_fetch_add_explicit(&j->next, 1, memory_order_acq_rel);
        if (k > n) return 0;
        if (k == 0) { /* longest serial task first */
            float dot = 0.0f;
            if (j->z.SH && j->gate_vec) for (uint32_t i = 0; i < j->z.D; i++) dot = Q6_R_sfmpyacc_RR(dot, j->gate_vec[i], j->x[i]);
            j->dot = dot;
            continue;
        }
        k--;
        const uint32_t sh = k >= j->z.topk * per, e = sh ? j->z.topk : k / per, b = sh ? k - j->z.topk * per : k % per;
        const uint32_t mode = j->z.mode[sh ? SC3_MOEA_SH_DOWN : SC3_MOEA_DOWN];
        elem_swiglu(gu_of(j, e, 0) + b * 256u, gu_of(j, e, 1) + b * 256u, hid, 256u);
        const int rc = sc3_qk_act(mode, hid, act_h(j, e) + b * sc3_qk_act_bytes(mode, 256u), 0u, 1u);
        if (rc) return rc;
    }
}
static int down(struct sc3_moea *j, dma_ring *r, uint32_t tid) {
    HVX_Vector acc[SC3_MOEA_WIDTH / 32u / NT], last[SC3_MOEA_WIDTH / 32u / NT];
    const uint32_t s0 = share(j->z.D / 32u, tid), n = share(j->z.D / 32u, tid + 1u) - s0;
    for (uint32_t q = 0; q < n; q++) acc[q] = last[q] = Q6_V_vzero();
    const int rc = stream(j, r, tid, acc, last);
    if (rc) return rc;
    HVX_Vector *o = (HVX_Vector *)(j->out + s0 * 32u);
    const HVX_Vector g = splat_sf(j->g);
    for (uint32_t q = 0; q < n; q++) o[q] = j->z.SH ? mac_qf(acc[q], last[q], g) : acc[q];
    return 0;
}
int sc3_moea_worker(struct sc3_moea *j, dma_ring *r, uint32_t tid) {
    if (j->phase == SC3_MOEA_PH_ROUTER0 || j->phase == SC3_MOEA_PH_ROUTER || j->phase == SC3_MOEA_PH_CANCEL) {
        struct sc3_qk_job q;
        memset(&q, 0, sizeof(q));
        q.vtcm = j->vtcm; q.w = j->router; q.x = j->x; q.out = j->logits;
        q.mode = j->z.mode[SC3_MOEA_ROUTER]; q.R = j->z.n_experts; q.K = j->z.D;
        if (j->phase == SC3_MOEA_PH_ROUTER0) return sc3_qk_start(&q, r, tid);
        if (j->phase == SC3_MOEA_PH_CANCEL) return drained(r, 0);
        return drained(r, sc3_qk_finish(&q, r, tid));
    }
    switch (j->phase) {
    case SC3_MOEA_PH_STAGE:  return stage_x(j, tid);
    case SC3_MOEA_PH_GU:     return stream(j, r, tid, NULL, NULL);
    case SC3_MOEA_PH_SWIGLU: return swiglu(j);
    case SC3_MOEA_PH_DOWN:   return down(j, r, tid);
    default: return -40;
    }
}
