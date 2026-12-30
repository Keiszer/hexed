/* See sc3_moe_any.h. DSP-only. */
#include "sc3_moe_any.h"
#include "elem_hvx.h"
#ifdef SC3_STEPS
#include "sc3_pp_elem.h" /* sc3_ppc_wide */
#endif
#include <string.h>

#define NT      SC3_QK_NT
#ifndef SC3_MATS_YIELD
#define SC3_MATS_YIELD() SC3_YIELD()
#endif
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
/* Strips of b bytes in a slot. With an odd number of 256-column blocks those of some formats end inside a vector: then each begins at the next one, and the kernel gets them one by one */
static inline uint32_t slot_step(uint32_t b) { return (b + 127u) & ~127u; }
static inline bool load(dma_ring *r, uint8_t *slot, uint64_t w, uint32_t b, uint32_t n) {
    return b % 128u && n > 1u ? gg_push2d(r, (dma_addr_t)(uintptr_t)slot, (dma_addr_t)w, b, b, slot_step(b), n) : gg_push(r, (dma_addr_t)(uintptr_t)slot, (dma_addr_t)w, n * b);
}
static inline void strips(uint32_t mode, const uint8_t *w, const uint8_t *act, uint32_t K, uint32_t n, HVX_Vector *out) {
    const uint32_t b = strip_bytes(mode, K); if (b % 128u == 0u) { sc3_qk_strips(mode, w, act, K, n, out); return; }
    for (uint32_t i = 0; i < n; i++) sc3_qk_strips(mode, w + i * slot_step(b), act, K, 1u, out + i);
}

int sc3_moea_plan(const struct sc3_moea_size *z, uint32_t vtcm_size, struct sc3_moea_map *m) {
    memset(m, 0, sizeof(*m));
    if (z->n_experts == 0u || z->n_experts > SC3_MOEA_NEXP) return SC3_MOEA_E_EXPERTS;
    if (z->topk == 0u || z->topk > SC3_MOEA_TOPK || z->topk > z->n_experts) return SC3_MOEA_E_USED;
    if (z->D == 0u || z->D % 256u || z->D > SC3_MOEA_STREAM) return SC3_MOEA_E_WIDTH;
    if (z->FF == 0u || z->FF % 256u || z->FF > SC3_MOEA_FFN) return SC3_MOEA_E_FFN;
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
#ifdef SC3_STEPS
    /* slots at 16 KB boundaries load 30 % faster than at others (measured 2026-12-27); their number and size make no difference */
    for (uint32_t t = m->slot_t & ~0x3FFFu, d = m->depth; d >= 2u; d--) if (((t / d) & ~0x3FFFu) >= wide) { m->slot_t = t; m->depth = d; m->slot = (t / d) & ~0x3FFFu; break; }
#endif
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
struct walk { uint32_t mat, at, ph; };
struct matrix { uint64_t w; uint32_t mode, R, K, e, up; };
#ifdef SC3_STEPS_MULTI
#include "sc3_pp_relu2.h"
#define PER_LAYER(j) ((j)->bare ? 1u : 2u) /* matrices before the product */
static __attribute__((noinline)) void relu2(const float *up, float *out, uint32_t n) { for (uint32_t i = 0; i < n / 32u; i++) ((HVX_Vector *)out)[i] = sc3_relu2(((const HVX_Vector *)up)[i]); }
#else
#define PER_LAYER(j) 2u
#endif
static uint32_t n_mats(const struct sc3_moea *j, uint32_t ph) { return (ph == SC3_MOEA_PH_GU ? PER_LAYER(j) : 1u) * (j->z.topk + (j->z.SH ? 1u : 0u)); }
static struct matrix mat_of(const struct sc3_moea *j, uint32_t ph, uint32_t i) {
    struct matrix a;
    const uint32_t gu = ph == SC3_MOEA_PH_GU;
    a.e = gu ? i >> 1 : i; a.up = gu ? i & 1u : 0u;
#ifdef SC3_STEPS_MULTI
    if (gu && j->bare) { a.e = i; a.up = 1u; }
#endif
    const uint32_t sh = a.e == j->z.topk, ff = sh ? j->z.SH : j->z.FF;
    if (gu) {
        a.R = ff; a.K = j->z.D;
        a.mode = j->z.mode[(sh ? SC3_MOEA_SH_GATE : SC3_MOEA_GATE) + a.up];
        a.w = sh ? (a.up ? j->sh_up : j->sh_gate) : a.up ? j->up[a.e] : j->gate[a.e];
#ifdef SC3_STEPS
        if (!sh && j->own) a.R = j->own;
#endif
    } else {
        a.R = j->z.D; a.K = ff;
        a.mode = j->z.mode[sh ? SC3_MOEA_SH_DOWN : SC3_MOEA_DOWN];
        a.w = sh ? j->sh_down : j->down[a.e];
    }
    return a;
}
#ifdef SC3_STEPS
#define SINGLE(j) (j)->single
#else
#define SINGLE(j) 0
#endif
static inline uint32_t share(uint32_t strips, uint32_t tid) { return strips * tid / NT; }
static struct piece step(const struct sc3_moea *j, uint32_t tid, struct walk *k) {
    struct piece p = { 0, 0, 0 };
    for (; k->mat < n_mats(j, k->ph); k->mat++, k->at = 0) {
        const struct matrix a = mat_of(j, k->ph, k->mat);
        const uint32_t s0 = share(a.R / 32u, tid) + k->at, s1 = share(a.R / 32u, tid + 1u), b = strip_bytes(a.mode, a.K);
        if (s0 >= s1) continue;
        uint32_t per = (j->m.slot < XFER ? j->m.slot : XFER) / slot_step(b);
        if (per > PER_MAX) per = PER_MAX;
        /* The plan made a slot at least one strip. Short ones one at a time, 8 to 11 KB, are used up faster than the next arrive. */
        if (per == 0u || (b % 128u && (SINGLE(j) || slot_step(b) >> 16))) per = 1u; /* load() counts a row in 16 bits */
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
static int stream(struct sc3_moea *j, dma_ring *r, uint32_t tid, HVX_Vector *acc) {
    uint8_t *slots = j->vtcm + tid * j->m.slot_t;
    struct walk in = { 0, 0, j->phase }, done = { 0, 0, j->phase };
    uint32_t pushed = 0, popped = 0, more = 1;
    HVX_Vector o[PER_MAX];
    for (;;) {
        while (more && pushed < popped + j->m.depth) {
            const struct piece p = step(j, tid, &in);
            if (p.n == 0u) { more = 0; break; }
            const struct matrix a = mat_of(j, j->phase, p.mat);
            const uint32_t b = strip_bytes(a.mode, a.K);
            if (!load(r, slots + (pushed % j->m.depth) * j->m.slot, a.w + (uint64_t)p.first * b, b, p.n))
                return drained(r, -41);
            pushed++;
        }
        if (popped == pushed) return 0;
        const struct piece p = step(j, tid, &done);
        const struct matrix a = mat_of(j, j->phase, p.mat);
        const uint8_t *w = slots + (popped % j->m.depth) * j->m.slot;
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        popped++;
        if (j->phase == SC3_MOEA_PH_GU) {
            const uint32_t role = (a.e == j->z.topk ? SC3_MOEA_SH_GATE : SC3_MOEA_GATE) + a.up;
            strips(a.mode, w, j->vtcm + j->m.act_x[role], a.K, p.n, (HVX_Vector *)(gu_of(j, a.e, a.up) + p.first * 32u));
            continue;
        }
        const uint32_t q0 = p.first - share(a.R / 32u, tid);
        strips(a.mode, w, act_h(j, a.e), a.K, p.n, o);
        const HVX_Vector wgt = splat_sf(a.e == j->z.topk ? j->g : j->wgt[a.e]); /* the shared expert comes last */
        for (uint32_t q = 0; q < p.n; q++) acc[q0 + q] = mac_qf(acc[q0 + q], o[q], wgt);
    }
}
#ifdef SC3_STEPS
static void wide_blocks(float *x, const __fp16 *h, uint32_t b0, uint32_t b1) { if (b1 > b0) sc3_ppc_wide(x + b0 * 256u, h + b0 * 256u, (b1 - b0) * 256u); }
#endif
static int stage_x(const struct sc3_moea *j, uint32_t tid) {
    const uint32_t nb = j->z.D / 256u, nr = j->z.SH ? SC3_MOEA_SH_DOWN : SC3_MOEA_DOWN;
#ifdef SC3_STEPS
    if (j->xh) wide_blocks((float *)(uintptr_t)j->x, j->xh, share(nb, tid), share(nb, tid + 1u));
#endif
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
#ifdef SC3_STEPS
/* as elem_swiglu with GELU: sc3_pp_elem.c, gated_gelu */
static __attribute__((noinline)) void geglu(const float *gate, const float *up, float *out, uint32_t n) {
    const HVX_Vector hi = splat_sf(5.0f), lo = splat_sf(-5.0f), k0 = splat_sf(1.5957691216f), k1 = splat_sf(0.0713548163f), *a = (const HVX_Vector *)gate, *b = (const HVX_Vector *)up;
    for (uint32_t i = 0; i < n / 32u; i++) { const HVX_Vector x = Q6_Vsf_vfmax_VsfVsf(Q6_Vsf_vfmin_VsfVsf(a[i], hi), lo), g = elem_sigmoid_hvx(Q6_Vsf_vmpy_VsfVsf(x, Q6_Vsf_vadd_VsfVsf(k0, Q6_Vsf_vmpy_VsfVsf(k1, Q6_Vsf_vmpy_VsfVsf(x, x)))));
        ((HVX_Vector *)out)[i] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a[i], Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(lo, a[i]), Q6_V_vzero(), g)), b[i]); }
}
#endif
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
#ifdef SC3_STEPS
        if (!sh && j->own && (b + 1u) * 256u > j->own) /* gate and up x of the padding */
            for (uint32_t i = j->own > b * 256u ? j->own : b * 256u; i < (b + 1u) * 256u; i += 32u) *(HVX_Vector *)(gu_of(j, e, 0) + i) = *(HVX_Vector *)(gu_of(j, e, 1) + i) = Q6_V_vzero();
#ifdef SC3_STEPS_MULTI
        if (j->bare) relu2(gu_of(j, e, 1) + b * 256u, hid, 256u); else
#endif
        if (j->act == 2u) geglu(gu_of(j, e, 0) + b * 256u, gu_of(j, e, 1) + b * 256u, hid, 256u); else
#endif
        elem_swiglu(gu_of(j, e, 0) + b * 256u, gu_of(j, e, 1) + b * 256u, hid, 256u);
        /* block b of the row, not a row of one block at b times its room: with SC3_QK_SWITCH a format has room for its larger way, but Q3_K's faster one lays its blocks closer together (Qwen3.8-27B got numbers that are not finite, 2026-12-27) */
        const int rc = sc3_qk_act(mode, (const float *)((uintptr_t)hid - (uintptr_t)b * 1024u), act_h(j, e), b, b + 1u);
        if (rc) return rc;
    }
}
/* summed up where the result goes, each thread its own rows: two arrays for them took 8 KB of the 16 KB a thread has for its stack */
static int down(struct sc3_moea *j, dma_ring *r, uint32_t tid) {
    const uint32_t s0 = share(j->z.D / 32u, tid), n = share(j->z.D / 32u, tid + 1u) - s0; HVX_Vector *acc = (HVX_Vector *)(j->out + s0 * 32u);
    for (uint32_t q = 0; q < n; q++) acc[q] = Q6_V_vzero();
    return stream(j, r, tid, acc);
}
#ifdef SC3_STEPS
/* 0 when n have arrived; else the error of a thread, which then need not come */
static int wait_for(struct sc3_moea *j, uint32_t k, uint32_t n) {
    while (atomic_load_explicit(&j->met[k], memory_order_acquire) < n) { const int e = atomic_load_explicit(&j->err, memory_order_acquire); if (e) return e; SC3_YIELD(); }
    return atomic_load_explicit(&j->err, memory_order_acquire);
}
static int meet(struct sc3_moea *j, uint32_t k) { atomic_fetch_add_explicit(&j->met[k], 1u, memory_order_acq_rel); return wait_for(j, k, NT); }
int sc3_moea_choice_plan(struct sc3_moea *j) {
    struct sc3_moea_choice *h = &j->ch; const uint32_t nb = j->z.D / 256u, S = h->n / 32u, all = NT * j->m.slot_t;
    if (!S || h->n % 32u || h->n > 1024u || !sc3_qk_tile_bytes(h->mode) || float_mode(h->mode)) return -77;
#ifdef SC3_ALL_FORMATS
    if (SC3_QK_ROW_SCALED(h->mode)) return -77;
#endif
    uint32_t a = NT, b = S; while (b) { const uint32_t r = a % b; a = b; b = r; } /* fewer strips than threads: cut across the columns, so that every thread gets as many pieces */
    h->cut = S >= NT || h->mode != 700u ? 1u : NT / a; if (h->cut > nb) h->cut = nb; /* only halves can be cut: their blocks of 256 columns stand one after the other, in the strip and staged */
    h->unit = ((nb + h->cut - 1u) / h->cut * strip_bytes(h->mode, 256u) + 0x3FFFu) & ~0x3FFFu;
    h->at = (sc3_qk_act_bytes(h->mode, j->z.D) + 0x3FFFu) & ~0x3FFFu; if (h->at >= all) return -77;
    h->room = (all - h->at) / NT & ~0x3FFFu;
    return (uint64_t)((S * h->cut + NT - 1u) / NT) * h->unit <= h->room ? 0 : -77;
}
/* Before the weights stream: every thread its pieces of the router, all inputs staged, and the last one there chooses. The slots and what lies above them are not in use yet */
static int choose(struct sc3_moea *j, dma_ring *r, uint32_t tid) {
    const struct sc3_moea_choice *h = &j->ch; const uint32_t nb = j->z.D / 256u, U = h->n / 32u * h->cut, u0 = share(U, tid), u1 = share(U, tid + 1u), b0 = share(nb, tid), b1 = share(nb, tid + 1u), block = strip_bytes(h->mode, 256u);
    uint8_t *mine = j->vtcm + h->at + tid * h->room; HVX_Vector *part = (HVX_Vector *)h->scores; int rc;
#define FROM(u) (nb * ((u) % h->cut) / h->cut)
#define TO(u)   (nb * ((u) % h->cut + 1u) / h->cut)
    for (uint32_t u = u0; u < u1; u++)
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(mine + (u - u0) * h->unit), (dma_addr_t)(h->w + ((uint64_t)(u / h->cut) * nb + FROM(u)) * block), (TO(u) - FROM(u)) * block)) return -41;
    if ((rc = stage_x(j, tid)) != 0) return rc;
    if (h->xh) wide_blocks(h->x, h->xh, b0, b1);
    if ((rc = sc3_qk_act(h->mode, h->x, j->vtcm, b0, b1)) != 0 || (rc = meet(j, 3u)) != 0) return rc;
    for (uint32_t u = u0; u < u1; u++) {
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        sc3_qk_strips(h->mode, mine + (u - u0) * h->unit, j->vtcm + FROM(u) * sc3_qk_act_bytes(h->mode, 256u), (TO(u) - FROM(u)) * 256u, 1u, part + u);
    }
#undef FROM
#undef TO
    if (atomic_fetch_add_explicit(&j->met[4], 1u, memory_order_acq_rel) + 1u < NT) return wait_for(j, 0u, NT);
    if (h->cut > 1u) for (uint32_t s = 0; s < h->n / 32u; s++) { HVX_Vector a = part[s * h->cut]; for (uint32_t k = 1u; k < h->cut; k++) a = Q6_Vsf_vadd_VsfVsf(a, part[s * h->cut + k]); part[s] = a; }
    j->t[4] = qurt_timer_get_ticks(); if ((rc = h->pick(h->u)) != 0) return rc;
    j->t[5] = qurt_timer_get_ticks(); atomic_store_explicit(&j->met[0], NT, memory_order_release); return 0;
}
static int all_fail(struct sc3_moea *j, dma_ring *r, int rc) { int z = 0; atomic_compare_exchange_strong(&j->err, &z, rc); return drained(r, rc); }
static int all(struct sc3_moea *j, dma_ring *r, uint32_t tid) {
    uint8_t *slots = j->vtcm + tid * j->m.slot_t; struct walk in = { 0, 0, SC3_MOEA_PH_GU }, done = in; uint32_t pushed = 0, popped = 0, more = 1; int rc;
    HVX_Vector o[PER_MAX]; const uint32_t s0 = share(j->z.D / 32u, tid), n = share(j->z.D / 32u, tid + 1u) - s0; HVX_Vector *acc = (HVX_Vector *)(j->out + s0 * 32u); /* as in down() */
    for (uint32_t q = 0; q < n; q++) acc[q] = Q6_V_vzero();
#define FILL() while (more && pushed < popped + j->m.depth) { \
        struct piece p = step(j, tid, &in); if (!p.n && in.ph == SC3_MOEA_PH_GU) { in = (struct walk){ 0, 0, SC3_MOEA_PH_DOWN }; p = step(j, tid, &in); } if (!p.n) { more = 0; break; } \
        const struct matrix a = mat_of(j, in.ph, p.mat); const uint32_t b = strip_bytes(a.mode, a.K); \
        if (!load(r, slots + (pushed % j->m.depth) * j->m.slot, a.w + (uint64_t)p.first * b, b, p.n)) return all_fail(j, r, -41); pushed++; }
    if (j->ch.pick && (rc = choose(j, r, tid)) != 0) return all_fail(j, r, rc);
    FILL();
    if (!j->ch.pick && ((rc = stage_x(j, tid)) != 0 || (rc = meet(j, 0)) != 0)) return all_fail(j, r, rc);
    if (tid == NT - 1u) j->t[0] = qurt_timer_get_ticks();
    for (;;) {
        struct piece p = step(j, tid, &done);
        if (!p.n && done.ph == SC3_MOEA_PH_GU) {
            if ((rc = meet(j, 1)) != 0) return all_fail(j, r, rc);
            if (tid == NT - 1u) j->t[1] = qurt_timer_get_ticks();
            if ((rc = swiglu(j)) != 0 || (rc = meet(j, 2)) != 0) return all_fail(j, r, rc);
            if (tid == NT - 1u) j->t[2] = qurt_timer_get_ticks();
            done = (struct walk){ 0, 0, SC3_MOEA_PH_DOWN }; p = step(j, tid, &done);
        }
        if (!p.n) break;
        const struct matrix a = mat_of(j, done.ph, p.mat); const uint8_t *w = slots + (popped % j->m.depth) * j->m.slot;
        if (gg_pop_timeout(r, DMA_US) <= 0) return all_fail(j, r, -41);
        if (done.ph == SC3_MOEA_PH_GU) strips(a.mode, w, j->vtcm + j->m.act_x[SC3_MOEA_GATE + a.up], a.K, p.n, (HVX_Vector *)(gu_of(j, a.e, a.up) + p.first * 32u));
        else { strips(a.mode, w, act_h(j, a.e), a.K, p.n, o); const HVX_Vector wgt = splat_sf(j->wgt[a.e]); for (uint32_t q = 0; q < p.n; q++) acc[p.first - s0 + q] = mac_qf(acc[p.first - s0 + q], o[q], wgt); }
        popped++; FILL(); /* the slot is free only now */
    }
#undef FILL
    if (tid == NT - 1u) j->t[3] = qurt_timer_get_ticks();
    return drained(r, 0);
}
#endif
#ifdef SC3_STEPS
int sc3_mats_plan(struct sc3_mats *o, uint32_t vtcm_size) {
    uint32_t at = vtcm_size, wide = 0; if (!o->n || o->n > SC3_MATS || !o->K || o->K % 256u || o->K > SC3_MOEA_STREAM) return -77;
    for (uint32_t i = 0; i < o->n; i++) { const uint32_t f = o->m[i].mode; uint32_t k = 0;
        if (!sc3_qk_tile_bytes(f) || float_mode(f) || !o->m[i].R || o->m[i].R % 32u) return -77;
#ifdef SC3_ALL_FORMATS
        if (SC3_QK_ROW_SCALED(f)) return -77;
#endif
        const uint32_t b = (strip_bytes(f, o->K) + 127u) & ~127u, a = (sc3_qk_act_bytes(f, o->K) + 127u) & ~127u; if (b > wide) wide = b;
        while (o->m[k].mode != f) k++;
        if (k < i) { o->m[i].act = o->m[k].act; continue; }
        if (a > at) return -77; at -= a; o->m[i].act = at; }
    o->slot_t = at / NT & ~0x3FFFu; /* 16 KB boundaries, as in sc3_moea_plan */
    for (o->depth = 4u; o->depth > 1u; o->depth--) if ((o->slot = o->slot_t / o->depth & ~0x3FFFu) >= wide) break;
#ifdef SC3_STEPS_AHEAD
    memset(o->early, 0, sizeof o->early);
#endif
    atomic_store(&o->met, 0u); atomic_store(&o->err, 0); return o->depth > 1u ? 0 : -77;
}
static struct piece mats_step(const struct sc3_mats *o, uint32_t tid, struct walk *k) {
    struct piece p = { 0, 0, 0 };
    for (; k->mat < o->n; k->mat++, k->at = 0) { const uint32_t S = o->m[k->mat].R / 32u, s0 = share(S, tid) + k->at, s1 = share(S, tid + 1u), b = strip_bytes(o->m[k->mat].mode, o->K); if (s0 >= s1) continue;
        uint32_t per = (o->slot < XFER ? o->slot : XFER) / b; if (per > PER_MAX) per = PER_MAX; if (!per || b % 128u) per = 1u; /* as step() */
        p.mat = k->mat; p.first = s0; p.n = s1 - s0 < per ? s1 - s0 : per; k->at += p.n; break; }
    return p;
}
#ifdef SC3_STEPS_AHEAD
void sc3_mats_ahead(struct sc3_mats *o, dma_ring *r, uint32_t tid) {
    struct walk in = { 0, 0, 0 }; uint32_t n = 0; if (o->early[tid].sent) return;
    for (; n < o->depth; n++) { const struct piece p = mats_step(o, tid, &in); if (!p.n) break; const uint32_t b = strip_bytes(o->m[p.mat].mode, o->K);
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(o->vtcm + tid * o->slot_t + n * o->slot), (dma_addr_t)(o->m[p.mat].w + (uint64_t)p.first * b), p.n * b)) break; } /* a full queue: the job itself will see */
    o->early[tid].at = r->push_idx; o->early[tid].sent = n + 1u;
}
#define SC3_MATS_HERE popped < here || /* taken out of the queue already */
#else
#define SC3_MATS_HERE
#endif
int sc3_mats_worker(struct sc3_mats *o, dma_ring *r, uint32_t tid) {
    uint8_t *slots = o->vtcm + tid * o->slot_t; struct walk in = { 0, 0, 0 }, done = in; uint32_t pushed = 0, popped = 0, more = 1; int rc = 0, z = 0; const uint32_t nb = o->K / 256u;
#define FILL() while (more && pushed < popped + o->depth) { const struct piece p = mats_step(o, tid, &in); if (!p.n) { more = 0; break; } const uint32_t b = strip_bytes(o->m[p.mat].mode, o->K); \
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(slots + (pushed % o->depth) * o->slot), (dma_addr_t)(o->m[p.mat].w + (uint64_t)p.first * b), p.n * b)) { rc = -41; break; } pushed++; }
#ifdef SC3_STEPS_AHEAD
    uint32_t here = 0;
    if (o->early[tid].sent) { const uint32_t n = o->early[tid].sent - 1u, left = (r->push_idx - r->pop_idx) & r->idx_mask;
        if (n > o->depth || left > n || (left && r->push_idx != o->early[tid].at)) { rc = -41; atomic_compare_exchange_strong(&o->err, &z, rc); return drained(r, rc); } /* something else is in the queue, or this was never planned */
        for (; pushed < n; pushed++) (void)mats_step(o, tid, &in); here = n - left; }
#endif
    FILL();
    for (uint32_t i = 0; i < o->n && !rc; i++) { uint32_t k = 0; while (o->m[k].act != o->m[i].act) k++; if (k == i) rc = sc3_qk_act(o->m[i].mode, o->x, o->vtcm + o->m[i].act, share(nb, tid), share(nb, tid + 1u)); }
    if (rc) { atomic_compare_exchange_strong(&o->err, &z, rc); return drained(r, rc); }
    atomic_fetch_add_explicit(&o->met, 1u, memory_order_acq_rel); /* x is staged by all of them */
    while (atomic_load_explicit(&o->met, memory_order_acquire) < NT && !(rc = atomic_load_explicit(&o->err, memory_order_acquire))) { SC3_MATS_YIELD(); }
    if (rc || (rc = atomic_load_explicit(&o->err, memory_order_acquire)) != 0) return drained(r, rc);
    while (popped < pushed) { const struct piece p = mats_step(o, tid, &done);
        if (!(SC3_MATS_HERE gg_pop_timeout(r, DMA_US) > 0)) rc = -41; else { sc3_qk_strips(o->m[p.mat].mode, slots + (popped % o->depth) * o->slot, o->vtcm + o->m[p.mat].act, o->K, p.n, (HVX_Vector *)(o->m[p.mat].out + p.first * 32u)); popped++; FILL(); }
        if (rc) { z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); return drained(r, rc); } }
#undef FILL
    return 0;
}
#endif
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
    case SC3_MOEA_PH_GU:     return stream(j, r, tid, NULL);
    case SC3_MOEA_PH_SWIGLU: return swiglu(j);
    case SC3_MOEA_PH_DOWN:   return down(j, r, tid);
#ifdef SC3_STEPS
    case SC3_MOEA_PH_ALL:    return j->z.SH ? -77 : all(j, r, tid);
#endif
    default: return -40;
    }
}
