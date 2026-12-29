/* See sc3_moe_few.h. Included at the end of sc3_qwen4_moe_opt.c, whose helpers it uses. */
#include "sc3_moe_few.h"
#define TILES 128u /* a thread's share of any of the matrices */
#ifdef SC3_PP_PROF /* pf[thread][step]: ticks at work, waiting for the others, waiting for transfers (part of the work) */
static int pop_few(struct sc3_moef *o, dma_ring *r, uint32_t tid) { const uint64_t t = qurt_timer_get_ticks(); const int rc = gg_pop_timeout(r, DMA_US); o->pf[tid][o->ps[tid]][2] += qurt_timer_get_ticks() - t; return rc; }
#define POPF(o, r, tid) pop_few(o, r, tid)
/* time of a piece's kernels by step (gate and up, down), the thread's first piece of the step or a later one, and one or two users; and of the thread's requests for transfers */
#define KERN(o, tid, step, i, users, ...) do { const uint64_t k_ = qurt_timer_get_ticks(); __VA_ARGS__; if ((users) <= 2u) { uint64_t *p_ = (o)->pk[tid][step][(i) != 0u][(users) - 1u]; p_[0] += qurt_timer_get_ticks() - k_; p_[1]++; } } while (0)
#define UNITF(o, tid, ...) do { const uint64_t k_ = qurt_timer_get_ticks(); __VA_ARGS__; (o)->pq[tid][2] += qurt_timer_get_ticks() - k_; } while (0)
#else
#define POPF(o, r, tid) gg_pop_timeout(r, DMA_US)
#define KERN(o, tid, step, i, users, ...) do { __VA_ARGS__; } while (0)
#define UNITF(o, tid, ...) do { __VA_ARGS__; } while (0)
#endif
#ifdef SC3_TWINS
#include "sc3_moe_few_deal.h"
static struct sc3_few_deal few_deal;
void sc3_moef_by_work(const uint8_t *thread) { few_deal_set(&few_deal, thread); }
/* a share's number of pieces; the expert of its piece k, and which eighth of it */
#define FEW_N(o, tid) (o)->cnt[tid]
#define FEW_E(tid, k) (few_piece(&few_deal, tid, k) >> 3)
#define FEW_PART(sh, tid, k) ((sh) ? (tid) : few_piece(&few_deal, tid, k) & 7u)
#else
#define FEW_N(o, tid) (o)->ne
#define FEW_E(tid, k) (k)
#define FEW_PART(sh, tid, k) (tid)
#endif
static inline uint32_t up128(uint32_t v) { return (v + 127u) & ~127u; }
static inline uint8_t *slotf(const struct sc3_moef *o, uint32_t tid, uint32_t i) { return o->vtcm + (tid * DEPTH + i % DEPTH) * o->slot_b; }
static inline uint8_t *sh_slotf(const struct sc3_moef *o, uint32_t tid, uint32_t up) { return o->vtcm + o->o_sh + (tid * 2u + up) * o->sh_b; }
static inline uint8_t *slot_of(const struct sc3_moef *o, uint32_t tid, uint32_t i) { return i == 3u * FEW_N(o, tid) ? o->vtcm + o->o_shd + tid * o->shd_b : slotf(o, tid, i); } /* where piece i goes */
static inline uint8_t *act_xf(const struct sc3_moef *o, uint32_t role, uint32_t t) { return o->vtcm + o->o_x + (t * o->nx + o->at_x[role]) * o->act_x_b; }
#ifdef SC3_IQ3_SCALAR
#define X3_B SC3_IQ3S_ACT(SC3_MOEP_D)
#define IQ3(m) ((m) == 761u || (m) == 762u)
#else
#define X3_B 0u
#endif
static inline uint8_t *act_x3(const struct sc3_moef *o, uint32_t t) { return o->vtcm + o->o_x3 + t * X3_B; }
static inline uint8_t *act_rf(const struct sc3_moef *o, uint32_t t) { return o->vtcm + o->o_r + t * 0x40000u; }
static inline float *xff(const struct sc3_moef *o, uint32_t t) { return (float *)(o->vtcm + o->o_xf) + t * SC3_MOEP_D; }
static inline float *lgf(const struct sc3_moef *o, uint32_t t) { return (float *)(o->vtcm + o->o_lg) + t * 256u; }
/* results e: token * 8 + rank, then SHF(o) + token for the shared expert */
#define SHF(o) ((o)->M * SC3_MOEP_TOPK)
static inline uint8_t *act_hf(const struct sc3_moef *o, uint32_t e) { return o->vtcm + o->o_h + e * o->act_h_b; }
static inline float *guf(const struct sc3_moef *o, uint32_t e, uint32_t up) { return (float *)(o->vtcm + o->o_gu + e * 4096u) + up * SC3_MOEP_FF; }
static inline HVX_Vector *dnf(const struct sc3_moef *o, uint32_t tid, uint32_t e) { return (HVX_Vector *)(o->vtcm + o->o_dn + (tid * (SHF(o) + o->M) + e) * 1024u); }

/* The map with a gap for carry. Below it what lives across SC3_MOEO_GU's end; from it on what only the steps up to SC3_MOEO_GU need; behind it what comes later. 1: it fits */
#define UP(a, b) (((a) + (b) - 1u) & ~((b) - 1u))
static int carry_map(struct sc3_moef *o, uint32_t unit, uint32_t units) {
    const uint32_t nr = o->M * (SC3_MOEP_TOPK + 1u), router = o->M * 0x40000u, xb = o->M * (o->nx * o->act_x_b + o->x3 * X3_B), end = SC3_MOEF_CARRY_AT + units * SC3_MOEF_UNIT_B; uint32_t low, a, b;
    o->o_xf = SC3_MOEP_NTH * DEPTH * o->slot_b; o->o_lg = o->o_xf + o->M * 8192u; low = o->o_lg + o->M * 1024u; o->o_x = SC3_MOEF_CARRY_AT; o->o_x3 = o->o_x + o->M * o->nx * o->act_x_b; o->o_r = o->o_x + xb;
#ifdef SC3_MOEU
    if (unit) { o->u_ah = UP(low, 65536u); o->u_out = o->u_ah + 32768u; o->u_bank = o->u_out + 131072u; o->u_scl = o->u_bank + 16384u; low = o->u_scl + 8192u; o->u_ax = UP(o->o_r, 65536u); o->o_r = o->u_ax + 131072u; o->u_pair = o->o_r; }
#endif
    o->o_gu = low; a = o->o_r + (unit && router < 9u * 131072u ? 9u * 131072u : router); o->o_sh = a; a += SC3_MOEP_NTH * 2u * o->sh_b;
    o->o_h = UP(end, 4096u); o->o_dn = o->o_h + nr * o->act_h_b; b = o->o_dn + SC3_MOEP_NTH * nr * 1024u; o->o_shd = b;
#ifdef SC3_MOEU
    if (unit) { o->u_raw = UP(b, 4096u); o->u_dpair = UP(o->u_raw + SC3_MOEP_NTH * o->shd_b, 65536u); b = o->u_dpair + 0x100000u; } else
#endif
    b += SC3_MOEP_NTH * o->shd_b;
    o->need = a > b ? a : b; return o->o_gu + nr * 4096u <= SC3_MOEF_CARRY_AT && o->need <= o->vtcm_size;
}
/* The map without carry. tight: the results of gate and up at the place of down's (sc3_moe_few.h). 1: it fits */
static int plain_map(struct sc3_moef *o, uint32_t unit, uint32_t tight) {
    const uint32_t nr = o->M * (SC3_MOEP_TOPK + 1u), router = o->M * 0x40000u, xb = o->M * (o->nx * o->act_x_b + o->x3 * X3_B), db = SC3_MOEP_NTH * o->shd_b, gu = nr * 4096u, own = tight ? 0u : gu; uint32_t low, b;
    o->tight = tight; o->o_xf = SC3_MOEP_NTH * DEPTH * o->slot_b; o->o_lg = o->o_xf + o->M * 8192u; o->o_x = o->o_shd = o->o_lg + o->M * 1024u; o->o_x3 = o->o_x + o->M * o->nx * o->act_x_b;
#ifdef SC3_MOEU
    if (unit) { /* 128 KB of inputs, 32 KB of hidden values; the results: 32 strips of gate and up, later 64 of down over x, which nobody needs then */
        const uint32_t pairs = 9u * 131072u; o->u_ax = UP(o->o_x + xb, 65536u); o->u_ah = o->u_ax + 131072u; o->u_out = o->u_ah + 32768u; o->u_bank = o->u_out + 131072u; o->u_scl = o->u_bank + 16384u;
        o->o_gu = o->u_scl + 8192u; o->o_r = o->o_h = o->u_pair = UP(o->o_gu + own, 65536u); low = o->o_r + pairs; o->o_sh = o->o_r + (router > pairs ? router : pairs); o->o_dn = o->o_h + nr * o->act_h_b;
        o->u_raw = UP(o->o_dn + SC3_MOEP_NTH * nr * 1024u, 4096u); o->u_dpair = UP(o->u_raw + SC3_MOEP_NTH * o->shd_b, 65536u); b = o->u_dpair + 0x100000u;
    } else
#endif
    { o->o_gu = o->o_x + (xb > db ? xb : db); o->o_r = o->o_h = low = o->o_gu + own; o->o_sh = o->o_r + router; o->o_dn = o->o_h + nr * o->act_h_b; b = o->o_dn + SC3_MOEP_NTH * nr * 1024u; }
    const uint32_t a = o->o_sh + SC3_MOEP_NTH * 2u * o->sh_b; o->need = a > b ? a : b;
    if (tight) { o->o_gu = o->o_dn; if (o->o_gu < low || o->o_gu + gu > o->o_sh) return 0; } /* between what else lives in SC3_MOEO_GU: the pairs and the shared gate and up */
    return o->need <= o->vtcm_size;
}
/* a map fits: the same one with the second inputs, if there is room for them too; nothing else may change by them, neither the way of the layer nor what is loaded for the next mix. 1 */
static int x3_map(struct sc3_moef *o, uint32_t unit) {
#ifdef SC3_IQ3_SCALAR
    if (SC3_QK_IQ3S && o->M > 2u && (IQ3(o->mode[SC3_MOEQ_GATE]) || IQ3(o->mode[SC3_MOEQ_UP]))) for (o->x3 = 1u; !(o->carry ? carry_map(o, unit, o->carry_u) : plain_map(o, unit, 0u)); o->x3 = 0u) ;
#else
    (void)o; (void)unit;
#endif
    return 1;
}
int sc3_moef_ok(struct sc3_moef *o) {
    if (!o->M || o->M > SC3_MOEF_M || !o->n_exp || o->n_exp > 256u || o->mode[SC3_MOEQ_ROUTER] != 701u) return 0;
    if (((uintptr_t)o->vtcm | (uintptr_t)o->gate_vec | (uintptr_t)o->x | (uintptr_t)o->y) & 127u) return 0;
    o->tight = 0u; o->slot_b = 32768u; /* a thread's part of the router takes all of its slots */ o->sh_b = o->shd_b = o->act_x_b = o->act_h_b = o->nx = o->x3 = o->dn3 = 0u;
#ifdef SC3_MOEU
    o->unit = FEW_ON(SC3_FEW_EXPERTS2) && o->M >= SC3_MOEU_LEAST && o->mode[SC3_MOEQ_SH_GATE] == 753u && o->mode[SC3_MOEQ_SH_UP] == 753u && o->mode[SC3_MOEQ_SH_DOWN] == 753u;
#endif
    for (uint32_t k = SC3_MOEQ_GATE; k <= SC3_MOEQ_SH_DOWN; k++) {
        const uint32_t dn = k == SC3_MOEQ_DOWN || k == SC3_MOEQ_SH_DOWN, sh = k == SC3_MOEQ_SH_GATE || k == SC3_MOEQ_SH_UP, tb = sc3_qk_tile_bytes(o->mode[k]);
        if (!tb) return 0;
        const uint32_t b = up128(TILES * tb), a = up128(sc3_qk_act_bytes(o->mode[k], dn ? SC3_MOEP_FF : SC3_MOEP_D)); if (!a) return 0;
        uint32_t *room = sh ? &o->sh_b : k == SC3_MOEQ_SH_DOWN ? &o->shd_b : &o->slot_b, *act = dn ? &o->act_h_b : &o->act_x_b; if (*room < b) *room = b; if (*act < a) *act = a;
        if (dn) continue;
#ifdef SC3_MOEU
        if (sh && o->unit) { o->at_x[k] = ~0u; continue; } /* sc3_moeu_x */
#endif
        o->at_x[k] = o->nx; for (uint32_t j = SC3_MOEQ_GATE; j < k; j++) if (j != SC3_MOEQ_DOWN && o->mode[j] == o->mode[k]) { o->at_x[k] = o->at_x[j]; break; } /* one staged input for matrices of one format */
        o->nx += o->at_x[k] == o->nx;
    }
#ifdef SC3_MOEU
    const uint32_t unit = o->unit;
#else
    const uint32_t unit = 0u;
#endif
#ifdef SC3_IQ3_SCALAR
    if (SC3_QK_IQ3S) o->dn3 = o->mode[SC3_MOEQ_DOWN] == 762u; /* 761 there has not been timed */
#endif
    if (o->carry) for (o->carry_u = SC3_MOEF_CARRY_U; o->carry_u >= 16u; o->carry_u -= 8u) if (carry_map(o, unit, o->carry_u)) return x3_map(o, unit);
    o->carry = 0u; o->carry_u = 0u;
    if (plain_map(o, unit, 0u)) return x3_map(o, unit);
    return FEW_ASKED(SC3_FEW_TIGHT) && plain_map(o, unit, 1u);
}
#define CODE_MOST 9u /* the main thread and eight threads ask for one piece each */
static uint32_t code_list(const struct sc3_moef *o, const void *at[CODE_MOST], uint32_t n[CODE_MOST]) { /* what prepares the inputs of gate, up and down, then the kernels for one token, for two and for three */
    uint32_t k = 0;
#ifdef SC3_QK_SWITCH
    for (uint32_t i = 0; i < 13u; i++) {
        const uint32_t x = i == 3u, w = i - (i > 3u), role = x ? 0u : w % 3u, m = o->mode[SC3_MOEQ_GATE + role], what = x ? 4u : w / 3u; const void *p = NULL; uint32_t l, j = 0;
        if (x) { if (!(o->x3 | o->dn3)) continue; l = sc3_qk_code(761u, 4u, &p); }
        else { if (what == 3u && role < 2u && !o->x3) continue; if (role == 2u && o->dn3 && what < 3u) { if (!what) continue; l = sc3_qk_code(m, 4u + what, &p); } else l = sc3_qk_code(m, what, &p); }
        if (!l) continue;
        const uintptr_t a = (uintptr_t)p & ~(uintptr_t)127, e = a + l * 128u;
        while (j < k && at[j] != p) j++;
        if (j == k && SC3_QK_IQ3S) for (j = 0; j < k; j++) { /* neighbours go into one piece: there are more of them than threads */
            const uintptr_t b = (uintptr_t)at[j] & ~(uintptr_t)127, f = b + n[j] * 128u, lo = a < b ? a : b, hi = e > f ? e : f;
            if (a <= f + 1536u && b <= e + 1536u && hi - lo < 255u * 128u) { at[j] = (const void *)lo; n[j] = (uint32_t)(hi - lo) / 128u; break; } }
        if (j == k && k < CODE_MOST) { at[k] = p; n[k++] = l; }
    }
#else
    (void)o; (void)at; (void)n;
#endif
    return k;
}
void sc3_moef_code(const struct sc3_moef *o, uint32_t part) {
    const void *at[CODE_MOST]; uint32_t n[CODE_MOST]; if (part >= code_list(o, at, n)) return;
    Q6_l2fetch_AP((void *)((uintptr_t)at[part] & ~(uintptr_t)127), 128ull << 32 | 128u << 16 | n[part]);
}
void sc3_moef_reset(struct sc3_moef *o) {
#ifdef SC3_PP_PROF
    memset(o->pf, 0, sizeof o->pf); memset(o->pk, 0, sizeof o->pk); memset(o->pq, 0, sizeof o->pq);
#endif
    for (uint32_t t = 0; t < 8u; t++) o->cw[t].due = 0u;
#ifdef SC3_TWINS
    atomic_store_explicit(&o->ended, 0u, memory_order_relaxed); atomic_store_explicit(&o->sums, 0u, memory_order_relaxed);
#endif
    atomic_store_explicit(&o->sync.err, 0, memory_order_relaxed); atomic_store_explicit(&o->sync.routed, 0u, memory_order_relaxed);
    atomic_store_explicit(&o->next, 0u, memory_order_relaxed); atomic_store_explicit(&o->chosen, 0u, memory_order_relaxed); atomic_store_explicit(&o->pick, 0u, memory_order_relaxed);
#ifdef SC3_MOEU
    for (uint32_t k = 0; k < 2u; k++) { atomic_store_explicit(&o->us[k].bytes, 0u, memory_order_relaxed); atomic_store_explicit(&o->us[k].there, 0u, memory_order_relaxed); atomic_store_explicit(&o->us[k].done, 0u, memory_order_relaxed); }
    memset(o->ut, 0, sizeof o->ut);
#endif
    for (uint32_t k = 0; k < SC3_MOEO_NSTEP; k++) { atomic_store_explicit(&o->sync.arrived[k], 0u, memory_order_relaxed); atomic_store_explicit(&o->sync.open[k], 0u, memory_order_relaxed); o->sync.stop[k] = 0; }
}
/* one share for all results that need it: inputs in, outputs out, both by list */
static void strips_few(uint32_t mode, const uint8_t *w, const uint8_t *const *act, HVX_Vector *const *out, uint32_t users, uint32_t K, uint32_t n) {
    uint32_t i = 0;
    if (sc3_qk_two_ok(mode)) for (; i + 2u <= users; i += 2u) sc3_qk_strips2(mode, w, act + i, K, n, out + i);
    for (; i < users; i++) sc3_qk_strips(mode, w, act[i], K, n, out[i]);
}
/* an expert's gate or up, down: by the kernel that was the fastest on the NPU for this number of users */
static void strips_gu(const struct sc3_moef *o, uint32_t k, const uint8_t *w, uint32_t e, const uint8_t *const *act, HVX_Vector *const *out) {
    const uint32_t mode = o->mode[SC3_MOEQ_GATE + k], users = o->users[e]; uint32_t i = 0;
#ifdef SC3_IQ3_SCALAR
    if (o->x3 && IQ3(mode)) for (; users - i > 2u && (users - i != 4u || mode == 762u); i += 3u) { /* four of 761 are as fast as two pairs */
        const uint8_t *in[3]; for (uint32_t u = 0; u < 3u; u++) in[u] = act_x3(o, o->user[e][i + u] / SC3_MOEP_TOPK); sc3_iq3s_strips(mode, w, in, SC3_MOEP_D, 2u, out + i, 3u); }
#endif
    if (i < users) strips_few(mode, w, act + i, out + i, users - i, SC3_MOEP_D, 2u);
}
static void strips_dn(const struct sc3_moef *o, const uint8_t *w, const uint8_t *const *act, HVX_Vector *const *out, uint32_t users) {
    const uint32_t mode = o->mode[SC3_MOEQ_DOWN];
#ifdef SC3_IQ3_SCALAR
    if (o->dn3) { sc3_iq3s_strips(mode, w, act, SC3_MOEP_FF, 8u, out, users); return; }
    if (SC3_QK_IQ3S && users > 2u && sc3_qk_many(mode) > 4u) { for (uint32_t i = 0, n; i < users; i += n) { n = users - i; n = n == 6u ? 3u : n > 6u ? 4u : n; sc3_qk_strips_many(mode, w, act + i, SC3_MOEP_FF, 8u, out + i, n); } return; }
#endif
    strips_few(mode, w, act, out, users, SC3_MOEP_FF, 8u);
}
/* the thread's transfers behind the shared gate and up: the experts' gate and up, the experts' down, the shared down */
static int push_few(const struct sc3_moef *o, dma_ring *r, uint32_t tid, uint32_t i) {
    const uint32_t ngu = 2u * FEW_N(o, tid); if (i > ngu + FEW_N(o, tid)) return 0;
#ifdef SC3_MOEU
    if (o->unit && i == ngu + FEW_N(o, tid)) return 0; /* the shared down has its own place in the order */
#endif
    const uint32_t k = i < ngu ? i & 1u : 2u, sh = i == ngu + FEW_N(o, tid), e = sh ? 0u : o->expert[FEW_E(tid, i < ngu ? i >> 1 : i - ngu)], n = TILES * sc3_qk_tile_bytes(o->mode[(sh ? SC3_MOEQ_SH_GATE : SC3_MOEQ_GATE) + k]);
#ifdef SC3_PP_PROF
    { uint64_t *q = ((struct sc3_moef *)o)->pq[tid]; const uint64_t t = qurt_timer_get_ticks(); const int rc = push(r, slot_of(o, tid, i), (sh ? o->sh[2] : o->base[k] + e * o->stride[k]) + (uint64_t)FEW_PART(sh, tid, i < ngu ? i >> 1 : i - ngu) * n, n); q[0] += qurt_timer_get_ticks() - t; q[1]++; return rc; }
#else
    return push(r, slot_of(o, tid, i), (sh ? o->sh[2] : o->base[k] + e * o->stride[k]) + (uint64_t)FEW_PART(sh, tid, i < ngu ? i >> 1 : i - ngu) * n, n);
#endif
}
/* the thread's part of the next mix's first matrix: asked for when SwiGLU begins, waited for before anything that was asked for later, at the latest at the end */
static int carry_push(struct sc3_moef *o, dma_ring *r, uint32_t tid) {
    const uint32_t n = o->carry_u / SC3_MOEP_NTH * SC3_MOEF_UNIT_B; if (!o->carry) return 0;
    o->cw[tid].due = 1u; return push(r, o->vtcm + SC3_MOEF_CARRY_AT + tid * n, o->carry + tid * n, n);
}
static inline int carry_pop(struct sc3_moef *o, dma_ring *r, uint32_t tid) { if (!o->cw[tid].due) return 0; o->cw[tid].due = 0u; return POPF(o, r, tid) <= 0 ? -41 : 0; }
static int stage_few(struct sc3_moef *o, dma_ring *r, uint32_t tid) {
    if (FEW_ASKED(SC3_FEW_CODE)) sc3_moef_code(o, 1u + tid);
    int rc = push(r, slotf(o, tid, 0), o->router + tid * 131072ull, 131072u);
    for (uint32_t k = 0; k < 2u && rc == 0; k++) { const uint32_t n = TILES * sc3_qk_tile_bytes(o->mode[SC3_MOEQ_SH_GATE + k]); rc = push(r, sh_slotf(o, tid, k), o->sh[k] + (uint64_t)tid * n, n); }
    HVX_Vector near_[8]; float *const xn = (float *)near_ - tid * 256u; /* this thread's inputs in the cache: the stages read them one by one, and such a load from VTCM takes about 50 ns */
    for (uint32_t t = 0; t < o->M && rc == 0; t++) {
        const HVX_Vector *h = (const HVX_Vector *)(o->x + t * SC3_MOEP_D + tid * 256u); HVX_Vector *f = (HVX_Vector *)(xff(o, t) + tid * 256u);
        for (uint32_t i = 0; i < 4u; i++) { const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(h[i]), p = Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), -4); f[2u * i] = near_[2u * i] = Q6_V_lo_W(p); f[2u * i + 1u] = near_[2u * i + 1u] = Q6_V_hi_W(p); }
        rc = sc3_qk_act(701u, xn, act_rf(o, t), tid, tid + 1u);
        for (uint32_t k = SC3_MOEQ_GATE, done = 0u; k <= SC3_MOEQ_SH_UP && rc == 0; k++) if (k != SC3_MOEQ_DOWN && o->at_x[k] == done) { rc = sc3_qk_act(o->mode[k], xn, act_xf(o, k, t), tid, tid + 1u); done++; }
#ifdef SC3_IQ3_SCALAR
        if (o->x3 && rc == 0) rc = sc3_iq3s_act(xn, act_x3(o, t), tid, tid + 1u);
#endif
    }
#ifdef SC3_MOEU
    if (o->unit && tid < o->M && rc == 0) rc = sc3_moeu_x(o, tid);
#endif
    return rc;
}
/* the thread's 32 scores for every token */
static __attribute__((noinline)) void router_few(const struct sc3_moef *o, uint32_t tid) {
    const uint8_t *w = slotf(o, tid, 0); uint32_t t = 0;
#ifdef SC3_QWEN4_MOE_LEAN /* the kernel that ROUTER_STRIP is then */
    if (FEW_ON(SC3_FEW_ROUTER)) for (; t + 2u <= o->M; t += 2u) sc3_bf16_strip_two(w, act_rf(o, t), act_rf(o, t + 1u), SC3_MOEP_D, (HVX_Vector *)(lgf(o, t) + tid * 32u), (HVX_Vector *)(lgf(o, t + 1u) + tid * 32u));
#endif
    for (; t < o->M; t++) *(HVX_Vector *)(lgf(o, t) + tid * 32u) = ROUTER_STRIP(w, act_rf(o, t));
}
int sc3_moef_choose(struct sc3_moef *o) {
    int rc = 0;
    for (uint32_t t; (t = atomic_fetch_add_explicit(&o->pick, 1u, memory_order_relaxed)) < o->M;) { const int e = sc3_moeo_pick(lgf(o, t), o->ids[t], o->wgt[t]); if (e && !rc) rc = e; atomic_fetch_add_explicit(&o->chosen, 1u, memory_order_release); }
    return rc;
}
int sc3_moef_route(struct sc3_moef *o) {
    uint8_t at[256]; memset(at, 0xFF, sizeof at); o->ne = 0u;
    for (uint32_t t = 0; t < o->M; t++) for (uint32_t s = 0; s < SC3_MOEP_TOPK; s++) {
        const uint32_t e = o->ids[t][s]; if (e >= o->n_exp) return -77;
        if (at[e] == 0xFFu) { at[e] = (uint8_t)o->ne; o->users[o->ne] = 0u; o->expert[o->ne++] = e; }
        const uint32_t i = at[e]; if (o->users[i] == SC3_MOEF_M) return -77; /* an expert twice in one choice */
        o->user[i][o->users[i]++] = (uint8_t)(t * SC3_MOEP_TOPK + s);
    }
#ifdef SC3_TWINS
    for (uint32_t s = 0; s < 8u; s++) if ((o->cnt[s] = few_pieces(&few_deal, s, 8u * o->ne)) < DEPTH) return -77; /* never: eight experts at least. The order of the transfers relies on it */
#endif
    return 0;
}
static int gate_up_few(struct sc3_moef *o, dma_ring *r, uint32_t tid) {
    const uint8_t *act[SC3_MOEF_M]; HVX_Vector *out[SC3_MOEF_M]; uint32_t pushed = 0u, f = 0u;
    for (uint32_t k = 0; ; k++) { /* the experts' first pieces follow as soon as the route is known */
        if (f == 0u) f = atomic_load_explicit(&o->sync.routed, memory_order_acquire);
        if (f == 1u && pushed == 0u) for (; pushed < DEPTH; pushed++) if (push_few(o, r, tid, pushed)) return -41;
        if (k == 2u) break;
        for (uint32_t t = 0; t < o->M; t++) { act[t] = act_xf(o, SC3_MOEQ_SH_GATE + k, t); out[t] = (HVX_Vector *)(guf(o, SHF(o) + t, k) + tid * 64u); }
        if (POPF(o, r, tid) <= 0) return -41;
        strips_few(o->mode[SC3_MOEQ_SH_GATE + k], sh_slotf(o, tid, k), act, out, o->M, SC3_MOEP_D, 2u);
    }
    if (f == 0u) { const uint64_t t0 = qurt_timer_get_ticks(); while ((f = atomic_load_explicit(&o->sync.routed, memory_order_acquire)) == 0u) if (SC3_YIELD(), QURT_TIMER_TIMETICK_TO_US(qurt_timer_get_ticks() - t0) > DMA_US) return -38; }
    if (f != 1u) return 0; /* the error is thread 7's */
    for (; pushed < DEPTH; pushed++) if (push_few(o, r, tid, pushed)) return -41;
    for (uint32_t i = 0; i < 2u * FEW_N(o, tid); i++) {
        const uint32_t k = i & 1u, e = FEW_E(tid, i >> 1);
        for (uint32_t u = 0; u < o->users[e]; u++) { act[u] = act_xf(o, SC3_MOEQ_GATE + k, o->user[e][u] / SC3_MOEP_TOPK); out[u] = (HVX_Vector *)(guf(o, o->user[e][u], k) + FEW_PART(0u, tid, i >> 1) * 64u); }
        if (POPF(o, r, tid) <= 0) return -41;
        KERN(o, tid, 0u, i, o->users[e], strips_gu(o, k, slotf(o, tid, i), e, act, out));
        if (push_few(o, r, tid, i + DEPTH)) return -41;
    }
    return 0;
}
/* all 512 hidden values of an expert */
static void hidden_few(const struct sc3_moef *o, uint32_t e, float *hid) { for (uint32_t v = 0; v < 16u; v += 4u) swiglu4((const HVX_Vector *)guf(o, e, 0) + v, (const HVX_Vector *)guf(o, e, 1) + v, (HVX_Vector *)hid + v); }
static int swiglu_few(struct sc3_moef *o) {
    float hid[SC3_MOEP_FF] __attribute__((aligned(128)));
    for (;;) {
        uint32_t k = atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed);
#ifdef SC3_MOEU
        if (o->unit) { /* the shared expert's tokens first, each as a whole */
            if (k < o->M) { const uint32_t e = SHF(o) + k; sc3_moeu_gu(o, k, 0u, guf(o, e, 0)); sc3_moeu_gu(o, k, 1u, guf(o, e, 1)); hidden_few(o, e, hid); const int rc = sc3_moeu_h(o, k, hid); if (rc) return rc; continue; }
            k -= o->M; if (k >= o->M + 2u * SHF(o)) return 0;
        }
#endif
        if (k < o->M) { struct sc3_moep_job j; j.gate_vec = o->gate_vec; j.x = xff(o, k); o->g[k] = elem_sigmoid_f32(gate_dot(&j)); continue; }
        if ((k -= o->M) >= 2u * (SHF(o) + o->M)) return 0;
        const uint32_t e = k >> 1, b = k & 1u, at = b * 256u; const HVX_Vector *g = (const HVX_Vector *)(guf(o, e, 0) + at), *u = (const HVX_Vector *)(guf(o, e, 1) + at); for (uint32_t v = 0; v < 8u; v += 4u) swiglu4(g + v, u + v, (HVX_Vector *)(hid + at) + v);
#ifdef SC3_IQ3_SCALAR
        const int rc = o->dn3 && e < SHF(o) ? sc3_iq3s_act(hid, act_hf(o, e), b, b + 1u) : sc3_qk_act(o->mode[e >= SHF(o) ? SC3_MOEQ_SH_DOWN : SC3_MOEQ_DOWN], hid, act_hf(o, e), b, b + 1u); if (rc) return rc;
#else
        const int rc = sc3_qk_act(o->mode[e >= SHF(o) ? SC3_MOEQ_SH_DOWN : SC3_MOEQ_DOWN], hid, act_hf(o, e), b, b + 1u); if (rc) return rc;
#endif
    }
}
/* each token's sum in its own order */
static void sums_few(struct sc3_moef *o, uint32_t tid) {
    for (uint32_t t = 0; t < o->M; t++) {
        HVX_Vector acc[8], *y = (HVX_Vector *)(o->y + t * SC3_MOEP_D + tid * 256u); for (uint32_t q = 0; q < 8u; q++) acc[q] = Q6_V_vzero();
        for (uint32_t k = 0; k <= SC3_MOEP_TOPK; k++) { const HVX_Vector w = splat_sf(k < SC3_MOEP_TOPK ? o->wgt[t][k] : o->g[t]), *v = dnf(o, tid, k < SC3_MOEP_TOPK ? t * SC3_MOEP_TOPK + k : SHF(o) + t); for (uint32_t q = 0; q < 8u; q++) acc[q] = mac_qf(acc[q], v[q], w); }
        for (uint32_t q = 0; q < 4u; q++) { const HVX_VectorPair w = Q6_W_vdeal_VVR(acc[2u * q + 1u], acc[2u * q], -4); y[q] = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(w), Q6_V_hi_W(w)); }
    }
}
#ifdef SC3_TWINS
#define SEEN(c) atomic_load_explicit(c, memory_order_acquire)
/* what this thread wrote, vectors included, is there for whoever reads the counter */
static inline void tell(atomic_uint *c, uint32_t n) { __asm__ volatile("syncht" ::: "memory"); atomic_fetch_add_explicit(c, n, memory_order_release); }
/* the sums by parts of 256 values, once every share's down is done: pieces of a part come from several threads. 0 */
static int sums_dealt(struct sc3_moef *o) {
    for (uint32_t b; (b = atomic_fetch_add_explicit(&o->sums, 1u, memory_order_relaxed)) < 8u;) {
#ifdef SC3_MOEU
        if (o->unit) for (uint32_t t = 0; t < o->M; t++) sc3_moeu_dn(o, t, b, dnf(o, b, SHF(o) + t));
#endif
        sums_few(o, b); }
    return 0;
}
#endif
static int down_few(struct sc3_moef *o, dma_ring *r, uint32_t tid) {
    const uint8_t *act[SC3_MOEF_M]; HVX_Vector *out[SC3_MOEF_M];
    for (uint32_t i = 0; i <= FEW_N(o, tid); i++) {
        const uint32_t s = i == FEW_N(o, tid), n = s ? o->M : o->users[FEW_E(tid, i)]; if (i == DEPTH && carry_pop(o, r, tid)) return -41;
        for (uint32_t u = 0; u < n; u++) { const uint32_t e = s ? SHF(o) + u : o->user[FEW_E(tid, i)][u]; act[u] = act_hf(o, e); out[u] = dnf(o, FEW_PART(s, tid, i), e); }
        if (POPF(o, r, tid) <= 0) return -41;
        if (s) strips_few(o->mode[SC3_MOEQ_SH_DOWN], slot_of(o, tid, 2u * FEW_N(o, tid) + i), act, out, n, SC3_MOEP_FF, 8u); else strips_dn(o, slot_of(o, tid, 2u * FEW_N(o, tid) + i), act, out, n);
        if (push_few(o, r, tid, 2u * FEW_N(o, tid) + i + DEPTH)) return -41;
    }
    if (carry_pop(o, r, tid)) return -41;
#ifdef SC3_TWINS
    if (few_deal.nt) {
        tell(&o->ended, 1u); const uint64_t t0 = qurt_timer_get_ticks();
        for (uint32_t n = 0u; SEEN(&o->ended) < 8u;) { if (atomic_load_explicit(&o->sync.err, memory_order_relaxed)) return 0; SC3_YIELD(); if ((++n & 1023u) == 0u && QURT_TIMER_TIMETICK_TO_US(qurt_timer_get_ticks() - t0) > DMA_US) return -38; }
        return sums_dealt(o); }
#endif
    sums_few(o, tid);
    return 0;
}
#ifdef SC3_MOEU
#ifndef SC3_TWINS
#define SEEN(c) atomic_load_explicit(c, memory_order_acquire)
/* what this thread wrote, vectors included, is there for whoever reads the counter */
static inline void tell(atomic_uint *c, uint32_t n) { __asm__ volatile("syncht" ::: "memory"); atomic_fetch_add_explicit(c, n, memory_order_release); }
#endif
/* thread 7's part and its helpers', in either step: 1 did something, 0 nothing to do now. all: strips of the step */
static int unit_turn(struct sc3_moef *o, uint32_t tid, uint32_t w, uint32_t helpers, uint32_t all) {
    if (tid == 7u) { if (atomic_load_explicit(&o->us[w].done, memory_order_relaxed) || SEEN(&o->us[w].bytes) != all) return 0; UNITF(o, tid, if (w) sc3_moeu_dn_mul(o); else sc3_moeu_gu_mul(o)); tell(&o->us[w].done, 1u); return 1; }
    if (tid >= helpers || o->ut[tid][w].helped || !SEEN(&o->us[w].there)) return 0;
    if (w) sc3_moeu_dn_strip(o, 7u, tid); else sc3_moeu_gu_strip(o, 7u, tid >> 1, tid & 1u);
    o->ut[tid][w].helped = 1u; tell(&o->us[w].bytes, 1u); return 1;
}
static int poll_gu(struct sc3_moef *o, dma_ring *r, uint32_t tid) {
    const uint8_t *act[SC3_MOEF_M]; HVX_Vector *out[SC3_MOEF_M]; const uint32_t f = SEEN(&o->sync.routed);
    if (f == 1u && !o->ut[tid][0].first) { for (uint32_t i = 0; i < DEPTH; i++) if (push_few(o, r, tid, i)) return -41; o->ut[tid][0].first = 1u; }
    if (o->ut[tid][0].k < 2u) { const uint32_t up = o->ut[tid][0].k++; if (POPF(o, r, tid) <= 0) return -41; /* stored gate, then up */
        if (tid < 7u) { UNITF(o, tid, sc3_moeu_gu_strip(o, tid, up, 0u); sc3_moeu_gu_strip(o, tid, up, 1u)); tell(&o->us[0].bytes, 2u); } else if (up) tell(&o->us[0].there, 1u);
        return 1; }
    if (unit_turn(o, tid, 0u, 4u, 32u)) return 1;
    if (f == 2u) return 2; /* the error is thread 7's */
    if (o->ut[tid][0].first && o->ut[tid][0].i < 2u * FEW_N(o, tid)) { const uint32_t i = o->ut[tid][0].i++, k = i & 1u, e = FEW_E(tid, i >> 1);
        for (uint32_t u = 0; u < o->users[e]; u++) { act[u] = act_xf(o, SC3_MOEQ_GATE + k, o->user[e][u] / SC3_MOEP_TOPK); out[u] = (HVX_Vector *)(guf(o, o->user[e][u], k) + FEW_PART(0u, tid, i >> 1) * 64u); }
        if (POPF(o, r, tid) <= 0) return -41;
        KERN(o, tid, 0u, i, o->users[e], strips_gu(o, k, slotf(o, tid, i), e, act, out));
        return push_few(o, r, tid, i + DEPTH) ? -41 : 1; }
    return o->ut[tid][0].first && (tid < 4u ? o->ut[tid][0].helped : tid < 7u || atomic_load_explicit(&o->us[0].done, memory_order_relaxed)) ? 2 : 0;
}
static int poll_down(struct sc3_moef *o, dma_ring *r, uint32_t tid) {
    const uint8_t *act[SC3_MOEF_M]; HVX_Vector *out[SC3_MOEF_M]; const uint32_t i = o->ut[tid][1].i;
    if (!o->ut[tid][1].k && i == (FEW_N(o, tid) < DEPTH ? FEW_N(o, tid) : DEPTH)) { o->ut[tid][1].k = 1u; if (POPF(o, r, tid) <= 0) return -41; /* asked for behind the experts' first pieces */
        if (tid < 7u) { UNITF(o, tid, for (uint32_t h = 0; h < 8u; h++) sc3_moeu_dn_strip(o, tid, h)); tell(&o->us[1].bytes, 8u); } else { tell(&o->us[1].there, 1u); sc3_moeu_dn_strip(o, 7u, 7u); tell(&o->us[1].bytes, 1u); }
        return 1; }
    if (unit_turn(o, tid, 1u, 7u, 64u)) return 1;
    if (i < FEW_N(o, tid)) { o->ut[tid][1].i++; if (i == DEPTH && carry_pop(o, r, tid)) return -41;
        for (uint32_t u = 0; u < o->users[FEW_E(tid, i)]; u++) { const uint32_t e = o->user[FEW_E(tid, i)][u]; act[u] = act_hf(o, e); out[u] = dnf(o, FEW_PART(0u, tid, i), e); }
        if (POPF(o, r, tid) <= 0) return -41;
        KERN(o, tid, 1u, i, o->users[FEW_E(tid, i)], strips_dn(o, slotf(o, tid, 2u * FEW_N(o, tid) + i), act, out, o->users[FEW_E(tid, i)]));
        return push_few(o, r, tid, 2u * FEW_N(o, tid) + i + DEPTH) ? -41 : 1; }
    if (carry_pop(o, r, tid)) return -41;
#ifdef SC3_TWINS
    if (few_deal.nt) { if (!o->ut[tid][1].first) { o->ut[tid][1].first = 1u; tell(&o->ended, 1u); } return SEEN(&o->us[1].done) && SEEN(&o->ended) == 8u ? sums_dealt(o), 2 : 0; }
#endif
    if (!SEEN(&o->us[1].done)) return 0;
    for (uint32_t t = 0; t < o->M; t++) sc3_moeu_dn(o, t, tid, dnf(o, tid, SHF(o) + t));
    sums_few(o, tid); return 2;
}
int sc3_moef_poll(struct sc3_moef *o, dma_ring *r, uint32_t tid, uint32_t step) { return step == SC3_MOEO_GU ? poll_gu(o, r, tid) : poll_down(o, r, tid); }
/* a thread's step to its end; another one's error ends it, too */
static int unit_step(struct sc3_moef *o, dma_ring *r, uint32_t tid, uint32_t step) {
    uint64_t t0 = 0u; uint32_t n = 0u; int rc;
    while ((rc = sc3_moef_poll(o, r, tid, step)) < 2 && rc >= 0) {
        if (rc == 1) { t0 = 0u; n = 0u; continue; }
        if (atomic_load_explicit(&o->sync.err, memory_order_relaxed)) return 0; /* told at the meeting point */
        SC3_YIELD(); /* the piece it waits for may be the other share's of this thread */
        if ((++n & 1023u) == 0u) { const uint64_t t = qurt_timer_get_ticks(); if (!t0) t0 = t; else if (QURT_TIMER_TIMETICK_TO_US(t - t0) > DMA_US) return -38; }
    }
    return rc < 0 ? rc : 0;
}
#endif
int sc3_moef_step(struct sc3_moef *o, dma_ring *r, uint32_t tid, uint32_t step) {
#ifdef SC3_MOEU
    if (o->unit && (step == SC3_MOEO_GU || step == SC3_MOEO_DOWN)) return unit_step(o, r, tid, step);
    if (o->unit && step == SC3_MOEO_SWIGLU && push(r, o->vtcm + o->u_raw + tid * o->shd_b, o->sh[2] + (uint64_t)tid * TILES * sc3_qk_tile_bytes(o->mode[SC3_MOEQ_SH_DOWN]), TILES * sc3_qk_tile_bytes(o->mode[SC3_MOEQ_SH_DOWN]))) return -41;
#endif
    if (step == SC3_MOEO_SWIGLU && carry_push(o, r, tid)) return -41;
    switch (step) {
    case SC3_MOEO_STAGE:  return stage_few(o, r, tid);
    case SC3_MOEO_ROUTER: if (POPF(o, r, tid) <= 0) return -41; router_few(o, tid); return 0;
    case SC3_MOEO_EXP:    return 0; /* the choice starts from the logits */
    case SC3_MOEO_GU:     return gate_up_few(o, r, tid);
    case SC3_MOEO_SWIGLU: return swiglu_few(o);
    case SC3_MOEO_DOWN:   return down_few(o, r, tid);
    default: return -40; }
}
int sc3_moef_run(struct sc3_moef *o, dma_ring *r, uint32_t tid) {
    int stop = 0;
    for (uint32_t s = 0; s < SC3_MOEO_NSTEP && stop == 0; s++) {
        int rc = 0; if (s == SC3_MOEO_EXP) continue;
#ifdef SC3_PP_PROF
        o->ps[tid] = s; const uint64_t p0 = qurt_timer_get_ticks();
#endif
        if (s == SC3_MOEO_GU) { rc = sc3_moef_choose(o);
            if (tid == SC3_MOEP_NTH - 1u) { const uint64_t t0 = qurt_timer_get_ticks(); int e = rc;
                while (atomic_load_explicit(&o->chosen, memory_order_acquire) < o->M) if (SC3_YIELD(), QURT_TIMER_TIMETICK_TO_US(qurt_timer_get_ticks() - t0) > DMA_US) { e = -38; break; }
                if (e == 0) e = sc3_moef_route(o); rc = e; atomic_store_explicit(&o->sync.routed, e ? 2u : 1u, memory_order_release); } }
#ifdef SC3_PP_PROF
        const int src = sc3_moef_step(o, r, tid, s); const uint64_t p1 = qurt_timer_get_ticks(); stop = meet(&o->sync, s, rc ? rc : src); o->pf[tid][s][0] = p1 - p0; o->pf[tid][s][1] = qurt_timer_get_ticks() - p1;
#else
        const int src = sc3_moef_step(o, r, tid, s); stop = meet(&o->sync, s, rc ? rc : src);
#endif
    }
    if (stop) { const int drc = sc3_moeo_drain(r); return drc ? drc : stop; }
    return 0;
}
