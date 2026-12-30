/* See sc3_pp_elem.h. */
#include <string.h>
#include "sc3_pp_elem.h"
#include "sc3_quasar_kern.h"
#include "sc3_pp_hvx.h"
#include "sc3_pp_gate.h"
/* a / (1 + exp(-a)) times b; n: vectors of 64 halves, even */
static __attribute__((noinline)) void gated(HVX_Vector *restrict b, const HVX_Vector *restrict a, const HVX_Vector *tab, uint32_t n) {
    const HVX_Vector t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), tab[2]);
    for (uint32_t i = 0; i < n; i += 2u) { HVX_Vector g[2]; gate_two(g, a + i, tab, t2); b[i] = times(times(a[i], g[0]), b[i]); b[i + 1u] = times(times(a[i + 1u], g[1]), b[i + 1u]); }
}
/* GELU as 0.5 a (1 + tanh(sqrt(2 / pi) (a + 0.044715 a^3))) = a / (1 + exp(-u)), u = a (1.59577 + 0.071355 a^2), times b. Beyond 5 the sigmoid is as good as 1, below -5 it is 0 */
INL void gelu_two(HVX_Vector *restrict b, const HVX_Vector *restrict a, const HVX_Vector *tab, HVX_Vector t2) {
    const HVX_Vector hi = Q6_Vh_vsplat_R(0x4500), lo = Q6_Vh_vsplat_R(0xC500), k0 = Q6_Vh_vsplat_R(0x3E62), k1 = Q6_Vh_vsplat_R(0x2C91); HVX_Vector g[2], u[2];
    for (uint32_t k = 0; k < 2u; k++) { const HVX_Vector x = Q6_Vhf_vfmax_VhfVhf(Q6_Vhf_vfmin_VhfVhf(a[k], hi), lo); u[k] = times(x, Q6_Vhf_vadd_VhfVhf(k0, times(times(x, x), k1))); }
    gate_two(g, u, tab, t2);
    for (uint32_t k = 0; k < 2u; k++) b[k] = times(times(a[k], Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(lo, a[k]), Q6_V_vzero(), g[k])), b[k]);
}
static __attribute__((noinline)) void gated_gelu(HVX_Vector *restrict b, const HVX_Vector *restrict a, const HVX_Vector *tab, uint32_t n) {
    const HVX_Vector t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), tab[2]); uint32_t i = 0;
#if __HVX_ARCH__ < 81
    if (n <= 4u) { /* apart: hexagon-clang 21.0.04 leaves the overlapped loop wrongly after two rounds (a qf32 read as sf, see sim-test/qf-types.py) */
#pragma clang loop pipeline(disable)
        for (; i < n; i += 2u) gelu_two(b + i, a + i, tab, t2);
        return; }
#endif
    for (; i < n; i += 2u) gelu_two(b + i, a + i, tab, t2);
}
#ifdef SC3_STEPS_MULTI
#include "sc3_pp_relu2.h"
static __attribute__((noinline)) void squared(HVX_Vector *restrict b, const HVX_Vector *restrict a, const HVX_Vector *tab, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) { const HVX_VectorPair p = wide(a[i]); b[i] = pack(sc3_relu2(Q6_V_lo_W(p)), sc3_relu2(Q6_V_hi_W(p))); }
}
#define SC3_PPC_ACTS SC3_PPC_RELU2
#define ACT_OF(act) ((act) == SC3_PPC_RELU2 ? squared : (act) == SC3_PPC_GELU ? gated_gelu : gated)
#else
#define SC3_PPC_ACTS SC3_PPC_GELU
#define ACT_OF(act) ((act) == SC3_PPC_GELU ? gated_gelu : gated)
#endif
/* b x of a token as floats; n: vectors of 64 halves */
static __attribute__((noinline)) void product(HVX_Vector *restrict d, const HVX_Vector *b, const HVX_Vector *x, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) { const HVX_VectorPair p = HMUL(b[i], x[i]), w = Q6_W_vshuff_VVR(SF(Q6_V_hi_W(p)), SF(Q6_V_lo_W(p)), -4); d[2u * i] = Q6_V_lo_W(w); d[2u * i + 1u] = Q6_V_hi_W(w); }
}
/* the filter over len rows of W floats that lie one after the other, times c */
static __attribute__((noinline)) void filter(HVX_Vector *restrict y, const HVX_Vector *restrict rows, const HVX_Vector *restrict taps, const HVX_Vector *restrict c, uint32_t len, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        HVX_Vector s = Q6_V_vzero(), u = s; const HVX_Vector *r = rows + 2u * i, *t = taps + 2u * i;
        for (uint32_t k = 0; k < len; k++, r += 2u * n, t += 2u * n) { s = QADD(s, Q6_Vqf32_vmpy_VsfVsf(r[0], t[0])); u = QADD(u, Q6_Vqf32_vmpy_VsfVsf(r[1], t[1])); }
        const HVX_VectorPair w = wide(c[i]); y[i] = pack(MUL(SF(s), Q6_V_lo_W(w)), MUL(SF(u), Q6_V_hi_W(w)));
    }
}
/* the same for vectors i0 to i0 + m of a single token: rows before it straight from the state, its own in now */
static __attribute__((noinline)) void filter_one(HVX_Vector *restrict y, const HVX_Vector *restrict st, const HVX_Vector *restrict now, const HVX_Vector *restrict taps, const HVX_Vector *restrict c, uint32_t len, uint32_t n, uint32_t m) {
    for (uint32_t i = 0; i < m; i++) {
        HVX_Vector s = Q6_V_vzero(), u = s; const HVX_Vector *r = st + 2u * i, *t = taps + 2u * i;
        for (uint32_t k = 0; k + 1u < len; k++, r += 2u * n, t += 2u * n) { s = QADD(s, Q6_Vqf32_vmpy_VsfVsf(r[0], t[0])); u = QADD(u, Q6_Vqf32_vmpy_VsfVsf(r[1], t[1])); }
        s = QADD(s, Q6_Vqf32_vmpy_VsfVsf(now[2u * i], t[0])); u = QADD(u, Q6_Vqf32_vmpy_VsfVsf(now[2u * i + 1u], t[1]));
        const HVX_VectorPair w = wide(c[i]); y[i] = pack(MUL(SF(s), Q6_V_lo_W(w)), MUL(SF(u), Q6_V_hi_W(w)));
    }
}
#define SLICE 4u /* vectors of 64 halves */
static int one_token(struct sc3_ppc *o) {
    const uint32_t n = o->W / 64u, i = SLICE * atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed); if (i >= n) return 2;
    const uint32_t m = le(SLICE, n - i), move = o->what == SC3_PPC_MOVE; const HVX_Vector *a = (const HVX_Vector *)o->a + i, *t = (const HVX_Vector *)o->taps + 2u * i; HVX_Vector *s = (HVX_Vector *)(uintptr_t)o->state + 2u * i, now[2u * SLICE];
    if (!move) { l2f(s, m * 256u, o->W * 4u, o->len - 1u); l2f(t, m * 256u, o->W * 4u, o->len); }
    product(now, a, a + 2u * n, m);
    if (!move) { filter_one((HVX_Vector *)o->b + i, s, now, t, a + n, o->len, n, m); return 1; }
    for (uint32_t k = 0; k + 2u < o->len; k++) memcpy(s + (size_t)k * 2u * n, s + (size_t)(k + 1u) * 2u * n, m * 256u);
    memcpy(s + (size_t)(o->len - 2u) * 2u * n, now, m * 256u); return 1;
}
static void row_of(const struct sc3_ppc *o, int32_t t, HVX_Vector *d) { /* b x of token t; before the batch from the state */
    const uint32_t n = o->W / 64u; if (t < 0) { memcpy(d, o->state + (size_t)((int32_t)o->len - 1 + t) * o->W, o->W * 4u); return; }
    const HVX_Vector *a = (const HVX_Vector *)(o->a + (size_t)t * 3u * o->W); product(d, a, a + 2u * n, n);
}
/* a row of halves as floats and back; n: values, a multiple of 128 */
__attribute__((noinline)) void sc3_ppc_wide(float *restrict d, const __fp16 *restrict s, uint32_t n) { const HVX_Vector *a = (const HVX_Vector *)s; HVX_Vector *b = (HVX_Vector *)d; for (uint32_t i = 0; i < n / 64u; i++) { const HVX_VectorPair w = wide(a[i]); b[2u * i] = Q6_V_lo_W(w); b[2u * i + 1u] = Q6_V_hi_W(w); } }
__attribute__((noinline)) void sc3_ppc_half(__fp16 *restrict d, const float *restrict s, uint32_t n) { const HVX_Vector *a = (const HVX_Vector *)s; HVX_Vector *b = (HVX_Vector *)d; for (uint32_t i = 0; i < n / 64u; i++) b[i] = pack(a[2u * i], a[2u * i + 1u]); }
/* ---- experts' rows ---- */
#define FEW 4u /* rows a thread takes at a time */
static __attribute__((noinline)) void add_times(HVX_Vector *restrict d, const HVX_Vector *restrict s, HVX_Vector g, uint32_t n) { for (uint32_t j = 0; j < n; j++) { const HVX_VectorPair p = wide(s[j]); d[2u * j] = ADD(d[2u * j], MUL(Q6_V_lo_W(p), g)); d[2u * j + 1u] = ADD(d[2u * j + 1u], MUL(Q6_V_hi_W(p), g)); } }
static __attribute__((noinline)) void add_row(HVX_Vector *restrict d, const HVX_Vector *restrict s, uint32_t n) { for (uint32_t j = 0; j < n; j++) { const HVX_VectorPair p = wide(d[j]); d[j] = pack(ADD(Q6_V_lo_W(p), s[2u * j]), ADD(Q6_V_hi_W(p), s[2u * j + 1u])); } }
/* d += s / sqrt(mean of s^2 + eps) times g; n: vectors of 64 halves. 0: a number that is not finite */
static __attribute__((noinline)) int add_normed(HVX_Vector *restrict d, const HVX_Vector *restrict s, const HVX_Vector *restrict g, float eps, uint32_t n) {
    HVX_Vector q = Q6_V_vzero(); for (uint32_t j = 0; j < n; j++) { const HVX_VectorPair p = wide(s[j]); q = QADD(q, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), Q6_V_lo_W(p)), Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), Q6_V_hi_W(p)))); }
    float f[32] __attribute__((aligned(128))), z = 0.0f; *(HVX_Vector *)f = SF(q); for (uint32_t i = 0; i < 32u; i++) z += f[i]; const float inv = 1.0f / __builtin_sqrtf(z / (float)(n * 64u) + eps); if (!(inv > 0.0f && inv < __builtin_inff())) return 0;
    const HVX_Vector v = fl(inv); for (uint32_t j = 0; j < n; j++) { const HVX_VectorPair p = wide(s[j]), e = wide(d[j]); d[j] = pack(ADD(Q6_V_lo_W(e), MUL(MUL(Q6_V_lo_W(p), v), g[2u * j])), ADD(Q6_V_hi_W(e), MUL(MUL(Q6_V_hi_W(p), v), g[2u * j + 1u]))); }
    return 1;
}
static int by_rows(struct sc3_ppc *o) {
    const uint32_t n = o->W / 64u, w = o->what, k0 = FEW * atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed); if (k0 >= o->M) return 2;
    const uint32_t k1 = k0 + le(FEW, o->M - k0);
    if (w == SC3_PPC_TAKE) for (uint32_t k = k0; k < k1; k++) l2f(o->a + (size_t)o->list[k] * o->W, 128u, 128u, n);
    if (w == SC3_PPC_GIVE) for (uint32_t k = k0; k < k1; k++) l2f(o->sum + (size_t)o->list[k] * o->W, 128u, 128u, 2u * n);
    for (uint32_t k = k0; k < k1; k++) {
        if (w == SC3_PPC_TAKE) memcpy(o->b + (size_t)k * o->W, o->a + (size_t)o->list[k] * o->W, o->W * 2u);
        else if (w == SC3_PPC_CLEAR) memset(o->sum + (size_t)k * o->W, 0, o->W * 4u);
        else if (w == SC3_PPC_GIVE) add_times((HVX_Vector *)(o->sum + (size_t)o->list[k] * o->W), (const HVX_Vector *)(o->a + (size_t)k * o->W), fl(o->wgt[k]), n);
        else if (w == SC3_PPC_PART) memcpy(o->b + (size_t)k * o->W, o->a + (size_t)k * o->from, o->W * 2u);
        else if (w == SC3_PPC_INPUTS) { for (uint32_t i = 0; i < o->W; i += o->len) { const size_t at = (size_t)k * o->W + i; if (i + o->len < o->W) { l2f(o->a + at + o->len, 128u, 128u, o->len / 64u); l2f(o->b + at + o->len, 128u, 128u, o->len / 64u); } if (!add_normed((HVX_Vector *)(o->b + at), (const HVX_Vector *)(o->a + at), (const HVX_Vector *)o->taps, o->eps, o->len / 64u)) return -55; } }
        else if (w == SC3_PPC_ADD) add_row((HVX_Vector *)(o->b + (size_t)k * o->W), (const HVX_Vector *)o->taps, n);
        else sc3_ppc_half(o->b + (size_t)k * o->W, o->sum + (size_t)k * o->W, o->W);
    }
    return 1;
}
int sc3_ppc_reset(struct sc3_ppc *o) {
    if (o->what == SC3_PPC_PART || o->what == SC3_PPC_INPUTS) { const int in = o->what == SC3_PPC_INPUTS;
        if (!o->M || o->M > 8192u || o->W < 128u || o->W % 128u || o->W > 65536u || !o->a || !o->b || (((uintptr_t)o->a | (uintptr_t)o->b | (uintptr_t)o->taps) & 127u) || (in ? !o->taps || o->len < 128u || o->len % 128u || o->W % o->len || !(o->eps > 0.0f) : o->from < o->W || o->from % 64u)) return -77;
        atomic_store(&o->next, 0u); return 0; }
    if (o->what >= SC3_PPC_TAKE) { const uint32_t w = o->what, a = w == SC3_PPC_TAKE || w == SC3_PPC_GIVE, b = w == SC3_PPC_TAKE || w == SC3_PPC_HALF || w == SC3_PPC_ADD;
        if (w > SC3_PPC_ADD || (w == SC3_PPC_ADD && (!o->taps || (uintptr_t)o->taps & 127u)) || !o->M || o->M > 8192u || o->W < 128u || o->W % 128u || o->W > SC3_PPC_MAX_W || (a && (!o->a || !o->list)) || (b && !o->b) || (w != SC3_PPC_TAKE && w != SC3_PPC_ADD && !o->sum) || (w == SC3_PPC_GIVE && !o->wgt) || (((uintptr_t)o->a | (uintptr_t)o->b | (uintptr_t)o->sum) & 127u)) return -77;
        atomic_store(&o->next, 0u); return 0; }
    if (!o->M || o->M > 8192u || o->W < 128u || o->W % 128u || !o->a || !o->b || !o->vtcm || (((uintptr_t)o->vtcm | (uintptr_t)o->a | (uintptr_t)o->b | (uintptr_t)o->taps | (uintptr_t)o->state) & 127u)) return -77;
    if (o->what == SC3_PPC_GATED) { if (o->vtcm_size < 4096u || o->W > 65536u || o->act > SC3_PPC_ACTS || o->from % 64u || o->from > o->W) return -77; gate_table(o->vtcm + SC3_PPC_TAB); }
    else if ((o->what != SC3_PPC_CONV && (o->what != SC3_PPC_MOVE || o->M != 1u)) || o->len < 2u || o->len > SC3_PPC_MAX_L || o->W > SC3_PPC_MAX_W || o->vtcm_size < SC3_PPC_VTCM(o->W) || !o->taps || !o->state) return -77;
    atomic_store(&o->next, 0u); return 0;
}
int sc3_ppc_poll(struct sc3_ppc *o, uint32_t tid) {
    if (tid >= SC3_PPC_HVX) return 2;
    if (o->what >= SC3_PPC_TAKE) return by_rows(o);
    if (o->M == 1u && o->what != SC3_PPC_GATED) return one_token(o);
    const uint32_t conv = o->what == SC3_PPC_CONV, B = conv ? SC3_PPC_BLOCK : 2u, t0 = B * atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed), n = o->W / 64u; if (t0 >= o->M) return 2;
    const uint32_t m = le(B, o->M - t0);
    if (!conv) { for (uint32_t k = 0; k < m; k++) { const size_t at = (size_t)(t0 + k) * o->W; if (k + 1u < m) { l2f(o->a + at + o->W, 128u, 128u, n); l2f(o->b + at + o->W, 128u, 128u, n); }
            ACT_OF(o->act)((HVX_Vector *)(o->b + at), (const HVX_Vector *)(o->a + at), (const HVX_Vector *)(o->vtcm + SC3_PPC_TAB), o->from ? (o->from + 127u) / 128u * 2u : n); if (o->from) memset(o->b + at + o->from, 0, (o->W - o->from) * 2u); } return 1; }
    HVX_Vector *const d = (HVX_Vector *)(o->vtcm + SC3_PPC_ROWS(o->W, tid)); const uint32_t back = o->len - 1u;
    for (uint32_t k = 0; k < back + m; k++) { const uint32_t nx = t0 + k + 1u - back; if (t0 + k + 1u >= back && k + 1u < back + m) l2f(o->a + (size_t)nx * 3u * o->W, 128u, 128u, 3u * n); row_of(o, (int32_t)(t0 + k) - (int32_t)back, d + (size_t)k * 2u * n); }
    for (uint32_t k = 0; k < m; k++) filter((HVX_Vector *)(o->b + (size_t)(t0 + k) * o->W), d + (size_t)k * 2u * n, (const HVX_Vector *)o->taps, (const HVX_Vector *)(o->a + (size_t)(t0 + k) * 3u * o->W) + n, o->len, n);
    return 1;
}
void sc3_ppc_state(const struct sc3_ppc *o, float *state) { /* oldest first, so a row is read before it is replaced */
    for (uint32_t k = 0; k + 1u < o->len; k++) { const int32_t t = (int32_t)(o->M + k) - (int32_t)(o->len - 1u); HVX_Vector *d = (HVX_Vector *)(state + (size_t)k * o->W);
        if (t < 0) memmove(d, o->state + (size_t)((int32_t)o->len - 1 + t) * o->W, o->W * 4u); else row_of(o, t, d); }
}
