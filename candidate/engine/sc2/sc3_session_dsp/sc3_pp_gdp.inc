/* See sc3_pp_gdp.h. Included by sc3_pp_gdn_in.c, whose convolution, SiLU and norms it uses. */
#include "sc3_pp_gdp.h"
int sc3_ppdp_reset(struct sc3_ppdp *o) {
#define BAD(p) (!(p) || ((uintptr_t)(p) & 127u))
    if (!o->M || !o->r || o->r > 8u || o->M * o->r > 16384u || !o->H || o->H > 32u || o->H % 2u || BAD(o->vtcm)) return -77;
    if (o->what == SC3_PPDP_ALONG && o->M * o->r > 32u) return -77;
    if (o->what == SC3_PPDP_CONV || o->what == SC3_PPDP_ALONG) { if (BAD(o->x) || BAD(o->y) || BAD(o->taps) || BAD(o->ring) || o->xs < SC3_PPDP_C(o->H, o->r) || o->ys < SC3_PPDP_ROW(o->H) || (o->xs | o->ys) % 64u || (((uintptr_t)o->hist | (uintptr_t)o->keep) & 127u) || !(o->eps > 0.0f)) return -77; }
    if (o->what == SC3_PPDP_COEF || o->what == SC3_PPDP_ALONG) { if (BAD(o->b) || !o->al || BAD(o->dt) || BAD(o->a) || BAD(o->beta) || BAD(o->d) || o->bs % 64u || o->bs < o->r * o->H || o->decay_min > 0.0f) return -77;
        for (uint32_t h = 0; h < o->H; h++) if (!(o->a[h] < 0.0f)) return -56; }
    if (o->what == SC3_PPDP_FINISH) { if (BAD(o->s) || BAD(o->z) || BAD(o->norm) || BAD(o->out) || o->ss < o->H * 64u || o->zs < o->H * 64u || o->os < o->H * 64u || (o->ss | o->zs | o->os) % 64u || !(o->eps_out > 0.0f)) return -77; }
    if (o->what < SC3_PPDP_CONV || o->what > SC3_PPDP_ALONG) return -77;
#undef BAD
    gate_table(o->vtcm); atomic_store(&o->next, 0u); return 0;
}
/* a head of q or k (two vectors), or of v (one), for all tokens */
static void dp_conv(const struct sc3_ppdp *o, uint32_t u) {
    const uint32_t H = o->H, r = o->r, C = SC3_PPDP_C(H, r), qk = H * (1u + r), unit = u < qk, n = unit ? 2u : 1u, ch = unit ? u * 128u : qk * 128u + (u - qk) * 64u, j = unit ? u - H : u - qk; /* j: updates x heads of k, or of v */
    const size_t to = u < H ? (size_t)(r - 1u) * o->ys + u * 128u : (size_t)(j / H) * o->ys + (unit ? (H + j % H) * 128u : 2u * H * 128u + j % H * 64u);
    HVX_Vector w[4][2], p[3][2]; const HVX_Vector zero = Q6_V_vzero(), *gt = (const HVX_Vector *)o->vtcm, t2 = Q6_Vh_vsub_VhVh(zero, gt[2]);
    for (uint32_t i = 0; i < 2u; i++) { for (uint32_t k = 0; k < 4u; k++) { const HVX_Vector *c = (const HVX_Vector *)(o->taps + (size_t)k * C + ch) + 2u * i; w[k][i] = i < n ? pack(c[0], c[1]) : zero; }
        for (uint32_t k = 0; k < 3u; k++) { p[k][i] = i >= n ? zero : o->hist ? ((const HVX_Vector *)(o->hist + (size_t)k * C + ch))[i] : ((const HVX_Vector *)(o->ring + (size_t)k * C + ch))[i]; } }
    if (o->keep) for (uint32_t k = 0; k < 3u; k++) for (uint32_t i = 0; i < n; i++) ((HVX_Vector *)(o->keep + (size_t)k * C + ch))[i] = p[k][i];
    uint32_t a = 0, b = 1, c = 2; /* oldest to newest */
    for (uint32_t t = 0; t < o->M; t++) { const HVX_Vector *x = (const HVX_Vector *)(o->x + (size_t)t * o->xs + ch); HVX_Vector *y = (HVX_Vector *)(o->y + (size_t)t * r * o->ys + to), s[2];
        if (t % 16u == 0u && t + 16u < o->M) l2f(x + 16u * (o->xs / 64u), n * 128u, o->xs * 2u, le(16u, o->M - t - 16u));
        const HVX_Vector x0 = x[0], x1 = n > 1u ? x[1] : zero, z[2] = { taps(p[a][0], p[b][0], p[c][0], x0, w[0][0], w[1][0], w[2][0], w[3][0]), taps(p[a][1], p[b][1], p[c][1], x1, w[0][1], w[1][1], w[2][1], w[3][1]) };
        silu(s, z, gt, t2); p[a][0] = x0; p[a][1] = x1; if (o->keep) { HVX_Vector *e = (HVX_Vector *)(o->keep + (size_t)(3u + t) * C + ch); e[0] = x0; if (n > 1u) e[1] = x1; }
        if (unit) { HVX_Vector q = squares(s); for (uint32_t k = 64u; k >= 4u; k /= 2u) q = ADD(q, Q6_V_vror_VR(q, k)); q = scales(q, o->eps); s[0] = times(s[0], q); s[1] = times(s[1], q); }
        y[0] = s[0]; if (n > 1u) y[1] = s[1]; { const uint32_t q = a; a = b; b = c; c = q; } }
    if (o->keep) return;
    const uint32_t od[3] = { a, b, c }; for (uint32_t k = 0; k < 3u; k++) for (uint32_t i = 0; i < n; i++) ((HVX_Vector *)(o->ring + (size_t)k * C + ch))[i] = p[od[k]][i];
}
/* 32 updates of all heads */
static void dp_coef(const struct sc3_ppdp *o, uint32_t c) {
    const uint32_t r = o->r, n = le(32u, o->M * r - 32u * c); const HVX_Vector one = fl(1.0f), dt = *(const HVX_Vector *)o->dt, sa = MUL(*(const HVX_Vector *)o->a, fl(1.4426950409f)), low = fl(o->decay_min < 0.0f ? o->decay_min * 1.4426950409f : -200.0f); HVX_Vector a[32];
#define ROW(p, at) Q6_V_lo_W(wide(*(const HVX_UVector *)((p) + (at))))
    for (uint32_t t = 0; t < 32u; t++) { const uint32_t i = 32u * c + t; a[t] = t < n ? elem_sigmoid_hvx(ROW(o->b + (size_t)(i / r) * o->bs, i % r * o->H)) : Q6_V_vzero(); }
    turn((HVX_Vector *)o->beta + 32u * c, a);
    for (uint32_t t = 0; t < 32u; t++) { const uint32_t i = 32u * c + t; a[t] = t >= n ? Q6_V_vzero() : i % r ? one : elem_exp2_hvx(Q6_Vsf_vmax_VsfVsf(MUL(softplus(ADD(ROW(o->al + (size_t)(i / r) * o->bs, 0u), dt)), sa), low)); }
    turn((HVX_Vector *)o->d + 32u * c, a);
#undef ROW
}
/* a token. The state step leaves out its factor 1 / sqrt(128), which only the epsilon can tell */
static void dp_finish(const struct sc3_ppdp *o, uint32_t t, uint32_t tid) {
    const uint32_t H = o->H; const HVX_Vector *s = (const HVX_Vector *)(o->s + (size_t)t * o->ss), *z = (const HVX_Vector *)(o->z + (size_t)t * o->zs), *gt = (const HVX_Vector *)o->vtcm, t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), gt[2]), *nm = (const HVX_Vector *)o->norm;
    HVX_Vector *restrict p = (HVX_Vector *)(o->vtcm + 1024u + tid * SC3_PPDP_NEAR), *restrict q = p + 64, *restrict d = (HVX_Vector *)(o->out + (size_t)t * o->os);
    if (t + 7u < o->M) { l2f(s + 7u * (o->ss / 64u), 128u, 128u, H); l2f(z + 7u * (o->zs / 64u), 128u, 128u, H); }
    for (uint32_t h = 0; h < H; h += 2u) { HVX_Vector g[2]; silu(g, z + h, gt, t2); for (uint32_t i = 0; i < 2u; i++) { const HVX_VectorPair x = wide(s[h + i]), y = wide(g[i]); const HVX_Vector a = MUL(Q6_V_lo_W(x), Q6_V_lo_W(y)), b = MUL(Q6_V_hi_W(x), Q6_V_hi_W(y)); p[2u * (h + i)] = a; p[2u * (h + i) + 1u] = b; q[h + i] = ADD(MUL(a, a), MUL(b, b)); } }
    for (uint32_t h = H; h < 32u; h++) q[h] = Q6_V_vzero();
    const HVX_Vector f = MUL(rsqrt(ADD(MUL(sums(q, 32u), fl(1.0f / 8192.0f)), fl(o->eps_out))), fl(0.08838834764831845f)); q[0] = f; asm volatile("" ::: "memory"); const int32_t *inv = (const int32_t *)q;
    for (uint32_t h = 0; h < H; h++) { const HVX_Vector k = Q6_V_vsplat_R(inv[h]); d[h] = pack(MUL(MUL(p[2u * h], k), nm[2u * h]), MUL(MUL(p[2u * h + 1u], k), nm[2u * h + 1u])); }
}
/* The instruction has 16 bits for the way from row to row, too few here, but there are as many rows as threads */
_Static_assert(SC3_PPL_HVX == 7u, "four rows of taps and three of history");
void sc3_ppdp_near(struct sc3_ppdp *o, uint32_t tid) {
    if (tid == SC3_PPL_HVX && o->norm) { l2f(o->dt, 128u, 128u, 1u); l2f(o->a, 128u, 128u, 1u); l2f(o->norm, 256u, 256u, o->H); } /* the eighth thread has no row: the small weights, which came vector by vector */
    if (tid >= SC3_PPL_HVX) return;
    const uint32_t C = SC3_PPDP_C(o->H, o->r); atomic_fetch_or_explicit(&o->near, 1u << tid, memory_order_relaxed);
    if (tid < 4u) l2f(o->taps + (size_t)tid * C, 128u, 128u, C / 32u); else l2f((o->hist ? o->hist : o->ring) + (size_t)(tid - 4u) * C, 128u, 128u, C / 64u);
}
int sc3_ppdp_poll(struct sc3_ppdp *o, uint32_t tid) {
    if (tid >= SC3_PPL_HVX) return 2;
    if ((o->what == SC3_PPDP_CONV || o->what == SC3_PPDP_ALONG) && !(atomic_load_explicit(&o->near, memory_order_relaxed) >> tid & 1u)) sc3_ppdp_near(o, tid);
    const uint32_t k = atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed);
    if (o->what == SC3_PPDP_CONV) { if (k >= o->H * (1u + 2u * o->r)) return 2; dp_conv(o, k); return 1; }
    if (o->what == SC3_PPDP_ALONG) { if (k > o->H * (1u + 2u * o->r)) return 2; if (k) dp_conv(o, k - 1u); else dp_coef(o, 0u); return 1; }
    if (o->what == SC3_PPDP_COEF) { if (k >= (o->M * o->r + 31u) / 32u) return 2; dp_coef(o, k); return 1; }
    if (k >= o->M) return 2; dp_finish(o, k, tid); return 1;
}
