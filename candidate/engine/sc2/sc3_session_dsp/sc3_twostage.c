/* See sc3_twostage.h. */
#include <math.h>
#include <string.h>
#include "sc3_pp_hvx.h"
#include "sc3_twostage.h"
#define V(p) (*(HVX_Vector *)(p))
#ifndef SC3_TS_TICKS
#include <HAP_perf.h>
#define SC3_TS_TICKS() ((uint32_t)HAP_perf_get_qtimer_count())
#endif
#ifndef SC3_TS_STALL
#define SC3_TS_STALL 96000000u /* 5 s */
#endif
#ifndef SC3_TS_PAUSE
#define SC3_TS_PAUSE() asm volatile("pause(#32)")
#endif
#ifndef SC3_YIELD
#define SC3_YIELD() ((void)0)
#endif
#ifndef SC3_TS_POP /* the next transfer has landed: 1. The timer slows transfers down, so it is read seldom */
static int landed(dma_ring *r) {
    if (r->push_idx == r->pop_idx) return 0;
    volatile dma_descriptor_2d *d = &r->desc[r->pop_idx]; uint32_t n = 0, t0 = 0;
    while (!d->done) { gg_dmpoll(); SC3_YIELD(); if (++n % 1024u == 0u) { const uint32_t t = SC3_TS_TICKS(); if (n == 1024u) t0 = t; else if (t - t0 > SC3_TS_STALL) return -1; } }
    r->pop_idx = (r->pop_idx + 1) & r->idx_mask; return 1;
}
#define SC3_TS_POP landed
#endif
#define FLT(v) Q6_Vsf_equals_Vw(v)
int sc3_ts_file_ok(const struct sc3_ts_file *f, uint64_t bytes) {
    if (f->magic != SC3_TS_MAGIC || f->version != 1u || f->bytes != bytes || !f->K || f->K % 256u || f->K > SC3_TS_WIDE || !f->vocab || f->vocab % 32u || f->vocab / 32u > 65535u) return 0;
    if (!f->n8 || f->n8 % 32u || f->n4 % 32u || f->n2 % 32u || (uint64_t)f->n8 + f->n4 + f->n2 != f->cols || f->cols > SC3_TS_COLS || f->n8 > SC3_TS_EIGHT) return 0;
    if (f->p_strip != SC3_TS_P_STRIP(f->K) || f->a_strip != SC3_TS_A_STRIP(f->n8, f->n4, f->n2)) return 0;
    return f->p_off == 4096u && f->a_off % 128u == 0u && f->a_off >= f->p_off + (uint64_t)(f->cols / 32u) * f->p_strip && f->a_off <= bytes && bytes - f->a_off >= (uint64_t)(f->vocab / 32u) * f->a_strip;
}
static uint32_t steps_of(uint32_t n, uint32_t least) { n = (n + 16383u) & ~16383u; return n > least ? n : least; }
int sc3_ts_reset(struct sc3_ts *o) {
    const struct sc3_ts_file *f = o->f; o->bytes = f->K / 32u * sc3_qk_tile_bytes(o->head_mode);
    if (!o->M || o->M > SC3_TS_ROWS || !o->nt || o->nt > SC3_TS_NT || o->K < 32u || o->K > SC3_TS_K || o->K % 32u || o->K > f->vocab || o->top >= o->K || o->top > SC3_TS_TOP || !o->bytes || !o->at) return -77;
    /* places in VTCM: for a model as wide as QUASAR those of the constants; wider ones have larger buffers, and fewer of them if need be */
    o->act = steps_of(sc3_qk_act_bytes(o->head_mode, f->K), SC3_TS_ACT); o->step = steps_of(o->bytes > f->p_strip ? o->bytes : f->p_strip, SC3_TS_STEP); if (o->step < f->a_strip) o->step = steps_of(f->a_strip, SC3_TS_STEP);
    if (o->vtcm_size <= SC3_TS_ROWS * o->act) return -77;
    o->nbuf = (o->vtcm_size - SC3_TS_ROWS * o->act) / (SC3_TS_NT * o->step); if (o->nbuf > SC3_TS_NBUF) o->nbuf = SC3_TS_NBUF; if (o->nbuf < 2u) return -77;
    o->per = SC3_TS_BUF / f->a_strip; if (!o->per) o->per = 1u; /* 8,192 wide */ if (o->bytes % 64u) return -77;
    o->np = f->cols / 32u; o->na = (f->vocab / 32u + o->per - 1u) / o->per; o->nitem = 0u;
    atomic_store(&o->next, 0u); atomic_store(&o->met, 0u); atomic_store(&o->turn, 0u); atomic_store(&o->err, 0);
    for (uint32_t t = 0; t < o->nt; t++) for (uint32_t m = 0; m < o->M; m++) { struct sc3_ts_list *l = &o->list[t][m]; l->n = 0u; l->thr = l->out = -INFINITY; }
    memset(o->at, 0xFF, f->vocab / 32u * 2u); return 0;
}
static void fail(struct sc3_ts *o, int rc) { int none = 0; atomic_compare_exchange_strong(&o->err, &none, rc); }
/* the last one to come opens the next phase and sets the counter of pieces back */
static int meet(struct sc3_ts *o) {
    const uint32_t t = atomic_load_explicit(&o->turn, memory_order_relaxed);
    if (atomic_fetch_add_explicit(&o->met, 1u, memory_order_acq_rel) + 1u == o->nt) { atomic_store_explicit(&o->met, 0u, memory_order_relaxed); atomic_store_explicit(&o->next, 0u, memory_order_relaxed); atomic_store_explicit(&o->turn, t + 1u, memory_order_release); }
    else { uint32_t n = 0, t0 = SC3_TS_TICKS(); while (atomic_load_explicit(&o->turn, memory_order_acquire) == t) { SC3_TS_PAUSE(); SC3_YIELD(); /* SC3_TWINS: the other share of this thread may be the one that is missing */ if (++n % 1024u == 0u && SC3_TS_TICKS() - t0 > SC3_TS_STALL) { fail(o, -38); return -38; } } } /* the timer slows transfers down: seldom */
    return atomic_load_explicit(&o->err, memory_order_relaxed);
}
/* ---- rows of numbers as whole numbers ---- */
static float top_of(const float *x, uint32_t n) { HVX_Vector m = Q6_V_vzero(); const HVX_Vector mag = Q6_V_vsplat_R(0x7FFFFFFF); for (uint32_t i = 0; i < n; i += 32u) m = Q6_Vw_vmax_VwVw(m, Q6_V_vand_VV(V(x + i), mag)); for (int r = 64; r >= 4; r >>= 1) m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, r)); const int32_t i = Q6_R_vextract_VR(m, 0); float f; memcpy(&f, &i, 4); return f; }
/* x -> q = round(x / u), |q| <= lim, in the bytes of hi (signed) and lo (unsigned; NULL: q fits into hi); the sum of q */
static int64_t whole(const float *x, uint32_t n, float top, float lim, int32_t *hi, int32_t *lo, float *u) {
    const float f = top > 0 ? lim / top : 0.f; *u = top > 0 ? top / lim : 0.f; HVX_Vector s = Q6_V_vzero(); const HVX_Vector k = fl(f), half = fl(.5f), sign = Q6_V_vsplat_R(0x80000000);
    for (uint32_t i = 0; i < n; i += 128u) { HVX_Vector q[4]; /* n: a multiple of 32; places behind n become zero */
        for (uint32_t j = 0; j < 4u; j++) { if (i + 32u * j >= n) { q[j] = Q6_V_vzero(); continue; } const HVX_Vector y = MUL(V(x + i + 32u * j), k); q[j] = Q6_Vw_equals_Vsf(ADD(y, Q6_V_vor_VV(half, Q6_V_vand_VV(y, sign)))); s = Q6_Vw_vadd_VwVw(s, q[j]); }
        const HVX_Vector a = Q6_Vh_vpacke_VwVw(q[1], q[0]), b = Q6_Vh_vpacke_VwVw(q[3], q[2]); if (lo) { V(hi + i / 4u) = Q6_Vb_vpacko_VhVh(b, a); V(lo + i / 4u) = Q6_Vb_vpacke_VhVh(b, a); } else V(hi + i / 4u) = Q6_Vb_vpacke_VhVh(b, a); }
    for (int r = 64; r >= 4; r >>= 1) s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, r));
    return Q6_R_vextract_VR(s, 0);
}
#define UB(a, w, r) Q6_Vw_vrmpyacc_VwVubRb(a, w, r)
#define UU(a, w, r) Q6_Vuw_vrmpyacc_VuwVubRub(a, w, r)
/* n / 4 vectors of bytes times 16-bit inputs: the sum in floats, the offset of 128 taken out (off) */
INL HVX_Vector eight(const HVX_Vector *restrict w, uint32_t ng, const int32_t *restrict hi, const int32_t *restrict lo, float off) {
    HVX_Vector a = Q6_V_vzero(), b = a, c = a, d = a;
    for (uint32_t g = 0; g + 1u < ng; g += 2u) { const HVX_Vector v = w[g], z = w[g + 1u]; a = UB(a, v, hi[g]); b = UU(b, v, lo[g]); c = UB(c, z, hi[g + 1u]); d = UU(d, z, lo[g + 1u]); }
    return ADD(ADD(MUL(FLT(Q6_Vw_vadd_VwVw(a, c)), fl(256.f)), FLT(Q6_Vw_vadd_VwVw(b, d))), fl(-off));
}
static void strip_p(const uint8_t *p, const struct sc3_ts_row *r, uint32_t K, HVX_Vector *y) { *y = MUL(MUL(eight((const HVX_Vector *)(p + 128u), K / 4u, r->p_hi, r->p_lo, r->po), V(p)), fl(r->pu)); }
/* One strip of A for R rows, 1 to 6: the weights are unpacked once. Two products a packet need two sums, so one or two rows have several each. A sum stays far below 2^31: 255 x 255 x 64 and 15 x 127 x 2,048 at most */
#define EACH(m, n) _Pragma("clang loop unroll(full)") for (uint32_t m = 0; m < (n); m++) /* else the sums stay in memory */
#define LO(d) ((int32_t)(uint32_t)(d))
#define HI(d) ((int32_t)(uint32_t)((d) >> 32))
INL void strip_r(const uint8_t *restrict p, const struct sc3_ts_row *const *r, const struct sc3_ts_file *f, HVX_Vector *y, const uint32_t R) {
    const uint32_t S = R == 1u ? 4u : R == 2u ? 2u : 1u, g8 = f->n8 / 8u, g4 = f->n4 / 16u, g2 = f->n2 / 16u; const HVX_Vector *restrict w = (const HVX_Vector *)(p + 384u); HVX_Vector a[6], b[6], s[6]; const uint64_t *z[6];
    const HVX_Vector m4 = Q6_Vb_vsplat_R(15), m2 = Q6_Vb_vsplat_R(3), k8 = V(p), k4 = V(p + 128u), k2 = V(p + 256u);
#define SUM(m) (S == 1u ? a[m] : S == 2u ? Q6_Vw_vadd_VwVw(a[m], a[(m) + 2u]) : Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(a[0], a[1]), Q6_Vw_vadd_VwVw(a[2], a[3])))
#define PUT(m, i, v, x) a[(m) + R * ((i) % S)] = UB(a[(m) + R * ((i) % S)], v, x)
#define FOUR() EACH(m, R) { const uint64_t c = z[m][0], d = z[m][1]; PUT(m, 0u, q0, LO(c)); PUT(m, 1u, q1, HI(c)); PUT(m, 2u, q2, LO(d)); PUT(m, 3u, q3, HI(d)); z[m] += 2; }
    EACH(m, 6u) a[m] = b[m] = Q6_V_vzero(); EACH(m, R) z[m] = (const uint64_t *)r[m]->h8; /* the low bytes lie behind the high ones */
    for (uint32_t g = 0; g < g8; g++) { const HVX_Vector v = w[2u * g], x = w[2u * g + 1u]; EACH(m, R) { const uint64_t c = z[m][0], d = z[m][SC3_TS_EIGHT / 8u]; a[m] = UB(a[m], v, LO(c)); b[m] = UU(b[m], v, LO(d)); a[m] = UB(a[m], x, HI(c)); b[m] = UU(b[m], x, HI(d)); z[m]++; } }
    EACH(m, R) s[m] = MUL(MUL(ADD(ADD(MUL(FLT(a[m]), fl(256.f)), FLT(b[m])), fl(-r[m]->o8)), k8), fl(r[m]->u8));
    w += 2u * g8; EACH(m, 6u) a[m] = Q6_V_vzero(); EACH(m, R) z[m] = (const uint64_t *)r[m]->w4;
    for (uint32_t g = 0; g < g4; g++) { const HVX_Vector v = w[2u * g], x = w[2u * g + 1u], q0 = Q6_V_vand_VV(v, m4), q1 = Q6_Vub_vlsr_VubR(v, 4), q2 = Q6_V_vand_VV(x, m4), q3 = Q6_Vub_vlsr_VubR(x, 4); FOUR() }
    if (g4) EACH(m, R) s[m] = ADD(s[m], MUL(MUL(ADD(FLT(SUM(m)), fl(-r[m]->o4)), k4), fl(r[m]->u4)));
    w += 2u * g4; EACH(m, 6u) a[m] = Q6_V_vzero(); EACH(m, R) z[m] = (const uint64_t *)r[m]->w2;
    for (uint32_t g = 0; g < g2; g++) { const HVX_Vector v = w[g], q0 = Q6_V_vand_VV(v, m2), q1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v, 2), m2), q2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v, 4), m2), q3 = Q6_Vub_vlsr_VubR(v, 6); FOUR() }
    if (g2) EACH(m, R) s[m] = ADD(s[m], MUL(MUL(ADD(FLT(SUM(m)), fl(-r[m]->o2)), k2), fl(r[m]->u2)));
    EACH(m, R) y[m] = s[m];
}
#define STRIP(R) __attribute__((noinline)) static void strip_##R(const uint8_t *p, const struct sc3_ts_row *const *r, const struct sc3_ts_file *f, HVX_Vector *y) { strip_r(p, r, f, y, R##u); }
STRIP(1) STRIP(2) STRIP(3) STRIP(4) STRIP(5) STRIP(6)
static void strip_a(const uint8_t *p, const struct sc3_ts_row *const *r, uint32_t M, const struct sc3_ts_file *f, HVX_Vector *y) {
    if (M > 6u) { strip_4(p, r, f, y); r += 4; y += 4; M -= 4u; } /* 7 and 8 */
    switch (M) { case 1u: strip_1(p, r, f, y); break; case 2u: strip_2(p, r, f, y); break; case 3u: strip_3(p, r, f, y); break; case 4u: strip_4(p, r, f, y); break; case 5u: strip_5(p, r, f, y); break; default: strip_6(p, r, f, y); }
}
/* ---- the best ---- */
INL int over(float av, uint32_t ai, float bv, uint32_t bi) { return av > bv || (av == bv && ai < bi); }
static void best_first(float *v, uint32_t *id, uint32_t n, uint32_t k) { /* the k best to the front; of equals the lower number */
    int lo = 0, hi = (int)n - 1; const int last = (int)k - 1;
    while (lo < hi) { const float pv = v[(lo + hi) / 2]; const uint32_t pi = id[(lo + hi) / 2]; int i = lo, j = hi;
        while (i <= j) { while (over(v[i], id[i], pv, pi)) i++; while (over(pv, pi, v[j], id[j])) j--; if (i <= j) { const float a = v[i]; const uint32_t b = id[i]; v[i] = v[j]; id[i++] = id[j]; v[j] = a; id[j--] = b; } }
        if (last <= j) hi = j; else if (last >= i) lo = i; else return; }
}
static void thin(struct sc3_ts_list *l, uint32_t k) { if (l->n <= k) return; best_first(l->v, l->id, l->n, k); for (uint32_t i = k; i < l->n; i++) if (l->v[i] > l->out) l->out = l->v[i]; float low = l->v[0]; for (uint32_t i = 1; i < k; i++) if (l->v[i] < low) low = l->v[i]; l->n = k; l->thr = low; }
#ifndef SC3_TS_SEEN /* the test counts the strips that were looked at */
#define SC3_TS_SEEN(first) ((void)0)
#endif
INL void look(struct sc3_ts_list *l, uint32_t k, HVX_Vector y, uint32_t first) { SC3_TS_SEEN(first); /* scores up to thr cannot be among the best any more: only the best of them counts, for the guard */
    const HVX_VectorPred q = Q6_Q_vcmp_gt_VsfVsf(y, fl(l->thr)); HVX_Vector any = Q6_V_vand_QR(q, 0x01010101); for (int r = 64; r >= 4; r >>= 1) any = Q6_V_vor_VV(any, Q6_V_vror_VR(any, r));
    if (!Q6_R_vextract_VR(any, 0)) return;
    float v[32] __attribute__((aligned(128))); V(v) = y; for (uint32_t i = 0; i < 32u; i++) if (v[i] > l->thr) { if (l->n == SC3_TS_CAP) { thin(l, k); if (!(v[i] > l->thr)) continue; } l->v[l->n] = v[i]; l->id[l->n++] = first + i; }
}
/* ---- pieces by DMA, every thread takes the next one: kind 0 P, 1 A, 2 the big matrix ---- */
INL uint8_t *act_of(struct sc3_ts *o, uint32_t m) { return o->vtcm + m * o->act; }
/* bytes a row of a transfer: narrow ones are slow, so the narrowest from 3,456 on that divides it (QUASAR's P: 3,456). A strip of the big matrix need not be whole vectors: Gemma 4 26B's 73,920 bytes are 577.5 */
static uint32_t row_of(uint32_t len) { for (uint32_t s = 128u; s >= 64u; s /= 2u) for (uint32_t w = 3456u; w < len && w < 65536u; w += s) if (len % w == 0u) return w; return len < 65536u ? len : len % 128u ? 64u : 128u; }
static void work(struct sc3_ts *o, uint32_t tid, uint32_t kind, uint32_t i, const uint8_t *p) {
    const struct sc3_ts_file *f = o->f; HVX_Vector y, z[SC3_TS_ROWS]; const struct sc3_ts_row *rows_[SC3_TS_ROWS];
    if (kind == 0u) { for (uint32_t m = 0; m < o->M; m++) { strip_p(p, &o->row[m], f->K, &y); V(o->row[m].y + 32u * i) = y; } return; }
    if (kind == 1u) { const uint32_t n = le(o->per, f->vocab / 32u - i * o->per);
        for (uint32_t m = 0; m < o->M; m++) rows_[m] = &o->row[m];
        for (uint32_t s = 0; s < n; s++, p += f->a_strip) { strip_a(p, rows_, o->M, f, z); for (uint32_t m = 0; m < o->M; m++) look(&o->list[tid][m], o->K, z[m], (i * o->per + s) * 32u); } return; }
    uint32_t rows = o->item[i].rows, t[2], n; const uint8_t *a[2]; HVX_Vector *out[2] = { z, z + 1 };
    while (rows) { for (n = 0; n < 2u && rows; n++) { t[n] = (uint32_t)Q6_R_ct0_R((int)rows); rows &= rows - 1u; a[n] = act_of(o, t[n]); }
        if (n == 2u && sc3_qk_two_ok(o->head_mode)) sc3_qk_strips2(o->head_mode, p, a, f->K, 1u, out); else for (uint32_t q = 0; q < n; q++) sc3_qk_strips(o->head_mode, p, a[q], f->K, 1u, out[q]);
        for (uint32_t q = 0; q < n; q++) V(o->out[t[q]].v[o->item[i].slot[t[q]]]) = z[q]; }
}
static int pieces(struct sc3_ts *o, dma_ring *r, uint32_t tid, uint32_t kind) {
    const uint32_t n = kind == 0u ? o->np : kind == 1u ? o->na : o->nitem; const uint32_t nb = o->nbuf, step = o->step; uint8_t *buf = o->vtcm + SC3_TS_ROWS * o->act + tid * nb * step; uint32_t got[SC3_TS_NBUF], in = 0, out = 0; int more = 1;
    const uint32_t row = kind == 0u ? row_of(o->f->p_strip) : kind == 1u && o->f->a_strip < 65536u /* a transfer's rows are shorter */ ? o->f->a_strip : row_of(kind == 1u ? o->f->a_strip : o->bytes);
    for (;;) {
        while (more && in - out < nb) { const uint32_t i = atomic_fetch_add_explicit(&o->next, 1u, memory_order_relaxed), b = in % nb; if (i >= n) { more = 0; break; }
            const uint32_t len = kind == 0u ? o->f->p_strip : kind == 1u ? le(o->per, o->f->vocab / 32u - i * o->per) * o->f->a_strip : o->bytes; const uint64_t from = kind == 0u ? o->w + o->f->p_off + (uint64_t)i * len : kind == 1u ? o->w + o->f->a_off + (uint64_t)i * o->per * o->f->a_strip : o->head + (uint64_t)o->item[i].strip * len;
            if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(buf + b * step), (dma_addr_t)from, row, row, row, len / row)) return -41;
            got[b] = i; in++; }
        if (in == out) return 0;
        if (SC3_TS_POP(r) <= 0) return -41;
        const uint32_t b = out++ % nb; work(o, tid, kind, got[b], buf + b * step);
        if (atomic_load_explicit(&o->err, memory_order_relaxed)) more = 0; /* what is on its way has to land */
    }
}
static int inputs(struct sc3_ts *o, uint32_t m) { /* row m: P x as whole numbers, and the staged input of the big matrix */
    struct sc3_ts_row *r = &o->row[m]; const struct sc3_ts_file *f = o->f; const float *y = r->y;
    const float t8 = top_of(y, f->n8), t4 = f->n4 ? top_of(y + f->n8, f->n4) : 0.f, t2 = f->n2 ? top_of(y + f->n8 + f->n4, f->n2) : 0.f; if (!(t8 < INFINITY && t4 < INFINITY && t2 < INFINITY)) return -55;
    r->o8 = 128.f * (float)whole(y, f->n8, t8, 32000.f, r->h8, r->l8, &r->u8); r->o4 = 8.f * (float)whole(y + f->n8, f->n4, t4, 127.f, r->w4, NULL, &r->u4); r->o2 = 1.5f * (float)whole(y + f->n8 + f->n4, f->n2, t2, 127.f, r->w2, NULL, &r->u2);
    return sc3_qk_act(o->head_mode, o->x[m], act_of(o, m), 0u, f->K / 256u);
}
static void choose(struct sc3_ts *o, uint32_t m) { /* the K best of all threads' lists */
    float *v = o->av[m]; uint32_t *id = o->ai[m], n = 0; float left = -INFINITY; struct sc3_ts_out *u = &o->out[m];
    for (uint32_t t = 0; t < o->nt; t++) { struct sc3_ts_list *l = &o->list[t][m]; thin(l, o->K); if (l->out > left) left = l->out; memcpy(v + n, l->v, l->n * 4u); memcpy(id + n, l->id, l->n * 4u); n += l->n; }
    u->n = u->certain = 0u; if (n < o->K) return; /* scores that are no numbers */
    best_first(v, id, n, o->K); for (uint32_t i = o->K; i < n; i++) if (v[i] > left) left = v[i];
    memcpy(o->cand[m], v, o->K * 4u); memcpy(o->cid[m], id, o->K * 4u); u->left = left; u->certain = 1u;
}
static void strips(struct sc3_ts *o) { uint32_t n = 0;
    for (uint32_t m = 0; m < o->M; m++) { struct sc3_ts_out *u = &o->out[m]; if (!u->certain) continue; for (uint32_t k = 0; k < o->K; k++) { const uint32_t s = o->cid[m][k] / 32u; if (o->at[s] == 0xFFFFu) { o->at[s] = (uint16_t)n; o->item[n].strip = (uint16_t)s; o->item[n++].rows = 0u; }
        const uint32_t i = o->at[s]; if (o->item[i].rows & 1u << m) continue; o->item[i].rows |= (uint16_t)(1u << m); o->item[i].slot[m] = (uint16_t)u->n; u->strip[u->n++] = (uint16_t)s; } }
    o->nitem = n;
}
static void judge(struct sc3_ts *o, uint32_t m) { /* is the best at place `top` certain? */
    struct sc3_ts_out *u = &o->out[m]; if (!u->certain) return; float b[20], e = 0; uint32_t n = 0, top = 0;
    for (uint32_t k = 0; k < o->K; k++) { const uint32_t s = o->cid[m][k] / 32u; const float x = u->v[o->item[o->at[s]].slot[m]][o->cid[m][k] % 32u], d = x - o->cand[m][k]; e += d * d; }
    for (uint32_t k = 0; k < u->n; k++) for (uint32_t i = 0; i < 32u; i++) { const float x = u->v[k][i]; if (!(x - x == 0.f)) { u->certain = 0u; return; } const uint32_t id = u->strip[k] * 32u + i; if (!n || x > b[0] || (x == b[0] && id < top)) top = id; if (n == 20u && x <= b[19]) continue; uint32_t j = n < 20u ? n++ : 19u; for (; j && b[j - 1u] < x; j--) b[j] = b[j - 1u]; b[j] = x; }
    u->err = sqrtf(e / (float)o->K); u->th = b[19]; u->best = b[0]; u->top = top; if (!(e < INFINITY) || (o->far > 0.f && !((o->span > 0.f ? u->best - o->span : u->th) - u->left > o->far * u->err))) u->certain = 0u;
    /* further down than the 20th: as many exact scores as that have to be so far above what was left out; no need to sort them */
    if (o->far > 0.f && o->top > 20u && !(o->span > 0.f) && u->certain) { const HVX_Vector lim = fl(u->left + o->far * u->err), one = Q6_V_vsplat_R(1); HVX_Vector c = Q6_V_vzero(); for (uint32_t k = 0; k < u->n; k++) c = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VsfVsf(V(u->v[k]), lim), c, one);
        for (int r = 64; r >= 4; r >>= 1) c = Q6_Vw_vadd_VwVw(c, Q6_V_vror_VR(c, r)); if ((uint32_t)Q6_R_vextract_VR(c, 0) < o->top) u->certain = 0u; }
}
int sc3_ts_run(struct sc3_ts *o, dma_ring *r, uint32_t tid) {
    int rc; uint32_t t = SC3_TS_TICKS(), n = 0; const uint32_t K = o->f->K;
#define NEXT() do { if (rc) fail(o, rc); rc = meet(o); const uint32_t z = SC3_TS_TICKS(); o->us[tid][n++] = z - t; t = z; if (rc) return rc; } while (0)
    rc = 0; for (uint32_t m = tid; m < o->M; m += o->nt) { struct sc3_ts_row *w = &o->row[m]; const float top = top_of(o->x[m], K); if (!(top < INFINITY)) { rc = -55; break; } w->po = 128.f * (float)whole(o->x[m], K, top, 32000.f, w->p_hi, w->p_lo, &w->pu); } NEXT();
    rc = pieces(o, r, tid, 0u); NEXT();
    rc = 0; for (uint32_t m = tid; m < o->M && !rc; m += o->nt) rc = inputs(o, m); NEXT();
    rc = pieces(o, r, tid, 1u); NEXT();
    rc = 0; for (uint32_t m = tid; m < o->M; m += o->nt) choose(o, m); if (rc) fail(o, rc); if ((rc = meet(o))) return rc; if (tid == 0u) strips(o); NEXT();
    rc = pieces(o, r, tid, 2u); if (rc) fail(o, rc); if ((rc = meet(o))) return rc; for (uint32_t m = tid; m < o->M; m += o->nt) judge(o, m); NEXT();
    return 0;
}
