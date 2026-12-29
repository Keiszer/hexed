/* The mix for a few tokens, up to SC3_PP_SMALL_M (SC3_PP_SMALL, SC3_FEW_MIX2), part of sc3_pp_hc.c: the same bytes as sc3_pp_hc_int.inc, sooner.
 *
 * There turning both matrices into bytes is nearly all of the work, for any number of tokens, and all threads meet before the first token begins. Here
 * - what the turning needs from a whole output (its largest scale, and the sums of its weights for the matrix unit) is worked out once a site and kept (SC3_PPH_KEEP_B bytes, sc3_pph_keep),
 *   with gamma ready for use. So a weight is loaded once, multiplied and stored, nothing comes through the cache, and any piece of a matrix can be turned as soon as it is there;
 * - there is one phase without a meeting point. Every thread loads its units by DMA into two buffers of its own. The first matrix goes first, four columns of tiles for all 260 outputs at a
 *   time; the pairs of tokens are filled in beside it; then the first product, SiLU, and the second product and the sums over the streams follow the units of the second
 *   matrix as they come, whose order goes through the four streams in turns: four units are complete for two lines of every token's x.
 * So the transfers, 4.9 MB, set the time, as long as the vector threads keep up.
 * The map is that of sc3_pp_hc_int.inc; its second buffers of inputs hold the kept factors. Slots 0, 3, 6 and 9 take the pairs, the others the weights on their way. */
#define FEW_U1 64u /* units of the first matrix: 4 columns of 9 tiles */
#define FEW_U  128u /* and of the second: 4 strips */
#define FEW_E  16u /* steps of the sums: 2 lines, 4 units of the second matrix */
#ifndef SC3_PPH_CTL
#ifndef SC3_PPH_LANDED
#define SC3_PPH_LANDED(r) (((volatile dma_descriptor_2d *)&(r)->desc[(r)->pop_idx])->done)
#endif
INL int few_there(dma_ring *r) { if (SC3_PPH_LANDED(r)) return 1; gg_dmpoll(); return 0; } /* a look must be followed by dmpoll while it is not: transfers can pause until then */
#define FEW_COLS (4u * 9u * DOWN_TILE)
#define FEW_STRIPS (4u * 8704u)
#define H1_INV (H1_ACT + H1_BUF) /* 9 + 256 vectors: 2^14 x the factor of a scale of 1 for every output */
/* the kept block: banks and scales of the second matrix with gamma behind them; the gates' table, banks and scales of the first; the factors; k0 */
#define KEEP_A 0u
#define KEEP_A_B (H1_LO - H1_BKU)
#define KEEP_B (KEEP_A + KEEP_A_B)
#define KEEP_B_B (H1_SD + 9u * 128u - H1_TAB)
#define KEEP_I (KEEP_B + KEEP_B_B)
#define KEEP_I_B (265u * 128u)
#define KEEP_K (KEEP_I + KEEP_I_B)
_Static_assert(KEEP_K + 128u == SC3_PPH_KEEP_B && H1_GAM + 0x8000u == H1_LO && FEW_COLS <= 0x10000u && H1_INV + KEEP_I_B <= H1_GATE, "kept factors of a mix");
INL uint8_t *few_buf(const struct sc3_pph *o, uint32_t tid, uint32_t b) { const uint32_t i = 2u * tid + b; return o->vtcm + H1_SLOT + (i < 8u ? i + i / 2u + 1u : i + 4u) * 0x10000u; }
INL HVX_Vector few_factor(HVX_Vector d, HVX_Vector inv) { const HVX_Vector f = Q6_Vw_equals_Vsf(MUL(d, inv)); return Q6_Vh_vshuffe_VhVh(f, f); } /* as ratio */
/* A tile's 8 vectors v times the factors f, rounded, to d: as rescale, but half of its shifts are byte shuffles, which any slot takes. Everything is loaded before anything is stored, and all
 * goes side by side: the compiler cannot tell that d does not lie in the weights, and then it finishes one vector after the other, in twice the time. */
#define EIGHT _Pragma("unroll") for (uint32_t j = 0; j < 8u; j++)
INL void few_tile(HVX_Vector *d, HVX_Vector *v, HVX_Vector f, HVX_Vector odd) { HVX_Vector o[8];
    EIGHT o[j] = Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_vand_VV(v[j], odd), f);
    EIGHT v[j] = Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_Vb_vshuffe_VbVb(v[j], Q6_V_vzero()), f);
    EIGHT d[j] = Q6_Vb_vasr_VhVhR_rnd_sat(o[j], v[j], 7);
}
INL HVX_Vector *few_wd(const struct sc3_pph *o, uint32_t g, uint32_t k) { return (HVX_Vector *)(o->vtcm + H1_WD + (size_t)(g / 2u) * 0x80000u + (g & 1u) * 1024u + (size_t)k * 2048u); }
/* unit u of the first matrix at raw: columns 4 u to 4 u + 3 */
static __attribute__((noinline)) void few_down(const struct sc3_pph *o, uint32_t u, const uint8_t *raw) { SC3_V73_PAD(32)
    const HVX_Vector odd = Q6_Vh_vsplat_R(0xFF00), *inv = (const HVX_Vector *)(o->vtcm + H1_INV), *restrict a = (const HVX_Vector *)raw;
    for (uint32_t k = 4u * u; k < 4u * u + 4u; k++) { HVX_Vector f = few_factor(a[8], inv[0]), v[8]; /* the next tile's factors beside this tile */
        for (uint32_t g = 0; g < 8u; g++, a += 9) { HVX_Vector *d = few_wd(o, g, k); const HVX_Vector n = few_factor(a[17], inv[g + 1u]);
            EIGHT v[j] = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(a[j]));
            few_tile(d, v, f, odd); f = n; }
        HVX_Vector *d = few_wd(o, 8u, k); EIGHT v[j] = two_digits(Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(a[j])), f); EIGHT d[j] = v[j]; a += 9; }
}
INL void few_scales(HVX_Vector h, HVX_Vector d[2]) { const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(h); const HVX_VectorPred half = Q6_Q_vsetq_R(64); /* a vector of up_strip's scales: those of two tiles */
    d[0] = Q6_V_vmux_QVV(half, Q6_V_lo_W(p), Q6_V_vror_VR(Q6_V_hi_W(p), 64)); d[1] = Q6_V_vmux_QVV(half, Q6_V_vror_VR(Q6_V_lo_W(p), 64), Q6_V_hi_W(p)); }
/* strips i to i + 3 of the second matrix at raw */
static __attribute__((noinline)) void few_strips(const struct sc3_pph *o, uint32_t i, const uint8_t *raw) {
    const HVX_Vector odd = Q6_Vh_vsplat_R(0xFF00), *inv = (const HVX_Vector *)(o->vtcm + H1_INV) + 9u;
    for (uint32_t e = i + 4u; i < e; i++, raw += 8704u) { const HVX_Vector *restrict a = (const HVX_Vector *)raw, *hs = a + 64, n = inv[i]; HVX_Vector *d = (HVX_Vector *)(o->vtcm + H1_WU + (size_t)(i / 2u) * 0x4000u + (i & 1u) * 1024u);
        for (uint32_t t = 0; t < 4u; t++) { HVX_Vector s[2]; few_scales(hs[t], s);
            #pragma unroll
            for (uint32_t k = 0; k < 2u; k++, d += 16, a += 8) { HVX_Vector v[8]; EIGHT v[j] = a[j % 4u * 2u + j / 4u]; few_tile(d, v, few_factor(s[k], n), odd); } } }
}
INL uint32_t few_strip(uint32_t u) { return 64u * (u % 4u) + 4u * (u / 4u); } /* the first strip of unit u of the second matrix */
INL const uint8_t *few_src(const struct sc3_pph *o, uint32_t u) { return u < FEW_U1 ? o->down + (size_t)u * FEW_COLS : o->up + (size_t)few_strip(u - FEW_U1) * 8704u; }
static int few_queue(const struct sc3_pph *o, dma_ring *r, uint32_t u, uint32_t tid, uint32_t b) {
    const uint32_t row = u < FEW_U1 ? FEW_COLS / 4u : FEW_STRIPS / 4u; return gg_push2d(r, (dma_addr_t)(uintptr_t)few_buf(o, tid, b), (dma_addr_t)(uintptr_t)few_src(o, u), row, row, row, 4u) ? 1 : -41; }
static void few_turn(const struct sc3_pph *o, uint32_t u, uint32_t tid, uint32_t b) { if (u < FEW_U1) few_down(o, u, few_buf(o, tid, b)); else few_strips(o, few_strip(u - FEW_U1), few_buf(o, tid, b)); }
static void few_carried(const struct sc3_pph *o, uint32_t u) { few_down(o, u, o->vtcm + SC3_PPH_CARRY_AT + (size_t)u * FEW_COLS); }
_Static_assert(SC3_PPH_CARRY_AT == H1_WU && SC3_PPH_CARRY_B == SC3_PPH_CARRY_U * FEW_COLS && SC3_PPH_CARRY_AT + SC3_PPH_CARRY_B <= H1_ACT && SC3_PPH_CARRY_U < FEW_U1, "units that are there already");
/* part p of the kept block: 0 the factors, 1 what the pairs and the first product need, 2 banks and scales of the second matrix */
static int few_kept(const struct sc3_pph *o, dma_ring *r, uint32_t p) {
    static const uint32_t part[4][3] = { { H1_INV, KEEP_I, KEEP_I_B }, { H1_GAM, KEEP_A + H1_GAM - H1_BKU, H1_LO - H1_GAM }, { H1_BKU, KEEP_A, H1_GAM - H1_BKU }, { H1_TAB, KEEP_B, KEEP_B_B } };
    for (uint32_t i = p; i < 4u; i += 2u) { const uint32_t *q = part[i], n = q[2] / 2u; /* part 1 is the second and the last of these */
        if (!gg_push2d(r, (dma_addr_t)(uintptr_t)(o->vtcm + q[0]), (dma_addr_t)(uintptr_t)(o->keep + q[1]), n, n, n, 2u)) return -41;
        if (p != 1u) return 1; }
    return 2;
}
static void few_up(const struct sc3_pph *o, uint32_t u) { const uint32_t s = few_strip(u); hmx_int(o->vtcm + H1_GATE + (size_t)s * TILE, lo1(o, 0u) + 10u * TILE, o->vtcm + H1_WU + (size_t)s * 0x2000u, o->vtcm + H1_BKU + s * 256u, 1u, 4u, 8u); }
/* lines 2 e and 2 e + 1 of x for all tokens: the arithmetic of emit_int */
static __attribute__((noinline)) void few_emit(const struct sc3_pph *o, uint32_t e) {
    const HVX_Vector *restrict su = (const HVX_Vector *)(o->vtcm + H1_SU), *restrict tab = (const HVX_Vector *)(o->vtcm + H1_TAB), t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), tab[2]), sgn = SGN16, ia = CV(turn_a[5]), ib = CV(turn_b[5]);
    for (uint32_t q = 0; 2u * q < o->M; q++) { const uint32_t two = 2u * q + 1u < o->M; const HVX_Vector *restrict t = act1(o, q), *restrict g = (const HVX_Vector *)(o->vtcm + H1_GATE) + q, kv = Q6_V_vsplat_R(o->kh[q]); const int k = o->kq[q]; const HVX_Vector dn = QF(fl(k >= 0 ? 1.0f / (float)(1 << k) : (float)(1 << -k)));
        HVX_Vector *restrict x0 = (HVX_Vector *)(o->x + (size_t)q * 4096u), *restrict x1 = two ? x0 + 32 : (HVX_Vector *)(o->vtcm + H1_NONE);
        for (uint32_t i = 2u * e; i < 2u * e + 2u; i++) { HVX_Vector a0, b0, a1, b1;
            #pragma unroll
            for (uint32_t s = 0; s < 4u; s++) { const uint32_t j = 64u * s + 2u * i; const HVX_Vector z[2] = { real(g[16u * j], both(su[j], kv)), real(g[16u * j + 16u], both(su[j + 1u], kv)) }; HVX_Vector h[2]; gate_two(h, z, tab, t2);
                const HVX_Vector u0 = Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(Q6_V_vrdelta_VV(Q6_V_vdelta_VV(t[16u * j], ia), ib), sgn)), u1 = Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(Q6_V_vrdelta_VV(Q6_V_vdelta_VV(t[16u * j + 16u], ia), ib), sgn));
                const HVX_VectorPair p = HMUL(u0, h[0]), u = HMUL(u1, h[1]);
                if (!s) { a0 = Q6_V_lo_W(p); b0 = Q6_V_hi_W(p); a1 = Q6_V_lo_W(u); b1 = Q6_V_hi_W(u); } else { a0 = QADD(a0, Q6_V_lo_W(p)); b0 = QADD(b0, Q6_V_hi_W(p)); a1 = QADD(a1, Q6_V_lo_W(u)); b1 = QADD(b1, Q6_V_hi_W(u)); } }
            const HVX_VectorPair x = Q6_W_vdeal_VVR(HF(QMUL(b1, dn), QMUL(a1, dn)), HF(QMUL(b0, dn), QMUL(a0, dn)), -2); x0[i] = Q6_V_lo_W(x); x1[i] = Q6_V_hi_W(x); } }
}
static int few_ok(const struct sc3_pph *o) { return o->groups == 9u && o->up_mode == 753u && !o->up_ord; }
/* the sums of w and of w^2 of an output strip's bytes, nk tiles from d on; then its bias bank and scales */
static void few_bank(const HVX_Vector *d, uint32_t nk, uint8_t *bank, HVX_Vector *scale, const float *sc) {
    HVX_Vector sum = Q6_V_vzero(), sq = sum; int32_t su[32] __attribute__((aligned(128))); for (uint32_t k = 0; k < nk; k++, d += 16) for (uint32_t j = 0; j < 8u; j++) { const HVX_Vector v = d[j]; SUMS(v); }
    *(HVX_Vector *)su = sum; int_bank_fit(bank, scale, su, sq, sc); }
/* Once a site, one thread, before its first mix for a few tokens: the kept block at dst (128-aligned), of which the caller then drops the cached lines. About 1 ms. It turns both matrices with the
 * loops above and takes the sums from their bytes, so the two always fit. VTCM is overwritten. */
__attribute__((aligned(4096))) /* fixed place for its loops: sim-test/loops.py */
int sc3_pph_keep(struct sc3_pph *o, uint8_t *dst) {
    if (!layout_ok(o) || !ints_ok(o) || !few_ok(o) || o->vtcm_size < SC3_PPH_VTCM || (((uintptr_t)dst | (uintptr_t)o->down | (uintptr_t)o->up | (uintptr_t)o->gamma | (uintptr_t)o->vtcm) & 127u)) return -77;
    HVX_Vector *inv = (HVX_Vector *)(o->vtcm + H1_INV); float *sc = (float *)(o->vtcm + H1_SLOT); /* scales as floats: used only here */
    for (uint32_t g = 0; g < 9u; g++) { const uint8_t *w = o->down + (size_t)g * DOWN_TILE; HVX_Vector top = Q6_V_vzero(); l2f(w + 1024u, 128u, 9u * DOWN_TILE, 255u);
        for (uint32_t k = 0; k < 256u; k++) top = Q6_Vsf_vfmax_VsfVsf(top, Q6_Vsf_vabs_Vsf(((const HVX_Vector *)(w + (size_t)k * 9u * DOWN_TILE))[8])); inv[g] = one_scale(top, sc + g * 32u); }
    for (uint32_t i = 0; i < 256u; i++) { const HVX_Vector *hs = (const HVX_Vector *)(o->up + (size_t)i * 8704u + 8192u); HVX_Vector top = Q6_V_vzero(); for (uint32_t t = 0; t < 4u; t++) { HVX_Vector s[2]; few_scales(hs[t], s); top = Q6_Vsf_vfmax_VsfVsf(top, Q6_Vsf_vfmax_VsfVsf(Q6_Vsf_vabs_Vsf(s[0]), Q6_Vsf_vabs_Vsf(s[1]))); } inv[9u + i] = one_scale(top, sc + (9u + i) * 32u); }
    for (uint32_t u = 0; u < FEW_U; u++) { if (u + 1u < FEW_U) l2f(few_src(o, u + 1u), 512u, 512u, 81u); if (u < FEW_U1) few_down(o, u, few_src(o, u)); else few_strips(o, few_strip(u - FEW_U1), few_src(o, u)); }
    for (uint32_t i = 0; i < 4u; i++) sc[8u * 32u + 4u + i] = sc[8u * 32u + i] / 128.0f; /* as in down_bytes */
    for (uint32_t g = 0; g < 9u; g++) few_bank(few_wd(o, g, 0u), 256u, o->vtcm + H1_BKD + g * 256u, (HVX_Vector *)(o->vtcm + H1_SD) + g, sc + g * 32u);
    for (uint32_t i = 0; i < 256u; i++) few_bank((const HVX_Vector *)(o->vtcm + H1_WU + (size_t)(i / 2u) * 0x4000u + (i & 1u) * 1024u), 8u, o->vtcm + H1_BKU + i * 256u, (HVX_Vector *)(o->vtcm + H1_SU) + i, sc + (9u + i) * 32u);
    gamma_unit(o); HVX_Vector *d = (HVX_Vector *)dst; const uint32_t from[3][2] = { { H1_BKU, KEEP_A_B }, { H1_TAB, KEEP_B_B }, { H1_INV, KEEP_I_B } };
    for (uint32_t p = 0; p < 3u; p++) for (uint32_t i = 0; i < from[p][1] / 128u; i++) *d++ = ((const HVX_Vector *)(o->vtcm + from[p][0]))[i];
    *d = Q6_V_vsplat_R(o->k0); return 0;
}
static int few_k0(const struct sc3_pph *o) { return *(const int32_t *)(o->keep + KEEP_K); }
#endif
/* ---- order ---- */
static inline uint32_t few_due(const struct sc3_pph *o, uint32_t tid) { return o->late ? (o->carried + SC3_PPH_HVX - 1u - tid) / SC3_PPH_HVX : 0u; } /* late units in this thread's ring */
/* so many of the units that the step before asked for are there, counted from the first */
static uint32_t few_lying(struct sc3_pph *o) { uint32_t n = o->carried; if (o->late) for (uint32_t t = 0; t < SC3_PPH_HVX; t++) n = le(n, get(&o->land[t].v) * SC3_PPH_HVX + t); return n; }
static int few_step(struct sc3_pph *o, dma_ring *r, uint32_t tid) {
    __typeof__(&o->ft[0]) f = &o->ft[tid]; uint32_t *pushed = &o->th[tid].pushed, k, lim; const uint32_t np = (o->M + 1u) / 2u, due = few_due(o, tid); int rc;
    if (!f->begun) { f->begun = 1u; *pushed = due; f->job = claim(&o->jobs, 3u + np); /* first what others wait for, one thing for each thread, by whoever comes first: the kept factors, then the pairs. A pair takes the buffers of thread q */
        if (f->job < 3u) { if ((rc = few_kept(o, r, f->job)) < 0) return rc; *pushed += (uint32_t)rc; f->kept = *pushed; }
        else if (f->job < 3u + np) { SC3_PPH_PART(o, tid, SC3_PPH_D_QUEUE, rc = load1(o, r, f->job - 3u, f->job - 3u, 0u)); if (rc < 0) return rc; *pushed += (uint32_t)rc; f->fill = *pushed; } }
    if (f->landed < due) { while (o->th[tid].popped < due && few_there(r)) if ((rc = pop_to(o, r, tid, o->th[tid].popped + 1u))) return rc;
        const uint32_t n = le(o->th[tid].popped, due); if (n != f->landed) { f->landed = n; set(&o->land[tid].v, n); } }
    while (f->held < 2u && !o->th[tid].end) { const uint32_t u = claim(&o->next, FEW_U), b = (f->cur + f->held) % 2u; if (u == FEW_U) { o->th[tid].end = 1u; break; }
        SC3_PPH_PART(o, tid, SC3_PPH_D_QUEUE, rc = few_queue(o, r, u, tid, b)); if (rc < 0) return rc; *pushed += (uint32_t)rc; f->in[b] = *pushed; f->unit[b] = u; f->held++; }
    if (f->kept) { SC3_PPH_PART(o, tid, SC3_PPH_D_LOAD, rc = pop_to(o, r, tid, f->kept)); if (rc) return rc; f->kept = 0u; RELEASE(&o->there); atomic_fetch_or_explicit(&o->there, 1u << f->job, memory_order_release); return 1; }
    const uint32_t there = get(&o->there);
    if (f->fill && (there & 2u)) { SC3_PPH_PART(o, tid, SC3_PPH_D_LOAD, rc = pop_to(o, r, tid, f->fill)); if (rc) return rc; f->fill = 0u; const uint32_t q = f->job - 3u;
        SC3_PPH_PART(o, tid, SC3_PPH_D_FILL, rc = fill_int(o, q, q, 0u)); if (rc < 0) return rc;
        SC3_PPH_PART(o, tid, SC3_PPH_D_STORE, rc = store1(o, r, q, q, 0u)); if (rc < 0) return rc; *pushed += (uint32_t)rc; RELEASE(&o->filled); atomic_fetch_add_explicit(&o->filled, 1u, memory_order_release); return 1; }
    if (get(&o->low) && claim(&o->nmid, 1u) == 0u) { SC3_PPH_PART(o, tid, SC3_PPH_D_LOAD + 1u, mid_int(o, 0u)); set(&o->fmid, 1u); return 1; }
    lim = get(&o->gates) / 4u; if ((k = claim(&o->nemit, lim)) < lim) { SC3_PPH_PART(o, tid, SC3_PPH_D_EMIT, few_emit(o, k)); return 1; }
    if ((there & 1u) && atomic_load_explicit(&o->nturn, memory_order_relaxed) < o->carried && (lim = few_lying(o), k = claim(&o->nturn, lim)) < lim) { SC3_PPH_PART(o, tid, SC3_PPH_D_FREE, few_carried(o, k)); RELEASE(&o->cols); atomic_fetch_add_explicit(&o->cols, 1u, memory_order_release); atomic_fetch_add_explicit(&o->turned, 1u, memory_order_release); return 1; }
    if (f->held && (there & 1u)) { const uint32_t b = f->cur, u = f->unit[b];
        if (u >= FEW_U1 && get(&o->turned) != o->carried) return 0; /* the second matrix goes where they lie. Whoever has the last of them never waits here */
        SC3_PPH_PART(o, tid, SC3_PPH_D_LOAD, rc = pop_to(o, r, tid, f->in[b])); if (rc) return rc;
        SC3_PPH_PART(o, tid, SC3_PPH_D_FREE, few_turn(o, u, tid, b)); if (u < FEW_U1) { RELEASE(&o->cols); atomic_fetch_add_explicit(&o->cols, 1u, memory_order_release); } else set(&o->strips[u - FEW_U1], 1u);
        f->cur = b ^ 1u; f->held--; return 1; }
    if (f->held || f->fill || atomic_load_explicit(&o->nemit, memory_order_relaxed) < FEW_E) return 0;
    SC3_PPH_PART(o, tid, SC3_PPH_D_LAST, rc = pop_to(o, r, tid, *pushed)); return rc ? rc : 2;
}
/* the matrix unit: the first product when everything for it is there, then the second along the units of its matrix, in their order */
__attribute__((aligned(128))) /* its long loops then end in good places anywhere: sim-test/loop-starts.py */
static int few_unit(struct sc3_pph *o) {
    uint32_t g = get(&o->gates); if (g == FEW_U - FEW_U1) return 2;
    const uint32_t there = get(&o->there);
    if (!get(&o->low)) { if (!(there & 2u) || get(&o->cols) != FEW_U1 || get(&o->filled) != (o->M + 1u) / 2u) return 0; down1(o, 0u); SYNC(); set(&o->low, 1u); return 1; }
    if (!(there & 4u) || !get(&o->fmid) || !get(&o->strips[g])) return 0;
    do { few_up(o, g); SYNC(); set(&o->gates, ++g); } while (g % 4u && get(&o->strips[g])); return 1;
}
