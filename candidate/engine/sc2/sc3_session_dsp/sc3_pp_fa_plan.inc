/* plan_blocks with bit sets of pools instead of a look at every list entry; part of sc3_pp_fa.c. The plans are the same, byte for byte.
 * A token's list becomes a set in VTCM (scatter); what is new, and how many pools the block uses, come from whole vectors; which slots a token sees is gathered
 * from its set, 64 slots at a time. For up to PB_POOLS pools; the table of a segment (SC3_PPL_TAB_B) holds 33 sets. */
#define PB_POOLS 65280u
struct pb { uint8_t *vt; uint32_t W; uint16_t *off, *sh; }; /* bytes a set, whose last vector is always 0; by slot: where its pool's bit is */
INL HVX_Vector *pb_set(const struct pb *b, uint32_t i) { return (HVX_Vector *)(b->vt + (size_t)i * b->W); }
/* set i: the pools of a list of 512, or all below np (at most 512); and pool np itself if open */
static void pb_fill(const struct pb *b, uint32_t i, const uint32_t *l, uint32_t np, int open) {
    HVX_Vector *s = pb_set(b, i); const uint32_t nv = b->W / 128u; const HVX_Vector z = Q6_V_vzero(), one = Q6_Vh_vsplat_R(1); for (uint32_t k = 0; k < nv; k++) s[k] = z;
    if (l) { const HVX_Vector *v = (const HVX_Vector *)l;
        for (uint32_t j = 0; j < 16u; j += 2u) { const HVX_Vector h = Q6_Vh_vpacke_VwVw(v[j + 1u], v[j]); Q6_vscatteracc_RMVhV((int32_t)(uintptr_t)s, (int)b->W - 1, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(h, 3), Q6_Vh_vsplat_R(0x1FFE)), Q6_Vh_vasl_VhVh(one, Q6_V_vand_VV(h, Q6_Vh_vsplat_R(15)))); } }
    else { uint32_t w[32] __attribute__((aligned(128))); memset(w, 0, sizeof w); for (uint32_t k = 0; k < np / 32u; k++) w[k] = ~0u; if (np % 32u) w[np / 32u] = (1u << np % 32u) - 1u; s[0] = *(const HVX_Vector *)w; }
    if (open) Q6_vscatteracc_RMVhV((int32_t)(uintptr_t)s, (int)b->W - 1, Q6_Vh_vsplat_R((int)(np >> 3 & 0x1FFEu)), Q6_V_vand_QR(Q6_Q_vsetq_R(2), (int)(0x10001u << np % 16u)));
    asm volatile("vmem(%0+#0):scatter_release\n" :: "r"(s) : "memory"); (void)*(volatile HVX_Vector *)s; /* the sets are complete for what follows */
}
/* the slots below n (a multiple of 8) whose pools are in set i, four equal bits each */
static void pb_slots(const struct pb *b, uint32_t i, uint32_t n, uint32_t *d) {
    HVX_Vector *g = (HVX_Vector *)(b->vt + 33u * b->W), y[2]; const HVX_Vector *off = (const HVX_Vector *)b->off, *sh = (const HVX_Vector *)b->sh, one = Q6_Vh_vsplat_R(1), z = Q6_V_vzero(), nib = Q6_Vh_vsplat_R(0xF00F);
    const uint32_t nv = (n + 63u) / 64u; for (uint32_t k = 0; k < nv; k++) Q6_vgather_ARMVh(g + k, (int32_t)(uintptr_t)pb_set(b, i), (int)b->W - 1, off[k]);
    HVX_Vector out[SC3_PPA_SLOTS_I / 256u]; for (uint32_t k = 0; k < nv; k += 4u) {
        for (uint32_t q = 0; q < 2u; q++) { HVX_Vector a[2]; for (uint32_t e = 0; e < 2u; e++) { const uint32_t j = k + 2u * q + e; a[e] = j < nv ? Q6_Vh_vsub_VhVh(z, Q6_V_vand_VV(Q6_Vh_vlsr_VhVh(g[j], sh[j]), one)) : z; }
            const HVX_Vector t = Q6_V_vand_VV(Q6_Vb_vpacke_VhVh(a[1], a[0]), nib); y[q] = Q6_V_vor_VV(t, Q6_Vuh_vlsr_VuhR(t, 8)); }
        out[k / 4u] = Q6_Vb_vpacke_VhVh(y[1], y[0]); }
    memcpy(d, out, n / 2u);
}
/* the words of a vector that are not 0 */
INL uint32_t pb_words(HVX_Vector v) { static const uint32_t bit[32] __attribute__((aligned(128))) = { 1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u, 1u << 16, 1u << 17, 1u << 18, 1u << 19, 1u << 20, 1u << 21, 1u << 22, 1u << 23, 1u << 24, 1u << 25, 1u << 26, 1u << 27, 1u << 28, 1u << 29, 1u << 30, 1u << 31 };
    HVX_Vector m = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v, Q6_V_vzero()), Q6_V_vzero(), *(const HVX_Vector *)bit); for (int r = 64; r >= 4; r >>= 1) m = Q6_V_vor_VV(m, Q6_V_vror_VR(m, r)); return (uint32_t)Q6_R_vextract_VR(m, 0); }
static __attribute__((noinline)) void plan_sets(const struct sc3_ppa *o, uint32_t k, uint8_t *tab, uint32_t np1) {
    const uint32_t a = k * plan_seg(o), e = le(o->M, a + plan_seg(o)), nv = np1 / 1024u + 2u; struct pb b = { .vt = o->vtcm + (size_t)k * SC3_PPL_TAB_B, .W = nv * 128u }; uint32_t filled = 0; const uint32_t S = plan_slots(o), after = (33u * b.W + SC3_PPA_SLOTS_I * 2u + 4095u) & ~4095u, npa = (o->pos + a + 1u) / 4u; uint16_t open[SC3_PPA_OPEN]; /* open: the slots of the pools that are open for one of the segment's tokens, from npa on */
    HVX_Vector *in = (HVX_Vector *)tab, *uni = in + nv; b.off = (uint16_t *)(uni + nv); b.sh = b.off + SC3_PPA_SLOTS_I; uint32_t *pool = (uint32_t *)(b.sh + SC3_PPA_SLOTS_I), *inw = (uint32_t *)in; /* in: pools in slots; uni: used by the block */
    memset(in, 0, (size_t)nv * 128u); memset(pool, 0xFF, SC3_PPA_SLOTS_I * 4u); for (uint32_t s = 0; s < SC3_PPA_SLOTS_I; s++) { b.off[s] = (uint16_t)(b.W - 128u); b.sh[s] = 0u; }
    struct order r; order_open(&r, b.vt + after, e - a, npa <= SC3_PPA_ALL || (e - a) / 4u + 2u > SC3_PPA_OPEN || after + ORDER_B(e - a) > SC3_PPL_TAB_B);
    if (!r.text) for (uint32_t i = a; i < e; i++) { EACH(i); (void)m; (void)all; if (i + 1u < e) l2f(l + 512, 128u, 128u, 16u); pb_fill(&b, 0u, l, np, v % 4u != 0u); const HVX_Vector *s = pb_set(&b, 0u); HVX_Vector x = s[0]; for (uint32_t k = 1; k < nv; k++) x = Q6_V_vor_VV(x, s[k]); ((HVX_Vector *)r.row)[i - a] = x; }
    if (!r.text) order_turn(&r);
    uint32_t i0 = order_pick(&r);
    for (uint32_t t = a; t < e;) {
        struct plan *p = plan_at(o, t); uint32_t *news = plan_news(p), n = 0, nn = 0, top = 0, used[SC3_PPA_SLOTS_I / 8u] __attribute__((aligned(128))); for (uint32_t i = 0; i < nv; i++) uni[i] = Q6_V_vzero();
        for (; n < 32u && t + n < e; n++) { order_take(&r, i0, n); const uint32_t i1 = order_pick(&r); if (i1 < e - a) l2f(o->list + (size_t)(a + i1) * 512u, 128u, 128u, 16u); EACH(a + i0); (void)m; pb_fill(&b, n, all ? NULL : l, np, v % 4u != 0u); const HVX_Vector *s = pb_set(&b, n); HVX_Vector c = Q6_V_vzero();
            for (uint32_t i = 0; i < nv; i++) { const HVX_VectorPair w = Q6_Wuw_vunpack_Vuh(Q6_Vh_vpopcount_Vh(Q6_V_vor_VV(uni[i], s[i]))); c = Q6_Vw_vadd_VwVw(c, Q6_Vw_vadd_VwVw(Q6_V_lo_W(w), Q6_V_hi_W(w))); }
            for (int r = 64; r >= 4; r >>= 1) c = Q6_Vw_vadd_VwVw(c, Q6_V_vror_VR(c, r)); if ((uint32_t)Q6_R_vextract_VR(c, 0) > S) break; /* the first always fits */
            for (uint32_t i = 0; i < nv; i++) { const HVX_Vector x = s[i], y = Q6_V_vand_VV(x, Q6_V_vnot_V(in[i])); uint32_t f = pb_words(y); uni[i] = Q6_V_vor_VV(uni[i], x); if (!f) continue;
                uint32_t w[32] __attribute__((aligned(128))); *(HVX_Vector *)w = y; in[i] = Q6_V_vor_VV(in[i], x); for (; f; f &= f - 1u) { const uint32_t j = (uint32_t)__builtin_ctz(f); for (uint32_t g = w[j]; g; g &= g - 1u) news[nn++] = i * 1024u + j * 32u + (uint32_t)__builtin_ctz(g); } }
            p->tok[n] = (uint16_t)(a + i0); i0 = i1; }
        p->n = n; p->groups = 0;
        { HVX_Vector *s = pb_set(&b, 32u); for (uint32_t i = 0; i < nv; i++) s[i] = uni[i]; } pb_slots(&b, 32u, SC3_PPA_SLOTS_I, used);
        for (uint32_t j = 0, s = 0; j < nn; j++, s++) { while (used[s / 8u] >> (s % 8u * 4u) & 1u) s++;
            const uint32_t q = news[j], old = pool[s]; if (old != ~0u) inw[old / 32u] &= ~(1u << old % 32u);
            pool[s] = q; if (q >= npa && q - npa < SC3_PPA_OPEN) open[q - npa] = (uint16_t)s; b.off[s] = (uint16_t)(q >> 4 << 1); b.sh[s] = (uint16_t)(q % 16u); news[j] = s << 18 | q; used[s / 8u] |= 15u << (s % 8u * 4u); }
        for (uint32_t w = SC3_PPA_SLOTS_I / 8u; w--;) if (used[w]) { top = w * 8u + (35u - (uint32_t)__builtin_clz(used[w])) / 4u; break; }
        p->words = (top + 7u) / 8u; if (top > filled) { for (uint32_t s = top; s < p->words * 8u; s++) news[nn++] = PLAN_ZERO | s << 18; filled = p->words * 8u; }
        for (uint32_t j = 0; j < nn; j++) if (!j || PLAN_SLOT(news[j]) / 8u != PLAN_SLOT(news[j - 1u]) / 8u) p->group[p->groups++] = (uint16_t)j;
        p->group[p->groups] = (uint16_t)nn; p->news = nn; p->bits = PLAN_HEAD + ((nn * 4u + 127u) & ~127u);
        for (uint32_t i = 0; i < n; i++) { EACH(p->tok[i]); (void)l; (void)m; uint32_t *d = plan_bits(p, i); pb_slots(&b, i, p->words * 8u, d);
            if (v % 4u) { const uint32_t c = open[np - npa]; d[c / 8u] = (d[c / 8u] & ~(15u << (c % 8u * 4u))) | ((1u << (v % 4u)) - 1u) << (c % 8u * 4u); } }
        t += n;
    }
}
