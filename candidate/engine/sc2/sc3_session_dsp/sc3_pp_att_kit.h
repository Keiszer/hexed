/* What attention (sc3_pp_att.c) and the choice of its rows (sc3_pp_rows.c) both do. No include guard: each part comes in where SC3_KIT_* asks for it, so that the order of the functions stays what it was */
#ifdef SC3_KIT_DOT
#undef SC3_KIT_DOT
/* x . w */
static __attribute__((noinline)) float dot(const __fp16 *x, const float *w, uint32_t W) {
    const HVX_Vector *a = (const HVX_Vector *)x, *b = (const HVX_Vector *)w; HVX_Vector s = Q6_V_vzero(), t = s;
    for (uint32_t i = 0; i < W / 64u; i++) { const HVX_VectorPair p = wide(a[i]); s = ADD(s, MUL(Q6_V_lo_W(p), b[2u * i])); t = ADD(t, MUL(Q6_V_hi_W(p), b[2u * i + 1u])); }
    return vsum(ADD(s, t));
}
#endif
#ifdef SC3_KIT_KEYS
#undef SC3_KIT_KEYS
/* and keys: pairs of values, one in every line of the tiles */
static __attribute__((noinline)) void store_keys(uint16_t *restrict kt, const uint16_t *restrict k, uint32_t c, uint32_t n) {
    uint32_t *a = (uint32_t *)kt + c; const uint32_t *p = (const uint32_t *)k; for (uint32_t t = 0; t < n; t++) for (uint32_t j = 0; j < 16u; j++) a[t * 512u + j * 32u] = p[t * 16u + j];
}
#endif
#ifdef SC3_KIT_SCORES
#undef SC3_KIT_SCORES
/* two values of a query a step against 32 positions; n: tiles a block */
static __attribute__((noinline)) void one_scores(HVX_Vector *restrict s, const HVX_Vector *restrict k, const uint32_t *restrict q, uint32_t nb, uint32_t n) { SC3_LOOP_SHIFT
    uint32_t b = 0; for (; b + 2u <= nb; b += 2u) { HVX_Vector x = Q6_V_vzero(), y = x, z = x, w = x; const HVX_Vector *t = k + (size_t)b * n * 16u, *u = t + n * 16u; /* two blocks at a time: a sum waits for its last addition */
        for (uint32_t j = 0; j < 16u * n; j += 2u) { const HVX_Vector q0 = Q6_V_vsplat_R(q[j]), q1 = Q6_V_vsplat_R(q[j + 1u]); x = Q6_Vsf_vdmpyacc_VsfVhfVhf(x, t[j], q0); z = Q6_Vsf_vdmpyacc_VsfVhfVhf(z, u[j], q0); y = Q6_Vsf_vdmpyacc_VsfVhfVhf(y, t[j + 1u], q1); w = Q6_Vsf_vdmpyacc_VsfVhfVhf(w, u[j + 1u], q1); }
        s[b] = ADD(x, y); s[b + 1u] = ADD(z, w); }
    for (; b < nb; b++) { HVX_Vector x = Q6_V_vzero(), y = x; const HVX_Vector *t = k + (size_t)b * n * 16u;
        for (uint32_t j = 0; j < 16u * n; j += 2u) { x = Q6_Vsf_vdmpyacc_VsfVhfVhf(x, t[j], Q6_V_vsplat_R(q[j])); y = Q6_Vsf_vdmpyacc_VsfVhfVhf(y, t[j + 1u], Q6_V_vsplat_R(q[j + 1u])); }
        s[b] = ADD(x, y); }
}
#endif
