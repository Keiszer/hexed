#ifndef SC3_LOOP_SHIFT /* with SC3_ALIGN128 every function begins on a 128-byte line; 32 bytes of nop then keep the ends of these functions' long loops off such lines (sim-test/loop-starts.py --128) */
#ifdef SC3_ALIGN128
#define SC3_LOOP_SHIFT __asm__ __volatile__(".rept 8\n{ nop }\n.endr");
#else
#define SC3_LOOP_SHIFT
#endif
#endif
/* The integer hyper-connection loops of sc3_qwen4_hc_opt.c for two tokens at once (SC3_TWO_TOK): each weight is
 * loaded and decoded once and multiplied by both tokens' inputs. Every token keeps its own sums, taken in the same
 * order as alone, so u, ss, part, gated and gate equal two one-token runs bit for bit. j[0] and j[1] are jobs of the
 * same site (down, up, gamma, groups, up8, eps) with their own buffers. A change to the one-token loops needs the
 * same change here; sim-test/hc-two compares them. */

int sc3_hc_opt_down2_worker(struct sc3_hc_job *const *j, dma_ring *r, uint8_t *vtcm, uint32_t tid) {
    const uint32_t G = j[0]->groups, chunk = CHUNK * G * SC3_HC_TILE;
    const uint8_t *src = j[0]->down + (uint64_t)tid * COLS * G * SC3_HC_TILE;
    for (uint32_t i = 0; i < COLS / CHUNK; i++)
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(vtcm + i * chunk), (dma_addr_t)(uintptr_t)(src + i * chunk), chunk)) return -41;

    struct q16 q[2];
    #pragma unroll
    for (int n = 0; n < 2; n++) {
        const HVX_Vector *res = (const HVX_Vector *)(j[n]->res + tid * 1024u), *gam = (const HVX_Vector *)(j[n]->gamma + tid * 1024u);
        HVX_Vector *u = (HVX_Vector *)(j[n]->u + tid * 1024u), sq = Q6_V_vzero();
        for (uint32_t i = 0; i < COLS; i++) { const HVX_Vector v = res[i]; u[i] = MUL(v, gam[i]); sq = ADD(sq, MUL(v, v)); }
        for (int s = 64; s >= 4; s >>= 1) sq = ADD(sq, Q6_V_vror_VR(sq, s));
        const int32_t b = Q6_R_vextract_VR(sq, 0); memcpy(&j[n]->ss[tid], &b, 4);
        quant16(u, COLS, &q[n]);
    }

    HVX_Vector acc[2][SC3_HC_MAXG];
    for (uint32_t g = 0; g < G; g++) acc[0][g] = acc[1][g] = Q6_V_vzero();
    const HVX_Vector flip = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector *w = (const HVX_Vector *)vtcm;
    for (uint32_t kt = 0; kt < COLS; kt++) {
        if (kt % CHUNK == 0u && gg_pop_timeout(r, 2000000ull) < 0) return -41;
        int32_t he[2][4], ho[2][4], le[2][4], lo[2][4];
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            const int64_t *h8 = (const int64_t *)(q[n].hi + 32u * kt), *l8 = (const int64_t *)(q[n].lo + 32u * kt);
            #pragma unroll
            for (int k = 0; k < 4; k++) { he[n][k] = Q6_R_vtrunehb_P(h8[k]); ho[n][k] = Q6_R_vtrunohb_P(h8[k]); le[n][k] = Q6_R_vtrunehb_P(l8[k]); lo[n][k] = Q6_R_vtrunohb_P(l8[k]); }
        }
        const HVX_Vector off0 = Q6_V_vsplat_R(q[0].sum[kt] << 7), sc0 = elem_splatf(q[0].scale[kt]);
        const HVX_Vector off1 = Q6_V_vsplat_R(q[1].sum[kt] << 7), sc1 = elem_splatf(q[1].scale[kt]);
        for (uint32_t g = 0; g < G; g++, w += 9) {
            HVX_Vector H0 = Q6_V_vzero(), L0 = Q6_V_vzero(), H1 = Q6_V_vzero(), L1 = Q6_V_vzero();
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                HVX_VectorPair p = Q6_W_vshuff_VVR(w[2 * k + 1], w[2 * k], -1);
                p = Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -1);
                const HVX_Vector e = Q6_V_vxor_VV(Q6_V_lo_W(p), flip), o = Q6_V_vxor_VV(Q6_V_hi_W(p), flip);
                DOT(H0, e, he[0][k]); DOT(H0, o, ho[0][k]); DOT(L0, e, le[0][k]); DOT(L0, o, lo[0][k]);
                DOT(H1, e, he[1][k]); DOT(H1, o, ho[1][k]); DOT(L1, e, le[1][k]); DOT(L1, o, lo[1][k]);
            }
            acc[0][g] = ADD(acc[0][g], MUL(MUL(total(H0, L0, off0), w[8]), sc0));
            acc[1][g] = ADD(acc[1][g], MUL(MUL(total(H1, L1, off1), w[8]), sc1));
        }
    }
    for (int n = 0; n < 2; n++) {
        HVX_Vector *part = (HVX_Vector *)(j[n]->part + tid * SC3_HC_MAXG * 32u);
        for (uint32_t g = 0; g < G; g++) part[g] = acc[n][g];
    }
    return 0;
}

int sc3_hc_opt_up2_worker(struct sc3_hc_job *const *j, dma_ring *r, uint8_t *vtcm, uint32_t tid) { SC3_LOOP_SHIFT
#ifdef SC3_QWEN4_QUASAR
    const uint32_t up8 = j[0]->up8;
#else
    const uint32_t up8 = 0;
#endif
    const uint32_t strip = up8 ? UP8_STRIP : UP_STRIP, chunk = CHUNK * strip;
    const uint8_t *src = j[0]->up + tid * UP_STRIPS * strip;
    for (uint32_t i = 0; i < UP_STRIPS / CHUNK; i++)
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(vtcm + i * chunk), (dma_addr_t)(uintptr_t)(src + i * chunk), chunk)) return -41;
    struct q16 q[2];
    int32_t s16[2][16]; /* as in the one-token loop, per token */
    HVX_Vector sc[2];
    #pragma unroll
    for (int n = 0; n < 2; n++) {
        quant16((const HVX_Vector *)j[n]->lo, 8u, &q[n]);
        if (!up8) for (int k = 0; k < 16; k++) { int32_t t = 0; for (int i = 16 * k; i < 16 * k + 16; i++) t += 256 * q[n].hi[i] + q[n].lo[i]; s16[n][k] = t << 5; }
        sc[n] = elem_splatf(j[n]->scale[tid / 2u] * 0.25f);
    }
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), flip = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector m4 = Q6_Vb_vsplat_R(15), m2 = Q6_Vb_vsplat_R(48);
    for (uint32_t s = 0; s < UP_STRIPS; s++) {
        if (s % CHUNK == 0u && gg_pop_timeout(r, 2000000ull) < 0) return -41;
        const HVX_Vector *t = (const HVX_Vector *)(vtcm + s * strip), *d = t + 64;
        const int32_t *h0 = (const int32_t *)q[0].hi, *l0 = (const int32_t *)q[0].lo, *h1 = (const int32_t *)q[1].hi, *l1 = (const int32_t *)q[1].lo;
        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
        if (up8) for (uint32_t kt = 0; kt < 8u; kt++, t += 8, h0 += 8, l0 += 8, h1 += 8, l1 += 8) {
            HVX_Vector H0 = Q6_V_vzero(), L0 = Q6_V_vzero(), H1 = Q6_V_vzero(), L1 = Q6_V_vzero(), f = d[kt >> 1];
            #pragma unroll
            for (int k = 0; k < 8; k++) { const int c = 4 * (k & 1) + (k >> 1); const HVX_Vector w = Q6_V_vxor_VV(t[k], flip); DOT(H0, w, h0[c]); DOT(L0, w, l0[c]); DOT(H1, w, h1[c]); DOT(L1, w, l1[c]); }
            if (kt & 1u) f = Q6_V_vror_VR(f, 64);
            const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(f);
            const HVX_Vector dv = Q6_V_vor_VV(Q6_V_vand_VV(Q6_V_lo_W(p), lo16), Q6_V_vror_VR(Q6_V_vand_VV(Q6_V_hi_W(p), lo16), 64));
            a0 = ADD(a0, MUL(MUL(total(H0, L0, Q6_V_vsplat_R(q[0].sum[kt] << 7)), dv), elem_splatf(q[0].scale[kt])));
            a1 = ADD(a1, MUL(MUL(total(H1, L1, Q6_V_vsplat_R(q[1].sum[kt] << 7)), dv), elem_splatf(q[1].scale[kt])));
        } else for (uint32_t kt = 0; kt < 8u; kt++, t += 7, h0 += 8, l0 += 8, h1 += 8, l1 += 8) {
            const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(t[6]), dv = Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -4);
            HVX_Vector two0[2], two1[2];
            #pragma unroll
            for (int k = 0; k < 2; k++) {
                const HVX_Vector n0 = t[2 * k], n1 = t[2 * k + 1], b = t[4 + k];
                const int32_t *hh0 = h0 + 4 * k, *ll0 = l0 + 4 * k, *hh1 = h1 + 4 * k, *ll1 = l1 + 4 * k;
                const HVX_Vector w0 = Q6_V_vor_VV(Q6_V_vand_VV(n0, m4), Q6_V_vand_VV(Q6_Vw_vasl_VwR(b, 4), m2)), w1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n0, 4), Q6_V_vand_VV(Q6_Vw_vasl_VwR(b, 2), m2));
                const HVX_Vector w2 = Q6_V_vor_VV(Q6_V_vand_VV(n1, m4), Q6_V_vand_VV(b, m2)), w3 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n1, 4), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(b, 2), m2));
                HVX_Vector H0 = Q6_V_vzero(), L0 = Q6_V_vzero(), H1 = Q6_V_vzero(), L1 = Q6_V_vzero();
                DOT(H0, w0, hh0[0]); DOT(L0, w0, ll0[0]); DOT(H0, w1, hh0[1]); DOT(L0, w1, ll0[1]); DOT(H0, w2, hh0[2]); DOT(L0, w2, ll0[2]); DOT(H0, w3, hh0[3]); DOT(L0, w3, ll0[3]);
                DOT(H1, w0, hh1[0]); DOT(L1, w0, ll1[0]); DOT(H1, w1, hh1[1]); DOT(L1, w1, ll1[1]); DOT(H1, w2, hh1[2]); DOT(L1, w2, ll1[2]); DOT(H1, w3, hh1[3]); DOT(L1, w3, ll1[3]);
                two0[k] = total(H0, L0, Q6_V_vsplat_R(s16[0][2u * kt + (uint32_t)k]));
                two1[k] = total(H1, L1, Q6_V_vsplat_R(s16[1][2u * kt + (uint32_t)k]));
            }
            a0 = ADD(a0, MUL(ADD(MUL(two0[0], Q6_V_lo_W(dv)), MUL(two0[1], Q6_V_hi_W(dv))), elem_splatf(q[0].scale[kt])));
            a1 = ADD(a1, MUL(ADD(MUL(two1[0], Q6_V_lo_W(dv)), MUL(two1[1], Q6_V_hi_W(dv))), elem_splatf(q[1].scale[kt])));
        }
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            const HVX_Vector a = n ? a1 : a0;
            if (j[n]->gate) ((HVX_Vector *)(j[n]->gate + tid * 1024u))[s] = a;
            const HVX_Vector u = ((const HVX_Vector *)(j[n]->u + tid * 1024u))[s];
            ((HVX_Vector *)(j[n]->gated + tid * 1024u))[s] = MUL(MUL(u, elem_sigmoid_hvx(a)), sc[n]);
        }
    }
    return 0;
}
