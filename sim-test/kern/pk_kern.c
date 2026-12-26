/* kern-pack dev, modes 740-749: tighter strips and whole-number scale math.
   mode  format   B/256 (before)  weights per 32x32 tile
   740 Q3_K     114 (160)  3-bit codes, three vectors
   741 Q2_K      84 (96)   2-bit codes, two vectors (native size)
   742 IQ1_S     70 (106)  grid value+1 in 2 bits, two vectors; the shared +-1/8 rides with the scale
   743 IQ1_M     78 (106)  same, one shift bit per 8 weights
   744 IQ2_XS   106, 745 IQ2_S 106, 746 IQ2_XXS 102 (138): 3-bit codes 0..5 (720 layout)
   747 IQ2_XXS   70        native 8-bit grid index per 8 weights + 8 sign bits
   748 IQ3_XXS  134 (138)  nibbles as 648
   749 IQ3_XXS  102        native 8-bit grid index per 4 weights + sign bits
   Strip = [weights: nblk*8*pk_w vectors][scales: nblk*pk_s vectors][fp16 d: nblk*64 B, 741 d|dmin 128 B].
   Scale slots: nibble or byte n sits in word-lane byte {0,2,1,3}[n&3], so even/odd halfwords feed
   vmpyie/vmpyio. A 256-block is summed in int32 (|sum| < 2^27) and converted once.
   Activation sums a are staged as 64*h+l (signed bytes) after the 8x8 activation vectors of a block. */
static inline __attribute__((always_inline)) int pk_w(int m) { return m==748 ? 4 : (m==741||m==742||m==743||m==747) ? 2 : 3; }
static inline __attribute__((always_inline)) int pk_s(int m) { return (m==740||m==741) ? 4 : m==743 ? 3 : (m==744||m==745) ? 2 : 1; }
static inline __attribute__((always_inline)) int pk_x(int m) { return (m==740||m==741) ? 8 : m==742 ? 4 : m==743 ? 24 : 0; }
#define PKT(a,b,c,d,e,f,g,h) a,0,b,0,c,0,d,0,e,0,f,0,g,0,h,0
static const uint8_t __attribute__((aligned(128))) pk_fac16[128] = { PKT(1,3,5,7,9,11,13,15),PKT(17,19,21,23,25,27,29,31),PKT(1,3,5,7,9,11,13,15),PKT(17,19,21,23,25,27,29,31) };
static const uint8_t __attribute__((aligned(128))) pk_fac8[128] = { PKT(1,3,5,7,9,11,13,15),PKT(1,3,5,7,9,11,13,15),PKT(1,3,5,7,9,11,13,15),PKT(1,3,5,7,9,11,13,15) };
static const uint8_t __attribute__((aligned(128))) pk_sfac8[128] = { PKT(1,3,5,7,9,11,13,15),PKT(255,253,251,249,247,245,243,241),PKT(1,3,5,7,9,11,13,15),PKT(255,253,251,249,247,245,243,241) };
static const uint8_t __attribute__((aligned(128))) pk_mag2[128] = { PKT(8,25,43,0,8,25,43,0),PKT(8,25,43,0,8,25,43,0),PKT(8,25,43,0,8,25,43,0),PKT(8,25,43,0,8,25,43,0) };
static const uint8_t __attribute__((aligned(128))) pk_iq3xxs[128] = { PKT(4,12,20,28,36,44,52,62),PKT(252,244,236,228,220,212,204,194),PKT(4,12,20,28,36,44,52,62),PKT(252,244,236,228,220,212,204,194) };
@TAB@
#define PKL(x,t) Q6_Vb_vlut32_VbVbR_nomatch((x),(t),0)
#define PKS(x,n) Q6_Vub_vlsr_VubR((x),(n))
#define PKB(x) Q6_Vb_vsplat_R(x)
static inline __attribute__((always_inline)) HVX_Vector pk_lut256(HVX_Vector i, HVX_Vector a, HVX_Vector b) {
    HVX_Vector r = Q6_Vb_vlut32_VbVbI(i, a, 0);
    r = Q6_Vb_vlut32or_VbVbVbI(r, i, a, 1); r = Q6_Vb_vlut32or_VbVbVbI(r, i, a, 2); r = Q6_Vb_vlut32or_VbVbVbI(r, i, a, 3);
    r = Q6_Vb_vlut32or_VbVbVbI(r, i, b, 4); r = Q6_Vb_vlut32or_VbVbVbI(r, i, b, 5); r = Q6_Vb_vlut32or_VbVbVbI(r, i, b, 6);
    return Q6_Vb_vlut32or_VbVbVbI(r, i, b, 7);
}
static inline __attribute__((always_inline)) HVX_Vector pk_hl(HVX_Vector h, HVX_Vector l) { return Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(h, 6), l); }
/* One 32-row x 256-column block: exact integer sum of weight*scale*act; Q2_K also returns the dmin sum. */
static inline __attribute__((always_inline)) HVX_Vector pk_block(const int m, const HVX_Vector *W, const HVX_Vector *S, const HVX_Vector *A, HVX_Vector vt, HVX_Vector fac, HVX_Vector t0a, HVX_Vector t0b, HVX_Vector t1a, HVX_Vector t1b, HVX_Vector *msum) {
    const HVX_Vector zero = Q6_V_vzero(), lowb = Q6_Vh_vsplat_R(0x00FF);
    const int two = (m==740||m==741||m==743||m==744||m==745);
    const HVX_Vector *X = A + 64;
    HVX_Vector F[8], i0 = zero, i1 = zero, mh = zero, ml = zero, bh = zero, bl = zero;
    if (m==740 || m==741) {
        #pragma unroll
        for (int v=0; v<4; v++) {
            HVX_Vector s = S[v], b = s;
            if (m==740) { F[2*v] = Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(s, 8), 8); F[2*v+1] = Q6_Vh_vasr_VhR(s, 8); }
            else { HVX_Vector q = Q6_V_vand_VV(s, PKB(0x0F)); F[2*v] = Q6_V_vand_VV(q, lowb); F[2*v+1] = Q6_Vuh_vlsr_VuhR(q, 8); b = PKS(s, 4); }
            mh = Q6_Vw_vrmpyacc_VwVbVb(mh, b, X[2*v]); ml = Q6_Vw_vrmpyacc_VwVbVb(ml, b, X[2*v+1]);
        }
    } else {
        #pragma unroll
        for (int v=0; v<(two?2:1); v++) {
            HVX_Vector sl = S[v], sh = PKS(sl, 4), L = PKL(sl, fac), H = PKL(sh, fac);
            F[4*v] = Q6_V_vand_VV(L, lowb); F[4*v+1] = Q6_Vuh_vlsr_VuhR(L, 8); F[4*v+2] = Q6_V_vand_VV(H, lowb); F[4*v+3] = Q6_Vuh_vlsr_VuhR(H, 8);
            if (m==742 || m==743) { /* b = sum f*asum, m = sum +-f*asum8 */
                const HVX_Vector *xb = X + (m==743 ? 16 : 0) + 4*v, *xa = X + 4*v;
                HVX_Vector gl = PKL(sl, vt), gh = PKL(sh, vt);
                bh = Q6_Vw_vrmpyacc_VwVbVb(bh, L, xb[0]); bl = Q6_Vw_vrmpyacc_VwVbVb(bl, L, xb[1]);
                bh = Q6_Vw_vrmpyacc_VwVbVb(bh, H, xb[2]); bl = Q6_Vw_vrmpyacc_VwVbVb(bl, H, xb[3]);
                mh = Q6_Vw_vrmpyacc_VwVbVb(mh, gl, xa[0]); ml = Q6_Vw_vrmpyacc_VwVbVb(ml, gl, xa[1]);
                mh = Q6_Vw_vrmpyacc_VwVbVb(mh, gh, xa[2]); ml = Q6_Vw_vrmpyacc_VwVbVb(ml, gh, xa[3]);
                if (m==743) {
                    HVX_Vector x = v ? Q6_Vh_vasl_VhR(S[2], 1) : S[2];
                    HVX_Vector sb = Q6_V_vor_VV(Q6_V_vand_VV(sl, PKB(0x77)), Q6_V_vand_VV(x, PKB(0x88)));
                    gl = PKL(sb, vt); gh = PKL(PKS(sb, 4), vt);
                    mh = Q6_Vw_vrmpyacc_VwVbVb(mh, gl, xa[8]); ml = Q6_Vw_vrmpyacc_VwVbVb(ml, gl, xa[9]);
                    mh = Q6_Vw_vrmpyacc_VwVbVb(mh, gh, xa[10]); ml = Q6_Vw_vrmpyacc_VwVbVb(ml, gh, xa[11]);
                }
            }
        }
    }
    #pragma unroll
    for (int t=0; t<8; t++) {
        const HVX_Vector *w = W + t*pk_w(m), *a = A + t*8;
        HVX_Vector s0, s1;
        if (m==740 || (m>=744 && m<=746)) {
            HVX_Vector p = w[0], q = w[1], r = w[2];
            HVX_Vector D = Q6_V_vor_VV(Q6_V_vor_VV(PKS(p, 6), Q6_V_vand_VV(PKS(q, 4), PKB(0x0C))), Q6_V_vand_VV(PKS(r, 2), PKB(0x30)));
            if (m==740) { /* odd fields stay shifted: s1 is 8x */
                #define LO(x) Q6_V_vand_VV(x, PKB(0x07))
                #define HI(x) Q6_V_vand_VV(x, PKB(0x38))
                s0 = Q6_Vw_vrmpy_VubVb(LO(p), a[0]); s1 = Q6_Vw_vrmpy_VubVb(HI(p), a[1]);
                s0 = Q6_Vw_vrmpyacc_VwVubVb(s0, LO(q), a[2]); s1 = Q6_Vw_vrmpyacc_VwVubVb(s1, HI(q), a[3]);
                s0 = Q6_Vw_vrmpyacc_VwVubVb(s0, LO(r), a[4]); s1 = Q6_Vw_vrmpyacc_VwVubVb(s1, HI(r), a[5]);
                s0 = Q6_Vw_vrmpyacc_VwVubVb(s0, LO(D), a[6]); s1 = Q6_Vw_vrmpyacc_VwVubVb(s1, HI(D), a[7]);
                #undef LO
                #undef HI
            } else {
                s0 = Q6_Vw_vrmpy_VbVb(PKL(p, vt), a[0]); s1 = Q6_Vw_vrmpy_VbVb(PKL(PKS(p, 3), vt), a[1]);
                s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, PKL(q, vt), a[2]); s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, PKL(PKS(q, 3), vt), a[3]);
                s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, PKL(r, vt), a[4]); s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, PKL(PKS(r, 3), vt), a[5]);
                s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, PKL(D, vt), a[6]); s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, PKL(PKS(D, 3), vt), a[7]);
            }
        } else if (m>=741 && m<=743) { /* 2-bit fields; s1 is 4x */
            HVX_Vector p = w[0], q = w[1], p4 = PKS(p, 4), q4 = PKS(q, 4);
            #define LO(x) Q6_V_vand_VV(x, PKB(0x03))
            #define HI(x) Q6_V_vand_VV(x, PKB(0x0C))
            s0 = Q6_Vw_vrmpy_VubVb(LO(p), a[0]); s1 = Q6_Vw_vrmpy_VubVb(HI(p), a[1]);
            s0 = Q6_Vw_vrmpyacc_VwVubVb(s0, LO(p4), a[2]); s1 = Q6_Vw_vrmpyacc_VwVubVb(s1, HI(p4), a[3]);
            s0 = Q6_Vw_vrmpyacc_VwVubVb(s0, LO(q), a[4]); s1 = Q6_Vw_vrmpyacc_VwVubVb(s1, HI(q), a[5]);
            s0 = Q6_Vw_vrmpyacc_VwVubVb(s0, LO(q4), a[6]); s1 = Q6_Vw_vrmpyacc_VwVubVb(s1, HI(q4), a[7]);
            #undef LO
            #undef HI
            if (m==742) s0 = Q6_Vw_vasl_VwR(s0, 2);
        } else if (m==747) {
            HVX_Vector g0 = pk_lut256(w[0], t0a, t0b), g1 = pk_lut256(w[0], t1a, t1b);
            s0 = zero; s1 = zero;
            #pragma unroll
            for (int j=0; j<8; j++) {
                HVX_Vector g = j<4 ? g0 : g1, v = PKL((j&3) ? PKS(g, 2*(j&3)) : g, vt);
                v = Q6_Vb_condnac_QVbVb(Q6_Q_vand_VR(w[1], 0x01010101<<j), v, Q6_Vb_vadd_VbVb(v, v));
                if (j&1) s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, v, a[j]); else s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, v, a[j]);
            }
        } else {
            s0 = zero; s1 = zero;
            #pragma unroll
            for (int j=0; j<4; j++) {
                HVX_Vector v;
                if (m==748) v = w[j];
                else { HVX_Vector sg = j ? Q6_Vh_vasl_VhR(w[2], j) : w[2];
                    v = Q6_V_vor_VV((j&1) ? pk_lut256(w[j>>1], t1a, t1b) : pk_lut256(w[j>>1], t0a, t0b), Q6_V_vand_VV(sg, PKB(0x88))); }
                s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, PKL(v, vt), a[2*j]);
                s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, PKL(PKS(v, 4), vt), a[2*j+1]);
            }
        }
        if (two) { i0 = Q6_Vw_vmpyieacc_VwVwVh(i0, s0, F[t]); i1 = Q6_Vw_vadd_VwVw(i1, Q6_Vw_vmpyio_VwVh(s1, F[t])); }
        else { HVX_Vector s = Q6_Vw_vadd_VwVw(s0, s1);
            if (t&1) i1 = Q6_Vw_vadd_VwVw(i1, Q6_Vw_vmpyio_VwVh(s, F[t>>1])); else i0 = Q6_Vw_vmpyieacc_VwVwVh(i0, s, F[t>>1]); }
    }
    if (m==740) return Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(i0, 3), i1), Q6_Vw_vasl_VwR(pk_hl(mh, ml), 5)); /* 8*sum sc*(code-4)*a */
    if (m==741) { *msum = pk_hl(mh, ml); return Q6_Vw_vadd_VwVw(i0, Q6_Vw_vasr_VwR(i1, 2)); }
    if (m==742 || m==743) { /* 8*(sum f*c*a - sum f*a) +- sum f*a8 */
        HVX_Vector i = m==742 ? Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(i0, i1), 1) : Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(i0, 3), Q6_Vw_vasl_VwR(i1, 1));
        return Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(i, Q6_Vw_vasl_VwR(pk_hl(bh, bl), 3)), pk_hl(mh, ml));
    }
    return Q6_Vw_vadd_VwVw(i0, i1);
}
static inline __attribute__((always_inline)) int pk_run(const int m, struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, HVX_Vector maskLo16W) {
    const uint64_t nblk = w->K/256, wv = 8*pk_w(m), sv = pk_s(m), db = m==741 ? 128 : 64, av = 64 + pk_x(m);
    const uint64_t strip = nblk*((wv+sv)*128 + db), stride = ((strip+32767ull)/32768ull)*32768ull, nt = ((uint64_t)nrows+31ull)/32ull, seg = nt*strip, base = (uint64_t)w->tidx*seg, total = (uint64_t)w->reps*nt;
    const HVX_Vector vt = *(const HVX_Vector *)((m==742||m==743) ? pk_sfac8 : (m==748||m==749) ? pk_iq3xxs : m==747 ? pk_mag2 : iq2_tab3);
    const HVX_Vector fac = *(const HVX_Vector *)((m==742||m==743) ? pk_fac8 : pk_fac16);
    const uint8_t *g0 = m==749 ? pk_3xxs_t0 : pk_xxs_t0, *g1 = m==749 ? pk_3xxs_t1 : pk_xxs_t1;
    const HVX_Vector t0a = ((const HVX_Vector *)g0)[0], t0b = ((const HVX_Vector *)g0)[1], t1a = ((const HVX_Vector *)g1)[0], t1b = ((const HVX_Vector *)g1)[1];
    const HVX_Vector k = Q6_V_vsplat_R(m==741 ? 0x3F800000 : (m==748||m==749) ? 0x3E800000 : 0x3E000000); /* 1, 1/4, 1/8 */
    uint64_t pushed = 0, off = 0, ti = 0;
    for (; pushed<total && pushed<2; pushed++) {
        if (!gg_push(r,(dma_addr_t)(uintptr_t)(myW+(pushed%2)*stride),(dma_addr_t)(uintptr_t)(w->ddr+base+off),(size_t)strip)) return 2;
        off += strip; if (off>=seg) off = 0;
    }
    for (uint64_t n=0; n<total; n++) {
        { volatile dma_descriptor_2d *d = &r->desc[r->pop_idx]; while (!d->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        const uint8_t *slot = myW + (n%2)*stride;
        const HVX_Vector *W = (const HVX_Vector *)slot, *Sc = W + nblk*wv, *D = Sc + nblk*sv, *A = (const HVX_Vector *)act_lo;
        const uint32_t r0 = (uint32_t)ti*32, cnt = nrows-r0<32 ? nrows-r0 : 32; if (++ti>=nt) ti = 0;
        HVX_Vector acc = Q6_V_vzero();
        for (uint64_t b=0; b<nblk; b++) {
            HVX_Vector ms, is = pk_block(m, W, Sc, A, vt, fac, t0a, t0b, t1a, t1b, &ms), c;
            if (m==741) {
                HVX_Vector raw = D[b];
                c = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(is), fp16x32seq_to_fp32(raw, maskLo16W)), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ms), fp16x32seq_to_fp32(Q6_V_vror_VR(raw, 64), maskLo16W)));
            } else {
                HVX_Vector raw = D[b>>1]; if (b&1) raw = Q6_V_vror_VR(raw, 64);
                c = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(is), fp16x32seq_to_fp32(raw, maskLo16W));
            }
            acc = Q6_Vsf_vadd_VsfVsf(acc, c); W += wv; Sc += sv; A += av;
        }
        if (m!=741) acc = Q6_Vsf_vmpy_VsfVsf(acc, k);
        if (cnt==32) *(HVX_Vector *)(oV+r0) = acc;
        else { *(HVX_Vector *)vtmp = acc; for (uint32_t j=0;j<cnt;j++) oV[r0+j] = ((float *)vtmp)[j]; }
        if (pushed<total) {
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slot,(dma_addr_t)(uintptr_t)(w->ddr+base+off),(size_t)strip)) return 2;
            pushed++; off += strip; if (off>=seg) off = 0;
        }
    }
    return 0;
}
#define PK_MODE(M) static __attribute__((noinline)) int tiled_##M##_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, HVX_Vector maskLo16W) { return pk_run(M, w, r, myW, act_lo, oV, vtmp, nrows, maskLo16W); }
PK_MODE(740) PK_MODE(741) PK_MODE(742) PK_MODE(743) PK_MODE(744) PK_MODE(745) PK_MODE(746) PK_MODE(747) PK_MODE(748) PK_MODE(749)
static int pk_dispatch(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, HVX_Vector maskLo16W) {
    switch (w->mode) {
    #define C(M) case M: return tiled_##M##_run(w, r, myW, act_lo, oV, vtmp, nrows, maskLo16W);
    C(740) C(741) C(742) C(743) C(744) C(745) C(746) C(747) C(748) C(749)
    #undef C
    }
    return 3;
}
