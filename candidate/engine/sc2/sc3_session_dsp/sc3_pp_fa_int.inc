#ifndef SC3_LOOP_SHIFT /* with SC3_ALIGN128 every function begins on a 128-byte line; 32 bytes of nop then keep the ends of these functions' long loops off such lines (sim-test/loop-starts.py --128) */
#ifdef SC3_ALIGN128
#define SC3_LOOP_SHIFT __asm__ __volatile__(".rept 8\n{ nop }\n.endr");
#else
#define SC3_LOOP_SHIFT
#endif
#endif
/* Attention over lists with integer products (SC3_PP_INT), part of sc3_pp_fa.c. The cache holds keys and values as bytes, and here they stay bytes: tiles take half the room and
 * no conversion to halves, a pool goes into its tiles on its own, and scores come from the matrix unit in the units the softmax needs.
 *
 * Keys: a strip has 32 rows as outputs, a vector four dimensions of each. One scale a row: the stored scales of its 8 blocks of 32 dimensions become factors on the codes.
 * Scores: u = 32768 + 256 log2(e) q.k + L, in 1/256 of a power of two; the row's scale and L are in the strip's bank. L = 256 log2 of the row's value scale, so that the weights
 *   2^((u - top) / 256) are shares of the result, not of the softmax: a row that takes most of the softmax but holds nearly nothing (the first token often does) leaves the others their digits.
 * Values: rows as inputs, so the 4 rows of a pool are one vector for 32 dimensions; eight strips of dimensions. A ninth strip sums the weights divided by the rows' value scales, which is
 *   the softmax's own sum: 21 bits of 2^((AI_L0 - L) / 256) in three digits (outputs 4 i + 0, 1, 2) and the plain sum (4 i + 3), each with eight steps (i) for sums of any size.
 * Sums: signed around 32768 with a fine and a coarse step; the gate takes the fine ones unless they reach the end of the range.
 * Rows that no token of the block may see hold anything: their weights are 0 by the mask. */
#define AI_TB    (SC3_PPL_ST_I * TILE)
#define AI_KEY   0u                              /* [ST / 2][8][2] KB */
#define AI_VAL   (AI_KEY + SC3_PPL_ST_I * 8192u)   /* [5][ST][2] KB */
#define AI_SC    (AI_VAL + 5u * AI_TB)           /* [SC3_PPL_RING][ST] tiles: scores, then weights */
#define AI_QT    (AI_SC + SC3_PPL_RING * AI_TB)  /* [8][8] tiles */
#define AI_OT    (AI_QT + 64u * TILE)            /* [8][10][2] tiles */
#define AI_MASK  (AI_OT + 160u * TILE)           /* [16][ST] vectors, a half word a row and token */
#define AI_KB    (AI_MASK + SC3_PPL_ST_I * TILE)   /* [ST] banks */
#define AI_VB    (AI_KB + SC3_PPL_ST_I * 256u)     /* [5][4] banks */
#define AI_GATE  (AI_VB + 5120u)
#define AI_LDS   ((AI_GATE + 384u + 127u) & ~127u) /* [7][SC3_PPL_LD][2] rows of 8 pools: keys, values */
#define AI_LDS_B 18432u
_Static_assert(AI_LDS + SC3_PP_VEC_MOST * SC3_PPL_LD * AI_LDS_B <= SC3_PPA_VTCM, "integer attention map");
#define AI_Q     14                              /* a query of 1 is 2^14 */
#define AI_UNIT  (369.3299304675746f / 16384.0f) /* 256 log2(e) 2^-AI_Q */
#define AI_L0    (-3072)                         /* the smallest L: a value scale of 2^-12 */
#define AI_L1    2047
#define AI_FINE  10u
#define AI_COARSE 16u
static const uint8_t ai_sh[8] = { 0, 3, 6, 9, 12, 14, 16, 18 };
#define AI(o, x) ((o)->vtcm + (x))
INL HVX_Vector *ai_key(const struct sc3_ppa *o, uint32_t tile, uint32_t d) { return (HVX_Vector *)AI(o, AI_KEY + (size_t)(tile / 2u) * 16384u + d * 2048u + (tile & 1u) * 1024u); }
INL HVX_Vector *ai_val(const struct sc3_ppa *o, uint32_t strip, uint32_t tile) { return (HVX_Vector *)AI(o, AI_VAL + (size_t)(strip / 2u) * AI_TB + (size_t)tile * 2048u + (strip & 1u) * 1024u); }
INL uint8_t *ai_sc(const struct sc3_ppa *o, uint32_t h) { return AI(o, AI_SC + (size_t)(h % SC3_PPL_RING) * AI_TB); }
INL uint8_t *ai_slot(const struct sc3_ppa *o, uint32_t tid, uint32_t s) { return AI(o, AI_LDS + (size_t)(tid * SC3_PPL_LD + s) * AI_LDS_B); }
/* byte i of the result is byte (i % size) + j size: one piece everywhere */
INL HVX_Vector ai_every(HVX_Vector v, HVX_Vector place, uint32_t at) { return Q6_V_vdelta_VV(v, Q6_V_vxor_VV(place, Q6_Vb_vsplat_R((int32_t)at))); }
static const uint8_t ai_place[2][128] __attribute__((aligned(128))) = { /* the place of a byte's piece: pieces of 16 bytes, of 4 bytes */
#define P4(x) x, x, x, x
#define P16(x) P4(x), P4(x), P4(x), P4(x)
#define Q16(x) P4(x), P4(x + 4), P4(x + 8), P4(x + 12)
    { P16(0), P16(16), P16(32), P16(48), P16(64), P16(80), P16(96), P16(112) }, { Q16(0), Q16(16), Q16(32), Q16(48), Q16(64), Q16(80), Q16(96), Q16(112) } };
/* codes times a factor in 2^-14: fe for the bytes at even places, fo for the others */
INL HVX_Vector ai_scaled(HVX_Vector v, HVX_Vector fe, HVX_Vector fo) { return Q6_Vb_vasr_VhVhR_rnd_sat(Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_vand_VV(v, Q6_Vh_vsplat_R(0xFF00)), fo), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_Vh_vasl_VhR(v, 8), fe), 7); }
/* the four rows of a pool, keys at k and values at v (288 bytes a row), for slot l of a tile. The keys and what belongs into their bank are only collected in c: every row of the tile
 * holds 16 bytes of each pool, and one at a time each pool took 66 writes to VTCM, the most expensive thing here; ai_keys writes all of a group at once */
/* The scales of a tile's new pools come first, for all of them together: the chains from the largest scale to the factors, in which every step waits for the last, then run once a tile and
 * not once a pool. A pool's words stand at the 16 bytes of its slot, four times the same; the words of the four rows' scales, values and keys, are kept in s */
/* A pool as it lies in the cache, in kind t (sc3_kv_rows.h), into registers: row r's numbers 0 to 127 in x[r][0], the others in x[r][1], as the bytes sc3_kv_full would write. So rows in
 * 5 and 4 bits need not go back to VTCM first, which cost far more than taking them apart */
static const uint8_t ai_bits[128] __attribute__((aligned(128))) = { [0 ... 31] = 1, [32 ... 63] = 2, [64 ... 95] = 4, [96 ... 127] = 8 }, ai_which[128] __attribute__((aligned(128))) = { [32 ... 63] = 1, [64 ... 95] = 2, [96 ... 127] = 3 };
INL void ai_take(uint32_t t, const uint8_t *p, HVX_Vector x[4][2]) { const HVX_Vector *g = (const HVX_Vector *)p;
    if (t == SC3_KV_Q8) { HVX_Vector V_[9]; /* 9 vectors, the rows start at 0, 32, 64 and 96 bytes in one: each vector is read once, not 24 unaligned ones */
        #pragma unroll
        for (uint32_t i = 0; i < 9u; i++) V_[i] = g[i];
        #pragma unroll
        for (uint32_t h = 0; h < 2u; h++) { x[0][h] = V_[h]; x[1][h] = Q6_V_valign_VVR(V_[h + 3u], V_[h + 2u], 32); x[2][h] = Q6_V_valign_VVR(V_[h + 5u], V_[h + 4u], 64); x[3][h] = Q6_V_valign_VVR(V_[h + 7u], V_[h + 6u], 96); }
        return; }
    const uint32_t q5 = t == SC3_KV_Q5; const HVX_Vector low = Q6_Vb_vsplat_R(15), zero = Q6_Vb_vsplat_R(q5 ? 16 : 8), keep = Q6_Vb_vsplat_R(q5 ? 31 : 15), ten = Q6_Vb_vsplat_R(16), none = Q6_V_vzero(), signs = Q6_Vh_vasr_VhR(g[q5 ? 5u : 4u], 15) /* vlut32 takes the low bytes of halves */, four = Q6_Vb_vsplat_R(4);
    HVX_Vector f[4], at = CV(ai_which); if (q5) { const HVX_VectorPair w = Q6_W_vshuff_VVR(g[4], g[4], -32), a = Q6_W_vshuff_VVR(Q6_V_lo_W(w), Q6_V_lo_W(w), -64), b = Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_hi_W(w), -64); f[0] = Q6_V_lo_W(a); f[1] = Q6_V_hi_W(a); f[2] = Q6_V_lo_W(b); f[3] = Q6_V_hi_W(b); } /* each row's fifth bits, four times */
    #pragma unroll
    for (uint32_t r = 0; r < 4u; r++) { const HVX_Vector c = g[r], n[2] = { Q6_V_vand_VV(c, low), Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(c, 4), low) };
        #pragma unroll
        for (uint32_t h = 0; h < 2u; h++, at = Q6_Vb_vadd_VbVb(at, four)) { HVX_Vector v = n[h]; if (q5) v = Q6_V_vor_VV(v, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VubVub(Q6_V_vand_VV(f[r], h ? Q6_Vh_vasl_VhR(CV(ai_bits), 4) : CV(ai_bits)), none), ten, none));
            const HVX_Vector y = Q6_Vb_vsub_VbVb(v, zero), z = Q6_Vb_vsub_VbVb(Q6_Vh_vasl_VhR(Q6_V_vand_VV(y, keep), q5 ? 3 : 4), y), m = Q6_Vb_vlut32_VbVbR(at, signs, 0); x[r][h] = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(z, m), m); } } /* times 15 (7), with the scale's sign */
}
/* the 32 scales of such a pool: word 4 d + r is that of the dimensions from 32 d on in row r */
INL HVX_Vector ai_scale(uint32_t t, const uint8_t *p) { const HVX_Vector *g = (const HVX_Vector *)p;
    if (t == SC3_KV_Q8) { const HVX_VectorPair a = Q6_W_vshuff_VVR(Q6_V_vror_VR(g[6], 64), g[2], -4), b = Q6_W_vshuff_VVR(Q6_V_vror_VR(g[8], 96), Q6_V_vror_VR(g[4], 32), -4); return Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -4)); }
    const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(g[t == SC3_KV_Q5 ? 5u : 4u]); const HVX_Vector s = MUL(Q6_V_vand_VV(Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), -4)), Q6_V_vsplat_R(0x7FFFFFFF)), fl(t == SC3_KV_Q5 ? 1.0f / 7.0f : 1.0f / 15.0f)); /* 8 r + d */
    const HVX_Vector a = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(s, 64), s, -4)); return Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(a, 64), a, -4)); }
/* the signs of 32 scales of a pool in 4 bits, in the same order */
INL HVX_Vector ai_signs(const uint8_t *p) { const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(((const HVX_Vector *)p)[4]); const HVX_Vector s = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), -4)), a = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(s, 64), s, -4)); return Q6_V_vand_VV(Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(a, 64), a, -4)), Q6_V_vsplat_R((int32_t)0x80000000)); }
struct ai_all { HVX_Vector vt, kt, e, inv, w, b0, zero, sum; };
INL HVX_VectorPred ai_at(uint32_t l) { return Q6_Q_and_QQn(Q6_Q_vsetq2_R(16u * l + 16u), l ? Q6_Q_vsetq_R(16u * l) : Q6_Q_and_QQn(Q6_Q_vsetq_R(16), Q6_Q_vsetq_R(16))); }
static void ai_scales(uint32_t tk, uint32_t tv, const uint8_t *k, const uint8_t *v, uint32_t l, HVX_Vector s[2], struct ai_all *t) { const HVX_VectorPred at = ai_at(l);
    const HVX_Vector vs = ai_scale(tv, v), ks = ai_scale(tk, k); HVX_Vector vt = vs, kt = ks;
    #pragma unroll
    for (int z = 64; z >= 16; z >>= 1) { vt = Q6_Vsf_vfmax_VsfVsf(vt, Q6_V_vror_VR(vt, z)); kt = Q6_Vsf_vfmax_VsfVsf(kt, Q6_V_vror_VR(kt, z)); }
    s[0] = vs; s[1] = ks; t->vt = Q6_V_vmux_QVV(at, vt, t->vt); t->kt = Q6_V_vmux_QVV(at, kt, t->kt);
}
static void ai_factors(struct ai_all *t) { const HVX_Vector vt = t->vt, kt = t->kt;
    /* values: L from the largest scale, rounded up; 0.0861: log2(1 + f) - f at most. keys: the scale of a row is what the bank's scale word, 11 bits, makes of it, rounded up */
    HVX_Vector L = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_Vw_vsub_VwVw(vt, Q6_V_vsplat_R(0x3F800000)), 15), Q6_V_vsplat_R(23)); L = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(L, Q6_V_vsplat_R(AI_L0)), Q6_V_vsplat_R(AI_L1));
    const HVX_Vector g = Q6_V_vand_VV(Q6_Vw_vadd_VwVw(Q6_Vsf_vfmax_VsfVsf(MUL(kt, fl(AI_UNIT)), fl(0x1p-22f)), Q6_V_vsplat_R(8191)), Q6_V_vsplat_R(~8191)), nl = Q6_Vw_vsub_VwVw(Q6_V_vzero(), L), two = QF(fl(2.0f));
    /* 2^(nl / 256) within 1.1e-4, and 1 / g by three Newton steps */
    const HVX_Vector x = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_vand_VV(nl, Q6_V_vsplat_R(255))), fl(1.0f / 256.0f)); HVX_Vector inv = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C7), g), po = QADD(QMUL(x, QF(fl(0.0790204f))), QF(fl(0.2241269f))), iq = QMUL(QF(inv), QSUB(two, Q6_Vqf32_vmpy_VsfVsf(g, inv)));
    const HVX_Vector gq = QF(g); po = QADD(QMUL(po, x), QF(fl(0.6960656f))); iq = QMUL(iq, QSUB(two, QMUL(gq, iq))); po = QADD(QMUL(po, x), QF(fl(0.9998927f))); iq = QMUL(iq, QSUB(two, QMUL(gq, iq)));
    const HVX_Vector e = Q6_Vw_vadd_VwVw(SF(po), Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(nl, 8), 23)); inv = SF(iq);
    const HVX_Vector C = Q6_Vw_equals_Vsf(MUL(e, fl(256.0f))), m = Q6_V_vsplat_R(127); /* 2^20 2^((AI_L0 - L) / 256) */
    const HVX_Vector w = Q6_V_vor_VV(Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(C, 14), Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(C, 7), m), 8)), Q6_V_vor_VV(Q6_Vw_vasl_VwR(Q6_V_vand_VV(C, m), 16), Q6_V_vsplat_R(1 << 24)));
    t->e = e; t->inv = inv; t->w = w; t->b0 = Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(g, 13), Q6_V_vsplat_R(103 << 10));
    t->zero = Q6_Vw_equals_Vsf(MUL(MUL(ADD(Q6_Vsf_equals_Vw(L), fl(32768.5f)), inv), fl(1.0f / 256.0f)));
}
/* A pool whose keys and values both have 4 bits, faster and to the same bytes (SC3_PP_KV_TABLE). A code has only 16 values and 32 dimensions of a row share one factor, so the finished bytes come from
 * tables: made with the multiplications and roundings of ai_scaled, 4 rows of 16 results for a strip in the even bytes of a vector and for the strip four further on in the odd ones, looked up with
 * (row << 4 | code). And the codes are sorted while two of them still share a byte. The scales in s have their signs here: the table holds the sign, too */
#define T1(s, n) (uint8_t)((((n) & 0x78) ^ 8 * (s)) | (((n) >> 5 ^ (n) >> 1) & 3) << 1)
#define T4(s, n) T1(s, n), T1(s, n + 1), T1(s, n + 2), T1(s, n + 3)
#define T16(s, n) T4(s, n), T4(s, n + 4), T4(s, n + 8), T4(s, n + 12)
#define T128(s) { T16(s, 0), T16(s, 16), T16(s, 32), T16(s, 48), T16(s, 64), T16(s, 80), T16(s, 96), T16(s, 112) }
static const uint8_t ai_fac[16][128] __attribute__((aligned(128))) = { /* for vdelta: half r of piece s of 8 bytes, 16 times each */
    T128(0), T128(1), T128(2), T128(3), T128(4), T128(5), T128(6), T128(7), T128(8), T128(9), T128(10), T128(11), T128(12), T128(13), T128(14), T128(15) };
static const int16_t ai_code[64] __attribute__((aligned(128))) = { /* 15 (code - 8), as ai_take makes them, times 256 */
#define C1(n) ((n) - 8) * 15 * 256
#define C16 C1(0), C1(1), C1(2), C1(3), C1(4), C1(5), C1(6), C1(7), C1(8), C1(9), C1(10), C1(11), C1(12), C1(13), C1(14), C1(15)
    C16, C16, C16, C16 };
static const uint8_t ai_row4[128] __attribute__((aligned(128))) = { /* 16 times the row of a key's byte: words of rows 0 to 3 */
#define R16 P4(0), P4(16), P4(32), P4(48)
    R16, R16, R16, R16, R16, R16, R16, R16 };
#ifndef AI_FAULT
#define AI_FAULT 0 /* sim-test/ppfa/table.sh plants some */
#endif
/* as ai_scales, for both kinds at once: 32 scales of the values and 32 of the keys fit into one vector as halves, word 4 d + r with the value's scale below the key's. The largest of halves is
 * the largest of the floats made from them. s: with their signs */
static void ai_scales_t4(const uint8_t *k, const uint8_t *v, uint32_t l, HVX_Vector s[2], struct ai_all *t) { const HVX_VectorPred at = ai_at(l); const HVX_Vector mag = Q6_V_vsplat_R(0x7FFFFFFF), top = Q6_V_vsplat_R((int32_t)0x80000000), part = fl(1.0f / 15.0f);
    HVX_Vector h = Q6_V_lo_W(Q6_W_vshuff_VVR(((const HVX_Vector *)k)[4], ((const HVX_Vector *)v)[4], -2)); /* word 8 r + d */
    h = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(h, 64), h, -4)); h = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(h, 64), h, -4)); HVX_Vector m = Q6_V_vand_VV(h, Q6_V_vsplat_R(0x7FFF7FFF)); const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(h);
    #pragma unroll
    for (int z = 64; z >= 16; z >>= 1) m = Q6_Vhf_vfmax_VhfVhf(m, Q6_V_vror_VR(m, z));
    const HVX_VectorPair b = Q6_Wsf_vcvt_Vhf(m); const HVX_Vector x = Q6_V_lo_W(w), y = Q6_V_hi_W(w);
    s[0] = Q6_V_vor_VV(MUL(Q6_V_vand_VV(x, mag), part), Q6_V_vand_VV(x, top)); s[1] = Q6_V_vor_VV(MUL(Q6_V_vand_VV(y, mag), part), Q6_V_vand_VV(y, top));
    t->vt = Q6_V_vmux_QVV(at, MUL(Q6_V_lo_W(b), part), t->vt); t->kt = Q6_V_vmux_QVV(at, MUL(Q6_V_hi_W(b), part), t->kt);
}
/* the 256 bytes of codes at p, sorted into pieces of w bytes a row: strip j's in the low halves of the bytes of c[j], strip j + 4's in the high ones */
INL void ai_sort(const uint8_t *p, int w, HVX_Vector *restrict c) { const HVX_Vector *g = (const HVX_Vector *)p;
    const HVX_VectorPair x = Q6_W_vshuff_VVR(g[2], g[0], w), y = Q6_W_vshuff_VVR(g[3], g[1], w), z0 = Q6_W_vshuff_VVR(Q6_V_lo_W(y), Q6_V_lo_W(x), w), z1 = Q6_W_vshuff_VVR(Q6_V_hi_W(y), Q6_V_hi_W(x), w);
    c[0] = Q6_V_lo_W(z0); c[1] = Q6_V_hi_W(z0); c[2] = Q6_V_lo_W(z1); c[3] = Q6_V_hi_W(z1);
}
/* the results of sorted codes c, 8 vectors: strip j in out[j]; f: factors as halves, those of strip j's four rows at 8 (first + j) bytes; row: 16 times the row of every byte */
INL void ai_look(const HVX_Vector *c, HVX_Vector row, HVX_Vector f, uint32_t first, HVX_Vector out[8]) { const HVX_Vector *u = (const HVX_Vector *)ai_fac[first], code = CV(ai_code), low = Q6_Vb_vsplat_R(0x0F), up = Q6_V_vor_VV(row, Q6_Vb_vsplat_R(0x40));
    #pragma unroll
    for (uint32_t j = 0; j < 4u; j++) { const HVX_Vector t = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_Vh_vmpy_VhVh_s1_rnd_sat(code, Q6_V_vdelta_VV(f, u[j + 4u])), Q6_Vh_vmpy_VhVh_s1_rnd_sat(code, Q6_V_vdelta_VV(f, u[j])), 7);
        const HVX_Vector a = Q6_V_vor_VV(Q6_V_vand_VV(c[j], low), row), b = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(c[j], 4), low), up);
        out[j] = Q6_Vb_vlut32or_VbVbVbR(Q6_Vb_vlut32_VbVbR(a, t, 0), a, t, 1); out[j + 4u] = Q6_Vb_vlut32or_VbVbVbR(Q6_Vb_vlut32_VbVbR(b, t, 2), b, t, 3); }
}
INL void ai_pool(const struct sc3_ppa *o, uint32_t tk, uint32_t tv, const uint8_t *k, const uint8_t *v, uint32_t tile, uint32_t l, HVX_Vector *restrict kc, const HVX_Vector s[2], struct ai_all *all, const int look) { /* look: values of 4 bits by tables, their scales in s[0] with signs */
    const HVX_Vector p16 = CV(ai_place[0]), p4 = CV(ai_place[1]), one = Q6_Vb_vsplat_R(1); const HVX_VectorPred at = ai_at(l);
    HVX_Vector R[4][2]; if (!look) ai_take(tv, v, R);
    const HVX_Vector vs = look ? Q6_V_vand_VV(s[0], Q6_V_vsplat_R(0x7FFFFFFF)) : s[0], ks = s[1], e = ai_every(all->e, p16, 16u * l), inv = ai_every(all->inv, p16, 16u * l);
    const HVX_Vector f = Q6_Vw_equals_Vsf(SF(QMUL(Q6_Vqf32_vmpy_VsfVsf(vs, e), QF(fl(16384.0f))))), q = Q6_Vw_equals_Vsf(SF(QMUL(Q6_Vqf32_vmpy_VsfVsf(ks, inv), QF(fl(AI_UNIT * 16384.0f))))), ff = Q6_V_vor_VV(f, Q6_Vw_vasl_VwR(Q6_V_vror_VR(f, 8), 16)), qq = Q6_V_vor_VV(q, Q6_Vw_vasl_VwR(q, 16)); /* ff: words 4 d and 4 d + 1: the factors of rows 0 and 2, of 1 and 3 */
    if (look) { const HVX_Vector m = Q6_Vw_vasr_VwR(s[0], 31), fv = Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(f, m), m); HVX_Vector c[4], r[8]; ai_sort(v, -1, c); ai_look(c, Q6_V_vsplat_R(0x30201000), Q6_Vh_vpacke_VwVw(fv, fv), 0u, r);
        #pragma unroll
        for (uint32_t d = 0; d < 8u; d++) ai_val(o, d, tile)[l] = r[d]; }
    else
    #pragma unroll
    for (uint32_t h = 0; h < 2u; h++) { const HVX_VectorPair x = Q6_W_vshuff_VVR(R[2][h], R[0][h], -1), y = Q6_W_vshuff_VVR(R[3][h], R[1][h], -1), z0 = Q6_W_vshuff_VVR(Q6_V_lo_W(y), Q6_V_lo_W(x), -1), z1 = Q6_W_vshuff_VVR(Q6_V_hi_W(y), Q6_V_hi_W(x), -1);
        const HVX_Vector c[4] = { Q6_V_lo_W(z0), Q6_V_hi_W(z0), Q6_V_lo_W(z1), Q6_V_hi_W(z1) };
        #pragma unroll
        for (uint32_t j = 0; j < 4u; j++) { const uint32_t d = 4u * h + j; ai_val(o, d, tile)[l] = ai_scaled(c[j], ai_every(ff, p4, 16u * d), ai_every(ff, p4, 16u * d + 4u)); } }
    ai_val(o, 8u, tile)[l] = bytes_to(ai_every(all->w, p16, 16u * l), 4u);
    HVX_Vector sum = Q6_V_vzero(); ai_take(tk, k, R);
    #pragma unroll
    for (uint32_t h = 0; h < 2u; h++) { const HVX_VectorPair x = Q6_W_vshuff_VVR(R[2][h], R[0][h], -4), y = Q6_W_vshuff_VVR(R[3][h], R[1][h], -4), z0 = Q6_W_vshuff_VVR(Q6_V_lo_W(y), Q6_V_lo_W(x), -4), z1 = Q6_W_vshuff_VVR(Q6_V_hi_W(y), Q6_V_hi_W(x), -4);
        const HVX_Vector c[4] = { Q6_V_lo_W(z0), Q6_V_hi_W(z0), Q6_V_lo_W(z1), Q6_V_hi_W(z1) };
        #pragma unroll
        for (uint32_t j = 0; j < 4u; j++) { const uint32_t d = 4u * h + j; const HVX_Vector F = ai_every(qq, p16, 16u * d), t = ai_scaled(c[j], F, F); sum = Q6_Vw_vadd_VwVw(sum, Q6_Vw_vrmpy_VbVb(t, one));
            kc[8u * d + l] = t; } }
    for (int z = 64; z >= 16; z >>= 1) sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, z));
    all->sum = Q6_V_vmux_QVV(at, sum, all->sum);
}
/* one function for each kind that is worth it: with the kind a constant, the others' code falls away */
static __attribute__((noinline)) void ai_pool_q8(const struct sc3_ppa *o, const uint8_t *k, const uint8_t *v, uint32_t tile, uint32_t l, HVX_Vector *restrict kc, const HVX_Vector s[2], struct ai_all *all) { ai_pool(o, SC3_KV_Q8, SC3_KV_Q8, k, v, tile, l, kc, s, all, 0); }
static __attribute__((noinline)) void ai_pool_q4(const struct sc3_ppa *o, const uint8_t *k, const uint8_t *v, uint32_t tile, uint32_t l, HVX_Vector *restrict kc, const HVX_Vector s[2], struct ai_all *all) { ai_pool(o, SC3_KV_Q4, SC3_KV_Q4, k, v, tile, l, kc, s, all, 0); }
static __attribute__((noinline)) void ai_pool_any(const struct sc3_ppa *o, uint32_t tk, uint32_t tv, const uint8_t *k, const uint8_t *v, uint32_t tile, uint32_t l, HVX_Vector *restrict kc, const HVX_Vector s[2], struct ai_all *all) { ai_pool(o, tk, tv, k, v, tile, l, kc, s, all, 0); }
/* values in 4 bits, keys in 8 or 5 */
static __attribute__((noinline)) void ai_pool_q8v4(const struct sc3_ppa *o, const uint8_t *k, const uint8_t *v, uint32_t tile, uint32_t l, HVX_Vector *restrict kc, const HVX_Vector s[2], struct ai_all *all) { ai_pool(o, SC3_KV_Q8, SC3_KV_Q4, k, v, tile, l, kc, s, all, 1); }
static __attribute__((noinline)) void ai_pool_q5v4(const struct sc3_ppa *o, const uint8_t *k, const uint8_t *v, uint32_t tile, uint32_t l, HVX_Vector *restrict kc, const HVX_Vector s[2], struct ai_all *all) { ai_pool(o, SC3_KV_Q5, SC3_KV_Q4, k, v, tile, l, kc, s, all, 1); }
/* val: strip 0's place for this pool */
static __attribute__((noinline)) void ai_pool_t4(uint8_t *restrict val, const uint8_t *restrict k, const uint8_t *restrict v, uint32_t l, HVX_Vector *restrict kc, const HVX_Vector *restrict s, struct ai_all *restrict all) {
    const HVX_Vector p16 = CV(ai_place[0]), one = Q6_Vb_vsplat_R(1), mag = Q6_V_vsplat_R(0x7FFFFFFF), move = Q6_V_vxor_VV(p16, Q6_Vb_vsplat_R((int32_t)(16u * l))); const HVX_VectorPred at = ai_at(l); HVX_Vector r[8], q_[8], cv[4], ck[4], sum;
    ai_sort(v, -1, cv); ai_sort(k, -4, ck);
    const HVX_Vector e = Q6_V_vdelta_VV(all->e, move), inv = Q6_V_vdelta_VV(all->inv, move), mv = Q6_Vw_vasr_VwR(s[0], 31), mk = Q6_Vw_vasr_VwR(AI_FAULT == 1 ? Q6_V_vzero() : s[1], 31);
    const HVX_Vector f = Q6_Vw_equals_Vsf(SF(QMUL(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vand_VV(s[0], mag), e), QF(fl(16384.0f))))), q = Q6_Vw_equals_Vsf(SF(QMUL(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vand_VV(s[1], mag), inv), QF(fl(AI_UNIT * 16384.0f)))));
    const HVX_Vector fq = Q6_Vh_vpacke_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(q, mk), mk), Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(f, mv), mv)); /* the values' factors, then the keys' */
    ai_look(cv, Q6_V_vsplat_R(AI_FAULT == 2 ? 0x30102000 : 0x30201000), fq, 0u, r);
    #pragma unroll
    for (uint32_t d = 0; d < 8u; d++) *(HVX_Vector *)(val + d / 2u * (size_t)AI_TB + d % 2u * 1024u) = r[d];
    *(HVX_Vector *)(val + 4u * (size_t)AI_TB) = bytes_to(Q6_V_vdelta_VV(all->w, move), 4u);
    ai_look(ck, CV(ai_row4), fq, AI_FAULT == 3 ? 7u : 8u, q_);
    #pragma unroll
    for (uint32_t d = 0; d < 8u; d++) kc[8u * d + l] = q_[d];
    sum = Q6_Vw_vrmpy_VbVb(q_[0], one);
    #pragma unroll
    for (uint32_t d = 1; d < 8u; d++) sum = Q6_Vw_vrmpyacc_VwVbVb(sum, q_[d], one);
    #pragma unroll
    for (int z = 64; z >= 16; z >>= 1) sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, z));
    all->sum = Q6_V_vmux_QVV(at, sum, all->sum);
}
/* the collected keys of a tile's new pools into the tile: vector i of dimension block d has piece i of every pool, 16 bytes each. Other slots keep what they have */
static void ai_keys(const struct sc3_ppa *o, uint32_t tile, const HVX_Vector *restrict kc, const HVX_Vector bk[2], HVX_VectorPred at) {
    uint8_t *restrict t = (uint8_t *)ai_key(o, tile, 0u);
    for (uint32_t d = 0; d < 4u; d++, kc += 16, t += 4096) { HVX_VectorPair w[4]; HVX_Vector a[8], b[8]; /* two blocks side by side: the loads and stores of one go with the shuffles of the other */
        #pragma unroll
        for (uint32_t e = 0; e < 16u; e += 8u) { const HVX_Vector *restrict c = kc + e; HVX_Vector *restrict p = (HVX_Vector *)(t + e * 256u);
            #pragma unroll
            for (uint32_t i = 0; i < 4u; i++) w[i] = Q6_W_vshuff_VVR(c[i + 4u], c[i], -16);
            #pragma unroll
            for (uint32_t i = 0; i < 4u; i++) { a[i] = Q6_V_lo_W(w[i]); a[i + 4u] = Q6_V_hi_W(w[i]); }
            #pragma unroll
            for (uint32_t i = 0; i < 4u; i++) { const uint32_t x = i / 2u * 4u + i % 2u; w[i] = Q6_W_vshuff_VVR(a[x + 2u], a[x], -16); }
            #pragma unroll
            for (uint32_t i = 0; i < 4u; i++) { b[i] = Q6_V_lo_W(w[i]); b[i + 4u] = Q6_V_hi_W(w[i]); } /* b[0], b[1]: pieces 0 and 1 of the even and of the odd pools; b[4], b[5]: 2 and 3; b[2], b[3]: 4 and 5; b[6], b[7]: 6 and 7 */
            #pragma unroll
            for (uint32_t i = 0; i < 4u; i++) { const uint32_t x = i % 2u * 4u + i / 2u * 2u; w[i] = Q6_W_vshuff_VVR(b[x + 1u], b[x], -16); }
            #pragma unroll
            for (uint32_t i = 0; i < 4u; i++) { Q6_vmem_QRIV(at, p + 2u * i, Q6_V_lo_W(w[i])); Q6_vmem_QRIV(at, p + 2u * i + 1u, Q6_V_hi_W(w[i])); } } }
    HVX_Vector *bank = (HVX_Vector *)AI(o, AI_KB + tile * 256u); Q6_vmem_QRIV(at, bank, bk[0]); Q6_vmem_QRIV(at, bank + 1, bk[1]);
}
/* the rows of group g, keys and values, on their way to s: the number of transfers, or -41 */
static int ai_load(const struct sc3_ppa *o, dma_ring *r, uint32_t tid, uint32_t s, uint32_t g) { const int a = list_load(o, r, ai_slot(o, tid, s), g, 0u), b = a < 0 ? a : list_load(o, r, ai_slot(o, tid, s) + 9216u, g, 1u); return b < 0 ? b : a + b; }
static __attribute__((noinline)) void ai_group( /* its vectors must not add to the stack of the norms, which start from the same function */
    const struct sc3_ppa *o, uint32_t tid, uint32_t s, uint32_t g) { SC3_LOOP_SHIFT SC3_LOOP_SHIFT
    struct plan *p = plan_at(o, o->bt); const uint32_t *w = plan_news(p), tile = PLAN_SLOT(w[p->group[g]]) / 8u; const uint8_t *c = ai_slot(o, tid, s); HVX_Vector *kc = (HVX_Vector *)(o->near + tid * SC3_PPA_NEAR_B), *sc = kc + 64, bk[2]; struct ai_all all = { Q6_V_vzero(), Q6_V_vzero() }; /* sc: their scales, two vectors a slot */ const HVX_VectorPred q16 = Q6_Q_vsetq_R(16); HVX_VectorPred at = Q6_Q_and_QQn(q16, q16); uint32_t n = 0; /* at: none yet */ const uint32_t tk = o->direct ? SC3_KV_K(o->kinds) : SC3_KV_Q8, tv = o->direct ? SC3_KV_V(o->kinds) : SC3_KV_Q8; /* otherwise list_full has made them 8 bits */ const uint32_t t4 = o->table && tk == SC3_KV_Q4 && tv == SC3_KV_Q4, v4 = o->table && tk != SC3_KV_Q4 && tv == SC3_KV_Q4; /* tables: for both, for the values only */
    for (uint32_t x = p->group[g]; x < p->group[g + 1u]; x++) { const uint32_t l = PLAN_SLOT(w[x]) % 8u; if (!(w[x] & PLAN_ZERO)) { if (t4) ai_scales_t4(c + l * 1152u, c + 9216u + l * 1152u, l, sc + 2u * l, &all); else { ai_scales(tk, tv, c + l * 1152u, c + 9216u + l * 1152u, l, sc + 2u * l, &all); if (v4) sc[2u * l] = Q6_V_vor_VV(sc[2u * l], ai_signs(c + 9216u + l * 1152u)); } at = Q6_Q_or_QQ(at, ai_at(l)); n++; } }
    if (!n) return;
    ai_factors(&all);
    for (uint32_t x = p->group[g]; x < p->group[g + 1u]; x++) { const uint32_t l = PLAN_SLOT(w[x]) % 8u; if (w[x] & PLAN_ZERO) continue; const uint8_t *k = c + l * 1152u, *v = k + 9216u;
        if (t4) ai_pool_t4((uint8_t *)(ai_val(o, 0u, tile) + l), k, v, l, kc, sc + 2u * l, &all); else if (v4 && tk == SC3_KV_Q8) ai_pool_q8v4(o, k, v, tile, l, kc, sc + 2u * l, &all); else if (v4) ai_pool_q5v4(o, k, v, tile, l, kc, sc + 2u * l, &all); else if (tk == SC3_KV_Q8 && tv == SC3_KV_Q8) ai_pool_q8(o, k, v, tile, l, kc, sc + 2u * l, &all); else if (tk == SC3_KV_Q4 && tv == SC3_KV_Q4) ai_pool_q4(o, k, v, tile, l, kc, sc + 2u * l, &all); else ai_pool_any(o, tk, tv, k, v, tile, l, kc, sc + 2u * l, &all); }
    bk[0] = all.b0; bk[1] = Q6_Vw_vsub_VwVw(all.zero, Q6_Vw_vasl_VwR(all.sum, 7)); ai_keys(o, tile, kc, bk, at);
}
static void ai_query(const struct sc3_ppa *o, uint32_t h) {
    uint8_t *t = AI(o, AI_QT + h * 8u * TILE); const uint32_t n = plan_at(o, o->bt)->n, hh = o->kv * 8u + h; const uint16_t *tok = plan_at(o, o->bt)->tok; const __fp16 *qn = o->qn + hh * o->qh; const uint32_t qs = o->qs; const HVX_Vector f = Q6_Vh_vsplat_R((AI_Q + 15) << 10), da = CV(turn_a[0]), db = CV(turn_b[0]);
    const uint32_t box = rows_ahead(qn, qs, tok, 0u, n, 6u);
    for (uint32_t r = 0; r < n; r += 2u) { const HVX_Vector *a = (const HVX_Vector *)(qn + (size_t)tok[r] * qs), *b = r + 1u < n ? (const HVX_Vector *)(qn + (size_t)tok[r + 1u] * qs) : a; if (!box && r + 6u < n) near_rows(qn, qs, tok, r + 6u, le(n, r + 8u));
        for (uint32_t j = 0; j < 4u; j++) { HVX_Vector *d = (HVX_Vector *)(t + j * 2u * TILE) + r / 2u; const HVX_VectorPair w = Q6_W_vshuff_VVR(Q6_V_vrdelta_VV(Q6_V_vdelta_VV(to16(b[j], f), da), db), Q6_V_vrdelta_VV(Q6_V_vdelta_VV(to16(a[j], f), da), db), -64); d[0] = Q6_V_lo_W(w); d[16] = Q6_V_hi_W(w); } }
}
static const uint16_t ai_bit[64] __attribute__((aligned(128))) = {
#define B4(k) 1u << (k), 1u << (k), 2u << (k), 2u << (k), 4u << (k), 4u << (k), 8u << (k), 8u << (k)
    B4(0), B4(4), B4(8), B4(12), B4(0), B4(4), B4(8), B4(12) };
static void ai_masks(const struct sc3_ppa *o, uint32_t q) { /* the rows tokens 2 q and 2 q + 1 of the block see */
    struct plan *p = plan_at(o, o->bt); const uint32_t i = 2u * q, nt = p->words; if (i >= p->n) return;
    const uint32_t *b0 = plan_bits(p, i), *b1 = i + 1u < p->n ? b0 + nt : b0; HVX_Vector *m = (HVX_Vector *)AI(o, AI_MASK) + q * SC3_PPL_ST_I; const HVX_Vector bit = CV(ai_bit), z = Q6_V_vzero(); const HVX_VectorPred low = Q6_Q_vsetq_R(64);
    for (uint32_t t = 0; t < nt; t++) { const uint32_t a = b0[t], b = b1[t]; const HVX_Vector x = Q6_V_vmux_QVV(low, Q6_V_vsplat_R((int32_t)((a & 0xFFFFu) | b << 16)), Q6_V_vsplat_R((int32_t)(a >> 16 | (b & 0xFFFF0000u)))); m[t] = Q6_V_vand_QR(Q6_Q_vcmp_gt_VuhVuh(Q6_V_vand_VV(x, bit), z), -1); }
}
/* the scores of two tokens to weights, at most 32,768, as an activation: 2^-(y / 256) with y at most 4,096, where the shift by 16 counts as -16 and leaves 0 */
static int ai_soft1(const struct sc3_ppa *o, uint32_t tid, uint32_t h, uint32_t q) {
    struct plan *p = plan_at(o, o->bt); const uint32_t nt = p->words; if (2u * q >= p->n) return 1;
    HVX_Vector *restrict v = (HVX_Vector *)ai_sc(o, h) + q, top = Q6_V_vzero(); const HVX_Vector *restrict m = (const HVX_Vector *)AI(o, AI_MASK) + q * SC3_PPL_ST_I; HVX_Vector *restrict w = (HVX_Vector *)(o->near + tid * SC3_PPA_NEAR_B); /* the scores that count, for the second pass: from VTCM both would be slow, as HMX is busy there */
#define H(x) Q6_Vh_vsplat_R(x)
    const uint32_t n4 = nt & ~3u; { HVX_Vector a[4] = { top, top, top, top }; /* four tiles at a time, here and below: every step waits for the one before, so one tile alone leaves the thread idle two thirds of the time */
        for (uint32_t t = 0; t < n4; t += 4u)
            #pragma unroll
            for (uint32_t k = 0; k < 4u; k++) a[k] = Q6_Vuh_vmax_VuhVuh(a[k], w[t + k] = Q6_V_vand_VV(v[16u * (t + k)], m[t + k]));
        for (uint32_t t = n4; t < nt; t++) a[0] = Q6_Vuh_vmax_VuhVuh(a[0], w[t] = Q6_V_vand_VV(v[16u * t], m[t]));
        top = Q6_Vuh_vmax_VuhVuh(Q6_Vuh_vmax_VuhVuh(a[0], a[1]), Q6_Vuh_vmax_VuhVuh(a[2], a[3])); }
    for (int r = 64; r >= 4; r >>= 1) top = Q6_Vuh_vmax_VuhVuh(top, Q6_V_vror_VR(top, r));
    const uint32_t tb = (uint32_t)Q6_R_vextract_VR(top, 0); if ((tb & 0xFFFFu) < 4096u || tb >> 16 < 4096u || (tb & 0xFFFFu) == 0xFFFFu || tb >> 16 == 0xFFFFu) return -55; /* out of the range the norms allow */
    const HVX_Vector lim = H(4096), c3 = H(2588), c2 = H(15126), c1 = H((int16_t)45305), c0 = H((int16_t)65531), z = Q6_V_vzero();
    for (uint32_t t = 0; t < n4; t += 4u) { HVX_Vector y[4], f[4], x[4];
#define FOUR _Pragma("unroll") for (uint32_t k = 0; k < 4u; k++)
        FOUR y[k] = Q6_Vuh_vmin_VuhVuh(Q6_Vh_vsub_VhVh(top, w[t + k]), lim);
        FOUR { f[k] = Q6_Vh_vasl_VhR(y[k], 8); y[k] = Q6_Vuh_vlsr_VuhR(y[k], 8); }
        FOUR x[k] = Q6_Vh_vsub_VhVh(c2, Q6_Vuh_vmpy_VuhVuh_rs16(f[k], c3));
        FOUR x[k] = Q6_Vh_vsub_VhVh(c1, Q6_Vuh_vmpy_VuhVuh_rs16(f[k], x[k]));
        FOUR x[k] = Q6_Vh_vsub_VhVh(c0, Q6_Vuh_vmpy_VuhVuh_rs16(f[k], x[k]));
        FOUR x[k] = Q6_Vuh_vavg_VuhVuh_rnd(Q6_Vh_vlsr_VhVh(x[k], y[k]), z);
        FOUR v[16u * (t + k)] = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(x[k]));
#undef FOUR
    }
    for (uint32_t t = n4; t < nt; t++) { const HVX_Vector y = Q6_Vuh_vmin_VuhVuh(Q6_Vh_vsub_VhVh(top, w[t]), lim), f = Q6_Vh_vasl_VhR(y, 8);
        const HVX_Vector c = Q6_Vh_vsub_VhVh(c2, Q6_Vuh_vmpy_VuhVuh_rs16(f, c3)), b = Q6_Vh_vsub_VhVh(c1, Q6_Vuh_vmpy_VuhVuh_rs16(f, c)), e = Q6_Vh_vsub_VhVh(c0, Q6_Vuh_vmpy_VuhVuh_rs16(f, b));
        v[16u * t] = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(Q6_Vuh_vavg_VuhVuh_rnd(Q6_Vh_vlsr_VhVh(e, Q6_Vuh_vlsr_VuhR(y, 8)), z))); }
#undef H
    return 1;
}
/* Two rows q and q + 1 (SC3_PP_SOFT_TWO). The first pass only loads and compares, the second only calculates, and each leaves the thread idle where the other would work: so the second row's
 * maximum is found in the same loop that makes the first row's weights. w holds the first row's scores where the loop has not been and the second's where it has. The same bytes */
INL int ai_top(const HVX_Vector a[4], HVX_Vector *top) { HVX_Vector t = Q6_Vuh_vmax_VuhVuh(Q6_Vuh_vmax_VuhVuh(a[0], a[1]), Q6_Vuh_vmax_VuhVuh(a[2], a[3])); for (int r = 64; r >= 4; r >>= 1) t = Q6_Vuh_vmax_VuhVuh(t, Q6_V_vror_VR(t, r));
    const uint32_t b = (uint32_t)Q6_R_vextract_VR(t, 0); *top = t; return (b & 0xFFFFu) < 4096u || b >> 16 < 4096u || (b & 0xFFFFu) == 0xFFFFu || b >> 16 == 0xFFFFu; }
INL HVX_Vector ai_exp1(HVX_Vector top, HVX_Vector s) { const HVX_Vector y = Q6_Vuh_vmin_VuhVuh(Q6_Vh_vsub_VhVh(top, s), Q6_Vh_vsplat_R(4096)), f = Q6_Vh_vasl_VhR(y, 8), c = Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(15126), Q6_Vuh_vmpy_VuhVuh_rs16(f, Q6_Vh_vsplat_R(2588)));
    const HVX_Vector b = Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R((int16_t)45305), Q6_Vuh_vmpy_VuhVuh_rs16(f, c)), e = Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R((int16_t)65531), Q6_Vuh_vmpy_VuhVuh_rs16(f, b));
    return Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(Q6_Vuh_vavg_VuhVuh_rnd(Q6_Vh_vlsr_VhVh(e, Q6_Vuh_vlsr_VuhR(y, 8)), Q6_V_vzero()))); }
static int ai_soft2(const struct sc3_ppa *o, uint32_t tid, uint32_t h, uint32_t q) {
    struct plan *p = plan_at(o, o->bt); const uint32_t nt = p->words, n4 = nt & ~3u; if (2u * q >= p->n) return 1; if (2u * q + 2u >= p->n) return ai_soft1(o, tid, h, q);
    HVX_Vector *restrict v = (HVX_Vector *)ai_sc(o, h) + q, *restrict v2 = v + 1, *restrict w = (HVX_Vector *)(o->near + tid * SC3_PPA_NEAR_B); const HVX_Vector *restrict m = (const HVX_Vector *)AI(o, AI_MASK) + q * SC3_PPL_ST_I, *restrict m2 = m + SC3_PPL_ST_I, zero = Q6_V_vzero();
    HVX_Vector a[4] = { zero, zero, zero, zero }, b[4] = { zero, zero, zero, zero }, top, top2;
#define FOUR _Pragma("unroll") for (uint32_t k = 0; k < 4u; k++)
    for (uint32_t t = 0; t < n4; t += 4u) { HVX_Vector s[4], n[4]; FOUR s[k] = v[16u * (t + k)]; FOUR n[k] = m[t + k]; FOUR s[k] = Q6_V_vand_VV(s[k], n[k]); FOUR a[k] = Q6_Vuh_vmax_VuhVuh(a[k], s[k]); FOUR w[t + k] = s[k]; }
    for (uint32_t t = n4; t < nt; t++) a[0] = Q6_Vuh_vmax_VuhVuh(a[0], w[t] = Q6_V_vand_VV(v[16u * t], m[t]));
    if (ai_top(a, &top)) return -55;
    const HVX_Vector lim = Q6_Vh_vsplat_R(4096), c3 = Q6_Vh_vsplat_R(2588), c2 = Q6_Vh_vsplat_R(15126), c1 = Q6_Vh_vsplat_R((int16_t)45305), c0 = Q6_Vh_vsplat_R((int16_t)65531);
    for (uint32_t t = 0; t < n4; t += 4u) { HVX_Vector y[4], f[4], x[4], s[4], n[4];
        FOUR y[k] = w[t + k];
        FOUR s[k] = v2[16u * (t + k)];
        FOUR y[k] = Q6_Vuh_vmin_VuhVuh(Q6_Vh_vsub_VhVh(top, y[k]), lim);
        FOUR n[k] = m2[t + k];
        FOUR { f[k] = Q6_Vh_vasl_VhR(y[k], 8); y[k] = Q6_Vuh_vlsr_VuhR(y[k], 8); }
        FOUR s[k] = Q6_V_vand_VV(s[k], n[k]);
        FOUR x[k] = Q6_Vh_vsub_VhVh(c2, Q6_Vuh_vmpy_VuhVuh_rs16(f[k], c3));
        FOUR w[t + k] = s[k];
        FOUR x[k] = Q6_Vh_vsub_VhVh(c1, Q6_Vuh_vmpy_VuhVuh_rs16(f[k], x[k]));
        FOUR b[k] = Q6_Vuh_vmax_VuhVuh(b[k], s[k]);
        FOUR x[k] = Q6_Vh_vsub_VhVh(c0, Q6_Vuh_vmpy_VuhVuh_rs16(f[k], x[k]));
        FOUR x[k] = Q6_Vuh_vavg_VuhVuh_rnd(Q6_Vh_vlsr_VhVh(x[k], y[k]), zero);
        FOUR v[16u * (t + k)] = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(x[k])); }
    for (uint32_t t = n4; t < nt; t++) { v[16u * t] = ai_exp1(top, w[t]); b[0] = Q6_Vuh_vmax_VuhVuh(b[0], w[t] = Q6_V_vand_VV(v2[16u * t], m2[t])); }
    if (ai_top(b, &top2)) return -55;
    for (uint32_t t = 0; t < n4; t += 4u) { HVX_Vector y[4], f[4], x[4];
        FOUR y[k] = Q6_Vuh_vmin_VuhVuh(Q6_Vh_vsub_VhVh(top2, w[t + k]), lim);
        FOUR { f[k] = Q6_Vh_vasl_VhR(y[k], 8); y[k] = Q6_Vuh_vlsr_VuhR(y[k], 8); }
        FOUR x[k] = Q6_Vh_vsub_VhVh(c2, Q6_Vuh_vmpy_VuhVuh_rs16(f[k], c3));
        FOUR x[k] = Q6_Vh_vsub_VhVh(c1, Q6_Vuh_vmpy_VuhVuh_rs16(f[k], x[k]));
        FOUR x[k] = Q6_Vh_vsub_VhVh(c0, Q6_Vuh_vmpy_VuhVuh_rs16(f[k], x[k]));
        FOUR x[k] = Q6_Vuh_vavg_VuhVuh_rnd(Q6_Vh_vlsr_VhVh(x[k], y[k]), zero);
        FOUR v2[16u * (t + k)] = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(x[k])); }
#undef FOUR
    for (uint32_t t = n4; t < nt; t++) v2[16u * t] = ai_exp1(top2, w[t]);
    return 1;
}
/* part q of 16 of head h: one pair of tokens, or two pairs and nothing for the last 8 parts */
static int ai_soft(const struct sc3_ppa *o, uint32_t tid, uint32_t h, uint32_t q) { return !o->two ? ai_soft1(o, tid, h, q) : q < 8u ? ai_soft2(o, tid, h, 2u * q) : 1; }
/* rows r to e - 1 (r even) of head h: sums divided by the softmax's own sum, times the sigmoid of the gate */
static void ai_gate(const struct sc3_ppa *o, uint32_t h, uint32_t r, uint32_t e) {
    const uint32_t hh = o->kv * 8u + h; const uint8_t *ot = AI(o, AI_OT + h * 20u * TILE); const HVX_Vector *gt = (const HVX_Vector *)AI(o, AI_GATE), sgn = Q6_Vh_vsplat_R(0x8000), t2 = Q6_Vh_vsub_VhVh(Q6_V_vzero(), gt[2]);
    const uint16_t *tok = plan_at(o, o->bt)->tok; const __fp16 *g0 = o->qg + hh * 512u + 256u; __fp16 *d0 = o->gated + hh * 256u; if (r < e) rows_ahead(g0, 8192u, tok, r, e, 32u);
    for (; r < e; r += 2u) { const __fp16 *g = g0 + (size_t)tok[r] * 8192u, *g1 = r + 1u < e ? g0 + (size_t)tok[r + 1u] * 8192u : g; __fp16 *d = d0 + (size_t)tok[r] * 4096u, *d1 = r + 1u < e ? d0 + (size_t)tok[r + 1u] * 4096u : d; const HVX_Vector *t = (const HVX_Vector *)ot + r / 2u; HVX_Vector far = Q6_V_vzero(); const uint32_t two = r + 1u < e; uint16_t s[64] __attribute__((aligned(128)));
        #pragma unroll
        for (uint32_t j = 0; j < 8u; j++) far = Q6_Vuh_vmax_VuhVuh(far, Q6_Vuh_vabsdiff_VuhVuh(t[32u * j], sgn));
        for (int z = 64; z >= 4; z >>= 1) far = Q6_Vuh_vmax_VuhVuh(far, Q6_V_vror_VR(far, z));
        const uint32_t fb = (uint32_t)Q6_R_vextract_VR(far, 0), lv = (fb & 0xFFFFu) > 32760u || (two && fb >> 16 > 32760u); *(HVX_Vector *)s = t[32u * 8u]; HVX_Vector fac[2];
        for (uint32_t k = 0; k <= two; k++) { float x[3]; for (uint32_t i = 0; i < 3u; i++) { uint32_t j = 0; while (j < 7u && s[2u * (4u * j + i) + k] > 65000u) j++; x[i] = (float)((uint32_t)s[2u * (4u * j + i) + k] << ai_sh[j]); }
            fac[k] = QF(fl((float)(1u << (lv ? AI_COARSE : AI_FINE)) * 256.0f / (x[0] * 16384.0f + x[1] * 128.0f + x[2]))); } /* 256 = 2^20 2^(AI_L0 / 256): the digits' unit */
        for (uint32_t j = 0; j < 4u; j += 2u) { HVX_Vector a[2], b[2]; gate_two(a, (const HVX_Vector *)g + j, gt, t2); if (two) gate_two(b, (const HVX_Vector *)g1 + j, gt, t2);
            #pragma unroll
            for (uint32_t k = 0; k < 2u; k++) { const HVX_VectorPair w = Q6_W_vdeal_VVR(t[64u * (j + k) + 32u + 16u * lv], t[64u * (j + k) + 16u * lv], -2);
                { const HVX_VectorPair p = HMUL(Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(Q6_V_lo_W(w), sgn)), a[k]); ((HVX_Vector *)d)[j + k] = HF(QMUL(Q6_V_hi_W(p), fac[0]), QMUL(Q6_V_lo_W(p), fac[0])); }
                if (two) { const HVX_VectorPair p = HMUL(Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(Q6_V_hi_W(w), sgn)), b[k]); ((HVX_Vector *)d1)[j + k] = HF(QMUL(Q6_V_hi_W(p), fac[1]), QMUL(Q6_V_lo_W(p), fac[1])); } } } }
}
static void ai_banks(const struct sc3_ppa *o) { /* once a layer: the banks of the sums and the gate's table */
    uint32_t *b = (uint32_t *)AI(o, AI_VB), w[64] __attribute__((aligned(128)));
    for (uint32_t s = 0; s < 10u; s++) for (uint32_t c = 0; c < 2u; c++, b += 64) { for (uint32_t j = 0; j < 32u; j++) { const uint32_t n = s < 8u ? c ? AI_COARSE : AI_FINE : ai_sh[j / 4u]; w[j] = (24u - n) << 10; w[32u + j] = (s < 8u ? 128u << n : 0u) + (n > 8u ? 1u << (n - 9u) : 0u); }
        ((HVX_Vector *)b)[0] = ((HVX_Vector *)w)[0]; ((HVX_Vector *)b)[1] = ((HVX_Vector *)w)[1]; }
    gate_table(AI(o, AI_GATE));
}
#ifndef SC3_PPM_SOFT_HMX
/* a row of kt tiles times pairs of strips wstep apart, each strip's results with two banks */
static void hmx_twice(uint8_t *out, const uint8_t *act, const uint8_t *wgt, uint32_t wstep, const uint8_t *bank, uint32_t pairs, uint32_t kt) {
    const uint32_t loops = kt / 32u, rem = kt % 32u, rng = rem ? TILE * rem - 1u : 0u; asm volatile("mxclracc" ::: "memory");
    for (uint32_t n = 0; n < pairs; n++, wgt += wstep, bank += 1024u) { const uint8_t *a = act, *w = wgt;
        BANKS(for (uint32_t i = 0; i < 4u; i++) asm volatile("bias = mxmem2(%0)" :: "r"((uint32_t)(uintptr_t)(bank + i * 256u) | i) : "memory");)
        for (uint32_t l = 0; l < loops; l++, a += 65536u, w += 65536u) asm volatile("{ activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %1):deep }" :: "r"(a), "r"(65535u), "r"(w) : "memory");
        if (rem) asm volatile("{ activation.ub = mxmem(%0, %1):deep:cm\n weight.b = mxmem(%2, %1):deep }" :: "r"(a), "r"(rng), "r"(w) : "memory");
        for (uint32_t i = 0; i < 4u; i++, out += TILE) { BANK(bank + i * 256u, i); asm volatile("cvt.uh = acc(%0):2x1" :: "r"(1u << 15 | i << 12 | (~i & 1u)) : "memory"); asm volatile("mxmem(%0, %1) = cvt" :: "r"(out), "r"(0u) : "memory"); } }
    asm volatile("syncht" ::: "memory");
}
#else
void hmx_twice(uint8_t *out, const uint8_t *act, const uint8_t *wgt, uint32_t wstep, const uint8_t *bank, uint32_t pairs, uint32_t kt); /* the simulator's stand-in */
#endif
static void ai_scores(const struct sc3_ppa *o, uint32_t h) { hmx_int(ai_sc(o, h), AI(o, AI_QT + h * 8u * TILE), AI(o, AI_KEY), AI(o, AI_KB), 1u, (plan_at(o, o->bt)->words + 1u) & ~1u, 8u); }
static void ai_sums(const struct sc3_ppa *o, uint32_t h) { hmx_twice(AI(o, AI_OT + h * 20u * TILE), ai_sc(o, h), AI(o, AI_VAL), AI_TB, AI(o, AI_VB), 5u, plan_at(o, o->bt)->words); }
