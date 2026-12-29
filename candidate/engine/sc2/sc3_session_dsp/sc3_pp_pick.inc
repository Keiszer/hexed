/* Included by sc3_pp_ie.c (SC3_PPE_PICK_HMX): the choice of rows for a prompt batch with the scores from HMX. For each portion of the pooled keys
 *   IDX_HK      its keys as weight tiles: 32 pools as outputs, 128 dimensions as inputs, straight from the plain rows
 *               The list of a token is in order for one portion only; attention reads it as a set, and the caller puts the last token's in order
 *   IDX_HSCORE  units of 32 tokens: the queries as tiles, four products (one a head) on HMX, then two tokens at a time on the vector threads: the sum of the
 *               heads' products above 0, and the pools that may be among the token's best 512 join its candidates
 * Scores in half precision are off by at most 0.016 on real inputs (ten layers, 2026-12-24). A token keeps all candidates within a band below its 512th best; when it
 * has seen all its pools, those near the limit get their exact scores (sc3_qsa8_exact), so its list is the one of the one-token step. More candidates than fit: -65, and
 * the caller chooses the other way (IDX_PW, IDX_PICK).
 * Before that, keys and queries of the whole batch: IDX_HW both matrices (plain rows of BF16) as weight tiles, IDX_HMAT their products with units of 32 tokens. In half
 * precision, so in the last bit they are not always those of the one-token step.
 * Vector threads take tasks from one list: the queries of unit j, then the 16 pairs of unit j - LAG. A task only waits for tasks taken earlier. */
#define HK_TILES(o)  ((o)->vtcm)
#define HK_UNIT(o, j) ((o)->vtcm + SC3_PPE_HP_UNIT + (size_t)((j) % SC3_PPE_HP_RING) * (4u * SC3_PPE_HP_HEAD + 32768u)) /* [4][blocks] tiles of scores, then [4][4] tiles of queries */
#define HK_LAG 2u
_Static_assert(HK_LAG < SC3_PPE_HP_RING && SC3_PPE_HP_POOLS % 512u == 0u && SC3_PPE_HP_UNIT + SC3_PPE_HP_RING * (4u * SC3_PPE_HP_HEAD + 32768u) <= SC3_PPE_HP_BIAS && SC3_PPE_HP_VTCM <= 0x800000u, "scores on HMX");
struct cand { uint32_t n, limit; int32_t floor; uint32_t pad[29]; int16_t s[SC3_PPE_HP_CAND]; uint32_t p[SC3_PPE_HP_CAND]; }; /* pools rising, their scores' bits; limit: the 512th best was at least this; floor: every score above it is in */
_Static_assert(SC3_PPE_HP_CAND / 64u * 264u <= (SC3_QSA8_NEAR + 32u) * 4u, "room for the marks of the candidates");
_Static_assert(sizeof(struct cand) == SC3_PPE_HP_CAND_B && SC3_PPE_HP_CAND % 64u == 0u && SC3_PPE_HP_CAND >= 2048u && SC3_PPE_HP_CAND < SC3_QSA8_NEAR, "candidates");
/* Portion p of P has every Pth block of 32 pools, from block p on. So the first one is a fair sample of all, and the limit found there holds for the others: with pools that follow one
 * another the limit would rise from portion to portion, and at 80,000 tokens four times as many candidates would come and go. Of the first np pools it has: */
INL uint32_t portion(const struct sc3_ppe *o, uint32_t np) { const uint32_t P = o->ways, p = o->base / SC3_PPE_HP_POOLS, G = np / 32u; return (G > p ? (G - p + P - 1u) / P * 32u : 0u) + (G % P == p ? np % 32u : 0u); }
INL uint32_t seen(const struct sc3_ppe *o, uint32_t t) { return t < o->t0 || t >= o->M || (o->round && !o->lost[t]) ? 0u : portion(o, (o->pos + t + 1u) / 4u); } /* pools of the portion that token t sees */
static void hk_keys(const struct sc3_ppe *o, uint32_t b, uint32_t n) { /* 32 pools */
    const uint16_t *r = o->pools + (size_t)(b * o->ways + o->base / SC3_PPE_HP_POOLS) * 4096u; HVX_Vector *k = (HVX_Vector *)(HK_TILES(o) + (size_t)b * 4u * TILE); l2f(r, 128u, 128u, 64u);
    for (uint32_t i = 0; i < 32u; i++) for (uint32_t j = 0; j < 2u; j++) k[32u * j + i] = b * 32u + i < n ? ((const HVX_Vector *)(r + (size_t)i * 128u))[j] : Q6_V_vzero();
    flip32(k); flip32(k + 32);
}
#if SC3_PPE_INTS
/* Scores as whole numbers (o->ints), for the choice by levels. Keys: the 8-bit blocks of the one-token step, which lie as HMX wants its weights: vector i has inputs 4 i to 4 i + 3 of all 32 pools. A pool's
 * step goes into the scale of its output, so all results have one unit; what is below 0 comes out as 0, which is just what the sum over the heads wants. Queries: x g in 16 bits, g a token's own, as its
 * limits are, and as large as it can be with the sum of the four heads below 2^15 whatever the keys are: a pool's key is no longer than sqrt(128) max |k_norm|, 1.1 times that when rounded to 8 bits */
#define HQ_G 0x1p-5f /* key_unit times max |k_norm|: the queries' numbers are then some 2,000, the largest below 2^15 */
#define HQ_TOP (32767.f / (2.f * 1.1f * 11.3137085f * HQ_G)) /* g times the query's length at most; 2: the sum of the four heads' lengths is at most twice the whole one */
#define HQ_OF(o, t) ((HVX_Vector *)((o)->q + (size_t)(o)->M * 512u) + (size_t)(t) * 8u) /* where IDX_PICK would keep its scores: 1,024 bytes a token, for each head 2 x 64 numbers as their bytes lie in the tiles */
#define HK_BANKS(o) ((o)->vtcm + SC3_PPE_HP_POOLS / 32u * 4096u) /* behind the keys, which take half the room of those in half precision */
_Static_assert(SC3_PPE_HP_POOLS / 32u * (4096u + 256u) <= SC3_PPE_HP_UNIT && SC3_PPE_HP_POOLS % 64u == 0u && SC3_QSA8_BYTES == 33u * 128u, "8-bit keys and banks");
INL uint32_t hk_ints(const struct sc3_ppe *o) { return o->ints && !o->round; } /* the second round is for few tokens, and goes the old way */
float sc3_ppe_key_unit(const float *k_norm) { float top = 0; for (uint32_t i = 0; i < 128u; i++) { const float a = __builtin_fabsf(k_norm[i]); if (bad(a)) return 0; if (a > top) top = a; } return top > 0x1p-20f ? HQ_G / top : 0; }
int sc3_ppe_query16(const struct sc3_ppe *o, uint32_t t) {
    const HVX_Vector *q = (const HVX_Vector *)(o->q + (size_t)t * 512u), mag = Q6_V_vsplat_R(0x7FFFFFFF); HVX_Vector *d = HQ_OF(o, t), top = Q6_V_vzero(), a = QF(top), b = a;
    #pragma unroll
    for (uint32_t i = 0; i < 16u; i += 2u) { a = QADD(a, Q6_Vqf32_vmpy_VsfVsf(q[i], q[i])); b = QADD(b, Q6_Vqf32_vmpy_VsfVsf(q[i + 1u], q[i + 1u])); top = Q6_Vw_vmax_VwVw(top, Q6_Vw_vmax_VwVw(Q6_V_vand_VV(q[i], mag), Q6_V_vand_VV(q[i + 1u], mag))); }
    for (int r = 64; r >= 4; r >>= 1) top = Q6_Vw_vmax_VwVw(top, Q6_V_vror_VR(top, r));
    float m, l = vsum(SF(QADD(a, b))); { const int32_t i = Q6_R_vextract_VR(top, 0); memcpy(&m, &i, 4); } if (bad(m) || bad(l)) return -55;
    l = __builtin_sqrtf(l); float g = m * HQ_TOP > l * 32000.f ? 32000.f / m : l > 0x1p-40f ? HQ_TOP / l : 0; const HVX_Vector f = fl(g), sg = SGN16;
    #pragma unroll
    for (uint32_t i = 0; i < 8u; i++) d[i] = bytes_to(Q6_V_vxor_VV(Q6_Vh_vcvt_Vhf(pack(MUL(q[2u * i], f), MUL(q[2u * i + 1u], f))), sg), 0u);
    return 0;
}
static void hk_keys8(const struct sc3_ppe *o, uint32_t b, uint32_t n) { /* 32 pools and their bank. Pools from n on have whatever is there: nobody looks at their scores */
    const uint32_t P = o->ways; const HVX_Vector *r = (const HVX_Vector *)(o->k8 + (size_t)(b * P + o->base / SC3_PPE_HP_POOLS) * SC3_QSA8_BYTES), one = Q6_Vb_vsplat_R(1); HVX_Vector *k = (HVX_Vector *)(HK_TILES(o) + (size_t)(b / 2u) * 8192u + (b % 2u) * 1024u), *bank = (HVX_Vector *)(HK_BANKS(o) + (size_t)b * 256u), sum = Q6_V_vzero();
    if ((b + 7u) * 32u < n) l2f((const uint8_t *)r + (size_t)(7u * P) * SC3_QSA8_BYTES, 128u, 128u, 33u); /* the block this thread is likely to have next */
    #pragma unroll
    for (uint32_t d = 0; d < 4u; d++) for (uint32_t i = 0; i < 8u; i++) { const HVX_Vector v = r[8u * d + i]; k[16u * d + i] = v; sum = Q6_Vw_vrmpyacc_VwVbVb(sum, v, one); }
    const HVX_Vector s = Q6_Vsf_vfmax_VsfVsf(MUL(r[32], fl(o->key_unit)), fl(0x1p-22f)); /* to the scale word: an exponent and ten bits, rounded */
    bank[0] = Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(s, Q6_V_vsplat_R(4096)), 13), Q6_V_vsplat_R(103 << 10)); bank[1] = Q6_Vw_vsub_VwVw(Q6_V_vzero(), Q6_Vw_vasl_VwR(sum, 7)); /* the inputs' 2^15 taken out */
}
static void hk_queries8(const struct sc3_ppe *o, uint32_t j) {
    static const uint8_t none[1024] __attribute__((aligned(128))) = { 0 }; const uint32_t a = (o->t0 / 32u + j) * 32u; HVX_Vector *t = (HVX_Vector *)(HK_UNIT(o, j) + 4u * SC3_PPE_HP_HEAD);
    { const uint32_t f = j ? a + 32u : a, n = f < o->M ? o->M - f : 0u, w = j ? 32u : 64u; if (n) l2f(HQ_OF(o, f), 1024u, 1024u, n < w ? n : w); }
    for (uint32_t r = 0; r < 32u; r += 2u) { const uint32_t v = a + r; const HVX_Vector *x = seen(o, v) ? HQ_OF(o, v) : (const HVX_Vector *)none, *y = seen(o, v + 1u) ? HQ_OF(o, v + 1u) : (const HVX_Vector *)none;
        #pragma unroll
        for (uint32_t i = 0; i < 8u; i++) { const HVX_VectorPair w = Q6_W_vshuff_VVR(y[i], x[i], -64); t[32u * i + r / 2u] = Q6_V_lo_W(w); t[32u * i + 16u + r / 2u] = Q6_V_hi_W(w); } }
}
#else
#define hk_ints(o) 0u
#endif
static void hk_block(const struct sc3_ppe *o, uint32_t b, uint32_t n) {
#if SC3_PPE_INTS
    if (hk_ints(o)) { hk_keys8(o, b, n); return; }
#endif
    hk_keys(o, b, n);
}
static int hk_queries(const struct sc3_ppe *o, uint32_t j) { /* 0, or -55 */
#if SC3_PPE_INTS
    if (hk_ints(o)) { hk_queries8(o, j); return 0; }
#endif
    const uint32_t a = (o->t0 / 32u + j) * 32u; HVX_Vector *t = (HVX_Vector *)(HK_UNIT(o, j) + 4u * SC3_PPE_HP_HEAD); HVX_Vector top = Q6_V_vzero(); const HVX_Vector mag = Q6_Vh_vsplat_R(0x7FFF);
    { const uint32_t f = j ? a + 32u : a, n = f < o->M ? o->M - f : 0u; if (n) l2f(o->q + (size_t)f * 512u, 2048u, 2048u, n < (j ? 32u : 64u) ? n : j ? 32u : 64u); } /* the next unit's: 8 MB of queries come from memory for every portion */
    for (uint32_t r = 0; r < 32u; r += 2u) { HVX_Vector h[2][8];
        for (uint32_t x = 0; x < 2u; x++) { const uint32_t v = a + r + x; const HVX_Vector *q = (const HVX_Vector *)(o->q + (size_t)v * 512u);
            for (uint32_t i = 0; i < 8u; i++) { h[x][i] = seen(o, v) ? pack(q[2u * i], q[2u * i + 1u]) : Q6_V_vzero(); top = Q6_Vh_vmax_VhVh(top, Q6_V_vand_VV(h[x][i], mag)); } }
        for (uint32_t i = 0; i < 8u; i++) { const HVX_VectorPair w = Q6_W_vshuff_VVR(h[1][i], h[0][i], -2); t[32u * i + r / 2u] = Q6_V_lo_W(w); t[32u * i + 16u + r / 2u] = Q6_V_hi_W(w); } }
    for (int r = 64; r >= 2; r >>= 1) top = Q6_Vh_vmax_VhVh(top, Q6_V_vror_VR(top, r));
    return (Q6_R_vextract_VR(top, 0) & 0x7FFF) >= 0x7C00 ? -55 : 0;
}
INL uint32_t hk_blocks(const struct sc3_ppe *o, uint32_t j) { /* those the unit's last token sees */
    const uint32_t a = (o->t0 / 32u + j) * 32u, e = a + 32u < o->M ? a + 32u : o->M; if (o->round) { uint32_t t = a; while (t < e && !o->lost[t]) t++; if (t == e) return 0u; } return (portion(o, (o->pos + e) / 4u) + 31u) / 32u; }
static uint32_t above(const int16_t *s, uint32_t n, int32_t b) { /* how many are > b >= -1; the vectors behind n are padded with -1 */
    const HVX_Vector vb = Q6_Vh_vsplat_R(b), one = Q6_Vh_vsplat_R(1); HVX_Vector a = Q6_V_vzero(); for (uint32_t i = 0; i < (n + 63u) / 64u; i++) { const HVX_Vector v = ((const HVX_Vector *)s)[i]; a = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VhVh(v, vb), a, one); }
    for (int r = 64; r >= 2; r >>= 1) a = Q6_Vh_vadd_VhVh(a, Q6_V_vror_VR(a, r));
    return (uint32_t)Q6_R_vextract_VR(a, 0) & 0xFFFFu;
}
INL float half_of(int32_t b) { __fp16 h; const uint16_t u = (uint16_t)b; memcpy(&h, &u, 2); return (float)h; }
INL int32_t half_bits(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
/* the 512th best score, and the bounds of the band around it. Scores here are without the factor 0.0884; the band is 0.02 + 0.25% of the limit, with it: more than twice what rounding can do (0.010 on real inputs near the limit) */
static int32_t band(struct cand *c, uint32_t quick, int32_t *down, int32_t *up) {
    int32_t a = (int32_t)c->limit, b = 0x7C00; while (a < b) { const int32_t m = (a + b) / 2; if (above(c->s, c->n, m) < 512u) b = m; else a = m + 1; }
    const float l = half_of(a), w = SC3_PPE_HP_BAND * 11.3137085f + .0025f * l; c->limit = (uint32_t)a; if (quick) { *down = *up = a; return a; } *down = l > w ? half_bits(l - w) - 1 : 0; *up = half_bits(l + w) + 1; if (*down < 0) *down = 0; return a;
}
static void padded(struct cand *c) { for (uint32_t i = c->n; i % 64u; i++) c->s[i] = -1; }
/* the score a new pool must exceed */
static int32_t floor_of(struct cand *c, uint32_t quick) { int32_t down, up; if (c->n < 512u) return -1; padded(c); band(c, quick, &down, &up); return down - 1; }
/* the same, and only what may still be among the best 512 stays */
static int32_t prune(struct cand *c, uint32_t quick) {
    const int32_t f = floor_of(c, quick); if (f > c->floor) c->floor = f; uint32_t n = 0; for (uint32_t i = 0; i < c->n; i++) { const int32_t s = c->s[i]; const uint32_t p = c->p[i]; c->s[n] = (int16_t)s; c->p[n] = p; n += s > f; }
    c->n = n; return f;
}
static const uint16_t bit16[64] __attribute__((aligned(128))) = {
#define B8(k) 1u << (k), 2u << (k), 4u << (k), 8u << (k), 16u << (k), 32u << (k), 64u << (k), 128u << (k)
    B8(0), B8(8), B8(0), B8(8), B8(0), B8(8), B8(0), B8(8) };
/* a bit for every half word: 16 of them in half word 0, 16, 32 and 48 */
INL HVX_Vector lanes16(HVX_VectorPred q) { HVX_Vector v = Q6_V_vand_QV(q, *(const HVX_Vector *)bit16); for (int r = 16; r >= 2; r >>= 1) v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, r)); return v; }
INL uint64_t mask64(const uint16_t *h) { return (uint64_t)h[0] | (uint64_t)h[16] << 16 | (uint64_t)h[32] << 32 | (uint64_t)h[48] << 48; }
/* four 16 x 16 bit matrices, a half word a row, transposed */
INL HVX_Vector flip16(HVX_Vector m) {
#define R4(a, b) a, a, a, a, b, b, b, b
    static const uint16_t up_[4][64] __attribute__((aligned(128))) = { /* the rows whose number has bit 8, 4, 2, 1 */
#define Z 0xFFFFu
        { R4(0, 0), R4(Z, Z), R4(0, 0), R4(Z, Z), R4(0, 0), R4(Z, Z), R4(0, 0), R4(Z, Z) }, { R4(0, Z), R4(0, Z), R4(0, Z), R4(0, Z), R4(0, Z), R4(0, Z), R4(0, Z), R4(0, Z) },
#define P4 0, 0, Z, Z, 0, 0, Z, Z
        { P4, P4, P4, P4, P4, P4, P4, P4 },
#define P2 0, Z, 0, Z, 0, Z, 0, Z
        { P2, P2, P2, P2, P2, P2, P2, P2 } };
#undef Z
    static const uint16_t low[4] = { 0x00FF, 0x0F0F, 0x3333, 0x5555 };
    #pragma unroll
    for (uint32_t i = 0; i < 4u; i++) { const int k = 8 >> i; const HVX_Vector l = Q6_Vh_vsplat_R(low[i]), u = *(const HVX_Vector *)up_[i], b = Q6_V_vror_VR(m, 2 * k), a = Q6_V_vror_VR(m, 128 - 2 * k);
        const HVX_Vector e = Q6_V_vor_VV(Q6_V_vand_VV(m, l), Q6_Vh_vasl_VhR(Q6_V_vand_VV(b, l), k)), o = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(a, k), l), Q6_V_vand_VV(m, Q6_V_vnot_V(l))); m = Q6_V_vor_VV(Q6_V_vand_VV(u, o), Q6_V_vand_VV(Q6_V_vnot_V(u), e)); }
    return m;
}
/* a first guess of the score to exceed, from every nth block, up to most of them: about aim pools of all n should. d: two tokens a vector, stride 16 vectors */
static void guess(const HVX_Vector *d, uint32_t blocks, const uint32_t *n, uint32_t aim, uint32_t most, int32_t *fl) { /* n: all pools of the tokens */
    const uint32_t step = (blocks + most - 1u) / most, k = blocks / step; const HVX_Vector one = Q6_Vh_vsplat_R(1);
    int32_t lo[2] = { -1, -1 }, hi[2] = { 0x7C00, 0x7C00 }; uint32_t want[2]; for (uint32_t x = 0; x < 2u; x++) want[x] = n[x] ? aim * k * 32u / n[x] : 0u;
    for (uint32_t i = 0; i < 12u; i++) { const int32_t m0 = (lo[0] + hi[0]) / 2, m1 = (lo[1] + hi[1]) / 2; const HVX_Vector vb = Q6_V_vsplat_R((m0 & 0xFFFF) | m1 << 16); HVX_Vector a = Q6_V_vzero();
        for (uint32_t b = 0; b < k; b++) a = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VhVh(d[16u * step * b], vb), a, one);
        for (int r = 64; r >= 4; r >>= 1) a = Q6_Vh_vadd_VhVh(a, Q6_V_vror_VR(a, r));
        const uint32_t c = (uint32_t)Q6_R_vextract_VR(a, 0); if ((c & 0xFFFFu) >= want[0]) lo[0] = m0; else hi[0] = m0; if (c >> 16 >= want[1]) lo[1] = m1; else hi[1] = m1; }
    for (uint32_t x = 0; x < 2u; x++) fl[x] = lo[x];
}
/* which pools of blocks 0 .. blocks - 1 exceed fl[x]: m[g][x], 512 bits for the 16 blocks from 16 g on. Blocks behind the last are not looked at, their bits are 0 */
typedef struct { uint64_t b[2][8]; } __attribute__((aligned(128))) hits;
static void look(const HVX_Vector *restrict d, uint32_t blocks, const int32_t *fl, hits *restrict to) {
    const HVX_Vector vb = Q6_V_vsplat_R((fl[0] & 0xFFFF) | fl[1] << 16);
    for (uint32_t g = 0; g < (blocks + 15u) / 16u; g++, d += 256) { HVX_Vector m = Q6_V_vzero(); const uint32_t n = blocks - 16u * g;
        if (n >= 16u) {
            #pragma unroll
            for (uint32_t k = 0; k < 16u; k++) m = Q6_V_vandor_VQR(m, Q6_Q_vcmp_gt_VhVh(d[16u * k], vb), (int32_t)((1u << k) * 0x10001u)); } /* bit k of a half word: block k */
        else for (uint32_t k = 0; k < n; k++) m = Q6_V_vandor_VQR(m, Q6_Q_vcmp_gt_VhVh(d[16u * k], vb), (int32_t)((1u << k) * 0x10001u));
        m = flip16(Q6_Vh_vdeal_Vh(m)); /* of either token: for each block its pools 0 to 15, then 16 to 31 */
        const HVX_VectorPair y = Q6_W_vshuff_VVR(Q6_V_vror_VR(m, 32), m, -2); *(HVX_Vector *)(to + g) = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(y), Q6_V_lo_W(y), -64)); } /* the first halves of both */
}
/* the pools that h has for token x join its candidates, rising. Their places come from the bits, their scores from VTCM by vgather, 64 at a time out of 32 blocks: a scalar load from
 * there takes some 130 cycles. The pieces are fetched first and read when all are under way. -65: no room, even with a new limit */
static int join(const struct sc3_ppe *o, const HVX_Vector *d, uint32_t blocks, uint32_t x, int32_t *fl, struct cand *c, uint32_t tid) {
    hits *h = (hits *)sc3_qsa8_room[tid]; uint16_t *at = (uint16_t *)(h + SC3_PPE_HP_POOLS / 512u); HVX_Vector *got = (HVX_Vector *)(o->vtcm + SC3_PPE_HP_GOT) + tid * (SC3_PPE_HP_GOT_B / 128u); const uint32_t Q = (blocks + 31u) / 32u;
    struct { uint16_t q, k; } part[SC3_PPE_HP_POOLS / 1024u + 1u]; uint32_t parts = 0, used = 0, more = 0, q = 0, tight = 0; /* used: vectors of at; more: candidates under way */
    for (;;) { uint32_t k = 0;
        if (q < Q) { uint16_t *a = at + used * 64u;
            for (uint32_t g = 2u * q; g < 2u * q + 2u && g < (blocks + 15u) / 16u; g++) for (uint32_t w = 0; w < 8u; w++) { uint64_t m = h[g].b[x][w]; const uint32_t p = g % 2u * 512u + w * 64u; while (m) { a[k++] = (uint16_t)(p + (uint32_t)__builtin_ctzll(m)); m &= m - 1u; } } }
        const uint32_t full = c->n + more + k + 64u > SC3_PPE_HP_CAND; /* the last vector may reach 63 places too far */
        if (q == Q || full) { uint32_t n = c->n; const HVX_Vector *v = got, *a = (const HVX_Vector *)at;
            for (uint32_t e = 0; e < parts; e++) { const HVX_Vector base = Q6_V_vsplat_R((int)((part[e].q * 32u * o->ways + o->base / SC3_PPE_HP_POOLS) * 32u)); const uint32_t end = n + part[e].k;
                for (uint32_t i = n; i < end; i += 64u) { const HVX_Vector y = *a++; const HVX_VectorPair w = Q6_Wuw_vunpack_Vuh(Q6_Vh_vadd_VhVh(Q6_V_vand_VV(y, Q6_Vh_vsplat_R(31)), Q6_Vh_vmpyi_VhRb(Q6_V_vand_VV(y, Q6_Vh_vsplat_R(0x3E0)), (int)(o->ways * 0x01010101u)))); /* its block, times ways */ HVX_UVector *to = (HVX_UVector *)(c->p + i); *(HVX_UVector *)(c->s + i) = *v++; to[0] = Q6_Vw_vadd_VwVw(Q6_V_lo_W(w), base); to[1] = Q6_Vw_vadd_VwVw(Q6_V_hi_W(w), base); }
                n = end; }
            c->n = n; parts = used = more = 0; if (!full) return 1;
            if (tight) return -65;
            tight = 1u; const int32_t f = prune(c, o->quick); if (f > fl[x]) { fl[x] = f; look(d, blocks, fl, h); } continue; } /* once more */
        tight = 0; const HVX_Vector *a = (const HVX_Vector *)at + used, rows = Q6_Vh_vsplat_R(0x3E0), lane = Q6_Vh_vsplat_R(31), two = Q6_Vh_vsplat_R(2 * (int)x);
        for (uint32_t i = 0; i < (k + 63u) / 64u; i++) Q6_vgather_ARMVh(got + used + i, (int32_t)(uintptr_t)(d + 512u * q), 65535, Q6_V_vor_VV(Q6_V_vor_VV(Q6_Vh_vasl_VhR(Q6_V_vand_VV(a[i], rows), 6), Q6_Vh_vasl_VhR(Q6_V_vand_VV(a[i], lane), 2)), two));
        if (k) { part[parts].q = (uint16_t)q; part[parts++].k = (uint16_t)k; used += (k + 63u) / 64u; more += k; }
        q++; }
}
_Static_assert((SC3_PPE_HP_CAND + (SC3_PPE_HP_POOLS / 1024u + 1u) * 64u) * 2u <= SC3_PPE_HP_GOT_B && SC3_PPE_HP_POOLS / 512u * 128u + SC3_PPE_HP_GOT_B + 2048u <= SC3_QSA8_ROOM * 4u && SC3_PPE_HP_GOT + SC3_PPE_NT * SC3_PPE_HP_GOT_B <= SC3_PPE_HP_VTCM && SC3_PPE_HP_VTCM <= 0x800000u, "room to gather");
/* All pools of token t are in: its list. In two parts, so that the rows of a pair's exact scores, scattered over all keys, are on their way from memory while the other token is
 * looked at. settle: what is above the band (in) and what lies in it (todo) */
struct settled { uint32_t sure, k, sent; uint64_t in[(SC3_PPE_HP_CAND + 63u) / 64u]; };
#define NEAR_OF(tid, x) (sc3_qsa8_room[tid] + 2048u * (x)) /* scores and todo of token x of a pair, at the distances of sc3_qsa8_exact */
_Static_assert(2u * ((sizeof(struct settled) + 127u) / 128u * 32u) <= 256u && SC3_PPE_HP_CAND + 256u + 512u <= SC3_QSA8_NEAR + 32u, "room for a pair and a list");
INL struct settled *settled_of(uint32_t tid, uint32_t x) { return (struct settled *)(sc3_qsa8_room[tid] + SC3_PPE_HP_CAND + x * ((sizeof(struct settled) + 127u) / 128u * 32u)); }
#define HK_AGAIN 1 /* the first limit was too high: pools of the band are missing */
INL uint16_t *rows_of(const struct sc3_ppe *o, uint32_t tid, uint32_t x) { return (uint16_t *)(o->vtcm + SC3_PPE_HP_ROWS) + (size_t)(tid * 2u + x) * SC3_PPE_HP_ROWS_N * 128u; }
static int settle(const struct sc3_ppe *o, dma_ring *r, struct cand *c, uint32_t tid, uint32_t x) {
    uint32_t *near = NEAR_OF(tid, x), *todo = near + 2u * (SC3_QSA8_NEAR + 32u), k = 0, sure = 0; int32_t down, up; struct settled *e = settled_of(tid, x); if (c->n < 512u) return c->floor >= 0 ? HK_AGAIN : -64;
    padded(c); band(c, o->quick, &down, &up); if (down - 1 < c->floor) return HK_AGAIN; const uint32_t nv = (c->n + 63u) / 64u; HVX_Vector *h = (HVX_Vector *)sc3_qsa8_room[tid], *hn = h + nv; const HVX_Vector vu = Q6_Vh_vsplat_R(up), vd = Q6_Vh_vsplat_R(down - 1);
    for (uint32_t i = 0; i < nv; i++) { const HVX_Vector s = ((const HVX_Vector *)c->s)[i]; const HVX_VectorPred q = Q6_Q_vcmp_gt_VhVh(s, vu); h[i] = lanes16(q); hn[i] = lanes16(Q6_Q_and_QQn(Q6_Q_vcmp_gt_VhVh(s, vd), q)); }
    for (uint32_t i = 0; i < nv; i++) { e->in[i] = mask64((const uint16_t *)(h + i)); sure += (uint32_t)__builtin_popcountll(e->in[i]); uint64_t m = mask64((const uint16_t *)(hn + i)); if (k > 1984u) return -65;
        while (m) { const uint32_t at = i * 64u + (uint32_t)__builtin_ctzll(m); m &= m - 1u; todo[k++] = at; } }
    e->sure = sure; e->k = k; e->sent = 0; if (sure > 512u || sure + k < 512u) return -64;
    if (sure < 512u && !o->quick) { struct dma_chain ch = { 0 }; uint8_t *to = (uint8_t *)rows_of(o, tid, x); const uint32_t n = k < SC3_PPE_HP_ROWS_N ? k : SC3_PPE_HP_ROWS_N; /* two scattered rows a transfer: line by line through the cache they took five times as long as their scores */
        for (uint32_t i = 0; i < n; e->sent++) { const uint32_t p = c->p[todo[i]], far = i + 1u < n ? c->p[todo[i + 1u]] - p : 0u, two = far && far < 65536u;
            if (!chain_push2d(r, &ch, (dma_addr_t)(uintptr_t)(to + i * 256u), (dma_addr_t)(uintptr_t)(o->pools + (size_t)p * 128u), 256u, two ? far * 256u : 256u, 256u, 1u + two)) { chain_go(&ch); return -41; } i += 1u + two; }
        chain_go(&ch); }
    return 0;
}
static int finish(const struct sc3_ppe *o, dma_ring *r, uint32_t t, struct cand *c, uint32_t tid, uint32_t x) {
    uint32_t *near = NEAR_OF(tid, x), *todo = near + 2u * (SC3_QSA8_NEAR + 32u), *l = sc3_qsa8_room[tid] + SC3_PPE_HP_CAND + 256u, g = 0, ties = 0; /* the list is made here and stored in whole vectors: its place is not in the cache */ struct settled *e = settled_of(tid, x); const uint32_t nv = (c->n + 63u) / 64u, k = e->k; uint32_t sure = e->sure; uint64_t *in = e->in;
    if (o->quick) for (uint32_t i = 0; i < k && sure < 512u; i++, sure++) in[todo[i] / 64u] |= 1ull << (todo[i] % 64u); /* they are equal: the first of them */
    if (sure < 512u) { const struct sc3_qsa8_choice ch = { .np = c->n, .n = k, .sure = sure, .k = k }; const float *y = (const float *)(near + SC3_QSA8_NEAR + 32u);
        for (; e->sent; e->sent--) if (gg_pop_timeout(r, 2000000ull) <= 0) return -41;
        sc3_qsa8_exact_rows(rows_of(o, tid, x), k < SC3_PPE_HP_ROWS_N ? k : SC3_PPE_HP_ROWS_N, o->q + (size_t)t * 512u, (float *)(near + SC3_QSA8_NEAR + 32u)); sc3_qsa8_exact(&ch, o->pools, c->p, c->n, 0u, o->q + (size_t)t * 512u, near, SC3_PPE_HP_ROWS_N, k); const int32_t b = (int32_t)sc3_qsa8_rank(y, k, 512u - sure, &ties);
        uint32_t same = 0; for (uint32_t i = 0; i < k; i++) { int32_t f; memcpy(&f, y + i, 4); if (f < b) continue; if (f == b) { same++; continue; } in[todo[i] / 64u] |= 1ull << (todo[i] % 64u); sure++; }
        for (uint32_t from = 0; ties; ties--) { uint32_t at = 0, low = ~0u; for (uint32_t i = 0; i < k; i++) { int32_t f; memcpy(&f, y + i, 4); const uint32_t p = c->p[todo[i]]; if (f == b && p >= from && p < low) { low = p; at = todo[i]; } } /* of equals the lowest pools */
            if (low == ~0u) return -64; from = low + 1u; in[at / 64u] |= 1ull << (at % 64u); sure++; } (void)same; }
    if (sure != 512u) return -64;
    for (uint32_t i = 0; i < nv; i++) { uint64_t m = in[i]; const uint32_t *p = c->p + i * 64u; while (m) { l[g++] = p[__builtin_ctzll(m)]; m &= m - 1u; } }
    for (uint32_t i = 0; i < 16u; i++) ((HVX_Vector *)(o->list + (size_t)t * 512u))[i] = ((const HVX_Vector *)l)[i];
    return 1;
}
static int hk_pair(struct sc3_ppe *o, dma_ring *r, uint32_t j, uint32_t q, uint32_t tid) {
    const uint32_t a = (o->t0 / 32u + j) * 32u + 2u * q, n[2] = { seen(o, a), seen(o, a + 1u) }, most = n[0] > n[1] ? n[0] : n[1], blocks = (most + 31u) / 32u, H = SC3_PPE_HP_HEAD / 128u; if (!most) return 1;
    if (o->base && a + 15u < o->M) l2f((struct cand *)o->cand + a + 14u, 3200u, SC3_PPE_HP_CAND_B, 2u); /* the candidates so far of the pair seven tasks on: they come from memory for every portion */
    HVX_Vector *d = (HVX_Vector *)HK_UNIT(o, j) + q; const HVX_Vector z = Q6_V_vzero(); struct cand *c[2] = { (struct cand *)o->cand + a, (struct cand *)o->cand + a + 1u }; int32_t fl[2] = { 0x7FFF, 0x7FFF };
#define SUM(b) Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vmax_VhVh(d[16u * (b)], z), Q6_Vh_vmax_VhVh(d[16u * (b) + H], z)), Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vmax_VhVh(d[16u * (b) + 2u * H], z), Q6_Vh_vmax_VhVh(d[16u * (b) + 3u * H], z))))
    const uint32_t least = n[0] < n[1] ? n[0] : n[1], full = least / 32u; for (uint32_t b = 0; b < full; b++) d[16u * b] = SUM(b);
    if (full < blocks) { static const uint16_t col_[64] __attribute__((aligned(128))) = {
#define C4(k) k, k, k + 1, k + 1, k + 2, k + 2, k + 3, k + 3
            C4(0), C4(4), C4(8), C4(12), C4(16), C4(20), C4(24), C4(28) };
        for (uint32_t b = full; b < blocks; b++) { uint32_t m[2]; for (uint32_t x = 0; x < 2u; x++) m[x] = n[x] <= 32u * b ? 0u : n[x] - 32u * b < 32u ? n[x] - 32u * b : 32u;
            d[16u * b] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(Q6_V_vsplat_R((int32_t)(m[0] | m[1] << 16)), *(const HVX_Vector *)col_), SUM(b), Q6_Vh_vsplat_R(-1)); } } /* what a token does not see: -1 */
#undef SUM
    int rc; static struct cand none; /* stays empty: nothing exceeds 0x7FFF */ hits *h = (hits *)sc3_qsa8_room[tid]; const uint32_t end = o->base / SC3_PPE_HP_POOLS + 1u == o->ways;
    for (uint32_t x = 0; x < 2u; x++) { if (!n[x]) { c[x] = &none; continue; } if (!o->base) { c[x]->n = c[x]->limit = 0u; c[x]->floor = -1; } fl[x] = c[x]->floor; }
    if (!o->base && !o->round && (least > 1024u || (o->ways > 1u && least > 512u))) { const uint32_t all[2] = { (o->pos + a + 1u) / 4u, (o->pos + a + 2u) / 4u }; guess(d, blocks, all, o->ways > 1u ? SC3_PPE_HP_AIM : 650u, o->ways > 1u ? 128u : 64u, fl); c[0]->floor = fl[0]; c[1]->floor = fl[1]; }
    look(d, blocks, fl, h);
    if (o->base && a + 7u < o->M) { const uint32_t *w = (const uint32_t *)((struct cand *)o->cand + a + 6u); l2f(((const struct cand *)w)->p, (w[0] < SC3_PPE_HP_CAND ? w[0] : SC3_PPE_HP_CAND) * 4u + 512u, SC3_PPE_HP_CAND_B, 2u); } /* and the pools of the pair three tasks on, now that its count is here */
    for (uint32_t x = 0; x < 2u; x++) if (n[x] && join(o, d, blocks, x, fl, c[x], tid) < 0) return -65;
    if (!end) return 1;
    if (!o->quick) l2f(o->q + (size_t)a * 512u, 128u, 128u, 32u); /* the pair's queries, for the exact scores */
    uint32_t have[2] = { 0u, 0u }; for (uint32_t x = 0; x < 2u; x++) if (n[x]) { rc = settle(o, r, c[x], tid, x);
        if (rc == HK_AGAIN) { if (o->ways > 1u) { o->lost[a + x] = 1u; atomic_fetch_add(&o->again, 1u); continue; } /* after the last portion all of them come once more for such tokens */
            fl[x] = -1; fl[x ^ 1u] = 0x7FFF; c[x]->n = c[x]->limit = 0u; c[x]->floor = -1; look(d, blocks, fl, h); if (join(o, d, blocks, x, fl, c[x], tid) < 0) return -65; rc = settle(o, r, c[x], tid, x); }
        if (rc) return rc == HK_AGAIN ? -64 : rc; have[x] = 1u; }
    for (uint32_t x = 0; x < 2u; x++) if (have[x] && (rc = finish(o, r, a + x, c[x], tid, x)) != 1) return rc;
    return 1;
}
/* The other way for a pair of tokens (o->levels), for 2 to 11 portions: every score becomes a level from 0 to 15, linear between the limits that a sample of the first portion gives for LV_MOST
 * and for LV_LEAST pools. Levels of four blocks lie in one vector, 4 bits each: a vector with both tokens' limits, then LV_PART vectors a portion, in the place of
 * all candidates and, what does not fit there, behind the lists (sc3_ppe_lv_room). After
 * the last portion the level of the 512th best is counted; all above it are in, and of that level's own (some LV_EACH with nearly the same score) the first ones. Nothing is sorted or gathered.
 * Fewer than 512 above level 0: such a token comes again as candidates do. */
#define LV_PART (SC3_PPE_HP_POOLS / 128u)
#define LV_WAYS SC3_PPE_LV_WAYS
#ifndef LV_LEAST
#define LV_SOME 192u  /* all blocks of a portion of 6,144 pools; with 128 it would be every second one, 96 */
#define LV_MOST 960u  /* fewer: with 800 up to 35 tokens of a batch had less than 512 pools above it, as neighbouring pools have like scores; and for one such token all portions come again */
#define LV_LEAST 256u /* the highest level holds what is above it, in no order. With 380 and few blocks looked at it had more than 512 pools for some tokens of a long text, and the first of them were taken, not the best:
 * worse lists, and neighbouring tokens that share fewer pools, so that attention loads more (counted in sim-test/ppshare) */
#define LV_START 7u   /* the level the 512th best is expected in */
#define LV_EACH 50    /* pools a level, about */
#endif
_Static_assert(SC3_PPE_HP_POOLS % 512u == 0u, "whole vectors of levels");
int sc3_ppe_lv_room(struct sc3_ppe *o, uint8_t *pa, uint64_t a, uint8_t *pb, uint64_t b) {
    const uint64_t pairs = (o->M + 1u) / 2u, each = pairs ? a / pairs / 128u : 0u; o->lv_a = pa; o->lv_b = (uint8_t *)(((uintptr_t)pb + 127u) & ~(uintptr_t)127u); b = b > 127u ? b - 127u : 0u;
    if (o->ways < 2u || o->ways > LV_WAYS || each < 1u + LV_PART || o->pos / 4u < LV_MOST) return 0; /* the last: limits() needs that many pools; never so with the real portions */
    const uint32_t in = (uint32_t)((each - 1u) / LV_PART); o->lv_in = in < o->ways ? in : o->ways; return pairs * (o->ways - o->lv_in) * LV_PART * 128u <= b;
}
INL HVX_Vector *lv_pair(const struct sc3_ppe *o, uint32_t a) { return (HVX_Vector *)o->lv_a + (size_t)(a / 2u) * (1u + o->lv_in * LV_PART); } /* the limits of tokens a and a + 1, the first portions behind them */
INL HVX_Vector *lv_more(const struct sc3_ppe *o, uint32_t a) { return (HVX_Vector *)o->lv_b + (size_t)(a / 2u) * (o->ways - o->lv_in) * LV_PART; }
INL HVX_Vector *lv_part(const struct sc3_ppe *o, uint32_t a, uint32_t p) { return p < o->lv_in ? lv_pair(o, a) + 1u + p * LV_PART : lv_more(o, a) + (p - o->lv_in) * LV_PART; }
struct lv_head { uint32_t t0, k; }; /* halves of both tokens: the lowest limit, and levels per score */
INL uint32_t lv_blocks(const struct sc3_ppe *o, uint32_t p, uint32_t np) { const uint32_t P = o->ways, G = np / 32u, n = (G > p ? (G - p + P - 1u) / P * 32u : 0u) + (G % P == p ? np % 32u : 0u); return (n + 31u) / 32u; }
/* the limits that let LV_MOST (t) and LV_LEAST (u) of all pools through, from k blocks' sums at s; n: all pools of the tokens */
__attribute__((noinline)) static void limits(const HVX_Vector *restrict s, uint32_t k, const uint32_t *n, uint32_t ints, int32_t *t, int32_t *u) { /* ints: the sums are whole numbers, not the bits of half precision */
    const HVX_Vector one = Q6_Vh_vsplat_R(1); const int32_t end = ints ? 0x7FFF : 0x7C00; int32_t lo[2] = { 0, 0 }, hi[2] = { end, end };
    for (uint32_t i = 0; i < 20u; i++) { const uint32_t aim = i < 12u ? LV_MOST : LV_LEAST; const int32_t m0 = (lo[0] + hi[0]) / 2, m1 = (lo[1] + hi[1]) / 2; const HVX_Vector vb = Q6_V_vsplat_R(m0 | m1 << 16); HVX_Vector a = Q6_V_vzero();
        HVX_Vector e = a; for (uint32_t b = 0; b + 1u < k; b += 2u) { a = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VhVh(s[b], vb), a, one); e = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VhVh(s[b + 1u], vb), e, one); } if (k & 1u) a = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VhVh(s[k - 1u], vb), a, one); a = Q6_Vh_vadd_VhVh(a, e);
        for (int r = 64; r >= 4; r >>= 1) a = Q6_Vh_vadd_VhVh(a, Q6_V_vror_VR(a, r)); /* halves, which comes later */
        const uint32_t c = (uint32_t)Q6_R_vextract_VR(a, 0), w0 = n[0] ? aim * k * 32u / n[0] : 0u, w1 = n[1] ? aim * k * 32u / n[1] : 0u;
        if ((c & 0xFFFFu) >= w0) lo[0] = m0; else hi[0] = m0; if (c >> 16 >= w1) lo[1] = m1; else hi[1] = m1;
        if (i == 11u) for (uint32_t x = 0; x < 2u; x++) { t[x] = lo[x]; const int32_t far = lo[x] + (ints ? lo[x] + 256 : 2048); hi[x] = far < end ? far : end; } } /* up to four times the first, with whole numbers twice: eight more steps then leave 1/256 of it */
    for (uint32_t x = 0; x < 2u; x++) u[x] = hi[x];
}
#define LV_SUM(p) Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vmax_VhVh((p)[0], z), Q6_Vh_vmax_VhVh((p)[H], z)), Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vmax_VhVh((p)[2u * H], z), Q6_Vh_vmax_VhVh((p)[3u * H], z)))
#define LV_OF(s) Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vcvt_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(s, t0), k))), z), top)
__attribute__((noinline)) static void lv_put(const HVX_Vector *restrict d, uint32_t blocks, const uint32_t n[2], const struct lv_head *w, HVX_Vector *restrict to) { /* the levels of a portion */
    const uint32_t H = SC3_PPE_HP_HEAD / 128u, full = (n[0] < n[1] ? n[0] : n[1]) / 128u; const HVX_Vector z = Q6_V_vzero(), top = Q6_Vh_vsplat_R(15), t0 = Q6_V_vsplat_R((int32_t)w->t0), k = Q6_Vqf16_vadd_VhfVhf(Q6_V_vsplat_R((int32_t)w->k), z);
    for (uint32_t g = 0; g < full; g++, d += 64) { const HVX_Vector a = LV_OF(LV_SUM(d)), b = LV_OF(LV_SUM(d + 16)), c = LV_OF(LV_SUM(d + 32)), e = LV_OF(LV_SUM(d + 48)); to[g] = Q6_Vh_vaslacc_VhVhR(Q6_Vh_vaslacc_VhVhR(Q6_Vh_vaslacc_VhVhR(a, b, 4), c, 8), e, 12); }
    static const uint16_t col_[64] __attribute__((aligned(128))) = {
#define C4(k) k, k, k + 1, k + 1, k + 2, k + 2, k + 3, k + 3
        C4(0), C4(4), C4(8), C4(12), C4(16), C4(20), C4(24), C4(28) };
#undef C4
    for (uint32_t b = 4u * full; b < blocks; d += 16, b++) { uint32_t m[2]; for (uint32_t x = 0; x < 2u; x++) m[x] = n[x] <= 32u * b ? 0u : n[x] - 32u * b < 32u ? n[x] - 32u * b : 32u; /* what a token does not see: 0 */
        const HVX_Vector v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(Q6_V_vsplat_R((int32_t)(m[0] | m[1] << 16)), *(const HVX_Vector *)col_), LV_OF(LV_SUM(d)), z); to[b / 4u] = b % 4u ? Q6_Vh_vaslacc_VhVhR(to[b / 4u], v, 4 * (int)(b % 4u)) : v; }
}
#if SC3_PPE_INTS
/* the same from whole numbers. None of the sums can pass 2^15 (HQ_TOP) */
#define LI_SUM(p) Q6_Vh_vadd_VhVh(Q6_Vh_vadd_VhVh((p)[0], (p)[H]), Q6_Vh_vadd_VhVh((p)[2u * H], (p)[3u * H]))
#define LI_OF(s) Q6_Vuh_vmin_VuhVuh(Q6_Vuh_vmpy_VuhVuh_rs16(Q6_Vuh_vsub_VuhVuh_sat(s, t0), k), top)
__attribute__((noinline)) static void li_put(const HVX_Vector *restrict d, uint32_t blocks, const uint32_t n[2], const struct lv_head *w, HVX_Vector *restrict to) {
    const uint32_t H = SC3_PPE_HP_HEAD / 128u, full = (n[0] < n[1] ? n[0] : n[1]) / 128u; const HVX_Vector top = Q6_Vh_vsplat_R(15), t0 = Q6_V_vsplat_R((int32_t)w->t0), k = Q6_V_vsplat_R((int32_t)w->k);
    for (uint32_t g = 0; g < full; g++, d += 64) { const HVX_Vector a = LI_OF(LI_SUM(d)), b = LI_OF(LI_SUM(d + 16)), c = LI_OF(LI_SUM(d + 32)), e = LI_OF(LI_SUM(d + 48)); to[g] = Q6_Vh_vaslacc_VhVhR(Q6_Vh_vaslacc_VhVhR(Q6_Vh_vaslacc_VhVhR(a, b, 4), c, 8), e, 12); }
    static const uint16_t col_[64] __attribute__((aligned(128))) = {
#define C4(k) k, k, k + 1, k + 1, k + 2, k + 2, k + 3, k + 3
        C4(0), C4(4), C4(8), C4(12), C4(16), C4(20), C4(24), C4(28) };
#undef C4
    for (uint32_t b = 4u * full; b < blocks; d += 16, b++) { uint32_t m[2]; for (uint32_t x = 0; x < 2u; x++) m[x] = n[x] <= 32u * b ? 0u : n[x] - 32u * b < 32u ? n[x] - 32u * b : 32u; /* what a token does not see: 0 */
        const HVX_Vector v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(Q6_V_vsplat_R((int32_t)(m[0] | m[1] << 16)), *(const HVX_Vector *)col_), LI_OF(LI_SUM(d)), Q6_V_vzero()); to[b / 4u] = b % 4u ? Q6_Vh_vaslacc_VhVhR(to[b / 4u], v, 4 * (int)(b % 4u)) : v; }
}
#endif
INL uint32_t halves(HVX_Vector a) { for (int r = 64; r >= 4; r >>= 1) a = Q6_Vh_vadd_VhVh(a, Q6_V_vror_VR(a, r)); return (uint32_t)Q6_R_vextract_VR(a, 0); } /* the sums of the even and of the odd halves */
/* how many levels are at least l[x], for both tokens. A level is compared at the top of its half word */
__attribute__((noinline)) static void lv_count(const struct sc3_ppe *o, uint32_t tok, const uint32_t *nb, const uint32_t l[2], uint32_t c[2]) {
    const HVX_Vector vb = Q6_V_vsplat_R((int32_t)(((l[0] << 12) - 1u) | ((l[1] << 12) - 1u) << 16)), one = Q6_Vh_vsplat_R(1); HVX_Vector a = Q6_V_vzero(), b = a;
    for (uint32_t p = 0; p < o->ways; p++) { const uint32_t m = (nb[p] + 3u) / 4u; const HVX_Vector *lv = lv_part(o, tok, p);
        for (uint32_t i = 0; i < m; i++) { const HVX_Vector v = lv[i];
            a = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VuhVuh(v, vb), a, one); b = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VuhVuh(Q6_Vh_vasl_VhR(v, 4), vb), b, one); a = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VuhVuh(Q6_Vh_vasl_VhR(v, 8), vb), a, one); b = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VuhVuh(Q6_Vh_vasl_VhR(v, 12), vb), b, one); } }
    const uint32_t s = halves(Q6_Vh_vadd_VhVh(a, b)); c[0] = s & 0xFFFFu; c[1] = s >> 16;
}
/* the pools of blocks 16 g to 16 g + 15 whose level is at least l (m), and at least h (t): a half word for every pool and token as in the scores, bit k: block k */
INL void lv_bits(const HVX_Vector *restrict lv, uint32_t vectors, HVX_Vector l, HVX_Vector h, HVX_Vector *restrict m, HVX_Vector *restrict t) {
    HVX_Vector a = Q6_V_vzero(), b = a;
    for (uint32_t i = 0; i < vectors; i++) { const uint32_t bit = 0x10001u << 4u * i; HVX_Vector v = lv[i];
        #pragma unroll
        for (int k = 3; k >= 0; k--) { a = Q6_V_vandor_VQR(a, Q6_Q_vcmp_gt_VuhVuh(v, l), (int32_t)(bit << k)); b = Q6_V_vandor_VQR(b, Q6_Q_vcmp_gt_VuhVuh(v, h), (int32_t)(bit << k)); v = Q6_Vh_vasl_VhR(v, 4); } }
    *m = a; *t = b;
}
/* the pools of 64 half words of bits join a list in VTCM: of every word its highest bit, until none is left. at: how many are there; base: the pool of bit 0; by: from one block to the next */
INL uint32_t lv_join(uint16_t *l, uint32_t at, HVX_Vector m, HVX_Vector base, uint32_t by) {
    const HVX_Vector z = Q6_V_vzero(), top = Q6_Vh_vsplat_R(-0x8000), last = Q6_Vh_vadd_VhVh(base, Q6_Vh_vsplat_R((int)(15u * by)));
    for (;;) { const HVX_VectorPred q = Q6_Q_vcmp_gt_VuhVuh(m, z); const HVX_Vector s = Q6_Vh_prefixsum_Q(q); const uint32_t n = (uint32_t)Q6_R_vextract_VR(s, 124) >> 17; if (!n) return at; if (at + n > 512u) return ~0u;
        const HVX_Vector c = Q6_Vuh_vcl0_Vuh(m), p = Q6_Vh_vsub_VhVh(last, Q6_Vh_vmpyi_VhVh(c, Q6_Vh_vsplat_R((int)by))), off = Q6_Vh_vadd_VhVh(s, Q6_Vh_vsplat_R(2 * (int)at - 2)); /* the running count is one of bytes, with its own */
        Q6_vscatter_QRMVhV(q, (int32_t)(uintptr_t)l, 1023, off, p); m = Q6_V_vxor_VV(m, Q6_Vh_vlsr_VhVh(top, c)); at += n; }
}
__attribute__((noinline)) static int lv_list(struct sc3_ppe *o, uint32_t a, const uint32_t *nb, const uint32_t *n, uint32_t tid) { /* the lists of both tokens; a token with too few: o->lost */
    uint32_t lo[2] = { 0u, 0u }, hi[2] = { 16u, 16u }, over[2] = { 0u, 0u }, c[2], need = 0; /* at least 512 have level lo, over have level hi */
    for (uint32_t i = 0, m = LV_START, k = LV_START; i < 6u && (hi[0] - lo[0] > 1u || hi[1] - lo[1] > 1u); i++) { const uint32_t q[2] = { m, k }; lv_count(o, a, nb, q, c);
        for (uint32_t x = 0; x < 2u; x++) if (hi[x] - lo[x] > 1u) { if (c[x] >= 512u) lo[x] = q[x]; else { hi[x] = q[x]; over[x] = c[x]; }
            const int32_t g = (int32_t)q[x] + ((int32_t)c[x] - 512 + (c[x] >= 512u ? LV_EACH : 1 - LV_EACH)) / LV_EACH; const uint32_t w = g <= (int32_t)lo[x] ? lo[x] + 1u : g >= (int32_t)hi[x] ? hi[x] - 1u : (uint32_t)g; if (x) k = i > 2u ? (lo[x] + hi[x]) / 2u : w; else m = i > 2u ? (lo[x] + hi[x]) / 2u : w; } } /* LV_EACH pools a level */
    for (uint32_t x = 0; x < 2u; x++) if (n[x]) { if (!lo[x]) { o->lost[a + x] = 1u; atomic_fetch_add(&o->again, 1u); } else need |= 1u << x; }
    if (!need) return 1;
    uint16_t *l[2]; uint32_t at[2] = { 0u, 0u }, fill[2]; for (uint32_t x = 0; x < 2u; x++) { l[x] = (uint16_t *)(o->vtcm + SC3_PPE_HP_GOT + tid * SC3_PPE_HP_GOT_B + x * 1024u); fill[x] = 512u - over[x]; }
#define AT_LEAST(l) (((l) << 12) - 1u)
    const HVX_Vector vl = Q6_V_vsplat_R((int32_t)(AT_LEAST(lo[0] ? lo[0] : 15u) | AT_LEAST(lo[1] ? lo[1] : 15u) << 16)), vh = Q6_V_vsplat_R((int32_t)((hi[0] < 16u ? AT_LEAST(hi[0]) : 0xFFFFu) | (hi[1] < 16u ? AT_LEAST(hi[1]) : 0xFFFFu) << 16));
#undef AT_LEAST
    static const uint16_t lane_[64] __attribute__((aligned(128))) = {
#define L8(k) k, k + 1, k + 2, k + 3, k + 4, k + 5, k + 6, k + 7
        L8(0), L8(8), L8(16), L8(24), L8(0), L8(8), L8(16), L8(24) };
#undef L8
    const uint32_t by = 32u * o->ways; const HVX_Vector lane = Q6_Vh_vadd_VhVh(*(const HVX_Vector *)lane_, Q6_V_valign_VVR(Q6_Vh_vsplat_R((int)(16u * by)), Q6_V_vzero(), 64)); /* the second half: 16 blocks on */
    for (uint32_t p = 0; p < o->ways; p++) { const uint32_t v = (nb[p] + 3u) / 4u; const HVX_Vector *lv = lv_part(o, a, p);
        for (uint32_t i = 0; i < v; i += 8u) { HVX_Vector m0, m1 = Q6_V_vzero(), t0, t1 = m1; lv_bits(lv + i, v - i < 4u ? v - i : 4u, vl, vh, &m0, &t0); if (v - i > 4u) lv_bits(lv + i + 4u, v - i < 8u ? v - i - 4u : 4u, vl, vh, &m1, &t1);
            const HVX_VectorPair m = Q6_W_vdeal_VVR(m1, m0, -2), t = Q6_W_vdeal_VVR(t1, t0, -2); const HVX_Vector base = Q6_Vh_vadd_VhVh(lane, Q6_Vh_vsplat_R((int)(32u * p + 4u * i * by)));
            for (uint32_t x = 0; x < 2u; x++) { if (!(need >> x & 1u)) continue; HVX_Vector b = x ? Q6_V_hi_W(t) : Q6_V_lo_W(t);
                if (fill[x]) { const HVX_Vector y = x ? Q6_V_hi_W(m) : Q6_V_lo_W(m), r = Q6_V_vxor_VV(y, b); const uint32_t s = halves(Q6_Vh_vpopcount_Vh(r)), k = (s & 0xFFFFu) + (s >> 16);
                    if (k <= fill[x]) { b = y; fill[x] -= k; } else { uint16_t w[64] __attribute__((aligned(128))); *(HVX_Vector *)w = r; for (uint32_t e = k - fill[x], u = 0; e; u++) while (w[u] && e) { w[u] &= (uint16_t)(w[u] - 1u); e--; } b = Q6_V_vor_VV(b, *(HVX_Vector *)w); fill[x] = 0u; } }
                if ((at[x] = lv_join(l[x], at[x], b, base, by)) == ~0u) return -64; } } }
    for (uint32_t x = 0; x < 2u; x++) if (need >> x & 1u) { if (at[x] != 512u) return -64; asm volatile("vmem(%0+#0):scatter_release\n { v0 = vmem(%0+#0) }" :: "r"(l[x]) : "v0", "memory"); /* the load waits until all have landed */ const HVX_Vector *s = (const HVX_Vector *)l[x]; HVX_Vector *d = (HVX_Vector *)(o->list + (size_t)(a + x) * 512u);
        for (uint32_t i = 0; i < 8u; i++) { const HVX_VectorPair w = Q6_Wuw_vunpack_Vuh(s[i]); d[2u * i] = Q6_V_lo_W(w); d[2u * i + 1u] = Q6_V_hi_W(w); } }
    return 1;
}
_Static_assert(LV_SOME <= SC3_PPE_HP_ROWS_N * 4u && 2048u <= SC3_PPE_HP_GOT_B, "room for the sample and the lists");
static int hk_levels(struct sc3_ppe *o, uint32_t j, uint32_t q, uint32_t tid) { /* as hk_pair */
    const uint32_t a = (o->t0 / 32u + j) * 32u + 2u * q, n[2] = { seen(o, a), seen(o, a + 1u) }, most = n[0] > n[1] ? n[0] : n[1], blocks = (most + 31u) / 32u, H = SC3_PPE_HP_HEAD / 128u, p = o->base / SC3_PPE_HP_POOLS, ints = hk_ints(o); if (!most) return 1;
    HVX_Vector *d = (HVX_Vector *)HK_UNIT(o, j) + q, *const first = lv_pair(o, a); struct lv_head *w = (struct lv_head *)first;
    if (!p) { const HVX_Vector z = Q6_V_vzero(); HVX_Vector *s = (HVX_Vector *)(o->vtcm + SC3_PPE_HP_ROWS) + tid * (SC3_PPE_HP_ROWS_N * 4u); /* the limits, from up to LV_SOME blocks that both tokens see */
        const uint32_t all[2] = { n[0] ? (o->pos + a + 1u) / 4u : 0u, n[1] ? (o->pos + a + 2u) / 4u : 0u }, whole = (n[0] && n[1] && n[0] < n[1] ? n[0] : most) / 32u, step = (whole + LV_SOME - 1u) / LV_SOME, k = whole / step; int32_t t[2], u[2];
        #pragma clang loop unroll_count(2)
        for (uint32_t b = 0; b < k; b++) { const HVX_Vector *y = d + 16u * step * b;
#if SC3_PPE_INTS
            if (ints) { s[b] = LI_SUM(y); continue; }
#endif
            s[b] = Q6_Vhf_equals_Vqf16(LV_SUM(y)); }
        limits(s, k, all, ints, t, u); uint32_t f[2]; for (uint32_t x = 0; x < 2u; x++) { if (ints) { const uint32_t r = u[x] > t[x] ? (uint32_t)(u[x] - t[x]) : 1u; f[x] = r > 14u ? 14u * 65536u / r : 65535u; continue; } /* in 2^-16 */
             const float lo = half_of(t[x]), r = half_of(u[x]) - lo, g = r > .015f ? 14.f / r : 900.f; f[x] = (uint32_t)half_bits(g < 900.f ? g : 900.f); }
        w->t0 = (uint32_t)t[0] | (uint32_t)t[1] << 16; w->k = f[0] | f[1] << 16; }
    if (a + 15u < o->M) { const uint32_t in = p < o->lv_in ? p : o->lv_in; if (p + 1u == o->ways) { l2f(lv_pair(o, a + 14u), LV_PART * 128u, LV_PART * 128u, in); if (p > in) l2f(lv_more(o, a + 14u), LV_PART * 128u, LV_PART * 128u, p - in); } else if (p) l2f(lv_pair(o, a + 14u), 128u, 128u, 1u); } /* the pair seven tasks on */
#if SC3_PPE_INTS
    if (ints) li_put(d, blocks, n, w, lv_part(o, a, p)); else
#endif
    lv_put(d, blocks, n, w, lv_part(o, a, p));
    if (p + 1u != o->ways) return 1;
    uint32_t nb[LV_WAYS]; const uint32_t np = (o->pos + (n[1] ? a + 2u : a + 1u)) / 4u; for (uint32_t i = 0; i < o->ways; i++) nb[i] = lv_blocks(o, i, np); return lv_list(o, a, nb, n, tid);
}
INL uint32_t got(const atomic_uint *a) { return atomic_load_explicit(a, memory_order_acquire); }
INL void put(atomic_uint *a, uint32_t v) { asm volatile("syncht" ::: "memory"); atomic_store_explicit(a, v, memory_order_release); }
void sc3_ppe_score_reset(struct sc3_ppe *o) { for (uint32_t i = 0; i < SC3_PPE_HP_RING; i++) { atomic_store(&o->hp[i].at, 2u * i); atomic_store(&o->hp[i].done, 0u); atomic_store(&o->hp[i].in, 0u); } atomic_store(&o->scored, 0u); memset(o->hth, 0, sizeof o->hth);
    HVX_Vector *b = (HVX_Vector *)(o->vtcm + SC3_PPE_HP_BIAS); b[0] = Q6_V_vsplat_R(0x3C00); b[1] = Q6_V_vzero(); }
/* a step of IDX_HSCORE: 1 did something, 0 waits, 2 nothing left, or an error. Thread 7 has HMX. at: 2 j free for unit j, 2 j + 1 its queries are there */
int sc3_ppe_score_poll(struct sc3_ppe *o, dma_ring *r, uint32_t tid) {
    const uint32_t units = (o->M + 31u) / 32u - o->t0 / 32u; uint32_t *have = &o->hth[tid].have, *k = &o->hth[tid].k; int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc;
    if (tid == SC3_PPE_NT - 1u) { const uint32_t j = *k; if (j == units) return 2; if (got(&o->hp[j % SC3_PPE_HP_RING].at) != 2u * j + 1u) return 0;
        const uint32_t nb = hk_blocks(o, j);
#if SC3_PPE_INTS
        if (hk_ints(o)) { if (nb) for (uint32_t h = 0; h < 4u; h++) hmx_int(HK_UNIT(o, j) + h * SC3_PPE_HP_HEAD, HK_UNIT(o, j) + 4u * SC3_PPE_HP_HEAD + h * 4u * TILE, HK_TILES(o), HK_BANKS(o), 1u, (nb + 1u) & ~1u, 4u); } else
#endif
        if (nb) for (uint32_t h = 0; h < 4u; h++) hmx_mul(HK_UNIT(o, j) + h * SC3_PPE_HP_HEAD, HK_UNIT(o, j) + 4u * SC3_PPE_HP_HEAD + h * 4u * TILE, HK_TILES(o), o->vtcm + SC3_PPE_HP_BIAS, 1u, nb, 4u);
        put(&o->scored, j + 1u); *k = j + 1u; return 1; }
    if (!*have) { *k = take(o); *have = 1u; }
    const uint32_t s = *k / 17u, i = *k % 17u; if (s >= units + HK_LAG) return 2;
    if (!i) { if (s < units) { if (got(&o->hp[s % SC3_PPE_HP_RING].at) != 2u * s) return 0; if ((rc = hk_queries(o, s)) != 0) goto bad; put(&o->hp[s % SC3_PPE_HP_RING].at, 2u * s + 1u); } }
    else if (s >= HK_LAG) { const uint32_t j = s - HK_LAG; if (got(&o->scored) <= j) return 0; if ((rc = o->levels && !o->round ? hk_levels(o, j, i - 1u, tid) : hk_pair(o, r, j, i - 1u, tid)) < 0) goto bad; asm volatile("syncht" ::: "memory");
        if (atomic_fetch_add_explicit(&o->hp[j % SC3_PPE_HP_RING].done, 1u, memory_order_acq_rel) == 15u) { atomic_store_explicit(&o->hp[j % SC3_PPE_HP_RING].done, 0u, memory_order_relaxed); put(&o->hp[j % SC3_PPE_HP_RING].at, 2u * (j + SC3_PPE_HP_RING)); } }
    *have = 0u; return 1;
bad: { int z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); return rc; }
}
/* ---- the key and query matrices ---- */
#define HM_UNIT(o, j) ((o)->vtcm + SC3_PPE_HM_UNIT + (size_t)((j) % SC3_PPE_HP_RING) * SC3_PPE_HM_UNIT_B)
_Static_assert(SC3_PPE_HM_UNIT == 20u * 64u * TILE && SC3_PPE_HM_UNIT_B >= 84u * TILE && SC3_PPE_HM_UNIT + SC3_PPE_HP_RING * SC3_PPE_HM_UNIT_B <= SC3_PPE_HP_BIAS, "key and query matrices");
static void hm_weights(const struct sc3_ppe *o, uint32_t i) { /* 256 inputs of 32 outputs: strip i / 8, keys first */
    const uint32_t s = i / 8u; const uint16_t *w = (s < 4u ? o->wk + (size_t)s * 65536u : o->wq + (size_t)(s - 4u) * 65536u) + i % 8u * 256u; HVX_Vector *d = (HVX_Vector *)(o->vtcm + (size_t)(s * 64u + i % 8u * 8u) * TILE); l2f(w, 512u, 4096u, 32u);
    for (uint32_t j = 0; j < 4u; j++, d += 32) { for (uint32_t r = 0; r < 32u; r++) { const HVX_VectorPair p = Q6_W_vshuff_VVR(((const HVX_Vector *)(w + (size_t)r * 2048u))[j], Q6_V_vzero(), -2); d[r] = pack(Q6_V_lo_W(p), Q6_V_hi_W(p)); } flip32(d); }
}
static int hm_inputs(const struct sc3_ppe *o, uint32_t j, uint32_t part) { /* four tokens */
    HVX_Vector top = Q6_V_vzero(); const HVX_Vector mag = Q6_Vh_vsplat_R(0x7FFF), z = Q6_V_vzero();
    for (uint32_t r = part * 4u; r < part * 4u + 4u; r += 2u) { const uint32_t t = j * 32u + r; HVX_Vector *d = (HVX_Vector *)HM_UNIT(o, j) + r / 2u; const HVX_Vector *a = (const HVX_Vector *)(o->x + (size_t)t * 2048u), *b = a + 32; const uint32_t n = t < o->M ? o->M - t : 0u; if (n) l2f(a, 128u, 128u, n > 1u ? 64u : 32u);
        for (uint32_t i = 0; i < 32u; i++, d += 32) { const HVX_Vector u = n ? a[i] : z, v = n > 1u ? b[i] : z; const HVX_VectorPair w = Q6_W_vshuff_VVR(v, u, -2); d[0] = Q6_V_lo_W(w); d[16] = Q6_V_hi_W(w); top = Q6_Vh_vmax_VhVh(top, Q6_Vh_vmax_VhVh(Q6_V_vand_VV(u, mag), Q6_V_vand_VV(v, mag))); } }
    for (int r = 64; r >= 2; r >>= 1) top = Q6_Vh_vmax_VhVh(top, Q6_V_vror_VR(top, r));
    return (Q6_R_vextract_VR(top, 0) & 0x7FFF) >= 0x7C00 ? -55 : 0;
}
static int hm_results(const struct sc3_ppe *o, uint32_t j, uint32_t part) { /* 0, or -55 */
    for (uint32_t r = part * 4u; r < part * 4u + 4u; r++) { const uint32_t t = j * 32u + r; if (t >= o->M) return 0; const HVX_Vector *y = (const HVX_Vector *)(HM_UNIT(o, j) + 64u * TILE) + r / 2u; HVX_UVector *k = (HVX_UVector *)(o->raw + (size_t)(o->pos + t) * 128u);
        for (uint32_t i = 0; i < 2u; i++) k[i] = r & 1u ? Q6_Vh_vpacko_VwVw(y[32u * i + 16u], y[32u * i]) : Q6_Vh_vpacke_VwVw(y[32u * i + 16u], y[32u * i]);
        if (!o->list || t < o->t0) continue;
        HVX_Vector *q = (HVX_Vector *)(o->q + (size_t)t * 512u); y += 64;
        for (uint32_t i = 0; i < 16u; i++) { const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(y[16u * i]); q[i] = r & 1u ? Q6_V_hi_W(w) : Q6_V_lo_W(w); }
        sc3_qsa_pp_norm((float *)q, o->q_norm, o->eps, o->rope + (size_t)(o->pos + t) * 64u);
#if SC3_PPE_INTS
        if (o->ints && sc3_ppe_query16(o, t)) return -55;
#endif
    }
    return 0;
}
/* tasks: 8 parts of the inputs of unit j, then 8 of the results of unit j - LAG */
int sc3_ppe_mat_poll(struct sc3_ppe *o, uint32_t tid) {
    const uint32_t units = (o->M + 31u) / 32u; uint32_t *have = &o->hth[tid].have, *k = &o->hth[tid].k; int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc;
    if (tid == SC3_PPE_NT - 1u) { const uint32_t j = *k; if (j == units) return 2; if (got(&o->hp[j % SC3_PPE_HP_RING].at) != 2u * j + 1u) return 0;
        const uint32_t first = o->list && j * 32u + 31u >= o->t0 ? 20u : 4u; /* only keys while no token chooses */
        hmx_mul(HM_UNIT(o, j) + 64u * TILE, HM_UNIT(o, j), o->vtcm, o->vtcm + SC3_PPE_HP_BIAS, 1u, first, 64u); put(&o->scored, j + 1u); *k = j + 1u; return 1; }
    if (!*have) { *k = take(o); *have = 1u; }
    const uint32_t s = *k / 16u, i = *k % 16u; if (s >= units + HK_LAG) return 2;
    if (i < 8u) { if (s < units) { if (got(&o->hp[s % SC3_PPE_HP_RING].at) != 2u * s) return 0; if ((rc = hm_inputs(o, s, i)) != 0) { int z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); return rc; } asm volatile("syncht" ::: "memory");
            if (atomic_fetch_add_explicit(&o->hp[s % SC3_PPE_HP_RING].in, 1u, memory_order_acq_rel) == 7u) { atomic_store_explicit(&o->hp[s % SC3_PPE_HP_RING].in, 0u, memory_order_relaxed); put(&o->hp[s % SC3_PPE_HP_RING].at, 2u * s + 1u); } } }
    else if (s >= HK_LAG) { const uint32_t j = s - HK_LAG; if (got(&o->scored) <= j) return 0; if ((rc = hm_results(o, j, i - 8u)) != 0) { int z = 0; atomic_compare_exchange_strong(&o->err, &z, rc); return rc; }
        if (atomic_fetch_add_explicit(&o->hp[j % SC3_PPE_HP_RING].done, 1u, memory_order_acq_rel) == 7u) { atomic_store_explicit(&o->hp[j % SC3_PPE_HP_RING].done, 0u, memory_order_relaxed); put(&o->hp[j % SC3_PPE_HP_RING].at, 2u * (j + SC3_PPE_HP_RING)); } }
    *have = 0u; return 1;
}
