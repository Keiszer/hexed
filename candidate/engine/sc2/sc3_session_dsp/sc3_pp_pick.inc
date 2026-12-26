/* Included by sc3_pp_ie.c (SC3_PPE_PICK_HMX): the choice of rows for a prompt batch with the scores from HMX. For each portion of the pooled keys
 *   IDX_HK      its keys as weight tiles: 32 pools as outputs, 128 dimensions as inputs, straight from the plain rows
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
struct cand { uint32_t n, limit, pad[30]; int16_t s[SC3_PPE_HP_CAND]; uint32_t p[SC3_PPE_HP_CAND]; }; /* pools rising, their scores' bits; limit: the 512th best was at least this */
_Static_assert(SC3_PPE_HP_CAND / 64u * 264u <= (SC3_QSA8_NEAR + 32u) * 4u, "room for the marks of the candidates");
_Static_assert(sizeof(struct cand) == SC3_PPE_HP_CAND_B && SC3_PPE_HP_CAND % 64u == 0u && SC3_PPE_HP_CAND >= 2048u && SC3_PPE_HP_CAND < SC3_QSA8_NEAR, "candidates");
INL uint32_t seen(const struct sc3_ppe *o, uint32_t t) { const uint32_t np = (o->pos + t + 1u) / 4u; return t < o->t0 || t >= o->M || np <= o->base ? 0u : np - o->base < SC3_PPE_HP_POOLS ? np - o->base : SC3_PPE_HP_POOLS; } /* pools of the portion that token t sees */
static void hk_keys(const struct sc3_ppe *o, uint32_t b, uint32_t n) { /* 32 pools */
    const uint16_t *r = o->pools + (size_t)(o->base + b * 32u) * 128u; HVX_Vector *k = (HVX_Vector *)(HK_TILES(o) + (size_t)b * 4u * TILE); l2f(r, 128u, 128u, 64u);
    for (uint32_t i = 0; i < 32u; i++) for (uint32_t j = 0; j < 2u; j++) k[32u * j + i] = b * 32u + i < n ? ((const HVX_Vector *)(r + (size_t)i * 128u))[j] : Q6_V_vzero();
    flip32(k); flip32(k + 32);
}
static int hk_queries(const struct sc3_ppe *o, uint32_t j) { /* 0, or -55 */
    const uint32_t a = (o->t0 / 32u + j) * 32u; HVX_Vector *t = (HVX_Vector *)(HK_UNIT(o, j) + 4u * SC3_PPE_HP_HEAD); HVX_Vector top = Q6_V_vzero(); const HVX_Vector mag = Q6_Vh_vsplat_R(0x7FFF);
    for (uint32_t r = 0; r < 32u; r += 2u) { HVX_Vector h[2][8];
        for (uint32_t x = 0; x < 2u; x++) { const uint32_t v = a + r + x; const HVX_Vector *q = (const HVX_Vector *)(o->q + (size_t)v * 512u);
            for (uint32_t i = 0; i < 8u; i++) { h[x][i] = seen(o, v) ? pack(q[2u * i], q[2u * i + 1u]) : Q6_V_vzero(); top = Q6_Vh_vmax_VhVh(top, Q6_V_vand_VV(h[x][i], mag)); } }
        for (uint32_t i = 0; i < 8u; i++) { const HVX_VectorPair w = Q6_W_vshuff_VVR(h[1][i], h[0][i], -2); t[32u * i + r / 2u] = Q6_V_lo_W(w); t[32u * i + 16u + r / 2u] = Q6_V_hi_W(w); } }
    for (int r = 64; r >= 2; r >>= 1) top = Q6_Vh_vmax_VhVh(top, Q6_V_vror_VR(top, r));
    return (Q6_R_vextract_VR(top, 0) & 0x7FFF) >= 0x7C00 ? -55 : 0;
}
INL uint32_t hk_blocks(const struct sc3_ppe *o, uint32_t j) { const uint32_t e = (o->t0 / 32u + j) * 32u + 31u; return (seen(o, e < o->M ? e : o->M - 1u) + 31u) / 32u; } /* those the unit's last token sees */
static uint32_t above(const int16_t *s, uint32_t n, int32_t b) { /* how many are > b >= -1; the vectors behind n are padded with -1 */
    const HVX_Vector vb = Q6_Vh_vsplat_R(b), one = Q6_Vh_vsplat_R(1); HVX_Vector a = Q6_V_vzero(); for (uint32_t i = 0; i < (n + 63u) / 64u; i++) { const HVX_Vector v = ((const HVX_Vector *)s)[i]; a = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VhVh(v, vb), a, one); }
    for (int r = 64; r >= 2; r >>= 1) a = Q6_Vh_vadd_VhVh(a, Q6_V_vror_VR(a, r));
    return (uint32_t)Q6_R_vextract_VR(a, 0) & 0xFFFFu;
}
INL float half_of(int32_t b) { __fp16 h; const uint16_t u = (uint16_t)b; memcpy(&h, &u, 2); return (float)h; }
INL int32_t half_bits(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
/* the 512th best score, and the bounds of the band around it. Scores here are without the factor 0.0884; the band is 0.02 + 0.25% of the limit, with it: more than twice what rounding can do (0.010 on real inputs near the limit) */
static int32_t band(struct cand *c, int32_t *down, int32_t *up) {
    int32_t a = (int32_t)c->limit, b = 0x7C00; while (a < b) { const int32_t m = (a + b) / 2; if (above(c->s, c->n, m) < 512u) b = m; else a = m + 1; }
    const float l = half_of(a), w = SC3_PPE_HP_BAND * 11.3137085f + .0025f * l; c->limit = (uint32_t)a; *down = l > w ? half_bits(l - w) - 1 : 0; *up = half_bits(l + w) + 1; if (*down < 0) *down = 0; return a;
}
static void padded(struct cand *c) { for (uint32_t i = c->n; i % 64u; i++) c->s[i] = -1; }
/* the score a new pool must exceed */
static int32_t floor_of(struct cand *c) { int32_t down, up; if (c->n < 512u) return -1; padded(c); band(c, &down, &up); return down - 1; }
/* the same, and only what may still be among the best 512 stays */
static int32_t prune(struct cand *c) {
    const int32_t f = floor_of(c); uint32_t n = 0; for (uint32_t i = 0; i < c->n; i++) { const int32_t s = c->s[i]; const uint32_t p = c->p[i]; c->s[n] = (int16_t)s; c->p[n] = p; n += s > f; }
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
/* a first guess of the score to exceed, from every nth block, up to 64: about 650 pools should. d: two tokens a vector, stride 16 vectors */
static void guess(const HVX_Vector *d, uint32_t blocks, const uint32_t *n, int32_t *fl) {
    const uint32_t step = (blocks + 63u) / 64u, k = blocks / step; const HVX_Vector one = Q6_Vh_vsplat_R(1);
    int32_t lo[2] = { -1, -1 }, hi[2] = { 0x7C00, 0x7C00 }; uint32_t want[2]; for (uint32_t x = 0; x < 2u; x++) want[x] = n[x] ? 650u * k * 32u / n[x] : 0u;
    for (uint32_t i = 0; i < 12u; i++) { const int32_t m0 = (lo[0] + hi[0]) / 2, m1 = (lo[1] + hi[1]) / 2; const HVX_Vector vb = Q6_V_vsplat_R((m0 & 0xFFFF) | m1 << 16); HVX_Vector a = Q6_V_vzero();
        for (uint32_t b = 0; b < k; b++) a = Q6_Vh_condacc_QVhVh(Q6_Q_vcmp_gt_VhVh(d[16u * step * b], vb), a, one);
        for (int r = 64; r >= 4; r >>= 1) a = Q6_Vh_vadd_VhVh(a, Q6_V_vror_VR(a, r));
        const uint32_t c = (uint32_t)Q6_R_vextract_VR(a, 0); if ((c & 0xFFFFu) >= want[0]) lo[0] = m0; else hi[0] = m0; if (c >> 16 >= want[1]) lo[1] = m1; else hi[1] = m1; }
    for (uint32_t x = 0; x < 2u; x++) fl[x] = lo[x];
}
/* blocks from .. to - 1 (at most 16): pools above fl[x] join the candidates of token x, rising. v: 16 vectors in cached memory (threads have little stack) */
INL void gather(const HVX_Vector *d, uint32_t from, uint32_t to, uint32_t base, const int32_t *fl, struct cand *const *c, HVX_Vector *v) {
    const HVX_Vector vb = Q6_V_vsplat_R((fl[0] & 0xFFFF) | fl[1] << 16); HVX_Vector m = Q6_V_vzero(), w[2]; const uint32_t (*bits)[32] = (const uint32_t (*)[32])w;
    for (uint32_t b = from; b < to; b++) { const uint32_t k = b - from; v[k] = d[16u * b]; m = Q6_V_vandor_VQR(m, Q6_Q_vcmp_gt_VhVh(v[k], vb), (int32_t)((k < 8u ? 1u << k : 0x100u << (k - 8u)) * 0x10001u)); } /* bit k of a half word: block k */
    m = flip16(Q6_Vh_vdeal_Vh(m)); /* of either token: for each block its pools 0 to 15, then 16 to 31 */
    { const HVX_VectorPair y = Q6_W_vshuff_VVR(Q6_V_vror_VR(m, 32), m, -2); w[0] = Q6_V_lo_W(y); w[1] = Q6_V_hi_W(y); }
    for (uint32_t x = 0; x < 2u; x++) { uint32_t n = c[x]->n; int16_t *cs = c[x]->s; uint32_t *cp = c[x]->p; for (uint32_t k = 0; k < to - from; k++) { uint32_t g = bits[x][k]; const int16_t *s = (const int16_t *)(v + k) + x; const uint32_t p = base + (from + k) * 32u;
            while (g) { const uint32_t i = (uint32_t)__builtin_ctz(g); g &= g - 1u; cs[n] = s[2u * i]; cp[n++] = p + i; } }
        c[x]->n = n; }
}
/* all pools of token t are in: its list */
static int finish(const struct sc3_ppe *o, uint32_t t, struct cand *c, uint32_t tid) {
    uint32_t *near = sc3_qsa8_room[tid], *todo = near + 2u * (SC3_QSA8_NEAR + 32u), *l = o->list + (size_t)t * 512u, k = 0, sure = 0, g = 0, ties = 0; int32_t down, up; if (c->n < 512u) return -64;
    padded(c); band(c, &down, &up); const uint32_t nv = (c->n + 63u) / 64u; HVX_Vector *h = (HVX_Vector *)near, *hn = h + nv; const HVX_Vector vu = Q6_Vh_vsplat_R(up), vd = Q6_Vh_vsplat_R(down - 1); uint64_t *in = (uint64_t *)(hn + nv);
    for (uint32_t i = 0; i < nv; i++) { const HVX_Vector s = ((const HVX_Vector *)c->s)[i]; const HVX_VectorPred q = Q6_Q_vcmp_gt_VhVh(s, vu); h[i] = lanes16(q); hn[i] = lanes16(Q6_Q_and_QQn(Q6_Q_vcmp_gt_VhVh(s, vd), q)); }
    for (uint32_t i = 0; i < nv; i++) { in[i] = mask64((const uint16_t *)(h + i)); sure += (uint32_t)__builtin_popcountll(in[i]); uint64_t m = mask64((const uint16_t *)(hn + i)); while (m) { todo[k++] = i * 64u + (uint32_t)__builtin_ctzll(m); m &= m - 1u; } }
    if (sure > 512u || sure + k < 512u) return -64;
    if (sure < 512u) { const struct sc3_qsa8_choice ch = { .np = c->n, .n = k, .sure = sure, .k = k }; const float *x = (const float *)(near + SC3_QSA8_NEAR + 32u);
        sc3_qsa8_exact(&ch, o->pools, c->p, c->n, 0u, o->q + (size_t)t * 512u, near, 0u, k); const int32_t b = (int32_t)sc3_qsa8_rank(x, k, 512u - sure, &ties);
        for (uint32_t i = 0; i < k; i++) { int32_t f; memcpy(&f, x + i, 4); if (f < b || (f == b && !ties)) continue; if (f == b) ties--; in[todo[i] / 64u] |= 1ull << (todo[i] % 64u); sure++; } }
    if (sure != 512u) return -64;
    for (uint32_t i = 0; i < nv; i++) { uint64_t m = in[i]; const uint32_t *p = c->p + i * 64u; while (m) { l[g++] = p[__builtin_ctzll(m)]; m &= m - 1u; } }
    return 1;
}
static int hk_pair(const struct sc3_ppe *o, uint32_t j, uint32_t q, uint32_t tid) {
    const uint32_t a = (o->t0 / 32u + j) * 32u + 2u * q, n[2] = { seen(o, a), seen(o, a + 1u) }, most = n[0] > n[1] ? n[0] : n[1], blocks = (most + 31u) / 32u, H = SC3_PPE_HP_HEAD / 128u; if (!most) return 1;
    HVX_Vector *d = (HVX_Vector *)HK_UNIT(o, j) + q; const HVX_Vector z = Q6_V_vzero(); struct cand *c[2] = { (struct cand *)o->cand + a, (struct cand *)o->cand + a + 1u }; int32_t fl[2] = { 0x7FFF, 0x7FFF };
#define SUM(b) Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vmax_VhVh(d[16u * (b)], z), Q6_Vh_vmax_VhVh(d[16u * (b) + H], z)), Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vmax_VhVh(d[16u * (b) + 2u * H], z), Q6_Vh_vmax_VhVh(d[16u * (b) + 3u * H], z))))
    const uint32_t least = n[0] < n[1] ? n[0] : n[1], full = least / 32u; for (uint32_t b = 0; b < full; b++) d[16u * b] = SUM(b);
    if (full < blocks) { static const uint16_t col_[64] __attribute__((aligned(128))) = {
#define C4(k) k, k, k + 1, k + 1, k + 2, k + 2, k + 3, k + 3
            C4(0), C4(4), C4(8), C4(12), C4(16), C4(20), C4(24), C4(28) };
        for (uint32_t b = full; b < blocks; b++) { uint32_t m[2]; for (uint32_t x = 0; x < 2u; x++) m[x] = n[x] <= 32u * b ? 0u : n[x] - 32u * b < 32u ? n[x] - 32u * b : 32u;
            d[16u * b] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(Q6_V_vsplat_R((int32_t)(m[0] | m[1] << 16)), *(const HVX_Vector *)col_), SUM(b), Q6_Vh_vsplat_R(-1)); } } /* what a token does not see: -1 */
#undef SUM
    int32_t first[2] = { -1, -1 }; uint32_t start = 0; static struct cand none; /* stays empty: nothing exceeds 0x7FFF */
    for (uint32_t x = 0; x < 2u; x++) { if (!n[x]) { c[x] = &none; continue; } if (!o->base) { c[x]->n = c[x]->limit = 0u; start = 1u; fl[x] = -1; } else fl[x] = floor_of(c[x]); }
    if (start && least > 1024u) { guess(d, blocks, n, first); fl[0] = first[0]; fl[1] = first[1]; }
    for (uint32_t b = 0; b < blocks; b += 16u) {
        for (uint32_t x = 0; x < 2u; x++) if (n[x] && c[x]->n > SC3_PPE_HP_CAND - 512u) { const int32_t f = prune(c[x]); if (f > fl[x]) fl[x] = f; if (c[x]->n > SC3_PPE_HP_CAND - 512u) return -65; }
        gather(d, b, b + 16u < blocks ? b + 16u : blocks, o->base, fl, c, (HVX_Vector *)sc3_qsa8_room[tid]); }
    for (uint32_t x = 0; x < 2u; x++) if (start && n[x] && first[x] >= 0 && floor_of(c[x]) < first[x]) { /* guessed too high, pools of the band are missing: all over again for this token */
        fl[x] = -1; fl[x ^ 1u] = 0x7FFF; c[x]->n = c[x]->limit = 0u;
        for (uint32_t b = 0; b < blocks; b += 16u) { if (c[x]->n > SC3_PPE_HP_CAND - 512u) { fl[x] = prune(c[x]); if (c[x]->n > SC3_PPE_HP_CAND - 512u) return -65; } gather(d, b, b + 16u < blocks ? b + 16u : blocks, o->base, fl, c, (HVX_Vector *)sc3_qsa8_room[tid]); } }
    for (uint32_t x = 0; x < 2u; x++) if (n[x] && (o->pos + a + x + 1u) / 4u <= o->base + SC3_PPE_HP_POOLS) { const int rc = finish(o, a + x, c[x], tid); if (rc != 1) return rc; }
    return 1;
}
INL uint32_t got(const atomic_uint *a) { return atomic_load_explicit(a, memory_order_acquire); }
INL void put(atomic_uint *a, uint32_t v) { asm volatile("syncht" ::: "memory"); atomic_store_explicit(a, v, memory_order_release); }
void sc3_ppe_score_reset(struct sc3_ppe *o) { for (uint32_t i = 0; i < SC3_PPE_HP_RING; i++) { atomic_store(&o->hp[i].at, 2u * i); atomic_store(&o->hp[i].done, 0u); atomic_store(&o->hp[i].in, 0u); } atomic_store(&o->scored, 0u); memset(o->hth, 0, sizeof o->hth);
    HVX_Vector *b = (HVX_Vector *)(o->vtcm + SC3_PPE_HP_BIAS); b[0] = Q6_V_vsplat_R(0x3C00); b[1] = Q6_V_vzero(); }
/* a step of IDX_HSCORE: 1 did something, 0 waits, 2 nothing left, or an error. Thread 7 has HMX. at: 2 j free for unit j, 2 j + 1 its queries are there */
int sc3_ppe_score_poll(struct sc3_ppe *o, uint32_t tid) {
    const uint32_t units = (o->M + 31u) / 32u - o->t0 / 32u; uint32_t *have = &o->hth[tid].have, *k = &o->hth[tid].k; int rc = atomic_load_explicit(&o->err, memory_order_acquire); if (rc) return rc;
    if (tid == SC3_PPE_NT - 1u) { const uint32_t j = *k; if (j == units) return 2; if (got(&o->hp[j % SC3_PPE_HP_RING].at) != 2u * j + 1u) return 0;
        for (uint32_t h = 0; h < 4u; h++) hmx_mul(HK_UNIT(o, j) + h * SC3_PPE_HP_HEAD, HK_UNIT(o, j) + 4u * SC3_PPE_HP_HEAD + h * 4u * TILE, HK_TILES(o), o->vtcm + SC3_PPE_HP_BIAS, 1u, hk_blocks(o, j), 4u);
        put(&o->scored, j + 1u); *k = j + 1u; return 1; }
    if (!*have) { *k = take(o); *have = 1u; }
    const uint32_t s = *k / 17u, i = *k % 17u; if (s >= units + HK_LAG) return 2;
    if (!i) { if (s < units) { if (got(&o->hp[s % SC3_PPE_HP_RING].at) != 2u * s) return 0; if ((rc = hk_queries(o, s)) != 0) goto bad; put(&o->hp[s % SC3_PPE_HP_RING].at, 2u * s + 1u); } }
    else if (s >= HK_LAG) { const uint32_t j = s - HK_LAG; if (got(&o->scored) <= j) return 0; if ((rc = hk_pair(o, j, i - 1u, tid)) < 0) goto bad; asm volatile("syncht" ::: "memory");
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
static void hm_results(const struct sc3_ppe *o, uint32_t j, uint32_t part) {
    for (uint32_t r = part * 4u; r < part * 4u + 4u; r++) { const uint32_t t = j * 32u + r; if (t >= o->M) return; const HVX_Vector *y = (const HVX_Vector *)(HM_UNIT(o, j) + 64u * TILE) + r / 2u; HVX_UVector *k = (HVX_UVector *)(o->raw + (size_t)(o->pos + t) * 128u);
        for (uint32_t i = 0; i < 2u; i++) k[i] = r & 1u ? Q6_Vh_vpacko_VwVw(y[32u * i + 16u], y[32u * i]) : Q6_Vh_vpacke_VwVw(y[32u * i + 16u], y[32u * i]);
        if (!o->list || t < o->t0) continue;
        HVX_Vector *q = (HVX_Vector *)(o->q + (size_t)t * 512u); y += 64;
        for (uint32_t i = 0; i < 16u; i++) { const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(y[16u * i]); q[i] = r & 1u ? Q6_V_hi_W(w) : Q6_V_lo_W(w); }
        sc3_qsa_pp_norm((float *)q, o->q_norm, o->eps, o->rope + (size_t)(o->pos + t) * 64u); }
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
    else if (s >= HK_LAG) { const uint32_t j = s - HK_LAG; if (got(&o->scored) <= j) return 0; hm_results(o, j, i - 8u);
        if (atomic_fetch_add_explicit(&o->hp[j % SC3_PPE_HP_RING].done, 1u, memory_order_acq_rel) == 7u) { atomic_store_explicit(&o->hp[j % SC3_PPE_HP_RING].done, 0u, memory_order_relaxed); put(&o->hp[j % SC3_PPE_HP_RING].at, 2u * (j + SC3_PPE_HP_RING)); } }
    *have = 0u; return 1;
}
