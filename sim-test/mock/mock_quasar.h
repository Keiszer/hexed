/* The DSP side of sc3_quasar_dev_main in double, computed from the tables and packed weights the harness wrote into the arenas.
 * MOCK_BUG=1 one GDN weight row wrong, 2 chain leaves attention state from a wrong layer, 7 and 8 as in mock.c, 9 MoE accepts NaN. */
void q_unpack_init(void); void q_unpack_row(uint32_t, uint64_t, uint64_t, const uint8_t *, uint64_t, float *);
static void kvq(double *v) { for (int i = 0; i < 256; i += 32) { float a = 0; for (int j = 0; j < 32; j++) a = fmaxf(a, fabsf((float)v[i+j])); const float d = a / 127; for (int j = 0; j < 32; j++) v[i+j] = d > 0 ? (double)roundf((float)v[i+j] / d) * d : 0; } } /* the engine's 8-bit attention cache: one scale per 32 */
static double qsg(double x) { return 1 / (1 + exp(-x)); }
/* what extended memory is known to accept: whole multiples of 2 MiB up to 512 MiB, registered as extended through the effective domain */
static struct sc3_ctx mc; static uint32_t mtot;
static uint32_t map_rc(uint32_t i) { const struct sc3_arena *t = (void *)(B[0] + ((struct sc3_header *)B[0])->ma_arena_table_off); const int x = t[i].kind == SC3_ARENA_KIND_W_EXT; return x != mext[i] || (x && (Z[i] > 536870912u || Z[i] % 2097152u || mdom[i] != 100000)) || mdom[i] != mdom[0] ? 1001u + i : 0; }
int engine_iface_session_add_arenas(remote_handle64 h, uint32_t first, uint32_t n, uint32_t f0, uint64 z0, uint32_t f1, uint64 z1, uint32_t f2, uint64 z2, uint32_t f3, uint64 z3, uint32_t f4, uint64 z4, uint32_t f5, uint64 z5, uint32_t f6, uint64 z6, uint32_t f7, uint64 z7, int32_t *stage, uint32_t *arc, uint64 *va) {
    const uint64_t slots[8] = { z0, z1, z2, z3, z4, z5, z6, z7 }; const uint32_t fds[8] = { f0, f1, f2, f3, f4, f5, f6, f7 }; const struct sc3_arena *t = (void *)(B[0] + H->ma_arena_table_off); *va = 0; *stage = SC3_STAGE_SIZE;
    if (mc.n_mapped >= mtot) { *arc = 9102; return 0; } if (!n || n > 8) { *arc = 9104; return 0; } if (first != mc.n_mapped) { *arc = 9105; return 0; }
    for (uint32_t k = 0; k < n; k++) { const uint32_t i = first + k; if (i >= mtot) { *arc = 9106; return 0; } if (!place(i, (int)fds[k]) || slots[k] != t[i].size || slots[k] != Z[i]) { *arc = 9107 + i; return 0; } if ((*arc = map_rc(i))) { *stage = SC3_STAGE_MAP; return 0; } mc.arena_base[i] = B[i]; mc.n_mapped++; }
    if (mc.n_mapped < mtot) { *stage = SC3_STAGE_INCOMPLETE; return 0; }
    mc.s_base = mc.s_bases[0] = B[mtot - 1]; const int32_t st = sc3_ma_stage48(&mc, H->s_size, arc); *stage = st ? st : SC3_STAGE_OK; return 0; }
int engine_iface_session_init_ma(remote_handle64 h, uint64 qid, uint32_t nth, uint32_t f0, uint64 z0, uint32_t f1, uint64 z1, uint32_t f2, uint64 z2,
    uint32_t f3, uint64 z3, uint32_t f4, uint64 z4, uint32_t f5, uint64 z5, uint32_t f6, uint64 z6, uint32_t f7, uint64 z7, uint32_t sf, uint64 sz,
    int32_t *stage, uint32_t *i1, uint32_t *i2, uint32_t *i3, uint32_t *arc, uint32_t *wt, uint64 *vb, uint32_t *vs, uint64 *wv, uint64 *sv) {
    
#define c mc
    const uint64_t slots[8] = { z0, z1, z2, z3, z4, z5, z6, z7 }; const uint32_t fds[8] = { f0, f1, f2, f3, f4, f5, f6, f7 }; int32_t st = SC3_STAGE_OK; uint32_t ar = 0, nw = 0;
    while (nw < 8 && slots[nw]) nw++; for (uint32_t i = 0; i < nw; i++) if (!place(i, (int)fds[i])) { printf("MOCK_CHECK_FAIL arena %u\n", i); *stage = 46; return 0; }
    H = (struct sc3_header *)B[0];
    for (uint32_t i = 0; i < nw; i++) if ((int)fds[i] != fd_at(i) || slots[i] != Z[i]) { printf("MOCK_CHECK_FAIL arena %u\n", i); *stage = 46; return 0; }
    const uint32_t nslot = nw; nw = H->ma_n_weight_arenas; const int whole = nw <= 8; if (nslot != (whole ? nw : 8) || (int)nw + 1 != live()) { printf("MOCK_CHECK_FAIL slots\n"); *stage = 46; return 0; }
    for (uint32_t i = 0; i < nslot; i++) if ((*arc = map_rc(i))) { *stage = SC3_STAGE_MAP; return 0; }
    SARENA = nw; mtot = nw + 1; if (whole && !place(nw, (int)sf)) { printf("MOCK_CHECK_FAIL S arena\n"); *stage = 46; return 0; }
    if (whole ? (int)sf != fd_at(nw) || sz != Z[nw] : sf || sz) { printf("MOCK_CHECK_FAIL S arena\n"); *stage = 46; return 0; }
    c.w_base = B[0]; c.s_base = c.s_bases[0] = whole ? B[nw] : NULL; c.n_w_arenas = nw; c.n_s_arenas = 1; c.n_mapped = whole ? nw + 1 : 8; c.s_sizes[0] = c.s_size = sz; for (uint32_t i = 0; i < c.n_mapped; i++) c.arena_base[i] = B[i];
    if (bug == 18) { struct sc3_header *h_ = (struct sc3_header *)B[0]; ((struct sc3_fa_layer *)(B[0] + h_->fa_tab_off))->rope_arena = 3; } if (bug == 19) { struct sc3_header *h_ = (struct sc3_header *)B[0]; h_->desc[((struct sc3_gdn_layer *)(B[0] + h_->gdn_tab_off))->qkvz_desc].arena_id = 3; }
    if (real_checks(&c, nth, nw, 1, z0, sz, slots, whole, &st, &ar)) { printf("ENGINE_CHECK_REFUSED stage=%d arena_rc=%u\n", st, ar); *stage = st; *arc = ar; return 0; }
    printf("ENGINE_CHECKS_OK\n"); q_unpack_init(); *stage = whole ? SC3_STAGE_OK : SC3_STAGE_INCOMPLETE; *arc = 0; *vs = 8388608; return 0;
#undef c
}
static struct { const uint8_t *p; uint32_t R; float *w; } qc[8192]; static int nqc; static size_t qbytes;
static const float *qmat(uint32_t mode, uint32_t R, uint32_t K, const uint8_t *p) {
    for (int i = 0; i < nqc; i++) if (qc[i].p == p && qc[i].R == R) return qc[i].w;
    static size_t lim; if (!lim) lim = getenv("MOCK_CACHE") ? strtoull(getenv("MOCK_CACHE"), 0, 10) : 3000000000ull; if (qbytes > lim || nqc == 8192) { for (int i = 0; i < nqc; i++) free(qc[i].w); nqc = 0; qbytes = 0; }
    float *w = malloc((size_t)R * K * 4);
    #pragma omp parallel for num_threads(4)
    for (uint32_t r = 0; r < R; r++) if (mode == 703u) for (uint32_t c = 0; c < K; c++) { uint32_t u = (uint32_t)((const uint16_t *)p)[(size_t)r * K + c] << 16; memcpy(w + (size_t)r * K + c, &u, 4); } else q_unpack_row(mode, R, K, p, r, w + (size_t)r * K);
    qc[nqc].p = p; qc[nqc].R = R; qc[nqc++].w = w; qbytes += (size_t)R * K * 4; return w; }
static void qmul(uint32_t desc, uint64_t add, const double *x, double *y) { /* inputs rounded as the engine's kernels round them */
    const struct sc3_desc *d = H->desc + desc; int raw = d->mode == 701 && d->R == 64; /* GDN's beta/alpha is stored as plain rows; a router with 64 experts is not */ for (uint32_t l = 0; raw && l < H->moe_n_layers; l++) raw = ((const struct sc3_moe_layer *)(B[0] + H->moe_tab_off))[l].router_desc != desc; const uint32_t g = raw || d->mode == 701 || d->mode == 702 || d->mode == 703 || d->mode == 700 ? 0 : 32; double xq[4096]; memcpy(xq, x, d->K * 8);
    for (uint32_t i = 0; g && i < d->K; i += g) { double a = 0; for (uint32_t j = 0; j < g; j++) a = fmax(a, fabs(x[i+j])); for (uint32_t j = 0; j < g; j++) xq[i+j] = a < 1e-30 ? 0 : round(x[i+j] / a * 127) * a / 127; }
    if (!raw && d->mode != 703u && (size_t)d->R * d->K * 4 > (getenv("MOCK_CACHE") ? strtoull(getenv("MOCK_CACHE"), 0, 10) : 3000000000ull)) { /* larger than all that may be kept (the output layer is 2 GB in floats): row by row */
        #pragma omp parallel for num_threads(4)
        for (uint32_t r = 0; r < d->R; r++) { float w[4096]; double s = 0; q_unpack_row(d->mode, d->R, d->K, B[d->arena_id] + d->blob_off + add, r, w); for (uint32_t i = 0; i < d->K; i++) s += w[i] * xq[i]; y[r] = s; }
        return; }
    const float *w = qmat(raw ? 703u : d->mode, d->R, d->K, B[d->arena_id] + d->blob_off + add);
    #pragma omp parallel for num_threads(4)
    for (uint32_t r = 0; r < d->R; r++) { double s = 0; for (uint32_t i = 0; i < d->K; i++) s += w[(size_t)r * d->K + i] * xq[i]; y[r] = s; } }
/* sizes from the matrices, as layout_tag 2 has them; MOCK_BUG=20: expert 1 of such a layer read one place too far */
static void qmoe(uint32_t l, const double *x, float *y) {
    const struct sc3_moe_layer *m = (const struct sc3_moe_layer *)(B[0] + H->moe_tab_off) + l; const uint32_t N = m->n_experts, T = m->topk, D = H->desc[m->router_desc].K, FF = H->desc[m->gate_desc].R; const int sh = m->shexp_gate_desc != SC3_MOE_NONE;
    static double lg[512], g[4096], u[4096], h[4096], d[4096], o[4096]; double w[32], sel = 0, mx = -1e300; uint32_t id[32]; memset(o, 0, sizeof o);
    qmul(m->router_desc, 0, x, lg); for (uint32_t i = 0; i < N; i++) mx = fmax(mx, lg[i]); for (uint32_t i = 0; i < N; i++) lg[i] = exp(lg[i] - mx);
    for (uint32_t k = 0; k < T; k++) { int b = -1; for (uint32_t i = 0; i < N; i++) { int q = 0; for (uint32_t j = 0; j < k; j++) q |= id[j] == i; if (!q && (b < 0 || lg[i] > lg[b])) b = (int)i; } id[k] = (uint32_t)b; sel += w[k] = lg[b]; }
    double dot = 0; const int vec = sh && m->shexp_gate_vec_off != SC3_MOE_NONE; if (vec) { const float *gv = (const float *)(B[m->shexp_gate_arena] + m->shexp_gate_vec_off); for (uint32_t i = 0; i < D; i++) dot += gv[i] * x[i]; }
    for (uint32_t k = 0; k < T + (uint32_t)sh; k++) { const int s = k == T; const uint64_t e = s ? 0 : id[k] + (bug == 20 && m->layout_tag == 2 && k == 1 && id[k] + 1 < N); const uint32_t W = s ? H->desc[m->shexp_gate_desc].R : FF;
        qmul(s ? m->shexp_gate_desc : m->gate_desc, e * m->stride_gate, x, g); qmul(s ? m->shexp_up_desc : m->up_desc, e * m->stride_up, x, u); for (uint32_t i = 0; i < W; i++) h[i] = g[i] * qsg(g[i]) * u[i]; qmul(s ? m->shexp_down_desc : m->down_desc, e * m->stride_down, h, d); for (uint32_t i = 0; i < D; i++) o[i] += d[i] * (!s ? w[k] / sel : vec ? qsg(dot) : 1); }
    for (uint32_t i = 0; i < D; i++) y[i] = (float)o[i]; }
static uint64_t gslot; /* bytes from the first state slot */
static void qgdn(uint32_t l, const double *x, float *y) {
    const struct sc3_gdn_layer *g = (const struct sc3_gdn_layer *)(B[0] + H->gdn_tab_off) + l; static double q[12288], ba[64], c[8192], o[4096], z[4096], yy[2048]; float *ring = (float *)(B[g->state_arena] + g->ring_off + gslot), *S = (float *)(B[g->state_arena] + g->state_off + gslot);
    const float *cv = (const float *)(B[g->conv1d_arena] + g->conv1d_off), *dt = (const float *)(B[0] + g->dt_bias_off), *sa = (const float *)(B[0] + g->ssm_a_off), *nr = (const float *)(B[0] + g->ssm_norm_off);
    qmul(g->qkvz_desc, 0, x, q); qmul(g->ba_desc, 0, x, ba); if (bug == 1) q[77] *= 1.5;
    for (int i = 0; i < 8192; i++) { const double s = (double)ring[i]*cv[i] + (double)ring[8192+i]*cv[8192+i] + (double)ring[16384+i]*cv[16384+i] + q[i]*cv[24576+i]; c[i] = s * qsg(s); ring[i] = ring[8192+i]; ring[8192+i] = ring[16384+i]; ring[16384+i] = (float)q[i]; }
    for (int h = 0; h < 32; h++) { double s = 0; for (int i = 0; i < 128; i++) s += c[h*128+i]*c[h*128+i]; s = 1 / sqrt(s + 1e-6); for (int i = 0; i < 128; i++) c[h*128+i] *= s; }
    for (int h = 0; h < 32; h++) { const double e = ba[32+h] + dt[h], dec = exp(log1p(exp(e)) * sa[h]), be = qsg(ba[h]), *qh = c + h%16*128, *kh = c + 2048 + h%16*128, *vh = c + 4096 + h*128; double s = 0;
        for (int j = 0; j < 128; j++) { float *r = S + h*16384 + j*128; double dk = 0, dq = 0; for (int i = 0; i < 128; i++) dk += dec*r[i]*kh[i]; const double de = (vh[j] - dk) * be; for (int i = 0; i < 128; i++) { r[i] = (float)(dec*r[i] + de*kh[i]); dq += r[i]*qh[i]; } o[h*128+j] = dq / sqrt(128.0); s += o[h*128+j]*o[h*128+j]; }
        s = 1 / sqrt(s / 128 + 1e-6); for (int i = 0; i < 128; i++) z[h*128+i] = o[h*128+i] * s * nr[i] * qsg(q[8192+h*128+i]); }
    qmul(g->ssm_out_desc, 0, z, yy); for (int i = 0; i < 2048; i++) y[i] = (float)yy[i]; }
static void qrot(const double *x, const float *w, const float *tab, double *y) { double s = 0; for (int i = 0; i < 256; i++) s += x[i]*x[i]; s = 1 / sqrt(s / 256 + 1e-6); for (int i = 0; i < 256; i++) y[i] = x[i]*s*w[i]; for (int i = 0; i < 32; i++) { const double c = tab[i], n = tab[i+32], a = y[i], b = y[i+32]; y[i] = a*c - b*n; y[i+32] = a*n + b*c; } }
/* MOCK_ROWS=1: cached rows live only in the state area, 288 bytes each at the engine's places (32 bytes and their scale, 8 times), and every step reads them from there, so that a saved state can be tried */
static void qrow_put(uint8_t *r, const double *v) { for (int i = 0; i < 256; i += 32, r += 36) { float a = 0; for (int j = 0; j < 32; j++) a = fmaxf(a, fabsf((float)v[i+j])); const float d = a / 127; memcpy(r, &d, 4); for (int j = 0; j < 32; j++) ((int8_t *)r)[4 + j] = d > 0 ? (int8_t)roundf((float)v[i+j] / d) : 0; } }
static void qrow_get(const uint8_t *r, double *v) { for (int i = 0; i < 256; i += 32, r += 36) { float d; memcpy(&d, r, 4); for (int j = 0; j < 32; j++) v[i+j] = ((const int8_t *)r)[4 + j] * (double)d; } }
static void qfa(uint32_t l, uint32_t t, const double *x, float *y) {
    const struct sc3_fa_layer *f = (const struct sc3_fa_layer *)(B[0] + H->fa_tab_off) + l; static double K[10][1024][2][256], V[10][1024][2][256], q[8192], k[512], v[512], qn[256], g[4096], yy[2048], sc[1024]; const float *tab = (const float *)(B[f->rope_arena] + f->rope_tab_off) + 64u * t;
    double A; memcpy(&A, &(double){0}, 8); float sf; memcpy(&sf, &f->scale_bits, 4); qmul(f->wq_desc, 0, x, q); qmul(f->wk_desc, 0, x, k); qmul(f->wv_desc, 0, x, v);
    for (int h = 0; h < 2; h++) { qrot(k + h*256, (const float *)(B[0] + f->k_norm_off), tab, K[l][t][h]); memcpy(V[l][t][h], v + h*256, 2048);
        if (getenv("MOCK_ROWS")) { uint8_t *a = B[f->kv_arena] + (uint64_t)h * (f->kv_seq_max / 16u) * 4608u; qrow_put(a + f->k_cache_off + t * 288u, K[l][t][h]); qrow_put(a + f->v_cache_off + t * 288u, V[l][t][h]); for (uint32_t s = 0; s <= t; s++) { qrow_get(a + f->k_cache_off + s * 288u, K[l][s][h]); qrow_get(a + f->v_cache_off + s * 288u, V[l][s][h]); } }
        kvq(K[l][t][h]); kvq(V[l][t][h]); }
    for (int h = 0; h < 16; h++) { double m = -1e30, z = 0; qrot(q + h*512, (const float *)(B[0] + f->q_norm_off), tab, qn); for (uint32_t s = 0; s <= t; s++) { double d = 0; for (int i = 0; i < 256; i++) d += qn[i]*K[l][s][h/8][i]; sc[s] = d * sf; m = fmax(m, sc[s]); } for (uint32_t s = 0; s <= t; s++) z += sc[s] = exp(sc[s] - m); for (int i = 0; i < 256; i++) { double a = 0; for (uint32_t s = 0; s <= t; s++) a += sc[s]*V[l][s][h/8][i]; g[h*256+i] = a / z * qsg(q[h*512+256+i]); } }
    if (!getenv("MOCK_ROWS")) ((float *)(B[f->kv_arena] + f->k_cache_off))[t] = (float)K[l][t][0][0]; qmul(f->wo_desc, 0, g, yy); for (int i = 0; i < 2048; i++) y[i] = (float)yy[i]; }
#ifdef SC3_QWEN4_PLE
/* MOCK_BUG 14: the history is read one token off; 15: a refused input still advances it; 16: a chained call skips the step
 * Two tokens (mode = 2): 49: the second result is off; 50: the second token gets the first one's table rows; 51: three tokens are accepted */
static void qple_at(const float *e, float *res);
static void qple(const struct sc3_req *r) {
    if (!(H->ma_flags & SC3_MA_FLAG_PLE)) { R.status = SC3_ST_BAD_OP; return; } if (r->token || r->flags || r->pos) { R.status = SC3_ST_BAD_ARG; return; }
    float *e0 = (float *)(B[SARENA] + SC3_PLE_IN_OFF(H)), *r0 = (float *)(B[SARENA] + SC3_HC_RES_OFF(H));
#ifdef SC3_TWO_TOK
    if (r->mode > 2u) { R.status = bug == 51 ? SC3_ST_OK : SC3_ST_BAD_ARG; return; }
    if (r->mode == 2u) { float *e1 = (float *)(B[SARENA] + SC3_PLE_IN2_OFF(H)), *r1 = (float *)(B[SARENA] + SC3_HC_TOK_OFF(H)); int bad = 0;
        for (int i = 0; i < 2048; i++) bad |= !isfinite(e0[i]) || !isfinite(e1[i]); for (int i = 0; i < 8192; i++) bad |= !isfinite(r0[i]) || !isfinite(r1[i]);
        if (bad) { R.status = SC3_ST_GEMV_BAD; R.aux = 55; return; } qple_at(e0, r0); qple_at(bug == 50 ? e0 : e1, r1); if (bug == 49) r1[7] += 1e-3f; return; }
#endif
    qple_at(e0, r0); }
static void qple_at(const float *e, float *res) {
    const struct sc3_ple *p = (const struct sc3_ple *)(B[0] + H->ple_off); float *hs = (float *)(B[p->state_arena] + p->state_off + 128); uint32_t *n = (uint32_t *)(B[p->state_arena] + p->state_off); const uint8_t *w = B[p->arena];
    const float *nk = (const float *)(w + p->norm_key_off), *nq = (const float *)(w + p->norm_query_off), *nc = (const float *)(w + p->norm_conv_off), *cv = (const float *)(w + p->conv_off); static double x[2048], k[8192], v[2048]; int bad = 0;
    for (int i = 0; i < 2048; i++) bad |= !isfinite(x[i] = e[i]); for (int i = 0; i < 8192; i++) bad |= !isfinite(res[i]); if (bad) { if (bug == 15) ++*n; R.status = SC3_ST_GEMV_BAD; R.aux = 55; return; }
    qmul(p->key_desc, 0, x, k); qmul(p->value_desc, 0, x, v); double vv = 0; for (int i = 0; i < 2048; i++) vv += v[i] * v[i]; const uint32_t t = *n;
    for (int s = 0; s < 4; s++) { double a = 0, q = 0, d = 0; for (int i = s*2048; i < s*2048+2048; i++) { a += k[i]*k[i]; q += (double)res[i]*res[i]; d += k[i]*nk[i]*res[i]*nq[i]; } d /= sqrt((a/2048 + 1e-6) * (q/2048 + 1e-6) * 2048); const double g = d ? qsg(copysign(sqrt(fmax(fabs(d), 1e-6)), d)) : 0.5, m = g / sqrt(g*g*vv/2048 + 1e-6);
        for (int i = s*2048; i < s*2048+2048; i++) { double y = 0; const double xn = v[i%2048]*m*nc[i]; for (uint32_t j = 0; j < 3; j++) { const uint32_t back = 9 - 3*j - (bug == 14); y += hs[(t + 9 - back) % 9 * 8192 + i] * (double)cv[j*8192+i]; } y += xn * cv[3*8192+i]; hs[t % 9 * 8192 + i] = (float)xn; res[i] = (float)(res[i] + v[i%2048]*g + y*qsg(y)); } }
    ++*n; }
#endif
#ifdef SC3_TWO_TOK
/* Several tokens per pass. MOCK_BUG 30: the copy after the first token is missing; 31: a pass's second result is off; 32: a refused pass moves the state */
static void qloop(const struct sc3_req *r) {
    const struct sc3_gdn_layer *g = (const struct sc3_gdn_layer *)(B[0] + H->gdn_tab_off) + r->token; const uint32_t per = r->mode > 1u ? r->mode : 1u, slots = 1u + SC3_GDN_SPARE(g), len = 98304u + 2097152u; uint32_t cur = 0;
    if (r->token >= H->gdn_n_layers || !r->pos || r->pos > 256u) { R.status = SC3_ST_BAD_ARG; return; } if (per > 4u || r->R > 1u || (r->R && per > slots)) { R.status = SC3_ST_GEMV_BAD; R.aux = 51; return; }
    const float *X = (const float *)(B[SARENA] + SC3_GDN_TL_ACT_OFF(H)); float *Y = (float *)(B[SARENA] + SC3_GDN_TL_OUT_OFF(H));
    for (uint32_t m = 0; m < r->pos; m += per) { const uint32_t n = r->pos - m < per ? r->pos - m : per;
        for (uint32_t i = 0; i < n * 2048u; i++) if (!isfinite(X[m * 2048u + i])) { if (bug == 32) ((float *)(B[g->state_arena] + g->state_off))[5] += 1; R.status = SC3_ST_GEMV_BAD; R.aux = 55; return; }
        for (uint32_t i = 0; i < n; i++) { double x[2048]; for (int k = 0; k < 2048; k++) x[k] = X[(m + i) * 2048u + (uint32_t)k];
            if (i && r->R) { const uint32_t to = (cur + 1u) % slots; uint8_t *b = B[g->state_arena] + g->ring_off; memcpy(b + (uint64_t)to * g->reserved, b + (uint64_t)cur * g->reserved, len); if (bug == 30) memset(b + (uint64_t)cur * g->reserved, 0, 4096); cur = to; }
            gslot = (uint64_t)cur * g->reserved; qgdn(r->token, x, Y + (m + i) * 2048u); gslot = 0; if (bug == 31 && i == 1) Y[(m + i) * 2048u + 9] += 1e-4f; } } }
#endif
#ifdef SC3_TWO_TOK
/* The MoE token loop. MOCK_BUG 33: a pair's second result is off; 34: a pair's second token gets the first one's weights; 35: NaN in a second token is accepted */
static void qmloop(const struct sc3_req *r) {
    if (r->token >= H->moe_n_layers || !r->pos || r->pos > 256u || r->flags > 255u || r->flags + r->pos > 256u || r->mode > 2u) { R.status = SC3_ST_BAD_ARG; return; } if (H->stage_off < H->kv_k_off || H->stage_off - H->kv_k_off < SC3_MOE_TL_BYTES) { R.status = SC3_ST_GEMV_BAD; R.aux = 47; return; }
    uint8_t *s = B[SARENA]; const float *X = (const float *)(s + SC3_MOE_TL_ACT_OFF(H)); float *Y = (float *)(s + SC3_MOE_TL_OUT_OFF(H)), *L = (float *)(s + SC3_MOE_TL_LOGITS_OFF(H)), *W = (float *)(s + SC3_MOE_TL_WGT_OFF(H)); uint32_t *I = (uint32_t *)(s + SC3_MOE_TL_IDS_OFF(H)); uint64_t *rt = (uint64_t *)(s + SC3_MOE_TL_RTICKS_OFF(H)), *tt = (uint64_t *)(s + SC3_MOE_TL_TICKS_OFF(H));
    const struct sc3_moe_layer *m = (const struct sc3_moe_layer *)(B[0] + H->moe_tab_off) + r->token; const uint32_t end = r->flags + r->pos;
    for (uint32_t t = r->flags, k = 0; t < end; t++, k++) { const int in = r->mode == 2u && (k & 1u || t + 1 < end), second = in && (k & 1u); double x[2048], lg[256], p[256], mx = -1e300, sum = 0, sel = 0;
        for (int i = 0; i < 2048; i++) if (!isfinite(x[i] = X[t * 2048u + (uint32_t)i])) { if (bug == 35 && second) x[i] = 0; else { R.status = SC3_ST_GEMV_BAD; R.aux = 55; return; } }
        qmoe(r->token, x, Y + t * 2048u); qmul(m->router_desc, 0, x, lg); for (int i = 0; i < 256; i++) { L[t * 256u + (uint32_t)i] = (float)lg[i]; mx = fmax(mx, lg[i]); } for (int i = 0; i < 256; i++) sum += p[i] = exp(lg[i] - mx);
        for (uint32_t c = 0; c < 8; c++) { int b = 0; for (int i = 1; i < 256; i++) if (p[i] > p[b]) b = i; I[t * 8 + c] = (uint32_t)b; W[t * 8 + c] = (float)(p[b] / sum); sel += p[b] / sum; p[b] = -1; } for (uint32_t c = 0; c < 8; c++) W[t * 8 + c] /= (float)sel;
        if (bug == 33 && second) Y[t * 2048u + 9] += 1e-4f; if (bug == 34 && second) memcpy(W + t * 8, W + t * 8 - 8, 32); rt[t] = in ? 0 : 1; tt[t] = 1; } }
#endif
#ifdef SC3_PP_BATCH
/* A batch of prompt tokens. MOCK_BUG 55: one result is off; 56: small batches differ in the last bit; 57: infinity is accepted; 58: a wrong expert; 59: only NaN is accepted */
static void qbatch(const struct sc3_req *r) {
    if (r->token >= H->moe_n_layers || r->flags || r->R > SC3_PP_MAX_M || !r->pos || r->pos > r->R || SC3_PP_X_OFF(H) + SC3_PP_BYTES(r->R, H->ma_flags) > H->s_size) { R.status = SC3_ST_BAD_ARG; return; }
    uint8_t *s = B[SARENA]; const __fp16 *X = (const __fp16 *)(s + SC3_PP_X_OFF(H)); __fp16 *Y = (__fp16 *)(s + SC3_PP_Y_OFF(H, r->R, r->pos)); uint32_t *I = (uint32_t *)(s + SC3_PP_IDS_OFF(H, r->R)); float *W = (float *)(s + SC3_PP_WGT_OFF(H, r->R)); uint64_t *tk = (uint64_t *)(s + SC3_PP_TICKS_OFF(H, r->R));
    const struct sc3_moe_layer *m = (const struct sc3_moe_layer *)(B[0] + H->moe_tab_off) + r->token; static struct memo { __fp16 x[2048], y[2048]; uint32_t id[8]; float w[8]; int set; } *mm[8]; if (!mm[r->token]) mm[r->token] = calloc(SC3_PP_MAX_M, sizeof **mm);
    for (size_t i = 0; i < (size_t)r->pos * 2048; i++) if (!isfinite((float)X[i]) && bug != 57 && !(bug == 59 && isnan((float)X[i]))) { R.status = SC3_ST_GEMV_BAD; R.aux = 55; return; }
    for (uint32_t t = 0; t < r->pos; t++) { struct memo *e = mm[r->token] + t; if (!e->set || memcmp(e->x, X + t * 2048u, 4096)) { double x[2048], lg[256]; float y[2048]; for (int i = 0; i < 2048; i++) x[i] = (float)X[t * 2048u + (uint32_t)i]; qmoe(r->token, x, y); for (int i = 0; i < 2048; i++) e->y[i] = (__fp16)y[i]; memcpy(e->x, X + t * 2048u, 4096); e->set = 1;
            double mx = -1e300, sel = 0; qmul(m->router_desc, 0, x, lg); for (int i = 0; i < 256; i++) mx = fmax(mx, lg[i]); for (int i = 0; i < 256; i++) lg[i] = exp(lg[i] - mx); for (int c = 0; c < 8; c++) { int b = 0; for (int i = 1; i < 256; i++) if (lg[i] > lg[b]) b = i; e->id[c] = (uint32_t)b; e->w[c] = (float)lg[b]; sel += lg[b]; lg[b] = -1; } for (int c = 0; c < 8; c++) e->w[c] /= (float)sel; }
        memcpy(Y + t * 2048u, e->y, 4096); memcpy(I + t * 8, e->id, 32); memcpy(W + t * 8, e->w, 32); }
    if (bug == 55 && r->pos > 200) for (int i = 0; i < 2048; i++) Y[200 * 2048 + i] *= 1.5f; if (bug == 56 && r->pos == 33) Y[7] *= 1.01f; if (bug == 58 && r->pos > 9) I[9 * 8] = (I[9 * 8] + 1) % 256;
    memset(tk, 0, 2048); tk[0] = r->pos * 100; tk[1] = 9; for (int i = 0; i < 96; i++) tk[2 + i] = r->pos; }
#endif
#ifdef SC3_PP_BATCH
/* a GDN layer for a batch: one token after the other. MOCK_BUG 60: a result is off; 61: the state is off; 62: infinities accepted; 63: a repeat differs; 64: a refusal changes the state */
static void qgbatch(const struct sc3_req *r) {
    if (r->token >= H->gdn_n_layers || r->flags || r->R > SC3_PP_MAX_M || !r->pos || r->pos > r->R || SC3_PP_X_OFF(H) + SC3_PP_BYTES(r->R, H->ma_flags) > Z[SARENA]) { R.status = SC3_ST_BAD_ARG; return; }
    const struct sc3_gdn_layer *g = (const struct sc3_gdn_layer *)(B[0] + H->gdn_tab_off) + r->token; float *St = (float *)(B[g->state_arena] + g->state_off); static int n; n++;
    const __fp16 *X = (const __fp16 *)(B[SARENA] + SC3_PP_X_OFF(H)); __fp16 *Y = (__fp16 *)(B[SARENA] + SC3_PP_Y_OFF(H, r->R, r->pos)); double x[2048]; float y[2048];
    for (uint32_t i = 0; i < r->pos * 2048u; i++) if (!isfinite((float)X[i])) { if (bug == 64) St[5] += 1; if (bug == 62) return; R.status = SC3_ST_GEMV_BAD; R.aux = 55; return; }
    for (uint32_t t = 0; t < r->pos; t++) { for (int i = 0; i < 2048; i++) x[i] = X[t * 2048u + i]; qgdn(r->token, x, y); if (bug == 60 && t == 30) for (int i = 0; i < 2048; i++) y[i] *= 1.2f; if (bug == 63 && n % 2) y[4] *= 1.01f; for (int i = 0; i < 2048; i++) Y[t * 2048u + i] = (__fp16)y[i]; }
    if (bug == 61) for (int i = 0; i < 524288; i++) St[i] *= 1.1f;
    uint64_t *tk = (uint64_t *)(B[SARENA] + SC3_PP_TICKS_OFF(H, r->R)); for (int i = 0; i < 98; i++) tk[i] = 100u * r->pos; }
#endif
static int quasar_op(const struct sc3_req *r) {
#ifdef SC3_PP_BATCH
    if (r->op == SC3_OP_QWEN4_GDN_BATCH) { qgbatch(r); return 1; }
    if (r->op == SC3_OP_QWEN4_MOE_BATCH) { qbatch(r); return 1; }
#endif
#ifdef SC3_TWO_TOK
    if (r->op == SC3_OP_QWEN4_MOE_TOKENLOOP) { qmloop(r); return 1; }
    if (r->op == SC3_OP_QWEN4_GDN_TOKENLOOP) { qloop(r); return 1; }
#endif
    if (r->op == SC3_OP_QWEN4_STATE_SYNC && bug != 70) R.aux = SC3_SYNC_SETTLED; if (r->op == SC3_OP_QWEN4_STATE_SYNC || r->op == SC3_OP_QUIT) return 1; double x[4096]; const uint32_t nx = r->op == SC3_OP_QWEN4_MOE && r->token < H->moe_n_layers ? H->desc[((const struct sc3_moe_layer *)(B[0] + H->moe_tab_off))[r->token].router_desc].K : 2048; const float *xf = (const float *)(B[SARENA] + H->raw_act_f32_off); float *y = (float *)(B[SARENA] + H->raw_out_off);
    for (uint32_t i = 0; i < nx; i++) if (!isfinite(x[i] = xf[i]) && !(bug == 9 && r->op == SC3_OP_QWEN4_MOE)) { R.status = SC3_ST_GEMV_BAD; R.aux = 55; return 1; }
    if (r->op == SC3_OP_QWEN4_MOE && r->token < H->moe_n_layers) { if (bug == 9) for (uint32_t i = 0; i < nx; i++) if (!isfinite(x[i])) x[i] = 0; qmoe(r->token, x, y); }
    else if (r->op == SC3_OP_QWEN4_GDN_DECODE && r->token < H->gdn_n_layers) qgdn(r->token, x, y);
    else if (r->op == SC3_OP_QWEN4_FA_DECODE && r->token < H->fa_n_layers) qfa(r->token, r->pos, x, y);
    else if (r->op == SC3_OP_QWEN4_QSA_DECODE && r->token < H->fa_n_layers) { const struct sc3_qsa_layer *q = (const struct sc3_qsa_layer *)(B[0] + H->qsa_tab_off) + r->token; double k[128]; qmul(q->ik_desc, 0, x, k); for (int i = 0; i < 64; i++) ((float *)(B[q->cache_arena] + q->raw_off))[r->pos * 64u + (uint32_t)i] = (float)k[i]; memset(y, 0, 2048); for (int i = 0; i < 128; i++) y[i] = (float)k[i]; struct sc3_qsa_state *t = (struct sc3_qsa_state *)(B[q->cache_arena] + q->state_off); t->valid = r->pos + 1u; t->pools = t->valid / 4u; }
    else { R.status = SC3_ST_BAD_ARG; } return 1; }
