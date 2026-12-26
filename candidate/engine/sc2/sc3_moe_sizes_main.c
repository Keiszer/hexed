/* MoE layers of any size on the DSP: made-up layers from sim-test/moea/any_ref, all in one session. Only the experts an
 * input selects have weights, the others are zero, so reading a wrong expert shows up as a wrong result.
 * A layer with Quasar's sizes is entered twice, for the fixed-size block (layout_tag 1) and the general one (2): same bits.
 * usage: <so> <layer.bin>... */
#define Q4MIX_MAIN q4mix_unused_main
#include "sc3_q4mix_main.c"
#undef main
#include <sys/stat.h>
#define VOC 248320u
#define LMAX 20
static struct lay { const char *name; const uint32_t *h; const float *x, *gv; const double *ref; const uint8_t *m[33][3], *router; uint32_t tag, twin; float out[4096]; double t[400]; int n; } LY[LMAX];
static int nl; static uint32_t afd[2];
#define MFAIL(...) do { fails++; printf("FAIL " __VA_ARGS__); printf("\n"); } while (0)

static int load(const char *path) {
    int f = open(path, O_RDONLY); struct stat s; if (f < 0 || fstat(f, &s)) { printf("cannot read %s\n", path); return 1; }
    uint8_t *b = aligned_alloc(128, align128((uint64_t)s.st_size)); if (!b) return 1; rd(f, b, (size_t)s.st_size, 0); close(f);
    struct lay *l = &LY[nl]; memset(l, 0, sizeof *l); const uint32_t *h = l->h = (const uint32_t *)b; const uint32_t D = h[2]; uint64_t p = 256;
    if (D > 4096 || h[1] > 32) return 1;
    l->x = (const float *)(b + p); p += D * 4ull; l->gv = (const float *)(b + p); p += D * 4ull; l->ref = (const double *)(b + p); p += D * 16ull;
#define NEXT(n) (p = align128(p), p += (n), b + p - (n))
    l->router = NEXT(h[13]); for (uint32_t k = 0; k < h[1] + (h[4] != 0); k++) for (int q = 0; q < 3; q++) l->m[k][q] = NEXT(h[(k < h[1] ? 14 : 17) + q]);
    if (p > (uint64_t)s.st_size) { printf("%s is cut short\n", path); return 1; }
    const char *n = strrchr(path, '/'); l->name = n ? n + 1 : path; l->tag = 2; l->twin = LMAX; nl++;
    if (h[0] == 256 && h[1] == 8 && D == 2048 && h[3] == 512 && h[4] == 512 && h[5]) { if (nl == LMAX) return 1; LY[nl] = *l; LY[nl].tag = 1; LY[nl].twin = (uint32_t)nl - 1u; nl++; }
    return 0;
}
static int msetup(const char *so) {
    uint64_t w0 = 131072, w1 = 0, at[LMAX][8]; /* router, gate, up, down, shared x3; gate vector in area 0 */
    for (int l = 0; l < nl; l++) { const uint32_t *h = LY[l].h;
        for (int k = 0; k < 7; k++) { at[l][k] = w1; w1 = align128(w1 + (uint64_t)h[13 + k] * (k && k < 4 ? h[0] : 1u)); } at[l][7] = w0; w0 += align128(h[2] * 4ull); }
    if (w1 > 1900000000ull) { printf("layers too big: %.2f GB\n", (double)w1 / 1e9); return 1; }
    const uint32_t zero_off = SC3_S_LOGITS_OFF + 2u * VOC * 4u, trig_off = zero_off + 8192u, rc_off = trig_off + SC3_S_TRIG_BYTES, rci_off = rc_off + 262144u, af_off = rci_off + 512u, act_off = af_off + 24576u;
    uint64_t act = SC3_S_RAW_ACT_BYTES; for (int l = 0; l < nl; l++) if (LY[l].h[6] >= 701u && LY[l].h[6] <= 703u && align128(LY[l].h[2] * 128ull + 8ull) > act) act = align128(LY[l].h[2] * 128ull + 8ull); /* float routers: 4096 bytes per 32 inputs */
    const uint32_t raw_out = act_off + (uint32_t)act, raw_resid = raw_out + VOC * 4u + 4096u;
    S.sz[0] = align4k(w0); S.sz[1] = align4k(w1 + 4096); S.sz[3] = raw_resid + 8192u; static const int used[3] = { 0, 1, 3 };
    for (int i = 0; i < 3; i++) { const int a = used[i]; if (!(S.b[a] = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)S.sz[a]))) { printf("no memory for area %d\n", a); return 1; } memset(S.b[a], 0, S.sz[a]); }
    uint8_t *b0 = S.b[0]; H = (struct sc3_header *)b0; float ef = 1e-6f; (void)ef;
    H->magic = SC3_MAGIC_ARENA; H->version = SC3_VERSION_MA; H->header_bytes = sizeof *H; H->nth = 8; H->d_model = SC3_D_MODEL; H->n_layer = SC3_N_LAYER; H->n_head = SC3_N_HEAD; H->n_kv_head = SC3_N_KV_HEAD; H->head_dim = SC3_HEAD_DIM; H->ffn_dim = SC3_FFN_DIM;
    H->vocab = VOC; H->seq_max = SC3_SEQ_MAX; H->eps_bits = SC3_EPS_BITS; H->theta_bits = SC3_THETA_BITS; H->kv_blocks = SC3_KV_NBLOCKS; H->kv_layout = SC3_KV_LAYOUT_STAGED; H->kv_type = SC3_KV_TYPE_ACTIVE; H->w_size = (uint32_t)S.sz[0]; H->s_size = (uint32_t)S.sz[3];
    H->kv_table_off = SC3_S_KV_TABLE_OFF; H->kv_k_off = SC3_S_KV_K_OFF; H->kv_v_off = SC3_S_KV_V_OFF; H->stage_off = SC3_S_STAGE_OFF; H->x_off = SC3_S_X_OFF; H->stage_emb_off = SC3_S_STAGE_EMB_OFF; H->xfin_off = SC3_S_XFIN_OFF; H->logits_off = SC3_S_LOGITS_OFF;
    H->zero_off = zero_off; H->trig_off = trig_off; H->rowcache_off = rc_off; H->rowcache_ids_off = rci_off; H->raw_act_f32_off = af_off; H->raw_act_off = act_off; H->raw_out_off = raw_out; H->raw_resid_off = raw_resid;
    struct sc3_kv_block *kv = (struct sc3_kv_block *)(S.b[3] + SC3_S_KV_TABLE_OFF);
    for (uint32_t i = 0; i < SC3_KV_NBLOCKS; i++) kv[i] = (struct sc3_kv_block){ .layer = i / (SC3_N_KV_HEAD * SC3_KV_BLOCKS_PER_HEAD), .kv_head = (i / SC3_KV_BLOCKS_PER_HEAD) % SC3_N_KV_HEAD, .pos_lo = (i % SC3_KV_BLOCKS_PER_HEAD) * SC3_KV_BLOCK_TOKENS, .type_k = SC3_KV_TYPE_ACTIVE, .type_v = SC3_KV_TYPE_ACTIVE, .k_plane_off = SC3_S_KV_K_OFF + i * SC3_KV_BLOCK_BYTES, .v_plane_off = SC3_S_KV_V_OFF + i * SC3_KV_BLOCK_BYTES };
    uint32_t *ids = (uint32_t *)(S.b[3] + rci_off); for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++) ids[i] = H->rowcache_ids_hdr[i] = 0xFFFFFFFFu;
    H->ma_flags = 1u | SC3_MA_FLAG_PROBE | SC3_MA_FLAG_PROBE_S | SC3_MA_FLAG_MOE; H->ma_arena_table_off = (uint32_t)align128(sizeof *H); H->ma_n_weight_arenas = 2; H->ma_n_arenas_total = 3; H->ma_n_s_arenas = 1;
    const uint64_t tot = S.sz[0] + S.sz[1]; H->ma_total_lo = (uint32_t)tot; H->ma_total_hi = (uint32_t)(tot >> 32);
    struct sc3_arena *ta = (struct sc3_arena *)(b0 + H->ma_arena_table_off); for (int i = 0; i < 3; i++) ta[i] = (struct sc3_arena){ .id = (uint32_t)i, .kind = i == 2 ? SC3_ARENA_KIND_S_NORMAL : SC3_ARENA_KIND_W_NORMAL, .size = S.sz[used[i]] };
    H->moe_tab_off = (uint32_t)align128(H->ma_arena_table_off + 3 * sizeof *ta); H->moe_n_layers = (uint32_t)nl; if (H->moe_tab_off + (uint64_t)nl * sizeof(struct sc3_moe_layer) > 131072u) return 1;
    struct sc3_moe_layer *mt = (struct sc3_moe_layer *)(b0 + H->moe_tab_off); uint32_t nd = 0;
    for (int l = 0; l < nl; l++) { const struct lay *y = &LY[l]; const uint32_t *h = y->h, D = h[2], FF = h[3], SH = h[4], d = nd; const uint32_t R[7] = { h[0], FF, FF, D, SH, SH, D }, K[7] = { D, D, D, FF, D, D, SH };
        for (int k = 0; k < (SH ? 7 : 4); k++) H->desc[nd++] = (struct sc3_desc){ .blob_off = (uint32_t)at[l][k], .R = R[k], .K = K[k], .mode = h[6 + k], .arena_id = 1 };
        mt[l] = (struct sc3_moe_layer){ d, d + 1, d + 2, d + 3, SH ? d + 4 : SC3_MOE_NONE, SH ? d + 5 : SC3_MOE_NONE, SH ? d + 6 : SC3_MOE_NONE, SH && h[5] ? (uint32_t)at[l][7] : SC3_MOE_NONE, h[14], h[15], h[16], 0, h[0], h[1], y->tag, 0 };
        uint8_t *w = S.b[1]; memcpy(w + at[l][0], y->router, h[13]); memcpy(b0 + at[l][7], y->gv, D * 4ull);
        for (uint32_t k = 0; k < h[1]; k++) for (int q = 0; q < 3; q++) memcpy(w + at[l][1 + q] + (uint64_t)h[24 + k] * h[14 + q], y->m[k][q], h[14 + q]);
        for (int q = 0; q < 3 && SH; q++) memcpy(w + at[l][4 + q], y->m[h[1]][q], h[17 + q]); }
    H->n_desc = nd;
    char uri[1200]; snprintf(uri, sizeof uri, "file:///%s?engine_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", so);
    int rc = engine_iface_open(uri, &S.h); if (rc) { printf("open rc=%d\n", rc); return 1; }
    struct remote_rpc_control_latency lat = { .enable = 1 }; (void)remote_handle64_control(S.h, DSPRPC_CONTROL_LATENCY, &lat, sizeof lat);
    for (int i = 0; i < 3; i++) { const int a = used[i]; S.fd[a] = rpcmem_to_fd(S.b[a]); if (fastrpc_mmap(CDSP_DOMAIN_ID, S.fd[a], S.b[a], 0, S.sz[a], FASTRPC_MAP_FD_DELAYED)) { printf("mmap %d failed\n", a); return 1; } }
    afd[0] = (uint32_t)S.fd[0]; afd[1] = (uint32_t)S.fd[1]; if (dspqueue_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &S.q)) return 1;
    uint64_t qid = 0; dspqueue_export(S.q, &qid); int32_t stage = -1; uint32_t imp = 0, pwr = 0, vrc = 0, arc = 0, wt = 0, vsz = 0; uint64 vb = 0, wv = 0, sv = 0;
    rc = engine_iface_session_init_ma(S.h, qid, 8, afd[0], S.sz[0], afd[1], S.sz[1], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (uint32_t)S.fd[3], S.sz[3], &stage, &imp, &pwr, &vrc, &arc, &wt, &vb, &vsz, &wv, &sv);
    printf("SESSION rc=%d stage=%d arena_rc=%u vtcm=%u layers=%d matrices=%u weights=%.2f GB\n", rc, stage, arc, vsz, nl, nd, (double)w1 / 1e9);
    return rc != 0 || stage != SC3_STAGE_OK;
}
static int step(int l, int bad, struct sc3_rsp *r) { /* one input; bad: one value is not a number */
    const uint32_t D = LY[l].h[2]; float *x = (float *)(S.b[3] + H->raw_act_f32_off), *y = (float *)(S.b[3] + H->raw_out_off); memcpy(x, LY[l].x, D * 4ull); if (bad) x[D - 1] = NAN; memset(y, 0xA5, D * 4ull + 256); return packet(SC3_OP_QWEN4_MOE, (uint32_t)l, 0, 0, r); }
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <so> <layer.bin>...\n", argv[0]); return 2; } setvbuf(stdout, NULL, _IOLBF, 0); lean = 1;
    for (int i = 2; i < argc; i++) if (nl >= LMAX || load(argv[i])) return 2;
    struct remote_rpc_control_unsigned_module um = { .domain = CDSP_DOMAIN_ID, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    rpcmem_init(); if (msetup(argv[1])) { printf("MOE_SIZES=FAIL setup\n"); return 1; }
    const float *y = (const float *)(S.b[3] + H->raw_out_off); struct sc3_rsp r; const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 200; uint32_t s = 12345; uint32_t junk; memset(&junk, 0xA5, 4);
    for (int k = 0; k < rounds * nl; k++) { const int l = k < nl ? k : (int)(mix(&s) % (uint32_t)nl); struct lay *q = &LY[l]; const uint32_t D = q->h[2]; /* first in order, then mixed */
        const int rc = step(l, 0, &r); if (rc) { MFAIL("%s tag %u: status %d aux %u", q->name, q->tag, rc, r.aux); break; } if (q->n < 400) q->t[q->n] = last_dsp;
        if (memcmp(y + D, &junk, 4)) { MFAIL("%s wrote past the result", q->name); break; }
        if (!q->n) { memcpy(q->out, y, D * 4ull); double a = 0, d = 0; for (uint32_t i = 0; i < D; i++) { const double e = (double)y[i] - q->ref[i]; a += e * e; d += q->ref[i] * q->ref[i]; } a = sqrt(a / d);
            printf("LAYER %s tag %u: %u experts, %u used, width %u, inner %u, shared %u: error %.2e\n", q->name, q->tag, q->h[0], q->h[1], D, q->h[3], q->h[4], a); if (!(a < 3e-3)) MFAIL("%s error %.2e", q->name, a);
            if (q->twin < LMAX) { if (memcmp(q->out, LY[q->twin].out, D * 4ull)) MFAIL("%s: the two blocks differ", q->name); else printf("SAME BITS from both blocks\n"); }
        } else if (memcmp(q->out, y, D * 4ull)) { MFAIL("%s tag %u: call %d differs from the first", q->name, q->tag, q->n); break; }
        q->n++; }
    for (int l = 0; l < nl && !fails; l++) { const int rc = step(l, 1, &r); if (rc != SC3_ST_GEMV_BAD || r.aux != 55) MFAIL("%s: bad input gives status %d aux %u", LY[l].name, rc, r.aux); if (step(l, 0, &r) || memcmp(LY[l].out, y, LY[l].h[2] * 4ull)) MFAIL("%s: not the same after a bad input", LY[l].name); }
    if (packet(SC3_OP_QWEN4_MOE, (uint32_t)nl, 0, 0, &r) == SC3_ST_OK) MFAIL("a layer that does not exist was accepted");
    if (LY[0].tag == 2 && packet(SC3_OP_QWEN4_MOE_TOKENLOOP, 0, 2, 0, &r) == SC3_ST_OK) MFAIL("the token loop accepted a layer it cannot run");
    if (step(0, 0, &r) || memcmp(LY[0].out, y, LY[0].h[2] * 4ull)) MFAIL("not the same after refused requests");
    for (int l = 0; l < nl; l++) { struct lay *q = &LY[l]; const int n = q->n < 400 ? q->n : 400; if (!n) continue; qsort(q->t, (size_t)n, sizeof(double), cmpd); printf("TIMING %s tag %u n=%d med=%.1f min=%.1f us\n", q->name, q->tag, q->n, q->t[n/2], q->t[0]); }
    if (n_clk) { qsort(clk_mhz, (size_t)n_clk, 8, cmpd); printf("CLOCK MHz n=%d p5=%.0f med=%.0f max=%.0f\n", n_clk, clk_mhz[n_clk/20], clk_mhz[n_clk/2], clk_mhz[n_clk-1]); }
    packet(SC3_OP_QUIT, 0, 0, 0, &r); int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; const int st = engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk); dspqueue_close(S.q); if (st || sr) MFAIL("stop %d %d", st, sr);
    static const int used[3] = { 0, 1, 3 }; for (int i = 0; i < 3; i++) fastrpc_munmap(CDSP_DOMAIN_ID, S.fd[used[i]], S.b[used[i]], S.sz[used[i]]); engine_iface_close(S.h); for (int i = 0; i < 3; i++) rpcmem_free(S.b[used[i]]);
    printf("MOE_SIZES=%s\n", fails ? "FAIL" : "PASS"); return fails != 0;
}
